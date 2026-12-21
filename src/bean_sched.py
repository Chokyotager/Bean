"""Node-addressed ScheduleSchema with automatic inactive-knob elimination & canonicalization.

Key properties:
  1. Zero operator-name checks: candidate knobs are derived purely from TypedProgram AST nodes.
  2. Automatic dead-knob elimination: every candidate knob is tested by lowering to executable
     KernelIR; any coordinate that has zero effect on the lowered KernelIR is automatically pruned!
  3. Genome canonicalization (`canonicalize(q)`): collapses equivalent schedules (e.g. clamped
     swz_B > log2(tile_k), snake order when vpl == 1) to a unique canonical `q` vector.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from bean_ast import (
    BeanCompileError, ContractExpr, LetStmt, ParStmt, ScanFoldExpr, Stmt, StoreStmt,
    TileFoldExpr,
)
from bean_typecheck import TypedProgram
from bean_lower import (
    _unwrap_leaf_pars, find_contracts_in_expr, find_contracts_in_stmt,
    lower_typed_program, unwrap_outer_pars,
)
from bean_analyze import kernel_ir_fingerprint
from bean_kir import KIf, KLoop, KStmt, KVecLoadPack, KVecStorePack


def _kir_has_lowp_vec_pack(stmts: List[KStmt]) -> bool:
    for st in stmts:
        if isinstance(st, (KVecLoadPack, KVecStorePack)) and st.dtype in ("bf16", "f16"):
            return True
        if isinstance(st, KLoop) and _kir_has_lowp_vec_pack(st.body):
            return True
        if isinstance(st, KIf) and (
            _kir_has_lowp_vec_pack(st.then_body) or _kir_has_lowp_vec_pack(st.else_body)
        ):
            return True
    return False


@dataclass
class KnobSpec:
    node_id: str
    field: str
    values: List[Any]
    default_idx: int = 0
    scope: str = "shared"
    is_v03_ext: bool = False
    v02_compat_idx: int = 0

    @property
    def key(self) -> str:
        return f"{self.node_id}.{self.field}"

    @property
    def limit(self) -> int:
        return len(self.values)


@dataclass
class ScheduleSchema:
    program_name: str
    target: str
    knobs: List[KnobSpec]
    pruned_knobs: List[str] = field(default_factory=list)
    legacy_v02_dim: int | None = None
    legacy_v02_tail: List[int] = field(default_factory=list)

    @property
    def dim(self) -> int:
        return len(self.knobs)

    def default_vector(self) -> List[int]:
        return [k.default_idx for k in self.knobs]

    def normalize_vector(self, q: List[int]) -> List[int]:
        """Accept either a current-schema vector (`len == dim`) or a prefix-compatible
        `v0.2` schedule vector (`len == legacy_v02_dim`), filling trailing v0.3 extension
        coordinates with their exact `v0.2`-equivalent values."""
        if len(q) == len(self.knobs):
            return list(q)
        if self.legacy_v02_dim is not None and len(q) == self.legacy_v02_dim:
            return list(q) + list(self.legacy_v02_tail)
        raise ValueError(f"Schedule vector length {len(q)} != schema dim {len(self.knobs)}")

    def unpack(self, q: List[int]) -> Dict[str, Any]:
        q_full = self.normalize_vector(q)
        return {k.key: k.values[idx % k.limit] for idx, k in zip(q_full, self.knobs)}

    def pack(self, sched: Dict[str, Any]) -> List[int]:
        q: List[int] = []
        for k in self.knobs:
            if k.key in sched:
                val = sched[k.key]
                if val not in k.values:
                    raise ValueError(f"Value {val!r} not in domain {k.values} for {k.key}")
                q.append(k.values.index(val))
            else:
                q.append(k.default_idx)
        return q

    def canonicalize(self, q: List[int]) -> List[int]:
        """Map any schedule vector `q` to a unique canonical representative of its equivalence class."""
        q_full = self.normalize_vector(q)
        s = self.unpack(q_full)
        key_idx = {k.key: i for i, k in enumerate(self.knobs)}
        out = list(q_full)

        # Rule 1: If `c*.swz_B` exceeds effective max bit width, clamp
        for k in self.knobs:
            if k.field == "swz_B":
                tk_key = f"{k.node_id}.tile_k"
                if tk_key in s:
                    is_tc_native = (
                        s.get(f"{k.node_id}.mma_mode") == "tc_mma"
                        or any(s.get(kk) == "tc_mma" for kk in s if kk.endswith(".mma_mode"))
                    ) and any(s.get(kk) == "native" for kk in s if kk.endswith(".smem_prec"))
                    if is_tc_native:
                        k8 = max(1, int(s[tk_key]) // 8)
                        eff_b = min(int(s[k.key]), k8.bit_length() - 1)
                    else:
                        log2_bk = int(s[tk_key]).bit_length() - 1
                        eff_b = min(int(s[k.key]), log2_bk)
                    valid = [v for v in k.values if v <= eff_b]
                    if valid:
                        out[key_idx[k.key]] = k.values.index(max(valid))

        # Rule 2: If `c*.mma_order` only takes effect when `vpl = ceil(tile_chunk / wave_size) > 1`,
        # canonicalize to 'row' (idx 0) whenever `tile_chunk <= wave_size`!
        wave_sz = int(s.get("p0.wave_size", 32))
        chunk_vals = [int(v) for k_name, v in s.items() if k_name.endswith(".tile_chunk")]
        max_chunk = max(chunk_vals) if chunk_vals else wave_sz
        if max_chunk <= wave_sz:
            for k in self.knobs:
                if k.field == "mma_order":
                    out[key_idx[k.key]] = 0

        # Rule 3: Conditionally inactive Pattern 3 TC MMA / FMA knobs
        mma_modes = [v for kk, v in s.items() if kk.endswith(".mma_mode")]
        if mma_modes and all(m == "fma" for m in mma_modes):
            for k in self.knobs:
                if k.field in ("warps_m", "warps_n", "smem_prec", "mma_shape", "frag_reuse", "epilogue_mode", "split_k", "cta_order"):
                    out[key_idx[k.key]] = k.v02_compat_idx
                elif k.field == "pipe_stages" and k.node_id.startswith("c"):
                    out[key_idx[k.key]] = k.v02_compat_idx
                elif k.field in ("tile_m", "tile_n") and int(s[k.key]) > 32 and 32 in k.values:
                    out[key_idx[k.key]] = k.values.index(32)
        elif mma_modes and any(m == "tc_mma" for m in mma_modes):
            # Snap tile_m/tile_n < 16 to 16 under tc_mma
            tm_val, tn_val = 16, 16
            for k in self.knobs:
                if k.field == "tile_m":
                    tm_val = max(16, int(s[k.key]))
                    if int(s[k.key]) < 16 and 16 in k.values:
                        out[key_idx[k.key]] = k.values.index(16)
                elif k.field == "tile_n":
                    tn_val = max(16, int(s[k.key]))
                    if int(s[k.key]) < 16 and 16 in k.values:
                        out[key_idx[k.key]] = k.values.index(16)
            # Snap warps_m / warps_n to effective divisors of (bm/16, bn/8)
            for k in self.knobs:
                if k.field == "warps_m":
                    req = int(s[k.key])
                    eff = max((d for d in range(min(req, max(1, tm_val // 16)), 0, -1) if (tm_val // 16) % d == 0), default=1)
                    if eff in k.values:
                        out[key_idx[k.key]] = k.values.index(eff)
                elif k.field == "warps_n":
                    req = int(s[k.key])
                    eff = max((d for d in range(min(req, max(1, tn_val // 8)), 0, -1) if (tn_val // 8) % d == 0), default=1)
                    if eff in k.values:
                        out[key_idx[k.key]] = k.values.index(eff)
            # When using f32 SMEM in Pattern 3 tc_mma, swz_B is unused; mma_order is unused under tc_mma
            for k in self.knobs:
                if k.field == "mma_order":
                    out[key_idx[k.key]] = 0
            if any(s.get(kk) == "f32" for kk in s if kk.endswith(".smem_prec")):
                for k in self.knobs:
                    if k.field == "swz_B" and k.node_id.startswith("c"):
                        out[key_idx[k.key]] = 0

        # Rule 4: Pattern 4 multi-query conditional knobs inactive when tile_q == 1
        tq_vals = [int(v) for kk, v in s.items() if kk.endswith(".tile_q")]
        if tq_vals and all(t == 1 for t in tq_vals):
            for k in self.knobs:
                if k.field in ("mma_mode", "pipe_stages", "smem_prec", "cta_order", "q_resident", "p_reuse", "head_dim_tile"):
                    out[key_idx[k.key]] = k.v02_compat_idx
        elif tq_vals:
            # When Pattern 4 is not using native TC MMA, p_reuse=reg_frag, q_resident=reg, and head_dim_tile are inactive
            p4_native_tc = any(s.get(kk) == "tc_mma" for kk in s if kk.endswith(".mma_mode")) and any(
                s.get(kk) == "native" for kk in s if kk.endswith(".smem_prec")
            )
            p4_q_reg = p4_native_tc and any(s.get(kk) == "reg" for kk in s if kk.endswith(".q_resident"))
            if not p4_native_tc:
                for k in self.knobs:
                    if k.field in ("p_reuse", "head_dim_tile"):
                        out[key_idx[k.key]] = k.v02_compat_idx
                    elif k.field == "q_resident" and s.get(k.key) == "reg":
                        out[key_idx[k.key]] = k.v02_compat_idx
            elif not p4_q_reg:
                for k in self.knobs:
                    if k.field == "head_dim_tile":
                        out[key_idx[k.key]] = k.v02_compat_idx
            else:
                # Under q_resident="reg", P is always packed in-place and pipeline is fixed 3-slab sK[2]+sV[1]
                for k in self.knobs:
                    if k.field in ("p_reuse", "pipe_stages"):
                        out[key_idx[k.key]] = k.v02_compat_idx

        # Rule 5: Top-level 1D elementwise `unroll` is inactive when `grid_mode == "exact"`
        gm_vals = [str(v) for kk, v in s.items() if kk.endswith(".grid_mode")]
        if gm_vals and all(g == "exact" for g in gm_vals):
            for k in self.knobs:
                if k.field == "unroll" and k.node_id.startswith("p"):
                    out[key_idx[k.key]] = k.v02_compat_idx

        return out

    def migrate_vector(self, q: List[int], from_version: str = "v0.2") -> List[int]:
        """Versioned schedule migration (e.g. historical `v0.2` vectors -> `v0.3`)."""
        if from_version in ("v0.3", "current") and len(q) == len(self.knobs):
            return list(q)
        if from_version in ("v0.2", "v0.1", "legacy"):
            return self.normalize_vector(q)
        raise ValueError(f"Unsupported schedule version {from_version!r} for len(q)={len(q)} (dim={len(self.knobs)})")

    def recommended_high_perf_vector(self, hw: Optional[Any] = None) -> List[int]:
        """Return a hardware-aware high-performance schedule vector within this schema."""
        from bean_hw import detect_gpu_hardware
        info = hw
        if info is None and self.target in ("cuda", "rocm"):
            info = detect_gpu_hardware(self.target)
        s = self.unpack(self.default_vector())
        key_set = {k.key: k for k in self.knobs}

        # Pattern 3 BF16/FP16 Tensor Core high-perf preset
        c0_mma = next((k for k in self.knobs if k.field == "mma_mode" and k.node_id.startswith("c")), None)
        if c0_mma is not None and "tc_mma" in c0_mma.values and self.target in ("cuda", "rocm"):
            can_optin_128 = (info is not None and getattr(info, "max_smem_per_block_optin", 49152) >= 65536)
            pref = {
                "mma_mode": "tc_mma",
                "smem_prec": "native",
                "tile_m": 128 if can_optin_128 else 64,
                "tile_n": 128 if can_optin_128 else 64,
                "warps_m": 2,
                "warps_n": 4 if can_optin_128 else 2,
                "tile_k": 32,
                "pipe_stages": 3 if (info is not None and getattr(info, "supports_cp_async", False)) else 2,
                "swz_B": 2,
                "mma_shape": "m16n8k16",
                "frag_reuse": "mn",
                "cta_order": "swizzle4",
                "epilogue_mode": "direct",
                "split_k": 1,
            }
            for k in self.knobs:
                if k.field in pref and pref[k.field] in k.values:
                    s[k.key] = pref[k.field]
            return self.canonicalize(self.pack(s))

        # Pattern 4 FlashAttention multi-query preset
        tq_k = next((k for k in self.knobs if k.field == "tile_q"), None)
        if tq_k is not None and self.target in ("cuda", "rocm"):
            qr_k = next((k for k in self.knobs if k.field == "q_resident"), None)
            has_reg_q = (qr_k is not None and "reg" in qr_k.values)
            pref4 = {
                "tile_q": 64 if 64 in tq_k.values else (32 if 32 in tq_k.values else 16),
                "tile_chunk": 64 if has_reg_q else 32,
                "block_size": 128,
                "mma_mode": "tc_mma",
                "smem_prec": "native",
                "pipe_stages": 1,
                "q_resident": "reg" if has_reg_q else "smem",
                "p_reuse": "reg_frag",
                "head_dim_tile": 64,
                "cta_order": "gqa_swizzle" if has_reg_q else "row",
                "math_mode": "fast" if has_reg_q else "ieee",
            }
            for k in self.knobs:
                if k.field in pref4 and pref4[k.field] in k.values:
                    s[k.key] = pref4[k.field]
            return self.canonicalize(self.pack(s))

        # Pattern 2 contracting fold preset
        p2_ps = next((k for k in self.knobs if k.field == "pipe_stages" and k.node_id.startswith("f")), None)
        if p2_ps is not None and self.target in ("cuda", "rocm"):
            pref2 = {
                "pipe_stages": 3 if (3 in p2_ps.values and info is not None and getattr(info, "supports_cp_async", False)) else 2,
                "smem_prec": "native",
                "mma_mode": "tc_mma",
            }
            for k in self.knobs:
                if k.field in pref2 and pref2[k.field] in k.values:
                    s[k.key] = pref2[k.field]
            return self.canonicalize(self.pack(s))

        return self.default_vector()

    def summary(self, q: List[int]) -> str:
        s = self.unpack(q)
        return " ".join(f"{k}={v}" for k, v in s.items())

    def to_schedule_ir(self, tp: TypedProgram, q: Optional[List[int]] = None):
        """Convert a schedule vector into the typed, serialisable `ScheduleIR` representation."""
        from bean_sched_ir import from_legacy_schedule
        qv = self.default_vector() if q is None else q
        return from_legacy_schedule(tp, self.target, self.unpack(qv))

    def from_schedule_ir(self, tp: TypedProgram, sched_ir) -> List[int]:
        """Convert a typed `ScheduleIR` back into a canonical schedule vector for this schema."""
        from bean_sched_ir import to_legacy_schedule_dict
        d = to_legacy_schedule_dict(sched_ir, tp, self.target)
        return self.canonicalize(self.pack(d))


def _candidate_knobs(tp: TypedProgram, target: str) -> List[KnobSpec]:
    """Generate candidate per-node knobs strictly from TypedProgram AST structure."""
    prog = tp.program
    # Allow top-level 1D `let ... = tile_scan ...; par ...` (even with `if` inside epilogue, e.g. stream compaction!)
    top_scan_lets = [s for s in prog.body if isinstance(s, LetStmt) and isinstance(s.rhs, ScanFoldExpr)]
    if top_scan_lets and not prog.states and not prog.oracles:
        if len(top_scan_lets) != 1 or not isinstance(prog.body[-1], ParStmt):
            raise BeanCompileError("Top-level tile_scan kernel must have 1 tile_scan followed by a par epilogue")
        sf = top_scan_lets[0].rhs
        assert isinstance(sf, ScanFoldExpr)
        knobs: List[KnobSpec] = []
        if target in ("cuda", "rocm"):
            if target == "rocm":
                knobs.append(KnobSpec(sf.node_id, "wave_size", [64, 32], default_idx=0, scope="rocm"))
            knobs.append(KnobSpec(sf.node_id, "scan_strategy", ["sequential", "kogge_stone", "blelloch"], default_idx=0, scope=target))
            knobs.append(KnobSpec(sf.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope=target))
            knobs.append(KnobSpec(sf.node_id, "threads_per_cta", [64, 128, 256, 512], default_idx=2, scope=target))
        else:
            knobs.append(KnobSpec(sf.node_id, "scan_strategy", ["sequential", "kogge_stone", "blelloch"], default_idx=0, scope="cpu"))
            knobs.append(KnobSpec(sf.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cpu"))
            knobs.append(KnobSpec(sf.node_id, "threads", [1, 4, 8, 16], default_idx=2, scope="cpu"))
        return knobs

    if prog.is_algorithmic:
        return []

    if (
        not prog.body
        or not isinstance(prog.body[-1], ParStmt)
        or not all(isinstance(s, LetStmt) and not isinstance(s.rhs, (TileFoldExpr, ScanFoldExpr)) for s in prog.body[:-1])
    ):
        raise BeanCompileError("Top-level Bean body must be a single `par` region")

    p0 = prog.body[-1]
    knobs: List[KnobSpec] = []

    # Pattern 3: Exact 2D nested par m { par n { ... } } OR N-D (>= 3) leaf par chain with contractions
    leaf_chain = _unwrap_leaf_pars(p0)
    if leaf_chain is not None and len(leaf_chain) >= 2:
        p_m, p1 = leaf_chain[-2], leaf_chain[-1]
        if len(leaf_chain) == 2 or find_contracts_in_stmt(p1):
            contracts = find_contracts_in_stmt(p1)
            _tc_1b = ("i8", "f8e4m3", "f8e5m2")
            _tc_2b = ("bf16", "f16")
            all_1b_prec = (
                len(contracts) > 0
                and all(
                    (
                        tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype in _tc_1b
                        and (
                            tp.input_map[tp.contracts[c.node_id].rhs_tensor].dtype == tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype
                            or {tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype, tp.input_map[tp.contracts[c.node_id].rhs_tensor].dtype} <= {"f8e4m3", "f8e5m2"}
                        )
                    )
                    for c in contracts
                )
            )
            all_low_prec = (
                all_1b_prec
                or (
                    len(contracts) > 0
                    and all(
                        tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype in _tc_2b
                        and tp.input_map[tp.contracts[c.node_id].rhs_tensor].dtype == tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype
                        for c in contracts
                    )
                )
            )
            if target in ("cuda", "rocm"):
                if target == "rocm":
                    knobs.append(KnobSpec(p0.node_id, "wave_size", [64, 32], default_idx=0, scope="rocm"))
                tile_dom = [8, 16, 32, 64, 128] if all_low_prec else [8, 16, 32]
                knobs.append(KnobSpec(p_m.node_id, "tile_m", tile_dom, default_idx=2 if all_1b_prec else 1, scope=target))
                knobs.append(KnobSpec(p1.node_id, "tile_n", tile_dom, default_idx=2 if all_1b_prec else 1, scope=target))
                knobs.append(KnobSpec(p1.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope=target))
                if len(contracts) == 0 and len(leaf_chain) == 2:
                    has_low = any(p.dtype in ("bf16", "f16") for p in tp.program.all_params())
                    knobs.append(KnobSpec(
                        p1.node_id, "vec_width", [1, 2, 4, 8] if has_low else [1, 2, 4],
                        default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0,
                    ))
                for ci_i, c in enumerate(contracts):
                    if all_low_prec and ci_i == 0:
                        knobs.append(KnobSpec(c.node_id, "mma_mode", ["fma", "tc_mma"], default_idx=1, scope=target))
                    knobs.append(KnobSpec(c.node_id, "tile_k", [32, 64, 128] if all_1b_prec else [16, 32, 64], default_idx=1, scope=target))
                    knobs.append(KnobSpec(c.node_id, "swz_B", [0, 2, 3, 4, 5], default_idx=4, scope=target))
                    knobs.append(KnobSpec(c.node_id, "unroll", [1, 2, 4], default_idx=2, scope=target))
                # v0.3 multi-warp Tensor Core, native SMEM, cp.async pipelining, CTA order, epilogue & Split-K knobs
                if all_low_prec:
                    c0_id = contracts[0].node_id
                    knobs.append(KnobSpec(p_m.node_id, "warps_m", [1, 2, 4], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                    knobs.append(KnobSpec(p1.node_id, "warps_n", [2, 1, 4], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                    if not all_1b_prec:
                        knobs.append(KnobSpec(c0_id, "smem_prec", ["f32", "native"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                    knobs.append(KnobSpec(c0_id, "pipe_stages", [1, 2, 3, 4], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                    if not all_1b_prec:
                        knobs.append(KnobSpec(c0_id, "mma_shape", ["m16n8k16", "m16n8k8"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                    knobs.append(KnobSpec(c0_id, "frag_reuse", ["mn", "nm"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                    knobs.append(KnobSpec(p_m.node_id, "cta_order", ["row", "swizzle2", "swizzle4", "swizzle8", "persistent"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                    knobs.append(KnobSpec(p1.node_id, "epilogue_mode", ["direct", "smem_vec"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                    knobs.append(KnobSpec(c0_id, "split_k", [1, 2, 4], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
            else:
                knobs.append(KnobSpec(p0.node_id, "threads", [1, 4, 8, 16, 32], default_idx=3, scope="cpu"))
                knobs.append(KnobSpec(p_m.node_id, "tile_m", [8, 16, 32], default_idx=1, scope="cpu"))
                knobs.append(KnobSpec(p1.node_id, "tile_n", [8, 16, 32], default_idx=1, scope="cpu"))
                knobs.append(KnobSpec(p1.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cpu"))
                for c in contracts:
                    knobs.append(KnobSpec(c.node_id, "tile_k", [16, 32, 64, 128], default_idx=2, scope="cpu"))
                    knobs.append(KnobSpec(c.node_id, "simd_width", [1, 8], default_idx=1, scope="cpu"))
            return knobs

    outer_pars, inner_body = unwrap_outer_pars(p0)

    # Pattern 6: Batched `par ... { let ... = tile_scan ...; ... }`
    scan_lets = [st for st in inner_body if isinstance(st, LetStmt) and isinstance(st.rhs, ScanFoldExpr)]
    if scan_lets:
        if len(scan_lets) != 1:
            raise BeanCompileError(f"Expected 1 tile_scan per block, found {len(scan_lets)}")
        sf = scan_lets[0].rhs
        assert isinstance(sf, ScanFoldExpr)
        if target in ("cuda", "rocm"):
            if target == "rocm":
                knobs.append(KnobSpec(p0.node_id, "wave_size", [64, 32], default_idx=0, scope="rocm"))
            knobs.append(KnobSpec(sf.node_id, "scan_strategy", ["sequential", "kogge_stone", "blelloch"], default_idx=0, scope=target))
            knobs.append(KnobSpec(sf.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope=target))
            knobs.append(KnobSpec(sf.node_id, "threads_per_cta", [64, 128, 256, 512], default_idx=2, scope=target))
        else:
            knobs.append(KnobSpec(p0.node_id, "threads", [1, 4, 8, 16, 32], default_idx=3, scope="cpu"))
            knobs.append(KnobSpec(sf.node_id, "scan_strategy", ["sequential", "kogge_stone", "blelloch"], default_idx=0, scope="cpu"))
            knobs.append(KnobSpec(sf.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cpu"))
        return knobs

    # Pattern 4: Vector-valued tile_fold (OnlineSoftmax(D) / SumVec(D))
    vec_folds = [
        st.rhs for st in inner_body
        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and tp.monoids[st.rhs.node_id].vec_dim is not None
    ]
    if vec_folds:
        if target in ("cuda", "rocm"):
            if target == "rocm":
                knobs.append(KnobSpec(p0.node_id, "wave_size", [64, 32], default_idx=0, scope="rocm"))
            knobs.append(KnobSpec(p0.node_id, "block_size", [64, 128, 256], default_idx=1, scope=target))
            for f in vec_folds:
                knobs.append(KnobSpec(f.node_id, "tile_chunk", [16, 32, 64], default_idx=1, scope=target))
                knobs.append(KnobSpec(f.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope=target))
            # v0.3 Multi-Query FlashAttention-2 + Tensor Core + Pipelining knobs (v0.2 compat at idx 0!)
            knobs.append(KnobSpec(p0.node_id, "tile_q", [1, 16, 32, 64, 128], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
            has_low_p4 = any(p.dtype in ("bf16", "f16", "f8e4m3", "f8e5m2") for p in tp.program.inputs)
            for f in vec_folds:
                if has_low_p4:
                    knobs.append(KnobSpec(f.node_id, "mma_mode", ["fma", "tc_mma"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                    knobs.append(KnobSpec(f.node_id, "smem_prec", ["f32", "native"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                knobs.append(KnobSpec(f.node_id, "pipe_stages", [1, 2, 3], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                knobs.append(KnobSpec(f.node_id, "q_resident", ["per_kv", "smem", "reg"] if has_low_p4 else ["per_kv", "smem"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                if has_low_p4:
                    knobs.append(KnobSpec(f.node_id, "p_reuse", ["smem", "reg_frag"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
            knobs.append(KnobSpec(p0.node_id, "cta_order", ["row", "persistent", "rev_causal", "gqa_swizzle"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
            if has_low_p4:
                for f in vec_folds:
                    knobs.append(KnobSpec(f.node_id, "head_dim_tile", [64, 128, 32], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                    knobs.append(KnobSpec(f.node_id, "kv_buf_mode", ["pipe_3slab", "sync_2slab", "dbl_4slab"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                knobs.append(KnobSpec(p0.node_id, "launch_min_ctas", [0, 1, 2, 3, 4], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
        else:
            knobs.append(KnobSpec(p0.node_id, "threads", [1, 4, 8, 16, 32], default_idx=3, scope="cpu"))
            for f in vec_folds:
                knobs.append(KnobSpec(f.node_id, "tile_chunk", [16, 32, 64], default_idx=1, scope="cpu"))
        return knobs

    # Pattern 2: 1D par with a scalar contracting tile_fold
    all_contracts = find_contracts_in_stmt(p0)
    contract_folds = [
        st.rhs for st in inner_body
        if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and find_contracts_in_expr(st.rhs)
    ] if all_contracts else []
    has_inner_par_in_row = any(isinstance(st, ParStmt) for st in inner_body)
    if all_contracts and contract_folds and (len(contract_folds) >= 2 or has_inner_par_in_row):
        # Pattern 2B: Generic Fused GEMM + Row-Reduction & Quantisation Epilogue
        # (e.g. GEMM + RMSNorm, GEMM + LayerNorm, GEMM + per-token FP8/INT8 quantisation + scales)
        if target in ("cuda", "rocm"):
            if target == "rocm":
                knobs.append(KnobSpec(p0.node_id, "wave_size", [64, 32], default_idx=0, scope="rocm"))
                knobs.append(KnobSpec(p0.node_id, "block_size", [128, 256, 512], default_idx=1, scope="rocm"))
            else:
                knobs.append(KnobSpec(p0.node_id, "block_size", [128, 256, 512], default_idx=1, scope="cuda"))
            knobs.append(KnobSpec(p0.node_id, "cache_max_n", [0, 1024, 2048, 4096], default_idx=3, scope=target))
            knobs.append(KnobSpec(p0.node_id, "unroll", [1, 2, 4], default_idx=2, scope=target))
            knobs.append(KnobSpec(p0.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope=target))
        else:
            knobs.append(KnobSpec(p0.node_id, "threads", [1, 4, 8, 16, 32], default_idx=3, scope="cpu"))
            knobs.append(KnobSpec(p0.node_id, "cache_max_n", [0, 1024, 4096], default_idx=2, scope="cpu"))
            knobs.append(KnobSpec(p0.node_id, "simd_width", [1, 8], default_idx=1, scope="cpu"))
            knobs.append(KnobSpec(p0.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cpu"))
        return knobs

    if all_contracts and contract_folds:
        _p2_1b = ("i8", "f8e4m3", "f8e5m2")
        _p2_2b = ("bf16", "f16")
        all_1b_p2 = all(
            tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype in _p2_1b
            and (
                tp.input_map[tp.contracts[c.node_id].rhs_tensor].dtype == tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype
                or {tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype, tp.input_map[tp.contracts[c.node_id].rhs_tensor].dtype} <= {"f8e4m3", "f8e5m2"}
            )
            for c in all_contracts
        )
        all_low_p2 = all_1b_p2 or all(
            tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype in _p2_2b
            and tp.input_map[tp.contracts[c.node_id].rhs_tensor].dtype == tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype
            for c in all_contracts
        )
        if target in ("cuda", "rocm"):
            if target == "rocm":
                knobs.append(KnobSpec(p0.node_id, "wave_size", [64, 32], default_idx=0, scope="rocm"))
                knobs.append(KnobSpec(p0.node_id, "warps", [2, 4], default_idx=1, scope="rocm"))
            else:
                knobs.append(KnobSpec(p0.node_id, "warps", [2, 4, 8], default_idx=1, scope="cuda"))
            knobs.append(KnobSpec(p0.node_id, "tile_m", [16, 32, 64, 128] if target == "cuda" else [16, 32, 64], default_idx=1, scope=target))
            for f in contract_folds:
                knobs.append(KnobSpec(f.node_id, "tile_chunk", [32, 64] if target == "rocm" else [16, 32, 64, 128], default_idx=1, scope=target))
                knobs.append(KnobSpec(f.node_id, "pipe_stages", [1, 2, 3, 4], default_idx=1, scope=target))
                knobs.append(KnobSpec(f.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope=target))
            for c in all_contracts:
                knobs.append(KnobSpec(c.node_id, "tile_k", [32, 64] if all_1b_p2 else [16, 32, 64], default_idx=1, scope=target))
                knobs.append(KnobSpec(c.node_id, "swz_B", [0, 2, 3, 4, 5], default_idx=4, scope=target))
                knobs.append(KnobSpec(c.node_id, "mma_order", ["row", "snake"], default_idx=0, scope=target))
                knobs.append(KnobSpec(c.node_id, "unroll", [1, 2, 4], default_idx=2, scope=target))
            # v0.3 Tensor Core + native SMEM + persistent CTA knobs for Pattern 2 (v0.2 compat at idx 0!)
            if all_low_p2:
                c0_p2 = all_contracts[0].node_id
                knobs.append(KnobSpec(c0_p2, "mma_mode", ["fma", "tc_mma"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                if not all_1b_p2:
                    knobs.append(KnobSpec(c0_p2, "smem_prec", ["f32", "native"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                knobs.append(KnobSpec(p0.node_id, "cta_order", ["row", "persistent"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
                for f in contract_folds:
                    knobs.append(KnobSpec(f.node_id, "split_v", [1, 2, 4], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
        else:
            knobs.append(KnobSpec(p0.node_id, "threads", [1, 4, 8, 16, 32], default_idx=3, scope="cpu"))
            knobs.append(KnobSpec(p0.node_id, "tile_m", [4, 8, 16, 32], default_idx=2, scope="cpu"))
            for f in contract_folds:
                knobs.append(KnobSpec(f.node_id, "tile_chunk", [16, 32, 64, 128], default_idx=2, scope="cpu"))
                knobs.append(KnobSpec(f.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cpu"))
            for c in all_contracts:
                knobs.append(KnobSpec(c.node_id, "tile_k", [16, 32, 64, 128], default_idx=2, scope="cpu"))
                knobs.append(KnobSpec(c.node_id, "simd_width", [1, 8], default_idx=1, scope="cpu"))
                knobs.append(KnobSpec(c.node_id, "prefetch", [0, 1], default_idx=1, scope="cpu"))
        return knobs

    # Pattern 1: N-D Row-Block (0+ non-contract tile_folds + 0+ inner par loops)
    if target in ("cuda", "rocm"):
        if target == "rocm":
            knobs.append(KnobSpec(p0.node_id, "wave_size", [64, 32], default_idx=0, scope="rocm"))
        knobs.append(KnobSpec(p0.node_id, "block_size", [64, 128, 256, 512], default_idx=2, scope=target))
        knobs.append(KnobSpec(p0.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope=target))
        has_low_p1 = any(p.dtype in ("bf16", "f16") for p in tp.program.all_params())
        vec_dom_p1 = [1, 2, 4, 8] if has_low_p1 else [1, 2, 4]
        for st in inner_body:
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                f = st.rhs
                knobs.append(KnobSpec(f.node_id, "reduce_mode", ["warp_shfl", "smem_tree"], default_idx=0, scope=target))
                knobs.append(KnobSpec(f.node_id, "vec_width", vec_dom_p1, default_idx=2, scope=target))
                knobs.append(KnobSpec(f.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope=target))
                knobs.append(KnobSpec(f.node_id, "unroll", [1, 2, 4], default_idx=1, scope=target))
            elif isinstance(st, ParStmt):
                has_atomic_in_par = any(isinstance(ist, StoreStmt) and ist.is_atomic for ist in st.body)
                knobs.append(KnobSpec(
                    st.node_id, "vec_width", vec_dom_p1,
                    default_idx=0 if has_atomic_in_par else 2,
                    scope=target,
                    is_v03_ext=has_atomic_in_par, v02_compat_idx=0,
                ))
                knobs.append(KnobSpec(st.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope=target))
                knobs.append(KnobSpec(st.node_id, "unroll", [1, 2, 4], default_idx=1, scope=target))
        # Append v0.3 extension knobs AFTER all v0.2 Pattern-1 knobs so legacy vector indices 0..k-1 are preserved!
        is_pure_1d_ew = (
            len(outer_pars) == 1
            and not any(isinstance(st, ParStmt) for st in inner_body)
            and not any(isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) for st in inner_body)
            and not any(find_contracts_in_stmt(st) for st in inner_body)
        )
        if is_pure_1d_ew:
            p_dts = [p.dtype for p in tp.program.all_params() if p.shape]
            has_1b_ew = any(dt in ("f8e4m3", "f8e5m2", "i8", "u8") for dt in p_dts)
            has_2b_ew = any(dt in ("bf16", "f16") for dt in p_dts)
            ew_vw_dom = [1, 2, 4, 8, 16] if has_1b_ew else ([1, 2, 4, 8] if has_2b_ew else [1, 2, 4])
            ew_vw_def = 2  # default vec_width=4 (128-bit float4 for f32, 64-bit uint2 for bf16/f16)
            if p_dts and all(dt in ("bf16", "f16") for dt in p_dts) and 8 in ew_vw_dom:
                ew_vw_def = ew_vw_dom.index(8)
            elif p_dts and all(dt in ("f8e4m3", "f8e5m2", "i8", "u8") for dt in p_dts) and 16 in ew_vw_dom:
                ew_vw_def = ew_vw_dom.index(16)
            knobs.append(KnobSpec(p0.node_id, "vec_width", ew_vw_dom, default_idx=ew_vw_def, scope=target, is_v03_ext=True, v02_compat_idx=0))
            knobs.append(KnobSpec(p0.node_id, "elems_per_thread", [1, 2, 4], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
            knobs.append(KnobSpec(p0.node_id, "grid_mode", ["exact", "grid_stride_sm", "grid_stride_2x", "grid_stride_4x"], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
            knobs.append(KnobSpec(p0.node_id, "unroll", [1, 2, 4], default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0))
        elif len(outer_pars) == 1:
            knobs.append(KnobSpec(
                p0.node_id, "rows_per_cta", [1, 4, 8, 16],
                default_idx=0, scope=target, is_v03_ext=True, v02_compat_idx=0,
            ))
    else:
        knobs.append(KnobSpec(p0.node_id, "threads", [1, 4, 8, 16, 32], default_idx=3, scope="cpu"))
        for st in inner_body:
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr):
                f = st.rhs
                knobs.append(KnobSpec(f.node_id, "unroll", [1, 2, 4], default_idx=2, scope="cpu"))
                knobs.append(KnobSpec(f.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cpu"))
            elif isinstance(st, ParStmt):
                knobs.append(KnobSpec(st.node_id, "unroll", [1, 2, 4], default_idx=2, scope="cpu"))
    return knobs


def derive_schedule_schema(tp: TypedProgram, target: str = "cuda", prune_inactive: bool = True) -> ScheduleSchema:
    """Derive a per-node ScheduleSchema and automatically eliminate inactive coordinates!"""
    raw_knobs = _candidate_knobs(tp, target)
    if not prune_inactive:
        return ScheduleSchema(tp.program.name, target, raw_knobs)

    # Probe every knob across its domain against lowered executable KernelIR!
    # Include a high-perf multi-warp TC probe point so conditionally active v0.3 knobs
    # (e.g. `smem_prec`, `mma_shape`, `frag_reuse`, `epilogue_mode`, `split_k`, `tile_q`) are discovered.
    base_default = {k.key: k.values[k.default_idx] for k in raw_knobs}
    base_min = {k.key: k.values[0] for k in raw_knobs}
    base_max = {k.key: k.values[-1] for k in raw_knobs}
    base_hp = dict(base_default)
    for k in raw_knobs:
        if k.field == "mma_mode" and "tc_mma" in k.values:
            base_hp[k.key] = "tc_mma"
        elif k.field == "smem_prec" and "native" in k.values:
            base_hp[k.key] = "native"
        elif k.field in ("tile_m", "tile_n") and 64 in k.values:
            base_hp[k.key] = 64
        elif k.field in ("warps_m", "warps_n") and 2 in k.values:
            base_hp[k.key] = 2
        elif k.field == "pipe_stages" and 2 in k.values:
            base_hp[k.key] = 2
        elif k.field == "tile_q" and 16 in k.values:
            base_hp[k.key] = 16
        elif k.field == "grid_mode" and "grid_stride_sm" in k.values:
            base_hp[k.key] = "grid_stride_sm"
    base_hp_reg = dict(base_hp)
    for k in raw_knobs:
        if k.field == "q_resident" and "reg" in k.values:
            base_hp_reg[k.key] = "reg"
        elif k.field == "head_dim_tile" and 64 in k.values:
            base_hp_reg[k.key] = 64
        elif k.field == "tile_chunk" and 32 in k.values:
            base_hp_reg[k.key] = 32
    # Probe bases pinned to v0.2 semantics (all v0.3 extension knobs fixed at `v02_compat_idx`,
    # e.g. `mma_mode="fma"`, `rows_per_cta=1`, `tile_q=1`) so historically active v0.2 coordinates
    # such as `c0.mma_order` on BF16 FLCE are ALWAYS discovered under legacy FMA configurations!
    v02_bases = []
    for base in (base_default, base_min, base_max):
        b = dict(base)
        for rk in raw_knobs:
            if rk.is_v03_ext:
                b[rk.key] = rk.values[rk.v02_compat_idx]
        v02_bases.append(b)
    probe_bases = (base_default, base_min, base_max, base_hp, base_hp_reg, *v02_bases)

    active_v02: List[KnobSpec] = []
    active_v03: List[KnobSpec] = []
    pruned: List[str] = []
    any_lower_succeeded = False
    first_compile_err: Optional[BeanCompileError] = None

    for k in raw_knobs:
        if k.limit <= 1:
            pruned.append(k.key)
            continue
        is_active = False
        knob_lower_ok = False
        for base in probe_bases:
            fps = set()
            for v in k.values:
                s = dict(base)
                s[k.key] = v
                try:
                    km = lower_typed_program(tp, target, s, [0] * len(raw_knobs))
                except BeanCompileError as exc:
                    if first_compile_err is None:
                        first_compile_err = exc
                    continue
                knob_lower_ok = True
                any_lower_succeeded = True
                fps.add(kernel_ir_fingerprint(km))
            if len(fps) > 1:
                is_active = True
                break
        if not is_active:
            # Never prune mandatory structural knobs (e.g. `p0.threads`, `p0.block_size`) when
            # lowering failed on every value due to an unsupported native op; otherwise downstream
            # callers unpacking the schema hit KeyError instead of a structured BeanCompileError.
            if not knob_lower_ok and k.field in ("threads", "block_size", "wave_size"):
                if k.is_v03_ext:
                    active_v03.append(k)
                else:
                    active_v02.append(k)
                continue
            pruned.append(k.key)
            continue
        if k.is_v03_ext:
            active_v03.append(k)
        elif k.field == "vec_width":
            # Check if this `vec_width` knob was already active in v0.2 (f32-only, rows_per_cta=1).
            was_v02_active = False
            v02_vals = [v for v in k.values if v in (1, 2, 4)]
            for b in v02_bases:
                fps_v02 = set()
                has_lowp_vec = False
                for v in v02_vals:
                    s = dict(b)
                    s[k.key] = v
                    try:
                        km_v = lower_typed_program(tp, target, s, [0] * len(raw_knobs))
                    except BeanCompileError:
                        continue
                    fps_v02.add(kernel_ir_fingerprint(km_v))
                    if v > 1 and _kir_has_lowp_vec_pack(km_v.body):
                        has_lowp_vec = True
                if len(fps_v02) > 1 and not has_lowp_vec:
                    was_v02_active = True
                    break
            if was_v02_active:
                active_v02.append(k)
            else:
                active_v03.append(k)
        else:
            active_v02.append(k)

    # If NO probe point lowered cleanly (e.g. unsupported native op on this target),
    # preserve the full unpruned schema defaults so downstream lowering raises the real
    # structured `BeanCompileError` rather than `KeyError: 'p0.threads'` / `'p0.block_size'`.
    if not any_lower_succeeded and raw_knobs:
        return ScheduleSchema(tp.program.name, target, raw_knobs, pruned_knobs=[])

    active = active_v02 + active_v03
    legacy_dim = len(active_v02) if active_v03 else None
    legacy_tail = [k.v02_compat_idx for k in active_v03] if active_v03 else []
    return ScheduleSchema(
        tp.program.name, target, active, pruned_knobs=pruned,
        legacy_v02_dim=legacy_dim, legacy_v02_tail=legacy_tail,
    )
