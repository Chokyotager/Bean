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
from typing import Any, Dict, List, Tuple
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


@dataclass
class KnobSpec:
    node_id: str
    field: str
    values: List[Any]
    default_idx: int = 0
    scope: str = "shared"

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

    @property
    def dim(self) -> int:
        return len(self.knobs)

    def default_vector(self) -> List[int]:
        return [k.default_idx for k in self.knobs]

    def unpack(self, q: List[int]) -> Dict[str, Any]:
        if len(q) != len(self.knobs):
            raise ValueError(f"Schedule vector length {len(q)} != schema dim {len(self.knobs)}")
        return {k.key: k.values[idx % k.limit] for idx, k in zip(q, self.knobs)}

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
        s = self.unpack(q)
        key_idx = {k.key: i for i, k in enumerate(self.knobs)}
        out = list(q)

        # Rule 1: If `c*.swz_B` exceeds log2(`c*.tile_k`), clamp to effective max bit width
        for k in self.knobs:
            if k.field == "swz_B":
                tk_key = f"{k.node_id}.tile_k"
                if tk_key in s:
                    log2_bk = int(s[tk_key]).bit_length() - 1
                    eff_b = min(int(s[k.key]), log2_bk)
                    # Snap to largest value <= eff_b in domain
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

        return out

    def summary(self, q: List[int]) -> str:
        s = self.unpack(q)
        return " ".join(f"{k}={v}" for k, v in s.items())


def _candidate_knobs(tp: TypedProgram, target: str) -> List[KnobSpec]:
    """Generate candidate per-node knobs strictly from TypedProgram AST structure."""
    prog = tp.program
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
            all_low_prec = (
                len(contracts) > 0
                and all(tp.input_map[tp.contracts[c.node_id].lhs_tensor].dtype in ("bf16", "f16") for c in contracts)
            )
            if target in ("cuda", "rocm"):
                if target == "rocm":
                    knobs.append(KnobSpec(p0.node_id, "wave_size", [64, 32], default_idx=0, scope="rocm"))
                knobs.append(KnobSpec(p_m.node_id, "tile_m", [8, 16, 32], default_idx=1, scope=target))
                knobs.append(KnobSpec(p1.node_id, "tile_n", [8, 16, 32], default_idx=1, scope=target))
                knobs.append(KnobSpec(p1.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope=target))
                if len(contracts) == 0 and len(leaf_chain) == 2:
                    has_low = any(p.dtype in ("bf16", "f16") for p in tp.program.all_params())
                    knobs.append(KnobSpec(p1.node_id, "vec_width", [1, 2, 4, 8] if has_low else [1, 2, 4], default_idx=0, scope=target))
                for ci_i, c in enumerate(contracts):
                    if all_low_prec and ci_i == 0:
                        knobs.append(KnobSpec(c.node_id, "mma_mode", ["fma", "tc_mma"], default_idx=1, scope=target))
                    knobs.append(KnobSpec(c.node_id, "tile_k", [16, 32, 64], default_idx=1, scope=target))
                    knobs.append(KnobSpec(c.node_id, "swz_B", [0, 2, 3, 4, 5], default_idx=4, scope=target))
                    knobs.append(KnobSpec(c.node_id, "unroll", [1, 2, 4], default_idx=2, scope=target))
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
        else:
            knobs.append(KnobSpec(p0.node_id, "threads", [1, 4, 8, 16, 32], default_idx=3, scope="cpu"))
            for f in vec_folds:
                knobs.append(KnobSpec(f.node_id, "tile_chunk", [16, 32, 64], default_idx=1, scope="cpu"))
        return knobs

    # Pattern 2: 1D par with a scalar contracting tile_fold
    all_contracts = find_contracts_in_stmt(p0)
    if all_contracts:
        contract_folds = [
            st.rhs for st in inner_body
            if isinstance(st, LetStmt) and isinstance(st.rhs, TileFoldExpr) and find_contracts_in_expr(st.rhs)
        ]
        if target in ("cuda", "rocm"):
            if target == "rocm":
                knobs.append(KnobSpec(p0.node_id, "wave_size", [64, 32], default_idx=0, scope="rocm"))
                knobs.append(KnobSpec(p0.node_id, "warps", [2, 4], default_idx=1, scope="rocm"))
            else:
                knobs.append(KnobSpec(p0.node_id, "warps", [2, 4, 8], default_idx=1, scope="cuda"))
            knobs.append(KnobSpec(p0.node_id, "tile_m", [16, 32, 64], default_idx=1, scope=target))
            for f in contract_folds:
                knobs.append(KnobSpec(f.node_id, "tile_chunk", [32, 64] if target == "rocm" else [16, 32, 64], default_idx=1, scope=target))
                knobs.append(KnobSpec(f.node_id, "pipe_stages", [1, 2], default_idx=1, scope=target))
                knobs.append(KnobSpec(f.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope=target))
            for c in all_contracts:
                knobs.append(KnobSpec(c.node_id, "tile_k", [16, 32, 64], default_idx=1, scope=target))
                knobs.append(KnobSpec(c.node_id, "swz_B", [0, 2, 3, 4, 5], default_idx=4, scope=target))
                knobs.append(KnobSpec(c.node_id, "mma_order", ["row", "snake"], default_idx=0, scope=target))
                knobs.append(KnobSpec(c.node_id, "unroll", [1, 2, 4], default_idx=2, scope=target))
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
        if len(outer_pars) == 1:
            knobs.append(KnobSpec(p0.node_id, "rows_per_cta", [1, 4, 8, 16], default_idx=0, scope=target))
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
                knobs.append(KnobSpec(st.node_id, "vec_width", vec_dom_p1, default_idx=2, scope=target))
                knobs.append(KnobSpec(st.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope=target))
                knobs.append(KnobSpec(st.node_id, "unroll", [1, 2, 4], default_idx=1, scope=target))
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
    # Also test at min/max probe points so conditionally active knobs (e.g. `mma_order` when
    # `tile_chunk == 64`, or FMA tile knobs when `mma_mode == 'fma'`) are retained while dead knobs are pruned!
    base_default = {k.key: k.values[k.default_idx] for k in raw_knobs}
    base_min = {k.key: k.values[0] for k in raw_knobs}
    base_max = {k.key: k.values[-1] for k in raw_knobs}

    active: List[KnobSpec] = []
    pruned: List[str] = []

    for k in raw_knobs:
        if k.limit <= 1:
            pruned.append(k.key)
            continue
        is_active = False
        for base in (base_default, base_min, base_max):
            fps = set()
            for v in k.values:
                s = dict(base)
                s[k.key] = v
                km = lower_typed_program(tp, target, s, [0] * len(raw_knobs))
                fps.add(kernel_ir_fingerprint(km))
            if len(fps) > 1:
                is_active = True
                break
        if is_active:
            active.append(k)
        else:
            pruned.append(k.key)

    return ScheduleSchema(tp.program.name, target, active, pruned_knobs=pruned)
