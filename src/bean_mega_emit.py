"""Bean v0.4 Persistent Megakernel CUDA Emitter (`bean_mega_emit.py`).

Composes independently lowered Bean CUDA device tiles (`emit_cuda_device_tile`)
into a single persistent `__global__` CUDA megakernel supporting:
  - Configurable `num_ctas`, uniform CTA `block_threads`, aligned dynamic SMEM
    (with `cudaFuncSetAttribute` opt-in above 48 KiB),
  - Three persistent scheduling policies (`static`, `dynamic_ready`, `work_steal`)
    plus automatic safe multi-kernel fallback when cooperative SM residency is
    unavailable,
  - `tile_local` same-CTA fusion and cross-CTA `tile_dep` GPU-scope
    release/acquire synchronisation (`__threadfence()` + `atomicAdd` release,
    `atomicAdd(..., 0)` acquire wait),
  - Bounded native layer loops (`for (int layer = 0; layer < NUM_LAYERS; ++layer)`)
    over weight-pointer arrays (`const T* const*`) and KV-cache pointer arrays
    with monotonic per-layer counter epochs (zero cross-layer reset races, zero
    code duplication across layers),
  - Optional per-task `clock64()` GPU telemetry (`enable_telemetry=True`),
  - Stable `extern "C" int bean_launch_mega_<name>(...)` ABI returning `0` on
    success and non-zero error codes on validation/launch failures,
  - Exact schedule/dependency/counter/access metadata for `bean_mega_verify.py`
    and `Bean.Verified.MegaSound`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from bean_ast import Param, parse_bean_file, parse_bean_source
from bean_mega_footprint import (
    check_intra_node_write_disjointness,
    derive_stage_memory_footprints,
    derive_tile_memory_footprints,
    prove_tile_local_locality,
    prove_universal_intra_node_disjointness,
)
from bean_mega_ir import (
    BufferBinding,
    MegaBuffer,
    MegaEdge,
    MegaExternNode,
    MegaGraph,
    MegaLayerLoop,
    MegaNode,
    MegaParamTableLoop,
    MegaIRValidationError,
)
from bean_mega_plan import (
    MegaHybridExecutionPlan,
    MegaHybridSegment,
    build_hybrid_dependency_dag,
    plan_mega_hybrid_graph,
)
from bean_typecheck import typecheck_program


def _c_scalar_dtype(dt: str) -> str:
    if dt in ("f32",):
        return "float"
    if dt in ("bf16", "f16"):
        return "unsigned short"
    if dt in ("f8e4m3", "f8e5m2", "u8", "i4x2", "f4e2m1x2"):
        return "unsigned char"
    if dt in ("i8",):
        return "signed char"
    if dt in ("i32",):
        return "int"
    if dt in ("u32",):
        return "unsigned int"
    if dt in ("u64",):
        return "unsigned long long"
    return "float"


def _eval_dim_val(v: Any, dims: Dict[str, int]) -> int:
    if isinstance(v, int):
        return int(v)
    s = str(v).strip()
    if s.lstrip("-").isdigit():
        return int(s)
    if s in dims:
        return int(dims[s])
    # Support simple cdiv(A, B) or arithmetic expressions over dims
    safe_ns: Dict[str, Any] = {
        "__builtins__": {},
        "cdiv": lambda a, b: (int(a) + int(b) - 1) // max(1, int(b)),
        "max": max,
        "min": min,
    }
    safe_ns.update({k: int(val) for k, val in dims.items()})
    s_int = s.replace("//", "/").replace("/", "//")
    return int(eval(s_int, safe_ns, {}))


def _load_node_program(node: MegaNode, dtype_map_override: Optional[Dict[str, str]] = None):
    if node.bean_source:
        prog = parse_bean_source(node.bean_source)
    elif node.bean_path:
        prog = parse_bean_file(node.bean_path)
    else:
        raise MegaIRValidationError(f"Node {node.node_id!r} has neither bean_source nor bean_path")
    dmap = dict(node.dtype_map)
    if dtype_map_override:
        dmap.update(dtype_map_override)
    if dmap:
        from dataclasses import replace as _dc_replace
        new_inputs = [
            _dc_replace(p, dtype=dmap[p.name]) if p.name in dmap else p for p in prog.inputs
        ]
        new_outputs = [
            _dc_replace(p, dtype=dmap[p.name]) if p.name in dmap else p for p in prog.outputs
        ]
        prog = _dc_replace(prog, inputs=new_inputs, outputs=new_outputs)
    return prog


@dataclass
class MegaEmitResult:
    """Complete emitted megakernel artefact plus exact compositional verification tables."""

    graph_name: str
    graph_fingerprint: str
    kernel_name: str
    launcher_name: str
    cu_source: str
    cu_sha256: str
    scheduling_mode: str
    block_threads: int
    required_smem_bytes: int
    num_ctas: int
    num_counters: int
    total_tasks: int
    tile_contracts: Dict[str, Dict[str, Any]]
    tile_kir_fingerprints: Dict[str, str]
    tile_sources: Dict[str, str]
    tile_modules: Dict[str, Any]                # op_name -> (BeanProgram, KernelModule)
    # Concrete schedule/dependency/counter/access tables (materialized for small graphs / legacy checks)
    tasks: List[Dict[str, Any]] = field(default_factory=list)
    deps: List[Dict[str, Any]] = field(default_factory=list)
    counters: List[Dict[str, Any]] = field(default_factory=list)
    accesses: List[Dict[str, Any]] = field(default_factory=list)
    layer_spec: Optional[Dict[str, Any]] = None
    # Compact O(|V|+|E|) symbolic stage/edge/counter/footprint tables (scales to Llama-3 8B 32L!)
    sym_stages: List[Dict[str, Any]] = field(default_factory=list)
    sym_edges: List[Dict[str, Any]] = field(default_factory=list)
    sym_counters: List[Dict[str, Any]] = field(default_factory=list)
    sym_footprints: List[Dict[str, Any]] = field(default_factory=list)
    sym_layer_spec: Optional[Dict[str, Any]] = None
    sym_layer_loops: List[Dict[str, Any]] = field(default_factory=list)
    concrete_tables_materialized: bool = True
    abi_buffer_order: Tuple[str, ...] = ()
    abi_dim_order: Tuple[str, ...] = ()
    enable_telemetry: bool = False
    demoted_tile_local_edges: Tuple[str, ...] = ()
    # P1-9: CTA-local SMEM slice handoff metadata
    max_tile_smem_bytes: int = 0
    tile_local_handoff_plan: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    smem_handoff_tile_sources: Dict[str, str] = field(default_factory=dict)
    smem_elided_buffers: Tuple[str, ...] = ()
    total_gmem_bytes_saved: int = 0
    # P1-10: DAG-wide ready-queue / work-steal scheduler & deterministic Split-K metadata
    ready_queue_spec: Optional[Dict[str, Any]] = None
    required_work_cursors: int = 0
    split_k_expansions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # P2-12: Mutable weights & bounded heterogeneous parameter-table loops
    sym_param_table_loops: List[Dict[str, Any]] = field(default_factory=list)
    # Surgical Additions 3 & 4: Static scheduler SMEM accounting & chunked tile claims
    scheduler_static_smem_bytes: int = 0
    claim_chunk_size: int = 1


def _kexpr_struct_key(e: Any) -> Any:
    """Canonical structural equality key for KernelIR expressions (used by P0-1 in-place analysis)."""
    from bean_kir import KArrayRef, KBinOp, KFma, KLetExpr, KLit, KLoadGmem, KLoadSmem, KSafeIdx, KSelect, KUnOp, KVar
    if e is None:
        return None
    if isinstance(e, KLit):
        return ("lit", e.value, getattr(e, "dtype", ""))
    if isinstance(e, KVar):
        return ("var", e.name, getattr(e, "dtype", ""))
    if isinstance(e, KArrayRef):
        return ("arr", e.arr, _kexpr_struct_key(e.idx))
    if isinstance(e, KBinOp):
        lk = _kexpr_struct_key(e.lhs)
        rk = _kexpr_struct_key(e.rhs)
        if e.op in ("+", "*", "&", "|", "^", "==", "!="):
            if repr(rk) < repr(lk):
                lk, rk = rk, lk
        return ("bin", e.op, lk, rk)
    if isinstance(e, KUnOp):
        return ("un", e.op, _kexpr_struct_key(e.arg))
    if isinstance(e, KFma):
        return ("fma", _kexpr_struct_key(e.a), _kexpr_struct_key(e.b), _kexpr_struct_key(e.c))
    if isinstance(e, KSafeIdx):
        return ("sidx", e.op, _kexpr_struct_key(e.expr), _kexpr_struct_key(e.bound_expr))
    if isinstance(e, KSelect):
        return ("sel", _kexpr_struct_key(e.cond), _kexpr_struct_key(e.true_val), _kexpr_struct_key(e.false_val))
    if isinstance(e, KLetExpr):
        return ("let", tuple((nm, _kexpr_struct_key(v)) for nm, v in e.bindings), _kexpr_struct_key(e.body))
    if isinstance(e, KLoadGmem):
        return ("ldg", e.tensor, _kexpr_struct_key(e.offset_u64))
    if isinstance(e, KLoadSmem):
        return ("lds", e.smem, _kexpr_struct_key(e.offset))
    return ("raw", type(e).__name__, repr(e))


def _kexpr_subst_vars(e: Any, env: Dict[str, Any]) -> Any:
    """Substitute immutable local scalar bindings into a KernelIR address expression."""
    from dataclasses import replace as _dc_replace
    from bean_kir import KBinOp, KFma, KLit, KSafeIdx, KSelect, KUnOp, KVar
    if e is None:
        return None
    if isinstance(e, KVar):
        return env.get(e.name, e)
    if isinstance(e, KLit):
        return e
    if isinstance(e, KBinOp):
        return _dc_replace(e, lhs=_kexpr_subst_vars(e.lhs, env), rhs=_kexpr_subst_vars(e.rhs, env))
    if isinstance(e, KUnOp):
        return _dc_replace(e, arg=_kexpr_subst_vars(e.arg, env))
    if isinstance(e, KFma):
        return _dc_replace(e, a=_kexpr_subst_vars(e.a, env), b=_kexpr_subst_vars(e.b, env), c=_kexpr_subst_vars(e.c, env))
    if isinstance(e, KSafeIdx):
        return _dc_replace(e, expr=_kexpr_subst_vars(e.expr, env), bound_expr=_kexpr_subst_vars(e.bound_expr, env))
    if isinstance(e, KSelect):
        return _dc_replace(
            e,
            cond=_kexpr_subst_vars(e.cond, env),
            true_val=_kexpr_subst_vars(e.true_val, env),
            false_val=_kexpr_subst_vars(e.false_val, env),
        )
    return e


def _kexpr_collect_loads_gmem(e: Any, target_tensors: Set[str], env: Dict[str, Any], out: List[Tuple[str, Any]]) -> None:
    """Recursively collect every `KLoadGmem` on `target_tensors` with substituted offset expression."""
    from bean_kir import KBinOp, KFma, KLetExpr, KLoadGmem, KSafeIdx, KSelect, KUnOp
    if e is None:
        return
    if isinstance(e, KLoadGmem):
        _kexpr_collect_loads_gmem(e.offset_u64, target_tensors, env, out)
        if e.tensor in target_tensors:
            out.append((e.tensor, _kexpr_subst_vars(e.offset_u64, env)))
        return
    if isinstance(e, KBinOp):
        _kexpr_collect_loads_gmem(e.lhs, target_tensors, env, out)
        _kexpr_collect_loads_gmem(e.rhs, target_tensors, env, out)
    elif isinstance(e, KUnOp):
        _kexpr_collect_loads_gmem(e.arg, target_tensors, env, out)
    elif isinstance(e, KFma):
        _kexpr_collect_loads_gmem(e.a, target_tensors, env, out)
        _kexpr_collect_loads_gmem(e.b, target_tensors, env, out)
        _kexpr_collect_loads_gmem(e.c, target_tensors, env, out)
    elif isinstance(e, KSafeIdx):
        _kexpr_collect_loads_gmem(e.expr, target_tensors, env, out)
        _kexpr_collect_loads_gmem(e.bound_expr, target_tensors, env, out)
    elif isinstance(e, KSelect):
        _kexpr_collect_loads_gmem(e.cond, target_tensors, env, out)
        _kexpr_collect_loads_gmem(e.true_val, target_tensors, env, out)
        _kexpr_collect_loads_gmem(e.false_val, target_tensors, env, out)
    elif isinstance(e, KLetExpr):
        sub_env = dict(env)
        for nm, val_e in e.bindings:
            _kexpr_collect_loads_gmem(val_e, target_tensors, sub_env, out)
            sub_env[nm] = _kexpr_subst_vars(val_e, sub_env)
        _kexpr_collect_loads_gmem(e.body, target_tensors, sub_env, out)
    else:
        for attr in ("lhs", "rhs", "arg", "cond", "t_val", "f_val", "offset_u64", "val", "init", "idx"):
            sub = getattr(e, attr, None)
            if sub is not None and not isinstance(sub, (int, float, str, bool)):
                _kexpr_collect_loads_gmem(sub, target_tensors, env, out)


def analyze_inplace_kir_safety(
    km: Any,
    aliased_pairs: Sequence[Tuple[str, str]],
    *,
    tile_contained: bool,
    grid_vals: Tuple[int, int, int] = (1, 1, 1),
    intra_node_writes_disjoint: bool = True,
) -> Dict[str, Any]:
    """Prove per-thread read/write ownership, ordering & intra/inter-warp safety for in-place mutations (P0-1).

    Tile-local footprint containment alone is INSUFFICIENT because distinct threads/warps
    within the same CTA can race on permutations (e.g. `A[i] := A[N - 1 - i]`) or shifts
    (`A[i] := A[i + 1]`). This analyzer establishes one of two sound safety witnesses:
      1. **Pointwise per-thread ownership**: every load from `in_param` and every store to
         `out_param` occurs in the same enclosing loop/branch scope with structurally identical
         per-thread address expression, with all loads strictly preceding stores to that address,
         AND disjoint per-thread writes (no two threads write the same address).
      2. **Proven CTA snapshot + barrier**: every load from `in_param` executes strictly BEFORE
         a CTA-uniform `KCtaBarrier` (`__syncthreads()`), every store to `out_param` executes
         strictly AFTER that `KCtaBarrier`, AND the access is proven single-CTA / tile-contained
         (no cross-CTA overlap; e.g. `tile_contained=True` and `intra_node_writes_disjoint=True`).
    Otherwise fails closed (`is_safe = False`).
    """
    from bean_kir import (
        KAssign, KBinOp, KBlockReduce, KCtaBarrier, KDeclScalar, KIf, KLit, KLoop,
        KMonoidCombine, KMonoidInit, KStoreGmem, KUnOp, KVar, KVecLoadPack, KVecStorePack,
        KWarpReduce,
    )
    if not aliased_pairs:
        return {
            "is_safe": True,
            "mode": "none",
            "thread_ownership_safe": True,
            "snapshot_barrier_valid": True,
            "reasons": [],
        }

    _BASE_NONNEG_VARS = frozenset({
        "threadIdx.x", "threadIdx.y", "threadIdx.z",
        "blockIdx.x", "blockIdx.y", "blockIdx.z",
        "blockDim.x", "blockDim.y", "blockDim.z",
        "gridDim.x", "gridDim.y", "gridDim.z",
    })

    def _scopes_mutually_exclusive(s1: Tuple[str, ...], s2: Tuple[str, ...]) -> bool:
        for a, b in zip(s1, s2):
            if a == b:
                continue
            if a.startswith("if") and b.startswith("if") and ":" in a and ":" in b:
                ka, ba = a.split(":", 1)
                kb, bb = b.split(":", 1)
                if ka == kb and {ba, bb} == {"then", "else"}:
                    return True
            return False
        return False

    def _norm_int_key(e: Any) -> Any:
        """Dtype-normalized structural key for integer offset/bound matching."""
        if e is None:
            return None
        if isinstance(e, KLit):
            if isinstance(e.value, int) and not isinstance(e.value, bool):
                return ("ilit", int(e.value))
            return ("lit", e.value, getattr(e, "dtype", ""))
        if isinstance(e, KVar):
            return ("ivar", e.name)
        if isinstance(e, KBinOp):
            lk = _norm_int_key(e.lhs)
            rk = _norm_int_key(e.rhs)
            if e.op in ("+", "*", "&", "|", "^", "==", "!="):
                if repr(rk) < repr(lk):
                    lk, rk = rk, lk
            return ("bin", e.op, lk, rk)
        if isinstance(e, KUnOp):
            return ("un", e.op, _norm_int_key(e.arg))
        return _kexpr_struct_key(e)

    def _is_zero_lit(e: Any) -> bool:
        return isinstance(e, KLit) and isinstance(e.value, int) and not isinstance(e.value, bool) and int(e.value) == 0

    def _is_proven_nonneg(e: Any, nonneg_vars: FrozenSet[str]) -> bool:
        """Conservatively return True iff integer KExpr `e` is provably >= 0 across all threads/CTAs."""
        if isinstance(e, KLit):
            return isinstance(e.value, int) and not isinstance(e.value, bool) and int(e.value) >= 0
        if isinstance(e, KVar):
            return e.name in nonneg_vars
        if isinstance(e, KBinOp):
            if e.op in ("+", "*"):
                return _is_proven_nonneg(e.lhs, nonneg_vars) and _is_proven_nonneg(e.rhs, nonneg_vars)
            if e.op in (">>", "<<", "/"):
                if isinstance(e.rhs, KLit) and isinstance(e.rhs.value, int) and not isinstance(e.rhs.value, bool):
                    rv = int(e.rhs.value)
                    if e.op == "/" and rv > 0:
                        return _is_proven_nonneg(e.lhs, nonneg_vars)
                    if e.op in (">>", "<<") and 0 <= rv <= 30:
                        return _is_proven_nonneg(e.lhs, nonneg_vars)
                return False
            if e.op == "%":
                if isinstance(e.rhs, KLit) and isinstance(e.rhs.value, int) and not isinstance(e.rhs.value, bool) and int(e.rhs.value) > 0:
                    return _is_proven_nonneg(e.lhs, nonneg_vars)
                return False
        return False

    def _is_proven_pos_step(e: Any, nonneg_vars: FrozenSet[str]) -> bool:
        """Conservatively return True iff loop step `e` is provably > 0."""
        if isinstance(e, KLit):
            return isinstance(e.value, int) and not isinstance(e.value, bool) and int(e.value) > 0
        if isinstance(e, KVar):
            return e.name in ("blockDim.x", "blockDim.y", "blockDim.z", "gridDim.x", "gridDim.y", "gridDim.z")
        if isinstance(e, KBinOp) and e.op == "*":
            return _is_proven_pos_step(e.lhs, nonneg_vars) and _is_proven_pos_step(e.rhs, nonneg_vars)
        return False

    def _flatten_add_terms(e: Any) -> List[Any]:
        if isinstance(e, KBinOp) and e.op == "+":
            return _flatten_add_terms(e.lhs) + _flatten_add_terms(e.rhs)
        return [e]

    def _extract_conjunct_guards(cond_e: Any) -> List[Tuple[Any, str, Any]]:
        """Extract upper/lower bound conjuncts `(lhs, op, rhs)` from a `KIf` condition."""
        if isinstance(cond_e, KBinOp):
            if cond_e.op == "&&":
                return _extract_conjunct_guards(cond_e.lhs) + _extract_conjunct_guards(cond_e.rhs)
            if cond_e.op in ("<", "<=", ">", ">="):
                return [(cond_e.lhs, cond_e.op, cond_e.rhs)]
        return []

    def _vec_end_keys_for(n_vecs_e: Any, vec_w: int) -> Tuple[Set[Any], Optional[Any]]:
        """Return `(keys_equal_to_n_vecs_times_W, optional_N_bound)` for vector count `n_vecs_e` and width `vec_w`."""
        nk = _norm_int_key(n_vecs_e)
        keys: Set[Any] = set()
        # n_vecs * W (commutative normalized)
        w_lit = ("ilit", int(vec_w))
        keys.add(("bin", "*", nk, w_lit) if repr(nk) <= repr(w_lit) else ("bin", "*", w_lit, nk))
        n_bound: Optional[Any] = None
        is_pow2 = (vec_w > 0) and ((vec_w & (vec_w - 1)) == 0)
        shift = (vec_w.bit_length() - 1) if is_pow2 else -1
        if is_pow2:
            keys.add(("bin", "<<", nk, ("ilit", shift)))
        # If n_vecs_e is N >> shift or N / W, also record equivalent N-based expressions and N bound
        if isinstance(n_vecs_e, KBinOp):
            if is_pow2 and n_vecs_e.op == ">>" and isinstance(n_vecs_e.rhs, KLit) and not isinstance(n_vecs_e.rhs.value, bool) and int(n_vecs_e.rhs.value) == shift:
                n_bound = n_vecs_e.lhs
                nk_div = ("bin", "/", _norm_int_key(n_bound), w_lit)
                keys.add(("bin", "*", nk_div, w_lit) if repr(nk_div) <= repr(w_lit) else ("bin", "*", w_lit, nk_div))
                keys.add(("bin", "<<", nk_div, ("ilit", shift)))
            elif n_vecs_e.op == "/" and isinstance(n_vecs_e.rhs, KLit) and not isinstance(n_vecs_e.rhs.value, bool) and int(n_vecs_e.rhs.value) == vec_w:
                n_bound = n_vecs_e.lhs
                if is_pow2:
                    nk_sh = ("bin", ">>", _norm_int_key(n_bound), ("ilit", shift))
                    keys.add(("bin", "<<", nk_sh, ("ilit", shift)))
                    keys.add(("bin", "*", nk_sh, w_lit) if repr(nk_sh) <= repr(w_lit) else ("bin", "*", w_lit, nk_sh))
        return keys, n_bound

    def _events_provably_range_disjoint(e1: Any, e2: Any) -> bool:
        """Prove range disjointness across ALL CTA threads for non-exclusive scopes in the same phase.

        Soundly proves ONLY the main vector pack `[base, base + n_vecs * W)` vs scalar tail
        `[base + n_vecs * W, base + N)` partition (where `0 <= vec_idx < n_vecs` and
        `tail_idx = base + n_vecs * W + delta` with `delta >= 0` and `tail_idx < N`).
        All other cross-`KIf` / overlapping patterns fail closed (return False)!
        """
        if e1[5] == e2[5]:
            return False
        ve, se = (e1, e2) if e1[5] else (e2, e1)
        vec_w = int(ve[6])
        if vec_w < 2 or int(se[6]) != 1:
            return False
        v_info = ve[7]
        s_info = se[7]
        if not (isinstance(v_info, tuple) and v_info[0] == "vec" and isinstance(s_info, tuple) and s_info[0] == "scalar"):
            return False
        _, base_e, vidx_e, _vw = v_info
        _, off_e = s_info
        ve_guards, ve_nonneg = ve[8], ve[9]
        se_guards, se_nonneg = se[8], se[9]

        # 1. Vector index must be provably non-negative (`vidx_e >= 0`)
        if not _is_proven_nonneg(vidx_e, ve_nonneg):
            return False

        # 2. Vector event must have an enclosing upper-bound guard `vidx_e < n_vecs_e`
        vidx_k = _norm_int_key(vidx_e)
        cand_n_vecs: List[Any] = []
        for g_lhs, g_op, g_rhs in ve_guards:
            if g_op == "<" and _norm_int_key(g_lhs) == vidx_k:
                cand_n_vecs.append(g_rhs)
            elif g_op == ">" and _norm_int_key(g_rhs) == vidx_k:
                cand_n_vecs.append(g_lhs)
        if not cand_n_vecs:
            return False

        # 3. Decompose scalar offset into additive terms; match `base_e` (if non-zero),
        #    match `n_vecs_e * W` (or `n_vecs_e << shift`), and prove all remaining terms >= 0.
        s_terms = _flatten_add_terms(off_e)
        rem_terms = list(s_terms)
        if not _is_zero_lit(base_e):
            base_terms = _flatten_add_terms(base_e)
            for bt in base_terms:
                bt_k = _norm_int_key(bt)
                found_idx = -1
                for idx_t, rt in enumerate(rem_terms):
                    if _norm_int_key(rt) == bt_k:
                        found_idx = idx_t
                        break
                if found_idx < 0:
                    return False
                rem_terms.pop(found_idx)

        off_k = _norm_int_key(off_e)
        for n_vecs_e in cand_n_vecs:
            vec_end_keys, n_bound = _vec_end_keys_for(n_vecs_e, vec_w)
            match_idx = -1
            for idx_t, rt in enumerate(rem_terms):
                if _norm_int_key(rt) in vec_end_keys:
                    match_idx = idx_t
                    break
            if match_idx < 0:
                continue
            delta_terms = [rt for i_rt, rt in enumerate(rem_terms) if i_rt != match_idx]
            if not all(_is_proven_nonneg(dt, se_nonneg) for dt in delta_terms):
                continue
            # Also require scalar tail to be upper-bounded (`off_e < N`) when n_vecs_e is derived from N,
            # guaranteeing `0 <= vidx * W + lane < n_vecs * W <= off_e < N` without signed wraparound.
            if n_bound is not None:
                nb_k = _norm_int_key(n_bound)
                has_tail_bound = False
                for g_lhs, g_op, g_rhs in se_guards:
                    if g_op == "<" and _norm_int_key(g_lhs) == off_k and _norm_int_key(g_rhs) == nb_k:
                        has_tail_bound = True
                        break
                    if g_op == ">" and _norm_int_key(g_rhs) == off_k and _norm_int_key(g_lhs) == nb_k:
                        has_tail_bound = True
                        break
                if not has_tail_bound:
                    continue
            return True
        return False

    def _collect_assigned_vars(stmts: Sequence[Any]) -> Set[str]:
        out_v: Set[str] = set()
        for st in stmts:
            if isinstance(st, KAssign):
                out_v.add(st.lhs.name if hasattr(st.lhs, "name") else str(st.lhs))
            elif isinstance(st, KIf):
                out_v.update(_collect_assigned_vars(st.then_body))
                out_v.update(_collect_assigned_vars(st.else_body))
            elif isinstance(st, KLoop):
                out_v.update(_collect_assigned_vars(st.body))
        return out_v

    def _expr_has_loopmut(e: Any) -> bool:
        if e is None or isinstance(e, (int, float, str, bool)):
            return False
        if isinstance(e, KVar):
            return e.name.startswith("__loopmut_")
        if isinstance(e, KBinOp):
            return _expr_has_loopmut(e.lhs) or _expr_has_loopmut(e.rhs)
        if isinstance(e, KUnOp):
            return _expr_has_loopmut(e.arg)
        for attr in ("a", "b", "c", "expr", "bound_expr", "cond", "true_val", "false_val", "idx"):
            sub = getattr(e, attr, None)
            if sub is not None and _expr_has_loopmut(sub):
                return True
        return False

    reasons: List[str] = []
    if not tile_contained:
        reasons.append("In-place aliased read/write is not contained within the owning tile (cross-CTA race)")
    if not intra_node_writes_disjoint:
        reasons.append("In-place node writes are not proven disjoint across tiles")

    overall_thread_safe = True
    overall_snap_valid = True
    chosen_mode = "pointwise"

    for in_p, out_p in aliased_pairs:
        target_in = {in_p}
        # Events: (seq_ord, phase, scope_path, kind, addr_key, is_vec, vec_w, raw_addr_info, guards, nonneg_vars)
        events: List[Tuple[int, int, Tuple[str, ...], str, Any, bool, int, Any, Tuple[Tuple[Any, str, Any], ...], FrozenSet[str]]] = []
        seq_ctr = [0]
        phase = [0]
        if_ctr = [0]
        loop_ctr = [0]
        unsupported = [False]

        def _walk(
            stmts: Sequence[Any],
            env: Dict[str, Any],
            scope: Tuple[str, ...],
            in_uniform: bool,
            loop_depth: int,
            guards: Tuple[Tuple[Any, str, Any], ...],
            nonneg_vars: FrozenSet[str],
        ) -> Set[str]:
            local_env = dict(env)
            mutated_here: Set[str] = set()
            for st in stmts:
                if isinstance(st, KCtaBarrier):
                    # Bug B fix: ONLY advance barrier phase when CTA-uniform AND outside all loops (`loop_depth == 0`)!
                    if in_uniform and loop_depth == 0:
                        phase[0] += 1
                    continue
                if isinstance(st, KBlockReduce):
                    # KBlockReduce emits CTA-uniform __syncthreads() in both warp_shfl and smem_tree modes
                    for sv in getattr(st, "state_vars", ()):
                        loads: List[Tuple[str, Any]] = []
                        _kexpr_collect_loads_gmem(sv, target_in, local_env, loads)
                        for _t, off_e in loads:
                            if _expr_has_loopmut(off_e):
                                unsupported[0] = True
                            events.append((seq_ctr[0], phase[0], scope, "load", _kexpr_struct_key(off_e), False, 1, ("scalar", off_e), guards, nonneg_vars))
                            seq_ctr[0] += 1
                    # Bug B fix: ONLY advance barrier phase when CTA-uniform AND outside all loops (`loop_depth == 0`)!
                    if in_uniform and loop_depth == 0:
                        phase[0] += 1
                    continue
                if isinstance(st, KDeclScalar):
                    loads = []
                    _kexpr_collect_loads_gmem(st.init, target_in, local_env, loads)
                    for _t, off_e in loads:
                        if _expr_has_loopmut(off_e):
                            unsupported[0] = True
                        events.append((seq_ctr[0], phase[0], scope, "load", _kexpr_struct_key(off_e), False, 1, ("scalar", off_e), guards, nonneg_vars))
                        seq_ctr[0] += 1
                    if st.init is not None and not loads:
                        local_env[st.name] = _kexpr_subst_vars(st.init, local_env)
                    else:
                        seq_ctr[0] += 1
                        local_env[st.name] = KVar(f"__decl_{st.name}_{seq_ctr[0]}")
                    continue
                if isinstance(st, KAssign):
                    loads = []
                    _kexpr_collect_loads_gmem(st.rhs, target_in, local_env, loads)
                    if not isinstance(st.lhs, KVar):
                        _kexpr_collect_loads_gmem(st.lhs, target_in, local_env, loads)
                    for _t, off_e in loads:
                        if _expr_has_loopmut(off_e):
                            unsupported[0] = True
                        events.append((seq_ctr[0], phase[0], scope, "load", _kexpr_struct_key(off_e), False, 1, ("scalar", off_e), guards, nonneg_vars))
                        seq_ctr[0] += 1
                    # Bug C fix: SSA-version every reassignment with a fresh unique symbolic KVar so
                    # pre-assignment and post-assignment uses of `lhs_nm` NEVER collide!
                    lhs_nm = st.lhs.name if hasattr(st.lhs, "name") else str(st.lhs)
                    seq_ctr[0] += 1
                    local_env[lhs_nm] = KVar(f"__mut_{lhs_nm}_{seq_ctr[0]}")
                    mutated_here.add(lhs_nm)
                    continue
                if isinstance(st, (KMonoidInit, KWarpReduce)):
                    for sv in getattr(st, "state_vars", ()):
                        loads = []
                        _kexpr_collect_loads_gmem(sv, target_in, local_env, loads)
                        for _t, off_e in loads:
                            if _expr_has_loopmut(off_e):
                                unsupported[0] = True
                            events.append((seq_ctr[0], phase[0], scope, "load", _kexpr_struct_key(off_e), False, 1, ("scalar", off_e), guards, nonneg_vars))
                            seq_ctr[0] += 1
                    continue
                if isinstance(st, KMonoidCombine):
                    for ex in list(getattr(st, "src_vars", ())) + list(getattr(st, "dst_vars", ())):
                        loads = []
                        _kexpr_collect_loads_gmem(ex, target_in, local_env, loads)
                        for _t, off_e in loads:
                            if _expr_has_loopmut(off_e):
                                unsupported[0] = True
                            events.append((seq_ctr[0], phase[0], scope, "load", _kexpr_struct_key(off_e), False, 1, ("scalar", off_e), guards, nonneg_vars))
                            seq_ctr[0] += 1
                    continue
                if isinstance(st, KVecLoadPack):
                    if st.tensor in target_in:
                        off_e = _kexpr_subst_vars(st.base_offset_u64, local_env)
                        vidx_e = _kexpr_subst_vars(st.vec_idx, local_env)
                        if _expr_has_loopmut(off_e) or _expr_has_loopmut(vidx_e):
                            unsupported[0] = True
                        vw = int(getattr(st, "vec_width", 1))
                        addr_k = ("vec_addr", _kexpr_struct_key(off_e), _kexpr_struct_key(vidx_e))
                        events.append((seq_ctr[0], phase[0], scope, "load", addr_k, True, vw, ("vec", off_e, vidx_e, vw), guards, nonneg_vars))
                        seq_ctr[0] += 1
                    continue
                if isinstance(st, KVecStorePack):
                    for ve in getattr(st, "vals", ()):
                        loads = []
                        _kexpr_collect_loads_gmem(ve, target_in, local_env, loads)
                        for _t, off_e in loads:
                            if _expr_has_loopmut(off_e):
                                unsupported[0] = True
                            events.append((seq_ctr[0], phase[0], scope, "load", _kexpr_struct_key(off_e), False, 1, ("scalar", off_e), guards, nonneg_vars))
                            seq_ctr[0] += 1
                    if st.tensor == out_p:
                        off_e = _kexpr_subst_vars(st.base_offset_u64, local_env)
                        vidx_e = _kexpr_subst_vars(st.vec_idx, local_env)
                        if _expr_has_loopmut(off_e) or _expr_has_loopmut(vidx_e):
                            unsupported[0] = True
                        vw = int(getattr(st, "vec_width", 1))
                        addr_k = ("vec_addr", _kexpr_struct_key(off_e), _kexpr_struct_key(vidx_e))
                        events.append((seq_ctr[0], phase[0], scope, "store", addr_k, True, vw, ("vec", off_e, vidx_e, vw), guards, nonneg_vars))
                        seq_ctr[0] += 1
                    continue
                if isinstance(st, KStoreGmem):
                    loads = []
                    _kexpr_collect_loads_gmem(st.val, target_in, local_env, loads)
                    _kexpr_collect_loads_gmem(st.offset_u64, target_in, local_env, loads)
                    for _t, off_e in loads:
                        if _expr_has_loopmut(off_e):
                            unsupported[0] = True
                        events.append((seq_ctr[0], phase[0], scope, "load", _kexpr_struct_key(off_e), False, 1, ("scalar", off_e), guards, nonneg_vars))
                        seq_ctr[0] += 1
                    if st.tensor == out_p:
                        off_e = _kexpr_subst_vars(st.offset_u64, local_env)
                        if _expr_has_loopmut(off_e):
                            unsupported[0] = True
                        events.append((seq_ctr[0], phase[0], scope, "store", _kexpr_struct_key(off_e), False, 1, ("scalar", off_e), guards, nonneg_vars))
                        seq_ctr[0] += 1
                    continue
                if isinstance(st, KIf):
                    loads = []
                    _kexpr_collect_loads_gmem(st.cond, target_in, local_env, loads)
                    for _t, off_e in loads:
                        if _expr_has_loopmut(off_e):
                            unsupported[0] = True
                        events.append((seq_ctr[0], phase[0], scope, "load", _kexpr_struct_key(off_e), False, 1, ("scalar", off_e), guards, nonneg_vars))
                        seq_ctr[0] += 1
                    cond_u = in_uniform and (getattr(st, "uniformity", "laneVarying") == "ctaUniform")
                    cond_subst = _kexpr_subst_vars(st.cond, local_env)
                    then_guards = guards + tuple(_extract_conjunct_guards(cond_subst))
                    bid = if_ctr[0]
                    if_ctr[0] += 1
                    m_then = _walk(st.then_body, local_env, scope + (f"if{bid}:then",), cond_u, loop_depth, then_guards, nonneg_vars)
                    m_else: Set[str] = set()
                    if st.else_body:
                        m_else = _walk(st.else_body, local_env, scope + (f"if{bid}:else",), cond_u, loop_depth, guards, nonneg_vars)
                    # Propagate SSA invalidation for any variable reassigned inside either branch
                    for mv in sorted(m_then | m_else):
                        seq_ctr[0] += 1
                        local_env[mv] = KVar(f"__mut_{mv}_{seq_ctr[0]}")
                        mutated_here.add(mv)
                    continue
                if isinstance(st, KLoop):
                    for lex in (st.start, st.end, st.step):
                        loads = []
                        _kexpr_collect_loads_gmem(lex, target_in, local_env, loads)
                        for _t, off_e in loads:
                            if _expr_has_loopmut(off_e):
                                unsupported[0] = True
                            events.append((seq_ctr[0], phase[0], scope, "load", _kexpr_struct_key(off_e), False, 1, ("scalar", off_e), guards, nonneg_vars))
                            seq_ctr[0] += 1
                    loop_u = in_uniform and (getattr(st, "uniformity", "ctaUniform") == "ctaUniform")
                    lid = loop_ctr[0]
                    loop_ctr[0] += 1
                    start_s = _kexpr_subst_vars(st.start, local_env)
                    end_s = _kexpr_subst_vars(st.end, local_env)
                    step_s = _kexpr_subst_vars(st.step, local_env)
                    loop_env = dict(local_env)
                    # Fresh loop-var binding so nested/sequential loops never collide on variable name
                    lv_sym_name = f"__lv_{lid}_{st.var}"
                    lv_sym = KVar(lv_sym_name)
                    loop_env[st.var] = lv_sym
                    loop_nonneg = nonneg_vars
                    loop_guards = guards
                    if _is_proven_nonneg(start_s, nonneg_vars) and _is_proven_pos_step(step_s, nonneg_vars):
                        loop_nonneg = nonneg_vars | frozenset({lv_sym_name})
                        loop_guards = guards + ((lv_sym, "<", end_s),)
                    # Pre-invalidate loop-carried KAssign targets so loop-carried address mutations fail closed
                    body_assigned = _collect_assigned_vars(st.body)
                    for mv in sorted(body_assigned):
                        seq_ctr[0] += 1
                        loop_env[mv] = KVar(f"__loopmut_{mv}_{seq_ctr[0]}")
                    m_loop = _walk(st.body, loop_env, scope + (f"loop{lid}:{st.var}",), loop_u, loop_depth + 1, loop_guards, loop_nonneg)
                    for mv in sorted(m_loop | body_assigned):
                        seq_ctr[0] += 1
                        local_env[mv] = KVar(f"__mut_{mv}_{seq_ctr[0]}")
                        mutated_here.add(mv)
                    continue
                # Any other statement referencing target_in/out_p -> fail closed!
                s_repr = repr(st)
                if (f"'{in_p}'" in s_repr or f'"{in_p}"' in s_repr) or (f"'{out_p}'" in s_repr or f'"{out_p}"' in s_repr):
                    unsupported[0] = True
            return mutated_here

        _walk(km.body, {}, (), True, 0, (), _BASE_NONNEG_VARS)
        if unsupported[0]:
            overall_thread_safe = False
            overall_snap_valid = False
            reasons.append(f"Unmodelled KIR statement accesses aliased in-place pair ({in_p}, {out_p}); failing closed")
            continue

        load_evts = [e for e in events if e[3] == "load"]
        store_evts = [e for e in events if e[3] == "store"]
        if not load_evts or not store_evts:
            continue

        # Check Case 2: CTA-uniform snapshot + barrier (`max_load_phase < min_store_phase`)
        max_load_phase = max(e[1] for e in load_evts)
        min_store_phase = min(e[1] for e in store_evts)
        snap_barrier_ok = (max_load_phase < min_store_phase) and tile_contained and intra_node_writes_disjoint

        # Helper: check strict per-thread pointwise ownership for a subset of loads against same-phase stores,
        # AND reject overlapping store address patterns across non-exclusive scopes in the same phase (Bug A fix).
        def _loads_pointwise_in_phase(cand_loads: Sequence[Any]) -> bool:
            by_phase: Dict[int, List[Any]] = {}
            for le in cand_loads:
                by_phase.setdefault(le[1], []).append(le)
            stores_by_phase: Dict[int, List[Any]] = {}
            for se in store_evts:
                stores_by_phase.setdefault(se[1], []).append(se)
            # Reject overlapping store address patterns across non-exclusive scopes in the same phase
            for _p, p_stores in stores_by_phase.items():
                for i in range(len(p_stores)):
                    s1 = p_stores[i]
                    for j in range(i + 1, len(p_stores)):
                        s2 = p_stores[j]
                        if _scopes_mutually_exclusive(s1[2], s2[2]):
                            continue
                        if (s1[2], s1[4], s1[5], s1[6]) == (s2[2], s2[4], s2[5], s2[6]):
                            continue
                        if not _events_provably_range_disjoint(s1, s2):
                            return False
            for p, p_loads in by_phase.items():
                p_stores = stores_by_phase.get(p, [])
                p_store_keys = {(se[2], se[4], se[5], se[6]) for se in p_stores}
                p_store_addrs = {se[4] for se in p_stores}
                p_load_addrs = {le[4] for le in p_loads}
                if not p_load_addrs.issubset(p_store_addrs):
                    return False
                for le in p_loads:
                    if (le[2], le[4], le[5], le[6]) not in p_store_keys:
                        return False
                    for se in p_stores:
                        if _scopes_mutually_exclusive(se[2], le[2]):
                            continue
                        if (se[2], se[4], se[5], se[6]) == (le[2], le[4], le[5], le[6]):
                            # Same scope & identical address: load MUST strictly precede store
                            if se[0] < le[0]:
                                return False
                        else:
                            # Non-exclusive different scope or different address in the same phase:
                            # ONLY exempt when (se, le) is PROVABLY range-disjoint across ALL CTA threads!
                            if not _events_provably_range_disjoint(se, le):
                                return False
            return True

        # Check Case 1: Strict pointwise per-thread ownership across ALL loads
        pointwise_ok = _loads_pointwise_in_phase(load_evts)

        # Check Case 3 (Addendum 5): Phased barrier + pointwise RMW (e.g., tile_fold -> KBlockReduce -> par)
        # Loads with `load.phase < min_store_phase` are CTA-barrier-separated from ALL stores (safe when
        # `tile_contained and intra_node_writes_disjoint`), while loads with `load.phase >= min_store_phase`
        # must satisfy strict per-thread pointwise ownership against same-phase stores!
        same_or_later_loads = [le for le in load_evts if le[1] >= min_store_phase]
        phased_pointwise_ok = (
            tile_contained
            and intra_node_writes_disjoint
            and bool(same_or_later_loads)
            and any(le[1] < min_store_phase for le in load_evts)
            and _loads_pointwise_in_phase(same_or_later_loads)
        )

        if pointwise_ok:
            chosen_mode = "pointwise"
        elif snap_barrier_ok:
            chosen_mode = "snapshot_barrier"
        elif phased_pointwise_ok:
            chosen_mode = "phased_pointwise"
        else:
            overall_thread_safe = False
            if not (max_load_phase < min_store_phase):
                overall_snap_valid = False
            reasons.append(
                f"Unsafe in-place mutation on aliased pair ({in_p} -> {out_p}): "
                f"per-thread load/store addresses differ (cross-thread/warp race) without CTA snapshot+barrier "
                f"(load_phase={max_load_phase}, store_phase={min_store_phase}, tile_contained={tile_contained})"
            )

    is_safe = bool(tile_contained and intra_node_writes_disjoint and overall_thread_safe and len(reasons) == 0)
    return {
        "is_safe": is_safe,
        "mode": chosen_mode if is_safe else "unsafe",
        "thread_ownership_safe": bool(overall_thread_safe and tile_contained and intra_node_writes_disjoint),
        "snapshot_barrier_valid": bool(overall_snap_valid and tile_contained),
        "reasons": reasons,
    }


def _rewrite_km_for_inplace_snapshot_barrier(
    km: Any,
    aliased_out_params: Sequence[str],
) -> Any:
    """Rewrite a single-tile elementwise KernelModule into a proven two-phase snapshot + `__syncthreads()` tile (P0-1).

    Phase 1: Execute every read & computation up to each `KStoreGmem` on `aliased_out_params`,
             capturing `(active_flag, store_offset, store_val)` into per-thread registers.
    Barrier: Emit CTA-uniform `KCtaBarrier()` (`__syncthreads()`) so ALL warps complete reads
             before ANY warp writes to the aliased buffer.
    Phase 2: Commit the captured register values to `aliased_out_params`.
    """
    import copy
    from bean_kir import (
        KAssign, KCtaBarrier, KDeclScalar, KIf, KLit, KLoop, KStoreGmem, KVar,
    )
    out_set = set(aliased_out_params)
    if not out_set:
        return km

    # Fail closed if stores to out_set appear inside a loop (multi-trip per-thread writes would need an array buffer)
    def _has_store_in_loop(stmts: Sequence[Any], in_loop: bool) -> bool:
        for st in stmts:
            if isinstance(st, KStoreGmem) and st.tensor in out_set and in_loop:
                return True
            if isinstance(st, KLoop) and _has_store_in_loop(st.body, True):
                return True
            if isinstance(st, KIf) and (
                _has_store_in_loop(st.then_body, in_loop) or _has_store_in_loop(st.else_body, in_loop)
            ):
                return True
        return False

    if _has_store_in_loop(km.body, False):
        raise MegaIRValidationError(
            "inplace_mode='snapshot_barrier' does not support multi-iteration loop stores into aliased buffer; "
            "use out-of-place scratch buffer or single-element-per-thread CTA tile"
        )

    km_new = copy.deepcopy(km)
    pre_decls: List[Any] = []
    commit_stmts: List[Any] = []
    snap_idx = [0]

    def _transform(stmts: List[Any]) -> Tuple[List[Any], List[Any]]:
        p1: List[Any] = []
        p2: List[Any] = []
        for st in stmts:
            if isinstance(st, KStoreGmem) and st.tensor in out_set:
                k = snap_idx[0]
                snap_idx[0] += 1
                v_val = f"__bean_snap_val_{k}"
                pre_decls.append(
                    KDeclScalar(v_val, st.dtype, KLit(0.0 if st.dtype in ("f32", "f16", "bf16") else 0, st.dtype))
                )
                p1.append(KAssign(KVar(v_val), st.val))
                p2.append(KStoreGmem(st.tensor, st.offset_u64, KVar(v_val), st.dtype))
            elif isinstance(st, KIf):
                t1, t2 = _transform(list(st.then_body))
                e1, e2 = _transform(list(st.else_body))
                p1.append(KIf(st.cond, uniformity=st.uniformity, then_body=t1, else_body=e1))
                if t2 or e2:
                    p2.append(KIf(st.cond, uniformity=st.uniformity, then_body=t2, else_body=e2))
            else:
                p1.append(st)
        return p1, p2

    phase1_body, commit_stmts = _transform(list(km_new.body))
    if not commit_stmts:
        return km
    km_new.body = pre_decls + phase1_body + [KCtaBarrier()] + commit_stmts
    return km_new


def _strip_outer_parens(s: str) -> str:
    s = s.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        ok = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    ok = False
                    break
        if ok and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def canonicalize_param_table_grid_expr(
    expr: Any,
    length_dim_name: str,
    dims: Dict[str, int],
) -> str:
    """Sound symbolic normalizer for `MegaParamTableLoop` per-entry grid expressions (Audit Finding 1).

    Uses a real AST parser (`ast.parse(..., mode='eval')`) with exact left-associative C++/Python
    precedence so chained divisions such as `(N + 127) / 256 / 2` parse as `((N + 127) / 256) / 2`
    and NEVER collapse to `cdiv(N, 128)`. Proves exact algebraic equivalence for ALL `N >= 1` ONLY
    for structurally proven forms: constants independent of `length_dim_name`, `N`, `cdiv(N, C)`,
    `(N + (C - 1)) / C`, and nested `cdiv(cdiv(N, C1), C2)`. All unproved custom expressions
    (e.g. `min((N + 127) / 128, max(16, N / 128))`, `(N + 127) / 256 / 2`, `N / 128`) fail closed!
    """
    import ast as _ast

    if isinstance(expr, int) and not isinstance(expr, bool):
        return str(expr)
    s = _strip_outer_parens(re.sub(r"\s+", " ", str(expr).strip()))
    if not s:
        return ""
    # Reject C++ line-comment token `//` (Python FloorDiv): emitting `//` in CUDA comments out the rest of the line!
    if "//" in s:
        return s

    def _has_len_dim(node: _ast.AST) -> bool:
        for sub in _ast.walk(node):
            if isinstance(sub, _ast.Name) and sub.id == length_dim_name:
                return True
        return False

    def _eval_int_const(node: _ast.AST) -> Optional[int]:
        """Pure-integer evaluator for expressions independent of `length_dim_name`."""
        if _has_len_dim(node):
            return None
        if isinstance(node, _ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return int(node.value)
        if isinstance(node, _ast.Name):
            if node.id in dims:
                return int(dims[node.id])
            return None
        if isinstance(node, _ast.UnaryOp):
            v = _eval_int_const(node.operand)
            if v is None:
                return None
            if isinstance(node.op, _ast.UAdd):
                return v
            if isinstance(node.op, _ast.USub):
                return -v
            return None
        if isinstance(node, _ast.BinOp):
            lv = _eval_int_const(node.left)
            rv = _eval_int_const(node.right)
            if lv is None or rv is None:
                return None
            if isinstance(node.op, _ast.Add):
                return lv + rv
            if isinstance(node.op, _ast.Sub):
                return lv - rv
            if isinstance(node.op, _ast.Mult):
                return lv * rv
            if isinstance(node.op, _ast.Div):
                if rv <= 0 or lv < 0:
                    return None
                return lv // rv
            return None
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) and len(node.args) == 2:
            if node.func.id in ("cdiv", "bean_mega_cdiv", "bean_mega_host_cdiv"):
                lv = _eval_int_const(node.args[0])
                rv = _eval_int_const(node.args[1])
                if lv is not None and rv is not None and lv >= 0 and rv > 0:
                    return (lv + rv - 1) // rv
        return None

    def _canon_cdiv_factor(node: _ast.AST) -> Optional[int]:
        """Return `C >= 1` iff `node` is algebraically proven equal to `ceil(N / C)` for ALL `N >= 1`."""
        # Form C: trivial identity `N` == ceil(N / 1)
        if isinstance(node, _ast.Name) and node.id == length_dim_name:
            return 1
        # Form A: cdiv(A, B) / bean_mega_cdiv(A, B) / bean_mega_host_cdiv(A, B)
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) and not node.keywords and len(node.args) == 2:
            if node.func.id in ("cdiv", "bean_mega_cdiv", "bean_mega_host_cdiv"):
                c_val = _eval_int_const(node.args[1])
                if c_val is not None and c_val > 0:
                    sub_c = _canon_cdiv_factor(node.args[0])
                    if sub_c is not None:
                        return sub_c * c_val
                return None
        # Form B: (A + (C - 1)) / C  (with strict AST precedence: left-associative `/` ONLY; reject `//`!)
        if isinstance(node, _ast.BinOp) and isinstance(node.op, _ast.Div):
            c_val = _eval_int_const(node.right)
            if c_val is not None and c_val > 0:
                if c_val == 1:
                    sub_c = _canon_cdiv_factor(node.left)
                    if sub_c is not None:
                        return sub_c
                if isinstance(node.left, _ast.BinOp) and isinstance(node.left.op, _ast.Add):
                    for var_node, off_node in ((node.left.left, node.left.right), (node.left.right, node.left.left)):
                        off_v = _eval_int_const(off_node)
                        if off_v is not None and off_v == c_val - 1:
                            sub_c = _canon_cdiv_factor(var_node)
                            if sub_c is not None:
                                return sub_c * c_val
            return None
        return None

    try:
        tree = _ast.parse(s, mode="eval").body
    except SyntaxError:
        return s

    if not _has_len_dim(tree):
        cv = _eval_int_const(tree)
        if cv is not None:
            return str(cv)
        try:
            return str(int(_eval_dim_val(s, dims)))
        except Exception:
            return s

    c_factor = _canon_cdiv_factor(tree)
    if c_factor is not None:
        return f"cdiv({length_dim_name},{c_factor})"

    return s


def check_param_table_grid_completeness(
    res_grid: Tuple[Any, Any, Any],
    req_grid: Tuple[Any, Any, Any],
    length_dim_name: str,
    dims: Dict[str, int],
) -> Tuple[bool, List[str]]:
    """Prove symbolic grid equivalence across ALL admissible runtime lengths `N >= 1` (P0-2 / Audit Finding 1).

    NEVER relies on finite sample probing! Rejects any unproved custom expression
    (such as `min((N + 127) / 128, max(16, N / 128))` or `floor(N/128)`) fail-closed
    unless algebraically proven equivalent to the lowered kernel's derived required grid.
    """
    issues: List[str] = []
    for ax in range(3):
        if "//" in str(res_grid[ax]):
            issues.append(
                f"axis {ax} grid override {str(res_grid[ax])!r} contains forbidden '//' "
                f"(C++ line-comment token in CUDA source; use integer division '/' or 'cdiv(...)')"
            )
            continue
        c_res = canonicalize_param_table_grid_expr(res_grid[ax], length_dim_name, dims)
        c_req = canonicalize_param_table_grid_expr(req_grid[ax], length_dim_name, dims)
        if c_res != c_req:
            issues.append(
                f"axis {ax} grid override {str(res_grid[ax])!r} (canonical {c_res!r}) is NOT provably "
                f"equivalent to derived required grid {str(req_grid[ax])!r} (canonical {c_req!r}) "
                f"for all runtime lengths {length_dim_name} >= 1 (use grid_dims=('auto','auto','auto') "
                f"or an exact equivalent ceiling-division expression)"
            )
    return (len(issues) == 0), issues


def _buffers_alias_in_memory(
    b1: MegaBuffer,
    b2: MegaBuffer,
    dims: Optional[Dict[str, int]] = None,
) -> bool:
    """Return True iff `b1` and `b2` share the same physical buffer AND their byte ranges can overlap.

    Distinct non-overlapping sub-buffers planned into a shared scratch arena (`alias_of`) do NOT alias!
    """
    if b1.name == b2.name:
        return True
    p1 = b1.alias_of if b1.alias_of is not None else b1.name
    p2 = b2.alias_of if b2.alias_of is not None else b2.name
    if p1 != p2:
        return False
    # Same physical parent arena: if one IS the parent arena itself, they overlap
    if b1.alias_of is None or b2.alias_of is None:
        return True
    if dims is not None:
        try:
            s1 = max(1, b1.num_bytes_concrete(dims))
            s2 = max(1, b2.num_bytes_concrete(dims))
            a0, a1 = b1.alias_byte_offset, b1.alias_byte_offset + s1
            c0, c1 = b2.alias_byte_offset, b2.alias_byte_offset + s2
            return (a0 < c1) and (c0 < a1)
        except Exception:
            pass
    # Without concrete dims, conservatively check offset equality
    return b1.alias_byte_offset == b2.alias_byte_offset


def _collect_aliased_params_by_op(graph: MegaGraph, dims: Optional[Dict[str, int]] = None) -> Dict[str, Set[str]]:
    """Identify every `(op_name -> set of param names)` that can alias another parameter of the SAME tile call (P0-1)."""
    bmap = graph.buffer_map()
    out: Dict[str, Set[str]] = {}
    for n in graph.nodes:
        all_binds = list(n.input_bindings.items()) + list(n.output_bindings.items())
        for i in range(len(all_binds)):
            p1, bind1 = all_binds[i]
            b1 = bmap[bind1.buffer]
            for j in range(i + 1, len(all_binds)):
                p2, bind2 = all_binds[j]
                if p1 == p2:
                    continue
                b2 = bmap[bind2.buffer]
                if _buffers_alias_in_memory(b1, b2, dims):
                    out.setdefault(n.op_name, set()).update((p1, p2))
    return out


def _lower_unique_ops(
    graph: MegaGraph,
    envelope: Optional[Any],
    *,
    arch: str = "sm_86",
) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, Dict[str, Any]], Dict[str, str]]:
    """Lower every unique `op_name` in `graph` to a CUDA device tile under `envelope`."""
    from bean_emit import emit_cuda_device_tile, extract_tile_contract
    from bean_lower import lower_typed_program
    from bean_sched import derive_schedule_schema, kernel_ir_fingerprint

    unique_ops = graph.unique_op_nodes()
    aliased_by_op = _collect_aliased_params_by_op(graph)
    bmap = graph.buffer_map()
    tile_modules: Dict[str, Any] = {}
    tile_sources: Dict[str, str] = {}
    tile_contracts: Dict[str, Dict[str, Any]] = {}
    tile_kir_fps: Dict[str, str] = {}

    for op_name, node in sorted(unique_ops.items()):
        prog = _load_node_program(node)
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(
            tp,
            target="cuda",
            prune_inactive=(node.sched_q is not None),
            mega_envelope=envelope,
        )
        if node.sched_q is not None and len(node.sched_q) == len(schema.knobs):
            q_vec = list(node.sched_q)
            sched_dict = schema.unpack(q_vec)
        else:
            q_vec = schema.default_vector()
            sched_dict = schema.unpack(q_vec)
        if node.sched_overrides:
            sched_dict = dict(sched_dict)
            sched_dict.update(node.sched_overrides)
            if envelope is not None:
                # Never allow overrides to break uniform CTA thread geometry
                for k in list(sched_dict.keys()):
                    if k.endswith(".threads") or k.endswith(".block_size"):
                        sched_dict[k] = int(envelope.block_threads)
            try:
                q_vec = schema.pack(sched_dict)
            except Exception:
                pass
        km = lower_typed_program(tp, "cuda", sched_dict, q_vec, mega_envelope=envelope)
        no_restr = sorted(aliased_by_op.get(op_name, set()))
        if node.inplace_mode == "snapshot_barrier":
            # Identify aliased output parameters for this op
            aliased_outs: List[str] = []
            in_phys = {
                (bmap[b.buffer].alias_of or b.buffer)
                for b in node.input_bindings.values()
            }
            for op_p, ob in node.output_bindings.items():
                if (bmap[ob.buffer].alias_of or ob.buffer) in in_phys:
                    aliased_outs.append(op_p)
            km = _rewrite_km_for_inplace_snapshot_barrier(km, aliased_outs)
        tile_cu, contract = emit_cuda_device_tile(
            km,
            op_name,
            inline_policy=node.inline_policy,
            emit_helpers=False,
            return_contract=True,
            no_restrict_params=no_restr,
        )
        tile_modules[op_name] = (prog, km)
        tile_sources[op_name] = tile_cu
        tile_contracts[op_name] = contract.to_dict()
        tile_kir_fps[op_name] = kernel_ir_fingerprint(km)

    return tile_modules, tile_sources, tile_contracts, tile_kir_fps


def _subst_dims_simultaneous(expr: str, dim_bindings: Dict[str, Any]) -> str:
    """Simultaneous, capture-free identifier substitution over `dim_bindings`.

    Prevents sequential capture bugs such as `{B -> N, N -> B}` collapsing both
    dimensions into `B` (P0-1).
    """
    import re
    if not dim_bindings:
        return expr
    keys = sorted(dim_bindings.keys(), key=len, reverse=True)
    pat = re.compile(r"\b(?:" + "|".join(re.escape(k) for k in keys) + r")\b")

    def _repl(m: re.Match) -> str:
        val_s = str(dim_bindings[m.group(0)]).strip()
        if re.fullmatch(r"[A-Za-z_]\w*|\d+", val_s):
            return val_s
        return f"({val_s})"

    return pat.sub(_repl, expr)


def _required_node_grid_exprs(
    graph: MegaGraph,
    tile_modules: Dict[str, Any],
) -> Dict[str, Tuple[str, str, str]]:
    """Derive the authoritative required execution grid for every node from its lowered `KernelModule`."""
    out: Dict[str, Tuple[str, str, str]] = {}
    for n in graph.nodes:
        _, km = tile_modules[n.op_name]
        req = tuple(
            _subst_dims_simultaneous(str(km.launch.grid_expr[ax]), n.dim_bindings)
            for ax in range(3)
        )
        out[n.node_id] = (req[0], req[1], req[2])
    return out


def _resolve_node_grid_exprs(
    graph: MegaGraph,
    tile_modules: Dict[str, Any],
) -> Dict[str, Tuple[Any, Any, Any]]:
    """Resolve `"auto"` grid_dims on each node directly from lowered `km.launch.grid_expr`
    using simultaneous capture-free dimension substitution."""
    req_all = _required_node_grid_exprs(graph, tile_modules)
    out: Dict[str, Tuple[Any, Any, Any]] = {}
    for n in graph.nodes:
        req = req_all[n.node_id]
        g_raw = list(n.grid_dims)
        resolved = []
        for ax in range(3):
            if str(g_raw[ax]).strip().lower() == "auto":
                resolved.append(req[ax])
            else:
                resolved.append(g_raw[ax])
        out[n.node_id] = (resolved[0], resolved[1], resolved[2])
    return out


def _validate_layer_loops_structure(
    graph: MegaGraph,
    topo: Sequence[str],
) -> Tuple[Dict[str, MegaLayerLoop], Dict[str, int], List[MegaLayerLoop]]:
    """Validate disjoint, non-nested, contiguous sequential `MegaLayerLoop`s (P0-4).

    Returns `(loop_by_node, loop_order_by_id, ordered_loops)`.
    Fails closed on nested/overlapping loops, empty loops, or interleaving that
    would split a single loop across non-contiguous execution segments.
    """
    loop_by_node: Dict[str, MegaLayerLoop] = {}
    for lp in graph.layer_loops:
        if not lp.body_node_ids:
            raise MegaIRValidationError(f"MegaLayerLoop {lp.loop_id!r} has empty body_node_ids")
        for nid in lp.body_node_ids:
            if nid in loop_by_node:
                raise MegaIRValidationError(
                    f"Node {nid!r} belongs to multiple MegaLayerLoops "
                    f"({loop_by_node[nid].loop_id!r} and {lp.loop_id!r}); nested/overlapping loops are unsupported"
                )
            loop_by_node[nid] = lp

    # Determine topological loop sequence and verify each loop's body forms a contiguous segment
    ordered_loops: List[MegaLayerLoop] = []
    loop_order: Dict[str, int] = {}
    seen_closed: Set[str] = set()
    active_lp: Optional[str] = None
    for nid in topo:
        lp = loop_by_node.get(nid)
        lid = lp.loop_id if lp is not None else None
        if lid != active_lp:
            if active_lp is not None:
                seen_closed.add(active_lp)
            if lid is not None:
                if lid in seen_closed:
                    raise MegaIRValidationError(
                        f"MegaLayerLoop {lid!r} is non-contiguous in topological order; "
                        f"nodes outside the loop cannot interleave between nodes inside the same loop"
                    )
                loop_order[lid] = len(ordered_loops)
                ordered_loops.append(lp)  # type: ignore[arg-type]
            active_lp = lid

    return loop_by_node, loop_order, ordered_loops


def _validate_param_table_loops_structure(
    graph: MegaGraph,
    topo: Sequence[str],
    loop_by_node: Dict[str, MegaLayerLoop],
) -> Tuple[Dict[str, MegaParamTableLoop], Dict[str, int], List[MegaParamTableLoop]]:
    """Validate disjoint, non-nested, contiguous sequential `MegaParamTableLoop`s (P2-12).

    Returns `(pt_loop_by_node, pt_loop_order_by_id, ordered_pt_loops)`.
    """
    pt_loop_by_node: Dict[str, MegaParamTableLoop] = {}
    for pt in graph.param_table_loops:
        if not pt.body_node_ids:
            raise MegaIRValidationError(f"MegaParamTableLoop {pt.loop_id!r} has empty body_node_ids")
        for nid in pt.body_node_ids:
            if nid in loop_by_node:
                raise MegaIRValidationError(
                    f"Node {nid!r} belongs to both MegaLayerLoop {loop_by_node[nid].loop_id!r} "
                    f"and MegaParamTableLoop {pt.loop_id!r}"
                )
            if nid in pt_loop_by_node:
                raise MegaIRValidationError(
                    f"Node {nid!r} belongs to multiple MegaParamTableLoops "
                    f"({pt_loop_by_node[nid].loop_id!r} and {pt.loop_id!r})"
                )
            pt_loop_by_node[nid] = pt

    ordered_pt_loops: List[MegaParamTableLoop] = []
    pt_loop_order: Dict[str, int] = {}
    seen_closed: Set[str] = set()
    active_pt: Optional[str] = None
    for nid in topo:
        pt = pt_loop_by_node.get(nid)
        pid = pt.loop_id if pt is not None else None
        if pid != active_pt:
            if active_pt is not None:
                seen_closed.add(active_pt)
            if pid is not None:
                if pid in seen_closed:
                    raise MegaIRValidationError(
                        f"MegaParamTableLoop {pid!r} is non-contiguous in topological order"
                    )
                pt_loop_order[pid] = len(ordered_pt_loops)
                ordered_pt_loops.append(pt)  # type: ignore[arg-type]
            active_pt = pid

    return pt_loop_by_node, pt_loop_order, ordered_pt_loops


def _edge_wait_context(
    edge: MegaEdge,
    loop_by_node: Dict[str, MegaLayerLoop],
    loop_order: Dict[str, int],
) -> Tuple[str, str]:
    """Derive exact producer-context counter wait multiplier `(wait_mult_kind, c_mult_expr)` (P0-4).

    - Producer outside any loop (`src_lp is None`):
      runs ONCE -> multiplier `"1"` (`wait_mult_kind = "one"`), even if consumer is inside a loop!
    - Producer and consumer in the SAME loop (`src_lp == dst_lp`):
      runs once per layer `0..layer` -> multiplier `f"({src_lp.layer_var} + 1)"` (`"layer_plus_one"`).
    - Producer in a completed preceding loop (`src_lp != dst_lp`, i.e. loop -> post-loop or loop1 -> loop2):
      ran `src_lp.num_layers_dim` times -> multiplier `str(src_lp.num_layers_dim)` (`"prev_loop_total"`).
    """
    src_lp = loop_by_node.get(edge.src_node)
    dst_lp = loop_by_node.get(edge.dst_node)
    if src_lp is None:
        return "one", "1"
    if dst_lp is not None and src_lp.loop_id == dst_lp.loop_id:
        return "layer_plus_one", f"({src_lp.layer_var} + 1)"
    if dst_lp is not None:
        if loop_order[src_lp.loop_id] >= loop_order[dst_lp.loop_id]:
            raise MegaIRValidationError(
                f"Cross-loop edge {edge.edge_id!r} from loop {src_lp.loop_id!r} to "
                f"{dst_lp.loop_id!r} violates sequential loop ordering"
            )
    return "prev_loop_total", str(src_lp.num_layers_dim)


def _build_symbolic_stage_tables(
    graph: MegaGraph,
    dims: Dict[str, int],
    tile_modules: Dict[str, Any],
    resolved_grid_exprs: Dict[str, Tuple[Any, Any, Any]],
    *,
    effective_edges: Optional[Sequence[MegaEdge]] = None,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Optional[Dict[str, Any]],
    int,
    int,
]:
    """Build compact O(|V| + |E|) symbolic stage, dependency, counter, and KIR-derived footprint tables.

    Never enumerates Cartesian producer x consumer tile pairs — scales to Llama-3 8B
    (D=4096, I=14336, MAX_S=2048, 32 layers) in milliseconds!
    Returns `(sym_stages, sym_edges, sym_counters, sym_footprints, sym_layer_spec, total_tasks, est_cartesian_deps)`.
    """
    topo = graph.validate()
    nmap = graph.node_map()
    bmap = graph.buffer_map()
    node_idx_map = {nid: i for i, nid in enumerate(topo)}
    edges_use = list(effective_edges) if effective_edges is not None else list(graph.edges)

    phys_buf_ids: Dict[str, int] = {}
    for b in graph.buffers:
        phys_name = b.alias_of if b.alias_of is not None else b.name
        if phys_name not in phys_buf_ids:
            phys_buf_ids[phys_name] = len(phys_buf_ids)

    req_grid_exprs = _required_node_grid_exprs(graph, tile_modules)
    node_grids: Dict[str, Tuple[int, int, int]] = {}
    node_req_grids: Dict[str, Tuple[int, int, int]] = {}
    for nid in topo:
        ge = resolved_grid_exprs[nid]
        gx = max(1, _eval_dim_val(ge[0], dims))
        gy = max(1, _eval_dim_val(ge[1], dims))
        gz = max(1, _eval_dim_val(ge[2], dims))
        node_grids[nid] = (gx, gy, gz)

        rq = req_grid_exprs[nid]
        rgx = max(1, _eval_dim_val(rq[0], dims))
        rgy = max(1, _eval_dim_val(rq[1], dims))
        rgz = max(1, _eval_dim_val(rq[2], dims))
        node_req_grids[nid] = (rgx, rgy, rgz)

    loop_by_node, loop_order, ordered_loops = _validate_layer_loops_structure(graph, topo)
    pt_loop_by_node, pt_loop_order, ordered_pt_loops = _validate_param_table_loops_structure(
        graph, topo, loop_by_node
    )

    sym_stages: List[Dict[str, Any]] = []
    sym_footprints: List[Dict[str, Any]] = []
    for idx, nid in enumerate(topo):
        n = nmap[nid]
        gx, gy, gz = node_grids[nid]
        rgx, rgy, rgz = node_req_grids[nid]
        ntiles = gx * gy * gz
        grid_ok = (gx == rgx and gy == rgy and gz == rgz)
        _, km = tile_modules[n.op_name]
        fp_res = prove_universal_intra_node_disjointness(
            km, n, bmap, phys_buf_ids, dims, (gx, gy, gz)
        )
        disj_ok = fp_res.is_safe
        disj_issues = list(fp_res.reasons)
        sfps = derive_stage_memory_footprints(km, n, bmap, phys_buf_ids, dims, (gx, gy, gz))
        lp_for_n = loop_by_node.get(nid)
        sym_stages.append({
            "node_idx": idx,
            "node_id": nid,
            "op_name": n.op_name,
            "grid_x": gx,
            "grid_y": gy,
            "grid_z": gz,
            "required_grid_x": rgx,
            "required_grid_y": rgy,
            "required_grid_z": rgz,
            "grid_matches_lowered": bool(grid_ok),
            "num_tiles": ntiles,
            "grid_expr": tuple(str(x) for x in resolved_grid_exprs[nid]),
            "required_grid_expr": tuple(str(x) for x in req_grid_exprs[nid]),
            "layer_scoped": nid in loop_by_node,
            "loop_id": lp_for_n.loop_id if lp_for_n is not None else None,
            "intra_node_writes_disjoint": bool(disj_ok),
            "intra_node_disjoint_issues": disj_issues,
            "footprint_proof_status": fp_res.status,
            "footprint_proof_kind": fp_res.proof_kind,
        })
        for fp in sfps:
            sym_footprints.append({
                "node_idx": idx,
                "node_id": nid,
                "param_name": fp.param_name,
                "buffer_name": fp.buffer_name,
                "phys_buf_id": fp.phys_buf_id,
                "is_write": fp.is_write,
                "is_atomic": fp.is_atomic,
                "byte_start": fp.byte_start,
                "byte_end": fp.byte_end,
                "is_conservative_overapprox": fp.is_conservative_overapprox,
                "has_indirect_index": fp.has_indirect_index,
                "out_of_bounds_detected": fp.out_of_bounds_detected,
                "intra_node_tile_disjoint": bool(disj_ok or fp.is_atomic or not fp.is_write),
            })

    cid_by_key: Dict[str, int] = {}
    sym_edges: List[Dict[str, Any]] = []
    sym_counter_map: Dict[int, Dict[str, Any]] = {}
    est_cartesian_deps = 0

    for e in edges_use:
        b = bmap[e.buffer]
        phys_id = phys_buf_ids[b.alias_of if b.alias_of is not None else b.name]
        u_idx = node_idx_map[e.src_node]
        v_idx = node_idx_map[e.dst_node]
        u_grid = node_grids[e.src_node]
        v_grid = node_grids[e.dst_node]
        u_nt = u_grid[0] * u_grid[1] * u_grid[2]
        v_nt = v_grid[0] * v_grid[1] * v_grid[2]
        if e.kind == "tile_local":
            # Universally prove tile_local locality (P0-2)
            src_lp = loop_by_node.get(e.src_node)
            dst_lp = loop_by_node.get(e.dst_node)
            src_pt = pt_loop_by_node.get(e.src_node)
            dst_pt = pt_loop_by_node.get(e.dst_node)
            if src_lp != dst_lp or src_pt != dst_pt:
                loc_ok = False
                loc_status = "proven_unsafe"
                loc_issues = [f"tile_local edge {e.edge_id!r} cannot cross MegaLayerLoop boundary"]
            elif u_grid != v_grid:
                loc_ok = False
                loc_status = "proven_unsafe"
                loc_issues = [f"tile_local edge {e.edge_id!r} grid mismatch {u_grid} != {v_grid}"]
            else:
                _, prod_km = tile_modules[nmap[e.src_node].op_name]
                _, cons_km = tile_modules[nmap[e.dst_node].op_name]
                loc_res = prove_tile_local_locality(
                    prod_km, nmap[e.src_node],
                    cons_km, nmap[e.dst_node],
                    e.buffer, bmap, phys_buf_ids, dims, u_grid,
                )
                loc_ok = loc_res.is_safe
                loc_status = loc_res.status
                loc_issues = list(loc_res.reasons)
            sym_edges.append({
                "edge_id": e.edge_id,
                "prod_node": u_idx,
                "cons_node": v_idx,
                "prod_node_id": e.src_node,
                "cons_node_id": e.dst_node,
                "is_tile_local": True,
                "tile_local_locality_proven": bool(loc_ok),
                "tile_local_proof_status": loc_status,
                "tile_local_issues": loc_issues,
                "phys_buf_id": phys_id,
                "buffer": e.buffer,
                "version": e.version,
                "counter_id": 0,
                "prod_tiles": u_nt,
                "wait_mult_kind": "one",
                "wait_mult_expr": "1",
            })
            est_cartesian_deps += u_nt
        else:
            w_kind, w_expr = _edge_wait_context(e, loop_by_node, loop_order)
            key = f"{e.src_node}:{e.buffer}:{e.version}"
            if key not in cid_by_key:
                cid_by_key[key] = len(cid_by_key)
            cid = cid_by_key[key]
            sym_edges.append({
                "edge_id": e.edge_id,
                "prod_node": u_idx,
                "cons_node": v_idx,
                "prod_node_id": e.src_node,
                "cons_node_id": e.dst_node,
                "is_tile_local": False,
                "tile_local_locality_proven": True,
                "tile_local_proof_status": "not_applicable",
                "tile_local_issues": [],
                "phys_buf_id": phys_id,
                "buffer": e.buffer,
                "version": e.version,
                "counter_id": cid,
                "prod_tiles": u_nt,
                "wait_mult_kind": w_kind,
                "wait_mult_expr": w_expr,
            })
            sym_counter_map[cid] = {
                "counter_id": cid,
                "prod_node": u_idx,
                "prod_node_id": e.src_node,
                "expected_tiles_per_layer": u_nt,
                "has_release_fence": True,
                "has_acquire_wait": True,
                "uses_layer_epoch_mult": (e.src_node in loop_by_node),
                "prod_num_layers": (
                    max(1, _eval_dim_val(loop_by_node[e.src_node].num_layers_dim, dims))
                    if e.src_node in loop_by_node
                    else 1
                ),
            }
            est_cartesian_deps += u_nt * v_nt

    sym_layer_loops: List[Dict[str, Any]] = []
    for lp in ordered_loops:
        n_layers = max(1, _eval_dim_val(lp.num_layers_dim, dims))
        ordered_body = [nid for nid in topo if nid in set(lp.body_node_ids)]
        last_nid = ordered_body[-1]
        first_nid = ordered_body[0]
        carried_buf = lp.carried_out_buffer or lp.carried_in_buffer
        key = f"__layer_end_{lp.loop_id}:{carried_buf or 'carry'}:0"
        if key not in cid_by_key:
            cid_by_key[key] = len(cid_by_key)
        l_cid = cid_by_key[key]
        last_nt = node_grids[last_nid][0] * node_grids[last_nid][1] * node_grids[last_nid][2]
        sym_counter_map[l_cid] = {
            "counter_id": l_cid,
            "prod_node": node_idx_map[last_nid],
            "prod_node_id": last_nid,
            "expected_tiles_per_layer": last_nt,
            "has_release_fence": True,
            "has_acquire_wait": True,
            "uses_layer_epoch_mult": True,
            "is_layer_barrier": True,
            "prod_num_layers": n_layers,
        }
        tasks_per_layer = sum(
            node_grids[nid][0] * node_grids[nid][1] * node_grids[nid][2] for nid in ordered_body
        )
        sym_layer_loops.append({
            "loop_id": lp.loop_id,
            "num_layers": n_layers,
            "num_layers_dim": lp.num_layers_dim,
            "layer_var": lp.layer_var,
            "body_node_indices": [node_idx_map[nid] for nid in ordered_body],
            "first_node_idx": node_idx_map[first_nid],
            "last_node_idx": node_idx_map[last_nid],
            "barrier_counter_id": l_cid,
            "barrier_expected_tiles": last_nt,
            "tasks_per_layer": tasks_per_layer,
            "uses_epoch_counters": True,
        })
        est_cartesian_deps = est_cartesian_deps + max(0, n_layers - 1) * last_nt * (
            node_grids[first_nid][0] * node_grids[first_nid][1] * node_grids[first_nid][2]
        )

    # Preserve single-loop Cartesian estimate scale for large loops (e.g. Llama-3 8B 32L)
    if len(sym_layer_loops) == 1:
        est_cartesian_deps = max(est_cartesian_deps, est_cartesian_deps * sym_layer_loops[0]["num_layers"])

    sym_layer_spec: Optional[Dict[str, Any]] = sym_layer_loops[0] if len(sym_layer_loops) == 1 else (
        {"loops": sym_layer_loops, **sym_layer_loops[0]} if sym_layer_loops else None
    )

    total_tasks = 0
    for nid in topo:
        nt = node_grids[nid][0] * node_grids[nid][1] * node_grids[nid][2]
        if nid in loop_by_node:
            nl = max(1, _eval_dim_val(loop_by_node[nid].num_layers_dim, dims))
            total_tasks += nt * nl
        else:
            total_tasks += nt

    sym_counters = [sym_counter_map[k] for k in sorted(sym_counter_map.keys())]
    return sym_stages, sym_edges, sym_counters, sym_footprints, sym_layer_spec, total_tasks, est_cartesian_deps


def _build_concrete_task_schedule(
    graph: MegaGraph,
    dims: Dict[str, int],
    *,
    num_ctas: int,
    scheduling_mode: str,
    resolved_grid_exprs: Optional[Dict[str, Tuple[Any, Any, Any]]] = None,
    tile_modules: Optional[Dict[str, Any]] = None,
    effective_edges: Optional[Sequence[MegaEdge]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Expand `graph` + `dims` into concrete `(tasks, deps, counters, accesses, layer_spec)`.

    Preserves exact topological stage ordering, `tile_local` co-location on the
    same worker CTA, cross-CTA `tile_dep` counter counts, monotonic per-layer
    epochs (including cross-MegaLayerLoop pre-loop/loop/post-loop/loop->loop),
    and physical buffer byte intervals (including aliased scratch arenas).
    """
    topo = graph.validate()
    nmap = graph.node_map()
    bmap = graph.buffer_map()
    node_idx_map = {nid: i for i, nid in enumerate(topo)}
    edges_use = list(effective_edges) if effective_edges is not None else list(graph.edges)

    loop_by_node, loop_order, _ordered_loops = _validate_layer_loops_structure(graph, topo)

    # Compute concrete grid sizes per node
    node_grids: Dict[str, Tuple[int, int, int]] = {}
    for nid in topo:
        n = nmap[nid]
        g_expr = resolved_grid_exprs[nid] if (resolved_grid_exprs and nid in resolved_grid_exprs) else n.grid_dims
        gx = max(1, _eval_dim_val(g_expr[0], dims))
        gy = max(1, _eval_dim_val(g_expr[1], dims))
        gz = max(1, _eval_dim_val(g_expr[2], dims))
        node_grids[nid] = (gx, gy, gz)

    # Identify tile_local fusion groups (connected components along tile_local edges)
    local_parent: Dict[str, str] = {nid: nid for nid in topo}
    for e in edges_use:
        if e.kind == "tile_local":
            # Consumer inherits producer's tile->worker mapping
            local_parent[e.dst_node] = local_parent[e.src_node]

    # Resolve physical buffer IDs & byte ranges
    phys_buf_ids: Dict[str, int] = {}
    for b in graph.buffers:
        phys_name = b.alias_of if b.alias_of is not None else b.name
        if phys_name not in phys_buf_ids:
            phys_buf_ids[phys_name] = len(phys_buf_ids)

    # Build ordered execution segments: (layer_idx, node_ids_in_order)
    segments: List[Tuple[int, List[str]]] = []
    emitted_loops: Set[str] = set()
    layer_spec: Optional[Dict[str, Any]] = None
    if len(graph.layer_loops) == 1 and set(graph.layer_loops[0].body_node_ids) == set(topo):
        lp = graph.layer_loops[0]
        n_layers = max(1, _eval_dim_val(lp.num_layers_dim, dims))
        ordered_body = [nid for nid in topo if nid in set(lp.body_node_ids)]
        for l_idx in range(n_layers):
            segments.append((l_idx, ordered_body))
        tasks_per_layer = sum(
            node_grids[nid][0] * node_grids[nid][1] * node_grids[nid][2] for nid in ordered_body
        )
        layer_spec = {
            "num_layers": n_layers,
            "nodes_per_layer": len(ordered_body),
            "tasks_per_layer": tasks_per_layer,
            "uses_epoch_counters": True,
        }
    else:
        for nid in topo:
            if nid in loop_by_node:
                lp = loop_by_node[nid]
                if lp.loop_id in emitted_loops:
                    continue
                emitted_loops.add(lp.loop_id)
                n_layers = max(1, _eval_dim_val(lp.num_layers_dim, dims))
                ordered_body = [x for x in topo if x in set(lp.body_node_ids)]
                for l_idx in range(n_layers):
                    segments.append((l_idx, ordered_body))
            else:
                segments.append((0, [nid]))

    tasks: List[Dict[str, Any]] = []
    worker_next_order: Dict[int, int] = {w: 0 for w in range(max(1, num_ctas))}
    # Map (layer_idx, node_id, tx, ty, tz) -> task_id
    task_lookup: Dict[Tuple[int, str, int, int, int], int] = {}
    # Map (layer_idx, node_id) -> list of task_ids
    node_layer_tasks: Dict[Tuple[int, str], List[int]] = {}
    # Stage counter monotonically increases per (layer, node) to ensure deadlock-free static order
    stage_counter = 0

    for l_idx, seg_nodes in segments:
        for nid in seg_nodes:
            n = nmap[nid]
            gx, gy, gz = node_grids[nid]
            n_tids: List[int] = []
            lin = 0
            for tz in range(gz):
                for ty in range(gy):
                    for tx in range(gx):
                        # Co-locate tile_local producer & consumer tiles onto identical worker CTA
                        w_id = lin % max(1, num_ctas)
                        w_ord = worker_next_order[w_id]
                        worker_next_order[w_id] = w_ord + 1
                        tid = len(tasks)
                        tasks.append({
                            "task_id": tid,
                            "node_id": nid,
                            "node_idx": node_idx_map[nid],
                            "op_name": n.op_name,
                            "layer_idx": l_idx,
                            "tile_x": tx,
                            "tile_y": ty,
                            "tile_z": tz,
                            "worker_id": w_id,
                            "worker_order": w_ord,
                            "stage": stage_counter,
                        })
                        task_lookup[(l_idx, nid, tx, ty, tz)] = tid
                        n_tids.append(tid)
                        lin += 1
            node_layer_tasks[(l_idx, nid)] = n_tids
            stage_counter += 1

    # Build dependency edges and counters
    deps: List[Dict[str, Any]] = []
    counters: List[Dict[str, Any]] = []
    # Unique counter ID per producer node (reused with monotonic epoch = layer_idx + 1 across layers!)
    node_counter_id: Dict[str, int] = {}
    counter_records: Dict[Tuple[int, int], Dict[str, Any]] = {}

    def _get_counter_id(src_nid: str, buf_name: str, ver: int) -> int:
        key = f"{src_nid}:{buf_name}:{ver}"
        if key not in node_counter_id:
            node_counter_id[key] = len(node_counter_id)
        return node_counter_id[key]

    seen_layers_for_nodes: Dict[str, List[int]] = {}
    for l_idx, seg_nodes in segments:
        for nid in seg_nodes:
            seen_layers_for_nodes.setdefault(nid, []).append(l_idx)

    for e in edges_use:
        src_layers = seen_layers_for_nodes.get(e.src_node, [0])
        dst_layers = seen_layers_for_nodes.get(e.dst_node, [0])
        b = bmap[e.buffer]
        phys_id = phys_buf_ids[b.alias_of if b.alias_of is not None else b.name]
        w_kind, _w_expr = _edge_wait_context(e, loop_by_node, loop_order)

        if e.kind == "tile_local":
            common_layers = sorted(set(src_layers) & set(dst_layers)) or [0]
            for l_idx in common_layers:
                epoch = l_idx + 1
                gx, gy, gz = node_grids[e.src_node]
                for tz in range(gz):
                    for ty in range(gy):
                        for tx in range(gx):
                            p_tid = task_lookup[(l_idx, e.src_node, tx, ty, tz)]
                            c_tid = task_lookup[(l_idx, e.dst_node, tx, ty, tz)]
                            deps.append({
                                "prod_task": p_tid,
                                "cons_task": c_tid,
                                "is_tile_local": True,
                                "buf_id": phys_id,
                                "version": e.version,
                                "counter_id": 0,
                                "epoch": epoch,
                            })
        else:
            cid = _get_counter_id(e.src_node, e.buffer, e.version)
            if w_kind == "one":
                # Pre-loop producer runs ONCE (layer 0); EVERY consumer layer waits on epoch 1!
                p_tids = node_layer_tasks[(0, e.src_node)]
                for dl in dst_layers:
                    c_tids = node_layer_tasks[(dl, e.dst_node)]
                    for p_tid in p_tids:
                        for c_tid in c_tids:
                            deps.append({
                                "prod_task": p_tid,
                                "cons_task": c_tid,
                                "is_tile_local": False,
                                "buf_id": phys_id,
                                "version": e.version,
                                "counter_id": cid,
                                "epoch": 1,
                            })
                counter_records[(cid, 1)] = {
                    "counter_id": cid,
                    "expected_count": len(p_tids),
                    "epoch": 1,
                    "has_release_fence": True,
                    "has_acquire_wait": True,
                }
            elif w_kind == "layer_plus_one":
                # Same-loop producer & consumer: layer l waits on epoch l + 1
                common_layers = sorted(set(src_layers) & set(dst_layers)) or [0]
                for l_idx in common_layers:
                    epoch = l_idx + 1
                    p_tids = node_layer_tasks[(l_idx, e.src_node)]
                    c_tids = node_layer_tasks[(l_idx, e.dst_node)]
                    for p_tid in p_tids:
                        for c_tid in c_tids:
                            deps.append({
                                "prod_task": p_tid,
                                "cons_task": c_tid,
                                "is_tile_local": False,
                                "buf_id": phys_id,
                                "version": e.version,
                                "counter_id": cid,
                                "epoch": epoch,
                            })
                    counter_records[(cid, epoch)] = {
                        "counter_id": cid,
                        "expected_count": len(p_tids),
                        "epoch": epoch,
                        "has_release_fence": True,
                        "has_acquire_wait": True,
                    }
            else:
                # Producer in a completed preceding loop -> post-loop or subsequent loop:
                # consumer waits on ALL producer layers completing (epoch = len(src_layers))!
                final_epoch = len(src_layers)
                all_p_tids = [tid for sl in src_layers for tid in node_layer_tasks[(sl, e.src_node)]]
                for dl in dst_layers:
                    c_tids = node_layer_tasks[(dl, e.dst_node)]
                    for p_tid in all_p_tids:
                        for c_tid in c_tids:
                            deps.append({
                                "prod_task": p_tid,
                                "cons_task": c_tid,
                                "is_tile_local": False,
                                "buf_id": phys_id,
                                "version": e.version,
                                "counter_id": cid,
                                "epoch": final_epoch,
                            })
                counter_records[(cid, final_epoch)] = {
                    "counter_id": cid,
                    "expected_count": len(all_p_tids),
                    "epoch": final_epoch,
                    "has_release_fence": True,
                    "has_acquire_wait": True,
                }

    # Add cross-layer carried-buffer dependency barrier between layer l and layer l+1
    for lp in graph.layer_loops:
        n_layers = max(1, _eval_dim_val(lp.num_layers_dim, dims))
        if n_layers > 1 and lp.body_node_ids:
            last_nid = lp.body_node_ids[-1]
            first_nid = lp.body_node_ids[0]
            carried_buf = lp.carried_out_buffer or lp.carried_in_buffer
            phys_id = 0
            if carried_buf and carried_buf in bmap:
                cb = bmap[carried_buf]
                phys_id = phys_buf_ids[cb.alias_of if cb.alias_of is not None else cb.name]
            cid = _get_counter_id(f"__layer_end_{lp.loop_id}", carried_buf or "carry", 0)
            for l_idx in range(n_layers - 1):
                epoch = l_idx + 1
                p_tids = node_layer_tasks[(l_idx, last_nid)]
                c_tids = node_layer_tasks[(l_idx + 1, first_nid)]
                for p_tid in p_tids:
                    for c_tid in c_tids:
                        deps.append({
                            "prod_task": p_tid,
                            "cons_task": c_tid,
                            "is_tile_local": False,
                            "buf_id": phys_id,
                            "version": l_idx,
                            "counter_id": cid,
                            "epoch": epoch,
                        })
                counter_records[(cid, epoch)] = {
                    "counter_id": cid,
                    "expected_count": len(p_tids),
                    "epoch": epoch,
                    "has_release_fence": True,
                    "has_acquire_wait": True,
                }

    counters = [counter_records[k] for k in sorted(counter_records.keys())]

    # Build physical memory access records directly from executable KernelIR address expressions
    # (NEVER fabricated equal-sized contiguous slices!).
    accesses: List[Dict[str, Any]] = []
    for t in tasks:
        nid = t["node_id"]
        n = nmap[nid]
        tid = t["task_id"]
        gx, gy, gz = node_grids[nid]
        if tile_modules is not None and n.op_name in tile_modules:
            _, km = tile_modules[n.op_name]
            derived_fps = derive_tile_memory_footprints(
                km,
                n,
                bmap,
                phys_buf_ids,
                dims,
                (int(t["tile_x"]), int(t["tile_y"]), int(t["tile_z"])),
                (gx, gy, gz),
            )
            for fp in derived_fps:
                accesses.extend(fp.to_access_dicts(tid))
        else:
            # Fallback when called standalone without lowered KIR: conservative full-buffer overapproximation
            # (NEVER fabricate optimistic disjoint slices without executable KIR derivation!).
            for bind in n.input_bindings.values():
                b = bmap[bind.buffer]
                phys_name = b.alias_of if b.alias_of is not None else b.name
                phys_id = phys_buf_ids[phys_name]
                sz = max(1, b.num_bytes_concrete(dims))
                base = b.alias_byte_offset if b.alias_of is not None else 0
                accesses.append({
                    "task_id": tid,
                    "phys_buf_id": phys_id,
                    "is_write": False,
                    "is_atomic": False,
                    "byte_start": base,
                    "byte_end": base + sz,
                    "is_conservative_overapprox": True,
                })
            for bind in n.output_bindings.values():
                b = bmap[bind.buffer]
                phys_name = b.alias_of if b.alias_of is not None else b.name
                phys_id = phys_buf_ids[phys_name]
                sz = max(1, b.num_bytes_concrete(dims))
                base = b.alias_byte_offset if b.alias_of is not None else 0
                accesses.append({
                    "task_id": tid,
                    "phys_buf_id": phys_id,
                    "is_write": True,
                    "is_atomic": bind.is_atomic,
                    "byte_start": base,
                    "byte_end": base + sz,
                    "is_conservative_overapprox": True,
                })

    return tasks, deps, counters, accesses, layer_spec


def _align_up_int(val: int, align: int) -> int:
    if align <= 1:
        return int(val)
    return ((int(val) + align - 1) // align) * align


def _build_fusion_groups(
    node_ids: Sequence[str],
    effective_edges: Sequence[MegaEdge],
) -> Tuple[List[List[str]], Dict[int, List[int]], Dict[int, List[int]]]:
    """Partition `node_ids` into `tile_local` fusion groups in deterministic topological quotient order.

    Returns `(groups, g_preds, g_succs)` where:
      - `groups[gi]` is the topologically ordered list of `node_id`s in fusion group `gi`,
      - `g_preds[gi]` is the sorted list of intra-region predecessor group indices of `gi`,
      - `g_succs[gi]` is the sorted list of intra-region successor group indices of `gi`.
    """
    node_set = set(node_ids)
    pos_map = {nid: i for i, nid in enumerate(node_ids)}
    # Union-find over tile_local edges within `node_ids` so chains AND 1-to-many tile_local
    # fan-outs stay in the same CTA fusion group in exact topological order.
    parent: Dict[str, str] = {nid: nid for nid in node_ids}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if pos_map[ra] <= pos_map[rb]:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for e in effective_edges:
        if e.kind == "tile_local" and e.src_node in node_set and e.dst_node in node_set:
            _union(e.src_node, e.dst_node)

    comp_map: Dict[str, List[str]] = {}
    for nid in node_ids:
        comp_map.setdefault(_find(nid), []).append(nid)
    raw_groups = [comp_map[root] for root in sorted(comp_map.keys(), key=lambda r: pos_map[r])]

    node_to_raw: Dict[str, int] = {}
    for ri, grp in enumerate(raw_groups):
        for nid in grp:
            node_to_raw[nid] = ri

    raw_adj: Dict[int, Set[int]] = {i: set() for i in range(len(raw_groups))}
    raw_indeg: Dict[int, int] = {i: 0 for i in range(len(raw_groups))}
    for e in effective_edges:
        if e.src_node in node_to_raw and e.dst_node in node_to_raw:
            gu, gv = node_to_raw[e.src_node], node_to_raw[e.dst_node]
            if gu != gv and gv not in raw_adj[gu]:
                raw_adj[gu].add(gv)
                raw_indeg[gv] += 1

    ready = sorted(i for i, d in raw_indeg.items() if d == 0)
    ordered_raw: List[int] = []
    while ready:
        ri = ready.pop(0)
        ordered_raw.append(ri)
        for rj in sorted(raw_adj[ri]):
            raw_indeg[rj] -= 1
            if raw_indeg[rj] == 0:
                ready.append(rj)
                ready.sort()
    if len(ordered_raw) != len(raw_groups):
        raise MegaIRValidationError(
            "tile_local fusion creates a cycle in the quotient dependency graph; "
            "change one edge to tile_dep to preserve acyclic stage ordering"
        )

    raw_to_final = {ri: fi for fi, ri in enumerate(ordered_raw)}
    groups = [raw_groups[ri] for ri in ordered_raw]
    g_preds: Dict[int, List[int]] = {fi: [] for fi in range(len(groups))}
    g_succs: Dict[int, List[int]] = {fi: [] for fi in range(len(groups))}
    for ri, succs in raw_adj.items():
        fu = raw_to_final[ri]
        for rj in succs:
            fv = raw_to_final[rj]
            g_succs[fu].append(fv)
            g_preds[fv].append(fu)
    for fi in range(len(groups)):
        g_preds[fi].sort()
        g_succs[fi].sort()
    return groups, g_preds, g_succs


def _partition_graph_regions(
    topo: Sequence[str],
    loop_by_node: Dict[str, MegaLayerLoop],
    effective_edges: Sequence[MegaEdge],
    pt_loop_by_node: Optional[Dict[str, MegaParamTableLoop]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Split `topo` into sequential execution regions (contiguous non-loop segments,
    `MegaLayerLoop`s, and `MegaParamTableLoop`s).

    Each region contains its fusion groups, intra-region quotient DAG (`g_preds`/`g_succs`),
    and globally unique fusion group IDs `global_group_ids`.
    """
    pt_map = pt_loop_by_node or {}
    raw_regions: List[Tuple[Optional[MegaLayerLoop], Optional[MegaParamTableLoop], List[str]]] = []
    emitted_loops: Set[str] = set()
    non_loop_buf: List[str] = []

    def _flush() -> None:
        if non_loop_buf:
            raw_regions.append((None, None, list(non_loop_buf)))
            non_loop_buf.clear()

    for nid in topo:
        if nid in loop_by_node:
            _flush()
            lp = loop_by_node[nid]
            if lp.loop_id in emitted_loops:
                continue
            emitted_loops.add(lp.loop_id)
            ordered_body = [x for x in topo if x in set(lp.body_node_ids)]
            raw_regions.append((lp, None, ordered_body))
        elif nid in pt_map:
            _flush()
            pt = pt_map[nid]
            if pt.loop_id in emitted_loops:
                continue
            emitted_loops.add(pt.loop_id)
            ordered_body = [x for x in topo if x in set(pt.body_node_ids)]
            raw_regions.append((None, pt, ordered_body))
        else:
            non_loop_buf.append(nid)
    _flush()

    regions: List[Dict[str, Any]] = []
    node_to_global_gid: Dict[str, int] = {}
    next_gid = 0
    for r_idx, (lp_obj, pt_obj, nids) in enumerate(raw_regions):
        groups, g_preds, g_succs = _build_fusion_groups(nids, effective_edges)
        global_gids = [next_gid + gi for gi in range(len(groups))]
        for gi, grp in enumerate(groups):
            for nid in grp:
                node_to_global_gid[nid] = global_gids[gi]
        next_gid += len(groups)
        regions.append({
            "region_idx": r_idx,
            "loop_obj": lp_obj,
            "pt_loop_obj": pt_obj,
            "node_ids": nids,
            "groups": groups,
            "g_preds": g_preds,
            "g_succs": g_succs,
            "global_group_ids": global_gids,
        })
    return regions, node_to_global_gid


def _kir_param_smem_handoff_compatible(km: Any, param_name: str) -> Tuple[bool, str]:
    """Verify at executable KIR level that `param_name` can be safely remapped to a CTA SMEM slice."""
    from bean_kir import (
        KArrayRef, KAssign, KAsyncCopyG2S, KBinOp, KDeclPtr, KDeclScalar, KFma,
        KIf, KLetExpr, KLoadGmem, KLoadSmem, KLoop, KMonoidCombine, KOracleCall,
        KPopOp, KRand, KSafeIdx, KSelect, KStoreGmem, KStoreSmem, KTileScan,
        KUnOp, KVar, KVecLoadPack, KVecStorePack,
    )

    tile_vars: Set[str] = {"blockIdx.x", "blockIdx.y", "blockIdx.z", "tile_x", "tile_y", "tile_z"}

    def _expr_uses_tile_var(e: Any) -> bool:
        if e is None:
            return False
        if isinstance(e, KVar):
            return e.name in tile_vars
        if isinstance(e, KBinOp):
            return _expr_uses_tile_var(e.lhs) or _expr_uses_tile_var(e.rhs)
        if isinstance(e, KUnOp):
            return _expr_uses_tile_var(e.arg)
        if isinstance(e, KFma):
            return _expr_uses_tile_var(e.a) or _expr_uses_tile_var(e.b) or _expr_uses_tile_var(e.c)
        if isinstance(e, KSelect):
            return _expr_uses_tile_var(e.cond) or _expr_uses_tile_var(e.true_val) or _expr_uses_tile_var(e.false_val)
        if isinstance(e, KLetExpr):
            return any(_expr_uses_tile_var(getattr(s, "init", None) or getattr(s, "rhs", None)) for s in e.stmts) or _expr_uses_tile_var(e.result)
        if isinstance(e, KSafeIdx):
            return _expr_uses_tile_var(e.expr) or _expr_uses_tile_var(e.bound_expr)
        if isinstance(e, KLoadGmem):
            return _expr_uses_tile_var(e.offset_u64)
        if isinstance(e, KLoadSmem):
            return _expr_uses_tile_var(e.slot_expr) or _expr_uses_tile_var(e.idx_expr)
        if isinstance(e, KArrayRef):
            return any(_expr_uses_tile_var(ix) for ix in e.indices)
        return False

    issue: List[str] = []

    def _walk(stmts: Sequence[Any]) -> None:
        for st in stmts:
            if issue:
                return
            if isinstance(st, KDeclScalar):
                if st.init is not None and _expr_uses_tile_var(st.init):
                    tile_vars.add(st.name)
            elif isinstance(st, KAssign):
                if isinstance(st.lhs, KVar) and _expr_uses_tile_var(st.rhs):
                    tile_vars.add(st.lhs.name)
            elif isinstance(st, KAsyncCopyG2S):
                if st.src_tensor == param_name:
                    issue.append("uses_cp_async_g2s")
                    return
            elif isinstance(st, (KVecLoadPack, KVecStorePack)):
                if st.tensor == param_name:
                    if _expr_uses_tile_var(st.vec_idx):
                        issue.append("vec_idx_depends_on_tile_id")
                        return
            elif isinstance(st, KDeclPtr):
                if st.base_tensor == param_name:
                    if not _expr_uses_tile_var(st.offset_u64):
                        issue.append("decl_ptr_base_not_tile_shifted")
                        return
            elif isinstance(st, KStoreGmem):
                if st.tensor == param_name and st.is_atomic:
                    issue.append("atomic_store_on_handoff_param")
                    return
            elif isinstance(st, KLoop):
                if _expr_uses_tile_var(st.start) or _expr_uses_tile_var(st.end):
                    tile_vars.add(st.var)
                _walk(st.body)
            elif isinstance(st, KIf):
                _walk(st.then_body)
                _walk(st.else_body)
            elif isinstance(st, KTileScan):
                _walk(st.body_stmts)
                _walk(st.epilogue_stmts)

    _walk(km.body)
    if issue:
        return False, issue[0]
    return True, ""


def _rewrite_km_for_smem_handoff(
    km: Any,
    smem_param_names: Sequence[str],
    smem_param_modes: Optional[Dict[str, str]] = None,
) -> Any:
    """Deep-copy `km` and remap all accesses to `p ∈ smem_param_names` into a CTA SMEM slice.

    Supports BOTH:
      - `flat_1d` (default): `off - __bean_smem_base_<p>`
      - `strided_2d` (P1-12 compact 2D GEMM tile packing):
          `(((off - __bean_smem_base_<p>) / __bean_smem_stride_<p>) * __bean_smem_pw_<p>)
           + ((off - __bean_smem_base_<p>) % __bean_smem_stride_<p>)`
    Guarantees every pointer access into `__bean_mega_smem + off` stays strictly in-bounds
    `[0, slice_elems)` with ZERO negative pointer arithmetic / UB!
    """
    from bean_kir import (
        KArrayRef, KAssign, KAsyncCopyG2S, KBinOp, KDeclPtr, KDeclScalar, KFma,
        KIf, KLetExpr, KLoadGmem, KLoadSmem, KLoop, KMonoidCombine, KOracleCall,
        KPopOp, KRand, KSafeIdx, KSelect, KStoreGmem, KStoreSmem, KTileScan,
        KUnOp, KVar, KVecLoadPack, KVecStorePack,
    )

    km2 = copy.deepcopy(km)
    pset = set(smem_param_names)
    modes = dict(smem_param_modes or {})
    for pname in sorted(smem_param_names):
        km2.params.append(Param(f"__bean_smem_base_{pname}", "u64", (), is_output=False))
        if modes.get(pname, "flat_1d") == "strided_2d":
            km2.params.append(Param(f"__bean_smem_stride_{pname}", "u64", (), is_output=False))
            km2.params.append(Param(f"__bean_smem_pw_{pname}", "u64", (), is_output=False))

    def _remap_offset(tensor_name: str, off_expr: Any) -> Any:
        rel1 = KBinOp("-", off_expr, KVar(f"__bean_smem_base_{tensor_name}"))
        if modes.get(tensor_name, "flat_1d") == "strided_2d":
            rel2 = KBinOp("-", copy.deepcopy(off_expr), KVar(f"__bean_smem_base_{tensor_name}"))
            return KBinOp(
                "+",
                KBinOp(
                    "*",
                    KBinOp("/", rel1, KVar(f"__bean_smem_stride_{tensor_name}")),
                    KVar(f"__bean_smem_pw_{tensor_name}"),
                ),
                KBinOp("%", rel2, KVar(f"__bean_smem_stride_{tensor_name}")),
            )
        return rel1

    def _rw_expr(e: Any) -> Any:
        if e is None:
            return None
        if isinstance(e, KLoadGmem):
            e.offset_u64 = _rw_expr(e.offset_u64)
            if e.tensor in pset:
                e.offset_u64 = _remap_offset(e.tensor, e.offset_u64)
            return e
        if isinstance(e, KBinOp):
            e.lhs = _rw_expr(e.lhs)
            e.rhs = _rw_expr(e.rhs)
            return e
        if isinstance(e, KUnOp):
            e.arg = _rw_expr(e.arg)
            return e
        if isinstance(e, KFma):
            e.a = _rw_expr(e.a)
            e.b = _rw_expr(e.b)
            e.c = _rw_expr(e.c)
            return e
        if isinstance(e, KSelect):
            e.cond = _rw_expr(e.cond)
            e.true_val = _rw_expr(e.true_val)
            e.false_val = _rw_expr(e.false_val)
            return e
        if isinstance(e, KLetExpr):
            _rw_stmts(e.stmts)
            e.result = _rw_expr(e.result)
            return e
        if isinstance(e, KSafeIdx):
            e.expr = _rw_expr(e.expr)
            e.bound_expr = _rw_expr(e.bound_expr)
            return e
        if isinstance(e, KLoadSmem):
            if e.slot_expr is not None:
                e.slot_expr = _rw_expr(e.slot_expr)
            e.idx_expr = _rw_expr(e.idx_expr)
            return e
        if isinstance(e, KArrayRef):
            e.indices = [_rw_expr(ix) for ix in e.indices]
            return e
        if isinstance(e, KPopOp):
            e.length_expr = _rw_expr(e.length_expr)
            if e.arg_expr is not None:
                e.arg_expr = _rw_expr(e.arg_expr)
            return e
        if isinstance(e, KOracleCall):
            e.base_offset_u64 = _rw_expr(e.base_offset_u64)
            e.vec_len_expr = _rw_expr(e.vec_len_expr)
            return e
        if isinstance(e, KRand):
            e.seed = _rw_expr(e.seed)
            e.stream = _rw_expr(e.stream)
            e.step = _rw_expr(e.step)
            if e.bound_expr is not None:
                e.bound_expr = _rw_expr(e.bound_expr)
            return e
        return e

    def _rw_stmts(stmts: Sequence[Any]) -> None:
        for st in stmts:
            if isinstance(st, KDeclScalar):
                if st.init is not None:
                    st.init = _rw_expr(st.init)
            elif isinstance(st, KDeclPtr):
                st.offset_u64 = _rw_expr(st.offset_u64)
                if st.base_tensor in pset:
                    st.offset_u64 = _remap_offset(st.base_tensor, st.offset_u64)
            elif isinstance(st, KAssign):
                st.lhs = _rw_expr(st.lhs)
                st.rhs = _rw_expr(st.rhs)
            elif isinstance(st, KStoreGmem):
                st.offset_u64 = _rw_expr(st.offset_u64)
                st.val = _rw_expr(st.val)
                if st.tensor in pset:
                    st.offset_u64 = _remap_offset(st.tensor, st.offset_u64)
            elif isinstance(st, KStoreSmem):
                if st.slot_expr is not None:
                    st.slot_expr = _rw_expr(st.slot_expr)
                st.idx_expr = _rw_expr(st.idx_expr)
                st.val = _rw_expr(st.val)
            elif isinstance(st, KVecLoadPack):
                st.base_offset_u64 = _rw_expr(st.base_offset_u64)
                st.vec_idx = _rw_expr(st.vec_idx)
                if st.tensor in pset:
                    st.base_offset_u64 = _remap_offset(st.tensor, st.base_offset_u64)
            elif isinstance(st, KVecStorePack):
                st.base_offset_u64 = _rw_expr(st.base_offset_u64)
                st.vec_idx = _rw_expr(st.vec_idx)
                st.vals = [_rw_expr(v) for v in st.vals]
                if st.tensor in pset:
                    st.base_offset_u64 = _remap_offset(st.tensor, st.base_offset_u64)
            elif isinstance(st, KMonoidCombine):
                st.dst_vars = [_rw_expr(v) for v in st.dst_vars]
                st.src_vars = [_rw_expr(v) for v in st.src_vars]
            elif isinstance(st, KLoop):
                st.start = _rw_expr(st.start)
                st.end = _rw_expr(st.end)
                st.step = _rw_expr(st.step)
                _rw_stmts(st.body)
            elif isinstance(st, KIf):
                st.cond = _rw_expr(st.cond)
                _rw_stmts(st.then_body)
                _rw_stmts(st.else_body)
            elif isinstance(st, KTileScan):
                _rw_stmts(st.body_stmts)
                st.input_exprs = [_rw_expr(v) for v in st.input_exprs]
                if st.reset_expr is not None:
                    st.reset_expr = _rw_expr(st.reset_expr)
                _rw_stmts(st.epilogue_stmts)

    _rw_stmts(km2.body)
    return km2


def _derive_smem_handoff_slice(
    graph: MegaGraph,
    prod_node: MegaNode,
    prod_km: Any,
    cons_entries: Sequence[Tuple[MegaNode, Any, str]],
    buffer_name: str,
    bmap: Dict[str, MegaBuffer],
    phys_buf_ids: Dict[str, int],
    dims: Dict[str, int],
    grid_val: Tuple[int, int, int],
    *,
    prod_param: str = "",
) -> Tuple[bool, str, Dict[str, Any]]:
    """Derive exact constant-width SMEM handoff slice `(slice_bytes, tile_base_elems_c_expr, dim_guards)`.

    Proves:
      1. Zero indirect / overapproximated / periodic / OOB accesses on `buffer_name`.
      2. Identical affine tile strides `(c_tx, c_ty, c_tz)` across producer writes & all consumer reads.
      3. Consumer read box `[c_lo, c_hi)` is strictly inside producer write box `[p_lo, p_hi)`.
      4. Concrete verification on tile `(0,0,0)`, neighbor tiles `(1,0,0)/(0,1,0)/(0,0,1)`, and
         boundary tile `(gx-1, gy-1, gz-1)` confirms every access lies in `[tile_base, tile_base + slice_bytes)`.
    """
    buf = bmap[buffer_name]
    elem_b = max(1, buf.elem_bytes)
    alias_off = buf.alias_byte_offset if buf.alias_of is not None else 0
    gx, gy, gz = grid_val

    def _extract_aff_box(km_x: Any, node_x: MegaNode, is_w: bool, dims_use: Dict[str, int], g_use: Tuple[int, int, int]):
        fps = [
            f for f in derive_tile_memory_footprints(km_x, node_x, bmap, phys_buf_ids, dims_use, (0, 0, 0), g_use)
            if f.buffer_name == buffer_name and f.is_write == is_w
        ]
        if not fps:
            return None, "no_accesses_found"
        for f in fps:
            if f.has_indirect_index or f.is_conservative_overapprox or f.out_of_bounds_detected:
                return None, "indirect_or_overapprox_or_oob"
            if not f.periodic_sets:
                return None, "missing_periodic_sets"
        coeffs: Optional[Tuple[int, int, int]] = None
        lo_b: Optional[int] = None
        hi_b: Optional[int] = None
        for f in fps:
            for ps in f.periodic_sets:
                if not ps.is_exact or ps.period_bytes != 0:
                    return None, "periodic_or_non_exact_access"
                sa = ps.sym_aff
                if sa is None or not sa.exact or sa.period_elems != 0:
                    return None, "non_affine_tile_access"
                if sa.c_tx < 0 or sa.c_ty < 0 or sa.c_tz < 0:
                    return None, "negative_tile_stride"
                c_tup = (sa.c_tx, sa.c_ty, sa.c_tz)
                if coeffs is None:
                    coeffs = c_tup
                elif coeffs != c_tup:
                    return None, "inconsistent_tile_strides"
                cur_lo = sa.local_lo
                cur_hi = sa.local_hi + max(1, ps.elem_span_bytes)
                lo_b = cur_lo if lo_b is None else min(lo_b, cur_lo)
                hi_b = cur_hi if hi_b is None else max(hi_b, cur_hi)
        assert coeffs is not None and lo_b is not None and hi_b is not None
        return (coeffs, lo_b, hi_b), ""

    p_box, p_err = _extract_aff_box(prod_km, prod_node, True, dims, grid_val)
    if p_box is None:
        return False, p_err, {}
    p_coeffs, p_lo, p_hi = p_box
    if p_hi <= p_lo:
        return False, "empty_producer_slice", {}
    if any((v % elem_b) != 0 for v in (*p_coeffs, p_lo)):
        return False, "unaligned_element_stride", {}

    for c_node, c_km, _c_param in cons_entries:
        c_box, c_err = _extract_aff_box(c_km, c_node, False, dims, grid_val)
        if c_box is not None:
            c_coeffs, c_lo, c_hi = c_box
            if c_coeffs != p_coeffs:
                return False, "consumer_tile_stride_mismatch", {}
            if c_lo < p_lo or c_hi > p_hi:
                return False, "consumer_exceeds_producer_slice_box", {}
        elif c_err == "non_affine_tile_access":
            # P1-12: For intra-tile non-affine reads (e.g. RoPE partner swap `clamp_idx(partner, HD)`),
            # `prove_tile_local_locality` proves `ConsReads(t) ⊆ ProdWrites(t)` for ALL tiles `t`, and
            # `ProdWrites(t) ⊆ [base(t), base(t) + slice_bytes)` is proven above; by transitivity,
            # `ConsReads(t) ⊆ [base(t), base(t) + slice_bytes)`! Still require exact non-indirect
            # footprints AND verify concrete containment on all checked tiles below.
            loc_chk = prove_tile_local_locality(
                prod_km, prod_node, c_km, c_node, buffer_name, bmap, phys_buf_ids, dims, grid_val
            )
            if not loc_chk.is_safe:
                return False, "consumer_non_affine_not_tile_local", {}
            cfps0 = [
                f for f in derive_tile_memory_footprints(c_km, c_node, bmap, phys_buf_ids, dims, (0, 0, 0), grid_val)
                if f.buffer_name == buffer_name and not f.is_write
            ]
            if not cfps0 or any(f.has_indirect_index or f.is_conservative_overapprox or f.out_of_bounds_detected for f in cfps0):
                return False, "consumer_indirect_or_overapprox_or_oob", {}
        else:
            return False, f"consumer_{c_err}", {}

    raw_slice_bytes = p_hi - p_lo
    slice_bytes = _align_up_int(raw_slice_bytes, 16)

    # Concrete verification across (0,0,0), neighbors, and boundary tile (gx-1, gy-1, gz-1)
    check_tiles: List[Tuple[int, int, int]] = [(0, 0, 0)]
    if gx > 1:
        check_tiles.append((1, 0, 0))
    if gy > 1:
        check_tiles.append((0, 1, 0))
    if gz > 1:
        check_tiles.append((0, 0, 1))
    if (gx - 1, gy - 1, gz - 1) not in check_tiles:
        check_tiles.append((gx - 1, gy - 1, gz - 1))

    c_tx_b, c_ty_b, c_tz_b = p_coeffs
    for tc in check_tiles:
        exp_base_b = alias_off + tc[0] * c_tx_b + tc[1] * c_ty_b + tc[2] * c_tz_b + p_lo
        exp_end_b = exp_base_b + slice_bytes
        pfps = [
            f for f in derive_tile_memory_footprints(prod_km, prod_node, bmap, phys_buf_ids, dims, tc, grid_val)
            if f.buffer_name == buffer_name and f.is_write
        ]
        for f in pfps:
            for s, e in f.intervals():
                if s < exp_base_b or e > exp_end_b:
                    return False, "producer_concrete_tile_oob_slice", {}
        for c_node, c_km, _ in cons_entries:
            cfps = [
                f for f in derive_tile_memory_footprints(c_km, c_node, bmap, phys_buf_ids, dims, tc, grid_val)
                if f.buffer_name == buffer_name and not f.is_write
            ]
            for f in cfps:
                for s, e in f.intervals():
                    if s < exp_base_b or e > exp_end_b:
                        return False, "consumer_concrete_tile_oob_slice", {}

    # Derive runtime-safe symbolic C++ expression for `tile_base_elems(tx, ty, tz)`
    c_elems = [c_tx_b // elem_b, c_ty_b // elem_b, c_tz_b // elem_b]
    lo_e = p_lo // elem_b
    shape_dims = [str(s) for s in buf.shape if isinstance(s, str) and s in dims and s in graph.dim_args]

    # Probe sensitivity of each axis stride and `raw_slice_bytes` to each symbolic dim in `buf.shape`
    pert_results: Dict[str, Tuple[Tuple[int, int, int], int]] = {}
    for dname in shape_dims:
        dval = int(dims[dname])
        if dval <= 1:
            continue
        d_pert = dict(dims)
        d_pert[dname] = dval + 1
        pb_p, err_p = _extract_aff_box(prod_km, prod_node, True, d_pert, grid_val)
        if pb_p is not None:
            pc_p, plo_p, phi_p = pb_p
            if all((v % elem_b) == 0 for v in pc_p):
                pert_results[dname] = ((pc_p[0] // elem_b, pc_p[1] // elem_b, pc_p[2] // elem_b), phi_p - plo_p)

    # Build symbolic C expression for each axis stride + runtime guards
    dim_guards: List[Tuple[str, str, int]] = []  # (dim_name, op: "<=" | "==", planned_val)
    axis_exprs: List[str] = []
    axis_vars = ("__tx", "__ty", "__tz")
    for ax_i in range(3):
        ce = c_elems[ax_i]
        if ce == 0:
            continue
        dep_dims = [dn for dn, (pc_e, _) in pert_results.items() if pc_e[ax_i] != ce]
        if not dep_dims:
            axis_exprs.append(f"((u64)({axis_vars[ax_i]}) * {ce}ULL)")
        elif len(dep_dims) == 1:
            dn = dep_dims[0]
            dv = int(dims[dn])
            pc_val = pert_results[dn][0][ax_i]
            if dv > 1 and (ce % dv) == 0 and pc_val == (ce // dv) * (dv + 1):
                k_fac = ce // dv
                if k_fac == 1:
                    axis_exprs.append(f"((u64)({axis_vars[ax_i]}) * (u64)({dn}))")
                else:
                    axis_exprs.append(f"((u64)({axis_vars[ax_i]}) * ({k_fac}ULL * (u64)({dn})))")
            else:
                axis_exprs.append(f"((u64)({axis_vars[ax_i]}) * {ce}ULL)")
                dim_guards.append((dn, "==", dv))
        else:
            axis_exprs.append(f"((u64)({axis_vars[ax_i]}) * {ce}ULL)")
            for dn in dep_dims:
                dim_guards.append((dn, "==", int(dims[dn])))

    # Guard any shape dimension that affects `raw_slice_bytes` (so runtime dim never exceeds SMEM slice!)
    for dn, (_, rsz_p) in pert_results.items():
        if rsz_p != raw_slice_bytes:
            if not any(g[0] == dn and g[1] == "==" for g in dim_guards):
                dim_guards.append((dn, "<=", int(dims[dn])))
    # Also guard dims with value == 1 in `shape_dims` conservatively (rare degenerate edge case)
    for dn in shape_dims:
        if int(dims[dn]) <= 1 and not any(g[0] == dn for g in dim_guards):
            dim_guards.append((dn, "<=", int(dims[dn])))

    if lo_e > 0:
        axis_exprs.append(f"{lo_e}ULL")
    base_c_expr = " + ".join(axis_exprs) if axis_exprs else "0ULL"
    if len(axis_exprs) > 1:
        base_c_expr = f"({base_c_expr})"

    # P1-12: Attempt compact 2D strided sub-tile packing (`[BM, BN]` -> `BM * BN * elem_bytes`)
    # so wide GEMM -> Epilogue / SwiGLU / Residual handoffs use 512 B instead of 240 KiB!
    if prod_param:
        from bean_mega_splitk import detect_compact_2d_smem_geometry
        c2d = detect_compact_2d_smem_geometry(
            prod_km, prod_node, prod_param, cons_entries, buffer_name,
            bmap, phys_buf_ids, dims, grid_val, p_coeffs, p_lo, raw_slice_bytes, shape_dims,
        )
        if c2d is not None:
            # In compact 2D mode, `slice_bytes` depends ONLY on tile `(BM, BN)`, NOT on matrix width `N`!
            # Drop any `<=` guard that was only caused by flat 1D `raw_slice_bytes` growing with `N`.
            c2d_guards: List[Tuple[str, str, int]] = [g for g in dim_guards if g[1] == "=="]
            for g in c2d["extra_dim_guards"]:
                if g not in c2d_guards:
                    c2d_guards.append(g)
            return True, "", {
                "packing_mode": "strided_2d",
                "slice_bytes": int(c2d["slice_bytes"]),
                "raw_slice_bytes": int(c2d["raw_slice_bytes"]),
                "tile_base_elems_expr": base_c_expr,
                "row_stride_c_expr": str(c2d["row_stride_c_expr"]),
                "packed_w_elems": int(c2d["packed_w_elems"]),
                "tile_rows": int(c2d["tile_rows"]),
                "tile_cols": int(c2d["tile_cols"]),
                "dim_guards": c2d_guards,
            }

    return True, "", {
        "packing_mode": "flat_1d",
        "slice_bytes": slice_bytes,
        "raw_slice_bytes": raw_slice_bytes,
        "tile_base_elems_expr": base_c_expr,
        "dim_guards": dim_guards,
    }


def _plan_tile_local_smem_handoff(
    graph: MegaGraph,
    dims: Dict[str, int],
    topo: Sequence[str],
    tile_modules: Dict[str, Any],
    tile_contracts: Dict[str, Dict[str, Any]],
    resolved_grids: Dict[str, Tuple[Any, Any, Any]],
    effective_edges: Sequence[MegaEdge],
    regions: Sequence[Dict[str, Any]],
    node_to_global_gid: Dict[str, int],
    envelope: Optional[Any],
    scheduling_mode: str,
    *,
    enable_tile_local_smem_handoff: bool = True,
) -> Dict[str, Any]:
    """Plan CTA-local SMEM slice handoff for all eligible `tile_local` edges (P1-9).

    Returns a dictionary containing:
      - `edge_plans`: edge_id -> plan dict (`smem_handoff`, `smem_slice_offset`, `smem_slice_bytes`, `fallback_reason`, ...)
      - `node_param_smem`: node_id -> {param_name -> handoff_info}
      - `max_tile_smem_bytes`: int
      - `total_smem_bytes`: int (128B aligned)
      - `smem_elided_buffers`: Tuple[str, ...]
      - `total_gmem_bytes_saved`: int
      - `runtime_dim_guards`: List[Tuple[str, str, int, str]]
    """
    bmap = graph.buffer_map()
    nmap = graph.node_map()
    phys_buf_ids: Dict[str, int] = {}
    for b in graph.buffers:
        pn = b.alias_of if b.alias_of is not None else b.name
        if pn not in phys_buf_ids:
            phys_buf_ids[pn] = len(phys_buf_ids)

    carried_bufs: Set[str] = set()
    for lp in graph.layer_loops:
        if lp.carried_in_buffer:
            carried_bufs.add(lp.carried_in_buffer)
        if lp.carried_out_buffer:
            carried_bufs.add(lp.carried_out_buffer)

    max_tile_smem = max((int(c["smem_bytes"]) for c in tile_contracts.values()), default=0)
    tile_smem_base = _align_up_int(max_tile_smem, 128)
    max_smem_limit = int(envelope.max_smem_bytes) if envelope is not None else 49152

    # Group tile_local edges by `(src_node, buffer, version)` so fan-outs share ONE slice
    tl_edges = [e for e in effective_edges if e.kind == "tile_local"]
    by_prod_bv: Dict[Tuple[str, str, int], List[MegaEdge]] = {}
    for e in tl_edges:
        by_prod_bv.setdefault((e.src_node, e.buffer, e.version), []).append(e)

    # Track per-fusion-group SMEM allocation cursor starting at `tile_smem_base`
    group_cursor: Dict[int, int] = {}
    edge_plans: Dict[str, Dict[str, Any]] = {}
    node_param_smem: Dict[str, Dict[str, Dict[str, Any]]] = {}
    runtime_dim_guards: List[Tuple[str, str, int, str]] = []
    smem_bv_set: Set[Tuple[str, int]] = set()

    for (src_nid, buf_name, ver), elist in by_prod_bv.items():
        gid = node_to_global_gid[src_nid]
        forced_smem = any(e.handoff_mode == "smem" for e in elist)
        forced_gmem = any(e.handoff_mode == "gmem" for e in elist)

        def _record_fallback(reason: str, extra: Optional[Dict[str, Any]] = None) -> None:
            if forced_smem:
                raise MegaIRValidationError(
                    f"Forced SMEM handoff (handoff_mode='smem') failed on buffer {buf_name!r} "
                    f"(edges {[e.edge_id for e in elist]}): {reason}"
                )
            for e in elist:
                rec = {
                    "edge_id": e.edge_id,
                    "src_node": e.src_node,
                    "dst_node": e.dst_node,
                    "buffer": buf_name,
                    "version": ver,
                    "fusion_group_id": gid,
                    "smem_handoff": False,
                    "smem_slice_offset": 0,
                    "smem_slice_bytes": 0,
                    "fallback_reason": reason,
                }
                if extra:
                    rec.update(extra)
                edge_plans[e.edge_id] = rec

        if not enable_tile_local_smem_handoff:
            _record_fallback("disabled_by_flag")
            continue
        if forced_gmem:
            _record_fallback("forced_gmem")
            continue
        if scheduling_mode == "fallback_multikernel":
            _record_fallback("fallback_multikernel_mode")
            continue

        buf = bmap[buf_name]
        if buf.kind != "scratch":
            _record_fallback(f"non_scratch_buffer_kind:{buf.kind}")
            continue
        if buf.is_layer_array or buf.is_param_table:
            _record_fallback("layer_array_or_param_table_buffer")
            continue
        if buf.name in carried_bufs:
            _record_fallback("loop_carried_buffer")
            continue

        # Ensure EVERY reader of `(buf_name, ver)` in the graph is a tile_local consumer in the SAME fusion group!
        tl_dsts = {e.dst_node for e in elist}
        external_reader = False
        for n in graph.nodes:
            reads_bv = any(b.buffer == buf_name and b.version == ver for b in n.input_bindings.values())
            if reads_bv and (n.node_id not in tl_dsts or node_to_global_gid.get(n.node_id, -1) != gid):
                external_reader = True
                break
        if not external_reader:
            for e_all in effective_edges:
                if e_all.src_node == src_nid and e_all.buffer == buf_name and e_all.version == ver:
                    if e_all.kind != "tile_local" or node_to_global_gid.get(e_all.dst_node, -1) != gid:
                        external_reader = True
                        break
        if external_reader:
            _record_fallback("external_or_cross_cta_consumer")
            continue

        prod_node = nmap[src_nid]
        _, prod_km = tile_modules[prod_node.op_name]
        prod_params = [
            pname for pname, bind in prod_node.output_bindings.items()
            if bind.buffer == buf_name and bind.version == ver
        ]
        if len(prod_params) != 1:
            _record_fallback("ambiguous_producer_output_binding")
            continue
        prod_param = prod_params[0]
        p_bind = prod_node.output_bindings[prod_param]
        if p_bind.is_atomic or (p_bind.byte_offset_expr not in ("", "0")):
            _record_fallback("atomic_or_nonzero_binding_offset")
            continue
        ok_pk, err_pk = _kir_param_smem_handoff_compatible(prod_km, prod_param)
        if not ok_pk:
            _record_fallback(f"producer_kir_{err_pk}")
            continue

        cons_entries: List[Tuple[MegaNode, Any, str]] = []
        cons_fail: Optional[str] = None
        for e in elist:
            c_node = nmap[e.dst_node]
            _, c_km = tile_modules[c_node.op_name]
            c_params = [
                pname for pname, bind in c_node.input_bindings.items()
                if bind.buffer == buf_name and bind.version == ver
            ]
            if not c_params:
                cons_fail = "missing_consumer_input_binding"
                break
            for cp in c_params:
                cb = c_node.input_bindings[cp]
                if cb.is_atomic or (cb.byte_offset_expr not in ("", "0")):
                    cons_fail = "consumer_atomic_or_nonzero_binding_offset"
                    break
                ok_ck, err_ck = _kir_param_smem_handoff_compatible(c_km, cp)
                if not ok_ck:
                    cons_fail = f"consumer_kir_{err_ck}"
                    break
                cons_entries.append((c_node, c_km, cp))
            if cons_fail:
                break
        if cons_fail:
            _record_fallback(cons_fail)
            continue

        # P1-12: Formal layout, contiguous-stride & exact dtype compatibility check
        from bean_mega_splitk import check_handoff_layout_dtype_compat
        ok_ld, err_ld = check_handoff_layout_dtype_compat(
            prod_node, prod_km, prod_param, cons_entries, buf, dims
        )
        if not ok_ld:
            _record_fallback(err_ld)
            continue

        g_expr = resolved_grids[src_nid]
        grid_val = (
            max(1, _eval_dim_val(g_expr[0], dims)),
            max(1, _eval_dim_val(g_expr[1], dims)),
            max(1, _eval_dim_val(g_expr[2], dims)),
        )
        ok_sl, err_sl, sl_info = _derive_smem_handoff_slice(
            graph, prod_node, prod_km, cons_entries, buf_name, bmap, phys_buf_ids, dims, grid_val,
            prod_param=prod_param,
        )
        if not ok_sl:
            _record_fallback(err_sl)
            continue

        slice_bytes = int(sl_info["slice_bytes"])
        cur_off = _align_up_int(group_cursor.get(gid, tile_smem_base), 16)
        needed_total = _align_up_int(cur_off + slice_bytes, 128)
        if needed_total > max_smem_limit:
            _record_fallback(
                "exceeds_max_smem_bytes",
                {
                    "slice_bytes": slice_bytes,
                    "available_smem_bytes": max(0, max_smem_limit - cur_off),
                    "max_smem_bytes": max_smem_limit,
                },
            )
            continue

        # ELIGIBLE & ALLOCATED! Commit disjoint SMEM slice `[cur_off, cur_off + slice_bytes)`
        group_cursor[gid] = cur_off + slice_bytes
        smem_bv_set.add((buf_name, ver))
        base_c_expr = str(sl_info["tile_base_elems_expr"])
        packing_mode = str(sl_info.get("packing_mode", "flat_1d"))
        handoff_rec: Dict[str, Any] = {
            "buffer": buf_name,
            "version": ver,
            "smem_slice_offset": cur_off,
            "smem_slice_bytes": slice_bytes,
            "tile_base_elems_expr": base_c_expr,
            "packing_mode": packing_mode,
            "fusion_group_id": gid,
        }
        if packing_mode == "strided_2d":
            handoff_rec["row_stride_c_expr"] = str(sl_info["row_stride_c_expr"])
            handoff_rec["packed_w_elems"] = int(sl_info["packed_w_elems"])
            handoff_rec["tile_rows"] = int(sl_info["tile_rows"])
            handoff_rec["tile_cols"] = int(sl_info["tile_cols"])
        node_param_smem.setdefault(src_nid, {})[prod_param] = dict(handoff_rec)
        for c_node, _c_km, cp in cons_entries:
            node_param_smem.setdefault(c_node.node_id, {})[cp] = dict(handoff_rec)
        for dn, op_cmp, pval in sl_info["dim_guards"]:
            runtime_dim_guards.append((dn, op_cmp, pval, buf_name))
        for e in elist:
            edge_plans[e.edge_id] = {
                "edge_id": e.edge_id,
                "src_node": e.src_node,
                "dst_node": e.dst_node,
                "buffer": buf_name,
                "version": ver,
                "fusion_group_id": gid,
                "smem_handoff": True,
                "packing_mode": packing_mode,
                "smem_slice_offset": cur_off,
                "smem_slice_bytes": slice_bytes,
                "tile_base_elems_expr": base_c_expr,
                "fallback_reason": "",
            }

    max_group_end = max(group_cursor.values(), default=tile_smem_base)
    total_smem = _align_up_int(max(tile_smem_base, max_group_end), 128)

    # Determine buffers completely elided from GMEM (ALL accesses in graph use SMEM handoff)
    elided_bufs: List[str] = []
    for b in graph.buffers:
        if b.kind != "scratch" or b.is_layer_array or b.is_param_table or b.name in carried_bufs:
            continue
        used_versions: Set[int] = set()
        for n in graph.nodes:
            for bind in list(n.input_bindings.values()) + list(n.output_bindings.values()):
                if bind.buffer == b.name:
                    used_versions.add(bind.version)
        if used_versions and all((b.name, v) in smem_bv_set for v in used_versions):
            elided_bufs.append(b.name)

    gmem_saved = sum(bmap[bn].num_bytes_concrete(dims) for bn in elided_bufs)
    return {
        "edge_plans": edge_plans,
        "node_param_smem": node_param_smem,
        "max_tile_smem_bytes": tile_smem_base,
        "total_smem_bytes": total_smem,
        "smem_elided_buffers": tuple(sorted(elided_bufs)),
        "total_gmem_bytes_saved": gmem_saved,
        "runtime_dim_guards": runtime_dim_guards,
    }


def _validate_parallel_entries_safety(
    graph: MegaGraph,
    pt: MegaParamTableLoop,
    tile_modules: Dict[str, Any],
) -> None:
    """Fail-closed validation of `MegaParamTableLoop(parallel_entries=True)` at BOTH IR & KIR level.

    Every output written by `pt.body_node_ids` MUST be either:
      (a) a per-entry `table_buffer` (guaranteed pairwise disjoint across `p_idx` by
          `bean_validate_param_table_device`), OR
      (b) a shared non-table buffer written EXCLUSIVELY via associative atomic updates
          (`BufferBinding.is_atomic == True` AND every KIR store to that parameter is an
          atomic `KStoreGmem(..., is_atomic=True)`, with zero non-atomic `KStoreGmem` or
          `KVecStorePack` stores).
    """
    from bean_kir import KIf, KLoop, KStoreGmem, KTileScan, KVecStorePack

    if not pt.parallel_entries:
        return
    if not pt.require_disjoint_entries:
        raise MegaIRValidationError(
            f"ParamTableLoop {pt.loop_id!r} with parallel_entries=True requires require_disjoint_entries=True"
        )
    if not pt.table_buffers:
        raise MegaIRValidationError(
            f"ParamTableLoop {pt.loop_id!r} with parallel_entries=True requires non-empty table_buffers"
        )
    bmap = graph.buffer_map()
    nmap = graph.node_map()
    table_set = set(pt.table_buffers)
    for tb in pt.table_buffers:
        if tb not in bmap or not bmap[tb].is_param_table:
            raise MegaIRValidationError(
                f"ParamTableLoop {pt.loop_id!r}: table buffer {tb!r} must have is_param_table=True"
            )

    def _has_non_atomic_store(stmts: Sequence[Any], param_name: str) -> bool:
        for st in stmts:
            if isinstance(st, KStoreGmem):
                if st.tensor == param_name and not bool(st.is_atomic):
                    return True
            elif isinstance(st, KVecStorePack):
                if st.tensor == param_name:
                    return True
            elif isinstance(st, KLoop):
                if _has_non_atomic_store(st.body, param_name):
                    return True
            elif isinstance(st, KIf):
                if _has_non_atomic_store(st.then_body, param_name) or _has_non_atomic_store(st.else_body, param_name):
                    return True
            elif isinstance(st, KTileScan):
                if _has_non_atomic_store(st.body_stmts, param_name) or _has_non_atomic_store(st.epilogue_stmts, param_name):
                    return True
        return False

    for nid in pt.body_node_ids:
        n = nmap[nid]
        _, km = tile_modules[n.op_name]
        for pname, bind in n.output_bindings.items():
            if bind.buffer in table_set:
                continue
            if not bind.is_atomic:
                raise MegaIRValidationError(
                    f"ParamTableLoop {pt.loop_id!r} with parallel_entries=True forbids non-atomic write "
                    f"to shared non-table buffer {bind.buffer!r} in node {nid!r} (param {pname!r})",
                    node_id=nid,
                )
            if _has_non_atomic_store(km.body, pname):
                raise MegaIRValidationError(
                    f"ParamTableLoop {pt.loop_id!r} with parallel_entries=True detected non-atomic KIR store "
                    f"to shared non-table buffer {bind.buffer!r} in node {nid!r} (param {pname!r})",
                    node_id=nid,
                )


def _compute_scheduler_static_smem_bytes(
    scheduling_mode: str,
    regions: Sequence[Dict[str, Any]],
    ordered_pt_loops: Sequence[MegaParamTableLoop],
) -> int:
    """Compute exact static `__shared__` bytes emitted by the chosen scheduler plus 128-byte alignment margin."""
    raw = 0
    if scheduling_mode in ("dynamic_ready", "work_steal"):
        # __smem_claimed_grp, __smem_claimed_tile, __smem_claimed_end (3 * 4B)
        raw += 12
        for reg in regions:
            groups = reg["groups"]
            g_preds = reg["g_preds"]
            G = len(groups)
            n_init = sum(1 for gi in range(G) if len(g_preds[gi]) == 0)
            pt_obj = reg.get("pt_loop_obj")
            if pt_obj is not None and pt_obj.parallel_entries:
                # __rg_init_indeg[G], __rg_init_ready[n_init], __rg_ntiles[G]
                raw += (2 * G + n_init) * 4
            else:
                # __rg_init_indeg[G], __rg_init_ready[n_init], __rg_gx/gy/gz/ntiles[G]
                raw += (5 * G + n_init) * 4
    if ordered_pt_loops:
        # __bean_pt_valid (4B)
        raw += 4
    if raw == 0:
        return 0
    return _align_up_int(raw, 128) + 128


def _emit_tile_call_args(
    node: MegaNode,
    km: Any,
    bmap: Dict[str, MegaBuffer],
    layer_var: Optional[str],
    tx_expr: str,
    ty_expr: str,
    tz_expr: str,
    smem_expr: str,
    *,
    smem_param_map: Optional[Dict[str, Dict[str, Any]]] = None,
    param_var: Optional[str] = None,
) -> str:
    """Format the exact C++ argument list to invoke `<op_name>_tile(...)` (or its SMEM-handoff variant)."""
    args: List[str] = []
    for p in km.params:
        if not p.shape:
            # Scalar parameter (including synthesized `__bean_smem_{base,stride,pw}_<P>` for SMEM handoff!)
            if smem_param_map and p.name.startswith("__bean_smem_base_"):
                orig_p = p.name[len("__bean_smem_base_") :]
                if orig_p in smem_param_map:
                    args.append(str(smem_param_map[orig_p]["tile_base_elems_expr"]))
                    continue
            if smem_param_map and p.name.startswith("__bean_smem_stride_"):
                orig_p = p.name[len("__bean_smem_stride_") :]
                if orig_p in smem_param_map:
                    args.append(str(smem_param_map[orig_p]["row_stride_c_expr"]))
                    continue
            if smem_param_map and p.name.startswith("__bean_smem_pw_"):
                orig_p = p.name[len("__bean_smem_pw_") :]
                if orig_p in smem_param_map:
                    args.append(f"{int(smem_param_map[orig_p]['packed_w_elems'])}ULL")
                    continue
            sv = node.scalar_bindings.get(p.name, 0)
            args.append(str(sv))
            continue
        bind = node.output_bindings.get(p.name) if (p.is_output or p.is_state) else node.input_bindings.get(p.name)
        if bind is None:
            bind = node.input_bindings.get(p.name) or node.output_bindings.get(p.name)
        if bind is None:
            raise MegaIRValidationError(f"Unbound parameter {p.name!r} on node {node.node_id!r}")
        buf = bmap[bind.buffer]
        if buf.dtype != p.dtype:
            raise MegaIRValidationError(
                f"Dtype mismatch on node {node.node_id!r} param {p.name!r}: "
                f"kernel parameter expects {p.dtype!r} ({_c_scalar_dtype(p.dtype)}*) "
                f"but bound MegaBuffer {buf.name!r} has dtype {buf.dtype!r} ({_c_scalar_dtype(buf.dtype)}*). "
                f"Propagate dtype_map consistently on node {node.node_id!r}."
            )
        ct = _c_scalar_dtype(p.dtype)
        qual = "" if (p.is_output or p.is_state) else "const "
        if smem_param_map and p.name in smem_param_map:
            s_off = int(smem_param_map[p.name]["smem_slice_offset"])
            ptr_expr = f"reinterpret_cast<{qual}{ct}*>({smem_expr} + {s_off})"
        elif buf.is_param_table and param_var is not None:
            ptr_expr = f"{buf.name}[{param_var}]"
        elif buf.is_layer_array and layer_var is not None:
            ptr_expr = f"{buf.name}[{layer_var}]"
        elif buf.alias_of is not None:
            ptr_expr = f"reinterpret_cast<{qual}{ct}*>(reinterpret_cast<{qual}unsigned char*>({buf.alias_of}) + {buf.alias_byte_offset})"
        else:
            ptr_expr = buf.name
        if bind.byte_offset_expr and bind.byte_offset_expr != "0":
            ptr_expr = f"reinterpret_cast<{qual}{ct}*>(reinterpret_cast<{qual}unsigned char*>({ptr_expr}) + ({bind.byte_offset_expr}))"
        args.append(ptr_expr)

    for d in km.dim_args:
        bound = node.dim_bindings.get(d, d)
        args.append(str(bound).replace("cdiv(", "bean_mega_cdiv("))

    args.extend([tx_expr, ty_expr, tz_expr, smem_expr])
    return ", ".join(args)


def emit_mega_cuda(
    graph: MegaGraph,
    dims: Dict[str, int],
    *,
    envelope: Optional[Any] = None,
    scheduling_mode: str = "static",
    num_ctas: int = 8,
    arch: str = "sm_86",
    enable_telemetry: bool = False,
    allow_fallback: bool = True,
    build_concrete_tables: Optional[bool] = None,
    max_concrete_deps: int = 50000,
    auto_demote_nonlocal_tile_local: bool = False,
    enable_tile_local_smem_handoff: bool = True,
    enforce_inplace_safety: bool = True,
    auto_expand_split_k: bool = True,
    claim_chunk_size: int = 0,
) -> MegaEmitResult:
    """Emit a complete persistent CUDA megakernel (`.cu`) with launcher & fallback."""
    if scheduling_mode not in ("static", "dynamic_ready", "work_steal", "fallback_multikernel"):
        raise ValueError(f"Unsupported scheduling_mode: {scheduling_mode!r}")
    if int(claim_chunk_size) < 0:
        raise ValueError(f"claim_chunk_size must be >= 0, got {claim_chunk_size}")

    split_k_expansions: Dict[str, Dict[str, Any]] = dict(graph.metadata.get("split_k_expansions", {}))
    if auto_expand_split_k:
        from bean_mega_splitk import expand_mega_split_k, graph_has_expandable_split_k
        if graph_has_expandable_split_k(graph):
            graph, sk_recs = expand_mega_split_k(graph, dims, return_records=True)
            for rec in sk_recs:
                split_k_expansions[rec.orig_node_id] = rec.to_dict()

    topo = graph.validate()
    bmap = graph.buffer_map()
    nmap = graph.node_map()
    loop_by_node, loop_order, ordered_loops = _validate_layer_loops_structure(graph, topo)
    pt_loop_by_node, pt_loop_order, ordered_pt_loops = _validate_param_table_loops_structure(
        graph, topo, loop_by_node
    )

    # Lower all unique ops under uniform MegaEnvelope
    tile_modules, tile_sources, tile_contracts, tile_kir_fps = _lower_unique_ops(
        graph, envelope, arch=arch
    )

    # Verify uniform block_threads across all composed tiles
    thread_counts = {int(c["block_threads"]) for c in tile_contracts.values()}
    if len(thread_counts) > 1:
        raise MegaIRValidationError(
            f"Tiles have mismatched block_threads {sorted(thread_counts)}; pass a uniform MegaEnvelope"
        )
    block_threads = next(iter(thread_counts)) if thread_counts else (envelope.block_threads if envelope else 128)
    max_tile_smem = max((int(c["smem_bytes"]) for c in tile_contracts.values()), default=0)
    # 128-byte align base tile SMEM allocation
    max_tile_smem_aligned = ((max_tile_smem + 127) // 128) * 128
    required_smem = max_tile_smem_aligned

    # Resolve exact logical grids (expanding `"auto"` from lowered `km.launch.grid_expr`
    # via simultaneous capture-free substitution!) and validate against required execution grids (P0-1)
    req_grids = _required_node_grid_exprs(graph, tile_modules)
    resolved_grids = _resolve_node_grid_exprs(graph, tile_modules)

    for nid in topo:
        if nid in pt_loop_by_node:
            pt_n = pt_loop_by_node[nid]
            ok_pt_g, pt_g_issues = check_param_table_grid_completeness(
                resolved_grids[nid], req_grids[nid], pt_n.length_dim_name, dims
            )
            if not ok_pt_g:
                raise MegaIRValidationError(
                    f"Heterogeneous param-table grid completeness violation on node {nid!r}: "
                    f"{'; '.join(pt_g_issues)} (configured={resolved_grids[nid]}, required={req_grids[nid]})"
                )
        else:
            res_g = tuple(max(1, _eval_dim_val(resolved_grids[nid][ax], dims)) for ax in range(3))
            req_g = tuple(max(1, _eval_dim_val(req_grids[nid][ax], dims)) for ax in range(3))
            if res_g != req_g:
                raise MegaIRValidationError(
                    f"Execution-grid completeness violation on node {nid!r}: "
                    f"configured grid_dims {resolved_grids[nid]} evaluates to {res_g}, "
                    f"but lowered kernel requires {req_grids[nid]} == {req_g} "
                    f"(use grid_dims=('auto','auto','auto') or match the exact lowered kernel domain)"
                )

    # P0-2: Validate concrete lengths_buffer capacity & parallel_entries safety for every MegaParamTableLoop
    for pt in ordered_pt_loops:
        np_val = _eval_dim_val(pt.num_params_dim, dims)
        lb_obj = bmap[pt.lengths_buffer]
        lb_cap = _eval_dim_val(lb_obj.shape[0], dims)
        if lb_cap < np_val:
            raise MegaIRValidationError(
                f"ParamTableLoop {pt.loop_id!r}: lengths_buffer {pt.lengths_buffer!r} capacity "
                f"{lb_cap} < num_params {np_val}"
            )
        if pt.parallel_entries:
            _validate_parallel_entries_safety(graph, pt, tile_modules)

    # Validate (or safely demote when requested) every tile_local edge using universal locality prover (P0-2)
    phys_buf_ids_pre: Dict[str, int] = {}
    for b in graph.buffers:
        pn = b.alias_of if b.alias_of is not None else b.name
        if pn not in phys_buf_ids_pre:
            phys_buf_ids_pre[pn] = len(phys_buf_ids_pre)

    effective_edges: List[MegaEdge] = []
    demoted_edges: List[str] = []
    demoted_fallback_records: Dict[str, Dict[str, Any]] = {}
    for e in graph.edges:
        if e.kind == "tile_local":
            gs_expr = resolved_grids[e.src_node]
            gd_expr = resolved_grids[e.dst_node]
            gs_val = tuple(max(1, _eval_dim_val(gs_expr[ax], dims)) for ax in range(3))
            gd_val = tuple(max(1, _eval_dim_val(gd_expr[ax], dims)) for ax in range(3))
            src_lp = loop_by_node.get(e.src_node)
            dst_lp = loop_by_node.get(e.dst_node)
            src_pt = pt_loop_by_node.get(e.src_node)
            dst_pt = pt_loop_by_node.get(e.dst_node)
            if src_lp != dst_lp or src_pt != dst_pt:
                if auto_demote_nonlocal_tile_local:
                    from dataclasses import replace as _dc_replace
                    effective_edges.append(_dc_replace(e, kind="tile_dep"))
                    demoted_edges.append(e.edge_id)
                    demoted_fallback_records[e.edge_id] = {
                        "edge_id": e.edge_id,
                        "src_node": e.src_node,
                        "dst_node": e.dst_node,
                        "buffer": e.buffer,
                        "version": e.version,
                        "smem_handoff": False,
                        "smem_slice_offset": 0,
                        "smem_slice_bytes": 0,
                        "demoted_to_tile_dep": True,
                        "fallback_reason": "cross_loop_boundary",
                    }
                    continue
                raise MegaIRValidationError(
                    f"tile_local edge {e.edge_id!r} crosses MegaLayerLoop boundary "
                    f"({e.src_node} vs {e.dst_node}); use tile_dep"
                )
            if gs_val != gd_val:
                if auto_demote_nonlocal_tile_local:
                    from dataclasses import replace as _dc_replace
                    effective_edges.append(_dc_replace(e, kind="tile_dep"))
                    demoted_edges.append(e.edge_id)
                    demoted_fallback_records[e.edge_id] = {
                        "edge_id": e.edge_id,
                        "src_node": e.src_node,
                        "dst_node": e.dst_node,
                        "buffer": e.buffer,
                        "version": e.version,
                        "smem_handoff": False,
                        "smem_slice_offset": 0,
                        "smem_slice_bytes": 0,
                        "demoted_to_tile_dep": True,
                        "fallback_reason": f"grid_mismatch:{gs_val}!={gd_val}",
                    }
                    continue
                raise MegaIRValidationError(
                    f"tile_local edge {e.edge_id!r} requires identical resolved grids: "
                    f"{e.src_node}={gs_expr} ({gs_val}) != {e.dst_node}={gd_expr} ({gd_val}) "
                    f"(use tile_dep for cross-grid dependencies)"
                )
            _, prod_km = tile_modules[nmap[e.src_node].op_name]
            _, cons_km = tile_modules[nmap[e.dst_node].op_name]
            loc_res = prove_tile_local_locality(
                prod_km, nmap[e.src_node],
                cons_km, nmap[e.dst_node],
                e.buffer, bmap, phys_buf_ids_pre, dims, gs_val,
            )
            if not loc_res.is_safe:
                if auto_demote_nonlocal_tile_local:
                    from dataclasses import replace as _dc_replace
                    effective_edges.append(_dc_replace(e, kind="tile_dep"))
                    demoted_edges.append(e.edge_id)
                    demoted_fallback_records[e.edge_id] = {
                        "edge_id": e.edge_id,
                        "src_node": e.src_node,
                        "dst_node": e.dst_node,
                        "buffer": e.buffer,
                        "version": e.version,
                        "smem_handoff": False,
                        "smem_slice_offset": 0,
                        "smem_slice_bytes": 0,
                        "demoted_to_tile_dep": True,
                        "fallback_reason": f"non_local_footprint:{loc_res.status}",
                    }
                    continue
                raise MegaIRValidationError(
                    f"tile_local edge {e.edge_id!r} ({e.src_node} -> {e.dst_node} on {e.buffer}) "
                    f"failed universal dependency locality proof ({loc_res.status}): "
                    f"{'; '.join(loc_res.reasons)} (use tile_dep or pass auto_demote_nonlocal_tile_local=True)"
                )
        effective_edges.append(e)

    # Partition graph into sequential execution regions & tile_local fusion groups (shared by P1-9, P1-10 & P2-12!)
    regions, node_to_global_gid = _partition_graph_regions(
        topo, loop_by_node, effective_edges, pt_loop_by_node=pt_loop_by_node
    )
    node_to_region_idx: Dict[str, int] = {}
    for reg in regions:
        for nid in reg["node_ids"]:
            node_to_region_idx[nid] = int(reg["region_idx"])

    # P1-9: Plan genuine CTA-local SMEM slice handoff for eligible tile_local edges
    handoff_info = _plan_tile_local_smem_handoff(
        graph,
        dims,
        topo,
        tile_modules,
        tile_contracts,
        resolved_grids,
        effective_edges,
        regions,
        node_to_global_gid,
        envelope,
        scheduling_mode,
        enable_tile_local_smem_handoff=enable_tile_local_smem_handoff,
    )
    tile_local_handoff_plan: Dict[str, Dict[str, Any]] = dict(handoff_info["edge_plans"])
    for de_id, drec in demoted_fallback_records.items():
        if de_id not in tile_local_handoff_plan:
            tile_local_handoff_plan[de_id] = drec
    node_param_smem: Dict[str, Dict[str, Dict[str, Any]]] = handoff_info["node_param_smem"]
    max_tile_smem_aligned = int(handoff_info["max_tile_smem_bytes"])
    required_smem = int(handoff_info["total_smem_bytes"])
    smem_elided_buffers: Tuple[str, ...] = handoff_info["smem_elided_buffers"]
    total_gmem_bytes_saved: int = int(handoff_info["total_gmem_bytes_saved"])
    smem_runtime_dim_guards: List[Tuple[str, str, int, str]] = handoff_info["runtime_dim_guards"]

    # Surgical Addition 3: Compute static scheduler SMEM & enforce total <= hw_max_smem_per_block_optin
    from bean_hw import gpu_info_for_arch
    scheduler_static_smem_bytes = _compute_scheduler_static_smem_bytes(
        scheduling_mode, regions, ordered_pt_loops
    )
    hw_info = gpu_info_for_arch(arch)
    hw_max_smem_optin = int(hw_info.max_smem_per_block_optin)
    if required_smem + scheduler_static_smem_bytes > hw_max_smem_optin:
        raise MegaIRValidationError(
            f"Total CTA SMEM {required_smem} B (dynamic) + {scheduler_static_smem_bytes} B (scheduler static) = "
            f"{required_smem + scheduler_static_smem_bytes} B exceeds hardware opt-in limit "
            f"{hw_max_smem_optin} B on {arch}"
        )

    # Surgical Addition 4: Resolve chunked tile claim size for dynamic_ready / work_steal
    if scheduling_mode in ("dynamic_ready", "work_steal"):
        if int(claim_chunk_size) > 0:
            eff_claim_chunk = int(claim_chunk_size)
        else:
            grp_tiles: List[int] = []
            for reg in regions:
                pt_r = reg.get("pt_loop_obj")
                pt_mult = max(1, _eval_dim_val(pt_r.num_params_dim, dims)) if (pt_r is not None and pt_r.parallel_entries) else 1
                for grp in reg["groups"]:
                    gh = resolved_grids[grp[0]]
                    try:
                        nt_g = (
                            max(1, _eval_dim_val(gh[0], dims))
                            * max(1, _eval_dim_val(gh[1], dims))
                            * max(1, _eval_dim_val(gh[2], dims))
                        ) * pt_mult
                    except Exception:
                        nt_g = 1
                    grp_tiles.append(nt_g)
            avg_tiles = (sum(grp_tiles) // max(1, len(grp_tiles))) if grp_tiles else 1
            eff_claim_chunk = min(8, max(1, avg_tiles // max(1, 2 * max(1, int(num_ctas)))))
    else:
        eff_claim_chunk = 1

    # Emit deduplicated SMEM-handoff device tile variants ONLY for nodes with active SMEM handoff!
    from bean_emit import emit_cuda_device_tile
    smem_handoff_tile_sources: Dict[str, str] = {}
    smem_variant_kms: Dict[str, Any] = {}
    smem_variant_modes: Dict[str, Tuple[Tuple[str, str], ...]] = {}
    node_smem_variant_name: Dict[str, str] = {}
    for nid in topo:
        pmap = node_param_smem.get(nid)
        if not pmap:
            continue
        n = nmap[nid]
        _, orig_km = tile_modules[n.op_name]
        sorted_ps = tuple(sorted(pmap.keys()))
        mode_sig = tuple((p, str(pmap[p].get("packing_mode", "flat_1d"))) for p in sorted_ps)
        var_base = f"{n.op_name}__smem_{'_'.join(sorted_ps)}"
        if var_base in smem_variant_modes and smem_variant_modes[var_base] != mode_sig:
            var_base = f"{var_base}__2d"
        node_smem_variant_name[nid] = var_base
        if var_base not in smem_handoff_tile_sources:
            km_smem = _rewrite_km_for_smem_handoff(
                orig_km, sorted_ps, smem_param_modes=dict(mode_sig)
            )
            var_cu, _var_ct = emit_cuda_device_tile(
                km_smem,
                var_base,
                inline_policy=n.inline_policy,
                emit_helpers=False,
                return_contract=True,
            )
            smem_handoff_tile_sources[var_base] = var_cu
            smem_variant_kms[var_base] = km_smem
            smem_variant_modes[var_base] = mode_sig

    # Always build compact O(|V|+|E|) symbolic stage/edge/counter/footprint tables (scales to Llama-3 8B!)
    (
        sym_stages,
        sym_edges,
        sym_counters,
        sym_footprints,
        sym_layer_spec,
        total_tasks_sym,
        est_cartesian_deps,
    ) = _build_symbolic_stage_tables(
        graph, dims, tile_modules, resolved_grids, effective_edges=effective_edges
    )

    # Annotate sym_edges with P1-9 SMEM handoff metadata
    for se in sym_edges:
        eid = str(se["edge_id"])
        hp = tile_local_handoff_plan.get(eid)
        if hp and hp.get("smem_handoff", False):
            se["smem_handoff"] = True
            se["smem_slice_offset"] = int(hp["smem_slice_offset"])
            se["smem_slice_bytes"] = int(hp["smem_slice_bytes"])
            se["smem_handoff_safe"] = True
            se["smem_fusion_group"] = int(hp["fusion_group_id"])
        else:
            se["smem_handoff"] = False
            se["smem_slice_offset"] = 0
            se["smem_slice_bytes"] = 0
            se["smem_handoff_safe"] = True
            se["smem_fusion_group"] = int(node_to_global_gid.get(str(se["prod_node_id"]), 0))

    sym_layer_loops: List[Dict[str, Any]] = []
    if sym_layer_spec is not None:
        if "loops" in sym_layer_spec:
            sym_layer_loops = list(sym_layer_spec["loops"])
        else:
            sym_layer_loops = [sym_layer_spec]

    # Reject unsafe intra-node non-atomic write overlap or out-of-bounds detected by KIR footprint analysis
    for st in sym_stages:
        if not st["intra_node_writes_disjoint"]:
            raise MegaIRValidationError(
                f"Unsafe memory footprint on node {st['node_id']!r} ({st['footprint_proof_status']}): "
                f"{'; '.join(st['intra_node_disjoint_issues'])}"
            )

    # P0-1: Enforce per-thread read/write ownership, ordering & intra/inter-warp safety on ALL in-place nodes!
    for nid in topo:
        n = nmap[nid]
        aliased_pairs: List[Tuple[str, str]] = []
        aliased_buf_names: Set[str] = set()
        for ip, ib in n.input_bindings.items():
            for op, ob in n.output_bindings.items():
                if _buffers_alias_in_memory(bmap[ib.buffer], bmap[ob.buffer], dims):
                    aliased_pairs.append((ip, op))
                    aliased_buf_names.add(ib.buffer)
        if not aliased_pairs:
            continue
        _, km_n = tile_modules[n.op_name]
        ge_n = resolved_grids[nid]
        gv_n = tuple(max(1, _eval_dim_val(ge_n[ax], dims)) for ax in range(3))
        tile_contained_all = True
        for bnm in sorted(aliased_buf_names):
            loc_res = prove_tile_local_locality(
                km_n, n, km_n, n, bnm, bmap, phys_buf_ids_pre, dims, gv_n
            )
            if not loc_res.is_safe:
                tile_contained_all = False
                break
        st_n = next((s for s in sym_stages if s["node_id"] == nid), None)
        intra_disj = bool(st_n["intra_node_writes_disjoint"]) if st_n is not None else True
        ip_res = analyze_inplace_kir_safety(
            km_n,
            aliased_pairs,
            tile_contained=tile_contained_all,
            grid_vals=gv_n,
            intra_node_writes_disjoint=intra_disj,
        )
        if enforce_inplace_safety and not ip_res["is_safe"]:
            raise MegaIRValidationError(
                f"Unsafe in-place mutation on node {nid!r} (pairs={aliased_pairs}): "
                f"{'; '.join(ip_res['reasons'])}"
            )

    # Materialize concrete Cartesian tables ONLY when explicitly requested or compact
    # (both edge Cartesian deps <= max_concrete_deps AND total_tasks <= 512 so large single-node
    # graphs like 4096x1024 GEMM with 32,768 tiles stay O(1)!)
    do_concrete = (
        bool(build_concrete_tables)
        if build_concrete_tables is not None
        else (est_cartesian_deps <= int(max_concrete_deps) and total_tasks_sym <= 512)
    )
    if do_concrete:
        tasks, deps, counters, accesses, layer_spec = _build_concrete_task_schedule(
            graph,
            dims,
            num_ctas=num_ctas,
            scheduling_mode=scheduling_mode,
            resolved_grid_exprs=resolved_grids,
            tile_modules=tile_modules,
            effective_edges=effective_edges,
        )
    else:
        tasks, deps, counters, accesses = [], [], [], []
        layer_spec = (
            {
                "num_layers": sym_layer_spec["num_layers"],
                "nodes_per_layer": len(sym_layer_spec["body_node_indices"]),
                "tasks_per_layer": sym_layer_spec["tasks_per_layer"],
                "uses_epoch_counters": True,
            }
            if sym_layer_spec is not None
            else None
        )

    # Determine unique counter IDs and per-node counter bindings (deriving wait multiplier from PRODUCER context!)
    num_counters = max(
        max((int(c["counter_id"]) + 1 for c in counters), default=1),
        max((int(c["counter_id"]) + 1 for c in sym_counters), default=1),
    )

    # Helper to format C++ grid expression for a node (device-side)
    def _c_grid_expr(v: Any) -> str:
        s = str(v).strip()
        return s.replace("cdiv(", "bean_mega_cdiv(")

    def _c_ntiles_expr(nid: str) -> str:
        g = resolved_grids[nid]
        return f"(({_c_grid_expr(g[0])}) * ({_c_grid_expr(g[1])}) * ({_c_grid_expr(g[2])}))"

    # Map node_id -> list of (counter_id, symbolic_exp_cnt_c_expr) to signal,
    # and node_id -> list of (counter_id, symbolic_exp_cnt_c_expr, producer_mult_c_expr) to wait on!
    # Also separate cross-region edges (needed for dynamic_ready/work_steal region boundaries).
    node_signal_cids: Dict[str, List[Tuple[int, str]]] = {}
    node_wait_cids: Dict[str, List[Tuple[int, str, str]]] = {}
    node_xregion_signal_cids: Dict[str, List[Tuple[int, str]]] = {}
    node_xregion_wait_cids: Dict[str, List[Tuple[int, str, str]]] = {}
    counter_prod_node: Dict[int, str] = {}
    pt_tot_counters: Dict[int, Tuple[MegaParamTableLoop, str]] = {}   # cid -> (src_pt_loop, src_nid)
    pt_cum_counters: Dict[int, Tuple[MegaParamTableLoop, str]] = {}   # cid -> (src_pt_loop, src_nid)
    edge_counter_id: Dict[Tuple[str, str, str, int], int] = {}
    cid_by_key: Dict[str, int] = {}
    for e in effective_edges:
        if e.kind == "tile_dep":
            key = f"{e.src_node}:{e.buffer}:{e.version}"
            if key not in cid_by_key:
                cid_by_key[key] = len(cid_by_key)
            cid = cid_by_key[key]
            edge_counter_id[(e.src_node, e.dst_node, e.buffer, e.version)] = cid
            counter_prod_node[cid] = e.src_node
            src_pt = pt_loop_by_node.get(e.src_node)
            dst_pt = pt_loop_by_node.get(e.dst_node)
            if src_pt is not None:
                if dst_pt is not None and src_pt.loop_id == dst_pt.loop_id and (not src_pt.parallel_entries):
                    pt_cum_counters[cid] = (src_pt, e.src_node)
                    exp_expr = f"__pt_cum_{cid}"
                else:
                    pt_tot_counters[cid] = (src_pt, e.src_node)
                    exp_expr = f"__pt_tot_{cid}"
                mult_expr = "1"
            else:
                exp_expr = _c_ntiles_expr(e.src_node)
                _w_kind, mult_expr = _edge_wait_context(e, loop_by_node, loop_order)
            if (cid, exp_expr) not in node_signal_cids.setdefault(e.src_node, []):
                node_signal_cids[e.src_node].append((cid, exp_expr))
            if (cid, exp_expr, mult_expr) not in node_wait_cids.setdefault(e.dst_node, []):
                node_wait_cids[e.dst_node].append((cid, exp_expr, mult_expr))
            if node_to_region_idx[e.src_node] != node_to_region_idx[e.dst_node]:
                if (cid, exp_expr) not in node_xregion_signal_cids.setdefault(e.src_node, []):
                    node_xregion_signal_cids[e.src_node].append((cid, exp_expr))
                if (cid, exp_expr, mult_expr) not in node_xregion_wait_cids.setdefault(e.dst_node, []):
                    node_xregion_wait_cids[e.dst_node].append((cid, exp_expr, mult_expr))

    # Layer-loop end barrier counter (symbolic tile count so one binary works for ANY runtime dims!)
    loop_barrier_cid: Dict[str, Tuple[int, str]] = {}
    for lp in ordered_loops:
        carried_buf = lp.carried_out_buffer or lp.carried_in_buffer
        key = f"__layer_end_{lp.loop_id}:{carried_buf or 'carry'}:0"
        if key not in cid_by_key:
            cid_by_key[key] = len(cid_by_key)
        ordered_body_lp = [nid for nid in topo if nid in set(lp.body_node_ids)]
        last_nid_lp = ordered_body_lp[-1]
        loop_barrier_cid[lp.loop_id] = (cid_by_key[key], _c_ntiles_expr(last_nid_lp))
        counter_prod_node[cid_by_key[key]] = last_nid_lp
    num_counters = max(num_counters, len(cid_by_key)) + 1

    # P1-10: Compute work-steal lane count & exact per-region workspace sizing
    ws_lanes = min(max(2, int(num_ctas)), 4 if graph.layer_loops else 8) if scheduling_mode == "work_steal" else 0
    total_global_groups = sum(len(r["groups"]) for r in regions)
    ready_queue_spec: Optional[Dict[str, Any]] = None
    if scheduling_mode in ("dynamic_ready", "work_steal"):
        rq_groups: List[Dict[str, Any]] = []
        for reg in regions:
            r_idx = int(reg["region_idx"])
            ggids = reg["global_group_ids"]
            for gi, grp in enumerate(reg["groups"]):
                g_glob = ggids[gi]
                preds_glob = [ggids[p] for p in reg["g_preds"][gi]]
                succs_glob = [ggids[s] for s in reg["g_succs"][gi]]
                rq_groups.append({
                    "group_id": g_glob,
                    "local_group_id": gi,
                    "region_idx": r_idx,
                    "node_ids": list(grp),
                    "init_in_degree": len(preds_glob),
                    "pred_groups": preds_glob,
                    "succ_groups": succs_glob,
                    "emitted_in_degree": len(preds_glob),
                    "emitted_succ_count": len(succs_glob),
                    "emitted_has_fence": True,
                    "emitted_unique_claim": True,
                })
        ready_queue_spec = {
            "queue_cap": max(1, total_global_groups),
            "num_groups": total_global_groups,
            "is_work_steal": (scheduling_mode == "work_steal"),
            "ws_lanes": ws_lanes,
            "claim_chunk_size": eff_claim_chunk,
            "has_distinct_work_steal_loop": (scheduling_mode == "work_steal"),
            "has_ready_queue_structure": True,
            "has_acquire_release_sync": True,
            "groups": rq_groups,
        }

    # Determine top-level ABI buffers (exclude aliased sub-buffers; caller passes their parent arena!)
    abi_buffers: List[MegaBuffer] = [b for b in graph.buffers if b.alias_of is None]
    abi_buf_names = tuple(b.name for b in abi_buffers)
    abi_dim_names = tuple(graph.dim_args)

    # P0-1: Buffers that participate in in-place read+write or scratch aliasing MUST NOT be qualified `__restrict__`
    aliased_abi_phys: Set[str] = set()
    for b in graph.buffers:
        if b.alias_of is not None:
            aliased_abi_phys.add(b.alias_of)
    for n in graph.nodes:
        in_ph = {bmap[ib.buffer].alias_of or ib.buffer for ib in n.input_bindings.values()}
        out_ph = {bmap[ob.buffer].alias_of or ob.buffer for ob in n.output_bindings.values()}
        aliased_abi_phys.update(in_ph & out_ph)

    def _buf_param_decl(b: MegaBuffer) -> str:
        ct = _c_scalar_dtype(b.dtype)
        is_ro = not b.is_writable
        restr = "" if b.name in aliased_abi_phys else " __restrict__"
        if b.is_layer_array or b.is_param_table:
            return f"const {ct}* const*{restr} {b.name}" if is_ro else f"{ct}* const*{restr} {b.name}"
        return f"const {ct}*{restr} {b.name}" if is_ro else f"{ct}*{restr} {b.name}"

    kernel_name = f"bean_mega_{graph.name}_kernel"
    launcher_name = f"bean_launch_mega_{graph.name}"

    # Build complete CUDA translation unit
    from bean_emit import cuda_device_helpers_header

    lines: List[str] = [
        f"// Auto-generated by Bean v0.4 Compositional Persistent Megakernel Emitter",
        f"// Graph: {graph.name} | Fingerprint: {graph.canonical_fingerprint()}",
        f"// Scheduling mode: {scheduling_mode} | Block threads: {block_threads} | SMEM: {required_smem} B",
        "#include <cuda_runtime.h>",
        "#include <stdint.h>",
        "",
        cuda_device_helpers_header(),
        "",
        "struct BeanMegaTelemetryRecord {",
        "  unsigned long long start_cycle;",
        "  unsigned long long end_cycle;",
        "  unsigned long long wait_cycles;",
        "  int task_id;",
        "  int node_idx;",
        "  int layer_idx;",
        "  int cta_id;",
        "};",
        "",
        "static inline int bean_mega_host_cdiv(int a, int b) {",
        "  return (a + b - 1) / (b > 0 ? b : 1);",
        "}",
        "__device__ __forceinline__ int bean_mega_cdiv(int a, int b) {",
        "  return (a + b - 1) / (b > 0 ? b : 1);",
        "}",
        "__device__ __forceinline__ unsigned int bean_mega_ld_acquire_u32(unsigned int* ptr) {",
        "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)",
        "  unsigned int __v = 0u;",
        "  asm volatile(\"ld.acquire.gpu.global.u32 %0, [%1];\" : \"=r\"(__v) : \"l\"(ptr) : \"memory\");",
        "  return __v;",
        "#else",
        "  unsigned int __v = atomicAdd(ptr, 0u);",
        "  __threadfence();",
        "  return __v;",
        "#endif",
        "}",
        "__device__ __forceinline__ void bean_mega_st_release_u32(unsigned int* ptr, unsigned int val) {",
        "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)",
        "  asm volatile(\"st.release.gpu.global.u32 [%0], %1;\" :: \"l\"(ptr), \"r\"(val) : \"memory\");",
        "#else",
        "  __threadfence();",
        "  atomicExch(ptr, val);",
        "#endif",
        "}",
        "__device__ __forceinline__ void bean_mega_signal_counter(unsigned int* counters, int cid) {",
        "  __syncthreads();",
        "  if (threadIdx.x == 0) {",
        "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)",
        "    asm volatile(\"red.release.gpu.global.add.u32 [%0], 1;\" :: \"l\"(&counters[cid]) : \"memory\");",
        "#else",
        "    __threadfence();",
        "    atomicAdd(&counters[cid], 1u);",
        "#endif",
        "  }",
        "  __syncthreads();",
        "}",
        "__device__ __forceinline__ unsigned long long bean_mega_wait_counter(",
        "    unsigned int* counters, int cid, unsigned int target) {",
        ("  unsigned long long w0 = clock64();" if enable_telemetry else "  unsigned long long w0 = 0ULL;"),
        "  if (threadIdx.x == 0) {",
        "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)",
        "    unsigned int __cur = 0u;",
        "    for (;;) {",
        "      asm volatile(\"ld.acquire.gpu.global.u32 %0, [%1];\" : \"=r\"(__cur) : \"l\"(&counters[cid]) : \"memory\");",
        "      if (__cur >= target) break;",
        "    }",
        "#else",
        "    while (atomicAdd(&counters[cid], 0u) < target) {}",
        "    __threadfence();",
        "#endif",
        "  }",
        "  __syncthreads();",
        ("  return clock64() - w0;" if enable_telemetry else "  return w0;"),
        "}",
    ]
    if scheduling_mode == "work_steal":
        lines.extend([
            "__device__ __forceinline__ int bean_mega_ws_pop_local(",
            "    unsigned int* deques, int didx, int lo, int len, int chunk, int& out_end) {",
            "  if (len <= 0) return -1;",
            "  unsigned int __old = bean_mega_ld_acquire_u32(&deques[didx]);",
            "  for (;;) {",
            "    unsigned int __h = __old & 0xFFFFu;",
            "    unsigned int __t = (__old >> 16) & 0xFFFFu;",
            "    int __rem = len - (int)(__h + __t);",
            "    if (__rem <= 0) return -1;",
            "    int __take = (__rem < chunk) ? __rem : chunk;",
            "    unsigned int __nv = ((__old & 0xFFFF0000u) | (__h + (unsigned int)__take));",
            "    unsigned int __prev = atomicCAS(&deques[didx], __old, __nv);",
            "    if (__prev == __old) {",
            "      int __s = lo + (int)__h;",
            "      out_end = __s + __take;",
            "      return __s;",
            "    }",
            "    __old = __prev;",
            "  }",
            "}",
            "__device__ __forceinline__ int bean_mega_ws_steal_victim(",
            "    unsigned int* deques, int vidx, int hi, int len, int chunk, int& out_end) {",
            "  if (len <= 0) return -1;",
            "  unsigned int __old = bean_mega_ld_acquire_u32(&deques[vidx]);",
            "  for (;;) {",
            "    unsigned int __h = __old & 0xFFFFu;",
            "    unsigned int __t = (__old >> 16) & 0xFFFFu;",
            "    int __rem = len - (int)(__h + __t);",
            "    if (__rem <= 0) return -1;",
            "    int __take = (__rem < chunk) ? __rem : chunk;",
            "    unsigned int __nv = (((__t + (unsigned int)__take) << 16) | __h);",
            "    unsigned int __prev = atomicCAS(&deques[vidx], __old, __nv);",
            "    if (__prev == __old) {",
            "      int __e = hi - (int)__t;",
            "      out_end = __e;",
            "      return __e - __take;",
            "    }",
            "    __old = __prev;",
            "  }",
            "}",
        ])
    lines.append("")

    # Emit each unique __device__ tile function ONCE (zero code duplication across layers!)
    for op_name in sorted(tile_sources.keys()):
        lines.append(f"// ---- Device tile: {op_name} (KIR fp: {tile_kir_fps[op_name]}) ----")
        lines.append(tile_sources[op_name])
        lines.append("")

    # Emit deduplicated SMEM-handoff tile variants (P1-9)
    for var_base in sorted(smem_handoff_tile_sources.keys()):
        lines.append(f"// ---- SMEM-handoff device tile variant: {var_base} ----")
        lines.append(smem_handoff_tile_sources[var_base])
        lines.append("")

    # Build common kernel parameter list
    k_params: List[str] = [_buf_param_decl(b) for b in abi_buffers]
    for d in abi_dim_names:
        k_params.append(f"int {d}")
    k_params.append("unsigned int* __restrict__ __mega_counters")
    k_params.append("unsigned int* __restrict__ __mega_work_cursors")
    k_params.append("BeanMegaTelemetryRecord* __restrict__ __mega_telemetry")
    k_params.append("int __mega_enable_telemetry")
    k_param_decl = ",\n    ".join(k_params)

    # Helper to emit a single node's tile invocation (either standard or P1-9 SMEM-handoff variant)
    def _emit_single_node_exec(
        nid: str,
        ind_n: str,
        layer_var: Optional[str],
        loop_obj: Optional[MegaLayerLoop],
        signal_map: Dict[str, List[Tuple[int, str]]],
        param_var: Optional[str] = None,
    ) -> None:
        n = nmap[nid]
        pmap = node_param_smem.get(nid)
        if pmap and nid in node_smem_variant_name:
            var_base = node_smem_variant_name[nid]
            km_use = smem_variant_kms[var_base]
            fn_to_call = f"{var_base}_tile"
            call_args = _emit_tile_call_args(
                n, km_use, bmap, layer_var, "__tx", "__ty", "__tz", "__bean_mega_smem",
                smem_param_map=pmap, param_var=param_var,
            )
        else:
            _, km_use = tile_modules[n.op_name]
            fn_to_call = f"{n.op_name}_tile"
            call_args = _emit_tile_call_args(
                n, km_use, bmap, layer_var, "__tx", "__ty", "__tz", "__bean_mega_smem",
                param_var=param_var,
            )
        n_idx = topo.index(nid)
        lines.append(f"{ind_n}{{")
        if enable_telemetry:
            lines.append(f"{ind_n}  unsigned long long __t0 = (__mega_enable_telemetry && threadIdx.x == 0) ? clock64() : 0ULL;")
        lines.append(f"{ind_n}  {fn_to_call}({call_args});")
        lines.append(f"{ind_n}  __syncthreads();")
        if enable_telemetry:
            l_expr = layer_var if layer_var is not None else "0"
            lines.append(f"{ind_n}  if (__mega_enable_telemetry && threadIdx.x == 0 && __mega_telemetry != nullptr) {{")
            lines.append(f"{ind_n}    unsigned long long __t1 = clock64();")
            lines.append(f"{ind_n}    unsigned int __rec_i = atomicAdd(&__mega_counters[{num_counters - 1}], 1u);")
            lines.append(f"{ind_n}    __mega_telemetry[__rec_i].start_cycle = __t0;")
            lines.append(f"{ind_n}    __mega_telemetry[__rec_i].end_cycle = __t1;")
            lines.append(f"{ind_n}    __mega_telemetry[__rec_i].wait_cycles = __wait_cyc;")
            lines.append(f"{ind_n}    __mega_telemetry[__rec_i].task_id = __tlin;")
            lines.append(f"{ind_n}    __mega_telemetry[__rec_i].node_idx = {n_idx};")
            lines.append(f"{ind_n}    __mega_telemetry[__rec_i].layer_idx = {l_expr};")
            lines.append(f"{ind_n}    __mega_telemetry[__rec_i].cta_id = (int)blockIdx.x;")
            lines.append(f"{ind_n}  }}")
        for cid, _ in signal_map.get(nid, []):
            lines.append(f"{ind_n}  bean_mega_signal_counter(__mega_counters, {cid});")
        if loop_obj is not None:
            ordered_body_chk = [x for x in topo if x in set(loop_obj.body_node_ids)]
            if nid == ordered_body_chk[-1]:
                l_cid, _ = loop_barrier_cid[loop_obj.loop_id]
                lines.append(f"{ind_n}  bean_mega_signal_counter(__mega_counters, {l_cid});")
        lines.append(f"{ind_n}}}")

    # Helper to emit a region block under `static`/`fallback_multikernel`, `dynamic_ready`, OR `work_steal`!
    def _emit_region_block(
        reg: Dict[str, Any],
        ind: str,
        layer_var: Optional[str],
        ws_base_expr: str,
        param_var: Optional[str] = None,
    ) -> None:
        groups: List[List[str]] = reg["groups"]
        g_preds: Dict[int, List[int]] = reg["g_preds"]
        g_succs: Dict[int, List[int]] = reg["g_succs"]
        loop_obj: Optional[MegaLayerLoop] = reg["loop_obj"]
        r_idx: int = int(reg["region_idx"])
        G = len(groups)

        if scheduling_mode in ("static", "fallback_multikernel"):
            for g_idx, grp in enumerate(groups):
                head_id = grp[0]
                g_head = resolved_grids[head_id]
                gx_c = _c_grid_expr(g_head[0])
                gy_c = _c_grid_expr(g_head[1])
                gz_c = _c_grid_expr(g_head[2])
                lines.append(f"{ind}{{ // Stage group {g_idx}: {' -> '.join(grp)}")
                lines.append(f"{ind}  const int __gx = {gx_c};")
                lines.append(f"{ind}  const int __gy = {gy_c};")
                lines.append(f"{ind}  const int __gz = {gz_c};")
                lines.append(f"{ind}  const int __ntiles = __gx * __gy * __gz;")
                waited: Set[Tuple[int, str, str]] = set()
                lines.append(f"{ind}  unsigned long long __wait_cyc = 0ULL;")
                for nid in grp:
                    for cid, exp_expr, prod_mult_expr in node_wait_cids.get(nid, []):
                        if (cid, exp_expr, prod_mult_expr) in waited:
                            continue
                        waited.add((cid, exp_expr, prod_mult_expr))
                        lines.append(
                            f"{ind}  __wait_cyc += bean_mega_wait_counter("
                            f"__mega_counters, {cid}, (unsigned int)({prod_mult_expr}) * (unsigned int)({exp_expr}));"
                        )
                lines.append(f"{ind}  for (int __tlin = (int)blockIdx.x; __tlin < __ntiles; __tlin += (int)gridDim.x) {{")
                lines.append(f"{ind}    const int __tx = __tlin % __gx;")
                lines.append(f"{ind}    const int __ty = (__tlin / __gx) % __gy;")
                lines.append(f"{ind}    const int __tz = __tlin / (__gx * __gy);")
                for nid in grp:
                    _emit_single_node_exec(nid, f"{ind}    ", layer_var, loop_obj, node_signal_cids, param_var=param_var)
                lines.append(f"{ind}  }}")
                lines.append(f"{ind}}}")
            return

        # P1-10: Unified DAG-wide ready queue (`dynamic_ready`) OR distinct per-CTA deque + steal (`work_steal`)!
        init_indegs = [len(g_preds[gi]) for gi in range(G)]
        init_ready = [gi for gi in range(G) if init_indegs[gi] == 0]
        if not init_ready:
            raise MegaIRValidationError(f"Region {r_idx} has no initially ready fusion group (cycle?)")

        gx_list = [_c_grid_expr(resolved_grids[grp[0]][0]) for grp in groups]
        gy_list = [_c_grid_expr(resolved_grids[grp[0]][1]) for grp in groups]
        gz_list = [_c_grid_expr(resolved_grids[grp[0]][2]) for grp in groups]
        nt_list = [f"(__rg_gx[{gi}] * __rg_gy[{gi}] * __rg_gz[{gi}])" for gi in range(G)]

        if scheduling_mode == "dynamic_ready":
            lines.append(f"{ind}{{ // P1-10 DAG-wide dynamic_ready queue (region={r_idx}, num_groups={G}, q_cap={G}, chunk={eff_claim_chunk})")
        else:
            lines.append(f"{ind}{{ // P1-10 Per-CTA work_steal scheduler (region={r_idx}, num_groups={G}, ws_lanes={ws_lanes}, chunk={eff_claim_chunk})")
        lines.append(f"{ind}  const int __rg_num_groups = {G};")
        lines.append(f"{ind}  const int __rg_q_cap = {G};")
        lines.append(f"{ind}  const int __rg_n_init = {len(init_ready)};")
        lines.append(f"{ind}  const int __claim_chunk = {eff_claim_chunk};")
        # P0-6: Store runtime-indexed group tables in __shared__ (0 B local stack / zero spill on CUDA 12.9+!)
        lines.append(f"{ind}  __shared__ int __rg_init_indeg[{G}];")
        lines.append(f"{ind}  __shared__ int __rg_init_ready[{len(init_ready)}];")
        lines.append(f"{ind}  __shared__ int __rg_gx[{G}];")
        lines.append(f"{ind}  __shared__ int __rg_gy[{G}];")
        lines.append(f"{ind}  __shared__ int __rg_gz[{G}];")
        lines.append(f"{ind}  __shared__ int __rg_ntiles[{G}];")
        lines.append(f"{ind}  if (threadIdx.x == 0) {{")
        for gi in range(G):
            lines.append(f"{ind}    __rg_init_indeg[{gi}] = {init_indegs[gi]};")
        for ir_i, ir_g in enumerate(init_ready):
            lines.append(f"{ind}    __rg_init_ready[{ir_i}] = {ir_g};")
        for gi in range(G):
            lines.append(f"{ind}    __rg_gx[{gi}] = {gx_list[gi]};")
            lines.append(f"{ind}    __rg_gy[{gi}] = {gy_list[gi]};")
            lines.append(f"{ind}    __rg_gz[{gi}] = {gz_list[gi]};")
            lines.append(f"{ind}    __rg_ntiles[{gi}] = __rg_gx[{gi}] * __rg_gy[{gi}] * __rg_gz[{gi}];")
        lines.append(f"{ind}  }}")
        lines.append(f"{ind}  __syncthreads();")

        # External cross-region waits (e.g. pre-loop -> loop, loop1 -> loop2, loop -> post-loop)
        lines.append(f"{ind}  unsigned long long __wait_cyc = 0ULL;")
        waited_xr: Set[Tuple[int, str, str]] = set()
        for grp in groups:
            for nid in grp:
                for cid, exp_expr, prod_mult_expr in node_xregion_wait_cids.get(nid, []):
                    if (cid, exp_expr, prod_mult_expr) in waited_xr:
                        continue
                    waited_xr.add((cid, exp_expr, prod_mult_expr))
                    lines.append(
                        f"{ind}  __wait_cyc += bean_mega_wait_counter("
                        f"__mega_counters, {cid}, (unsigned int)({prod_mult_expr}) * (unsigned int)({exp_expr}));"
                    )

        lines.append(f"{ind}  unsigned int* __rg_ws = __mega_work_cursors + ({ws_base_expr});")
        if scheduling_mode == "dynamic_ready":
            lines.append(f"{ind}  unsigned int* __bean_ready_q = __rg_ws + 0;")
            lines.append(f"{ind}  unsigned int* __bean_grp_cursor = __rg_ws + {G};")
            lines.append(f"{ind}  unsigned int* __bean_grp_done_tiles = __rg_ws + {2 * G};")
            lines.append(f"{ind}  unsigned int* __bean_grp_done_deps = __rg_ws + {3 * G};")
            lines.append(f"{ind}  unsigned int* __bean_q_tail = __rg_ws + {4 * G};")
            lines.append(f"{ind}  unsigned int* __bean_total_groups_done = __rg_ws + {4 * G + 1};")
            lines.append(f"{ind}  int __rr = (int)blockIdx.x;")
            lines.append(f"{ind}  for (;;) {{")
            lines.append(f"{ind}    if (threadIdx.x == 0) {{")
            lines.append(f"{ind}      int __cg = -1;")
            lines.append(f"{ind}      int __ct = -1;")
            lines.append(f"{ind}      int __ce = -1;")
            lines.append(f"{ind}      if (bean_mega_ld_acquire_u32(__bean_total_groups_done) >= (unsigned int)__rg_num_groups) {{")
            lines.append(f"{ind}        __cg = -2;")
            lines.append(f"{ind}      }} else {{")
            lines.append(f"{ind}        int __n_ready = __rg_n_init + (int)bean_mega_ld_acquire_u32(__bean_q_tail);")
            lines.append(f"{ind}        if (__n_ready > __rg_q_cap) __n_ready = __rg_q_cap;")
            lines.append(f"{ind}        for (int __probe = 0; __probe < __n_ready; ++__probe) {{")
            lines.append(f"{ind}          int __ridx = (__rr + __probe) % __n_ready;")
            lines.append(f"{ind}          int __g = -1;")
            lines.append(f"{ind}          if (__ridx < __rg_n_init) {{")
            lines.append(f"{ind}            __g = __rg_init_ready[__ridx];")
            lines.append(f"{ind}          }} else {{")
            lines.append(f"{ind}            unsigned int __pub = bean_mega_ld_acquire_u32(&__bean_ready_q[__ridx - __rg_n_init]);")
            lines.append(f"{ind}            if (__pub == 0u) continue;")
            lines.append(f"{ind}            __g = (int)(__pub - 1u);")
            lines.append(f"{ind}          }}")
            lines.append(f"{ind}          if (__g < 0 || __g >= __rg_num_groups) continue;")
            lines.append(f"{ind}          if (bean_mega_ld_acquire_u32(&__bean_grp_cursor[__g]) >= (unsigned int)__rg_ntiles[__g]) continue;")
            lines.append(f"{ind}          unsigned int __t = atomicAdd(&__bean_grp_cursor[__g], (unsigned int)__claim_chunk);")
            lines.append(f"{ind}          if ((int)__t < __rg_ntiles[__g]) {{")
            lines.append(f"{ind}            int __te = (int)__t + __claim_chunk;")
            lines.append(f"{ind}            if (__te > __rg_ntiles[__g]) __te = __rg_ntiles[__g];")
            lines.append(f"{ind}            __cg = __g;")
            lines.append(f"{ind}            __ct = (int)__t;")
            lines.append(f"{ind}            __ce = __te;")
            lines.append(f"{ind}            __rr = __ridx + 1;")
            lines.append(f"{ind}            break;")
            lines.append(f"{ind}          }}")
            lines.append(f"{ind}        }}")
            lines.append(f"{ind}      }}")
            lines.append(f"{ind}      __smem_claimed_grp = __cg;")
            lines.append(f"{ind}      __smem_claimed_tile = __ct;")
            lines.append(f"{ind}      __smem_claimed_end = __ce;")
            lines.append(f"{ind}    }}")
        else:
            # Distinct `work_steal`: per-CTA local deques (front pop) + victim stealing (back steal)!
            lines.append(f"{ind}  const int __ws_lanes = {ws_lanes};")
            lines.append(f"{ind}  const int __my_lane = (int)blockIdx.x % __ws_lanes;")
            lines.append(f"{ind}  int __ws_pref = __my_lane;")
            lines.append(f"{ind}  for (;;) {{")
            lines.append(f"{ind}    if (threadIdx.x == 0) {{")
            lines.append(f"{ind}      unsigned int* __bean_ws_deques = __rg_ws + 0;")
            lines.append(f"{ind}      unsigned int* __bean_ws_overflow_cursor = __rg_ws + {ws_lanes * G};")
            lines.append(f"{ind}      unsigned int* __bean_ws_ready_q = __rg_ws + {(ws_lanes + 1) * G};")
            lines.append(f"{ind}      unsigned int* __bean_ws_q_tail = __rg_ws + {(ws_lanes + 4) * G};")
            lines.append(f"{ind}      unsigned int* __bean_total_groups_done = __rg_ws + {(ws_lanes + 4) * G + 1};")
            lines.append(f"{ind}      int __cg = -1;")
            lines.append(f"{ind}      int __ct = -1;")
            lines.append(f"{ind}      int __ce = -1;")
            lines.append(f"{ind}      if (bean_mega_ld_acquire_u32(__bean_total_groups_done) >= (unsigned int)__rg_num_groups) {{")
            lines.append(f"{ind}        __cg = -2;")
            lines.append(f"{ind}      }} else {{")
            lines.append(f"{ind}        int __n_ready = __rg_n_init + (int)bean_mega_ld_acquire_u32(__bean_ws_q_tail);")
            lines.append(f"{ind}        if (__n_ready > __rg_q_cap) __n_ready = __rg_q_cap;")
            lines.append(f"{ind}        // Phase 1: Pop from OWN local deque first (maximizes L2 locality, avoids contention)")
            lines.append(f"{ind}        for (int __probe = 0; __probe < __n_ready && __cg < 0; ++__probe) {{")
            lines.append(f"{ind}          int __ridx = (__ws_pref + __probe) % __n_ready;")
            lines.append(f"{ind}          int __g = -1;")
            lines.append(f"{ind}          if (__ridx < __rg_n_init) {{")
            lines.append(f"{ind}            __g = __rg_init_ready[__ridx];")
            lines.append(f"{ind}          }} else {{")
            lines.append(f"{ind}            unsigned int __pub = bean_mega_ld_acquire_u32(&__bean_ws_ready_q[__ridx - __rg_n_init]);")
            lines.append(f"{ind}            if (__pub == 0u) continue;")
            lines.append(f"{ind}            __g = (int)(__pub - 1u);")
            lines.append(f"{ind}          }}")
            lines.append(f"{ind}          if (__g < 0 || __g >= __rg_num_groups) continue;")
            lines.append(f"{ind}          int __nt = __rg_ntiles[__g];")
            lines.append(f"{ind}          if (__nt > 65535 * __ws_lanes) {{")
            lines.append(f"{ind}            if (bean_mega_ld_acquire_u32(&__bean_ws_overflow_cursor[__g]) < (unsigned int)__nt) {{")
            lines.append(f"{ind}              unsigned int __t = atomicAdd(&__bean_ws_overflow_cursor[__g], (unsigned int)__claim_chunk);")
            lines.append(f"{ind}              if ((int)__t < __nt) {{ int __te = (int)__t + __claim_chunk; if (__te > __nt) __te = __nt; __cg = __g; __ct = (int)__t; __ce = __te; }}")
            lines.append(f"{ind}            }}")
            lines.append(f"{ind}          }} else {{")
            lines.append(f"{ind}            int __lo = (int)(((long long)__my_lane * (long long)__nt) / (long long)__ws_lanes);")
            lines.append(f"{ind}            int __hi = (int)(((long long)(__my_lane + 1) * (long long)__nt) / (long long)__ws_lanes);")
            lines.append(f"{ind}            int __te = 0;")
            lines.append(f"{ind}            int __t = bean_mega_ws_pop_local(__bean_ws_deques, __g * __ws_lanes + __my_lane, __lo, __hi - __lo, __claim_chunk, __te);")
            lines.append(f"{ind}            if (__t >= 0) {{ __cg = __g; __ct = __t; __ce = __te; }}")
            lines.append(f"{ind}          }}")
            lines.append(f"{ind}        }}")
            lines.append(f"{ind}        // Phase 2: Local deques empty -> steal from back of victim CTA deques")
            lines.append(f"{ind}        for (int __voff = 1; __voff < __ws_lanes && __cg < 0; ++__voff) {{")
            lines.append(f"{ind}          int __victim = (__my_lane + __voff) % __ws_lanes;")
            lines.append(f"{ind}          for (int __probe = 0; __probe < __n_ready && __cg < 0; ++__probe) {{")
            lines.append(f"{ind}            int __ridx = (__ws_pref + __probe) % __n_ready;")
            lines.append(f"{ind}            int __g = -1;")
            lines.append(f"{ind}            if (__ridx < __rg_n_init) {{")
            lines.append(f"{ind}              __g = __rg_init_ready[__ridx];")
            lines.append(f"{ind}            }} else {{")
            lines.append(f"{ind}              unsigned int __pub = bean_mega_ld_acquire_u32(&__bean_ws_ready_q[__ridx - __rg_n_init]);")
            lines.append(f"{ind}              if (__pub == 0u) continue;")
            lines.append(f"{ind}              __g = (int)(__pub - 1u);")
            lines.append(f"{ind}            }}")
            lines.append(f"{ind}            if (__g < 0 || __g >= __rg_num_groups) continue;")
            lines.append(f"{ind}            int __nt = __rg_ntiles[__g];")
            lines.append(f"{ind}            if (__nt <= 65535 * __ws_lanes) {{")
            lines.append(f"{ind}              int __vlo = (int)(((long long)__victim * (long long)__nt) / (long long)__ws_lanes);")
            lines.append(f"{ind}              int __vhi = (int)(((long long)(__victim + 1) * (long long)__nt) / (long long)__ws_lanes);")
            lines.append(f"{ind}              int __te = 0;")
            lines.append(f"{ind}              int __t = bean_mega_ws_steal_victim(__bean_ws_deques, __g * __ws_lanes + __victim, __vhi, __vhi - __vlo, __claim_chunk, __te);")
            lines.append(f"{ind}              if (__t >= 0) {{ __cg = __g; __ct = __t; __ce = __te; }}")
            lines.append(f"{ind}            }}")
            lines.append(f"{ind}          }}")
            lines.append(f"{ind}        }}")
            lines.append(f"{ind}      }}")
            lines.append(f"{ind}      __smem_claimed_grp = __cg;")
            lines.append(f"{ind}      __smem_claimed_tile = __ct;")
            lines.append(f"{ind}      __smem_claimed_end = __ce;")
            lines.append(f"{ind}    }}")

        # CTA-uniform broadcast + WAR barrier BEFORE branch/continue/break (zero synccheck/racecheck hazards!)
        lines.append(f"{ind}    __syncthreads();")
        lines.append(f"{ind}    int __claimed_grp = __smem_claimed_grp;")
        lines.append(f"{ind}    int __t_start = __smem_claimed_tile;")
        lines.append(f"{ind}    int __t_end = __smem_claimed_end;")
        lines.append(f"{ind}    __syncthreads();")
        lines.append(f"{ind}    if (__claimed_grp == -2) break;")
        lines.append(f"{ind}    if (__claimed_grp < 0 || __t_end <= __t_start) continue;")
        lines.append(f"{ind}    const int __gx = __rg_gx[__claimed_grp];")
        lines.append(f"{ind}    const int __gy = __rg_gy[__claimed_grp];")
        lines.append(f"{ind}    const int __gz = __rg_gz[__claimed_grp];")
        lines.append(f"{ind}    for (int __tlin = __t_start; __tlin < __t_end; ++__tlin) {{")
        lines.append(f"{ind}      const int __tx = __tlin % __gx;")
        lines.append(f"{ind}      const int __ty = (__tlin / __gx) % __gy;")
        lines.append(f"{ind}      const int __tz = __tlin / (__gx * __gy);")
        lines.append(f"{ind}      switch (__claimed_grp) {{")
        for g_idx, grp in enumerate(groups):
            lines.append(f"{ind}        case {g_idx}: {{ // Stage group {g_idx}: {' -> '.join(grp)}")
            for nid in grp:
                _emit_single_node_exec(nid, f"{ind}          ", layer_var, loop_obj, node_xregion_signal_cids, param_var=param_var)
            lines.append(f"{ind}          break;")
            lines.append(f"{ind}        }}")
        lines.append(f"{ind}        default: break;")
        lines.append(f"{ind}      }}")
        lines.append(f"{ind}    }}")
        lines.append(f"{ind}    __syncthreads();")
        lines.append(f"{ind}    if (threadIdx.x == 0 && __t_end > __t_start) {{")
        if scheduling_mode == "work_steal":
            lines.append(f"{ind}      unsigned int* __bean_ws_ready_q = __rg_ws + {(ws_lanes + 1) * G};")
            lines.append(f"{ind}      unsigned int* __bean_grp_done_tiles = __rg_ws + {(ws_lanes + 2) * G};")
            lines.append(f"{ind}      unsigned int* __bean_grp_done_deps = __rg_ws + {(ws_lanes + 3) * G};")
            lines.append(f"{ind}      unsigned int* __bean_ws_q_tail = __rg_ws + {(ws_lanes + 4) * G};")
            lines.append(f"{ind}      unsigned int* __bean_total_groups_done = __rg_ws + {(ws_lanes + 4) * G + 1};")
        lines.append(f"{ind}      const unsigned int __chunk_done = (unsigned int)(__t_end - __t_start);")
        lines.append(f"{ind}      __threadfence();")
        lines.append(f"{ind}      unsigned int __done_t = atomicAdd(&__bean_grp_done_tiles[__claimed_grp], __chunk_done) + __chunk_done;")
        lines.append(f"{ind}      if ((int)__done_t == __rg_ntiles[__claimed_grp]) {{")
        q_arr = "__bean_ready_q" if scheduling_mode == "dynamic_ready" else "__bean_ws_ready_q"
        q_tail = "__bean_q_tail" if scheduling_mode == "dynamic_ready" else "__bean_ws_q_tail"
        lines.append(f"{ind}        switch (__claimed_grp) {{")
        for g_idx in range(G):
            succs = g_succs[g_idx]
            if not succs:
                continue
            lines.append(f"{ind}          case {g_idx}: {{")
            for succ in succs:
                lines.append(f"{ind}            if (atomicAdd(&__bean_grp_done_deps[{succ}], 1u) + 1u == (unsigned int)__rg_init_indeg[{succ}]) {{")
                lines.append(f"{ind}              unsigned int __qslot = atomicAdd({q_tail}, 1u);")
                lines.append(f"{ind}              __threadfence();")
                lines.append(f"{ind}              bean_mega_st_release_u32(&{q_arr}[__qslot], (unsigned int)({succ} + 1));")
                lines.append(f"{ind}            }}")
            lines.append(f"{ind}            break;")
            lines.append(f"{ind}          }}")
        lines.append(f"{ind}          default: break;")
        lines.append(f"{ind}        }}")
        lines.append(f"{ind}        __threadfence();")
        lines.append(f"{ind}        atomicAdd(__bean_total_groups_done, 1u);")
        lines.append(f"{ind}      }}")
        lines.append(f"{ind}    }}")
        lines.append(f"{ind}    __syncthreads();")
        lines.append(f"{ind}  }}")
        lines.append(f"{ind}}}")

    # Surgical Addition 2: Emit parallel-entry MegaParamTableLoop region (ZERO per-p_idx barrier!)
    def _emit_parallel_entries_pt_region(
        reg: Dict[str, Any],
        pt: MegaParamTableLoop,
        ind: str,
        ws_base_expr: str,
    ) -> None:
        groups: List[List[str]] = reg["groups"]
        g_preds: Dict[int, List[int]] = reg["g_preds"]
        g_succs: Dict[int, List[int]] = reg["g_succs"]
        r_idx: int = int(reg["region_idx"])
        G = len(groups)
        np_expr = str(pt.num_params_dim)
        pv = pt.param_var
        len_d = pt.length_dim_name
        null_checks_pv = " || ".join(f"{tb}[{pv}] == nullptr" for tb in pt.table_buffers)

        if scheduling_mode in ("static", "fallback_multikernel"):
            lines.append(f"{ind}// Parallel-entry param-table loop `{pt.loop_id}` (0..{np_expr}) — ALL (p_idx, tile) concurrent across all SMs!")
            for g_idx, grp in enumerate(groups):
                head_id = grp[0]
                g_head = resolved_grids[head_id]
                gx_c = _c_grid_expr(g_head[0])
                gy_c = _c_grid_expr(g_head[1])
                gz_c = _c_grid_expr(g_head[2])
                lines.append(f"{ind}{{ // Parallel-entry stage group {g_idx}: {' -> '.join(grp)}")
                lines.append(f"{ind}  unsigned long long __wait_cyc = 0ULL;")
                waited: Set[Tuple[int, str, str]] = set()
                for nid in grp:
                    for cid, exp_expr, prod_mult_expr in node_wait_cids.get(nid, []):
                        if (cid, exp_expr, prod_mult_expr) in waited:
                            continue
                        waited.add((cid, exp_expr, prod_mult_expr))
                        lines.append(
                            f"{ind}  __wait_cyc += bean_mega_wait_counter("
                            f"__mega_counters, {cid}, (unsigned int)({prod_mult_expr}) * (unsigned int)({exp_expr}));"
                        )
                lines.append(f"{ind}  unsigned long long __pe_base = 0ULL;")
                lines.append(f"{ind}  for (int {pv} = 0; {pv} < {np_expr}; ++{pv}) {{")
                lines.append(f"{ind}    const int {len_d} = {pt.lengths_buffer}[{pv}];")
                lines.append(f"{ind}    if ({len_d} <= 0) continue;")
                if null_checks_pv:
                    lines.append(f"{ind}    if ({null_checks_pv}) continue;")
                lines.append(f"{ind}    {{ // Stage group {g_idx}: {' -> '.join(grp)}")
                lines.append(f"{ind}      const int __gx = {gx_c};")
                lines.append(f"{ind}      const int __gy = {gy_c};")
                lines.append(f"{ind}      const int __gz = {gz_c};")
                lines.append(f"{ind}      const int __ntiles = __gx * __gy * __gz;")
                lines.append(f"{ind}      const unsigned long long __pe_rem = __pe_base % (unsigned long long)gridDim.x;")
                lines.append(f"{ind}      const int __pe_first = (int)(((unsigned long long)blockIdx.x + (unsigned long long)gridDim.x - __pe_rem) % (unsigned long long)gridDim.x);")
                lines.append(f"{ind}      for (int __tlin = __pe_first; __tlin < __ntiles; __tlin += (int)gridDim.x) {{")
                lines.append(f"{ind}        const int __tx = __tlin % __gx;")
                lines.append(f"{ind}        const int __ty = (__tlin / __gx) % __gy;")
                lines.append(f"{ind}        const int __tz = __tlin / (__gx * __gy);")
                for nid in grp:
                    _emit_single_node_exec(nid, f"{ind}        ", None, None, node_signal_cids, param_var=pv)
                lines.append(f"{ind}      }}")
                lines.append(f"{ind}      __pe_base += (unsigned long long)__ntiles;")
                lines.append(f"{ind}    }}")
                lines.append(f"{ind}  }}")
                lines.append(f"{ind}}}")
            return

        # Parallel-entry dynamic_ready / work_steal: ONE region across ALL entries (ZERO per-p_idx barrier!)
        init_indegs = [len(g_preds[gi]) for gi in range(G)]
        init_ready = [gi for gi in range(G) if init_indegs[gi] == 0]
        if not init_ready:
            raise MegaIRValidationError(f"Parallel-entry region {r_idx} has no initially ready fusion group (cycle?)")

        gx_list = [_c_grid_expr(resolved_grids[grp[0]][0]) for grp in groups]
        gy_list = [_c_grid_expr(resolved_grids[grp[0]][1]) for grp in groups]
        gz_list = [_c_grid_expr(resolved_grids[grp[0]][2]) for grp in groups]

        if scheduling_mode == "dynamic_ready":
            lines.append(f"{ind}{{ // P1-10 Parallel-entry dynamic_ready param-table loop `{pt.loop_id}` (region={r_idx}, num_groups={G}, q_cap={G}, chunk={eff_claim_chunk})")
        else:
            lines.append(f"{ind}{{ // P1-10 Parallel-entry work_steal param-table loop `{pt.loop_id}` (region={r_idx}, num_groups={G}, ws_lanes={ws_lanes}, chunk={eff_claim_chunk})")
        lines.append(f"{ind}  const int __rg_num_groups = {G};")
        lines.append(f"{ind}  const int __rg_q_cap = {G};")
        lines.append(f"{ind}  const int __rg_n_init = {len(init_ready)};")
        lines.append(f"{ind}  const int __claim_chunk = {eff_claim_chunk};")
        lines.append(f"{ind}  __shared__ int __rg_init_indeg[{G}];")
        lines.append(f"{ind}  __shared__ int __rg_init_ready[{len(init_ready)}];")
        lines.append(f"{ind}  __shared__ int __rg_ntiles[{G}];")
        lines.append(f"{ind}  if (threadIdx.x == 0) {{")
        for gi in range(G):
            lines.append(f"{ind}    __rg_init_indeg[{gi}] = {init_indegs[gi]};")
            lines.append(f"{ind}    __rg_ntiles[{gi}] = 0;")
        for ir_i, ir_g in enumerate(init_ready):
            lines.append(f"{ind}    __rg_init_ready[{ir_i}] = {ir_g};")
        lines.append(f"{ind}    for (int {pv} = 0; {pv} < {np_expr}; ++{pv}) {{")
        lines.append(f"{ind}      const int {len_d} = {pt.lengths_buffer}[{pv}];")
        lines.append(f"{ind}      if ({len_d} <= 0) continue;")
        if null_checks_pv:
            lines.append(f"{ind}      if ({null_checks_pv}) continue;")
        for gi in range(G):
            lines.append(f"{ind}      __rg_ntiles[{gi}] += ({gx_list[gi]}) * ({gy_list[gi]}) * ({gz_list[gi]});")
        lines.append(f"{ind}    }}")
        lines.append(f"{ind}  }}")
        lines.append(f"{ind}  __syncthreads();")

        # External cross-region waits ONCE before persistent worker loop
        lines.append(f"{ind}  unsigned long long __wait_cyc = 0ULL;")
        waited_xr: Set[Tuple[int, str, str]] = set()
        for grp in groups:
            for nid in grp:
                for cid, exp_expr, prod_mult_expr in node_xregion_wait_cids.get(nid, []):
                    if (cid, exp_expr, prod_mult_expr) in waited_xr:
                        continue
                    waited_xr.add((cid, exp_expr, prod_mult_expr))
                    lines.append(
                        f"{ind}  __wait_cyc += bean_mega_wait_counter("
                        f"__mega_counters, {cid}, (unsigned int)({prod_mult_expr}) * (unsigned int)({exp_expr}));"
                    )

        lines.append(f"{ind}  unsigned int* __rg_ws = __mega_work_cursors + ({ws_base_expr});")
        for gi in range(G):
            lines.append(f"{ind}  int __pe_cur_p_{gi} = 0;")
            lines.append(f"{ind}  int __pe_cur_base_{gi} = 0;")
        if scheduling_mode == "dynamic_ready":
            lines.append(f"{ind}  unsigned int* __bean_ready_q = __rg_ws + 0;")
            lines.append(f"{ind}  unsigned int* __bean_grp_cursor = __rg_ws + {G};")
            lines.append(f"{ind}  unsigned int* __bean_grp_done_tiles = __rg_ws + {2 * G};")
            lines.append(f"{ind}  unsigned int* __bean_grp_done_deps = __rg_ws + {3 * G};")
            lines.append(f"{ind}  unsigned int* __bean_q_tail = __rg_ws + {4 * G};")
            lines.append(f"{ind}  unsigned int* __bean_total_groups_done = __rg_ws + {4 * G + 1};")
            lines.append(f"{ind}  if (threadIdx.x == 0 && blockIdx.x == 0) {{")
            lines.append(f"{ind}    for (int __gi_e = 0; __gi_e < __rg_num_groups; ++__gi_e) {{")
            lines.append(f"{ind}      if (__rg_ntiles[__gi_e] == 0) atomicAdd(__bean_total_groups_done, 1u);")
            lines.append(f"{ind}    }}")
            lines.append(f"{ind}  }}")
            lines.append(f"{ind}  int __rr = (int)blockIdx.x;")
            lines.append(f"{ind}  for (;;) {{")
            lines.append(f"{ind}    if (threadIdx.x == 0) {{")
            lines.append(f"{ind}      int __cg = -1;")
            lines.append(f"{ind}      int __ct = -1;")
            lines.append(f"{ind}      int __ce = -1;")
            lines.append(f"{ind}      if (bean_mega_ld_acquire_u32(__bean_total_groups_done) >= (unsigned int)__rg_num_groups) {{")
            lines.append(f"{ind}        __cg = -2;")
            lines.append(f"{ind}      }} else {{")
            lines.append(f"{ind}        int __n_ready = __rg_n_init + (int)bean_mega_ld_acquire_u32(__bean_q_tail);")
            lines.append(f"{ind}        if (__n_ready > __rg_q_cap) __n_ready = __rg_q_cap;")
            lines.append(f"{ind}        for (int __probe = 0; __probe < __n_ready; ++__probe) {{")
            lines.append(f"{ind}          int __ridx = (__rr + __probe) % __n_ready;")
            lines.append(f"{ind}          int __g = -1;")
            lines.append(f"{ind}          if (__ridx < __rg_n_init) {{")
            lines.append(f"{ind}            __g = __rg_init_ready[__ridx];")
            lines.append(f"{ind}          }} else {{")
            lines.append(f"{ind}            unsigned int __pub = bean_mega_ld_acquire_u32(&__bean_ready_q[__ridx - __rg_n_init]);")
            lines.append(f"{ind}            if (__pub == 0u) continue;")
            lines.append(f"{ind}            __g = (int)(__pub - 1u);")
            lines.append(f"{ind}          }}")
            lines.append(f"{ind}          if (__g < 0 || __g >= __rg_num_groups) continue;")
            lines.append(f"{ind}          if (bean_mega_ld_acquire_u32(&__bean_grp_cursor[__g]) >= (unsigned int)__rg_ntiles[__g]) continue;")
            lines.append(f"{ind}          unsigned int __t = atomicAdd(&__bean_grp_cursor[__g], (unsigned int)__claim_chunk);")
            lines.append(f"{ind}          if ((int)__t < __rg_ntiles[__g]) {{")
            lines.append(f"{ind}            int __te = (int)__t + __claim_chunk;")
            lines.append(f"{ind}            if (__te > __rg_ntiles[__g]) __te = __rg_ntiles[__g];")
            lines.append(f"{ind}            __cg = __g;")
            lines.append(f"{ind}            __ct = (int)__t;")
            lines.append(f"{ind}            __ce = __te;")
            lines.append(f"{ind}            __rr = __ridx + 1;")
            lines.append(f"{ind}            break;")
            lines.append(f"{ind}          }}")
            lines.append(f"{ind}        }}")
            lines.append(f"{ind}      }}")
            lines.append(f"{ind}      __smem_claimed_grp = __cg;")
            lines.append(f"{ind}      __smem_claimed_tile = __ct;")
            lines.append(f"{ind}      __smem_claimed_end = __ce;")
            lines.append(f"{ind}    }}")
        else:
            lines.append(f"{ind}  const int __ws_lanes = {ws_lanes};")
            lines.append(f"{ind}  const int __my_lane = (int)blockIdx.x % __ws_lanes;")
            lines.append(f"{ind}  unsigned int* __bean_ws_deques = __rg_ws + 0;")
            lines.append(f"{ind}  unsigned int* __bean_ws_overflow_cursor = __rg_ws + {ws_lanes * G};")
            lines.append(f"{ind}  unsigned int* __bean_ws_ready_q = __rg_ws + {(ws_lanes + 1) * G};")
            lines.append(f"{ind}  unsigned int* __bean_grp_done_tiles = __rg_ws + {(ws_lanes + 2) * G};")
            lines.append(f"{ind}  unsigned int* __bean_grp_done_deps = __rg_ws + {(ws_lanes + 3) * G};")
            lines.append(f"{ind}  unsigned int* __bean_ws_q_tail = __rg_ws + {(ws_lanes + 4) * G};")
            lines.append(f"{ind}  unsigned int* __bean_total_groups_done = __rg_ws + {(ws_lanes + 4) * G + 1};")
            lines.append(f"{ind}  if (threadIdx.x == 0 && blockIdx.x == 0) {{")
            lines.append(f"{ind}    for (int __gi_e = 0; __gi_e < __rg_num_groups; ++__gi_e) {{")
            lines.append(f"{ind}      if (__rg_ntiles[__gi_e] == 0) atomicAdd(__bean_total_groups_done, 1u);")
            lines.append(f"{ind}    }}")
            lines.append(f"{ind}  }}")
            lines.append(f"{ind}  int __ws_pref = __my_lane;")
            lines.append(f"{ind}  for (;;) {{")
            lines.append(f"{ind}    if (threadIdx.x == 0) {{")
            lines.append(f"{ind}      int __cg = -1;")
            lines.append(f"{ind}      int __ct = -1;")
            lines.append(f"{ind}      int __ce = -1;")
            lines.append(f"{ind}      if (bean_mega_ld_acquire_u32(__bean_total_groups_done) >= (unsigned int)__rg_num_groups) {{")
            lines.append(f"{ind}        __cg = -2;")
            lines.append(f"{ind}      }} else {{")
            lines.append(f"{ind}        int __n_ready = __rg_n_init + (int)bean_mega_ld_acquire_u32(__bean_ws_q_tail);")
            lines.append(f"{ind}        if (__n_ready > __rg_q_cap) __n_ready = __rg_q_cap;")
            lines.append(f"{ind}        for (int __probe = 0; __probe < __n_ready && __cg < 0; ++__probe) {{")
            lines.append(f"{ind}          int __ridx = (__ws_pref + __probe) % __n_ready;")
            lines.append(f"{ind}          int __g = -1;")
            lines.append(f"{ind}          if (__ridx < __rg_n_init) {{")
            lines.append(f"{ind}            __g = __rg_init_ready[__ridx];")
            lines.append(f"{ind}          }} else {{")
            lines.append(f"{ind}            unsigned int __pub = bean_mega_ld_acquire_u32(&__bean_ws_ready_q[__ridx - __rg_n_init]);")
            lines.append(f"{ind}            if (__pub == 0u) continue;")
            lines.append(f"{ind}            __g = (int)(__pub - 1u);")
            lines.append(f"{ind}          }}")
            lines.append(f"{ind}          if (__g < 0 || __g >= __rg_num_groups) continue;")
            lines.append(f"{ind}          int __nt = __rg_ntiles[__g];")
            lines.append(f"{ind}          if (__nt > 65535 * __ws_lanes) {{")
            lines.append(f"{ind}            if (bean_mega_ld_acquire_u32(&__bean_ws_overflow_cursor[__g]) < (unsigned int)__nt) {{")
            lines.append(f"{ind}              unsigned int __t = atomicAdd(&__bean_ws_overflow_cursor[__g], (unsigned int)__claim_chunk);")
            lines.append(f"{ind}              if ((int)__t < __nt) {{ int __te = (int)__t + __claim_chunk; if (__te > __nt) __te = __nt; __cg = __g; __ct = (int)__t; __ce = __te; }}")
            lines.append(f"{ind}            }}")
            lines.append(f"{ind}          }} else {{")
            lines.append(f"{ind}            int __lo = (int)(((long long)__my_lane * (long long)__nt) / (long long)__ws_lanes);")
            lines.append(f"{ind}            int __hi = (int)(((long long)(__my_lane + 1) * (long long)__nt) / (long long)__ws_lanes);")
            lines.append(f"{ind}            int __te = 0;")
            lines.append(f"{ind}            int __t = bean_mega_ws_pop_local(__bean_ws_deques, __g * __ws_lanes + __my_lane, __lo, __hi - __lo, __claim_chunk, __te);")
            lines.append(f"{ind}            if (__t >= 0) {{ __cg = __g; __ct = __t; __ce = __te; }}")
            lines.append(f"{ind}          }}")
            lines.append(f"{ind}        }}")
            lines.append(f"{ind}        for (int __voff = 1; __voff < __ws_lanes && __cg < 0; ++__voff) {{")
            lines.append(f"{ind}          int __victim = (__my_lane + __voff) % __ws_lanes;")
            lines.append(f"{ind}          for (int __probe = 0; __probe < __n_ready && __cg < 0; ++__probe) {{")
            lines.append(f"{ind}            int __ridx = (__ws_pref + __probe) % __n_ready;")
            lines.append(f"{ind}            int __g = -1;")
            lines.append(f"{ind}            if (__ridx < __rg_n_init) {{")
            lines.append(f"{ind}              __g = __rg_init_ready[__ridx];")
            lines.append(f"{ind}            }} else {{")
            lines.append(f"{ind}              unsigned int __pub = bean_mega_ld_acquire_u32(&__bean_ws_ready_q[__ridx - __rg_n_init]);")
            lines.append(f"{ind}              if (__pub == 0u) continue;")
            lines.append(f"{ind}              __g = (int)(__pub - 1u);")
            lines.append(f"{ind}            }}")
            lines.append(f"{ind}            if (__g < 0 || __g >= __rg_num_groups) continue;")
            lines.append(f"{ind}            int __nt = __rg_ntiles[__g];")
            lines.append(f"{ind}            if (__nt <= 65535 * __ws_lanes) {{")
            lines.append(f"{ind}              int __vlo = (int)(((long long)__victim * (long long)__nt) / (long long)__ws_lanes);")
            lines.append(f"{ind}              int __vhi = (int)(((long long)(__victim + 1) * (long long)__nt) / (long long)__ws_lanes);")
            lines.append(f"{ind}              int __te = 0;")
            lines.append(f"{ind}              int __t = bean_mega_ws_steal_victim(__bean_ws_deques, __g * __ws_lanes + __victim, __vhi, __vhi - __vlo, __claim_chunk, __te);")
            lines.append(f"{ind}              if (__t >= 0) {{ __cg = __g; __ct = __t; __ce = __te; }}")
            lines.append(f"{ind}            }}")
            lines.append(f"{ind}          }}")
            lines.append(f"{ind}        }}")
            lines.append(f"{ind}      }}")
            lines.append(f"{ind}      __smem_claimed_grp = __cg;")
            lines.append(f"{ind}      __smem_claimed_tile = __ct;")
            lines.append(f"{ind}      __smem_claimed_end = __ce;")
            lines.append(f"{ind}    }}")

        lines.append(f"{ind}    __syncthreads();")
        lines.append(f"{ind}    int __claimed_grp = __smem_claimed_grp;")
        lines.append(f"{ind}    int __t_start = __smem_claimed_tile;")
        lines.append(f"{ind}    int __t_end = __smem_claimed_end;")
        lines.append(f"{ind}    __syncthreads();")
        lines.append(f"{ind}    if (__claimed_grp == -2) break;")
        lines.append(f"{ind}    if (__claimed_grp < 0 || __t_end <= __t_start) continue;")
        lines.append(f"{ind}    for (int __tlin_g = __t_start; __tlin_g < __t_end; ++__tlin_g) {{")
        lines.append(f"{ind}      switch (__claimed_grp) {{")
        for g_idx, grp in enumerate(groups):
            null_checks_cp = " || ".join(f"{tb}[__pe_cur_p_{g_idx}] == nullptr" for tb in pt.table_buffers)
            lines.append(f"{ind}        case {g_idx}: {{ // Parallel-entry group {g_idx}: {' -> '.join(grp)}")
            lines.append(f"{ind}          if (__tlin_g < __pe_cur_base_{g_idx}) {{ __pe_cur_p_{g_idx} = 0; __pe_cur_base_{g_idx} = 0; }}")
            lines.append(f"{ind}          int {pv} = 0;")
            lines.append(f"{ind}          int __gx = 1;")
            lines.append(f"{ind}          int __gy = 1;")
            lines.append(f"{ind}          int __gz = 1;")
            lines.append(f"{ind}          int __tlin = 0;")
            lines.append(f"{ind}          for (; __pe_cur_p_{g_idx} < {np_expr}; ++__pe_cur_p_{g_idx}) {{")
            lines.append(f"{ind}            const int {len_d} = {pt.lengths_buffer}[__pe_cur_p_{g_idx}];")
            lines.append(f"{ind}            if ({len_d} <= 0) continue;")
            if null_checks_cp:
                lines.append(f"{ind}            if ({null_checks_cp}) continue;")
            lines.append(f"{ind}            const int __egx = {gx_list[g_idx]};")
            lines.append(f"{ind}            const int __egy = {gy_list[g_idx]};")
            lines.append(f"{ind}            const int __egz = {gz_list[g_idx]};")
            lines.append(f"{ind}            const int __ent = __egx * __egy * __egz;")
            lines.append(f"{ind}            if (__tlin_g < __pe_cur_base_{g_idx} + __ent) {{")
            lines.append(f"{ind}              {pv} = __pe_cur_p_{g_idx};")
            lines.append(f"{ind}              __gx = __egx;")
            lines.append(f"{ind}              __gy = __egy;")
            lines.append(f"{ind}              __gz = __egz;")
            lines.append(f"{ind}              __tlin = __tlin_g - __pe_cur_base_{g_idx};")
            lines.append(f"{ind}              break;")
            lines.append(f"{ind}            }}")
            lines.append(f"{ind}            __pe_cur_base_{g_idx} += __ent;")
            lines.append(f"{ind}          }}")
            lines.append(f"{ind}          const int {len_d} = {pt.lengths_buffer}[{pv}];")
            lines.append(f"{ind}          const int __tx = __tlin % __gx;")
            lines.append(f"{ind}          const int __ty = (__tlin / __gx) % __gy;")
            lines.append(f"{ind}          const int __tz = __tlin / (__gx * __gy);")
            for nid in grp:
                _emit_single_node_exec(nid, f"{ind}          ", None, None, node_xregion_signal_cids, param_var=pv)
            lines.append(f"{ind}          break;")
            lines.append(f"{ind}        }}")
        lines.append(f"{ind}        default: break;")
        lines.append(f"{ind}      }}")
        lines.append(f"{ind}    }}")
        lines.append(f"{ind}    __syncthreads();")
        lines.append(f"{ind}    if (threadIdx.x == 0 && __t_end > __t_start) {{")
        if scheduling_mode == "work_steal":
            lines.append(f"{ind}      unsigned int* __bean_ws_ready_q = __rg_ws + {(ws_lanes + 1) * G};")
            lines.append(f"{ind}      unsigned int* __bean_grp_done_tiles = __rg_ws + {(ws_lanes + 2) * G};")
            lines.append(f"{ind}      unsigned int* __bean_grp_done_deps = __rg_ws + {(ws_lanes + 3) * G};")
            lines.append(f"{ind}      unsigned int* __bean_ws_q_tail = __rg_ws + {(ws_lanes + 4) * G};")
            lines.append(f"{ind}      unsigned int* __bean_total_groups_done = __rg_ws + {(ws_lanes + 4) * G + 1};")
        lines.append(f"{ind}      const unsigned int __chunk_done = (unsigned int)(__t_end - __t_start);")
        lines.append(f"{ind}      __threadfence();")
        lines.append(f"{ind}      unsigned int __done_t = atomicAdd(&__bean_grp_done_tiles[__claimed_grp], __chunk_done) + __chunk_done;")
        lines.append(f"{ind}      if ((int)__done_t == __rg_ntiles[__claimed_grp]) {{")
        q_arr = "__bean_ready_q" if scheduling_mode == "dynamic_ready" else "__bean_ws_ready_q"
        q_tail = "__bean_q_tail" if scheduling_mode == "dynamic_ready" else "__bean_ws_q_tail"
        lines.append(f"{ind}        switch (__claimed_grp) {{")
        for g_idx in range(G):
            succs = g_succs[g_idx]
            if not succs:
                continue
            lines.append(f"{ind}          case {g_idx}: {{")
            for succ in succs:
                lines.append(f"{ind}            if (atomicAdd(&__bean_grp_done_deps[{succ}], 1u) + 1u == (unsigned int)__rg_init_indeg[{succ}]) {{")
                lines.append(f"{ind}              unsigned int __qslot = atomicAdd({q_tail}, 1u);")
                lines.append(f"{ind}              __threadfence();")
                lines.append(f"{ind}              bean_mega_st_release_u32(&{q_arr}[__qslot], (unsigned int)({succ} + 1));")
                lines.append(f"{ind}            }}")
            lines.append(f"{ind}            break;")
            lines.append(f"{ind}          }}")
        lines.append(f"{ind}          default: break;")
        lines.append(f"{ind}        }}")
        lines.append(f"{ind}        __threadfence();")
        lines.append(f"{ind}        atomicAdd(__bean_total_groups_done, 1u);")
        lines.append(f"{ind}      }}")
        lines.append(f"{ind}    }}")
        lines.append(f"{ind}    __syncthreads();")
        lines.append(f"{ind}  }}")
        lines.append(f"{ind}}}")

    def _required_pt_cross_pairs(
        pt_loops_in: Sequence[MegaParamTableLoop],
    ) -> List[Tuple[str, int, str, int, str, str]]:
        """Deduplicated cross-table pairwise disjointness checks for every distinct pair of table
        buffers in a MegaParamTableLoop where at least one buffer is writable."""
        out_pairs: List[Tuple[str, int, str, int, str, str]] = []
        seen_pairs: Set[Tuple[str, int, str, int, str, str]] = set()
        for pt_i in pt_loops_in:
            np_e = str(pt_i.num_params_dim)
            tbs = list(pt_i.table_buffers)
            for ia in range(len(tbs)):
                ta = tbs[ia]
                ba = bmap[ta]
                for ib in range(ia + 1, len(tbs)):
                    tb = tbs[ib]
                    bb = bmap[tb]
                    if ta == tb:
                        continue
                    if not (ba.is_writable or bb.is_writable):
                        continue
                    pk = (ta, ba.elem_bytes, tb, bb.elem_bytes, pt_i.lengths_buffer, np_e)
                    if pk not in seen_pairs:
                        seen_pairs.add(pk)
                        out_pairs.append(pk)
        return out_pairs

    all_cross_pt_pairs = _required_pt_cross_pairs(ordered_pt_loops) if ordered_pt_loops else []

    # P0-2: Device-side heterogeneous parameter-table runtime validator (disjointness, bounds, null, overflow)
    # Parallelized across blockDim.x threads in each CTA so O(P^2) checks complete in <0.1 ms even at P=146+!
    if ordered_pt_loops:
        lines.extend([
            "__device__ __noinline__ int bean_validate_param_table_device(",
            "    const void* const* ptrs, const int* lengths, int num_params, int elem_bytes) {",
            "  if (num_params <= 0 || elem_bytes <= 0 || ptrs == nullptr || lengths == nullptr) return -1;",
            "  unsigned long long max_len = (~0ULL) / (unsigned long long)elem_bytes;",
            "  for (int i = (int)threadIdx.x; i < num_params; i += (int)blockDim.x) {",
            "    int li = lengths[i];",
            "    if (li < 0) return -2;",
            "    if (li == 0) continue;",
            "    if (ptrs[i] == nullptr) return -3;",
            "    if ((unsigned long long)li > max_len) return -4;",
            "    unsigned long long bytes_i = (unsigned long long)li * (unsigned long long)elem_bytes;",
            "    unsigned long long a0 = (unsigned long long)(uintptr_t)ptrs[i];",
            "    unsigned long long a1 = a0 + bytes_i;",
            "    if (a1 < a0) return -4;",
            "    for (int j = i + 1; j < num_params; ++j) {",
            "      int lj = lengths[j];",
            "      if (lj <= 0) continue;",
            "      if (ptrs[j] == nullptr) return -3;",
            "      if ((unsigned long long)lj > max_len) return -4;",
            "      unsigned long long bytes_j = (unsigned long long)lj * (unsigned long long)elem_bytes;",
            "      unsigned long long b0 = (unsigned long long)(uintptr_t)ptrs[j];",
            "      unsigned long long b1 = b0 + bytes_j;",
            "      if (b1 < b0) return -4;",
            "      if (a0 < b1 && b0 < a1) return -5;",
            "    }",
            "  }",
            "  return 0;",
            "}",
            "",
        ])
    if all_cross_pt_pairs:
        lines.extend([
            "__device__ __noinline__ int bean_validate_param_tables_cross_device(",
            "    const void* const* ptrs_a, int elem_bytes_a,",
            "    const void* const* ptrs_b, int elem_bytes_b,",
            "    const int* lengths, int num_params) {",
            "  if (num_params <= 0 || elem_bytes_a <= 0 || elem_bytes_b <= 0 || ptrs_a == nullptr || ptrs_b == nullptr || lengths == nullptr) return -1;",
            "  unsigned long long max_len_a = (~0ULL) / (unsigned long long)elem_bytes_a;",
            "  unsigned long long max_len_b = (~0ULL) / (unsigned long long)elem_bytes_b;",
            "  for (int i = (int)threadIdx.x; i < num_params; i += (int)blockDim.x) {",
            "    int li = lengths[i];",
            "    if (li < 0) return -2;",
            "    if (li == 0) continue;",
            "    if (ptrs_a[i] == nullptr) return -3;",
            "    if ((unsigned long long)li > max_len_a) return -4;",
            "    unsigned long long bytes_a = (unsigned long long)li * (unsigned long long)elem_bytes_a;",
            "    unsigned long long a0 = (unsigned long long)(uintptr_t)ptrs_a[i];",
            "    unsigned long long a1 = a0 + bytes_a;",
            "    if (a1 < a0) return -4;",
            "    for (int j = 0; j < num_params; ++j) {",
            "      int lj = lengths[j];",
            "      if (lj <= 0) continue;",
            "      if (ptrs_b[j] == nullptr) return -3;",
            "      if ((unsigned long long)lj > max_len_b) return -4;",
            "      unsigned long long bytes_b = (unsigned long long)lj * (unsigned long long)elem_bytes_b;",
            "      unsigned long long b0 = (unsigned long long)(uintptr_t)ptrs_b[j];",
            "      unsigned long long b1 = b0 + bytes_b;",
            "      if (b1 < b0) return -4;",
            "      if (a0 < b1 && b0 < a1) return -5;",
            "    }",
            "  }",
            "  return 0;",
            "}",
            "",
        ])

    # Emit persistent __global__ megakernel with hardware-grounded __launch_bounds__ (Audit Finding 4).
    # Derives minBlocksPerSM from BOTH the envelope's register budget (`regs_per_sm // (block_threads * max_regs)`)
    # AND (for cooperative `static` schedules) the required cooperative residency (`ceil(num_ctas / sm_count)`),
    # eliminating artificial 64-reg spills on CUDA 12.5 sm_90a and CUDA 12.9 sm_80/sm_86 while preserving full
    # cooperative residency for high-CTA static megakernels.
    _lb_str = f"{block_threads}"
    if envelope is not None and getattr(envelope, "max_regs", 0) > 64:
        _hw_lb = gpu_info_for_arch(arch)
        _regs_sm = max(65536, int(getattr(_hw_lb, "regs_per_sm", 65536) or 65536))
        _min_blks_reg = max(1, min(16, _regs_sm // (block_threads * int(envelope.max_regs))))
        if scheduling_mode == "static":
            _sm_cnt = max(1, int(getattr(_hw_lb, "sm_count", 1) or 1))
            _min_blks_coop = max(1, (int(num_ctas) + _sm_cnt - 1) // _sm_cnt)
            _min_blks = min(16, max(_min_blks_reg, _min_blks_coop))
        else:
            _min_blks = _min_blks_reg
        _lb_str = f"{block_threads}, {_min_blks}"
    # P0-FixA: Resolve ALL MegaNode `assume` clauses upfront against BOTH dynamic `abi_dims` and static `dims`!
    # Fail closed at compile time if a static dim violates an assume OR if an assume dim is unmapped.
    abi_dim_set = set(abi_dim_names)
    mega_dyn_assumes: List[Tuple[str, str, int, str, str]] = []  # (gdim, op, val, nid, clause_str)
    mega_dyn_assumes_by_node: Dict[str, List[Tuple[str, str, int, str]]] = {}
    seen_mega_assumes: Set[Tuple[str, str, int]] = set()
    for nid in topo:
        node_a = nmap[nid]
        op_prog, _km_a = tile_modules[node_a.op_name]
        if op_prog is None:
            continue
        node_dyn_list: List[Tuple[str, str, int, str]] = []
        for cl in getattr(op_prog, "assumptions", ()):
            bound_val = node_a.dim_bindings.get(cl.dim, cl.dim)
            if isinstance(bound_val, int):
                ok_c = (bound_val % int(cl.value) == 0) if cl.op == "mod" else (bound_val >= int(cl.value))
                if not ok_c:
                    raise MegaIRValidationError(
                        f"Node {nid!r} static dim binding {cl.dim}={bound_val} violates assume {cl.format_clause()}"
                    )
                continue
            gdim = str(bound_val)
            if gdim in abi_dim_set:
                node_dyn_list.append((gdim, cl.op, int(cl.value), cl.format_clause()))
                akey = (gdim, cl.op, int(cl.value))
                if akey not in seen_mega_assumes:
                    seen_mega_assumes.add(akey)
                    mega_dyn_assumes.append((gdim, cl.op, int(cl.value), nid, cl.format_clause()))
            elif gdim in dims:
                static_v = int(dims[gdim])
                ok_c = (static_v % int(cl.value) == 0) if cl.op == "mod" else (static_v >= int(cl.value))
                if not ok_c:
                    raise MegaIRValidationError(
                        f"Node {nid!r} static dim {cl.dim}->{gdim}={static_v} violates assume {cl.format_clause()}"
                    )
            else:
                raise MegaIRValidationError(
                    f"Node {nid!r} assume dim {cl.dim!r} (mapped to {gdim!r}) is unmapped in abi_dims and static dims"
                )
        if node_dyn_list:
            mega_dyn_assumes_by_node[nid] = node_dyn_list

    lines.append(f'extern "C" __global__ void __launch_bounds__({_lb_str})')
    lines.append(f"{kernel_name}(")
    lines.append(f"    {k_param_decl})")
    lines.append("{")
    lines.append("  extern __shared__ __align__(128) unsigned char __bean_mega_smem[];")
    # P0-FixA: Kernel-entry runtime `assume` guards against direct CUDA kernel launches!
    for gdim, op_a, val_a, nid_a, cl_str in mega_dyn_assumes:
        if op_a == "mod":
            lines.append(f"  if (({gdim} % {val_a}) != 0) return; // Assume guard ({nid_a}): {cl_str}")
        elif op_a == "ge":
            lines.append(f"  if (({gdim}) < {val_a}) return; // Assume guard ({nid_a}): {cl_str}")
    if scheduling_mode in ("dynamic_ready", "work_steal"):
        lines.append("  __shared__ int __smem_claimed_grp;")
        lines.append("  __shared__ int __smem_claimed_tile;")
        lines.append("  __shared__ int __smem_claimed_end;")

    # P0-2: Validate ALL heterogeneous parameter tables on-device before executing any tile!
    if ordered_pt_loops:
        lines.append("  __shared__ int __bean_pt_valid;")
        lines.append("  if (threadIdx.x == 0) __bean_pt_valid = 1;")
        lines.append("  __syncthreads();")
        lines.append("  {")
        lines.append("    int __pt_ok = 0;")
        seen_pt_checks: Set[Tuple[str, str, str, int]] = set()
        for pt in ordered_pt_loops:
            np_expr = str(pt.num_params_dim)
            for tb in pt.table_buffers:
                eb = bmap[tb].elem_bytes
                chk_key = (tb, pt.lengths_buffer, np_expr, eb)
                if chk_key in seen_pt_checks:
                    continue
                seen_pt_checks.add(chk_key)
                lines.append(
                    f"    if (__pt_ok == 0) __pt_ok = bean_validate_param_table_device("
                    f"reinterpret_cast<const void* const*>({tb}), {pt.lengths_buffer}, {np_expr}, {eb});"
                )
        for ta, eb_a, tb, eb_b, lbuf, np_expr in all_cross_pt_pairs:
            lines.append(
                f"    if (__pt_ok == 0) __pt_ok = bean_validate_param_tables_cross_device("
                f"reinterpret_cast<const void* const*>({ta}), {eb_a}, "
                f"reinterpret_cast<const void* const*>({tb}), {eb_b}, {lbuf}, {np_expr});"
            )
        lines.append("    if (__pt_ok != 0) atomicExch(&__bean_pt_valid, 0);")
        lines.append("  }")
        lines.append("  __syncthreads();")
        lines.append("  if (__bean_pt_valid == 0) return;")

    cursor_stride = max(1, len(topo))
    ws_offset_terms: List[str] = []
    ws_concrete_total = 0

    def _region_ws_slots(num_g: int) -> int:
        if scheduling_mode == "dynamic_ready":
            return 4 * num_g + 2
        if scheduling_mode == "work_steal":
            return (ws_lanes + 4) * num_g + 2
        return num_g

    # Precompute exact total tile counts across heterogeneous MegaParamTableLoop entries with 64-bit overflow guard (P0-2)
    for cid, (src_pt, src_nid) in sorted(pt_tot_counters.items()):
        np_expr = str(src_pt.num_params_dim)
        pv_tmp = f"__pi_{cid}"
        null_checks = " || ".join(f"{tb}[{pv_tmp}] == nullptr" for tb in src_pt.table_buffers)
        lines.append(f"  unsigned long long __pt_tot_u64_{cid} = 0ULL;")
        lines.append(f"  for (int {pv_tmp} = 0; {pv_tmp} < {np_expr}; ++{pv_tmp}) {{")
        lines.append(f"    const int {src_pt.length_dim_name} = {src_pt.lengths_buffer}[{pv_tmp}];")
        lines.append(f"    if ({src_pt.length_dim_name} <= 0) continue;")
        if null_checks:
            lines.append(f"    if ({null_checks}) continue;")
        lines.append(f"    unsigned long long __pt_add_{cid} = (unsigned long long)({_c_ntiles_expr(src_nid)});")
        lines.append(f"    if (__pt_tot_u64_{cid} > 0xFFFFFFFFULL - __pt_add_{cid}) return;")
        lines.append(f"    __pt_tot_u64_{cid} += __pt_add_{cid};")
        lines.append("  }")
        lines.append(f"  unsigned int __pt_tot_{cid} = (unsigned int)__pt_tot_u64_{cid};")
    for cid in sorted(pt_cum_counters.keys()):
        lines.append(f"  unsigned long long __pt_cum_u64_{cid} = 0ULL;")
        lines.append(f"  unsigned int __pt_cum_{cid} = 0u;")

    ws_offset_expr = "0"
    for reg in regions:
        lp = reg["loop_obj"]
        pt = reg.get("pt_loop_obj")
        G_reg = len(reg["groups"])
        slots_per_iter = _region_ws_slots(G_reg)
        if lp is not None:
            nl_expr = str(lp.num_layers_dim)
            l_cid, l_exp = loop_barrier_cid[lp.loop_id]
            lines.append(f"  // Bounded native layer loop `{lp.loop_id}` (0..{nl_expr}) — zero code duplication")
            lines.append(f"  for (int {lp.layer_var} = 0; {lp.layer_var} < {nl_expr}; ++{lp.layer_var}) {{")
            lines.append(f"    if ({lp.layer_var} > 0) {{")
            lines.append(
                f"      bean_mega_wait_counter(__mega_counters, {l_cid}, "
                f"(unsigned int)({lp.layer_var}) * (unsigned int)({l_exp}));"
            )
            lines.append("    }")
            _emit_region_block(
                reg,
                "    ",
                lp.layer_var,
                f"(({ws_offset_expr}) + ({lp.layer_var}) * {slots_per_iter})",
            )
            lines.append("  }")
            ws_offset_expr = f"(({ws_offset_expr}) + ({nl_expr}) * {slots_per_iter})"
            ws_offset_terms.append(f"((unsigned long long)({nl_expr}) * {slots_per_iter}ULL)")
            ws_concrete_total += max(1, _eval_dim_val(lp.num_layers_dim, dims)) * slots_per_iter
        elif pt is not None and pt.parallel_entries:
            _emit_parallel_entries_pt_region(reg, pt, "  ", ws_offset_expr)
            ws_offset_expr = f"(({ws_offset_expr}) + {slots_per_iter})"
            ws_offset_terms.append(f"{slots_per_iter}ULL")
            ws_concrete_total += slots_per_iter
        elif pt is not None:
            np_expr = str(pt.num_params_dim)
            pv = pt.param_var
            null_checks = " || ".join(f"{tb}[{pv}] == nullptr" for tb in pt.table_buffers)
            lines.append(f"  // Bounded native param-table loop `{pt.loop_id}` (0..{np_expr}) — heterogeneous pointer tables")
            lines.append(f"  for (int {pv} = 0; {pv} < {np_expr}; ++{pv}) {{")
            lines.append(f"    const int {pt.length_dim_name} = {pt.lengths_buffer}[{pv}];")
            lines.append(f"    if ({pt.length_dim_name} <= 0) continue;")
            if null_checks:
                lines.append(f"    if ({null_checks}) continue;")
            for cid, (c_pt, c_src_nid) in sorted(pt_cum_counters.items()):
                if c_pt.loop_id == pt.loop_id:
                    lines.append(f"    unsigned long long __pt_cadd_{cid} = (unsigned long long)({_c_ntiles_expr(c_src_nid)});")
                    lines.append(f"    if (__pt_cum_u64_{cid} > 0xFFFFFFFFULL - __pt_cadd_{cid}) return;")
                    lines.append(f"    __pt_cum_u64_{cid} += __pt_cadd_{cid};")
                    lines.append(f"    __pt_cum_{cid} = (unsigned int)__pt_cum_u64_{cid};")
            _emit_region_block(
                reg,
                "    ",
                None,
                f"(({ws_offset_expr}) + ({pv}) * {slots_per_iter})",
                param_var=pv,
            )
            lines.append("  }")
            ws_offset_expr = f"(({ws_offset_expr}) + ({np_expr}) * {slots_per_iter})"
            ws_offset_terms.append(f"((unsigned long long)({np_expr}) * {slots_per_iter}ULL)")
            ws_concrete_total += max(1, _eval_dim_val(pt.num_params_dim, dims)) * slots_per_iter
        else:
            _emit_region_block(reg, "  ", None, ws_offset_expr)
            ws_offset_expr = f"(({ws_offset_expr}) + {slots_per_iter})"
            ws_offset_terms.append(f"{slots_per_iter}ULL")
            ws_concrete_total += slots_per_iter

    lines.append("}")
    lines.append("")

    # Emit thin per-node fallback __global__ stage kernels calling the EXACT same device tiles!
    for nid in topo:
        n = nmap[nid]
        _, km = tile_modules[n.op_name]
        is_in_loop = nid in loop_by_node
        pt_for_n = pt_loop_by_node.get(nid)
        lp_var = "layer" if is_in_loop else None
        fb_params = [_buf_param_decl(b) for b in abi_buffers] + [f"int {d}" for d in abi_dim_names]
        if is_in_loop:
            fb_params.append("int layer")
        lines.append(f'extern "C" __global__ void __launch_bounds__({block_threads})')
        lines.append(f"bean_mega_fb_{graph.name}_{nid}(" + ", ".join(fb_params) + ") {")
        lines.append("  extern __shared__ __align__(128) unsigned char __bean_fb_smem[];")
        for gdim, op_a, val_a, cl_str in mega_dyn_assumes_by_node.get(nid, ()):
            if op_a == "mod":
                lines.append(f"  if (({gdim} % {val_a}) != 0) return; // Assume guard ({nid}): {cl_str}")
            elif op_a == "ge":
                lines.append(f"  if (({gdim}) < {val_a}) return; // Assume guard ({nid}): {cl_str}")
        if pt_for_n is not None:
            pv = pt_for_n.param_var
            null_checks = " || ".join(f"{tb}[{pv}] == nullptr" for tb in pt_for_n.table_buffers)
            g_fb = resolved_grids[nid]
            call_args = _emit_tile_call_args(
                n, km, bmap, None, "__tx", "__ty", "__tz", "__bean_fb_smem", param_var=pv
            )
            # Audit Finding 3: Enforce identical on-device pairwise disjointness & overflow validation
            # on the fallback path before executing ANY param-table tile!
            lines.append("  __shared__ int __bean_pt_valid;")
            lines.append("  if (threadIdx.x == 0) __bean_pt_valid = 1;")
            lines.append("  __syncthreads();")
            lines.append("  {")
            lines.append("    int __pt_ok = 0;")
            seen_fb_pt: Set[Tuple[str, str, str, int]] = set()
            for tb in pt_for_n.table_buffers:
                eb = bmap[tb].elem_bytes
                ck = (tb, pt_for_n.lengths_buffer, str(pt_for_n.num_params_dim), eb)
                if ck in seen_fb_pt:
                    continue
                seen_fb_pt.add(ck)
                lines.append(
                    f"    if (__pt_ok == 0) __pt_ok = bean_validate_param_table_device("
                    f"reinterpret_cast<const void* const*>({tb}), {pt_for_n.lengths_buffer}, {pt_for_n.num_params_dim}, {eb});"
                )
            for ta, eb_a, tb, eb_b, lbuf, np_expr in _required_pt_cross_pairs([pt_for_n]):
                lines.append(
                    f"    if (__pt_ok == 0) __pt_ok = bean_validate_param_tables_cross_device("
                    f"reinterpret_cast<const void* const*>({ta}), {eb_a}, "
                    f"reinterpret_cast<const void* const*>({tb}), {eb_b}, {lbuf}, {np_expr});"
                )
            lines.append("    if (__pt_ok != 0) atomicExch(&__bean_pt_valid, 0);")
            lines.append("  }")
            lines.append("  __syncthreads();")
            lines.append("  if (__bean_pt_valid == 0) return;")
            lines.append(f"  for (int {pv} = 0; {pv} < {pt_for_n.num_params_dim}; ++{pv}) {{")
            lines.append(f"    const int {pt_for_n.length_dim_name} = {pt_for_n.lengths_buffer}[{pv}];")
            lines.append(f"    if ({pt_for_n.length_dim_name} <= 0) continue;")
            if null_checks:
                lines.append(f"    if ({null_checks}) continue;")
            lines.append(f"    const int __gx = {_c_grid_expr(g_fb[0])};")
            lines.append(f"    const int __gy = {_c_grid_expr(g_fb[1])};")
            lines.append(f"    const int __gz = {_c_grid_expr(g_fb[2])};")
            lines.append("    const int __ntiles = __gx * __gy * __gz;")
            lines.append("    for (int __tlin = (int)blockIdx.x; __tlin < __ntiles; __tlin += (int)gridDim.x) {")
            lines.append("      const int __tx = __tlin % __gx;")
            lines.append("      const int __ty = (__tlin / __gx) % __gy;")
            lines.append("      const int __tz = __tlin / (__gx * __gy);")
            lines.append(f"      {n.op_name}_tile({call_args});")
            lines.append("    }")
            lines.append("  }")
        else:
            call_args = _emit_tile_call_args(
                n, km, bmap, lp_var, "(int)blockIdx.x", "(int)blockIdx.y", "(int)blockIdx.z", "__bean_fb_smem"
            )
            lines.append(f"  {n.op_name}_tile({call_args});")
        lines.append("}")
        lines.append("")

    # P2-12/P0-2: Host-side pointer-table validation utility (checks rank/capacity, non-null, len >= 0, overflow, pairwise non-aliasing)
    if ordered_pt_loops:
        lines.extend([
            'extern "C" int bean_validate_param_table_host(',
            "    const void* const* host_ptrs, const int* host_lengths, int num_params, int elem_bytes) {",
            "  if (num_params <= 0 || elem_bytes <= 0 || host_ptrs == nullptr || host_lengths == nullptr) return -1;",
            "  for (int i = 0; i < num_params; ++i) {",
            "    if (host_lengths[i] < 0) return -2;",
            "    if (host_lengths[i] == 0) continue;",
            "    if (host_ptrs[i] == nullptr) return -3;",
            "    unsigned long long bytes_i = (unsigned long long)host_lengths[i] * (unsigned long long)elem_bytes;",
            "    if (bytes_i / (unsigned long long)elem_bytes != (unsigned long long)host_lengths[i]) return -4;",
            "    unsigned long long a0 = (unsigned long long)(uintptr_t)host_ptrs[i];",
            "    unsigned long long a1 = a0 + bytes_i;",
            "    if (a1 < a0) return -4;",
            "    for (int j = i + 1; j < num_params; ++j) {",
            "      if (host_lengths[j] <= 0) continue;",
            "      if (host_ptrs[j] == nullptr) return -3;",
            "      unsigned long long bytes_j = (unsigned long long)host_lengths[j] * (unsigned long long)elem_bytes;",
            "      unsigned long long b0 = (unsigned long long)(uintptr_t)host_ptrs[j];",
            "      unsigned long long b1 = b0 + bytes_j;",
            "      if (b1 < b0) return -4;",
            "      if (a0 < b1 && b0 < a1) return -5; // Pairwise aliasing detected across param-table entries",
            "    }",
            "  }",
            "  return 0;",
            "}",
            "",
        ])

    # Emit stable extern "C" host launcher with SMEM opt-in, cooperative residency check, and safe fallback!
    launch_params = [_buf_param_decl(b) for b in abi_buffers]
    for d in abi_dim_names:
        launch_params.append(f"int {d}")
    launch_params.extend([
        "unsigned int* __mega_counters",
        "unsigned int* __mega_work_cursors",
        "BeanMegaTelemetryRecord* __mega_telemetry",
        "int __mega_enable_telemetry",
        "int __mega_num_ctas",
        "void* __stream_ptr",
    ])
    lines.append(f'extern "C" int {launcher_name}(')
    lines.append("    " + ",\n    ".join(launch_params) + ")")
    lines.append("{")
    # Runtime dimension, pointer, alias-slot, counter & cursor bounds validation (P0-3)
    for d in abi_dim_names:
        if d.upper() == "POS":
            lines.append(f"  if ({d} < 0) return -3; // Invalid negative position")
            if "MAX_S" in abi_dim_set:
                lines.append(f"  if ({d} >= MAX_S) return -3; // Position out of KV cache bounds")
        else:
            lines.append(f"  if ({d} <= 0) return -3; // Runtime dimension must be positive")
    if "SEQ_LEN" in abi_dim_set and "MAX_S" in abi_dim_set:
        lines.append("  if (SEQ_LEN > MAX_S) return -3; // SEQ_LEN exceeds MAX_S")
    if {"HQ", "HKV", "HD", "D"}.issubset(abi_dim_set):
        lines.append("  if ((HQ % HKV) != 0 || (HQ * HD) != D) return -3; // Invalid GQA head geometry")
    if {"HKV", "HD", "NKV"}.issubset(abi_dim_set):
        lines.append("  if ((HKV * HD) != NKV) return -3; // Invalid KV head geometry")
    # P0-FixA: Enforce every node's declared dynamic `assume` clauses BEFORE launching persistent or fallback kernels!
    for gdim, op_a, val_a, nid_a, cl_str in mega_dyn_assumes:
        if op_a == "mod":
            lines.append(f"  if (({gdim} % {val_a}) != 0) return -22; // Assume violated on {nid_a}: {cl_str}")
        elif op_a == "ge":
            lines.append(f"  if (({gdim}) < {val_a}) return -22; // Assume violated on {nid_a}: {cl_str}")
    # P0-2: Validate concrete lengths_buffer capacity against runtime num_params_dim
    for pt in ordered_pt_loops:
        lb_s0 = bmap[pt.lengths_buffer].shape[0]
        if isinstance(lb_s0, int):
            lines.append(
                f"  if ({pt.num_params_dim} > {lb_s0}) return -13; "
                f"// Runtime {pt.num_params_dim} exceeds lengths_buffer {pt.lengths_buffer} capacity {lb_s0}"
            )
    elided_set = set(smem_elided_buffers)
    for b in abi_buffers:
        if b.name not in elided_set:
            lines.append(f"  if ({b.name} == nullptr) return -4; // Null required buffer pointer")
    # Verify every aliased scratch sub-buffer still fits within its planned non-overlapping arena slot!
    for b in graph.buffers:
        if b.alias_of is not None and b.name not in elided_set:
            planned_sz = max(1, b.num_bytes_concrete(dims))
            terms = [f"(unsigned long long)({s})" for s in b.shape] + [f"(unsigned long long)({b.elem_bytes}ULL)"]
            rt_sz_expr = " * ".join(terms)
            lines.append(
                f"  if (({rt_sz_expr}) > {planned_sz}ULL) return -5; // Runtime dims exceed planned alias slot for {b.name}"
            )
    # P1-9: Verify runtime dimensions do not exceed planned SMEM handoff slice capacity
    seen_smem_guards: Set[Tuple[str, str, int]] = set()
    for dn, op_cmp, pval, bname in smem_runtime_dim_guards:
        if (dn, op_cmp, pval) in seen_smem_guards:
            continue
        seen_smem_guards.add((dn, op_cmp, pval))
        if op_cmp == "==":
            lines.append(f"  if ({dn} != {pval}) return -12; // Runtime dim {dn} breaks planned SMEM handoff stride for {bname}")
        else:
            lines.append(f"  if ({dn} > {pval}) return -12; // Runtime dim {dn} exceeds planned SMEM handoff slice for {bname}")
    # Verify runtime explicit grid_dims overrides (if any) still match the lowered kernel domain (P0-1)
    for nid in topo:
        if nid in pt_loop_by_node:
            continue  # param-table length dim is device-resident per entry
        for ax in range(3):
            res_s = _c_grid_expr(resolved_grids[nid][ax]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
            req_s = _c_grid_expr(req_grids[nid][ax]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
            if res_s != req_s:
                lines.append(
                    f"  if (({res_s}) != ({req_s})) return -10; // Runtime grid override mismatch on {nid} axis {ax}"
                )
    # Guard against 32-bit unsigned completion-counter overflow across runtime dimensions & layers (P0-4)
    for cid, prod_nid in sorted(counter_prod_node.items()):
        if prod_nid in pt_loop_by_node:
            continue  # heterogeneous param-table tile sum computed directly on device
        g_p = resolved_grids[prod_nid]
        gx_h = _c_grid_expr(g_p[0]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
        gy_h = _c_grid_expr(g_p[1]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
        gz_h = _c_grid_expr(g_p[2]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
        lp_p = loop_by_node.get(prod_nid)
        mult_h = f"(unsigned long long)({lp_p.num_layers_dim})" if lp_p is not None else "1ULL"
        lines.append(
            f"  if ({mult_h} * (unsigned long long)({gx_h}) * (unsigned long long)({gy_h}) * (unsigned long long)({gz_h}) > 0xFFFFFFFFULL) "
            f"return -11; // 32-bit counter overflow on counter {cid} ({prod_nid})"
        )
    lines.append("  cudaStream_t stream = reinterpret_cast<cudaStream_t>(__stream_ptr);")
    lines.append(f"  const int smem_bytes = {required_smem};")
    lines.append(f"  const int static_smem_bytes = {scheduler_static_smem_bytes};")
    lines.append(f"  const int block_threads = {block_threads};")
    lines.append("  int dev = 0;")
    lines.append("  cudaError_t err = cudaGetDevice(&dev);")
    lines.append("  if (err != cudaSuccess) return (int)err;")
    lines.append("  int sm_count = 1;")
    lines.append("  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);")
    lines.append("  int max_optin_smem = 49152;")
    lines.append("  cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);")
    lines.append("  cudaFuncAttributes __k_attrs;")
    lines.append(f"  err = cudaFuncGetAttributes(&__k_attrs, {kernel_name});")
    lines.append("  if (err != cudaSuccess) return (int)err;")
    lines.append("  const int eff_static_smem = ((int)__k_attrs.sharedSizeBytes > static_smem_bytes) ? (int)__k_attrs.sharedSizeBytes : static_smem_bytes;")
    lines.append("  if (smem_bytes + eff_static_smem > max_optin_smem) return (int)cudaErrorInvalidValue;")
    lines.append("  if (smem_bytes > 49152 || (smem_bytes + eff_static_smem) > 49152) {")
    lines.append(f"    err = cudaFuncSetAttribute({kernel_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);")
    lines.append("    if (err != cudaSuccess) return (int)err;")
    lines.append("  }")
    lines.append("  int max_blks_per_sm = 0;")
    lines.append(f"  err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blks_per_sm, {kernel_name}, block_threads, smem_bytes);")
    lines.append("  if (err != cudaSuccess) return (int)err;")
    lines.append("  int max_resident_ctas = max_blks_per_sm * sm_count;")
    lines.append("  int req_ctas = (__mega_num_ctas > 0) ? __mega_num_ctas : (max_resident_ctas > 0 ? max_resident_ctas : sm_count);")
    has_cross_cta = any(e.kind == "tile_dep" for e in effective_edges) or bool(graph.layer_loops)
    use_fallback_only = (scheduling_mode == "fallback_multikernel")
    lines.append(f"  bool need_fallback = {'true' if use_fallback_only else 'false'};")
    if has_cross_cta and scheduling_mode == "static":
        lines.append("  if (max_resident_ctas <= 0 || req_ctas > max_resident_ctas) {")
        if allow_fallback:
            lines.append("    need_fallback = true;")
        else:
            lines.append("    return -2; // Cooperative residency exceeded and fallback disabled")
        lines.append("  }")
    # Compute runtime required work cursors accurately for ANY runtime NUM_LAYERS / NUM_PARAMS
    if scheduling_mode in ("dynamic_ready", "work_steal"):
        req_cursors_c_expr = " + ".join(ws_offset_terms) if ws_offset_terms else "1ULL"
        req_cursors_concrete = max(1, ws_concrete_total)
    else:
        rt_terms_st: List[str] = []
        conc_iters = 0
        for lp in graph.layer_loops:
            rt_terms_st.append(f"(unsigned long long)({lp.num_layers_dim})")
            conc_iters += max(1, _eval_dim_val(lp.num_layers_dim, dims))
        for pt in ordered_pt_loops:
            rt_terms_st.append(f"(unsigned long long)({pt.num_params_dim})")
            conc_iters += max(1, _eval_dim_val(pt.num_params_dim, dims))
        rt_layers_expr = " + ".join(rt_terms_st) if rt_terms_st else "1ULL"
        conc_layers = max(1, conc_iters)
        req_cursors_c_expr = f"(({rt_layers_expr}) + 2ULL) * (unsigned long long){cursor_stride}ULL"
        req_cursors_concrete = (conc_layers + 2) * cursor_stride

    lines.append(f"  const unsigned long long req_cursors = ({req_cursors_c_expr});")
    lines.append("  if (!need_fallback) {")
    if has_cross_cta:
        lines.append("    if (__mega_counters == nullptr) return -6; // Missing counters buffer for cross-CTA sync")
    if scheduling_mode in ("dynamic_ready", "work_steal"):
        lines.append("    if (__mega_work_cursors == nullptr) return -7; // Missing work cursors buffer")
    lines.append(f"    if (__mega_counters != nullptr) cudaMemsetAsync(__mega_counters, 0, {num_counters} * sizeof(unsigned int), stream);")
    lines.append("    if (__mega_work_cursors != nullptr) cudaMemsetAsync(__mega_work_cursors, 0, (size_t)(req_cursors * sizeof(unsigned int)), stream);")
    call_k_args = [b.name for b in abi_buffers] + list(abi_dim_names) + [
        "__mega_counters", "__mega_work_cursors", "__mega_telemetry", "__mega_enable_telemetry"
    ]
    lines.append(f"    {kernel_name}<<<dim3(req_ctas, 1, 1), dim3(block_threads, 1, 1), smem_bytes, stream>>>(")
    lines.append("        " + ", ".join(call_k_args) + ");")
    lines.append("    return (int)cudaGetLastError();")
    lines.append("  }")

    # Safe multi-kernel stage fallback path (SMEM-elided buffers MUST be non-null if fallback triggers!)
    for b in abi_buffers:
        if b.name in elided_set:
            lines.append(f"  if ({b.name} == nullptr) return -4; // Fallback path requires non-null GMEM buffer {b.name}")
    lines.append("  // Safe multi-kernel sequential stage fallback (exact same device tiles!)")
    fb_base_args = [b.name for b in abi_buffers] + list(abi_dim_names)
    emitted_fb_loops: Set[str] = set()
    for nid in topo:
        if nid in loop_by_node:
            lp = loop_by_node[nid]
            if lp.loop_id in emitted_fb_loops:
                continue
            emitted_fb_loops.add(lp.loop_id)
            ordered_body = [x for x in topo if x in set(lp.body_node_ids)]
            lines.append(f"  for (int layer = 0; layer < {lp.num_layers_dim}; ++layer) {{")
            for bnid in ordered_body:
                g_bn = resolved_grids[bnid]
                gx_c = _c_grid_expr(g_bn[0]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
                gy_c = _c_grid_expr(g_bn[1]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
                gz_c = _c_grid_expr(g_bn[2]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
                lines.append("    {")
                lines.append("      cudaFuncAttributes __fb_attrs;")
                lines.append(f"      err = cudaFuncGetAttributes(&__fb_attrs, bean_mega_fb_{graph.name}_{bnid});")
                lines.append("      if (err != cudaSuccess) return (int)err;")
                lines.append("      if (smem_bytes + (int)__fb_attrs.sharedSizeBytes > max_optin_smem) return (int)cudaErrorInvalidValue;")
                lines.append("      if (smem_bytes > 49152 || (smem_bytes + (int)__fb_attrs.sharedSizeBytes) > 49152) {")
                lines.append(f"        err = cudaFuncSetAttribute(bean_mega_fb_{graph.name}_{bnid}, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);")
                lines.append("        if (err != cudaSuccess) return (int)err;")
                lines.append("      }")
                lines.append("    }")
                lines.append(f"    bean_mega_fb_{graph.name}_{bnid}<<<dim3({gx_c}, {gy_c}, {gz_c}), dim3(block_threads, 1, 1), smem_bytes, stream>>>(")
                lines.append("        " + ", ".join(fb_base_args + ["layer"]) + ");")
                lines.append("    err = cudaGetLastError(); if (err != cudaSuccess) return (int)err;")
            lines.append("  }")
        elif nid in pt_loop_by_node:
            lines.append("  {")
            lines.append("    cudaFuncAttributes __fb_attrs;")
            lines.append(f"    err = cudaFuncGetAttributes(&__fb_attrs, bean_mega_fb_{graph.name}_{nid});")
            lines.append("    if (err != cudaSuccess) return (int)err;")
            lines.append("    if (smem_bytes + (int)__fb_attrs.sharedSizeBytes > max_optin_smem) return (int)cudaErrorInvalidValue;")
            lines.append("    if (smem_bytes > 49152 || (smem_bytes + (int)__fb_attrs.sharedSizeBytes) > 49152) {")
            lines.append(f"      err = cudaFuncSetAttribute(bean_mega_fb_{graph.name}_{nid}, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);")
            lines.append("      if (err != cudaSuccess) return (int)err;")
            lines.append("    }")
            lines.append("  }")
            lines.append(f"  bean_mega_fb_{graph.name}_{nid}<<<dim3(req_ctas, 1, 1), dim3(block_threads, 1, 1), smem_bytes, stream>>>(")
            lines.append("      " + ", ".join(fb_base_args) + ");")
            lines.append("  err = cudaGetLastError(); if (err != cudaSuccess) return (int)err;")
        else:
            g_n = resolved_grids[nid]
            gx_c = _c_grid_expr(g_n[0]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
            gy_c = _c_grid_expr(g_n[1]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
            gz_c = _c_grid_expr(g_n[2]).replace("bean_mega_cdiv", "bean_mega_host_cdiv")
            lines.append("  {")
            lines.append("    cudaFuncAttributes __fb_attrs;")
            lines.append(f"    err = cudaFuncGetAttributes(&__fb_attrs, bean_mega_fb_{graph.name}_{nid});")
            lines.append("    if (err != cudaSuccess) return (int)err;")
            lines.append("    if (smem_bytes + (int)__fb_attrs.sharedSizeBytes > max_optin_smem) return (int)cudaErrorInvalidValue;")
            lines.append("    if (smem_bytes > 49152 || (smem_bytes + (int)__fb_attrs.sharedSizeBytes) > 49152) {")
            lines.append(f"      err = cudaFuncSetAttribute(bean_mega_fb_{graph.name}_{nid}, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);")
            lines.append("      if (err != cudaSuccess) return (int)err;")
            lines.append("    }")
            lines.append("  }")
            lines.append(f"  bean_mega_fb_{graph.name}_{nid}<<<dim3({gx_c}, {gy_c}, {gz_c}), dim3(block_threads, 1, 1), smem_bytes, stream>>>(")
            lines.append("      " + ", ".join(fb_base_args) + ");")
            lines.append("  err = cudaGetLastError(); if (err != cudaSuccess) return (int)err;")
    lines.append("  return 0;")
    lines.append("}")
    lines.append("")

    # Emit capacity-checked host launcher verifying caller counter/cursor/arena buffer allocations!
    checked_params = list(launch_params) + [
        "unsigned long long __mega_counters_cap",
        "unsigned long long __mega_cursors_cap",
    ]
    checked_forward_args = (
        [b.name for b in abi_buffers]
        + list(abi_dim_names)
        + [
            "__mega_counters",
            "__mega_work_cursors",
            "__mega_telemetry",
            "__mega_enable_telemetry",
            "__mega_num_ctas",
            "__stream_ptr",
        ]
    )
    lines.append(f'extern "C" int {launcher_name}_checked(')
    lines.append("    " + ",\n    ".join(checked_params) + ")")
    lines.append("{")
    lines.append(f"  if (__mega_counters_cap < {num_counters}ULL) return -8; // Counter allocation too small")
    lines.append(f"  const unsigned long long req_cursors = ({req_cursors_c_expr});")
    lines.append("  if (__mega_cursors_cap < req_cursors) return -9; // Work cursor allocation too small")
    lines.append(f"  return {launcher_name}(" + ", ".join(checked_forward_args) + ");")
    lines.append("}")
    lines.append("")

    cu_src = "\n".join(lines)
    cu_sha = hashlib.sha256(cu_src.encode("utf-8")).hexdigest()

    # P2-12: Build symbolic param-table loop metadata
    phys_buf_ids_pt: Dict[str, int] = {}
    for b in graph.buffers:
        pn = b.alias_of if b.alias_of is not None else b.name
        if pn not in phys_buf_ids_pt:
            phys_buf_ids_pt[pn] = len(phys_buf_ids_pt)
    node_idx_by_id_pt = {nid: i for i, nid in enumerate(topo)}
    sym_param_table_loops: List[Dict[str, Any]] = []
    for pt_i, pt in enumerate(ordered_pt_loops):
        ordered_body_pt = [nid for nid in topo if nid in set(pt.body_node_ids)]
        sym_param_table_loops.append({
            "loop_idx": pt_i,
            "loop_id": pt.loop_id,
            "num_params": max(1, _eval_dim_val(pt.num_params_dim, dims)),
            "num_params_dim": pt.num_params_dim,
            "body_node_indices": [node_idx_by_id_pt[nid] for nid in ordered_body_pt],
            "table_phys_buf_ids": [phys_buf_ids_pt[bmap[tb].alias_of or tb] for tb in pt.table_buffers],
            "lengths_phys_buf_id": phys_buf_ids_pt[bmap[pt.lengths_buffer].alias_of or pt.lengths_buffer],
            "entries_pairwise_disjoint": bool(pt.require_disjoint_entries),
            "parallel_entries": bool(pt.parallel_entries),
        })

    return MegaEmitResult(
        graph_name=graph.name,
        graph_fingerprint=graph.canonical_fingerprint(),
        kernel_name=kernel_name,
        launcher_name=launcher_name,
        cu_source=cu_src,
        cu_sha256=cu_sha,
        scheduling_mode=scheduling_mode,
        block_threads=block_threads,
        required_smem_bytes=required_smem,
        num_ctas=num_ctas,
        num_counters=num_counters,
        total_tasks=total_tasks_sym,
        tile_contracts=tile_contracts,
        tile_kir_fingerprints=tile_kir_fps,
        tile_sources=tile_sources,
        tile_modules=tile_modules,
        tasks=tasks,
        deps=deps,
        counters=counters,
        accesses=accesses,
        layer_spec=layer_spec,
        sym_stages=sym_stages,
        sym_edges=sym_edges,
        sym_counters=sym_counters,
        sym_footprints=sym_footprints,
        sym_layer_spec=sym_layer_spec,
        sym_layer_loops=sym_layer_loops,
        concrete_tables_materialized=do_concrete,
        abi_buffer_order=abi_buf_names,
        abi_dim_order=abi_dim_names,
        enable_telemetry=enable_telemetry,
        demoted_tile_local_edges=tuple(demoted_edges),
        max_tile_smem_bytes=max_tile_smem_aligned,
        tile_local_handoff_plan=tile_local_handoff_plan,
        smem_handoff_tile_sources=smem_handoff_tile_sources,
        smem_elided_buffers=smem_elided_buffers,
        total_gmem_bytes_saved=total_gmem_bytes_saved,
        ready_queue_spec=ready_queue_spec,
        required_work_cursors=req_cursors_concrete,
        split_k_expansions=split_k_expansions,
        sym_param_table_loops=sym_param_table_loops,
        scheduler_static_smem_bytes=scheduler_static_smem_bytes,
        claim_chunk_size=eff_claim_chunk,
    )


# ============================================================================
# P3-10: Hybrid MegaExternNode & Unified-Arena CUDA-Graph Subgraph Emitter
# ============================================================================


@dataclass
class MegaHybridEmitResult:
    """Complete emitted hybrid Bean + Extern CUDA-Graph bundle with explicit ABI trust boundary."""

    graph_name: str
    plan: MegaHybridExecutionPlan
    segment_cu_sources: Dict[str, str]
    host_harness_cpp: str
    combined_cu_source: str
    extern_nodes_assumed_abi: Tuple[str, ...]
    reference_all_bean_graph: Optional[MegaGraph] = None
    reference_all_bean_cu: Optional[str] = None
    segment_graphs: Dict[str, MegaGraph] = field(default_factory=dict, repr=False)
    segment_emit_results: Dict[str, MegaEmitResult] = field(default_factory=dict, repr=False)
    caller_buffers: Tuple[Tuple[str, str, bool, bool], ...] = ()
    dim_args: Tuple[str, ...] = ()
    has_cublaslt: bool = False
    has_cusparselt: bool = False


def _flatten_buffer_values(val: Any) -> List[Any]:
    """Flatten Python nested lists, tuples, or array-like objects into a flat row-major list (stdlib only)."""
    if hasattr(val, "ravel") and callable(val.ravel):
        flat = val.ravel()
        if hasattr(flat, "tolist") and callable(flat.tolist):
            return list(flat.tolist())
        return list(flat)
    if isinstance(val, (list, tuple)):
        if val and isinstance(val[0], (list, tuple)):
            out: List[Any] = []
            for item in val:
                out.extend(_flatten_buffer_values(item))
            return out
        return list(val)
    return [val]


def _resolve_extern_fallback_tp(en: MegaExternNode) -> Tuple[Any, Optional[str]]:
    """Return `(TypedProgram, optional_source_str)` for a `MegaExternNode.fallback_bean_spec`."""
    spec = en.fallback_bean_spec
    if spec is None:
        raise MegaIRValidationError(
            f"MegaExternNode {en.name!r} has no fallback_bean_spec",
            node_id=en.name,
            field_name="fallback_bean_spec",
        )
    if isinstance(spec, str):
        prog = parse_bean_source(spec)
        return typecheck_program(prog), spec
    if hasattr(spec, "program") and hasattr(spec, "input_map"):
        return spec, getattr(spec, "source", None)
    # Assume BeanProgram AST
    return typecheck_program(spec), getattr(spec, "source", None)


def build_segment_subgraph(
    graph: MegaGraph,
    seg: MegaHybridSegment,
) -> MegaGraph:
    """Construct a standalone pure-Bean `MegaGraph` for one `bean_segment` of a hybrid plan."""
    if seg.kind != "bean_segment":
        raise MegaIRValidationError(f"Expected bean_segment, got {seg.kind!r} ({seg.segment_id!r})")
    from dataclasses import replace as _dc_replace

    bmap = graph.buffer_map()
    nmap = graph.node_map()
    seg_nodes: List[MegaNode] = []
    seg_node_set: Set[str] = set(seg.node_ids)
    used_buf_names: Set[str] = set()
    written_in_seg: Set[str] = set()

    for nid in seg.node_ids:
        n = nmap[nid]
        if not isinstance(n, MegaNode):
            raise MegaIRValidationError(f"Segment {seg.segment_id!r} contains non-Bean node {nid!r}")
        seg_nodes.append(n)
        for bind in n.input_bindings.values():
            used_buf_names.add(bind.buffer)
        for bind in n.output_bindings.values():
            used_buf_names.add(bind.buffer)
            written_in_seg.add(bind.buffer)

    # All segment buffers are passed as flat pointers from the hybrid host harness (with 256B arena offsets applied)
    seg_buffers: List[MegaBuffer] = []
    for b in graph.buffers:
        if b.name not in used_buf_names:
            continue
        seg_buffers.append(
            _dc_replace(
                b,
                owner="caller",
                alias_of=None,
                alias_byte_offset=0,
                lifetime=None,
            )
        )

    # Preserve explicit intra-segment edges and synthesize any implicit intra-segment RAW/WAR edges
    seg_edges: List[MegaEdge] = []
    existing_pairs: Set[Tuple[str, str, str, str]] = set()
    used_eids: Set[str] = set()
    for e in graph.edges:
        if e.src_node in seg_node_set and e.dst_node in seg_node_set:
            seg_edges.append(e)
            existing_pairs.add((e.src_node, e.dst_node, e.buffer, e.dep_kind))
            used_eids.add(e.edge_id)

    pos_in_seg = {nid: i for i, nid in enumerate(seg.node_ids)}
    for u_nid in seg.node_ids:
        u_node = nmap[u_nid]
        for v_nid in seg.node_ids:
            if pos_in_seg[u_nid] >= pos_in_seg[v_nid]:
                continue
            v_node = nmap[v_nid]
            # Implicit RAW: u writes (buf, ver), v reads (buf, ver)
            for ub in u_node.output_bindings.values():
                for vb in v_node.input_bindings.values():
                    if ub.buffer == vb.buffer and ub.version == vb.version:
                        key = (u_nid, v_nid, ub.buffer, "raw")
                        if key not in existing_pairs:
                            eid = f"__seg_raw_{u_nid}_{v_nid}_{ub.buffer}_v{ub.version}"
                            while eid in used_eids:
                                eid += "_x"
                            used_eids.add(eid)
                            existing_pairs.add(key)
                            seg_edges.append(
                                MegaEdge(eid, u_nid, v_nid, "tile_dep", ub.buffer, ub.version, dep_kind="raw")
                            )
            # Implicit WAR: u reads (buf, rv), v writes (buf, wv > rv)
            for ub in u_node.input_bindings.values():
                for vb in v_node.output_bindings.values():
                    if ub.buffer == vb.buffer and ub.version < vb.version:
                        key = (u_nid, v_nid, ub.buffer, "war")
                        if key not in existing_pairs:
                            eid = f"__seg_war_{u_nid}_{v_nid}_{ub.buffer}_v{ub.version}"
                            while eid in used_eids:
                                eid += "_x"
                            used_eids.add(eid)
                            existing_pairs.add(key)
                            seg_edges.append(
                                MegaEdge(eid, u_nid, v_nid, "tile_dep", ub.buffer, ub.version, dep_kind="war")
                            )

    return MegaGraph(
        name=seg.segment_id,
        buffers=seg_buffers,
        nodes=seg_nodes,
        edges=seg_edges,
        dim_args=tuple(graph.dim_args),
        layer_loops=[],
        param_table_loops=[],
        version=graph.version,
        metadata={"hybrid_parent_graph": graph.name, "segment_id": seg.segment_id},
    )


def build_reference_all_bean_graph(
    graph: MegaGraph,
    dims: Dict[str, int],
) -> MegaGraph:
    """Replace every `MegaExternNode` in `graph` with its pure-Bean `fallback_bean_spec` `MegaNode`."""
    from dataclasses import replace as _dc_replace

    topo, adj, _preds, _decl = build_hybrid_dependency_dag(graph)
    nmap = graph.node_map()

    # Pre-scan downstream MegaNode read versions per buffer so replacement outputs match exactly
    downstream_read_vers: Dict[str, List[Tuple[str, int]]] = {}
    for nid in topo:
        n = nmap[nid]
        if isinstance(n, MegaNode):
            for bind in n.input_bindings.values():
                downstream_read_vers.setdefault(bind.buffer, []).append((nid, int(bind.version)))

    latest_write_ver: Dict[str, int] = {}
    replacement_nodes: Dict[str, MegaNode] = {}

    for nid in topo:
        n = nmap[nid]
        if isinstance(n, MegaNode):
            for bind in n.output_bindings.values():
                latest_write_ver[bind.buffer] = max(latest_write_ver.get(bind.buffer, 0), int(bind.version))
            replacement_nodes[nid] = n
            continue

        assert isinstance(n, MegaExternNode)
        tp, src_str = _resolve_extern_fallback_tp(n)
        if not src_str:
            raise MegaIRValidationError(
                f"MegaExternNode {n.name!r} fallback_bean_spec must be a .bean source string to emit CUDA reference_all_bean",
                node_id=n.name,
            )
        prog = tp.program

        # Build input bindings
        if n.input_bindings:
            in_binds = dict(n.input_bindings)
        else:
            if len(prog.inputs) != len(n.inputs):
                raise MegaIRValidationError(
                    f"MegaExternNode {n.name!r}: fallback_bean_spec has {len(prog.inputs)} inputs "
                    f"but extern node declares {len(n.inputs)} inputs",
                    node_id=n.name,
                )
            in_binds = {}
            for p, bname in zip(prog.inputs, n.inputs):
                in_binds[p.name] = BufferBinding(bname, latest_write_ver.get(bname, 0))

        # Build output bindings
        if n.output_bindings:
            out_binds = dict(n.output_bindings)
        else:
            if len(prog.outputs) != len(n.outputs):
                raise MegaIRValidationError(
                    f"MegaExternNode {n.name!r}: fallback_bean_spec has {len(prog.outputs)} outputs "
                    f"but extern node declares {len(n.outputs)} outputs",
                    node_id=n.name,
                )
            out_binds = {}
            in_buf_vers = {b.buffer: b.version for b in in_binds.values()}
            for p, bname in zip(prog.outputs, n.outputs):
                # Prefer matching a downstream consumer's read version if strictly valid
                chosen_v: Optional[int] = None
                for cons_nid, rv in downstream_read_vers.get(bname, ()):
                    if cons_nid != n.name and (bname not in in_buf_vers or rv > in_buf_vers[bname]):
                        chosen_v = rv
                        break
                if chosen_v is None:
                    if bname in in_buf_vers:
                        chosen_v = max(latest_write_ver.get(bname, 0), in_buf_vers[bname]) + 1
                    elif bname in latest_write_ver:
                        chosen_v = latest_write_ver[bname] + 1
                    else:
                        chosen_v = 1
                out_binds[p.name] = BufferBinding(bname, chosen_v)

        for bind in out_binds.values():
            latest_write_ver[bind.buffer] = max(latest_write_ver.get(bind.buffer, 0), int(bind.version))

        # Collect dimension symbols required by fallback program
        prog_dims: Set[str] = set()
        for p in list(prog.inputs) + list(prog.outputs):
            for s in p.shape:
                if isinstance(s, str) and not s.isdigit():
                    prog_dims.add(s)
        dim_binds: Dict[str, Any] = dict(n.dim_bindings)
        for d in sorted(prog_dims):
            if d not in dim_binds:
                if d in n.c_symbol_or_desc and isinstance(n.c_symbol_or_desc[d], (int, str)):
                    dim_binds[d] = n.c_symbol_or_desc[d]
                else:
                    dim_binds[d] = d

        replacement_nodes[nid] = MegaNode(
            node_id=n.name,
            op_name=f"{n.name}_ref_bean",
            bean_source=src_str,
            grid_dims=("auto", "auto", "auto"),
            input_bindings=in_binds,
            output_bindings=out_binds,
            dim_bindings=dim_binds,
        )

    # Preserve original node ordering, replacing extern nodes in-place
    new_nodes: List[MegaNode] = [replacement_nodes[n.node_id] for n in graph.all_nodes()]
    clean_buffers: List[MegaBuffer] = [
        _dc_replace(b, alias_of=None, alias_byte_offset=0, lifetime=None) for b in graph.buffers
    ]

    # Rebuild edges with exact matching versions across replaced extern nodes
    new_edges: List[MegaEdge] = []
    seen_edge_keys: Set[Tuple[str, str, str, str]] = set()
    used_eids: Set[str] = set()

    for e in graph.edges:
        src_n = replacement_nodes[e.src_node]
        dst_n = replacement_nodes[e.dst_node]
        ver = e.version
        if e.dep_kind == "raw":
            src_vs = {b.version for b in src_n.output_bindings.values() if b.buffer == e.buffer}
            dst_vs = {b.version for b in dst_n.input_bindings.values() if b.buffer == e.buffer}
            common = src_vs & dst_vs
            if common:
                ver = min(common)
        new_edges.append(
            MegaEdge(
                edge_id=e.edge_id,
                src_node=e.src_node,
                dst_node=e.dst_node,
                kind=e.kind,
                buffer=e.buffer,
                version=ver,
                producer_tiles=e.producer_tiles,
                consumer_tiles=e.consumer_tiles,
                comm_op=e.comm_op,
                handoff_mode=e.handoff_mode,
                dep_kind=e.dep_kind,
            )
        )
        seen_edge_keys.add((e.src_node, e.dst_node, e.buffer, e.dep_kind))
        used_eids.add(e.edge_id)

    # Synthesize missing RAW/WAR edges for implicit buffer dependencies
    topo_pos = {nid: i for i, nid in enumerate(topo)}
    for u_nid in topo:
        u_n = replacement_nodes[u_nid]
        for v_nid in sorted(adj[u_nid], key=lambda x: topo_pos[x]):
            v_n = replacement_nodes[v_nid]
            for ub in u_n.output_bindings.values():
                for vb in v_n.input_bindings.values():
                    if ub.buffer == vb.buffer and ub.version == vb.version:
                        key = (u_nid, v_nid, ub.buffer, "raw")
                        if key not in seen_edge_keys:
                            eid = f"__ref_raw_{u_nid}_{v_nid}_{ub.buffer}_v{ub.version}"
                            while eid in used_eids:
                                eid += "_x"
                            used_eids.add(eid)
                            seen_edge_keys.add(key)
                            new_edges.append(
                                MegaEdge(eid, u_nid, v_nid, "tile_dep", ub.buffer, ub.version, dep_kind="raw")
                            )

    ref_graph = MegaGraph(
        name=f"{graph.name}_ref_all_bean",
        buffers=clean_buffers,
        nodes=new_nodes,
        edges=new_edges,
        dim_args=tuple(graph.dim_args),
        layer_loops=list(graph.layer_loops),
        param_table_loops=list(graph.param_table_loops),
        version=graph.version,
        metadata={**graph.metadata, "reference_all_bean_of": graph.name},
    )
    ref_graph.validate()
    return ref_graph


def _cublaslt_dtype_enum(dt: str) -> Tuple[str, str]:
    """Return `(cudaDataType, cublasComputeType_t)` C++ enumerators for `dt`."""
    d = dt.lower()
    if d in ("f16", "fp16", "half"):
        return "CUDA_R_16F", "CUBLAS_COMPUTE_32F"
    if d in ("bf16", "bfloat16"):
        return "CUDA_R_16BF", "CUBLAS_COMPUTE_32F"
    if d in ("f8e4m3", "fp8_e4m3"):
        return "CUDA_R_8F_E4M3", "CUBLAS_COMPUTE_32F"
    if d in ("f8e5m2", "fp8_e5m2"):
        return "CUDA_R_8F_E5M2", "CUBLAS_COMPUTE_32F"
    return "CUDA_R_32F", "CUBLAS_COMPUTE_32F"


def _cusparselt_dtype_enum(dtype_str: str) -> Tuple[str, str]:
    d = str(dtype_str).lower()
    if d in ("f16", "fp16"):
        return "CUDA_R_16F", "CUSPARSE_COMPUTE_32F"
    if d == "bf16":
        return "CUDA_R_16BF", "CUSPARSE_COMPUTE_32F"
    if d in ("i8", "int8"):
        return "CUDA_R_8I", "CUSPARSE_COMPUTE_32I"
    if d in ("f8e4m3", "fp8_e4m3"):
        return "CUDA_R_8F_E4M3", "CUSPARSE_COMPUTE_32F"
    return "CUDA_R_32F", "CUSPARSE_COMPUTE_32F"


def _emit_hybrid_host_harness_cpp(
    graph: MegaGraph,
    plan: MegaHybridExecutionPlan,
    segment_emits: Dict[str, MegaEmitResult],
    segment_graphs: Dict[str, MegaGraph],
) -> str:
    """Emit a standalone C++17 single-stream CUDA-Graph capture & replay host harness."""
    bmap = graph.buffer_map()
    arena_buf_set = set(plan.buffer_offsets.keys())
    caller_buffers = [b for b in graph.buffers if b.name not in arena_buf_set and b.alias_of is None]
    extern_nodes = [seg.extern_node for seg in plan.segments if seg.kind == "extern" and seg.extern_node is not None]
    has_cublaslt = any(en.extern_kind == "cublaslt_gemm" for en in extern_nodes)
    has_cusparselt = any(en.extern_kind == "cusparselt_matmul" for en in extern_nodes)
    has_cublaslt_fp8 = any(
        en.extern_kind == "cublaslt_gemm"
        and str(
            en.c_symbol_or_desc.get(
                "dtype",
                bmap[en.outputs[0]].dtype if (en.outputs and en.outputs[0] in bmap) else "f32",
            )
        ).lower()
        in ("f8e4m3", "fp8_e4m3", "f8e5m2", "fp8_e5m2")
        for en in extern_nodes
    )

    def _caller_param_decl(b: MegaBuffer) -> str:
        ct = _c_scalar_dtype(b.dtype)
        is_ro = not b.is_writable
        if b.is_layer_array or b.is_param_table:
            return f"const {ct}* const* {b.name}" if is_ro else f"{ct}* const* {b.name}"
        return f"const {ct}* {b.name}" if is_ro else f"{ct}* {b.name}"

    def _ptr_expr(bname: str, *, for_const: bool = False) -> str:
        b = bmap[bname]
        ct = _c_scalar_dtype(b.dtype)
        if bname in plan.buffer_offsets:
            off = int(plan.buffer_offsets[bname])
            q = "const " if for_const else ""
            return f"reinterpret_cast<{q}{ct}*>(__arena_base + {off}ULL)"
        return bname

    lines: List[str] = [
        f"// Auto-generated by Bean P3-10 Hybrid CUDA-Graph Host Harness Emitter",
        f"// Graph: {graph.name} | Alignment: {plan.alignment_bytes} B | Total Arena: {plan.total_arena_bytes} B",
        f"// Extern nodes (assumed ABI): {', '.join(plan.extern_node_names) or 'none'}",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <map>",
        "#include <mutex>",
        "#include <vector>",
        "#include <cuda_runtime.h>",
    ]
    if has_cublaslt:
        lines.append("#include <cublasLt.h>")
    if has_cusparselt:
        lines.append("#include <cusparseLt.h>")
    lines.extend([
        "",
        "#ifndef BEAN_MEGA_TELEMETRY_RECORD_DEFINED",
        "#define BEAN_MEGA_TELEMETRY_RECORD_DEFINED",
        "struct BeanMegaTelemetryRecord {",
        "  unsigned long long start_cycle;",
        "  unsigned long long end_cycle;",
        "  unsigned long long wait_cycles;",
        "  int task_id;",
        "  int node_idx;",
        "  int layer_idx;",
        "  int cta_id;",
        "};",
        "#endif",
        "",
    ])
    if has_cublaslt_fp8:
        lines.extend([
            f"static __device__ const float __bean_cublaslt_unit_scale_f32_{graph.name} = 1.0f;",
            f"static const float* __bean_cublaslt_get_unit_scale_ptr_{graph.name}() {{",
            "  static const float* cached = nullptr;",
            "  if (cached == nullptr) {",
            "    void* sym_ptr = nullptr;",
            f"    if (cudaGetSymbolAddress(&sym_ptr, __bean_cublaslt_unit_scale_f32_{graph.name}) == cudaSuccess) {{",
            "      cached = reinterpret_cast<const float*>(sym_ptr);",
            "    }",
            "  }",
            "  return cached;",
            "}",
            "",
        ])
    lines.append("// Forward declarations for fused Bean segment launchers")

    for seg in plan.segments:
        if seg.kind != "bean_segment":
            continue
        semit = segment_emits[seg.segment_id]
        sgraph = segment_graphs[seg.segment_id]
        sbmap = sgraph.buffer_map()
        sparams: List[str] = []
        for bname in semit.abi_buffer_order:
            sb = sbmap[bname]
            ct = _c_scalar_dtype(sb.dtype)
            is_ro = not sb.is_writable
            if sb.is_layer_array or sb.is_param_table:
                sparams.append(f"const {ct}* const* {bname}" if is_ro else f"{ct}* const* {bname}")
            else:
                sparams.append(f"const {ct}* {bname}" if is_ro else f"{ct}* {bname}")
        for d in semit.abi_dim_order:
            sparams.append(f"int {d}")
        sparams.extend([
            "unsigned int* __mega_counters",
            "unsigned int* __mega_work_cursors",
            "BeanMegaTelemetryRecord* __mega_telemetry",
            "int __mega_enable_telemetry",
            "int __mega_num_ctas",
            "void* __stream_ptr",
        ])
        lines.append(f'extern "C" int {semit.launcher_name}(')
        lines.append("    " + ",\n    ".join(sparams) + ");")

    # Forward declarations for external C ABI / CuTe / FlashAttention callbacks
    declared_ext_syms: Set[str] = set()
    for en in extern_nodes:
        if en.extern_kind in ("cublaslt_gemm", "cusparselt_matmul"):
            continue
        sym = str(en.c_symbol_or_desc.get("symbol", f"bean_extern_{en.name}"))
        if sym in declared_ext_syms:
            continue
        declared_ext_syms.add(sym)
        eparams: List[str] = []
        for ib in en.inputs:
            ct = _c_scalar_dtype(bmap[ib].dtype)
            eparams.append(f"const {ct}* in_{ib}")
        for ob in en.outputs:
            ct = _c_scalar_dtype(bmap[ob].dtype)
            eparams.append(f"{ct}* out_{ob}")
        eparams.extend(["void* workspace", "size_t workspace_bytes"])
        for d in graph.dim_args:
            eparams.append(f"int {d}")
        eparams.append("cudaStream_t stream")
        lines.append(f'extern "C" int {sym}(')
        lines.append("    " + ",\n    ".join(eparams) + ");")

    cache_key_struct = f"BeanHybridGraphKey_{graph.name}"
    cache_map_fn = f"bean_hybrid_graph_cache_{graph.name}"
    cache_mtx_fn = f"bean_hybrid_graph_mutex_{graph.name}"
    sp_plan_struct = f"BeanCusparseLtPlanEntry_{graph.name}"
    sp_cache_map_fn = f"bean_cusparselt_plan_cache_{graph.name}"
    lines.extend([
        "",
        f"struct {cache_key_struct} {{",
        "  std::vector<int> shapes;",
        "  std::vector<uintptr_t> ptrs;",
        f"  bool operator<(const {cache_key_struct}& o) const {{",
        "    if (shapes != o.shapes) return shapes < o.shapes;",
        "    return ptrs < o.ptrs;",
        "  }",
        "};",
        "",
        f"static std::mutex& {cache_mtx_fn}() {{",
        "  static std::mutex mtx;",
        "  return mtx;",
        "}",
        f"static std::map<{cache_key_struct}, cudaGraphExec_t>& {cache_map_fn}() {{",
        f"  static std::map<{cache_key_struct}, cudaGraphExec_t> cache;",
        "  return cache;",
        "}",
    ])
    if has_cusparselt:
        lines.extend([
            "",
            f"struct {sp_plan_struct} {{",
            "  std::vector<cusparseLtMatmulPlan_t> plans;",
            "  std::vector<void*> compressed_bufs;",
            "  std::vector<const void*> comp_ptrs;",
            "};",
            f"static std::map<{cache_key_struct}, {sp_plan_struct}>& {sp_cache_map_fn}() {{",
            f"  static std::map<{cache_key_struct}, {sp_plan_struct}> sp_cache;",
            "  return sp_cache;",
            "}",
        ])
    lines.extend([
        "",
        f'extern "C" void {graph.name}_destroy_graph_cache() {{',
        f"  std::lock_guard<std::mutex> lk({cache_mtx_fn}());",
        f"  auto& cache = {cache_map_fn}();",
        "  for (auto& kv : cache) {",
        "    if (kv.second != nullptr) cudaGraphExecDestroy(kv.second);",
        "  }",
        "  cache.clear();",
    ])
    if has_cusparselt:
        lines.extend([
            f"  auto& sp_cache = {sp_cache_map_fn}();",
            "  for (auto& kv : sp_cache) {",
            "    for (auto& __pl : kv.second.plans) {",
            "      cusparseLtMatmulPlanDestroy(&__pl);",
            "    }",
            "    for (void* __cb : kv.second.compressed_bufs) {",
            "      if (__cb != nullptr) cudaFree(__cb);",
            "    }",
            "  }",
            "  sp_cache.clear();",
        ])
    lines.extend([
        "}",
        "",
    ])

    # Build capture_and_launch signature
    h_params: List[str] = [_caller_param_decl(b) for b in caller_buffers]
    h_params.extend(["void* arena_ptr", "size_t arena_bytes"])
    for d in graph.dim_args:
        h_params.append(f"int {d}")
    if has_cublaslt:
        h_params.append("cublasLtHandle_t lt_handle")
    if has_cusparselt:
        h_params.append("cusparseLtHandle_t sp_handle")
    h_params.extend([
        "unsigned int* __mega_counters",
        "unsigned int* __mega_work_cursors",
        "BeanMegaTelemetryRecord* __mega_telemetry",
        "int __mega_enable_telemetry",
        "int __mega_num_ctas",
        "cudaStream_t stream",
    ])

    lines.append(f'extern "C" int {graph.name}_capture_and_launch(')
    lines.append("    " + ",\n    ".join(h_params) + ") {")
    lines.append(f"  const size_t required_arena_bytes = {int(plan.total_arena_bytes)}ULL;")
    lines.append("  if (arena_bytes < required_arena_bytes) return -101; // Arena buffer too small")
    lines.append("  if (required_arena_bytes > 0ULL) {")
    lines.append("    if (arena_ptr == nullptr) return -102; // Missing unified HBM arena pointer")
    lines.append("    if ((reinterpret_cast<uintptr_t>(arena_ptr) & 255ULL) != 0ULL) return -103; // Arena must be 256B aligned")
    lines.append("  }")
    if has_cublaslt:
        lines.append("  if (lt_handle == nullptr) return -104; // Missing cuBLASLt handle")

    shape_elems = list(graph.dim_args) + ["__mega_num_ctas", "__mega_enable_telemetry"]
    ptr_elems = [f"reinterpret_cast<uintptr_t>({b.name})" for b in caller_buffers] + [
        "reinterpret_cast<uintptr_t>(arena_ptr)",
        "reinterpret_cast<uintptr_t>(__mega_counters)",
        "reinterpret_cast<uintptr_t>(__mega_work_cursors)",
        "reinterpret_cast<uintptr_t>(__mega_telemetry)",
    ]
    if has_cublaslt:
        ptr_elems.append("reinterpret_cast<uintptr_t>(lt_handle)")

    lines.append(f"  {cache_key_struct} cache_key;")
    lines.append("  cache_key.shapes = {" + ", ".join(shape_elems) + "};")
    lines.append("  cache_key.ptrs = {" + ", ".join(ptr_elems) + "};")
    lines.append("")
    lines.append(f"  std::lock_guard<std::mutex> lk({cache_mtx_fn}());")
    lines.append(f"  auto& cache = {cache_map_fn}();")
    lines.append("  auto it = cache.find(cache_key);")
    lines.append("  if (it != cache.end()) {")
    lines.append("    cudaError_t launch_err = cudaGraphLaunch(it->second, stream);")
    lines.append("    return (launch_err == cudaSuccess) ? 0 : static_cast<int>(launch_err);")
    lines.append("  }")
    lines.append("")
    lines.append("  unsigned char* __arena_base = reinterpret_cast<unsigned char*>(arena_ptr);")
    lines.append("  (void)__arena_base;")

    # Pre-capture cuSPARSELt plan creation, workspace verification, and 2:4 compression
    cusparselt_seg_index: Dict[int, int] = {}
    if has_cusparselt:
        sp_nodes: List[Tuple[int, Any]] = []
        for seg_i, seg in enumerate(plan.segments):
            if seg.kind != "bean_segment" and seg.extern_node is not None and seg.extern_node.extern_kind == "cusparselt_matmul":
                cusparselt_seg_index[seg_i] = len(sp_nodes)
                sp_nodes.append((seg_i, seg.extern_node))
        lines.extend([
            "",
            f"  // Pre-capture cuSPARSELt plan setup, workspace verification & 2:4 compression ({len(sp_nodes)} op(s))",
            f"  auto& __sp_cache = {sp_cache_map_fn}();",
            f"  {sp_plan_struct} __sp_entry_build;",
            f"  __sp_entry_build.plans.reserve({len(sp_nodes)}u);",
            f"  __sp_entry_build.comp_ptrs.reserve({len(sp_nodes)}u);",
            "  auto __cleanup_sp_build = [&]() {",
            "    for (auto& __pl : __sp_entry_build.plans) { cusparseLtMatmulPlanDestroy(&__pl); }",
            "    for (void* __cb : __sp_entry_build.compressed_bufs) { if (__cb != nullptr) cudaFree(__cb); }",
            "    __sp_entry_build.plans.clear();",
            "    __sp_entry_build.compressed_bufs.clear();",
            "    __sp_entry_build.comp_ptrs.clear();",
            "  };",
        ])
        for sp_idx, (_seg_i, en) in enumerate(sp_nodes):
            desc = en.c_symbol_or_desc
            ws_bytes = int(en.workspace_bytes)
            in_a = en.inputs[0] if len(en.inputs) >= 1 else ""
            in_b = en.inputs[1] if len(en.inputs) >= 2 else in_a
            out_d = en.outputs[0] if len(en.outputs) >= 1 else ""
            m_expr = str(desc.get("M", "M"))
            n_expr = str(desc.get("N", "N"))
            k_expr = str(desc.get("K", "K"))
            dtype_str = str(desc.get("dtype", bmap[out_d].dtype if out_d in bmap else "f16"))
            trans_a = str(desc.get("transA", "N")).upper()
            trans_b = str(desc.get("transB", "N")).upper()
            op_a = "CUSPARSE_OPERATION_TRANSPOSE" if trans_a in ("T", "TRANS", "1", "TRUE") else "CUSPARSE_OPERATION_NON_TRANSPOSE"
            op_b = "CUSPARSE_OPERATION_TRANSPOSE" if trans_b in ("T", "TRANS", "1", "TRUE") else "CUSPARSE_OPERATION_NON_TRANSPOSE"
            sparse_operand = str(desc.get("sparse_operand", "A")).upper()
            precompressed = bool(desc.get("precompressed", False))
            cuda_dt, comp_dt = _cusparselt_dtype_enum(dtype_str)
            align_val = int(desc.get("alignment", 16))
            init_a_fn = "cusparseLtStructuredDescriptorInit" if sparse_operand != "B" else "cusparseLtDenseDescriptorInit"
            init_b_fn = "cusparseLtStructuredDescriptorInit" if sparse_operand == "B" else "cusparseLtDenseDescriptorInit"
            init_a_extra = ", CUSPARSELT_SPARSITY_50_PERCENT" if sparse_operand != "B" else ""
            init_b_extra = ", CUSPARSELT_SPARSITY_50_PERCENT" if sparse_operand == "B" else ""
            sparse_ptr_expr = _ptr_expr(in_b if sparse_operand == "B" else in_a, for_const=True)
            lines.extend([
                f"  // Pre-capture cuSPARSELt plan[{sp_idx}] for extern node {en.name} (precompressed={precompressed})",
                "  {",
                f"    const int64_t __sp_M = static_cast<int64_t>({m_expr});",
                f"    const int64_t __sp_N = static_cast<int64_t>({n_expr});",
                f"    const int64_t __sp_K = static_cast<int64_t>({k_expr});",
                f"    const cusparseOperation_t __sp_opA = {op_a};",
                f"    const cusparseOperation_t __sp_opB = {op_b};",
                "    const int64_t __sp_rowsA = (__sp_opA == CUSPARSE_OPERATION_NON_TRANSPOSE) ? __sp_M : __sp_K;",
                "    const int64_t __sp_colsA = (__sp_opA == CUSPARSE_OPERATION_NON_TRANSPOSE) ? __sp_K : __sp_M;",
                "    const int64_t __sp_rowsB = (__sp_opB == CUSPARSE_OPERATION_NON_TRANSPOSE) ? __sp_K : __sp_N;",
                "    const int64_t __sp_colsB = (__sp_opB == CUSPARSE_OPERATION_NON_TRANSPOSE) ? __sp_N : __sp_K;",
                "    cusparseLtMatDescriptor_t __matA{}, __matB{}, __matC{}, __matD{};",
                "    cusparseLtMatmulDescriptor_t __mm_desc{};",
                "    cusparseLtMatmulAlgSelection_t __alg_sel{};",
                "    cusparseLtMatmulPlan_t __sp_plan{};",
                "    bool __initA = false, __initB = false, __initC = false, __initD = false, __initPlan = false;",
                f"    cusparseStatus_t __sp_st = {init_a_fn}(&sp_handle, &__matA, __sp_rowsA, __sp_colsA, __sp_colsA, {align_val}u, {cuda_dt}, CUSPARSE_ORDER_ROW{init_a_extra});",
                "    if (__sp_st == CUSPARSE_STATUS_SUCCESS) { __initA = true; }",
                f"    if (__sp_st == CUSPARSE_STATUS_SUCCESS) {{ __sp_st = {init_b_fn}(&sp_handle, &__matB, __sp_rowsB, __sp_colsB, __sp_colsB, {align_val}u, {cuda_dt}, CUSPARSE_ORDER_ROW{init_b_extra}); if (__sp_st == CUSPARSE_STATUS_SUCCESS) __initB = true; }}",
                f"    if (__sp_st == CUSPARSE_STATUS_SUCCESS) {{ __sp_st = cusparseLtDenseDescriptorInit(&sp_handle, &__matC, __sp_M, __sp_N, __sp_N, {align_val}u, {cuda_dt}, CUSPARSE_ORDER_ROW); if (__sp_st == CUSPARSE_STATUS_SUCCESS) __initC = true; }}",
                f"    if (__sp_st == CUSPARSE_STATUS_SUCCESS) {{ __sp_st = cusparseLtDenseDescriptorInit(&sp_handle, &__matD, __sp_M, __sp_N, __sp_N, {align_val}u, {cuda_dt}, CUSPARSE_ORDER_ROW); if (__sp_st == CUSPARSE_STATUS_SUCCESS) __initD = true; }}",
                f"    if (__sp_st == CUSPARSE_STATUS_SUCCESS) __sp_st = cusparseLtMatmulDescriptorInit(&sp_handle, &__mm_desc, __sp_opA, __sp_opB, &__matA, &__matB, &__matC, &__matD, {comp_dt});",
                "    if (__sp_st == CUSPARSE_STATUS_SUCCESS) __sp_st = cusparseLtMatmulAlgSelectionInit(&sp_handle, &__alg_sel, &__mm_desc, CUSPARSELT_MATMUL_ALG_DEFAULT);",
                "    if (__sp_st == CUSPARSE_STATUS_SUCCESS) { __sp_st = cusparseLtMatmulPlanInit(&sp_handle, &__sp_plan, &__mm_desc, &__alg_sel); if (__sp_st == CUSPARSE_STATUS_SUCCESS) __initPlan = true; }",
                "    if (__initD) cusparseLtMatDescriptorDestroy(&__matD);",
                "    if (__initC) cusparseLtMatDescriptorDestroy(&__matC);",
                "    if (__initB) cusparseLtMatDescriptorDestroy(&__matB);",
                "    if (__initA) cusparseLtMatDescriptorDestroy(&__matA);",
                "    if (__sp_st != CUSPARSE_STATUS_SUCCESS) {",
                "      if (__initPlan) cusparseLtMatmulPlanDestroy(&__sp_plan);",
                "      __cleanup_sp_build();",
                "      return -300 - static_cast<int>(__sp_st);",
                "    }",
                "    size_t __req_ws = 0;",
                "    __sp_st = cusparseLtMatmulGetWorkspace(&sp_handle, &__sp_plan, &__req_ws);",
                "    if (__sp_st != CUSPARSE_STATUS_SUCCESS) {",
                "      cusparseLtMatmulPlanDestroy(&__sp_plan);",
                "      __cleanup_sp_build();",
                "      return -300 - static_cast<int>(__sp_st);",
                "    }",
                f"    if (__req_ws > {ws_bytes}ULL) {{",
                "      cusparseLtMatmulPlanDestroy(&__sp_plan);",
                "      __cleanup_sp_build();",
                "      return -305;",
                "    }",
            ])
            if not precompressed:
                lines.extend([
                    "    size_t __comp_bytes = 0, __comp_buf_bytes = 0;",
                    "    __sp_st = cusparseLtSpMMACompressedSize(&sp_handle, &__sp_plan, &__comp_bytes, &__comp_buf_bytes);",
                    "    if (__sp_st != CUSPARSE_STATUS_SUCCESS) {",
                    "      cusparseLtMatmulPlanDestroy(&__sp_plan);",
                    "      __cleanup_sp_build();",
                    "      return -300 - static_cast<int>(__sp_st);",
                    "    }",
                    "    void* __comp_dev = nullptr;",
                    "    void* __comp_tmp = nullptr;",
                    "    cudaError_t __cm_err = cudaMalloc(&__comp_dev, (__comp_bytes > 0ULL) ? __comp_bytes : 1ULL);",
                    "    if (__cm_err != cudaSuccess) {",
                    "      cusparseLtMatmulPlanDestroy(&__sp_plan);",
                    "      __cleanup_sp_build();",
                    "      return -306;",
                    "    }",
                    "    if (__comp_buf_bytes > 0ULL) {",
                    "      __cm_err = cudaMalloc(&__comp_tmp, __comp_buf_bytes);",
                    "      if (__cm_err != cudaSuccess) {",
                    "        cudaFree(__comp_dev);",
                    "        cusparseLtMatmulPlanDestroy(&__sp_plan);",
                    "        __cleanup_sp_build();",
                    "        return -306;",
                    "      }",
                    "    }",
                    "    __sp_st = cusparseLtSpMMACompress(",
                    "        &sp_handle, &__sp_plan,",
                    f"        reinterpret_cast<const void*>({sparse_ptr_expr}),",
                    "        __comp_dev, __comp_tmp, stream);",
                    "    cudaError_t __sync_err = cudaStreamSynchronize(stream);",
                    "    if (__comp_tmp != nullptr) cudaFree(__comp_tmp);",
                    "    if (__sp_st != CUSPARSE_STATUS_SUCCESS) {",
                    "      cudaFree(__comp_dev);",
                    "      cusparseLtMatmulPlanDestroy(&__sp_plan);",
                    "      __cleanup_sp_build();",
                    "      return -300 - static_cast<int>(__sp_st);",
                    "    }",
                    "    if (__sync_err != cudaSuccess) {",
                    "      cudaFree(__comp_dev);",
                    "      cusparseLtMatmulPlanDestroy(&__sp_plan);",
                    "      __cleanup_sp_build();",
                    "      return static_cast<int>(__sync_err);",
                    "    }",
                    "    __sp_entry_build.plans.push_back(__sp_plan);",
                    "    __sp_entry_build.compressed_bufs.push_back(__comp_dev);",
                    "    __sp_entry_build.comp_ptrs.push_back(reinterpret_cast<const void*>(__comp_dev));",
                ])
            else:
                lines.extend([
                    "    __sp_entry_build.plans.push_back(__sp_plan);",
                    f"    __sp_entry_build.comp_ptrs.push_back(reinterpret_cast<const void*>({sparse_ptr_expr}));",
                ])
            lines.append("  }")
        lines.extend([
            "  auto& __sp_entry = __sp_cache[cache_key];",
            "  __sp_entry = std::move(__sp_entry_build);",
            "  auto __rollback_sp_entry = [&]() {",
            "    auto __sp_it = __sp_cache.find(cache_key);",
            "    if (__sp_it != __sp_cache.end()) {",
            "      for (auto& __pl : __sp_it->second.plans) { cusparseLtMatmulPlanDestroy(&__pl); }",
            "      for (void* __cb : __sp_it->second.compressed_bufs) { if (__cb != nullptr) cudaFree(__cb); }",
            "      __sp_cache.erase(__sp_it);",
            "    }",
            "  };",
        ])

    lines.append("")
    lines.append("  cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);")
    if has_cusparselt:
        lines.append("  if (err != cudaSuccess) { __rollback_sp_entry(); return static_cast<int>(err); }")
    else:
        lines.append("  if (err != cudaSuccess) return static_cast<int>(err);")
    lines.append("")

    for seg_i, seg in enumerate(plan.segments):
        if seg.kind == "bean_segment":
            semit = segment_emits[seg.segment_id]
            sgraph = segment_graphs[seg.segment_id]
            sbmap = sgraph.buffer_map()
            call_args: List[str] = []
            for bname in semit.abi_buffer_order:
                is_ro = not sbmap[bname].is_writable
                call_args.append(_ptr_expr(bname, for_const=is_ro))
            call_args.extend(list(semit.abi_dim_order))
            call_args.extend([
                "__mega_counters",
                "__mega_work_cursors",
                "__mega_telemetry",
                "__mega_enable_telemetry",
                "__mega_num_ctas",
                "reinterpret_cast<void*>(stream)",
            ])
            lines.append(f"  // Step {seg_i}: Bean segment {seg.segment_id} ({', '.join(seg.node_ids)})")
            lines.append("  {")
            lines.append(f"    int __rc = {semit.launcher_name}(")
            lines.append("        " + ", ".join(call_args) + ");")
            lines.append("    if (__rc != 0) {")
            lines.append("      cudaGraph_t __abort_g = nullptr;")
            lines.append("      cudaStreamEndCapture(stream, &__abort_g);")
            lines.append("      if (__abort_g != nullptr) cudaGraphDestroy(__abort_g);")
            if has_cusparselt:
                lines.append("      __rollback_sp_entry();")
            lines.append("      return __rc;")
            lines.append("    }")
            lines.append("  }")
        else:
            assert seg.extern_node is not None
            en = seg.extern_node
            ws_bytes = int(en.workspace_bytes)
            if ws_bytes > 0 and seg.workspace_offset is not None:
                ws_expr = f"reinterpret_cast<void*>(__arena_base + {int(seg.workspace_offset)}ULL)"
            else:
                ws_expr = "nullptr"
            lines.append(
                f"  // Step {seg_i}: Extern barrier {en.name} (kind={en.extern_kind}, workspace={ws_bytes} B)"
            )
            lines.append("  {")
            lines.append(f"    void* __ws_ptr = {ws_expr};")
            if en.extern_kind == "cublaslt_gemm":
                desc = en.c_symbol_or_desc
                in_a = en.inputs[0] if len(en.inputs) >= 1 else ""
                in_b = en.inputs[1] if len(en.inputs) >= 2 else in_a
                out_d = en.outputs[0] if len(en.outputs) >= 1 else ""
                in_c = en.inputs[2] if len(en.inputs) >= 3 else out_d
                m_expr = str(desc.get("M", "M"))
                n_expr = str(desc.get("N", "N"))
                k_expr = str(desc.get("K", "K"))
                dtype_str = str(desc.get("dtype", bmap[out_d].dtype if out_d in bmap else "f32"))
                is_fp8 = dtype_str.lower() in ("f8e4m3", "fp8_e4m3", "f8e5m2", "fp8_e5m2")
                # cuBLASLt FP8 requires TN layout (col-major opA=T, opB=N => row-major transB=T, transA=N)
                trans_a = str(desc.get("transA", "N")).upper()
                trans_b = str(desc.get("transB", "T" if is_fp8 else "N")).upper()
                op_a = "CUBLAS_OP_T" if trans_a in ("T", "TRANS", "1", "TRUE") else "CUBLAS_OP_N"
                op_b = "CUBLAS_OP_T" if trans_b in ("T", "TRANS", "1", "TRUE") else "CUBLAS_OP_N"
                cuda_dt, comp_dt = _cublaslt_dtype_enum(dtype_str)
                alpha_val = float(desc.get("alpha", 1.0))
                beta_val = float(desc.get("beta", 0.0))
                # Row-major C[M,N] = A[M,K] @ B[K,N] mapped to column-major cuBLASLt: C^T[N,M] = B^T[N,K] @ A^T[K,M]
                lines.extend([
                    f"    const float __alpha = {alpha_val!r}f;",
                    f"    const float __beta = {beta_val!r}f;",
                    "    cublasLtMatmulDesc_t __op_desc = nullptr;",
                    "    cublasLtMatrixLayout_t __a_desc = nullptr, __b_desc = nullptr, __c_desc = nullptr, __d_desc = nullptr;",
                    "    cublasLtMatmulPreference_t __pref = nullptr;",
                    "    cublasLtMatmulHeuristicResult_t __heur{};",
                    "    int __ret_algos = 0;",
                    f"    const size_t __max_ws = {ws_bytes}ULL;",
                    f"    cublasStatus_t __st = cublasLtMatmulDescCreate(&__op_desc, {comp_dt}, CUDA_R_32F);",
                    f"    cublasOperation_t __opA = {op_b};",
                    f"    cublasOperation_t __opB = {op_a};",
                    "    if (__st == CUBLAS_STATUS_SUCCESS) __st = cublasLtMatmulDescSetAttribute(__op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &__opA, sizeof(__opA));",
                    "    if (__st == CUBLAS_STATUS_SUCCESS) __st = cublasLtMatmulDescSetAttribute(__op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &__opB, sizeof(__opB));",
                ])
                if is_fp8:
                    # Note: cuBLASLt operand A is row-major B (`in_b`) and operand B is row-major A (`in_a`).
                    a_scale_buf = desc.get("b_scale_buf") or desc.get("a_scale_buf")
                    b_scale_buf = desc.get("a_scale_buf") or desc.get("b_scale_buf")
                    a_scale_expr = (
                        _ptr_expr(str(a_scale_buf), for_const=True)
                        if (a_scale_buf and str(a_scale_buf) in bmap)
                        else f"__bean_cublaslt_get_unit_scale_ptr_{graph.name}()"
                    )
                    b_scale_expr = (
                        _ptr_expr(str(b_scale_buf), for_const=True)
                        if (b_scale_buf and str(b_scale_buf) in bmap)
                        else f"__bean_cublaslt_get_unit_scale_ptr_{graph.name}()"
                    )
                    lines.extend([
                        f"    const void* __a_scale_ptr = reinterpret_cast<const void*>({a_scale_expr});",
                        f"    const void* __b_scale_ptr = reinterpret_cast<const void*>({b_scale_expr});",
                        "    if (__st == CUBLAS_STATUS_SUCCESS && __a_scale_ptr != nullptr) __st = cublasLtMatmulDescSetAttribute(__op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &__a_scale_ptr, sizeof(__a_scale_ptr));",
                        "    if (__st == CUBLAS_STATUS_SUCCESS && __b_scale_ptr != nullptr) __st = cublasLtMatmulDescSetAttribute(__op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &__b_scale_ptr, sizeof(__b_scale_ptr));",
                    ])
                lines.extend([
                    f"    const uint64_t __M = static_cast<uint64_t>({m_expr});",
                    f"    const uint64_t __N = static_cast<uint64_t>({n_expr});",
                    f"    const uint64_t __K = static_cast<uint64_t>({k_expr});",
                    f"    if (__st == CUBLAS_STATUS_SUCCESS) __st = cublasLtMatrixLayoutCreate(&__a_desc, {cuda_dt}, (__opA == CUBLAS_OP_N) ? __N : __K, (__opA == CUBLAS_OP_N) ? __K : __N, static_cast<int64_t>((__opA == CUBLAS_OP_N) ? __N : __K));",
                    f"    if (__st == CUBLAS_STATUS_SUCCESS) __st = cublasLtMatrixLayoutCreate(&__b_desc, {cuda_dt}, (__opB == CUBLAS_OP_N) ? __K : __M, (__opB == CUBLAS_OP_N) ? __M : __K, static_cast<int64_t>((__opB == CUBLAS_OP_N) ? __K : __M));",
                    f"    if (__st == CUBLAS_STATUS_SUCCESS) __st = cublasLtMatrixLayoutCreate(&__c_desc, {cuda_dt}, __N, __M, static_cast<int64_t>(__N));",
                    f"    if (__st == CUBLAS_STATUS_SUCCESS) __st = cublasLtMatrixLayoutCreate(&__d_desc, {cuda_dt}, __N, __M, static_cast<int64_t>(__N));",
                    "    if (__st == CUBLAS_STATUS_SUCCESS) __st = cublasLtMatmulPreferenceCreate(&__pref);",
                    "    if (__st == CUBLAS_STATUS_SUCCESS) __st = cublasLtMatmulPreferenceSetAttribute(__pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &__max_ws, sizeof(__max_ws));",
                    "    if (__st == CUBLAS_STATUS_SUCCESS) __st = cublasLtMatmulAlgoGetHeuristic(lt_handle, __op_desc, __a_desc, __b_desc, __c_desc, __d_desc, __pref, 1, &__heur, &__ret_algos);",
                    "    if (__pref) { cublasLtMatmulPreferenceDestroy(__pref); __pref = nullptr; }",
                ])
                if is_fp8:
                    lines.extend([
                        "    if (__st == CUBLAS_STATUS_SUCCESS && __ret_algos == 0) {",
                        "      __st = CUBLAS_STATUS_NOT_SUPPORTED;",
                        "    }",
                    ])
                lines.extend([
                    "    if (__st == CUBLAS_STATUS_SUCCESS) {",
                    "      __st = cublasLtMatmul(",
                    "          lt_handle, __op_desc, &__alpha,",
                    f"          {_ptr_expr(in_b, for_const=True)}, __a_desc,",
                    f"          {_ptr_expr(in_a, for_const=True)}, __b_desc,",
                    "          &__beta,",
                    f"          {_ptr_expr(in_c, for_const=False)}, __c_desc,",
                    f"          {_ptr_expr(out_d, for_const=False)}, __d_desc,",
                    f"          (__ret_algos > 0 ? &__heur.algo : nullptr), __ws_ptr, {ws_bytes}ULL, stream);",
                    "    }",
                    "    if (__d_desc) cublasLtMatrixLayoutDestroy(__d_desc);",
                    "    if (__c_desc) cublasLtMatrixLayoutDestroy(__c_desc);",
                    "    if (__b_desc) cublasLtMatrixLayoutDestroy(__b_desc);",
                    "    if (__a_desc) cublasLtMatrixLayoutDestroy(__a_desc);",
                    "    if (__op_desc) cublasLtMatmulDescDestroy(__op_desc);",
                    "    if (__st != CUBLAS_STATUS_SUCCESS) {",
                    "      cudaGraph_t __abort_g = nullptr;",
                    "      cudaStreamEndCapture(stream, &__abort_g);",
                    "      if (__abort_g != nullptr) cudaGraphDestroy(__abort_g);",
                ])
                if has_cusparselt:
                    lines.append("      __rollback_sp_entry();")
                lines.extend([
                    "      return -200 - static_cast<int>(__st);",
                    "    }",
                ])
            elif en.extern_kind == "cusparselt_matmul":
                desc = en.c_symbol_or_desc
                sp_idx = cusparselt_seg_index[seg_i]
                in_a = en.inputs[0] if len(en.inputs) >= 1 else ""
                in_b = en.inputs[1] if len(en.inputs) >= 2 else in_a
                out_d = en.outputs[0] if len(en.outputs) >= 1 else ""
                in_c = en.inputs[2] if len(en.inputs) >= 3 else out_d
                sparse_operand = str(desc.get("sparse_operand", "A")).upper()
                alpha_val = float(desc.get("alpha", 1.0))
                beta_val = float(desc.get("beta", 0.0))
                a_call_ptr = (
                    f"__sp_entry.comp_ptrs[{sp_idx}]"
                    if sparse_operand != "B"
                    else _ptr_expr(in_a, for_const=True)
                )
                b_call_ptr = (
                    f"__sp_entry.comp_ptrs[{sp_idx}]"
                    if sparse_operand == "B"
                    else _ptr_expr(in_b, for_const=True)
                )
                lines.extend([
                    f"    const float __sp_alpha = {alpha_val!r}f;",
                    f"    const float __sp_beta = {beta_val!r}f;",
                    "    cusparseStatus_t __sp_st = cusparseLtMatmul(",
                    f"        &sp_handle, &__sp_entry.plans[{sp_idx}], &__sp_alpha,",
                    f"        {a_call_ptr},",
                    f"        {b_call_ptr},",
                    "        &__sp_beta,",
                    f"        {_ptr_expr(in_c, for_const=True)},",
                    f"        {_ptr_expr(out_d, for_const=False)},",
                    "        __ws_ptr, &stream, 1);",
                    "    if (__sp_st != CUSPARSE_STATUS_SUCCESS) {",
                    "      cudaGraph_t __abort_g = nullptr;",
                    "      cudaStreamEndCapture(stream, &__abort_g);",
                    "      if (__abort_g != nullptr) cudaGraphDestroy(__abort_g);",
                    "      __rollback_sp_entry();",
                    "      return -300 - static_cast<int>(__sp_st);",
                    "    }",
                ])
            else:
                sym = str(en.c_symbol_or_desc.get("symbol", f"bean_extern_{en.name}"))
                ext_args: List[str] = (
                    [_ptr_expr(ib, for_const=True) for ib in en.inputs]
                    + [_ptr_expr(ob, for_const=False) for ob in en.outputs]
                    + ["__ws_ptr", f"{ws_bytes}ULL"]
                    + list(graph.dim_args)
                    + ["stream"]
                )
                lines.extend([
                    f"    int __rc = {sym}(" + ", ".join(ext_args) + ");",
                    "    if (__rc != 0) {",
                    "      cudaGraph_t __abort_g = nullptr;",
                    "      cudaStreamEndCapture(stream, &__abort_g);",
                    "      if (__abort_g != nullptr) cudaGraphDestroy(__abort_g);",
                ])
                if has_cusparselt:
                    lines.append("      __rollback_sp_entry();")
                lines.extend([
                    "      return __rc;",
                    "    }",
                ])
            lines.append("  }")

    lines.extend([
        "",
        "  cudaGraph_t captured_graph = nullptr;",
        "  err = cudaStreamEndCapture(stream, &captured_graph);",
    ])
    if has_cusparselt:
        lines.append("  if (err != cudaSuccess) { __rollback_sp_entry(); return static_cast<int>(err); }")
    else:
        lines.append("  if (err != cudaSuccess) return static_cast<int>(err);")
    lines.extend([
        "  cudaGraphExec_t graph_exec = nullptr;",
        "  err = cudaGraphInstantiate(&graph_exec, captured_graph, nullptr, nullptr, 0);",
        "  cudaGraphDestroy(captured_graph);",
    ])
    if has_cusparselt:
        lines.append("  if (err != cudaSuccess) { __rollback_sp_entry(); return static_cast<int>(err); }")
    else:
        lines.append("  if (err != cudaSuccess) return static_cast<int>(err);")
    lines.extend([
        "  cache[cache_key] = graph_exec;",
        "  err = cudaGraphLaunch(graph_exec, stream);",
        "  return (err == cudaSuccess) ? 0 : static_cast<int>(err);",
        "}",
        "",
    ])
    return "\n".join(lines)


def _strip_segment_for_combined_tu(seg_cu: str) -> str:
    """Strip top-level `#include`s and global `BeanMegaTelemetryRecord` struct for safe namespace wrapping."""
    out_lines: List[str] = []
    skip_telemetry = False
    for line in seg_cu.splitlines():
        st = line.strip()
        if st.startswith("#include "):
            continue
        if st == "struct BeanMegaTelemetryRecord {":
            skip_telemetry = True
            continue
        if skip_telemetry:
            if st == "};":
                skip_telemetry = False
            continue
        out_lines.append(line)
    return "\n".join(out_lines)


def emit_mega_hybrid_cuda(
    graph: MegaGraph,
    dims: Dict[str, int],
    envelope: Optional[Any] = None,
    *,
    plan: Optional[MegaHybridExecutionPlan] = None,
    reference_all_bean: bool = False,
) -> MegaHybridEmitResult:
    """Emit fused Bean micro-megakernel CUDA segments + C++17 CUDA-Graph capture/replay host harness.

    When `reference_all_bean=True`, also lowers and emits an equivalent pure-Bean reference
    megakernel replacing every `MegaExternNode` with its `fallback_bean_spec`.
    """
    from bean_emit import cuda_device_helpers_header
    from bean_sched import MegaEnvelope

    eff_plan = plan if plan is not None else plan_mega_hybrid_graph(graph, dims, envelope=envelope)
    eff_env = envelope if envelope is not None else MegaEnvelope.for_arch("sm_86")
    arch = str(getattr(eff_env, "arch", "sm_86") or "sm_86")

    segment_cu_sources: Dict[str, str] = {}
    segment_graphs: Dict[str, MegaGraph] = {}
    segment_emits: Dict[str, MegaEmitResult] = {}

    for seg in eff_plan.segments:
        if seg.kind != "bean_segment":
            continue
        sgraph = build_segment_subgraph(graph, seg)
        semit = emit_mega_cuda(
            sgraph,
            dims,
            envelope=eff_env,
            scheduling_mode="static",
            arch=arch,
            allow_fallback=True,
        )
        segment_graphs[seg.segment_id] = sgraph
        segment_emits[seg.segment_id] = semit
        segment_cu_sources[seg.segment_id] = semit.cu_source

    host_harness_cpp = _emit_hybrid_host_harness_cpp(
        graph, eff_plan, segment_emits, segment_graphs
    )

    # Combine shared headers + namespace-isolated segments + host harness into one clean `.cu` unit
    has_cublaslt = any(
        seg.extern_node is not None and seg.extern_node.extern_kind == "cublaslt_gemm"
        for seg in eff_plan.segments
        if seg.kind == "extern"
    )
    has_cusparselt = any(
        seg.extern_node is not None and seg.extern_node.extern_kind == "cusparselt_matmul"
        for seg in eff_plan.segments
        if seg.kind == "extern"
    )
    comb_parts: List[str] = [
        f"// Auto-generated by Bean P3-10 Hybrid MegaGraph CUDA Emitter ({graph.name})",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <stdint.h>",
        "#include <map>",
        "#include <mutex>",
        "#include <vector>",
        "#include <cuda_runtime.h>",
    ]
    if has_cublaslt:
        comb_parts.append("#include <cublasLt.h>")
    if has_cusparselt:
        comb_parts.append("#include <cusparseLt.h>")
    comb_parts.extend([
        "",
        cuda_device_helpers_header(),
        "",
        "#ifndef BEAN_MEGA_TELEMETRY_RECORD_DEFINED",
        "#define BEAN_MEGA_TELEMETRY_RECORD_DEFINED",
        "struct BeanMegaTelemetryRecord {",
        "  unsigned long long start_cycle;",
        "  unsigned long long end_cycle;",
        "  unsigned long long wait_cycles;",
        "  int task_id;",
        "  int node_idx;",
        "  int layer_idx;",
        "  int cta_id;",
        "};",
        "#endif",
        "",
    ])
    for idx_s, seg in enumerate(eff_plan.segments):
        if seg.kind != "bean_segment":
            continue
        body_cu = _strip_segment_for_combined_tu(segment_cu_sources[seg.segment_id])
        comb_parts.append(f"namespace bean_hybrid_seg_ns_{idx_s} {{")
        comb_parts.append(body_cu)
        comb_parts.append(f"}} // namespace bean_hybrid_seg_ns_{idx_s}")
        comb_parts.append("")
    # Append host harness (with its redundant #includes stripped since already included at top)
    harness_body = "\n".join(
        ln for ln in host_harness_cpp.splitlines() if not ln.strip().startswith("#include ")
    )
    comb_parts.append(harness_body)
    combined_cu_source = "\n".join(comb_parts)

    ref_graph: Optional[MegaGraph] = None
    ref_cu: Optional[str] = None
    if reference_all_bean:
        ref_graph = build_reference_all_bean_graph(graph, dims)
        ref_emit = emit_mega_cuda(
            ref_graph,
            dims,
            envelope=eff_env,
            scheduling_mode="static",
            arch=arch,
            allow_fallback=True,
        )
        ref_cu = ref_emit.cu_source

    extern_assumed = tuple(e.name for e in graph.all_extern_nodes())
    arena_buf_set = set(eff_plan.buffer_offsets.keys())
    caller_buf_meta = tuple(
        (b.name, _c_scalar_dtype(b.dtype), (not b.is_writable), bool(b.is_layer_array or b.is_param_table))
        for b in graph.buffers
        if b.name not in arena_buf_set and b.alias_of is None
    )
    return MegaHybridEmitResult(
        graph_name=graph.name,
        plan=eff_plan,
        segment_cu_sources=segment_cu_sources,
        host_harness_cpp=host_harness_cpp,
        combined_cu_source=combined_cu_source,
        extern_nodes_assumed_abi=extern_assumed,
        reference_all_bean_graph=ref_graph,
        reference_all_bean_cu=ref_cu,
        segment_graphs=segment_graphs,
        segment_emit_results=segment_emits,
        caller_buffers=caller_buf_meta,
        dim_args=tuple(graph.dim_args),
        has_cublaslt=has_cublaslt,
        has_cusparselt=has_cusparselt,
    )


def execute_mega_hybrid_reference_cpu(
    graph: MegaGraph,
    inputs: Dict[str, Any],
    dims: Dict[str, int],
) -> Dict[str, Any]:
    """Execute all Bean nodes and `MegaExternNode.fallback_bean_spec`s in deterministic
    topological order on CPU via `bean_interp.interpret_bean` for exact differential validation.
    """
    from bean_interp import interpret_bean

    topo, _adj, _preds, _decl = build_hybrid_dependency_dag(graph)
    nmap = graph.node_map()
    bmap = graph.buffer_map()

    # Initialize buffer store from caller-supplied inputs
    env_bufs: Dict[str, Any] = {}
    layer_array_inputs: Dict[str, List[List[Any]]] = {}
    for bname, val in inputs.items():
        if bname in bmap and bmap[bname].is_layer_array:
            layer_array_inputs[bname] = [_flatten_buffer_values(layer_v) for layer_v in val]
        else:
            env_bufs[bname] = _flatten_buffer_values(val)

    def _exec_single_node(nid: str, layer_idx: Optional[int] = None) -> None:
        node = nmap[nid]
        if isinstance(node, MegaNode):
            prog = _load_node_program(node)
            tp = typecheck_program(prog)
            node_dims: Dict[str, int] = {k: int(v) for k, v in dims.items()}
            for k_d, v_d in node.dim_bindings.items():
                node_dims[k_d] = _eval_dim_val(v_d, dims)
            node_in: Dict[str, Any] = {}
            for pname, bind in node.input_bindings.items():
                if bind.buffer in layer_array_inputs and layer_idx is not None:
                    node_in[pname] = list(layer_array_inputs[bind.buffer][layer_idx])
                else:
                    if bind.buffer not in env_bufs:
                        raise MegaIRValidationError(
                            f"Reference CPU execution missing input buffer {bind.buffer!r} for node {nid!r}",
                            node_id=nid,
                        )
                    node_in[pname] = list(env_bufs[bind.buffer])
            for sname, sval in node.scalar_bindings.items():
                node_in[sname] = _eval_dim_val(sval, dims) if isinstance(sval, (int, str)) else sval
            outs = interpret_bean(tp, node_in, node_dims)
            for pname, bind in node.output_bindings.items():
                if bind.buffer in layer_array_inputs and layer_idx is not None:
                    layer_array_inputs[bind.buffer][layer_idx] = list(outs[pname])
                else:
                    env_bufs[bind.buffer] = list(outs[pname])
        else:
            assert isinstance(node, MegaExternNode)
            tp, _ = _resolve_extern_fallback_tp(node)
            prog = tp.program
            node_dims = {k: int(v) for k, v in dims.items()}
            for k_c, v_c in node.c_symbol_or_desc.items():
                if isinstance(v_c, int) and not isinstance(v_c, bool):
                    node_dims.setdefault(k_c, int(v_c))
                elif isinstance(v_c, str) and v_c in dims:
                    node_dims.setdefault(k_c, int(dims[v_c]))
            for k_d, v_d in node.dim_bindings.items():
                node_dims[k_d] = _eval_dim_val(v_d, dims)

            node_in = {}
            if node.input_bindings:
                for pname, bind in node.input_bindings.items():
                    if bind.buffer in layer_array_inputs and layer_idx is not None:
                        node_in[pname] = list(layer_array_inputs[bind.buffer][layer_idx])
                    else:
                        if bind.buffer not in env_bufs:
                            raise MegaIRValidationError(
                                f"Reference CPU execution missing input buffer {bind.buffer!r} for extern {nid!r}",
                                node_id=nid,
                            )
                        node_in[pname] = list(env_bufs[bind.buffer])
            else:
                if len(prog.inputs) != len(node.inputs):
                    raise MegaIRValidationError(
                        f"Extern {nid!r}: fallback spec expects {len(prog.inputs)} inputs, got {len(node.inputs)}",
                        node_id=nid,
                    )
                for p, bname in zip(prog.inputs, node.inputs):
                    if bname in layer_array_inputs and layer_idx is not None:
                        node_in[p.name] = list(layer_array_inputs[bname][layer_idx])
                    else:
                        if bname not in env_bufs:
                            raise MegaIRValidationError(
                                f"Reference CPU execution missing input buffer {bname!r} for extern {nid!r}",
                                node_id=nid,
                            )
                        node_in[p.name] = list(env_bufs[bname])

            outs = interpret_bean(tp, node_in, node_dims)
            if node.output_bindings:
                for pname, bind in node.output_bindings.items():
                    env_bufs[bind.buffer] = list(outs[pname])
            else:
                if len(prog.outputs) != len(node.outputs):
                    raise MegaIRValidationError(
                        f"Extern {nid!r}: fallback spec produces {len(prog.outputs)} outputs, got {len(node.outputs)}",
                        node_id=nid,
                    )
                for p, bname in zip(prog.outputs, node.outputs):
                    env_bufs[bname] = list(outs[p.name])

    # Execute respecting MegaLayerLoops if present
    loop_by_nid: Dict[str, MegaLayerLoop] = {}
    for lp in graph.layer_loops:
        for bnid in lp.body_node_ids:
            loop_by_nid[bnid] = lp

    executed_loops: Set[str] = set()
    for nid in topo:
        if nid in loop_by_nid:
            lp = loop_by_nid[nid]
            if lp.loop_id in executed_loops:
                continue
            executed_loops.add(lp.loop_id)
            n_layers = max(1, _eval_dim_val(lp.num_layers_dim, dims))
            body_set = set(lp.body_node_ids)
            ordered_body = [x for x in topo if x in body_set]
            for layer_i in range(n_layers):
                for bnid in ordered_body:
                    _exec_single_node(bnid, layer_idx=layer_i)
        else:
            _exec_single_node(nid, layer_idx=None)

    return env_bufs
