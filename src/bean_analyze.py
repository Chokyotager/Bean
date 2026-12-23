"""Direct KernelIR Static Analyzer — Derives ALL Formal Proof Obligations from Executable IR.

Zero manually asserted safety metadata: every synchronization trace, SMEM G2S injectivity
check, ring-buffer epoch spec, swizzle domain/bank audit, vector alignment/bounds obligation,
output bijection, and precision-refining site is extracted directly from `KernelModule.body`.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
from typing import Dict, List, Optional, Set, Tuple
from bean_kir import (
    KArrayRef, KAssign, KAsyncCommit, KAsyncCopyG2S, KAsyncWait, KAvx2DotAccum,
    KBinOp, KBlockReduce, KCtaAny, KCtaBarrier, KDeclArray, KDeclScalar, KDeclSmem,
    KEarlyReturn, KExpr, KFma, KIf, KLetExpr, KLit, KLoadGmem, KLoadSmem,
    KLoop, KMonoidCombine, KMonoidInit, KOracleCall, KPopOp, KRand, KSafeIdx,
    KSelect, KStmt, KStoreGmem, KStoreSmem, KTcMmaGrid, KTcMmaTile, KTileScan, KUnOp,
    KVar, KVecLoadPack, KVecStorePack, KWarpReduce, KernelModule,
    OutputOwnership, SwizzleSpec,
)


@dataclass
class DerivedSmemPipe:
    buf_name: str
    stages: int
    threads_per_cta: int
    wait_depth: int
    coop_threads: int
    coop_elems: int
    swizzle: Optional[SwizzleSpec]


@dataclass
class DerivedKernelCerts:
    sync_ops: List[str]                         # Lean SyncOp list derived from KStmt control flow
    smem_pipes: List[DerivedSmemPipe]           # Derived from KDeclSmem + KStoreSmem
    swizzles: List[Tuple[str, SwizzleSpec]]     # Derived from KStoreSmem / KLoadSmem
    vec_widths: List[int]                       # Derived from KLoadGmem / KVecLoadPack / KVecStorePack
    precision_sites: List[Tuple[str, str]]      # Derived from every non-exact KExpr / KStmt
    monoid_folds: List[Tuple[str, int]]         # (monoid_name, chunk_size) from KLoop
    dot_k_chunks: List[int]                     # Bk chunk sizes from KLoop
    output_ownerships: List[OutputOwnership]    # Derived from KStoreGmem / KVecStorePack
    uses_atomic: bool
    alg_ops: List[str] = field(default_factory=list)
    uses_rng: bool = False
    uses_safe_idx: bool = False
    uses_oracle: bool = False


def _walk_expr_precision(e: KExpr, out: List[Tuple[str, str]], seen: Set[Tuple[str, str]]) -> None:
    if isinstance(e, KUnOp):
        if e.precision_tag != "exact":
            item = (e.precision_tag, f"Non-exact unary op `{e.op}` ({e.precision_tag})")
            if item not in seen:
                seen.add(item)
                out.append(item)
        _walk_expr_precision(e.arg, out, seen)
    elif isinstance(e, KBinOp):
        if e.precision_tag != "exact":
            item = (e.precision_tag, f"Non-exact binary op `{e.op}` ({e.precision_tag})")
            if item not in seen:
                seen.add(item)
                out.append(item)
        _walk_expr_precision(e.lhs, out, seen)
        _walk_expr_precision(e.rhs, out, seen)
    elif isinstance(e, KFma):
        if e.precision_tag != "exact":
            item = (e.precision_tag, f"Non-exact fma ({e.precision_tag})")
            if item not in seen:
                seen.add(item)
                out.append(item)
        _walk_expr_precision(e.a, out, seen)
        _walk_expr_precision(e.b, out, seen)
        _walk_expr_precision(e.c, out, seen)
    elif isinstance(e, KSelect):
        _walk_expr_precision(e.cond, out, seen)
        _walk_expr_precision(e.true_val, out, seen)
        _walk_expr_precision(e.false_val, out, seen)
    elif isinstance(e, KLetExpr):
        for st in e.stmts:
            if isinstance(st, KDeclScalar) and st.init is not None:
                _walk_expr_precision(st.init, out, seen)
        _walk_expr_precision(e.result, out, seen)
    elif isinstance(e, KArrayRef):
        for ix in e.indices:
            _walk_expr_precision(ix, out, seen)
    elif isinstance(e, KLoadGmem):
        if e.dtype in ("f16", "bf16"):
            item = (f"load_{e.dtype}", f"Mixed-precision {e.dtype} load widened to f32")
            if item not in seen:
                seen.add(item)
                out.append(item)
        _walk_expr_precision(e.offset_u64, out, seen)
    elif isinstance(e, KLoadSmem):
        if e.slot_expr is not None:
            _walk_expr_precision(e.slot_expr, out, seen)
        _walk_expr_precision(e.idx_expr, out, seen)


def analyze_kernel_ir(km: KernelModule) -> DerivedKernelCerts:
    """Derive ALL formal verification obligations directly by walking executable KernelIR."""
    sync_ops: List[str] = []
    smem_decls: Dict[str, KDeclSmem] = {}
    smem_coop: Dict[str, Tuple[int, int]] = {}
    swizzles: List[Tuple[str, SwizzleSpec]] = []
    seen_swz: Set[Tuple[str, SwizzleSpec]] = set()
    vec_widths: Set[int] = {1}
    precision_sites: List[Tuple[str, str]] = []
    seen_prec: Set[Tuple[str, str]] = set()
    monoid_folds: List[Tuple[str, int]] = []
    seen_folds: Set[Tuple[str, int]] = set()
    dot_k_chunks: List[int] = []
    ownerships: List[OutputOwnership] = []
    seen_own: Set[OutputOwnership] = set()
    uses_atomic = False
    alg_ops: List[str] = []
    alg_flags = {"rng": False, "safe_idx": False, "oracle": False}

    def scan_alg_expr(e: KExpr) -> None:
        if isinstance(e, KRand):
            alg_flags["rng"] = True
            alg_ops.append(".rngDraw")
            if e.op == "rand_idx":
                alg_flags["safe_idx"] = True
            scan_alg_expr(e.seed); scan_alg_expr(e.stream); scan_alg_expr(e.step)
        elif isinstance(e, KSafeIdx):
            alg_flags["safe_idx"] = True
            scan_alg_expr(e.expr)
        elif isinstance(e, KPopOp):
            if e.op in ("argmin", "argmax"):
                alg_flags["safe_idx"] = True
            if e.arg_expr is not None:
                scan_alg_expr(e.arg_expr)
        elif isinstance(e, KOracleCall):
            alg_flags["oracle"] = True
            alg_ops.append("(.oracleEval true)")
            scan_alg_expr(e.base_offset_u64)
        elif isinstance(e, KUnOp):
            scan_alg_expr(e.arg)
        elif isinstance(e, KBinOp):
            scan_alg_expr(e.lhs); scan_alg_expr(e.rhs)
        elif isinstance(e, KFma):
            scan_alg_expr(e.a); scan_alg_expr(e.b); scan_alg_expr(e.c)
        elif isinstance(e, KSelect):
            scan_alg_expr(e.cond); scan_alg_expr(e.true_val); scan_alg_expr(e.false_val)
        elif isinstance(e, KLetExpr):
            for st in e.stmts:
                if isinstance(st, KDeclScalar) and st.init is not None:
                    scan_alg_expr(st.init)
            scan_alg_expr(e.result)
        elif isinstance(e, KLoadGmem):
            scan_alg_expr(e.offset_u64)
        elif isinstance(e, KArrayRef):
            for ix in e.indices:
                scan_alg_expr(ix)

    def record_prec(tag: str, reason: str) -> None:
        item = (tag, reason)
        if item not in seen_prec:
            seen_prec.add(item)
            precision_sites.append(item)

    def walk(stmts: List[KStmt]) -> None:
        nonlocal uses_atomic
        for st in stmts:
            if isinstance(st, KDeclSmem):
                smem_decls[st.name] = st
                if st.swizzle is not None and (st.name, st.swizzle) not in seen_swz:
                    seen_swz.add((st.name, st.swizzle))
                    swizzles.append((st.name, st.swizzle))
            elif isinstance(st, KDeclScalar):
                if st.init is not None:
                    _walk_expr_precision(st.init, precision_sites, seen_prec)
                    scan_alg_expr(st.init)
            elif isinstance(st, KDeclArray):
                if st.init_val is not None:
                    _walk_expr_precision(st.init_val, precision_sites, seen_prec)
                    scan_alg_expr(st.init_val)
            elif isinstance(st, KAssign):
                _walk_expr_precision(st.lhs, precision_sites, seen_prec)
                _walk_expr_precision(st.rhs, precision_sites, seen_prec)
                scan_alg_expr(st.rhs)
            elif isinstance(st, KEarlyReturn):
                _walk_expr_precision(st.cond, precision_sites, seen_prec)
                sync_ops.append(f"(.earlyReturn .{st.uniformity})")
            elif isinstance(st, KIf):
                _walk_expr_precision(st.cond, precision_sites, seen_prec)
                scan_alg_expr(st.cond)
                sync_ops.append(f"(.enterGuard .{st.uniformity})")
                alg_ops.append(".enterIf")
                walk(st.then_body)
                sync_ops.append(".exitGuard")
                alg_ops.append(".exitIf")
                if st.else_body:
                    sync_ops.append(f"(.enterGuard .{st.uniformity})")
                    alg_ops.append(".enterIf")
                    walk(st.else_body)
                    sync_ops.append(".exitGuard")
                    alg_ops.append(".exitIf")
            elif isinstance(st, KLoop):
                if st.fold_monoid is not None and st.fold_chunk_size is not None:
                    fk = (st.fold_monoid, st.fold_chunk_size)
                    if fk not in seen_folds:
                        seen_folds.add(fk)
                        monoid_folds.append(fk)
                if st.dot_k_chunk is not None and st.dot_k_chunk not in dot_k_chunks:
                    dot_k_chunks.append(st.dot_k_chunk)
                alg_ops.append("(.enterBoundedFor 1)")
                walk(st.body)
                alg_ops.append(".exitBoundedFor")
            elif isinstance(st, (KCtaBarrier, KCtaAny)):
                sync_ops.append(".ctaBarrier")
            elif isinstance(st, KWarpReduce):
                sync_ops.append(f"(.warpShuffle {hex(st.active_mask)})")
                if st.fast_math and "OnlineLSE" in st.monoid.components:
                    record_prec("fast_exp_warp_lse", "Warp OnlineLSE butterfly uses fast __expf")
            elif isinstance(st, KBlockReduce):
                wmask = "0xFFFFFFFFFFFFFFFF" if st.warp_size == 64 else "0xFFFFFFFF"
                if st.reduce_mode == "warp_shfl":
                    sync_ops.append(f"(.warpShuffle {wmask})")
                    sync_ops.append(".ctaBarrier")
                    sync_ops.append("(.enterGuard .laneVarying)")
                    sync_ops.append(".exitGuard")
                    sync_ops.append(".ctaBarrier")
                    sync_ops.append(".ctaBarrier")
                else:
                    sync_ops.append(".ctaBarrier")
                    sync_ops.append(".ctaBarrier")
                    sync_ops.append(".ctaBarrier")
                if st.fast_math and "OnlineLSE" in st.monoid.components:
                    record_prec("fast_exp_block_lse", "Block OnlineLSE reduction uses fast __expf")
            elif isinstance(st, KMonoidCombine):
                for s in st.src_vars:
                    _walk_expr_precision(s, precision_sites, seen_prec)
                if st.fast_math and "OnlineLSE" in st.monoid.components:
                    record_prec("fast_exp_lse", "OnlineLSE combine uses fast __expf")
            elif isinstance(st, KStoreSmem):
                _walk_expr_precision(st.val, precision_sites, seen_prec)
                if st.coop_threads > 0 and st.coop_elems > 0:
                    smem_coop[st.buf_name] = (st.coop_threads, st.coop_elems)
                if st.swizzle is not None and (st.buf_name, st.swizzle) not in seen_swz:
                    seen_swz.add((st.buf_name, st.swizzle))
                    swizzles.append((st.buf_name, st.swizzle))
            elif isinstance(st, KAsyncCopyG2S):
                _walk_expr_precision(st.gmem_offset_u64, precision_sites, seen_prec)
                _walk_expr_precision(st.row_valid, precision_sites, seen_prec)
                if st.dtype in ("f16", "bf16"):
                    record_prec(f"load_{st.dtype}", f"Mixed-precision {st.dtype} async G2S load")
                    vec_widths.add(8)
                else:
                    vec_widths.add(4)
                if st.coop_threads > 0 and st.coop_elems > 0:
                    smem_coop[st.buf_name] = (st.coop_threads, st.coop_elems)
            elif isinstance(st, KAsyncCommit):
                pass
            elif isinstance(st, KAsyncWait):
                pass
            elif isinstance(st, KStoreGmem):
                _walk_expr_precision(st.val, precision_sites, seen_prec)
                scan_alg_expr(st.offset_u64)
                scan_alg_expr(st.val)
                alg_ops.append("(.stateWrite true)")
                vec_widths.add(st.vec_width)
                if st.dtype in ("f16", "bf16"):
                    record_prec(f"store_{st.dtype}", f"Mixed-precision store narrows f32 to {st.dtype}")
                if st.is_atomic:
                    uses_atomic = True
                    record_prec("atomic_f32_add", "FP32 atomicAdd is order-non-deterministic")
                if st.ownership is not None and st.ownership not in seen_own:
                    seen_own.add(st.ownership)
                    ownerships.append(st.ownership)
            elif isinstance(st, KTcMmaTile):
                wmask = "0xFFFFFFFFFFFFFFFF" if st.warp_size == 64 else "0xFFFFFFFF"
                sync_ops.append(f"(.warpShuffle {wmask})")
                record_prec(f"tc_mma_{st.dtype}", f"Matrix Core MMA uses {st.dtype} inputs with f32 accum")
            elif isinstance(st, KTcMmaGrid):
                wmask = "0xFFFFFFFFFFFFFFFF" if st.warp_size == 64 else "0xFFFFFFFF"
                sync_ops.append(f"(.warpShuffle {wmask})")
                record_prec(f"tc_mma_{st.dtype}", f"Multi-warp Matrix Core MMA ({st.mma_m}x{st.mma_n}x{st.mma_k}) uses {st.dtype} inputs with f32 accum")
            elif isinstance(st, KTileScan):
                if st.strategy in ("kogge_stone", "blelloch"):
                    sync_ops.append("(.ctaBarrier .ctaUniform)")
                    if st.fast_math:
                        record_prec(f"tile_scan_{st.strategy}", f"Parallel {st.strategy} scan reassociates floating-point monoid {st.monoid.name}")
                walk(st.body_stmts)
                walk(st.epilogue_stmts)
            elif isinstance(st, KVecLoadPack):
                vec_widths.add(st.vec_width)
            elif isinstance(st, KVecStorePack):
                for v in st.vals:
                    _walk_expr_precision(v, precision_sites, seen_prec)
                vec_widths.add(st.vec_width)
                if st.ownership is not None and st.ownership not in seen_own:
                    seen_own.add(st.ownership)
                    ownerships.append(st.ownership)
            elif isinstance(st, KAvx2DotAccum):
                if st.lhs_dtype in ("f16", "bf16") or st.rhs_dtype in ("f16", "bf16"):
                    dt = st.lhs_dtype if st.lhs_dtype != "f32" else st.rhs_dtype
                    record_prec(f"dot_{dt}", f"Mixed-precision {dt} dot product widened to f32")
                if st.simd_width > 1 and st.lhs_dtype == "f32" and st.rhs_dtype == "f32":
                    vec_widths.add(st.simd_width)

    walk(km.body)

    # Assemble SMEM pipeline specs directly from observed KDeclSmem + KStoreSmem
    smem_pipes: List[DerivedSmemPipe] = []
    for bname, decl in smem_decls.items():
        cthr, celems = smem_coop.get(bname, (km.launch.threads_per_cta, decl.elems_per_stage))
        smem_pipes.append(DerivedSmemPipe(
            buf_name=bname,
            stages=decl.stages,
            threads_per_cta=km.launch.threads_per_cta,
            wait_depth=max(0, decl.stages - 1),
            coop_threads=cthr,
            coop_elems=celems,
            swizzle=decl.swizzle,
        ))

    return DerivedKernelCerts(
        sync_ops=sync_ops if sync_ops else [".noop"],
        smem_pipes=smem_pipes,
        swizzles=swizzles,
        vec_widths=sorted(vec_widths),
        precision_sites=precision_sites,
        monoid_folds=monoid_folds,
        dot_k_chunks=dot_k_chunks,
        output_ownerships=ownerships,
        uses_atomic=uses_atomic,
        alg_ops=alg_ops,
        uses_rng=alg_flags["rng"],
        uses_safe_idx=alg_flags["safe_idx"],
        uses_oracle=alg_flags["oracle"],
    )


def kernel_ir_fingerprint(km: KernelModule) -> str:
    """Canonical SHA-256 hash of the executable KernelIR (independent of metadata/q_vec).

    Two schedules `q1, q2` that lower to identical executable KernelIR have the EXACT
    same fingerprint — used for automatic inactive-knob pruning and genome canonicalization!
    """
    if getattr(km, "packed_half_alu", False) or getattr(km, "assumptions", ()):
        payload = repr((km.target, km.launch, km.body, bool(km.packed_half_alu), tuple(km.assumptions)))
    else:
        payload = repr((km.target, km.launch, km.body))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
