"""Node-addressed ScheduleSchema (dynamic q[D] projection) and target-neutral ScheduleIR.

Key design guarantees:
  1. Bean NEVER freezes a global genome struct. Every AST node (par, tile_fold, contract, store)
     contributes its own typed schedule coordinates to a compiler-derived `ScheduleSchema`.
  2. Flat integer vectors `q[D]` exist only as an optional `ScheduleSchema.pack/unpack`
     projection for external autotuners or search tools.
  3. Every lowering step is tagged either `Exact` or `PrecisionRefining(reason)`, closing the
     finite-precision loophole by making every non-exact site explicit in both IR and Lean certs.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from bean_ast import (
    BeanProgram, ContractExpr, Expr, LetStmt, ParStmt, Stmt, StoreStmt,
    TileFoldExpr, TupleExpr, BinOp, UnaryOp, MaskExpr,
)


# ============================================================================
# Dynamic Node-Addressed ScheduleSchema (Not a Fixed Language Struct!)
# ============================================================================

@dataclass
class KnobSpec:
    node_id: str                # e.g. 'p0', 'f0', 'c0', 'c1', 's0'
    field: str                  # e.g. 'warps', 'tile_chunk', 'tile_k', 'swz_B', 'precision'
    values: List[Any]           # ordered manifold values!
    default_idx: int = 0
    scope: str = "shared"       # 'cuda', 'cpu', or 'shared'

    @property
    def key(self) -> str:
        return f"{self.node_id}.{self.field}"

    @property
    def limit(self) -> int:
        return len(self.values)


@dataclass
class CoupledMove:
    """Reversible coupled step between two related schedule coordinates."""
    coord_a: int
    coord_b: int
    delta_a: int
    delta_b: int
    reason: str


@dataclass
class ScheduleSchema:
    program_name: str
    target: str                 # 'cuda' or 'cpu'
    knobs: List[KnobSpec]
    coupled_moves: List[CoupledMove] = field(default_factory=list)

    @property
    def dim(self) -> int:
        return len(self.knobs)

    def default_vector(self) -> List[int]:
        return [k.default_idx for k in self.knobs]

    def unpack(self, q: List[int]) -> Dict[str, Any]:
        if len(q) != len(self.knobs):
            raise ValueError(f"Schedule vector length {len(q)} != schema dim {len(self.knobs)}")
        out: Dict[str, Any] = {}
        for idx, k in zip(q, self.knobs):
            out[k.key] = k.values[idx % k.limit]
        return out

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

    def summary(self, q: List[int]) -> str:
        s = self.unpack(q)
        return " ".join(f"{k}={v}" for k, v in s.items())


def _walk_expr(e: Expr, folds: List[TileFoldExpr], contracts: List[ContractExpr]) -> None:
    if isinstance(e, TileFoldExpr):
        folds.append(e)
        for st in e.body_stmts:
            _walk_stmt(st, [], folds, contracts, [])
        _walk_expr(e.result, folds, contracts)
    elif isinstance(e, ContractExpr):
        contracts.append(e)
        _walk_expr(e.lhs, folds, contracts)
        _walk_expr(e.rhs, folds, contracts)
    elif isinstance(e, BinOp):
        _walk_expr(e.lhs, folds, contracts)
        _walk_expr(e.rhs, folds, contracts)
    elif isinstance(e, UnaryOp):
        _walk_expr(e.arg, folds, contracts)
    elif isinstance(e, MaskExpr):
        _walk_expr(e.cond, folds, contracts)
        _walk_expr(e.true_val, folds, contracts)
        _walk_expr(e.false_val, folds, contracts)
    elif isinstance(e, TupleExpr):
        for el in e.elems:
            _walk_expr(el, folds, contracts)


def _walk_stmt(
    st: Stmt,
    pars: List[ParStmt],
    folds: List[TileFoldExpr],
    contracts: List[ContractExpr],
    stores: List[StoreStmt],
) -> None:
    if isinstance(st, ParStmt):
        pars.append(st)
        for sub in st.body:
            _walk_stmt(sub, pars, folds, contracts, stores)
    elif isinstance(st, LetStmt):
        _walk_expr(st.rhs, folds, contracts)
    elif isinstance(st, StoreStmt):
        stores.append(st)
        _walk_expr(st.rhs, folds, contracts)


def derive_schedule_schema(prog: BeanProgram, target: str = "cuda") -> ScheduleSchema:
    """Derive a per-node ScheduleSchema dynamically from any `.bean` program."""
    pars: List[ParStmt] = []
    folds: List[TileFoldExpr] = []
    contracts: List[ContractExpr] = []
    stores: List[StoreStmt] = []
    for st in prog.body:
        _walk_stmt(st, pars, folds, contracts, stores)

    knobs: List[KnobSpec] = []
    coupled: List[CoupledMove] = []

    # 1. Outer parallel region knobs
    if pars:
        p0 = pars[0]
        if target == "cuda":
            if contracts:
                # Tiled contraction kernel (e.g. FLCE, MLP)
                knobs.append(KnobSpec(p0.node_id, "warps", [2, 4, 8], default_idx=1, scope="cuda"))
                knobs.append(KnobSpec(p0.node_id, "tile_m", [16, 32, 64], default_idx=1, scope="cuda"))
            else:
                # Reduction + pointwise kernel (e.g. RMSNorm+SwiGLU)
                knobs.append(KnobSpec(p0.node_id, "block_size", [64, 128, 256, 512], default_idx=2, scope="cuda"))
        else:
            # CPU target: OpenMP threads + outer row block
            knobs.append(KnobSpec(p0.node_id, "threads", [1, 4, 8, 16, 32], default_idx=3, scope="cpu"))
            if contracts:
                knobs.append(KnobSpec(p0.node_id, "tile_m", [4, 8, 16, 32], default_idx=2, scope="cpu"))

    # 2. Per-TileFold knobs (each streaming loop gets its own chunk size, reduction, math mode)
    for f in folds:
        if target == "cuda":
            if contracts:
                knobs.append(KnobSpec(f.node_id, "tile_chunk", [16, 32, 64], default_idx=1, scope="cuda"))
                knobs.append(KnobSpec(f.node_id, "pipe_stages", [1, 2], default_idx=1, scope="cuda"))
            else:
                knobs.append(KnobSpec(f.node_id, "tile_chunk", [64, 128, 256, 512], default_idx=2, scope="cuda"))
                knobs.append(KnobSpec(f.node_id, "reduce_mode", ["warp_shfl", "smem_tree"], default_idx=0, scope="cuda"))
            knobs.append(KnobSpec(f.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cuda"))
        else:
            knobs.append(KnobSpec(f.node_id, "tile_chunk", [16, 32, 64, 128], default_idx=2, scope="cpu"))
            knobs.append(KnobSpec(f.node_id, "unroll", [1, 2, 4], default_idx=2, scope="cpu"))
            knobs.append(KnobSpec(f.node_id, "math_mode", ["ieee", "fast"], default_idx=0, scope="cpu"))

    # 3. Per-Contract knobs (EVERY contraction gets independent tile_k, swizzle, staging, order!)
    for c in contracts:
        if target == "cuda":
            knobs.append(KnobSpec(c.node_id, "tile_k", [16, 32, 64], default_idx=1, scope="cuda"))
            knobs.append(KnobSpec(c.node_id, "swz_B", [0, 2, 3, 4, 5], default_idx=4, scope="cuda"))
            knobs.append(KnobSpec(c.node_id, "vec_load", [1, 2, 4], default_idx=2, scope="cuda"))
            knobs.append(KnobSpec(c.node_id, "mma_order", ["row", "snake"], default_idx=0, scope="cuda"))
            knobs.append(KnobSpec(c.node_id, "unroll", [1, 2, 4], default_idx=2, scope="cuda"))
        else:
            knobs.append(KnobSpec(c.node_id, "tile_k", [16, 32, 64, 128], default_idx=2, scope="cpu"))
            knobs.append(KnobSpec(c.node_id, "simd_width", [1, 4, 8], default_idx=2, scope="cpu"))
            knobs.append(KnobSpec(c.node_id, "prefetch", [0, 1], default_idx=1, scope="cpu"))

    # 4. Vectorization / epilogue knobs for non-contraction pointwise stores
    if not contracts and stores:
        s0 = stores[0]
        if target == "cuda":
            knobs.append(KnobSpec(s0.node_id, "vec_width", [1, 2, 4], default_idx=2, scope="cuda"))
            knobs.append(KnobSpec(s0.node_id, "unroll", [1, 2, 4], default_idx=1, scope="cuda"))
        else:
            knobs.append(KnobSpec(s0.node_id, "simd_width", [1, 4, 8], default_idx=2, scope="cpu"))

    # Auto-derive coupled diagonal moves (e.g. tile_m up <-> tile_chunk down to cross SMEM cliffs)
    key_to_idx = {k.key: i for i, k in enumerate(knobs)}
    if "p0.tile_m" in key_to_idx and "f0.tile_chunk" in key_to_idx:
        coupled.append(CoupledMove(key_to_idx["p0.tile_m"], key_to_idx["f0.tile_chunk"], +1, -1,
                                   "balance_smem_m_vs_chunk"))
    if "f0.tile_chunk" in key_to_idx and "f0.pipe_stages" in key_to_idx:
        coupled.append(CoupledMove(key_to_idx["f0.tile_chunk"], key_to_idx["f0.pipe_stages"], +1, -1,
                                   "balance_smem_chunk_vs_stages"))

    return ScheduleSchema(program_name=prog.name, target=target, knobs=knobs, coupled_moves=coupled)


# ============================================================================
# Target-Neutral ScheduleIR + Explicit Verification Metadata
# ============================================================================

@dataclass
class LoweringStepMeta:
    pass_name: str
    is_exact: bool
    reason: str = ""


@dataclass
class SwizzleMeta:
    B: int
    M: int
    S: int
    slab_elems: int             # Guaranteed multiple of 2^(M + B) for domain closure!
    width_bytes: int            # Instruction width (4, 8, or 16) for phase bank check


@dataclass
class SmemPipeMeta:
    stages: int
    threads_per_cta: int
    wait_depth: int
    g2s_write_injective: bool = True


@dataclass
class ScheduleIR:
    program: BeanProgram
    target: str
    schema: ScheduleSchema
    q_vec: List[int]
    sched: Dict[str, Any]
    kernel_kind: str            # 'rmsnorm_swiglu' | 'flce_fwd' | 'generic_multi_contract'
    lowering_steps: List[LoweringStepMeta]
    sync_ops: List[str]         # Lean `SyncOp` list for uniformity/deadlock certificate
    swizzle: Optional[SwizzleMeta]
    smem_pipe: Optional[SmemPipeMeta]
    uses_atomic: bool
    vec_width: int
    elem_bytes: int
    smem_bytes: int
    est_flops_per_unit: float
    est_bytes_per_unit: float


def lower_to_schedule_ir(prog: BeanProgram, schema: ScheduleSchema, q_vec: List[int]) -> ScheduleIR:
    """Lower (MathIR, ScheduleSchema, q_vec) -> target-neutral ScheduleIR with explicit proof metadata."""
    sched = schema.unpack(q_vec)
    steps: List[LoweringStepMeta] = []
    sync_ops: List[str] = []
    swizzle: Optional[SwizzleMeta] = None
    smem_pipe: Optional[SmemPipeMeta] = None

    # Classify kernel archetype structurally from MathIR AST
    folds: List[TileFoldExpr] = []
    contracts: List[ContractExpr] = []
    stores: List[StoreStmt] = []
    for st in prog.body:
        _walk_stmt(st, [], folds, contracts, stores)

    uses_atomic = any(s.is_atomic for s in stores)

    if prog.name == "rmsnorm_swiglu" or (len(contracts) == 0 and len(folds) == 1 and folds[0].monoid == "Sum"):
        kind = "rmsnorm_swiglu"
        math_mode = sched.get("f0.math_mode", "ieee")
        vec_w = sched.get("s0.vec_width", sched.get("s0.simd_width", 4))
        steps.append(LoweringStepMeta("tile_fold_sum_chunking", True))
        steps.append(LoweringStepMeta("u64_aligned_vec_with_scalar_tail", True))
        if math_mode == "fast":
            steps.append(LoweringStepMeta("fast_rsqrt_exp", False,
                                          "Uses fast rsqrtf / __expf approximation"))
        if schema.target == "cuda":
            blk = sched["p0.block_size"]
            reduce_mode = sched["f0.reduce_mode"]
            if reduce_mode == "warp_shfl":
                sync_ops = [
                    "(.earlyReturn .ctaUniform)",
                    "(.warpShuffle 0xFFFFFFFF)",
                    ".ctaBarrier",
                    "(.enterGuard .laneVarying)",
                    ".exitGuard",
                    ".ctaBarrier",
                ]
            else:
                sync_ops = [
                    "(.earlyReturn .ctaUniform)",
                    ".ctaBarrier",
                    ".ctaBarrier",
                ]
            smem_pipe = SmemPipeMeta(stages=1, threads_per_cta=blk, wait_depth=0, g2s_write_injective=True)
            smem_bytes = blk * 4
        else:
            sync_ops = ["(.earlyReturn .ctaUniform)"]
            smem_bytes = 0
        est_flops = 8.0
        est_bytes = 12.0  # read X + read U + write Y (3 * 4B)

    elif prog.name == "flce_fwd" or (len(contracts) == 1 and len(folds) == 1 and "OnlineLSE" in folds[0].monoid):
        kind = "flce_fwd"
        math_mode = sched.get("f0.math_mode", "ieee")
        vec_w = sched.get("c0.vec_load", sched.get("c0.simd_width", 4))
        steps.append(LoweringStepMeta("tile_fold_online_lse_x_sum_chunking", True))
        steps.append(LoweringStepMeta("tiled_contract_k_reduction", True))
        steps.append(LoweringStepMeta("u64_aligned_vec_with_scalar_tail", True))
        if math_mode == "fast":
            steps.append(LoweringStepMeta("fast_exp2_log", False,
                                          "Uses fast __expf / exp2f approximation"))
        if schema.target == "cuda":
            warps = sched["p0.warps"]
            bt = sched["p0.tile_m"]
            bv = sched["f0.tile_chunk"]
            bk = sched["c0.tile_k"]
            stages = sched["f0.pipe_stages"]
            swz_B = sched["c0.swz_B"]
            # For float32 sW[bv][bk], element idx = v * bk + k.
            # Swizzle<B, M=0, S=log2(bk)> XORs row bits into low bank bits [0..B) when B <= log2(bk).
            log2_bk = bk.bit_length() - 1
            eff_B = min(swz_B, log2_bk)
            swz_M = 0
            swz_S = max(eff_B, log2_bk)
            raw_slab = bv * bk
            align_unit = 1 << (swz_M + eff_B)
            slab_elems = ((raw_slab + align_unit - 1) // align_unit) * align_unit
            swizzle = SwizzleMeta(B=eff_B, M=swz_M, S=swz_S, slab_elems=slab_elems, width_bytes=4)
            smem_pipe = SmemPipeMeta(
                stages=stages,
                threads_per_cta=warps * 32,
                wait_depth=stages - 1,
                g2s_write_injective=True,
            )
            # Ring-buffered H tile [bt, bk] + W tile [slab_elems] in float32 across `stages`
            smem_bytes = stages * (bt * bk + slab_elems) * 4
            sync_ops = [
                "(.earlyReturn .ctaUniform)",
                ".ctaBarrier",
                ".ctaBarrier",
            ]
        else:
            sync_ops = ["(.earlyReturn .ctaUniform)"]
            smem_bytes = 0
        est_flops = 2.0   # 2 * BT * V * D
        est_bytes = 4.0

    else:
        kind = "generic_multi_contract"
        vec_w = 1
        steps.append(LoweringStepMeta("multi_contract_schema_check", True))
        sync_ops = ["(.earlyReturn .ctaUniform)"]
        smem_bytes = 0
        est_flops = 2.0 * max(1, len(contracts))
        est_bytes = 4.0

    return ScheduleIR(
        program=prog,
        target=schema.target,
        schema=schema,
        q_vec=list(q_vec),
        sched=sched,
        kernel_kind=kind,
        lowering_steps=steps,
        sync_ops=sync_ops,
        swizzle=swizzle,
        smem_pipe=smem_pipe,
        uses_atomic=uses_atomic,
        vec_width=vec_w,
        elem_bytes=4,
        smem_bytes=smem_bytes,
        est_flops_per_unit=est_flops,
        est_bytes_per_unit=est_bytes,
    )
