"""Executable KernelIR — Single Source of Truth for CUDA, CPU, and Lean 4 Analysis.

Every statement and expression in `KernelModule` is directly executable by the generic
CUDA and CPU backends AND directly inspected by `bean_analyze.py` to derive all Lean 4
safety, synchronization, SMEM, swizzle, bank-conflict, bounds, and precision certificates.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from bean_ast import BeanProgram, Param
from bean_typecheck import MonoidInfo


@dataclass(frozen=True)
class SwizzleSpec:
    B: int
    M: int
    S: int
    slab_elems: int             # Multiple of 2^(M+B) for domain closure
    width_bytes: int            # Instruction width (4, 8, 16)
    active_lanes: int           # Active lanes accessing distinct rows simultaneously
    row_stride: int             # Row stride in elements (e.g., BK_T)


@dataclass(frozen=True)
class OutputOwnership:
    """Describes how threads map to output elements (for Lean bijection / atomic audit)."""
    kind: str                   # 'warp_rows' | 'block_2d' | 'row_1d_threads' | 'row_leader'
    lanes: int
    elems_per_lane: int
    tile_m: int
    tile_n: int
    is_atomic: bool = False


# ============================================================================
# Executable KernelIR Expressions
# ============================================================================

@dataclass(eq=True)
class KExpr:
    pass


@dataclass(eq=True)
class KLit(KExpr):
    value: Any                  # float | int | bool
    dtype: str = "f32"          # 'f32' | 'i32' | 'u64' | 'bool'


@dataclass(eq=True)
class KVar(KExpr):
    name: str


@dataclass(eq=True)
class KArrayRef(KExpr):
    name: str
    indices: List[KExpr]


@dataclass(eq=True)
class KUnOp(KExpr):
    op: str                     # '-', 'exp', 'log', 'sqrt', 'rsqrt', 'tanh', 'abs', 'f32'
    arg: KExpr
    precision_tag: str = "exact"  # 'exact' or reason string if PrecisionRefining


@dataclass(eq=True)
class KBinOp(KExpr):
    op: str                     # '+', '-', '*', '/', '%', '&', '|', '^', '>>', '<<', '==', '!=', '<', '<=', '>', '>=', '&&', '||', 'max', 'min', 'fma'
    lhs: KExpr
    rhs: KExpr
    precision_tag: str = "exact"


@dataclass(eq=True)
class KFma(KExpr):
    a: KExpr
    b: KExpr
    c: KExpr
    precision_tag: str = "exact"


@dataclass(eq=True)
class KSelect(KExpr):
    cond: KExpr
    true_val: KExpr
    false_val: KExpr


@dataclass(eq=True)
class KLetExpr(KExpr):
    """Branch-local sequential bindings evaluated strictly lazily when entered."""
    stmts: List[KStmt]
    result: KExpr
    dtype: str = "f32"


@dataclass(eq=True)
class KLoadGmem(KExpr):
    tensor: str
    offset_u64: KExpr           # Always computed in u64!
    dtype: str = "f32"
    vec_width: int = 1
    lane_idx: int = 0           # 0..vec_width-1 when unpacked from a vector load
    aligned_guard: Optional[str] = None
    bound_limit: Optional[str] = None


@dataclass(eq=True)
class KLoadSmem(KExpr):
    buf_name: str
    slot_expr: Optional[KExpr]
    idx_expr: KExpr
    swizzle: Optional[SwizzleSpec] = None
    width_bytes: int = 4


@dataclass(eq=True)
class KRand(KExpr):
    op: str                     # 'rand_u01' | 'rand_norm' | 'rand_idx'
    seed: KExpr
    stream: KExpr
    step: KExpr
    bound_expr: Optional[KExpr] = None


@dataclass(eq=True)
class KSafeIdx(KExpr):
    op: str                     # 'clamp_idx' | 'wrap_idx'
    expr: KExpr
    bound_expr: KExpr


@dataclass(eq=True)
class KPopOp(KExpr):
    op: str                     # 'argmin' | 'argmax' | 'reduce_min' | 'reduce_max' | 'reduce_mean' | 'reduce_sum' | 'rank_of'
    tensor: str
    length_expr: KExpr
    arg_expr: Optional[KExpr] = None


@dataclass(eq=True)
class KOracleCall(KExpr):
    oracle: str
    tensor: str
    base_offset_u64: KExpr
    vec_len_expr: KExpr
    dtype: str = "f32"


# ============================================================================
# Executable KernelIR Statements
# ============================================================================

@dataclass(eq=True)
class KStmt:
    pass


@dataclass(eq=True)
class KDeclScalar(KStmt):
    name: str
    dtype: str                  # 'f32' | 'i32' | 'u64' | 'bool'
    init: Optional[KExpr] = None


@dataclass(eq=True)
class KDeclArray(KStmt):
    name: str
    dtype: str
    dims: List[int]
    init_val: Optional[KExpr] = None


@dataclass(eq=True)
class KDeclSmem(KStmt):
    name: str
    dtype: str
    elems_per_stage: int
    stages: int
    swizzle: Optional[SwizzleSpec] = None
    dynamic: bool = True


@dataclass(eq=True)
class KAssign(KStmt):
    lhs: KExpr                  # KVar or KArrayRef
    rhs: KExpr


@dataclass(eq=True)
class KEarlyReturn(KStmt):
    cond: KExpr
    uniformity: str             # 'ctaUniform' | 'warpUniform' | 'laneVarying'


@dataclass(eq=True)
class KIf(KStmt):
    cond: KExpr
    uniformity: str             # 'ctaUniform' | 'warpUniform' | 'laneVarying'
    then_body: List[KStmt]
    else_body: List[KStmt] = field(default_factory=list)


@dataclass(eq=True)
class KLoop(KStmt):
    var: str
    start: KExpr
    end: KExpr
    step: KExpr
    body: List[KStmt]
    unroll: int = 1
    is_omp: bool = False
    omp_threads: int = 1
    omp_collapse: int = 1
    # Provenance tags for exact-real Lean equivalence (not manually asserted safety!)
    fold_monoid: Optional[str] = None
    fold_chunk_size: Optional[int] = None
    dot_k_chunk: Optional[int] = None


@dataclass(eq=True)
class KStoreGmem(KStmt):
    tensor: str
    offset_u64: KExpr
    val: KExpr
    dtype: str = "f32"
    is_atomic: bool = False
    vec_width: int = 1
    aligned_guard: Optional[str] = None
    ownership: Optional[OutputOwnership] = None


@dataclass(eq=True)
class KStoreSmem(KStmt):
    buf_name: str
    slot_expr: Optional[KExpr]
    idx_expr: KExpr
    val: KExpr
    swizzle: Optional[SwizzleSpec] = None
    coop_threads: int = 0       # >0 if written cooperatively via `for idx = tid; idx < coop_elems; idx += coop_threads`
    coop_elems: int = 0


@dataclass(eq=True)
class KCtaBarrier(KStmt):
    pass


@dataclass(eq=True)
class KMonoidInit(KStmt):
    monoid: MonoidInfo
    state_vars: List[KExpr]     # flat list of state variables (e.g. [m, l, z_tgt])


@dataclass(eq=True)
class KMonoidCombine(KStmt):
    monoid: MonoidInfo
    dst_vars: List[KExpr]
    src_vars: List[KExpr]
    fast_math: bool = False


@dataclass(eq=True)
class KWarpReduce(KStmt):
    monoid: MonoidInfo
    state_vars: List[KExpr]
    active_mask: int = 0xFFFFFFFF
    fast_math: bool = False
    warp_size: int = 32


@dataclass(eq=True)
class KBlockReduce(KStmt):
    """Block-wide monoid reduction across `blk_size` threads using `smem_buf`."""
    monoid: MonoidInfo
    state_vars: List[KExpr]
    smem_buf: str
    blk_size: int
    reduce_mode: str            # 'warp_shfl' | 'smem_tree'
    fast_math: bool = False
    warp_size: int = 32


@dataclass(eq=True)
class KVecLoadPack(KStmt):
    """Loads `vec_width` contiguous elements of `tensor` into scalar lane vars `dst_vars`."""
    tensor: str
    base_offset_u64: KExpr
    vec_idx: KExpr              # index in units of vec_width
    vec_width: int
    dst_vars: List[str]
    aligned_guard: str
    dtype: str = "f32"


@dataclass(eq=True)
class KVecStorePack(KStmt):
    """Stores `vec_width` scalar values into contiguous `tensor` at `vec_idx`."""
    tensor: str
    base_offset_u64: KExpr
    vec_idx: KExpr
    vec_width: int
    vals: List[KExpr]
    aligned_guard: str
    ownership: Optional[OutputOwnership] = None
    dtype: str = "f32"


@dataclass(eq=True)
class KAvx2DotAccum(KStmt):
    """CPU AVX2/FMA strided dot-product accumulation with exact scalar tail."""
    acc_var: KExpr
    lhs_tensor: str
    lhs_offset_u64: KExpr
    rhs_tensor: str
    rhs_offset_u64: KExpr
    k_len: KExpr
    simd_width: int
    prefetch_rhs_next: Optional[KExpr] = None
    lhs_dtype: str = "f32"
    rhs_dtype: str = "f32"


@dataclass(eq=True)
class KTcMmaTile(KStmt):
    """Warp/wavefront Matrix Core MMA (CUDA m16n8k16 / ROCm MFMA) with portable FMA fallback."""
    acc_vars: List[str]          # 4 f32 fragment accumulators [d0, d1, d2, d3]
    smem_a: str                  # f32/u16 SMEM tile A[bm, bk]
    smem_b: str                  # f32/u16 SMEM tile B[bn, bk]
    dtype: str                   # 'bf16' | 'f16'
    bk: int                      # multiple of 16
    warp_m_off: KExpr            # row offset of this warp's 16x8 tile inside sA
    warp_n_off: KExpr            # col offset of this warp's 16x8 tile inside sB
    warp_size: int = 32


@dataclass
class LaunchMeta:
    target: str                 # 'cuda' | 'rocm' | 'cpu'
    grid_expr: Tuple[str, str, str]  # symbolic grid dims in terms of dim symbols, e.g. ('R', '1', '1')
    block_dims: Tuple[int, int, int]
    dynamic_smem_bytes: int
    threads_per_cta: int
    uses_atomic: bool
    atomic_outputs: List[str] = field(default_factory=list)
    warp_size: int = 32


@dataclass
class KernelModule:
    name: str
    target: str                 # 'cuda' | 'rocm' | 'cpu'
    program: BeanProgram
    params: List[Param]         # inputs + outputs in exact ABI order
    dim_args: List[str]         # runtime int dim arguments in exact ABI order
    launch: LaunchMeta
    body: List[KStmt]
    sched_dict: Dict[str, Any]
    q_vec: List[int]
    # Exact lowered output AST expressions (for Lean expression-binding certificate!)
    output_ast_exprs: List[Tuple[str, Any]] = field(default_factory=list)
