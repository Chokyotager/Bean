"""Executable KernelIR — Single Source of Truth for CUDA, CPU, and Lean 4 Analysis.

Every statement and expression in `KernelModule` is directly executable by the generic
CUDA and CPU backends AND directly inspected by `bean_analyze.py` to derive all Lean 4
safety, synchronization, SMEM, swizzle, bank-conflict, bounds, and precision certificates.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union
from bean_ast import BeanProgram, Param
from bean_launch import (
    ArgABIMeta,
    HardwareLaunchLimits,
    LaunchResolutionError,
    SymConst,
    SymExpr,
    default_launch_limits,
    eval_sym_expr,
    parse_sym_expr,
)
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
    offset_u64: KExpr           # Always computed in u64 unless use_i32_offset=True on a CTA-hoisted base pointer!
    dtype: str = "f32"
    vec_width: int = 1
    lane_idx: int = 0           # 0..vec_width-1 when unpacked from a vector load
    aligned_guard: Optional[str] = None
    bound_limit: Optional[str] = None
    use_i32_offset: bool = False
    cache_hint: Optional[str] = None  # None | 'cg' | 'cs' (CUDA sm_80+ __ldcg / __ldcs L2 eviction hint)


@dataclass(eq=True)
class KLoadSmem(KExpr):
    buf_name: str
    slot_expr: Optional[KExpr]
    idx_expr: KExpr
    swizzle: Optional[SwizzleSpec] = None
    width_bytes: int = 4
    dtype: str = "f32"          # 'f32' | 'bf16' | 'f16' | 'i32'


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
class KDeclPtr(KStmt):
    """CTA-hoisted typed slice pointer `const T* __restrict__ name = base_tensor + offset_u64;`."""
    name: str
    base_tensor: str
    offset_u64: KExpr
    dtype: str
    is_const: bool = True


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
    alias_offset_zero: bool = False  # Reuse dynamic SMEM from offset 0 (when prior slabs are dead & barrier-separated)
    alias_byte_offset: Optional[int] = None  # Explicit dynamic SMEM byte offset (e.g. sequential mixed-dtype contract reuse)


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
    use_i32_offset: bool = False


@dataclass(eq=True)
class KStoreSmem(KStmt):
    buf_name: str
    slot_expr: Optional[KExpr]
    idx_expr: KExpr
    val: KExpr
    swizzle: Optional[SwizzleSpec] = None
    coop_threads: int = 0       # >0 if written cooperatively via `for idx = tid; idx < coop_elems; idx += coop_threads`
    coop_elems: int = 0
    dtype: str = "f32"          # 'f32' | 'bf16' | 'f16' | 'i32'


@dataclass(eq=True)
class KAsyncCopyG2S(KStmt):
    """Cooperative 16-byte cp.async.cg global->shared copy with XOR swizzle & alignment/tail fallback.

    On CUDA sm_80+ when `aligned_guard` holds and the 16-byte chunk is fully in-bounds along K,
    emits `cp.async.cg.shared.global` with hardware zero-fill on OOB rows (`row_valid == false`).
    On unaligned pointers, K tails (`col_base + elems_per_16b > col_bound`), `<sm_80` NVIDIA GPUs,
    or ROCm, emits bit-identical synchronous elementwise loads with the exact same swizzle!
    """
    buf_name: str
    slot_expr: Optional[KExpr]
    row_expr: KExpr
    vec_col_expr: KExpr          # 16B chunk index `k8` (in units of 8 for bf16/f16, 4 for f32)
    gmem_tensor: str
    gmem_offset_u64: KExpr       # element offset in GMEM (u64)
    row_valid: KExpr             # boolean predicate: global_row < row_bound
    col_base_expr: KExpr         # global k start index for this 16B chunk
    col_bound_expr: KExpr        # global K dimension bound
    dtype: str                   # 'bf16' | 'f16' | 'f32'
    row_stride_elems: int        # SMEM row stride in elements (BK)
    swz_mask: int = 0            # XOR swizzle mask applied to vec_col: `vec_col ^ (row & swz_mask)`
    aligned_guard: Optional[str] = None
    coop_threads: int = 0
    coop_elems: int = 0
    unpredicated: bool = False   # When True, emits unpredicated 16B cp.async.cg (caller guarantees full in-bounds & 16B alignment)
    use_i32_offset: bool = False
    col_predicated: bool = False # When True, K % elems16 == 0 is guaranteed: emit 16B cp.async.cg with pred = (rv && cb < cbd)


@dataclass(eq=True)
class KAsyncCommit(KStmt):
    """Commits the current batch of `KAsyncCopyG2S` transfers (`cp.async.commit_group`)."""
    pass


@dataclass(eq=True)
class KAsyncWait(KStmt):
    """Waits until at most `wait_groups` committed `cp.async` groups remain in flight."""
    wait_groups: int = 0


@dataclass(eq=True)
class KCtaBarrier(KStmt):
    pass


@dataclass(eq=True)
class KCtaAny(KStmt):
    """CTA-wide hardware predicate OR reduction (`bool dst_var = (__syncthreads_or((int)(pred)) != 0);`).
    Strictly CTA-uniform across all threads in the CTA; used for hoisted tile-skipping and K-tile mask checks."""
    dst_var: str
    pred: KExpr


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
    subwarp_width: int = 0       # 0 = full warp_size; or {4, 8, 16, 32} for disjoint sub-warp butterfly reduction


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
    cache_hint: Optional[str] = None  # None | 'cg' | 'cs' (CUDA sm_80+ __ldcg / __ldcs L2 eviction hint)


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
    use_i32_offset: bool = False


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


@dataclass(eq=True)
class KTcMmaGrid(KStmt):
    """Multi-warp, register-tiled Matrix Core MMA grid (ldmatrix + mma.sync + portable FMA fallback).

    Each warp computes a `(wm_tiles * mma_m) x (wn_tiles * mma_n)` tile using fragment reuse:
    loads `fA[wm_tiles]` and `fB[wn_tiles]` once per K-step from XOR-swizzled native BF16/FP16
    (or f32) SMEM via `ldmatrix.sync.aligned` on sm_80+, then issues `wm_tiles * wn_tiles`
    `mma.sync.aligned.{m16n8k16,m16n8k8}` instructions. Portable `<sm_80` / ROCm fallback uses
    the exact same SMEM swizzle and accumulator bijection.
    """
    acc_array: str               # 3D f32 register array `acc[wm_tiles][wn_tiles][4]`
    smem_a: str                  # SMEM tile A[stages, bm, bk]
    smem_b: str                  # SMEM tile B[stages, bn, bk]
    dtype: str                   # 'bf16' | 'f16'
    smem_dtype: str              # 'bf16' | 'f16' | 'f32'
    bm: int
    bn: int
    bk: int                      # multiple of mma_k
    wm_tiles: int                # warp tiles along M (WM = wm_tiles * mma_m)
    wn_tiles: int                # warp tiles along N (WN = wn_tiles * mma_n)
    warp_m_off: KExpr            # row offset of this warp's WM tile inside sA
    warp_n_off: KExpr            # col offset of this warp's WN tile inside sB
    slot_a: Optional[KExpr] = None
    slot_b: Optional[KExpr] = None
    mma_m: int = 16
    mma_n: int = 8
    mma_k: int = 16              # 16 (m16n8k16) or 8 (m16n8k8)
    swz_mask_a: int = 0          # XOR mask on 8-elem chunks for sA
    swz_mask_b: int = 0          # XOR mask on 8-elem chunks for sB
    use_ldmatrix: bool = True
    frag_reuse: str = "mn"       # 'mn' (outer tm, inner tn) | 'nm' (outer tn, inner tm)
    unroll_k: int = 1
    warp_size: int = 32
    warps_m: int = 1
    warps_n: int = 1
    reg_a_array: Optional[str] = None  # Optional warp-local u32[bk//16][4] packed A fragments (zero SMEM round-trip!)
    trans_b: bool = False              # True when smem_b is row-major [bk, bn] (uses ldmatrix.m8n8.x{2,4}.trans on sm_80+!)
    trans_a: bool = False              # True when smem_a is row-major [bk, bm] (uses ldmatrix.m8n8.x{2,4}.trans on sm_80+!)
    dtype_b: Optional[str] = None      # Optional distinct B dtype for mixed-precision MMA (e.g. f8e4m3 x f8e5m2)
    use_ldmatrix_x4_pingpong: bool = False  # 2-slot u32[2][4] ping-pong B buffer with ldmatrix.x4 / ldmatrix.x4.trans!
    reg_a_from_f32_acc: Optional[str] = None  # Optional in-place packed A inside f32 S_acc[0][tn][0/2] (frees 16 regs!)
    use_cdna_mfma: bool = False        # When True on ROCm, emit #if defined(__gfx90a__)||defined(__gfx942__) native __builtin_amdgcn_mfma_*!
    # Shared-operand dual/multi-contract fusion: additional (acc_array, smem_b, swz_mask_b, trans_b, dtype_b) targets reusing __fA!
    extra_acc_smem_b: Tuple[Tuple[str, str, int, bool, Optional[str]], ...] = ()
    # Bean v0.5.2: Explicit 2:4 structured-sparse MMA (`mma.sp.sync.aligned.m16n8k32` / `m16n8k64` + portable fallback)
    is_sp24: bool = False
    smem_meta: Optional[str] = None    # u32 SMEM tile A_meta[stages, bm, bk // 32]
    sp24_k_meta_stride: int = 0        # bk // 32 (number of u32 metadata words per row per K-tile)


@dataclass(eq=True)
class KTileScan(KStmt):
    """First-class bounded associative prefix scan (sequential, Kogge-Stone, or Blelloch).

    Supports inclusive/exclusive, forward/reverse, segmented (`reset_expr`), tuple/structured
    monoids (`Sum`, `Prod`, `Max`, `Min`, `LinearRecurrence`, `GRNDecay`, `Product(...)`),
    strictly preserving left-to-right noncommutative operand order `(left) o (right)`.
    """
    scan_var: str
    bound_dim: str
    monoid: MonoidInfo
    inclusive: bool
    reverse: bool
    strategy: str                   # 'sequential' | 'kogge_stone' | 'blelloch'
    fast_math: bool
    reset_expr: Optional[KExpr]
    body_stmts: List[KStmt]
    input_exprs: List[KExpr]
    target_names: List[str]
    epilogue_mode: str              # 'per_elem' | 'full_buffer'
    epilogue_var: Optional[str]
    epilogue_stmts: List[KStmt]
    threads_per_cta: int = 256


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
    min_blocks_per_sm: int = 0  # Optional second arg of __launch_bounds__(threads, min_blocks_per_sm)
    # Bean v0.7 structured symbolic extensions (backward-compatible defaults)
    block_expr: Optional[Tuple[Union[str, int, SymExpr], Union[str, int, SymExpr], Union[str, int, SymExpr]]] = None
    smem_expr: Optional[Union[str, int, SymExpr]] = None
    workspace_bytes_expr: Optional[Union[str, int, SymExpr]] = None
    preparation_required: bool = False
    dependencies: Tuple[str, ...] = ()
    arg_abi: Optional[ArgABIMeta] = None

    @property
    def grid_sym_exprs(self) -> Tuple[SymExpr, SymExpr, SymExpr]:
        return (
            parse_sym_expr(self.grid_expr[0]),
            parse_sym_expr(self.grid_expr[1]),
            parse_sym_expr(self.grid_expr[2]),
        )

    @property
    def block_sym_exprs(self) -> Tuple[SymExpr, SymExpr, SymExpr]:
        if self.block_expr is not None:
            return (
                parse_sym_expr(self.block_expr[0]),
                parse_sym_expr(self.block_expr[1]),
                parse_sym_expr(self.block_expr[2]),
            )
        return (
            SymConst(int(self.block_dims[0])),
            SymConst(int(self.block_dims[1])),
            SymConst(int(self.block_dims[2])),
        )

    @property
    def smem_sym_expr(self) -> SymExpr:
        if self.smem_expr is not None:
            return parse_sym_expr(self.smem_expr)
        return SymConst(int(self.dynamic_smem_bytes))

    def free_dims(self) -> Tuple[str, ...]:
        s = set()
        for e in self.grid_sym_exprs:
            s.update(e.free_vars())
        for e in self.block_sym_exprs:
            s.update(e.free_vars())
        s.update(self.smem_sym_expr.free_vars())
        if self.workspace_bytes_expr is not None:
            s.update(parse_sym_expr(self.workspace_bytes_expr).free_vars())
        return tuple(sorted(s))

    def resolve_grid(
        self,
        dims: Mapping[str, int],
        *,
        check_hw_limits: bool = True,
        limits: Optional[HardwareLaunchLimits] = None,
    ) -> Tuple[int, int, int]:
        lim = limits or default_launch_limits(self.target)
        gx, gy, gz = (eval_sym_expr(e, dims) for e in self.grid_sym_exprs)
        if gx < 0 or gy < 0 or gz < 0:
            raise LaunchResolutionError(f"Resolved negative grid dimensions {(gx, gy, gz)} for {self.target}")
        if check_hw_limits:
            if gx > lim.max_grid_x or gy > lim.max_grid_y or gz > lim.max_grid_z:
                raise LaunchResolutionError(
                    f"Resolved grid {(gx, gy, gz)} exceeds {lim.target} hardware limits "
                    f"({lim.max_grid_x}, {lim.max_grid_y}, {lim.max_grid_z})"
                )
        return (gx, gy, gz)

    def resolve_block(
        self,
        dims: Mapping[str, int],
        *,
        check_hw_limits: bool = True,
        limits: Optional[HardwareLaunchLimits] = None,
    ) -> Tuple[int, int, int]:
        lim = limits or default_launch_limits(self.target)
        bx, by, bz = (eval_sym_expr(e, dims) for e in self.block_sym_exprs)
        if bx <= 0 or by <= 0 or bz <= 0:
            raise LaunchResolutionError(f"Block dimensions must be strictly positive, got {(bx, by, bz)}")
        total = bx * by * bz
        if check_hw_limits:
            if bx > lim.max_block_x or by > lim.max_block_y or bz > lim.max_block_z or total > lim.max_threads_per_block:
                raise LaunchResolutionError(
                    f"Resolved block {(bx, by, bz)} (total={total}) exceeds {lim.target} hardware limits "
                    f"(max_block=({lim.max_block_x},{lim.max_block_y},{lim.max_block_z}), max_threads={lim.max_threads_per_block})"
                )
        return (bx, by, bz)

    def resolve_shared_memory(
        self,
        dims: Mapping[str, int],
        *,
        max_smem_bytes: Optional[int] = None,
        limits: Optional[HardwareLaunchLimits] = None,
    ) -> int:
        lim = limits or default_launch_limits(self.target)
        smem = eval_sym_expr(self.smem_sym_expr, dims)
        if smem < 0:
            raise LaunchResolutionError(f"Resolved negative shared memory size {smem} bytes")
        cap = max_smem_bytes if max_smem_bytes is not None else lim.max_shared_memory_bytes
        if smem > cap:
            raise LaunchResolutionError(
                f"Resolved shared memory {smem} bytes exceeds limit {cap} bytes for {lim.target}"
            )
        return smem

    def resolve_workspace_bytes(self, dims: Mapping[str, int]) -> int:
        if self.workspace_bytes_expr is None:
            return 0
        ws = eval_sym_expr(self.workspace_bytes_expr, dims)
        if ws < 0:
            raise LaunchResolutionError(f"Resolved negative workspace size {ws} bytes")
        return ws

    def to_structured_dict(self) -> Dict[str, Any]:
        return {
            "target": self.target,
            "grid": [e.to_dict() for e in self.grid_sym_exprs],
            "grid_expr": list(self.grid_expr),
            "block": [e.to_dict() for e in self.block_sym_exprs],
            "shared_memory": self.smem_sym_expr.to_dict(),
            "threads_per_cta": self.threads_per_cta,
            "uses_atomic": self.uses_atomic,
            "atomic_outputs": list(self.atomic_outputs),
            "warp_size": self.warp_size,
            "preparation_required": self.preparation_required,
            "dependencies": list(self.dependencies),
            "free_dims": list(self.free_dims()),
        }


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
    # Optional capability-gated Hopper sm_90a WGMMA+TMA hook emitted alongside Pattern-4 KIR
    hopper_wgmma_cuda: Optional[str] = None
    # Optional deterministic Split-K Phase-2 reduction+epilogue KernelModule & workspace size expression (P1-11)
    splitk_reduce_km: Optional["KernelModule"] = None
    splitk_workspace_elems_expr: Optional[str] = None
    # Declared runtime dimension assumptions (dim, op, value) from `assume ...` header clauses (v0.5 P0-2)
    assumptions: Tuple[Tuple[str, str, int], ...] = ()
    # Opt-in packed bf16x2/f16x2 ALU intrinsics (__hadd2/__hsub2/__hmul2/__hfma2) on sm_80+ (v0.5 P0-3)
    packed_half_alu: bool = False
