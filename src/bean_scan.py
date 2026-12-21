"""Bean Parallel Algorithms Compiler & Lowering Module (`bean_scan.py`).

Composable, architecture-portable (CUDA sm_61+, ROCm .hip PTX-free wave32/wave64,
CPU OpenMP) code generation + independent Python FP64 reference oracles + evolvable
schedule parameters for:
  1. Parallel Associative Scans (`blelloch`, `kogge_stone`, `warp_shfl`, `block_tree`,
     and multi-CTA `hierarchical` for arbitrary N):
     - `add`, `mul`, `max`, `min`
     - `linear_recurrence`: `(a, b) ∘ (c, d) = (c*a, c*b + d)` (Mamba-2 / Gated DeltaNet / SSMs)
     - `grn_decay`: `(g, x) -> (g, (1 - g)*x)` affine decay recurrence (GRN-v3 / EMA)
     - Segmented variants (`flag_reset`): `(f1, v1) ∘ (f2, v2) = (f1 || f2, f2 ? v2 : v1 ⊕ v2)`
  2. Segmented Reductions (`emit_segmented_reduce`)
  3. Stream Compaction (`emit_stream_compact`): predicate exclusive prefix sum + stable scatter
  4. Parallel Exact TopK (`emit_parallel_topk`): K in 1..64 over arbitrary D with deterministic
     tie-breaking (smaller index wins on equal values, matching `torch.topk(..., sorted=True)`)
  5. Stable LSD Radix Sort (`emit_stable_radix_sort`): 32-bit `u32`, `i32`, IEEE-754 `f32`
     keys + value/index payload, 4-bit or 8-bit digits, deterministic stability
  6. Optional `.gbean` v2 ISA family descriptor (`PARALLEL_ALG_V2_OPS`), opt-in only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bean_ast import BeanCompileError
from bean_gbean_v2 import ISADictionary, ISAOpSpec
from bean_hw import GpuHardwareInfo, validate_wave_size_compat

# ============================================================================
# 1. Constants, Specifications & Evolvable Schedules
# ============================================================================

SCAN_OPS: Tuple[str, ...] = (
    "add",
    "mul",
    "max",
    "min",
    "linear_recurrence",
    "grn_decay",
)
SCAN_DTYPES: Tuple[str, ...] = ("f32", "i32", "u32")
SCAN_STRATEGIES: Tuple[str, ...] = (
    "blelloch",
    "kogge_stone",
    "warp_shfl",
    "block_tree",
    "hierarchical",
)
TARGETS: Tuple[str, ...] = ("cuda", "rocm", "cpu")
VALID_BLOCK_SIZES: Tuple[int, ...] = (32, 64, 128, 256, 512)
VALID_IPT: Tuple[int, ...] = (1, 2, 4)

F32_MAX_FINITE = 3.4028234663852886e38
F32_MIN_FINITE = -3.4028234663852886e38


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    p = 1
    while p < n:
        p <<= 1
    return p


@dataclass(frozen=True)
class ScanSpec:
    """Mathematical specification of a parallel associative scan or segmented reduction."""

    op: str = "add"
    dtype: str = "f32"
    inclusive: bool = True
    segmented: bool = False
    mode: str = "scan"           # "scan" | "seg_reduce"
    name: str = ""

    def __post_init__(self) -> None:
        if self.op not in SCAN_OPS:
            raise BeanCompileError(f"Unsupported scan op {self.op!r}; expected one of {SCAN_OPS}")
        if self.dtype not in SCAN_DTYPES:
            raise BeanCompileError(f"Unsupported scan dtype {self.dtype!r}; expected one of {SCAN_DTYPES}")
        if self.op in ("linear_recurrence", "grn_decay") and self.dtype != "f32":
            raise BeanCompileError(f"Scan op {self.op!r} requires dtype='f32', got {self.dtype!r}")
        if self.mode not in ("scan", "seg_reduce"):
            raise BeanCompileError(f"Unsupported mode {self.mode!r}; expected 'scan' or 'seg_reduce'")
        if self.mode == "seg_reduce" and self.op in ("linear_recurrence", "grn_decay"):
            raise BeanCompileError(f"Segmented reduce supports scalar ops (add/mul/max/min), got {self.op!r}")

    @property
    def is_pair_op(self) -> bool:
        return self.op in ("linear_recurrence", "grn_decay")

    def default_name(self) -> str:
        if self.name:
            return self.name
        seg = "seg_" if (self.segmented or self.mode == "seg_reduce") else ""
        if self.mode == "seg_reduce":
            return f"bean_seg_reduce_{self.op}_{self.dtype}"
        kind = "incl" if self.inclusive else "excl"
        return f"bean_{seg}scan_{self.op}_{self.dtype}_{kind}"


@dataclass(frozen=True)
class ScanSchedule:
    """Evolvable hardware schedule for parallel associative scans."""

    strategy: str = "blelloch"
    inclusive: bool = True
    block_size: int = 256
    items_per_thread: int = 1
    wave_size: int = 32
    bank_pad: bool = True
    omp_threads: int = 0

    def __post_init__(self) -> None:
        if self.strategy not in SCAN_STRATEGIES:
            raise BeanCompileError(
                f"Unsupported scan strategy {self.strategy!r}; expected one of {SCAN_STRATEGIES}"
            )
        if not _is_pow2(self.block_size) or self.block_size < 32 or self.block_size > 1024:
            raise BeanCompileError(
                f"ScanSchedule.block_size must be a power of 2 in 32..1024, got {self.block_size}"
            )
        if self.items_per_thread not in VALID_IPT:
            raise BeanCompileError(
                f"ScanSchedule.items_per_thread must be in {VALID_IPT}, got {self.items_per_thread}"
            )
        if self.wave_size not in (1, 32, 64):
            raise BeanCompileError(f"ScanSchedule.wave_size must be 1, 32, or 64, got {self.wave_size}")

    def validate(self, target: str, hw: Optional[GpuHardwareInfo] = None) -> None:
        if target not in TARGETS:
            raise BeanCompileError(f"Unsupported target {target!r}; expected one of {TARGETS}")
        if target in ("cuda", "rocm"):
            ws_err = validate_wave_size_compat(
                target, self.wave_size, hw.supported_wave_sizes if (hw and hw.supported_wave_sizes) else None
            )
            if ws_err is not None:
                raise BeanCompileError(ws_err)
            if self.block_size < self.wave_size or (self.block_size % self.wave_size) != 0:
                raise BeanCompileError(
                    f"block_size={self.block_size} must be a positive multiple of wave_size={self.wave_size}"
                )
            if self.block_size // self.wave_size > self.wave_size:
                raise BeanCompileError(
                    f"block_size={self.block_size} has {self.block_size // self.wave_size} warps "
                    f"> wave_size={self.wave_size}"
                )
            if hw is not None and self.block_size > hw.max_threads_per_cta:
                raise BeanCompileError(
                    f"block_size={self.block_size} exceeds hardware max_threads_per_cta={hw.max_threads_per_cta}"
                )

    def to_vector(self) -> List[int]:
        """Encode schedule as a compact integer vector for Bean evolutionary search."""
        return [
            SCAN_STRATEGIES.index(self.strategy),
            1 if self.inclusive else 0,
            VALID_BLOCK_SIZES.index(self.block_size) if self.block_size in VALID_BLOCK_SIZES else 3,
            VALID_IPT.index(self.items_per_thread),
            1 if self.bank_pad else 0,
        ]

    @classmethod
    def from_vector(
        cls,
        vec: Sequence[int],
        *,
        inclusive: Optional[bool] = None,
        wave_size: int = 32,
    ) -> ScanSchedule:
        s_idx = int(vec[0]) % len(SCAN_STRATEGIES)
        inc = bool(vec[1] & 1) if inclusive is None else inclusive
        b_idx = int(vec[2]) % len(VALID_BLOCK_SIZES)
        bs = VALID_BLOCK_SIZES[b_idx]
        if wave_size == 64 and bs < 64:
            bs = 64
        ipt = VALID_IPT[int(vec[3]) % len(VALID_IPT)]
        pad = bool(vec[4] & 1) if len(vec) > 4 else True
        return cls(
            strategy=SCAN_STRATEGIES[s_idx],
            inclusive=inc,
            block_size=bs,
            items_per_thread=ipt,
            wave_size=wave_size,
            bank_pad=pad,
        )

    @staticmethod
    def schedule_space(target: str = "cuda", wave_size: int = 32) -> Dict[str, Tuple[Any, ...]]:
        bs = tuple(b for b in VALID_BLOCK_SIZES if b >= wave_size) if target in ("cuda", "rocm") else VALID_BLOCK_SIZES
        return {
            "strategy": SCAN_STRATEGIES,
            "block_size": bs,
            "items_per_thread": VALID_IPT,
            "bank_pad": (False, True),
        }


@dataclass(frozen=True)
class TopKSpec:
    k: int
    largest: bool = True
    name: str = ""

    def __post_init__(self) -> None:
        if not (1 <= self.k <= 64):
            raise BeanCompileError(f"TopKSpec.k must be in 1..64, got {self.k}")

    def default_name(self) -> str:
        if self.name:
            return self.name
        direction = "largest" if self.largest else "smallest"
        return f"bean_topk_{direction}_k{self.k}"


@dataclass(frozen=True)
class TopKSchedule:
    block_size: int = 256
    wave_size: int = 32

    def __post_init__(self) -> None:
        if not _is_pow2(self.block_size) or self.block_size < 64 or self.block_size > 1024:
            raise BeanCompileError(f"TopKSchedule.block_size must be a power of 2 in 64..1024, got {self.block_size}")


@dataclass(frozen=True)
class RadixSortSpec:
    key_dtype: str = "u32"       # "u32" | "i32" | "f32"
    descending: bool = False
    radix_bits: int = 4          # 4 or 8
    name: str = ""

    def __post_init__(self) -> None:
        if self.key_dtype not in ("u32", "i32", "f32"):
            raise BeanCompileError(f"RadixSortSpec.key_dtype must be u32/i32/f32, got {self.key_dtype!r}")
        if self.radix_bits not in (4, 8):
            raise BeanCompileError(f"RadixSortSpec.radix_bits must be 4 or 8, got {self.radix_bits}")

    def default_name(self) -> str:
        if self.name:
            return self.name
        order = "desc" if self.descending else "asc"
        return f"bean_radix_sort_{self.key_dtype}_{order}_b{self.radix_bits}"


@dataclass(frozen=True)
class RadixSortSchedule:
    block_size: int = 256
    wave_size: int = 32

    def __post_init__(self) -> None:
        if not _is_pow2(self.block_size) or self.block_size < 64 or self.block_size > 1024:
            raise BeanCompileError(f"RadixSortSchedule.block_size must be a power of 2 in 64..1024, got {self.block_size}")


@dataclass(frozen=True)
class EmittedKernelBundle:
    """Generated source code and ABI/launch metadata for a parallel algorithm."""

    name: str
    target: str
    code: str
    entry_fn: str
    device_kernels: Tuple[str, ...] = ()
    is_multi_pass: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# 2. Optional `.gbean` v2 ISA Family Descriptor (`PARALLEL_ALG_V2_OPS`)
# ============================================================================

PARALLEL_ALG_OPTIONAL_FAMILY = "parallel_alg_ext"

PARALLEL_ALG_V2_OPS: Tuple[ISAOpSpec, ...] = (
    ISAOpSpec("scan_incl",      "parallel_alg", 106, 0.7, optional_family=PARALLEL_ALG_OPTIONAL_FAMILY),
    ISAOpSpec("scan_excl",      "parallel_alg", 107, 0.7, optional_family=PARALLEL_ALG_OPTIONAL_FAMILY),
    ISAOpSpec("seg_scan",       "parallel_alg", 108, 0.6, optional_family=PARALLEL_ALG_OPTIONAL_FAMILY),
    ISAOpSpec("seg_reduce",     "parallel_alg", 109, 0.6, optional_family=PARALLEL_ALG_OPTIONAL_FAMILY),
    ISAOpSpec("stream_compact", "parallel_alg", 110, 0.5, optional_family=PARALLEL_ALG_OPTIONAL_FAMILY),
    ISAOpSpec("radix_sort",     "parallel_alg", 111, 0.5, optional_family=PARALLEL_ALG_OPTIONAL_FAMILY),
    ISAOpSpec("lin_recur_scan", "parallel_alg", 112, 0.6, optional_family=PARALLEL_ALG_OPTIONAL_FAMILY),
)

PARALLEL_ALG_V2_OP_MAP: Dict[str, ISAOpSpec] = {sp.name: sp for sp in PARALLEL_ALG_V2_OPS}


def register_parallel_alg_v2_ops(
    isa_dict: Optional[ISADictionary] = None,
    *,
    ops: Optional[Sequence[str]] = None,
    active: bool = True,
) -> Dict[str, int]:
    """Opt-in registration of `PARALLEL_ALG_V2_OPS` into `.gbean` v2 catalog and optional `ISADictionary`.

    NEVER invoked at module import time so default `.gbean` v2 genome spaces remain unchanged.
    """
    import bean_gbean_v2 as g2

    selected = list(PARALLEL_ALG_V2_OPS) if ops is None else [PARALLEL_ALG_V2_OP_MAP[n] for n in ops]
    for sp in selected:
        if sp.name not in g2.UNIVERSAL_ISA_V2:
            g2.UNIVERSAL_ISA_V2[sp.name] = sp
        if sp.default_id not in g2.UNIVERSAL_ISA_BY_DEFAULT_ID:
            g2.UNIVERSAL_ISA_BY_DEFAULT_ID[sp.default_id] = sp
        fam = g2.OPTIONAL_ISA_FAMILIES.get(PARALLEL_ALG_OPTIONAL_FAMILY, ())
        if sp.name not in fam:
            g2.OPTIONAL_ISA_FAMILIES[PARALLEL_ALG_OPTIONAL_FAMILY] = fam + (sp.name,)
        cat = g2.ISA_CATEGORIES.get(sp.category, ())
        if sp.name not in cat:
            g2.ISA_CATEGORIES[sp.category] = cat + (sp.name,)

    assigned: Dict[str, int] = {}
    if isa_dict is not None:
        for sp in selected:
            existing = isa_dict.find_local_id(sp.name, active_only=False)
            if existing is not None:
                isa_dict.entries[existing].active = active
                assigned[sp.name] = existing
            else:
                lid = isa_dict.add_entry(sp.name, weight=sp.default_weight, active=active)
                assigned[sp.name] = lid
    else:
        for sp in selected:
            assigned[sp.name] = sp.default_id
    return assigned


# ============================================================================
# 3. Independent Python FP64 / Exact Integer Reference Oracles
# ============================================================================

def _u32_wrap(x: int) -> int:
    return int(x) & 0xFFFFFFFF


def _i32_wrap(x: int) -> int:
    v = int(x) & 0xFFFFFFFF
    return v - 0x100000000 if (v & 0x80000000) else v


def _f32_to_sortable_u32(val: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if u == 0x80000000:
        u = 0
    mask = 0xFFFFFFFF if (u & 0x80000000) else 0x80000000
    return u ^ mask


def _scalar_identity(op: str, dtype: str) -> Any:
    if op == "add":
        return 0.0 if dtype == "f32" else 0
    if op == "mul":
        return 1.0 if dtype == "f32" else 1
    if op == "max":
        if dtype == "f32":
            return F32_MIN_FINITE
        return -2147483648 if dtype == "i32" else 0
    if op == "min":
        if dtype == "f32":
            return F32_MAX_FINITE
        return 2147483647 if dtype == "i32" else 0xFFFFFFFF
    raise BeanCompileError(f"Unknown scalar op {op!r}")


def _scalar_combine(op: str, dtype: str, x: Any, y: Any) -> Any:
    if dtype == "f32":
        fx, fy = float(x), float(y)
        if op == "add":
            return fx + fy
        if op == "mul":
            return fx * fy
        if op == "max":
            return fx if fx >= fy else fy
        if op == "min":
            return fx if fx <= fy else fy
    elif dtype == "i32":
        ix, iy = int(x), int(y)
        if op == "add":
            return _i32_wrap(ix + iy)
        if op == "mul":
            return _i32_wrap(ix * iy)
        if op == "max":
            return ix if ix >= iy else iy
        if op == "min":
            return ix if ix <= iy else iy
    elif dtype == "u32":
        ux, uy = _u32_wrap(x), _u32_wrap(y)
        if op == "add":
            return _u32_wrap(ux + uy)
        if op == "mul":
            return _u32_wrap(ux * uy)
        if op == "max":
            return ux if ux >= uy else uy
        if op == "min":
            return ux if ux <= uy else uy
    raise BeanCompileError(f"Unsupported scalar op/dtype {op}/{dtype}")


def ref_scan(
    spec: ScanSpec,
    data: Sequence[Any],
    *,
    data_b: Optional[Sequence[Any]] = None,
    flags: Optional[Sequence[int]] = None,
    batch_size: int = 1,
) -> List[Any]:
    """Independent Python FP64 / exact-integer sequential left-fold oracle for any `ScanSpec`.

    For `linear_recurrence`: `data` is `A` (decay/transition), `data_b` is `B` (input),
    computing `h_t = a_t * h_{t-1} + b_t` (with `h_{-1} = 0`, reset on `flags[t] != 0` when segmented).
    For `grn_decay`: `data` is `G` (gate/decay), `data_b` is `X` (value),
    lifting `(g_t, x_t) -> (g_t, (1 - g_t) * x_t)` and running exact affine recurrence.
    """
    total = len(data)
    if batch_size <= 0 or (total % batch_size) != 0:
        raise BeanCompileError(f"Invalid batch_size={batch_size} for len={total}")
    n = total // batch_size
    if spec.is_pair_op and data_b is None:
        raise BeanCompileError(f"Op {spec.op!r} requires both `data` and `data_b`")
    if spec.segmented and flags is None:
        raise BeanCompileError("Segmented scan requires `flags`")

    out: List[Any] = [0] * total
    for b in range(batch_size):
        off = b * n
        if spec.is_pair_op:
            acc_a = 1.0
            acc_b = 0.0
            for i in range(n):
                idx = off + i
                a_i = float(data[idx])
                x_i = float(data_b[idx])  # type: ignore[index]
                b_i = ((1.0 - a_i) * x_i) if spec.op == "grn_decay" else x_i
                flg = bool(flags[idx]) if (spec.segmented and flags is not None) else False
                if not spec.inclusive:
                    out[idx] = 0.0 if flg else acc_b
                if flg:
                    acc_a = a_i
                    acc_b = b_i
                else:
                    acc_a = a_i * acc_a
                    acc_b = a_i * acc_b + b_i
                if spec.inclusive:
                    out[idx] = acc_b
        else:
            ident = _scalar_identity(spec.op, spec.dtype)
            acc = ident
            for i in range(n):
                idx = off + i
                v = float(data[idx]) if spec.dtype == "f32" else (
                    _i32_wrap(data[idx]) if spec.dtype == "i32" else _u32_wrap(data[idx])
                )
                flg = bool(flags[idx]) if (spec.segmented and flags is not None) else False
                if not spec.inclusive:
                    out[idx] = ident if flg else acc
                if flg:
                    acc = v
                else:
                    acc = _scalar_combine(spec.op, spec.dtype, acc, v)
                if spec.inclusive:
                    out[idx] = acc
    return out


def ref_segmented_reduce(
    op: str,
    dtype: str,
    values: Sequence[Any],
    flags: Sequence[int],
) -> List[Any]:
    """Exact sequential reference for segmented reduction (element 0 always begins segment 0)."""
    n = len(values)
    if n == 0:
        return []
    out: List[Any] = []
    acc: Any = None
    for i in range(n):
        v = float(values[i]) if dtype == "f32" else (
            _i32_wrap(values[i]) if dtype == "i32" else _u32_wrap(values[i])
        )
        if i == 0 or flags[i] != 0:
            if acc is not None:
                out.append(acc)
            acc = v
        else:
            acc = _scalar_combine(op, dtype, acc, v)
    if acc is not None:
        out.append(acc)
    return out


def ref_stream_compact(values: Sequence[Any], pred: Sequence[int]) -> Tuple[List[Any], List[int]]:
    """Exact reference for predicate-driven stream compaction preserving relative order."""
    out_vals: List[Any] = []
    out_idxs: List[int] = []
    for i, (v, p) in enumerate(zip(values, pred)):
        if int(p) != 0:
            out_vals.append(v)
            out_idxs.append(i)
    return out_vals, out_idxs


def ref_topk(
    values: Sequence[float],
    k: int,
    *,
    batch_size: int = 1,
    largest: bool = True,
) -> Tuple[List[float], List[int]]:
    """Exact Top-K reference with deterministic tie-breaking (smaller index wins on equal values)."""
    total = len(values)
    if batch_size <= 0 or (total % batch_size) != 0:
        raise BeanCompileError(f"Invalid batch_size={batch_size} for len={total}")
    d = total // batch_size
    if k > d:
        raise BeanCompileError(f"k={k} exceeds row dimension D={d}")
    out_v: List[float] = []
    out_i: List[int] = []
    for b in range(batch_size):
        row = [(float(values[b * d + j]), j) for j in range(d)]
        # Python's Timsort is stable; explicit key guarantees deterministic tie-break
        if largest:
            row.sort(key=lambda p: (-p[0], p[1]))
        else:
            row.sort(key=lambda p: (p[0], p[1]))
        for v, idx in row[:k]:
            out_v.append(v)
            out_i.append(idx)
    return out_v, out_i


def ref_radix_sort(
    keys: Sequence[Any],
    vals: Optional[Sequence[int]] = None,
    *,
    key_dtype: str = "u32",
    descending: bool = False,
) -> Tuple[List[Any], List[int]]:
    """Exact stable radix sort reference preserving original index order on equal keys."""
    n = len(keys)
    payload = list(range(n)) if vals is None else [int(v) for v in vals]

    def _sort_key(item: Tuple[int, Any, int]) -> Tuple[int, int]:
        orig_i, k, _ = item
        if key_dtype == "u32":
            sk = _u32_wrap(k)
        elif key_dtype == "i32":
            sk = _u32_wrap(_i32_wrap(k) ^ 0x80000000)
        elif key_dtype == "f32":
            sk = _f32_to_sortable_u32(float(k))
        else:
            raise BeanCompileError(f"Unsupported key_dtype {key_dtype!r}")
        if descending:
            sk = _u32_wrap(~sk)
        return (sk, orig_i)

    items = [(i, keys[i], payload[i]) for i in range(n)]
    items.sort(key=_sort_key)
    return [x[1] for x in items], [x[2] for x in items]


# ============================================================================
# 4. Portable C++ / CUDA / ROCm Codegen Primitives
# ============================================================================

def _c_scalar_type(dtype: str) -> str:
    if dtype == "f32":
        return "float"
    if dtype == "i32":
        return "int"
    if dtype == "u32":
        return "unsigned int"
    raise BeanCompileError(f"Unsupported dtype {dtype!r}")


def _gpu_header(target: str, wave_size: int) -> str:
    """Common portable header for CUDA (.cu, NVRTC & nvcc) and ROCm (.hip, PTX-free)."""
    if target == "cuda":
        return f"""// Auto-generated by Bean Parallel Algorithms (`bean_scan.py`) — Target: CUDA (sm_61+)
#if !defined(__CUDACC_RTC__)
#include <cuda_runtime.h>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#endif

#define BEAN_WAVE_SIZE 32
#define BEAN_HOST_DEV __host__ __device__ __forceinline__
#define BEAN_DEV __device__ __forceinline__

static BEAN_DEV float bean_shfl_up_f32(float v, int delta) {{
    return __shfl_up_sync(0xFFFFFFFFu, v, delta);
}}
static BEAN_DEV int bean_shfl_up_i32(int v, int delta) {{
    return __shfl_up_sync(0xFFFFFFFFu, v, delta);
}}
static BEAN_DEV unsigned int bean_shfl_up_u32(unsigned int v, int delta) {{
    return __shfl_up_sync(0xFFFFFFFFu, v, delta);
}}
static BEAN_DEV unsigned int bean_f32_to_u32_bits(float f) {{
    return __float_as_uint(f);
}}
"""
    if target == "rocm":
        return f"""// Auto-generated by Bean Parallel Algorithms (`bean_scan.py`) — Target: ROCm HIP (wave{wave_size}, PTX-free)
#include <hip/hip_runtime.h>
#include <cstring>
#include <cstdint>
#include <cstdlib>

#define BEAN_WAVE_SIZE {wave_size}
#define BEAN_HOST_DEV __host__ __device__ __forceinline__
#define BEAN_DEV __device__ __forceinline__

static BEAN_DEV float bean_shfl_up_f32(float v, int delta) {{
    return __shfl_up(v, delta, BEAN_WAVE_SIZE);
}}
static BEAN_DEV int bean_shfl_up_i32(int v, int delta) {{
    return __shfl_up(v, delta, BEAN_WAVE_SIZE);
}}
static BEAN_DEV unsigned int bean_shfl_up_u32(unsigned int v, int delta) {{
    return __shfl_up(v, delta, BEAN_WAVE_SIZE);
}}
static BEAN_DEV unsigned int bean_f32_to_u32_bits(float f) {{
    return __float_as_uint(f);
}}
"""
    raise BeanCompileError(f"Expected GPU target, got {target!r}")


def _gpu_rt_api(target: str) -> Dict[str, str]:
    if target == "cuda":
        return {
            "malloc": "cudaMalloc",
            "free": "cudaFree",
            "memcpy": "cudaMemcpy",
            "d2d": "cudaMemcpyDeviceToDevice",
            "d2h": "cudaMemcpyDeviceToHost",
            "memset": "cudaMemset",
            "sync": "cudaDeviceSynchronize",
            "err": "cudaError_t",
            "ok": "cudaSuccess",
            "last_err": "cudaGetLastError",
        }
    return {
        "malloc": "hipMalloc",
        "free": "hipFree",
        "memcpy": "hipMemcpy",
        "d2d": "hipMemcpyDeviceToDevice",
        "d2h": "hipMemcpyDeviceToHost",
        "memset": "hipMemset",
        "sync": "hipDeviceSynchronize",
        "err": "hipError_t",
        "ok": "hipSuccess",
        "last_err": "hipGetLastError",
    }


def _scan_elem_defs(spec: ScanSpec, qualifier: str, is_gpu: bool) -> str:
    """Emit `ScanElem`, `elem_id()`, `elem_op(x, y)`, and (for GPU) `shfl_up_elem(e, delta)`."""
    ctype = _c_scalar_type(spec.dtype)
    if spec.is_pair_op:
        fields = "    float a;\n    float b;\n"
        if spec.segmented:
            fields += "    int f;\n"
        id_body = "{1.0f, 0.0f, 0}" if spec.segmented else "{1.0f, 0.0f}"
        if spec.segmented:
            op_body = """    ScanElem r;
    r.f = (x.f | y.f);
    if (y.f) { r.a = y.a; r.b = y.b; }
    else     { r.a = y.a * x.a; r.b = y.a * x.b + y.b; }
    return r;"""
        else:
            op_body = """    ScanElem r;
    r.a = y.a * x.a;
    r.b = y.a * x.b + y.b;
    return r;"""
        shfl_body = """    ScanElem r;
    r.a = bean_shfl_up_f32(e.a, delta);
    r.b = bean_shfl_up_f32(e.b, delta);
""" + ("    r.f = bean_shfl_up_i32(e.f, delta);\n" if spec.segmented else "") + "    return r;"
    else:
        if spec.op == "add":
            ident_lit = "0.0f" if spec.dtype == "f32" else ("0" if spec.dtype == "i32" else "0u")
            comb_expr = "(x.v + y.v)"
        elif spec.op == "mul":
            ident_lit = "1.0f" if spec.dtype == "f32" else ("1" if spec.dtype == "i32" else "1u")
            comb_expr = "(x.v * y.v)"
        elif spec.op == "max":
            ident_lit = (
                "-3.4028234663852886e38f" if spec.dtype == "f32"
                else ("(-2147483647 - 1)" if spec.dtype == "i32" else "0u")
            )
            comb_expr = "((x.v >= y.v) ? x.v : y.v)"
        else:  # min
            ident_lit = (
                "3.4028234663852886e38f" if spec.dtype == "f32"
                else ("2147483647" if spec.dtype == "i32" else "0xFFFFFFFFu")
            )
            comb_expr = "((x.v <= y.v) ? x.v : y.v)"

        fields = f"    {ctype} v;\n"
        if spec.segmented:
            fields += "    int f;\n"
        id_body = f"{{{ident_lit}, 0}}" if spec.segmented else f"{{{ident_lit}}}"
        if spec.segmented:
            op_body = f"""    ScanElem r;
    r.f = (x.f | y.f);
    r.v = y.f ? y.v : {comb_expr};
    return r;"""
        else:
            op_body = f"""    ScanElem r;
    r.v = {comb_expr};
    return r;"""
        shfl_fn = {"f32": "bean_shfl_up_f32", "i32": "bean_shfl_up_i32", "u32": "bean_shfl_up_u32"}[spec.dtype]
        shfl_body = (
            f"    ScanElem r;\n    r.v = {shfl_fn}(e.v, delta);\n"
            + ("    r.f = bean_shfl_up_i32(e.f, delta);\n" if spec.segmented else "")
            + "    return r;"
        )

    code = f"""struct ScanElem {{
{fields}}};

static {qualifier} ScanElem elem_id() {{
    ScanElem e = {id_body};
    return e;
}}

static {qualifier} ScanElem elem_op(ScanElem x, ScanElem y) {{
{op_body}
}}
"""
    if is_gpu:
        code += f"""
static BEAN_DEV ScanElem shfl_up_elem(ScanElem e, int delta) {{
{shfl_body}
}}
"""
    return code


def _scan_block_device_helper(strategy: str, block_size: int, wave_size: int, bank_pad: bool) -> str:
    """Emit device helper `block_scan_excl(ScanElem val, ScanElem *out_total)` returning
    the exclusive prefix across `block_size` threads and writing the full block aggregate to `*out_total`.
    All strategies preserve exact non-commutative operator order and are 0-race / 0-synccheck clean!
    """
    if strategy == "blelloch" or strategy == "hierarchical":
        pad_macro = "(idx + ((idx) >> 5))" if bank_pad else "(idx)"
        smem_len = (block_size + (block_size >> 5) + 1) if bank_pad else (block_size + 1)
        return f"""#define BEAN_SMEM_IDX(idx) {pad_macro}
static BEAN_DEV ScanElem block_scan_excl(ScanElem val, ScanElem *out_total) {{
    __shared__ ScanElem s_buf[{smem_len}];
    __shared__ ScanElem s_tot;
    const int tid = threadIdx.x;
    s_buf[BEAN_SMEM_IDX(tid)] = val;
    __syncthreads();
    // Up-sweep phase
    for (int d = 1; d < {block_size}; d <<= 1) {{
        int step = d << 1;
        if (tid < ({block_size} / step)) {{
            int ai = step * tid + d - 1;
            int bi = step * tid + step - 1;
            s_buf[BEAN_SMEM_IDX(bi)] = elem_op(s_buf[BEAN_SMEM_IDX(ai)], s_buf[BEAN_SMEM_IDX(bi)]);
        }}
        __syncthreads();
    }}
    if (tid == 0) {{
        s_tot = s_buf[BEAN_SMEM_IDX({block_size} - 1)];
        s_buf[BEAN_SMEM_IDX({block_size} - 1)] = elem_id();
    }}
    __syncthreads();
    // Down-sweep phase
    for (int d = ({block_size} >> 1); d >= 1; d >>= 1) {{
        int step = d << 1;
        if (tid < ({block_size} / step)) {{
            int ai = step * tid + d - 1;
            int bi = step * tid + step - 1;
            ScanElem left = s_buf[BEAN_SMEM_IDX(ai)];
            ScanElem pref = s_buf[BEAN_SMEM_IDX(bi)];
            s_buf[BEAN_SMEM_IDX(ai)] = pref;
            s_buf[BEAN_SMEM_IDX(bi)] = elem_op(pref, left);
        }}
        __syncthreads();
    }}
    ScanElem excl = s_buf[BEAN_SMEM_IDX(tid)];
    *out_total = s_tot;
    __syncthreads();
    return excl;
}}
"""
    if strategy == "kogge_stone":
        return f"""static BEAN_DEV ScanElem block_scan_excl(ScanElem val, ScanElem *out_total) {{
    // Double-buffered (ping-pong) Kogge-Stone: zero WAR/RAW shared-memory races!
    __shared__ ScanElem s_ping[{block_size}];
    __shared__ ScanElem s_pong[{block_size}];
    const int tid = threadIdx.x;
    s_ping[tid] = val;
    __syncthreads();
    ScanElem *src = s_ping;
    ScanElem *dst = s_pong;
    for (int off = 1; off < {block_size}; off <<= 1) {{
        ScanElem cur = src[tid];
        if (tid >= off) {{
            cur = elem_op(src[tid - off], cur);
        }}
        dst[tid] = cur;
        __syncthreads();
        ScanElem *tmp = src; src = dst; dst = tmp;
    }}
    ScanElem excl = (tid == 0) ? elem_id() : src[tid - 1];
    *out_total = src[{block_size} - 1];
    __syncthreads();
    return excl;
}}
"""
    if strategy == "warp_shfl":
        num_warps = block_size // wave_size
        return f"""static BEAN_DEV ScanElem block_scan_excl(ScanElem val, ScanElem *out_total) {{
    __shared__ ScanElem s_warp[{num_warps}];
    __shared__ ScanElem s_shift[{block_size}];
    const int tid = threadIdx.x;
    const int lane = tid & (BEAN_WAVE_SIZE - 1);
    const int wid = tid / BEAN_WAVE_SIZE;
    // Intra-warp Hillis-Steele shuffle scan (unconditional shuffles for synccheck safety)
    ScanElem v = val;
    for (int off = 1; off < BEAN_WAVE_SIZE; off <<= 1) {{
        ScanElem up = shfl_up_elem(v, off);
        if (lane >= off) {{
            v = elem_op(up, v);
        }}
    }}
    if (lane == BEAN_WAVE_SIZE - 1) {{
        s_warp[wid] = v;
    }}
    __syncthreads();
    // Warp 0 scans warp aggregates
    if (wid == 0) {{
        ScanElem wv = (lane < {num_warps}) ? s_warp[lane] : elem_id();
        for (int off = 1; off < BEAN_WAVE_SIZE; off <<= 1) {{
            ScanElem up = shfl_up_elem(wv, off);
            if (lane >= off) {{
                wv = elem_op(up, wv);
            }}
        }}
        if (lane < {num_warps}) {{
            s_warp[lane] = wv;
        }}
    }}
    __syncthreads();
    ScanElem incl = (wid > 0) ? elem_op(s_warp[wid - 1], v) : v;
    s_shift[tid] = incl;
    __syncthreads();
    ScanElem excl = (tid == 0) ? elem_id() : s_shift[tid - 1];
    *out_total = s_warp[{num_warps} - 1];
    __syncthreads();
    return excl;
}}
"""
    if strategy == "block_tree":
        sub = 16 if block_size >= 64 else 8
        groups = block_size // sub
        return f"""static BEAN_DEV ScanElem block_scan_excl(ScanElem val, ScanElem *out_total) {{
    // Two-level shared-memory tree scan (wave-size independent, zero warp-shuffle dependency)
    __shared__ ScanElem s_a[{block_size}];
    __shared__ ScanElem s_b[{block_size}];
    __shared__ ScanElem s_ga[{groups}];
    __shared__ ScanElem s_gb[{groups}];
    const int tid = threadIdx.x;
    const int g = tid / {sub};
    const int local_id = tid % {sub};
    s_a[tid] = val;
    __syncthreads();
    // Level 1: intra-subgroup inclusive scan
    ScanElem *src = s_a;
    ScanElem *dst = s_b;
    for (int off = 1; off < {sub}; off <<= 1) {{
        ScanElem cur = src[tid];
        if (local_id >= off) {{
            cur = elem_op(src[tid - off], cur);
        }}
        dst[tid] = cur;
        __syncthreads();
        ScanElem *tmp = src; src = dst; dst = tmp;
    }}
    ScanElem sub_incl = src[tid];
    if (local_id == {sub} - 1) {{
        s_ga[g] = sub_incl;
    }}
    __syncthreads();
    // Level 2: inter-subgroup inclusive scan
    ScanElem *gsrc = s_ga;
    ScanElem *gdst = s_gb;
    for (int off = 1; off < {groups}; off <<= 1) {{
        if (tid < {groups}) {{
            ScanElem cur = gsrc[tid];
            if (tid >= off) {{
                cur = elem_op(gsrc[tid - off], cur);
            }}
            gdst[tid] = cur;
        }}
        __syncthreads();
        ScanElem *tmp = gsrc; gsrc = gdst; gdst = tmp;
    }}
    // Level 3: combine group prefix + shift for exclusive
    ScanElem full_incl = (g > 0) ? elem_op(gsrc[g - 1], sub_incl) : sub_incl;
    s_a[tid] = full_incl;
    __syncthreads();
    ScanElem excl = (tid == 0) ? elem_id() : s_a[tid - 1];
    *out_total = gsrc[{groups} - 1];
    __syncthreads();
    return excl;
}}
"""
    raise BeanCompileError(f"Unknown scan strategy {strategy!r}")


# ============================================================================
# 5. Parallel Associative Scan Emitter (`emit_scan`)
# ============================================================================

def emit_scan(
    spec: ScanSpec,
    schedule: Optional[ScanSchedule] = None,
    *,
    target: str = "cuda",
    hw: Optional[GpuHardwareInfo] = None,
) -> EmittedKernelBundle:
    """Emit CPU OpenMP, CUDA `.cu`, or ROCm `.hip` code for any associative/segmented scan."""
    sched = schedule or ScanSchedule(
        strategy="blelloch",
        inclusive=spec.inclusive,
        block_size=256 if target != "rocm" else 256,
        items_per_thread=1,
        wave_size=1 if target == "cpu" else (hw.wave_size if hw else (64 if target == "rocm" else 32)),
    )
    if sched.inclusive != spec.inclusive:
        sched = ScanSchedule(
            strategy=sched.strategy,
            inclusive=spec.inclusive,
            block_size=sched.block_size,
            items_per_thread=sched.items_per_thread,
            wave_size=sched.wave_size,
            bank_pad=sched.bank_pad,
            omp_threads=sched.omp_threads,
        )
    sched.validate(target, hw)
    kname = spec.default_name()
    ctype = _c_scalar_type(spec.dtype)

    if target == "cpu":
        return _emit_scan_cpu(spec, sched, kname, ctype)
    if sched.strategy == "hierarchical":
        return _emit_scan_gpu_hierarchical(spec, sched, target, kname, ctype)
    return _emit_scan_gpu_single_cta(spec, sched, target, kname, ctype)


def _scan_param_signature(spec: ScanSpec, ctype: str, const_in: bool = True) -> Tuple[str, str]:
    c_kw = "const " if const_in else ""
    if spec.is_pair_op:
        params = [f"{c_kw}float* __restrict__ in_a", f"{c_kw}float* __restrict__ in_b"]
        call_args = ["in_a", "in_b"]
    else:
        params = [f"{c_kw}{ctype}* __restrict__ in_x"]
        call_args = ["in_x"]
    if spec.segmented:
        params.append(f"{c_kw}int* __restrict__ flags")
        call_args.append("flags")
    params.append(f"{ctype}* __restrict__ out")
    call_args.append("out")
    params.extend(["int B", "int N"])
    call_args.extend(["B", "N"])
    return ", ".join(params), ", ".join(call_args)


def _emit_load_elem_stmt(spec: ScanSpec, idx_expr: str) -> str:
    if spec.op == "linear_recurrence":
        if spec.segmented:
            return f"ScanElem{{in_a[{idx_expr}], in_b[{idx_expr}], (flags[{idx_expr}] != 0) ? 1 : 0}}"
        return f"ScanElem{{in_a[{idx_expr}], in_b[{idx_expr}]}}"
    if spec.op == "grn_decay":
        if spec.segmented:
            return f"ScanElem{{in_a[{idx_expr}], (1.0f - in_a[{idx_expr}]) * in_b[{idx_expr}], (flags[{idx_expr}] != 0) ? 1 : 0}}"
        return f"ScanElem{{in_a[{idx_expr}], (1.0f - in_a[{idx_expr}]) * in_b[{idx_expr}]}}"
    if spec.segmented:
        return f"ScanElem{{in_x[{idx_expr}], (flags[{idx_expr}] != 0) ? 1 : 0}}"
    return f"ScanElem{{in_x[{idx_expr}]}}"


def _extract_out_expr(spec: ScanSpec, var: str) -> str:
    return f"{var}.b" if spec.is_pair_op else f"{var}.v"


def _emit_scan_cpu(spec: ScanSpec, sched: ScanSchedule, kname: str, ctype: str) -> EmittedKernelBundle:
    params_sig, _ = _scan_param_signature(spec, ctype)
    elem_defs = _scan_elem_defs(spec, "inline", is_gpu=False)
    load_expr = _emit_load_elem_stmt(spec, "off + i")
    out_field = "b" if spec.is_pair_op else "v"
    omp_clause = f" num_threads({sched.omp_threads})" if sched.omp_threads > 0 else ""

    if spec.inclusive:
        step_body = f"""            ScanElem e = {load_expr};
            acc = elem_op(acc, e);
            out[off + i] = acc.{out_field};"""
    else:
        if spec.segmented:
            step_body = f"""            ScanElem e = {load_expr};
            ScanElem id_e = elem_id();
            out[off + i] = e.f ? id_e.{out_field} : acc.{out_field};
            acc = elem_op(acc, e);"""
        else:
            step_body = f"""            ScanElem e = {load_expr};
            out[off + i] = acc.{out_field};
            acc = elem_op(acc, e);"""

    code = f"""// Auto-generated by Bean Parallel Algorithms (`bean_scan.py`) — Target: CPU OpenMP
#include <cstdint>
#include <cstddef>
#if defined(_OPENMP)
#include <omp.h>
#endif

namespace bean_scan_ns {{
{elem_defs}
}} // namespace bean_scan_ns

extern "C" void {kname}({params_sig}) {{
    using namespace bean_scan_ns;
    if (B <= 0 || N <= 0) return;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static){omp_clause}
#endif
    for (int b = 0; b < B; ++b) {{
        const size_t off = (size_t)b * (size_t)N;
        ScanElem acc = elem_id();
        for (int i = 0; i < N; ++i) {{
{step_body}
        }}
    }}
}}
"""
    return EmittedKernelBundle(
        name=kname,
        target="cpu",
        code=code,
        entry_fn=kname,
        device_kernels=(),
        is_multi_pass=False,
        metadata={
            "op": spec.op,
            "dtype": spec.dtype,
            "inclusive": spec.inclusive,
            "segmented": spec.segmented,
            "strategy": sched.strategy,
        },
    )


def _emit_scan_gpu_single_cta(
    spec: ScanSpec,
    sched: ScanSchedule,
    target: str,
    kname: str,
    ctype: str,
) -> EmittedKernelBundle:
    """Single-CTA-per-batch scan handling arbitrary N via carry-propagating tiles.
    Works for `blelloch`, `kogge_stone`, `warp_shfl`, and `block_tree` with `items_per_thread` in {1, 2, 4}.
    """
    hdr = _gpu_header(target, sched.wave_size)
    rt = _gpu_rt_api(target)
    elem_defs = _scan_elem_defs(spec, "BEAN_HOST_DEV", is_gpu=True)
    blk_helper = _scan_block_device_helper(sched.strategy, sched.block_size, sched.wave_size, sched.bank_pad)
    params_sig, call_args = _scan_param_signature(spec, ctype)
    tile = sched.block_size * sched.items_per_thread
    ipt = sched.items_per_thread
    out_field = "b" if spec.is_pair_op else "v"
    load_idx_expr = _emit_load_elem_stmt(spec, "row_off + (size_t)idx")

    if spec.inclusive:
        write_stmt = f"""                ScanElem res = elem_op(pref, local_scan[j]);
                out[row_off + (size_t)idx] = res.{out_field};"""
    else:
        if spec.segmented:
            write_stmt = f"""                ScanElem prev_e = (j == 0) ? pref : elem_op(pref, local_scan[j - 1]);
                ScanElem id_e = elem_id();
                out[row_off + (size_t)idx] = local_flag[j] ? id_e.{out_field} : prev_e.{out_field};"""
        else:
            write_stmt = f"""                ScanElem prev_e = (j == 0) ? pref : elem_op(pref, local_scan[j - 1]);
                out[row_off + (size_t)idx] = prev_e.{out_field};"""

    flag_decl = f"        int local_flag[{ipt}];\n" if (spec.segmented and not spec.inclusive) else ""
    flag_set_in = "                local_flag[j] = e.f;\n" if (spec.segmented and not spec.inclusive) else ""
    flag_set_oob = "                local_flag[j] = 0;\n" if (spec.segmented and not spec.inclusive) else ""

    code = f"""{hdr}
{elem_defs}
{blk_helper}

extern "C" __global__ void {kname}_kernel({params_sig}) {{
    const int b = (int)blockIdx.x;
    if (b >= B || N <= 0) return;
    const size_t row_off = (size_t)b * (size_t)N;
    const int tid = (int)threadIdx.x;
    ScanElem carry = elem_id();

    for (int base = 0; base < N; base += {tile}) {{
        ScanElem local_scan[{ipt}];
{flag_decl}        ScanElem t_acc = elem_id();
        #pragma unroll
        for (int j = 0; j < {ipt}; ++j) {{
            int idx = base + tid * {ipt} + j;
            if (idx < N) {{
                ScanElem e = {load_idx_expr};
{flag_set_in}                t_acc = (j == 0) ? e : elem_op(t_acc, e);
            }} else {{
                ScanElem e = elem_id();
{flag_set_oob}                t_acc = (j == 0) ? e : elem_op(t_acc, e);
            }}
            local_scan[j] = t_acc;
        }}
        ScanElem blk_tot;
        ScanElem thr_excl = block_scan_excl(t_acc, &blk_tot);
        ScanElem pref = elem_op(carry, thr_excl);
        #pragma unroll
        for (int j = 0; j < {ipt}; ++j) {{
            int idx = base + tid * {ipt} + j;
            if (idx < N) {{
{write_stmt}
            }}
        }}
        carry = elem_op(carry, blk_tot);
    }}
}}

#if !defined(__CUDACC_RTC__)
extern "C" int {kname}({params_sig}) {{
    if (B <= 0 || N <= 0) return 0;
    {kname}_kernel<<<(unsigned)B, (unsigned){sched.block_size}>>>({call_args});
    {rt["err"]} e = {rt["last_err"]}();
    if (e != {rt["ok"]}) return (int)e;
    return (int){rt["sync"]}();
}}
#endif
"""
    return EmittedKernelBundle(
        name=kname,
        target=target,
        code=code,
        entry_fn=kname,
        device_kernels=(f"{kname}_kernel",),
        is_multi_pass=False,
        metadata={
            "op": spec.op,
            "dtype": spec.dtype,
            "inclusive": spec.inclusive,
            "segmented": spec.segmented,
            "strategy": sched.strategy,
            "block_size": sched.block_size,
            "items_per_thread": sched.items_per_thread,
            "wave_size": sched.wave_size,
            "grid_formula": "B",
        },
    )


def _emit_scan_gpu_hierarchical(
    spec: ScanSpec,
    sched: ScanSchedule,
    target: str,
    kname: str,
    ctype: str,
) -> EmittedKernelBundle:
    """Multi-CTA hierarchical parallel scan (arbitrary N across parallel SMs!):
    Phase 1: Parallel block scan over tiles of `TILE = block_size * items_per_thread` writing full
             `ScanElem` tile results + per-block aggregates `block_agg[B, num_blocks]`.
    Phase 2: Recursive multi-CTA exclusive scan of `block_agg` -> `block_pref`.
    Phase 3: Parallel uniform left-combine of `block_pref[b, blk]` with every element in tile `blk`.
    """
    hdr = _gpu_header(target, sched.wave_size)
    rt = _gpu_rt_api(target)
    elem_defs = _scan_elem_defs(spec, "BEAN_HOST_DEV", is_gpu=True)
    blk_helper = _scan_block_device_helper("blelloch", sched.block_size, sched.wave_size, sched.bank_pad)
    params_sig, _ = _scan_param_signature(spec, ctype)
    tile = sched.block_size * sched.items_per_thread
    ipt = sched.items_per_thread
    out_field = "b" if spec.is_pair_op else "v"
    load_idx_expr = _emit_load_elem_stmt(spec, "row_off + (size_t)idx")

    if spec.is_pair_op:
        in_params_p1 = "const float* __restrict__ in_a, const float* __restrict__ in_b"
        in_args_p1 = "in_a, in_b"
    else:
        in_params_p1 = f"const {ctype}* __restrict__ in_x"
        in_args_p1 = "in_x"
    if spec.segmented:
        in_params_p1 += ", const int* __restrict__ flags"
        in_args_p1 += ", flags"

    if spec.inclusive:
        final_write = f"""        ScanElem res = (blk > 0) ? elem_op(pref, te) : te;
        out[row_off + (size_t)idx] = res.{out_field};"""
    else:
        if spec.segmented:
            final_write = f"""        int is_head = (flags[row_off + (size_t)idx] != 0) ? 1 : 0;
        ScanElem res = (blk > 0) ? elem_op(pref, te) : te;
        ScanElem id_e = elem_id();
        out[row_off + (size_t)idx] = is_head ? id_e.{out_field} : res.{out_field};"""
        else:
            final_write = f"""        ScanElem res = (blk > 0) ? elem_op(pref, te) : te;
        out[row_off + (size_t)idx] = res.{out_field};"""

    p1_store_stmt = (
        "tile_elems[row_off + (size_t)idx] = elem_op(thr_excl, local_scan[j]);"
        if spec.inclusive
        else "tile_elems[row_off + (size_t)idx] = (j == 0) ? thr_excl : elem_op(thr_excl, local_scan[j - 1]);"
    )
    p3_flags_param = ", const int* __restrict__ flags" if (spec.segmented and not spec.inclusive) else ""
    p3_flags_arg = ", flags" if (spec.segmented and not spec.inclusive) else ""

    code = f"""{hdr}
{elem_defs}
{blk_helper}

// Phase 1: Parallel multi-CTA block scan (produces full ScanElem per-tile prefix + block totals)
extern "C" __global__ void {kname}_phase1(
    {in_params_p1},
    ScanElem* __restrict__ tile_elems,
    ScanElem* __restrict__ block_aggs,
    int B, int N, int num_blocks
) {{
    const int blk = (int)blockIdx.x;
    const int b   = (int)blockIdx.y;
    if (b >= B || blk >= num_blocks) return;
    const size_t row_off = (size_t)b * (size_t)N;
    const int tid = (int)threadIdx.x;
    const int base = blk * {tile};

    ScanElem local_scan[{ipt}];
    ScanElem t_acc = elem_id();
    #pragma unroll
    for (int j = 0; j < {ipt}; ++j) {{
        int idx = base + tid * {ipt} + j;
        ScanElem e = (idx < N) ? ({load_idx_expr}) : elem_id();
        t_acc = (j == 0) ? e : elem_op(t_acc, e);
        local_scan[j] = t_acc;
    }}
    ScanElem blk_tot;
    ScanElem thr_excl = block_scan_excl(t_acc, &blk_tot);
    #pragma unroll
    for (int j = 0; j < {ipt}; ++j) {{
        int idx = base + tid * {ipt} + j;
        if (idx < N) {{
            {p1_store_stmt}
        }}
    }}
    if (tid == 0) {{
        block_aggs[(size_t)b * (size_t)num_blocks + (size_t)blk] = blk_tot;
    }}
}}

// Phase 2a: Recursive multi-CTA exclusive scan over ScanElem arrays (arbitrary depth!)
extern "C" __global__ void {kname}_scan_aggs_excl(
    const ScanElem* __restrict__ aggs_in,
    ScanElem* __restrict__ aggs_out,
    ScanElem* __restrict__ next_aggs,
    int B, int M, int num_blocks
) {{
    const int blk = (int)blockIdx.x;
    const int b   = (int)blockIdx.y;
    if (b >= B || blk >= num_blocks) return;
    const size_t row_off = (size_t)b * (size_t)M;
    const int tid = (int)threadIdx.x;
    const int idx = blk * {sched.block_size} + tid;
    ScanElem e = (idx < M) ? aggs_in[row_off + (size_t)idx] : elem_id();
    ScanElem blk_tot;
    ScanElem excl = block_scan_excl(e, &blk_tot);
    if (idx < M) {{
        aggs_out[row_off + (size_t)idx] = excl;
    }}
    if (tid == 0 && next_aggs != nullptr) {{
        next_aggs[(size_t)b * (size_t)num_blocks + (size_t)blk] = blk_tot;
    }}
}}

// Phase 2b: Uniform add on intermediate ScanElem arrays
extern "C" __global__ void {kname}_add_aggs_prefix(
    ScanElem* __restrict__ aggs_out,
    const ScanElem* __restrict__ super_pref,
    int B, int M, int num_blocks
) {{
    const int blk = (int)blockIdx.x;
    const int b   = (int)blockIdx.y;
    if (b >= B || blk == 0 || blk >= num_blocks) return;
    const size_t row_off = (size_t)b * (size_t)M;
    const int idx = blk * {sched.block_size} + (int)threadIdx.x;
    if (idx < M) {{
        ScanElem p = super_pref[(size_t)b * (size_t)num_blocks + (size_t)blk];
        aggs_out[row_off + (size_t)idx] = elem_op(p, aggs_out[row_off + (size_t)idx]);
    }}
}}

// Phase 3: Parallel uniform left-combine of block prefixes into final output
extern "C" __global__ void {kname}_phase3(
    const ScanElem* __restrict__ tile_elems,
    const ScanElem* __restrict__ block_prefs{p3_flags_param},
    {ctype}* __restrict__ out,
    int B, int N, int num_blocks
) {{
    const int blk = (int)blockIdx.x;
    const int b   = (int)blockIdx.y;
    if (b >= B || blk >= num_blocks) return;
    const size_t row_off = (size_t)b * (size_t)N;
    const int tid = (int)threadIdx.x;
    const int base = blk * {tile};
    ScanElem pref = (blk > 0) ? block_prefs[(size_t)b * (size_t)num_blocks + (size_t)blk] : elem_id();
    #pragma unroll
    for (int j = 0; j < {ipt}; ++j) {{
        int idx = base + tid * {ipt} + j;
        if (idx < N) {{
            ScanElem te = tile_elems[row_off + (size_t)idx];
{final_write}
        }}
    }}
}}

#if !defined(__CUDACC_RTC__)
static int {kname}_recursive_scan_aggs(const ScanElem *d_in, ScanElem *d_out, int B, int M) {{
    const int nblk = (M + {sched.block_size} - 1) / {sched.block_size};
    dim3 grid((unsigned)nblk, (unsigned)B, 1u);
    if (nblk <= 1) {{
        {kname}_scan_aggs_excl<<<grid, (unsigned){sched.block_size}>>>(d_in, d_out, nullptr, B, M, nblk);
        return (int){rt["last_err"]}();
    }}
    ScanElem *d_next = nullptr;
    ScanElem *d_next_pref = nullptr;
    {rt["err"]} e = {rt["malloc"]}(&d_next, (size_t)B * (size_t)nblk * sizeof(ScanElem));
    if (e != {rt["ok"]}) return (int)e;
    e = {rt["malloc"]}(&d_next_pref, (size_t)B * (size_t)nblk * sizeof(ScanElem));
    if (e != {rt["ok"]}) {{ {rt["free"]}(d_next); return (int)e; }}
    {kname}_scan_aggs_excl<<<grid, (unsigned){sched.block_size}>>>(d_in, d_out, d_next, B, M, nblk);
    int rc = {kname}_recursive_scan_aggs(d_next, d_next_pref, B, nblk);
    if (rc == 0) {{
        {kname}_add_aggs_prefix<<<grid, (unsigned){sched.block_size}>>>(d_out, d_next_pref, B, M, nblk);
        rc = (int){rt["last_err"]}();
    }}
    {rt["free"]}(d_next);
    {rt["free"]}(d_next_pref);
    return rc;
}}

extern "C" int {kname}({params_sig}) {{
    if (B <= 0 || N <= 0) return 0;
    const int num_blocks = (N + {tile} - 1) / {tile};
    ScanElem *d_tile = nullptr;
    ScanElem *d_aggs = nullptr;
    ScanElem *d_prefs = nullptr;
    {rt["err"]} e = {rt["malloc"]}(&d_tile, (size_t)B * (size_t)N * sizeof(ScanElem));
    if (e != {rt["ok"]}) return (int)e;
    e = {rt["malloc"]}(&d_aggs, (size_t)B * (size_t)num_blocks * sizeof(ScanElem));
    if (e != {rt["ok"]}) {{ {rt["free"]}(d_tile); return (int)e; }}
    e = {rt["malloc"]}(&d_prefs, (size_t)B * (size_t)num_blocks * sizeof(ScanElem));
    if (e != {rt["ok"]}) {{ {rt["free"]}(d_tile); {rt["free"]}(d_aggs); return (int)e; }}

    dim3 grid((unsigned)num_blocks, (unsigned)B, 1u);
    {kname}_phase1<<<grid, (unsigned){sched.block_size}>>>({in_args_p1}, d_tile, d_aggs, B, N, num_blocks);
    int rc = (int){rt["last_err"]}();
    if (rc == 0 && num_blocks > 1) {{
        rc = {kname}_recursive_scan_aggs(d_aggs, d_prefs, B, num_blocks);
    }}
    if (rc == 0) {{
        {kname}_phase3<<<grid, (unsigned){sched.block_size}>>>(d_tile, d_prefs{p3_flags_arg}, out, B, N, num_blocks);
        rc = (int){rt["last_err"]}();
    }}
    if (rc == 0) rc = (int){rt["sync"]}();
    {rt["free"]}(d_tile);
    {rt["free"]}(d_aggs);
    {rt["free"]}(d_prefs);
    return rc;
}}
#endif
"""
    return EmittedKernelBundle(
        name=kname,
        target=target,
        code=code,
        entry_fn=kname,
        device_kernels=(
            f"{kname}_phase1",
            f"{kname}_scan_aggs_excl",
            f"{kname}_add_aggs_prefix",
            f"{kname}_phase3",
        ),
        is_multi_pass=True,
        metadata={
            "op": spec.op,
            "dtype": spec.dtype,
            "inclusive": spec.inclusive,
            "segmented": spec.segmented,
            "strategy": "hierarchical",
            "block_size": sched.block_size,
            "items_per_thread": sched.items_per_thread,
            "wave_size": sched.wave_size,
            "tile_size": tile,
        },
    )


# ============================================================================
# 6. Segmented Reduction Emitter (`emit_segmented_reduce`)
# ============================================================================

def emit_segmented_reduce(
    op: str = "add",
    dtype: str = "f32",
    *,
    target: str = "cuda",
    block_size: int = 256,
    wave_size: int = 32,
    name: str = "",
) -> EmittedKernelBundle:
    """Emit atomic-free parallel segmented reduction (CPU / CUDA / ROCm .hip).

    Signature: `(const T* values, const int* flags, T* out_segs, int* out_num_segs, int N)`
    Element 0 always starts segment 0; any `flags[i] != 0` starts a new segment.
    """
    spec = ScanSpec(op=op, dtype=dtype, inclusive=True, segmented=True, mode="seg_reduce", name=name)
    kname = spec.default_name()
    ctype = _c_scalar_type(dtype)

    if target == "cpu":
        elem_defs = _scan_elem_defs(spec, "inline", is_gpu=False)
        code = f"""// Auto-generated by Bean Parallel Algorithms (`bean_scan.py`) — Segmented Reduce (CPU)
#include <cstdint>
#include <cstddef>

namespace bean_segred_ns {{
{elem_defs}
}} // namespace bean_segred_ns

extern "C" void {kname}(
    const {ctype}* __restrict__ values,
    const int* __restrict__ flags,
    {ctype}* __restrict__ out_segs,
    int* __restrict__ out_num_segs,
    int N
) {{
    using namespace bean_segred_ns;
    if (N <= 0) {{
        if (out_num_segs) out_num_segs[0] = 0;
        return;
    }}
    int seg_cnt = 0;
    ScanElem acc = elem_id();
    for (int i = 0; i < N; ++i) {{
        int is_head = (i == 0 || flags[i] != 0) ? 1 : 0;
        if (is_head && i > 0) {{
            out_segs[seg_cnt++] = acc.v;
        }}
        ScanElem e = {{values[i], is_head}};
        acc = elem_op(acc, e);
    }}
    out_segs[seg_cnt++] = acc.v;
    if (out_num_segs) out_num_segs[0] = seg_cnt;
}}
"""
        return EmittedKernelBundle(name=kname, target="cpu", code=code, entry_fn=kname)

    ws = wave_size if target == "rocm" else 32
    rt = _gpu_rt_api(target)
    # Build two hierarchical scans: (1) seg_id inclusive add scan over head flags, (2) segmented value scan
    id_spec = ScanSpec(op="add", dtype="i32", inclusive=True, segmented=False, name=f"{kname}_idscan")
    val_spec = ScanSpec(op=op, dtype=dtype, inclusive=True, segmented=True, name=f"{kname}_valscan")
    id_sched = ScanSchedule(strategy="hierarchical", inclusive=True, block_size=block_size, items_per_thread=1, wave_size=ws)
    val_sched = ScanSchedule(strategy="hierarchical", inclusive=True, block_size=block_size, items_per_thread=1, wave_size=ws)
    id_bundle = _emit_scan_gpu_hierarchical(id_spec, id_sched, target, id_spec.default_name(), "int")
    val_bundle = _emit_scan_gpu_hierarchical(val_spec, val_sched, target, val_spec.default_name(), ctype)

    # Namespace-wrap ScanElem structs to avoid symbol collision between the two embedded scans
    hdr = _gpu_header(target, ws)
    id_body = id_bundle.code[len(hdr):].replace("ScanElem", "IdScanElem").replace("elem_id", "id_elem_id").replace("elem_op", "id_elem_op").replace("shfl_up_elem", "id_shfl_up_elem").replace("block_scan_excl", "id_block_scan_excl").replace("#define BEAN_SMEM_IDX", "//")
    val_body = val_bundle.code[len(hdr):].replace("ScanElem", "ValScanElem").replace("elem_id", "val_elem_id").replace("elem_op", "val_elem_op").replace("shfl_up_elem", "val_shfl_up_elem").replace("block_scan_excl", "val_block_scan_excl").replace("#define BEAN_SMEM_IDX", "//")

    code = f"""{hdr}
#define BEAN_SMEM_IDX(idx) ((idx) + ((idx) >> 5))
{id_body}
{val_body}

extern "C" __global__ void {kname}_norm_flags(const int* __restrict__ flags, int* __restrict__ hflags, int N) {{
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < N) {{
        hflags[i] = (i == 0 || flags[i] != 0) ? 1 : 0;
    }}
}}

extern "C" __global__ void {kname}_extract_tails(
    const {ctype}* __restrict__ scan_vals,
    const int* __restrict__ hflags,
    const int* __restrict__ seg_ids_1based,
    {ctype}* __restrict__ out_segs,
    int* __restrict__ out_num_segs,
    int N
) {{
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < N) {{
        int is_tail = (i == N - 1) || (hflags[i + 1] != 0);
        if (is_tail) {{
            out_segs[seg_ids_1based[i] - 1] = scan_vals[i];
        }}
        if (i == N - 1 && out_num_segs != nullptr) {{
            out_num_segs[0] = seg_ids_1based[i];
        }}
    }}
}}

#if !defined(__CUDACC_RTC__)
extern "C" int {kname}(
    const {ctype}* __restrict__ values,
    const int* __restrict__ flags,
    {ctype}* __restrict__ out_segs,
    int* __restrict__ out_num_segs,
    int N
) {{
    if (N <= 0) {{
        if (out_num_segs != nullptr) {{
            {rt["memset"]}(out_num_segs, 0, sizeof(int));
        }}
        return 0;
    }}
    int *d_hflags = nullptr;
    int *d_seg_ids = nullptr;
    {ctype} *d_scan_vals = nullptr;
    {rt["err"]} e = {rt["malloc"]}(&d_hflags, (size_t)N * sizeof(int));
    if (e != {rt["ok"]}) return (int)e;
    e = {rt["malloc"]}(&d_seg_ids, (size_t)N * sizeof(int));
    if (e != {rt["ok"]}) {{ {rt["free"]}(d_hflags); return (int)e; }}
    e = {rt["malloc"]}(&d_scan_vals, (size_t)N * sizeof({ctype}));
    if (e != {rt["ok"]}) {{ {rt["free"]}(d_hflags); {rt["free"]}(d_seg_ids); return (int)e; }}

    const unsigned nblk = (unsigned)((N + {block_size} - 1) / {block_size});
    {kname}_norm_flags<<<nblk, (unsigned){block_size}>>>(flags, d_hflags, N);
    int rc = (int){rt["last_err"]}();
    if (rc == 0) rc = {id_spec.default_name()}(d_hflags, d_seg_ids, 1, N);
    if (rc == 0) rc = {val_spec.default_name()}(values, d_hflags, d_scan_vals, 1, N);
    if (rc == 0) {{
        {kname}_extract_tails<<<nblk, (unsigned){block_size}>>>(d_scan_vals, d_hflags, d_seg_ids, out_segs, out_num_segs, N);
        rc = (int){rt["last_err"]}();
    }}
    if (rc == 0) rc = (int){rt["sync"]}();
    {rt["free"]}(d_hflags);
    {rt["free"]}(d_seg_ids);
    {rt["free"]}(d_scan_vals);
    return rc;
}}
#endif
"""
    return EmittedKernelBundle(
        name=kname,
        target=target,
        code=code,
        entry_fn=kname,
        device_kernels=(f"{kname}_norm_flags", f"{kname}_extract_tails"),
        is_multi_pass=True,
        metadata={"op": op, "dtype": dtype, "block_size": block_size, "wave_size": ws},
    )


# ============================================================================
# 7. Stream Compaction Emitter (`emit_stream_compact`)
# ============================================================================

def emit_stream_compact(
    dtype: str = "f32",
    *,
    target: str = "cuda",
    block_size: int = 256,
    wave_size: int = 32,
    name: str = "",
) -> EmittedKernelBundle:
    """Emit predicate-driven stream compaction (exclusive prefix sum + order-preserving scatter).

    Signature:
      `(const T* values, const int* pred, T* out_vals, int* out_idxs, int* out_count, int N)`
      (`out_idxs` may be `nullptr` if original indices are not needed).
    """
    if dtype not in SCAN_DTYPES:
        raise BeanCompileError(f"Unsupported stream_compact dtype {dtype!r}")
    kname = name or f"bean_stream_compact_{dtype}"
    ctype = _c_scalar_type(dtype)

    if target == "cpu":
        code = f"""// Auto-generated by Bean Parallel Algorithms (`bean_scan.py`) — Stream Compaction (CPU)
#include <cstdint>
#include <cstddef>

extern "C" void {kname}(
    const {ctype}* __restrict__ values,
    const int* __restrict__ pred,
    {ctype}* __restrict__ out_vals,
    int* __restrict__ out_idxs,
    int* __restrict__ out_count,
    int N
) {{
    int pos = 0;
    for (int i = 0; i < N; ++i) {{
        if (pred[i] != 0) {{
            out_vals[pos] = values[i];
            if (out_idxs != nullptr) out_idxs[pos] = i;
            ++pos;
        }}
    }}
    if (out_count != nullptr) out_count[0] = pos;
}}
"""
        return EmittedKernelBundle(name=kname, target="cpu", code=code, entry_fn=kname)

    ws = wave_size if target == "rocm" else 32
    rt = _gpu_rt_api(target)
    scan_spec = ScanSpec(op="add", dtype="i32", inclusive=False, segmented=False, name=f"{kname}_pos_scan")
    scan_sched = ScanSchedule(strategy="hierarchical", inclusive=False, block_size=block_size, items_per_thread=1, wave_size=ws)
    scan_bundle = _emit_scan_gpu_hierarchical(scan_spec, scan_sched, target, scan_spec.default_name(), "int")

    code = f"""{scan_bundle.code}

extern "C" __global__ void {kname}_pred_to_01(const int* __restrict__ pred, int* __restrict__ mask01, int N) {{
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < N) {{
        mask01[i] = (pred[i] != 0) ? 1 : 0;
    }}
}}

extern "C" __global__ void {kname}_scatter(
    const {ctype}* __restrict__ values,
    const int* __restrict__ mask01,
    const int* __restrict__ positions,
    {ctype}* __restrict__ out_vals,
    int* __restrict__ out_idxs,
    int* __restrict__ out_count,
    int N
) {{
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < N) {{
        if (mask01[i] != 0) {{
            int p = positions[i];
            out_vals[p] = values[i];
            if (out_idxs != nullptr) out_idxs[p] = i;
        }}
        if (i == N - 1 && out_count != nullptr) {{
            out_count[0] = positions[i] + mask01[i];
        }}
    }}
}}

#if !defined(__CUDACC_RTC__)
extern "C" int {kname}(
    const {ctype}* __restrict__ values,
    const int* __restrict__ pred,
    {ctype}* __restrict__ out_vals,
    int* __restrict__ out_idxs,
    int* __restrict__ out_count,
    int N
) {{
    if (N <= 0) {{
        if (out_count != nullptr) {{
            {rt["memset"]}(out_count, 0, sizeof(int));
        }}
        return 0;
    }}
    int *d_mask01 = nullptr;
    int *d_pos = nullptr;
    {rt["err"]} e = {rt["malloc"]}(&d_mask01, (size_t)N * sizeof(int));
    if (e != {rt["ok"]}) return (int)e;
    e = {rt["malloc"]}(&d_pos, (size_t)N * sizeof(int));
    if (e != {rt["ok"]}) {{ {rt["free"]}(d_mask01); return (int)e; }}

    const unsigned nblk = (unsigned)((N + {block_size} - 1) / {block_size});
    {kname}_pred_to_01<<<nblk, (unsigned){block_size}>>>(pred, d_mask01, N);
    int rc = (int){rt["last_err"]}();
    if (rc == 0) rc = {scan_spec.default_name()}(d_mask01, d_pos, 1, N);
    if (rc == 0) {{
        {kname}_scatter<<<nblk, (unsigned){block_size}>>>(values, d_mask01, d_pos, out_vals, out_idxs, out_count, N);
        rc = (int){rt["last_err"]}();
    }}
    if (rc == 0) rc = (int){rt["sync"]}();
    {rt["free"]}(d_mask01);
    {rt["free"]}(d_pos);
    return rc;
}}
#endif
"""
    return EmittedKernelBundle(
        name=kname,
        target=target,
        code=code,
        entry_fn=kname,
        device_kernels=(f"{kname}_pred_to_01", f"{kname}_scatter"),
        is_multi_pass=True,
        metadata={"dtype": dtype, "block_size": block_size, "wave_size": ws},
    )


# ============================================================================
# 8. Parallel Exact TopK Emitter (`emit_parallel_topk`)
# ============================================================================

def emit_parallel_topk(
    spec: TopKSpec,
    schedule: Optional[TopKSchedule] = None,
    *,
    target: str = "cuda",
) -> EmittedKernelBundle:
    """Emit exact parallel Top-K (`K in 1..64`) over arbitrary `D` with deterministic tie-breaking.

    Signature: `(const float* X, float* out_vals, int* out_idxs, int B, int D)`
    Tie-breaking: smaller index ALWAYS wins on equal values (`torch.topk(..., sorted=True)`).
    """
    k = spec.k
    k_pad = _next_pow2(k)
    m_merge = 2 * k_pad
    sched = schedule or TopKSchedule(block_size=max(256, m_merge), wave_size=64 if target == "rocm" else 32)
    bs = max(sched.block_size, m_merge)
    kname = spec.default_name()
    largest_int = 1 if spec.largest else 0

    if target == "cpu":
        code = f"""// Auto-generated by Bean Parallel Algorithms (`bean_scan.py`) — Exact TopK (CPU OpenMP)
#include <cstdint>
#include <cstddef>
#if defined(_OPENMP)
#include <omp.h>
#endif

static inline bool topk_better(float va, int ia, float vb, int ib) {{
    if (ia == 0x7fffffff) return false;
    if (ib == 0x7fffffff) return true;
    if (va != vb) return {largest_int} ? (va > vb) : (va < vb);
    return ia < ib;
}}

extern "C" void {kname}(
    const float* __restrict__ X,
    float* __restrict__ out_vals,
    int* __restrict__ out_idxs,
    int B, int D
) {{
    if (B <= 0 || D <= 0) return;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
#endif
    for (int b = 0; b < B; ++b) {{
        float top_v[{k}];
        int   top_i[{k}];
        for (int t = 0; t < {k}; ++t) {{
            top_v[t] = 0.0f;
            top_i[t] = 0x7fffffff;
        }}
        const size_t row_off = (size_t)b * (size_t)D;
        for (int j = 0; j < D; ++j) {{
            float v = X[row_off + (size_t)j];
            if (topk_better(v, j, top_v[{k} - 1], top_i[{k} - 1])) {{
                int pos = {k} - 1;
                while (pos > 0 && topk_better(v, j, top_v[pos - 1], top_i[pos - 1])) {{
                    top_v[pos] = top_v[pos - 1];
                    top_i[pos] = top_i[pos - 1];
                    --pos;
                }}
                top_v[pos] = v;
                top_i[pos] = j;
            }}
        }}
        const size_t out_off = (size_t)b * (size_t){k};
        for (int t = 0; t < {k}; ++t) {{
            out_vals[out_off + (size_t)t] = top_v[t];
            out_idxs[out_off + (size_t)t] = top_i[t];
        }}
    }}
}}
"""
        return EmittedKernelBundle(
            name=kname,
            target="cpu",
            code=code,
            entry_fn=kname,
            metadata={"k": k, "largest": spec.largest},
        )

    ws = sched.wave_size if target == "rocm" else 32
    hdr = _gpu_header(target, ws)
    rt = _gpu_rt_api(target)

    code = f"""{hdr}

static BEAN_DEV bool topk_better(float va, int ia, float vb, int ib) {{
    if (ia == 0x7fffffff) return false;
    if (ib == 0x7fffffff) return true;
    if (va != vb) return {largest_int} ? (va > vb) : (va < vb);
    return ia < ib;
}}

extern "C" __global__ void {kname}_kernel(
    const float* __restrict__ X,
    float* __restrict__ out_vals,
    int* __restrict__ out_idxs,
    int B, int D
) {{
    const int b = (int)blockIdx.x;
    if (b >= B || D <= 0) return;
    const int tid = (int)threadIdx.x;
    const size_t row_off = (size_t)b * (size_t)D;

    __shared__ float s_tile_v[{bs}];
    __shared__ int   s_tile_i[{bs}];
    __shared__ float s_top_v[{m_merge}];
    __shared__ int   s_top_i[{m_merge}];

    if (tid < {m_merge}) {{
        s_top_v[tid] = 0.0f;
        s_top_i[tid] = 0x7fffffff;
    }}
    __syncthreads();

    for (int base = 0; base < D; base += {bs}) {{
        int j = base + tid;
        if (j < D) {{
            s_tile_v[tid] = X[row_off + (size_t)j];
            s_tile_i[tid] = j;
        }} else {{
            s_tile_v[tid] = 0.0f;
            s_tile_i[tid] = 0x7fffffff;
        }}
        __syncthreads();

        // Bitonic sort tile [0..{bs}-1] in exact deterministic total order
        for (int size = 2; size <= {bs}; size <<= 1) {{
            for (int stride = size >> 1; stride > 0; stride >>= 1) {{
                int ixj = tid ^ stride;
                if (ixj > tid) {{
                    bool asc = ((tid & size) == 0);
                    float va = s_tile_v[tid], vb = s_tile_v[ixj];
                    int   ia = s_tile_i[tid], ib = s_tile_i[ixj];
                    bool b_better = topk_better(vb, ib, va, ia);
                    if ((asc && b_better) || (!asc && !b_better)) {{
                        s_tile_v[tid] = vb; s_tile_i[tid] = ib;
                        s_tile_v[ixj] = va; s_tile_i[ixj] = ia;
                    }}
                }}
                __syncthreads();
            }}
        }}

        // Place top-K of this tile into upper half of s_top and bitonic-merge
        if (tid < {k_pad}) {{
            if (tid < {k}) {{
                s_top_v[{k_pad} + tid] = s_tile_v[tid];
                s_top_i[{k_pad} + tid] = s_tile_i[tid];
            }} else {{
                s_top_v[{k_pad} + tid] = 0.0f;
                s_top_i[{k_pad} + tid] = 0x7fffffff;
            }}
        }}
        __syncthreads();

        for (int size = 2; size <= {m_merge}; size <<= 1) {{
            for (int stride = size >> 1; stride > 0; stride >>= 1) {{
                if (tid < {m_merge}) {{
                    int ixj = tid ^ stride;
                    if (ixj > tid) {{
                        bool asc = ((tid & size) == 0);
                        float va = s_top_v[tid], vb = s_top_v[ixj];
                        int   ia = s_top_i[tid], ib = s_top_i[ixj];
                        bool b_better = topk_better(vb, ib, va, ia);
                        if ((asc && b_better) || (!asc && !b_better)) {{
                            s_top_v[tid] = vb; s_top_i[tid] = ib;
                            s_top_v[ixj] = va; s_top_i[ixj] = ia;
                        }}
                    }}
                }}
                __syncthreads();
            }}
        }}

        // Clear any leftover positions [K..K_pad-1] so stale candidates cannot re-enter
        if (tid >= {k} && tid < {k_pad}) {{
            s_top_v[tid] = 0.0f;
            s_top_i[tid] = 0x7fffffff;
        }}
        __syncthreads();
    }}

    if (tid < {k}) {{
        const size_t out_off = (size_t)b * (size_t){k};
        out_vals[out_off + (size_t)tid] = s_top_v[tid];
        out_idxs[out_off + (size_t)tid] = s_top_i[tid];
    }}
}}

#if !defined(__CUDACC_RTC__)
extern "C" int {kname}(
    const float* __restrict__ X,
    float* __restrict__ out_vals,
    int* __restrict__ out_idxs,
    int B, int D
) {{
    if (B <= 0 || D <= 0) return 0;
    {kname}_kernel<<<(unsigned)B, (unsigned){bs}>>>(X, out_vals, out_idxs, B, D);
    {rt["err"]} e = {rt["last_err"]}();
    if (e != {rt["ok"]}) return (int)e;
    return (int){rt["sync"]}();
}}
#endif
"""
    return EmittedKernelBundle(
        name=kname,
        target=target,
        code=code,
        entry_fn=kname,
        device_kernels=(f"{kname}_kernel",),
        is_multi_pass=False,
        metadata={
            "k": k,
            "largest": spec.largest,
            "block_size": bs,
            "k_pad": k_pad,
            "wave_size": ws,
        },
    )


# ============================================================================
# 9. Stable LSD Radix Sort Emitter (`emit_stable_radix_sort`)
# ============================================================================

def emit_stable_radix_sort(
    spec: RadixSortSpec,
    schedule: Optional[RadixSortSchedule] = None,
    *,
    target: str = "cuda",
) -> EmittedKernelBundle:
    """Emit deterministic stable LSD 32-bit radix sort (`u32`, `i32`, `f32` + `i32` payload).

    Signature:
      `(const K* keys_in, const int* vals_in, K* keys_out, int* vals_out, int N)`
      (If `vals_in == nullptr`, payload is initialized to original indices `0..N-1`.)
    Supports 4-bit (`RADIX=16`, 8 passes) and 8-bit (`RADIX=256`, 4 passes) digits,
    ascending or descending, with exact deterministic stability!
    """
    sched = schedule or RadixSortSchedule(block_size=256, wave_size=64 if target == "rocm" else 32)
    kname = spec.default_name()
    ktype = _c_scalar_type(spec.key_dtype)
    bits = spec.radix_bits
    radix = 1 << bits
    mask = radix - 1
    passes = 32 // bits
    desc_int = 1 if spec.descending else 0

    def _sortable_fn(is_gpu: bool) -> str:
        qual = "BEAN_DEV" if is_gpu else "inline"
        if spec.key_dtype == "u32":
            body = "unsigned int s = k;"
        elif spec.key_dtype == "i32":
            body = "unsigned int s = ((unsigned int)k) ^ 0x80000000u;"
        else:
            if is_gpu:
                body = """unsigned int u = bean_f32_to_u32_bits(k);
    if (u == 0x80000000u) u = 0u;
    unsigned int m = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    unsigned int s = u ^ m;"""
            else:
                body = """unsigned int u = 0u;
    std::memcpy(&u, &k, 4);
    if (u == 0x80000000u) u = 0u;
    unsigned int m = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    unsigned int s = u ^ m;"""
        inv = "return ~s;" if spec.descending else "return s;"
        return f"""static {qual} unsigned int bean_key_to_sortable({ktype} k) {{
    {body}
    {inv}
}}"""

    if target == "cpu":
        code = f"""// Auto-generated by Bean Parallel Algorithms (`bean_scan.py`) — Stable LSD Radix Sort (CPU)
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <vector>

{_sortable_fn(is_gpu=False)}

extern "C" void {kname}(
    const {ktype}* __restrict__ keys_in,
    const int* __restrict__ vals_in,
    {ktype}* __restrict__ keys_out,
    int* __restrict__ vals_out,
    int N
) {{
    if (N <= 0) return;
    std::vector<{ktype}> ka((size_t)N), kb((size_t)N);
    std::vector<int>     va((size_t)N), vb((size_t)N);
    for (int i = 0; i < N; ++i) {{
        ka[i] = keys_in[i];
        va[i] = (vals_in != nullptr) ? vals_in[i] : i;
    }}
    {ktype} *src_k = ka.data(), *dst_k = kb.data();
    int     *src_v = va.data(), *dst_v = vb.data();
    size_t hist[{radix}];
    for (int p = 0; p < {passes}; ++p) {{
        int shift = p * {bits};
        for (int d = 0; d < {radix}; ++d) hist[d] = 0;
        for (int i = 0; i < N; ++i) {{
            unsigned int dig = (bean_key_to_sortable(src_k[i]) >> shift) & {mask}u;
            ++hist[dig];
        }}
        size_t sum = 0;
        for (int d = 0; d < {radix}; ++d) {{
            size_t c = hist[d];
            hist[d] = sum;
            sum += c;
        }}
        for (int i = 0; i < N; ++i) {{
            unsigned int dig = (bean_key_to_sortable(src_k[i]) >> shift) & {mask}u;
            size_t pos = hist[dig]++;
            dst_k[pos] = src_k[i];
            dst_v[pos] = src_v[i];
        }}
        {ktype}* tk = src_k; src_k = dst_k; dst_k = tk;
        int*     tv = src_v; src_v = dst_v; dst_v = tv;
    }}
    std::memcpy(keys_out, src_k, (size_t)N * sizeof({ktype}));
    std::memcpy(vals_out, src_v, (size_t)N * sizeof(int));
}}
"""
        return EmittedKernelBundle(
            name=kname,
            target="cpu",
            code=code,
            entry_fn=kname,
            metadata={"key_dtype": spec.key_dtype, "descending": spec.descending, "radix_bits": bits},
        )

    ws = sched.wave_size if target == "rocm" else 32
    bs = sched.block_size
    num_warps = bs // ws
    rt = _gpu_rt_api(target)
    # Embed hierarchical exclusive u32 prefix sum for [RADIX, num_blocks] histogram table!
    hist_scan_spec = ScanSpec(op="add", dtype="u32", inclusive=False, segmented=False, name=f"{kname}_hist_scan")
    hist_scan_sched = ScanSchedule(strategy="hierarchical", inclusive=False, block_size=bs, items_per_thread=1, wave_size=ws)
    hist_scan_bundle = _emit_scan_gpu_hierarchical(hist_scan_spec, hist_scan_sched, target, hist_scan_spec.default_name(), "unsigned int")

    if bits == 4:
        local_rank_code = f"""    __shared__ unsigned int s_warp[{num_warps}];
    const int lane = tid & (BEAN_WAVE_SIZE - 1);
    const int wid = tid / BEAN_WAVE_SIZE;
    unsigned int local_rank = 0u;
    for (int d = 0; d < {radix}; ++d) {{
        unsigned int flag = (valid && digit == d) ? 1u : 0u;
        unsigned int v = flag;
        for (int off = 1; off < BEAN_WAVE_SIZE; off <<= 1) {{
            unsigned int up = bean_shfl_up_u32(v, off);
            if (lane >= off) v += up;
        }}
        if (lane == BEAN_WAVE_SIZE - 1) s_warp[wid] = v;
        __syncthreads();
        if (wid == 0) {{
            unsigned int wv = (lane < {num_warps}) ? s_warp[lane] : 0u;
            for (int off = 1; off < BEAN_WAVE_SIZE; off <<= 1) {{
                unsigned int up = bean_shfl_up_u32(wv, off);
                if (lane >= off) wv += up;
            }}
            if (lane < {num_warps}) s_warp[lane] = wv;
        }}
        __syncthreads();
        unsigned int wpref = (wid > 0) ? s_warp[wid - 1] : 0u;
        if (valid && digit == d) {{
            local_rank = wpref + v - flag;
        }}
        __syncthreads();
    }}"""
    else:
        local_rank_code = f"""    __shared__ int s_digits[{bs}];
    s_digits[tid] = valid ? digit : -1;
    __syncthreads();
    unsigned int local_rank = 0u;
    if (valid) {{
        for (int t = 0; t < tid; ++t) {{
            if (s_digits[t] == digit) ++local_rank;
        }}
    }}
    __syncthreads();"""

    code = f"""{hist_scan_bundle.code}

{_sortable_fn(is_gpu=True)}

extern "C" __global__ void {kname}_init_iota(int* __restrict__ vals, int N) {{
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < N) vals[i] = i;
}}

extern "C" __global__ void {kname}_histogram(
    const {ktype}* __restrict__ keys_in,
    unsigned int* __restrict__ block_hists,
    int N, int num_blocks, int shift
) {{
    __shared__ unsigned int s_hist[{radix}];
    const int tid = (int)threadIdx.x;
    for (int d = tid; d < {radix}; d += {bs}) {{
        s_hist[d] = 0u;
    }}
    __syncthreads();
    const int gidx = (int)blockIdx.x * {bs} + tid;
    if (gidx < N) {{
        unsigned int dig = (bean_key_to_sortable(keys_in[gidx]) >> shift) & {mask}u;
        atomicAdd(&s_hist[dig], 1u);
    }}
    __syncthreads();
    for (int d = tid; d < {radix}; d += {bs}) {{
        block_hists[(size_t)d * (size_t)num_blocks + (size_t)blockIdx.x] = s_hist[d];
    }}
}}

extern "C" __global__ void {kname}_scatter(
    const {ktype}* __restrict__ keys_in,
    const int* __restrict__ vals_in,
    const unsigned int* __restrict__ block_offsets,
    {ktype}* __restrict__ keys_out,
    int* __restrict__ vals_out,
    int N, int num_blocks, int shift
) {{
    const int tid = (int)threadIdx.x;
    const int gidx = (int)blockIdx.x * {bs} + tid;
    const bool valid = (gidx < N);
    {ktype} key = valid ? keys_in[gidx] : ({ktype})0;
    int val = valid ? vals_in[gidx] : 0;
    int digit = valid ? (int)((bean_key_to_sortable(key) >> shift) & {mask}u) : -1;

{local_rank_code}

    if (valid) {{
        unsigned int gpos = block_offsets[(size_t)digit * (size_t)num_blocks + (size_t)blockIdx.x] + local_rank;
        keys_out[gpos] = key;
        vals_out[gpos] = val;
    }}
}}

#if !defined(__CUDACC_RTC__)
extern "C" int {kname}(
    const {ktype}* __restrict__ keys_in,
    const int* __restrict__ vals_in,
    {ktype}* __restrict__ keys_out,
    int* __restrict__ vals_out,
    int N
) {{
    if (N <= 0) return 0;
    const int num_blocks = (N + {bs} - 1) / {bs};
    const int hist_len = {radix} * num_blocks;

    {ktype} *d_ka = nullptr, *d_kb = nullptr;
    int *d_va = nullptr, *d_vb = nullptr;
    unsigned int *d_hists = nullptr, *d_offs = nullptr;
    {rt["err"]} e = {rt["ok"]};
    auto cleanup = [&]() {{
        if (d_ka) {rt["free"]}(d_ka);
        if (d_kb) {rt["free"]}(d_kb);
        if (d_va) {rt["free"]}(d_va);
        if (d_vb) {rt["free"]}(d_vb);
        if (d_hists) {rt["free"]}(d_hists);
        if (d_offs) {rt["free"]}(d_offs);
    }};

    if ((e = {rt["malloc"]}(&d_ka, (size_t)N * sizeof({ktype}))) != {rt["ok"]}) {{ cleanup(); return (int)e; }}
    if ((e = {rt["malloc"]}(&d_kb, (size_t)N * sizeof({ktype}))) != {rt["ok"]}) {{ cleanup(); return (int)e; }}
    if ((e = {rt["malloc"]}(&d_va, (size_t)N * sizeof(int))) != {rt["ok"]})     {{ cleanup(); return (int)e; }}
    if ((e = {rt["malloc"]}(&d_vb, (size_t)N * sizeof(int))) != {rt["ok"]})     {{ cleanup(); return (int)e; }}
    if ((e = {rt["malloc"]}(&d_hists, (size_t)hist_len * sizeof(unsigned int))) != {rt["ok"]}) {{ cleanup(); return (int)e; }}
    if ((e = {rt["malloc"]}(&d_offs,  (size_t)hist_len * sizeof(unsigned int))) != {rt["ok"]}) {{ cleanup(); return (int)e; }}

    {rt["memcpy"]}(d_ka, keys_in, (size_t)N * sizeof({ktype}), {rt["d2d"]});
    if (vals_in != nullptr) {{
        {rt["memcpy"]}(d_va, vals_in, (size_t)N * sizeof(int), {rt["d2d"]});
    }} else {{
        {kname}_init_iota<<<(unsigned)num_blocks, (unsigned){bs}>>>(d_va, N);
    }}

    {ktype} *src_k = d_ka, *dst_k = d_kb;
    int     *src_v = d_va, *dst_v = d_vb;
    int rc = 0;
    for (int p = 0; p < {passes} && rc == 0; ++p) {{
        int shift = p * {bits};
        {kname}_histogram<<<(unsigned)num_blocks, (unsigned){bs}>>>(src_k, d_hists, N, num_blocks, shift);
        rc = (int){rt["last_err"]}();
        if (rc == 0) rc = {hist_scan_spec.default_name()}(d_hists, d_offs, 1, hist_len);
        if (rc == 0) {{
            {kname}_scatter<<<(unsigned)num_blocks, (unsigned){bs}>>>(src_k, src_v, d_offs, dst_k, dst_v, N, num_blocks, shift);
            rc = (int){rt["last_err"]}();
        }}
        {ktype}* tk = src_k; src_k = dst_k; dst_k = tk;
        int*     tv = src_v; src_v = dst_v; dst_v = tv;
    }}
    if (rc == 0) {{
        {rt["memcpy"]}(keys_out, src_k, (size_t)N * sizeof({ktype}), {rt["d2d"]});
        {rt["memcpy"]}(vals_out, src_v, (size_t)N * sizeof(int), {rt["d2d"]});
        rc = (int){rt["sync"]}();
    }}
    cleanup();
    return rc;
}}
#endif
"""
    return EmittedKernelBundle(
        name=kname,
        target=target,
        code=code,
        entry_fn=kname,
        device_kernels=(f"{kname}_init_iota", f"{kname}_histogram", f"{kname}_scatter"),
        is_multi_pass=True,
        metadata={
            "key_dtype": spec.key_dtype,
            "descending": spec.descending,
            "radix_bits": bits,
            "passes": passes,
            "block_size": bs,
            "wave_size": ws,
        },
    )


def audit_rocm_ptx_free(bundle: EmittedKernelBundle) -> Tuple[bool, List[str]]:
    """Static audit verifying emitted ROCm `.hip` source contains zero NVIDIA PTX or CUDA-only idioms."""
    forbidden = (
        "asm volatile",
        "asm(",
        "__shfl_up_sync",
        "__shfl_down_sync",
        "__shfl_xor_sync",
        "__shfl_sync",
        "mma.sync",
        "cp.async",
        "ldmatrix",
        "cudaMalloc",
        "cudaFree",
        "cudaMemcpy",
        "<cuda_runtime.h>",
    )
    hits = [tok for tok in forbidden if tok in bundle.code]
    return (len(hits) == 0), hits
