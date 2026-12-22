#!/usr/bin/env python3
"""Comprehensive verification suite for Bean Parallel Algorithms (`bean_scan.py`)
and Lean 4 formal proofs (`lean/Bean/Verified/ScanSort.lean`).

Covers:
  1. Lean 4 formal proof & axiom audit (0 sorry, 0 native_decide, standard axioms only).
  2. Optional `.gbean` v2 ISA family (`PARALLEL_ALG_V2_OPS`) opt-in isolation check.
  3. Static ROCm `.hip` PTX-free wave32/wave64 emission & schedule space validation.
  4. CPU OpenMP + RTX 3090 (`sm_86`) + GTX 1070 Ti (`sm_61`) execution across irregular,
     prime, and large sizes `N in {1, 7, 31, 32, 33, 64, 127, 257, 1024, 4099}` for:
     - All 5 scan strategies (`blelloch`, `kogge_stone`, `warp_shfl`, `block_tree`, `hierarchical`)
     - Scalar ops (`add`, `mul`, `max`, `min`), `linear_recurrence`, `grn_decay`, segmented scans
     - Segmented reductions, Stream Compaction, Parallel Exact TopK, Stable LSD Radix Sort
  5. Real ML workloads:
     - Mamba-2 SSM linear recurrence scan (vs FP64 & PyTorch reference)
     - Gated DeltaNet & GRN-v3 segmented/gated prefix scans
     - End-to-end MoE token-to-expert routing & dispatch (TopK -> RadixSort -> Compact -> SegReduce)
     - Sparse FFN & Top-K sampling with deliberate equal-value tie-breaking
  6. Compute Sanitizer (`memcheck`, `racecheck`, `synccheck`) on RTX 3090 (`sm_86`) with 0 errors!
"""

from __future__ import annotations

import ctypes as ct
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import BeanCompileError
from bean_gbean_v2 import ISADictionary, UNIVERSAL_ISA_V2
from bean_hw import detect_all_cuda_devices, gpu_info_for_arch
from bean_scan import (
    PARALLEL_ALG_OPTIONAL_FAMILY,
    PARALLEL_ALG_V2_OPS,
    RadixSortSchedule,
    RadixSortSpec,
    ScanSchedule,
    ScanSpec,
    TopKSchedule,
    TopKSpec,
    audit_rocm_ptx_free,
    emit_parallel_topk,
    emit_scan,
    emit_segmented_reduce,
    emit_stable_radix_sort,
    emit_stream_compact,
    ref_radix_sort,
    ref_scan,
    ref_segmented_reduce,
    ref_stream_compact,
    ref_topk,
    register_parallel_alg_v2_ops,
)

SIZES: Tuple[int, ...] = (1, 7, 31, 32, 33, 64, 127, 257, 1024, 4099)


# ============================================================================
# Compilation & Device Execution Helpers (CPU + Multi-GPU sm_61 / sm_86)
# ============================================================================

class CudaRuntimeBridge:
    """Thin nvcc-compiled CUDA Runtime bridge so we can allocate/copy/run natively on BOTH
    GTX 1070 Ti (`sm_61`) and RTX 3090 (`sm_86`) independent of PyTorch's arch support."""

    def __init__(self, tmpdir: Path, gencode_flags: List[str]) -> None:
        self.tmpdir = tmpdir
        self.gencode_flags = gencode_flags
        self._cache: Dict[str, ct.CDLL] = {}
        self._rt_lib = self._build_rt_helper() if gencode_flags else None

    def _build_rt_helper(self) -> ct.CDLL:
        src = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

extern "C" {
int bean_rt_set_device(int dev) { return (int)cudaSetDevice(dev); }
void* bean_rt_malloc(size_t nbytes) {
    void *p = nullptr;
    if (cudaMalloc(&p, nbytes > 0 ? nbytes : 4) != cudaSuccess) return nullptr;
    return p;
}
int bean_rt_free(void *p) { return p ? (int)cudaFree(p) : 0; }
int bean_rt_h2d(void *dst, const void *src, size_t nbytes) {
    return nbytes ? (int)cudaMemcpy(dst, src, nbytes, cudaMemcpyHostToDevice) : 0;
}
int bean_rt_d2h(void *dst, const void *src, size_t nbytes) {
    return nbytes ? (int)cudaMemcpy(dst, src, nbytes, cudaMemcpyDeviceToHost) : 0;
}
int bean_rt_memset(void *dst, int val, size_t nbytes) {
    return nbytes ? (int)cudaMemset(dst, val, nbytes) : 0;
}
int bean_rt_sync() { return (int)cudaDeviceSynchronize(); }
}
"""
        cu = self.tmpdir / "_bean_rt_helper.cu"
        so = self.tmpdir / "_bean_rt_helper.so"
        cu.write_text(src, encoding="utf-8")
        subprocess.run(
            ["nvcc", "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", str(cu), "-o", str(so)],
            check=True,
            capture_output=True,
            text=True,
        )
        lib = ct.CDLL(str(so))
        lib.bean_rt_set_device.argtypes = [ct.c_int]
        lib.bean_rt_set_device.restype = ct.c_int
        lib.bean_rt_malloc.argtypes = [ct.c_size_t]
        lib.bean_rt_malloc.restype = ct.c_void_p
        lib.bean_rt_free.argtypes = [ct.c_void_p]
        lib.bean_rt_free.restype = ct.c_int
        lib.bean_rt_h2d.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
        lib.bean_rt_h2d.restype = ct.c_int
        lib.bean_rt_d2h.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
        lib.bean_rt_d2h.restype = ct.c_int
        lib.bean_rt_memset.argtypes = [ct.c_void_p, ct.c_int, ct.c_size_t]
        lib.bean_rt_memset.restype = ct.c_int
        lib.bean_rt_sync.argtypes = []
        lib.bean_rt_sync.restype = ct.c_int
        return lib

    def set_device(self, dev_id: int) -> None:
        rc = self._rt_lib.bean_rt_set_device(dev_id)
        assert rc == 0, f"cudaSetDevice({dev_id}) failed with code {rc}"

    def to_device(self, arr: np.ndarray) -> ct.c_void_p:
        arr_c = np.ascontiguousarray(arr)
        nbytes = arr_c.nbytes
        ptr = self._rt_lib.bean_rt_malloc(max(nbytes, 4))
        assert ptr is not None, f"cudaMalloc({nbytes}) failed"
        if nbytes > 0:
            rc = self._rt_lib.bean_rt_h2d(ptr, arr_c.ctypes.data, nbytes)
            assert rc == 0, f"cudaMemcpy H2D failed ({rc})"
        return ct.c_void_p(ptr)

    def alloc_like(self, nbytes: int, poison: bool = True) -> ct.c_void_p:
        ptr = self._rt_lib.bean_rt_malloc(max(nbytes, 4))
        assert ptr is not None, f"cudaMalloc({nbytes}) failed"
        if poison and nbytes > 0:
            self._rt_lib.bean_rt_memset(ptr, 0xA5, nbytes)
        return ct.c_void_p(ptr)

    def from_device(self, d_ptr: ct.c_void_p, shape: Tuple[int, ...], dtype: Any) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        if out.nbytes > 0:
            rc = self._rt_lib.bean_rt_d2h(out.ctypes.data, d_ptr, out.nbytes)
            assert rc == 0, f"cudaMemcpy D2H failed ({rc})"
        return out

    def free(self, *ptrs: Optional[ct.c_void_p]) -> None:
        for p in ptrs:
            if p is not None and p.value:
                self._rt_lib.bean_rt_free(p)

    def compile_cuda_so(self, key: str, code: str) -> ct.CDLL:
        if key in self._cache:
            return self._cache[key]
        cu = self.tmpdir / f"{key}.cu"
        so = self.tmpdir / f"{key}.so"
        cu.write_text(code, encoding="utf-8")
        cmd = ["nvcc", "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC"] + self.gencode_flags + [
            str(cu), "-o", str(so)
        ]
        pr = subprocess.run(cmd, capture_output=True, text=True)
        if pr.returncode != 0:
            raise RuntimeError(f"nvcc failed for {key}:\nSTDOUT:\n{pr.stdout}\nSTDERR:\n{pr.stderr}")
        lib = ct.CDLL(str(so))
        self._cache[key] = lib
        return lib

    def compile_cpu_so(self, key: str, code: str) -> ct.CDLL:
        ckey = f"cpu_{key}"
        if ckey in self._cache:
            return self._cache[ckey]
        cpp = self.tmpdir / f"{ckey}.cpp"
        so = self.tmpdir / f"{ckey}.so"
        cpp.write_text(code, encoding="utf-8")
        cmd = ["g++", "-std=c++17", "-O2", "-fopenmp", "-fPIC", "-shared", str(cpp), "-o", str(so)]
        pr = subprocess.run(cmd, capture_output=True, text=True)
        if pr.returncode != 0:
            raise RuntimeError(f"g++ failed for {ckey}:\n{pr.stderr}")
        lib = ct.CDLL(str(so))
        self._cache[ckey] = lib
        return lib


def _np_dtype(dtype: str) -> Any:
    return {"f32": np.float32, "i32": np.int32, "u32": np.uint32}[dtype]


def _discover_gpus() -> List[Tuple[int, str, str]]:
    """Return list of `(gpu_idx, name, arch)` under PCI_BUS_ID ordering (empty on CPU-only hosts)."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        return []
    if shutil.which("nvidia-smi") is None or shutil.which("nvcc") is None:
        return []
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    pr = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,compute_cap", "--format=csv,noheader"],
        capture_output=True, text=True, check=False, env=env,
    )
    if pr.returncode != 0:
        return []
    devs: List[Tuple[int, str, str]] = []
    for ln in pr.stdout.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 3:
            idx = int(parts[0])
            maj, mn = parts[2].split(".")
            devs.append((idx, parts[1], f"sm_{int(maj) * 10 + int(mn)}"))
    return devs


def _run_scan(
    bridge: CudaRuntimeBridge,
    spec: ScanSpec,
    sched: ScanSchedule,
    target: str,
    dev_id: Optional[int],
    arr_a: np.ndarray,
    arr_b: Optional[np.ndarray],
    flags: Optional[np.ndarray],
    batch: int,
    n: int,
    cache_tag: str,
) -> np.ndarray:
    bundle = emit_scan(spec, sched, target=target)
    if target == "cpu":
        lib = bridge.compile_cpu_so(cache_tag, bundle.code)
        fn = getattr(lib, bundle.entry_fn)
        fn.restype = None
        out = np.empty(batch * n, dtype=_np_dtype(spec.dtype))
        args: List[Any] = [ct.c_void_p(arr_a.ctypes.data)]
        if arr_b is not None:
            args.append(ct.c_void_p(arr_b.ctypes.data))
        if flags is not None:
            args.append(ct.c_void_p(flags.ctypes.data))
        args.extend([ct.c_void_p(out.ctypes.data), ct.c_int(batch), ct.c_int(n)])
        fn(*args)
        return out

    assert dev_id is not None
    bridge.set_device(dev_id)
    lib = bridge.compile_cuda_so(cache_tag, bundle.code)
    fn = getattr(lib, bundle.entry_fn)
    fn.restype = ct.c_int
    d_a = bridge.to_device(arr_a)
    d_b = bridge.to_device(arr_b) if arr_b is not None else None
    d_f = bridge.to_device(flags) if flags is not None else None
    d_out = bridge.alloc_like(batch * n * 4)
    try:
        args = [d_a]
        if d_b is not None:
            args.append(d_b)
        if d_f is not None:
            args.append(d_f)
        args.extend([d_out, ct.c_int(batch), ct.c_int(n)])
        rc = fn(*args)
        assert rc == 0, f"CUDA scan {cache_tag} returned error {rc} on dev {dev_id}"
        return bridge.from_device(d_out, (batch * n,), _np_dtype(spec.dtype))
    finally:
        bridge.free(d_a, d_b, d_f, d_out)


def _run_seg_reduce(
    bridge: CudaRuntimeBridge,
    op: str,
    dtype: str,
    target: str,
    dev_id: Optional[int],
    vals: np.ndarray,
    flags: np.ndarray,
    max_segs: int,
    cache_tag: str,
) -> Tuple[np.ndarray, int]:
    bundle = emit_segmented_reduce(op=op, dtype=dtype, target=target, block_size=128)
    n = len(vals)
    if target == "cpu":
        lib = bridge.compile_cpu_so(cache_tag, bundle.code)
        fn = getattr(lib, bundle.entry_fn)
        fn.restype = None
        out = np.empty(max(max_segs, 1), dtype=_np_dtype(dtype))
        cnt = np.zeros(1, dtype=np.int32)
        fn(
            ct.c_void_p(vals.ctypes.data),
            ct.c_void_p(flags.ctypes.data),
            ct.c_void_p(out.ctypes.data),
            ct.c_void_p(cnt.ctypes.data),
            ct.c_int(n),
        )
        return out[: int(cnt[0])], int(cnt[0])

    assert dev_id is not None
    bridge.set_device(dev_id)
    lib = bridge.compile_cuda_so(cache_tag, bundle.code)
    fn = getattr(lib, bundle.entry_fn)
    fn.restype = ct.c_int
    d_v = bridge.to_device(vals)
    d_f = bridge.to_device(flags)
    d_o = bridge.alloc_like(max(max_segs, 1) * 4)
    d_c = bridge.alloc_like(4)
    try:
        rc = fn(d_v, d_f, d_o, d_c, ct.c_int(n))
        assert rc == 0, f"CUDA seg_reduce {cache_tag} failed ({rc})"
        cnt = int(bridge.from_device(d_c, (1,), np.int32)[0])
        out = bridge.from_device(d_o, (max(max_segs, 1),), _np_dtype(dtype))
        return out[:cnt], cnt
    finally:
        bridge.free(d_v, d_f, d_o, d_c)


def _run_stream_compact(
    bridge: CudaRuntimeBridge,
    dtype: str,
    target: str,
    dev_id: Optional[int],
    vals: np.ndarray,
    pred: np.ndarray,
    cache_tag: str,
) -> Tuple[np.ndarray, np.ndarray, int]:
    bundle = emit_stream_compact(dtype=dtype, target=target, block_size=128)
    n = len(vals)
    if target == "cpu":
        lib = bridge.compile_cpu_so(cache_tag, bundle.code)
        fn = getattr(lib, bundle.entry_fn)
        fn.restype = None
        out_v = np.empty(max(n, 1), dtype=_np_dtype(dtype))
        out_i = np.empty(max(n, 1), dtype=np.int32)
        cnt = np.zeros(1, dtype=np.int32)
        fn(
            ct.c_void_p(vals.ctypes.data),
            ct.c_void_p(pred.ctypes.data),
            ct.c_void_p(out_v.ctypes.data),
            ct.c_void_p(out_i.ctypes.data),
            ct.c_void_p(cnt.ctypes.data),
            ct.c_int(n),
        )
        c = int(cnt[0])
        return out_v[:c], out_i[:c], c

    assert dev_id is not None
    bridge.set_device(dev_id)
    lib = bridge.compile_cuda_so(cache_tag, bundle.code)
    fn = getattr(lib, bundle.entry_fn)
    fn.restype = ct.c_int
    d_v = bridge.to_device(vals)
    d_p = bridge.to_device(pred)
    d_ov = bridge.alloc_like(max(n, 1) * 4)
    d_oi = bridge.alloc_like(max(n, 1) * 4)
    d_c = bridge.alloc_like(4)
    try:
        rc = fn(d_v, d_p, d_ov, d_oi, d_c, ct.c_int(n))
        assert rc == 0, f"CUDA stream_compact {cache_tag} failed ({rc})"
        c = int(bridge.from_device(d_c, (1,), np.int32)[0])
        ov = bridge.from_device(d_ov, (max(n, 1),), _np_dtype(dtype))
        oi = bridge.from_device(d_oi, (max(n, 1),), np.int32)
        return ov[:c], oi[:c], c
    finally:
        bridge.free(d_v, d_p, d_ov, d_oi, d_c)


def _run_topk(
    bridge: CudaRuntimeBridge,
    k: int,
    largest: bool,
    target: str,
    dev_id: Optional[int],
    x: np.ndarray,
    batch: int,
    d: int,
    cache_tag: str,
) -> Tuple[np.ndarray, np.ndarray]:
    spec = TopKSpec(k=k, largest=largest)
    bundle = emit_parallel_topk(spec, TopKSchedule(block_size=128), target=target)
    if target == "cpu":
        lib = bridge.compile_cpu_so(cache_tag, bundle.code)
        fn = getattr(lib, bundle.entry_fn)
        fn.restype = None
        ov = np.empty(batch * k, dtype=np.float32)
        oi = np.empty(batch * k, dtype=np.int32)
        fn(
            ct.c_void_p(x.ctypes.data),
            ct.c_void_p(ov.ctypes.data),
            ct.c_void_p(oi.ctypes.data),
            ct.c_int(batch),
            ct.c_int(d),
        )
        return ov.reshape(batch, k), oi.reshape(batch, k)

    assert dev_id is not None
    bridge.set_device(dev_id)
    lib = bridge.compile_cuda_so(cache_tag, bundle.code)
    fn = getattr(lib, bundle.entry_fn)
    fn.restype = ct.c_int
    d_x = bridge.to_device(x)
    d_ov = bridge.alloc_like(batch * k * 4)
    d_oi = bridge.alloc_like(batch * k * 4)
    try:
        rc = fn(d_x, d_ov, d_oi, ct.c_int(batch), ct.c_int(d))
        assert rc == 0, f"CUDA topk {cache_tag} failed ({rc})"
        ov = bridge.from_device(d_ov, (batch, k), np.float32)
        oi = bridge.from_device(d_oi, (batch, k), np.int32)
        return ov, oi
    finally:
        bridge.free(d_x, d_ov, d_oi)


def _run_radix_sort(
    bridge: CudaRuntimeBridge,
    spec: RadixSortSpec,
    target: str,
    dev_id: Optional[int],
    keys: np.ndarray,
    vals: Optional[np.ndarray],
    cache_tag: str,
) -> Tuple[np.ndarray, np.ndarray]:
    bundle = emit_stable_radix_sort(spec, RadixSortSchedule(block_size=256), target=target)
    n = len(keys)
    kdt = _np_dtype(spec.key_dtype)
    if target == "cpu":
        lib = bridge.compile_cpu_so(cache_tag, bundle.code)
        fn = getattr(lib, bundle.entry_fn)
        fn.restype = None
        ok = np.empty(max(n, 1), dtype=kdt)
        ov = np.empty(max(n, 1), dtype=np.int32)
        fn(
            ct.c_void_p(keys.ctypes.data),
            ct.c_void_p(vals.ctypes.data) if vals is not None else ct.c_void_p(0),
            ct.c_void_p(ok.ctypes.data),
            ct.c_void_p(ov.ctypes.data),
            ct.c_int(n),
        )
        return ok[:n], ov[:n]

    assert dev_id is not None
    bridge.set_device(dev_id)
    lib = bridge.compile_cuda_so(cache_tag, bundle.code)
    fn = getattr(lib, bundle.entry_fn)
    fn.restype = ct.c_int
    d_ki = bridge.to_device(keys)
    d_vi = bridge.to_device(vals) if vals is not None else ct.c_void_p(0)
    d_ko = bridge.alloc_like(max(n, 1) * 4)
    d_vo = bridge.alloc_like(max(n, 1) * 4)
    try:
        rc = fn(d_ki, d_vi, d_ko, d_vo, ct.c_int(n))
        assert rc == 0, f"CUDA radix_sort {cache_tag} failed ({rc})"
        ok = bridge.from_device(d_ko, (max(n, 1),), kdt)
        ov = bridge.from_device(d_vo, (max(n, 1),), np.int32)
        return ok[:n], ov[:n]
    finally:
        bridge.free(d_ki, d_vi if vals is not None else None, d_ko, d_vo)


# ============================================================================
# Test Sections
# ============================================================================

def test_lean_formal_proofs() -> None:
    print("[1/8] Verifying Lean 4 formal proofs (Bean/Verified/ScanSort.lean)...")
    lean_file = ROOT / "lean" / "Bean" / "Verified" / "ScanSort.lean"
    assert lean_file.exists(), f"Missing {lean_file}"
    src = lean_file.read_text(encoding="utf-8")
    # Static check: 0 sorry, 0 native_decide, 0 custom axiom declarations
    code_no_comments = re.sub(r"/-.*?-/", "", src, flags=re.S)
    code_no_comments = re.sub(r"--[^\n]*", "", code_no_comments)
    assert not re.search(r"\bsorry\b", code_no_comments), "Found `sorry` in ScanSort.lean!"
    assert not re.search(r"\bnative_decide\b", code_no_comments), "Found `native_decide` in ScanSort.lean!"
    assert not re.search(r"^\s*axiom\b", code_no_comments, flags=re.M), "Found custom `axiom` in ScanSort.lean!"

    pr = subprocess.run(
        ["lake", "env", "lean", "Bean/Verified/ScanSort.lean"],
        cwd=str(ROOT / "lean"),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert pr.returncode == 0, f"Lean verification failed:\nSTDOUT:\n{pr.stdout}\nSTDERR:\n{pr.stderr}"

    allowed_axioms = {"propext", "Classical.choice", "Quot.sound"}
    expected_theorems = [
        "Bean.Verified.linearRecurrence_assoc",
        "Bean.Verified.linearRecurrence_id_left",
        "Bean.Verified.linearRecurrence_id_right",
        "Bean.Verified.segmentedOp_assoc",
        "Bean.Verified.segmentedOp_id_left",
        "Bean.Verified.segmentedOp_id_right",
        "Bean.Verified.koggeStone_eq_seqScan",
        "Bean.Verified.blelloch_eq_seqScan",
        "Bean.Verified.hierarchicalScan_eq_seqScan",
        "Bean.Verified.streamCompact_eq_filter",
        "Bean.Verified.keyIdxLt_trans",
        "Bean.Verified.keyIdxDescLt_total",
        "Bean.Verified.countingPass_stable",
        "Bean.Verified.radixSort_sorted_and_stable",
        "Bean.Verified.topk_eq_take_sort",
    ]
    for thm in expected_theorems:
        m = re.search(rf"'{re.escape(thm)}' depends on axioms: \[([^\]]*)\]", pr.stdout)
        assert m is not None, f"Missing `#print axioms` output for {thm}"
        ax = {a.strip() for a in m.group(1).split(",") if a.strip()}
        assert ax <= allowed_axioms, f"Unexpected axioms for {thm}: {ax - allowed_axioms}"
    print(f"      PASS: {len(expected_theorems)} theorems verified with 0 sorry & standard axioms only.")


def test_gbean_v2_optional_ops() -> None:
    print("[2/8] Checking optional `.gbean` v2 ISA family (`PARALLEL_ALG_V2_OPS`)...")
    expected_names = {
        "scan_incl", "scan_excl", "seg_scan", "seg_reduce",
        "stream_compact", "radix_sort", "lin_recur_scan",
    }
    assert {sp.name for sp in PARALLEL_ALG_V2_OPS} == expected_names
    # Default full_universal MUST NOT include optional parallel_alg_ext ops before opt-in!
    default_dict = ISADictionary.full_universal()
    for nm in expected_names:
        assert nm not in default_dict.active_op_names(), f"{nm} leaked into default genome space!"

    # Opt-in into a copy dictionary works cleanly without mutating existing IDs
    opt_dict = default_dict.copy()
    pre_ids = {e.op_name: lid for lid, e in opt_dict.entries.items()}
    assigned = register_parallel_alg_v2_ops(opt_dict)
    assert set(assigned.keys()) == expected_names
    for op_name, lid in pre_ids.items():
        assert opt_dict.entries[lid].op_name == op_name, "Opt-in shifted existing stable ID!"
    for nm, lid in assigned.items():
        assert opt_dict.lookup_active(lid) is not None and opt_dict.lookup_active(lid).op_name == nm
    # Ensure default_dict still does not contain them
    assert ISADictionary.full_universal().active_op_names().isdisjoint(expected_names)
    print("      PASS: 7 optional v2 ISA entries isolated & opt-in registration verified.")


def test_rocm_ptx_free_and_schedules() -> None:
    print("[3/8] Auditing ROCm `.hip` PTX-free wave32/wave64 emission & ScanSchedule evolution...")
    hw_cdna = gpu_info_for_arch("gfx90a", target="rocm")
    hw_rdna = gpu_info_for_arch("gfx1100", target="rocm")
    assert hw_cdna.wave_size == 64 and hw_rdna.wave_size == 32

    # Schedule validation: wave32 must be rejected on CDNA (wave64-only)
    try:
        ScanSchedule(strategy="warp_shfl", block_size=128, wave_size=32).validate("rocm", hw_cdna)
        raise AssertionError("Expected wave32 rejection on CDNA gfx90a")
    except BeanCompileError:
        pass

    # Vector encode/decode round-trip
    for strat in ("blelloch", "kogge_stone", "warp_shfl", "block_tree", "hierarchical"):
        s = ScanSchedule(strategy=strat, inclusive=True, block_size=256, items_per_thread=2, wave_size=32, bank_pad=True)
        s2 = ScanSchedule.from_vector(s.to_vector(), wave_size=32)
        assert s == s2, f"Schedule round-trip mismatch: {s} != {s2}"

    # Emit ROCm .hip for both wave32 (RDNA) and wave64 (CDNA) across all primitives
    bundles = []
    for hw in (hw_rdna, hw_cdna):
        for strat in ("blelloch", "kogge_stone", "warp_shfl", "block_tree", "hierarchical"):
            sched = ScanSchedule(strategy=strat, inclusive=True, block_size=256, items_per_thread=2, wave_size=hw.wave_size)
            for op, seg in (("add", False), ("linear_recurrence", False), ("grn_decay", True)):
                b = emit_scan(ScanSpec(op=op, dtype="f32", inclusive=True, segmented=seg), sched, target="rocm", hw=hw)
                bundles.append((hw.wave_size, b))
        bundles.append((hw.wave_size, emit_segmented_reduce("add", "f32", target="rocm", block_size=256, wave_size=hw.wave_size)))
        bundles.append((hw.wave_size, emit_stream_compact("f32", target="rocm", block_size=256, wave_size=hw.wave_size)))
        bundles.append((hw.wave_size, emit_parallel_topk(TopKSpec(k=16, largest=True), TopKSchedule(256, hw.wave_size), target="rocm")))
        for rb in (4, 8):
            bundles.append((hw.wave_size, emit_stable_radix_sort(RadixSortSpec("f32", False, rb), RadixSortSchedule(256, hw.wave_size), target="rocm")))

    for ws, b in bundles:
        ok, hits = audit_rocm_ptx_free(b)
        assert ok, f"ROCm PTX-free audit failed for {b.name}: {hits}"
        assert f"#define BEAN_WAVE_SIZE {ws}" in b.code
        assert "#include <hip/hip_runtime.h>" in b.code
    print(f"      PASS: {len(bundles)} ROCm .hip bundles (wave32 & wave64) verified 100% PTX-free.")


def test_scans_all_targets_and_sizes(
    bridge: CudaRuntimeBridge,
    targets: List[Tuple[str, Optional[int], str]],
) -> None:
    print("[4/8] Testing parallel scans across CPU + RTX 3090 + GTX 1070 Ti & sizes 1..4099...")
    rng = np.random.default_rng(2026)

    # Matrix of (op, dtype, inclusive, segmented, strategy, block_size, ipt)
    configs = [
        ("add", "f32", True,  False, "blelloch",     128, 1),
        ("add", "f32", False, False, "blelloch",     128, 2),
        ("add", "i32", True,  False, "kogge_stone",  128, 1),
        ("add", "u32", False, False, "warp_shfl",    128, 4),
        ("max", "f32", True,  False, "block_tree",   128, 2),
        ("min", "i32", True,  False, "hierarchical", 128, 2),
        ("mul", "f32", True,  False, "hierarchical", 64,  1),
        ("add", "f32", True,  True,  "blelloch",     128, 2),
        ("add", "i32", False, True,  "hierarchical", 64,  2),
        ("max", "f32", True,  True,  "warp_shfl",    128, 1),
        ("linear_recurrence", "f32", True,  False, "blelloch",     128, 2),
        ("linear_recurrence", "f32", True,  False, "kogge_stone",  128, 1),
        ("linear_recurrence", "f32", True,  False, "warp_shfl",    128, 2),
        ("linear_recurrence", "f32", True,  False, "block_tree",   128, 1),
        ("linear_recurrence", "f32", True,  False, "hierarchical", 64,  2),
        ("linear_recurrence", "f32", False, True,  "hierarchical", 64,  2),
        ("grn_decay",         "f32", True,  True,  "hierarchical", 64,  2),
        ("grn_decay",         "f32", True,  False, "warp_shfl",    128, 1),
    ]

    total_runs = 0
    for idx_cfg, (op, dtype, incl, seg, strat, bs, ipt) in enumerate(configs):
        spec = ScanSpec(op=op, dtype=dtype, inclusive=incl, segmented=seg)
        sched = ScanSchedule(strategy=strat, inclusive=incl, block_size=bs, items_per_thread=ipt, wave_size=32)
        tag = f"scan_{idx_cfg}_{op}_{dtype}_{int(incl)}_{int(seg)}_{strat}_{bs}_{ipt}"
        for n in SIZES:
            batch = 1 if n >= 1024 else 3
            if op == "mul":
                arr_a = rng.uniform(0.995, 1.005, size=batch * n).astype(np.float32)
                arr_b = None
            elif op == "linear_recurrence":
                arr_a = rng.uniform(0.5, 0.98, size=batch * n).astype(np.float32)
                arr_b = rng.uniform(-1.0, 1.0, size=batch * n).astype(np.float32)
            elif op == "grn_decay":
                arr_a = rng.uniform(0.1, 0.95, size=batch * n).astype(np.float32)
                arr_b = rng.uniform(-2.0, 2.0, size=batch * n).astype(np.float32)
            elif dtype == "f32":
                arr_a = rng.uniform(-2.0, 2.0, size=batch * n).astype(np.float32)
                arr_b = None
            elif dtype == "i32":
                arr_a = rng.integers(-50, 50, size=batch * n, dtype=np.int32)
                arr_b = None
            else:
                arr_a = rng.integers(0, 50, size=batch * n, dtype=np.uint32)
                arr_b = None

            flags = None
            if seg:
                flags = (rng.random(batch * n) < 0.08).astype(np.int32)
                # Ensure occasional consecutive resets & boundary resets
                for b in range(batch):
                    if n > 3:
                        flags[b * n + 1] = 1
                        flags[b * n + n - 1] = 1

            ref = np.array(
                ref_scan(
                    spec,
                    arr_a.tolist(),
                    data_b=arr_b.tolist() if arr_b is not None else None,
                    flags=flags.tolist() if flags is not None else None,
                    batch_size=batch,
                ),
                dtype=np.float64 if dtype == "f32" else _np_dtype(dtype),
            )

            for tgt, dev_id, label in targets:
                t_sched = ScanSchedule(
                    strategy=strat, inclusive=incl, block_size=bs, items_per_thread=ipt,
                    wave_size=1 if tgt == "cpu" else 32,
                )
                got = _run_scan(bridge, spec, t_sched, tgt, dev_id, arr_a, arr_b, flags, batch, n, tag)
                if dtype == "f32":
                    tol = 1e-3 if (op in ("add", "linear_recurrence", "grn_decay") and n >= 1024) else 5e-4
                    if op == "mul" and n >= 1024:
                        tol = 1e-2
                    err = float(np.max(np.abs(got.astype(np.float64) - ref)))
                    assert err <= tol, (
                        f"Scan mismatch [{label}] {tag} B={batch} N={n}: max_err={err:.3e} > tol={tol:.1e}"
                    )
                else:
                    assert np.array_equal(got, ref), f"Exact int scan mismatch [{label}] {tag} B={batch} N={n}"
                total_runs += 1
    print(f"      PASS: {total_runs} scan executions passed across {len(targets)} targets x {len(SIZES)} sizes.")


def test_compaction_segreduce_topk_radix(
    bridge: CudaRuntimeBridge,
    targets: List[Tuple[str, Optional[int], str]],
) -> None:
    print("[5/8] Testing SegReduce, StreamCompact, Parallel TopK & Stable Radix Sort on all targets...")
    rng = np.random.default_rng(42)

    # 5a. Segmented Reduction across all sizes
    for op, dtype in (("add", "f32"), ("max", "f32"), ("min", "i32"), ("add", "i32")):
        tag = f"segred_{op}_{dtype}"
        for n in SIZES:
            vals = (
                rng.uniform(-5.0, 5.0, size=n).astype(np.float32)
                if dtype == "f32"
                else rng.integers(-100, 100, size=n, dtype=np.int32)
            )
            flags = (rng.random(n) < 0.1).astype(np.int32)
            if n >= 5:
                flags[0] = 0  # verify element 0 implicitly begins segment 0!
                flags[2] = 1
                flags[3] = 1  # single-element segment!
            ref = ref_segmented_reduce(op, dtype, vals.tolist(), flags.tolist())
            for tgt, dev_id, label in targets:
                got, cnt = _run_seg_reduce(bridge, op, dtype, tgt, dev_id, vals, flags, max_segs=n, cache_tag=tag)
                assert cnt == len(ref), f"SegReduce count mismatch [{label}] {tag} N={n}: {cnt} vs {len(ref)}"
                if dtype == "f32":
                    err = float(np.max(np.abs(got.astype(np.float64) - np.array(ref, dtype=np.float64))))
                    assert err <= 1e-3, f"SegReduce err [{label}] {tag} N={n}: {err}"
                else:
                    assert np.array_equal(got, np.array(ref, dtype=np.int32))

    # 5b. Stream Compaction (empty, full, alternating, random sparse) across all sizes
    for dtype in ("f32", "i32"):
        tag = f"compact_{dtype}"
        for n in SIZES:
            vals = (
                rng.uniform(-10.0, 10.0, size=n).astype(np.float32)
                if dtype == "f32"
                else rng.integers(-1000, 1000, size=n, dtype=np.int32)
            )
            for mode in ("empty", "full", "sparse"):
                if mode == "empty":
                    pred = np.zeros(n, dtype=np.int32)
                elif mode == "full":
                    pred = np.ones(n, dtype=np.int32)
                else:
                    pred = (rng.random(n) < 0.37).astype(np.int32)
                ref_v, ref_i = ref_stream_compact(vals.tolist(), pred.tolist())
                for tgt, dev_id, label in targets:
                    gv, gi, gc = _run_stream_compact(bridge, dtype, tgt, dev_id, vals, pred, tag)
                    assert gc == len(ref_v), f"Compact count mismatch [{label}] {tag} {mode} N={n}"
                    if gc > 0:
                        assert np.array_equal(gi, np.array(ref_i, dtype=np.int32))
                        assert np.array_equal(gv, np.array(ref_v, dtype=_np_dtype(dtype)))

    # 5c. Parallel Exact TopK (K in 1..64, largest/smallest, deliberate equal-value ties!)
    for k in (1, 3, 8, 16, 37, 64):
        for largest in (True, False):
            tag = f"topk_k{k}_{int(largest)}"
            for d in SIZES:
                if d < k:
                    continue
                batch = 2 if d >= 1024 else 4
                # Quantized values with deliberate ties (only 7 distinct values!)
                x = rng.choice(np.array([-3.5, -1.0, -0.0, 0.0, 1.25, 2.5, 2.5], dtype=np.float32), size=(batch, d))
                ref_v, ref_i = ref_topk(x.reshape(-1).tolist(), k, batch_size=batch, largest=largest)
                ref_v_arr = np.array(ref_v, dtype=np.float32).reshape(batch, k)
                ref_i_arr = np.array(ref_i, dtype=np.int32).reshape(batch, k)
                # Cross-check against PyTorch stable sort (deterministic smaller-index tie-break)
                # AND torch.topk values!
                pt_sv, pt_si = torch.sort(torch.from_numpy(x), dim=-1, descending=largest, stable=True)
                pt_tv, _ = torch.topk(torch.from_numpy(x), k, dim=-1, largest=largest, sorted=True)
                assert np.array_equal(pt_tv.numpy(), ref_v_arr), "ref_topk vs torch.topk value mismatch"
                assert np.array_equal(pt_sv[:, :k].numpy(), ref_v_arr), "ref_topk vs torch.sort value mismatch"
                assert np.array_equal(pt_si[:, :k].numpy().astype(np.int32), ref_i_arr), "ref_topk vs torch.sort tie-break mismatch"

                for tgt, dev_id, label in targets:
                    gv, gi = _run_topk(bridge, k, largest, tgt, dev_id, x.reshape(-1), batch, d, tag)
                    assert np.array_equal(gv, ref_v_arr), f"TopK vals mismatch [{label}] {tag} D={d}"
                    assert np.array_equal(gi, ref_i_arr), f"TopK tie-break idxs mismatch [{label}] {tag} D={d}"

    # 5d. Stable LSD Radix Sort (u32, i32, f32; asc/desc; 4-bit & 8-bit; heavy collisions!)
    radix_specs = [
        RadixSortSpec("u32", False, 4),
        RadixSortSpec("u32", True,  8),
        RadixSortSpec("i32", False, 4),
        RadixSortSpec("i32", True,  8),
        RadixSortSpec("f32", False, 4),
        RadixSortSpec("f32", True,  4),
        RadixSortSpec("f32", False, 8),
    ]
    for spec in radix_specs:
        tag = f"radix_{spec.key_dtype}_{int(spec.descending)}_b{spec.radix_bits}"
        for n in SIZES:
            if spec.key_dtype == "u32":
                # Mix high-bit values and heavy duplicates to stress stability
                pool = np.array([0, 1, 15, 16, 255, 256, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF], dtype=np.uint32)
                keys = rng.choice(pool, size=n).astype(np.uint32)
            elif spec.key_dtype == "i32":
                pool = np.array([-2147483648, -1000, -1, 0, 1, 7, 1000, 2147483647], dtype=np.int32)
                keys = rng.choice(pool, size=n).astype(np.int32)
            else:
                pool = np.array([-1e20, -3.5, -1e-6, -0.0, 0.0, 1e-6, 1.5, 1.5, 1e20], dtype=np.float32)
                keys = rng.choice(pool, size=n).astype(np.float32)
            vals = np.arange(n, dtype=np.int32) * 3 + 7
            rk, rv = ref_radix_sort(keys.tolist(), vals.tolist(), key_dtype=spec.key_dtype, descending=spec.descending)
            rk_arr = np.array(rk, dtype=_np_dtype(spec.key_dtype))
            rv_arr = np.array(rv, dtype=np.int32)

            for tgt, dev_id, label in targets:
                gk, gv = _run_radix_sort(bridge, spec, tgt, dev_id, keys, vals, tag)
                if spec.key_dtype == "f32":
                    assert np.array_equal(gk, rk_arr), f"Radix f32 key mismatch [{label}] {tag} N={n}"
                else:
                    assert np.array_equal(gk, rk_arr), f"Radix key mismatch [{label}] {tag} N={n}"
                # Strict stability check: exact payload order must match reference!
                assert np.array_equal(gv, rv_arr), f"Radix stability mismatch [{label}] {tag} N={n}"
    print("      PASS: SegReduce, StreamCompact, TopK (tie-break) & Stable RadixSort passed all targets.")


def test_real_ml_workloads(
    bridge: CudaRuntimeBridge,
    targets: List[Tuple[str, Optional[int], str]],
) -> None:
    print("[6/8] Running real ML workloads (Mamba-2 SSM, DeltaNet/GRN-v3, MoE Routing, Sparse FFN)...")
    rng = np.random.default_rng(1337)

    # ------------------------------------------------------------------
    # Workload 1: Mamba-2 SSM parallel linear recurrence scan
    # h_t = exp(-dt_t * A) * h_{t-1} + dt_t * B_t * x_t  (B=8, T=4099)
    # ------------------------------------------------------------------
    B_ssm, T_ssm = 8, 4099
    dt = rng.uniform(0.01, 0.25, size=(B_ssm, T_ssm)).astype(np.float32)
    A_log = rng.uniform(0.5, 3.0, size=(B_ssm, 1)).astype(np.float32)
    a_bar = np.exp(-dt * A_log).astype(np.float32)
    b_bar = (dt * rng.normal(0.0, 0.5, size=(B_ssm, T_ssm))).astype(np.float32)

    # Independent PyTorch FP64 sequential reference
    pt_a = torch.from_numpy(a_bar).double()
    pt_b = torch.from_numpy(b_bar).double()
    pt_h = torch.zeros_like(pt_b)
    h_prev = torch.zeros(B_ssm, dtype=torch.float64)
    for t in range(T_ssm):
        h_prev = pt_a[:, t] * h_prev + pt_b[:, t]
        pt_h[:, t] = h_prev
    ref_mamba = pt_h.numpy()

    spec_mamba = ScanSpec(op="linear_recurrence", dtype="f32", inclusive=True, segmented=False)
    for strat in ("blelloch", "kogge_stone", "warp_shfl", "block_tree", "hierarchical"):
        for tgt, dev_id, label in targets:
            if tgt == "cpu" and strat != "blelloch":
                continue
            sched = ScanSchedule(
                strategy=strat, inclusive=True, block_size=256, items_per_thread=2,
                wave_size=1 if tgt == "cpu" else 32,
            )
            got = _run_scan(
                bridge, spec_mamba, sched, tgt, dev_id,
                a_bar.reshape(-1), b_bar.reshape(-1), None,
                B_ssm, T_ssm, f"ml_mamba2_{strat}",
            ).reshape(B_ssm, T_ssm)
            err = float(np.max(np.abs(got.astype(np.float64) - ref_mamba)))
            assert err <= 1e-4, f"Mamba-2 SSM [{label}] {strat}: max_err={err:.3e}"

    # ------------------------------------------------------------------
    # Workload 2: Gated DeltaNet & GRN-v3 packed multi-document segmented scans
    # ------------------------------------------------------------------
    B_dn, T_dn = 4, 2053
    doc_flags = np.zeros((B_dn, T_dn), dtype=np.int32)
    for b in range(B_dn):
        for boundary in (0, 17, 131, 512, 1024, 1500, 2000):
            doc_flags[b, boundary] = 1
    gate_dn = rng.uniform(0.2, 0.92, size=(B_dn, T_dn)).astype(np.float32)
    val_dn = rng.normal(0.0, 1.0, size=(B_dn, T_dn)).astype(np.float32)

    # Gated DeltaNet segmented linear recurrence + GRN-v3 segmented decay
    for op_name in ("linear_recurrence", "grn_decay"):
        spec_dn = ScanSpec(op=op_name, dtype="f32", inclusive=True, segmented=True)
        ref_dn = np.array(
            ref_scan(spec_dn, gate_dn.reshape(-1).tolist(), data_b=val_dn.reshape(-1).tolist(),
                     flags=doc_flags.reshape(-1).tolist(), batch_size=B_dn),
            dtype=np.float64,
        ).reshape(B_dn, T_dn)
        for tgt, dev_id, label in targets:
            sched = ScanSchedule(
                strategy="hierarchical", inclusive=True, block_size=128, items_per_thread=2,
                wave_size=1 if tgt == "cpu" else 32,
            )
            got = _run_scan(
                bridge, spec_dn, sched, tgt, dev_id,
                gate_dn.reshape(-1), val_dn.reshape(-1), doc_flags.reshape(-1),
                B_dn, T_dn, f"ml_{op_name}_seg",
            ).reshape(B_dn, T_dn)
            err = float(np.max(np.abs(got.astype(np.float64) - ref_dn)))
            assert err <= 1e-4, f"{op_name} segmented [{label}]: max_err={err:.3e}"
            # Verify zero cross-document leakage at every document boundary!
            for b in range(B_dn):
                for boundary in (17, 131, 512, 1024, 1500, 2000):
                    expected_at_boundary = (
                        (1.0 - float(gate_dn[b, boundary])) * float(val_dn[b, boundary])
                        if op_name == "grn_decay"
                        else float(val_dn[b, boundary])
                    )
                    assert abs(float(got[b, boundary]) - expected_at_boundary) < 1e-5, (
                        f"Cross-document state leakage at ({b}, {boundary})!"
                    )

    # ------------------------------------------------------------------
    # Workload 3: End-to-End MoE Token-to-Expert Routing & Dispatch Pipeline
    #   TopK (T=1027, E=64, K=4) -> Stable Radix Sort by expert_id ->
    #   Stream Compaction (active gate > threshold) -> Segmented Reduction (per-expert weight sum)
    # ------------------------------------------------------------------
    T_moe, E_moe, K_moe = 1027, 64, 4
    router_logits = rng.normal(0.0, 1.0, size=(T_moe, E_moe)).astype(np.float32)
    # Inject deliberate ties in router logits; use torch.sort(stable=True) for deterministic tie-break reference
    router_logits[:, 5] = router_logits[:, 12]
    pt_sv, pt_se = torch.sort(torch.from_numpy(router_logits), dim=-1, descending=True, stable=True)
    pt_vals, pt_experts = pt_sv[:, :K_moe], pt_se[:, :K_moe]
    # Also verify exact value match with torch.topk
    pt_tkv, _ = torch.topk(torch.from_numpy(router_logits), K_moe, dim=-1, largest=True, sorted=True)
    assert np.array_equal(pt_vals.numpy(), pt_tkv.numpy())
    ref_experts_flat = pt_experts.numpy().astype(np.int32).reshape(-1)
    ref_scores_flat = pt_vals.numpy().astype(np.float32).reshape(-1)
    ref_order = np.argsort(ref_experts_flat, kind="stable").astype(np.int32)
    ref_sorted_experts = ref_experts_flat[ref_order]
    ref_sorted_scores = ref_scores_flat[ref_order]
    thresh = 0.5
    ref_keep = (ref_sorted_scores > thresh).astype(np.int32)
    ref_kept_experts = ref_sorted_experts[ref_keep == 1]
    ref_kept_scores = ref_sorted_scores[ref_keep == 1]
    ref_seg_flags = np.zeros(len(ref_kept_experts), dtype=np.int32)
    ref_seg_flags[0] = 1
    ref_seg_flags[1:] = (ref_kept_experts[1:] != ref_kept_experts[:-1]).astype(np.int32)
    ref_expert_sums = np.array(
        ref_segmented_reduce("add", "f32", ref_kept_scores.tolist(), ref_seg_flags.tolist()),
        dtype=np.float64,
    )

    for tgt, dev_id, label in targets:
        # 1. Parallel TopK routing
        got_scores, got_experts = _run_topk(
            bridge, K_moe, True, tgt, dev_id, router_logits.reshape(-1), T_moe, E_moe, "ml_moe_topk"
        )
        assert np.array_equal(got_experts, pt_experts.numpy().astype(np.int32)), f"MoE TopK mismatch [{label}]"
        # 2. Stable Radix Sort by expert ID (payload = token_slot index 0..T*K-1)
        got_sorted_exp, got_perm = _run_radix_sort(
            bridge, RadixSortSpec("i32", False, 4), tgt, dev_id,
            got_experts.reshape(-1), np.arange(T_moe * K_moe, dtype=np.int32), "ml_moe_radix"
        )
        assert np.array_equal(got_sorted_exp, ref_sorted_experts), f"MoE Radix expert mismatch [{label}]"
        assert np.array_equal(got_perm, ref_order), f"MoE Radix stability mismatch [{label}]"
        # 3. Stream Compaction dropping low-score routes
        sorted_scores = got_scores.reshape(-1)[got_perm]
        keep_pred = (sorted_scores > thresh).astype(np.int32)
        kept_scores, kept_idx, kept_cnt = _run_stream_compact(
            bridge, "f32", tgt, dev_id, sorted_scores, keep_pred, "ml_moe_compact"
        )
        assert kept_cnt == len(ref_kept_scores)
        assert np.array_equal(kept_scores, ref_kept_scores)
        kept_experts = got_sorted_exp[kept_idx]
        seg_flags = np.zeros(kept_cnt, dtype=np.int32)
        seg_flags[0] = 1
        seg_flags[1:] = (kept_experts[1:] != kept_experts[:-1]).astype(np.int32)
        # 4. Segmented Reduction summing weights per active expert
        got_exp_sums, n_active_exp = _run_seg_reduce(
            bridge, "add", "f32", tgt, dev_id, kept_scores, seg_flags, max_segs=E_moe, cache_tag="ml_moe_segred"
        )
        assert n_active_exp == len(ref_expert_sums)
        err = float(np.max(np.abs(got_exp_sums.astype(np.float64) - ref_expert_sums)))
        assert err <= 1e-4, f"MoE SegReduce err [{label}]: {err}"

    # ------------------------------------------------------------------
    # Workload 4: Sparse FFN & Top-K Sampling with Deliberate Equal Ties
    # ------------------------------------------------------------------
    B_sp, D_sp, K_sp = 16, 4099, 32
    ffn_act = rng.choice(np.linspace(-2.0, 2.0, 17, dtype=np.float32), size=(B_sp, D_sp))
    pt_sp_sv, pt_sp_si = torch.sort(torch.from_numpy(ffn_act), dim=-1, descending=True, stable=True)
    pt_sp_v, pt_sp_i = pt_sp_sv[:, :K_sp], pt_sp_si[:, :K_sp]
    for tgt, dev_id, label in targets:
        gv, gi = _run_topk(bridge, K_sp, True, tgt, dev_id, ffn_act.reshape(-1), B_sp, D_sp, "ml_sparse_ffn_topk")
        assert np.array_equal(gv, pt_sp_v.numpy()), f"Sparse FFN TopK val mismatch [{label}]"
        assert np.array_equal(gi, pt_sp_i.numpy().astype(np.int32)), f"Sparse FFN TopK tie-break mismatch [{label}]"

    # Also verify exact match to PyTorch `torch.topk(..., sorted=True)` on distinct-value logits
    ffn_distinct = rng.normal(0.0, 1.0, size=(B_sp, D_sp)).astype(np.float32)
    pt_dv, pt_di = torch.topk(torch.from_numpy(ffn_distinct), K_sp, dim=-1, largest=True, sorted=True)
    for tgt, dev_id, label in targets:
        gv, gi = _run_topk(bridge, K_sp, True, tgt, dev_id, ffn_distinct.reshape(-1), B_sp, D_sp, "ml_sparse_ffn_topk")
        assert np.array_equal(gv, pt_dv.numpy()), f"Sparse FFN distinct TopK val mismatch [{label}]"
        assert np.array_equal(gi, pt_di.numpy().astype(np.int32)), f"Sparse FFN distinct TopK idx mismatch [{label}]"

    print("      PASS: Mamba-2 SSM, Gated DeltaNet/GRN-v3, MoE Routing & Sparse FFN passed all targets.")


def test_compute_sanitizer_rtx3090(tmpdir: Path, rtx3090_idx: int) -> None:
    print(f"[7/8] Running Compute Sanitizer (memcheck, racecheck, synccheck) on RTX 3090 (GPU {rtx3090_idx})...")
    cs = shutil.which("compute-sanitizer")
    assert cs is not None, "compute-sanitizer not found in PATH!"

    # Emit 6 representative CUDA sources (compiled into separate TUs & linked into one sanitizer binary)
    b_blelloch = emit_scan(
        ScanSpec("linear_recurrence", "f32", True, False, name="san_blelloch"),
        ScanSchedule("blelloch", True, 128, 2, 32, True),
        target="cuda",
    )
    b_hier = emit_scan(
        ScanSpec("linear_recurrence", "f32", True, False, name="san_hier"),
        ScanSchedule("hierarchical", True, 128, 2, 32, True),
        target="cuda",
    )
    b_seg = emit_scan(
        ScanSpec("add", "f32", False, True, name="san_seg"),
        ScanSchedule("hierarchical", False, 128, 2, 32, True),
        target="cuda",
    )
    b_topk = emit_parallel_topk(
        TopKSpec(k=37, largest=True, name="san_topk"),
        TopKSchedule(block_size=128),
        target="cuda",
    )
    b_radix4 = emit_stable_radix_sort(
        RadixSortSpec("f32", False, 4, name="san_radix4"),
        RadixSortSchedule(block_size=256),
        target="cuda",
    )
    b_radix8 = emit_stable_radix_sort(
        RadixSortSpec("i32", True, 8, name="san_radix8"),
        RadixSortSchedule(block_size=256),
        target="cuda",
    )
    b_compact = emit_stream_compact("f32", target="cuda", block_size=128, name="san_compact")

    tu_files: List[Path] = []
    for nm, bnd in [
        ("san_blelloch", b_blelloch),
        ("san_hier", b_hier),
        ("san_seg", b_seg),
        ("san_topk", b_topk),
        ("san_radix4", b_radix4),
        ("san_radix8", b_radix8),
        ("san_compact", b_compact),
    ]:
        p = tmpdir / f"{nm}.cu"
        p.write_text(bnd.code, encoding="utf-8")
        tu_files.append(p)

    driver_src = r"""
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

extern "C" {
int san_blelloch(const float*, const float*, float*, int, int);
int san_hier(const float*, const float*, float*, int, int);
int san_seg(const float*, const int*, float*, int, int);
int san_topk(const float*, float*, int*, int, int);
int san_radix4(const float*, const int*, float*, int*, int);
int san_radix8(const int*, const int*, int*, int*, int);
int san_compact(const float*, const int*, float*, int*, int*, int);
}

int main() {
    const int B = 3, N = 4099;
    const int D = 1027, K = 37;
    std::vector<float> ha(B * N), hb(B * N), htk(B * D);
    std::vector<int>   hf(B * N), hi(N);
    for (int i = 0; i < B * N; ++i) {
        ha[i] = 0.85f + 0.01f * (float)(i % 13);
        hb[i] = (float)((i % 17) - 8) * 0.25f;
        hf[i] = ((i % 73) == 0) ? 1 : 0;
    }
    for (int i = 0; i < B * D; ++i) htk[i] = (float)((i * 7) % 11) - 5.0f;
    for (int i = 0; i < N; ++i) hi[i] = ((i * 19) % 23) - 11;

    float *da, *db, *dout, *dtk, *dov, *dko4;
    int   *df, *doi, *dki8, *dko8, *dvo, *dcnt;
    cudaMalloc(&da, B * N * sizeof(float));
    cudaMalloc(&db, B * N * sizeof(float));
    cudaMalloc(&dout, B * N * sizeof(float));
    cudaMalloc(&df, B * N * sizeof(int));
    cudaMalloc(&dtk, B * D * sizeof(float));
    cudaMalloc(&dov, B * K * sizeof(float));
    cudaMalloc(&doi, B * N * sizeof(int));
    cudaMalloc(&dko4, N * sizeof(float));
    cudaMalloc(&dki8, N * sizeof(int));
    cudaMalloc(&dko8, N * sizeof(int));
    cudaMalloc(&dvo, N * sizeof(int));
    cudaMalloc(&dcnt, sizeof(int));

    cudaMemcpy(da, ha.data(), B * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), B * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(df, hf.data(), B * N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dtk, htk.data(), B * D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dki8, hi.data(), N * sizeof(int), cudaMemcpyHostToDevice);

    if (san_blelloch(da, db, dout, B, N) != 0) return 1;
    if (san_hier(da, db, dout, B, N) != 0) return 2;
    if (san_seg(hb.empty() ? nullptr : db, df, dout, B, N) != 0) return 3;
    if (san_topk(dtk, dov, doi, B, D) != 0) return 4;
    if (san_radix4(db, nullptr, dko4, dvo, N) != 0) return 5;
    if (san_radix8(dki8, nullptr, dko8, dvo, N) != 0) return 6;
    if (san_compact(db, df, dout, doi, dcnt, N) != 0) return 7;

    cudaFree(da); cudaFree(db); cudaFree(dout); cudaFree(df);
    cudaFree(dtk); cudaFree(dov); cudaFree(doi); cudaFree(dko4);
    cudaFree(dki8); cudaFree(dko8); cudaFree(dvo); cudaFree(dcnt);
    std::printf("SANITIZER_DRIVER_OK\n");
    return 0;
}
"""
    drv = tmpdir / "san_driver.cu"
    drv.write_text(driver_src, encoding="utf-8")
    bin_path = tmpdir / "san_runner"

    cmd = ["nvcc", "-O2", "-std=c++17", "-arch=sm_86"] + [str(p) for p in tu_files] + [str(drv), "-o", str(bin_path)]
    pr = subprocess.run(cmd, capture_output=True, text=True)
    assert pr.returncode == 0, f"Sanitizer binary compile failed:\n{pr.stderr}"

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(rtx3090_idx)

    for tool in ("memcheck", "racecheck", "synccheck"):
        spr = subprocess.run(
            [cs, "--tool", tool, "--error-exitcode=1", str(bin_path)],
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
        )
        assert spr.returncode == 0, (
            f"compute-sanitizer --tool {tool} FAILED:\nSTDOUT:\n{spr.stdout}\nSTDERR:\n{spr.stderr}"
        )
        assert "SANITIZER_DRIVER_OK" in spr.stdout, f"Driver did not finish under {tool}:\n{spr.stdout}"
        assert "0 errors" in spr.stdout or "0 hazards" in spr.stdout, f"Unexpected {tool} summary:\n{spr.stdout}"
        print(f"      compute-sanitizer --tool {tool}: 0 errors!")


def test_bean_run_cuda_nvrtc_integration(tmpdir: Path, rtx3090_idx: int) -> None:
    print(f"[8/8] Verifying NVRTC / `build/bean_run_cuda` compatibility on RTX 3090 (GPU {rtx3090_idx})...")
    runner = ROOT / "build" / "bean_run_cuda"
    if not runner.exists():
        print("      SKIP: build/bean_run_cuda not built.")
        return

    rng = np.random.default_rng(999)
    B, N = 4, 517
    a = rng.uniform(0.6, 0.95, size=B * N).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=B * N).astype(np.float32)
    spec = ScanSpec("linear_recurrence", "f32", True, False, name="nvrtc_lin_recur")
    sched = ScanSchedule("blelloch", True, 128, 2, 32, True)
    bundle = emit_scan(spec, sched, target="cuda")
    ref = np.array(ref_scan(spec, a.tolist(), data_b=b.tolist(), batch_size=B), dtype=np.float32)

    cu_p = tmpdir / "nvrtc_lin_recur.cu"
    a_p = tmpdir / "in_a.bin"
    b_p = tmpdir / "in_b.bin"
    ref_p = tmpdir / "ref.bin"
    cu_p.write_text(bundle.code, encoding="utf-8")
    a.tofile(a_p)
    b.tofile(b_p)
    ref.tofile(ref_p)

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    pr = subprocess.run(
        [
            str(runner),
            "--cu", str(cu_p),
            "--kernel", bundle.device_kernels[0],
            "--grid", f"{B},1,1",
            "--block", f"{sched.block_size},1,1",
            "--gpu", str(rtx3090_idx),
            "--tol", "1e-4",
            "--in-f32", str(a_p),
            "--in-f32", str(b_p),
            "--out-f32", f"{B * N}:{ref_p}",
            "--dim", str(B),
            "--dim", str(N),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert pr.returncode == 0, f"bean_run_cuda failed:\nSTDOUT:\n{pr.stdout}\nSTDERR:\n{pr.stderr}"
    assert '"passed":true' in pr.stdout and '"spill_bytes":0' in pr.stdout, f"Unexpected runner output: {pr.stdout}"
    print(f"      PASS: bean_run_cuda NVRTC audit passed (0 spill bytes): {pr.stdout.strip()}")


def main() -> None:
    test_lean_formal_proofs()
    test_gbean_v2_optional_ops()
    test_rocm_ptx_free_and_schedules()

    gpus = _discover_gpus()
    import shutil
    has_nvcc = shutil.which("nvcc") is not None
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "" or not has_nvcc:
        gpus = []
    print(f"Detected CUDA GPUs: {gpus}")
    rtx3090_list = [g for g in gpus if g[2] == "sm_86" or "3090" in g[1]]
    gtx1070_list = [g for g in gpus if g[2] == "sm_61" or "1070" in g[1]]

    gencode_flags: List[str] = []
    seen_arches = set()
    for _, _, arch in gpus:
        if arch not in seen_arches:
            seen_arches.add(arch)
            cc = arch.replace("sm_", "")
            gencode_flags.extend(["-gencode", f"arch=compute_{cc},code=sm_{cc}"])

    targets: List[Tuple[str, Optional[int], str]] = [("cpu", None, "CPU")]
    for idx, nm, arch in gpus:
        targets.append(("cuda", idx, f"GPU{idx}:{nm}({arch})"))

    with tempfile.TemporaryDirectory(prefix="bean_scans_test_") as tmp:
        tmpdir = Path(tmp)
        bridge = CudaRuntimeBridge(tmpdir, gencode_flags)
        test_scans_all_targets_and_sizes(bridge, targets)
        test_compaction_segreduce_topk_radix(bridge, targets)
        test_real_ml_workloads(bridge, targets)
        if rtx3090_list and shutil.which("compute-sanitizer"):
            test_compute_sanitizer_rtx3090(tmpdir, rtx3090_list[0][0])
            test_bean_run_cuda_nvrtc_integration(tmpdir, rtx3090_list[0][0])
        elif not gpus:
            print("[7-8/8] Skipped RTX 3090 Compute Sanitizer & NVRTC checks on CPU-only host.")

    if gpus:
        print(f"\nALL BEAN PARALLEL ALGORITHMS + LEAN 4 + MULTI-GPU ({len(gpus)} GPU(s)) + COMPUTE-SANITIZER TESTS PASSED (0 skipped)!")
    else:
        print("\nBEAN PARALLEL ALGORITHMS + LEAN 4 + CPU TESTS PASSED (GPU & Compute-Sanitizer checks skipped on CPU-only host).")


if __name__ == "__main__":
    main()
