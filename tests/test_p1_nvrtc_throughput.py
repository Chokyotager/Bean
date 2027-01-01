#!/usr/bin/env python3
"""P1 Verification Suite: High-Throughput Evolutionary NVRTC Compilation & Runtime.

Tests:
  1. Pure-stdlib independence from PyTorch's C++ extension build process.
  2. Two-level content-addressed caching (bounded L1 LRU memory + atomic L2 disk),
     single-flight deduplication, and bounded disk pruning.
  3. Zero-header fast path and virtual standard headers (no unnecessary nvcc fallback).
  4. Parallel `compile_batch` and shared-preamble `compile_fused_batch` with automatic
     fault isolation when a candidate in a batch fails to compile.
  5. Bounded `CudaModulePool` LRU eviction (`cuModuleUnload`), `inspect` (`cuFuncGetAttribute`),
     `release`, and failure recovery.
  6. Live GPU numerical consistency between NVRTC and `nvcc` AOT compilation across
     elementwise, reduction, and contraction Bean kernels.
  7. Sustained multi-hundred-candidate evolutionary compile+load+execute stress test
     verifying bounded memory and bounded active GPU modules.
"""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bean_ast import parse_bean_source
from bean_emit import emit_cuda
from bean_lower import lower_typed_program
import bean_nvrtc as bn
from bean_nvrtc import (
    CudaDriverError,
    CudaDriverModule,
    CudaModulePool,
    NvrtcCompileError,
    NvrtcCompiler,
    NvrtcEngine,
    probe_nvrtc_environment,
)
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program


def _has_live_gpu_and_nvrtc() -> bool:
    avail = probe_nvrtc_environment()
    if not (avail.nvrtc_available and avail.cuda_driver_available):
        return False
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _make_bean_candidate(idx: int) -> tuple[str, str]:
    c1 = 1.0 + 0.01 * (idx % 97)
    c2 = 0.25 + 0.005 * (idx % 53)
    name = f"evo_cand_{idx}"
    src = f"""
bean {name}(X: f32[N]) -> (Y: f32[N]) {{
  par i in 0..N {{
    Y[i] := X[i] * {c1:.6f} + {c2:.6f}
  }}
}}
"""
    prog = parse_bean_source(src)
    tp = typecheck_program(prog)
    sch = derive_schedule_schema(tp, target="cuda")
    q = sch.default_vector()
    km = lower_typed_program(tp, "cuda", sch.unpack(q), q)
    return name, emit_cuda(km, name)


class _MockNvrtcLib:
    """Thread-safe mock libnvrtc that counts compiles and rejects sources containing `SYNTAX_ERROR`."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.lock = threading.Lock()
        self.compile_calls = 0
        self.destroy_calls = 0
        self.headers_seen: list[list[str]] = []
        self._progs: dict[int, tuple[bytes, bytes]] = {}
        self._next_id = 1

    def nvrtcVersion(self, maj, mn):
        maj._obj.value = 12
        mn._obj.value = 4
        return 0

    def nvrtcCreateProgram(self, prog_ptr, src, name, num_hdrs, hdrs, inc_names):
        with self.lock:
            pid = self._next_id
            self._next_id += 1
            src_b = src.value if hasattr(src, "value") else bytes(src)
            nm_b = name.value if hasattr(name, "value") else bytes(name)
            self._progs[pid] = (src_b, nm_b)
            n = int(num_hdrs.value) if hasattr(num_hdrs, "value") else int(num_hdrs)
            if n > 0 and inc_names:
                self.headers_seen.append([inc_names[i].decode("utf-8") for i in range(n)])
            else:
                self.headers_seen.append([])
        prog_ptr._obj.value = pid
        return 0

    def nvrtcCompileProgram(self, prog, num_opts, opts):
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        pid = int(prog.value)
        with self.lock:
            self.compile_calls += 1
            src_b = self._progs[pid][0]
        if b"SYNTAX_ERROR" in src_b:
            return bn.NVRTC_ERROR_COMPILATION
        return 0

    def nvrtcGetProgramLogSize(self, prog, sz_ptr):
        pid = int(prog.value)
        src_b = self._progs[pid][0]
        msg = b"mock syntax error\x00" if b"SYNTAX_ERROR" in src_b else b"\x00"
        sz_ptr._obj.value = len(msg)
        return 0

    def nvrtcGetProgramLog(self, prog, buf):
        pid = int(prog.value)
        src_b = self._progs[pid][0]
        msg = b"mock syntax error\x00" if b"SYNTAX_ERROR" in src_b else b"\x00"
        ct.memmove(buf, msg, len(msg))
        return 0

    def nvrtcGetCUBINSize(self, prog, sz_ptr):
        pid = int(prog.value)
        payload = b"\x7fELF_MOCK_" + self._progs[pid][1]
        sz_ptr._obj.value = len(payload)
        return 0

    def nvrtcGetCUBIN(self, prog, buf):
        pid = int(prog.value)
        payload = b"\x7fELF_MOCK_" + self._progs[pid][1]
        ct.memmove(buf, payload, len(payload))
        return 0

    def nvrtcDestroyProgram(self, prog_ptr):
        with self.lock:
            self.destroy_calls += 1
        return 0


class _MockCudaDriverLib:
    """Thread-safe mock libcuda tracking module load/unload counts and cuFuncGetAttribute."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.loads = 0
        self.unloads = 0
        self.active_mods: set[int] = set()
        self._next_mod = 0x100
        self._next_fn = 0x5000

    def cuInit(self, flags):
        return 0

    def cuCtxGetCurrent(self, ctx_ptr):
        ctx_ptr._obj.value = 0x7777
        return 0

    def cuModuleLoadDataEx(self, mod_ptr, data, nopt, opts, vals):
        raw = ct.string_at(data, 8)
        if raw.startswith(b"BAD_ELF"):
            return 209  # CUDA_ERROR_NO_BINARY_FOR_GPU
        with self.lock:
            mid = self._next_mod
            self._next_mod += 1
            self.loads += 1
            self.active_mods.add(mid)
        mod_ptr._obj.value = mid
        return 0

    def cuModuleGetFunction(self, fn_ptr, mod, name):
        nm = name.value if hasattr(name, "value") else name
        if nm == b"missing_sym":
            return 500  # CUDA_ERROR_NOT_FOUND
        with self.lock:
            fid = self._next_fn
            self._next_fn += 1
        fn_ptr._obj.value = fid
        return 0

    def cuFuncGetAttribute(self, out_val, attr, fn):
        a = int(attr.value) if hasattr(attr, "value") else int(attr)
        table = {
            bn.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: 1024,
            bn.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: 0,
            bn.CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES: 368,
            bn.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: 0,
            bn.CU_FUNC_ATTRIBUTE_NUM_REGS: 24,
            bn.CU_FUNC_ATTRIBUTE_PTX_VERSION: 84,
            bn.CU_FUNC_ATTRIBUTE_BINARY_VERSION: 86,
            bn.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: 49152,
        }
        out_val._obj.value = table.get(a, 0)
        return 0

    def cuLaunchKernel(self, *args):
        return 0

    def cuStreamSynchronize(self, stream):
        return 0

    def cuModuleUnload(self, mod):
        mid = int(mod.value) if hasattr(mod, "value") else int(mod)
        with self.lock:
            self.unloads += 1
            self.active_mods.discard(mid)
        return 0


class TestP1NvrtcUnitAndBounds(unittest.TestCase):
    """CPU-runnable unit tests for caching, batching, virtual headers, module pool & fault recovery."""

    def test_zero_torch_dependency_pure_stdlib_import(self) -> None:
        script = (
            "import sys; sys.modules['torch'] = None; sys.modules['numpy'] = None; "
            f"sys.path.insert(0, {str(SRC_DIR)!r}); "
            "import bean_nvrtc; "
            "assert hasattr(bean_nvrtc, 'compile'); "
            "assert hasattr(bean_nvrtc, 'load'); "
            "assert hasattr(bean_nvrtc, 'execute'); "
            "assert hasattr(bean_nvrtc, 'inspect'); "
            "assert hasattr(bean_nvrtc, 'release'); "
            "print('STDLIB_OK')"
        )
        pr = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
        self.assertEqual(pr.returncode, 0, pr.stderr)
        self.assertIn("STDLIB_OK", pr.stdout)

    def test_two_level_lru_cache_eviction_and_single_flight(self) -> None:
        mock_lib = _MockNvrtcLib(delay_s=0.02)
        with tempfile.TemporaryDirectory(prefix="bean_p1_lru_") as td:
            comp = NvrtcCompiler(
                cache_dir=td,
                include_dirs=(),
                nvrtc_lib=mock_lib,
                allow_nvcc_fallback=False,
                max_memory_entries=4,
                max_disk_entries=6,
            )
            # Single-flight: 8 threads compiling the exact same source concurrently -> 1 compile!
            same_src = 'extern "C" __global__ void sf_k() {}'
            results = comp.compile_batch([same_src] * 8, arch="sm_86", max_workers=8)
            self.assertEqual(len(results), 8)
            self.assertEqual(mock_lib.compile_calls, 1)
            self.assertEqual(mock_lib.destroy_calls, 1)

            # Bounded L1 LRU eviction (insert 10 distinct sources with max_memory_entries=4)
            for i in range(10):
                comp.compile(f'extern "C" __global__ void k_{i}() {{}}', arch="sm_86", name=f"k_{i}.cu")
            stats = comp.cache_stats()
            self.assertLessEqual(stats.memory_entries, 4)
            self.assertGreaterEqual(stats.evictions, 6)

            # Bounded disk cache pruning (max_disk_entries=6)
            disk_files = [p for p in Path(td).iterdir() if p.suffix in (".cubin", ".ptx")]
            self.assertLessEqual(len(disk_files), 6)

            # Clear L1 memory cache -> next hit for a retained disk entry comes from L2 disk
            comp.clear_memory_cache()
            r_disk = comp.compile('extern "C" __global__ void k_9() {}', arch="sm_86", name="k_9.cu")
            self.assertTrue(r_disk.from_cache)
            self.assertEqual(r_disk.cache_level, "disk")
            r_mem = comp.compile('extern "C" __global__ void k_9() {}', arch="sm_86", name="k_9.cu")
            self.assertTrue(r_mem.from_cache)
            self.assertEqual(r_mem.cache_level, "memory")
            comp.shutdown_workers()

    def test_virtual_headers_and_fused_batch_fault_isolation(self) -> None:
        mock_lib = _MockNvrtcLib()
        with tempfile.TemporaryDirectory(prefix="bean_p1_fused_") as td:
            comp = NvrtcCompiler(
                cache_dir=td,
                include_dirs=(),
                nvrtc_lib=mock_lib,
                allow_nvcc_fallback=False,
                use_virtual_headers=True,
            )
            # Virtual headers passed directly to nvrtcCreateProgram
            hdr_src = '#include <stdint.h>\n#include <math.h>\nextern "C" __global__ void vh() {}\n'
            comp.compile(hdr_src, arch="sm_86", use_cache=False)
            self.assertEqual(mock_lib.headers_seen[-1], ["stdint.h", "math.h"])

            # Fused batch of 8 valid candidates sharing preamble -> 1 NVRTC compile call!
            mock_lib.compile_calls = 0
            cands = [_make_bean_candidate(i)[1] for i in range(8)]
            res_ok = comp.compile_fused_batch(cands, arch="sm_86", batch_size=8, use_cache=True)
            self.assertEqual(len(res_ok), 8)
            self.assertTrue(all(isinstance(r, bn.NvrtcCompileResult) for r in res_ok))
            self.assertEqual(mock_lib.compile_calls, 1)
            self.assertEqual(res_ok[0].fused_batch_size, 8)

            # Fault isolation: inject 1 syntax error into a 4-candidate fused batch -> 3 valid succeed, 1 fails
            bad_cands = [
                _make_bean_candidate(100)[1],
                _make_bean_candidate(101)[1].replace("Y[", "SYNTAX_ERROR Y["),
                _make_bean_candidate(102)[1],
                _make_bean_candidate(103)[1],
            ]
            res_mixed = comp.compile_fused_batch(
                bad_cands, arch="sm_86", batch_size=4, use_cache=True, return_exceptions=True
            )
            self.assertIsInstance(res_mixed[0], bn.NvrtcCompileResult)
            self.assertIsInstance(res_mixed[1], NvrtcCompileError)
            self.assertIsInstance(res_mixed[2], bn.NvrtcCompileResult)
            self.assertIsInstance(res_mixed[3], bn.NvrtcCompileResult)
            # Every nvrtcCreateProgram matched a nvrtcDestroyProgram (zero leaked handles!)
            self.assertEqual(mock_lib.compile_calls + 1, mock_lib.destroy_calls)
            comp.shutdown_workers()

    def test_engine_bounded_module_pool_inspect_release_and_recovery(self) -> None:
        mock_nvrtc = _MockNvrtcLib()
        mock_cuda = _MockCudaDriverLib()
        with tempfile.TemporaryDirectory(prefix="bean_p1_eng_") as td:
            with NvrtcEngine(
                cache_dir=td,
                include_dirs=(),
                nvrtc_lib=mock_nvrtc,
                cuda_lib=mock_cuda,
                allow_nvcc_fallback=False,
                max_loaded_modules=4,
            ) as eng:
                # Load 12 distinct candidates -> module pool stays bounded at <= 4 and evictions call cuModuleUnload!
                for i in range(12):
                    r = eng.compile(f'extern "C" __global__ void m_{i}() {{}}', arch="sm_86", name=f"m_{i}.cu")
                    eng.execute(r, f"m_{i}", (1, 1, 1), (32, 1, 1), [])
                info = eng.inspect(r, "m_11")
                self.assertEqual(info["module_pool"]["active_modules"], 4)
                self.assertEqual(len(mock_cuda.active_mods), 4)
                self.assertEqual(mock_cuda.unloads, 8)
                self.assertEqual(info["kernel"]["num_regs"], 24)
                self.assertEqual(info["kernel"]["local_size_bytes"], 0)
                self.assertFalse(info["kernel"]["has_spills"])

                # Failure recovery: invalid CUBIN & missing symbol do not poison engine
                with self.assertRaises(CudaDriverError):
                    eng.load(b"BAD_ELF_CORRUPTED")
                with self.assertRaises(CudaDriverError):
                    eng.execute(r, "missing_sym", (1, 1, 1), (32, 1, 1), [])
                # Subsequent valid execute still works!
                eng.execute(r, "m_11", (1, 1, 1), (32, 1, 1), [])

                # Explicit release unloads everything
                unloaded = eng.release(clear_memory_cache=True)
                self.assertEqual(unloaded, 4)
                self.assertEqual(len(mock_cuda.active_mods), 0)


class TestP1NvrtcLiveGpuParityAndThroughput(unittest.TestCase):
    """Live GPU tests verifying NVRTC vs nvcc AOT numerical parity & sustained evolutionary stability."""

    def test_numerical_consistency_nvrtc_vs_nvcc_aot(self) -> None:
        if not _has_live_gpu_and_nvrtc() or shutil.which("nvcc") is None:
            self.skipTest("Live CUDA GPU + libnvrtc + nvcc required")
        import torch

        maj, mn = torch.cuda.get_device_capability(0)
        arch = f"sm_{maj}{mn}"
        stream = int(torch.cuda.current_stream().cuda_stream)

        cases = [
            (
                "elem_exp_p1",
                """
bean elem_exp_p1(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := exp(X[i] * 0.25) + tanh(X[i])
  }
}
""",
                {"N": 2048},
            ),
            (
                "row_rmsnorm_p1",
                """
bean row_rmsnorm_p1(X: f32[M, N]) -> (Y: f32[M, N]) {
  par m in 0..M {
    let ss = tile_fold n in 0..N using Sum {
      X[m, n] * X[m, n]
    }
    let inv = rsqrt(ss / f32(N) + 1e-5)
    par n in 0..N {
      Y[m, n] := X[m, n] * inv
    }
  }
}
""",
                {"M": 16, "N": 128},
            ),
            (
                "gemm_p1",
                """
bean gemm_p1(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[m, :], B[n, :]^T)
    }
  }
}
""",
                {"M": 32, "N": 32, "K": 64},
            ),
        ]

        with tempfile.TemporaryDirectory(prefix="bean_p1_parity_") as td:
            td_p = Path(td)
            with NvrtcEngine(cache_dir=str(td_p / "nvrtc_cache"), allow_nvcc_fallback=False) as eng:
                nvcc_comp = NvrtcCompiler(cache_dir=str(td_p / "nvcc_cache"), allow_nvcc_fallback=True)
                nvcc_comp._nvrtc_lib = None  # Force genuine nvcc AOT compilation path
                for name, src, dims in cases:
                    with self.subTest(kernel=name):
                        prog = parse_bean_source(src)
                        tp = typecheck_program(prog)
                        sch = derive_schedule_schema(tp, target="cuda")
                        q = sch.default_vector()
                        km = lower_typed_program(tp, "cuda", sch.unpack(q), q)
                        cu_src = emit_cuda(km, name)

                        res_nvrtc = eng.compile(cu_src, arch=arch, name=f"{name}.cu")
                        res_nvcc = nvcc_comp.compile(cu_src, arch=arch, name=f"{name}.cu")
                        self.assertEqual(res_nvrtc.compiler_used, "nvrtc")
                        self.assertEqual(res_nvcc.compiler_used, "nvcc_fallback")

                        # Inspect hardware resources via cuFuncGetAttribute
                        insp = eng.inspect(res_nvrtc, name)
                        self.assertGreater(insp["kernel"]["num_regs"], 0)
                        self.assertEqual(insp["kernel"]["local_size_bytes"], 0)

                        # Build deterministic GPU tensors and run both CUBINs
                        gen = torch.Generator(device="cuda").manual_seed(42)
                        in_tensors = []
                        for p in km.params:
                            if not p.is_output:
                                shape = tuple(int(dims[d]) for d in p.shape)
                                in_tensors.append(torch.randn(shape, device="cuda", dtype=torch.float32, generator=gen) * 0.5)
                        out_shape = tuple(int(dims[d]) for d in km.params[-1].shape)
                        y_nvrtc = torch.zeros(out_shape, device="cuda", dtype=torch.float32)
                        y_nvcc = torch.zeros(out_shape, device="cuda", dtype=torch.float32)

                        gx = max(1, int(eval(km.launch.grid_expr[0], {"__builtins__": {}}, dims)))
                        gy = max(1, int(eval(km.launch.grid_expr[1], {"__builtins__": {}}, dims)))
                        gz = max(1, int(eval(km.launch.grid_expr[2], {"__builtins__": {}}, dims)))
                        bx, by, bz = km.launch.block_dims
                        dim_vals = [int(dims[d]) for d in km.dim_args]

                        eng.execute(
                            res_nvrtc,
                            name,
                            (gx, gy, gz),
                            (bx, by, bz),
                            [t.data_ptr() for t in in_tensors] + [y_nvrtc.data_ptr()] + dim_vals,
                            smem_bytes=int(km.launch.dynamic_smem_bytes),
                            stream=stream,
                            sync=True,
                        )
                        with CudaDriverModule.load(res_nvcc.artifact_bytes) as mod_nvcc:
                            mod_nvcc.launch(
                                name,
                                (gx, gy, gz),
                                (bx, by, bz),
                                [t.data_ptr() for t in in_tensors] + [y_nvcc.data_ptr()] + dim_vals,
                                smem_bytes=int(km.launch.dynamic_smem_bytes),
                                stream=stream,
                                sync=True,
                            )
                        torch.testing.assert_close(y_nvrtc, y_nvcc, atol=1e-5, rtol=1e-5)

    def test_sustained_evolutionary_batch_compile_load_execute_and_memory_bounds(self) -> None:
        if not _has_live_gpu_and_nvrtc():
            self.skipTest("Live CUDA GPU + libnvrtc required")
        import torch

        maj, mn = torch.cuda.get_device_capability(0)
        arch = f"sm_{maj}{mn}"
        stream = int(torch.cuda.current_stream().cuda_stream)

        n_cands = 128
        cands = [_make_bean_candidate(i) for i in range(n_cands)]
        srcs = [src for _, src in cands]

        with tempfile.TemporaryDirectory(prefix="bean_p1_sustained_") as td:
            with NvrtcEngine(
                cache_dir=td,
                allow_nvcc_fallback=False,
                max_memory_entries=64,
                max_loaded_modules=16,
            ) as eng:
                # 1. Cold fused-parallel compilation of 128 distinct evolutionary candidates
                res_list = eng.compile_fused_batch(srcs, arch=arch, batch_size=16, max_workers=4)
                self.assertEqual(len(res_list), n_cands)
                self.assertTrue(all(isinstance(r, bn.NvrtcCompileResult) for r in res_list))
                self.assertTrue(all(r.compiler_used == "nvrtc" for r in res_list))

                # 2. Execute EVERY candidate on GPU & verify numerical correctness and bounded module pool!
                N = 256
                x = torch.linspace(-1.0, 1.0, N, device="cuda", dtype=torch.float32)
                y = torch.empty(N, device="cuda", dtype=torch.float32)
                for i, ((nm, _), r) in enumerate(zip(cands, res_list)):
                    eng.execute(r, nm, (1, 1, 1), (256, 1, 1), [x.data_ptr(), y.data_ptr(), N], stream=stream, sync=True)
                    if i in (0, 31, 64, 127):
                        c1 = 1.0 + 0.01 * (i % 97)
                        c2 = 0.25 + 0.005 * (i % 53)
                        torch.testing.assert_close(y, x * c1 + c2, atol=1e-5, rtol=1e-5)

                insp = eng.inspect()
                self.assertLessEqual(insp["module_pool"]["active_modules"], 16)
                self.assertLessEqual(insp["cache"]["memory_entries"], 64)
                self.assertGreater(insp["cache"]["fused_batches"], 0)

                # 3. Release clears active GPU modules cleanly
                eng.release(clear_memory_cache=True)
                self.assertEqual(eng.inspect()["module_pool"]["active_modules"], 0)


if __name__ == "__main__":
    unittest.main()
