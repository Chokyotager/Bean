"""Bean v0.5.0 Phase C Verification Suite:
  - P3-10: Hybrid `MegaExternNode` & Unified-Arena CUDA-Graph Subgraph Interleave
  - P3-11: In-Process `ctypes` NVRTC JIT (`bean_nvrtc.py`), `bean_autotune.py`,
           and Zero-Python-Overhead C++17 `TORCH_LIBRARY` + Pure C ABI Bundle Exporter
"""

from __future__ import annotations

import ctypes as ct
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import parse_bean_source
from bean_autotune import autotune_schedule_fast
from bean_bundle import (
    ParetoArchive,
    WorkloadRule,
    build_pareto_variant,
    export_cpp_torch_extension,
)
from bean_emit import emit_cuda
from bean_lower import lower_typed_program
from bean_mega_emit import emit_mega_hybrid_cuda, execute_mega_hybrid_reference_cpu
from bean_mega_ir import BufferBinding, MegaBuffer, MegaExternNode, MegaGraph, MegaNode
from bean_mega_plan import plan_mega_hybrid_graph
from bean_mega_verify import verify_mega_hybrid_strict
from bean_nvrtc import CudaDriverModule, NvrtcCompiler, probe_nvrtc_environment
from bean_sched import MegaEnvelope, derive_schedule_schema
from bean_typecheck import typecheck_program

try:
    import torch
except Exception:
    torch = None  # type: ignore[assignment]


def _has_gpp() -> bool:
    return shutil.which("g++") is not None


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


def _has_live_cuda_gpu() -> bool:
    if torch is None or not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.get_device_capability(0) >= (7, 0)
    except Exception:
        return False


class TestV05PhaseCP310HybridMegaGraph(unittest.TestCase):
    """P3-10: Hybrid MegaExternNode partitioning, hoisting, 256B unified arena, CUDA Graph & verification."""

    SPEC_SCALE = """
bean scale_add(X: f32[M, K]) -> (Y: f32[M, K]) {
  par m in 0..M {
    par k in 0..K {
      Y[m, k] := X[m, k] * 2.0 + 0.5
    }
  }
}
"""

    SPEC_MATMUL_FB = """
bean matmul_fb(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[m, :], B[n, :])
    }
  }
}
"""

    SPEC_POST_RESIDUAL = """
bean post_residual(C: f32[M, N], Skip: f32[M, N]) -> (Out: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      Out[m, n] := C[m, n] + Skip[m, n]
    }
  }
}
"""

    SPEC_INDEP_BIAS = """
bean indep_bias(Z: f32[M, N]) -> (Skip: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      Skip[m, n] := Z[m, n] * 0.25
    }
  }
}
"""

    def _build_hybrid_graph(self) -> MegaGraph:
        # DAG:
        #   n_pre:   X -> T_pre (dead after ext_gemm)
        #   n_indep: Z -> T_skip (independent of ext_gemm, live across ext_gemm, consumed by n_post!)
        #   ext_gemm (cublaslt_gemm, workspace=4096 B): (T_pre, W) -> T_gemm
        #   n_post:  (T_gemm, T_skip) -> Out
        return MegaGraph(
            name="hybrid_mlp_block",
            buffers=[
                MegaBuffer("X", "f32", ("M", "K"), "input"),
                MegaBuffer("W", "f32", ("N", "K"), "input"),
                MegaBuffer("Z", "f32", ("M", "N"), "input"),
                MegaBuffer("T_pre", "f32", ("M", "K"), "activation"),
                MegaBuffer("T_skip", "f32", ("M", "N"), "activation"),
                MegaBuffer("T_gemm", "f32", ("M", "N"), "activation"),
                MegaBuffer("Out", "f32", ("M", "N"), "output"),
            ],
            nodes=[
                MegaNode(
                    node_id="n_pre",
                    op_name="scale_add",
                    bean_source=self.SPEC_SCALE,
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={"X": BufferBinding("X")},
                    output_bindings={"Y": BufferBinding("T_pre")},
                    dim_bindings={"M": "M", "K": "K"},
                ),
                MegaNode(
                    node_id="n_indep",
                    op_name="indep_bias",
                    bean_source=self.SPEC_INDEP_BIAS,
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={"Z": BufferBinding("Z")},
                    output_bindings={"Skip": BufferBinding("T_skip")},
                    dim_bindings={"M": "M", "N": "N"},
                ),
                MegaNode(
                    node_id="n_post",
                    op_name="post_residual",
                    bean_source=self.SPEC_POST_RESIDUAL,
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={"C": BufferBinding("T_gemm"), "Skip": BufferBinding("T_skip")},
                    output_bindings={"Out": BufferBinding("Out")},
                    dim_bindings={"M": "M", "N": "N"},
                ),
            ],
            extern_nodes=[
                MegaExternNode(
                    name="ext_gemm",
                    extern_kind="cublaslt_gemm",
                    inputs=("T_pre", "W"),
                    outputs=("T_gemm",),
                    c_symbol_or_desc={
                        "transA": "N",
                        "transB": "T",
                        "M": "M",
                        "N": "N",
                        "K": "K",
                        "dtype": "f32",
                        "alpha": 1.0,
                        "beta": 0.0,
                    },
                    workspace_bytes=4096,
                    fallback_bean_spec=self.SPEC_MATMUL_FB,
                    dim_bindings={"M": "M", "N": "N", "K": "K"},
                )
            ],
            dim_args=("M", "N", "K"),
        )

    def test_hybrid_partitioning_hoisting_256b_arena_and_strict_verify(self):
        g = self._build_hybrid_graph()
        dims = {"M": 16, "N": 16, "K": 16}
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=32768)

        plan = plan_mega_hybrid_graph(g, dims, envelope=env)
        # Exactly 3 segments: Bean Seg_0 -> Extern(ext_gemm) -> Bean Seg_1
        kinds = [s.kind for s in plan.segments]
        self.assertEqual(kinds, ["bean_segment", "extern", "bean_segment"])
        self.assertEqual(plan.extern_node_names, ("ext_gemm",))
        self.assertEqual(plan.alignment_bytes, 256)

        # Every arena offset & extern workspace offset must be 256-byte aligned!
        for bname, off in plan.buffer_offsets.items():
            self.assertEqual(off % 256, 0, f"Buffer {bname} offset {off} not 256B aligned")
        for ename, woff in plan.workspace_offsets.items():
            self.assertEqual(woff % 256, 0, f"Workspace {ename} offset {woff} not 256B aligned")

        # Verify T_pre (dead after ext_gemm) and T_skip (live across ext_gemm) do NOT overlap
        def _interval(off: int, sz: int):
            return (off, off + sz)

        def _overlaps(a, b) -> bool:
            return not (a[1] <= b[0] or b[1] <= a[0])

        # Live-across-extern T_skip MUST NOT alias T_gemm or ext_gemm workspace!
        if "T_skip" in plan.buffer_offsets and "T_gemm" in plan.buffer_offsets:
            iv_skip = _interval(plan.buffer_offsets["T_skip"], plan.buffer_sizes["T_skip"])
            iv_gemm = _interval(plan.buffer_offsets["T_gemm"], plan.buffer_sizes["T_gemm"])
            self.assertFalse(_overlaps(iv_skip, iv_gemm), "Live buffer T_skip aliased T_gemm across Extern!")
            if "ext_gemm" in plan.workspace_offsets:
                iv_ws = _interval(plan.workspace_offsets["ext_gemm"], 4096)
                self.assertFalse(_overlaps(iv_skip, iv_ws), "Live buffer T_skip aliased extern workspace!")

        # Emit hybrid CUDA + CUDA-Graph capture/replay harness + reference_all_bean
        em = emit_mega_hybrid_cuda(g, dims, envelope=env, plan=plan, reference_all_bean=True)
        self.assertEqual(em.extern_nodes_assumed_abi, ("ext_gemm",))
        self.assertIn("cudaStreamBeginCapture", em.host_harness_cpp)
        self.assertIn("cudaStreamEndCapture", em.host_harness_cpp)
        self.assertIn("cudaGraphInstantiate", em.host_harness_cpp)
        self.assertIn("cudaGraphLaunch", em.host_harness_cpp)
        self.assertIn("cublasLtMatmul", em.host_harness_cpp)
        self.assertIsNotNone(em.reference_all_bean_graph)
        self.assertIsNotNone(em.reference_all_bean_cu)

        # Deterministic CPU reference execution via fallback_bean_spec
        rng = np.random.default_rng(310)
        X = rng.standard_normal((16, 16)).astype(np.float32)
        W = rng.standard_normal((16, 16)).astype(np.float32)
        Z = rng.standard_normal((16, 16)).astype(np.float32)
        sample_in = {"X": X.ravel().tolist(), "W": W.ravel().tolist(), "Z": Z.ravel().tolist()}
        ref_out = execute_mega_hybrid_reference_cpu(g, sample_in, dims)
        expected = ((X * 2.0 + 0.5) @ W.T) + (Z * 0.25)
        np.testing.assert_allclose(np.asarray(ref_out["Out"]).reshape(16, 16), expected, rtol=1e-4, atol=1e-4)

        # Strict hybrid verification: positive + explicit trust boundary `extern_assumed_abi`
        vrep = verify_mega_hybrid_strict(
            g, em, dims, envelope=env,
            verify_tiles_strict_v1=True,
            run_ptxas=False,
            sample_inputs=sample_in,
        )
        self.assertTrue(vrep.passed, f"verify_mega_hybrid_strict failed: {vrep.errors}")
        self.assertEqual(vrep.cert_tier, "extern_assumed_abi")
        self.assertEqual(vrep.extern_nodes_assumed_abi, ("ext_gemm",))
        self.assertTrue(vrep.arena_aliasing_free)
        self.assertTrue(vrep.alignment_256b_ok)
        self.assertTrue(vrep.acyclicity_ok)
        self.assertTrue(vrep.reference_equiv_checked)

        # Negative adversarial mutation: forcing T_skip & T_gemm to the same arena offset MUST be rejected!
        if "T_skip" in plan.buffer_offsets and "T_gemm" in plan.buffer_offsets:
            from dataclasses import replace as _dc_replace
            bad_offs = dict(plan.buffer_offsets)
            bad_offs["T_gemm"] = bad_offs["T_skip"]
            bad_plan = _dc_replace(plan, buffer_offsets=bad_offs)
            bad_em = _dc_replace(em, plan=bad_plan)
            vbad = verify_mega_hybrid_strict(
                g, bad_em, dims, envelope=env, verify_tiles_strict_v1=False, run_ptxas=False
            )
            self.assertFalse(vbad.passed, "Overlapping live cross-segment arena offset MUST fail verification!")
            self.assertFalse(vbad.arena_aliasing_free)


class TestV05PhaseCP311NvrtcAndAutotune(unittest.TestCase):
    """P3-11: Pure-stdlib ctypes NVRTC JIT, disk caching, mocked CPU tests, live GPU launch & autotune."""

    def test_nvrtc_cache_key_determinism_and_mocked_ctypes_marshalling(self):
        # 1. Deterministic cache key
        with tempfile.TemporaryDirectory() as td:
            comp = NvrtcCompiler(cache_dir=td, include_dirs=("/usr/local/cuda/include",), nvrtc_lib=None, allow_nvcc_fallback=False)
            k1 = comp.compute_cache_key("extern \"C\" __global__ void f() {}", "sm_86", ("-O2",), "cubin")
            k2 = comp.compute_cache_key("extern \"C\" __global__ void f() {}", "sm_86", ("-O2",), "cubin")
            k3 = comp.compute_cache_key("extern \"C\" __global__ void f() {}", "sm_89", ("-O2",), "cubin")
            self.assertEqual(k1, k2)
            self.assertNotEqual(k1, k3)

        # 2. Mocked NVRTC library (runs on CPU-only machines!)
        fake_cubin = b"\x7fELF_FAKE_CUBIN_PAYLOAD_1234"
        calls = []

        class _MockNvrtcLib:
            def nvrtcCreateProgram(self, prog_ptr, src, name, num_hdrs, hdrs, inc_names):
                calls.append("create")
                prog_ptr._obj.value = 0x1001
                return 0

            def nvrtcCompileProgram(self, prog, num_opts, opts):
                calls.append("compile")
                return 0

            def nvrtcGetProgramLogSize(self, prog, sz_ptr):
                sz_ptr._obj.value = 1
                return 0

            def nvrtcGetProgramLog(self, prog, buf):
                buf[0] = b"\x00"
                return 0

            def nvrtcGetCUBINSize(self, prog, sz_ptr):
                calls.append("cubin_size")
                sz_ptr._obj.value = len(fake_cubin)
                return 0

            def nvrtcGetCUBIN(self, prog, buf):
                calls.append("cubin_get")
                ct.memmove(buf, fake_cubin, len(fake_cubin))
                return 0

            def nvrtcDestroyProgram(self, prog_ptr):
                calls.append("destroy")
                return 0

        with tempfile.TemporaryDirectory() as td:
            comp = NvrtcCompiler(cache_dir=td, include_dirs=(), nvrtc_lib=_MockNvrtcLib(), allow_nvcc_fallback=False)
            r1 = comp.compile('extern "C" __global__ void k() {}', arch="sm_86", prefer_cubin=True)
            self.assertFalse(r1.from_cache)
            self.assertEqual(r1.compiler_used, "nvrtc")
            self.assertEqual(r1.artifact_kind, "cubin")
            self.assertEqual(r1.artifact_bytes, fake_cubin)
            self.assertTrue(Path(r1.cache_path).is_file())

            # Second compile MUST hit disk cache without calling nvrtcCompileProgram again!
            calls.clear()
            r2 = comp.compile('extern "C" __global__ void k() {}', arch="sm_86", prefer_cubin=True)
            self.assertTrue(r2.from_cache)
            self.assertEqual(calls, [])
            self.assertEqual(r2.artifact_bytes, fake_cubin)

        # 3. Mocked libcuda driver marshalling test (incl. >48 KiB SMEM cuFuncSetAttribute & stream)
        drv_calls = []

        class _MockCudaLib:
            def cuInit(self, flags):
                drv_calls.append(("cuInit", flags))
                return 0

            def cuCtxGetCurrent(self, ctx_ptr):
                ctx_ptr._obj.value = 0x2002
                return 0

            def cuModuleLoadDataEx(self, mod_ptr, data, nopt, opts, vals):
                drv_calls.append(("cuModuleLoadDataEx", bool(getattr(data, "value", data))))
                mod_ptr._obj.value = 0x3003
                return 0

            def cuModuleGetFunction(self, fn_ptr, mod, name):
                nm = name.value if hasattr(name, "value") else name
                drv_calls.append(("cuModuleGetFunction", nm.decode() if isinstance(nm, bytes) else str(nm)))
                fn_ptr._obj.value = 0x4004
                return 0

            def _iv(x):
                return int(x.value) if hasattr(x, "value") else int(x or 0)

            def cuFuncSetAttribute(self, fn, attr, val):
                drv_calls.append(("cuFuncSetAttribute", _MockCudaLib._iv(attr), _MockCudaLib._iv(val)))
                return 0

            def cuLaunchKernel(self, fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
                parr = ct.cast(params, ct.POINTER(ct.c_void_p))
                p0 = ct.cast(parr[0], ct.POINTER(ct.c_void_p)).contents.value
                p1 = ct.cast(parr[1], ct.POINTER(ct.c_int)).contents.value
                _iv = _MockCudaLib._iv
                drv_calls.append(("cuLaunchKernel", (_iv(gx), _iv(gy), _iv(gz)), (_iv(bx), _iv(by), _iv(bz)), _iv(smem), _iv(stream), p0, p1))
                return 0

            def cuStreamSynchronize(self, stream):
                drv_calls.append(("cuStreamSynchronize", _MockCudaLib._iv(stream)))
                return 0

            def cuModuleUnload(self, mod):
                drv_calls.append(("cuModuleUnload",))
                return 0

        mod = CudaDriverModule(cuda_lib=_MockCudaLib())
        mod.load(fake_cubin)
        mod.launch("my_kernel", (4, 1, 1), (128, 1, 1), [ct.c_void_p(0xDEAD), 1024], smem_bytes=65536, stream=0xCAFE, sync=True)
        mod.unload()
        self.assertIn(("cuFuncSetAttribute", 8, 65536), drv_calls)
        self.assertIn(("cuLaunchKernel", (4, 1, 1), (128, 1, 1), 65536, 0xCAFE, 0xDEAD, 1024), drv_calls)
        self.assertIn(("cuStreamSynchronize", 0xCAFE), drv_calls)
        self.assertIn(("cuModuleUnload",), drv_calls)

    def test_nvrtc_live_gpu_execution_and_autotune(self):
        spec = """
bean nvrtc_vec_scale(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := X[i] * 3.0 + 1.0
  }
}
"""
        tp = typecheck_program(parse_bean_source(spec))
        # Offline analytical autotune always works (even on CPU-only CI!)
        res_off = autotune_schedule_fast(tp, target="cpu", dims=None, max_candidates=4)
        self.assertFalse(res_off.measured_on_gpu)
        self.assertIsNone(res_off.best_measured_ms)

        avail = probe_nvrtc_environment()
        if not (_has_live_cuda_gpu() and (avail.nvrtc_available or avail.nvcc_fallback_available) and avail.cuda_driver_available):
            return

        # Live RTX 3090 in-process NVRTC compile + CudaDriverModule launch on PyTorch CUDA stream!
        sch = derive_schedule_schema(tp, target="cuda")
        km = lower_typed_program(tp, "cuda", sch.unpack(sch.default_vector()), sch.default_vector())
        cu_src = emit_cuda(km, "nvrtc_vec_scale")
        maj, min_ = torch.cuda.get_device_capability(0)
        arch = f"sm_{maj}{min_}"
        with tempfile.TemporaryDirectory() as td:
            comp = NvrtcCompiler(cache_dir=td)
            cres = comp.compile(cu_src, arch=arch)
            self.assertIn(cres.compiler_used, ("nvrtc", "nvcc_fallback"))
            cres2 = comp.compile(cu_src, arch=arch)
            self.assertTrue(cres2.from_cache)

            N = 4096
            X = torch.randn(N, device="cuda", dtype=torch.float32)
            Y = torch.zeros(N, device="cuda", dtype=torch.float32)
            stream_ptr = int(torch.cuda.current_stream().cuda_stream)
            with CudaDriverModule() as drv:
                drv.load(cres.artifact_bytes)
                bx, by, bz = km.launch.block_dims
                gx = (N + bx - 1) // bx
                drv.launch(
                    "nvrtc_vec_scale",
                    (gx, 1, 1),
                    (bx, by, bz),
                    [X.data_ptr(), Y.data_ptr(), N],
                    smem_bytes=int(km.launch.dynamic_smem_bytes),
                    stream=stream_ptr,
                    sync=True,
                )
            ref = X * 3.0 + 1.0
            self.assertLess((Y - ref).abs().max().item(), 1e-5)

            # Live GPU autotune sweep with prefer_nvrtc=True
            res_live = autotune_schedule_fast(tp, target="cuda", dims={"N": 4096}, prefer_nvrtc=True, max_candidates=3, cache_dir=td)
            self.assertTrue(res_live.measured_on_gpu)
            self.assertIsNotNone(res_live.best_measured_ms)
            self.assertGreater(res_live.best_measured_ms, 0.0)


class TestV05PhaseCP311CppTorchLibraryExport(unittest.TestCase):
    """P3-11: C++17 TORCH_LIBRARY (CUDA + Meta) + pure C ABI + WorkloadRule bucket dispatch exporter."""

    def test_export_cpp_torch_extension_with_rules_hybrid_and_gpp_syntax(self):
        prog = parse_bean_source("""
bean linear_bucket_ext(A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N])
  assume K % 8 == 0
{
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[m, :], B[n, :])
    }
  }
}
""")
        v_sm = build_pareto_variant(
            prog, variant_id="bf16_m_le_128", target="cuda", dtype="bf16",
            rule=WorkloadRule(dtype="bf16", dim_bounds={"M": (1, 128)}, is_default=False),
        )
        v_def = build_pareto_variant(
            prog, variant_id="bf16_default", target="cuda", dtype="bf16",
            rule=WorkloadRule(dtype="bf16", is_default=True),
        )
        archive = ParetoArchive(base_program=prog, target="cuda", variants=[v_sm, v_def])

        # Also attach a P3-10 MegaHybridExecutionPlan + emit to confirm bundled hybrid export!
        hg = TestV05PhaseCP310HybridMegaGraph()._build_hybrid_graph()
        hplan = plan_mega_hybrid_graph(hg, {"M": 16, "N": 16, "K": 16})
        hemit = emit_mega_hybrid_cuda(hg, {"M": 16, "N": 16, "K": 16}, plan=hplan)

        # Fail-closed: passing hybrid_plan without hybrid_emit MUST raise BeanCompileError (no no-op stub!)
        with tempfile.TemporaryDirectory() as td_err:
            with self.assertRaises(Exception) as ctx:
                export_cpp_torch_extension(archive, td_err, hybrid_plan=hplan)
            self.assertIn("hybrid_emit", str(ctx.exception))

        with tempfile.TemporaryDirectory() as td:
            art = export_cpp_torch_extension(archive, td, hybrid_plan=hplan, hybrid_emit=hemit)
            self.assertTrue(art.header_path.is_file())
            self.assertTrue(art.cuda_source_path.is_file())
            self.assertTrue(art.setup_py_path.is_file())
            self.assertTrue(art.cmake_path.is_file())
            self.assertTrue(art.manifest_path.is_file())
            self.assertTrue(art.has_hybrid_plan)

            hdr = art.header_path.read_text(encoding="utf-8")
            cu = art.cuda_source_path.read_text(encoding="utf-8")
            self.assertIn('extern "C"', hdr)
            self.assertIn("bean_linear_bucket_ext_dispatch", hdr)
            self.assertIn("const int* dims,", hdr)
            self.assertIn("bean_linear_bucket_ext_hybrid_capture_and_launch", hdr)
            self.assertIn("return bean_dispatch_abi_linear_bucket_ext(", cu)
            self.assertIn(f"return {hg.name}_capture_and_launch(", cu)
            self.assertIn("cublasLtMatmulPreferenceCreate", (Path(td) / "linear_bucket_ext_hybrid.cuh").read_text(encoding="utf-8"))
            self.assertIn("cublasLtMatmulAlgoGetHeuristic", (Path(td) / "linear_bucket_ext_hybrid.cuh").read_text(encoding="utf-8"))
            self.assertIn("&__heur.algo", (Path(td) / "linear_bucket_ext_hybrid.cuh").read_text(encoding="utf-8"))
            self.assertIn("TORCH_LIBRARY(bean_linear_bucket_ext, m)", cu)
            self.assertIn("TORCH_LIBRARY_IMPL(bean_linear_bucket_ext, CUDA, m)", cu)
            self.assertIn("TORCH_LIBRARY_IMPL(bean_linear_bucket_ext, Meta, m)", cu)
            self.assertIn("at::empty_symint", cu)
            self.assertIn("bean_linear_bucket_ext_out_scalar_type(", cu)

            # Verify g++ -std=c++17 -fsyntax-only AND compiled bucket selector binary on CPU!
            if _has_gpp():
                chk = Path(td) / "test_abi_dispatch.cpp"
                chk.write_text(
                    '#include "bean_abi.h"\n'
                    "int main() {\n"
                    "  int b0 = bean_linear_bucket_ext_select_variant(2, 64, 32, 128);\n"
                    "  int b1 = bean_linear_bucket_ext_select_variant(2, 512, 32, 128);\n"
                    "  int bad = bean_linear_bucket_ext_select_variant(99, 64, 32, 128);\n"
                    "  return (b0 == 0 && b1 == 1 && bad == -1 && BEAN_LINEAR_BUCKET_EXT_HAS_HYBRID_PLAN == 1) ? 0 : 1;\n"
                    "}\n",
                    encoding="utf-8",
                )
                r_syn = subprocess.run(["g++", "-std=c++17", "-fsyntax-only", f"-I{td}", str(chk)], capture_output=True, text=True)
                self.assertEqual(r_syn.returncode, 0, r_syn.stderr)
                exe = Path(td) / "test_abi_dispatch"
                r_bld = subprocess.run(["g++", "-std=c++17", f"-I{td}", str(chk), "-o", str(exe)], capture_output=True, text=True)
                self.assertEqual(r_bld.returncode, 0, r_bld.stderr)
                r_run = subprocess.run([str(exe)], capture_output=True, text=True)
                self.assertEqual(r_run.returncode, 0, "C++ WorkloadRule bucket selector returned wrong index!")

            if _has_nvcc():
                r_nv = subprocess.run(
                    ["nvcc", "-O2", "-std=c++17", "-arch=sm_86", f"-I{td}", "-c", str(art.cuda_source_path), "-o", f"{td}/ext.o"],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r_nv.returncode, 0, f"nvcc compile of bean_ext.cu failed:\n{r_nv.stderr[:1000]}")

        # CLI `beanc bundle --export-cpp-torch-ext` check
        with tempfile.TemporaryDirectory() as td:
            out_b = Path(td) / "bundle"
            out_ext = Path(td) / "cpp_ext"
            r_cli = subprocess.run(
                [
                    sys.executable, str(ROOT / "src" / "beanc.py"), "bundle",
                    str(ROOT / "examples" / "bf16_linear_gelu.bean"),
                    "--target", "cuda", "--dtypes", "bf16",
                    "--out-dir", str(out_b),
                    "--export-cpp-torch-ext", str(out_ext),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_cli.returncode, 0, f"beanc bundle --export-cpp-torch-ext failed:\n{r_cli.stdout}\n{r_cli.stderr}")
            self.assertTrue((out_ext / "bean_abi.h").is_file())
            self.assertTrue((out_ext / "bean_ext.cu").is_file())
            self.assertTrue((out_ext / "setup.py").is_file())
            self.assertTrue((out_ext / "CMakeLists.txt").is_file())

    def test_mixed_dtype_pattern2b_output_allocs_and_fp8_cublaslt_heuristic(self):
        # 1. Mixed-dtype Pattern-2B (bf16 input -> f8e4m3 Y_fp8 + f32 scale_out):
        #    emitted TORCH_LIBRARY CUDA & Meta impls MUST allocate Y_fp8 as at::kFloat8_e4m3fn
        #    and scale_out as at::kFloat (never bare X.options()!).
        p2b_prog = parse_bean_source("""
bean p2b_gemm_fp8_ext(X: bf16[M, K], W: bf16[N, K]) -> (Y_fp8: f8e4m3[M, N], scale_out: f32[M]) {
  par m in 0..M {
    let amax = tile_fold n in 0..N using Max {
      abs(contract(X[m, :], W[n, :]))
    }
    let sc = max(amax, 0.000001) / 448.0
    scale_out[m] := sc
    par n in 0..N {
      let v = contract(X[m, :], W[n, :])
      Y_fp8[m, n] := quant_f8e4m3(v, sc)
    }
  }
}
""")
        dmap = {"X": "bf16", "W": "bf16", "Y_fp8": "f8e4m3", "scale_out": "f32"}
        v_p2b = build_pareto_variant(
            p2b_prog,
            variant_id="bf16_to_fp8_f32",
            target="cuda",
            dtype="bf16",
            dtype_map=dmap,
            rule=WorkloadRule(dtype="bf16", is_default=True, param_dtypes=dmap),
        )
        arch_p2b = ParetoArchive(base_program=p2b_prog, target="cuda", variants=[v_p2b])

        with tempfile.TemporaryDirectory() as td:
            art = export_cpp_torch_extension(arch_p2b, td)
            cu = art.cuda_source_path.read_text(encoding="utf-8")
            self.assertIn("bean_p2b_gemm_fp8_ext_out_scalar_type(", cu)
            self.assertIn("case 0: return at::kFloat8_e4m3fn;", cu)
            self.assertIn("case 1: return at::kFloat;", cu)
            # Ensure neither cuda_impl nor meta_impl ever allocates outputs with bare X.options()
            self.assertNotIn("X.options());", cu)
            self.assertNotIn("X_c.options());", cu)
            self.assertIn("X_c.options().dtype(bean_p2b_gemm_fp8_ext_out_scalar_type(__vid, 0, at::kFloat8_e4m3fn))", cu)
            self.assertIn("X_c.options().dtype(bean_p2b_gemm_fp8_ext_out_scalar_type(__vid, 1, at::kFloat))", cu)
            self.assertIn("X.options().dtype(bean_p2b_gemm_fp8_ext_out_scalar_type(__vid, 0, at::kFloat8_e4m3fn))", cu)
            self.assertIn("X.options().dtype(bean_p2b_gemm_fp8_ext_out_scalar_type(__vid, 1, at::kFloat))", cu)
            self.assertIn("return bean_dispatch_abi_p2b_gemm_fp8_ext(", cu)

            if _has_gpp():
                chk = Path(td) / "chk_p2b.cpp"
                chk.write_text('#include "bean_abi.h"\nint main() { return BEAN_P2B_GEMM_FP8_EXT_NUM_VARIANTS == 1 ? 0 : 1; }\n', encoding="utf-8")
                r_syn = subprocess.run(["g++", "-std=c++17", "-fsyntax-only", f"-I{td}", str(chk)], capture_output=True, text=True)
                self.assertEqual(r_syn.returncode, 0, r_syn.stderr)

            if _has_nvcc():
                r_nv = subprocess.run(
                    ["nvcc", "-O2", "-std=c++17", "-arch=sm_86", f"-I{td}", "-c", str(art.cuda_source_path), "-o", f"{td}/p2b_ext.o"],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r_nv.returncode, 0, f"nvcc compile of mixed-dtype Pattern-2B bean_ext.cu failed:\n{r_nv.stderr[:1000]}")

        # 2. Hybrid MegaGraph with FP8 cublaslt_gemm extern node:
        #    must query cublasLtMatmulPreferenceCreate + cublasLtMatmulAlgoGetHeuristic + &__heur.algo + FP8 scale pointers!
        fp8_g = MegaGraph(
            name="hybrid_fp8_cublaslt",
            buffers=[
                MegaBuffer("A_in", "f8e4m3", ("M", "K"), kind="input"),
                MegaBuffer("B_in", "f8e4m3", ("N", "K"), kind="weight"),
                MegaBuffer("H_mid", "f8e4m3", ("M", "N"), kind="activation", owner="megakernel"),
                MegaBuffer("Y_out", "f32", ("M", "N"), kind="output"),
            ],
            nodes=[
                MegaExternNode(
                    name="fp8_lt_gemm",
                    extern_kind="cublaslt_gemm",
                    inputs=("A_in", "B_in"),
                    outputs=("H_mid",),
                    c_symbol_or_desc={"M": "M", "N": "N", "K": "K", "dtype": "f8e4m3"},
                    workspace_bytes=4096,
                ),
                MegaNode(
                    node_id="post_dequant",
                    op_name="post_dequant",
                    bean_source="""
bean post_dequant(X: f8e4m3[M, N]) -> (Y: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      Y[m, n] := X[m, n]
    }
  }
}
""",
                    input_bindings={"X": BufferBinding("H_mid")},
                    output_bindings={"Y": BufferBinding("Y_out")},
                    grid_dims=("auto", "auto", "auto"),
                ),
            ],
            dim_args=("M", "N", "K"),
        )
        fp8_plan = plan_mega_hybrid_graph(fp8_g, {"M": 16, "N": 16, "K": 16})
        fp8_emit = emit_mega_hybrid_cuda(fp8_g, {"M": 16, "N": 16, "K": 16}, plan=fp8_plan)
        h_cu = fp8_emit.combined_cu_source
        self.assertIn("cublasLtMatmulPreferenceCreate", h_cu)
        self.assertIn("CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES", h_cu)
        self.assertIn("cublasLtMatmulAlgoGetHeuristic", h_cu)
        self.assertIn("(__ret_algos > 0 ? &__heur.algo : nullptr)", h_cu)
        self.assertIn("CUBLASLT_MATMUL_DESC_A_SCALE_POINTER", h_cu)
        self.assertIn("CUBLASLT_MATMUL_DESC_B_SCALE_POINTER", h_cu)
        self.assertIn("CUDA_R_8F_E4M3", h_cu)
        self.assertIn("CUBLAS_STATUS_NOT_SUPPORTED", h_cu)
        if _has_nvcc():
            with tempfile.TemporaryDirectory() as td_fp8:
                fp8_cu_path = Path(td_fp8) / "hybrid_fp8.cu"
                fp8_cu_path.write_text(h_cu, encoding="utf-8")
                r_nv_fp8 = subprocess.run(
                    ["nvcc", "-O2", "-std=c++17", "-arch=sm_89", "-c", str(fp8_cu_path), "-o", f"{td_fp8}/hybrid_fp8.o"],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r_nv_fp8.returncode, 0, f"nvcc compile of FP8 cuBLASLt hybrid CU failed:\n{r_nv_fp8.stderr[:1000]}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
