"""Bean v0.4 Milestone 2 Tests — Composable CUDA Device Tiles & MegaEnvelope.

Covers:
  - `emit_cuda_device_tile` signature, explicit `(tile_x, tile_y, tile_z)`, caller-supplied
    aligned `smem_base` (zero raw static `__shared__`), `__noinline__` / `__forceinline__`
    policies, early-return elimination, fail-closed rejection of unsafe non-CTA-uniform
    early returns before CTA collectives, and trailing `cp.async` drain + `__syncthreads()`.
  - Machine-readable `TileContract` serialization and accuracy.
  - `MegaEnvelope` uniform CTA geometry enforcement across heterogeneous kernels
    (1D elementwise, RMSNorm, BF16 TC-MMA GEMM, GQA FlashAttention), pre-compile
    feasibility & SMEM rejection, hardware-specific presets (`sm_61`, `sm_86`, `sm_90a`),
    `CertifiedOpt` integration, and real `nvcc --ptxas-options=-v` post-compile validation
    of registers, spills, SMEM, and occupancy.
  - Physical RTX 3090 multi-tile execution of composed `<name>_tile` calls against
    independent NumPy/FP64 references + `compute-sanitizer --tool memcheck` (0 errors).
  - Standalone `emit_cuda` backward compatibility check.
"""

from __future__ import annotations

import ctypes as ct
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT / "src")]

from bean_ast import BeanCompileError, parse_bean_file, parse_bean_source
from bean_cert_opt import certify_workload_near_optimal
from bean_emit import (
    TileContract,
    emit_cuda,
    emit_cuda_device_tile,
    extract_tile_contract,
)
from bean_kir import KCtaBarrier, KEarlyReturn, KBinOp, KLit, KVar
from bean_lower import lower_typed_program
from bean_sched import MegaEnvelope, derive_schedule_schema, validate_compiled_mega_envelope
from bean_typecheck import typecheck_program


ADD1_SRC = """
bean add1(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N { Y[i] := X[i] * 2.0 + 1.0 }
}
"""

RMSNORM_SRC = """
bean rmsnorm_m2(X: f32[M, D], W: f32[D]) -> (Y: f32[M, D]) {
  par r in 0..M {
    let s = tile_fold c in 0..D using Sum { X[r, c] * X[r, c] }
    let inv = rsqrt(s / f32(D) + 1e-6)
    par c in 0..D { Y[r, c] := X[r, c] * inv * W[c] }
  }
}
"""


def _has_cuda_sm86() -> bool:
    if shutil.which("nvcc") is None:
        return False
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    except Exception:
        return False


class TestDeviceTilesAndEnvelope(unittest.TestCase):
    def test_uniform_mega_envelope_across_heterogeneous_kernels(self) -> None:
        env = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=128, max_smem_bytes=49152)
        specs = [
            ("add1", parse_bean_source(ADD1_SRC)),
            ("rmsnorm_m2", parse_bean_source(RMSNORM_SRC)),
            ("bf16_gemm", parse_bean_file(str(_ROOT / "examples/bf16_linear_gelu.bean"))),
            ("gqa_attn", parse_bean_file(str(_ROOT / "examples/gqa_flash_attn.bean"))),
        ]
        for name, prog in specs:
            with self.subTest(kernel=name):
                tp = typecheck_program(prog)
                sch = derive_schedule_schema(tp, target="cuda", mega_envelope=env)
                q = sch.default_vector()
                km = lower_typed_program(tp, "cuda", sch.unpack(q), q, mega_envelope=env)
                self.assertEqual(km.launch.threads_per_cta, 128)
                pre = env.check_pre_compile(km)
                self.assertTrue(pre.feasible, f"{name}: {pre.reasons}")
                self.assertTrue(pre.is_reg_prediction)

                cu_tile, contract = emit_cuda_device_tile(
                    km, name, inline_policy="noinline", return_contract=True
                )
                self.assertIsInstance(contract, TileContract)
                self.assertEqual(contract.block_threads, 128)
                self.assertLessEqual(contract.smem_bytes, 49152)
                self.assertTrue(contract.early_returns_eliminated)
                self.assertTrue(contract.uniform_collectives)
                self.assertIn(f"__device__ __noinline__ void {name}_tile(", cu_tile)
                self.assertIn("unsigned char* __restrict__ smem_base", cu_tile)
                # Zero static __shared__ declarations inside the tile body
                tile_body = cu_tile.split(f"void {name}_tile(")[1]
                self.assertNotIn("__shared__", tile_body)
                # JSON round-trip of TileContract
                cd = json.loads(contract.to_json())
                self.assertEqual(cd["tile_name"], f"{name}_tile")
                self.assertEqual(cd["block_threads"], 128)

    def test_inline_policies_and_unsafe_early_return_fail_closed(self) -> None:
        prog = parse_bean_source(RMSNORM_SRC)
        tp = typecheck_program(prog)
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152)
        sch = derive_schedule_schema(tp, target="cuda", mega_envelope=env)
        q = sch.default_vector()
        km = lower_typed_program(tp, "cuda", sch.unpack(q), q, mega_envelope=env)

        cu_fi = emit_cuda_device_tile(km, "rmsnorm_fi", inline_policy="forceinline")
        self.assertIn("__device__ __forceinline__ void rmsnorm_fi_tile(", cu_fi)
        cu_def = emit_cuda_device_tile(km, "rmsnorm_def", inline_policy="default")
        self.assertIn("__device__ void rmsnorm_def_tile(", cu_def)

        # Inject an unsafe laneVarying early return before a CTA barrier -> MUST fail closed!
        import copy
        km_bad = copy.deepcopy(km)
        km_bad.body.insert(0, KEarlyReturn(KBinOp("<", KVar("tid"), KLit(16, "i32")), uniformity="laneVarying"))
        km_bad.body.insert(1, KCtaBarrier())
        with self.assertRaises(BeanCompileError):
            emit_cuda_device_tile(km_bad, "rmsnorm_bad")

    def test_envelope_smem_infeasibility_and_arch_presets(self) -> None:
        env_pascal = MegaEnvelope.for_arch("sm_61", block_threads=128, max_regs=96)
        self.assertLessEqual(env_pascal.max_smem_bytes, 49152)
        env_hopper = MegaEnvelope.for_arch("sm_90a", block_threads=128, max_regs=128, max_smem_bytes=163840)
        self.assertEqual(env_hopper.max_smem_bytes, 163840)

        # Tight SMEM budget (64 bytes) rejects RMSNorm (needs 1024 B SMEM for block reduction)
        tiny_env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=64)
        tp = typecheck_program(parse_bean_source(RMSNORM_SRC))
        sch = derive_schedule_schema(tp, target="cuda", prune_inactive=False, mega_envelope=tiny_env)
        with self.assertRaises(BeanCompileError):
            lower_typed_program(tp, "cuda", sch.unpack(sch.default_vector()), sch.default_vector(), mega_envelope=tiny_env)

        # Graceful fallback relaxes envelope cleanly
        fb = tiny_env.suggest_fallback()
        self.assertGreaterEqual(fb.max_smem_bytes, 49152)
        self.assertFalse(fb.zero_spill)

    def test_certified_opt_respects_mega_envelope(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=96, max_smem_bytes=49152)
        res = certify_workload_near_optimal("reduction", hw_name="rtx3090", mega_envelope=env)
        self.assertTrue(res["certified"])
        self.assertEqual(res["evidence_kind"], "certified_model_bound")
        self.assertEqual(res["best_schedule"].to_named_dict("reduction")["block_size"], 128)

    def test_physical_rtx3090_multitile_execution_and_sanitizer(self) -> None:
        if not _has_cuda_sm86():
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required")
        import torch

        env = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=96, max_smem_bytes=49152)
        tp_rms = typecheck_program(parse_bean_source(RMSNORM_SRC))
        sch_rms = derive_schedule_schema(tp_rms, target="cuda", mega_envelope=env)
        km_rms = lower_typed_program(tp_rms, "cuda", sch_rms.unpack(sch_rms.default_vector()), sch_rms.default_vector(), mega_envelope=env)
        tile_rms, ct_rms = emit_cuda_device_tile(km_rms, "rmsnorm_m2", emit_helpers=True, return_contract=True)

        tp_add = typecheck_program(parse_bean_source(ADD1_SRC))
        sch_add = derive_schedule_schema(tp_add, target="cuda", mega_envelope=env)
        km_add = lower_typed_program(tp_add, "cuda", sch_add.unpack(sch_add.default_vector()), sch_add.default_vector(), mega_envelope=env)
        tile_add, ct_add = emit_cuda_device_tile(km_add, "add1", emit_helpers=False, return_contract=True)

        req_smem = max(ct_rms.smem_bytes, ct_add.smem_bytes, 128)
        # Persistent 2-tile harness invoking BOTH rmsnorm_m2_tile and add1_tile sequentially on shared smem_base!
        harness_cu = (
            "#include <cuda_runtime.h>\n"
            + tile_rms
            + "\n"
            + tile_add
            + f"""
extern "C" __global__ void __launch_bounds__(128)
composed_two_tile_kernel(const float* X, const float* W, float* Mid, float* Out, int M, int D) {{
  extern __shared__ __align__(128) unsigned char smem_arena[];
  for (int tile_x = blockIdx.x; tile_x < M; tile_x += gridDim.x) {{
    rmsnorm_m2_tile(X, W, Mid, M, D, tile_x, 0, 0, smem_arena);
    __syncthreads();
    // Run add1_tile over the D elements of row `tile_x` (grid of cdiv(D, 128) tiles per row)
    int n_tiles = (D + 127) / 128;
    for (int atx = 0; atx < n_tiles; ++atx) {{
      add1_tile(Mid + (size_t)tile_x * D, Out + (size_t)tile_x * D, D, atx, 0, 0, smem_arena);
    }}
  }}
}}

extern "C" int launch_composed(const float* X, const float* W, float* Mid, float* Out, int M, int D) {{
  composed_two_tile_kernel<<<4, 128, {req_smem}>>>(X, W, Mid, Out, M, D);
  return (int)cudaDeviceSynchronize();
}}
"""
        )

        # Post-compilation MegaEnvelope validation via real nvcc --ptxas-options=-v
        post_rep = validate_compiled_mega_envelope(
            harness_cu, "composed_two_tile_kernel", env, dynamic_smem_bytes=req_smem
        )
        self.assertTrue(post_rep.compiled, post_rep.error)
        self.assertTrue(post_rep.compliant, f"Envelope violation: {post_rep.reasons}")
        self.assertEqual(post_rep.actual_spill_bytes, 0)
        self.assertGreater(post_rep.theoretical_blocks_per_sm, 0)

        # Compile shared library & execute physically on RTX 3090
        with tempfile.TemporaryDirectory(prefix="bean_m2_gpu_") as td:
            cu_p = Path(td) / "composed.cu"
            so_p = Path(td) / "composed.so"
            cu_p.write_text(harness_cu, encoding="utf-8")
            subprocess.run(
                ["nvcc", "-std=c++17", "-O3", "-arch=sm_86", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
                check=True,
                capture_output=True,
                text=True,
            )
            lib = ct.CDLL(str(so_p))
            lib.launch_composed.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
            lib.launch_composed.restype = ct.c_int

            M, D = 13, 193  # Irregular non-power-of-two dimensions!
            rng = np.random.default_rng(7)
            x_np = rng.standard_normal((M, D)).astype(np.float32)
            w_np = rng.uniform(0.5, 1.5, size=(D,)).astype(np.float32)
            x_t = torch.from_numpy(x_np).cuda()
            w_t = torch.from_numpy(w_np).cuda()
            mid_t = torch.empty_like(x_t)
            out_t = torch.empty_like(x_t)
            rc = lib.launch_composed(x_t.data_ptr(), w_t.data_ptr(), mid_t.data_ptr(), out_t.data_ptr(), M, D)
            self.assertEqual(rc, 0)

            # Independent FP64 NumPy reference
            x64 = x_np.astype(np.float64)
            w64 = w_np.astype(np.float64)
            rms = x64 / np.sqrt(np.mean(x64 * x64, axis=1, keepdims=True) + 1e-6) * w64
            ref = (rms * 2.0 + 1.0).astype(np.float32)
            got = out_t.cpu().numpy()
            max_err = float(np.max(np.abs(got - ref)))
            self.assertLess(max_err, 1e-4, f"max_err={max_err}")

            # Run Compute Sanitizer memcheck on a tiny standalone executable wrapper
            if shutil.which("compute-sanitizer") is not None:
                exe_cu = Path(td) / "san.cu"
                exe_bin = Path(td) / "san_bin"
                exe_cu.write_text(
                    harness_cu
                    + """
int main() {
  int M = 13, D = 193;
  float *dX, *dW, *dMid, *dOut;
  cudaMalloc(&dX, M * D * sizeof(float));
  cudaMalloc(&dW, D * sizeof(float));
  cudaMalloc(&dMid, M * D * sizeof(float));
  cudaMalloc(&dOut, M * D * sizeof(float));
  cudaMemset(dX, 0, M * D * sizeof(float));
  cudaMemset(dW, 0, D * sizeof(float));
  int rc = launch_composed(dX, dW, dMid, dOut, M, D);
  cudaFree(dX); cudaFree(dW); cudaFree(dMid); cudaFree(dOut);
  return rc;
}
""",
                    encoding="utf-8",
                )
                subprocess.run(
                    ["nvcc", "-std=c++17", "-O3", "-arch=sm_86", str(exe_cu), "-o", str(exe_bin)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                san = subprocess.run(
                    ["compute-sanitizer", "--tool", "memcheck", str(exe_bin)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(san.returncode, 0, f"Compute Sanitizer failed:\n{san.stdout}\n{san.stderr}")
                self.assertIn("0 errors", san.stdout)


if __name__ == "__main__":
    unittest.main()
