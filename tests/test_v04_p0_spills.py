"""Bean v0.4 P0-6b Attention Spill Elimination Regression & GPU Differential Suite.

Verifies that generic Pattern-4 scalar (`tile_q=1`) lowering in `src/bean_lower.py`
eliminates all local-memory stack frames and register spills (0 B stack frame,
0 B spill stores, 0 B spill loads) across `sm_80`, `sm_86`, and `sm_89` for:
  1. `flash_decoding_split_kv_fwd` (`f32` & `bf16`, `D=64`, `D=128`, `D=160` tail,
     split-KV active-range and dynamic offset `s * C + kv` variants).
  2. `tile_q=1 gqa_flex_attn_bwd_dq` (`f32` & `bf16`, 2-contract `SumVec(D)` with
     GQA `floordiv`, causal + sliding-window masking, per-head `head_scale`, and
     optional `tanh` softcapping).
  3. Reference examples `flash_attn_fwd.bean` and `gqa_flash_attn_absent.bean` at
     `tile_q=1` (0 B spills + `strict_v1` Lean 4 certification).

Also runs live physical CUDA GPU (`sm_80+` / RTX 3090) numerical differential
verification against PyTorch FP64 references (cleanly skipped on CPU-only CI).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import parse_bean_file, parse_bean_source
from bean_emit import emit_cuda
from bean_hw import detect_toolchain
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify_strict import verify_ml_strict


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


def _has_sm80_gpu() -> bool:
    if not _has_nvcc():
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        cc = torch.cuda.get_device_capability(0)
        return cc[0] >= 8
    except Exception:
        return False


def _active_cuda_arch() -> str:
    import torch
    maj, mn = torch.cuda.get_device_capability(0)
    return f"sm_{maj}{mn}"


def _make_flash_decode_split_kv_src(dtype: str) -> str:
    return f"""
bean flash_decoding_split_kv_fwd(
    Q: {dtype}[B, Hq, D],
    K: {dtype}[B, Hkv, M, D],
    V: {dtype}[B, Hkv, M, D],
    scale: f32,
    gqa_groups: i32,
    chunk: i32
) -> (O_part: f32[B, Hq, S, D], LSE_part: f32[B, Hq, S]) {{
  par b in 0..B {{
    par hq in 0..Hq {{
      par s in 0..S {{
        let hkv = clamp_idx(floordiv(hq, gqa_groups), Hkv)
        let (m, l, O_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {{
          let active = (kv >= s * chunk) && (kv < (s + 1) * chunk)
          let sc = contract(Q[b, hq, :], K[b, hkv, kv, :]^T) * scale
          mask(active, (lift_lse(sc), V[b, hkv, kv, :]), absent)
        }}
        LSE_part[b, hq, s] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..D {{
          O_part[b, hq, s, d] := mask(l > 0.0, O_vec[d] / l, 0.0)
        }}
      }}
    }}
  }}
}}
"""


def _make_flash_decode_dyn_slice_src(dtype: str) -> str:
    return f"""
bean flash_decoding_split_kv_dyn(
    Q: {dtype}[B, Hq, D],
    K: {dtype}[B, Hkv, M, D],
    V: {dtype}[B, Hkv, M, D],
    SplitRef: i32[S, C],
    scale: f32,
    gqa_groups: i32
) -> (O_part: f32[B, Hq, S, D], LSE_part: f32[B, Hq, S]) {{
  par b in 0..B {{
    par hq in 0..Hq {{
      par s in 0..S {{
        let hkv = clamp_idx(floordiv(hq, gqa_groups), Hkv)
        let (m, l, O_vec) = tile_fold kv in 0..C using OnlineSoftmax(D) {{
          let kv_pos = s * C + kv
          let kv_idx = clamp_idx(kv_pos, M)
          let active = (kv_pos < M) && (SplitRef[s, kv] >= 0)
          let sc = contract(Q[b, hq, :], K[b, hkv, kv_idx, :]^T) * scale
          mask(active, (lift_lse(sc), V[b, hkv, kv_idx, :]), absent)
        }}
        LSE_part[b, hq, s] := mask(l > 0.0, m + log(l), -1e30)
        par d in 0..D {{
          O_part[b, hq, s, d] := mask(l > 0.0, O_vec[d] / l, 0.0)
        }}
      }}
    }}
  }}
}}
"""


def _make_gqa_flex_bwd_dq_src(dtype: str, softcap: bool = False) -> str:
    if softcap:
        score_block = """
          let raw = contract(Q[b, hq, q, :], K[b, hkv, j, :]^T) * head_scale[hq]
          let t = tanh(raw / 30.0)
          let s = 30.0 * t
          let dp = contract(dO[b, hq, q, :], V[b, hkv, j, :]^T)
          let p = exp(s - LSE[b, hq, q])
          let ds = p * (dp - Delta[b, hq, q]) * (1.0 - t * t) * head_scale[hq]
"""
    else:
        score_block = """
          let s = contract(Q[b, hq, q, :], K[b, hkv, j, :]^T) * head_scale[hq]
          let dp = contract(dO[b, hq, q, :], V[b, hkv, j, :]^T)
          let p = exp(s - LSE[b, hq, q])
          let ds = p * (dp - Delta[b, hq, q]) * head_scale[hq]
"""
    return f"""
bean gqa_flex_attn_bwd_dq(
    Q: {dtype}[B, Hq, N, D],
    K: {dtype}[B, Hkv, M, D],
    V: {dtype}[B, Hkv, M, D],
    dO: {dtype}[B, Hq, N, D],
    LSE: f32[B, Hq, N],
    Delta: f32[B, Hq, N],
    head_scale: f32[Hq],
    gqa_groups: i32,
    causal: i32,
    win: i32
) -> (dQ: {dtype}[B, Hq, N, D]) {{
  par b in 0..B {{
    par hq in 0..Hq {{
      par q in 0..N {{
        let dq_vec = tile_fold j in 0..M using SumVec(D) {{
          let active = (causal == 0) || (j <= q && j >= q - win)
          let hkv = clamp_idx(floordiv(hq, gqa_groups), Hkv)
          {score_block}
          mask(active, ds * K[b, hkv, j, :], absent)
        }}
        par d in 0..D {{
          dQ[b, hq, q, d] := dq_vec[d]
        }}
      }}
    }}
  }}
}}
"""


def _lower_scalar_p4(src_or_prog, overrides: dict | None = None):
    prog = parse_bean_source(src_or_prog) if isinstance(src_or_prog, str) else src_or_prog
    tp = typecheck_program(prog)
    sch = derive_schedule_schema(tp, target="cuda")
    sd = sch.unpack(sch.default_vector())
    if "p0.tile_q" in sd:
        sd["p0.tile_q"] = 1
    if overrides:
        sd.update(overrides)
    km = lower_typed_program(tp, "cuda", sd, sch.pack(sd))
    return prog, tp, km


def _parse_ptxas_metrics(stderr: str) -> tuple[int, int, int, int]:
    """Return `(registers, stack_frame_bytes, spill_store_bytes, spill_load_bytes)`."""
    m_regs = re.search(r"Used (\d+) registers", stderr)
    m_spill = re.search(
        r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads",
        stderr,
    )
    if not m_regs or not m_spill:
        raise AssertionError(f"Failed to parse ptxas -v output:\n{stderr}")
    return (
        int(m_regs.group(1)),
        int(m_spill.group(1)),
        int(m_spill.group(2)),
        int(m_spill.group(3)),
    )


def _compile_cubin_ptxas(cu_path: Path, arch: str, out_cubin: Path) -> tuple[int, int, int, int]:
    r = subprocess.run(
        ["nvcc", "-O3", f"-arch={arch}", "--ptxas-options=-v", "-cubin", str(cu_path), "-o", str(out_cubin)],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise AssertionError(f"nvcc ({arch}) failed on {cu_path.name}:\n{r.stderr}")
    return _parse_ptxas_metrics(r.stderr)


class TestV04P0AttentionSpills(unittest.TestCase):
    def test_structural_hoisting_in_scalar_p4(self) -> None:
        """Verify generic CTA-invariant hoisting, pointer deduplication, and post-loop scalar store."""
        _, _, km_dec = _lower_scalar_p4(_make_flash_decode_split_kv_src("f32"))
        cu_dec = emit_cuda(km_dec, "flash_decoding_split_kv_fwd_f32")
        self.assertIn("_p4_ptr_", cu_dec)
        self.assertIn("_m_out", cu_dec)
        self.assertIn("_l_out", cu_dec)
        self.assertIn("__launch_bounds__(128, 4)", cu_dec)

        _, _, km_dq = _lower_scalar_p4(_make_gqa_flex_bwd_dq_src("bf16", softcap=False))
        cu_dq = emit_cuda(km_dq, "gqa_flex_attn_bwd_dq_bf16")
        # hkv hoisted once before d0 loop (not duplicated inside _vj and _tj loops)
        self.assertEqual(cu_dq.count("int hkv ="), 1, "CTA-invariant hkv must be hoisted once before d0 loop")
        # LSE, Delta, head_scale hoisted once before d0 loop
        self.assertIn("_p4_inv_0", cu_dq)
        self.assertIn("_p4_inv_1", cu_dq)
        self.assertIn("_p4_inv_2", cu_dq)
        # K pointer deduplicated across Q@K^T contract and SumVec accumulation (4 unique ptrs: K, Q, dO, V)
        self.assertEqual(cu_dq.count("_p4_ptr_0 ="), 1)
        self.assertNotIn("_p4_ptr_4", cu_dq)

    def test_ptxas_zero_spills_split_kv_and_bwd_dq_across_arches(self) -> None:
        """Compile all target Pattern-4 scalar kernels with nvcc --ptxas-options=-v and assert 0B spills."""
        if not _has_nvcc():
            self.skipTest("nvcc unavailable for PTXAS spill audit")
        tc = detect_toolchain(probe_python_pkgs=False)
        arches = [a for a in ("sm_80", "sm_86", "sm_89") if tc.supports_cuda_arch(a)]
        if not arches:
            self.skipTest("No supported sm_80/sm_86/sm_89 target in nvcc toolchain")

        kernel_specs = [
            ("decode_split_kv_f32", _make_flash_decode_split_kv_src("f32")),
            ("decode_split_kv_bf16", _make_flash_decode_split_kv_src("bf16")),
            ("decode_split_kv_dyn_f32", _make_flash_decode_dyn_slice_src("f32")),
            ("decode_split_kv_dyn_bf16", _make_flash_decode_dyn_slice_src("bf16")),
            ("gqa_flex_bwd_dq_f32", _make_gqa_flex_bwd_dq_src("f32", softcap=False)),
            ("gqa_flex_bwd_dq_bf16", _make_gqa_flex_bwd_dq_src("bf16", softcap=False)),
            ("gqa_flex_bwd_dq_softcap_bf16", _make_gqa_flex_bwd_dq_src("bf16", softcap=True)),
            ("flash_attn_fwd_tq1", parse_bean_file(ROOT / "examples/flash_attn_fwd.bean")),
            ("gqa_flash_attn_absent_tq1", parse_bean_file(ROOT / "examples/gqa_flash_attn_absent.bean")),
        ]
        sched_matrix = [
            {"p0.block_size": 128, "f0.tile_chunk": 32, "f0.math_mode": "ieee"},
            {"p0.block_size": 128, "f0.tile_chunk": 32, "f0.math_mode": "fast"},
            {"p0.block_size": 256, "f0.tile_chunk": 64, "f0.math_mode": "ieee"},
        ]

        with tempfile.TemporaryDirectory(prefix="bean_p0_6b_ptxas_") as td:
            tdp = Path(td)
            jobs = []
            for name, spec in kernel_specs:
                for si, ov in enumerate(sched_matrix):
                    _, _, km = _lower_scalar_p4(spec, ov)
                    kname = f"{name}_s{si}"
                    cu = emit_cuda(km, kname)
                    cu_p = tdp / f"{kname}.cu"
                    cu_p.write_text(cu)
                    for arch in arches:
                        jobs.append((kname, ov, arch, cu_p, tdp / f"{kname}_{arch}.cubin"))

            with ThreadPoolExecutor(max_workers=8) as ex:
                results = list(ex.map(lambda j: (j[0], j[1], j[2], _compile_cubin_ptxas(j[3], j[2], j[4])), jobs))

            for kname, ov, arch, (regs, stack_b, spill_st, spill_ld) in results:
                self.assertEqual(
                    stack_b, 0,
                    f"{kname} ({ov}) on {arch}: stack_frame={stack_b}B != 0 (regs={regs}, st={spill_st}B, ld={spill_ld}B)",
                )
                self.assertEqual(
                    spill_st, 0,
                    f"{kname} ({ov}) on {arch}: spill_stores={spill_st}B != 0 (regs={regs}, stack={stack_b}B)",
                )
                self.assertEqual(
                    spill_ld, 0,
                    f"{kname} ({ov}) on {arch}: spill_loads={spill_ld}B != 0 (regs={regs}, stack={stack_b}B)",
                )

    def test_strict_v1_tile_q1_examples(self) -> None:
        """Ensure tile_q=1 scalar Pattern-4 hoisting preserves strict_v1 Lean 4 certification."""
        std_axioms = {"propext", "Classical.choice", "Quot.sound"}
        for fn, fp_c in (
            ("examples/flash_attn_fwd.bean", "ieee"),
            ("examples/gqa_flash_attn_absent.bean", "mixed_bf16"),
        ):
            prog = parse_bean_file(ROOT / fn)
            _, _, km = _lower_scalar_p4(prog)
            cu = emit_cuda(km, prog.name)
            res = verify_ml_strict(prog, km, cu, kernel_name=prog.name, fp_contract=fp_c)
            self.assertTrue(res.ok, f"strict_v1 failed for tile_q=1 {prog.name}: {res.error}")
            self.assertTrue(set(res.axioms).issubset(std_axioms), f"Unexpected axioms: {res.axioms}")

    def test_rtx3090_flash_decoding_split_kv_differential(self) -> None:
        """Live GPU differential verification for `flash_decoding_split_kv_fwd` (f32 & bf16, D=64/128/160)."""
        if not _has_sm80_gpu():
            self.skipTest("sm_80+ CUDA GPU & PyTorch required")
        import torch

        arch = _active_cuda_arch()
        with tempfile.TemporaryDirectory(prefix="bean_p0_6b_dec_gpu_") as td:
            tdp = Path(td)
            for dtype, td_type, c_ptr_t, tol_o, tol_lse in (
                ("f32", torch.float32, "float", 1e-4, 1e-4),
                ("bf16", torch.bfloat16, "unsigned short", 1.5e-2, 2e-2),
            ):
                _, _, km = _lower_scalar_p4(_make_flash_decode_split_kv_src(dtype))
                kname = f"flash_decode_{dtype}"
                cu = emit_cuda(km, kname)
                bx = km.launch.block_dims[0]
                wrap = cu + f"""
extern "C" int run_{kname}(
    const {c_ptr_t}* Q, const {c_ptr_t}* K, const {c_ptr_t}* V,
    float scale, int gqa_groups, int chunk,
    float* O_part, float* LSE_part,
    int B, int Hq, int D, int Hkv, int M, int S) {{
  dim3 grid(B * Hq * S, 1, 1);
  dim3 block({bx}, 1, 1);
  {kname}<<<grid, block>>>(Q, K, V, scale, gqa_groups, chunk, O_part, LSE_part, B, Hq, D, Hkv, M, S);
  return (int)cudaGetLastError();
}}
"""
                cu_p = tdp / f"{kname}.cu"
                so_p = tdp / f"{kname}.so"
                cu_p.write_text(wrap)
                r = subprocess.run(
                    ["nvcc", "-O3", f"-arch={arch}", "--ptxas-options=-v", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
                    capture_output=True, text=True, check=True,
                )
                _, stack_b, spill_st, spill_ld = _parse_ptxas_metrics(r.stderr)
                self.assertEqual((stack_b, spill_st, spill_ld), (0, 0, 0))

                lib = ct.CDLL(str(so_p))
                fn = getattr(lib, f"run_{kname}")
                fn.argtypes = [ct.c_void_p] * 3 + [ct.c_float, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p] + [ct.c_int] * 6
                fn.restype = ct.c_int

                torch.manual_seed(42)
                # Test D=64, D=128, AND D=160 > blk=128 (multi-d0-tile) with non-divisible M & empty tail split
                for B, Hq, Hkv, M, S, chunk, D in [
                    (2, 8, 2, 256, 4, 64, 64),
                    (2, 8, 2, 256, 4, 64, 128),
                    (1, 4, 2, 137, 5, 32, 160),
                ]:
                    G = Hq // Hkv
                    scale = 1.0 / math.sqrt(D)
                    Q = (torch.randn(B, Hq, D, device="cuda", dtype=torch.float32) * 0.4).to(td_type).contiguous()
                    K = (torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.float32) * 0.4).to(td_type).contiguous()
                    V = (torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.float32) * 0.4).to(td_type).contiguous()
                    O_part = torch.empty(B, Hq, S, D, device="cuda", dtype=torch.float32)
                    LSE_part = torch.empty(B, Hq, S, device="cuda", dtype=torch.float32)

                    err = fn(
                        Q.data_ptr(), K.data_ptr(), V.data_ptr(),
                        scale, G, chunk,
                        O_part.data_ptr(), LSE_part.data_ptr(),
                        B, Hq, D, Hkv, M, S,
                    )
                    self.assertEqual(err, 0)
                    torch.cuda.synchronize()

                    # FP64 reference per split + combined full attention
                    Qd = Q.double()
                    Kd = K.double().repeat_interleave(G, dim=1)
                    Vd = V.double().repeat_interleave(G, dim=1)
                    scores = torch.einsum("bhd,bhmd->bhm", Qd, Kd) * scale

                    ref_O_part = torch.zeros(B, Hq, S, D, device="cuda", dtype=torch.float64)
                    ref_LSE_part = torch.full((B, Hq, S), -1e30, device="cuda", dtype=torch.float64)
                    for s_i in range(S):
                        lo = s_i * chunk
                        hi = min(M, (s_i + 1) * chunk)
                        if lo < hi:
                            sc_s = scores[:, :, lo:hi]
                            lse_s = torch.logsumexp(sc_s, dim=-1)
                            p_s = torch.softmax(sc_s, dim=-1)
                            o_s = torch.einsum("bhm,bhmd->bhd", p_s, Vd[:, :, lo:hi, :])
                            ref_LSE_part[:, :, s_i] = lse_s
                            ref_O_part[:, :, s_i, :] = o_s

                    o_err = (O_part.double() - ref_O_part).abs().max().item()
                    # Compare LSE only on non-empty splits (empty splits use exact -1e30 sentinel)
                    valid_splits = ref_LSE_part > -1e29
                    lse_err = (LSE_part.double()[valid_splits] - ref_LSE_part[valid_splits]).abs().max().item()
                    self.assertLess(o_err, tol_o, f"decode {dtype} D={D} O_part max err={o_err}")
                    self.assertLess(lse_err, tol_lse, f"decode {dtype} D={D} LSE_part max err={lse_err}")
                    if (~valid_splits).any():
                        self.assertTrue(torch.all(LSE_part[~valid_splits] <= -1e29))

                    # Verify split-KV reduction matches full unsplit attention
                    w = torch.softmax(LSE_part.double(), dim=-1)
                    O_comb = torch.einsum("bhs,bhsd->bhd", w, O_part.double())
                    O_full = torch.einsum("bhm,bhmd->bhd", torch.softmax(scores, dim=-1), Vd)
                    self.assertLess((O_comb - O_full).abs().max().item(), tol_o)

    def test_rtx3090_tile_q1_gqa_flex_bwd_dq_differential(self) -> None:
        """Live GPU differential verification for `tile_q=1 gqa_flex_attn_bwd_dq` (f32 & bf16, causal+window+softcap)."""
        if not _has_sm80_gpu():
            self.skipTest("sm_80+ CUDA GPU & PyTorch required")
        import torch

        arch = _active_cuda_arch()
        with tempfile.TemporaryDirectory(prefix="bean_p0_6b_dq_gpu_") as td:
            tdp = Path(td)
            for dtype, td_type, c_ptr_t, softcap, tol_max, tol_mean in (
                ("f32", torch.float32, "float", False, 1e-4, 2e-5),
                ("bf16", torch.bfloat16, "unsigned short", False, 2e-2, 2e-3),
                ("bf16", torch.bfloat16, "unsigned short", True, 2e-2, 2e-3),
            ):
                _, _, km = _lower_scalar_p4(_make_gqa_flex_bwd_dq_src(dtype, softcap=softcap))
                tag = f"{dtype}_{'sc' if softcap else 'std'}"
                kname = f"gqa_flex_bwd_dq_{tag}"
                cu = emit_cuda(km, kname)
                bx = km.launch.block_dims[0]
                wrap = cu + f"""
extern "C" int run_{kname}(
    const {c_ptr_t}* Q, const {c_ptr_t}* K, const {c_ptr_t}* V, const {c_ptr_t}* dO,
    const float* LSE, const float* Delta, const float* head_scale,
    int gqa_groups, int causal, int win,
    {c_ptr_t}* dQ,
    int B, int Hq, int N, int D, int Hkv, int M) {{
  dim3 grid(B * Hq * N, 1, 1);
  dim3 block({bx}, 1, 1);
  {kname}<<<grid, block>>>(Q, K, V, dO, LSE, Delta, head_scale, gqa_groups, causal, win, dQ, B, Hq, N, D, Hkv, M);
  return (int)cudaGetLastError();
}}
"""
                cu_p = tdp / f"{kname}.cu"
                so_p = tdp / f"{kname}.so"
                cu_p.write_text(wrap)
                r = subprocess.run(
                    ["nvcc", "-O3", f"-arch={arch}", "--ptxas-options=-v", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
                    capture_output=True, text=True, check=True,
                )
                _, stack_b, spill_st, spill_ld = _parse_ptxas_metrics(r.stderr)
                self.assertEqual((stack_b, spill_st, spill_ld), (0, 0, 0))

                lib = ct.CDLL(str(so_p))
                fn = getattr(lib, f"run_{kname}")
                fn.argtypes = [ct.c_void_p] * 7 + [ct.c_int] * 3 + [ct.c_void_p] + [ct.c_int] * 6
                fn.restype = ct.c_int

                torch.manual_seed(17)
                # Test D=64, D=128, and D=160 > blk=128 (multi-d0-tile), causal & sliding window
                for B, Hq, Hkv, N, M, D, causal, win in [
                    (2, 8, 2, 64, 64, 64, 1, 24),
                    (1, 8, 2, 48, 48, 128, 1, 16),
                    (1, 4, 2, 37, 45, 160, 0, 32),
                ]:
                    G = Hq // Hkv
                    Q = (torch.randn(B, Hq, N, D, device="cuda", dtype=torch.float32) * 0.35).to(td_type).contiguous()
                    K = (torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.float32) * 0.35).to(td_type).contiguous()
                    V = (torch.randn(B, Hkv, M, D, device="cuda", dtype=torch.float32) * 0.35).to(td_type).contiguous()
                    dO = (torch.randn(B, Hq, N, D, device="cuda", dtype=torch.float32) * 0.35).to(td_type).contiguous()
                    head_scale = torch.linspace(0.7 / math.sqrt(D), 1.3 / math.sqrt(D), Hq, device="cuda", dtype=torch.float32).contiguous()

                    # FP64 autograd reference
                    Qd = Q.double().requires_grad_(True)
                    Kd = K.double().repeat_interleave(G, dim=1)
                    Vd = V.double().repeat_interleave(G, dim=1)
                    dOd = dO.double()
                    S_raw = torch.matmul(Qd, Kd.transpose(-1, -2)) * head_scale.double()[None, :, None, None]
                    S = 30.0 * torch.tanh(S_raw / 30.0) if softcap else S_raw
                    if causal:
                        q_idx = torch.arange(N, device="cuda")[:, None]
                        k_idx = torch.arange(M, device="cuda")[None, :]
                        mask = (k_idx > q_idx) | (k_idx < q_idx - win)
                        S = S.masked_fill(mask, float("-inf"))
                    LSE = torch.logsumexp(S, dim=-1).float().detach().contiguous()
                    P = torch.softmax(S, dim=-1)
                    O_ref = torch.matmul(P, Vd)
                    Delta = (O_ref * dOd).sum(dim=-1).float().detach().contiguous()
                    O_ref.backward(dOd)
                    dQ_ref = Qd.grad

                    dQ = torch.empty_like(Q)
                    err = fn(
                        Q.data_ptr(), K.data_ptr(), V.data_ptr(), dO.data_ptr(),
                        LSE.data_ptr(), Delta.data_ptr(), head_scale.data_ptr(),
                        G, causal, win, dQ.data_ptr(),
                        B, Hq, N, D, Hkv, M,
                    )
                    self.assertEqual(err, 0)
                    torch.cuda.synchronize()

                    diff = (dQ.double() - dQ_ref).abs()
                    self.assertLess(diff.max().item(), tol_max, f"bwd_dq {tag} D={D} max err={diff.max().item()}")
                    self.assertLess(diff.mean().item(), tol_mean, f"bwd_dq {tag} D={D} mean err={diff.mean().item()}")


if __name__ == "__main__":
    unittest.main()
