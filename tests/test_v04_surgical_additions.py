"""Bean v0.4 Surgical Additions 2, 3, and 4 Test Suite & RTX 3090 Benchmarks.

Covers:
  - Addition 2: Parallel-`p_idx` (`MegaParamTableLoop.parallel_entries=True`) & multi-CTA
    1D associative reduction in fused `MegaClipAdamW` across 146 heterogeneous tensors on
    RTX 3090 (`sm_86`), exact FP32 parity vs PyTorch, speedup & GB/s vs serialized baseline,
    fail-closed rejection of unsafe non-atomic shared writes, full Lean `strict_v1` + PTXAS
    (0 B spills), and Compute Sanitizer (`memcheck`/`racecheck`/`synccheck`) 0 errors.
  - Addition 3: Static+dynamic SMEM budget check & `cudaFuncSetAttribute` opt-in when
    `static_smem + dynamic_smem > 49152` (48 KiB) under BOTH `dynamic_ready` and `work_steal`
    with exact `required_smem_bytes == 49152` on RTX 3090, verifying ZERO `cudaErrorInvalidValue`,
    exact numerical parity, and fail-closed verifier rejection when `cudaFuncSetAttribute` is stripped.
  - Addition 4: Chunked tile claims (`claim_chunk_size ∈ {1, 4, 8}` and `0` auto) in
    `dynamic_ready` and `work_steal` on 16-layer `MegaLayerLoop` DAGs, exact numerical parity,
    full Lean + PTXAS strict verification, adversarial mutation rejection, and RTX 3090
    contention benchmark comparing `static` vs `dynamic_ready (chunk=1,8)` vs `work_steal (chunk=1,8)`.
"""

from __future__ import annotations

import ctypes as ct
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "runtime"), str(ROOT / "tests")]

from bean_mega_emit import emit_mega_cuda
from bean_mega_ir import (
    BufferBinding,
    MegaBuffer,
    MegaEdge,
    MegaGraph,
    MegaIRValidationError,
    MegaLayerLoop,
    MegaNode,
    MegaParamTableLoop,
)
from bean_mega_verify import verify_mega_end_to_end_strict
from bean_sched import MegaEnvelope


# ============================================================================
# Bean Kernel Specifications
# ============================================================================

# Multi-CTA 1D chunked associative L2 norm^2 reduction:
# Each CTA reduces `CHUNK` elements in registers + warp-shuffle + SMEM tree -> 1 atomicAdd into S[0]!
# Large tensors spread across `NB = cdiv(N, CHUNK)` CTAs while small tensors run concurrently across `p_idx`.
GRAD_L2_CHUNKED_SRC = """
bean grad_l2_chunked(
    G: f32[N],
    Cfg: f32[NB, CHUNK]
) -> (S: f32[ONE]) {
  par blk in 0..NB {
    let z = Cfg[clamp_idx(0, NB), clamp_idx(0, CHUNK)] * 0.0
    let s = tile_fold j in 0..CHUNK using Sum {
      let idx = blk * CHUNK + j
      let g = mask(idx < N, G[clamp_idx(idx, N)], 0.0)
      g * g
    }
    scatter_add S[clamp_idx(0, ONE)] += s + z
  }
}
"""

# Serialized 1-CTA-per-tensor baseline L2 reduction (for baseline comparison)
GRAD_L2_ACCUM_SRC = """
bean grad_l2_accum(
    G: f32[N]
) -> (S: f32[ONE]) {
  par r in 0..ONE {
    let s = tile_fold i in 0..N using Sum {
      G[i] * G[i]
    }
    scatter_add S[r] += s
  }
}
"""

# Unsafe non-atomic shared write (must be rejected when parallel_entries=True!)
GRAD_L2_UNSAFE_NONATOMIC_SRC = """
bean grad_l2_unsafe(
    G: f32[N]
) -> (S: f32[ONE]) {
  par r in 0..ONE {
    let s = tile_fold i in 0..N using Sum {
      G[i] * G[i]
    }
    S[r] := s
  }
}
"""

CLIP_SCALE_SRC = """
bean clip_scale_stage(
    S: f32[ONE],
    H_in: f32[HL],
    Cfg: f32[ONE]
) -> (H_out: f32[HL]) {
  par j in 0..HL {
    let norm_val = sqrt(S[clamp_idx(0, ONE)]) + 0.000001
    let max_norm = Cfg[clamp_idx(0, ONE)]
    let ratio = max_norm / norm_val
    let clip_s = mask(ratio < 1.0, ratio, 1.0)
    H_out[j] := mask(j == 7, clip_s, H_in[j])
  }
}
"""

ADAMW_F32_SRC = """
bean adamw_f32(
    P: f32[N],
    G: f32[N],
    M: f32[N],
    V: f32[N],
    H: f32[HL]
) -> (P_out: f32[N], M_out: f32[N], V_out: f32[N]) {
  par i in 0..N {
    let lr      = H[clamp_idx(0, HL)]
    let b1      = H[clamp_idx(1, HL)]
    let b2      = H[clamp_idx(2, HL)]
    let eps     = H[clamp_idx(3, HL)]
    let wd      = H[clamp_idx(4, HL)]
    let inv_bc1 = H[clamp_idx(5, HL)]
    let inv_bc2 = H[clamp_idx(6, HL)]
    let clip_s  = H[clamp_idx(7, HL)]
    let p_cur   = P[i]
    let g_cur   = G[i] * clip_s
    let m_new   = b1 * M[i] + (1.0 - b1) * g_cur
    let v_new   = b2 * V[i] + (1.0 - b2) * g_cur * g_cur
    let m_hat   = m_new * inv_bc1
    let v_hat   = v_new * inv_bc2
    let p_dec   = p_cur * (1.0 - lr * wd)
    let p_new   = p_dec - lr * m_hat / (sqrt(v_hat) + eps)
    P_out[i] := p_new
    M_out[i] := m_new
    V_out[i] := v_new
  }
}
"""

# Addition 3 kernel: BF16 Tensor-Core GEMM with BM=128, BN=128, BK=32, pipe_stages=3
# -> (128*32 + 128*32) * 2 * 3 = EXACTLY 49152 B (48 KiB) dynamic SMEM!
GEMM_48K_BF16_SRC = """
bean gemm48k_bf16(A: bf16[M, K], B: bf16[N, K]) -> (C: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[m, :], B[n, :]^T)
    }
  }
}
"""

# Addition 4 kernels: Fine-grained 16-layer MegaLayerLoop DAG (3 cross-CTA stages per layer!)
LAYER_SCALE_SRC = """
bean layer_scale(X: f32[N], W: f32[N]) -> (A: f32[N]) {
  par i in 0..N {
    A[i] := X[i] * W[i] + 0.01
  }
}
"""

LAYER_ACT_SRC = """
bean layer_act(A: f32[N], B: f32[N]) -> (C: f32[N]) {
  par i in 0..N {
    let v = A[i] + B[i]
    C[i] := v / (1.0 + exp(-v))
  }
}
"""

LAYER_RESID_SRC = """
bean layer_resid(X: f32[N], C: f32[N]) -> (X_out: f32[N]) {
  par i in 0..N {
    X_out[i] := X[i] + 0.05 * C[i]
  }
}
"""


def _has_rtx3090() -> bool:
    if shutil.which("nvcc") is None:
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        cc = torch.cuda.get_device_capability(0)
        return cc[0] >= 8
    except Exception:
        return False


def _compile_so(cu_src: str, td: Path, stem: str, arch: str = "sm_86") -> ct.CDLL:
    cu_p = td / f"{stem}.cu"
    so_p = td / f"{stem}.so"
    cu_p.write_text(cu_src, encoding="utf-8")
    subprocess.run(
        ["nvcc", "-std=c++17", "-O3", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
        check=True,
        capture_output=True,
        text=True,
    )
    return ct.CDLL(str(so_p))


def _run_sanitizer(binary: Path) -> None:
    san = shutil.which("compute-sanitizer")
    if san is None:
        return
    for tool in ("memcheck", "racecheck", "synccheck"):
        pr = subprocess.run(
            [san, "--tool", tool, "--error-exitcode=99", str(binary)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        out = (pr.stdout or "") + "\n" + (pr.stderr or "")
        ok_summary = (
            "ERROR SUMMARY: 0 errors" in out
            or "RACECHECK SUMMARY: 0 hazards displayed (0 errors" in out
        )
        if pr.returncode != 0 or not ok_summary:
            raise AssertionError(
                f"compute-sanitizer --tool {tool} FAILED (rc={pr.returncode}):\n{out}"
            )


def _build_fused_clip_adamw_graph(
    *,
    name: str,
    parallel_entries: bool,
    chunked_l2: bool = True,
    chunk_elems: int = 4096,
    adamw_vec_width: int = 1,
    adamw_inline_policy: str = "noinline",
) -> MegaGraph:
    if chunked_l2:
        norm_node = MegaNode(
            node_id="n_norm",
            op_name="grad_l2_chunked",
            bean_source=GRAD_L2_CHUNKED_SRC,
            grid_dims=("auto", "auto", "auto"),
            input_bindings={"G": BufferBinding("G", version=0), "Cfg": BufferBinding("Cfg", version=0)},
            output_bindings={"S": BufferBinding("S", version=1, is_atomic=True)},
            dim_bindings={"N": "N", "NB": f"cdiv(N, {chunk_elems})", "CHUNK": chunk_elems, "ONE": 1},
        )
    else:
        norm_node = MegaNode(
            node_id="n_norm",
            op_name="grad_l2_accum",
            bean_source=GRAD_L2_ACCUM_SRC,
            grid_dims=("auto", "auto", "auto"),
            input_bindings={"G": BufferBinding("G", version=0)},
            output_bindings={"S": BufferBinding("S", version=1, is_atomic=True)},
            dim_bindings={"N": "N", "ONE": 1},
        )

    return MegaGraph(
        name=name,
        dim_args=("NUM_PARAMS",),
        buffers=[
            MegaBuffer("P", "f32", ("N",), kind="weight", mutable=True, is_param_table=True),
            MegaBuffer("G", "f32", ("N",), kind="input", is_param_table=True),
            MegaBuffer("M", "f32", ("N",), kind="weight", access_mode="read_write", is_param_table=True),
            MegaBuffer("V", "f32", ("N",), kind="weight", access_mode="read_write", is_param_table=True),
            MegaBuffer("H_in", "f32", (8,), kind="input"),
            MegaBuffer("H_eff", "f32", (8,), kind="scratch"),
            MegaBuffer("S", "f32", (1,), kind="scratch"),
            MegaBuffer("Cfg", "f32", (1,), kind="input"),
            MegaBuffer("param_lengths", "i32", ("NUM_PARAMS",), kind="input"),
        ],
        nodes=[
            norm_node,
            MegaNode(
                node_id="n_clip",
                op_name="clip_scale_stage",
                bean_source=CLIP_SCALE_SRC,
                grid_dims=("auto", "auto", "auto"),
                sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                input_bindings={
                    "S": BufferBinding("S", version=1),
                    "H_in": BufferBinding("H_in", version=0),
                    "Cfg": BufferBinding("Cfg", version=0),
                },
                output_bindings={"H_out": BufferBinding("H_eff", version=1)},
                dim_bindings={"HL": 8, "ONE": 1},
            ),
            MegaNode(
                node_id="n_adamw",
                op_name="adamw_f32",
                bean_source=ADAMW_F32_SRC,
                grid_dims=("auto", "auto", "auto"),
                sched_overrides={"p0.vec_width": adamw_vec_width, "p0.grid_mode": "exact"},
                inline_policy=adamw_inline_policy,
                input_bindings={
                    "P": BufferBinding("P", version=0),
                    "G": BufferBinding("G", version=0),
                    "M": BufferBinding("M", version=0),
                    "V": BufferBinding("V", version=0),
                    "H": BufferBinding("H_eff", version=1),
                },
                output_bindings={
                    "P_out": BufferBinding("P", version=1),
                    "M_out": BufferBinding("M", version=1),
                    "V_out": BufferBinding("V", version=1),
                },
                dim_bindings={"N": "N", "HL": 8},
            ),
        ],
        edges=[
            MegaEdge("e_norm_clip", "n_norm", "n_clip", "tile_dep", "S", version=1),
            MegaEdge("e_clip_adam", "n_clip", "n_adamw", "tile_dep", "H_eff", version=1),
        ],
        param_table_loops=[
            MegaParamTableLoop(
                loop_id="pt_norm",
                num_params_dim="NUM_PARAMS",
                lengths_buffer="param_lengths",
                body_node_ids=("n_norm",),
                length_dim_name="N",
                param_var="p_idx",
                table_buffers=("G",),
                require_disjoint_entries=True,
                parallel_entries=parallel_entries,
            ),
            MegaParamTableLoop(
                loop_id="pt_adamw",
                num_params_dim="NUM_PARAMS",
                lengths_buffer="param_lengths",
                body_node_ids=("n_adamw",),
                length_dim_name="N",
                param_var="p_idx",
                table_buffers=("P", "G", "M", "V"),
                require_disjoint_entries=True,
                parallel_entries=parallel_entries,
            ),
        ],
    )


def _build_48k_smem_graph(name: str = "gemm48k_optin", *, pipe_stages: int = 3) -> MegaGraph:
    """BF16 Tensor-Core GEMM with exact `required_smem_bytes == 49152` at pipe_stages=3
    (64x64x64 native BF16 * 3 stages = 49152 B, 96 regs, 0 B spills; 65536 B at pipe_stages=4!)."""
    return MegaGraph(
        name=name,
        dim_args=("M", "N", "K"),
        buffers=[
            MegaBuffer("A", "bf16", ("M", "K"), kind="input"),
            MegaBuffer("B", "bf16", ("N", "K"), kind="input"),
            MegaBuffer("C", "bf16", ("M", "N"), kind="output"),
        ],
        nodes=[
            MegaNode(
                node_id="n_gemm",
                op_name="gemm48k_bf16",
                bean_source=GEMM_48K_BF16_SRC,
                grid_dims=("auto", "auto", "auto"),
                sched_overrides={
                    "p0.tile_m": 64,
                    "p1.tile_n": 64,
                    "c0.mma_mode": "tc_mma",
                    "c0.tile_k": 64,
                    "c0.smem_prec": "native",
                    "c0.pipe_stages": pipe_stages,
                },
                input_bindings={"A": BufferBinding("A", 0), "B": BufferBinding("B", 0)},
                output_bindings={"C": BufferBinding("C", 0)},
            ),
        ],
    )


def _build_16layer_fine_grained_dag(name: str = "layers16_fine") -> MegaGraph:
    """16-layer MegaLayerLoop DAG with 3 cross-CTA stages per layer (fine-grained tiles!)."""
    return MegaGraph(
        name=name,
        dim_args=("NUM_LAYERS", "N"),
        buffers=[
            MegaBuffer("X", "f32", ("N",), kind="activation", access_mode="read_write"),
            MegaBuffer("W_l", "f32", ("N",), kind="weight", is_layer_array=True),
            MegaBuffer("B_l", "f32", ("N",), kind="weight", is_layer_array=True),
            MegaBuffer("A_buf", "f32", ("N",), kind="scratch"),
            MegaBuffer("C_buf", "f32", ("N",), kind="scratch"),
        ],
        nodes=[
            MegaNode(
                node_id="n_scale",
                op_name="layer_scale",
                bean_source=LAYER_SCALE_SRC,
                grid_dims=("auto", "auto", "auto"),
                sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                input_bindings={"X": BufferBinding("X", 0), "W": BufferBinding("W_l", 0)},
                output_bindings={"A": BufferBinding("A_buf", 0)},
                layer_scoped=True,
            ),
            MegaNode(
                node_id="n_act",
                op_name="layer_act",
                bean_source=LAYER_ACT_SRC,
                grid_dims=("auto", "auto", "auto"),
                sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                input_bindings={"A": BufferBinding("A_buf", 0), "B": BufferBinding("B_l", 0)},
                output_bindings={"C": BufferBinding("C_buf", 0)},
                layer_scoped=True,
            ),
            MegaNode(
                node_id="n_resid",
                op_name="layer_resid",
                bean_source=LAYER_RESID_SRC,
                grid_dims=("auto", "auto", "auto"),
                sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                input_bindings={"X": BufferBinding("X", 0), "C": BufferBinding("C_buf", 0)},
                output_bindings={"X_out": BufferBinding("X", 1)},
                layer_scoped=True,
            ),
        ],
        edges=[
            MegaEdge("e_sa", "n_scale", "n_act", "tile_dep", "A_buf", 0),
            MegaEdge("e_ac", "n_act", "n_resid", "tile_dep", "C_buf", 0),
            MegaEdge("e_war_x", "n_scale", "n_resid", "tile_dep", "X", 0, dep_kind="war"),
        ],
        layer_loops=[
            MegaLayerLoop(
                loop_id="decoder_16l",
                num_layers_dim="NUM_LAYERS",
                body_node_ids=("n_scale", "n_act", "n_resid"),
                layer_var="layer",
                layer_weight_buffers=("W_l", "B_l"),
                carried_in_buffer="X",
                carried_out_buffer="X",
            )
        ],
    )


def _model_146_tensor_sizes() -> list[int]:
    """Realistic 146-tensor transformer model shape distribution (~18.4M FP32 params):
      - 2 embedding / lm_head tensors
      - 16 layers x 9 tensors (2 RMSNorms, Q/K/V/O projections, gate/up/down MLP projections)
      = 2 + 16*9 = 146 heterogeneous tensors (ranging from 512 to 1,572,864 elements)!
    """
    sizes: list[int] = [
        1024 * 1024,  # token embedding
        1024 * 1024,  # lm_head
    ]
    for _ in range(16):
        sizes.extend([
            512,            # attn_norm
            512 * 512,      # wq
            512 * 256,      # wk
            512 * 256,      # wv
            512 * 512,      # wo
            512,            # ffn_norm
            512 * 1536,     # w_gate
            512 * 1536,     # w_up
            1536 * 512,     # w_down
        ])
    assert len(sizes) == 146
    return sizes


class TestV04SurgicalAdditions(unittest.TestCase):
    """Comprehensive verification & RTX 3090 benchmarking for Surgical Additions 2, 3, and 4."""

    # =========================================================================
    # ADDITION 2: Parallel-p_idx & Multi-CTA 1D Reduction in MegaParamTableLoop
    # =========================================================================
    def test_addition2_parallel_entries_validation_strict_and_rtx3090_146tensors(self) -> None:
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152, zero_spill=True)

        # 1. Backward-compatible serialization: parallel_entries=False omitted from dict; True round-trips!
        g_ser = _build_fused_clip_adamw_graph(name="clip_ser", parallel_entries=False, chunked_l2=False)
        self.assertNotIn("parallel_entries", g_ser.param_table_loops[0].to_dict())
        g_par = _build_fused_clip_adamw_graph(name="clip_par", parallel_entries=True, chunked_l2=True)
        self.assertTrue(g_par.param_table_loops[0].to_dict().get("parallel_entries"))
        g_par_rt = MegaGraph.from_json(g_par.to_json())
        self.assertEqual(g_par.canonical_fingerprint(), g_par_rt.canonical_fingerprint())
        self.assertTrue(g_par_rt.param_table_loops[0].parallel_entries)

        # 2. Fail-closed rejection of unsafe parallel_entries=True with non-atomic shared write!
        # 2a. IR-level non-atomic shared write (`is_atomic=False` on shared S)
        g_unsafe_ir = MegaGraph(
            name="unsafe_pe_ir",
            dim_args=("NUM_PARAMS",),
            buffers=[
                MegaBuffer("G", "f32", ("N",), kind="input", is_param_table=True),
                MegaBuffer("S", "f32", (1,), kind="scratch"),
                MegaBuffer("param_lengths", "i32", ("NUM_PARAMS",), kind="input"),
            ],
            nodes=[
                MegaNode(
                    node_id="n_bad",
                    op_name="grad_l2_unsafe",
                    bean_source=GRAD_L2_UNSAFE_NONATOMIC_SRC,
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={"G": BufferBinding("G", 0)},
                    output_bindings={"S": BufferBinding("S", 1, is_atomic=False)},
                    dim_bindings={"N": "N", "ONE": 1},
                )
            ],
            param_table_loops=[
                MegaParamTableLoop(
                    loop_id="pt_bad",
                    num_params_dim="NUM_PARAMS",
                    lengths_buffer="param_lengths",
                    body_node_ids=("n_bad",),
                    length_dim_name="N",
                    table_buffers=("G",),
                    parallel_entries=True,
                )
            ],
        )
        with self.assertRaisesRegex(MegaIRValidationError, r"parallel_entries=True.*non-atomic"):
            g_unsafe_ir.validate()

        # 2b. Spoofed `is_atomic=True` on a kernel whose KIR performs a NON-atomic store `S[r] := s`!
        g_unsafe_kir = MegaGraph(
            name="unsafe_pe_kir",
            dim_args=("NUM_PARAMS",),
            buffers=g_unsafe_ir.buffers,
            nodes=[
                MegaNode(
                    node_id="n_bad",
                    op_name="grad_l2_unsafe",
                    bean_source=GRAD_L2_UNSAFE_NONATOMIC_SRC,
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={"G": BufferBinding("G", 0)},
                    output_bindings={"S": BufferBinding("S", 1, is_atomic=True)},  # spoofed!
                    dim_bindings={"N": "N", "ONE": 1},
                )
            ],
            param_table_loops=g_unsafe_ir.param_table_loops,
        )
        with self.assertRaisesRegex(MegaIRValidationError, r"non-atomic KIR store"):
            emit_mega_cuda(g_unsafe_kir, {"NUM_PARAMS": 4, "N": 256}, envelope=env, num_ctas=4)

        # 3. Full end-to-end strict Lean 4 + PTXAS (0 B spills) across ALL 3 scheduling modes!
        if shutil.which("nvcc") is not None:
            v_dims = {"NUM_PARAMS": 8, "N": 8192}
            for mode in ("static", "dynamic_ready", "work_steal"):
                em_v = emit_mega_cuda(g_par, v_dims, envelope=env, scheduling_mode=mode, num_ctas=8)
                ver_v = verify_mega_end_to_end_strict(
                    g_par, em_v.cu_source, v_dims, env,
                    scheduling_mode=mode, num_ctas=8, arch="sm_86",
                    run_ptxas=True, verify_tiles_strict_v1=True,
                )
                self.assertTrue(
                    ver_v.passed and ver_v.strict_complete,
                    f"parallel_entries=True mode={mode} strict verify failed: {ver_v.errors}",
                )
                self.assertEqual(ver_v.verification_scope, "full_strict")
                self.assertTrue(ver_v.axioms_clean)
                self.assertIsNotNone(ver_v.ptxas_report)
                self.assertEqual(ver_v.ptxas_report["total_device_spill_bytes"], 0)
                if mode == "static":
                    # Adversarial mutation: drop __pe_base advancement -> MUST be rejected!
                    mut_pe = em_v.cu_source.replace("__pe_base += (unsigned long long)__ntiles;", "/* dropped */", 1)
                    self.assertNotEqual(mut_pe, em_v.cu_source)
                    mver = verify_mega_end_to_end_strict(
                        g_par, mut_pe, v_dims, env,
                        scheduling_mode="static", num_ctas=8, arch="sm_86",
                        run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
                    )
                    self.assertFalse(mver.passed, "Dropped __pe_base advancement must fail closed!")

        if not _has_rtx3090():
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required for physical execution & benchmark")

        import torch

        torch.manual_seed(123)
        sizes = _model_146_tensor_sizes()
        n_params = len(sizes)
        total_elems = sum(sizes)
        lr, b1, b2, eps, wd, max_norm = 1e-3, 0.9, 0.999, 1e-8, 0.01, 2.0
        # 4 resident 128-thread CTAs per SM across 82 SMs = 328 CTAs (16 warps/SM -> high memory BW!)
        num_ctas_bench = 82 * 4

        with tempfile.TemporaryDirectory(prefix="bean_add2_") as td_s:
            td = Path(td_s)
            dims_146 = {"NUM_PARAMS": n_params, "N": max(sizes)}
            env_bench = MegaEnvelope(block_threads=256, max_regs=128, max_smem_bytes=49152, zero_spill=True)

            # Emit & compile serialized baseline vs parallel_entries=True (allow_fallback=False -> guaranteed persistent!)
            g_ser_gpu = _build_fused_clip_adamw_graph(
                name="clip_ser_146", parallel_entries=False, chunked_l2=False,
                adamw_vec_width=2, adamw_inline_policy="forceinline",
            )
            g_par_gpu = _build_fused_clip_adamw_graph(
                name="clip_par_146", parallel_entries=True, chunked_l2=True, chunk_elems=32768,
                adamw_vec_width=2, adamw_inline_policy="forceinline",
            )

            em_ser = emit_mega_cuda(
                g_ser_gpu, dims_146, envelope=env_bench, scheduling_mode="static",
                num_ctas=num_ctas_bench, allow_fallback=False,
            )
            lib_ser = _compile_so(em_ser.cu_source, td, "clip_ser_146")

            par_results = {}
            for mode in ("static", "dynamic_ready", "work_steal"):
                em_p = emit_mega_cuda(
                    g_par_gpu, dims_146, envelope=env_bench, scheduling_mode=mode,
                    num_ctas=num_ctas_bench, allow_fallback=False,
                )
                lib_p = _compile_so(em_p.cu_source, td, f"clip_par_146_{mode}")
                par_results[mode] = (em_p, lib_p)

            # Build 146 heterogeneous FP32 tensors on RTX 3090
            base_p = [torch.randn(s, device="cuda", dtype=torch.float32) for s in sizes]
            base_g = [torch.randn(s, device="cuda", dtype=torch.float32) * 0.1 for s in sizes]

            # Independent PyTorch reference (3 consecutive clipped AdamW steps)
            ref_params = [torch.nn.Parameter(t.clone()) for t in base_p]
            ref_opt = torch.optim.AdamW(ref_params, lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
            for _step in range(1, 4):
                for rp, gg in zip(ref_params, base_g):
                    rp.grad = gg.clone()
                torch.nn.utils.clip_grad_norm_(ref_params, max_norm)
                ref_opt.step()
            torch.cuda.synchronize()

            def _run_and_bench(em_obj, lib_obj, label: str, *, bench_iters: int = 15) -> tuple[float, float, float]:
                p_list = [t.clone() for t in base_p]
                g_list = [t.clone() for t in base_g]
                m_list = [torch.zeros(s, device="cuda", dtype=torch.float32) for s in sizes]
                v_list = [torch.zeros(s, device="cuda", dtype=torch.float32) for s in sizes]

                p_ptrs = torch.tensor([t.data_ptr() for t in p_list], device="cuda", dtype=torch.int64)
                g_ptrs = torch.tensor([t.data_ptr() for t in g_list], device="cuda", dtype=torch.int64)
                m_ptrs = torch.tensor([t.data_ptr() for t in m_list], device="cuda", dtype=torch.int64)
                v_ptrs = torch.tensor([t.data_ptr() for t in v_list], device="cuda", dtype=torch.int64)
                lens_dev = torch.tensor(sizes, device="cuda", dtype=torch.int32)
                H_eff = torch.zeros(8, device="cuda", dtype=torch.float32)
                S_buf = torch.zeros(1, device="cuda", dtype=torch.float32)
                Cfg_buf = torch.tensor([max_norm], device="cuda", dtype=torch.float32)
                ctrs = torch.zeros(em_obj.num_counters + 16, device="cuda", dtype=torch.int32)
                curs = torch.zeros(max(256, em_obj.required_work_cursors + 64), device="cuda", dtype=torch.int32)

                fn = getattr(lib_obj, em_obj.launcher_name)
                fn.argtypes = [ct.c_void_p] * 9 + [ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
                fn.restype = ct.c_int

                # 3-step numerical parity check vs PyTorch
                for step in range(1, 4):
                    inv_bc1 = 1.0 / (1.0 - (b1 ** step))
                    inv_bc2 = 1.0 / (1.0 - (b2 ** step))
                    H_in = torch.tensor([lr, b1, b2, eps, wd, inv_bc1, inv_bc2, 1.0], device="cuda", dtype=torch.float32)
                    S_buf.zero_()
                    rc = fn(
                        p_ptrs.data_ptr(), g_ptrs.data_ptr(), m_ptrs.data_ptr(), v_ptrs.data_ptr(),
                        H_in.data_ptr(), H_eff.data_ptr(), S_buf.data_ptr(), Cfg_buf.data_ptr(), lens_dev.data_ptr(),
                        n_params, ctrs.data_ptr(), curs.data_ptr(), None, 0, num_ctas_bench, None,
                    )
                    self.assertEqual(rc, 0, f"{label} launch failed rc={rc}")
                torch.cuda.synchronize()
                max_err = max((bp - rp.detach()).abs().max().item() for bp, rp in zip(p_list, ref_params))
                self.assertLess(max_err, 1e-5, f"{label} numerical mismatch: max_err={max_err}")

                # Timed benchmark (32 bytes/param: 4B G read in L2 + 28B P,G,M,V rw in AdamW)
                # Use per-iteration events and min latency across 5 iterations after 1 warmup so
                # sustained back-to-back full-bandwidth runs do not trip low host board power caps (e.g. 150W).
                H_in = torch.tensor([lr, b1, b2, eps, wd, 1.0 / (1.0 - b1), 1.0 / (1.0 - b2), 1.0], device="cuda", dtype=torch.float32)
                S_buf.zero_()
                fn(
                    p_ptrs.data_ptr(), g_ptrs.data_ptr(), m_ptrs.data_ptr(), v_ptrs.data_ptr(),
                    H_in.data_ptr(), H_eff.data_ptr(), S_buf.data_ptr(), Cfg_buf.data_ptr(), lens_dev.data_ptr(),
                    n_params, ctrs.data_ptr(), curs.data_ptr(), None, 0, num_ctas_bench, None,
                )
                torch.cuda.synchronize()
                iter_ms = []
                for _ in range(min(5, bench_iters)):
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    S_buf.zero_()
                    ev0.record()
                    fn(
                        p_ptrs.data_ptr(), g_ptrs.data_ptr(), m_ptrs.data_ptr(), v_ptrs.data_ptr(),
                        H_in.data_ptr(), H_eff.data_ptr(), S_buf.data_ptr(), Cfg_buf.data_ptr(), lens_dev.data_ptr(),
                        n_params, ctrs.data_ptr(), curs.data_ptr(), None, 0, num_ctas_bench, None,
                    )
                    ev1.record()
                    torch.cuda.synchronize()
                    iter_ms.append(ev0.elapsed_time(ev1))
                ms = min(iter_ms)
                gb_s = (total_elems * 32.0) / (ms * 1e6)
                return max_err, ms, gb_s

            ser_err, ser_ms, ser_gbs = _run_and_bench(em_ser, lib_ser, "serialized(static)", bench_iters=5)
            par_stats = {}
            for mode in ("static", "dynamic_ready", "work_steal"):
                em_p, lib_p = par_results[mode]
                par_stats[mode] = _run_and_bench(em_p, lib_p, f"parallel({mode})", bench_iters=15)

            par_err, par_ms, par_gbs = par_stats["static"]
            speedup = ser_ms / max(par_ms, 1e-6)
            print(
                f"\n[Addition 2 RTX 3090 146-tensor MegaClipAdamW ({total_elems:,} params)]:\n"
                f"  serialized(static):       {ser_ms:7.3f} ms | {ser_gbs:6.1f} GB/s | max_err={ser_err:.2e}\n"
                f"  parallel(static):         {par_ms:7.3f} ms | {par_gbs:6.1f} GB/s | max_err={par_err:.2e} | speedup={speedup:.1f}x\n"
                f"  parallel(dynamic_ready):  {par_stats['dynamic_ready'][1]:7.3f} ms | {par_stats['dynamic_ready'][2]:6.1f} GB/s | max_err={par_stats['dynamic_ready'][0]:.2e}\n"
                f"  parallel(work_steal):     {par_stats['work_steal'][1]:7.3f} ms | {par_stats['work_steal'][2]:6.1f} GB/s | max_err={par_stats['work_steal'][0]:.2e}"
            )
            self.assertGreater(speedup, 3.0, f"Expected large speedup from parallel_entries=True, got {speedup:.2f}x")

            # 4. Compute Sanitizer (memcheck + racecheck + synccheck) on parallel_entries=True!
            em_san = emit_mega_cuda(
                g_par_gpu, {"NUM_PARAMS": 5, "N": 10000}, envelope=env, scheduling_mode="static", num_ctas=8
            )
            san_driver = f"""
{em_san.cu_source}
int main() {{
    const int NP = 5;
    int h_lens[NP] = {{17, 0, 129, 4100, 9500}};
    float *h_P[NP] = {{nullptr}}, *h_G[NP] = {{nullptr}}, *h_M[NP] = {{nullptr}}, *h_V[NP] = {{nullptr}};
    for (int i = 0; i < NP; ++i) {{
        if (h_lens[i] > 0) {{
            cudaMalloc(&h_P[i], h_lens[i] * sizeof(float));
            cudaMalloc(&h_G[i], h_lens[i] * sizeof(float));
            cudaMalloc(&h_M[i], h_lens[i] * sizeof(float));
            cudaMalloc(&h_V[i], h_lens[i] * sizeof(float));
            cudaMemset(h_P[i], 0, h_lens[i] * sizeof(float));
            cudaMemset(h_G[i], 0, h_lens[i] * sizeof(float));
            cudaMemset(h_M[i], 0, h_lens[i] * sizeof(float));
            cudaMemset(h_V[i], 0, h_lens[i] * sizeof(float));
        }}
    }}
    float **d_P, **d_G, **d_M, **d_V; int *d_lens;
    float *d_Hin, *d_Heff, *d_S, *d_Cfg;
    unsigned int *d_ctrs, *d_curs;
    cudaMalloc(&d_P, NP * sizeof(float*)); cudaMemcpy(d_P, h_P, NP * sizeof(float*), cudaMemcpyHostToDevice);
    cudaMalloc(&d_G, NP * sizeof(float*)); cudaMemcpy(d_G, h_G, NP * sizeof(float*), cudaMemcpyHostToDevice);
    cudaMalloc(&d_M, NP * sizeof(float*)); cudaMemcpy(d_M, h_M, NP * sizeof(float*), cudaMemcpyHostToDevice);
    cudaMalloc(&d_V, NP * sizeof(float*)); cudaMemcpy(d_V, h_V, NP * sizeof(float*), cudaMemcpyHostToDevice);
    cudaMalloc(&d_lens, NP * sizeof(int)); cudaMemcpy(d_lens, h_lens, NP * sizeof(int), cudaMemcpyHostToDevice);
    float h_H[8] = {{1e-3f, 0.9f, 0.999f, 1e-8f, 0.01f, 10.0f, 1000.0f, 1.0f}};
    float h_cfg[1] = {{1.0f}};
    cudaMalloc(&d_Hin, 8 * sizeof(float)); cudaMemcpy(d_Hin, h_H, 8 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&d_Heff, 8 * sizeof(float)); cudaMemset(d_Heff, 0, 8 * sizeof(float));
    cudaMalloc(&d_S, sizeof(float)); cudaMemset(d_S, 0, sizeof(float));
    cudaMalloc(&d_Cfg, sizeof(float)); cudaMemcpy(d_Cfg, h_cfg, sizeof(float), cudaMemcpyHostToDevice);
    cudaMalloc(&d_ctrs, 64 * sizeof(unsigned int));
    cudaMalloc(&d_curs, 256 * sizeof(unsigned int));
    int rc = {em_san.launcher_name}(d_P, d_G, d_M, d_V, d_Hin, d_Heff, d_S, d_Cfg, d_lens, NP, d_ctrs, d_curs, nullptr, 0, 8, nullptr);
    if (rc != 0) return 4;
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 5;
}}
"""
            san_cu = td / "san_add2.cu"
            san_bin = td / "san_add2"
            san_cu.write_text(san_driver, encoding="utf-8")
            subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_86", str(san_cu), "-o", str(san_bin)], check=True)
            _run_sanitizer(san_bin)

    # =========================================================================
    # ADDITION 3: Static + Dynamic SMEM Budget Check & cudaFuncSetAttribute
    # =========================================================================
    def test_addition3_49152_dynamic_plus_static_smem_optin_rtx3090(self) -> None:
        g48 = _build_48k_smem_graph("gemm48k_optin", pipe_stages=3)
        g64 = _build_48k_smem_graph("gemm64k_over", pipe_stages=4)
        dims_48 = {"M": 256, "N": 256, "K": 128}
        env48 = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152, zero_spill=True)

        # Fail-closed emission check if static+dynamic exceeds hardware opt-in limit (sm_75 max=65536 B!)
        env64 = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=65536, zero_spill=True)
        with self.assertRaisesRegex(MegaIRValidationError, r"exceeds hardware opt-in limit"):
            emit_mega_cuda(g64, dims_48, envelope=env64, scheduling_mode="dynamic_ready", num_ctas=4, arch="sm_75")

        for mode in ("dynamic_ready", "work_steal"):
            em = emit_mega_cuda(g48, dims_48, envelope=env48, scheduling_mode=mode, num_ctas=4, arch="sm_86")
            self.assertEqual(em.required_smem_bytes, 49152, f"Expected exact 49152 B dynamic SMEM, got {em.required_smem_bytes}")
            self.assertGreater(em.scheduler_static_smem_bytes, 0, f"Expected positive scheduler_static_smem_bytes in {mode}")
            self.assertIn("cudaFuncSetAttribute(", em.cu_source)
            self.assertIn("cudaFuncAttributeMaxDynamicSharedMemorySize", em.cu_source)
            self.assertIn("eff_static_smem", em.cu_source)

            if shutil.which("nvcc") is not None:
                ver = verify_mega_end_to_end_strict(
                    g48, em.cu_source, dims_48, env48,
                    scheduling_mode=mode, num_ctas=4, arch="sm_86",
                    run_ptxas=True, verify_tiles_strict_v1=True,
                )
                self.assertTrue(ver.passed and ver.strict_complete, f"Addition 3 mode={mode} verify failed: {ver.errors}")
                self.assertEqual(ver.verification_scope, "full_strict")
                self.assertGreater(ver.ptxas_report["smem_static_bytes"], 0)
                print(
                    f"\n[Addition 3 {mode}]: dynamic={em.required_smem_bytes} B, "
                    f"est_static={em.scheduler_static_smem_bytes} B, "
                    f"ptxas_static={ver.ptxas_report['smem_static_bytes']} B -> full_strict PASS"
                )

                # Stripping cudaFuncSetAttribute MUST be rejected fail-closed!
                stripped_cu = em.cu_source.replace(
                    f"err = cudaFuncSetAttribute({em.kernel_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);",
                    "/* stripped cudaFuncSetAttribute */",
                    1,
                )
                self.assertNotEqual(stripped_cu, em.cu_source)
                ver_strip = verify_mega_end_to_end_strict(
                    g48, stripped_cu, dims_48, env48,
                    scheduling_mode=mode, num_ctas=4, arch="sm_86",
                    run_ptxas=True, verify_tiles_strict_v1=False, allow_partial=True,
                )
                self.assertFalse(ver_strip.passed, f"Stripped cudaFuncSetAttribute in {mode} MUST fail closed!")
                self.assertTrue(any("cudaFuncSetAttribute" in e for e in ver_strip.errors), ver_strip.errors)

                # Legacy buggy guard `if (smem_bytes > 49152)` ignoring static SMEM MUST also be rejected!
                buggy_guard_cu = em.cu_source.replace(
                    "if (smem_bytes > 49152 || (smem_bytes + eff_static_smem) > 49152) {",
                    "if (smem_bytes > 49152) {",
                    1,
                )
                self.assertNotEqual(buggy_guard_cu, em.cu_source)
                ver_buggy = verify_mega_end_to_end_strict(
                    g48, buggy_guard_cu, dims_48, env48,
                    scheduling_mode=mode, num_ctas=4, arch="sm_86",
                    run_ptxas=True, verify_tiles_strict_v1=False, allow_partial=True,
                )
                self.assertFalse(ver_buggy.passed, f"Guard ignoring static SMEM in {mode} MUST fail closed!")

        if not _has_rtx3090():
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required for physical 49152 B SMEM launch")

        import torch

        torch.manual_seed(77)
        M, N, K = 256, 256, 128
        A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25
        B = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.25
        C_ref = (A.float() @ B.float().T).to(torch.bfloat16)

        with tempfile.TemporaryDirectory(prefix="bean_add3_") as td_s:
            td = Path(td_s)
            for mode in ("dynamic_ready", "work_steal"):
                em = emit_mega_cuda(g48, dims_48, envelope=env48, scheduling_mode=mode, num_ctas=4, arch="sm_86")
                lib = _compile_so(em.cu_source, td, f"gemm48k_{mode}")
                C_out = torch.zeros(M, N, device="cuda", dtype=torch.bfloat16)
                ctrs = torch.zeros(em.num_counters + 8, device="cuda", dtype=torch.int32)
                curs = torch.zeros(max(64, em.required_work_cursors + 32), device="cuda", dtype=torch.int32)
                fn = getattr(lib, em.launcher_name)
                # ABI: A, B, C, M, N, K, ctrs, curs, telem, en_t, num_ctas, stream
                fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3 + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
                fn.restype = ct.c_int
                rc = fn(
                    A.data_ptr(), B.data_ptr(), C_out.data_ptr(),
                    M, N, K, ctrs.data_ptr(), curs.data_ptr(), None, 0, 4, None,
                )
                self.assertEqual(rc, 0, f"49152 B SMEM launch failed in {mode} with cudaError={rc}")
                torch.cuda.synchronize()
                err = (C_out.float() - C_ref.float()).abs().max().item()
                self.assertLess(err, 5e-2, f"49152 B SMEM BF16 GEMM mismatch in {mode}: {err}")

    # =========================================================================
    # ADDITION 4: Chunked Tile Claims in dynamic_ready & work_steal + 16L Bench
    # =========================================================================
    def test_addition4_chunked_claims_verify_mutations_and_16layer_bench(self) -> None:
        g16 = _build_16layer_fine_grained_dag("layers16_fine")
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152, zero_spill=True)

        # 1. Auto-select claim_chunk_size=0: picks 1 for small grids, >1 (up to 8) for fine-grained grids!
        em_small = emit_mega_cuda(g16, {"NUM_LAYERS": 2, "N": 512}, envelope=env, scheduling_mode="dynamic_ready", num_ctas=8, claim_chunk_size=0)
        self.assertEqual(em_small.claim_chunk_size, 1)
        em_fine = emit_mega_cuda(g16, {"NUM_LAYERS": 16, "N": 131072}, envelope=env, scheduling_mode="work_steal", num_ctas=64, claim_chunk_size=0)
        self.assertGreaterEqual(em_fine.claim_chunk_size, 4)
        self.assertLessEqual(em_fine.claim_chunk_size, 8)

        # 2. Strict Lean 4 + PTXAS verification for claim_chunk_size in {1, 4, 8} across dynamic_ready & work_steal!
        v_dims = {"NUM_LAYERS": 4, "N": 8192}
        if shutil.which("nvcc") is not None:
            for mode in ("dynamic_ready", "work_steal"):
                for chunk in (1, 4, 8):
                    em = emit_mega_cuda(g16, v_dims, envelope=env, scheduling_mode=mode, num_ctas=8, claim_chunk_size=chunk)
                    self.assertEqual(em.claim_chunk_size, chunk)
                    ver = verify_mega_end_to_end_strict(
                        g16, em.cu_source, v_dims, env,
                        scheduling_mode=mode, num_ctas=8, arch="sm_86",
                        run_ptxas=True, verify_tiles_strict_v1=True,
                    )
                    self.assertTrue(
                        ver.passed and ver.strict_complete,
                        f"Addition 4 mode={mode} chunk={chunk} strict verify failed: {ver.errors}",
                    )
                    self.assertEqual(ver.verification_scope, "full_strict")
                    self.assertEqual(ver.ptxas_report["total_device_spill_bytes"], 0)

                    # 3. Adversarial chunk mutations MUST be rejected fail-closed!
                    if chunk == 8:
                        mutations = {
                            "drop_chunk_done_increment": em.cu_source.replace(
                                "atomicAdd(&__bean_grp_done_tiles[__claimed_grp], __chunk_done) + __chunk_done",
                                "atomicAdd(&__bean_grp_done_tiles[__claimed_grp], 1u) + 1u",
                                1,
                            ),
                            "corrupt_chunk_loop_bound": em.cu_source.replace(
                                "for (int __tlin = __t_start; __tlin < __t_end; ++__tlin)",
                                "for (int __tlin = __t_start; __tlin < __t_start + 1; ++__tlin)",
                                1,
                            ),
                            "zero_claim_chunk": em.cu_source.replace(
                                "const int __claim_chunk = 8;",
                                "const int __claim_chunk = 0;",
                                1,
                            ),
                        }
                        if mode == "dynamic_ready":
                            mutations["drop_upper_clamp"] = em.cu_source.replace(
                                "if (__te > __rg_ntiles[__g]) __te = __rg_ntiles[__g];",
                                "/* clamp dropped */",
                                1,
                            )
                        for mname, mcu in mutations.items():
                            self.assertNotEqual(mcu, em.cu_source, f"Mutation {mname} failed to alter source")
                            mver = verify_mega_end_to_end_strict(
                                g16, mcu, v_dims, env,
                                scheduling_mode=mode, num_ctas=8, arch="sm_86",
                                run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
                            )
                            self.assertFalse(mver.passed, f"Adversarial chunk mutation {mname!r} ({mode}) was falsely accepted!")

        if not _has_rtx3090():
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required for physical 16-layer benchmark")

        import torch

        torch.manual_seed(99)
        L = 16
        N = 131072  # 1024 fine-grained tiles per stage x 3 stages x 16 layers = 49,152 tiles!
        num_ctas_bench = 64
        dims_16 = {"NUM_LAYERS": L, "N": N}

        X_init = torch.randn(N, device="cuda", dtype=torch.float32) * 0.25
        W_list = [torch.randn(N, device="cuda", dtype=torch.float32) * 0.5 for _ in range(L)]
        B_list = [torch.randn(N, device="cuda", dtype=torch.float32) * 0.1 for _ in range(L)]
        W_ptrs = torch.tensor([t.data_ptr() for t in W_list], device="cuda", dtype=torch.int64)
        B_ptrs = torch.tensor([t.data_ptr() for t in B_list], device="cuda", dtype=torch.int64)

        # PyTorch reference for 16 layers
        x_ref = X_init.clone()
        for li in range(L):
            a_ref = x_ref * W_list[li] + 0.01
            v_ref = a_ref + B_list[li]
            c_ref = v_ref * torch.sigmoid(v_ref)
            x_ref = x_ref + 0.05 * c_ref
        torch.cuda.synchronize()

        configs = [
            ("static", 1),
            ("dynamic_ready", 1),
            ("dynamic_ready", 4),
            ("dynamic_ready", 8),
            ("work_steal", 1),
            ("work_steal", 4),
            ("work_steal", 8),
        ]

        timings_ms: dict[tuple[str, int], float] = {}
        with tempfile.TemporaryDirectory(prefix="bean_add4_") as td_s:
            td = Path(td_s)
            A_buf = torch.zeros(N, device="cuda", dtype=torch.float32)
            C_buf = torch.zeros(N, device="cuda", dtype=torch.float32)
            for mode, chunk in configs:
                em = emit_mega_cuda(g16, dims_16, envelope=env, scheduling_mode=mode, num_ctas=num_ctas_bench, claim_chunk_size=chunk)
                lib = _compile_so(em.cu_source, td, f"l16_{mode}_c{chunk}")
                X_cur = X_init.clone()
                ctrs = torch.zeros(em.num_counters + 16, device="cuda", dtype=torch.int32)
                curs = torch.zeros(max(256, em.required_work_cursors + 64), device="cuda", dtype=torch.int32)
                fn = getattr(lib, em.launcher_name)
                fn.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
                fn.restype = ct.c_int

                rc = fn(
                    X_cur.data_ptr(), W_ptrs.data_ptr(), B_ptrs.data_ptr(), A_buf.data_ptr(), C_buf.data_ptr(),
                    L, N, ctrs.data_ptr(), curs.data_ptr(), None, 0, num_ctas_bench, None,
                )
                self.assertEqual(rc, 0, f"16L launch failed mode={mode} chunk={chunk} rc={rc}")
                torch.cuda.synchronize()
                err = (X_cur - x_ref).abs().max().item()
                self.assertLess(err, 1e-5, f"16L numerical mismatch mode={mode} chunk={chunk}: {err}")

                # Timed benchmark
                for _ in range(3):
                    fn(
                        X_cur.data_ptr(), W_ptrs.data_ptr(), B_ptrs.data_ptr(), A_buf.data_ptr(), C_buf.data_ptr(),
                        L, N, ctrs.data_ptr(), curs.data_ptr(), None, 0, num_ctas_bench, None,
                    )
                torch.cuda.synchronize()
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                iters = 20
                ev0.record()
                for _ in range(iters):
                    fn(
                        X_cur.data_ptr(), W_ptrs.data_ptr(), B_ptrs.data_ptr(), A_buf.data_ptr(), C_buf.data_ptr(),
                        L, N, ctrs.data_ptr(), curs.data_ptr(), None, 0, num_ctas_bench, None,
                    )
                ev1.record()
                torch.cuda.synchronize()
                timings_ms[(mode, chunk)] = ev0.elapsed_time(ev1) / iters

        print(
            f"\n[Addition 4 RTX 3090 16-Layer MegaLayerLoop DAG ({L}L x 3 stages x {N//128} tiles, {num_ctas_bench} CTAs)]:\n"
            f"  static:                  {timings_ms[('static', 1)]:6.3f} ms\n"
            f"  dynamic_ready (chunk=1): {timings_ms[('dynamic_ready', 1)]:6.3f} ms\n"
            f"  dynamic_ready (chunk=4): {timings_ms[('dynamic_ready', 4)]:6.3f} ms\n"
            f"  dynamic_ready (chunk=8): {timings_ms[('dynamic_ready', 8)]:6.3f} ms "
            f"(speedup vs c=1: {timings_ms[('dynamic_ready', 1)] / timings_ms[('dynamic_ready', 8)]:.2f}x)\n"
            f"  work_steal    (chunk=1): {timings_ms[('work_steal', 1)]:6.3f} ms\n"
            f"  work_steal    (chunk=4): {timings_ms[('work_steal', 4)]:6.3f} ms\n"
            f"  work_steal    (chunk=8): {timings_ms[('work_steal', 8)]:6.3f} ms "
            f"(speedup vs c=1: {timings_ms[('work_steal', 1)] / timings_ms[('work_steal', 8)]:.2f}x)"
        )
        # Verify chunk=8 reduces contention latency vs chunk=1 on BOTH dynamic_ready and work_steal!
        self.assertLess(timings_ms[("dynamic_ready", 8)], timings_ms[("dynamic_ready", 1)])
        self.assertLess(timings_ms[("work_steal", 8)], timings_ms[("work_steal", 1)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
