"""Bean v0.4 P1-10 (Megakernel-Native Split-K) & P1-12 (Cross-GEMM Tile-Local SMEM Handoff) Suite.

Part A — P1-10: Megakernel-Native Deterministic Split-K (`bean_mega_splitk.py`):
  - Automatic detection via `sched_overrides` and `sched_q` for `split_k in {2, 4, 8}` with
    `split_k_mode in ("workspace", "deterministic")` (preserving `split_k_mode="atomic"` untouched).
  - First-class 2-stage deterministic expansion (`<nid>__splitk_partial` -> `<nid>__splitk_reduce`):
      * FP32 & BF16 GEMM (including fused bias + GELU epilogue, proving nonlinear epilogue
        runs strictly AFTER full K reduction, NEVER per-split!),
      * Batched 3D GEMM (`[B, SPLIT_K, M, N]` FP32 workspace),
      * `dW` training GEMMs (both trailing-dim `contract` and non-trailing `tile_fold`),
      * Transposed contractions (`Y[n, m] := contract(A[m, :], B[n, :]^T)`) and non-divisible `K`,
      * `MegaLayerLoop` membership preservation,
      * Workspace scratch arena reuse via `plan_megakernel_memory` (multiple Split-K GEMMs
        sharing identical arena offsets with verified lifetime disjointness),
      * All scheduling modes: `static`, `dynamic_ready`, `work_steal`,
      * Full Lean 4 `verify_mega_end_to_end_strict` PASS (`strict_complete=True`, `0 B` spills),
      * Physical RTX 3090 numerical accuracy vs PyTorch, bit-exact repeatability across runs,
        and `compute-sanitizer --tool memcheck/racecheck/synccheck` (0 errors/hazards).

Part B — P1-12: Cross-GEMM Tile-Local SMEM Handoff:
  - (a) GEMM -> bias/GELU activation epilogue (compact 2D strided SMEM packing, `512 B` slice),
  - (b) Dual-GEMM (Gate + Up) -> SwiGLU (two pairwise-disjoint compact 2D slices, BOTH elided),
  - (c) GEMM -> residual add (compact 2D strided SMEM packing, `nullptr` GMEM elision),
  - (d) RMSNorm -> QKV projection -> RoPE (row-block SMEM handoff, multi-consumer fan-out) AND
        per-head Q_proj -> RoPE -> GQA Attention (3-stage chain with BOTH `Q_raw` & `Q_rope` elided!),
  - Fail-safe automatic GMEM fallback with explicit `fallback_reason` recorded in
    `tile_local_handoff_plan` on: tight SMEM budget (`exceeds_max_smem_bytes`), grid mismatch
    (`grid_mismatch`), non-local reverse/transpose consumer (`non_local_footprint`), and
    incompatible buffer layout (`incompatible_buffer_layout`),
  - Full Lean 4 `verify_mega_end_to_end_strict` PASS (`strict_complete=True`, `0 B` spills),
  - Physical RTX 3090 accuracy with `nullptr` passed for SMEM-elided buffers + Compute Sanitizer
    (`memcheck`, `racecheck`, `synccheck`) 0 errors/hazards!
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
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]

from bean_ast import parse_bean_source
from bean_mega_emit import emit_mega_cuda
from bean_mega_ir import (
    BufferBinding,
    MegaBuffer,
    MegaEdge,
    MegaGraph,
    MegaLayerLoop,
    MegaNode,
)
from bean_mega_plan import plan_megakernel_memory
from bean_mega_splitk import detect_node_split_k, expand_mega_split_k
from bean_mega_verify import verify_mega_end_to_end_strict
from bean_sched import MegaEnvelope, derive_schedule_schema
from bean_typecheck import typecheck_program
from mega_llama_decode import (
    GQA_DECODE_ATTN_BEAN,
    LINEAR_BEAN,
    RMSNORM_BEAN,
    ROPE_APPLY_BEAN,
    SWIGLU_ELEM_BEAN,
)


def _has_nvcc() -> bool:
    return shutil.which("nvcc") is not None


def _has_rtx3090() -> bool:
    if not _has_nvcc():
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        cap = torch.cuda.get_device_capability(0)
        return (cap[0] * 10 + cap[1]) >= 80
    except Exception:
        return False


def _compile_so(cu_src: str, td: Path, stem: str, arch: str = "sm_86") -> ct.CDLL:
    cu_p = td / f"{stem}.cu"
    so_p = td / f"{stem}.so"
    cu_p.write_text(cu_src, encoding="utf-8")
    subprocess.run(
        [
            "nvcc", "-std=c++17", "-O3", f"-arch={arch}",
            "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return ct.CDLL(str(so_p))


def _run_compute_sanitizer_suite(
    exe_bin: Path,
    tools: tuple[str, ...] = ("memcheck", "racecheck", "synccheck"),
) -> dict[str, str]:
    san = shutil.which("compute-sanitizer")
    if san is None:
        return {}
    outputs: dict[str, str] = {}
    for tool in tools:
        pr = subprocess.run(
            [san, "--tool", tool, "--error-exitcode", "99", str(exe_bin)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        out = (pr.stdout or "") + "\n" + (pr.stderr or "")
        outputs[tool] = out
        if pr.returncode != 0:
            raise AssertionError(f"compute-sanitizer --tool {tool} failed (rc={pr.returncode}):\n{out}")
        if tool == "racecheck":
            if "0 hazards" not in out and "0 errors" not in out:
                raise AssertionError(f"compute-sanitizer --tool racecheck reported hazards:\n{out}")
        else:
            if "0 errors" not in out:
                raise AssertionError(f"compute-sanitizer --tool {tool} reported errors:\n{out}")
    return outputs


# ============================================================================
# Bean Mathematical Specifications
# ============================================================================

GEMM_F32_SRC = """
bean gemm_f32(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[m, :], B[n, :]^T)
    }
  }
}
"""

GEMM_BIAS_GELU_BF16_SRC = """
bean gemm_bias_gelu_bf16(A: bf16[M, K], B: bf16[N, K], Bias: f32[N]) -> (C: bf16[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let x = contract(A[m, :], B[n, :]^T) + Bias[n]
      C[m, n] := 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
    }
  }
}
"""

GEMM_BIAS_GELU_F32_SRC = """
bean gemm_bias_gelu_f32(A: f32[M, K], B: f32[N, K], Bias: f32[N]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let x = contract(A[m, :], B[n, :]^T) + Bias[n]
      C[m, n] := 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
    }
  }
}
"""

BATCHED_GEMM_3D_SRC = """
bean batched_gemm_3d(A: f32[B, M, K], W: f32[B, N, K], Bias: f32[N]) -> (Y: f32[B, M, N]) {
  par b in 0..B {
    par m in 0..M {
      par n in 0..N {
        let z = contract(A[b, m, :], W[b, n, :]^T) + Bias[n]
        Y[b, m, n] := z / (1.0 + exp(-z))
      }
    }
  }
}
"""

DW_TRAIN_TILEFOLD_SRC = """
bean dw_train_tf(dY: f32[T, N], X: f32[T, K]) -> (dW: f32[N, K]) {
  par n in 0..N {
    par k in 0..K {
      let acc = tile_fold t in 0..T using Sum { dY[t, n] * X[t, k] }
      dW[n, k] := acc
    }
  }
}
"""

TRANSPOSED_GEMM_SRC = """
bean gemm_transposed_out(A: f32[M, K], B: f32[N, K]) -> (C: f32[N, M]) {
  par m in 0..M {
    par n in 0..N {
      C[n, m] := contract(A[m, :], B[n, :]^T)
    }
  }
}
"""

BIAS_GELU_EPI_SRC = """
bean bias_gelu_epi(X: f32[M, N], Bias: f32[N]) -> (Y: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      let x = X[m, n] + Bias[n]
      Y[m, n] := 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
    }
  }
}
"""

RESID_ADD_2D_SRC = """
bean resid_add_2d(X: f32[M, N], R: f32[M, N]) -> (Y: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      Y[m, n] := X[m, n] + R[m, n]
    }
  }
}
"""

REVERSE_2D_CONSUMER_SRC = """
bean reverse_2d_cons(X: f32[M, N]) -> (Y: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      Y[m, n] := X[m, clamp_idx(N - 1 - n, N)]
    }
  }
}
"""

ROW_QKV_PROJ_SRC = """
bean row_qkv_proj(X: f32[B, D], W: f32[D, D]) -> (Y: f32[B, D]) {
  par b in 0..B {
    let z = tile_fold d in 0..D using Sum { X[b, d] * 0.0 }
    par n in 0..D {
      Y[b, n] := contract(X[b, :], W[n, :]^T) + z
    }
  }
}
"""

ROW_ROPE_SRC = """
bean row_rope(X: f32[B, D], Cos: f32[MAX_S, D], Sin: f32[MAX_S, D], pos: i32) -> (Y: f32[B, D]) {
  par b in 0..B {
    let z = tile_fold d in 0..D using Sum { X[b, d] * 0.0 }
    par d in 0..D {
      let half = floordiv(D, 2)
      let partner = mask(d < half, d + half, d - half)
      let sgn = mask(d < half, -1.0, 1.0)
      let p = clamp_idx(pos, MAX_S)
      Y[b, d] := X[b, d] * Cos[p, d] + sgn * X[b, clamp_idx(partner, D)] * Sin[p, d] + z
    }
  }
}
"""

Q_HEAD_PROJ_SRC = """
bean q_head_proj(X: f32[B, D], Wq: f32[HQ, HD, D]) -> (Q: f32[B, HQ, HD]) {
  par b in 0..B {
    par h in 0..HQ {
      let z = tile_fold d in 0..D using Sum { X[b, d] * 0.0 }
      par hd in 0..HD {
        Q[b, h, hd] := contract(X[b, :], Wq[h, hd, :]^T) + z
      }
    }
  }
}
"""


# ============================================================================
# Graph Builders
# ============================================================================

def _make_splitk_gemm_graph(
    *,
    name: str,
    dtype: str,
    split_k: int,
    split_k_mode: str = "workspace",
    with_bias_gelu: bool = True,
) -> MegaGraph:
    if with_bias_gelu:
        src = GEMM_BIAS_GELU_BF16_SRC if dtype == "bf16" else GEMM_BIAS_GELU_F32_SRC
        op_nm = "gemm_bias_gelu_bf16" if dtype == "bf16" else "gemm_bias_gelu_f32"
        bufs = [
            MegaBuffer("A", dtype, ("M", "K"), kind="input"),
            MegaBuffer("B", dtype, ("N", "K"), kind="weight"),
            MegaBuffer("Bias", "f32", ("N",), kind="weight"),
            MegaBuffer("C", dtype, ("M", "N"), kind="output"),
        ]
        in_b = {"A": BufferBinding("A"), "B": BufferBinding("B"), "Bias": BufferBinding("Bias")}
    else:
        src = GEMM_F32_SRC
        op_nm = "gemm_f32"
        bufs = [
            MegaBuffer("A", dtype, ("M", "K"), kind="input"),
            MegaBuffer("B", dtype, ("N", "K"), kind="weight"),
            MegaBuffer("C", dtype, ("M", "N"), kind="output"),
        ]
        in_b = {"A": BufferBinding("A"), "B": BufferBinding("B")}

    dmap = {} if (with_bias_gelu or dtype == "f32") else {"A": dtype, "B": dtype, "C": dtype}
    nodes = [
        MegaNode(
            "n_gemm", op_nm, bean_source=src, dtype_map=dmap,
            input_bindings=in_b,
            output_bindings={"C": BufferBinding("C", 1)},
            dim_bindings={"M": "M", "K": "K", "N": "N"},
            sched_overrides={"c0.split_k": split_k, "c0.split_k_mode": split_k_mode},
            grid_dims=("auto", "auto", "auto"),
        ),
    ]
    g = MegaGraph(name=name, buffers=bufs, nodes=nodes, edges=[], dim_args=("M", "K", "N"))
    g.validate()
    return g


def _make_two_stage_splitk_arena_graph(name: str = "sk4_two_stage_arena", split_k: int = 4) -> MegaGraph:
    """Two consecutive Split-K GEMMs whose FP32 workspaces MUST reuse the same scratch arena offset!"""
    bufs = [
        MegaBuffer("X", "f32", ("M", "K"), kind="input"),
        MegaBuffer("W1", "f32", ("K", "K"), kind="weight"),
        MegaBuffer("Mid", "f32", ("M", "K"), kind="scratch", owner="megakernel"),
        MegaBuffer("W2", "f32", ("N", "K"), kind="weight"),
        MegaBuffer("Y", "f32", ("M", "N"), kind="output"),
    ]
    nodes = [
        MegaNode(
            "n_g1", "gemm_f32", bean_source=GEMM_F32_SRC,
            input_bindings={"A": BufferBinding("X"), "B": BufferBinding("W1")},
            output_bindings={"C": BufferBinding("Mid", 1)},
            dim_bindings={"M": "M", "K": "K", "N": "K"},
            sched_overrides={"c0.split_k": split_k, "c0.split_k_mode": "workspace"},
            grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_g2", "gemm_f32", bean_source=GEMM_F32_SRC,
            input_bindings={"A": BufferBinding("Mid", 1), "B": BufferBinding("W2")},
            output_bindings={"C": BufferBinding("Y", 1)},
            dim_bindings={"M": "M", "K": "K", "N": "N"},
            sched_overrides={"c0.split_k": split_k, "c0.split_k_mode": "deterministic"},
            grid_dims=("auto", "auto", "auto"),
        ),
    ]
    edges = [MegaEdge("e_12", "n_g1", "n_g2", "tile_dep", "Mid", 1)]
    g = MegaGraph(name=name, buffers=bufs, nodes=nodes, edges=edges, dim_args=("M", "K", "N"))
    g.validate()
    return g


def _make_dual_gemm_swiglu_graph(name: str = "dual_gemm_swiglu", handoff_mode: str = "auto") -> MegaGraph:
    bufs = [
        MegaBuffer("X", "f32", ("B", "D"), kind="input"),
        MegaBuffer("Wg", "f32", ("I", "D"), kind="weight"),
        MegaBuffer("Wu", "f32", ("I", "D"), kind="weight"),
        MegaBuffer("Gate", "f32", ("B", "I"), kind="scratch", owner="megakernel"),
        MegaBuffer("Up", "f32", ("B", "I"), kind="scratch", owner="megakernel"),
        MegaBuffer("Out", "f32", ("B", "I"), kind="output"),
    ]
    nodes = [
        MegaNode(
            "n_gate", "llama_linear", bean_source=LINEAR_BEAN,
            input_bindings={"X": BufferBinding("X"), "W": BufferBinding("Wg")},
            output_bindings={"Y": BufferBinding("Gate", 1)},
            dim_bindings={"B": "B", "K": "D", "N": "I"},
            grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_up", "llama_linear", bean_source=LINEAR_BEAN,
            input_bindings={"X": BufferBinding("X"), "W": BufferBinding("Wu")},
            output_bindings={"Y": BufferBinding("Up", 1)},
            dim_bindings={"B": "B", "K": "D", "N": "I"},
            grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_sw", "llama_swiglu_mul", bean_source=SWIGLU_ELEM_BEAN,
            input_bindings={"Gate": BufferBinding("Gate", 1), "Up": BufferBinding("Up", 1)},
            output_bindings={"Out": BufferBinding("Out", 1)},
            dim_bindings={"B": "B", "I": "I"},
            grid_dims=("auto", "auto", "auto"),
        ),
    ]
    edges = [
        MegaEdge("e_gs", "n_gate", "n_sw", "tile_local", "Gate", 1, handoff_mode=handoff_mode),
        MegaEdge("e_us", "n_up", "n_sw", "tile_local", "Up", 1, handoff_mode=handoff_mode),
    ]
    g = MegaGraph(name=name, buffers=bufs, nodes=nodes, edges=edges, dim_args=("B", "D", "I"))
    g.validate()
    return g


def _make_gemm_epi_graph(name: str = "gemm_bias_gelu_handoff", mid_layout: str = "row_major") -> MegaGraph:
    bufs = [
        MegaBuffer("X", "f32", ("M", "K"), kind="input"),
        MegaBuffer("W", "f32", ("N", "K"), kind="weight"),
        MegaBuffer("Bias", "f32", ("N",), kind="weight"),
        MegaBuffer("Mid", "f32", ("M", "N"), kind="scratch", layout=mid_layout, owner="megakernel"),
        MegaBuffer("Y", "f32", ("M", "N"), kind="output"),
    ]
    nodes = [
        MegaNode(
            "n_gemm", "gemm_f32", bean_source=GEMM_F32_SRC,
            input_bindings={"A": BufferBinding("X"), "B": BufferBinding("W")},
            output_bindings={"C": BufferBinding("Mid", 1)},
            dim_bindings={"M": "M", "K": "K", "N": "N"},
            grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_epi", "bias_gelu_epi", bean_source=BIAS_GELU_EPI_SRC,
            input_bindings={"X": BufferBinding("Mid", 1), "Bias": BufferBinding("Bias")},
            output_bindings={"Y": BufferBinding("Y", 1)},
            dim_bindings={"M": "M", "N": "N"},
            grid_dims=("auto", "auto", "auto"),
        ),
    ]
    edges = [MegaEdge("e_ge", "n_gemm", "n_epi", "tile_local", "Mid", 1)]
    g = MegaGraph(name=name, buffers=bufs, nodes=nodes, edges=edges, dim_args=("M", "K", "N"))
    g.validate()
    return g


def _make_gemm_resid_graph(name: str = "gemm_resid_handoff") -> MegaGraph:
    bufs = [
        MegaBuffer("X", "f32", ("M", "K"), kind="input"),
        MegaBuffer("W", "f32", ("N", "K"), kind="weight"),
        MegaBuffer("R", "f32", ("M", "N"), kind="input"),
        MegaBuffer("Mid", "f32", ("M", "N"), kind="scratch", owner="megakernel"),
        MegaBuffer("Y", "f32", ("M", "N"), kind="output"),
    ]
    nodes = [
        MegaNode(
            "n_gemm", "gemm_f32", bean_source=GEMM_F32_SRC,
            input_bindings={"A": BufferBinding("X"), "B": BufferBinding("W")},
            output_bindings={"C": BufferBinding("Mid", 1)},
            dim_bindings={"M": "M", "K": "K", "N": "N"},
            grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_res", "resid_add_2d", bean_source=RESID_ADD_2D_SRC,
            input_bindings={"X": BufferBinding("Mid", 1), "R": BufferBinding("R")},
            output_bindings={"Y": BufferBinding("Y", 1)},
            dim_bindings={"M": "M", "N": "N"},
            grid_dims=("auto", "auto", "auto"),
        ),
    ]
    edges = [MegaEdge("e_gr", "n_gemm", "n_res", "tile_local", "Mid", 1)]
    g = MegaGraph(name=name, buffers=bufs, nodes=nodes, edges=edges, dim_args=("M", "K", "N"))
    g.validate()
    return g


def _make_rmsnorm_qkv_rope_graph(name: str = "rmsnorm_qkv_rope_smem") -> MegaGraph:
    """RMSNorm -> multi-consumer {Q_proj, K_proj} -> RoPE(Q_raw) all in ONE row-block fusion group!"""
    bufs = [
        MegaBuffer("X", "f32", ("B", "D"), kind="input"),
        MegaBuffer("W_rms", "f32", ("D",), kind="weight"),
        MegaBuffer("X_norm", "f32", ("B", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("Wq", "f32", ("D", "D"), kind="weight"),
        MegaBuffer("Wk", "f32", ("D", "D"), kind="weight"),
        MegaBuffer("Q_raw", "f32", ("B", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("Cos", "f32", ("MAX_S", "D"), kind="input"),
        MegaBuffer("Sin", "f32", ("MAX_S", "D"), kind="input"),
        MegaBuffer("Q_rope", "f32", ("B", "D"), kind="output"),
        MegaBuffer("K_out", "f32", ("B", "D"), kind="output"),
    ]
    nodes = [
        MegaNode(
            "n_rms", "llama_rmsnorm", bean_source=RMSNORM_BEAN,
            input_bindings={"X": BufferBinding("X"), "W": BufferBinding("W_rms")},
            output_bindings={"Y": BufferBinding("X_norm", 1)},
            dim_bindings={"B": "B", "D": "D"},
            grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_q", "row_qkv_proj", bean_source=ROW_QKV_PROJ_SRC,
            input_bindings={"X": BufferBinding("X_norm", 1), "W": BufferBinding("Wq")},
            output_bindings={"Y": BufferBinding("Q_raw", 1)},
            dim_bindings={"B": "B", "D": "D"},
            grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_k", "row_qkv_proj", bean_source=ROW_QKV_PROJ_SRC,
            input_bindings={"X": BufferBinding("X_norm", 1), "W": BufferBinding("Wk")},
            output_bindings={"Y": BufferBinding("K_out", 1)},
            dim_bindings={"B": "B", "D": "D"},
            grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_rope", "row_rope", bean_source=ROW_ROPE_SRC,
            input_bindings={"X": BufferBinding("Q_raw", 1), "Cos": BufferBinding("Cos"), "Sin": BufferBinding("Sin")},
            output_bindings={"Y": BufferBinding("Q_rope", 1)},
            scalar_bindings={"pos": "POS"},
            dim_bindings={"B": "B", "D": "D", "MAX_S": "MAX_S"},
            grid_dims=("auto", "auto", "auto"),
        ),
    ]
    edges = [
        MegaEdge("e_rq", "n_rms", "n_q", "tile_local", "X_norm", 1),
        MegaEdge("e_rk", "n_rms", "n_k", "tile_local", "X_norm", 1),
        MegaEdge("e_qrope", "n_q", "n_rope", "tile_local", "Q_raw", 1),
    ]
    g = MegaGraph(name=name, buffers=bufs, nodes=nodes, edges=edges, dim_args=("B", "D", "MAX_S", "POS"))
    g.validate()
    return g


def _make_qkv_rope_attn_graph(name: str = "q_rope_attn_smem") -> MegaGraph:
    """Per-head Q_proj -> RoPE -> GQA Decode Attention with BOTH Q_raw & Q_rope elided into SMEM!"""
    bufs = [
        MegaBuffer("X", "f32", ("B", "D"), kind="input"),
        MegaBuffer("Wq", "f32", ("HQ", "HD", "D"), kind="weight"),
        MegaBuffer("Q_raw", "f32", ("B", "HQ", "HD"), kind="scratch", owner="megakernel"),
        MegaBuffer("Cos", "f32", ("MAX_S", "HD"), kind="input"),
        MegaBuffer("Sin", "f32", ("MAX_S", "HD"), kind="input"),
        MegaBuffer("Q_rope", "f32", ("B", "HQ", "HD"), kind="scratch", owner="megakernel"),
        MegaBuffer("K_cache", "f32", ("B", "MAX_S", "HKV", "HD"), kind="kv_cache"),
        MegaBuffer("V_cache", "f32", ("B", "MAX_S", "HKV", "HD"), kind="kv_cache"),
        MegaBuffer("O", "f32", ("B", "HQ", "HD"), kind="output"),
    ]
    nodes = [
        MegaNode(
            "n_q", "q_head_proj", bean_source=Q_HEAD_PROJ_SRC,
            input_bindings={"X": BufferBinding("X"), "Wq": BufferBinding("Wq")},
            output_bindings={"Q": BufferBinding("Q_raw", 1)},
            dim_bindings={"B": "B", "D": "D", "HQ": "HQ", "HD": "HD"},
            grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_rope", "llama_rope", bean_source=ROPE_APPLY_BEAN,
            input_bindings={"X": BufferBinding("Q_raw", 1), "Cos": BufferBinding("Cos"), "Sin": BufferBinding("Sin")},
            output_bindings={"Y": BufferBinding("Q_rope", 1)},
            scalar_bindings={"pos": "POS"},
            dim_bindings={"B": "B", "H": "HQ", "HD": "HD", "MAX_S": "MAX_S"},
            grid_dims=("auto", "auto", "auto"),
        ),
        MegaNode(
            "n_attn", "llama_gqa_decode", bean_source=GQA_DECODE_ATTN_BEAN,
            input_bindings={"Q": BufferBinding("Q_rope", 1), "K_cache": BufferBinding("K_cache"), "V_cache": BufferBinding("V_cache")},
            output_bindings={"O": BufferBinding("O", 1)},
            scalar_bindings={"seq_len": "SEQ_LEN", "gqa_groups": "HQ / HKV", "inv_sqrt_hd": "1.0f / sqrtf((float)HD)"},
            dim_bindings={"B": "B", "HQ": "HQ", "HKV": "HKV", "HD": "HD", "MAX_S": "MAX_S"},
            grid_dims=("auto", "auto", "auto"),
        ),
    ]
    edges = [
        MegaEdge("e_qr", "n_q", "n_rope", "tile_local", "Q_raw", 1),
        MegaEdge("e_ra", "n_rope", "n_attn", "tile_local", "Q_rope", 1),
    ]
    g = MegaGraph(
        name=name, buffers=bufs, nodes=nodes, edges=edges,
        dim_args=("B", "D", "HQ", "HKV", "HD", "MAX_S", "POS", "SEQ_LEN"),
    )
    g.validate()
    return g


# ============================================================================
# Test Suite
# ============================================================================

class TestV04P1MegaSplitKAndHandoff(unittest.TestCase):
    # =========================================================================
    # P1-10 Test 1: Structural Expansion, Detection, Arena Reuse, LayerLoop, & Strict Lean
    # =========================================================================
    def test_p1_10_splitk_expansion_arena_reuse_layerloop_and_strict_verify(self) -> None:
        env = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=128, max_smem_bytes=49152)

        # 1a. Detection via BOTH sched_overrides AND sched_q (atomic mode stays unexpanded!)
        tp_bf16 = typecheck_program(parse_bean_source(GEMM_BIAS_GELU_BF16_SRC))
        sch = derive_schedule_schema(tp_bf16, target="cuda")
        sd = sch.unpack(sch.default_vector())
        sd["c0.split_k"] = 4
        sd["c0.split_k_mode"] = "workspace"
        q_sk4 = tuple(sch.pack(sd))
        n_q = MegaNode(
            "n_q", "gemm_bias_gelu_bf16", bean_source=GEMM_BIAS_GELU_BF16_SRC,
            input_bindings={"A": BufferBinding("A"), "B": BufferBinding("B"), "Bias": BufferBinding("Bias")},
            output_bindings={"C": BufferBinding("C", 1)},
            dim_bindings={"M": "M", "K": "K", "N": "N"},
            sched_q=q_sk4, grid_dims=("auto", "auto", "auto"),
        )
        self.assertEqual(detect_node_split_k(n_q), (4, "workspace"))

        g_atomic = _make_splitk_gemm_graph(name="sk4_atomic_noop", dtype="f32", split_k=4, split_k_mode="atomic", with_bias_gelu=False)
        g_atomic_exp = expand_mega_split_k(g_atomic, {"M": 32, "K": 128, "N": 32})
        self.assertEqual(len(g_atomic_exp.nodes), 1, "split_k_mode='atomic' must NOT be workspace-expanded")

        # 1b. Split-K=2, 4, 8 deterministic expansion + idempotence + strict Lean verification!
        for sk, dt, mode in [(2, "f32", "workspace"), (4, "bf16", "deterministic"), (8, "f32", "workspace")]:
            g = _make_splitk_gemm_graph(
                name=f"sk{sk}_{dt}", dtype=dt, split_k=sk, split_k_mode=mode, with_bias_gelu=True
            )
            dims = {"M": 32, "K": 128, "N": 32}
            g_exp, recs = expand_mega_split_k(g, dims, return_records=True)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0].split_k, sk)
            self.assertEqual(recs[0].partial_node_id, "n_gemm__splitk_partial")
            self.assertEqual(recs[0].reduce_node_id, "n_gemm__splitk_reduce")
            self.assertEqual(recs[0].partial_strategy, "reshaped_contract")
            # Idempotence: expanding again is a no-op!
            g_exp2, recs2 = expand_mega_split_k(g_exp, dims, return_records=True)
            self.assertEqual(len(recs2), 0)
            self.assertEqual(len(g_exp2.nodes), 2)
            # Zero atomicAdd in partial or reduce!
            em = emit_mega_cuda(g, dims, envelope=env, scheduling_mode="static", num_ctas=8)
            for op_nm, (_, km) in em.tile_modules.items():
                self.assertFalse(km.launch.uses_atomic, f"Tile {op_nm} unexpectedly used atomics")
            ver = verify_mega_end_to_end_strict(
                g, em.cu_source, dims, env, scheduling_mode="static", num_ctas=8,
                run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
            )
            self.assertTrue(ver.passed, f"SK={sk} ({dt}) failed strict verify: {ver.errors}")
            self.assertEqual(ver.strict_complete, _has_nvcc())
            self.assertTrue(ver.lean_verified and ver.axioms_clean)
            if _has_nvcc():
                self.assertEqual(ver.ptxas_report["total_device_spill_bytes"], 0)

        # 1c. Workspace arena reuse via plan_megakernel_memory across 2 sequential Split-K GEMMs!
        g_two = _make_two_stage_splitk_arena_graph(split_k=4)
        dims_two = {"M": 32, "K": 128, "N": 32}
        mem_plan = plan_megakernel_memory(g_two, dims_two, auto_expand_split_k=True)
        self.assertTrue(mem_plan.disjointness_verified)
        self.assertIn("__sk_ws_n_g1", mem_plan.assignments)
        self.assertIn("__sk_ws_n_g2", mem_plan.assignments)
        # Non-overlapping lifetimes in the DAG -> BOTH Split-K workspaces share arena memory!
        self.assertGreater(mem_plan.savings_bytes, 0, f"Expected arena reuse savings: {mem_plan.to_dict()}")
        self.assertLess(mem_plan.peak_arena_bytes, mem_plan.total_unaliased_bytes)
        g_two_planned = mem_plan.apply_to_graph(g_two)
        em_two = emit_mega_cuda(g_two_planned, dims_two, envelope=env, scheduling_mode="dynamic_ready", num_ctas=8)
        ver_two = verify_mega_end_to_end_strict(
            g_two_planned, em_two.cu_source, dims_two, env, scheduling_mode="dynamic_ready", num_ctas=8,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(ver_two.passed, f"2-stage arena-reused Split-K failed strict verify: {ver_two.errors}")

        # 1d. Batched 3D GEMM + dW tile_fold + Transposed GEMM + Non-divisible K + MegaLayerLoop!
        # Batched 3D GEMM
        g_b3d = MegaGraph(
            "sk4_batched3d",
            [
                MegaBuffer("A", "f32", ("B", "M", "K"), kind="input"),
                MegaBuffer("W", "f32", ("B", "N", "K"), kind="weight"),
                MegaBuffer("Bias", "f32", ("N",), kind="weight"),
                MegaBuffer("Y", "f32", ("B", "M", "N"), kind="output"),
            ],
            [
                MegaNode(
                    "n_b3d", "batched_gemm_3d", bean_source=BATCHED_GEMM_3D_SRC,
                    input_bindings={"A": BufferBinding("A"), "W": BufferBinding("W"), "Bias": BufferBinding("Bias")},
                    output_bindings={"Y": BufferBinding("Y", 1)},
                    dim_bindings={"B": "B", "M": "M", "K": "K", "N": "N"},
                    sched_overrides={"c0.split_k": 4, "c0.split_k_mode": "workspace"},
                    grid_dims=("auto", "auto", "auto"),
                ),
            ],
            [], dim_args=("B", "M", "K", "N"),
        )
        dims_b3d = {"B": 2, "M": 16, "K": 128, "N": 32}
        em_b3d = emit_mega_cuda(g_b3d, dims_b3d, envelope=env, scheduling_mode="work_steal", num_ctas=4)
        self.assertEqual(em_b3d.split_k_expansions["n_b3d"]["workspace_shape"], ["B", 4, "M", "N"])
        ver_b3d = verify_mega_end_to_end_strict(
            g_b3d, em_b3d.cu_source, dims_b3d, env, scheduling_mode="work_steal", num_ctas=4,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(ver_b3d.passed, f"Batched 3D Split-K failed strict verify: {ver_b3d.errors}")

        # Non-trailing dW training GEMM (tile_fold) with odd non-divisible T=75, SK=4
        g_dw = MegaGraph(
            "sk4_dw_tf",
            [
                MegaBuffer("dY", "f32", ("T", "N"), kind="input"),
                MegaBuffer("X", "f32", ("T", "K"), kind="input"),
                MegaBuffer("dW", "f32", ("N", "K"), kind="output"),
            ],
            [
                MegaNode(
                    "n_dw", "dw_train_tf", bean_source=DW_TRAIN_TILEFOLD_SRC,
                    input_bindings={"dY": BufferBinding("dY"), "X": BufferBinding("X")},
                    output_bindings={"dW": BufferBinding("dW", 1)},
                    dim_bindings={"T": "T", "N": "N", "K": "K"},
                    sched_overrides={"split_k": 4, "split_k_mode": "deterministic"},
                    grid_dims=("auto", "auto", "auto"),
                ),
            ],
            [], dim_args=("T", "N", "K"),
        )
        dims_dw = {"T": 75, "N": 16, "K": 16}
        em_dw = emit_mega_cuda(g_dw, dims_dw, envelope=env, scheduling_mode="static", num_ctas=8)
        self.assertEqual(em_dw.split_k_expansions["n_dw"]["partial_strategy"], "tile_fold_sum")
        ver_dw = verify_mega_end_to_end_strict(
            g_dw, em_dw.cu_source, dims_dw, env, scheduling_mode="static", num_ctas=8,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(ver_dw.passed, f"dW tile_fold Split-K failed strict verify: {ver_dw.errors}")

        # Transposed output GEMM + MegaLayerLoop membership preservation!
        g_lp = MegaGraph(
            "sk2_layer_loop",
            [
                MegaBuffer("H", "f32", ("M", "K"), kind="activation", owner="caller"),
                MegaBuffer("W", "f32", ("K", "K"), kind="weight", owner="layer_array", is_layer_array=True),
                MegaBuffer("H_tmp", "f32", ("M", "K"), kind="scratch", owner="megakernel"),
            ],
            [
                MegaNode(
                    "n_lp_gemm", "gemm_f32", bean_source=GEMM_F32_SRC,
                    input_bindings={"A": BufferBinding("H", 0), "B": BufferBinding("W", 0)},
                    output_bindings={"C": BufferBinding("H_tmp", 1)},
                    dim_bindings={"M": "M", "K": "K", "N": "K"},
                    sched_overrides={"c0.split_k": 2, "c0.split_k_mode": "workspace"},
                    grid_dims=("auto", "auto", "auto"),
                    layer_scoped=True,
                ),
            ],
            [],
            dim_args=("M", "K", "NUM_LAYERS"),
            layer_loops=[
                MegaLayerLoop(
                    loop_id="layers",
                    num_layers_dim="NUM_LAYERS",
                    body_node_ids=("n_lp_gemm",),
                    layer_weight_buffers=("W",),
                    carried_in_buffer="H",
                    carried_out_buffer="H_tmp",
                )
            ],
        )
        g_lp_exp = expand_mega_split_k(g_lp, {"M": 16, "K": 64, "NUM_LAYERS": 2})
        self.assertEqual(
            g_lp_exp.layer_loops[0].body_node_ids,
            ("n_lp_gemm__splitk_partial", "n_lp_gemm__splitk_reduce"),
        )
        self.assertTrue(all(n.layer_scoped for n in g_lp_exp.nodes))

    # =========================================================================
    # P1-10 Test 2: RTX 3090 Accuracy, Post-Reduction Epilogue Proof, Determinism,
    #               Scheduling Modes (`static`/`dynamic_ready`/`work_steal`) & Sanitizers
    # =========================================================================
    def test_p1_10_rtx3090_accuracy_determinism_modes_and_sanitizers(self) -> None:
        if not _has_rtx3090():
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required")
        import torch
        import torch.nn.functional as F

        env = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=128, max_smem_bytes=49152)
        torch.manual_seed(42)

        with tempfile.TemporaryDirectory(prefix="bean_p1_10_gpu_") as td:
            td_p = Path(td)

            # 2a. BF16 GEMM + Bias + GELU across SK={2,4,8} and scheduling modes {static, dynamic_ready, work_steal}
            M, K, N = 48, 256, 64
            dims = {"M": M, "K": K, "N": N}
            A_bf = (torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25)
            B_bf = (torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.25)
            Bias = torch.randn(N, device="cuda", dtype=torch.float32) * 0.5 + 1.25  # large non-zero bias proves epilogue runs ONCE after reduction!
            ref_bf = F.gelu(A_bf.float() @ B_bf.float().T + Bias, approximate="tanh").to(torch.bfloat16)
            # Counterfactual wrong result if bias+GELU ran per-split and summed:
            wrong_per_split = sum(
                F.gelu(A_bf[:, s * (K // 4) : (s + 1) * (K // 4)].float() @ B_bf[:, s * (K // 4) : (s + 1) * (K // 4)].float().T + Bias, approximate="tanh")
                for s in range(4)
            )
            self.assertGreater((ref_bf.float() - wrong_per_split).abs().max().item(), 2.0)

            san_cu_for_sk = None
            for sk, sched_mode in [(2, "static"), (4, "dynamic_ready"), (8, "work_steal")]:
                g = _make_splitk_gemm_graph(
                    name=f"sk{sk}_{sched_mode}", dtype="bf16", split_k=sk, split_k_mode="workspace", with_bias_gelu=True
                )
                em = emit_mega_cuda(g, dims, envelope=env, scheduling_mode=sched_mode, num_ctas=8)
                if sk == 4:
                    san_cu_for_sk = em
                lib = _compile_so(em.cu_source, td_p, f"sk{sk}_{sched_mode}")
                fn = getattr(lib, em.launcher_name)
                n_buf = len(em.abi_buffer_order)
                fn.argtypes = [ct.c_void_p] * n_buf + [ct.c_int] * 3 + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
                fn.restype = ct.c_int

                ws_buf_name = em.split_k_expansions["n_gemm"]["workspace_buffer"]
                ws = torch.zeros(sk, M, N, device="cuda", dtype=torch.float32)
                ctrs = torch.zeros(max(32, em.num_counters + 4), device="cuda", dtype=torch.int32)
                curs = torch.zeros(max(64, em.required_work_cursors + 16), device="cuda", dtype=torch.int32)

                outs = []
                for _run in range(3):
                    C_out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
                    ptrs = {
                        "A": A_bf.data_ptr(), "B": B_bf.data_ptr(), "Bias": Bias.data_ptr(),
                        "C": C_out.data_ptr(), ws_buf_name: ws.data_ptr(),
                    }
                    args = [ptrs[b] for b in em.abi_buffer_order] + [M, K, N, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 8, 0]
                    self.assertEqual(fn(*args), 0)
                    torch.cuda.synchronize()
                    outs.append(C_out.clone())

                # Bit-exact repeatability across runs (proving determinism!)
                self.assertTrue(torch.equal(outs[0], outs[1]), f"SK={sk} ({sched_mode}) not bit-exact between run 0 & 1")
                self.assertTrue(torch.equal(outs[0], outs[2]), f"SK={sk} ({sched_mode}) not bit-exact between run 0 & 2")
                # Numerical accuracy against PyTorch reference (epilogue applied AFTER reduction!)
                max_err = (outs[0].float() - ref_bf.float()).abs().max().item()
                self.assertLess(max_err, 5e-2, f"SK={sk} ({sched_mode}) max_err={max_err}")

            # 2b. 2-Stage Split-K with plan_megakernel_memory Arena Reuse on RTX 3090!
            M2, K2, N2 = 32, 128, 48
            dims2 = {"M": M2, "K": K2, "N": N2}
            g_two = _make_two_stage_splitk_arena_graph(name="sk4_arena_gpu", split_k=4)
            plan2 = plan_megakernel_memory(g_two, dims2, auto_expand_split_k=True)
            g_two_p = plan2.apply_to_graph(g_two)
            em2 = emit_mega_cuda(g_two_p, dims2, envelope=env, scheduling_mode="static", num_ctas=8)
            lib2 = _compile_so(em2.cu_source, td_p, "sk4_arena_gpu")
            fn2 = getattr(lib2, em2.launcher_name)
            fn2.argtypes = [ct.c_void_p] * len(em2.abi_buffer_order) + [ct.c_int] * 3 + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
            fn2.restype = ct.c_int

            X2 = torch.randn(M2, K2, device="cuda", dtype=torch.float32) * 0.2
            W1 = torch.randn(K2, K2, device="cuda", dtype=torch.float32) * 0.2
            W2 = torch.randn(N2, K2, device="cuda", dtype=torch.float32) * 0.2
            Y2 = torch.zeros(M2, N2, device="cuda", dtype=torch.float32)
            arena = torch.zeros(plan2.peak_arena_bytes, device="cuda", dtype=torch.uint8)
            ctrs2 = torch.zeros(64, device="cuda", dtype=torch.int32)
            curs2 = torch.zeros(64, device="cuda", dtype=torch.int32)
            ptrs2 = {
                "X": X2.data_ptr(), "W1": W1.data_ptr(), "W2": W2.data_ptr(),
                "Y": Y2.data_ptr(), plan2.arena_name: arena.data_ptr(),
            }
            args2 = [ptrs2[b] for b in em2.abi_buffer_order] + [M2, K2, N2, ctrs2.data_ptr(), curs2.data_ptr(), 0, 0, 8, 0]
            self.assertEqual(fn2(*args2), 0)
            torch.cuda.synchronize()
            ref2 = (X2 @ W1.T) @ W2.T
            self.assertLess((Y2 - ref2).abs().max().item(), 1e-4)

            # 2c. Batched 3D GEMM + dW training GEMM + Transposed GEMM + Non-divisible K on RTX 3090!
            # Batched 3D
            Bb, Mb, Kb, Nb = 2, 24, 128, 32
            g_b3d = MegaGraph(
                "sk4_b3d_gpu",
                [
                    MegaBuffer("A", "f32", ("B", "M", "K"), kind="input"),
                    MegaBuffer("W", "f32", ("B", "N", "K"), kind="weight"),
                    MegaBuffer("Bias", "f32", ("N",), kind="weight"),
                    MegaBuffer("Y", "f32", ("B", "M", "N"), kind="output"),
                ],
                [
                    MegaNode(
                        "n_b3d", "batched_gemm_3d", bean_source=BATCHED_GEMM_3D_SRC,
                        input_bindings={"A": BufferBinding("A"), "W": BufferBinding("W"), "Bias": BufferBinding("Bias")},
                        output_bindings={"Y": BufferBinding("Y", 1)},
                        dim_bindings={"B": "B", "M": "M", "K": "K", "N": "N"},
                        sched_overrides={"c0.split_k": 4, "c0.split_k_mode": "workspace"},
                        grid_dims=("auto", "auto", "auto"),
                    ),
                ],
                [], dim_args=("B", "M", "K", "N"),
            )
            em_b = emit_mega_cuda(g_b3d, {"B": Bb, "M": Mb, "K": Kb, "N": Nb}, envelope=env, scheduling_mode="static", num_ctas=8)
            lib_b = _compile_so(em_b.cu_source, td_p, "sk4_b3d_gpu")
            fn_b = getattr(lib_b, em_b.launcher_name)
            fn_b.argtypes = [ct.c_void_p] * len(em_b.abi_buffer_order) + [ct.c_int] * 4 + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
            fn_b.restype = ct.c_int
            Ab = torch.randn(Bb, Mb, Kb, device="cuda", dtype=torch.float32) * 0.2
            Wb = torch.randn(Bb, Nb, Kb, device="cuda", dtype=torch.float32) * 0.2
            Bias_b = torch.randn(Nb, device="cuda", dtype=torch.float32) * 0.3
            Yb = torch.zeros(Bb, Mb, Nb, device="cuda", dtype=torch.float32)
            ws_b = torch.zeros(Bb, 4, Mb, Nb, device="cuda", dtype=torch.float32)
            ws_b_nm = em_b.split_k_expansions["n_b3d"]["workspace_buffer"]
            ptrs_b = {"A": Ab.data_ptr(), "W": Wb.data_ptr(), "Bias": Bias_b.data_ptr(), "Y": Yb.data_ptr(), ws_b_nm: ws_b.data_ptr()}
            self.assertEqual(fn_b(*([ptrs_b[b] for b in em_b.abi_buffer_order] + [Bb, Mb, Kb, Nb, ctrs2.data_ptr(), curs2.data_ptr(), 0, 0, 8, 0])), 0)
            torch.cuda.synchronize()
            ref_b = F.silu(torch.matmul(Ab, Wb.transpose(-1, -2)) + Bias_b)
            self.assertLess((Yb - ref_b).abs().max().item(), 1e-4)

            # Non-trailing dW training GEMM (odd T=75, SK=4)
            Td, Nd, Kd = 75, 24, 32
            g_dw = MegaGraph(
                "sk4_dw_gpu",
                [
                    MegaBuffer("dY", "f32", ("T", "N"), kind="input"),
                    MegaBuffer("X", "f32", ("T", "K"), kind="input"),
                    MegaBuffer("dW", "f32", ("N", "K"), kind="output"),
                ],
                [
                    MegaNode(
                        "n_dw", "dw_train_tf", bean_source=DW_TRAIN_TILEFOLD_SRC,
                        input_bindings={"dY": BufferBinding("dY"), "X": BufferBinding("X")},
                        output_bindings={"dW": BufferBinding("dW", 1)},
                        dim_bindings={"T": "T", "N": "N", "K": "K"},
                        sched_overrides={"split_k": 4, "split_k_mode": "deterministic"},
                        grid_dims=("auto", "auto", "auto"),
                    ),
                ],
                [], dim_args=("T", "N", "K"),
            )
            em_dw = emit_mega_cuda(g_dw, {"T": Td, "N": Nd, "K": Kd}, envelope=env, scheduling_mode="static", num_ctas=8)
            lib_dw = _compile_so(em_dw.cu_source, td_p, "sk4_dw_gpu")
            fn_dw = getattr(lib_dw, em_dw.launcher_name)
            fn_dw.argtypes = [ct.c_void_p] * len(em_dw.abi_buffer_order) + [ct.c_int] * 3 + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
            fn_dw.restype = ct.c_int
            dY_t = torch.randn(Td, Nd, device="cuda", dtype=torch.float32) * 0.2
            X_t = torch.randn(Td, Kd, device="cuda", dtype=torch.float32) * 0.2
            dW_o = torch.zeros(Nd, Kd, device="cuda", dtype=torch.float32)
            ws_dw = torch.zeros(4, Nd, Kd, device="cuda", dtype=torch.float32)
            ws_dw_nm = em_dw.split_k_expansions["n_dw"]["workspace_buffer"]
            ptrs_dw = {"dY": dY_t.data_ptr(), "X": X_t.data_ptr(), "dW": dW_o.data_ptr(), ws_dw_nm: ws_dw.data_ptr()}
            self.assertEqual(fn_dw(*([ptrs_dw[b] for b in em_dw.abi_buffer_order] + [Td, Nd, Kd, ctrs2.data_ptr(), curs2.data_ptr(), 0, 0, 8, 0])), 0)
            torch.cuda.synchronize()
            ref_dw = dY_t.T @ X_t
            self.assertLess((dW_o - ref_dw).abs().max().item(), 1e-4)

            # Transposed output GEMM (C[n, m] := contract(A[m, :], B[n, :]^T), non-divisible K=75, SK=4)
            Mt, Kt, Nt = 24, 75, 32
            g_tr = MegaGraph(
                "sk4_transposed_gpu",
                [
                    MegaBuffer("A", "f32", ("M", "K"), kind="input"),
                    MegaBuffer("B", "f32", ("N", "K"), kind="weight"),
                    MegaBuffer("C", "f32", ("N", "M"), kind="output"),
                ],
                [
                    MegaNode(
                        "n_tr", "gemm_transposed_out", bean_source=TRANSPOSED_GEMM_SRC,
                        input_bindings={"A": BufferBinding("A"), "B": BufferBinding("B")},
                        output_bindings={"C": BufferBinding("C", 1)},
                        dim_bindings={"M": "M", "K": "K", "N": "N"},
                        sched_overrides={"c0.split_k": 4, "c0.split_k_mode": "workspace"},
                        grid_dims=("auto", "auto", "auto"),
                    ),
                ],
                [], dim_args=("M", "K", "N"),
            )
            em_tr = emit_mega_cuda(g_tr, {"M": Mt, "K": Kt, "N": Nt}, envelope=env, scheduling_mode="static", num_ctas=8)
            self.assertEqual(em_tr.split_k_expansions["n_tr"]["partial_strategy"], "masked_tile_fold")
            lib_tr = _compile_so(em_tr.cu_source, td_p, "sk4_tr_gpu")
            fn_tr = getattr(lib_tr, em_tr.launcher_name)
            fn_tr.argtypes = [ct.c_void_p] * len(em_tr.abi_buffer_order) + [ct.c_int] * 3 + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
            fn_tr.restype = ct.c_int
            At = torch.randn(Mt, Kt, device="cuda", dtype=torch.float32) * 0.2
            Bt = torch.randn(Nt, Kt, device="cuda", dtype=torch.float32) * 0.2
            Ct = torch.zeros(Nt, Mt, device="cuda", dtype=torch.float32)
            ws_tr = torch.zeros(4, Mt, Nt, device="cuda", dtype=torch.float32)
            ws_tr_nm = em_tr.split_k_expansions["n_tr"]["workspace_buffer"]
            ptrs_tr = {"A": At.data_ptr(), "B": Bt.data_ptr(), "C": Ct.data_ptr(), ws_tr_nm: ws_tr.data_ptr()}
            self.assertEqual(fn_tr(*([ptrs_tr[b] for b in em_tr.abi_buffer_order] + [Mt, Kt, Nt, ctrs2.data_ptr(), curs2.data_ptr(), 0, 0, 8, 0])), 0)
            torch.cuda.synchronize()
            ref_tr = (At @ Bt.T).T
            self.assertLess((Ct - ref_tr).abs().max().item(), 1e-4)

            # 2d. Compute Sanitizer (memcheck + racecheck + synccheck) on Split-K4 dynamic_ready BF16 GEMM!
            assert san_cu_for_sk is not None
            san_cu = td_p / "san_p1_10.cu"
            san_bin = td_p / "san_p1_10"
            ws_nm = san_cu_for_sk.split_k_expansions["n_gemm"]["workspace_buffer"]
            c_arg_map = {"A": "d_A", "B": "d_B", "Bias": "d_Bias", "C": "d_C", ws_nm: "d_WS"}
            c_call_bufs = ", ".join(c_arg_map[b] for b in san_cu_for_sk.abi_buffer_order)
            san_cu.write_text(
                san_cu_for_sk.cu_source + f"""
int main() {{
  int M = 32, K = 128, N = 32;
  unsigned short *d_A, *d_B, *d_C;
  float *d_Bias, *d_WS;
  unsigned int *d_cnt, *d_cur;
  cudaMalloc(&d_A, M * K * 2); cudaMemset(d_A, 0, M * K * 2);
  cudaMalloc(&d_B, N * K * 2); cudaMemset(d_B, 0, N * K * 2);
  cudaMalloc(&d_Bias, N * 4); cudaMemset(d_Bias, 0, N * 4);
  cudaMalloc(&d_C, M * N * 2); cudaMemset(d_C, 0, M * N * 2);
  cudaMalloc(&d_WS, 4 * M * N * 4); cudaMemset(d_WS, 0, 4 * M * N * 4);
  cudaMalloc(&d_cnt, 64 * sizeof(unsigned int));
  cudaMalloc(&d_cur, 256 * sizeof(unsigned int));
  int rc = {san_cu_for_sk.launcher_name}({c_call_bufs}, M, K, N, d_cnt, d_cur, nullptr, 0, 4, nullptr);
  if (rc != 0) return rc;
  cudaError_t err = cudaDeviceSynchronize();
  cudaFree(d_A); cudaFree(d_B); cudaFree(d_Bias); cudaFree(d_C); cudaFree(d_WS); cudaFree(d_cnt); cudaFree(d_cur);
  return err == cudaSuccess ? 0 : (int)err;
}}
""",
                encoding="utf-8",
            )
            subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_86", str(san_cu), "-o", str(san_bin)], check=True)
            _run_compute_sanitizer_suite(san_bin)

    # =========================================================================
    # P1-12 Test 3: Cross-GEMM SMEM Handoff Eligibility, Fallbacks & Strict Lean
    # =========================================================================
    def test_p1_12_cross_gemm_smem_handoff_fallbacks_and_strict_verify(self) -> None:
        env = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=128, max_smem_bytes=49152)

        # (a) GEMM -> bias+GELU epilogue (compact 2D SMEM packing: 512 B slice even at N=2048!)
        g_a = _make_gemm_epi_graph()
        dims_a = {"M": 32, "K": 64, "N": 2048}
        em_a = emit_mega_cuda(g_a, dims_a, envelope=env, scheduling_mode="static", num_ctas=8)
        hp_a = em_a.tile_local_handoff_plan["e_ge"]
        self.assertTrue(hp_a["smem_handoff"], f"Expected SMEM handoff on GEMM->Epi: {hp_a}")
        self.assertEqual(hp_a["packing_mode"], "strided_2d")
        self.assertEqual(hp_a["smem_slice_bytes"], 16 * 8 * 4)
        self.assertEqual(em_a.smem_elided_buffers, ("Mid",))
        ver_a = verify_mega_end_to_end_strict(
            g_a, em_a.cu_source, dims_a, env, scheduling_mode="static", num_ctas=8,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(ver_a.passed, f"GEMM->Epi SMEM handoff failed strict verify: {ver_a.errors}")
        self.assertTrue(ver_a.lean_verified and ver_a.axioms_clean)

        # (b) Dual-GEMM (Gate + Up) -> SwiGLU (TWO disjoint compact 2D slices, BOTH elided!)
        g_b = _make_dual_gemm_swiglu_graph()
        dims_b = {"B": 32, "D": 64, "I": 1024}
        em_b = emit_mega_cuda(g_b, dims_b, envelope=env, scheduling_mode="static", num_ctas=8)
        hp_gs = em_b.tile_local_handoff_plan["e_gs"]
        hp_us = em_b.tile_local_handoff_plan["e_us"]
        self.assertTrue(hp_gs["smem_handoff"] and hp_us["smem_handoff"])
        self.assertEqual(hp_gs["packing_mode"], "strided_2d")
        self.assertEqual(hp_us["packing_mode"], "strided_2d")
        self.assertLessEqual(hp_gs["smem_slice_offset"] + hp_gs["smem_slice_bytes"], hp_us["smem_slice_offset"])
        self.assertEqual(em_b.smem_elided_buffers, ("Gate", "Up"))
        ver_b = verify_mega_end_to_end_strict(
            g_b, em_b.cu_source, dims_b, env, scheduling_mode="static", num_ctas=8,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(ver_b.passed, f"Dual-GEMM->SwiGLU SMEM handoff failed strict verify: {ver_b.errors}")

        # (c) GEMM -> residual add (compact 2D SMEM slice, Mid elided!)
        g_c = _make_gemm_resid_graph()
        dims_c = {"M": 32, "K": 64, "N": 512}
        em_c = emit_mega_cuda(g_c, dims_c, envelope=env, scheduling_mode="static", num_ctas=8)
        self.assertTrue(em_c.tile_local_handoff_plan["e_gr"]["smem_handoff"])
        self.assertEqual(em_c.tile_local_handoff_plan["e_gr"]["packing_mode"], "strided_2d")
        self.assertEqual(em_c.smem_elided_buffers, ("Mid",))
        ver_c = verify_mega_end_to_end_strict(
            g_c, em_c.cu_source, dims_c, env, scheduling_mode="static", num_ctas=8,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(ver_c.passed, f"GEMM->Resid SMEM handoff failed strict verify: {ver_c.errors}")

        # (d1) RMSNorm -> multi-consumer {Q_proj, K_proj} -> RoPE (BOTH X_norm & Q_raw elided!)
        g_d1 = _make_rmsnorm_qkv_rope_graph()
        dims_d1 = {"B": 8, "D": 128, "MAX_S": 32, "POS": 3}
        em_d1 = emit_mega_cuda(g_d1, dims_d1, envelope=env, scheduling_mode="static", num_ctas=8)
        self.assertTrue(em_d1.tile_local_handoff_plan["e_rq"]["smem_handoff"])
        self.assertTrue(em_d1.tile_local_handoff_plan["e_rk"]["smem_handoff"])
        self.assertTrue(em_d1.tile_local_handoff_plan["e_qrope"]["smem_handoff"])
        # Multi-consumer Q & K share identical SMEM slice for X_norm, disjoint from Q_raw!
        self.assertEqual(
            em_d1.tile_local_handoff_plan["e_rq"]["smem_slice_offset"],
            em_d1.tile_local_handoff_plan["e_rk"]["smem_slice_offset"],
        )
        self.assertEqual(em_d1.smem_elided_buffers, ("Q_raw", "X_norm"))
        ver_d1 = verify_mega_end_to_end_strict(
            g_d1, em_d1.cu_source, dims_d1, env, scheduling_mode="static", num_ctas=8,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(ver_d1.passed, f"RMSNorm->QKV->RoPE SMEM handoff failed strict verify: {ver_d1.errors}")

        # (d2) Q_head_proj -> RoPE -> GQA Attention (3-stage chain, BOTH Q_raw & Q_rope elided!)
        g_d2 = _make_qkv_rope_attn_graph()
        dims_d2 = {"B": 2, "D": 64, "HQ": 4, "HKV": 2, "HD": 32, "MAX_S": 16, "POS": 3, "SEQ_LEN": 4}
        em_d2 = emit_mega_cuda(g_d2, dims_d2, envelope=env, scheduling_mode="static", num_ctas=4)
        self.assertTrue(em_d2.tile_local_handoff_plan["e_qr"]["smem_handoff"])
        self.assertTrue(em_d2.tile_local_handoff_plan["e_ra"]["smem_handoff"])
        self.assertEqual(em_d2.smem_elided_buffers, ("Q_raw", "Q_rope"))
        ver_d2 = verify_mega_end_to_end_strict(
            g_d2, em_d2.cu_source, dims_d2, env, scheduling_mode="static", num_ctas=4,
            run_ptxas=_has_nvcc(), verify_tiles_strict_v1=True, allow_partial=(not _has_nvcc()),
        )
        self.assertTrue(ver_d2.passed, f"Q->RoPE->Attn SMEM handoff failed strict verify: {ver_d2.errors}")

        # (e) Fail-safe automatic GMEM fallback with explicit fallback_reason!
        # 1. Tight SMEM budget (`max_smem_bytes = 1792`: fits tile SMEM 1536 B, cannot fit 512 B slice!)
        env_tight = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=128, max_smem_bytes=1792)
        em_tight = emit_mega_cuda(g_c, dims_c, envelope=env_tight, scheduling_mode="static", num_ctas=4)
        self.assertFalse(em_tight.tile_local_handoff_plan["e_gr"]["smem_handoff"])
        self.assertEqual(em_tight.tile_local_handoff_plan["e_gr"]["fallback_reason"], "exceeds_max_smem_bytes")
        self.assertEqual(em_tight.smem_elided_buffers, ())

        # 2. Non-local reverse consumer (`X[m, N - 1 - n]`) -> demoted safely with explicit fallback_reason!
        g_rev = MegaGraph(
            "gemm_rev_fallback",
            [
                MegaBuffer("X", "f32", ("M", "K"), kind="input"),
                MegaBuffer("W", "f32", ("N", "K"), kind="weight"),
                MegaBuffer("Mid", "f32", ("M", "N"), kind="scratch", owner="megakernel"),
                MegaBuffer("Y", "f32", ("M", "N"), kind="output"),
            ],
            [
                MegaNode("n_g", "gemm_f32", bean_source=GEMM_F32_SRC,
                         input_bindings={"A": BufferBinding("X"), "B": BufferBinding("W")},
                         output_bindings={"C": BufferBinding("Mid", 1)},
                         dim_bindings={"M": "M", "K": "K", "N": "N"}, grid_dims=("auto", "auto", "auto")),
                MegaNode("n_rev", "reverse_2d_cons", bean_source=REVERSE_2D_CONSUMER_SRC,
                         input_bindings={"X": BufferBinding("Mid", 1)},
                         output_bindings={"Y": BufferBinding("Y", 1)},
                         dim_bindings={"M": "M", "N": "N"}, grid_dims=("auto", "auto", "auto")),
            ],
            [MegaEdge("e_rev", "n_g", "n_rev", "tile_local", "Mid", 1)],
            dim_args=("M", "K", "N"),
        )
        em_rev = emit_mega_cuda(
            g_rev, {"M": 32, "K": 64, "N": 64}, envelope=env, scheduling_mode="static", num_ctas=4,
            auto_demote_nonlocal_tile_local=True,
        )
        self.assertEqual(em_rev.demoted_tile_local_edges, ("e_rev",))
        self.assertIn("e_rev", em_rev.tile_local_handoff_plan)
        self.assertFalse(em_rev.tile_local_handoff_plan["e_rev"]["smem_handoff"])
        self.assertTrue(em_rev.tile_local_handoff_plan["e_rev"]["fallback_reason"].startswith("non_local_footprint:"))

        # 3. Grid mismatch (RMSNorm `(B,1,1)` -> 2D GEMM `(D/8, B/16, 1)`) -> safe GMEM fallback!
        g_gm = MegaGraph(
            "rms_2d_grid_mismatch",
            [
                MegaBuffer("X", "f32", ("B", "D"), kind="input"),
                MegaBuffer("W_rms", "f32", ("D",), kind="weight"),
                MegaBuffer("X_norm", "f32", ("B", "D"), kind="scratch", owner="megakernel"),
                MegaBuffer("Wq", "f32", ("D", "D"), kind="weight"),
                MegaBuffer("Q", "f32", ("B", "D"), kind="output"),
            ],
            [
                MegaNode("n_rms", "llama_rmsnorm", bean_source=RMSNORM_BEAN,
                         input_bindings={"X": BufferBinding("X"), "W": BufferBinding("W_rms")},
                         output_bindings={"Y": BufferBinding("X_norm", 1)},
                         dim_bindings={"B": "B", "D": "D"}, grid_dims=("auto", "auto", "auto")),
                MegaNode("n_q", "llama_linear", bean_source=LINEAR_BEAN,
                         input_bindings={"X": BufferBinding("X_norm", 1), "W": BufferBinding("Wq")},
                         output_bindings={"Y": BufferBinding("Q", 1)},
                         dim_bindings={"B": "B", "K": "D", "N": "D"}, grid_dims=("auto", "auto", "auto")),
            ],
            [MegaEdge("e_gm", "n_rms", "n_q", "tile_local", "X_norm", 1)],
            dim_args=("B", "D"),
        )
        em_gm = emit_mega_cuda(
            g_gm, {"B": 16, "D": 64}, envelope=env, scheduling_mode="static", num_ctas=4,
            auto_demote_nonlocal_tile_local=True,
        )
        self.assertEqual(em_gm.demoted_tile_local_edges, ("e_gm",))
        self.assertFalse(em_gm.tile_local_handoff_plan["e_gm"]["smem_handoff"])
        self.assertTrue(em_gm.tile_local_handoff_plan["e_gm"]["fallback_reason"].startswith("grid_mismatch:"))

        # 4. Incompatible buffer layout (`col_major`) -> safe GMEM fallback!
        g_col = _make_gemm_epi_graph(name="gemm_epi_col_major", mid_layout="col_major")
        em_col = emit_mega_cuda(g_col, {"M": 32, "K": 64, "N": 64}, envelope=env, scheduling_mode="static", num_ctas=4)
        self.assertFalse(em_col.tile_local_handoff_plan["e_ge"]["smem_handoff"])
        self.assertEqual(em_col.tile_local_handoff_plan["e_ge"]["fallback_reason"], "incompatible_buffer_layout:col_major")

    # =========================================================================
    # P1-12 Test 4: Physical RTX 3090 Accuracy, nullptr Elision & Compute Sanitizer
    # =========================================================================
    def test_p1_12_rtx3090_accuracy_nullptr_elision_and_sanitizers(self) -> None:
        if not _has_rtx3090():
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required")
        import torch
        import torch.nn.functional as F

        env = MegaEnvelope.for_arch("sm_86", block_threads=128, max_regs=128, max_smem_bytes=49152)
        torch.manual_seed(123)

        with tempfile.TemporaryDirectory(prefix="bean_p1_12_gpu_") as td:
            td_p = Path(td)
            ctrs = torch.zeros(64, device="cuda", dtype=torch.int32)
            curs = torch.zeros(128, device="cuda", dtype=torch.int32)

            # (a) GEMM -> Bias + GELU (odd irregular M=37, N=133, passing nullptr for elided Mid!)
            Ma, Ka, Na = 37, 64, 133
            g_a = _make_gemm_epi_graph(name="gemm_epi_gpu")
            em_a = emit_mega_cuda(g_a, {"M": Ma, "K": Ka, "N": Na}, envelope=env, scheduling_mode="static", num_ctas=16)
            self.assertEqual(em_a.smem_elided_buffers, ("Mid",))
            lib_a = _compile_so(em_a.cu_source, td_p, "gemm_epi_gpu")
            fn_a = getattr(lib_a, em_a.launcher_name)
            fn_a.argtypes = [ct.c_void_p] * len(em_a.abi_buffer_order) + [ct.c_int] * 3 + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
            fn_a.restype = ct.c_int
            Xa = torch.randn(Ma, Ka, device="cuda", dtype=torch.float32) * 0.25
            Wa = torch.randn(Na, Ka, device="cuda", dtype=torch.float32) * 0.25
            Bias_a = torch.randn(Na, device="cuda", dtype=torch.float32) * 0.3
            Ya = torch.zeros(Ma, Na, device="cuda", dtype=torch.float32)
            ptrs_a = {"X": Xa.data_ptr(), "W": Wa.data_ptr(), "Bias": Bias_a.data_ptr(), "Mid": 0, "Y": Ya.data_ptr()}
            self.assertEqual(fn_a(*([ptrs_a[b] for b in em_a.abi_buffer_order] + [Ma, Ka, Na, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 16, 0])), 0)
            torch.cuda.synchronize()
            ref_a = F.gelu(Xa @ Wa.T + Bias_a, approximate="tanh")
            self.assertLess((Ya - ref_a).abs().max().item(), 1e-4)

            # (b) Dual-GEMM (Gate + Up) -> SwiGLU (wide I=1024, passing nullptr for BOTH Gate & Up!)
            Bb, Db, Ib = 35, 64, 1024
            g_b = _make_dual_gemm_swiglu_graph(name="dual_gemm_sw_gpu")
            em_b = emit_mega_cuda(g_b, {"B": Bb, "D": Db, "I": Ib}, envelope=env, scheduling_mode="static", num_ctas=32)
            self.assertEqual(em_b.smem_elided_buffers, ("Gate", "Up"))
            lib_b = _compile_so(em_b.cu_source, td_p, "dual_gemm_sw_gpu")
            fn_b = getattr(lib_b, em_b.launcher_name)
            fn_b.argtypes = [ct.c_void_p] * len(em_b.abi_buffer_order) + [ct.c_int] * 3 + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
            fn_b.restype = ct.c_int
            Xb = torch.randn(Bb, Db, device="cuda", dtype=torch.float32) * 0.2
            Wg = torch.randn(Ib, Db, device="cuda", dtype=torch.float32) * 0.2
            Wu = torch.randn(Ib, Db, device="cuda", dtype=torch.float32) * 0.2
            Out_b = torch.zeros(Bb, Ib, device="cuda", dtype=torch.float32)
            ptrs_b = {"X": Xb.data_ptr(), "Wg": Wg.data_ptr(), "Wu": Wu.data_ptr(), "Gate": 0, "Up": 0, "Out": Out_b.data_ptr()}
            self.assertEqual(fn_b(*([ptrs_b[b] for b in em_b.abi_buffer_order] + [Bb, Db, Ib, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 32, 0])), 0)
            torch.cuda.synchronize()
            ref_b = F.silu(Xb @ Wg.T) * (Xb @ Wu.T)
            self.assertLess((Out_b - ref_b).abs().max().item(), 1e-4)

            # (c) GEMM -> Residual Add (passing nullptr for Mid!)
            g_c = _make_gemm_resid_graph(name="gemm_resid_gpu")
            em_c = emit_mega_cuda(g_c, {"M": Ma, "K": Ka, "N": Na}, envelope=env, scheduling_mode="static", num_ctas=16)
            self.assertEqual(em_c.smem_elided_buffers, ("Mid",))
            lib_c = _compile_so(em_c.cu_source, td_p, "gemm_resid_gpu")
            fn_c = getattr(lib_c, em_c.launcher_name)
            fn_c.argtypes = [ct.c_void_p] * len(em_c.abi_buffer_order) + [ct.c_int] * 3 + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
            fn_c.restype = ct.c_int
            Rc = torch.randn(Ma, Na, device="cuda", dtype=torch.float32)
            Yc = torch.zeros(Ma, Na, device="cuda", dtype=torch.float32)
            ptrs_c = {"X": Xa.data_ptr(), "W": Wa.data_ptr(), "R": Rc.data_ptr(), "Mid": 0, "Y": Yc.data_ptr()}
            self.assertEqual(fn_c(*([ptrs_c[b] for b in em_c.abi_buffer_order] + [Ma, Ka, Na, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 16, 0])), 0)
            torch.cuda.synchronize()
            ref_c = Xa @ Wa.T + Rc
            self.assertLess((Yc - ref_c).abs().max().item(), 1e-4)

            # (d) RMSNorm -> QKV -> RoPE (passing nullptr for BOTH X_norm & Q_raw!)
            Bd, Dd, MAX_S, POS = 8, 128, 16, 5
            g_d = _make_rmsnorm_qkv_rope_graph(name="rms_qkv_rope_gpu")
            em_d = emit_mega_cuda(g_d, {"B": Bd, "D": Dd, "MAX_S": MAX_S, "POS": POS}, envelope=env, scheduling_mode="static", num_ctas=8)
            self.assertEqual(em_d.smem_elided_buffers, ("Q_raw", "X_norm"))
            lib_d = _compile_so(em_d.cu_source, td_p, "rms_qkv_rope_gpu")
            fn_d = getattr(lib_d, em_d.launcher_name)
            fn_d.argtypes = [ct.c_void_p] * len(em_d.abi_buffer_order) + [ct.c_int] * 4 + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
            fn_d.restype = ct.c_int
            Xd = torch.randn(Bd, Dd, device="cuda", dtype=torch.float32)
            W_rms = torch.randn(Dd, device="cuda", dtype=torch.float32) * 0.5 + 1.0
            Wq = torch.randn(Dd, Dd, device="cuda", dtype=torch.float32) * 0.15
            Wk = torch.randn(Dd, Dd, device="cuda", dtype=torch.float32) * 0.15
            Cos = torch.randn(MAX_S, Dd, device="cuda", dtype=torch.float32)
            Sin = torch.randn(MAX_S, Dd, device="cuda", dtype=torch.float32)
            Q_rope_o = torch.zeros(Bd, Dd, device="cuda", dtype=torch.float32)
            K_o = torch.zeros(Bd, Dd, device="cuda", dtype=torch.float32)
            ptrs_d = {
                "X": Xd.data_ptr(), "W_rms": W_rms.data_ptr(), "X_norm": 0,
                "Wq": Wq.data_ptr(), "Wk": Wk.data_ptr(), "Q_raw": 0,
                "Cos": Cos.data_ptr(), "Sin": Sin.data_ptr(),
                "Q_rope": Q_rope_o.data_ptr(), "K_out": K_o.data_ptr(),
            }
            self.assertEqual(fn_d(*([ptrs_d[b] for b in em_d.abi_buffer_order] + [Bd, Dd, MAX_S, POS, ctrs.data_ptr(), curs.data_ptr(), 0, 0, 8, 0])), 0)
            torch.cuda.synchronize()
            xn_ref = Xd * torch.rsqrt((Xd * Xd).mean(dim=-1, keepdim=True) + 1e-6) * W_rms
            q_raw_ref = xn_ref @ Wq.T
            k_ref = xn_ref @ Wk.T
            half = Dd // 2
            q_rot = torch.cat([-q_raw_ref[:, half:], q_raw_ref[:, :half]], dim=-1)
            q_rope_ref = q_raw_ref * Cos[POS] + q_rot * Sin[POS]
            self.assertLess((K_o - k_ref).abs().max().item(), 1e-4)
            self.assertLess((Q_rope_o - q_rope_ref).abs().max().item(), 1e-4)

            # (e) Compute Sanitizer (memcheck + racecheck + synccheck) on Dual-GEMM -> SwiGLU
            #     with nullptr passed for BOTH Gate & Up (compact 2D SMEM handoff)!
            san_cu = td_p / "san_p1_12.cu"
            san_bin = td_p / "san_p1_12"
            c_map = {"X": "d_X", "Wg": "d_Wg", "Wu": "d_Wu", "Gate": "nullptr", "Up": "nullptr", "Out": "d_Out"}
            c_args = ", ".join(c_map[b] for b in em_b.abi_buffer_order)
            san_cu.write_text(
                em_b.cu_source + f"""
int main() {{
  int B = 35, D = 64, I = 1024;
  float *d_X, *d_Wg, *d_Wu, *d_Out;
  unsigned int *d_cnt, *d_cur;
  cudaMalloc(&d_X, B * D * sizeof(float)); cudaMemset(d_X, 0, B * D * sizeof(float));
  cudaMalloc(&d_Wg, I * D * sizeof(float)); cudaMemset(d_Wg, 0, I * D * sizeof(float));
  cudaMalloc(&d_Wu, I * D * sizeof(float)); cudaMemset(d_Wu, 0, I * D * sizeof(float));
  cudaMalloc(&d_Out, B * I * sizeof(float)); cudaMemset(d_Out, 0, B * I * sizeof(float));
  cudaMalloc(&d_cnt, 32 * sizeof(unsigned int));
  cudaMalloc(&d_cur, 64 * sizeof(unsigned int));
  int rc = {em_b.launcher_name}({c_args}, B, D, I, d_cnt, d_cur, nullptr, 0, 16, nullptr);
  if (rc != 0) return rc;
  cudaError_t err = cudaDeviceSynchronize();
  cudaFree(d_X); cudaFree(d_Wg); cudaFree(d_Wu); cudaFree(d_Out); cudaFree(d_cnt); cudaFree(d_cur);
  return err == cudaSuccess ? 0 : (int)err;
}}
""",
                encoding="utf-8",
            )
            subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_86", str(san_cu), "-o", str(san_bin)], check=True)
            _run_compute_sanitizer_suite(san_bin)


if __name__ == "__main__":
    unittest.main()
