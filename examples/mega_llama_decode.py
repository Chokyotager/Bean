"""Bean v0.4 End-to-End Compositional Llama-Style Decoder Megakernel Demo & Benchmark.

Constructs a pure-Bean Llama-style Transformer decoder block (RMSNorm -> Q/K/V
projections -> RoPE -> GQA decode attention over KV cache -> O-proj + residual
-> RMSNorm -> SwiGLU Gate/Up/Down MLP + residual) composed via `MegaGraph`,
wrapped in a bounded native `MegaLayerLoop` over weight-pointer arrays
(`const float* const*` / `const unsigned short* const*`) with ZERO per-layer
device code duplication.

All mathematical semantics live strictly in `.bean` specifications; all execution
scheduling lives in `MegaEnvelope` + `emit_mega_cuda`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from bean_mega_ir import (
    BufferBinding,
    MegaBuffer,
    MegaEdge,
    MegaGraph,
    MegaLayerLoop,
    MegaNode,
    TileRegion,
)


# ============================================================================
# Pure-Bean Mathematical Specifications (Zero Hardware Scheduling Inside!)
# ============================================================================

RMSNORM_BEAN = """
bean llama_rmsnorm(X: f32[B, D], W: f32[D]) -> (Y: f32[B, D]) {
  par b in 0..B {
    let s = tile_fold d in 0..D using Sum { X[b, d] * X[b, d] }
    let inv = rsqrt(s / f32(D) + 1e-6)
    par d in 0..D {
      Y[b, d] := X[b, d] * inv * W[d]
    }
  }
}
"""

LINEAR_BEAN = """
bean llama_linear(X: f32[B, K], W: f32[N, K]) -> (Y: f32[B, N]) {
  par b in 0..B {
    par n in 0..N {
      Y[b, n] := contract(X[b, :], W[n, :]^T)
    }
  }
}
"""

LINEAR_RESID_BEAN = """
bean llama_linear_resid(X: f32[B, K], W: f32[N, K], R: f32[B, N]) -> (Y: f32[B, N]) {
  par b in 0..B {
    par n in 0..N {
      Y[b, n] := R[b, n] + contract(X[b, :], W[n, :]^T)
    }
  }
}
"""

ROPE_APPLY_BEAN = """
bean llama_rope(
    X: f32[B, H, HD],
    Cos: f32[MAX_S, HD],
    Sin: f32[MAX_S, HD],
    pos: i32
) -> (Y: f32[B, H, HD]) {
  par b in 0..B {
    par h in 0..H {
      par d in 0..HD {
        let half = floordiv(HD, 2)
        let partner = mask(d < half, d + half, d - half)
        let sgn = mask(d < half, -1.0, 1.0)
        let p = clamp_idx(pos, MAX_S)
        Y[b, h, d] := X[b, h, d] * Cos[p, d] + sgn * X[b, h, clamp_idx(partner, HD)] * Sin[p, d]
      }
    }
  }
}
"""

KV_CACHE_WRITE_BEAN = """
bean llama_kv_write(
    K_cur: f32[B, NKV], V_cur: f32[B, NKV], pos: i32
) -> (K_cache: f32[B, MAX_S, NKV], V_cache: f32[B, MAX_S, NKV]) {
  par b in 0..B {
    par c in 0..NKV {
      K_cache[b, clamp_idx(pos, MAX_S), c] := K_cur[b, c]
      V_cache[b, clamp_idx(pos, MAX_S), c] := V_cur[b, c]
    }
  }
}
"""

GQA_DECODE_ATTN_BEAN = """
bean llama_gqa_decode(
    Q: f32[B, HQ, HD],
    K_cache: f32[B, MAX_S, HKV, HD],
    V_cache: f32[B, MAX_S, HKV, HD],
    seq_len: i32,
    gqa_groups: i32,
    inv_sqrt_hd: f32
) -> (O: f32[B, HQ, HD]) {
  par b in 0..B {
    par h in 0..HQ {
      let kv_h = clamp_idx(floordiv(h, gqa_groups), HKV)
      let (m, l, o_vec) = tile_fold s in 0..MAX_S using OnlineSoftmax(HD) {
        let dot = contract(Q[b, h, :], K_cache[b, s, kv_h, :]^T) * inv_sqrt_hd
        let sc = mask(s < seq_len, dot, absent)
        (lift_lse(sc), V_cache[b, s, kv_h, :])
      }
      par d in 0..HD {
        O[b, h, d] := o_vec[d] / max(l, 1e-12)
      }
    }
  }
}
"""

SWIGLU_ELEM_BEAN = """
bean llama_swiglu_mul(Gate: f32[B, I], Up: f32[B, I]) -> (Out: f32[B, I]) {
  par b in 0..B {
    par j in 0..I {
      let g = Gate[b, j]
      Out[b, j] := (g * sigmoid(g)) * Up[b, j]
    }
  }
}
"""

COPY_ACT_BEAN = """
bean llama_copy_act(X: f32[B, D]) -> (Y: f32[B, D]) {
  par b in 0..B {
    par d in 0..D {
      Y[b, d] := X[b, d]
    }
  }
}
"""


def build_llama_decode_megagraph(
    *,
    num_layers: int = 1,
    dtype: str = "f32",
    use_layer_loop: bool = True,
    use_skinny_gemv: bool = True,
    name: str = "llama_decode",
) -> MegaGraph:
    """Build a compositional `MegaGraph` for a single-layer or N-layer Llama decode block.

    When `use_layer_loop=True`, wraps the full block in a `MegaLayerLoop` over
    `const T* const*` weight pointer arrays and `T* const*` KV-cache pointer arrays
    so 1 layer and 32 layers compile to identical device code size!
    """
    dmap_io = {} if dtype == "f32" else {"X": dtype, "W": dtype, "Y": dtype}
    dmap_lin = {} if dtype == "f32" else {"X": dtype, "W": dtype, "Y": dtype}
    dmap_res = {} if dtype == "f32" else {"X": dtype, "W": dtype, "R": dtype, "Y": dtype}
    dmap_rope = {} if dtype == "f32" else {"X": dtype, "Y": dtype}
    dmap_kv = {} if dtype == "f32" else {
        "K_cur": dtype, "V_cur": dtype, "K_cache": dtype, "V_cache": dtype
    }
    dmap_attn = {} if dtype == "f32" else {
        "Q": dtype, "K_cache": dtype, "V_cache": dtype, "O": dtype
    }
    dmap_swiglu = {} if dtype == "f32" else {"Gate": dtype, "Up": dtype, "Out": dtype}
    lin_sched = {"c0.skinny_gemv": 1} if use_skinny_gemv else {}

    is_arr = bool(use_layer_loop)
    w_owner = "layer_array" if is_arr else "caller"

    buffers = [
        # Residual stream activation buffer (in-place updated across layers via ping-pong or H_cur)
        MegaBuffer("H", dtype, ("B", "D"), kind="activation", owner="caller"),
        MegaBuffer("H_mid", dtype, ("B", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("X_norm1", dtype, ("B", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("Q_raw", dtype, ("B", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("K_raw", dtype, ("B", "NKV"), kind="scratch", owner="megakernel"),
        MegaBuffer("V_cur", dtype, ("B", "NKV"), kind="scratch", owner="megakernel"),
        MegaBuffer("Q_rope", dtype, ("B", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("K_rope", dtype, ("B", "NKV"), kind="scratch", owner="megakernel"),
        MegaBuffer("Attn_out", dtype, ("B", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("X_norm2", dtype, ("B", "D"), kind="scratch", owner="megakernel"),
        MegaBuffer("Gate", dtype, ("B", "I"), kind="scratch", owner="megakernel"),
        MegaBuffer("Up", dtype, ("B", "I"), kind="scratch", owner="megakernel"),
        MegaBuffer("Swiglu_mid", dtype, ("B", "I"), kind="scratch", owner="megakernel"),
        # Shared position-dependent per-head RoPE tables [MAX_S, HD] (caller-owned FP32)
        MegaBuffer("Cos", "f32", ("MAX_S", "HD"), kind="input", owner="caller"),
        MegaBuffer("Sin", "f32", ("MAX_S", "HD"), kind="input", owner="caller"),
        # Per-layer weights (const T* const* when use_layer_loop=True)
        MegaBuffer("W_norm1", dtype, ("D",), kind="weight", owner=w_owner, is_layer_array=is_arr, l2_persist=True),
        MegaBuffer("W_q", dtype, ("D", "D"), kind="weight", owner=w_owner, is_layer_array=is_arr, l2_persist=True),
        MegaBuffer("W_k", dtype, ("NKV", "D"), kind="weight", owner=w_owner, is_layer_array=is_arr, l2_persist=True),
        MegaBuffer("W_v", dtype, ("NKV", "D"), kind="weight", owner=w_owner, is_layer_array=is_arr, l2_persist=True),
        MegaBuffer("W_o", dtype, ("D", "D"), kind="weight", owner=w_owner, is_layer_array=is_arr, l2_persist=True),
        MegaBuffer("W_norm2", dtype, ("D",), kind="weight", owner=w_owner, is_layer_array=is_arr, l2_persist=True),
        MegaBuffer("W_gate", dtype, ("I", "D"), kind="weight", owner=w_owner, is_layer_array=is_arr, l2_persist=True),
        MegaBuffer("W_up", dtype, ("I", "D"), kind="weight", owner=w_owner, is_layer_array=is_arr, l2_persist=True),
        MegaBuffer("W_down", dtype, ("D", "I"), kind="weight", owner=w_owner, is_layer_array=is_arr, l2_persist=True),
        # Per-layer KV cache (T* const* when use_layer_loop=True)
        MegaBuffer("K_cache", dtype, ("B", "MAX_S", "NKV"), kind="kv_cache", owner=w_owner, is_layer_array=is_arr),
        MegaBuffer("V_cache", dtype, ("B", "MAX_S", "NKV"), kind="kv_cache", owner=w_owner, is_layer_array=is_arr),
    ]

    nodes = [
        MegaNode(
            node_id="n_norm1",
            op_name="llama_rmsnorm",
            bean_source=RMSNORM_BEAN,
            dtype_map=dmap_io,
            grid_dims=("auto", "auto", "auto"),
            input_bindings={"X": BufferBinding("H", 0), "W": BufferBinding("W_norm1", 0)},
            output_bindings={"Y": BufferBinding("X_norm1", 1)},
            dim_bindings={"B": "B", "D": "D"},
            stage=0,
            layer_scoped=use_layer_loop,
        ),
        MegaNode(
            node_id="n_q_proj",
            op_name="llama_linear",
            bean_source=LINEAR_BEAN,
            dtype_map=dmap_lin,
            sched_overrides=dict(lin_sched),
            grid_dims=("auto", "auto", "auto"),
            input_bindings={"X": BufferBinding("X_norm1", 1), "W": BufferBinding("W_q", 0)},
            output_bindings={"Y": BufferBinding("Q_raw", 1)},
            dim_bindings={"B": "B", "K": "D", "N": "D"},
            stage=1,
            layer_scoped=use_layer_loop,
        ),
        MegaNode(
            node_id="n_k_proj",
            op_name="llama_linear",
            bean_source=LINEAR_BEAN,
            dtype_map=dmap_lin,
            sched_overrides=dict(lin_sched),
            grid_dims=("auto", "auto", "auto"),
            input_bindings={"X": BufferBinding("X_norm1", 1), "W": BufferBinding("W_k", 0)},
            output_bindings={"Y": BufferBinding("K_raw", 1)},
            dim_bindings={"B": "B", "K": "D", "N": "NKV"},
            stage=1,
            layer_scoped=use_layer_loop,
        ),
        MegaNode(
            node_id="n_v_proj",
            op_name="llama_linear",
            bean_source=LINEAR_BEAN,
            dtype_map=dmap_lin,
            sched_overrides=dict(lin_sched),
            grid_dims=("auto", "auto", "auto"),
            input_bindings={"X": BufferBinding("X_norm1", 1), "W": BufferBinding("W_v", 0)},
            output_bindings={"Y": BufferBinding("V_cur", 1)},
            dim_bindings={"B": "B", "K": "D", "N": "NKV"},
            stage=1,
            layer_scoped=use_layer_loop,
        ),
        MegaNode(
            node_id="n_rope_q",
            op_name="llama_rope",
            bean_source=ROPE_APPLY_BEAN,
            dtype_map=dmap_rope,
            grid_dims=("auto", "auto", "auto"),
            input_bindings={
                "X": BufferBinding("Q_raw", 1),
                "Cos": BufferBinding("Cos", 0),
                "Sin": BufferBinding("Sin", 0),
            },
            output_bindings={"Y": BufferBinding("Q_rope", 1)},
            scalar_bindings={"pos": "POS"},
            dim_bindings={"B": "B", "H": "HQ", "HD": "HD", "MAX_S": "MAX_S"},
            stage=2,
            layer_scoped=use_layer_loop,
        ),
        MegaNode(
            node_id="n_rope_k",
            op_name="llama_rope",
            bean_source=ROPE_APPLY_BEAN,
            dtype_map=dmap_rope,
            grid_dims=("auto", "auto", "auto"),
            input_bindings={
                "X": BufferBinding("K_raw", 1),
                "Cos": BufferBinding("Cos", 0),
                "Sin": BufferBinding("Sin", 0),
            },
            output_bindings={"Y": BufferBinding("K_rope", 1)},
            scalar_bindings={"pos": "POS"},
            dim_bindings={"B": "B", "H": "HKV", "HD": "HD", "MAX_S": "MAX_S"},
            stage=2,
            layer_scoped=use_layer_loop,
        ),
        MegaNode(
            node_id="n_kv_write",
            op_name="llama_kv_write",
            bean_source=KV_CACHE_WRITE_BEAN,
            dtype_map=dmap_kv,
            grid_dims=("auto", "auto", "auto"),
            input_bindings={"K_cur": BufferBinding("K_rope", 1), "V_cur": BufferBinding("V_cur", 1)},
            output_bindings={"K_cache": BufferBinding("K_cache", 1), "V_cache": BufferBinding("V_cache", 1)},
            scalar_bindings={"pos": "POS"},
            dim_bindings={"B": "B", "NKV": "NKV", "MAX_S": "MAX_S"},
            stage=3,
            layer_scoped=use_layer_loop,
        ),
        MegaNode(
            node_id="n_gqa_attn",
            op_name="llama_gqa_decode",
            bean_source=GQA_DECODE_ATTN_BEAN,
            dtype_map=dmap_attn,
            grid_dims=("auto", "auto", "auto"),
            input_bindings={
                "Q": BufferBinding("Q_rope", 1),
                "K_cache": BufferBinding("K_cache", 1),
                "V_cache": BufferBinding("V_cache", 1),
            },
            output_bindings={"O": BufferBinding("Attn_out", 1)},
            scalar_bindings={"seq_len": "SEQ_LEN", "gqa_groups": "HQ / HKV", "inv_sqrt_hd": "1.0f / sqrtf((float)HD)"},
            dim_bindings={"B": "B", "HQ": "HQ", "HKV": "HKV", "HD": "HD", "MAX_S": "MAX_S"},
            stage=4,
            layer_scoped=use_layer_loop,
        ),
        MegaNode(
            node_id="n_o_proj",
            op_name="llama_linear_resid",
            bean_source=LINEAR_RESID_BEAN,
            dtype_map=dmap_res,
            sched_overrides=dict(lin_sched),
            grid_dims=("auto", "auto", "auto"),
            input_bindings={
                "X": BufferBinding("Attn_out", 1),
                "W": BufferBinding("W_o", 0),
                "R": BufferBinding("H", 0),
            },
            output_bindings={"Y": BufferBinding("H_mid", 1)},
            dim_bindings={"B": "B", "K": "D", "N": "D"},
            stage=5,
            layer_scoped=use_layer_loop,
        ),
        MegaNode(
            node_id="n_norm2",
            op_name="llama_rmsnorm",
            bean_source=RMSNORM_BEAN,
            dtype_map=dmap_io,
            grid_dims=("auto", "auto", "auto"),
            input_bindings={"X": BufferBinding("H_mid", 1), "W": BufferBinding("W_norm2", 0)},
            output_bindings={"Y": BufferBinding("X_norm2", 1)},
            dim_bindings={"B": "B", "D": "D"},
            stage=6,
            layer_scoped=use_layer_loop,
        ),
        MegaNode(
            node_id="n_gate_proj",
            op_name="llama_linear",
            bean_source=LINEAR_BEAN,
            dtype_map=dmap_lin,
            sched_overrides=dict(lin_sched),
            grid_dims=("auto", "auto", "auto"),
            input_bindings={"X": BufferBinding("X_norm2", 1), "W": BufferBinding("W_gate", 0)},
            output_bindings={"Y": BufferBinding("Gate", 1)},
            dim_bindings={"B": "B", "K": "D", "N": "I"},
            stage=7,
            layer_scoped=use_layer_loop,
        ),
        MegaNode(
            node_id="n_up_proj",
            op_name="llama_linear",
            bean_source=LINEAR_BEAN,
            dtype_map=dmap_lin,
            sched_overrides=dict(lin_sched),
            grid_dims=("auto", "auto", "auto"),
            input_bindings={"X": BufferBinding("X_norm2", 1), "W": BufferBinding("W_up", 0)},
            output_bindings={"Y": BufferBinding("Up", 1)},
            dim_bindings={"B": "B", "K": "D", "N": "I"},
            stage=7,
            layer_scoped=use_layer_loop,
        ),
        MegaNode(
            node_id="n_swiglu",
            op_name="llama_swiglu_mul",
            bean_source=SWIGLU_ELEM_BEAN,
            dtype_map=dmap_swiglu,
            grid_dims=("auto", "auto", "auto"),
            input_bindings={"Gate": BufferBinding("Gate", 1), "Up": BufferBinding("Up", 1)},
            output_bindings={"Out": BufferBinding("Swiglu_mid", 1)},
            dim_bindings={"B": "B", "I": "I"},
            stage=8,
            layer_scoped=use_layer_loop,
        ),
        MegaNode(
            node_id="n_down_proj",
            op_name="llama_linear_resid",
            bean_source=LINEAR_RESID_BEAN,
            dtype_map=dmap_res,
            sched_overrides=dict(lin_sched),
            grid_dims=("auto", "auto", "auto"),
            input_bindings={
                "X": BufferBinding("Swiglu_mid", 1),
                "W": BufferBinding("W_down", 0),
                "R": BufferBinding("H_mid", 1),
            },
            output_bindings={"Y": BufferBinding("H", 2)},
            dim_bindings={"B": "B", "K": "I", "N": "D"},
            stage=9,
            layer_scoped=use_layer_loop,
        ),
    ]

    edges = [
        MegaEdge("e_n1_q", "n_norm1", "n_q_proj", "tile_dep", "X_norm1", 1),
        MegaEdge("e_n1_k", "n_norm1", "n_k_proj", "tile_dep", "X_norm1", 1),
        MegaEdge("e_n1_v", "n_norm1", "n_v_proj", "tile_dep", "X_norm1", 1),
        MegaEdge("e_q_rq", "n_q_proj", "n_rope_q", "tile_dep", "Q_raw", 1),
        MegaEdge("e_k_rk", "n_k_proj", "n_rope_k", "tile_dep", "K_raw", 1),
        MegaEdge("e_rk_kv", "n_rope_k", "n_kv_write", "tile_dep", "K_rope", 1),
        MegaEdge("e_v_kv", "n_v_proj", "n_kv_write", "tile_dep", "V_cur", 1),
        MegaEdge("e_rq_att", "n_rope_q", "n_gqa_attn", "tile_dep", "Q_rope", 1),
        MegaEdge("e_kv_att_k", "n_kv_write", "n_gqa_attn", "tile_dep", "K_cache", 1),
        MegaEdge("e_kv_att_v", "n_kv_write", "n_gqa_attn", "tile_dep", "V_cache", 1),
        MegaEdge("e_att_o", "n_gqa_attn", "n_o_proj", "tile_dep", "Attn_out", 1),
        MegaEdge("e_o_n2", "n_o_proj", "n_norm2", "tile_dep", "H_mid", 1),
        MegaEdge("e_n2_g", "n_norm2", "n_gate_proj", "tile_dep", "X_norm2", 1),
        MegaEdge("e_n2_u", "n_norm2", "n_up_proj", "tile_dep", "X_norm2", 1),
        MegaEdge("e_g_sw", "n_gate_proj", "n_swiglu", "tile_dep", "Gate", 1),
        MegaEdge("e_u_sw", "n_up_proj", "n_swiglu", "tile_dep", "Up", 1),
        MegaEdge("e_sw_dn", "n_swiglu", "n_down_proj", "tile_dep", "Swiglu_mid", 1),
    ]

    dim_args = ("B", "D", "NKV", "HQ", "HKV", "HD", "I", "MAX_S", "POS", "SEQ_LEN")
    layer_loops: List[MegaLayerLoop] = []
    if use_layer_loop:
        dim_args = dim_args + ("NUM_LAYERS",)
        layer_loops.append(
            MegaLayerLoop(
                loop_id="transformer_layers",
                num_layers_dim="NUM_LAYERS",
                body_node_ids=tuple(n.node_id for n in nodes),
                layer_var="layer",
                layer_weight_buffers=(
                    "W_norm1", "W_q", "W_k", "W_v", "W_o",
                    "W_norm2", "W_gate", "W_up", "W_down",
                ),
                layer_state_buffers=("K_cache", "V_cache"),
                carried_in_buffer="H",
                carried_out_buffer="H",
            )
        )

    graph = MegaGraph(
        name=name,
        buffers=buffers,
        nodes=nodes,
        edges=edges,
        dim_args=dim_args,
        layer_loops=layer_loops,
        metadata={"architecture": "llama_decode_v04", "default_num_layers": num_layers},
    )
    graph.validate()
    return graph


if __name__ == "__main__":
    g = build_llama_decode_megagraph(num_layers=32, use_layer_loop=True)
    print(f"Built Llama-32L MegaGraph: nodes={len(g.nodes)}, unique_ops={len(g.unique_op_nodes())}, edges={len(g.edges)}, fp={g.canonical_fingerprint()}")
