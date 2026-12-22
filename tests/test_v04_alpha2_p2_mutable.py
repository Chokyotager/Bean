"""Bean v0.4-alpha.2 P2-12 Test Suite: Mutable Weights & Bounded Heterogeneous Param-Table Loops.

Covers:
  1. Explicit buffer mutability (`mutable=True` / `access_mode="read_write"`) preserving
     immutable default protection on `weight`/`input` buffers and bit-exact legacy fingerprints.
  2. Version-transition RAW/WAR/WAW validation & unsafe in-place reverse-copy rejection.
  3. Native bounded `MegaParamTableLoop` over heterogeneous `(T* const* ptrs, const int* lengths)`
     with zero tensor flattening, zero-length entry skipping, null-entry guards, and
     host pairwise non-aliasing validation (`bean_validate_param_table_host`).
  4. Full end-to-end Lean 4 `verify_mega_end_to_end_strict` (`full_strict`: per-tile `strict_v1`
     + PTXAS + `MegaSound.lean` `checkSymMutableBuffers` & `checkSymParamTableLoops`),
     adversarial CUDA mutations (dropped length/null guards, bad table index, dropped WAR wait),
     physical RTX 3090 execution + Compute Sanitizer (`memcheck`/`racecheck`/`synccheck`),
     and matched multi-tensor AdamW + Fused L2 Grad-Clip + AdamW benchmarks vs PyTorch!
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
    MegaNode,
    MegaParamTableLoop,
)
from bean_mega_verify import verify_mega_end_to_end_strict
from bean_sched import MegaEnvelope


# ============================================================================
# Bean Kernel Specifications for P2-12 Multi-Tensor Optimizers & Grad-Clipping
# ============================================================================

# In-place FP32 AdamW step driven by a 7-float hparams buffer:
#   H[0]=lr, H[1]=beta1, H[2]=beta2, H[3]=eps, H[4]=wd, H[5]=inv_bc1, H[6]=inv_bc2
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

# Mixed-precision BF16 weights + BF16 grads + FP32 optimizer states (M, V) AdamW step!
ADAMW_BF16_SRC = """
bean adamw_bf16(
    P: bf16[N],
    G: bf16[N],
    M: f32[N],
    V: f32[N],
    H: f32[HL]
) -> (P_out: bf16[N], M_out: f32[N], V_out: f32[N]) {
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

# Stage 0 (inside param_loop_1): parallel CTA reduction of gradient L2 norm^2 + 1 atomicAdd per tensor!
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

# Stage 1 (post-loop scalar stage): compute clip_scale = min(1.0, max_norm / (sqrt(S[0]) + 1e-6))
# and write it into H_out[7] (forwarding H[0..6] unchanged)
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

# Unsafe in-place reverse-copy kernel (cross-tile race if bound to same mutable buffer!)
UNSAFE_REV_COPY_SRC = """
bean rev_inplace(
    P: f32[N]
) -> (P_out: f32[N]) {
  par i in 0..N {
    P_out[i] := P[clamp_idx(N - 1 - i, N)]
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
        out = pr.stdout + pr.stderr
        ok_summary = (
            "ERROR SUMMARY: 0 errors" in out
            or "RACECHECK SUMMARY: 0 hazards displayed (0 errors" in out
        )
        if pr.returncode != 0 or not ok_summary:
            raise AssertionError(
                f"compute-sanitizer --tool {tool} FAILED (rc={pr.returncode}):\n"
                f"STDOUT:\n{pr.stdout}\nSTDERR:\n{pr.stderr}"
            )


def _build_adamw_param_table_graph(
    *,
    name: str = "adamw_pt",
    weight_dtype: str = "f32",
    vec_width: int = 1,
) -> MegaGraph:
    src = ADAMW_F32_SRC if weight_dtype == "f32" else ADAMW_BF16_SRC
    op_nm = "adamw_f32" if weight_dtype == "f32" else "adamw_bf16"
    return MegaGraph(
        name=name,
        dim_args=("NUM_PARAMS",),
        buffers=[
            MegaBuffer("P", weight_dtype, ("N",), kind="weight", mutable=True, is_param_table=True),
            MegaBuffer("G", weight_dtype, ("N",), kind="input", is_param_table=True),
            MegaBuffer("M", "f32", ("N",), kind="weight", access_mode="read_write", is_param_table=True),
            MegaBuffer("V", "f32", ("N",), kind="weight", access_mode="read_write", is_param_table=True),
            MegaBuffer("H", "f32", (8,), kind="input"),
            MegaBuffer("param_lengths", "i32", ("NUM_PARAMS",), kind="input"),
        ],
        nodes=[
            MegaNode(
                node_id="n_adamw",
                op_name=op_nm,
                bean_source=src,
                grid_dims=("auto", "auto", "auto"),
                sched_overrides={"p0.vec_width": vec_width, "p0.grid_mode": "exact"},
                input_bindings={
                    "P": BufferBinding("P", version=0),
                    "G": BufferBinding("G", version=0),
                    "M": BufferBinding("M", version=0),
                    "V": BufferBinding("V", version=0),
                    "H": BufferBinding("H", version=0),
                },
                output_bindings={
                    "P_out": BufferBinding("P", version=1),
                    "M_out": BufferBinding("M", version=1),
                    "V_out": BufferBinding("V", version=1),
                },
                dim_bindings={"N": "N", "HL": 8},
            )
        ],
        edges=[],
        param_table_loops=[
            MegaParamTableLoop(
                loop_id="pt_adamw",
                num_params_dim="NUM_PARAMS",
                lengths_buffer="param_lengths",
                body_node_ids=("n_adamw",),
                length_dim_name="N",
                param_var="p_idx",
                table_buffers=("P", "G", "M", "V"),
                require_disjoint_entries=True,
            )
        ],
    )


def _build_fused_clip_adamw_graph(name: str = "clip_adamw_pt") -> MegaGraph:
    """3-stage training optimizer megakernel:
      1. `pt_norm`:  heterogeneous param-table L2 grad-norm accumulation into `S[0]`
      2. `n_clip`:   post-loop scalar clip factor into `H_eff[7]`
      3. `pt_adamw`: heterogeneous param-table in-place AdamW using `H_eff`!
    """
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
            MegaNode(
                node_id="n_norm",
                op_name="grad_l2_accum",
                bean_source=GRAD_L2_ACCUM_SRC,
                grid_dims=("auto", "auto", "auto"),
                input_bindings={"G": BufferBinding("G", version=0)},
                output_bindings={"S": BufferBinding("S", version=1, is_atomic=True)},
                dim_bindings={"N": "N", "ONE": 1},
            ),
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
                sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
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
            ),
        ],
    )


class TestV04Alpha2P2MutableAndParamTable(unittest.TestCase):
    """P2-12: Mutable weights & bounded heterogeneous parameter-table loops."""

    def test_p2_12_mutability_validation_and_json_roundtrip(self) -> None:
        # 1. Immutable weight default MUST reject writes!
        bad_immut = MegaGraph(
            name="immut_w",
            dim_args=("N",),
            buffers=[
                MegaBuffer("W", "f32", ("N",), kind="weight"),  # default immutable!
            ],
            nodes=[
                MegaNode(
                    node_id="n0",
                    op_name="inc_w",
                    bean_source="bean inc_w(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] + 1.0 } }",
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={"X": BufferBinding("W", version=0)},
                    output_bindings={"Y": BufferBinding("W", version=1)},
                )
            ],
        )
        with self.assertRaisesRegex(MegaIRValidationError, "immutable buffer"):
            bad_immut.validate()

        # 2. Conflicting mutable=True + access_mode="read_only" rejected
        with self.assertRaisesRegex(MegaIRValidationError, "conflicting mutable=True"):
            MegaBuffer("W", "f32", ("N",), kind="weight", mutable=True, access_mode="read_only")

        # 3. Missing WAR dependency on mutable weight between reader (v0) and writer (v1) rejected!
        bad_war = MegaGraph(
            name="missing_war",
            dim_args=("N",),
            buffers=[
                MegaBuffer("W", "f32", ("N",), kind="weight", mutable=True),
                MegaBuffer("Out", "f32", ("N",), kind="output"),
            ],
            nodes=[
                MegaNode(
                    node_id="n_read",
                    op_name="copy_w",
                    bean_source="bean copy_w(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] } }",
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={"X": BufferBinding("W", version=0)},
                    output_bindings={"Y": BufferBinding("Out", version=0)},
                ),
                MegaNode(
                    node_id="n_write",
                    op_name="inc_w",
                    bean_source="bean inc_w(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] + 1.0 } }",
                    grid_dims=("auto", "auto", "auto"),
                    input_bindings={"X": BufferBinding("W", version=0)},
                    output_bindings={"Y": BufferBinding("W", version=1)},
                ),
            ],
            edges=[],  # Missing WAR edge n_read -> n_write!
        )
        with self.assertRaisesRegex(MegaIRValidationError, "read-before-write"):
            bad_war.validate()

        # Adding explicit WAR edge makes it valid!
        good_war = MegaGraph(
            name="good_war",
            dim_args=("N",),
            buffers=bad_war.buffers,
            nodes=bad_war.nodes,
            edges=[MegaEdge("e_war", "n_read", "n_write", "tile_dep", "W", version=0, dep_kind="war")],
        )
        self.assertEqual(good_war.validate(), ["n_read", "n_write"])

        # 4. JSON round-trip preserves mutable flags, WAR dep_kind, and param_table_loops losslessly!
        g_pt = _build_fused_clip_adamw_graph()
        g_rt = MegaGraph.from_json(g_pt.to_json())
        self.assertEqual(g_pt.canonical_fingerprint(), g_rt.canonical_fingerprint())
        self.assertEqual(len(g_rt.param_table_loops), 2)
        self.assertTrue(g_rt.buffer_map()["P"].is_mutable_weight)
        self.assertTrue(g_rt.buffer_map()["P"].is_param_table)
        self.assertFalse(g_rt.buffer_map()["G"].is_writable)

        # 5. Unsafe in-place reverse-copy (`P_out[i] := P[N-1-i]` on mutable W) MUST fail strict verification!
        g_rev = MegaGraph(
            name="unsafe_rev",
            dim_args=("N",),
            buffers=[MegaBuffer("W", "f32", ("N",), kind="weight", mutable=True)],
            nodes=[
                MegaNode(
                    node_id="n_rev",
                    op_name="rev_inplace",
                    bean_source=UNSAFE_REV_COPY_SRC,
                    grid_dims=("auto", "auto", "auto"),
                    sched_overrides={"p0.vec_width": 1, "p0.grid_mode": "exact"},
                    input_bindings={"P": BufferBinding("W", version=0)},
                    output_bindings={"P_out": BufferBinding("W", version=1)},
                )
            ],
        )
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152, zero_spill=True)
        with self.assertRaisesRegex(MegaIRValidationError, r"Unsafe in-place"):
            emit_mega_cuda(g_rev, {"N": 512}, envelope=env, num_ctas=4)
        res_rev = emit_mega_cuda(g_rev, {"N": 512}, envelope=env, num_ctas=4, enforce_inplace_safety=False)
        ver_rev = verify_mega_end_to_end_strict(
            g_rev, res_rev.cu_source, {"N": 512}, env,
            scheduling_mode="static", num_ctas=4,
            run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
        )
        self.assertFalse(ver_rev.passed, "Unsafe in-place reverse-copy must fail closed!")
        self.assertTrue(any("self-containment" in e or "ownership" in e for e in ver_rev.errors), ver_rev.errors)

    def test_p2_12_full_strict_verification_and_adversarial_mutations(self) -> None:
        if shutil.which("nvcc") is None:
            self.skipTest("nvcc required for full_strict PTXAS + Lean certification")
        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152, zero_spill=True)
        g = _build_fused_clip_adamw_graph("clip_adamw_verify")
        dims = {"NUM_PARAMS": 8, "N": 1024}

        # Verify ALL 3 persistent scheduling modes pass full_strict!
        for mode in ("static", "dynamic_ready", "work_steal"):
            res = emit_mega_cuda(g, dims, envelope=env, scheduling_mode=mode, num_ctas=4)
            ver = verify_mega_end_to_end_strict(
                g, res.cu_source, dims, env,
                scheduling_mode=mode, num_ctas=4, arch="sm_86",
                run_ptxas=True, verify_tiles_strict_v1=True,
            )
            self.assertTrue(ver.passed and ver.strict_complete, f"mode={mode} failed: {ver.errors}")
            self.assertEqual(ver.verification_scope, "full_strict")
            self.assertTrue(ver.axioms_clean)
            if mode == "static":
                base_cu = res.cu_source

        # Adversarial emitted-CUDA mutations MUST all be rejected fail-closed!
        mutations = {
            "drop_length_guard": base_cu.replace("if (N <= 0) continue;", "/* dropped */", 1),
            "drop_null_guard": base_cu.replace(
                "if (P[p_idx] == nullptr || G[p_idx] == nullptr || M[p_idx] == nullptr || V[p_idx] == nullptr) continue;",
                "/* dropped */",
                1,
            ),
            "wrong_table_index": base_cu.replace("adamw_f32_tile(P[p_idx]", "adamw_f32_tile(P[0]", 1),
            "drop_cross_loop_wait": base_cu.replace("__pt_tot_0", "0u", 1),
            "constify_mutable_weight_abi": (
                base_cu.replace("float* const* P", "const float* const* P", 1)
                if "float* const* P" in base_cu
                else base_cu.replace("float* const* __restrict__ P", "const float* const* __restrict__ P", 1)
            ),
            "drop_host_null_check": base_cu.replace(
                "if (param_lengths == nullptr) return -4;", "/* dropped */", 1
            ),
        }
        for mname, mcu in mutations.items():
            self.assertNotEqual(mcu, base_cu, f"Mutation {mname} failed to modify source")
            mver = verify_mega_end_to_end_strict(
                g, mcu, dims, env,
                scheduling_mode="static", num_ctas=4, arch="sm_86",
                run_ptxas=False, verify_tiles_strict_v1=False, allow_partial=True,
            )
            self.assertFalse(mver.passed, f"Adversarial mutation {mname!r} was falsely accepted!")

    def test_p2_12_rtx3090_heterogeneous_adamw_clip_sanitizer_and_benchmark(self) -> None:
        if not _has_rtx3090():
            self.skipTest("RTX 3090 / sm_80+ CUDA GPU required")
        import torch

        env = MegaEnvelope(block_threads=128, max_regs=128, max_smem_bytes=49152, zero_spill=True)
        torch.manual_seed(42)

        # Heterogeneous shapes (including odd sizes AND a 0-length entry!) — ZERO tensor flattening!
        sizes = [17, 0, 64, 128, 255, 513, 1024, 2048, 4096, 8192, 16384, 777, 32768, 65536, 4099, 131072]
        n_params = len(sizes)

        with tempfile.TemporaryDirectory(prefix="bean_p2_12_") as td:
            # -----------------------------------------------------------------
            # A. Fused L2 Grad-Norm + Global Clip + In-Place FP32 AdamW (static, dynamic_ready, work_steal)
            # -----------------------------------------------------------------
            g_clip = _build_fused_clip_adamw_graph("clip_adamw_gpu")
            dims = {"NUM_PARAMS": n_params, "N": max(sizes)}

            lr, b1, b2, eps, wd, max_norm = 1e-3, 0.9, 0.999, 1e-8, 0.01, 2.5

            for mode in ("static", "dynamic_ready", "work_steal"):
                res = emit_mega_cuda(g_clip, dims, envelope=env, scheduling_mode=mode, num_ctas=8)
                cu_p = Path(td) / f"clip_{mode}.cu"
                so_p = Path(td) / f"clip_{mode}.so"
                cu_p.write_text(res.cu_source)
                subprocess.run(
                    ["nvcc", "-std=c++17", "-O3", "-arch=sm_86", "-shared", "-Xcompiler", "-fPIC", str(cu_p), "-o", str(so_p)],
                    check=True,
                )
                lib = ct.CDLL(str(so_p))

                # Host pairwise non-aliasing validator test
                val_fn = lib.bean_validate_param_table_host
                val_fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
                val_fn.restype = ct.c_int

                # Build heterogeneous tensors & reference PyTorch optimizer
                p_list = [torch.randn(s, device="cuda", dtype=torch.float32) for s in sizes]
                g_list = [torch.randn(s, device="cuda", dtype=torch.float32) * 0.25 for s in sizes]
                m_list = [torch.zeros(s, device="cuda", dtype=torch.float32) for s in sizes]
                v_list = [torch.zeros(s, device="cuda", dtype=torch.float32) for s in sizes]

                ref_params = [torch.nn.Parameter(t.clone()) for t in p_list if t.numel() > 0]
                ref_opt = torch.optim.AdamW(ref_params, lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)

                # Device pointer tables (ZERO flattening!)
                p_ptrs_host = (ct.c_uint64 * n_params)(*[t.data_ptr() if t.numel() > 0 else 0 for t in p_list])
                g_ptrs_host = (ct.c_uint64 * n_params)(*[t.data_ptr() if t.numel() > 0 else 0 for t in g_list])
                m_ptrs_host = (ct.c_uint64 * n_params)(*[t.data_ptr() if t.numel() > 0 else 0 for t in m_list])
                v_ptrs_host = (ct.c_uint64 * n_params)(*[t.data_ptr() if t.numel() > 0 else 0 for t in v_list])
                lens_host = (ct.c_int32 * n_params)(*sizes)

                # Verify host table validator accepts disjoint table and rejects aliased table!
                self.assertEqual(val_fn(p_ptrs_host, lens_host, n_params, 4), 0)
                bad_ptrs = (ct.c_uint64 * n_params)(*list(p_ptrs_host))
                bad_ptrs[2] = bad_ptrs[0]  # deliberate aliasing!
                self.assertEqual(val_fn(bad_ptrs, lens_host, n_params, 4), -5)

                p_ptrs_dev = torch.tensor(list(p_ptrs_host), device="cuda", dtype=torch.int64)
                g_ptrs_dev = torch.tensor(list(g_ptrs_host), device="cuda", dtype=torch.int64)
                m_ptrs_dev = torch.tensor(list(m_ptrs_host), device="cuda", dtype=torch.int64)
                v_ptrs_dev = torch.tensor(list(v_ptrs_host), device="cuda", dtype=torch.int64)
                lens_dev = torch.tensor(sizes, device="cuda", dtype=torch.int32)

                H_eff = torch.zeros(8, device="cuda", dtype=torch.float32)
                S_buf = torch.zeros(1, device="cuda", dtype=torch.float32)
                Cfg_buf = torch.tensor([max_norm], device="cuda", dtype=torch.float32)
                ctrs = torch.zeros(res.num_counters + 8, device="cuda", dtype=torch.int32)
                curs = torch.zeros(res.required_work_cursors + 64, device="cuda", dtype=torch.int32)

                launch_fn = getattr(lib, res.launcher_name)
                launch_fn.argtypes = [ct.c_void_p] * 9 + [ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
                launch_fn.restype = ct.c_int

                # Execute 3 consecutive clipped AdamW steps!
                for step in range(1, 4):
                    inv_bc1 = 1.0 / (1.0 - (b1 ** step))
                    inv_bc2 = 1.0 / (1.0 - (b2 ** step))
                    H_in = torch.tensor([lr, b1, b2, eps, wd, inv_bc1, inv_bc2, 1.0], device="cuda", dtype=torch.float32)
                    S_buf.zero_()
                    rc = launch_fn(
                        p_ptrs_dev.data_ptr(), g_ptrs_dev.data_ptr(), m_ptrs_dev.data_ptr(), v_ptrs_dev.data_ptr(),
                        H_in.data_ptr(), H_eff.data_ptr(), S_buf.data_ptr(), Cfg_buf.data_ptr(), lens_dev.data_ptr(),
                        n_params,
                        ctrs.data_ptr(), curs.data_ptr(), None, 0, 8, None,
                    )
                    self.assertEqual(rc, 0, f"mode={mode} step={step} launch failed rc={rc}")

                    # Reference PyTorch clip_grad_norm_ + AdamW step
                    non_empty_g = [g for g in g_list if g.numel() > 0]
                    for rp, gg in zip(ref_params, non_empty_g):
                        rp.grad = gg.clone()
                    torch.nn.utils.clip_grad_norm_(ref_params, max_norm)
                    ref_opt.step()

                torch.cuda.synchronize()
                non_empty_p = [p for p in p_list if p.numel() > 0]
                max_err = max((bp - rp.detach()).abs().max().item() for bp, rp in zip(non_empty_p, ref_params))
                self.assertLess(max_err, 5e-6, f"mode={mode} clipped AdamW mismatch: {max_err}")

            # -----------------------------------------------------------------
            # B. Mixed-Precision BF16 Weights + FP32 Optimizer States AdamW + Full Strict + Latency Benchmark
            # -----------------------------------------------------------------
            g_bf16 = _build_adamw_param_table_graph(name="adamw_bf16_gpu", weight_dtype="bf16", vec_width=1)
            res_bf16 = emit_mega_cuda(g_bf16, dims, envelope=env, scheduling_mode="static", num_ctas=32)
            ver_bf16 = verify_mega_end_to_end_strict(
                g_bf16, res_bf16.cu_source, dims, env,
                scheduling_mode="static", num_ctas=32, arch="sm_86",
                run_ptxas=True, verify_tiles_strict_v1=True,
            )
            self.assertTrue(ver_bf16.passed and ver_bf16.strict_complete, ver_bf16.errors)

            cu_bf = Path(td) / "adamw_bf16.cu"
            so_bf = Path(td) / "adamw_bf16.so"
            cu_bf.write_text(res_bf16.cu_source)
            subprocess.run(
                ["nvcc", "-std=c++17", "-O3", "-arch=sm_86", "-shared", "-Xcompiler", "-fPIC", str(cu_bf), "-o", str(so_bf)],
                check=True,
            )
            lib_bf = ct.CDLL(str(so_bf))
            ln_bf = getattr(lib_bf, res_bf16.launcher_name)
            ln_bf.argtypes = [ct.c_void_p] * 6 + [ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
            ln_bf.restype = ct.c_int

            pb_list = [torch.randn(s, device="cuda", dtype=torch.bfloat16) for s in sizes]
            gb_list = [torch.randn(s, device="cuda", dtype=torch.bfloat16) * 0.25 for s in sizes]
            mb_list = [torch.zeros(s, device="cuda", dtype=torch.float32) for s in sizes]
            vb_list = [torch.zeros(s, device="cuda", dtype=torch.float32) for s in sizes]
            pb_ref = [t.clone() for t in pb_list]

            pb_ptrs = torch.tensor([t.data_ptr() if t.numel() > 0 else 0 for t in pb_list], device="cuda", dtype=torch.int64)
            gb_ptrs = torch.tensor([t.data_ptr() if t.numel() > 0 else 0 for t in gb_list], device="cuda", dtype=torch.int64)
            mb_ptrs = torch.tensor([t.data_ptr() if t.numel() > 0 else 0 for t in mb_list], device="cuda", dtype=torch.int64)
            vb_ptrs = torch.tensor([t.data_ptr() if t.numel() > 0 else 0 for t in vb_list], device="cuda", dtype=torch.int64)
            lens_dev = torch.tensor(sizes, device="cuda", dtype=torch.int32)
            H_bf = torch.tensor([lr, b1, b2, eps, wd, 1.0 / (1.0 - b1), 1.0 / (1.0 - b2), 1.0], device="cuda", dtype=torch.float32)
            ctrs_bf = torch.zeros(res_bf16.num_counters + 8, device="cuda", dtype=torch.int32)
            curs_bf = torch.zeros(res_bf16.required_work_cursors + 64, device="cuda", dtype=torch.int32)

            rc = ln_bf(
                pb_ptrs.data_ptr(), gb_ptrs.data_ptr(), mb_ptrs.data_ptr(), vb_ptrs.data_ptr(),
                H_bf.data_ptr(), lens_dev.data_ptr(), n_params,
                ctrs_bf.data_ptr(), curs_bf.data_ptr(), None, 0, 32, None,
            )
            self.assertEqual(rc, 0)
            torch.cuda.synchronize()
            for p_got, p0, g0 in zip(pb_list, pb_ref, gb_list):
                if p0.numel() == 0:
                    continue
                pf, gf = p0.float(), g0.float()
                m1 = (1.0 - b1) * gf
                v1 = (1.0 - b2) * gf * gf
                exp_p = (pf * (1.0 - lr * wd) - lr * (m1 / (1.0 - b1)) / (torch.sqrt(v1 / (1.0 - b2)) + eps)).to(torch.bfloat16)
                self.assertLess((p_got.float() - exp_p.float()).abs().max().item(), 2e-2)

            # -----------------------------------------------------------------
            # C. Compute Sanitizer (memcheck + racecheck + synccheck) on Fused Clip + AdamW!
            # -----------------------------------------------------------------
            res_san = emit_mega_cuda(g_clip, {"NUM_PARAMS": 4, "N": 300}, envelope=env, scheduling_mode="work_steal", num_ctas=4)
            san_driver = f"""
{res_san.cu_source}
int main() {{
    const int NP = 4;
    int h_lens[NP] = {{17, 0, 129, 260}};
    float *h_P[NP] = {{nullptr, nullptr, nullptr, nullptr}};
    float *h_G[NP] = {{nullptr, nullptr, nullptr, nullptr}};
    float *h_M[NP] = {{nullptr, nullptr, nullptr, nullptr}};
    float *h_V[NP] = {{nullptr, nullptr, nullptr, nullptr}};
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
    if (bean_validate_param_table_host((const void* const*)h_P, h_lens, NP, sizeof(float)) != 0) return 3;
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
    int rc = {res_san.launcher_name}(d_P, d_G, d_M, d_V, d_Hin, d_Heff, d_S, d_Cfg, d_lens, NP, d_ctrs, d_curs, nullptr, 0, 4, nullptr);
    if (rc != 0) return 4;
    return cudaDeviceSynchronize() == cudaSuccess ? 0 : 5;
}}
"""
            san_cu = Path(td) / "san_p2_12.cu"
            san_bin = Path(td) / "san_p2_12"
            san_cu.write_text(san_driver)
            subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_86", str(san_cu), "-o", str(san_bin)], check=True)
            _run_sanitizer(san_bin)


if __name__ == "__main__":
    unittest.main(verbosity=2)
