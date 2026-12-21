#!/usr/bin/env python3
"""Drop-In Framework Integration Examples for Bean (`torch.ops.bean.*` & Bundles).

Demonstrates three production integration patterns:
  1. HuggingFace `nn.Module` drop-in replacement:
       - `BeanRMSNorm` (backed by compiled `rmsnorm_fwd` + `rmsnorm_bwd` via `torch.ops.bean.*`)
       - `BeanBF16LinearGELU` (backed by `bf16_linear_gelu.bean` via `torch.ops.bean.*`)
       - Executed inside `@torch.compile(fullgraph=True, dynamic=True)` with full autograd!
  2. Axolotl-style training loop drop-in:
       - Fused DPO preference loss (`torch.ops.bean.demo_dpo_loss`)
       - Fused AdamW parameter update (`torch.ops.bean.demo_adamw_step`)
  3. vLLM-style inference block + standalone `.cuh` / `.so` bundle export:
       - Batched Grouped-Query FlashAttention (`gqa_flash_attn.bean`) + Fused SwiGLU MLP
         (`fused_swiglu_linear.bean`) via `torch.ops.bean.*`
       - Multi-dtype standalone `.cuh` (CUDA) and `.so` (CPU) Pareto bundle export via
         `bean_bundle` for zero-Python C++/vLLM custom-op integration!
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from typing import Tuple

import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from bean_ast import parse_bean_file, parse_bean_source
from bean_bundle import build_default_pareto_archive, export_cuh_bundle, export_so_bundle
from bean_torch_ops import register_bean_op


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            if torch.cuda.get_device_capability(idx) >= (7, 0):
                return torch.device("cuda", idx)
    return torch.device("cpu")


# ============================================================================
# 1. HuggingFace-Style `nn.Module` Drop-In Layer (`torch.ops.bean.*` + `torch.compile`)
# ============================================================================

_RMSNORM_FWD_BEAN = """
bean demo_rmsnorm_fwd(
    X: f32[R, D],
    W: f32[D],
    eps: f32
) -> (Y: f32[R, D]) {
  par r in 0..R {
    let ss = tile_fold d in 0..D using Sum { X[r, d] * X[r, d] }
    let inv_rms = rsqrt(ss / f32(D) + eps)
    par d in 0..D {
      Y[r, d] := X[r, d] * inv_rms * W[d]
    }
  }
}
"""


class BeanRMSNorm(nn.Module):
    """Drop-in HuggingFace RMSNorm backed by native Bean forward + backward kernels."""

    def __init__(self, hidden_size: int, eps: float = 1e-5, op_name: str = "demo_hf_rmsnorm"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.eps = float(eps)
        fwd_prog = parse_bean_source(_RMSNORM_FWD_BEAN)
        bwd_prog = parse_bean_file(str(_REPO_ROOT / "examples" / "rmsnorm_bwd.bean"))
        self._op = register_bean_op(fwd_prog, op_name=op_name, bwd_prog=bwd_prog)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x2d = hidden_states.reshape(-1, orig_shape[-1]).contiguous()
        y2d = self._op(x2d, self.weight, self.eps)
        return y2d.reshape(orig_shape)


class BeanBF16LinearGELU(nn.Module):
    """Drop-in HuggingFace BF16 Linear + Exact ERF-GELU layer via `torch.ops.bean.*`."""

    def __init__(self, in_features: int, out_features: int, op_name: str = "demo_hf_bf16_linear_gelu"):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=torch.bfloat16) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16))
        prog = parse_bean_file(str(_REPO_ROOT / "examples" / "bf16_linear_gelu.bean"))
        self._op = register_bean_op(prog, op_name=op_name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        y2d = self._op(x2d, self.weight, self.bias)
        return y2d.reshape(*orig_shape[:-1], self.weight.shape[0])


class BeanHFTransformerFFN(nn.Module):
    """HuggingFace-style Pre-Norm + BF16 Linear+GELU sub-block."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.norm = BeanRMSNorm(hidden_size)
        self.fc1 = BeanBF16LinearGELU(hidden_size, intermediate_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = self.norm(hidden_states)
        return self.fc1(h.to(torch.bfloat16))


def run_huggingface_demo(device: torch.device) -> None:
    print(f"[1/3] HuggingFace nn.Module + torch.compile demo on {device}")
    torch.manual_seed(0)
    B, T, D, F = 2, 16, 64, 128
    block = BeanHFTransformerFFN(D, F).to(device)
    compiled_block = torch.compile(block, fullgraph=True, dynamic=True)

    x = torch.randn(B, T, D, device=device, dtype=torch.float32, requires_grad=True)
    y = compiled_block(x)
    loss = y.float().pow(2).mean()
    loss.backward()

    # Compare against pure PyTorch reference
    x_ref = x.detach().clone().requires_grad_(True)
    w_norm = block.norm.weight.detach().clone().requires_grad_(True)
    w_fc = block.fc1.weight.detach().clone().requires_grad_(True)
    b_fc = block.fc1.bias.detach().clone().requires_grad_(True)
    h_ref = x_ref * torch.rsqrt(x_ref.pow(2).mean(dim=-1, keepdim=True) + block.norm.eps) * w_norm
    z_ref = torch.nn.functional.linear(h_ref.to(torch.bfloat16).float(), w_fc.float(), b_fc.float())
    y_ref = torch.nn.functional.gelu(z_ref, approximate="none").to(torch.bfloat16)
    loss_ref = y_ref.float().pow(2).mean()
    loss_ref.backward()

    fwd_err = (y.float() - y_ref.float()).abs().max().item()
    grad_err = (x.grad - x_ref.grad).abs().max().item()
    print(f"      output shape={tuple(y.shape)}, fwd_max_err={fwd_err:.2e}, dX_max_err={grad_err:.2e}")
    assert fwd_err < 2e-2 and grad_err < 2e-2


# ============================================================================
# 2. Axolotl-Style Fused DPO Loss + Fused AdamW Optimizer Step
# ============================================================================

_DPO_LOSS_BEAN = """
bean demo_dpo_loss(
    pi_w: f32[N],
    pi_l: f32[N],
    ref_w: f32[N],
    ref_l: f32[N],
    beta: f32
) -> (loss: f32[N], margin: f32[N]) {
  par i in 0..N {
    let m = beta * ((pi_w[i] - ref_w[i]) - (pi_l[i] - ref_l[i]))
    margin[i] := m
    loss[i] := -logsigmoid(m)
  }
}
"""

_ADAMW_STEP_BEAN = """
bean demo_adamw_step(
    W: f32[N],
    G: f32[N],
    M: f32[N],
    V: f32[N],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
    bc1: f32,
    bc2: f32
) -> (W_out: f32[N], M_out: f32[N], V_out: f32[N]) {
  par i in 0..N {
    let g = G[i]
    let m = beta1 * M[i] + (1.0 - beta1) * g
    let v = beta2 * V[i] + (1.0 - beta2) * g * g
    let m_hat = m / bc1
    let v_hat = v / bc2
    W_out[i] := W[i] * (1.0 - lr * wd) - lr * m_hat / (sqrt(v_hat) + eps)
    M_out[i] := m
    V_out[i] := v
  }
}
"""


class BeanFusedAdamW:
    """Axolotl-style drop-in fused AdamW optimizer powered by `torch.ops.bean.*`."""

    def __init__(self, params, lr: float = 1e-3, betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01):
        self.params = list(params)
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.wd = float(weight_decay)
        self.step_count = 0
        self.state = {}
        self._step_op = register_bean_op(parse_bean_source(_ADAMW_STEP_BEAN), op_name="demo_axolotl_adamw")

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        bc1 = 1.0 - (self.beta1 ** self.step_count)
        bc2 = 1.0 - (self.beta2 ** self.step_count)
        for p in self.params:
            if p.grad is None:
                continue
            flat_p = p.data.reshape(-1).contiguous()
            flat_g = p.grad.data.reshape(-1).contiguous()
            st = self.state.get(p)
            if st is None:
                st = {
                    "m": torch.zeros_like(flat_p),
                    "v": torch.zeros_like(flat_p),
                }
                self.state[p] = st
            w_new, m_new, v_new = self._step_op(
                flat_p, flat_g, st["m"], st["v"],
                self.lr, self.beta1, self.beta2, self.eps, self.wd, bc1, bc2,
            )
            p.data.copy_(w_new.reshape_as(p.data))
            st["m"] = m_new
            st["v"] = v_new


def run_axolotl_demo(device: torch.device) -> None:
    print(f"[2/3] Axolotl-style Fused DPO Loss + Fused AdamW demo on {device}")
    torch.manual_seed(1)
    dpo_op = register_bean_op(parse_bean_source(_DPO_LOSS_BEAN), op_name="demo_axolotl_dpo")

    # Small policy head producing chosen/rejected log-probs
    feat_w = torch.randn(32, 16, device=device)
    feat_l = torch.randn(32, 16, device=device)
    ref_w = torch.randn(32, device=device)
    ref_l = torch.randn(32, device=device)

    w_bean = nn.Parameter(torch.randn(16, device=device) * 0.1)
    w_ref = nn.Parameter(w_bean.detach().clone())

    opt_bean = BeanFusedAdamW([w_bean], lr=1e-2, weight_decay=0.01)
    opt_ref = torch.optim.AdamW([w_ref], lr=1e-2, weight_decay=0.01)

    for _ in range(3):
        w_bean.grad = None
        loss_b, margin_b = dpo_op(feat_w @ w_bean, feat_l @ w_bean, ref_w, ref_l, 0.1)
        loss_b.mean().backward()
        opt_bean.step()

        opt_ref.zero_grad()
        m_r = 0.1 * (((feat_w @ w_ref) - ref_w) - ((feat_l @ w_ref) - ref_l))
        (-torch.nn.functional.logsigmoid(m_r)).mean().backward()
        opt_ref.step()

    w_err = (w_bean.detach() - w_ref.detach()).abs().max().item()
    print(f"      3-step DPO+AdamW weight parity max_err={w_err:.2e}, mean_margin={margin_b.mean().item():.4f}")
    assert w_err < 1e-5


# ============================================================================
# 3. vLLM-Style GQA Attention + Fused SwiGLU MLP + Standalone `.cuh`/`.so` Export
# ============================================================================

def run_vllm_demo(device: torch.device) -> None:
    print(f"[3/3] vLLM-style GQA Attention + Fused SwiGLU MLP + Bundle Export on {device}")
    torch.manual_seed(2)
    gqa_prog = parse_bean_file(str(_REPO_ROOT / "examples" / "gqa_flash_attn.bean"))
    mlp_prog = parse_bean_file(str(_REPO_ROOT / "examples" / "fused_swiglu_linear.bean"))

    gqa_op = register_bean_op(gqa_prog, op_name="demo_vllm_gqa_attn")
    mlp_op = register_bean_op(mlp_prog, op_name="demo_vllm_swiglu_mlp")

    B, H, H_kv, N, D = 1, 4, 2, 32, 32
    Q = torch.randn(B, H, N, D, device=device)
    K = torch.randn(B, H_kv, N, D, device=device)
    V = torch.randn(B, H_kv, N, D, device=device)
    head_scale = torch.full((H,), D ** -0.5, device=device)

    with torch.no_grad():
        O, LSE = gqa_op(Q, K, V, head_scale, 1, H // H_kv)
        # Flatten heads into [B*N, H*D] and pass through fused dual-projection SwiGLU MLP
        hidden = O.transpose(1, 2).reshape(B * N, H * D).contiguous()
        Wgate = torch.randn(2 * H * D, H * D, device=device) * 0.02
        Wup = torch.randn(2 * H * D, H * D, device=device) * 0.02
        Bgate = torch.zeros(2 * H * D, device=device)
        Bup = torch.zeros(2 * H * D, device=device)
        mlp_out = mlp_op(hidden, Wgate, Wup, Bgate, Bup)

    # Export standalone `.cuh` (CUDA header) and `.so` (CPU shared library) bundles
    with tempfile.TemporaryDirectory(prefix="bean_vllm_bundle_") as td:
        td_p = Path(td)
        cuda_arch = build_default_pareto_archive(
            gqa_prog, target="cuda", dtypes=("f32", "bf16"), mode_specs=[{"causal": 1}, {"causal": 0}]
        )
        cuh_path = export_cuh_bundle(cuda_arch, td_p / "vllm_gqa_flash_attn.cuh")
        cpu_arch = build_default_pareto_archive(mlp_prog, target="cpu", dtypes=("f32",))
        so_artifacts = export_so_bundle(cpu_arch, td_p / "cpu_mlp_bundle")
        assert cuh_path.is_file() and cuh_path.stat().st_size > 1000
        assert so_artifacts.binary_path is not None and so_artifacts.binary_path.is_file()
        print(
            f"      GQA out={tuple(O.shape)}, LSE={tuple(LSE.shape)}, MLP out={tuple(mlp_out.shape)} | "
            f"exported .cuh ({cuh_path.stat().st_size} B) & .so ({so_artifacts.binary_path.stat().st_size} B)"
        )


def main() -> None:
    dev = _select_device()
    run_huggingface_demo(dev)
    run_axolotl_demo(dev)
    run_vllm_demo(dev)
    print("ALL INTEGRATION DEMOS PASSED!")


if __name__ == "__main__":
    main()
