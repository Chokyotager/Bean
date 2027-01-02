#!/usr/bin/env python3
"""Bean v0.7 M1.3 — Composable Higher-Order Automatic Differentiation Tests."""

from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_exec
from bean_ad import (
    CustomDiffRegistry,
    CustomDiffRule,
    DerivativeKind,
    DerivativeProvenanceError,
    bptt_linear_recurrence,
    build_maml_inner_update_bean,
    grad_of_grad,
    hvp,
    jvp,
    nth_order_jvp,
    reverse_over_forward,
    vjp,
)
from bean_ast import BinOp, NumLit, UnaryOp


def test_higher_order_all_modes_on_nonlinear_bean_program() -> None:
    """Verify vjp(vjp), hvp (jvp(vjp)), rev-over-fwd (vjp(jvp)), and 3rd-order JVP natively via bean_exec!"""
    # f(x) = x^3 + exp(x) -> f'(x) = 3x^2 + exp(x), f''(x) = 6x + exp(x), f'''(x) = 6 + exp(x)
    src = (
        "bean cubic_exp(X: f32[N]) -> (Y: f32[N]) {\n"
        "  par i in 0..N {\n"
        "    let x = X[i]\n"
        "    Y[i] := x * x * x + exp(x)\n"
        "  }\n"
        "}\n"
    )
    xs = [-1.0, 0.0, 0.5, 1.25]
    vs = [1.0, -2.0, 0.5, 3.0]
    ones = [1.0] * len(xs)
    N = len(xs)

    # 1. Forward-mode JVP
    j1 = jvp(src)
    assert j1.provenance.is_exact
    with bean_exec.compile(j1.jvp_program, target="cpu").load() as h:
        r = h.execute({"X": xs, "t_X": vs}, dims={"N": N})
        ref = [(3.0 * x * x + math.exp(x)) * v for x, v in zip(xs, vs)]
        assert max(abs(a - b) for a, b in zip(r.outputs["t_Y"], ref)) < 1e-4

    # 2. Forward-over-reverse HVP: H @ v = (6x + exp(x)) * v
    v1, h1 = hvp(src)
    assert h1.provenance.is_exact and h1.provenance.order == 2 and h1.provenance.mode_chain == ("vjp", "jvp")
    with bean_exec.compile(h1.jvp_program, target="cpu").load() as h:
        r = h.execute({"X": xs, "dY": ones, "t_X": vs}, dims={"N": N})
        ref_hvp = [(6.0 * x + math.exp(x)) * v for x, v in zip(xs, vs)]
        t_out_name = h1.tangent_outputs[0]
        assert max(abs(a - b) for a, b in zip(r.outputs[t_out_name], ref_hvp)) < 1e-4

    # 3. Reverse-over-reverse: bean_grad(bean_grad(src))!
    g1, g2 = grad_of_grad(src)
    assert g2.provenance.is_exact and g2.provenance.order == 2 and g2.provenance.mode_chain == ("vjp", "vjp")
    with bean_exec.compile(g2.backward_program, target="cpu").load() as h:
        # Upstream cotangent for dX is `vs` -> computes H^T @ vs = (6x + exp(x)) * vs!
        cot_name = g2.grad_result.cotangent_inputs[0]
        r = h.execute({"X": xs, "dY": ones, cot_name: vs}, dims={"N": N})
        g_out_name = g2.grad_result.grad_outputs[0]
        assert max(abs(a - b) for a, b in zip(r.outputs[g_out_name], ref_hvp)) < 1e-4

    # 4. Reverse-over-forward: vjp(jvp(src))
    jf, vof = reverse_over_forward(src)
    assert vof.provenance.order == 2 and vof.provenance.mode_chain == ("jvp", "vjp")
    with bean_exec.compile(vof.backward_program, target="cpu").load() as h:
        cot_name = vof.grad_result.cotangent_inputs[0]
        r = h.execute({"X": xs, "t_X": vs, cot_name: ones}, dims={"N": N})
        g_out_name = vof.grad_result.grad_outputs[0]
        assert max(abs(a - b) for a, b in zip(r.outputs[g_out_name], ref_hvp)) < 1e-4

    # 5. Third-order forward-mode derivative: d^3/dx^3 (x^3 + exp(x)) = 6 + exp(x)
    j3 = nth_order_jvp(src, order=3, wrt=["X"])
    assert j3.provenance.order == 3
    inp3 = {"X": xs}
    for tn in j3.tangent_inputs:
        inp3[tn] = ones
    # Also supply any intermediate tangent inputs added in earlier orders
    for p in j3.jvp_program.inputs:
        if p.name not in inp3:
            inp3[p.name] = ones
    with bean_exec.compile(j3.jvp_program, target="cpu").load() as h:
        r3 = h.execute(inp3, dims={"N": N})
        ref3 = [6.0 + math.exp(x) for x in xs]
        assert max(abs(a - b) for a, b in zip(r3.outputs[j3.tangent_outputs[0]], ref3)) < 1e-3

    print("  [PASS] Higher-order AD: JVP, HVP (fwd-over-rev), grad_of_grad (rev-over-rev), rev-over-fwd, 3rd-order JVP")


def test_maml_differentiable_inner_loop_and_pytorch_parity() -> None:
    """Verify MAML/TTT inner gradient-descent step differentiated to 1st & 2nd order against PyTorch!"""
    p_maml = build_maml_inner_update_bean("maml_step")
    g1, g2 = grad_of_grad(p_maml, wrt_first=["W"], wrt_second=["W"])

    W = [0.5, -1.0, 2.0, 0.25]
    X_tr = [1.0, 0.5, -1.5, 2.0]
    Y_tr = [2.0, 1.0, -1.0, 0.5]
    X_val = [0.8, -0.4, 1.2, 0.7]
    Y_val = [1.5, -0.2, 0.9, 1.1]
    lr = 0.1
    ones = [1.0] * 4

    with bean_exec.compile(g1.backward_program, target="cpu").load() as h1:
        r1 = h1.execute({"W": W, "X_tr": X_tr, "Y_tr": Y_tr, "X_val": X_val, "Y_val": Y_val, "lr": lr, "dLoss": ones}, dims={"N": 4})
        dW_bean = r1.outputs["dW"]

    with bean_exec.compile(g2.backward_program, target="cpu").load() as h2:
        cot2 = g2.grad_result.cotangent_inputs[0]
        r2 = h2.execute({"W": W, "X_tr": X_tr, "Y_tr": Y_tr, "X_val": X_val, "Y_val": Y_val, "lr": lr, "dLoss": ones, cot2: ones}, dims={"N": 4})
        d2W_bean = r2.outputs[g2.grad_result.grad_outputs[0]]

    # Exact analytical check: w' = w*(1 - lr*x_tr^2) + lr*y_tr*x_tr
    # dw'/dw = (1 - lr*x_tr^2), so dL/dw = (w'*x_val - y_val)*x_val*(1 - lr*x_tr^2)
    # and d^2L/dw^2 = (x_val * (1 - lr*x_tr^2))^2!
    for i in range(4):
        c = 1.0 - lr * X_tr[i] * X_tr[i]
        w_ad = W[i] * c + lr * Y_tr[i] * X_tr[i]
        ref_g1 = (w_ad * X_val[i] - Y_val[i]) * X_val[i] * c
        ref_g2 = (X_val[i] * c) ** 2
        assert abs(dW_bean[i] - ref_g1) < 1e-5, f"MAML 1st-order mismatch: {dW_bean[i]} vs {ref_g1}"
        assert abs(d2W_bean[i] - ref_g2) < 1e-5, f"MAML 2nd-order mismatch: {d2W_bean[i]} vs {ref_g2}"

    # Independent PyTorch cross-check when installed
    try:
        import torch
        tw = torch.tensor(W, dtype=torch.float64, requires_grad=True)
        tx_tr = torch.tensor(X_tr, dtype=torch.float64)
        ty_tr = torch.tensor(Y_tr, dtype=torch.float64)
        tx_val = torch.tensor(X_val, dtype=torch.float64)
        ty_val = torch.tensor(Y_val, dtype=torch.float64)
        w_ad_t = tw - lr * (tw * tx_tr - ty_tr) * tx_tr
        loss_t = (0.5 * (w_ad_t * tx_val - ty_val) ** 2).sum()
        (gw,) = torch.autograd.grad(loss_t, tw, create_graph=True)
        (g2w,) = torch.autograd.grad(gw.sum(), tw)
        assert max(abs(a - b) for a, b in zip(dW_bean, gw.tolist())) < 1e-5
        assert max(abs(a - b) for a, b in zip(d2W_bean, g2w.tolist())) < 1e-5
    except ImportError:
        pass

    print("  [PASS] MAML differentiable inner optimization loop (1st & 2nd order vs analytical + PyTorch)")


def test_provenance_stop_grad_ste_surrogate_and_bptt() -> None:
    """Verify stop_grad, STE, custom surrogate provenance cannot masquerade as EXACT, plus BPTT vs truncated BPTT."""
    src_ste = (
        "bean quant_fn(X: f32[N]) -> (Y: f32[N]) {\n"
        "  par i in 0..N {\n"
        "    Y[i] := round(X[i]) * 2.0\n"
        "  }\n"
        "}\n"
    )
    j_ste = jvp(src_ste)
    assert j_ste.provenance.kind == DerivativeKind.STRAIGHT_THROUGH
    assert not j_ste.provenance.is_exact
    try:
        j_ste.provenance.assert_exact_certifiable()
        raise AssertionError("STE derivative MUST NOT be certifiable as EXACT")
    except DerivativeProvenanceError:
        pass

    # stop_grad zeros gradient and downgrades provenance
    src_mul = (
        "bean prod(A: f32[N], B: f32[N]) -> (Y: f32[N]) {\n"
        "  par i in 0..N {\n"
        "    Y[i] := A[i] * B[i]\n"
        "  }\n"
        "}\n"
    )
    j_sg = jvp(src_mul, wrt=["A", "B"], stop_grad_vars=["B"])
    assert not j_sg.provenance.is_exact and "B" in j_sg.provenance.stop_grad_vars
    with bean_exec.compile(j_sg.jvp_program, target="cpu").load() as h:
        r = h.execute({"A": [2.0, 3.0], "B": [5.0, 7.0], "t_A": [1.0, 1.0]}, dims={"N": 2})
        # Since B has stop_grad, dY = t_A * B = [5.0, 7.0]
        assert r.outputs["t_Y"] == [5.0, 7.0]

    # Custom surrogate rule
    reg = CustomDiffRegistry()
    reg.register(
        CustomDiffRule(
            op_name="tanh",
            kind=DerivativeKind.SURROGATE,
            jvp_expr_fn=lambda primal, tangent: tangent,  # deliberately linear surrogate
            description="identity surrogate for tanh",
        )
    )
    src_tanh = "bean t_fn(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := tanh(X[i]) } }"
    j_surr = jvp(src_tanh, custom_rules=reg)
    assert j_surr.provenance.kind == DerivativeKind.SURROGATE
    try:
        j_surr.provenance.assert_exact_certifiable()
        raise AssertionError("Surrogate derivative MUST NOT be certifiable as EXACT")
    except DerivativeProvenanceError:
        pass

    # Exact BPTT vs Truncated BPTT on stateful linear recurrence
    a = [0.9, 0.8, 0.7, 0.6]
    b = [1.0, 2.0, -1.0, 0.5]
    gh = [0.0, 0.0, 0.0, 1.0]
    ga_ex, gb_ex, gh0_ex, p_ex = bptt_linear_recurrence(a, b, gh, h0=1.0, truncate_k=None)
    ga_tr, gb_tr, gh0_tr, p_tr = bptt_linear_recurrence(a, b, gh, h0=1.0, truncate_k=2)
    assert p_ex.is_exact and p_tr.kind == DerivativeKind.SURROGATE
    # Exact gb[0] = a[1]*a[2]*a[3] = 0.8*0.7*0.6 = 0.336; truncated(k=2) zeros gb[0] and gb[1]!
    assert abs(gb_ex[0] - 0.8 * 0.7 * 0.6) < 1e-12
    assert gb_tr[0] == 0.0 and gb_tr[1] == 0.0 and abs(gb_tr[2] - 0.6) < 1e-12 and abs(gb_tr[3] - 1.0) < 1e-12
    print("  [PASS] Provenance tracking (EXACT vs STE vs stop_grad vs SURROGATE) & exact/truncated BPTT verified")


if __name__ == "__main__":
    print("=== Bean v0.7 M1.3: Composable Higher-Order AD ===")
    test_higher_order_all_modes_on_nonlinear_bean_program()
    test_maml_differentiable_inner_loop_and_pytorch_parity()
    test_provenance_stop_grad_ste_surrogate_and_bptt()
    print("ALL M1.3 TESTS PASSED!")
