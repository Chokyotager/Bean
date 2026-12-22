#!/usr/bin/env python3
"""Comprehensive Differential, Lean 4 VJP Proof, and Native CPU/CUDA Test Suite for `bean_grad`.

Validates `src/bean_grad.py` and `lean/Bean/Verified/VJP.lean` against:
  1. PyTorch `torch.autograd` (FP64)
  2. Central numerical finite differences `(f(x + h) - f(x - h)) / (2h)` (FP64)
  3. Bean's existing handwritten backward kernels (`examples/rmsnorm_bwd.bean`, `examples/flce_bwd_dh.bean`)
  4. Machine-checked Lean 4 VJP proofs (`verify_vjp_lean`, 0 sorry, standard axioms only)
  5. Native compiled CPU (g++) and CUDA (nvcc) execution via `beanc` + `verify_compiler_lowering`
"""

from __future__ import annotations
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runtime"))

from bean_ast import BeanProgram, parse_bean_file, parse_bean_source
from bean_gbean import format_bean
from bean_grad import (
    GradConfig, GradResult, bean_grad, generate_vjp_lean_proof, verify_vjp_lean,
)
from bean_interp import IntDomain, interpret_bean, tensor_size
from bean_typecheck import typecheck_program
from bean_verify import (
    verify_compiler_lowering, write_bin_f32, write_bin_i32,
)


STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


# ============================================================================
# Generic Differential Helpers (Central Finite Diffs + PyTorch + Native HW)
# ============================================================================

def central_finite_diff_vjp(
    fwd_prog: BeanProgram,
    inputs: Dict[str, Any],
    cotangents: Dict[str, List[float]],
    dims: Dict[str, int],
    wrt: Sequence[str],
    eps: float = 1e-6,
) -> Dict[str, List[float]]:
    """Compute reference VJP via central finite differences of L(x) = sum_y <dY, Y(x)>."""
    tp = typecheck_program(fwd_prog)

    def scalar_loss(ins: Dict[str, Any]) -> float:
        outs = interpret_bean(tp, ins, dims)
        total = 0.0
        for oname, dvals in cotangents.items():
            ovals = outs[oname]
            for a, b in zip(dvals, ovals):
                total += a * b
        return total

    grads: Dict[str, List[float]] = {}
    for w in wrt:
        base = list(inputs[w])
        g = [0.0] * len(base)
        for i in range(len(base)):
            ins_p = dict(inputs)
            ins_m = dict(inputs)
            vp = list(base); vp[i] += eps
            vm = list(base); vm[i] -= eps
            ins_p[w] = vp
            ins_m[w] = vm
            g[i] = (scalar_loss(ins_p) - scalar_loss(ins_m)) / (2.0 * eps)
        grads[f"d{w}"] = g
    return grads


def max_abs_diff(a: Sequence[float], b: Sequence[float]) -> float:
    assert len(a) == len(b), f"Length mismatch: {len(a)} vs {len(b)}"
    return max((abs(float(x) - float(y)) for x, y in zip(a, b)), default=0.0)


def assert_roundtrip_and_lean(res: GradResult, label: str) -> None:
    # 1. Lossless .bean round-trip & typecheck
    rt = parse_bean_source(res.backward_source)
    assert rt == res.backward_program, f"[{label}] backward_source round-trip AST mismatch"
    assert parse_bean_source(format_bean(res.backward_program)) == res.backward_program
    typecheck_program(rt)
    # 2. Lean 4 proof generation & verification (0 sorry, standard axioms only)
    lean_src = generate_vjp_lean_proof(res, theorem_prefix=f"Test_{label}")
    assert "sorry" not in lean_src
    assert "native_decide" not in lean_src
    ok, axioms, out = verify_vjp_lean(res, timeout_s=60)
    assert ok, f"[{label}] Lean 4 VJP proof FAILED:\n{out}"
    bad = [a for a in axioms if a not in STANDARD_AXIOMS]
    assert not bad, f"[{label}] Non-standard Lean axioms detected: {bad}"


def _cuda_exec_available() -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return False
    if not (ROOT / "build" / "bean_run_cuda").is_file():
        return False
    return bool(torch.cuda.is_available())


def _effective_targets(targets: Tuple[str, ...]) -> Tuple[str, ...]:
    if "cuda" in targets and not _cuda_exec_available():
        return tuple(t for t in targets if t != "cuda")
    return targets


def assert_native_cpu_cuda(
    res: GradResult,
    label: str,
    dim_cases: List[Tuple[str, Dict[str, int], bool]],
    targets: Tuple[str, ...] = ("cpu", "cuda"),
    tol: float = 5e-3,
    input_domains: Optional[Dict[str, IntDomain]] = None,
) -> None:
    eff_targets = _effective_targets(targets)
    with tempfile.TemporaryDirectory(prefix=f"bean_grad_{label}_") as td:
        bpath = Path(td) / f"{res.backward_program.name}.bean"
        bpath.write_text(res.backward_source, encoding="utf-8")
        rep = verify_compiler_lowering(
            str(bpath),
            dim_cases=dim_cases,
            targets=eff_targets,
            tol=tol,
            check_lean=False,
            input_domains=input_domains,
        )
        assert rep["passed"], f"[{label}] Native HW ({eff_targets}) lowering failed:\n{rep}"
        skip_note = " (CUDA skipped: no GPU visible)" if eff_targets != targets else ""
        print(f"    [HW PASS] {label} on {eff_targets}: max_abs_err={rep['max_abs_err']:.2e}{skip_note}")


def assert_native_cpu_cuda_on_inputs(
    res: GradResult,
    label: str,
    inputs: Dict[str, Any],
    ref_outputs: Dict[str, List[float]],
    dims: Dict[str, int],
    targets: Tuple[str, ...] = ("cpu", "cuda"),
    tol: float = 1e-4,
) -> None:
    """Compile `res.backward_source` via `beanc` and execute on CPU & CUDA against exact reference outputs."""
    prog = res.backward_program
    tp = typecheck_program(prog)
    with tempfile.TemporaryDirectory(prefix=f"bean_grad_{label}_") as td:
        work = Path(td)
        bpath = work / f"{prog.name}.bean"
        bpath.write_text(res.backward_source, encoding="utf-8")
        cmd = [
            sys.executable, str(ROOT / "src" / "beanc.py"), "compile", str(bpath),
            "--targets", ",".join(targets), "--out-dir", str(work),
        ]
        c_res = subprocess.run(cmd, capture_output=True, text=True)
        assert c_res.returncode == 0, f"[{label}] beanc compile failed:\n{c_res.stdout}\n{c_res.stderr}"
        manifest = json.loads((work / f"{prog.name}_manifest.json").read_text(encoding="utf-8"))

        in_files: Dict[str, Path] = {}
        for p in prog.inputs:
            if p.shape:
                fp = work / f"in_{p.name}.bin"
                if p.dtype == "i32":
                    write_bin_i32(fp, inputs[p.name])
                else:
                    write_bin_f32(fp, inputs[p.name])
                in_files[p.name] = fp
        ref_files: Dict[str, Path] = {}
        for p in prog.outputs:
            fp = work / f"ref_{p.name}.bin"
            write_bin_f32(fp, ref_outputs[p.name])
            ref_files[p.name] = fp

        worst = 0.0
        eff_targets = _effective_targets(targets)
        for tgt in eff_targets:
            tmeta = manifest["targets"][tgt]
            atomic_outs = set(tmeta.get("atomic_outputs", []))
            if tgt == "cuda":
                gx, gy, gz = [int(eval(e, {"__builtins__": {}}, dims)) for e in tmeta["grid_expr"]]
                bx, by, bz = tmeta["block_dims"]
                rcmd = [
                    str(ROOT / "build" / "bean_run_cuda"),
                    "--cu", tmeta["path"], "--kernel", tmeta["kernel"],
                    "--grid", f"{gx},{gy},{gz}", "--block", f"{bx},{by},{bz}",
                    "--smem", str(tmeta["smem_bytes"]), "--tol", str(tol), "--atomic", "0",
                ]
            else:
                rcmd = [
                    str(ROOT / "build" / "bean_run_cpu"),
                    "--cpp", tmeta["path"], "--sym", tmeta["symbol"],
                    "--tol", str(tol), "--atomic", "0",
                ]
            for p in prog.inputs:
                if not p.shape:
                    rcmd.extend(["--in-scalar-i32" if p.dtype == "i32" else "--in-scalar-f32",
                                 str(int(inputs[p.name])) if p.dtype == "i32" else repr(float(inputs[p.name]))])
                else:
                    rcmd.extend([f"--in-{p.dtype}", str(in_files[p.name])])
            for p in prog.outputs:
                cnt = tensor_size(p.shape, dims)
                flag = "--out-f32-atomic" if p.name in atomic_outs else "--out-f32"
                rcmd.extend([flag, f"{cnt}:{ref_files[p.name]}"])
            for d in tp.dims:
                rcmd.extend(["--dim", str(dims[d])])
            r = subprocess.run(rcmd, capture_output=True, text=True)
            line = (r.stdout.strip().splitlines() or ["{}"])[-1]
            rep = json.loads(line)
            assert rep.get("passed"), f"[{label}] {tgt} HW run failed: {rep}\n{r.stderr}"
            worst = max(worst, float(rep.get("max_abs_err", 0.0)))
        print(f"    [HW PASS] {label} on {targets} (vs PyTorch/FP64 ref): max_abs_err={worst:.2e}")


# ============================================================================
# Test 1: Elementwise Arithmetic & ALL Nonlinear Activations
# ============================================================================

def test_1_elementwise_and_activations() -> None:
    print("\n=== [TEST 1] Elementwise Arithmetic & All Nonlinear Activations ===")
    src = """
    bean elem_all(A: f32[N], B: f32[N], P: f32[N]) -> (Y: f32[N]) {
      par i in 0..N {
        let a = A[i]
        let b = B[i]
        let p = softplus(P[i]) + 0.15
        let silu = a * sigmoid(a)
        let gelu_erf = 0.5 * a * (1.0 + erf(a * 0.7071067811865475))
        let gelu_tanh = 0.5 * b * (1.0 + tanh(0.7978845608028654 * (b + 0.044715 * b * b * b)))
        let mish = b * tanh(softplus(b))
        let ls = logsigmoid(a - b)
        let tr = sin(a) * cos(b) + log1p(exp(-abs(a))) + expm1(0.2 * b)
        let pos = log(p) + sqrt(p) + rsqrt(p) + pow(p, 1.5)
        let cl = clamp(a, -0.8, 0.8)
        let ar = (a + b) / (p + 1.0) - (-a * b)
        Y[i] := silu + gelu_erf + gelu_tanh + mish + ls + tr + pos + cl + ar
      }
    }
    """
    fwd = parse_bean_source(src)
    res = bean_grad(fwd)
    assert_roundtrip_and_lean(res, "elem_all")

    N = 16
    rng = random.Random(42)
    A = [rng.uniform(-1.5, 1.5) for _ in range(N)]
    # Avoid exact nondifferentiable points for finite-diff check
    A = [x if abs(x) > 0.05 and abs(abs(x) - 0.8) > 0.05 else 0.33 for x in A]
    B = [rng.uniform(-1.5, 1.5) for _ in range(N)]
    P = [rng.uniform(0.3, 2.5) for _ in range(N)]
    dY = [rng.uniform(-1.0, 1.0) for _ in range(N)]

    bwd_out = interpret_bean(typecheck_program(res.backward_program), {"A": A, "B": B, "P": P, "dY": dY}, {"N": N})
    fd_out = central_finite_diff_vjp(fwd, {"A": A, "B": B, "P": P}, {"Y": dY}, {"N": N}, ["A", "B", "P"])

    # PyTorch FP64 reference
    tA = torch.tensor(A, dtype=torch.float64, requires_grad=True)
    tB = torch.tensor(B, dtype=torch.float64, requires_grad=True)
    tP = torch.tensor(P, dtype=torch.float64, requires_grad=True)
    tdY = torch.tensor(dY, dtype=torch.float64)
    silu = tA * torch.sigmoid(tA)
    gelu_erf = 0.5 * tA * (1.0 + torch.erf(tA * 0.7071067811865475))
    gelu_tanh = 0.5 * tB * (1.0 + torch.tanh(0.7978845608028654 * (tB + 0.044715 * tB * tB * tB)))
    mish = tB * torch.tanh(F.softplus(tB))
    ls = F.logsigmoid(tA - tB)
    tr = torch.sin(tA) * torch.cos(tB) + torch.log1p(torch.exp(-torch.abs(tA))) + torch.expm1(0.2 * tB)
    tp_pos = F.softplus(tP) + 0.15
    pos = torch.log(tp_pos) + torch.sqrt(tp_pos) + torch.rsqrt(tp_pos) + torch.pow(tp_pos, 1.5)
    cl = torch.clamp(tA, -0.8, 0.8)
    ar = (tA + tB) / (tp_pos + 1.0) - (-tA * tB)
    tY = silu + gelu_erf + gelu_tanh + mish + ls + tr + pos + cl + ar
    (tY * tdY).sum().backward()
    pt_out = {"dA": tA.grad.tolist(), "dB": tB.grad.tolist(), "dP": tP.grad.tolist()}

    for k in ("dA", "dB", "dP"):
        e_pt = max_abs_diff(bwd_out[k], pt_out[k])
        e_fd = max_abs_diff(bwd_out[k], fd_out[k])
        assert e_pt < 1e-10, f"elem_all {k} vs PyTorch err={e_pt}"
        assert e_fd < 1e-6, f"elem_all {k} vs FiniteDiff err={e_fd}"
        print(f"  [PASS] elem_all {k}: vs PyTorch={e_pt:.2e}, vs FiniteDiff={e_fd:.2e}")

    # Native CPU + CUDA compilation & execution
    assert_native_cpu_cuda(res, "elem_all", [("n64", {"N": 64}, False)], targets=("cpu", "cuda"), tol=1e-3)


# ============================================================================
# Test 2: Nondifferentiable Conventions (`abs` at 0, `max`/`min` ties, `mask`, `stop_grad`, STE)
# ============================================================================

def test_2_nondiff_ste_and_mask() -> None:
    print("\n=== [TEST 2] Nondifferentiables (abs@0, max/min ties, mask, stop_grad, STE) ===")
    # 2a. max/min ties across all tie_conventions
    src_ties = """
    bean max_min_ties(A: f32[N], B: f32[N]) -> (Ymax: f32[N], Ymin: f32[N]) {
      par i in 0..N {
        Ymax[i] := max(A[i], B[i])
        Ymin[i] := min(A[i], B[i])
      }
    }
    """
    fwd_ties = parse_bean_source(src_ties)
    A = [2.0, 1.0, 3.0, -1.0]
    B = [2.0, 3.0, 1.0, -1.0]  # ties at indices 0 and 3!
    dYmax = [1.0, 1.0, 1.0, 2.0]
    dYmin = [0.0, 0.0, 0.0, 0.0]

    expected_ties = {
        "subgradient_half": ([0.5, 0.0, 1.0, 1.0], [0.5, 1.0, 0.0, 1.0]),
        "left":             ([1.0, 0.0, 1.0, 2.0], [0.0, 1.0, 0.0, 0.0]),
        "right":            ([0.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 2.0]),
        "zero":             ([0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]),
    }
    for conv, (exp_da, exp_db) in expected_ties.items():
        res = bean_grad(fwd_ties, GradConfig(tie_convention=conv))
        assert_roundtrip_and_lean(res, f"ties_{conv}")
        out = interpret_bean(
            typecheck_program(res.backward_program),
            {"A": A, "B": B, "dYmax": dYmax, "dYmin": dYmin},
            {"N": 4},
        )
        assert max_abs_diff(out["dA"], exp_da) < 1e-12, f"{conv} dA={out['dA']} vs {exp_da}"
        assert max_abs_diff(out["dB"], exp_db) < 1e-12, f"{conv} dB={out['dB']} vs {exp_db}"
        print(f"  [PASS] tie_convention={conv!r}: dA={out['dA']}, dB={out['dB']}")

    # Check subgradient_half matches PyTorch torch.maximum!
    tA = torch.tensor(A, dtype=torch.float64, requires_grad=True)
    tB = torch.tensor(B, dtype=torch.float64, requires_grad=True)
    (torch.maximum(tA, tB) * torch.tensor(dYmax, dtype=torch.float64)).sum().backward()
    assert max_abs_diff(expected_ties["subgradient_half"][0], tA.grad.tolist()) < 1e-12
    assert max_abs_diff(expected_ties["subgradient_half"][1], tB.grad.tolist()) < 1e-12

    # 2b. abs(0) == 0, stop_grad == 0, straight_through == 1, STE ops (round, quant_i8), masked inactive == 0
    src_ste = """
    bean ste_and_mask(X: f32[N], S: f32[N], M: i32[N]) -> (Y: f32[N]) {
      par i in 0..N {
        let x = X[i]
        let s = S[i]
        let a0 = abs(x)
        let sg = stop_grad(x * x * 5.0)
        let st = straight_through(quant_i8(x, 0.25), x)
        let rq = round(x) + floor(s) + quant_i8(s, 0.5)
        let mk = mask(M[i] == 1, x * 3.0, s * 7.0)
        Y[i] := a0 + sg + st + rq + mk
      }
    }
    """
    fwd_ste = parse_bean_source(src_ste)
    res_ste = bean_grad(fwd_ste)
    assert_roundtrip_and_lean(res_ste, "ste_and_mask")
    X = [0.0, 1.2, -0.7, 0.0]
    S = [0.5, -0.3, 0.9, 1.1]
    M = [1, 0, 1, 0]
    dY = [1.0, 2.0, -1.0, 0.5]
    out_ste = interpret_bean(
        typecheck_program(res_ste.backward_program),
        {"X": X, "S": S, "M": M, "dY": dY},
        {"N": 4},
    )
    # Expected dX[i] = dY[i] * (sign(X[i]) + 0 (stop_grad) + 1 (straight_through) + 1 (round STE) + (3 if M==1 else 0))
    # Expected dS[i] = dY[i] * (1 (floor STE) + 1 (quant_i8 STE) + (0 if M==1 else 7))
    exp_dx = [
        1.0 * (0.0 + 1.0 + 1.0 + 3.0),   # x=0, M=1 -> 5.0
        2.0 * (1.0 + 1.0 + 1.0 + 0.0),   # x>0, M=0 -> 6.0
        -1.0 * (-1.0 + 1.0 + 1.0 + 3.0), # x<0, M=1 -> -4.0
        0.5 * (0.0 + 1.0 + 1.0 + 0.0),   # x=0, M=0 -> 1.0
    ]
    exp_ds = [
        1.0 * (1.0 + 1.0 + 0.0),   # M=1 -> 2.0
        2.0 * (1.0 + 1.0 + 7.0),   # M=0 -> 18.0
        -1.0 * (1.0 + 1.0 + 0.0),  # M=1 -> -2.0
        0.5 * (1.0 + 1.0 + 7.0),   # M=0 -> 4.5
    ]
    assert max_abs_diff(out_ste["dX"], exp_dx) < 1e-12, f"dX={out_ste['dX']} vs {exp_dx}"
    assert max_abs_diff(out_ste["dS"], exp_ds) < 1e-12, f"dS={out_ste['dS']} vs {exp_ds}"
    print(f"  [PASS] abs@0 + stop_grad + straight_through + STE ops + mask: exact match!")


# ============================================================================
# Test 3: Broadcasting & Reductions (Sum, Max w/ Ties, OnlineLSE, Product, Scan, Recurrent For)
# ============================================================================

def test_3_broadcast_reductions_scan_and_for() -> None:
    print("\n=== [TEST 3] Broadcasting, Reductions (Sum, Max, OnlineLSE, Product), Scan & Recurrent For ===")
    rng = random.Random(101)

    # 3a. Broadcast + shared reads (direct dX, scatter_add dW & dB)
    src_bcast = """
    bean affine_bcast(X: f32[R, D], W: f32[D], B: f32[D]) -> (Y: f32[R, D]) {
      par r in 0..R {
        par d in 0..D {
          Y[r, d] := X[r, d] * W[d] + B[d]
        }
      }
    }
    """
    fwd_b = parse_bean_source(src_bcast)
    res_b = bean_grad(fwd_b)
    assert_roundtrip_and_lean(res_b, "affine_bcast")
    assert "dX[r, d] :=" in res_b.backward_source, "Expected direct 1-to-1 store for dX"
    assert "scatter_add dW[d] +=" in res_b.backward_source, "Expected scatter_add for broadcast dW"
    assert "scatter_add dB[d] +=" in res_b.backward_source, "Expected scatter_add for broadcast dB"
    R, D = 5, 7
    X = [rng.gauss(0, 1) for _ in range(R * D)]
    W = [rng.gauss(0, 1) for _ in range(D)]
    B = [rng.gauss(0, 1) for _ in range(D)]
    dY = [rng.gauss(0, 1) for _ in range(R * D)]
    out_b = interpret_bean(typecheck_program(res_b.backward_program), {"X": X, "W": W, "B": B, "dY": dY}, {"R": R, "D": D})
    fd_b = central_finite_diff_vjp(fwd_b, {"X": X, "W": W, "B": B}, {"Y": dY}, {"R": R, "D": D}, ["X", "W", "B"])
    for k in ("dX", "dW", "dB"):
        assert max_abs_diff(out_b[k], fd_b[k]) < 1e-7
    print("  [PASS] broadcast + shared reads (direct dX, scatter_add dW/dB)")

    # 3b. Row Sum + Row Max (including ties!) + OnlineLSE + OnlineSoftmax
    src_red = """
    bean reductions_mix(X: f32[R, D]) -> (S: f32[R], M: f32[R], L: f32[R]) {
      par r in 0..R {
        let s = tile_fold d in 0..D using Sum { X[r, d] * X[r, d] }
        let mx = tile_fold d in 0..D using Max { X[r, d] }
        let (ml, ll) = tile_fold d in 0..D using OnlineLSE { lift_lse(X[r, d]) }
        let lse = ml + log(ll)
        S[r] := s
        M[r] := mx
        L[r] := lse
      }
    }
    """
    fwd_red = parse_bean_source(src_red)
    res_red = bean_grad(fwd_red)
    assert_roundtrip_and_lean(res_red, "reductions_mix")
    X_r = [rng.gauss(0, 1) for _ in range(R * D)]
    # Inject an explicit tie at row 0: X[0, 1] = X[0, 3] = 5.0 (strict max)
    X_r[1] = 5.0
    X_r[3] = 5.0
    dS = [rng.gauss(0, 1) for _ in range(R)]
    dM = [rng.gauss(0, 1) for _ in range(R)]
    dL = [rng.gauss(0, 1) for _ in range(R)]
    out_r = interpret_bean(
        typecheck_program(res_red.backward_program),
        {"X": X_r, "dS": dS, "dM": dM, "dL": dL},
        {"R": R, "D": D},
    )
    tX = torch.tensor(X_r, dtype=torch.float64).reshape(R, D).requires_grad_(True)
    tS = (tX * tX).sum(dim=-1)
    tM = torch.amax(tX, dim=-1)
    tL = torch.logsumexp(tX, dim=-1)
    loss_r = (tS * torch.tensor(dS, dtype=torch.float64)).sum() + (tM * torch.tensor(dM, dtype=torch.float64)).sum() + (tL * torch.tensor(dL, dtype=torch.float64)).sum()
    loss_r.backward()
    e_r = max_abs_diff(out_r["dX"], tX.grad.reshape(-1).tolist())
    assert e_r < 1e-11, f"reductions_mix vs PyTorch torch.amax err={e_r}"
    # Also test tie_convention="left" matching PyTorch tX.max(dim=-1).values!
    res_red_left = bean_grad(fwd_red, GradConfig(tie_convention="left"))
    out_r_left = interpret_bean(
        typecheck_program(res_red_left.backward_program),
        {"X": X_r, "dS": dS, "dM": dM, "dL": dL},
        {"R": R, "D": D},
    )
    tX_l = torch.tensor(X_r, dtype=torch.float64).reshape(R, D).requires_grad_(True)
    ((tX_l * tX_l).sum(dim=-1) * torch.tensor(dS, dtype=torch.float64)).sum().backward(retain_graph=True)
    (tX_l.max(dim=-1).values * torch.tensor(dM, dtype=torch.float64)).sum().backward(retain_graph=True)
    (torch.logsumexp(tX_l, dim=-1) * torch.tensor(dL, dtype=torch.float64)).sum().backward()
    e_rl = max_abs_diff(out_r_left["dX"], tX_l.grad.reshape(-1).tolist())
    assert e_rl < 1e-11, f"reductions_mix (left) vs PyTorch max err={e_rl}"
    print(f"  [PASS] Sum + Max (ties: subgradient_half={e_r:.2e}, left={e_rl:.2e}) + OnlineLSE vs PyTorch")

    # 3c. OnlineSoftmax (`examples/online_softmax.bean`)
    fwd_sm = parse_bean_file(str(ROOT / "examples" / "online_softmax.bean"))
    res_sm = bean_grad(fwd_sm)
    assert_roundtrip_and_lean(res_sm, "online_softmax")
    C = 8
    X_sm = [rng.gauss(0, 1) for _ in range(R * C)]
    dP_sm = [rng.gauss(0, 1) for _ in range(R * C)]
    inv_t = 0.7
    out_sm = interpret_bean(typecheck_program(res_sm.backward_program), {"X": X_sm, "inv_temp": inv_t, "dP": dP_sm}, {"R": R, "C": C})
    tXs = torch.tensor(X_sm, dtype=torch.float64).reshape(R, C).requires_grad_(True)
    tPs = torch.softmax(tXs * inv_t, dim=-1)
    (tPs * torch.tensor(dP_sm, dtype=torch.float64).reshape(R, C)).sum().backward()
    e_sm = max_abs_diff(out_sm["dX"], tXs.grad.reshape(-1).tolist())
    assert e_sm < 1e-12, f"online_softmax vs PyTorch err={e_sm}"
    print(f"  [PASS] examples/online_softmax.bean backward vs PyTorch: err={e_sm:.2e}")

    # 3d. Prefix-sum `scan_fold`
    src_scan = """
    bean prefix_sum_sq(X: f32[R, T]) -> (Y: f32[R, T]) {
      par r in 0..R {
        let ps = scan_fold t in 0..T using Sum { X[r, t] * 2.0 }
        par t in 0..T {
          Y[r, t] := ps[t]
        }
      }
    }
    """
    fwd_sc = parse_bean_source(src_scan)
    res_sc = bean_grad(fwd_sc)
    assert_roundtrip_and_lean(res_sc, "prefix_sum_sq")
    T = 6
    X_sc = [rng.gauss(0, 1) for _ in range(R * T)]
    dY_sc = [rng.gauss(0, 1) for _ in range(R * T)]
    out_sc = interpret_bean(typecheck_program(res_sc.backward_program), {"X": X_sc, "dY": dY_sc}, {"R": R, "T": T})
    tXsc = torch.tensor(X_sc, dtype=torch.float64).reshape(R, T).requires_grad_(True)
    tYsc = torch.cumsum(tXsc * 2.0, dim=-1)
    (tYsc * torch.tensor(dY_sc, dtype=torch.float64).reshape(R, T)).sum().backward()
    e_sc = max_abs_diff(out_sc["dX"], tXsc.grad.reshape(-1).tolist())
    assert e_sc < 1e-12, f"scan_fold vs PyTorch err={e_sc}"
    print(f"  [PASS] scan_fold (Sum prefix -> suffix adjoint) vs PyTorch: err={e_sc:.2e}")

    # 3e. Bounded recurrent `for` loop with mutable state `state (S: f32[1])` (RNN/EMA recurrence!)
    src_rnn = """
    bean ema_rnn(X: f32[T], W: f32[1]) state (S: f32[1]) -> (Y: f32[T]) {
      for t in 0..T {
        let h_new = tanh(S[0] * W[0] + X[t])
        S[0] := h_new
        Y[t] := h_new * 1.5
      }
    }
    """
    fwd_rnn = parse_bean_source(src_rnn)
    res_rnn = bean_grad(fwd_rnn)
    assert_roundtrip_and_lean(res_rnn, "ema_rnn")
    X_rnn = [rng.gauss(0, 0.5) for _ in range(T)]
    W_rnn = [0.65]
    dY_rnn = [rng.gauss(0, 1.0) for _ in range(T)]
    out_rnn = interpret_bean(typecheck_program(res_rnn.backward_program), {"X": X_rnn, "W": W_rnn, "dY": dY_rnn}, {"T": T})
    tX_r = torch.tensor(X_rnn, dtype=torch.float64, requires_grad=True)
    tW_r = torch.tensor(W_rnn, dtype=torch.float64, requires_grad=True)
    h = torch.tensor(0.0, dtype=torch.float64)
    ys = []
    for t_i in range(T):
        h = torch.tanh(h * tW_r[0] + tX_r[t_i])
        ys.append(h * 1.5)
    tY_r = torch.stack(ys)
    (tY_r * torch.tensor(dY_rnn, dtype=torch.float64)).sum().backward()
    e_rx = max_abs_diff(out_rnn["dX"], tX_r.grad.tolist())
    e_rw = max_abs_diff(out_rnn["dW"], tW_r.grad.tolist())
    assert e_rx < 1e-12 and e_rw < 1e-12, f"ema_rnn err: dX={e_rx}, dW={e_rw}"
    print(f"  [PASS] bounded recurrent `for` (BPTT with state) vs PyTorch: dX={e_rx:.2e}, dW={e_rw:.2e}")


# ============================================================================
# Test 4: 2D GEMM & Linear + GELU Contractions (`dX`, `dW`, `dBias`)
# ============================================================================

def test_4_gemm_and_linear_gelu() -> None:
    print("\n=== [TEST 4] 2D GEMM & Linear+GELU Contractions ===")
    rng = random.Random(202)
    M, N, K = 6, 8, 10

    # 4a. Pure 2D GEMM
    src_gemm = """
    bean gemm_fwd(X: f32[M, K], W: f32[N, K]) -> (Y: f32[M, N]) {
      par m in 0..M {
        par n in 0..N {
          Y[m, n] := contract(X[m, :], W[n, :]^T)
        }
      }
    }
    """
    fwd_g = parse_bean_source(src_gemm)
    res_g = bean_grad(fwd_g)
    assert_roundtrip_and_lean(res_g, "gemm_fwd")
    X = [rng.gauss(0, 0.5) for _ in range(M * K)]
    W = [rng.gauss(0, 0.5) for _ in range(N * K)]
    dY = [rng.gauss(0, 0.5) for _ in range(M * N)]
    out_g = interpret_bean(typecheck_program(res_g.backward_program), {"X": X, "W": W, "dY": dY}, {"M": M, "N": N, "K": K})
    fd_g = central_finite_diff_vjp(fwd_g, {"X": X, "W": W}, {"Y": dY}, {"M": M, "N": N, "K": K}, ["X", "W"])
    tX = torch.tensor(X, dtype=torch.float64).reshape(M, K).requires_grad_(True)
    tW = torch.tensor(W, dtype=torch.float64).reshape(N, K).requires_grad_(True)
    (tX @ tW.T * torch.tensor(dY, dtype=torch.float64).reshape(M, N)).sum().backward()
    for k, pt in (("dX", tX.grad.reshape(-1).tolist()), ("dW", tW.grad.reshape(-1).tolist())):
        assert max_abs_diff(out_g[k], pt) < 1e-12
        assert max_abs_diff(out_g[k], fd_g[k]) < 1e-7
    print("  [PASS] 2D GEMM backward (dX, dW) vs PyTorch & FiniteDiff")

    # 4b. Linear + Bias + ERF-GELU (`f32` version + `examples/bf16_linear_gelu.bean`)
    src_lg = """
    bean linear_gelu_f32(X: f32[M, K], W: f32[N, K], Bias: f32[N]) -> (Y: f32[M, N]) {
      par m in 0..M {
        par n in 0..N {
          let z = contract(X[m, :], W[n, :]^T) + Bias[n]
          Y[m, n] := 0.5 * z * (1.0 + erf(z * 0.7071067811865475))
        }
      }
    }
    """
    fwd_lg = parse_bean_source(src_lg)
    res_lg = bean_grad(fwd_lg)
    assert_roundtrip_and_lean(res_lg, "linear_gelu_f32")
    Bias = [rng.gauss(0, 0.5) for _ in range(N)]
    out_lg = interpret_bean(
        typecheck_program(res_lg.backward_program),
        {"X": X, "W": W, "Bias": Bias, "dY": dY},
        {"M": M, "N": N, "K": K},
    )
    tX2 = torch.tensor(X, dtype=torch.float64).reshape(M, K).requires_grad_(True)
    tW2 = torch.tensor(W, dtype=torch.float64).reshape(N, K).requires_grad_(True)
    tB2 = torch.tensor(Bias, dtype=torch.float64, requires_grad=True)
    tZ2 = tX2 @ tW2.T + tB2
    tY2 = 0.5 * tZ2 * (1.0 + torch.erf(tZ2 * 0.7071067811865475))
    (tY2 * torch.tensor(dY, dtype=torch.float64).reshape(M, N)).sum().backward()
    for k, pt in (
        ("dX", tX2.grad.reshape(-1).tolist()),
        ("dW", tW2.grad.reshape(-1).tolist()),
        ("dBias", tB2.grad.reshape(-1).tolist()),
    ):
        e = max_abs_diff(out_lg[k], pt)
        assert e < 1e-11, f"linear_gelu {k} err={e}"
    print("  [PASS] Linear+Bias+GELU backward (dX, dW, dBias) vs PyTorch")

    # Also test examples/bf16_linear_gelu.bean Lean + roundtrip
    bf16_fwd = parse_bean_file(str(ROOT / "examples" / "bf16_linear_gelu.bean"))
    res_bf16 = bean_grad(bf16_fwd)
    assert_roundtrip_and_lean(res_bf16, "bf16_linear_gelu")

    # Native CPU + CUDA compilation & execution on linear_gelu_f32 backward!
    assert_native_cpu_cuda(
        res_lg, "linear_gelu_f32",
        [("mnk", {"M": 8, "N": 12, "K": 16}, False)],
        targets=("cpu", "cuda"), tol=1e-3,
    )


# ============================================================================
# Test 5: RMSNorm & LayerNorm+GELU (Checkpoint vs Saved-Stats Reuse + Handwritten Kernel!)
# ============================================================================

def test_5_rmsnorm_and_layernorm() -> None:
    print("\n=== [TEST 5] RMSNorm & LayerNorm+GELU (Checkpoint vs Saved-Stats & Handwritten rmsnorm_bwd) ===")
    rng = random.Random(303)
    R, D = 6, 12
    eps = 1e-5
    X = [rng.gauss(0, 1.0) for _ in range(R * D)]
    W = [rng.gauss(0, 1.0) for _ in range(D)]
    dY = [rng.gauss(0, 1.0) for _ in range(R * D)]

    # 5a. RMSNorm forward -> backward (checkpoint=True vs saved_intermediates=["Rstd"])
    src_rms = """
    bean rmsnorm_fwd(X: f32[R, D], W: f32[D], eps: f32) -> (Y: f32[R, D]) {
      par r in 0..R {
        let s_sq = tile_fold d in 0..D using Sum { X[r, d] * X[r, d] }
        let inv_rms = rsqrt(s_sq / f32(D) + eps)
        par d in 0..D {
          Y[r, d] := X[r, d] * inv_rms * W[d]
        }
      }
    }
    """
    fwd_rms = parse_bean_source(src_rms)
    res_ckpt = bean_grad(fwd_rms, GradConfig(checkpoint=True))
    res_saved = bean_grad(fwd_rms, GradConfig(saved_intermediates=["Rstd"]))
    assert_roundtrip_and_lean(res_ckpt, "rmsnorm_ckpt")
    assert_roundtrip_and_lean(res_saved, "rmsnorm_saved")
    assert res_saved.saved_tensors == ("Rstd",)
    assert res_saved.saved_bytes_estimate == "4 * R"
    assert res_saved.recompute_ops < res_ckpt.recompute_ops, (
        f"Expected saved-stats recompute_ops ({res_saved.recompute_ops}) < checkpoint ({res_ckpt.recompute_ops})"
    )

    # Compare BOTH against handwritten examples/rmsnorm_bwd.bean, PyTorch, and FiniteDiff!
    hand_rms = parse_bean_file(str(ROOT / "examples" / "rmsnorm_bwd.bean"))
    out_hand = interpret_bean(typecheck_program(hand_rms), {"X": X, "W": W, "dY": dY, "eps": eps}, {"R": R, "D": D})
    out_ckpt = interpret_bean(typecheck_program(res_ckpt.backward_program), {"X": X, "W": W, "eps": eps, "dY": dY}, {"R": R, "D": D})
    # Compute forward Rstd for saved-stats run
    rstd = [
        1.0 / math.sqrt(sum(X[r * D + d] ** 2 for d in range(D)) / D + eps)
        for r in range(R)
    ]
    out_saved = interpret_bean(
        typecheck_program(res_saved.backward_program),
        {"X": X, "W": W, "eps": eps, "Rstd": rstd, "dY": dY},
        {"R": R, "D": D},
    )
    fd_rms = central_finite_diff_vjp(fwd_rms, {"X": X, "W": W, "eps": eps}, {"Y": dY}, {"R": R, "D": D}, ["X", "W"])

    tX = torch.tensor(X, dtype=torch.float64).reshape(R, D).requires_grad_(True)
    tW = torch.tensor(W, dtype=torch.float64, requires_grad=True)
    tY = tX * torch.rsqrt((tX * tX).mean(dim=-1, keepdim=True) + eps) * tW
    (tY * torch.tensor(dY, dtype=torch.float64).reshape(R, D)).sum().backward()
    pt_rms = {"dX": tX.grad.reshape(-1).tolist(), "dW": tW.grad.reshape(-1).tolist()}

    for k in ("dX", "dW"):
        assert max_abs_diff(out_ckpt[k], out_hand[k]) < 1e-12
        assert max_abs_diff(out_saved[k], out_hand[k]) < 1e-12
        assert max_abs_diff(out_ckpt[k], pt_rms[k]) < 1e-12
        assert max_abs_diff(out_ckpt[k], fd_rms[k]) < 1e-7
    print(f"  [PASS] RMSNorm checkpoint ({res_ckpt.recompute_ops} ops) == saved-stats ({res_saved.recompute_ops} ops, {res_saved.saved_bytes_estimate}) == examples/rmsnorm_bwd.bean == PyTorch!")

    # Native CPU + CUDA for BOTH checkpoint and saved-stats RMSNorm!
    assert_native_cpu_cuda(res_ckpt, "rmsnorm_ckpt", [("rd", {"R": 16, "D": 32}, False)], targets=("cpu", "cuda"), tol=1e-3)
    assert_native_cpu_cuda(res_saved, "rmsnorm_saved", [("rd", {"R": 16, "D": 32}, False)], targets=("cpu", "cuda"), tol=1e-3)

    # 5b. LayerNorm + GELU (`examples/layernorm_gelu.bean`) — BOTH checkpoint & saved (mu, inv_std)!
    fwd_ln = parse_bean_file(str(ROOT / "examples" / "layernorm_gelu.bean"))
    res_ln_ckpt = bean_grad(fwd_ln, GradConfig(checkpoint=True))
    res_ln_saved = bean_grad(fwd_ln, GradConfig(saved_intermediates=["mu", "inv_std"]))
    assert_roundtrip_and_lean(res_ln_ckpt, "layernorm_gelu_ckpt")
    assert_roundtrip_and_lean(res_ln_saved, "layernorm_gelu_saved")
    assert res_ln_saved.saved_tensors == ("mu", "inv_std")
    assert res_ln_saved.recompute_ops < res_ln_ckpt.recompute_ops

    G = [rng.gauss(0, 1.0) for _ in range(D)]
    B = [rng.gauss(0, 1.0) for _ in range(D)]
    out_ln_c = interpret_bean(
        typecheck_program(res_ln_ckpt.backward_program),
        {"X": X, "G": G, "B": B, "eps": eps, "dY": dY},
        {"R": R, "D": D},
    )
    mu_vals = [sum(X[r * D + d] for d in range(D)) / D for r in range(R)]
    istd_vals = [
        1.0 / math.sqrt(sum((X[r * D + d] - mu_vals[r]) ** 2 for d in range(D)) / D + eps)
        for r in range(R)
    ]
    out_ln_s = interpret_bean(
        typecheck_program(res_ln_saved.backward_program),
        {"X": X, "G": G, "B": B, "eps": eps, "mu": mu_vals, "inv_std": istd_vals, "dY": dY},
        {"R": R, "D": D},
    )
    tXl = torch.tensor(X, dtype=torch.float64).reshape(R, D).requires_grad_(True)
    tGl = torch.tensor(G, dtype=torch.float64, requires_grad=True)
    tBl = torch.tensor(B, dtype=torch.float64, requires_grad=True)
    tmu = tXl.mean(dim=-1, keepdim=True)
    tistd = torch.rsqrt(((tXl - tmu) ** 2).mean(dim=-1, keepdim=True) + eps)
    tz = (tXl - tmu) * tistd * tGl + tBl
    tYl = 0.5 * tz * (1.0 + torch.tanh(0.79788456 * (tz + 0.044715 * tz * tz * tz)))
    (tYl * torch.tensor(dY, dtype=torch.float64).reshape(R, D)).sum().backward()
    for k, pt in (("dX", tXl.grad.reshape(-1).tolist()), ("dG", tGl.grad.tolist()), ("dB", tBl.grad.tolist())):
        assert max_abs_diff(out_ln_c[k], pt) < 1e-11
        assert max_abs_diff(out_ln_s[k], pt) < 1e-11
    print(f"  [PASS] LayerNorm+GELU checkpoint ({res_ln_ckpt.recompute_ops} ops) == saved ({res_ln_saved.recompute_ops} ops) == PyTorch!")
    assert_native_cpu_cuda(res_ln_saved, "layernorm_gelu_saved", [("rd", {"R": 16, "D": 32}, False)], targets=("cpu", "cuda"), tol=1e-3)


# ============================================================================
# Test 6: FLCE Backward (`dH`, `dW` vs `examples/flce_bwd_dh.bean` & PyTorch!)
# ============================================================================

def test_6_flce_backward() -> None:
    print("\n=== [TEST 6] FLCE Backward (dH & dW vs examples/flce_bwd_dh.bean, PyTorch & FiniteDiff) ===")
    rng = random.Random(404)
    BT, V, D = 5, 11, 8
    H = [rng.gauss(0, 0.4) for _ in range(BT * D)]
    W = [rng.gauss(0, 0.4) for _ in range(V * D)]
    target = [rng.randrange(0, V) for _ in range(BT)]
    dloss = [rng.gauss(0, 1.0) for _ in range(BT)]
    dlse_zero = [0.0] * BT
    dlse_nz = [rng.gauss(0, 0.5) for _ in range(BT)]

    fwd_flce = parse_bean_file(str(ROOT / "examples" / "flce_fwd.bean"))
    fwd_outs = interpret_bean(typecheck_program(fwd_flce), {"H": H, "W": W, "target": target}, {"BT": BT, "V": V, "D": D})
    lse_saved = fwd_outs["lse"]

    # 6a. wrt=["H"], saved=["lse"] -> Pattern 4 SumVec(D) matching examples/flce_bwd_dh.bean!
    res_dh = bean_grad(fwd_flce, GradConfig(wrt=["H"], saved_intermediates=["lse"]))
    assert_roundtrip_and_lean(res_dh, "flce_bwd_dh_gen")
    assert "SumVec(D)" in res_dh.backward_source
    hand_dh = parse_bean_file(str(ROOT / "examples" / "flce_bwd_dh.bean"))
    out_hand_dh = interpret_bean(
        typecheck_program(hand_dh),
        {"H": H, "W": W, "lse": lse_saved, "dloss": dloss, "target": target},
        {"BT": BT, "V": V, "D": D},
    )
    out_gen_dh = interpret_bean(
        typecheck_program(res_dh.backward_program),
        {"H": H, "W": W, "target": target, "lse": lse_saved, "dloss": dloss, "dlse": dlse_zero},
        {"BT": BT, "V": V, "D": D},
    )
    e_hand = max_abs_diff(out_gen_dh["dH"], out_hand_dh["dH"])
    assert e_hand < 1e-12, f"FLCE dH vs examples/flce_bwd_dh.bean err={e_hand}"
    print(f"  [PASS] FLCE dH (SumVec) vs examples/flce_bwd_dh.bean: err={e_hand:.2e}")

    # 6b. Full FLCE backward wrt=["H", "W"] with BOTH saved=["lse"] AND checkpoint=True (including nonzero dlse!)
    res_hw_saved = bean_grad(fwd_flce, GradConfig(wrt=["H", "W"], saved_intermediates=["lse"]))
    res_hw_ckpt = bean_grad(fwd_flce, GradConfig(wrt=["H", "W"], checkpoint=True))
    assert_roundtrip_and_lean(res_hw_saved, "flce_bwd_hw_saved")
    assert_roundtrip_and_lean(res_hw_ckpt, "flce_bwd_hw_ckpt")
    assert res_hw_saved.recompute_ops < res_hw_ckpt.recompute_ops

    out_hw_s = interpret_bean(
        typecheck_program(res_hw_saved.backward_program),
        {"H": H, "W": W, "target": target, "lse": lse_saved, "dloss": dloss, "dlse": dlse_nz},
        {"BT": BT, "V": V, "D": D},
    )
    out_hw_c = interpret_bean(
        typecheck_program(res_hw_ckpt.backward_program),
        {"H": H, "W": W, "target": target, "dloss": dloss, "dlse": dlse_nz},
        {"BT": BT, "V": V, "D": D},
    )
    fd_flce = central_finite_diff_vjp(
        fwd_flce, {"H": H, "W": W, "target": target},
        {"loss": dloss, "lse": dlse_nz}, {"BT": BT, "V": V, "D": D}, ["H", "W"],
    )
    tH = torch.tensor(H, dtype=torch.float64).reshape(BT, D).requires_grad_(True)
    tW = torch.tensor(W, dtype=torch.float64).reshape(V, D).requires_grad_(True)
    logits = tH @ tW.T
    tlse = torch.logsumexp(logits, dim=-1)
    tloss = F.cross_entropy(logits, torch.tensor(target, dtype=torch.long), reduction="none")
    ((tloss * torch.tensor(dloss, dtype=torch.float64)).sum() + (tlse * torch.tensor(dlse_nz, dtype=torch.float64)).sum()).backward()
    pt_flce = {"dH": tH.grad.reshape(-1).tolist(), "dW": tW.grad.reshape(-1).tolist()}

    for k in ("dH", "dW"):
        assert max_abs_diff(out_hw_s[k], pt_flce[k]) < 1e-11
        assert max_abs_diff(out_hw_c[k], pt_flce[k]) < 1e-11
        assert max_abs_diff(out_hw_s[k], fd_flce[k]) < 1e-7
    print("  [PASS] FLCE full (dH, dW) saved & checkpoint vs PyTorch & FiniteDiff")

    # Native CPU + CUDA compilation & execution for FLCE dH (Pattern 4) and FLCE dH+dW (Pattern 1) vs PyTorch!
    flce_dom = {"target": IntDomain(low=0, high_dim="V")}
    assert_native_cpu_cuda(
        res_dh, "flce_bwd_dh", [("flce", {"BT": 8, "V": 16, "D": 16}, False)],
        targets=("cpu", "cuda"), tol=1e-3, input_domains=flce_dom,
    )
    assert_native_cpu_cuda_on_inputs(
        res_hw_saved, "flce_bwd_hw",
        {"H": H, "W": W, "target": target, "lse": lse_saved, "dloss": dloss, "dlse": dlse_nz},
        pt_flce, {"BT": BT, "V": V, "D": D},
        targets=("cpu", "cuda"), tol=1e-4,
    )


# ============================================================================
# Test 7: Scaled Dot-Product / `OnlineSoftmax(D)` Attention Backward (`dQ`, `dK`, `dV`)
# ============================================================================

def test_7_flash_attention_backward() -> None:
    print("\n=== [TEST 7] FlashAttention (`OnlineSoftmax(D)`) Backward (dQ, dK, dV) ===")
    rng = random.Random(505)
    N, M, D = 5, 7, 8
    scale = 1.0 / math.sqrt(D)
    Q = [rng.gauss(0, 0.5) for _ in range(N * D)]
    K = [rng.gauss(0, 0.5) for _ in range(M * D)]
    V = [rng.gauss(0, 0.5) for _ in range(M * D)]
    dO = [rng.gauss(0, 0.5) for _ in range(N * D)]

    fwd_fa = parse_bean_file(str(ROOT / "examples" / "flash_attn_fwd.bean"))
    res_fa_saved = bean_grad(fwd_fa, GradConfig(saved_intermediates=["O", "lse"]))
    res_fa_ckpt = bean_grad(fwd_fa, GradConfig(checkpoint=True))
    assert_roundtrip_and_lean(res_fa_saved, "flash_attn_saved")
    assert_roundtrip_and_lean(res_fa_ckpt, "flash_attn_ckpt")
    assert set(res_fa_saved.saved_tensors) == {"O", "lse"}
    assert res_fa_saved.recompute_ops < res_fa_ckpt.recompute_ops

    # Compute PyTorch FP64 reference + saved (O, lse)
    tQ = torch.tensor(Q, dtype=torch.float64).reshape(N, D).requires_grad_(True)
    tK = torch.tensor(K, dtype=torch.float64).reshape(M, D).requires_grad_(True)
    tV = torch.tensor(V, dtype=torch.float64).reshape(M, D).requires_grad_(True)
    scores = (tQ @ tK.T) * scale
    lse_pt = torch.logsumexp(scores, dim=-1).detach().tolist()
    probs = torch.softmax(scores, dim=-1)
    tO = probs @ tV
    O_saved = tO.detach().reshape(-1).tolist()
    (tO * torch.tensor(dO, dtype=torch.float64).reshape(N, D)).sum().backward()
    pt_fa = {
        "dQ": tQ.grad.reshape(-1).tolist(),
        "dK": tK.grad.reshape(-1).tolist(),
        "dV": tV.grad.reshape(-1).tolist(),
    }

    out_s = interpret_bean(
        typecheck_program(res_fa_saved.backward_program),
        {"Q": Q, "K": K, "V": V, "scale": scale, "O": O_saved, "lse": lse_pt, "dO": dO},
        {"N": N, "M": M, "D": D},
    )
    out_c = interpret_bean(
        typecheck_program(res_fa_ckpt.backward_program),
        {"Q": Q, "K": K, "V": V, "scale": scale, "dO": dO},
        {"N": N, "M": M, "D": D},
    )
    fd_fa = central_finite_diff_vjp(
        fwd_fa, {"Q": Q, "K": K, "V": V, "scale": scale}, {"O": dO}, {"N": N, "M": M, "D": D}, ["Q", "K", "V"],
    )
    for k in ("dQ", "dK", "dV"):
        e_s = max_abs_diff(out_s[k], pt_fa[k])
        e_c = max_abs_diff(out_c[k], pt_fa[k])
        e_fd = max_abs_diff(out_s[k], fd_fa[k])
        assert e_s < 1e-11 and e_c < 1e-11 and e_fd < 1e-7, f"FlashAttn {k}: saved={e_s}, ckpt={e_c}, fd={e_fd}"
        print(f"  [PASS] FlashAttn {k}: saved={e_s:.2e}, ckpt={e_c:.2e}, fd={e_fd:.2e}")

    # Causal-masked `absent` FlashAttention backward!
    src_causal = """
    bean causal_flash_attn(Q: f32[N, D], K: f32[N, D], V: f32[N, D], scale: f32) -> (O: f32[N, D]) {
      par q in 0..N {
        let (m, l, O_vec) = tile_fold kv in 0..N using OnlineSoftmax(D) {
          let s = contract(Q[q, :], K[kv, :]^T) * scale
          mask(kv <= q, (lift_lse(s), V[kv, :]), absent)
        }
        par d in 0..D {
          O[q, d] := O_vec[d] / l
        }
      }
    }
    """
    fwd_ca = parse_bean_source(src_causal)
    res_ca = bean_grad(fwd_ca, GradConfig(checkpoint=True))
    assert_roundtrip_and_lean(res_ca, "causal_flash_attn")
    K_sq = [rng.gauss(0, 0.5) for _ in range(N * D)]
    V_sq = [rng.gauss(0, 0.5) for _ in range(N * D)]
    out_ca = interpret_bean(
        typecheck_program(res_ca.backward_program),
        {"Q": Q, "K": K_sq, "V": V_sq, "scale": scale, "dO": dO},
        {"N": N, "D": D},
    )
    tQc = torch.tensor(Q, dtype=torch.float64).reshape(N, D).requires_grad_(True)
    tKc = torch.tensor(K_sq, dtype=torch.float64).reshape(N, D).requires_grad_(True)
    tVc = torch.tensor(V_sq, dtype=torch.float64).reshape(N, D).requires_grad_(True)
    sc = (tQc @ tKc.T) * scale
    mask_c = torch.triu(torch.ones(N, N, dtype=torch.bool), diagonal=1)
    sc = sc.masked_fill(mask_c, float("-inf"))
    tOc = torch.softmax(sc, dim=-1) @ tVc
    (tOc * torch.tensor(dO, dtype=torch.float64).reshape(N, D)).sum().backward()
    for k, pt in (("dQ", tQc.grad), ("dK", tKc.grad), ("dV", tVc.grad)):
        assert max_abs_diff(out_ca[k], pt.reshape(-1).tolist()) < 1e-11
    print("  [PASS] Causal-masked `absent` OnlineSoftmax(D) backward vs PyTorch!")

    # Native CPU + CUDA compilation & execution for FlashAttention backward (saved O, lse) vs PyTorch!
    assert_native_cpu_cuda_on_inputs(
        res_fa_saved, "flash_attn_saved",
        {"Q": Q, "K": K, "V": V, "scale": scale, "O": O_saved, "lse": lse_pt, "dO": dO},
        pt_fa, {"N": N, "M": M, "D": D},
        targets=("cpu", "cuda"), tol=1e-4,
    )


# ============================================================================
# Test 8: Indirect Embedding Gather -> `scatter_add` Backward (Repeated Indices!)
# ============================================================================

def test_8_embedding_gather_scatter() -> None:
    print("\n=== [TEST 8] Indirect Embedding Gather -> `scatter_add` Backward (Repeated Indices!) ===")
    rng = random.Random(606)
    src_emb = """
    bean emb_gather(T: f32[V, D], Ids: i32[N], Scale: f32[D]) -> (Y: f32[N, D]) {
      par i in 0..N {
        par d in 0..D {
          Y[i, d] := T[clamp_idx(Ids[i], V), d] * Scale[d]
        }
      }
    }
    """
    fwd_emb = parse_bean_source(src_emb)
    res_emb = bean_grad(fwd_emb)
    assert_roundtrip_and_lean(res_emb, "emb_gather")
    assert "scatter_add dT[" in res_emb.backward_source
    assert "scatter_add dScale[" in res_emb.backward_source

    V, D, N = 6, 8, 12
    T = [rng.gauss(0, 1.0) for _ in range(V * D)]
    # Deliberately include repeated indices (e.g. 2 appears 4 times, 0 appears 3 times, 5 unused!)
    Ids = [2, 0, 2, 3, 0, 2, 1, 4, 2, 0, 1, 3]
    Scale = [rng.gauss(0, 1.0) for _ in range(D)]
    dY = [rng.gauss(0, 1.0) for _ in range(N * D)]

    out_emb = interpret_bean(
        typecheck_program(res_emb.backward_program),
        {"T": T, "Ids": Ids, "Scale": Scale, "dY": dY},
        {"V": V, "D": D, "N": N},
    )
    fd_emb = central_finite_diff_vjp(
        fwd_emb, {"T": T, "Ids": Ids, "Scale": Scale}, {"Y": dY}, {"V": V, "D": D, "N": N}, ["T", "Scale"],
    )
    tT = torch.tensor(T, dtype=torch.float64).reshape(V, D).requires_grad_(True)
    tSc = torch.tensor(Scale, dtype=torch.float64, requires_grad=True)
    tY = tT[torch.tensor(Ids, dtype=torch.long)] * tSc
    (tY * torch.tensor(dY, dtype=torch.float64).reshape(N, D)).sum().backward()
    e_t = max_abs_diff(out_emb["dT"], tT.grad.reshape(-1).tolist())
    e_s = max_abs_diff(out_emb["dScale"], tSc.grad.tolist())
    assert e_t < 1e-12 and e_s < 1e-12
    assert max_abs_diff(out_emb["dT"], fd_emb["dT"]) < 1e-7
    # Confirm unused row 5 has exact 0.0 gradient!
    assert all(out_emb["dT"][5 * D + d] == 0.0 for d in range(D))
    print(f"  [PASS] Embedding gather -> scatter_add (repeated + unused indices) vs PyTorch: dT={e_t:.2e}, dScale={e_s:.2e}")

    # Native CPU + CUDA compilation & execution!
    assert_native_cpu_cuda(
        res_emb, "emb_gather",
        [("emb", {"V": 16, "D": 16, "N": 32}, False)],
        targets=("cpu", "cuda"), tol=1e-3,
        input_domains={"Ids": IntDomain(low=0, high_dim="V")},
    )


# ============================================================================
# Main Runner
# ============================================================================

def main() -> None:
    print("Running Comprehensive `bean_grad` + `Bean.Verified.VJP` Test Suite...")
    test_1_elementwise_and_activations()
    test_2_nondiff_ste_and_mask()
    test_3_broadcast_reductions_scan_and_for()
    test_4_gemm_and_linear_gelu()
    test_5_rmsnorm_and_layernorm()
    test_6_flce_backward()
    test_7_flash_attention_backward()
    test_8_embedding_gather_scatter()
    if _cuda_exec_available():
        print("\nALL 8 `bean_grad` TEST SUITES PASSED 100% (PyTorch + FiniteDiff + Lean 4 + Native CPU & CUDA)!")
    else:
        print("\nALL 8 `bean_grad` TEST SUITES PASSED (PyTorch + FiniteDiff + Lean 4 + Native CPU; [SKIP] CUDA GPU execution unavailable)!")


if __name__ == "__main__":
    main()
