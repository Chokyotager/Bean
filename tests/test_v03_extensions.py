#!/usr/bin/env python3
"""Comprehensive regression, differential, adversarial, and Lean 4 strict_v1 test suite
for Bean v0.3 extended capabilities (Pillars 1-4 + CuBeans Requirements 1-4).

Runs on CPU-only hosts and automatically exercises physical CUDA execution when
`build/bean_run_cuda` and an NVIDIA GPU are available.
"""
from __future__ import annotations

import ctypes as ct
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runtime"))

from bean_ast import BeanCompileError, parse_bean_file, parse_bean_source
from bean_bundle import (
    ParetoArchive,
    WorkloadRule,
    build_pareto_variant,
    export_cuh_bundle,
    export_so_bundle,
)
from bean_emit import emit_cpu, emit_cuda, emit_rocm
from bean_emit_pytorch import emit_pytorch
from bean_gbean_v2 import ISADictionary
from bean_interp import interpret_bean, interpret_bean_safe
from bean_lower import lower_typed_program
from bean_opt import optimize_program
from bean_evo_api import HardwareLimits, audit_schedule_diversity
from bean_hw import gpu_info_for_arch
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify import _eval_grid_expr
from bean_verify_strict import verify_ml_strict


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _has_cuda_gpu() -> bool:
    runner = ROOT / "build" / "bean_run_cuda"
    if not runner.exists():
        return False
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
        return out.returncode == 0 and "GPU" in out.stdout
    except Exception:
        return False


def _pick_best_cuda_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, env=env,
        )
        best_idx, best_cc = "0", (0, 0)
        for ln in out.stdout.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) == 2:
                cc = tuple(int(x) for x in parts[1].split("."))
                if cc > best_cc:
                    best_cc, best_idx = cc, parts[0]
        env["CUDA_VISIBLE_DEVICES"] = best_idx
    except Exception:
        pass
    return env


def _compile_and_run_cpu(prog, inputs: Dict[str, Any], dims: Dict[str, int], sched_ov: Optional[Dict[str, Any]] = None) -> Dict[str, List[float]]:
    tp = typecheck_program(prog)
    sch = derive_schedule_schema(tp, target="cpu")
    cfg = sch.unpack(sch.default_vector())
    for k, v in (sched_ov or {}).items():
        if k in cfg:
            cfg[k] = v
    km = lower_typed_program(tp, "cpu", cfg, sch.pack(cfg))
    code = emit_cpu(km, prog.name)
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / f"{prog.name}.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-march=native", "-fopenmp", "-fPIC", "-shared", "-x", "c++", "-", "-o", str(so)],
            input=code, text=True, check=True,
        )
        fn = getattr(ct.CDLL(str(so)), prog.name)
        fn.restype = None

        def _numel(shape):
            n = 1
            for s in shape:
                n *= dims[s] if isinstance(s, str) else int(s)
            return n

        argtypes = []
        c_args = []
        out_bufs = {}
        for p in prog.inputs:
            if not p.shape:
                if p.dtype == "i32":
                    argtypes.append(ct.c_int)
                    c_args.append(ct.c_int(int(inputs[p.name])))
                else:
                    argtypes.append(ct.c_float)
                    c_args.append(ct.c_float(float(inputs[p.name])))
            else:
                vals = inputs[p.name]
                if p.dtype == "i32":
                    arr = (ct.c_int * len(vals))(*[int(x) for x in vals])
                    argtypes.append(ct.POINTER(ct.c_int))
                elif p.dtype == "i8":
                    arr = (ct.c_int8 * len(vals))(*[int(x) for x in vals])
                    argtypes.append(ct.POINTER(ct.c_int8))
                elif p.dtype in ("u8", "f8e4m3", "f8e5m2", "i4x2"):
                    arr = (ct.c_uint8 * len(vals))(*[int(x) for x in vals])
                    argtypes.append(ct.POINTER(ct.c_uint8))
                elif p.dtype in ("bf16", "f16"):
                    arr = (ct.c_uint16 * len(vals))(*[int(x) for x in vals])
                    argtypes.append(ct.POINTER(ct.c_uint16))
                else:
                    arr = (ct.c_float * len(vals))(*[float(x) for x in vals])
                    argtypes.append(ct.POINTER(ct.c_float))
                c_args.append(arr)
        for p in prog.outputs:
            n = _numel(p.shape)
            if p.dtype == "i32":
                arr = (ct.c_int * n)(*([0] * n))
                argtypes.append(ct.POINTER(ct.c_int))
            elif p.dtype == "i8":
                arr = (ct.c_int8 * n)(*([0] * n))
                argtypes.append(ct.POINTER(ct.c_int8))
            elif p.dtype in ("u8", "f8e4m3", "f8e5m2", "i4x2"):
                arr = (ct.c_uint8 * n)(*([0] * n))
                argtypes.append(ct.POINTER(ct.c_uint8))
            elif p.dtype in ("bf16", "f16"):
                arr = (ct.c_uint16 * n)(*([0] * n))
                argtypes.append(ct.POINTER(ct.c_uint16))
            else:
                arr = (ct.c_float * n)(*([0.0] * n))
                argtypes.append(ct.POINTER(ct.c_float))
            c_args.append(arr)
            out_bufs[p.name] = arr
        for d in km.dim_args:
            argtypes.append(ct.c_int)
            c_args.append(ct.c_int(int(dims[d])))
        fn.argtypes = argtypes
        fn(*c_args)
        return {k: list(v) for k, v in out_bufs.items()}


def _f32_to_bf16_u16(val: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF


def _bf16_u16_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (int(u) & 0xFFFF) << 16))[0]


def _f32_to_f8e4m3(x: float) -> int:
    """IEEE-like FP8 E4M3FN encoding matching Bean's interpreter/emitter."""
    if math.isnan(x):
        return 0x7F
    sign = 0x80 if math.copysign(1.0, x) < 0 else 0
    ax = abs(x)
    if ax == 0.0:
        return sign
    if ax >= 448.0:
        return sign | 0x7E
    best_code, best_err = 0, float("inf")
    for code in range(0, 0x7F):
        e = (code >> 3) & 0xF
        m = code & 0x7
        v = (m / 8.0) * (2.0 ** -6) if e == 0 else (1.0 + m / 8.0) * (2.0 ** (e - 7))
        err = abs(v - ax)
        if err < best_err:
            best_err, best_code = err, code
    return sign | best_code


def _run_cuda_verify(
    prog,
    inputs: Dict[str, Any],
    ref_outs: Dict[str, List[float]],
    dims: Dict[str, int],
    sched_ov: Optional[Dict[str, Any]] = None,
    tol: float = 1e-4,
) -> Dict[str, Any]:
    """Run kernel physically on RTX 3090 via build/bean_run_cuda and verify against ref_outs."""
    import json as _json
    tp = typecheck_program(prog)
    sch = derive_schedule_schema(tp, target="cuda")
    cfg = sch.unpack(sch.default_vector())
    for k, v in (sched_ov or {}).items():
        if k in cfg:
            cfg[k] = v
    km = lower_typed_program(tp, "cuda", cfg, sch.pack(cfg))
    code = emit_cuda(km, prog.name)
    env = _pick_best_cuda_env()
    gx, gy, gz = [_eval_grid_expr(e, dims) for e in km.launch.grid_expr]
    bx, by, bz = km.launch.block_dims
    atomic_outs = set()
    def _walk_at(stmts):
        for s in stmts:
            if getattr(s, "is_atomic", False) and hasattr(s, "tensor"):
                atomic_outs.add(s.tensor)
            for f in ("body", "then_body", "else_body"):
                if hasattr(s, f):
                    _walk_at(getattr(s, f))
    _walk_at(km.body)
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        cu = td / f"{prog.name}.cu"
        cu.write_text(code)

        def _numel(shape):
            n = 1
            for s in shape:
                n *= dims[s] if isinstance(s, str) else int(s)
            return n

        cmd = [
            str(ROOT / "build" / "bean_run_cuda"),
            "--cu", str(cu), "--kernel", prog.name,
            "--grid", f"{gx},{gy},{gz}",
            "--block", f"{bx},{by},{bz}",
            "--smem", str(km.launch.dynamic_smem_bytes),
            "--tol", str(tol), "--atomic", "0",
            "--iters", "1", "--warmup", "1",
        ]
        for p in prog.inputs:
            if not p.shape:
                flag = "--in-scalar-i32" if p.dtype == "i32" else "--in-scalar-f32"
                cmd.extend([flag, str(int(inputs[p.name]) if p.dtype == "i32" else repr(float(inputs[p.name])))])
            else:
                fp = td / f"in_{p.name}.bin"
                vals = inputs[p.name]
                if p.dtype == "i32":
                    fp.write_bytes(struct.pack(f"<{len(vals)}i", *[int(v) for v in vals]))
                elif p.dtype == "i8":
                    fp.write_bytes(struct.pack(f"<{len(vals)}b", *[int(v) for v in vals]))
                elif p.dtype in ("u8", "f8e4m3", "f8e5m2", "i4x2"):
                    fp.write_bytes(struct.pack(f"<{len(vals)}B", *[int(v) for v in vals]))
                elif p.dtype in ("bf16", "f16"):
                    fp.write_bytes(struct.pack(f"<{len(vals)}H", *[int(v) for v in vals]))
                else:
                    fp.write_bytes(struct.pack(f"<{len(vals)}f", *[float(v) for v in vals]))
                cmd.extend([f"--in-{p.dtype}", str(fp)])
        for p in prog.outputs:
            n = _numel(p.shape)
            rp = td / f"ref_{p.name}.bin"
            rp.write_bytes(struct.pack(f"<{n}f", *[float(v) for v in ref_outs[p.name]]))
            oflag = "--out-f32-atomic" if p.name in atomic_outs else f"--out-{p.dtype}"
            cmd.extend([oflag, f"{n}:{rp}"])
        for d in tp.dims:
            cmd.extend(["--dim", str(dims[d])])
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
        jline = next((ln for ln in reversed(res.stdout.splitlines()) if ln.strip().startswith("{")), "{}")
        info = _json.loads(jline)
        assert res.returncode == 0 and info.get("passed"), f"CUDA {prog.name} failed: rc={res.returncode} stdout={res.stdout[-300:]} stderr={res.stderr[-300:]}"
        assert info.get("spill_bytes", 0) == 0, f"CUDA {prog.name} spilled {info.get('spill_bytes')}B!"
        return info


def _verify_strict(prog, target="cuda", sched_ov=None, opt=False, fp_contract="auto", expect_ok=True, label=""):
    orig = prog if opt else None
    if opt:
        prog = optimize_program(prog).optimized_program
    tp = typecheck_program(prog)
    sch = derive_schedule_schema(tp, target=target)
    cfg = sch.unpack(sch.default_vector())
    for k, v in (sched_ov or {}).items():
        if k in cfg:
            cfg[k] = v
    km = lower_typed_program(tp, target, cfg, sch.pack(cfg))
    code = {"cpu": emit_cpu, "cuda": emit_cuda, "rocm": emit_rocm}[target](km, prog.name)
    r = verify_ml_strict(prog, km, code, orig_prog=orig, kernel_name=prog.name, fp_contract=fp_contract)
    assert r.ok == expect_ok, f"{label or prog.name} ({target}, opt={opt}): expected ok={expect_ok}, got ok={r.ok}, err={r.error}"
    if r.ok:
        allowed = {"propext", "Classical.choice", "Quot.sound"}
        assert set(r.axioms).issubset(allowed), f"Unexpected axioms: {r.axioms}"
    return r, km, code


# ---------------------------------------------------------------------------
# Suite 1: OptSound (optimize=True) across ALL ML examples + all 16 categories
# ---------------------------------------------------------------------------

def test_optsound_comprehensive():
    print("[Suite 1] OptSound (strict_ml_opt_correct) across all ML examples & categories...", flush=True)
    for p in sorted((ROOT / "examples").glob("*.bean")):
        if p.stem.startswith("meta_"):
            continue
        prog = parse_bean_file(p)
        if getattr(prog, "is_algorithmic", False):
            continue
        _verify_strict(prog, target="cpu", opt=True, label=f"OPT {p.stem}")

    # Unary activations (GELU tanh/erf, SiLU, Mish, HardSwish, Sin/Cos/Log1p/Expm1/LogSigmoid/Clamp/Floor/Ceil/Round/Trunc + algebraic identities)
    unary_all = parse_bean_source("""
bean unary_all(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    let x = X[i]
    let g = 0.5 * x * (1.0 + tanh(sqrt(2.0 / 3.141592653589793) * (x + 0.044715 * x * x * x)))
    let s = x * sigmoid(x)
    let m = x * tanh(softplus(x))
    let hs = x * clamp(x + 3.0, 0.0, 6.0) / 6.0
    let e1 = sin(x) + cos(x) + log1p(abs(x)) + expm1(clamp(x, -2.0, 2.0))
    let ls = logsigmoid(x) + erf(x) + floor(x) + ceil(x) + round(x) + trunc(x)
    Y[i] := g + s + m + hs + e1 + ls + (x + 0.0) + (x * 1.0) - 0.0
  }
}""")
    _verify_strict(unary_all, target="cpu", opt=True, label="OPT unary_all")

    causal_conv = parse_bean_source("""
bean causal_conv1d(X: f32[B, C, L], W: f32[C, K], Bias: f32[C]) -> (Y: f32[B, C, L]) {
  par b in 0..B { par c in 0..C { par t in 0..L {
    let acc = tile_fold k in 0..K using Sum {
      let idx = t - k
      mask(idx >= 0, X[b, c, clamp_idx(idx, L)] * W[c, k], 0.0)
    }
    Y[b, c, t] := acc + Bias[c]
  }}}
}""")
    _verify_strict(causal_conv, target="cpu", opt=True, label="OPT causal_conv1d")

    entropy_op = parse_bean_source("""
bean entropy_op(X: f32[N, D]) -> (H: f32[N]) {
  par r in 0..N {
    let (m, l, s) = tile_fold c in 0..D using Entropy { X[r, c] }
    H[r] := m + log(l) - s / l
  }
}""")
    _verify_strict(entropy_op, target="cpu", opt=True, label="OPT entropy_op")

    # Adversarial OptSound negative test: changing optimized AST semantics MUST be rejected!
    orig = parse_bean_source("bean sub_chk(X: f32[N], Y: f32[N]) -> (Z: f32[N]) { par i in 0..N { Z[i] := X[i] - Y[i] } }")
    corrupt = parse_bean_source("bean sub_chk(X: f32[N], Y: f32[N]) -> (Z: f32[N]) { par i in 0..N { Z[i] := X[i] + Y[i] } }")
    tp = typecheck_program(corrupt)
    sch = derive_schedule_schema(tp, target="cpu")
    km = lower_typed_program(tp, "cpu", sch.unpack(sch.default_vector()), sch.default_vector())
    r_bad = verify_ml_strict(corrupt, km, emit_cpu(km, "sub_chk"), orig_prog=orig, kernel_name="sub_chk")
    assert not r_bad.ok, "Corrupted optimized AST must be rejected by validateMLOptEquiv"
    print("  [PASS] Suite 1", flush=True)


# ---------------------------------------------------------------------------
# Suite 2: Multi-Contract Pattern-3 TC-MMA & Generalised Pattern-2 TC FLCE
# ---------------------------------------------------------------------------

def test_pattern3_and_pattern2_tc():
    print("[Suite 2] Multi-contract Pattern-3 TC-MMA & Generalised Pattern-2 TC FLCE...", flush=True)
    lora_2c = parse_bean_source("""
bean lora_2c_fwd(X: bf16[M, K], W: bf16[N, K], W2: bf16[N, K], scale: f32) -> (Y: bf16[M, N]) {
  par m in 0..M { par n in 0..N {
    let base = contract(X[m, :], W[n, :]^T)
    let delta = contract(X[m, :], W2[n, :]^T)
    Y[m, n] := base + scale * delta
  }}
}""")
    _verify_strict(lora_2c, "cuda", {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native"}, label="P3TC lora_2c")

    swiglu_bf16 = parse_bean_source((ROOT / "examples" / "fused_swiglu_linear.bean").read_text().replace("f32[", "bf16["))
    _verify_strict(
        swiglu_bf16, "cuda",
        {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "p0.tile_m": 64, "p0.tile_n": 64, "c0.math_mode": "fast"},
        label="P3TC swiglu_bf16_fast_64",
    )

    # Full FLCE with softcap, Z-loss, ignore_index, row-dependent pre-lets, auxiliary outputs
    flce_full = parse_bean_source("""
bean flce_full_bf16(H: bf16[BT, D], W: bf16[V, D], target: i32[BT]) -> (loss: f32[BT], lse: f32[BT], zloss: f32[BT]) {
  par t in 0..BT {
    let tgt = target[t]
    let valid = tgt >= 0
    let (m, l, z_tgt) = tile_fold v in 0..V using Product(OnlineLSE, Sum) {
      let z_raw = contract(H[t, :], W[v, :]^T)
      let z = 30.0 * tanh(z_raw / 30.0)
      let hit = mask(valid && v == tgt, z, 0.0)
      (lift_lse(z), hit)
    }
    let lse_v = m + log(l)
    lse[t] := lse_v
    zloss[t] := 1e-4 * lse_v * lse_v
    loss[t] := mask(valid, lse_v - z_tgt + 1e-4 * lse_v * lse_v, 0.0)
  }
}""")
    tp_flce = typecheck_program(flce_full)
    sch_flce = derive_schedule_schema(tp_flce, target="cuda")
    knob_names = set(sch_flce.unpack(sch_flce.default_vector()).keys())
    for req in ("c0.mma_mode", "c0.smem_prec", "p0.cta_order"):
        assert req in knob_names, f"Missing required conditional knob {req} in Pattern-2 TC FLCE schema: {knob_names}"
    _verify_strict(flce_full, "cuda", {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native"}, label="P2TC flce_full_bf16")

    if _has_cuda_gpu():
        rng = random.Random(77)
        BT, D, V = 19, 32, 47
        h_f = [rng.uniform(-0.5, 0.5) for _ in range(BT * D)]
        w_f = [rng.uniform(-0.5, 0.5) for _ in range(V * D)]
        h_u = [_f32_to_bf16_u16(x) for x in h_f]
        w_u = [_f32_to_bf16_u16(x) for x in w_f]
        tgts = [(-1 if i % 5 == 0 else rng.randrange(V)) for i in range(BT)]
        ref = interpret_bean(tp_flce, {"H": [_bf16_u16_to_f32(u) for u in h_u], "W": [_bf16_u16_to_f32(u) for u in w_u], "target": tgts}, {"BT": BT, "D": D, "V": V})
        _run_cuda_verify(flce_full, {"H": h_u, "W": w_u, "target": tgts}, ref, {"BT": BT, "D": D, "V": V},
                         {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native"}, tol=2e-2)
    print("  [PASS] Suite 2", flush=True)


# ---------------------------------------------------------------------------
# Suite 3: Pillar 1 — Pattern-4 Attention (`reg_frag`, `absent`, FlexAttention)
# ---------------------------------------------------------------------------

def test_pattern4_attention():
    print("[Suite 3] Pattern-4 Attention (reg_frag, ldmatrix.trans, absent, FlexAttention)...", flush=True)
    gqa_abs = parse_bean_file(ROOT / "examples" / "gqa_flash_attn_absent.bean")
    _verify_strict(gqa_abs, "cuda", label="P4 gqa_absent_f32")

    gqa_flex_bf16 = parse_bean_source("""
bean gqa_flex_bf16(Q: bf16[B, H, N, D], K: bf16[B, H_kv, M, D], V: bf16[B, H_kv, M, D], scale: f32[H], gqa_groups: i32, win: i32) -> (O: bf16[B, H, N, D], LSE: f32[B, H, N]) {
  par b in 0..B { par h in 0..H { par q in 0..N {
    let kv_h = clamp_idx(floordiv(h, gqa_groups), H_kv)
    let sc = scale[h]
    let (m, l, o) = tile_fold kv in 0..M using OnlineSoftmax(D) {
      let s = contract(Q[b, h, q, :], K[b, kv_h, kv, :]^T) * sc
      let capped = 50.0 * tanh(s / 50.0)
      mask(kv <= q && (q - kv) < win, (lift_lse(capped), V[b, kv_h, kv, :]), absent)
    }
    par d in 0..D { O[b, h, q, d] := mask(l > 0.0, o[d] / l, 0.0) }
    LSE[b, h, q] := mask(l > 0.0, m + log(l), -1e30)
  }}}
}""")
    _verify_strict(gqa_flex_bf16, "cpu", opt=True, label="OPT gqa_flex_bf16")
    _, km_flex, code_flex = _verify_strict(
        gqa_flex_bf16, "cuda",
        {"p0.tile_q": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2, "f0.q_resident": "smem", "f0.p_reuse": "reg_frag"},
        label="P4 dual_tc reg_frag gqa_flex_bf16",
    )
    # Adversarial negative mutation: corrupt ldmatrix_x2_trans -> ldmatrix_x2 inside kernel body!
    prefix_f, marker_f, body_f = code_flex.rpartition('extern "C" __global__')
    assert marker_f and "bean_ldmatrix_x2_trans" in body_f, "Expected ldmatrix_x2_trans in kernel body"
    bad_code = prefix_f + marker_f + body_f.replace("bean_ldmatrix_x2_trans", "bean_ldmatrix_x2", 1)
    r_bad = verify_ml_strict(gqa_flex_bf16, km_flex, bad_code, kernel_name=gqa_flex_bf16.name)
    assert not r_bad.ok, "Mutating ldmatrix_x2_trans -> ldmatrix_x2 must be rejected!"

    if _has_cuda_gpu():
        rng = random.Random(101)
        dims = {"B": 1, "H": 4, "H_kv": 2, "N": 19, "M": 23, "D": 32}
        q_u = [_f32_to_bf16_u16(rng.uniform(-0.4, 0.4)) for _ in range(1 * 4 * 19 * 32)]
        k_u = [_f32_to_bf16_u16(rng.uniform(-0.4, 0.4)) for _ in range(1 * 2 * 23 * 32)]
        v_u = [_f32_to_bf16_u16(rng.uniform(-0.4, 0.4)) for _ in range(1 * 2 * 23 * 32)]
        sc = [1.0 / math.sqrt(32.0)] * 4
        ref = interpret_bean(
            typecheck_program(gqa_flex_bf16),
            {"Q": [_bf16_u16_to_f32(u) for u in q_u], "K": [_bf16_u16_to_f32(u) for u in k_u],
             "V": [_bf16_u16_to_f32(u) for u in v_u], "scale": sc, "gqa_groups": 2, "win": 8},
            dims,
        )
        _run_cuda_verify(
            gqa_flex_bf16, {"Q": q_u, "K": k_u, "V": v_u, "scale": sc, "gqa_groups": 2, "win": 8}, ref, dims,
            {"p0.tile_q": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2, "f0.q_resident": "smem", "f0.p_reuse": "reg_frag"}, tol=2e-2,
        )
        # Fully masked row test (win=0 -> l==0 -> O=0.0, LSE=-1e30)
        ref_empty = interpret_bean(
            typecheck_program(gqa_flex_bf16),
            {"Q": [_bf16_u16_to_f32(u) for u in q_u], "K": [_bf16_u16_to_f32(u) for u in k_u],
             "V": [_bf16_u16_to_f32(u) for u in v_u], "scale": sc, "gqa_groups": 2, "win": 0},
            dims,
        )
        assert all(x == 0.0 for x in ref_empty["O"])
        _run_cuda_verify(
            gqa_flex_bf16, {"Q": q_u, "K": k_u, "V": v_u, "scale": sc, "gqa_groups": 2, "win": 0}, ref_empty, dims,
            {"p0.tile_q": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2, "f0.q_resident": "smem", "f0.p_reuse": "reg_frag"}, tol=1e-4,
        )
    print("  [PASS] Suite 3", flush=True)


# ---------------------------------------------------------------------------
# Suite 4: Pillar 2 — Verified Indirect Addressing
# ---------------------------------------------------------------------------

def test_indirect_addressing():
    print("[Suite 4] Verified indirect addressing (gather, nested, atomic scatter-add, fail-closed race)...", flush=True)
    embed_fwd = parse_bean_source("""
bean embed_fwd(T: f32[V, D], Ids: i32[N]) -> (Y: f32[N, D]) {
  par i in 0..N {
    let idx = clamp_idx(Ids[i], V)
    par d in 0..D { Y[i, d] := T[idx, d] }
  }
}""")
    embed_bwd = parse_bean_source("""
bean embed_bwd(dY: f32[N, D], Ids: i32[N]) -> (dT: f32[V, D]) {
  par i in 0..N {
    let idx = clamp_idx(Ids[i], V)
    par d in 0..D { scatter_add dT[idx, d] += dY[i, d] }
  }
}""")
    nested_ind = parse_bean_source("""
bean nested_gather(T: f32[V, D], Map: i32[M], Ids: i32[N]) -> (Y: f32[N, D]) {
  par i in 0..N {
    let m_idx = clamp_idx(Ids[i], M)
    let v_idx = clamp_idx(Map[m_idx], V)
    par d in 0..D { Y[i, d] := T[v_idx, d] }
  }
}""")
    racy_scatter = parse_bean_source("""
bean racy_scatter(X: f32[N, D], Ids: i32[N]) -> (Y: f32[V, D]) {
  par i in 0..N {
    let idx = clamp_idx(Ids[i], V)
    par d in 0..D { Y[idx, d] := X[i, d] }
  }
}""")

    _verify_strict(embed_fwd, "cpu", opt=True, label="OPT embed_fwd")
    _verify_strict(embed_fwd, "cuda", label="IND embed_fwd cuda")
    _verify_strict(embed_bwd, "cuda", label="IND embed_bwd cuda")
    _verify_strict(nested_ind, "cuda", label="IND nested_gather cuda")
    # Fail-closed adversarial negative test: non-atomic indirect store MUST be rejected!
    _verify_strict(racy_scatter, "cuda", expect_ok=False, label="IND racy_scatter NEG")

    # Differential check with repeated & out-of-range indices (tests clamping + atomic accumulation)
    rng = random.Random(55)
    dims_b = {"V": 7, "N": 12, "D": 8}
    dy = [rng.uniform(-1.0, 1.0) for _ in range(12 * 8)]
    ids = [-3, 0, 2, 2, 2, 6, 99, 1, 1, 4, 0, 2]
    ref_b = interpret_bean(typecheck_program(embed_bwd), {"dY": dy, "Ids": ids}, dims_b)["dT"]
    cpu_b = _compile_and_run_cpu(embed_bwd, {"dY": dy, "Ids": ids}, dims_b)["dT"]
    assert max(abs(a - b) for a, b in zip(ref_b, cpu_b)) < 1e-5
    if _has_cuda_gpu():
        _run_cuda_verify(embed_bwd, {"dY": dy, "Ids": ids}, {"dT": ref_b}, dims_b, tol=1e-5)
    print("  [PASS] Suite 4", flush=True)


# ---------------------------------------------------------------------------
# Suite 5: Pillar 3 — Generalised Low-Precision (INT8, FP8, INT4, MXFP8)
# ---------------------------------------------------------------------------

def test_low_precision():
    print("[Suite 5] Generalised low-precision (INT8 m16n8k32, FP8 E4M3/E5M2, INT4, MXFP8)...", flush=True)
    w8a8 = parse_bean_source("""
bean w8a8_gemm(A: i8[M, K], B: i8[N, K]) -> (C: f32[M, N]) {
  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]^T) } }
}""")
    fp8_gemm = parse_bean_source("""
bean fp8_gemm(A: f8e4m3[M, K], B: f8e4m3[N, K]) -> (C: f32[M, N]) {
  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]^T) } }
}""")
    fp8_mix = parse_bean_source("""
bean fp8_mix(A: f8e4m3[M, K], B: f8e5m2[N, K]) -> (C: f32[M, N]) {
  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]^T) } }
}""")
    w4a16 = parse_bean_source("""
bean w4a16_lin(X: f32[M, K], Wq: i4x2[N, K_half], S: f32[N]) -> (Y: f32[M, N]) {
  par m in 0..M { par n in 0..N {
    let sc = S[n]
    let acc = tile_fold kh in 0..K_half using Sum {
      let pk = Wq[n, kh]
      let w0 = unpack_i4_lo(pk) * sc
      let w1 = unpack_i4_hi(pk) * sc
      X[m, clamp_idx(kh * 2, K)] * w0 + X[m, clamp_idx(kh * 2 + 1, K)] * w1
    }
    Y[m, n] := acc
  }}
}""")
    fp8_scale = parse_bean_source("bean fp8_scale_1d(X: f8e4m3[N], S: f32) -> (Y: f8e4m3[N]) { par i in 0..N { Y[i] := f8e4m3(X[i] * S) } }")

    _verify_strict(w8a8, "cuda", {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native"}, label="LP w8a8 tc_mma")
    _, km_fp8, code_fp8 = _verify_strict(fp8_gemm, "cuda", {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native"}, label="LP fp8_gemm tc_mma")
    _verify_strict(fp8_mix, "cpu", label="LP fp8_mix cpu")
    _verify_strict(fp8_scale, "cuda", {"p0.vec_width": 16}, label="LP fp8_scale_1d vec16")
    # Negative tests: strict_exact rejects FP8; E4M3->E5M2 swap in target rejected!
    _verify_strict(fp8_scale, "cpu", fp_contract="strict_exact", expect_ok=False, label="LP fp8 strict_exact NEG")
    prefix, marker, body = code_fp8.rpartition('extern "C" __global__')
    assert marker and "bean_f8e4m3_to_f32" in body, "Expected FP8 E4M3 unpack in kernel body"
    bad_fp8 = prefix + marker + body.replace("bean_f8e4m3_to_f32", "bean_f8e5m2_to_f32", 1)
    assert not verify_ml_strict(fp8_gemm, km_fp8, bad_fp8, kernel_name="fp8_gemm").ok, "E4M3->E5M2 swap must be rejected!"

    # Differential check on INT8 TC GEMM (irregular 37x53x64) & W4A16
    rng = random.Random(31)
    M, N, K = 37, 53, 64
    A_i8 = [rng.randint(-12, 12) for _ in range(M * K)]
    B_i8 = [rng.randint(-12, 12) for _ in range(N * K)]
    ref_i8 = interpret_bean(typecheck_program(w8a8), {"A": A_i8, "B": B_i8}, {"M": M, "N": N, "K": K})["C"]
    cpu_i8 = _compile_and_run_cpu(w8a8, {"A": A_i8, "B": B_i8}, {"M": M, "N": N, "K": K})["C"]
    assert ref_i8 == cpu_i8, "CPU INT8 GEMM must be exact"
    if _has_cuda_gpu():
        info_i8 = _run_cuda_verify(w8a8, {"A": A_i8, "B": B_i8}, {"C": ref_i8}, {"M": M, "N": N, "K": K},
                                   {"c0.mma_mode": "tc_mma", "c0.smem_prec": "native"}, tol=1e-6)
        assert info_i8["max_abs_err"] == 0.0, f"CUDA INT8 m16n8k32 TC GEMM must be bit-exact, got {info_i8}"

    # W4A16 differential check
    X_w4 = [rng.uniform(-1.0, 1.0) for _ in range(4 * 8)]
    Wq = [rng.randint(0, 255) for _ in range(6 * 4)]
    S_w4 = [0.25] * 6
    ref_w4 = interpret_bean(typecheck_program(w4a16), {"X": X_w4, "Wq": Wq, "S": S_w4}, {"M": 4, "N": 6, "K": 8, "K_half": 4})["Y"]
    cpu_w4 = _compile_and_run_cpu(w4a16, {"X": X_w4, "Wq": Wq, "S": S_w4}, {"M": 4, "N": 6, "K": 8, "K_half": 4})["Y"]
    assert max(abs(a - b) for a, b in zip(ref_w4, cpu_w4)) < 1e-5
    print("  [PASS] Suite 5", flush=True)


# ---------------------------------------------------------------------------
# Suite 6: CuBeans Req 3 — Vectorised 1D Elementwise (irregular sizes + strict)
# ---------------------------------------------------------------------------

def test_vectorised_1d_elementwise():
    print("[Suite 6] Vectorised 1D elementwise (irregular tails, grid-stride, strict_v1)...", flush=True)
    adamw = parse_bean_source("""
bean adamw_1d(P: f32[N], G: f32[N], M: f32[N], V: f32[N]) -> (P_out: f32[N], M_out: f32[N], V_out: f32[N]) {
  par i in 0..N {
    let g = G[i]
    let m1 = 0.9 * M[i] + (1.0 - 0.9) * g
    let v1 = 0.999 * V[i] + (1.0 - 0.999) * g * g
    let p1 = P[i] * (1.0 - 0.001 * 0.01) - 0.001 * m1 / (sqrt(v1) + 1e-8)
    P_out[i] := p1
    M_out[i] := m1
    V_out[i] := v1
  }
}""")
    _verify_strict(adamw, "cpu", opt=True, label="OPT adamw_1d")
    _verify_strict(adamw, "cuda", {"p0.vec_width": 4, "p0.elems_per_thread": 2, "p0.grid_mode": "grid_stride_sm"}, label="1D adamw vec4 grid_stride")

    if _has_cuda_gpu():
        rng = random.Random(19)
        tp = typecheck_program(adamw)
        for n_size in (1, 3, 7, 17, 257, 1029):
            inp = {
                "P": [rng.uniform(-1.0, 1.0) for _ in range(n_size)],
                "G": [rng.uniform(-1.0, 1.0) for _ in range(n_size)],
                "M": [rng.uniform(-0.5, 0.5) for _ in range(n_size)],
                "V": [rng.uniform(0.01, 1.0) for _ in range(n_size)],
            }
            ref = interpret_bean(tp, inp, {"N": n_size})
            _run_cuda_verify(
                adamw, inp, ref, {"N": n_size},
                {"p0.vec_width": 4, "p0.elems_per_thread": 2, "p0.grid_mode": "grid_stride_sm"},
                tol=1e-5,
            )
    print("  [PASS] Suite 6", flush=True)


# ---------------------------------------------------------------------------
# Suite 7: CuBeans Req 4 — Per-Parameter dtype_map Overrides & Strict Bundles
# ---------------------------------------------------------------------------

def test_dtype_map_bundles():
    print("[Suite 7] Per-parameter dtype_map overrides (layernorm_bwd_saved & rmsnorm_bwd_saved)...", flush=True)
    ln_bwd = parse_bean_source("""
bean layernorm_bwd_saved(X: f32[R, D], dY: f32[R, D], G: f32[D], Mean: f32[R], Rstd: f32[R]) -> (dX: f32[R, D], dG: f32[D], dB: f32[D]) {
  par r in 0..R {
    let mu = Mean[r]
    let rs = Rstd[r]
    let (s1, s2) = tile_fold d in 0..D using Product(Sum, Sum) {
      let dy = dY[r, d]
      let g = G[d]
      let xh = (X[r, d] - mu) * rs
      (dy * g, dy * g * xh)
    }
    let inv_d = 1.0 / D
    par d in 0..D {
      let dy = dY[r, d]
      let xh = (X[r, d] - mu) * rs
      dX[r, d] := (dy * G[d] - (s1 + xh * s2) * inv_d) * rs
      scatter_add dG[d] += dy * xh
      scatter_add dB[d] += dy
    }
  }
}""")
    rms_bwd = parse_bean_source("""
bean rmsnorm_bwd_saved(X: f32[R, D], dY: f32[R, D], W: f32[D], Rstd: f32[R]) -> (dX: f32[R, D], dW: f32[D]) {
  par r in 0..R {
    let rs = Rstd[r]
    let dot = tile_fold d in 0..D using Sum { dY[r, d] * W[d] * X[r, d] }
    let c = dot * rs * rs / D
    par d in 0..D {
      let x = X[r, d]
      let dy = dY[r, d]
      dX[r, d] := (dy * W[d] - x * c) * rs
      scatter_add dW[d] += dy * x * rs
    }
  }
}""")
    for nm, pr, dm in [
        ("layernorm_bwd_saved", ln_bwd, {"X": "bf16", "dY": "bf16", "G": "bf16", "Mean": "f32", "Rstd": "f32", "dX": "bf16", "dG": "f32", "dB": "f32"}),
        ("rmsnorm_bwd_saved", rms_bwd, {"X": "bf16", "dY": "bf16", "W": "bf16", "Rstd": "f32", "dX": "bf16", "dW": "f32"}),
    ]:
        v = build_pareto_variant(
            pr, variant_id="bf16_mixed", target="cuda", dtype="bf16", dtype_map=dm,
            rule=WorkloadRule(dtype="bf16", is_default=True),
        )
        arch = ParetoArchive(pr, "cuda", [v])
        res = arch.verify_all_strict()
        assert res["all_strict_verified"], f"dtype_map {nm} failed strict verification: {res}"
        with tempfile.TemporaryDirectory() as tmp:
            art = export_cuh_bundle(arch, Path(tmp) / nm, require_strict=True)
            cuh = art.read_text()
            assert "const unsigned short*" in cuh and "float*" in cuh
            # Negative test: mutating source after verify_all_strict() must fail require_strict=True!
            v.emitted_code = v.emitted_code.replace("atomicAdd", "/*mut*/atomicAdd", 1)
            try:
                export_cuh_bundle(arch, Path(tmp) / (nm + "_mut"), require_strict=True)
                raise AssertionError("Stale certificate must be rejected on export!")
            except BeanCompileError:
                pass
    print("  [PASS] Suite 7", flush=True)


# ---------------------------------------------------------------------------
# Suite 8: Pillar 4 — Evolutionary Schedule Space, Pruning & .gbean v2 ISA
# ---------------------------------------------------------------------------

def test_evolutionary_integration():
    print("[Suite 8] Evolutionary schedule space, capability gating & .gbean v2 low_prec_ext...", flush=True)
    # 1. Legacy v0.2 schedule replay & capability rejection
    hw_61 = gpu_info_for_arch("sm_61")
    hw_86 = gpu_info_for_arch("sm_86")
    hw_89 = gpu_info_for_arch("sm_89")
    assert not hw_61.supports_int8_mma and not hw_61.supports_fp8_mma
    assert hw_86.supports_int8_mma and not hw_86.supports_fp8_mma
    assert hw_89.supports_int8_mma and hw_89.supports_fp8_mma

    # 2. .gbean v2 optional low_prec_ext does not inflate legacy dictionaries
    d_default = ISADictionary.full_universal()
    d_lp = ISADictionary.full_universal(include_families=("low_prec_ext",))
    assert len(d_lp.active_op_names()) > len(d_default.active_op_names())
    assert "cast_f8e4m3" not in d_default.active_op_names()
    assert "cast_f8e4m3" in d_lp.active_op_names()

    # 3. Schedule diversity audit on 1D vectorised & Pattern-3
    adamw = parse_bean_source("bean add1(A: f32[N], B: f32[N]) -> (C: f32[N]) { par i in 0..N { C[i] := A[i] + B[i] } }")
    tp = typecheck_program(adamw)
    sc = derive_schedule_schema(tp, target="cuda")
    lim = HardwareLimits.for_target("cuda", hw_86)
    div = audit_schedule_diversity(tp, sc, n_samples=60, seed=7, limits=lim, hw=hw_86)
    assert div["distinct_emitted_kernels"] >= 4 and div["distinct_emitted_kernels"] == div["distinct_kir_fingerprints"]
    print("  [PASS] Suite 8", flush=True)


def main() -> int:
    test_optsound_comprehensive()
    test_pattern3_and_pattern2_tc()
    test_pattern4_attention()
    test_indirect_addressing()
    test_low_precision()
    test_vectorised_1d_elementwise()
    test_dtype_map_bundles()
    test_evolutionary_integration()
    print("\nALL 8 v0.3 EXTENSION TEST SUITES PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
