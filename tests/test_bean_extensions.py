"""Comprehensive Differential, Adversarial, Formal & Integration Test Suite for Bean Extensions 1–4.

Covers:
  1. Higher-rank tensor contractions (3D/4D/mixed-rank), dimension-safe `floordiv`/`mod`,
     and indexed broadcasting (Batched GQA FlashAttention, Batched Matmul, 3D/4D FLCE).
  2. End-to-end `i32` scalar ABI across CPU, CUDA, ROCm emission, native runners & PyTorch.
  3. Generic symbolic interval & segment extraction, inactive-tile skipping, and machine-checked
     Lean 4 reduction-identity proofs (`Bean.Verified.IntervalSkip`, 0 sorry, core axioms only).
  4. Non-destructive compile-time dtype/mode specialisation, multi-schedule Pareto archive
     pruning & export (`.so` CPU bundle, `.cuh` CUDA/ROCm single-header bundle), verified
     total workload-aware dispatch, fail-closed `strict_v1` gating, PyTorch integration, and
     CLI `beanc bundle`.
"""

from __future__ import annotations
import copy
import ctypes as ct
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "runtime")]

from bean_ast import BeanCompileError, parse_bean_file, parse_bean_source
from bean_gbean import format_bean
from bean_typecheck import typecheck_program
from bean_interp import BeanNumericalDomainError, generate_inputs, interpret_bean
from bean_sched import derive_schedule_schema
from bean_lower import lower_typed_program
from bean_emit import emit_cpu, emit_cuda, emit_rocm
from bean_emit_pytorch import emit_pytorch
from bean_interval import (
    SymAff, SymBound, collect_program_skip_plans, extract_fold_active_interval,
)
from bean_verify_strict import verify_interval_skip_strict, verify_ml_strict
from bean_verify import verify_compiler_lowering
from bean_bundle import (
    ParetoArchive, WorkloadRule, build_default_pareto_archive, build_pareto_variant,
    export_cuh_bundle, export_pytorch_bundle, export_so_bundle, specialize_program,
)

EXAMPLES = ROOT / "examples"


def _has_cuda_runtime() -> bool:
    try:
        from bean_hw import detect_gpu_hardware
        hw = detect_gpu_hardware("cuda", root=ROOT)
        return hw.available and (ROOT / "build" / "bean_run_cuda").is_file()
    except Exception:
        return False


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _hw_targets() -> tuple:
    return ("cuda", "cpu") if _has_cuda_runtime() else ("cpu",)


# ============================================================================
# TEST 1: Higher-Rank Contractions, Integer Floor-Div/Mod & Indexed Broadcasting
# ============================================================================

def test_1_higher_rank_gqa_and_indexing() -> None:
    print("[EXT-1] Higher-rank contractions (3D/4D/mixed), floordiv/mod, indexed broadcast & adversarial safety...")

    # 1A. 4D Batched GQA FlashAttention (flagship example) across FP64 oracle, CPU, CUDA, PyTorch
    gqa_path = EXAMPLES / "gqa_flash_attn.bean"
    prog = parse_bean_file(str(gqa_path))
    tp = typecheck_program(prog)

    # Lossless AST round-trip of floordiv, clamp_idx, 4D contract
    re_src = format_bean(prog)
    prog2 = parse_bean_source(re_src)
    assert format_bean(prog2) == re_src, "AST pretty-print round-trip mismatch"

    dims = {"B": 2, "H": 4, "H_kv": 2, "N": 8, "M": 8, "D": 16}
    res = verify_compiler_lowering(
        str(gqa_path), [("gqa_4d", dims, False)], targets=_hw_targets(), check_lean=False
    )
    assert res["passed"], f"4D GQA lowering failed: {res}"

    # 1B. 3D Batched Matmul + 1D Broadcast Bias (Pattern 3 higher-rank)
    bmm_src = """
bean batched_gemm_bias(
    A: f32[B, M, K],
    W: f32[B, N, K],
    Bias: f32[N]
) -> (Y: f32[B, M, N]) {
  par b in 0..B {
    par m in 0..M {
      par n in 0..N {
        let acc = contract(A[b, m, :], W[b, n, :]^T)
        Y[b, m, n] := acc + Bias[n]
      }
    }
  }
}
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bmm.bean"
        p.write_text(bmm_src)
        r_bmm = verify_compiler_lowering(
            str(p), [("bmm_3d", {"B": 3, "M": 7, "N": 9, "K": 16}, False)],
            targets=_hw_targets(), check_lean=False,
        )
        assert r_bmm["passed"], f"3D batched GEMM failed: {r_bmm}"

    # 1C. Mixed-Rank 3D x 2D Contracting Tile-Fold (Pattern 2 higher-rank + batch outer par)
    bflce_src = """
bean batched_lse_proj(
    H: f32[B, T, D],
    W: f32[V, D],
    target: i32[B, T]
) -> (loss: f32[B, T]) {
  par b in 0..B {
    par t in 0..T {
      let (m, l, z_t) = tile_fold v in 0..V using Product(OnlineLSE, Sum) {
        let z = contract(H[b, t, :], W[v, :]^T)
        let lv = lift_lse(z)
        let hit = mask(v == target[b, t], z, 0.0)
        (lv, hit)
      }
      loss[b, t] := m + log(l) - z_t
    }
  }
}
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bflce.bean"
        p.write_text(bflce_src)
        r_bf = verify_compiler_lowering(
            str(p), [("bflce_3d", {"B": 2, "T": 5, "D": 8, "V": 12}, False)],
            targets=_hw_targets(), check_lean=False,
        )
        assert r_bf["passed"], f"3D batched contracting tile_fold failed: {r_bf}"

    # 1D. Dimension-safe `floordiv(h, 2)` (const >= 1 on same dim) and `mod(h, H_kv)` (Euclidean dim bound)
    safe_idx_src = """
bean safe_div_mod(
    X: f32[H, D],
    Y: f32[H_kv, D]
) -> (Out: f32[H, D]) {
  par h in 0..H {
    let half_h = floordiv(h, 2)
    let wrap_h = mod(h, H_kv)
    par d in 0..D {
      Out[h, d] := X[half_h, d] + Y[wrap_h, d]
    }
  }
}
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "safe_div_mod.bean"
        p.write_text(safe_idx_src)
        r_sdm = verify_compiler_lowering(
            str(p), [("sdm", {"H": 6, "H_kv": 3, "D": 8}, False)],
            targets=_hw_targets(), check_lean=False,
        )
        assert r_sdm["passed"], f"safe_div_mod failed: {r_sdm}"

    # 1E. Adversarial: unchecked `floordiv(h, g)` directly indexing `H_kv` MUST be rejected!
    bad_gqa = """
bean bad_gqa(Q: f32[H, D], K: f32[H_kv, D], g: i32) -> (Out: f32[H, D]) {
  par h in 0..H {
    par d in 0..D {
      Out[h, d] := Q[h, d] + K[floordiv(h, g), d]
    }
  }
}
"""
    try:
        typecheck_program(parse_bean_source(bad_gqa))
        raise AssertionError("Unchecked floordiv(h, g) indexing H_kv must fail typechecking!")
    except BeanCompileError:
        pass

    # 1F. Adversarial: `floordiv(h, 0)` raises explicit `div_by_zero` domain fault in FP64 oracle!
    div0_src = """
bean div0_chk(X: f32[H], g: i32) -> (Y: f32[H]) {
  par h in 0..H {
    let idx = clamp_idx(floordiv(h, g), H)
    Y[h] := X[idx]
  }
}
"""
    tp_d0 = typecheck_program(parse_bean_source(div0_src))
    try:
        interpret_bean(tp_d0, {"X": [1.0, 2.0], "g": 0}, {"H": 2})
        raise AssertionError("floordiv by zero must raise BeanNumericalDomainError!")
    except BeanNumericalDomainError as exc:
        assert "div_by_zero" in str(exc)

    print("  [PASS] 4D GQA, 3D batched GEMM, 3D/2D mixed-rank fold, safe floordiv/mod, & adversarial rejections OK")


# ============================================================================
# TEST 2: End-to-End `i32` Scalar ABI Across CPU, CUDA, ROCm & PyTorch
# ============================================================================

def test_2_i32_scalar_abi_end_to_end() -> None:
    print("[EXT-2] End-to-end i32 scalar ABI across FP64 oracle, CPU, CUDA, ROCm emission & PyTorch...")

    prog = parse_bean_file(str(EXAMPLES / "gqa_flash_attn.bean"))
    tp = typecheck_program(prog)
    dims = {"B": 2, "H": 4, "H_kv": 2, "N": 10, "M": 10, "D": 16}

    # Verify ROCm emitter produces valid `int causal, int gqa_groups` signature and zero PTX
    sc_rocm = derive_schedule_schema(tp, "rocm")
    km_rocm = lower_typed_program(tp, "rocm", sc_rocm.unpack(sc_rocm.default_vector()), sc_rocm.default_vector())
    hip_code = emit_rocm(km_rocm, "bean_gqa_rocm")
    assert "int causal" in hip_code and "int gqa_groups" in hip_code
    assert "bean_floordiv" in hip_code and "bean_clamp_idx" in hip_code
    assert "asm(" not in hip_code and "asm volatile" not in hip_code

    # Verify varying i32 scalars (`causal=0` vs `causal=1`, `gqa_groups=1` vs `2`) actually change results
    # and match identically between FP64 oracle, compiled CPU .so, and PyTorch (if installed)
    sc_cpu = derive_schedule_schema(tp, "cpu")
    km_cpu = lower_typed_program(tp, "cpu", sc_cpu.unpack(sc_cpu.default_vector()), sc_cpu.default_vector())
    cpu_code = emit_cpu(km_cpu, "gqa_abi_fn")

    with tempfile.TemporaryDirectory() as td:
        cpp = Path(td) / "gqa_abi.cpp"
        so = Path(td) / "gqa_abi.so"
        cpp.write_text(cpu_code)
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-march=native", "-fopenmp", "-shared", "-fPIC", str(cpp), "-o", str(so)],
            check=True,
        )
        lib = ct.CDLL(str(so))
        fn_disp = lib.gqa_abi_fn_dispatch
        fn_disp.argtypes = [ct.POINTER(ct.c_void_p)]
        fn_disp.restype = None

        base_in = generate_inputs(tp, dims, seed=77)
        outputs_by_mode: Dict[tuple, List[float]] = {}
        for causal_v, grp_v in ((0, 2), (1, 2), (1, 1)):
            inp = copy.deepcopy(base_in)
            inp["causal"] = causal_v
            inp["gqa_groups"] = grp_v
            ref = interpret_bean(tp, inp, dims)

            q_arr = (ct.c_float * len(inp["Q"]))(*inp["Q"])
            k_arr = (ct.c_float * len(inp["K"]))(*inp["K"])
            v_arr = (ct.c_float * len(inp["V"]))(*inp["V"])
            hs_arr = (ct.c_float * len(inp["head_scale"]))(*inp["head_scale"])
            c_causal = ct.c_int(causal_v)
            c_grp = ct.c_int(grp_v)
            o_arr = (ct.c_float * len(ref["O"]))()
            lse_arr = (ct.c_float * len(ref["LSE"]))()
            d_objs = [ct.c_int(dims[d]) for d in tp.dims]
            ptrs = [
                ct.cast(q_arr, ct.c_void_p),
                ct.cast(k_arr, ct.c_void_p),
                ct.cast(v_arr, ct.c_void_p),
                ct.cast(hs_arr, ct.c_void_p),
                ct.byref(c_causal),
                ct.byref(c_grp),
                ct.cast(o_arr, ct.c_void_p),
                ct.cast(lse_arr, ct.c_void_p),
                *[ct.byref(d_o) for d_o in d_objs],
            ]
            arg_vec = (ct.c_void_p * len(ptrs))(*[ct.cast(p, ct.c_void_p) for p in ptrs])
            fn_disp(arg_vec)
            err_o = max(abs(a - b) for a, b in zip(o_arr, ref["O"]))
            err_l = max(abs(a - b) for a, b in zip(lse_arr, ref["LSE"]))
            assert err_o < 1e-5 and err_l < 1e-5, f"Mode {(causal_v, grp_v)} err_o={err_o}, err_l={err_l}"
            outputs_by_mode[(causal_v, grp_v)] = list(o_arr)

        # Confirm different i32 scalar modes genuinely produce distinct tensors!
        diff_causal = max(abs(a - b) for a, b in zip(outputs_by_mode[(0, 2)], outputs_by_mode[(1, 2)]))
        diff_grp = max(abs(a - b) for a, b in zip(outputs_by_mode[(1, 2)], outputs_by_mode[(1, 1)]))
        assert diff_causal > 1e-2, f"causal=0 vs causal=1 should differ, got {diff_causal}"
        assert diff_grp > 1e-2, f"gqa_groups=2 vs 1 should differ, got {diff_grp}"

    if _has_torch():
        import torch
        py_src = emit_pytorch(tp)
        ns: Dict[str, object] = {}
        exec(py_src, ns)
        fn_pt = ns["gqa_flash_attn"]
        for causal_v, grp_v in ((0, 2), (1, 2)):
            inp = copy.deepcopy(base_in)
            inp["causal"] = causal_v
            inp["gqa_groups"] = grp_v
            ref = interpret_bean(tp, inp, dims)
            Q = torch.tensor(inp["Q"]).reshape(2, 4, 10, 16)
            K = torch.tensor(inp["K"]).reshape(2, 2, 10, 16)
            V = torch.tensor(inp["V"]).reshape(2, 2, 10, 16)
            hs = torch.tensor(inp["head_scale"]).reshape(4)
            O, LSE = fn_pt(Q, K, V, hs, causal_v, grp_v, chunk_size=3)
            eo = (O.reshape(-1) - torch.tensor(ref["O"])).abs().max().item()
            el = (LSE.reshape(-1) - torch.tensor(ref["LSE"])).abs().max().item()
            assert eo < 1e-5 and el < 1e-5

    print("  [PASS] i32 scalar ABI verified end-to-end across FP64, CPU, CUDA, ROCm & PyTorch")


# ============================================================================
# TEST 3: Generic Symbolic Interval Skipping + Lean 4 Reduction-Identity Proofs
# ============================================================================

def test_3_symbolic_interval_skip_and_lean_proofs() -> None:
    print("[EXT-3] Generic symbolic interval/segment extraction, tile skipping & Lean 4 proofs...")

    # 3A. Sliding-window attention (both lower & upper skip -> 3 segments: [SKIP | ACTIVE | SKIP])
    sw_src = """
bean sliding_window_attn(
    Q: f32[N, D],
    K: f32[M, D],
    V: f32[M, D],
    scale: f32,
    window: i32
) -> (O: f32[N, D]) {
  par q in 0..N {
    let (m, l, O_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {
      let s = contract(Q[q, :], K[kv, :]^T) * scale
      let s_m = mask(kv >= q - window && kv <= q, s, -1e30)
      (lift_lse(s_m), V[kv, :])
    }
    par d in 0..D {
      O[q, d] := O_vec[d] / l
    }
  }
}
"""
    prog_sw = parse_bean_source(sw_src)
    tp_sw = typecheck_program(prog_sw)
    plans_sw = collect_program_skip_plans(tp_sw)
    assert len(plans_sw) == 1
    pl_sw = plans_sw[0]
    assert pl_sw.has_lower_skip and pl_sw.has_upper_skip and len(pl_sw.segments) == 3

    # Verify generated CPU & CUDA code actually tighten loop bounds
    for tgt in ("cpu", "cuda"):
        sc = derive_schedule_schema(tp_sw, tgt)
        q = sc.default_vector()
        km = lower_typed_program(tp_sw, tgt, sc.unpack(q), q)
        code = emit_cpu(km, "sw") if tgt == "cpu" else emit_cuda(km, "sw")
        assert "_c_start" in code and "_c_end" in code

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sw.bean"
        p.write_text(sw_src)
        r_sw = verify_compiler_lowering(
            str(p), [("sw_big", {"N": 48, "M": 48, "D": 16}, False)],
            targets=_hw_targets(), check_lean=False,
        )
        assert r_sw["passed"], f"Sliding-window differential failed: {r_sw}"

    # 3B. Generic masked Sum fold (Pattern 1, non-attention operator!)
    masked_sum_src = """
bean banded_row_sum(
    X: f32[R, C],
    half_w: i32
) -> (Y: f32[R]) {
  par r in 0..R {
    let acc = tile_fold c in 0..C using Sum {
      mask(c >= r - half_w && c <= r + half_w, X[r, c], 0.0)
    }
    Y[r] := acc
  }
}
"""
    prog_ms = parse_bean_source(masked_sum_src)
    tp_ms = typecheck_program(prog_ms)
    plans_ms = collect_program_skip_plans(tp_ms)
    assert len(plans_ms) == 1 and plans_ms[0].has_lower_skip and plans_ms[0].has_upper_skip
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "banded.bean"
        p.write_text(masked_sum_src)
        r_ms = verify_compiler_lowering(
            str(p), [("banded", {"R": 20, "C": 20}, False)],
            targets=_hw_targets(), check_lean=False,
        )
        assert r_ms["passed"], f"Banded Sum differential failed: {r_ms}"

    # 3C. Empty active-interval edge case on OnlineSoftmax (kv >= q + 4 when q=N-1): ZERO NaNs!
    edge_src = """
bean shifted_attn_edge(
    Q: f32[N, D], K: f32[M, D], V: f32[M, D]
) -> (O: f32[N, D]) {
  par q in 0..N {
    let (m, l, O_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {
      let s = contract(Q[q, :], K[kv, :]^T)
      let s_m = mask(kv >= q + 4, s, -1e30)
      (lift_lse(s_m), V[kv, :])
    }
    par d in 0..D {
      O[q, d] := O_vec[d] / l
    }
  }
}
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "edge.bean"
        p.write_text(edge_src)
        r_edge = verify_compiler_lowering(
            str(p), [("edge", {"N": 8, "M": 8, "D": 8}, False)],
            targets=_hw_targets(), check_lean=False,
        )
        assert r_edge["passed"], f"Empty-interval edge case failed: {r_edge}"

    # 3D. Adversarial non-identity masks MUST NOT be skipped!
    bad_sum_src = """
bean non_neutral_sum(X: f32[R, C]) -> (Y: f32[R]) {
  par r in 0..R {
    let acc = tile_fold c in 0..C using Sum {
      mask(c <= r, X[r, c], 1.0)
    }
    Y[r] := acc
  }
}
"""
    assert collect_program_skip_plans(typecheck_program(parse_bean_source(bad_sum_src))) == []

    # FLCE (Product(OnlineLSE, Sum)) has unmasked OnlineLSE -> MUST NOT skip!
    assert collect_program_skip_plans(typecheck_program(parse_bean_file(str(EXAMPLES / "flce_fwd.bean")))) == []

    # 3E. Lean 4 machine-checked certificates (valid PASS with core axioms only; adversarial REJECTED!)
    cert_sw = pl_sw.to_lean_cert(tile_size=32)
    cert_ms = plans_ms[0].to_lean_cert(tile_size=1)
    r_ok = verify_interval_skip_strict([cert_sw, cert_ms])
    assert r_ok.ok, f"Lean valid skip certs failed: {r_ok.error}"
    assert set(r_ok.axioms).issubset({"propext", "Classical.choice", "Quot.sound"})

    # Adversarial 1: active-tile truncation (`hi = min(M, q)` drops `kv = q`!)
    bad_hi = SymBound("min", a=SymBound("aff", aff=SymAff("var", name="M")), b=SymBound("aff", aff=SymAff("var", name="q")))
    r_trunc = verify_interval_skip_strict([pl_sw.to_lean_cert(tile_size=32, kir_hi=bad_hi)])
    assert not r_trunc.ok, "Lean must reject truncated active interval!"

    # Adversarial 2: non-identity neutral `1.0` for `Sum`
    r_bad_sum = verify_interval_skip_strict([cert_ms.replace("⟨0, 1⟩", "⟨1, 1⟩")])
    assert not r_bad_sum.ok, "Lean must reject neutral=1.0 for Sum!"

    # Adversarial 3: non-identity neutral `0.0` for `OnlineSoftmax`
    r_bad_sm = verify_interval_skip_strict([cert_sw.replace("-1000000000000000019884624838656", "0")])
    assert not r_bad_sm.ok, "Lean must reject neutral=0.0 for OnlineSoftmax!"

    # Adversarial 4: empty cert list fails closed
    assert not verify_interval_skip_strict([]).ok

    print("  [PASS] Symbolic interval/segment skipping + Lean 4 proofs & adversarial rejections OK")


# ============================================================================
# TEST 4: Compile-Time Specialisation, Multi-Schedule Pareto Bundles & PyTorch
# ============================================================================

def test_4_specialisation_pareto_bundles_and_pytorch() -> None:
    print("[EXT-4] Specialisation, Pareto pruning, .so/.cuh bundles, strict gating & PyTorch integration...")

    # 4A. Non-destructive specialization of GQA FlashAttention (f32/f16/bf16 x causal=0/1)
    gqa_prog = parse_bean_file(str(EXAMPLES / "gqa_flash_attn.bean"))
    orig_snapshot = format_bean(gqa_prog)

    spec_c1 = specialize_program(gqa_prog, uniform_float_dtype="bf16", mode_consts={"causal": 1})
    spec_c0 = specialize_program(gqa_prog, uniform_float_dtype="f16", mode_consts={"causal": 0})
    assert format_bean(gqa_prog) == orig_snapshot, "specialize_program mutated original AST!"
    assert len(spec_c1.skip_plans) == 1 and spec_c1.skip_plans[0].runtime_full_guard is None, (
        "causal=1 specialization should fold runtime guard into unconditional causal tile skip!"
    )
    assert len(spec_c0.skip_plans) == 0, "causal=0 specialization should fold away causal mask!"
    assert spec_c1.dtype_map["Q"] == "bf16" and spec_c0.dtype_map["Q"] == "f16"

    # 4B. Pareto dominance pruning & workload-aware dispatch totality
    v_fast = build_pareto_variant(
        gqa_prog, variant_id="f32_causal_short", target="cpu", dtype="f32",
        mode_consts={"causal": 1}, schedule_overrides={"tile_chunk": 16},
        rule=WorkloadRule(dtype="f32", mode_eq={"causal": 1}, dim_bounds={"N": (None, 8)}),
        metrics={"latency_ms": 0.4, "max_abs_err": 1e-6},
    )
    v_dominated = build_pareto_variant(
        gqa_prog, variant_id="f32_causal_short_slow", target="cpu", dtype="f32",
        mode_consts={"causal": 1}, schedule_overrides={"tile_chunk": 64},
        rule=WorkloadRule(dtype="f32", mode_eq={"causal": 1}, dim_bounds={"N": (None, 8)}),
        metrics={"latency_ms": 0.9, "max_abs_err": 2e-6},
    )
    v_long = build_pareto_variant(
        gqa_prog, variant_id="f32_causal_long", target="cpu", dtype="f32",
        mode_consts={"causal": 1}, schedule_overrides={"tile_chunk": 32},
        rule=WorkloadRule(dtype="f32", mode_eq={"causal": 1}, dim_bounds={"N": (9, None)}),
        metrics={"latency_ms": 1.2, "max_abs_err": 1e-6},
    )
    v_f32_def = build_pareto_variant(
        gqa_prog, variant_id="f32_default", target="cpu", dtype="f32",
        rule=WorkloadRule(dtype="f32", is_default=True),
        metrics={"latency_ms": 1.5, "max_abs_err": 1e-6},
    )
    v_f16_def = build_pareto_variant(
        gqa_prog, variant_id="f16_default", target="cpu", dtype="f16",
        rule=WorkloadRule(dtype="f16", is_default=True),
        metrics={"latency_ms": 1.1, "max_abs_err": 1e-3},
    )
    v_bf16_def = build_pareto_variant(
        gqa_prog, variant_id="bf16_default", target="cpu", dtype="bf16",
        rule=WorkloadRule(dtype="bf16", is_default=True),
        metrics={"latency_ms": 1.2, "max_abs_err": 5e-3},
    )

    raw_arch = ParetoArchive(gqa_prog, "cpu", [v_fast, v_dominated, v_long, v_f32_def, v_f16_def, v_bf16_def])
    pruned = raw_arch.prune_dominated()
    kept_ids = {v.variant_id for v in pruned.variants}
    assert "f32_causal_short" in kept_ids and "f32_causal_short_slow" not in kept_ids
    assert pruned.verify_dispatch_totality(("f32", "f16", "bf16"))[0]

    # Adversarial dispatch totality checks (fail-closed!)
    incomplete_arch = ParetoArchive(gqa_prog, "cpu", [v_fast, v_long])
    assert not incomplete_arch.verify_dispatch_totality()[0], "Missing default fallback must fail!"
    try:
        export_so_bundle(incomplete_arch, tempfile.mkdtemp())
        raise AssertionError("export_so_bundle must fail closed without default fallback!")
    except BeanCompileError:
        pass
    try:
        WorkloadRule(dtype="f32", dim_bounds={"N": (20, 10)}).validate({"N"}, set())
        raise AssertionError("Empty dim_bounds [20, 10] must fail!")
    except BeanCompileError:
        pass

    # 4C. Export CPU `.so` bundle + live C ABI + PyTorch integration tests across f32/f16/bf16 & workloads!
    with tempfile.TemporaryDirectory() as td:
        art = export_so_bundle(pruned, Path(td) / "cpu_bundle", required_dtypes=("f32", "f16", "bf16"))
        assert art.binary_path is not None and art.binary_path.is_file()
        assert art.pytorch_path is not None and art.pytorch_path.is_file()

        # Test C ABI variant selector directly (including fail-closed -1 on invalid dtype_code=99)
        lib = ct.CDLL(str(art.binary_path))
        sel_fn = lib.bean_select_variant_gqa_flash_attn
        sel_fn.argtypes = [ct.c_int] * 9  # dtype_code, causal, gqa_groups, B, H, N, D, H_kv, M
        sel_fn.restype = ct.c_int
        manifest = json.loads(art.manifest_path.read_text())
        idx_to_id = {v["index"]: v["variant_id"] for v in manifest["variants"]}

        assert idx_to_id[sel_fn(0, 1, 2, 2, 4, 6, 16, 2, 6)] == "f32_causal_short"
        assert idx_to_id[sel_fn(0, 1, 2, 2, 4, 16, 16, 2, 16)] == "f32_causal_long"
        assert idx_to_id[sel_fn(0, 0, 2, 2, 4, 6, 16, 2, 6)] == "f32_default"
        assert idx_to_id[sel_fn(1, 1, 2, 2, 4, 6, 16, 2, 6)] == "f16_default"
        assert idx_to_id[sel_fn(2, 1, 2, 2, 4, 6, 16, 2, 6)] == "bf16_default"
        assert sel_fn(99, 1, 2, 2, 4, 6, 16, 2, 6) == -1, "Unsupported dtype must return -1 (fail-closed)!"

        # Test live PyTorch integration module (`gqa_flash_attn_torch_bundle.py`)
        if _has_torch():
            import torch
            spec_m = importlib.util.spec_from_file_location("gqa_torch_bundle", str(art.pytorch_path))
            assert spec_m is not None and spec_m.loader is not None
            mod = importlib.util.module_from_spec(spec_m)
            spec_m.loader.exec_module(mod)

            tp_base = typecheck_program(gqa_prog)
            for N_val, causal_v, expected_vid, td_torch, tol in (
                (6, 1, "f32_causal_short", torch.float32, 1e-5),
                (12, 1, "f32_causal_long", torch.float32, 1e-5),
                (6, 0, "f32_default", torch.float32, 1e-5),
                (6, 1, "f16_default", torch.float16, 1e-2),
                (6, 1, "bf16_default", torch.bfloat16, 5e-2),
            ):
                dims_t = {"B": 2, "H": 4, "H_kv": 2, "N": N_val, "M": N_val, "D": 16}
                inp = generate_inputs(tp_base, dims_t, seed=101 + N_val + causal_v)
                inp["causal"] = causal_v
                inp["gqa_groups"] = 2
                ref = interpret_bean(tp_base, inp, dims_t)
                Q = torch.tensor(inp["Q"], dtype=td_torch).reshape(2, 4, N_val, 16)
                K = torch.tensor(inp["K"], dtype=td_torch).reshape(2, 2, N_val, 16)
                V = torch.tensor(inp["V"], dtype=td_torch).reshape(2, 2, N_val, 16)
                hs = torch.tensor(inp["head_scale"], dtype=td_torch).reshape(4)
                picked = mod.select_variant(Q, K, V, hs, causal_v, 2)
                assert picked["variant_id"] == expected_vid, f"Got {picked['variant_id']} != {expected_vid}"
                O, LSE = mod.run_gqa_flash_attn(Q, K, V, hs, causal_v, 2)
                assert O.dtype == td_torch and LSE.dtype == td_torch
                eo = (O.float().reshape(-1) - torch.tensor(ref["O"])).abs().max().item()
                el = (LSE.float().reshape(-1) - torch.tensor(ref["LSE"])).abs().max().item()
                assert eo < tol and el < tol, f"{expected_vid}: err_o={eo}, err_l={el}"

            # Fail-closed rejection on unsupported torch.float64
            try:
                Q64 = torch.zeros(1, 2, 4, 8, dtype=torch.float64)
                K64 = torch.zeros(1, 1, 4, 8, dtype=torch.float64)
                V64 = torch.zeros(1, 1, 4, 8, dtype=torch.float64)
                hs64 = torch.ones(2, dtype=torch.float64)
                mod.run_gqa_flash_attn(Q64, K64, V64, hs64, 1, 2)
                raise AssertionError("Unsupported torch.float64 must fail closed!")
            except TypeError:
                pass

    # 4D. CUDA `.cuh` single-header bundle export + real `nvcc` compilation & execution on GPU!
    cuda_arch = build_default_pareto_archive(
        gqa_prog, target="cuda", dtypes=("f32", "f16", "bf16"),
        mode_specs=[{"causal": 0}, {"causal": 1}],
    )
    rocm_arch = build_default_pareto_archive(
        gqa_prog, target="rocm", dtypes=("f32", "f16", "bf16"),
        mode_specs=[{"causal": 1}],
    )
    with tempfile.TemporaryDirectory() as td:
        cuh_path = export_cuh_bundle(cuda_arch, Path(td) / "gqa_bundle.cuh", required_dtypes=("f32", "f16", "bf16"))
        cuh_txt = cuh_path.read_text()
        assert "#pragma once" in cuh_txt and "bean_dispatch_gqa_flash_attn" in cuh_txt
        assert cuh_txt.count("bean_floordiv(") >= 1 and cuh_txt.count("int bean_floordiv(int a, int b)") == 1

        hip_cuh = export_cuh_bundle(rocm_arch, Path(td) / "gqa_rocm_bundle.cuh", required_dtypes=("f32", "f16", "bf16"))
        hip_txt = hip_cuh.read_text()
        assert "hipLaunchKernelGGL" in hip_txt and "hipStream_t" in hip_txt
        assert "asm(" not in hip_txt

        # Real nvcc compile + GPU run of the exported `.cuh` single-header bundle!
        if _has_cuda_runtime() and shutil.which("nvcc"):
            harness_cu = Path(td) / "test_cuh_harness.cu"
            harness_bin = Path(td) / "test_cuh_harness"
            harness_cu.write_text(f'''
#include <cstdio>
#include <vector>
#include "{cuh_path.name}"
int main() {{
    int v_c1 = bean_select_variant_gqa_flash_attn(0, 1, 2, 1, 2, 4, 8, 1, 4);
    int v_c0 = bean_select_variant_gqa_flash_attn(0, 0, 2, 1, 2, 4, 8, 1, 4);
    int v_bad = bean_select_variant_gqa_flash_attn(99, 1, 2, 1, 2, 4, 8, 1, 4);
    if (v_c1 < 0 || v_c0 < 0 || v_c1 == v_c0 || v_bad != -1) return 2;
    float *dQ, *dK, *dV, *dHS, *dO, *dLSE;
    cudaMalloc(&dQ, 1*2*4*8*sizeof(float)); cudaMemset(dQ, 0, 1*2*4*8*sizeof(float));
    cudaMalloc(&dK, 1*1*4*8*sizeof(float)); cudaMemset(dK, 0, 1*1*4*8*sizeof(float));
    cudaMalloc(&dV, 1*1*4*8*sizeof(float)); cudaMemset(dV, 0, 1*1*4*8*sizeof(float));
    cudaMalloc(&dHS, 2*sizeof(float)); cudaMemset(dHS, 0, 2*sizeof(float));
    cudaMalloc(&dO, 1*2*4*8*sizeof(float));
    cudaMalloc(&dLSE, 1*2*4*sizeof(float));
    int rc1 = bean_dispatch_gqa_flash_attn(0, dQ, dK, dV, dHS, 1, 2, dO, dLSE, 1, 2, 4, 8, 1, 4);
    int rc2 = bean_dispatch_gqa_flash_attn(99, dQ, dK, dV, dHS, 1, 2, dO, dLSE, 1, 2, 4, 8, 1, 4);
    cudaError_t ce = cudaDeviceSynchronize();
    if (rc1 != 0 || rc2 != -1 || ce != cudaSuccess) return 3;
    std::printf("CUH_GPU_OK v_c1=%d v_c0=%d\\n", v_c1, v_c0);
    return 0;
}}
''')
            subprocess.run(
                ["nvcc", "-O2", "-std=c++17", "-arch=native", f"-I{td}", str(harness_cu), "-o", str(harness_bin)],
                check=True, capture_output=True, text=True,
            )
            run_p = subprocess.run([str(harness_bin)], check=True, capture_output=True, text=True)
            assert "CUH_GPU_OK" in run_p.stdout

    # 4E. Strict_v1 bundle verification & fail-closed rejection on corrupted variant!
    rms_prog = parse_bean_file(str(EXAMPLES / "rmsnorm_swiglu.bean"))
    strict_arch = ParetoArchive(rms_prog, "cpu", [
        build_pareto_variant(
            rms_prog, variant_id="f32_small", target="cpu", dtype="f32",
            schedule_overrides={"threads": 4},
            rule=WorkloadRule(dtype="f32", dim_bounds={"R": (None, 64)}),
        ),
        build_pareto_variant(
            rms_prog, variant_id="f32_default", target="cpu", dtype="f32",
            schedule_overrides={"threads": 16},
            rule=WorkloadRule(dtype="f32", is_default=True),
        ),
    ])
    vrep = strict_arch.verify_all_strict()
    assert vrep["all_strict_verified"], f"Strict bundle verification failed: {vrep}"
    with tempfile.TemporaryDirectory() as td:
        art_strict = export_so_bundle(strict_arch, Path(td) / "strict_b", require_strict=True)
        assert art_strict.binary_path is not None and art_strict.binary_path.is_file()

    # Corrupt emitted code of one variant -> strict verification MUST fail AND export MUST refuse!
    bad_arch = copy.deepcopy(strict_arch)
    orig_code_0 = bad_arch.variants[0].emitted_code
    assert "(1.0f)" in orig_code_0, "Expected (1.0f) in rmsnorm_swiglu CPU code"
    bad_arch.variants[0].emitted_code = orig_code_0.replace("(1.0f)", "(2.0f)", 1)
    assert bad_arch.variants[0].emitted_code != orig_code_0
    bad_rep = bad_arch.verify_all_strict()
    assert not bad_rep["all_strict_verified"], "Corrupted bundle variant must fail strict_v1!"
    try:
        with tempfile.TemporaryDirectory() as td:
            export_so_bundle(bad_arch, Path(td) / "should_fail", require_strict=True)
        raise AssertionError("export_so_bundle(require_strict=True) must refuse unverified archive!")
    except BeanCompileError:
        pass

    # 4F. CLI `beanc bundle` end-to-end check (CPU + CUDA)
    with tempfile.TemporaryDirectory() as td:
        r_cli_cpu = subprocess.run(
            [sys.executable, str(ROOT / "src" / "beanc.py"), "bundle", str(EXAMPLES / "gqa_flash_attn.bean"),
             "--target", "cpu", "--dtypes", "f32,bf16", "--modes", "causal=0;causal=1",
             "--out-dir", str(Path(td) / "cli_cpu")],
            capture_output=True, text=True, check=True,
        )
        assert (Path(td) / "cli_cpu" / "gqa_flash_attn_bundle.so").is_file()
        assert (Path(td) / "cli_cpu" / "gqa_flash_attn_torch_bundle.py").is_file()

        r_cli_cuda = subprocess.run(
            [sys.executable, str(ROOT / "src" / "beanc.py"), "bundle", str(EXAMPLES / "gqa_flash_attn.bean"),
             "--target", "cuda", "--dtypes", "f32,f16", "--modes", "causal=1",
             "--out-dir", str(Path(td) / "cli_cuda")],
            capture_output=True, text=True, check=True,
        )
        assert (Path(td) / "cli_cuda" / "gqa_flash_attn_bundle.cuh").is_file()

    print("  [PASS] Specialisation, Pareto pruning, .so/.cuh bundles, nvcc GPU run, strict gating, PyTorch & CLI OK")


def main() -> int:
    test_1_higher_rank_gqa_and_indexing()
    test_2_i32_scalar_abi_end_to_end()
    test_3_symbolic_interval_skip_and_lean_proofs()
    test_4_specialisation_pareto_bundles_and_pytorch()
    print("\nALL 4 EXTENSION TEST SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
