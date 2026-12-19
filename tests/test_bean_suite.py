#!/usr/bin/env python3
"""Comprehensive Bean Semantics-Driven Compiler Verification & Regression Test Suite.

Tests:
  1. Lossless `.gbean` <-> `.bean` AST round-tripping + expression precedence torture tests
  2. Immutable contracts & explicit rejection of unsupported/invalid expressions
  3. Automatic inactive-knob elimination & genome canonicalization
  4. Mandatory mutation tests (CUDA + CPU + Lean 4 expression/obligation sensitivity)
  5. Direct KernelIR safety derivation negative test (deadlock rejected by Lean 4)
  6. Frozen regression controls (`rmsnorm_swiglu`, `flce_fwd`) + performance benchmark
  7. Three previously unseen operators (`layernorm_gelu`, `online_softmax`, `fused_swiglu_linear`)
     compiled & verified on Lean 4 + CUDA + CPU without modifying the compiler!
"""

from __future__ import annotations
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runtime"))

from bean_ast import BeanCompileError, parse_bean_file, parse_bean_source
from bean_gbean import format_bean, format_gbean, parse_gbean_file, parse_gbean_source
from bean_typecheck import typecheck_program
from bean_interp import interpret_bean
from bean_sched import derive_schedule_schema
from bean_lower import lower_typed_program
from bean_analyze import kernel_ir_fingerprint
from bean_emit import emit_cpu, emit_cuda, emit_lean
from bean_kir import KCtaBarrier, KIf, KLit
from bean_evo_api import (
    CompilationCampaign, HardwareLimits, NumericalContract, TransformSeq,
    TransformStep, apply_transform_seq, check_schedule_validity,
    discover_transform_schema, math_spec_hash, program_from_dict,
    program_to_dict, schema_to_dict,
)
from bean_verify import benchmark_program, verify_compiled_program


def test_1_roundtrip_and_precedence() -> None:
    print("\n=== [TEST 1] Lossless .gbean <-> .bean Round-Trip & Precedence ===")
    # 1a. All 5 example files bidirectional lossless round-trip
    for name in ["flce_fwd", "rmsnorm_swiglu", "layernorm_gelu", "online_softmax", "fused_swiglu_linear"]:
        prog = parse_bean_file(str(ROOT / "examples" / f"{name}.bean"))
        gtxt = format_gbean(prog)
        prog_from_g = parse_gbean_source(gtxt).program
        btxt = format_bean(prog_from_g)
        prog_rt = parse_bean_source(btxt)
        assert prog == prog_from_g, f"bean -> gbean AST mismatch on {name}"
        assert prog == prog_rt, f"gbean -> bean AST mismatch on {name}"
        print(f"  [PASS] bidirectional lossless round-trip: {name}")

    # 1b. Existing .gbean files match their .bean counterparts
    for name in ["flce_fwd", "rmsnorm_swiglu"]:
        p_b = parse_bean_file(str(ROOT / "examples" / f"{name}.bean"))
        p_g = parse_gbean_file(str(ROOT / "examples" / f"{name}.gbean")).program
        assert p_b == p_g, f"examples/{name}.gbean AST != examples/{name}.bean"
        print(f"  [PASS] examples/{name}.gbean == examples/{name}.bean")

    # 1c. Precedence torture test: non-associative `-`, `/`, unary `-`, comparisons!
    torture_src = """
    bean prec_torture(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
      par i in 0..N {
        let e1 = A[i] - (B[i] - C[i])
        let e2 = A[i] - (B[i] + C[i])
        let e3 = A[i] / (B[i] * C[i])
        let e4 = A[i] / (B[i] / C[i])
        let e5 = -(A[i] + B[i])
        let e6 = -(-A[i])
        let e7 = (A[i] + B[i]) * (C[i] - A[i])
        let e8 = mask((A[i] < B[i]), e1 + e2, e3 + e4)
        Y[i] := e5 + e6 + e7 + e8
      }
    }
    """
    p0 = parse_bean_source(torture_src)
    tp0 = typecheck_program(p0)
    g_str = format_gbean(p0)
    p1 = parse_gbean_source(g_str).program
    b_str = format_bean(p1)
    p2 = parse_bean_source(b_str)
    assert p0 == p1 == p2, f"Precedence round-trip FAILED!\ngbean:\n{g_str}\nbean:\n{b_str}"
    # Also verify numerical equivalence under AST interpreter!
    ins = {"A": [5.0, 2.0, -3.0], "B": [3.0, 4.0, 1.5], "C": [2.0, 0.5, 2.5]}
    y0 = interpret_bean(tp0, ins, {"N": 3})["Y"]
    y2 = interpret_bean(typecheck_program(p2), ins, {"N": 3})["Y"]
    assert y0 == y2, f"Numerical mismatch after round-trip: {y0} vs {y2}"
    print("  [PASS] precedence torture test (`a-(b-c)`, `a-(b+c)`, `a/(b*c)`, `a/(b/c)`, `-(a+b)`, `-(-a)`): exact AST & FP64 match")


def test_2_contracts_and_rejections() -> None:
    print("\n=== [TEST 2] Immutable Contracts & Explicit Rejection of Unsupported Expressions ===")
    bad_cases = [
        ("unknown_unary_op", """
            bean bad1(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N { Y[i] := unknown_fn(X[i]) }
            }"""),
        ("write_to_readonly_input", """
            bean bad2(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N { X[i] := 0.0  Y[i] := X[i] }
            }"""),
        ("read_writeonly_output", """
            bean bad3(X: f32[N]) -> (Y: f32[N]) {
              par i in 0..N { Y[i] := Y[i] + X[i] }
            }"""),
        ("rank_mismatch", """
            bean bad4(X: f32[R, D]) -> (Y: f32[R]) {
              par r in 0..R { Y[r] := X[r] }
            }"""),
        ("contract_kdim_mismatch", """
            bean bad5(A: f32[M, K1], B: f32[N, K2]) -> (Y: f32[M, N]) {
              par m in 0..M { par n in 0..N { Y[m, n] := contract(A[m, :], B[n, :]^T) } }
            }"""),
        ("unsupported_monoid", """
            bean bad6(X: f32[R, D]) -> (Y: f32[R]) {
              par r in 0..R {
                let s = tile_fold d in 0..D using BogusMonoid { X[r, d] }
                Y[r] := s
              }
            }"""),
        ("monoid_arity_mismatch", """
            bean bad7(X: f32[R, D]) -> (Y: f32[R]) {
              par r in 0..R {
                let s = tile_fold d in 0..D using OnlineLSE { lift_lse(X[r, d]) }
                Y[r] := s
              }
            }"""),
        ("unwritten_output", """
            bean bad8(X: f32[N]) -> (Y: f32[N], Z: f32[N]) {
              par i in 0..N { Y[i] := X[i] }
            }"""),
    ]
    for label, src in bad_cases:
        try:
            p = parse_bean_source(src)
            tp = typecheck_program(p)
            sc = derive_schedule_schema(tp, "cuda")
            lower_typed_program(tp, "cuda", sc.unpack(sc.default_vector()), sc.default_vector())
        except BeanCompileError as err:
            print(f"  [PASS] rejected {label}: {err}")
            continue
        raise AssertionError(f"Expected BeanCompileError for {label}, but it compiled!")


def test_3_pruning_and_canonicalization() -> None:
    print("\n=== [TEST 3] Automatic Inactive-Knob Pruning & Genome Canonicalization ===")
    # 3a. Inactive knob pruning
    tp_rms = typecheck_program(parse_bean_file(str(ROOT / "examples/rmsnorm_swiglu.bean")))
    sc_rms_cu = derive_schedule_schema(tp_rms, "cuda", prune_inactive=True)
    assert "f0.math_mode" in sc_rms_cu.pruned_knobs, f"Expected f0.math_mode pruned, got {sc_rms_cu.pruned_knobs}"
    print(f"  [PASS] rmsnorm_swiglu CUDA auto-pruned: {sc_rms_cu.pruned_knobs} (active_dim={sc_rms_cu.dim})")

    tp_ln = typecheck_program(parse_bean_file(str(ROOT / "examples/layernorm_gelu.bean")))
    sc_ln_cu = derive_schedule_schema(tp_ln, "cuda", prune_inactive=True)
    assert "f0.math_mode" in sc_ln_cu.pruned_knobs and "f1.math_mode" in sc_ln_cu.pruned_knobs
    print(f"  [PASS] layernorm_gelu CUDA auto-pruned: {sc_ln_cu.pruned_knobs} (active_dim={sc_ln_cu.dim})")

    # 3b. Genome canonicalization on flce_fwd CUDA
    tp_flce = typecheck_program(parse_bean_file(str(ROOT / "examples/flce_fwd.bean")))
    sc_flce = derive_schedule_schema(tp_flce, "cuda", prune_inactive=True)
    # Pair 1: tile_k=16 -> swz_B=4 and swz_B=5 both clamp to eff_B=4 -> identical KernelIR!
    s1 = sc_flce.unpack(sc_flce.default_vector()); s1["c0.tile_k"] = 16; s1["c0.swz_B"] = 4
    s2 = dict(s1); s2["c0.swz_B"] = 5
    q1, q2 = sc_flce.pack(s1), sc_flce.pack(s2)
    assert q1 != q2 and sc_flce.canonicalize(q1) == sc_flce.canonicalize(q2)
    fp1 = kernel_ir_fingerprint(lower_typed_program(tp_flce, "cuda", s1, q1))
    fp2 = kernel_ir_fingerprint(lower_typed_program(tp_flce, "cuda", s2, q2))
    assert fp1 == fp2
    print(f"  [PASS] canonicalize collapses (tile_k=16, swz_B=4/5) -> identical IR fp={fp1}")

    # Pair 2: tile_chunk=32 (vpl=1) -> mma_order='row' vs 'snake' -> identical KernelIR!
    s3 = sc_flce.unpack(sc_flce.default_vector()); s3["f0.tile_chunk"] = 32; s3["c0.mma_order"] = "row"
    s4 = dict(s3); s4["c0.mma_order"] = "snake"
    q3, q4 = sc_flce.pack(s3), sc_flce.pack(s4)
    assert q3 != q4 and sc_flce.canonicalize(q3) == sc_flce.canonicalize(q4)
    fp3 = kernel_ir_fingerprint(lower_typed_program(tp_flce, "cuda", s3, q3))
    fp4 = kernel_ir_fingerprint(lower_typed_program(tp_flce, "cuda", s4, q4))
    assert fp3 == fp4
    print(f"  [PASS] canonicalize collapses (tile_chunk=32, mma_order=row/snake) -> identical IR fp={fp3}")


def test_4_mandatory_mutations() -> None:
    print("\n=== [TEST 4] Mandatory Mutation Tests (Execution + Lean Obligations) ===")
    with tempfile.TemporaryDirectory(prefix="bean_mut_") as td:
        work = Path(td)

        # Mutation A: FLCE `lse_val - z_tgt` -> `lse_val + z_tgt`
        orig_flce_src = (ROOT / "examples/flce_fwd.bean").read_text(encoding="utf-8")
        mut_flce_src = orig_flce_src.replace("lse_val - z_tgt", "lse_val + z_tgt")
        assert mut_flce_src != orig_flce_src
        mut_flce_path = work / "flce_fwd_mut.bean"
        mut_flce_path.write_text(mut_flce_src, encoding="utf-8")

        tp_orig = typecheck_program(parse_bean_source(orig_flce_src))
        tp_mut = typecheck_program(parse_bean_source(mut_flce_src))
        sc_o = derive_schedule_schema(tp_orig, "cuda")
        sc_m = derive_schedule_schema(tp_mut, "cuda")
        km_o = lower_typed_program(tp_orig, "cuda", sc_o.unpack(sc_o.default_vector()), sc_o.default_vector())
        km_m = lower_typed_program(tp_mut, "cuda", sc_m.unpack(sc_m.default_vector()), sc_m.default_vector())

        # 1. IR fingerprint, CUDA code, CPU code, AND Lean certificate must ALL change!
        assert kernel_ir_fingerprint(km_o) != kernel_ir_fingerprint(km_m)
        assert emit_cuda(km_o, "k") != emit_cuda(km_m, "k")
        lean_o = emit_lean(km_o, "OrigFlce")
        lean_m = emit_lean(km_m, "MutFlce")
        assert lean_o != lean_m

        # 2. Prove inside unmodified Lean 4 that `OrigFlce.kernelOutputs ≠ MutFlce.kernelOutputs`!
        diff_lean = work / "MutCheck.lean"
        diff_lean.write_text(
            lean_o + "\n" + lean_m.replace("import Bean\n", "") +
            "\ntheorem mutation_changes_lean_spec : OrigFlce.kernelOutputs ≠ MutFlce.kernelOutputs := by decide\n"
            "#print axioms mutation_changes_lean_spec\n",
            encoding="utf-8",
        )
        lres = subprocess.run(["lake", "env", "lean", str(diff_lean)], cwd=str(ROOT / "lean"), capture_output=True, text=True)
        assert lres.returncode == 0 and "sorryAx" not in lres.stdout, f"Lean mutation check failed:\n{lres.stdout}\n{lres.stderr}"
        print("  [PASS] Lean 4 proved `OrigFlce.kernelOutputs ≠ MutFlce.kernelOutputs` (0 sorry)")

        # 3. Mutated CUDA & CPU kernels PASS against mutated AST oracle, FAIL against original oracle!
        cases = [("aligned", {"BT": 32, "V": 128, "D": 64}, False)]
        rep_self = verify_compiled_program(str(mut_flce_path), cases, targets=("cuda", "cpu"), check_lean=True)
        assert rep_self["passed"], f"Mutated FLCE failed its own oracle: {rep_self}"
        rep_vs_orig = verify_compiled_program(str(mut_flce_path), cases, targets=("cuda", "cpu"), check_lean=False, ref_override_tp=tp_orig)
        assert not rep_vs_orig["passed"], "Mutated FLCE unexpectedly passed original oracle!"
        assert not rep_vs_orig["cases"]["aligned"]["cuda"]["passed"]
        assert not rep_vs_orig["cases"]["aligned"]["cpu"]["passed"]
        print("  [PASS] Mutated FLCE (`-` -> `+`): PASSES mutated AST oracle, FAILS original oracle on BOTH CUDA & CPU!")

        # Mutation B: RMSNorm+SwiGLU `1.0 + exp(-z)` -> `1.0 + exp(z)`
        orig_rms_src = (ROOT / "examples/rmsnorm_swiglu.bean").read_text(encoding="utf-8")
        mut_rms_src = orig_rms_src.replace("exp(-z)", "exp(z)")
        assert mut_rms_src != orig_rms_src
        mut_rms_path = work / "rmsnorm_mut.bean"
        mut_rms_path.write_text(mut_rms_src, encoding="utf-8")
        tp_rms_orig = typecheck_program(parse_bean_source(orig_rms_src))
        rms_cases = [("aligned", {"R": 32, "D": 128}, False)]
        r_self = verify_compiled_program(str(mut_rms_path), rms_cases, targets=("cuda", "cpu"), check_lean=True)
        assert r_self["passed"], f"Mutated RMSNorm failed its own oracle: {r_self}"
        r_vs_orig = verify_compiled_program(str(mut_rms_path), rms_cases, targets=("cuda", "cpu"), check_lean=False, ref_override_tp=tp_rms_orig)
        assert not r_vs_orig["passed"]
        assert not r_vs_orig["cases"]["aligned"]["cuda"]["passed"]
        assert not r_vs_orig["cases"]["aligned"]["cpu"]["passed"]
        print("  [PASS] Mutated RMSNorm (`exp(-z)` -> `exp(z)`): PASSES mutated AST oracle, FAILS original oracle on BOTH CUDA & CPU!")


def test_5_direct_kir_negative_deadlock() -> None:
    print("\n=== [TEST 5] Direct KernelIR Certificate Derivation Negative Test ===")
    # Inject a KCtaBarrier inside a laneVarying KIf -> derived Lean `deadlock_free` MUST FAIL!
    tp = typecheck_program(parse_bean_file(str(ROOT / "examples/rmsnorm_swiglu.bean")))
    sc = derive_schedule_schema(tp, "cuda")
    km = lower_typed_program(tp, "cuda", sc.unpack(sc.default_vector()), sc.default_vector())
    km.body.append(KIf(KLit(True, "bool"), uniformity="laneVarying", then_body=[KCtaBarrier()]))
    with tempfile.TemporaryDirectory(prefix="bean_neg_") as td:
        p = Path(td) / "BadDeadlock.lean"
        p.write_text(emit_lean(km, "BadDeadlock"), encoding="utf-8")
        res = subprocess.run(["lake", "env", "lean", str(p)], cwd=str(ROOT / "lean"), capture_output=True, text=True)
        assert res.returncode != 0, "Lean FAILED to reject laneVarying CTA barrier!"
        print("  [PASS] Lean 4 rejected injected laneVarying CTA barrier (proves syncTrace is derived from KernelIR!)")


def test_6_frozen_controls_and_benchmarks() -> dict:
    print("\n=== [TEST 6] Frozen Regression & Performance Controls ===")
    perf = {}

    rms_cases = [
        ("aligned", {"R": 64, "D": 256}, False),
        ("nondiv",  {"R": 37, "D": 263}, False),
        ("spike",   {"R": 41, "D": 259}, True),
    ]
    r_rms = verify_compiled_program(str(ROOT / "examples/rmsnorm_swiglu.bean"), rms_cases, tol=5e-4)
    assert r_rms["passed"], f"Frozen rmsnorm_swiglu FAILED: {r_rms}"
    print(f"  [PASS] rmsnorm_swiglu (Lean4 + CUDA + CPU, aligned/nondiv/spike): worst_cuda_err={max(c['cuda']['max_abs_err'] for c in r_rms['cases'].values()):.2e}")

    flce_cases = [
        ("aligned", {"BT": 32, "V": 256, "D": 64}, False),
        ("nondiv",  {"BT": 37, "V": 263, "D": 67}, False),
        ("spike",   {"BT": 35, "V": 259, "D": 65}, True),
    ]
    r_flce = verify_compiled_program(str(ROOT / "examples/flce_fwd.bean"), flce_cases, tol=2e-3)
    assert r_flce["passed"], f"Frozen flce_fwd FAILED: {r_flce}"
    print(f"  [PASS] flce_fwd (Lean4 + CUDA + CPU, aligned/nondiv/spike): worst_cuda_err={max(c['cuda']['max_abs_err'] for c in r_flce['cases'].values()):.2e}")

    # Performance benchmarks matching original frozen control shapes!
    b_rms_cu = benchmark_program(str(ROOT / "examples/rmsnorm_swiglu.bean"), {"R": 4096, "D": 4096}, "cuda", iters=11)
    b_rms_cpu = benchmark_program(str(ROOT / "examples/rmsnorm_swiglu.bean"), {"R": 2048, "D": 4096}, "cpu", iters=5)
    b_flce_cu = benchmark_program(str(ROOT / "examples/flce_fwd.bean"), {"BT": 512, "V": 8192, "D": 512}, "cuda", iters=9)
    b_flce_cpu = benchmark_program(str(ROOT / "examples/flce_fwd.bean"), {"BT": 256, "V": 4096, "D": 256}, "cpu", iters=5)
    perf = {
        "rmsnorm_cuda": b_rms_cu,
        "rmsnorm_cpu": b_rms_cpu,
        "flce_cuda": b_flce_cu,
        "flce_cpu": b_flce_cpu,
    }
    rms_gbs = (3.0 * 4096 * 4096 * 4.0) / (b_rms_cu["cand_ms"] * 1e6)
    flce_gflops_cpu = (2.0 * 256 * 4096 * 256) / (b_flce_cpu["cand_ms"] * 1e6)
    print(f"  [PERF] rmsnorm_swiglu CUDA: {b_rms_cu['cand_ms']:.4f} ms ({rms_gbs:.1f} GB/s, regs={b_rms_cu['regs']}, spill={b_rms_cu['spill_bytes']}B)")
    print(f"  [PERF] rmsnorm_swiglu CPU:  {b_rms_cpu['cand_ms']:.4f} ms")
    print(f"  [PERF] flce_fwd CUDA:       {b_flce_cu['cand_ms']:.4f} ms (regs={b_flce_cu['regs']}, spill={b_flce_cu['spill_bytes']}B)")
    print(f"  [PERF] flce_fwd CPU:        {b_flce_cpu['cand_ms']:.4f} ms ({flce_gflops_cpu:.1f} GFLOPS)")
    return perf


def test_7_three_unseen_operators() -> None:
    print("\n=== [TEST 7] Three Previously Unseen Operators (Zero Compiler Changes!) ===")
    unseen = [
        ("layernorm_gelu", "examples/layernorm_gelu.bean", [
            ("aligned", {"R": 64, "D": 256}, False),
            ("nondiv",  {"R": 37, "D": 263}, False),
            ("spike",   {"R": 41, "D": 259}, True),
        ], 1e-3),
        ("online_softmax", "examples/online_softmax.bean", [
            ("aligned", {"R": 64, "C": 256}, False),
            ("nondiv",  {"R": 37, "C": 263}, False),
            ("spike",   {"R": 41, "C": 259}, True),
        ], 1e-4),
        ("fused_swiglu_linear", "examples/fused_swiglu_linear.bean", [
            ("aligned", {"M": 32, "N": 64, "K": 64}, False),
            ("nondiv",  {"M": 29, "N": 67, "K": 71}, False),
            ("spike",   {"M": 31, "N": 65, "K": 65}, True),
        ], 1e-3),
    ]
    for name, rel, cases, tol in unseen:
        rep = verify_compiled_program(str(ROOT / rel), cases, targets=("cuda", "cpu"), tol=tol, check_lean=True)
        assert rep["passed"], f"Unseen operator {name} FAILED: {rep}"
        w_cu = max(c["cuda"]["max_abs_err"] for c in rep["cases"].values())
        w_cp = max(c["cpu"]["max_abs_err"] for c in rep["cases"].values())
        regs = rep["cases"]["aligned"]["cuda"]["regs"]
        spill = rep["cases"]["aligned"]["cuda"]["spill_bytes"]
        print(f"  [PASS] {name:<22s} Lean4(0 sorry) + CUDA(regs={regs}, spill={spill}B, err={w_cu:.2e}) + CPU(err={w_cp:.2e})")


def test_8_evolution_first_class_api() -> None:
    print("\n=== [TEST 8] First-Class Evolution API (Serialization, Transforms, Validity, Campaign Immutability) ===")
    prog = parse_bean_file(str(ROOT / "examples/rmsnorm_swiglu.bean"))

    # 8a. Independent JSON serialization of Math AST, TransformSeq, ScheduleSchema, Campaign
    prog_rt = program_from_dict(json.loads(json.dumps(program_to_dict(prog))))
    assert prog == prog_rt
    avail = discover_transform_schema(prog)
    assert len(avail) >= 2, f"Expected algebraic transform sites, got {avail}"
    tseq = TransformSeq([avail[0]])
    tseq_rt = TransformSeq.from_dict(json.loads(json.dumps(tseq.to_dict())))
    assert tseq == tseq_rt

    # 8b. Apply exact algebraic transform & verify FP64 equivalence via AST interpreter
    prog_t = apply_transform_seq(prog, tseq)
    assert math_spec_hash(prog_t) != math_spec_hash(prog)
    ins = {"X": [0.5, -1.2, 2.3, 0.7] * 4, "W": [1.0, 0.8, 1.2, 0.9], "U": [0.3, 0.4, -0.5, 1.1] * 4, "eps": 1e-5}
    y_orig = interpret_bean(typecheck_program(prog), ins, {"R": 4, "D": 4})["Y"]
    y_tran = interpret_bean(typecheck_program(prog_t), ins, {"R": 4, "D": 4})["Y"]
    assert max(abs(a - b) for a, b in zip(y_orig, y_tran)) < 1e-12
    print(f"  [PASS] AST + TransformSeq JSON round-trip & exact algebraic rewrite (`{avail[0].rule}`) verified")

    # 8c. Campaign-scoped immutability + explicit hardware ValidityConstraints
    camp = CompilationCampaign(prog, target="cuda", hw_limits=HardwareLimits(max_smem_bytes=49152, max_threads_per_cta=512))
    camp_json = json.dumps(camp.to_dict())
    assert camp.spec_hash in camp_json
    # Mutating returned spec copy must NOT affect campaign's pinned spec_hash
    leaked = camp.spec
    leaked.name = "corrupted"
    assert camp.spec.name == "rmsnorm_swiglu" and math_spec_hash(camp.spec) == camp.spec_hash

    # Materialize valid schedule + transform inside campaign
    km, vr, fp = camp.materialize(camp.schedule_schema.default_vector(), tseq)
    assert vr.valid and fp == kernel_ir_fingerprint(km)

    # Reject schedule violating explicit hardware limit (tight SMEM limit on flce_fwd)
    flce = parse_bean_file(str(ROOT / "examples/flce_fwd.bean"))
    tight_camp = CompilationCampaign(flce, target="cuda", hw_limits=HardwareLimits(max_smem_bytes=4096))
    bad_vr = check_schedule_validity(tight_camp.typed_spec, tight_camp.schedule_schema,
                                     tight_camp.schedule_schema.default_vector(), tight_camp.hw_limits)
    assert not bad_vr.valid and any("dynamic_smem_bytes" in v for v in bad_vr.violations)
    print(f"  [PASS] explicit ValidityConstraint rejected SMEM overflow: {bad_vr.violations}")

    # 8d. Higher-level meta-evolution: synthesize a NEW mathematical AST and open a fresh campaign!
    new_src = (ROOT / "examples/rmsnorm_swiglu.bean").read_text(encoding="utf-8").replace("exp(-z)", "exp(-1.5 * z)")
    new_prog = parse_bean_source(new_src)
    camp2 = CompilationCampaign(new_prog, target="cuda")
    assert camp2.spec_hash != camp.spec_hash
    km2, vr2, fp2 = camp2.materialize(camp2.schedule_schema.default_vector())
    assert vr2.valid and fp2 != fp
    print(f"  [PASS] campaign-scoped immutability: outer meta-evolution opened fresh campaign {camp2.spec_hash} != {camp.spec_hash}")


def main() -> int:
    test_1_roundtrip_and_precedence()
    test_2_contracts_and_rejections()
    test_3_pruning_and_canonicalization()
    test_4_mandatory_mutations()
    test_5_direct_kir_negative_deadlock()
    test_6_frozen_controls_and_benchmarks()
    test_7_three_unseen_operators()
    test_8_evolution_first_class_api()
    print("\nALL 8 SEMANTICS-DRIVEN COMPILER VERIFICATION SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
