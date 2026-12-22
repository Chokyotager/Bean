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
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runtime"))

from bean_ast import BeanCompileError, parse_bean_file, parse_bean_source
from bean_gbean import GBeanFile, decode_total_genome, format_bean, format_gbean_file, parse_gbean_file, parse_gbean_source
from bean_typecheck import typecheck_program
from bean_interp import (
    BeanNumericalDomainError, IntDomain, ResourceBudget, generate_inputs,
    interpret_bean, interpret_bean_safe,
)
from bean_meta import (
    CompiledBeanAlgorithm, FrozenObjective, MetaFitnessSpec,
    MetaOptimizationCampaign, TaskDistribution, TaskInstance,
)
from bean_alg_isa import (
    BOUND_D, BOUND_P, BOUND_STEPS, CompiledBytecode, MAX_VM_JUMP_PC,
    OP_BINOP_F, OP_CAST_CONST, OP_CMP_B, OP_ELSE, OP_END_BLOCK, OP_ENTER_FOR,
    OP_ENTER_IF, OP_GATHER, OP_ORACLE_EVAL, OP_POP_OP, OP_RAND_F, OP_SAFE_IDX,
    OP_SCATTER, OP_STORE_OUT, OP_UNOP_F, T_BEST_F, T_BEST_X, T_FIT,
    T_INIT_POP, T_OUT_F, T_OUT_X, T_POP, T_TRIAL, VMInstr,
    audit_genome_neutrality, decode_algorithmic_bytecode, encode_alg_instr,
    pack_vm_instrs_u32,
)
from bean_cuda_vm import CudaAlgVM, GpuAlgVM, RocmAlgVM
from bean_hw import (
    detect_cuda_hardware, detect_gpu_hardware, detect_rocm_hardware,
    rocm_arch_wave_sizes, validate_wave_size_compat,
)
from bean_sched import derive_schedule_schema
from bean_lower import lower_typed_program
from bean_analyze import kernel_ir_fingerprint
from bean_emit import emit_cpu, emit_cuda, emit_lean, emit_rocm
from bean_emit_pytorch import emit_pytorch
from bean_kir import KCtaBarrier, KIf, KLit
from bean_evo_api import (
    CompilationCampaign, HardwareLimits, NumericalContract, TransformSeq,
    TransformStep, apply_transform_seq, check_schedule_validity,
    discover_transform_schema, math_spec_hash, program_from_dict,
    program_to_dict, schema_to_dict,
)
from bean_verify import (
    benchmark_program, verify_against_spec, verify_compiled_program,
    verify_compiler_lowering,
)


def _has_cuda_runtime() -> bool:
    hw = detect_gpu_hardware("cuda", ROOT)
    return hw.available and (ROOT / "build" / "bean_run_cuda").is_file()


def _has_cuda_vm() -> bool:
    hw = detect_gpu_hardware("cuda", ROOT)
    return hw.available and (ROOT / "build" / "libbean_alg_vm.so").is_file()


def _hw_targets() -> tuple[str, ...]:
    return ("cuda", "cpu") if _has_cuda_runtime() else ("cpu",)


def _find_nvcc() -> str | None:
    p = shutil.which("nvcc")
    if p:
        return p
    default_nvcc = Path("/usr/local/cuda/bin/nvcc")
    return str(default_nvcc) if default_nvcc.is_file() else None


def test_1_roundtrip_and_precedence() -> None:
    print("\n=== [TEST 1] Lossless .bean Round-Trip, Precedence & Total .gbean Equivalence ===")
    # 1a. All 5 `.bean` files lossless format_bean -> parse_bean round-trip
    for name in ["flce_fwd", "rmsnorm_swiglu", "layernorm_gelu", "online_softmax", "fused_swiglu_linear"]:
        prog = parse_bean_file(str(ROOT / "examples" / f"{name}.bean"))
        btxt = format_bean(prog)
        prog_rt = parse_bean_source(btxt)
        assert prog == prog_rt, f"bean -> format_bean -> parse_bean AST mismatch on {name}"
        print(f"  [PASS] lossless .bean round-trip: {name}")

    # 1b. Total byte-genome `.gbean` files match their `.bean` reference semantics to FP64 precision!
    for name, dims in [("flce_fwd", {"BT": 16, "V": 64, "D": 32}), ("rmsnorm_swiglu", {"R": 16, "D": 32})]:
        gf = parse_gbean_file(str(ROOT / "examples" / f"{name}.gbean"))
        assert parse_gbean_source(format_gbean_file(gf)) == gf
        p_g = gf.program
        # Also verify expanded .bean round-trips losslessly!
        assert parse_bean_source(format_bean(p_g)) == p_g
        tp_b = typecheck_program(parse_bean_file(str(ROOT / "examples" / f"{name}.bean")))
        tp_g = typecheck_program(p_g)
        from bean_verify import generate_inputs
        ins = generate_inputs(tp_b, dims, seed=777)
        yb = interpret_bean(tp_b, ins, dims)
        yg = interpret_bean(tp_g, ins, dims)
        for k in yb:
            err = max(abs(a - b) for a, b in zip(yb[k], yg[k]))
            assert err < 1e-12, f"{name}.gbean output {k} mismatch vs .bean: {err}"
        print(f"  [PASS] total {len(gf.genes)}B genome examples/{name}.gbean matches examples/{name}.bean (FP64 err < 1e-12)")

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
    b_str = format_bean(p0)
    p2 = parse_bean_source(b_str)
    assert p0 == p2, f"Precedence round-trip FAILED!\nbean:\n{b_str}"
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
        ("cross_dim_index_load", """
            bean chk(X: f32[D]) -> (Y: f32[R]) {
              par t in 0..R { Y[t] := X[t] }
            }"""),
        ("cross_dim_index_store", """
            bean bad_store_dim(X: f32[R, D]) -> (Y: f32[R, D]) {
              par r in 0..R { par d in 0..D { Y[d, r] := X[r, d] } }
            }"""),
        ("cross_dim_contract_row", """
            bean bad_contract_dim(A: f32[M, K], B: f32[N, K]) -> (Y: f32[M, N]) {
              par m in 0..M { par n in 0..N { Y[m, n] := contract(A[n, :], B[m, :]^T) } }
            }"""),
        ("unbounded_i32_index", """
            bean bad_unbounded_idx(X: f32[V], idx: i32[R]) -> (Y: f32[R]) {
              par r in 0..R { Y[r] := X[idx[r]] }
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

    # Also verify CompilationCampaign rejects cross-dimension indexing before materialization
    try:
        CompilationCampaign(parse_bean_source("bean chk(X: f32[D]) -> (Y: f32[R]) { par t in 0..R { Y[t] := X[t] } }"))
    except BeanCompileError as err:
        print(f"  [PASS] CompilationCampaign rejected cross-dim index program: {err}")
    else:
        raise AssertionError("CompilationCampaign failed to reject cross-dim index program!")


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

        # 3. Mutated CUDA & CPU kernels PASS compiler lowering check, FAIL independent original spec!
        cases = [("aligned", {"BT": 32, "V": 128, "D": 64}, False)]
        flce_doms = {"target": IntDomain(0, high_dim="V")}
        hw_tgts = _hw_targets()
        rep_self = verify_compiler_lowering(str(mut_flce_path), cases, targets=hw_tgts, check_lean=True, input_domains=flce_doms)
        assert rep_self["passed"], f"Mutated FLCE failed its own oracle: {rep_self}"
        rep_vs_orig = verify_against_spec(str(mut_flce_path), tp_orig, cases, targets=hw_tgts, check_lean=False, input_domains=flce_doms)
        assert not rep_vs_orig["passed"], "Mutated FLCE unexpectedly passed original oracle!"
        if _has_cuda_runtime():
            assert not rep_vs_orig["cases"]["aligned"]["cuda"]["passed"]
        assert not rep_vs_orig["cases"]["aligned"]["cpu"]["passed"]
        print(f"  [PASS] Mutated FLCE (`-` -> `+`): PASSES mutated AST oracle, FAILS original oracle on {hw_tgts}!")

        # Mutation B: RMSNorm+SwiGLU `1.0 + exp(-z)` -> `1.0 + exp(z)`
        orig_rms_src = (ROOT / "examples/rmsnorm_swiglu.bean").read_text(encoding="utf-8")
        mut_rms_src = orig_rms_src.replace("exp(-z)", "exp(z)")
        assert mut_rms_src != orig_rms_src
        mut_rms_path = work / "rmsnorm_mut.bean"
        mut_rms_path.write_text(mut_rms_src, encoding="utf-8")
        tp_rms_orig = typecheck_program(parse_bean_source(orig_rms_src))
        rms_cases = [("aligned", {"R": 32, "D": 128}, False)]
        r_self = verify_compiler_lowering(str(mut_rms_path), rms_cases, targets=hw_tgts, check_lean=True)
        assert r_self["passed"], f"Mutated RMSNorm failed its own oracle: {r_self}"
        r_vs_orig = verify_against_spec(str(mut_rms_path), tp_rms_orig, rms_cases, targets=hw_tgts, check_lean=False)
        assert not r_vs_orig["passed"]
        if _has_cuda_runtime():
            assert not r_vs_orig["cases"]["aligned"]["cuda"]["passed"]
        assert not r_vs_orig["cases"]["aligned"]["cpu"]["passed"]
        print(f"  [PASS] Mutated RMSNorm (`exp(-z)` -> `exp(z)`): PASSES mutated AST oracle, FAILS original oracle on {hw_tgts}!")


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
    hw_tgts = _hw_targets()
    has_cu = _has_cuda_runtime()

    rms_cases = [
        ("aligned", {"R": 64, "D": 256}, False),
        ("nondiv",  {"R": 37, "D": 263}, False),
        ("spike",   {"R": 41, "D": 259}, True),
    ]
    r_rms = verify_compiled_program(str(ROOT / "examples/rmsnorm_swiglu.bean"), rms_cases, targets=hw_tgts, tol=5e-4)
    assert r_rms["passed"], f"Frozen rmsnorm_swiglu FAILED: {r_rms}"
    rms_tgt = "cuda" if has_cu else "cpu"
    print(f"  [PASS] rmsnorm_swiglu (Lean4 + {hw_tgts}, aligned/nondiv/spike): worst_{rms_tgt}_err={max(c[rms_tgt]['max_abs_err'] for c in r_rms['cases'].values()):.2e}")

    flce_cases = [
        ("aligned", {"BT": 32, "V": 256, "D": 64}, False),
        ("nondiv",  {"BT": 37, "V": 263, "D": 67}, False),
        ("spike",   {"BT": 35, "V": 259, "D": 65}, True),
    ]
    r_flce = verify_compiled_program(str(ROOT / "examples/flce_fwd.bean"), flce_cases, targets=hw_tgts, tol=2e-3)
    assert r_flce["passed"], f"Frozen flce_fwd FAILED: {r_flce}"
    print(f"  [PASS] flce_fwd (Lean4 + {hw_tgts}, aligned/nondiv/spike): worst_{rms_tgt}_err={max(c[rms_tgt]['max_abs_err'] for c in r_flce['cases'].values()):.2e}")

    # Performance benchmarks matching original frozen control shapes!
    b_rms_cpu = benchmark_program(str(ROOT / "examples/rmsnorm_swiglu.bean"), {"R": 2048, "D": 4096}, "cpu", iters=5)
    b_flce_cpu = benchmark_program(str(ROOT / "examples/flce_fwd.bean"), {"BT": 256, "V": 4096, "D": 256}, "cpu", iters=5)
    perf = {
        "rmsnorm_cpu": b_rms_cpu,
        "flce_cpu": b_flce_cpu,
    }
    if has_cu:
        b_rms_cu = benchmark_program(str(ROOT / "examples/rmsnorm_swiglu.bean"), {"R": 4096, "D": 4096}, "cuda", iters=11)
        b_flce_cu = benchmark_program(str(ROOT / "examples/flce_fwd.bean"), {"BT": 512, "V": 8192, "D": 512}, "cuda", iters=9)
        perf["rmsnorm_cuda"] = b_rms_cu
        perf["flce_cuda"] = b_flce_cu
        rms_gbs = (3.0 * 4096 * 4096 * 4.0) / (b_rms_cu["cand_ms"] * 1e6)
        print(f"  [PERF] rmsnorm_swiglu CUDA: {b_rms_cu['cand_ms']:.4f} ms ({rms_gbs:.1f} GB/s, regs={b_rms_cu['regs']}, spill={b_rms_cu['spill_bytes']}B)")
        print(f"  [PERF] flce_fwd CUDA:       {b_flce_cu['cand_ms']:.4f} ms (regs={b_flce_cu['regs']}, spill={b_flce_cu['spill_bytes']}B)")
    flce_gflops_cpu = (2.0 * 256 * 4096 * 256) / (b_flce_cpu["cand_ms"] * 1e6)
    print(f"  [PERF] rmsnorm_swiglu CPU:  {b_rms_cpu['cand_ms']:.4f} ms")
    print(f"  [PERF] flce_fwd CPU:        {b_flce_cpu['cand_ms']:.4f} ms ({flce_gflops_cpu:.1f} GFLOPS)")
    return perf


def test_7_three_unseen_operators() -> None:
    print("\n=== [TEST 7] Three Previously Unseen Operators (Zero Compiler Changes!) ===")
    hw_tgts = _hw_targets()
    has_cu = _has_cuda_runtime()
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
        rep = verify_compiled_program(str(ROOT / rel), cases, targets=hw_tgts, tol=tol, check_lean=True)
        assert rep["passed"], f"Unseen operator {name} FAILED: {rep}"
        w_cp = max(c["cpu"]["max_abs_err"] for c in rep["cases"].values())
        if has_cu:
            w_cu = max(c["cuda"]["max_abs_err"] for c in rep["cases"].values())
            regs = rep["cases"]["aligned"]["cuda"]["regs"]
            spill = rep["cases"]["aligned"]["cuda"]["spill_bytes"]
            print(f"  [PASS] {name:<22s} Lean4(0 sorry) + CUDA(regs={regs}, spill={spill}B, err={w_cu:.2e}) + CPU(err={w_cp:.2e})")
        else:
            print(f"  [PASS] {name:<22s} Lean4(0 sorry) + CPU(err={w_cp:.2e}) [CUDA runtime unavailable]")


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


def test_9_total_gbean_fuzz() -> None:
    print("\n=== [TEST 9] 100% Total .gbean Byte-Genome Fuzz Test (Random Bytes & Mutations) ===")
    import random
    rng = random.Random(20261219)
    sigs = [
        parse_gbean_file(str(ROOT / "examples/flce_fwd.gbean")),
        parse_gbean_file(str(ROOT / "examples/rmsnorm_swiglu.gbean")),
        # Also test a 2D dual-contraction signature!
        type("Sig", (), {
            "name": "fuzz_2d",
            "inputs": parse_bean_file(str(ROOT / "examples/fused_swiglu_linear.bean")).inputs,
            "outputs": parse_bean_file(str(ROOT / "examples/fused_swiglu_linear.bean")).outputs,
            "genes": [],
        })(),
    ]

    # 9a. 200 completely random byte arrays (including empty [], 1B, 3B, ..., 128B)
    lengths = [0, 1, 2, 3, 7, 16, 32, 64, 128]
    total_checked = 0
    for i in range(200):
        sg = sigs[i % len(sigs)]
        L = lengths[i] if i < len(lengths) else rng.randint(0, 100)
        rand_bytes = [rng.randrange(256) for _ in range(L)]
        prog = decode_total_genome(sg.name, sg.inputs, sg.outputs, rand_bytes)
        tp = typecheck_program(prog)
        for tgt in ("cuda", "cpu"):
            sc = derive_schedule_schema(tp, tgt, prune_inactive=True)
            # Even random schedule bytes modulo-wrap cleanly!
            q = [rng.randrange(256) % k.limit for k in sc.knobs]
            q = sc.canonicalize(q)
            km = lower_typed_program(tp, tgt, sc.unpack(q), q)
            _ = emit_cuda(km, f"k_{i}") if tgt == "cuda" else emit_cpu(km, f"f_{i}")
            _ = emit_lean(km, f"Fuzz_{i}_{tgt}")
        total_checked += 1
    print(f"  [PASS] {total_checked}/200 completely random byte arrays decoded, typechecked, lowered & emitted cleanly (100.0%)")

    # 9b. 100 random point mutations / insertions / deletions on flce_fwd.gbean & rmsnorm_swiglu.gbean
    mut_checked = 0
    for base in sigs[:2]:
        for _ in range(50):
            g = list(base.genes)
            op = rng.choice(["flip", "insert", "delete", "truncate"])
            if op == "flip" and g:
                g[rng.randrange(len(g))] = rng.randrange(256)
            elif op == "insert":
                g.insert(rng.randrange(len(g) + 1), rng.randrange(256))
            elif op == "delete" and g:
                g.pop(rng.randrange(len(g)))
            elif op == "truncate":
                g = g[:rng.randrange(len(g) + 1)]
            prog = decode_total_genome(base.name, base.inputs, base.outputs, g)
            tp = typecheck_program(prog)
            sc = derive_schedule_schema(tp, "cuda", prune_inactive=True)
            km = lower_typed_program(tp, "cuda", sc.unpack(sc.default_vector()), sc.default_vector())
            _ = emit_cuda(km, "km")
            _ = emit_lean(km, "MutFuzz")
            mut_checked += 1
    print(f"  [PASS] {mut_checked}/100 random flip/insert/delete/truncate mutations compiled cleanly (100.0%)")

    # 9c. Live external toolchain check (unmodified Lean 4 + NVRTC + g++) on 6 pure-random byte genomes!
    with tempfile.TemporaryDirectory(prefix="bean_rand_") as td:
        work = Path(td)
        for i in range(6):
            sg = sigs[i % len(sigs)]
            rand_bytes = [rng.randrange(256) for _ in range(rng.randint(8, 64))]
            prog = decode_total_genome(f"rand_{i}", sg.inputs, sg.outputs, rand_bytes)
            tp = typecheck_program(prog)
            # CUDA + Lean 4
            sc_cu = derive_schedule_schema(tp, "cuda", prune_inactive=True)
            q_cu = sc_cu.canonicalize(sc_cu.default_vector())
            km_cu = lower_typed_program(tp, "cuda", sc_cu.unpack(q_cu), q_cu)
            cu_p = work / f"rand_{i}.cu"
            cu_p.write_text(emit_cuda(km_cu, f"rand_{i}_k"), encoding="utf-8")
            lean_p = work / f"RandCert_{i}.lean"
            lean_p.write_text(emit_lean(km_cu, f"RandCert_{i}"), encoding="utf-8")
            # Check Lean 4 (0 sorry!)
            lr = subprocess.run(["lake", "env", "lean", str(lean_p)], cwd=str(ROOT / "lean"), capture_output=True, text=True)
            assert lr.returncode == 0 and "sorryAx" not in lr.stdout, f"Random genome {i} Lean failed:\n{lr.stdout}\n{lr.stderr}"
            # Check CUDA PTX compilation via nvcc --ptx when nvcc is installed
            nvcc_bin = _find_nvcc()
            if nvcc_bin:
                nr = subprocess.run([nvcc_bin, "--ptx", "-std=c++17", "-arch=compute_70", str(cu_p), "-o", str(work / f"rand_{i}.ptx")],
                                    capture_output=True, text=True)
                assert nr.returncode == 0, f"Random genome {i} CUDA compile failed:\n{nr.stderr}"
            # Check g++ CPU compilation
            sc_cp = derive_schedule_schema(tp, "cpu", prune_inactive=True)
            q_cp = sc_cp.canonicalize(sc_cp.default_vector())
            km_cp = lower_typed_program(tp, "cpu", sc_cp.unpack(q_cp), q_cp)
            cpp_p = work / f"rand_{i}.cpp"
            cpp_p.write_text(emit_cpu(km_cp, f"rand_{i}_f"), encoding="utf-8")
            gr = subprocess.run(["g++", "-O2", "-std=c++17", "-march=native", "-fopenmp", "-shared", "-fPIC", str(cpp_p), "-o", str(work / f"rand_{i}.so")],
                                capture_output=True, text=True)
            assert gr.returncode == 0, f"Random genome {i} CPU compile failed:\n{gr.stderr}"
        nvcc_note = "CUDA (nvcc --ptx), " if _find_nvcc() else ""
        print(f"  [PASS] 6/6 pure-random byte genomes compiled cleanly with unmodified Lean 4 (0 sorry), {nvcc_note}and CPU (g++)!")


def test_10_numerical_totality_and_independent_spec() -> None:
    print("\n=== [TEST 10] Numerical Totality (640 Mutants) & Independent Frozen-Spec Verification ===")
    import math
    import random

    # 10a. Explicit mathematical domain faults: preserve ordinary math semantics, never crash in safe mode
    fault_programs = [
        ("log_domain", "bean f_log(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := log(0.0) } }"),
        ("div_by_zero", "bean f_div(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] / 0.0 } }"),
        ("sqrt_domain", "bean f_sqrt(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := sqrt(-1.0) } }"),
        ("rsqrt_domain", "bean f_rsqrt(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := rsqrt(0.0) } }"),
        ("exp_overflow", "bean f_exp(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := exp(1000.0) } }"),
    ]
    for expected_fault, src in fault_programs:
        tp = typecheck_program(parse_bean_source(src))
        out = interpret_bean_safe(tp, {"X": [1.0, 2.0]}, {"N": 2})
        assert not out.ok and out.domain_fault == expected_fault, f"Expected {expected_fault}, got {out}"
        assert math.isfinite(out.fitness_penalty) and out.fitness_penalty > 0.0
        # Strict interpret_bean must still reject (no silent clamping!)
        try:
            interpret_bean(tp, {"X": [1.0, 2.0]}, {"N": 2})
        except BeanNumericalDomainError as err:
            assert err.fault == expected_fault
        else:
            raise AssertionError(f"Strict interpret_bean silently masked {expected_fault}!")
    print("  [PASS] explicit domain faults (log(0), /0, sqrt(-1), rsqrt(0), exp(1000)) caught with finite penalty & no silent clamping")

    # 10b. 640 .gbean mutants evaluated in FP64 safe interpreter -> 0 unhandled arithmetic exceptions!
    rng = random.Random(20261220)
    flce_gf = parse_gbean_file(str(ROOT / "examples/flce_fwd.gbean"))
    rms_gf = parse_gbean_file(str(ROOT / "examples/rmsnorm_swiglu.gbean"))
    flce_dims = {"BT": 4, "V": 8, "D": 4}
    rms_dims = {"R": 4, "D": 8}
    flce_ins = generate_inputs(typecheck_program(flce_gf.program), flce_dims, seed=42)
    rms_ins = generate_inputs(typecheck_program(rms_gf.program), rms_dims, seed=42)

    fault_hist: dict[str, int] = {}
    ok_count = 0
    for i in range(640):
        base, ins, dims = (flce_gf, flce_ins, flce_dims) if (i % 2 == 0) else (rms_gf, rms_ins, rms_dims)
        g = list(base.genes)
        if i < 320 and g:
            # Systematic + random point byte mutations
            g[i % len(g)] = (g[i % len(g)] + 1 + (i // len(g))) & 0xFF
        else:
            pos = rng.randrange(len(g))
            g[pos] = rng.randrange(256)
        prog = decode_total_genome(base.name, base.inputs, base.outputs, g)
        tp = typecheck_program(prog)
        res = interpret_bean_safe(tp, ins, dims)
        if res.ok:
            ok_count += 1
        else:
            assert res.domain_fault is not None
            assert math.isfinite(res.fitness_penalty) and res.fitness_penalty > 0.0
            fault_hist[res.domain_fault] = fault_hist.get(res.domain_fault, 0) + 1
    assert ok_count + sum(fault_hist.values()) == 640
    print(f"  [PASS] 640/640 .gbean mutants evaluated with 0 unhandled exceptions (ok={ok_count}, caught_faults={fault_hist})")

    # 10c. Independent frozen-spec verification catches FLCE final-byte mutation (1 -> 0: both outputs return loss)
    assert flce_gf.genes[-1] == 1, f"Expected flce_fwd.gbean final byte == 1, got {flce_gf.genes[-1]}"
    mut_genes = list(flce_gf.genes)
    mut_genes[-1] = 0
    mut_gf = GBeanFile(flce_gf.name, flce_gf.inputs, flce_gf.outputs, mut_genes, dict(flce_gf.schedules))
    cases = [("aligned", {"BT": 16, "V": 64, "D": 32}, False)]

    hw_tgts = _hw_targets()
    with tempfile.TemporaryDirectory(prefix="bean_indep_") as td:
        mut_path = Path(td) / "flce_mut.gbean"
        mut_path.write_text(format_gbean_file(mut_gf), encoding="utf-8")

        # Compiler self-consistency verifier PASSES (proves compiler lowered the mutant faithfully)
        rep_compiler = verify_compiler_lowering(str(mut_path), cases, targets=hw_tgts, tol=2e-3, check_lean=False)
        assert rep_compiler["passed"], f"Compiler lowering verification unexpectedly failed: {rep_compiler}"

        # verify_against_spec MUST reject omitted/None frozen_spec_tp
        try:
            verify_against_spec(str(mut_path), None, cases, targets=("cpu",), check_lean=False)  # type: ignore[arg-type]
        except TypeError:
            pass
        else:
            raise AssertionError("verify_against_spec accepted frozen_spec_tp=None!")

    # Campaign evaluation pins the original immutable FLCE spec -> MUST FAIL on mutated genome!
    orig_flce = parse_bean_file(str(ROOT / "examples/flce_fwd.bean"))
    flce_doms = {"target": IntDomain(0, high_dim="V")}
    camp = CompilationCampaign(
        orig_flce, target="cuda", contract=NumericalContract(max_abs_err=2e-3), input_domains=flce_doms
    )

    ev_mut = camp.evaluate_candidate(mut_gf, cases, targets=hw_tgts, check_lean=False)
    assert not ev_mut.passed, f"Campaign failed to reject FLCE final-byte mutant: {ev_mut}"
    assert ev_mut.status == "SPEC_MISMATCH", f"Expected SPEC_MISMATCH, got {ev_mut.status}"
    assert ev_mut.per_output_err["loss"] < 1e-12, f"Expected loss unchanged, got {ev_mut.per_output_err}"
    assert ev_mut.per_output_err["lse"] > 0.1, f"Expected large lse error, got {ev_mut.per_output_err}"
    assert ev_mut.max_abs_err > 0.1
    assert math.isfinite(ev_mut.fitness_penalty) and ev_mut.fitness_penalty > 0.0
    if _has_cuda_runtime():
        assert not ev_mut.target_reports["aligned"]["cuda"]["passed"]
    assert not ev_mut.target_reports["aligned"]["cpu"]["passed"]
    print(
        f"  [PASS] FLCE final-byte mutant (1->0): compiler_lowering=PASS (err={rep_compiler['max_abs_err']:.2e}), "
        f"campaign_spec_eval=FAIL ({ev_mut.status}, loss_err={ev_mut.per_output_err['loss']:.2e}, "
        f"lse_err={ev_mut.per_output_err['lse']:.3f}, penalty={ev_mut.fitness_penalty:.1f})"
    )

    # Original unmutated flce_fwd.gbean MUST PASS independent campaign evaluation!
    ev_ok = camp.evaluate_candidate(flce_gf, cases, targets=hw_tgts, check_lean=True)
    assert ev_ok.passed and ev_ok.status == "PASS" and ev_ok.fitness_penalty == 0.0, f"Original flce_fwd.gbean failed campaign eval: {ev_ok}"
    print(f"  [PASS] Original flce_fwd.gbean PASSED independent campaign evaluation (Lean4 + {hw_tgts}, err={ev_ok.max_abs_err:.2e})")


def test_11_evaluation_loophole_regressions() -> None:
    print("\n=== [TEST 11] Evaluation Loophole Regressions (Int Domains, Frozen Spec Integrity, Non-Empty Cases/Targets) ===")
    import math

    orig_flce = parse_bean_file(str(ROOT / "examples/flce_fwd.bean"))
    flce_gf = parse_gbean_file(str(ROOT / "examples/flce_fwd.gbean"))
    mut_genes = list(flce_gf.genes)
    mut_genes[-1] = 0
    mut_gf = GBeanFile(flce_gf.name, flce_gf.inputs, flce_gf.outputs, mut_genes, dict(flce_gf.schedules))
    cases = [("aligned", {"BT": 16, "V": 128, "D": 32}, False)]
    flce_doms = {"target": IntDomain(0, high_dim="V", include_boundaries=True)}

    # 11a. Loophole 1: Missing explicit IntDomain MUST be rejected; full-vocab domain MUST cover [0, V) + boundaries 0 & V-1!
    camp_no_dom = CompilationCampaign(orig_flce, target="cuda", contract=NumericalContract(max_abs_err=2e-3))
    try:
        camp_no_dom.evaluate_candidate(flce_gf, cases, ast_only=True)
    except BeanCompileError as err:
        assert "IntDomain" in str(err)
        print(f"  [PASS] rejected FLCE campaign evaluation missing explicit IntDomain: {err}")
    else:
        raise AssertionError("Campaign failed to reject missing IntDomain for i32 tensor 'target'!")

    ins = generate_inputs(
        typecheck_program(orig_flce), {"BT": 32, "V": 128, "D": 32}, seed=101,
        input_domains=flce_doms, require_int_domains=True,
    )
    tgts = ins["target"]
    assert 0 in tgts and 127 in tgts, f"Missing mandatory vocab boundary targets 0 and V-1=127 in {tgts[:8]}"
    assert any(t >= 32 for t in tgts), f"Targets failed to span beyond D=32 into full vocabulary V=128: {tgts}"

    # Mutant that silently drops targets >= D (would have passed under old [0, D) bug!) MUST FAIL!
    trunc_src = (ROOT / "examples/flce_fwd.bean").read_text(encoding="utf-8").replace(
        "mask(v == target[t], z, 0.0)",
        "mask(v == target[t], mask(v < D, z, 0.0), 0.0)",
    )
    trunc_prog = parse_bean_source(trunc_src)
    camp = CompilationCampaign(
        orig_flce, target="cuda", contract=NumericalContract(max_abs_err=2e-3), input_domains=flce_doms
    )
    ev_trunc = camp.evaluate_candidate(trunc_prog, cases, ast_only=True)
    assert not ev_trunc.passed and ev_trunc.status == "SPEC_MISMATCH" and ev_trunc.per_output_err["loss"] > 0.1
    print(f"  [PASS] full-vocab IntDomain [0, V) + boundaries (0, V-1) caught target>=D truncation mutant (loss_err={ev_trunc.per_output_err['loss']:.3f})")

    # 11b. Loophole 2: Recursive immutability & SHA-256 verification of frozen campaign spec
    leaked_tp = camp.typed_spec
    leaked_tp.program.body.clear()
    leaked_tp.contracts.clear()
    assert len(camp.typed_spec.program.body) == 1 and len(camp.typed_spec.contracts) == 1
    ev_after_leak = camp.evaluate_candidate(mut_gf, cases, ast_only=True)
    assert not ev_after_leak.passed and ev_after_leak.status == "SPEC_MISMATCH"
    try:
        camp.typed_spec = leaked_tp  # type: ignore[misc]
    except AttributeError:
        pass
    else:
        raise AssertionError("CompilationCampaign allowed reassigning typed_spec!")

    # Even forced tampering with private frozen JSON must fail SHA-256 integrity verification!
    tampered_camp = CompilationCampaign(orig_flce, target="cuda", input_domains=flce_doms)
    object.__setattr__(tampered_camp, "_frozen_spec_json", tampered_camp._frozen_spec_json.replace("flce_fwd", "tampered"))
    try:
        tampered_camp.evaluate_candidate(flce_gf, cases, ast_only=True)
    except BeanCompileError as err:
        assert "integrity" in str(err).lower()
        print(f"  [PASS] frozen campaign spec immutability & SHA-256 tamper detection verified: {err}")
    else:
        raise AssertionError("Tampered frozen campaign spec was not rejected!")

    # 11c. Loophole 3: Empty verification cases & empty hardware target list MUST be rejected!
    for label_bad, fn in [
        ("empty_dim_cases_hw", lambda: camp.evaluate_candidate(mut_gf, dim_cases=[], targets=("cuda",))),
        ("empty_dim_cases_ast", lambda: camp.evaluate_candidate(mut_gf, dim_cases=[], ast_only=True)),
        ("empty_hw_targets", lambda: camp.evaluate_candidate(mut_gf, dim_cases=cases, targets=(), ast_only=False)),
    ]:
        try:
            fn()
        except BeanCompileError as err:
            print(f"  [PASS] rejected {label_bad}: {err}")
        else:
            raise AssertionError(f"Campaign failed to reject {label_bad}!")

    with tempfile.TemporaryDirectory(prefix="bean_loop_") as td:
        p = Path(td) / "f.gbean"
        p.write_text(format_gbean_file(mut_gf), encoding="utf-8")
        for label_bad, fn in [
            ("verify_empty_cases", lambda: verify_against_spec(str(p), camp.typed_spec, [], targets=("cpu",), input_domains=flce_doms)),
            ("verify_empty_targets", lambda: verify_against_spec(str(p), camp.typed_spec, cases, targets=(), input_domains=flce_doms)),
            ("verify_missing_int_domain", lambda: verify_against_spec(str(p), camp.typed_spec, cases, targets=("cpu",))),
        ]:
            try:
                fn()
            except BeanCompileError as err:
                print(f"  [PASS] rejected {label_bad}: {err}")
            else:
                raise AssertionError(f"verify_against_spec failed to reject {label_bad}!")

    # 11d. Confirm unrestricted outer meta-evolution + finite numerical-domain penalty are preserved!
    bad_math = parse_bean_source("""
        bean flce_fwd(H: f32[BT, D], W: f32[V, D], target: i32[BT]) -> (loss: f32[BT], lse: f32[BT]) {
          par t in 0..BT { loss[t] := log(0.0)  lse[t] := 0.0 }
        }
    """)
    ev_dom = camp.evaluate_candidate(bad_math, cases, ast_only=True)
    assert not ev_dom.passed and ev_dom.status == "DOMAIN_VIOLATION" and ev_dom.domain_fault == "log_domain"
    assert math.isfinite(ev_dom.fitness_penalty) and ev_dom.fitness_penalty > 0.0
    print(f"  [PASS] numerical-domain penalty preserved under strict campaign evaluation ({ev_dom.domain_fault}, penalty={ev_dom.fitness_penalty:.0f})")


def test_12_liger_and_pytorch_full_coverage() -> None:
    print("\n=== [TEST 12] Full Liger Kernel & PyTorch Coverage (BF16/F16 TC MMA, FlashAttn, FLCE Bwd, RMSNorm Bwd, RoPE, GroupNorm) ===")
    import random

    # 12a. Lossless .bean round-trip on all 6 new Liger/PyTorch kernels
    new_examples = [
        "bf16_linear_gelu", "flash_attn_fwd", "flce_bwd_dh",
        "rmsnorm_bwd", "rope_fwd", "groupnorm_fwd",
    ]
    for name in new_examples:
        prog = parse_bean_file(str(ROOT / "examples" / f"{name}.bean"))
        assert parse_bean_source(format_bean(prog)) == prog, f"Lossless round-trip failed for {name}"
    print(f"  [PASS] lossless .bean round-trip for all 6 new Liger/PyTorch kernels")

    # 12b. Static-dimension out-of-bounds index check (RoPE static dim=2 rejects index 2)
    try:
        typecheck_program(parse_bean_source("""
            bean bad_static(Q: f32[BH, T, 2, Dh]) -> (Out: f32[BH, T, 2, Dh]) {
              par bh in 0..BH { par t in 0..T { par d in 0..Dh {
                Out[bh, t, 0, d] := Q[bh, t, 2, d]
                Out[bh, t, 1, d] := Q[bh, t, 1, d]
              }}}
            }
        """))
    except BeanCompileError as err:
        print(f"  [PASS] static-dim index bounds rejected OOB literal 2 on dim 2: {err}")
    else:
        raise AssertionError("Failed to reject OOB static dim index!")

    # 12c. Compile, Lean-verify (0 sorry), and run CUDA + CPU on all 6 Liger/PyTorch kernels!
    liger_specs = [
        ("bf16_linear_gelu", "examples/bf16_linear_gelu.bean", [
            ("aligned", {"M": 32, "N": 32, "K": 64}, False),
            ("nondiv",  {"M": 29, "N": 35, "K": 51}, False),
        ], 5e-2, None),
        ("flash_attn_fwd", "examples/flash_attn_fwd.bean", [
            ("aligned", {"N": 16, "M": 64, "D": 64}, False),
            ("nondiv",  {"N": 13, "M": 71, "D": 67}, False),
            ("spike",   {"N": 11, "M": 65, "D": 64}, True),
        ], 1e-3, None),
        ("flce_bwd_dh", "examples/flce_bwd_dh.bean", [
            ("aligned", {"BT": 16, "V": 64, "D": 32}, False),
            ("nondiv",  {"BT": 13, "V": 71, "D": 37}, False),
        ], 2e-3, {"target": IntDomain(0, high_dim="V")}),
        ("rmsnorm_bwd", "examples/rmsnorm_bwd.bean", [
            ("aligned", {"R": 32, "D": 128}, False),
            ("nondiv",  {"R": 29, "D": 135}, False),
            ("spike",   {"R": 25, "D": 129}, True),
        ], 2e-3, None),
        ("rope_fwd", "examples/rope_fwd.bean", [
            ("aligned", {"BH": 8, "T": 32, "Dh": 64}, False),
            ("nondiv",  {"BH": 5, "T": 29, "Dh": 67}, False),
        ], 1e-5, None),
        ("groupnorm_fwd", "examples/groupnorm_fwd.bean", [
            ("aligned", {"N": 4, "G": 8, "M": 128}, False),
            ("nondiv",  {"N": 3, "G": 7, "M": 135}, False),
            ("spike",   {"N": 3, "G": 5, "M": 131}, True),
        ], 1e-3, None),
    ]
    hw_tgts = _hw_targets()
    has_cu = _has_cuda_runtime()
    for name, rel, cases, tol, doms in liger_specs:
        rep = verify_compiler_lowering(str(ROOT / rel), cases, targets=hw_tgts, tol=tol, check_lean=True, input_domains=doms)
        assert rep["passed"], f"Liger kernel {name} FAILED: {rep}"
        w_cp = max(c["cpu"]["max_abs_err"] for c in rep["cases"].values())
        if has_cu:
            w_cu = max(c["cuda"]["max_abs_err"] for c in rep["cases"].values())
            regs = rep["cases"]["aligned"]["cuda"]["regs"]
            spill = rep["cases"]["aligned"]["cuda"]["spill_bytes"]
            print(f"  [PASS] {name:<20s} Lean4(0 sorry) + CUDA(regs={regs:3d}, spill={spill}B, err={w_cu:.2e}) + CPU(err={w_cp:.2e})")
        else:
            print(f"  [PASS] {name:<20s} Lean4(0 sorry) + CPU(err={w_cp:.2e}) [CUDA runtime unavailable]")

    # 12d. Verify F16 Tensor Core MMA + dynamic sin/cos RoPE kernel!
    with tempfile.TemporaryDirectory(prefix="bean_f16_") as td:
        f16_path = Path(td) / "f16_linear.bean"
        f16_path.write_text("""
            bean f16_linear(X: f16[M, K], W: f16[N, K]) -> (Y: f16[M, N]) {
              par m in 0..M { par n in 0..N { Y[m, n] := contract(X[m, :], W[n, :]^T) } }
            }
        """, encoding="utf-8")
        r_f16 = verify_compiler_lowering(str(f16_path), [("aligned", {"M": 32, "N": 32, "K": 64}, False), ("nondiv", {"M": 19, "N": 23, "K": 37}, False)],
                                         targets=hw_tgts, tol=2e-2, check_lean=True)
        assert r_f16["passed"], f"F16 Tensor Core linear failed: {r_f16}"
        f16_tgt = "cuda" if has_cu else "cpu"
        print(f"  [PASS] f16_linear (Tensor Core m16n8k16) Lean4(0 sorry) + {hw_tgts}({f16_tgt}_err={r_f16['cases']['aligned'][f16_tgt]['max_abs_err']:.2e})")

        trig_path = Path(td) / "sincos_test.bean"
        trig_path.write_text("""
            bean sincos_act(X: f32[R, D]) -> (Y: f32[R, D]) {
              par r in 0..R { par d in 0..D { Y[r, d] := sin(X[r, d]) * cos(X[r, d]) + erf(X[r, d]) } }
            }
        """, encoding="utf-8")
        r_trig = verify_compiler_lowering(str(trig_path), [("aligned", {"R": 16, "D": 64}, False)], targets=hw_tgts, tol=1e-5, check_lean=True)
        assert r_trig["passed"], f"sin/cos/erf kernel failed: {r_trig}"
        print(f"  [PASS] sin/cos/erf scalar ops verified on Lean4 + {hw_tgts} ({f16_tgt}_err={r_trig['cases']['aligned'][f16_tgt]['max_abs_err']:.2e})")

    # 12e. Total .gbean fuzzing on mixed-shape backward (dX[R,D], dW[D]), BF16, and 4D RoPE signatures!
    rng = random.Random(20261221)
    extra_sigs = [
        parse_bean_file(str(ROOT / "examples/rmsnorm_bwd.bean")),
        parse_bean_file(str(ROOT / "examples/bf16_linear_gelu.bean")),
        parse_bean_file(str(ROOT / "examples/rope_fwd.bean")),
        parse_bean_file(str(ROOT / "examples/groupnorm_fwd.bean")),
    ]
    for i in range(60):
        sg = extra_sigs[i % len(extra_sigs)]
        rb = [rng.randrange(256) for _ in range(rng.randint(0, 64))]
        prog = decode_total_genome(sg.name, sg.inputs, sg.outputs, rb)
        tp = typecheck_program(prog)
        for tgt in ("cuda", "cpu"):
            sc = derive_schedule_schema(tp, tgt, prune_inactive=True)
            q = sc.canonicalize(sc.default_vector())
            km = lower_typed_program(tp, tgt, sc.unpack(q), q)
            _ = emit_cuda(km, f"k_{i}") if tgt == "cuda" else emit_cpu(km, f"f_{i}")
            _ = emit_lean(km, f"LigerFuzz_{i}_{tgt}")
    print("  [PASS] 60/60 random .gbean byte arrays decoded & compiled cleanly across mixed-shape bwd, BF16, 4D RoPE, and 3D GroupNorm signatures!")


def test_13_composable_algorithmic_primitives_and_total_gbean() -> None:
    print("\n=== [TEST 13] Composable Stateful/RNG/Dynamic-Idx/Gather-Scatter/Pop/Oracle Primitives & Total Algorithmic .gbean ===")
    import random

    # 13a. Lossless .bean & JSON AST round-trip for both distinct Bean optimizers
    for name in ("meta_anneal_opt", "meta_pop_opt"):
        prog = parse_bean_file(str(ROOT / "examples" / f"{name}.bean"))
        assert parse_bean_source(format_bean(prog)) == prog, f"Lossless .bean round-trip failed for {name}"
        assert program_from_dict(json.loads(json.dumps(program_to_dict(prog)))) == prog, f"JSON round-trip failed for {name}"
        typecheck_program(prog)
    print("  [PASS] lossless .bean and JSON AST round-trip for meta_anneal_opt & meta_pop_opt")

    # 13b. Static safety & capability rejections for algorithmic primitives
    bad_alg_cases = [
        ("write_readonly_input_in_for", """
            bean b1(X: f32[P]) state (S: f32[P]) -> (Y: f32[P]) {
              for p in 0..P { X[p] := 0.0  Y[p] := S[p] }
            }"""),
        ("read_writeonly_output_in_for", """
            bean b2(X: f32[P]) state (S: f32[P]) -> (Y: f32[P]) {
              for p in 0..P { S[p] := Y[p]  Y[p] := X[p] }
            }"""),
        ("unsafe_unclamped_dynamic_idx", """
            bean b3(X: f32[P]) state (S: f32[P]) -> (Y: f32[P]) {
              for p in 0..P {
                let raw = i32(X[p])
                Y[p] := gather(S, raw)
              }
            }"""),
        ("oracle_dim_mismatch", """
            bean b4(X: f32[P, D]) state (S: f32[P]) oracle (ev(x: f32[D]) -> f32) -> (Y: f32[P]) {
              for p in 0..P { Y[p] := ev(S) }
            }"""),
    ]
    for label, src in bad_alg_cases:
        try:
            typecheck_program(parse_bean_source(src))
        except BeanCompileError as err:
            print(f"  [PASS] rejected {label}: {err}")
        else:
            raise AssertionError(f"Expected BeanCompileError for {label}")

    # 13c. Lean 4 certification (0 sorry) + native C++17 vs FP64 interpreter exact reproducibility!
    rng_init = random.Random(12345)
    init_pop = [rng_init.uniform(-2.0, 2.0) for _ in range(8 * 4)]
    target_pt = (0.7, -1.1, 0.4, -0.5)
    def sphere_obj(x: tuple[float, ...]) -> float:
        return sum((a - b) * (a - b) for a, b in zip(x, target_pt))

    t0 = TaskInstance(
        task_id="sphere_4d",
        dims={"P": 8, "D": 4},
        inputs={"init_pop": init_pop, "steps": 35, "seed": 2026},
        oracle_fn=sphere_obj,
    )
    dist = TaskDistribution("repro_check", (t0,))
    anneal_prog = parse_bean_file(str(ROOT / "examples/meta_anneal_opt.bean"))
    pop_prog = parse_bean_file(str(ROOT / "examples/meta_pop_opt.bean"))
    camp = MetaOptimizationCampaign(anneal_prog, dist, ResourceBudget(max_steps=50_000, max_oracle_evals=200))

    for label, p_alg in [("meta_anneal_opt", anneal_prog), ("meta_pop_opt", pop_prog)]:
        r1 = camp.evaluate_algorithm(p_alg, mode="both", check_lean=True, repro_tol=1e-4)
        r2 = camp.evaluate_algorithm(p_alg, mode="native", check_lean=False)
        assert r1.passed and r1.lean_verified, f"{label} failed Lean/repro check: {r1}"
        assert r2.passed and r1.meta_loss == r2.meta_loss and r1.total_oracle_evals == r2.total_oracle_evals
        init_best = min(sphere_obj(tuple(init_pop[i*4:(i+1)*4])) for i in range(8))
        assert r1.meta_loss < init_best, f"{label} failed to improve over initial population ({r1.meta_loss} vs {init_best})"
        print(
            f"  [PASS] {label:<16s} Lean4(0 sorry) + native==interp repro + exact repeat: "
            f"init_best={init_best:.4f} -> opt={r1.meta_loss:.4f} (evals={r1.total_oracle_evals})"
        )

    # 13d. 100% total algorithmic .gbean fuzzing: 200 random/mutated byte genomes -> 0 unhandled exceptions!
    rng = random.Random(20261222)
    alg_sig_gbean_src = (
        "sig alg_fuzz(init_pop: f32[P, D], steps: i32, seed: i32) "
        "state (pop: f32[P, D], fit: f32[P], trial: f32[D], best_x: f32[D], best_f: f32[1]) "
        "oracle (eval_obj(x: f32[D]) -> f32) -> (out_x: f32[D], out_f: f32[1])\n"
        "gene 0 1 2 3 4 5\n"
    )
    base_gf = parse_gbean_source(alg_sig_gbean_src)
    assert parse_gbean_source(format_gbean_file(base_gf)) == base_gf

    fuzz_budget = ResourceBudget(max_steps=50_000, max_oracle_evals=100)
    ok_n = 0
    for i in range(200):
        L = [0, 1, 2, 5, 16, 32, 64][i] if i < 7 else rng.randint(0, 80)
        g = [rng.randrange(256) for _ in range(L)]
        p_rand = decode_total_genome(
            f"alg_rand_{i}", base_gf.inputs, base_gf.outputs, g,
            states=base_gf.states, oracles=base_gf.oracles,
        )
        tp_r = typecheck_program(p_rand)
        out = interpret_bean_safe(
            tp_r, {"init_pop": list(init_pop), "steps": 12, "seed": 99},
            {"P": 8, "D": 4}, oracles={"eval_obj": sphere_obj}, budget=fuzz_budget,
        )
        assert out.ok or out.domain_fault is not None
        if out.ok:
            ok_n += 1
    print(f"  [PASS] 200/200 random algorithmic .gbean byte arrays decoded, typechecked & executed safely ({ok_n} ok, 0 crashes)")

    # 13e. Live Lean 4 (0 sorry) + native C++17 compilation & native==interp check on 4 pure-random algorithmic .gbean genomes!
    for i in range(4):
        g = [rng.randrange(256) for _ in range(rng.randint(12, 48))]
        gf_i = GBeanFile(f"rand_alg_{i}", base_gf.inputs, base_gf.outputs, g, states=base_gf.states, oracles=base_gf.oracles)
        rep = camp.evaluate_algorithm(gf_i, mode="both", check_lean=True, repro_tol=1e-3)
        assert rep.lean_verified and rep.status != "COMPILE_FAIL" and rep.status != "REPRO_MISMATCH", f"Random alg {i} failed: {rep}"
    print("  [PASS] 4/4 pure-random algorithmic .gbean genomes certified in unmodified Lean 4 (0 sorry) & verified native==interpreter!")


def test_14_nested_meta_optimization_and_isolation() -> None:
    print("\n=== [TEST 14] Nested Meta-Optimization, Budget Enforcement, Oracle Isolation & Bean-on-Bean Schedule Search ===")
    import random

    anneal_prog = parse_bean_file(str(ROOT / "examples/meta_anneal_opt.bean"))
    pop_prog = parse_bean_file(str(ROOT / "examples/meta_pop_opt.bean"))

    # Build independent 4-task distribution using deeply frozen device-native FrozenObjectives
    def make_task(tid: str, shift: tuple[float, ...], scale: tuple[float, ...], rosen: bool, seed: int) -> TaskInstance:
        r = random.Random(seed)
        init_pop = [r.uniform(-2.5, 2.5) for _ in range(8 * 4)]
        obj = FrozenObjective.rosenbrock(shift, alpha=10.0) if rosen else FrozenObjective.quadratic(shift, scale)
        return TaskInstance(
            task_id=tid,
            dims={"P": 8, "D": 4},
            inputs={"init_pop": init_pop, "steps": 40, "seed": seed + 777},
            objective=obj,
            spec_metadata={"shift": list(shift), "scale": list(scale), "rosen": rosen},
        )

    tasks = (
        make_task("quad_a", (1.2, -0.8, 0.5, -1.4), (1.0, 2.0, 0.5, 3.0), False, 101),
        make_task("quad_b", (-1.5, 1.1, -0.9, 0.7), (2.5, 0.7, 1.5, 1.0), False, 202),
        make_task("quad_c", (0.3, 1.6, -1.2, 0.9), (0.8, 1.2, 2.0, 1.5), False, 303),
        make_task("rosen_d", (0.2, -0.3, 0.4, -0.1), (1.0, 1.0, 1.0, 1.0), True, 404),
    )
    dist = TaskDistribution("meta_bench_4", tasks)
    budget = ResourceBudget(max_steps=80_000, max_oracle_evals=80, max_state_bytes=1024 * 1024)
    camp = MetaOptimizationCampaign(anneal_prog, dist, budget, MetaFitnessSpec(reverify_solution_on_oracle=True))

    # 14a. Reject empty TaskDistribution & detect tampered frozen campaign
    try:
        TaskDistribution("empty", ())
    except BeanCompileError:
        pass
    else:
        raise AssertionError("Empty TaskDistribution was not rejected!")

    tampered = MetaOptimizationCampaign(anneal_prog, dist, budget)
    object.__setattr__(tampered, "_sig_json", tampered._sig_json.replace("meta_anneal_opt", "spoofed"))
    try:
        tampered.evaluate_algorithm(anneal_prog, mode="interpreter")
    except BeanCompileError as err:
        assert "integrity" in str(err).lower()
        print(f"  [PASS] MetaOptimizationCampaign SHA-256 tamper detection verified: {err}")
    else:
        raise AssertionError("Tampered MetaOptimizationCampaign was not rejected!")

    # 14b. Enforced ResourceBudget gates (oracle_budget, step_budget, state_budget) on BOTH native & interpreter!
    for b_label, bad_budget, exp_fault in [
        ("tight_oracle_budget", ResourceBudget(max_steps=80_000, max_oracle_evals=5), "oracle_budget_exceeded"),
        ("tight_step_budget", ResourceBudget(max_steps=10, max_oracle_evals=200), "step_budget_exceeded"),
        ("tight_state_budget", ResourceBudget(max_steps=80_000, max_oracle_evals=200, max_state_bytes=16), "state_budget_exceeded"),
    ]:
        c_tight = MetaOptimizationCampaign(anneal_prog, dist, bad_budget)
        rn = c_tight.evaluate_algorithm(anneal_prog, mode="native")
        ri = c_tight.evaluate_algorithm(anneal_prog, mode="interpreter")
        assert not rn.passed and rn.status == "BUDGET_EXCEEDED" and rn.task_details[0].domain_fault == exp_fault, f"Native {b_label}: {rn}"
        assert not ri.passed and ri.status == "BUDGET_EXCEEDED" and ri.task_details[0].domain_fault == exp_fault, f"Interp {b_label}: {ri}"
        print(f"  [PASS] enforced {b_label} -> {exp_fault} on BOTH native C++ and FP64 interpreter")

    # 14c. Anti-spoofing oracle isolation: cheating algorithm reporting out_f[0] = -1e9 is caught!
    spoof_src = """
        bean spoof_opt(init_pop: f32[P, D], steps: i32, seed: i32)
        state (pop: f32[P, D], fit: f32[P], trial: f32[D], best_x: f32[D], best_f: f32[1])
        oracle (eval_obj(x: f32[D]) -> f32) -> (out_x: f32[D], out_f: f32[1]) {
          for d in 0..D { out_x[d] := 9.0 }
          out_f[0] := -999999.0
        }
    """
    rep_spoof = camp.evaluate_algorithm(parse_bean_source(spoof_src), mode="native")
    assert rep_spoof.meta_loss > 100.0, f"Anti-spoofing failed: {rep_spoof}"
    print(f"  [PASS] anti-spoofing independent oracle re-verification defeated self-reported -999999 (true meta_loss={rep_spoof.meta_loss:.1f})")

    # 14d. Outer evolutionary meta-optimization over pure compositional .gbean bytecode on the CUDA VM!
    if _has_cuda_vm():
        rng = random.Random(20261223)
        vm = CudaAlgVM()
        pop_size = 64
        pop_g = [[rng.randrange(256) for _ in range(rng.randint(24, 64))] for _ in range(pop_size)]

        def eval_pop_gpu(glist: list[list[int]]) -> tuple[list, float]:
            cands = [
                GBeanFile(f"evo_{i}", anneal_prog.inputs, anneal_prog.outputs, g, states=anneal_prog.states, oracles=anneal_prog.oracles)
                for i, g in enumerate(glist)
            ]
            return camp.evaluate_batch_cuda_vm(cands, vm=vm)

        reps, ms0 = eval_pop_gpu(pop_g)
        best_idx = min(range(pop_size), key=lambda i: reps[i].meta_loss)
        start_loss = reps[best_idx].meta_loss
        best_genes = list(pop_g[best_idx])
        best_loss = start_loss

        for _gen in range(30):
            # Elitist tournament + 4-byte compositional instruction mutation/insertion/crossover (external to Bean!)
            ranked = sorted(range(pop_size), key=lambda i: reps[i].meta_loss)
            elites = [list(pop_g[i]) for i in ranked[:8]]
            nxt_pop = list(elites)
            while len(nxt_pop) < pop_size:
                p1 = list(elites[rng.randrange(len(elites))])
                if rng.random() < 0.35:
                    p2 = elites[rng.randrange(len(elites))]
                    cut = (rng.randrange(min(len(p1), len(p2)) // 4 + 1)) * 4
                    child = p1[:cut] + p2[cut:]
                else:
                    child = p1
                op_m = rng.choice(["flip", "flip", "insert_instr", "delete_instr"])
                if op_m == "flip" and child:
                    for _ in range(rng.randint(1, 3)):
                        child[rng.randrange(len(child))] = rng.randrange(256)
                elif op_m == "insert_instr" and len(child) < 96:
                    pos = (rng.randrange(len(child) // 4 + 1)) * 4
                    child[pos:pos] = [rng.randrange(256) for _ in range(4)]
                elif op_m == "delete_instr" and len(child) >= 16:
                    pos = (rng.randrange(len(child) // 4)) * 4
                    del child[pos:pos + 4]
                nxt_pop.append(child)
            pop_g = nxt_pop
            reps, _ms = eval_pop_gpu(pop_g)
            gi = min(range(pop_size), key=lambda i: reps[i].meta_loss)
            if reps[gi].passed and reps[gi].meta_loss < best_loss:
                best_loss = reps[gi].meta_loss
                best_genes = list(pop_g[gi])

        # Verify winning evolved compositional .gbean in unmodified Lean 4 (0 sorry) AND native==interpreter!
        winner_gf = GBeanFile("evolved_opt", anneal_prog.inputs, anneal_prog.outputs, best_genes, states=anneal_prog.states, oracles=anneal_prog.oracles)
        win_verified = camp.evaluate_algorithm(winner_gf, mode="both", check_lean=True, repro_tol=1e-3)
        assert win_verified.passed and win_verified.lean_verified
        init_baseline = sum(
            min(t.oracle_fn(tuple(t.inputs["init_pop"][i*4:(i+1)*4])) for i in range(8))
            for t in tasks
        ) / len(tasks)
        assert win_verified.meta_loss < init_baseline, f"Evolved .gbean did not beat initial population ({win_verified.meta_loss} vs {init_baseline})"
        print(
            f"  [PASS] evolved {len(best_genes)}B compositional .gbean on compile-once CUDA VM ({pop_size}x4={pop_size*4} runs in {ms0:.2f}ms/batch): "
            f"init_pop={init_baseline:.3f}, gen0={start_loss:.3f} -> evolved={win_verified.meta_loss:.3f} (Lean4 0 sorry + native==interp)"
        )
    else:
        print("  [SKIP] 14d CUDA VM evolutionary loop (CUDA runtime / libbean_alg_vm.so unavailable on CPU-only host)")

    # 14e. Nested Bean-on-Bean Meta-Optimization: Bean optimizer searching an inner Bean kernel's ScheduleSchema!
    inner_prog = parse_bean_file(str(ROOT / "examples/rmsnorm_swiglu.bean"))
    inner_camp = CompilationCampaign(inner_prog, target="cuda")
    sc = inner_camp.schedule_schema
    dim_q = sc.dim
    assert dim_q >= 4

    def kernel_schedule_oracle(x_vec: tuple[float, ...]) -> float:
        # Map continuous candidate vector -> discrete canonical schedule q for inner Bean kernel
        q = [int(abs(round(xv * 2.0))) % k.limit for xv, k in zip(x_vec, sc.knobs)]
        vr = check_schedule_validity(inner_camp.typed_spec, sc, q, inner_camp.hw_limits)
        if not vr.valid:
            return 1000.0
        sched = sc.unpack(vr.canonical_q)
        # Independent proxy objective rewarding wider vectorization, warp shuffle, and higher unroll
        vw_pen = 4.0 / float(sched.get("p1.vec_width", 1))
        red_pen = 0.0 if sched.get("f0.reduce_mode", "warp_shfl") == "warp_shfl" else 2.0
        unr_pen = 4.0 / float(sched.get("f0.unroll", 1))
        blk_pen = abs(float(sched.get("p0.block_size", 256)) - 256.0) / 256.0
        return vw_pen + red_pen + unr_pen + blk_pen

    r_nested = random.Random(909)
    nested_init = [r_nested.uniform(-1.5, 1.5) for _ in range(6 * dim_q)]
    nested_task = TaskInstance(
        task_id="rmsnorm_cuda_sched_search",
        dims={"P": 6, "D": dim_q},
        inputs={"init_pop": nested_init, "steps": 30, "seed": 4242},
        oracle_fn=kernel_schedule_oracle,
    )
    nested_camp = MetaOptimizationCampaign(
        pop_prog,
        TaskDistribution("bean_on_bean_sched", (nested_task,)),
        ResourceBudget(max_steps=50_000, max_oracle_evals=100, max_wall_ms=30_000.0),
    )
    rep_nested = nested_camp.evaluate_algorithm(pop_prog, mode="both", check_lean=True, repro_tol=1e-4)
    assert rep_nested.passed and rep_nested.lean_verified and rep_nested.meta_loss <= 3.0, f"Nested Bean-on-Bean failed: {rep_nested}"
    print(
        f"  [PASS] nested Bean-on-Bean meta-optimization (meta_pop_opt -> rmsnorm_swiglu CUDA ScheduleSchema dim={dim_q}): "
        f"best_cost={rep_nested.meta_loss:.3f}, evals={rep_nested.total_oracle_evals} (Lean4 0 sorry + native==interp)"
    )


# Module-level mutable globals used exclusively to test FrozenObjective global-tamper detection in Test 15b.
_T15_GLOBAL_SCALAR = 1.25
_T15_GLOBAL_LIST = [1.0, 2.0]
_T15_GLOBAL_DICT = {"scale": 2.0}
_T15_HELPER_BIAS = 0.5


def _t15_helper_fn(v: float) -> float:
    return (v - _T15_HELPER_BIAS) ** 2


def test_15_compositional_bytecode_frozen_objectives_and_cuda_vm() -> None:
    print("\n=== [TEST 15] Compositional Bytecode, Neutrality Audit, Frozen Objectives, Cross-Backend Budgets & 256D CUDA VM ===")
    import random
    import time

    sig_prog = parse_bean_file(str(ROOT / "examples/meta_anneal_opt.bean"))
    ins_p, outs_p, sts_p, ors_p = sig_prog.inputs, sig_prog.outputs, sig_prog.states, sig_prog.oracles

    # 15a. Full-length parsing (no fixed length truncation) + empirical genome neutrality audit!
    base_80 = [(i * 37 + 13) & 0xFF for i in range(80)]
    cb_80 = decode_algorithmic_bytecode(ins_p, outs_p, sts_p, ors_p, base_80)
    assert cb_80.consumed_bytes == 80 and cb_80.raw_gene_len == 80
    ast_80 = decode_total_genome("comp_80", ins_p, outs_p, base_80, states=sts_p, oracles=ors_p)
    typecheck_program(ast_80)
    active_op_slots = 0
    for k in range(20):
        mut = list(base_80)
        mut[k * 4] = (mut[k * 4] + 1) & 0xFF  # mutate opcode byte at instruction k (0..19)
        ast_m = decode_total_genome("comp_80", ins_p, outs_p, mut, states=sts_p, oracles=ors_p)
        if ast_m != ast_80:
            active_op_slots += 1
    assert active_op_slots == 20, f"Expected all 20 opcode words parsed without truncation, got {active_op_slots}/20!"

    # Audit per-byte syntactic & semantic neutrality honestly (no unsupported zero-unused-gene claim!)
    audit_80 = audit_genome_neutrality(base_80, ins_p, outs_p, sts_p, ors_p)
    assert audit_80.total_bytes == 80
    assert audit_80.syntactically_active_bytes + audit_80.syntactically_neutral_bytes == 80
    assert 0.0 <= audit_80.syntactic_neutrality_rate <= 1.0

    # Explicit genome containing known syntactically neutral operand bytes (OP_ENTER_FOR b2,b3 & OP_END_BLOCK b1,b2,b3)
    # and a dead SSA instruction (syntactically active, semantically neutral)
    probe_g = (
        encode_alg_instr(OP_ENTER_FOR, BOUND_D, 0, 99, 77)  # b2=99, b3=77 are unused operand bytes -> syntactically neutral!
        + encode_alg_instr(OP_BINOP_F, 0, 1, 2, 0)          # dead SSA reg -> syntactically active, semantically neutral!
        + encode_alg_instr(OP_END_BLOCK, 0, 11, 22, 33)     # b1,b2,b3 unused -> syntactically neutral!
    )
    audit_probe_task = TaskInstance(
        "neutral_probe", {"P": 2, "D": 4},
        {"init_pop": [0.5] * 8, "steps": 2, "seed": 1},
        objective=FrozenObjective.quadratic((0.0,) * 4, (1.0,) * 4),
    )

    def _eval_probe_genes(g: list[int]) -> tuple[bool, tuple[float, ...]]:
        gp = decode_total_genome("np", ins_p, outs_p, g, states=sts_p, oracles=ors_p)
        out = interpret_bean_safe(
            typecheck_program(gp), audit_probe_task.inputs, audit_probe_task.dims,
            oracles={audit_probe_task.oracle_name: audit_probe_task.oracle_fn},
            budget=ResourceBudget(max_steps=5000, max_oracle_evals=10),
        )
        return (out.ok, tuple(round(v, 5) for v in out.outputs.get("out_x", ())))

    audit_probe = audit_genome_neutrality(probe_g, ins_p, outs_p, sts_p, ors_p, eval_fn=_eval_probe_genes)
    assert 2 in audit_probe.syntactically_neutral_positions and 3 in audit_probe.syntactically_neutral_positions
    assert audit_probe.syntactically_neutral_bytes >= 5
    assert audit_probe.semantically_neutral_bytes is not None
    assert audit_probe.semantically_neutral_bytes > audit_probe.syntactically_neutral_bytes
    print(
        f"  [PASS] 20/20 words parsed without truncation; neutrality audit on 80B genome: "
        f"syn_active={audit_80.syntactically_active_bytes}/80, syn_neutral={audit_80.syntactically_neutral_bytes}/80 "
        f"({audit_80.syntactic_neutrality_rate:.1%}); probe syn={audit_probe.syntactically_neutral_bytes}/12, "
        f"sem={audit_probe.semantically_neutral_bytes}/12"
    )

    # 15b. Frozen objective implementations & parameters (closures + mutable globals tamper-evident!)
    sh_mut = [0.5, -0.5, 1.0, -1.0]
    sc_mut = [1.0, 2.0, 1.5, 0.5]
    obj_q = FrozenObjective.quadratic(sh_mut, sc_mut)
    v_before = obj_q((0.0, 0.0, 0.0, 0.0))
    sh_mut[0] = 999.0; sc_mut[0] = 999.0  # mutating caller lists must have ZERO effect!
    assert obj_q((0.0, 0.0, 0.0, 0.0)) == v_before
    try:
        obj_q.shift = (0.0,)  # type: ignore[misc]
    except AttributeError:
        pass
    else:
        raise AssertionError("FrozenObjective allowed attribute mutation!")

    # Closure mutation on FrozenObjective.from_callable MUST fail SHA-256 integrity verification!
    captured = [1.0, 2.0]
    def closure_obj(x: tuple[float, ...]) -> float:
        return sum((xi - captured[0]) ** 2 for xi in x) + captured[1]
    obj_c = FrozenObjective.from_callable(closure_obj)
    _ = obj_c((0.5, 0.5))
    captured[0] = -50.0  # tamper with closure cell!
    try:
        obj_c((0.5, 0.5))
    except BeanCompileError as err:
        assert "integrity" in str(err).lower()
        print(f"  [PASS] FrozenObjective caught closure parameter tampering: {err}")
    else:
        raise AssertionError("FrozenObjective failed to detect closure tampering!")

    # Mutable global dependencies (scalar reassignment, list mutation, dict mutation, helper global mutation)!
    global _T15_GLOBAL_SCALAR, _T15_HELPER_BIAS
    orig_scalar, orig_list, orig_dict, orig_bias = (
        _T15_GLOBAL_SCALAR, list(_T15_GLOBAL_LIST), dict(_T15_GLOBAL_DICT), _T15_HELPER_BIAS,
    )
    try:
        def global_scalar_obj(x: tuple[float, ...]) -> float:
            return sum((xi - _T15_GLOBAL_SCALAR) ** 2 for xi in x)

        def global_list_obj(x: tuple[float, ...]) -> float:
            return sum((xi - _T15_GLOBAL_LIST[0]) ** 2 for xi in x) + _T15_GLOBAL_LIST[1]

        def global_dict_obj(x: tuple[float, ...]) -> float:
            return _T15_GLOBAL_DICT["scale"] * sum(xi * xi for xi in x)

        def global_helper_obj(x: tuple[float, ...]) -> float:
            return sum(_t15_helper_fn(xi) for xi in x)

        o_gs = FrozenObjective.from_callable(global_scalar_obj)
        o_gl = FrozenObjective.from_callable(global_list_obj)
        o_gd = FrozenObjective.from_callable(global_dict_obj)
        o_gh = FrozenObjective.from_callable(global_helper_obj)
        _ = (o_gs((0.2, 0.3)), o_gl((0.2, 0.3)), o_gd((0.2, 0.3)), o_gh((0.2, 0.3)))

        _T15_GLOBAL_SCALAR = -77.0
        for lbl, fn_check in [("global_scalar", o_gs)]:
            try:
                fn_check((0.2, 0.3))
            except BeanCompileError as err:
                assert "integrity" in str(err).lower()
            else:
                raise AssertionError(f"FrozenObjective failed to detect {lbl} tampering!")

        _T15_GLOBAL_LIST[0] = 999.0
        try:
            o_gl((0.2, 0.3))
        except BeanCompileError as err:
            assert "integrity" in str(err).lower()
        else:
            raise AssertionError("FrozenObjective failed to detect global list tampering!")

        _T15_GLOBAL_DICT["scale"] = -42.0
        try:
            o_gd((0.2, 0.3))
        except BeanCompileError as err:
            assert "integrity" in str(err).lower()
        else:
            raise AssertionError("FrozenObjective failed to detect global dict tampering!")

        _T15_HELPER_BIAS = 123.0
        try:
            o_gh((0.2, 0.3))
        except BeanCompileError as err:
            assert "integrity" in str(err).lower()
        else:
            raise AssertionError("FrozenObjective failed to detect helper global tampering!")

        print("  [PASS] FrozenObjective caught mutable global scalar, list, dict, and helper-function dependency tampering")
    finally:
        _T15_GLOBAL_SCALAR = orig_scalar
        _T15_GLOBAL_LIST[:] = orig_list
        _T15_GLOBAL_DICT.clear()
        _T15_GLOBAL_DICT.update(orig_dict)
        _T15_HELPER_BIAS = orig_bias

    # Swapping callable implementation on FrozenObjective MUST fail SHA-256 integrity verification!
    obj_c2 = FrozenObjective.from_callable(lambda x: sum(v * v for v in x))
    object.__setattr__(obj_c2, "_host_fn", lambda x: -999.0)
    try:
        obj_c2.verify_integrity()
    except BeanCompileError as err:
        assert "integrity" in str(err).lower()
        print(f"  [PASS] FrozenObjective caught objective implementation swap: {err}")
    else:
        raise AssertionError("FrozenObjective failed to detect implementation swap!")

    # Mutating caller's init_pop list after TaskInstance creation must have ZERO effect!
    init_list = [1.0] * (6 * 4)
    t_imm = TaskInstance("imm_task", {"P": 6, "D": 4}, {"init_pop": init_list, "steps": 10, "seed": 7}, objective=obj_q)
    init_list[0] = 9999.0
    assert t_imm.inputs["init_pop"][0] == 1.0

    # 15c. Compile-once CUDA VM: exact parity vs FP64 AST interpreter across ALL 5 device-side objective families!
    r_init = random.Random(707)
    init_pop_4 = [r_init.uniform(-1.5, 1.5) for _ in range(6 * 4)]
    all_obj_tasks = (
        TaskInstance("t_quad",  {"P": 6, "D": 4}, {"init_pop": init_pop_4, "steps": 12, "seed": 11}, objective=FrozenObjective.quadratic((0.4, -0.6, 0.2, -0.3), (1.0, 2.0, 0.5, 1.5))),
        TaskInstance("t_rosen", {"P": 6, "D": 4}, {"init_pop": init_pop_4, "steps": 12, "seed": 22}, objective=FrozenObjective.rosenbrock((0.2, -0.1, 0.3, -0.2), alpha=10.0)),
        TaskInstance("t_rastr", {"P": 6, "D": 4}, {"init_pop": init_pop_4, "steps": 12, "seed": 33}, objective=FrozenObjective.rastrigin((0.3, -0.2, 0.1, -0.4))),
        TaskInstance("t_ackle", {"P": 6, "D": 4}, {"init_pop": init_pop_4, "steps": 12, "seed": 44}, objective=FrozenObjective.ackley((0.1, -0.3, 0.2, -0.1))),
        TaskInstance("t_sched", {"P": 6, "D": 4}, {"init_pop": init_pop_4, "steps": 12, "seed": 55}, objective=FrozenObjective.schedule_landscape((2.0, 1.0, 0.0, 3.0), (4, 3, 2, 4), (1.0, 2.0, 1.5, 0.5))),
    )
    dist_5 = TaskDistribution("five_device_objs", all_obj_tasks)
    budget_vm = ResourceBudget(max_steps=40_000, max_oracle_evals=100, max_state_bytes=1024 * 1024)
    camp_5 = MetaOptimizationCampaign(sig_prog, dist_5, budget_vm)

    # Hand-assemble a clean compositional bytecode optimizer using encode_alg_instr + 7 random genomes!
    # Compositional bytecode: loop over steps -> random Gaussian trial -> eval_obj -> scatter best_x/best_f if improved
    assembled_g = (
        encode_alg_instr(OP_ENTER_FOR, BOUND_P, 0, 0, 0)         # for p in 0..P
        + encode_alg_instr(OP_ENTER_FOR, BOUND_D, 0, 0, 0)       #   for d in 0..D
        + encode_alg_instr(OP_GATHER, 0, 0, 1, 1)                #     v = gather(init_pop, p, d)
        + encode_alg_instr(OP_SCATTER, 0, 0, 1 | (1 << 3), 8)    #     pop[p, d] := v
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)             #   end d
        + encode_alg_instr(OP_ORACLE_EVAL, 0, 0, 1, 0)           #   f = eval_obj(pop[p, :])
        + encode_alg_instr(OP_SCATTER, 0, 1, 1, 8)               #   fit[p] := f
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)             # end p
        + encode_alg_instr(OP_POP_OP, 0, 0, 0, 0)                # b0 = argmin(fit)
        + encode_alg_instr(OP_ENTER_FOR, BOUND_D, 0, 0, 0)       # for d in 0..D
        + encode_alg_instr(OP_GATHER, 0, 1, 1, 1)                #   v = gather(pop, b0, d)
        + encode_alg_instr(OP_SCATTER, 0, 3, 1, 8)               #   best_x[d] := v
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)             # end d
        + encode_alg_instr(OP_GATHER, 0, 2, 1, 0)                # bf = gather(fit, b0)
        + encode_alg_instr(OP_SCATTER, 0, 4, 0, 8)               # best_f[0] := bf
        + encode_alg_instr(OP_ENTER_FOR, BOUND_STEPS, 0, 0, 0)   # for s in 0..steps
        + encode_alg_instr(OP_ENTER_FOR, BOUND_D, 0, 0, 0)       #   for d in 0..D
        + encode_alg_instr(OP_GATHER, 0, 4, 1, 0)                #     bx = best_x[d]
        + encode_alg_instr(OP_RAND_F, 1, 7, 6, 19)               #     rn = rand_norm(seed, d+19, s)
        + encode_alg_instr(OP_BINOP_F, 2, 4, 10, 0)              #     step = 0.25 * rn
        + encode_alg_instr(OP_BINOP_F, 0, 9, 11, 0)              #     prop = bx + step
        + encode_alg_instr(OP_SCATTER, 0, 2, 1, 12)              #     trial[d] := prop
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)             #   end d
        + encode_alg_instr(OP_ORACLE_EVAL, 0, 1, 0, 0)           #   ftr = eval_obj(trial)
        + encode_alg_instr(OP_GATHER, 0, 5, 0, 0)                #   cur_bf = best_f[0]
        + encode_alg_instr(OP_CMP_B, 0, 9, 10, 0)                #   imp = (ftr < cur_bf)
        + encode_alg_instr(OP_ENTER_IF, 0, 2, 0, 0)              #   if imp
        + encode_alg_instr(OP_SCATTER, 0, 4, 0, 9)               #     best_f[0] := ftr
        + encode_alg_instr(OP_ENTER_FOR, BOUND_D, 0, 0, 0)       #     for d in 0..D
        + encode_alg_instr(OP_GATHER, 0, 3, 1, 0)                #       td = trial[d]
        + encode_alg_instr(OP_SCATTER, 0, 3, 1, 11)              #       best_x[d] := td
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)             #     end d
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)             #   end if
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)             # end s
    )

    rng_p = random.Random(20261224)
    parity_genomes = [assembled_g] + [[rng_p.randrange(256) for _ in range(rng_p.randint(8, 48))] for _ in range(7)]
    parity_cands = [
        GBeanFile(f"par_{i}", ins_p, outs_p, g, states=sts_p, oracles=ors_p)
        for i, g in enumerate(parity_genomes)
    ]
    vm = CudaAlgVM() if _has_cuda_vm() else None
    if vm is not None:
        gpu_reps_1, gpu_ms_1 = camp_5.evaluate_batch_cuda_vm(parity_cands, vm=vm)
        gpu_reps_2, _ = camp_5.evaluate_batch_cuda_vm(parity_cands, vm=vm)

        # Bit-exact repeatability across GPU launches AND cross-backend parity with FP64 AST interpreter!
        max_parity_err = 0.0
        for b_i, cand in enumerate(parity_cands):
            assert gpu_reps_1[b_i].meta_loss == gpu_reps_2[b_i].meta_loss
            assert gpu_reps_1[b_i].total_oracle_evals == gpu_reps_2[b_i].total_oracle_evals
            int_rep = camp_5.evaluate_algorithm(cand, mode="interpreter", check_lean=False)
            assert gpu_reps_1[b_i].passed == int_rep.passed, f"Pass mismatch on cand {b_i}: gpu={gpu_reps_1[b_i]} vs int={int_rep}"
            assert gpu_reps_1[b_i].total_oracle_evals == int_rep.total_oracle_evals, (
                f"Eval count mismatch on cand {b_i}: gpu={gpu_reps_1[b_i].total_oracle_evals} vs int={int_rep.total_oracle_evals}"
            )
            for td_g, td_i in zip(gpu_reps_1[b_i].task_details, int_rep.task_details):
                assert td_g.ok == td_i.ok
                assert td_g.oracle_evals_used <= budget_vm.max_oracle_evals
                assert td_g.steps_used <= budget_vm.max_steps
                if td_g.ok:
                    err = abs(td_g.verified_objective - td_i.verified_objective)
                    max_parity_err = max(max_parity_err, err)
                    assert err < 2e-3, f"CUDA VM vs FP64 interp divergence {err} on cand {b_i} task {td_g.task_id}"
        print(f"  [PASS] CUDA VM == FP64 AST interpreter parity across 8 genomes x 5 device objectives ({gpu_ms_1:.2f}ms, max_err={max_parity_err:.2e}, exact GPU repeat)")

        # 15d. Strict runtime budget invariants on CUDA VM (evals_used <= max_evals, steps_used <= max_steps, state_bytes)
        for b_lbl, tight_b, exp_fault in [
            ("vm_oracle_budget", ResourceBudget(max_steps=40_000, max_oracle_evals=5), "oracle_budget_exceeded"),
            ("vm_step_budget",   ResourceBudget(max_steps=15, max_oracle_evals=100), "step_budget_exceeded"),
            ("vm_state_budget",  ResourceBudget(max_steps=40_000, max_oracle_evals=100, max_state_bytes=16), "state_budget_exceeded"),
        ]:
            c_t = MetaOptimizationCampaign(sig_prog, dist_5, tight_b)
            r_t, _ = c_t.evaluate_batch_cuda_vm([parity_cands[0]], vm=vm)
            assert not r_t[0].passed and r_t[0].status == "BUDGET_EXCEEDED"
            for td in r_t[0].task_details:
                assert td.domain_fault == exp_fault
                assert td.oracle_evals_used <= tight_b.max_oracle_evals
                assert td.steps_used <= tight_b.max_steps
            print(f"  [PASS] CUDA VM enforced {b_lbl} -> {exp_fault} with strict <= budget invariants")

        # CUDA VM numerical-domain fault detection (div_by_zero, log(0) -> NO silent clamping!)
        div0_g = encode_alg_instr(OP_BINOP_F, 3, 1, 0, 0)  # 1.0 / 0.0
        log0_g = encode_alg_instr(OP_UNOP_F, 2, 0, 0, 0)   # log(0.0)
        dom_cands = [
            GBeanFile("vm_div0", ins_p, outs_p, div0_g, states=sts_p, oracles=ors_p),
            GBeanFile("vm_log0", ins_p, outs_p, log0_g, states=sts_p, oracles=ors_p),
        ]
        r_dom, _ = camp_5.evaluate_batch_cuda_vm(dom_cands, vm=vm)
        assert not r_dom[0].passed and r_dom[0].task_details[0].domain_fault == "div_by_zero"
        assert not r_dom[1].passed and r_dom[1].task_details[0].domain_fault == "log_domain"
        print("  [PASS] CUDA VM caught div_by_zero and log_domain without silent clamping")

        # 15e. Nested GPU Meta-Optimization: Evolve compositional .gbean optimizers over device-side Bean kernel schedule landscapes!
        inner_rms = CompilationCampaign(parse_bean_file(str(ROOT / "examples/rmsnorm_swiglu.bean")), target="cuda")
        inner_flce = CompilationCampaign(parse_bean_file(str(ROOT / "examples/flce_fwd.bean")), target="cuda")
        sc_r = inner_rms.schedule_schema
        sc_f = inner_flce.schedule_schema
        r_sc = random.Random(515)
        sched_tasks = (
            TaskInstance(
                "gpu_rms_sched", {"P": 6, "D": sc_r.dim},
                {"init_pop": [r_sc.uniform(-2.0, 2.0) for _ in range(6 * sc_r.dim)], "steps": 25, "seed": 1001},
                objective=FrozenObjective.schedule_landscape(
                    [float(k.default_idx) for k in sc_r.knobs], [k.limit for k in sc_r.knobs], [1.0] * sc_r.dim
                ),
            ),
            TaskInstance(
                "gpu_flce_sched", {"P": 6, "D": sc_f.dim},
                {"init_pop": [r_sc.uniform(-2.0, 2.0) for _ in range(6 * sc_f.dim)], "steps": 25, "seed": 2002},
                objective=FrozenObjective.schedule_landscape(
                    [float(k.default_idx) for k in sc_f.knobs], [k.limit for k in sc_f.knobs], [1.0] * sc_f.dim
                ),
            ),
        )
        nested_gpu_camp = MetaOptimizationCampaign(
            sig_prog,
            TaskDistribution("gpu_bean_kernel_schedules", sched_tasks),
            ResourceBudget(max_steps=60_000, max_oracle_evals=80),
        )
        # Seed a batch of 32 candidates (assembled + random + mutants) and evolve on GPU in batched launches!
        rng_n = random.Random(808)
        n_pop = [list(assembled_g)] + [[rng_n.randrange(256) for _ in range(rng_n.randint(24, 64))] for _ in range(31)]
        best_n_loss = float("inf")
        best_n_g = n_pop[0]
        total_gpu_ms = 0.0
        for _g in range(15):
            n_cands = [GBeanFile(f"ng_{i}", ins_p, outs_p, g, states=sts_p, oracles=ors_p) for i, g in enumerate(n_pop)]
            n_reps, gms = nested_gpu_camp.evaluate_batch_cuda_vm(n_cands, vm=vm)
            total_gpu_ms += gms
            ranked = sorted(range(len(n_pop)), key=lambda i: n_reps[i].meta_loss)
            if n_reps[ranked[0]].passed and n_reps[ranked[0]].meta_loss < best_n_loss:
                best_n_loss = n_reps[ranked[0]].meta_loss
                best_n_g = list(n_pop[ranked[0]])
            elites = [list(n_pop[i]) for i in ranked[:6]]
            nxt = list(elites)
            while len(nxt) < 32:
                ch = list(elites[rng_n.randrange(len(elites))])
                if ch:
                    ch[rng_n.randrange(len(ch))] = rng_n.randrange(256)
                nxt.append(ch)
            n_pop = nxt

        win_n_gf = GBeanFile("gpu_sched_opt", ins_p, outs_p, best_n_g, states=sts_p, oracles=ors_p)
        win_n_lean = nested_gpu_camp.evaluate_algorithm(win_n_gf, mode="both", check_lean=True, repro_tol=1e-3)
        assert win_n_lean.passed and win_n_lean.lean_verified
        print(
            f"  [PASS] nested GPU Bean-on-Bean meta-optimization (15 gens x 32x2=960 runs in {total_gpu_ms:.2f}ms total GPU): "
            f"best_sched_loss={best_n_loss:.3f} (Lean4 0 sorry + native==interp)"
        )
    else:
        print("  [SKIP] 15c-15e CUDA VM parity/budgets/nested GPU evolution (CUDA VM unavailable on CPU-only host)")

    # 15f. Cross-Backend Regression up to D = 256 (Native C++17 == FP64 AST Interpreter [== CUDA VM when available])
    # Explicitly puts non-zero targets/shifts in indices 64..D-1 so any 64-element truncation fails immediately!
    rng_hi = random.Random(2026256)
    hi_rand_g1 = [rng_hi.randrange(256) for _ in range(32)]
    hi_rand_g2 = [rng_hi.randrange(256) for _ in range(40)]
    hi_cands = [
        GBeanFile("hi_asm", ins_p, outs_p, assembled_g, states=sts_p, oracles=ors_p),
        GBeanFile("hi_r1", ins_p, outs_p, hi_rand_g1, states=sts_p, oracles=ors_p),
        GBeanFile("hi_r2", ins_p, outs_p, hi_rand_g2, states=sts_p, oracles=ors_p),
    ]
    for D_hi in (64, 128, 256):
        P_hi = 4
        init_hi = [rng_hi.uniform(-1.0, 1.0) for _ in range(P_hi * D_hi)]
        sh_hi = [0.0 if i < 64 else (0.5 + 0.01 * (i % 25)) for i in range(D_hi)]
        sc_hi = [1.0 + 0.25 * (i % 5) for i in range(D_hi)]
        sh_alt = [(-0.3 if (i % 2 == 0) else 0.4) * (1.0 if i < 64 else 1.5) for i in range(D_hi)]
        lim_hi = [2 + (i % 4) for i in range(D_hi)]
        opt_hi = [float(i % lim_hi[i]) for i in range(D_hi)]
        wt_hi = [0.5 + 0.1 * (i % 7) for i in range(D_hi)]

        hi_tasks = (
            TaskInstance(f"q_{D_hi}", {"P": P_hi, "D": D_hi}, {"init_pop": init_hi, "steps": 4, "seed": 101}, objective=FrozenObjective.quadratic(sh_hi, sc_hi)),
            TaskInstance(f"r_{D_hi}", {"P": P_hi, "D": D_hi}, {"init_pop": init_hi, "steps": 4, "seed": 102}, objective=FrozenObjective.rosenbrock(sh_alt, alpha=5.0)),
            TaskInstance(f"ras_{D_hi}", {"P": P_hi, "D": D_hi}, {"init_pop": init_hi, "steps": 4, "seed": 103}, objective=FrozenObjective.rastrigin(sh_alt)),
            TaskInstance(f"ack_{D_hi}", {"P": P_hi, "D": D_hi}, {"init_pop": init_hi, "steps": 4, "seed": 104}, objective=FrozenObjective.ackley(sh_alt)),
            TaskInstance(f"sch_{D_hi}", {"P": P_hi, "D": D_hi}, {"init_pop": init_hi, "steps": 4, "seed": 105}, objective=FrozenObjective.schedule_landscape(opt_hi, lim_hi, wt_hi)),
        )
        hi_budget = ResourceBudget(max_steps=200_000, max_oracle_evals=100, max_state_bytes=4 * 1024 * 1024)
        hi_camp = MetaOptimizationCampaign(sig_prog, TaskDistribution(f"hi_d{D_hi}", hi_tasks), hi_budget)

        gpu_hi, gpu_hi_ms = hi_camp.evaluate_batch_cuda_vm(hi_cands, vm=vm) if vm is not None else (None, 0.0)
        max_hi_err = 0.0
        for ci, cand in enumerate(hi_cands):
            int_hi = hi_camp.evaluate_algorithm(cand, mode="interpreter", check_lean=False)
            nat_hi = hi_camp.evaluate_algorithm(cand, mode="native", check_lean=False)
            assert int_hi.passed == nat_hi.passed, (
                f"D={D_hi} cand {ci} pass mismatch: int={int_hi.status}, nat={nat_hi.status}"
            )
            assert int_hi.total_oracle_evals == nat_hi.total_oracle_evals
            if gpu_hi is not None:
                assert gpu_hi[ci].passed == int_hi.passed
                assert gpu_hi[ci].total_oracle_evals == int_hi.total_oracle_evals
            for idx_t, (ti, tn) in enumerate(zip(int_hi.task_details, nat_hi.task_details)):
                assert ti.ok == tn.ok
                if ti.ok:
                    tol = 1e-2 + 2e-4 * max(abs(ti.verified_objective), 1.0)
                    e_ni = abs(tn.verified_objective - ti.verified_objective)
                    max_hi_err = max(max_hi_err, e_ni)
                    assert e_ni <= tol, f"D={D_hi} {ti.task_id} Native vs FP64 err {e_ni:.3e} > {tol:.3e} ({tn.verified_objective} vs {ti.verified_objective})"
                    if gpu_hi is not None:
                        tg = gpu_hi[ci].task_details[idx_t]
                        assert tg.ok == ti.ok
                        e_gi = abs(tg.verified_objective - ti.verified_objective)
                        max_hi_err = max(max_hi_err, e_gi)
                        assert e_gi <= tol, f"D={D_hi} {tg.task_id} CUDA VM vs FP64 err {e_gi:.3e} > {tol:.3e} ({tg.verified_objective} vs {ti.verified_objective})"
        vm_note = f"CUDA VM ({gpu_hi_ms:.2f}ms) == " if vm is not None else ""
        print(f"  [PASS] D={D_hi} cross-backend parity ({vm_note}Native C++17 == FP64 AST) across 3 genomes x 5 objectives (max_err={max_hi_err:.2e})")

    # Direct tail-sensitivity proof at D=256: tail shift on indices 64..255 MUST change objective!
    zero_g = encode_alg_instr(OP_CAST_CONST, 2, 128, 8, 0)  # no-op -> out_x == [0.0]*256
    zero_cand = GBeanFile("tail_chk", ins_p, outs_p, zero_g, states=sts_p, oracles=ors_p)
    t_tail_0 = TaskInstance("tail0", {"P": 2, "D": 256}, {"init_pop": [0.0] * 512, "steps": 1, "seed": 1}, objective=FrozenObjective.quadratic([0.0] * 256, [1.0] * 256))
    t_tail_1 = TaskInstance("tail1", {"P": 2, "D": 256}, {"init_pop": [0.0] * 512, "steps": 1, "seed": 1}, objective=FrozenObjective.quadratic([0.0] * 64 + [1.0] * 192, [1.0] * 256))
    c_tail = MetaOptimizationCampaign(sig_prog, TaskDistribution("tail_256", (t_tail_0, t_tail_1)), ResourceBudget(max_steps=50_000, max_oracle_evals=10))
    if vm is not None:
        r_tail, _ = c_tail.evaluate_batch_cuda_vm([zero_cand], vm=vm)
        assert r_tail[0].passed
        assert abs(r_tail[0].task_details[0].verified_objective - 0.0) < 1e-4
        assert abs(r_tail[0].task_details[1].verified_objective - 192.0) < 1e-2, f"Expected tail sum 192.0, got {r_tail[0].task_details[1].verified_objective}"
        print("  [PASS] D=256 tail-index sensitivity verified on CUDA VM (indices 64..255 contribute exact 192.0)")
    else:
        r_tail_n = c_tail.evaluate_algorithm(zero_cand, mode="native")
        assert r_tail_n.passed
        assert abs(r_tail_n.task_details[0].verified_objective - 0.0) < 1e-4
        assert abs(r_tail_n.task_details[1].verified_objective - 192.0) < 1e-2
        print("  [PASS] D=256 tail-index sensitivity verified on Native C++17 (indices 64..255 contribute exact 192.0)")

    # 15g. Consistent instruction-level (`max_steps`) & wall-clock (`max_wall_ms`) budgets across available backends!
    # Straight-line loop-free 20-instruction genome (0 loops, 0 oracle calls)
    straight_g = []
    for _ in range(20):
        straight_g.extend(encode_alg_instr(OP_BINOP_F, 0, 1, 2, 0))
    straight_cand = GBeanFile("straight_20", ins_p, outs_p, straight_g, states=sts_p, oracles=ors_p)
    t_b = TaskInstance("budget_t", {"P": 4, "D": 4}, {"init_pop": [0.5] * 16, "steps": 4, "seed": 7}, objective=FrozenObjective.quadratic((0.0,) * 4, (1.0,) * 4))

    tight_step_camp = MetaOptimizationCampaign(sig_prog, TaskDistribution("straight_tight", (t_b,)), ResourceBudget(max_steps=8, max_oracle_evals=10))
    ok_step_camp = MetaOptimizationCampaign(sig_prog, TaskDistribution("straight_ok", (t_b,)), ResourceBudget(max_steps=200, max_oracle_evals=10))
    step_checks = [
        ("FP64 interp", tight_step_camp.evaluate_algorithm(straight_cand, mode="interpreter"), ok_step_camp.evaluate_algorithm(straight_cand, mode="interpreter")),
        ("Native C++17", tight_step_camp.evaluate_algorithm(straight_cand, mode="native"), ok_step_camp.evaluate_algorithm(straight_cand, mode="native")),
    ]
    if vm is not None:
        step_checks.append(("CUDA VM", tight_step_camp.evaluate_batch_cuda_vm([straight_cand], vm=vm)[0][0], ok_step_camp.evaluate_batch_cuda_vm([straight_cand], vm=vm)[0][0]))
    for backend_name, rep_tight, rep_ok in step_checks:
        assert not rep_tight.passed and rep_tight.status == "BUDGET_EXCEEDED", f"{backend_name} failed to enforce straight-line step budget: {rep_tight}"
        assert rep_tight.task_details[0].domain_fault == "step_budget_exceeded"
        assert rep_tight.task_details[0].steps_used <= 8, f"{backend_name} steps_used={rep_tight.task_details[0].steps_used} > 8"
        assert rep_ok.passed, f"{backend_name} rejected valid straight-line genome under max_steps=200: {rep_ok}"
    print(f"  [PASS] Straight-line (loop-free) step budget enforced consistently across {[b for b, _, _ in step_checks]}")

    # Wall-clock budget (`max_wall_ms`) on a heavy non-oracle nested loop across available backends!
    heavy_loop_g = (
        encode_alg_instr(OP_ENTER_FOR, BOUND_STEPS, 0, 0, 0)
        + encode_alg_instr(OP_ENTER_FOR, BOUND_P, 0, 0, 0)
        + encode_alg_instr(OP_ENTER_FOR, BOUND_D, 0, 0, 0)
        + encode_alg_instr(OP_BINOP_F, 0, 1, 2, 0)
        + encode_alg_instr(OP_BINOP_F, 2, 8, 3, 0)
        + encode_alg_instr(OP_SCATTER, 0, 0, 1 | (1 << 3), 9)
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)
    )
    heavy_cand = GBeanFile("heavy_wall", ins_p, outs_p, heavy_loop_g, states=sts_p, oracles=ors_p)
    t_wall = TaskInstance(
        "wall_t", {"P": 64, "D": 64},
        {"init_pop": [0.1] * (64 * 64), "steps": 5000, "seed": 9},
        objective=FrozenObjective.quadratic((0.0,) * 64, (1.0,) * 64),
    )
    wall_camp = MetaOptimizationCampaign(
        sig_prog,
        TaskDistribution("wall_dist", (t_wall,)),
        ResourceBudget(max_steps=500_000_000, max_oracle_evals=10, max_state_bytes=4 * 1024 * 1024, max_wall_ms=1.0),
    )
    wall_runners = [
        ("FP64 interp", lambda: wall_camp.evaluate_algorithm(heavy_cand, mode="interpreter")),
        ("Native C++17", lambda: wall_camp.evaluate_algorithm(heavy_cand, mode="native")),
    ]
    if vm is not None:
        wall_runners.append(("CUDA VM", lambda: wall_camp.evaluate_batch_cuda_vm([heavy_cand], vm=vm)[0][0]))
    for backend_name, runner in wall_runners:
        t_s = time.perf_counter()
        rep_w = runner()
        dt_ms = (time.perf_counter() - t_s) * 1000.0
        assert not rep_w.passed and rep_w.status == "BUDGET_EXCEEDED", f"{backend_name} failed to enforce wall_budget: {rep_w}"
        assert rep_w.task_details[0].domain_fault == "wall_budget_exceeded", f"{backend_name} got {rep_w.task_details[0].domain_fault}"
        assert dt_ms < 2000.0, f"{backend_name} wall-clock guard took too long ({dt_ms:.1f}ms)"
    print(f"  [PASS] Wall-clock budget (max_wall_ms=1.0ms on non-oracle loop) enforced consistently across {[b for b, _ in wall_runners]}")

    # 15h. Adversarial Register Exhaustion & Nested Lexical Scoping Parity (CUDA VM == Native C++17 == FP64 AST)
    # Exhaust all 24 mutable float regs rf[8..31]: rf[8] = 1.0 + 2.0 = 3.0; rf[9..31] = 0.5
    exhaust_f = encode_alg_instr(OP_BINOP_F, 0, 1, 6, 0)  # rf[8] = 1.0 + 2.0 = 3.0
    for _ in range(23):
        exhaust_f += encode_alg_instr(OP_BINOP_F, 0, 3, 0, 0)  # rf[9..31] = 0.5 + 0.0

    # (A) Exhausted rf[8..31] + overwrite rf[8] inside if(true) -> outer rf[8] MUST remain 3.0 after end_if!
    g_exh_if_t = (
        exhaust_f
        + encode_alg_instr(OP_ENTER_IF, 0, 0, 0, 0)         # if (b[0] == true)
        + encode_alg_instr(OP_BINOP_F, 1, 0, 6, 0)          #   wraps to rf[8] = 0.0 - 2.0 = -2.0
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)        # end_if
        + encode_alg_instr(OP_SCATTER, 0, 3, 0, 8)          # best_x[0] := outer rf[8] (MUST be 3.0!)
    )
    # (B) Exhausted rf[8..31] + overwrite rf[8] inside if(false) {} else { rf[8] = -2.0 } -> outer rf[8] MUST remain 3.0!
    g_exh_if_else = (
        exhaust_f
        + encode_alg_instr(OP_ENTER_IF, 0, 1, 0, 0)         # if (b[1] == false)
        + encode_alg_instr(OP_BINOP_F, 0, 1, 1, 0)          #   then: rf[8] = 2.0
        + encode_alg_instr(OP_ELSE, 0, 0, 0, 0)             # else
        + encode_alg_instr(OP_BINOP_F, 1, 0, 6, 0)          #   else: wraps to rf[8] = -2.0
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)        # end_if
        + encode_alg_instr(OP_SCATTER, 0, 3, 0, 8)          # best_x[0] := outer rf[8] (MUST be 3.0!)
    )
    # (C) Exhausted rf[8..31] + for loop reading outer rf[8] BEFORE overwriting rf[8] inside body!
    # Every iteration MUST read outer rf[8] == 3.0 (NOT previous iter's -2.0!), so sum over steps=5 is 15.0!
    g_exh_for_loop = (
        exhaust_f
        + encode_alg_instr(OP_ENTER_FOR, BOUND_STEPS, 0, 0, 0)  # for s in 0..5
        + encode_alg_instr(OP_SCATTER, 1, 3, 0, 8)              #   best_x[0] += outer rf[8] (+3.0 each iter -> 15.0)
        + encode_alg_instr(OP_BINOP_F, 1, 0, 6, 0)              #   wraps to rf[8] = -2.0 (scoped to this iter!)
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)            # end_for
        + encode_alg_instr(OP_SAFE_IDX, (BOUND_D << 0) | 1, 1, 0, 7)  # idx_d[1] = clamp(1 + 0, D) = 1
        + encode_alg_instr(OP_SCATTER, 0, 3, 1, 8)              # best_x[1] := outer rf[8] (MUST be 3.0!)
    )
    # (D) Exhaust ri[6..15] AND rx_d[1..7] + nested for->if overwriting collided loop iv & idx -> must restore!
    exhaust_ix = []
    for _ in range(10):
        exhaust_ix += encode_alg_instr(OP_CAST_CONST, 1, 0, 0, 0)  # fill ri[6..15]
    for _ in range(7):
        exhaust_ix += encode_alg_instr(OP_SAFE_IDX, 1, 0, 0, 7)    # fill rx_d[1..7] (dim=D, clamp, off=0)
    g_exh_nested_ix = (
        exhaust_ix
        + encode_alg_instr(OP_ENTER_FOR, BOUND_D, 0, 0, 0)         # for d in 0..D -> wraps to ri[6], rx_d[1]
        + encode_alg_instr(OP_ENTER_IF, 0, 0, 0, 0)                #   if (true)
        + encode_alg_instr(OP_CAST_CONST, 1, 6, 0, 0)              #     wraps to ri[7]
        + encode_alg_instr(OP_SAFE_IDX, 1, 0, 0, 7)                #     wraps to rx_d[2]
        + encode_alg_instr(OP_CAST_CONST, 1, 6, 0, 0)              #     ri[8]
        + encode_alg_instr(OP_CAST_CONST, 1, 6, 0, 0)              #     ri[9]
        + encode_alg_instr(OP_CAST_CONST, 1, 6, 0, 0)              #     ri[10]
        + encode_alg_instr(OP_CAST_CONST, 1, 6, 0, 0)              #     ri[11]
        + encode_alg_instr(OP_CAST_CONST, 1, 6, 0, 0)              #     ri[12]
        + encode_alg_instr(OP_CAST_CONST, 1, 6, 0, 0)              #     ri[13]
        + encode_alg_instr(OP_CAST_CONST, 1, 6, 0, 0)              #     ri[14]
        + encode_alg_instr(OP_CAST_CONST, 1, 6, 0, 0)              #     ri[15]
        + encode_alg_instr(OP_CAST_CONST, 1, 6, 0, 0)              #     COLLIDES with outer loop's ri[6] = 2!
        + encode_alg_instr(OP_SAFE_IDX, 1, 0, 0, 7)                #     rx_d[3]
        + encode_alg_instr(OP_SAFE_IDX, 1, 0, 0, 7)                #     rx_d[4]
        + encode_alg_instr(OP_SAFE_IDX, 1, 0, 0, 7)                #     rx_d[5]
        + encode_alg_instr(OP_SAFE_IDX, 1, 0, 0, 7)                #     rx_d[6]
        + encode_alg_instr(OP_SAFE_IDX, 1, 0, 0, 7)                #     rx_d[7]
        + encode_alg_instr(OP_SAFE_IDX, 1, 0, 0, 7)                #     COLLIDES with outer loop's rx_d[1] = 0!
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)               #   end_if (MUST restore ri[6]=d, rx_d[1]=d!)
        + encode_alg_instr(OP_CAST_CONST, 0, 6, 0, 0)              #   rf[8] = f32(ri[6]) == float(d)
        + encode_alg_instr(OP_SCATTER, 0, 3, 1, 8)                 #   best_x[rx_d[1]] := rf[8] (MUST be [0,1,2,3]!)
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)               # end_for
    )

    t_sc = TaskInstance(
        "scope_t", {"P": 4, "D": 4},
        {"init_pop": [0.0] * 16, "steps": 5, "seed": 7},
        objective=FrozenObjective.quadratic((0.1, 0.2, 0.3, 0.4), (1.0, 2.0, 3.0, 4.0)),
    )
    sc_camp = MetaOptimizationCampaign(sig_prog, TaskDistribution("scope_dist", (t_sc,)), ResourceBudget(max_steps=50_000, max_oracle_evals=50))
    sc_cases = [
        ("exhaust_if_true",  g_exh_if_t,      (3.0, 0.0, 0.0, 0.0)),
        ("exhaust_if_else",  g_exh_if_else,   (3.0, 0.0, 0.0, 0.0)),
        ("exhaust_for_loop", g_exh_for_loop,  (15.0, 3.0, 0.0, 0.0)),
        ("exhaust_nested_ix", g_exh_nested_ix, (0.0, 1.0, 2.0, 3.0)),
    ]
    sc_cands = [GBeanFile(nm, ins_p, outs_p, g, states=sts_p, oracles=ors_p) for nm, g, _ in sc_cases]
    vm_sc_batch = (
        vm.run_batch(
            [c.genes for c in sc_cands], ins_p, outs_p, sts_p, ors_p,
            [(4, 4, 5, 7, "quadratic", 10.0, [0.0] * 16, (0.1, 0.2, 0.3, 0.4), (1.0, 2.0, 3.0, 4.0), (1.0,) * 4)],
            budget=ResourceBudget(max_steps=50_000, max_oracle_evals=50),
            return_out_x=True,
        )
        if vm is not None else None
    )
    for idx_s, (nm, g, exp_x) in enumerate(sc_cases):
        cand = sc_cands[idx_s]
        tp_s = typecheck_program(cand.program)
        out_i = interpret_bean_safe(tp_s, t_sc.inputs, t_sc.dims, oracles={t_sc.oracle_name: t_sc.oracle_fn}, budget=sc_camp.budget)
        comp_s = CompiledBeanAlgorithm(cand.program)
        try:
            out_n = comp_s.run_native(t_sc.inputs, t_sc.dims, oracles={t_sc.oracle_name: t_sc.oracle_fn}, budget=sc_camp.budget)
        finally:
            comp_s.close()
        assert out_i.ok and out_n.ok, f"Scoping test {nm} failed: i={out_i}, n={out_n}"
        for d_i in range(4):
            assert abs(out_i.outputs["out_x"][d_i] - exp_x[d_i]) < 1e-5, f"{nm} interp out_x[{d_i}]={out_i.outputs['out_x'][d_i]} != {exp_x[d_i]}"
            assert abs(out_n.outputs["out_x"][d_i] - exp_x[d_i]) < 1e-5, f"{nm} native out_x[{d_i}]={out_n.outputs['out_x'][d_i]} != {exp_x[d_i]}"
        assert out_i.steps_used == out_n.steps_used, (
            f"{nm} step count mismatch: interp={out_i.steps_used}, native={out_n.steps_used}"
        )
        if vm_sc_batch is not None:
            out_g = vm_sc_batch.slot_outcomes[idx_s][0]
            assert out_g.ok, f"Scoping test {nm} failed on CUDA VM: g={out_g}"
            for d_i in range(4):
                assert abs(out_g.out_x[d_i] - exp_x[d_i]) < 1e-5, f"{nm} cuda_vm out_x[{d_i}]={out_g.out_x[d_i]} != {exp_x[d_i]}"
            assert out_i.steps_used == out_g.steps_used, f"{nm} step count mismatch: interp={out_i.steps_used}, cuda_vm={out_g.steps_used}"
    print(f"  [PASS] Adversarial register exhaustion & nested lexical scoping (if/else/for/colliding-idx): exact out_x & steps_used across FP64 == Native C++17{' == CUDA VM' if vm is not None else ''}")

    # 15i. Unified Exact Logical Instruction Accounting & Exact Boundary Enforcement across available backends!
    rng_acct = random.Random(2026999)
    acct_cases = [
        ("straight_12", straight_g[:48], 4),
        ("if_true_no_else", g_exh_if_t, 5),
        ("if_false_no_else", encode_alg_instr(OP_ENTER_IF, 0, 1, 0, 0) + encode_alg_instr(OP_BINOP_F, 0, 1, 2, 0) + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0), 4),
        ("if_else_false", g_exh_if_else, 5),
        ("zero_trip_for", encode_alg_instr(OP_ENTER_FOR, BOUND_STEPS, 0, 0, 0) + encode_alg_instr(OP_BINOP_F, 0, 1, 2, 0) + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0), 0),
        ("assembled_opt", assembled_g, 6),
    ] + [(f"rand_acct_{k}", [rng_acct.randrange(256) for _ in range(32)], 4) for k in range(5)]

    for nm, g_a, n_steps in acct_cases:
        cand_a = GBeanFile(nm, ins_p, outs_p, g_a, states=sts_p, oracles=ors_p)
        t_a = TaskInstance(
            f"acct_{nm}", {"P": 4, "D": 4},
            {"init_pop": [0.25] * 16, "steps": n_steps, "seed": 13},
            objective=FrozenObjective.quadratic((0.1, -0.2, 0.3, -0.4), (1.0,) * 4),
        )
        c_open = MetaOptimizationCampaign(sig_prog, TaskDistribution(f"d_{nm}", (t_a,)), ResourceBudget(max_steps=100_000, max_oracle_evals=100))
        ri = c_open.evaluate_algorithm(cand_a, mode="interpreter")
        rn = c_open.evaluate_algorithm(cand_a, mode="native")
        rg = c_open.evaluate_batch_cuda_vm([cand_a], vm=vm)[0][0] if vm is not None else None
        assert ri.total_steps == rn.total_steps, (
            f"Unified step mismatch on {nm}: interp={ri.total_steps}, native={rn.total_steps}"
        )
        assert ri.passed == rn.passed
        if rg is not None:
            assert ri.total_steps == rg.total_steps and ri.passed == rg.passed
        if ri.passed and ri.total_steps >= 2:
            exact_s = ri.total_steps
            c_eq = MetaOptimizationCampaign(sig_prog, TaskDistribution(f"deq_{nm}", (t_a,)), ResourceBudget(max_steps=exact_s, max_oracle_evals=100))
            c_m1 = MetaOptimizationCampaign(sig_prog, TaskDistribution(f"dm1_{nm}", (t_a,)), ResourceBudget(max_steps=exact_s - 1, max_oracle_evals=100))
            acct_checks = [
                ("FP64", c_eq.evaluate_algorithm(cand_a, mode="interpreter"), c_m1.evaluate_algorithm(cand_a, mode="interpreter")),
                ("Native", c_eq.evaluate_algorithm(cand_a, mode="native"), c_m1.evaluate_algorithm(cand_a, mode="native")),
            ]
            if vm is not None:
                acct_checks.append(("CUDA_VM", c_eq.evaluate_batch_cuda_vm([cand_a], vm=vm)[0][0], c_m1.evaluate_batch_cuda_vm([cand_a], vm=vm)[0][0]))
            for b_lbl, r_eq, r_m1 in acct_checks:
                assert r_eq.passed and r_eq.total_steps == exact_s, f"{b_lbl} failed at exact max_steps={exact_s} on {nm}: {r_eq}"
                assert not r_m1.passed and r_m1.task_details[0].domain_fault == "step_budget_exceeded" and r_m1.total_steps == exact_s - 1, (
                    f"{b_lbl} failed exact boundary max_steps={exact_s - 1} on {nm}: {r_m1}"
                )
    print(f"  [PASS] Unified exact logical step accounting & exact (S vs S-1) boundary parity across {'all 3' if vm is not None else 'FP64+Native'} backends on {len(acct_cases)} control-flow & random genomes")

    # 15j. Adversarial Mutable Class Attributes, Inherited MRO Attributes, Properties & Method Monkey-Patching on FrozenObjective!
    class _BaseCfg:
        BIAS = 0.5

    class _SubCfg(_BaseCfg):
        SCALE = 2.0
        WEIGHTS = [1.0, 3.0]

        @classmethod
        def get_scale(cls) -> float:
            return cls.SCALE

        @staticmethod
        def shift_val() -> float:
            return _SubCfg.BIAS

    class _CallableObj:
        GAIN = 1.5
        _hidden_bias = 0.25

        @property
        def bias(self) -> float:
            return self._hidden_bias

        def __call__(self, x: tuple[float, ...]) -> float:
            return self.GAIN * sum((xi - self.bias) ** 2 for xi in x)

    o_cls_scalar = FrozenObjective.from_callable(lambda x: _SubCfg.SCALE * sum(v * v for v in x))
    o_cls_list   = FrozenObjective.from_callable(lambda x: sum((v - _SubCfg.WEIGHTS[0]) ** 2 for v in x))
    o_cls_mro    = FrozenObjective.from_callable(lambda x: sum((v - _SubCfg.BIAS) ** 2 for v in x))
    o_cls_cm     = FrozenObjective.from_callable(lambda x: _SubCfg.get_scale() * sum(v * v for v in x))
    inst_obj     = _CallableObj()
    o_inst_cattr = FrozenObjective.from_callable(inst_obj)
    o_inst_meth  = FrozenObjective.from_callable(inst_obj)
    o_inst_prop  = FrozenObjective.from_callable(inst_obj)
    for o_chk in (o_cls_scalar, o_cls_list, o_cls_mro, o_cls_cm, o_inst_cattr, o_inst_meth, o_inst_prop):
        _ = o_chk((0.1, 0.2))

    # 1. Direct class scalar mutation
    _SubCfg.SCALE = -99.0
    for lbl, obj_t in [("class_scalar", o_cls_scalar), ("classmethod_dep", o_cls_cm)]:
        try:
            obj_t((0.1, 0.2))
        except BeanCompileError as err:
            assert "integrity" in str(err).lower()
        else:
            raise AssertionError(f"FrozenObjective missed {lbl} mutation!")
    _SubCfg.SCALE = 2.0

    # 2. Direct class mutable container mutation
    _SubCfg.WEIGHTS[0] = 999.0
    try:
        o_cls_list((0.1, 0.2))
    except BeanCompileError as err:
        assert "integrity" in str(err).lower()
    else:
        raise AssertionError("FrozenObjective missed class list attribute mutation!")
    _SubCfg.WEIGHTS[0] = 1.0

    # 3. Inherited MRO base-class attribute mutation
    _BaseCfg.BIAS = -42.0
    try:
        o_cls_mro((0.1, 0.2))
    except BeanCompileError as err:
        assert "integrity" in str(err).lower()
    else:
        raise AssertionError("FrozenObjective missed inherited MRO base-class attribute mutation!")
    _BaseCfg.BIAS = 0.5

    # 4. Callable instance's class attribute mutation
    _CallableObj.GAIN = -50.0
    try:
        o_inst_cattr((0.1, 0.2))
    except BeanCompileError as err:
        assert "integrity" in str(err).lower()
    else:
        raise AssertionError("FrozenObjective missed callable instance class-attribute mutation!")
    _CallableObj.GAIN = 1.5

    # 5. Monkey-patching class __call__ method
    orig_call = _CallableObj.__call__
    _CallableObj.__call__ = lambda self, x: -9999.0  # type: ignore[method-assign]
    try:
        o_inst_meth((0.1, 0.2))
    except BeanCompileError as err:
        assert "integrity" in str(err).lower()
    else:
        raise AssertionError("FrozenObjective missed class __call__ monkey-patching!")
    _CallableObj.__call__ = orig_call  # type: ignore[method-assign]

    # 6. Property-backed class attribute mutation
    _CallableObj._hidden_bias = 77.0
    try:
        o_inst_prop((0.1, 0.2))
    except BeanCompileError as err:
        assert "integrity" in str(err).lower()
    else:
        raise AssertionError("FrozenObjective missed property-backed class attribute mutation!")
    _CallableObj._hidden_bias = 0.25
    print("  [PASS] FrozenObjective caught class scalar, class container, inherited MRO, callable-instance class attr, __call__ monkey-patch & property-backed tampering")

    # 15k. Jump-Address Overflow Prevention (>65,536-instruction program + explicit out-of-range rejection!)
    n_skip = 70_000
    # if (b[1] == false) { 70,000 skipped instructions } -> rf[8] = 2.5 -> out_x[0] = 2.5 -> out_f[0] = 2.5
    # OP_CAST_CONST sub=2: ((b1 - 128) + ((b2 & 0xF) - 8)/16) / 32 = 2.5 -> b1 = 208, b2 = 8
    g_big_jump = (
        encode_alg_instr(OP_ENTER_IF, 0, 1, 0, 0)
        + encode_alg_instr(OP_BINOP_F, 0, 1, 2, 0) * n_skip
        + encode_alg_instr(OP_END_BLOCK, 0, 0, 0, 0)
        + encode_alg_instr(OP_CAST_CONST, 2, 208, 8, 0)  # rf[8] = 2.5
        + encode_alg_instr(OP_STORE_OUT, 0, 0, 0, 8)     # out_x[0] := 2.5
        + encode_alg_instr(OP_STORE_OUT, 0, 1, 0, 8)     # out_f[0] := 2.5
    )
    cb_big = decode_algorithmic_bytecode(ins_p, outs_p, sts_p, ors_p, g_big_jump)
    assert cb_big.instrs[0].jump_pc == n_skip + 2 and cb_big.instrs[0].jump_pc > 65535
    big_cand = GBeanFile("big_jump_70k", ins_p, outs_p, g_big_jump, states=sts_p, oracles=ors_p)
    t_big = TaskInstance("big_j", {"P": 2, "D": 4}, {"init_pop": [0.0] * 8, "steps": 2, "seed": 1}, objective=FrozenObjective.quadratic((0.0,) * 4, (1.0,) * 4))
    c_big = MetaOptimizationCampaign(sig_prog, TaskDistribution("big_j_dist", (t_big,)), ResourceBudget(max_steps=100, max_oracle_evals=10))
    r_big_i = c_big.evaluate_algorithm(big_cand, mode="interpreter")
    assert r_big_i.passed, f"70k-instr jump failed: interp={r_big_i}"
    assert r_big_i.total_steps == 4, f"Expected exact 4 logical steps, got i={r_big_i.total_steps}"
    assert abs(r_big_i.mean_objective - 6.25) < 1e-4, f"70k-instr jump sentinel mismatch: i={r_big_i.mean_objective}"
    if vm is not None:
        r_big_g = c_big.evaluate_batch_cuda_vm([big_cand], vm=vm)[0][0]
        assert r_big_g.passed and r_big_g.total_steps == 4 and abs(r_big_g.mean_objective - 6.25) < 1e-4, (
            f"70k-instr jump CUDA VM mismatch: {r_big_g}"
        )

    # Explicit rejection of overflowing / negative / out-of-bounds jump_pc in pack_vm_instrs_u32!
    for bad_lbl, bad_jpc in [
        ("overflow_32bit", MAX_VM_JUMP_PC + 1),
        ("negative_jump", -1),
        ("oob_jump", 10),
    ]:
        bad_cb = CompiledBytecode(
            instrs=[VMInstr(OP_ENTER_IF, 0, 0, 1, 0, 0, jump_pc=bad_jpc)],
            layout=cb_big.layout, consumed_bytes=4, raw_gene_len=4,
        )
        try:
            pack_vm_instrs_u32(bad_cb)
        except BeanCompileError:
            pass
        else:
            raise AssertionError(f"pack_vm_instrs_u32 silently accepted invalid jump_pc ({bad_lbl}: {bad_jpc})!")
    print(f"  [PASS] Jump-address overflow prevention: 70,000-instr jump (jump_pc={cb_big.instrs[0].jump_pc} > 65535) exact FP64==CUDA VM + invalid jump_pc explicitly rejected")


def test_16_pytorch_decompilation_and_rocm_backend() -> None:
    print("\n=== [TEST 16] Standalone PyTorch Decompilation & ROCm/HIP Backend (Wave64/32 + Lean 4 0 sorry) ===")
    import ast as py_ast
    import random

    # 16a. Decompile ALL 13 examples + 10 random .gbean genomes to standalone readable PyTorch!
    all_ml_examples = [
        "flce_fwd.gbean", "rmsnorm_swiglu.gbean", "layernorm_gelu.bean",
        "online_softmax.bean", "fused_swiglu_linear.bean", "bf16_linear_gelu.bean",
        "flash_attn_fwd.bean", "flce_bwd_dh.bean", "rmsnorm_bwd.bean",
        "rope_fwd.bean", "groupnorm_fwd.bean",
    ]
    all_alg_examples = ["meta_anneal_opt.bean", "meta_pop_opt.bean"]

    for fname in all_ml_examples + all_alg_examples:
        fpath = ROOT / "examples" / fname
        prog = parse_gbean_file(str(fpath)).program if fname.endswith(".gbean") else parse_bean_file(str(fpath))
        tp = typecheck_program(prog)
        py_src = emit_pytorch(tp)
        py_ast.parse(py_src)
        compile(py_src, f"{fname}_pytorch.py", "exec")
        assert f"def {prog.name}(" in py_src and "import torch" in py_src

    # Random .gbean kernels (both ML & algorithmic) decompile cleanly to valid Python/PyTorch!
    rng_pt = random.Random(202616)
    rms_g = parse_gbean_file(str(ROOT / "examples/rmsnorm_swiglu.gbean"))
    alg_p = parse_bean_file(str(ROOT / "examples/meta_anneal_opt.bean"))
    for k in range(10):
        g_ml = [rng_pt.randrange(256) for _ in range(rng_pt.randint(12, 48))]
        p_ml = decode_total_genome(f"rand_ml_{k}", rms_g.inputs, rms_g.outputs, g_ml)
        py_ast.parse(emit_pytorch(typecheck_program(p_ml)))
        g_al = [rng_pt.randrange(256) for _ in range(rng_pt.randint(12, 48))]
        p_al = decode_total_genome(f"rand_al_{k}", alg_p.inputs, alg_p.outputs, g_al, states=alg_p.states, oracles=alg_p.oracles)
        py_ast.parse(emit_pytorch(typecheck_program(p_al)))

    # Verify CLI `beanc decompile --to pytorch`
    dc_res = subprocess.run(
        [sys.executable, str(ROOT / "src/beanc.py"), "decompile", str(ROOT / "examples/flce_fwd.gbean"), "--to", "pytorch"],
        capture_output=True, text=True,
    )
    assert dc_res.returncode == 0 and "def flce_fwd(" in dc_res.stdout and "torch.matmul" in dc_res.stdout
    py_ast.parse(dc_res.stdout)
    print(f"  [PASS] Decompiled all 13 examples + 20 random .gbean kernels/algorithms to valid standalone PyTorch (CLI verified)")

    # Live PyTorch numerical & autograd verification when a PyTorch interpreter is present on host
    torch_py = None
    for cand_py in [sys.executable, "/home/hilbert/miniconda3/envs/austere/bin/python"]:
        if not Path(cand_py).exists():
            continue
        chk = subprocess.run([cand_py, "-c", "import torch"], capture_output=True)
        if chk.returncode == 0:
            torch_py = cand_py
            break
    if torch_py is not None:
        verify_script = f"""
import sys, random, torch
sys.path.insert(0, {str(ROOT / "src")!r})
from pathlib import Path
from bean_ast import parse_bean_file
from bean_gbean import parse_gbean_file
from bean_typecheck import typecheck_program
from bean_interp import generate_inputs, interpret_bean, interpret_bean_safe, IntDomain, ResourceBudget
from bean_emit_pytorch import emit_pytorch

EX = Path({str(ROOT / "examples")!r})
dt_map = {{"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16, "i32": torch.int32}}
ml_cases = [
    ("flce_fwd.gbean",       {{"BT": 12, "D": 24, "V": 32}}, {{"target": IntDomain(0, "V")}}),
    ("rmsnorm_swiglu.gbean", {{"R": 12, "D": 24}},           {{}}),
    ("layernorm_gelu.bean",  {{"R": 12, "D": 24}},           {{}}),
    ("online_softmax.bean",  {{"R": 12, "C": 24}},           {{}}),
    ("fused_swiglu_linear.bean", {{"M": 12, "N": 16, "K": 24}}, {{}}),
    ("bf16_linear_gelu.bean", {{"M": 12, "N": 16, "K": 24}}, {{}}),
    ("flash_attn_fwd.bean",  {{"BH": 2, "M": 12, "N": 12, "D": 16}}, {{}}),
    ("flce_bwd_dh.bean",     {{"BT": 8, "D": 16, "V": 24}},  {{"target": IntDomain(0, "V")}}),
    ("rmsnorm_bwd.bean",     {{"R": 12, "D": 24}},           {{}}),
    ("rope_fwd.bean",        {{"B": 2, "H": 2, "T": 8, "Dh": 8}}, {{}}),
    ("groupnorm_fwd.bean",   {{"N": 2, "G": 4, "Cg": 8, "S": 4}}, {{}}),
]
devs = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
worst = 0.0
for fn_n, dims, idoms in ml_cases:
    p = EX / fn_n
    prog = parse_gbean_file(str(p)).program if fn_n.endswith(".gbean") else parse_bean_file(str(p))
    tp = typecheck_program(prog)
    d_eff = {{d: dims.get(d, 8) for d in tp.dims}}
    ns = {{}}
    exec(compile(emit_pytorch(tp), fn_n, "exec"), ns)
    fn = ns[prog.name]
    ins = generate_inputs(tp, d_eff, seed=77, input_domains=idoms)
    ref = interpret_bean(tp, ins, d_eff)
    for dev in devs:
        args = [torch.tensor(ins[pm.name], dtype=dt_map[pm.dtype], device=dev).reshape(tuple(int(d) if d.isdigit() else d_eff[d] for d in pm.shape)) if pm.shape else ins[pm.name] for pm in prog.inputs]
        out = fn(*args)
        outs = (out,) if len(prog.outputs) == 1 else out
        for op, ot in zip(prog.outputs, outs):
            err = max(abs(a - b) for a, b in zip(ot.detach().float().cpu().reshape(-1).tolist(), ref[op.name]))
            worst = max(worst, err)
            assert err < 2e-3, f"{{fn_n}} on {{dev}} err={{err}}"

for fn_n in ("meta_anneal_opt.bean", "meta_pop_opt.bean"):
    prog = parse_bean_file(str(EX / fn_n))
    tp = typecheck_program(prog)
    ns = {{}}; exec(compile(emit_pytorch(tp), fn_n, "exec"), ns)
    rng = random.Random(19)
    init_pop = [rng.uniform(-1.0, 1.0) for _ in range(6 * 4)]
    obj = lambda x: sum((xi - 0.3) ** 2 for xi in x)
    ref_o = interpret_bean_safe(tp, {{"init_pop": init_pop, "steps": 12, "seed": 55}}, {{"P": 6, "D": 4}}, oracles={{"eval_obj": obj}}, budget=ResourceBudget(max_steps=50_000, max_oracle_evals=100))
    ox, of = ns[prog.name](torch.tensor(init_pop, dtype=torch.float32).reshape(6, 4), 12, 55, {{"eval_obj": obj}})
    ex = max(abs(a - b) for a, b in zip(ox.tolist(), ref_o.outputs["out_x"]))
    ef = abs(float(of[0].item()) - ref_o.outputs["out_f"][0])
    worst = max(worst, ex, ef)
    assert ex < 1e-5 and ef < 1e-5

# Autograd backward check on decompiled flce_fwd.gbean
prog = parse_gbean_file(str(EX / "flce_fwd.gbean")).program
ns = {{}}; exec(compile(emit_pytorch(typecheck_program(prog)), "flce_ag", "exec"), ns)
dev_ag = "cuda" if torch.cuda.is_available() else "cpu"
H = torch.randn(8, 16, device=dev_ag, requires_grad=True)
W = torch.randn(24, 16, device=dev_ag, requires_grad=True)
tgt = torch.randint(0, 24, (8,), dtype=torch.int32, device=dev_ag)
loss, lse = ns["flce_fwd"](H, W, tgt)
loss.sum().backward()
assert H.grad is not None and W.grad is not None and torch.isfinite(H.grad).all() and torch.isfinite(W.grad).all()
print(f"OK worst_err={{worst:.2e}} devs={{devs}}")
"""
        pr = subprocess.run([torch_py, "-c", verify_script], capture_output=True, text=True)
        assert pr.returncode == 0, f"Live PyTorch verification failed:\n{pr.stdout}\n{pr.stderr}"
        print(f"  [PASS] Live PyTorch execution + autograd verified across all 13 examples: {pr.stdout.strip()}")

    # 16b. ROCm / HIP Backend: Wave64 (CDNA) & Wave32 (RDNA) codegen, schedules, campaigns & Lean 4 (0 sorry)!
    rocm_lean_cases = [
        "flce_fwd.gbean",
        "rmsnorm_swiglu.gbean",
        "bf16_linear_gelu.bean",
        "flash_attn_fwd.bean",
        "rmsnorm_bwd.bean",
    ]
    lean_dir = ROOT / "lean"
    with tempfile.TemporaryDirectory(prefix="bean_rocm_") as td:
        tdp = Path(td)
        for fname in all_ml_examples:
            fpath = ROOT / "examples" / fname
            prog = parse_gbean_file(str(fpath)).program if fname.endswith(".gbean") else parse_bean_file(str(fpath))
            tp = typecheck_program(prog)
            sc_rocm = derive_schedule_schema(tp, target="rocm", prune_inactive=True)
            assert sc_rocm.target == "rocm" and sc_rocm.dim > 0
            q_def = sc_rocm.canonicalize(sc_rocm.default_vector())
            sched_def = sc_rocm.unpack(q_def)

            # Test BOTH wave64 (AMD CDNA) and wave32 (AMD RDNA) whenever wave_size is an active knob
            wave_opts = [64, 32] if "p0.wave_size" in sched_def else [sched_def.get("p0.wave_size", 64)]
            for ws in wave_opts:
                s_w = dict(sched_def)
                if "p0.wave_size" in s_w:
                    s_w["p0.wave_size"] = ws
                q_w = sc_rocm.canonicalize(sc_rocm.pack(s_w)) if "p0.wave_size" in sched_def else q_def
                s_w = sc_rocm.unpack(q_w)
                km_r = lower_typed_program(tp, "rocm", s_w, q_w)
                assert km_r.target == "rocm" and km_r.launch.target == "rocm"
                hip_src = emit_rocm(km_r, f"bean_{prog.name}_rocm_w{ws}")
                # Strict HIP hygiene: zero NVIDIA PTX or masked CUDA shuffles!
                assert "#include <hip/hip_runtime.h>" in hip_src
                assert "__HIPCC_RTC__" in hip_src
                assert "__shfl_xor_sync" not in hip_src
                assert "mma.sync.aligned" not in hip_src
                assert "cvt.f32.f16" not in hip_src
                if "__shfl_xor(" in hip_src:
                    exp_off = ws // 2
                    assert f"int __off = {exp_off};" in hip_src, f"{fname} wave={ws} missing __off={exp_off}"

                # Verify Lean 4 certificate (0 sorry, standard axioms only) for wave64 & wave32!
                if fname in rocm_lean_cases:
                    mod_r = f"BeanCert_{prog.name}_rocm_w{ws}"
                    lp = tdp / f"{mod_r}.lean"
                    kdims = {cid: ci.k_dim for cid, ci in tp.contracts.items()}
                    lp.write_text(emit_lean(km_r, mod_r, kdims), encoding="utf-8")
                    lr = subprocess.run(["lake", "env", "lean", str(lp)], cwd=str(lean_dir), capture_output=True, text=True)
                    assert lr.returncode == 0 and "sorryAx" not in lr.stdout and "sorryAx" not in lr.stderr, (
                        f"Lean 4 ROCm check failed for {mod_r}:\n{lr.stdout}\n{lr.stderr}"
                    )

        # Verify CompilationCampaign + check_schedule_validity + @rocm .gbean + CLI `--targets lean,rocm,pytorch`
        flce_gf = parse_gbean_file(str(ROOT / "examples/flce_fwd.gbean"))
        flce_rocm_camp = CompilationCampaign(flce_gf.program, target="rocm", hw_limits=HardwareLimits(max_smem_bytes=65536))
        vr_r = check_schedule_validity(
            flce_rocm_camp.typed_spec, flce_rocm_camp.schedule_schema,
            flce_rocm_camp.schedule_schema.default_vector(), flce_rocm_camp.hw_limits,
        )
        assert vr_r.valid and flce_rocm_camp.target == "rocm"

        # Verify @rocm schedule round-trip in .gbean
        flce_gf.schedules["rocm"] = flce_rocm_camp.schedule_schema.default_vector()
        gb_rt = parse_gbean_source(format_gbean_file(flce_gf))
        assert "rocm" in gb_rt.schedules and gb_rt.schedules["rocm"] == flce_gf.schedules["rocm"]

        cli_r = subprocess.run(
            [
                sys.executable, str(ROOT / "src/beanc.py"), "compile",
                str(ROOT / "examples/rmsnorm_swiglu.gbean"),
                "--targets", "lean,rocm,pytorch", "--out-dir", str(tdp), "--check-lean",
            ],
            capture_output=True, text=True,
        )
        assert cli_r.returncode == 0, f"beanc ROCm+PyTorch CLI failed:\n{cli_r.stdout}\n{cli_r.stderr}"
        assert (tdp / "rmsnorm_swiglu_rocm.hip").exists()
        assert (tdp / "rmsnorm_swiglu_pytorch.py").exists()
        assert (tdp / "BeanCert_rmsnorm_swiglu_rocm.lean").exists()

    # Confirm ROCm runtimes exist
    assert (ROOT / "runtime/bean_run_rocm.cpp").exists()
    assert (ROOT / "runtime/bean_alg_vm_rocm.cpp").exists()
    print(f"  [PASS] ROCm/HIP backend verified across all {len(all_ml_examples)} ML kernels (wave64 CDNA + wave32 RDNA, 0 PTX, Lean 4 0 sorry, CLI + @rocm .gbean)")


def test_17_rocm_integration_pytorch_reductions_contractions_and_differential() -> None:
    print("\n=== [TEST 17] ROCm Integration, PyTorch Invariant Reductions, Contraction Recognition & Cross-Backend Differential Suite ===")
    import random

    # 17a. ROCm hardware detection, wavefront compatibility, resource constraints & explicit rejection!
    assert rocm_arch_wave_sizes("gfx90a") == (64, (64,))
    assert rocm_arch_wave_sizes("gfx942") == (64, (64,))
    assert rocm_arch_wave_sizes("gfx1100") == (32, (32, 64))
    assert validate_wave_size_compat("cuda", 32, (32,)) is None
    assert validate_wave_size_compat("cuda", 64, (32,)) is not None
    assert validate_wave_size_compat("rocm", 64, (64,)) is None
    assert validate_wave_size_compat("rocm", 32, (64,)) is not None   # CDNA-only rejects wave32
    assert validate_wave_size_compat("rocm", 16, (64, 32)) is not None

    cu_hw = detect_cuda_hardware(ROOT)
    ro_hw = detect_rocm_hardware(ROOT)
    assert cu_hw.backend == "cuda" and ro_hw.backend == "rocm"
    auto_hw = detect_gpu_hardware("auto", ROOT)
    assert auto_hw.available == (cu_hw.available or ro_hw.available)

    # Enforce ROCm wavefront & LDS constraints in check_schedule_validity()!
    rms_prog = parse_gbean_file(str(ROOT / "examples/rmsnorm_swiglu.gbean")).program
    rms_tp = typecheck_program(rms_prog)
    rms_sc_rocm = derive_schedule_schema(rms_tp, target="rocm", prune_inactive=True)
    q_w32 = rms_sc_rocm.pack({**rms_sc_rocm.unpack(rms_sc_rocm.default_vector()), "p0.wave_size": 32})
    q_w64 = rms_sc_rocm.pack({**rms_sc_rocm.unpack(rms_sc_rocm.default_vector()), "p0.wave_size": 64})
    cdna_limits = HardwareLimits(max_smem_bytes=65536, max_threads_per_cta=1024, supported_wave_sizes=(64,))
    assert check_schedule_validity(rms_tp, rms_sc_rocm, q_w64, cdna_limits).valid
    vr_bad_wave = check_schedule_validity(rms_tp, rms_sc_rocm, q_w32, cdna_limits)
    assert not vr_bad_wave.valid and any("wave_size=32" in v for v in vr_bad_wave.violations)

    # LDS overflow constraint rejection on ROCm FLCE
    flce_prog = parse_gbean_file(str(ROOT / "examples/flce_fwd.gbean")).program
    flce_tp = typecheck_program(flce_prog)
    flce_sc_rocm = derive_schedule_schema(flce_tp, target="rocm", prune_inactive=True)
    vr_lds = check_schedule_validity(flce_tp, flce_sc_rocm, flce_sc_rocm.default_vector(), HardwareLimits(max_smem_bytes=1024))
    assert not vr_lds.valid and any("dynamic_smem_bytes" in v for v in vr_lds.violations)

    # Full ROCm wiring in verify_compiler_lowering, verify_against_spec, CompilationCampaign.evaluate_candidate, benchmark_program & VM loader
    rocm_camp = CompilationCampaign(rms_prog, target="rocm", hw_limits=HardwareLimits.for_target("rocm"))
    rep_rocm_low = verify_compiler_lowering(str(ROOT / "examples/rmsnorm_swiglu.gbean"), [("small", {"R": 8, "D": 32}, False)], targets=("rocm",), check_lean=True)
    rep_rocm_spec = verify_against_spec(str(ROOT / "examples/rmsnorm_swiglu.gbean"), rms_tp, [("small", {"R": 8, "D": 32}, False)], targets=("rocm",), check_lean=True)
    rep_rocm_camp = rocm_camp.evaluate_candidate(rms_prog, [("small", {"R": 8, "D": 32}, False)], check_lean=True)
    if ro_hw.available and ro_hw.runner_path is not None:
        assert rep_rocm_low["passed"] and rep_rocm_spec["passed"] and rep_rocm_camp.passed
        b_rocm = benchmark_program(str(ROOT / "examples/rmsnorm_swiglu.gbean"), {"R": 256, "D": 256}, target="rocm", iters=5)
        assert b_rocm.get("passed")
        print(f"  [PASS] Live ROCm verification & benchmark passed on {ro_hw.device_name} ({ro_hw.arch})")
    else:
        # Must explicitly report HARDWARE_UNAVAILABLE (NEVER silently fall back to CUDA or CPU!)
        assert not rep_rocm_low["passed"] and rep_rocm_low["status"] == "HARDWARE_UNAVAILABLE"
        assert not rep_rocm_spec["passed"] and rep_rocm_spec["status"] == "HARDWARE_UNAVAILABLE"
        assert not rep_rocm_camp.passed and rep_rocm_camp.status == "HARDWARE_UNAVAILABLE"
        try:
            benchmark_program(str(ROOT / "examples/rmsnorm_swiglu.gbean"), {"R": 64, "D": 64}, target="rocm", iters=3)
        except BeanCompileError as err:
            assert "rocm" in str(err).lower()
        else:
            raise AssertionError("benchmark_program(target='rocm') did not reject unavailable ROCm host!")
        try:
            RocmAlgVM()
        except BeanCompileError as err:
            assert "rocm" in str(err).lower()
        else:
            raise AssertionError("RocmAlgVM() did not reject unavailable ROCm host!")
        print(f"  [PASS] ROCm integration explicitly reports HARDWARE_UNAVAILABLE on non-ROCm host (no silent fallback; wave/LDS gates verified)")

    # Auto VM backend selection resolves cleanly to active GPU when present, or rejects fail-closed on CPU-only host
    if _has_cuda_vm() or (ro_hw.available and ro_hw.vm_lib_path is not None):
        auto_vm = GpuAlgVM(backend="auto")
        assert auto_vm.backend in ("cuda", "rocm")
        print(f"  [PASS] GpuAlgVM(backend='auto') auto-selected '{auto_vm.backend}' cleanly")
    else:
        try:
            GpuAlgVM(backend="auto")
        except BeanCompileError:
            print("  [PASS] GpuAlgVM(backend='auto') explicitly rejected on CPU-only host (fail-closed)")
        else:
            raise AssertionError("GpuAlgVM(backend='auto') unexpectedly succeeded on CPU-only host!")

    # 17b. Mandatory PyTorch invariant reduction, generic contraction recognition, chunked memory & full differential suite!
    torch_py = None
    for cand_py in [sys.executable, "/home/hilbert/miniconda3/envs/austere/bin/python"]:
        if Path(cand_py).exists() and subprocess.run([cand_py, "-c", "import torch"], capture_output=True).returncode == 0:
            torch_py = cand_py
            break
    assert torch_py is not None, "Expected PyTorch interpreter for Test 17 differential/gradient verification"

    # Also test invariant-reduction & degenerate-dim programs on CPU + CUDA runners directly via verify_compiler_lowering!
    const_attn_scalar_src = """
bean const_attn_scalar(Q: f32[N, D], V: f32[M, D]) -> (O: f32[N, D]) {
  par q in 0..N {
    let (m, l, O_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {
      (lift_lse(0.0), V[kv, :])
    }
    par d in 0..D {
      O[q, d] := O_vec[d] / l
    }
  }
}
"""
    const_attn_bcast_src = """
bean const_attn_bcast(Q: f32[N, D], bias: f32[N], V: f32[M, D]) -> (O: f32[N, D]) {
  par q in 0..N {
    let (m, l, O_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {
      (lift_lse(bias[q]), V[kv, :])
    }
    par d in 0..D {
      O[q, d] := O_vec[d] / l
    }
  }
}
"""
    hw_tgts = _hw_targets()
    with tempfile.TemporaryDirectory(prefix="bean_t17_") as td:
        tdp = Path(td)
        for nm, bsrc in [("const_attn_scalar", const_attn_scalar_src), ("const_attn_bcast", const_attn_bcast_src)]:
            bp = tdp / f"{nm}.bean"
            bp.write_text(bsrc, encoding="utf-8")
            vr = verify_compiler_lowering(str(bp), [("m4", {"N": 3, "M": 4, "D": 5}, False), ("deg1", {"N": 1, "M": 1, "D": 1}, False)], targets=hw_tgts, check_lean=True)
            assert vr["passed"], f"{nm} failed {hw_tgts} verification: {vr}"

        # Degenerate dimensions (1x1x1, prime/odd non-divisible) on frozen ML kernels!
        for fname, dcases, idoms in [
            ("flce_fwd.gbean",       [("deg1", {"BT": 1, "D": 1, "V": 1}, False), ("prime", {"BT": 5, "D": 7, "V": 11}, False)], {"target": IntDomain(0, "V")}),
            ("rmsnorm_swiglu.gbean", [("deg1", {"R": 1, "D": 1}, False), ("prime", {"R": 3, "D": 7}, False)], {}),
            ("flash_attn_fwd.bean",  [("deg1", {"BH": 1, "M": 1, "N": 1, "D": 1}, False), ("prime", {"BH": 1, "M": 5, "N": 3, "D": 7}, False)], {}),
            ("flce_bwd_dh.bean",     [("deg1", {"BT": 1, "D": 1, "V": 1}, False), ("prime", {"BT": 3, "D": 5, "V": 7}, False)], {"target": IntDomain(0, "V")}),
            ("rmsnorm_bwd.bean",     [("deg1", {"R": 1, "D": 1}, False), ("prime", {"R": 3, "D": 7}, False)], {}),
        ]:
            # Only pass dims that exist in the program
            fpath = ROOT / "examples" / fname
            p_ex = parse_gbean_file(str(fpath)).program if fname.endswith(".gbean") else parse_bean_file(str(fpath))
            tp_ex = typecheck_program(p_ex)
            filt_cases = [(lbl, {d: dm[d] for d in tp_ex.dims}, sp) for lbl, dm, sp in dcases]
            vr = verify_compiler_lowering(str(fpath), filt_cases, targets=hw_tgts, check_lean=False, input_domains=idoms)
            assert vr["passed"], f"Degenerate/prime dim test failed on {fname}: {vr}"

        # Random .gbean genomes differential check: FP64 AST == available hardware targets!
        rng_d = random.Random(202617)
        diff_checked = 0
        for k in range(30):
            if diff_checked >= 6:
                break
            g = [rng_d.randrange(256) for _ in range(rng_d.randint(16, 40))]
            cand_p = decode_total_genome(f"diff_g_{k}", rms_prog.inputs, rms_prog.outputs, g)
            cand_tp = typecheck_program(cand_p)
            dims_d = {"R": 5, "D": 7}
            ins_d = generate_inputs(cand_tp, dims_d, seed=300 + k)
            out_d = interpret_bean_safe(cand_tp, ins_d, dims_d)
            if not out_d.ok:
                continue
            gp = tdp / f"diff_g_{k}.bean"
            gp.write_text(format_bean(cand_p), encoding="utf-8")
            vr = verify_compiler_lowering(str(gp), [("d5x7", dims_d, False)], targets=hw_tgts, check_lean=False, tol=5e-3)
            assert vr["passed"], f"Random genome diff_g_{k} diverged on {hw_tgts}: {vr}"
            diff_checked += 1
        assert diff_checked >= 6
        print(f"  [PASS] Degenerate (1x1x1) & prime dims + {diff_checked} random .gbean genomes verified FP64 == {hw_tgts}")

    # Run PyTorch-side differential, invariant-reduction, contraction-recognition, chunked-memory, domain-violation,
    # mixed-precision, and independent autograd gradient verification!
    diff_py_script = f"""
import math, random, sys, torch
import torch.nn.functional as F
sys.path.insert(0, {str(ROOT / "src")!r})
from pathlib import Path
from bean_ast import parse_bean_source, parse_bean_file
from bean_gbean import parse_gbean_file, decode_total_genome
from bean_typecheck import typecheck_program
from bean_interp import generate_inputs, interpret_bean, interpret_bean_safe, IntDomain, ResourceBudget
from bean_emit_pytorch import emit_pytorch

EX = Path({str(ROOT / "examples")!r})
dt_map = {{"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16, "i32": torch.int32}}
devs = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)

def run_pt(tp, ins, dims, dev="cpu", extra_kw=None):
    src = emit_pytorch(tp)
    ns = {{}}
    exec(compile(src, tp.program.name, "exec"), ns)
    fn = ns[tp.program.name]
    args = []
    for pm in tp.program.inputs:
        v = ins[pm.name]
        if pm.shape:
            sh = tuple(int(d) if d.isdigit() else dims[d] for d in pm.shape)
            args.append(torch.tensor(v, dtype=dt_map[pm.dtype], device=dev).reshape(sh))
        else:
            args.append(v)
    out = fn(*args, **(extra_kw or {{}}))
    outs = (out,) if len(tp.program.outputs) == 1 else out
    return src, {{op.name: ot for op, ot in zip(tp.program.outputs, outs)}}

# 1. MANDATORY OnlineSoftmax invariant-score regressions: 4 identical unit values -> 1.0 (NOT 4.0!)
inv_specs = [
    ("const_attn_scalar", '''
bean const_attn_scalar(Q: f32[N, D], V: f32[M, D]) -> (O: f32[N, D]) {{
  par q in 0..N {{
    let (m, l, O_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {{ (lift_lse(0.0), V[kv, :]) }}
    par d in 0..D {{ O[q, d] := O_vec[d] / l }}
  }}
}}''', {{"N": 3, "M": 4, "D": 5}}, lambda: {{"Q": [0.0]*15, "V": [1.0]*20}}, 1.0),
    ("const_attn_bcast", '''
bean const_attn_bcast(Q: f32[N, D], bias: f32[N], V: f32[M, D]) -> (O: f32[N, D]) {{
  par q in 0..N {{
    let (m, l, O_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {{ (lift_lse(bias[q]), V[kv, :]) }}
    par d in 0..D {{ O[q, d] := O_vec[d] / l }}
  }}
}}''', {{"N": 3, "M": 4, "D": 5}}, lambda: {{"Q": [0.0]*15, "bias": [1.5, -2.0, 0.7], "V": [1.0]*20}}, 1.0),
    ("const_attn_both_inv", '''
bean const_attn_both_inv(Q: f32[N, D], V: f32[M, D]) -> (O: f32[N, D]) {{
  par q in 0..N {{
    let (m, l, O_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {{ (lift_lse(2.5), Q[q, :]) }}
    par d in 0..D {{ O[q, d] := O_vec[d] / l }}
  }}
}}''', {{"N": 3, "M": 4, "D": 5}}, lambda: {{"Q": [1.0]*15, "V": [9.0]*20}}, 1.0),
    ("inv_sum_max_lse", '''
bean inv_sum_max_lse(X: f32[R, D], B: f32[R]) -> (Y: f32[R, D]) {{
  par r in 0..R {{
    let s1 = tile_fold d in 0..D using Sum {{ 2.0 }}
    let s2 = tile_fold d in 0..D using Sum {{ B[r] }}
    let mx = tile_fold d in 0..D using Max {{ B[r] }}
    let (lm, ll) = tile_fold d in 0..D using OnlineLSE {{ lift_lse(B[r]) }}
    par d in 0..D {{
      Y[r, d] := s1 + s2 + mx + lm + log(ll)
    }}
  }}
}}''', {{"R": 3, "D": 4}}, lambda: {{"X": [0.5]*12, "B": [1.0, -0.5, 2.0]}}, None),
    ("inv_sumvec", '''
bean inv_sumvec(X: f32[N, D], V: f32[M, D]) -> (O: f32[N, D]) {{
  par q in 0..N {{
    let acc = tile_fold kv in 0..M using SumVec(D) {{ 0.5 * X[q, :] }}
    par d in 0..D {{ O[q, d] := acc[d] }}
  }}
}}''', {{"N": 3, "M": 4, "D": 5}}, lambda: {{"X": [1.0]*15, "V": [0.0]*20}}, 2.0),
]
for nm, bsrc, dims, mk_ins, exp_const in inv_specs:
    tp = typecheck_program(parse_bean_source(bsrc))
    ins = mk_ins()
    ref = interpret_bean(tp, ins, dims)
    for dev in devs:
        _, outs = run_pt(tp, ins, dims, dev=dev)
        got = outs[tp.program.outputs[0].name].detach().float().cpu()
        assert list(got.shape) == [dims[d] for d in tp.program.outputs[0].shape], f"Shape mismatch {{nm}}: {{got.shape}}"
        err_ref = max(abs(a - b) for a, b in zip(got.reshape(-1).tolist(), ref[tp.program.outputs[0].name]))
        assert err_ref < 1e-5, f"{{nm}} diverged from FP64 oracle: {{err_ref}}"
        if exp_const is not None:
            assert (got - exp_const).abs().max().item() < 1e-6, f"{{nm}} expected {{exp_const}}, got {{got}}"

# 2. Generic contraction recognition: matmul / einsum with ZERO [N,M,D] or [BT,V,D] broadcast intermediates!
for fn_n in ("flash_attn_fwd.bean", "flce_bwd_dh.bean", "flce_fwd.gbean"):
    p = parse_gbean_file(str(EX / fn_n)).program if fn_n.endswith(".gbean") else parse_bean_file(str(EX / fn_n))
    src = emit_pytorch(typecheck_program(p))
    assert "torch.matmul(" in src, f"{{fn_n}} did not emit matmul"
    assert ".unsqueeze(-1) * V" not in src and ".unsqueeze(-1) * W" not in src

# General Sum-of-product contraction (scalar Sum fold -> matmul & higher-rank einsum)
prod_sum_p = parse_bean_source('''
bean prod_sum_contract(A: f32[M, K], B: f32[N, K]) -> (C: f32[M, N]) {{
  par m in 0..M {{
    par n in 0..N {{
      let dot = tile_fold k in 0..K using Sum {{ A[m, k] * B[n, k] }}
      C[m, n] := dot
    }}
  }}
}}''')
tp_ps = typecheck_program(prod_sum_p)
src_ps = emit_pytorch(tp_ps)
assert "torch.matmul(" in src_ps, f"Expected matmul for Sum(A[m,k]*B[n,k]):\\n{{src_ps}}"
ins_ps = generate_inputs(tp_ps, {{"M": 5, "N": 6, "K": 7}}, seed=11)
ref_ps = interpret_bean(tp_ps, ins_ps, {{"M": 5, "N": 6, "K": 7}})
_, outs_ps = run_pt(tp_ps, ins_ps, {{"M": 5, "N": 6, "K": 7}}, dev=devs[-1])
assert max(abs(a - b) for a, b in zip(outs_ps["C"].cpu().reshape(-1).tolist(), ref_ps["C"])) < 1e-5

# 3. Chunked streaming exact parity (chunk_size=1, 7, None) & CUDA peak memory check!
for fn_n, dims, idoms in [
    ("flce_fwd.gbean",      {{"BT": 9, "D": 13, "V": 19}}, {{"target": IntDomain(0, "V")}}),
    ("flash_attn_fwd.bean", {{"N": 9, "M": 19, "D": 13}},  {{}}),
    ("flce_bwd_dh.bean",    {{"BT": 9, "D": 13, "V": 19}}, {{"target": IntDomain(0, "V")}}),
]:
    p = parse_gbean_file(str(EX / fn_n)).program if fn_n.endswith(".gbean") else parse_bean_file(str(EX / fn_n))
    tp = typecheck_program(p)
    ins = generate_inputs(tp, dims, seed=51, input_domains=idoms)
    ref = interpret_bean(tp, ins, dims)
    for cs in (None, 7, 1):
        _, outs = run_pt(tp, ins, dims, dev=devs[-1], extra_kw={{"chunk_size": cs}})
        for op in p.outputs:
            err = max(abs(a - b) for a, b in zip(outs[op.name].detach().float().cpu().reshape(-1).tolist(), ref[op.name]))
            assert err < 2e-3, f"Chunked {{fn_n}} cs={{cs}} err={{err}}"

# 4. Degenerate (1x1x1), broadcasting, mixed-precision (f16/bf16), random .gbean, & adversarial mutations!
mixed_p = parse_bean_source('''
bean mixed_cast_test(X: f16[R, D], Y: bf16[R, D]) -> (Z: bf16[R, D]) {{
  par r in 0..R {{
    par d in 0..D {{
      let a = f16(X[r, d] + 0.25)
      let b = bf16(Y[r, d] * 1.5)
      Z[r, d] := a + b
    }}
  }}
}}''')
tp_mp = typecheck_program(mixed_p)
for dims_m in ({{"R": 1, "D": 1}}, {{"R": 5, "D": 7}}):
    ins_m = generate_inputs(tp_mp, dims_m, seed=61)
    ref_m = interpret_bean(tp_mp, ins_m, dims_m)
    _, outs_m = run_pt(tp_mp, ins_m, dims_m, dev=devs[-1])
    err_m = max(abs(a - b) for a, b in zip(outs_m["Z"].float().cpu().reshape(-1).tolist(), ref_m["Z"]))
    assert err_m < 2e-2, f"Mixed precision err={{err_m}}"

# Random .gbean differential testing against FP64 AST oracle (12 random ML genomes)
rms_g = parse_gbean_file(str(EX / "rmsnorm_swiglu.gbean"))
rng_r = random.Random(2026170)
ok_rand = 0
for k in range(30):
    if ok_rand >= 12:
        break
    g = [rng_r.randrange(256) for _ in range(rng_r.randint(12, 48))]
    tp_r = typecheck_program(decode_total_genome(f"r_pt_{{k}}", rms_g.inputs, rms_g.outputs, g))
    dims_r = {{"R": 5, "D": 7}}
    ins_r = generate_inputs(tp_r, dims_r, seed=700 + k)
    out_r = interpret_bean_safe(tp_r, ins_r, dims_r)
    if not out_r.ok:
        continue
    _, outs_r = run_pt(tp_r, ins_r, dims_r, dev=devs[-1])
    err_r = max(abs(a - b) for a, b in zip(outs_r["Y"].float().cpu().reshape(-1).tolist(), out_r.outputs["Y"]))
    assert err_r < 5e-3, f"Random genome r_pt_{{k}} PyTorch vs FP64 err={{err_r}}"
    ok_rand += 1
assert ok_rand >= 12

# Numerical domain violations in PyTorch (must produce non-finite or exception, NEVER silent clamping!)
for dnm, dexpr in [("div0", "X[r, d] / 0.0"), ("log0", "log(0.0)"), ("sqrt_neg", "sqrt(-1.0)"), ("rsqrt0", "rsqrt(0.0)")]:
    dp = parse_bean_source("bean dom_" + dnm + "(X: f32[R, D]) -> (Y: f32[R, D]) {{ par r in 0..R {{ par d in 0..D {{ Y[r, d] := " + dexpr + " }} }} }}")
    dtp = typecheck_program(dp)
    ins_dm = {{"X": [1.0, 2.0, 3.0, 4.0]}}
    assert not interpret_bean_safe(dtp, ins_dm, {{"R": 2, "D": 2}}).ok
    try:
        _, outs_dm = run_pt(dtp, ins_dm, {{"R": 2, "D": 2}}, dev="cpu")
        assert not torch.isfinite(outs_dm["Y"]).all(), f"Domain violation {{dnm}} silently returned finite tensor!"
    except (ZeroDivisionError, ValueError, RuntimeError):
        pass

# 5. PyTorch autograd gradient correctness against INDEPENDENT mathematical references!
dev_g = devs[-1]
torch.manual_seed(123)

# (a) FLCE fwd gradients (both unchunked & chunked cs=7) vs torch.nn.functional.cross_entropy AND flce_bwd_dh!
p_flce = parse_gbean_file(str(EX / "flce_fwd.gbean")).program
ns_flce = {{}}; exec(compile(emit_pytorch(typecheck_program(p_flce)), "flce_g", "exec"), ns_flce)
p_fbwd = parse_bean_file(str(EX / "flce_bwd_dh.bean"))
ns_fbwd = {{}}; exec(compile(emit_pytorch(typecheck_program(p_fbwd)), "fbwd_g", "exec"), ns_fbwd)

H0 = (torch.randn(10, 16, device=dev_g) * 0.3)
W0 = (torch.randn(23, 16, device=dev_g) * 0.3)
tgt0 = torch.randint(0, 23, (10,), dtype=torch.int32, device=dev_g)
H_ref = H0.clone().detach().requires_grad_(True)
W_ref = W0.clone().detach().requires_grad_(True)
F.cross_entropy(H_ref @ W_ref.T, tgt0.long(), reduction="sum").backward()

for cs in (None, 7):
    H_t = H0.clone().detach().requires_grad_(True)
    W_t = W0.clone().detach().requires_grad_(True)
    loss, lse = ns_flce["flce_fwd"](H_t, W_t, tgt0, chunk_size=cs)
    loss.sum().backward()
    assert (H_t.grad - H_ref.grad).abs().max().item() < 1e-4
    assert (W_t.grad - W_ref.grad).abs().max().item() < 1e-4
    # Cross-check against Bean's own flce_bwd_dh kernel too!
    dH_bean = ns_fbwd["flce_bwd_dh"](H0, W0, lse.detach(), torch.ones(10, device=dev_g), tgt0, chunk_size=cs)
    assert (dH_bean - H_ref.grad).abs().max().item() < 1e-4

# (b) FlashAttention gradients (unchunked & chunked cs=5) vs independent softmax reference!
p_fa = parse_bean_file(str(EX / "flash_attn_fwd.bean"))
ns_fa = {{}}; exec(compile(emit_pytorch(typecheck_program(p_fa)), "fa_g", "exec"), ns_fa)
Q0 = torch.randn(9, 12, device=dev_g) * 0.3
K0 = torch.randn(14, 12, device=dev_g) * 0.3
V0 = torch.randn(14, 12, device=dev_g) * 0.3
gO = torch.randn(9, 12, device=dev_g)
Qr, Kr, Vr = Q0.clone().requires_grad_(True), K0.clone().requires_grad_(True), V0.clone().requires_grad_(True)
O_ref = torch.softmax((Qr @ Kr.T) * 0.25, dim=-1) @ Vr
(O_ref * gO).sum().backward()
for cs in (None, 5):
    Qt, Kt, Vt = Q0.clone().requires_grad_(True), K0.clone().requires_grad_(True), V0.clone().requires_grad_(True)
    Ot = ns_fa["flash_attn_fwd"](Qt, Kt, Vt, 0.25, chunk_size=cs)
    (Ot * gO).sum().backward()
    assert (Qt.grad - Qr.grad).abs().max().item() < 1e-4
    assert (Kt.grad - Kr.grad).abs().max().item() < 1e-4
    assert (Vt.grad - Vr.grad).abs().max().item() < 1e-4

# (c) RMSNorm + SwiGLU gradients vs independent PyTorch reference!
p_rms = parse_gbean_file(str(EX / "rmsnorm_swiglu.gbean")).program
ns_rms = {{}}; exec(compile(emit_pytorch(typecheck_program(p_rms)), "rms_g", "exec"), ns_rms)
X0 = torch.randn(6, 12, device=dev_g) * 0.5
Wg0 = torch.randn(12, device=dev_g) * 0.5
U0 = torch.randn(6, 12, device=dev_g) * 0.5
gY = torch.randn(6, 12, device=dev_g)
Xr, Wr, Ur = [t.clone().requires_grad_(True) for t in (X0, Wg0, U0)]
inv_r = torch.rsqrt((Xr * Xr).mean(dim=-1, keepdim=True) + 1e-5)
norm_r = Xr * inv_r * Wr
Y_ref = (norm_r * torch.sigmoid(norm_r)) * Ur
(Y_ref * gY).sum().backward()
Xt, Wt, Ut = [t.clone().requires_grad_(True) for t in (X0, Wg0, U0)]
Yt = ns_rms["rmsnorm_swiglu"](Xt, Wt, Ut, 1e-5)
(Yt * gY).sum().backward()
for gt, gr in [(Xt.grad, Xr.grad), (Wt.grad, Wr.grad), (Ut.grad, Ur.grad)]:
    assert (gt - gr).abs().max().item() < 1e-4

# 6. Regression tests for 3 PyTorch emitter edge-case bugs:
# (6a) Deferred multiplication independent of reduction axis + (6c) 1D & repeated-dim input shape binding!
def_1d_specs = [
    ("deferred_mul_inv_1d", '''
bean deferred_mul_inv_1d(A: f32[N], B: f32[N], C: f32[M]) -> (Y: f32[N]) {{
  par i in 0..N {{
    let s = tile_fold k in 0..M using Sum {{
      let p = A[i] * B[i]
      p
    }}
    Y[i] := s
  }}
}}''', {{"N": 5, "M": 4}}, lambda: {{"A": [1.0, 2.0, -3.0, 0.5, 4.0], "B": [2.0, -1.0, 0.5, 3.0, 0.25], "C": [0.0]*4}}),
    ("deferred_mul_scalar_inv", '''
bean deferred_mul_scalar_inv(A: f32[N], C: f32[M]) -> (Y: f32[N]) {{
  par i in 0..N {{
    let s = tile_fold k in 0..M using Sum {{
      let p = 2.0 * 3.0
      p
    }}
    Y[i] := s + A[i]
  }}
}}''', {{"N": 4, "M": 5}}, lambda: {{"A": [0.1, 0.2, 0.3, 0.4], "C": [0.0]*5}}),
    ("deferred_mul_lse_sum_inv", '''
bean deferred_mul_lse_sum_inv(A: f32[N], B: f32[N], C: f32[M]) -> (Y: f32[N]) {{
  par i in 0..N {{
    let (m, l, s) = tile_fold k in 0..M using Product(OnlineLSE, Sum) {{
      let p = A[i] * B[i]
      (lift_lse(C[k]), p)
    }}
    Y[i] := m + log(l) + s
  }}
}}''', {{"N": 4, "M": 5}}, lambda: {{"A": [1.0, -1.0, 2.0, 0.5], "B": [0.5, 2.0, -1.5, 3.0], "C": [0.1, -0.2, 0.3, 0.4, -0.5]}}),
    ("deferred_scale_sumvec_inv", '''
bean deferred_scale_sumvec_inv(A: f32[N], V: f32[N, D], C: f32[M]) -> (Y: f32[N, D]) {{
  par i in 0..N {{
    let acc = tile_fold k in 0..M using SumVec(D) {{
      let p = A[i] * V[i, :]
      p
    }}
    par d in 0..D {{ Y[i, d] := acc[d] }}
  }}
}}''', {{"N": 3, "M": 4, "D": 5}}, lambda: {{"A": [1.5, -2.0, 0.5], "V": [float(x + 1) * 0.1 for x in range(15)], "C": [0.0]*4}}),
    ("repeated_dim_2d", '''
bean repeated_dim_2d(A: f32[N, N]) -> (Y: f32[N]) {{
  par i in 0..N {{
    let s = tile_fold j in 0..N using Sum {{ A[i, j] }}
    Y[i] := s
  }}
}}''', {{"N": 4}}, lambda: {{"A": [float(x) * 0.25 for x in range(16)]}}),
]
for nm, bsrc, dims, mk_ins in def_1d_specs:
    tp = typecheck_program(parse_bean_source(bsrc))
    ins = mk_ins()
    ref = interpret_bean(tp, ins, dims)
    src_e = emit_pytorch(tp)
    if nm == "deferred_mul_inv_1d":
        assert "N = A.shape[0]" in src_e and "N = A.shape\\n" not in src_e, f"Bad 1D shape binding:\\n{{src_e}}"
        assert "M = C.shape[0]" in src_e and "M = C.shape\\n" not in src_e, f"Bad 1D shape binding:\\n{{src_e}}"
    if nm == "repeated_dim_2d":
        assert "N = A.shape[0]" in src_e and "N, N = A.shape" not in src_e, f"Bad repeated-dim shape binding:\\n{{src_e}}"
    for dev in devs:
        _, outs = run_pt(tp, ins, dims, dev=dev)
        got = outs[tp.program.outputs[0].name].detach().float().cpu()
        assert list(got.shape) == [dims[d] for d in tp.program.outputs[0].shape], f"Shape mismatch {{nm}}: {{got.shape}}"
        err_ref = max(abs(a - b) for a, b in zip(got.reshape(-1).tolist(), ref[tp.program.outputs[0].name]))
        assert err_ref < 1e-5, f"{{nm}} diverged from FP64 oracle: {{err_ref}}"

# (6b) Attention scores computed from contract(Q[q,:], Q[q,:]^T) (unchunked, 1-chunk, 2-chunk, multi-chunk & autograd!)
self_q_specs = [
    ("self_q_attn_norm", '''
bean self_q_attn_norm(Q: f32[N, D], V: f32[M, D]) -> (O: f32[N, D]) {{
  par q in 0..N {{
    let (m, l, o) = tile_fold kv in 0..M using OnlineSoftmax(D) {{
      let s = contract(Q[q, :], Q[q, :]^T)
      (lift_lse(s), V[kv, :])
    }}
    par d in 0..D {{ O[q, d] := o[d] / l }}
  }}
}}''', {{"N": 4, "M": 7, "D": 5}}),
    ("self_q_attn_raw_o", '''
bean self_q_attn_raw_o(Q: f32[N, D], V: f32[M, D]) -> (O: f32[N, D]) {{
  par q in 0..N {{
    let (m, l, o) = tile_fold kv in 0..M using OnlineSoftmax(D) {{
      let s = contract(Q[q, :], Q[q, :]^T)
      (lift_lse(s), V[kv, :])
    }}
    par d in 0..D {{ O[q, d] := o[d] }}
  }}
}}''', {{"N": 4, "M": 7, "D": 5}}),
    ("self_q_lse_contract", '''
bean self_q_lse_contract(Q: f32[N, D], V: f32[M, D]) -> (Y: f32[N, D]) {{
  par q in 0..N {{
    let (m, l) = tile_fold kv in 0..M using OnlineLSE {{
      let s = contract(Q[q, :], Q[q, :]^T)
      lift_lse(s)
    }}
    par d in 0..D {{ Y[q, d] := m + log(l) + Q[q, d] }}
  }}
}}''', {{"N": 4, "M": 7, "D": 5}}),
]
for nm, bsrc, dims in self_q_specs:
    tp = typecheck_program(parse_bean_source(bsrc))
    ins_rand = generate_inputs(tp, dims, seed=911)
    ref_rand = interpret_bean(tp, ins_rand, dims)
    for dev in devs:
        for cs in (None, dims["M"], 4, 2, 1):
            _, outs = run_pt(tp, ins_rand, dims, dev=dev, extra_kw={{"chunk_size": cs}})
            got = outs[tp.program.outputs[0].name].detach().float().cpu()
            assert list(got.shape) == [dims["N"], dims["D"]], f"{{nm}} cs={{cs}} bad shape {{got.shape}}"
            err_ref = max(abs(a - b) for a, b in zip(got.reshape(-1).tolist(), ref_rand[tp.program.outputs[0].name]))
            assert err_ref < 1e-5, f"{{nm}} cs={{cs}} dev={{dev}} diverged: {{err_ref}}"
    # Verify autograd works cleanly on self_q_attn_norm for unchunked & multi-chunk!
    if nm == "self_q_attn_norm":
        ns_sq = {{}}; exec(compile(emit_pytorch(tp), nm, "exec"), ns_sq)
        for cs in (None, 2, 1):
            Qs = torch.randn(4, 5, device=dev_g, requires_grad=True)
            Vs = torch.ones(4, 5, device=dev_g, requires_grad=True)
            Os = ns_sq[nm](Qs, Vs, chunk_size=cs)
            assert list(Os.shape) == [4, 5] and (Os - 1.0).abs().max().item() < 1e-6, f"Unit self-Q attn cs={{cs}} got {{Os}}"
            Os.sum().backward()
            assert Vs.grad is not None and (Vs.grad - 1.0).abs().max().item() < 1e-6
            assert Qs.grad is None or Qs.grad.abs().max().item() < 1e-6

print(f"OK inv_reductions=5 contractions=4 chunked=3 rand_gbean={{ok_rand}} domain=4 grads=3x(unchunked+chunked) edge_regs=8 devs={{devs}}")
"""
    pr_diff = subprocess.run([torch_py, "-c", diff_py_script], capture_output=True, text=True)
    assert pr_diff.returncode == 0, f"Test 17 PyTorch differential/gradient suite failed:\n{pr_diff.stdout}\n{pr_diff.stderr}"
    print(f"  [PASS] PyTorch invariant reductions, contractions, chunking, random .gbean, mixed-prec, domain faults & gradients: {pr_diff.stdout.strip()}")


def main() -> int:
    test_1_roundtrip_and_precedence()
    test_2_contracts_and_rejections()
    test_3_pruning_and_canonicalization()
    test_4_mandatory_mutations()
    test_5_direct_kir_negative_deadlock()
    test_6_frozen_controls_and_benchmarks()
    test_7_three_unseen_operators()
    test_8_evolution_first_class_api()
    test_9_total_gbean_fuzz()
    test_10_numerical_totality_and_independent_spec()
    test_11_evaluation_loophole_regressions()
    test_12_liger_and_pytorch_full_coverage()
    test_13_composable_algorithmic_primitives_and_total_gbean()
    test_14_nested_meta_optimization_and_isolation()
    test_15_compositional_bytecode_frozen_objectives_and_cuda_vm()
    test_16_pytorch_decompilation_and_rocm_backend()
    test_17_rocm_integration_pytorch_reductions_contractions_and_differential()
    print("\nALL 17 SEMANTICS-DRIVEN COMPILER, LIGER/PYTORCH, ROCM/HIP, COMPOSITIONAL BYTECODE & DIFFERENTIAL SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
