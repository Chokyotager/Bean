#!/usr/bin/env python3
"""Comprehensive Test Suite for Semantics-Preserving Optimization & Canonicalisation in Bean.

Covers:
  1. Constant folding & lexical constant propagation (ML + algorithmic ASTs)
  2. Dead-code elimination (DCE) across let-chains, tile_folds, loops, ifs, and bytecode
  3. Unreachable branch elimination (if/else capture-avoiding splice, mask folding, sole-output witness)
  4. Canonicalisation & semantic canonical hash invariance + idempotence
  5. Strict domain-fault & external-oracle side-effect preservation (adversarial)
  6. Bit-exact original `.gbean` genome & schedule preservation (ML + algorithmic)
  7. Algorithmic bytecode DCE/folding/branch-pruning + `pack_vm_instrs_u32` + GPU VM differential check
  8. Flagship `.bean`/`.gbean` kernels + KernelIR optimization + `beanc` CLI (`optimize`, `--opt`)
  9. Lean 4 machine-checked soundness audit (`Bean.Verified.OptSound`, 0 sorry, standard axioms only)
"""

from __future__ import annotations
import copy
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bean_ast import (
    BeanProgram, BinOp, ForStmt, IfStmt, LetStmt, NumLit, OracleDecl, Param,
    StoreStmt, VarRef, parse_bean_file, parse_bean_source,
)
from bean_gbean import GBeanFile, format_bean, format_gbean_file, parse_gbean_file
from bean_typecheck import typecheck_program
from bean_interp import (
    IntDomain, ResourceBudget, generate_inputs, interpret_bean_safe,
)
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_emit import emit_cpu, emit_cuda, emit_lean
from bean_emit_pytorch import emit_pytorch
from bean_alg_isa import (
    OP_BINOP_F, OP_CAST_CONST, OP_CMP_B, OP_ELSE, OP_END_BLOCK, OP_ENTER_IF,
    OP_STORE_OUT, T_OUT_F, CompiledBytecode, VMInstr, bytecode_to_bean_program,
    decode_algorithmic_bytecode, discover_tensor_layout, pack_vm_instrs_u32,
)
from bean_evo_api import CompilationCampaign
from bean_opt import (
    OptConfig, canonical_program_hash, canonicalize_program, optimize_bytecode,
    optimize_gbean, optimize_kernel_ir, optimize_program,
)


def _assert_outcomes_equal(o1, o2, label: str, tol: float = 1e-12) -> None:
    assert o1.ok == o2.ok, f"[{label}] ok mismatch: orig={o1.ok} ({o1.domain_fault}) vs opt={o2.ok} ({o2.domain_fault})"
    if not o1.ok:
        assert o1.domain_fault == o2.domain_fault, (
            f"[{label}] domain fault mismatch: orig={o1.domain_fault} vs opt={o2.domain_fault}"
        )
        return
    assert set(o1.outputs.keys()) == set(o2.outputs.keys()), f"[{label}] output keys mismatch"
    for k in o1.outputs:
        a, b = o1.outputs[k], o2.outputs[k]
        assert len(a) == len(b), f"[{label}] output {k} len mismatch"
        for i, (x, y) in enumerate(zip(a, b)):
            err = abs(float(x) - float(y))
            assert err <= tol, f"[{label}] output {k}[{i}] mismatch: orig={x} vs opt={y} (err={err})"
    assert set(o1.final_states.keys()) == set(o2.final_states.keys()), f"[{label}] state keys mismatch"
    for k in o1.final_states:
        a, b = o1.final_states[k], o2.final_states[k]
        assert len(a) == len(b), f"[{label}] state {k} len mismatch"
        for i, (x, y) in enumerate(zip(a, b)):
            err = abs(float(x) - float(y))
            assert err <= tol, f"[{label}] state {k}[{i}] mismatch: orig={x} vs opt={y} (err={err})"


def test_1_constant_folding_and_propagation() -> None:
    src = """
bean cf_demo(X: f32[R]) -> (Y: f32[R]) {
  par r in 0..R {
    let a = 2.0 + 3.0
    let b = a * 4.0
    let c = exp(0.0) + log(1.0) + sqrt(4.0) + rsqrt(1.0) + tanh(0.0)
    let d = abs(-3.0) + max(1.0, 2.0) + min(5.0, 1.0)
    let e = -(-X[r])
    Y[r] := e * 1.0 + 0.0 + (b + c + d) / 2.0
  }
}
"""
    prog = parse_bean_source(src)
    res = optimize_program(prog)
    assert res.stats.constants_folded > 0, "Expected constants to be folded"
    assert res.stats.dead_lets_eliminated >= 4, f"Expected propagated const lets eliminated, got {res.stats}"
    # Verify original AST is untouched
    assert len(prog.body[0].body) == 6
    # Verify optimized AST eliminated all 4 constant lets and folded constant sum to 15.0!
    opt_stmts = res.optimized_program.body[0].body
    opt_text = format_bean(res.optimized_program)
    assert len(opt_stmts) == 2 and "15.0" in opt_text, (
        f"Expected folded 15.0 store + single load let, got:\n{opt_text}"
    )
    for dead_const in ("let a =", "let b =", "let c =", "let d ="):
        assert dead_const not in opt_text
    # Differential check on FP64 interpreter
    tp_orig = typecheck_program(prog)
    tp_opt = typecheck_program(res.optimized_program)
    dims = {"R": 16}
    inp = generate_inputs(tp_orig, dims, seed=7)
    o1 = interpret_bean_safe(tp_orig, inp, dims)
    o2 = interpret_bean_safe(tp_opt, inp, dims)
    _assert_outcomes_equal(o1, o2, "constant_folding")
    print("[PASS] Test 1: Constant folding & lexical constant propagation")


def test_2_dead_code_elimination() -> None:
    src = """
bean dce_demo(X: f32[R, D]) -> (Y: f32[R, D]) {
  par r in 0..R {
    let dead_a = 1.5 + 2.5
    let dead_b = dead_a * 3.0
    let dead_fold = tile_fold d in 0..D using Sum {
      let unused_inner = X[r, d] * 2.0
      X[r, d]
    }
    let s = tile_fold d in 0..D using Sum {
      let dead_inside = X[r, d] + 1.0
      let sq = X[r, d] * X[r, d]
      sq
    }
    par d in 0..D {
      let dead_c = s * 0.5
      Y[r, d] := X[r, d] + s
    }
  }
}
"""
    prog = parse_bean_source(src)
    res = optimize_program(prog)
    assert res.stats.dead_lets_eliminated >= 5, f"Expected >=5 dead lets removed, got {res.stats}"
    opt_text = format_bean(res.optimized_program)
    for dead_name in ("dead_a", "dead_b", "dead_fold", "dead_inside", "dead_c"):
        assert dead_name not in opt_text, f"Dead binding {dead_name!r} survived DCE!\n{opt_text}"
    assert "dead_a" in format_bean(prog), "Original program must remain unmutated!"

    tp_orig = typecheck_program(prog)
    tp_opt = typecheck_program(res.optimized_program)
    dims = {"R": 6, "D": 8}
    inp = generate_inputs(tp_orig, dims, seed=11)
    _assert_outcomes_equal(
        interpret_bean_safe(tp_orig, inp, dims),
        interpret_bean_safe(tp_opt, inp, dims),
        "dce_ml",
    )
    print("[PASS] Test 2: Dead-code elimination (ML lets, nested folds, cascades)")


def test_3_unreachable_branch_and_capture_avoiding_splice() -> None:
    # Includes:
    #   - constant true `if` with shadowed `let x` (capture hazard!)
    #   - constant false `if` with dead faulting code in untaken then_body
    #   - constant `mask(true, ...)` with faulting untaken branch
    #   - identical branches `if (c) { A } else { A }`
    #   - dead pure `for` loop whose body is all dead code
    src = """
bean branch_demo(A: f32[D], N: i32) state (S: f32[D]) -> (Out0: f32[1], Out1: f32[1]) {
  let x = 10.0
  let cond_t = 1.0 < 2.0
  let cond_f = !(1.0 < 2.0)
  if (cond_t) {
    let x = 99.0
    Out0[0] := x
  } else {
    let bad = 1.0 / 0.0
    Out0[0] := bad
  }
  if (cond_f) {
    let bad2 = log(0.0)
    Out1[0] := bad2
  } else {
    let m = mask(cond_t, x, 1.0 / 0.0)
    Out1[0] := m
  }
  let dyn = A[clamp_idx(0, D)] < 0.0
  if (dyn) {
    let tmp = 1.0
    S[clamp_idx(0, D)] := 5.0
  } else {
    let tmp = 1.0
    S[clamp_idx(0, D)] := 5.0
  }
  for t in 0..N {
    let dead_loop_v = f32(t) + 1.0
  }
}
"""
    prog = parse_bean_source(src)
    res = optimize_program(prog)
    assert res.stats.unreachable_branches_eliminated >= 4, f"Expected >=4 unreachable branches eliminated, got {res.stats}"
    assert res.stats.dead_loops_eliminated >= 1, f"Expected dead loop eliminated, got {res.stats}"
    opt_text = format_bean(res.optimized_program)
    assert "if (" not in opt_text, f"All constant/identical ifs should be eliminated!\n{opt_text}"
    assert "for " not in opt_text, f"Empty dead loop should be eliminated!\n{opt_text}"
    assert "mask(" not in opt_text, f"Constant mask should be eliminated!\n{opt_text}"

    tp_orig = typecheck_program(prog)
    tp_opt = typecheck_program(res.optimized_program)
    dims = {"D": 4}
    inp = {"A": [-1.0, 2.0, 3.0, 4.0], "N": 5}
    o1 = interpret_bean_safe(tp_orig, inp, dims)
    o2 = interpret_bean_safe(tp_opt, inp, dims)
    assert o1.ok and o2.ok
    assert o1.outputs["Out0"] == [99.0] and o2.outputs["Out0"] == [99.0], f"Capture bug in Out0: {o2.outputs}"
    assert o1.outputs["Out1"] == [10.0] and o2.outputs["Out1"] == [10.0], f"Capture bug in Out1: {o2.outputs}"
    assert o1.final_states["S"][0] == 5.0 and o2.final_states["S"][0] == 5.0
    _assert_outcomes_equal(o1, o2, "unreachable_branch_capture_avoiding")

    # Edge case: sole output write only exists inside an unreachable branch -> MUST STILL typecheck!
    sole_src = """
bean sole_out_unreach(A: f32[D]) -> (Y: f32[1]) {
  if (1.0 == 2.0) {
    Y[0] := 42.0
  }
}
"""
    sole_prog = parse_bean_source(sole_src)
    sole_res = optimize_program(sole_prog)
    typecheck_program(sole_res.optimized_program)
    typecheck_program(sole_res.canonical_program)
    print("[PASS] Test 3: Unreachable branch elimination + capture-avoiding splice + sole-output safety")


def test_4_canonicalisation_and_hash_invariance() -> None:
    # Program A: clean minimal form
    src_a = """
bean canon_a(X: f32[R], W: f32[R]) -> (Y: f32[R]) {
  par r in 0..R {
    let c = W[r] < X[r]
    let v = X[r] * W[r] + 5.0
    Y[r] := mask(c, v, X[r])
  }
}
"""
    # Program B: renamed vars, dead code, unfolded constants, commuted +/*, flipped >, algebraic identities, unreachable if
    src_b = """
bean canon_b(X: f32[R], W: f32[R]) -> (Y: f32[R]) {
  par row_idx in 0..R {
    let junk1 = 7.0 * 8.0
    let cmp_gt = X[row_idx] > W[row_idx]
    let cmp_clean = !(!cmp_gt)
    let prod = (W[row_idx] * 1.0) * (-(-X[row_idx]))
    let five = 2.0 + 3.0
    let val = (five + prod) - 0.0
    Y[row_idx] := mask(cmp_clean, mask(1.0 == 1.0, val, 999.0), X[row_idx] + 0.0)
  }
}
"""
    pa = parse_bean_source(src_a)
    pb = parse_bean_source(src_b)
    oa = optimize_program(pa)
    ob = optimize_program(pb)
    assert oa.canonical_hash == ob.canonical_hash, (
        f"Expected identical canonical_hash!\nA ({oa.canonical_hash}):\n{format_bean(oa.canonical_program)}\n"
        f"B ({ob.canonical_hash}):\n{format_bean(ob.canonical_program)}"
    )
    assert oa.canonical_program.body == ob.canonical_program.body
    # Idempotence check
    oc = optimize_program(oa.canonical_program)
    assert oc.canonical_hash == oa.canonical_hash
    assert oc.canonical_program.body == oa.canonical_program.body
    # CompilationCampaign exposes canonical_spec_hash while keeping spec_hash untouched
    ca = CompilationCampaign(pa, target="cpu")
    cb = CompilationCampaign(pb, target="cpu")
    assert ca.spec_hash != cb.spec_hash, "Raw spec_hash must remain backwards-compatible!"
    assert ca.canonical_spec_hash == cb.canonical_spec_hash == oa.canonical_hash

    # Distinct mathematical expression MUST produce a DIFFERENT canonical hash!
    src_mut = src_a.replace("X[r] * W[r] + 5.0", "X[r] * W[r] - 5.0")
    om = optimize_program(parse_bean_source(src_mut))
    assert om.canonical_hash != oa.canonical_hash, "Semantically distinct program must have distinct canonical hash!"
    print(f"[PASS] Test 4: Canonicalisation & semantic hash equivalence (hash={oa.canonical_hash})")


def test_5_domain_fault_and_oracle_preservation() -> None:
    fault_cases = [
        ("div_by_zero", "let bad = 1.0 / 0.0"),
        ("log_domain", "let bad = log(0.0)"),
        ("sqrt_domain", "let bad = sqrt(-1.0)"),
        ("rsqrt_domain", "let bad = rsqrt(0.0)"),
        ("exp_overflow", "let bad = exp(1000.0)"),
        ("div_by_zero", "let bad = (1.0 / 0.0) * 0.0"),
    ]
    for expected_fault, bad_stmt in fault_cases:
        src = f"""
bean fault_chk(X: f32[R]) -> (Y: f32[R]) {{
  par r in 0..R {{
    {bad_stmt}
    Y[r] := X[r]
  }}
}}
"""
        prog = parse_bean_source(src)
        res = optimize_program(prog)
        tp_o = typecheck_program(prog)
        tp_p = typecheck_program(res.optimized_program)
        dims = {"R": 4}
        inp = generate_inputs(tp_o, dims, seed=3)
        o1 = interpret_bean_safe(tp_o, inp, dims)
        o2 = interpret_bean_safe(tp_p, inp, dims)
        assert not o1.ok and o1.domain_fault == expected_fault
        assert not o2.ok and o2.domain_fault == expected_fault, (
            f"Optimizer dropped domain fault {expected_fault!r} for `{bad_stmt}`!\n{format_bean(res.optimized_program)}"
        )

    # Dead oracle call MUST NEVER be eliminated!
    oracle_src = """
bean oracle_keep(X: f32[D], N: i32) state (S: f32[D]) oracle (obj(x: f32[D]) -> f32) -> (Out: f32[1]) {
  for t in 0..N {
    let unused_score = obj(S)
    let dead_math = 1.0 + 2.0
  }
  Out[0] := 1.0
}
"""
    oprog = parse_bean_source(oracle_src)
    ores = optimize_program(oprog)
    assert "obj(S)" in format_bean(ores.optimized_program), "Oracle call must NEVER be eliminated by DCE!"
    assert "dead_math" not in format_bean(ores.optimized_program), "Dead pure let inside oracle loop SHOULD be eliminated!"
    calls_orig, calls_opt = [0], [0]
    tp1, tp2 = typecheck_program(oprog), typecheck_program(ores.optimized_program)
    inp = {"X": [0.5, 0.5], "N": 4}
    dims = {"D": 2}
    o1 = interpret_bean_safe(tp1, inp, dims, oracles={"obj": lambda v: (calls_orig.__setitem__(0, calls_orig[0] + 1) or sum(x * x for x in v))})
    o2 = interpret_bean_safe(tp2, inp, dims, oracles={"obj": lambda v: (calls_opt.__setitem__(0, calls_opt[0] + 1) or sum(x * x for x in v))})
    _assert_outcomes_equal(o1, o2, "oracle_preservation")
    assert calls_orig[0] == calls_opt[0] == 4, f"Oracle eval count changed: {calls_orig[0]} vs {calls_opt[0]}"
    print("[PASS] Test 5: Domain-fault & external-oracle side-effect preservation")


def test_6_original_genome_preservation_and_random_gbean_fuzz() -> None:
    # A. Existing `.gbean` examples
    for gpath in (ROOT / "examples" / "flce_fwd.gbean", ROOT / "examples" / "rmsnorm_swiglu.gbean"):
        gf = parse_gbean_file(str(gpath))
        orig_genes = list(gf.genes)
        orig_scheds = {k: list(v) for k, v in gf.schedules.items()}
        orig_text = format_gbean_file(gf)

        opt_g = gf.optimize()
        assert list(gf.genes) == orig_genes, f"GBeanFile.genes mutated for {gpath.name}!"
        assert gf.schedules == orig_scheds, f"GBeanFile.schedules mutated for {gpath.name}!"
        assert format_gbean_file(gf) == orig_text, f"Serialized .gbean mutated for {gpath.name}!"
        assert list(opt_g.original_genes) == orig_genes
        assert list(opt_g.original_gbean.genes) == orig_genes
        assert gf.canonical_hash() == opt_g.canonical_hash

        tp_o = typecheck_program(gf.program)
        tp_p = typecheck_program(opt_g.optimized_program)
        dims = {d: 8 for d in tp_o.dims}
        inp = generate_inputs(tp_o, dims, seed=19)
        _assert_outcomes_equal(
            interpret_bean_safe(tp_o, inp, dims),
            interpret_bean_safe(tp_p, inp, dims),
            f"gbean_{gpath.name}",
        )

    # B. Random ML `.gbean` genome fuzzing (25 random byte genomes!)
    ml_in = [Param("X", "f32", ["R", "D"]), Param("W", "f32", ["D"])]
    ml_out = [Param("Y", "f32", ["R", "D"], is_output=True)]
    rng = random.Random(2026)
    total_ml_changes = 0
    for i in range(25):
        genes = [rng.randrange(256) for _ in range(rng.randint(8, 40))]
        gf = GBeanFile(f"rand_ml_{i}", ml_in, ml_out, list(genes), {"cpu": [1, 0, 2]})
        snap_genes = list(gf.genes)
        opt_g = optimize_gbean(gf)
        assert list(gf.genes) == snap_genes
        assert list(opt_g.original_genes) == snap_genes
        total_ml_changes += opt_g.program_result.stats.total_changes

        tp_o = typecheck_program(gf.program)
        tp_p = typecheck_program(opt_g.optimized_program)
        tp_c = typecheck_program(opt_g.canonical_program)
        dims = {"R": 4, "D": 4}
        inp = generate_inputs(tp_o, dims, seed=100 + i)
        o_orig = interpret_bean_safe(tp_o, inp, dims)
        o_opt = interpret_bean_safe(tp_p, inp, dims)
        o_can = interpret_bean_safe(tp_c, inp, dims)
        _assert_outcomes_equal(o_orig, o_opt, f"rand_ml_{i}_opt")
        _assert_outcomes_equal(o_orig, o_can, f"rand_ml_{i}_canon")
    assert total_ml_changes > 0, "Expected random ML genomes to trigger optimizations"

    # C. Random Algorithmic `.gbean` genome fuzzing (25 random compositional byte genomes!)
    alg_in = [Param("Init", "f32", ["P", "D"]), Param("steps", "i32", []), Param("seed", "i32", [])]
    alg_st = [
        Param("Pop", "f32", ["P", "D"], is_state=True),
        Param("Fit", "f32", ["P"], is_state=True),
        Param("Trial", "f32", ["D"], is_state=True),
        Param("BestX", "f32", ["D"], is_state=True),
        Param("BestF", "f32", ["1"], is_state=True),
    ]
    alg_or = [OracleDecl("obj", "f32", "D", "f32")]
    alg_out = [
        Param("OutX", "f32", ["D"], is_output=True),
        Param("OutF", "f32", ["1"], is_output=True),
    ]

    total_alg_ast_changes = 0
    total_vm_pruned = 0
    for i in range(25):
        genes = [rng.randrange(256) for _ in range(rng.randint(16, 64))]
        gf = GBeanFile(f"rand_alg_{i}", alg_in, alg_out, list(genes), {}, states=alg_st, oracles=alg_or)
        snap = list(gf.genes)
        opt_g = optimize_gbean(gf)
        assert list(gf.genes) == snap
        assert list(opt_g.original_genes) == snap
        assert opt_g.bytecode_result is not None
        assert list(opt_g.bytecode_result.original_genes) == snap
        total_alg_ast_changes += opt_g.program_result.stats.total_changes
        total_vm_pruned += (
            opt_g.bytecode_result.stats.dead_vm_instrs_eliminated
            + opt_g.bytecode_result.stats.unreachable_vm_branches_eliminated
            + opt_g.bytecode_result.stats.folded_vm_instrs
        )
        # Ensure optimized bytecode packs cleanly into 4 x u32 words!
        words = pack_vm_instrs_u32(opt_g.bytecode_result.optimized_bytecode)
        assert len(words) == 4 * len(opt_g.bytecode_result.optimized_bytecode.instrs)

        tp_o = typecheck_program(gf.program)
        tp_p = typecheck_program(opt_g.optimized_program)
        dims = {"P": 4, "D": 3}
        inp = {"Init": [0.1 * (k + 1) for k in range(12)], "steps": 3, "seed": 42 + i}
        obj_fn = lambda vec: sum((x - 0.25) ** 2 for x in vec)
        bud = ResourceBudget(max_steps=50_000, max_oracle_evals=500)
        o1 = interpret_bean_safe(tp_o, inp, dims, oracles={"obj": obj_fn}, budget=bud)
        o2 = interpret_bean_safe(tp_p, inp, dims, oracles={"obj": obj_fn}, budget=bud)
        _assert_outcomes_equal(o1, o2, f"rand_alg_{i}", tol=1e-9)

    assert total_alg_ast_changes > 0 and total_vm_pruned > 0
    print(
        f"[PASS] Test 6: Original genome preservation + 50 random .gbean differential fuzz tests "
        f"(ml_changes={total_ml_changes}, alg_ast_changes={total_alg_ast_changes}, vm_pruned={total_vm_pruned})"
    )


def test_7_bytecode_optimizer_targeted_and_gpu_vm() -> None:
    alg_in = [Param("Init", "f32", ["P", "D"]), Param("steps", "i32", []), Param("seed", "i32", [])]
    alg_st = [
        Param("Pop", "f32", ["P", "D"], is_state=True),
        Param("Fit", "f32", ["P"], is_state=True),
        Param("Trial", "f32", ["D"], is_state=True),
        Param("BestX", "f32", ["D"], is_state=True),
        Param("BestF", "f32", ["1"], is_state=True),
    ]
    alg_or = [OracleDecl("obj", "f32", "D", "f32")]
    alg_out = [
        Param("OutX", "f32", ["D"], is_output=True),
        Param("OutF", "f32", ["1"], is_output=True),
    ]
    layout = discover_tensor_layout(alg_in, alg_out, alg_st, alg_or)

    # Hand-crafted bytecode with:
    #   - Constant binary add: f[8] = f[1] + f[6] (1.0 + 2.0 = 3.0)
    #   - Dead pure instruction: f[9] = f[1] * f[6] (unused!)
    #   - Constant false if: if b[1] { out_f := f[0] } else { out_f := f[8] }
    instrs = [
        VMInstr(OP_BINOP_F, 0, 8, 1, 6, 0, 0.0, 0),    # pc 0: f[8] = 1.0 + 2.0 -> folds to 3.0
        VMInstr(OP_BINOP_F, 2, 9, 1, 6, 0, 0.0, 0),    # pc 1: f[9] = 1.0 * 2.0 -> DEAD!
        VMInstr(OP_ENTER_IF, 1, 0, 1, 0, 0, 0.0, 5),   # pc 2: if b[1] (false) -> else at pc 5
        VMInstr(OP_STORE_OUT, T_OUT_F, 0, 0, 0, 0),    # pc 3: unreachable then
        VMInstr(OP_ELSE, 0, 0, 0, 0, 0, 0.0, 7),       # pc 4: end at 7
        VMInstr(OP_STORE_OUT, T_OUT_F, 0, 0, 0, 8),    # pc 5: reachable else: out_f := f[8]
        VMInstr(OP_END_BLOCK, 0, 0, 0, 0, 0, 0.0, 0),  # pc 6
    ]
    cb = CompiledBytecode(instrs=instrs, layout=layout, consumed_bytes=28, raw_gene_len=28)
    raw_genes = list(range(28))
    opt_bc = optimize_bytecode(cb, raw_genes)
    assert list(opt_bc.original_genes) == raw_genes
    assert len(opt_bc.original_bytecode.instrs) == 7
    assert opt_bc.stats.folded_vm_instrs >= 1
    assert opt_bc.stats.dead_vm_instrs_eliminated >= 1
    assert opt_bc.stats.unreachable_vm_branches_eliminated >= 1
    assert len(opt_bc.optimized_bytecode.instrs) < len(cb.instrs)
    words = pack_vm_instrs_u32(opt_bc.optimized_bytecode)
    assert len(words) == 4 * len(opt_bc.optimized_bytecode.instrs)

    # Live GPU CUDA VM differential check (runs whenever an idle GPU is available; NEVER swallows AssertionError!)
    gpu_checked = False
    gpu_idle = False
    try:
        from bean_hw import detect_gpu_hardware
        hw_cu = detect_gpu_hardware("cuda", ROOT)
        if hw_cu.available and (ROOT / "build" / "libbean_alg_vm.so").exists():
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if smi.returncode == 0:
                first_line = smi.stdout.strip().splitlines()[0].split(",")
                util, mem_mb = int(first_line[0].strip()), int(first_line[1].strip())
                gpu_idle = (util < 15 and mem_mb < 1024)
    except Exception:
        gpu_idle = False

    if gpu_idle:
        from bean_cuda_vm import CudaAlgVM
        vm = CudaAlgVM("cuda")
        rng = random.Random(777)
        genomes = [[rng.randrange(256) for _ in range(48)] for _ in range(32)]
        snap_genomes = [list(g) for g in genomes]
        task = (4, 4, 4, 17, "quadratic", 0.0, [0.2 * (k - 7) for k in range(16)], [0.1] * 4, [1.0] * 4, [1.0] * 4)
        bud = ResourceBudget(max_steps=50_000, max_oracle_evals=500)
        r_orig = vm.run_batch(genomes, alg_in, alg_out, alg_st, alg_or, [task], budget=bud, optimize_bytecode_ir=False)
        r_opt = vm.run_batch(genomes, alg_in, alg_out, alg_st, alg_or, [task], budget=bud, optimize_bytecode_ir=True)
        assert genomes == snap_genomes, "CUDA VM run_batch mutated caller genomes!"
        total_steps_saved = 0
        for b in range(len(genomes)):
            so1 = r_orig.slot_outcomes[b][0]
            so2 = r_opt.slot_outcomes[b][0]
            assert so1.ok == so2.ok and so1.fault_name == so2.fault_name, (
                f"CUDA VM fault mismatch on genome {b}: {so1} vs {so2}"
            )
            assert so1.evals_used == so2.evals_used, (
                f"CUDA VM oracle evals changed on genome {b}: {so1.evals_used} vs {so2.evals_used}"
            )
            if so1.ok:
                assert so2.steps_used <= so1.steps_used, f"Optimized bytecode took MORE steps on genome {b}!"
                total_steps_saved += (so1.steps_used - so2.steps_used)
                assert abs(so1.verified_obj - so2.verified_obj) <= 1e-5, (
                    f"CUDA VM verified_obj mismatch on genome {b}: {so1.verified_obj} vs {so2.verified_obj}"
                )
                assert abs(so1.reported_f - so2.reported_f) <= 1e-5, (
                    f"CUDA VM reported_f mismatch on genome {b}: {so1.reported_f} vs {so2.reported_f}"
                )
                for d_i in range(len(so1.out_x)):
                    assert abs(so1.out_x[d_i] - so2.out_x[d_i]) <= 1e-5
        gpu_checked = True
        print(f"  [gpu] CUDA VM 32-genome differential check PASSED (steps_saved={total_steps_saved})")

    print(f"[PASS] Test 7: Bytecode optimizer + pack_vm_instrs_u32 (cuda_vm_diff_checked={gpu_checked})")


def test_8_flagship_kernels_kir_and_cli() -> None:
    examples = [
        "flce_fwd.gbean",
        "rmsnorm_swiglu.gbean",
        "layernorm_gelu.bean",
        "online_softmax.bean",
        "fused_swiglu_linear.bean",
        "flash_attn_fwd.bean",
        "rope_fwd.bean",
        "groupnorm_fwd.bean",
        "bf16_linear_gelu.bean",
        "meta_anneal_opt.bean",
        "meta_pop_opt.bean",
    ]
    for name in examples:
        p = ROOT / "examples" / name
        if name.endswith(".gbean"):
            gf = parse_gbean_file(str(p))
            opt_res = gf.optimize().program_result
            prog = gf.program
        else:
            prog = parse_bean_file(str(p))
            opt_res = optimize_program(prog)

        tp_o = typecheck_program(prog)
        tp_p = typecheck_program(opt_res.optimized_program)
        # Verify canonical idempotence
        assert optimize_program(opt_res.canonical_program).canonical_hash == opt_res.canonical_hash

        # Verify lowering + KernelIR optimization + CPU/PyTorch emission
        schema = derive_schedule_schema(tp_p, target="cpu", prune_inactive=True)
        q = schema.default_vector()
        km = lower_typed_program(tp_p, "cpu", schema.unpack(q), q)
        km_opt, _ = optimize_kernel_ir(km)
        cpp = emit_cpu(km_opt, f"bean_{prog.name}_cpu")
        assert len(cpp) > 100
        if not prog.is_algorithmic:
            py_src = emit_pytorch(tp_p)
            assert f"def {prog.name}" in py_src

        # FP64 interpreter equivalence on flagship kernels
        if not prog.is_algorithmic:
            dims = {d: 8 for d in tp_o.dims}
            if "G" in dims:
                dims["G"] = 2
            if "H" in dims:
                dims["H"] = 8
            inp = generate_inputs(tp_o, dims, seed=23)
            _assert_outcomes_equal(
                interpret_bean_safe(tp_o, inp, dims),
                interpret_bean_safe(tp_p, inp, dims),
                f"flagship_{name}",
            )

    # CLI tests: `beanc optimize --json`, `beanc compile --opt`, `beanc decompile --opt`
    with tempfile.TemporaryDirectory(prefix="bean_opt_cli_") as td:
        r_json = subprocess.run(
            [sys.executable, str(ROOT / "src" / "beanc.py"), "optimize",
             str(ROOT / "examples" / "rmsnorm_swiglu.gbean"), "--json"],
            capture_output=True, text=True, check=True,
        )
        info = json.loads(r_json.stdout)
        assert info["original_genome_preserved"] is True
        assert info["original_genome_len"] > 0
        assert len(info["canonical_hash"]) == 16

        r_co = subprocess.run(
            [sys.executable, str(ROOT / "src" / "beanc.py"), "compile",
             str(ROOT / "examples" / "flce_fwd.gbean"), "--targets", "cpu,pytorch",
             "--opt", "--out-dir", td],
            capture_output=True, text=True, check=True,
        )
        manifest = json.loads((Path(td) / "flce_fwd_manifest.json").read_text(encoding="utf-8"))
        assert manifest["optimization"]["original_genome_preserved"] is True
        assert len(manifest["optimization"]["canonical_hash"]) == 16

        r_dc = subprocess.run(
            [sys.executable, str(ROOT / "src" / "beanc.py"), "decompile",
             str(ROOT / "examples" / "rmsnorm_swiglu.gbean"), "--to", "bean", "--opt", "--canonical"],
            capture_output=True, text=True, check=True,
        )
        assert "bean rmsnorm_swiglu" in r_dc.stdout

    print(f"[PASS] Test 8: All {len(examples)} flagship kernels + KernelIR opt + beanc CLI (--opt / optimize)")


def test_9_lean4_opt_soundness_audit() -> None:
    lean_dir = ROOT / "lean"
    r_bld = subprocess.run(["lake", "build", "Bean.Verified.OptSound"], cwd=str(lean_dir), capture_output=True, text=True)
    assert r_bld.returncode == 0, f"Lean build failed:\n{r_bld.stdout}\n{r_bld.stderr}"
    audit_code = """
import Bean.Verified.OptSound
#print axioms Bean.Verified.optDeadLetF_sound
#print axioms Bean.Verified.optUnreachIf_true_sound
#print axioms Bean.Verified.optUnreachIf_false_sound
#print axioms Bean.Verified.optMask_true_sound
#print axioms Bean.Verified.optCommute_binop_sound
#print axioms Bean.Verified.optCanonicalize_gt_sound
#print axioms Bean.Verified.optConstFold_binop_sound
"""
    r_ax = subprocess.run(
        ["lake", "env", "lean", "--stdin"], input=audit_code, cwd=str(lean_dir), capture_output=True, text=True
    )
    assert r_ax.returncode == 0, f"Lean axiom audit failed:\n{r_ax.stdout}\n{r_ax.stderr}"
    assert "sorryAx" not in r_ax.stdout and "sorryAx" not in r_ax.stderr, f"sorryAx detected!\n{r_ax.stdout}"
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    for line in r_ax.stdout.strip().splitlines():
        if "depends on axioms:" in line:
            ax_str = line.split("[", 1)[1].split("]", 1)[0]
            used = {a.strip() for a in ax_str.split(",") if a.strip()}
            assert used <= allowed, f"Unexpected axioms in {line}: {used - allowed}"
    print("[PASS] Test 9: Lean 4 Bean.Verified.OptSound built with 0 sorry & standard axioms only")


def main() -> int:
    test_1_constant_folding_and_propagation()
    test_2_dead_code_elimination()
    test_3_unreachable_branch_and_capture_avoiding_splice()
    test_4_canonicalisation_and_hash_invariance()
    test_5_domain_fault_and_oracle_preservation()
    test_6_original_genome_preservation_and_random_gbean_fuzz()
    test_7_bytecode_optimizer_targeted_and_gpu_vm()
    test_8_flagship_kernels_kir_and_cli()
    test_9_lean4_opt_soundness_audit()
    print("\nALL 9 OPTIMIZATION & CANONICALISATION TEST SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
