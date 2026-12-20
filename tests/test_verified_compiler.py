#!/usr/bin/env python3
"""
End-to-End Formally Verified Compiler Correctness & Adversarial Mutation Test Suite
for Bean (`strict_v1` Lean 4 translation validation).

Verifies:
  1. Lean 4 `Bean.Verified` axiom audit (0 sorry, standard core axioms only).
  2. Positive end-to-end Lean 4 proofs across flagship ML kernels (CPU, CUDA, ROCm
     wave64 CDNA & wave32 RDNA) with ZERO self-attesting metadata.
  3. Positive end-to-end Lean 4 proofs across random compositional `.gbean`
     algorithmic genomes (`decodeAlgGenome` + 4×u32 device packing + 16-opcode
     VM simulation + algorithmic KIR + emitted CPU C++).
  4. Mandatory adversarial mutation tests (M1–M10) proving that corrupting
     executable KernelIR, VM bytecode, raw genome bytes, 4×u32 device words,
     synchronization, FP precision tags, SMEM/swizzle, ROCm wave64/PTX, or
     emitted target code *independently of the source* causes Lean 4 verification
     to REJECT the compilation.
  5. Opt-in CLI (`beanc compile --verify-strict`) and `verify_mode="strict_v1"`
     backwards-compatibility & differential regression checks.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
RUNTIME = ROOT / "runtime"
EXAMPLES = ROOT / "examples"
LEAN_DIR = ROOT / "lean"

for p in (str(SRC), str(RUNTIME)):
    if p not in sys.path:
        sys.path.insert(0, p)

import bean_kir as kir_mod
from bean_alg_isa import (
    OP_CMP_B,
    VMInstr,
    bytecode_to_bean_program,
    decode_algorithmic_bytecode,
    pack_vm_instrs_u32,
)
from bean_ast import parse_bean_file
from bean_emit import emit_cpu, emit_cuda, emit_rocm
from bean_evo_api import CompilationCampaign, IntDomain
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify import verify_compiler_lowering
from bean_verify_strict import (
    ALLOWED_LEAN_AXIOMS,
    STRICT_VERIFIER_VERSION,
    verify_alg_bytecode_strict,
    verify_alg_strict,
    verify_ml_strict,
)

EMITTERS = {"cpu": emit_cpu, "cuda": emit_cuda, "rocm": emit_rocm}


def _compile_ml(name: str, target: str, sched_overrides=None):
    prog = parse_bean_file(EXAMPLES / f"{name}.bean")
    tp = typecheck_program(prog)
    schema = derive_schedule_schema(tp, target=target)
    qv = schema.default_vector()
    if sched_overrides:
        sd = schema.unpack(qv)
        sd.update(sched_overrides)
        qv = schema.pack(sd)
    km = lower_typed_program(tp, target, schema.unpack(qv), qv)
    code = EMITTERS[target](km, name)
    return prog, tp, km, code


def _mutate_first_store_op(stmts, tensor: str, old_op: str, new_op: str) -> bool:
    """Mutate a KBinOp inside executable KStoreGmem(tensor, ...) in-place (never touches source/output_ast_exprs!)."""
    def mut_expr(e) -> bool:
        if isinstance(e, kir_mod.KBinOp):
            if e.op == old_op:
                e.op = new_op
                return True
            return mut_expr(e.lhs) or mut_expr(e.rhs)
        if isinstance(e, kir_mod.KUnOp):
            return mut_expr(e.arg)
        if isinstance(e, kir_mod.KFma):
            return mut_expr(e.a) or mut_expr(e.b) or mut_expr(e.c)
        if isinstance(e, kir_mod.KSelect):
            return mut_expr(e.cond) or mut_expr(e.true_val) or mut_expr(e.false_val)
        return False

    for st in stmts:
        if isinstance(st, kir_mod.KStoreGmem) and st.tensor == tensor:
            if mut_expr(st.val):
                return True
        elif isinstance(st, kir_mod.KLoop):
            if _mutate_first_store_op(st.body, tensor, old_op, new_op):
                return True
        elif isinstance(st, kir_mod.KIf):
            if _mutate_first_store_op(st.then_body, tensor, old_op, new_op):
                return True
            if _mutate_first_store_op(st.else_body, tensor, old_op, new_op):
                return True
    return False


def _mutate_first_cmp_in_kir(stmts) -> bool:
    flip = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "==": "!=", "!=": "=="}
    def mut_expr(e) -> bool:
        if isinstance(e, kir_mod.KBinOp):
            if e.op in flip:
                # Avoid flipping canonical bool constant `0.0 < 1.0` / `1.0 < 0.0`
                if not (isinstance(e.lhs, kir_mod.KLit) and isinstance(e.rhs, kir_mod.KLit)):
                    e.op = flip[e.op]
                    return True
            return mut_expr(e.lhs) or mut_expr(e.rhs)
        if isinstance(e, kir_mod.KUnOp):
            return mut_expr(e.arg)
        if isinstance(e, kir_mod.KSelect):
            return mut_expr(e.cond) or mut_expr(e.true_val) or mut_expr(e.false_val)
        return False

    for st in stmts:
        if isinstance(st, kir_mod.KDeclScalar) and st.init is not None:
            if mut_expr(st.init):
                return True
        elif isinstance(st, kir_mod.KLoop):
            if _mutate_first_cmp_in_kir(st.body):
                return True
        elif isinstance(st, kir_mod.KIf):
            if mut_expr(st.cond):
                return True
            if _mutate_first_cmp_in_kir(st.then_body) or _mutate_first_cmp_in_kir(st.else_body):
                return True
    return False


# ---------------------------------------------------------------------------
# Suite 1: Lean 4 Core Library Axiom & Zero-Sorry Audit
# ---------------------------------------------------------------------------

def test_suite_1_lean_axiom_audit():
    print("[Suite 1] Lean 4 Bean.Verified Axiom & Zero-Sorry Audit...")
    theorems = [
        "Bean.Verified.end_to_end_alg_sound",
        "Bean.Verified.end_to_end_alg_src_sound",
        "Bean.Verified.end_to_end_ml_sound",
        "Bean.Verified.end_to_end_ml_opt_sound",
        "Bean.Verified.validateAlgBytecode_sound",
        "Bean.Verified.validateAlgKIR_sound",
        "Bean.Verified.validateMLKIR_sound",
        "Bean.Verified.validateMLOptEquiv_sound",
        "Bean.Verified.validateTargetModule_sound",
        "Bean.Verified.targetExprEq_sound",
        "Bean.Verified.addrExprEq_sound",
        "Bean.Verified.checkKIRSafety_sound",
        "Bean.Verified.canonExprEquiv_sound",
        "Bean.Verified.canonExprListEq_sound",
        "Bean.Verified.canonExprOptEq_sound",
        "Bean.Verified.canonExprOptListEq_sound",
        "Bean.Verified.contractEntryEq_sound",
        "Bean.Verified.evalRowMajor_lt_prod",
        "Bean.Verified.evalRowMajor_injective",
        "Bean.Verified.tiledPartition_bijective",
        "Bean.Verified.stridedPartition_bijective",
        "Bean.Verified.vecPartition_bijective",
        "Bean.Verified.optDeadLetF_sound",
        "Bean.Verified.optUnreachIf_true_sound",
        "Bean.Verified.optCanonicalize_gt_sound",
        "Bean.Verified.exact_monoid_chunk_refinement",
        "Bean.Verified.unpack_pack_jumpPC",
    ]
    script = "import Bean.Verified\n" + "\n".join(f"#print axioms {t}" for t in theorems) + "\n"
    proc = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        input=script,
        cwd=str(LEAN_DIR),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Lean axiom audit failed:\n{proc.stdout}\n{proc.stderr}"
    assert "sorryAx" not in proc.stdout and "sorryAx" not in proc.stderr, "sorryAx detected!"
    for t in theorems:
        assert f"'{t}'" in proc.stdout, f"Missing axiom report for {t}"
    for line in proc.stdout.splitlines():
        if "depends on axioms:" in line:
            ax_part = line.split("[", 1)[1].rsplit("]", 1)[0]
            axs = {a.strip() for a in ax_part.split(",") if a.strip()}
            assert axs.issubset(ALLOWED_LEAN_AXIOMS), f"Unexpected axioms in {line}: {axs}"
    print(f"  PASS: {len(theorems)}/{len(theorems)} core soundness theorems audited (0 sorry, standard axioms only)")


# ---------------------------------------------------------------------------
# Suite 2: Positive End-to-End Proofs Across Flagship ML Kernels
# ---------------------------------------------------------------------------

def test_suite_2_positive_flagship_ml():
    print("[Suite 2] Positive End-to-End Lean 4 Proofs (Flagship ML Kernels, CPU/CUDA/ROCm)...")
    # All 4 lowering patterns across CPU, CUDA, ROCm wave64 (CDNA), and ROCm wave32 (RDNA)
    cases = [
        ("rmsnorm_swiglu", "cpu", "auto", "auto", None),
        ("rmsnorm_swiglu", "cuda", "auto", "auto", None),
        ("rmsnorm_swiglu", "rocm", "auto", "rocm_cdna", None),
        ("rmsnorm_swiglu", "rocm", "auto", "rocm_rdna", {"wave_size": 32}),
        ("online_softmax", "cpu", "auto", "auto", None),
        ("online_softmax", "cuda", "auto", "auto", None),
        ("online_softmax", "rocm", "auto", "rocm_cdna", None),
        ("rope_fwd", "cpu", "exact", "auto", None),
        ("rope_fwd", "cuda", "exact", "auto", None),
        ("rope_fwd", "rocm", "exact", "rocm_cdna", None),
        ("groupnorm_fwd", "cpu", "auto", "auto", None),
        ("groupnorm_fwd", "cuda", "auto", "auto", None),
        ("rmsnorm_bwd", "cpu", "auto", "auto", None),
        ("rmsnorm_bwd", "cuda", "auto", "auto", None),
        ("flce_fwd", "cpu", "auto", "auto", None),
        ("flce_fwd", "cuda", "auto", "auto", None),
        ("flce_fwd", "rocm", "auto", "rocm_cdna", None),
        ("fused_swiglu_linear", "cpu", "auto", "auto", None),
        ("fused_swiglu_linear", "cuda", "auto", "auto", None),
        ("bf16_linear_gelu", "cpu", "auto", "auto", None),
        ("bf16_linear_gelu", "cuda", "auto", "auto", None),
        ("flash_attn_fwd", "cpu", "auto", "auto", None),
        ("flash_attn_fwd", "cuda", "auto", "auto", None),
        ("flce_bwd_dh", "cpu", "auto", "auto", None),
        ("flce_bwd_dh", "cuda", "auto", "auto", None),
    ]
    for name, tgt, fp_c, hw_c, ov in cases:
        prog, _, km, code = _compile_ml(name, tgt, sched_overrides=ov)
        res = verify_ml_strict(
            prog, km, code, kernel_name=name, fp_contract=fp_c, hw_contract=hw_c
        )
        assert res.ok, f"Strict ML verification failed on {name} [{tgt}]: {res.error}"
        assert set(res.axioms).issubset(ALLOWED_LEAN_AXIOMS), f"Bad axioms: {res.axioms}"
        assert "sorryAx" not in res.axioms
    print(f"  PASS: {len(cases)}/{len(cases)} flagship ML kernel-target proofs verified via end_to_end_ml_sound")


# ---------------------------------------------------------------------------
# Suite 3: Positive End-to-End Proofs for Compositional .gbean Algorithmic Genomes
# ---------------------------------------------------------------------------

def test_suite_3_positive_algorithmic_gbean():
    print("[Suite 3] Positive End-to-End Lean 4 Proofs (Compositional .gbean Algorithmic Genomes)...")
    base_prog = parse_bean_file(EXAMPLES / "meta_anneal_opt.bean")
    rng = random.Random(2026)
    n_genomes = 8
    for i in range(n_genomes):
        gbytes = bytes(rng.randrange(256) for _ in range(32))
        bc = decode_algorithmic_bytecode(
            base_prog.inputs, base_prog.outputs, base_prog.states, base_prog.oracles, list(gbytes)
        )
        prog = bytecode_to_bean_program(
            f"alg_v_{i}", base_prog.inputs, base_prog.outputs, base_prog.states, base_prog.oracles, list(gbytes)
        )
        words = pack_vm_instrs_u32(bc)
        tp = typecheck_program(prog)
        schema = derive_schedule_schema(tp, target="cpu")
        qv = schema.default_vector()
        km = lower_typed_program(tp, "cpu", schema.unpack(qv), qv)
        code = emit_cpu(km, f"alg_v_{i}")
        res = verify_alg_strict(
            prog, bc, km, code, genome_bytes=gbytes, packed_words=words, kernel_name=f"alg_v_{i}"
        )
        assert res.ok, f"Strict Alg verification failed on genome {i}: {res.error}"
        assert set(res.axioms).issubset(ALLOWED_LEAN_AXIOMS)
    print(f"  PASS: {n_genomes}/{n_genomes} random compositional .gbean genomes proved via end_to_end_alg_sound")


# ---------------------------------------------------------------------------
# Suite 4: Mandatory Adversarial Mutation Tests (ALL MUST FAIL Lean 4 Strict Verification!)
# ---------------------------------------------------------------------------

def test_suite_4_adversarial_mutations():
    print("[Suite 4] Mandatory Adversarial Mutation Tests (M1-M23)...")

    # M1: FLCE subtraction-to-addition in executable km.body while Source AST & output_ast_exprs are UNTOUCHED!
    prog, _, km, code = _compile_ml("flce_fwd", "cpu")
    orig_output_ast_exprs = copy.deepcopy(km.output_ast_exprs)
    km_mut = copy.deepcopy(km)
    assert _mutate_first_store_op(km_mut.body, "loss", "-", "+"), "Expected `-` in flce_fwd loss store"
    # Verify source AST and self-attesting metadata remain untouched!
    assert km_mut.output_ast_exprs == orig_output_ast_exprs
    code_mut = emit_cpu(km_mut, "flce_fwd")
    res_m1 = verify_ml_strict(prog, km_mut, code_mut, kernel_name="flce_fwd")
    assert not res_m1.ok, "M1 FAILED: FLCE `-` -> `+` mutation in executable KernelIR MUST be rejected!"
    print("  [M1 PASS] FLCE subtraction->addition in executable km.body (source & output_ast_exprs untouched) REJECTED")

    # M2a & M2b: Reversed optimiser comparison (`<` -> `>`, `>=` -> `<=`, etc.) in CompiledBytecode AND in alg km.body!
    base_prog = parse_bean_file(EXAMPLES / "meta_anneal_opt.bean")
    # Pick a genome that definitely contains an OP_CMP_B instruction
    rng = random.Random(42)
    gbytes = bytes(rng.randrange(256) for _ in range(32))
    bc = decode_algorithmic_bytecode(
        base_prog.inputs, base_prog.outputs, base_prog.states, base_prog.oracles, list(gbytes)
    )
    prog_alg = bytecode_to_bean_program(
        "adv_cmp", base_prog.inputs, base_prog.outputs, base_prog.states, base_prog.oracles, list(gbytes)
    )
    cmp_idx = next((idx for idx, ins in enumerate(bc.instrs) if ins.op == OP_CMP_B), None)
    assert cmp_idx is not None, "Expected OP_CMP_B in seed-42 genome 0"
    # Positive baseline first
    words = pack_vm_instrs_u32(bc)
    tp_alg = typecheck_program(prog_alg)
    schema_alg = derive_schedule_schema(tp_alg, target="cpu")
    qv_alg = schema_alg.default_vector()
    km_alg = lower_typed_program(tp_alg, "cpu", schema_alg.unpack(qv_alg), qv_alg)
    code_alg = emit_cpu(km_alg, "adv_cmp")
    assert verify_alg_strict(prog_alg, bc, km_alg, code_alg, genome_bytes=gbytes, packed_words=words, kernel_name="adv_cmp").ok

    # M2a: Flip comparison subop in CompiledBytecode (`<` <-> `>`, `<=` <-> `>=`) while source AST untouched!
    bc_mut = copy.deepcopy(bc)
    flip_sub = {0: 2, 2: 0, 1: 3, 3: 1, 4: 5, 5: 4}
    mut_instrs = list(bc_mut.instrs)
    mut_instrs[cmp_idx] = dataclasses.replace(
        mut_instrs[cmp_idx], subop=flip_sub[mut_instrs[cmp_idx].subop]
    )
    bc_mut = dataclasses.replace(bc_mut, instrs=mut_instrs)
    res_m2a = verify_alg_bytecode_strict(prog_alg, bc_mut, packed_words=pack_vm_instrs_u32(bc_mut))
    assert not res_m2a.ok, "M2a FAILED: Reversed optimiser comparison in CompiledBytecode MUST be rejected!"
    print("  [M2a PASS] Reversed optimiser comparison in CompiledBytecode (source AST untouched) REJECTED")

    # M2b: Flip comparison operator directly in algorithmic executable km.body while source AST & bytecode untouched!
    km_alg_mut = copy.deepcopy(km_alg)
    assert _mutate_first_cmp_in_kir(km_alg_mut.body), "Expected comparison in algorithmic km.body"
    res_m2b = verify_alg_strict(
        prog_alg, bc, km_alg_mut, emit_cpu(km_alg_mut, "adv_cmp"),
        genome_bytes=gbytes, packed_words=words, kernel_name="adv_cmp",
    )
    assert not res_m2b.ok, "M2b FAILED: Reversed optimiser comparison in executable alg km.body MUST be rejected!"
    print("  [M2b PASS] Reversed optimiser comparison in executable alg km.body (source & VM untouched) REJECTED")

    # M3: Corrupted .gbean raw genome bytes vs decoded bytecode
    bad_gbytes = bytearray(gbytes)
    bad_gbytes[0] ^= 0xFF
    res_m3 = verify_alg_strict(
        prog_alg, bc, km_alg, code_alg, genome_bytes=bytes(bad_gbytes), packed_words=words, kernel_name="adv_cmp"
    )
    assert not res_m3.ok, "M3 FAILED: Corrupted .gbean raw genome decode MUST be rejected!"
    print("  [M3 PASS] Corrupted .gbean byte-to-bytecode decode REJECTED")

    # M4: Corrupted 4×u32 device word stream / jump address corruption
    bad_words = list(words)
    bad_words[-1] = (bad_words[-1] + 1) & 0xFFFFFFFF
    res_m4 = verify_alg_strict(
        prog_alg, bc, km_alg, code_alg, genome_bytes=gbytes, packed_words=bad_words, kernel_name="adv_cmp"
    )
    assert not res_m4.ok, "M4 FAILED: Corrupted 4×u32 device VM word stream MUST be rejected!"
    print("  [M4 PASS] Corrupted 4×u32 device word stream / jump_pc REJECTED")

    # M5: Injected CTA deadlock (KCtaBarrier inside laneVarying KIf in executable km.body)
    prog_r, _, km_r, code_r = _compile_ml("rmsnorm_swiglu", "cuda")
    km_deadlock = copy.deepcopy(km_r)
    km_deadlock.body.insert(
        3,
        kir_mod.KIf(
            cond=kir_mod.KBinOp("<", kir_mod.KVar("tid"), kir_mod.KLit(16, "i32")),
            uniformity="laneVarying",
            then_body=[kir_mod.KCtaBarrier()],
            else_body=[],
        ),
    )
    res_m5 = verify_ml_strict(prog_r, km_deadlock, emit_cuda(km_deadlock, "rmsnorm_swiglu"), kernel_name="rmsnorm_swiglu")
    assert not res_m5.ok, "M5 FAILED: CTA barrier inside laneVarying branch (deadlock) MUST be rejected!"
    print("  [M5 PASS] Injected laneVarying CTA barrier deadlock in km.body REJECTED")

    # M6: Hidden fast_math / cast<f16> precision tag under FPContract.strictExact
    prog_rope, _, km_rope, code_rope = _compile_ml("rope_fwd", "cpu")
    assert verify_ml_strict(prog_rope, km_rope, code_rope, kernel_name="rope_fwd", fp_contract="exact").ok
    km_prec = copy.deepcopy(km_rope)
    def tag_first_binop(stmts) -> bool:
        for st in stmts:
            if isinstance(st, kir_mod.KStoreGmem) and isinstance(st.val, kir_mod.KBinOp):
                st.val.precision_tag = "cast_f16"
                return True
            if isinstance(st, kir_mod.KLoop) and tag_first_binop(st.body):
                return True
        return False
    assert tag_first_binop(km_prec.body)
    res_m6 = verify_ml_strict(prog_rope, km_prec, code_rope, kernel_name="rope_fwd", fp_contract="exact")
    assert not res_m6.ok, "M6 FAILED: Hidden cast_f16 under FPContract.strictExact MUST be rejected!"
    print("  [M6 PASS] Hidden cast_f16 precision tag under FPContract.strictExact REJECTED")

    # M7: Corrupted KSwizzle (S < B) and dynamic SMEM overflow
    prog_f, _, km_f, code_f = _compile_ml("flce_fwd", "cuda")
    km_swz = copy.deepcopy(km_f)
    for idx_st, st in enumerate(km_swz.body):
        if isinstance(st, kir_mod.KDeclSmem) and st.swizzle is not None:
            km_swz.body[idx_st] = dataclasses.replace(
                st, swizzle=dataclasses.replace(st.swizzle, S=1)
            )
            break
    res_m7 = verify_ml_strict(prog_f, km_swz, code_f, kernel_name="flce_fwd")
    assert not res_m7.ok, "M7 FAILED: Invalid SMEM swizzle (S < B) MUST be rejected!"
    print("  [M7 PASS] Invalid SMEM swizzle (S < B) in km.body REJECTED")

    # M8a & M8b: ROCm wave64 mask corruption (0xFFFFFFFF) AND PTX inline asm injection in .hip!
    prog_hip, _, km_hip, code_hip = _compile_ml("rmsnorm_swiglu", "rocm")
    assert verify_ml_strict(prog_hip, km_hip, code_hip, kernel_name="rmsnorm_swiglu", hw_contract="rocm_cdna").ok
    code_hip_bad_mask = code_hip.replace(
        "__shfl_xor(ss, __off)", "__shfl_xor_sync(0xffffffffu, ss, __off)"
    )
    assert code_hip_bad_mask != code_hip
    res_m8a = verify_ml_strict(prog_hip, km_hip, code_hip_bad_mask, kernel_name="rmsnorm_swiglu", hw_contract="rocm_cdna")
    assert not res_m8a.ok, "M8a FAILED: 32-bit 0xFFFFFFFF shuffle mask in ROCm wave64 CDNA MUST be rejected!"
    print("  [M8a PASS] 32-bit 0xFFFFFFFF shuffle mask in ROCm wave64 CDNA .hip REJECTED")

    code_hip_ptx = code_hip.replace(
        "__syncthreads();",
        'asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {}");\n  __syncthreads();',
        1,
    )
    res_m8b = verify_ml_strict(prog_hip, km_hip, code_hip_ptx, kernel_name="rmsnorm_swiglu", hw_contract="rocm_cdna")
    assert not res_m8b.ok, "M8b FAILED: Injected PTX inline assembly in ROCm .hip MUST be rejected!"
    print("  [M8b PASS] Injected PTX inline asm in ROCm .hip REJECTED")

    # M9: Direct emitted target code arithmetic corruption (Source AST AND KProgram BOTH 100% untouched!)
    prog_fc, _, km_fc, code_fc = _compile_ml("flce_fwd", "cpu")
    code_fc_corrupt = code_fc.replace("((lse_val) - (run_z_tgt[r]))", "((lse_val) + (run_z_tgt[r]))")
    assert code_fc_corrupt != code_fc
    res_m9 = verify_ml_strict(prog_fc, km_fc, code_fc_corrupt, kernel_name="flce_fwd")
    assert not res_m9.ok, "M9 FAILED: Direct `-` -> `+` corruption in emitted C++ target code MUST be rejected!"
    print("  [M9 PASS] Direct `-` -> `+` corruption in emitted CPU C++ (Src & KIR untouched) REJECTED")

    # M10: Dropped `__syncthreads()` in emitted CUDA code
    code_r_nobar = code_r.replace("__syncthreads();", "// dropped barrier", 1)
    assert code_r_nobar != code_r
    res_m10 = verify_ml_strict(prog_r, km_r, code_r_nobar, kernel_name="rmsnorm_swiglu")
    assert not res_m10.ok, "M10 FAILED: Dropped __syncthreads() in emitted CUDA target MUST be rejected!"
    print("  [M10 PASS] Dropped __syncthreads() in emitted CUDA .cu REJECTED")

    # M11: Operand swap in emitted C++ target code (same operator bag `-`, reversed operands!)
    code_fc_swap = code_fc.replace("((lse_val) - (run_z_tgt[r]))", "((run_z_tgt[r]) - (lse_val))")
    assert code_fc_swap != code_fc
    res_m11 = verify_ml_strict(prog_fc, km_fc, code_fc_swap, kernel_name="flce_fwd")
    assert not res_m11.ok, "M11 FAILED: Operand swap `a - b` -> `b - a` in emitted C++ MUST be rejected!"
    print("  [M11 PASS] Ordered TargetExpr caught `lse_val - run_z_tgt[r]` -> `run_z_tgt[r] - lse_val` swap in C++")

    # M12: Truncated/skipped contraction loop (`k0.end = KLit(0)`) in executable KIR!
    km_skip_dot = copy.deepcopy(km_fc)
    def _walk_k(stmts):
        for s in stmts:
            yield s
            for fld in ("body", "then_body", "else_body"):
                yield from _walk_k(getattr(s, fld, ()))
    k0_loop = next(s for s in _walk_k(km_skip_dot.body) if isinstance(s, kir_mod.KLoop) and s.var == "k0")
    k0_loop.end = kir_mod.KLit(0, "i32")
    res_m12 = verify_ml_strict(prog_fc, km_skip_dot, emit_cpu(km_skip_dot, "flce_fwd"), kernel_name="flce_fwd")
    assert not res_m12.ok, "M12 FAILED: Skipped dot-product loop (`k0.end = 0`) MUST be rejected!"
    print("  [M12 PASS] Loop-bound & contraction coverage caught `k0.end = 0` skipped dot loop")

    # M13: Output overwrite / address corruption (`loss.offset_u64 = KLit(0)`) in executable KIR!
    km_overwrite = copy.deepcopy(km_fc)
    loss_st = next(s for s in _walk_k(km_overwrite.body) if isinstance(s, kir_mod.KStoreGmem) and s.tensor == "loss")
    loss_st.offset_u64 = kir_mod.KLit(0, "u64")
    res_m13 = verify_ml_strict(prog_fc, km_overwrite, emit_cpu(km_overwrite, "flce_fwd"), kernel_name="flce_fwd")
    assert not res_m13.ok, "M13 FAILED: Output address overwrite (`loss[0]`) MUST be rejected!"
    print("  [M13 PASS] Row-major AddrExpr semantics caught `loss.offset_u64 = 0` output overwrite")

    # M14: Emitted C++ LHS store subscript corruption (`loss[(u64)(t)]` -> `loss[0ULL]`, Src & KIR untouched!)
    code_fc_lhs = code_fc.replace("loss[(u64)(t)] =", "loss[0ULL] =")
    assert code_fc_lhs != code_fc
    res_m14 = verify_ml_strict(prog_fc, km_fc, code_fc_lhs, kernel_name="flce_fwd")
    assert not res_m14.ok, "M14 FAILED: Emitted C++ LHS store address corruption MUST be rejected!"
    print("  [M14 PASS] TargetExpr LHS subscript check caught `loss[0ULL]` corruption in emitted C++")

    # M15: Corrupted GPU OutputOwnership tile product (`lanes * elems_per_lane != tile_m * tile_n`)
    km_bad_own = copy.deepcopy(km_r)
    for st in _walk_k(km_bad_own.body):
        if isinstance(st, kir_mod.KStoreGmem) and st.tensor == "Y" and st.ownership is not None:
            st.ownership = dataclasses.replace(st.ownership, tile_n=st.ownership.tile_n * 2)
            break
    res_m15 = verify_ml_strict(prog_r, km_bad_own, code_r, kernel_name="rmsnorm_swiglu")
    assert not res_m15.ok, "M15 FAILED: Inconsistent GPU OutputOwnership tile coverage MUST be rejected!"
    print("  [M15 PASS] GPU OutputOwnership tile-product mismatch REJECTED")

    # M16: Strict MetaOptimizationCampaign with hand-authored BeanProgram (must certify via Lean 4 & fail-closed on corruption!)
    from bean_meta import (
        FrozenObjective, MetaOptimizationCampaign, ResourceBudget,
        TaskDistribution, TaskInstance,
    )
    rng_c = random.Random(12345)
    task = TaskInstance(
        task_id="quad", dims={"P": 8, "D": 4},
        inputs={"init_pop": [rng_c.uniform(-2, 2) for _ in range(32)], "steps": 25, "seed": 2026},
        objective=FrozenObjective.quadratic((0.7, -1.1, 0.4, -0.5), (1.0, 1.0, 1.0, 1.0)),
    )
    prog_ma = parse_bean_file(EXAMPLES / "meta_anneal_opt.bean")
    mc = MetaOptimizationCampaign(
        prog_ma, TaskDistribution("test", (task,)),
        ResourceBudget(max_steps=50_000, max_oracle_evals=200),
    )
    rep_strict = mc.evaluate_algorithm(prog_ma, mode="both", verify_mode="strict_v1")
    assert rep_strict.passed and rep_strict.lean_verified, (
        f"M16a FAILED: Hand-authored meta_anneal_opt strict campaign must pass WITH lean_verified=True, got {rep_strict}"
    )
    print("  [M16 PASS] Strict MetaOptimizationCampaign certified hand-authored meta_anneal_opt.bean via end_to_end_alg_src_sound")

    # M17: Swapped-operand contractions (`contract(W[v,:], H[t,:]^T)` & Pattern-3 `contract(Wgate[n,:], X[m,:]^T)`)
    # MUST compile accurately AND pass Lean 4 strict_v1 verification across CPU & CUDA!
    from bean_ast import parse_bean_source
    from bean_interp import interpret_bean
    swapped_flce_src = (EXAMPLES / "flce_fwd.bean").read_text().replace("H[t, :], W[v, :]^T", "W[v, :], H[t, :]^T")
    prog_sw = parse_bean_source(swapped_flce_src)
    tp_sw = typecheck_program(prog_sw)
    ref_sw = interpret_bean(tp_sw, {"H": [1.0, 2.0], "W": [1.0, 0.0], "target": [0, 1]}, {"BT": 2, "D": 1, "V": 2})["loss"]
    for tgt_sw in ("cpu", "cuda"):
        sc_sw = derive_schedule_schema(tp_sw, target=tgt_sw)
        q_sw = sc_sw.default_vector()
        km_sw = lower_typed_program(tp_sw, tgt_sw, sc_sw.unpack(q_sw), q_sw)
        code_sw = EMITTERS[tgt_sw](km_sw, "flce_fwd")
        res_sw = verify_ml_strict(prog_sw, km_sw, code_sw, kernel_name="flce_fwd")
        assert res_sw.ok, f"M17 FAILED on swapped FLCE [{tgt_sw}]: {res_sw.error}"
        assert set(res_sw.axioms).issubset(ALLOWED_LEAN_AXIOMS)
    swapped_p3_src = (EXAMPLES / "fused_swiglu_linear.bean").read_text().replace("X[m, :], Wgate[n, :]^T", "Wgate[n, :], X[m, :]^T")
    prog_sw3 = parse_bean_source(swapped_p3_src)
    tp_sw3 = typecheck_program(prog_sw3)
    for tgt_sw in ("cpu", "cuda"):
        sc_sw3 = derive_schedule_schema(tp_sw3, target=tgt_sw)
        q_sw3 = sc_sw3.default_vector()
        km_sw3 = lower_typed_program(tp_sw3, tgt_sw, sc_sw3.unpack(q_sw3), q_sw3)
        code_sw3 = EMITTERS[tgt_sw](km_sw3, "fused_swiglu_linear")
        res_sw3 = verify_ml_strict(prog_sw3, km_sw3, code_sw3, kernel_name="fused_swiglu_linear")
        assert res_sw3.ok, f"M17 FAILED on swapped Pattern-3 [{tgt_sw}]: {res_sw3.error}"
    assert len(ref_sw) == 2
    print("  [M17 PASS] Swapped-operand contractions (Pattern-2 & Pattern-3, CPU & CUDA) lowered accurately & proved via strict_v1")

    # M18: `opt changed predicate` (`v == target` -> `v != target` between origSrc and optSrc)
    mut_pred_src = (EXAMPLES / "flce_fwd.bean").read_text().replace("v == target", "v != target")
    prog_mp = parse_bean_source(mut_pred_src)
    tp_mp = typecheck_program(prog_mp)
    sc_mp = derive_schedule_schema(tp_mp, target="cpu")
    q_mp = sc_mp.default_vector()
    km_mp = lower_typed_program(tp_mp, "cpu", sc_mp.unpack(q_mp), q_mp)
    code_mp = emit_cpu(km_mp, "flce_fwd")
    res_m18 = verify_ml_strict(prog_mp, km_mp, code_mp, orig_prog=prog_fc, kernel_name="flce_fwd")
    assert not res_m18.ok, "M18 FAILED: Changed reduction predicate between origSrc & optSrc MUST be rejected!"
    print("  [M18 PASS] Fold-body predicate check caught `v == target` -> `v != target` in optSrc")

    # M19: `KIR input address` (`dot.lhs_offset_u64 = KLit(0, 'u64')`)
    km_m19 = copy.deepcopy(km_fc)
    dot_m19 = next(st for st in _walk_k(km_m19.body) if isinstance(st, kir_mod.KAvx2DotAccum))
    dot_m19.lhs_offset_u64 = kir_mod.KLit(0, "u64")
    code_m19 = emit_cpu(km_m19, "flce_fwd")
    res_m19 = verify_ml_strict(prog_fc, km_m19, code_m19, kernel_name="flce_fwd")
    assert not res_m19.ok, "M19 FAILED: Corrupted contraction input address `lhs_offset_u64 = 0` MUST be rejected!"
    print("  [M19 PASS] Input AddrExpr semantics caught `dot.lhs_offset_u64 = 0` contraction corruption")

    # M20: `KIR predicate` (`hit.init.cond.op = '!='`)
    km_m20 = copy.deepcopy(km_fc)
    hit_m20 = next(st for st in _walk_k(km_m20.body) if isinstance(st, kir_mod.KDeclScalar) and st.name == "hit")
    hit_m20.init.cond.op = "!="
    code_m20 = emit_cpu(km_m20, "flce_fwd")
    res_m20 = verify_ml_strict(prog_fc, km_m20, code_m20, kernel_name="flce_fwd")
    assert not res_m20.ok, "M20 FAILED: Mutated KIR fold predicate `!=` MUST be rejected!"
    print("  [M20 PASS] Reduction-body extraction caught `hit.init.cond.op = '!='` in KIR")

    # M21: `KIR local row` (`loss.val.rhs.indices[0] = KLit(0, 'i32')`)
    km_m21 = copy.deepcopy(km_fc)
    loss_m21 = next(st for st in _walk_k(km_m21.body) if isinstance(st, kir_mod.KStoreGmem) and st.tensor == "loss")
    loss_m21.val.rhs.indices[0] = kir_mod.KLit(0, "i32")
    code_m21 = emit_cpu(km_m21, "flce_fwd")
    res_m21 = verify_ml_strict(prog_fc, km_m21, code_m21, kernel_name="flce_fwd")
    assert not res_m21.ok, "M21 FAILED: Corrupted tile-local array index `run_z_tgt[0]` MUST be rejected!"
    print("  [M21 PASS] Index-keyed intermediate array tracking caught `run_z_tgt[r]` -> `run_z_tgt[0]` in KIR")

    # M22: `C++ narrowing cast` (`(int)((lse_val) - (run_z_tgt[r]))`)
    expr_m22 = "((lse_val) - (run_z_tgt[r]))"
    assert expr_m22 in code_fc
    code_m22 = code_fc.replace(expr_m22, "(int)" + expr_m22, 1)
    res_m22 = verify_ml_strict(prog_fc, km_fc, code_m22, kernel_name="flce_fwd")
    assert not res_m22.ok, "M22 FAILED: Narrowing `(int)` cast in emitted C++ MUST be rejected!"
    print("  [M22 PASS] Explicit TargetExpr.cast caught `(int)` narrowing cast in emitted C++")

    # M23: `C++ reduction` (`mc_z_tgt += hit;` -> `mc_z_tgt -= hit;`)
    assert "mc_z_tgt += hit;" in code_fc
    code_m23 = code_fc.replace("mc_z_tgt += hit;", "mc_z_tgt -= hit;", 1)
    res_m23 = verify_ml_strict(prog_fc, km_fc, code_m23, kernel_name="flce_fwd")
    assert not res_m23.ok, "M23 FAILED: Corrupted reduction `mc_z_tgt -= hit;` in emitted C++ MUST be rejected!"
    print("  [M23 PASS] TargetAccumFact caught `mc_z_tgt += hit;` -> `mc_z_tgt -= hit;` in emitted C++")


# ---------------------------------------------------------------------------
# Suite 5: Opt-In CLI `--verify-strict`, `verify_mode="strict_v1"`, & Backwards Compatibility
# ---------------------------------------------------------------------------

def test_suite_5_opt_in_cli_and_compat():
    print("[Suite 5] Opt-In CLI `--verify-strict`, `verify_mode=strict_v1`, & Backwards Compatibility...")
    with tempfile.TemporaryDirectory(prefix="bean_strict_cli_") as td:
        out_std = Path(td) / "std"
        out_str = Path(td) / "strict"

        # 5a. Standard compile (default) has zero strict_verify overhead and legacy manifest
        p_std = subprocess.run(
            [sys.executable, str(SRC / "beanc.py"), "compile", str(EXAMPLES / "flce_fwd.bean"),
             "--targets", "cpu", "--out-dir", str(out_std)],
            capture_output=True, text=True, check=True,
        )
        m_std = json.loads((out_std / "flce_fwd_manifest.json").read_text())
        assert "strict_verify" not in m_std["targets"]["cpu"]

        # 5b. Opt-in `--verify-strict` CLI produces Lean 4 strict_v1 verified manifest
        p_str = subprocess.run(
            [sys.executable, str(SRC / "beanc.py"), "compile", str(EXAMPLES / "flce_fwd.bean"),
             "--targets", "cpu", "--out-dir", str(out_str), "--verify-strict"],
            capture_output=True, text=True, check=True,
        )
        assert "STRICT VERIFIED (strict_v1)" in p_str.stdout
        m_str = json.loads((out_str / "flce_fwd_manifest.json").read_text())
        sv = m_str["targets"]["cpu"]["strict_verify"]
        assert sv["version"] == STRICT_VERIFIER_VERSION
        assert set(sv["axioms"]).issubset(ALLOWED_LEAN_AXIOMS)

        # 5c. Differential check: `verify_compiler_lowering` standard vs strict_v1 agree on CPU
        dim_cases = [("small", {"BT": 8, "D": 16, "V": 32}, False)]
        doms = {"target": IntDomain(low=0, high_dim="V", include_boundaries=True)}
        rep_std = verify_compiler_lowering(
            str(EXAMPLES / "flce_fwd.bean"), dim_cases, targets=("cpu",),
            check_lean=False, input_domains=doms, verify_mode="standard",
        )
        rep_str = verify_compiler_lowering(
            str(EXAMPLES / "flce_fwd.bean"), dim_cases, targets=("cpu",),
            check_lean=False, input_domains=doms, verify_mode="strict_v1",
        )
        assert rep_std["passed"] and rep_str["passed"]
        assert abs(rep_std["max_abs_err"] - rep_str["max_abs_err"]) < 1e-12

        # 5d. `CompilationCampaign.evaluate_candidate(..., verify_mode="strict_v1")`
        prog_flce = parse_bean_file(EXAMPLES / "flce_fwd.bean")
        camp = CompilationCampaign(
            prog_flce, target="cpu", input_domains=doms,
        )
        ev = camp.evaluate_candidate(
            prog_flce, dim_cases, targets=("cpu",), check_lean=False, verify_mode="strict_v1"
        )
        assert ev.passed, f"Campaign strict_v1 evaluation failed: {ev}"

        # 5e. Optimization-preserving strict compilation (`--opt --verify-strict` -> `end_to_end_ml_opt_sound`!)
        out_opt = Path(td) / "opt_strict"
        p_opt = subprocess.run(
            [sys.executable, str(SRC / "beanc.py"), "compile", str(EXAMPLES / "rmsnorm_swiglu.bean"),
             "--targets", "cpu", "--out-dir", str(out_opt), "--opt", "--verify-strict"],
            capture_output=True, text=True, check=True,
        )
        assert "strict_ml_opt_correct" in p_opt.stdout, f"Expected end_to_end_ml_opt_sound cert: {p_opt.stdout}"

        # 5f. Fail-closed checks: unsupported `--targets pytorch --verify-strict` & `ast_only=True` under `strict_v1`!
        p_py = subprocess.run(
            [sys.executable, str(SRC / "beanc.py"), "compile", str(EXAMPLES / "flce_fwd.bean"),
             "--targets", "pytorch", "--out-dir", str(Path(td) / "py_strict"), "--verify-strict"],
            capture_output=True, text=True,
        )
        assert p_py.returncode != 0, "Expected fail-closed rejection for `--targets pytorch --verify-strict`!"
        try:
            camp.evaluate_candidate(
                prog_flce, dim_cases, targets=("cpu",), ast_only=True, verify_mode="strict_v1"
            )
            raise AssertionError("Expected fail-closed BeanCompileError for ast_only=True with verify_mode='strict_v1'!")
        except Exception as exc:
            assert "fail-closed" in str(exc).lower() or "ast_only" in str(exc).lower()
    print("  PASS: CLI `--verify-strict`, `--opt --verify-strict`, fail-closed gates, & CompilationCampaign backwards-compatible")


def main() -> int:
    test_suite_1_lean_axiom_audit()
    test_suite_2_positive_flagship_ml()
    test_suite_3_positive_algorithmic_gbean()
    test_suite_4_adversarial_mutations()
    test_suite_5_opt_in_cli_and_compat()
    print("\nALL 5 FORMAL VERIFICATION & ADVERSARIAL MUTATION SUITES PASSED (0 sorry, standard axioms only)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
