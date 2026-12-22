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
    verify_alg_direct_exec_strict,
    verify_alg_src_strict,
    verify_alg_strict,
    verify_ml_direct_exec_strict,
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
        "Bean.Verified.end_to_end_alg_opt_sound",
        "Bean.Verified.end_to_end_alg_exec_sound",
        "Bean.Verified.end_to_end_v2_alg_sound",
        "Bean.Verified.end_to_end_ml_sound",
        "Bean.Verified.end_to_end_ml_opt_sound",
        "Bean.Verified.end_to_end_ml_exec_sound",
        "Bean.Verified.end_to_end_ml_skip_sound",
        "Bean.Verified.end_to_end_v2_ml_sound",
        "Bean.Verified.validateAlgBytecode_sound",
        "Bean.Verified.validateAlgKIR_sound",
        "Bean.Verified.validateAlgDirectKIR_exec_sound",
        "Bean.Verified.validateAlgOptEquiv_sound",
        "Bean.Verified.validateMLKIR_sound",
        "Bean.Verified.validateMLDirectKIR_exec_sound",
        "Bean.Verified.validateMLOptEquiv_sound",
        "Bean.Verified.validateTargetModule_sound",
        "Bean.Verified.validateTargetDirectExec_sound",
        "Bean.Verified.validateV2MLDecode_sound",
        "Bean.Verified.validateV2AlgDecode_sound",
        "Bean.Verified.v2Dict_add_preserves_existing",
        "Bean.Verified.v2Dict_tombstone_no_reuse",
        "Bean.Verified.v2Dict_inactive_nop",
        "Bean.Verified.checkIntervalSkipCert_sound",
        "Bean.Verified.checkDispatchImpliesSpec_sound",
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
        "Bean.Verified.tcMmaGrid_bijective_coverage",
        "Bean.Verified.xor_swizzle_chunk_involution",
        "Bean.Verified.splitK_partition_disjoint_cover",
        "Bean.Verified.splitKStoreAtomicMatch_sound",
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
    from bean_lean_runner import map_parallel

    def _run_case(item):
        name, tgt, fp_c, hw_c, ov = item
        prog, _, km, code = _compile_ml(name, tgt, sched_overrides=ov)
        res = verify_ml_strict(
            prog, km, code, kernel_name=name, fp_contract=fp_c, hw_contract=hw_c
        )
        return name, tgt, res

    for name, tgt, res in map_parallel(_run_case, cases):
        assert res.ok, f"Strict ML verification failed on {name} [{tgt}]: {res.error}"
        assert set(res.axioms).issubset(ALLOWED_LEAN_AXIOMS), f"Bad axioms: {res.axioms}"
        assert "sorryAx" not in res.axioms
    print(f"  PASS: {len(cases)}/{len(cases)} flagship ML kernel-target proofs verified via end_to_end_ml_sound")


# ---------------------------------------------------------------------------
# Suite 3: Positive End-to-End Proofs for Compositional .gbean Algorithmic Genomes
# ---------------------------------------------------------------------------

def test_suite_3_positive_algorithmic_gbean():
    print("[Suite 3] Positive End-to-End Lean 4 Proofs (Compositional .gbean Algorithmic Genomes)...")
    from bean_lean_runner import map_parallel
    base_prog = parse_bean_file(EXAMPLES / "meta_anneal_opt.bean")
    rng = random.Random(2026)
    n_genomes = 8
    raw_genomes = [(i, bytes(rng.randrange(256) for _ in range(32))) for i in range(n_genomes)]

    def _run_alg(item):
        i, gbytes = item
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
        return i, res

    for i, res in map_parallel(_run_alg, raw_genomes):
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


# ---------------------------------------------------------------------------
# Suite 6: v0.3 Loop-Stride & Structured Target Control-Flow Adversarial Mutations
# ---------------------------------------------------------------------------

def test_suite_6_v03_loop_stride_and_control_flow_mutations():
    print("[Suite 6] v0.3 Loop-Stride & Target Control-Flow Adversarial Mutations (M24-M25)...")
    import ctypes as ct

    def _walk_k(stmts):
        for s in stmts:
            yield s
            for fld in ("body", "then_body", "else_body"):
                yield from _walk_k(getattr(s, fld, ()))

    # M24a: Emitted CPU C++ loop-stride counterexample on flce_fwd (`t0 += 16` -> `t0 += 32`,
    #       AND inner `r += 1` -> `r += 2`, AND `v0 += 64` -> `v0 += 128`) with Src & KIR untouched!
    prog_fc, _, km_fc, code_fc = _compile_ml("flce_fwd", "cpu")
    assert verify_ml_strict(prog_fc, km_fc, code_fc, kernel_name="flce_fwd").ok
    for tag, old_s, new_s in [
        ("M24a-tile", "t0 += 16", "t0 += 32"),
        ("M24a-row", "r += 1", "r += 2"),
        ("M24a-vchunk", "v0 += 64", "v0 += 128"),
    ]:
        assert old_s in code_fc, f"Expected {old_s!r} in flce_fwd CPU C++"
        bad_code = code_fc.replace(old_s, new_s, 1)
        res = verify_ml_strict(prog_fc, km_fc, bad_code, kernel_name="flce_fwd")
        assert not res.ok, f"{tag} FAILED: Loop stride corruption `{old_s}` -> `{new_s}` in C++ MUST be rejected!"
    print("  [M24a PASS] Emitted CPU C++ loop-stride counterexamples (`t0 += 32`, `r += 2`, `v0 += 128`) REJECTED")

    # M24b: Executable KernelIR loop-stride counterexamples across CPU & CUDA & ROCm!
    #   (1) flce_fwd CPU tile stride 16 -> 32 (demonstrably wrong output on BT=20!)
    km_s_fc = copy.deepcopy(km_fc)
    t0_loop = next(s for s in _walk_k(km_s_fc.body) if isinstance(s, kir_mod.KLoop) and s.var == "t0")
    t0_loop.step = kir_mod.KLit(32, "i32")
    bad_cpp_fc = emit_cpu(km_s_fc, "flce_fwd")
    assert not verify_ml_strict(prog_fc, km_s_fc, bad_cpp_fc, kernel_name="flce_fwd").ok, (
        "M24b-1 FAILED: KIR `t0` stride 16 -> 32 MUST be rejected!"
    )
    #   (2) rope_fwd CPU unit stride 1 -> 2 (in both KIR and emitted C++)
    prog_rp, _, km_rp, code_rp = _compile_ml("rope_fwd", "cpu")
    assert verify_ml_strict(prog_rp, km_rp, code_rp, kernel_name="rope_fwd").ok
    km_s_rp = copy.deepcopy(km_rp)
    d_loop = next(s for s in _walk_k(km_s_rp.body) if isinstance(s, kir_mod.KLoop) and s.var == "d")
    d_loop.step = kir_mod.KLit(2, "i32")
    assert not verify_ml_strict(prog_rp, km_s_rp, emit_cpu(km_s_rp, "rope_fwd"), kernel_name="rope_fwd").ok
    assert "d += 1" in code_rp
    assert not verify_ml_strict(prog_rp, km_rp, code_rp.replace("d += 1", "d += 2", 1), kernel_name="rope_fwd").ok
    #   (3) rmsnorm_swiglu CUDA & ROCm CTA-stride 256 -> 512 (both KIR & emitted target)
    for tgt_gpu, hw_c in (("cuda", "auto"), ("rocm", "rocm_cdna")):
        p_g, _, km_g, code_g = _compile_ml("rmsnorm_swiglu", tgt_gpu)
        assert verify_ml_strict(p_g, km_g, code_g, kernel_name="rmsnorm_swiglu", hw_contract=hw_c).ok
        assert "d += 256" in code_g
        assert not verify_ml_strict(
            p_g, km_g, code_g.replace("d += 256", "d += 512", 1), kernel_name="rmsnorm_swiglu", hw_contract=hw_c
        ).ok, f"M24b-3 FAILED: {tgt_gpu} `d += 512` stride corruption MUST be rejected!"
        km_g_bad = copy.deepcopy(km_g)
        d_lp = next(s for s in _walk_k(km_g_bad.body) if isinstance(s, kir_mod.KLoop) and s.var == "d")
        d_lp.step = kir_mod.KLit(512, "i32")
        assert not verify_ml_strict(
            p_g, km_g_bad, EMITTERS[tgt_gpu](km_g_bad, "rmsnorm_swiglu"),
            kernel_name="rmsnorm_swiglu", hw_contract=hw_c,
        ).ok, f"M24b-3-KIR FAILED: {tgt_gpu} KIR `d.step = 512` MUST be rejected!"
    #   (4) flash_attn_fwd CUDA warp-ID stride 4 -> 8 (both KIR & emitted `.cu`)
    p_fa, _, km_fa, code_fa = _compile_ml("flash_attn_fwd", "cuda")
    assert verify_ml_strict(p_fa, km_fa, code_fa, kernel_name="flash_attn_fwd").ok
    assert "_vj += 4" in code_fa
    assert not verify_ml_strict(p_fa, km_fa, code_fa.replace("_vj += 4", "_vj += 8", 1), kernel_name="flash_attn_fwd").ok
    km_fa_bad = copy.deepcopy(km_fa)
    j_lp = next(s for s in _walk_k(km_fa_bad.body) if isinstance(s, kir_mod.KLoop) and s.var == "_vj")
    j_lp.step = kir_mod.KLit(8, "i32")
    assert not verify_ml_strict(p_fa, km_fa_bad, emit_cuda(km_fa_bad, "flash_attn_fwd"), kernel_name="flash_attn_fwd").ok
    #   (5) meta_anneal_opt CPU algorithmic stride 1 -> 2 (both KIR & emitted C++)
    p_ma = parse_bean_file(EXAMPLES / "meta_anneal_opt.bean")
    tp_ma = typecheck_program(p_ma)
    sc_ma = derive_schedule_schema(tp_ma, target="cpu")
    q_ma = sc_ma.default_vector()
    km_ma = lower_typed_program(tp_ma, "cpu", sc_ma.unpack(q_ma), q_ma)
    code_ma = emit_cpu(km_ma, "meta_anneal_opt")
    assert verify_alg_src_strict(p_ma, km_ma, code_ma, kernel_name="meta_anneal_opt").ok
    assert "d += 1" in code_ma
    assert not verify_alg_src_strict(
        p_ma, km_ma, code_ma.replace("d += 1", "d += 2", 1), kernel_name="meta_anneal_opt"
    ).ok
    km_ma_bad = copy.deepcopy(km_ma)
    d_alg = next(s for s in _walk_k(km_ma_bad.body) if isinstance(s, kir_mod.KLoop) and s.var == "d")
    d_alg.step = kir_mod.KLit(2, "i32")
    assert not verify_alg_src_strict(p_ma, km_ma_bad, emit_cpu(km_ma_bad, "meta_anneal_opt"), kernel_name="meta_anneal_opt").ok
    print("  [M24b PASS] Loop-stride counterexamples across KIR & emitted CPU/CUDA/ROCm/Alg ALL REJECTED")

    # M25a-M25d: Emitted target control-flow mutations (`<` -> `<=`, end bound `V` -> `V-1`,
    #            mutated earlyReturn guard, injected stray unknown statement!)
    assert "v0 < V;" in code_fc
    assert not verify_ml_strict(prog_fc, km_fc, code_fc.replace("v0 < V;", "v0 <= V;", 1), kernel_name="flce_fwd").ok
    assert not verify_ml_strict(prog_fc, km_fc, code_fc.replace("v0 < V;", "v0 < (V - 1);", 1), kernel_name="flce_fwd").ok
    p_rcu, _, km_rcu, code_rcu = _compile_ml("rope_fwd", "cuda")
    assert "if (((_flat_bid) >= (_total_blks))) return;" in code_rcu
    assert not verify_ml_strict(
        p_rcu, km_rcu,
        code_rcu.replace("if (((_flat_bid) >= (_total_blks))) return;", "if (((_flat_bid) > (_total_blks))) return;", 1),
        kernel_name="rope_fwd",
    ).ok
    code_fc_stray = code_fc.replace("loss[(u64)(t)] =", "volatile int __evil = 1;\n      loss[(u64)(t)] =", 1)
    assert code_fc_stray != code_fc
    assert not verify_ml_strict(prog_fc, km_fc, code_fc_stray, kernel_name="flce_fwd").ok
    # Execute the mutated `rope_fwd` CPU stride-2 binary to confirm it IS demonstrably wrong numerically!
    with tempfile.TemporaryDirectory(prefix="bean_stride_exec_") as td:
        so_p = Path(td) / "bad_rope.so"
        bad_rp_cpp = code_rp.replace("d += 1", "d += 2", 1)
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-march=native", "-fopenmp", "-fPIC", "-shared",
             "-x", "c++", "-", "-o", str(so_p)],
            input=bad_rp_cpp, text=True, check=True,
        )
        fn = getattr(ct.CDLL(str(so_p)), "rope_fwd")
        fp = ct.POINTER(ct.c_float)
        fn.argtypes = [fp, fp, fp, fp, ct.c_int, ct.c_int, ct.c_int]
        fn.restype = None
        q_in = (ct.c_float * 8)(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
        cos_in = (ct.c_float * 4)(1.0, 1.0, 1.0, 1.0)
        sin_in = (ct.c_float * 4)(0.0, 0.0, 0.0, 0.0)
        out_arr = (ct.c_float * 8)(-999.0, -999.0, -999.0, -999.0, -999.0, -999.0, -999.0, -999.0)
        fn(q_in, cos_in, sin_in, out_arr, 1, 1, 4)
        # Stride-2 skips dh=1,3 leaving sentinel -999.0!
        assert out_arr[1] == -999.0 and out_arr[3] == -999.0, f"Expected stride-2 bug, got {list(out_arr)}"
    print("  [M25 PASS] Emitted target `<`->`<=`, bound `V-1`, earlyReturn guard, stray stmt, & executed stride-2 bug ALL CAUGHT")


# ---------------------------------------------------------------------------
# Suite 7: v0.3 Raw .gbean v2 Decoding, LetExpr, Algorithmic --opt, & Big-Step Exec Simulation
# ---------------------------------------------------------------------------

def test_suite_7_v03_gbean_v2_letexpr_alg_opt_and_exec_sim():
    print("[Suite 7] v0.3 Raw .gbean v2 Decoding, Branch-Local LetExpr, Alg --opt, & Operational Simulation...")
    import ctypes as ct
    from bean_ast import parse_bean_source
    from bean_gbean import GBeanFile, format_gbean_file, parse_gbean_file, parse_gbean_source
    from bean_gbean_v2 import CMP_OPS, ISADictionary
    from bean_interp import interpret_bean
    from bean_opt import optimize_program

    # 7A. Raw `.gbean` v2 decoding proofs (`scope == "v2_genome_to_target"`, `genome_decode_verified == True`)
    for stem, tgt in [
        ("rope_fwd", "cpu"),
        ("rope_fwd", "cuda"),
        ("flce_fwd_v2", "cpu"),
        ("flce_fwd_v2", "cuda"),
        ("flash_attn_fwd", "cpu"),
        ("gqa_flash_attn", "cpu"),
        ("bf16_linear_gelu", "cpu"),
    ]:
        gf = parse_gbean_file(EXAMPLES / f"{stem}.gbean")
        tp = typecheck_program(gf.program)
        sc = derive_schedule_schema(tp, target=tgt)
        q = sc.default_vector()
        km = lower_typed_program(tp, tgt, sc.unpack(q), q)
        code = EMITTERS[tgt](km, gf.name)
        res = verify_ml_strict(gf.program, km, code, v2_genome=gf, kernel_name=gf.name)
        assert res.ok and res.scope == "v2_genome_to_target" and res.genome_decode_verified, (
            f"7A ML v2 failed on {stem} [{tgt}]: {res.error}"
        )
        assert set(res.axioms).issubset(ALLOWED_LEAN_AXIOMS)

    for alg_stem in ("meta_anneal_opt", "meta_pop_opt"):
        gf_a = parse_gbean_file(EXAMPLES / f"{alg_stem}.gbean")
        tp_a = typecheck_program(gf_a.program)
        sc_a = derive_schedule_schema(tp_a, target="cpu")
        q_a = sc_a.default_vector()
        km_a = lower_typed_program(tp_a, "cpu", sc_a.unpack(q_a), q_a)
        code_a = emit_cpu(km_a, gf_a.name)
        res_a = verify_alg_src_strict(gf_a.program, km_a, code_a, v2_genome=gf_a, kernel_name=gf_a.name)
        assert res_a.ok and res_a.scope == "v2_genome_to_target" and res_a.genome_decode_verified, (
            f"7A Alg v2 failed on {alg_stem}: {res_a.error}"
        )
        assert set(res_a.axioms).issubset(ALLOWED_LEAN_AXIOMS)
    print("  [7A PASS] Raw .gbean v2 decoding proved end-to-end (v2_genome_to_target) for ML (CPU/CUDA) & Alg examples")

    # 7B. Adversarial raw `.gbean` v2 corruption tests (M26a-M26e)
    gf_rp = parse_gbean_file(EXAMPLES / "rope_fwd.gbean")
    tp_rp = typecheck_program(gf_rp.program)
    sc_rp = derive_schedule_schema(tp_rp, target="cpu")
    q_rp = sc_rp.default_vector()
    km_rp = lower_typed_program(tp_rp, "cpu", sc_rp.unpack(q_rp), q_rp)
    code_rp = emit_cpu(km_rp, gf_rp.name)

    # M26a: Flip 1 raw gene byte while decoded AST & KIR & target are untouched!
    gf_bad_byte = copy.deepcopy(gf_rp)
    gb = bytearray(gf_bad_byte.genes)
    gb[0] ^= 0x01
    gf_bad_byte.genes = bytes(gb)
    assert not verify_ml_strict(gf_rp.program, km_rp, code_rp, v2_genome=gf_bad_byte, kernel_name=gf_rp.name).ok
    # M26b: Mutate ISA dictionary op_name (sub_f -> add_f) while decoded AST untouched!
    gf_bad_dict = copy.deepcopy(gf_rp)
    sub_lid = gf_bad_dict.isa_dict.find_local_id("sub_f")
    assert sub_lid is not None
    gf_bad_dict.isa_dict.entries[sub_lid].op_name = "add_f"
    assert not verify_ml_strict(gf_rp.program, km_rp, code_rp, v2_genome=gf_bad_dict, kernel_name=gf_rp.name).ok
    # M26c: Violate dictionary tombstone invariant (active entry ID also in tombstones)!
    gf_bad_tomb = copy.deepcopy(gf_rp)
    gf_bad_tomb.isa_dict.tombstones.add(sub_lid)
    assert not verify_ml_strict(gf_rp.program, km_rp, code_rp, v2_genome=gf_bad_tomb, kernel_name=gf_rp.name).ok
    # M26d: Mutate const_pool entry in flce_fwd_v2.gbean!
    gf_fc2 = parse_gbean_file(EXAMPLES / "flce_fwd_v2.gbean")
    tp_fc2 = typecheck_program(gf_fc2.program)
    sc_fc2 = derive_schedule_schema(tp_fc2, target="cpu")
    q_fc2 = sc_fc2.default_vector()
    km_fc2 = lower_typed_program(tp_fc2, "cpu", sc_fc2.unpack(q_fc2), q_fc2)
    code_fc2 = emit_cpu(km_fc2, gf_fc2.name)
    gf_bad_cp = copy.deepcopy(gf_fc2)
    gf_bad_cp.const_pool = [99.0 if i == 0 else v for i, v in enumerate(gf_bad_cp.const_pool)]
    assert not verify_ml_strict(gf_fc2.program, km_fc2, code_fc2, v2_genome=gf_bad_cp, kernel_name=gf_fc2.name).ok
    # M26e: Unsupported v2 monoid (`TopK(2)`) fails closed!
    p_tk = parse_bean_source(
        "bean tk_fail(X: f32[N, D]) -> (Y: f32[N]) { par r in 0..N { let (vs, ids) = tile_fold c in 0..D using TopK(2) { X[r, c] } Y[r] := vs[0] } }"
    )
    tp_tk = typecheck_program(p_tk)
    sc_tk = derive_schedule_schema(tp_tk, target="cpu")
    q_tk = sc_tk.default_vector()
    km_tk = lower_typed_program(tp_tk, "cpu", sc_tk.unpack(q_tk), q_tk)
    assert not verify_ml_strict(p_tk, km_tk, emit_cpu(km_tk, "tk_fail"), kernel_name="tk_fail").ok
    print("  [M26 PASS] Raw .gbean v2 adversarial corruptions (gene byte, isa_dict, tombstone, const_pool, TopK) ALL REJECTED")

    # 7C. Branch-local `LetExpr` (19-instruction lazy-overflow guarded-division v2 genome) on CPU & CUDA + M27!
    ops = ["enter_par", "end_block", "load_tensor", "store_out", "const_f", "cmp_f", "lazy_expr", "div_f", "add_f", "mask_f"]
    d_lz = ISADictionary.minimal_for_ops(ops)
    lid = {op: d_lz.find_local_id(op) for op in ops}
    words_lz = [
        [lid["enter_par"], 0, 0, 0, 0, 0],
        [lid["load_tensor"], 0, 10, 0, 0, 0],
        [lid["const_f"], 0, 11, 0, 0, 0],
        [lid["cmp_f"], CMP_OPS.index("!="), 2, 10, 11, 0],
        [lid["lazy_expr"], 0, 0, 0, 0, 0],
        [lid["const_f"], 0, 12, 1, 0, 0],
        [lid["div_f"], 0, 13, 12, 10, 0],
    ] + [[lid["add_f"], 0, 13, 13, 13, 0]] * 9 + [
        [lid["const_f"], 0, 14, 2, 0, 0],
        [lid["lazy_expr"], 1, 0, 0, 0, 0],
        [lid["mask_f"], 0, 10, 2, 13, 14],
        [lid["store_out"], 0, 10, 0, 0, 0],
        [lid["end_block"], 0, 0, 0, 0, 0],
    ]
    base_sig = parse_bean_source("bean lazy_div(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] } }")
    gf_lz = parse_gbean_source(format_gbean_file(GBeanFile(
        name="lazy_div", inputs=base_sig.inputs, outputs=base_sig.outputs,
        genes=bytes(b for w in words_lz for b in w), version=2,
        isa_dict=d_lz, const_pool=[0.0, 1.0, 3.0], int_const_pool=[0, 1],
    )))
    tp_lz = typecheck_program(gf_lz.program)
    ref_lz = interpret_bean(tp_lz, {"X": [0.0, 2.0, -4.0, 0.5]}, {"N": 4})["Y"]
    assert ref_lz == [3.0, 256.0, -128.0, 1024.0], f"Unexpected lazy_div ref: {ref_lz}"
    for tgt_lz in ("cpu", "cuda"):
        sc_lz = derive_schedule_schema(tp_lz, target=tgt_lz)
        q_lz = sc_lz.default_vector()
        km_lz = lower_typed_program(tp_lz, tgt_lz, sc_lz.unpack(q_lz), q_lz)
        code_lz = EMITTERS[tgt_lz](km_lz, "lazy_div")
        r_lz = verify_ml_strict(gf_lz.program, km_lz, code_lz, v2_genome=gf_lz, kernel_name="lazy_div")
        assert r_lz.ok and r_lz.scope == "v2_genome_to_target" and r_lz.genome_decode_verified, (
            f"7C LetExpr v2 failed on {tgt_lz}: {r_lz.error}"
        )
        if tgt_lz == "cpu":
            # M27a: Mutate `/` -> `*` inside emitted C++17 lambda body!
            assert "((1.0f) / (u_v0))" in code_lz
            code_lz_bad = code_lz.replace("((1.0f) / (u_v0))", "((1.0f) * (u_v0))", 1)
            assert code_lz_bad != code_lz
            assert not verify_ml_strict(gf_lz.program, km_lz, code_lz_bad, v2_genome=gf_lz, kernel_name="lazy_div").ok
            # M27b: Hoist LetExpr binding out of mask (destroying lazy short-circuit!) in KIR!
            km_hoist = copy.deepcopy(km_lz)
            loop_h = km_hoist.body[0]
            let_decl = next(st for st in loop_h.body if isinstance(st, kir_mod.KDeclScalar) and isinstance(st.init, kir_mod.KSelect))
            klet = let_decl.init.true_val
            assert isinstance(klet, kir_mod.KLetExpr)
            # Hoist klet.stmts before let_decl and replace true_val with klet.result
            idx_ld = loop_h.body.index(let_decl)
            hoisted_stmts = list(klet.stmts)
            let_decl.init.true_val = klet.result
            loop_h.body = loop_h.body[:idx_ld] + hoisted_stmts + loop_h.body[idx_ld:]
            assert not verify_ml_strict(
                gf_lz.program, km_hoist, emit_cpu(km_hoist, "lazy_div"), v2_genome=gf_lz, kernel_name="lazy_div"
            ).ok, "M27b FAILED: Hoisting LetExpr out of mask MUST be rejected!"
    print("  [M27 PASS] 19-instr LetExpr v2 genome proved on CPU & CUDA; lambda mutation & unsafe hoisting REJECTED")

    # 7D. Algorithmic `--opt --verify-strict` positive proofs & adversarial mutations (M28a-M28d)
    alg_opt_src = """
bean alg_opt_demo(X: f32[N]) state (S: f32[N]) -> (Y: f32[N]) {
  for i in 0..N {
    let x_val = X[i]
    let dead_pure = x_val
    if (0.0 > 1.0) {
      S[i] := 999.0
    }
    let v = (1.0 + 2.0) + x_val
    S[i] := v
    Y[i] := S[i]
  }
}
"""
    p_ao = parse_bean_source(alg_opt_src)
    opt_ao = optimize_program(p_ao).optimized_program
    tp_ao = typecheck_program(opt_ao)
    sc_ao = derive_schedule_schema(tp_ao, target="cpu")
    q_ao = sc_ao.default_vector()
    km_ao = lower_typed_program(tp_ao, "cpu", sc_ao.unpack(q_ao), q_ao)
    code_ao = emit_cpu(km_ao, "alg_opt_demo")
    r_ao = verify_alg_src_strict(opt_ao, km_ao, code_ao, orig_prog=p_ao, kernel_name="alg_opt_demo")
    assert r_ao.ok and r_ao.mode == "alg_opt", f"7D alg_opt_demo failed: {r_ao.error}"
    assert set(r_ao.axioms).issubset(ALLOWED_LEAN_AXIOMS)
    # Also verify CLI `--opt --verify-strict` on hand-authored meta_anneal_opt.bean & meta_pop_opt.bean
    with tempfile.TemporaryDirectory(prefix="bean_alg_opt_cli_") as td:
        for alg_file in ("meta_anneal_opt.bean", "meta_pop_opt.bean"):
            out_d = Path(td) / alg_file
            proc = subprocess.run(
                [sys.executable, str(SRC / "beanc.py"), "compile", str(EXAMPLES / alg_file),
                 "--targets", "cpu", "--out-dir", str(out_d), "--opt", "--verify-strict"],
                capture_output=True, text=True, check=True,
            )
            assert "strict_alg_opt_correct" in proc.stdout, proc.stdout
        # M28d: Unmodelled inter-statement constant propagation in meta_anneal_opt.gbean --opt MUST fail closed!
        proc_fc = subprocess.run(
            [sys.executable, str(SRC / "beanc.py"), "compile", str(EXAMPLES / "meta_anneal_opt.gbean"),
             "--targets", "cpu", "--out-dir", str(Path(td) / "gbean_opt"), "--opt", "--verify-strict"],
            capture_output=True, text=True,
        )
        assert proc_fc.returncode != 0, "M28d FAILED: Unmodelled inter-statement const-prop MUST fail closed!"
    # M28a: Reversed comparison between origSrc and optSrc in algorithmic `--opt`!
    ma_txt = (EXAMPLES / "meta_anneal_opt.bean").read_text()
    assert "f_tr < cur_f" in ma_txt
    p_ma_orig = parse_bean_file(EXAMPLES / "meta_anneal_opt.bean")
    p_ma_bad = parse_bean_source(ma_txt.replace("f_tr < cur_f", "f_tr > cur_f", 1))
    tp_mb = typecheck_program(p_ma_bad)
    sc_mb = derive_schedule_schema(tp_mb, target="cpu")
    q_mb = sc_mb.default_vector()
    km_mb = lower_typed_program(tp_mb, "cpu", sc_mb.unpack(q_mb), q_mb)
    assert not verify_alg_src_strict(
        p_ma_bad, km_mb, emit_cpu(km_mb, "meta_anneal_opt"), orig_prog=p_ma_orig, kernel_name="meta_anneal_opt"
    ).ok, "M28a FAILED: Reversed comparison in alg optSrc MUST be rejected!"
    # M28b: Eliminating a potentially faulting `let dead = 1.0 / X[i]` MUST be rejected!
    p_flt_orig = parse_bean_source(
        "bean f_orig(X: f32[N]) state (S: f32[N]) -> (Y: f32[N]) { for i in 0..N { let dead = 1.0 / X[i]\n S[i] := X[i]\n Y[i] := S[i] } }"
    )
    p_flt_opt = parse_bean_source(
        "bean f_orig(X: f32[N]) state (S: f32[N]) -> (Y: f32[N]) { for i in 0..N { S[i] := X[i]\n Y[i] := S[i] } }"
    )
    tp_fo = typecheck_program(p_flt_opt)
    sc_fo = derive_schedule_schema(tp_fo, target="cpu")
    q_fo = sc_fo.default_vector()
    km_fo = lower_typed_program(tp_fo, "cpu", sc_fo.unpack(q_fo), q_fo)
    assert not verify_alg_src_strict(
        p_flt_opt, km_fo, emit_cpu(km_fo, "f_orig"), orig_prog=p_flt_orig, kernel_name="f_orig"
    ).ok, "M28b FAILED: Dropping potentially faulting `1.0 / X[i]` in alg optSrc MUST be rejected!"
    # M28c: Unsafe `&&` commutation across a faulting guard MUST be rejected!
    p_sc_orig = parse_bean_source(
        "bean sc_o(X: f32[N]) state (S: f32[N]) -> (Y: f32[N]) { for i in 0..N { let ok = (X[i] != 0.0) && ((1.0 / X[i]) > 1.0)\n if (ok) { S[i] := 1.0 } else { S[i] := 0.0 }\n Y[i] := S[i] } }"
    )
    p_sc_bad = parse_bean_source(
        "bean sc_o(X: f32[N]) state (S: f32[N]) -> (Y: f32[N]) { for i in 0..N { let ok = ((1.0 / X[i]) > 1.0) && (X[i] != 0.0)\n if (ok) { S[i] := 1.0 } else { S[i] := 0.0 }\n Y[i] := S[i] } }"
    )
    tp_sb = typecheck_program(p_sc_bad)
    sc_sb = derive_schedule_schema(tp_sb, target="cpu")
    q_sb = sc_sb.default_vector()
    km_sb = lower_typed_program(tp_sb, "cpu", sc_sb.unpack(q_sb), q_sb)
    assert not verify_alg_src_strict(
        p_sc_bad, km_sb, emit_cpu(km_sb, "sc_o"), orig_prog=p_sc_orig, kernel_name="sc_o"
    ).ok, "M28c FAILED: Unsafe short-circuit `&&` commutation across faulting division MUST be rejected!"
    print("  [M28 PASS] Algorithmic --opt --verify-strict proved (meta_anneal_opt, meta_pop_opt, DCE/const-fold); M28a-c REJECTED")

    # 7E. Big-step operational simulation (`verify_ml_direct_exec_strict` & `verify_alg_direct_exec_strict`)
    #     + differential execution check against compiled CPU `.so`!
    p_de = parse_bean_source("""bean letexpr_direct(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := mask(X[i] != 0.0, {
      let a = 1.0 / X[i]
      let b = a + a
      b * b
    }, 3.0)
  }
}""")
    tp_de = typecheck_program(p_de)
    sc_de = derive_schedule_schema(tp_de, target="cpu")
    q_de = sc_de.default_vector()
    km_de = lower_typed_program(tp_de, "cpu", sc_de.unpack(q_de), q_de)
    code_de = emit_cpu(km_de, "letexpr_direct")
    r_de = verify_ml_direct_exec_strict(p_de, km_de, code_de, kernel_name="letexpr_direct")
    assert r_de.ok and r_de.scope == "src_to_target_exec" and r_de.exec_simulation_verified, (
        f"7E ML direct_exec failed: {r_de.error}"
    )
    assert set(r_de.axioms).issubset(ALLOWED_LEAN_AXIOMS)
    # Stride corruption in direct-exec C++ MUST fail!
    assert not verify_ml_direct_exec_strict(
        p_de, km_de, code_de.replace("i += 1", "i += 2", 1), kernel_name="letexpr_direct"
    ).ok
    # Differential native CPU execution vs FP64 interpreter
    ref_de = interpret_bean(tp_de, {"X": [0.0, 2.0, -4.0, 0.5]}, {"N": 4})["Y"]
    with tempfile.TemporaryDirectory(prefix="bean_exec_sim_") as td:
        so_de = Path(td) / "letexpr_direct.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-march=native", "-fopenmp", "-fPIC", "-shared",
             "-x", "c++", "-", "-o", str(so_de)],
            input=code_de, text=True, check=True,
        )
        fn_de = getattr(ct.CDLL(str(so_de)), "letexpr_direct")
        fp = ct.POINTER(ct.c_float)
        fn_de.argtypes = [fp, fp, ct.c_int]
        fn_de.restype = None
        xin = (ct.c_float * 4)(0.0, 2.0, -4.0, 0.5)
        yout = (ct.c_float * 4)(-99.0, -99.0, -99.0, -99.0)
        fn_de(xin, yout, 4)
        for a, b in zip(ref_de, list(yout)):
            assert abs(a - b) < 1e-5, f"7E differential mismatch: ref={ref_de}, cpu={list(yout)}"

    p_ade = parse_bean_source("""bean simple_alg(X: f32[N], threshold: f32) state (S: f32[N]) -> (Y: f32[N]) {
  for i in 0..N {
    let v = X[i] + 1.0
    if (v > threshold) {
      S[i] := v * 2.0
    } else {
      S[i] := v - 1.0
    }
    Y[i] := S[i] + X[i]
  }
}""")
    tp_ade = typecheck_program(p_ade)
    sc_ade = derive_schedule_schema(tp_ade, target="cpu")
    q_ade = sc_ade.default_vector()
    km_ade = lower_typed_program(tp_ade, "cpu", sc_ade.unpack(q_ade), q_ade)
    code_ade = emit_cpu(km_ade, "simple_alg")
    r_ade = verify_alg_direct_exec_strict(p_ade, km_ade, code_ade, kernel_name="simple_alg")
    assert r_ade.ok and r_ade.scope == "src_to_target_exec" and r_ade.exec_simulation_verified, (
        f"7E Alg direct_exec failed: {r_ade.error}"
    )
    assert set(r_ade.axioms).issubset(ALLOWED_LEAN_AXIOMS)
    # Fail-closed check: tiled/reduction kernel (`flce_fwd`) MUST fail closed under direct_exec!
    p_fl, _, km_fl, code_fl = _compile_ml("flce_fwd", "cpu")
    assert not verify_ml_direct_exec_strict(p_fl, km_fl, code_fl, kernel_name="flce_fwd").ok
    print("  [7E PASS] Big-step operational simulation (ML LetExpr + Alg for/if/state) proved & differentially checked; unsupported paths fail closed")


# ---------------------------------------------------------------------------
# Suite 8: v0.3 ABI Parameter Types, Vector/Dot/TC Precision, Full GPU Reductions & v0.2 Schedule Compat
# ---------------------------------------------------------------------------

def test_suite_8_v03_abi_precision_reduction_and_sched_compat():
    print("[Suite 8] v0.3 ABI Types, Vector/Dot/TC Precision, GPU Reduction Clauses & v0.2 Schedule Compat...")
    from bean_ast import parse_bean_source
    from bean_evo_api import HardwareLimits, check_schedule_validity

    def _emit(prog, target, name, **overrides):
        tp = typecheck_program(prog)
        sc = derive_schedule_schema(tp, target=target)
        q = sc.pack({**sc.unpack(sc.default_vector()), **overrides})
        km = lower_typed_program(tp, target, sc.unpack(q), q)
        return km, EMITTERS[target](km, name)

    # 8A. ABI parameter type narrowing / mutability / pointer-width corruptions (M29a-M29d)
    p_tw = parse_bean_source("bean twice(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] + X[i] } }")
    km_tw, cpp_tw = _emit(p_tw, "cpu", "twice")
    pre_tw, mk_tw, fn_tw = cpp_tw.rpartition('extern "C" void twice(')
    assert mk_tw and fn_tw.count("int N)") == 1
    cpp_narrow = pre_tw + mk_tw + fn_tw.replace("int N)", "unsigned char N)", 1)
    cpp_noconst = pre_tw + mk_tw + fn_tw.replace("const float*", "float*", 1)
    cpp_badptr = pre_tw + mk_tw + fn_tw.replace("const float*", "const unsigned short*", 1)
    for fn_v in (verify_ml_strict, verify_ml_direct_exec_strict):
        assert fn_v(p_tw, km_tw, cpp_tw, kernel_name="twice").ok
        assert not fn_v(p_tw, km_tw, cpp_narrow, kernel_name="twice").ok, f"{fn_v.__name__} accepted unsigned char N!"
        assert not fn_v(p_tw, km_tw, cpp_noconst, kernel_name="twice").ok, f"{fn_v.__name__} accepted non-const input!"
        assert not fn_v(p_tw, km_tw, cpp_badptr, kernel_name="twice").ok, f"{fn_v.__name__} accepted wrong ptr dtype!"
    for tgt_g in ("cuda", "rocm"):
        km_tg, code_tg = _emit(p_tw, tgt_g, "twice")
        assert verify_ml_strict(p_tw, km_tg, code_tg, kernel_name="twice").ok
        assert not verify_ml_strict(p_tw, km_tg, code_tg.replace("int N)", "unsigned char N)", 1), kernel_name="twice").ok
    print("  [M29 PASS] Narrowed int dim (`unsigned char N`), dropped `const`, & wrong pointer type REJECTED across CPU/CUDA/ROCm & direct_exec")

    # 8B. BF16/FP16 vector load/store packing precision swaps (`vec_width=2,4,8`) + CPU dot + CUDA TC MMA (M30a-M30d)
    p_bf = parse_bean_source(
        "bean twice_bf(X: bf16[N,D]) -> (Y: bf16[N,D]) { par i in 0..N { par j in 0..D { Y[i,j] := X[i,j] + X[i,j] } } }"
    )
    for tgt_g in ("cuda", "rocm"):
        for vw in (2, 4, 8):
            km_b, code_b = _emit(p_bf, tgt_g, "twice_bf", **{"p1.vec_width": vw})
            prefix, marker, body = code_b.rpartition('extern "C" __global__')
            assert marker
            r_ok = verify_ml_strict(p_bf, km_b, code_b, kernel_name="twice_bf")
            assert r_ok.ok, f"8B baseline failed {tgt_g} vw={vw}: {r_ok.error}"
            for old, new in (("bean_bf16_to_f32", "bean_f16_to_f32"),
                             (f"bean_pack_bf16x{vw}", f"bean_pack_f16x{vw}")):
                assert old in body
                changed = prefix + marker + body.replace(old, new, 1)
                assert not verify_ml_strict(p_bf, km_b, changed, kernel_name="twice_bf").ok, (
                    f"M30 FAILED: accepted {new} for bf16 on {tgt_g} vw={vw}!"
                )
    # CPU bean_dot_bf16 -> bean_dot_f16 & CUDA TC MMA bean_pack_bf16x2 -> bean_pack_f16x2
    p_blg = parse_bean_file(EXAMPLES / "bf16_linear_gelu.bean")
    km_blg_cpu, code_blg_cpu = _emit(p_blg, "cpu", "bf16_linear_gelu")
    assert verify_ml_strict(p_blg, km_blg_cpu, code_blg_cpu, kernel_name="bf16_linear_gelu").ok
    c_pre, c_mk, c_bd = code_blg_cpu.rpartition('extern "C" void bf16_linear_gelu(')
    assert c_mk and "bean_dot_bf16(" in c_bd
    assert not verify_ml_strict(
        p_blg, km_blg_cpu, c_pre + c_mk + c_bd.replace("bean_dot_bf16(", "bean_dot_f16(", 1),
        kernel_name="bf16_linear_gelu",
    ).ok
    km_blg_cu, code_blg_cu = _emit(p_blg, "cuda", "bf16_linear_gelu")
    p_pre, p_mk, p_bd = code_blg_cu.rpartition('extern "C" __global__')
    assert verify_ml_strict(p_blg, km_blg_cu, code_blg_cu, kernel_name="bf16_linear_gelu").ok
    assert "bean_pack_bf16x2(" in p_bd
    assert not verify_ml_strict(
        p_blg, km_blg_cu, p_pre + p_mk + p_bd.replace("bean_pack_bf16x2(", "bean_pack_f16x2(", 1),
        kernel_name="bf16_linear_gelu",
    ).ok
    print("  [M30 PASS] BF16/FP16 vec2/4/8 load/store swaps (CUDA/ROCm), CPU dot_bf16->f16, & CUDA TC MMA pack swap ALL REJECTED")

    # 8C. GPU Reduction stride, operator, SMEM index & mode mutations (`warp_shfl`, `smem_tree`, `OnlineLSE`, `KWarpReduce`) (M31a-M31f)
    p_rms = parse_bean_file(EXAMPLES / "rmsnorm_swiglu.bean")
    for tgt_g in ("cuda", "rocm"):
        # warp_shfl mode
        km_rw, code_rw = _emit(p_rms, tgt_g, "rmsnorm_swiglu", **{"f0.reduce_mode": "warp_shfl"})
        assert verify_ml_strict(p_rms, km_rw, code_rw, kernel_name="rmsnorm_swiglu").ok
        for old, new in (
            ("++__w) __t0 +=", "__w += 2) __t0 +="),
            ("sm_red[0 + __w]", "sm_red[0 + 0]"),
            ("++__w) __t0 +=", "++__w) __t0 -="),
            ("__off >>= 1", "__off >>= 2"),
            ("ss = sm_red[0];\n  __syncthreads();", "ss = sm_red[0];"),
        ):
            assert code_rw.count(old) == 1, f"Expected 1 occurrence of {old!r} in {tgt_g} warp_shfl"
            assert not verify_ml_strict(
                p_rms, km_rw, code_rw.replace(old, new, 1), kernel_name="rmsnorm_swiglu"
            ).ok, f"M31 FAILED ({tgt_g} warp_shfl): accepted {old!r} -> {new!r}"
        # smem_tree mode
        km_rt, code_rt = _emit(p_rms, tgt_g, "rmsnorm_swiglu", **{"f0.reduce_mode": "smem_tree"})
        assert verify_ml_strict(p_rms, km_rt, code_rt, kernel_name="rmsnorm_swiglu").ok
        for old, new in (
            ("__s >>= 1", "__s >>= 2"),
            ("sm_red[0 + tid] += sm_red[0 + tid + __s];", "sm_red[0 + tid] -= sm_red[0 + tid + __s];"),
            ("sm_red[0 + tid + __s]", "sm_red[0 + tid + 0]"),
        ):
            assert code_rt.count(old) == 1, f"Expected 1 occurrence of {old!r} in {tgt_g} smem_tree"
            assert not verify_ml_strict(
                p_rms, km_rt, code_rt.replace(old, new, 1), kernel_name="rmsnorm_swiglu"
            ).ok, f"M31 FAILED ({tgt_g} smem_tree): accepted {old!r} -> {new!r}"
    # OnlineLSE reduction mutation on CUDA
    p_os = parse_bean_file(EXAMPLES / "online_softmax.bean")
    km_os, code_os = _emit(p_os, "cuda", "online_softmax", **{"f0.reduce_mode": "warp_shfl"})
    assert verify_ml_strict(p_os, km_os, code_os, kernel_name="online_softmax").ok
    assert not verify_ml_strict(
        p_os, km_os, code_os.replace("++__w) bean_lse_combine", "__w += 2) bean_lse_combine", 1),
        kernel_name="online_softmax",
    ).ok
    print("  [M31 PASS] GPU reduction stride, operator, SMEM index & butterfly mutations (warp_shfl/smem_tree/OnlineLSE) ALL REJECTED")

    # 8D. Backward compatibility with v0.2 schedule vectors (`rmsnorm_bwd`, 2D elementwise, `bf16_rms`)
    p_bwd = parse_bean_file(EXAMPLES / "rmsnorm_bwd.bean")
    tp_bwd = typecheck_program(p_bwd)
    sc_bwd_cu = derive_schedule_schema(tp_bwd, target="cuda")
    v02_bwd_keys = [
        "p0.block_size", "p0.math_mode", "f0.reduce_mode", "f0.vec_width", "f0.unroll",
        "f1.reduce_mode", "f1.vec_width", "f1.unroll", "p1.unroll",
    ]
    assert [k.key for k in sc_bwd_cu.knobs[:9]] == v02_bwd_keys
    assert sc_bwd_cu.legacy_v02_dim == 9
    q_v02_bwd = [1, 1, 1, 1, 2, 0, 2, 0, 2]  # non-default 9-element v0.2 schedule vector
    s_bwd = sc_bwd_cu.unpack(q_v02_bwd)
    assert s_bwd["p0.block_size"] == 128 and s_bwd["p0.math_mode"] == "fast"
    assert s_bwd["p1.unroll"] == 4 and s_bwd["p0.rows_per_cta"] == 1 and s_bwd["p1.vec_width"] == 1
    assert check_schedule_validity(tp_bwd, sc_bwd_cu, q_v02_bwd, HardwareLimits.for_target("cuda")).valid
    # 2D elementwise v0.2 vectors (both without and with active `p1.math_mode`)
    tp_bf = typecheck_program(p_bf)
    sc_bf_cu = derive_schedule_schema(tp_bf, target="cuda")
    assert [k.key for k in sc_bf_cu.knobs[:2]] == ["p0.tile_m", "p1.tile_n"]
    assert sc_bf_cu.legacy_v02_dim == 2
    s_2d = sc_bf_cu.unpack([2, 0])
    assert s_2d == {"p0.tile_m": 32, "p1.tile_n": 8, "p1.vec_width": 1}
    p_exp2d = parse_bean_source(
        "bean exp2d(X: bf16[N,D]) -> (Y: bf16[N,D]) { par i in 0..N { par j in 0..D { Y[i,j] := exp(X[i,j]) } } }"
    )
    sc_e2d = derive_schedule_schema(typecheck_program(p_exp2d), target="cuda")
    assert [k.key for k in sc_e2d.knobs[:3]] == ["p0.tile_m", "p1.tile_n", "p1.math_mode"]
    assert sc_e2d.legacy_v02_dim == 3
    assert sc_e2d.unpack([2, 0, 1]) == {"p0.tile_m": 32, "p1.tile_n": 8, "p1.math_mode": "fast", "p1.vec_width": 1}
    print("  [8D PASS] v0.2 schedule-vector backward compatibility verified for rmsnorm_bwd & 2D elementwise")


# ---------------------------------------------------------------------------
# Suite 9: v0.3 Exact Float Serialisation, Full TC MMA PTX/Fallback, & Boundary Audit (M32-M34)
# ---------------------------------------------------------------------------

def test_suite_9_v03_exact_floats_tc_mma_and_boundary_audit():
    print("[Suite 9] v0.3 Exact Float Serialisation, Full TC MMA PTX/Fallback & Boundary Audit (M32-M34)...")
    import ctypes as ct
    import re
    from bean_ast import parse_bean_source
    from bean_gbean import GBeanFile, format_gbean_file, parse_gbean_source

    # M32: Exact lossless float serialisation (Cases #1-#6 + native execution + extreme 1e-30 + NaN fail-closed)
    p_pr = parse_bean_source(
        "bean probe(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] * 0.00000001 } }"
    )
    tp_pr = typecheck_program(p_pr)
    sc_pr = derive_schedule_schema(tp_pr, target="cpu")
    q_pr = sc_pr.default_vector()
    km_pr = lower_typed_program(tp_pr, "cpu", sc_pr.unpack(q_pr), q_pr)
    cpp_pr = emit_cpu(km_pr, "probe")
    assert "1e-08f" in cpp_pr

    # Confirm actual native CPU outputs for X=1e8 are 1.0, 2.0, 0.0
    def _exec_probe(code_s: str) -> float:
        with tempfile.TemporaryDirectory(prefix="bean_probe_") as td:
            so_p = Path(td) / "probe.so"
            subprocess.run(
                ["g++", "-std=c++17", "-O2", "-march=native", "-fopenmp", "-fPIC", "-shared",
                 "-x", "c++", "-", "-o", str(so_p)],
                input=code_s, text=True, check=True,
            )
            fn = getattr(ct.CDLL(str(so_p)), "probe")
            fp = ct.POINTER(ct.c_float)
            fn.argtypes = [fp, fp, ct.c_int]
            fn.restype = None
            x = (ct.c_float * 1)(1e8)
            y = (ct.c_float * 1)(-99.0)
            fn(x, y, 1)
            return float(y[0])

    cpp_2e8 = cpp_pr.replace("1e-08f", "2e-08f", 1)
    cpp_0 = cpp_pr.replace("1e-08f", "0.0f", 1)
    assert abs(_exec_probe(cpp_pr) - 1.0) < 1e-5
    assert abs(_exec_probe(cpp_2e8) - 2.0) < 1e-5
    assert _exec_probe(cpp_0) == 0.0

    # Positive baselines
    for fn_v in (verify_ml_strict, verify_ml_direct_exec_strict):
        r_ok = fn_v(p_pr, km_pr, cpp_pr, kernel_name="probe")
        assert r_ok.ok, f"M32 baseline {fn_v.__name__} failed: {r_ok.error}"
        assert set(r_ok.axioms).issubset(ALLOWED_LEAN_AXIOMS)
    gf_pr = parse_gbean_source(format_gbean_file(GBeanFile.from_program_v2(p_pr)))
    r_v2_ok = verify_ml_strict(gf_pr.program, km_pr, cpp_pr, v2_genome=gf_pr, kernel_name="probe")
    assert r_v2_ok.ok and r_v2_ok.genome_decode_verified, f"M32 v2 baseline failed: {r_v2_ok.error}"
    assert set(r_v2_ok.axioms).issubset(ALLOWED_LEAN_AXIOMS)
    idx_1e8 = next(i for i, v in enumerate(gf_pr.const_pool) if v == 1e-8)

    # Cases 1-4: Emitted CPU literal mutations (1e-08f -> 2e-08f / 0.0f) under both validators
    for fn_v in (verify_ml_strict, verify_ml_direct_exec_strict):
        assert not fn_v(p_pr, km_pr, cpp_2e8, kernel_name="probe").ok, f"M32 FAILED: {fn_v.__name__} accepted 2e-08f"
        assert not fn_v(p_pr, km_pr, cpp_0, kernel_name="probe").ok, f"M32 FAILED: {fn_v.__name__} accepted 0.0f"
    # Cases 5-6: Raw .gbean v2 const_pool mutations (1e-8 -> 2e-8 / 0.0 / NaN)
    for bad_val in (2e-8, 0.0, float("nan")):
        gf_bad = copy.deepcopy(gf_pr)
        gf_bad.const_pool = [bad_val if i == idx_1e8 else v for i, v in enumerate(gf_pr.const_pool)]
        assert not verify_ml_strict(gf_pr.program, km_pr, cpp_pr, v2_genome=gf_bad, kernel_name="probe").ok, (
            f"M32 FAILED: v2 accepted const_pool={bad_val}"
        )
    # Extreme tiny float literal (1e-30 vs 2e-30 vs 0.0)
    p_tiny = parse_bean_source("bean tiny(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] * 1e-30 } }")
    tp_tiny = typecheck_program(p_tiny)
    sc_tiny = derive_schedule_schema(tp_tiny, target="cpu")
    q_tiny = sc_tiny.default_vector()
    km_tiny = lower_typed_program(tp_tiny, "cpu", sc_tiny.unpack(q_tiny), q_tiny)
    cpp_tiny = emit_cpu(km_tiny, "tiny")
    assert verify_ml_strict(p_tiny, km_tiny, cpp_tiny, kernel_name="tiny").ok
    assert not verify_ml_strict(p_tiny, km_tiny, cpp_tiny.replace("1e-30f", "2e-30f", 1), kernel_name="tiny").ok
    assert not verify_ml_strict(p_tiny, km_tiny, cpp_tiny.replace("1e-30f", "0.0f", 1), kernel_name="tiny").ok
    print("  [M32 PASS] Exact lossless float serialisation rejected all 6 1e-8/2e-8/0.0 cases + 1e-30 + NaN")

    # M33: Complete KTcMmaTile PTX & fallback semantics (Cases #7-#10 + extras, CUDA & ROCm)
    p_tc = parse_bean_file(EXAMPLES / "bf16_linear_gelu.bean")
    tp_tc = typecheck_program(p_tc)
    sc_tc = derive_schedule_schema(tp_tc, target="cuda")
    q_tc = sc_tc.default_vector()
    km_tc = lower_typed_program(tp_tc, "cuda", sc_tc.unpack(q_tc), q_tc)
    cu_tc = emit_cuda(km_tc, "bf16_linear_gelu")
    r_tc_ok = verify_ml_strict(p_tc, km_tc, cu_tc, kernel_name="bf16_linear_gelu")
    assert r_tc_ok.ok, f"M33 CUDA baseline failed: {r_tc_ok.error}"
    assert set(r_tc_ok.axioms).issubset(ALLOWED_LEAN_AXIOMS)

    tc_mutations = [
        ("case7_pack_idx", "2 * mt + 1]);", "2 * mt + 0]);"),
        ("case8_mma_in_swap", '"r"(__a0), "r"(__a1)', '"r"(__a1), "r"(__a0)'),
        ("case9_fallback_stride", "__kk < 16; ++__kk", "__kk < 16; __kk += 2"),
        ("case10_fallback_fma", "fmaf(__va0, __vb0, acc_c0_0)", "fmaf(__va0, __vb1, acc_c0_0)"),
        ("mma_out_swap", '"+f"(acc_c0_0), "+f"(acc_c0_1)', '"+f"(acc_c0_1), "+f"(acc_c0_0)'),
        ("ptx_template_swap", "{%4,%5,%6,%7}", "{%5,%4,%6,%7}"),
        ("outer_ks_stride", "__ks += 16", "__ks += 32"),
        ("mo_no_offset", "int __mo = (0), __no = (((wid) * (8)));", "int __mo = (0), __no = (0);"),
    ]
    for label, old, new in tc_mutations:
        assert old in cu_tc, f"M33 missing {old!r} in CUDA tc_mma output"
        bad_cu = cu_tc.replace(old, new, 1)
        assert not verify_ml_strict(p_tc, km_tc, bad_cu, kernel_name="bf16_linear_gelu").ok, (
            f"M33 FAILED: accepted CUDA tc_mma mutation {label}"
        )
    # ROCm portable FMA fallback positive + mutations
    sc_rc = derive_schedule_schema(tp_tc, target="rocm")
    q_rc = sc_rc.default_vector()
    km_rc = lower_typed_program(tp_tc, "rocm", sc_rc.unpack(q_rc), q_rc)
    hip_rc = emit_rocm(km_rc, "bf16_linear_gelu")
    assert verify_ml_strict(p_tc, km_rc, hip_rc, kernel_name="bf16_linear_gelu").ok
    assert not verify_ml_strict(
        p_tc, km_rc, hip_rc.replace("__kk < 16; ++__kk", "__kk < 16; __kk += 2", 1), kernel_name="bf16_linear_gelu"
    ).ok
    assert not verify_ml_strict(
        p_tc, km_rc, hip_rc.replace("fmaf(__va0, __vb0, acc_c0_0)", "fmaf(__va0, __vb1, acc_c0_0)", 1),
        kernel_name="bf16_linear_gelu",
    ).ok
    print("  [M33 PASS] Full TC MMA PTX & fallback semantics rejected cases #7-#10 + out-swap/PTX-template/ks-stride/mo-no/ROCm")

    # M34: Analogous Python-to-Lean boundary information-loss regressions
    # (a) Dynamic SMEM offset aliasing (`__bean_dyn_smem + <off>;` -> `__bean_dyn_smem + 0;`)
    p_fl, _, km_fl_cu, cu_fl = _compile_ml("flce_fwd", "cuda")
    assert verify_ml_strict(p_fl, km_fl_cu, cu_fl, kernel_name="flce_fwd").ok
    m_dyn = re.search(r"__bean_dyn_smem \+ ([1-9]\d*);", cu_fl)
    assert m_dyn, "Expected non-zero dynamic SMEM offset in flce_fwd CUDA"
    assert not verify_ml_strict(
        p_fl, km_fl_cu, cu_fl.replace(m_dyn.group(0), "__bean_dyn_smem + 0;", 1), kernel_name="flce_fwd"
    ).ok
    # (b) Narrow integer cast separation (`(int)(` -> `(short)(` / `(char)(`)
    p_ic = parse_bean_source("bean icast(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := f32(i32(X[i])) } }")
    tp_ic = typecheck_program(p_ic)
    sc_ic = derive_schedule_schema(tp_ic, target="cpu")
    q_ic = sc_ic.default_vector()
    km_ic = lower_typed_program(tp_ic, "cpu", sc_ic.unpack(q_ic), q_ic)
    cpp_ic = emit_cpu(km_ic, "icast")
    pre_ic, mk_ic, fn_ic = cpp_ic.rpartition('extern "C" void icast(')
    assert mk_ic and "(int)(" in fn_ic
    assert verify_ml_strict(p_ic, km_ic, cpp_ic, kernel_name="icast").ok
    assert not verify_ml_strict(
        p_ic, km_ic, pre_ic + mk_ic + fn_ic.replace("(int)(", "(short)(", 1), kernel_name="icast"
    ).ok
    assert not verify_ml_strict(
        p_ic, km_ic, pre_ic + mk_ic + fn_ic.replace("(int)(", "(char)(", 1), kernel_name="icast"
    ).ok
    # (c) CPU `bean_dot_simd` 4th arg (`simd_width`) mutation
    p_fl_cpu, _, km_fl_cpu, cpp_fl_cpu = _compile_ml("flce_fwd", "cpu")
    pre_f, mk_f, fn_f = cpp_fl_cpu.rpartition('extern "C" void flce_fwd(')
    assert mk_f and ", 8);" in fn_f
    assert verify_ml_strict(p_fl_cpu, km_fl_cpu, cpp_fl_cpu, kernel_name="flce_fwd").ok
    assert not verify_ml_strict(
        p_fl_cpu, km_fl_cpu, pre_f + mk_f + fn_f.replace(", 8);", ", 1);", 1), kernel_name="flce_fwd"
    ).ok
    print("  [M34 PASS] Boundary audit fixes (dynamic SMEM offset, (short)/(char) narrow casts, dot simd_width) ALL REJECTED")


# ---------------------------------------------------------------------------
# Suite 10: v0.3 Multi-Warp Tensor Core, Async Pipeline & Search Space (M35–M37)
# ---------------------------------------------------------------------------

def test_suite_10_v03_multiwarp_tc_async_and_search_space():
    print("[Suite 10] v0.3 Multi-Warp TC, Async Pipeline, Adversarial & Search Space (M35–M37)...")
    from bean_evo_api import (
        HardwareLimits, ScheduleDedupCache, audit_schedule_diversity,
        check_schedule_validity, mutate_schedule_local,
    )
    from bean_hw import gpu_info_for_arch

    def _walk(stmts):
        for s in stmts:
            yield s
            for fld in ("body", "then_body", "else_body"):
                yield from _walk(getattr(s, fld, ()))

    def _compile_opts(prog, target, opts):
        tp = typecheck_program(prog)
        sc = derive_schedule_schema(tp, target=target)
        cfg = sc.unpack(sc.default_vector())
        for k in opts:
            assert k in cfg, f"Unknown schedule knob {k!r}"
        cfg.update(opts)
        q = sc.pack(cfg)
        km = lower_typed_program(tp, target, sc.unpack(q), q)
        code = emit_cuda(km, prog.name) if target == "cuda" else emit_rocm(km, prog.name)
        return km, code

    gelu = parse_bean_file(EXAMPLES / "bf16_linear_gelu.bean")

    # M35: Positive strict_v1 proofs for multi-warp KTcMmaGrid + cp.async + ldmatrix + XOR swizzle
    # across CUDA (64x64 s3 swz4, 128x128 s3 swz4, 128x128 s4 cuda_ampere, 64x64 m16n8k8 nm,
    # 64x64 persistent) and ROCm (64x64 s2 portable FMA fallback).
    m35_cases = [
        ("64x64_s3_swz4", "cuda", "cuda", {
            "p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32,
            "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native",
            "c0.pipe_stages": 3, "p0.cta_order": "swizzle4",
        }),
        ("128x128_s3_swz4", "cuda", "cuda", {
            "p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32,
            "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native",
            "c0.pipe_stages": 3, "p0.cta_order": "swizzle4",
        }),
        ("128x128_s4_ampere", "cuda", "cuda_ampere", {
            "p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32,
            "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native",
            "c0.pipe_stages": 4, "p0.cta_order": "swizzle4",
        }),
        ("64x64_m16n8k8_nm", "cuda", "cuda", {
            "p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32,
            "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native",
            "c0.pipe_stages": 2, "c0.mma_shape": "m16n8k8", "c0.frag_reuse": "nm",
        }),
        ("64x64_persistent", "cuda", "cuda", {
            "p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32,
            "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native",
            "c0.pipe_stages": 2, "p0.cta_order": "persistent",
        }),
        ("rocm_64x64_s2", "rocm", "rocm", {
            "p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32,
            "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native",
            "c0.pipe_stages": 2,
        }),
    ]
    for label, target, hw_c, opts in m35_cases:
        km, code = _compile_opts(gelu, target, opts)
        assert any(isinstance(s, kir_mod.KTcMmaGrid) for s in _walk(km.body)), f"M35 {label}: no KTcMmaGrid"
        res = verify_ml_strict(gelu, km, code, kernel_name=gelu.name, hw_contract=hw_c)
        assert res.ok, f"M35 {label} failed strict_v1: {res.error}"
        assert set(res.axioms).issubset(ALLOWED_LEAN_AXIOMS)
    print("  [M35 PASS] 6 multi-warp KTcMmaGrid + async + XOR-swizzle configs (CUDA & ROCm) strict_v1 verified")

    # M36: Adversarial rejections on multi-warp TC + async pipeline (12 mutations)
    km_base, code_base = _compile_opts(gelu, "cuda", {
        "p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32,
        "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native",
        "c0.pipe_stages": 3, "p0.cta_order": "swizzle4",
    })
    pre_b, mk_b, kbody_b = code_base.rpartition('extern "C" __global__')
    assert mk_b

    code_muts = [
        ("wait_depth", "bean_cp_async_wait<2>();", "bean_cp_async_wait<3>();"),
        ("ldm_swz", "(__k8A ^ (__rA & 3))", "(__k8A ^ (__rA & 1))"),
        ("mma_reg_swap", '"r"(__fA[__tm][0]), "r"(__fA[__tm][1])', '"r"(__fA[__tm][1]), "r"(__fA[__tm][0])'),
        ("fallback_fma_swap", "fmaf(__va0[__tm], __vb0[__tn], acc_c0[__tm][__tn][0])", "fmaf(__va0[__tm], __vb1[__tn], acc_c0[__tm][__tn][0])"),
        ("dyn_smem_alias", "(__bean_dyn_smem_raw + 12288)", "(__bean_dyn_smem_raw + 0)"),
        ("ks_stride", "for (int __ks = 0; __ks < 32; __ks += 16)", "for (int __ks = 0; __ks < 32; __ks += 32)"),
        ("cp_async_swz", "((k8_i) ^ ((r_i) & 3))", "((k8_i) ^ ((r_i) & 1))"),
        ("mma_accum_swap", '"+f"(acc_c0[__tm][__tn][0]), "+f"(acc_c0[__tm][__tn][1])', '"+f"(acc_c0[__tm][__tn][1]), "+f"(acc_c0[__tm][__tn][0])'),
        ("ldm_buf_swap", "bean_ldmatrix_x4(__fA[__tm], &sA_c0[", "bean_ldmatrix_x4(__fA[__tm], &sB_c0["),
    ]
    for label, old, new in code_muts:
        assert old in kbody_b, f"M36 missing {old!r}"
        bad_code = pre_b + mk_b + kbody_b.replace(old, new, 1)
        assert not verify_ml_strict(gelu, km_base, bad_code, kernel_name=gelu.name, hw_contract="cuda").ok, (
            f"M36 FAILED: accepted adversarial mutation {label}"
        )

    # 64KB dynamic SMEM on 48KB cudaDefault contract must be rejected
    km_s4, code_s4 = _compile_opts(gelu, "cuda", {
        "p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32,
        "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native",
        "c0.pipe_stages": 4, "p0.cta_order": "swizzle4",
    })
    assert not verify_ml_strict(gelu, km_s4, code_s4, kernel_name=gelu.name, hw_contract="cuda").ok, (
        "M36 FAILED: accepted 64KB SMEM kernel under 48KB cudaDefault contract"
    )

    # KIR async RAW race (drop post-wait barrier) & WAR race (drop post-MMA barrier)
    km_raw = copy.deepcopy(km_base)
    for st in _walk(km_raw.body):
        if hasattr(st, "body") and any(isinstance(c, kir_mod.KAsyncWait) for c in st.body):
            nb, dropped = [], False
            for idx, c in enumerate(st.body):
                if not dropped and idx > 0 and isinstance(st.body[idx - 1], kir_mod.KAsyncWait) and isinstance(c, kir_mod.KCtaBarrier):
                    dropped = True
                    continue
                nb.append(c)
            if dropped:
                st.body = nb
                break
    assert not verify_ml_strict(gelu, km_raw, emit_cuda(km_raw, gelu.name), kernel_name=gelu.name).ok, (
        "M36 FAILED: accepted KIR async RAW race"
    )

    km_war = copy.deepcopy(km_base)
    for st in _walk(km_war.body):
        if hasattr(st, "body") and any(isinstance(c, kir_mod.KAsyncWait) for c in st.body):
            nb = list(st.body)
            if nb and isinstance(nb[-1], kir_mod.KCtaBarrier):
                nb.pop()
                st.body = nb
                break
    assert not verify_ml_strict(gelu, km_war, emit_cuda(km_war, gelu.name), kernel_name=gelu.name).ok, (
        "M36 FAILED: accepted KIR async WAR race"
    )

    # Proven smem_vec epilogue passes strict_v1 and rejects adversarial epilogue corruption
    km_epi, code_epi = _compile_opts(gelu, "cuda", {
        "p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32,
        "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native",
        "c0.pipe_stages": 2, "p1.epilogue_mode": "smem_vec",
    })
    res_epi = verify_ml_strict(gelu, km_epi, code_epi, kernel_name=gelu.name)
    assert res_epi.ok, f"M36 FAILED: smem_vec epilogue should now pass strict_v1: {res_epi.error}"
    assert set(res_epi.axioms).issubset(ALLOWED_LEAN_AXIOMS)
    assert not verify_ml_strict(gelu, km_epi, code_epi.replace("erff(", "sinf(", 1), kernel_name=gelu.name).ok, (
        "M36 FAILED: accepted corrupted smem_vec epilogue"
    )
    # Corrupted KIR with alias_offset_zero=True WITHOUT separating barrier must be rejected fail-closed
    km_epi_nobar = copy.deepcopy(km_epi)
    bar_idx = next(i for i, st in enumerate(km_epi_nobar.body) if isinstance(st, kir_mod.KCtaBarrier))
    km_epi_nobar.body.pop(bar_idx)
    assert not verify_ml_strict(gelu, km_epi_nobar, emit_cuda(km_epi_nobar, gelu.name), kernel_name=gelu.name).ok, (
        "M36 FAILED: accepted offset-0 aliased sEpi KIR without separating barrier"
    )
    # Corrupted KIR forcing sB_c0 to alias_offset_zero=True while live alongside sA_c0 must be rejected
    km_epi_sba = copy.deepcopy(km_epi)
    for st in km_epi_sba.body:
        if isinstance(st, kir_mod.KDeclSmem) and st.name == "sB_c0":
            st.alias_offset_zero = True
    km_epi_sba.launch.dynamic_smem_bytes = 16384
    assert not verify_ml_strict(gelu, km_epi_sba, emit_cuda(km_epi_sba, gelu.name), kernel_name=gelu.name).ok, (
        "M36 FAILED: accepted KIR with live sB_c0 forced to alias_offset_zero=True"
    )
    print("  [M36 PASS] 14 multi-warp TC/async/alias0 adversarial mutations + SMEM contract + smem_vec checks VERIFIED")

    # M37: Search-space hygiene (diversity audit, KIR dedup, v0.2 migration, HW resource gating)
    tp_g = typecheck_program(gelu)
    sc_g = derive_schedule_schema(tp_g, target="cuda")
    # Historical v0.2 6-element vector migrates losslessly to v0.3 schema defaults
    q_v02 = [1, 1, 1, 1, 4, 2]
    q_mig = sc_g.migrate_vector(q_v02)
    assert len(q_mig) == len(sc_g.knobs) and q_mig[:6] == q_v02
    assert sc_g.unpack(q_mig)["p0.tile_m"] == 16 and sc_g.unpack(q_mig)["c0.pipe_stages"] == 1
    # Resource gating rejects 128x128 s4 on sm_61 (48KB SMEM) but accepts on sm_86 (101KB opt-in)
    cfg_s4 = sc_g.unpack(sc_g.default_vector())
    cfg_s4.update({"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 4})
    q_s4 = sc_g.pack(cfg_s4)
    hw_pascal = gpu_info_for_arch("sm_61")
    hw_ampere = gpu_info_for_arch("sm_86")
    lim_p = HardwareLimits.for_target("cuda", hw_pascal)
    lim_a = HardwareLimits.for_target("cuda", hw_ampere)
    vr_p = check_schedule_validity(tp_g, sc_g, q_s4, limits=lim_p, hw=hw_pascal)
    vr_a = check_schedule_validity(tp_g, sc_g, q_s4, limits=lim_a, hw=hw_ampere)
    assert not vr_p.valid, "M37: 128x128 s4 should be pre-filtered on sm_61 (48KB SMEM)"
    assert vr_a.valid, f"M37: 128x128 s4 should be valid on sm_86: {vr_a.reasons}"
    # Diversity audit + KIR dedup cache
    audit = audit_schedule_diversity(tp_g, sc_g, n_samples=40, seed=42, limits=lim_a, hw=hw_ampere)
    assert audit["distinct_canonical_q"] >= 20, f"M37: low canonical diversity: {audit}"
    assert audit["distinct_kir_fingerprints"] == audit["distinct_canonical_q"], (
        f"M37: canonical schedules collapsed to duplicate KIR: {audit}"
    )
    assert audit["distinct_emitted_kernels"] == audit["distinct_kir_fingerprints"], (
        f"M37: distinct KIR collapsed to identical emitted kernels: {audit}"
    )
    # Locality-preserving mutation produces valid neighbours
    import random as _rnd
    rng = _rnd.Random(7)
    mut_ok = 0
    for _ in range(10):
        qm = mutate_schedule_local(q_s4, sc_g, rng, tp=tp_g, limits=lim_a)
        if check_schedule_validity(tp_g, sc_g, qm, limits=lim_a, hw=hw_ampere).valid:
            mut_ok += 1
    assert mut_ok == 10, f"M37: mutate_schedule_local produced invalid schedules ({mut_ok}/10)"
    cache = ScheduleDedupCache()
    calls = {"n": 0}
    def _eval(_km, _qc, _fp):
        calls["n"] += 1
        return calls["n"]
    r1, h1 = cache.lookup_or_eval(tp_g, sc_g, q_mig, _eval)
    r2, h2 = cache.lookup_or_eval(tp_g, sc_g, list(q_mig), _eval)
    r3, h3 = cache.lookup_or_eval(tp_g, sc_g, q_s4, _eval)
    assert r1 == r2 == 1 and not h1 and h2 and r3 == 2 and not h3 and calls["n"] == 2, (
        f"M37: dedup cache failed ({r1},{h1},{r2},{h2},{r3},{h3},{calls})"
    )
    print(f"  [M37 PASS] Search-space hygiene verified (v0.2 migration, sm_61 vs sm_86 gating, {audit['distinct_emitted_kernels']}/{audit['valid_samples']} 1:1 distinct kernels)")


# ---------------------------------------------------------------------------
# Suite 11: Bean v0.3 Release Blockers #1–#5 Permanent Regressions
# ---------------------------------------------------------------------------

def test_suite_11_v03_release_blockers_1_through_5():
    print("[Suite 11] Bean v0.3 Release Blockers #1-#5 (Exhaustive KTcMmaGrid, Bundle Tampering, FLCE v0.2, >48KiB SMEM, Split-K/P2/P4 strict_v1)...")
    from bean_ast import BeanCompileError, parse_bean_source
    from bean_bundle import ParetoArchive, WorkloadRule, build_pareto_variant, export_cuh_bundle, export_so_bundle

    def _compile_opts(prog, target, opts):
        tp = typecheck_program(prog)
        sc = derive_schedule_schema(tp, target=target)
        sd = sc.unpack(sc.default_vector())
        sd.update(opts)
        q = sc.pack(sd)
        km = lower_typed_program(tp, target, sc.unpack(q), q)
        return km, EMITTERS[target](km, prog.name)

    gelu = parse_bean_file(EXAMPLES / "bf16_linear_gelu.bean")

    # Blocker #1: Exhaustive fail-closed KTcMmaGrid target verification (CUDA ldmatrix, CUDA pack, CUDA FMA, ROCm FMA)
    km_ldm, code_ldm = _compile_opts(gelu, "cuda", {
        "p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32,
        "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native", "c0.pipe_stages": 3,
    })
    assert verify_ml_strict(gelu, km_ldm, code_ldm, kernel_name=gelu.name, hw_contract="cuda").ok
    pre_l, mk_l, body_l = code_ldm.rpartition('extern "C" __global__')
    for lbl, old, new in [
        ("ldm_a_lane_15_to_7", "(lane & 15)", "(lane & 7)"),
        ("ldm_b_lane_7_to_3", "(lane & 7)", "(lane & 3)"),
        ("ldm_k_sel_1_to_0", "((lane >> 4) & 1)", "((lane >> 4) & 0)"),
        ("ldm_short_a_loop", "for (int __tm = 0; __tm < 2; ++__tm)", "for (int __tm = 0; __tm < 1; ++__tm)"),
        ("ldm_insert_acc_reset",
         'asm volatile("mma.sync.aligned.m16n8k16',
         'acc_c0[__tm][__tn][0] = 0.0f;\nasm volatile("mma.sync.aligned.m16n8k16'),
        ("fma_k_cur_0", "int __k_cur = __ks + __kk;", "int __k_cur = __ks + 0;"),
        ("fma_r1_0", ", __r1 = __r0 + 8;", ", __r1 = __r0 + 0;"),
        ("fma_bf16_to_f16", "bean_bf16_to_f32(sA_c0[", "bean_f16_to_f32(sA_c0["),
        ("fma_short_kk_loop", "for (int __kk = 0; __kk < 16; ++__kk)", "for (int __kk = 0; __kk < 8; ++__kk)"),
    ]:
        assert old in body_l, f"B1 missing {old!r} in CUDA ldmatrix"
        bad = pre_l + mk_l + body_l.replace(old, new, 1)
        assert not verify_ml_strict(gelu, km_ldm, bad, kernel_name=gelu.name, hw_contract="cuda").ok, (
            f"B1 FAILED: accepted CUDA ldmatrix mutation {lbl}"
        )

    # CUDA pack branch (f32 SMEM -> explicit bean_pack_bf16x2)
    km_pk, code_pk = _compile_opts(gelu, "cuda", {
        "p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32,
        "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "f32", "c0.pipe_stages": 2,
    })
    assert verify_ml_strict(gelu, km_pk, code_pk, kernel_name=gelu.name, hw_contract="cuda").ok
    pre_p, mk_p, body_p = code_pk.rpartition('extern "C" __global__')
    for lbl, old, new in [
        ("pack_bf16_to_f16", "bean_pack_bf16x2(", "bean_pack_f16x2("),
        ("pack_r1_0", ", __r1 = __r0 + 8;", ", __r1 = __r0 + 0;"),
    ]:
        assert old in body_p, f"B1 missing {old!r} in CUDA pack"
        bad = pre_p + mk_p + body_p.replace(old, new, 1)
        assert not verify_ml_strict(gelu, km_pk, bad, kernel_name=gelu.name, hw_contract="cuda").ok, (
            f"B1 FAILED: accepted CUDA pack mutation {lbl}"
        )

    # ROCm KTcMmaGrid FMA branch
    km_rc, code_rc = _compile_opts(gelu, "rocm", {
        "p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32,
        "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native", "c0.pipe_stages": 2,
    })
    assert verify_ml_strict(gelu, km_rc, code_rc, kernel_name=gelu.name, hw_contract="rocm").ok
    pre_r, mk_r, body_r = code_rc.rpartition('extern "C" __global__')
    for lbl, old, new in [
        ("rocm_k_cur_0", "int __k_cur = __ks + __kk;", "int __k_cur = __ks + 0;"),
        ("rocm_r1_0", ", __r1 = __r0 + 8;", ", __r1 = __r0 + 0;"),
        ("rocm_bf16_to_f16", "bean_bf16_to_f32(sA_c0[", "bean_f16_to_f32(sA_c0["),
        ("rocm_short_b_loop", "for (int __tn = 0; __tn < 4; ++__tn)", "for (int __tn = 0; __tn < 2; ++__tn)"),
        ("rocm_insert_acc_reset",
         "acc_c0[__tm][__tn][0] = fmaf(__va0[__tm], __vb0[__tn], acc_c0[__tm][__tn][0]);",
         "acc_c0[__tm][__tn][0] = 0.0f;\nacc_c0[__tm][__tn][0] = fmaf(__va0[__tm], __vb0[__tn], acc_c0[__tm][__tn][0]);"),
    ]:
        assert old in body_r, f"B1 missing {old!r} in ROCm"
        bad = pre_r + mk_r + body_r.replace(old, new, 1)
        assert not verify_ml_strict(gelu, km_rc, bad, kernel_name=gelu.name, hw_contract="rocm").ok, (
            f"B1 FAILED: accepted ROCm mutation {lbl}"
        )
    print("  [B1 PASS] 16/16 exhaustive KTcMmaGrid mutations (CUDA ldmatrix/pack/FMA + ROCm FMA) REJECTED")

    # Blocker #2: Tamper-evident strict bundle verification (.cuh AND .so)
    with tempfile.TemporaryDirectory(prefix="bean_b2_") as td:
        tdp = Path(td)
        v_cu = build_pareto_variant(
            gelu, variant_id="tc_64_s3", target="cuda", dtype="bf16",
            schedule_overrides={
                "p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32,
                "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native", "c0.pipe_stages": 3,
            },
            rule=WorkloadRule(dtype="bf16", is_default=True),
        )
        arc_cu = ParetoArchive(gelu, "cuda", [v_cu])
        rep_cu = arc_cu.verify_all_strict()
        assert rep_cu["all_strict_verified"], f"B2 .cuh baseline strict failed: {rep_cu}"
        # Unmutated strict export succeeds
        art_ok = export_cuh_bundle(arc_cu, tdp / "ok.cuh", require_strict=True)
        assert art_ok.is_file()
        # Mutate cp_async_wait<2> -> <3> AFTER verify_all_strict() -> export MUST FAIL CLOSED!
        assert "bean_cp_async_wait<2>();" in v_cu.emitted_code
        v_cu.emitted_code = v_cu.emitted_code.replace("bean_cp_async_wait<2>();", "bean_cp_async_wait<3>();", 1)
        try:
            export_cuh_bundle(arc_cu, tdp / "bad.cuh", require_strict=True)
            raise AssertionError("B2 FAILED: exported .cuh after mutating cp_async_wait<2> -> <3>!")
        except BeanCompileError as exc:
            assert "stale" in str(exc).lower() or "binding" in str(exc).lower()

        # .so CPU bundle tamper check
        p_twice = parse_bean_source("bean twice(X: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := X[i] + X[i] } }")
        v_cpu = build_pareto_variant(p_twice, variant_id="cpu_def", target="cpu",
                                     rule=WorkloadRule(dtype="f32", is_default=True))
        arc_cpu = ParetoArchive(p_twice, "cpu", [v_cpu])
        rep_cpu = arc_cpu.verify_all_strict()
        assert rep_cpu["all_strict_verified"], f"B2 .so baseline strict failed: {rep_cpu}"
        art_so_ok = export_so_bundle(arc_cpu, tdp / "ok_so", require_strict=True)
        assert art_so_ok.binary_path.is_file()
        assert " + " in v_cpu.emitted_code
        v_cpu.emitted_code = v_cpu.emitted_code.replace(" + ", " - ", 1)
        try:
            export_so_bundle(arc_cpu, tdp / "bad_so", require_strict=True)
            raise AssertionError("B2 FAILED: exported .so after mutating CPU source!")
        except BeanCompileError as exc:
            assert "stale" in str(exc).lower() or "binding" in str(exc).lower()
    print("  [B2 PASS] Tamper-evident strict_v1 bundle certificates verified for both .cuh and .so")

    # Blocker #3: Genuine v0.2 BF16 FLCE schedule migration (CUDA & ROCm preserve c0.mma_order)
    p_flce = parse_bean_source("""
bean bf16_flce(H: bf16[BT, D], W: bf16[V, D], target: i32[BT]) -> (loss: f32[BT], lse: f32[BT]) {
  par t in 0..BT {
    let (m, l, z_tgt) = tile_fold v in 0..V using Product(OnlineLSE, Sum) {
      let z = contract(H[t, :], W[v, :]^T)
      let lse_v = lift_lse(z)
      let hit = mask(v == target[t], z, 0.0)
      (lse_v, hit)
    }
    let lse_val = m + log(l)
    lse[t] := lse_val
    loss[t] := lse_val - z_tgt
  }
}
""")
    tp_flce = typecheck_program(p_flce)
    for tgt_name, q_v02 in [("cuda", [1, 1, 1, 1, 0, 1, 4, 0, 2]), ("rocm", [0, 1, 1, 1, 1, 0, 1, 4, 0, 2])]:
        sc_f = derive_schedule_schema(tp_flce, target=tgt_name)
        assert "c0.mma_order" in [k.key for k in sc_f.knobs], f"B3 FAILED: c0.mma_order pruned on {tgt_name}"
        q_mig = sc_f.migrate_vector(q_v02)
        assert len(q_mig) == len(sc_f.knobs) and q_mig[:len(q_v02)] == q_v02
        km_f = lower_typed_program(tp_flce, tgt_name, sc_f.unpack(q_mig), q_mig)
        assert km_f.launch.threads_per_cta > 0
    print("  [B3 PASS] Historical v0.2 BF16 FLCE schedules migrate cleanly on CUDA (9D) and ROCm (10D)")

    # Blocker #4: Exported CUDA .cuh launchers opt into dynamic SMEM > 48 KiB and propagate errors
    p_gemm = parse_bean_source("""
bean bf16_gemm(A: bf16[M, K], B: bf16[N, K]) -> (C: f32[M, N]) {
  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]^T) } }
}
""")
    v64 = build_pareto_variant(
        p_gemm, variant_id="tc_64k", target="cuda", dtype="bf16",
        schedule_overrides={"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 32, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 4},
        rule=WorkloadRule(dtype="bf16", dim_bounds={"M": (128, None)}),
    )
    v96 = build_pareto_variant(
        p_gemm, variant_id="tc_96k", target="cuda", dtype="bf16",
        schedule_overrides={"p0.tile_m": 128, "p1.tile_n": 128, "c0.tile_k": 64, "p0.warps_m": 2, "p1.warps_n": 4, "c0.smem_prec": "native", "c0.pipe_stages": 3},
        rule=WorkloadRule(dtype="bf16", is_default=True),
    )
    assert v64.kernel_module.launch.dynamic_smem_bytes == 65536 and v96.kernel_module.launch.dynamic_smem_bytes == 98304
    with tempfile.TemporaryDirectory(prefix="bean_b4_") as td:
        art4 = export_cuh_bundle(ParetoArchive(p_gemm, "cuda", [v64, v96]), Path(td) / "b4.cuh", require_strict=False)
        hdr = art4.read_text()
        for tok in (
            "cudaDevAttrMaxSharedMemoryPerBlockOptin",
            "cudaFuncAttributeMaxDynamicSharedMemorySize",
            "cudaFuncSetAttribute",
            "cudaFuncGetAttributes",
            "cudaGetLastError",
            "65536",
            "98304",
        ):
            assert tok in hdr, f"B4 FAILED: exported .cuh missing {tok!r}"
    print("  [B4 PASS] Exported >48 KiB (64/96 KiB) CUDA .cuh launchers validate limits, opt-in SMEM & propagate errors")

    # Blocker #5: Complete strict_v1 symbolic verification for Split-K, P2 TC FLCE, and P4 dual-TC Attention
    km_sk2, code_sk2 = _compile_opts(p_gemm, "cuda", {
        "p0.tile_m": 64, "p1.tile_n": 64, "c0.tile_k": 32,
        "p0.warps_m": 2, "p1.warps_n": 2, "c0.smem_prec": "native", "c0.pipe_stages": 2, "c0.split_k": 2,
    })
    assert verify_ml_strict(p_gemm, km_sk2, code_sk2, kernel_name=p_gemm.name).ok
    km_sk_bad = copy.deepcopy(km_sk2)
    km_sk_bad.launch.grid_expr = (km_sk_bad.launch.grid_expr[0], km_sk_bad.launch.grid_expr[1], "1")
    assert not verify_ml_strict(p_gemm, km_sk_bad, code_sk2, kernel_name=p_gemm.name).ok
    p_gemm_nonlin = parse_bean_source("""
bean bf16_gemm(A: bf16[M, K], B: bf16[N, K]) -> (C: f32[M, N]) {
  par m in 0..M { par n in 0..N { C[m, n] := contract(A[m, :], B[n, :]^T) + 1.0 } }
}
""")
    assert not verify_ml_strict(p_gemm_nonlin, km_sk2, code_sk2, kernel_name=p_gemm.name).ok

    km_p2, code_p2 = _compile_opts(p_flce, "cuda", {
        "c0.mma_mode": "tc_mma", "c0.smem_prec": "native", "f0.pipe_stages": 3,
    })
    assert verify_ml_strict(p_flce, km_p2, code_p2, kernel_name=p_flce.name).ok
    assert not verify_ml_strict(p_flce, km_p2, code_p2.replace("lse_val) - (run_z_tgt", "lse_val) + (run_z_tgt", 1), kernel_name=p_flce.name).ok

    gqa_txt = (EXAMPLES / "gqa_flash_attn.bean").read_text()
    p_gqa = parse_bean_source(
        gqa_txt.replace("f32[", "bf16[").replace("lse: bf16[", "lse: f32[").replace("head_scale: bf16[", "head_scale: f32[")
    )
    km_p4a, code_p4a = _compile_opts(p_gqa, "cuda", {
        "p0.tile_q": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2,
    })
    assert verify_ml_strict(p_gqa, km_p4a, code_p4a, kernel_name=p_gqa.name).ok
    assert not verify_ml_strict(p_gqa, km_p4a, code_p4a.replace("<= (_gq_h)", ">= (_gq_h)", 1), kernel_name=p_gqa.name).ok

    p_bwd = parse_bean_source("""
bean bf16_bwd_dq(Q: bf16[N, D], K: bf16[M, D], V: bf16[M, D], dO: bf16[N, D], lse: f32[N], delta: f32[N]) -> (dQ: f32[N, D]) {
  par q in 0..N {
    let acc = tile_fold kv in 0..M using SumVec(D) {
      let s = contract(Q[q, :], K[kv, :]^T) * 0.125
      let p = exp(s - lse[q])
      let dp = contract(dO[q, :], V[kv, :]^T)
      let ds = p * (dp - delta[q]) * 0.125
      K[kv, :] * ds
    }
    par d in 0..D { dQ[q, d] := acc[d] }
  }
}
""")
    km_p4b, code_p4b = _compile_opts(p_bwd, "cuda", {
        "p0.tile_q": 32, "f0.mma_mode": "tc_mma", "f0.smem_prec": "native", "f0.pipe_stages": 2,
    })
    assert verify_ml_strict(p_bwd, km_p4b, code_p4b, kernel_name=p_bwd.name).ok
    assert not verify_ml_strict(p_bwd, km_p4b, code_p4b.replace("0.125f", "0.25f", 1), kernel_name=p_bwd.name).ok
    print("  [B5 PASS] Split-K, smem_vec, Pattern-2 TC FLCE & Pattern-4 dual-TC Attention (OnlineSoftmax/SumVec) strict_v1 + adversarial checks PASSED")


def main() -> int:
    from bean_lean_runner import map_parallel
    # All 11 suites are pure CPU/Lean with independent temporary files; run in parallel!
    suites = [
        test_suite_1_lean_axiom_audit,
        test_suite_2_positive_flagship_ml,
        test_suite_3_positive_algorithmic_gbean,
        test_suite_4_adversarial_mutations,
        test_suite_5_opt_in_cli_and_compat,
        test_suite_6_v03_loop_stride_and_control_flow_mutations,
        test_suite_7_v03_gbean_v2_letexpr_alg_opt_and_exec_sim,
        test_suite_8_v03_abi_precision_reduction_and_sched_compat,
        test_suite_9_v03_exact_floats_tc_mma_and_boundary_audit,
        test_suite_10_v03_multiwarp_tc_async_and_search_space,
        test_suite_11_v03_release_blockers_1_through_5,
    ]
    map_parallel(lambda fn: fn(), suites)
    print("\nALL 11 FORMAL VERIFICATION & ADVERSARIAL MUTATION SUITES PASSED (0 sorry, standard axioms only)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
