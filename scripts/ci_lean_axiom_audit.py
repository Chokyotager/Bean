#!/usr/bin/env python3
"""CI Lean 4 Zero-Sorry, Zero-Native-Decide & Axiom Audit Gate.

1. Scans every `.lean` source file in `lean/Bean/` (comment-stripped) to guarantee
   zero `sorry`, zero `native_decide`, and zero custom `axiom` declarations.
2. Runs Lean 4 `#print axioms` on every core soundness theorem across all verified
   modules and fails closed if any theorem depends on axioms outside
   `{propext, Classical.choice, Quot.sound}`.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = ROOT / "lean"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

AUDITED_THEOREMS = [
    "Bean.Verified.end_to_end_ml_sound",
    "Bean.Verified.end_to_end_ml_opt_sound",
    "Bean.Verified.end_to_end_ml_exec_sound",
    "Bean.Verified.end_to_end_ml_skip_sound",
    "Bean.Verified.end_to_end_v2_ml_sound",
    "Bean.Verified.end_to_end_alg_sound",
    "Bean.Verified.end_to_end_alg_src_sound",
    "Bean.Verified.end_to_end_alg_opt_sound",
    "Bean.Verified.end_to_end_alg_exec_sound",
    "Bean.Verified.end_to_end_v2_alg_sound",
    "Bean.Verified.validateMLKIR_sound",
    "Bean.Verified.validateMLOptEquiv_sound",
    "Bean.Verified.validateTargetModule_sound",
    "Bean.Verified.validateTargetDirectExec_sound",
    "Bean.Verified.validateMLDirectKIR_exec_sound",
    "Bean.Verified.validateAlgDirectKIR_exec_sound",
    "Bean.Verified.validateV2MLDecode_sound",
    "Bean.Verified.validateV2AlgDecode_sound",
    "Bean.Verified.VJP.validateVJPObligations_sound",
    "Bean.Verified.VJP.validateVJPCertificate_sound",
    "Bean.Verified.koggeStone_eq_seqScan",
    "Bean.Verified.blelloch_eq_seqScan",
    "Bean.Verified.radixSort_sorted_and_stable",
    "Bean.Verified.MegaSound.validateMegaEndToEnd_sound",
    "Bean.Verified.MegaSound.validateSymbolicMegaEndToEnd_sound",
    "Bean.Verified.MegaSound.envelope_sound",
    "Bean.Verified.MegaSound.listNodup_iff_nodup",
    "Bean.Verified.MegaSound.sym_epoch_strict_mono",
    "Bean.Verified.MegaSound.sym_deadlock_free",
    "Bean.Verified.MegaSound.sym_stages_grid_and_guards_sound",
    "Bean.Verified.MegaSound.sym_all_cross_cta_sync_emitted",
    "Bean.Verified.MegaSound.sym_footprints_sound",
    "Bean.Verified.MegaSound.sym_smem_handoff_sound",
    "Bean.Verified.MegaSound.sym_ready_queue_nodup_and_reciprocal",
    "Bean.Verified.MegaSound.rq_invariant_exact_indegree",
    "Bean.Verified.MegaSound.rq_unique_execution",
    "Bean.Verified.MegaSound.rq_dependency_ordering",
    "Bean.Verified.MegaSound.rq_operational_progress",
    "Bean.Verified.MegaSound.rq_finite_completion",
    "Bean.Verified.MegaSound.sym_ready_queue_deadlock_free_and_complete",
    "Bean.Verified.MegaSound.sym_mutable_buffers_sound",
    "Bean.Verified.MegaSound.sym_param_table_loops_sound",
    "Bean.Verified.NextGenHW.hopper_ring_pipeline_sound",
    "Bean.Verified.NextGenHW.hopper_warp_spec_roles_disjoint",
    "Bean.Verified.NextGenHW.fp4_block_scale_k64_contract",
    "Bean.Verified.NextGenHW.blackwell_isa_disjoint",
    "Bean.Verified.NextGenHW.tma_pipeline_race_free",
    "Bean.Verified.MultiGPU.multiGpu_collective_matching",
    "Bean.Verified.MultiGPU.multiGpu_no_cross_device_race",
    "Bean.Verified.MultiGPU.multiGpu_deadlock_free",
    "Bean.Verified.MultiGPU.tp_mlp_2gpu_valid",
    # Bean v0.4 P2-13 Lean 4 strict_v1 extension theorems (28 theorems)
    "Bean.Verified.regPack_lane_bijection",
    "Bean.Verified.regPack_store_bounds_and_coverage",
    "Bean.Verified.validateRegPackEpilogue_sound",
    "Bean.Verified.validateRegPackKIR_sound",
    "Bean.Verified.validateTargetRegPackEpilogue_sound",
    "Bean.Verified.fp8_format_e4m3fn_spec",
    "Bean.Verified.fp8_format_e5m2_spec",
    "Bean.Verified.fp8_block_scale_cover",
    "Bean.Verified.validateFP8Contract_sound",
    "Bean.Verified.validateTargetFP8Contract_sound",
    "Bean.Verified.validateP4BwdMultiOutput_sound",
    "Bean.Verified.validateTargetP4BwdMultiOutput_sound",
    "Bean.Verified.validateGeneralContractLayout_sound",
    "Bean.Verified.smemTranspose_bijective",
    "Bean.Verified.xorSwizzle_involutive",
    "Bean.Verified.xorSwizzle_bijective_on_pow2",
    "Bean.Verified.generalContract_axis_swap_distinct",
    "Bean.Verified.MegaSound.splitK_general_partition_sound",
    "Bean.Verified.MegaSound.splitK_divisible_partition_sound",
    "Bean.Verified.MegaSound.splitK_ascending_fold_deterministic",
    "Bean.Verified.MegaSound.splitK_post_epilogue_neq_pre_epilogue",
    "Bean.Verified.MegaSound.validateSplitKPair_sound",
    "Bean.Verified.MegaSound.twoPhase_skipped_tile_zero_active",
    "Bean.Verified.MegaSound.twoPhase_interior_tile_all_active",
    "Bean.Verified.MegaSound.validateTwoPhasePlan_sound",
    "Bean.Verified.MegaSound.pairBias_stride_bounds_and_equiv",
    "Bean.Verified.MegaSound.compact2D_pack_unpack_bijection",
    "Bean.Verified.MegaSound.validateCompact2DHandoff_sound",
    # Bean v0.5 P4-12a CuTeLayout formalization theorems (11 theorems)
    "Bean.Verified.CuTeLayout.idx2crd_in_bounds",
    "Bean.Verified.CuTeLayout.crd2idx_lt_cosize",
    "Bean.Verified.CuTeLayout.evalLinearIdx_lt_cosize",
    "Bean.Verified.CuTeLayout.rowMajor_eval_id",
    "Bean.Verified.CuTeLayout.rowMajor_injective",
    "Bean.Verified.CuTeLayout.colMajor2D_injective",
    "Bean.Verified.CuTeLayout.rowMajor2D_injective",
    "Bean.Verified.CuTeLayout.coalesceAdj_equiv",
    "Bean.Verified.CuTeLayout.tiled2D_non_overlapping",
    "Bean.Verified.CuTeLayout.checkLayoutSafe_sound",
    "Bean.Verified.CuTeLayout.checkLayoutSafe2DInjective_sound",
    # Bean v0.5 P4-12b CertifiedOpt v2 + Top-k + MegaOpt exact 1.00x theorems (9 theorems)
    "Bean.Verified.CertifiedOpt.tightBox_sound",
    "Bean.Verified.CertifiedOpt.verifyCert_sound",
    "Bean.Verified.CertifiedOpt.verifyTopKTree_sound",
    "Bean.Verified.CertifiedOpt.verifyTopKCert_sound",
    "Bean.Verified.MegaOpt.megaLowerBound_sound",
    "Bean.Verified.MegaOpt.megaLowerBoundWithMinSegs_sound",
    "Bean.Verified.MegaOpt.partialInfeasible_sound",
    "Bean.Verified.MegaOpt.verifyMegaTree_sound",
    "Bean.Verified.MegaOpt.verifyMegaCert_sound",
    # Bean v0.5 `.cbean` Operator Capsule theorems (15 theorems)
    "Bean.Verified.CBean.execTileControl_terminates_bounded",
    "Bean.Verified.CBean.execTileControl_peakSmem_le_bound",
    "Bean.Verified.CBean.checkTileSmemSafe_sound",
    "Bean.Verified.CBean.bfe32_lt_pow2",
    "Bean.Verified.CBean.bfi32_lt_pow32",
    "Bean.Verified.CBean.bfi32_extract_roundtrip",
    "Bean.Verified.CBean.fshl32_lt_pow32",
    "Bean.Verified.CBean.fshr32_lt_pow32",
    "Bean.Verified.CBean.popc32_le_32",
    "Bean.Verified.CBean.warpLutIdx_lt_32",
    "Bean.Verified.CBean.checkMutSlotsSafe_sound",
    "Bean.Verified.CBean.checkDagAcyclic_sound",
    "Bean.Verified.CBean.checkStageSafe_sound",
    "Bean.Verified.CBean.checkDagSafe_sound",
    "Bean.Verified.CBean.checkCapsuleSafe_sound",
    # Bean v0.5.2 CTA tile skip, sub-K slice, K-tile mask & 2:4 sparse contraction theorems (17 theorems)
    "Bean.Verified.ctaTileSkip_sound",
    "Bean.Verified.ctaTileAllActive_sound",
    "Bean.Verified.checkTileAllInactive_sound",
    "Bean.Verified.checkAffineTileInactive_sound",
    "Bean.Verified.subKSliceSkip_sound",
    "Bean.Verified.kTileMaskSkip_sound",
    "Bean.Verified.Sparse24.sp24DecodeIdx0_lt_4",
    "Bean.Verified.Sparse24.sp24DecodeIdx1_lt_4",
    "Bean.Verified.Sparse24.sp24DenseIdx0_lt_K",
    "Bean.Verified.Sparse24.sp24DenseIdx1_lt_K",
    "Bean.Verified.Sparse24.sp24WordIdx_lt_metaWords",
    "Bean.Verified.Sparse24.sp24NzIdx0_lt_halfK",
    "Bean.Verified.Sparse24.sp24NzIdx1_lt_halfK",
    "Bean.Verified.Sparse24.sp24NzIdx_lt_halfK",
    "Bean.Verified.Sparse24.sp24MetaPairValid_strict_lt",
    "Bean.Verified.Sparse24.sp24_group_dot_eq_dense_masked",
    "Bean.Verified.Sparse24.sp24_dot_eq_dense_masked",
    # Bean P2 Cross-program semantic equivalence certification theorems (13 theorems)
    "Bean.Verified.EquivCert.checkRootValRule_sound",
    "Bean.Verified.EquivCert.checkRootBoolRule_sound",
    "Bean.Verified.EquivCert.checkRuleAtPath_sound",
    "Bean.Verified.EquivCert.checkRewriteChain_sound",
    "Bean.Verified.EquivCert.reduction_scale_pullout_sound",
    "Bean.Verified.EquivCert.reduction_sum_split_sound",
    "Bean.Verified.EquivCert.addrFreeOfCoord_sound",
    "Bean.Verified.EquivCert.validateMLHop_rewrite_sound",
    "Bean.Verified.EquivCert.validateMLHop_sound",
    "Bean.Verified.EquivCert.checkMLHopChain_rewrite_sound",
    "Bean.Verified.EquivCert.checkMLHopChain_sound",
    "Bean.Verified.EquivCert.validateMLEquivCert_sound",
    "Bean.Verified.EquivCert.validateAlgEquivCert_sound",
    # Bean v0.6 Part 1 First-class computational sparsity theorems (10 theorems)
    "Bean.Verified.SparseComp.sparseSum_eq_denseMaskedSum",
    "Bean.Verified.SparseComp.sparseWork_eq_activeCount",
    "Bean.Verified.SparseComp.sparseWork_le_denseWork",
    "Bean.Verified.SparseComp.sparseWork_lt_denseWork_of_inactive",
    "Bean.Verified.SparseComp.sparseSum_empty",
    "Bean.Verified.SparseComp.compactIndices_length",
    "Bean.Verified.SparseComp.compactIndices_sum_eq",
    "Bean.Verified.SparseComp.checkIndicesInBounds_sound",
    "Bean.Verified.SparseComp.scatterAddAt_unique",
    "Bean.Verified.SparseComp.hierWork_le_coarse_scaled",
    "Bean.Verified.SparseComp.boundedEarlyExit_steps_le_fuel",
    "Bean.Verified.SparseComp.expertRouting_conservation",
    "Bean.Verified.SparseComp.sparseBwd_skipped_grad_zero",
    # Bean v0.6 Part 2 Stochastic computation & estimator contract theorems (10 theorems)
    "Bean.Verified.Stochastic.checkValidDist_sound",
    "Bean.Verified.Stochastic.checkSupportCovers_sound",
    "Bean.Verified.Stochastic.checkStreamsIndependent_sound",
    "Bean.Verified.Stochastic.importanceSampling_unbiased",
    "Bean.Verified.Stochastic.multiSampleAvg_unbiased",
    "Bean.Verified.Stochastic.horvitzThompson_unbiased",
    "Bean.Verified.Stochastic.stratified_unbiased",
    "Bean.Verified.Stochastic.controlVariate_unbiased",
    "Bean.Verified.Stochastic.antithetic_unbiased",
    "Bean.Verified.Stochastic.claimedWeighted_unbiased",
    "Bean.Verified.Stochastic.validateSparseEstimatorCert_sound",
    # Bean v0.6 Part 3 Evolvable numerical representation & packing theorems (7 theorems)
    "Bean.Verified.NumRepr.packedWordCount_covers",
    "Bean.Verified.NumRepr.extractBits_packSlots",
    "Bean.Verified.NumRepr.packSlots_unpack_roundtrip",
    "Bean.Verified.NumRepr.checkStorageLayout_sound",
    "Bean.Verified.NumRepr.affineDirectDot_eq_decoded",
    "Bean.Verified.NumRepr.mulSignLog_sound",
    "Bean.Verified.NumRepr.residualOutlierDot_sound",
    # Bean v0.6 Part 4 Symbolic computational cost algebra & dominance theorems (9 theorems, 100% fuel-free!)
    "Bean.Verified.CostAlgebra.evalPoly_toPoly",
    "Bean.Verified.CostAlgebra.polyLe_sound",
    "Bean.Verified.CostAlgebra.polyStrictLt_sound",
    "Bean.Verified.CostAlgebra.checkCostLe_sound",
    "Bean.Verified.CostAlgebra.checkCostStrictLt_sound",
    "Bean.Verified.CostAlgebra.evalSymCost_monoidCombineCost",
    "Bean.Verified.CostAlgebra.evalSymCost_srcMLExprOpCost_eq_concrete",
    "Bean.Verified.CostAlgebra.evalSymCost_srcMLOpCost_eq_concrete",
    "Bean.Verified.CostAlgebra.validateEquivCostReduction_sound",
    "Bean.Verified.CostAlgebra.amortized_prep_mono",
    # Bean v0.6 Expansion Part 2 Numerical approximation contract & interval theorems (8 theorems)
    "Bean.Verified.ApproxCert.ivAdd_sound",
    "Bean.Verified.ApproxCert.ivSub_sound",
    "Bean.Verified.ApproxCert.ivMul_sound",
    "Bean.Verified.ApproxCert.evalPolyIv_sound",
    "Bean.Verified.ApproxCert.evalPolyQ_polySubCoeffs",
    "Bean.Verified.ApproxCert.checkSubdividedPolyDiffBound_sound",
    "Bean.Verified.ApproxCert.validateApproxCert_sound",
    "Bean.Verified.ApproxCert.compose_lipschitz_error_sound",
    # Bean v0.6 Expansion Part 3 Generalised computational lifetimes & reuse theorems (7 theorems)
    "Bean.Verified.Lifetime.scopeOutlives_refl",
    "Bean.Verified.Lifetime.scopeOutlives_trans",
    "Bean.Verified.Lifetime.checkLifetimeGraph_sound",
    "Bean.Verified.Lifetime.checkHoistLegal_sound",
    "Bean.Verified.Lifetime.hoist_invariant_sound",
    "Bean.Verified.Lifetime.cache_invalidation_sound",
    "Bean.Verified.Lifetime.incremental_fold_equiv",
    "Bean.Verified.Lifetime.lifetime_amortized_cost_lt",
    # Bean v0.7 M6 Reflection, Abstraction, N-D Tensor, StateScan & Higher-Order AD theorems (24 theorems)
    "Bean.Verified.AbstractCore.foldl_combine_shift",
    "Bean.Verified.AbstractCore.foldl_append_eq_combine",
    "Bean.Verified.AbstractCore.closure_specialize_sound",
    "Bean.Verified.AbstractCore.compose_assoc",
    "Bean.Verified.AbstractCore.option_match_some",
    "Bean.Verified.AbstractCore.option_match_none",
    "Bean.Verified.TensorND.linearIdx2D_lt_numel",
    "Bean.Verified.TensorND.linearIdx4D_lt_numel",
    "Bean.Verified.TensorND.transpose2D_involutive",
    "Bean.Verified.TensorND.gather_scatterAdd_adjoint",
    "Bean.Verified.TensorND.hasNoDuplicates_cons_not_mem",
    "Bean.Verified.StateScan.linearRec_id_left",
    "Bean.Verified.StateScan.linearRec_id_right",
    "Bean.Verified.StateScan.linearRec_assoc",
    "Bean.Verified.StateScan.linearRec_apply_compose",
    "Bean.Verified.StateScan.linearRec_parallel_eq_sequential",
    "Bean.Verified.StateScan.segCompose_assoc",
    "Bean.Verified.StateScan.forLoop_preserves_inv",
    "Bean.Verified.HigherOrderAD.dual_add_comm",
    "Bean.Verified.HigherOrderAD.dual_mul_comm",
    "Bean.Verified.HigherOrderAD.dual_mul_assoc",
    "Bean.Verified.HigherOrderAD.dual_cube_tangent",
    "Bean.Verified.HigherOrderAD.hd_sq_hessian",
    "Bean.Verified.HigherOrderAD.joinProv_exact_iff",
    "Bean.Verified.HigherOrderAD.surrogate_never_exact_left",
    "Bean.Verified.HigherOrderAD.ste_never_exact_left",
    "Bean.Verified.HigherOrderAD.surrogate_never_exact_right",
    "Bean.Verified.ReflectHygiene.wellStaged_ct_no_rt_var",
    "Bean.Verified.ReflectHygiene.hygienic_let_no_capture",
    "Bean.Verified.ReflectHygiene.boundedRewrite_idempotent_fixed",
]


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.S)
    return re.sub(r"--[^\n]*", "", no_block)


def audit_source_hygiene() -> int:
    lean_files = sorted((LEAN_DIR / "Bean").rglob("*.lean"))
    if len(lean_files) < 18:
        raise RuntimeError(f"Expected >= 18 Lean files under lean/Bean/, found {len(lean_files)}")
    for lf in lean_files:
        clean = strip_lean_comments(lf.read_text(encoding="utf-8"))
        if re.search(r"\bsorry\b", clean):
            raise RuntimeError(f"Forbidden `sorry` found in {lf.relative_to(ROOT)}")
        if re.search(r"\bnative_decide\b", clean):
            raise RuntimeError(f"Forbidden `native_decide` found in {lf.relative_to(ROOT)}")
        if re.search(r"^\s*axiom\s+", clean, flags=re.M):
            raise RuntimeError(f"Forbidden custom `axiom` found in {lf.relative_to(ROOT)}")
    return len(lean_files)


def audit_theorem_axioms() -> None:
    lines = [
        "import Bean.Verified",
        "import Bean.Verified.MegaSound",
        "import Bean.Verified.NextGenHW",
        "import Bean.Verified.MultiGPU",
    ]
    for thm in AUDITED_THEOREMS:
        lines.append(f"#print axioms {thm}")
    script = "\n".join(lines) + "\n"

    pr = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        cwd=str(LEAN_DIR),
        input=script,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if pr.returncode != 0:
        raise RuntimeError(
            f"Lean axiom audit failed (exit {pr.returncode}):\n{pr.stderr}\n{pr.stdout}"
        )

    out = pr.stdout
    for thm in AUDITED_THEOREMS:
        m_dep = re.search(rf"'{re.escape(thm)}'\s+depends on axioms:\s*\[([^\]]*)\]", out)
        m_none = re.search(rf"'{re.escape(thm)}'\s+does not depend on any axioms", out)
        if m_none:
            continue
        if not m_dep:
            raise RuntimeError(f"Could not find `#print axioms` output for {thm!r}:\n{out}")
        axioms = {a.strip() for a in m_dep.group(1).split(",") if a.strip()}
        bad = axioms - ALLOWED_AXIOMS
        if bad:
            raise RuntimeError(f"Theorem {thm} depends on disallowed axioms: {sorted(bad)}")


def main() -> int:
    n_files = audit_source_hygiene()
    print(f"[PASS] Source hygiene: {n_files} Lean files — 0 sorry, 0 native_decide, 0 custom axioms.")
    audit_theorem_axioms()
    print(f"[PASS] Axiom audit: {len(AUDITED_THEOREMS)}/{len(AUDITED_THEOREMS)} core theorems depend only on {sorted(ALLOWED_AXIOMS)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
