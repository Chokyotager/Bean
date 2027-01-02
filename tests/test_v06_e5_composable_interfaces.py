"""Tests for Bean v0.6 Expansion Part 5: Composable Algorithm & Schedule Transformation Interfaces."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import bean_approx as ap
import bean_compose as comp
import bean_equiv as eq
import bean_numrepr as nr
import bean_transform as tr


DOT_PROG = """
bean dot_v1(A: f32[M, K], B: f32[K]) -> (Y: f32[M]) {
  par i in 0..M {
    let s = tile_fold k in 0..K using Sum { A[i, k] * B[k] }
    Y[i] := s
  }
}
"""

DOT_PROG_TRANSFORMED = """
bean dot_v2(A: f32[M, K], B: f32[K], C: f32[M]) -> (Y: f32[M]) {
  par row in 0..M {
    let s = tile_fold kk in 0..K using Sum { (A[row, kk] * B[kk]) }
    Y[row] := s + C[row]
  }
}
"""

ELEMWISE_PROG = """
bean elemwise_only(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := A[i] + B[i]
  }
}
"""


def test_unified_artifact_orthogonal_composition_and_enumeration():
    spec3 = nr.make_3bit_affine_spec(group_size=16)
    exp_spec, _ = ap.make_exp_poly_approx(lean_certify=False)
    art = (
        comp.ComputationalArtifact.from_source(DOT_PROG, target="cuda")
        .with_numrepr(spec3)
        .with_approx_contract(exp_spec.contract)
        .with_layout({"A": "row_major", "B": "contiguous"})
        .with_sparsity({"block_skip": True, "block_size": 16})
    )
    dims = comp.enumerate_schedule_dimensions(art)
    assert len(dims) >= 4
    keys = {d.key for d in dims}
    assert any(k.endswith(".block_size") for k in keys)
    assert all(d.conditional_valid for d in dims)
    assert all(d.hardware_requirement for d in dims)


def test_schedule_extraction_deterministic_mutation_and_transplantation_with_repair():
    art1 = comp.ComputationalArtifact.from_source(DOT_PROG, target="cuda")
    # Customize schedule deterministically
    art1_mut, info1 = comp.mutate_schedule_deterministic(art1, seed=7, n_knobs=2)
    art1_mut_again, info2 = comp.mutate_schedule_deterministic(art1, seed=7, n_knobs=2)
    assert art1_mut.schedule == art1_mut_again.schedule
    assert info1 == info2
    assert art1_mut.schedule != art1.schedule

    # Transplant schedule from dot_v1 -> dot_v2 (compatible structure!)
    art2, rep2 = comp.transplant_schedule(art1_mut, DOT_PROG_TRANSFORMED, target="cuda")
    assert rep2.dropped_count == 0
    assert rep2.compatible_fraction == 1.0
    assert art2.schedule == art1_mut.schedule

    # Transplant with an illegal out-of-range value -> automatic repair logs `repaired_clamped`!
    ext = comp.extract_schedule(art1_mut)
    bad_exact = dict(ext.exact_knobs)
    blk_key = next(k for k in bad_exact if k.endswith(".block_size"))
    bad_exact[blk_key] = 999  # not in [64, 128, 256, 512]
    bad_ext = comp.ExtractedSchedule(
        target=ext.target,
        exact_knobs=bad_exact,
        semantic_knobs=ext.semantic_knobs,
        source_program_name=ext.source_program_name,
    )
    repaired_art, rep_fix = comp.transplant_schedule(bad_ext, DOT_PROG_TRANSFORMED, target="cuda", allow_repair=True)
    assert rep_fix.repaired_count == 1
    assert repaired_art.schedule[blk_key] == 512  # clamped to nearest legal value!
    assert any(d.status == "repaired_clamped" for d in rep_fix.diagnostics)

    # Transplant dot_v1 (has tile_fold reduction knobs) -> elemwise_only (NO reduction!)
    # Structured incompatibility diagnostics MUST report dropped reduction knobs!
    _art_el, rep_el = comp.transplant_schedule(art1_mut, ELEMWISE_PROG, target="cuda")
    assert rep_el.dropped_count >= 1
    assert not rep_el.fully_compatible
    assert any(d.status == "dropped_incompatible" for d in rep_el.diagnostics)


def test_multi_schedule_compilation_and_comparable_program_budgets():
    art = comp.ComputationalArtifact.from_source(DOT_PROG, target="cuda")
    s1 = dict(art.schedule)
    s2, _ = comp.mutate_schedule_deterministic(art, seed=11, n_knobs=1)
    s3, _ = comp.mutate_schedule_deterministic(art, seed=29, n_knobs=2)

    variants = comp.compile_multi_schedule(art, [s1, s2.schedule, s3.schedule], target="cuda")
    assert len(variants) == 3
    assert all(v.lowered_ok and v.backend_source for v in variants)
    # All variants share ONE math_sha256, while distinct schedules have distinct schedule_sha256!
    assert len({v.math_sha256 for v in variants}) == 1
    assert len({v.schedule_sha256 for v in variants}) >= 2

    # Comparable schedule budget across two distinct algebraic forms (via bean_transform!)
    p_ref = """
bean factored(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := A[i] * (B[i] + C[i])
  }
}
"""
    tfs = tr.enumerate_transformations(p_ref, tr.TransformContract(arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC))
    exp_tf = next(t for t in tfs if t.kind == "left_expand")
    p_exp = tr.apply_transformation(p_ref, exp_tf).bean_source
    p_exp = p_exp.replace("bean factored(", "bean expanded(")

    budget_res = comp.compile_programs_under_schedule_budget(
        [p_ref, p_exp], target="cuda", schedules_per_program=3, seed=5
    )
    assert len(budget_res) == 2
    for pname, vlist in budget_res.items():
        assert len(vlist) >= 2
        assert all(v.lowered_ok for v in vlist)
    # The two mathematical programs have DISTINCT math_sha256!
    math_ids = [vlist[0].math_sha256 for vlist in budget_res.values()]
    assert math_ids[0] != math_ids[1]


class TestV06E5ComposableInterfaces(unittest.TestCase):
    def test_artifact_and_enum(self):
        test_unified_artifact_orthogonal_composition_and_enumeration()

    def test_transplant_and_repair(self):
        test_schedule_extraction_deterministic_mutation_and_transplantation_with_repair()

    def test_multi_schedule_and_budgets(self):
        test_multi_schedule_compilation_and_comparable_program_budgets()


if __name__ == "__main__":
    unittest.main()
