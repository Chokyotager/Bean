"""Tests for Bean v0.6 Expansion Part 4: Genome Introspection, Neutrality and Identity."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import bean_ast as ast
import bean_cbean as cbean
import bean_gbean as gbean
import bean_gbean_v2 as gv2
import bean_introspect as intro


def _make_sample_gbean_v2() -> gbean.GBeanFile:
    src = """
bean axpy(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := (A[i] * 2.0) + B[i]
  }
}
"""
    prog = ast.parse_bean_source(src)
    enc = gv2.encode_bean_to_gbean_v2(prog)
    return gbean.GBeanFile(
        name=prog.name,
        inputs=prog.inputs,
        outputs=prog.outputs,
        genes=list(enc["genes"]),
        schedules=dict(enc.get("schedules") or {}),
        states=[],
        oracles=[],
        version=2,
        isa_dict=enc.get("isa_dict"),
        const_pool=list(enc.get("const_pool") or []),
        int_const_pool=list(enc.get("int_const_pool") or []),
        reg_banks=enc.get("reg_banks"),
        assumptions=[],
    )


def test_alpha_canonical_ast_and_no_conflation_with_formal_equiv():
    src1 = """
bean k1(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    let tmp = A[i] + 0.0
    Y[i] := tmp * B[i]
  }
}
"""
    src2 = """
bean k2(P: f32[N], Q: f32[N]) -> (Z: f32[N]) {
  par idx in 0..N {
    let renamed = P[idx] + 0.0
    Z[idx] := renamed * Q[idx]
  }
}
"""
    r1 = intro.introspect_bean(src1, target="cpu")
    r2 = intro.introspect_bean(src2, target="cpu")
    # Different raw source, IDENTICAL alpha-canonical AST & dataflow graph!
    assert r1.identities.raw_genome_sha256 != r2.identities.raw_genome_sha256
    assert r1.identities.canonical_ast_sha256 == r2.identities.canonical_ast_sha256
    assert r1.identities.dataflow_graph_sha256 == r2.identities.dataflow_graph_sha256
    # Redundant `add_zero` statically detected
    assert "add_zero" in r1.redundant_ops
    # Hash equality MUST NOT populate `certified_equiv_class_id`!
    assert r1.identities.certified_equiv_class_id is None
    diff = intro.diff_genotype_phenotype(r1, r2)
    assert diff.canonical_ast_equal and diff.dataflow_equal
    assert not diff.formally_certified_equiv


def test_gbean_neutral_mutations_dead_genes_and_population_dedup():
    base_gf = _make_sample_gbean_v2()
    # Append 2 trailing dead/intron genes + 1 unused constant pool entry
    padded_genes = list(base_gf.genes) + [0x11111111, 0x22222222]
    padded_pool = list(base_gf.const_pool or []) + [777.0]
    gf_pad = gbean.GBeanFile(
        name=base_gf.name,
        inputs=base_gf.inputs,
        outputs=base_gf.outputs,
        genes=padded_genes,
        schedules=dict(base_gf.schedules),
        states=[],
        oracles=[],
        version=2,
        isa_dict=base_gf.isa_dict,
        const_pool=padded_pool,
        int_const_pool=list(base_gf.int_const_pool or []),
        reg_banks=base_gf.reg_banks,
        assumptions=[],
    )
    rep0 = intro.introspect_gbean(gf_pad, target="cpu")
    assert rep0.total_genes == len(padded_genes)
    # Trailing unused const pool entry MUST be detected as unused!
    assert (len(padded_pool) - 1) in rep0.unused_const_pool_indices

    # Build a population of 8 neutral variants (changing unused const-pool entry / dead words / comments)
    dedup = intro.ExecutableDeduplicator()
    compiled_calls = 0

    def fake_compile_and_bench(rep):
        nonlocal compiled_calls
        compiled_calls += 1
        return {"exec": rep.identities.compiled_exec_sha256}

    rng = random.Random(123)
    for k in range(8):
        cp = list(padded_pool)
        cp[-1] = 100.0 + k * 13.7  # mutates raw bytes of unused constant pool!
        gf_k = gbean.GBeanFile(
            name=gf_pad.name,
            inputs=gf_pad.inputs,
            outputs=gf_pad.outputs,
            genes=list(padded_genes),
            schedules=dict(gf_pad.schedules),
            states=[],
            oracles=[],
            version=2,
            isa_dict=gf_pad.isa_dict,
            const_pool=cp,
            int_const_pool=list(gf_pad.int_const_pool or []),
            reg_banks=gf_pad.reg_banks,
            assumptions=[],
        )
        rk = intro.introspect_gbean(gf_k, target="cpu")
        if k > 0:
            d = intro.diff_genotype_phenotype(rep0, rk)
            assert not d.genotype_equal
            assert d.canonical_ast_equal and d.executable_equal
            assert d.classification == intro.MutationNeutralityClass.AST_EQUIV_EXEC_IDENTICAL
        _, _hit = dedup.register_and_eval(rk, fake_compile_and_bench)

    m = dedup.metrics()
    assert m.total_individuals == 8
    assert m.unique_genotypes == 8, "Neutral genotype diversity MUST be preserved!"
    assert m.unique_executables == 1, "All 8 neutral variants map to 1 executable!"
    assert m.compilations_executed == 1
    assert m.compilations_saved == 7
    assert compiled_calls == 1


def test_cbean_population_introspection_and_neutral_dedup():
    gf = _make_sample_gbean_v2()
    gf_pad = gbean.GBeanFile(
        name=gf.name,
        inputs=gf.inputs,
        outputs=gf.outputs,
        genes=list(gf.genes),
        schedules=dict(gf.schedules),
        states=[],
        oracles=[],
        version=2,
        isa_dict=gf.isa_dict,
        const_pool=list(gf.const_pool or []) + [999.0],
        int_const_pool=list(gf.int_const_pool or []),
        reg_banks=gf.reg_banks,
        assumptions=[],
    )
    cap_variants = []
    for k in range(5):
        cp = list(gf_pad.const_pool or [])
        cp[-1] = 500.0 + k * 7.5
        gf_k = gbean.GBeanFile(
            name=gf_pad.name,
            inputs=gf_pad.inputs,
            outputs=gf_pad.outputs,
            genes=list(gf_pad.genes),
            schedules=dict(gf_pad.schedules),
            states=[],
            oracles=[],
            version=2,
            isa_dict=gf_pad.isa_dict,
            const_pool=cp,
            int_const_pool=list(gf_pad.int_const_pool or []),
            reg_banks=gf_pad.reg_banks,
            assumptions=[],
        )
        stage = cbean.CapsuleStage(
            stage_id="s0",
            kind="gbean_v2",
            inputs={p.name: p.name for p in gf_k.inputs},
            outputs={p.name: p.name for p in gf_k.outputs},
            gbean_v2=gf_k,
        )
        cap = cbean.CBeanCapsule(
            name="demo_capsule",
            io_sig=cbean.CapsuleIOSig(inputs=gf_k.inputs, outputs=gf_k.outputs),
            state_sig=[],
            fwd_dag=cbean.CapsuleDagSpec(name="fwd", stages=[stage]),
        )
        cap_variants.append(cap)

    dedup = intro.ExecutableDeduplicator()
    for cap in cap_variants:
        rep = intro.introspect_cbean(cap, target="cpu")
        assert rep.artifact_kind == "cbean"
        assert rep.structural_complexity["stages"] == 1
        dedup.register_and_eval(rep, lambda r: r.identities.compiled_exec_sha256)

    m = dedup.metrics()
    assert m.unique_genotypes == 5
    assert m.unique_executables == 1
    assert m.compilations_saved == 4


class TestV06E4Introspection(unittest.TestCase):
    def test_alpha_and_no_conflation(self):
        test_alpha_canonical_ast_and_no_conflation_with_formal_equiv()

    def test_gbean_neutral_dedup(self):
        test_gbean_neutral_mutations_dead_genes_and_population_dedup()

    def test_cbean_neutral_dedup(self):
        test_cbean_population_introspection_and_neutral_dedup()


if __name__ == "__main__":
    unittest.main()
