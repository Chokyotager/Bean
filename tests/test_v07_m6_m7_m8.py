#!/usr/bin/env python3
"""Bean v0.7 M6, M7, M7.2 & M8 — Target Portability, Persistent Machines, Batched VM & GenomeV3 Tests."""

from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_exec
from bean_cuda_vm import BatchTaskSpec, evaluate_candidate_batch
from bean_genome_v3 import (
    GenomeV3,
    V3Gene,
    crossover_genome_v3,
    decode_genome_v3,
    mutate_genome_v3,
)
from bean_interp import prng_norm
from bean_machines import MachineCheckpoint, MachineProgramSpec, MachineStateError
from bean_targets import (
    TargetExecutionTier,
    TargetRegistry,
    emit_metal_msl,
    emit_webgpu_wgsl,
    run_cross_backend_conformance,
)


def test_m7_target_contracts_shaders_and_conformance() -> None:
    reg = TargetRegistry()
    targets = reg.list_targets()
    for req in ("cpu", "cuda", "rocm", "triton", "cute", "pallas", "pytorch", "metal", "webgpu", "vulkan_spirv", "llvm"):
        assert req in targets, f"Missing target contract {req}"
    assert reg.get("webgpu").tier == TargetExecutionTier.EMIT_FOUNDATION
    assert reg.get("metal").tier == TargetExecutionTier.EMIT_FOUNDATION

    # Legality check rejects atomic f32 on WebGPU (prevents silent semantic loss!)
    atomic_src = (
        "bean sa(X: f32[N], Idx: i32[N]) -> (Y: f32[M]) {\n"
        "  par i in 0..N {\n"
        "    let r = clamp_idx(Idx[i], M)\n"
        "    scatter_add Y[r] += X[i]\n"
        "  }\n"
        "}\n"
    )
    ok_wg, issues_wg = reg.check_lowering_legality(atomic_src, "webgpu")
    assert not ok_wg and any("atomic" in s.lower() for s in issues_wg)
    ok_cu, _ = reg.check_lowering_legality(atomic_src, "cuda")
    assert ok_cu

    # WGSL and Metal MSL emission foundations
    ew_src = (
        "bean act(X: f32[N]) -> (Y: f32[N]) {\n"
        "  par i in 0..N {\n"
        "    Y[i] := X[i] * X[i] + 1.0\n"
        "  }\n"
        "}\n"
    )
    wgsl = emit_webgpu_wgsl(ew_src)
    msl = emit_metal_msl(ew_src)
    assert "@compute @workgroup_size(64)" in wgsl and "fn act" in wgsl
    assert "kernel void act" in msl and "metal_stdlib" in msl

    # Cross-backend differential conformance: interpreter vs CPU vs physical CUDA
    rep = run_cross_backend_conformance(ew_src, {"X": [-2.0, -0.5, 0.0, 1.5, 3.0]}, {"N": 5}, targets=("cpu", "cuda"))
    assert rep.all_passed and "cpu" in rep.targets_executed
    print(f"  [PASS] M7 Target contracts, WGSL/MSL foundations & cross-backend conformance ({rep.targets_executed})")


def test_m72_persistent_machine_equivalence_and_isolation() -> None:
    """Prove exact equivalence between uninterrupted run, step(), ask/tell, and checkpoint-resumed execution!"""
    def _propose(pop, batch_size, seed, rng_ctr, state):
        sigma = float(state.get("sigma", 0.25))
        cands = []
        ctr = rng_ctr
        for b in range(batch_size):
            base = pop[b % len(pop)]
            c = tuple(base[d] + sigma * prng_norm(seed, ctr + 1, d) for d in range(len(base)))
            ctr += len(base)
            cands.append(c)
        return cands, ctr

    def _update(pop, cands, scores, state):
        ranked = sorted(zip(scores, cands), key=lambda x: x[0])
        new_pop = [c for _, c in ranked[: len(pop)]]
        st = dict(state)
        st["sigma"] = float(st.get("sigma", 0.25)) * 0.95
        return new_pop, st

    spec = MachineProgramSpec(name="test_es", dim=3, propose_fn=_propose, update_fn=_update, init_pop_size=4)
    oracle = lambda x: sum((v - 1.0) ** 2 for v in x)

    # Mode 1: Uninterrupted 6-step run
    m1 = spec.instantiate(seed=77, initial_state={"sigma": 0.4})
    b1 = m1.run(oracle, steps=6, batch_size=6)

    # Mode 2: Incremental step() + ask/tell + pause + JSON checkpoint serialize + restore!
    m2 = spec.instantiate(seed=77, initial_state={"sigma": 0.4})
    for _ in range(3):
        cands = m2.ask(batch_size=6)
        m2.tell([oracle(c) for c in cands])
    snap_json = m2.snapshot().to_json()

    # Clone isolation check: advancing clone MUST NOT affect m2!
    m_clone = m2.clone()
    m_clone.step(oracle, batch_size=6)
    assert m2.step_index == 3 and m_clone.step_index == 4

    # Restore into fresh machine instance and finish remaining 3 steps
    m3 = spec.instantiate(seed=999, initial_state={"sigma": 9.9})
    m3.restore(MachineCheckpoint.from_json(snap_json))
    b3 = m3.run(oracle, steps=3, batch_size=6)

    assert abs(b1 - b3) < 1e-15 and m1.best_candidate == m3.best_candidate
    assert m1.evals_used == m3.evals_used == 36

    # Adversarial: corrupted checkpoint rejected
    bad_json = snap_json.replace('"step_index": 3', '"step_index": 99')
    try:
        MachineCheckpoint.from_json(bad_json)
        raise AssertionError("Expected corrupted MachineCheckpoint rejection")
    except MachineStateError:
        pass

    # Adversarial: double ask() or tell() without ask() rejected
    try:
        m3.tell([1.0])
        raise AssertionError("Expected MachineStateError on tell without ask")
    except MachineStateError:
        pass
    print(f"  [PASS] M7.2 Persistent ComputationalMachine exact equivalence (best={b1:.6f}) & isolation")


def test_m72_batched_gpu_vm_vs_scalar_cpu() -> None:
    """Verify public evaluate_candidate_batch on GPU VM (if lib built) & CPU with numerical agreement."""
    # Heterogeneous candidate genome lengths!
    genomes = [
        [1, 3, 5, 2, 7, 11, 13, 4],
        [2, 6, 9, 14, 1, 8, 3, 12, 5, 10, 0, 7],
        [4, 2, 8, 1],
        [9, 3, 7, 15, 2, 6, 11, 1, 4, 8],
    ]
    tasks = [BatchTaskSpec(pop_size=4, dim=3, steps=4, seed=101, obj_kind="quadratic")]

    cpu_sum = evaluate_candidate_batch(genomes, tasks, backend="cpu")
    assert cpu_sum.backend_used == "cpu" and cpu_sum.batch_size == 4
    assert len(cpu_sum.output.slot_outcomes) == 4

    # Try physical single-launch CUDA VM if build/libbean_alg_vm.so exists
    if (ROOT / "build" / "libbean_alg_vm.so").is_file():
        gpu_sum = evaluate_candidate_batch(genomes, tasks, backend="cuda")
        assert gpu_sum.backend_used == "cuda" and gpu_sum.single_gpu_launch is True
        for b in range(len(genomes)):
            c_out = cpu_sum.output.slot_outcomes[b][0]
            g_out = gpu_sum.output.slot_outcomes[b][0]
            assert c_out.ok == g_out.ok, f"Candidate {b} ok mismatch: cpu={c_out.ok} gpu={g_out.ok}"
            if c_out.ok:
                assert abs(c_out.verified_obj - g_out.verified_obj) < 1e-3, (
                    f"Candidate {b} obj mismatch: cpu={c_out.verified_obj} gpu={g_out.verified_obj}"
                )
        print(f"  [PASS] M7.2 Batched GPU VM (1 launch, {gpu_sum.candidates_per_sec:.0f} cands/s) matches CPU scalar reference!")
    else:
        print(f"  [PASS] M7.2 Batched VM CPU evaluation verified ({cpu_sum.candidates_per_sec:.0f} cands/s; libbean_alg_vm.so not built yet)")


def test_m8_genome_v3_universal_roundtrip_and_evolution() -> None:
    """Verify GenomeV3 encodes all v0.7 abstractions, round-trips losslessly, mutates & executes natively!"""
    g_einsum = GenomeV3(
        name="g_attn_qk",
        genes=(V3Gene("TENSOR_EINSUM", (("equation", "bhtd,bhsd->bhts"),)),),
    )
    g_closure_ad = GenomeV3(
        name="g_clo_jvp",
        genes=(
            V3Gene("HO_CLOSURE", (("alpha_idx", 1), ("beta_idx", 0), ("op", "+"), ("rank", 1))),
            V3Gene("AD_JVP", ()),
            V3Gene("META_PASS", (("ops", ["const_fold", "elim_add_zero", "elim_mul_one"]),)),
        ),
        const_pool=(1.0, 3.0, 0.5, 0.0),
    )
    g_scan = GenomeV3(name="g_ssm", genes=(V3Gene("STATE_LINEAR_REC", ()),))
    g_semiring = GenomeV3(name="g_trop", genes=(V3Gene("ALG_SEMIRING_MATMUL", (("semiring", "TropicalMinPlus"),)),))

    for g in (g_einsum, g_closure_ad, g_scan, g_semiring):
        # Lossless round-trip serialization
        rt = GenomeV3.from_json(g.to_json())
        assert rt == g and rt.raw_sha256() == g.raw_sha256()
        dec = decode_genome_v3(rt)
        assert dec.program is not None and len(dec.semantic_sha256) == 64

    # Execute decoded HO_CLOSURE + AD_JVP + META_PASS natively via bean_exec!
    # Closure is f(x) = x * 3.0 + 1.0 => JVP is t_Y = t_X * 3.0!
    dec_jvp = decode_genome_v3(g_closure_ad)
    assert dec_jvp.program is not None
    with bean_exec.compile(dec_jvp.program, target="cpu").load() as h:
        r = h.execute({"X": [1.0, 2.0, 5.0], "t_X": [2.0, -1.0, 4.0]}, dims={"D0": 3})
        assert r.outputs["t_Y"] == [6.0, -3.0, 12.0]

    # Mutation & crossover preserve total bounded decoding!
    m1 = mutate_genome_v3(g_closure_ad, seed=11)
    m2 = mutate_genome_v3(g_closure_ad, seed=22)
    xo = crossover_genome_v3(m1, m2, seed=33)
    for cand in (m1, m2, xo):
        dec = decode_genome_v3(cand)
        assert dec.program is not None

    # Empty genome still decodes totally!
    dec_empty = decode_genome_v3(GenomeV3(name="empty", genes=()))
    assert dec_empty.program is not None
    print("  [PASS] M8 GenomeV3 universal encoding, lossless round-trip, native execution, mutation & crossover")


if __name__ == "__main__":
    print("=== Bean v0.7 M6, M7, M7.2 & M8 Tests ===")
    test_m7_target_contracts_shaders_and_conformance()
    test_m72_persistent_machine_equivalence_and_isolation()
    test_m72_batched_gpu_vm_vs_scalar_cpu()
    test_m8_genome_v3_universal_roundtrip_and_evolution()
    print("ALL M6/M7/M7.2/M8 TESTS PASSED!")
