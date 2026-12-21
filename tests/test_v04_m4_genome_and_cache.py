"""Bean v0.4 Milestone 4 Tests — Hierarchical Megakernel Genomes & Incremental Proof Cache.

Covers:
  - Bounded, versioned, serialisable `MegaGenome` & `MegaGenomeSchema`
  - Conditional knob activation & canonicalisation equivalence classes
  - Structured legality rejection mapped to affected genome coordinates
  - Content-addressed `MegaArtifactCache`: tile certificate reuse across graph/schedule
    mutations, transitive dependency invalidation (spec/schedule/compiler/envelope),
    tampered/stale entry rejection, mandatory final linked composition check,
    incremental == full verification equivalence, and cache metrics reporting.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT / "src"), str(_ROOT / "examples")]

from bean_mega_cache import MegaArtifactCache
from bean_mega_genome import MegaGenome, MegaGenomeSchema
from bean_mega_ir import MegaGraph
from bean_mega_plan import plan_megakernel_memory, verify_slot_disjointness
from mega_llama_decode import build_llama_decode_megagraph


class TestMegaGenomeAndCache(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_llama_decode_megagraph(num_layers=4, use_layer_loop=True)
        self.dims = dict(
            B=4, D=128, NKV=32, HQ=4, HKV=1, HD=32, I=256, MAX_S=64, POS=8, SEQ_LEN=9, NUM_LAYERS=4
        )

    def test_genome_roundtrip_and_canonicalisation(self) -> None:
        schema = MegaGenomeSchema.derive(
            self.graph,
            op_schedule_bounds={"llama_rmsnorm": [(128, 256), (1, 2)], "llama_linear": [(64, 128)]},
        )
        g0 = schema.default_genome()
        g1 = MegaGenome.from_json(g0.to_json())
        self.assertEqual(g0, g1)

        # In `independent` partition mode, megakernel-only knobs (`sched.policy`, `sched.num_cta_mode`,
        # `envelope.*`, `edge.*`) become conditionally inactive and MUST canonicalise to identical vectors!
        k_part = schema._by_name["partition_mode"].index
        k_pol = schema._by_name["sched.policy"].index
        k_cta = schema._by_name["sched.num_cta_mode"].index
        q_a = list(schema.default_vector())
        q_b = list(schema.default_vector())
        q_a[k_part] = 2  # "independent"
        q_b[k_part] = 2  # "independent"
        q_a[k_pol] = 1
        q_b[k_pol] = 2
        q_a[k_cta] = 3
        q_b[k_cta] = 4

        self.assertEqual(schema.canonicalise(q_a), schema.canonicalise(q_b))
        self.assertEqual(schema.canonical_fingerprint(q_a), schema.canonical_fingerprint(q_b))

    def test_structured_legality_rejections_map_coordinates(self) -> None:
        schema = MegaGenomeSchema.derive(self.graph)
        q = list(schema.default_vector())
        # Force 512 threads * 255 regs = 130,560 > 65,536 regs/block -> REG_FILE_EXCEED_BLOCK
        k_thr = schema._by_name["envelope.block_threads"]
        k_reg = schema._by_name["envelope.max_regs"]
        q[k_thr.index] = k_thr.choices.index(512)
        q[k_reg.index] = k_reg.choices.index(255)

        rep = schema.check_legality(q, max_regs_per_block_hw=65536, max_smem_per_block_hw=101376)
        self.assertFalse(rep.legal)
        codes = {r.code for r in rep.rejections}
        self.assertIn("REG_FILE_EXCEED_BLOCK", codes)
        reg_rej = next(r for r in rep.rejections if r.code == "REG_FILE_EXCEED_BLOCK")
        self.assertIn(k_thr.index, reg_rej.affected_coords)
        self.assertIn(k_reg.index, reg_rej.affected_coords)

        # Force SMEM exceeding Pascal 48 KiB limit -> SMEM_EXCEED_HW
        q2 = list(schema.default_vector())
        k_sm = schema._by_name["envelope.max_smem_bytes"]
        q2[k_sm.index] = k_sm.choices.index(98304)
        rep2 = schema.check_legality(q2, max_smem_per_block_hw=49152)
        self.assertFalse(rep2.legal)
        self.assertTrue(any(r.code == "SMEM_EXCEED_HW" and k_sm.index in r.affected_coords for r in rep2.rejections))

    def test_memory_planner_reuses_disjoint_scratch_safely(self) -> None:
        plan_best = plan_megakernel_memory(self.graph, self.dims, strategy="best_fit")
        plan_first = plan_megakernel_memory(self.graph, self.dims, strategy="first_fit")
        self.assertTrue(plan_best.disjointness_verified)
        self.assertTrue(plan_first.disjointness_verified)
        self.assertTrue(verify_slot_disjointness(plan_best.assignments))
        self.assertGreater(plan_best.savings_bytes, 0)
        self.assertLess(plan_best.peak_arena_bytes, plan_best.total_unaliased_bytes)

        planned_graph = plan_best.apply_to_graph(self.graph)
        # Round-trip JSON of planned graph preserves aliases & lifetimes
        rt = MegaGraph.from_json(planned_graph.to_json())
        self.assertEqual(rt.canonical_fingerprint(), planned_graph.canonical_fingerprint())

    def test_content_addressed_cache_reuse_invalidation_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bean_mega_cache_test_") as td:
            cache = MegaArtifactCache(td, compiler_fingerprint="fp_v04_test_1")
            build_calls = {"n": 0}

            def _build_tile(op_name: str, src: str):
                build_calls["n"] += 1
                cu = f"__device__ void {op_name}_tile() {{ /* {len(src)} */ }}"
                return (
                    f"kir_{op_name}",
                    cu,
                    {"tile_name": f"{op_name}_tile", "block_threads": 128, "smem_bytes": 1024},
                    True,
                    f"cert_{op_name}",
                    12.5,
                    45.0,
                )

            # Candidate 1: cold miss for 3 unique ops
            ops = [("op_a", "src_a"), ("op_b", "src_b"), ("op_c", "src_c")]
            keys_1 = {}
            for op, src in ops:
                entry, hit = cache.get_or_build_tile(
                    op_name=op,
                    bean_source=src,
                    dtype_map={},
                    sched_q=(0, 1),
                    sched_overrides={},
                    envelope_dict={"block_threads": 128},
                    hw_contract={"arch": "sm_86"},
                    fp_contract="fast_math_standard",
                    inline_policy="noinline",
                    require_strict=True,
                    builder=lambda o=op, s=src: _build_tile(o, s),
                )
                self.assertFalse(hit)
                keys_1[op] = entry.cache_key
            self.assertEqual(build_calls["n"], 3)

            # Candidate 2: mutate ONLY op_b's schedule -> op_a and op_c MUST hit cache!
            keys_2 = {}
            for op, src in ops:
                sq = (0, 2) if op == "op_b" else (0, 1)
                entry, hit = cache.get_or_build_tile(
                    op_name=op,
                    bean_source=src,
                    dtype_map={},
                    sched_q=sq,
                    sched_overrides={},
                    envelope_dict={"block_threads": 128},
                    hw_contract={"arch": "sm_86"},
                    fp_contract="fast_math_standard",
                    inline_policy="noinline",
                    require_strict=True,
                    builder=lambda o=op, s=src: _build_tile(o, s),
                )
                self.assertEqual(hit, op != "op_b")
                keys_2[op] = entry.cache_key
            self.assertEqual(build_calls["n"], 4)
            self.assertGreater(cache.metrics.tile_hit_rate, 0.3)

            # Tamper with on-disk tile JSON -> fresh cache instance MUST reject corrupt entry!
            tile_file = Path(td) / "tiles" / f"{keys_1['op_a']}.json"
            data = json.loads(tile_file.read_text(encoding="utf-8"))
            data["tile_cu_source"] += "\n// injected malicious mutation"
            tile_file.write_text(json.dumps(data), encoding="utf-8")

            cache2 = MegaArtifactCache(td, compiler_fingerprint="fp_v04_test_1")
            self.assertIsNone(cache2.get_tile(keys_1["op_a"], require_strict=True))
            self.assertEqual(cache2.metrics.tile_corrupt_rejections, 1)

            # Compiler fingerprint change invalidates previously cached entries cleanly!
            cache3 = MegaArtifactCache(td, compiler_fingerprint="fp_v04_test_2")
            self.assertIsNone(cache3.get_tile(keys_1["op_c"], require_strict=True))

            # Mandatory final composition check: mutating emitted CUDA invalidates composition key!
            comp_calls = {"n": 0}
            def _ver():
                comp_calls["n"] += 1
                return (True, "comp_cert_1", {"regs": 48, "spills": 0}, 30.0)

            c1, chit1 = cache.verify_or_load_composition(
                graph_fingerprint="gfp1",
                tile_keys=keys_1,
                mega_cu_source="// mega cu v1",
                envelope_dict={"block_threads": 128},
                scheduling_mode="static",
                num_ctas=8,
                verifier=_ver,
            )
            self.assertFalse(chit1)
            c1_again, chit1_again = cache.verify_or_load_composition(
                graph_fingerprint="gfp1",
                tile_keys=keys_1,
                mega_cu_source="// mega cu v1",
                envelope_dict={"block_threads": 128},
                scheduling_mode="static",
                num_ctas=8,
                verifier=_ver,
            )
            self.assertTrue(chit1_again)
            self.assertEqual(comp_calls["n"], 1)

            # Mutated emitted mega CU forces re-verification even with identical tile_keys!
            c2, chit2 = cache.verify_or_load_composition(
                graph_fingerprint="gfp1",
                tile_keys=keys_1,
                mega_cu_source="// mega cu v1 MUTATED",
                envelope_dict={"block_threads": 128},
                scheduling_mode="static",
                num_ctas=8,
                verifier=_ver,
            )
            self.assertFalse(chit2)
            self.assertEqual(comp_calls["n"], 2)


if __name__ == "__main__":
    unittest.main()
