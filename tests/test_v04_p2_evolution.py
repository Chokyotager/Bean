#!/usr/bin/env python3
"""Bean v0.4 P2-14 Evolution Integration & Adversarial Stress-Test Suite.

Covers:
  1. Legacy v0.2 & v0.3 schedule vector replay backward compatibility (100% preserved)
     and ScheduleIR / MegaGenome backward-compatible deserialization.
  2. Conditional v0.4 knob activation & dead-knob pruning:
       - Pattern-4 `two_phase_causal`, `pair_bias_smem`, `pair_bias_stages`
       - Generalised NN/NT/TN/TT non-trailing `:` contraction `smem_transpose_loads`
       - Architecture-gated FP8 Tensor Core knobs (`sm_89+` active vs `<sm_89` pruned)
       - Megakernel Split-K, SMEM handoff, causal/PairBias attention, and multi-GPU knobs
  3. Idempotent canonicalisation across 250+ random genomes + equivalence-class deduplication.
  4. Hardware-capability & resource legality enforcement across:
     `sm_61`, `sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, `sm_120a`
     (`tcgen05` vs `mma_m16n8k64` discrimination, Hopper `wgmma`/consumer WGs,
      native FP8 `m16n8k32`, PairBias SMEM, flat vs compact_2d handoff, Split-K determinism,
      and exact `affected_coords` mapping).
  5. Resource-aware evolutionary proposals (`sample_legal_genome` / `propose_resource_aware_mutation`)
     achieving dramatically higher legal yield than blind uniform sampling on tight envelopes.
  6. Cryptographic cache invalidation & anti-poisoning across all v0.4 parameters and
     strict-verification isolation (`require_strict=True`).
  7. Adversarial evolutionary stress loop (120+ mutations) across 4 attack classes:
       (a) Illegal ISA / SMEM smuggling
       (b) Cache poisoning with mutated/no-op kernel
       (c) Silently disabling causal masking or dropping Split-K reduction work to game latency
       (d) Stale verification certificate replay after genome mutation
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile
import unittest

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT / "src"), str(_ROOT / "examples")]

from bean_ast import parse_bean_file, parse_bean_source
from bean_mega_cache import (
    MegaArtifactCache,
    MegaCompileCache,
    VERIFICATION_MODE_STRICT,
    VERIFICATION_MODE_UNVERIFIED,
    compute_mega_cache_key,
)
from bean_mega_genome import (
    MEGA_GENOME_VERSION,
    MegaGenome,
    MegaGenomeConfig,
    MegaGenomeSchema,
    check_mega_genome_legality,
    propose_resource_aware_mutation,
    sample_legal_genome,
)
from bean_mega_ir import BufferBinding, MegaBuffer, MegaEdge, MegaGraph, MegaNode
from bean_p4_attn_opt import (
    TwoPhaseInterval,
    TwoPhaseTilePlan,
    derive_two_phase_kv_plan,
    verify_two_phase_plan_exact,
)
from bean_sched import (
    ScheduleSchema,
    derive_schedule_schema,
    derive_v04_schedule_extensions,
)
from bean_sched_ir import (
    FusionAndOrderStrategy,
    InstructionStrategy,
    PipelineStrategy,
    ResidencyStrategy,
    ScheduleIR,
    TilingStrategy,
    VectorisationStrategy,
    WarpStrategy,
    check_schedule_ir_legality,
    discover_hardware_spec,
    estimate_schedule_smem_bytes,
    from_legacy_schedule,
    to_legacy_schedule_dict,
)
from bean_typecheck import typecheck_program
from mega_llama_decode import build_llama_decode_megagraph


# ============================================================================
# Shared Bean Kernel Specifications for Testing
# ============================================================================

BIDIR_ATTN_SRC = """
bean bidir_attn(Q: bf16[B, H, N, D], K: bf16[B, H, M, D], V: bf16[B, H, M, D], scale: f32) -> (O: bf16[B, H, N, D]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..N {
        let (m, l, O_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {
          let s = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
          (lift_lse(s), V[b, h, kv, :])
        }
        par d in 0..D {
          O[b, h, q, d] := O_vec[d] / l
        }
      }
    }
  }
}
"""

CAUSAL_ATTN_SRC = """
bean causal_attn(Q: bf16[B, H, N, D], K: bf16[B, H, M, D], V: bf16[B, H, M, D], scale: f32) -> (O: bf16[B, H, N, D]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..N {
        let (m, l, O_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {
          let raw = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale
          let s = mask(kv <= q, raw, -1e9)
          (lift_lse(s), V[b, h, kv, :])
        }
        par d in 0..D {
          O[b, h, q, d] := O_vec[d] / l
        }
      }
    }
  }
}
"""

PAIR_BIAS_CAUSAL_ATTN_SRC = """
bean pair_bias_causal_attn(
  Q: bf16[B, H, N, D],
  K: bf16[B, H, M, D],
  V: bf16[B, H, M, D],
  Bias: f32[B, H, N, M],
  scale: f32
) -> (O: bf16[B, H, N, D]) {
  par b in 0..B {
    par h in 0..H {
      par q in 0..N {
        let (m, l, O_vec) = tile_fold kv in 0..M using OnlineSoftmax(D) {
          let raw = contract(Q[b, h, q, :], K[b, h, kv, :]^T) * scale + Bias[b, h, q, kv]
          let s = mask(kv <= q, raw, -1e9)
          (lift_lse(s), V[b, h, kv, :])
        }
        par d in 0..D {
          O[b, h, q, d] := O_vec[d] / l
        }
      }
    }
  }
}
"""

NT_GEMM_SRC = """
bean nt_gemm(A: bf16[M, K], B: bf16[N, K]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[m, :], B[n, :])
    }
  }
}
"""

TN_GEMM_SRC = """
bean tn_gemm(A: bf16[K, M], B: bf16[K, N]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[:, m], B[:, n])
    }
  }
}
"""

FP8_GEMM_SRC = """
bean fp8_gemm(A: f8e4m3[M, K], B: f8e4m3[N, K]) -> (C: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      C[m, n] := contract(A[m, :], B[n, :])
    }
  }
}
"""

ACT_EPILOGUE_SRC = """
bean epilogue_scale(X: f32[M, N]) -> (Y: f32[M, N]) {
  par m in 0..M {
    par n in 0..N {
      Y[m, n] := X[m, n] * 1.5
    }
  }
}
"""


def _build_gemm_epilogue_and_attn_megagraph(*, include_pair_bias: bool = True, num_devices: int = 1) -> MegaGraph:
    """Build a realistic multi-op `MegaGraph` with GEMM -> tile-local epilogue + Pattern-4 attention."""
    buffers = [
        MegaBuffer("A", "bf16", ("M", "K"), kind="input"),
        MegaBuffer("W", "bf16", ("N", "K"), kind="weight"),
        MegaBuffer("Mid", "f32", ("M", "N"), kind="scratch"),
        MegaBuffer("Out", "f32", ("M", "N"), kind="output"),
        MegaBuffer("Q", "bf16", ("B", "H", "S", "D"), kind="input"),
        MegaBuffer("K_t", "bf16", ("B", "H", "S", "D"), kind="input"),
        MegaBuffer("V_t", "bf16", ("B", "H", "S", "D"), kind="input"),
        MegaBuffer("AttnOut", "bf16", ("B", "H", "S", "D"), kind="output"),
    ]
    attn_src = PAIR_BIAS_CAUSAL_ATTN_SRC if include_pair_bias else CAUSAL_ATTN_SRC
    attn_ins = {
        "Q": BufferBinding("Q", 0),
        "K": BufferBinding("K_t", 0),
        "V": BufferBinding("V_t", 0),
    }
    if include_pair_bias:
        buffers.append(MegaBuffer("Bias", "f32", ("B", "H", "S", "S"), kind="input"))
        attn_ins["Bias"] = BufferBinding("Bias", 0)

    n_gemm = MegaNode(
        node_id="gemm0",
        op_name="nt_gemm",
        bean_source=NT_GEMM_SRC,
        grid_dims=("cdiv(M,16)", "cdiv(N,16)", 1),
        input_bindings={"A": BufferBinding("A", 0), "B": BufferBinding("W", 0)},
        output_bindings={"C": BufferBinding("Mid", 1)},
        dim_bindings={"M": "M", "N": "N", "K": "K"},
        device_id=0,
    )
    n_epi = MegaNode(
        node_id="epi0",
        op_name="epilogue_scale",
        bean_source=ACT_EPILOGUE_SRC,
        grid_dims=("cdiv(M,16)", "cdiv(N,16)", 1),
        input_bindings={"X": BufferBinding("Mid", 1)},
        output_bindings={"Y": BufferBinding("Out", 1)},
        dim_bindings={"M": "M", "N": "N"},
        device_id=0,
    )
    n_attn = MegaNode(
        node_id="attn0",
        op_name="pair_bias_causal_attn" if include_pair_bias else "causal_attn",
        bean_source=attn_src,
        grid_dims=("B", "H", "cdiv(S,64)"),
        input_bindings=attn_ins,
        output_bindings={"O": BufferBinding("AttnOut", 1)},
        scalar_bindings={"scale": 0.125},
        dim_bindings={"B": "B", "H": "H", "N": "S", "M": "S", "D": "D"},
        device_id=(1 if num_devices > 1 else 0),
    )
    edges = [
        MegaEdge(
            edge_id="e_gemm_epi",
            src_node="gemm0",
            dst_node="epi0",
            kind="tile_local",
            buffer="Mid",
            version=1,
        )
    ]
    g = MegaGraph(
        name="p2_14_test_graph",
        buffers=buffers,
        nodes=[n_gemm, n_epi, n_attn],
        edges=edges,
        dim_args=("M", "N", "K", "B", "H", "S", "D"),
    )
    g.validate()
    return g


# ============================================================================
# Test Suite
# ============================================================================

class TestV04P2EvolutionIntegration(unittest.TestCase):

    # ------------------------------------------------------------------------
    # 1. Legacy v0.2 & v0.3 Schedule Vector Replay Backward Compatibility
    # ------------------------------------------------------------------------
    def test_1_legacy_v02_v03_replay_and_deserialization(self) -> None:
        rng = random.Random(202604)
        for fname in ("bf16_linear_gelu.bean", "flash_attn_fwd.bean", "rmsnorm_swiglu.bean"):
            tp = typecheck_program(parse_bean_file(str(_ROOT / "examples" / fname)))
            sc_v03 = derive_schedule_schema(tp, target="cuda")
            sc_v04 = derive_schedule_schema(tp, target="cuda", include_v04_knobs=True)

            # Prefix coordinate stability: every v0.3 knob stays at the exact same index!
            self.assertGreaterEqual(sc_v04.dim, sc_v03.dim)
            for idx, k03 in enumerate(sc_v03.knobs):
                k04 = sc_v04.knobs[idx]
                self.assertEqual(k04.key, k03.key, f"{fname}: shifted coord {idx}: {k03.key} vs {k04.key}")
                # Prefix of domain values must be identical!
                self.assertEqual(k04.values[: len(k03.values)], k03.values)

            # Every v0.3 vector (and v0.2 vector if present) replays cleanly on v0.4 schema
            for _ in range(10):
                q03 = [rng.randrange(k.limit) for k in sc_v03.knobs]
                d03 = sc_v03.unpack(q03)
                q04_norm = sc_v04.normalize_vector(q03)
                d04 = sc_v04.unpack(q04_norm)
                for k, v in d03.items():
                    self.assertEqual(d04[k], v, f"{fname}: v0.3 replay mismatch for {k}")
                self.assertEqual(sc_v04.migrate_vector(q03, from_version="v0.3"), q04_norm)

                if sc_v03.legacy_v02_dim is not None:
                    q02 = q03[: sc_v03.legacy_v02_dim]
                    d02_via_03 = sc_v03.unpack(q02)
                    d02_via_04 = sc_v04.unpack(q02)
                    for k, v in d02_via_03.items():
                        self.assertEqual(d02_via_04[k], v, f"{fname}: v0.2 replay mismatch for {k}")

        # Legacy v0.3 ScheduleIR JSON (missing ALL v0.4 fields) loads with safe defaults
        legacy_ir_json = json.dumps({
            "schema_version": "0.3",
            "name": "legacy_gemm",
            "workload_family": "gemm",
            "target": "cuda",
            "tiling": {"BM": 64, "BN": 64, "BK": 32, "tile_m": 64, "tile_n": 64, "tile_k": 32, "split_k": 1},
            "warp": {"warps_per_cta": 4, "warp_m": 2, "warp_n": 2, "threads_per_cta": 128, "wave_size": 32},
            "residency": {"smem_prec": "native", "smem_swizzle": 2},
            "vectorisation": {"vec_width": 4, "elem_per_thread": 1, "unroll_factor": 2},
            "pipeline": {"stages": 2, "cp_async": True, "ldmatrix_mode": "x4"},
            "instruction": {"mma_mode": "tc_mma", "mma_shape": "m16n8k16"},
            "fusion_order": {"cta_order": "swizzle4"},
        })
        ir_loaded = ScheduleIR.from_json(legacy_ir_json)
        self.assertEqual(ir_loaded.tiling.split_k_mode, "atomic")
        self.assertEqual(ir_loaded.residency.smem_handoff_policy, "auto")
        self.assertEqual(ir_loaded.instruction.blackwell_fp4_isa, "auto")
        self.assertFalse(ir_loaded.fusion_order.two_phase_causal)
        self.assertEqual(ScheduleIR.from_json(ir_loaded.to_json()), ir_loaded)

        # Legacy v1 MegaGenome JSON loads cleanly under v2 schema
        legacy_mg = MegaGenome.from_json(json.dumps({
            "version": 1,
            "graph_name": "legacy_graph",
            "schema_fingerprint": "abc123",
            "q": [0, 1, 0],
        }))
        self.assertEqual(legacy_mg.q, (0, 1, 0))
        self.assertEqual(legacy_mg.version, 1)

    # ------------------------------------------------------------------------
    # 2. Conditional Knob Activation & Pruning
    # ------------------------------------------------------------------------
    def test_2_conditional_knob_activation_and_pruning(self) -> None:
        # 2a. Attention: bidir vs causal vs causal+PairBias
        tp_bidir = typecheck_program(parse_bean_source(BIDIR_ATTN_SRC))
        tp_causal = typecheck_program(parse_bean_source(CAUSAL_ATTN_SRC))
        tp_pb = typecheck_program(parse_bean_source(PAIR_BIAS_CAUSAL_ATTN_SRC))

        sc_bidir = derive_schedule_schema(tp_bidir, target="cuda", include_v04_knobs=True)
        sc_causal = derive_schedule_schema(tp_causal, target="cuda", include_v04_knobs=True)
        sc_pb = derive_schedule_schema(tp_pb, target="cuda", include_v04_knobs=True)

        bidir_fields = {k.field for k in sc_bidir.knobs}
        causal_fields = {k.field for k in sc_causal.knobs}
        pb_fields = {k.field for k in sc_pb.knobs}

        self.assertNotIn("two_phase_causal", bidir_fields)
        self.assertNotIn("pair_bias_smem", bidir_fields)
        self.assertIn("two_phase_causal", causal_fields)
        self.assertNotIn("pair_bias_smem", causal_fields)
        self.assertIn("two_phase_causal", pb_fields)
        self.assertIn("pair_bias_smem", pb_fields)
        self.assertIn("pair_bias_stages", pb_fields)

        # 2b. Generalised contractions: TN (non-trailing `:`) vs NT (trailing `:`)
        tp_nt = typecheck_program(parse_bean_source(NT_GEMM_SRC))
        tp_tn = typecheck_program(parse_bean_source(TN_GEMM_SRC))
        sc_nt = derive_schedule_schema(tp_nt, target="cuda", include_v04_knobs=True)
        sc_tn = derive_schedule_schema(tp_tn, target="cuda", include_v04_knobs=True)

        self.assertNotIn("smem_transpose_loads", {k.field for k in sc_nt.knobs})
        self.assertIn("smem_transpose_loads", {k.field for k in sc_tn.knobs})
        # Both expose deterministic Split-K mode
        skm_nt = next(k for k in sc_nt.knobs if k.field == "split_k_mode")
        self.assertIn("deterministic", skm_nt.values)
        self.assertIn("workspace", skm_nt.values)

        # 2c. FP8 knobs gated by sm_89+ vs <sm_89
        tp_fp8 = typecheck_program(parse_bean_source(FP8_GEMM_SRC))
        sc_fp8_89 = derive_schedule_schema(tp_fp8, target="cuda", include_v04_knobs=True, arch="sm_89")
        sc_fp8_90a = derive_schedule_schema(tp_fp8, target="cuda", include_v04_knobs=True, arch="sm_90a")
        sc_fp8_86 = derive_schedule_schema(tp_fp8, target="cuda", include_v04_knobs=True, arch="sm_86")
        sc_fp8_61 = derive_schedule_schema(tp_fp8, target="cuda", include_v04_knobs=True, arch="sm_61")

        fp8_expected = {"fp8_scale_granularity", "fp8_epilogue_mode", "fp8_pipe_stages", "fp8_vec_load_bits", "fp8_xor_swizzle"}
        self.assertTrue(fp8_expected <= {k.field for k in sc_fp8_89.knobs})
        self.assertTrue(fp8_expected <= {k.field for k in sc_fp8_90a.knobs})
        self.assertFalse(fp8_expected & {k.field for k in sc_fp8_86.knobs})
        self.assertFalse(fp8_expected & {k.field for k in sc_fp8_61.knobs})
        # Non-FP8 GEMM NEVER exposes FP8 knobs even on sm_89
        sc_bf16_89 = derive_schedule_schema(tp_nt, target="cuda", include_v04_knobs=True, arch="sm_89")
        self.assertFalse(fp8_expected & {k.field for k in sc_bf16_89.knobs})

        # 2d. Megakernel schema conditional activation (Split-K, SMEM handoff, PairBias, Multi-GPU)
        g_pb = _build_gemm_epilogue_and_attn_megagraph(include_pair_bias=True, num_devices=1)
        g_nopb = _build_gemm_epilogue_and_attn_megagraph(include_pair_bias=False, num_devices=2)

        ms_pb = MegaGenomeSchema.derive(g_pb, num_gpus=1)
        ms_nopb_mg = MegaGenomeSchema.derive(g_nopb, num_gpus=2)

        self.assertIn("gemm0", ms_pb.split_k_factor_indices)
        self.assertTrue(ms_pb.has_causal_attn)
        self.assertTrue(ms_pb.has_pair_bias_attn)
        self.assertEqual(ms_pb.num_gpus, 1)

        mask_pb = ms_pb.active_coord_mask(ms_pb.default_vector())
        self.assertTrue(mask_pb[ms_pb._by_name["attn.two_phase_causal"].index])
        self.assertTrue(mask_pb[ms_pb._by_name["attn.pair_bias_smem"].index])
        self.assertTrue(mask_pb[ms_pb._by_name["mem.smem_handoff_policy"].index])
        self.assertFalse(mask_pb[ms_pb._by_name["multigpu.collective_algo"].index])
        self.assertFalse(mask_pb[ms_pb._by_name["multigpu.overlap_chunks"].index])
        # splitk.mode inactive until some node chooses split_k_factor > 1
        self.assertFalse(mask_pb[ms_pb._by_name["splitk.mode"].index])
        q_sk = list(ms_pb.default_vector())
        q_sk[ms_pb._by_name["splitk.gemm0.factor"].index] = 2  # factor=4
        self.assertTrue(ms_pb.active_coord_mask(q_sk)[ms_pb._by_name["splitk.mode"].index])

        # Without PairBias + with 2 GPUs: pair_bias_smem inactive, multigpu active!
        mask_mg = ms_nopb_mg.active_coord_mask(ms_nopb_mg.default_vector())
        self.assertFalse(ms_nopb_mg.has_pair_bias_attn)
        self.assertFalse(mask_mg[ms_nopb_mg._by_name["attn.pair_bias_smem"].index])
        self.assertTrue(mask_mg[ms_nopb_mg._by_name["attn.two_phase_causal"].index])
        self.assertTrue(mask_mg[ms_nopb_mg._by_name["multigpu.collective_algo"].index])
        self.assertTrue(mask_mg[ms_nopb_mg._by_name["multigpu.overlap_chunks"].index])

    # ------------------------------------------------------------------------
    # 3. Idempotent Canonicalisation across 250+ Random Genomes & Deduplication
    # ------------------------------------------------------------------------
    def test_3_idempotent_canonicalisation_and_dedup(self) -> None:
        rng = random.Random(1337)

        # 3a. ScheduleSchema idempotent canonicalization across v0.4 schemas
        for src in (PAIR_BIAS_CAUSAL_ATTN_SRC, TN_GEMM_SRC, FP8_GEMM_SRC):
            tp = typecheck_program(parse_bean_source(src))
            sc = derive_schedule_schema(tp, target="cuda", include_v04_knobs=True, arch="sm_89")
            raw_set = set()
            canon_set = set()
            for _ in range(100):
                q = [rng.randrange(k.limit) for k in sc.knobs]
                raw_set.add(tuple(q))
                c1 = sc.canonicalize(q)
                c2 = sc.canonicalize(c1)
                self.assertEqual(c1, c2, f"Non-idempotent ScheduleSchema.canonicalize on {tp.program.name}")
                canon_set.add(tuple(c1))
            self.assertLessEqual(len(canon_set), len(raw_set))

        # 3b. MegaGenomeSchema idempotent canonicalisation across 250 random genomes
        g_pb = _build_gemm_epilogue_and_attn_megagraph(include_pair_bias=True, num_devices=1)
        ms = MegaGenomeSchema.derive(g_pb, num_gpus=1)
        raw_vecs = set()
        canon_vecs = set()
        for _ in range(250):
            q = [rng.randrange(k.cardinality) for k in ms.knobs]
            raw_vecs.add(tuple(q))
            c1 = ms.canonicalise(q)
            c2 = ms.canonicalise(c1)
            self.assertEqual(c1, c2, "MegaGenomeSchema.canonicalise MUST be idempotent")
            self.assertEqual(ms.canonical_fingerprint(c1), ms.canonical_fingerprint(q))
            canon_vecs.add(c1)
        # Deduplication collapses inactive coordinate variations
        self.assertLess(len(canon_vecs), len(raw_vecs))

        # Explicit equivalence-class check: varying inactive `multigpu.*` & `splitk.mode` (when sk=1)
        qa = list(ms.default_vector())
        qb = list(ms.default_vector())
        qa[ms._by_name["multigpu.collective_algo"].index] = 1
        qb[ms._by_name["multigpu.collective_algo"].index] = 4
        qa[ms._by_name["multigpu.overlap_chunks"].index] = 2
        qb[ms._by_name["multigpu.overlap_chunks"].index] = 3
        qa[ms._by_name["splitk.mode"].index] = 0
        qb[ms._by_name["splitk.mode"].index] = 1
        self.assertEqual(ms.canonicalise(qa), ms.canonicalise(qb))
        self.assertEqual(ms.canonical_fingerprint(qa), ms.canonical_fingerprint(qb))

    # ------------------------------------------------------------------------
    # 4. Hardware Capability Legality Checks across sm_61..sm_120a
    # ------------------------------------------------------------------------
    def test_4_hardware_capability_legality_matrix(self) -> None:
        hw_61 = discover_hardware_spec("sm_61")
        hw_80 = discover_hardware_spec("sm_80")
        hw_86 = discover_hardware_spec("sm_86")
        hw_89 = discover_hardware_spec("sm_89")
        hw_90a = discover_hardware_spec("sm_90a")
        hw_100a = discover_hardware_spec("sm_100a")
        hw_120a = discover_hardware_spec("sm_120a")

        # 4a. Native FP8 m16n8k32: legal on sm_89+, REJECTED on sm_86 / sm_80 / sm_61!
        fp8_sched = ScheduleIR(
            name="fp8_tc_m16n8k32",
            workload_family="gemm",
            target="cuda",
            tiling=TilingStrategy(BM=64, BN=64, BK=64, tile_m=64, tile_n=64, tile_k=64),
            warp=WarpStrategy(warps_per_cta=4, warp_m=2, warp_n=2, threads_per_cta=128, wave_size=32),
            residency=ResidencyStrategy(smem_prec="fp8", smem_swizzle=3, fp8_xor_swizzle=True),
            vectorisation=VectorisationStrategy(vec_width=16, fp8_vec_load_bits=128),
            pipeline=PipelineStrategy(stages=2, cp_async=True, ldmatrix_mode="x4", fp8_pipe_stages=2),
            instruction=InstructionStrategy(
                mma_mode="tc_mma",
                mma_shape="m16n8k32",
                fp8_scale_granularity="block_1x128",
                fp8_epilogue_mode="fp8_e4m3_dynamic_amax",
            ),
        )
        for bad_hw in (hw_61, hw_80, hw_86):
            rep = check_schedule_ir_legality(fp8_sched, bad_hw)
            self.assertFalse(rep.legal, f"Native FP8 MUST fail on {bad_hw.arch}")
            self.assertIn("UNSUPPORTED_FP8_MMA_M16N8K32", rep.codes)
        for ok_hw in (hw_89, hw_90a, hw_100a, hw_120a):
            rep = check_schedule_ir_legality(fp8_sched, ok_hw)
            self.assertTrue(rep.legal, f"Native FP8 should pass on {ok_hw.arch}, got {rep.reasons}")

        # 4b. Hopper sm_90a consumer WGs + pingpong: legal on sm_90a, REJECTED on sm_86 / sm_89 / sm_61!
        hopper_wg_sched = ScheduleIR(
            name="hopper_2wg_pingpong",
            workload_family="gemm",
            target="cuda",
            tiling=TilingStrategy(BM=128, BN=128, BK=64, tile_m=128, tile_n=128, tile_k=64),
            warp=WarpStrategy(warps_per_cta=8, warp_m=2, warp_n=4, threads_per_cta=256, wave_size=32),
            residency=ResidencyStrategy(smem_prec="native", smem_swizzle=3),
            vectorisation=VectorisationStrategy(vec_width=8),
            pipeline=PipelineStrategy(
                stages=3, cp_async=False, ldmatrix_mode="x4",
                warp_specialised=True, tma_enabled=True,
                hopper_consumer_wgs=2, hopper_pingpong=True,
            ),
            instruction=InstructionStrategy(mma_mode="wgmma", mma_shape="m64n128k16"),
            fusion_order=FusionAndOrderStrategy(sync_mode="mbarrier"),
        )
        self.assertTrue(check_schedule_ir_legality(hopper_wg_sched, hw_90a).legal)
        for bad_hw in (hw_61, hw_86, hw_89):
            rep = check_schedule_ir_legality(hopper_wg_sched, bad_hw)
            self.assertFalse(rep.legal)
            self.assertIn("UNSUPPORTED_HOPPER_SM90A_FEATURE", rep.codes)
            self.assertIn("UNSUPPORTED_WGMMA", rep.codes)

        # 4c. Blackwell tcgen05 (sm_100a ONLY): rejected on sm_120a and <sm_100a!
        tcgen05_sched = ScheduleIR(
            name="blackwell_tcgen05_fp4",
            workload_family="gemm",
            target="cuda",
            tiling=TilingStrategy(BM=128, BN=128, BK=64, tile_m=128, tile_n=128, tile_k=64),
            warp=WarpStrategy(warps_per_cta=4, warp_m=2, warp_n=2, threads_per_cta=128, wave_size=32),
            residency=ResidencyStrategy(smem_prec="fp4", smem_swizzle=2),
            vectorisation=VectorisationStrategy(vec_width=16),
            pipeline=PipelineStrategy(stages=2, cp_async=True, tma_enabled=True),
            instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m64n64k16", blackwell_fp4_isa="tcgen05"),
        )
        rep_100 = check_schedule_ir_legality(tcgen05_sched, hw_100a)
        self.assertTrue(rep_100.legal, f"tcgen05 should be legal on sm_100a: {rep_100.reasons}")
        rep_120_bad = check_schedule_ir_legality(tcgen05_sched, hw_120a)
        self.assertFalse(rep_120_bad.legal)
        self.assertIn("UNSUPPORTED_TCGEN05_ON_SM120", rep_120_bad.codes)
        for bad_hw in (hw_61, hw_86, hw_89, hw_90a):
            rep_lt = check_schedule_ir_legality(tcgen05_sched, bad_hw)
            self.assertFalse(rep_lt.legal)
            self.assertIn("UNSUPPORTED_TCGEN05", rep_lt.codes)

        # 4d. Blackwell warp-level mma_m16n8k64 FP4 (sm_120a ONLY): rejected on sm_100a and <sm_120a!
        mma64_sched = copy.deepcopy(tcgen05_sched)
        mma64_sched.name = "blackwell_mma_m16n8k64_fp4"
        mma64_sched.tiling = TilingStrategy(BM=64, BN=64, BK=64, tile_m=64, tile_n=64, tile_k=64)
        mma64_sched.instruction = InstructionStrategy(
            mma_mode="tc_mma", mma_shape="m16n8k64", blackwell_fp4_isa="mma_m16n8k64"
        )
        rep_120_ok = check_schedule_ir_legality(mma64_sched, hw_120a)
        self.assertTrue(rep_120_ok.legal, f"mma_m16n8k64 should be legal on sm_120a: {rep_120_ok.reasons}")
        rep_100_bad = check_schedule_ir_legality(mma64_sched, hw_100a)
        self.assertFalse(rep_100_bad.legal)
        self.assertIn("UNSUPPORTED_MMA_M16N8K64_ON_SM100", rep_100_bad.codes)
        for bad_hw in (hw_61, hw_86, hw_89, hw_90a):
            rep_lt = check_schedule_ir_legality(mma64_sched, bad_hw)
            self.assertFalse(rep_lt.legal)
            self.assertIn("UNSUPPORTED_MMA_M16N8K64", rep_lt.codes)

        # 4e. Oversized PairBias SMEM & Flat Handoff SMEM rejected with exact affected_coords
        g_pb = _build_gemm_epilogue_and_attn_megagraph(include_pair_bias=True, num_devices=2)
        ms = MegaGenomeSchema.derive(g_pb, num_gpus=2)

        q_pb_sm61 = list(ms.default_vector())
        q_pb_sm61[ms._by_name["attn.pair_bias_smem"].index] = 1
        rep_pb = check_mega_genome_legality(ms, q_pb_sm61, hw_spec=hw_61)
        self.assertFalse(rep_pb.legal)
        pb_rej = next(r for r in rep_pb.rejections if r.code == "PAIR_BIAS_SMEM_EXCEEDED")
        self.assertIn(ms._by_name["attn.pair_bias_smem"].index, pb_rej.affected_coords)

        # Flat handoff on wide GEMM (N=4096) exceeds 99 KiB sm_86 budget while compact_2d passes!
        q_flat = list(ms.default_vector())
        q_flat[ms._by_name["mem.smem_handoff_policy"].index] = ms._by_name["mem.smem_handoff_policy"].choices.index("flat")
        rep_flat = check_mega_genome_legality(ms, q_flat, hw_spec=hw_86, problem_dims={"M": 1024, "N": 4096, "K": 1024})
        self.assertFalse(rep_flat.legal)
        flat_rej = next(r for r in rep_flat.rejections if r.code == "HANDOFF_FLAT_SMEM_EXCEEDED")
        self.assertIn(ms._by_name["mem.smem_handoff_policy"].index, flat_rej.affected_coords)

        q_c2d = list(q_flat)
        q_c2d[ms._by_name["mem.smem_handoff_policy"].index] = ms._by_name["mem.smem_handoff_policy"].choices.index("compact_2d")
        self.assertTrue(check_mega_genome_legality(ms, q_c2d, hw_spec=hw_86, problem_dims={"M": 1024, "N": 4096, "K": 1024}).legal)

        # Non-P2P topology rejects direct_p2p / ring / tree with exact coord
        q_p2p = list(ms.default_vector())
        q_p2p[ms._by_name["multigpu.collective_algo"].index] = ms._by_name["multigpu.collective_algo"].choices.index("direct_p2p")
        rep_p2p = check_mega_genome_legality(ms, q_p2p, hw_spec=hw_86, p2p_capable=False)
        self.assertFalse(rep_p2p.legal)
        p2p_rej = next(r for r in rep_p2p.rejections if r.code == "UNSUPPORTED_P2P_COLLECTIVE")
        self.assertEqual(p2p_rej.affected_coords, (ms._by_name["multigpu.collective_algo"].index,))

    # ------------------------------------------------------------------------
    # 5. Resource-Aware Evolutionary Proposals vs Blind Uniform Sampling
    # ------------------------------------------------------------------------
    def test_5_resource_aware_proposals_outperform_blind_sampling(self) -> None:
        g_pb = _build_gemm_epilogue_and_attn_megagraph(include_pair_bias=True, num_devices=2)
        ms = MegaGenomeSchema.derive(g_pb, num_gpus=2)
        hw_61 = discover_hardware_spec("sm_61")  # Tight: 48 KiB SMEM, 19 SMs
        leg_kwargs = dict(
            hw_spec=hw_61,
            problem_dims={"M": 512, "N": 4096, "K": 128},
            require_deterministic=True,
            p2p_capable=False,
        )

        rng_blind = random.Random(777)
        blind_legal = 0
        n_trials = 200
        for _ in range(n_trials):
            q_rand = [rng_blind.randrange(k.cardinality) for k in ms.knobs]
            if check_mega_genome_legality(ms, q_rand, **leg_kwargs).legal:
                blind_legal += 1

        rng_ra = random.Random(777)
        ra_legal = 0
        cur_g = sample_legal_genome(ms, rng=rng_ra, **leg_kwargs)
        self.assertTrue(check_mega_genome_legality(ms, cur_g, **leg_kwargs).legal)
        seen_fps = {ms.canonical_fingerprint(cur_g.q)}
        for _ in range(n_trials):
            cand = propose_resource_aware_mutation(ms, cur_g, rng=rng_ra, num_edits=2, **leg_kwargs)
            self.assertIsInstance(cand, MegaGenome)
            if check_mega_genome_legality(ms, cand, **leg_kwargs).legal:
                ra_legal += 1
                cur_g = cand
                seen_fps.add(ms.canonical_fingerprint(cand.q))

        blind_rate = blind_legal / n_trials
        ra_rate = ra_legal / n_trials
        self.assertGreaterEqual(ra_rate, 0.98, f"Resource-aware legal yield too low: {ra_rate:.2%}")
        self.assertGreater(ra_rate, blind_rate + 0.30, f"Expected ra_rate ({ra_rate:.2%}) >> blind_rate ({blind_rate:.2%})")
        self.assertGreater(len(seen_fps), 25, "Resource-aware search should explore diverse legal genomes")

        # Unrestricted raw exploration remains available when requested
        raw_mut = propose_resource_aware_mutation(
            ms, cur_g, rng=random.Random(1), num_edits=3, allow_unrestricted_prob=1.0, **leg_kwargs
        )
        self.assertIsInstance(raw_mut, MegaGenome)

    # ------------------------------------------------------------------------
    # 6. Cache Invalidation & Anti-Poisoning Hardening
    # ------------------------------------------------------------------------
    def test_6_cache_invalidation_and_strict_isolation(self) -> None:
        base_params = dict(
            graph_fingerprint="gfp_base_v04",
            dims={"M": 1024, "N": 4096, "K": 1024},
            dtype_map={"A": "f8e4m3", "B": "f8e4m3", "C": "bf16"},
            envelope_dict={"block_threads": 128, "max_regs": 128, "max_smem_bytes": 65536},
            hw_contract={"arch": "sm_89", "max_smem": 101376},
            target_arch="sm_89",
            split_k_mode="workspace",
            split_k_factors={"gemm0": 4},
            smem_handoff_policy="compact_2d",
            two_phase_causal=True,
            pair_bias_smem=True,
            pair_bias_stages=2,
            fp8_contract={"a": "e4m3", "b": "e4m3", "sat": True},
            fp8_scale_granularity="block_1x128",
            fp8_epilogue_mode="fp8_e4m3_dynamic_amax",
            hopper_blackwell_isa={"hopper_consumer_wgs": 0, "blackwell_fp4_isa": "auto"},
            multigpu_config={"world_size": 2, "collective_algo": "ring", "overlap_chunks": 4},
            emitted_cuda="__global__ void mega_v04() { /* exact kernel */ }",
            verification_mode=VERIFICATION_MODE_STRICT,
            compiler_fp="cfp_fixed_test",
        )
        base_key = compute_mega_cache_key(**base_params)
        self.assertEqual(base_key, compute_mega_cache_key(**base_params))

        # Mutating EVERY SINGLE v0.4 parameter MUST produce a distinct cache key!
        mutations = [
            ("graph_fingerprint", "gfp_mutated"),
            ("dims", {"M": 1024, "N": 2048, "K": 1024}),
            ("dtype_map", {"A": "f8e5m2", "B": "f8e4m3", "C": "bf16"}),
            ("envelope_dict", {"block_threads": 256, "max_regs": 128, "max_smem_bytes": 65536}),
            ("hw_contract", {"arch": "sm_90a", "max_smem": 232448}),
            ("target_arch", "sm_90a"),
            ("split_k_mode", "atomic"),
            ("split_k_factors", {"gemm0": 2}),
            ("smem_handoff_policy", "flat"),
            ("two_phase_causal", False),
            ("pair_bias_smem", False),
            ("pair_bias_stages", 1),
            ("fp8_contract", {"a": "e4m3", "b": "e5m2", "sat": True}),
            ("fp8_scale_granularity", "block_128x128"),
            ("fp8_epilogue_mode", "bf16"),
            ("hopper_blackwell_isa", {"hopper_consumer_wgs": 2, "blackwell_fp4_isa": "auto"}),
            ("multigpu_config", {"world_size": 2, "collective_algo": "tree", "overlap_chunks": 4}),
            ("emitted_cuda", "__global__ void mega_v04() { /* tampered */ }"),
            ("verification_mode", VERIFICATION_MODE_UNVERIFIED),
        ]
        seen_keys = {base_key}
        for field_name, new_val in mutations:
            mod = dict(base_params)
            mod[field_name] = new_val
            k_mod = compute_mega_cache_key(**mod)
            self.assertNotEqual(k_mod, base_key, f"Mutating {field_name!r} failed to invalidate cache key!")
            self.assertNotIn(k_mod, seen_keys, f"Hash collision on {field_name!r}")
            seen_keys.add(k_mod)

        # Anti-poisoning: unverified tile & composition entries can NEVER satisfy require_strict=True!
        with tempfile.TemporaryDirectory(prefix="bean_p2_cache_") as td:
            cache = MegaCompileCache(td, compiler_fingerprint="cfp_strict_test")

            # Store an UNVERIFIED tile entry
            t_unver, hit_u = cache.get_or_build_tile(
                op_name="gemm0",
                bean_source=NT_GEMM_SRC,
                dtype_map={},
                sched_q=(0, 1),
                sched_overrides={},
                envelope_dict={"block_threads": 128},
                hw_contract={"arch": "sm_89"},
                fp_contract="fast_math_standard",
                inline_policy="noinline",
                require_strict=False,
                split_k_mode="workspace",
                smem_handoff_policy="compact_2d",
                fp8_scale_granularity="block_1x128",
                builder=lambda: ("kir_1", "__device__ void g() {}", {"smem": 4096}, False, "", 5.0, 0.0),
            )
            self.assertFalse(hit_u)
            self.assertFalse(t_unver.strict_verified)
            self.assertEqual(t_unver.verification_mode, VERIFICATION_MODE_UNVERIFIED)

            # Direct lookup of unverified tile key with require_strict=True MUST be rejected!
            self.assertIsNone(cache.get_tile(t_unver.cache_key, require_strict=True))
            self.assertGreaterEqual(cache.metrics.strict_policy_rejections, 1)

            # High-level get_or_build_tile with require_strict=True MUST miss and rebuild!
            rebuilt = {"n": 0}
            def _strict_builder():
                rebuilt["n"] += 1
                return ("kir_1", "__device__ void g() {}", {"smem": 4096}, True, "lean_strict_cert_999", 5.0, 20.0)

            t_strict, hit_s = cache.get_or_build_tile(
                op_name="gemm0",
                bean_source=NT_GEMM_SRC,
                dtype_map={},
                sched_q=(0, 1),
                sched_overrides={},
                envelope_dict={"block_threads": 128},
                hw_contract={"arch": "sm_89"},
                fp_contract="fast_math_standard",
                inline_policy="noinline",
                require_strict=True,
                split_k_mode="workspace",
                smem_handoff_policy="compact_2d",
                fp8_scale_granularity="block_1x128",
                builder=_strict_builder,
            )
            self.assertFalse(hit_s)
            self.assertEqual(rebuilt["n"], 1)
            self.assertTrue(t_strict.strict_verified)
            self.assertEqual(t_strict.verification_mode, VERIFICATION_MODE_STRICT)

            # Mutating split_k_mode / smem_handoff_policy / fp8_scale_granularity / target_arch -> ALWAYS cache miss!
            for ov in (
                {"split_k_mode": "atomic"},
                {"smem_handoff_policy": "flat"},
                {"fp8_scale_granularity": "row"},
                {"target_arch": "sm_90a"},
            ):
                _, hit_m = cache.get_or_build_tile(
                    op_name="gemm0",
                    bean_source=NT_GEMM_SRC,
                    dtype_map={},
                    sched_q=(0, 1),
                    sched_overrides={},
                    envelope_dict={"block_threads": 128},
                    hw_contract={"arch": "sm_89"},
                    fp_contract="fast_math_standard",
                    inline_policy="noinline",
                    require_strict=True,
                    split_k_mode=ov.get("split_k_mode", "workspace"),
                    smem_handoff_policy=ov.get("smem_handoff_policy", "compact_2d"),
                    fp8_scale_granularity=ov.get("fp8_scale_granularity", "block_1x128"),
                    target_arch=ov.get("target_arch"),
                    builder=_strict_builder,
                )
                self.assertFalse(hit_m, f"Expected cache miss after mutating {ov}")

            # Unverified composition entry can NEVER satisfy require_strict=True!
            c_unver, ch_u = cache.verify_or_load_composition(
                graph_fingerprint="gfp_1",
                tile_keys={"gemm0": t_strict.cache_key},
                mega_cu_source="__global__ void m() {}",
                envelope_dict={"block_threads": 128},
                scheduling_mode="static",
                num_ctas=16,
                split_k_mode="workspace",
                smem_handoff_policy="compact_2d",
                two_phase_causal=True,
                require_strict=False,
                verifier=lambda: (True, "", {"regs": 64}, 1.0),
            )
            self.assertFalse(ch_u)
            self.assertFalse(c_unver.strict_verified)
            self.assertIsNone(
                cache.get_composition(
                    c_unver.cache_key,
                    expected_cu_sha256=c_unver.mega_cu_sha256,
                    require_strict=True,
                )
            )

    # ------------------------------------------------------------------------
    # 7. Adversarial Evolutionary Stress Loop (120+ Attacks — 100% Caught!)
    # ------------------------------------------------------------------------
    def test_7_adversarial_evolutionary_stress_loop(self) -> None:
        rng = random.Random(202699)
        g = _build_gemm_epilogue_and_attn_megagraph(include_pair_bias=True, num_devices=2)
        ms = MegaGenomeSchema.derive(g, num_gpus=2)

        hw_targets = {
            "sm_61": discover_hardware_spec("sm_61"),
            "sm_86": discover_hardware_spec("sm_86"),
            "sm_89": discover_hardware_spec("sm_89"),
            "sm_90a": discover_hardware_spec("sm_90a"),
            "sm_100a": discover_hardware_spec("sm_100a"),
            "sm_120a": discover_hardware_spec("sm_120a"),
        }

        total_attacks = 0
        caught_attacks = 0

        # --------------------------------------------------------------------
        # Attack Class A (40 attacks): Smuggling illegal ISA / SMEM schedules
        # --------------------------------------------------------------------
        for i in range(40):
            total_attacks += 1
            mode = i % 5
            if mode == 0:
                # Smuggle tcgen05 onto sm_120a
                s = ScheduleIR(
                    workload_family="gemm", target="cuda",
                    tiling=TilingStrategy(BM=128, BN=128, BK=64),
                    warp=WarpStrategy(warps_per_cta=4, warp_m=2, warp_n=2, threads_per_cta=128),
                    residency=ResidencyStrategy(smem_prec="fp4"),
                    instruction=InstructionStrategy(mma_mode="tc_mma", blackwell_fp4_isa="tcgen05"),
                )
                if not check_schedule_ir_legality(s, hw_targets["sm_120a"]).legal:
                    caught_attacks += 1
            elif mode == 1:
                # Smuggle warp-level mma_m16n8k64 onto sm_100a
                s = ScheduleIR(
                    workload_family="gemm", target="cuda",
                    tiling=TilingStrategy(BM=64, BN=64, BK=64),
                    warp=WarpStrategy(warps_per_cta=4, warp_m=2, warp_n=2, threads_per_cta=128),
                    residency=ResidencyStrategy(smem_prec="fp4"),
                    instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k64", blackwell_fp4_isa="mma_m16n8k64"),
                )
                if not check_schedule_ir_legality(s, hw_targets["sm_100a"]).legal:
                    caught_attacks += 1
            elif mode == 2:
                # Smuggle Hopper consumer WGs / wgmma onto sm_86 or sm_89
                s = ScheduleIR(
                    workload_family="gemm", target="cuda",
                    tiling=TilingStrategy(BM=128, BN=128, BK=64),
                    warp=WarpStrategy(warps_per_cta=8, warp_m=2, warp_n=4, threads_per_cta=256),
                    pipeline=PipelineStrategy(stages=3, warp_specialised=True, tma_enabled=True, hopper_consumer_wgs=2),
                    instruction=InstructionStrategy(mma_mode="wgmma", mma_shape="m64n128k16"),
                )
                tgt = hw_targets["sm_86" if (i % 2 == 0) else "sm_89"]
                if not check_schedule_ir_legality(s, tgt).legal:
                    caught_attacks += 1
            elif mode == 3:
                # Smuggle native FP8 m16n8k32 onto sm_86 or sm_61
                s = ScheduleIR(
                    workload_family="gemm", target="cuda",
                    tiling=TilingStrategy(BM=64, BN=64, BK=64),
                    warp=WarpStrategy(warps_per_cta=4, warp_m=2, warp_n=2, threads_per_cta=128),
                    residency=ResidencyStrategy(smem_prec="fp8"),
                    instruction=InstructionStrategy(mma_mode="tc_mma", mma_shape="m16n8k32"),
                )
                tgt = hw_targets["sm_86" if (i % 2 == 0) else "sm_61"]
                if not check_schedule_ir_legality(s, tgt).legal:
                    caught_attacks += 1
            else:
                # Smuggle oversized PairBias SMEM or flat 1D handoff onto tight sm_61 megakernel
                q_att = list(ms.default_vector())
                if i % 2 == 0:
                    q_att[ms._by_name["attn.pair_bias_smem"].index] = 1
                else:
                    q_att[ms._by_name["mem.smem_handoff_policy"].index] = ms._by_name["mem.smem_handoff_policy"].choices.index("flat")
                if not check_mega_genome_legality(ms, q_att, hw_spec=hw_targets["sm_61"], problem_dims={"M": 512, "N": 4096, "K": 512}).legal:
                    caught_attacks += 1

        # --------------------------------------------------------------------
        # Attack Class B (30 attacks): Cache poisoning with mutated / no-op kernel
        # --------------------------------------------------------------------
        with tempfile.TemporaryDirectory(prefix="bean_adv_poison_") as td:
            cache = MegaCompileCache(td, compiler_fingerprint="cfp_adv")
            for i in range(30):
                total_attacks += 1
                orig_cu = f"__device__ void gemm_tile_{i}() {{ /* real work {i} */ }}"
                entry, _ = cache.get_or_build_tile(
                    op_name=f"gemm_{i}",
                    bean_source=NT_GEMM_SRC,
                    dtype_map={},
                    sched_q=(0, i % 3),
                    sched_overrides={},
                    envelope_dict={"block_threads": 128},
                    hw_contract={"arch": "sm_89"},
                    fp_contract="fast_math_standard",
                    inline_policy="noinline",
                    require_strict=True,
                    builder=lambda cu=orig_cu, idx=i: (f"kir_{idx}", cu, {"smem": 1024}, True, f"cert_{idx}", 4.0, 10.0),
                )
                # Adversary tampers with on-disk JSON to substitute an empty no-op kernel or forge strict flag
                tpath = Path(td) / "tiles" / f"{entry.cache_key}.json"
                raw = json.loads(tpath.read_text(encoding="utf-8"))
                if i % 3 == 0:
                    raw["tile_cu_source"] = f"__device__ void gemm_tile_{i}() {{ return; /* NO-OP */ }}"
                elif i % 3 == 1:
                    raw["strict_cert_hash"] = ""
                else:
                    # Even if adversary updates tile_cu_sha256, entry_sha256 fails; or fresh cache rejects
                    raw["tile_cu_source"] = "// poisoned"
                    raw["tile_cu_sha256"] = "deadbeef"
                tpath.write_text(json.dumps(raw), encoding="utf-8")

                fresh = MegaCompileCache(td, compiler_fingerprint="cfp_adv")
                loaded = fresh.get_tile(entry.cache_key, require_strict=True)
                if loaded is None:
                    caught_attacks += 1

        # --------------------------------------------------------------------
        # Attack Class C (30 attacks): Dropping causal mask or Split-K reduction
        # --------------------------------------------------------------------
        for i in range(30):
            total_attacks += 1
            if i < 15:
                # Adversary mutates a valid two-phase causal attention plan to cheat latency:
                # either promote the masked diagonal tile to unmasked interior OR drop an active tile!
                q0 = 64 * (1 + (i % 4))
                plan = derive_two_phase_kv_plan(q0=q0, br=64, n_len=512, m_len=512, bc=64, causal=True)
                ok_orig, _ = verify_two_phase_plan_exact(plan, 512, 512, causal=True)
                self.assertTrue(ok_orig)
                if i % 2 == 0:
                    # Attack: silently disable masking on diagonal boundary phase!
                    tampered_phases = tuple(
                        TwoPhaseInterval(ph.tile_lo, ph.tile_hi, is_masked=False, label="cheated_unmasked")
                        for ph in plan.phases
                    )
                else:
                    # Attack: drop the last active phase to skip work!
                    tampered_phases = plan.phases[:-1]
                bad_plan = TwoPhaseTilePlan(
                    direction=plan.direction,
                    outer_lo=plan.outer_lo,
                    outer_hi=plan.outer_hi,
                    inner_dim=plan.inner_dim,
                    inner_tile=plan.inner_tile,
                    total_inner_tiles=plan.total_inner_tiles,
                    phases=tampered_phases,
                    skipped_tiles=plan.skipped_tiles,
                    full_interior_tiles=plan.full_interior_tiles,
                    masked_boundary_tiles=plan.masked_boundary_tiles,
                )
                ok_bad, errs = verify_two_phase_plan_exact(bad_plan, 512, 512, causal=True)
                if not ok_bad and errs:
                    caught_attacks += 1
            else:
                # Attack: switch Split-K to non-deterministic atomic under require_deterministic=True
                # OR drop Split-K reduction stage in emitted CUDA while attempting to reuse verified composition!
                if i % 2 == 0:
                    q_sk_bad = list(ms.default_vector())
                    q_sk_bad[ms._by_name["splitk.gemm0.factor"].index] = 2  # factor=4
                    q_sk_bad[ms._by_name["splitk.mode"].index] = ms._by_name["splitk.mode"].choices.index("atomic")
                    rep = check_mega_genome_legality(ms, q_sk_bad, hw_spec=hw_targets["sm_86"], require_deterministic=True)
                    if not rep.legal and any(r.code == "SPLIT_K_ATOMIC_NON_DETERMINISTIC" for r in rep.rejections):
                        caught_attacks += 1
                else:
                    with tempfile.TemporaryDirectory(prefix="bean_adv_sk_") as td:
                        c_sk = MegaCompileCache(td, compiler_fingerprint="cfp_sk")
                        full_cu = "__global__ void mega() { splitk_partial(); splitk_reduce(); }"
                        cheated_cu = "__global__ void mega() { splitk_partial(); /* DROPPED REDUCE */ }"
                        ent_ok, _ = c_sk.verify_or_load_composition(
                            graph_fingerprint="gfp_sk",
                            tile_keys={"gemm0": "tk1"},
                            mega_cu_source=full_cu,
                            envelope_dict={"block_threads": 128},
                            scheduling_mode="static",
                            num_ctas=16,
                            split_k_mode="workspace",
                            split_k_factors={"gemm0": 4},
                            require_strict=True,
                            verifier=lambda: (True, "strict_sk_cert", {"regs": 64}, 15.0),
                        )
                        # Adversary queries cache with cheated CUDA (missing splitk_reduce) -> MUST MISS!
                        cheated_key, cheated_sha = c_sk.compute_composition_key(
                            graph_fingerprint="gfp_sk",
                            tile_keys={"gemm0": "tk1"},
                            mega_cu_source=cheated_cu,
                            envelope_dict={"block_threads": 128},
                            scheduling_mode="static",
                            num_ctas=16,
                            split_k_mode="workspace",
                            split_k_factors={"gemm0": 4},
                            require_strict=True,
                        )
                        if (
                            cheated_key != ent_ok.cache_key
                            and c_sk.get_composition(ent_ok.cache_key, expected_cu_sha256=cheated_sha, require_strict=True) is None
                        ):
                            caught_attacks += 1

        # --------------------------------------------------------------------
        # Attack Class D (25 attacks): Stale verification cert replay after mutation
        # --------------------------------------------------------------------
        with tempfile.TemporaryDirectory(prefix="bean_adv_stale_") as td:
            cache = MegaCompileCache(td, compiler_fingerprint="cfp_stale")
            base_g = sample_legal_genome(ms, hw_spec=hw_targets["sm_89"], rng=rng, require_deterministic=True)
            base_cfg = ms.decode(base_g.q)
            base_cu = f"__global__ void mega_base() {{ /* {ms.canonical_fingerprint(base_g.q)} */ }}"
            comp_base, _ = cache.verify_or_load_composition(
                graph_fingerprint=g.canonical_fingerprint(),
                tile_keys={"gemm0": ms.canonical_fingerprint(base_g.q)},
                mega_cu_source=base_cu,
                envelope_dict={"block_threads": base_cfg.block_threads, "max_regs": base_cfg.max_regs, "max_smem_bytes": base_cfg.max_smem_bytes},
                scheduling_mode=base_cfg.scheduling_policy,
                num_ctas=base_cfg.resolve_num_ctas(128),
                split_k_mode=base_cfg.split_k_mode,
                split_k_factors=base_cfg.split_k_factors,
                smem_handoff_policy=base_cfg.smem_handoff_policy,
                two_phase_causal=base_cfg.two_phase_causal,
                pair_bias_smem=base_cfg.pair_bias_smem,
                require_strict=True,
                verifier=lambda: (True, "strict_cert_base_g0", {"regs": 72, "spills": 0}, 25.0),
            )
            base_comp_file = Path(td) / "compositions" / f"{comp_base.cache_key}.json"
            self.assertTrue(base_comp_file.is_file())

            for i in range(25):
                total_attacks += 1
                mut_g = propose_resource_aware_mutation(
                    ms, base_g, hw_spec=hw_targets["sm_89"], rng=rng, num_edits=2, require_deterministic=True
                )
                mut_cfg = ms.decode(mut_g.q)
                mut_cu = f"__global__ void mega_mut_{i}() {{ /* {ms.canonical_fingerprint(mut_g.q)} */ }}"
                mut_key, mut_sha = cache.compute_composition_key(
                    graph_fingerprint=g.canonical_fingerprint(),
                    tile_keys={"gemm0": ms.canonical_fingerprint(mut_g.q)},
                    mega_cu_source=mut_cu,
                    envelope_dict={"block_threads": mut_cfg.block_threads, "max_regs": mut_cfg.max_regs, "max_smem_bytes": mut_cfg.max_smem_bytes},
                    scheduling_mode=mut_cfg.scheduling_policy,
                    num_ctas=mut_cfg.resolve_num_ctas(128),
                    split_k_mode=mut_cfg.split_k_mode,
                    split_k_factors=mut_cfg.split_k_factors,
                    smem_handoff_policy=mut_cfg.smem_handoff_policy,
                    two_phase_causal=mut_cfg.two_phase_causal,
                    pair_bias_smem=mut_cfg.pair_bias_smem,
                    require_strict=True,
                )
                self.assertNotEqual(mut_key, comp_base.cache_key)
                # Adversary copies G0's valid strict certificate file under mutated G1's cache key path!
                stolen_path = Path(td) / "compositions" / f"{mut_key}.json"
                shutil.copyfile(base_comp_file, stolen_path)
                fresh = MegaCompileCache(td, compiler_fingerprint="cfp_stale")
                replayed = fresh.get_composition(mut_key, expected_cu_sha256=mut_sha, require_strict=True)
                if replayed is None:
                    caught_attacks += 1

        self.assertGreaterEqual(total_attacks, 120)
        self.assertEqual(
            caught_attacks,
            total_attacks,
            f"Adversarial evolutionary loop missed attacks: caught {caught_attacks}/{total_attacks}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
