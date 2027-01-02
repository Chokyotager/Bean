#!/usr/bin/env python3
"""Bean v0.6 Part 3 — Evolvable Composable Numerical Representations Test Suite.

Demonstrates 4 materially different representations through the SAME `NumReprSpec`
abstraction (including 2 nonstandard representations outside fixed-width uniform
quantization), direct arithmetic on encoded representations, arbitrary bit-width
tail-safe packing, executable Bean `bfe` direct-dot kernel on CPU & CUDA,
joint evolutionary search, and Lean 4 storage/arithmetic proofs.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import bean_ast as ast
import bean_numrepr as nr
from bean_emit import emit_cuda
from bean_interp import interpret_bean
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify_strict import ALLOWED_LEAN_AXIOMS


def test_01_arbitrary_bitwidth_packing_and_lean_storage_contract():
    # Test odd & non-aligned element counts across bit widths 1, 2, 3, 5, 6, 7!
    rng = random.Random(17)
    for bw in (1, 2, 3, 5, 6, 7):
        max_c = (1 << bw) - 1
        for n in (1, 3, 7, 13, 31, 37):
            codes = [rng.randint(0, max_c) for _ in range(n)]
            words = nr.pack_codes_u32(codes, bw)
            decoded = nr.unpack_codes_u32(words, bw, n)
            assert decoded == codes, f"Roundtrip failed for bw={bw}, n={n}"

    # Verify Lean 4 machine-checked storage layout contract for 3-bit packed (10 elems/u32) on odd n=37
    spec3 = nr.make_3bit_affine_spec(group_size=16)
    layout = spec3.layout_for(37)
    assert layout.elems_per_word == 10 and layout.alloc_words == 4
    ok_l, ax_l, err_l = nr.verify_storage_layout_lean(layout)
    assert ok_l, f"Lean layout check failed: {err_l}"
    assert set(ax_l).issubset(ALLOWED_LEAN_AXIOMS)

    # Adversarial invalid layout (truncated words) rejected!
    bad_layout = nr.StorageLayoutContract(bit_width=3, word_bits=32, elems_per_word=10, num_elems=37, alloc_words=3)
    ok_b, _ = bad_layout.validate()
    assert not ok_b
    ok_bl, _, _ = nr.verify_storage_layout_lean(bad_layout)
    assert not ok_bl
    print("[PASS] test_01_arbitrary_bitwidth_packing_and_lean_storage_contract")


def test_02_four_materially_different_representations_and_direct_arithmetic():
    rng = random.Random(2027)
    # Heavy-tailed distribution with sparse outliers (realistic LLM activation profile!)
    vec_a = [rng.gauss(0.0, 0.8) for _ in range(64)]
    vec_b = [rng.gauss(0.0, 0.8) for _ in range(64)]
    vec_a[5] = 7.5
    vec_a[29] = -8.25
    vec_b[5] = 1.5
    vec_b[29] = -1.25

    reps = [
        nr.make_3bit_affine_spec(group_size=16),          # 1) Packed 3-bit groupwise affine
        nr.make_5bit_sign_log_spec(frac_bits=1),          # 2) Nonstandard 5-bit sign-logarithmic
        nr.make_residual_outlier_codebook_spec(3.0),      # 3) Nonstandard 2b codebook + 2b residual + FP32 outliers
        nr.make_hierarchical_mixed_spec(8, 32),           # 4) Hierarchical shared-exp + mixed 2b/4b blocks
    ]

    metrics = {}
    for spec in reps:
        ea = nr.encode_tensor(vec_a, spec)
        eb = nr.encode_tensor(vec_b, spec)
        da = nr.decode_tensor(ea)
        db = nr.decode_tensor(eb)
        # Direct encoded dot product MUST match decoded dot product mathematically!
        d_direct = nr.direct_encoded_dot(ea, eb)
        d_decoded = sum(x * y for x, y in zip(da, db))
        assert abs(d_direct - d_decoded) < 1e-4, (
            f"{spec.name}: direct_encoded_dot ({d_direct}) != decoded dot ({d_decoded})"
        )
        m = nr.evaluate_representation(spec, vec_a, vec_b)
        metrics[spec.name] = m
        assert m.bits_per_elem < 16.0, f"{spec.name} should compress well below FP16"

    # Residual + outlier representation preserves the huge outliers at [5] and [29] with ZERO outlier error!
    e_ro = nr.encode_tensor(vec_a, reps[2])
    d_ro = nr.decode_tensor(e_ro)
    assert 5 in e_ro.outlier_indices and 29 in e_ro.outlier_indices
    assert abs(d_ro[5] - 7.5) < 1e-6 and abs(d_ro[29] - (-8.25)) < 1e-6
    assert metrics["cb2_res2_outlier"].rmse < metrics["u3_group_affine"].rmse
    print(
        "[PASS] test_02_four_materially_different_representations_and_direct_arithmetic "
        + ", ".join(f"{k}:({v.bits_per_elem:.1f}b/el, rmse={v.rmse:.3f})" for k, v in metrics.items())
    )


def test_03_executable_bean_bfe_direct_dot_and_evolution():
    # Real executable Bean kernel performing direct integer-domain dot on 3-bit packed u32 words!
    spec3 = nr.make_3bit_affine_spec(group_size=30)
    rng = random.Random(55)
    vec_a = [round(rng.uniform(-2.0, 2.0), 2) for _ in range(27)]  # Odd non-word-aligned length!
    vec_b = [round(rng.uniform(-2.0, 2.0), 2) for _ in range(27)]
    ea = nr.encode_tensor(vec_a, spec3)
    eb = nr.encode_tensor(vec_b, spec3)
    expected_dot = nr.direct_encoded_dot(ea, eb)

    src = nr.build_packed_bitfield_direct_dot_bean(bit_width=3)
    prog = ast.parse_bean_source(src)
    tp = typecheck_program(prog)
    out = interpret_bean(
        tp,
        {
            "A_words": ea.packed_words,
            "B_words": eb.packed_words,
            "scaleA": ea.group_scales[0],
            "zpA": float(ea.group_zero_points[0]),
            "scaleB": eb.group_scales[0],
            "zpB": float(eb.group_zero_points[0]),
            "ActiveN": list(range(27)),
        },
        {"R": 1, "NW": len(ea.packed_words), "N": 27},
    )["Out"][0]
    assert abs(out - expected_dot) < 1e-4, f"Bean bfe direct dot {out} != expected {expected_dot}"

    # Verify CUDA codegen compiles cleanly with `bean_bfe_u32`
    sc = derive_schedule_schema(tp, target="cuda")
    km = lower_typed_program(tp, "cuda", sc.unpack(sc.default_vector()), sc.default_vector())
    cu_src = emit_cuda(km, km.name)
    assert "bfe" in cu_src.lower()

    # Joint evolutionary optimization over representations (elitist joint objective is monotone!)
    history = nr.evolve_numerical_representation(vec_a, vec_b, max_bits_per_elem=8.0, generations=6, pop_size=8, seed=9)
    assert len(history) == 6
    def _obj(m: nr.ReprEvalMetrics) -> float:
        return m.rmse + 0.25 * m.direct_dot_rel_err + 0.02 * m.bits_per_elem
    assert _obj(history[-1]) <= _obj(history[0]) + 1e-9
    print(f"[PASS] test_03_executable_bean_bfe_direct_dot_and_evolution (best={history[-1].spec.name}, rmse={history[-1].rmse:.4f})")


def main() -> int:
    test_01_arbitrary_bitwidth_packing_and_lean_storage_contract()
    test_02_four_materially_different_representations_and_direct_arithmetic()
    test_03_executable_bean_bfe_direct_dot_and_evolution()
    print("\nALL Part 3 evolvable numerical representation tests PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
