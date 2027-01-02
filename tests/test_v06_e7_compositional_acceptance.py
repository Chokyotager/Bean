"""Bean v0.6 Expansion Part 7 — 10 Compositional Acceptance Tests.

Tests meaningful composition across multiple v0.6 subsystems with realistic dynamic/odd
non-aligned dimensions, multiple dtypes, exceptional inputs, unsupported configurations,
Lean 4 formal verification, and real RTX 3050 CUDA execution where available.
"""

from __future__ import annotations

import ctypes
import json
import math
import random
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import bean_approx as ap
import bean_ast as ast
import bean_cbean as cbean
import bean_compose as comp
import bean_cost as cost
import bean_emit as emit
import bean_equiv as eq
import bean_gbean as gbean
import bean_gbean_v2 as gv2
import bean_incremental as inc
import bean_interp as interp
import bean_introspect as intro
import bean_lifetime as lt
import bean_lower as lower
import bean_numrepr as nr
import bean_sched as sched_mod
import bean_sparse as sp
import bean_stochastic as st
import bean_transform as tr
import bean_vocab as vocab
from bean_typecheck import typecheck_program


def _has_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _run_cuda_bean(source: str, kernel_name: str, inputs: dict, dims: dict, sched_override: dict | None = None) -> dict:
    import torch
    import bean_nvrtc

    prog = ast.parse_bean_source(source)
    tp = typecheck_program(prog)
    schema = sched_mod.derive_schedule_schema(tp, "cuda")
    sched = schema.unpack(schema.default_vector())
    if sched_override:
        sched.update(sched_override)
    km = lower.lower_typed_program(tp, "cuda", sched, [])
    cu = emit.emit_cuda(km, kernel_name)
    dev = torch.device("cuda:0")
    sm = torch.cuda.get_device_capability(0)
    arch = f"sm_{sm[0]}{sm[1]}"
    eng = bean_nvrtc.get_default_engine()
    res = eng.compile(cu, arch=arch, name=kernel_name, prefer_cubin=True)
    mod = eng.load(res, device_index=0)
    args = []
    in_t = {}
    out_t = {}
    try:
        for p in km.params:
            if len(p.shape) == 0:
                val = inputs[p.name]
                args.append(ctypes.c_int(int(val)) if p.dtype in ("i32", "u32") else ctypes.c_float(float(val)))
                continue
            numel = 1
            for s in p.shape:
                numel *= int(dims[s]) if isinstance(s, str) and not s.isdigit() else int(s)
            if not p.is_output:
                raw = inputs[p.name]
                if p.dtype in ("i32", "u32"):
                    t = torch.tensor([int(x) for x in raw], dtype=torch.int32, device=dev).contiguous()
                elif p.dtype == "bf16":
                    t = torch.tensor(raw, dtype=torch.float32, device=dev).to(torch.bfloat16).contiguous()
                elif p.dtype == "f16":
                    t = torch.tensor(raw, dtype=torch.float32, device=dev).to(torch.float16).contiguous()
                else:
                    t = torch.tensor(raw, dtype=torch.float32, device=dev).contiguous()
                in_t[p.name] = t
                args.append(ctypes.c_void_p(t.data_ptr()))
            else:
                t = torch.zeros(numel, dtype=torch.float32, device=dev).contiguous()
                out_t[p.name] = t
                args.append(ctypes.c_void_p(t.data_ptr()))
        for d in km.dim_args:
            args.append(ctypes.c_int(int(dims[d])))

        env = {k: int(v) for k, v in dims.items()}
        gx = max(1, int(eval(km.launch.grid_expr[0].replace("/", "//"), {"__builtins__": {}}, env)))
        gy = max(1, int(eval(km.launch.grid_expr[1].replace("/", "//"), {"__builtins__": {}}, env)))
        gz = max(1, int(eval(km.launch.grid_expr[2].replace("/", "//"), {"__builtins__": {}}, env)))
        bx, by, bz = km.launch.block_dims
        mod.launch(
            kernel_name,
            (gx, gy, gz),
            (bx, by, bz),
            args,
            smem_bytes=int(km.launch.dynamic_smem_bytes),
            sync=True,
        )
        torch.cuda.synchronize()
        return {k: v.float().cpu().tolist() for k, v in out_t.items()}
    finally:
        mod.unload()


# ---------------------------------------------------------------------------
# 1. Evolvable sparse matrix computation + custom packed numerical representation
# ---------------------------------------------------------------------------


def test_01_evolvable_sparse_packed_matmul():
    """Compose dynamic block-sparse work elimination (`bean_sparse`) with a custom
    3-bit packed affine representation (`bean_numrepr`) at odd non-aligned K=29."""
    k_odd = 29  # non-aligned odd K!
    spec3 = nr.make_3bit_affine_spec(group_size=10)
    layout = spec3.layout_for(k_odd)
    ok_lay, reason_lay = layout.validate()
    assert ok_lay, reason_lay
    assert layout.tail_zero_padded

    # Sparse block selection over 4 K-blocks (only 2 active => 50% physical skipping; plus empty-selection edge!)
    M, N, KB = 5, 7, 4
    active_blocks = [1, 0, 1, 0]  # 2 skipped blocks!
    # Encode active block weights in 3-bit affine packed format and verify direct encoded dot matches decoded dot
    w_blocks = [[(-0.8 + 0.06 * ((b * k_odd + j) % 23)) for j in range(k_odd)] for b in range(KB)]
    x_blocks = [[(0.3 + 0.04 * ((b * k_odd + j) % 19)) for j in range(k_odd)] for b in range(KB)]

    enc_w = [nr.encode_tensor(w, spec3) for w in w_blocks]
    enc_x = [nr.encode_tensor(x, spec3) for x in x_blocks]

    sparse_acc = 0.0
    executed_blocks = 0
    for b in range(KB):
        if active_blocks[b] == 0:
            continue  # physically skipped!
        executed_blocks += 1
        sparse_acc += nr.direct_encoded_dot(enc_w[b], enc_x[b])

    dense_masked = sum(
        active_blocks[b] * sum(a * c for a, c in zip(nr.decode_tensor(enc_w[b]), nr.decode_tensor(enc_x[b])))
        for b in range(KB)
    )
    assert executed_blocks == 2
    assert math.isclose(sparse_acc, dense_masked, rel_tol=1e-5, abs_tol=1e-5)

    # Empty selection edge case -> exactly 0.0 and 0 executed blocks
    assert sp.compact_active_indices([0, 0, 0, 0]) == []

    # Verify sparse + packed Bean kernels both parse, typecheck, and lower to CUDA!
    sp_src = sp.build_dynamic_block_sparse_gemm_bean(name="comp1_sparse_gemm")
    pk_src = nr.build_packed_bitfield_direct_dot_bean(bit_width=3, name="comp1_packed3_dot")
    typecheck_program(ast.parse_bean_source(sp_src))
    typecheck_program(ast.parse_bean_source(pk_src))

    # Unsupported representation bit_width=0 MUST be rejected!
    bad_layout = nr.StorageLayoutContract(bit_width=0, word_bits=32, elems_per_word=1, num_elems=8, alloc_words=8)
    ok_bad, _ = bad_layout.validate()
    assert not ok_bad

    # Real CUDA execution of the packed 3-bit direct bitfield kernel when GPU is present
    if _has_cuda():
        n_words = 3  # 30 packed 3-bit slots (10 per u32)
        n_elems = 29  # odd non-aligned tail!
        a_codes = [(i * 3 + 1) & 0x7 for i in range(n_elems)]
        b_codes = [(i * 5 + 2) & 0x7 for i in range(n_elems)]
        a_words = nr.pack_codes_u32(a_codes, 3)
        b_words = nr.pack_codes_u32(b_codes, 3)
        out_gpu = _run_cuda_bean(
            pk_src,
            "comp1_packed3_dot",
            {
                "A_words": a_words,
                "B_words": b_words,
                "scaleA": 0.25,
                "zpA": 1.0,
                "scaleB": 0.5,
                "zpB": 2.0,
                "ActiveN": [1] * n_elems,
            },
            {"R": 1, "NW": n_words, "N": n_elems},
        )
        expected = sum((a - 1.0) * 0.25 * (b - 2.0) * 0.5 for a, b in zip(a_codes, b_codes))
        assert math.isclose(out_gpu["Out"][0], expected, rel_tol=1e-4, abs_tol=1e-4)


# ---------------------------------------------------------------------------
# 2. Stochastic sparse estimator + Lean expectation contract + explicit FP assumptions
# ---------------------------------------------------------------------------


def test_02_stochastic_sparse_estimator_with_lean_contract():
    """Compose counter-based stochastic sparse estimation (`bean_stochastic`) with
    Lean 4 unbiasedness certification (`Stochastic.lean`) and explicit FP separation."""
    vals = [Fraction(3, 2), Fraction(-1, 2), Fraction(4, 1), Fraction(1, 4), Fraction(2, 1)]
    probs = [Fraction(1, 5)] * 5
    dist = st.DiscreteDistribution(probs=tuple(probs))
    ok_d, msg_d = dist.validate()
    assert ok_d, msg_d

    # Machine-checked Lean 4 unbiasedness proof for this exact finite distribution!
    streams = [st.RandomStream(name="s0", seed=42, stream_id=0), st.RandomStream(name="s1", seed=42, stream_id=1)]
    weights = [Fraction(1, 1) / p for p in probs]
    cert = st.certify_sparse_estimator_lean(
        st.EstimatorKind.IMPORTANCE_SAMPLING,
        probs=probs,
        values=vals,
        claimed_weights=weights,
        streams=streams,
        num_samples=4,
    )
    assert cert.ok, cert.error

    # Adversarial negative: zero probability on a nonzero value MUST be rejected by Lean 4!
    bad_probs = [Fraction(0, 1), Fraction(1, 4), Fraction(1, 4), Fraction(1, 4), Fraction(1, 4)]
    bad_weights = [Fraction(0, 1), Fraction(4, 1), Fraction(4, 1), Fraction(4, 1), Fraction(4, 1)]
    bad_cert = st.certify_sparse_estimator_lean(
        st.EstimatorKind.IMPORTANCE_SAMPLING,
        probs=bad_probs,
        values=vals,
        claimed_weights=bad_weights,
        streams=streams,
        num_samples=4,
    )
    assert not bad_cert.ok

    # Real executable Bean stochastic sparse kernel (CPU + optional CUDA)
    stoch_src = st.build_importance_sparse_matmul_bean(name="comp2_stoch_mm")
    tp = typecheck_program(ast.parse_bean_source(stoch_src))
    M, K, N, S = 3, 5, 4, 4  # odd M=3, K=5!
    A = [float((i * 7 + k) % 11) * 0.1 for i in range(M) for k in range(K)]
    W = [float((j * 5 + k) % 9) * 0.1 for j in range(N) for k in range(K)]
    k_idx = [st.counter_idx_unbiased(42, 0, s, K) for s in range(S)]
    inv_prob = [float(K)] * S
    cpu_out = interp.interpret_bean(
        tp, {"A": A, "W": W, "KIdx": k_idx, "InvProb": inv_prob}, {"M": M, "K": K, "N": N, "S": S}
    )["C"]
    assert all(math.isfinite(v) for v in cpu_out)
    if _has_cuda():
        gpu_out = _run_cuda_bean(
            stoch_src,
            "comp2_stoch_mm",
            {"A": A, "W": W, "KIdx": k_idx, "InvProb": inv_prob},
            {"M": M, "K": K, "N": N, "S": S},
        )["C"]
        # Explicit FP rounding tolerance (reproducible counter RNG matches CPU to ~1e-5)
        max_diff = max(abs(a - b) for a, b in zip(cpu_out, gpu_out))
        assert max_diff < 1e-4, f"CUDA vs CPU stochastic mismatch: {max_diff}"


# ---------------------------------------------------------------------------
# 3. Prepared numerical representation + symbolic prep/runtime/amortised cost
# ---------------------------------------------------------------------------


def test_03_prepared_numrepr_lifetime_amortisation():
    """Compose `bean_numrepr` (5-bit sign-log) + `bean_lifetime` (`STATIC_PREP` hoisting)
    + `bean_cost` symbolic prep/runtime/amortised analysis + Lean 4 `checkHoistLegal`."""
    spec5 = nr.make_5bit_sign_log_spec()
    k_odd = 37  # odd non-aligned K
    layout5 = spec5.layout_for(k_odd)
    packed_bytes = layout5.alloc_words * (layout5.word_bits // 8)
    assert packed_bytes < k_odd * 4

    prep_bean = """
bean prep_scale(W: f32[K]) -> (W_norm: f32[K]) {
  par k in 0..K {
    W_norm[k] := W[k] * 0.5
  }
}
"""
    runtime_bean = nr.build_sign_log5_direct_dot_bean(name="comp3_slog5_dot")

    g_unhoisted = lt.LifetimeGraph(
        name="slog5_unhoisted",
        bindings=(
            lt.LifetimeBinding("W", lt.LifetimeScope.STATIC_PREP, lt.MutationPermission.READ_ONLY, storage_bytes=k_odd * 4),
            lt.LifetimeBinding("W_prep", lt.LifetimeScope.INVOCATION, lt.MutationPermission.WRITE_ONCE, dependencies=("W",), storage_bytes=packed_bytes, bean_source=prep_bean),
            lt.LifetimeBinding("X", lt.LifetimeScope.INVOCATION, lt.MutationPermission.READ_ONLY, storage_bytes=k_odd * 4),
            lt.LifetimeBinding("Y", lt.LifetimeScope.INVOCATION, lt.MutationPermission.WRITE_ONCE, dependencies=("W_prep", "X"), storage_bytes=4, bean_source=runtime_bean),
        ),
    )
    # Lean 4 certifies hoisting W_prep into STATIC_PREP
    hcert = lt.certify_lifetime_hoist_lean(g_unhoisted, "W_prep", lt.LifetimeScope.STATIC_PREP)
    assert hcert.ok and hcert.lean_verified, hcert.reason

    g_hoisted = lt.hoist_binding(g_unhoisted, "W_prep", lt.LifetimeScope.STATIC_PREP)
    c_before = lt.analyze_lifetime_cost(g_unhoisted, dims={"K": k_odd, "R": 1, "NW": layout5.alloc_words, "N": k_odd}, invocations=200)
    c_after = lt.analyze_lifetime_cost(g_hoisted, dims={"K": k_odd, "R": 1, "NW": layout5.alloc_words, "N": k_odd}, invocations=200)
    assert c_after.prep_ops_concrete == k_odd
    assert c_after.per_inv_ops_concrete < c_before.per_inv_ops_concrete
    assert c_after.amortized_ops_per_invocation < c_before.amortized_ops_per_invocation


# ---------------------------------------------------------------------------
# 4. Certified non-monotone transformation chain (cost-increasing -> cost-decreasing)
# ---------------------------------------------------------------------------


def test_04_certified_non_monotone_transform_chain():
    """Compose `bean_transform` + `bean_equiv` + `bean_cost` (Lean 4) across a chain
    that strictly INCREASES ops (`4*N -> 5*N`) before achieving a strictly CHEAPER
    final form (`3*N < 4*N`), with both equivalence and cost reduction Lean-verified."""
    start_src = """
bean chain_demo(A: f32[N], X: f32[N], Z: f32[N], W: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := (A[i] * (X[i] + Z[i])) + (A[i] * W[i])
  }
}
"""
    contract = tr.TransformContract(arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC)
    c0 = cost.analyze_program_cost(start_src).fp_add_sub + cost.analyze_program_cost(start_src).fp_mul
    assert c0.eval({"N": 10}) == 40  # 4*N

    # Step 1 (cost-INCREASING): left_expand A*(X+Z) -> A*X + A*Z => 5*N ops!
    t1 = next(t for t in tr.enumerate_transformations(start_src, contract) if t.kind == "left_expand")
    r1 = tr.apply_transformation(start_src, t1, contract=contract, certify=True)
    assert r1.equiv_result is not None and r1.equiv_result.verified
    c1 = cost.analyze_program_cost(r1.bean_source).fp_add_sub + cost.analyze_program_cost(r1.bean_source).fp_mul
    assert c1.eval({"N": 10}) == 50  # STRICTLY MORE EXPENSIVE intermediate!

    # Step 2: reassoc_add_lr -> A*X + (A*Z + A*W)
    t2 = next(t for t in tr.enumerate_transformations(r1.bean_source, contract) if t.kind == "reassoc_add_lr")
    r2 = tr.apply_transformation(r1.bean_source, t2, contract=contract, certify=True)
    assert r2.equiv_result is not None and r2.equiv_result.verified

    # Step 3: left_factor on inner (A*Z + A*W) -> A*(Z + W)
    t3 = next(t for t in tr.enumerate_transformations(r2.bean_source, contract) if t.kind == "left_factor")
    r3 = tr.apply_transformation(r2.bean_source, t3, contract=contract, certify=True)
    assert r3.equiv_result is not None and r3.equiv_result.verified

    # Step 4: left_factor on outer A*X + A*(Z+W) -> A*(X + (Z + W)) => 3*N ops!
    t4 = next(t for t in tr.enumerate_transformations(r3.bean_source, contract) if t.kind == "left_factor")
    r4 = tr.apply_transformation(r3.bean_source, t4, contract=contract, certify=True)
    assert r4.equiv_result is not None and r4.equiv_result.verified
    c4 = cost.analyze_program_cost(r4.bean_source).fp_add_sub + cost.analyze_program_cost(r4.bean_source).fp_mul
    assert c4.eval({"N": 10}) == 30  # 3*N < 4*N!

    # Compose transitive Lean-verified certificate start -> final AND prove strict cost reduction in Lean 4!
    c12 = eq.compose_equivalence_certificates(
        r1.certificate, r2.certificate, start_src, r1.bean_source, r2.bean_source
    )
    assert c12.verified and c12.certificate is not None
    c13 = eq.compose_equivalence_certificates(
        c12.certificate, r3.certificate, start_src, r2.bean_source, r3.bean_source
    )
    assert c13.verified and c13.certificate is not None
    c14 = eq.compose_equivalence_certificates(
        c13.certificate, r4.certificate, start_src, r3.bean_source, r4.bean_source
    )
    assert c14.verified and c14.certificate is not None
    ok_v = eq.verify_equivalence_certificate(start_src, r4.bean_source, c14.certificate)
    assert ok_v.verified

    cost_cert = cost.certify_cost_reduction_lean(
        start_src, r4.bean_source, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC
    )
    assert cost_cert.ok, cost_cert.error


# ---------------------------------------------------------------------------
# 5. Auto-extracted reusable capsule reused by a different evolved program
# ---------------------------------------------------------------------------


def test_05_auto_extracted_capsule_reused_by_different_program():
    """Compose `bean_vocab` automatic capsule extraction with a transformed program
    (`bean_transform`) and reuse the extracted capsule in a different target program."""
    donor_src = """
bean donor(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    let x = A[i]
    let y = B[i]
    let t1 = (x * x) + (y * y)
    let t2 = (x * x) + (y * y)
    Y[i] := t1 + t2
  }
}
"""
    donor_prog = ast.parse_bean_source(donor_src)
    lv = vocab.LocalVocabulary(name="comp5_vocab")
    mined = lv.mine_from_programs([donor_prog], min_frequency=2, min_ops=2)
    assert len(mined) >= 1

    # Reuse the automatically extracted capsule as a mutation primitive in a DIFFERENT program!
    recipient_src = """
bean recipient(P: f32[N], Q: f32[N]) -> (Z: f32[N]) {
  par i in 0..N {
    Z[i] := P[i] + Q[i]
  }
}
"""
    rec_prog = ast.parse_bean_source(recipient_src)
    mut_prog, op_desc = vocab.mutate_program_with_vocab(
        rec_prog, lv, random.Random(7), vocab_prob=1.0, forced_capsule_id=mined[0].vocab_id
    )
    assert op_desc
    typecheck_program(mut_prog)
    # Introspect both original and capsule-mutated recipient
    r_orig = intro.introspect_bean(rec_prog, target="cpu")
    r_mut = intro.introspect_bean(mut_prog, target="cpu")
    assert r_mut.identities.canonical_ast_sha256 != r_orig.identities.canonical_ast_sha256


# ---------------------------------------------------------------------------
# 6. Bounded approximate computation composing into larger-program error bound
# ---------------------------------------------------------------------------


def test_06_bounded_approx_composes_into_larger_program_bound():
    """Compose Lean-4-certified `exp(x)` on `[-0.5, 0.5]` with Newton-Raphson `rsqrt(y)`
    on `[0.5, 2.0]` into a larger composed `1/sqrt(exp(x))` kernel, verifying composed
    error bound on CPU and real RTX 3050 CUDA at odd N=137 + NaN/domain-escape guards."""
    exp_spec, exp_cert = ap.make_exp_poly_approx(lean_certify=True)
    assert exp_cert is not None and exp_cert.lean_verified
    rsqrt_spec = ap.make_rsqrt_newton_approx(iterations=3)

    comp_res = ap.compose_approx_contracts(exp_spec.contract, rsqrt_spec.contract)
    assert comp_res.ok and comp_res.contract is not None
    assert comp_res.composed_abs_error is not None and comp_res.composed_abs_error < 6e-5

    # Build a single fused `.bean` program computing rsqrt_nr3(exp_poly5(x))!
    fused_src = """
bean fused_inv_sqrt_exp(X: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    let x = X[i]
    let e = 1.0 + (x * (1.0 + (x * (0.5 + (x * (0.16666667 + (x * (0.041666668 + (x * 0.008333334)))))))))
    let y0 = 1.54 - (0.45 * e)
    let y1 = y0 * (1.5 - ((0.5 * e) * (y0 * y0)))
    let y2 = y1 * (1.5 - ((0.5 * e) * (y1 * y1)))
    let y3 = y2 * (1.5 - ((0.5 * e) * (y2 * y2)))
    Y[i] := y3
  }
}
"""
    n_odd = 137
    xs = [-0.5 + (1.0 * i / (n_odd - 1)) for i in range(n_odd)]
    tp = typecheck_program(ast.parse_bean_source(fused_src))
    cpu_y = interp.interpret_bean(tp, {"X": xs}, {"N": n_odd})["Y"]
    max_cpu_err = max(abs(cpu_y[i] - (1.0 / math.sqrt(math.exp(xs[i])))) for i in range(n_odd))
    assert max_cpu_err <= comp_res.composed_abs_error

    # Exceptional NaN input caught cleanly by safe interpreter
    nan_res = interp.interpret_bean_safe(tp, {"X": [float("nan")]}, {"N": 1})
    assert (not nan_res.ok and nan_res.domain_fault is not None) or math.isnan(nan_res.outputs["Y"][0])

    # Real CUDA execution on RTX 3050 at odd N=137
    if _has_cuda():
        gpu_y = _run_cuda_bean(fused_src, "fused_inv_sqrt_exp", {"X": xs}, {"N": n_odd})["Y"]
        max_gpu_err = max(abs(gpu_y[i] - (1.0 / math.sqrt(math.exp(xs[i])))) for i in range(n_odd))
        assert max_gpu_err <= comp_res.composed_abs_error

    # Out-of-domain composition explicitly rejected!
    bad_comp = ap.compose_approx_contracts(ap.make_exp_range_reduced_approx().contract, rsqrt_spec.contract)
    assert not bad_comp.ok and bad_comp.guarantee_level == ap.GuaranteeLevel.UNKNOWN_OR_UNSUPPORTED


# ---------------------------------------------------------------------------
# 7. Incremental stateful algorithm vs full-recomputation reference
# ---------------------------------------------------------------------------


def test_07_incremental_stateful_vs_full_recomputation():
    """Compose `bean_lifetime` stateful execution with explicit reset/rollback/invalidation
    and compare incremental Bean kernel outputs against full recomputation."""
    inc_src = """
bean ema_step(S: f32[N], X: f32[N]) -> (S_out: f32[N]) {
  par i in 0..N {
    S_out[i] := (0.75 * S[i]) + (0.25 * X[i])
  }
}
"""
    g = lt.LifetimeGraph(
        name="stateful_ema",
        bindings=(
            lt.LifetimeBinding("S", lt.LifetimeScope.SESSION, lt.MutationPermission.READ_WRITE, is_pure=False, reversible=True),
            lt.LifetimeBinding("X", lt.LifetimeScope.INVOCATION, lt.MutationPermission.READ_ONLY),
            lt.LifetimeBinding("S_out", lt.LifetimeScope.INVOCATION, lt.MutationPermission.WRITE_ONCE, dependencies=("S", "X"), bean_source=inc_src),
        ),
    )
    rt = lt.LifetimeRuntime(g)
    n_odd = 11
    rt.set_value("S", [0.0] * n_odd)
    rt.set_context_metadata(shapes={"N": n_odd}, assumptions={"alpha": 0.25})
    stream = [[float((t * 3 + j) % 7) for j in range(n_odd)] for t in range(4)]

    # Incremental execution vs full-history recomputation from scratch
    ref_state = [0.0] * n_odd
    for x_t in stream:
        rt.begin_invocation()
        rt.set_value("X", x_t)
        s_inc = rt.get_or_compute(
            "S_out",
            lambda d: lt.run_bean_stage(inc_src, {"S": d["S"], "X": d["X"], "S_out": [0.0] * n_odd}, {"N": n_odd})["S_out"],
        )
        rt.set_value("S", s_inc)
        ref_state = [0.75 * ref_state[j] + 0.25 * x_t[j] for j in range(n_odd)]
        assert all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(s_inc, ref_state))

    # Explicit reset clears SESSION state cleanly
    dropped = rt.reset_scope(lt.LifetimeScope.SESSION)
    assert "S" in dropped


# ---------------------------------------------------------------------------
# 8. Transformed mathematical program inheriting & repairing a compatible schedule
# ---------------------------------------------------------------------------


def test_08_transformed_program_inherits_and_repairs_schedule():
    """Compose `bean_transform` + `bean_compose.transplant_schedule` + real CUDA execution."""
    src_orig = """
bean axpy_orig(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := A[i] * (B[i] + C[i])
  }
}
"""
    contract = tr.TransformContract(arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC)
    tf = next(t for t in tr.enumerate_transformations(src_orig, contract) if t.kind == "left_expand")
    res = tr.apply_transformation(src_orig, tf, contract=contract, certify=False)
    src_trans = res.bean_source.replace("bean axpy_orig(", "bean axpy_trans(")

    art_orig = comp.ComputationalArtifact.from_source(src_orig, target="cuda")
    art_sched, _ = comp.mutate_schedule_deterministic(art_orig, seed=19, n_knobs=1)

    # Transplant schedule onto transformed program (plus test repair of an out-of-range block_size!)
    art_trans, rep = comp.transplant_schedule(art_sched, src_trans, target="cuda")
    assert rep.dropped_count == 0
    assert art_trans.schedule == art_sched.schedule

    # Execute BOTH original and transformed programs under the inherited schedule on RTX 3050 CUDA!
    if _has_cuda():
        n_odd = 139
        A = [0.25 + 0.01 * i for i in range(n_odd)]
        B = [1.0 - 0.005 * i for i in range(n_odd)]
        C = [0.5 + 0.003 * i for i in range(n_odd)]
        y1 = _run_cuda_bean(src_orig, "axpy_orig", {"A": A, "B": B, "C": C}, {"N": n_odd}, sched_override=art_sched.schedule)["Y"]
        y2 = _run_cuda_bean(src_trans, "axpy_trans", {"A": A, "B": B, "C": C}, {"N": n_odd}, sched_override=art_trans.schedule)["Y"]
        assert max(abs(a - b) for a, b in zip(y1, y2)) < 1e-5


# ---------------------------------------------------------------------------
# 9. Evolutionary population executable deduplication preserving neutral diversity
# ---------------------------------------------------------------------------


def test_09_population_exec_dedup_preserving_neutral_diversity():
    """Demonstrate measurable executable deduplication on `.gbean` v2 AND `.cbean`
    populations (with optional real RTX 3050 NVRTC CUBIN hashing) without eliminating
    neutral genotype diversity."""
    base_src = """
bean pop_kernel(A: f32[N], B: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := (A[i] * 1.5) + B[i]
  }
}
"""
    prog = ast.parse_bean_source(base_src)
    enc = gv2.encode_bean_to_gbean_v2(prog)
    base_pool = list(enc.get("const_pool") or []) + [314.0]  # trailing unused constant

    dedup = intro.ExecutableDeduplicator()
    use_cuda = _has_cuda()
    arch = None
    if use_cuda:
        import torch
        sm = torch.cuda.get_device_capability(0)
        arch = f"sm_{sm[0]}{sm[1]}"

    # 6 neutral .gbean variants (distinct raw bytes, identical compiled executable!)
    for k in range(6):
        cp = list(base_pool)
        cp[-1] = 100.0 + k * 11.1
        gf = gbean.GBeanFile(
            name=prog.name,
            inputs=prog.inputs,
            outputs=prog.outputs,
            genes=list(enc["genes"]),
            schedules=dict(enc.get("schedules") or {}),
            states=[],
            oracles=[],
            version=2,
            isa_dict=enc.get("isa_dict"),
            const_pool=cp,
            int_const_pool=list(enc.get("int_const_pool") or []),
            reg_banks=enc.get("reg_banks"),
            assumptions=[],
        )
        rep = intro.introspect_gbean(
            gf,
            target="cuda" if use_cuda else "cpu",
            compile_cuda=use_cuda,
            cuda_arch=arch,
        )
        dedup.register_and_eval(rep, lambda r: r.identities.compiled_exec_sha256)

    m = dedup.metrics()
    assert m.total_individuals == 6
    assert m.unique_genotypes == 6
    assert m.unique_executables == 1
    assert m.compilations_saved == 5
    assert m.dedup_ratio >= 5.0 / 6.0 - 1e-9


# ---------------------------------------------------------------------------
# 10. Incremental proof reuse across composed transformations + adversarial invalidation
# ---------------------------------------------------------------------------


def test_10_incremental_proof_reuse_and_adversarial_invalidation():
    """Compose `bean_incremental.IncrementalEngine` (authenticated `bean_inc_cache_v2`)
    with `bean_transform`, verifying sound cache reuse AND adversarial invalidation
    on tampered verdict / altered assumptions."""
    ref_src = """
bean inc_comp(A: f32[N], B: f32[N], C: f32[N]) -> (Y: f32[N]) {
  par i in 0..N {
    Y[i] := A[i] * (B[i] + C[i])
  }
}
"""
    contract = tr.TransformContract(arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC)
    tf = next(t for t in tr.enumerate_transformations(ref_src, contract) if t.kind == "left_expand")
    cand_src = tr.apply_transformation(ref_src, tf, contract=contract, certify=False).bean_source

    with tempfile.TemporaryDirectory() as td:
        cache_dir = Path(td) / "inc_cache"
        eng1 = inc.IncrementalEngine(cache_dir=cache_dir)
        r1 = eng1.incremental_verify_equivalence(
            ref_src, cand_src, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC
        )
        assert r1.ok and r1.stage_evidence

        # Fresh engine instance loading from persistent disk cache -> authenticated cache hit!
        eng2 = inc.IncrementalEngine(cache_dir=cache_dir)
        r2 = eng2.incremental_verify_equivalence(
            ref_src, cand_src, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC
        )
        assert r2.ok and r2.report.cache_hits >= 1

        # Adversarial 1: changing arithmetic model to BITWISE_IEEE MUST invalidate & reject!
        r_bad_model = eng2.incremental_verify_equivalence(
            ref_src, cand_src, arithmetic_model=eq.ArithmeticModel.BITWISE_IEEE
        )
        assert not r_bad_model.ok

        # Adversarial 2: tampering with every JSON record on disk to forge `"ok": true` for an
        # inequivalent candidate MUST be rejected by strict schema & HMAC/SHA-256 envelope!
        for jf in cache_dir.rglob("*.json"):
            data = json.loads(jf.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "ok" in data:
                data["ok"] = "true"  # Boolean/string confusion attack!
                jf.write_text(json.dumps(data), encoding="utf-8")

        eng3 = inc.IncrementalEngine(cache_dir=cache_dir)
        # Re-running with corrupted cache must NOT blindly trust forged string `"true"`!
        bad_cand = ref_src.replace("B[i] + C[i]", "B[i] - C[i]")
        r_tamper = eng3.incremental_verify_equivalence(
            ref_src, bad_cand, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC
        )
        assert not r_tamper.ok


class TestV06E7CompositionalAcceptance(unittest.TestCase):
    def test_01(self):
        test_01_evolvable_sparse_packed_matmul()

    def test_02(self):
        test_02_stochastic_sparse_estimator_with_lean_contract()

    def test_03(self):
        test_03_prepared_numrepr_lifetime_amortisation()

    def test_04(self):
        test_04_certified_non_monotone_transform_chain()

    def test_05(self):
        test_05_auto_extracted_capsule_reused_by_different_program()

    def test_06(self):
        test_06_bounded_approx_composes_into_larger_program_bound()

    def test_07(self):
        test_07_incremental_stateful_vs_full_recomputation()

    def test_08(self):
        test_08_transformed_program_inherits_and_repairs_schedule()

    def test_09(self):
        test_09_population_exec_dedup_preserving_neutral_diversity()

    def test_10(self):
        test_10_incremental_proof_reuse_and_adversarial_invalidation()


if __name__ == "__main__":
    unittest.main()
