#!/usr/bin/env python3
"""Bean v0.6 Part 7 — End-to-End Acceptance Demonstration Suite.

Executes ALL 7 required real Bean programs end-to-end:
  1. Dynamically sparse matrix multiplication that physically skips computation (+ RTX 3050 CUDA).
  2. Sparse attention with block-indirect KV loads (+ RTX 3050 CUDA).
  3. Formally Lean-4-certified unbiased stochastic matrix/gradient estimator (fwd & bwd Bean kernels).
  4. Nonstandard packed numerical representation with direct arithmetic (5-bit sign-log + 3-bit packed `bfe` Bean kernel + Lean NumRepr).
  5. Two mathematically equivalent computations with a Lean-4-certified strict reduction in symbolic work.
  6. Automatically extracted typed capsule reused by a different evolved Bean program.
  7. Incremental verification with demonstrably correct evidence reuse and strict invalidation.
"""

from __future__ import annotations

import ctypes
from fractions import Fraction
import math
import random
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bean_ast as ast
import bean_cost as cost
import bean_equiv as eq
import bean_incremental as inc
import bean_numrepr as nr
import bean_nvrtc
import bean_sparse as sp
import bean_stochastic as st
import bean_vocab as vocab
from bean_emit import emit_cuda
from bean_interp import interpret_bean
from bean_lower import lower_typed_program
from bean_sched import derive_schedule_schema
from bean_typecheck import typecheck_program
from bean_verify_strict import ALLOWED_LEAN_AXIOMS


def _has_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _run_cuda_kernel(tp, inputs: Dict[str, object], dims: Dict[str, int], kernel_name: str) -> Dict[str, List[float]]:
    import torch
    sc = derive_schedule_schema(tp, "cuda")
    sched = sc.unpack(sc.default_vector())
    km = lower_typed_program(tp, "cuda", sched, [])
    cu = emit_cuda(km, kernel_name)
    dev = torch.device("cuda:0")
    sm = torch.cuda.get_device_capability(0)
    arch = f"sm_{sm[0]}{sm[1]}"
    eng = bean_nvrtc.get_default_engine()
    res = eng.compile(cu, arch=arch, name=kernel_name, prefer_cubin=True)
    mod = eng.load(res, device_index=0)
    args = []
    in_t = {}
    out_t = {}
    for p in km.params:
        if len(p.shape) == 0:
            val = inputs[p.name]
            if p.dtype in ("i32", "u32"):
                args.append(ctypes.c_int(int(val)))
            else:
                args.append(ctypes.c_float(float(val)))
            continue
        numel = 1
        for s in p.shape:
            numel *= int(dims[s]) if isinstance(s, str) and not s.isdigit() else int(s)
        if not p.is_output:
            raw = inputs[p.name]
            if p.dtype == "bf16":
                t = torch.tensor(raw, dtype=torch.float32, device=dev).to(torch.bfloat16).contiguous()
            elif p.dtype == "f16":
                t = torch.tensor(raw, dtype=torch.float32, device=dev).to(torch.float16).contiguous()
            elif p.dtype in ("i32", "u32"):
                t = torch.tensor([int(x) for x in raw], dtype=torch.int32, device=dev).contiguous()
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
    mod.launch(kernel_name, (gx, gy, gz), (bx, by, bz), args, smem_bytes=int(km.launch.dynamic_smem_bytes), sync=True)
    torch.cuda.synchronize()
    return {k: v.float().cpu().tolist() for k, v in out_t.items()}


# ---------------------------------------------------------------------------
# Acceptance 1: Dynamically Sparse MatMul that Physically Skips Computation
# ---------------------------------------------------------------------------

def acceptance_1_dynamic_sparse_matmul() -> str:
    src = sp.build_dynamic_block_sparse_gemm_bean(block_size=16, dtype="bf16")
    tp = typecheck_program(ast.parse_bean_source(src))
    M, N, K = 16, 16, 64
    active_blks = [1, 3]  # 50% active -> blocks 0 and 2 physically skipped!
    rep = sp.analyze_block_sparse_gemm_work(
        M=M, N=N, K=K, block_size=16, active_blocks=active_blks, bean_src=src, use_tc_mma=True
    )
    assert rep.physically_skips_compute and rep.has_tc_mma
    assert rep.sparse_flops == rep.dense_flops // 2

    # Poison skipped blocks 0 and 2 with huge sentinel 1e6; if skipped blocks were touched, output explodes!
    rng = random.Random(7)
    A = [0.0] * (M * K)
    W = [0.0] * (N * K)
    for m in range(M):
        for k in range(K):
            blk = k // 16
            A[m * K + k] = 1e6 if blk not in active_blks else round(rng.uniform(-0.5, 0.5), 2)
    for n in range(N):
        for k in range(K):
            blk = k // 16
            W[n * K + k] = 1e6 if blk not in active_blks else round(rng.uniform(-0.5, 0.5), 2)

    ref = [0.0] * (M * N)
    for m in range(M):
        for n in range(N):
            s = 0.0
            for blk in active_blks:
                for k in range(blk * 16, (blk + 1) * 16):
                    s += A[m * K + k] * W[n * K + k]
            ref[m * N + n] = s

    inps = {"A": A, "W": W, "BlkIdx": active_blks}
    dims = {"M": M, "N": N, "K": K, "NB_ACT": len(active_blks)}
    out_cpu = interpret_bean(tp, inps, dims)["C"]
    max_err_cpu = max(abs(a - b) for a, b in zip(out_cpu, ref))
    assert max_err_cpu < 1e-3, f"CPU sparse GEMM mismatch: {max_err_cpu}"

    hw_note = "CPU only"
    if _has_cuda():
        out_gpu = _run_cuda_kernel(tp, inps, dims, "acc1_sparse_gemm")["C"]
        max_err_gpu = max(abs(a - b) for a, b in zip(out_gpu, ref))
        assert max_err_gpu < 0.05, f"GPU TC-MMA sparse GEMM mismatch: {max_err_gpu}"
        hw_note = f"CUDA TC-MMA executed on GPU (max_err={max_err_gpu:.5f})"
    msg = f"[1/7 PASS] Dynamic block-sparse GEMM: 50% FLOPs/loads physically eliminated, poisoned skipped blocks untouched ({hw_note})"
    print(" ", msg)
    return msg


# ---------------------------------------------------------------------------
# Acceptance 2: Sparse Attention with Block-Indirect KV Loads
# ---------------------------------------------------------------------------

def acceptance_2_sparse_kv_attention() -> str:
    src = sp.build_sparse_block_attention_bean(block_size=4, dtype="bf16")
    tp = typecheck_program(ast.parse_bean_source(src))
    BS, H, QL, KVL, D = 1, 1, 4, 16, 4
    sel_blocks = [0, 3]  # Blocks 1 & 2 unselected -> poison them with 1e6!
    NB_ACT = len(sel_blocks)
    C_ACT = NB_ACT * 4
    scale = 1.0 / math.sqrt(D)
    rng = random.Random(11)

    Q = [round(rng.uniform(-0.5, 0.5), 2) for _ in range(QL * D)]
    K_t = [0.0] * (KVL * D)
    V_t = [0.0] * (KVL * D)
    for kv in range(KVL):
        blk = kv // 4
        for d in range(D):
            K_t[kv * D + d] = 1e6 if blk not in sel_blocks else round(rng.uniform(-0.5, 0.5), 2)
            V_t[kv * D + d] = 1e6 if blk not in sel_blocks else round(rng.uniform(-0.5, 0.5), 2)

    ref_o = [0.0] * (QL * D)
    for q in range(QL):
        scores = []
        idxs = []
        for b in sel_blocks:
            for t in range(4):
                kv = b * 4 + t
                idxs.append(kv)
                scores.append(sum(Q[q * D + d] * K_t[kv * D + d] for d in range(D)) * scale)
        mx = max(scores)
        ws = [math.exp(s - mx) for s in scores]
        denom = sum(ws)
        for d in range(D):
            ref_o[q * D + d] = sum((w / denom) * V_t[kv * D + d] for w, kv in zip(ws, idxs))

    dims = {"BS": BS, "H": H, "QL": QL, "KVL": KVL, "D": D, "NB_ACT": NB_ACT, "C_ACT": C_ACT}
    inps = {"Q": Q, "K": K_t, "V": V_t, "BlkIdx": sel_blocks, "ActiveSlots": list(range(C_ACT)), "scale": scale}
    out_cpu = interpret_bean(tp, inps, dims)["O"]
    max_err_cpu = max(abs(a - b) for a, b in zip(out_cpu, ref_o))
    assert max_err_cpu < 1e-4, f"CPU sparse attn mismatch: {max_err_cpu}"

    hw_note = "CPU only"
    if _has_cuda():
        out_gpu = _run_cuda_kernel(tp, inps, dims, "acc2_sparse_attn")["O"]
        max_err_gpu = max(abs(a - b) for a, b in zip(out_gpu, ref_o))
        assert max_err_gpu < 0.02, f"GPU sparse attention mismatch: {max_err_gpu}"
        hw_note = f"CUDA executed on GPU (max_err={max_err_gpu:.5f})"
    msg = f"[2/7 PASS] Sparse KV attention (block-indirect loads): unselected KV blocks untouched ({hw_note})"
    print(" ", msg)
    return msg


# ---------------------------------------------------------------------------
# Acceptance 3: Formally Lean-4-Certified Unbiased Stochastic Matrix/Gradient Estimator
# ---------------------------------------------------------------------------

def acceptance_3_certified_stochastic_estimator() -> str:
    # 1. Formal Lean 4 proof of unbiasedness for nonuniform importance-weighted sparse estimator
    probs = [Fraction(1, 10), Fraction(2, 10), Fraction(3, 10), Fraction(4, 10)]
    vals = [Fraction(10, 1), Fraction(-5, 1), Fraction(12, 1), Fraction(8, 1)]
    inv_probs = [Fraction(1, 1) / p for p in probs]
    streams = [
        st.RandomStream(name="s0", seed=101, stream_id=0),
        st.RandomStream(name="s1", seed=101, stream_id=1),
    ]
    cert = st.certify_sparse_estimator_lean(
        st.EstimatorKind.IMPORTANCE_SAMPLING,
        probs=probs,
        values=vals,
        claimed_weights=inv_probs,
        streams=streams,
        num_samples=2,
        fp_impl_error_ulp=2,
    )
    assert cert.ok, f"Lean stochastic estimator certification failed: {cert.error}"
    assert set(cert.axioms) <= ALLOWED_LEAN_AXIOMS

    # 2. Executable Bean randomized matmul forward & backward kernels (exact expectation == exact matmul & grad!)
    fwd_src = st.build_importance_sparse_matmul_bean()
    bwd_src = st.build_importance_sparse_matmul_bwd_bean()
    tp_fwd = typecheck_program(ast.parse_bean_source(fwd_src))
    tp_bwd = typecheck_program(ast.parse_bean_source(bwd_src))

    M, N, K = 2, 2, 4
    A = [1.0, 2.0, -1.0, 0.5, 0.5, -1.0, 2.0, 1.5]
    W = [0.5, 1.0, -0.5, 2.0, 1.0, -1.0, 0.25, 0.5]
    dC = [1.0, -0.5, 0.5, 1.0]
    exact_C = [sum(A[m * K + k] * W[n * K + k] for k in range(K)) for m in range(M) for n in range(N)]
    exact_dA = [sum(dC[m * N + n] * W[n * K + k] for n in range(N)) for m in range(M) for k in range(K)]

    exp_C = [0.0] * (M * N)
    exp_dA = [0.0] * (M * K)
    for k in range(K):
        pk = float(probs[k])
        inv_p = 1.0 / pk
        o_f = interpret_bean(tp_fwd, {"A": A, "W": W, "KIdx": [k], "InvProb": [inv_p]}, {"M": M, "N": N, "K": K, "S": 1})["C"]
        o_b = interpret_bean(tp_bwd, {"dC": dC, "W": W, "KIdx": [k], "InvProb": [inv_p]}, {"M": M, "N": N, "K": K, "S": 1})["dA"]
        for i in range(M * N):
            exp_C[i] += pk * o_f[i]
        for i in range(M * K):
            exp_dA[i] += pk * o_b[i]
    err_C = max(abs(a - b) for a, b in zip(exp_C, exact_C))
    err_dA = max(abs(a - b) for a, b in zip(exp_dA, exact_dA))
    assert err_C < 1e-6 and err_dA < 1e-6
    msg = f"[3/7 PASS] Lean-4-certified unbiased stochastic estimator (E[fwd_err]={err_C:.1e}, E[bwd_err]={err_dA:.1e}, axioms={cert.axioms})"
    print(" ", msg)
    return msg


# ---------------------------------------------------------------------------
# Acceptance 4: Nonstandard Packed Numerical Representation with Direct Arithmetic
# ---------------------------------------------------------------------------

def acceptance_4_nonstandard_packed_numrepr() -> str:
    # 1. Nonstandard 5-bit sign-logarithmic representation with direct exponent-addition multiplication
    spec_log = nr.make_5bit_sign_log_spec()
    spec_aff = nr.make_3bit_affine_spec(group_size=8)
    spec_res = nr.make_residual_outlier_codebook_spec()
    assert len({spec_log.family, spec_aff.family, spec_res.family}) == 3

    a_raw = [0.25, -0.5, 1.0, -2.0, 4.0, -0.125, 0.5, -1.0]
    b_raw = [-2.0, 0.5, -0.25, 1.0, 0.125, -4.0, 2.0, 0.5]
    ea = nr.encode_tensor(a_raw, spec_log)
    eb = nr.encode_tensor(b_raw, spec_log)
    direct_dot = nr.direct_encoded_dot(ea, eb)
    exact_dot = sum(x * y for x, y in zip(a_raw, b_raw))
    assert abs(direct_dot - exact_dot) < 1e-6

    # 2. Executable Bean packed `bfe` bitfield direct-dot kernel (3-bit packed u32 words + affine int-domain dot!)
    bean_src = nr.build_packed_bitfield_direct_dot_bean(bit_width=3)
    tp = typecheck_program(ast.parse_bean_source(bean_src))
    codes_a = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3]
    codes_b = [2, 1, 3, 2, 1, 4, 2, 5, 3, 1]
    word_a = nr.pack_codes_u32(codes_a, bit_width=3)
    word_b = nr.pack_codes_u32(codes_b, bit_width=3)
    scaleA, zpA, scaleB, zpB = 0.25, 3.0, 0.5, 2.0
    out = interpret_bean(
        tp,
        {
            "A_words": word_a,
            "B_words": word_b,
            "scaleA": scaleA,
            "zpA": zpA,
            "scaleB": scaleB,
            "zpB": zpB,
            "ActiveN": list(range(len(codes_a))),
        },
        {"R": 1, "NW": len(word_a), "N": len(codes_a)},
    )["Out"][0]
    expected_aff_dot = sum((scaleA * (ca - zpA)) * (scaleB * (cb - zpB)) for ca, cb in zip(codes_a, codes_b))
    assert abs(out - expected_aff_dot) < 1e-4

    # 3. Lean 4 NumRepr storage layout soundness check
    contract = spec_aff.layout_for(10)
    ok_lean, axioms, err = nr.verify_storage_layout_lean(contract)
    assert ok_lean, f"Lean NumRepr layout verification failed: {err}"
    assert set(axioms) <= ALLOWED_LEAN_AXIOMS
    msg = f"[4/7 PASS] Nonstandard packed NumRepr: 5-bit sign-log direct dot (err={abs(direct_dot-exact_dot):.1e}) + 3-bit `bfe` Bean kernel ({out:.4f}=={expected_aff_dot:.4f}) + Lean NumRepr"
    print(" ", msg)
    return msg


# ---------------------------------------------------------------------------
# Acceptance 5: Equivalent Computations with Lean-4-Certified Cost Reduction
# ---------------------------------------------------------------------------

def acceptance_5_certified_cost_reduction() -> str:
    ref_src = """
bean mat_expand(A: f32[N], X: f32[N], Z: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        Y[i] := (A[i] * X[i]) + (A[i] * Z[i])
    }
}
"""
    cand_src = """
bean mat_factor(A: f32[N], X: f32[N], Z: f32[N]) -> (Y: f32[N]) {
    par i in 0..N {
        Y[i] := A[i] * (X[i] + Z[i])
    }
}
"""
    res = cost.certify_cost_reduction_lean(ref_src, cand_src, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC)
    assert res.ok and set(res.axioms) <= ALLOWED_LEAN_AXIOMS
    assert res.cost_comparison.ref_total_ops == "3*N"
    assert res.cost_comparison.cand_total_ops == "2*N"
    assert res.cost_comparison.cand_strictly_cheaper_symbolically

    inps = {"A": [1.5, -2.0, 0.5, 3.0], "X": [2.0, 1.0, -4.0, 0.25], "Z": [-1.0, 3.5, 2.0, 1.75]}
    o_ref = interpret_bean(typecheck_program(ast.parse_bean_source(ref_src)), inps, {"N": 4})["Y"]
    o_cnd = interpret_bean(typecheck_program(ast.parse_bean_source(cand_src)), inps, {"N": 4})["Y"]
    assert max(abs(a - b) for a, b in zip(o_ref, o_cnd)) < 1e-6
    msg = f"[5/7 PASS] Lean-4-certified Equiv + Cost Reduction: 3*N -> 2*N for ALL N>=1 (axioms={res.axioms})"
    print(" ", msg)
    return msg


# ---------------------------------------------------------------------------
# Acceptance 6: Automatically Extracted Capsule Reused by a Different Evolved Program
# ---------------------------------------------------------------------------

def acceptance_6_capsule_extraction_and_reuse() -> str:
    train_progs = [
        "bean tr1(A: f32[N], B: f32[N]) -> (Y: f32[N]) { par i in 0..N { Y[i] := (A[i] * sigmoid(A[i])) * B[i] } }",
        "bean tr2(U: f32[N], V: f32[N]) -> (W: f32[N]) { par j in 0..N { W[j] := (U[j] * sigmoid(U[j])) + V[j] } }",
    ]
    v_src = vocab.LocalVocabulary("source_tasks")
    v_src.mine_from_programs(train_progs, min_ops=2, max_ops=4, min_frequency=2, semantic_dedup=False)
    v_dst = vocab.LocalVocabulary("target_task")
    vocab.transplant_vocabulary(v_src, v_dst, semantic_dedup=False)
    cap = [c for c in v_dst.active_capsules() if c.canonical_sexpr == "(* $0 (sigmoid $0))"][0]

    evolved = ast.BeanProgram(
        name="evolved_bilin_silu",
        inputs=[ast.Param("P", "f32", ["N"]), ast.Param("Q", "f32", ["N"])],
        outputs=[ast.Param("OUT", "f32", ["N"])],
        states=[],
        body=[
            ast.ParStmt(
                node_id="p0",
                var="i",
                bound="N",
                body=[
                    ast.StoreStmt(
                        node_id="s0",
                        target="OUT",
                        indices=[ast.VarRef("i")],
                        rhs=ast.BinOp(
                            "*",
                            cap.inline([ast.IndexExpr("P", [ast.VarRef("i")])]),
                            cap.inline([ast.IndexExpr("Q", [ast.VarRef("i")])]),
                        ),
                        is_atomic=False,
                    )
                ],
            )
        ],
    )
    tp = typecheck_program(evolved)
    ps = [-1.0, 0.5, 1.5, 2.0]
    qs = [0.25, -0.75, 1.0, -1.5]
    out = interpret_bean(tp, {"P": ps, "Q": qs}, {"N": 4})["OUT"]
    for p, q, y in zip(ps, qs, out):
        ref = (p / (1.0 + math.exp(-p))) * (q / (1.0 + math.exp(-q)))
        assert abs(y - ref) < 1e-6
    msg = f"[6/7 PASS] Auto-extracted capsule `{cap.canonical_sexpr}` transplanted & executed in evolved target program"
    print(" ", msg)
    return msg


# ---------------------------------------------------------------------------
# Acceptance 7: Incremental Verification with Reuse & Strict Invalidation
# ---------------------------------------------------------------------------

def acceptance_7_incremental_verification() -> str:
    def _pipe(name: str, ov: Dict[int, str]) -> str:
        ins = ", ".join(f"X{k}: f32[N], Y{k}: f32[N]" for k in range(4))
        outs = ", ".join(f"Z{k}: f32[N]" for k in range(4))
        body = "\n".join(
            f"    par i in 0..N {{ Z{k}[i] := {ov.get(k, f'(X{k}[i] * Y{k}[i]) + (X{k}[i] * X{k}[i])')} }}"
            for k in range(4)
        )
        return f"bean {name}({ins}) -> ({outs}) {{\n{body}\n}}"

    ref = _pipe("acc7_ref", {})
    cand1 = _pipe("acc7_c1", {k: f"X{k}[i] * (Y{k}[i] + X{k}[i])" for k in range(4)})
    cand2 = _pipe("acc7_c2", {0: "X0[i] * (Y0[i] + X0[i])", 1: "X1[i] * (Y1[i] + X1[i])", 2: "(Y2[i] + X2[i]) * X2[i]", 3: "X3[i] * (Y3[i] + X3[i])"})

    with tempfile.TemporaryDirectory(prefix="bean_acc7_") as td:
        eng = inc.IncrementalEngine(cache_dir=td)
        v1 = eng.incremental_verify_equivalence(ref, cand1, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC)
        assert v1.ok and v1.report.cache_hits == 0 and v1.report.cache_misses == 4

        v2 = eng.incremental_verify_equivalence(ref, cand2, arithmetic_model=eq.ArithmeticModel.REAL_ALGEBRAIC)
        assert v2.ok and v2.report.cache_hits == 3 and v2.report.recomputed_stages == (2,)

        v_inv = eng.incremental_verify_equivalence(ref, cand1, arithmetic_model=eq.ArithmeticModel.BITWISE_IEEE)
        assert not v_inv.ok and v_inv.report.cache_hits == 0 and v_inv.report.cache_misses == 4
    msg = "[7/7 PASS] Incremental Lean verification: 3/4 proof reuse on 1-stage mutation + 4/4 invalidation on BITWISE_IEEE"
    print(" ", msg)
    return msg


def main() -> int:
    print("=== Bean v0.6 Part 7: End-to-End Acceptance Suite (7/7 Real Executable Programs) ===")
    acceptance_1_dynamic_sparse_matmul()
    acceptance_2_sparse_kv_attention()
    acceptance_3_certified_stochastic_estimator()
    acceptance_4_nonstandard_packed_numrepr()
    acceptance_5_certified_cost_reduction()
    acceptance_6_capsule_extraction_and_reuse()
    acceptance_7_incremental_verification()
    print("=== ALL 7/7 END-TO-END ACCEPTANCE DEMONSTRATIONS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
