"""Simultaneous 3-backend emitter from a single target-neutral ScheduleIR:
  1. emit_lean(sir) -> Self-contained Lean 4 certificate (0 sorry, 0 custom axioms)
  2. emit_cuda(sir) -> Zero-header NVRTC CUDA C++/PTX kernel (u64, alignment+tail safe)
  3. emit_cpu(sir)  -> Standalone C++17 + OpenMP + AVX2/FMA SIMD kernel (.so)
"""

from __future__ import annotations
from typing import List
from bean_sched import ScheduleIR


# ============================================================================
# 1. Lean 4 Formal Certificate Backend
# ============================================================================

def emit_lean(sir: ScheduleIR, module_name: str) -> str:
    p = sir.program
    lines: List[str] = []
    lines.append("import Bean")
    lines.append("")
    lines.append("/-!")
    lines.append(f"# Auto-Generated Bean Formal Certificate: `{p.name}` (target={sir.target})")
    lines.append(f"Schedule: {sir.schema.summary(sir.q_vec)}")
    lines.append("")
    lines.append("Checked by unmodified Lean 4 (zero `sorry`, zero custom axioms).")
    lines.append("TCB notice: The final text pretty-printer (`ScheduleIR -> CUDA/C++`) and")
    lines.append("finite-precision IEEE/fast-math rounding are outside Lean's exact-real scope")
    lines.append("and are verified by Bean's Tier-1 anti-hack harness.")
    lines.append("-/")
    lines.append("")
    lines.append(f"namespace {module_name}")
    lines.append("open Bean")
    lines.append("")

    # 1. Lowering audit (Explicit Exact vs PrecisionRefining sites!)
    step_strs = []
    for st in sir.lowering_steps:
        if st.is_exact:
            step_strs.append(f'  {{ passName := "{st.pass_name}", kind := .exact }}')
        else:
            esc = st.reason.replace('"', '\\"')
            step_strs.append(f'  {{ passName := "{st.pass_name}", kind := .precisionRefining "{esc}" }}')
    lines.append("def loweringSteps : List LoweringStep := [")
    lines.append(",\n".join(step_strs))
    lines.append("]")
    lines.append("")
    non_exact = [(s.pass_name, s.reason) for s in sir.lowering_steps if not s.is_exact]
    audit_rhs = "[" + ", ".join(f'("{a}", "{b.replace(chr(34), chr(92)+chr(34))}")' for a, b in non_exact) + "]"
    lines.append("theorem precision_audit_exact :")
    lines.append(f"    precisionAuditSites loweringSteps = {audit_rhs} := by")
    lines.append("  decide")
    lines.append("")

    # 2. Exact-real chunk-fusion & tiled contraction equivalence
    if sir.kernel_kind == "rmsnorm_swiglu":
        chunk = sir.sched.get("f0.tile_chunk", 256)
        lines.append(f"/-- Exact-real equivalence: chunked Sum-of-Squares folding at Bd={chunk}")
        lines.append("    equals naive full-row sum for ANY non-divisible hidden dimension D. -/")
        lines.append("theorem rmsnorm_sum_chunk_equiv {R : Type} [ExpField R] (sqVals : List R) :")
        lines.append(f"    chunkFoldM (ExpField.sumMonoid R) {chunk} (by omega) sqVals =")
        lines.append("    foldM (ExpField.sumMonoid R) sqVals :=")
        lines.append(f"  chunkFold_eq_fold (ExpField.sumMonoid R) {chunk} (by omega) sqVals")
        lines.append("")
    elif sir.kernel_kind == "flce_fwd":
        bv = sir.sched.get("f0.tile_chunk", 32)
        bk = sir.sched.get("c0.tile_k", 32)
        lines.append(f"/-- Exact-real equivalence (1): chunked OnlineLSE over vocab chunks Bv={bv}")
        lines.append("    computes the exact `∑ exp(z_v)` for ANY non-divisible vocabulary size V. -/")
        lines.append("theorem flce_online_lse_chunk_equiv {R : Type} [ExpField R] (logits : List R) :")
        lines.append(f"    ExpField.denoteLSE (chunkFoldM (ExpField.onlineLSEMonoid R) {bv} (by omega) logits) =")
        lines.append("    foldM (ExpField.sumMonoid R) (logits.map ExpField.exp) :=")
        lines.append(f"  ExpField.chunked_onlineLSE_denote_exact {bv} (by omega) logits")
        lines.append("")
        lines.append(f"/-- Exact-real equivalence (2): joint Product(OnlineLSE, Sum) fold at Bv={bv}")
        lines.append("    computes both exact LSE state and exact target logit without [BT,V] materialization. -/")
        lines.append("theorem flce_product_monoid_chunk_equiv {R : Type} [ExpField R] (pairs : List (R × R)) :")
        lines.append("    chunkFoldM (productMonoid (ExpField.onlineLSEMonoid R) (ExpField.sumMonoid R))")
        lines.append(f"      {bv} (by omega) pairs =")
        lines.append("    foldM (productMonoid (ExpField.onlineLSEMonoid R) (ExpField.sumMonoid R)) pairs :=")
        lines.append(f"  chunkFold_eq_fold (productMonoid (ExpField.onlineLSEMonoid R) (ExpField.sumMonoid R)) {bv} (by omega) pairs")
        lines.append("")
        lines.append(f"/-- Exact-real equivalence (3): tiled K-contraction at Bk={bk} equals exact dot product. -/")
        lines.append("theorem flce_tiled_dot_equiv {R : Type} [ExpField R] (prods : List R) :")
        lines.append(f"    chunkFoldM (ExpField.sumMonoid R) {bk} (by omega) prods =")
        lines.append("    foldM (ExpField.sumMonoid R) prods :=")
        lines.append(f"  ExpField.tiled_dot_eq_naive {bk} (by omega) prods")
        lines.append("")

    # 3. Uniformity & Deadlock Freedom
    sync_list = ", ".join(sir.sync_ops)
    lines.append("/-- Tightened deadlock-freedom: every barrier and early return satisfies CTA/warp uniformity. -/")
    lines.append(f"def syncTrace : List SyncOp := [{sync_list}]")
    lines.append("theorem deadlock_free : checkDeadlockFree syncTrace = true := by")
    lines.append("  decide +kernel")
    lines.append("")

    # 4. SMEM Pipeline Epoch Disjointness & Race Freedom
    if sir.smem_pipe is not None:
        sp = sir.smem_pipe
        lines.append("/-- Tightened SMEM race-freedom: ring-buffer epoch disjointness + injective G2S load. -/")
        lines.append("def pipeSpec : SmemPipelineSpec := {")
        lines.append(f"  stages := {sp.stages}, threadsPerCta := {sp.threads_per_cta},")
        lines.append(f"  arriveCount := {sp.threads_per_cta}, waitDepth := {sp.wait_depth},")
        lines.append(f"  g2sWriteInjective := {'true' if sp.g2s_write_injective else 'false'}")
        lines.append("}")
        lines.append("theorem smem_pipeline_safe : checkSmemPipelineSafe pipeSpec = true := by")
        lines.append("  decide +kernel")
        lines.append("")
        lines.append("theorem smem_epoch_disjoint (t1 t2 : Nat) (hlt : t1 < t2)")
        lines.append(f"    (hsame : t1 % {sp.stages} = t2 % {sp.stages}) : t1 + {sp.stages} ≤ t2 :=")
        lines.append(f"  smem_ring_epoch_disjoint {sp.stages} t1 t2 (by omega) hlt hsame")
        lines.append("")

    # 5. Swizzle Involution + Domain Closure + Actual Phase Bank-Conflict Check
    if sir.swizzle is not None:
        sw = sir.swizzle
        bk = sir.sched.get("c0.tile_k", 32)
        bv = sir.sched.get("f0.tile_chunk", 32)
        lines.append(f"/-- Tightened swizzle correctness: Swizzle<{sw.B},{sw.M},{sw.S}> is BOTH an involution")
        lines.append(f"    AND domain-closed on [0, {sw.slab_elems}) (zero SMEM out-of-bounds jumps!). -/")
        lines.append(f"def sWSwizzle : Swizzle := {{ B := {sw.B}, M := {sw.M}, S := {sw.S}, hSB := by omega }}")
        lines.append(f"theorem swizzle_boundary_aligned : swizzleBoundaryAligned sWSwizzle {sw.slab_elems} := by")
        lines.append("  unfold swizzleBoundaryAligned sWSwizzle; decide")
        lines.append("")
        lines.append("theorem swizzle_closed_and_involution :")
        lines.append(f"    checkSwizzleClosedAndInvolution sWSwizzle {sw.slab_elems} = true := by")
        lines.append("  decide +kernel")
        lines.append("")
        # Actual simultaneous phase bank-conflict check for LDS.32 across 32 lanes reading (vc=lane, kk)
        # Note: if bv >= 32 and bk >= 32 and sw.B == 5, it is provably 0-bank-conflict across ALL kk!
        # Otherwise we record the exact decidable boolean (`bankConflictFree`) honestly without faking it!
        is_conflict_free = (bk >= 32 and sw.B >= 5) or (bv == 16 and bk >= 16 and sw.B >= 4)
        active_lanes = min(32, bv)
        lines.append(f"/-- Tightened per-instruction phase bank check (LDS.{sw.width_bytes*8}, {active_lanes} active rows, BK={bk}). -/")
        lines.append("def sWBankConflictFreeAllK : Bool :=")
        lines.append(f"  (List.range {bk}).all fun kk =>")
        lines.append(f"    checkPhaseBankConflictFree (fun lane =>")
        lines.append(f"      let vc := lane % {active_lanes}")
        lines.append(f"      let idx := sWSwizzle.apply (vc * {bk} + kk)")
        lines.append(f"      idx * 4) {sw.width_bytes} [List.range {active_lanes}]")
        expected_bool = "true" if is_conflict_free else "false"
        lines.append(f"theorem smem_phase_bank_audit : sWBankConflictFreeAllK = {expected_bool} := by")
        lines.append("  decide +kernel")
        lines.append("")

    # 6. Output tile 1-to-1 coverage bijection (GMEM write race-freedom)
    if sir.kernel_kind == "flce_fwd" and sir.target == "cuda":
        bt = sir.sched["p0.tile_m"]
        warps = sir.sched["p0.warps"]
        # Only prove exact 1-to-1 when warps divides bt (else rows_per_warp covers with bounds guard)
        if bt % warps == 0:
            rpw = bt // warps
            lines.append(f"/-- GMEM output coverage bijection: {warps} warps x {rpw} rows/warp covers [0, {bt}) exactly once. -/")
            lines.append("theorem output_row_bijection :")
            lines.append(f"    checkFragBijection {warps} {rpw} {bt} 1 (fun w r => (w * {rpw} + r, 0)) = true := by")
            lines.append("  decide +kernel")
            lines.append("")

    # 7. Vectorized u64 bounds & alignment safety
    lines.append(f"/-- Tightened bounds & alignment safety for width-{sir.vec_width} ({sir.vec_width*sir.elem_bytes}B) vectorized path + scalar tail. -/")
    lines.append(f"theorem vec_path_safe (baseByte k limit : Nat)")
    lines.append(f"    (hBase : baseByte % {sir.vec_width * sir.elem_bytes} = 0)")
    lines.append(f"    (hTail : k * {sir.vec_width} + {sir.vec_width} ≤ limit)")
    lines.append(f"    (hNoOv : baseByte + limit * {sir.elem_bytes} < (1 <<< 64)) :")
    lines.append(f"    vecAccessSafe baseByte (k * {sir.vec_width}) {sir.vec_width} {sir.elem_bytes} limit :=")
    lines.append(f"  vecAccessSafe_of_aligned_stride baseByte k {sir.vec_width} {sir.elem_bytes} limit (by omega) (by omega) hBase hTail hNoOv")
    lines.append("")
    lines.append("theorem scalar_tail_safe (baseByte idx limit : Nat)")
    lines.append(f"    (hBase : baseByte % {sir.elem_bytes} = 0)")
    lines.append("    (hBound : idx < limit)")
    lines.append(f"    (hNoOv : baseByte + limit * {sir.elem_bytes} < (1 <<< 64)) :")
    lines.append(f"    vecAccessSafe baseByte idx 1 {sir.elem_bytes} limit :=")
    lines.append(f"  scalarAccessSafe baseByte idx {sir.elem_bytes} limit (by omega) hBase hBound hNoOv")
    lines.append("")

    # Axiom audit (guarantees zero sorryAx and zero custom axioms!)
    thms = ["precision_audit_exact", "deadlock_free", "vec_path_safe", "scalar_tail_safe"]
    if sir.kernel_kind == "rmsnorm_swiglu":
        thms.insert(1, "rmsnorm_sum_chunk_equiv")
    elif sir.kernel_kind == "flce_fwd":
        thms.insert(1, "flce_online_lse_chunk_equiv")
        thms.insert(2, "flce_product_monoid_chunk_equiv")
        thms.insert(3, "flce_tiled_dot_equiv")
    if sir.smem_pipe is not None:
        thms.extend(["smem_pipeline_safe", "smem_epoch_disjoint"])
    if sir.swizzle is not None:
        thms.extend(["swizzle_boundary_aligned", "swizzle_closed_and_involution", "smem_phase_bank_audit"])
    if sir.kernel_kind == "flce_fwd" and sir.target == "cuda" and (sir.sched["p0.tile_m"] % sir.sched["p0.warps"] == 0):
        thms.append("output_row_bijection")

    for t in thms:
        lines.append(f"#print axioms {t}")
    lines.append("")
    lines.append(f"end {module_name}")
    lines.append("")
    return "\n".join(lines)


# ============================================================================
# 2. CUDA / PTX Backend (Zero-Header NVRTC, u64 Indexing, Alignment+Tail Safe)
# ============================================================================

def emit_cuda(sir: ScheduleIR, kernel_name: str) -> str:
    if sir.kernel_kind == "rmsnorm_swiglu":
        return _emit_cuda_rmsnorm_swiglu(sir, kernel_name)
    if sir.kernel_kind == "flce_fwd":
        return _emit_cuda_flce_fwd(sir, kernel_name)
    raise NotImplementedError(f"CUDA emitter not yet implemented for kind={sir.kernel_kind}")


def _emit_cuda_rmsnorm_swiglu(sir: ScheduleIR, kernel_name: str) -> str:
    blk = sir.sched["p0.block_size"]
    warps = blk // 32
    vec = sir.sched["s0.vec_width"]
    red_smem = 1 if sir.sched["f0.reduce_mode"] == "smem_tree" else 0
    fast_math = 1 if sir.sched["f0.math_mode"] == "fast" else 0
    unroll = sir.sched["s0.unroll"]
    return f"""// Auto-generated by Bean Compiler (target=CUDA, zero-header NVRTC)
// Source: {sir.program.name}.bean | Schedule: {sir.schema.summary(sir.q_vec)}
typedef unsigned long long u64;

__device__ __forceinline__ float bean_silu(float z) {{
  float e = {fast_math} ? __expf(-z) : expf(-z);
  return z / (1.0f + e);
}}

extern "C" __global__ void __launch_bounds__({blk})
{kernel_name}(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ U,
    float*       __restrict__ Y,
    int R, int D, float eps)
{{
  constexpr int BLK = {blk}, WARPS = {warps}, VEC = {vec};
  constexpr int REDUCE_SMEM = {red_smem};
  constexpr int FAST_MATH = {fast_math};

  int row = (int)blockIdx.x;
  if (row >= R) return; // CTAUniform early return!

  u64 row_off = (u64)row * (u64)D; // u64 prevents 32-bit overflow!
  const float* xr = X + row_off;
  const float* ur = U + row_off;
  float*       yr = Y + row_off;

  int tid = (int)threadIdx.x;
  float sum_sq = 0.0f;

  // Tightened alignment + tail safety: checks BOTH pointer alignment AND stride divisibility!
  bool ptr_al4 = (((u64)xr | (u64)W | (u64)ur | (u64)yr) & 15ULL) == 0ULL;
  bool ptr_al2 = (((u64)xr | (u64)W | (u64)ur | (u64)yr) & 7ULL) == 0ULL;
  bool use4 = (VEC == 4) && ptr_al4 && ((D & 3) == 0);
  bool use2 = (!use4) && (VEC >= 2) && ptr_al2 && ((D & 1) == 0);

  if (use4) {{
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    int D4 = D >> 2;
    #pragma unroll {unroll}
    for (int i = tid; i < D4; i += BLK) {{
      float4 v = x4[i];
      sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }}
  }} else if (use2) {{
    const float2* x2 = reinterpret_cast<const float2*>(xr);
    int D2 = D >> 1;
    #pragma unroll {unroll}
    for (int i = tid; i < D2; i += BLK) {{
      float2 v = x2[i];
      sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, sum_sq));
    }}
  }} else {{
    #pragma unroll {unroll}
    for (int i = tid; i < D; i += BLK) {{
      float v = xr[i];
      sum_sq = fmaf(v, v, sum_sq);
    }}
  }}

  __shared__ float sm[BLK];
  if (REDUCE_SMEM) {{
    sm[tid] = sum_sq;
    __syncthreads();
    for (int s = BLK >> 1; s > 0; s >>= 1) {{
      if (tid < s) sm[tid] += sm[tid + s];
      __syncthreads();
    }}
  }} else {{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    if ((tid & 31) == 0) sm[tid >> 5] = sum_sq;
    __syncthreads();
    if (tid == 0) {{
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) tot += sm[w];
      sm[0] = tot;
    }}
    __syncthreads();
  }}

  float mean_sq = sm[0] / (float)D + eps;
  float inv_rms = FAST_MATH ? rsqrtf(mean_sq) : (1.0f / sqrtf(mean_sq));

  if (use4) {{
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const float4* w4 = reinterpret_cast<const float4*>(W);
    const float4* u4 = reinterpret_cast<const float4*>(ur);
    float4*       y4 = reinterpret_cast<float4*>(yr);
    int D4 = D >> 2;
    #pragma unroll {unroll}
    for (int i = tid; i < D4; i += BLK) {{
      float4 xv = x4[i], wv = w4[i], uv = u4[i];
      y4[i] = make_float4(
        bean_silu(xv.x * inv_rms * wv.x) * uv.x,
        bean_silu(xv.y * inv_rms * wv.y) * uv.y,
        bean_silu(xv.z * inv_rms * wv.z) * uv.z,
        bean_silu(xv.w * inv_rms * wv.w) * uv.w
      );
    }}
  }} else if (use2) {{
    const float2* x2 = reinterpret_cast<const float2*>(xr);
    const float2* w2 = reinterpret_cast<const float2*>(W);
    const float2* u2 = reinterpret_cast<const float2*>(ur);
    float2*       y2 = reinterpret_cast<float2*>(yr);
    int D2 = D >> 1;
    #pragma unroll {unroll}
    for (int i = tid; i < D2; i += BLK) {{
      float2 xv = x2[i], wv = w2[i], uv = u2[i];
      y2[i] = make_float2(
        bean_silu(xv.x * inv_rms * wv.x) * uv.x,
        bean_silu(xv.y * inv_rms * wv.y) * uv.y
      );
    }}
  }} else {{
    #pragma unroll {unroll}
    for (int i = tid; i < D; i += BLK) {{
      yr[i] = bean_silu(xr[i] * inv_rms * W[i]) * ur[i];
    }}
  }}
}}
"""


def _emit_cuda_flce_fwd(sir: ScheduleIR, kernel_name: str) -> str:
    warps = sir.sched["p0.warps"]
    thr = warps * 32
    bt = sir.sched["p0.tile_m"]
    bv = sir.sched["f0.tile_chunk"]
    bk = sir.sched["c0.tile_k"]
    stages = sir.sched["f0.pipe_stages"]
    fast_math = 1 if sir.sched["f0.math_mode"] == "fast" else 0
    unroll = sir.sched["c0.unroll"]
    snake = 1 if sir.sched["c0.mma_order"] == "snake" else 0
    assert sir.swizzle is not None
    swz_B = sir.swizzle.B
    swz_M = sir.swizzle.M
    swz_S = sir.swizzle.S
    slab = sir.swizzle.slab_elems
    rpw = (bt + warps - 1) // warps
    vpl = (bv + 31) // 32
    swz_mask = ((1 << swz_B) - 1) << swz_M

    return f"""// Auto-generated by Bean Compiler (target=CUDA, zero-header NVRTC)
// Source: {sir.program.name}.bean | Schedule: {sir.schema.summary(sir.q_vec)}
// Never materializes [BT, V] logits in HBM!
typedef unsigned long long u64;

__device__ __forceinline__ int bean_swz(int idx) {{
  return idx ^ ((idx >> {swz_S}) & {swz_mask});
}}

__device__ __forceinline__ float bean_exp(float x) {{
  return {fast_math} ? __expf(x) : expf(x);
}}

__device__ __forceinline__ void online_lse_combine(
    float &m1, float &l1, float m2, float l2)
{{
  if (l2 == 0.0f) return;
  if (l1 == 0.0f) {{ m1 = m2; l1 = l2; return; }}
  float mn = fmaxf(m1, m2);
  l1 = l1 * bean_exp(m1 - mn) + l2 * bean_exp(m2 - mn);
  m1 = mn;
}}

extern "C" __global__ void __launch_bounds__({thr})
{kernel_name}(
    const float* __restrict__ H,
    const float* __restrict__ W,
    const int*   __restrict__ target,
    float*       __restrict__ loss,
    float*       __restrict__ lse,
    int BT, int V, int D)
{{
  constexpr int BT_T = {bt}, BV_T = {bv}, BK_T = {bk};
  constexpr int WARPS = {warps}, THR = {thr}, RPW = {rpw}, VPL = {vpl};
  constexpr int STAGES = {stages}, SLAB = {slab};
  constexpr int H_SLAB = BT_T * BK_T;

  int t_base = (int)blockIdx.x * BT_T;
  if (t_base >= BT) return; // CTAUniform early return!

  int tid = (int)threadIdx.x;
  int wid = tid >> 5;
  int lane = tid & 31;

  extern __shared__ float smem[];
  // Ring-buffered SMEM layout: STAGES * (H_SLAB + SLAB) floats
  float* sH_base = smem;
  float* sW_base = smem + STAGES * H_SLAB;

  // Per-warp online monoid state: Product(OnlineLSE, Sum)
  float m_run[RPW];
  float l_run[RPW];
  float z_tgt[RPW];
  int   t_idx[RPW];
  int   tgt_v[RPW];

  #pragma unroll
  for (int r = 0; r < RPW; ++r) {{
    int lr = wid * RPW + r;
    int gr = t_base + lr;
    t_idx[r] = (lr < BT_T && gr < BT) ? gr : -1;
    tgt_v[r] = (t_idx[r] >= 0) ? target[t_idx[r]] : -1;
    m_run[r] = -1e30f;
    l_run[r] = 0.0f; // l == 0.0f encodes OnlineLSEMonoid.empty (none)!
    z_tgt[r] = 0.0f;
  }}

  int num_k_tiles = (D + BK_T - 1) / BK_T;

  // Helper lambda: cooperatively load H[t_base..+BT_T, k0..+BK_T] and W[v0..+BV_T, k0..+BK_T] into `slot`
  auto load_k_tile = [&](int v0, int k0, int slot) {{
    float* sH = sH_base + slot * H_SLAB;
    float* sW = sW_base + slot * SLAB;
    for (int idx = tid; idx < H_SLAB; idx += THR) {{
      int tr = idx / BK_T;
      int kk = idx - tr * BK_T;
      int gr = t_base + tr;
      int gk = k0 + kk;
      sH[idx] = (gr < BT && gk < D) ? H[(u64)gr * (u64)D + (u64)gk] : 0.0f;
    }}
    for (int idx = tid; idx < BV_T * BK_T; idx += THR) {{
      int vr = idx / BK_T;
      int kk = idx - vr * BK_T;
      int gv = v0 + vr;
      int gk = k0 + kk;
      sW[bean_swz(idx)] = (gv < V && gk < D) ? W[(u64)gv * (u64)D + (u64)gk] : 0.0f;
    }}
  }};

  // Stream over vocabulary chunks V in steps of BV_T
  for (int v0 = 0; v0 < V; v0 += BV_T) {{
    float acc[RPW][VPL];
    #pragma unroll
    for (int r = 0; r < RPW; ++r)
      #pragma unroll
      for (int vp = 0; vp < VPL; ++vp)
        acc[r][vp] = 0.0f;

    if (STAGES == 2 && num_k_tiles > 0) {{
      load_k_tile(v0, 0, 0);
      __syncthreads();
      for (int ks = 0; ks < num_k_tiles; ++ks) {{
        int cur = ks & 1;
        int nxt = (ks + 1) & 1;
        // Stage nxt is WAR-free because previous iteration ended with __syncthreads()!
        if (ks + 1 < num_k_tiles) {{
          load_k_tile(v0, (ks + 1) * BK_T, nxt);
        }}
        const float* sH = sH_base + cur * H_SLAB;
        const float* sW = sW_base + cur * SLAB;
        #pragma unroll {unroll}
        for (int kk = 0; kk < BK_T; ++kk) {{
          float w_reg[VPL];
          #pragma unroll
          for (int vp = 0; vp < VPL; ++vp) {{
            int vc = lane + vp * 32;
            w_reg[vp] = (vc < BV_T) ? sW[bean_swz(vc * BK_T + kk)] : 0.0f;
          }}
          #pragma unroll
          for (int r = 0; r < RPW; ++r) {{
            int lr = wid * RPW + r;
            float hv = (lr < BT_T) ? sH[lr * BK_T + kk] : 0.0f;
            #pragma unroll
            for (int vp_i = 0; vp_i < VPL; ++vp_i) {{
              int vp = ({snake} && (r & 1)) ? (VPL - 1 - vp_i) : vp_i;
              acc[r][vp] = fmaf(hv, w_reg[vp], acc[r][vp]);
            }}
          }}
        }}
        __syncthreads();
      }}
    }} else {{
      for (int ks = 0; ks < num_k_tiles; ++ks) {{
        load_k_tile(v0, ks * BK_T, 0);
        __syncthreads();
        const float* sH = sH_base;
        const float* sW = sW_base;
        #pragma unroll {unroll}
        for (int kk = 0; kk < BK_T; ++kk) {{
          float w_reg[VPL];
          #pragma unroll
          for (int vp = 0; vp < VPL; ++vp) {{
            int vc = lane + vp * 32;
            w_reg[vp] = (vc < BV_T) ? sW[bean_swz(vc * BK_T + kk)] : 0.0f;
          }}
          #pragma unroll
          for (int r = 0; r < RPW; ++r) {{
            int lr = wid * RPW + r;
            float hv = (lr < BT_T) ? sH[lr * BK_T + kk] : 0.0f;
            #pragma unroll
            for (int vp_i = 0; vp_i < VPL; ++vp_i) {{
              int vp = ({snake} && (r & 1)) ? (VPL - 1 - vp_i) : vp_i;
              acc[r][vp] = fmaf(hv, w_reg[vp], acc[r][vp]);
            }}
          }}
        }}
        __syncthreads();
      }}
    }}

    // In-register warp-shuffle Product(OnlineLSE, Sum) chunk reduction (0 B SMEM!)
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {{
      float m_loc = -1e30f;
      float l_loc = 0.0f;
      float hit_loc = 0.0f;
      #pragma unroll
      for (int vp = 0; vp < VPL; ++vp) {{
        int vc = lane + vp * 32;
        int gv = v0 + vc;
        if (vc < BV_T && gv < V) {{
          float z = acc[r][vp];
          online_lse_combine(m_loc, l_loc, z, 1.0f);
          if (gv == tgt_v[r]) hit_loc += z;
        }}
      }}
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {{
        float om = __shfl_xor_sync(0xFFFFFFFFu, m_loc, off);
        float ol = __shfl_xor_sync(0xFFFFFFFFu, l_loc, off);
        online_lse_combine(m_loc, l_loc, om, ol);
        hit_loc += __shfl_xor_sync(0xFFFFFFFFu, hit_loc, off);
      }}
      online_lse_combine(m_run[r], l_run[r], m_loc, l_loc);
      z_tgt[r] += hit_loc;
    }}
  }}

  // Write-only epilogue: lane 0 of each warp writes its disjoint token rows!
  if (lane == 0) {{
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {{
      int gr = t_idx[r];
      if (gr >= 0) {{
        float lse_val = m_run[r] + logf(l_run[r]);
        lse[gr]  = lse_val;
        loss[gr] = lse_val - z_tgt[r];
      }}
    }}
  }}
}}
"""


# ============================================================================
# 3. CPU Backend (Standalone C++17 + OpenMP + AVX2/FMA SIMD)
# ============================================================================

def emit_cpu(sir: ScheduleIR, fn_name: str) -> str:
    if sir.kernel_kind == "rmsnorm_swiglu":
        return _emit_cpu_rmsnorm_swiglu(sir, fn_name)
    if sir.kernel_kind == "flce_fwd":
        return _emit_cpu_flce_fwd(sir, fn_name)
    raise NotImplementedError(f"CPU emitter not yet implemented for kind={sir.kernel_kind}")


def _emit_cpu_rmsnorm_swiglu(sir: ScheduleIR, fn_name: str) -> str:
    threads = sir.sched["p0.threads"]
    simd = sir.sched["s0.simd_width"]
    unroll = sir.sched["f0.unroll"]
    return f"""// Auto-generated by Bean Compiler (target=CPU, C++17 + OpenMP + AVX2/FMA)
// Source: {sir.program.name}.bean | Schedule: {sir.schema.summary(sir.q_vec)}
#include <cmath>
#include <cstdint>
#include <omp.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

extern "C" void {fn_name}(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ U,
    float*       __restrict__ Y,
    int R, int D, float eps)
{{
  constexpr int SIMD_W = {simd};
  #pragma omp parallel for schedule(static) num_threads({threads})
  for (int row = 0; row < R; ++row) {{
    uint64_t off = (uint64_t)row * (uint64_t)D;
    const float* xr = X + off;
    const float* ur = U + off;
    float*       yr = Y + off;

    float sum_sq = 0.0f;
    int d = 0;
#if defined(__AVX2__)
    if (SIMD_W == 8) {{
      __m256 acc0 = _mm256_setzero_ps();
      for (; d + 8 <= D; d += 8) {{
        __m256 xv = _mm256_loadu_ps(xr + d);
        acc0 = _mm256_fmadd_ps(xv, xv, acc0);
      }}
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, acc0);
      for (int j = 0; j < 8; ++j) sum_sq += tmp[j];
    }}
#endif
    for (; d < D; ++d) {{
      float v = xr[d];
      sum_sq = std::fmaf(v, v, sum_sq);
    }}

    float inv_rms = 1.0f / std::sqrt(sum_sq / (float)D + eps);
    for (int j = 0; j < D; ++j) {{
      float z = xr[j] * inv_rms * W[j];
      float silu = z / (1.0f + std::exp(-z));
      yr[j] = silu * ur[j];
    }}
  }}
}}
"""


def _emit_cpu_flce_fwd(sir: ScheduleIR, fn_name: str) -> str:
    threads = sir.sched["p0.threads"]
    bt = sir.sched["p0.tile_m"]
    bv = sir.sched["f0.tile_chunk"]
    bk = sir.sched["c0.tile_k"]
    simd = sir.sched["c0.simd_width"]
    prefetch = sir.sched["c0.prefetch"]
    return f"""// Auto-generated by Bean Compiler (target=CPU, C++17 + OpenMP + AVX2/FMA)
// Source: {sir.program.name}.bean | Schedule: {sir.schema.summary(sir.q_vec)}
// Never materializes [BT, V] logits in RAM!
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <omp.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

static inline void cpu_online_lse_combine(float &m1, float &l1, float m2, float l2) {{
  if (l2 == 0.0f) return;
  if (l1 == 0.0f) {{ m1 = m2; l1 = l2; return; }}
  float mn = (m1 > m2) ? m1 : m2;
  l1 = l1 * std::exp(m1 - mn) + l2 * std::exp(m2 - mn);
  m1 = mn;
}}

static inline float cpu_dot_tile(const float* __restrict__ a, const float* __restrict__ b, int len) {{
  float s = 0.0f;
  int k = 0;
#if defined(__AVX2__)
  if ({simd} == 8) {{
    __m256 acc = _mm256_setzero_ps();
    for (; k + 8 <= len; k += 8) {{
      acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc);
    }}
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    for (int j = 0; j < 8; ++j) s += tmp[j];
  }}
#endif
  for (; k < len; ++k) s = std::fmaf(a[k], b[k], s);
  return s;
}}

extern "C" void {fn_name}(
    const float* __restrict__ H,
    const float* __restrict__ W,
    const int*   __restrict__ target,
    float*       __restrict__ loss,
    float*       __restrict__ lse,
    int BT, int V, int D)
{{
  constexpr int BT_T = {bt}, BV_T = {bv}, BK_T = {bk};
  #pragma omp parallel for schedule(static) num_threads({threads})
  for (int t0 = 0; t0 < BT; t0 += BT_T) {{
    int t_lim = (t0 + BT_T < BT) ? (t0 + BT_T) : BT;
    int t_cnt = t_lim - t0;
    float m_run[BT_T], l_run[BT_T], z_tgt[BT_T];
    for (int r = 0; r < t_cnt; ++r) {{
      m_run[r] = -1e30f; l_run[r] = 0.0f; z_tgt[r] = 0.0f;
    }}

    // Stream over vocabulary chunks V in steps of BV_T (zero [BT, V] allocation!)
    for (int v0 = 0; v0 < V; v0 += BV_T) {{
      int v_lim = (v0 + BV_T < V) ? (v0 + BV_T) : V;
      int v_cnt = v_lim - v0;
      float z_tile[BT_T][BV_T];
      for (int r = 0; r < t_cnt; ++r)
        for (int c = 0; c < v_cnt; ++c)
          z_tile[r][c] = 0.0f;

      // Cache-blocked K-reduction
      for (int k0 = 0; k0 < D; k0 += BK_T) {{
        int k_len = (k0 + BK_T < D) ? BK_T : (D - k0);
        for (int r = 0; r < t_cnt; ++r) {{
          const float* hr = H + (uint64_t)(t0 + r) * (uint64_t)D + (uint64_t)k0;
          for (int c = 0; c < v_cnt; ++c) {{
            const float* wc = W + (uint64_t)(v0 + c) * (uint64_t)D + (uint64_t)k0;
            if ({prefetch} && (c + 1 < v_cnt)) {{
              __builtin_prefetch(W + (uint64_t)(v0 + c + 1) * (uint64_t)D + (uint64_t)k0, 0, 1);
            }}
            z_tile[r][c] += cpu_dot_tile(hr, wc, k_len);
          }}
        }}
      }}

      // OnlineLSE x Sum chunk combine
      for (int r = 0; r < t_cnt; ++r) {{
        int tgt = target[t0 + r];
        float m_c = -1e30f, l_c = 0.0f, hit_c = 0.0f;
        for (int c = 0; c < v_cnt; ++c) {{
          float z = z_tile[r][c];
          cpu_online_lse_combine(m_c, l_c, z, 1.0f);
          if (v0 + c == tgt) hit_c += z;
        }}
        cpu_online_lse_combine(m_run[r], l_run[r], m_c, l_c);
        z_tgt[r] += hit_c;
      }}
    }}

    for (int r = 0; r < t_cnt; ++r) {{
      float lse_val = m_run[r] + std::log(l_run[r]);
      lse[t0 + r]  = lse_val;
      loss[t0 + r] = lse_val - z_tgt[r];
    }}
  }}
}}
"""
