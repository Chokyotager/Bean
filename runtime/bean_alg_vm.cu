// Bean Compile-Once CUDA-Resident Compositional Algorithmic Bytecode VM
//
// Executes batches of B arbitrary Bean compositional bytecode algorithms x T frozen
// device-side tasks in a SINGLE GPU kernel launch (ZERO per-candidate recompilation!).
// Features:
//   - 1-to-1 instruction parity with `src/bean_alg_isa.py` (16 compositional opcodes)
//   - Bit-exact counter-based PRNG matching Lean 4, Python FP64, and C++17
//   - Strict per-slot budget enforcement (steps_used <= max_steps, evals_used <= max_evals,
//     state_bytes <= max_state_bytes) and exact numerical-domain fault codes (zero silent clamping!)
//   - Read-only device-side objectives (quadratic, rosenbrock, rastrigin, ackley, schedule_landscape)
//     with independent post-execution anti-spoofing re-verification of `out_x` on device!

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr int MAX_F_REGS   = 32;
static constexpr int MAX_I_REGS   = 16;
static constexpr int MAX_B_REGS   = 8;
static constexpr int MAX_IDX_REGS = 8;
static constexpr int MAX_NESTING  = 4;

// Opcodes (must match src/bean_alg_isa.py)
static constexpr int OP_BINOP_F     = 0;
static constexpr int OP_UNOP_F      = 1;
static constexpr int OP_CMP_B       = 2;
static constexpr int OP_LOGIC_MASK  = 3;
static constexpr int OP_RAND_F      = 4;
static constexpr int OP_SAFE_IDX    = 5;
static constexpr int OP_POP_OP      = 6;
static constexpr int OP_GATHER      = 7;
static constexpr int OP_SCATTER     = 8;
static constexpr int OP_ORACLE_EVAL = 9;
static constexpr int OP_ENTER_FOR   = 10;
static constexpr int OP_ENTER_IF    = 11;
static constexpr int OP_ELSE        = 12;
static constexpr int OP_END_BLOCK   = 13;
static constexpr int OP_CAST_CONST  = 14;
static constexpr int OP_STORE_OUT   = 15;

// Tensor slots
static constexpr int T_INIT_POP = 0;
static constexpr int T_POP      = 1;
static constexpr int T_FIT      = 2;
static constexpr int T_TRIAL    = 3;
static constexpr int T_BEST_X   = 4;
static constexpr int T_BEST_F   = 5;
static constexpr int T_OUT_X    = 6;
static constexpr int T_OUT_F    = 7;

// Bounds
static constexpr int BOUND_STEPS = 0;
static constexpr int BOUND_P     = 1;
static constexpr int BOUND_D     = 2;

// Device-side objective families
static constexpr int OBJ_QUADRATIC       = 0;
static constexpr int OBJ_ROSENBROCK      = 1;
static constexpr int OBJ_RASTRIGIN       = 2;
static constexpr int OBJ_ACKLEY          = 3;
static constexpr int OBJ_SCHED_LANDSCAPE = 4;

// Fault codes
static constexpr int FAULT_OK            = 0;
static constexpr int FAULT_STEP_BUDGET   = 1;
static constexpr int FAULT_ORACLE_BUDGET = 2;
static constexpr int FAULT_STATE_BUDGET  = 3;
static constexpr int FAULT_WALL_BUDGET   = 4;
static constexpr int FAULT_INVALID_PC    = 9;
static constexpr int FAULT_DIV_ZERO      = 10;
static constexpr int FAULT_LOG_DOMAIN    = 11;
static constexpr int FAULT_SQRT_DOMAIN   = 12;
static constexpr int FAULT_RSQRT_DOMAIN  = 13;
static constexpr int FAULT_EXP_OVERFLOW  = 14;
static constexpr int FAULT_NONFINITE     = 15;

static constexpr int VM_INSTR_WORDS      = 4;

struct VMRegFrame {
    float   rf[MAX_F_REGS];
    int     ri[MAX_I_REGS];
    uint8_t rb[MAX_B_REGS];
    int     rx_p[MAX_IDX_REGS];
    int     rx_d[MAX_IDX_REGS];
};

__device__ __forceinline__ void vm_save_frame(
    VMRegFrame &dst,
    const float *rf, const int *ri, const uint8_t *rb,
    const int *rx_p, const int *rx_d
) {
    for (int k = 0; k < MAX_F_REGS; ++k) dst.rf[k] = rf[k];
    for (int k = 0; k < MAX_I_REGS; ++k) dst.ri[k] = ri[k];
    for (int k = 0; k < MAX_B_REGS; ++k) dst.rb[k] = rb[k];
    for (int k = 0; k < MAX_IDX_REGS; ++k) { dst.rx_p[k] = rx_p[k]; dst.rx_d[k] = rx_d[k]; }
}

__device__ __forceinline__ void vm_restore_frame(
    const VMRegFrame &src,
    float *rf, int *ri, uint8_t *rb,
    int *rx_p, int *rx_d
) {
    for (int k = 0; k < MAX_F_REGS; ++k) rf[k] = src.rf[k];
    for (int k = 0; k < MAX_I_REGS; ++k) ri[k] = src.ri[k];
    for (int k = 0; k < MAX_B_REGS; ++k) rb[k] = src.rb[k];
    for (int k = 0; k < MAX_IDX_REGS; ++k) { rx_p[k] = src.rx_p[k]; rx_d[k] = src.rx_d[k]; }
}

__device__ __forceinline__ bool vm_tick_step(
    int &steps_used,
    int max_steps,
    uint64_t t_start_ns,
    uint64_t max_wall_ns,
    int &fault
) {
    if (steps_used >= max_steps) {
        fault = FAULT_STEP_BUDGET;
        return false;
    }
    ++steps_used;
    if ((steps_used & 63) == 0 && max_wall_ns > 0) {
        uint64_t now_ns;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_ns));
        if (now_ns - t_start_ns > max_wall_ns) {
            fault = FAULT_WALL_BUDGET;
            return false;
        }
    }
    return true;
}

extern "C" {

struct DeviceTaskSpec {
    int32_t P;
    int32_t D;
    int32_t steps;
    int32_t seed;
    int32_t obj_kind;
    float   alpha;
    int32_t param_offset;
    int32_t init_pop_offset;
};

struct SlotResult {
    float   verified_obj;
    float   reported_f;
    int32_t fault_code;
    int32_t steps_used;
    int32_t evals_used;
    int32_t _pad;
};

} // extern "C"

// ============================================================================
// Device Bit-Exact Counter PRNG, Safe Indexing & Population Helpers
// ============================================================================

__device__ __forceinline__ uint32_t vm_prng_mix32(uint32_t seed, uint32_t stream, uint32_t step) {
    uint32_t z = (seed ^ (stream * 0x9e3779b9u) ^ (step * 0x85ebca6bu)) + 0x9e3779b9u;
    z = (z ^ (z >> 16)) * 0x85ebca6bu;
    z = (z ^ (z >> 13)) * 0xc2b2ae35u;
    return z ^ (z >> 16);
}

__device__ __forceinline__ float vm_prng_u01(uint32_t seed, uint32_t stream, uint32_t step) {
    uint32_t h = vm_prng_mix32(seed, stream, step);
    return (float)(((double)(h >> 8) + 0.5) / 16777216.0);
}

__device__ __forceinline__ float vm_prng_norm(uint32_t seed, uint32_t stream, uint32_t step) {
    uint32_t s2 = step * 2u;
    double u1 = ((double)(vm_prng_mix32(seed, stream, s2) >> 8) + 0.5) / 16777216.0;
    double u2 = ((double)(vm_prng_mix32(seed, stream, s2 + 1u) >> 8) + 0.5) / 16777216.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

__device__ __forceinline__ int vm_prng_idx(uint32_t seed, uint32_t stream, uint32_t step, int bound) {
    if (bound <= 0) return 0;
    return (int)(vm_prng_mix32(seed, stream, step) % (uint32_t)bound);
}

__device__ __forceinline__ int vm_clamp_idx(int i, int bound) {
    if (bound <= 0) return 0;
    return (i < 0) ? 0 : ((i < bound) ? i : (bound - 1));
}

__device__ __forceinline__ int vm_wrap_idx(int i, int bound) {
    if (bound <= 0) return 0;
    int r = i % bound;
    return (r < 0) ? (r + bound) : r;
}

__device__ __forceinline__ uint64_t vm_globaltimer_ns() {
    uint64_t ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
}

// ============================================================================
// Read-Only Device-Side Objective Evaluation (Zero Host Round-Trips!)
// ============================================================================

__device__ float device_eval_objective(
    const DeviceTaskSpec &task,
    const float *ro_vec,
    const float *d_shifts,
    const float *d_scales,
    const float *d_weights,
    int &fault
) {
    const int D = task.D;
    const float *sh = d_shifts + task.param_offset;
    const float *sc = d_scales + task.param_offset;
    const float *wt = d_weights + task.param_offset;
    for (int i = 0; i < D; ++i) {
        if (!isfinite(ro_vec[i])) { fault = FAULT_NONFINITE; return 0.0f; }
    }

    double res = 0.0;
    if (task.obj_kind == OBJ_QUADRATIC) {
        for (int i = 0; i < D; ++i) {
            double d = (double)ro_vec[i] - (double)sh[i];
            res += (double)sc[i] * d * d;
        }
    } else if (task.obj_kind == OBJ_ROSENBROCK) {
        double alpha = (double)task.alpha;
        for (int j = 0; j + 1 < D; j += 2) {
            double a = (double)ro_vec[j] - (double)sh[j];
            double b = (double)ro_vec[j + 1] - (double)sh[j + 1];
            double t1 = 1.0 - a;
            double t2 = b - a * a;
            res += t1 * t1 + alpha * t2 * t2;
        }
    } else if (task.obj_kind == OBJ_RASTRIGIN) {
        res = 10.0 * (double)D;
        for (int i = 0; i < D; ++i) {
            double d = (double)ro_vec[i] - (double)sh[i];
            res += d * d - 10.0 * cos(6.283185307179586 * d);
        }
    } else if (task.obj_kind == OBJ_ACKLEY) {
        double s1 = 0.0, s2 = 0.0;
        for (int i = 0; i < D; ++i) {
            double d = (double)ro_vec[i] - (double)sh[i];
            s1 += d * d;
            s2 += cos(6.283185307179586 * d);
        }
        double invD = 1.0 / (double)D;
        res = -20.0 * exp(-0.2 * sqrt(s1 * invD)) - exp(s2 * invD) + 20.0 + 2.718281828459045;
    } else if (task.obj_kind == OBJ_SCHED_LANDSCAPE) {
        // Discrete canonical Bean schedule landscape:
        // sc[i] = knob domain limit, sh[i] = optimal discrete coord, wt[i] = cost weight
        for (int i = 0; i < D; ++i) {
            int lim = (int)sc[i];
            if (lim < 1) lim = 1;
            int q = (int)llabs(llrint((double)ro_vec[i] * 2.0)) % lim;
            double diff = fabs((double)q - (double)sh[i]);
            res += (double)wt[i] * diff;
        }
    }
    float fres = (float)res;
    if (!isfinite(fres)) { fault = FAULT_NONFINITE; return 0.0f; }
    return fres;
}

// ============================================================================
// Batched CUDA-Resident Compositional Bytecode VM Kernel
// ============================================================================

__global__ void bean_alg_vm_kernel(
    int B,
    int T,
    const uint32_t * __restrict__ d_instrs,
    const int32_t  * __restrict__ d_prog_offsets, // in instruction units (each = 3 u32)
    const int32_t  * __restrict__ d_prog_lens,    // number of instructions per candidate
    const DeviceTaskSpec * __restrict__ d_tasks,
    const float    * __restrict__ d_init_pops,
    const float    * __restrict__ d_shifts,
    const float    * __restrict__ d_scales,
    const float    * __restrict__ d_weights,
    float          * __restrict__ d_workspace,    // per-slot isolated state+output+ro_buf
    int32_t                       slot_stride_f,  // floats per (b, t) slot
    int32_t                       max_steps,
    int32_t                       max_evals,
    uint64_t                      max_wall_ns,
    SlotResult     * __restrict__ d_results,
    float          * __restrict__ d_out_xs,       // optional [B*T, max_D] returned out_x
    int32_t                       max_D
) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= B * T) return;

    int b_id = slot / T;
    int t_id = slot % T;
    DeviceTaskSpec task = d_tasks[t_id];
    const int P = task.P;
    const int D = task.D;

    // Partition isolated workspace for this (candidate, task) slot (supports arbitrary D!)
    float *ws     = d_workspace + (size_t)slot * (size_t)slot_stride_f;
    float *pop    = ws;
    float *fit    = pop    + P * D;
    float *trial  = fit    + P;
    float *best_x = trial  + D;
    float *best_f = best_x + D;
    float *out_x  = best_f + 1;
    float *out_f  = out_x  + D;
    float *ro_buf = out_f  + 1;
    const float *init_pop = d_init_pops + task.init_pop_offset;

    // Initialize isolated register file (exact match to src/bean_alg_isa.py!)
    float rf[MAX_F_REGS];
    int   ri[MAX_I_REGS];
    uint8_t rb[MAX_B_REGS];
    int   rx_p[MAX_IDX_REGS];
    int   rx_d[MAX_IDX_REGS];

    rf[0] = 0.0f; rf[1] = 1.0f; rf[2] = -1.0f; rf[3] = 0.5f;
    rf[4] = 0.25f; rf[5] = 0.1f; rf[6] = 2.0f; rf[7] = -0.5f;
    for (int k = 8; k < MAX_F_REGS; ++k) rf[k] = 0.0f;

    ri[0] = 0; ri[1] = 1; ri[2] = task.steps; ri[3] = task.seed; ri[4] = P; ri[5] = D;
    for (int k = 6; k < MAX_I_REGS; ++k) ri[k] = 0;

    rb[0] = 1; rb[1] = 0;
    for (int k = 2; k < MAX_B_REGS; ++k) rb[k] = 0;

    for (int k = 0; k < MAX_IDX_REGS; ++k) { rx_p[k] = 0; rx_d[k] = 0; }

    // Bounded loop + lexical register scope stack
    int loop_iter[MAX_NESTING];
    int loop_bound[MAX_NESTING];
    int loop_iv_dst[MAX_NESTING];
    int loop_idx_dim[MAX_NESTING];
    int loop_idx_dst[MAX_NESTING];
    int loop_sp = 0;
    VMRegFrame scope_stack[MAX_NESTING];
    int scope_sp = 0;

    int prog_off = d_prog_offsets[b_id];
    int prog_len = d_prog_lens[b_id];
    int pc = 0;
    int steps_used = 0;
    int evals_used = 0;
    int fault = FAULT_OK;
    const uint64_t t_start_ns = vm_globaltimer_ns();

    while (pc < prog_len && fault == FAULT_OK) {
        size_t iidx = ((size_t)prog_off + (size_t)pc) * (size_t)VM_INSTR_WORDS;
        uint32_t w0 = d_instrs[iidx + 0];
        uint32_t w1 = d_instrs[iidx + 1];
        uint32_t w2 = d_instrs[iidx + 2];
        uint32_t w3 = d_instrs[iidx + 3];

        int op      = (int)(w0 & 0xFFu);
        int sub     = (int)((w0 >> 8) & 0xFFu);
        int dst     = (int)((w0 >> 16) & 0xFFu);
        int a       = (int)((w0 >> 24) & 0xFFu);
        int b       = (int)(w1 & 0xFFu);
        int c_s     = (int)(int8_t)((w1 >> 8) & 0xFFu);
        int c_u     = (int)((w1 >> 8) & 0xFFu);
        int jump_pc = (int)w3;
        float imm_f = __uint_as_float(w2);

        // Unified logical step accounting: every statement & control-entry costs 1 logical step;
        // structural block-close markers (OP_ELSE, OP_END_BLOCK) do not add phantom steps.
        if (op != OP_ELSE && op != OP_END_BLOCK) {
            if (!vm_tick_step(steps_used, max_steps, t_start_ns, max_wall_ns, fault)) break;
        }

        switch (op) {
        case OP_BINOP_F: {
            float l = rf[a], r = rf[b], res = 0.0f;
            if      (sub == 0) res = l + r;
            else if (sub == 1) res = l - r;
            else if (sub == 2) res = l * r;
            else if (sub == 3) {
                if (r == 0.0f) { fault = FAULT_DIV_ZERO; break; }
                res = l / r;
            }
            else if (sub == 4) res = fmaxf(l, r);
            else               res = fminf(l, r);
            if (!isfinite(res)) { fault = FAULT_NONFINITE; break; }
            rf[dst] = res;
            ++pc;
            break;
        }
        case OP_UNOP_F: {
            float v = rf[a], res = 0.0f;
            if      (sub == 0) res = -v;
            else if (sub == 1) {
                res = expf(v);
                if (!isfinite(res)) { fault = FAULT_EXP_OVERFLOW; break; }
            }
            else if (sub == 2) {
                if (v <= 0.0f) { fault = FAULT_LOG_DOMAIN; break; }
                res = logf(v);
            }
            else if (sub == 3) {
                if (v < 0.0f) { fault = FAULT_SQRT_DOMAIN; break; }
                res = sqrtf(v);
            }
            else if (sub == 4) {
                if (v <= 0.0f) { fault = FAULT_RSQRT_DOMAIN; break; }
                res = 1.0f / sqrtf(v);
            }
            else if (sub == 5) res = tanhf(v);
            else if (sub == 6) res = fabsf(v);
            else if (sub == 7) res = sinf(v);
            else if (sub == 8) res = cosf(v);
            else               res = erff(v);
            if (!isfinite(res)) { fault = FAULT_NONFINITE; break; }
            rf[dst] = res;
            ++pc;
            break;
        }
        case OP_CMP_B: {
            float l = rf[a], r = rf[b];
            bool res = false;
            if      (sub == 0) res = (l < r);
            else if (sub == 1) res = (l <= r);
            else if (sub == 2) res = (l > r);
            else if (sub == 3) res = (l >= r);
            else if (sub == 4) res = (l == r);
            else               res = (l != r);
            rb[dst] = res ? 1 : 0;
            ++pc;
            break;
        }
        case OP_LOGIC_MASK: {
            if      (sub == 0) rb[dst] = (rb[a] && rb[b]) ? 1 : 0;
            else if (sub == 1) rb[dst] = (rb[a] || rb[b]) ? 1 : 0;
            else if (sub == 2) rb[dst] = rb[a] ? 0 : 1;
            else               rf[dst] = rb[a] ? rf[b] : rf[c_u];
            ++pc;
            break;
        }
        case OP_RAND_F: {
            uint32_t sd = (uint32_t)task.seed;
            uint32_t st = (uint32_t)(ri[a] + c_u);
            uint32_t sp = (uint32_t)ri[b];
            float res = (sub == 0) ? vm_prng_u01(sd, st, sp) : vm_prng_norm(sd, st, sp);
            if (!isfinite(res)) { fault = FAULT_NONFINITE; break; }
            rf[dst] = res;
            ++pc;
            break;
        }
        case OP_SAFE_IDX: {
            int dim_id = (sub >> 2) & 3;
            int mode = sub & 3;
            int lim = (dim_id == BOUND_P) ? P : D;
            int ix = 0;
            if      (mode == 0) ix = vm_clamp_idx(ri[a] + c_s, lim);
            else if (mode == 1) ix = vm_wrap_idx(ri[a] + c_s, lim);
            else                ix = vm_prng_idx((uint32_t)task.seed, (uint32_t)(ri[a] + c_u), (uint32_t)ri[b], lim);
            if (dim_id == BOUND_P) rx_p[dst] = ix; else rx_d[dst] = ix;
            ++pc;
            break;
        }
        case OP_POP_OP: {
            const float *arr = (a == T_FIT) ? fit : ((a == T_TRIAL) ? trial : best_x);
            int len = (b == BOUND_P) ? P : D;
            if (sub == 0) { // argmin
                int bi = 0; float bv = arr[0];
                for (int k = 1; k < len; ++k) if (arr[k] < bv) { bv = arr[k]; bi = k; }
                if (b == BOUND_P) rx_p[dst] = bi; else rx_d[dst] = bi;
            } else if (sub == 1) { // argmax
                int bi = 0; float bv = arr[0];
                for (int k = 1; k < len; ++k) if (arr[k] > bv) { bv = arr[k]; bi = k; }
                if (b == BOUND_P) rx_p[dst] = bi; else rx_d[dst] = bi;
            } else if (sub == 2) { // reduce_min
                float bv = arr[0];
                for (int k = 1; k < len; ++k) if (arr[k] < bv) bv = arr[k];
                rf[dst] = bv;
            } else if (sub == 3) { // reduce_max
                float bv = arr[0];
                for (int k = 1; k < len; ++k) if (arr[k] > bv) bv = arr[k];
                rf[dst] = bv;
            } else if (sub == 4) { // reduce_mean
                double s = 0.0;
                for (int k = 0; k < len; ++k) s += (double)arr[k];
                rf[dst] = (float)(s / (double)len);
            } else if (sub == 5) { // reduce_sum
                double s = 0.0;
                for (int k = 0; k < len; ++k) s += (double)arr[k];
                rf[dst] = (float)s;
            } else { // rank_of
                int qidx = (b == BOUND_P) ? rx_p[c_u] : rx_d[c_u];
                float vi = arr[qidx];
                int rk = 0;
                for (int k = 0; k < len; ++k) if (arr[k] < vi || (arr[k] == vi && k < qidx)) ++rk;
                ri[dst] = rk;
            }
            ++pc;
            break;
        }
        case OP_GATHER: {
            float v = 0.0f;
            if      (sub == T_INIT_POP) v = init_pop[rx_p[a] * D + rx_d[b]];
            else if (sub == T_POP)      v = pop[rx_p[a] * D + rx_d[b]];
            else if (sub == T_FIT)      v = fit[rx_p[a]];
            else if (sub == T_TRIAL)    v = trial[rx_d[a]];
            else if (sub == T_BEST_X)   v = best_x[rx_d[a]];
            else if (sub == T_BEST_F)   v = best_f[0];
            if (!isfinite(v)) { fault = FAULT_NONFINITE; break; }
            rf[dst] = v;
            ++pc;
            break;
        }
        case OP_SCATTER: {
            int is_add = (sub >> 4) & 1;
            int tslot = sub & 0x0F;
            float v = rf[c_u];
            if (!isfinite(v)) { fault = FAULT_NONFINITE; break; }
            float *tgt = nullptr;
            if      (tslot == T_POP)    tgt = &pop[rx_p[a] * D + rx_d[b]];
            else if (tslot == T_FIT)    tgt = &fit[rx_p[a]];
            else if (tslot == T_TRIAL)  tgt = &trial[rx_d[a]];
            else if (tslot == T_BEST_X) tgt = &best_x[rx_d[a]];
            else if (tslot == T_BEST_F) tgt = &best_f[0];
            if (tgt != nullptr) {
                float nv = is_add ? (*tgt + v) : v;
                if (!isfinite(nv)) { fault = FAULT_NONFINITE; break; }
                *tgt = nv;
            }
            ++pc;
            break;
        }
        case OP_ORACLE_EVAL: {
            if (evals_used >= max_evals) { fault = FAULT_ORACLE_BUDGET; break; }
            ++evals_used;
            const float *src = nullptr;
            if      (sub == T_POP)      src = pop + rx_p[a] * D;
            else if (sub == T_INIT_POP) src = init_pop + rx_p[a] * D;
            else if (sub == T_TRIAL)    src = trial;
            else                        src = best_x;
            for (int k = 0; k < D; ++k) ro_buf[k] = src[k];
            float fval = device_eval_objective(task, ro_buf, d_shifts, d_scales, d_weights, fault);
            if (fault != FAULT_OK) break;
            rf[dst] = fval;
            ++pc;
            break;
        }
        case OP_ENTER_FOR: {
            int lim = (sub == BOUND_STEPS) ? task.steps : ((sub == BOUND_P) ? P : D);
            if (jump_pc < 0 || jump_pc >= prog_len) { fault = FAULT_INVALID_PC; break; }
            if (lim <= 0) {
                pc = jump_pc + 1;
            } else {
                if (!vm_tick_step(steps_used, max_steps, t_start_ns, max_wall_ns, fault)) break;
                if (loop_sp >= MAX_NESTING || scope_sp >= MAX_NESTING) { fault = FAULT_INVALID_PC; break; }
                vm_save_frame(scope_stack[scope_sp++], rf, ri, rb, rx_p, rx_d);
                loop_iter[loop_sp] = 0;
                loop_bound[loop_sp] = lim;
                loop_iv_dst[loop_sp] = dst;
                loop_idx_dim[loop_sp] = sub;
                loop_idx_dst[loop_sp] = a;
                ri[dst] = 0;
                if (sub == BOUND_P) rx_p[a] = 0;
                else if (sub == BOUND_D) rx_d[a] = 0;
                ++loop_sp;
                ++pc;
            }
            break;
        }
        case OP_ENTER_IF: {
            if (jump_pc < 0 || jump_pc > prog_len) { fault = FAULT_INVALID_PC; break; }
            if (rb[a]) {
                if (scope_sp >= MAX_NESTING) { fault = FAULT_INVALID_PC; break; }
                vm_save_frame(scope_stack[scope_sp++], rf, ri, rb, rx_p, rx_d);
                ++pc;
            } else {
                if (sub == 1) { // has else branch -> push scope frame for else body
                    if (scope_sp >= MAX_NESTING) { fault = FAULT_INVALID_PC; break; }
                    vm_save_frame(scope_stack[scope_sp++], rf, ri, rb, rx_p, rx_d);
                }
                pc = jump_pc;
            }
            break;
        }
        case OP_ELSE: {
            if (jump_pc < 0 || jump_pc > prog_len || scope_sp <= 0) { fault = FAULT_INVALID_PC; break; }
            vm_restore_frame(scope_stack[--scope_sp], rf, ri, rb, rx_p, rx_d);
            pc = jump_pc;
            break;
        }
        case OP_END_BLOCK: {
            if (sub == 1) { // END of FOR loop
                if (loop_sp <= 0 || scope_sp <= 0 || jump_pc < 0 || jump_pc >= prog_len) { fault = FAULT_INVALID_PC; break; }
                int top = loop_sp - 1;
                int nxt = loop_iter[top] + 1;
                if (nxt < loop_bound[top]) {
                    if (!vm_tick_step(steps_used, max_steps, t_start_ns, max_wall_ns, fault)) break;
                    vm_restore_frame(scope_stack[scope_sp - 1], rf, ri, rb, rx_p, rx_d);
                    loop_iter[top] = nxt;
                    ri[loop_iv_dst[top]] = nxt;
                    if (loop_idx_dim[top] == BOUND_P) rx_p[loop_idx_dst[top]] = nxt;
                    else if (loop_idx_dim[top] == BOUND_D) rx_d[loop_idx_dst[top]] = nxt;
                    pc = jump_pc + 1;
                } else {
                    vm_restore_frame(scope_stack[--scope_sp], rf, ri, rb, rx_p, rx_d);
                    --loop_sp;
                    ++pc;
                }
            } else { // END of IF block
                if (scope_sp <= 0) { fault = FAULT_INVALID_PC; break; }
                vm_restore_frame(scope_stack[--scope_sp], rf, ri, rb, rx_p, rx_d);
                ++pc;
            }
            break;
        }
        case OP_CAST_CONST: {
            if      (sub == 0) rf[dst] = (float)ri[a];
            else if (sub == 1) ri[dst] = (int)rf[a];
            else               rf[dst] = imm_f;
            ++pc;
            break;
        }
        case OP_STORE_OUT: {
            float v = rf[c_u];
            if (!isfinite(v)) { fault = FAULT_NONFINITE; break; }
            if (sub == T_OUT_X) out_x[rx_d[a]] = v;
            else if (sub == T_OUT_F) out_f[0] = v;
            ++pc;
            break;
        }
        default:
            ++pc;
            break;
        }
    }

    // Independent device-side re-verification of returned `out_x` across ALL D elements!
    float ver_obj = 0.0f;
    if (fault == FAULT_OK) {
        for (int k = 0; k < D; ++k) ro_buf[k] = out_x[k];
        ver_obj = device_eval_objective(task, ro_buf, d_shifts, d_scales, d_weights, fault);
    }

    if (d_out_xs != nullptr) {
        for (int k = 0; k < D; ++k) d_out_xs[(size_t)slot * (size_t)max_D + k] = out_x[k];
    }

    SlotResult sr;
    sr.verified_obj = ver_obj;
    sr.reported_f   = out_f[0];
    sr.fault_code   = fault;
    sr.steps_used   = steps_used;
    sr.evals_used   = evals_used;
    sr._pad         = 0;
    d_results[slot] = sr;
}

// ============================================================================
// Persistent Host C ABI (Loaded Once via ctypes — Zero Recompilation!)
// ============================================================================

static int g_vm_gpu = -1;

static void vm_select_best_gpu() {
    if (g_vm_gpu >= 0) { cudaSetDevice(g_vm_gpu); return; }
    int cnt = 0;
    cudaGetDeviceCount(&cnt);
    int best = 0, best_cc = -1;
    for (int i = 0; i < cnt; ++i) {
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, i);
        int cc = p.major * 10 + p.minor;
        if (cc > best_cc) { best_cc = cc; best = i; }
    }
    g_vm_gpu = best;
    cudaSetDevice(g_vm_gpu);
}

extern "C" int bean_vm_run_batch(
    int32_t B,
    int32_t T,
    const uint32_t *h_instrs,
    int32_t total_instr_words,
    const int32_t *h_prog_offsets,
    const int32_t *h_prog_lens,
    const DeviceTaskSpec *h_tasks,
    const float *h_init_pops,
    int32_t total_init_pop_floats,
    const float *h_shifts,
    const float *h_scales,
    const float *h_weights,
    int32_t total_param_floats,
    int32_t max_steps,
    int32_t max_evals,
    int32_t max_state_bytes,
    double  max_wall_ms,
    SlotResult *h_results,
    float *h_out_xs,
    int32_t max_D,
    double *out_gpu_ms
) {
    if (B <= 0 || T <= 0) return -1;
    if (total_instr_words < 0 || (total_instr_words % VM_INSTR_WORDS) != 0) return -3;
    int64_t total_instrs = (int64_t)total_instr_words / (int64_t)VM_INSTR_WORDS;
    for (int b = 0; b < B; ++b) {
        if (h_prog_offsets[b] < 0 || h_prog_lens[b] < 0 ||
            (int64_t)h_prog_offsets[b] + (int64_t)h_prog_lens[b] > total_instrs) {
            return -3;
        }
    }
    vm_select_best_gpu();

    // Compute per-slot workspace size & enforce strict state byte budget!
    int max_P = 1, max_d_seen = 1;
    int32_t worst_state_bytes = 0;
    for (int t = 0; t < T; ++t) {
        int P = h_tasks[t].P, D = h_tasks[t].D;
        if (P > max_P) max_P = P;
        if (D > max_d_seen) max_d_seen = D;
        int32_t sb = (P * D + P + D + D + 1) * 4;
        if (sb > worst_state_bytes) worst_state_bytes = sb;
    }
    if (worst_state_bytes > max_state_bytes) {
        for (int i = 0; i < B * T; ++i) {
            h_results[i] = {0.0f, 0.0f, FAULT_STATE_BUDGET, 0, 0, 0};
        }
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        return 0;
    }

    // pop[P*D] + fit[P] + trial[D] + best_x[D] + best_f[1] + out_x[D] + out_f[1] + ro_buf[D]
    int32_t slot_stride_f = max_P * max_d_seen + max_P + 4 * max_d_seen + 2;
    size_t total_slots = (size_t)B * (size_t)T;
    uint64_t max_wall_ns = (max_wall_ms > 0.0) ? (uint64_t)(max_wall_ms * 1.0e6) : 0ULL;

    uint32_t *d_instrs = nullptr;
    int32_t *d_poff = nullptr, *d_plen = nullptr;
    DeviceTaskSpec *d_tasks = nullptr;
    float *d_init = nullptr, *d_sh = nullptr, *d_sc = nullptr, *d_wt = nullptr;
    float *d_ws = nullptr, *d_out_xs = nullptr;
    SlotResult *d_res = nullptr;

    cudaMalloc(&d_instrs, std::max<size_t>(total_instr_words, 1) * sizeof(uint32_t));
    cudaMalloc(&d_poff,   B * sizeof(int32_t));
    cudaMalloc(&d_plen,   B * sizeof(int32_t));
    cudaMalloc(&d_tasks,  T * sizeof(DeviceTaskSpec));
    cudaMalloc(&d_init,   std::max<size_t>(total_init_pop_floats, 1) * sizeof(float));
    cudaMalloc(&d_sh,     std::max<size_t>(total_param_floats, 1) * sizeof(float));
    cudaMalloc(&d_sc,     std::max<size_t>(total_param_floats, 1) * sizeof(float));
    cudaMalloc(&d_wt,     std::max<size_t>(total_param_floats, 1) * sizeof(float));
    cudaMalloc(&d_ws,     total_slots * (size_t)slot_stride_f * sizeof(float));
    cudaMalloc(&d_res,    total_slots * sizeof(SlotResult));
    if (h_out_xs != nullptr && max_D > 0) {
        cudaMalloc(&d_out_xs, total_slots * (size_t)max_D * sizeof(float));
    }

    if (total_instr_words > 0)
        cudaMemcpy(d_instrs, h_instrs, total_instr_words * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_poff, h_prog_offsets, B * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_plen, h_prog_lens,    B * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tasks, h_tasks,       T * sizeof(DeviceTaskSpec), cudaMemcpyHostToDevice);
    if (total_init_pop_floats > 0)
        cudaMemcpy(d_init, h_init_pops, total_init_pop_floats * sizeof(float), cudaMemcpyHostToDevice);
    if (total_param_floats > 0) {
        cudaMemcpy(d_sh, h_shifts,  total_param_floats * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sc, h_scales,  total_param_floats * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt, h_weights, total_param_floats * sizeof(float), cudaMemcpyHostToDevice);
    }
    cudaMemset(d_ws, 0, total_slots * (size_t)slot_stride_f * sizeof(float));

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    int threads = 128;
    int blocks = (int)((total_slots + threads - 1) / threads);

    cudaEventRecord(e0);
    bean_alg_vm_kernel<<<blocks, threads>>>(
        B, T, d_instrs, d_poff, d_plen, d_tasks, d_init, d_sh, d_sc, d_wt,
        d_ws, slot_stride_f, max_steps, max_evals, max_wall_ns, d_res, d_out_xs, max_D
    );
    cudaEventRecord(e1);
    cudaError_t ce = cudaDeviceSynchronize();
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    if (out_gpu_ms) *out_gpu_ms = (double)ms;

    if (ce == cudaSuccess) {
        cudaMemcpy(h_results, d_res, total_slots * sizeof(SlotResult), cudaMemcpyDeviceToHost);
        if (h_out_xs != nullptr && d_out_xs != nullptr) {
            cudaMemcpy(h_out_xs, d_out_xs, total_slots * (size_t)max_D * sizeof(float), cudaMemcpyDeviceToHost);
        }
    }

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_instrs); cudaFree(d_poff); cudaFree(d_plen); cudaFree(d_tasks);
    cudaFree(d_init); cudaFree(d_sh); cudaFree(d_sc); cudaFree(d_wt);
    cudaFree(d_ws); cudaFree(d_res);
    if (d_out_xs) cudaFree(d_out_xs);

    return (ce == cudaSuccess) ? 0 : (int)ce;
}
