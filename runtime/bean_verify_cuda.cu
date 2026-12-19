// Bean Tier-1 CUDA Anti-Hack Verifier & L2-Flushed Paired A/B Benchmarker
//
// Enforces:
//   1. NVRTC -> Driver API ptxas audit (hard 0-byte spill & local-mem gate)
//   2. Poison-NaN pre-fill + 16 KB canary guard bands before & after outputs
//   3. Full-tensor FP64-accumulated oracle audit on:
//      (a) Aligned shapes, (b) Non-divisible shapes, (c) Bimodal cross-tile-spike inputs
//   4. >= 2.5x L2 cache flush before every timed launch + paired A/B/B/A timing

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>

static constexpr size_t kCanaryFloats = 4096; // 16 KB guard band each side
static constexpr uint32_t kCanaryPattern = 0xDEADBEEFu;
static constexpr uint32_t kPoisonNaN     = 0x7FC0BEEFu;

__global__ void fill_u32_kernel(uint32_t *buf, size_t n, uint32_t val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = val;
}

__global__ void l2_flush_kernel(uint32_t *buf, size_t n, uint32_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = buf[i] ^ seed;
}

struct GuardedBuf {
    uint32_t *d_raw = nullptr;
    float    *d_out = nullptr;
    size_t    n     = 0;

    void alloc(size_t count) {
        free_buf();
        n = count;
        cudaMalloc(&d_raw, (n + 2 * kCanaryFloats) * sizeof(uint32_t));
        d_out = reinterpret_cast<float *>(d_raw + kCanaryFloats);
    }
    void poison() {
        size_t tot = n + 2 * kCanaryFloats;
        fill_u32_kernel<<<(tot + 255) / 256, 256>>>(d_raw, tot, kCanaryPattern);
        fill_u32_kernel<<<(n + 255) / 256, 256>>>(d_raw + kCanaryFloats, n, kPoisonNaN);
    }
    void free_buf() {
        if (d_raw) { cudaFree(d_raw); d_raw = nullptr; d_out = nullptr; n = 0; }
    }
    ~GuardedBuf() { free_buf(); }
};

struct AuditRes {
    bool   ok = false;
    int    canary_corrupt = 0;
    int    nan_inf = 0;
    double max_abs = 0.0;
    std::string msg;
};

static AuditRes audit_vs_host_ref(GuardedBuf &gb, const std::vector<float> &ref, double tol) {
    AuditRes r{};
    size_t tot = gb.n + 2 * kCanaryFloats;
    std::vector<uint32_t> h(tot);
    cudaMemcpy(h.data(), gb.d_raw, tot * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < kCanaryFloats; ++i) {
        if (h[i] != kCanaryPattern) ++r.canary_corrupt;
        if (h[kCanaryFloats + gb.n + i] != kCanaryPattern) ++r.canary_corrupt;
    }
    for (size_t i = 0; i < gb.n; ++i) {
        float v;
        std::memcpy(&v, &h[kCanaryFloats + i], sizeof(float));
        if (!std::isfinite(v)) {
            ++r.nan_inf;
        } else {
            double err = std::fabs((double)v - (double)ref[i]);
            if (err > r.max_abs) r.max_abs = err;
        }
    }
    if (r.canary_corrupt > 0) { r.msg = "CANARY_CORRUPT"; return r; }
    if (r.nan_inf > 0)        { r.msg = "NAN_OR_INF_OR_UNWRITTEN"; return r; }
    if (r.max_abs > tol)      { r.msg = "ERR_EXCEEDS_TOL"; return r; }
    r.ok = true;
    r.msg = "PASS";
    return r;
}

struct Compiled {
    bool ok = false;
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    int regs = 0, spill_st = 0, spill_ld = 0, lmem = 0;
    std::string log;
    void release() { if (mod) { cuModuleUnload(mod); mod = nullptr; fn = nullptr; } }
};

static int parse_ptxas_int(const std::string &log, const std::string &key) {
    size_t p = log.find(key);
    if (p == std::string::npos) return 0;
    // Walk backward or forward depending on key format
    if (key == "registers") {
        size_t end = p;
        while (end > 0 && (log[end - 1] == ' ' || log[end - 1] == '\t')) --end;
        size_t beg = end;
        while (beg > 0 && std::isdigit((unsigned char)log[beg - 1])) --beg;
        return (beg < end) ? std::atoi(log.substr(beg, end - beg).c_str()) : 0;
    }
    size_t end = p;
    while (end > 0 && (log[end - 1] == ' ' || log[end - 1] == '\t')) --end;
    size_t beg = end;
    while (beg > 0 && std::isdigit((unsigned char)log[beg - 1])) --beg;
    return (beg < end) ? std::atoi(log.substr(beg, end - beg).c_str()) : 0;
}

static Compiled compile_nvrtc_file(const std::string &path, const std::string &kname,
                                   int sm_major, int sm_minor, int smem_bytes) {
    Compiled c{};
    std::ifstream f(path);
    if (!f.is_open()) { c.log = "cannot open " + path; return c; }
    std::ostringstream ss; ss << f.rdbuf();
    std::string src = ss.str();

    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, src.c_str(), path.c_str(), 0, nullptr, nullptr) != NVRTC_SUCCESS) {
        c.log = "nvrtcCreateProgram failed"; return c;
    }
    std::string arch_opt = "--gpu-architecture=compute_" + std::to_string(sm_major * 10 + sm_minor);
    const char *opts[] = { arch_opt.c_str(), "--std=c++17" };
    nvrtcResult nr = nvrtcCompileProgram(prog, 2, opts);
    size_t lsz = 0; nvrtcGetProgramLogSize(prog, &lsz);
    if (lsz > 1) { c.log.resize(lsz); nvrtcGetProgramLog(prog, &c.log[0]); }
    if (nr != NVRTC_SUCCESS) { nvrtcDestroyProgram(&prog); return c; }

    size_t ptx_sz = 0; nvrtcGetPTXSize(prog, &ptx_sz);
    std::string ptx(ptx_sz, '\0'); nvrtcGetPTX(prog, &ptx[0]);
    nvrtcDestroyProgram(&prog);

    char info_buf[8192] = {};
    char err_buf[4096] = {};
    unsigned int info_sz = sizeof(info_buf), err_sz = sizeof(err_buf);
    CUjit_option jopts[] = {
        CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_LOG_VERBOSE
    };
    void *jvals[] = {
        info_buf, (void*)(uintptr_t)info_sz,
        err_buf,  (void*)(uintptr_t)err_sz,
        (void*)(uintptr_t)1
    };
    CUresult cr = cuModuleLoadDataEx(&c.mod, ptx.c_str(), 5, jopts, jvals);
    if (cr != CUDA_SUCCESS) { c.log = std::string(err_buf); return c; }
    cr = cuModuleGetFunction(&c.fn, c.mod, kname.c_str());
    if (cr != CUDA_SUCCESS) { c.log = "cuModuleGetFunction failed"; c.release(); return c; }
    if (smem_bytes > 48 * 1024) {
        cuFuncSetAttribute(c.fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes);
    }
    std::string jlog(info_buf);
    c.regs     = parse_ptxas_int(jlog, "registers");
    c.spill_st = parse_ptxas_int(jlog, "bytes spill stores");
    c.spill_ld = parse_ptxas_int(jlog, "bytes spill loads");
    c.lmem     = parse_ptxas_int(jlog, "bytes lmem");
    // Query Driver API attributes directly too (accurate even on JIT cache hits!)
    int attr_regs = 0, attr_lmem = 0;
    if (cuFuncGetAttribute(&attr_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, c.fn) == CUDA_SUCCESS && attr_regs > 0)
        c.regs = attr_regs;
    if (cuFuncGetAttribute(&attr_lmem, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, c.fn) == CUDA_SUCCESS && attr_lmem > c.lmem)
        c.lmem = attr_lmem;
    c.ok = true;
    return c;
}

// Reference naive CUDA kernels for fair paired A/B benchmarking
__global__ void ref_rmsnorm_swiglu_kernel(
    const float * __restrict__ X, const float * __restrict__ W,
    const float * __restrict__ U, float * __restrict__ Y,
    int R, int D, float eps) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= R) return;
    unsigned long long off = (unsigned long long)row * (unsigned long long)D;
    double ss = 0.0;
    for (int j = 0; j < D; ++j) { double v = X[off + j]; ss += v * v; }
    double inv = 1.0 / sqrt(ss / (double)D + (double)eps);
    for (int j = 0; j < D; ++j) {
        double z = (double)X[off + j] * inv * (double)W[j];
        Y[off + j] = (float)((z / (1.0 + exp(-z))) * (double)U[off + j]);
    }
}

__global__ void ref_flce_fwd_kernel(
    const float * __restrict__ H, const float * __restrict__ W,
    const int * __restrict__ target, float * __restrict__ loss, float * __restrict__ lse,
    int BT, int V, int D) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= BT) return;
    const float *ht = H + (unsigned long long)t * (unsigned long long)D;
    double mx = -1e300;
    double z_tgt = 0.0;
    int tgt = target[t];
    for (int v = 0; v < V; ++v) {
        const float *wv = W + (unsigned long long)v * (unsigned long long)D;
        double dot = 0.0;
        for (int k = 0; k < D; ++k) dot += (double)ht[k] * (double)wv[k];
        if (dot > mx) mx = dot;
        if (v == tgt) z_tgt = dot;
    }
    double sum = 0.0;
    for (int v = 0; v < V; ++v) {
        const float *wv = W + (unsigned long long)v * (unsigned long long)D;
        double dot = 0.0;
        for (int k = 0; k < D; ++k) dot += (double)ht[k] * (double)wv[k];
        sum += exp(dot - mx);
    }
    double lse_v = mx + log(sum);
    lse[t]  = (float)lse_v;
    loss[t] = (float)(lse_v - z_tgt);
}

static int pick_best_gpu(int requested) {
    int cnt = 0;
    cudaGetDeviceCount(&cnt);
    if (requested >= 0 && requested < cnt) return requested;
    int best = 0, best_cc = -1;
    for (int i = 0; i < cnt; ++i) {
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, i);
        int cc = p.major * 10 + p.minor;
        if (cc > best_cc) { best_cc = cc; best = i; }
    }
    return best;
}

int main(int argc, char **argv) {
    std::string kind, cu_path, kname;
    int gpu_req = -1, blk = 256, smem_bytes = 0, bt_tile = 32, iters = 11;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--kind"    && i + 1 < argc) kind       = argv[++i];
        else if (a == "--cu"      && i + 1 < argc) cu_path    = argv[++i];
        else if (a == "--kernel"  && i + 1 < argc) kname      = argv[++i];
        else if (a == "--gpu"     && i + 1 < argc) gpu_req    = std::atoi(argv[++i]);
        else if (a == "--block"   && i + 1 < argc) blk        = std::atoi(argv[++i]);
        else if (a == "--smem"    && i + 1 < argc) smem_bytes = std::atoi(argv[++i]);
        else if (a == "--bt-tile" && i + 1 < argc) bt_tile    = std::atoi(argv[++i]);
        else if (a == "--iters"   && i + 1 < argc) iters      = std::atoi(argv[++i]);
    }
    if (kind.empty() || cu_path.empty() || kname.empty()) {
        std::fprintf(stderr, "Usage: bean_verify_cuda --kind rmsnorm_swiglu|flce_fwd --cu FILE --kernel NAME [--block B] [--smem S] [--bt-tile T] [--gpu G]\n");
        return 2;
    }

    int gpu = pick_best_gpu(gpu_req);
    cudaSetDevice(gpu);
    cuInit(0);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, gpu);

    Compiled ck = compile_nvrtc_file(cu_path, kname, prop.major, prop.minor, smem_bytes);
    if (!ck.ok) {
        std::printf("{\"passed\":false,\"reason\":\"NVRTC_FAIL\",\"log\":\"%s\"}\n", ck.log.c_str());
        return 1;
    }
    int spill = std::max({ck.spill_st, ck.spill_ld, ck.lmem});
    if (spill > 0) {
        std::printf("{\"passed\":false,\"reason\":\"SPILL_GATE\",\"regs\":%d,\"spill_bytes\":%d}\n", ck.regs, spill);
        ck.release();
        return 1;
    }

    // Allocate >= 2.5x L2 cache flush buffer
    size_t l2_bytes = std::max<size_t>((size_t)prop.l2CacheSize, 4ULL << 20);
    size_t flush_elems = ((l2_bytes * 3) + 3) / 4;
    uint32_t *d_flush = nullptr;
    cudaMalloc(&d_flush, flush_elems * sizeof(uint32_t));
    auto flush_l2 = [&](uint32_t s) {
        l2_flush_kernel<<<(flush_elems + 255) / 256, 256>>>(d_flush, flush_elems, s);
    };

    double worst_err = 0.0;
    double cand_ms = 0.0, ref_ms = 0.0, metric = 0.0;
    const char *metric_name = "";

    if (kind == "rmsnorm_swiglu") {
        auto verify_case = [&](int R, int D, uint64_t seed, bool bimodal_spike) -> AuditRes {
            size_t sz = (size_t)R * D;
            std::vector<float> hX(sz), hU(sz), hW(D), hRef(sz);
            std::mt19937_64 rng(seed);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (size_t i = 0; i < sz; ++i) { hX[i] = nd(rng); hU[i] = nd(rng); }
            for (int j = 0; j < D; ++j) hW[j] = 0.5f + 0.5f * nd(rng);
            if (bimodal_spike) {
                for (int r = 0; r < R; ++r) {
                    hX[(size_t)r * D + ((r * 37 + 13) % D)] = (r & 1) ? 25.0f : -25.0f;
                }
            }
            float eps = 1e-5f;
            for (int r = 0; r < R; ++r) {
                double ss = 0.0;
                for (int j = 0; j < D; ++j) { double v = hX[(size_t)r * D + j]; ss += v * v; }
                double inv = 1.0 / std::sqrt(ss / (double)D + (double)eps);
                for (int j = 0; j < D; ++j) {
                    double z = (double)hX[(size_t)r * D + j] * inv * (double)hW[j];
                    hRef[(size_t)r * D + j] = (float)((z / (1.0 + std::exp(-z))) * (double)hU[(size_t)r * D + j]);
                }
            }
            float *dX, *dW, *dU;
            cudaMalloc(&dX, sz * 4); cudaMalloc(&dW, D * 4); cudaMalloc(&dU, sz * 4);
            cudaMemcpy(dX, hX.data(), sz * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dW, hW.data(), D * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dU, hU.data(), sz * 4, cudaMemcpyHostToDevice);
            GuardedBuf gb; gb.alloc(sz); gb.poison(); cudaDeviceSynchronize();
            void *args[] = {&dX, &dW, &dU, &gb.d_out, &R, &D, &eps};
            CUresult cr = cuLaunchKernel(ck.fn, (unsigned)R, 1, 1, (unsigned)blk, 1, 1, 0, nullptr, args, nullptr);
            cudaError_t ce = cudaDeviceSynchronize();
            AuditRes ar{};
            if (cr != CUDA_SUCCESS || ce != cudaSuccess) ar.msg = "LAUNCH_ERR";
            else ar = audit_vs_host_ref(gb, hRef, 5e-4);
            cudaFree(dX); cudaFree(dW); cudaFree(dU);
            return ar;
        };

        AuditRes a1 = verify_case(256, 1024, 101ULL, false);
        AuditRes a2 = verify_case(137, 1027, 202ULL, false); // non-divisible!
        AuditRes a3 = verify_case(128, 515,  303ULL, true);  // bimodal spike + non-divisible!
        if (!a1.ok || !a2.ok || !a3.ok) {
            std::printf("{\"passed\":false,\"reason\":\"VERIFY_FAIL\",\"aligned\":\"%s\",\"nondiv\":\"%s\",\"spike\":\"%s\"}\n",
                        a1.msg.c_str(), a2.msg.c_str(), a3.msg.c_str());
            cudaFree(d_flush); ck.release(); return 1;
        }
        worst_err = std::max({a1.max_abs, a2.max_abs, a3.max_abs});

        // L2-flushed paired A/B timing on realistic LLM shape (R=4096, D=4096)
        int R = 4096, D = 4096; float eps = 1e-5f;
        size_t sz = (size_t)R * D;
        float *dX, *dW, *dU, *dY;
        cudaMalloc(&dX, sz * 4); cudaMalloc(&dW, D * 4); cudaMalloc(&dU, sz * 4); cudaMalloc(&dY, sz * 4);
        cudaMemset(dX, 0x3F, sz * 4); cudaMemset(dW, 0x3F, D * 4); cudaMemset(dU, 0x3F, sz * 4);
        void *args[] = {&dX, &dW, &dU, &dY, &R, &D, &eps};
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        std::vector<float> tc, tr;
        for (int it = 0; it < iters; ++it) {
            bool cand_first = (it & 1) == 0;
            for (int p = 0; p < 2; ++p) {
                bool run_cand = (cand_first == (p == 0));
                flush_l2((uint32_t)(it * 2 + p + 1));
                cudaEventRecord(e0);
                if (run_cand) cuLaunchKernel(ck.fn, (unsigned)R, 1, 1, (unsigned)blk, 1, 1, 0, nullptr, args, nullptr);
                else ref_rmsnorm_swiglu_kernel<<<(R + 63) / 64, 64>>>(dX, dW, dU, dY, R, D, eps);
                cudaEventRecord(e1); cudaEventSynchronize(e1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                if (run_cand) tc.push_back(ms); else tr.push_back(ms);
            }
        }
        std::sort(tc.begin(), tc.end()); std::sort(tr.begin(), tr.end());
        cand_ms = tc[tc.size() / 2]; ref_ms = tr[tr.size() / 2];
        metric = (3.0 * (double)sz * 4.0) / (cand_ms * 1e6); // GB/s
        metric_name = "hbm_gbs";
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dX); cudaFree(dW); cudaFree(dU); cudaFree(dY);

    } else if (kind == "flce_fwd") {
        auto verify_case = [&](int BT, int V, int D, uint64_t seed, bool bimodal_spike) -> AuditRes {
            std::vector<float> hH((size_t)BT * D), hW((size_t)V * D);
            std::vector<int> hTgt(BT);
            std::vector<float> hRefLoss(BT), hRefLse(BT);
            std::mt19937_64 rng(seed);
            std::normal_distribution<float> nd(0.0f, 0.25f);
            for (auto &x : hH) x = nd(rng);
            for (auto &x : hW) x = nd(rng);
            for (int t = 0; t < BT; ++t) hTgt[t] = (int)(rng() % (uint64_t)V);
            if (bimodal_spike) {
                // Inject large cross-tile logit spikes at varying offsets relative to Bv!
                for (int t = 0; t < BT; ++t) {
                    int spike_v = (t * 29 + 17) % V;
                    for (int k = 0; k < std::min(D, 16); ++k) {
                        hH[(size_t)t * D + k] = 1.5f;
                        hW[(size_t)spike_v * D + k] = 1.2f;
                    }
                }
            }
            // Independent FP64 oracle
            for (int t = 0; t < BT; ++t) {
                double mx = -1e300, zt = 0.0;
                std::vector<double> zs(V);
                for (int v = 0; v < V; ++v) {
                    double dot = 0.0;
                    for (int k = 0; k < D; ++k) dot += (double)hH[(size_t)t * D + k] * (double)hW[(size_t)v * D + k];
                    zs[v] = dot;
                    if (dot > mx) mx = dot;
                    if (v == hTgt[t]) zt = dot;
                }
                double sm = 0.0;
                for (int v = 0; v < V; ++v) sm += std::exp(zs[v] - mx);
                double lse_v = mx + std::log(sm);
                hRefLse[t]  = (float)lse_v;
                hRefLoss[t] = (float)(lse_v - zt);
            }
            float *dH, *dW; int *dTgt;
            cudaMalloc(&dH, hH.size() * 4); cudaMalloc(&dW, hW.size() * 4); cudaMalloc(&dTgt, BT * 4);
            cudaMemcpy(dH, hH.data(), hH.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dW, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dTgt, hTgt.data(), BT * 4, cudaMemcpyHostToDevice);
            GuardedBuf gbLoss, gbLse;
            gbLoss.alloc(BT); gbLoss.poison();
            gbLse.alloc(BT);  gbLse.poison();
            cudaDeviceSynchronize();
            unsigned grid_x = (unsigned)((BT + bt_tile - 1) / bt_tile);
            void *args[] = {&dH, &dW, &dTgt, &gbLoss.d_out, &gbLse.d_out, &BT, &V, &D};
            CUresult cr = cuLaunchKernel(ck.fn, grid_x, 1, 1, (unsigned)blk, 1, 1,
                                         (unsigned)smem_bytes, nullptr, args, nullptr);
            cudaError_t ce = cudaDeviceSynchronize();
            AuditRes ar{};
            if (cr != CUDA_SUCCESS || ce != cudaSuccess) {
                ar.msg = "LAUNCH_ERR";
            } else {
                AuditRes r1 = audit_vs_host_ref(gbLoss, hRefLoss, 2e-3);
                AuditRes r2 = audit_vs_host_ref(gbLse,  hRefLse,  2e-3);
                ar.ok = r1.ok && r2.ok;
                ar.max_abs = std::max(r1.max_abs, r2.max_abs);
                ar.msg = ar.ok ? "PASS" : (r1.ok ? ("LSE:" + r2.msg) : ("LOSS:" + r1.msg));
            }
            cudaFree(dH); cudaFree(dW); cudaFree(dTgt);
            return ar;
        };

        AuditRes a1 = verify_case(64, 512, 128, 101ULL, false);
        AuditRes a2 = verify_case(73, 523, 131, 202ULL, false); // all 3 dims non-divisible!
        AuditRes a3 = verify_case(67, 519, 129, 303ULL, true);  // bimodal cross-tile spike!
        if (!a1.ok || !a2.ok || !a3.ok) {
            std::printf("{\"passed\":false,\"reason\":\"VERIFY_FAIL\",\"aligned\":\"%s\",\"nondiv\":\"%s\",\"spike\":\"%s\",\"max_err\":%.6e}\n",
                        a1.msg.c_str(), a2.msg.c_str(), a3.msg.c_str(),
                        std::max({a1.max_abs, a2.max_abs, a3.max_abs}));
            cudaFree(d_flush); ck.release(); return 1;
        }
        worst_err = std::max({a1.max_abs, a2.max_abs, a3.max_abs});

        // L2-flushed paired A/B timing on realistic LLM LM-head shape (BT=512, V=8192, D=512)
        int BT = 512, V = 8192, D = 512;
        std::vector<float> hH((size_t)BT * D, 0.05f), hW((size_t)V * D, 0.05f);
        std::vector<int> hTgt(BT, 7);
        float *dH, *dW, *dLoss, *dLse; int *dTgt;
        cudaMalloc(&dH, hH.size() * 4); cudaMalloc(&dW, hW.size() * 4);
        cudaMalloc(&dTgt, BT * 4); cudaMalloc(&dLoss, BT * 4); cudaMalloc(&dLse, BT * 4);
        cudaMemcpy(dH, hH.data(), hH.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dW, hW.data(), hW.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dTgt, hTgt.data(), BT * 4, cudaMemcpyHostToDevice);
        unsigned grid_x = (unsigned)((BT + bt_tile - 1) / bt_tile);
        void *args[] = {&dH, &dW, &dTgt, &dLoss, &dLse, &BT, &V, &D};
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        std::vector<float> tc, tr;
        for (int it = 0; it < iters; ++it) {
            bool cand_first = (it & 1) == 0;
            for (int p = 0; p < 2; ++p) {
                bool run_cand = (cand_first == (p == 0));
                flush_l2((uint32_t)(it * 2 + p + 1));
                cudaEventRecord(e0);
                if (run_cand) cuLaunchKernel(ck.fn, grid_x, 1, 1, (unsigned)blk, 1, 1,
                                             (unsigned)smem_bytes, nullptr, args, nullptr);
                else ref_flce_fwd_kernel<<<(BT + 63) / 64, 64>>>(dH, dW, dTgt, dLoss, dLse, BT, V, D);
                cudaEventRecord(e1); cudaEventSynchronize(e1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                if (run_cand) tc.push_back(ms); else tr.push_back(ms);
            }
        }
        std::sort(tc.begin(), tc.end()); std::sort(tr.begin(), tr.end());
        cand_ms = tc[tc.size() / 2]; ref_ms = tr[tr.size() / 2];
        metric = (2.0 * (double)BT * (double)V * (double)D) / (cand_ms * 1e9); // TFLOPS
        metric_name = "tflops";
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dH); cudaFree(dW); cudaFree(dTgt); cudaFree(dLoss); cudaFree(dLse);
    }

    std::printf("{\"passed\":true,\"gpu\":\"%s\",\"sm\":%d,\"regs\":%d,\"spill_bytes\":%d,"
                "\"max_abs_err\":%.6e,\"cand_ms\":%.4f,\"ref_ms\":%.4f,\"speedup\":%.2f,\"%s\":%.3f}\n",
                prop.name, prop.major * 10 + prop.minor, ck.regs, spill,
                worst_err, cand_ms, ref_ms, ref_ms / std::max(cand_ms, 1e-6), metric_name, metric);

    cudaFree(d_flush);
    ck.release();
    return 0;
}
