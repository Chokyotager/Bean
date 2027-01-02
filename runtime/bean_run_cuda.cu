// Bean 100% Generic CUDA Kernel Runner, Anti-Hack Auditor & L2-Flushed Timer
//
// ZERO operator-specific code! Invokes ANY Bean-compiled CUDA kernel via Driver API `void* args[]`,
// enforces hard 0-byte spill/lmem gate, Poison-NaN + 16 KB canary guard bands, full-tensor audit
// against external FP64 AST-interpreter reference binaries, and >= 2.5x L2 flushed timing.

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvrtc.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static constexpr size_t kCanaryU32   = 4096; // 16 KB each side
static constexpr uint32_t kCanaryPat = 0xDEADBEEFu;
static constexpr uint32_t kPoisonNaN = 0x7FC0BEEFu;
static constexpr uint16_t kPoisonF16 = 0x7E00u;
static constexpr uint16_t kPoisonBF16 = 0x7FC0u;

static inline float host_bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}

static inline float host_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f; std::memcpy(&f, &u, 4); return f;
}

static inline float host_f8e4m3_to_f32(uint8_t v) {
    uint32_t s = ((uint32_t)(v & 0x80u)) << 24;
    uint32_t e = (v >> 3) & 0xFu;
    uint32_t m = v & 0x7u;
    uint32_t u;
    if (e == 15u && m == 7u) { u = s | 0x7FC00000u; }
    else if (e == 0u) {
        if (m == 0u) { u = s; }
        else {
            uint32_t se = 121u;
            while ((m & 0x8u) == 0u) { m <<= 1; --se; }
            m &= 0x7u;
            u = s | (se << 23) | (m << 20);
        }
    } else {
        u = s | ((e + 120u) << 23) | (m << 20);
    }
    float f; std::memcpy(&f, &u, 4); return f;
}

static inline float host_f8e5m2_to_f32(uint8_t v) {
    return host_f16_to_f32((uint16_t)(((uint32_t)v) << 8));
}

__global__ void fill_u8_k(uint8_t *buf, size_t n, uint8_t val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = val;
}

__global__ void fill_u32_k(uint32_t *buf, size_t n, uint32_t val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = val;
}

__global__ void fill_u16_k(uint16_t *buf, size_t n, uint16_t val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = val;
}

__global__ void l2_flush_k(uint32_t *buf, size_t n, uint32_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = buf[i] ^ seed;
}

static bool read_bin(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return false;
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    out.resize(sz);
    return (sz == 0) || bool(f.read(reinterpret_cast<char *>(out.data()), sz));
}

static int parse_ptxas_int(const std::string &log, const std::string &key) {
    size_t p = log.find(key);
    if (p == std::string::npos) return 0;
    size_t end = p;
    while (end > 0 && (log[end - 1] == ' ' || log[end - 1] == '\t')) --end;
    size_t beg = end;
    while (beg > 0 && std::isdigit((unsigned char)log[beg - 1])) --beg;
    return (beg < end) ? std::atoi(log.substr(beg, end - beg).c_str()) : 0;
}

static int pick_best_gpu(int req) {
    int cnt = 0; cudaGetDeviceCount(&cnt);
    if (req >= 0 && req < cnt) return req;
    int best = 0, best_cc = -1;
    for (int i = 0; i < cnt; ++i) {
        cudaDeviceProp p{}; cudaGetDeviceProperties(&p, i);
        int cc = p.major * 10 + p.minor;
        if (cc > best_cc) { best_cc = cc; best = i; }
    }
    return best;
}

struct ArgEntry {
    std::string kind; // in_f32 | in_f16 | in_bf16 | in_i32 | in_scalar_f32 | out_f32 | out_f16 | out_bf16 | dim
    std::string path;
    std::string ref_path;
    size_t      count = 0;
    float       fval  = 0.0f;
    int         ival  = 0;
    bool        is_atomic_out = false;
    void       *d_ptr = nullptr;
    uint32_t   *d_raw = nullptr; // for guarded outputs
    size_t      payload_u32 = 0;
};

int main(int argc, char **argv) {
    std::string cu_path, kname;
    int gx = 1, gy = 1, gz = 1, bx = 1, by = 1, bz = 1;
    int smem_bytes = 0, iters = 0, warmup = -1, gpu_req = -1, is_atomic = 0;
    double tol = 1e-3;
    std::vector<ArgEntry> entries;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--cu"     && i + 1 < argc) cu_path    = argv[++i];
        else if (a == "--kernel" && i + 1 < argc) kname      = argv[++i];
        else if (a == "--grid"   && i + 1 < argc) std::sscanf(argv[++i], "%d,%d,%d", &gx, &gy, &gz);
        else if (a == "--block"  && i + 1 < argc) std::sscanf(argv[++i], "%d,%d,%d", &bx, &by, &bz);
        else if (a == "--smem"   && i + 1 < argc) smem_bytes = std::atoi(argv[++i]);
        else if (a == "--iters"  && i + 1 < argc) iters      = std::atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup     = std::atoi(argv[++i]);
        else if (a == "--gpu"    && i + 1 < argc) gpu_req    = std::atoi(argv[++i]);
        else if (a == "--tol"    && i + 1 < argc) tol        = std::atof(argv[++i]);
        else if (a == "--atomic" && i + 1 < argc) is_atomic  = std::atoi(argv[++i]);
        else if (a == "--in-f32" && i + 1 < argc) {
            ArgEntry e; e.kind = "in_f32"; e.path = argv[++i]; entries.push_back(e);
        } else if (a == "--in-f16" && i + 1 < argc) {
            ArgEntry e; e.kind = "in_f16"; e.path = argv[++i]; entries.push_back(e);
        } else if (a == "--in-bf16" && i + 1 < argc) {
            ArgEntry e; e.kind = "in_bf16"; e.path = argv[++i]; entries.push_back(e);
        } else if (a == "--in-i32" && i + 1 < argc) {
            ArgEntry e; e.kind = "in_i32"; e.path = argv[++i]; entries.push_back(e);
        } else if ((a == "--in-f8e4m3" || a == "--in-f8e5m2" || a == "--in-i8" || a == "--in-u8" || a == "--in-i4x2") && i + 1 < argc) {
            ArgEntry e; e.kind = "in_" + a.substr(5); e.path = argv[++i]; entries.push_back(e);
        } else if (a == "--in-scalar-f32" && i + 1 < argc) {
            ArgEntry e; e.kind = "in_scalar_f32"; e.fval = std::strtof(argv[++i], nullptr); entries.push_back(e);
        } else if (a == "--in-scalar-i32" && i + 1 < argc) {
            ArgEntry e; e.kind = "in_scalar_i32"; e.ival = std::atoi(argv[++i]); entries.push_back(e);
        } else if ((a == "--out-f32" || a == "--out-f32-atomic" || a == "--out-f16" || a == "--out-bf16" ||
                    a == "--out-f8e4m3" || a == "--out-f8e5m2" || a == "--out-i8" || a == "--out-u8" || a == "--out-i4x2" || a == "--out-i32") && i + 1 < argc) {
            // format: count:ref_path  (ref_path may be "-" for timing-only mode)
            std::string s = argv[++i];
            size_t col = s.find(':');
            ArgEntry e;
            e.kind = (a == "--out-f32-atomic") ? "out_f32" : ("out_" + a.substr(6));
            e.is_atomic_out = (a == "--out-f32-atomic");
            e.count = (size_t)std::strtoull(s.substr(0, col).c_str(), nullptr, 10);
            e.ref_path = (col == std::string::npos) ? "-" : s.substr(col + 1);
            entries.push_back(e);
        } else if (a == "--dim" && i + 1 < argc) {
            ArgEntry e; e.kind = "dim"; e.ival = std::atoi(argv[++i]); entries.push_back(e);
        }
    }

    int gpu = pick_best_gpu(gpu_req);
    cudaSetDevice(gpu);
    cuInit(0);
    cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, gpu);

    // Compile .cu via NVRTC
    std::ifstream cf(cu_path);
    if (!cf.is_open()) { std::printf("{\"passed\":false,\"reason\":\"OPEN_FAIL\"}\n"); return 1; }
    std::ostringstream ss; ss << cf.rdbuf();
    std::string src = ss.str();

    nvrtcProgram prog;
    nvrtcCreateProgram(&prog, src.c_str(), cu_path.c_str(), 0, nullptr, nullptr);
    std::string arch_opt = "--gpu-architecture=compute_" + std::to_string(prop.major * 10 + prop.minor);
    const char *opts[] = { arch_opt.c_str(), "--std=c++17" };
    nvrtcResult nr = nvrtcCompileProgram(prog, 2, opts);
    if (nr != NVRTC_SUCCESS) {
        size_t lsz = 0; nvrtcGetProgramLogSize(prog, &lsz);
        std::string log(lsz, '\0'); nvrtcGetProgramLog(prog, &log[0]);
        nvrtcDestroyProgram(&prog);
        std::fprintf(stderr, "NVRTC_LOG:\n%s\n", log.c_str());
        std::printf("{\"passed\":false,\"reason\":\"NVRTC_FAIL\"}\n");
        return 1;
    }
    size_t psz = 0; nvrtcGetPTXSize(prog, &psz);
    std::string ptx(psz, '\0'); nvrtcGetPTX(prog, &ptx[0]);
    nvrtcDestroyProgram(&prog);

    char info_buf[8192] = {}, err_buf[4096] = {};
    unsigned int isz = sizeof(info_buf), esz = sizeof(err_buf);
    CUjit_option jopts[] = {
        CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        CU_JIT_LOG_VERBOSE
    };
    void *jvals[] = { info_buf, (void*)(uintptr_t)isz, err_buf, (void*)(uintptr_t)esz, (void*)(uintptr_t)1 };
    CUmodule mod = nullptr; CUfunction fn = nullptr;
    if (cuModuleLoadDataEx(&mod, ptx.c_str(), 5, jopts, jvals) != CUDA_SUCCESS ||
        cuModuleGetFunction(&fn, mod, kname.c_str()) != CUDA_SUCCESS) {
        std::fprintf(stderr, "JIT_ERR:\n%s\n", err_buf);
        std::printf("{\"passed\":false,\"reason\":\"JIT_FAIL\"}\n");
        return 1;
    }
    if (smem_bytes > 48 * 1024) {
        int max_optin = 0;
        cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, gpu);
        if (smem_bytes > max_optin ||
            cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes) != CUDA_SUCCESS) {
            std::printf("{\"passed\":false,\"reason\":\"SMEM_LIMIT\",\"smem_bytes\":%d,\"max_optin\":%d}\n",
                        smem_bytes, max_optin);
            cuModuleUnload(mod); return 1;
        }
    }

    std::string jlog(info_buf);
    int regs = parse_ptxas_int(jlog, "registers");
    int spill_st = parse_ptxas_int(jlog, "bytes spill stores");
    int spill_ld = parse_ptxas_int(jlog, "bytes spill loads");
    int lmem = parse_ptxas_int(jlog, "bytes lmem");
    int attr_r = 0, attr_l = 0;
    if (cuFuncGetAttribute(&attr_r, CU_FUNC_ATTRIBUTE_NUM_REGS, fn) == CUDA_SUCCESS && attr_r > 0) regs = attr_r;
    if (cuFuncGetAttribute(&attr_l, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn) == CUDA_SUCCESS && attr_l > lmem) lmem = attr_l;
    int spill = std::max({spill_st, spill_ld, lmem});
    if (spill > 0) {
        std::printf("{\"passed\":false,\"reason\":\"SPILL_GATE\",\"regs\":%d,\"spill_bytes\":%d}\n", regs, spill);
        cuModuleUnload(mod); return 1;
    }

    // Allocate device buffers
    auto is_in_buf = [](const std::string &k) {
        return k == "in_f32" || k == "in_f16" || k == "in_bf16" || k == "in_i32" ||
               k == "in_f8e4m3" || k == "in_f8e5m2" || k == "in_i8" || k == "in_u8" || k == "in_i4x2";
    };
    auto is_out_buf = [](const std::string &k) {
        return k == "out_f32" || k == "out_f16" || k == "out_bf16" || k == "out_i32" ||
               k == "out_f8e4m3" || k == "out_f8e5m2" || k == "out_i8" || k == "out_u8" || k == "out_i4x2";
    };
    auto is_out_1b = [](const std::string &k) {
        return k == "out_f8e4m3" || k == "out_f8e5m2" || k == "out_i8" || k == "out_u8" || k == "out_i4x2";
    };
    std::vector<void*> kargs;
    for (auto &e : entries) {
        if (is_in_buf(e.kind)) {
            std::vector<uint8_t> raw;
            if (!read_bin(e.path, raw)) { std::printf("{\"passed\":false,\"reason\":\"READ_IN_FAIL\"}\n"); return 1; }
            cudaMalloc(&e.d_ptr, std::max<size_t>(raw.size(), 4));
            if (!raw.empty()) cudaMemcpy(e.d_ptr, raw.data(), raw.size(), cudaMemcpyHostToDevice);
            kargs.push_back(&e.d_ptr);
        } else if (e.kind == "in_scalar_f32") {
            kargs.push_back(&e.fval);
        } else if (e.kind == "in_scalar_i32") {
            kargs.push_back(&e.ival);
        } else if (is_out_buf(e.kind)) {
            bool is_16 = (e.kind == "out_f16" || e.kind == "out_bf16");
            bool is_8 = is_out_1b(e.kind);
            e.payload_u32 = is_8 ? ((e.count + 3) / 4) : (is_16 ? ((e.count + 1) / 2) : e.count);
            size_t tot = e.payload_u32 + 2 * kCanaryU32;
            cudaMalloc(&e.d_raw, tot * sizeof(uint32_t));
            e.d_ptr = reinterpret_cast<void *>(e.d_raw + kCanaryU32);
            fill_u32_k<<<(tot + 255) / 256, 256>>>(e.d_raw, tot, kCanaryPat);
            bool zero_init = e.is_atomic_out || (is_atomic != 0);
            if (is_8) {
                uint8_t pat8 = zero_init ? 0u : ((e.kind == "out_f8e4m3" || e.kind == "out_f8e5m2") ? 0x7Fu : 0xAAu);
                fill_u8_k<<<(e.count + 255) / 256, 256>>>(reinterpret_cast<uint8_t *>(e.d_ptr), e.count, pat8);
            } else if (is_16) {
                uint16_t pat16 = zero_init ? 0u : (e.kind == "out_f16" ? kPoisonF16 : kPoisonBF16);
                fill_u16_k<<<(e.count + 255) / 256, 256>>>(reinterpret_cast<uint16_t *>(e.d_ptr), e.count, pat16);
            } else {
                fill_u32_k<<<(e.count + 255) / 256, 256>>>(e.d_raw + kCanaryU32, e.count, zero_init ? 0u : kPoisonNaN);
            }
            kargs.push_back(&e.d_ptr);
        } else if (e.kind == "dim") {
            kargs.push_back(&e.ival);
        }
    }
    cudaDeviceSynchronize();

    if (gx <= 0 || gy <= 0 || gz <= 0 || gz > 65535) {
        std::printf("{\"passed\":false,\"reason\":\"GRID_Z_LIMIT_EXCEEDED\",\"gx\":%d,\"gy\":%d,\"gz\":%d}\n", gx, gy, gz);
        cuModuleUnload(mod); return 1;
    }

    // Launch kernel once and audit every output against AST-interpreter reference
    CUresult cr = cuLaunchKernel(fn, (unsigned)gx, (unsigned)gy, (unsigned)gz,
                                 (unsigned)bx, (unsigned)by, (unsigned)bz,
                                 (unsigned)smem_bytes, nullptr, kargs.data(), nullptr);
    cudaError_t ce = cudaDeviceSynchronize();
    if (cr != CUDA_SUCCESS || ce != cudaSuccess) {
        std::printf("{\"passed\":false,\"reason\":\"LAUNCH_ERR\",\"cu\":%d,\"ce\":%d}\n", (int)cr, (int)ce);
        cuModuleUnload(mod); return 1;
    }

    double max_abs = 0.0;
    auto audit_outputs = [&]() -> bool {
        double local_max = 0.0;
        for (auto &e : entries) {
            if (!is_out_buf(e.kind)) continue;
            size_t tot = e.payload_u32 + 2 * kCanaryU32;
            std::vector<uint32_t> h(tot);
            cudaMemcpy(h.data(), e.d_raw, tot * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < kCanaryU32; ++i) {
                if (h[i] != kCanaryPat || h[kCanaryU32 + e.payload_u32 + i] != kCanaryPat) {
                    std::printf("{\"passed\":false,\"reason\":\"CANARY_CORRUPT\"}\n");
                    return false;
                }
            }
            std::vector<uint8_t> ref_bytes;
            bool has_ref = (e.ref_path != "-");
            if (has_ref && !read_bin(e.ref_path, ref_bytes)) {
                std::printf("{\"passed\":false,\"reason\":\"READ_REF_FAIL\"}\n");
                return false;
            }
            const float *ref = has_ref ? reinterpret_cast<const float *>(ref_bytes.data()) : nullptr;
            const uint16_t *h16 = reinterpret_cast<const uint16_t *>(h.data() + kCanaryU32);
            const uint8_t *h8 = reinterpret_cast<const uint8_t *>(h.data() + kCanaryU32);
            const int8_t *hs8 = reinterpret_cast<const int8_t *>(h.data() + kCanaryU32);
            const int32_t *hi32 = reinterpret_cast<const int32_t *>(h.data() + kCanaryU32);
            for (size_t i = 0; i < e.count; ++i) {
                double v = 0.0;
                if (e.kind == "out_f32") { float vf; std::memcpy(&vf, &h[kCanaryU32 + i], 4); v = (double)vf; }
                else if (e.kind == "out_f16") v = (double)host_f16_to_f32(h16[i]);
                else if (e.kind == "out_bf16") v = (double)host_bf16_to_f32(h16[i]);
                else if (e.kind == "out_f8e4m3") v = (double)host_f8e4m3_to_f32(h8[i]);
                else if (e.kind == "out_f8e5m2") v = (double)host_f8e5m2_to_f32(h8[i]);
                else if (e.kind == "out_i8") v = (double)hs8[i];
                else if (e.kind == "out_u8" || e.kind == "out_i4x2") v = (double)h8[i];
                else if (e.kind == "out_i32") v = (double)hi32[i];
                if (!std::isfinite(v)) {
                    std::printf("{\"passed\":false,\"reason\":\"NAN_OR_UNWRITTEN\"}\n");
                    return false;
                }
                if (has_ref) {
                    double err = std::fabs(v - (double)ref[i]);
                    if (err > local_max) local_max = err;
                }
            }
        }
        if (local_max > tol) {
            std::printf("{\"passed\":false,\"reason\":\"ERR_EXCEEDS_TOL\",\"max_abs_err\":%.6e,\"tol\":%.6e}\n", local_max, tol);
            return false;
        }
        if (local_max > max_abs) max_abs = local_max;
        return true;
    };
    if (!audit_outputs()) { cuModuleUnload(mod); return 1; }

    // Optional L2-flushed timing (with steady-state warmup & per-launch atomic output reset)
    double cand_ms = 0.0;
    if (iters > 0) {
        int n_warmup = (warmup >= 0) ? warmup : 8;
        auto reset_atomic_outputs = [&]() {
            for (auto &e : entries) {
                if ((e.kind == "out_f32" || e.kind == "out_f16" || e.kind == "out_bf16") &&
                    (e.is_atomic_out || is_atomic != 0)) {
                    size_t nbytes = (e.kind == "out_f32") ? (e.count * sizeof(float)) : (e.count * sizeof(uint16_t));
                    cudaMemsetAsync(e.d_ptr, 0, nbytes, nullptr);
                }
            }
        };
        for (int w = 0; w < n_warmup; ++w) {
            reset_atomic_outputs();
            CUresult wcr = cuLaunchKernel(fn, (unsigned)gx, (unsigned)gy, (unsigned)gz,
                                          (unsigned)bx, (unsigned)by, (unsigned)bz,
                                          (unsigned)smem_bytes, nullptr, kargs.data(), nullptr);
            if (wcr != CUDA_SUCCESS) {
                std::printf("{\"passed\":false,\"reason\":\"WARMUP_LAUNCH_ERR\",\"cu\":%d}\n", (int)wcr);
                cuModuleUnload(mod); return 1;
            }
        }
        cudaDeviceSynchronize();

        size_t l2_bytes = std::max<size_t>((size_t)prop.l2CacheSize, 4ULL << 20);
        size_t felems = ((l2_bytes * 3) + 3) / 4;
        uint32_t *d_fl = nullptr; cudaMalloc(&d_fl, felems * 4);
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        std::vector<float> ts;
        for (int it = 0; it < iters; ++it) {
            // Reset atomic/Split-K outputs BEFORE L2 flush so each timed launch starts from
            // a clean zero buffer AND cold L2 cache without polluting the timed window.
            reset_atomic_outputs();
            l2_flush_k<<<(felems + 255) / 256, 256>>>(d_fl, felems, (uint32_t)(it + 1));
            cudaEventRecord(e0);
            CUresult tcr = cuLaunchKernel(fn, (unsigned)gx, (unsigned)gy, (unsigned)gz,
                                          (unsigned)bx, (unsigned)by, (unsigned)bz,
                                          (unsigned)smem_bytes, nullptr, kargs.data(), nullptr);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            if (tcr != CUDA_SUCCESS) {
                std::printf("{\"passed\":false,\"reason\":\"TIMED_LAUNCH_ERR\",\"cu\":%d}\n", (int)tcr);
                cudaEventDestroy(e0); cudaEventDestroy(e1); cudaFree(d_fl);
                cuModuleUnload(mod); return 1;
            }
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        cand_ms = ts[ts.size() / 2];
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaFree(d_fl);
        // Re-audit outputs after the full timed loop (verifies Split-K atomic reset on every iteration!)
        if (!audit_outputs()) { cuModuleUnload(mod); return 1; }
    }

    std::printf("{\"passed\":true,\"gpu\":\"%s\",\"sm\":%d,\"regs\":%d,\"spill_bytes\":%d,\"max_abs_err\":%.6e,\"cand_ms\":%.4f}\n",
                prop.name, prop.major * 10 + prop.minor, regs, spill, max_abs, cand_ms);

    for (auto &e : entries) {
        if (e.d_raw) cudaFree(e.d_raw);
        else if (e.d_ptr) cudaFree(e.d_ptr);
    }
    cuModuleUnload(mod);
    return 0;
}
