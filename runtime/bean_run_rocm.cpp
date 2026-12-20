// Bean 100% Generic ROCm/HIP Kernel Runner, Anti-Hack Auditor & L2-Flushed Timer
//
// ZERO operator-specific code! Invokes ANY Bean-compiled ROCm/HIP kernel via HIPRTC +
// `hipModuleLaunchKernel`, enforces Poison-NaN + 16 KB canary guard bands, full-tensor audit
// against external FP64 AST-interpreter reference binaries, and >= 2.5x L2 flushed timing.
//
// Build on ROCm host:
//   hipcc -O3 -std=c++17 runtime/bean_run_rocm.cpp -o build/bean_run_rocm -lhiprtc

#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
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

static constexpr size_t kCanaryU32    = 4096; // 16 KB each side
static constexpr uint32_t kCanaryPat  = 0xDEADBEEFu;
static constexpr uint32_t kPoisonNaN  = 0x7FC0BEEFu;
static constexpr uint16_t kPoisonF16  = 0x7E00u;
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

static int pick_best_gpu(int req) {
    int cnt = 0; (void)hipGetDeviceCount(&cnt);
    if (req >= 0 && req < cnt) return req;
    int best = 0; size_t best_mem = 0;
    for (int i = 0; i < cnt; ++i) {
        hipDeviceProp_t p{}; (void)hipGetDeviceProperties(&p, i);
        if (p.totalGlobalMem > best_mem) { best_mem = p.totalGlobalMem; best = i; }
    }
    return best;
}

struct ArgEntry {
    std::string kind;
    std::string path;
    std::string ref_path;
    size_t      count = 0;
    float       fval  = 0.0f;
    int         ival  = 0;
    bool        is_atomic_out = false;
    void       *d_ptr = nullptr;
    uint32_t   *d_raw = nullptr;
    size_t      payload_u32 = 0;
};

int main(int argc, char **argv) {
    std::string hip_path, kname;
    int gx = 1, gy = 1, gz = 1, bx = 1, by = 1, bz = 1;
    int smem_bytes = 0, iters = 0, gpu_req = -1, is_atomic = 0;
    double tol = 1e-3;
    std::vector<ArgEntry> entries;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      ((a == "--hip" || a == "--cu") && i + 1 < argc) hip_path = argv[++i];
        else if (a == "--kernel" && i + 1 < argc) kname      = argv[++i];
        else if (a == "--grid"   && i + 1 < argc) std::sscanf(argv[++i], "%d,%d,%d", &gx, &gy, &gz);
        else if (a == "--block"  && i + 1 < argc) std::sscanf(argv[++i], "%d,%d,%d", &bx, &by, &bz);
        else if (a == "--smem"   && i + 1 < argc) smem_bytes = std::atoi(argv[++i]);
        else if (a == "--iters"  && i + 1 < argc) iters      = std::atoi(argv[++i]);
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
        } else if (a == "--in-scalar-f32" && i + 1 < argc) {
            ArgEntry e; e.kind = "in_scalar_f32"; e.fval = std::strtof(argv[++i], nullptr); entries.push_back(e);
        } else if (a == "--in-scalar-i32" && i + 1 < argc) {
            ArgEntry e; e.kind = "in_scalar_i32"; e.ival = std::atoi(argv[++i]); entries.push_back(e);
        } else if ((a == "--out-f32" || a == "--out-f32-atomic" || a == "--out-f16" || a == "--out-bf16") && i + 1 < argc) {
            std::string s = argv[++i];
            size_t col = s.find(':');
            ArgEntry e;
            e.kind = (a == "--out-f16") ? "out_f16" : (a == "--out-bf16" ? "out_bf16" : "out_f32");
            e.is_atomic_out = (a == "--out-f32-atomic");
            e.count = (size_t)std::strtoull(s.substr(0, col).c_str(), nullptr, 10);
            e.ref_path = (col == std::string::npos) ? "-" : s.substr(col + 1);
            entries.push_back(e);
        } else if (a == "--dim" && i + 1 < argc) {
            ArgEntry e; e.kind = "dim"; e.ival = std::atoi(argv[++i]); entries.push_back(e);
        }
    }

    int gpu = pick_best_gpu(gpu_req);
    (void)hipSetDevice(gpu);
    hipDeviceProp_t prop{}; (void)hipGetDeviceProperties(&prop, gpu);

    std::ifstream cf(hip_path);
    if (!cf.is_open()) { std::printf("{\"passed\":false,\"reason\":\"OPEN_FAIL\"}\n"); return 1; }
    std::ostringstream ss; ss << cf.rdbuf();
    std::string src = ss.str();

    hiprtcProgram prog;
    hiprtcCreateProgram(&prog, src.c_str(), hip_path.c_str(), 0, nullptr, nullptr);
    std::string arch_opt = std::string("--offload-arch=") + prop.gcnArchName;
    const char *opts[] = { arch_opt.c_str(), "-std=c++17", "-O3" };
    hiprtcResult hr = hiprtcCompileProgram(prog, 3, opts);
    if (hr != HIPRTC_SUCCESS) {
        size_t lsz = 0; hiprtcGetProgramLogSize(prog, &lsz);
        std::string log(lsz, '\0'); hiprtcGetProgramLog(prog, &log[0]);
        hiprtcDestroyProgram(&prog);
        std::fprintf(stderr, "HIPRTC_LOG:\n%s\n", log.c_str());
        std::printf("{\"passed\":false,\"reason\":\"HIPRTC_FAIL\"}\n");
        return 1;
    }
    size_t csz = 0; hiprtcGetCodeSize(prog, &csz);
    std::vector<char> code(csz); hiprtcGetCode(prog, code.data());
    hiprtcDestroyProgram(&prog);

    hipModule_t mod = nullptr; hipFunction_t fn = nullptr;
    if (hipModuleLoadData(&mod, code.data()) != hipSuccess ||
        hipModuleGetFunction(&fn, mod, kname.c_str()) != hipSuccess) {
        std::printf("{\"passed\":false,\"reason\":\"HIP_LOAD_FAIL\"}\n");
        return 1;
    }

    std::vector<void*> kargs;
    for (auto &e : entries) {
        if (e.kind == "in_f32" || e.kind == "in_f16" || e.kind == "in_bf16" || e.kind == "in_i32") {
            std::vector<uint8_t> raw;
            if (!read_bin(e.path, raw)) { std::printf("{\"passed\":false,\"reason\":\"READ_IN_FAIL\"}\n"); return 1; }
            (void)hipMalloc(&e.d_ptr, std::max<size_t>(raw.size(), 4));
            if (!raw.empty()) (void)hipMemcpy(e.d_ptr, raw.data(), raw.size(), hipMemcpyHostToDevice);
            kargs.push_back(&e.d_ptr);
        } else if (e.kind == "in_scalar_f32") {
            kargs.push_back(&e.fval);
        } else if (e.kind == "in_scalar_i32") {
            kargs.push_back(&e.ival);
        } else if (e.kind == "out_f32" || e.kind == "out_f16" || e.kind == "out_bf16") {
            bool is_16 = (e.kind == "out_f16" || e.kind == "out_bf16");
            e.payload_u32 = is_16 ? ((e.count + 1) / 2) : e.count;
            size_t tot = e.payload_u32 + 2 * kCanaryU32;
            (void)hipMalloc(&e.d_raw, tot * sizeof(uint32_t));
            e.d_ptr = reinterpret_cast<void *>(e.d_raw + kCanaryU32);
            hipLaunchKernelGGL(fill_u32_k, dim3((tot + 255) / 256), dim3(256), 0, 0, e.d_raw, tot, kCanaryPat);
            bool zero_init = e.is_atomic_out || (is_atomic != 0);
            if (is_16) {
                uint16_t pat16 = zero_init ? 0u : (e.kind == "out_f16" ? kPoisonF16 : kPoisonBF16);
                hipLaunchKernelGGL(fill_u16_k, dim3((e.count + 255) / 256), dim3(256), 0, 0,
                                   reinterpret_cast<uint16_t *>(e.d_ptr), e.count, pat16);
            } else {
                hipLaunchKernelGGL(fill_u32_k, dim3((e.count + 255) / 256), dim3(256), 0, 0,
                                   e.d_raw + kCanaryU32, e.count, zero_init ? 0u : kPoisonNaN);
            }
            kargs.push_back(&e.d_ptr);
        } else if (e.kind == "dim") {
            kargs.push_back(&e.ival);
        }
    }
    (void)hipDeviceSynchronize();

    hipError_t cr = hipModuleLaunchKernel(fn, (unsigned)gx, (unsigned)gy, (unsigned)gz,
                                          (unsigned)bx, (unsigned)by, (unsigned)bz,
                                          (unsigned)smem_bytes, nullptr, kargs.data(), nullptr);
    hipError_t ce = hipDeviceSynchronize();
    if (cr != hipSuccess || ce != hipSuccess) {
        std::printf("{\"passed\":false,\"reason\":\"LAUNCH_ERR\",\"cr\":%d,\"ce\":%d}\n", (int)cr, (int)ce);
        (void)hipModuleUnload(mod); return 1;
    }

    double max_abs = 0.0;
    for (auto &e : entries) {
        if (e.kind != "out_f32" && e.kind != "out_f16" && e.kind != "out_bf16") continue;
        size_t tot = e.payload_u32 + 2 * kCanaryU32;
        std::vector<uint32_t> h(tot);
        (void)hipMemcpy(h.data(), e.d_raw, tot * sizeof(uint32_t), hipMemcpyDeviceToHost);
        for (size_t i = 0; i < kCanaryU32; ++i) {
            if (h[i] != kCanaryPat || h[kCanaryU32 + e.payload_u32 + i] != kCanaryPat) {
                std::printf("{\"passed\":false,\"reason\":\"CANARY_CORRUPT\"}\n");
                (void)hipModuleUnload(mod); return 1;
            }
        }
        std::vector<uint8_t> ref_bytes;
        bool has_ref = (e.ref_path != "-");
        if (has_ref && !read_bin(e.ref_path, ref_bytes)) {
            std::printf("{\"passed\":false,\"reason\":\"READ_REF_FAIL\"}\n");
            (void)hipModuleUnload(mod); return 1;
        }
        const float *ref = has_ref ? reinterpret_cast<const float *>(ref_bytes.data()) : nullptr;
        const uint16_t *h16 = reinterpret_cast<const uint16_t *>(h.data() + kCanaryU32);
        for (size_t i = 0; i < e.count; ++i) {
            float v = 0.0f;
            if (e.kind == "out_f32") std::memcpy(&v, &h[kCanaryU32 + i], 4);
            else if (e.kind == "out_f16") v = host_f16_to_f32(h16[i]);
            else v = host_bf16_to_f32(h16[i]);
            if (!std::isfinite(v)) {
                std::printf("{\"passed\":false,\"reason\":\"NAN_OR_UNWRITTEN\"}\n");
                (void)hipModuleUnload(mod); return 1;
            }
            if (has_ref) {
                double err = std::fabs((double)v - (double)ref[i]);
                if (err > max_abs) max_abs = err;
            }
        }
    }
    if (max_abs > tol) {
        std::printf("{\"passed\":false,\"reason\":\"ERR_EXCEEDS_TOL\",\"max_abs_err\":%.6e,\"tol\":%.6e}\n", max_abs, tol);
        (void)hipModuleUnload(mod); return 1;
    }

    double cand_ms = 0.0;
    if (iters > 0) {
        size_t l2_bytes = std::max<size_t>((size_t)prop.l2CacheSize, 8ULL << 20);
        size_t felems = ((l2_bytes * 3) + 3) / 4;
        uint32_t *d_fl = nullptr; (void)hipMalloc(&d_fl, felems * 4);
        hipEvent_t e0, e1; (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
        std::vector<float> ts;
        for (int it = 0; it < iters; ++it) {
            hipLaunchKernelGGL(l2_flush_k, dim3((felems + 255) / 256), dim3(256), 0, 0, d_fl, felems, (uint32_t)(it + 1));
            (void)hipEventRecord(e0);
            (void)hipModuleLaunchKernel(fn, (unsigned)gx, (unsigned)gy, (unsigned)gz,
                                        (unsigned)bx, (unsigned)by, (unsigned)bz,
                                        (unsigned)smem_bytes, nullptr, kargs.data(), nullptr);
            (void)hipEventRecord(e1); (void)hipEventSynchronize(e1);
            float ms = 0.0f; (void)hipEventElapsedTime(&ms, e0, e1);
            ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        cand_ms = ts[ts.size() / 2];
        (void)hipEventDestroy(e0); (void)hipEventDestroy(e1); (void)hipFree(d_fl);
    }

    std::printf("{\"passed\":true,\"gpu\":\"%s\",\"arch\":\"%s\",\"wave\":%d,\"max_abs_err\":%.6e,\"cand_ms\":%.4f}\n",
                prop.name, prop.gcnArchName, prop.warpSize, max_abs, cand_ms);

    for (auto &e : entries) {
        if (e.d_raw) (void)hipFree(e.d_raw);
        else if (e.d_ptr) (void)hipFree(e.d_ptr);
    }
    (void)hipModuleUnload(mod);
    return 0;
}
