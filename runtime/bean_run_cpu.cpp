// Bean 100% Generic CPU Kernel Runner, Anti-Hack Auditor & LLC-Flushed Timer
//
// ZERO operator-specific code! Compiles ANY Bean-generated C++17+OpenMP+AVX2 kernel into `.so`,
// invokes `<sym>_dispatch(void** args)` via dlopen/dlsym, audits Poison-NaN + 16 KB canaries
// against FP64 AST-interpreter reference binaries, and runs 96 MB LLC-flushed timing.

#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static constexpr size_t kCanaryU32   = 4096;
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

using DispatchFn = void(*)(void**);

static bool read_bin(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return false;
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    out.resize(sz);
    return (sz == 0) || bool(f.read(reinterpret_cast<char *>(out.data()), sz));
}

struct CpuArg {
    std::string kind;
    std::string path;
    std::string ref_path;
    size_t      count = 0;
    float       fval  = 0.0f;
    int         ival  = 0;
    bool        is_atomic_out = false;
    size_t      payload_u32 = 0;
    std::vector<uint32_t> in_buf;
    std::vector<uint32_t> out_raw;
};

int main(int argc, char **argv) {
    std::string cpp_path, sym;
    int iters = 0, is_atomic = 0;
    double tol = 1e-3;
    std::vector<CpuArg> entries;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--cpp"    && i + 1 < argc) cpp_path  = argv[++i];
        else if (a == "--sym"    && i + 1 < argc) sym       = argv[++i];
        else if (a == "--iters"  && i + 1 < argc) iters     = std::atoi(argv[++i]);
        else if (a == "--tol"    && i + 1 < argc) tol       = std::atof(argv[++i]);
        else if (a == "--atomic" && i + 1 < argc) is_atomic = std::atoi(argv[++i]);
        else if (a == "--in-f32" && i + 1 < argc) {
            CpuArg e; e.kind = "in_f32"; e.path = argv[++i]; entries.push_back(e);
        } else if (a == "--in-f16" && i + 1 < argc) {
            CpuArg e; e.kind = "in_f16"; e.path = argv[++i]; entries.push_back(e);
        } else if (a == "--in-bf16" && i + 1 < argc) {
            CpuArg e; e.kind = "in_bf16"; e.path = argv[++i]; entries.push_back(e);
        } else if (a == "--in-i32" && i + 1 < argc) {
            CpuArg e; e.kind = "in_i32"; e.path = argv[++i]; entries.push_back(e);
        } else if ((a == "--in-f8e4m3" || a == "--in-f8e5m2" || a == "--in-i8" || a == "--in-u8" || a == "--in-i4x2") && i + 1 < argc) {
            CpuArg e; e.kind = "in_" + a.substr(5); e.path = argv[++i]; entries.push_back(e);
        } else if (a == "--in-scalar-f32" && i + 1 < argc) {
            CpuArg e; e.kind = "in_scalar_f32"; e.fval = std::strtof(argv[++i], nullptr); entries.push_back(e);
        } else if (a == "--in-scalar-i32" && i + 1 < argc) {
            CpuArg e; e.kind = "in_scalar_i32"; e.ival = std::atoi(argv[++i]); entries.push_back(e);
        } else if ((a == "--out-f32" || a == "--out-f32-atomic" || a == "--out-f16" || a == "--out-bf16" ||
                    a == "--out-f8e4m3" || a == "--out-f8e5m2" || a == "--out-i8" || a == "--out-u8" || a == "--out-i4x2" || a == "--out-i32") && i + 1 < argc) {
            std::string s = argv[++i];
            size_t col = s.find(':');
            CpuArg e;
            e.kind = (a == "--out-f32-atomic") ? "out_f32" : ("out_" + a.substr(6));
            e.is_atomic_out = (a == "--out-f32-atomic");
            e.count = (size_t)std::strtoull(s.substr(0, col).c_str(), nullptr, 10);
            e.ref_path = (col == std::string::npos) ? "-" : s.substr(col + 1);
            entries.push_back(e);
        } else if (a == "--dim" && i + 1 < argc) {
            CpuArg e; e.kind = "dim"; e.ival = std::atoi(argv[++i]); entries.push_back(e);
        }
    }

    std::string so_path = cpp_path + ".so";
    std::string cmd = "g++ -O3 -march=native -fopenmp -shared -fPIC " + cpp_path + " -o " + so_path;
    if (std::system(cmd.c_str()) != 0) {
        std::printf("{\"passed\":false,\"reason\":\"GCC_FAIL\"}\n"); return 1;
    }
    void *handle = dlopen(so_path.c_str(), RTLD_NOW);
    if (!handle) { std::printf("{\"passed\":false,\"reason\":\"DLOPEN_FAIL\"}\n"); return 1; }
    auto fn = reinterpret_cast<DispatchFn>(dlsym(handle, (sym + "_dispatch").c_str()));
    if (!fn) { std::printf("{\"passed\":false,\"reason\":\"DLSYM_FAIL\"}\n"); dlclose(handle); return 1; }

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
    std::vector<void*> args;
    for (auto &e : entries) {
        if (is_in_buf(e.kind)) {
            std::vector<uint8_t> raw;
            if (!read_bin(e.path, raw)) {
                std::printf("{\"passed\":false,\"reason\":\"READ_IN_FAIL\"}\n"); return 1;
            }
            e.in_buf.resize((raw.size() + 3) / 4, 0u);
            if (!raw.empty()) std::memcpy(e.in_buf.data(), raw.data(), raw.size());
            args.push_back(e.in_buf.data());
        } else if (e.kind == "in_scalar_f32") {
            args.push_back(&e.fval);
        } else if (e.kind == "in_scalar_i32") {
            args.push_back(&e.ival);
        } else if (is_out_buf(e.kind)) {
            bool is_16 = (e.kind == "out_f16" || e.kind == "out_bf16");
            bool is_8 = is_out_1b(e.kind);
            e.payload_u32 = is_8 ? ((e.count + 3) / 4) : (is_16 ? ((e.count + 1) / 2) : e.count);
            e.out_raw.assign(e.payload_u32 + 2 * kCanaryU32, kCanaryPat);
            bool zero_init = e.is_atomic_out || (is_atomic != 0);
            if (is_8) {
                uint8_t pat8 = zero_init ? 0u : ((e.kind == "out_f8e4m3" || e.kind == "out_f8e5m2") ? 0x7Fu : 0xAAu);
                uint8_t *p8 = reinterpret_cast<uint8_t *>(e.out_raw.data() + kCanaryU32);
                for (size_t i = 0; i < e.count; ++i) p8[i] = pat8;
            } else if (is_16) {
                uint16_t pat16 = zero_init ? 0u : (e.kind == "out_f16" ? kPoisonF16 : kPoisonBF16);
                uint16_t *p16 = reinterpret_cast<uint16_t *>(e.out_raw.data() + kCanaryU32);
                for (size_t i = 0; i < e.count; ++i) p16[i] = pat16;
            } else {
                for (size_t i = 0; i < e.count; ++i)
                    e.out_raw[kCanaryU32 + i] = zero_init ? 0u : kPoisonNaN;
            }
            args.push_back(e.out_raw.data() + kCanaryU32);
        } else if (e.kind == "dim") {
            args.push_back(&e.ival);
        }
    }

    fn(args.data());

    double max_abs = 0.0;
    for (auto &e : entries) {
        if (!is_out_buf(e.kind)) continue;
        for (size_t i = 0; i < kCanaryU32; ++i) {
            if (e.out_raw[i] != kCanaryPat || e.out_raw[kCanaryU32 + e.payload_u32 + i] != kCanaryPat) {
                std::printf("{\"passed\":false,\"reason\":\"CANARY_CORRUPT\"}\n"); std::fflush(stdout); return 1;
            }
        }
        std::vector<uint8_t> ref_bytes;
        bool has_ref = (e.ref_path != "-");
        if (has_ref && !read_bin(e.ref_path, ref_bytes)) {
            std::printf("{\"passed\":false,\"reason\":\"READ_REF_FAIL\"}\n"); std::fflush(stdout); return 1;
        }
        const float *ref = has_ref ? reinterpret_cast<const float *>(ref_bytes.data()) : nullptr;
        const uint16_t *h16 = reinterpret_cast<const uint16_t *>(e.out_raw.data() + kCanaryU32);
        const uint8_t *h8 = reinterpret_cast<const uint8_t *>(e.out_raw.data() + kCanaryU32);
        const int8_t *hs8 = reinterpret_cast<const int8_t *>(e.out_raw.data() + kCanaryU32);
        const int32_t *hi32 = reinterpret_cast<const int32_t *>(e.out_raw.data() + kCanaryU32);
        for (size_t i = 0; i < e.count; ++i) {
            double v = 0.0;
            if (e.kind == "out_f32") { float vf; std::memcpy(&vf, &e.out_raw[kCanaryU32 + i], 4); v = (double)vf; }
            else if (e.kind == "out_f16") v = (double)host_f16_to_f32(h16[i]);
            else if (e.kind == "out_bf16") v = (double)host_bf16_to_f32(h16[i]);
            else if (e.kind == "out_f8e4m3") v = (double)host_f8e4m3_to_f32(h8[i]);
            else if (e.kind == "out_f8e5m2") v = (double)host_f8e5m2_to_f32(h8[i]);
            else if (e.kind == "out_i8") v = (double)hs8[i];
            else if (e.kind == "out_u8" || e.kind == "out_i4x2") v = (double)h8[i];
            else if (e.kind == "out_i32") v = (double)hi32[i];
            if (!std::isfinite(v)) {
                std::printf("{\"passed\":false,\"reason\":\"NAN_OR_UNWRITTEN\"}\n"); std::fflush(stdout); return 1;
            }
            if (has_ref) {
                double err = std::fabs((double)v - (double)ref[i]);
                if (err > max_abs) max_abs = err;
            }
        }
    }
    if (max_abs > tol) {
        std::printf("{\"passed\":false,\"reason\":\"ERR_EXCEEDS_TOL\",\"max_abs_err\":%.6e,\"tol\":%.6e}\n", max_abs, tol);
        std::fflush(stdout);
        return 1;
    }

    double cand_ms = 0.0;
    if (iters > 0) {
        std::vector<uint32_t> llc(24 * 1024 * 1024, 1u); // 96 MB LLC flush
        std::vector<double> ts;
        for (int it = 0; it < iters; ++it) {
            uint32_t acc = 0;
            for (size_t i = 0; i < llc.size(); i += 16) { llc[i] ^= (uint32_t)(it + 1); acc += llc[i]; }
            volatile uint32_t sink = acc; (void)sink;
            auto t0 = std::chrono::steady_clock::now();
            fn(args.data());
            auto t1 = std::chrono::steady_clock::now();
            ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(ts.begin(), ts.end());
        cand_ms = ts[ts.size() / 2];
    }

    std::printf("{\"passed\":true,\"max_abs_err\":%.6e,\"cand_ms\":%.4f}\n", max_abs, cand_ms);
    std::fflush(stdout);
    // Do not dlclose OpenMP .so while libgomp worker pool is alive; OS reclaims on exit.
    return 0;
}
