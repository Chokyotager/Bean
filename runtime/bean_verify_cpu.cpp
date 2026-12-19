// Bean Tier-1 CPU Anti-Hack Verifier & LLC-Flushed Paired A/B Benchmarker
//
// Enforces:
//   1. Compiles emitted C++17+OpenMP+AVX2 kernel into a shared library (.so) and loads via dlopen
//   2. Poison-NaN pre-fill + 16 KB canary guard bands before & after every output array
//   3. Full-tensor FP64 oracle audit on aligned, non-divisible, and bimodal cross-tile-spike inputs
//   4. 64 MB LLC flush before every timed run + interleaved paired A/B/B/A timing

#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static constexpr size_t kCanaryFloats = 4096;
static constexpr uint32_t kCanaryPat  = 0xDEADBEEFu;
static constexpr uint32_t kPoisonNaN  = 0x7FC0BEEFu;

struct GuardedCpuBuf {
    std::vector<uint32_t> raw;
    size_t n = 0;
    void init(size_t count) {
        n = count;
        raw.assign(n + 2 * kCanaryFloats, kCanaryPat);
        for (size_t i = 0; i < n; ++i) raw[kCanaryFloats + i] = kPoisonNaN;
    }
    float *ptr() { return reinterpret_cast<float *>(raw.data() + kCanaryFloats); }
    bool audit(const std::vector<float> &ref, double tol, double &max_err, std::string &msg) const {
        for (size_t i = 0; i < kCanaryFloats; ++i) {
            if (raw[i] != kCanaryPat || raw[kCanaryFloats + n + i] != kCanaryPat) {
                msg = "CANARY_CORRUPT"; return false;
            }
        }
        max_err = 0.0;
        for (size_t i = 0; i < n; ++i) {
            float v;
            std::memcpy(&v, &raw[kCanaryFloats + i], sizeof(float));
            if (!std::isfinite(v)) { msg = "NAN_OR_UNWRITTEN"; return false; }
            double e = std::fabs((double)v - (double)ref[i]);
            if (e > max_err) max_err = e;
        }
        if (max_err > tol) { msg = "ERR_EXCEEDS_TOL"; return false; }
        msg = "PASS";
        return true;
    }
};

using RmsFn  = void(*)(const float*, const float*, const float*, float*, int, int, float);
using FlceFn = void(*)(const float*, const float*, const int*, float*, float*, int, int, int);

static void ref_rmsnorm(const float *X, const float *W, const float *U, float *Y, int R, int D, float eps) {
    for (int r = 0; r < R; ++r) {
        uint64_t off = (uint64_t)r * (uint64_t)D;
        double ss = 0.0;
        for (int j = 0; j < D; ++j) { double v = X[off + j]; ss += v * v; }
        double inv = 1.0 / std::sqrt(ss / (double)D + (double)eps);
        for (int j = 0; j < D; ++j) {
            double z = (double)X[off + j] * inv * (double)W[j];
            Y[off + j] = (float)((z / (1.0 + std::exp(-z))) * (double)U[off + j]);
        }
    }
}

static void ref_flce(const float *H, const float *W, const int *tgt, float *loss, float *lse, int BT, int V, int D) {
    for (int t = 0; t < BT; ++t) {
        const float *ht = H + (uint64_t)t * (uint64_t)D;
        double mx = -1e300, zt = 0.0;
        std::vector<double> zs(V);
        for (int v = 0; v < V; ++v) {
            const float *wv = W + (uint64_t)v * (uint64_t)D;
            double dot = 0.0;
            for (int k = 0; k < D; ++k) dot += (double)ht[k] * (double)wv[k];
            zs[v] = dot;
            if (dot > mx) mx = dot;
            if (v == tgt[t]) zt = dot;
        }
        double sm = 0.0;
        for (int v = 0; v < V; ++v) sm += std::exp(zs[v] - mx);
        double lv = mx + std::log(sm);
        lse[t]  = (float)lv;
        loss[t] = (float)(lv - zt);
    }
}

int main(int argc, char **argv) {
    std::string kind, cpp_path, sym;
    int iters = 7;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--kind"  && i + 1 < argc) kind     = argv[++i];
        else if (a == "--cpp"   && i + 1 < argc) cpp_path = argv[++i];
        else if (a == "--sym"   && i + 1 < argc) sym      = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters    = std::atoi(argv[++i]);
    }
    if (kind.empty() || cpp_path.empty() || sym.empty()) {
        std::fprintf(stderr, "Usage: bean_verify_cpu --kind rmsnorm_swiglu|flce_fwd --cpp FILE --sym NAME\n");
        return 2;
    }

    std::string so_path = cpp_path + ".so";
    std::string cmd = "g++ -O3 -march=native -fopenmp -shared -fPIC " + cpp_path + " -o " + so_path;
    if (std::system(cmd.c_str()) != 0) {
        std::printf("{\"passed\":false,\"reason\":\"GCC_FAIL\"}\n");
        return 1;
    }
    void *handle = dlopen(so_path.c_str(), RTLD_NOW);
    if (!handle) {
        std::printf("{\"passed\":false,\"reason\":\"DLOPEN_FAIL\"}\n");
        return 1;
    }
    void *fn_ptr = dlsym(handle, sym.c_str());
    if (!fn_ptr) {
        std::printf("{\"passed\":false,\"reason\":\"DLSYM_FAIL\"}\n");
        dlclose(handle);
        return 1;
    }

    // 96 MB LLC flusher (exceeds 64 MB L3 on Ryzen 9 5950X!)
    std::vector<uint32_t> llc_buf(24 * 1024 * 1024, 1u);
    auto flush_llc = [&](uint32_t s) {
        uint32_t acc = 0;
        for (size_t i = 0; i < llc_buf.size(); i += 16) { llc_buf[i] ^= s; acc += llc_buf[i]; }
        volatile uint32_t sink = acc; (void)sink;
    };

    double worst_err = 0.0, cand_ms = 0.0, ref_ms = 0.0, metric = 0.0;
    const char *metric_name = "";

    if (kind == "rmsnorm_swiglu") {
        auto fn = reinterpret_cast<RmsFn>(fn_ptr);
        auto check = [&](int R, int D, uint64_t seed, bool spike) -> bool {
            size_t sz = (size_t)R * D;
            std::vector<float> X(sz), U(sz), W(D), ref(sz);
            std::mt19937_64 rng(seed); std::normal_distribution<float> nd(0.0f, 1.0f);
            for (auto &v : X) v = nd(rng);
            for (auto &v : U) v = nd(rng);
            for (auto &v : W) v = 0.5f + 0.5f * nd(rng);
            if (spike) for (int r = 0; r < R; ++r) X[(size_t)r * D + ((r * 31 + 7) % D)] = 25.0f;
            float eps = 1e-5f;
            ref_rmsnorm(X.data(), W.data(), U.data(), ref.data(), R, D, eps);
            GuardedCpuBuf out; out.init(sz);
            fn(X.data(), W.data(), U.data(), out.ptr(), R, D, eps);
            double me = 0.0; std::string msg;
            if (!out.audit(ref, 5e-4, me, msg)) {
                std::printf("{\"passed\":false,\"reason\":\"%s\",\"max_err\":%.6e}\n", msg.c_str(), me);
                return false;
            }
            worst_err = std::max(worst_err, me);
            return true;
        };
        if (!check(128, 1024, 11ULL, false) || !check(73, 1027, 22ULL, false) || !check(65, 515, 33ULL, true)) {
            dlclose(handle); return 1;
        }
        int R = 2048, D = 4096; float eps = 1e-5f;
        size_t sz = (size_t)R * D;
        std::vector<float> X(sz, 0.5f), U(sz, 0.5f), W(D, 1.0f), Y(sz, 0.0f);
        std::vector<double> tc, tr;
        for (int it = 0; it < iters; ++it) {
            for (int p = 0; p < 2; ++p) {
                bool run_cand = (((it & 1) == 0) == (p == 0));
                flush_llc((uint32_t)(it * 2 + p + 1));
                auto t0 = std::chrono::steady_clock::now();
                if (run_cand) fn(X.data(), W.data(), U.data(), Y.data(), R, D, eps);
                else ref_rmsnorm(X.data(), W.data(), U.data(), Y.data(), R, D, eps);
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (run_cand) tc.push_back(ms); else tr.push_back(ms);
            }
        }
        std::sort(tc.begin(), tc.end()); std::sort(tr.begin(), tr.end());
        cand_ms = tc[tc.size() / 2]; ref_ms = tr[tr.size() / 2];
        metric = (3.0 * (double)sz * 4.0) / (cand_ms * 1e6);
        metric_name = "dram_gbs";

    } else if (kind == "flce_fwd") {
        auto fn = reinterpret_cast<FlceFn>(fn_ptr);
        auto check = [&](int BT, int V, int D, uint64_t seed, bool spike) -> bool {
            std::vector<float> H((size_t)BT * D), W((size_t)V * D), refL(BT), refE(BT);
            std::vector<int> tgt(BT);
            std::mt19937_64 rng(seed); std::normal_distribution<float> nd(0.0f, 0.25f);
            for (auto &v : H) v = nd(rng);
            for (auto &v : W) v = nd(rng);
            for (int t = 0; t < BT; ++t) tgt[t] = (int)(rng() % (uint64_t)V);
            if (spike) {
                for (int t = 0; t < BT; ++t) {
                    int sv = (t * 29 + 17) % V;
                    for (int k = 0; k < std::min(D, 16); ++k) {
                        H[(size_t)t * D + k] = 1.5f; W[(size_t)sv * D + k] = 1.2f;
                    }
                }
            }
            ref_flce(H.data(), W.data(), tgt.data(), refL.data(), refE.data(), BT, V, D);
            GuardedCpuBuf outL, outE; outL.init(BT); outE.init(BT);
            fn(H.data(), W.data(), tgt.data(), outL.ptr(), outE.ptr(), BT, V, D);
            double e1 = 0.0, e2 = 0.0; std::string m1, m2;
            if (!outL.audit(refL, 2e-3, e1, m1) || !outE.audit(refE, 2e-3, e2, m2)) {
                std::printf("{\"passed\":false,\"reason\":\"%s/%s\",\"max_err\":%.6e}\n", m1.c_str(), m2.c_str(), std::max(e1, e2));
                return false;
            }
            worst_err = std::max({worst_err, e1, e2});
            return true;
        };
        if (!check(64, 512, 128, 11ULL, false) || !check(73, 523, 131, 22ULL, false) || !check(67, 519, 129, 33ULL, true)) {
            dlclose(handle); return 1;
        }
        int BT = 256, V = 4096, D = 256;
        std::vector<float> H((size_t)BT * D, 0.05f), W((size_t)V * D, 0.05f), L(BT), E(BT);
        std::vector<int> tgt(BT, 7);
        std::vector<double> tc, tr;
        for (int it = 0; it < iters; ++it) {
            for (int p = 0; p < 2; ++p) {
                bool run_cand = (((it & 1) == 0) == (p == 0));
                flush_llc((uint32_t)(it * 2 + p + 1));
                auto t0 = std::chrono::steady_clock::now();
                if (run_cand) fn(H.data(), W.data(), tgt.data(), L.data(), E.data(), BT, V, D);
                else ref_flce(H.data(), W.data(), tgt.data(), L.data(), E.data(), BT, V, D);
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (run_cand) tc.push_back(ms); else tr.push_back(ms);
            }
        }
        std::sort(tc.begin(), tc.end()); std::sort(tr.begin(), tr.end());
        cand_ms = tc[tc.size() / 2]; ref_ms = tr[tr.size() / 2];
        metric = (2.0 * (double)BT * (double)V * (double)D) / (cand_ms * 1e6); // GFLOPS
        metric_name = "gflops";
    }

    std::printf("{\"passed\":true,\"max_abs_err\":%.6e,\"cand_ms\":%.4f,\"ref_ms\":%.4f,\"speedup\":%.2f,\"%s\":%.3f}\n",
                worst_err, cand_ms, ref_ms, ref_ms / std::max(cand_ms, 1e-6), metric_name, metric);
    dlclose(handle);
    return 0;
}
