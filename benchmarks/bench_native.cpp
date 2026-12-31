/*
 * bench_native.cpp — Native CPU Benchmark for kiri-runtime
 *
 * Measures:
 *   1. 4096x1024 E8 quantized linear (`k=2` / 1.0 bpw and `k=4` / 2.0 bpw)
 *      at M=1 (L1-LUT SIMD GEMV) and M=200 (L2-hot Chunked Dequant + BLAS-3 hybrid).
 *   2. Multi-layer Transformer/Conformer encoder block (4 layers, D=512, H=8, D_ff=2048)
 *      with dynamic T=1, 16, 64 on the same loaded session, comparing FP32 vs FP16
 *      static activation arena size, latency, output error and operator new counts.
 */

#include "kiri_runtime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#if defined(_WIN32)
#include <malloc.h>
#endif
#include <sstream>
#include <string>
#include <vector>

// Snapshot the process-wide counter only around kernel/run calls. Include
// worker threads and over-aligned new. This does not intercept malloc or
// allocations in libraries that do not use the executable's operator new.
static std::atomic<uint64_t> g_allocations{0};

void* operator new(std::size_t sz) {
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    return p;
}
void* operator new[](std::size_t sz) { return ::operator new(sz); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t sz, std::align_val_t a) {
    const size_t alignment = std::max(sizeof(void*), static_cast<size_t>(a));
#if defined(_WIN32)
    void* p = _aligned_malloc(sz ? sz : 1, alignment);
    if (!p) throw std::bad_alloc();
#else
    void* p = nullptr;
    if (posix_memalign(&p, alignment, sz ? sz : 1) != 0) throw std::bad_alloc();
#endif
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    return p;
}
void* operator new[](std::size_t sz, std::align_val_t a) { return ::operator new(sz, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

namespace {

struct Rng {
    uint64_t s = 0x123456789abcdef0ULL;
    uint32_t next_u32() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545F4914F6CDD1DULL) >> 32);
    }
    float uniform(float lo = -1.0f, float hi = 1.0f) {
        return lo + (static_cast<float>(next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u)) * (hi - lo);
    }
};

struct StEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

template <typename T>
StEntry make_st(const std::string& name, const std::string& dt,
                const std::vector<int64_t>& shape, const std::vector<T>& vals) {
    StEntry e{name, dt, shape, {}};
    e.data.resize(vals.size() * sizeof(T));
    std::memcpy(e.data.data(), vals.data(), e.data.size());
    return e;
}

std::vector<uint8_t> serialize_st(const std::vector<StEntry>& entries) {
    std::ostringstream hdr;
    hdr << "{";
    size_t off = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i > 0) hdr << ",";
        hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
        for (size_t j = 0; j < e.shape.size(); ++j) {
            if (j > 0) hdr << ",";
            hdr << e.shape[j];
        }
        size_t end = off + e.data.size();
        hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
        off = end;
    }
    hdr << "}";
    std::string hs = hdr.str();
    while ((hs.size() & 7u) != 0u) hs.push_back(' ');
    uint64_t hl = static_cast<uint64_t>(hs.size());
    std::vector<uint8_t> out;
    out.reserve(8 + hs.size() + off);
    for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((hl >> (8 * b)) & 0xFFu));
    out.insert(out.end(), hs.begin(), hs.end());
    for (const auto& e : entries) out.insert(out.end(), e.data.begin(), e.data.end());
    return out;
}

void check(int status, const char* operation, const KiriSession* session = nullptr) {
    if (status != KIRI_OK) {
        std::fprintf(stderr, "%s failed (%d) %s\n", operation, status,
                     session ? kiri_session_last_error(session) : "");
        std::exit(EXIT_FAILURE);
    }
}

template <typename Fn>
uint64_t count_first_run(Fn&& run) {
    auto before = g_allocations.load(std::memory_order_relaxed);
    run();
    return g_allocations.load(std::memory_order_relaxed) - before;
}

struct Timing {
    double ms;
    uint64_t allocations;
};

template <typename Fn>
Timing bench_median_ms(int warmup, int iters, Fn&& run) {
    for (int i = 0; i < warmup; ++i) run();
    std::vector<double> times(static_cast<size_t>(iters));
    auto before = g_allocations.load(std::memory_order_relaxed);
    for (double& time : times) {
        auto t0 = std::chrono::steady_clock::now();
        run();
        auto t1 = std::chrono::steady_clock::now();
        time = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    auto allocations = g_allocations.load(std::memory_order_relaxed) - before;
    std::sort(times.begin(), times.end());
    double median = (times[(iters - 1) / 2] + times[iters / 2]) / 2;
    if (!(median > 0)) {
        std::fprintf(stderr, "Invalid timer sample\n");
        std::exit(EXIT_FAILURE);
    }
    return {median, allocations};
}

// The random inputs are bounded by 0.5. Round to binary16 once, then feed
// that exact value to both sessions, including half subnormals.
uint16_t input_half(float x) {
    if (x == 0) return 0;
    int shift = std::max(0, std::ilogb(std::fabs(x)) + 14);
    int mantissa = static_cast<int>(std::nearbyint(std::ldexp(std::fabs(x), 24 - shift)));
    return static_cast<uint16_t>((x < 0 ? 0x8000 : 0) | ((shift << 10) + mantissa));
}

float from_half(uint16_t h) {
    int exp = (h >> 10) & 31;
    if (exp == 31) return std::numeric_limits<float>::quiet_NaN();
    int mantissa = (h & 1023) + (exp ? 1024 : 0);
    return std::ldexp(static_cast<float>(h & 0x8000 ? -mantissa : mantissa), std::max(1, exp) - 25);
}

void bench_e8_kernels() {
    std::printf("===========================================================================\n");
    std::printf("1. E8 Quantized Linear Kernel Benchmark (N=4096, K=1024, threads=%d)\n", kiri_cpu_num_threads());
    std::printf("===========================================================================\n");
    std::printf("%-11s %4s %12s %10s %13s %10s %11s %6s\n",
                "Format", "M", "Latency(ms)", "GFLOP/s", "Weights(GB/s)", "New(first)", "New(total)", "Runs");

    Rng rng;
    const int N = 4096, K = 1024;
    const int B = K / 8;
    const int group_blocks = 16; // 128 elements per scale group
    const int n_g = (B + group_blocks - 1) / group_blocks;

    std::vector<float> bias(N);
    for (auto& v : bias) v = rng.uniform(-0.1f, 0.1f);

    for (int k_lvl : {2, 4}) {
        const char* label = (k_lvl == 2) ? "e8_1p0(k=2)" : "e8_2p0(k=4)";
        const int row_bytes = (B * (4 * k_lvl) + 7) / 8;
        std::vector<uint8_t> codes(static_cast<size_t>(N) * row_bytes);
        for (auto& c : codes) c = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        std::vector<float> scales(static_cast<size_t>(N) * n_g);
        for (auto& s : scales) s = rng.uniform(0.05f, 0.25f);
        const double weight_bytes = static_cast<double>(codes.size() + scales.size() * sizeof(float));

        std::vector<float> weights(static_cast<size_t>(N) * K);
        check(kiri_cpu_e8_dequant_rows(codes.data(), scales.data(), KIRI_DTYPE_F32,
                                      weights.data(), 0, N, N, K, k_lvl, group_blocks), "e8_dequant_rows");

        for (int M : {1, 200}) {
            std::vector<float> x(static_cast<size_t>(M) * K);
            std::vector<float> y(static_cast<size_t>(M) * N, std::numeric_limits<float>::quiet_NaN());
            for (auto& v : x) v = rng.uniform(-1.0f, 1.0f);

            int warmup = (M == 1) ? 20 : 5;
            int iters  = (M == 1) ? 100 : 25;
            auto run = [&] {
                check(kiri_cpu_e8_linear(M, N, K, x.data(), KIRI_DTYPE_F32,
                                         codes.data(), scales.data(), KIRI_DTYPE_F32, bias.data(),
                                         KIRI_DTYPE_F32, y.data(), k_lvl, group_blocks), "e8_linear");
            };
            const auto first = count_first_run(run);
            // Compare all outputs to a double-precision dense reference outside timing.
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double ref = bias[n];
                    for (int k = 0; k < K; ++k)
                        ref += static_cast<double>(weights[n * K + k]) * x[m * K + k];
                    float got = y[m * N + n];
                    if (!std::isfinite(got) || !std::isfinite(ref) || std::fabs(got - ref) > 1e-4 + 1e-5 * std::fabs(ref)) {
                        std::fprintf(stderr, "%s M=%d y[%d,%d] got %g, expected %g\n", label, M, m, n, got, ref);
                        std::exit(EXIT_FAILURE);
                    }
                }
            }
            auto t = bench_median_ms(warmup, iters, run);
            double gflops = 2.0 * M * N * K / (t.ms * 1e6);
            double gbs = weight_bytes / (t.ms * 1e6);
            std::printf("%-11s %4d %12.3f %10.1f %13.5g %10llu %11llu %6d\n", label, M, t.ms, gflops, gbs,
                        static_cast<unsigned long long>(first), static_cast<unsigned long long>(t.allocations), iters);
        }
    }
    std::printf("\n");
}

void bench_transformer_block() {
    std::printf("===========================================================================\n");
    std::printf("2. 4-Layer Transformer/Conformer Block (D=512, H=8, D_ff=2048, e8_2p0 k=4)\n");
    std::printf("===========================================================================\n");

    Rng rng;
    const int n_layers = 4;
    const int D = 512;
    const int D_ff = 2048;
    const int T_max = 64;
    const int k_lvl = 4;
    const int gb = 16;

    std::vector<StEntry> entries;
    auto add_e8 = [&](const std::string& pfx, int N_out, int K_in) {
        int B = K_in / 8;
        int n_g = (B + gb - 1) / gb;
        int rb = (B * (4 * k_lvl) + 7) / 8;
        std::vector<uint8_t> codes(static_cast<size_t>(N_out) * rb);
        for (auto& c : codes) c = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        std::vector<float> scales(static_cast<size_t>(N_out) * n_g);
        for (auto& s : scales) s = rng.uniform(0.02f, 0.1f);
        std::vector<float> bias(N_out);
        for (auto& b : bias) b = rng.uniform(-0.02f, 0.02f);
        entries.push_back(make_st(pfx + ".codes", "U8", {N_out, rb}, codes));
        entries.push_back(make_st(pfx + ".scales", "F32", {N_out, n_g}, scales));
        entries.push_back(make_st(pfx + ".bias", "F32", {N_out}, bias));
    };

    for (int l = 0; l < n_layers; ++l) {
        std::string lp = "L" + std::to_string(l) + ".";
        std::vector<float> ones(D, 1.0f), zeros(D, 0.0f);
        std::vector<int8_t> s1(D), s2(D);
        for (auto& s : s1) s = (rng.next_u32() & 1u) ? 1 : -1;
        for (auto& s : s2) s = (rng.next_u32() & 1u) ? 1 : -1;
        entries.push_back(make_st(lp + "ln1.w", "F32", {D}, ones));
        entries.push_back(make_st(lp + "ln1.b", "F32", {D}, zeros));
        entries.push_back(make_st(lp + "ln2.w", "F32", {D}, ones));
        entries.push_back(make_st(lp + "ln2.b", "F32", {D}, zeros));
        entries.push_back(make_st(lp + "fwht1.s", "I8", {D}, s1));
        entries.push_back(make_st(lp + "fwht2.s", "I8", {D}, s2));
        add_e8(lp + "q", D, D);
        add_e8(lp + "k", D, D);
        add_e8(lp + "v", D, D);
        add_e8(lp + "o", D, D);
        add_e8(lp + "up", D_ff, D);
        add_e8(lp + "dn", D, D_ff);
    }
    auto weights_blob = serialize_st(entries);

    auto build_json = [&](const char* dt) -> std::string {
        std::ostringstream ts, ops;
        int tid = 0;
        auto add_t = [&](const std::string& name, const std::string& sh, const std::string& sym) -> int {
            int id = tid++;
            if (id > 0) ts << ",\n";
            ts << "    {\"id\": " << id << ", \"name\": \"" << name << "\", \"dtype\": \"" << dt
               << "\", \"shape\": " << sh << ", \"sym_shape\": " << sym << "}";
            return id;
        };
        bool first_op = true;
        auto add_op = [&](const std::string& s) {
            if (!first_op) ops << ",\n";
            first_op = false;
            ops << "    " << s;
        };

        int cur = add_t("x", "[1, 64, 512]", "[\"B\", \"T\", 512]");
        for (int l = 0; l < n_layers; ++l) {
            std::string lp = "L" + std::to_string(l) + ".";
            int t_ln1   = add_t(lp + "ln1",  "[1, 64, 512]",    "[\"B\", \"T\", 512]");
            int t_rot1  = add_t(lp + "rot1", "[1, 64, 512]",    "[\"B\", \"T\", 512]");
            int t_ql    = add_t(lp + "ql",   "[1, 64, 512]",    "[\"B\", \"T\", 512]");
            int t_kl    = add_t(lp + "kl",   "[1, 64, 512]",    "[\"B\", \"T\", 512]");
            int t_vl    = add_t(lp + "vl",   "[1, 64, 512]",    "[\"B\", \"T\", 512]");
            int t_q4    = add_t(lp + "q4",   "[1, 64, 8, 64]",  "[\"B\", \"T\", 8, 64]");
            int t_k4    = add_t(lp + "k4",   "[1, 64, 8, 64]",  "[\"B\", \"T\", 8, 64]");
            int t_v4    = add_t(lp + "v4",   "[1, 64, 8, 64]",  "[\"B\", \"T\", 8, 64]");
            int t_qb    = add_t(lp + "qb",   "[1, 8, 64, 64]",  "[\"B\", 8, \"T\", 64]");
            int t_kb    = add_t(lp + "kb",   "[1, 8, 64, 64]",  "[\"B\", 8, \"T\", 64]");
            int t_vb    = add_t(lp + "vb",   "[1, 8, 64, 64]",  "[\"B\", 8, \"T\", 64]");
            int t_qr    = add_t(lp + "qr",   "[1, 8, 64, 64]",  "[\"B\", 8, \"T\", 64]");
            int t_kr    = add_t(lp + "kr",   "[1, 8, 64, 64]",  "[\"B\", 8, \"T\", 64]");
            int t_sd    = add_t(lp + "sd",   "[1, 8, 64, 64]",  "[\"B\", 8, \"T\", 64]");
            int t_sdtr  = add_t(lp + "sdtr", "[1, 64, 8, 64]",  "[\"B\", \"T\", 8, 64]");
            int t_sd2d  = add_t(lp + "sd2d", "[1, 64, 512]",    "[\"B\", \"T\", 512]");
            int t_ao    = add_t(lp + "ao",   "[1, 64, 512]",    "[\"B\", \"T\", 512]");
            int t_res1  = add_t(lp + "res1", "[1, 64, 512]",    "[\"B\", \"T\", 512]");
            int t_ln2   = add_t(lp + "ln2",  "[1, 64, 512]",    "[\"B\", \"T\", 512]");
            int t_up    = add_t(lp + "up",   "[1, 64, 2048]",   "[\"B\", \"T\", 2048]");
            int t_act   = add_t(lp + "act",  "[1, 64, 2048]",   "[\"B\", \"T\", 2048]");
            int t_dn    = add_t(lp + "dn",   "[1, 64, 512]",    "[\"B\", \"T\", 512]");
            int t_out   = add_t(l == n_layers - 1 ? "y" : (lp + "out"), "[1, 64, 512]", "[\"B\", \"T\", 512]");

            add_op("{\"op\": \"layer_norm\", \"inputs\": [" + std::to_string(cur) + "], \"outputs\": [" + std::to_string(t_ln1) +
                   "], \"weights\": {\"weight\": \"" + lp + "ln1.w\", \"bias\": \"" + lp + "ln1.b\"}, \"attrs\": {\"eps\": 1e-5}}");
            add_op("{\"op\": \"shared_fwht\", \"inputs\": [" + std::to_string(t_ln1) + "], \"outputs\": [" + std::to_string(t_rot1) +
                   "], \"weights\": {\"fwht_signs\": \"" + lp + "fwht1.s\"}, \"attrs\": {\"block_size\": 128}}");
            add_op("{\"op\": \"e8_linear\", \"inputs\": [" + std::to_string(t_rot1) + "], \"outputs\": [" + std::to_string(t_ql) +
                   "], \"weights\": {\"codes\": \"" + lp + "q.codes\", \"scales\": \"" + lp + "q.scales\", \"bias\": \"" + lp + "q.bias\"}, \"attrs\": {\"k_level\": 4, \"group_blocks\": 16, \"pre_rotated\": true}}");
            add_op("{\"op\": \"e8_linear\", \"inputs\": [" + std::to_string(t_rot1) + "], \"outputs\": [" + std::to_string(t_kl) +
                   "], \"weights\": {\"codes\": \"" + lp + "k.codes\", \"scales\": \"" + lp + "k.scales\", \"bias\": \"" + lp + "k.bias\"}, \"attrs\": {\"k_level\": 4, \"group_blocks\": 16, \"pre_rotated\": true}}");
            add_op("{\"op\": \"e8_linear\", \"inputs\": [" + std::to_string(t_rot1) + "], \"outputs\": [" + std::to_string(t_vl) +
                   "], \"weights\": {\"codes\": \"" + lp + "v.codes\", \"scales\": \"" + lp + "v.scales\", \"bias\": \"" + lp + "v.bias\"}, \"attrs\": {\"k_level\": 4, \"group_blocks\": 16, \"pre_rotated\": true}}");
            add_op("{\"op\": \"reshape\", \"inputs\": [" + std::to_string(t_ql) + "], \"outputs\": [" + std::to_string(t_q4) + "], \"weights\": {}, \"attrs\": {}}");
            add_op("{\"op\": \"reshape\", \"inputs\": [" + std::to_string(t_kl) + "], \"outputs\": [" + std::to_string(t_k4) + "], \"weights\": {}, \"attrs\": {}}");
            add_op("{\"op\": \"reshape\", \"inputs\": [" + std::to_string(t_vl) + "], \"outputs\": [" + std::to_string(t_v4) + "], \"weights\": {}, \"attrs\": {}}");
            add_op("{\"op\": \"transpose\", \"inputs\": [" + std::to_string(t_q4) + "], \"outputs\": [" + std::to_string(t_qb) + "], \"weights\": {}, \"attrs\": {\"perm\": [0, 2, 1, 3]}}");
            add_op("{\"op\": \"transpose\", \"inputs\": [" + std::to_string(t_k4) + "], \"outputs\": [" + std::to_string(t_kb) + "], \"weights\": {}, \"attrs\": {\"perm\": [0, 2, 1, 3]}}");
            add_op("{\"op\": \"transpose\", \"inputs\": [" + std::to_string(t_v4) + "], \"outputs\": [" + std::to_string(t_vb) + "], \"weights\": {}, \"attrs\": {\"perm\": [0, 2, 1, 3]}}");
            add_op("{\"op\": \"rope\", \"inputs\": [" + std::to_string(t_qb) + "], \"outputs\": [" + std::to_string(t_qr) + "], \"weights\": {}, \"attrs\": {\"layout\": \"bhtd\", \"theta\": 10000.0}}");
            add_op("{\"op\": \"rope\", \"inputs\": [" + std::to_string(t_kb) + "], \"outputs\": [" + std::to_string(t_kr) + "], \"weights\": {}, \"attrs\": {\"layout\": \"bhtd\", \"theta\": 10000.0}}");
            add_op("{\"op\": \"sdpa\", \"inputs\": [" + std::to_string(t_qr) + ", " + std::to_string(t_kr) + ", " + std::to_string(t_vb) + "], \"outputs\": [" + std::to_string(t_sd) + "], \"weights\": {}, \"attrs\": {\"causal\": true}}");
            add_op("{\"op\": \"transpose\", \"inputs\": [" + std::to_string(t_sd) + "], \"outputs\": [" + std::to_string(t_sdtr) + "], \"weights\": {}, \"attrs\": {\"perm\": [0, 2, 1, 3]}}");
            add_op("{\"op\": \"reshape\", \"inputs\": [" + std::to_string(t_sdtr) + "], \"outputs\": [" + std::to_string(t_sd2d) + "], \"weights\": {}, \"attrs\": {}}");
            add_op("{\"op\": \"e8_linear\", \"inputs\": [" + std::to_string(t_sd2d) + "], \"outputs\": [" + std::to_string(t_ao) +
                   "], \"weights\": {\"codes\": \"" + lp + "o.codes\", \"scales\": \"" + lp + "o.scales\", \"bias\": \"" + lp + "o.bias\", \"fwht_signs\": \"" + lp + "fwht2.s\"}, \"attrs\": {\"k_level\": 4, \"group_blocks\": 16, \"block_size\": 128}}");
            add_op("{\"op\": \"residual_add\", \"inputs\": [" + std::to_string(cur) + ", " + std::to_string(t_ao) + "], \"outputs\": [" + std::to_string(t_res1) + "], \"weights\": {}, \"attrs\": {}}");
            add_op("{\"op\": \"layer_norm\", \"inputs\": [" + std::to_string(t_res1) + "], \"outputs\": [" + std::to_string(t_ln2) +
                   "], \"weights\": {\"weight\": \"" + lp + "ln2.w\", \"bias\": \"" + lp + "ln2.b\"}, \"attrs\": {\"eps\": 1e-5}}");
            add_op("{\"op\": \"e8_linear\", \"inputs\": [" + std::to_string(t_ln2) + "], \"outputs\": [" + std::to_string(t_up) +
                   "], \"weights\": {\"codes\": \"" + lp + "up.codes\", \"scales\": \"" + lp + "up.scales\", \"bias\": \"" + lp + "up.bias\"}, \"attrs\": {\"k_level\": 4, \"group_blocks\": 16}}");
            add_op("{\"op\": \"silu\", \"inputs\": [" + std::to_string(t_up) + "], \"outputs\": [" + std::to_string(t_act) + "], \"weights\": {}, \"attrs\": {}}");
            add_op("{\"op\": \"e8_linear\", \"inputs\": [" + std::to_string(t_act) + "], \"outputs\": [" + std::to_string(t_dn) +
                   "], \"weights\": {\"codes\": \"" + lp + "dn.codes\", \"scales\": \"" + lp + "dn.scales\", \"bias\": \"" + lp + "dn.bias\"}, \"attrs\": {\"k_level\": 4, \"group_blocks\": 16}}");
            add_op("{\"op\": \"residual_add\", \"inputs\": [" + std::to_string(t_res1) + ", " + std::to_string(t_dn) + "], \"outputs\": [" + std::to_string(t_out) + "], \"weights\": {}, \"attrs\": {}}");
            cur = t_out;
        }

        std::ostringstream root;
        root << "{\n"
             << "  \"format\": \"kiri_graph_ir\",\n"
             << "  \"version\": 1,\n"
             << "  \"name\": \"bench_4layer_transformer\",\n"
             << "  \"max_dims\": {\"B\": 1, \"T\": " << T_max << "},\n"
             << "  \"inputs\": [0],\n"
             << "  \"outputs\": [" << cur << "],\n"
             << "  \"tensors\": [\n" << ts.str() << "\n  ],\n"
             << "  \"ops\": [\n" << ops.str() << "\n  ]\n"
             << "}\n";
        return root.str();
    };

    const std::string j_f32 = build_json("f32");
    const std::string j_f16 = build_json("f16");

    auto load = [&](const std::string& graph) {
        auto* session = kiri_session_load_memory(reinterpret_cast<const uint8_t*>(graph.data()), graph.size(),
                                                 weights_blob.data(), weights_blob.size(), 0, nullptr);
        if (!session) {
            std::fprintf(stderr, "Benchmark load failed: %s\n", kiri_session_last_error(nullptr));
            std::exit(EXIT_FAILURE);
        }
        return session;
    };
    KiriSession* s32 = load(j_f32);
    KiriSession* s16 = load(j_f16);
    KiriSessionStats st32{}, st16{};
    check(kiri_session_stats(s32, &st32), "stats FP32", s32);
    check(kiri_session_stats(s16, &st16), "stats FP16", s16);

    const KiriBackendKind bk = kiri_session_backend(s32);
    std::printf("Backend    : %s (ops %u -> %u)\n",
                kiri_backend_device_name(bk), st32.ops_before, st32.ops_after);
    std::printf("Arena FP32 : %8zu B (naive=%zu B, %.1f%% saved, %u slots / %u tensors, %u ops)\n",
                st32.arena_bytes, st32.naive_bytes,
                100.0 * (1.0 - static_cast<double>(st32.arena_bytes) / static_cast<double>(st32.naive_bytes)),
                st32.num_slots, st32.num_tensors, st32.ops_after);
    std::printf("Arena FP16 : %8zu B (naive=%zu B, %.1f%% saved, %.2fx vs FP32 arena)\n",
                st16.arena_bytes, st16.naive_bytes,
                100.0 * (1.0 - static_cast<double>(st16.arena_bytes) / static_cast<double>(st16.naive_bytes)),
                static_cast<double>(st16.arena_bytes) / static_cast<double>(st32.arena_bytes));
    std::printf("Weights    : %8zu B (%.2f MB, zero-copy safetensors)\n\n",
                st32.weight_mmap_bytes, static_cast<double>(st32.weight_mmap_bytes) / (1024.0 * 1024.0));
    constexpr int iters = 25;
    std::printf("%-8s %4s %12s %12s %10s %11s %6s %11s\n",
                "Arena", "T", "Latency(ms)", "Tok/s", "New(first)", "New(total)", "Runs", "Rel.L2");
    for (int T : {1, 16, 64}) {
        std::vector<float> x32(static_cast<size_t>(T) * D);
        std::vector<uint16_t> x16(x32.size());
        for (size_t i = 0; i < x32.size(); ++i) {
            x16[i] = input_half(rng.uniform(-0.5f, 0.5f));
            x32[i] = from_half(x16[i]);
        }
        int64_t sh[3] = {1, T, D};
        check(kiri_session_set_input(s32, "x", x32.data(), KIRI_DTYPE_F32, sh, 3), "set_input FP32", s32);
        check(kiri_session_set_input(s16, "x", x16.data(), KIRI_DTYPE_F16, sh, 3), "set_input FP16", s16);
        auto run32 = [&] { check(kiri_session_run(s32), "run FP32", s32); };
        auto run16 = [&] { check(kiri_session_run(s16), "run FP16", s16); };
        auto first32 = count_first_run(run32);
        auto first16 = count_first_run(run16);

        const void* y32_v = nullptr;
        const void* y16_v = nullptr;
        int64_t shape32[KIRI_MAX_RANK]{}, shape16[KIRI_MAX_RANK]{};
        int rank32 = 0, rank16 = 0;
        check(kiri_session_get_output(s32, "y", KIRI_DTYPE_F32, &y32_v, shape32, &rank32), "get_output FP32", s32);
        check(kiri_session_get_output(s16, "y", KIRI_DTYPE_F16, &y16_v, shape16, &rank16), "get_output FP16", s16);
        const float* y32 = static_cast<const float*>(y32_v);
        const uint16_t* y16 = static_cast<const uint16_t*>(y16_v);
        if (!y32 || !y16 || rank32 != 3 || rank16 != 3 ||
            !std::equal(sh, sh + 3, shape32) || !std::equal(sh, sh + 3, shape16)) {
            std::fprintf(stderr, "Unexpected output shape at T=%d\n", T);
            std::exit(EXIT_FAILURE);
        }
        double error = 0, norm = 0;
        for (size_t i = 0; i < x32.size(); ++i) {
            double ref = y32[i], diff = from_half(y16[i]) - ref;
            error += diff * diff;
            norm += ref * ref;
        }
        double rel_l2 = norm > 0 ? std::sqrt(error / norm) : std::numeric_limits<double>::infinity();
        if (!std::isfinite(rel_l2) || rel_l2 > 0.01) {
            std::fprintf(stderr, "FP16 vs FP32 failed at T=%d, relative L2=%g\n", T, rel_l2);
            std::exit(EXIT_FAILURE);
        }

        auto report = [&](const char* dtype, uint64_t first, Timing t, double err) {
            std::printf("%-8s %4d %12.3f %12.1f %10llu %11llu %6d %11.5g\n",
                        dtype, T, t.ms, T * 1000.0 / t.ms, static_cast<unsigned long long>(first),
                        static_cast<unsigned long long>(t.allocations), iters, err);
        };
        report("FP32", first32, bench_median_ms(5, iters, run32), 0.0);
        report("FP16", first16, bench_median_ms(5, iters, run16), rel_l2);
    }

    check(kiri_session_stats(s32, &st32), "final stats FP32", s32);
    std::printf("\nDispatch   : gpu_ops=%u cpu_fallback_ops=%u repacked=%zu B run_allocs=%llu\n",
                st32.gpu_ops_dispatched, st32.cpu_fallback_ops, st32.repacked_bytes,
                static_cast<unsigned long long>(st32.run_alloc_count));

    kiri_session_free(s32);
    kiri_session_free(s16);
}

} // namespace

int main() {
    kiri_cpu_init();
    auto features = kiri_cpu_features();
    std::printf("CPU kernels: %s, BLAS: %s\n",
                features & KIRI_CPU_AVX2_FMA ? "AVX2/FMA" : features & KIRI_CPU_NEON ? "NEON" : "baseline",
                features & KIRI_CPU_ACCELERATE ? "Accelerate" : features & KIRI_CPU_CBLAS ? "CBLAS" : "none");
    std::printf("New(first) = first call per case, New(total) = sum over timed runs after warmup.\n"
                "Counts interposed C++ new across threads, excludes malloc and private allocators.\n");
    bench_e8_kernels();
    bench_transformer_block();
    return 0;
}
