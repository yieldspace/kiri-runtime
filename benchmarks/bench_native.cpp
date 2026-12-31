/*
 * bench_native.cpp — Native CPU Benchmark for kiri-runtime
 *
 * Measures:
 *   1. 4096x1024 E8 quantized linear (`k=2` / 1.0 bpw and `k=4` / 2.0 bpw)
 *      at M=1 (L1-LUT SIMD GEMV) and M=200 (L2-hot Chunked Dequant + BLAS-3 hybrid).
 *   2. Multi-layer Transformer/Conformer encoder block (4 layers, D=512, H=8, D_ff=2048)
 *      with dynamic T=16 and T=64 on the same loaded session, comparing FP32 vs FP16
 *      static activation arena size, latency, and verifying zero heap allocations.
 */

#include "kiri_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <sstream>
#include <string>
#include <vector>

// Global operator new tracker to verify 0 heap allocations during inference
static thread_local bool g_track_allocs = false;
static thread_local uint64_t g_tracked_allocs = 0;

void* operator new(std::size_t sz) {
    if (g_track_allocs) ++g_tracked_allocs;
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t sz) {
    if (g_track_allocs) ++g_tracked_allocs;
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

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

template <typename Fn>
double bench_median_ms(int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> times;
    times.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void bench_e8_kernels() {
    std::printf("===========================================================================\n");
    std::printf("1. E8 Quantized Linear Kernel Benchmark (N=4096, K=1024, threads=%d)\n", kiri_cpu_num_threads());
    std::printf("===========================================================================\n");
    std::printf("%-10s %-6s %10s %12s %12s\n", "Format", "M", "Latency(ms)", "GFLOP/s", "Eff.BW(GB/s)");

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

        for (int M : {1, 200}) {
            std::vector<float> x(static_cast<size_t>(M) * K);
            std::vector<float> y(static_cast<size_t>(M) * N);
            for (auto& v : x) v = rng.uniform(-1.0f, 1.0f);

            int warmup = (M == 1) ? 20 : 5;
            int iters  = (M == 1) ? 100 : 25;
            double ms = bench_median_ms(warmup, iters, [&]() {
                kiri_cpu_e8_linear(
                    M, N, K, x.data(), KIRI_DTYPE_F32,
                    codes.data(), scales.data(), KIRI_DTYPE_F32,
                    bias.data(), KIRI_DTYPE_F32,
                    y.data(), k_lvl, group_blocks
                );
            });
            double flops = 2.0 * static_cast<double>(M) * N * K;
            double gflops = (flops / (ms * 1e-3)) / 1e9;
            double gbs = (weight_bytes / (ms * 1e-3)) / 1e9;
            std::printf("%-10s %-6d %10.3f %12.1f %12.1f\n", label, M, ms, gflops, gbs);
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
    const int H = 8;
    const int Dh = 64;
    const int D_ff = 2048;
    const int T_max = 64;
    const int blk = 128;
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

    KiriSession* s32 = kiri_session_load_memory(
        reinterpret_cast<const uint8_t*>(j_f32.data()), j_f32.size(),
        weights_blob.data(), weights_blob.size(), 0
    );
    KiriSession* s16 = kiri_session_load_memory(
        reinterpret_cast<const uint8_t*>(j_f16.data()), j_f16.size(),
        weights_blob.data(), weights_blob.size(), 0
    );
    if (!s32 || !s16) {
        std::fprintf(stderr, "Failed to load benchmark sessions!\n");
        std::exit(1);
    }

    KiriArenaStats st32{}, st16{};
    kiri_session_arena_stats(s32, &st32);
    kiri_session_arena_stats(s16, &st16);

    std::printf("Arena FP32 : %8zu B (naive=%zu B, %.1f%% saved, %u slots / %u tensors, %u ops)\n",
                st32.arena_bytes, st32.naive_bytes,
                100.0 * (1.0 - static_cast<double>(st32.arena_bytes) / static_cast<double>(st32.naive_bytes)),
                st32.num_slots, st32.num_tensors, st32.num_ops);
    std::printf("Arena FP16 : %8zu B (naive=%zu B, %.1f%% saved, %.2fx vs FP32 arena)\n",
                st16.arena_bytes, st16.naive_bytes,
                100.0 * (1.0 - static_cast<double>(st16.arena_bytes) / static_cast<double>(st16.naive_bytes)),
                static_cast<double>(st16.arena_bytes) / static_cast<double>(st32.arena_bytes));
    std::printf("Weights    : %8zu B (%.2f MB, zero-copy safetensors)\n\n",
                st32.weight_mmap_bytes, static_cast<double>(st32.weight_mmap_bytes) / (1024.0 * 1024.0));
    std::printf("%-8s %-6s %10s %12s %10s\n", "Arena", "T", "Latency(ms)", "Tok/s", "HeapAllocs");

    for (int T : {16, 64}) {
        std::vector<float> x32(static_cast<size_t>(T) * D);
        std::vector<uint16_t> x16(static_cast<size_t>(T) * D, 0x3C00u); // 1.0 in f16
        for (auto& v : x32) v = rng.uniform(-0.5f, 0.5f);
        int64_t sh[3] = {1, T, D};

        kiri_session_set_input_f32(s32, "x", x32.data(), sh, 3);
        g_tracked_allocs = 0;
        g_track_allocs = true;
        kiri_session_run(s32);
        g_track_allocs = false;
        uint64_t alloc32 = g_tracked_allocs;
        double ms32 = bench_median_ms(5, 25, [&]() { kiri_session_run(s32); });
        std::printf("%-8s %-6d %10.3f %12.1f %10llu\n", "FP32", T, ms32, static_cast<double>(T) / (ms32 * 1e-3),
                    static_cast<unsigned long long>(alloc32));

        kiri_session_set_input_f16(s16, "x", x16.data(), sh, 3);
        g_tracked_allocs = 0;
        g_track_allocs = true;
        kiri_session_run(s16);
        g_track_allocs = false;
        uint64_t alloc16 = g_tracked_allocs;
        double ms16 = bench_median_ms(5, 25, [&]() { kiri_session_run(s16); });
        std::printf("%-8s %-6d %10.3f %12.1f %10llu\n", "FP16", T, ms16, static_cast<double>(T) / (ms16 * 1e-3),
                    static_cast<unsigned long long>(alloc16));
    }

    kiri_session_free(s32);
    kiri_session_free(s16);
}

} // namespace

int main() {
    kiri_cpu_init();
    bench_e8_kernels();
    bench_transformer_block();
    return 0;
}
