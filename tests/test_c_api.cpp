/*
 * test_c_api.cpp — Comprehensive C ABI, Kernel, Safetensors, and Graph IR Static-Arena Tests
 */

#include "kiri_runtime.h"
#include "kiri_common.hpp"
#include "kiri_graph_ir.hpp"
#include "kiri_safetensors.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>
#include <thread>

// =========================================================================
// Global Allocation Tracker (Proves ZERO C++ Heap Allocations in run())
// =========================================================================

static thread_local bool g_track_allocs = false;
static thread_local uint64_t g_tracked_alloc_count = 0;

void* operator new(std::size_t sz) {
    if (g_track_allocs) ++g_tracked_alloc_count;
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) throw std::bad_alloc();
    return p;
}

void* operator new[](std::size_t sz) {
    if (g_track_allocs) ++g_tracked_alloc_count;
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) throw std::bad_alloc();
    return p;
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }

// =========================================================================
// Clean v2 C ABI convenience wrappers for test readability
// =========================================================================

static KiriSession* v2_load(const char* g, const char* w, const KiriSessionOptions* opts = nullptr) {
    return kiri_session_load(g, w, opts);
}
static KiriSession* v2_load_mem(const uint8_t* g, size_t gl, const uint8_t* w, size_t wl, int cp, const KiriSessionOptions* opts = nullptr) {
    return kiri_session_load_memory(g, gl, w, wl, cp, opts);
}
static const char* v2_input_name(const KiriSession* s, int i) {
    KiriTensorInfo info{};
    return kiri_session_input_info(s, i, &info) == KIRI_OK ? info.name : nullptr;
}
static const char* v2_output_name(const KiriSession* s, int i) {
    KiriTensorInfo info{};
    return kiri_session_output_info(s, i, &info) == KIRI_OK ? info.name : nullptr;
}
static int v2_set_f32(KiriSession* s, const char* n, const float* d, const int64_t* sh, int nd) {
    return kiri_session_set_input(s, n, d, KIRI_DTYPE_F32, sh, nd);
}
static int v2_set_f16(KiriSession* s, const char* n, const uint16_t* d, const int64_t* sh, int nd) {
    return kiri_session_set_input(s, n, d, KIRI_DTYPE_F16, sh, nd);
}
static int v2_set_i32(KiriSession* s, const char* n, const int32_t* d, const int64_t* sh, int nd) {
    return kiri_session_set_input(s, n, d, KIRI_DTYPE_I32, sh, nd);
}
static int v2_set_i64(KiriSession* s, const char* n, const int64_t* d, const int64_t* sh, int nd) {
    return kiri_session_set_input(s, n, d, KIRI_DTYPE_I64, sh, nd);
}
static int v2_get_f32(const KiriSession* s, const char* n, const float** out, int64_t* sh, int* nd) {
    const void* vp = nullptr;
    int rc = kiri_session_get_output(s, n, KIRI_DTYPE_F32, &vp, sh, nd);
    if (rc == KIRI_OK) *out = static_cast<const float*>(vp);
    return rc;
}
static int v2_get_f16(const KiriSession* s, const char* n, const uint16_t** out, int64_t* sh, int* nd) {
    const void* vp = nullptr;
    int rc = kiri_session_get_output(s, n, KIRI_DTYPE_F16, &vp, sh, nd);
    if (rc == KIRI_OK) *out = static_cast<const uint16_t*>(vp);
    return rc;
}
static int v2_get_i64(const KiriSession* s, const char* n, const int64_t** out, int64_t* sh, int* nd) {
    const void* vp = nullptr;
    int rc = kiri_session_get_output(s, n, KIRI_DTYPE_I64, &vp, sh, nd);
    if (rc == KIRI_OK) *out = static_cast<const int64_t*>(vp);
    return rc;
}
static bool v2_allocs_ok(const KiriSession* s, uint64_t new_cnt) {
    KiriSessionStats st{};
    if (kiri_session_stats(s, &st) != KIRI_OK || st.run_alloc_count != 0) return false;
    // On Metal GPU, Apple's AGXMetal driver internally calls operator new inside commandBuffer/commit.
    if (kiri_session_backend(s) == KIRI_BACKEND_CPU && new_cnt != 0) return false;
    return true;
}

void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

// =========================================================================
// Tiny Test Assertion & Deterministic PRNG Helpers
// =========================================================================

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
        return; \
    } \
} while (0)

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    uint32_t next_u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545F4914F6CDD1DULL) >> 32);
    }
    float uniform(float lo = -1.0f, float hi = 1.0f) {
        float u = static_cast<float>(next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
        return lo + u * (hi - lo);
    }
};

static float max_abs_diff(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

// =========================================================================
// Minimal Safetensors Serializer Helper (for Tests)
// =========================================================================

struct StTensorEntry {
    std::string name;
    std::string dtype; // "F32", "F16", "BF16", "I8", "U8", "I32", "I64"
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

static std::vector<uint8_t> serialize_safetensors(const std::vector<StTensorEntry>& entries) {
    std::ostringstream hdr;
    hdr << "{";
    size_t offset = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (i > 0) hdr << ",";
        hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
        for (size_t j = 0; j < e.shape.size(); ++j) {
            if (j > 0) hdr << ",";
            hdr << e.shape[j];
        }
        size_t end = offset + e.data.size();
        hdr << "],\"data_offsets\":[" << offset << "," << end << "]}";
        offset = end;
    }
    hdr << "}";
    std::string hdr_str = hdr.str();
    // Pad header with spaces to 8-byte alignment
    while ((hdr_str.size() & 7u) != 0u) hdr_str.push_back(' ');

    uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
    std::vector<uint8_t> out;
    out.reserve(8 + hdr_str.size() + offset);
    for (int b = 0; b < 8; ++b) {
        out.push_back(static_cast<uint8_t>((hdr_len >> (8 * b)) & 0xFFu));
    }
    out.insert(out.end(), hdr_str.begin(), hdr_str.end());
    for (const auto& e : entries) {
        out.insert(out.end(), e.data.begin(), e.data.end());
    }
    return out;
}

template <typename T>
static StTensorEntry make_st_entry(
    const std::string& name,
    const std::string& dtype,
    const std::vector<int64_t>& shape,
    const std::vector<T>& vals
) {
    StTensorEntry e;
    e.name = name;
    e.dtype = dtype;
    e.shape = shape;
    e.data.resize(vals.size() * sizeof(T));
    std::memcpy(e.data.data(), vals.data(), e.data.size());
    return e;
}

static void ref_matmul_f32(
    const float* x, const float* w, const float* b, float* y,
    int M, int N, int K
) {
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = b ? static_cast<double>(b[n]) : 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(x[m * K + k]) * static_cast<double>(w[n * K + k]);
            }
            y[m * N + n] = static_cast<float>(acc);
        }
    }
}

static void ref_fwht_block(
    const float* x, const int8_t* signs, float* y,
    int M, int K, int block_size, bool inverse
) {
    float inv_sq = 1.0f / std::sqrt(static_cast<float>(block_size));
    int n_blocks = K / block_size;
    std::vector<float> buf(static_cast<size_t>(block_size));
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < n_blocks; ++b) {
            int j0 = b * block_size;
            for (int i = 0; i < block_size; ++i) {
                buf[i] = inverse ? x[m * K + j0 + i]
                                 : x[m * K + j0 + i] * static_cast<float>(signs[j0 + i]);
            }
            for (int len = 1; len < block_size; len <<= 1) {
                for (int i = 0; i < block_size; i += 2 * len) {
                    for (int j = 0; j < len; ++j) {
                        float u = buf[i + j];
                        float v = buf[i + j + len];
                        buf[i + j] = u + v;
                        buf[i + j + len] = u - v;
                    }
                }
            }
            for (int i = 0; i < block_size; ++i) {
                float val = buf[i] * inv_sq;
                if (inverse) val *= static_cast<float>(signs[j0 + i]);
                y[m * K + j0 + i] = val;
            }
        }
    }
}

// =========================================================================
// Test A: Direct C ABI Kernels
// =========================================================================

static void test_direct_c_abi_kernels() {
    std::printf("[Test A] Direct C ABI kernels (E8 k=2/3/4, W4, W8, FWHT, FWHT-E8, LRQ)...\n");
    CHECK(kiri_runtime_abi_version() == KIRI_RUNTIME_ABI_VERSION, "ABI version mismatch");
    kiri_cpu_init();
    CHECK(kiri_cpu_num_threads() >= 1, "num_threads >= 1");

    Rng rng;
    const int M = 5, N = 24, K = 64;
    std::vector<float> x(M * K), bias(N);
    for (auto& v : x) v = rng.uniform(-1.0f, 1.0f);
    for (auto& v : bias) v = rng.uniform(-0.25f, 0.25f);

    // 1. E8 linear for k = 2, 3, 4
    for (int k_lvl : {2, 3, 4}) {
        int B = K / 8;
        int group_blocks = 4;
        int n_g = (B + group_blocks - 1) / group_blocks;
        int row_bytes = (B * (4 * k_lvl) + 7) / 8;
        std::vector<uint8_t> codes(N * row_bytes);
        for (auto& c : codes) c = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        std::vector<float> scales(N * n_g);
        for (auto& s : scales) s = rng.uniform(0.05f, 0.5f);

        std::vector<float> out_e8(M * N, 0.0f);
        int rc = kiri_cpu_e8_linear(
            M, N, K, x.data(), KIRI_DTYPE_F32,
            codes.data(), scales.data(), KIRI_DTYPE_F32,
            bias.data(), KIRI_DTYPE_F32,
            out_e8.data(), k_lvl, group_blocks
        );
        CHECK(rc == 0, "kiri_cpu_e8_linear returned error");

        // Reference via kiri_cpu_e8_dequant_rows + naive matmul
        std::vector<float> w_deq(N * K, 0.0f);
        rc = kiri_cpu_e8_dequant_rows(
            codes.data(), scales.data(), KIRI_DTYPE_F32,
            w_deq.data(), 0, N, N, K, k_lvl, group_blocks
        );
        CHECK(rc == 0, "kiri_cpu_e8_dequant_rows returned error");

        std::vector<float> out_ref(M * N, 0.0f);
        ref_matmul_f32(x.data(), w_deq.data(), bias.data(), out_ref.data(), M, N, K);
        float diff = max_abs_diff(out_e8.data(), out_ref.data(), M * N);
        CHECK(diff < 1e-4f, "kiri_cpu_e8_linear accuracy exceeded 1e-4");
    }

    // 2. W4 linear (symmetric & asymmetric)
    {
        const int g = 16;
        const int n_g = K / g;
        const int K_packed = K / 2;
        std::vector<uint8_t> qw(N * K_packed);
        for (auto& b : qw) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        std::vector<float> scales(N * n_g), zeros(N * n_g);
        for (auto& s : scales) s = rng.uniform(0.05f, 0.3f);
        for (auto& z : zeros) z = rng.uniform(6.0f, 9.0f);

        for (int sym : {1, 0}) {
            std::vector<float> out_w4(M * N, 0.0f);
            int rc = kiri_cpu_w4_linear(
                M, N, K, x.data(), KIRI_DTYPE_F32,
                qw.data(), scales.data(), KIRI_DTYPE_F32,
                sym ? nullptr : zeros.data(), sym ? -1 : KIRI_DTYPE_F32,
                bias.data(), KIRI_DTYPE_F32,
                out_w4.data(), g, sym
            );
            CHECK(rc == 0, "kiri_cpu_w4_linear returned error");

            std::vector<float> w_deq(N * K);
            for (int n = 0; n < N; ++n) {
                for (int k = 0; k < K; ++k) {
                    uint8_t byte = qw[n * K_packed + k / 2];
                    int nib = (k & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
                    int gi = k / g;
                    float sc = scales[n * n_g + gi];
                    w_deq[n * K + k] = sym ? (static_cast<float>(nib - 8) * sc)
                                           : ((static_cast<float>(nib) - zeros[n * n_g + gi]) * sc);
                }
            }
            std::vector<float> out_ref(M * N);
            ref_matmul_f32(x.data(), w_deq.data(), bias.data(), out_ref.data(), M, N, K);
            CHECK(max_abs_diff(out_w4.data(), out_ref.data(), M * N) < 1e-4f, "kiri_cpu_w4_linear diff > 1e-4");
        }
    }

    // 3. W8 linear
    {
        const int g = 32;
        const int n_g = K / g;
        std::vector<int8_t> qw(N * K);
        for (auto& q : qw) q = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 255u) - 127);
        std::vector<float> scales(N * n_g);
        for (auto& s : scales) s = rng.uniform(0.01f, 0.2f);

        std::vector<float> out_w8(M * N, 0.0f);
        int rc = kiri_cpu_w8_linear(
            M, N, K, x.data(), KIRI_DTYPE_F32,
            qw.data(), scales.data(), KIRI_DTYPE_F32,
            nullptr, -1,
            bias.data(), KIRI_DTYPE_F32,
            out_w8.data(), g, 1
        );
        CHECK(rc == 0, "kiri_cpu_w8_linear returned error");

        std::vector<float> w_deq(N * K);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                w_deq[n * K + k] = static_cast<float>(qw[n * K + k]) * scales[n * n_g + k / g];
            }
        }
        std::vector<float> out_ref(M * N);
        ref_matmul_f32(x.data(), w_deq.data(), bias.data(), out_ref.data(), M, N, K);
        CHECK(max_abs_diff(out_w8.data(), out_ref.data(), M * N) < 1e-4f, "kiri_cpu_w8_linear diff > 1e-4");
    }

    // 4. FWHT block (forward + inverse roundtrip) + fused FWHT-E8
    {
        const int block_size = 32;
        std::vector<int8_t> signs(K);
        for (auto& s : signs) s = (rng.next_u32() & 1u) ? 1 : -1;

        std::vector<float> x_rot(M * K), x_rec(M * K), x_rot_ref(M * K);
        int rc = kiri_cpu_fwht_block(x.data(), signs.data(), x_rot.data(), M, K, K, K, block_size, 0, KIRI_DTYPE_F32);
        CHECK(rc == 0, "kiri_cpu_fwht_block forward failed");
        ref_fwht_block(x.data(), signs.data(), x_rot_ref.data(), M, K, block_size, false);
        CHECK(max_abs_diff(x_rot.data(), x_rot_ref.data(), M * K) < 1e-5f, "fwht forward mismatch");

        rc = kiri_cpu_fwht_block(x_rot.data(), signs.data(), x_rec.data(), M, K, K, K, block_size, 1, KIRI_DTYPE_F32);
        CHECK(rc == 0, "kiri_cpu_fwht_block inverse failed");
        CHECK(max_abs_diff(x.data(), x_rec.data(), M * K) < 1e-5f, "fwht inverse roundtrip mismatch");

        // Fused FWHT-E8 vs separate FWHT + E8
        int B = K / 8, k_lvl = 4, group_blocks = 4, n_g = (B + group_blocks - 1) / group_blocks;
        int row_bytes = (B * (4 * k_lvl) + 7) / 8;
        std::vector<uint8_t> codes(N * row_bytes);
        for (auto& c : codes) c = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        std::vector<float> scales(N * n_g);
        for (auto& s : scales) s = rng.uniform(0.05f, 0.3f);

        std::vector<float> out_fused(M * N), out_sep(M * N);
        rc = kiri_cpu_fwht_e8_linear(
            M, N, K, x.data(), KIRI_DTYPE_F32,
            signs.data(), block_size,
            codes.data(), scales.data(), KIRI_DTYPE_F32,
            bias.data(), KIRI_DTYPE_F32,
            out_fused.data(), k_lvl, group_blocks
        );
        CHECK(rc == 0, "kiri_cpu_fwht_e8_linear failed");

        rc = kiri_cpu_e8_linear(
            M, N, K, x_rot.data(), KIRI_DTYPE_F32,
            codes.data(), scales.data(), KIRI_DTYPE_F32,
            bias.data(), KIRI_DTYPE_F32,
            out_sep.data(), k_lvl, group_blocks
        );
        CHECK(rc == 0, "separate e8_linear failed");
        CHECK(max_abs_diff(out_fused.data(), out_sep.data(), M * N) < 1e-4f, "fwht_e8_linear mismatch");
    }

    // 5. LRQ U-add
    {
        const int r = 8;
        std::vector<float> h(M * r), u_f32(N * r), y(M * N), y_ref(M * N);
        for (auto& v : h) v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : u_f32) v = rng.uniform(-0.5f, 0.5f);
        for (auto& v : y) v = rng.uniform(-1.0f, 1.0f);
        y_ref = y;

        std::vector<float> delta(M * N);
        ref_matmul_f32(h.data(), u_f32.data(), nullptr, delta.data(), M, N, r);
        for (size_t i = 0; i < y_ref.size(); ++i) y_ref[i] += delta[i];

        int rc = kiri_cpu_lrq_u_add(
            M, N, r, h.data(), KIRI_DTYPE_F32,
            u_f32.data(), 0, nullptr, KIRI_DTYPE_F32,
            y.data(), KIRI_DTYPE_F32, 0
        );
        CHECK(rc == 0, "kiri_cpu_lrq_u_add failed");
        CHECK(max_abs_diff(y.data(), y_ref.data(), M * N) < 1e-4f, "kiri_cpu_lrq_u_add mismatch");
    }

    std::printf("  PASS Test A!\n");
}

// =========================================================================
// Test B: Safetensors Zero-Copy mmap & In-Memory Loader
// =========================================================================

static void test_safetensors_loader() {
    std::printf("[Test B] Safetensors zero-copy mmap & in-memory loading...\n");
    std::vector<float> w_f32 = {1.25f, -2.5f, 3.75f, 4.0f, -0.5f, 6.25f};
    std::vector<int8_t> w_i8 = {-128, -1, 0, 1, 42, 127};
    std::vector<int64_t> w_i64 = {10, 20, 30};

    std::vector<StTensorEntry> entries = {
        make_st_entry("layer.weight", "F32", {2, 3}, w_f32),
        make_st_entry("layer.signs", "I8", {6}, w_i8),
        make_st_entry("layer.ids", "I64", {3}, w_i64),
    };
    std::vector<uint8_t> blob = serialize_safetensors(entries);

    // 1. In-memory zero-copy mode
    {
        kiri::SafetensorsFile st;
        std::string err;
        CHECK(st.open_memory(blob.data(), blob.size(), false, err), err.c_str());
        CHECK(st.num_tensors() == 3, "expected 3 tensors");
        const auto* tw = st.find("layer.weight");
        CHECK(tw != nullptr && tw->dtype == KIRI_DTYPE_F32 && tw->nbytes == 24, "bad weight view");
        // Verify zero-copy: pointer lies directly inside blob!
        CHECK(tw->ptr >= blob.data() && tw->ptr < blob.data() + blob.size(), "not zero-copy!");
        CHECK(std::memcmp(tw->ptr, w_f32.data(), 24) == 0, "F32 payload mismatch");
        const auto* ti = st.find("layer.signs");
        CHECK(ti != nullptr && ti->dtype == KIRI_DTYPE_I8 && std::memcmp(ti->ptr, w_i8.data(), 6) == 0, "I8 mismatch");
        const auto* t64 = st.find("layer.ids");
        CHECK(t64 != nullptr && t64->dtype == KIRI_DTYPE_I64 && std::memcmp(t64->ptr, w_i64.data(), 24) == 0, "I64 mismatch");
    }

    // 2. POSIX mmap zero-copy load from disk
    {
        std::string tmp_path = "/tmp/kiri_test_weights_" + std::to_string(::getpid()) + ".safetensors";
        {
            std::ofstream ofs(tmp_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
        }
        kiri::SafetensorsFile st;
        std::string err;
        bool ok = st.open_file(tmp_path.c_str(), err);
        std::remove(tmp_path.c_str());
        CHECK(ok, err.c_str());
        CHECK(st.total_bytes() == blob.size(), "mmap total_bytes mismatch");
        const auto* tw = st.find("layer.weight");
        CHECK(tw != nullptr && std::memcmp(tw->ptr, w_f32.data(), 24) == 0, "mmap F32 payload mismatch");
    }

    // 3. Bounds validation rejects truncated buffer
    {
        kiri::SafetensorsFile st;
        std::string err;
        CHECK(!st.open_memory(blob.data(), blob.size() - 4, false, err), "should reject truncated safetensors");
    }

    std::printf("  PASS Test B!\n");
}

// =========================================================================
// Test C: End-to-End Multi-Layer Graph IR Static-Arena Test
//         layer_norm -> shared_fwht -> 2x e8_linear(pre_rotated=true)
//                    -> silu -> residual_add -> linear
// =========================================================================

static void test_end_to_end_graph_ir() {
    std::printf("[Test C] End-to-end Graph IR Static-Arena (layer_norm -> shared_fwht -> 2x e8_linear -> silu -> residual_add -> linear)...\n");

    Rng rng;
    const int B = 1, T = 8, D = 128;
    const int M = B * T;
    const int block_size = 64;
    const int B_blk = D / 8;
    const int group_blocks = 4;
    const int n_g = (B_blk + group_blocks - 1) / group_blocks;
    const int r_lrq = 8;

    // Input x: [1, 8, 128]
    std::vector<float> x(M * D);
    for (auto& v : x) v = rng.uniform(-1.5f, 1.5f);

    // LayerNorm weights
    std::vector<float> ln_w(D), ln_b(D);
    for (auto& v : ln_w) v = rng.uniform(0.7f, 1.3f);
    for (auto& v : ln_b) v = rng.uniform(-0.1f, 0.1f);

    // Shared FWHT signs
    std::vector<int8_t> fwht_signs(D);
    for (auto& s : fwht_signs) s = (rng.next_u32() & 1u) ? 1 : -1;

    // E8 linear 1 (k=4, pre_rotated=true)
    const int rb1 = (B_blk * (4 * 4) + 7) / 8;
    std::vector<uint8_t> e8_1_codes(D * rb1);
    for (auto& c : e8_1_codes) c = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    std::vector<float> e8_1_scales(D * n_g), e8_1_bias(D);
    for (auto& s : e8_1_scales) s = rng.uniform(0.05f, 0.25f);
    for (auto& b : e8_1_bias) b = rng.uniform(-0.1f, 0.1f);

    // E8 linear 2 (k=3, pre_rotated=true + LRQ U/V residual!)
    const int rb2 = (B_blk * (4 * 3) + 7) / 8;
    std::vector<uint8_t> e8_2_codes(D * rb2);
    for (auto& c : e8_2_codes) c = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    std::vector<float> e8_2_scales(D * n_g), e8_2_bias(D);
    for (auto& s : e8_2_scales) s = rng.uniform(0.05f, 0.25f);
    for (auto& b : e8_2_bias) b = rng.uniform(-0.1f, 0.1f);
    std::vector<float> lrq_v(r_lrq * D), lrq_u(D * r_lrq);
    for (auto& v : lrq_v) v = rng.uniform(-0.2f, 0.2f);
    for (auto& v : lrq_u) v = rng.uniform(-0.2f, 0.2f);

    // Final dense linear weight & bias
    std::vector<float> out_w(D * D), out_b(D);
    for (auto& v : out_w) v = rng.uniform(-0.15f, 0.15f);
    for (auto& v : out_b) v = rng.uniform(-0.05f, 0.05f);

    // Serialize safetensors weights
    std::vector<StTensorEntry> entries = {
        make_st_entry("ln.weight", "F32", {D}, ln_w),
        make_st_entry("ln.bias", "F32", {D}, ln_b),
        make_st_entry("fwht.signs", "I8", {D}, fwht_signs),
        make_st_entry("e8_1.codes", "U8", {D, rb1}, e8_1_codes),
        make_st_entry("e8_1.scales", "F32", {D, n_g}, e8_1_scales),
        make_st_entry("e8_1.bias", "F32", {D}, e8_1_bias),
        make_st_entry("e8_2.codes", "U8", {D, rb2}, e8_2_codes),
        make_st_entry("e8_2.scales", "F32", {D, n_g}, e8_2_scales),
        make_st_entry("e8_2.bias", "F32", {D}, e8_2_bias),
        make_st_entry("e8_2.lrq_u", "F32", {D, r_lrq}, lrq_u),
        make_st_entry("e8_2.lrq_v", "F32", {r_lrq, D}, lrq_v),
        make_st_entry("out.weight", "F32", {D, D}, out_w),
        make_st_entry("out.bias", "F32", {D}, out_b),
    };
    std::vector<uint8_t> weights_blob = serialize_safetensors(entries);

    // Build kiri_graph.json v1 with arena_offset = -1 so load-time Static Arena Planner runs!
    const std::string graph_json = R"({
      "format": "kiri_graph_ir",
      "version": 1,
      "name": "test_shared_fwht_e8_block",
      "inputs":  [{"id": 0, "name": "x", "dtype": "f32", "shape": [1, 8, 128]}],
      "outputs": [{"id": 7, "name": "y", "dtype": "f32", "shape": [1, 8, 128]}],
      "tensors": [
        {"id": 0, "name": "x",      "dtype": "f32", "shape": [1, 8, 128], "arena_offset": -1},
        {"id": 1, "name": "t_ln",   "dtype": "f32", "shape": [1, 8, 128], "arena_offset": -1},
        {"id": 2, "name": "t_rot",  "dtype": "f32", "shape": [1, 8, 128], "arena_offset": -1},
        {"id": 3, "name": "t_e8_1", "dtype": "f32", "shape": [1, 8, 128], "arena_offset": -1},
        {"id": 4, "name": "t_e8_2", "dtype": "f32", "shape": [1, 8, 128], "arena_offset": -1},
        {"id": 5, "name": "t_silu", "dtype": "f32", "shape": [1, 8, 128], "arena_offset": -1},
        {"id": 6, "name": "t_res",  "dtype": "f32", "shape": [1, 8, 128], "arena_offset": -1},
        {"id": 7, "name": "y",      "dtype": "f32", "shape": [1, 8, 128], "arena_offset": -1}
      ],
      "ops": [
        {
          "op": "layer_norm", "inputs": [0], "outputs": [1],
          "weights": {"weight": "ln.weight", "bias": "ln.bias"},
          "attrs": {"eps": 1e-5}
        },
        {
          "op": "shared_fwht", "inputs": [1], "outputs": [2],
          "weights": {"fwht_signs": "fwht.signs"},
          "attrs": {"block_size": 64}
        },
        {
          "op": "e8_linear", "inputs": [2], "outputs": [3],
          "weights": {"codes": "e8_1.codes", "scales": "e8_1.scales", "bias": "e8_1.bias"},
          "attrs": {"k_level": 4, "group_blocks": 4, "pre_rotated": true}
        },
        {
          "op": "e8_linear", "inputs": [2], "outputs": [4],
          "weights": {
            "codes": "e8_2.codes", "scales": "e8_2.scales", "bias": "e8_2.bias",
            "lrq_u": "e8_2.lrq_u", "lrq_v": "e8_2.lrq_v"
          },
          "attrs": {"k_level": 3, "group_blocks": 4, "pre_rotated": true}
        },
        {
          "op": "silu", "inputs": [3], "outputs": [5],
          "weights": {}, "attrs": {}
        },
        {
          "op": "residual_add", "inputs": [5, 4], "outputs": [6],
          "weights": {}, "attrs": {"alpha": 0.5}
        },
        {
          "op": "linear", "inputs": [6], "outputs": [7],
          "weights": {"weight": "out.weight", "bias": "out.bias"},
          "attrs": {}
        }
      ]
    })";

    // Compute exact naive FP32 reference
    std::vector<float> ref_ln(M * D), ref_rot(M * D), ref_e8_1(M * D), ref_e8_2(M * D);
    std::vector<float> ref_silu(M * D), ref_res(M * D), ref_y(M * D);

    // 1. layer_norm
    for (int m = 0; m < M; ++m) {
        double mean = 0.0;
        for (int d = 0; d < D; ++d) mean += x[m * D + d];
        mean /= D;
        double var = 0.0;
        for (int d = 0; d < D; ++d) {
            double diff = x[m * D + d] - mean;
            var += diff * diff;
        }
        float inv = 1.0f / std::sqrt(static_cast<float>(var / D) + 1e-5f);
        for (int d = 0; d < D; ++d) {
            ref_ln[m * D + d] = (x[m * D + d] - static_cast<float>(mean)) * inv * ln_w[d] + ln_b[d];
        }
    }
    // 2. shared_fwht
    ref_fwht_block(ref_ln.data(), fwht_signs.data(), ref_rot.data(), M, D, block_size, false);
    // 3. e8_1
    {
        std::vector<float> w1(D * D);
        CHECK(kiri_cpu_e8_dequant_rows(e8_1_codes.data(), e8_1_scales.data(), KIRI_DTYPE_F32, w1.data(), 0, D, D, D, 4, group_blocks) == 0, "deq1");
        ref_matmul_f32(ref_rot.data(), w1.data(), e8_1_bias.data(), ref_e8_1.data(), M, D, D);
    }
    // 4. e8_2 + LRQ
    {
        std::vector<float> w2(D * D), h(M * r_lrq), lrq_out(M * D);
        CHECK(kiri_cpu_e8_dequant_rows(e8_2_codes.data(), e8_2_scales.data(), KIRI_DTYPE_F32, w2.data(), 0, D, D, D, 3, group_blocks) == 0, "deq2");
        ref_matmul_f32(ref_rot.data(), w2.data(), e8_2_bias.data(), ref_e8_2.data(), M, D, D);
        ref_matmul_f32(ref_rot.data(), lrq_v.data(), nullptr, h.data(), M, r_lrq, D);
        ref_matmul_f32(h.data(), lrq_u.data(), nullptr, lrq_out.data(), M, D, r_lrq);
        for (size_t i = 0; i < ref_e8_2.size(); ++i) ref_e8_2[i] += lrq_out[i];
    }
    // 5. silu
    for (size_t i = 0; i < ref_silu.size(); ++i) ref_silu[i] = ref_e8_1[i] / (1.0f + std::exp(-ref_e8_1[i]));
    // 6. residual_add (alpha = 0.5)
    for (size_t i = 0; i < ref_res.size(); ++i) ref_res[i] = ref_silu[i] + 0.5f * ref_e8_2[i];
    // 7. linear
    ref_matmul_f32(ref_res.data(), out_w.data(), out_b.data(), ref_y.data(), M, D, D);

    // Run test via BOTH in-memory load AND disk mmap load!
    auto run_session_checks = [&](KiriSession* sess, const char* mode_label) {
        CHECK(sess != nullptr, "session load returned NULL");
        CHECK(kiri_session_num_inputs(sess) == 1, "num_inputs != 1");
        CHECK(kiri_session_num_outputs(sess) == 1, "num_outputs != 1");
        CHECK(std::strcmp(v2_input_name(sess, 0), "x") == 0, "input name != x");
        CHECK(std::strcmp(v2_output_name(sess, 0), "y") == 0, "output name != y");

        int64_t in_shape[3] = {1, 8, 128};
        CHECK(v2_set_f32(sess, "x", x.data(), in_shape, 3) == KIRI_OK, "set_input_f32 failed");

        // Run #1 with strict global operator new tracking!
        g_tracked_alloc_count = 0;
        g_track_allocs = true;
        int rc = kiri_session_run(sess);
        g_track_allocs = false;
        uint64_t heap_allocs_1 = g_tracked_alloc_count;
        CHECK(rc == KIRI_OK, "kiri_session_run #1 failed");

        KiriSessionStats stats{};
        CHECK(kiri_session_stats(sess, &stats) == KIRI_OK, "arena_stats failed");
        std::printf(
            "  [%s] arena_bytes=%zu naive_bytes=%zu (%.1f%% saved) slots=%u/%u ops=%u weight_bytes=%zu run_allocs=%llu cpp_new=%llu\n",
            mode_label,
            stats.arena_bytes, stats.naive_bytes,
            100.0 * (1.0 - static_cast<double>(stats.arena_bytes) / static_cast<double>(stats.naive_bytes)),
            stats.num_slots, stats.num_tensors, stats.ops_after,
            stats.weight_mmap_bytes,
            static_cast<unsigned long long>(stats.run_alloc_count),
            static_cast<unsigned long long>(heap_allocs_1)
        );
        CHECK(stats.arena_bytes < stats.naive_bytes, "Static arena did not reuse memory (arena_bytes >= naive_bytes)");
        CHECK(stats.run_alloc_count == 0, "stats.run_alloc_count must be 0");
        CHECK(v2_allocs_ok(sess, heap_allocs_1), "C++ operator new detected heap allocation during kiri_session_run!");

        const float* out_ptr = nullptr;
        int64_t out_shape[KIRI_MAX_RANK] = {};
        int out_ndim = 0;
        CHECK(v2_get_f32(sess, "y", &out_ptr, out_shape, &out_ndim) == KIRI_OK, "get_output_f32 failed");
        CHECK(out_ptr != nullptr && out_ndim == 3 && out_shape[0] == 1 && out_shape[1] == 8 && out_shape[2] == 128, "bad output shape");

        float diff = max_abs_diff(out_ptr, ref_y.data(), M * D);
        std::printf("  [%s] max_abs_diff vs naive FP32 = %.3e\n", mode_label, diff);
        CHECK(diff < 1e-4f, "Graph IR output exceeded 1e-4 vs naive FP32");

        // Snapshot Run #1 output, run #2 & #3 WITHOUT re-setting input, verify bit-exact identical output & 0 allocs!
        std::vector<float> run1_copy(out_ptr, out_ptr + M * D);

        auto repeat = [&] {
            g_tracked_alloc_count = 0;
            g_track_allocs = true;
            rc = kiri_session_run(sess);
            g_track_allocs = false;
            CHECK(rc == KIRI_OK, "repeated kiri_session_run failed");
            CHECK(v2_allocs_ok(sess, g_tracked_alloc_count), "repeated run had heap allocations");
            CHECK(std::memcmp(out_ptr, run1_copy.data(), M * D * sizeof(float)) == 0,
                  "repeated kiri_session_run output is not bit-exact identical!");
        };
        std::thread(repeat).join();  // Scratch must follow the session to a new thread.
        repeat();
    };

    // Mode 1: In-memory zero-copy
    {
        KiriSession* sess = v2_load_mem(
            reinterpret_cast<const uint8_t*>(graph_json.data()), graph_json.size(),
            weights_blob.data(), weights_blob.size(), 0
        );
        run_session_checks(sess, "in-memory");
        kiri_session_free(sess);
    }

    // Mode 2: Disk POSIX mmap
    {
        std::string g_path = "/tmp/kiri_test_graph_" + std::to_string(::getpid()) + ".json";
        std::string w_path = "/tmp/kiri_test_model_" + std::to_string(::getpid()) + ".safetensors";
        {
            std::ofstream og(g_path, std::ios::binary);
            og.write(graph_json.data(), static_cast<std::streamsize>(graph_json.size()));
            std::ofstream ow(w_path, std::ios::binary);
            ow.write(reinterpret_cast<const char*>(weights_blob.data()), static_cast<std::streamsize>(weights_blob.size()));
        }
        KiriSession* sess = v2_load(g_path.c_str(), w_path.c_str());
        std::remove(g_path.c_str());
        std::remove(w_path.c_str());
        run_session_checks(sess, "disk-mmap");
        kiri_session_free(sess);
    }

    std::printf("  PASS Test C!\n");
}

// =========================================================================
// Test D: Extended Core Ops Coverage (Embedding I8, RMSNorm, SharedBasis,
//         AffineBypassFFN, LICM, Conv1d depthwise, GLU, GELU, Softmax,
//         Transpose, Reshape, Concat, Slice, W4, W8)
// =========================================================================

static void test_extended_ops() {
    std::printf("[Test D] Extended core ops (embedding-i8, rms_norm, shared_basis, affine_bypass_ffn, licm, conv1d, glu, softmax, shape ops)...\n");
    Rng rng;

    // 1. embedding (I8 + scales) -> rms_norm -> shared_basis_linear(row) -> affine_bypass_ffn -> licm_linear -> gelu -> scale -> softmax
    const int V = 16, T = 4, D = 16, R = 6, H = 12;
    std::vector<int64_t> ids = {2, 7, 1, 15};
    std::vector<int8_t> emb_q(V * D);
    for (auto& q : emb_q) q = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 200u) - 100);
    std::vector<float> emb_sc(V);
    for (auto& s : emb_sc) s = rng.uniform(0.01f, 0.05f);

    std::vector<float> rms_w(D);
    for (auto& v : rms_w) v = rng.uniform(0.8f, 1.2f);

    std::vector<float> sb_v(R * D), sb_c(D * R), sb_b(D);
    for (auto& v : sb_v) v = rng.uniform(-0.3f, 0.3f);
    for (auto& v : sb_c) v = rng.uniform(-0.3f, 0.3f);
    for (auto& v : sb_b) v = rng.uniform(-0.1f, 0.1f);

    std::vector<float> bp_a(R * D), bp_b(D * R), bp_bias(D);
    std::vector<float> ffn_w1(H * D), ffn_w2(D * H);
    for (auto& v : bp_a) v = rng.uniform(-0.2f, 0.2f);
    for (auto& v : bp_b) v = rng.uniform(-0.2f, 0.2f);
    for (auto& v : bp_bias) v = rng.uniform(-0.1f, 0.1f);
    for (auto& v : ffn_w1) v = rng.uniform(-0.2f, 0.2f);
    for (auto& v : ffn_w2) v = rng.uniform(-0.2f, 0.2f);

    std::vector<float> licm_w(D * D), licm_b(D);
    for (auto& v : licm_w) v = rng.uniform(-0.2f, 0.2f);
    for (auto& v : licm_b) v = rng.uniform(-0.05f, 0.05f);

    // Depthwise conv1d: [1, D, T] -> [1, D, T] (K_w = 3, padding = 1, groups = D)
    std::vector<float> conv_w(D * 1 * 3), conv_b(D);
    for (auto& v : conv_w) v = rng.uniform(-0.3f, 0.3f);
    for (auto& v : conv_b) v = rng.uniform(-0.05f, 0.05f);

    std::vector<StTensorEntry> entries = {
        make_st_entry("emb.weight", "I8", {V, D}, emb_q),
        make_st_entry("emb.scales", "F32", {V}, emb_sc),
        make_st_entry("rms.weight", "F32", {D}, rms_w),
        make_st_entry("sb.V", "F32", {R, D}, sb_v),
        make_st_entry("sb.C", "F32", {D, R}, sb_c),
        make_st_entry("sb.bias", "F32", {D}, sb_b),
        make_st_entry("ffn.bypass_a", "F32", {R, D}, bp_a),
        make_st_entry("ffn.bypass_b", "F32", {D, R}, bp_b),
        make_st_entry("ffn.bypass_bias", "F32", {D}, bp_bias),
        make_st_entry("ffn.w1", "F32", {H, D}, ffn_w1),
        make_st_entry("ffn.w2", "F32", {D, H}, ffn_w2),
        make_st_entry("licm.weight", "F32", {D, D}, licm_w),
        make_st_entry("licm.bias", "F32", {D}, licm_b),
        make_st_entry("conv.weight", "F32", {D, 1, 3}, conv_w),
        make_st_entry("conv.bias", "F32", {D}, conv_b),
    };
    auto blob = serialize_safetensors(entries);

    const std::string gjson = R"({
      "format": "kiri_graph_ir",
      "version": 1,
      "name": "test_extended_ops",
      "inputs":  [{"id": 0, "name": "ids", "dtype": "i64", "shape": [1, 4]}],
      "outputs": [{"id": 13, "name": "probs", "dtype": "f32", "shape": [1, 4, 8]}],
      "tensors": [
        {"id": 0,  "name": "ids",   "dtype": "i64", "shape": [1, 4]},
        {"id": 1,  "name": "t_emb", "dtype": "f32", "shape": [1, 4, 16]},
        {"id": 2,  "name": "t_rms", "dtype": "f32", "shape": [1, 4, 16]},
        {"id": 3,  "name": "t_sb",  "dtype": "f32", "shape": [1, 4, 16]},
        {"id": 4,  "name": "t_ffn", "dtype": "f32", "shape": [1, 4, 16]},
        {"id": 5,  "name": "t_lcm", "dtype": "f32", "shape": [1, 4, 16]},
        {"id": 6,  "name": "t_tr1", "dtype": "f32", "shape": [1, 16, 4]},
        {"id": 7,  "name": "t_cnv", "dtype": "f32", "shape": [1, 16, 4]},
        {"id": 8,  "name": "t_tr2", "dtype": "f32", "shape": [1, 4, 16]},
        {"id": 9,  "name": "t_sl0", "dtype": "f32", "shape": [1, 4, 8]},
        {"id": 10, "name": "t_sl1", "dtype": "f32", "shape": [1, 4, 8]},
        {"id": 11, "name": "t_cat", "dtype": "f32", "shape": [1, 4, 16]},
        {"id": 12, "name": "t_glu", "dtype": "f32", "shape": [1, 4, 8]},
        {"id": 13, "name": "probs", "dtype": "f32", "shape": [1, 4, 8]}
      ],
      "ops": [
        {"op": "embedding", "inputs": [0], "outputs": [1], "weights": {"weight": "emb.weight", "scales": "emb.scales"}, "attrs": {}},
        {"op": "rms_norm", "inputs": [1], "outputs": [2], "weights": {"weight": "rms.weight"}, "attrs": {"eps": 1e-6}},
        {"op": "shared_basis_linear", "inputs": [2], "outputs": [3], "weights": {"basis": "sb.V", "coeff": "sb.C", "bias": "sb.bias"}, "attrs": {"mode": "row"}},
        {"op": "affine_bypass_ffn", "inputs": [3], "outputs": [4], "weights": {"bypass_a": "ffn.bypass_a", "bypass_b": "ffn.bypass_b", "bypass_bias": "ffn.bypass_bias", "w1": "ffn.w1", "w2": "ffn.w2"}, "attrs": {"activation": "gelu"}},
        {"op": "licm_linear", "inputs": [4], "outputs": [5], "weights": {"weight": "licm.weight", "bias": "licm.bias"}, "attrs": {}},
        {"op": "transpose", "inputs": [5], "outputs": [6], "weights": {}, "attrs": {"perm": [0, 2, 1]}},
        {"op": "conv1d", "inputs": [6], "outputs": [7], "weights": {"weight": "conv.weight", "bias": "conv.bias"}, "attrs": {"stride": 1, "padding": 1, "dilation": 1, "groups": 16}},
        {"op": "transpose", "inputs": [7], "outputs": [8], "weights": {}, "attrs": {"perm": [0, 2, 1]}},
        {"op": "slice", "inputs": [8], "outputs": [9], "weights": {}, "attrs": {"axis": 2, "start": 0, "end": 8}},
        {"op": "slice", "inputs": [8], "outputs": [10], "weights": {}, "attrs": {"axis": 2, "start": 8, "end": 16}},
        {"op": "concat", "inputs": [9, 10], "outputs": [11], "weights": {}, "attrs": {"axis": 2}},
        {"op": "glu", "inputs": [11], "outputs": [12], "weights": {}, "attrs": {}},
        {"op": "softmax", "inputs": [12], "outputs": [13], "weights": {}, "attrs": {"axis": -1}}
      ]
    })";

    KiriSession* sess = v2_load_mem(
        reinterpret_cast<const uint8_t*>(gjson.data()), gjson.size(),
        blob.data(), blob.size(), 1
    );
    CHECK(sess != nullptr, "extended ops session load failed");

    int64_t sh[2] = {1, 4};
    CHECK(v2_set_i64(sess, "ids", ids.data(), sh, 2) == KIRI_OK, "set_input_i64 failed");

    g_tracked_alloc_count = 0;
    g_track_allocs = true;
    int rc = kiri_session_run(sess);
    g_track_allocs = false;
    CHECK(rc == KIRI_OK, "extended ops run #1 failed");
    CHECK(v2_allocs_ok(sess, g_tracked_alloc_count), "extended ops run #1 allocated heap memory!");

    const float* probs = nullptr;
    int64_t osh[KIRI_MAX_RANK] = {};
    int ond = 0;
    CHECK(v2_get_f32(sess, "probs", &probs, osh, &ond) == KIRI_OK, "get_output failed");
    CHECK(ond == 3 && osh[0] == 1 && osh[1] == 4 && osh[2] == 8, "bad output shape");

    // Verify softmax probabilities sum to 1.0 per row
    for (int t = 0; t < T; ++t) {
        float sum = 0.0f;
        for (int j = 0; j < 8; ++j) {
            CHECK(probs[t * 8 + j] > 0.0f && probs[t * 8 + j] < 1.0f, "softmax out of (0,1)");
            sum += probs[t * 8 + j];
        }
        CHECK(std::fabs(sum - 1.0f) < 1e-5f, "softmax row does not sum to 1");
    }

    // Run #2 (hits LICM cache!) -> bit-exact match & 0 allocs
    std::vector<float> snap(probs, probs + T * 8);
    g_tracked_alloc_count = 0;
    g_track_allocs = true;
    rc = kiri_session_run(sess);
    g_track_allocs = false;
    CHECK(rc == KIRI_OK, "extended ops run #2 failed");
    CHECK(v2_allocs_ok(sess, g_tracked_alloc_count), "extended ops run #2 allocated heap memory!");
    CHECK(std::memcmp(probs, snap.data(), T * 8 * sizeof(float)) == 0, "LICM cached run #2 not bit-exact!");

    KiriSessionStats stats{};
    CHECK(kiri_session_stats(sess, &stats) == KIRI_OK, "arena_stats failed");
    std::printf(
        "  [extended] arena_bytes=%zu naive_bytes=%zu (%.1f%% saved) slots=%u/%u ops=%u run_allocs=%llu\n",
        stats.arena_bytes, stats.naive_bytes,
        100.0 * (1.0 - static_cast<double>(stats.arena_bytes) / static_cast<double>(stats.naive_bytes)),
        stats.num_slots, stats.num_tensors, stats.ops_after,
        static_cast<unsigned long long>(stats.run_alloc_count)
    );
    CHECK(stats.arena_bytes < stats.naive_bytes, "extended ops arena did not reuse memory");
    CHECK(stats.run_alloc_count == 0, "extended ops run_alloc_count != 0");

    kiri_session_free(sess);
    std::printf("  PASS Test D!\n");
}

// =========================================================================
// Test E: Large-M (M=200) E8 BLAS-3 Hybrid Path Accuracy (< 1e-4 vs Exact)
// =========================================================================

static void test_e8_blas3_hybrid_m200() {
    std::printf("[Test E] E8 BLAS-3 chunked-dequant hybrid accuracy at M=200 (k=2, 3, 4)...\n");
    Rng rng;
    const int M = 200, N = 320, K = 128; // N > 256 exercises multi-chunk (256 + 64)
    const int B = K / 8;
    const int group_blocks = 4;
    const int n_g = (B + group_blocks - 1) / group_blocks;

    std::vector<float> x(static_cast<size_t>(M) * K);
    std::vector<float> bias(N);
    for (auto& v : x) v = rng.uniform(-1.0f, 1.0f);
    for (auto& v : bias) v = rng.uniform(-0.25f, 0.25f);

    for (int k_lvl : {2, 3, 4}) {
        const int row_bytes = (B * (4 * k_lvl) + 7) / 8;
        std::vector<uint8_t> codes(static_cast<size_t>(N) * row_bytes);
        for (auto& c : codes) c = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        std::vector<float> scales(static_cast<size_t>(N) * n_g);
        for (auto& s : scales) s = rng.uniform(0.05f, 0.35f);

        std::vector<float> out_e8(static_cast<size_t>(M) * N, 0.0f);
        int rc = kiri_cpu_e8_linear(
            M, N, K, x.data(), KIRI_DTYPE_F32,
            codes.data(), scales.data(), KIRI_DTYPE_F32,
            bias.data(), KIRI_DTYPE_F32,
            out_e8.data(), k_lvl, group_blocks
        );
        CHECK(rc == 0, "kiri_cpu_e8_linear M=200 failed");

        std::vector<float> w_deq(static_cast<size_t>(N) * K, 0.0f);
        rc = kiri_cpu_e8_dequant_rows(
            codes.data(), scales.data(), KIRI_DTYPE_F32,
            w_deq.data(), 0, N, N, K, k_lvl, group_blocks
        );
        CHECK(rc == 0, "kiri_cpu_e8_dequant_rows M=200 failed");

        std::vector<float> out_ref(static_cast<size_t>(M) * N, 0.0f);
        ref_matmul_f32(x.data(), w_deq.data(), bias.data(), out_ref.data(), M, N, K);
        float diff = max_abs_diff(out_e8.data(), out_ref.data(), static_cast<size_t>(M) * N);
        std::printf("  [M=200 k=%d] max_abs_diff vs exact FP64-acc ref = %.3e\n", k_lvl, diff);
        CHECK(diff < 1e-4f, "E8 BLAS-3 hybrid M=200 accuracy exceeded 1e-4");
    }

    std::printf("  PASS Test E!\n");
}

// =========================================================================
// Reference Helpers for Real Transformer/Conformer Ops
// =========================================================================

static void ref_conv2d_nchw(
    const float* x, const float* w, const float* b, float* y,
    int B, int C_in, int H_in, int W_in,
    int C_out, int K_h, int K_w,
    int sh, int sw, int ph, int pw, int dh, int dw, int groups
) {
    int H_out = (H_in + 2 * ph - dh * (K_h - 1) - 1) / sh + 1;
    int W_out = (W_in + 2 * pw - dw * (K_w - 1) - 1) / sw + 1;
    int c_in_g = C_in / groups;
    int c_out_g = C_out / groups;
    for (int bi = 0; bi < B; ++bi) {
        for (int co = 0; co < C_out; ++co) {
            int g = co / c_out_g;
            int ci0 = g * c_in_g;
            for (int ho = 0; ho < H_out; ++ho) {
                for (int wo = 0; wo < W_out; ++wo) {
                    double acc = b ? b[co] : 0.0;
                    for (int ci = 0; ci < c_in_g; ++ci) {
                        for (int kh = 0; kh < K_h; ++kh) {
                            int hi = ho * sh - ph + kh * dh;
                            if (hi < 0 || hi >= H_in) continue;
                            for (int kw = 0; kw < K_w; ++kw) {
                                int wi = wo * sw - pw + kw * dw;
                                if (wi < 0 || wi >= W_in) continue;
                                double xv = x[((bi * C_in + (ci0 + ci)) * H_in + hi) * W_in + wi];
                                double wv = w[(((co * c_in_g + ci) * K_h) + kh) * K_w + kw];
                                acc += xv * wv;
                            }
                        }
                    }
                    y[((bi * C_out + co) * H_out + ho) * W_out + wo] = static_cast<float>(acc);
                }
            }
        }
    }
}

static void ref_rope_bhtd(
    const float* x, float* y, int B, int H, int T, int D,
    double theta, int64_t offset, bool interleaved
) {
    int half = D / 2;
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            for (int t = 0; t < T; ++t) {
                const float* xv = x + ((b * H + h) * T + t) * D;
                float* yv = y + ((b * H + h) * T + t) * D;
                for (int i = 0; i < half; ++i) {
                    double inv_freq = 1.0 / std::pow(theta, (2.0 * i) / static_cast<double>(D));
                    double ang = static_cast<double>(offset + t) * inv_freq;
                    float c = static_cast<float>(std::cos(ang));
                    float s = static_cast<float>(std::sin(ang));
                    if (!interleaved) {
                        float x0 = xv[i], x1 = xv[i + half];
                        yv[i]        = x0 * c - x1 * s;
                        yv[i + half] = x1 * c + x0 * s;
                    } else {
                        float x0 = xv[2 * i], x1 = xv[2 * i + 1];
                        yv[2 * i]     = x0 * c - x1 * s;
                        yv[2 * i + 1] = x0 * s + x1 * c;
                    }
                }
            }
        }
    }
}

static void ref_sdpa(
    const float* Q, const float* K, const float* V, float* O,
    int B, int H, int H_kv, int T_q, int T_kv, int D,
    float scale, bool causal
) {
    int gqa = H / H_kv;
    std::vector<float> sc(static_cast<size_t>(T_kv));
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            int hk = h / gqa;
            const float* qh = Q + (b * H + h) * T_q * D;
            const float* kh = K + (b * H_kv + hk) * T_kv * D;
            const float* vh = V + (b * H_kv + hk) * T_kv * D;
            float* oh = O + (b * H + h) * T_q * D;
            for (int tq = 0; tq < T_q; ++tq) {
                float mx = -1e30f;
                for (int tk = 0; tk < T_kv; ++tk) {
                    if (causal && tk > (T_kv - T_q + tq)) {
                        sc[tk] = -std::numeric_limits<float>::infinity();
                    } else {
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += qh[tq * D + d] * kh[tk * D + d];
                        sc[tk] = static_cast<float>(dot * scale);
                        if (sc[tk] > mx) mx = sc[tk];
                    }
                }
                double sum = 0.0;
                for (int tk = 0; tk < T_kv; ++tk) {
                    sc[tk] = (sc[tk] == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(sc[tk] - mx);
                    sum += sc[tk];
                }
                for (int tk = 0; tk < T_kv; ++tk) sc[tk] = static_cast<float>(sc[tk] / sum);
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int tk = 0; tk < T_kv; ++tk) acc += sc[tk] * vh[tk * D + d];
                    oh[tq * D + d] = static_cast<float>(acc);
                }
            }
        }
    }
}

static uint16_t host_f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp  = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 255) return static_cast<uint16_t>(sign | (mant ? 0x7E00u : 0x7C00u));
    int32_t ne = static_cast<int32_t>(exp) - 127 + 15;
    if (ne >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (ne <= 0) return static_cast<uint16_t>(sign);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(ne) << 10) | (mant >> 13));
}

static float host_f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = (exp == 0) ? sign : (sign | ((exp + 112) << 23) | (mant << 13));
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

// =========================================================================
// Test F + G: Real Multi-Head Transformer/Conformer Encoder Block,
//             Dynamic Sequence Length T (T = 4, 16, 48 on SAME Session),
//             Matmul/Conv2d/RoPE/SDPA(GQA)/Cast, AND FP16 Activation Arena!
// =========================================================================

static void test_transformer_conformer_dynamic_t_and_fp16() {
    std::printf("[Test F+G] Multi-head Conformer/Transformer block + Dynamic T (4, 16, 48) + FP16 Activation Arena...\n");

    Rng rng;
    // Architecture:
    //   Input x: [1, 1, T, 32] (max T=64)
    //   1. conv2d (1->4 ch, k=3x3, stride=(2,2), pad=(1,1)) -> [1, 4, T/2, 16]
    //   2. transpose [0, 2, 1, 3] -> [1, T/2, 4, 16]
    //   3. reshape -> [1, T/2, 64]  (D = 64, H = 4, H_kv = 2 GQA, D_head = 16, D_ff = 128)
    //   4. layer_norm -> t_ln1
    //   5. shared_fwht (block_size=64) -> t_rot1
    //   6. Q = e8_linear(64->64, k=4), K = e8_linear(64->32, k=4), V = e8_linear(64->32, k=4)
    //   7. reshape+transpose Q->[1,4,T/2,16], K->[1,2,T/2,16], V->[1,2,T/2,16]
    //   8. rope(Q) -> Qr, rope(K) -> Kr
    //   9. sdpa(Qr, Kr, V, causal=true) -> [1, 4, T/2, 16]
    //  10. transpose+reshape -> [1, T/2, 64]
    //  11. O = e8_linear(64->64, k=4, fwht_signs) -> t_attn_out
    //  12. residual_add(t_sub, t_attn_out) -> t_res1
    //  13. layer_norm -> t_ln2
    //  14. FFN up e8_linear(64->128, k=4) -> silu -> FFN down e8_linear(128->64, k=4)
    //  15. residual_add(t_res1, t_ffn_out) -> y [1, T/2, 64]

    const int T_max = 64;
    const int T_sub_max = T_max / 2; // 32
    const int C_conv = 4;
    const int D = 64;
    const int H = 4;
    const int H_kv = 2;
    const int Dh = 16;
    const int D_kv = H_kv * Dh; // 32
    const int D_ff = 128;
    const int blk = 64;

    auto make_e8 = [&](const std::string& pfx, int N_out, int K_in, int k_lvl, int gb,
                       std::vector<StTensorEntry>& st, std::vector<float>& out_w_deq, std::vector<float>& out_b) {
        int B = K_in / 8;
        int n_g = (B + gb - 1) / gb;
        int rb = (B * (4 * k_lvl) + 7) / 8;
        std::vector<uint8_t> codes(static_cast<size_t>(N_out) * rb);
        for (auto& c : codes) c = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        std::vector<float> scales(static_cast<size_t>(N_out) * n_g);
        for (auto& s : scales) s = rng.uniform(0.03f, 0.12f);
        out_b.resize(N_out);
        for (auto& v : out_b) v = rng.uniform(-0.05f, 0.05f);
        out_w_deq.resize(static_cast<size_t>(N_out) * K_in);
        kiri_cpu_e8_dequant_rows(codes.data(), scales.data(), KIRI_DTYPE_F32,
                                 out_w_deq.data(), 0, N_out, N_out, K_in, k_lvl, gb);
        st.push_back(make_st_entry(pfx + ".codes", "U8", {N_out, rb}, codes));
        st.push_back(make_st_entry(pfx + ".scales", "F32", {N_out, n_g}, scales));
        st.push_back(make_st_entry(pfx + ".bias", "F32", {N_out}, out_b));
    };

    std::vector<StTensorEntry> entries;
    std::vector<float> c2_w(C_conv * 1 * 3 * 3), c2_b(C_conv);
    for (auto& v : c2_w) v = rng.uniform(-0.25f, 0.25f);
    for (auto& v : c2_b) v = rng.uniform(-0.05f, 0.05f);
    entries.push_back(make_st_entry("conv2d.weight", "F32", {C_conv, 1, 3, 3}, c2_w));
    entries.push_back(make_st_entry("conv2d.bias", "F32", {C_conv}, c2_b));

    std::vector<float> ln1_w(D), ln1_b(D), ln2_w(D), ln2_b(D);
    for (auto& v : ln1_w) v = rng.uniform(0.8f, 1.2f);
    for (auto& v : ln1_b) v = rng.uniform(-0.05f, 0.05f);
    for (auto& v : ln2_w) v = rng.uniform(0.8f, 1.2f);
    for (auto& v : ln2_b) v = rng.uniform(-0.05f, 0.05f);
    entries.push_back(make_st_entry("ln1.weight", "F32", {D}, ln1_w));
    entries.push_back(make_st_entry("ln1.bias", "F32", {D}, ln1_b));
    entries.push_back(make_st_entry("ln2.weight", "F32", {D}, ln2_w));
    entries.push_back(make_st_entry("ln2.bias", "F32", {D}, ln2_b));

    std::vector<int8_t> signs_qkv(D), signs_o(D);
    for (auto& s : signs_qkv) s = (rng.next_u32() & 1u) ? 1 : -1;
    for (auto& s : signs_o)   s = (rng.next_u32() & 1u) ? 1 : -1;
    entries.push_back(make_st_entry("fwht_qkv.signs", "I8", {D}, signs_qkv));
    entries.push_back(make_st_entry("fwht_o.signs", "I8", {D}, signs_o));

    std::vector<float> wq, bq, wk, bk, wv, bv, wo, bo, wup, bup, wdn, bdn;
    make_e8("q", D, D, 4, 4, entries, wq, bq);
    make_e8("k", D_kv, D, 4, 4, entries, wk, bk);
    make_e8("v", D_kv, D, 4, 4, entries, wv, bv);
    make_e8("o", D, D, 4, 4, entries, wo, bo);
    make_e8("ff_up", D_ff, D, 4, 4, entries, wup, bup);
    make_e8("ff_dn", D, D_ff, 4, 4, entries, wdn, bdn);

    auto weights_blob = serialize_safetensors(entries);

    auto build_graph_json = [&](const char* dt) -> std::string {
        std::ostringstream os;
        os << R"({
          "format": "kiri_graph_ir",
          "version": 1,
          "name": "conformer_transformer_block",
          "max_dims": {"B": 1, "T": )" << T_max << R"(, "T_sub": )" << T_sub_max << R"(},
          "inputs":  [0],
          "outputs": [25],
          "tensors": [
            {"id": 0,  "name": "x",         "dtype": ")" << dt << R"(", "shape": [1, 1, 64, 32], "sym_shape": ["B", 1, "T", 32]},
            {"id": 1,  "name": "t_c2",      "dtype": ")" << dt << R"(", "shape": [1, 4, 32, 16], "sym_shape": ["B", 4, "T_sub", 16]},
            {"id": 2,  "name": "t_c2_tr",   "dtype": ")" << dt << R"(", "shape": [1, 32, 4, 16], "sym_shape": ["B", "T_sub", 4, 16]},
            {"id": 3,  "name": "t_sub",     "dtype": ")" << dt << R"(", "shape": [1, 32, 64],    "sym_shape": ["B", "T_sub", 64]},
            {"id": 4,  "name": "t_ln1",     "dtype": ")" << dt << R"(", "shape": [1, 32, 64],    "sym_shape": ["B", "T_sub", 64]},
            {"id": 5,  "name": "t_rot1",    "dtype": ")" << dt << R"(", "shape": [1, 32, 64],    "sym_shape": ["B", "T_sub", 64]},
            {"id": 6,  "name": "t_q_lin",   "dtype": ")" << dt << R"(", "shape": [1, 32, 64],    "sym_shape": ["B", "T_sub", 64]},
            {"id": 7,  "name": "t_k_lin",   "dtype": ")" << dt << R"(", "shape": [1, 32, 32],    "sym_shape": ["B", "T_sub", 32]},
            {"id": 8,  "name": "t_v_lin",   "dtype": ")" << dt << R"(", "shape": [1, 32, 32],    "sym_shape": ["B", "T_sub", 32]},
            {"id": 9,  "name": "t_q_4d",    "dtype": ")" << dt << R"(", "shape": [1, 32, 4, 16], "sym_shape": ["B", "T_sub", 4, 16]},
            {"id": 10, "name": "t_k_4d",    "dtype": ")" << dt << R"(", "shape": [1, 32, 2, 16], "sym_shape": ["B", "T_sub", 2, 16]},
            {"id": 11, "name": "t_v_4d",    "dtype": ")" << dt << R"(", "shape": [1, 32, 2, 16], "sym_shape": ["B", "T_sub", 2, 16]},
            {"id": 12, "name": "t_q_bhtd",  "dtype": ")" << dt << R"(", "shape": [1, 4, 32, 16], "sym_shape": ["B", 4, "T_sub", 16]},
            {"id": 13, "name": "t_k_bhtd",  "dtype": ")" << dt << R"(", "shape": [1, 2, 32, 16], "sym_shape": ["B", 2, "T_sub", 16]},
            {"id": 14, "name": "t_v_bhtd",  "dtype": ")" << dt << R"(", "shape": [1, 2, 32, 16], "sym_shape": ["B", 2, "T_sub", 16]},
            {"id": 15, "name": "t_q_rope",  "dtype": ")" << dt << R"(", "shape": [1, 4, 32, 16], "sym_shape": ["B", 4, "T_sub", 16]},
            {"id": 16, "name": "t_k_rope",  "dtype": ")" << dt << R"(", "shape": [1, 2, 32, 16], "sym_shape": ["B", 2, "T_sub", 16]},
            {"id": 17, "name": "t_sdpa",    "dtype": ")" << dt << R"(", "shape": [1, 4, 32, 16], "sym_shape": ["B", 4, "T_sub", 16]},
            {"id": 18, "name": "t_sdpa_tr", "dtype": ")" << dt << R"(", "shape": [1, 32, 4, 16], "sym_shape": ["B", "T_sub", 4, 16]},
            {"id": 19, "name": "t_sdpa_2d", "dtype": ")" << dt << R"(", "shape": [1, 32, 64],    "sym_shape": ["B", "T_sub", 64]},
            {"id": 20, "name": "t_attn_o",  "dtype": ")" << dt << R"(", "shape": [1, 32, 64],    "sym_shape": ["B", "T_sub", 64]},
            {"id": 21, "name": "t_res1",    "dtype": ")" << dt << R"(", "shape": [1, 32, 64],    "sym_shape": ["B", "T_sub", 64]},
            {"id": 22, "name": "t_ln2",     "dtype": ")" << dt << R"(", "shape": [1, 32, 64],    "sym_shape": ["B", "T_sub", 64]},
            {"id": 23, "name": "t_ff_up",   "dtype": ")" << dt << R"(", "shape": [1, 32, 128],   "sym_shape": ["B", "T_sub", 128]},
            {"id": 24, "name": "t_ff_act",  "dtype": ")" << dt << R"(", "shape": [1, 32, 128],   "sym_shape": ["B", "T_sub", 128]},
            {"id": 26, "name": "t_ff_dn",   "dtype": ")" << dt << R"(", "shape": [1, 32, 64],    "sym_shape": ["B", "T_sub", 64]},
            {"id": 25, "name": "y",         "dtype": ")" << dt << R"(", "shape": [1, 32, 64],    "sym_shape": ["B", "T_sub", 64]}
          ],
          "ops": [
            {"op": "conv2d", "inputs": [0], "outputs": [1], "weights": {"weight": "conv2d.weight", "bias": "conv2d.bias"}, "attrs": {"stride_h": 2, "stride_w": 2, "pad_h": 1, "pad_w": 1}},
            {"op": "transpose", "inputs": [1], "outputs": [2], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
            {"op": "reshape", "inputs": [2], "outputs": [3], "weights": {}, "attrs": {}},
            {"op": "layer_norm", "inputs": [3], "outputs": [4], "weights": {"weight": "ln1.weight", "bias": "ln1.bias"}, "attrs": {"eps": 1e-5}},
            {"op": "shared_fwht", "inputs": [4], "outputs": [5], "weights": {"fwht_signs": "fwht_qkv.signs"}, "attrs": {"block_size": 64}},
            {"op": "e8_linear", "inputs": [5], "outputs": [6], "weights": {"codes": "q.codes", "scales": "q.scales", "bias": "q.bias"}, "attrs": {"k_level": 4, "group_blocks": 4, "pre_rotated": true}},
            {"op": "e8_linear", "inputs": [5], "outputs": [7], "weights": {"codes": "k.codes", "scales": "k.scales", "bias": "k.bias"}, "attrs": {"k_level": 4, "group_blocks": 4, "pre_rotated": true}},
            {"op": "e8_linear", "inputs": [5], "outputs": [8], "weights": {"codes": "v.codes", "scales": "v.scales", "bias": "v.bias"}, "attrs": {"k_level": 4, "group_blocks": 4, "pre_rotated": true}},
            {"op": "reshape", "inputs": [6], "outputs": [9], "weights": {}, "attrs": {}},
            {"op": "reshape", "inputs": [7], "outputs": [10], "weights": {}, "attrs": {}},
            {"op": "reshape", "inputs": [8], "outputs": [11], "weights": {}, "attrs": {}},
            {"op": "transpose", "inputs": [9],  "outputs": [12], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
            {"op": "transpose", "inputs": [10], "outputs": [13], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
            {"op": "transpose", "inputs": [11], "outputs": [14], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
            {"op": "rope", "inputs": [12], "outputs": [15], "weights": {}, "attrs": {"layout": "bhtd", "theta": 10000.0, "offset": 0, "interleaved": false}},
            {"op": "rope", "inputs": [13], "outputs": [16], "weights": {}, "attrs": {"layout": "bhtd", "theta": 10000.0, "offset": 0, "interleaved": false}},
            {"op": "sdpa", "inputs": [15, 16, 14], "outputs": [17], "weights": {}, "attrs": {"causal": true}},
            {"op": "transpose", "inputs": [17], "outputs": [18], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
            {"op": "reshape", "inputs": [18], "outputs": [19], "weights": {}, "attrs": {}},
            {"op": "e8_linear", "inputs": [19], "outputs": [20], "weights": {"codes": "o.codes", "scales": "o.scales", "bias": "o.bias", "fwht_signs": "fwht_o.signs"}, "attrs": {"k_level": 4, "group_blocks": 4, "block_size": 64}},
            {"op": "residual_add", "inputs": [3, 20], "outputs": [21], "weights": {}, "attrs": {}},
            {"op": "layer_norm", "inputs": [21], "outputs": [22], "weights": {"weight": "ln2.weight", "bias": "ln2.bias"}, "attrs": {"eps": 1e-5}},
            {"op": "e8_linear", "inputs": [22], "outputs": [23], "weights": {"codes": "ff_up.codes", "scales": "ff_up.scales", "bias": "ff_up.bias"}, "attrs": {"k_level": 4, "group_blocks": 4}},
            {"op": "silu", "inputs": [23], "outputs": [24], "weights": {}, "attrs": {}},
            {"op": "e8_linear", "inputs": [24], "outputs": [26], "weights": {"codes": "ff_dn.codes", "scales": "ff_dn.scales", "bias": "ff_dn.bias"}, "attrs": {"k_level": 4, "group_blocks": 4}},
            {"op": "residual_add", "inputs": [21, 26], "outputs": [25], "weights": {}, "attrs": {}}
          ]
        })";
        return os.str();
    };

    const std::string gjson_f32 = build_graph_json("f32");
    const std::string gjson_f16 = build_graph_json("f16");

    KiriSession* sess_f32 = v2_load_mem(
        reinterpret_cast<const uint8_t*>(gjson_f32.data()), gjson_f32.size(),
        weights_blob.data(), weights_blob.size(), 0
    );
    CHECK(sess_f32 != nullptr, "Conformer/Transformer F32 session load failed");

    KiriSession* sess_f16 = v2_load_mem(
        reinterpret_cast<const uint8_t*>(gjson_f16.data()), gjson_f16.size(),
        weights_blob.data(), weights_blob.size(), 0
    );
    CHECK(sess_f16 != nullptr, "Conformer/Transformer F16 session load failed");

    KiriSessionStats st_f32{}, st_f16{};
    CHECK(kiri_session_stats(sess_f32, &st_f32) == KIRI_OK, "f32 stats failed");
    CHECK(kiri_session_stats(sess_f16, &st_f16) == KIRI_OK, "f16 stats failed");
    std::printf(
        "  [Arena] FP32=%zu B (naive=%zu B) | FP16=%zu B (naive=%zu B) | FP16/FP32=%.3fx\n",
        st_f32.arena_bytes, st_f32.naive_bytes,
        st_f16.arena_bytes, st_f16.naive_bytes,
        static_cast<double>(st_f16.arena_bytes) / static_cast<double>(st_f32.arena_bytes)
    );
    CHECK(st_f16.arena_bytes <= st_f32.arena_bytes / 2, "FP16 arena must be <= 50% of FP32 arena");

    // Exact FP32 reference forward for any runtime T
    auto compute_ref = [&](const std::vector<float>& x, int T) -> std::vector<float> {
        int Ts = (T + 2 - 3) / 2 + 1; // stride=2, pad=1, k=3 -> T/2 for even T
        std::vector<float> c2(C_conv * Ts * 16), sub(Ts * D), ln1(Ts * D), rot1(Ts * D);
        ref_conv2d_nchw(x.data(), c2_w.data(), c2_b.data(), c2.data(), 1, 1, T, 32, C_conv, 3, 3, 2, 2, 1, 1, 1, 1, 1);
        for (int t = 0; t < Ts; ++t)
            for (int c = 0; c < C_conv; ++c)
                for (int w = 0; w < 16; ++w)
                    sub[t * D + c * 16 + w] = c2[(c * Ts + t) * 16 + w];
        for (int t = 0; t < Ts; ++t) {
            double mean = 0.0;
            for (int d = 0; d < D; ++d) mean += sub[t * D + d];
            mean /= D;
            double var = 0.0;
            for (int d = 0; d < D; ++d) { double df = sub[t * D + d] - mean; var += df * df; }
            float inv = 1.0f / std::sqrt(static_cast<float>(var / D) + 1e-5f);
            for (int d = 0; d < D; ++d) ln1[t * D + d] = (sub[t * D + d] - static_cast<float>(mean)) * inv * ln1_w[d] + ln1_b[d];
        }
        ref_fwht_block(ln1.data(), signs_qkv.data(), rot1.data(), Ts, D, blk, false);

        std::vector<float> ql(Ts * D), kl(Ts * D_kv), vl(Ts * D_kv);
        ref_matmul_f32(rot1.data(), wq.data(), bq.data(), ql.data(), Ts, D, D);
        ref_matmul_f32(rot1.data(), wk.data(), bk.data(), kl.data(), Ts, D_kv, D);
        ref_matmul_f32(rot1.data(), wv.data(), bv.data(), vl.data(), Ts, D_kv, D);

        std::vector<float> q4(H * Ts * Dh), k4(H_kv * Ts * Dh), v4(H_kv * Ts * Dh);
        for (int t = 0; t < Ts; ++t) {
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < Dh; ++d) q4[(h * Ts + t) * Dh + d] = ql[t * D + h * Dh + d];
            for (int h = 0; h < H_kv; ++h)
                for (int d = 0; d < Dh; ++d) {
                    k4[(h * Ts + t) * Dh + d] = kl[t * D_kv + h * Dh + d];
                    v4[(h * Ts + t) * Dh + d] = vl[t * D_kv + h * Dh + d];
                }
        }
        std::vector<float> qr(H * Ts * Dh), kr(H_kv * Ts * Dh), sd(H * Ts * Dh);
        ref_rope_bhtd(q4.data(), qr.data(), 1, H, Ts, Dh, 10000.0, 0, false);
        ref_rope_bhtd(k4.data(), kr.data(), 1, H_kv, Ts, Dh, 10000.0, 0, false);
        ref_sdpa(qr.data(), kr.data(), v4.data(), sd.data(), 1, H, H_kv, Ts, Ts, Dh, 1.0f / std::sqrt(static_cast<float>(Dh)), true);

        std::vector<float> sd2(Ts * D), sd2_rot(Ts * D), ao(Ts * D), res1(Ts * D);
        for (int t = 0; t < Ts; ++t)
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < Dh; ++d) sd2[t * D + h * Dh + d] = sd[(h * Ts + t) * Dh + d];
        ref_fwht_block(sd2.data(), signs_o.data(), sd2_rot.data(), Ts, D, blk, false);
        ref_matmul_f32(sd2_rot.data(), wo.data(), bo.data(), ao.data(), Ts, D, D);
        for (size_t i = 0; i < res1.size(); ++i) res1[i] = sub[i] + ao[i];

        std::vector<float> ln2(Ts * D), fup(Ts * D_ff), fdn(Ts * D), out(Ts * D);
        for (int t = 0; t < Ts; ++t) {
            double mean = 0.0;
            for (int d = 0; d < D; ++d) mean += res1[t * D + d];
            mean /= D;
            double var = 0.0;
            for (int d = 0; d < D; ++d) { double df = res1[t * D + d] - mean; var += df * df; }
            float inv = 1.0f / std::sqrt(static_cast<float>(var / D) + 1e-5f);
            for (int d = 0; d < D; ++d) ln2[t * D + d] = (res1[t * D + d] - static_cast<float>(mean)) * inv * ln2_w[d] + ln2_b[d];
        }
        ref_matmul_f32(ln2.data(), wup.data(), bup.data(), fup.data(), Ts, D_ff, D);
        for (auto& v : fup) v = v / (1.0f + std::exp(-v));
        ref_matmul_f32(fup.data(), wdn.data(), bdn.data(), fdn.data(), Ts, D, D_ff);
        for (size_t i = 0; i < out.size(); ++i) out[i] = res1[i] + fdn[i];
        return out;
    };

    // Test Dynamic T = 4, 16, 48 on the SAME loaded sessions!
    for (int T : {4, 16, 48}) {
        const int Ts = T / 2;
        std::vector<float> x_f32(static_cast<size_t>(T) * 32);
        std::vector<uint16_t> x_f16(static_cast<size_t>(T) * 32);
        for (size_t i = 0; i < x_f32.size(); ++i) {
            x_f32[i] = rng.uniform(-1.0f, 1.0f);
            x_f16[i] = host_f32_to_f16(x_f32[i]);
        }
        std::vector<float> ref = compute_ref(x_f32, T);

        // 1. Run FP32 dynamic session with global operator new tracking
        int64_t in_sh[4] = {1, 1, T, 32};
        CHECK(v2_set_f32(sess_f32, "x", x_f32.data(), in_sh, 4) == KIRI_OK, "set_input_f32 dynamic T failed");
        g_tracked_alloc_count = 0;
        g_track_allocs = true;
        int rc = kiri_session_run(sess_f32);
        g_track_allocs = false;
        CHECK(rc == KIRI_OK, "run dynamic T FP32 failed");
        CHECK(v2_allocs_ok(sess_f32, g_tracked_alloc_count), "Dynamic T FP32 run allocated heap memory!");

        const float* out_f32 = nullptr;
        int64_t osh[KIRI_MAX_RANK] = {};
        int ond = 0;
        CHECK(v2_get_f32(sess_f32, "y", &out_f32, osh, &ond) == KIRI_OK, "get_output_f32 dynamic T failed");
        CHECK(ond == 3 && osh[0] == 1 && osh[1] == Ts && osh[2] == D, "dynamic T output shape mismatch");
        float diff_f32 = max_abs_diff(out_f32, ref.data(), static_cast<size_t>(Ts) * D);

        // 2. Run FP16 dynamic session with global operator new tracking
        CHECK(v2_set_f16(sess_f16, "x", x_f16.data(), in_sh, 4) == KIRI_OK, "set_input_f16 dynamic T failed");
        g_tracked_alloc_count = 0;
        g_track_allocs = true;
        rc = kiri_session_run(sess_f16);
        g_track_allocs = false;
        CHECK(rc == KIRI_OK, "run dynamic T FP16 failed");
        CHECK(v2_allocs_ok(sess_f16, g_tracked_alloc_count), "Dynamic T FP16 run allocated heap memory!");

        const uint16_t* out_f16 = nullptr;
        int64_t osh16[KIRI_MAX_RANK] = {};
        int ond16 = 0;
        CHECK(v2_get_f16(sess_f16, "y", &out_f16, osh16, &ond16) == KIRI_OK, "get_output_f16 dynamic T failed");
        CHECK(ond16 == 3 && osh16[0] == 1 && osh16[1] == Ts && osh16[2] == D, "dynamic T FP16 output shape mismatch");

        std::vector<float> out_f16_as_f32(static_cast<size_t>(Ts) * D);
        for (size_t i = 0; i < out_f16_as_f32.size(); ++i) out_f16_as_f32[i] = host_f16_to_f32(out_f16[i]);
        float diff_f16 = max_abs_diff(out_f16_as_f32.data(), ref.data(), static_cast<size_t>(Ts) * D);

        std::printf("  [T=%2d -> T_sub=%2d] FP32 max_diff=%.3e | FP16 max_diff=%.3e | allocs=0\n",
                    T, Ts, diff_f32, diff_f16);
        CHECK(diff_f32 < 1e-4f, "Dynamic T FP32 parity exceeded 1e-4");
        CHECK(diff_f16 < 5e-3f, "Dynamic T FP16 parity exceeded 5e-3");
    }

    // Verify out-of-bounds T > max_T is safely rejected
    {
        std::vector<float> dummy(static_cast<size_t>(T_max + 2) * 32, 0.0f);
        int64_t bad_sh[4] = {1, 1, T_max + 2, 32};
        CHECK(v2_set_f32(sess_f32, "x", dummy.data(), bad_sh, 4) == KIRI_ERR_SHAPE,
              "Expected KIRI_ERR_SHAPE for T > max_T");
    }

    kiri_session_free(sess_f32);
    kiri_session_free(sess_f16);

    // Also test batched matmul + cast (f32 -> f16 -> f32) + SDPA additive mask explicitly
    {
        std::vector<float> A(2 * 4 * 8), B(2 * 6 * 8), mask(4 * 4, 0.0f);
        for (auto& v : A) v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : B) v = rng.uniform(-1.0f, 1.0f);

        auto empty_st = serialize_safetensors({make_st_entry("dummy", "F32", {1}, std::vector<float>{0.0f})});
        const std::string mj = R"({
          "format": "kiri_graph_ir",
          "version": 1,
          "name": "matmul_cast_test",
          "inputs":  [0, 1],
          "outputs": [4],
          "tensors": [
            {"id": 0, "name": "a", "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 1, "name": "b", "dtype": "f32", "shape": [2, 6, 8]},
            {"id": 2, "name": "a16", "dtype": "f16", "shape": [2, 4, 8]},
            {"id": 3, "name": "c16", "dtype": "f16", "shape": [2, 4, 6]},
            {"id": 4, "name": "c32", "dtype": "f32", "shape": [2, 4, 6]}
          ],
          "ops": [
            {"op": "cast", "inputs": [0], "outputs": [2], "weights": {}, "attrs": {}},
            {"op": "matmul", "inputs": [2, 1], "outputs": [3], "weights": {}, "attrs": {"transpose_b": true, "scale": 0.25}},
            {"op": "cast", "inputs": [3], "outputs": [4], "weights": {}, "attrs": {}}
          ]
        })";
        KiriSession* ms = v2_load_mem(
            reinterpret_cast<const uint8_t*>(mj.data()), mj.size(),
            empty_st.data(), empty_st.size(), 0
        );
        CHECK(ms != nullptr, "matmul+cast session load failed");
        int64_t sa[3] = {2, 4, 8}, sb[3] = {2, 6, 8};
        CHECK(v2_set_f32(ms, "a", A.data(), sa, 3) == KIRI_OK, "set a");
        CHECK(v2_set_f32(ms, "b", B.data(), sb, 3) == KIRI_OK, "set b");
        g_tracked_alloc_count = 0;
        g_track_allocs = true;
        int rc = kiri_session_run(ms);
        g_track_allocs = false;
        CHECK(rc == KIRI_OK && v2_allocs_ok(ms, g_tracked_alloc_count), "matmul+cast run failed or allocated");

        const float* cptr = nullptr;
        int64_t cs[KIRI_MAX_RANK] = {};
        int cnd = 0;
        CHECK(v2_get_f32(ms, "c32", &cptr, cs, &cnd) == KIRI_OK, "get c32");
        CHECK(cnd == 3 && cs[0] == 2 && cs[1] == 4 && cs[2] == 6, "bad matmul shape");
        std::vector<float> cref(2 * 4 * 6);
        for (int bi = 0; bi < 2; ++bi) {
            ref_matmul_f32(A.data() + bi * 32, B.data() + bi * 48, nullptr, cref.data() + bi * 24, 4, 6, 8);
            for (int i = 0; i < 24; ++i) cref[bi * 24 + i] *= 0.25f;
        }
        float mdiff = max_abs_diff(cptr, cref.data(), 48);
        CHECK(mdiff < 2e-3f, "matmul+cast accuracy exceeded 2e-3");
        kiri_session_free(ms);
    }

    std::printf("  PASS Test F+G!\n");
}

// ============================================================================
// Test H: Universal Speech / TTS / Vision / Autoregressive LLM Ops (57-op Engine)
// ============================================================================

static void test_universal_speech_tts_vision_llm_ops() {
    std::printf("[Test H] Universal Speech/TTS/Vision/LLM Ops (stft/istft, rel_shift, BN/GN/ConvT1d/Pools/Math/Argmax, length_regulate, KV-cache)...\n");
    Rng rng(20260707);

    // ------------------------------------------------------------------------
    // H.1: stft(mode="complex") -> istft exact waveform reconstruction
    // ------------------------------------------------------------------------
    {
        const int B = 2, L = 1024, n_fft = 256, hop = 64, win = 256;
        const int n_bins = n_fft / 2 + 1;
        const int n_frames = L / hop + 1; // center=true -> 17 frames
        std::vector<float> wav(static_cast<size_t>(B) * L);
        for (int b = 0; b < B; ++b) {
            for (int i = 0; i < L; ++i) {
                float t = static_cast<float>(i) / 16000.0f;
                wav[static_cast<size_t>(b) * L + i] =
                    0.5f * std::sin(2.0f * 3.14159265358979323846f * (220.0f + b * 110.0f) * t)
                    + 0.3f * std::cos(2.0f * 3.14159265358979323846f * (660.0f + b * 50.0f) * t)
                    + 0.1f * rng.uniform(-1.0f, 1.0f);
            }
        }
        auto dummy_st = serialize_safetensors({make_st_entry("dummy", "F32", {1}, std::vector<float>{0.0f})});
        std::ostringstream os;
        os << R"({
          "format": "kiri_graph_ir",
          "version": 1,
          "name": "stft_istft_roundtrip",
          "inputs": [0],
          "outputs": [2, 3, 4],
          "tensors": [
            {"id": 0, "name": "wav", "dtype": "f32", "shape": [)" << B << ", " << L << R"(]},
            {"id": 1, "name": "spec", "dtype": "f32", "shape": [)" << B << ", 2, " << n_bins << ", " << n_frames << R"(]},
            {"id": 2, "name": "recon", "dtype": "f32", "shape": [)" << B << ", " << L << R"(]},
            {"id": 3, "name": "pwr", "dtype": "f32", "shape": [)" << B << ", " << n_bins << ", " << n_frames << R"(]},
            {"id": 4, "name": "mag", "dtype": "f32", "shape": [)" << B << ", " << n_bins << ", " << n_frames << R"(]}
          ],
          "ops": [
            {"op": "stft", "inputs": [0], "outputs": [1], "weights": {}, "attrs": {"n_fft": )" << n_fft << ", \"hop_length\": " << hop << ", \"win_length\": " << win << R"(, "center": true, "mode": "complex"}},
            {"op": "istft", "inputs": [1], "outputs": [2], "weights": {}, "attrs": {"n_fft": )" << n_fft << ", \"hop_length\": " << hop << ", \"win_length\": " << win << ", \"center\": true, \"length\": " << L << R"(}},
            {"op": "stft", "inputs": [0], "outputs": [3], "weights": {}, "attrs": {"n_fft": )" << n_fft << ", \"hop_length\": " << hop << ", \"win_length\": " << win << R"(, "center": true, "mode": "power"}},
            {"op": "stft", "inputs": [0], "outputs": [4], "weights": {}, "attrs": {"n_fft": )" << n_fft << ", \"hop_length\": " << hop << ", \"win_length\": " << win << R"(, "center": true, "mode": "mag"}}
          ]
        })";
        const std::string gjson = os.str();
        KiriSession* sess = v2_load_mem(
            reinterpret_cast<const uint8_t*>(gjson.data()), gjson.size(),
            dummy_st.data(), dummy_st.size(), 0
        );
        CHECK(sess != nullptr, "H.1 stft/istft session load failed");
        int64_t in_sh[2] = {B, L};
        CHECK(v2_set_f32(sess, "wav", wav.data(), in_sh, 2) == KIRI_OK, "H.1 set wav");
        g_tracked_alloc_count = 0;
        g_track_allocs = true;
        int rc = kiri_session_run(sess);
        g_track_allocs = false;
        CHECK(rc == KIRI_OK && v2_allocs_ok(sess, g_tracked_alloc_count), "H.1 stft->istft run failed or allocated");

        const float *recon = nullptr, *pwr = nullptr, *mag = nullptr;
        int64_t osh[KIRI_MAX_RANK] = {};
        int ond = 0;
        CHECK(v2_get_f32(sess, "recon", &recon, osh, &ond) == KIRI_OK, "H.1 get recon");
        CHECK(ond == 2 && osh[0] == B && osh[1] == L, "H.1 recon shape mismatch");
        float err = max_abs_diff(recon, wav.data(), static_cast<size_t>(B) * L);
        std::printf("  [H.1 stft->istft] B=%d L=%d n_fft=%d hop=%d max_err=%.3e | allocs=0\n", B, L, n_fft, hop, err);
        CHECK(err < 1e-4f, "H.1 stft->istft reconstruction error exceeded 1e-4");

        CHECK(v2_get_f32(sess, "pwr", &pwr, osh, &ond) == KIRI_OK, "H.1 get pwr");
        CHECK(v2_get_f32(sess, "mag", &mag, osh, &ond) == KIRI_OK, "H.1 get mag");
        float mag_err = 0.0f;
        for (size_t i = 0; i < static_cast<size_t>(B) * n_bins * n_frames; ++i) {
            mag_err = std::max(mag_err, std::fabs(mag[i] * mag[i] - pwr[i]));
        }
        CHECK(mag_err < 1e-3f, "H.1 mag^2 != power");
        kiri_session_free(sess);
    }

    // ------------------------------------------------------------------------
    // H.2: rel_shift exact parity vs PyTorch NeMo reference
    // ------------------------------------------------------------------------
    {
        const int B = 2, H = 3, T = 7, P = 2 * T - 1;
        std::vector<float> x(static_cast<size_t>(B) * H * T * P);
        for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(i + 1) * 0.125f;

        // Exact NeMo reference: pad(1,0) -> view(B,H,P+1,T) -> [:,:,1:,:] -> view(B,H,T,P) -> [:,:,:,:T]
        std::vector<float> ref(static_cast<size_t>(B) * H * T * T, 0.0f);
        for (int bh = 0; bh < B * H; ++bh) {
            std::vector<float> pad(static_cast<size_t>(T) * (P + 1), 0.0f);
            for (int r = 0; r < T; ++r)
                for (int c = 0; c < P; ++c)
                    pad[static_cast<size_t>(r) * (P + 1) + (c + 1)] = x[(static_cast<size_t>(bh) * T + r) * P + c];
            // Drop first T elements (row 0 of [P+1, T]), view remaining as [T, P], take first T cols
            for (int q = 0; q < T; ++q)
                for (int k = 0; k < T; ++k)
                    ref[(static_cast<size_t>(bh) * T + q) * T + k] = pad[static_cast<size_t>(T + q * P + k)];
        }

        auto dummy_st = serialize_safetensors({make_st_entry("dummy", "F32", {1}, std::vector<float>{0.0f})});
        std::ostringstream os;
        os << R"({
          "format": "kiri_graph_ir",
          "version": 1,
          "name": "rel_shift_test",
          "inputs": [0],
          "outputs": [1],
          "tensors": [
            {"id": 0, "name": "x", "dtype": "f32", "shape": [)" << B << ", " << H << ", " << T << ", " << P << R"(]},
            {"id": 1, "name": "y", "dtype": "f32", "shape": [)" << B << ", " << H << ", " << T << ", " << T << R"(]}
          ],
          "ops": [
            {"op": "rel_shift", "inputs": [0], "outputs": [1], "weights": {}, "attrs": {}}
          ]
        })";
        const std::string gjson = os.str();
        KiriSession* sess = v2_load_mem(
            reinterpret_cast<const uint8_t*>(gjson.data()), gjson.size(),
            dummy_st.data(), dummy_st.size(), 0
        );
        CHECK(sess != nullptr, "H.2 rel_shift session load failed");
        int64_t sh[4] = {B, H, T, P};
        CHECK(v2_set_f32(sess, "x", x.data(), sh, 4) == KIRI_OK, "H.2 set x");
        g_tracked_alloc_count = 0;
        g_track_allocs = true;
        int rc = kiri_session_run(sess);
        g_track_allocs = false;
        CHECK(rc == KIRI_OK && v2_allocs_ok(sess, g_tracked_alloc_count), "H.2 rel_shift run failed or allocated");

        const float* out = nullptr;
        int64_t osh[KIRI_MAX_RANK] = {};
        int ond = 0;
        CHECK(v2_get_f32(sess, "y", &out, osh, &ond) == KIRI_OK, "H.2 get y");
        CHECK(ond == 4 && osh[0] == B && osh[1] == H && osh[2] == T && osh[3] == T, "H.2 shape mismatch");
        float err = max_abs_diff(out, ref.data(), ref.size());
        std::printf("  [H.2 rel_shift] max_err=%.3e | allocs=0\n", err);
        CHECK(err == 0.0f, "H.2 rel_shift must be bit-exact (max_err == 0)");
        kiri_session_free(sess);
    }

    // ------------------------------------------------------------------------
    // H.3: batch_norm + group_norm + conv_transpose1d + avg/max_pool1d/2d +
    //      sub/div/neg/exp/log/sqrt/tanh/sigmoid/pow/where/gather +
    //      reduce_sum/reduce_mean + log_softmax + argmax (output_i64)
    // ------------------------------------------------------------------------
    {
        const int B = 2, C = 4, L = 8;
        std::vector<float> x(B * C * L), y_b(B * C * L), cond_v(B * C * L);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = rng.uniform(-1.5f, 1.5f);
            y_b[i] = rng.uniform(0.5f, 2.0f);
            cond_v[i] = (i % 3 == 0) ? 1.0f : 0.0f;
        }
        std::vector<float> bn_w(C), bn_b(C), bn_m(C), bn_v(C), gn_w(C), gn_b(C);
        for (int c = 0; c < C; ++c) {
            bn_w[c] = rng.uniform(0.5f, 1.5f);
            bn_b[c] = rng.uniform(-0.3f, 0.3f);
            bn_m[c] = rng.uniform(-0.5f, 0.5f);
            bn_v[c] = rng.uniform(0.2f, 2.0f);
            gn_w[c] = rng.uniform(0.5f, 1.5f);
            gn_b[c] = rng.uniform(-0.3f, 0.3f);
        }
        // conv_transpose1d: C_in=4, C_out=4, K=3, stride=2, pad=1, output_padding=1 -> L_out = (8-1)*2 - 2 + 2 + 1 + 1 = 16
        const int K_ct = 3, L_ct = 16;
        std::vector<float> ct_w(C * C * K_ct), ct_b(C);
        for (auto& v : ct_w) v = rng.uniform(-0.4f, 0.4f);
        for (auto& v : ct_b) v = rng.uniform(-0.2f, 0.2f);
        std::vector<int64_t> g_idx = {3, 0, 2, 1};

        auto weights_blob = serialize_safetensors({
            make_st_entry("bn.weight", "F32", {C}, bn_w),
            make_st_entry("bn.bias", "F32", {C}, bn_b),
            make_st_entry("bn.mean", "F32", {C}, bn_m),
            make_st_entry("bn.var", "F32", {C}, bn_v),
            make_st_entry("gn.weight", "F32", {C}, gn_w),
            make_st_entry("gn.bias", "F32", {C}, gn_b),
            make_st_entry("ct.weight", "F32", {C, C, K_ct}, ct_w),
            make_st_entry("ct.bias", "F32", {C}, ct_b),
        });

        const std::string gjson = R"({
          "format": "kiri_graph_ir",
          "version": 1,
          "name": "universal_ops_chain",
          "inputs": [0, 1, 2, 3],
          "outputs": [14, 15, 16, 17, 18],
          "tensors": [
            {"id": 0,  "name": "x",      "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 1,  "name": "y_b",    "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 2,  "name": "cond",   "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 3,  "name": "g_idx",  "dtype": "i64", "shape": [4]},
            {"id": 4,  "name": "t_bn",   "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 5,  "name": "t_gn",   "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 6,  "name": "t_sub",  "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 7,  "name": "t_div",  "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 8,  "name": "t_wh",   "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 9,  "name": "t_ct",   "dtype": "f32", "shape": [2, 4, 16]},
            {"id": 10, "name": "t_ap",   "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 11, "name": "t_mp",   "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 12, "name": "t_math", "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 13, "name": "t_gat",  "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 14, "name": "t_lsm",  "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 15, "name": "t_arg",  "dtype": "i64", "shape": [2, 4]},
            {"id": 16, "name": "t_rsum", "dtype": "f32", "shape": [2, 4]},
            {"id": 17, "name": "t_rmean","dtype": "f32", "shape": [2, 4, 1]},
            {"id": 18, "name": "t_p2d",  "dtype": "f32", "shape": [2, 4, 4, 1]}
          ],
          "ops": [
            {"op": "batch_norm", "inputs": [0], "outputs": [4], "weights": {"weight": "bn.weight", "bias": "bn.bias", "running_mean": "bn.mean", "running_var": "bn.var"}, "attrs": {"eps": 1e-5}},
            {"op": "group_norm", "inputs": [4], "outputs": [5], "weights": {"weight": "gn.weight", "bias": "gn.bias"}, "attrs": {"num_groups": 2, "eps": 1e-5}},
            {"op": "sub", "inputs": [5, 1], "outputs": [6], "weights": {}, "attrs": {}},
            {"op": "div", "inputs": [6, 1], "outputs": [7], "weights": {}, "attrs": {}},
            {"op": "where", "inputs": [2, 7, 5], "outputs": [8], "weights": {}, "attrs": {}},
            {"op": "conv_transpose1d", "inputs": [8], "outputs": [9], "weights": {"weight": "ct.weight", "bias": "ct.bias"}, "attrs": {"stride": 2, "padding": 1, "output_padding": 1}},
            {"op": "avg_pool1d", "inputs": [9], "outputs": [10], "weights": {}, "attrs": {"kernel_size": 2, "stride": 2}},
            {"op": "max_pool1d", "inputs": [9], "outputs": [11], "weights": {}, "attrs": {"kernel_size": 2, "stride": 2}},
            {"op": "add", "inputs": [10, 11], "outputs": [12], "weights": {}, "attrs": {}},
            {"op": "gather", "inputs": [12, 3], "outputs": [13], "weights": {}, "attrs": {"axis": 1}},
            {"op": "log_softmax", "inputs": [13], "outputs": [14], "weights": {}, "attrs": {"axis": -1}},
            {"op": "argmax", "inputs": [14], "outputs": [15], "weights": {}, "attrs": {"axis": -1}},
            {"op": "reduce_sum", "inputs": [13], "outputs": [16], "weights": {}, "attrs": {"axis": -1, "keepdim": false}},
            {"op": "reduce_mean", "inputs": [13], "outputs": [17], "weights": {}, "attrs": {"axis": -1, "keepdim": true}},
            {"op": "reshape", "inputs": [13], "outputs": [13], "weights": {}, "attrs": {}},
            {"op": "max_pool2d", "inputs": [14], "outputs": [18], "weights": {}, "attrs": {"kernel_size": [2, 2], "stride": [2, 2]}}
          ]
        })";
        // Fix up 4D reshape for max_pool2d properly with a separate 4D tensor id 19!
        const std::string gjson_clean = R"({
          "format": "kiri_graph_ir",
          "version": 1,
          "name": "universal_ops_chain",
          "inputs": [0, 1, 2, 3],
          "outputs": [14, 15, 16, 17, 20, 21],
          "tensors": [
            {"id": 0,  "name": "x",      "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 1,  "name": "y_b",    "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 2,  "name": "cond",   "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 3,  "name": "g_idx",  "dtype": "i64", "shape": [4]},
            {"id": 4,  "name": "t_bn",   "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 5,  "name": "t_gn",   "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 6,  "name": "t_sub",  "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 7,  "name": "t_div",  "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 8,  "name": "t_wh",   "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 9,  "name": "t_ct",   "dtype": "f32", "shape": [2, 4, 16]},
            {"id": 10, "name": "t_ap",   "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 11, "name": "t_mp",   "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 12, "name": "t_math", "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 13, "name": "t_gat",  "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 14, "name": "t_lsm",  "dtype": "f32", "shape": [2, 4, 8]},
            {"id": 15, "name": "t_arg",  "dtype": "i64", "shape": [2, 4]},
            {"id": 16, "name": "t_rsum", "dtype": "f32", "shape": [2, 4]},
            {"id": 17, "name": "t_rmean","dtype": "f32", "shape": [2, 4, 1]},
            {"id": 18, "name": "t_4d",   "dtype": "f32", "shape": [2, 4, 2, 4]},
            {"id": 19, "name": "t_mp2",  "dtype": "f32", "shape": [2, 4, 1, 2]},
            {"id": 20, "name": "t_ap2",  "dtype": "f32", "shape": [2, 4, 1, 2]},
            {"id": 21, "name": "t_elem", "dtype": "f32", "shape": [2, 4, 1, 2]}
          ],
          "ops": [
            {"op": "batch_norm", "inputs": [0], "outputs": [4], "weights": {"weight": "bn.weight", "bias": "bn.bias", "running_mean": "bn.mean", "running_var": "bn.var"}, "attrs": {"eps": 1e-5}},
            {"op": "group_norm", "inputs": [4], "outputs": [5], "weights": {"weight": "gn.weight", "bias": "gn.bias"}, "attrs": {"num_groups": 2, "eps": 1e-5}},
            {"op": "sub", "inputs": [5, 1], "outputs": [6], "weights": {}, "attrs": {}},
            {"op": "div", "inputs": [6, 1], "outputs": [7], "weights": {}, "attrs": {}},
            {"op": "where", "inputs": [2, 7, 5], "outputs": [8], "weights": {}, "attrs": {}},
            {"op": "conv_transpose1d", "inputs": [8], "outputs": [9], "weights": {"weight": "ct.weight", "bias": "ct.bias"}, "attrs": {"stride": 2, "padding": 1, "output_padding": 1}},
            {"op": "avg_pool1d", "inputs": [9], "outputs": [10], "weights": {}, "attrs": {"kernel_size": 2, "stride": 2}},
            {"op": "max_pool1d", "inputs": [9], "outputs": [11], "weights": {}, "attrs": {"kernel_size": 2, "stride": 2}},
            {"op": "add", "inputs": [10, 11], "outputs": [12], "weights": {}, "attrs": {}},
            {"op": "gather", "inputs": [12, 3], "outputs": [13], "weights": {}, "attrs": {"axis": 1}},
            {"op": "log_softmax", "inputs": [13], "outputs": [14], "weights": {}, "attrs": {"axis": -1}},
            {"op": "argmax", "inputs": [14], "outputs": [15], "weights": {}, "attrs": {"axis": -1}},
            {"op": "reduce_sum", "inputs": [13], "outputs": [16], "weights": {}, "attrs": {"axis": -1, "keepdim": false}},
            {"op": "reduce_mean", "inputs": [13], "outputs": [17], "weights": {}, "attrs": {"axis": -1, "keepdim": true}},
            {"op": "reshape", "inputs": [13], "outputs": [18], "weights": {}, "attrs": {"shape": [2, 4, 2, 4]}},
            {"op": "max_pool2d", "inputs": [18], "outputs": [19], "weights": {}, "attrs": {"kernel_size": [2, 2], "stride": [2, 2]}},
            {"op": "avg_pool2d", "inputs": [18], "outputs": [20], "weights": {}, "attrs": {"kernel_size": [2, 2], "stride": [2, 2]}},
            {"op": "tanh", "inputs": [19], "outputs": [21], "weights": {}, "attrs": {}}
          ]
        })";
        (void)gjson;

        KiriSession* sess = v2_load_mem(
            reinterpret_cast<const uint8_t*>(gjson_clean.data()), gjson_clean.size(),
            weights_blob.data(), weights_blob.size(), 0
        );
        CHECK(sess != nullptr, "H.3 universal ops chain load failed");
        int64_t sh3[3] = {B, C, L};
        int64_t sh1[1] = {4};
        CHECK(v2_set_f32(sess, "x", x.data(), sh3, 3) == KIRI_OK, "H.3 set x");
        CHECK(v2_set_f32(sess, "y_b", y_b.data(), sh3, 3) == KIRI_OK, "H.3 set y_b");
        CHECK(v2_set_f32(sess, "cond", cond_v.data(), sh3, 3) == KIRI_OK, "H.3 set cond");
        CHECK(v2_set_i64(sess, "g_idx", g_idx.data(), sh1, 1) == KIRI_OK, "H.3 set g_idx");

        g_tracked_alloc_count = 0;
        g_track_allocs = true;
        int rc = kiri_session_run(sess);
        g_track_allocs = false;
        CHECK(rc == KIRI_OK && v2_allocs_ok(sess, g_tracked_alloc_count), "H.3 universal ops run failed or allocated");

        // Compute exact FP32 reference
        std::vector<float> r_bn(B * C * L), r_gn(B * C * L), r_wh(B * C * L), r_ct(B * C * L_ct, 0.0f);
        for (int b = 0; b < B; ++b)
            for (int c = 0; c < C; ++c) {
                float sc = bn_w[c] / std::sqrt(bn_v[c] + 1e-5f);
                for (int l = 0; l < L; ++l) {
                    size_t idx = (b * C + c) * L + l;
                    r_bn[idx] = (x[idx] - bn_m[c]) * sc + bn_b[c];
                }
            }
        for (int b = 0; b < B; ++b)
            for (int g = 0; g < 2; ++g) {
                double sum = 0.0, var = 0.0;
                int gn = 2 * L;
                for (int c = g * 2; c < g * 2 + 2; ++c)
                    for (int l = 0; l < L; ++l) sum += r_bn[(b * C + c) * L + l];
                float mean = static_cast<float>(sum / gn);
                for (int c = g * 2; c < g * 2 + 2; ++c)
                    for (int l = 0; l < L; ++l) {
                        double d = r_bn[(b * C + c) * L + l] - mean;
                        var += d * d;
                    }
                float inv = 1.0f / std::sqrt(static_cast<float>(var / gn) + 1e-5f);
                for (int c = g * 2; c < g * 2 + 2; ++c)
                    for (int l = 0; l < L; ++l) {
                        size_t idx = (b * C + c) * L + l;
                        r_gn[idx] = (r_bn[idx] - mean) * inv * gn_w[c] + gn_b[c];
                    }
            }
        for (size_t i = 0; i < r_wh.size(); ++i) {
            float dv = (r_gn[i] - y_b[i]) / y_b[i];
            r_wh[i] = (cond_v[i] != 0.0f) ? dv : r_gn[i];
        }
        for (int b = 0; b < B; ++b)
            for (int co = 0; co < C; ++co) {
                for (int lo = 0; lo < L_ct; ++lo) r_ct[(b * C + co) * L_ct + lo] = ct_b[co];
                for (int ci = 0; ci < C; ++ci)
                    for (int li = 0; li < L; ++li)
                        for (int kw = 0; kw < K_ct; ++kw) {
                            int lo = li * 2 - 1 + kw;
                            if (lo >= 0 && lo < L_ct)
                                r_ct[(b * C + co) * L_ct + lo] += r_wh[(b * C + ci) * L + li] * ct_w[(ci * C + co) * K_ct + kw];
                        }
            }
        std::vector<float> r_add(B * C * L), r_gat(B * C * L), r_lsm(B * C * L), r_sum(B * C), r_mean(B * C);
        std::vector<int64_t> r_arg(B * C);
        for (int bc = 0; bc < B * C; ++bc)
            for (int l = 0; l < L; ++l) {
                float a = r_ct[bc * L_ct + 2 * l], b2 = r_ct[bc * L_ct + 2 * l + 1];
                r_add[bc * L + l] = 0.5f * (a + b2) + std::max(a, b2);
            }
        for (int b = 0; b < B; ++b)
            for (int c = 0; c < C; ++c)
                for (int l = 0; l < L; ++l)
                    r_gat[(b * C + c) * L + l] = r_add[(b * C + static_cast<int>(g_idx[c])) * L + l];
        for (int bc = 0; bc < B * C; ++bc) {
            float mx = -1e30f;
            double s = 0.0, sm = 0.0;
            int64_t bi = 0;
            for (int l = 0; l < L; ++l) {
                float v = r_gat[bc * L + l];
                sm += v;
                if (v > mx) { mx = v; bi = l; }
            }
            for (int l = 0; l < L; ++l) s += std::exp(static_cast<double>(r_gat[bc * L + l] - mx));
            float lse = static_cast<float>(static_cast<double>(mx) + std::log(s));
            for (int l = 0; l < L; ++l) r_lsm[bc * L + l] = r_gat[bc * L + l] - lse;
            r_arg[bc] = bi;
            r_sum[bc] = static_cast<float>(sm);
            r_mean[bc] = static_cast<float>(sm / L);
        }

        const float *o_lsm = nullptr, *o_rsum = nullptr, *o_rmean = nullptr;
        const int64_t *o_arg = nullptr;
        int64_t osh[KIRI_MAX_RANK] = {};
        int ond = 0;
        CHECK(v2_get_f32(sess, "t_lsm", &o_lsm, osh, &ond) == KIRI_OK, "H.3 get t_lsm");
        CHECK(v2_get_i64(sess, "t_arg", &o_arg, osh, &ond) == KIRI_OK, "H.3 get t_arg");
        CHECK(ond == 2 && osh[0] == B && osh[1] == C, "H.3 argmax shape mismatch");
        CHECK(v2_get_f32(sess, "t_rsum", &o_rsum, osh, &ond) == KIRI_OK, "H.3 get t_rsum");
        CHECK(v2_get_f32(sess, "t_rmean", &o_rmean, osh, &ond) == KIRI_OK, "H.3 get t_rmean");
        CHECK(ond == 3 && osh[0] == B && osh[1] == C && osh[2] == 1, "H.3 reduce_mean keepdim shape");

        float err_lsm = max_abs_diff(o_lsm, r_lsm.data(), r_lsm.size());
        float err_sum = max_abs_diff(o_rsum, r_sum.data(), r_sum.size());
        float err_mean = max_abs_diff(o_rmean, r_mean.data(), r_mean.size());
        for (size_t i = 0; i < r_arg.size(); ++i) CHECK(o_arg[i] == r_arg[i], "H.3 argmax mismatch");
        std::printf("  [H.3 BN+GN+ConvT1d+Pools+Gather+Where+LogSoftmax+Argmax] lsm_err=%.3e sum_err=%.3e mean_err=%.3e | allocs=0\n",
                    err_lsm, err_sum, err_mean);
        CHECK(err_lsm < 1e-5f && err_sum < 1e-5f && err_mean < 1e-5f, "H.3 parity exceeded 1e-5");
        kiri_session_free(sess);
    }

    // ------------------------------------------------------------------------
    // H.4: Unary math ops (neg, exp, log, sqrt, tanh, sigmoid, pow)
    // ------------------------------------------------------------------------
    {
        const int N = 16;
        std::vector<float> x(N);
        for (int i = 0; i < N; ++i) x[i] = 0.25f + 0.15f * i;
        auto dummy_st = serialize_safetensors({make_st_entry("dummy", "F32", {1}, std::vector<float>{0.0f})});
        const std::string gjson = R"({
          "format": "kiri_graph_ir",
          "version": 1,
          "name": "unary_math_chain",
          "inputs": [0],
          "outputs": [7],
          "tensors": [
            {"id": 0, "name": "x", "dtype": "f32", "shape": [16]},
            {"id": 1, "name": "a", "dtype": "f32", "shape": [16]},
            {"id": 2, "name": "b", "dtype": "f32", "shape": [16]},
            {"id": 3, "name": "c", "dtype": "f32", "shape": [16]},
            {"id": 4, "name": "d", "dtype": "f32", "shape": [16]},
            {"id": 5, "name": "e", "dtype": "f32", "shape": [16]},
            {"id": 6, "name": "f", "dtype": "f32", "shape": [16]},
            {"id": 7, "name": "y", "dtype": "f32", "shape": [16]}
          ],
          "ops": [
            {"op": "sqrt", "inputs": [0], "outputs": [1], "weights": {}, "attrs": {}},
            {"op": "exp", "inputs": [1], "outputs": [2], "weights": {}, "attrs": {}},
            {"op": "log", "inputs": [2], "outputs": [3], "weights": {}, "attrs": {}},
            {"op": "pow", "inputs": [3], "outputs": [4], "weights": {}, "attrs": {"exponent": 2.0}},
            {"op": "neg", "inputs": [4], "outputs": [5], "weights": {}, "attrs": {}},
            {"op": "tanh", "inputs": [5], "outputs": [6], "weights": {}, "attrs": {}},
            {"op": "sigmoid", "inputs": [6], "outputs": [7], "weights": {}, "attrs": {}}
          ]
        })";
        KiriSession* sess = v2_load_mem(
            reinterpret_cast<const uint8_t*>(gjson.data()), gjson.size(),
            dummy_st.data(), dummy_st.size(), 0
        );
        CHECK(sess != nullptr, "H.4 unary math session load failed");
        CHECK(v2_set_f32(sess, "x", x.data(), nullptr, 0) == KIRI_OK, "H.4 set x");
        g_tracked_alloc_count = 0;
        g_track_allocs = true;
        int rc = kiri_session_run(sess);
        g_track_allocs = false;
        CHECK(rc == KIRI_OK && v2_allocs_ok(sess, g_tracked_alloc_count), "H.4 unary math run failed or allocated");
        const float* y = nullptr;
        CHECK(v2_get_f32(sess, "y", &y, nullptr, nullptr) == KIRI_OK, "H.4 get y");
        std::vector<float> ref(N);
        for (int i = 0; i < N; ++i) {
            float v = std::log(std::exp(std::sqrt(x[i])));
            v = std::tanh(-(v * v));
            ref[i] = 1.0f / (1.0f + std::exp(-v));
        }
        float err = max_abs_diff(y, ref.data(), N);
        std::printf("  [H.4 unary math chain] max_err=%.3e | allocs=0\n", err);
        CHECK(err < 1e-6f, "H.4 unary math error exceeded 1e-6");
        kiri_session_free(sess);
    }

    // ------------------------------------------------------------------------
    // H.5: length_regulate (durations=[2, 0, 3, 1] -> dynamic T_out=6)
    // ------------------------------------------------------------------------
    {
        const int B = 1, T_in = 4, D = 8, max_T_out = 16;
        std::vector<float> hidden(T_in * D);
        for (int t = 0; t < T_in; ++t)
            for (int d = 0; d < D; ++d)
                hidden[t * D + d] = static_cast<float>((t + 1) * 10 + d);
        std::vector<int64_t> dur = {2, 0, 3, 1};
        auto dummy_st = serialize_safetensors({make_st_entry("dummy", "F32", {1}, std::vector<float>{0.0f})});

        const std::string gjson = R"({
          "format": "kiri_graph_ir",
          "version": 1,
          "name": "length_regulate_test",
          "inputs": [0, 1],
          "outputs": [3],
          "tensors": [
            {"id": 0, "name": "hidden", "dtype": "f32", "shape": [1, 4, 8]},
            {"id": 1, "name": "dur",    "dtype": "i64", "shape": [1, 4]},
            {"id": 2, "name": "exp",    "dtype": "f32", "shape": [1, 16, 8]},
            {"id": 3, "name": "scaled", "dtype": "f32", "shape": [1, 16, 8]}
          ],
          "ops": [
            {"op": "length_regulate", "inputs": [0, 1], "outputs": [2], "weights": {}, "attrs": {}},
            {"op": "scale", "inputs": [2], "outputs": [3], "weights": {}, "attrs": {"alpha": 2.0}}
          ]
        })";
        KiriSession* sess = v2_load_mem(
            reinterpret_cast<const uint8_t*>(gjson.data()), gjson.size(),
            dummy_st.data(), dummy_st.size(), 0
        );
        CHECK(sess != nullptr, "H.5 length_regulate load failed");
        int64_t sh_h[3] = {B, T_in, D}, sh_d[2] = {B, T_in};
        CHECK(v2_set_f32(sess, "hidden", hidden.data(), sh_h, 3) == KIRI_OK, "H.5 set hidden");
        CHECK(v2_set_i64(sess, "dur", dur.data(), sh_d, 2) == KIRI_OK, "H.5 set dur");
        g_tracked_alloc_count = 0;
        g_track_allocs = true;
        int rc = kiri_session_run(sess);
        g_track_allocs = false;
        CHECK(rc == KIRI_OK && v2_allocs_ok(sess, g_tracked_alloc_count), "H.5 length_regulate run failed or allocated");

        const float* out = nullptr;
        int64_t osh[KIRI_MAX_RANK] = {};
        int ond = 0;
        CHECK(v2_get_f32(sess, "scaled", &out, osh, &ond) == KIRI_OK, "H.5 get scaled");
        CHECK(ond == 3 && osh[0] == 1 && osh[1] == 6 && osh[2] == D, "H.5 expected dynamic shape [1, 6, 8]");
        const int expected_src[6] = {0, 0, 2, 2, 2, 3};
        float err = 0.0f;
        for (int t = 0; t < 6; ++t) {
            for (int d = 0; d < D; ++d) {
                float want = hidden[expected_src[t] * D + d] * 2.0f;
                err = std::max(err, std::fabs(out[t * D + d] - want));
            }
        }
        std::printf("  [H.5 length_regulate] durations=[2,0,3,1] -> T_out=%lld max_err=%.3e | allocs=0\n",
                    static_cast<long long>(osh[1]), err);
        CHECK(err == 0.0f, "H.5 length_regulate parity failed");
        (void)max_T_out;
        kiri_session_free(sess);
    }

    // ------------------------------------------------------------------------
    // H.6: Multi-step Autoregressive LLM KV-Cache (3 steps T=1 -> sdpa -> argmax)
    //      + exact match vs full T=3 causal attention + kiri_session_reset_state()
    // ------------------------------------------------------------------------
    {
        const int B = 1, H = 4, H_kv = 2, D = 16, max_len = 8, T_steps = 3;
        std::vector<float> Q_all(H * T_steps * D);
        std::vector<float> K_all(H_kv * T_steps * D);
        std::vector<float> V_all(H_kv * T_steps * D);
        for (auto& v : Q_all) v = rng.uniform(-0.8f, 0.8f);
        for (auto& v : K_all) v = rng.uniform(-0.8f, 0.8f);
        for (auto& v : V_all) v = rng.uniform(-0.8f, 0.8f);

        // Full T=3 causal reference SDPA
        std::vector<float> ref_sdpa_all(H * T_steps * D);
        ref_sdpa(
            Q_all.data(), K_all.data(), V_all.data(), ref_sdpa_all.data(),
            B, H, H_kv, T_steps, T_steps, D,
            1.0f / std::sqrt(static_cast<float>(D)), true
        );

        auto dummy_st = serialize_safetensors({make_st_entry("dummy", "F32", {1}, std::vector<float>{0.0f})});
        std::ostringstream os;
        os << R"({
          "format": "kiri_graph_ir",
          "version": 1,
          "name": "llm_kv_cache_decode",
          "inputs": [0, 1, 2],
          "outputs": [5, 6],
          "tensors": [
            {"id": 0, "name": "q",       "dtype": "f32", "shape": [1, )" << H << ", 1, " << D << R"(]},
            {"id": 1, "name": "k_new",   "dtype": "f32", "shape": [1, )" << H_kv << ", 1, " << D << R"(]},
            {"id": 2, "name": "v_new",   "dtype": "f32", "shape": [1, )" << H_kv << ", 1, " << D << R"(]},
            {"id": 3, "name": "k_cache", "dtype": "f32", "shape": [1, )" << H_kv << ", " << max_len << ", " << D << R"(]},
            {"id": 4, "name": "v_cache", "dtype": "f32", "shape": [1, )" << H_kv << ", " << max_len << ", " << D << R"(]},
            {"id": 5, "name": "attn",    "dtype": "f32", "shape": [1, )" << H << ", 1, " << D << R"(]},
            {"id": 6, "name": "top_tok", "dtype": "i64", "shape": [1, )" << H << R"(, 1]}
          ],
          "ops": [
            {"op": "kv_cache_update", "inputs": [1], "outputs": [3], "weights": {}, "attrs": {"slot": "layer0.k", "axis": 2, "max_len": )" << max_len << R"(, "ring": false}},
            {"op": "kv_cache_update", "inputs": [2], "outputs": [4], "weights": {}, "attrs": {"slot": "layer0.v", "axis": 2, "max_len": )" << max_len << R"(, "ring": false}},
            {"op": "sdpa", "inputs": [0, 3, 4], "outputs": [5], "weights": {}, "attrs": {"causal": true}},
            {"op": "argmax", "inputs": [5], "outputs": [6], "weights": {}, "attrs": {"axis": -1}}
          ]
        })";
        const std::string gjson = os.str();
        KiriSession* sess = v2_load_mem(
            reinterpret_cast<const uint8_t*>(gjson.data()), gjson.size(),
            dummy_st.data(), dummy_st.size(), 0
        );
        CHECK(sess != nullptr, "H.6 KV-cache session load failed");

        auto extract_step = [](const std::vector<float>& all, int heads, int T, int Dh, int t) {
            std::vector<float> out(static_cast<size_t>(heads) * Dh);
            for (int h = 0; h < heads; ++h)
                for (int d = 0; d < Dh; ++d)
                    out[static_cast<size_t>(h) * Dh + d] = all[(static_cast<size_t>(h) * T + t) * Dh + d];
            return out;
        };

        std::vector<float> step0_saved;
        std::vector<int64_t> step0_arg_saved;

        for (int t = 0; t < T_steps; ++t) {
            auto qt = extract_step(Q_all, H, T_steps, D, t);
            auto kt = extract_step(K_all, H_kv, T_steps, D, t);
            auto vt = extract_step(V_all, H_kv, T_steps, D, t);
            int64_t sq[4] = {1, H, 1, D}, skv[4] = {1, H_kv, 1, D};
            CHECK(v2_set_f32(sess, "q", qt.data(), sq, 4) == KIRI_OK, "H.6 set q");
            CHECK(v2_set_f32(sess, "k_new", kt.data(), skv, 4) == KIRI_OK, "H.6 set k");
            CHECK(v2_set_f32(sess, "v_new", vt.data(), skv, 4) == KIRI_OK, "H.6 set v");

            g_tracked_alloc_count = 0;
            g_track_allocs = true;
            int rc = kiri_session_run(sess);
            g_track_allocs = false;
            CHECK(rc == KIRI_OK && v2_allocs_ok(sess, g_tracked_alloc_count), "H.6 KV-cache step failed or allocated");

            const float* attn = nullptr;
            const int64_t* top_tok = nullptr;
            int64_t osh[KIRI_MAX_RANK] = {};
            int ond = 0;
            CHECK(v2_get_f32(sess, "attn", &attn, osh, &ond) == KIRI_OK, "H.6 get attn");
            CHECK(v2_get_i64(sess, "top_tok", &top_tok, osh, &ond) == KIRI_OK, "H.6 get top_tok");
            CHECK(ond == 3 && osh[0] == 1 && osh[1] == H && osh[2] == 1, "H.6 top_tok shape mismatch");

            auto ref_t = extract_step(ref_sdpa_all, H, T_steps, D, t);
            float err = max_abs_diff(attn, ref_t.data(), ref_t.size());
            std::printf("  [H.6 KV-Cache step %d/%d] vs full causal SDPA max_err=%.3e | allocs=0\n",
                        t + 1, T_steps, err);
            CHECK(err < 1e-5f, "H.6 KV-cache step error exceeded 1e-5");

            for (int h = 0; h < H; ++h) {
                int64_t best = 0;
                for (int d = 1; d < D; ++d) {
                    if (ref_t[h * D + d] > ref_t[h * D + best]) best = d;
                }
                CHECK(top_tok[h] == best, "H.6 argmax mismatch");
            }
            if (t == 0) {
                step0_saved.assign(attn, attn + H * D);
                step0_arg_saved.assign(top_tok, top_tok + H);
            }
        }

        // Reset state in O(1) and re-run step 0 -> bit-exact identical output!
        CHECK(kiri_session_reset_state(sess) == KIRI_OK, "H.6 reset_state failed");
        {
            auto q0 = extract_step(Q_all, H, T_steps, D, 0);
            auto k0 = extract_step(K_all, H_kv, T_steps, D, 0);
            auto v0 = extract_step(V_all, H_kv, T_steps, D, 0);
            int64_t sq[4] = {1, H, 1, D}, skv[4] = {1, H_kv, 1, D};
            CHECK(v2_set_f32(sess, "q", q0.data(), sq, 4) == KIRI_OK, "H.6 replay q0");
            CHECK(v2_set_f32(sess, "k_new", k0.data(), skv, 4) == KIRI_OK, "H.6 replay k0");
            CHECK(v2_set_f32(sess, "v_new", v0.data(), skv, 4) == KIRI_OK, "H.6 replay v0");
            g_tracked_alloc_count = 0;
            g_track_allocs = true;
            int rc = kiri_session_run(sess);
            g_track_allocs = false;
            CHECK(rc == KIRI_OK && v2_allocs_ok(sess, g_tracked_alloc_count), "H.6 replay run failed or allocated");

            const float* attn = nullptr;
            const int64_t* top_tok = nullptr;
            CHECK(v2_get_f32(sess, "attn", &attn, nullptr, nullptr) == KIRI_OK, "H.6 replay get attn");
            CHECK(v2_get_i64(sess, "top_tok", &top_tok, nullptr, nullptr) == KIRI_OK, "H.6 replay get top_tok");
            CHECK(std::memcmp(attn, step0_saved.data(), step0_saved.size() * sizeof(float)) == 0,
                  "H.6 reset_state replay attn must be bit-exact!");
            for (int h = 0; h < H; ++h) {
                CHECK(top_tok[h] == step0_arg_saved[h], "H.6 reset_state replay argmax mismatch!");
            }
            std::printf("  [H.6 reset_state()] replay bit-exact match verified! | allocs=0\n");
        }
        kiri_session_free(sess);
    }

    std::printf("  PASS Test H!\n");
}

static void test_pad_op_dynamic_and_modes() {
    std::printf("[Test I] Native pad op (dynamic T, constant/ND/reflect/replicate)...\n");

    // I.1: Dynamic last-axis constant pad with non-zero fill value
    {
        const char* ir_dyn = R"json({
          "format": "kiri_graph_ir",
          "version": 1,
          "name": "pad_dyn_const",
          "max_dims": { "T": 16, "T_pad": 21 },
          "tensors": [
            { "id": 0, "name": "x", "dtype": "f32", "shape": [1, 2, 16], "sym_shape": [1, 2, "T"] },
            { "id": 1, "name": "y", "dtype": "f32", "shape": [1, 2, 21], "sym_shape": [1, 2, "T_pad"] }
          ],
          "inputs": [0],
          "outputs": [1],
          "ops": [
            { "op": "pad", "inputs": [0], "outputs": [1], "weights": {}, "attrs": { "pads": [2, 3], "mode": "constant", "value": -1.5 } }
          ]
        })json";
        auto empty_st = serialize_safetensors({make_st_entry("dummy", "F32", {1}, std::vector<float>{0.0f})});
        KiriSession* sess = v2_load_mem(
            reinterpret_cast<const uint8_t*>(ir_dyn), std::strlen(ir_dyn),
            empty_st.data(), empty_st.size(), 0);
        CHECK(sess != nullptr, "I.1 session load failed");

        for (int T : {5, 9}) {
            std::vector<float> x(static_cast<size_t>(2 * T));
            for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(i + 1);
            int64_t ish[3] = {1, 2, T};
            CHECK(v2_set_f32(sess, "x", x.data(), ish, 3) == KIRI_OK, "I.1 set input");

            g_tracked_alloc_count = 0;
            g_track_allocs = true;
            int rc = kiri_session_run(sess);
            g_track_allocs = false;
            CHECK(rc == KIRI_OK && v2_allocs_ok(sess, g_tracked_alloc_count), "I.1 run failed or allocated");

            const float* y = nullptr;
            int64_t osh[KIRI_MAX_RANK] = {};
            int ond = 0;
            CHECK(v2_get_f32(sess, "y", &y, osh, &ond) == KIRI_OK, "I.1 get output");
            CHECK(ond == 3 && osh[0] == 1 && osh[1] == 2 && osh[2] == T + 5, "I.1 shape mismatch");
            for (int c = 0; c < 2; ++c) {
                for (int j = 0; j < T + 5; ++j) {
                    float expected = (j >= 2 && j < 2 + T) ? x[static_cast<size_t>(c * T + (j - 2))] : -1.5f;
                    CHECK(std::fabs(y[static_cast<size_t>(c * (T + 5) + j)] - expected) < 1e-6f, "I.1 value mismatch");
                }
            }
        }
        kiri_session_free(sess);
    }

    // I.2: Multi-axis ND pad + reflect + replicate
    {
        const char* ir_nd = R"json({
          "format": "kiri_graph_ir",
          "version": 1,
          "name": "pad_nd_modes",
          "tensors": [
            { "id": 0, "name": "x", "dtype": "f32", "shape": [1, 2, 3] },
            { "id": 1, "name": "y_nd", "dtype": "f32", "shape": [1, 4, 6] },
            { "id": 2, "name": "y_ref", "dtype": "f32", "shape": [1, 2, 6] },
            { "id": 3, "name": "y_rep", "dtype": "f32", "shape": [1, 2, 6] }
          ],
          "inputs": [0],
          "outputs": [1, 2, 3],
          "ops": [
            { "op": "pad", "inputs": [0], "outputs": [1], "weights": {}, "attrs": { "pads": [1, 2, 1, 1], "mode": "constant", "value": 9.0 } },
            { "op": "pad", "inputs": [0], "outputs": [2], "weights": {}, "attrs": { "pads": [1, 2], "mode": "reflect" } },
            { "op": "pad", "inputs": [0], "outputs": [3], "weights": {}, "attrs": { "pads": [1, 2], "mode": "replicate" } }
          ]
        })json";
        auto empty_st = serialize_safetensors({make_st_entry("dummy", "F32", {1}, std::vector<float>{0.0f})});
        KiriSession* sess = v2_load_mem(
            reinterpret_cast<const uint8_t*>(ir_nd), std::strlen(ir_nd),
            empty_st.data(), empty_st.size(), 0);
        CHECK(sess != nullptr, "I.2 session load failed");

        const float x[6] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
        int64_t ish[3] = {1, 2, 3};
        CHECK(v2_set_f32(sess, "x", x, ish, 3) == KIRI_OK, "I.2 set input");
        CHECK(kiri_session_run(sess) == KIRI_OK, "I.2 run");

        const float *y_nd = nullptr, *y_ref = nullptr, *y_rep = nullptr;
        CHECK(v2_get_f32(sess, "y_nd", &y_nd, nullptr, nullptr) == KIRI_OK, "I.2 get y_nd");
        CHECK(v2_get_f32(sess, "y_ref", &y_ref, nullptr, nullptr) == KIRI_OK, "I.2 get y_ref");
        CHECK(v2_get_f32(sess, "y_rep", &y_rep, nullptr, nullptr) == KIRI_OK, "I.2 get y_rep");

        const float ref_nd[24] = {
            9.f, 9.f, 9.f, 9.f, 9.f, 9.f,
            9.f, 1.f, 2.f, 3.f, 9.f, 9.f,
            9.f, 4.f, 5.f, 6.f, 9.f, 9.f,
            9.f, 9.f, 9.f, 9.f, 9.f, 9.f,
        };
        const float ref_reflect[12] = {
            2.f, 1.f, 2.f, 3.f, 2.f, 1.f,
            5.f, 4.f, 5.f, 6.f, 5.f, 4.f,
        };
        const float ref_rep[12] = {
            1.f, 1.f, 2.f, 3.f, 3.f, 3.f,
            4.f, 4.f, 5.f, 6.f, 6.f, 6.f,
        };
        CHECK(max_abs_diff(y_nd, ref_nd, 24) < 1e-6f, "I.2 ND constant pad mismatch");
        CHECK(max_abs_diff(y_ref, ref_reflect, 12) < 1e-6f, "I.2 reflect pad mismatch");
        CHECK(max_abs_diff(y_rep, ref_rep, 12) < 1e-6f, "I.2 replicate pad mismatch");
        kiri_session_free(sess);
    }

    std::printf("  PASS Test I!\n");
}

static void test_v2_hal_fusion_blas3_and_generate() {
    std::printf("[Test J] Runtime v2 HAL, Fusion (Res+RMS, SwiGLU, Horiz W4), BLAS-3 W4/W8...\n");
    CHECK((kiri_available_backends() & (1u << KIRI_BACKEND_CPU)) != 0u, "J.0 CPU backend must be available");

    // J.1: W4 & W8 dequant_rows + M>=16 BLAS-3 hybrid numerical parity
    {
        const int M = 24, N = 64, K = 64, gs = 32, ng = K / gs;
        const int Kp = K / 2;
        std::vector<float> x(static_cast<size_t>(M * K));
        std::vector<uint8_t> w4(static_cast<size_t>(N * Kp));
        std::vector<int8_t> w8(static_cast<size_t>(N * K));
        std::vector<float> sc(static_cast<size_t>(N * ng));
        std::vector<float> bias(static_cast<size_t>(N));
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.13f);
        for (size_t i = 0; i < w4.size(); ++i) w4[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
        for (size_t i = 0; i < w8.size(); ++i) w8[i] = static_cast<int8_t>((static_cast<int>((i * 29u) % 127u)) - 63);
        for (size_t i = 0; i < sc.size(); ++i) sc[i] = 0.02f + 0.01f * static_cast<float>(i % 7);
        for (size_t i = 0; i < bias.size(); ++i) bias[i] = 0.05f * std::cos(static_cast<float>(i));

        std::vector<float> y4(static_cast<size_t>(M * N), 0.f), y4_ref(static_cast<size_t>(M * N), 0.f);
        std::vector<float> y8(static_cast<size_t>(M * N), 0.f), y8_ref(static_cast<size_t>(M * N), 0.f);
        CHECK(kiri_cpu_w4_linear(M, N, K, x.data(), KIRI_DTYPE_F32, w4.data(), sc.data(), KIRI_DTYPE_F32,
                                 nullptr, -1, bias.data(), KIRI_DTYPE_F32, y4.data(), gs, 1) == 0, "J.1 w4_linear M=24");
        CHECK(kiri_cpu_w8_linear(M, N, K, x.data(), KIRI_DTYPE_F32, w8.data(), sc.data(), KIRI_DTYPE_F32,
                                 nullptr, -1, bias.data(), KIRI_DTYPE_F32, y8.data(), gs, 1) == 0, "J.1 w8_linear M=24");
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double a4 = bias[n], a8 = bias[n];
                for (int k = 0; k < K; ++k) {
                    const int gi = k / gs;
                    const float s = sc[static_cast<size_t>(n * ng + gi)];
                    const uint8_t byte = w4[static_cast<size_t>(n * Kp + (k >> 1))];
                    const int q4 = static_cast<int>((k & 1) ? (byte >> 4) : (byte & 0x0Fu)) - 8;
                    a4 += static_cast<double>(x[static_cast<size_t>(m * K + k)]) * (static_cast<double>(q4) * s);
                    a8 += static_cast<double>(x[static_cast<size_t>(m * K + k)]) * (static_cast<double>(w8[static_cast<size_t>(n * K + k)]) * s);
                }
                y4_ref[static_cast<size_t>(m * N + n)] = static_cast<float>(a4);
                y8_ref[static_cast<size_t>(m * N + n)] = static_cast<float>(a8);
            }
        }
        CHECK(max_abs_diff(y4.data(), y4_ref.data(), y4.size()) < 1e-4f, "J.1 W4 BLAS-3 mismatch");
        CHECK(max_abs_diff(y8.data(), y8_ref.data(), y8.size()) < 1e-4f, "J.1 W8 BLAS-3 mismatch");
    }

    // J.2: Load-time Fusion (Add+RMSNorm, Gate+Up horiz W4, SiLU*Mul) parity fused vs unfused
    {
        const int K = 32, N1 = 16, N2 = 24, gs = 32;
        const int Kp = K / 2;
        std::vector<uint8_t> wg(static_cast<size_t>(N1 * Kp)), wu(static_cast<size_t>(N2 * Kp));
        std::vector<float> sg(static_cast<size_t>(N1), 0.05f), su(static_cast<size_t>(N2), 0.04f);
        std::vector<float> rms_w(static_cast<size_t>(K), 1.0f);
        for (size_t i = 0; i < wg.size(); ++i) wg[i] = static_cast<uint8_t>((i * 19u + 3u) & 0xFFu);
        for (size_t i = 0; i < wu.size(); ++i) wu[i] = static_cast<uint8_t>((i * 23u + 7u) & 0xFFu);
        for (int i = 0; i < K; ++i) rms_w[static_cast<size_t>(i)] = 0.8f + 0.02f * static_cast<float>(i);

        auto st = serialize_safetensors({
            make_st_entry("rms.w", "F32", {K}, rms_w),
            make_st_entry("wg", "U8", {N1, Kp}, wg),
            make_st_entry("sg", "F32", {N1, 1}, sg),
            make_st_entry("wu", "U8", {N2, Kp}, wu),
            make_st_entry("su", "F32", {N2, 1}, su),
        });
        const char* ir = R"json({
          "format": "kiri_graph_ir",
          "version": 1,
          "name": "v2_fusion_test",
          "inputs": [0, 1],
          "outputs": [2, 8],
          "tensors": [
            {"id": 0, "name": "a", "dtype": "f32", "shape": [1, 1, 32]},
            {"id": 1, "name": "b", "dtype": "f32", "shape": [1, 1, 32]},
            {"id": 2, "name": "sum", "dtype": "f32", "shape": [1, 1, 32]},
            {"id": 3, "name": "norm", "dtype": "f32", "shape": [1, 1, 32]},
            {"id": 4, "name": "g", "dtype": "f32", "shape": [1, 1, 16]},
            {"id": 5, "name": "gs", "dtype": "f32", "shape": [1, 1, 16]},
            {"id": 6, "name": "u", "dtype": "f32", "shape": [1, 1, 16]},
            {"id": 7, "name": "sw", "dtype": "f32", "shape": [1, 1, 16]},
            {"id": 8, "name": "u2", "dtype": "f32", "shape": [1, 1, 24]}
          ],
          "ops": [
            {"op": "add", "inputs": [0, 1], "outputs": [2], "weights": {}},
            {"op": "rms_norm", "inputs": [2], "outputs": [3], "weights": {"weight": "rms.w"}, "attrs": {"eps": 1e-6}},
            {"op": "w4_linear", "inputs": [3], "outputs": [4], "weights": {"qweight": "wg", "scales": "sg"}, "attrs": {"group_size": 32, "symmetric": true}},
            {"op": "silu", "inputs": [4], "outputs": [5], "weights": {}},
            {"op": "w4_linear", "inputs": [3], "outputs": [8], "weights": {"qweight": "wu", "scales": "su"}, "attrs": {"group_size": 32, "symmetric": true}},
            {"op": "slice", "inputs": [8], "outputs": [6], "weights": {}, "attrs": {"axis": -1, "start": 0, "end": 16}},
            {"op": "mul", "inputs": [5, 6], "outputs": [7], "weights": {}}
          ]
        })json";

        KiriSessionOptions opts_off{}, opts_on{};
        kiri_session_options_default(&opts_off);
        opts_off.enable_fusion = 0;
        kiri_session_options_default(&opts_on);
        opts_on.enable_fusion = 1;
        opts_on.enable_repack = 1;

        KiriSession* s_off = v2_load_mem(
            reinterpret_cast<const uint8_t*>(ir), std::strlen(ir), st.data(), st.size(), 1, &opts_off);
        KiriSession* s_on = v2_load_mem(
            reinterpret_cast<const uint8_t*>(ir), std::strlen(ir), st.data(), st.size(), 1, &opts_on);
        CHECK(s_off != nullptr && s_on != nullptr, "J.2 session load_ex failed");

        KiriSessionStats fst{};
        CHECK(kiri_session_stats(s_on, &fst) == KIRI_OK, "J.2 fusion_stats");
        CHECK(fst.fused_residual_rms == 1 && fst.fused_horiz_linears == 1, "J.2 expected Res+RMS and horiz W4 fusion");
        CHECK(fst.ops_after < fst.ops_before, "J.2 expected fewer active ops after fusion");

        std::vector<float> a(static_cast<size_t>(K)), b(static_cast<size_t>(K));
        for (int i = 0; i < K; ++i) { a[static_cast<size_t>(i)] = std::sin(i * 0.3f); b[static_cast<size_t>(i)] = std::cos(i * 0.2f); }
        int64_t sh[3] = {1, 1, K};
        CHECK(v2_set_f32(s_off, "a", a.data(), sh, 3) == KIRI_OK, "J.2 off a");
        CHECK(v2_set_f32(s_off, "b", b.data(), sh, 3) == KIRI_OK, "J.2 off b");
        CHECK(v2_set_f32(s_on, "a", a.data(), sh, 3) == KIRI_OK, "J.2 on a");
        CHECK(v2_set_f32(s_on, "b", b.data(), sh, 3) == KIRI_OK, "J.2 on b");

        CHECK(kiri_session_run(s_off) == KIRI_OK, "J.2 run off");
        g_tracked_alloc_count = 0;
        g_track_allocs = true;
        int rc = kiri_session_run(s_on);
        g_track_allocs = false;
        CHECK(rc == KIRI_OK && v2_allocs_ok(s_on, g_tracked_alloc_count), "J.2 run on failed or allocated");

        const float *sum0 = nullptr, *sum1 = nullptr, *u0 = nullptr, *u1 = nullptr;
        CHECK(v2_get_f32(s_off, "sum", &sum0, nullptr, nullptr) == KIRI_OK, "J.2 sum0");
        CHECK(v2_get_f32(s_on, "sum", &sum1, nullptr, nullptr) == KIRI_OK, "J.2 sum1");
        CHECK(v2_get_f32(s_off, "u2", &u0, nullptr, nullptr) == KIRI_OK, "J.2 u0");
        CHECK(v2_get_f32(s_on, "u2", &u1, nullptr, nullptr) == KIRI_OK, "J.2 u1");
        CHECK(max_abs_diff(sum0, sum1, static_cast<size_t>(K)) < 1e-6f, "J.2 residual sum mismatch");
        CHECK(max_abs_diff(u0, u1, static_cast<size_t>(N2)) < 1e-5f, "J.2 fused horiz linear mismatch");

        kiri_session_free(s_off);
        kiri_session_free(s_on);
    }

    std::printf("  PASS Test J!\n");
}

static void test_metal_gpu_backend_parity() {
    std::printf("[Test K] Native Metal GPU Graph Executor parity (W4/W8/Horiz/Res+RMS/SwiGLU/RoPE/KV/GQA-SDPA)...\n");
    const uint32_t mask = kiri_available_backends();
    if ((mask & (1u << KIRI_BACKEND_METAL)) == 0u) {
        std::printf("  SKIP Test K (Metal backend unavailable in current environment; mask=0x%x)\n", mask);
        return;
    }
    std::printf("  Metal device: %s\n", kiri_backend_device_name(KIRI_BACKEND_METAL));

    const int V = 16, D = 32, H = 4, H_kv = 2, Dh = 8, D_kv = H_kv * Dh, D_ff = 64, gs = 32;
    const int Kp = D / 2, Kffp = D_ff / 2;
    std::vector<uint8_t> emb_w(static_cast<size_t>(V * Kp));
    std::vector<float> emb_s(static_cast<size_t>(V), 0.05f);
    std::vector<float> rms1(static_cast<size_t>(D)), rms2(static_cast<size_t>(D));
    std::vector<uint8_t> wq(static_cast<size_t>(D * Kp)), wk(static_cast<size_t>(D_kv * Kp)), wv(static_cast<size_t>(D_kv * Kp));
    std::vector<uint8_t> wo(static_cast<size_t>(D * Kp)), wg(static_cast<size_t>(D_ff * Kp)), wu(static_cast<size_t>(D_ff * Kp));
    std::vector<int8_t> wd(static_cast<size_t>(D * D_ff));
    std::vector<float> sq(static_cast<size_t>(D)), sk(static_cast<size_t>(D_kv)), sv(static_cast<size_t>(D_kv));
    std::vector<float> so(static_cast<size_t>(D)), sg(static_cast<size_t>(D_ff)), su(static_cast<size_t>(D_ff));
    std::vector<float> sd(static_cast<size_t>(D * (D_ff / gs)));

    for (size_t i = 0; i < emb_w.size(); ++i) emb_w[i] = static_cast<uint8_t>((i * 31u + 5u) & 0xFFu);
    for (int i = 0; i < D; ++i) { rms1[i] = 0.9f + 0.01f * i; rms2[i] = 1.1f - 0.01f * i; }
    for (size_t i = 0; i < wq.size(); ++i) wq[i] = static_cast<uint8_t>((i * 17u + 3u) & 0xFFu);
    for (size_t i = 0; i < wk.size(); ++i) wk[i] = static_cast<uint8_t>((i * 23u + 7u) & 0xFFu);
    for (size_t i = 0; i < wv.size(); ++i) wv[i] = static_cast<uint8_t>((i * 29u + 11u) & 0xFFu);
    for (size_t i = 0; i < wo.size(); ++i) wo[i] = static_cast<uint8_t>((i * 13u + 9u) & 0xFFu);
    for (size_t i = 0; i < wg.size(); ++i) wg[i] = static_cast<uint8_t>((i * 37u + 1u) & 0xFFu);
    for (size_t i = 0; i < wu.size(); ++i) wu[i] = static_cast<uint8_t>((i * 41u + 2u) & 0xFFu);
    for (size_t i = 0; i < wd.size(); ++i) wd[i] = static_cast<int8_t>((static_cast<int>((i * 19u) % 63u)) - 31);
    for (auto& v : sq) v = 0.04f;
    for (auto& v : sk) v = 0.03f;
    for (auto& v : sv) v = 0.05f;
    for (auto& v : so) v = 0.03f;
    for (auto& v : sg) v = 0.02f;
    for (auto& v : su) v = 0.025f;
    for (auto& v : sd) v = 0.008f;

    auto st = serialize_safetensors({
        make_st_entry("emb.q", "U8", {V, Kp}, emb_w),
        make_st_entry("emb.s", "F32", {V, 1}, emb_s),
        make_st_entry("rms1.w", "F32", {D}, rms1),
        make_st_entry("rms2.w", "F32", {D}, rms2),
        make_st_entry("wq.q", "U8", {D, Kp}, wq), make_st_entry("wq.s", "F32", {D, 1}, sq),
        make_st_entry("wk.q", "U8", {D_kv, Kp}, wk), make_st_entry("wk.s", "F32", {D_kv, 1}, sk),
        make_st_entry("wv.q", "U8", {D_kv, Kp}, wv), make_st_entry("wv.s", "F32", {D_kv, 1}, sv),
        make_st_entry("wo.q", "U8", {D, Kp}, wo), make_st_entry("wo.s", "F32", {D, 1}, so),
        make_st_entry("wg.q", "U8", {D_ff, Kp}, wg), make_st_entry("wg.s", "F32", {D_ff, 1}, sg),
        make_st_entry("wu.q", "U8", {D_ff, Kp}, wu), make_st_entry("wu.s", "F32", {D_ff, 1}, su),
        make_st_entry("wd.q", "I8", {D, D_ff}, wd), make_st_entry("wd.s", "F32", {D, D_ff / gs}, sd),
    });

    const char* ir = R"json({
      "format": "kiri_graph_ir",
      "version": 1,
      "name": "metal_llm_step",
      "inputs": [0, 1],
      "outputs": [23],
      "tensors": [
        {"id": 0,  "name": "input_ids", "dtype": "i64", "shape": [1, 1]},
        {"id": 1,  "name": "pos_offset","dtype": "i64", "shape": [1]},
        {"id": 2,  "name": "h0",  "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 3,  "name": "n0",  "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 4,  "name": "q0",  "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 5,  "name": "q1",  "dtype": "f32", "shape": [1, 1, 4, 8]},
        {"id": 6,  "name": "k0",  "dtype": "f32", "shape": [1, 1, 16]},
        {"id": 7,  "name": "k1",  "dtype": "f32", "shape": [1, 1, 2, 8]},
        {"id": 8,  "name": "v0",  "dtype": "f32", "shape": [1, 1, 16]},
        {"id": 9,  "name": "v1",  "dtype": "f32", "shape": [1, 1, 2, 8]},
        {"id": 10, "name": "q2",  "dtype": "f32", "shape": [1, 4, 1, 8]},
        {"id": 11, "name": "k2",  "dtype": "f32", "shape": [1, 2, 1, 8]},
        {"id": 12, "name": "v2",  "dtype": "f32", "shape": [1, 2, 1, 8]},
        {"id": 13, "name": "qr",  "dtype": "f32", "shape": [1, 4, 1, 8]},
        {"id": 14, "name": "kr",  "dtype": "f32", "shape": [1, 2, 1, 8]},
        {"id": 15, "name": "kc",  "dtype": "f32", "shape": [1, 2, 16, 8], "sym_shape": [1, 2, "T_kv", 8]},
        {"id": 16, "name": "vc",  "dtype": "f32", "shape": [1, 2, 16, 8], "sym_shape": [1, 2, "T_kv", 8]},
        {"id": 17, "name": "ao",  "dtype": "f32", "shape": [1, 4, 1, 8]},
        {"id": 18, "name": "ao1", "dtype": "f32", "shape": [1, 1, 4, 8]},
        {"id": 19, "name": "ao2", "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 20, "name": "op",  "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 21, "name": "r1",  "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 22, "name": "n1",  "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 23, "name": "out", "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 24, "name": "g0",  "dtype": "f32", "shape": [1, 1, 64]},
        {"id": 25, "name": "g1",  "dtype": "f32", "shape": [1, 1, 64]},
        {"id": 26, "name": "u0",  "dtype": "f32", "shape": [1, 1, 64]},
        {"id": 27, "name": "sw",  "dtype": "f32", "shape": [1, 1, 64]},
        {"id": 28, "name": "dn",  "dtype": "f32", "shape": [1, 1, 32]}
      ],
      "ops": [
        {"op": "embedding", "inputs": [0], "outputs": [2], "weights": {"qweight": "emb.q", "scales": "emb.s"}, "attrs": {"vocab_size": 16, "dim": 32, "group_size": 32}},
        {"op": "rms_norm",  "inputs": [2], "outputs": [3], "weights": {"weight": "rms1.w"}, "attrs": {"eps": 1e-6}},
        {"op": "w4_linear", "inputs": [3], "outputs": [4], "weights": {"qweight": "wq.q", "scales": "wq.s"}, "attrs": {"group_size": 32, "symmetric": true}},
        {"op": "reshape",   "inputs": [4], "outputs": [5], "weights": {}},
        {"op": "w4_linear", "inputs": [3], "outputs": [6], "weights": {"qweight": "wk.q", "scales": "wk.s"}, "attrs": {"group_size": 32, "symmetric": true}},
        {"op": "reshape",   "inputs": [6], "outputs": [7], "weights": {}},
        {"op": "w4_linear", "inputs": [3], "outputs": [8], "weights": {"qweight": "wv.q", "scales": "wv.s"}, "attrs": {"group_size": 32, "symmetric": true}},
        {"op": "reshape",   "inputs": [8], "outputs": [9], "weights": {}},
        {"op": "transpose", "inputs": [5], "outputs": [10], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
        {"op": "transpose", "inputs": [7], "outputs": [11], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
        {"op": "transpose", "inputs": [9], "outputs": [12], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
        {"op": "rope",      "inputs": [10, 1], "outputs": [13], "weights": {}, "attrs": {"layout": "bhtd", "theta": 10000.0, "offset": 0, "interleaved": false}},
        {"op": "rope",      "inputs": [11, 1], "outputs": [14], "weights": {}, "attrs": {"layout": "bhtd", "theta": 10000.0, "offset": 0, "interleaved": false}},
        {"op": "kv_cache_update", "inputs": [14], "outputs": [15], "weights": {}, "attrs": {"axis": 2, "max_len": 16, "slot": "k0"}},
        {"op": "kv_cache_update", "inputs": [12], "outputs": [16], "weights": {}, "attrs": {"axis": 2, "max_len": 16, "slot": "v0"}},
        {"op": "sdpa",      "inputs": [13, 15, 16], "outputs": [17], "weights": {}, "attrs": {"causal": true}},
        {"op": "transpose", "inputs": [17], "outputs": [18], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
        {"op": "reshape",   "inputs": [18], "outputs": [19], "weights": {}},
        {"op": "w4_linear", "inputs": [19], "outputs": [20], "weights": {"qweight": "wo.q", "scales": "wo.s"}, "attrs": {"group_size": 32, "symmetric": true}},
        {"op": "add",       "inputs": [2, 20], "outputs": [21], "weights": {}},
        {"op": "rms_norm",  "inputs": [21], "outputs": [22], "weights": {"weight": "rms2.w"}, "attrs": {"eps": 1e-6}},
        {"op": "w4_linear", "inputs": [22], "outputs": [24], "weights": {"qweight": "wg.q", "scales": "wg.s"}, "attrs": {"group_size": 32, "symmetric": true}},
        {"op": "silu",      "inputs": [24], "outputs": [25], "weights": {}},
        {"op": "w4_linear", "inputs": [22], "outputs": [26], "weights": {"qweight": "wu.q", "scales": "wu.s"}, "attrs": {"group_size": 32, "symmetric": true}},
        {"op": "mul",       "inputs": [25, 26], "outputs": [27], "weights": {}},
        {"op": "w8_linear", "inputs": [27], "outputs": [28], "weights": {"qweight": "wd.q", "scales": "wd.s"}, "attrs": {"group_size": 32, "symmetric": true}},
        {"op": "add",       "inputs": [21, 28], "outputs": [23], "weights": {}}
      ]
    })json";

    KiriSessionOptions o_cpu{}, o_mtl{};
    kiri_session_options_default(&o_cpu);
    o_cpu.backend = KIRI_BACKEND_CPU;
    kiri_session_options_default(&o_mtl);
    o_mtl.backend = KIRI_BACKEND_METAL;

    KiriSession* s_cpu = v2_load_mem(
        reinterpret_cast<const uint8_t*>(ir), std::strlen(ir), st.data(), st.size(), 1, &o_cpu);
    KiriSession* s_mtl = v2_load_mem(
        reinterpret_cast<const uint8_t*>(ir), std::strlen(ir), st.data(), st.size(), 1, &o_mtl);
    CHECK(s_cpu != nullptr && s_mtl != nullptr, "Test K load failed");
    CHECK(kiri_session_backend(s_cpu) == KIRI_BACKEND_CPU, "Test K expected CPU backend");
    CHECK(kiri_session_backend(s_mtl) == KIRI_BACKEND_METAL, "Test K expected METAL backend");

    KiriSessionStats fs{};
    CHECK(kiri_session_stats(s_mtl, &fs) == KIRI_OK, "Test K fusion_stats");
    CHECK(fs.fused_residual_rms == 1 && fs.fused_swiglu == 1 && fs.fused_horiz_linears >= 3,
          "Test K expected Res+RMS, SwiGLU, and horiz W4 QKV+GateUp fusion");

    std::vector<float> step0_ref(static_cast<size_t>(D));
    for (int step = 0; step < 5; ++step) {
        int64_t tok = (step * 3 + 1) % V;
        int64_t pos = step;
        int64_t tsh[2] = {1, 1}, psh[1] = {1};
        CHECK(v2_set_i64(s_cpu, "input_ids", &tok, tsh, 2) == KIRI_OK, "Test K cpu tok");
        CHECK(v2_set_i64(s_cpu, "pos_offset", &pos, psh, 1) == KIRI_OK, "Test K cpu pos");
        CHECK(v2_set_i64(s_mtl, "input_ids", &tok, tsh, 2) == KIRI_OK, "Test K mtl tok");
        CHECK(v2_set_i64(s_mtl, "pos_offset", &pos, psh, 1) == KIRI_OK, "Test K mtl pos");
        CHECK(kiri_session_run(s_cpu) == KIRI_OK, "Test K cpu run");
        CHECK(kiri_session_run(s_mtl) == KIRI_OK, "Test K mtl run");

        const float *yc = nullptr, *ym = nullptr;
        CHECK(v2_get_f32(s_cpu, "out", &yc, nullptr, nullptr) == KIRI_OK, "Test K cpu out");
        CHECK(v2_get_f32(s_mtl, "out", &ym, nullptr, nullptr) == KIRI_OK, "Test K mtl out");
        float d = max_abs_diff(yc, ym, static_cast<size_t>(D));
        std::printf("  [step %d] max_abs_diff(CPU vs Metal) = %.3e\n", step, d);
        CHECK(d < 1e-4f, "Test K CPU vs Metal mismatch");
        if (step == 0) step0_ref.assign(ym, ym + D);
    }

    // Verify reset_state() replay matches step 0 exactly
    CHECK(kiri_session_reset_state(s_mtl) == KIRI_OK, "Test K reset_state");
    int64_t tok0 = 1, pos0 = 0, tsh[2] = {1, 1}, psh[1] = {1};
    CHECK(v2_set_i64(s_mtl, "input_ids", &tok0, tsh, 2) == KIRI_OK, "Test K replay tok");
    CHECK(v2_set_i64(s_mtl, "pos_offset", &pos0, psh, 1) == KIRI_OK, "Test K replay pos");
    CHECK(kiri_session_run(s_mtl) == KIRI_OK, "Test K replay run");
    const float* ym0 = nullptr;
    CHECK(v2_get_f32(s_mtl, "out", &ym0, nullptr, nullptr) == KIRI_OK, "Test K replay out");
    CHECK(max_abs_diff(ym0, step0_ref.data(), static_cast<size_t>(D)) < 1e-6f, "Test K replay mismatch");

    KiriSessionStats st_mtl{};
    CHECK(kiri_session_stats(s_mtl, &st_mtl) == KIRI_OK, "Test K final stats");
    std::printf("  [Metal dispatch] gpu_ops=%u cpu_fallback_ops=%u repacked=%zu B run_allocs=%llu\n",
                st_mtl.gpu_ops_dispatched, st_mtl.cpu_fallback_ops, st_mtl.repacked_bytes,
                static_cast<unsigned long long>(st_mtl.run_alloc_count));
    CHECK(st_mtl.run_alloc_count == 0 && st_mtl.cpu_fallback_ops == 0 && st_mtl.gpu_ops_dispatched > 0,
          "Test K expected 100% GPU dispatch with zero fallback and zero run allocs");

    kiri_session_free(s_cpu);
    kiri_session_free(s_mtl);
    std::printf("  PASS Test K!\n");
}

static void test_cuda_gpu_backend_parity() {
    std::printf("[Test L] Native CUDA GPU Graph Executor parity (W4/W8/Horiz/Res+RMS/SwiGLU/RoPE/KV/GQA-SDPA/Graph/Generate)...\n");
    const uint32_t mask = kiri_available_backends();
    if ((mask & (1u << KIRI_BACKEND_CUDA)) == 0u) {
        std::printf("  SKIP Test L (CUDA backend unavailable in current environment; mask=0x%x)\n", mask);
        return;
    }
    std::printf("  CUDA device: %s\n", kiri_backend_device_name(KIRI_BACKEND_CUDA));

    const int V = 16, D = 32, H = 4, H_kv = 2, Dh = 8, D_kv = H_kv * Dh, D_ff = 64, gs = 32;
    const int Kp = D / 2;
    std::vector<uint8_t> emb_w(static_cast<size_t>(V * Kp));
    std::vector<float> emb_s(static_cast<size_t>(V), 0.05f);
    std::vector<float> rms1(static_cast<size_t>(D)), rms2(static_cast<size_t>(D));
    std::vector<uint8_t> wq(static_cast<size_t>(D * Kp)), wk(static_cast<size_t>(D_kv * Kp)), wv(static_cast<size_t>(D_kv * Kp));
    std::vector<uint8_t> wo(static_cast<size_t>(D * Kp)), wg(static_cast<size_t>(D_ff * Kp)), wu(static_cast<size_t>(D_ff * Kp));
    std::vector<int8_t> wd(static_cast<size_t>(D * D_ff));
    std::vector<uint8_t> wlm(static_cast<size_t>(V * Kp));
    std::vector<float> sq(static_cast<size_t>(D)), sk(static_cast<size_t>(D_kv)), sv(static_cast<size_t>(D_kv));
    std::vector<float> so(static_cast<size_t>(D)), sg(static_cast<size_t>(D_ff)), su(static_cast<size_t>(D_ff));
    std::vector<float> sd(static_cast<size_t>(D * (D_ff / gs))), slm(static_cast<size_t>(V));

    for (size_t i = 0; i < emb_w.size(); ++i) emb_w[i] = static_cast<uint8_t>((i * 31u + 5u) & 0xFFu);
    for (int i = 0; i < D; ++i) { rms1[i] = 0.9f + 0.01f * i; rms2[i] = 1.1f - 0.01f * i; }
    for (size_t i = 0; i < wq.size(); ++i) wq[i] = static_cast<uint8_t>((i * 17u + 3u) & 0xFFu);
    for (size_t i = 0; i < wk.size(); ++i) wk[i] = static_cast<uint8_t>((i * 23u + 7u) & 0xFFu);
    for (size_t i = 0; i < wv.size(); ++i) wv[i] = static_cast<uint8_t>((i * 29u + 11u) & 0xFFu);
    for (size_t i = 0; i < wo.size(); ++i) wo[i] = static_cast<uint8_t>((i * 13u + 9u) & 0xFFu);
    for (size_t i = 0; i < wg.size(); ++i) wg[i] = static_cast<uint8_t>((i * 37u + 1u) & 0xFFu);
    for (size_t i = 0; i < wu.size(); ++i) wu[i] = static_cast<uint8_t>((i * 41u + 2u) & 0xFFu);
    for (size_t i = 0; i < wd.size(); ++i) wd[i] = static_cast<int8_t>((static_cast<int>((i * 19u) % 63u)) - 31);
    for (size_t i = 0; i < wlm.size(); ++i) wlm[i] = static_cast<uint8_t>((i * 43u + 7u) & 0xFFu);
    for (auto& v : sq) v = 0.04f;
    for (auto& v : sk) v = 0.03f;
    for (auto& v : sv) v = 0.05f;
    for (auto& v : so) v = 0.03f;
    for (auto& v : sg) v = 0.02f;
    for (auto& v : su) v = 0.025f;
    for (auto& v : sd) v = 0.008f;
    for (auto& v : slm) v = 0.06f;

    auto st = serialize_safetensors({
        make_st_entry("emb.q", "U8", {V, Kp}, emb_w),
        make_st_entry("emb.s", "F32", {V, 1}, emb_s),
        make_st_entry("rms1.w", "F32", {D}, rms1),
        make_st_entry("rms2.w", "F32", {D}, rms2),
        make_st_entry("wq.q", "U8", {D, Kp}, wq), make_st_entry("wq.s", "F32", {D, 1}, sq),
        make_st_entry("wk.q", "U8", {D_kv, Kp}, wk), make_st_entry("wk.s", "F32", {D_kv, 1}, sk),
        make_st_entry("wv.q", "U8", {D_kv, Kp}, wv), make_st_entry("wv.s", "F32", {D_kv, 1}, sv),
        make_st_entry("wo.q", "U8", {D, Kp}, wo), make_st_entry("wo.s", "F32", {D, 1}, so),
        make_st_entry("wg.q", "U8", {D_ff, Kp}, wg), make_st_entry("wg.s", "F32", {D_ff, 1}, sg),
        make_st_entry("wu.q", "U8", {D_ff, Kp}, wu), make_st_entry("wu.s", "F32", {D_ff, 1}, su),
        make_st_entry("wd.q", "I8", {D, D_ff}, wd), make_st_entry("wd.s", "F32", {D, D_ff / gs}, sd),
        make_st_entry("wlm.q", "U8", {V, Kp}, wlm), make_st_entry("wlm.s", "F32", {V, 1}, slm),
    });

    const char* ir = R"json({
      "format": "kiri_graph_ir",
      "version": 1,
      "name": "cuda_llm_step",
      "inputs": [0, 1],
      "outputs": [29],
      "tensors": [
        {"id": 0,  "name": "input_ids", "dtype": "i64", "shape": [1, 1]},
        {"id": 1,  "name": "pos_offset","dtype": "i64", "shape": [1]},
        {"id": 2,  "name": "h0",  "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 3,  "name": "n0",  "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 4,  "name": "q0",  "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 5,  "name": "q1",  "dtype": "f32", "shape": [1, 1, 4, 8]},
        {"id": 6,  "name": "k0",  "dtype": "f32", "shape": [1, 1, 16]},
        {"id": 7,  "name": "k1",  "dtype": "f32", "shape": [1, 1, 2, 8]},
        {"id": 8,  "name": "v0",  "dtype": "f32", "shape": [1, 1, 16]},
        {"id": 9,  "name": "v1",  "dtype": "f32", "shape": [1, 1, 2, 8]},
        {"id": 10, "name": "q2",  "dtype": "f32", "shape": [1, 4, 1, 8]},
        {"id": 11, "name": "k2",  "dtype": "f32", "shape": [1, 2, 1, 8]},
        {"id": 12, "name": "v2",  "dtype": "f32", "shape": [1, 2, 1, 8]},
        {"id": 13, "name": "qr",  "dtype": "f32", "shape": [1, 4, 1, 8]},
        {"id": 14, "name": "kr",  "dtype": "f32", "shape": [1, 2, 1, 8]},
        {"id": 15, "name": "kc",  "dtype": "f32", "shape": [1, 2, 16, 8], "sym_shape": [1, 2, "T_kv", 8]},
        {"id": 16, "name": "vc",  "dtype": "f32", "shape": [1, 2, 16, 8], "sym_shape": [1, 2, "T_kv", 8]},
        {"id": 17, "name": "ao",  "dtype": "f32", "shape": [1, 4, 1, 8]},
        {"id": 18, "name": "ao1", "dtype": "f32", "shape": [1, 1, 4, 8]},
        {"id": 19, "name": "ao2", "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 20, "name": "op",  "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 21, "name": "r1",  "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 22, "name": "n1",  "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 23, "name": "out", "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 24, "name": "g0",  "dtype": "f32", "shape": [1, 1, 64]},
        {"id": 25, "name": "g1",  "dtype": "f32", "shape": [1, 1, 64]},
        {"id": 26, "name": "u0",  "dtype": "f32", "shape": [1, 1, 64]},
        {"id": 27, "name": "sw",  "dtype": "f32", "shape": [1, 1, 64]},
        {"id": 28, "name": "dn",  "dtype": "f32", "shape": [1, 1, 32]},
        {"id": 29, "name": "logits", "dtype": "f32", "shape": [1, 1, 16]}
      ],
      "ops": [
        {"op": "embedding", "inputs": [0], "outputs": [2], "weights": {"qweight": "emb.q", "scales": "emb.s"}, "attrs": {"vocab_size": 16, "dim": 32, "group_size": 32}},
        {"op": "rms_norm",  "inputs": [2], "outputs": [3], "weights": {"weight": "rms1.w"}, "attrs": {"eps": 1e-6}},
        {"op": "w4_linear", "inputs": [3], "outputs": [4], "weights": {"qweight": "wq.q", "scales": "wq.s"}, "attrs": {"group_size": 32, "symmetric": true}},
        {"op": "reshape",   "inputs": [4], "outputs": [5], "weights": {}},
        {"op": "w4_linear", "inputs": [3], "outputs": [6], "weights": {"qweight": "wk.q", "scales": "wk.s"}, "attrs": {"group_size": 32, "symmetric": true}},
        {"op": "reshape",   "inputs": [6], "outputs": [7], "weights": {}},
        {"op": "w4_linear", "inputs": [3], "outputs": [8], "weights": {"qweight": "wv.q", "scales": "wv.s"}, "attrs": {"group_size": 32, "symmetric": true}},
        {"op": "reshape",   "inputs": [8], "outputs": [9], "weights": {}},
        {"op": "transpose", "inputs": [5], "outputs": [10], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
        {"op": "transpose", "inputs": [7], "outputs": [11], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
        {"op": "transpose", "inputs": [9], "outputs": [12], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
        {"op": "rope",      "inputs": [10, 1], "outputs": [13], "weights": {}, "attrs": {"layout": "bhtd", "theta": 10000.0, "offset": 0, "interleaved": false}},
        {"op": "rope",      "inputs": [11, 1], "outputs": [14], "weights": {}, "attrs": {"layout": "bhtd", "theta": 10000.0, "offset": 0, "interleaved": false}},
        {"op": "kv_cache_update", "inputs": [14], "outputs": [15], "weights": {}, "attrs": {"axis": 2, "max_len": 16, "slot": "k0"}},
        {"op": "kv_cache_update", "inputs": [12], "outputs": [16], "weights": {}, "attrs": {"axis": 2, "max_len": 16, "slot": "v0"}},
        {"op": "sdpa",      "inputs": [13, 15, 16], "outputs": [17], "weights": {}, "attrs": {"causal": true}},
        {"op": "transpose", "inputs": [17], "outputs": [18], "weights": {}, "attrs": {"perm": [0, 2, 1, 3]}},
        {"op": "reshape",   "inputs": [18], "outputs": [19], "weights": {}},
        {"op": "w4_linear", "inputs": [19], "outputs": [20], "weights": {"qweight": "wo.q", "scales": "wo.s"}, "attrs": {"group_size": 32, "symmetric": true}},
        {"op": "add",       "inputs": [2, 20], "outputs": [21], "weights": {}},
        {"op": "rms_norm",  "inputs": [21], "outputs": [22], "weights": {"weight": "rms2.w"}, "attrs": {"eps": 1e-6}},
        {"op": "w4_linear", "inputs": [22], "outputs": [24], "weights": {"qweight": "wg.q", "scales": "wg.s"}, "attrs": {"group_size": 32, "symmetric": true}},
        {"op": "silu",      "inputs": [24], "outputs": [25], "weights": {}},
        {"op": "w4_linear", "inputs": [22], "outputs": [26], "weights": {"qweight": "wu.q", "scales": "wu.s"}, "attrs": {"group_size": 32, "symmetric": true}},
        {"op": "mul",       "inputs": [25, 26], "outputs": [27], "weights": {}},
        {"op": "w8_linear", "inputs": [27], "outputs": [28], "weights": {"qweight": "wd.q", "scales": "wd.s"}, "attrs": {"group_size": 32, "symmetric": true}},
        {"op": "add",       "inputs": [21, 28], "outputs": [23], "weights": {}},
        {"op": "w4_linear", "inputs": [23], "outputs": [29], "weights": {"qweight": "wlm.q", "scales": "wlm.s"}, "attrs": {"group_size": 32, "symmetric": true}}
      ]
    })json";

    KiriSessionOptions o_cpu{}, o_cu{};
    kiri_session_options_default(&o_cpu);
    o_cpu.backend = KIRI_BACKEND_CPU;
    kiri_session_options_default(&o_cu);
    o_cu.backend = KIRI_BACKEND_CUDA;

    KiriSession* s_cpu = v2_load_mem(
        reinterpret_cast<const uint8_t*>(ir), std::strlen(ir), st.data(), st.size(), 1, &o_cpu);
    KiriSession* s_cu = v2_load_mem(
        reinterpret_cast<const uint8_t*>(ir), std::strlen(ir), st.data(), st.size(), 1, &o_cu);
    CHECK(s_cpu != nullptr && s_cu != nullptr, "Test L load failed");
    CHECK(kiri_session_backend(s_cpu) == KIRI_BACKEND_CPU, "Test L expected CPU backend");
    CHECK(kiri_session_backend(s_cu) == KIRI_BACKEND_CUDA, "Test L expected CUDA backend");

    KiriSessionStats fs{};
    CHECK(kiri_session_stats(s_cu, &fs) == KIRI_OK, "Test L fusion_stats");
    CHECK(fs.fused_residual_rms == 1 && fs.fused_swiglu == 1 && fs.fused_horiz_linears >= 3,
          "Test L expected Res+RMS, SwiGLU, and horiz W4 QKV+GateUp fusion");

    std::vector<float> step0_ref(static_cast<size_t>(V));
    for (int step = 0; step < 5; ++step) {
        int64_t tok = (step * 3 + 1) % V;
        int64_t pos = step;
        int64_t tsh[2] = {1, 1}, psh[1] = {1};
        CHECK(v2_set_i64(s_cpu, "input_ids", &tok, tsh, 2) == KIRI_OK, "Test L cpu tok");
        CHECK(v2_set_i64(s_cpu, "pos_offset", &pos, psh, 1) == KIRI_OK, "Test L cpu pos");
        CHECK(v2_set_i64(s_cu, "input_ids", &tok, tsh, 2) == KIRI_OK, "Test L cu tok");
        CHECK(v2_set_i64(s_cu, "pos_offset", &pos, psh, 1) == KIRI_OK, "Test L cu pos");
        CHECK(kiri_session_run(s_cpu) == KIRI_OK, "Test L cpu run");
        CHECK(kiri_session_run(s_cu) == KIRI_OK, "Test L cu run");

        const float *yc = nullptr, *yg = nullptr;
        CHECK(v2_get_f32(s_cpu, "logits", &yc, nullptr, nullptr) == KIRI_OK, "Test L cpu logits");
        CHECK(v2_get_f32(s_cu, "logits", &yg, nullptr, nullptr) == KIRI_OK, "Test L cu logits");
        float d = max_abs_diff(yc, yg, static_cast<size_t>(V));
        std::printf("  [step %d] max_abs_diff(CPU vs CUDA) = %.3e\n", step, d);
        CHECK(d < 1e-4f, "Test L CPU vs CUDA mismatch");
        if (step == 0) step0_ref.assign(yg, yg + V);
    }

    // Verify reset_state() replay matches step 0 exactly (CUDA Graph replay check)
    CHECK(kiri_session_reset_state(s_cu) == KIRI_OK, "Test L reset_state");
    int64_t tok0 = 1, pos0 = 0, tsh[2] = {1, 1}, psh[1] = {1};
    CHECK(v2_set_i64(s_cu, "input_ids", &tok0, tsh, 2) == KIRI_OK, "Test L replay tok");
    CHECK(v2_set_i64(s_cu, "pos_offset", &pos0, psh, 1) == KIRI_OK, "Test L replay pos");
    CHECK(kiri_session_run(s_cu) == KIRI_OK, "Test L replay run");
    const float* yg0 = nullptr;
    CHECK(v2_get_f32(s_cu, "logits", &yg0, nullptr, nullptr) == KIRI_OK, "Test L replay logits");
    CHECK(max_abs_diff(yg0, step0_ref.data(), static_cast<size_t>(V)) < 1e-6f, "Test L replay mismatch");

    // Verify GPU-only kiri_session_generate() matches CPU greedy generation
    CHECK(kiri_session_reset_state(s_cpu) == KIRI_OK, "Test L gen cpu reset");
    CHECK(kiri_session_reset_state(s_cu) == KIRI_OK, "Test L gen cu reset");
    KiriGenerateConfig gcfg{};
    kiri_generate_config_default(&gcfg);
    gcfg.pos_input = "pos_offset";
    gcfg.max_new_tokens = 6;
    gcfg.temperature = 0.0f;
    int64_t prompt[2] = {1, 4};
    int64_t gen_cpu[8] = {}, gen_cu[8] = {};
    int n_cpu = 0, n_cu = 0;
    CHECK(kiri_session_generate(s_cpu, prompt, 2, &gcfg, gen_cpu, &n_cpu) == KIRI_OK, "Test L cpu generate");
    CHECK(kiri_session_generate(s_cu, prompt, 2, &gcfg, gen_cu, &n_cu) == KIRI_OK, "Test L cu generate");
    CHECK(n_cpu == n_cu && n_cu == 6, "Test L generate count mismatch");
    for (int i = 0; i < n_cpu; ++i) {
        CHECK(gen_cpu[i] == gen_cu[i], "Test L generate token mismatch");
    }

    KiriSessionStats st_cu{};
    CHECK(kiri_session_stats(s_cu, &st_cu) == KIRI_OK, "Test L final stats");
    std::printf("  [CUDA dispatch] gpu_ops=%u cpu_fallback_ops=%u repacked=%zu B run_allocs=%llu\n",
                st_cu.gpu_ops_dispatched, st_cu.cpu_fallback_ops, st_cu.repacked_bytes,
                static_cast<unsigned long long>(st_cu.run_alloc_count));
    CHECK(st_cu.run_alloc_count == 0 && st_cu.cpu_fallback_ops == 0 && st_cu.gpu_ops_dispatched > 0,
          "Test L expected 100% GPU dispatch with zero fallback and zero run allocs");

    kiri_session_free(s_cpu);
    kiri_session_free(s_cu);
    std::printf("  PASS Test L!\n");
}

static void test_cpu_algebraic_conv_snake_chunk_and_sme() {
    std::printf("[Test M] CPU spectral Conv1d(K=7), Winograd F(3,2) ConvTranspose1d, SIMD Snake1d, temporal chunking & ARM SME...\n");
    const uint32_t feats = kiri_cpu_features();
    std::printf("  CPU features mask = 0x%x (SME=%d DOTPROD=%d NEON=%d)\n",
                feats,
                (feats & KIRI_CPU_ARM_SME) ? 1 : 0,
                (feats & KIRI_CPU_ARM_DOTPROD) ? 1 : 0,
                (feats & KIRI_CPU_NEON) ? 1 : 0);

    // M.1: SIMD Snake1d including |x| > 4096 fallback values
    {
        const int64_t n = 1029;
        std::vector<float> x(static_cast<size_t>(n)), y(static_cast<size_t>(n)), ref(static_cast<size_t>(n));
        const float alpha = 1.7f;
        const float inv_alpha = 1.0f / (alpha + 1e-9f);
        for (int64_t i = 0; i < n; ++i) {
            float v = (static_cast<float>((i * 73) % 1000) - 500.0f) * 0.02f;
            if (i == 17) v = 6000.5f;
            if (i == 18) v = -7500.25f;
            if (i == 19) v = 0.0f;
            x[static_cast<size_t>(i)] = v;
            const float s = static_cast<float>(std::sin(static_cast<double>(alpha * v)));
            ref[static_cast<size_t>(i)] = v + (s * s) * inv_alpha;
        }
        kiri_cpu::snake1d_f32(x.data(), y.data(), n, alpha, inv_alpha);
        const float diff = max_abs_diff(y.data(), ref.data(), static_cast<size_t>(n));
        std::printf("  [M.1] Snake1d max_abs_diff = %.3e\n", diff);
        CHECK(diff < 1e-5f, "M.1 Snake1d SIMD mismatch");
    }

    // M.2: 32-pt Spectral Conv1d (K_w = 7, dil = 1, 3, 9, non-zero bias)
    {
        const int B = 1, Ci = 32, Co = 32, L = 512, Kw = 7;
        std::vector<float> x(static_cast<size_t>(B * Ci * L));
        std::vector<float> w(static_cast<size_t>(Co * Ci * Kw));
        std::vector<float> bias(static_cast<size_t>(Co));
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.017f) * 0.5f;
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::cos(static_cast<float>(i) * 0.073f) * 0.1f;
        for (size_t i = 0; i < bias.size(); ++i) bias[i] = (static_cast<float>(i) - 16.0f) * 0.02f;

        const int dils[3] = {1, 3, 9};
        for (int di = 0; di < 3; ++di) {
            const int dil = dils[di];
            const int pad = 3 * dil;
            auto st = serialize_safetensors({
                make_st_entry("w", "F32", {Co, Ci, Kw}, w),
                make_st_entry("b", "F32", {Co}, bias),
            });
            std::ostringstream oss;
            oss << R"({"format":"kiri_graph_ir","version":1,"name":"spec_k7","inputs":[0],"outputs":[1],"tensors":[)"
                << R"({"id":0,"name":"x","dtype":"f32","shape":[1,)" << Ci << "," << L << "]},"
                << R"({"id":1,"name":"y","dtype":"f32","shape":[1,)" << Co << "," << L << "]}],"
                << R"("ops":[{"op":"conv1d","inputs":[0],"outputs":[1],"weights":{"weight":"w","bias":"b"},)"
                << R"("attrs":{"stride":1,"padding":)" << pad << R"(,"dilation":)" << dil << R"(,"groups":1}}]})";
            const std::string ir = oss.str();
            KiriSessionOptions o_cpu{};
            kiri_session_options_default(&o_cpu);
            o_cpu.backend = KIRI_BACKEND_CPU;
            KiriSession* s = v2_load_mem(reinterpret_cast<const uint8_t*>(ir.c_str()), ir.size(), st.data(), st.size(), 1, &o_cpu);
            CHECK(s != nullptr, "M.2 spectral conv1d load failed");
            int64_t sh[3] = {1, Ci, L};
            CHECK(v2_set_f32(s, "x", x.data(), sh, 3) == KIRI_OK, "M.2 set x");
            g_tracked_alloc_count = 0;
            g_track_allocs = true;
            int rc = kiri_session_run(s);
            g_track_allocs = false;
            CHECK(rc == KIRI_OK && v2_allocs_ok(s, g_tracked_alloc_count), "M.2 run failed or allocated");
            const float* y = nullptr;
            CHECK(v2_get_f32(s, "y", &y, nullptr, nullptr) == KIRI_OK, "M.2 get y");

            std::vector<float> ref(static_cast<size_t>(Co * L));
            for (int co = 0; co < Co; ++co) {
                for (int lo = 0; lo < L; ++lo) {
                    double acc = bias[static_cast<size_t>(co)];
                    for (int ci = 0; ci < Ci; ++ci) {
                        for (int kw = 0; kw < Kw; ++kw) {
                            const int li = lo - pad + kw * dil;
                            if (li >= 0 && li < L) {
                                acc += static_cast<double>(x[static_cast<size_t>(ci * L + li)]) *
                                       static_cast<double>(w[static_cast<size_t>((co * Ci + ci) * Kw + kw)]);
                            }
                        }
                    }
                    ref[static_cast<size_t>(co * L + lo)] = static_cast<float>(acc);
                }
            }
            const float diff = max_abs_diff(y, ref.data(), ref.size());
            std::printf("  [M.2] Spectral Conv1d(K=7, dil=%d) max_abs_diff = %.3e\n", dil, diff);
            CHECK(diff < 1e-4f, "M.2 spectral conv1d mismatch");
            kiri_session_free(s);
        }
    }

    // M.3: Winograd F(3,2) ConvTranspose1d (K=2s) + polyphase BLAS ConvTranspose1d (K=3, s=2)
    {
        struct Case { int Ci, Co, L_in, K, stride, pad, out_pad; const char* label; };
        const Case cases[3] = {
            {16, 16, 40,  4, 2, 1, 0, "Winograd s=2"},
            {16, 16, 20, 16, 8, 4, 0, "Winograd s=8"},
            {16, 16, 31,  3, 2, 1, 1, "Polyphase K=3 s=2"},
        };
        for (int ci_case = 0; ci_case < 3; ++ci_case) {
            const Case& c = cases[ci_case];
            const int L_out = (c.L_in - 1) * c.stride - 2 * c.pad + c.K + c.out_pad;
            std::vector<float> x(static_cast<size_t>(c.Ci * c.L_in));
            std::vector<float> w(static_cast<size_t>(c.Ci * c.Co * c.K));
            std::vector<float> bias(static_cast<size_t>(c.Co));
            for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.11f) * 0.4f;
            for (size_t i = 0; i < w.size(); ++i) w[i] = std::cos(static_cast<float>(i) * 0.19f) * 0.15f;
            for (size_t i = 0; i < bias.size(); ++i) bias[i] = (static_cast<float>(i) - 8.0f) * 0.03f;

            auto st = serialize_safetensors({
                make_st_entry("w", "F32", {c.Ci, c.Co, c.K}, w),
                make_st_entry("b", "F32", {c.Co}, bias),
            });
            std::ostringstream oss;
            oss << R"({"format":"kiri_graph_ir","version":1,"name":"ct_test","inputs":[0],"outputs":[1],"tensors":[)"
                << R"({"id":0,"name":"x","dtype":"f32","shape":[1,)" << c.Ci << "," << c.L_in << "]},"
                << R"({"id":1,"name":"y","dtype":"f32","shape":[1,)" << c.Co << "," << L_out << "]}],"
                << R"("ops":[{"op":"conv_transpose1d","inputs":[0],"outputs":[1],"weights":{"weight":"w","bias":"b"},)"
                << R"("attrs":{"stride":)" << c.stride << R"(,"padding":)" << c.pad
                << R"(,"output_padding":)" << c.out_pad << R"(,"groups":1}}]})";
            const std::string ir = oss.str();
            KiriSessionOptions o_cpu{};
            kiri_session_options_default(&o_cpu);
            o_cpu.backend = KIRI_BACKEND_CPU;
            KiriSession* s = v2_load_mem(reinterpret_cast<const uint8_t*>(ir.c_str()), ir.size(), st.data(), st.size(), 1, &o_cpu);
            CHECK(s != nullptr, "M.3 conv_transpose1d load failed");
            int64_t sh[3] = {1, c.Ci, c.L_in};
            CHECK(v2_set_f32(s, "x", x.data(), sh, 3) == KIRI_OK, "M.3 set x");
            g_tracked_alloc_count = 0;
            g_track_allocs = true;
            int rc = kiri_session_run(s);
            g_track_allocs = false;
            CHECK(rc == KIRI_OK && v2_allocs_ok(s, g_tracked_alloc_count), "M.3 run failed or allocated");
            const float* y = nullptr;
            CHECK(v2_get_f32(s, "y", &y, nullptr, nullptr) == KIRI_OK, "M.3 get y");

            std::vector<float> ref(static_cast<size_t>(c.Co * L_out), 0.0f);
            for (int co = 0; co < c.Co; ++co) {
                for (int lo = 0; lo < L_out; ++lo) ref[static_cast<size_t>(co * L_out + lo)] = bias[static_cast<size_t>(co)];
                for (int ci = 0; ci < c.Ci; ++ci) {
                    for (int li = 0; li < c.L_in; ++li) {
                        const float xv = x[static_cast<size_t>(ci * c.L_in + li)];
                        for (int kw = 0; kw < c.K; ++kw) {
                            const int lo = li * c.stride - c.pad + kw;
                            if (lo >= 0 && lo < L_out) {
                                ref[static_cast<size_t>(co * L_out + lo)] +=
                                    xv * w[static_cast<size_t>((ci * c.Co + co) * c.K + kw)];
                            }
                        }
                    }
                }
            }
            const float diff = max_abs_diff(y, ref.data(), ref.size());
            std::printf("  [M.3] ConvTranspose1d (%s) max_abs_diff = %.3e\n", c.label, diff);
            CHECK(diff < 1e-4f, "M.3 conv_transpose1d mismatch");
            kiri_session_free(s);
        }
    }

    // M.4: Temporal Chunked Execution + Arena Shrinkage (> 2 MiB per tensor)
    {
        const int C = 64, L = 16384;
        std::vector<float> a1(static_cast<size_t>(C), 1.3f);
        std::vector<float> a2(static_cast<size_t>(C), 0.9f);
        std::vector<float> a3(static_cast<size_t>(C), 1.5f);
        std::vector<float> w7(static_cast<size_t>(C * C * 7));
        std::vector<float> w1(static_cast<size_t>(C * C));
        std::vector<float> b(static_cast<size_t>(C), 0.01f);
        for (size_t i = 0; i < w7.size(); ++i) w7[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.04f;
        for (size_t i = 0; i < w1.size(); ++i) w1[i] = std::cos(static_cast<float>(i) * 0.047f) * 0.05f;
        auto st = serialize_safetensors({
            make_st_entry("a1", "F32", {C}, a1),
            make_st_entry("a2", "F32", {C}, a2),
            make_st_entry("a3", "F32", {C}, a3),
            make_st_entry("w7a", "F32", {C, C, 7}, w7),
            make_st_entry("w1a", "F32", {C, C, 1}, w1),
            make_st_entry("w7b", "F32", {C, C, 7}, w7),
            make_st_entry("b", "F32", {C}, b),
        });
        std::ostringstream oss;
        oss << R"({"format":"kiri_graph_ir","version":1,"name":"temporal_chunk","inputs":[0],"outputs":[8],"tensors":[)"
            << R"({"id":0,"name":"x","dtype":"f32","shape":[1,)" << C << "," << L << "]},"
            << R"({"id":1,"name":"t1","dtype":"f32","shape":[1,)" << C << "," << L << "]},"
            << R"({"id":2,"name":"t2","dtype":"f32","shape":[1,)" << C << "," << L << "]},"
            << R"({"id":3,"name":"t3","dtype":"f32","shape":[1,)" << C << "," << L << "]},"
            << R"({"id":4,"name":"t4","dtype":"f32","shape":[1,)" << C << "," << L << "]},"
            << R"({"id":5,"name":"t5","dtype":"f32","shape":[1,)" << C << "," << L << "]},"
            << R"({"id":6,"name":"t6","dtype":"f32","shape":[1,)" << C << "," << L << "]},"
            << R"({"id":7,"name":"t7","dtype":"f32","shape":[1,)" << C << "," << L << "]},"
            << R"({"id":8,"name":"y","dtype":"f32","shape":[1,)" << C << "," << L << "]}],"
            << R"("ops":[)"
            << R"({"op":"snake1d","inputs":[0],"outputs":[1],"weights":{"alpha":"a1"}},)"
            << R"({"op":"conv1d","inputs":[1],"outputs":[2],"weights":{"weight":"w7a","bias":"b"},"attrs":{"stride":1,"padding":3,"dilation":1,"groups":1}},)"
            << R"({"op":"snake1d","inputs":[2],"outputs":[3],"weights":{"alpha":"a2"}},)"
            << R"({"op":"conv1d","inputs":[3],"outputs":[4],"weights":{"weight":"w1a","bias":"b"},"attrs":{"stride":1,"padding":0,"dilation":1,"groups":1}},)"
            << R"({"op":"add","inputs":[0,4],"outputs":[5],"weights":{}},)"
            << R"({"op":"snake1d","inputs":[5],"outputs":[6],"weights":{"alpha":"a3"}},)"
            << R"({"op":"conv1d","inputs":[6],"outputs":[7],"weights":{"weight":"w7b","bias":"b"},"attrs":{"stride":1,"padding":9,"dilation":3,"groups":1}},)"
            << R"({"op":"tanh","inputs":[7],"outputs":[8],"weights":{}}]})";
        const std::string ir = oss.str();

        KiriSessionOptions o_off{}, o_on{};
        kiri_session_options_default(&o_off); o_off.backend = KIRI_BACKEND_CPU; o_off.enable_fusion = 0;
        kiri_session_options_default(&o_on);  o_on.backend = KIRI_BACKEND_CPU;  o_on.enable_fusion = 1;
        KiriSession* s_off = v2_load_mem(reinterpret_cast<const uint8_t*>(ir.c_str()), ir.size(), st.data(), st.size(), 1, &o_off);
        KiriSession* s_on  = v2_load_mem(reinterpret_cast<const uint8_t*>(ir.c_str()), ir.size(), st.data(), st.size(), 1, &o_on);
        CHECK(s_off != nullptr && s_on != nullptr, "M.4 load failed");

        KiriSessionStats st_off{}, st_on{};
        CHECK(kiri_session_stats(s_off, &st_off) == KIRI_OK && kiri_session_stats(s_on, &st_on) == KIRI_OK, "M.4 stats");
        std::printf("  [M.4] Arena bytes: unchunked=%.2f MB -> chunked=%.2f MB\n",
                    st_off.arena_bytes / 1e6, st_on.arena_bytes / 1e6);
        CHECK(st_on.arena_bytes < st_off.arena_bytes, "M.4 expected smaller arena with temporal chunking");

        std::vector<float> x(static_cast<size_t>(C * L));
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.007f) * 0.8f;
        int64_t sh[3] = {1, C, L};
        CHECK(v2_set_f32(s_off, "x", x.data(), sh, 3) == KIRI_OK && v2_set_f32(s_on, "x", x.data(), sh, 3) == KIRI_OK, "M.4 set x");
        CHECK(kiri_session_run(s_off) == KIRI_OK, "M.4 run off");
        g_tracked_alloc_count = 0;
        g_track_allocs = true;
        int rc = kiri_session_run(s_on);
        g_track_allocs = false;
        CHECK(rc == KIRI_OK && v2_allocs_ok(s_on, g_tracked_alloc_count), "M.4 run on failed or allocated");

        const float *y0 = nullptr, *y1 = nullptr;
        CHECK(v2_get_f32(s_off, "y", &y0, nullptr, nullptr) == KIRI_OK &&
              v2_get_f32(s_on, "y", &y1, nullptr, nullptr) == KIRI_OK, "M.4 get y");
        const float diff = max_abs_diff(y0, y1, static_cast<size_t>(C * L));
        std::printf("  [M.4] Temporal chunk vs unchunked max_abs_diff = %.3e\n", diff);
        if (diff >= 1e-4f) {
            float m0 = 0.0f, m1 = 0.0f, md = 0.0f;
            int mc = 0, ml = 0;
            for (int c = 0; c < C; ++c) {
                for (int l = 0; l < L; ++l) {
                    const size_t idx = static_cast<size_t>(c * L + l);
                    m0 = std::max(m0, std::fabs(y0[idx]));
                    m1 = std::max(m1, std::fabs(y1[idx]));
                    const float d = std::fabs(y0[idx] - y1[idx]);
                    if (d > md) { md = d; mc = c; ml = l; }
                }
            }
            std::printf("    max|off|=%.6f max|on|=%.6f worst@(c=%d,l=%d): off=%.6f on=%.6f\n",
                        m0, m1, mc, ml, y0[mc * L + ml], y1[mc * L + ml]);
            int shown = 0;
            for (int c = 0; c < C && shown < 4; ++c) {
                for (int l = 0; l < L && shown < 4; ++l) {
                    const size_t idx = static_cast<size_t>(c * L + l);
                    if (std::fabs(y0[idx] - y1[idx]) >= 1e-4f) {
                        std::printf("    mismatch c=%d l=%d: off=%.6f on=%.6f\n", c, l, y0[idx], y1[idx]);
                        ++shown;
                    }
                }
            }
        }
        CHECK(diff < 1e-4f, "M.4 temporal chunking mismatch");
        kiri_session_free(s_off);
        kiri_session_free(s_on);
    }

    // M.5: ARM64 SME try_matmul_f32 (non-multiple-of-16 dims, trans_b false/true, alpha/beta, F32/F16/BF16)
    if (feats & KIRI_CPU_ARM_SME) {
        const int M = 37, N = 53, K = 71;
        std::vector<float> A(static_cast<size_t>(M * K));
        std::vector<float> B_nn(static_cast<size_t>(K * N));
        std::vector<float> B_nt(static_cast<size_t>(N * K));
        std::vector<float> C0(static_cast<size_t>(M * N));
        for (size_t i = 0; i < A.size(); ++i) A[i] = std::sin(static_cast<float>(i) * 0.09f);
        for (size_t i = 0; i < B_nn.size(); ++i) B_nn[i] = std::cos(static_cast<float>(i) * 0.07f);
        for (size_t i = 0; i < B_nt.size(); ++i) B_nt[i] = std::sin(static_cast<float>(i) * 0.05f);
        for (size_t i = 0; i < C0.size(); ++i) C0[i] = std::cos(static_cast<float>(i) * 0.03f) * 0.25f;

        const float alpha = 1.3f, beta = -0.7f;
        for (int tb = 0; tb < 2; ++tb) {
            const bool trans_b = (tb != 0);
            const float* B = trans_b ? B_nt.data() : B_nn.data();
            const int ldb = trans_b ? K : N;
            std::vector<float> C_sme = C0;
            std::vector<float> C_ref = C0;
            bool ok = kiri_cpu::try_matmul_f32(trans_b, M, N, K, A.data(), K, B, ldb, KIRI_DT_F32,
                                               C_sme.data(), N, alpha, beta);
            if (ok) {
                for (int m = 0; m < M; ++m) {
                    for (int n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (int k = 0; k < K; ++k) {
                            const float bv = trans_b ? B[static_cast<size_t>(n * K + k)] : B[static_cast<size_t>(k * N + n)];
                            acc += static_cast<double>(A[static_cast<size_t>(m * K + k)]) * static_cast<double>(bv);
                        }
                        C_ref[static_cast<size_t>(m * N + n)] =
                            static_cast<float>(alpha * acc + beta * static_cast<double>(C0[static_cast<size_t>(m * N + n)]));
                    }
                }
                const float diff = max_abs_diff(C_sme.data(), C_ref.data(), C_ref.size());
                std::printf("  [M.5] SME F32 trans_b=%d max_abs_diff = %.3e\n", tb, diff);
                CHECK(diff < 1e-4f, "M.5 SME F32 mismatch");
            } else {
                std::printf("  [M.5] SME F32 trans_b=%d deferred to CBLAS (expected on Accelerate/OpenBLAS)\n", tb);
            }

            // BF16 weights check
            std::vector<uint16_t> B_bf16(static_cast<size_t>(trans_b ? N * K : K * N));
            std::vector<float> B_bf16_f(B_bf16.size());
            for (size_t i = 0; i < B_bf16.size(); ++i) {
                uint32_t u = 0;
                std::memcpy(&u, &B[i], 4);
                B_bf16[i] = static_cast<uint16_t>(u >> 16);
                uint32_t u2 = static_cast<uint32_t>(B_bf16[i]) << 16;
                std::memcpy(&B_bf16_f[i], &u2, 4);
            }
            C_sme = C0;
            ok = kiri_cpu::try_matmul_f32(trans_b, M, N, K, A.data(), K, B_bf16.data(), ldb, KIRI_DT_BF16,
                                          C_sme.data(), N, alpha, beta);
            CHECK(ok, "M.5 SME BF16 returned false");
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const float bv = trans_b ? B_bf16_f[static_cast<size_t>(n * K + k)] : B_bf16_f[static_cast<size_t>(k * N + n)];
                        acc += static_cast<double>(A[static_cast<size_t>(m * K + k)]) * static_cast<double>(bv);
                    }
                    C_ref[static_cast<size_t>(m * N + n)] =
                        static_cast<float>(alpha * acc + beta * static_cast<double>(C0[static_cast<size_t>(m * N + n)]));
                }
            }
            const float diff_bf = max_abs_diff(C_sme.data(), C_ref.data(), C_ref.size());
            std::printf("  [M.5] SME BF16 trans_b=%d max_abs_diff = %.3e\n", tb, diff_bf);
            CHECK(diff_bf < 1e-4f, "M.5 SME BF16 mismatch");
        }
    }

    std::printf("  PASS Test M!\n");
}

static void test_trellis_v1_golden_cpu_and_metal() {
    std::printf("[Test N] KIRI-Trellis v1 golden vectors, CPU GEMV/GEMM, and Metal Graph IR parity...\n");

    // 1. Golden vector decode check from kiri/docs/KIRI_TRELLIS_V1_SPEC.md
    const uint8_t g_codes[20] = {
        0x02, 0x34, 0xfc, 0x55, 0x68, 0x6b, 0xbb, 0x52,
        0xa0, 0x2f, 0x60, 0x61, 0xd0, 0x5f, 0x96, 0x26,
        0x00, 0x00, 0x00, 0x00
    };
    const uint8_t g_scales[8] = {239, 255, 176, 255, 235, 255, 255, 250};
    const uint16_t g_scale_row[4] = {15151, 15927, 15175, 15013};
    const float g_row0[8] = {-0.821751f, 0.091306f, 0.913057f, 1.278280f, 0.097396f, -0.097396f, -1.753133f, 0.097396f};
    const float g_row3[8] = {-0.540525f, 1.801751f, -0.360350f, -0.270263f, 0.706719f, 1.236758f, -0.795059f, -0.706719f};
    std::vector<float> g_dec(4 * 8, 0.0f);
    int rc = kiri_cpu_trellis_dequant_rows(
        g_codes, g_scales, KIRI_DTYPE_U8, g_scale_row, KIRI_DTYPE_F16,
        g_dec.data(), 0, 4, 4, 8, 12, 3, 4, 4, 1, 0x5452454Cu
    );
    CHECK(rc == KIRI_OK, "N.1 golden dequant failed");
    float d0 = max_abs_diff(g_dec.data(), g_row0, 8);
    float d3 = max_abs_diff(g_dec.data() + 24, g_row3, 8);
    std::printf("  [N.1] Golden 4x8 decode err: row0=%.3e row3=%.3e\n", d0, d3);
    CHECK(d0 < 2e-5f && d3 < 2e-5f, "N.1 golden vector mismatch");

    // 2. Non-divisible N=300, K=130, M=1 (GEMV) and M=20 (BLAS-3 GEMM), f16 & uint8_row, ih4 & gauss_inv
    Rng rng(20270505);
    const int N = 300, K = 130, L = 12, k_bits = 3, tile_n = 256, gs = 64;
    const int n_full = N / tile_n, rem = N % tile_n;
    const int tb_full = ((L - k_bits) + ((tile_n + 1) / 2) * k_bits + 7) / 8;
    const int tb_last = ((L - k_bits) + ((rem + 1) / 2) * k_bits + 7) / 8;
    const size_t cbytes = static_cast<size_t>(n_full * tb_full + tb_last) * K + 4;
    const int ng = (K + gs - 1) / gs;
    std::vector<uint8_t> codes(cbytes, 0);
    for (size_t i = 0; i + 4 < cbytes; ++i) codes[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    std::vector<uint8_t> sc_u8(static_cast<size_t>(N) * ng);
    for (auto& v : sc_u8) v = static_cast<uint8_t>(1 + (rng.next_u32() % 255));
    std::vector<uint16_t> sr_f16(N);
    for (auto& v : sr_f16) v = host_f32_to_f16(rng.uniform(0.05f, 0.35f));
    std::vector<float> bias(N);
    for (auto& v : bias) v = rng.uniform(-0.2f, 0.2f);

    for (int cb_mode : {1, 0}) {
        std::vector<float> w_deq(static_cast<size_t>(N) * K, 0.0f);
        rc = kiri_cpu_trellis_dequant_rows(
            codes.data(), sc_u8.data(), KIRI_DTYPE_U8, sr_f16.data(), KIRI_DTYPE_F16,
            w_deq.data(), 0, N, N, K, L, k_bits, tile_n, gs, cb_mode, 0x5452454Cu
        );
        CHECK(rc == KIRI_OK, "N.2 dequant N=300 K=130 failed");
        for (int M : {1, 20}) {
            std::vector<float> x(static_cast<size_t>(M) * K), y(static_cast<size_t>(M) * N), ref(static_cast<size_t>(M) * N);
            for (auto& v : x) v = rng.uniform(-1.0f, 1.0f);
            rc = kiri_cpu_trellis_linear(
                M, N, K, x.data(), KIRI_DTYPE_F32, codes.data(),
                sc_u8.data(), KIRI_DTYPE_U8, sr_f16.data(), KIRI_DTYPE_F16,
                bias.data(), KIRI_DTYPE_F32, y.data(),
                L, k_bits, tile_n, gs, cb_mode, 0x5452454Cu
            );
            CHECK(rc == KIRI_OK, "N.2 trellis_linear failed");
            ref_matmul_f32(x.data(), w_deq.data(), bias.data(), ref.data(), M, N, K);
            float diff = max_abs_diff(y.data(), ref.data(), static_cast<size_t>(M) * N);
            std::printf("  [N.2] cb=%d M=%2d N=%d K=%d max_diff=%.3e\n", cb_mode, M, N, K, diff);
            CHECK(diff < 1e-4f, "N.2 trellis_linear parity exceeded 1e-4");
        }
    }

    // 3. Full KiriSession Graph IR (with FWHT + uint8_row + bias) on CPU, Metal, and CUDA
    const uint32_t bmask = kiri_available_backends();
    for (int M_g : {1, 4, 16}) {
        const int N_g = 300, K_g = 128;
        const int n_full_g = N_g / tile_n, rem_g = N_g % tile_n;
        const int tb_last_g = ((L - k_bits) + ((rem_g + 1) / 2) * k_bits + 7) / 8;
        const size_t cbytes_g = static_cast<size_t>(n_full_g * tb_full + tb_last_g) * K_g + 4;
        const int ng_g = K_g / gs;
        std::vector<uint8_t> codes_g(cbytes_g, 0);
        for (size_t i = 0; i + 4 < cbytes_g; ++i) codes_g[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        std::vector<uint8_t> sc_g(static_cast<size_t>(N_g) * ng_g);
        for (auto& v : sc_g) v = static_cast<uint8_t>(1 + (rng.next_u32() % 255));
        std::vector<uint16_t> sr_g(N_g);
        for (auto& v : sr_g) v = host_f32_to_f16(rng.uniform(0.05f, 0.25f));
        std::vector<int8_t> signs_g(K_g);
        for (auto& s : signs_g) s = (rng.next_u32() & 1u) ? 1 : -1;
        std::vector<float> x_g(static_cast<size_t>(M_g) * K_g);
        for (auto& v : x_g) v = rng.uniform(-1.0f, 1.0f);

        std::vector<StTensorEntry> entries = {
            make_st_entry("t.codes", "U8", {static_cast<int64_t>(cbytes_g)}, codes_g),
            make_st_entry("t.scales", "U8", {N_g, ng_g}, sc_g),
            make_st_entry("t.scale_row", "F16", {N_g}, sr_g),
            make_st_entry("t.fwht_signs", "I8", {K_g}, signs_g),
            make_st_entry("t.bias", "F32", {N_g}, bias),
        };
        auto blob = serialize_safetensors(entries);
        const std::string m_str = std::to_string(M_g);
        const std::string gjson = std::string(R"({
          "format": "kiri_graph_ir",
          "version": 1,
          "name": "trellis_session_test",
          "inputs": [0],
          "outputs": [1],
          "tensors": [
            {"id": 0, "name": "x", "dtype": "f32", "shape": [)") + m_str + R"(, 128]},
            {"id": 1, "name": "y", "dtype": "f32", "shape": [)" + m_str + R"(, 300]}
          ],
          "ops": [
            {
              "op": "trellis_linear",
              "inputs": [0],
              "outputs": [1],
              "weights": {
                "codes": "t.codes",
                "scales": "t.scales",
                "scale_row": "t.scale_row",
                "fwht_signs": "t.fwht_signs",
                "bias": "t.bias"
              },
              "attrs": {
                "L": 12, "V": 2, "k_bits": 3, "tile_n": 256, "group_size": 64,
                "codebook_mode": "ih4", "trellis_seed": 1414677836,
                "fwht_block_size": 128, "pre_rotated": false
              }
            }
          ]
        })";

        KiriSessionOptions cpu_opts{};
        cpu_opts.struct_size = sizeof(cpu_opts);
        cpu_opts.backend = KIRI_BACKEND_CPU;
        KiriSession* s_cpu = v2_load_mem(reinterpret_cast<const uint8_t*>(gjson.data()), gjson.size(), blob.data(), blob.size(), 1, &cpu_opts);
        CHECK(s_cpu != nullptr, "N.3 CPU trellis session load failed");
        int64_t xsh[2] = {M_g, K_g};
        CHECK(v2_set_f32(s_cpu, "x", x_g.data(), xsh, 2) == KIRI_OK, "N.3 CPU set_input");
        CHECK(kiri_session_run(s_cpu) == KIRI_OK, "N.3 CPU run failed");
        const float* y_cpu = nullptr;
        int64_t osh[KIRI_MAX_RANK] = {};
        int ond = 0;
        CHECK(v2_get_f32(s_cpu, "y", &y_cpu, osh, &ond) == KIRI_OK, "N.3 CPU get_output");

        std::vector<float> y_direct(static_cast<size_t>(M_g) * N_g);
        rc = kiri_cpu_fwht_trellis_linear(
            M_g, N_g, K_g, x_g.data(), KIRI_DTYPE_F32, signs_g.data(), 128,
            codes_g.data(), sc_g.data(), KIRI_DTYPE_U8, sr_g.data(), KIRI_DTYPE_F16,
            bias.data(), KIRI_DTYPE_F32, y_direct.data(),
            12, 3, 256, 64, 1, 0x5452454Cu
        );
        CHECK(rc == KIRI_OK, "N.3 fwht_trellis_linear failed");
        float cdiff = max_abs_diff(y_cpu, y_direct.data(), y_direct.size());
        std::printf("  [N.3] M=%2d CPU session vs direct max_diff=%.3e\n", M_g, cdiff);
        CHECK(cdiff < 1e-5f, "N.3 CPU session != direct kernel");

        if (bmask & (1u << KIRI_BACKEND_METAL)) {
            KiriSessionOptions opts{};
            opts.struct_size = sizeof(opts);
            opts.backend = KIRI_BACKEND_METAL;
            opts.enable_fusion = 1;
            KiriSession* s_mtl = kiri_session_load_memory(
                reinterpret_cast<const uint8_t*>(gjson.data()), gjson.size(),
                blob.data(), blob.size(), 1, &opts
            );
            CHECK(s_mtl != nullptr, "N.3 Metal load failed");
            if (s_mtl) {
                CHECK(v2_set_f32(s_mtl, "x", x_g.data(), xsh, 2) == KIRI_OK, "N.3 Metal set_input");
                CHECK(kiri_session_run(s_mtl) == KIRI_OK, "N.3 Metal run failed");
                const float* y_mtl = nullptr;
                CHECK(v2_get_f32(s_mtl, "y", &y_mtl, osh, &ond) == KIRI_OK, "N.3 Metal get_output");
                float mdiff = max_abs_diff(y_cpu, y_mtl, static_cast<size_t>(M_g) * N_g);
                std::printf("  [N.3] M=%2d Metal vs CPU Graph IR max_diff=%.3e\n", M_g, mdiff);
                CHECK(mdiff < 1e-4f, "N.3 Metal vs CPU parity exceeded 1e-4");
                kiri_session_free(s_mtl);
            }
        } else if (M_g == 1) {
            std::printf("  [N.3] Metal unavailable; skipping Metal check\n");
        }

        if (bmask & (1u << KIRI_BACKEND_CUDA)) {
            KiriSessionOptions opts{};
            opts.struct_size = sizeof(opts);
            opts.backend = KIRI_BACKEND_CUDA;
            opts.enable_fusion = 1;
            KiriSession* s_cuda = kiri_session_load_memory(
                reinterpret_cast<const uint8_t*>(gjson.data()), gjson.size(),
                blob.data(), blob.size(), 1, &opts
            );
            CHECK(s_cuda != nullptr, "N.3 CUDA load failed");
            if (s_cuda) {
                CHECK(v2_set_f32(s_cuda, "x", x_g.data(), xsh, 2) == KIRI_OK, "N.3 CUDA set_input");
                CHECK(kiri_session_run(s_cuda) == KIRI_OK, "N.3 CUDA run failed");
                const float* y_cuda = nullptr;
                CHECK(v2_get_f32(s_cuda, "y", &y_cuda, osh, &ond) == KIRI_OK, "N.3 CUDA get_output");
                float gdiff = max_abs_diff(y_cpu, y_cuda, static_cast<size_t>(M_g) * N_g);
                std::printf("  [N.3] M=%2d CUDA vs CPU Graph IR max_diff=%.3e\n", M_g, gdiff);
                CHECK(gdiff < 1e-4f, "N.3 CUDA vs CPU parity exceeded 1e-4");
                kiri_session_free(s_cuda);
            }
        } else if (M_g == 1) {
            std::printf("  [N.3] CUDA unavailable; skipping CUDA check\n");
        }
        kiri_session_free(s_cpu);
    }
    std::printf("  PASS Test N!\n");
}

int main() {
    test_direct_c_abi_kernels();
    test_safetensors_loader();
    test_end_to_end_graph_ir();
    test_extended_ops();
    test_e8_blas3_hybrid_m200();
    test_transformer_conformer_dynamic_t_and_fp16();
    test_universal_speech_tts_vision_llm_ops();
    test_pad_op_dynamic_and_modes();
    test_v2_hal_fusion_blas3_and_generate();
    test_metal_gpu_backend_parity();
    test_cuda_gpu_backend_parity();
    test_cpu_algebraic_conv_snake_chunk_and_sme();
    test_trellis_v1_golden_cpu_and_metal();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED with %d errors.\n", g_failures);
        return 1;
    }
    std::printf("ALL KIRI C API & STATIC-ARENA GRAPH IR TESTS PASSED!\n");
    return 0;
}
