// KIRI C++20/C++17 Zero-Materialization SIMD CPU Kernels
// Targets: Apple Silicon / ARM64 NEON, x86_64 AVX2+FMA(+F16C), scalar fallback.
// Supports:
//   - W4 packed INT4 (symmetric / asymmetric, arbitrary group_size, FP16/FP32/BF16 x)
//   - W8 INT8 (symmetric / asymmetric, arbitrary group_size, FP16/FP32/BF16 x)
//   - E8 Voronoi Ladder k in {3, 4, 5, 6} (12/16/20/24 bits/block, exact Conway-Sloane)
//     * k=3: procedural 32 KB int8 LUT (4096 x 8) built via std::call_once
//     * k=4: procedural 512 KB int8 LUT (65536 x 8) built via std::call_once
//     * k=5, 6: exact branchless integer Conway-Sloane decode (bit-exact vs FP64)
// Zero weight materialization, persistent hybrid-spin std::thread pool, 4-row blocking.

#if !defined(__wasm__)
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <type_traits>
#include <vector>
#else
#include <stdint.h>
#include <stddef.h>
#endif

#include "kiri_common.hpp"
#include "kiri_runtime.h"

#if defined(__wasm__) && defined(__wasm_simd128__)
#define KIRI_WASM_SIMD128 1
#include <wasm_simd128.h>
#else
#define KIRI_WASM_SIMD128 0
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#define KIRI_NEON 1
#include <arm_neon.h>
#else
#define KIRI_NEON 0
#endif

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define KIRI_AVX2 1
#include <immintrin.h>
#else
#define KIRI_AVX2 0
#if !defined(__wasm__) && (defined(__x86_64__) || defined(_M_X64))
#include <emmintrin.h>
#elif defined(_MSC_VER) && defined(_M_ARM64)
#include <intrin.h>
#endif
#endif

// Keep the translation unit at its baseline ISA for portable builds. Only
// explicitly targeted helpers may execute AVX instructions after the OS check.
#if defined(KIRI_RUNTIME_AVX2) && !KIRI_AVX2 && (defined(__x86_64__) || defined(_M_X64)) && !defined(__wasm__)
#define KIRI_AUTO_AVX2 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#if defined(__GNUC__) || defined(__clang__)
#define KIRI_AVX_TARGET __attribute__((target("avx2,fma,f16c")))
#else
#define KIRI_AVX_TARGET __declspec(noinline)
#endif
#else
#define KIRI_AUTO_AVX2 0
#define KIRI_AVX_TARGET
#endif

#if defined(__APPLE__) && !defined(__wasm__)
#include <sys/sysctl.h>
#endif

#if !defined(__wasm__)
#if defined(KIRI_USE_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#define KIRI_HAS_CBLAS 1
#elif defined(KIRI_USE_CBLAS)
#if defined(KIRI_CBLAS_OPENBLAS_HEADER)
#include <openblas/cblas.h>
#else
#include <cblas.h>
#endif
#define KIRI_HAS_CBLAS 1
#else
#define KIRI_HAS_CBLAS 0
#endif
#else
#define KIRI_HAS_CBLAS 0
#endif

#if defined(__clang__) || defined(__GNUC__)
#define KIRI_INLINE inline __attribute__((always_inline))
#define KIRI_RESTRICT __restrict__
#if defined(__wasm__)
#define KIRI_PREFETCH(addr) ((void)0)
#else
#define KIRI_PREFETCH(addr) __builtin_prefetch((addr), 0, 1)
#endif
#else
#define KIRI_INLINE inline
#define KIRI_RESTRICT
#define KIRI_PREFETCH(addr) ((void)0)
#endif

static_assert((-1 >> 1) == -1, "Arithmetic right shift required");

#if defined(__wasm__)
extern "C" {
__attribute__((visibility("hidden"), no_builtin("memcpy")))
void* memcpy(void* dst, const void* src, size_t n) {
    uint8_t* d = static_cast<uint8_t*>(dst);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
    return dst;
}

__attribute__((visibility("hidden"), no_builtin("memset")))
void* memset(void* dst, int c, size_t n) {
    uint8_t* d = static_cast<uint8_t*>(dst);
    uint8_t v = static_cast<uint8_t>(c);
    for (size_t i = 0; i < n; ++i) d[i] = v;
    return dst;
}

__attribute__((visibility("hidden"), no_builtin("memmove")))
void* memmove(void* dst, const void* src, size_t n) {
    uint8_t* d = static_cast<uint8_t*>(dst);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    if (d < s) {
        for (size_t i = 0; i < n; ++i) d[i] = s[i];
    } else if (d > s) {
        for (size_t i = n; i > 0; --i) d[i - 1] = s[i - 1];
    }
    return dst;
}

__attribute__((visibility("hidden"), no_builtin("strlen")))
size_t strlen(const char* s) {
    size_t n = 0;
    while (s[n] != '\0') ++n;
    return n;
}

__attribute__((visibility("hidden"), no_builtin("memcmp")))
int memcmp(const void* a, const void* b, size_t n) {
    const uint8_t* pa = static_cast<const uint8_t*>(a);
    const uint8_t* pb = static_cast<const uint8_t*>(b);
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] != pb[i]) return static_cast<int>(pa[i]) - static_cast<int>(pb[i]);
    }
    return 0;
}
} // extern "C"

namespace kiri_wasm_alloc_impl {
extern "C" unsigned char __heap_base;

struct BlockHeader {
    uint32_t size;     // payload size in bytes (multiple of 16)
    uint32_t is_free;  // 1 if free, 0 if allocated
    BlockHeader* prev; // previous block in address order
    BlockHeader* next; // next block in address order
};
static_assert(sizeof(BlockHeader) == 16, "BlockHeader must be 16 bytes");

static BlockHeader* g_head = nullptr;
static BlockHeader* g_tail = nullptr;
static uintptr_t g_heap_start = 0;
static uintptr_t g_heap_end = 0;
static uint32_t g_live_bytes = 0;
static uint64_t g_alloc_count = 0;

static void init_heap() {
    if (g_head != nullptr) return;
    uintptr_t raw = reinterpret_cast<uintptr_t>(&__heap_base);
    g_heap_start = (raw + 15u) & ~uintptr_t(15u);
    uintptr_t mem_bytes = static_cast<uintptr_t>(__builtin_wasm_memory_size(0)) * 65536u;
    g_heap_end = mem_bytes;
    if (mem_bytes > g_heap_start + sizeof(BlockHeader)) {
        uintptr_t avail = (mem_bytes - g_heap_start - sizeof(BlockHeader)) & ~uintptr_t(15u);
        if (avail >= 16u) {
            BlockHeader* blk = reinterpret_cast<BlockHeader*>(g_heap_start);
            blk->size = static_cast<uint32_t>(avail);
            blk->is_free = 1u;
            blk->prev = nullptr;
            blk->next = nullptr;
            g_head = blk;
            g_tail = blk;
        }
    }
}

static BlockHeader* grow_heap(uint32_t need) {
    // Check if tail block is free and sits at heap end
    bool extend_tail = (g_tail != nullptr && g_tail->is_free &&
                        reinterpret_cast<uintptr_t>(g_tail + 1) + g_tail->size == g_heap_end);
    uint32_t deficit = extend_tail
        ? (need - g_tail->size)
        : (need + static_cast<uint32_t>(sizeof(BlockHeader)));
    uint32_t pages = 1u + (deficit - 1u) / 65536u;
    if (__builtin_wasm_memory_size(0) + pages >= 65536u) return nullptr;
    if (pages == 0u) pages = 1u;

    int prev_pages = __builtin_wasm_memory_grow(0, pages);
    if (prev_pages < 0) return nullptr;

    uintptr_t old_end = static_cast<uintptr_t>(prev_pages) * 65536u;
    uintptr_t grown_bytes = static_cast<uintptr_t>(pages) * 65536u;
    uintptr_t new_end = old_end + grown_bytes;

    if (extend_tail && old_end == g_heap_end) {
        g_tail->size += static_cast<uint32_t>(grown_bytes);
        g_heap_end = new_end;
        return g_tail;
    }

    uintptr_t blk_addr = (old_end + 15u) & ~uintptr_t(15u);
    if (new_end <= blk_addr + sizeof(BlockHeader)) return nullptr;
    uint32_t payload = static_cast<uint32_t>((new_end - blk_addr - sizeof(BlockHeader)) & ~uintptr_t(15u));
    if (payload < need) return nullptr;

    BlockHeader* blk = reinterpret_cast<BlockHeader*>(blk_addr);
    blk->size = payload;
    blk->is_free = 1u;
    blk->prev = g_tail;
    blk->next = nullptr;
    if (g_tail) g_tail->next = blk;
    else g_head = blk;
    g_tail = blk;
    g_heap_end = new_end;
    if (g_heap_start == 0) g_heap_start = blk_addr;
    return blk;
}

static void split_if_large(BlockHeader* blk, uint32_t need) {
    if (blk->size >= need + static_cast<uint32_t>(sizeof(BlockHeader)) + 16u) {
        uint8_t* next_addr = reinterpret_cast<uint8_t*>(blk + 1) + need;
        BlockHeader* rem = reinterpret_cast<BlockHeader*>(next_addr);
        rem->size = blk->size - need - static_cast<uint32_t>(sizeof(BlockHeader));
        rem->is_free = 1u;
        rem->prev = blk;
        rem->next = blk->next;
        if (blk->next) blk->next->prev = rem;
        else g_tail = rem;
        blk->next = rem;
        blk->size = need;
    }
}
} // namespace kiri_wasm_alloc_impl

extern "C" {
KIRI_EXPORT uint32_t kiri_wasm_alloc(uint32_t bytes) {
    using namespace kiri_wasm_alloc_impl;
    if (bytes == 0u || bytes > 0xFFFF0000u) return 0u;
    init_heap();
    uint32_t need = (bytes + 15u) & ~uint32_t(15u);

    BlockHeader* cur = g_head;
    while (cur != nullptr) {
        if (cur->is_free && cur->size >= need) {
            split_if_large(cur, need);
            cur->is_free = 0u;
            g_live_bytes += cur->size;
            ++g_alloc_count;
            return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(cur + 1));
        }
        cur = cur->next;
    }

    BlockHeader* grown = grow_heap(need);
    if (!grown) return 0u;
    split_if_large(grown, need);
    grown->is_free = 0u;
    g_live_bytes += grown->size;
    ++g_alloc_count;
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(grown + 1));
}

KIRI_EXPORT void kiri_wasm_free(uint32_t ptr) {
    using namespace kiri_wasm_alloc_impl;
    if (ptr == 0u || g_head == nullptr) return;
    if ((ptr & 15u) != 0u) return;
    uintptr_t addr = static_cast<uintptr_t>(ptr);
    if (addr < g_heap_start + sizeof(BlockHeader) || addr >= g_heap_end) return;

    BlockHeader* blk = reinterpret_cast<BlockHeader*>(addr) - 1;
    if (blk->is_free) return;
    blk->is_free = 1u;
    if (g_live_bytes >= blk->size) g_live_bytes -= blk->size;
    else g_live_bytes = 0u;

    // Coalesce forward if contiguous
    if (blk->next != nullptr && blk->next->is_free &&
        reinterpret_cast<uintptr_t>(blk + 1) + blk->size == reinterpret_cast<uintptr_t>(blk->next)) {
        BlockHeader* nx = blk->next;
        blk->size += static_cast<uint32_t>(sizeof(BlockHeader)) + nx->size;
        blk->next = nx->next;
        if (nx->next) nx->next->prev = blk;
        else g_tail = blk;
    }

    // Coalesce backward if contiguous
    if (blk->prev != nullptr && blk->prev->is_free &&
        reinterpret_cast<uintptr_t>(blk->prev + 1) + blk->prev->size == reinterpret_cast<uintptr_t>(blk)) {
        BlockHeader* pv = blk->prev;
        pv->size += static_cast<uint32_t>(sizeof(BlockHeader)) + blk->size;
        pv->next = blk->next;
        if (blk->next) blk->next->prev = pv;
        else g_tail = pv;
    }
}

KIRI_EXPORT uint32_t kiri_wasm_heap_bytes(void) {
    return kiri_wasm_alloc_impl::g_live_bytes;
}

KIRI_EXPORT uint64_t kiri_wasm_alloc_count(void) {
    return kiri_wasm_alloc_impl::g_alloc_count;
}

KIRI_EXPORT int kiri_wasm_has_simd128(void) {
    return KIRI_WASM_SIMD128;
}

KIRI_EXPORT int kiri_wasm_abi_version(void) {
    return 1;
}
} // extern "C"

void* operator new(size_t n) {
    uint32_t p = kiri_wasm_alloc(static_cast<uint32_t>(n > 0 ? n : 1));
    return reinterpret_cast<void*>(static_cast<uintptr_t>(p));
}
void* operator new[](size_t n) {
    uint32_t p = kiri_wasm_alloc(static_cast<uint32_t>(n > 0 ? n : 1));
    return reinterpret_cast<void*>(static_cast<uintptr_t>(p));
}
void operator delete(void* p) noexcept {
    if (p) kiri_wasm_free(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)));
}
void operator delete(void* p, size_t) noexcept {
    if (p) kiri_wasm_free(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)));
}
void operator delete[](void* p) noexcept {
    if (p) kiri_wasm_free(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)));
}
void operator delete[](void* p, size_t) noexcept {
    if (p) kiri_wasm_free(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)));
}
#endif // defined(__wasm__)

namespace kiri_cpu {

#if KIRI_AUTO_AVX2
static bool detect_avx2() {
    // OSXSAVE and XCR0 must permit XMM/YMM state even when CPUID reports AVX.
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28) | (1u << 29);
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1u << 5)) != 0;
#else
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d) || (c & required) != required) return false;
    __asm__("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
    if ((a & 6) != 6) return false;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & (1u << 5));
#endif
}

static const bool use_avx2 = detect_avx2();
#else
static constexpr bool use_avx2 = KIRI_AVX2;
#endif

#if defined(__wasm__)
KIRI_INLINE void kiri_memcpy(void* dst, const void* src, size_t n) {
    __builtin_memcpy(dst, src, n);
}
KIRI_INLINE void kiri_memset(void* dst, int c, size_t n) {
    __builtin_memset(dst, c, n);
}
KIRI_INLINE float kiri_sqrtf(float x) { return __builtin_sqrtf(x); }
KIRI_INLINE double kiri_fabs(double x) { return __builtin_fabs(x); }
KIRI_INLINE double kiri_floor(double x) { return __builtin_floor(x); }
KIRI_INLINE double kiri_nearbyint(double x) { return __builtin_nearbyint(x); }
KIRI_INLINE long long kiri_llround(double x) {
    if (x >= 0.0) {
        double f = kiri_floor(x);
        return static_cast<long long>(f + ((x - f) >= 0.5 ? 1.0 : 0.0));
    }
    double ax = -x;
    double f = kiri_floor(ax);
    return -static_cast<long long>(f + ((ax - f) >= 0.5 ? 1.0 : 0.0));
}
template <typename T>
KIRI_INLINE T kiri_min(T a, T b) { return (a < b) ? a : b; }
template <typename T>
KIRI_INLINE T kiri_max(T a, T b) { return (a > b) ? a : b; }
#else
KIRI_INLINE void kiri_memcpy(void* dst, const void* src, size_t n) {
    std::memcpy(dst, src, n);
}
KIRI_INLINE void kiri_memset(void* dst, int c, size_t n) {
    std::memset(dst, c, n);
}
KIRI_INLINE float kiri_sqrtf(float x) { return std::sqrt(x); }
KIRI_INLINE double kiri_fabs(double x) { return std::fabs(x); }
KIRI_INLINE double kiri_floor(double x) { return std::floor(x); }
KIRI_INLINE double kiri_nearbyint(double x) { return std::nearbyint(x); }
KIRI_INLINE long long kiri_llround(double x) { return std::llround(x); }
template <typename T>
KIRI_INLINE T kiri_min(T a, T b) { return std::min(a, b); }
template <typename T>
KIRI_INLINE T kiri_max(T a, T b) { return std::max(a, b); }
#endif

// Dtype codes matching kiri_common.hpp & cpu_backend.py
enum DType : int {
    DT_NONE = KIRI_DT_NONE,
    DT_F32  = KIRI_DT_F32,
    DT_F16  = KIRI_DT_F16,
    DT_BF16 = KIRI_DT_BF16,
    DT_I8   = KIRI_DT_I8,
};

// Smallest positive FP16 subnormal (2^-24) matching kiri/quant.py _min_scale()
static constexpr float KIRI_MIN_SCALE_F16 = 5.960464477539063e-8f;
static constexpr float KIRI_MIN_SCALE_F32 = 1e-12f;

// ---------------------------------------------------------------------------
// Scalar dtype conversion helpers
// ---------------------------------------------------------------------------

KIRI_INLINE float f16_bits_to_f32(uint16_t h) {
#if KIRI_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 f;
    kiri_memcpy(&f, &h, sizeof(f));
    return static_cast<float>(f);
#elif KIRI_AVX2 && defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    kiri_memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

KIRI_INLINE uint16_t f32_to_f16_bits(float f) {
#if KIRI_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits;
    kiri_memcpy(&bits, &h, sizeof(bits));
    return bits;
#elif KIRI_AVX2 && defined(__F16C__)
    return static_cast<uint16_t>(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT));
#else
    uint32_t x;
    kiri_memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp  = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 255) {
        if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t sticky = (mant & (round_bit - 1)) != 0 ? 1u : 0u;
        uint32_t h_mant = mant >> shift;
        if ((mant & round_bit) && (sticky || (h_mant & 1u))) h_mant++;
        return static_cast<uint16_t>(sign | h_mant);
    }
    uint32_t h_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        h_mant++;
        if (h_mant == 0x0400u) {
            h_mant = 0;
            new_exp++;
            if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | h_mant);
#endif
}

KIRI_INLINE float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    kiri_memcpy(&f, &u, sizeof(f));
    return f;
}

KIRI_INLINE uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    kiri_memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

KIRI_INLINE float read_val_f32(const void* ptr, int dtype, size_t idx) {
    if (dtype == DT_F32) return static_cast<const float*>(ptr)[idx];
    if (dtype == DT_F16) return f16_bits_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    if (dtype == DT_BF16) return bf16_bits_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    if (dtype == DT_I8) return static_cast<float>(static_cast<const int8_t*>(ptr)[idx]);
    return 0.0f;
}

KIRI_INLINE void write_val_f32(void* ptr, int dtype, size_t idx, float v) {
    if (dtype == DT_F32) {
        static_cast<float*>(ptr)[idx] = v;
    } else if (dtype == DT_F16) {
        static_cast<uint16_t*>(ptr)[idx] = f32_to_f16_bits(v);
    } else if (dtype == DT_BF16) {
        static_cast<uint16_t*>(ptr)[idx] = f32_to_bf16_bits(v);
    }
}

#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
static KIRI_AVX_TARGET inline void load_f16_avx2(
    const uint16_t* s, float* dst, size_t n, float min_scale = 0.0f
) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
        const __m256 x = _mm256_cvtph_ps(h);
        // Pass x second so a NaN remains a NaN, as in the scalar clamp.
        _mm256_storeu_ps(dst + i, min_scale > 0.0f ? _mm256_max_ps(_mm256_set1_ps(min_scale), x) : x);
    }
    for (; i < n; ++i) {
        float x = f16_bits_to_f32(s[i]);
        dst[i] = min_scale > 0.0f && x < min_scale ? min_scale : x;
    }
}
#endif

#if KIRI_AVX2 || KIRI_AUTO_AVX2
static KIRI_AVX_TARGET inline void load_bf16_avx2(
    const uint16_t* s, float* dst, size_t n, size_t& i
) {
    for (; i + 8 <= n; i += 8) {
        __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
        __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u));
    }
}
#endif

static void convert_to_f32(const void* src, int dtype, float* dst, size_t n) {
    if (dtype == DT_F32) {
        kiri_memcpy(dst, src, n * sizeof(float));
        return;
    }
    if (dtype == DT_F16) {
        const uint16_t* s = static_cast<const uint16_t*>(src);
        size_t i = 0;
#if KIRI_NEON
        for (; i + 8 <= n; i += 8) {
            uint16x8_t h = vld1q_u16(s + i);
            float16x4_t h0 = vreinterpret_f16_u16(vget_low_u16(h));
            float16x4_t h1 = vreinterpret_f16_u16(vget_high_u16(h));
            vst1q_f32(dst + i,     vcvt_f32_f16(h0));
            vst1q_f32(dst + i + 4, vcvt_f32_f16(h1));
        }
        for (; i + 4 <= n; i += 4) {
            float16x4_t h0 = vreinterpret_f16_u16(vld1_u16(s + i));
            vst1q_f32(dst + i, vcvt_f32_f16(h0));
        }
#elif (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
        if (use_avx2) return load_f16_avx2(s, dst, n);
#endif
        for (; i < n; ++i) dst[i] = f16_bits_to_f32(s[i]);
        return;
    }
    if (dtype == DT_BF16) {
        const uint16_t* s = static_cast<const uint16_t*>(src);
        size_t i = 0;
#if KIRI_NEON
        for (; i + 4 <= n; i += 4) {
            uint32x4_t u = vshlq_n_u32(vmovl_u16(vld1_u16(s + i)), 16);
            vst1q_f32(dst + i, vreinterpretq_f32_u32(u));
        }
#elif KIRI_AVX2 || KIRI_AUTO_AVX2
        if (use_avx2) load_bf16_avx2(s, dst, n, i);
#endif
        for (; i < n; ++i) dst[i] = bf16_bits_to_f32(s[i]);
        return;
    }
}

// ---------------------------------------------------------------------------
// Persistent Hybrid-Spin Thread Pool (0 per-call thread creation overhead)
// ---------------------------------------------------------------------------

#if defined(__wasm__)
class ThreadPool {
public:
    int num_threads() const { return 1; }
    void set_num_threads(int) {}
    template <typename Fn>
    void parallel_for(int total_items, int, Fn&& fn) {
        if (total_items > 0) fn(0, total_items);
    }
};

static ThreadPool& get_pool() {
    static ThreadPool pool;
    return pool;
}

template <typename T>
class KiriBuf {
public:
    KiriBuf() = default;
    // The direct kernel fallback is module-local. Explicitly free buffers
    // owned by a graph session without requiring __cxa_atexit.
    void release() {
        if (ptr_) kiri_wasm_free(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr_)));
        ptr_ = nullptr;
        cap_ = 0;
    }
    KiriBuf(const KiriBuf&) = delete;
    KiriBuf& operator=(const KiriBuf&) = delete;
    size_t capacity() const { return cap_; }

    T* ensure(size_t n) {
        if (cap_ < n) {
            if (n > (static_cast<size_t>(0xFFFF0000u) / sizeof(T))) return nullptr;
            if (ptr_) {
                kiri_wasm_free(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ptr_)));
                ptr_ = nullptr;
                cap_ = 0;
            }
            uint32_t bytes = static_cast<uint32_t>(n * sizeof(T));
            uint32_t addr = kiri_wasm_alloc(bytes);
            if (!addr) return nullptr;
            ptr_ = reinterpret_cast<T*>(static_cast<uintptr_t>(addr));
            cap_ = n;
        }
        return ptr_;
    }

private:
    T* ptr_ = nullptr;
    size_t cap_ = 0;
};

struct ScratchBuf {
    KiriBuf<float> x_f32;
    KiriBuf<float> x_rot_f32;
    KiriBuf<float> x_even;
    KiriBuf<float> x_odd;
    KiriBuf<float> x_gsum;
    KiriBuf<float> out_f32;
    KiriBuf<float> scales_f32;
    KiriBuf<float> zeros_f32;
    KiriBuf<float> bias_f32;
};

static ScratchBuf direct_scratch;
static ScratchBuf* bound_scratch = nullptr;

static inline float* ensure_vec(KiriBuf<float>& v, size_t n) {
    return v.ensure(n);
}
#else
static int detect_default_threads() {
    if (const char* env = std::getenv("KIRI_CPU_THREADS")) {
        char* end = nullptr;
        const long v = std::strtol(env, &end, 10);
        if (end && !*end && v >= 1 && v <= 64) return static_cast<int>(v);
    }
#if defined(__APPLE__)
    int pcores = 0;
    size_t len = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &len, nullptr, 0) == 0 && pcores > 0) {
        return std::min(pcores, 64);
    }
#endif
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) return 1;
    return std::min<int>(static_cast<int>(hw), 16);
}

class ThreadPool {
public:
    ThreadPool() : num_threads_(detect_default_threads()) {
        spawn_workers(num_threads_ - 1);
    }

    ~ThreadPool() {
        stop_workers();
    }

    int num_threads() const { return num_threads_.load(std::memory_order_relaxed); }

    void set_num_threads(int n) {
        if (n < 1) n = 1;
        if (n > 64) n = 64;
        std::lock_guard<std::mutex> lock(api_mutex_);
        if (n == num_threads_.load(std::memory_order_relaxed)) return;
        stop_workers();
        num_threads_.store(n, std::memory_order_relaxed);
        spawn_workers(n - 1);
    }

    // Parallel-for over [0, total_items) in chunked blocks of grain_size.
    // Calling thread executes chunk 0 while workers execute chunks 1..active-1.
    template <typename Fn>
    void parallel_for(int total_items, int min_items_per_thread, Fn&& fn) {
        int nt = num_threads_.load(std::memory_order_relaxed);
        if (nt <= 1 || total_items / 2 < min_items_per_thread) {
            fn(0, total_items);
            return;
        }
        int active = std::min(nt, std::max(1, total_items / std::max(1, min_items_per_thread)));
        if (active <= 1) {
            fn(0, total_items);
            return;
        }

        // A resize must never retire a worker that is part of an outstanding
        // job. Concurrent and nested submitters can do their own work serially.
        if (in_parallel_.load(std::memory_order_acquire)) {
            fn(0, total_items);
            return;
        }
        std::unique_lock<std::mutex> submit(api_mutex_, std::try_to_lock);
        if (!submit.owns_lock()) {
            fn(0, total_items);
            return;
        }
        // Thread count could have changed between the fast path and the lock.
        active = std::min(active, num_threads());
        in_parallel_.store(true, std::memory_order_release);
        int n_workers = active - 1;
        struct WorkCtx {
            int total_items;
            int active;
            std::remove_reference_t<Fn>* fn;
        };
        WorkCtx ctx{total_items, active, &fn};
        work_ctx_ = &ctx;
        work_trampoline_ = [](void* p, int tid) {
            auto* c = static_cast<WorkCtx*>(p);
            int base = c->total_items / c->active;
            int rem  = c->total_items % c->active;
            int start = tid * base + std::min(tid, rem);
            int end   = start + base + (tid < rem ? 1 : 0);
            if (start < end) (*c->fn)(start, end);
        };
        remaining_.store(n_workers, std::memory_order_relaxed);
        // Publish membership and generation atomically. An inactive worker may
        // skip entire generations and must never join one using a newer count.
        const uint64_t next_gen = (gen_.load(std::memory_order_relaxed) & ~worker_mask) + worker_mask + 1;
        gen_.store(next_gen | static_cast<uint64_t>(n_workers), std::memory_order_seq_cst);

        // Full seq_cst ordering guarantees we never miss a worker entering cv_.wait on ARM64.
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        // Caller runs tid == 0
        work_trampoline_(work_ctx_, 0);

        // Hybrid spin wait for workers to complete
        while (remaining_.load(std::memory_order_acquire) > 0) {
            cpu_relax();
        }

        work_trampoline_ = nullptr;
        work_ctx_ = nullptr;
        in_parallel_.store(false, std::memory_order_release);
    }

private:
    static KIRI_INLINE void cpu_relax() {
#if defined(_MSC_VER) && defined(_M_ARM64)
        __yield();
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    void spawn_workers(int count) {
        stop_.store(false, std::memory_order_release);
        sleeping_.store(0, std::memory_order_relaxed);
        uint64_t init_gen = gen_.load(std::memory_order_seq_cst);
        try {
            workers_.reserve(static_cast<size_t>(count));
            for (int tid = 1; tid <= count; ++tid) {
                workers_.emplace_back([this, tid, init_gen]() { worker_loop(tid, init_gen); });
            }
        } catch (...) {
            // A partial pool cannot honour the requested participant count.
            stop_workers();
            num_threads_.store(1, std::memory_order_relaxed);
        }
    }

    void stop_workers() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(worker_mask + 1, std::memory_order_seq_cst);
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    void worker_loop(int tid, uint64_t seen_gen) {
        // Short spin (~5-15us) before sleeping to keep wakeup low without starving other threads
        static constexpr int SPIN_ITERS = 4000;

        while (true) {
            int spin = 0;
            while (gen_.load(std::memory_order_acquire) == seen_gen) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (++spin < SPIN_ITERS) {
                    cpu_relax();
                } else {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.fetch_add(1, std::memory_order_seq_cst);
                    cv_.wait(lk, [&]() {
                        return gen_.load(std::memory_order_seq_cst) != seen_gen ||
                               stop_.load(std::memory_order_acquire);
                    });
                    sleeping_.fetch_sub(1, std::memory_order_release);
                    if (stop_.load(std::memory_order_acquire)) return;
                    break;
                }
            }
            seen_gen = gen_.load(std::memory_order_acquire);
            if (stop_.load(std::memory_order_acquire)) return;

            if (tid <= static_cast<int>(seen_gen & worker_mask)) {
                work_trampoline_(work_ctx_, tid);
                remaining_.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    std::atomic<int> num_threads_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> in_parallel_{false};
    std::atomic<uint64_t> gen_{0};
    static constexpr uint64_t worker_mask = 63;  // up to 64 threads including the caller
    std::atomic<int> remaining_{0};
    std::atomic<int> sleeping_{0};
    void (*work_trampoline_)(void*, int) = nullptr;
    void* work_ctx_ = nullptr;
    std::mutex mu_;
    std::mutex api_mutex_;
    std::condition_variable cv_;
    std::vector<std::thread> workers_;
};

static ThreadPool& get_pool() {
    static ThreadPool pool;
    return pool;
}

// ---------------------------------------------------------------------------
// Thread-local aligned scratch buffers (zero per-call malloc overhead)
// ---------------------------------------------------------------------------

struct ScratchBuf {
    std::vector<float> x_f32;
    std::vector<float> x_rot_f32;
    std::vector<float> x_even;
    std::vector<float> x_odd;
    std::vector<float> x_gsum;
    std::vector<float> out_f32;
    std::vector<float> scales_f32;
    std::vector<float> zeros_f32;
    std::vector<float> bias_f32;
    std::vector<float> e8_w_chunk;
    uint64_t* allocations = nullptr;
};

static thread_local ScratchBuf direct_scratch;
static thread_local ScratchBuf* bound_scratch = nullptr;

static inline float* ensure_vec(std::vector<float>& v, size_t n) {
    if (v.size() < n) {
        if (bound_scratch && bound_scratch->allocations && n > v.capacity()) {
            ++*bound_scratch->allocations;
        }
        v.resize(n);
    }
    return v.data();
}
#endif // defined(__wasm__)

// ---------------------------------------------------------------------------
// Standalone C calls reuse their local buffers. A graph binds the
// preallocated session buffers only for the duration of its run.
static ScratchBuf& active_scratch() {
    return bound_scratch ? *bound_scratch : direct_scratch;
}

ScratchScope::ScratchScope(ScratchBuf* storage, uint64_t& allocations) noexcept
    : previous(bound_scratch) {
    bound_scratch = storage;
#if !defined(__wasm__)
    storage->allocations = &allocations;
#else
    (void)allocations;
#endif
}

ScratchScope::~ScratchScope() {
#if !defined(__wasm__)
    bound_scratch->allocations = nullptr;
#endif
    bound_scratch = previous;
}

size_t scratch_bytes(const ScratchBuf& sb) noexcept {
    size_t elements = sb.x_f32.capacity() + sb.x_rot_f32.capacity() +
        sb.x_even.capacity() + sb.x_odd.capacity() + sb.x_gsum.capacity() +
        sb.out_f32.capacity() + sb.scales_f32.capacity() +
        sb.zeros_f32.capacity() + sb.bias_f32.capacity();
#if !defined(__wasm__)
    elements += sb.e8_w_chunk.capacity();
#endif
    return elements * sizeof(float);
}

void free_scratch(ScratchBuf* sb) noexcept {
#if defined(__wasm__)
    if (sb) {
        sb->x_f32.release();
        sb->x_rot_f32.release();
        sb->x_even.release();
        sb->x_odd.release();
        sb->x_gsum.release();
        sb->out_f32.release();
        sb->scales_f32.release();
        sb->zeros_f32.release();
        sb->bias_f32.release();
    }
#endif
    delete sb;
}

// Exact E8 Conway-Sloane Decode (k=3, 4 LUTs + k=5, 6 exact integer math)
// ---------------------------------------------------------------------------

// Exact tie-breaking offset a_tie * 2^19 = [1, 3, 9, 27, 81, 243, 729, 2187]
static constexpr int32_t KIRI_A_TIE_INT[8] = {1, 3, 9, 27, 81, 243, 729, 2187};
static constexpr double KIRI_A_TIE_F64[8] = {
    1.0 / 524288.0,   3.0 / 524288.0,   9.0 / 524288.0,   27.0 / 524288.0,
    81.0 / 524288.0,  243.0 / 524288.0, 729.0 / 524288.0, 2187.0 / 524288.0
};

static void cvp_d8_f64(const double x[8], double out[8]) {
    double r[8];
    double r_sum = 0.0;
    int best_i = 0;
    double best_abs = -1.0;
    double best_diff = 0.0;
    for (int i = 0; i < 8; ++i) {
        r[i] = kiri_nearbyint(x[i]);
        r_sum += r[i];
        double diff = x[i] - r[i];
        double ad = kiri_fabs(diff);
        if (ad > best_abs) {
            best_abs = ad;
            best_i = i;
            best_diff = diff;
        }
        out[i] = r[i];
    }
    bool odd = (r_sum - 2.0 * kiri_floor(r_sum * 0.5)) > 0.5;
    if (odd) {
        out[best_i] += (best_diff >= 0.0) ? 1.0 : -1.0;
    }
}

static void cvp_e8_f64(const double x[8], double out[8]) {
    double z0[8], z1[8], xm[8];
    for (int i = 0; i < 8; ++i) xm[i] = x[i] - 0.5;
    cvp_d8_f64(x, z0);
    cvp_d8_f64(xm, z1);
    double d0 = 0.0, d1 = 0.0;
    for (int i = 0; i < 8; ++i) {
        z1[i] += 0.5;
        double e0 = x[i] - z0[i];
        double e1 = x[i] - z1[i];
        d0 += e0 * e0;
        d1 += e1 * e1;
    }
    const double* win = (d0 <= d1) ? z0 : z1;
    for (int i = 0; i < 8; ++i) out[i] = win[i];
}

// Exact k=2 (e8_1p0 240-root + 16 inner-shell) 8 KB L1-resident float32 LUT,
// plus k=3 (32 KB) and k=4 (512 KB) procedural int8 LUTs storing 4 * u_i.
alignas(64) static float  g_e8_lut_k2_f32[256 * 8];
alignas(64) static int8_t g_e8_lut_k3[4096 * 8];
alignas(64) static int8_t g_e8_lut_k4[65536 * 8];
#if defined(__wasm__)
static bool g_e8_lut_k2_ready = false;
static bool g_e8_lut_k3_ready = false;
static bool g_e8_lut_k4_ready = false;
#else
static std::once_flag g_e8_lut_k2_once;
static std::once_flag g_e8_lut_k3_once;
static std::once_flag g_e8_lut_k4_once;
#endif

static void init_e8_lut_k2_f32() {
    // Matches kiri/seed_vq.py `_get_e8_1p0_lut()` bit-for-bit:
    //   0..111:   112 integer roots of E_8 (two entries +-1.0, six entries 0.0)
    //   112..239: 128 half-integer roots of E_8 ((+-0.5)^8, even minus count)
    //   240..255: 16 inner-shell signed axes (+-0.8 * e_i)
    // Exact RMS = sqrt((240 * 2.0 + 16 * 0.64) / 2048.0) = sqrt(490.24 / 2048.0)
    // inv_rms = 1.0 / 0.4892596447695232 = 2.0439045214515642
    static constexpr double INV_RMS = 2.0439045214515642;
    int idx = 0;

    // 112 integer roots
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 8; ++j) {
            for (int si = -1; si <= 1; si += 2) {
                for (int sj = -1; sj <= 1; sj += 2) {
                    float* dst = g_e8_lut_k2_f32 + idx * 8;
                    for (int d = 0; d < 8; ++d) dst[d] = 0.0f;
                    dst[i] = static_cast<float>(static_cast<double>(si) * INV_RMS);
                    dst[j] = static_cast<float>(static_cast<double>(sj) * INV_RMS);
                    ++idx;
                }
            }
        }
    }
    // 128 half-integer roots (even number of minus signs)
    for (int mask = 0; mask < 256; ++mask) {
        int cnt = 0;
        for (int b = 0; b < 8; ++b) cnt += (mask >> b) & 1;
        if ((cnt & 1) != 0) continue;
        float* dst = g_e8_lut_k2_f32 + idx * 8;
        for (int d = 0; d < 8; ++d) {
            double v = ((mask >> d) & 1) ? -0.5 : 0.5;
            dst[d] = static_cast<float>(v * INV_RMS);
        }
        ++idx;
    }
    // 16 inner-shell signed axes (+0.8, -0.8)
    for (int i = 0; i < 8; ++i) {
        for (int s = 0; s < 2; ++s) {
            float* dst = g_e8_lut_k2_f32 + idx * 8;
            for (int d = 0; d < 8; ++d) dst[d] = 0.0f;
            double v = (s == 0) ? 0.8 : -0.8;
            dst[i] = static_cast<float>(v * INV_RMS);
            ++idx;
        }
    }
}

static void init_e8_lut_k3() {
    static constexpr double b_tilde[8][8] = {
        { 2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        {-1.0, -1.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0, -2.0,  1.0,  3.0, -1.0, -1.0,  0.0,  0.0},
        { 1.0,  0.0,  2.0,  1.0,  1.0,  2.0,  0.0,  1.0},
        { 0.0,  0.0,  0.0, -2.0,  1.0,  1.0,  0.0,  0.0},
        { 1.0,  1.0,  1.0,  0.0,  2.0,  2.0,  0.0,  1.0},
        {-1.0, -1.0, -1.0, -1.0, -1.0, -2.0,  0.0, -1.0},
        { 0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5},
    };
    static constexpr int shifts[8] = {0, 1, 2, 3, 4, 6, 8, 10};
    static constexpr int masks[8]  = {1, 1, 1, 1, 3, 3, 3, 3};

    for (uint32_t code = 0; code < 4096; ++code) {
        double x[8];
        for (int j = 0; j < 8; ++j) x[j] = 0.25;
        for (int i = 0; i < 8; ++i) {
            double d = static_cast<double>((code >> shifts[i]) & masks[i]);
            for (int j = 0; j < 8; ++j) x[j] += d * b_tilde[i][j];
        }
        // phi_inv_3 = I_4 x [[-0.25, 0.25], [-0.25, -0.25]]
        double y[8];
        for (int p = 0; p < 4; ++p) {
            double s0 = x[2 * p]     - KIRI_A_TIE_F64[2 * p];
            double s1 = x[2 * p + 1] - KIRI_A_TIE_F64[2 * p + 1];
            y[2 * p]     = -0.25 * (s0 + s1);
            y[2 * p + 1] =  0.25 * (s0 - s1);
        }
        double q[8];
        cvp_e8_f64(y, q);
        // phi_3 = I_4 x [[-2, -2], [2, -2]]
        int8_t* dst = g_e8_lut_k3 + code * 8;
        for (int p = 0; p < 4; ++p) {
            double q0 = q[2 * p];
            double q1 = q[2 * p + 1];
            double u0 = x[2 * p]     - (-2.0 * q0 + 2.0 * q1);
            double u1 = x[2 * p + 1] - (-2.0 * q0 - 2.0 * q1);
            dst[2 * p]     = static_cast<int8_t>(kiri_llround(u0 * 4.0));
            dst[2 * p + 1] = static_cast<int8_t>(kiri_llround(u1 * 4.0));
        }
    }
}

static void init_e8_lut_k4() {
    for (uint32_t code = 0; code < 65536; ++code) {
        double d0 = static_cast<double>( code        & 3u);
        double d1 = static_cast<double>((code >>  2) & 3u);
        double d2 = static_cast<double>((code >>  4) & 3u);
        double d3 = static_cast<double>((code >>  6) & 3u);
        double d4 = static_cast<double>((code >>  8) & 3u);
        double d5 = static_cast<double>((code >> 10) & 3u);
        double d6 = static_cast<double>((code >> 12) & 3u);
        double d7 = static_cast<double>((code >> 14) & 3u);
        double base = 0.5 * d7 + 0.25;
        double x[8] = {
            2.0 * d0 - d1 + base,
            d1 - d2 + base,
            d2 - d3 + base,
            d3 - d4 + base,
            d4 - d5 + base,
            d5 - d6 + base,
            d6 + base,
            base,
        };
        double y[8];
        for (int i = 0; i < 8; ++i) y[i] = -0.25 * (x[i] - KIRI_A_TIE_F64[i]);
        double q[8];
        cvp_e8_f64(y, q);
        int8_t* dst = g_e8_lut_k4 + code * 8;
        for (int i = 0; i < 8; ++i) {
            double u = x[i] + 4.0 * q[i];
            dst[i] = static_cast<int8_t>(kiri_llround(u * 4.0));
        }
    }
}

static const float* ensure_e8_lut_k2_f32() {
#if defined(__wasm__)
    if (!g_e8_lut_k2_ready) {
        init_e8_lut_k2_f32();
        g_e8_lut_k2_ready = true;
    }
#else
    std::call_once(g_e8_lut_k2_once, init_e8_lut_k2_f32);
#endif
    return g_e8_lut_k2_f32;
}

static const int8_t* ensure_e8_lut_k3() {
#if defined(__wasm__)
    if (!g_e8_lut_k3_ready) {
        init_e8_lut_k3();
        g_e8_lut_k3_ready = true;
    }
#else
    std::call_once(g_e8_lut_k3_once, init_e8_lut_k3);
#endif
    return g_e8_lut_k3;
}

static const int8_t* ensure_e8_lut_k4() {
#if defined(__wasm__)
    if (!g_e8_lut_k4_ready) {
        init_e8_lut_k4();
        g_e8_lut_k4_ready = true;
    }
#else
    std::call_once(g_e8_lut_k4_once, init_e8_lut_k4);
#endif
    return g_e8_lut_k4;
}

// Exact integer Conway-Sloane for E8 with input Y = round(y * 2^22).
// Returns q2 = 2 * q (exact integers; all even for D8, all odd for D8+0.5).
// Matches cvp_e8_f64 bit-for-bit with zero floating-point operations!
#if KIRI_NEON
KIRI_INLINE void cvp_e8_scaled22_neon(
    int32x4_t y_lo, int32x4_t y_hi,
    int32x4_t& q2_lo, int32x4_t& q2_hi
) {
    static constexpr int32_t HALF = 1 << 21;
    static constexpr int32_t ONE  = 1 << 22;
    const int32x4_t v_half = vdupq_n_s32(HALF);
    const int32x4_t v_one  = vdupq_n_s32(ONE);
    const int32x4_t v_neg_one = vdupq_n_s32(-ONE);
    const int32x4_t v_tie0 = {7, 6, 5, 4};
    const int32x4_t v_tie1 = {3, 2, 1, 0};
    const int32x4_t v_idx0 = {0, 1, 2, 3};
    const int32x4_t v_idx1 = {4, 5, 6, 7};

    // Candidate 0: D8 (100% branchless parity flip)
    int32x4_t r0_lo = vshrq_n_s32(vaddq_s32(y_lo, v_half), 22);
    int32x4_t r0_hi = vshrq_n_s32(vaddq_s32(y_hi, v_half), 22);
    int32x4_t df0_lo = vsubq_s32(y_lo, vshlq_n_s32(r0_lo, 22));
    int32x4_t df0_hi = vsubq_s32(y_hi, vshlq_n_s32(r0_hi, 22));
    int32x4_t ad0_lo = vabsq_s32(df0_lo);
    int32x4_t ad0_hi = vabsq_s32(df0_hi);
    int64x2_t s0 = vmull_s32(vget_low_s32(df0_lo), vget_low_s32(df0_lo));
    s0 = vmlal_s32(s0, vget_high_s32(df0_lo), vget_high_s32(df0_lo));
    s0 = vmlal_s32(s0, vget_low_s32(df0_hi), vget_low_s32(df0_hi));
    s0 = vmlal_s32(s0, vget_high_s32(df0_hi), vget_high_s32(df0_hi));
    int64_t d0 = vaddvq_s64(s0);
    {
        int32_t par = vaddvq_s32(vaddq_s32(r0_lo, r0_hi)) & 1;
        int32x4_t k0 = vorrq_s32(vshlq_n_s32(ad0_lo, 3), v_tie0);
        int32x4_t k1 = vorrq_s32(vshlq_n_s32(ad0_hi, 3), v_tie1);
        int32_t best = vmaxvq_s32(vmaxq_s32(k0, k1));
        int32_t old_ad = best >> 3;
        d0 += par ? (static_cast<int64_t>(ONE) * static_cast<int64_t>(ONE - 2 * old_ad)) : 0;
        int32x4_t v_idx = vdupq_n_s32(par ? (7 - (best & 7)) : -1);
        uint32x4_t m_lo = vceqq_s32(v_idx0, v_idx);
        uint32x4_t m_hi = vceqq_s32(v_idx1, v_idx);
        int32x4_t st_lo = vbslq_s32(vcgeq_s32(df0_lo, vdupq_n_s32(0)), vdupq_n_s32(1), vdupq_n_s32(-1));
        int32x4_t st_hi = vbslq_s32(vcgeq_s32(df0_hi, vdupq_n_s32(0)), vdupq_n_s32(1), vdupq_n_s32(-1));
        r0_lo = vaddq_s32(r0_lo, vandq_s32(st_lo, vreinterpretq_s32_u32(m_lo)));
        r0_hi = vaddq_s32(r0_hi, vandq_s32(st_hi, vreinterpretq_s32_u32(m_hi)));
    }

    // Candidate 1: D8 + 0.5 (100% branchless parity flip)
    int32x4_t y1_lo = vsubq_s32(y_lo, v_half);
    int32x4_t y1_hi = vsubq_s32(y_hi, v_half);
    int32x4_t r1_lo = vshrq_n_s32(y_lo, 22);
    int32x4_t r1_hi = vshrq_n_s32(y_hi, 22);
    int32x4_t df1_lo = vsubq_s32(y1_lo, vshlq_n_s32(r1_lo, 22));
    int32x4_t df1_hi = vsubq_s32(y1_hi, vshlq_n_s32(r1_hi, 22));
    int32x4_t ad1_lo = vabsq_s32(df1_lo);
    int32x4_t ad1_hi = vabsq_s32(df1_hi);
    int64x2_t s1 = vmull_s32(vget_low_s32(df1_lo), vget_low_s32(df1_lo));
    s1 = vmlal_s32(s1, vget_high_s32(df1_lo), vget_high_s32(df1_lo));
    s1 = vmlal_s32(s1, vget_low_s32(df1_hi), vget_low_s32(df1_hi));
    s1 = vmlal_s32(s1, vget_high_s32(df1_hi), vget_high_s32(df1_hi));
    int64_t d1 = vaddvq_s64(s1);
    {
        int32_t par = vaddvq_s32(vaddq_s32(r1_lo, r1_hi)) & 1;
        int32x4_t k0 = vorrq_s32(vshlq_n_s32(ad1_lo, 3), v_tie0);
        int32x4_t k1 = vorrq_s32(vshlq_n_s32(ad1_hi, 3), v_tie1);
        int32_t best = vmaxvq_s32(vmaxq_s32(k0, k1));
        int32_t old_ad = best >> 3;
        d1 += par ? (static_cast<int64_t>(ONE) * static_cast<int64_t>(ONE - 2 * old_ad)) : 0;
        int32x4_t v_idx = vdupq_n_s32(par ? (7 - (best & 7)) : -1);
        uint32x4_t m_lo = vceqq_s32(v_idx0, v_idx);
        uint32x4_t m_hi = vceqq_s32(v_idx1, v_idx);
        int32x4_t st_lo = vbslq_s32(vcgeq_s32(df1_lo, vdupq_n_s32(0)), vdupq_n_s32(1), vdupq_n_s32(-1));
        int32x4_t st_hi = vbslq_s32(vcgeq_s32(df1_hi, vdupq_n_s32(0)), vdupq_n_s32(1), vdupq_n_s32(-1));
        r1_lo = vaddq_s32(r1_lo, vandq_s32(st_lo, vreinterpretq_s32_u32(m_lo)));
        r1_hi = vaddq_s32(r1_hi, vandq_s32(st_hi, vreinterpretq_s32_u32(m_hi)));
    }
    (void)v_one;
    (void)v_neg_one;

    uint32x4_t win0 = vdupq_n_u32((d0 <= d1) ? 0xFFFFFFFFu : 0u);
    q2_lo = vbslq_s32(win0, vshlq_n_s32(r0_lo, 1), vaddq_s32(vshlq_n_s32(r1_lo, 1), vdupq_n_s32(1)));
    q2_hi = vbslq_s32(win0, vshlq_n_s32(r0_hi, 1), vaddq_s32(vshlq_n_s32(r1_hi, 1), vdupq_n_s32(1)));
}
#endif

KIRI_INLINE void cvp_e8_scaled22(const int32_t Y[8], int32_t q2[8]) {
#if KIRI_NEON
    int32x4_t ql, qh;
    cvp_e8_scaled22_neon(vld1q_s32(Y), vld1q_s32(Y + 4), ql, qh);
    vst1q_s32(q2, ql);
    vst1q_s32(q2 + 4, qh);
    return;
#endif
    static constexpr int32_t HALF = 1 << 21;
    static constexpr int32_t ONE  = 1 << 22;

    // Candidate 0: D8
    int32_t r0[8], diff0[8];
    int32_t par0 = 0;
    int idx0 = 0;
    int32_t max_a0 = -1;
    int64_t d0 = 0;
    for (int i = 0; i < 8; ++i) {
        int32_t r = (Y[i] + HALF) >> 22;
        int32_t df = Y[i] - (r << 22);
        r0[i] = r;
        diff0[i] = df;
        par0 += r;
        int32_t ad = (df >= 0) ? df : -df;
        if (ad > max_a0) { max_a0 = ad; idx0 = i; }
        d0 += static_cast<int64_t>(df) * df;
    }
    if (par0 & 1) {
        int32_t step = (diff0[idx0] >= 0) ? 1 : -1;
        int32_t old_df = diff0[idx0];
        int32_t new_df = old_df - step * ONE;
        d0 += static_cast<int64_t>(new_df) * new_df - static_cast<int64_t>(old_df) * old_df;
        r0[idx0] += step;
    }

    // Candidate 1: D8 + 0.5
    int32_t r1[8], diff1[8];
    int32_t par1 = 0;
    int idx1 = 0;
    int32_t max_a1 = -1;
    int64_t d1 = 0;
    for (int i = 0; i < 8; ++i) {
        int32_t y1 = Y[i] - HALF;
        int32_t r = (y1 + HALF) >> 22; // == Y[i] >> 22
        int32_t df = y1 - (r << 22);
        r1[i] = r;
        diff1[i] = df;
        par1 += r;
        int32_t ad = (df >= 0) ? df : -df;
        if (ad > max_a1) { max_a1 = ad; idx1 = i; }
        d1 += static_cast<int64_t>(df) * df;
    }
    if (par1 & 1) {
        int32_t step = (diff1[idx1] >= 0) ? 1 : -1;
        int32_t old_df = diff1[idx1];
        int32_t new_df = old_df - step * ONE;
        d1 += static_cast<int64_t>(new_df) * new_df - static_cast<int64_t>(old_df) * old_df;
        r1[idx1] += step;
    }

    if (d0 <= d1) {
        for (int i = 0; i < 8; ++i) q2[i] = r0[i] << 1;
    } else {
        for (int i = 0; i < 8; ++i) q2[i] = (r1[i] << 1) + 1;
    }
}

// Exact algebraic decode for k=5 (20-bit code) -> int8_t u4[8] = 4 * u
KIRI_INLINE void decode_e8_k5_i8(uint32_t code, int8_t u4[8]) {
    int32_t d0 = static_cast<int32_t>( code        & 3u);
    int32_t d1 = static_cast<int32_t>((code >>  2) & 3u);
    int32_t d2 = static_cast<int32_t>((code >>  4) & 3u);
    int32_t d3 = static_cast<int32_t>((code >>  6) & 3u);
    int32_t d4 = static_cast<int32_t>((code >>  8) & 7u);
    int32_t d5 = static_cast<int32_t>((code >> 11) & 7u);
    int32_t d6 = static_cast<int32_t>((code >> 14) & 7u);
    int32_t d7 = static_cast<int32_t>((code >> 17) & 7u);

    // 4 * (digits @ b_tilde_k5 + 0.25) = 1 + 2 * (digits @ (2 * b_tilde_k5))
    int32_t x4[8];
    x4[0] = 1 + 2 * (-2 * d1 + d6);
    x4[1] = 1 + 2 * ( 4 * d0 + 2 * d1 - 4 * d2 - 2 * d3 + d6);
    x4[2] = 1 + 2 * ( 2 * d1 + 2 * d2 + 2 * d3 + d6);
    x4[3] = 1 + 2 * (-2 * d1 + 2 * d2 - 4 * d3 + 8 * d4 - 6 * d5 - 3 * d6 - 2 * d7);
    x4[4] = 1 + 2 * (-2 * d2 + 4 * d3 - 10 * d4 + 6 * d5 + 5 * d6 + 2 * d7);
    x4[5] = 1 + 2 * ( 2 * d2 - 2 * d3 + 6 * d4 - 2 * d5 + d6);
    x4[6] = 1 + 2 * ( 2 * d3 - 4 * d4 + 2 * d5 + d6);
    x4[7] = 1 + 2 * (d6);

    int32_t Y[8];
    for (int p = 0; p < 4; ++p) {
        int32_t s0 = (x4[2 * p]     << 17) - KIRI_A_TIE_INT[2 * p];
        int32_t s1 = (x4[2 * p + 1] << 17) - KIRI_A_TIE_INT[2 * p + 1];
        Y[2 * p]     = s1 - s0;
        Y[2 * p + 1] = -(s0 + s1);
    }

    int32_t q2[8];
    cvp_e8_scaled22(Y, q2);

    for (int p = 0; p < 4; ++p) {
        int32_t q0 = q2[2 * p];
        int32_t q1 = q2[2 * p + 1];
        u4[2 * p]     = static_cast<int8_t>(x4[2 * p]     + 8 * (q0 + q1));
        u4[2 * p + 1] = static_cast<int8_t>(x4[2 * p + 1] - 8 * (q0 - q1));
    }
}

// Exact algebraic decode for k=6 (24-bit code) -> int8_t u4[8] = 4 * u
KIRI_INLINE void decode_e8_k6_i8(uint32_t code, int8_t u4[8]) {
    int32_t d0 = static_cast<int32_t>( code        & 7u);
    int32_t d1 = static_cast<int32_t>((code >>  3) & 7u);
    int32_t d2 = static_cast<int32_t>((code >>  6) & 7u);
    int32_t d3 = static_cast<int32_t>((code >>  9) & 7u);
    int32_t d4 = static_cast<int32_t>((code >> 12) & 7u);
    int32_t d5 = static_cast<int32_t>((code >> 15) & 7u);
    int32_t d6 = static_cast<int32_t>((code >> 18) & 7u);
    int32_t d7 = static_cast<int32_t>((code >> 21) & 7u);

    int32_t t7 = (d7 << 1) + 1;
    int32_t x4[8] = {
        (d0 << 3) - (d1 << 2) + t7,
        (d1 << 2) - (d2 << 2) + t7,
        (d2 << 2) - (d3 << 2) + t7,
        (d3 << 2) - (d4 << 2) + t7,
        (d4 << 2) - (d5 << 2) + t7,
        (d5 << 2) - (d6 << 2) + t7,
        (d6 << 2) + t7,
        t7,
    };

    int32_t Y[8];
    for (int p = 0; p < 4; ++p) {
        int32_t s0 = (x4[2 * p]     << 17) - KIRI_A_TIE_INT[2 * p];
        int32_t s1 = (x4[2 * p + 1] << 17) - KIRI_A_TIE_INT[2 * p + 1];
        Y[2 * p]     = s1;
        Y[2 * p + 1] = -s0;
    }

    int32_t q2[8];
    cvp_e8_scaled22(Y, q2);

    for (int p = 0; p < 4; ++p) {
        u4[2 * p]     = static_cast<int8_t>(x4[2 * p]     + (q2[2 * p + 1] << 4));
        u4[2 * p + 1] = static_cast<int8_t>(x4[2 * p + 1] - (q2[2 * p]     << 4));
    }
}

// ---------------------------------------------------------------------------
// SIMD dot-product helpers (8 int8 weights x float x)
// ---------------------------------------------------------------------------

#if KIRI_NEON
KIRI_INLINE float hsum_f32x4(float32x4_t v) {
    return vaddvq_f32(v);
}

KIRI_INLINE void load_i8x8_to_f32x4x2(const int8_t* p, float32x4_t& w0, float32x4_t& w1) {
    int8x8_t q8 = vld1_s8(p);
    int16x8_t q16 = vmovl_s8(q8);
    w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
    w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
}

KIRI_INLINE void load_u8x16_split_to_f32x4x4(
    const uint8_t* p,
    float32x4_t& w0, float32x4_t& w1,
    float32x4_t& w2, float32x4_t& w3
) {
    uint8x16_t u8 = vld1q_u8(p);
    uint16x8_t u16_lo = vmovl_u8(vget_low_u8(u8));
    uint16x8_t u16_hi = vmovl_u8(vget_high_u8(u8));
    w0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_lo)));
    w1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_lo)));
    w2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_hi)));
    w3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_hi)));
}
#endif

#if KIRI_AVX2 || KIRI_AUTO_AVX2
KIRI_AVX_TARGET KIRI_INLINE float hsum_m256(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    __m128 s2 = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(s2, s2);
    return _mm_cvtss_f32(_mm_add_ss(s2, sh));
}

KIRI_AVX_TARGET KIRI_INLINE __m256 load_i8x8_to_m256(const int8_t* p) {
    __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    __m256i q32 = _mm256_cvtepi8_epi32(q8);
    return _mm256_cvtepi32_ps(q32);
}
#endif

#if KIRI_WASM_SIMD128
KIRI_INLINE float hsum_v128_f32(v128_t v) {
    v128_t shuf = wasm_i32x4_shuffle(v, v, 2, 3, 0, 1);
    v128_t s = wasm_f32x4_add(v, shuf);
    v128_t shuf2 = wasm_i32x4_shuffle(s, s, 1, 0, 3, 2);
    return wasm_f32x4_extract_lane(wasm_f32x4_add(s, shuf2), 0);
}

KIRI_INLINE void load_i8x8_to_f32x4x2_wasm(const int8_t* p, v128_t& w0, v128_t& w1) {
    v128_t q8 = wasm_v128_load64_zero(p);
    v128_t q16 = wasm_i16x8_extend_low_i8x16(q8);
    w0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(q16));
    w1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(q16));
}
#endif

// ---------------------------------------------------------------------------
// Precompute x_f32, optional even/odd split (W4), optional group sums (asym)
// ---------------------------------------------------------------------------

static void prepare_x_split_w4(const float* x_f32, int M, int K, float* x_even, float* x_odd) {
    int K_pair = K / 2;
    int K_half = (K + 1) / 2;
    for (int m = 0; m < M; ++m) {
        const float* xr = x_f32 + static_cast<size_t>(m) * K;
        float* xe = x_even + static_cast<size_t>(m) * K_half;
        float* xo = x_odd  + static_cast<size_t>(m) * K_half;
        int j = 0;
#if KIRI_NEON
        for (; j + 4 <= K_pair; j += 4) {
            float32x4x2_t v = vld2q_f32(xr + 2 * j);
            vst1q_f32(xe + j, v.val[0]);
            vst1q_f32(xo + j, v.val[1]);
        }
#endif
        for (; j < K_pair; ++j) {
            xe[j] = xr[2 * j];
            xo[j] = xr[2 * j + 1];
        }
        if (K & 1) {
            xe[K_pair] = xr[2 * K_pair];
            xo[K_pair] = 0.0f;
        }
    }
}

static void compute_x_group_sums(const float* x_f32, int M, int K, int g, int n_g, float* x_gsum) {
    for (int m = 0; m < M; ++m) {
        const float* xr = x_f32 + static_cast<size_t>(m) * K;
        float* xg = x_gsum + static_cast<size_t>(m) * n_g;
        for (int gi = 0; gi < n_g; ++gi) {
            int c0 = gi * g;
            int c1 = kiri_min(K, c0 + g);
            double s = 0.0;
            for (int j = c0; j < c1; ++j) s += static_cast<double>(xr[j]);
            xg[gi] = static_cast<float>(s);
        }
    }
}

// Helper to load one row of scales/zeros for group gi with W4/W8 clamping
KIRI_INLINE float load_scale_clamped(const void* scales, int s_dtype, size_t idx, float min_s) {
    float s = read_val_f32(scales, s_dtype, idx);
    return (s > min_s) ? s : min_s;
}

static void load_params_f32(
    const void* scales, int s_dtype, size_t n_sc, float min_s, bool do_clamp, float* dst_s,
    const void* zeros, int z_dtype, size_t n_zp, float* dst_z,
    const void* bias, int b_dtype, size_t n_b, float* dst_b
) {
    if (scales && dst_s) {
#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
        if (s_dtype == DT_F16 && do_clamp && use_avx2) {
            load_f16_avx2(static_cast<const uint16_t*>(scales), dst_s, n_sc, min_s);
        } else
#endif
        if (s_dtype == DT_F32 && !do_clamp) {
            kiri_memcpy(dst_s, scales, n_sc * sizeof(float));
        } else {
            convert_to_f32(scales, s_dtype, dst_s, n_sc);
            if (do_clamp) {
                for (size_t i = 0; i < n_sc; ++i) {
                    if (dst_s[i] < min_s) dst_s[i] = min_s;
                }
            }
        }
    }
    if (zeros && dst_z && n_zp > 0) {
        if (z_dtype == DT_I8) {
            const int8_t* zp = static_cast<const int8_t*>(zeros);
            for (size_t i = 0; i < n_zp; ++i) dst_z[i] = static_cast<float>(zp[i]);
        } else {
            convert_to_f32(zeros, z_dtype, dst_z, n_zp);
        }
    }
    if (bias && dst_b && n_b > 0) {
        convert_to_f32(bias, b_dtype, dst_b, n_b);
    }
}

// ---------------------------------------------------------------------------
// W4 Packed INT4 Kernels
//   qweight_packed: uint8[N, ceil(K/2)]
//   even j -> byte & 0x0F, odd j -> (byte >> 4) & 0x0F
//   symmetric: q = nibble - 8, w = q * s
//   asymmetric: q = nibble, w = (q - zp) * s -> s * (sum(x*q) - zp * x_gsum)
// ---------------------------------------------------------------------------

#if KIRI_AVX2 || KIRI_AUTO_AVX2
// Reduce the same lane pairs as hsum_m256 for four independent rows.
KIRI_AVX_TARGET KIRI_INLINE __m128 hsum_four_avx2(const __m256 v[4]) {
    __m128 s[4];
    for (int i = 0; i < 4; ++i)
        s[i] = _mm_add_ps(_mm256_castps256_ps128(v[i]), _mm256_extractf128_ps(v[i], 1));
    return _mm_hadd_ps(_mm_hadd_ps(s[0], s[1]), _mm_hadd_ps(s[2], s[3]));
}

// Process all groups of four output rows with one dispatch. Packed W4 shares
// even/odd inputs across rows; W8 uses the input in its original order.
template <bool W4, bool SYM>
static KIRI_AVX_TARGET void quant_gemv_rows4_avx2(
    int row_bytes, int group_bytes, int n_g, const void* weights,
    const float* sc, const float* zp, const float* bias,
    const float* x, const float* x_odd, const float* x_gsum, float* out
) {
    const auto* q = static_cast<const uint8_t*>(weights);
    // The caller checks that the row and group sizes are multiples of eight bytes.
    __m128 totals = bias ? _mm_loadu_ps(bias) : _mm_setzero_ps();
    int p = 0;
    for (int gi = 0; gi < n_g; ++gi) {
        const int end = p + kiri_min(group_bytes, row_bytes - p);
        __m256 v[4] = {};
        for (; p < end; p += 8) {
            __m256 xe = _mm256_loadu_ps(x + p);
            for (int r = 0; r < 4; ++r) {
                const uint8_t* src = q + static_cast<size_t>(r) * row_bytes + p;
                if constexpr (W4) {
                    const __m128i mask = _mm_set1_epi8(15);
                    __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src));
                    __m128i lo = _mm_and_si128(raw, mask);
                    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
                    if constexpr (SYM) {
                        lo = _mm_sub_epi8(lo, _mm_set1_epi8(8));
                        hi = _mm_sub_epi8(hi, _mm_set1_epi8(8));
                    }
                    v[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), xe, v[r]);
                    v[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),
                                           _mm256_loadu_ps(x_odd + p), v[r]);
                } else {
                    __m256 w = load_i8x8_to_m256(reinterpret_cast<const int8_t*>(src));
                    v[r] = _mm256_fmadd_ps(w, xe, v[r]);
                }
            }
        }
        __m128 sums = hsum_four_avx2(v);
        if constexpr (!SYM) {
            __m128 z = _mm_setr_ps(zp[gi], zp[n_g + gi], zp[2 * n_g + gi], zp[3 * n_g + gi]);
            sums = _mm_sub_ps(sums, _mm_mul_ps(z, _mm_set1_ps(x_gsum[gi])));
        }
        __m128 scales = _mm_setr_ps(sc[gi], sc[n_g + gi], sc[2 * n_g + gi], sc[3 * n_g + gi]);
        totals = _mm_fmadd_ps(sums, scales, totals);
    }
    _mm_storeu_ps(out, totals);
}

template <bool SYM>
static KIRI_AVX_TARGET inline void w4_dot_avx2(
    const uint8_t* row_p, const float* x_even, const float* x_odd, int& p, int pe, float& acc
) {
    __m256 acc0 = _mm256_setzero_ps();
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi32(8);
    for (; p + 8 <= pe; p += 8) {
        __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row_p + p));
        __m128i lo_u = _mm_and_si128(raw, m0f);
        __m128i hi_u = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
        __m256i lo32 = _mm256_cvtepu8_epi32(lo_u);
        __m256i hi32 = _mm256_cvtepu8_epi32(hi_u);
        if constexpr (SYM) {
            lo32 = _mm256_sub_epi32(lo32, eight);
            hi32 = _mm256_sub_epi32(hi32, eight);
        }
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo32), _mm256_loadu_ps(x_even + p), acc0);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi32), _mm256_loadu_ps(x_odd + p), acc0);
    }
    acc += hsum_m256(acc0);
}
#endif

template <bool SYM>
KIRI_INLINE void w4_group_dot_1x1(
    const uint8_t* KIRI_RESTRICT row_p,
    const float* KIRI_RESTRICT x_even,
    const float* KIRI_RESTRICT x_odd,
    const float* KIRI_RESTRICT x_row,
    int c0, int c1,
    float& acc
) {
    int j = c0;
    if (j & 1) {
        uint8_t q = (row_p[j >> 1] >> 4) & 0x0Fu;
        float qf = SYM ? static_cast<float>(static_cast<int>(q) - 8) : static_cast<float>(q);
        acc += x_row[j] * qf;
        ++j;
    }
    int pair_end = c1 & ~1;
    int p = j >> 1;
    int pe = pair_end >> 1;
#if KIRI_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const int8x16_t eight = vdupq_n_s8(8);
    for (; p + 16 <= pe; p += 16) {
        KIRI_PREFETCH(row_p + p + 128);
        uint8x16_t raw = vld1q_u8(row_p + p);
        uint8x16_t lo_u = vandq_u8(raw, mask0f);
        uint8x16_t hi_u = vshrq_n_u8(raw, 4);
        if constexpr (SYM) {
            int8x16_t lo_s = vsubq_s8(vreinterpretq_s8_u8(lo_u), eight);
            int8x16_t hi_s = vsubq_s8(vreinterpretq_s8_u8(hi_u), eight);
            int16x8_t lo16a = vmovl_s8(vget_low_s8(lo_s));
            int16x8_t lo16b = vmovl_s8(vget_high_s8(lo_s));
            int16x8_t hi16a = vmovl_s8(vget_low_s8(hi_s));
            int16x8_t hi16b = vmovl_s8(vget_high_s8(hi_s));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16a))),  vld1q_f32(x_even + p));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16a))), vld1q_f32(x_even + p + 4));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16b))),  vld1q_f32(x_even + p + 8));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16b))), vld1q_f32(x_even + p + 12));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16a))),  vld1q_f32(x_odd + p));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16a))), vld1q_f32(x_odd + p + 4));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16b))),  vld1q_f32(x_odd + p + 8));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16b))), vld1q_f32(x_odd + p + 12));
        } else {
            uint16x8_t lo16a = vmovl_u8(vget_low_u8(lo_u));
            uint16x8_t lo16b = vmovl_u8(vget_high_u8(lo_u));
            uint16x8_t hi16a = vmovl_u8(vget_low_u8(hi_u));
            uint16x8_t hi16b = vmovl_u8(vget_high_u8(hi_u));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16a))),  vld1q_f32(x_even + p));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16a))), vld1q_f32(x_even + p + 4));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16b))),  vld1q_f32(x_even + p + 8));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16b))), vld1q_f32(x_even + p + 12));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16a))),  vld1q_f32(x_odd + p));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16a))), vld1q_f32(x_odd + p + 4));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16b))),  vld1q_f32(x_odd + p + 8));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16b))), vld1q_f32(x_odd + p + 12));
        }
    }
    for (; p + 8 <= pe; p += 8) {
        uint8x8_t raw = vld1_u8(row_p + p);
        uint8x8_t lo_u = vand_u8(raw, vdup_n_u8(0x0Fu));
        uint8x8_t hi_u = vshr_n_u8(raw, 4);
        if constexpr (SYM) {
            int8x8_t lo_s = vsub_s8(vreinterpret_s8_u8(lo_u), vdup_n_s8(8));
            int8x8_t hi_s = vsub_s8(vreinterpret_s8_u8(hi_u), vdup_n_s8(8));
            int16x8_t lo16 = vmovl_s8(lo_s);
            int16x8_t hi16 = vmovl_s8(hi_s);
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vld1q_f32(x_even + p));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vld1q_f32(x_even + p + 4));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vld1q_f32(x_odd + p));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vld1q_f32(x_odd + p + 4));
        } else {
            uint16x8_t lo16 = vmovl_u8(lo_u);
            uint16x8_t hi16 = vmovl_u8(hi_u);
            acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),  vld1q_f32(x_even + p));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), vld1q_f32(x_even + p + 4));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),  vld1q_f32(x_odd + p));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), vld1q_f32(x_odd + p + 4));
        }
    }
    acc += hsum_f32x4(vaddq_f32(acc0, acc1));
#elif KIRI_AVX2 || KIRI_AUTO_AVX2
    if (use_avx2) w4_dot_avx2<SYM>(row_p, x_even, x_odd, p, pe, acc);
#elif KIRI_WASM_SIMD128
    v128_t acc0 = wasm_f32x4_splat(0.0f);
    v128_t acc1 = wasm_f32x4_splat(0.0f);
    const v128_t m0f = wasm_i8x16_splat(0x0F);
    const v128_t eight = wasm_i32x4_splat(8);
    for (; p + 8 <= pe; p += 8) {
        v128_t raw = wasm_v128_load64_zero(row_p + p);
        v128_t lo_u = wasm_v128_and(raw, m0f);
        v128_t hi_u = wasm_u8x16_shr(raw, 4);
        v128_t lo16 = wasm_u16x8_extend_low_u8x16(lo_u);
        v128_t hi16 = wasm_u16x8_extend_low_u8x16(hi_u);
        v128_t lo32a = wasm_u32x4_extend_low_u16x8(lo16);
        v128_t lo32b = wasm_u32x4_extend_high_u16x8(lo16);
        v128_t hi32a = wasm_u32x4_extend_low_u16x8(hi16);
        v128_t hi32b = wasm_u32x4_extend_high_u16x8(hi16);
        if constexpr (SYM) {
            lo32a = wasm_i32x4_sub(lo32a, eight);
            lo32b = wasm_i32x4_sub(lo32b, eight);
            hi32a = wasm_i32x4_sub(hi32a, eight);
            hi32b = wasm_i32x4_sub(hi32b, eight);
        }
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(lo32a), wasm_v128_load(x_even + p)));
        acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(lo32b), wasm_v128_load(x_even + p + 4)));
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(hi32a), wasm_v128_load(x_odd + p)));
        acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(hi32b), wasm_v128_load(x_odd + p + 4)));
    }
    acc += hsum_v128_f32(wasm_f32x4_add(acc0, acc1));
#endif
    for (; p < pe; ++p) {
        uint8_t b = row_p[p];
        int q0 = static_cast<int>(b & 0x0Fu);
        int q1 = static_cast<int>(b >> 4);
        if constexpr (SYM) { q0 -= 8; q1 -= 8; }
        acc += x_even[p] * static_cast<float>(q0) + x_odd[p] * static_cast<float>(q1);
    }
    if (c1 & 1) {
        uint8_t q = row_p[c1 >> 1] & 0x0Fu;
        float qf = SYM ? static_cast<float>(static_cast<int>(q) - 8) : static_cast<float>(q);
        acc += x_row[c1 - 1] * qf;
    }
}

// MR=4 GEMV for W4 (4 output rows simultaneously sharing x loads)
template <bool SYM>
static void w4_gemv_rows4(
    int n0, int K, int K_packed, int g, int n_g,
    const uint8_t* KIRI_RESTRICT qp,
    const float* KIRI_RESTRICT sc,
    const float* KIRI_RESTRICT zp,
    const float* KIRI_RESTRICT bias,
    const float* KIRI_RESTRICT x_even,
    const float* KIRI_RESTRICT x_odd,
    const float* KIRI_RESTRICT x_row,
    const float* KIRI_RESTRICT x_gsum,
    float* KIRI_RESTRICT out
) {
#if KIRI_AVX2 || KIRI_AUTO_AVX2
    if (use_avx2 && ((K | g) & 15) == 0) {
        const size_t row = static_cast<size_t>(n0);
        quant_gemv_rows4_avx2<true, SYM>(
            K_packed, g / 2, n_g, qp + row * K_packed, sc + row * n_g,
            SYM ? nullptr : zp + row * n_g, bias ? bias + n0 : nullptr, x_even, x_odd, x_gsum, out + n0);
        return;
    }
#endif
    const uint8_t* p0 = qp + static_cast<size_t>(n0 + 0) * K_packed;
    const uint8_t* p1 = qp + static_cast<size_t>(n0 + 1) * K_packed;
    const uint8_t* p2 = qp + static_cast<size_t>(n0 + 2) * K_packed;
    const uint8_t* p3 = qp + static_cast<size_t>(n0 + 3) * K_packed;

    float tot0 = bias ? bias[n0 + 0] : 0.0f;
    float tot1 = bias ? bias[n0 + 1] : 0.0f;
    float tot2 = bias ? bias[n0 + 2] : 0.0f;
    float tot3 = bias ? bias[n0 + 3] : 0.0f;

    for (int gi = 0; gi < n_g; ++gi) {
        int c0 = gi * g;
        int c1 = kiri_min(K, c0 + g);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#if KIRI_NEON
        if ((c0 & 1) == 0 && (c1 & 1) == 0) {
            int p = c0 >> 1;
            int pe = c1 >> 1;
            float32x4_t v0a = vdupq_n_f32(0.0f), v0b = vdupq_n_f32(0.0f);
            float32x4_t v1a = vdupq_n_f32(0.0f), v1b = vdupq_n_f32(0.0f);
            float32x4_t v2a = vdupq_n_f32(0.0f), v2b = vdupq_n_f32(0.0f);
            float32x4_t v3a = vdupq_n_f32(0.0f), v3b = vdupq_n_f32(0.0f);
            const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
            const int8x16_t eight = vdupq_n_s8(8);

            for (; p + 16 <= pe; p += 16) {
                if ((p & 63) == 0) {
                    KIRI_PREFETCH(p0 + p + 192);
                    KIRI_PREFETCH(p1 + p + 192);
                    KIRI_PREFETCH(p2 + p + 192);
                    KIRI_PREFETCH(p3 + p + 192);
                }
                float32x4_t xe0 = vld1q_f32(x_even + p);
                float32x4_t xe1 = vld1q_f32(x_even + p + 4);
                float32x4_t xe2 = vld1q_f32(x_even + p + 8);
                float32x4_t xe3 = vld1q_f32(x_even + p + 12);
                float32x4_t xo0 = vld1q_f32(x_odd + p);
                float32x4_t xo1 = vld1q_f32(x_odd + p + 4);
                float32x4_t xo2 = vld1q_f32(x_odd + p + 8);
                float32x4_t xo3 = vld1q_f32(x_odd + p + 12);

                #define KIRI_W4_ROW(PP, VVA, VVB) do { \
                    uint8x16_t raw = vld1q_u8((PP) + p); \
                    uint8x16_t lo_u = vandq_u8(raw, mask0f); \
                    uint8x16_t hi_u = vshrq_n_u8(raw, 4); \
                    if constexpr (SYM) { \
                        int8x16_t ls = vsubq_s8(vreinterpretq_s8_u8(lo_u), eight); \
                        int8x16_t hs = vsubq_s8(vreinterpretq_s8_u8(hi_u), eight); \
                        int16x8_t la = vmovl_s8(vget_low_s8(ls)); \
                        int16x8_t lb = vmovl_s8(vget_high_s8(ls)); \
                        int16x8_t ha = vmovl_s8(vget_low_s8(hs)); \
                        int16x8_t hb = vmovl_s8(vget_high_s8(hs)); \
                        VVA = vfmaq_f32(VVA, vcvtq_f32_s32(vmovl_s16(vget_low_s16(la))),  xe0); \
                        VVB = vfmaq_f32(VVB, vcvtq_f32_s32(vmovl_s16(vget_high_s16(la))), xe1); \
                        VVA = vfmaq_f32(VVA, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lb))),  xe2); \
                        VVB = vfmaq_f32(VVB, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lb))), xe3); \
                        VVA = vfmaq_f32(VVA, vcvtq_f32_s32(vmovl_s16(vget_low_s16(ha))),  xo0); \
                        VVB = vfmaq_f32(VVB, vcvtq_f32_s32(vmovl_s16(vget_high_s16(ha))), xo1); \
                        VVA = vfmaq_f32(VVA, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hb))),  xo2); \
                        VVB = vfmaq_f32(VVB, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hb))), xo3); \
                    } else { \
                        uint16x8_t la = vmovl_u8(vget_low_u8(lo_u)); \
                        uint16x8_t lb = vmovl_u8(vget_high_u8(lo_u)); \
                        uint16x8_t ha = vmovl_u8(vget_low_u8(hi_u)); \
                        uint16x8_t hb = vmovl_u8(vget_high_u8(hi_u)); \
                        VVA = vfmaq_f32(VVA, vcvtq_f32_u32(vmovl_u16(vget_low_u16(la))),  xe0); \
                        VVB = vfmaq_f32(VVB, vcvtq_f32_u32(vmovl_u16(vget_high_u16(la))), xe1); \
                        VVA = vfmaq_f32(VVA, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lb))),  xe2); \
                        VVB = vfmaq_f32(VVB, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lb))), xe3); \
                        VVA = vfmaq_f32(VVA, vcvtq_f32_u32(vmovl_u16(vget_low_u16(ha))),  xo0); \
                        VVB = vfmaq_f32(VVB, vcvtq_f32_u32(vmovl_u16(vget_high_u16(ha))), xo1); \
                        VVA = vfmaq_f32(VVA, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hb))),  xo2); \
                        VVB = vfmaq_f32(VVB, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hb))), xo3); \
                    } \
                } while (0)
                KIRI_W4_ROW(p0, v0a, v0b);
                KIRI_W4_ROW(p1, v1a, v1b);
                KIRI_W4_ROW(p2, v2a, v2b);
                KIRI_W4_ROW(p3, v3a, v3b);
                #undef KIRI_W4_ROW
            }
            a0 = hsum_f32x4(vaddq_f32(v0a, v0b));
            a1 = hsum_f32x4(vaddq_f32(v1a, v1b));
            a2 = hsum_f32x4(vaddq_f32(v2a, v2b));
            a3 = hsum_f32x4(vaddq_f32(v3a, v3b));
            if (p < pe) {
                w4_group_dot_1x1<SYM>(p0, x_even, x_odd, x_row, p * 2, c1, a0);
                w4_group_dot_1x1<SYM>(p1, x_even, x_odd, x_row, p * 2, c1, a1);
                w4_group_dot_1x1<SYM>(p2, x_even, x_odd, x_row, p * 2, c1, a2);
                w4_group_dot_1x1<SYM>(p3, x_even, x_odd, x_row, p * 2, c1, a3);
            }
        } else
#endif
        {
            w4_group_dot_1x1<SYM>(p0, x_even, x_odd, x_row, c0, c1, a0);
            w4_group_dot_1x1<SYM>(p1, x_even, x_odd, x_row, c0, c1, a1);
            w4_group_dot_1x1<SYM>(p2, x_even, x_odd, x_row, c0, c1, a2);
            w4_group_dot_1x1<SYM>(p3, x_even, x_odd, x_row, c0, c1, a3);
        }

        if constexpr (SYM) {
            tot0 += a0 * sc[static_cast<size_t>(n0 + 0) * n_g + gi];
            tot1 += a1 * sc[static_cast<size_t>(n0 + 1) * n_g + gi];
            tot2 += a2 * sc[static_cast<size_t>(n0 + 2) * n_g + gi];
            tot3 += a3 * sc[static_cast<size_t>(n0 + 3) * n_g + gi];
        } else {
            float xs = x_gsum[gi];
            tot0 += sc[static_cast<size_t>(n0 + 0) * n_g + gi] * (a0 - zp[static_cast<size_t>(n0 + 0) * n_g + gi] * xs);
            tot1 += sc[static_cast<size_t>(n0 + 1) * n_g + gi] * (a1 - zp[static_cast<size_t>(n0 + 1) * n_g + gi] * xs);
            tot2 += sc[static_cast<size_t>(n0 + 2) * n_g + gi] * (a2 - zp[static_cast<size_t>(n0 + 2) * n_g + gi] * xs);
            tot3 += sc[static_cast<size_t>(n0 + 3) * n_g + gi] * (a3 - zp[static_cast<size_t>(n0 + 3) * n_g + gi] * xs);
        }
    }
    out[n0 + 0] = tot0;
    out[n0 + 1] = tot1;
    out[n0 + 2] = tot2;
    out[n0 + 3] = tot3;
}

// MR=4, NR=4 GEMM tile for W4 (4 batch rows x 4 output rows)
template <bool SYM>
static void w4_gemm_4x4(
    int m0, int mb, int n0, int nb, int K, int K_half, int K_packed, int g, int n_g,
    const uint8_t* KIRI_RESTRICT qp,
    const float* KIRI_RESTRICT sc,
    const float* KIRI_RESTRICT zp,
    const float* KIRI_RESTRICT bias,
    const float* KIRI_RESTRICT x_even,
    const float* KIRI_RESTRICT x_odd,
    const float* KIRI_RESTRICT x_f32,
    const float* KIRI_RESTRICT x_gsum,
    float* KIRI_RESTRICT out, int N
) {
    float tot[4][4];
    for (int mr = 0; mr < mb; ++mr) {
        for (int nr = 0; nr < nb; ++nr) {
            tot[mr][nr] = bias ? bias[n0 + nr] : 0.0f;
        }
    }

    for (int gi = 0; gi < n_g; ++gi) {
        int c0 = gi * g;
        int c1 = kiri_min(K, c0 + g);
        float acc[4][4] = {};

#if KIRI_NEON
        if (mb == 4 && nb == 4 && (c0 & 1) == 0 && (c1 & 1) == 0) {
            int p = c0 >> 1;
            int pe = c1 >> 1;
            float32x4_t v[4][4];
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    v[r][c] = vdupq_n_f32(0.0f);

            const uint8_t* rp[4] = {
                qp + static_cast<size_t>(n0 + 0) * K_packed,
                qp + static_cast<size_t>(n0 + 1) * K_packed,
                qp + static_cast<size_t>(n0 + 2) * K_packed,
                qp + static_cast<size_t>(n0 + 3) * K_packed,
            };
            const float* xe[4] = {
                x_even + static_cast<size_t>(m0 + 0) * K_half,
                x_even + static_cast<size_t>(m0 + 1) * K_half,
                x_even + static_cast<size_t>(m0 + 2) * K_half,
                x_even + static_cast<size_t>(m0 + 3) * K_half,
            };
            const float* xo[4] = {
                x_odd + static_cast<size_t>(m0 + 0) * K_half,
                x_odd + static_cast<size_t>(m0 + 1) * K_half,
                x_odd + static_cast<size_t>(m0 + 2) * K_half,
                x_odd + static_cast<size_t>(m0 + 3) * K_half,
            };
            const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
            const int8x16_t eight = vdupq_n_s8(8);

            for (; p + 16 <= pe; p += 16) {
                for (int nr = 0; nr < 4; ++nr) {
                    KIRI_PREFETCH(rp[nr] + p + 128);
                    uint8x16_t raw = vld1q_u8(rp[nr] + p);
                    uint8x16_t lo_u = vandq_u8(raw, mask0f);
                    uint8x16_t hi_u = vshrq_n_u8(raw, 4);
                    float32x4_t wl0, wl1, wl2, wl3, wh0, wh1, wh2, wh3;
                    if constexpr (SYM) {
                        int8x16_t ls = vsubq_s8(vreinterpretq_s8_u8(lo_u), eight);
                        int8x16_t hs = vsubq_s8(vreinterpretq_s8_u8(hi_u), eight);
                        int16x8_t la = vmovl_s8(vget_low_s8(ls));
                        int16x8_t lb = vmovl_s8(vget_high_s8(ls));
                        int16x8_t ha = vmovl_s8(vget_low_s8(hs));
                        int16x8_t hb = vmovl_s8(vget_high_s8(hs));
                        wl0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(la)));
                        wl1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(la)));
                        wl2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lb)));
                        wl3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lb)));
                        wh0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(ha)));
                        wh1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(ha)));
                        wh2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hb)));
                        wh3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hb)));
                    } else {
                        uint16x8_t la = vmovl_u8(vget_low_u8(lo_u));
                        uint16x8_t lb = vmovl_u8(vget_high_u8(lo_u));
                        uint16x8_t ha = vmovl_u8(vget_low_u8(hi_u));
                        uint16x8_t hb = vmovl_u8(vget_high_u8(hi_u));
                        wl0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(la)));
                        wl1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(la)));
                        wl2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lb)));
                        wl3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lb)));
                        wh0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(ha)));
                        wh1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(ha)));
                        wh2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hb)));
                        wh3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hb)));
                    }
                    for (int mr = 0; mr < 4; ++mr) {
                        v[mr][nr] = vfmaq_f32(v[mr][nr], wl0, vld1q_f32(xe[mr] + p));
                        v[mr][nr] = vfmaq_f32(v[mr][nr], wl1, vld1q_f32(xe[mr] + p + 4));
                        v[mr][nr] = vfmaq_f32(v[mr][nr], wl2, vld1q_f32(xe[mr] + p + 8));
                        v[mr][nr] = vfmaq_f32(v[mr][nr], wl3, vld1q_f32(xe[mr] + p + 12));
                        v[mr][nr] = vfmaq_f32(v[mr][nr], wh0, vld1q_f32(xo[mr] + p));
                        v[mr][nr] = vfmaq_f32(v[mr][nr], wh1, vld1q_f32(xo[mr] + p + 4));
                        v[mr][nr] = vfmaq_f32(v[mr][nr], wh2, vld1q_f32(xo[mr] + p + 8));
                        v[mr][nr] = vfmaq_f32(v[mr][nr], wh3, vld1q_f32(xo[mr] + p + 12));
                    }
                }
            }
            for (int mr = 0; mr < 4; ++mr)
                for (int nr = 0; nr < 4; ++nr)
                    acc[mr][nr] = hsum_f32x4(v[mr][nr]);
            if (p < pe) {
                for (int mr = 0; mr < 4; ++mr) {
                    const float* xr = x_f32 + static_cast<size_t>(m0 + mr) * K;
                    for (int nr = 0; nr < 4; ++nr) {
                        w4_group_dot_1x1<SYM>(rp[nr], xe[mr], xo[mr], xr, p * 2, c1, acc[mr][nr]);
                    }
                }
            }
        } else
#endif
        {
            for (int mr = 0; mr < mb; ++mr) {
                const float* xe = x_even + static_cast<size_t>(m0 + mr) * K_half;
                const float* xo = x_odd  + static_cast<size_t>(m0 + mr) * K_half;
                const float* xr = x_f32  + static_cast<size_t>(m0 + mr) * K;
                for (int nr = 0; nr < nb; ++nr) {
                    w4_group_dot_1x1<SYM>(
                        qp + static_cast<size_t>(n0 + nr) * K_packed,
                        xe, xo, xr, c0, c1, acc[mr][nr]
                    );
                }
            }
        }

        for (int nr = 0; nr < nb; ++nr) {
            float s = sc[static_cast<size_t>(n0 + nr) * n_g + gi];
            if constexpr (SYM) {
                for (int mr = 0; mr < mb; ++mr) tot[mr][nr] += s * acc[mr][nr];
            } else {
                float z = zp[static_cast<size_t>(n0 + nr) * n_g + gi];
                for (int mr = 0; mr < mb; ++mr) {
                    tot[mr][nr] += s * (acc[mr][nr] - z * x_gsum[static_cast<size_t>(m0 + mr) * n_g + gi]);
                }
            }
        }
    }

    for (int mr = 0; mr < mb; ++mr) {
        float* o = out + static_cast<size_t>(m0 + mr) * N + n0;
        for (int nr = 0; nr < nb; ++nr) o[nr] = tot[mr][nr];
    }
}

// ---------------------------------------------------------------------------
// W8 INT8 Kernels
// ---------------------------------------------------------------------------

#if KIRI_AVX2 || KIRI_AUTO_AVX2
static KIRI_AVX_TARGET inline void w8_dot_avx2(
    const int8_t* row_q, const float* x_row, int& j, int c1, float& acc
) {
    __m256 acc0 = _mm256_setzero_ps();
    for (; j + 8 <= c1; j += 8) {
        acc0 = _mm256_fmadd_ps(load_i8x8_to_m256(row_q + j), _mm256_loadu_ps(x_row + j), acc0);
    }
    acc += hsum_m256(acc0);
}
#endif

KIRI_INLINE void w8_group_dot_1x1(
    const int8_t* KIRI_RESTRICT row_q,
    const float* KIRI_RESTRICT x_row,
    int c0, int c1,
    float& acc
) {
    int j = c0;
#if KIRI_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; j + 16 <= c1; j += 16) {
        KIRI_PREFETCH(row_q + j + 128);
        int8x16_t q8 = vld1q_s8(row_q + j);
        int16x8_t q16a = vmovl_s8(vget_low_s8(q8));
        int16x8_t q16b = vmovl_s8(vget_high_s8(q8));
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16a))),  vld1q_f32(x_row + j));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16a))), vld1q_f32(x_row + j + 4));
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16b))),  vld1q_f32(x_row + j + 8));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16b))), vld1q_f32(x_row + j + 12));
    }
    for (; j + 8 <= c1; j += 8) {
        float32x4_t w0, w1;
        load_i8x8_to_f32x4x2(row_q + j, w0, w1);
        acc0 = vfmaq_f32(acc0, w0, vld1q_f32(x_row + j));
        acc1 = vfmaq_f32(acc1, w1, vld1q_f32(x_row + j + 4));
    }
    acc += hsum_f32x4(vaddq_f32(acc0, acc1));
#elif KIRI_AVX2 || KIRI_AUTO_AVX2
    if (use_avx2) w8_dot_avx2(row_q, x_row, j, c1, acc);
#elif KIRI_WASM_SIMD128
    v128_t acc0 = wasm_f32x4_splat(0.0f);
    v128_t acc1 = wasm_f32x4_splat(0.0f);
    for (; j + 8 <= c1; j += 8) {
        v128_t w0, w1;
        load_i8x8_to_f32x4x2_wasm(row_q + j, w0, w1);
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(w0, wasm_v128_load(x_row + j)));
        acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(w1, wasm_v128_load(x_row + j + 4)));
    }
    acc += hsum_v128_f32(wasm_f32x4_add(acc0, acc1));
#endif
    for (; j < c1; ++j) acc += static_cast<float>(row_q[j]) * x_row[j];
}

template <bool SYM>
static void w8_gemv_rows4(
    int n0, int K, int g, int n_g,
    const int8_t* KIRI_RESTRICT qw,
    const float* KIRI_RESTRICT sc,
    const float* KIRI_RESTRICT zp,
    const float* KIRI_RESTRICT bias,
    const float* KIRI_RESTRICT x_row,
    const float* KIRI_RESTRICT x_gsum,
    float* KIRI_RESTRICT out
) {
#if KIRI_AVX2 || KIRI_AUTO_AVX2
    if (use_avx2 && ((K | g) & 7) == 0) {
        const size_t row = static_cast<size_t>(n0);
        quant_gemv_rows4_avx2<false, SYM>(
            K, g, n_g, qw + row * K, sc + row * n_g,
            SYM ? nullptr : zp + row * n_g, bias ? bias + n0 : nullptr, x_row, nullptr, x_gsum, out + n0);
        return;
    }
#endif
    const int8_t* r0 = qw + static_cast<size_t>(n0 + 0) * K;
    const int8_t* r1 = qw + static_cast<size_t>(n0 + 1) * K;
    const int8_t* r2 = qw + static_cast<size_t>(n0 + 2) * K;
    const int8_t* r3 = qw + static_cast<size_t>(n0 + 3) * K;

    float tot0 = bias ? bias[n0 + 0] : 0.0f;
    float tot1 = bias ? bias[n0 + 1] : 0.0f;
    float tot2 = bias ? bias[n0 + 2] : 0.0f;
    float tot3 = bias ? bias[n0 + 3] : 0.0f;

    for (int gi = 0; gi < n_g; ++gi) {
        int c0 = gi * g;
        int c1 = kiri_min(K, c0 + g);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#if KIRI_NEON
        int j = c0;
        float32x4_t v0a = vdupq_n_f32(0.0f), v0b = vdupq_n_f32(0.0f);
        float32x4_t v1a = vdupq_n_f32(0.0f), v1b = vdupq_n_f32(0.0f);
        float32x4_t v2a = vdupq_n_f32(0.0f), v2b = vdupq_n_f32(0.0f);
        float32x4_t v3a = vdupq_n_f32(0.0f), v3b = vdupq_n_f32(0.0f);
        for (; j + 16 <= c1; j += 16) {
            if ((j & 63) == 0) {
                KIRI_PREFETCH(r0 + j + 192);
                KIRI_PREFETCH(r1 + j + 192);
                KIRI_PREFETCH(r2 + j + 192);
                KIRI_PREFETCH(r3 + j + 192);
            }
            float32x4_t x0 = vld1q_f32(x_row + j);
            float32x4_t x1 = vld1q_f32(x_row + j + 4);
            float32x4_t x2 = vld1q_f32(x_row + j + 8);
            float32x4_t x3 = vld1q_f32(x_row + j + 12);
            #define KIRI_W8_ROW(RR, VVA, VVB) do { \
                int8x16_t q8 = vld1q_s8((RR) + j); \
                int16x8_t qa = vmovl_s8(vget_low_s8(q8)); \
                int16x8_t qb = vmovl_s8(vget_high_s8(q8)); \
                VVA = vfmaq_f32(VVA, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qa))),  x0); \
                VVB = vfmaq_f32(VVB, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qa))), x1); \
                VVA = vfmaq_f32(VVA, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qb))),  x2); \
                VVB = vfmaq_f32(VVB, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qb))), x3); \
            } while (0)
            KIRI_W8_ROW(r0, v0a, v0b);
            KIRI_W8_ROW(r1, v1a, v1b);
            KIRI_W8_ROW(r2, v2a, v2b);
            KIRI_W8_ROW(r3, v3a, v3b);
            #undef KIRI_W8_ROW
        }
        a0 = hsum_f32x4(vaddq_f32(v0a, v0b));
        a1 = hsum_f32x4(vaddq_f32(v1a, v1b));
        a2 = hsum_f32x4(vaddq_f32(v2a, v2b));
        a3 = hsum_f32x4(vaddq_f32(v3a, v3b));
        if (j < c1) {
            w8_group_dot_1x1(r0, x_row, j, c1, a0);
            w8_group_dot_1x1(r1, x_row, j, c1, a1);
            w8_group_dot_1x1(r2, x_row, j, c1, a2);
            w8_group_dot_1x1(r3, x_row, j, c1, a3);
        }
#else
        w8_group_dot_1x1(r0, x_row, c0, c1, a0);
        w8_group_dot_1x1(r1, x_row, c0, c1, a1);
        w8_group_dot_1x1(r2, x_row, c0, c1, a2);
        w8_group_dot_1x1(r3, x_row, c0, c1, a3);
#endif
        if constexpr (SYM) {
            tot0 += a0 * sc[static_cast<size_t>(n0 + 0) * n_g + gi];
            tot1 += a1 * sc[static_cast<size_t>(n0 + 1) * n_g + gi];
            tot2 += a2 * sc[static_cast<size_t>(n0 + 2) * n_g + gi];
            tot3 += a3 * sc[static_cast<size_t>(n0 + 3) * n_g + gi];
        } else {
            float xs = x_gsum[gi];
            tot0 += sc[static_cast<size_t>(n0 + 0) * n_g + gi] * (a0 - zp[static_cast<size_t>(n0 + 0) * n_g + gi] * xs);
            tot1 += sc[static_cast<size_t>(n0 + 1) * n_g + gi] * (a1 - zp[static_cast<size_t>(n0 + 1) * n_g + gi] * xs);
            tot2 += sc[static_cast<size_t>(n0 + 2) * n_g + gi] * (a2 - zp[static_cast<size_t>(n0 + 2) * n_g + gi] * xs);
            tot3 += sc[static_cast<size_t>(n0 + 3) * n_g + gi] * (a3 - zp[static_cast<size_t>(n0 + 3) * n_g + gi] * xs);
        }
    }
    out[n0 + 0] = tot0;
    out[n0 + 1] = tot1;
    out[n0 + 2] = tot2;
    out[n0 + 3] = tot3;
}

template <bool SYM>
static void w8_gemm_4x4(
    int m0, int mb, int n0, int nb, int K, int g, int n_g,
    const int8_t* KIRI_RESTRICT qw,
    const float* KIRI_RESTRICT sc,
    const float* KIRI_RESTRICT zp,
    const float* KIRI_RESTRICT bias,
    const float* KIRI_RESTRICT x_f32,
    const float* KIRI_RESTRICT x_gsum,
    float* KIRI_RESTRICT out, int N
) {
    float tot[4][4];
    for (int mr = 0; mr < mb; ++mr)
        for (int nr = 0; nr < nb; ++nr)
            tot[mr][nr] = bias ? bias[n0 + nr] : 0.0f;

    for (int gi = 0; gi < n_g; ++gi) {
        int c0 = gi * g;
        int c1 = kiri_min(K, c0 + g);
        float acc[4][4] = {};

#if KIRI_NEON
        if (mb == 4 && nb == 4) {
            float32x4_t v[4][4];
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    v[r][c] = vdupq_n_f32(0.0f);
            const int8_t* rp[4] = {
                qw + static_cast<size_t>(n0 + 0) * K,
                qw + static_cast<size_t>(n0 + 1) * K,
                qw + static_cast<size_t>(n0 + 2) * K,
                qw + static_cast<size_t>(n0 + 3) * K,
            };
            const float* xp[4] = {
                x_f32 + static_cast<size_t>(m0 + 0) * K,
                x_f32 + static_cast<size_t>(m0 + 1) * K,
                x_f32 + static_cast<size_t>(m0 + 2) * K,
                x_f32 + static_cast<size_t>(m0 + 3) * K,
            };
            int j = c0;
            for (; j + 8 <= c1; j += 8) {
                for (int nr = 0; nr < 4; ++nr) {
                    KIRI_PREFETCH(rp[nr] + j + 128);
                    float32x4_t w0, w1;
                    load_i8x8_to_f32x4x2(rp[nr] + j, w0, w1);
                    for (int mr = 0; mr < 4; ++mr) {
                        v[mr][nr] = vfmaq_f32(v[mr][nr], w0, vld1q_f32(xp[mr] + j));
                        v[mr][nr] = vfmaq_f32(v[mr][nr], w1, vld1q_f32(xp[mr] + j + 4));
                    }
                }
            }
            for (int mr = 0; mr < 4; ++mr)
                for (int nr = 0; nr < 4; ++nr)
                    acc[mr][nr] = hsum_f32x4(v[mr][nr]);
            if (j < c1) {
                for (int mr = 0; mr < 4; ++mr)
                    for (int nr = 0; nr < 4; ++nr)
                        w8_group_dot_1x1(rp[nr], xp[mr], j, c1, acc[mr][nr]);
            }
        } else
#endif
        {
            for (int mr = 0; mr < mb; ++mr) {
                const float* xr = x_f32 + static_cast<size_t>(m0 + mr) * K;
                for (int nr = 0; nr < nb; ++nr) {
                    w8_group_dot_1x1(qw + static_cast<size_t>(n0 + nr) * K, xr, c0, c1, acc[mr][nr]);
                }
            }
        }

        for (int nr = 0; nr < nb; ++nr) {
            float s = sc[static_cast<size_t>(n0 + nr) * n_g + gi];
            if constexpr (SYM) {
                for (int mr = 0; mr < mb; ++mr) tot[mr][nr] += s * acc[mr][nr];
            } else {
                float z = zp[static_cast<size_t>(n0 + nr) * n_g + gi];
                for (int mr = 0; mr < mb; ++mr) {
                    tot[mr][nr] += s * (acc[mr][nr] - z * x_gsum[static_cast<size_t>(m0 + mr) * n_g + gi]);
                }
            }
        }
    }

    for (int mr = 0; mr < mb; ++mr) {
        float* o = out + static_cast<size_t>(m0 + mr) * N + n0;
        for (int nr = 0; nr < nb; ++nr) o[nr] = tot[mr][nr];
    }
}

// ---------------------------------------------------------------------------
// E8 Voronoi Ladder Kernels (k in {3, 4, 5, 6})
// ---------------------------------------------------------------------------

// Decode a single block b in row ptr into int8_t u4[8] (used for tail & k=5,6)
template <int K_LVL>
KIRI_INLINE const int8_t* e8_decode_block_ptr(
    const uint8_t* row, int b, int B, const int8_t* lut, int8_t tmp[8]
) {
    if constexpr (K_LVL == 3) {
        int q = b >> 1;
        const uint8_t* p = row + q * 3;
        uint32_t code;
        if ((b & 1) == 0) {
            code = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1] & 0x0Fu) << 8);
        } else {
            code = (static_cast<uint32_t>(p[1]) >> 4) | (static_cast<uint32_t>(p[2]) << 4);
        }
        return lut + (code << 3);
    } else if constexpr (K_LVL == 4) {
        const uint8_t* p = row + (b << 1);
        uint32_t code = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
        return lut + (code << 3);
    } else if constexpr (K_LVL == 5) {
        int q = b >> 1;
        const uint8_t* p = row + q * 5;
        uint32_t code;
        if ((b & 1) == 0) {
            code = static_cast<uint32_t>(p[0]) |
                   (static_cast<uint32_t>(p[1]) << 8) |
                   (static_cast<uint32_t>(p[2] & 0x0Fu) << 16);
        } else {
            code = (static_cast<uint32_t>(p[2]) >> 4) |
                   (static_cast<uint32_t>(p[3]) << 4) |
                   (static_cast<uint32_t>(p[4]) << 12);
        }
        decode_e8_k5_i8(code, tmp);
        return tmp;
    } else { // K_LVL == 6
        const uint8_t* p = row + b * 3;
        uint32_t code = static_cast<uint32_t>(p[0]) |
                        (static_cast<uint32_t>(p[1]) << 8) |
                        (static_cast<uint32_t>(p[2]) << 16);
        decode_e8_k6_i8(code, tmp);
        return tmp;
    }
    (void)B;
}

KIRI_INLINE float e8_dot_block_tail(const int8_t* u4, const float* x_blk, int active_dim) {
    float s = 0.0f;
    for (int i = 0; i < active_dim; ++i) s += static_cast<float>(u4[i]) * x_blk[i];
    return s;
}

#if KIRI_AVX2 || KIRI_AUTO_AVX2
template <int K_LVL>
static KIRI_AVX_TARGET inline void e8_dot_avx2(
    const uint8_t* row, const int8_t* lut, const float* x_row, int b0, int fb1, int B, float& a
) {
    __m256 acc0 = _mm256_setzero_ps();
    for (int b = b0; b < fb1; ++b) {
        int8_t tmp[8];
        const int8_t* u4 = e8_decode_block_ptr<K_LVL>(row, b, B, lut, tmp);
        acc0 = _mm256_fmadd_ps(load_i8x8_to_m256(u4), _mm256_loadu_ps(x_row + b * 8), acc0);
    }
    a = hsum_m256(acc0);
}
#endif

template <int K_LVL>
static void e8_gemv_row1(
    int n, int K, int B, int row_bytes, int g_blk, int n_g,
    const uint8_t* KIRI_RESTRICT codes,
    const float* KIRI_RESTRICT sc,
    const float* KIRI_RESTRICT bias,
    const int8_t* KIRI_RESTRICT lut,
    const float* KIRI_RESTRICT x_row,
    float* KIRI_RESTRICT out
) {
    const uint8_t* row = codes + static_cast<size_t>(n) * row_bytes;
    int full_B = K / 8;
    int tail = K & 7;
    float tot = bias ? bias[n] : 0.0f;

    for (int gi = 0; gi < n_g; ++gi) {
        int b0 = gi * g_blk;
        int b1 = kiri_min(B, b0 + g_blk);
        int fb1 = kiri_min(full_B, b1);
        float a = 0.0f;
#if KIRI_NEON
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        int b = b0;
        if constexpr (K_LVL == 3) {
            for (; b + 1 < fb1; b += 2) {
                const uint8_t* p = row + (b >> 1) * 3;
                KIRI_PREFETCH(p + 96);
                uint32_t c0 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1] & 0x0Fu) << 8);
                uint32_t c1 = (static_cast<uint32_t>(p[1]) >> 4) | (static_cast<uint32_t>(p[2]) << 4);
                float32x4_t w0, w1, w2, w3;
                load_i8x8_to_f32x4x2(lut + (c0 << 3), w0, w1);
                load_i8x8_to_f32x4x2(lut + (c1 << 3), w2, w3);
                const float* xp = x_row + b * 8;
                acc0 = vfmaq_f32(acc0, w0, vld1q_f32(xp));
                acc1 = vfmaq_f32(acc1, w1, vld1q_f32(xp + 4));
                acc0 = vfmaq_f32(acc0, w2, vld1q_f32(xp + 8));
                acc1 = vfmaq_f32(acc1, w3, vld1q_f32(xp + 12));
            }
        } else if constexpr (K_LVL == 4) {
            for (; b < fb1; ++b) {
                const uint8_t* p = row + (b << 1);
                KIRI_PREFETCH(p + 128);
                uint32_t c = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
                float32x4_t w0, w1;
                load_i8x8_to_f32x4x2(lut + (c << 3), w0, w1);
                const float* xp = x_row + b * 8;
                acc0 = vfmaq_f32(acc0, w0, vld1q_f32(xp));
                acc1 = vfmaq_f32(acc1, w1, vld1q_f32(xp + 4));
            }
        } else {
            for (; b < fb1; ++b) {
                int8_t tmp[8];
                const int8_t* u4 = e8_decode_block_ptr<K_LVL>(row, b, B, lut, tmp);
                float32x4_t w0, w1;
                load_i8x8_to_f32x4x2(u4, w0, w1);
                const float* xp = x_row + b * 8;
                acc0 = vfmaq_f32(acc0, w0, vld1q_f32(xp));
                acc1 = vfmaq_f32(acc1, w1, vld1q_f32(xp + 4));
            }
        }
        for (; b < fb1; ++b) {
            int8_t tmp[8];
            const int8_t* u4 = e8_decode_block_ptr<K_LVL>(row, b, B, lut, tmp);
            float32x4_t w0, w1;
            load_i8x8_to_f32x4x2(u4, w0, w1);
            const float* xp = x_row + b * 8;
            acc0 = vfmaq_f32(acc0, w0, vld1q_f32(xp));
            acc1 = vfmaq_f32(acc1, w1, vld1q_f32(xp + 4));
        }
        a = hsum_f32x4(vaddq_f32(acc0, acc1));
#elif KIRI_WASM_SIMD128
        v128_t acc0 = wasm_f32x4_splat(0.0f);
        v128_t acc1 = wasm_f32x4_splat(0.0f);
        for (int b = b0; b < fb1; ++b) {
            int8_t tmp[8];
            const int8_t* u4 = e8_decode_block_ptr<K_LVL>(row, b, B, lut, tmp);
            v128_t w0, w1;
            load_i8x8_to_f32x4x2_wasm(u4, w0, w1);
            const float* xp = x_row + b * 8;
            acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(w0, wasm_v128_load(xp)));
            acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(w1, wasm_v128_load(xp + 4)));
        }
        a = hsum_v128_f32(wasm_f32x4_add(acc0, acc1));
#else
#if KIRI_AVX2 || KIRI_AUTO_AVX2
        if (use_avx2) {
            e8_dot_avx2<K_LVL>(row, lut, x_row, b0, fb1, B, a);
        } else
#endif
        {
            for (int b = b0; b < fb1; ++b) {
                int8_t tmp[8];
                const int8_t* u4 = e8_decode_block_ptr<K_LVL>(row, b, B, lut, tmp);
                a += e8_dot_block_tail(u4, x_row + b * 8, 8);
            }
        }
#endif
        if (tail > 0 && b1 == B) {
            int8_t tmp[8];
            const int8_t* u4 = e8_decode_block_ptr<K_LVL>(row, B - 1, B, lut, tmp);
            a += e8_dot_block_tail(u4, x_row + (B - 1) * 8, tail);
        }
        tot += a * (0.25f * sc[static_cast<size_t>(n) * n_g + gi]);
    }
    out[n] = tot;
}

// MR=4 GEMV for E8 (4 output rows simultaneously sharing x loads)
#if KIRI_AVX2 || KIRI_AUTO_AVX2
template <int K_LVL>
static KIRI_AVX_TARGET inline void e8_dot4_avx2(
    const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
    const int8_t* lut, const float* x_row, int b0, int fb1, int B,
    float& a0, float& a1, float& a2, float& a3
) {
    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
    for (int b = b0; b < fb1; ++b) {
        __m256 xv = _mm256_loadu_ps(x_row + b * 8);
        int8_t tmp[8];
        v0 = _mm256_fmadd_ps(load_i8x8_to_m256(e8_decode_block_ptr<K_LVL>(r0, b, B, lut, tmp)), xv, v0);
        v1 = _mm256_fmadd_ps(load_i8x8_to_m256(e8_decode_block_ptr<K_LVL>(r1, b, B, lut, tmp)), xv, v1);
        v2 = _mm256_fmadd_ps(load_i8x8_to_m256(e8_decode_block_ptr<K_LVL>(r2, b, B, lut, tmp)), xv, v2);
        v3 = _mm256_fmadd_ps(load_i8x8_to_m256(e8_decode_block_ptr<K_LVL>(r3, b, B, lut, tmp)), xv, v3);
    }
    a0 = hsum_m256(v0); a1 = hsum_m256(v1); a2 = hsum_m256(v2); a3 = hsum_m256(v3);
}
#endif

template <int K_LVL>
static void e8_gemv_rows4(
    int n0, int K, int B, int row_bytes, int g_blk, int n_g,
    const uint8_t* KIRI_RESTRICT codes,
    const float* KIRI_RESTRICT sc,
    const float* KIRI_RESTRICT bias,
    const int8_t* KIRI_RESTRICT lut,
    const float* KIRI_RESTRICT x_row,
    float* KIRI_RESTRICT out
) {
    const uint8_t* r0 = codes + static_cast<size_t>(n0 + 0) * row_bytes;
    const uint8_t* r1 = codes + static_cast<size_t>(n0 + 1) * row_bytes;
    const uint8_t* r2 = codes + static_cast<size_t>(n0 + 2) * row_bytes;
    const uint8_t* r3 = codes + static_cast<size_t>(n0 + 3) * row_bytes;
    int full_B = K / 8;
    int tail = K & 7;

    float tot0 = bias ? bias[n0 + 0] : 0.0f;
    float tot1 = bias ? bias[n0 + 1] : 0.0f;
    float tot2 = bias ? bias[n0 + 2] : 0.0f;
    float tot3 = bias ? bias[n0 + 3] : 0.0f;

    for (int gi = 0; gi < n_g; ++gi) {
        int b0 = gi * g_blk;
        int b1 = kiri_min(B, b0 + g_blk);
        int fb1 = kiri_min(full_B, b1);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#if KIRI_NEON
        float32x4_t v0a = vdupq_n_f32(0.0f), v0b = vdupq_n_f32(0.0f);
        float32x4_t v1a = vdupq_n_f32(0.0f), v1b = vdupq_n_f32(0.0f);
        float32x4_t v2a = vdupq_n_f32(0.0f), v2b = vdupq_n_f32(0.0f);
        float32x4_t v3a = vdupq_n_f32(0.0f), v3b = vdupq_n_f32(0.0f);
        int b = b0;
        if constexpr (K_LVL == 3) {
            for (; b + 1 < fb1; b += 2) {
                int off = (b >> 1) * 3;
                if ((b & 7) == 0) {
                    KIRI_PREFETCH(r0 + off + 96);
                    KIRI_PREFETCH(r1 + off + 96);
                    KIRI_PREFETCH(r2 + off + 96);
                    KIRI_PREFETCH(r3 + off + 96);
                }
                const float* xp = x_row + b * 8;
                float32x4_t x0 = vld1q_f32(xp);
                float32x4_t x1 = vld1q_f32(xp + 4);
                float32x4_t x2 = vld1q_f32(xp + 8);
                float32x4_t x3 = vld1q_f32(xp + 12);
                #define KIRI_E8K3_ROW(RR, VVA, VVB) do { \
                    const uint8_t* p = (RR) + off; \
                    uint32_t c0 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1] & 0x0Fu) << 8); \
                    uint32_t c1 = (static_cast<uint32_t>(p[1]) >> 4) | (static_cast<uint32_t>(p[2]) << 4); \
                    float32x4_t w0, w1, w2, w3; \
                    load_i8x8_to_f32x4x2(lut + (c0 << 3), w0, w1); \
                    load_i8x8_to_f32x4x2(lut + (c1 << 3), w2, w3); \
                    VVA = vfmaq_f32(VVA, w0, x0); \
                    VVB = vfmaq_f32(VVB, w1, x1); \
                    VVA = vfmaq_f32(VVA, w2, x2); \
                    VVB = vfmaq_f32(VVB, w3, x3); \
                } while (0)
                KIRI_E8K3_ROW(r0, v0a, v0b);
                KIRI_E8K3_ROW(r1, v1a, v1b);
                KIRI_E8K3_ROW(r2, v2a, v2b);
                KIRI_E8K3_ROW(r3, v3a, v3b);
                #undef KIRI_E8K3_ROW
            }
        } else if constexpr (K_LVL == 4) {
            // Unroll by 2 blocks to overlap L2 LUT gathers and break FMA dependency chains
            for (; b + 1 < fb1; b += 2) {
                int off = b << 1;
                if ((b & 7) == 0) {
                    KIRI_PREFETCH(r0 + off + 128);
                    KIRI_PREFETCH(r1 + off + 128);
                    KIRI_PREFETCH(r2 + off + 128);
                    KIRI_PREFETCH(r3 + off + 128);
                }
                const float* xp = x_row + b * 8;
                float32x4_t x0 = vld1q_f32(xp);
                float32x4_t x1 = vld1q_f32(xp + 4);
                float32x4_t x2 = vld1q_f32(xp + 8);
                float32x4_t x3 = vld1q_f32(xp + 12);
                #define KIRI_E8K4_ROW2(RR, VVA, VVB) do { \
                    const uint8_t* p = (RR) + off; \
                    uint32_t c0 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8); \
                    uint32_t c1 = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 8); \
                    float32x4_t w0, w1, w2, w3; \
                    load_i8x8_to_f32x4x2(lut + (c0 << 3), w0, w1); \
                    load_i8x8_to_f32x4x2(lut + (c1 << 3), w2, w3); \
                    VVA = vfmaq_f32(VVA, w0, x0); \
                    VVB = vfmaq_f32(VVB, w1, x1); \
                    VVA = vfmaq_f32(VVA, w2, x2); \
                    VVB = vfmaq_f32(VVB, w3, x3); \
                } while (0)
                KIRI_E8K4_ROW2(r0, v0a, v0b);
                KIRI_E8K4_ROW2(r1, v1a, v1b);
                KIRI_E8K4_ROW2(r2, v2a, v2b);
                KIRI_E8K4_ROW2(r3, v3a, v3b);
                #undef KIRI_E8K4_ROW2
            }
        } else {
            for (; b < fb1; ++b) {
                const float* xp = x_row + b * 8;
                float32x4_t x0 = vld1q_f32(xp);
                float32x4_t x1 = vld1q_f32(xp + 4);
                int8_t tmp[8];
                float32x4_t w0, w1;
                load_i8x8_to_f32x4x2(e8_decode_block_ptr<K_LVL>(r0, b, B, lut, tmp), w0, w1);
                v0a = vfmaq_f32(v0a, w0, x0); v0b = vfmaq_f32(v0b, w1, x1);
                load_i8x8_to_f32x4x2(e8_decode_block_ptr<K_LVL>(r1, b, B, lut, tmp), w0, w1);
                v1a = vfmaq_f32(v1a, w0, x0); v1b = vfmaq_f32(v1b, w1, x1);
                load_i8x8_to_f32x4x2(e8_decode_block_ptr<K_LVL>(r2, b, B, lut, tmp), w0, w1);
                v2a = vfmaq_f32(v2a, w0, x0); v2b = vfmaq_f32(v2b, w1, x1);
                load_i8x8_to_f32x4x2(e8_decode_block_ptr<K_LVL>(r3, b, B, lut, tmp), w0, w1);
                v3a = vfmaq_f32(v3a, w0, x0); v3b = vfmaq_f32(v3b, w1, x1);
            }
        }
        // Odd block in k=3/k=4 group
        for (; b < fb1; ++b) {
            const float* xp = x_row + b * 8;
            float32x4_t x0 = vld1q_f32(xp);
            float32x4_t x1 = vld1q_f32(xp + 4);
            int8_t tmp[8];
            float32x4_t w0, w1;
            load_i8x8_to_f32x4x2(e8_decode_block_ptr<K_LVL>(r0, b, B, lut, tmp), w0, w1);
            v0a = vfmaq_f32(v0a, w0, x0); v0b = vfmaq_f32(v0b, w1, x1);
            load_i8x8_to_f32x4x2(e8_decode_block_ptr<K_LVL>(r1, b, B, lut, tmp), w0, w1);
            v1a = vfmaq_f32(v1a, w0, x0); v1b = vfmaq_f32(v1b, w1, x1);
            load_i8x8_to_f32x4x2(e8_decode_block_ptr<K_LVL>(r2, b, B, lut, tmp), w0, w1);
            v2a = vfmaq_f32(v2a, w0, x0); v2b = vfmaq_f32(v2b, w1, x1);
            load_i8x8_to_f32x4x2(e8_decode_block_ptr<K_LVL>(r3, b, B, lut, tmp), w0, w1);
            v3a = vfmaq_f32(v3a, w0, x0); v3b = vfmaq_f32(v3b, w1, x1);
        }
        a0 = hsum_f32x4(vaddq_f32(v0a, v0b));
        a1 = hsum_f32x4(vaddq_f32(v1a, v1b));
        a2 = hsum_f32x4(vaddq_f32(v2a, v2b));
        a3 = hsum_f32x4(vaddq_f32(v3a, v3b));
#elif KIRI_WASM_SIMD128
        v128_t v0a = wasm_f32x4_splat(0.0f), v0b = wasm_f32x4_splat(0.0f);
        v128_t v1a = wasm_f32x4_splat(0.0f), v1b = wasm_f32x4_splat(0.0f);
        v128_t v2a = wasm_f32x4_splat(0.0f), v2b = wasm_f32x4_splat(0.0f);
        v128_t v3a = wasm_f32x4_splat(0.0f), v3b = wasm_f32x4_splat(0.0f);
        for (int b = b0; b < fb1; ++b) {
            const float* xp = x_row + b * 8;
            v128_t x0 = wasm_v128_load(xp);
            v128_t x1 = wasm_v128_load(xp + 4);
            int8_t tmp[8];
            v128_t w0, w1;
            load_i8x8_to_f32x4x2_wasm(e8_decode_block_ptr<K_LVL>(r0, b, B, lut, tmp), w0, w1);
            v0a = wasm_f32x4_add(v0a, wasm_f32x4_mul(w0, x0));
            v0b = wasm_f32x4_add(v0b, wasm_f32x4_mul(w1, x1));
            load_i8x8_to_f32x4x2_wasm(e8_decode_block_ptr<K_LVL>(r1, b, B, lut, tmp), w0, w1);
            v1a = wasm_f32x4_add(v1a, wasm_f32x4_mul(w0, x0));
            v1b = wasm_f32x4_add(v1b, wasm_f32x4_mul(w1, x1));
            load_i8x8_to_f32x4x2_wasm(e8_decode_block_ptr<K_LVL>(r2, b, B, lut, tmp), w0, w1);
            v2a = wasm_f32x4_add(v2a, wasm_f32x4_mul(w0, x0));
            v2b = wasm_f32x4_add(v2b, wasm_f32x4_mul(w1, x1));
            load_i8x8_to_f32x4x2_wasm(e8_decode_block_ptr<K_LVL>(r3, b, B, lut, tmp), w0, w1);
            v3a = wasm_f32x4_add(v3a, wasm_f32x4_mul(w0, x0));
            v3b = wasm_f32x4_add(v3b, wasm_f32x4_mul(w1, x1));
        }
        a0 = hsum_v128_f32(wasm_f32x4_add(v0a, v0b));
        a1 = hsum_v128_f32(wasm_f32x4_add(v1a, v1b));
        a2 = hsum_v128_f32(wasm_f32x4_add(v2a, v2b));
        a3 = hsum_v128_f32(wasm_f32x4_add(v3a, v3b));
#else
#if KIRI_AVX2 || KIRI_AUTO_AVX2
        if (use_avx2) {
            e8_dot4_avx2<K_LVL>(r0, r1, r2, r3, lut, x_row, b0, fb1, B, a0, a1, a2, a3);
        } else
#endif
        {
            for (int b = b0; b < fb1; ++b) {
                int8_t tmp[8];
                const float* xp = x_row + b * 8;
                a0 += e8_dot_block_tail(e8_decode_block_ptr<K_LVL>(r0, b, B, lut, tmp), xp, 8);
                a1 += e8_dot_block_tail(e8_decode_block_ptr<K_LVL>(r1, b, B, lut, tmp), xp, 8);
                a2 += e8_dot_block_tail(e8_decode_block_ptr<K_LVL>(r2, b, B, lut, tmp), xp, 8);
                a3 += e8_dot_block_tail(e8_decode_block_ptr<K_LVL>(r3, b, B, lut, tmp), xp, 8);
            }
        }
#endif
        if (tail > 0 && b1 == B) {
            int8_t tmp[8];
            const float* xp = x_row + (B - 1) * 8;
            a0 += e8_dot_block_tail(e8_decode_block_ptr<K_LVL>(r0, B - 1, B, lut, tmp), xp, tail);
            a1 += e8_dot_block_tail(e8_decode_block_ptr<K_LVL>(r1, B - 1, B, lut, tmp), xp, tail);
            a2 += e8_dot_block_tail(e8_decode_block_ptr<K_LVL>(r2, B - 1, B, lut, tmp), xp, tail);
            a3 += e8_dot_block_tail(e8_decode_block_ptr<K_LVL>(r3, B - 1, B, lut, tmp), xp, tail);
        }
        tot0 += a0 * (0.25f * sc[static_cast<size_t>(n0 + 0) * n_g + gi]);
        tot1 += a1 * (0.25f * sc[static_cast<size_t>(n0 + 1) * n_g + gi]);
        tot2 += a2 * (0.25f * sc[static_cast<size_t>(n0 + 2) * n_g + gi]);
        tot3 += a3 * (0.25f * sc[static_cast<size_t>(n0 + 3) * n_g + gi]);
    }
    out[n0 + 0] = tot0;
    out[n0 + 1] = tot1;
    out[n0 + 2] = tot2;
    out[n0 + 3] = tot3;
}

// MR=4, NR=4 GEMM tile for E8 (decode each 8-element block ONCE for 4 batch rows!)
// Spill-free micro-panel GEMM: multiply decoded float weights w_tile[nb][len]
// against X[m0..m0+mb-1][c0..c0+len-1], accumulating into acc[mb][nb].
#if KIRI_AVX2 || KIRI_AUTO_AVX2
static KIRI_AVX_TARGET inline void panel_dot_avx2(
    const float w_tile[4][128], int nb, int len,
    const float* KIRI_RESTRICT x_f32, int m0, int mb, int K, int c0, float acc[32][4]
) {
    if (nb == 4 && !(len & 7)) {
        for (int mr = 0; mr < mb; ++mr) {
            const float* xr = x_f32 + static_cast<size_t>(m0 + mr) * K + c0;
            __m256 v[4] = {};
            for (int j = 0; j < len; j += 8) {
                __m256 x = _mm256_loadu_ps(xr + j);
                for (int r = 0; r < 4; ++r)
                    v[r] = _mm256_fmadd_ps(_mm256_loadu_ps(w_tile[r] + j), x, v[r]);
            }
            _mm_storeu_ps(acc[mr], _mm_add_ps(_mm_loadu_ps(acc[mr]), hsum_four_avx2(v)));
        }
        return;
    }
    for (int mr = 0; mr < mb; ++mr) {
        const float* xr = x_f32 + static_cast<size_t>(m0 + mr) * K + c0;
        for (int nr = 0; nr < nb; ++nr) {
            __m256 v = _mm256_setzero_ps();
            int j = 0;
            for (; j + 8 <= len; j += 8) {
                v = _mm256_fmadd_ps(_mm256_loadu_ps(w_tile[nr] + j), _mm256_loadu_ps(xr + j), v);
            }
            float s = hsum_m256(v);
            for (; j < len; ++j) s += w_tile[nr][j] * xr[j];
            acc[mr][nr] += s;
        }
    }
}
#endif

KIRI_INLINE void panel_dot_accum(
    const float w_tile[4][128], int nb, int len,
    const float* KIRI_RESTRICT x_f32, int m0, int mb, int K, int c0,
    float acc[32][4]
) {
#if KIRI_NEON
    int mr = 0;
    if (nb == 4) {
        for (; mr + 4 <= mb; mr += 4) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + mr + 0) * K + c0;
            const float* x1 = x_f32 + static_cast<size_t>(m0 + mr + 1) * K + c0;
            const float* x2 = x_f32 + static_cast<size_t>(m0 + mr + 2) * K + c0;
            const float* x3 = x_f32 + static_cast<size_t>(m0 + mr + 3) * K + c0;
            float32x4_t v[4][4];
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    v[r][c] = vdupq_n_f32(0.0f);
            int j = 0;
            for (; j + 4 <= len; j += 4) {
                float32x4_t w0 = vld1q_f32(w_tile[0] + j);
                float32x4_t w1 = vld1q_f32(w_tile[1] + j);
                float32x4_t w2 = vld1q_f32(w_tile[2] + j);
                float32x4_t w3 = vld1q_f32(w_tile[3] + j);
                float32x4_t xv0 = vld1q_f32(x0 + j);
                v[0][0] = vfmaq_f32(v[0][0], w0, xv0);
                v[0][1] = vfmaq_f32(v[0][1], w1, xv0);
                v[0][2] = vfmaq_f32(v[0][2], w2, xv0);
                v[0][3] = vfmaq_f32(v[0][3], w3, xv0);
                float32x4_t xv1 = vld1q_f32(x1 + j);
                v[1][0] = vfmaq_f32(v[1][0], w0, xv1);
                v[1][1] = vfmaq_f32(v[1][1], w1, xv1);
                v[1][2] = vfmaq_f32(v[1][2], w2, xv1);
                v[1][3] = vfmaq_f32(v[1][3], w3, xv1);
                float32x4_t xv2 = vld1q_f32(x2 + j);
                v[2][0] = vfmaq_f32(v[2][0], w0, xv2);
                v[2][1] = vfmaq_f32(v[2][1], w1, xv2);
                v[2][2] = vfmaq_f32(v[2][2], w2, xv2);
                v[2][3] = vfmaq_f32(v[2][3], w3, xv2);
                float32x4_t xv3 = vld1q_f32(x3 + j);
                v[3][0] = vfmaq_f32(v[3][0], w0, xv3);
                v[3][1] = vfmaq_f32(v[3][1], w1, xv3);
                v[3][2] = vfmaq_f32(v[3][2], w2, xv3);
                v[3][3] = vfmaq_f32(v[3][3], w3, xv3);
            }
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    acc[mr + r][c] += hsum_f32x4(v[r][c]);
                }
            }
            for (; j < len; ++j) {
                for (int r = 0; r < 4; ++r) {
                    float xv = x_f32[static_cast<size_t>(m0 + mr + r) * K + c0 + j];
                    for (int c = 0; c < 4; ++c) acc[mr + r][c] += w_tile[c][j] * xv;
                }
            }
        }
    }
    for (; mr < mb; ++mr) {
        const float* xr = x_f32 + static_cast<size_t>(m0 + mr) * K + c0;
        for (int nr = 0; nr < nb; ++nr) {
            float32x4_t v = vdupq_n_f32(0.0f);
            int j = 0;
            for (; j + 4 <= len; j += 4) {
                v = vfmaq_f32(v, vld1q_f32(w_tile[nr] + j), vld1q_f32(xr + j));
            }
            float s = hsum_f32x4(v);
            for (; j < len; ++j) s += w_tile[nr][j] * xr[j];
            acc[mr][nr] += s;
        }
    }
#elif KIRI_WASM_SIMD128
    for (int mr = 0; mr < mb; ++mr) {
        const float* xr = x_f32 + static_cast<size_t>(m0 + mr) * K + c0;
        for (int nr = 0; nr < nb; ++nr) {
            v128_t v = wasm_f32x4_splat(0.0f);
            int j = 0;
            for (; j + 4 <= len; j += 4) {
                v = wasm_f32x4_add(v, wasm_f32x4_mul(wasm_v128_load(w_tile[nr] + j), wasm_v128_load(xr + j)));
            }
            float s = hsum_v128_f32(v);
            for (; j < len; ++j) s += w_tile[nr][j] * xr[j];
            acc[mr][nr] += s;
        }
    }
#else
#if KIRI_AVX2 || KIRI_AUTO_AVX2
    if (use_avx2) {
        panel_dot_avx2(w_tile, nb, len, x_f32, m0, mb, K, c0, acc);
    } else
#endif
    {
        for (int mr = 0; mr < mb; ++mr) {
            const float* xr = x_f32 + static_cast<size_t>(m0 + mr) * K + c0;
            for (int nr = 0; nr < nb; ++nr) {
                float s = 0.0f;
                for (int j = 0; j < len; ++j) s += w_tile[nr][j] * xr[j];
                acc[mr][nr] += s;
            }
        }
    }
#endif
}

#if KIRI_AVX2 || KIRI_AUTO_AVX2
template <bool SYM>
static KIRI_AVX_TARGET inline void unpack_w4_avx2(const uint8_t* src, float* dst, int count) {
    for (int t = 0; t < count; t += 16) {
        __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + t / 2));
        __m128i q = _mm_and_si128(_mm_unpacklo_epi8(raw, _mm_srli_epi16(raw, 4)), _mm_set1_epi8(15));
        if constexpr (SYM) q = _mm_sub_epi8(q, _mm_set1_epi8(8));
        _mm256_storeu_ps(dst + t, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)));
        _mm256_storeu_ps(dst + t + 8, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))));
    }
}
#endif

template <bool SYM>
KIRI_INLINE void unpack_w4_tile(const uint8_t* src, float* dst, int first, int count) {
    int t = 0;
#if KIRI_AVX2 || KIRI_AUTO_AVX2
    if (use_avx2 && !(first & 1) && count >= 16) {
        t = count & ~15;
        unpack_w4_avx2<SYM>(src + first / 2, dst, t);
    }
#endif
    for (; t < count; ++t) {
        int j = first + t;
        uint8_t b = src[j >> 1];
        int q = (j & 1) ? b >> 4 : b & 15;
        dst[t] = static_cast<float>(SYM ? q - 8 : q);
    }
}


// Decode-once-per-tile GEMM for W4: unpack each group of 4 rows ONCE into L1 w_tile[4][128]
template <bool SYM>
static void w4_gemm_tile_n4(
    int M, int n0, int nb, int K, int K_packed, int g, int n_g,
    const uint8_t* KIRI_RESTRICT qp,
    const float* KIRI_RESTRICT sc,
    const float* KIRI_RESTRICT zp,
    const float* KIRI_RESTRICT bias,
    const float* KIRI_RESTRICT x_f32,
    const float* KIRI_RESTRICT x_gsum,
    float* KIRI_RESTRICT out, int N
) {
    for (int m = 0; m < M; ++m) {
        float* o = out + static_cast<size_t>(m) * N + n0;
        for (int nr = 0; nr < nb; ++nr) o[nr] = bias ? bias[n0 + nr] : 0.0f;
    }

    float w_tile[4][128];
    for (int gi = 0; gi < n_g; ++gi) {
        int c0 = gi * g;
        int c1 = kiri_min(K, c0 + g);
        int g_len = c1 - c0;

        if (g_len <= 128 && M <= 32) {
            // Fast path: whole group fits in 2KB L1 w_tile, single scale mul per (m, nr)
            for (int nr = 0; nr < nb; ++nr) {
                const uint8_t* rp = qp + static_cast<size_t>(n0 + nr) * K_packed;
                unpack_w4_tile<SYM>(rp, w_tile[nr], c0, g_len);
            }
            float acc[32][4] = {};
            panel_dot_accum(w_tile, nb, g_len, x_f32, 0, M, K, c0, acc);
            for (int nr = 0; nr < nb; ++nr) {
                float s = sc[static_cast<size_t>(n0 + nr) * n_g + gi];
                if constexpr (SYM) {
                    for (int m = 0; m < M; ++m) out[static_cast<size_t>(m) * N + n0 + nr] += s * acc[m][nr];
                } else {
                    float z = zp[static_cast<size_t>(n0 + nr) * n_g + gi];
                    for (int m = 0; m < M; ++m) {
                        out[static_cast<size_t>(m) * N + n0 + nr] += s * (acc[m][nr] - z * x_gsum[static_cast<size_t>(m) * n_g + gi]);
                    }
                }
            }
        } else {
            // Chunked path for large groups (e.g. per-row) or M > 32
            for (int m0 = 0; m0 < M; m0 += 32) {
                int mb = kiri_min(32, M - m0);
                float acc[32][4] = {};
                for (int kc0 = c0; kc0 < c1; kc0 += 128) {
                    int kc1 = kiri_min(c1, kc0 + 128);
                    int len = kc1 - kc0;
                    for (int nr = 0; nr < nb; ++nr) {
                        const uint8_t* rp = qp + static_cast<size_t>(n0 + nr) * K_packed;
                        unpack_w4_tile<SYM>(rp, w_tile[nr], kc0, len);
                    }
                    panel_dot_accum(w_tile, nb, len, x_f32, m0, mb, K, kc0, acc);
                }
                for (int nr = 0; nr < nb; ++nr) {
                    float s = sc[static_cast<size_t>(n0 + nr) * n_g + gi];
                    if constexpr (SYM) {
                        for (int mr = 0; mr < mb; ++mr) {
                            out[static_cast<size_t>(m0 + mr) * N + n0 + nr] += s * acc[mr][nr];
                        }
                    } else {
                        float z = zp[static_cast<size_t>(n0 + nr) * n_g + gi];
                        for (int mr = 0; mr < mb; ++mr) {
                            out[static_cast<size_t>(m0 + mr) * N + n0 + nr] += s * (acc[mr][nr] - z * x_gsum[static_cast<size_t>(m0 + mr) * n_g + gi]);
                        }
                    }
                }
            }
        }
    }
}

// Decode-once-per-tile GEMM for W8
template <bool SYM>
static void w8_gemm_tile_n4(
    int M, int n0, int nb, int K, int g, int n_g,
    const int8_t* KIRI_RESTRICT qw,
    const float* KIRI_RESTRICT sc,
    const float* KIRI_RESTRICT zp,
    const float* KIRI_RESTRICT bias,
    const float* KIRI_RESTRICT x_f32,
    const float* KIRI_RESTRICT x_gsum,
    float* KIRI_RESTRICT out, int N
) {
    for (int m = 0; m < M; ++m) {
        float* o = out + static_cast<size_t>(m) * N + n0;
        for (int nr = 0; nr < nb; ++nr) o[nr] = bias ? bias[n0 + nr] : 0.0f;
    }

    float w_tile[4][128];
    for (int gi = 0; gi < n_g; ++gi) {
        int c0 = gi * g;
        int c1 = kiri_min(K, c0 + g);
        int g_len = c1 - c0;
        if (g_len <= 128 && M <= 32) {
            for (int nr = 0; nr < nb; ++nr) {
                const int8_t* rp = qw + static_cast<size_t>(n0 + nr) * K + c0;
                int t = 0;
#if KIRI_NEON
                for (; t + 8 <= g_len; t += 8) {
                    float32x4_t w0, w1;
                    load_i8x8_to_f32x4x2(rp + t, w0, w1);
                    vst1q_f32(w_tile[nr] + t, w0);
                    vst1q_f32(w_tile[nr] + t + 4, w1);
                }
#endif
                for (; t < g_len; ++t) w_tile[nr][t] = static_cast<float>(rp[t]);
            }
            float acc[32][4] = {};
            panel_dot_accum(w_tile, nb, g_len, x_f32, 0, M, K, c0, acc);
            for (int nr = 0; nr < nb; ++nr) {
                float s = sc[static_cast<size_t>(n0 + nr) * n_g + gi];
                if constexpr (SYM) {
                    for (int m = 0; m < M; ++m) out[static_cast<size_t>(m) * N + n0 + nr] += s * acc[m][nr];
                } else {
                    float z = zp[static_cast<size_t>(n0 + nr) * n_g + gi];
                    for (int m = 0; m < M; ++m) {
                        out[static_cast<size_t>(m) * N + n0 + nr] += s * (acc[m][nr] - z * x_gsum[static_cast<size_t>(m) * n_g + gi]);
                    }
                }
            }
        } else {
            for (int m0 = 0; m0 < M; m0 += 32) {
                int mb = kiri_min(32, M - m0);
                float acc[32][4] = {};
                for (int kc0 = c0; kc0 < c1; kc0 += 128) {
                    int kc1 = kiri_min(c1, kc0 + 128);
                    int len = kc1 - kc0;
                    for (int nr = 0; nr < nb; ++nr) {
                        const int8_t* rp = qw + static_cast<size_t>(n0 + nr) * K + kc0;
                        int t = 0;
#if KIRI_NEON
                        for (; t + 8 <= len; t += 8) {
                            float32x4_t w0, w1;
                            load_i8x8_to_f32x4x2(rp + t, w0, w1);
                            vst1q_f32(w_tile[nr] + t, w0);
                            vst1q_f32(w_tile[nr] + t + 4, w1);
                        }
#endif
                        for (; t < len; ++t) w_tile[nr][t] = static_cast<float>(rp[t]);
                    }
                    panel_dot_accum(w_tile, nb, len, x_f32, m0, mb, K, kc0, acc);
                }
                for (int nr = 0; nr < nb; ++nr) {
                    float s = sc[static_cast<size_t>(n0 + nr) * n_g + gi];
                    if constexpr (SYM) {
                        for (int mr = 0; mr < mb; ++mr) {
                            out[static_cast<size_t>(m0 + mr) * N + n0 + nr] += s * acc[mr][nr];
                        }
                    } else {
                        float z = zp[static_cast<size_t>(n0 + nr) * n_g + gi];
                        for (int mr = 0; mr < mb; ++mr) {
                            out[static_cast<size_t>(m0 + mr) * N + n0 + nr] += s * (acc[mr][nr] - z * x_gsum[static_cast<size_t>(m0 + mr) * n_g + gi]);
                        }
                    }
                }
            }
        }
    }
}

// Decode-once-per-tile GEMM for E8 (decode every 8-element block ONCE for all M batch rows!)
template <int K_LVL>
static void e8_gemm_tile_n4(
    int M, int n0, int nb, int K, int B, int row_bytes, int g_blk, int n_g,
    const uint8_t* KIRI_RESTRICT codes,
    const float* KIRI_RESTRICT sc,
    const float* KIRI_RESTRICT bias,
    const int8_t* KIRI_RESTRICT lut,
    const float* KIRI_RESTRICT x_f32,
    float* KIRI_RESTRICT out, int N
) {
    for (int m = 0; m < M; ++m) {
        float* o = out + static_cast<size_t>(m) * N + n0;
        for (int nr = 0; nr < nb; ++nr) o[nr] = bias ? bias[n0 + nr] : 0.0f;
    }

    float w_tile[4][128];
    for (int gi = 0; gi < n_g; ++gi) {
        int b0 = gi * g_blk;
        int b1 = kiri_min(B, b0 + g_blk);
        int c0 = b0 * 8;
        int c1 = kiri_min(K, b1 * 8);
        int g_len = c1 - c0;

        for (int m0 = 0; m0 < M; m0 += 32) {
            int mb = kiri_min(32, M - m0);
            float acc[32][4] = {};
            for (int bc0 = b0; bc0 < b1; bc0 += 16) {
                int bc1 = kiri_min(b1, bc0 + 16);
                int kc0 = bc0 * 8;
                int kc1 = kiri_min(K, bc1 * 8);
                int len = kc1 - kc0;
                for (int nr = 0; nr < nb; ++nr) {
                    const uint8_t* row = codes + static_cast<size_t>(n0 + nr) * row_bytes;
                    for (int b = bc0; b < bc1; ++b) {
                        int8_t tmp[8];
                        const int8_t* u4 = e8_decode_block_ptr<K_LVL>(row, b, B, lut, tmp);
                        int off = (b - bc0) * 8;
                        int ad = kiri_min(8, len - off);
#if KIRI_NEON
                        if (ad == 8) {
                            float32x4_t w0, w1;
                            load_i8x8_to_f32x4x2(u4, w0, w1);
                            vst1q_f32(w_tile[nr] + off, w0);
                            vst1q_f32(w_tile[nr] + off + 4, w1);
                        } else
#endif
                        {
                            for (int i = 0; i < ad; ++i) w_tile[nr][off + i] = static_cast<float>(u4[i]);
                        }
                    }
                }
                panel_dot_accum(w_tile, nb, len, x_f32, m0, mb, K, kc0, acc);
            }
            for (int nr = 0; nr < nb; ++nr) {
                float s = 0.25f * sc[static_cast<size_t>(n0 + nr) * n_g + gi];
                for (int mr = 0; mr < mb; ++mr) {
                    out[static_cast<size_t>(m0 + mr) * N + n0 + nr] += s * acc[mr][nr];
                }
            }
        }
        (void)g_len;
    }
}

// ---------------------------------------------------------------------------
// Dedicated E8-1.0 (`k=2`, 1 uint8 / 8 weights, 8 KB L1-resident FP32 LUT)
// Zero bit-unpacking, zero int8->f32 widening, direct L1 SIMD FMA!
// ---------------------------------------------------------------------------

#if KIRI_AVX2 || KIRI_AUTO_AVX2
static KIRI_AVX_TARGET inline void e8_k2_dot_avx2(
    const uint8_t* row, const float* lut_f32, const float* x_row, int b0, int fb1, float& a
) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int b = b0;
    for (; b + 1 < fb1; b += 2) {
        acc0 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(row[b]) << 3)),
                               _mm256_loadu_ps(x_row + b * 8), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(row[b + 1]) << 3)),
                               _mm256_loadu_ps(x_row + (b + 1) * 8), acc1);
    }
    for (; b < fb1; ++b) {
        acc0 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(row[b]) << 3)),
                               _mm256_loadu_ps(x_row + b * 8), acc0);
    }
    a = hsum_m256(_mm256_add_ps(acc0, acc1));
}
#endif

static void e8_k2_gemv_row1(
    int n, int K, int B, int row_bytes, int g_blk, int n_g,
    const uint8_t* KIRI_RESTRICT codes,
    const float* KIRI_RESTRICT sc,
    const float* KIRI_RESTRICT bias,
    const float* KIRI_RESTRICT lut_f32,
    const float* KIRI_RESTRICT x_row,
    float* KIRI_RESTRICT out
) {
    const uint8_t* row = codes + static_cast<size_t>(n) * row_bytes;
    int full_B = K / 8;
    int tail = K & 7;
    float tot = bias ? bias[n] : 0.0f;

    for (int gi = 0; gi < n_g; ++gi) {
        int b0 = gi * g_blk;
        int b1 = kiri_min(B, b0 + g_blk);
        int fb1 = kiri_min(full_B, b1);
        float a = 0.0f;
#if KIRI_NEON
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        int b = b0;
        for (; b + 1 < fb1; b += 2) {
            const float* w0 = lut_f32 + (static_cast<uint32_t>(row[b]) << 3);
            const float* w1 = lut_f32 + (static_cast<uint32_t>(row[b + 1]) << 3);
            const float* xp = x_row + b * 8;
            acc0 = vfmaq_f32(acc0, vld1q_f32(w0),     vld1q_f32(xp));
            acc1 = vfmaq_f32(acc1, vld1q_f32(w0 + 4), vld1q_f32(xp + 4));
            acc0 = vfmaq_f32(acc0, vld1q_f32(w1),     vld1q_f32(xp + 8));
            acc1 = vfmaq_f32(acc1, vld1q_f32(w1 + 4), vld1q_f32(xp + 12));
        }
        for (; b < fb1; ++b) {
            const float* w = lut_f32 + (static_cast<uint32_t>(row[b]) << 3);
            const float* xp = x_row + b * 8;
            acc0 = vfmaq_f32(acc0, vld1q_f32(w),     vld1q_f32(xp));
            acc1 = vfmaq_f32(acc1, vld1q_f32(w + 4), vld1q_f32(xp + 4));
        }
        a = hsum_f32x4(vaddq_f32(acc0, acc1));
#elif KIRI_WASM_SIMD128
        v128_t acc0 = wasm_f32x4_splat(0.0f);
        v128_t acc1 = wasm_f32x4_splat(0.0f);
        for (int b = b0; b < fb1; ++b) {
            const float* w = lut_f32 + (static_cast<uint32_t>(row[b]) << 3);
            const float* xp = x_row + b * 8;
            acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_v128_load(w),     wasm_v128_load(xp)));
            acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_v128_load(w + 4), wasm_v128_load(xp + 4)));
        }
        a = hsum_v128_f32(wasm_f32x4_add(acc0, acc1));
#else
#if KIRI_AVX2 || KIRI_AUTO_AVX2
        if (use_avx2) {
            e8_k2_dot_avx2(row, lut_f32, x_row, b0, fb1, a);
        } else
#endif
        {
            for (int b = b0; b < fb1; ++b) {
                const float* w = lut_f32 + (static_cast<uint32_t>(row[b]) << 3);
                const float* xp = x_row + b * 8;
                for (int i = 0; i < 8; ++i) a += w[i] * xp[i];
            }
        }
#endif
        if (tail > 0 && b1 == B) {
            const float* w = lut_f32 + (static_cast<uint32_t>(row[B - 1]) << 3);
            const float* xp = x_row + (B - 1) * 8;
            for (int i = 0; i < tail; ++i) a += w[i] * xp[i];
        }
        tot += a * sc[static_cast<size_t>(n) * n_g + gi];
    }
    out[n] = tot;
}

#if KIRI_AVX2 || KIRI_AUTO_AVX2
static KIRI_AVX_TARGET inline void e8_k2_dot4_avx2(
    const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
    const float* lut_f32, const float* x_row, int b0, int fb1,
    float& a0, float& a1, float& a2, float& a3
) {
    __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
    __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
    int b = b0;
    for (; b + 1 < fb1; b += 2) {
        __m256 xa = _mm256_loadu_ps(x_row + b * 8);
        __m256 xb = _mm256_loadu_ps(x_row + (b + 1) * 8);
        v0 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(r0[b]) << 3)), xa, v0);
        v1 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(r1[b]) << 3)), xa, v1);
        v2 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(r2[b]) << 3)), xa, v2);
        v3 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(r3[b]) << 3)), xa, v3);
        v0 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(r0[b + 1]) << 3)), xb, v0);
        v1 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(r1[b + 1]) << 3)), xb, v1);
        v2 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(r2[b + 1]) << 3)), xb, v2);
        v3 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(r3[b + 1]) << 3)), xb, v3);
    }
    for (; b < fb1; ++b) {
        __m256 xv = _mm256_loadu_ps(x_row + b * 8);
        v0 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(r0[b]) << 3)), xv, v0);
        v1 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(r1[b]) << 3)), xv, v1);
        v2 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(r2[b]) << 3)), xv, v2);
        v3 = _mm256_fmadd_ps(_mm256_load_ps(lut_f32 + (static_cast<uint32_t>(r3[b]) << 3)), xv, v3);
    }
    a0 = hsum_m256(v0); a1 = hsum_m256(v1); a2 = hsum_m256(v2); a3 = hsum_m256(v3);
}
#endif

static void e8_k2_gemv_rows4(
    int n0, int K, int B, int row_bytes, int g_blk, int n_g,
    const uint8_t* KIRI_RESTRICT codes,
    const float* KIRI_RESTRICT sc,
    const float* KIRI_RESTRICT bias,
    const float* KIRI_RESTRICT lut_f32,
    const float* KIRI_RESTRICT x_row,
    float* KIRI_RESTRICT out
) {
    const uint8_t* r0 = codes + static_cast<size_t>(n0 + 0) * row_bytes;
    const uint8_t* r1 = codes + static_cast<size_t>(n0 + 1) * row_bytes;
    const uint8_t* r2 = codes + static_cast<size_t>(n0 + 2) * row_bytes;
    const uint8_t* r3 = codes + static_cast<size_t>(n0 + 3) * row_bytes;
    int full_B = K / 8;
    int tail = K & 7;

    float tot0 = bias ? bias[n0 + 0] : 0.0f;
    float tot1 = bias ? bias[n0 + 1] : 0.0f;
    float tot2 = bias ? bias[n0 + 2] : 0.0f;
    float tot3 = bias ? bias[n0 + 3] : 0.0f;

    for (int gi = 0; gi < n_g; ++gi) {
        int b0 = gi * g_blk;
        int b1 = kiri_min(B, b0 + g_blk);
        int fb1 = kiri_min(full_B, b1);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#if KIRI_NEON
        float32x4_t v0a = vdupq_n_f32(0.0f), v0b = vdupq_n_f32(0.0f);
        float32x4_t v1a = vdupq_n_f32(0.0f), v1b = vdupq_n_f32(0.0f);
        float32x4_t v2a = vdupq_n_f32(0.0f), v2b = vdupq_n_f32(0.0f);
        float32x4_t v3a = vdupq_n_f32(0.0f), v3b = vdupq_n_f32(0.0f);
        int b = b0;
        for (; b + 3 < fb1; b += 4) {
            if ((b & 15) == 0) {
                KIRI_PREFETCH(r0 + b + 64);
                KIRI_PREFETCH(r1 + b + 64);
                KIRI_PREFETCH(r2 + b + 64);
                KIRI_PREFETCH(r3 + b + 64);
            }
            const float* xp = x_row + b * 8;
            float32x4_t x0 = vld1q_f32(xp);
            float32x4_t x1 = vld1q_f32(xp + 4);
            float32x4_t x2 = vld1q_f32(xp + 8);
            float32x4_t x3 = vld1q_f32(xp + 12);
            float32x4_t x4 = vld1q_f32(xp + 16);
            float32x4_t x5 = vld1q_f32(xp + 20);
            float32x4_t x6 = vld1q_f32(xp + 24);
            float32x4_t x7 = vld1q_f32(xp + 28);
            #define KIRI_E8K2_ROW4(RR, VVA, VVB) do { \
                const float* w0 = lut_f32 + (static_cast<uint32_t>((RR)[b + 0]) << 3); \
                const float* w1 = lut_f32 + (static_cast<uint32_t>((RR)[b + 1]) << 3); \
                const float* w2 = lut_f32 + (static_cast<uint32_t>((RR)[b + 2]) << 3); \
                const float* w3 = lut_f32 + (static_cast<uint32_t>((RR)[b + 3]) << 3); \
                VVA = vfmaq_f32(VVA, vld1q_f32(w0),     x0); \
                VVB = vfmaq_f32(VVB, vld1q_f32(w0 + 4), x1); \
                VVA = vfmaq_f32(VVA, vld1q_f32(w1),     x2); \
                VVB = vfmaq_f32(VVB, vld1q_f32(w1 + 4), x3); \
                VVA = vfmaq_f32(VVA, vld1q_f32(w2),     x4); \
                VVB = vfmaq_f32(VVB, vld1q_f32(w2 + 4), x5); \
                VVA = vfmaq_f32(VVA, vld1q_f32(w3),     x6); \
                VVB = vfmaq_f32(VVB, vld1q_f32(w3 + 4), x7); \
            } while (0)
            KIRI_E8K2_ROW4(r0, v0a, v0b);
            KIRI_E8K2_ROW4(r1, v1a, v1b);
            KIRI_E8K2_ROW4(r2, v2a, v2b);
            KIRI_E8K2_ROW4(r3, v3a, v3b);
            #undef KIRI_E8K2_ROW4
        }
        for (; b < fb1; ++b) {
            const float* xp = x_row + b * 8;
            float32x4_t x0 = vld1q_f32(xp);
            float32x4_t x1 = vld1q_f32(xp + 4);
            const float* w0 = lut_f32 + (static_cast<uint32_t>(r0[b]) << 3);
            const float* w1 = lut_f32 + (static_cast<uint32_t>(r1[b]) << 3);
            const float* w2 = lut_f32 + (static_cast<uint32_t>(r2[b]) << 3);
            const float* w3 = lut_f32 + (static_cast<uint32_t>(r3[b]) << 3);
            v0a = vfmaq_f32(v0a, vld1q_f32(w0), x0); v0b = vfmaq_f32(v0b, vld1q_f32(w0 + 4), x1);
            v1a = vfmaq_f32(v1a, vld1q_f32(w1), x0); v1b = vfmaq_f32(v1b, vld1q_f32(w1 + 4), x1);
            v2a = vfmaq_f32(v2a, vld1q_f32(w2), x0); v2b = vfmaq_f32(v2b, vld1q_f32(w2 + 4), x1);
            v3a = vfmaq_f32(v3a, vld1q_f32(w3), x0); v3b = vfmaq_f32(v3b, vld1q_f32(w3 + 4), x1);
        }
        a0 = hsum_f32x4(vaddq_f32(v0a, v0b));
        a1 = hsum_f32x4(vaddq_f32(v1a, v1b));
        a2 = hsum_f32x4(vaddq_f32(v2a, v2b));
        a3 = hsum_f32x4(vaddq_f32(v3a, v3b));
#elif KIRI_WASM_SIMD128
        v128_t v0a = wasm_f32x4_splat(0.0f), v0b = wasm_f32x4_splat(0.0f);
        v128_t v1a = wasm_f32x4_splat(0.0f), v1b = wasm_f32x4_splat(0.0f);
        v128_t v2a = wasm_f32x4_splat(0.0f), v2b = wasm_f32x4_splat(0.0f);
        v128_t v3a = wasm_f32x4_splat(0.0f), v3b = wasm_f32x4_splat(0.0f);
        for (int b = b0; b < fb1; ++b) {
            const float* xp = x_row + b * 8;
            v128_t x0 = wasm_v128_load(xp);
            v128_t x1 = wasm_v128_load(xp + 4);
            const float* w0 = lut_f32 + (static_cast<uint32_t>(r0[b]) << 3);
            const float* w1 = lut_f32 + (static_cast<uint32_t>(r1[b]) << 3);
            const float* w2 = lut_f32 + (static_cast<uint32_t>(r2[b]) << 3);
            const float* w3 = lut_f32 + (static_cast<uint32_t>(r3[b]) << 3);
            v0a = wasm_f32x4_add(v0a, wasm_f32x4_mul(wasm_v128_load(w0), x0));
            v0b = wasm_f32x4_add(v0b, wasm_f32x4_mul(wasm_v128_load(w0 + 4), x1));
            v1a = wasm_f32x4_add(v1a, wasm_f32x4_mul(wasm_v128_load(w1), x0));
            v1b = wasm_f32x4_add(v1b, wasm_f32x4_mul(wasm_v128_load(w1 + 4), x1));
            v2a = wasm_f32x4_add(v2a, wasm_f32x4_mul(wasm_v128_load(w2), x0));
            v2b = wasm_f32x4_add(v2b, wasm_f32x4_mul(wasm_v128_load(w2 + 4), x1));
            v3a = wasm_f32x4_add(v3a, wasm_f32x4_mul(wasm_v128_load(w3), x0));
            v3b = wasm_f32x4_add(v3b, wasm_f32x4_mul(wasm_v128_load(w3 + 4), x1));
        }
        a0 = hsum_v128_f32(wasm_f32x4_add(v0a, v0b));
        a1 = hsum_v128_f32(wasm_f32x4_add(v1a, v1b));
        a2 = hsum_v128_f32(wasm_f32x4_add(v2a, v2b));
        a3 = hsum_v128_f32(wasm_f32x4_add(v3a, v3b));
#else
#if KIRI_AVX2 || KIRI_AUTO_AVX2
        if (use_avx2) {
            e8_k2_dot4_avx2(r0, r1, r2, r3, lut_f32, x_row, b0, fb1, a0, a1, a2, a3);
        } else
#endif
        {
            for (int b = b0; b < fb1; ++b) {
                const float* xp = x_row + b * 8;
                const float* w0 = lut_f32 + (static_cast<uint32_t>(r0[b]) << 3);
                const float* w1 = lut_f32 + (static_cast<uint32_t>(r1[b]) << 3);
                const float* w2 = lut_f32 + (static_cast<uint32_t>(r2[b]) << 3);
                const float* w3 = lut_f32 + (static_cast<uint32_t>(r3[b]) << 3);
                for (int i = 0; i < 8; ++i) {
                    float xv = xp[i];
                    a0 += w0[i] * xv; a1 += w1[i] * xv; a2 += w2[i] * xv; a3 += w3[i] * xv;
                }
            }
        }
#endif
        if (tail > 0 && b1 == B) {
            const float* xp = x_row + (B - 1) * 8;
            const float* w0 = lut_f32 + (static_cast<uint32_t>(r0[B - 1]) << 3);
            const float* w1 = lut_f32 + (static_cast<uint32_t>(r1[B - 1]) << 3);
            const float* w2 = lut_f32 + (static_cast<uint32_t>(r2[B - 1]) << 3);
            const float* w3 = lut_f32 + (static_cast<uint32_t>(r3[B - 1]) << 3);
            for (int i = 0; i < tail; ++i) {
                float xv = xp[i];
                a0 += w0[i] * xv; a1 += w1[i] * xv; a2 += w2[i] * xv; a3 += w3[i] * xv;
            }
        }
        tot0 += a0 * sc[static_cast<size_t>(n0 + 0) * n_g + gi];
        tot1 += a1 * sc[static_cast<size_t>(n0 + 1) * n_g + gi];
        tot2 += a2 * sc[static_cast<size_t>(n0 + 2) * n_g + gi];
        tot3 += a3 * sc[static_cast<size_t>(n0 + 3) * n_g + gi];
    }
    out[n0 + 0] = tot0;
    out[n0 + 1] = tot1;
    out[n0 + 2] = tot2;
    out[n0 + 3] = tot3;
}

static void e8_k2_gemm_tile_n4(
    int M, int n0, int nb, int K, int B, int row_bytes, int g_blk, int n_g,
    const uint8_t* KIRI_RESTRICT codes,
    const float* KIRI_RESTRICT sc,
    const float* KIRI_RESTRICT bias,
    const float* KIRI_RESTRICT lut_f32,
    const float* KIRI_RESTRICT x_f32,
    float* KIRI_RESTRICT out, int N
) {
    for (int m = 0; m < M; ++m) {
        float* o = out + static_cast<size_t>(m) * N + n0;
        for (int nr = 0; nr < nb; ++nr) o[nr] = bias ? bias[n0 + nr] : 0.0f;
    }

    alignas(64) float w_tile[4][128];
    for (int gi = 0; gi < n_g; ++gi) {
        int b0 = gi * g_blk;
        int b1 = kiri_min(B, b0 + g_blk);

        for (int m0 = 0; m0 < M; m0 += 32) {
            int mb = kiri_min(32, M - m0);
            float acc[32][4] = {};
            for (int bc0 = b0; bc0 < b1; bc0 += 16) {
                int bc1 = kiri_min(b1, bc0 + 16);
                int kc0 = bc0 * 8;
                int kc1 = kiri_min(K, bc1 * 8);
                int len = kc1 - kc0;
                for (int nr = 0; nr < nb; ++nr) {
                    const uint8_t* row = codes + static_cast<size_t>(n0 + nr) * row_bytes;
                    for (int b = bc0; b < bc1; ++b) {
                        const float* w = lut_f32 + (static_cast<uint32_t>(row[b]) << 3);
                        int off = (b - bc0) * 8;
                        int ad = kiri_min(8, len - off);
#if KIRI_NEON
                        if (ad == 8) {
                            vst1q_f32(w_tile[nr] + off,     vld1q_f32(w));
                            vst1q_f32(w_tile[nr] + off + 4, vld1q_f32(w + 4));
                        } else
#elif KIRI_AVX2
                        if (ad == 8) {
                            _mm256_store_ps(w_tile[nr] + off, _mm256_load_ps(w));
                        } else
#elif KIRI_WASM_SIMD128
                        if (ad == 8) {
                            wasm_v128_store(w_tile[nr] + off,     wasm_v128_load(w));
                            wasm_v128_store(w_tile[nr] + off + 4, wasm_v128_load(w + 4));
                        } else
#endif
                        {
                            for (int i = 0; i < ad; ++i) w_tile[nr][off + i] = w[i];
                        }
                    }
                }
                panel_dot_accum(w_tile, nb, len, x_f32, m0, mb, K, kc0, acc);
            }
            for (int nr = 0; nr < nb; ++nr) {
                float s = sc[static_cast<size_t>(n0 + nr) * n_g + gi];
                for (int mr = 0; mr < mb; ++mr) {
                    out[static_cast<size_t>(m0 + mr) * N + n0 + nr] += s * acc[mr][nr];
                }
            }
        }
    }
}

static void dispatch_e8_k2(
    int M, int N, int K, int B, int row_bytes, int g_blk, int n_g,
    const uint8_t* codes, const float* sc, const float* bias,
    const float* lut_f32, const float* x_f32, float* out_f32
) {
    ThreadPool& pool = get_pool();
    if (M == 1) {
        int n_blocks4 = N / 4;
        pool.parallel_for(n_blocks4, 16, [&](int b0, int b1) {
            for (int bi = b0; bi < b1; ++bi) {
                e8_k2_gemv_rows4(bi * 4, K, B, row_bytes, g_blk, n_g, codes, sc, bias, lut_f32, x_f32, out_f32);
            }
        });
        for (int n = n_blocks4 * 4; n < N; ++n) {
            e8_k2_gemv_row1(n, K, B, row_bytes, g_blk, n_g, codes, sc, bias, lut_f32, x_f32, out_f32);
        }
    } else {
        int n_tiles = (N + 3) / 4;
        pool.parallel_for(n_tiles, 8, [&](int t0, int t1) {
            for (int ti = t0; ti < t1; ++ti) {
                int n0 = ti * 4;
                int nb = kiri_min(4, N - n0);
                e8_k2_gemm_tile_n4(M, n0, nb, K, B, row_bytes, g_blk, n_g, codes, sc, bias, lut_f32, x_f32, out_f32, N);
            }
        });
    }
}

template <int K_LVL>
static void dispatch_e8(
    int M, int N, int K, int B, int row_bytes, int g_blk, int n_g,
    const uint8_t* codes, const float* sc, const float* bias,
    const int8_t* lut, const float* x_f32, float* out_f32
) {
    ThreadPool& pool = get_pool();
    if (M == 1) {
        int n_blocks4 = N / 4;
        pool.parallel_for(n_blocks4, 16, [&](int b0, int b1) {
            for (int bi = b0; bi < b1; ++bi) {
                e8_gemv_rows4<K_LVL>(bi * 4, K, B, row_bytes, g_blk, n_g, codes, sc, bias, lut, x_f32, out_f32);
            }
        });
        for (int n = n_blocks4 * 4; n < N; ++n) {
            e8_gemv_row1<K_LVL>(n, K, B, row_bytes, g_blk, n_g, codes, sc, bias, lut, x_f32, out_f32);
        }
    } else {
        int n_tiles = (N + 3) / 4;
        pool.parallel_for(n_tiles, 8, [&](int t0, int t1) {
            for (int ti = t0; ti < t1; ++ti) {
                int n0 = ti * 4;
                int nb = kiri_min(4, N - n0);
                e8_gemm_tile_n4<K_LVL>(M, n0, nb, K, B, row_bytes, g_blk, n_g, codes, sc, bias, lut, x_f32, out_f32, N);
            }
        });
    }
}

#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
static KIRI_AVX_TARGET inline void store_f16_avx2(
    const float* src, uint16_t* d, size_t n, size_t& i
) {
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i), h);
    }
}
#endif

static void store_out_from_f32(const float* src, void* dst, int dtype, size_t n) {
    if (dtype == DT_F32) {
        kiri_memcpy(dst, src, n * sizeof(float));
        return;
    }
    if (dtype == DT_F16) {
        uint16_t* d = static_cast<uint16_t*>(dst);
        size_t i = 0;
#if KIRI_NEON
        for (; i + 8 <= n; i += 8) {
            float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + i));
            float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + i + 4));
            vst1q_u16(d + i, vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
        }
#elif (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
        if (use_avx2) store_f16_avx2(src, d, n, i);
#endif
        for (; i < n; ++i) d[i] = f32_to_f16_bits(src[i]);
        return;
    }
    if (dtype == DT_BF16) {
        uint16_t* d = static_cast<uint16_t*>(dst);
        for (size_t i = 0; i < n; ++i) d[i] = f32_to_bf16_bits(src[i]);
    }
}

KIRI_INLINE void fwht_in_place_f32(float* buf, int block_size) {
    for (int h = 1; h < block_size; h <<= 1) {
        int step = h << 1;
#if KIRI_WASM_SIMD128
        if (h >= 4) {
            for (int i = 0; i < block_size; i += step) {
                for (int j = 0; j < h; j += 4) {
                    v128_t a = wasm_v128_load(buf + i + j);
                    v128_t b = wasm_v128_load(buf + i + j + h);
                    wasm_v128_store(buf + i + j,     wasm_f32x4_add(a, b));
                    wasm_v128_store(buf + i + j + h, wasm_f32x4_sub(a, b));
                }
            }
            continue;
        }
#endif
        for (int i = 0; i < block_size; i += step) {
            for (int j = 0; j < h; ++j) {
                float a = buf[i + j];
                float b = buf[i + j + h];
                buf[i + j]     = a + b;
                buf[i + j + h] = a - b;
            }
        }
    }
}

#if KIRI_AVX2 || KIRI_AUTO_AVX2
static KIRI_AVX_TARGET inline void dot_avx2(
    const float* a, const float* b, int& j, int n, float& acc
) {
    __m256 v0 = _mm256_setzero_ps();
    for (; j + 8 <= n; j += 8) {
        v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), v0);
    }
    acc = hsum_m256(v0);
}
#endif

KIRI_INLINE float f32_dot(const float* KIRI_RESTRICT a, const float* KIRI_RESTRICT b, int n) {
    int j = 0;
    float acc = 0.0f;
#if KIRI_NEON
    float32x4_t v0 = vdupq_n_f32(0.0f);
    float32x4_t v1 = vdupq_n_f32(0.0f);
    for (; j + 8 <= n; j += 8) {
        v0 = vfmaq_f32(v0, vld1q_f32(a + j), vld1q_f32(b + j));
        v1 = vfmaq_f32(v1, vld1q_f32(a + j + 4), vld1q_f32(b + j + 4));
    }
    acc = hsum_f32x4(vaddq_f32(v0, v1));
#elif KIRI_AVX2 || KIRI_AUTO_AVX2
    if (use_avx2) dot_avx2(a, b, j, n, acc);
#elif KIRI_WASM_SIMD128
    v128_t v0 = wasm_f32x4_splat(0.0f);
    v128_t v1 = wasm_f32x4_splat(0.0f);
    for (; j + 8 <= n; j += 8) {
        v0 = wasm_f32x4_add(v0, wasm_f32x4_mul(wasm_v128_load(a + j), wasm_v128_load(b + j)));
        v1 = wasm_f32x4_add(v1, wasm_f32x4_mul(wasm_v128_load(a + j + 4), wasm_v128_load(b + j + 4)));
    }
    acc = hsum_v128_f32(wasm_f32x4_add(v0, v1));
#endif
    for (; j < n; ++j) acc += a[j] * b[j];
    return acc;
}

bool prepare_scratch(ScratchBuf*& storage, const ScratchPlan& plan) {
    (void)get_pool();
    if (plan.uses_e8) {
        (void)ensure_e8_lut_k2_f32();
        (void)ensure_e8_lut_k3();
        (void)ensure_e8_lut_k4();
    }
    storage = new ScratchBuf();
    auto reserve = [](auto& buf, uint64_t n) {
        return n == 0 || (n <= SIZE_MAX / sizeof(float) && ensure_vec(buf, static_cast<size_t>(n)));
    };
    auto& sb = *storage;
#if KIRI_HAS_CBLAS && !defined(__wasm__)
    if (!reserve(sb.e8_w_chunk, plan.e8_chunk)) return false;
#endif
    return reserve(sb.x_f32, plan.input) && reserve(sb.x_rot_f32, plan.rotated) &&
           reserve(sb.x_even, plan.split) && reserve(sb.x_odd, plan.split) &&
           reserve(sb.x_gsum, plan.sums) && reserve(sb.out_f32, plan.output) &&
           reserve(sb.scales_f32, plan.scales) && reserve(sb.zeros_f32, plan.zeros) &&
           reserve(sb.bias_f32, plan.bias);
}

} // namespace kiri_cpu

// ---------------------------------------------------------------------------
// Exported C API
// ---------------------------------------------------------------------------

extern "C" {

KIRI_EXPORT uint32_t kiri_cpu_features(void) {
    uint32_t features = 0;
    if (KIRI_HAS_CBLAS) features |= KIRI_CPU_CBLAS;
#if defined(KIRI_USE_ACCELERATE)
    features |= KIRI_CPU_ACCELERATE;
#endif
    if (kiri_cpu::use_avx2) features |= KIRI_CPU_AVX2_FMA;
    if (KIRI_NEON) features |= KIRI_CPU_NEON;
    if (KIRI_WASM_SIMD128) features |= KIRI_CPU_WASM_SIMD128;
    if (KIRI_AUTO_AVX2) features |= KIRI_CPU_RUNTIME_AVX2;
    return features;
}

KIRI_EXPORT void kiri_cpu_init(void) KIRI_ABI_TRY {
    (void)kiri_cpu::get_pool();
    (void)kiri_cpu::ensure_e8_lut_k2_f32();
    (void)kiri_cpu::ensure_e8_lut_k3();
    (void)kiri_cpu::ensure_e8_lut_k4();
} KIRI_CATCH_VOID

KIRI_EXPORT int kiri_cpu_num_threads(void) KIRI_ABI_TRY {
    return kiri_cpu::get_pool().num_threads();
} KIRI_CATCH_STATUS

KIRI_EXPORT void kiri_cpu_set_num_threads(int n) KIRI_ABI_TRY {
    kiri_cpu::get_pool().set_num_threads(n);
} KIRI_CATCH_VOID

KIRI_EXPORT void kiri_cpu_reserve_scratch(
    size_t max_mk, size_t max_mn, size_t max_n_sc, size_t max_n
) KIRI_ABI_TRY {
    using namespace kiri_cpu;
    (void)get_pool();
    (void)ensure_e8_lut_k2_f32();
    (void)ensure_e8_lut_k3();
    (void)ensure_e8_lut_k4();
    ScratchBuf& sb = active_scratch();
    if (max_mk > 0) {
        ensure_vec(sb.x_f32, max_mk);
        ensure_vec(sb.x_rot_f32, max_mk);
        ensure_vec(sb.x_even, (max_mk + 1) / 2);
        ensure_vec(sb.x_odd, (max_mk + 1) / 2);
        ensure_vec(sb.x_gsum, max_mk);
    }
    if (max_mn > 0) {
        ensure_vec(sb.out_f32, max_mn);
    }
    if (max_n_sc > 0) {
        ensure_vec(sb.scales_f32, max_n_sc);
        ensure_vec(sb.zeros_f32, max_n_sc);
    }
    if (max_n > 0) {
        ensure_vec(sb.bias_f32, max_n);
    }
} KIRI_CATCH_VOID

KIRI_EXPORT void kiri_cpu_reserve_e8_chunk(size_t max_k) KIRI_ABI_TRY {
#if !defined(__wasm__)
    using namespace kiri_cpu;
    if (max_k > 0) {
        ensure_vec(active_scratch().e8_w_chunk, static_cast<size_t>(256) * max_k);
    }
#else
    (void)max_k;
#endif
} KIRI_CATCH_VOID

KIRI_EXPORT int kiri_cpu_w4_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const uint8_t* qweight_packed,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    const void* bias, int b_dtype,
    void* out,
    int group_size, int symmetric
) KIRI_ABI_TRY {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (!x || !qweight_packed || !scales || !out) return -1;

    using namespace kiri_cpu;
    bool sym = (symmetric != 0) || (zeros == nullptr);
    int g = (group_size <= 0) ? K : kiri_min(K, group_size);
    int n_g = (K + g - 1) / g;
    int K_half = (K + 1) / 2;
    int K_packed = K_half;
    float min_s = (s_dtype == DT_F16) ? KIRI_MIN_SCALE_F16 : KIRI_MIN_SCALE_F32;

    ScratchBuf& sb = active_scratch();
    const float* x_f32_ptr = nullptr;
    if (x_dtype == DT_F32) {
        x_f32_ptr = static_cast<const float*>(x);
    } else {
        float* xf = ensure_vec(sb.x_f32, static_cast<size_t>(M) * K);
        if (!xf) return KIRI_ERR_OOM;
        convert_to_f32(x, x_dtype, xf, static_cast<size_t>(M) * K);
        x_f32_ptr = xf;
    }

    float* out_f32 = (x_dtype == DT_F32)
        ? static_cast<float*>(out)
        : ensure_vec(sb.out_f32, static_cast<size_t>(M) * N);
    if (!out_f32) return KIRI_ERR_OOM;

#if KIRI_HAS_CBLAS && !defined(__wasm__)
    // L2-hot Chunked Dequant (CHUNK_N = 256) + BLAS-3 cblas_sgemm hybrid for M >= 16.
    if (M >= 16) {
        static constexpr int CHUNK_N = 256;
        const int max_chunk = kiri_min(N, CHUNK_N);
        float* w_chunk = ensure_vec(sb.e8_w_chunk, static_cast<size_t>(max_chunk) * static_cast<size_t>(K));
        if (!w_chunk) return KIRI_ERR_OOM;
        for (int n0 = 0; n0 < N; n0 += CHUNK_N) {
            const int cur_n = kiri_min(CHUNK_N, N - n0);
            int rc = kiri_cpu_w4_dequant_rows(
                qweight_packed, scales, s_dtype, sym ? nullptr : zeros, z_dtype,
                w_chunk, n0, cur_n, N, K, group_size, sym ? 1 : 0
            );
            if (rc != 0) return rc;
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasTrans,
                M, cur_n, K,
                1.0f,
                x_f32_ptr, K,
                w_chunk, K,
                0.0f,
                out_f32 + n0, N
            );
        }
        if (bias != nullptr) {
            const float* b_f32 = nullptr;
            if (b_dtype == DT_F32) {
                b_f32 = static_cast<const float*>(bias);
            } else {
                float* bf = ensure_vec(sb.bias_f32, static_cast<size_t>(N));
                if (!bf) return KIRI_ERR_OOM;
                convert_to_f32(bias, b_dtype, bf, static_cast<size_t>(N));
                b_f32 = bf;
            }
            auto add_bias = [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    float* row = out_f32 + static_cast<size_t>(m) * static_cast<size_t>(N);
                    int n = 0;
#if KIRI_NEON
                    for (; n + 4 <= N; n += 4) {
                        vst1q_f32(row + n, vaddq_f32(vld1q_f32(row + n), vld1q_f32(b_f32 + n)));
                    }
#elif KIRI_AVX2
                    for (; n + 8 <= N; n += 8) {
                        _mm256_storeu_ps(row + n, _mm256_add_ps(_mm256_loadu_ps(row + n), _mm256_loadu_ps(b_f32 + n)));
                    }
#endif
                    for (; n < N; ++n) row[n] += b_f32[n];
                }
            };
            if (static_cast<size_t>(M) * static_cast<size_t>(N) >= 16384) {
                get_pool().parallel_for(M, 4, add_bias);
            } else {
                add_bias(0, M);
            }
        }
        if (x_dtype != DT_F32) {
            store_out_from_f32(out_f32, out, x_dtype, static_cast<size_t>(M) * N);
        }
        return 0;
    }
#endif

    float* x_even = nullptr;
    float* x_odd  = nullptr;
    if (M == 1) {
        x_even = ensure_vec(sb.x_even, static_cast<size_t>(M) * K_half);
        x_odd  = ensure_vec(sb.x_odd,  static_cast<size_t>(M) * K_half);
        if (!x_even || !x_odd) return KIRI_ERR_OOM;
        prepare_x_split_w4(x_f32_ptr, M, K, x_even, x_odd);
    }

    float* x_gsum = nullptr;
    if (!sym) {
        x_gsum = ensure_vec(sb.x_gsum, static_cast<size_t>(M) * n_g);
        if (!x_gsum) return KIRI_ERR_OOM;
        compute_x_group_sums(x_f32_ptr, M, K, g, n_g, x_gsum);
    }

    ThreadPool& pool = get_pool();
#if KIRI_NEON
    // M==1 symmetric NEON fast path: read scales/bias inline inside parallel workers
    // to eliminate single-threaded conversion of N*n_g scales (e.g. 1.22M scales on lm_head).
    if (M == 1 && sym) {
        int n_blocks4 = N / 4;
        pool.parallel_for(n_blocks4, 16, [&](int b0, int b1) {
            const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
            const int8x16_t eight = vdupq_n_s8(8);
            for (int bi = b0; bi < b1; ++bi) {
                const int n0 = bi * 4;
                const uint8_t* p0 = qweight_packed + static_cast<size_t>(n0 + 0) * K_packed;
                const uint8_t* p1 = qweight_packed + static_cast<size_t>(n0 + 1) * K_packed;
                const uint8_t* p2 = qweight_packed + static_cast<size_t>(n0 + 2) * K_packed;
                const uint8_t* p3 = qweight_packed + static_cast<size_t>(n0 + 3) * K_packed;
                float tot0 = bias ? read_val_f32(bias, b_dtype, static_cast<size_t>(n0 + 0)) : 0.0f;
                float tot1 = bias ? read_val_f32(bias, b_dtype, static_cast<size_t>(n0 + 1)) : 0.0f;
                float tot2 = bias ? read_val_f32(bias, b_dtype, static_cast<size_t>(n0 + 2)) : 0.0f;
                float tot3 = bias ? read_val_f32(bias, b_dtype, static_cast<size_t>(n0 + 3)) : 0.0f;
                for (int gi = 0; gi < n_g; ++gi) {
                    const int c0 = gi * g;
                    const int c1 = kiri_min(K, c0 + g);
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    if ((c0 & 1) == 0 && (c1 & 1) == 0) {
                        int p = c0 >> 1;
                        const int pe = c1 >> 1;
                        float32x4_t v0a = vdupq_n_f32(0.0f), v0b = vdupq_n_f32(0.0f);
                        float32x4_t v1a = vdupq_n_f32(0.0f), v1b = vdupq_n_f32(0.0f);
                        float32x4_t v2a = vdupq_n_f32(0.0f), v2b = vdupq_n_f32(0.0f);
                        float32x4_t v3a = vdupq_n_f32(0.0f), v3b = vdupq_n_f32(0.0f);
                        for (; p + 16 <= pe; p += 16) {
                            if ((p & 63) == 0) {
                                KIRI_PREFETCH(p0 + p + 192);
                                KIRI_PREFETCH(p1 + p + 192);
                                KIRI_PREFETCH(p2 + p + 192);
                                KIRI_PREFETCH(p3 + p + 192);
                            }
                            float32x4_t xe0 = vld1q_f32(x_even + p);
                            float32x4_t xe1 = vld1q_f32(x_even + p + 4);
                            float32x4_t xe2 = vld1q_f32(x_even + p + 8);
                            float32x4_t xe3 = vld1q_f32(x_even + p + 12);
                            float32x4_t xo0 = vld1q_f32(x_odd + p);
                            float32x4_t xo1 = vld1q_f32(x_odd + p + 4);
                            float32x4_t xo2 = vld1q_f32(x_odd + p + 8);
                            float32x4_t xo3 = vld1q_f32(x_odd + p + 12);
                            #define KIRI_W4I_ROW(PP, VVA, VVB) do { \
                                uint8x16_t raw = vld1q_u8((PP) + p); \
                                int8x16_t ls = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), eight); \
                                int8x16_t hs = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), eight); \
                                int16x8_t la = vmovl_s8(vget_low_s8(ls)); \
                                int16x8_t lb = vmovl_s8(vget_high_s8(ls)); \
                                int16x8_t ha = vmovl_s8(vget_low_s8(hs)); \
                                int16x8_t hb = vmovl_s8(vget_high_s8(hs)); \
                                VVA = vfmaq_f32(VVA, vcvtq_f32_s32(vmovl_s16(vget_low_s16(la))),  xe0); \
                                VVB = vfmaq_f32(VVB, vcvtq_f32_s32(vmovl_s16(vget_high_s16(la))), xe1); \
                                VVA = vfmaq_f32(VVA, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lb))),  xe2); \
                                VVB = vfmaq_f32(VVB, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lb))), xe3); \
                                VVA = vfmaq_f32(VVA, vcvtq_f32_s32(vmovl_s16(vget_low_s16(ha))),  xo0); \
                                VVB = vfmaq_f32(VVB, vcvtq_f32_s32(vmovl_s16(vget_high_s16(ha))), xo1); \
                                VVA = vfmaq_f32(VVA, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hb))),  xo2); \
                                VVB = vfmaq_f32(VVB, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hb))), xo3); \
                            } while (0)
                            KIRI_W4I_ROW(p0, v0a, v0b);
                            KIRI_W4I_ROW(p1, v1a, v1b);
                            KIRI_W4I_ROW(p2, v2a, v2b);
                            KIRI_W4I_ROW(p3, v3a, v3b);
                            #undef KIRI_W4I_ROW
                        }
                        a0 = hsum_f32x4(vaddq_f32(v0a, v0b));
                        a1 = hsum_f32x4(vaddq_f32(v1a, v1b));
                        a2 = hsum_f32x4(vaddq_f32(v2a, v2b));
                        a3 = hsum_f32x4(vaddq_f32(v3a, v3b));
                        if (p < pe) {
                            w4_group_dot_1x1<true>(p0, x_even, x_odd, x_f32_ptr, p * 2, c1, a0);
                            w4_group_dot_1x1<true>(p1, x_even, x_odd, x_f32_ptr, p * 2, c1, a1);
                            w4_group_dot_1x1<true>(p2, x_even, x_odd, x_f32_ptr, p * 2, c1, a2);
                            w4_group_dot_1x1<true>(p3, x_even, x_odd, x_f32_ptr, p * 2, c1, a3);
                        }
                    } else {
                        w4_group_dot_1x1<true>(p0, x_even, x_odd, x_f32_ptr, c0, c1, a0);
                        w4_group_dot_1x1<true>(p1, x_even, x_odd, x_f32_ptr, c0, c1, a1);
                        w4_group_dot_1x1<true>(p2, x_even, x_odd, x_f32_ptr, c0, c1, a2);
                        w4_group_dot_1x1<true>(p3, x_even, x_odd, x_f32_ptr, c0, c1, a3);
                    }
                    tot0 += a0 * load_scale_clamped(scales, s_dtype, static_cast<size_t>(n0 + 0) * n_g + gi, min_s);
                    tot1 += a1 * load_scale_clamped(scales, s_dtype, static_cast<size_t>(n0 + 1) * n_g + gi, min_s);
                    tot2 += a2 * load_scale_clamped(scales, s_dtype, static_cast<size_t>(n0 + 2) * n_g + gi, min_s);
                    tot3 += a3 * load_scale_clamped(scales, s_dtype, static_cast<size_t>(n0 + 3) * n_g + gi, min_s);
                }
                out_f32[n0 + 0] = tot0;
                out_f32[n0 + 1] = tot1;
                out_f32[n0 + 2] = tot2;
                out_f32[n0 + 3] = tot3;
            }
        });
        for (int n = n_blocks4 * 4; n < N; ++n) {
            float tot = bias ? read_val_f32(bias, b_dtype, static_cast<size_t>(n)) : 0.0f;
            const uint8_t* rp = qweight_packed + static_cast<size_t>(n) * K_packed;
            for (int gi = 0; gi < n_g; ++gi) {
                int c0 = gi * g, c1 = kiri_min(K, c0 + g);
                float a = 0.0f;
                w4_group_dot_1x1<true>(rp, x_even, x_odd, x_f32_ptr, c0, c1, a);
                tot += a * load_scale_clamped(scales, s_dtype, static_cast<size_t>(n) * n_g + gi, min_s);
            }
            out_f32[n] = tot;
        }
        if (x_dtype != DT_F32) {
            store_out_from_f32(out_f32, out, x_dtype, static_cast<size_t>(M) * N);
        }
        return 0;
    }
#endif

    size_t n_sc = static_cast<size_t>(N) * n_g;
    float* sc_f32 = ensure_vec(sb.scales_f32, n_sc);
    float* zp_f32 = sym ? nullptr : ensure_vec(sb.zeros_f32, n_sc);
    float* b_f32  = bias ? ensure_vec(sb.bias_f32, static_cast<size_t>(N)) : nullptr;
    if (!sc_f32 || (!sym && !zp_f32) || (bias && !b_f32)) return KIRI_ERR_OOM;
    load_params_f32(scales, s_dtype, n_sc, min_s, true, sc_f32,
                    sym ? nullptr : zeros, z_dtype, sym ? 0 : n_sc, zp_f32,
                    bias, b_dtype, bias ? static_cast<size_t>(N) : 0, b_f32);
    if (M == 1) {
        int n_blocks4 = N / 4;
        if (sym) {
            pool.parallel_for(n_blocks4, 16, [&](int b0, int b1) {
                for (int bi = b0; bi < b1; ++bi) {
                    w4_gemv_rows4<true>(bi * 4, K, K_packed, g, n_g, qweight_packed, sc_f32, nullptr, b_f32,
                                        x_even, x_odd, x_f32_ptr, nullptr, out_f32);
                }
            });
            for (int n = n_blocks4 * 4; n < N; ++n) {
                float tot = b_f32 ? b_f32[n] : 0.0f;
                const uint8_t* rp = qweight_packed + static_cast<size_t>(n) * K_packed;
                for (int gi = 0; gi < n_g; ++gi) {
                    int c0 = gi * g, c1 = kiri_min(K, c0 + g);
                    float a = 0.0f;
                    w4_group_dot_1x1<true>(rp, x_even, x_odd, x_f32_ptr, c0, c1, a);
                    tot += a * sc_f32[static_cast<size_t>(n) * n_g + gi];
                }
                out_f32[n] = tot;
            }
        } else {
            pool.parallel_for(n_blocks4, 16, [&](int b0, int b1) {
                for (int bi = b0; bi < b1; ++bi) {
                    w4_gemv_rows4<false>(bi * 4, K, K_packed, g, n_g, qweight_packed, sc_f32, zp_f32, b_f32,
                                         x_even, x_odd, x_f32_ptr, x_gsum, out_f32);
                }
            });
            for (int n = n_blocks4 * 4; n < N; ++n) {
                float tot = b_f32 ? b_f32[n] : 0.0f;
                const uint8_t* rp = qweight_packed + static_cast<size_t>(n) * K_packed;
                for (int gi = 0; gi < n_g; ++gi) {
                    int c0 = gi * g, c1 = kiri_min(K, c0 + g);
                    float a = 0.0f;
                    w4_group_dot_1x1<false>(rp, x_even, x_odd, x_f32_ptr, c0, c1, a);
                    size_t idx = static_cast<size_t>(n) * n_g + gi;
                    tot += sc_f32[idx] * (a - zp_f32[idx] * x_gsum[gi]);
                }
                out_f32[n] = tot;
            }
        }
    } else {
        int n_tiles = (N + 3) / 4;
        if (sym) {
            pool.parallel_for(n_tiles, 8, [&](int t0, int t1) {
                for (int ti = t0; ti < t1; ++ti) {
                    int n0 = ti * 4;
                    int nb = kiri_min(4, N - n0);
                    w4_gemm_tile_n4<true>(M, n0, nb, K, K_packed, g, n_g,
                                          qweight_packed, sc_f32, nullptr, b_f32,
                                          x_f32_ptr, nullptr, out_f32, N);
                }
            });
        } else {
            pool.parallel_for(n_tiles, 8, [&](int t0, int t1) {
                for (int ti = t0; ti < t1; ++ti) {
                    int n0 = ti * 4;
                    int nb = kiri_min(4, N - n0);
                    w4_gemm_tile_n4<false>(M, n0, nb, K, K_packed, g, n_g,
                                           qweight_packed, sc_f32, zp_f32, b_f32,
                                           x_f32_ptr, x_gsum, out_f32, N);
                }
            });
        }
    }

    if (x_dtype != DT_F32) {
        store_out_from_f32(out_f32, out, x_dtype, static_cast<size_t>(M) * N);
    }
    return 0;
} KIRI_CATCH_STATUS

static int kiri_cpu_w8_linear_impl(
    int M, int N, int K,
    const void* x, int x_dtype,
    const int8_t* qweight,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    const void* bias, int b_dtype,
    void* out,
    int group_size, int symmetric
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (!x || !qweight || !scales || !out) return -1;

    using namespace kiri_cpu;
    bool sym = (symmetric != 0) || (zeros == nullptr);
    int g = (group_size <= 0) ? K : kiri_min(K, group_size);
    int n_g = (K + g - 1) / g;
    float min_s = (s_dtype == DT_F16) ? KIRI_MIN_SCALE_F16 : KIRI_MIN_SCALE_F32;

    ScratchBuf& sb = active_scratch();
    const float* x_f32_ptr = nullptr;
    if (x_dtype == DT_F32) {
        x_f32_ptr = static_cast<const float*>(x);
    } else {
        float* xf = ensure_vec(sb.x_f32, static_cast<size_t>(M) * K);
        if (!xf) return KIRI_ERR_OOM;
        convert_to_f32(x, x_dtype, xf, static_cast<size_t>(M) * K);
        x_f32_ptr = xf;
    }

    float* out_f32 = (x_dtype == DT_F32)
        ? static_cast<float*>(out)
        : ensure_vec(sb.out_f32, static_cast<size_t>(M) * N);
    if (!out_f32) return KIRI_ERR_OOM;

#if KIRI_HAS_CBLAS && !defined(__wasm__)
    // L2-hot Chunked Dequant (CHUNK_N = 256) + BLAS-3 cblas_sgemm hybrid for M >= 16.
    if (M >= 16) {
        static constexpr int CHUNK_N = 256;
        const int max_chunk = kiri_min(N, CHUNK_N);
        float* w_chunk = ensure_vec(sb.e8_w_chunk, static_cast<size_t>(max_chunk) * static_cast<size_t>(K));
        if (!w_chunk) return KIRI_ERR_OOM;
        for (int n0 = 0; n0 < N; n0 += CHUNK_N) {
            const int cur_n = kiri_min(CHUNK_N, N - n0);
            int rc = kiri_cpu_w8_dequant_rows(
                qweight, scales, s_dtype, sym ? nullptr : zeros, z_dtype,
                w_chunk, n0, cur_n, N, K, group_size, sym ? 1 : 0
            );
            if (rc != 0) return rc;
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasTrans,
                M, cur_n, K,
                1.0f,
                x_f32_ptr, K,
                w_chunk, K,
                0.0f,
                out_f32 + n0, N
            );
        }
        if (bias != nullptr) {
            const float* b_f32 = nullptr;
            if (b_dtype == DT_F32) {
                b_f32 = static_cast<const float*>(bias);
            } else {
                float* bf = ensure_vec(sb.bias_f32, static_cast<size_t>(N));
                if (!bf) return KIRI_ERR_OOM;
                convert_to_f32(bias, b_dtype, bf, static_cast<size_t>(N));
                b_f32 = bf;
            }
            auto add_bias = [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    float* row = out_f32 + static_cast<size_t>(m) * static_cast<size_t>(N);
                    int n = 0;
#if KIRI_NEON
                    for (; n + 4 <= N; n += 4) {
                        vst1q_f32(row + n, vaddq_f32(vld1q_f32(row + n), vld1q_f32(b_f32 + n)));
                    }
#elif KIRI_AVX2
                    for (; n + 8 <= N; n += 8) {
                        _mm256_storeu_ps(row + n, _mm256_add_ps(_mm256_loadu_ps(row + n), _mm256_loadu_ps(b_f32 + n)));
                    }
#endif
                    for (; n < N; ++n) row[n] += b_f32[n];
                }
            };
            if (static_cast<size_t>(M) * static_cast<size_t>(N) >= 16384) {
                get_pool().parallel_for(M, 4, add_bias);
            } else {
                add_bias(0, M);
            }
        }
        if (x_dtype != DT_F32) {
            store_out_from_f32(out_f32, out, x_dtype, static_cast<size_t>(M) * N);
        }
        return 0;
    }
#endif

    float* x_gsum = nullptr;
    if (!sym) {
        x_gsum = ensure_vec(sb.x_gsum, static_cast<size_t>(M) * n_g);
        if (!x_gsum) return KIRI_ERR_OOM;
        compute_x_group_sums(x_f32_ptr, M, K, g, n_g, x_gsum);
    }

    ThreadPool& pool = get_pool();
#if KIRI_NEON
    if (M == 1 && sym) {
        int n_blocks4 = N / 4;
        pool.parallel_for(n_blocks4, 16, [&](int b0, int b1) {
            for (int bi = b0; bi < b1; ++bi) {
                const int n0 = bi * 4;
                const int8_t* r0 = qweight + static_cast<size_t>(n0 + 0) * K;
                const int8_t* r1 = qweight + static_cast<size_t>(n0 + 1) * K;
                const int8_t* r2 = qweight + static_cast<size_t>(n0 + 2) * K;
                const int8_t* r3 = qweight + static_cast<size_t>(n0 + 3) * K;
                float tot0 = bias ? read_val_f32(bias, b_dtype, static_cast<size_t>(n0 + 0)) : 0.0f;
                float tot1 = bias ? read_val_f32(bias, b_dtype, static_cast<size_t>(n0 + 1)) : 0.0f;
                float tot2 = bias ? read_val_f32(bias, b_dtype, static_cast<size_t>(n0 + 2)) : 0.0f;
                float tot3 = bias ? read_val_f32(bias, b_dtype, static_cast<size_t>(n0 + 3)) : 0.0f;
                for (int gi = 0; gi < n_g; ++gi) {
                    const int c0 = gi * g;
                    const int c1 = kiri_min(K, c0 + g);
                    int j = c0;
                    float32x4_t v0a = vdupq_n_f32(0.0f), v0b = vdupq_n_f32(0.0f);
                    float32x4_t v1a = vdupq_n_f32(0.0f), v1b = vdupq_n_f32(0.0f);
                    float32x4_t v2a = vdupq_n_f32(0.0f), v2b = vdupq_n_f32(0.0f);
                    float32x4_t v3a = vdupq_n_f32(0.0f), v3b = vdupq_n_f32(0.0f);
                    for (; j + 16 <= c1; j += 16) {
                        if ((j & 63) == 0) {
                            KIRI_PREFETCH(r0 + j + 192);
                            KIRI_PREFETCH(r1 + j + 192);
                            KIRI_PREFETCH(r2 + j + 192);
                            KIRI_PREFETCH(r3 + j + 192);
                        }
                        float32x4_t x0 = vld1q_f32(x_f32_ptr + j);
                        float32x4_t x1 = vld1q_f32(x_f32_ptr + j + 4);
                        float32x4_t x2 = vld1q_f32(x_f32_ptr + j + 8);
                        float32x4_t x3 = vld1q_f32(x_f32_ptr + j + 12);
                        #define KIRI_W8I_ROW(RR, VVA, VVB) do { \
                            int8x16_t q8 = vld1q_s8((RR) + j); \
                            int16x8_t qa = vmovl_s8(vget_low_s8(q8)); \
                            int16x8_t qb = vmovl_s8(vget_high_s8(q8)); \
                            VVA = vfmaq_f32(VVA, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qa))),  x0); \
                            VVB = vfmaq_f32(VVB, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qa))), x1); \
                            VVA = vfmaq_f32(VVA, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qb))),  x2); \
                            VVB = vfmaq_f32(VVB, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qb))), x3); \
                        } while (0)
                        KIRI_W8I_ROW(r0, v0a, v0b);
                        KIRI_W8I_ROW(r1, v1a, v1b);
                        KIRI_W8I_ROW(r2, v2a, v2b);
                        KIRI_W8I_ROW(r3, v3a, v3b);
                        #undef KIRI_W8I_ROW
                    }
                    float a0 = hsum_f32x4(vaddq_f32(v0a, v0b));
                    float a1 = hsum_f32x4(vaddq_f32(v1a, v1b));
                    float a2 = hsum_f32x4(vaddq_f32(v2a, v2b));
                    float a3 = hsum_f32x4(vaddq_f32(v3a, v3b));
                    if (j < c1) {
                        w8_group_dot_1x1(r0, x_f32_ptr, j, c1, a0);
                        w8_group_dot_1x1(r1, x_f32_ptr, j, c1, a1);
                        w8_group_dot_1x1(r2, x_f32_ptr, j, c1, a2);
                        w8_group_dot_1x1(r3, x_f32_ptr, j, c1, a3);
                    }
                    tot0 += a0 * load_scale_clamped(scales, s_dtype, static_cast<size_t>(n0 + 0) * n_g + gi, min_s);
                    tot1 += a1 * load_scale_clamped(scales, s_dtype, static_cast<size_t>(n0 + 1) * n_g + gi, min_s);
                    tot2 += a2 * load_scale_clamped(scales, s_dtype, static_cast<size_t>(n0 + 2) * n_g + gi, min_s);
                    tot3 += a3 * load_scale_clamped(scales, s_dtype, static_cast<size_t>(n0 + 3) * n_g + gi, min_s);
                }
                out_f32[n0 + 0] = tot0;
                out_f32[n0 + 1] = tot1;
                out_f32[n0 + 2] = tot2;
                out_f32[n0 + 3] = tot3;
            }
        });
        for (int n = n_blocks4 * 4; n < N; ++n) {
            float tot = bias ? read_val_f32(bias, b_dtype, static_cast<size_t>(n)) : 0.0f;
            const int8_t* rp = qweight + static_cast<size_t>(n) * K;
            for (int gi = 0; gi < n_g; ++gi) {
                int c0 = gi * g, c1 = kiri_min(K, c0 + g);
                float a = 0.0f;
                w8_group_dot_1x1(rp, x_f32_ptr, c0, c1, a);
                tot += a * load_scale_clamped(scales, s_dtype, static_cast<size_t>(n) * n_g + gi, min_s);
            }
            out_f32[n] = tot;
        }
        if (x_dtype != DT_F32) {
            store_out_from_f32(out_f32, out, x_dtype, static_cast<size_t>(M) * N);
        }
        return 0;
    }
#endif

    size_t n_sc = static_cast<size_t>(N) * n_g;
    float* sc_f32 = ensure_vec(sb.scales_f32, n_sc);
    float* zp_f32 = sym ? nullptr : ensure_vec(sb.zeros_f32, n_sc);
    float* b_f32  = bias ? ensure_vec(sb.bias_f32, static_cast<size_t>(N)) : nullptr;
    if (!sc_f32 || (!sym && !zp_f32) || (bias && !b_f32)) return KIRI_ERR_OOM;
    load_params_f32(scales, s_dtype, n_sc, min_s, true, sc_f32,
                    sym ? nullptr : zeros, z_dtype, sym ? 0 : n_sc, zp_f32,
                    bias, b_dtype, bias ? static_cast<size_t>(N) : 0, b_f32);
    if (M == 1) {
        int n_blocks4 = N / 4;
        if (sym) {
            pool.parallel_for(n_blocks4, 16, [&](int b0, int b1) {
                for (int bi = b0; bi < b1; ++bi) {
                    w8_gemv_rows4<true>(bi * 4, K, g, n_g, qweight, sc_f32, nullptr, b_f32,
                                        x_f32_ptr, nullptr, out_f32);
                }
            });
            for (int n = n_blocks4 * 4; n < N; ++n) {
                float tot = b_f32 ? b_f32[n] : 0.0f;
                const int8_t* rp = qweight + static_cast<size_t>(n) * K;
                for (int gi = 0; gi < n_g; ++gi) {
                    int c0 = gi * g, c1 = kiri_min(K, c0 + g);
                    float a = 0.0f;
                    w8_group_dot_1x1(rp, x_f32_ptr, c0, c1, a);
                    tot += a * sc_f32[static_cast<size_t>(n) * n_g + gi];
                }
                out_f32[n] = tot;
            }
        } else {
            pool.parallel_for(n_blocks4, 16, [&](int b0, int b1) {
                for (int bi = b0; bi < b1; ++bi) {
                    w8_gemv_rows4<false>(bi * 4, K, g, n_g, qweight, sc_f32, zp_f32, b_f32,
                                         x_f32_ptr, x_gsum, out_f32);
                }
            });
            for (int n = n_blocks4 * 4; n < N; ++n) {
                float tot = b_f32 ? b_f32[n] : 0.0f;
                const int8_t* rp = qweight + static_cast<size_t>(n) * K;
                for (int gi = 0; gi < n_g; ++gi) {
                    int c0 = gi * g, c1 = kiri_min(K, c0 + g);
                    float a = 0.0f;
                    w8_group_dot_1x1(rp, x_f32_ptr, c0, c1, a);
                    size_t idx = static_cast<size_t>(n) * n_g + gi;
                    tot += sc_f32[idx] * (a - zp_f32[idx] * x_gsum[gi]);
                }
                out_f32[n] = tot;
            }
        }
    } else {
        int n_tiles = (N + 3) / 4;
        if (sym) {
            pool.parallel_for(n_tiles, 8, [&](int t0, int t1) {
                for (int ti = t0; ti < t1; ++ti) {
                    int n0 = ti * 4;
                    int nb = kiri_min(4, N - n0);
                    w8_gemm_tile_n4<true>(M, n0, nb, K, g, n_g,
                                          qweight, sc_f32, nullptr, b_f32,
                                          x_f32_ptr, nullptr, out_f32, N);
                }
            });
        } else {
            pool.parallel_for(n_tiles, 8, [&](int t0, int t1) {
                for (int ti = t0; ti < t1; ++ti) {
                    int n0 = ti * 4;
                    int nb = kiri_min(4, N - n0);
                    w8_gemm_tile_n4<false>(M, n0, nb, K, g, n_g,
                                           qweight, sc_f32, zp_f32, b_f32,
                                           x_f32_ptr, x_gsum, out_f32, N);
                }
            });
        }
    }

    if (x_dtype != DT_F32) {
        store_out_from_f32(out_f32, out, x_dtype, static_cast<size_t>(M) * N);
    }
    return 0;
}

KIRI_EXPORT int kiri_cpu_w8_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const int8_t* qweight,
    const void* scales, int s_dtype,
    const void* bias, int b_dtype,
    void* out,
    int group_size
) KIRI_ABI_TRY {
    return kiri_cpu_w8_linear_impl(
        M, N, K, x, x_dtype, qweight, scales, s_dtype, nullptr, KIRI_DT_NONE, bias, b_dtype, out, group_size, 1
    );
} KIRI_CATCH_STATUS

KIRI_EXPORT int kiri_cpu_w8_linear_ex(
    int M, int N, int K,
    const void* x, int x_dtype,
    const int8_t* qweight,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    const void* bias, int b_dtype,
    void* out,
    int group_size, int symmetric
) KIRI_ABI_TRY {
    return kiri_cpu_w8_linear_impl(
        M, N, K, x, x_dtype, qweight, scales, s_dtype, zeros, z_dtype, bias, b_dtype, out, group_size, symmetric
    );
} KIRI_CATCH_STATUS

KIRI_EXPORT int kiri_cpu_e8_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const uint8_t* codes,
    const void* scales, int s_dtype,
    const void* bias, int b_dtype,
    void* out,
    int k, int group_blocks
) KIRI_ABI_TRY {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (!x || !codes || !scales || !out) return -1;
    if (k < 2 || k > 6) return -2;

    using namespace kiri_cpu;
    int B = (K + 7) / 8;
    int g_blk = (group_blocks <= 0) ? B : kiri_min(B, group_blocks);
    int n_g = (B + g_blk - 1) / g_blk;
    int bits_per_block = 4 * k;
    int row_bytes = (B * bits_per_block + 7) / 8;

    ScratchBuf& sb = active_scratch();
    const float* x_f32_ptr = nullptr;
    if (x_dtype == DT_F32) {
        x_f32_ptr = static_cast<const float*>(x);
    } else {
        float* xf = ensure_vec(sb.x_f32, static_cast<size_t>(M) * K);
        if (!xf) return KIRI_ERR_OOM;
        convert_to_f32(x, x_dtype, xf, static_cast<size_t>(M) * K);
        x_f32_ptr = xf;
    }

    const float* b_f32 = nullptr;
    if (bias != nullptr) {
        if (b_dtype == DT_F32) {
            b_f32 = static_cast<const float*>(bias);
        } else {
            float* bf = ensure_vec(sb.bias_f32, static_cast<size_t>(N));
            if (!bf) return KIRI_ERR_OOM;
            convert_to_f32(bias, b_dtype, bf, static_cast<size_t>(N));
            b_f32 = bf;
        }
    }

    float* out_f32 = (x_dtype == DT_F32)
        ? static_cast<float*>(out)
        : ensure_vec(sb.out_f32, static_cast<size_t>(M) * N);
    if (!out_f32) return KIRI_ERR_OOM;

#if KIRI_HAS_CBLAS && !defined(__wasm__)
    // L2-hot Chunked Dequant (chunk_n = 256) + BLAS-3 cblas_sgemm hybrid path for M >= 16.
    // Keeps L1-LUT SIMD GEMV for small M < 16 where weight bandwidth dominates.
    if (M >= 16) {
        static constexpr int CHUNK_N = 256;
        const int max_chunk = kiri_min(N, CHUNK_N);
        float* w_chunk = ensure_vec(sb.e8_w_chunk, static_cast<size_t>(max_chunk) * static_cast<size_t>(K));
        for (int n0 = 0; n0 < N; n0 += CHUNK_N) {
            const int cur_n = kiri_min(CHUNK_N, N - n0);
            int rc = kiri_cpu_e8_dequant_rows(
                codes, scales, s_dtype, w_chunk,
                n0, cur_n, N, K, k, group_blocks
            );
            if (rc != 0) return rc;
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasTrans,
                M, cur_n, K,
                1.0f,
                x_f32_ptr, K,
                w_chunk, K,
                0.0f,
                out_f32 + n0, N
            );
        }
        if (b_f32 != nullptr) {
            auto add_bias = [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    float* row = out_f32 + static_cast<size_t>(m) * static_cast<size_t>(N);
                    int n = 0;
#if KIRI_NEON
                    for (; n + 4 <= N; n += 4) {
                        vst1q_f32(row + n, vaddq_f32(vld1q_f32(row + n), vld1q_f32(b_f32 + n)));
                    }
#elif KIRI_AVX2
                    for (; n + 8 <= N; n += 8) {
                        _mm256_storeu_ps(row + n, _mm256_add_ps(_mm256_loadu_ps(row + n), _mm256_loadu_ps(b_f32 + n)));
                    }
#endif
                    for (; n < N; ++n) row[n] += b_f32[n];
                }
            };
            if (static_cast<size_t>(M) * static_cast<size_t>(N) >= 16384) {
                get_pool().parallel_for(M, 4, add_bias);
            } else {
                add_bias(0, M);
            }
        }
        if (x_dtype != DT_F32) {
            store_out_from_f32(out_f32, out, x_dtype, static_cast<size_t>(M) * N);
        }
        return 0;
    }
#endif

    size_t n_sc = static_cast<size_t>(N) * n_g;
    float* sc_f32 = ensure_vec(sb.scales_f32, n_sc);
    if (!sc_f32) return KIRI_ERR_OOM;
    load_params_f32(scales, s_dtype, n_sc, 0.0f, false, sc_f32,
                    nullptr, DT_NONE, 0, nullptr,
                    nullptr, DT_NONE, 0, nullptr);

    switch (k) {
        case 2:
            dispatch_e8_k2(M, N, K, B, row_bytes, g_blk, n_g, codes, sc_f32, b_f32,
                           ensure_e8_lut_k2_f32(), x_f32_ptr, out_f32);
            break;
        case 3:
            dispatch_e8<3>(M, N, K, B, row_bytes, g_blk, n_g, codes, sc_f32, b_f32,
                           ensure_e8_lut_k3(), x_f32_ptr, out_f32);
            break;
        case 4:
            dispatch_e8<4>(M, N, K, B, row_bytes, g_blk, n_g, codes, sc_f32, b_f32,
                           ensure_e8_lut_k4(), x_f32_ptr, out_f32);
            break;
        case 5:
            dispatch_e8<5>(M, N, K, B, row_bytes, g_blk, n_g, codes, sc_f32, b_f32,
                           nullptr, x_f32_ptr, out_f32);
            break;
        case 6:
            dispatch_e8<6>(M, N, K, B, row_bytes, g_blk, n_g, codes, sc_f32, b_f32,
                           nullptr, x_f32_ptr, out_f32);
            break;
        default:
            return -2;
    }

    if (x_dtype != DT_F32) {
        store_out_from_f32(out_f32, out, x_dtype, static_cast<size_t>(M) * N);
    }
    return 0;
} KIRI_CATCH_STATUS

} // extern "C"

namespace kiri_cpu {

KIRI_INLINE float load_one_scale_f32(const void* scales, int s_dtype, size_t idx) {
    if (s_dtype == DT_F32)  return static_cast<const float*>(scales)[idx];
    if (s_dtype == DT_F16)  return f16_bits_to_f32(static_cast<const uint16_t*>(scales)[idx]);
    if (s_dtype == DT_BF16) return bf16_bits_to_f32(static_cast<const uint16_t*>(scales)[idx]);
    return 1.0f;
}

#if KIRI_AVX2 || KIRI_AUTO_AVX2
static KIRI_AVX_TARGET inline void dequant_k2_avx2(
    const uint8_t* row, const float* lut, float* dst, int b0, int fb1, float sc
) {
    const __m256 vsc = _mm256_set1_ps(sc);
    for (int b = b0; b < fb1; ++b) {
        const float* w = lut + (static_cast<size_t>(row[b]) << 3);
        _mm256_storeu_ps(dst + (b << 3), _mm256_mul_ps(_mm256_load_ps(w), vsc));
    }
}
#endif

static void e8_dequant_rows_k2_impl(
    const uint8_t* KIRI_RESTRICT codes,
    const void* KIRI_RESTRICT scales, int s_dtype,
    float* KIRI_RESTRICT dst_f32,
    int n_start, int valid_n, int K, int B, int row_bytes, int g_blk, int n_g,
    const float* KIRI_RESTRICT lut
) {
    const int full_B = K / 8;
    const int tail = K & 7;
    auto run_range = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const int n = n_start + r;
            const uint8_t* row = codes + static_cast<size_t>(n) * row_bytes;
            float* dst = dst_f32 + static_cast<size_t>(r) * K;
            const size_t sc_base = static_cast<size_t>(n) * n_g;
            for (int gi = 0; gi < n_g; ++gi) {
                const int b0 = gi * g_blk;
                const int b1 = kiri_min(B, b0 + g_blk);
                const int fb1 = kiri_min(full_B, b1);
                const float sc = load_one_scale_f32(scales, s_dtype, sc_base + gi);
#if KIRI_NEON
                const float32x4_t vsc = vdupq_n_f32(sc);
                for (int b = b0; b < fb1; ++b) {
                    const float* w = lut + (static_cast<size_t>(row[b]) << 3);
                    float* d = dst + (b << 3);
                    vst1q_f32(d,     vmulq_f32(vld1q_f32(w),     vsc));
                    vst1q_f32(d + 4, vmulq_f32(vld1q_f32(w + 4), vsc));
                }
#elif KIRI_WASM_SIMD128
                const v128_t vsc = wasm_f32x4_splat(sc);
                for (int b = b0; b < fb1; ++b) {
                    const float* w = lut + (static_cast<size_t>(row[b]) << 3);
                    float* d = dst + (b << 3);
                    wasm_v128_store(d,     wasm_f32x4_mul(wasm_v128_load(w),     vsc));
                    wasm_v128_store(d + 4, wasm_f32x4_mul(wasm_v128_load(w + 4), vsc));
                }
#else
#if KIRI_AVX2 || KIRI_AUTO_AVX2
                if (use_avx2) {
                    dequant_k2_avx2(row, lut, dst, b0, fb1, sc);
                } else
#endif
                {
                    for (int b = b0; b < fb1; ++b) {
                        const float* w = lut + (static_cast<size_t>(row[b]) << 3);
                        float* d = dst + (b << 3);
                        for (int i = 0; i < 8; ++i) d[i] = w[i] * sc;
                    }
                }
#endif
                if (tail > 0 && b1 == B) {
                    const float* w = lut + (static_cast<size_t>(row[B - 1]) << 3);
                    float* d = dst + ((B - 1) << 3);
                    for (int i = 0; i < tail; ++i) d[i] = w[i] * sc;
                }
            }
        }
    };
    if (valid_n >= 16) {
        get_pool().parallel_for(valid_n, 4, run_range);
    } else {
        run_range(0, valid_n);
    }
}

#if KIRI_AVX2 || KIRI_AUTO_AVX2
template <int K_LVL>
static KIRI_AVX_TARGET inline void dequant_kn_avx2(
    const uint8_t* row, const int8_t* lut, float* dst, int b0, int fb1, int B, float sc
) {
    const __m256 vsc = _mm256_set1_ps(sc);
    for (int b = b0; b < fb1; ++b) {
        int8_t tmp[8];
        const int8_t* u4 = e8_decode_block_ptr<K_LVL>(row, b, B, lut, tmp);
        _mm256_storeu_ps(dst + (b << 3), _mm256_mul_ps(load_i8x8_to_m256(u4), vsc));
    }
}
#endif

template <int K_LVL>
static void e8_dequant_rows_kn_impl(
    const uint8_t* KIRI_RESTRICT codes,
    const void* KIRI_RESTRICT scales, int s_dtype,
    float* KIRI_RESTRICT dst_f32,
    int n_start, int valid_n, int K, int B, int row_bytes, int g_blk, int n_g,
    const int8_t* KIRI_RESTRICT lut
) {
    const int full_B = K / 8;
    const int tail = K & 7;
    auto run_range = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const int n = n_start + r;
            const uint8_t* row = codes + static_cast<size_t>(n) * row_bytes;
            float* dst = dst_f32 + static_cast<size_t>(r) * K;
            const size_t sc_base = static_cast<size_t>(n) * n_g;
            for (int gi = 0; gi < n_g; ++gi) {
                const int b0 = gi * g_blk;
                const int b1 = kiri_min(B, b0 + g_blk);
                const int fb1 = kiri_min(full_B, b1);
                const float sc = 0.25f * load_one_scale_f32(scales, s_dtype, sc_base + gi);
#if KIRI_NEON
                const float32x4_t vsc = vdupq_n_f32(sc);
                for (int b = b0; b < fb1; ++b) {
                    int8_t tmp[8];
                    const int8_t* u4 = e8_decode_block_ptr<K_LVL>(row, b, B, lut, tmp);
                    float32x4_t w0, w1;
                    load_i8x8_to_f32x4x2(u4, w0, w1);
                    float* d = dst + (b << 3);
                    vst1q_f32(d,     vmulq_f32(w0, vsc));
                    vst1q_f32(d + 4, vmulq_f32(w1, vsc));
                }
#elif KIRI_WASM_SIMD128
                const v128_t vsc = wasm_f32x4_splat(sc);
                for (int b = b0; b < fb1; ++b) {
                    int8_t tmp[8];
                    const int8_t* u4 = e8_decode_block_ptr<K_LVL>(row, b, B, lut, tmp);
                    v128_t w0, w1;
                    load_i8x8_to_f32x4x2_wasm(u4, w0, w1);
                    float* d = dst + (b << 3);
                    wasm_v128_store(d,     wasm_f32x4_mul(w0, vsc));
                    wasm_v128_store(d + 4, wasm_f32x4_mul(w1, vsc));
                }
#else
#if KIRI_AVX2 || KIRI_AUTO_AVX2
                if (use_avx2) {
                    dequant_kn_avx2<K_LVL>(row, lut, dst, b0, fb1, B, sc);
                } else
#endif
                {
                    for (int b = b0; b < fb1; ++b) {
                        int8_t tmp[8];
                        const int8_t* u4 = e8_decode_block_ptr<K_LVL>(row, b, B, lut, tmp);
                        float* d = dst + (b << 3);
                        for (int i = 0; i < 8; ++i) d[i] = static_cast<float>(u4[i]) * sc;
                    }
                }
#endif
                if (tail > 0 && b1 == B) {
                    int8_t tmp[8];
                    const int8_t* u4 = e8_decode_block_ptr<K_LVL>(row, B - 1, B, lut, tmp);
                    float* d = dst + ((B - 1) << 3);
                    for (int i = 0; i < tail; ++i) d[i] = static_cast<float>(u4[i]) * sc;
                }
            }
        }
    };
    if (valid_n >= 16) {
        get_pool().parallel_for(valid_n, 4, run_range);
    } else {
        run_range(0, valid_n);
    }
}

} // namespace kiri_cpu

extern "C" {

KIRI_EXPORT int kiri_cpu_e8_dequant_rows(
    const uint8_t* codes,
    const void* scales, int s_dtype,
    float* dst_f32,
    int n_start, int chunk_n, int N, int K,
    int k_level, int group_blocks
) KIRI_ABI_TRY {
    if (n_start < 0 || N < 0) return -2;
    if (chunk_n <= 0 || K <= 0 || n_start >= N) return 0;
    if (!codes || !scales || !dst_f32) return -1;
    if (k_level < 2 || k_level > 6) return -2;
    if (s_dtype != KIRI_DT_F32 && s_dtype != KIRI_DT_F16 && s_dtype != KIRI_DT_BF16) return -2;

    using namespace kiri_cpu;
    const int valid_n = kiri_min(chunk_n, N - n_start);
    if (valid_n <= 0) return 0;
    const int B = (K + 7) / 8;
    const int g_blk = (group_blocks <= 0) ? B : kiri_min(B, group_blocks);
    const int n_g = (B + g_blk - 1) / g_blk;
    const int row_bytes = (B * (4 * k_level) + 7) / 8;

    switch (k_level) {
        case 2:
            e8_dequant_rows_k2_impl(codes, scales, s_dtype, dst_f32, n_start, valid_n, K, B, row_bytes, g_blk, n_g, ensure_e8_lut_k2_f32());
            return 0;
        case 3:
            e8_dequant_rows_kn_impl<3>(codes, scales, s_dtype, dst_f32, n_start, valid_n, K, B, row_bytes, g_blk, n_g, ensure_e8_lut_k3());
            return 0;
        case 4:
            e8_dequant_rows_kn_impl<4>(codes, scales, s_dtype, dst_f32, n_start, valid_n, K, B, row_bytes, g_blk, n_g, ensure_e8_lut_k4());
            return 0;
        case 5:
            e8_dequant_rows_kn_impl<5>(codes, scales, s_dtype, dst_f32, n_start, valid_n, K, B, row_bytes, g_blk, n_g, nullptr);
            return 0;
        case 6:
            e8_dequant_rows_kn_impl<6>(codes, scales, s_dtype, dst_f32, n_start, valid_n, K, B, row_bytes, g_blk, n_g, nullptr);
            return 0;
        default:
            return -2;
    }
} KIRI_CATCH_STATUS

KIRI_EXPORT int kiri_cpu_w4_dequant_rows(
    const uint8_t* qweight_packed,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    float* dst_f32,
    int n_start, int chunk_n, int N, int K,
    int group_size, int symmetric
) KIRI_ABI_TRY {
    if (n_start < 0 || N < 0) return -2;
    if (chunk_n <= 0 || K <= 0 || n_start >= N) return 0;
    if (!qweight_packed || !scales || !dst_f32) return -1;

    using namespace kiri_cpu;
    const int valid_n = kiri_min(chunk_n, N - n_start);
    if (valid_n <= 0) return 0;
    const bool sym = (symmetric != 0) || (zeros == nullptr);
    const int g = (group_size <= 0) ? K : kiri_min(K, group_size);
    const int n_g = (K + g - 1) / g;
    const int K_packed = (K + 1) / 2;
    const float min_s = (s_dtype == DT_F16) ? KIRI_MIN_SCALE_F16 : KIRI_MIN_SCALE_F32;

    auto run_range = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const int n = n_start + r;
            const uint8_t* rp = qweight_packed + static_cast<size_t>(n) * K_packed;
            float* dst = dst_f32 + static_cast<size_t>(r) * K;
            const size_t sc_base = static_cast<size_t>(n) * n_g;
            for (int gi = 0; gi < n_g; ++gi) {
                const int c0 = gi * g;
                const int c1 = kiri_min(K, c0 + g);
                const float sc = load_scale_clamped(scales, s_dtype, sc_base + gi, min_s);
                const float zp = sym ? 8.0f : read_val_f32(zeros, z_dtype, sc_base + gi);
                const float bias_z = -zp * sc;
                int j = c0;
                if (j & 1) {
                    const uint8_t q = (rp[j >> 1] >> 4) & 0x0Fu;
                    dst[j] = static_cast<float>(q) * sc + bias_z;
                    ++j;
                }
                const int pair_end = c1 & ~1;
                int p = j >> 1;
                const int pe = pair_end >> 1;
#if KIRI_NEON
                const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
                const float32x4_t vsc = vdupq_n_f32(sc);
                const float32x4_t vbz = vdupq_n_f32(bias_z);
                for (; p + 16 <= pe; p += 16) {
                    const uint8x16_t raw = vld1q_u8(rp + p);
                    const uint8x16_t lo_u = vandq_u8(raw, m0f);
                    const uint8x16_t hi_u = vshrq_n_u8(raw, 4);
                    const uint8x16x2_t z = vzipq_u8(lo_u, hi_u);
                    const uint16x8_t q16_0 = vmovl_u8(vget_low_u8(z.val[0]));
                    const uint16x8_t q16_1 = vmovl_u8(vget_high_u8(z.val[0]));
                    const uint16x8_t q16_2 = vmovl_u8(vget_low_u8(z.val[1]));
                    const uint16x8_t q16_3 = vmovl_u8(vget_high_u8(z.val[1]));
                    float* d = dst + (p << 1);
                    vst1q_f32(d +  0, vfmaq_f32(vbz, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q16_0))),  vsc));
                    vst1q_f32(d +  4, vfmaq_f32(vbz, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q16_0))), vsc));
                    vst1q_f32(d +  8, vfmaq_f32(vbz, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q16_1))),  vsc));
                    vst1q_f32(d + 12, vfmaq_f32(vbz, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q16_1))), vsc));
                    vst1q_f32(d + 16, vfmaq_f32(vbz, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q16_2))),  vsc));
                    vst1q_f32(d + 20, vfmaq_f32(vbz, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q16_2))), vsc));
                    vst1q_f32(d + 24, vfmaq_f32(vbz, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q16_3))),  vsc));
                    vst1q_f32(d + 28, vfmaq_f32(vbz, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q16_3))), vsc));
                }
#endif
                for (; p < pe; ++p) {
                    const uint8_t b = rp[p];
                    dst[p * 2]     = static_cast<float>(b & 0x0Fu) * sc + bias_z;
                    dst[p * 2 + 1] = static_cast<float>(b >> 4)    * sc + bias_z;
                }
                if (c1 & 1) {
                    const uint8_t q = rp[c1 >> 1] & 0x0Fu;
                    dst[c1 - 1] = static_cast<float>(q) * sc + bias_z;
                }
            }
        }
    };
    if (valid_n >= 32) {
        get_pool().parallel_for(valid_n, 16, run_range);
    } else {
        run_range(0, valid_n);
    }
    return 0;
} KIRI_CATCH_STATUS

KIRI_EXPORT int kiri_cpu_w8_dequant_rows(
    const int8_t* qweight,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    float* dst_f32,
    int n_start, int chunk_n, int N, int K,
    int group_size, int symmetric
) KIRI_ABI_TRY {
    if (n_start < 0 || N < 0) return -2;
    if (chunk_n <= 0 || K <= 0 || n_start >= N) return 0;
    if (!qweight || !scales || !dst_f32) return -1;

    using namespace kiri_cpu;
    const int valid_n = kiri_min(chunk_n, N - n_start);
    if (valid_n <= 0) return 0;
    const bool sym = (symmetric != 0) || (zeros == nullptr);
    const int g = (group_size <= 0) ? K : kiri_min(K, group_size);
    const int n_g = (K + g - 1) / g;
    const float min_s = (s_dtype == DT_F16) ? KIRI_MIN_SCALE_F16 : KIRI_MIN_SCALE_F32;

    auto run_range = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const int n = n_start + r;
            const int8_t* rp = qweight + static_cast<size_t>(n) * K;
            float* dst = dst_f32 + static_cast<size_t>(r) * K;
            const size_t sc_base = static_cast<size_t>(n) * n_g;
            for (int gi = 0; gi < n_g; ++gi) {
                const int c0 = gi * g;
                const int c1 = kiri_min(K, c0 + g);
                const float sc = load_scale_clamped(scales, s_dtype, sc_base + gi, min_s);
                const float zp = sym ? 0.0f : read_val_f32(zeros, z_dtype, sc_base + gi);
                const float bias_z = -zp * sc;
                int j = c0;
#if KIRI_NEON
                const float32x4_t vsc = vdupq_n_f32(sc);
                const float32x4_t vbz = vdupq_n_f32(bias_z);
                for (; j + 16 <= c1; j += 16) {
                    const int8x16_t q8 = vld1q_s8(rp + j);
                    const int16x8_t qlo = vmovl_s8(vget_low_s8(q8));
                    const int16x8_t qhi = vmovl_s8(vget_high_s8(q8));
                    if (sym) {
                        vst1q_f32(dst + j +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo))),  vsc));
                        vst1q_f32(dst + j +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo))), vsc));
                        vst1q_f32(dst + j +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi))),  vsc));
                        vst1q_f32(dst + j + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi))), vsc));
                    } else {
                        vst1q_f32(dst + j +  0, vfmaq_f32(vbz, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo))),  vsc));
                        vst1q_f32(dst + j +  4, vfmaq_f32(vbz, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo))), vsc));
                        vst1q_f32(dst + j +  8, vfmaq_f32(vbz, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi))),  vsc));
                        vst1q_f32(dst + j + 12, vfmaq_f32(vbz, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi))), vsc));
                    }
                }
#endif
                for (; j < c1; ++j) {
                    dst[j] = static_cast<float>(rp[j]) * sc + bias_z;
                }
            }
        }
    };
    if (valid_n >= 32) {
        get_pool().parallel_for(valid_n, 16, run_range);
    } else {
        run_range(0, valid_n);
    }
    return 0;
} KIRI_CATCH_STATUS

KIRI_EXPORT int kiri_cpu_fwht_block(
    const void* x, const int8_t* signs, void* y,
    int M, int stride_in, int stride_out, int n_head,
    int block_size, int inverse, int x_dtype
) KIRI_ABI_TRY {
    if (M <= 0 || n_head <= 0) return 0;
    if (!x || !signs || !y) return -1;
    if (x_dtype != KIRI_DT_F32 && x_dtype != KIRI_DT_F16 && x_dtype != KIRI_DT_BF16) {
        return -2;
    }
    if (block_size != 16 && block_size != 32 && block_size != 64 &&
        block_size != 128 && block_size != 256 && block_size != 512 &&
        block_size != 1024) {
        return -3;
    }
    if ((n_head % block_size) != 0 || stride_in < n_head || stride_out < n_head) {
        return -1;
    }

    using namespace kiri_cpu;
    const int n_full = n_head / block_size;
    const bool inv = (inverse != 0);
    const float inv_sq = 1.0f / kiri_sqrtf(static_cast<float>(block_size));

    auto process_rows = [&](int m0, int m1) {
        float buf[1024];
        for (int m = m0; m < m1; ++m) {
            const size_t in_row = static_cast<size_t>(m) * static_cast<size_t>(stride_in);
            const size_t out_row = static_cast<size_t>(m) * static_cast<size_t>(stride_out);
            for (int b = 0; b < n_full; ++b) {
                const int j0 = b * block_size;
                if (x_dtype == DT_F32) {
                    const float* xp = static_cast<const float*>(x) + in_row + j0;
                    if (!inv) {
                        for (int i = 0; i < block_size; ++i) {
                            buf[i] = xp[i] * static_cast<float>(signs[j0 + i]);
                        }
                    } else {
                        kiri_memcpy(buf, xp, static_cast<size_t>(block_size) * sizeof(float));
                    }
                } else if (x_dtype == DT_F16) {
                    const uint16_t* xp = static_cast<const uint16_t*>(x) + in_row + j0;
                    if (!inv) {
                        for (int i = 0; i < block_size; ++i) {
                            buf[i] = f16_bits_to_f32(xp[i]) * static_cast<float>(signs[j0 + i]);
                        }
                    } else {
                        for (int i = 0; i < block_size; ++i) {
                            buf[i] = f16_bits_to_f32(xp[i]);
                        }
                    }
                } else {
                    const uint16_t* xp = static_cast<const uint16_t*>(x) + in_row + j0;
                    if (!inv) {
                        for (int i = 0; i < block_size; ++i) {
                            buf[i] = bf16_bits_to_f32(xp[i]) * static_cast<float>(signs[j0 + i]);
                        }
                    } else {
                        for (int i = 0; i < block_size; ++i) {
                            buf[i] = bf16_bits_to_f32(xp[i]);
                        }
                    }
                }

                fwht_in_place_f32(buf, block_size);

                if (x_dtype == DT_F32) {
                    float* yp = static_cast<float*>(y) + out_row + j0;
                    if (inv) {
                        for (int i = 0; i < block_size; ++i) {
                            yp[i] = buf[i] * inv_sq * static_cast<float>(signs[j0 + i]);
                        }
                    } else {
                        int i = 0;
#if KIRI_WASM_SIMD128
                        v128_t v_inv = wasm_f32x4_splat(inv_sq);
                        for (; i + 4 <= block_size; i += 4) {
                            wasm_v128_store(yp + i, wasm_f32x4_mul(wasm_v128_load(buf + i), v_inv));
                        }
#endif
                        for (; i < block_size; ++i) {
                            yp[i] = buf[i] * inv_sq;
                        }
                    }
                } else if (x_dtype == DT_F16) {
                    uint16_t* yp = static_cast<uint16_t*>(y) + out_row + j0;
                    if (inv) {
                        for (int i = 0; i < block_size; ++i) {
                            yp[i] = f32_to_f16_bits(buf[i] * inv_sq * static_cast<float>(signs[j0 + i]));
                        }
                    } else {
                        for (int i = 0; i < block_size; ++i) {
                            yp[i] = f32_to_f16_bits(buf[i] * inv_sq);
                        }
                    }
                } else {
                    uint16_t* yp = static_cast<uint16_t*>(y) + out_row + j0;
                    if (inv) {
                        for (int i = 0; i < block_size; ++i) {
                            yp[i] = f32_to_bf16_bits(buf[i] * inv_sq * static_cast<float>(signs[j0 + i]));
                        }
                    } else {
                        for (int i = 0; i < block_size; ++i) {
                            yp[i] = f32_to_bf16_bits(buf[i] * inv_sq);
                        }
                    }
                }
            }
        }
    };

    if (M >= 4) {
        get_pool().parallel_for(M, 1, process_rows);
    } else {
        process_rows(0, M);
    }
    return 0;
} KIRI_CATCH_STATUS

static int kiri_cpu_lrq_u_add_impl(
    const void* h, const void* u_weight, const void* u_scales,
    const void* u_zeros, const void* bias, void* y,
    int M, int N, int R,
    int u_mode, int u_group_size, int u_symmetric,
    int h_dtype, int u_s_dtype, int u_z_dtype, int b_dtype, int out_dtype
) {
    if (M <= 0 || N <= 0) return 0;
    if (!y) return -1;
    if (h_dtype != KIRI_DT_F32 && h_dtype != KIRI_DT_F16 && h_dtype != KIRI_DT_BF16) return -2;
    if (out_dtype != KIRI_DT_F32 && out_dtype != KIRI_DT_F16 && out_dtype != KIRI_DT_BF16) return -2;
    if (u_mode != KIRI_U_MODE_W4 && u_mode != KIRI_U_MODE_W8 && u_mode != KIRI_U_MODE_LINEAR) return -2;
    if (R < 0) return -1;
    if (R > 0 && (!h || !u_weight)) return -1;
    if (R > 0 && (u_mode == KIRI_U_MODE_W4 || u_mode == KIRI_U_MODE_W8) && !u_scales) return -1;

    using namespace kiri_cpu;
    ScratchBuf& sb = active_scratch();
    float* b_f32 = bias ? ensure_vec(sb.bias_f32, static_cast<size_t>(N)) : nullptr;
    if (bias) {
        if (!b_f32) return -1;
        convert_to_f32(bias, b_dtype, b_f32, static_cast<size_t>(N));
    }

    if (R == 0) {
        if (!b_f32) return 0;
        for (int m = 0; m < M; ++m) {
            size_t row = static_cast<size_t>(m) * static_cast<size_t>(N);
            for (int n = 0; n < N; ++n) {
                float v = read_val_f32(y, out_dtype, row + static_cast<size_t>(n)) + b_f32[n];
                write_val_f32(y, out_dtype, row + static_cast<size_t>(n), v);
            }
        }
        return 0;
    }

    const float* h_f32_ptr = nullptr;
    if (h_dtype == DT_F32) {
        h_f32_ptr = static_cast<const float*>(h);
    } else {
        float* hf = ensure_vec(sb.x_f32, static_cast<size_t>(M) * static_cast<size_t>(R));
        if (!hf) return -1;
        convert_to_f32(h, h_dtype, hf, static_cast<size_t>(M) * static_cast<size_t>(R));
        h_f32_ptr = hf;
    }

    ThreadPool& pool = get_pool();
    if (u_mode == KIRI_U_MODE_W4) {
        const uint8_t* qp = static_cast<const uint8_t*>(u_weight);
        bool sym = (u_symmetric != 0) || (u_zeros == nullptr);
        int g = (u_group_size <= 0) ? R : kiri_min(R, u_group_size);
        int n_g = (R + g - 1) / g;
        int R_half = (R + 1) / 2;
        int R_packed = R_half;
        float min_s = (u_s_dtype == DT_F16) ? KIRI_MIN_SCALE_F16 : KIRI_MIN_SCALE_F32;

        float* h_even = ensure_vec(sb.x_even, static_cast<size_t>(M) * static_cast<size_t>(R_half));
        float* h_odd  = ensure_vec(sb.x_odd,  static_cast<size_t>(M) * static_cast<size_t>(R_half));
        if (!h_even || !h_odd) return -1;
        prepare_x_split_w4(h_f32_ptr, M, R, h_even, h_odd);

        float* h_gsum = nullptr;
        if (!sym) {
            h_gsum = ensure_vec(sb.x_gsum, static_cast<size_t>(M) * static_cast<size_t>(n_g));
            if (!h_gsum) return -1;
            compute_x_group_sums(h_f32_ptr, M, R, g, n_g, h_gsum);
        }

        size_t n_sc = static_cast<size_t>(N) * static_cast<size_t>(n_g);
        float* sc_f32 = ensure_vec(sb.scales_f32, n_sc);
        float* zp_f32 = sym ? nullptr : ensure_vec(sb.zeros_f32, n_sc);
        if (!sc_f32 || (!sym && !zp_f32)) return -1;
        load_params_f32(u_scales, u_s_dtype, n_sc, min_s, true, sc_f32,
                        sym ? nullptr : u_zeros, u_z_dtype, sym ? 0 : n_sc, zp_f32,
                        nullptr, DT_NONE, 0, nullptr);

        auto run_w4 = [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* rp = qp + static_cast<size_t>(n) * static_cast<size_t>(R_packed);
                float bn = b_f32 ? b_f32[n] : 0.0f;
                for (int m = 0; m < M; ++m) {
                    const float* he = h_even + static_cast<size_t>(m) * static_cast<size_t>(R_half);
                    const float* ho = h_odd  + static_cast<size_t>(m) * static_cast<size_t>(R_half);
                    const float* hr = h_f32_ptr + static_cast<size_t>(m) * static_cast<size_t>(R);
                    float tot = bn;
                    for (int gi = 0; gi < n_g; ++gi) {
                        int c0 = gi * g;
                        int c1 = kiri_min(R, c0 + g);
                        float a = 0.0f;
                        size_t sidx = static_cast<size_t>(n) * static_cast<size_t>(n_g) + static_cast<size_t>(gi);
                        if (sym) {
                            w4_group_dot_1x1<true>(rp, he, ho, hr, c0, c1, a);
                            tot += a * sc_f32[sidx];
                        } else {
                            w4_group_dot_1x1<false>(rp, he, ho, hr, c0, c1, a);
                            float hs = h_gsum[static_cast<size_t>(m) * static_cast<size_t>(n_g) + static_cast<size_t>(gi)];
                            tot += sc_f32[sidx] * (a - zp_f32[sidx] * hs);
                        }
                    }
                    size_t y_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
                    float y_val = read_val_f32(y, out_dtype, y_idx);
                    write_val_f32(y, out_dtype, y_idx, y_val + tot);
                }
            }
        };
        if (N >= 16) pool.parallel_for(N, 8, run_w4);
        else run_w4(0, N);
    } else if (u_mode == KIRI_U_MODE_W8) {
        const int8_t* qw = static_cast<const int8_t*>(u_weight);
        bool sym = (u_symmetric != 0) || (u_zeros == nullptr);
        int g = (u_group_size <= 0) ? R : kiri_min(R, u_group_size);
        int n_g = (R + g - 1) / g;
        float min_s = (u_s_dtype == DT_F16) ? KIRI_MIN_SCALE_F16 : KIRI_MIN_SCALE_F32;

        float* h_gsum = nullptr;
        if (!sym) {
            h_gsum = ensure_vec(sb.x_gsum, static_cast<size_t>(M) * static_cast<size_t>(n_g));
            if (!h_gsum) return -1;
            compute_x_group_sums(h_f32_ptr, M, R, g, n_g, h_gsum);
        }

        size_t n_sc = static_cast<size_t>(N) * static_cast<size_t>(n_g);
        float* sc_f32 = ensure_vec(sb.scales_f32, n_sc);
        float* zp_f32 = sym ? nullptr : ensure_vec(sb.zeros_f32, n_sc);
        if (!sc_f32 || (!sym && !zp_f32)) return -1;
        load_params_f32(u_scales, u_s_dtype, n_sc, min_s, true, sc_f32,
                        sym ? nullptr : u_zeros, u_z_dtype, sym ? 0 : n_sc, zp_f32,
                        nullptr, DT_NONE, 0, nullptr);

        auto run_w8 = [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const int8_t* rp = qw + static_cast<size_t>(n) * static_cast<size_t>(R);
                float bn = b_f32 ? b_f32[n] : 0.0f;
                for (int m = 0; m < M; ++m) {
                    const float* hr = h_f32_ptr + static_cast<size_t>(m) * static_cast<size_t>(R);
                    float tot = bn;
                    for (int gi = 0; gi < n_g; ++gi) {
                        int c0 = gi * g;
                        int c1 = kiri_min(R, c0 + g);
                        float a = 0.0f;
                        w8_group_dot_1x1(rp, hr, c0, c1, a);
                        size_t sidx = static_cast<size_t>(n) * static_cast<size_t>(n_g) + static_cast<size_t>(gi);
                        if (sym) {
                            tot += a * sc_f32[sidx];
                        } else {
                            float hs = h_gsum[static_cast<size_t>(m) * static_cast<size_t>(n_g) + static_cast<size_t>(gi)];
                            tot += sc_f32[sidx] * (a - zp_f32[sidx] * hs);
                        }
                    }
                    size_t y_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
                    float y_val = read_val_f32(y, out_dtype, y_idx);
                    write_val_f32(y, out_dtype, y_idx, y_val + tot);
                }
            }
        };
        if (N >= 16) pool.parallel_for(N, 8, run_w8);
        else run_w8(0, N);
    } else { // KIRI_U_MODE_LINEAR
        int w_dtype = (u_s_dtype == DT_F32 || u_s_dtype == DT_F16 || u_s_dtype == DT_BF16) ? u_s_dtype : h_dtype;
        auto run_lin = [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                size_t w_off = static_cast<size_t>(n) * static_cast<size_t>(R);
                float bn = b_f32 ? b_f32[n] : 0.0f;
                for (int m = 0; m < M; ++m) {
                    const float* hr = h_f32_ptr + static_cast<size_t>(m) * static_cast<size_t>(R);
                    float dot = 0.0f;
                    if (w_dtype == DT_F32) {
                        dot = f32_dot(static_cast<const float*>(u_weight) + w_off, hr, R);
                    } else if (w_dtype == DT_F16) {
                        const uint16_t* wp = static_cast<const uint16_t*>(u_weight) + w_off;
                        for (int j = 0; j < R; ++j) dot += f16_bits_to_f32(wp[j]) * hr[j];
                    } else {
                        const uint16_t* wp = static_cast<const uint16_t*>(u_weight) + w_off;
                        for (int j = 0; j < R; ++j) dot += bf16_bits_to_f32(wp[j]) * hr[j];
                    }
                    size_t y_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
                    float y_val = read_val_f32(y, out_dtype, y_idx);
                    write_val_f32(y, out_dtype, y_idx, y_val + dot + bn);
                }
            }
        };
        if (N >= 16) pool.parallel_for(N, 8, run_lin);
        else run_lin(0, N);
    }

    return 0;
}

KIRI_EXPORT int kiri_cpu_lrq_u_add(
    int M, int N, int r,
    const void* h, int h_dtype,
    const void* u_q, int u_is_int8,
    const void* u_scales, int us_dtype,
    void* out, int out_dtype,
    int group_size
) KIRI_ABI_TRY {
    int u_mode = (u_scales == nullptr)
        ? KIRI_U_MODE_LINEAR
        : (u_is_int8 ? KIRI_U_MODE_W8 : KIRI_U_MODE_W4);
    return kiri_cpu_lrq_u_add_impl(
        h, u_q, u_scales, nullptr, nullptr, out,
        M, N, r, u_mode, group_size, 1,
        h_dtype, us_dtype, KIRI_DT_NONE, KIRI_DT_NONE, out_dtype
    );
} KIRI_CATCH_STATUS

#if defined(__wasm__)
KIRI_EXPORT int kiri_cpu_lrq_u_add_ex(
    const void* h, const void* u_weight, const void* u_scales,
    const void* u_zeros, const void* bias, void* y,
    int M, int N, int R,
    int u_mode, int u_group_size, int u_symmetric,
    int x_dtype, int u_s_dtype, int u_z_dtype, int b_dtype
) KIRI_ABI_TRY {
    return kiri_cpu_lrq_u_add_impl(
        h, u_weight, u_scales, u_zeros, bias, y,
        M, N, R, u_mode, u_group_size, u_symmetric,
        x_dtype, u_s_dtype, u_z_dtype, b_dtype, x_dtype
    );
} KIRI_CATCH_STATUS
#endif

static int kiri_cpu_fwht_e8_linear_impl(
    const void* x, const int8_t* signs, const uint8_t* codes,
    const void* scales, const void* bias, void* y,
    int M, int N, int K, int k_level, int group_blocks, int block_size,
    int x_dtype, int s_dtype, int b_dtype
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (!x || !signs || !codes || !scales || !y) return -1;
    if (x_dtype != KIRI_DT_F32 && x_dtype != KIRI_DT_F16 && x_dtype != KIRI_DT_BF16) return -2;
    if (k_level < 2 || k_level > 6) return -2;
    if (block_size != 16 && block_size != 32 && block_size != 64 &&
        block_size != 128 && block_size != 256 && block_size != 512 &&
        block_size != 1024) {
        return -3;
    }
    if ((K % block_size) != 0) return -3;

    using namespace kiri_cpu;
    ScratchBuf& sb = active_scratch();
    float* x_rot = ensure_vec(sb.x_rot_f32, static_cast<size_t>(M) * static_cast<size_t>(K));
    if (!x_rot) return -1;

    const int n_full = K / block_size;
    const float inv_sq = 1.0f / kiri_sqrtf(static_cast<float>(block_size));

    auto rotate_rows = [&](int m0, int m1) {
        float buf[1024];
        for (int m = m0; m < m1; ++m) {
            const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(K);
            float* dst_row = x_rot + row_off;
            for (int b = 0; b < n_full; ++b) {
                const int j0 = b * block_size;
                if (x_dtype == DT_F32) {
                    const float* xp = static_cast<const float*>(x) + row_off + j0;
                    for (int i = 0; i < block_size; ++i) {
                        buf[i] = xp[i] * static_cast<float>(signs[j0 + i]);
                    }
                } else if (x_dtype == DT_F16) {
                    const uint16_t* xp = static_cast<const uint16_t*>(x) + row_off + j0;
                    for (int i = 0; i < block_size; ++i) {
                        buf[i] = f16_bits_to_f32(xp[i]) * static_cast<float>(signs[j0 + i]);
                    }
                } else {
                    const uint16_t* xp = static_cast<const uint16_t*>(x) + row_off + j0;
                    for (int i = 0; i < block_size; ++i) {
                        buf[i] = bf16_bits_to_f32(xp[i]) * static_cast<float>(signs[j0 + i]);
                    }
                }

                fwht_in_place_f32(buf, block_size);

                float* yp = dst_row + j0;
                int i = 0;
#if KIRI_WASM_SIMD128
                v128_t v_inv = wasm_f32x4_splat(inv_sq);
                for (; i + 4 <= block_size; i += 4) {
                    wasm_v128_store(yp + i, wasm_f32x4_mul(wasm_v128_load(buf + i), v_inv));
                }
#endif
                for (; i < block_size; ++i) {
                    yp[i] = buf[i] * inv_sq;
                }
            }
        }
    };

    if (M >= 4) {
        get_pool().parallel_for(M, 1, rotate_rows);
    } else {
        rotate_rows(0, M);
    }

    float* out_f32 = (x_dtype == DT_F32)
        ? static_cast<float*>(y)
        : ensure_vec(sb.out_f32, static_cast<size_t>(M) * static_cast<size_t>(N));
    if (!out_f32) return -1;

    int rc = kiri_cpu_e8_linear(
        M, N, K, x_rot, DT_F32, codes, scales, s_dtype, bias, b_dtype, out_f32, k_level, group_blocks
    );
    if (rc != 0) return rc;

    if (x_dtype != DT_F32) {
        store_out_from_f32(out_f32, y, x_dtype, static_cast<size_t>(M) * static_cast<size_t>(N));
    }
    return 0;
}

KIRI_EXPORT int kiri_cpu_fwht_e8_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const int8_t* fwht_signs, int fwht_block_size,
    const uint8_t* codes,
    const void* scales, int s_dtype,
    const void* bias, int b_dtype,
    void* out,
    int k_level, int group_blocks
) KIRI_ABI_TRY {
    return kiri_cpu_fwht_e8_linear_impl(
        x, fwht_signs, codes, scales, bias, out,
        M, N, K, k_level, group_blocks, fwht_block_size,
        x_dtype, s_dtype, b_dtype
    );
} KIRI_CATCH_STATUS

} // extern "C"

#if !defined(__wasm__)
KIRI_EXPORT void kiri_cpu_parallel_for(
    int n, int grain, void (*fn)(int start, int end, void* ctx), void* ctx
) {
    if (n <= 0 || !fn) return;
    kiri_cpu::get_pool().parallel_for(n, grain > 0 ? grain : 1, [&](int s, int e) {
        fn(s, e, ctx);
    });
}
#endif
