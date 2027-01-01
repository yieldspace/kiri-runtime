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
#include <chrono>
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
#include "kiri_e8_decode.hpp"
#include "kiri_trellis_decode.hpp"
#include "kiri_runtime.h"

#if defined(__wasm__) && defined(__wasm_simd128__)
#define KIRI_WASM_SIMD128 1
#include "kiri_wasm_simd.hpp"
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
#elif defined(__linux__) && !defined(__wasm__)
#include <sched.h>
#if defined(__aarch64__)
#include <sys/auxv.h>
#endif
#endif

#if !defined(KIRI_DISABLE_ARM_SME) && defined(__aarch64__) && !defined(__wasm__) && defined(__clang__) && __clang_major__ >= 19 && __has_include(<arm_sme.h>)
#define KIRI_HAVE_ARM_SME 1
#include <arm_sme.h>
#else
#define KIRI_HAVE_ARM_SME 0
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

// JSON parsing and graph planning create many small, long-lived objects. Searching
// the physical block list for every allocation would make model loading quadratic.
// Index free blocks only, using otherwise idle payload space for their links. The
// physical list stays in address order so coalescing still takes constant time.
struct FreeLinks {
    BlockHeader* prev;
    BlockHeader* next;
};
static_assert(sizeof(FreeLinks) <= 16);
static BlockHeader* g_free[32] = {};
static uint32_t g_free_mask = 0;

static inline uint32_t free_bin(uint32_t bytes) {
    return 31u - static_cast<uint32_t>(__builtin_clz(bytes));
}

static inline FreeLinks& links(BlockHeader* blk) {
    return *reinterpret_cast<FreeLinks*>(blk + 1);
}

static inline void add_free(BlockHeader* blk) {
    uint32_t bin = free_bin(blk->size);
    links(blk) = {nullptr, g_free[bin]};
    if (g_free[bin]) links(g_free[bin]).prev = blk;
    g_free[bin] = blk;
    g_free_mask |= 1u << bin;
}

static inline void remove_free(BlockHeader* blk) {
    uint32_t bin = free_bin(blk->size);
    FreeLinks l = links(blk);
    if (l.prev) links(l.prev).next = l.next;
    else g_free[bin] = l.next;
    if (l.next) links(l.next).prev = l.prev;
    if (!g_free[bin]) g_free_mask &= ~(1u << bin);
}

static BlockHeader* find_free(uint32_t need) {
    uint32_t bins = g_free_mask & (~0u << free_bin(need));
    while (bins) {
        for (BlockHeader* blk = g_free[__builtin_ctz(bins)]; blk; blk = links(blk).next) {
            if (blk->size >= need) return blk;
        }
        bins &= bins - 1u;
    }
    return nullptr;
}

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
            add_free(blk);
        }
    }
}

static BlockHeader* grow_heap(uint32_t need) {
    // A host memory.grow() may have inserted pages beyond the allocator's
    // last block. Those pages are not ours. In that case grow a whole block.
    const uint32_t current_pages = __builtin_wasm_memory_size(0);
    const bool extend_tail = g_tail && g_tail->is_free &&
        reinterpret_cast<uintptr_t>(g_tail + 1) + g_tail->size == current_pages * 65536u;
    uint32_t deficit = extend_tail
        ? (need - g_tail->size)
        : (need + static_cast<uint32_t>(sizeof(BlockHeader)));
    uint32_t pages = 1u + (deficit - 1u) / 65536u;
    if (current_pages + pages >= 65536u) return nullptr;

    int prev_pages = __builtin_wasm_memory_grow(0, pages);
    if (prev_pages < 0) return nullptr;

    uintptr_t old_end = static_cast<uintptr_t>(prev_pages) * 65536u;
    uintptr_t grown_bytes = static_cast<uintptr_t>(pages) * 65536u;
    uintptr_t new_end = old_end + grown_bytes;

    if (extend_tail && old_end == g_heap_end) {
        remove_free(g_tail);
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
        add_free(rem);
    }
}
} // namespace kiri_wasm_alloc_impl

extern "C" {
KIRI_EXPORT uint32_t kiri_wasm_alloc(uint32_t bytes) {
    using namespace kiri_wasm_alloc_impl;
    if (bytes == 0u || bytes > 0xFFFF0000u) return 0u;
    init_heap();
    uint32_t need = (bytes + 15u) & ~uint32_t(15u);

    BlockHeader* blk = find_free(need);
    if (blk) remove_free(blk);
    else blk = grow_heap(need);
    if (!blk) return 0u;
    split_if_large(blk, need);
    blk->is_free = 0u;
    g_live_bytes += blk->size;
    ++g_alloc_count;
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(blk + 1));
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
        remove_free(nx);
        blk->size += static_cast<uint32_t>(sizeof(BlockHeader)) + nx->size;
        blk->next = nx->next;
        if (nx->next) nx->next->prev = blk;
        else g_tail = blk;
    }

    // Coalesce backward if contiguous
    if (blk->prev != nullptr && blk->prev->is_free &&
        reinterpret_cast<uintptr_t>(blk->prev + 1) + blk->prev->size == reinterpret_cast<uintptr_t>(blk)) {
        BlockHeader* pv = blk->prev;
        remove_free(pv);
        pv->size += static_cast<uint32_t>(sizeof(BlockHeader)) + blk->size;
        pv->next = blk->next;
        if (blk->next) blk->next->prev = pv;
        else g_tail = pv;
        blk = pv;
    }
    add_free(blk);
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
    return KIRI_RUNTIME_ABI_VERSION;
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
#elif KIRI_WASM_SIMD128
        i = kiri::wasm_simd::unpack_f16(s, dst, n);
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
#elif KIRI_WASM_SIMD128
        for (; i + 4 <= n; i += 4) wasm_v128_store(dst + i, kiri::wasm_simd::load_bf16x4(s + i));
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
#if defined(__linux__) && defined(CPU_COUNT)
    // Worker threads inherit the creator's CPU mask. A container or a
    // pinned inference worker may have far fewer cores than the host.
    cpu_set_t cpus;
    if (sched_getaffinity(0, sizeof(cpus), &cpus) == 0) {
        const unsigned allowed = CPU_COUNT(&cpus);
        if (allowed && (hw == 0 || allowed < hw)) hw = allowed;
    }
#endif
    if (hw == 0) return 1;
    return std::min<int>(static_cast<int>(hw), 16);
}

static int detect_spin_budget_us() {
    if (const char* env = std::getenv("KIRI_CPU_SPIN_US")) {
        char* end = nullptr;
        const long v = std::strtol(env, &end, 10);
        if (end && !*end && v >= 0 && v <= 10000) return static_cast<int>(v);
    }
    return 200;
}

class ThreadPool {
public:
    ThreadPool()
        : num_threads_(detect_default_threads()),
          spin_budget_us_(detect_spin_budget_us()) {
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

    // Divide [0, total_items) into balanced, independently claimable ranges.
    // A worker that sleeps through a short job never delays the caller.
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
        const int n_workers = active - 1;
        const int ranges = std::min(active * 4, total_items / std::max(1, min_items_per_thread));
        struct WorkCtx {
            int total_items;
            int active;
            std::remove_reference_t<Fn>* fn;
        };
        WorkCtx ctx{total_items, ranges, &fn};
        work_ctx_ = &ctx;
        work_trampoline_ = [](void* p, int tid) {
            auto* c = static_cast<WorkCtx*>(p);
            int base = c->total_items / c->active;
            int rem  = c->total_items % c->active;
            int start = tid * base + std::min(tid, rem);
            int end   = start + base + (tid < rem ? 1 : 0);
            if (start < end) (*c->fn)(start, end);
        };
        remaining_.store(ranges, std::memory_order_relaxed);
        // The upper bits are a generation tag. A late worker can never
        // claim a range from another job using a stale work descriptor.
        const uint64_t next_gen = (gen_.load(std::memory_order_relaxed) & ~job_mask) + job_mask + 1;
        unclaimed_.store(next_gen | static_cast<uint64_t>(ranges), std::memory_order_relaxed);
        gen_.store(next_gen | static_cast<uint64_t>(n_workers), std::memory_order_seq_cst);

        // Full seq_cst ordering guarantees we never miss a worker entering cv_.wait on ARM64.
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        consume(next_gen);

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

    void consume(uint64_t generation) {
        uint64_t available = unclaimed_.load(std::memory_order_relaxed);
        int done = 0;
        while ((available & ~job_mask) == generation && (available & job_mask)) {
            const int id = int(available & job_mask) - 1;
            if (!unclaimed_.compare_exchange_weak(available, available - 1, std::memory_order_relaxed))
                continue;
            // A successful claim keeps the stack context alive until the
            // owner observes completion of all ranges, including this one.
            work_trampoline_(work_ctx_, id);
            ++done;
            available = unclaimed_.load(std::memory_order_relaxed);
        }
        if (done) remaining_.fetch_sub(done, std::memory_order_release);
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
            gen_.fetch_add(job_mask + 1, std::memory_order_seq_cst);
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    void worker_loop(int tid, uint64_t seen_gen) {
        // A pause instruction has very different latency on heterogeneous
        // cores. Bound active waiting by elapsed time, checking the clock only
        // once per batch of pauses. This keeps workers awake across short,
        // serial operations between two dependent parallel projections.
        using Clock = std::chrono::steady_clock;
        const auto spin_budget = std::chrono::microseconds(spin_budget_us_);
        while (true) {
            if (spin_budget_us_ > 0) {
                const auto deadline = Clock::now() + spin_budget;
                unsigned spin = 0;
                while (gen_.load(std::memory_order_acquire) == seen_gen) {
                    if (stop_.load(std::memory_order_acquire)) return;
                    if ((++spin & 255u) || Clock::now() < deadline) {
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
            } else {
                while (gen_.load(std::memory_order_acquire) == seen_gen) {
                    if (stop_.load(std::memory_order_acquire)) return;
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

            if (tid <= static_cast<int>(seen_gen & job_mask)) consume(seen_gen & ~job_mask);
        }
    }

    std::atomic<int> num_threads_;
    int spin_budget_us_ = 200;
    std::atomic<bool> stop_{false};
    std::atomic<bool> in_parallel_{false};
    // Polling for the next job must not invalidate the completion counter.
    alignas(64) std::atomic<uint64_t> gen_{0};
    static constexpr uint64_t job_mask = 511;  // up to 64 workers, four ranges each
    alignas(64) std::atomic<uint64_t> unclaimed_{0};
    alignas(64) std::atomic<int> remaining_{0};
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
    if (storage) storage->allocations = &allocations;
#else
    (void)allocations;
#endif
}

ScratchScope::~ScratchScope() {
#if !defined(__wasm__)
    if (bound_scratch) bound_scratch->allocations = nullptr;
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

const void* raw_e8_codebook(int level) {
    if (level == 2) return ensure_e8_lut_k2_f32();
    if (level == 3) return ensure_e8_lut_k3();
    if (level == 4) return ensure_e8_lut_k4();
    return nullptr;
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
    v128_t q16 = wasm_i16x8_load8x8(p);
    w0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(q16));
    w1 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(q16));
}

KIRI_INLINE void store_i16x8_as_f32_wasm(float* dst, v128_t v) {
    wasm_v128_store(dst, wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(v)));
    wasm_v128_store(dst + 4, wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(v)));
}

template <bool SYM, int Shift>
KIRI_INLINE v128_t w4_byte_table_wasm() {
    constexpr auto byte = [](int q) {
        float f = static_cast<float>(q - (SYM ? 8 : 0));
        return static_cast<uint8_t>(__builtin_bit_cast(uint32_t, f) >> Shift);
    };
    return wasm_u8x16_make(byte(0), byte(1), byte(2), byte(3), byte(4), byte(5), byte(6), byte(7),
                          byte(8), byte(9), byte(10), byte(11), byte(12), byte(13), byte(14), byte(15));
}

// Each int4 value is exactly representable in the high two bytes of FP32.
// Two 16-byte tables reconstruct them without per-element integer conversion.
template <bool SYM>
KIRI_INLINE void unpack_w4x16_wasm(v128_t q, v128_t& lo, v128_t& hi) {
    const v128_t a = wasm_i8x16_swizzle(w4_byte_table_wasm<SYM, 16>(), q);
    const v128_t b = wasm_i8x16_swizzle(w4_byte_table_wasm<SYM, 24>(), q);
    lo = wasm_i8x16_shuffle(a, b, 0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23);
    hi = wasm_i8x16_shuffle(a, b, 8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31);
}

KIRI_INLINE void dot_bf16x8_wasm(v128_t q, const float* x, v128_t& a, v128_t& b) {
    const v128_t z = wasm_i32x4_splat(0);
    const v128_t lo = wasm_i16x8_shuffle(z, q, 0,8,1,9,2,10,3,11);
    const v128_t hi = wasm_i16x8_shuffle(z, q, 4,12,5,13,6,14,7,15);
    a = wasm_f32x4_add(a, wasm_f32x4_mul(lo, wasm_v128_load(x)));
    b = wasm_f32x4_add(b, wasm_f32x4_mul(hi, wasm_v128_load(x + 4)));
}

template <bool SYM>
KIRI_INLINE void w4_dot32_wasm(
    const uint8_t* src, const float* xe, const float* xo, v128_t& a, v128_t& b
) {
    const v128_t raw = wasm_v128_load(src);
    const v128_t mask = wasm_i8x16_splat(15);
    v128_t e0, e1, o0, o1;
    unpack_w4x16_wasm<SYM>(wasm_v128_and(raw, mask), e0, e1);
    unpack_w4x16_wasm<SYM>(wasm_v128_and(wasm_u16x8_shr(raw, 4), mask), o0, o1);
    dot_bf16x8_wasm(e0, xe, a, b);
    dot_bf16x8_wasm(o0, xo, a, b);
    dot_bf16x8_wasm(e1, xe + 8, a, b);
    dot_bf16x8_wasm(o1, xo + 8, a, b);
}

// Eight packed pairs fit one lookup by joining low and high nibbles.
template <bool SYM>
KIRI_INLINE void w4_dot16_wasm(
    const uint8_t* src, const float* xe, const float* xo, v128_t& a, v128_t& b
) {
    const v128_t u = wasm_v128_load64_zero(src);
    const v128_t v = wasm_i64x2_shuffle(u, wasm_u16x8_shr(u, 4), 0, 2);
    v128_t e, o;
    unpack_w4x16_wasm<SYM>(wasm_v128_and(v, wasm_i8x16_splat(15)), e, o);
    dot_bf16x8_wasm(e, xe, a, b);
    dot_bf16x8_wasm(o, xo, a, b);
}

// The last 0..7 bytes and any unpaired nibbles use one output per lane.
// Accumulate in the same order as the scalar tails of the one-row dots.
template <bool W4, bool SYM, class Byte>
KIRI_INLINE v128_t quant_tail_wasm(
    const Byte* q, int stride, const float* x, const float* x_odd,
    int begin, int stop, int p, int end, v128_t dot
) {
    auto gather = [&](int j) {
        const Byte* w = q + j;
        return wasm_i32x4_make(w[0], w[stride], w[2 * stride], w[3 * stride]);
    };
    auto product = [](v128_t v, const float* value) {
        if constexpr (W4 && SYM) v = wasm_i32x4_sub(v, wasm_i32x4_splat(8));
        return wasm_f32x4_mul(wasm_v128_load32_splat(value), wasm_f32x4_convert_i32x4(v));
    };
    auto even = [&](v128_t v, int j) {
        return product(wasm_v128_and(v, wasm_i32x4_splat(15)), x + j);
    };
    auto odd = [&](v128_t v, int j) { return product(wasm_u32x4_shr(v, 4), x_odd + j); };
    auto term = [&](v128_t v, int j) {
        if constexpr (W4) return wasm_f32x4_add(even(v, j), odd(v, j));
        return product(v, x + j);
    };

    if (W4 && (begin & 1)) dot = wasm_f32x4_add(odd(gather(begin / 2), begin / 2), dot);
    if (p + 4 <= end) {
        const Byte* w = q + p;
        v128_t packed = wasm_v128_load32_zero(w);
        packed = wasm_v128_load32_lane(w + stride, packed, 1);
        packed = wasm_v128_load32_lane(w + 2 * stride, packed, 2);
        packed = wasm_v128_load32_lane(w + 3 * stride, packed, 3);
        for (int i = 0; i < 4; ++i) {
            const v128_t v = W4 ? wasm_v128_and(wasm_u32x4_shr(packed, 8 * i), wasm_i32x4_splat(255))
                                : wasm_i32x4_shr(wasm_i32x4_shl(packed, 24 - 8 * i), 24);
            dot = wasm_f32x4_add(dot, term(v, p + i));
        }
        p += 4;
    }
    for (; p < end; ++p) dot = wasm_f32x4_add(dot, term(gather(p), p));
    if (W4 && (stop & 1)) dot = wasm_f32x4_add(dot, even(gather(end), end));
    return dot;
}

template <bool W4, bool SYM, bool Aligned, class Byte>
static void quant_gemv_rows4_wasm(
    int K, int g, int n_g, const Byte* weights,
    const float* sc, const float* zp, const float* bias,
    const float* x, const float* x_odd, const float* x_gsum, float* out
) {
    constexpr int Step = W4 ? 16 : 8;
    const int row_bytes = W4 ? (K + 1) / 2 : K;
    const int group_bytes = W4 ? g / 2 : g;
    const auto* q = reinterpret_cast<const uint8_t*>(weights);
    const v128_t zero = wasm_f32x4_splat(0.0f);
    v128_t totals = bias ? wasm_v128_load(bias) : zero;
    int p = 0;
    for (int gi = 0; gi < n_g; ++gi) {
        const int begin = gi * g;
        const int stop = begin + kiri_min(g, K - begin);
        if constexpr (!Aligned) p = W4 ? (begin + 1) / 2 : begin;
        const int end = Aligned ? p + kiri_min(group_bytes, row_bytes - p)
                                : (W4 ? stop / 2 : stop);
        const int last = Aligned ? end : end - Step + 1;
        v128_t a[4] = {}, b[4] = {};
        for (; p < last; p += Step) {
            for (int r = 0; r < 4; ++r) {
                const uint8_t* src = q + static_cast<size_t>(r) * row_bytes + p;
                if constexpr (W4) {
                    w4_dot32_wasm<SYM>(src, x + p, x_odd + p, a[r], b[r]);
                } else {
                    v128_t w0, w1;
                    load_i8x8_to_f32x4x2_wasm(reinterpret_cast<const int8_t*>(src), w0, w1);
                    a[r] = wasm_f32x4_add(a[r], wasm_f32x4_mul(w0, wasm_v128_load(x + p)));
                    b[r] = wasm_f32x4_add(b[r], wasm_f32x4_mul(w1, wasm_v128_load(x + p + 4)));
                }
            }
        }
        if constexpr (!Aligned && W4) {
            if (p + 8 <= end) {
                for (int r = 0; r < 4; ++r) {
                    w4_dot16_wasm<SYM>(q + r * row_bytes + p, x + p, x_odd + p, a[r], b[r]);
                }
                p += 8;
            }
        }
        v128_t dot = kiri::wasm_simd::hsum_four(
            wasm_f32x4_add(a[0], b[0]), wasm_f32x4_add(a[1], b[1]),
            wasm_f32x4_add(a[2], b[2]), wasm_f32x4_add(a[3], b[3]));
        if constexpr (!Aligned) {
            dot = quant_tail_wasm<W4, SYM>(weights, row_bytes, x, x_odd, begin, stop, p, end, dot);
        }
        if constexpr (!SYM) {
            v128_t z = wasm_f32x4_make(zp[gi], zp[n_g + gi], zp[2*n_g + gi], zp[3*n_g + gi]);
            dot = wasm_f32x4_sub(dot, wasm_f32x4_mul(z, wasm_f32x4_splat(x_gsum[gi])));
        }
        v128_t s = wasm_f32x4_make(sc[gi], sc[n_g + gi], sc[2*n_g + gi], sc[3*n_g + gi]);
        totals = wasm_f32x4_add(totals, wasm_f32x4_mul(dot, s));
    }
    wasm_v128_store(out, totals);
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
#elif KIRI_WASM_SIMD128
        for (; j + 4 <= K_pair; j += 4) {
            v128_t a = wasm_v128_load(xr + 2 * j);
            v128_t b = wasm_v128_load(xr + 2 * j + 4);
            wasm_v128_store(xe + j, wasm_i32x4_shuffle(a, b, 0, 2, 4, 6));
            wasm_v128_store(xo + j, wasm_i32x4_shuffle(a, b, 1, 3, 5, 7));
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
#elif KIRI_WASM_SIMD128
        if (do_clamp && (s_dtype == DT_F16 || s_dtype == DT_BF16 || s_dtype == DT_F32)) {
            size_t i = 0;
            if (s_dtype == DT_F16) {
                i = kiri::wasm_simd::unpack_f16<true>(static_cast<const uint16_t*>(scales), dst_s, n_sc, min_s);
            } else {
                const v128_t minimum = wasm_f32x4_splat(min_s);
                for (; i + 4 <= n_sc; i += 4) {
                    const v128_t v = s_dtype == DT_F32 ? wasm_v128_load(static_cast<const float*>(scales) + i)
                        : kiri::wasm_simd::load_bf16x4(static_cast<const uint16_t*>(scales) + i);
                    wasm_v128_store(dst_s + i, wasm_f32x4_pmax(v, minimum));
                }
            }
            for (; i < n_sc; ++i) {
                const float x = read_val_f32(scales, s_dtype, i);
                dst_s[i] = x < min_s ? min_s : x;
            }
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

template<int Weight>
KIRI_AVX_TARGET KIRI_INLINE __m256 load_weight8_avx2(const uint8_t* b, size_t offset) {
    if constexpr (Weight == DT_F32)
        return _mm256_loadu_ps(reinterpret_cast<const float*>(b) + offset);
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + offset * 2));
    if constexpr (Weight == DT_BF16)
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
    return _mm256_cvtph_ps(v);
#else
    static_assert(Weight != DT_F16);
#endif
}

// A small register tile shared by dense projections and attention scores.
// Convert sixteen-bit weights directly in the dot loop, reusing each weight
// vector across rows. No matrix packing or per-call temporary is needed.
template<int Weight, int Rows>
static KIRI_AVX_TARGET void gemm_nt_avx2(
    int n, int k, const float* a, int lda, const uint8_t* b, int ldb,
    float* c, int ldc, float alpha, float beta
) {
    int col = 0;
    for (; col + 4 <= n; col += 4) {
        __m256 acc[Rows][4]{};
        for (int p = 0; p < k; p += 8) {
            __m256 av[Rows];
            for (int r = 0; r < Rows; ++r) av[r] = _mm256_loadu_ps(a + size_t(r) * lda + p);
            for (int j = 0; j < 4; ++j) {
                const __m256 w = load_weight8_avx2<Weight>(b, size_t(col + j) * ldb + p);
                for (int r = 0; r < Rows; ++r) acc[r][j] = _mm256_fmadd_ps(av[r], w, acc[r][j]);
            }
        }
        for (int r = 0; r < Rows; ++r) {
            float* dst = c + size_t(r) * ldc + col;
            __m128 sum = _mm_mul_ps(hsum_four_avx2(acc[r]), _mm_set1_ps(alpha));
            if (beta != 0.f) sum = _mm_fmadd_ps(_mm_set1_ps(beta), _mm_loadu_ps(dst), sum);
            _mm_storeu_ps(dst, sum);
        }
    }
    for (; col < n; ++col) {
        __m256 acc[Rows]{};
        for (int p = 0; p < k; p += 8) {
            const __m256 w = load_weight8_avx2<Weight>(b, size_t(col) * ldb + p);
            for (int r = 0; r < Rows; ++r)
                acc[r] = _mm256_fmadd_ps(_mm256_loadu_ps(a + size_t(r) * lda + p), w, acc[r]);
        }
        for (int r = 0; r < Rows; ++r) {
            float& dst = c[size_t(r) * ldc + col];
            const float v = alpha * hsum_m256(acc[r]);
            dst = beta == 0.f ? v : beta * dst + v;
        }
    }
}

template<int Weight>
static KIRI_AVX_TARGET void gemm_nt_rows_avx2(
    int m, int n, int k, const float* a, int lda, const uint8_t* b, int ldb,
    float* c, int ldc, float alpha, float beta
) {
    int r = 0;
    for (; r + 1 < m; r += 2)
        gemm_nt_avx2<Weight,2>(n, k, a + size_t(r) * lda, lda, b, ldb,
                                c + size_t(r) * ldc, ldc, alpha, beta);
    if (r < m) gemm_nt_avx2<Weight,1>(n, k, a + size_t(r) * lda, lda, b, ldb,
                                      c + size_t(r) * ldc, ldc, alpha, beta);
}

// Contiguous right operand, in particular probabilities times values.
// The K loop stays in the same order for every output column.
// Row-major outer products for both ordinary and dequantized panels.
template<int Rows>
static KIRI_AVX_TARGET KIRI_INLINE void outer16_avx2(
    const float* x, int lda, const float* b, int ldb, int depth, __m256 (&acc)[Rows][2]) {
    for (int j = 0; j < depth; ++j) {
        const float* p = b + size_t(j) * ldb;
        const auto lo = _mm256_loadu_ps(p), hi = _mm256_loadu_ps(p + 8);
        for (int i = 0; i < Rows; ++i) {
            const auto v = _mm256_broadcast_ss(x + size_t(i) * lda + j);
            acc[i][0] = _mm256_fmadd_ps(v, lo, acc[i][0]);
            acc[i][1] = _mm256_fmadd_ps(v, hi, acc[i][1]);
        }
    }
}

template<int Rows>
static KIRI_AVX_TARGET void gemm_nn_block_avx2(int n, int k, const float* a, int lda,
    const float* b, int ldb, float* c, int ldc, float alpha) {
    for (int col = 0; col < n; col += 16) {
        // beta is zero. Overlap the last tile without reading or writing
        // padding, and evaluate repeated columns in the same order.
        col = kiri_min(col, n - 16);
        __m256 acc[Rows][2]{};
        outer16_avx2(a, lda, b + col, ldb, k, acc);
        for (int r = 0; r < Rows; ++r)
            for (int j = 0; j < 2; ++j)
                _mm256_storeu_ps(c + size_t(r) * ldc + col + 8*j,
                                 _mm256_mul_ps(acc[r][j], _mm256_set1_ps(alpha)));
    }
}

template<int Weight, int Width>
static KIRI_AVX_TARGET void matvec_nn_avx2(
    int m, int n, int k, const float* a, int lda, const void* b, int ldb,
    float* c, int ldc, float alpha, float beta
) {
    for (int r = 0; r < m; ++r) {
        for (int col = 0; col < n; col += Width) {
            __m256 acc[Width / 8]{};
            for (int p = 0; p < k; ++p) {
                const auto x = _mm256_set1_ps(a[size_t(r) * lda + p]);
                for (int j = 0; j < Width / 8; ++j) {
                    const auto v = load_weight8_avx2<Weight>(static_cast<const uint8_t*>(b),
                                                               size_t(p) * ldb + col + j * 8);
                    acc[j] = _mm256_fmadd_ps(x, v, acc[j]);
                }
            }
            for (int j = 0; j < Width / 8; ++j) {
                float* dst = c + size_t(r) * ldc + col + j * 8;
                auto sum = _mm256_mul_ps(acc[j], _mm256_set1_ps(alpha));
                if (beta != 0.f) sum = _mm256_fmadd_ps(_mm256_set1_ps(beta), _mm256_loadu_ps(dst), sum);
                _mm256_storeu_ps(dst, sum);
            }
        }
    }
}

static KIRI_AVX_TARGET void gemm_nn_avx2(
    int m, int n, int k, const float* a, int lda, const float* b, int ldb,
    float* c, int ldc, float alpha, float beta
) {
    if (beta == 0.f && n >= 16 && (m >= 6 || n % 8)) {
        int r = 0;
        for (; r <= m - 6; r += 6)
            gemm_nn_block_avx2<6>(n, k, a + size_t(r) * lda, lda, b, ldb, c + size_t(r) * ldc, ldc, alpha);
        for (; r < m; ++r)
            gemm_nn_block_avx2<1>(n, k, a + size_t(r) * lda, lda, b, ldb, c + size_t(r) * ldc, ldc, alpha);
        return;
    }
    for (int r = 0; r < m; ++r) {
        for (int col = 0; col < n; col += 32) {
            const int count = kiri_min(32, n - col) / 8;
            __m256 acc[4]{};
            for (int p = 0; p < k; ++p) {
                const __m256 x = _mm256_set1_ps(a[size_t(r) * lda + p]);
                const float* w = b + size_t(p) * ldb + col;
                for (int i = 0; i < count; ++i)
                    acc[i] = _mm256_fmadd_ps(x, _mm256_loadu_ps(w + i * 8), acc[i]);
            }
            for (int i = 0; i < count; ++i) {
                float* dst = c + size_t(r) * ldc + col + i * 8;
                __m256 sum = _mm256_mul_ps(acc[i], _mm256_set1_ps(alpha));
                if (beta != 0.f) sum = _mm256_fmadd_ps(_mm256_set1_ps(beta), _mm256_loadu_ps(dst), sum);
                _mm256_storeu_ps(dst, sum);
            }
        }
    }
}
#endif

#if !defined(__wasm__)
#if KIRI_AVX2 || KIRI_AUTO_AVX2
// Strict comparisons per lane preserve the first maximum. Start every
// lane at index zero, so an initial NaN wins just as in the scalar loop.
template<int DType>
static KIRI_AVX_TARGET int argmax_avx2(const uint8_t* values, int n) {
    const __m256 v0 = load_weight8_avx2<DType>(values, 0);
    const auto first = _mm256_broadcastss_ps(_mm256_castps256_ps128(v0));
    __m256 high[2]{first, first};
    __m256i index[2]{};
    auto pos = _mm256_setr_epi32(0,1,2,3,4,5,6,7);
    int i = 0;
    for (; i <= n - 16; i += 16) {
        for (int j = 0; j < 2; ++j) {
            const auto x = load_weight8_avx2<DType>(values, i + j * 8);
            const auto higher = _mm256_cmp_ps(x, high[j], _CMP_GT_OQ);
            high[j] = _mm256_max_ps(x, high[j]);
            index[j] = _mm256_blendv_epi8(index[j], pos, _mm256_castps_si256(higher));
            pos = _mm256_add_epi32(pos, _mm256_set1_epi32(8));
        }
    }
    float best = _mm_cvtss_f32(_mm256_castps256_ps128(v0));
    int winner = 0;
    for (int j = 0; j < 2; ++j) {
        alignas(32) float scores[8];
        alignas(32) int ids[8];
        _mm256_store_ps(scores, high[j]);
        _mm256_store_si256(reinterpret_cast<__m256i*>(ids), index[j]);
        for (int t = 0; t < 8; ++t) {
            if (scores[t] > best || (scores[t] == best && ids[t] < winner)) {
                best = scores[t];
                winner = ids[t];
            }
        }
    }
    for (; i < n; ++i) {
        const float x = read_val_f32(values, DType, i);
        if (x > best) { best = x; winner = i; }
    }
    return winner;
}

// Swap an 8x8 tile in registers. Each input and output access stays
// contiguous even when either leading dimension is not vector aligned.
static KIRI_AVX_TARGET KIRI_INLINE void transpose8_avx2(
    const float* src, size_t src_stride, float* dst, size_t dst_stride) {
    __m256 p[8], q[8];
    for (int i = 0; i < 8; i += 2) {
        const auto a = _mm256_loadu_ps(src + i * src_stride);
        const auto b = _mm256_loadu_ps(src + (i + 1) * src_stride);
        p[i] = _mm256_unpacklo_ps(a,b);
        p[i+1] = _mm256_unpackhi_ps(a,b);
    }
    for (int i = 0; i < 8; i += 4) {
        q[i] = _mm256_shuffle_ps(p[i], p[i+2], 0x44);
        q[i+1] = _mm256_shuffle_ps(p[i], p[i+2], 0xee);
        q[i+2] = _mm256_shuffle_ps(p[i+1], p[i+3], 0x44);
        q[i+3] = _mm256_shuffle_ps(p[i+1], p[i+3], 0xee);
    }
    for (int i = 0; i < 4; ++i) {
        _mm256_storeu_ps(dst + i * dst_stride, _mm256_permute2f128_ps(q[i], q[i+4], 0x20));
        _mm256_storeu_ps(dst + (i+4) * dst_stride, _mm256_permute2f128_ps(q[i], q[i+4], 0x31));
    }
}

static KIRI_AVX_TARGET void transpose_avx2(const float* src, float* dst, size_t rows, size_t cols) {
    // Limit the number of open output cache lines for wide matrices.
    for (size_t c = 0; c < cols; c += 32) {
        const size_t end = c + 32 < cols ? c + 32 : cols;
        size_t r = 0;
        for (; r + 8 <= rows; r += 8) {
            size_t j = c;
            for (; j + 8 <= end; j += 8)
                transpose8_avx2(src + r * cols + j, cols, dst + j * rows + r, rows);
            for (; j < end; ++j)
                for (int i = 0; i < 8; ++i) dst[j * rows + r + i] = src[(r + i) * cols + j];
        }
        for (; r < rows; ++r)
            for (size_t j = c; j < end; ++j) dst[j * rows + r] = src[r * cols + j];
    }
}

// Range reduction x = k*log(2) + r with |r| <= log(2)/2. The two
// constants preserve the low bits of r. The degree-seven Taylor
// remainder on this interval is less than 8e-9 before FP32 rounding.
static KIRI_AVX_TARGET inline __m256 exp_normal_avx2(__m256 x) {
    const auto k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504089f)),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    auto r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693145751953125f), x);
    r = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.42860676533e-6f), r);
    auto v = _mm256_set1_ps(1.f / 5040);
    v = _mm256_fmadd_ps(v, r, _mm256_set1_ps(1.f / 720));
    v = _mm256_fmadd_ps(v, r, _mm256_set1_ps(1.f / 120));
    v = _mm256_fmadd_ps(v, r, _mm256_set1_ps(1.f / 24));
    v = _mm256_fmadd_ps(v, r, _mm256_set1_ps(1.f / 6));
    v = _mm256_fmadd_ps(v, r, _mm256_set1_ps(.5f));
    v = _mm256_fmadd_ps(v, r, _mm256_set1_ps(1.f));
    v = _mm256_fmadd_ps(v, r, _mm256_set1_ps(1.f));
    const auto exponent = _mm256_add_epi32(_mm256_cvttps_epi32(k), _mm256_set1_epi32(127));
    return _mm256_mul_ps(v, _mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23)));
}

// Short reductions over attention scores. Preserve first-NaN / all-masked
// handling by declining rows with non-finite values before modifying them.
static KIRI_AVX_TARGET bool softmax_avx2(float* row, int n) {
    auto mx = _mm256_loadu_ps(row);
    auto mn = mx;
    auto nan = _mm256_cmp_ps(mx, mx, _CMP_UNORD_Q);
    for (int i = 8; i < n; i += 8) {
        const auto x = _mm256_loadu_ps(row + kiri_min(n - 8, i));
        mx = _mm256_max_ps(mx, x);
        mn = _mm256_min_ps(mn, x);
        nan = _mm256_or_ps(nan, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
    }
    if (_mm256_movemask_ps(nan)) return false;
    auto top = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
    top = _mm_max_ps(top, _mm_movehl_ps(top, top));
    top = _mm_max_ss(top, _mm_shuffle_ps(top, top, 1));
    const auto shift = _mm256_broadcastss_ps(top);
    if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_sub_ps(shift, mn), _mm256_set1_ps(87.f), _CMP_NLE_UQ)))
        return false;
    __m256d l{}, h{};
    int i = 0;
    for (; i <= n - 8; i += 8) {
        const auto v = exp_normal_avx2(_mm256_sub_ps(_mm256_loadu_ps(row + i), shift));
        _mm256_storeu_ps(row + i, v);
        l = _mm256_add_pd(l, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
        h = _mm256_add_pd(h, _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
    }
    const auto s = _mm256_add_pd(l, h);
    const auto u = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
    double sum = _mm_cvtsd_f64(_mm_add_sd(u, _mm_unpackhi_pd(u, u)));
    for (; i < n; ++i) {
        row[i] = std::exp(row[i] - _mm_cvtss_f32(top));
        sum += row[i];
    }
    const float inv = float(1.0 / sum);
    for (i = 0; i <= n - 8; i += 8)
        _mm256_storeu_ps(row + i, _mm256_mul_ps(_mm256_loadu_ps(row + i), _mm256_set1_ps(inv)));
    for (; i < n; ++i) row[i] *= inv;
    return true;
}

static KIRI_AVX_TARGET int sigmoid_gate_avx2(const float* a, const float* gate, const float* up,
                                              float* out, int n) {
    const auto one = _mm256_set1_ps(1.f);
    int i = 0;
    for (; i <= n - 8; i += 8) {
        const auto g = _mm256_loadu_ps(gate + i);
        const auto abs_g = _mm256_andnot_ps(_mm256_set1_ps(-0.f), g);
        // Keep overflow, underflow and NaN behavior on the libm path.
        if (_mm256_movemask_ps(_mm256_cmp_ps(abs_g, _mm256_set1_ps(87.f), _CMP_NLE_UQ))) break;
        const auto e = exp_normal_avx2(_mm256_sub_ps(_mm256_setzero_ps(), g));
        const auto x = !a ? one : a == gate ? g : _mm256_loadu_ps(a + i);
        auto y = _mm256_div_ps(x, _mm256_add_ps(one, e));
        if (up) y = _mm256_mul_ps(y, _mm256_loadu_ps(up + i));
        _mm256_storeu_ps(out + i, y);
    }
    return i;
}

template<int Weight>
static KIRI_AVX_TARGET void rms_avx2(const float* a, const float* b, float* sum_out, float* out,
                                      int n, float eps, const uint8_t* gamma) {
    // Retain the FP64 sum of squares used by the scalar normalizer.
    __m256d l{}, h{};
    for (int i = 0; i < n; i += 8) {
        auto v = _mm256_loadu_ps(a + i);
        if (b) {
            v = _mm256_add_ps(v, _mm256_loadu_ps(b + i));
            _mm256_storeu_ps(sum_out + i, v);
        }
        const auto lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
        const auto hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
        l = _mm256_fmadd_pd(lo, lo, l);
        h = _mm256_fmadd_pd(hi, hi, h);
    }
    const auto s = _mm256_add_pd(l, h);
    const auto u = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
    const double sq = _mm_cvtsd_f64(_mm_add_sd(u, _mm_unpackhi_pd(u, u)));
    const auto inv = _mm256_set1_ps(1.f / kiri_sqrtf(float(sq * (1.0 / n)) + eps));
    const auto* src = b ? sum_out : a;
    for (int i = 0; i < n; i += 8) {
        auto y = _mm256_mul_ps(_mm256_loadu_ps(src + i), inv);
        if (gamma) y = _mm256_mul_ps(y, load_weight8_avx2<Weight>(gamma, i));
        _mm256_storeu_ps(out + i, y);
    }
}
#endif

int try_argmax(const uint8_t* values, int dtype, size_t n) {
#if KIRI_AVX2 || KIRI_AUTO_AVX2
    if (!use_avx2 || n < 32 || n > INT32_MAX) return -1;
    if (dtype == DT_F32) return argmax_avx2<DT_F32>(values, int(n));
    if (dtype == DT_BF16) return argmax_avx2<DT_BF16>(values, int(n));
#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
    if (dtype == DT_F16) return argmax_avx2<DT_F16>(values, int(n));
#endif
#else
    (void)values; (void)dtype; (void)n;
#endif
    return -1;
}

bool try_transpose_f32(const float* src, float* dst, size_t batches, size_t rows, size_t cols) {
#if KIRI_AVX2 || KIRI_AUTO_AVX2
    if (!use_avx2 || rows < 8 || cols < 8) return false;
    const size_t stride = rows * cols;
    auto run = [&](int first, int end) {
        for (int i = first; i < end; ++i)
            transpose_avx2(src + i * stride, dst + i * stride, rows, cols);
    };
    if (batches > size_t(INT32_MAX)) return false;
    if (batches > 1 && batches * stride >= 65536) get_pool().parallel_for(int(batches), 1, run);
    else run(0, int(batches));
    return true;
#else
    (void)src; (void)dst; (void)batches; (void)rows; (void)cols;
    return false;
#endif
}

bool try_softmax_f32(float* row, int n) {
#if KIRI_AVX2 || KIRI_AUTO_AVX2
    return use_avx2 && n >= 8 && softmax_avx2(row, n);
#else
    (void)row; (void)n;
    return false;
#endif
}

int sigmoid_gate_f32(const float* a, const float* gate, const float* up, float* out, int n) {
#if KIRI_AVX2 || KIRI_AUTO_AVX2
    if (use_avx2) return sigmoid_gate_avx2(a, gate, up, out, n);
#else
    (void)a; (void)gate; (void)up; (void)out; (void)n;
#endif
    return 0;
}

bool try_rms_f32(const float* a, const float* b, float* sum_out, float* out, int n,
                 float eps, const uint8_t* gamma, int dtype) {
#if KIRI_AVX2 || KIRI_AUTO_AVX2
    if (!use_avx2 || n < 8 || (n & 7)) return false;
    if (dtype == DT_F32) rms_avx2<DT_F32>(a, b, sum_out, out, n, eps, gamma);
    else if (dtype == DT_BF16) rms_avx2<DT_BF16>(a, b, sum_out, out, n, eps, gamma);
#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
    else if (dtype == DT_F16) rms_avx2<DT_F16>(a, b, sum_out, out, n, eps, gamma);
#endif
    else return false;
    return true;
#else
    (void)a; (void)b; (void)sum_out; (void)out; (void)n; (void)eps; (void)gamma; (void)dtype;
    return false;
#endif
}

// ---------------------------------------------------------------------------
// Vectorized Snake1d (x + sin^2(alpha * x) / (alpha + 1e-9))
// ---------------------------------------------------------------------------
#if !defined(__wasm__)
static constexpr float kSnakeInvHalfPi = 0.63661977236758134308f; // 2 / pi
static constexpr float kSnakeHalfPi1   = 1.5707962512969970703125f;
static constexpr float kSnakeHalfPi2   = 7.54978941586159635335e-8f;
static constexpr float kSnakeHalfPi3   = 5.39030252995776476554e-15f;
static constexpr float kSnakeRangeMax  = 4096.0f;

static inline float snake_scalar_exact(float v, float alpha, float inv_alpha) {
    const float s = static_cast<float>(std::sin(static_cast<double>(alpha * v)));
    return v + (s * s) * inv_alpha;
}

#if KIRI_NEON
static inline float32x4_t snake_sin2_neon(float32x4_t t) {
    const float32x4_t qf = vrndnq_f32(vmulq_n_f32(t, kSnakeInvHalfPi));
    const int32x4_t q = vcvtq_s32_f32(qf);
    float32x4_t r = vfmaq_n_f32(t, qf, -kSnakeHalfPi1);
    r = vfmaq_n_f32(r, qf, -kSnakeHalfPi2);
    r = vfmaq_n_f32(r, qf, -kSnakeHalfPi3);
    const float32x4_t r2 = vmulq_f32(r, r);

    // sin(r) / r polynomial (degree 7 total)
    float32x4_t sp = vdupq_n_f32(-1.98412698e-4f);
    sp = vfmaq_f32(vdupq_n_f32(8.33333333e-3f), sp, r2);
    sp = vfmaq_f32(vdupq_n_f32(-1.66666667e-1f), sp, r2);
    const float32x4_t sr = vfmaq_f32(r, r, vmulq_f32(r2, sp));

    // cos(r) polynomial (degree 8 total)
    float32x4_t cp = vdupq_n_f32(2.48015873e-5f);
    cp = vfmaq_f32(vdupq_n_f32(-1.38888889e-3f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(4.16666667e-2f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(-5.0e-1f), cp, r2);
    const float32x4_t cr = vfmaq_f32(vdupq_n_f32(1.0f), r2, cp);

    const uint32x4_t odd = vtstq_u32(vreinterpretq_u32_s32(q), vdupq_n_u32(1u));
    const float32x4_t s = vbslq_f32(odd, cr, sr);
    return vmulq_f32(s, s);
}

static void snake1d_f32_neon(const float* x, float* y, int64_t n, float alpha, float inv_alpha) {
    const float32x4_t va = vdupq_n_f32(alpha);
    const float32x4_t vi = vdupq_n_f32(inv_alpha);
    const float32x4_t vmax = vdupq_n_f32(kSnakeRangeMax);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t v0 = vld1q_f32(x + i);
        const float32x4_t v1 = vld1q_f32(x + i + 4);
        const float32x4_t t0 = vmulq_f32(v0, va);
        const float32x4_t t1 = vmulq_f32(v1, va);
        const uint32x4_t ok0 = vcltq_f32(vabsq_f32(t0), vmax);
        const uint32x4_t ok1 = vcltq_f32(vabsq_f32(t1), vmax);
        const float32x4_t o0 = vfmaq_f32(v0, snake_sin2_neon(t0), vi);
        const float32x4_t o1 = vfmaq_f32(v1, snake_sin2_neon(t1), vi);
        vst1q_f32(y + i, o0);
        vst1q_f32(y + i + 4, o1);
        if (vminvq_u32(ok0) == 0u) {
            for (int k = 0; k < 4; ++k) {
                const float tk = x[i + k] * alpha;
                if (!(std::fabs(tk) < kSnakeRangeMax)) y[i + k] = snake_scalar_exact(x[i + k], alpha, inv_alpha);
            }
        }
        if (vminvq_u32(ok1) == 0u) {
            for (int k = 4; k < 8; ++k) {
                const float tk = x[i + k] * alpha;
                if (!(std::fabs(tk) < kSnakeRangeMax)) y[i + k] = snake_scalar_exact(x[i + k], alpha, inv_alpha);
            }
        }
    }
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v0 = vld1q_f32(x + i);
        const float32x4_t t0 = vmulq_f32(v0, va);
        const uint32x4_t ok0 = vcltq_f32(vabsq_f32(t0), vmax);
        vst1q_f32(y + i, vfmaq_f32(v0, snake_sin2_neon(t0), vi));
        if (vminvq_u32(ok0) == 0u) {
            for (int k = 0; k < 4; ++k) {
                const float tk = x[i + k] * alpha;
                if (!(std::fabs(tk) < kSnakeRangeMax)) y[i + k] = snake_scalar_exact(x[i + k], alpha, inv_alpha);
            }
        }
    }
    for (; i < n; ++i) y[i] = snake_scalar_exact(x[i], alpha, inv_alpha);
}
#endif

#if KIRI_AVX2 || KIRI_AUTO_AVX2
static KIRI_AVX_TARGET void snake1d_f32_avx2(const float* x, float* y, int64_t n, float alpha, float inv_alpha) {
    const __m256 va = _mm256_set1_ps(alpha);
    const __m256 vi = _mm256_set1_ps(inv_alpha);
    const __m256 vinv = _mm256_set1_ps(kSnakeInvHalfPi);
    const __m256 vp1 = _mm256_set1_ps(-kSnakeHalfPi1);
    const __m256 vp2 = _mm256_set1_ps(-kSnakeHalfPi2);
    const __m256 vp3 = _mm256_set1_ps(-kSnakeHalfPi3);
    const __m256 vmax = _mm256_set1_ps(kSnakeRangeMax);
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i one = _mm256_set1_epi32(1);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 t = _mm256_mul_ps(v, va);
        const __m256 ok = _mm256_cmp_ps(_mm256_and_ps(t, absmask), vmax, _CMP_LT_OQ);
        const __m256 qf = _mm256_round_ps(_mm256_mul_ps(t, vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i q = _mm256_cvtps_epi32(qf);
        __m256 r = _mm256_fmadd_ps(qf, vp1, t);
        r = _mm256_fmadd_ps(qf, vp2, r);
        r = _mm256_fmadd_ps(qf, vp3, r);
        const __m256 r2 = _mm256_mul_ps(r, r);

        __m256 sp = _mm256_set1_ps(-1.98412698e-4f);
        sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(8.33333333e-3f));
        sp = _mm256_fmadd_ps(sp, r2, _mm256_set1_ps(-1.66666667e-1f));
        const __m256 sr = _mm256_fmadd_ps(r, _mm256_mul_ps(r2, sp), r);

        __m256 cp = _mm256_set1_ps(2.48015873e-5f);
        cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-1.38888889e-3f));
        cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(4.16666667e-2f));
        cp = _mm256_fmadd_ps(cp, r2, _mm256_set1_ps(-5.0e-1f));
        const __m256 cr = _mm256_fmadd_ps(r2, cp, _mm256_set1_ps(1.0f));

        const __m256 odd = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(q, one), one));
        const __m256 s = _mm256_blendv_ps(sr, cr, odd);
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(_mm256_mul_ps(s, s), vi, v));
        if (_mm256_movemask_ps(ok) != 0xFF) {
            for (int k = 0; k < 8; ++k) {
                const float tk = x[i + k] * alpha;
                if (!(std::fabs(tk) < kSnakeRangeMax)) y[i + k] = snake_scalar_exact(x[i + k], alpha, inv_alpha);
            }
        }
    }
    for (; i < n; ++i) y[i] = snake_scalar_exact(x[i], alpha, inv_alpha);
}
#endif

void snake1d_f32(const float* x, float* y, int64_t n, float alpha, float inv_alpha) {
    if (n <= 0) return;
#if KIRI_NEON
    snake1d_f32_neon(x, y, n, alpha, inv_alpha);
#elif KIRI_AVX2 || KIRI_AUTO_AVX2
    if (use_avx2) {
        snake1d_f32_avx2(x, y, n, alpha, inv_alpha);
        return;
    }
    for (int64_t i = 0; i < n; ++i) y[i] = snake_scalar_exact(x[i], alpha, inv_alpha);
#else
    for (int64_t i = 0; i < n; ++i) y[i] = snake_scalar_exact(x[i], alpha, inv_alpha);
#endif
}

// ---------------------------------------------------------------------------
// ARMv9 / Apple M4 SME Outer-Product Tile GEMM (runtime-dispatched)
// ---------------------------------------------------------------------------
static bool detect_arm_sme() {
#if KIRI_HAVE_ARM_SME
#if defined(__APPLE__)
    int val = 0;
    size_t len = sizeof(val);
    return sysctlbyname("hw.optional.arm.FEAT_SME", &val, &len, nullptr, 0) == 0 && val != 0;
#elif defined(__linux__)
    return (getauxval(AT_HWCAP2) & (1UL << 23)) != 0;
#else
    return false;
#endif
#else
    return false;
#endif
}

static const bool use_arm_sme = detect_arm_sme();

#if KIRI_HAVE_ARM_SME
static constexpr int kSmeMaxSvl = 32;
static constexpr int kSmeKBlk = 64;

__arm_locally_streaming __attribute__((target("sme")))
static int sme_svl_f32() {
    return static_cast<int>(svcntw());
}

__attribute__((target("sme")))
static inline float sme_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

__attribute__((target("sme")))
static inline float sme_bf16_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

// Compute rows [m_begin, m_end) of C = alpha * op(A) * op(B) + beta * C using 2x2 ZA tiles.
// Never calls non-streaming library routines inside streaming mode.
__arm_locally_streaming __arm_new("za") __attribute__((target("sme")))
static void gemm_sme_slice_f32(
    bool trans_b, int m_begin, int m_end, int n, int k,
    const float* a, int lda, const void* b, int ldb, int b_dtype,
    float* c, int ldc, float alpha, float beta
) {
    const int svl = static_cast<int>(svcntw());
    if (svl <= 0 || svl > kSmeMaxSvl) return;
    const int tm = svl * 2;
    const int tn = svl * 2;

    alignas(64) float a_panel[kSmeKBlk * (kSmeMaxSvl * 2)];
    alignas(64) float b_panel[kSmeKBlk * (kSmeMaxSvl * 2)];
    alignas(64) float row_buf[kSmeMaxSvl];

    const auto* bf32 = static_cast<const float*>(b);
    const auto* bu16 = static_cast<const uint16_t*>(b);

    for (int mi = m_begin; mi < m_end; mi += tm) {
        const int cur_m = (m_end - mi < tm) ? (m_end - mi) : tm;
        const int m0 = (cur_m < svl) ? cur_m : svl;
        const int m1 = (cur_m > svl) ? (cur_m - svl) : 0;
        const svbool_t pm0 = svwhilelt_b32(0, m0);
        const svbool_t pm1 = svwhilelt_b32(0, m1);

        for (int nj = 0; nj < n; nj += tn) {
            const int cur_n = (n - nj < tn) ? (n - nj) : tn;
            const int n0 = (cur_n < svl) ? cur_n : svl;
            const int n1 = (cur_n > svl) ? (cur_n - svl) : 0;
            const svbool_t pn0 = svwhilelt_b32(0, n0);
            const svbool_t pn1 = svwhilelt_b32(0, n1);

            svzero_za();

            for (int kb = 0; kb < k; kb += kSmeKBlk) {
                const int kl = (k - kb < kSmeKBlk) ? (k - kb) : kSmeKBlk;

                // Pack A panel: [kl, tm]
                for (int kk = 0; kk < kl; ++kk) {
                    float* dst = a_panel + kk * tm;
                    for (int i = 0; i < cur_m; ++i) {
                        dst[i] = a[static_cast<size_t>(mi + i) * lda + (kb + kk)];
                    }
                    for (int i = cur_m; i < tm; ++i) dst[i] = 0.0f;
                }

                // Pack B panel: [kl, tn]
                if (!trans_b) {
                    if (b_dtype == DT_F32) {
                        for (int kk = 0; kk < kl; ++kk) {
                            const float* src = bf32 + static_cast<size_t>(kb + kk) * ldb + nj;
                            float* dst = b_panel + kk * tn;
                            for (int j = 0; j < cur_n; ++j) dst[j] = src[j];
                            for (int j = cur_n; j < tn; ++j) dst[j] = 0.0f;
                        }
                    } else if (b_dtype == DT_F16) {
                        for (int kk = 0; kk < kl; ++kk) {
                            const uint16_t* src = bu16 + static_cast<size_t>(kb + kk) * ldb + nj;
                            float* dst = b_panel + kk * tn;
                            for (int j = 0; j < cur_n; ++j) dst[j] = sme_f16_to_f32(src[j]);
                            for (int j = cur_n; j < tn; ++j) dst[j] = 0.0f;
                        }
                    } else {
                        for (int kk = 0; kk < kl; ++kk) {
                            const uint16_t* src = bu16 + static_cast<size_t>(kb + kk) * ldb + nj;
                            float* dst = b_panel + kk * tn;
                            for (int j = 0; j < cur_n; ++j) dst[j] = sme_bf16_to_f32(src[j]);
                            for (int j = cur_n; j < tn; ++j) dst[j] = 0.0f;
                        }
                    }
                } else {
                    if (b_dtype == DT_F32) {
                        for (int kk = 0; kk < kl; ++kk) {
                            float* dst = b_panel + kk * tn;
                            for (int j = 0; j < cur_n; ++j) {
                                dst[j] = bf32[static_cast<size_t>(nj + j) * ldb + (kb + kk)];
                            }
                            for (int j = cur_n; j < tn; ++j) dst[j] = 0.0f;
                        }
                    } else if (b_dtype == DT_F16) {
                        for (int kk = 0; kk < kl; ++kk) {
                            float* dst = b_panel + kk * tn;
                            for (int j = 0; j < cur_n; ++j) {
                                dst[j] = sme_f16_to_f32(bu16[static_cast<size_t>(nj + j) * ldb + (kb + kk)]);
                            }
                            for (int j = cur_n; j < tn; ++j) dst[j] = 0.0f;
                        }
                    } else {
                        for (int kk = 0; kk < kl; ++kk) {
                            float* dst = b_panel + kk * tn;
                            for (int j = 0; j < cur_n; ++j) {
                                dst[j] = sme_bf16_to_f32(bu16[static_cast<size_t>(nj + j) * ldb + (kb + kk)]);
                            }
                            for (int j = cur_n; j < tn; ++j) dst[j] = 0.0f;
                        }
                    }
                }

                for (int kk = 0; kk < kl; ++kk) {
                    const svfloat32_t a0 = svld1_f32(pm0, a_panel + kk * tm);
                    const svfloat32_t b0 = svld1_f32(pn0, b_panel + kk * tn);
                    svmopa_za32_f32_m(0, pm0, pn0, a0, b0);
                    if (n1 > 0) {
                        const svfloat32_t b1 = svld1_f32(pn1, b_panel + kk * tn + svl);
                        svmopa_za32_f32_m(1, pm0, pn1, a0, b1);
                        if (m1 > 0) {
                            const svfloat32_t a1 = svld1_f32(pm1, a_panel + kk * tm + svl);
                            svmopa_za32_f32_m(2, pm1, pn0, a1, b0);
                            svmopa_za32_f32_m(3, pm1, pn1, a1, b1);
                        }
                    } else if (m1 > 0) {
                        const svfloat32_t a1 = svld1_f32(pm1, a_panel + kk * tm + svl);
                        svmopa_za32_f32_m(2, pm1, pn0, a1, b0);
                    }
                }
            }

            // Store horizontal slices from ZA0..ZA3 (avoid non-streaming lambda).
            #define KIRI_SME_STORE_QUAD(TILE, ROW_OFF, ROWS, COL_OFF, COLS, PG) do { \
                for (int r = 0; r < (ROWS); ++r) { \
                    float* dst = c + static_cast<size_t>(mi + (ROW_OFF) + r) * ldc + (nj + (COL_OFF)); \
                    if (alpha == 1.0f && beta == 0.0f) { \
                        svst1_hor_za32((TILE), static_cast<uint32_t>(r), (PG), dst); \
                    } else { \
                        svst1_hor_za32((TILE), static_cast<uint32_t>(r), (PG), row_buf); \
                        if (beta == 0.0f) { \
                            for (int j = 0; j < (COLS); ++j) dst[j] = alpha * row_buf[j]; \
                        } else { \
                            for (int j = 0; j < (COLS); ++j) dst[j] = alpha * row_buf[j] + beta * dst[j]; \
                        } \
                    } \
                } \
            } while (0)
            KIRI_SME_STORE_QUAD(0, 0, m0, 0, n0, pn0);
            if (n1 > 0) KIRI_SME_STORE_QUAD(1, 0, m0, svl, n1, pn1);
            if (m1 > 0) KIRI_SME_STORE_QUAD(2, svl, m1, 0, n0, pn0);
            if (m1 > 0 && n1 > 0) KIRI_SME_STORE_QUAD(3, svl, m1, svl, n1, pn1);
            #undef KIRI_SME_STORE_QUAD
        }
    }
}

static bool try_gemm_sme_f32(
    bool trans_b, int m, int n, int k, const float* a, int lda,
    const void* b, int ldb, int b_dtype, float* c, int ldc, float alpha, float beta
) {
    if (!use_arm_sme || m < 8 || n < 8 || k < 8) return false;
#if KIRI_HAS_CBLAS
    // Prefer tuned BLAS-3 (e.g. Apple Accelerate SME/AMX) for FP32 matrices.
    // Keep our streaming SME kernel for F16/BF16 weights and BLAS-free builds.
    if (b_dtype == DT_F32) return false;
#endif
    if (b_dtype != DT_F32 && b_dtype != DT_F16 && b_dtype != DT_BF16) return false;
    static const int svl = sme_svl_f32();
    if (svl <= 0 || svl > kSmeMaxSvl) return false;
    const int tm = svl * 2;
    const int tiles_m = (m + tm - 1) / tm;
    auto run = [&](int t0, int t1) {
        const int mb = t0 * tm;
        const int me = (t1 * tm < m) ? (t1 * tm) : m;
        gemm_sme_slice_f32(trans_b, mb, me, n, k, a, lda, b, ldb, b_dtype, c, ldc, alpha, beta);
    };
    if (tiles_m >= 2 && static_cast<size_t>(m) * n * k >= 131072) {
        get_pool().parallel_for(tiles_m, 1, run);
    } else {
        run(0, tiles_m);
    }
    return true;
}
#endif
#endif

bool try_matmul_f32(
    bool trans_b, int m, int n, int k, const float* a, int lda,
    const void* b, int ldb, int b_dtype, float* c, int ldc, float alpha, float beta
) {
#if KIRI_HAVE_ARM_SME
    if (try_gemm_sme_f32(trans_b, m, n, k, a, lda, b, ldb, b_dtype, c, ldc, alpha, beta)) {
        return true;
    }
#endif
#if KIRI_AVX2 || KIRI_AUTO_AVX2
    if (!use_avx2 || m < 1 || n < 1 || k < 1) return false;
    if (!trans_b) {
        if (n % 32 == 0 && (m < 6 || b_dtype != DT_F32)) {
            auto run = [&](auto type) {
                constexpr int dt = decltype(type)::value;
                if (n % 64 == 0) matvec_nn_avx2<dt,64>(m, n, k, a, lda, b, ldb, c, ldc, alpha, beta);
                else matvec_nn_avx2<dt,32>(m, n, k, a, lda, b, ldb, c, ldc, alpha, beta);
            };
            if (b_dtype == DT_F32) run(std::integral_constant<int,DT_F32>{});
            else if (b_dtype == DT_BF16) run(std::integral_constant<int,DT_BF16>{});
#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
            else if (b_dtype == DT_F16) run(std::integral_constant<int,DT_F16>{});
#endif
            else return false;
            return true;
        }
        if (b_dtype != DT_F32 || (n % 8 && (n < 16 || beta != 0.f))) return false;
        gemm_nn_avx2(m, n, k, a, lda, static_cast<const float*>(b), ldb, c, ldc, alpha, beta);
        return true;
    }
    if ((k | ldb) % 8 || (b_dtype != DT_F32 && b_dtype != DT_F16 && b_dtype != DT_BF16)) return false;
#if !KIRI_AUTO_AVX2 && !defined(__F16C__) && !defined(_MSC_VER)
    if (b_dtype == DT_F16) return false;
#endif
    // Parallelize large projections by output columns. Attention already
    // parallelizes heads; nested work is run by the calling worker.
    auto compute = [&](int from, int to) {
        const auto* w = static_cast<const uint8_t*>(b) + size_t(from) * ldb * (b_dtype == DT_F32 ? 4 : 2);
        const int width = to - from;
        if (b_dtype == DT_F32)
            gemm_nt_rows_avx2<DT_F32>(m, width, k, a, lda, w, ldb, c + from, ldc, alpha, beta);
        else if (b_dtype == DT_BF16)
            gemm_nt_rows_avx2<DT_BF16>(m, width, k, a, lda, w, ldb, c + from, ldc, alpha, beta);
#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
        else
            gemm_nt_rows_avx2<DT_F16>(m, width, k, a, lda, w, ldb, c + from, ldc, alpha, beta);
#endif
    };
    if (n >= 32 && size_t(m) * n * k >= 65536) get_pool().parallel_for(n, 16, compute);
    else compute(0, n);
    return true;
#else
    (void)trans_b; (void)m; (void)n; (void)k; (void)a; (void)lda; (void)b;
    (void)ldb; (void)b_dtype; (void)c; (void)ldc; (void)alpha; (void)beta;
    return false;
#endif
}
#endif

#if KIRI_AVX2 || KIRI_AUTO_AVX2
template<int Scale>
KIRI_AVX_TARGET KIRI_INLINE __m128 load_gemv_scales4(const void* ptr, int ng, int group) {
#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
    if constexpr (Scale == DT_F16) {
        const auto* s = static_cast<const uint16_t*>(ptr) + group;
        const __m128i bits = _mm_setr_epi16(s[0], s[ng], s[2 * ng], s[3 * ng], 0, 0, 0, 0);
        return _mm_max_ps(_mm_set1_ps(KIRI_MIN_SCALE_F16), _mm_cvtph_ps(bits));
    }
#endif
    const auto* s = static_cast<const float*>(ptr) + group;
    const __m128 v = _mm_setr_ps(s[0], s[ng], s[2 * ng], s[3 * ng]);
    if constexpr (Scale == DT_F32) return _mm_max_ps(_mm_set1_ps(KIRI_MIN_SCALE_F32), v);
    return v;
}

// Process all groups of four output rows with one dispatch. Packed W4 shares
// even/odd inputs across rows; W8 uses the input in its original order.
template <bool W4, bool SYM, int Scale = KIRI_DT_NONE>
static KIRI_AVX_TARGET inline void quant_gemv_rows4_avx2(
    int row_bytes, int group_bytes, int n_g, const void* weights,
    const void* scales_in, const float* zp, const float* bias,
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
            if ((p & 63) == 0) {
                KIRI_PREFETCH(q + static_cast<size_t>(0) * row_bytes + p + 192);
                KIRI_PREFETCH(q + static_cast<size_t>(1) * row_bytes + p + 192);
                KIRI_PREFETCH(q + static_cast<size_t>(2) * row_bytes + p + 192);
                KIRI_PREFETCH(q + static_cast<size_t>(3) * row_bytes + p + 192);
            }
            __m256 xe = _mm256_loadu_ps(x + p);
            for (int r = 0; r < 4; ++r) {
                const uint8_t* src = q + static_cast<size_t>(r) * row_bytes + p;
                if constexpr (W4) {
                    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src));
                    const __m256i bytes = _mm256_cvtepu8_epi32(raw);
                    __m256i lo = _mm256_and_si256(bytes, _mm256_set1_epi32(15));
                    __m256i hi = _mm256_srli_epi32(bytes, 4);
                    if constexpr (SYM) {
                        lo = _mm256_sub_epi32(lo, _mm256_set1_epi32(8));
                        hi = _mm256_sub_epi32(hi, _mm256_set1_epi32(8));
                    }
                    v[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo), xe, v[r]);
                    v[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), _mm256_loadu_ps(x_odd + p), v[r]);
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
        const __m128 scales = load_gemv_scales4<Scale>(scales_in, n_g, gi);
        totals = _mm_fmadd_ps(sums, scales, totals);
    }
    _mm_storeu_ps(out, totals);
}

#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
#if defined(__x86_64__) && !defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__))
#define KIRI_GEMV_AVX512 1
// These intrinsics need AVX-512F only. The runtime check includes OS
// support for saving ZMM state and the caller already verified FMA/F16C.
static const bool use_avx512 = __builtin_cpu_supports("avx512f");

template<bool W4, int Scale>
__attribute__((target("avx512f,avx2,fma,f16c")))
static void quant_gemv_range_avx512(
    int from, int to, int row_bytes, int group_bytes, int ng, const uint8_t* w,
    const void* scales, const float* bias, const float* x, const float* x_odd, float* out
) {
    using S = std::conditional_t<Scale == DT_F16, uint16_t, float>;
    for (int r = from; r < to; ++r) {
        const size_t row = size_t(r) * 4;
        const auto* q = w + row * row_bytes;
        const auto* s = static_cast<const S*>(scales) + row * ng;
        __m128 totals = bias ? _mm_loadu_ps(bias + row) : _mm_setzero_ps();
        int p = 0;
        for (int gi = 0; gi < ng; ++gi) {
            const int end = p + kiri_min(group_bytes, row_bytes - p);
            __m512 v[4]{};
            for (; p < end; p += 16) {
                const __m512 xe = _mm512_loadu_ps(x + p);
                for (int j = 0; j < 4; ++j) {
                    const auto* src = q + size_t(j) * row_bytes + p;
                    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
                    if constexpr (W4) {
                        const __m512i u = _mm512_cvtepu8_epi32(a);
                        const __m512i z = _mm512_set1_epi32(8);
                        const __m512i lo = _mm512_sub_epi32(_mm512_and_si512(u, _mm512_set1_epi32(15)), z);
                        const __m512i hi = _mm512_sub_epi32(_mm512_srli_epi32(u, 4), z);
                        v[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lo), xe, v[j]);
                        v[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hi), _mm512_loadu_ps(x_odd + p), v[j]);
                    } else {
                        const __m512i u = _mm512_cvtepi8_epi32(a);
                        v[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(u), xe, v[j]);
                    }
                }
            }
            __m256 partial[4];
            for (int j = 0; j < 4; ++j) {
                const auto hi = _mm512_extractf64x4_pd(_mm512_castps_pd(v[j]), 1);
                partial[j] = _mm256_add_ps(_mm512_castps512_ps256(v[j]), _mm256_castpd_ps(hi));
            }
            totals = _mm_fmadd_ps(hsum_four_avx2(partial), load_gemv_scales4<Scale>(s, ng, gi), totals);
        }
        _mm_storeu_ps(out + row, totals);
    }
}
#else
#define KIRI_GEMV_AVX512 0
#endif

#if defined(__x86_64__) && !defined(_MSC_VER) && \
    ((defined(__GNUC__) && __GNUC__ >= 12 && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 19))
#define KIRI_VNNI_TARGET __attribute__((target("avxvnni,avx2,fma,f16c")))
#define KIRI_HAVE_VNNI 1
static const bool use_vnni512 = use_avx512 && __builtin_cpu_supports("avx512vnni");
static const bool use_vnni = use_vnni512 || (__builtin_cpu_supports("avxvnni") && !use_avx512);
// A cache line contains groups of 32, 64 or 128 nibbles. For shorter
// groups, keep separate scales for each 32-byte VNNI vector or each half.
static constexpr int kVnniLine = 64;
static constexpr int kVnniMaxGroups = 64;

// Use signed radix-256 digits for x and unsigned nibbles for weights.
// Precompute the zero-point correction once per group, then subtract
// it from the two radix-65536 partials before rounding to FP32.
struct VnniGroup {
    __m256i lo, hi;
    float scale;
};

KIRI_AVX_TARGET static inline __m256i pack_digits(__m256 v, __m256 gain) {
    // Bias before extracting digits so that re-centering each byte
    // independently also accounts for the carry into the next byte.
    const __m256i offset = _mm256_set1_epi8(-128);
    const auto raw = _mm256_cvtps_epi32(_mm256_mul_ps(v, gain));
    const auto digits = _mm256_xor_si256(_mm256_add_epi32(raw, offset), offset);
    const auto reorder = _mm_setr_epi8(0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15);
    return _mm256_shuffle_epi8(digits, _mm256_broadcastsi128_si256(reorder));
}

KIRI_AVX_TARGET static void prepare_vnni_plane(float* buf, __m256 gain, __m256i* z) {
    __m256i parts[4];
    for (int i = 0; i < 4; ++i) parts[i] = pack_digits(_mm256_loadu_ps(buf + i * 8), gain);
    const auto a = _mm256_unpacklo_epi32(parts[0], parts[1]);
    const auto b = _mm256_unpackhi_epi32(parts[0], parts[1]);
    const auto c = _mm256_unpacklo_epi32(parts[2], parts[3]);
    const auto d = _mm256_unpackhi_epi32(parts[2], parts[3]);
    const __m256i planes[4] = {_mm256_unpacklo_epi64(a,c), _mm256_unpackhi_epi64(a,c),
                               _mm256_unpacklo_epi64(b,d), _mm256_unpackhi_epi64(b,d)};
    for (int i = 0; i < 4; ++i) {
        const auto bytes = _mm256_permutevar8x32_epi32(planes[i], _mm256_setr_epi32(0,4,1,5,2,6,3,7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf) + i, bytes);
        // Also works on AVX512-VNNI CPUs without the VEX encoding.
        const auto pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(8), bytes);
        z[i] = _mm256_add_epi32(z[i], _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
    }
}

KIRI_AVX_TARGET static inline __m256i fold_vnni(__m256i low, __m256i high) {
    return _mm256_add_epi32(low, _mm256_slli_epi32(high, 8));
}

// Reuse the existing even/odd buffers. Scale by a power of two to keep
// the rounding error below 2^-30 of the largest activation in each group.
template<int gb, bool W4>
KIRI_AVX_TARGET static bool prepare_vnni(int ng, float* even, float* odd, VnniGroup* groups) {
    const auto mask = _mm256_set1_epi32(0x7fffffff);
    for (int g = 0; g < ng; ++g) {
        __m256i peak{}, smallest = mask;
        for (int i = g * gb; i < (g + 1) * gb; i += 8) {
            const auto x = _mm256_and_si256(mask, _mm256_castps_si256(_mm256_loadu_ps(even + i)));
            const auto y = _mm256_and_si256(mask, _mm256_castps_si256(_mm256_loadu_ps(odd + i)));
            peak = _mm256_max_epi32(peak, _mm256_max_epi32(x, y));
            // Unsigned wrap maps exactly zero to UINT_MAX.
            const auto one = _mm256_set1_epi32(1);
            const auto lo = _mm256_min_epu32(_mm256_sub_epi32(x, one), _mm256_sub_epi32(y, one));
            smallest = _mm256_min_epu32(smallest, lo);
        }
        // Compare bit patterns throughout so NaNs can't disappear in
        // a floating-point horizontal max. Avoid losing small terms in
        // high-dynamic-range inputs and keep the split buffers intact.
        auto v = _mm_max_epi32(_mm256_castsi256_si128(peak), _mm256_extracti128_si256(peak, 1));
        v = _mm_max_epi32(v, _mm_srli_si128(v, 8));
        v = _mm_max_epi32(v, _mm_srli_si128(v, 4));
        const int bits = _mm_cvtsi128_si32(v);
        const int e = bits >> 23;
        if (e > 190 || (bits && e < 67) || (e && _mm256_movemask_epi8(
                _mm256_cmpgt_epi32(_mm256_set1_epi32(((e - 19) << 23) - 1), smallest)))) return false;
        groups[g].scale = e ? _mm_cvtss_f32(_mm_castsi128_ps(_mm_cvtsi32_si128((e - 29) << 23))) : 1.f;
    }
    for (int g = 0; g < ng; ++g) {
        const auto gain = _mm256_set1_ps(1.f / groups[g].scale);
        __m256i z[4]{};
        for (int i = g * gb; i < (g + 1) * gb; i += 32) {
            prepare_vnni_plane(even + i, gain, z);
            prepare_vnni_plane(odd + i, gain, z);
        }
        if (gb == kVnniLine && use_vnni512) {
            // Interleave the halves of each plane for a 64-byte broadcast.
            for (auto* buf : {even, odd}) {
                auto* p = reinterpret_cast<__m256i*>(buf + g * gb);
                __m256i v[8];
                for (int i = 0; i < 8; ++i) v[i] = _mm256_loadu_si256(p + i);
                for (int i = 0; i < 4; ++i) {
                    _mm256_storeu_si256(p + 2*i, v[i]);
                    _mm256_storeu_si256(p + 2*i+1, v[i + 4]);
                }
            }
        }
        groups[g].lo = fold_vnni(z[0], z[1]);
        groups[g].hi = fold_vnni(z[2], z[3]);
        if constexpr (!W4) {
            // The byte sign flip biases each weight by 128 instead of 8.
            groups[g].lo = _mm256_slli_epi32(groups[g].lo, 4);
            groups[g].hi = _mm256_slli_epi32(groups[g].hi, 4);
        }
    }
    return true;
}

template<int Scale, class T>
KIRI_AVX_TARGET static inline float vnni_scale(T value) {
    if constexpr (Scale == DT_F16) return kiri_max(_cvtsh_ss(value), KIRI_MIN_SCALE_F16);
    else return kiri_max(value, KIRI_MIN_SCALE_F32);
}

// Convert each four-row result on its worker, without going through
// a second output vector or a serial pass over the vocabulary.
template<int Scale>
KIRI_AVX_TARGET static inline void store_gemv4(
    void* dst, size_t row, int dtype, __m128 v, std::atomic<bool>& overflow
) {
    if constexpr (Scale == DT_F32) {
        // VNNI applies the group scale before the final lane reduction.
        // Extreme FP32 scales can overflow lanes which would cancel out
        // in the ordinary group-first dot product. Retry that path.
        const auto exp = _mm_set1_epi32(0x7f800000);
        const auto bits = _mm_and_si128(_mm_castps_si128(v), exp);
        if (_mm_movemask_epi8(_mm_cmpeq_epi32(bits, exp)))
            overflow.store(true, std::memory_order_relaxed);
    }
    if (dtype == DT_F32) {
        _mm_storeu_ps(static_cast<float*>(dst) + row, v);
        return;
    }
    __m128i packed;
    if (dtype == DT_F16) packed = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    else {
        const auto u = _mm_castps_si128(v);
        const auto hi = _mm_srli_epi32(u, 16);
        const auto add = _mm_add_epi32(_mm_set1_epi32(0x7fff), _mm_and_si128(hi, _mm_set1_epi32(1)));
        const auto rounded = _mm_srli_epi32(_mm_add_epi32(u, add), 16);
        const auto bits = _mm_blendv_epi8(rounded, _mm_or_si128(hi, _mm_set1_epi32(0x40)),
                                          _mm_castps_si128(_mm_cmpunord_ps(v, v)));
        packed = _mm_packus_epi32(bits, bits);
    }
    _mm_storel_epi64(reinterpret_cast<__m128i*>(static_cast<uint16_t*>(dst) + row), packed);
}

template<int Scale, int Group, bool W4>
KIRI_VNNI_TARGET static void quant_vnni_range(int from, int to, int row_bytes, int ng,
        const uint8_t* weights, const void* scales,
        const float* xe, const float* xo, const VnniGroup* groups, void* out, int dtype, std::atomic<bool>& overflow) {
    using S = std::conditional_t<Scale == DT_F16, uint16_t, float>;
    constexpr int bytes = Group == 128 ? kVnniLine : 32;
    constexpr int factors = Group == 32 ? 2 : 1;
    const __m256i mask = _mm256_set1_epi8(15);
    for (int r = from; r < to; ++r) {
        const size_t row = size_t(r) * 4;
        const auto* w = weights + row * row_bytes;
        const auto* s = static_cast<const S*>(scales) + row * ng * factors;
        __m256 totals[4]{};
        for (int g = 0; g < ng; ++g) {
            for (int j = 0; j < 4; ++j) {
                if (r + 1 < to) {
                    const uint8_t* next = w + size_t(j + 4) * row_bytes + g * bytes * (W4 ? 1 : 2);
                    _mm_prefetch(reinterpret_cast<const char*>(next), _MM_HINT_T0);
                }
                __m256i v[4]{};
                for (int off = 0; off < bytes; off += 32) {
                    const int p = g * bytes + off;
                    const auto* ptr = w + size_t(j) * row_bytes + g * bytes * (W4 ? 1 : 2) + off;
                    const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
                    const auto sign = _mm256_set1_epi8(-128);
                    const auto lo = W4 ? _mm256_and_si256(q, mask) : _mm256_xor_si256(q, sign);
                    const auto hi = W4 ? _mm256_and_si256(_mm256_srli_epi16(q, 4), mask)
                        : _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + bytes)), sign);
                    for (int i = 0; i < 4; ++i) {
                        v[i] = _mm256_dpbusd_avx_epi32(v[i], lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xe + p) + i));
                        v[i] = _mm256_dpbusd_avx_epi32(v[i], hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xo + p) + i));
                    }
                }
                const auto lo = _mm256_sub_epi32(fold_vnni(v[0], v[1]), groups[g].lo);
                const auto hi = _mm256_sub_epi32(fold_vnni(v[2], v[3]), groups[g].hi);
                const auto dot = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), _mm256_set1_ps(65536.f), _mm256_cvtepi32_ps(lo));
                const auto* sc = s + (ng * j + g) * factors;
                auto gain = _mm256_set1_ps(vnni_scale<Scale>(sc[0]));
                if constexpr (factors == 2)
                    gain = _mm256_insertf128_ps(gain, _mm_set1_ps(vnni_scale<Scale>(sc[1])), 1);
                const auto scaled = _mm256_mul_ps(dot, _mm256_set1_ps(groups[g].scale));
                totals[j] = _mm256_fmadd_ps(scaled, gain, totals[j]);
            }
        }
        store_gemv4<Scale>(out, row, dtype, hsum_four_avx2(totals), overflow);
    }
}

// One ZMM vector covers all 128 nibbles in a group. Fold its two
// 32-byte halves before converting to retain the 256-bit reduction order.
template<int Scale, bool W4>
__attribute__((target("avx512f,avx512vnni,avx2,fma,f16c")))
static void quant_vnni_range512(int from, int to, int row_bytes, int ng,
        const uint8_t* weights, const void* scales,
        const float* xe, const float* xo, const VnniGroup* groups, void* out, int dtype, std::atomic<bool>& overflow) {
    using S = std::conditional_t<Scale == DT_F16, uint16_t, float>;
    const auto mask = _mm512_set1_epi32(0x0f0f0f0f);
    for (int r = from; r < to; ++r) {
        const size_t row = size_t(r) * 4;
        const auto* w = weights + row * row_bytes;
        const auto* s = static_cast<const S*>(scales) + row * ng;
        __m256 totals[4]{};
        for (int g = 0; g < ng; ++g) {
            const int p = g * kVnniLine;
            __m512i a[4], b[4];
            for (int i = 0; i < 4; ++i) {
                a[i] = _mm512_loadu_si512(xe + p + 16 * i);
                b[i] = _mm512_loadu_si512(xo + p + 16 * i);
            }
            for (int j = 0; j < 4; ++j) {
                const auto* ptr = w + size_t(j) * row_bytes + p * (W4 ? 1 : 2);
                const auto q = _mm512_loadu_si512(ptr);
                const auto sign = _mm512_set1_epi32(INT32_MIN + 0x808080);
                const auto low = W4 ? _mm512_and_si512(q, mask) : _mm512_xor_si512(q, sign);
                const auto high = W4 ? _mm512_and_si512(_mm512_srli_epi32(q, 4), mask)
                                     : _mm512_xor_si512(_mm512_loadu_si512(ptr + kVnniLine), sign);
                __m256i plane[4];
                for (int i = 0; i < 4; ++i) {
                    auto v = _mm512_dpbusd_epi32(_mm512_setzero_si512(), low, a[i]);
                    v = _mm512_dpbusd_epi32(v, high, b[i]);
                    plane[i] = _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
                }
                const auto lo = _mm256_sub_epi32(fold_vnni(plane[0], plane[1]), groups[g].lo);
                const auto hi = _mm256_sub_epi32(fold_vnni(plane[2], plane[3]), groups[g].hi);
                const auto dot = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), _mm256_set1_ps(65536.f), _mm256_cvtepi32_ps(lo));
                const float sc = vnni_scale<Scale>(s[ng * j + g]);
                const auto scaled = _mm256_mul_ps(dot, _mm256_set1_ps(groups[g].scale));
                totals[j] = _mm256_fmadd_ps(scaled, _mm256_set1_ps(sc), totals[j]);
            }
        }
        store_gemv4<Scale>(out, row, dtype, hsum_four_avx2(totals), overflow);
    }
}

template<bool W4>
static bool try_vnni(int k, int gs, const void* input, int dtype, int s_dtype, int count,
                     const int* widths, const LinearWeights* weights, uint8_t* const* outputs) {
    if (!use_vnni || !use_avx2 || (gs != 128 && (use_vnni512 || (gs != 64 && (!W4 || gs != 32)))) ||
        (s_dtype != DT_F16 && s_dtype != DT_F32)) return false;
    const int width = gs == 128 ? 128 : 64;
    const int ng = k / width;
    if (k % width || ng > kVnniMaxGroups) return false;
    int blocks = 0;
    for (int j = 0; j < count; ++j) {
        if (widths[j] % 4) return false;
        blocks += widths[j] / 4;
    }
    if (blocks < 32) return false;
    auto& sb = active_scratch();
    if (!W4 && bound_scratch && (sb.x_even.capacity() < size_t(k/2) || sb.x_odd.capacity() < size_t(k/2)))
        return false;
    float* xe = ensure_vec(sb.x_even, k / 2);
    float* xo = ensure_vec(sb.x_odd, k / 2);
    if (!xe || !xo) return false;
    const float* x = static_cast<const float*>(input);
    if (dtype != DT_F32) {
        if (dtype != DT_F16 && dtype != DT_BF16) return false;
        auto* tmp = ensure_vec(sb.x_f32, k);
        if (!tmp) return false;
        convert_to_f32(input, dtype, tmp, k);
        x = tmp;
    }
    if constexpr (W4) prepare_x_split_w4(x, 1, k, xe, xo);
    else {
        // Split whole groups into two contiguous byte vectors for W8.
        for (int g = 0; g < ng; ++g) {
            const int h = width / 2;
            std::memcpy(xe + g*h, x + g*width, h * sizeof(float));
            std::memcpy(xo + g*h, x + g*width + h, h * sizeof(float));
        }
    }
    const int row_bytes = W4 ? k/2 : k;
    VnniGroup groups[kVnniMaxGroups];
    if (!(width == 128 ? prepare_vnni<64,W4>(ng, xe, xo, groups)
                       : prepare_vnni<32,W4>(ng, xe, xo, groups))) return false;
    std::atomic<bool> overflow{false};
    // Keep several cache-line-aligned tiles available to each worker on
    // heterogeneous CPUs, even for a narrow output with a long dot product.
    get_pool().parallel_for(blocks, get_pool().num_threads() > 8 ? 4 : 16, [&](int first, int finish) {
        for (int j = 0; j < count && finish > 0; ++j) {
            const int length = widths[j] / 4;
            if (first < length) {
                const auto* w = weights[j].qweight;
                const auto* s = weights[j].scales;
                auto* y = outputs[j];
                const int last = kiri_min(length, finish);
                auto run = [&](auto scale_type) {
                    constexpr int dt = decltype(scale_type)::value;
                    if (use_vnni512) quant_vnni_range512<dt,W4>(first, last, row_bytes, ng, w, s, xe, xo, groups, y, dtype, overflow);
                    else if (gs == 128) quant_vnni_range<dt,128,W4>(first, last, row_bytes, ng, w, s, xe, xo, groups, y, dtype, overflow);
                    else if (gs == 64) quant_vnni_range<dt,64,W4>(first, last, row_bytes, ng, w, s, xe, xo, groups, y, dtype, overflow);
                    else if constexpr (W4) quant_vnni_range<dt,32,true>(first, last, row_bytes, ng, w, s, xe, xo, groups, y, dtype, overflow);
                };
                if (s_dtype == DT_F16) run(std::integral_constant<int,DT_F16>{});
                else run(std::integral_constant<int,DT_F32>{});
            }
            first = first > length ? first - length : 0;
            finish -= length;
        }
    });
    return !overflow.load(std::memory_order_relaxed);
}
#endif

// Convert scales in the worker that consumes them. In a GEMV each scale
// is used only once, so an intermediate FP32 array adds an extra write,
// read, and a single-threaded pass over the entire projection.
template<bool W4, int Scale>
static KIRI_AVX_TARGET void quant_gemv_range_avx2(
    int from, int to, int row_bytes, int group_bytes, int n_g,
    const uint8_t* w, const void* scales, const float* bias,
    const float* x, const float* x_odd, float* out
) {
#if KIRI_GEMV_AVX512
    if (use_avx512 && (row_bytes | group_bytes) % 16 == 0) {
        quant_gemv_range_avx512<W4,Scale>(from, to, row_bytes, group_bytes, n_g, w, scales, bias, x, x_odd, out);
        return;
    }
#endif
    using S = std::conditional_t<Scale == DT_F16, uint16_t, float>;
    for (int r = from; r < to; ++r) {
        const size_t row = static_cast<size_t>(r) * 4;
        quant_gemv_rows4_avx2<W4,true,Scale>(
            row_bytes, group_bytes, n_g, w + row * row_bytes,
            static_cast<const S*>(scales) + row * n_g, nullptr, bias ? bias + row : nullptr,
            x, x_odd, nullptr, out + row);
    }
}

template<bool W4>
static bool quant_gemv_inline_avx2(
    ThreadPool& pool, int n, int k, int gs, int ng, const void* weights,
    const void* scales, int s_dtype, const void* bias, int b_dtype, const float* x,
    const float* x_odd, float* out
) {
    constexpr int pack = W4 ? 2 : 1;
    if (!gemv_inline_params(W4, n, k, gs, s_dtype, bias ? b_dtype : DT_NONE)) return false;
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* b = static_cast<const float*>(bias);
    auto run = [&](int begin, int end) {
        if (s_dtype == DT_F16)
            quant_gemv_range_avx2<W4,DT_F16>(begin, end, k / pack, gs / pack, ng, w, scales, b, x, x_odd, out);
        else
            quant_gemv_range_avx2<W4,DT_F32>(begin, end, k / pack, gs / pack, ng, w, scales, b, x, x_odd, out);
    };
    pool.parallel_for(n / 4, 16, run);
    return true;
}
#endif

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
    for (; p + 16 <= pe; p += 16) {
        w4_dot32_wasm<SYM>(row_p + p, x_even + p, x_odd + p, acc0, acc1);
    }
    if (p + 8 <= pe) {
        w4_dot16_wasm<SYM>(row_p + p, x_even + p, x_odd + p, acc0, acc1);
        p += 8;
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
#elif KIRI_WASM_SIMD128
    const size_t row = static_cast<size_t>(n0);
    if (((K | g) & 31) == 0) {
        quant_gemv_rows4_wasm<true, SYM, true>(
            K, g, n_g, qp + row * K_packed, sc + row * n_g,
            SYM ? nullptr : zp + row * n_g, bias ? bias + n0 : nullptr, x_even, x_odd, x_gsum, out + n0);
    } else {
        quant_gemv_rows4_wasm<true, SYM, false>(
            K, g, n_g, qp + row * K_packed, sc + row * n_g,
            SYM ? nullptr : zp + row * n_g, bias ? bias + n0 : nullptr, x_even, x_odd, x_gsum, out + n0);
    }
    return;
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
#elif KIRI_WASM_SIMD128
    const size_t row = static_cast<size_t>(n0);
    if (((K | g) & 7) == 0) {
        quant_gemv_rows4_wasm<false, SYM, true>(
            K, g, n_g, qw + row * K, sc + row * n_g,
            SYM ? nullptr : zp + row * n_g, bias ? bias + n0 : nullptr, x_row, nullptr, x_gsum, out + n0);
    } else {
        quant_gemv_rows4_wasm<false, SYM, false>(
            K, g, n_g, qw + row * K, sc + row * n_g,
            SYM ? nullptr : zp + row * n_g, bias ? bias + n0 : nullptr, x_row, nullptr, x_gsum, out + n0);
    }
    return;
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

// A K3 block is 12 bits. Always start at the requested nibble: the
// first pair in an odd-sized scale group may begin halfway through a byte.
KIRI_INLINE const int8_t* e8_k3_block_ptr(const uint8_t* row, int b, const int8_t* lut) {
    const uint8_t* p = row + ((3 * b) >> 1);
    const uint32_t window = uint32_t(p[0]) | (uint32_t(p[1]) << 8);
    const uint32_t code = (window >> ((b & 1) * 4)) & 0xfffu;
    return lut + 8 * code;
}

template <int Level>
KIRI_INLINE int32_t e8_long_code(const uint8_t* row, int b) {
    const uint8_t* p = row + ((Level * b) >> 1);
    const uint32_t bits = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
    if constexpr (Level == 5) return int32_t((bits >> ((b & 1) * 4)) & 0xfffffu);
    return int32_t(bits);
}

// Decode a single block b in row ptr into int8_t u4[8] (used for tail & k=5,6)
template <int K_LVL>
KIRI_INLINE const int8_t* e8_decode_block_ptr(
    const uint8_t* row, int b, int B, const int8_t* lut, int8_t tmp[8]
) {
    if constexpr (K_LVL == 3) {
        return e8_k3_block_ptr(row, b, lut);
    } else if constexpr (K_LVL == 4) {
        const uint8_t* p = row + (b << 1);
        uint32_t code = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
        return lut + (code << 3);
    } else {
        const int32_t code = e8_long_code<K_LVL>(row, b);
        if constexpr (K_LVL == 5) kiri::quant::decode_e8_k5_i8(code, tmp);
        else kiri::quant::decode_e8_k6_i8(code, tmp);
        return tmp;
    }
    (void)B;
}

KIRI_INLINE float e8_dot_block_tail(const int8_t* u4, const float* x_blk, int active_dim) {
    float s = 0.0f;
    for (int i = 0; i < active_dim; ++i) s += static_cast<float>(u4[i]) * x_blk[i];
    return s;
}

#if (KIRI_AVX2 || KIRI_AUTO_AVX2) && (defined(__GNUC__) || defined(__clang__))
#define KIRI_E8_BATCH8 1
// Decode eight independent blocks in parallel. Each vector lane evaluates
// the same CVP as the scalar tail, without horizontal reductions.
template <int Level>
static KIRI_AVX_TARGET inline void e8_decode8_avx2(const uint8_t* row, int b, int count, int8_t* packed) {
    using I32x8 = int32_t __attribute__((vector_size(32)));
    I32x8 codes{}, u[8];
    if (count == 8) {
        for (int i = 0; i < 8; ++i) codes[i] = e8_long_code<Level>(row, b + i);
    } else {
        // Unused lanes are ignored. Never read beyond the final packed block.
        for (int i = 0; i < count; ++i) codes[i] = e8_long_code<Level>(row, b + i);
    }
    if constexpr (Level == 5) kiri::quant::decode_e8_k5_i8(codes, u);
    else kiri::quant::decode_e8_k6_i8(codes, u);

    // Narrow and transpose the coordinate vectors to eight consecutive blocks.
    const __m256i perm = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
                                          0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    __m256i coords[8], pairs[4];
    kiri_memcpy(coords, u, sizeof(coords));
    for (int i = 0; i < 4; ++i) pairs[i] = _mm256_packs_epi32(coords[2*i], coords[2*i + 1]);
    const __m256i lo = _mm256_shuffle_epi8(_mm256_packs_epi16(pairs[0], pairs[1]), perm);
    const __m256i hi = _mm256_shuffle_epi8(_mm256_packs_epi16(pairs[2], pairs[3]), perm);
    const __m256i b01 = _mm256_unpacklo_epi32(lo, hi);
    const __m256i b23 = _mm256_unpackhi_epi32(lo, hi);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(packed), _mm256_permute2x128_si256(b01, b23, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(packed + 32), _mm256_permute2x128_si256(b01, b23, 0x31));
}

template <int Level, bool Scale>
static KIRI_AVX_TARGET inline void e8_unpack_avx2(const uint8_t* row, int b0, int end, float* dst, float sc) {
    for (int b = b0; b < end; b += 8) {
        alignas(32) int8_t packed[64];
        const int count = kiri_min(end - b, 8);
        e8_decode8_avx2<Level>(row, b, count, packed);
        for (int j = 0; j < count; ++j) {
            __m256 v = load_i8x8_to_m256(packed + j * 8);
            if constexpr (Scale) v = _mm256_mul_ps(v, _mm256_set1_ps(sc));
            _mm256_storeu_ps(dst + (b - b0 + j) * 8, v);
        }
    }
}
#else
#define KIRI_E8_BATCH8 0
#endif

#if KIRI_AVX2 || KIRI_AUTO_AVX2
template <int K_LVL>
static KIRI_AVX_TARGET inline void e8_dot_avx2(
    const uint8_t* row, const int8_t* lut, const float* x_row, int b0, int fb1, int B, float& a
) {
    __m256 acc0 = _mm256_setzero_ps();
#if KIRI_E8_BATCH8
    if constexpr (K_LVL >= 5) {
        for (int b = b0; b < fb1; b += 8) {
            alignas(32) int8_t packed[64];
            const int count = kiri_min(fb1 - b, 8);
            e8_decode8_avx2<K_LVL>(row, b, count, packed);
            for (int j = 0; j < count; ++j) {
                acc0 = _mm256_fmadd_ps(load_i8x8_to_m256(packed + j * 8),
                                       _mm256_loadu_ps(x_row + (b + j) * 8), acc0);
            }
        }
    } else
#endif
    {
        for (int b = b0; b < fb1; ++b) {
            int8_t tmp[8];
            const int8_t* u4 = e8_decode_block_ptr<K_LVL>(row, b, B, lut, tmp);
            acc0 = _mm256_fmadd_ps(load_i8x8_to_m256(u4), _mm256_loadu_ps(x_row + b * 8), acc0);
        }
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
                KIRI_PREFETCH(row + ((3 * b) >> 1) + 96);
                float32x4_t w0, w1, w2, w3;
                load_i8x8_to_f32x4x2(e8_k3_block_ptr(row, b, lut), w0, w1);
                load_i8x8_to_f32x4x2(e8_k3_block_ptr(row, b + 1, lut), w2, w3);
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
#if KIRI_E8_BATCH8
    if constexpr (K_LVL >= 5) {
        e8_dot_avx2<K_LVL>(r0, lut, x_row, b0, fb1, B, a0);
        e8_dot_avx2<K_LVL>(r1, lut, x_row, b0, fb1, B, a1);
        e8_dot_avx2<K_LVL>(r2, lut, x_row, b0, fb1, B, a2);
        e8_dot_avx2<K_LVL>(r3, lut, x_row, b0, fb1, B, a3);
        return;
    }
#endif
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

#if KIRI_WASM_SIMD128
// Four independent 20/24-bit codes share the integer CVP arithmetic.
template <int Level, bool AcrossRows>
static void e8_decode4_wasm(const uint8_t* row, int b, int stride, v128_t values[8]) {
    using I32x4 = int32_t __attribute__((vector_size(16)));
    I32x4 code, weights[8];
    for (int i = 0; i < 4; ++i) {
        code[i] = AcrossRows ? e8_long_code<Level>(row + i * stride, b)
                             : e8_long_code<Level>(row, b + i);
    }
    if constexpr (Level == 5) kiri::quant::decode_e8_k5_i8(code, weights);
    else kiri::quant::decode_e8_k6_i8(code, weights);
    for (int i = 0; i < 8; ++i) values[i] = wasm_f32x4_convert_i32x4(weights[i]);
}

template <int Level, bool AcrossRows>
KIRI_INLINE void e8_transpose4_wasm(const uint8_t* row, int b, int stride, v128_t w[8]) {
    e8_decode4_wasm<Level, AcrossRows>(row, b, stride, w);
    kiri::wasm_simd::transpose4(w[0], w[1], w[2], w[3]);
    kiri::wasm_simd::transpose4(w[4], w[5], w[6], w[7]);
}

template <int Level, class Table>
KIRI_INLINE v128_t e8_dot4_wasm(const uint8_t* rows, int row_bytes, int B, const Table* lut,
                                const float* x, int b0, int b1) {
    if constexpr (Level >= 5) {
        // Accumulate each coordinate across blocks before the (0+2)+(1+3)
        // reduction. Only the orientation of the SIMD lanes changes.
        v128_t sums[8] = {};
        for (int b = b0; b < b1; ++b) {
            v128_t w[8];
            e8_decode4_wasm<Level, true>(rows, b, row_bytes, w);
            for (int i = 0; i < 8; ++i) {
                const v128_t xi = wasm_v128_load32_splat(x + 8 * b + i);
                sums[i] = wasm_f32x4_add(sums[i], wasm_f32x4_mul(xi, w[i]));
            }
        }
        for (int i = 0; i < 4; ++i) sums[i] = wasm_f32x4_add(sums[i], sums[i + 4]);
        return wasm_f32x4_add(wasm_f32x4_add(sums[0], sums[2]), wasm_f32x4_add(sums[1], sums[3]));
    }
    v128_t lo[4] = {}, hi[4] = {};
    for (int b = b0; b < b1; ++b) {
        const v128_t x0 = wasm_v128_load(x + 8*b);
        const v128_t x1 = wasm_v128_load(x + 8*b + 4);
        for (int r = 0; r < 4; ++r) {
            const uint8_t* row = rows + static_cast<size_t>(r) * row_bytes;
            v128_t w0, w1;
            if constexpr (Level == 2) {
                const float* w = lut + 8*row[b];
                w0 = wasm_v128_load(w);
                w1 = wasm_v128_load(w + 4);
            } else {
                int8_t tmp[8];
                const int8_t* w = e8_decode_block_ptr<Level>(row, b, B, lut, tmp);
                load_i8x8_to_f32x4x2_wasm(w, w0, w1);
            }
            lo[r] = wasm_f32x4_add(lo[r], wasm_f32x4_mul(w0, x0));
            hi[r] = wasm_f32x4_add(hi[r], wasm_f32x4_mul(w1, x1));
        }
    }
    return kiri::wasm_simd::hsum_four(wasm_f32x4_add(lo[0], hi[0]), wasm_f32x4_add(lo[1], hi[1]),
                                       wasm_f32x4_add(lo[2], hi[2]), wasm_f32x4_add(lo[3], hi[3]));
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
                int off = (3 * b) >> 1;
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
                    float32x4_t w0, w1, w2, w3; \
                    load_i8x8_to_f32x4x2(e8_k3_block_ptr(RR, b, lut), w0, w1); \
                    load_i8x8_to_f32x4x2(e8_k3_block_ptr(RR, b + 1, lut), w2, w3); \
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
        const v128_t dot = e8_dot4_wasm<K_LVL>(r0, row_bytes, B, lut, x_row, b0, fb1);
        a0 = wasm_f32x4_extract_lane(dot, 0);
        a1 = wasm_f32x4_extract_lane(dot, 1);
        a2 = wasm_f32x4_extract_lane(dot, 2);
        a3 = wasm_f32x4_extract_lane(dot, 3);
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
        // Two input rows share the same four weight vectors. Eight
        // independent accumulators hide FMA latency without spills.
        int mr = 0;
        for (; mr + 1 < mb; mr += 2) {
            const float* xr = x_f32 + static_cast<size_t>(m0 + mr) * K + c0;
            __m256 a[4]{}, b[4]{};
            for (int j = 0; j < len; j += 8) {
                const __m256 x0 = _mm256_loadu_ps(xr + j);
                const __m256 x1 = _mm256_loadu_ps(xr + K + j);
                for (int r = 0; r < 4; ++r) {
                    const __m256 w = _mm256_loadu_ps(w_tile[r] + j);
                    a[r] = _mm256_fmadd_ps(w, x0, a[r]);
                    b[r] = _mm256_fmadd_ps(w, x1, b[r]);
                }
            }
            _mm_storeu_ps(acc[mr], _mm_add_ps(_mm_loadu_ps(acc[mr]), hsum_four_avx2(a)));
            _mm_storeu_ps(acc[mr+1], _mm_add_ps(_mm_loadu_ps(acc[mr+1]), hsum_four_avx2(b)));
        }
        if (mr < mb) {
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

#if KIRI_WASM_SIMD128
// All quantizers share this loop, including every E8 level.
template <class Update>
static void panel_dot_2x4_wasm(
    const float w[4][128], const float* x, int mb, int K, int len, Update update
) {
    const float* rows[4] = {w[0], w[1], w[2], w[3]};
    const int full = len & ~3;
    for (int mr = 0; mr < mb; mr += 2) {
        const float* x0 = x + static_cast<size_t>(mr) * K;
        const float* x1 = mr + 1 < mb ? x0 + K : x0;
        v128_t s0, s1;
        kiri::wasm_simd::dot_2x4<false>(x0, x1, rows, full, s0, s1);
        for (int j = full; j < len; ++j) {
            const v128_t q = wasm_f32x4_make(w[0][j], w[1][j], w[2][j], w[3][j]);
            s0 = wasm_f32x4_add(s0, wasm_f32x4_mul(q, wasm_v128_load32_splat(x0 + j)));
            s1 = wasm_f32x4_add(s1, wasm_f32x4_mul(q, wasm_v128_load32_splat(x1 + j)));
        }
        update(mr, s0);
        if (mr + 1 < mb) update(mr + 1, s1);
    }
}

// Single-tile groups never need a separate 32x4 accumulator or a second
// unpack for M > 32. Keep all four outputs in SIMD through the scale/add.
// One out-of-line loop serves all E8 levels and both linear quantizers.
template <bool Sym>
static __attribute__((noinline)) void panel_group_wasm(
    const float w[4][128], const float* x, int M, int K, int c0, int len,
    const float* sc, const float* zp, const float* sums, int n_g, int gi,
    float* out, int N, int n0, float factor = 1.0f
) {
    auto load_column = [=](const float* base) {
        const float* p = base + static_cast<size_t>(n0) * n_g + gi;
        return wasm_f32x4_make(p[0], p[n_g], p[2*n_g], p[3*n_g]);
    };
    const v128_t scale = wasm_f32x4_mul(load_column(sc), wasm_f32x4_splat(factor));
    const v128_t zero = Sym ? wasm_f32x4_splat(0.0f) : load_column(zp);
    panel_dot_2x4_wasm(w, x + c0, M, K, len, [&](int row, v128_t value) {
        if constexpr (!Sym) {
            const v128_t xsum = wasm_v128_load32_splat(sums + static_cast<size_t>(row) * n_g + gi);
            value = wasm_f32x4_sub(value, wasm_f32x4_mul(zero, xsum));
        }
        float* dst = out + static_cast<size_t>(row) * N + n0;
        wasm_v128_store(dst, wasm_f32x4_add(wasm_v128_load(dst), wasm_f32x4_mul(scale, value)));
    });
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
    if (nb == 4) {
        panel_dot_2x4_wasm(w_tile, x_f32 + static_cast<size_t>(m0) * K + c0, mb, K, len,
                           [&](int mr, v128_t value) {
            wasm_v128_store(acc[mr], wasm_f32x4_add(wasm_v128_load(acc[mr]), value));
        });
        return;
    }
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
#elif KIRI_WASM_SIMD128
    if ((first & 1) && count > 0) {
        dst[t++] = static_cast<float>((src[first >> 1] >> 4) - (SYM ? 8 : 0));
    }
    for (; t + 16 <= count; t += 16) {
        v128_t raw = wasm_v128_load64_zero(src + (first + t) / 2);
        v128_t high = wasm_u16x8_shr(raw, 4);
        v128_t q = wasm_i8x16_shuffle(raw, high, 0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23);
        q = wasm_v128_and(q, wasm_i8x16_splat(15));
        if constexpr (SYM) q = wasm_i8x16_sub(q, wasm_i8x16_splat(8));
        store_i16x8_as_f32_wasm(dst + t, wasm_i16x8_extend_low_i8x16(q));
        store_i16x8_as_f32_wasm(dst + t + 8, wasm_i16x8_extend_high_i8x16(q));
    }
#endif
    for (; t < count; ++t) {
        int j = first + t;
        uint8_t b = src[j >> 1];
        int q = (j & 1) ? b >> 4 : b & 15;
        dst[t] = static_cast<float>(SYM ? q - 8 : q);
    }
}


#if KIRI_AVX2 || KIRI_AUTO_AVX2
// Pack sixteen output channels into an L1 panel. Transpose groups of
// eight bytes before expanding the nibbles, so each reduction step can
// update two complete AVX vectors without any horizontal reductions.
template<bool W4, int Level>
static KIRI_AVX_TARGET inline void pack_panel_avx2(
    const uint8_t* w, int stride, int group, float panel[][16], const int8_t* lut) {
    static_assert(Level == 0 || (!W4 && (Level == 3 || Level == 4)));
    constexpr int pack = W4 ? 2 : 1;
    for (int col = 0; col < group; col += 8 * pack) {
        for (int r = 0; r < 16; r += 8) {
            __m128i a[4];
            for (int i = 0; i < 4; ++i) {
                const auto* p = w + size_t(r + 2*i) * stride;
                const uint8_t *lo, *hi;
                if constexpr (Level) {
                    // A codebook entry is already a vector of eight signed bytes.
                    int8_t tmp[8];
                    lo = reinterpret_cast<const uint8_t*>(e8_decode_block_ptr<Level>(p, col / 8, group / 8, lut, tmp));
                    hi = reinterpret_cast<const uint8_t*>(e8_decode_block_ptr<Level>(p + stride, col / 8, group / 8, lut, tmp));
                } else {
                    lo = p + col / pack;
                    hi = lo + stride;
                }
                a[i] = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(lo)),
                                         _mm_loadl_epi64(reinterpret_cast<const __m128i*>(hi)));
            }
            const auto b0 = _mm_unpacklo_epi16(a[0], a[1]), b1 = _mm_unpackhi_epi16(a[0], a[1]);
            const auto b2 = _mm_unpacklo_epi16(a[2], a[3]), b3 = _mm_unpackhi_epi16(a[2], a[3]);
            const __m128i t[4] = {_mm_unpacklo_epi32(b0,b2), _mm_unpackhi_epi32(b0,b2),
                                   _mm_unpacklo_epi32(b1,b3), _mm_unpackhi_epi32(b1,b3)};
            for (int i = 0; i < 8; ++i) {
                const auto q = i % 2 ? _mm_srli_si128(t[i/2], 8) : t[i/2];
                if constexpr (W4) {
                    const auto mask = _mm_set1_epi8(15), bias = _mm_set1_epi8(8);
                    const auto l = _mm_sub_epi8(_mm_and_si128(q, mask), bias);
                    const auto h = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask), bias);
                    _mm256_store_ps(panel[col + i*2] + r, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(l)));
                    _mm256_store_ps(panel[col + i*2 + 1] + r, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(h)));
                } else {
                    _mm256_store_ps(panel[col + i] + r, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)));
                }
            }
        }
    }
}

template<int Rows>
static KIRI_AVX_TARGET inline void panel_rows_avx2(
    const float panel[][16], const float* x, int k, int group,
    const float* scales, const float* bias, bool first, float* output, int n) {
    __m256 acc[Rows][2]{};
    outer16_avx2(x, k, &panel[0][0], 16, group, acc);
    for (int i = 0; i < Rows; ++i) {
        for (int p = 0; p < 2; ++p) {
            auto* y = output + size_t(i) * n + p * 8;
            const auto init = first ? (bias ? _mm256_loadu_ps(bias + p * 8) : _mm256_setzero_ps()) : _mm256_loadu_ps(y);
            _mm256_storeu_ps(y, _mm256_fmadd_ps(acc[i][p], _mm256_load_ps(scales + p * 8), init));
        }
    }
}

template<bool W4, int Level = 0>
static KIRI_AVX_TARGET void quant_panel_avx2(int m, int n, int k, int group, const float* x,
        const uint8_t* w, const float* scales, const float* bias, float* out, const int8_t* lut = nullptr) {
    // Number of bytes per 16 weights. All scale groups are complete.
    constexpr int bytes = Level ? Level : W4 ? 8 : 16;
    constexpr float factor = Level ? .25f : 1.f;
    constexpr int rows = 6;
    alignas(64) float panel[128][16], s[16];
    const int ng = k / group;
    for (int g = 0; g < ng; ++g) {
        pack_panel_avx2<W4, Level>(w + g * (group / 16 * bytes), k / 16 * bytes, group, panel, lut);
        for (int i = 0; i < 16; ++i) s[i] = factor * scales[size_t(i) * ng + g];
        int i = 0;
        for (; i <= m - rows; i += rows)
            panel_rows_avx2<rows>(panel, x + size_t(i) * k + g * group, k, group, s, bias, !g, out + size_t(i) * n, n);
        for (; i < m; ++i)
            panel_rows_avx2<1>(panel, x + size_t(i) * k + g * group, k, group, s, bias, !g, out + size_t(i) * n, n);
    }
}
#endif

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

        if (g_len <= 128 && (M <= 32 || (KIRI_WASM_SIMD128 && nb == 4))) {
            // Fast path: whole group fits in 2KB L1 w_tile, single scale mul per (m, nr)
            for (int nr = 0; nr < nb; ++nr) {
                const uint8_t* rp = qp + static_cast<size_t>(n0 + nr) * K_packed;
                unpack_w4_tile<SYM>(rp, w_tile[nr], c0, g_len);
            }
#if KIRI_WASM_SIMD128
            if (nb == 4) {
                panel_group_wasm<SYM>(w_tile, x_f32, M, K, c0, g_len, sc, zp, x_gsum, n_g, gi, out, N, n0);
                continue;
            }
#endif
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
        if (g_len <= 128 && (M <= 32 || (KIRI_WASM_SIMD128 && nb == 4))) {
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
#elif KIRI_WASM_SIMD128
                for (; t + 8 <= g_len; t += 8) {
                    store_i16x8_as_f32_wasm(w_tile[nr] + t, wasm_i16x8_load8x8(rp + t));
                }
#endif
                for (; t < g_len; ++t) w_tile[nr][t] = static_cast<float>(rp[t]);
            }
#if KIRI_WASM_SIMD128
            if (nb == 4) {
                panel_group_wasm<SYM>(w_tile, x_f32, M, K, c0, g_len, sc, zp, x_gsum, n_g, gi, out, N, n0);
                continue;
            }
#endif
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
#elif KIRI_WASM_SIMD128
                        for (; t + 8 <= len; t += 8) {
                            store_i16x8_as_f32_wasm(w_tile[nr] + t, wasm_i16x8_load8x8(rp + t));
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

template <int K_LVL>
KIRI_INLINE void e8_unpack_blocks(
    const uint8_t* row, int bc0, int bc1, int B, const int8_t* lut, float* dest
) {
#if KIRI_E8_BATCH8
    if constexpr (K_LVL >= 5) {
        if (use_avx2) {
            e8_unpack_avx2<K_LVL, false>(row, bc0, bc1, dest, 1.0f);
            return;
        }
    }
#endif
    auto store_block = [&](int b, const int8_t* u4) {
        float* dst = dest + (b - bc0) * 8;
#if KIRI_NEON
        float32x4_t w0, w1;
        load_i8x8_to_f32x4x2(u4, w0, w1);
        vst1q_f32(dst, w0);
        vst1q_f32(dst + 4, w1);
#elif KIRI_WASM_SIMD128
        store_i16x8_as_f32_wasm(dst, wasm_i16x8_load8x8(u4));
#else
        for (int i = 0; i < 8; ++i) dst[i] = static_cast<float>(u4[i]);
#endif
    };
    int b = bc0;
    if constexpr (K_LVL == 3) {
        // Byte-aligned pairs occupy exactly three bytes.
        if ((b & 1) == 0) {
            for (; b + 1 < bc1; b += 2) {
                const uint8_t* p = row + (b / 2) * 3;
                store_block(b, e8_k3_block_ptr(p, 0, lut));
                store_block(b + 1, e8_k3_block_ptr(p, 1, lut));
            }
        }
    }
    for (; b < bc1; ++b) {
        int8_t tmp[8];
        store_block(b, e8_decode_block_ptr<K_LVL>(row, b, B, lut, tmp));
    }
}

// A partial last block still has a full code and eight lookup values.
// Only the subsequent dot needs the exact number of active columns.
template <int K_LVL, class Table, int Width>
KIRI_INLINE void unpack_e8_tile(const uint8_t* codes, int row_bytes, int nb, int bc0, int bc1,
                                int B, const Table* lut, float w_tile[][Width]) {
#if KIRI_WASM_SIMD128
    if constexpr (K_LVL >= 5) {
        if (nb == 4) {
            for (int b = bc0; b < bc1; ++b) {
                v128_t w[8];
                e8_transpose4_wasm<K_LVL, true>(codes, b, row_bytes, w);
                for (int r = 0; r < 4; ++r) {
                    float* dst = w_tile[r] + (b - bc0) * 8;
                    wasm_v128_store(dst, w[r]);
                    wasm_v128_store(dst + 4, w[r + 4]);
                }
            }
            return;
        }
    }
#endif
    for (int nr = 0; nr < nb; ++nr) {
        const uint8_t* row = codes + static_cast<size_t>(nr) * row_bytes;
        if constexpr (K_LVL == 2) {
            for (int b = bc0; b < bc1; ++b) {
                const float* w = lut + 8 * row[b];
                kiri_memcpy(w_tile[nr] + (b - bc0) * 8, w, 8 * sizeof(float));
            }
        } else {
            e8_unpack_blocks<K_LVL>(row, bc0, bc1, B, lut, w_tile[nr]);
        }
    }
}

// Decode each weight panel once for all batch rows. K2 uses a float table,
// higher levels use integer coordinates in units of one quarter.
template <int K_LVL, typename Table>
static void e8_gemm_tile_n4(
    int M, int n0, int nb, int K, int B, int row_bytes, int g_blk, int n_g,
    const uint8_t* KIRI_RESTRICT codes,
    const float* KIRI_RESTRICT sc,
    const float* KIRI_RESTRICT bias,
    const Table* KIRI_RESTRICT lut,
    const float* KIRI_RESTRICT x_f32,
    float* KIRI_RESTRICT out, int N
) {
    for (int m = 0; m < M; ++m) {
        float* o = out + static_cast<size_t>(m) * N + n0;
        for (int nr = 0; nr < nb; ++nr) o[nr] = bias ? bias[n0 + nr] : 0.0f;
    }

    constexpr float factor = K_LVL == 2 ? 1.0f : 0.25f;
    alignas(64) float w_tile[4][128];
    for (int gi = 0; gi < n_g; ++gi) {
        int b0 = gi * g_blk;
        int b1 = kiri_min(B, b0 + g_blk);
        auto unpack_tile = [&](int bc0, int bc1) {
            unpack_e8_tile<K_LVL>(codes + static_cast<size_t>(n0) * row_bytes, row_bytes, nb,
                                  bc0, bc1, B, lut, w_tile);
        };
#if KIRI_WASM_SIMD128
        if (nb == 4 && b1 - b0 <= 16) {
            const int len = kiri_min(K, b1 * 8) - b0 * 8;
            unpack_tile(b0, b1);
            panel_group_wasm<true>(w_tile, x_f32, M, K, b0 * 8, len, sc, nullptr, nullptr,
                                   n_g, gi, out, N, n0, factor);
            continue;
        }
#endif
        for (int m0 = 0; m0 < M; m0 += 32) {
            int mb = kiri_min(32, M - m0);
            float acc[32][4] = {};
            for (int bc0 = b0; bc0 < b1; bc0 += 16) {
                int bc1 = kiri_min(b1, bc0 + 16);
                int kc0 = bc0 * 8;
                int kc1 = kiri_min(K, bc1 * 8);
                int len = kc1 - kc0;
                unpack_tile(bc0, bc1);
                panel_dot_accum(w_tile, nb, len, x_f32, m0, mb, K, kc0, acc);
            }
            for (int nr = 0; nr < nb; ++nr) {
                float s = factor * sc[static_cast<size_t>(n0 + nr) * n_g + gi];
                for (int mr = 0; mr < mb; ++mr) {
                    out[static_cast<size_t>(m0 + mr) * N + n0 + nr] += s * acc[mr][nr];
                }
            }
        }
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
        const v128_t dot = e8_dot4_wasm<2>(r0, row_bytes, B, lut_f32, x_row, b0, fb1);
        a0 = wasm_f32x4_extract_lane(dot, 0);
        a1 = wasm_f32x4_extract_lane(dot, 1);
        a2 = wasm_f32x4_extract_lane(dot, 2);
        a3 = wasm_f32x4_extract_lane(dot, 3);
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

// Quantized GEMM uses four output columns per tile. On SIMD128 keep
// the input rows and the strided output stores in a bounded cache window.
template <typename F>
KIRI_INLINE void for_each_quant_tile(int M, int N, F tile) {
    const int cols = 1 + (N - 1) / 4;
#if KIRI_WASM_SIMD128
    // Keep the final band large enough to amortize another weight decode.
    constexpr int rows = 256;
    const int bands = kiri_max(1, M / rows);
    for (int t = 0; t < cols * bands; ++t) {
        const int band = t / cols;
        const int m = band * rows;
        const int n = t % cols * 4;
        tile(static_cast<size_t>(m), band + 1 == bands ? M - m : rows, n, kiri_min(4, N - n));
    }
#else
    get_pool().parallel_for(cols, 8, [&](int begin, int end) {
        for (int t = begin; t < end; ++t)
            tile(0, M, t * 4, kiri_min(4, N - t * 4));
    });
#endif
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
        for_each_quant_tile(M, N, [&](size_t start, int rows, int n0, int nb) {
            e8_gemm_tile_n4<2>(rows, n0, nb, K, B, row_bytes, g_blk, n_g, codes, sc, bias,
                               lut_f32, x_f32 + start * K, out_f32 + start * N, N);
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
#if KIRI_AVX2 || KIRI_AUTO_AVX2
    if constexpr (K_LVL == 3 || K_LVL == 4) {
        if (use_avx2 && M >= 16 && !(N % 16) && g_blk <= 16 && !(g_blk % 2) && !(K % (8 * g_blk))) {
            pool.parallel_for(N / 16, 2, [&](int from, int to) {
                for (int i = from; i < to; ++i) {
                    const size_t row = size_t(i) * 16;
                    quant_panel_avx2<false, K_LVL>(M, N, K, g_blk * 8, x_f32, codes + row * row_bytes,
                        sc + row * n_g, bias ? bias + row : nullptr, out_f32 + row, lut);
                }
            });
            return;
        }
    }
#endif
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
        for_each_quant_tile(M, N, [&](size_t start, int rows, int n0, int nb) {
            e8_gemm_tile_n4<K_LVL>(rows, n0, nb, K, B, row_bytes, g_blk, n_g, codes, sc, bias,
                                   lut, x_f32 + start * K, out_f32 + start * N, N);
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
#elif KIRI_WASM_SIMD128
        for (; i + 8 <= n; i += 8) kiri::wasm_simd::store_float16x8<false>(d + i, src + i);
#endif
        for (; i < n; ++i) d[i] = f32_to_f16_bits(src[i]);
        return;
    }
    if (dtype == DT_BF16) {
        uint16_t* d = static_cast<uint16_t*>(dst);
        size_t i = 0;
#if KIRI_WASM_SIMD128
        for (; i + 8 <= n; i += 8) kiri::wasm_simd::store_float16x8<true>(d + i, src + i);
#endif
        for (; i < n; ++i) d[i] = f32_to_bf16_bits(src[i]);
    }
}

KIRI_INLINE void fwht_in_place_f32(float* buf, int block_size) {
#if KIRI_WASM_SIMD128
    // Every supported block is a multiple of 16. Transpose once to evaluate
    // h=1,2 vertically, transpose back for h=4,8. Then process two stages
    // per pass, preserving the original add/sub order at every butterfly.
    auto four = [](float* p, int h, bool first) {
        v128_t a = wasm_v128_load(p), b = wasm_v128_load(p + h);
        v128_t c = wasm_v128_load(p + 2*h), d = wasm_v128_load(p + 3*h);
        auto butterfly = [&]() {
            const v128_t ab0 = wasm_f32x4_add(a, b), ab1 = wasm_f32x4_sub(a, b);
            const v128_t cd0 = wasm_f32x4_add(c, d), cd1 = wasm_f32x4_sub(c, d);
            a = wasm_f32x4_add(ab0, cd0);
            b = wasm_f32x4_add(ab1, cd1);
            c = wasm_f32x4_sub(ab0, cd0);
            d = wasm_f32x4_sub(ab1, cd1);
        };
        if (first) {
            kiri::wasm_simd::transpose4(a, b, c, d);
            butterfly();
            kiri::wasm_simd::transpose4(a, b, c, d);
        }
        butterfly();
        wasm_v128_store(p, a);
        wasm_v128_store(p + h, b);
        wasm_v128_store(p + 2*h, c);
        wasm_v128_store(p + 3*h, d);
    };
    for (int i = 0; i < block_size; i += 16) four(buf + i, 4, true);
    int h = 16;
    for (; 4*h <= block_size; h *= 4) {
        for (int i = 0; i < block_size; i += 4*h) {
            for (int j = 0; j < h; j += 4) four(buf + i + j, h, false);
        }
    }
    if (h < block_size) {
        for (int j = 0; j < h; j += 4) {
            v128_t a = wasm_v128_load(buf + j), b = wasm_v128_load(buf + j + h);
            wasm_v128_store(buf + j, wasm_f32x4_add(a, b));
            wasm_v128_store(buf + j + h, wasm_f32x4_sub(a, b));
        }
    }
#else
    for (int h = 1; h < block_size; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < block_size; i += step) {
            for (int j = 0; j < h; ++j) {
                float a = buf[i + j];
                float b = buf[i + j + h];
                buf[i + j]     = a + b;
                buf[i + j + h] = a - b;
            }
        }
    }
#endif
}

#if KIRI_WASM_SIMD128
static void fwht_wasm(
    const void* x, size_t xi, int x_dtype, const int8_t* signs,
    float* buf, int block_size, bool inverse, float inv_sq,
    void* y, size_t yi, int y_dtype
) {
    auto load = [&](int i) {
        if (x_dtype == DT_F32) return wasm_v128_load(static_cast<const float*>(x) + xi + i);
        const uint16_t* p = static_cast<const uint16_t*>(x) + xi + i;
        return x_dtype == DT_F16 ? kiri::wasm_simd::load_f16x4(p) : kiri::wasm_simd::load_bf16x4(p);
    };
    auto apply_sign = [&](int i, v128_t& a, v128_t& b) {
        v128_t s0, s1;
        load_i8x8_to_f32x4x2_wasm(signs + i, s0, s1);
        a = wasm_f32x4_mul(a, s0);
        b = wasm_f32x4_mul(b, s1);
    };
    for (int i = 0; i < block_size; i += 8) {
        v128_t a = load(i), b = load(i + 4);
        if (!inverse) apply_sign(i, a, b);
        wasm_v128_store(buf + i, a);
        wasm_v128_store(buf + i + 4, b);
    }
    fwht_in_place_f32(buf, block_size);
    const v128_t scale = wasm_f32x4_splat(inv_sq);
    for (int i = 0; i < block_size; i += 8) {
        v128_t a = wasm_f32x4_mul(wasm_v128_load(buf + i), scale);
        v128_t b = wasm_f32x4_mul(wasm_v128_load(buf + i + 4), scale);
        if (inverse) apply_sign(i, a, b);
        if (y_dtype == DT_F32) {
            float* dst = static_cast<float*>(y) + yi + i;
            wasm_v128_store(dst, a);
            wasm_v128_store(dst + 4, b);
        } else {
            const bool bf16 = y_dtype == DT_BF16;
            const v128_t lo = bf16 ? kiri::wasm_simd::to_bf16x4(a) : kiri::wasm_simd::to_f16x4(a);
            const v128_t hi = bf16 ? kiri::wasm_simd::to_bf16x4(b) : kiri::wasm_simd::to_f16x4(b);
            wasm_v128_store(static_cast<uint16_t*>(y) + yi + i, wasm_u16x8_narrow_i32x4(lo, hi));
        }
    }
}
#endif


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

#if defined(__x86_64__) && !defined(_MSC_VER)
bool w8_gemv_split(int rows, int k, int group) noexcept {
#if defined(KIRI_HAVE_VNNI)
    const int width = group == 128 ? 128 : 64;
    return use_vnni && rows >= 128 && (group == 128 || (group == 64 && !use_vnni512)) &&
           k % width == 0 && k / width <= kVnniMaxGroups;
#else
    (void)rows; (void)k; (void)group;
    return false;
#endif
}
#endif

bool gemv_inline_params(bool w4, int n, int k, int group_size, int scale_dtype, int bias_dtype) noexcept {
#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
    const int g = group_size > 0 ? kiri_min(k, group_size) : k;
    return use_avx2 && n % 4 == 0 && (k | g) % (w4 ? 16 : 8) == 0 &&
           (bias_dtype == DT_NONE || bias_dtype == DT_F32) &&
           (scale_dtype == DT_F32 || scale_dtype == DT_F16);
#else
    (void)w4; (void)n; (void)k; (void)group_size; (void)scale_dtype; (void)bias_dtype;
    return KIRI_NEON;
#endif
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

#if KIRI_WASM_SIMD128
// Pack each sixteen-column W4 group in the GEMV reduction order. Alternate
// the even and odd inputs in blocks of eight so both quantizers can reuse
// one dot loop while keeping the same two accumulators per output.
KIRI_INLINE void pack_prompt_x(const float* x, float* packed, int g) {
    for (int j = 0; j < g; j += 16) {
        const v128_t a = wasm_v128_load(x + j), b = wasm_v128_load(x + j + 4);
        const v128_t c = wasm_v128_load(x + j + 8), d = wasm_v128_load(x + j + 12);
        wasm_v128_store(packed + j, wasm_i32x4_shuffle(a, b, 0, 2, 4, 6));
        wasm_v128_store(packed + j + 4, wasm_i32x4_shuffle(c, d, 0, 2, 4, 6));
        wasm_v128_store(packed + j + 8, wasm_i32x4_shuffle(a, b, 1, 3, 5, 7));
        wasm_v128_store(packed + j + 12, wasm_i32x4_shuffle(c, d, 1, 3, 5, 7));
    }
}

template <bool W4>
KIRI_INLINE void pack_prompt_weights(const uint8_t* src, float* w, int g) {
    for (int j = 0; j < g; j += W4 ? 16 : 8) {
        if constexpr (W4) {
            v128_t raw = wasm_v128_load64_zero(src + j / 2);
            v128_t both = wasm_i64x2_shuffle(raw, wasm_u16x8_shr(raw, 4), 0, 2);
            v128_t q = wasm_i8x16_sub(wasm_v128_and(both, wasm_i8x16_splat(15)), wasm_i8x16_splat(8));
            store_i16x8_as_f32_wasm(w + j, wasm_i16x8_extend_low_i8x16(q));
            store_i16x8_as_f32_wasm(w + j + 8, wasm_i16x8_extend_high_i8x16(q));
        } else {
            store_i16x8_as_f32_wasm(w + j, wasm_i16x8_load8x8(src + j));
        }
    }
}

KIRI_INLINE v128_t prompt_dot4(const float* x, const float w[4][wasm_prefill_max_group], int g) {
    v128_t a[4] = {}, b[4] = {};
    for (int j = 0; j < g; j += 8) {
        v128_t x0 = wasm_v128_load(x + j);
        v128_t x1 = wasm_v128_load(x + j + 4);
        for (int r = 0; r < 4; ++r) {
            a[r] = wasm_f32x4_add(a[r], wasm_f32x4_mul(wasm_v128_load(w[r] + j), x0));
            b[r] = wasm_f32x4_add(b[r], wasm_f32x4_mul(wasm_v128_load(w[r] + j + 4), x1));
        }
    }
    return kiri::wasm_simd::hsum_four(
        wasm_f32x4_add(a[0], b[0]), wasm_f32x4_add(a[1], b[1]),
        wasm_f32x4_add(a[2], b[2]), wasm_f32x4_add(a[3], b[3]));
}

inline void pack_prompt_e8(const uint8_t* row, int stride, int start, int len, int count,
                           int level, const void* lut, float w[][wasm_prefill_max_group]) {
    const int b = start / 8, end = (start + len) / 8;
    const auto* table = static_cast<const int8_t*>(lut);
    switch (level) {
        case 2: unpack_e8_tile<2>(row, stride, 4, b, end, count, static_cast<const float*>(lut), w); break;
        case 3: unpack_e8_tile<3>(row, stride, 4, b, end, count, table, w); break;
        case 4: unpack_e8_tile<4>(row, stride, 4, b, end, count, table, w); break;
        case 5: unpack_e8_tile<5>(row, stride, 4, b, end, count, table, w); break;
        case 6: unpack_e8_tile<6>(row, stride, 4, b, end, count, table, w); break;
    }
}

template <bool W4, bool E8 = false>
static void prompt_gemv_wasm(int M, int N, int K, const float* x, const uint8_t* q,
                             const void* sc, int s_dtype, const float* bias, float* out, int g,
                             int level = 0) {
    constexpr int Panel = 4096;
    const int Rows = kiri_min(32, Panel / g);
    constexpr int Cols = 256;
    const int groups = 1 + (K - 1) / g;
    const int stride = E8 ? ((K / 8) * level + 1) / 2 : W4 ? K / 2 : K;
    const void* lut = E8 ? raw_e8_codebook(level) : nullptr;
    const v128_t factor = wasm_f32x4_splat(level == 2 ? 1.0f : 0.25f);
    const v128_t min_s = wasm_f32x4_splat(s_dtype == DT_F16 ? KIRI_MIN_SCALE_F16 : KIRI_MIN_SCALE_F32);
    alignas(16) float panel[Panel], w[4][wasm_prefill_max_group];
    for (int m0 = 0; m0 < M; m0 += Rows) {
        const int rows = kiri_min(Rows, M - m0);
        for (int n0 = 0; n0 < N; n0 += Cols) {
            const int end = kiri_min(N, n0 + Cols);
            for (int gi = 0; gi < groups; ++gi) {
                const int len = kiri_min(g, K - gi * g);
                const float* input = x + static_cast<size_t>(m0) * K + gi * g;
                if constexpr (W4) {
                    for (int m = 0; m < rows; ++m) pack_prompt_x(input + m * K, panel + m * g, len);
                }
                for (int n = n0; n < end; n += 4) {
                    const uint8_t* weights = q + static_cast<size_t>(n) * stride;
                    if constexpr (E8) {
                        pack_prompt_e8(weights, stride, gi * g, len, K / 8, level, lut, w);
                    } else {
                        weights += gi * (W4 ? g / 2 : g);
                        for (int r = 0; r < 4; ++r) pack_prompt_weights<W4>(weights + r * stride, w[r], len);
                    }
                    auto s = [&](int r) { return read_val_f32(sc, s_dtype, (n + r) * groups + gi); };
                    v128_t scales = wasm_f32x4_make(s(0), s(1), s(2), s(3));
                    if constexpr (E8) scales = wasm_f32x4_mul(factor, scales);
                    else scales = wasm_f32x4_pmax(scales, min_s);
                    v128_t init = !gi && bias ? wasm_v128_load(bias + n) : wasm_f32x4_splat(0.0f);
                    for (int m = 0; m < rows; ++m) {
                        v128_t dot = prompt_dot4(W4 ? panel + m * g : input + m * K, w, len);
                        float* dst = out + static_cast<size_t>(m0 + m) * N + n;
                        v128_t sum = gi ? wasm_v128_load(dst) : init;
                        wasm_v128_store(dst, wasm_f32x4_add(sum, wasm_f32x4_mul(dot, scales)));
                    }
                }
            }
        }
    }
}

int wasm_prefill_linear(bool w4, int m, int n, int k, const void* x, int x_dtype,
                        const uint8_t* q, const void* scales, int scale_dtype,
                        const void* bias, int bias_dtype, void* out, int group, bool reuse_input,
                        const WasmPrefillE8* e8) {
    // Reuse the same session scratch reserved for the ordinary typed linear.
    ScratchBuf& sb = active_scratch();
    const float* xf = static_cast<const float*>(x);
    float* yf = x_dtype == DT_F32 ? static_cast<float*>(out)
                                 : ensure_vec(sb.out_f32, static_cast<size_t>(m) * n);
    if (!yf) return KIRI_ERR_OOM;
    if (e8 && e8->signs) {
        float* rotated = ensure_vec(sb.x_rot_f32, static_cast<size_t>(m) * k);
        if (!rotated) return KIRI_ERR_OOM;
        const int block = e8->block_size;
        const float inv = 1.0f / kiri_sqrtf(static_cast<float>(block));
        for (int row = 0; row < m; ++row) {
            for (int j = 0; j < k; j += block) {
                const size_t offset = static_cast<size_t>(row) * k + j;
                fwht_wasm(x, offset, x_dtype, e8->signs + j, rotated + offset, block, false, inv,
                          rotated + offset, 0, DT_F32);
            }
        }
        xf = rotated;
    } else if (x_dtype != DT_F32) {
        float* buf = ensure_vec(sb.x_f32, static_cast<size_t>(m) * k);
        if (!buf) return KIRI_ERR_OOM;
        if (!reuse_input) convert_to_f32(x, x_dtype, buf, static_cast<size_t>(m) * k);
        xf = buf;
    }
    const float* bf = static_cast<const float*>(bias);
    if (bias && bias_dtype != DT_F32) {
        float* buf = ensure_vec(sb.bias_f32, n);
        if (!buf) return KIRI_ERR_OOM;
        convert_to_f32(bias, bias_dtype, buf, n);
        bf = buf;
    }
    if (e8) prompt_gemv_wasm<false, true>(m, n, k, xf, q, scales, scale_dtype, bf, yf, group, e8->level);
    else if (w4) prompt_gemv_wasm<true>(m, n, k, xf, q, scales, scale_dtype, bf, yf, group);
    else prompt_gemv_wasm<false>(m, n, k, xf, q, scales, scale_dtype, bf, yf, group);
    if (x_dtype != DT_F32) store_out_from_f32(yf, out, x_dtype, static_cast<size_t>(m) * n);
    return KIRI_OK;
}
#endif

#if defined(__wasm__)
// Apply a prepared input to one or more row tiles. Each tile writes a
// contiguous output slice for GEMV. Batched matmuls retain their full stride.
template <bool W4, typename Weight, typename Kernel>
static int wasm_linear(
    Kernel kernel, int M, int N, int K, const void* x, int x_dtype, const Weight* q,
    const void* scales, int s_dtype, const void* zeros, int z_dtype,
    const void* bias, int b_dtype, void* out, int group_size, int symmetric,
    bool reuse_input = false
) {
    if (M <= 0 || N <= 0 || K <= 0) return KIRI_OK;
    if (!x || !q || !scales || !out) return -1;
    const int g = group_size <= 0 ? K : kiri_min(K, group_size);
    const int groups = 1 + (K - 1) / g;
    const int rows = wasm_linear_tile_rows(M, N, groups);
    const size_t row_bytes = W4 ? (static_cast<size_t>(K) + 1) / 2 : K;
    auto width = [](int dt) { return dt == DT_F32 ? 4u : dt == DT_I8 ? 1u : 2u; };
    auto offset = [&](const void* ptr, int dt, size_t i) {
        return ptr ? static_cast<const uint8_t*>(ptr) + i * width(dt) : nullptr;
    };
    for (int first = 0; first < N;) {
        const int n = kiri_min(rows, N - first);
        const size_t param = static_cast<size_t>(first) * groups;
        const int rc = kernel(M, n, K, x, x_dtype, q + first * row_bytes,
                              offset(scales, s_dtype, param), s_dtype, offset(zeros, z_dtype, param), z_dtype,
                              offset(bias, b_dtype, first), b_dtype, static_cast<uint8_t*>(out) + first * width(x_dtype),
                              group_size, symmetric, reuse_input);
        if (rc != KIRI_OK) return rc;
        reuse_input = true;
        first += n;
    }
    return KIRI_OK;
}
#endif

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
#if !defined(__wasm__)
    if (kiri_cpu::use_arm_sme) features |= KIRI_CPU_ARM_SME;
#endif
#if defined(__ARM_FEATURE_DOTPROD)
    features |= KIRI_CPU_ARM_DOTPROD;
#endif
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

static int kiri_cpu_w4_linear_impl(
    int M, int N, int K,
    const void* x, int x_dtype,
    const uint8_t* qweight_packed,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    const void* bias, int b_dtype,
    void* out,
    int group_size, int symmetric, bool reuse_input = false
) {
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
        if (!reuse_input) convert_to_f32(x, x_dtype, xf, static_cast<size_t>(M) * K);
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
        if (!reuse_input) prepare_x_split_w4(x_f32_ptr, M, K, x_even, x_odd);
    }

    float* x_gsum = nullptr;
    if (!sym) {
        x_gsum = ensure_vec(sb.x_gsum, static_cast<size_t>(M) * n_g);
        if (!x_gsum) return KIRI_ERR_OOM;
        if (!reuse_input) compute_x_group_sums(x_f32_ptr, M, K, g, n_g, x_gsum);
    }

    ThreadPool& pool = get_pool();
#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
    if (M == 1 && sym && quant_gemv_inline_avx2<true>(
            pool, N, K, g, n_g, qweight_packed, scales, s_dtype, bias, b_dtype,
            x_even, x_odd, out_f32)) {
        if (x_dtype != DT_F32) store_out_from_f32(out_f32, out, x_dtype, N);
        return 0;
    }
#endif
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
#if KIRI_AVX2 || KIRI_AUTO_AVX2
    } else if (use_avx2 && M >= 16 && sym && !(N % 16) && g <= 128 && !(g % 16) && !(K % g)) {
        pool.parallel_for(N / 16, 2, [&](int start, int end) {
            for (int i = start; i < end; ++i) {
                const size_t row = size_t(i) * 16;
                quant_panel_avx2<true>(M, N, K, g, x_f32_ptr,
                    qweight_packed + row * K_packed, sc_f32 + row * n_g, b_f32 ? b_f32 + row : nullptr, out_f32 + row);
            }
        });
#endif
    } else {
        if (sym) {
            for_each_quant_tile(M, N, [&](size_t start, int rows, int n0, int nb) {
                w4_gemm_tile_n4<true>(rows, n0, nb, K, K_packed, g, n_g,
                    qweight_packed, sc_f32, nullptr, b_f32,
                    x_f32_ptr + start * K, nullptr, out_f32 + start * N, N);
            });
        } else {
            for_each_quant_tile(M, N, [&](size_t start, int rows, int n0, int nb) {
                w4_gemm_tile_n4<false>(rows, n0, nb, K, K_packed, g, n_g,
                    qweight_packed, sc_f32, zp_f32, b_f32,
                    x_f32_ptr + start * K, x_gsum + start * n_g, out_f32 + start * N, N);
            });
        }
    }

    if (x_dtype != DT_F32) {
        store_out_from_f32(out_f32, out, x_dtype, static_cast<size_t>(M) * N);
    }
    return 0;
}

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
#if defined(KIRI_HAVE_VNNI)
    if (M == 1 && N > 0 && K > 0 && x && out && qweight_packed &&
        scales && !bias && (symmetric || !zeros)) {
        const kiri_cpu::LinearWeights w{qweight_packed, scales};
        auto* y = static_cast<uint8_t*>(out);
        if (kiri_cpu::try_vnni<true>(K, group_size, x, x_dtype, s_dtype, 1, &N, &w, &y)) return KIRI_OK;
    }
#endif
#if defined(__wasm__)
    return kiri_cpu::wasm_linear<true>(kiri_cpu_w4_linear_impl,
#else
    return kiri_cpu_w4_linear_impl(
#endif
        M, N, K, x, x_dtype, qweight_packed, scales, s_dtype, zeros, z_dtype, bias, b_dtype, out, group_size, symmetric
    );
} KIRI_CATCH_STATUS

static int kiri_cpu_w8_linear_impl(
    int M, int N, int K,
    const void* x, int x_dtype,
    const int8_t* qweight,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    const void* bias, int b_dtype,
    void* out,
    int group_size, int symmetric, bool reuse_input = false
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
        if (!reuse_input) convert_to_f32(x, x_dtype, xf, static_cast<size_t>(M) * K);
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
        if (!reuse_input) compute_x_group_sums(x_f32_ptr, M, K, g, n_g, x_gsum);
    }

    ThreadPool& pool = get_pool();
#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
    if (M == 1 && sym && quant_gemv_inline_avx2<false>(
            pool, N, K, g, n_g, qweight, scales, s_dtype, bias, b_dtype,
            x_f32_ptr, nullptr, out_f32)) {
        if (x_dtype != DT_F32) store_out_from_f32(out_f32, out, x_dtype, N);
        return 0;
    }
#endif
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
#if KIRI_AVX2 || KIRI_AUTO_AVX2
    } else if (use_avx2 && M >= 16 && sym && !(N % 16) && g <= 128 && !(g % 16) && !(K % g)) {
        pool.parallel_for(N / 16, 2, [&](int start, int end) {
            for (int i = start; i < end; ++i) {
                const size_t row = size_t(i) * 16;
                quant_panel_avx2<false>(M, N, K, g, x_f32_ptr,
                    reinterpret_cast<const uint8_t*>(qweight) + row * K, sc_f32 + row * n_g, b_f32 ? b_f32 + row : nullptr, out_f32 + row);
            }
        });
#endif
    } else {
        if (sym) {
            for_each_quant_tile(M, N, [&](size_t start, int rows, int n0, int nb) {
                w8_gemm_tile_n4<true>(rows, n0, nb, K, g, n_g,
                    qweight, sc_f32, nullptr, b_f32,
                    x_f32_ptr + start * K, nullptr, out_f32 + start * N, N);
            });
        } else {
            for_each_quant_tile(M, N, [&](size_t start, int rows, int n0, int nb) {
                w8_gemm_tile_n4<false>(rows, n0, nb, K, g, n_g,
                    qweight, sc_f32, zp_f32, b_f32,
                    x_f32_ptr + start * K, x_gsum + start * n_g, out_f32 + start * N, N);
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
    const void* zeros, int z_dtype,
    const void* bias, int b_dtype,
    void* out,
    int group_size, int symmetric
) KIRI_ABI_TRY {
#if defined(KIRI_HAVE_VNNI)
    if (M == 1 && N > 0 && K > 0 && x && out && qweight &&
        scales && !bias && (symmetric || !zeros)) {
        const kiri_cpu::LinearWeights w{reinterpret_cast<const uint8_t*>(qweight), scales};
        auto* y = static_cast<uint8_t*>(out);
        if (kiri_cpu::try_vnni<false>(K, group_size, x, x_dtype, s_dtype, 1, &N, &w, &y)) return KIRI_OK;
    }
#endif
#if defined(__wasm__)
    return kiri_cpu::wasm_linear<false>(kiri_cpu_w8_linear_impl,
#else
    return kiri_cpu_w8_linear_impl(
#endif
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
#if KIRI_E8_BATCH8
    if constexpr (K_LVL >= 5) {
        e8_unpack_avx2<K_LVL, true>(row, b0, fb1, dst + b0 * 8, sc);
        return;
    }
#endif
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
                int b = b0;
                if constexpr (K_LVL >= 5) {
                    for (; b + 4 <= fb1; b += 4) {
                        v128_t w[8];
                        e8_transpose4_wasm<K_LVL, false>(row, b, 0, w);
                        for (int i = 0; i < 4; ++i) {
                            float* d = dst + (b + i) * 8;
                            wasm_v128_store(d, wasm_f32x4_mul(w[i], vsc));
                            wasm_v128_store(d + 4, wasm_f32x4_mul(w[i + 4], vsc));
                        }
                    }
                }
                for (; b < fb1; ++b) {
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
#if KIRI_WASM_SIMD128
                fwht_wasm(x, in_row + j0, x_dtype, signs + j0, buf, block_size, inv, inv_sq,
                          y, out_row + j0, x_dtype);
#else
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
#endif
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
#if KIRI_WASM_SIMD128
                fwht_wasm(x, row_off + j0, x_dtype, signs + j0, buf, block_size, false, inv_sq,
                          dst_row, j0, DT_F32);
#else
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
                for (; i < block_size; ++i) {
                    yp[i] = buf[i] * inv_sq;
                }
#endif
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

// =========================================================================
// KIRI-Trellis v1 (Output-Axis Bitshift-Trellis) CPU / WASM Kernels
// =========================================================================

namespace {

inline const float* get_trellis_lut_cached(int L, int codebook_mode, uint32_t seed, std::vector<float>& local_fallback) {
#if !defined(__wasm__)
    struct LutEntry {
        int L = 0;
        int mode = 0;
        uint32_t seed = 0;
        std::vector<float> data;
    };
    static std::mutex s_mu;
    static std::vector<LutEntry> s_cache;
    {
        std::lock_guard<std::mutex> lk(s_mu);
        for (const auto& e : s_cache) {
            if (e.L == L && e.mode == codebook_mode && e.seed == seed) {
                return e.data.data();
            }
        }
        if (s_cache.size() < 16) {
            LutEntry e;
            e.L = L;
            e.mode = codebook_mode;
            e.seed = seed;
            const size_t count = size_t(1) << L;
            e.data.resize(count * 2u);
            for (size_t w = 0; w < count; ++w) {
                float u0 = 0.0f, u1 = 0.0f;
                kiri::trellis::decode_codeword(static_cast<uint32_t>(w), codebook_mode, seed, u0, u1);
                e.data[2u * w + 0u] = u0;
                e.data[2u * w + 1u] = u1;
            }
            s_cache.push_back(std::move(e));
            return s_cache.back().data.data();
        }
    }
#endif
    const size_t count = size_t(1) << L;
    local_fallback.resize(count * 2u);
    for (size_t w = 0; w < count; ++w) {
        float u0 = 0.0f, u1 = 0.0f;
        kiri::trellis::decode_codeword(static_cast<uint32_t>(w), codebook_mode, seed, u0, u1);
        local_fallback[2u * w + 0u] = u0;
        local_fallback[2u * w + 1u] = u1;
    }
    return local_fallback.data();
}

inline const int8_t* get_trellis_lut_i8_cached(int L, uint32_t seed, std::vector<int8_t>& local_fallback) {
#if !defined(__wasm__)
    struct LutI8Entry {
        int L = 0;
        uint32_t seed = 0;
        std::vector<int8_t> data;
    };
    static std::mutex s_mu;
    static std::vector<LutI8Entry> s_cache;
    {
        std::lock_guard<std::mutex> lk(s_mu);
        for (const auto& e : s_cache) {
            if (e.L == L && e.seed == seed) {
                return e.data.data();
            }
        }
        if (s_cache.size() < 16) {
            LutI8Entry e;
            e.L = L;
            e.seed = seed;
            const size_t count = size_t(1) << L;
            e.data.resize(count * 2u);
            for (size_t w = 0; w < count; ++w) {
                const uint32_t h = kiri::trellis::hash32(static_cast<uint32_t>(w), seed);
                const int s0 = int((h >>  0) & 0xFu) + int((h >>  4) & 0xFu) +
                               int((h >>  8) & 0xFu) + int((h >> 12) & 0xFu) - 30;
                const int s1 = int((h >> 16) & 0xFu) + int((h >> 20) & 0xFu) +
                               int((h >> 24) & 0xFu) + int((h >> 28) & 0xFu) - 30;
                e.data[2u * w + 0u] = static_cast<int8_t>(s0);
                e.data[2u * w + 1u] = static_cast<int8_t>(s1);
            }
            s_cache.push_back(std::move(e));
            return s_cache.back().data.data();
        }
    }
#endif
    const size_t count = size_t(1) << L;
    local_fallback.resize(count * 2u);
    for (size_t w = 0; w < count; ++w) {
        const uint32_t h = kiri::trellis::hash32(static_cast<uint32_t>(w), seed);
        const int s0 = int((h >>  0) & 0xFu) + int((h >>  4) & 0xFu) +
                       int((h >>  8) & 0xFu) + int((h >> 12) & 0xFu) - 30;
        const int s1 = int((h >> 16) & 0xFu) + int((h >> 20) & 0xFu) +
                       int((h >> 24) & 0xFu) + int((h >> 28) & 0xFu) - 30;
        local_fallback[2u * w + 0u] = static_cast<int8_t>(s0);
        local_fallback[2u * w + 1u] = static_cast<int8_t>(s1);
    }
    return local_fallback.data();
}

// Extract 4 consecutive codewords starting at step t using one safe u64 load.
inline void trellis_extract4(
    const uint8_t* ptr, int byte_off, uint32_t bit_off,
    int k_bits, uint32_t w_mask,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3
) noexcept {
    uint64_t word = 0;
    std::memcpy(&word, ptr + byte_off, sizeof(uint64_t));
    word >>= bit_off;
    w0 = static_cast<uint32_t>(word) & w_mask;
    w1 = static_cast<uint32_t>(word >> k_bits) & w_mask;
    w2 = static_cast<uint32_t>(word >> (2 * k_bits)) & w_mask;
    w3 = static_cast<uint32_t>(word >> (3 * k_bits)) & w_mask;
}

#if KIRI_NEON
inline void trellis_load8_f32_i8(
    const int8_t* lut_i8, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    float32x4_t& v0, float32x4_t& v1
) noexcept {
    uint16_t p0, p1, p2, p3;
    std::memcpy(&p0, lut_i8 + 2u * w0, 2);
    std::memcpy(&p1, lut_i8 + 2u * w1, 2);
    std::memcpy(&p2, lut_i8 + 2u * w2, 2);
    std::memcpy(&p3, lut_i8 + 2u * w3, 2);
    const uint64_t packed = uint64_t(p0) | (uint64_t(p1) << 16) | (uint64_t(p2) << 32) | (uint64_t(p3) << 48);
    const int8x8_t s8 = vcreate_s8(packed);
    const int16x8_t s16 = vmovl_s8(s8);
    v0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
    v1 = vcvtq_f32_s32(vmovl_high_s16(s16));
}

inline void trellis_load8_f32(
    const float* lut_f32, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    float32x4_t& v0, float32x4_t& v1
) noexcept {
    v0 = vcombine_f32(vld1_f32(lut_f32 + 2u * w0), vld1_f32(lut_f32 + 2u * w1));
    v1 = vcombine_f32(vld1_f32(lut_f32 + 2u * w2), vld1_f32(lut_f32 + 2u * w3));
}
#elif KIRI_AVX2
inline __m256 trellis_load8_avx2_i8(
    const int8_t* lut_i8, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3
) noexcept {
    uint16_t p0, p1, p2, p3;
    std::memcpy(&p0, lut_i8 + 2u * w0, 2);
    std::memcpy(&p1, lut_i8 + 2u * w1, 2);
    std::memcpy(&p2, lut_i8 + 2u * w2, 2);
    std::memcpy(&p3, lut_i8 + 2u * w3, 2);
    const uint64_t packed = uint64_t(p0) | (uint64_t(p1) << 16) | (uint64_t(p2) << 32) | (uint64_t(p3) << 48);
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<long long>(packed))));
}

inline __m256 trellis_load8_avx2_f32(
    const float* lut_f32, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3
) noexcept {
    const __m128 l01 = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(lut_f32 + 2u * w0)));
    const __m128 l1  = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(lut_f32 + 2u * w1)));
    const __m128 l2  = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(lut_f32 + 2u * w2)));
    const __m128 l3  = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(lut_f32 + 2u * w3)));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_movelh_ps(l01, l1)), _mm_movelh_ps(l2, l3), 1);
}
#endif

// Contiguous column-major dequant [K, cur_n] for BLAS-3 CblasNoTrans GEMM.
// Caller guarantees n0 % tile_n == 0 (or chunk lies inside a single tile).
static void trellis_dequant_colmajor_tile(
    const uint8_t* codes,
    const void* scales, int s_dtype,
    const void* scale_row, int sr_dtype,
    float* dst_col, // shape [K, chunk_rows], contiguous along row r
    int n0, int chunk_rows, int N, int K,
    int L, int k_bits, int tile_n, int group_size,
    bool use_ih4, const int8_t* lut_i8, const float* lut_f32
) {
    using namespace kiri_cpu;
    const int n_full = N / tile_n;
    const int rem = N % tile_n;
    const int tb_full = kiri::trellis::tile_bytes(tile_n, L, k_bits);
    const int tb_last = (rem > 0) ? kiri::trellis::tile_bytes(rem, L, k_bits) : 0;
    const int n_groups = (K + group_size - 1) / group_size;
    const size_t full_region = static_cast<size_t>(n_full) * static_cast<size_t>(K) * static_cast<size_t>(tb_full);
    const uint32_t w_mask = (1u << L) - 1u;

    const int p = n0 / tile_n;
    const int r_tile_base = p * tile_n;
    const int tb = (p < n_full) ? tb_full : tb_last;
    const size_t tile_base = (p < n_full)
        ? static_cast<size_t>(p) * static_cast<size_t>(K) * static_cast<size_t>(tb_full)
        : full_region;
    const int t_steps = (chunk_rows + 1) / 2;
    const int full_quads = chunk_rows / 8; // 4 steps = 8 full rows

    auto do_groups = [&](int g0, int g1) {
        alignas(64) float g_sc_stack[256];
        std::vector<float> g_sc_heap;
        float* g_sc = (chunk_rows <= 256) ? g_sc_stack : (g_sc_heap.resize(static_cast<size_t>(chunk_rows)), g_sc_heap.data());
        for (int g = g0; g < g1; ++g) {
            for (int r = 0; r < chunk_rows; ++r) {
                float s = kiri::trellis::load_scale(scales, s_dtype, scale_row, sr_dtype, n0 + r, g, n_groups);
                if (use_ih4) s *= kiri::trellis::kIh4Scale;
                g_sc[r] = s;
            }
            const int k0 = g * group_size;
            const int k1 = kiri_min(K, k0 + group_size);
            const int base_r_off = n0 - r_tile_base;
            const int base_t = base_r_off / 2;
            for (int k = k0; k < k1; ++k) {
                const uint8_t* ptr = codes + tile_base + static_cast<size_t>(k) * static_cast<size_t>(tb);
                float* dk = dst_col + static_cast<size_t>(k) * static_cast<size_t>(chunk_rows);
                int t = 0;
                for (; t < full_quads * 4; t += 4) {
                    const uint32_t bit_pos = static_cast<uint32_t>(base_t + t) * static_cast<uint32_t>(k_bits);
                    const int byte_off = static_cast<int>(bit_pos >> 3);
                    if (byte_off + 8 > tb) break;
                    uint32_t w0, w1, w2, w3;
                    trellis_extract4(ptr, byte_off, bit_pos & 7u, k_bits, w_mask, w0, w1, w2, w3);
                    const int r = t * 2;
#if KIRI_NEON
                    float32x4_t v0, v1;
                    if (use_ih4) trellis_load8_f32_i8(lut_i8, w0, w1, w2, w3, v0, v1);
                    else trellis_load8_f32(lut_f32, w0, w1, w2, w3, v0, v1);
                    vst1q_f32(dk + r, vmulq_f32(v0, vld1q_f32(g_sc + r)));
                    vst1q_f32(dk + r + 4, vmulq_f32(v1, vld1q_f32(g_sc + r + 4)));
#elif KIRI_AVX2
                    __m256 v = use_ih4 ? trellis_load8_avx2_i8(lut_i8, w0, w1, w2, w3)
                                       : trellis_load8_avx2_f32(lut_f32, w0, w1, w2, w3);
                    _mm256_storeu_ps(dk + r, _mm256_mul_ps(v, _mm256_loadu_ps(g_sc + r)));
#else
                    if (use_ih4) {
                        dk[r + 0] = g_sc[r + 0] * float(lut_i8[2u * w0 + 0u]);
                        dk[r + 1] = g_sc[r + 1] * float(lut_i8[2u * w0 + 1u]);
                        dk[r + 2] = g_sc[r + 2] * float(lut_i8[2u * w1 + 0u]);
                        dk[r + 3] = g_sc[r + 3] * float(lut_i8[2u * w1 + 1u]);
                        dk[r + 4] = g_sc[r + 4] * float(lut_i8[2u * w2 + 0u]);
                        dk[r + 5] = g_sc[r + 5] * float(lut_i8[2u * w2 + 1u]);
                        dk[r + 6] = g_sc[r + 6] * float(lut_i8[2u * w3 + 0u]);
                        dk[r + 7] = g_sc[r + 7] * float(lut_i8[2u * w3 + 1u]);
                    } else {
                        dk[r + 0] = g_sc[r + 0] * lut_f32[2u * w0 + 0u];
                        dk[r + 1] = g_sc[r + 1] * lut_f32[2u * w0 + 1u];
                        dk[r + 2] = g_sc[r + 2] * lut_f32[2u * w1 + 0u];
                        dk[r + 3] = g_sc[r + 3] * lut_f32[2u * w1 + 1u];
                        dk[r + 4] = g_sc[r + 4] * lut_f32[2u * w2 + 0u];
                        dk[r + 5] = g_sc[r + 5] * lut_f32[2u * w2 + 1u];
                        dk[r + 6] = g_sc[r + 6] * lut_f32[2u * w3 + 0u];
                        dk[r + 7] = g_sc[r + 7] * lut_f32[2u * w3 + 1u];
                    }
#endif
                }
                for (; t < t_steps; ++t) {
                    const uint32_t w = kiri::trellis::extract_window(ptr, base_t + t, k_bits, w_mask);
                    const int i0 = 2 * t;
                    const float u0 = use_ih4 ? float(lut_i8[2u * w + 0u]) : lut_f32[2u * w + 0u];
                    dk[i0] = g_sc[i0] * u0;
                    if (i0 + 1 < chunk_rows) {
                        const float u1 = use_ih4 ? float(lut_i8[2u * w + 1u]) : lut_f32[2u * w + 1u];
                        dk[i0 + 1] = g_sc[i0 + 1] * u1;
                    }
                }
            }
        }
    };

#if !defined(__wasm__)
    if (n_groups >= 2 && static_cast<size_t>(chunk_rows) * static_cast<size_t>(K) >= 32768u) {
        get_pool().parallel_for(n_groups, 1, do_groups);
    } else
#endif
    {
        do_groups(0, n_groups);
    }
}

} // namespace

KIRI_EXPORT int kiri_cpu_trellis_dequant_rows(
    const uint8_t* codes,
    const void* scales, int s_dtype,
    const void* scale_row, int sr_dtype,
    float* dst_f32,
    int n_start, int chunk_n, int N, int K,
    int L, int k_bits, int tile_n, int group_size,
    int codebook_mode, uint32_t seed
) KIRI_ABI_TRY {
    using namespace kiri_cpu;
    if (!codes || !scales || !dst_f32) return KIRI_ERR_INVALID_ARG;
    if (!kiri::trellis::is_supported_L(L) || k_bits < 2 || k_bits > 6 || k_bits >= L) return KIRI_ERR_INVALID_ARG;
    if (N <= 0 || K <= 0 || tile_n <= 0 || group_size <= 0) return KIRI_ERR_INVALID_ARG;
    if (n_start < 0 || chunk_n <= 0 || n_start + chunk_n > N) return KIRI_ERR_INVALID_ARG;
    if (codebook_mode != 0 && codebook_mode != 1) return KIRI_ERR_INVALID_ARG;
    if (s_dtype == KIRI_DTYPE_U8 && !scale_row) return KIRI_ERR_INVALID_ARG;

    const int n_full = N / tile_n;
    const int rem = N % tile_n;
    const int tb_full = kiri::trellis::tile_bytes(tile_n, L, k_bits);
    const int tb_last = (rem > 0) ? kiri::trellis::tile_bytes(rem, L, k_bits) : 0;
    const int n_groups = (K + group_size - 1) / group_size;
    const size_t full_region = static_cast<size_t>(n_full) * static_cast<size_t>(K) * static_cast<size_t>(tb_full);
    const uint32_t w_mask = (1u << L) - 1u;
    const bool use_ih4 = (codebook_mode == 1);

    std::vector<int8_t> lut_i8_fb;
    std::vector<float> lut_f32_fb;
    const int8_t* lut_i8 = use_ih4 ? get_trellis_lut_i8_cached(L, seed, lut_i8_fb) : nullptr;
    const float* lut_f32 = use_ih4 ? nullptr : get_trellis_lut_cached(L, codebook_mode, seed, lut_f32_fb);

    const int n_end = n_start + chunk_n;
    const int p_start = n_start / tile_n;
    const int p_end = (n_end - 1) / tile_n;

    // For large calls, dequantize each tile in contiguous column-major [K, rows] order,
    // then cache-friendly transpose in 16x16 blocks into row-major dst_f32.
    auto do_tiles = [&](int t_lo, int t_hi) {
        alignas(64) float tmp_buf[16 * 16];
        std::vector<float> eff_sc;
        for (int idx = t_lo; idx < t_hi; ++idx) {
            const int p = p_start + idx;
            const int r0 = p * tile_n;
            const int r1 = kiri_min(N, r0 + tile_n);
            const int tile_rows = r1 - r0;
            const int tb = (p < n_full) ? tb_full : tb_last;
            const size_t tile_base = (p < n_full)
                ? static_cast<size_t>(p) * static_cast<size_t>(K) * static_cast<size_t>(tb_full)
                : full_region;

            const int lo = kiri_max(r0, n_start) - r0;
            const int hi = kiri_min(r1, n_end) - r0;
            const int sub_rows = hi - lo;
            eff_sc.resize(static_cast<size_t>(sub_rows) * static_cast<size_t>(n_groups));
            for (int r = 0; r < sub_rows; ++r) {
                float* dr = eff_sc.data() + static_cast<size_t>(r) * static_cast<size_t>(n_groups);
                for (int g = 0; g < n_groups; ++g) {
                    float s = kiri::trellis::load_scale(scales, s_dtype, scale_row, sr_dtype, r0 + lo + r, g, n_groups);
                    if (use_ih4) s *= kiri::trellis::kIh4Scale;
                    dr[g] = s;
                }
            }

            if (lo % 2 == 0 && sub_rows >= 8) {
                const int base_t = lo / 2;
                for (int k0 = 0; k0 < K; k0 += 16) {
                    const int k_cnt = kiri_min(16, K - k0);
                    for (int rb = 0; rb < sub_rows; rb += 16) {
                        const int r_cnt = kiri_min(16, sub_rows - rb);
                        const int r_steps = (r_cnt + 1) / 2;
                        for (int kk = 0; kk < k_cnt; ++kk) {
                            const int k = k0 + kk;
                            const int gi = k / group_size;
                            const uint8_t* ptr = codes + tile_base + static_cast<size_t>(k) * static_cast<size_t>(tb);
                            for (int ts = 0; ts < r_steps; ++ts) {
                                const uint32_t w = kiri::trellis::extract_window(ptr, base_t + (rb / 2) + ts, k_bits, w_mask);
                                const int rr0 = 2 * ts;
                                const float u0 = use_ih4 ? float(lut_i8[2u * w + 0u]) : lut_f32[2u * w + 0u];
                                tmp_buf[kk * 16 + rr0] = eff_sc[static_cast<size_t>(rb + rr0) * static_cast<size_t>(n_groups) + static_cast<size_t>(gi)] * u0;
                                const int rr1 = rr0 + 1;
                                if (rr1 < r_cnt) {
                                    const float u1 = use_ih4 ? float(lut_i8[2u * w + 1u]) : lut_f32[2u * w + 1u];
                                    tmp_buf[kk * 16 + rr1] = eff_sc[static_cast<size_t>(rb + rr1) * static_cast<size_t>(n_groups) + static_cast<size_t>(gi)] * u1;
                                }
                            }
                        }
                        for (int rr = 0; rr < r_cnt; ++rr) {
                            float* dst_row = dst_f32 + static_cast<size_t>((r0 + lo + rb + rr) - n_start) * static_cast<size_t>(K) + static_cast<size_t>(k0);
                            for (int kk = 0; kk < k_cnt; ++kk) {
                                dst_row[kk] = tmp_buf[kk * 16 + rr];
                            }
                        }
                    }
                }
            } else {
                const int tile_steps = (tile_rows + 1) / 2;
                const int step_lo = lo / 2;
                const int step_hi = kiri_min(tile_steps, (hi + 1) / 2);
                for (int k = 0; k < K; ++k) {
                    const int gi = k / group_size;
                    const uint8_t* ptr = codes + tile_base + static_cast<size_t>(k) * static_cast<size_t>(tb);
                    for (int t = step_lo; t < step_hi; ++t) {
                        const uint32_t w = kiri::trellis::extract_window(ptr, t, k_bits, w_mask);
                        const int i0 = 2 * t;
                        if (i0 >= lo && i0 < hi) {
                            const float a0 = eff_sc[static_cast<size_t>(i0 - lo) * static_cast<size_t>(n_groups) + static_cast<size_t>(gi)];
                            const float u0 = use_ih4 ? float(lut_i8[2u * w + 0u]) : lut_f32[2u * w + 0u];
                            dst_f32[static_cast<size_t>((r0 + i0) - n_start) * static_cast<size_t>(K) + static_cast<size_t>(k)] = a0 * u0;
                        }
                        const int i1 = i0 + 1;
                        if (i1 >= lo && i1 < hi && i1 < tile_rows) {
                            const float a1 = eff_sc[static_cast<size_t>(i1 - lo) * static_cast<size_t>(n_groups) + static_cast<size_t>(gi)];
                            const float u1 = use_ih4 ? float(lut_i8[2u * w + 1u]) : lut_f32[2u * w + 1u];
                            dst_f32[static_cast<size_t>((r0 + i1) - n_start) * static_cast<size_t>(K) + static_cast<size_t>(k)] = a1 * u1;
                        }
                    }
                }
            }
        }
    };

    const int n_t = p_end - p_start + 1;
#if !defined(__wasm__)
    if (n_t >= 2 && static_cast<size_t>(chunk_n) * static_cast<size_t>(K) >= 65536u) {
        get_pool().parallel_for(n_t, 1, do_tiles);
    } else
#endif
    {
        do_tiles(0, n_t);
    }
    return KIRI_OK;
} KIRI_CATCH_STATUS

KIRI_EXPORT int kiri_cpu_trellis_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const uint8_t* codes,
    const void* scales, int s_dtype,
    const void* scale_row, int sr_dtype,
    const void* bias, int b_dtype,
    void* out,
    int L, int k_bits, int tile_n, int group_size,
    int codebook_mode, uint32_t seed
) KIRI_ABI_TRY {
    using namespace kiri_cpu;
    if (!x || !codes || !scales || !out) return KIRI_ERR_INVALID_ARG;
    if (M <= 0 || N <= 0 || K <= 0 || tile_n <= 0 || group_size <= 0) return KIRI_ERR_INVALID_ARG;
    if (!kiri::trellis::is_supported_L(L) || k_bits < 2 || k_bits > 6 || k_bits >= L) return KIRI_ERR_INVALID_ARG;
    if (codebook_mode != 0 && codebook_mode != 1) return KIRI_ERR_INVALID_ARG;
    if (s_dtype == KIRI_DTYPE_U8 && !scale_row) return KIRI_ERR_INVALID_ARG;

    ScratchBuf& sb = active_scratch();
    const size_t mk = static_cast<size_t>(M) * static_cast<size_t>(K);
    const float* x_f32 = nullptr;
    if (x_dtype == DT_F32) {
        x_f32 = static_cast<const float*>(x);
    } else {
        float* xb = ensure_vec(sb.x_f32, mk);
        if (!xb) return KIRI_ERR_OOM;
        load_params_f32(x, x_dtype, mk, 0.0f, false, xb, nullptr, KIRI_DT_NONE, 0, nullptr, nullptr, KIRI_DT_NONE, 0, nullptr);
        x_f32 = xb;
    }

    const float* b_f32 = nullptr;
    if (bias != nullptr) {
        if (b_dtype == DT_F32) {
            b_f32 = static_cast<const float*>(bias);
        } else {
            float* bb = ensure_vec(sb.bias_f32, static_cast<size_t>(N));
            if (!bb) return KIRI_ERR_OOM;
            load_params_f32(bias, b_dtype, static_cast<size_t>(N), 0.0f, false, bb, nullptr, KIRI_DT_NONE, 0, nullptr, nullptr, KIRI_DT_NONE, 0, nullptr);
            b_f32 = bb;
        }
    }

    const size_t mn = static_cast<size_t>(M) * static_cast<size_t>(N);
    float* out_f32 = (x_dtype == DT_F32) ? static_cast<float*>(out) : ensure_vec(sb.out_f32, mn);
    if (!out_f32) return KIRI_ERR_OOM;

    const bool use_ih4 = (codebook_mode == 1);
    std::vector<int8_t> lut_i8_fb;
    std::vector<float> lut_f32_fb;
    const int8_t* lut_i8 = use_ih4 ? get_trellis_lut_i8_cached(L, seed, lut_i8_fb) : nullptr;
    const float* lut_f32 = get_trellis_lut_cached(L, codebook_mode, seed, lut_f32_fb);

#if KIRI_HAS_CBLAS && !defined(__wasm__)
    if (M >= 16) {
        // Dequantize one tile at a time in contiguous column-major [K, cur_n] layout,
        // then call CblasNoTrans SGEMM — zero stride-K cache thrashing!
        const int max_chunk = kiri_min(N, tile_n);
        float* w_col = ensure_vec(sb.e8_w_chunk, static_cast<size_t>(max_chunk) * static_cast<size_t>(K));
        if (!w_col) return KIRI_ERR_OOM;
        for (int n0 = 0; n0 < N; n0 += tile_n) {
            const int cur_n = kiri_min(tile_n, N - n0);
            trellis_dequant_colmajor_tile(
                codes, scales, s_dtype, scale_row, sr_dtype, w_col,
                n0, cur_n, N, K, L, k_bits, tile_n, group_size,
                use_ih4, lut_i8, lut_f32
            );
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, cur_n, K,
                1.0f,
                x_f32, K,
                w_col, cur_n,
                0.0f,
                out_f32 + n0, N
            );
        }
        if (b_f32 != nullptr) {
            for (int m = 0; m < M; ++m) {
                float* row = out_f32 + static_cast<size_t>(m) * static_cast<size_t>(N);
                for (int n = 0; n < N; ++n) row[n] += b_f32[n];
            }
        }
        if (x_dtype != DT_F32) {
            store_out_from_f32(out_f32, out, x_dtype, mn);
        }
        return KIRI_OK;
    }
#endif

    // Sub-tile output-axis GEMV / small-batch path.
    // For M == 1, use SUB_ROWS_M1 = 32 (8 NEON float32x4_t / 4 AVX2 __m256 registers)
    // kept 100% resident in registers across the entire group k-loop!
    const int n_full = N / tile_n;
    const int rem = N % tile_n;
    const int tb_full = kiri::trellis::tile_bytes(tile_n, L, k_bits);
    const int tb_last = (rem > 0) ? kiri::trellis::tile_bytes(rem, L, k_bits) : 0;
    const int n_groups = (K + group_size - 1) / group_size;
    const size_t full_region = static_cast<size_t>(n_full) * static_cast<size_t>(K) * static_cast<size_t>(tb_full);
    const uint32_t w_mask = (1u << L) - 1u;
    const int n_tiles = n_full + (rem > 0 ? 1 : 0);

    static constexpr int SUB_ROWS_M1 = 32;
    static constexpr int SUB_ROWS_MN = 64;
    const int sub_rows_cfg = (M == 1) ? SUB_ROWS_M1 : SUB_ROWS_MN;

    struct SubTile {
        int p;
        int r0;      // global start row
        int sub_off; // offset within tile p (always even)
        int rows;    // <= sub_rows_cfg
    };
    SubTile stack_subs[128];
    std::vector<SubTile> heap_subs;
    int max_subs = 0;
    for (int p = 0; p < n_tiles; ++p) {
        const int r0 = p * tile_n;
        const int tr = kiri_min(N, r0 + tile_n) - r0;
        max_subs += (tr + sub_rows_cfg - 1) / sub_rows_cfg;
    }
    SubTile* subs = (max_subs <= 128) ? stack_subs : (heap_subs.resize(static_cast<size_t>(max_subs)), heap_subs.data());
    int n_subs = 0;
    for (int p = 0; p < n_tiles; ++p) {
        const int r0 = p * tile_n;
        const int tr = kiri_min(N, r0 + tile_n) - r0;
        for (int off = 0; off < tr; off += sub_rows_cfg) {
            subs[n_subs++] = SubTile{p, r0 + off, off, kiri_min(sub_rows_cfg, tr - off)};
        }
    }

    auto run_subs = [&](int s0, int s1) {
        alignas(64) float acc_m1[SUB_ROWS_M1];
        alignas(64) float grp_m1[SUB_ROWS_M1];
        alignas(64) float g_sc[SUB_ROWS_MN];
        alignas(64) float acc_mn[15 * SUB_ROWS_MN];
        alignas(64) float grp_mn[15 * SUB_ROWS_MN];

        for (int si = s0; si < s1; ++si) {
            const SubTile& st = subs[si];
            const int p = st.p;
            const int r0 = st.r0;
            const int rows = st.rows;
            const int base_t = st.sub_off / 2;
            const int steps = (rows + 1) / 2;
            const int full_quads = rows / 8;
            const int tb = (p < n_full) ? tb_full : tb_last;
            const size_t tile_base = (p < n_full)
                ? static_cast<size_t>(p) * static_cast<size_t>(K) * static_cast<size_t>(tb_full)
                : full_region;

            if (M == 1) {
#if KIRI_NEON
                // Check if all 16 steps (32 rows) fit cleanly within tb for safe u64 loads.
                const uint32_t last_bp = static_cast<uint32_t>(base_t + 12) * static_cast<uint32_t>(k_bits);
                const bool fast_32 = (rows == SUB_ROWS_M1) && (static_cast<int>(last_bp >> 3) + 8 <= tb);
                if (fast_32) {
                    const uint32_t bp0 = static_cast<uint32_t>(base_t +  0) * static_cast<uint32_t>(k_bits);
                    const uint32_t bp1 = static_cast<uint32_t>(base_t +  4) * static_cast<uint32_t>(k_bits);
                    const uint32_t bp2 = static_cast<uint32_t>(base_t +  8) * static_cast<uint32_t>(k_bits);
                    const uint32_t bp3 = last_bp;
                    const int bo0 = static_cast<int>(bp0 >> 3), bi0 = static_cast<int>(bp0 & 7u);
                    const int bo1 = static_cast<int>(bp1 >> 3), bi1 = static_cast<int>(bp1 & 7u);
                    const int bo2 = static_cast<int>(bp2 >> 3), bi2 = static_cast<int>(bp2 & 7u);
                    const int bo3 = static_cast<int>(bp3 >> 3), bi3 = static_cast<int>(bp3 & 7u);
                    const int k_s1 = k_bits, k_s2 = 2 * k_bits, k_s3 = 3 * k_bits;

                    float32x4_t t0 = vdupq_n_f32(0.0f), t1 = vdupq_n_f32(0.0f);
                    float32x4_t t2 = vdupq_n_f32(0.0f), t3 = vdupq_n_f32(0.0f);
                    float32x4_t t4 = vdupq_n_f32(0.0f), t5 = vdupq_n_f32(0.0f);
                    float32x4_t t6 = vdupq_n_f32(0.0f), t7 = vdupq_n_f32(0.0f);

                    for (int g = 0; g < n_groups; ++g) {
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                        float32x4_t a4 = vdupq_n_f32(0.0f), a5 = vdupq_n_f32(0.0f);
                        float32x4_t a6 = vdupq_n_f32(0.0f), a7 = vdupq_n_f32(0.0f);
                        const int k0 = g * group_size;
                        const int k1 = kiri_min(K, k0 + group_size);
                        const uint8_t* ptr = codes + tile_base + static_cast<size_t>(k0) * static_cast<size_t>(tb);
                        for (int k = k0; k < k1; ++k, ptr += tb) {
                            const float32x4_t vxk = vdupq_n_f32(x_f32[k]);
                            uint64_t wd0, wd1, wd2, wd3;
                            std::memcpy(&wd0, ptr + bo0, 8); wd0 >>= bi0;
                            std::memcpy(&wd1, ptr + bo1, 8); wd1 >>= bi1;
                            std::memcpy(&wd2, ptr + bo2, 8); wd2 >>= bi2;
                            std::memcpy(&wd3, ptr + bo3, 8); wd3 >>= bi3;
                            float32x4_t v0, v1;
                            trellis_load8_f32(lut_f32, uint32_t(wd0) & w_mask, uint32_t(wd0 >> k_s1) & w_mask,
                                              uint32_t(wd0 >> k_s2) & w_mask, uint32_t(wd0 >> k_s3) & w_mask, v0, v1);
                            a0 = vfmaq_f32(a0, vxk, v0);
                            a1 = vfmaq_f32(a1, vxk, v1);
                            trellis_load8_f32(lut_f32, uint32_t(wd1) & w_mask, uint32_t(wd1 >> k_s1) & w_mask,
                                              uint32_t(wd1 >> k_s2) & w_mask, uint32_t(wd1 >> k_s3) & w_mask, v0, v1);
                            a2 = vfmaq_f32(a2, vxk, v0);
                            a3 = vfmaq_f32(a3, vxk, v1);
                            trellis_load8_f32(lut_f32, uint32_t(wd2) & w_mask, uint32_t(wd2 >> k_s1) & w_mask,
                                              uint32_t(wd2 >> k_s2) & w_mask, uint32_t(wd2 >> k_s3) & w_mask, v0, v1);
                            a4 = vfmaq_f32(a4, vxk, v0);
                            a5 = vfmaq_f32(a5, vxk, v1);
                            trellis_load8_f32(lut_f32, uint32_t(wd3) & w_mask, uint32_t(wd3 >> k_s1) & w_mask,
                                              uint32_t(wd3 >> k_s2) & w_mask, uint32_t(wd3 >> k_s3) & w_mask, v0, v1);
                            a6 = vfmaq_f32(a6, vxk, v0);
                            a7 = vfmaq_f32(a7, vxk, v1);
                        }
                        // lut_f32 already includes kIh4Scale for ih4!
                        for (int r = 0; r < SUB_ROWS_M1; ++r) {
                            g_sc[r] = kiri::trellis::load_scale(scales, s_dtype, scale_row, sr_dtype, r0 + r, g, n_groups);
                        }
                        t0 = vfmaq_f32(t0, a0, vld1q_f32(g_sc +  0));
                        t1 = vfmaq_f32(t1, a1, vld1q_f32(g_sc +  4));
                        t2 = vfmaq_f32(t2, a2, vld1q_f32(g_sc +  8));
                        t3 = vfmaq_f32(t3, a3, vld1q_f32(g_sc + 12));
                        t4 = vfmaq_f32(t4, a4, vld1q_f32(g_sc + 16));
                        t5 = vfmaq_f32(t5, a5, vld1q_f32(g_sc + 20));
                        t6 = vfmaq_f32(t6, a6, vld1q_f32(g_sc + 24));
                        t7 = vfmaq_f32(t7, a7, vld1q_f32(g_sc + 28));
                    }
                    float* dst = out_f32 + r0;
                    if (b_f32 != nullptr) {
                        const float* bf = b_f32 + r0;
                        vst1q_f32(dst +  0, vaddq_f32(t0, vld1q_f32(bf +  0)));
                        vst1q_f32(dst +  4, vaddq_f32(t1, vld1q_f32(bf +  4)));
                        vst1q_f32(dst +  8, vaddq_f32(t2, vld1q_f32(bf +  8)));
                        vst1q_f32(dst + 12, vaddq_f32(t3, vld1q_f32(bf + 12)));
                        vst1q_f32(dst + 16, vaddq_f32(t4, vld1q_f32(bf + 16)));
                        vst1q_f32(dst + 20, vaddq_f32(t5, vld1q_f32(bf + 20)));
                        vst1q_f32(dst + 24, vaddq_f32(t6, vld1q_f32(bf + 24)));
                        vst1q_f32(dst + 28, vaddq_f32(t7, vld1q_f32(bf + 28)));
                    } else {
                        vst1q_f32(dst +  0, t0);
                        vst1q_f32(dst +  4, t1);
                        vst1q_f32(dst +  8, t2);
                        vst1q_f32(dst + 12, t3);
                        vst1q_f32(dst + 16, t4);
                        vst1q_f32(dst + 20, t5);
                        vst1q_f32(dst + 24, t6);
                        vst1q_f32(dst + 28, t7);
                    }
                    continue;
                }
#elif KIRI_AVX2
                const uint32_t last_bp = static_cast<uint32_t>(base_t + 12) * static_cast<uint32_t>(k_bits);
                const bool fast_32 = (rows == SUB_ROWS_M1) && (static_cast<int>(last_bp >> 3) + 8 <= tb);
                if (fast_32) {
                    const uint32_t bp0 = static_cast<uint32_t>(base_t +  0) * static_cast<uint32_t>(k_bits);
                    const uint32_t bp1 = static_cast<uint32_t>(base_t +  4) * static_cast<uint32_t>(k_bits);
                    const uint32_t bp2 = static_cast<uint32_t>(base_t +  8) * static_cast<uint32_t>(k_bits);
                    const uint32_t bp3 = last_bp;
                    const int bo0 = static_cast<int>(bp0 >> 3), bi0 = static_cast<int>(bp0 & 7u);
                    const int bo1 = static_cast<int>(bp1 >> 3), bi1 = static_cast<int>(bp1 & 7u);
                    const int bo2 = static_cast<int>(bp2 >> 3), bi2 = static_cast<int>(bp2 & 7u);
                    const int bo3 = static_cast<int>(bp3 >> 3), bi3 = static_cast<int>(bp3 & 7u);
                    const int k_s1 = k_bits, k_s2 = 2 * k_bits, k_s3 = 3 * k_bits;

                    __m256 t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps();
                    __m256 t2 = _mm256_setzero_ps(), t3 = _mm256_setzero_ps();

                    for (int g = 0; g < n_groups; ++g) {
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        const int k0 = g * group_size;
                        const int k1 = kiri_min(K, k0 + group_size);
                        const uint8_t* ptr = codes + tile_base + static_cast<size_t>(k0) * static_cast<size_t>(tb);
                        for (int k = k0; k < k1; ++k, ptr += tb) {
                            const __m256 vxk = _mm256_set1_ps(x_f32[k]);
                            uint64_t wd0, wd1, wd2, wd3;
                            std::memcpy(&wd0, ptr + bo0, 8); wd0 >>= bi0;
                            std::memcpy(&wd1, ptr + bo1, 8); wd1 >>= bi1;
                            std::memcpy(&wd2, ptr + bo2, 8); wd2 >>= bi2;
                            std::memcpy(&wd3, ptr + bo3, 8); wd3 >>= bi3;
                            if (use_ih4) {
                                a0 = _mm256_fmadd_ps(vxk, trellis_load8_avx2_i8(lut_i8, uint32_t(wd0)&w_mask, uint32_t(wd0>>k_s1)&w_mask, uint32_t(wd0>>k_s2)&w_mask, uint32_t(wd0>>k_s3)&w_mask), a0);
                                a1 = _mm256_fmadd_ps(vxk, trellis_load8_avx2_i8(lut_i8, uint32_t(wd1)&w_mask, uint32_t(wd1>>k_s1)&w_mask, uint32_t(wd1>>k_s2)&w_mask, uint32_t(wd1>>k_s3)&w_mask), a1);
                                a2 = _mm256_fmadd_ps(vxk, trellis_load8_avx2_i8(lut_i8, uint32_t(wd2)&w_mask, uint32_t(wd2>>k_s1)&w_mask, uint32_t(wd2>>k_s2)&w_mask, uint32_t(wd2>>k_s3)&w_mask), a2);
                                a3 = _mm256_fmadd_ps(vxk, trellis_load8_avx2_i8(lut_i8, uint32_t(wd3)&w_mask, uint32_t(wd3>>k_s1)&w_mask, uint32_t(wd3>>k_s2)&w_mask, uint32_t(wd3>>k_s3)&w_mask), a3);
                            } else {
                                a0 = _mm256_fmadd_ps(vxk, trellis_load8_avx2_f32(lut_f32, uint32_t(wd0)&w_mask, uint32_t(wd0>>k_s1)&w_mask, uint32_t(wd0>>k_s2)&w_mask, uint32_t(wd0>>k_s3)&w_mask), a0);
                                a1 = _mm256_fmadd_ps(vxk, trellis_load8_avx2_f32(lut_f32, uint32_t(wd1)&w_mask, uint32_t(wd1>>k_s1)&w_mask, uint32_t(wd1>>k_s2)&w_mask, uint32_t(wd1>>k_s3)&w_mask), a1);
                                a2 = _mm256_fmadd_ps(vxk, trellis_load8_avx2_f32(lut_f32, uint32_t(wd2)&w_mask, uint32_t(wd2>>k_s1)&w_mask, uint32_t(wd2>>k_s2)&w_mask, uint32_t(wd2>>k_s3)&w_mask), a2);
                                a3 = _mm256_fmadd_ps(vxk, trellis_load8_avx2_f32(lut_f32, uint32_t(wd3)&w_mask, uint32_t(wd3>>k_s1)&w_mask, uint32_t(wd3>>k_s2)&w_mask, uint32_t(wd3>>k_s3)&w_mask), a3);
                            }
                        }
                        for (int r = 0; r < SUB_ROWS_M1; ++r) {
                            float sc = kiri::trellis::load_scale(scales, s_dtype, scale_row, sr_dtype, r0 + r, g, n_groups);
                            if (use_ih4) sc *= kiri::trellis::kIh4Scale;
                            g_sc[r] = sc;
                        }
                        t0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(g_sc +  0), t0);
                        t1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(g_sc +  8), t1);
                        t2 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(g_sc + 16), t2);
                        t3 = _mm256_fmadd_ps(a3, _mm256_loadu_ps(g_sc + 24), t3);
                    }
                    float* dst = out_f32 + r0;
                    if (b_f32 != nullptr) {
                        const float* bf = b_f32 + r0;
                        _mm256_storeu_ps(dst +  0, _mm256_add_ps(t0, _mm256_loadu_ps(bf +  0)));
                        _mm256_storeu_ps(dst +  8, _mm256_add_ps(t1, _mm256_loadu_ps(bf +  8)));
                        _mm256_storeu_ps(dst + 16, _mm256_add_ps(t2, _mm256_loadu_ps(bf + 16)));
                        _mm256_storeu_ps(dst + 24, _mm256_add_ps(t3, _mm256_loadu_ps(bf + 24)));
                    } else {
                        _mm256_storeu_ps(dst +  0, t0);
                        _mm256_storeu_ps(dst +  8, t1);
                        _mm256_storeu_ps(dst + 16, t2);
                        _mm256_storeu_ps(dst + 24, t3);
                    }
                    continue;
                }
#endif
                std::memset(acc_m1, 0, static_cast<size_t>(rows) * sizeof(float));
                for (int g = 0; g < n_groups; ++g) {
                    std::memset(grp_m1, 0, static_cast<size_t>(rows) * sizeof(float));
                    const int k0 = g * group_size;
                    const int k1 = kiri_min(K, k0 + group_size);
                    for (int k = k0; k < k1; ++k) {
                        const float xk = x_f32[k];
                        const uint8_t* ptr = codes + tile_base + static_cast<size_t>(k) * static_cast<size_t>(tb);
#if KIRI_NEON
                        const float32x4_t vxk = vdupq_n_f32(xk);
#elif KIRI_AVX2
                        const __m256 vxk = _mm256_set1_ps(xk);
#endif
                        int t = 0;
                        for (; t < full_quads * 4; t += 4) {
                            const uint32_t bit_pos = static_cast<uint32_t>(base_t + t) * static_cast<uint32_t>(k_bits);
                            const int byte_off = static_cast<int>(bit_pos >> 3);
                            if (byte_off + 8 > tb) break;
                            uint32_t w0, w1, w2, w3;
                            trellis_extract4(ptr, byte_off, bit_pos & 7u, k_bits, w_mask, w0, w1, w2, w3);
                            const int r = t * 2;
#if KIRI_NEON
                            float32x4_t v0, v1;
                            trellis_load8_f32(lut_f32, w0, w1, w2, w3, v0, v1);
                            vst1q_f32(grp_m1 + r, vfmaq_f32(vld1q_f32(grp_m1 + r), vxk, v0));
                            vst1q_f32(grp_m1 + r + 4, vfmaq_f32(vld1q_f32(grp_m1 + r + 4), vxk, v1));
#elif KIRI_AVX2
                            __m256 v = use_ih4 ? trellis_load8_avx2_i8(lut_i8, w0, w1, w2, w3)
                                               : trellis_load8_avx2_f32(lut_f32, w0, w1, w2, w3);
                            _mm256_storeu_ps(grp_m1 + r, _mm256_fmadd_ps(vxk, v, _mm256_loadu_ps(grp_m1 + r)));
#else
                            if (use_ih4) {
                                grp_m1[r + 0] += xk * float(lut_i8[2u * w0 + 0u]);
                                grp_m1[r + 1] += xk * float(lut_i8[2u * w0 + 1u]);
                                grp_m1[r + 2] += xk * float(lut_i8[2u * w1 + 0u]);
                                grp_m1[r + 3] += xk * float(lut_i8[2u * w1 + 1u]);
                                grp_m1[r + 4] += xk * float(lut_i8[2u * w2 + 0u]);
                                grp_m1[r + 5] += xk * float(lut_i8[2u * w2 + 1u]);
                                grp_m1[r + 6] += xk * float(lut_i8[2u * w3 + 0u]);
                                grp_m1[r + 7] += xk * float(lut_i8[2u * w3 + 1u]);
                            } else {
                                grp_m1[r + 0] += xk * lut_f32[2u * w0 + 0u];
                                grp_m1[r + 1] += xk * lut_f32[2u * w0 + 1u];
                                grp_m1[r + 2] += xk * lut_f32[2u * w1 + 0u];
                                grp_m1[r + 3] += xk * lut_f32[2u * w1 + 1u];
                                grp_m1[r + 4] += xk * lut_f32[2u * w2 + 0u];
                                grp_m1[r + 5] += xk * lut_f32[2u * w2 + 1u];
                                grp_m1[r + 6] += xk * lut_f32[2u * w3 + 0u];
                                grp_m1[r + 7] += xk * lut_f32[2u * w3 + 1u];
                            }
#endif
                        }
                        for (; t < steps; ++t) {
                            const uint32_t w = kiri::trellis::extract_window(ptr, base_t + t, k_bits, w_mask);
                            const int i0 = 2 * t;
#if KIRI_NEON
                            grp_m1[i0] += xk * lut_f32[2u * w + 0u];
                            if (i0 + 1 < rows) grp_m1[i0 + 1] += xk * lut_f32[2u * w + 1u];
#else
                            const float u0 = use_ih4 ? float(lut_i8[2u * w + 0u]) : lut_f32[2u * w + 0u];
                            grp_m1[i0] += xk * u0;
                            if (i0 + 1 < rows) {
                                const float u1 = use_ih4 ? float(lut_i8[2u * w + 1u]) : lut_f32[2u * w + 1u];
                                grp_m1[i0 + 1] += xk * u1;
                            }
#endif
                        }
                    }
                    for (int r = 0; r < rows; ++r) {
                        float sc = kiri::trellis::load_scale(scales, s_dtype, scale_row, sr_dtype, r0 + r, g, n_groups);
#if !KIRI_NEON
                        if (use_ih4) sc *= kiri::trellis::kIh4Scale;
#endif
                        g_sc[r] = sc;
                    }
                    int r = 0;
#if KIRI_NEON
                    for (; r + 4 <= rows; r += 4) {
                        vst1q_f32(acc_m1 + r, vfmaq_f32(vld1q_f32(acc_m1 + r), vld1q_f32(grp_m1 + r), vld1q_f32(g_sc + r)));
                    }
#elif KIRI_AVX2
                    for (; r + 8 <= rows; r += 8) {
                        _mm256_storeu_ps(acc_m1 + r, _mm256_fmadd_ps(_mm256_loadu_ps(grp_m1 + r), _mm256_loadu_ps(g_sc + r), _mm256_loadu_ps(acc_m1 + r)));
                    }
#endif
                    for (; r < rows; ++r) acc_m1[r] += grp_m1[r] * g_sc[r];
                }
                float* dst = out_f32 + r0;
                if (b_f32 != nullptr) {
                    for (int r = 0; r < rows; ++r) dst[r] = acc_m1[r] + b_f32[r0 + r];
                } else {
                    std::memcpy(dst, acc_m1, static_cast<size_t>(rows) * sizeof(float));
                }
            } else {
                const int m_rows = M;
                std::vector<float> acc_dyn, grp_dyn;
                float* acc = (m_rows <= 15) ? acc_mn : (acc_dyn.resize(static_cast<size_t>(m_rows) * SUB_ROWS_MN), acc_dyn.data());
                float* grp = (m_rows <= 15) ? grp_mn : (grp_dyn.resize(static_cast<size_t>(m_rows) * SUB_ROWS_MN), grp_dyn.data());
                std::memset(acc, 0, static_cast<size_t>(m_rows) * SUB_ROWS_MN * sizeof(float));
                for (int g = 0; g < n_groups; ++g) {
                    std::memset(grp, 0, static_cast<size_t>(m_rows) * SUB_ROWS_MN * sizeof(float));
                    const int k0 = g * group_size;
                    const int k1 = kiri_min(K, k0 + group_size);
                    for (int k = k0; k < k1; ++k) {
                        const uint8_t* ptr = codes + tile_base + static_cast<size_t>(k) * static_cast<size_t>(tb);
                        int t = 0;
                        for (; t < full_quads * 4; t += 4) {
                            const uint32_t bit_pos = static_cast<uint32_t>(base_t + t) * static_cast<uint32_t>(k_bits);
                            const int byte_off = static_cast<int>(bit_pos >> 3);
                            if (byte_off + 8 > tb) break;
                            uint32_t w0, w1, w2, w3;
                            trellis_extract4(ptr, byte_off, bit_pos & 7u, k_bits, w_mask, w0, w1, w2, w3);
                            const int r = t * 2;
#if KIRI_NEON
                            float32x4_t v0, v1;
                            trellis_load8_f32(lut_f32, w0, w1, w2, w3, v0, v1);
                            for (int m = 0; m < m_rows; ++m) {
                                const float32x4_t vxm = vdupq_n_f32(x_f32[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)]);
                                float* gm = grp + static_cast<size_t>(m) * SUB_ROWS_MN + r;
                                vst1q_f32(gm, vfmaq_f32(vld1q_f32(gm), vxm, v0));
                                vst1q_f32(gm + 4, vfmaq_f32(vld1q_f32(gm + 4), vxm, v1));
                            }
#elif KIRI_AVX2
                            __m256 v = use_ih4 ? trellis_load8_avx2_i8(lut_i8, w0, w1, w2, w3)
                                               : trellis_load8_avx2_f32(lut_f32, w0, w1, w2, w3);
                            for (int m = 0; m < m_rows; ++m) {
                                const __m256 vxm = _mm256_set1_ps(x_f32[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)]);
                                float* gm = grp + static_cast<size_t>(m) * SUB_ROWS_MN + r;
                                _mm256_storeu_ps(gm, _mm256_fmadd_ps(vxm, v, _mm256_loadu_ps(gm)));
                            }
#else
                            float u[8];
                            if (use_ih4) {
                                u[0] = float(lut_i8[2u * w0 + 0u]); u[1] = float(lut_i8[2u * w0 + 1u]);
                                u[2] = float(lut_i8[2u * w1 + 0u]); u[3] = float(lut_i8[2u * w1 + 1u]);
                                u[4] = float(lut_i8[2u * w2 + 0u]); u[5] = float(lut_i8[2u * w2 + 1u]);
                                u[6] = float(lut_i8[2u * w3 + 0u]); u[7] = float(lut_i8[2u * w3 + 1u]);
                            } else {
                                u[0] = lut_f32[2u * w0 + 0u]; u[1] = lut_f32[2u * w0 + 1u];
                                u[2] = lut_f32[2u * w1 + 0u]; u[3] = lut_f32[2u * w1 + 1u];
                                u[4] = lut_f32[2u * w2 + 0u]; u[5] = lut_f32[2u * w2 + 1u];
                                u[6] = lut_f32[2u * w3 + 0u]; u[7] = lut_f32[2u * w3 + 1u];
                            }
                            for (int m = 0; m < m_rows; ++m) {
                                const float xmk = x_f32[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)];
                                float* gm = grp + static_cast<size_t>(m) * SUB_ROWS_MN + r;
                                for (int j = 0; j < 8; ++j) gm[j] += xmk * u[j];
                            }
#endif
                        }
                        for (; t < steps; ++t) {
                            const uint32_t w = kiri::trellis::extract_window(ptr, base_t + t, k_bits, w_mask);
#if KIRI_NEON
                            const float u0 = lut_f32[2u * w + 0u];
                            const float u1 = lut_f32[2u * w + 1u];
#else
                            const float u0 = use_ih4 ? float(lut_i8[2u * w + 0u]) : lut_f32[2u * w + 0u];
                            const float u1 = use_ih4 ? float(lut_i8[2u * w + 1u]) : lut_f32[2u * w + 1u];
#endif
                            const int i0 = 2 * t;
                            const bool has1 = (i0 + 1 < rows);
                            for (int m = 0; m < m_rows; ++m) {
                                const float xmk = x_f32[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)];
                                float* gm = grp + static_cast<size_t>(m) * SUB_ROWS_MN;
                                gm[i0] += xmk * u0;
                                if (has1) gm[i0 + 1] += xmk * u1;
                            }
                        }
                    }
                    for (int r = 0; r < rows; ++r) {
                        float sc = kiri::trellis::load_scale(scales, s_dtype, scale_row, sr_dtype, r0 + r, g, n_groups);
#if !KIRI_NEON
                        if (use_ih4) sc *= kiri::trellis::kIh4Scale;
#endif
                        g_sc[r] = sc;
                    }
                    for (int m = 0; m < m_rows; ++m) {
                        float* am = acc + static_cast<size_t>(m) * SUB_ROWS_MN;
                        const float* gm = grp + static_cast<size_t>(m) * SUB_ROWS_MN;
                        for (int r = 0; r < rows; ++r) am[r] += gm[r] * g_sc[r];
                    }
                }
                for (int m = 0; m < m_rows; ++m) {
                    float* dst = out_f32 + static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(r0);
                    const float* am = acc + static_cast<size_t>(m) * SUB_ROWS_MN;
                    if (b_f32 != nullptr) {
                        for (int r = 0; r < rows; ++r) dst[r] = am[r] + b_f32[r0 + r];
                    } else {
                        std::memcpy(dst, am, static_cast<size_t>(rows) * sizeof(float));
                    }
                }
            }
        }
    };

#if !defined(__wasm__)
    if (n_subs >= 2) {
        get_pool().parallel_for(n_subs, 1, run_subs);
    } else
#endif
    {
        run_subs(0, n_subs);
    }

    if (x_dtype != DT_F32) {
        store_out_from_f32(out_f32, out, x_dtype, mn);
    }
    return KIRI_OK;
} KIRI_CATCH_STATUS

KIRI_EXPORT int kiri_cpu_fwht_trellis_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const int8_t* fwht_signs, int fwht_block_size,
    const uint8_t* codes,
    const void* scales, int s_dtype,
    const void* scale_row, int sr_dtype,
    const void* bias, int b_dtype,
    void* out,
    int L, int k_bits, int tile_n, int group_size,
    int codebook_mode, uint32_t seed
) KIRI_ABI_TRY {
    using namespace kiri_cpu;
    if (!x || !fwht_signs || !codes || !scales || !out) return KIRI_ERR_INVALID_ARG;
    if (M <= 0 || N <= 0 || K <= 0 || fwht_block_size <= 0 || (K % fwht_block_size) != 0) {
        return KIRI_ERR_INVALID_ARG;
    }
    ScratchBuf& sb = active_scratch();
    const size_t mk = static_cast<size_t>(M) * static_cast<size_t>(K);
    float* x_f32 = nullptr;
    if (x_dtype == DT_F32) {
        x_f32 = const_cast<float*>(static_cast<const float*>(x));
    } else {
        x_f32 = ensure_vec(sb.x_f32, mk);
        if (!x_f32) return KIRI_ERR_OOM;
        load_params_f32(x, x_dtype, mk, 0.0f, false, x_f32, nullptr, KIRI_DT_NONE, 0, nullptr, nullptr, KIRI_DT_NONE, 0, nullptr);
    }
    float* x_rot = ensure_vec(sb.x_rot_f32, mk);
    if (!x_rot) return KIRI_ERR_OOM;
    int rc = kiri_cpu_fwht_block(x_f32, fwht_signs, x_rot, M, K, K, K, fwht_block_size, 0, DT_F32);
    if (rc != 0) return rc;

    float* out_f32 = (x_dtype == DT_F32) ? static_cast<float*>(out) : ensure_vec(sb.out_f32, static_cast<size_t>(M) * static_cast<size_t>(N));
    if (!out_f32) return KIRI_ERR_OOM;
    rc = kiri_cpu_trellis_linear(
        M, N, K, x_rot, DT_F32, codes, scales, s_dtype, scale_row, sr_dtype,
        bias, b_dtype, out_f32, L, k_bits, tile_n, group_size, codebook_mode, seed
    );
    if (rc != 0) return rc;
    if (x_dtype != DT_F32) {
        store_out_from_f32(out_f32, out, x_dtype, static_cast<size_t>(M) * static_cast<size_t>(N));
    }
    return KIRI_OK;
} KIRI_CATCH_STATUS

} // extern "C"

namespace kiri_cpu {
#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
// Schedule all slices in a single pool job. The ranges given to a worker
// can span multiple projections, including projections with different N.
template<bool W4>
static int horizontal_gemv_avx2(
    int K, int gs, const float* x, int s_dtype, int count, const int* widths,
    const LinearWeights* weights, uint8_t* const* outputs
) {
    const float* xe = x;
    float* xo = nullptr;
    if constexpr (W4) {
        ScratchBuf& sb = active_scratch();
        auto* even = ensure_vec(sb.x_even, K / 2);
        xo = ensure_vec(sb.x_odd, K / 2);
        if (!even || !xo) return KIRI_ERR_OOM;
        prepare_x_split_w4(x, 1, K, even, xo);
        xe = even;
    }
    constexpr int pack = W4 ? 2 : 1;
    const int ng = 1 + (K - 1) / gs;
    int blocks = 0;
    for (int i = 0; i < count; ++i) blocks += widths[i] / 4;
    get_pool().parallel_for(blocks, 16, [&](int begin, int end) {
        for (int i = 0; i < count && end > 0; ++i) {
            const int n = widths[i] / 4;
            if (begin < n) {
                const int last = kiri_min(end, n);
                const auto& w = weights[i];
                auto* out = reinterpret_cast<float*>(outputs[i]);
                if (s_dtype == DT_F16)
                    quant_gemv_range_avx2<W4,DT_F16>(begin, last, K / pack, gs / pack, ng,
                        w.qweight, w.scales, nullptr, xe, xo, out);
                else
                    quant_gemv_range_avx2<W4,DT_F32>(begin, last, K / pack, gs / pack, ng,
                        w.qweight, w.scales, nullptr, xe, xo, out);
            }
            begin = begin > n ? begin - n : 0;
            end -= n;
        }
    });
    return KIRI_OK;
}
#endif

// Pass D groups bias-free symmetric projections. Reuse the input conversion
// and even/odd split, keeping the projections' original weight and output
// ranges instead of materializing concatenated tensors.
int horizontal_linear(
    bool w4, int M, int K, int group_size, const void* x, int x_dtype, int s_dtype,
    int count, const int* widths, const LinearWeights* weights, uint8_t* const* outputs
) {
#if (KIRI_AVX2 && (defined(__F16C__) || defined(_MSC_VER))) || KIRI_AUTO_AVX2
    const int gs = group_size > 0 ? kiri_min(group_size, K) : K;
    if (M == 1 && use_avx2 && (s_dtype == DT_F16 || s_dtype == DT_F32) &&
        (K | gs) % (w4 ? 16 : 8) == 0) {
        bool aligned = true;
        for (int i = 0; i < count; ++i) aligned &= widths[i] % 4 == 0;
        if (aligned) {
            const auto* xf = static_cast<const float*>(x);
#if defined(KIRI_HAVE_VNNI)
            if (w4 ? try_vnni<true>(K, gs, x, x_dtype, s_dtype, count, widths, weights, outputs)
                   : try_vnni<false>(K, gs, x, x_dtype, s_dtype, count, widths, weights, outputs)) return KIRI_OK;
#endif
            if (x_dtype == DT_F32) {
                return w4 ? horizontal_gemv_avx2<true>(K, gs, xf, s_dtype, count, widths, weights, outputs)
                          : horizontal_gemv_avx2<false>(K, gs, xf, s_dtype, count, widths, weights, outputs);
            }
        }
    }
#endif
    for (int i = 0; i < count; ++i) {
        const auto& w = weights[i];
        const int rc = w4
#if defined(__wasm__)
            ? wasm_linear<true>(kiri_cpu_w4_linear_impl, M, widths[i], K, x, x_dtype, w.qweight,
                                w.scales, s_dtype, nullptr, DT_NONE, nullptr, DT_NONE,
                                outputs[i], group_size, 1, i != 0)
            : wasm_linear<false>(kiri_cpu_w8_linear_impl, M, widths[i], K, x, x_dtype,
                                 reinterpret_cast<const int8_t*>(w.qweight), w.scales, s_dtype,
                                 nullptr, DT_NONE, nullptr, DT_NONE, outputs[i], group_size, 1, i != 0);
#else
            ? kiri_cpu_w4_linear_impl(M, widths[i], K, x, x_dtype, w.qweight, w.scales, s_dtype,
                                      nullptr, DT_NONE, nullptr, DT_NONE, outputs[i], group_size, 1, i != 0)
            : kiri_cpu_w8_linear_impl(M, widths[i], K, x, x_dtype,
                                      reinterpret_cast<const int8_t*>(w.qweight), w.scales, s_dtype,
                                      nullptr, DT_NONE, nullptr, DT_NONE, outputs[i], group_size, 1, i != 0);
#endif
        if (rc != KIRI_OK) return rc;
    }
    return KIRI_OK;
}
} // namespace kiri_cpu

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
