#pragma once

/*
 * kiri_wasm_compat.hpp — Freestanding C++20 compatibility layer for WASM32.
 *
 * On native targets (!defined(__wasm__)), all aliases map directly to standard
 * C++20 STL containers, algorithms, and <cmath> with zero runtime overhead.
 *
 * On WASM32 (defined(__wasm__)), provides zero-import freestanding containers,
 * string/number parsing, sorting, and FP64-backed math backed solely by
 * `kiri_wasm_alloc` / `kiri_wasm_free` and LLVM WASM builtins.
 */

#if !defined(__wasm__)

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kiri {

template <typename T> using Vec = std::vector<T>;
using Str = std::string;
using StrView = std::string_view;
template <typename K, typename V> using Map = std::unordered_map<K, V>;
template <typename T> using Set = std::set<T>;
template <typename A, typename B> using Pair = std::pair<A, B>;
template <typename T, size_t N> using Arr = std::array<T, N>;

template <typename T>
constexpr std::remove_reference_t<T>&& move_val(T&& x) noexcept {
    return static_cast<std::remove_reference_t<T>&&>(x);
}
using std::swap;

template <typename T> inline T min_val(const T& a, const T& b) { return std::min(a, b); }
template <typename T> inline T max_val(const T& a, const T& b) { return std::max(a, b); }
template <typename T> inline T clamp_val(const T& v, const T& lo, const T& hi) { return std::clamp(v, lo, hi); }

template <typename It>
inline void sort_range(It first, It last) {
    std::sort(first, last);
}

template <typename It, typename Cmp>
inline void sort_range(It first, It last, Cmp cmp) {
    std::sort(first, last, cmp);
}

inline Str to_str(int v) { return std::to_string(v); }
inline Str to_str(long v) { return std::to_string(v); }
inline Str to_str(long long v) { return std::to_string(v); }
inline Str to_str(unsigned int v) { return std::to_string(v); }
inline Str to_str(unsigned long v) { return std::to_string(v); }
inline Str to_str(unsigned long long v) { return std::to_string(v); }

inline bool parse_i64(StrView tok, int64_t& out) {
    int64_t iv = 0;
    auto res = std::from_chars(tok.data(), tok.data() + tok.size(), iv);
    if (res.ec == std::errc() && res.ptr == tok.data() + tok.size()) {
        out = iv;
        return true;
    }
    return false;
}

inline bool parse_f64(StrView tok, double& out) {
    std::string tmp(tok);
    char* endptr = nullptr;
    double dv = std::strtod(tmp.c_str(), &endptr);
    if (endptr != tmp.c_str() + tmp.size()) {
        return false;
    }
    out = dv;
    return true;
}

inline constexpr float inf_f32() { return std::numeric_limits<float>::infinity(); }
inline constexpr int max_int() { return std::numeric_limits<int>::max(); }
inline constexpr int64_t max_int64() { return std::numeric_limits<int64_t>::max(); }
inline constexpr size_t max_size_t() { return std::numeric_limits<size_t>::max(); }

inline void* mem_copy(void* dst, const void* src, size_t n) { return std::memcpy(dst, src, n); }
inline void* mem_move(void* dst, const void* src, size_t n) { return std::memmove(dst, src, n); }
inline void* mem_set(void* dst, int c, size_t n) { return std::memset(dst, c, n); }
inline int mem_cmp(const void* a, const void* b, size_t n) { return std::memcmp(a, b, n); }

namespace math {
inline float sqrt(float x) { return std::sqrt(x); }
inline double sqrt(double x) { return std::sqrt(x); }
inline float exp(float x) { return std::exp(x); }
inline double exp(double x) { return std::exp(x); }
inline float log(float x) { return std::log(x); }
inline double log(double x) { return std::log(x); }
inline float pow(float a, float b) { return std::pow(a, b); }
inline double pow(double a, double b) { return std::pow(a, b); }
inline double cos(double x) { return std::cos(x); }
inline double sin(double x) { return std::sin(x); }
inline float tanh(float x) { return std::tanh(x); }
inline float erf(float x) { return std::erf(x); }
inline float fabs(float x) { return std::fabs(x); }
inline double fabs(double x) { return std::fabs(x); }
inline float round(float x) { return std::round(x); }
inline double floor(double x) { return std::floor(x); }
inline float trunc(float x) { return std::trunc(x); }
} // namespace math

} // namespace kiri

#else // defined(__wasm__)

#include <stddef.h>
#include <stdint.h>
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

extern "C" {
uint32_t kiri_wasm_alloc(uint32_t bytes);
void kiri_wasm_free(uint32_t ptr);
uint64_t kiri_wasm_alloc_count(void);
}

// Placement new for freestanding WASM32
inline void* operator new(size_t, void* p) noexcept { return p; }
inline void operator delete(void*, void*) noexcept {}

namespace std {
template <class T>
class initializer_list {
    const T* begin_;
    size_t size_;
    constexpr initializer_list(const T* b, size_t s) noexcept : begin_(b), size_(s) {}
public:
    using value_type = T;
    using reference = const T&;
    using const_reference = const T&;
    using size_type = size_t;
    using iterator = const T*;
    using const_iterator = const T*;
    constexpr initializer_list() noexcept : begin_(nullptr), size_(0) {}
    constexpr size_t size() const noexcept { return size_; }
    constexpr const T* begin() const noexcept { return begin_; }
    constexpr const T* end() const noexcept { return begin_ + size_; }
};
} // namespace std

namespace kiri {

template <typename T> struct remove_ref { using type = T; };
template <typename T> struct remove_ref<T&> { using type = T; };
template <typename T> struct remove_ref<T&&> { using type = T; };
template <typename T> using remove_ref_t = typename remove_ref<T>::type;

template <typename T>
constexpr remove_ref_t<T>&& move_val(T&& x) noexcept {
    return static_cast<remove_ref_t<T>&&>(x);
}

template <typename T>
constexpr T&& forward(remove_ref_t<T>& x) noexcept {
    return static_cast<T&&>(x);
}

template <typename T>
constexpr T&& forward(remove_ref_t<T>&& x) noexcept {
    return static_cast<T&&>(x);
}

template <typename T>
inline void swap(T& a, T& b) noexcept {
    T tmp = move_val(a);
    a = move_val(b);
    b = move_val(tmp);
}

template <typename T>
inline T min_val(const T& a, const T& b) { return (a < b) ? a : b; }

template <typename T>
inline T max_val(const T& a, const T& b) { return (b < a) ? a : b; }

template <typename T>
inline T clamp_val(const T& v, const T& lo, const T& hi) {
    return (v < lo) ? lo : ((hi < v) ? hi : v);
}

inline constexpr float inf_f32() { return __builtin_inff(); }
inline constexpr int max_int() { return 0x7FFFFFFF; }
inline constexpr int64_t max_int64() { return 0x7FFFFFFFFFFFFFFFLL; }
inline constexpr size_t max_size_t() { return ~static_cast<size_t>(0); }

inline void* mem_copy(void* dst, const void* src, size_t n) {
    if (n == 0) return dst;
    return __builtin_memcpy(dst, src, n);
}

inline void* mem_move(void* dst, const void* src, size_t n) {
    if (n == 0 || dst == src) return dst;
    uint8_t* d = static_cast<uint8_t*>(dst);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    if (d < s) {
        for (size_t i = 0; i < n; ++i) d[i] = s[i];
    } else {
        for (size_t i = n; i > 0; --i) d[i - 1] = s[i - 1];
    }
    return dst;
}

inline void* mem_set(void* dst, int c, size_t n) {
    if (n == 0) return dst;
    return __builtin_memset(dst, c, n);
}

inline int mem_cmp(const void* a, const void* b, size_t n) {
    const uint8_t* pa = static_cast<const uint8_t*>(a);
    const uint8_t* pb = static_cast<const uint8_t*>(b);
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] != pb[i]) return static_cast<int>(pa[i]) - static_cast<int>(pb[i]);
    }
    return 0;
}

inline size_t c_strlen(const char* s) {
    if (!s) return 0;
    size_t n = 0;
    while (s[n] != '\0') ++n;
    return n;
}

// =========================================================================
// Freestanding Heapsort (O(N log N) worst-case, zero recursion, zero alloc)
// =========================================================================

template <typename It, typename Cmp>
inline void sort_range(It first, It last, Cmp cmp) {
    if (first >= last) return;
    size_t n = static_cast<size_t>(last - first);
    if (n <= 1) return;

    auto sift_down = [&](size_t start, size_t end) {
        size_t root = start;
        while (root * 2 + 1 < end) {
            size_t child = root * 2 + 1;
            size_t sw = root;
            if (cmp(first[sw], first[child])) sw = child;
            if (child + 1 < end && cmp(first[sw], first[child + 1])) sw = child + 1;
            if (sw == root) return;
            swap(first[root], first[sw]);
            root = sw;
        }
    };

    for (size_t start = n / 2; start > 0; --start) {
        sift_down(start - 1, n);
    }
    for (size_t end = n - 1; end > 0; --end) {
        swap(first[0], first[end]);
        sift_down(0, end);
    }
}

template <typename It>
inline void sort_range(It first, It last) {
    sort_range(first, last, [](const auto& a, const auto& b) { return a < b; });
}

// =========================================================================
// Freestanding Arr<T, N> & Pair<A, B>
// =========================================================================

template <typename T, size_t N>
struct Arr {
    T elems[N];

    constexpr T& operator[](size_t i) { return elems[i]; }
    constexpr const T& operator[](size_t i) const { return elems[i]; }
    constexpr size_t size() const { return N; }
    constexpr T* data() { return elems; }
    constexpr const T* data() const { return elems; }
    constexpr T* begin() { return elems; }
    constexpr T* end() { return elems + N; }
    constexpr const T* begin() const { return elems; }
    constexpr const T* end() const { return elems + N; }

    void fill(const T& val) {
        for (size_t i = 0; i < N; ++i) elems[i] = val;
    }
};

template <typename A, typename B>
struct Pair {
    A first;
    B second;

    Pair() : first(), second() {}
    Pair(const A& a, const B& b) : first(a), second(b) {}
    Pair(A&& a, B&& b) : first(move_val(a)), second(move_val(b)) {}
    Pair(const A& a, B&& b) : first(a), second(move_val(b)) {}
    Pair(A&& a, const B& b) : first(move_val(a)), second(b) {}

    bool operator<(const Pair& o) const {
        if (first < o.first) return true;
        if (o.first < first) return false;
        return second < o.second;
    }
};

// =========================================================================
// Freestanding StrView & Str
// =========================================================================

class Str;

class StrView {
public:
    static constexpr size_t npos = ~static_cast<size_t>(0);

    constexpr StrView() noexcept : data_(nullptr), size_(0) {}
    constexpr StrView(const char* s, size_t n) noexcept : data_(s), size_(n) {}
    StrView(const char* s) noexcept : data_(s), size_(c_strlen(s)) {}
    StrView(const Str& s) noexcept;

    constexpr const char* data() const noexcept { return data_; }
    constexpr size_t size() const noexcept { return size_; }
    constexpr bool empty() const noexcept { return size_ == 0; }
    constexpr char operator[](size_t i) const noexcept { return data_[i]; }

    constexpr StrView substr(size_t pos, size_t count = npos) const noexcept {
        if (pos >= size_) return StrView(data_ + size_, 0);
        size_t r = size_ - pos;
        if (count < r) r = count;
        return StrView(data_ + pos, r);
    }

    bool operator==(StrView o) const noexcept {
        if (size_ != o.size_) return false;
        if (size_ == 0) return true;
        return mem_cmp(data_, o.data_, size_) == 0;
    }
    bool operator!=(StrView o) const noexcept { return !(*this == o); }
    bool operator==(const char* s) const noexcept { return *this == StrView(s); }
    bool operator!=(const char* s) const noexcept { return !(*this == s); }

private:
    const char* data_;
    size_t size_;
};

class Str {
public:
    Str() noexcept : data_(nullptr), size_(0), cap_(0) {}

    Str(const char* s) : data_(nullptr), size_(0), cap_(0) {
        if (s) assign(s, c_strlen(s));
    }

    Str(const char* s, size_t n) : data_(nullptr), size_(0), cap_(0) {
        if (s && n > 0) assign(s, n);
    }

    Str(size_t n, char c) : data_(nullptr), size_(0), cap_(0) {
        if (n > 0) {
            reserve(n);
            mem_set(data_, static_cast<unsigned char>(c), n);
            size_ = n;
            data_[size_] = '\0';
        }
    }

    explicit Str(StrView sv) : data_(nullptr), size_(0), cap_(0) {
        if (!sv.empty()) assign(sv.data(), sv.size());
    }

    Str(const Str& o) : data_(nullptr), size_(0), cap_(0) {
        if (o.size_ > 0) assign(o.data_, o.size_);
    }

    Str(Str&& o) noexcept : data_(o.data_), size_(o.size_), cap_(o.cap_) {
        o.data_ = nullptr;
        o.size_ = 0;
        o.cap_ = 0;
    }

    ~Str() {
        if (data_) {
            kiri_wasm_free(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(data_)));
        }
    }

    Str& operator=(const Str& o) {
        if (this != &o) {
            assign(o.data_, o.size_);
        }
        return *this;
    }

    Str& operator=(Str&& o) noexcept {
        if (this != &o) {
            if (data_) kiri_wasm_free(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(data_)));
            data_ = o.data_;
            size_ = o.size_;
            cap_ = o.cap_;
            o.data_ = nullptr;
            o.size_ = 0;
            o.cap_ = 0;
        }
        return *this;
    }

    Str& operator=(const char* s) {
        if (s) assign(s, c_strlen(s));
        else clear();
        return *this;
    }

    void assign(const char* s, size_t n) {
        if (n == 0 || !s) {
            clear();
            return;
        }
        reserve(n);
        mem_copy(data_, s, n);
        size_ = n;
        data_[size_] = '\0';
    }

    void reserve(size_t need) {
        if (need <= cap_) return;
        size_t new_cap = cap_ > 0 ? cap_ * 2 : 32;
        if (new_cap < need) new_cap = need;
        uint32_t ptr = kiri_wasm_alloc(static_cast<uint32_t>(new_cap + 1));
        if (ptr == 0) return;
        char* nd = reinterpret_cast<char*>(static_cast<uintptr_t>(ptr));
        if (size_ > 0 && data_) {
            mem_copy(nd, data_, size_);
        }
        nd[size_] = '\0';
        if (data_) kiri_wasm_free(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(data_)));
        data_ = nd;
        cap_ = new_cap;
    }

    void clear() noexcept {
        size_ = 0;
        if (data_) data_[0] = '\0';
    }

    void push_back(char c) {
        if (size_ + 1 > cap_) reserve(size_ + 1);
        if (!data_) return;
        data_[size_++] = c;
        data_[size_] = '\0';
    }

    void append(const char* s, size_t n) {
        if (!s || n == 0) return;
        if (size_ + n > cap_) reserve(size_ + n);
        if (!data_) return;
        mem_copy(data_ + size_, s, n);
        size_ += n;
        data_[size_] = '\0';
    }

    Str& operator+=(char c) { push_back(c); return *this; }
    Str& operator+=(const char* s) { if (s) append(s, c_strlen(s)); return *this; }
    Str& operator+=(StrView sv) { append(sv.data(), sv.size()); return *this; }
    Str& operator+=(const Str& o) { append(o.data_, o.size_); return *this; }

    const char* c_str() const noexcept { return data_ ? data_ : ""; }
    const char* data() const noexcept { return data_ ? data_ : ""; }
    char* data() noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    size_t length() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    char& operator[](size_t i) noexcept { return data_[i]; }
    const char& operator[](size_t i) const noexcept { return data_[i]; }

    bool operator==(const Str& o) const noexcept {
        return StrView(*this) == StrView(o);
    }
    bool operator!=(const Str& o) const noexcept { return !(*this == o); }
    bool operator==(const char* s) const noexcept { return StrView(*this) == StrView(s); }
    bool operator!=(const char* s) const noexcept { return !(*this == s); }
    bool operator==(StrView sv) const noexcept { return StrView(*this) == sv; }
    bool operator!=(StrView sv) const noexcept { return !(*this == sv); }

private:
    char* data_;
    size_t size_;
    size_t cap_;
};

inline StrView::StrView(const Str& s) noexcept : data_(s.data()), size_(s.size()) {}

inline Str operator+(const Str& a, const Str& b) {
    Str r;
    r.reserve(a.size() + b.size());
    r += a;
    r += b;
    return r;
}

inline Str operator+(const Str& a, const char* b) {
    size_t bl = c_strlen(b);
    Str r;
    r.reserve(a.size() + bl);
    r += a;
    r.append(b, bl);
    return r;
}

inline Str operator+(const char* a, const Str& b) {
    size_t al = c_strlen(a);
    Str r;
    r.reserve(al + b.size());
    r.append(a, al);
    r += b;
    return r;
}

inline Str operator+(const Str& a, char c) {
    Str r;
    r.reserve(a.size() + 1);
    r += a;
    r.push_back(c);
    return r;
}

inline bool operator==(const char* a, const Str& b) noexcept { return b == a; }
inline bool operator!=(const char* a, const Str& b) noexcept { return b != a; }
inline bool operator==(StrView a, const Str& b) noexcept { return a == StrView(b); }
inline bool operator!=(StrView a, const Str& b) noexcept { return a != StrView(b); }

// =========================================================================
// Freestanding Vec<T> (Handles Non-Trivial Types Cleanly)
// =========================================================================

template <typename T>
class Vec {
public:
    Vec() noexcept : data_(nullptr), size_(0), cap_(0) {}

    explicit Vec(size_t n) : data_(nullptr), size_(0), cap_(0) {
        resize(n);
    }

    Vec(size_t n, const T& val) : data_(nullptr), size_(0), cap_(0) {
        resize(n, val);
    }

    Vec(const Vec& o) : data_(nullptr), size_(0), cap_(0) {
        if (o.size_ > 0) {
            reserve(o.size_);
            for (size_t i = 0; i < o.size_; ++i) {
                new (data_ + i) T(o.data_[i]);
            }
            size_ = o.size_;
        }
    }

    Vec(Vec&& o) noexcept : data_(o.data_), size_(o.size_), cap_(o.cap_) {
        o.data_ = nullptr;
        o.size_ = 0;
        o.cap_ = 0;
    }

    ~Vec() {
        clear();
        if (data_) {
            kiri_wasm_free(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(data_)));
        }
    }

    Vec& operator=(const Vec& o) {
        if (this != &o) {
            clear();
            if (o.size_ > 0) {
                reserve(o.size_);
                for (size_t i = 0; i < o.size_; ++i) {
                    new (data_ + i) T(o.data_[i]);
                }
                size_ = o.size_;
            }
        }
        return *this;
    }

    Vec& operator=(Vec&& o) noexcept {
        if (this != &o) {
            clear();
            if (data_) kiri_wasm_free(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(data_)));
            data_ = o.data_;
            size_ = o.size_;
            cap_ = o.cap_;
            o.data_ = nullptr;
            o.size_ = 0;
            o.cap_ = 0;
        }
        return *this;
    }

    void clear() noexcept {
        for (size_t i = 0; i < size_; ++i) {
            data_[i].~T();
        }
        size_ = 0;
    }

    void reserve(size_t need) {
        if (need <= cap_) return;
        size_t new_cap = cap_ > 0 ? cap_ * 2 : 8;
        if (new_cap < need) new_cap = need;
        uint32_t ptr = kiri_wasm_alloc(static_cast<uint32_t>(new_cap * sizeof(T)));
        if (ptr == 0) return;
        T* nd = reinterpret_cast<T*>(static_cast<uintptr_t>(ptr));
        for (size_t i = 0; i < size_; ++i) {
            new (nd + i) T(move_val(data_[i]));
            data_[i].~T();
        }
        if (data_) kiri_wasm_free(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(data_)));
        data_ = nd;
        cap_ = new_cap;
    }

    void resize(size_t n) {
        if (n < size_) {
            for (size_t i = n; i < size_; ++i) data_[i].~T();
            size_ = n;
        } else if (n > size_) {
            reserve(n);
            for (size_t i = size_; i < n; ++i) new (data_ + i) T();
            size_ = n;
        }
    }

    void resize(size_t n, const T& val) {
        if (n < size_) {
            for (size_t i = n; i < size_; ++i) data_[i].~T();
            size_ = n;
        } else if (n > size_) {
            reserve(n);
            for (size_t i = size_; i < n; ++i) new (data_ + i) T(val);
            size_ = n;
        }
    }

    void assign(const T* first, const T* last) {
        clear();
        if (!first || last <= first) return;
        size_t n = static_cast<size_t>(last - first);
        reserve(n);
        for (size_t i = 0; i < n; ++i) new (data_ + i) T(first[i]);
        size_ = n;
    }

    void push_back(const T& val) {
        if (size_ == cap_) reserve(size_ + 1);
        new (data_ + size_) T(val);
        ++size_;
    }

    void push_back(T&& val) {
        if (size_ == cap_) reserve(size_ + 1);
        new (data_ + size_) T(move_val(val));
        ++size_;
    }

    template <typename... Args>
    T& emplace_back(Args&&... args) {
        if (size_ == cap_) reserve(size_ + 1);
        T* p = new (data_ + size_) T(forward<Args>(args)...);
        ++size_;
        return *p;
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return cap_; }
    bool empty() const noexcept { return size_ == 0; }
    T& operator[](size_t i) noexcept { return data_[i]; }
    const T& operator[](size_t i) const noexcept { return data_[i]; }
    T& front() noexcept { return data_[0]; }
    const T& front() const noexcept { return data_[0]; }
    T& back() noexcept { return data_[size_ - 1]; }
    const T& back() const noexcept { return data_[size_ - 1]; }
    T* begin() noexcept { return data_; }
    T* end() noexcept { return data_ + size_; }
    const T* begin() const noexcept { return data_; }
    const T* end() const noexcept { return data_ + size_; }

private:
    T* data_;
    size_t size_;
    size_t cap_;
};

// =========================================================================
// Freestanding Hash Map<K, V> (Open Addressing, Power-of-2 Table)
// =========================================================================

inline uint32_t hash_key(int32_t k) noexcept {
    uint32_t x = static_cast<uint32_t>(k);
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline uint32_t hash_key(int64_t k) noexcept {
    uint64_t x = static_cast<uint64_t>(k);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return static_cast<uint32_t>(x);
}

inline uint32_t hash_key(StrView sv) noexcept {
    uint32_t h = 2166136261u;
    const char* p = sv.data();
    size_t n = sv.size();
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint8_t>(p[i]);
        h *= 16777619u;
    }
    return h;
}

inline uint32_t hash_key(const Str& s) noexcept {
    return hash_key(StrView(s));
}

inline uint32_t hash_key(const char* s) noexcept {
    return hash_key(StrView(s));
}

template <typename K, typename V>
class Map {
public:
    struct Slot {
        uint8_t used = 0;
        Pair<K, V> kv;
    };

    class Iterator {
    public:
        Iterator(Slot* s, size_t idx, size_t cap) : slots_(s), idx_(idx), cap_(cap) {
            advance_to_used();
        }
        Pair<K, V>& operator*() const { return slots_[idx_].kv; }
        Pair<K, V>* operator->() const { return &slots_[idx_].kv; }
        Iterator& operator++() { ++idx_; advance_to_used(); return *this; }
        bool operator==(const Iterator& o) const { return idx_ == o.idx_; }
        bool operator!=(const Iterator& o) const { return idx_ != o.idx_; }
    private:
        void advance_to_used() {
            while (idx_ < cap_ && !slots_[idx_].used) ++idx_;
        }
        Slot* slots_;
        size_t idx_;
        size_t cap_;
    };

    class ConstIterator {
    public:
        ConstIterator(const Slot* s, size_t idx, size_t cap) : slots_(s), idx_(idx), cap_(cap) {
            advance_to_used();
        }
        const Pair<K, V>& operator*() const { return slots_[idx_].kv; }
        const Pair<K, V>* operator->() const { return &slots_[idx_].kv; }
        ConstIterator& operator++() { ++idx_; advance_to_used(); return *this; }
        bool operator==(const ConstIterator& o) const { return idx_ == o.idx_; }
        bool operator!=(const ConstIterator& o) const { return idx_ != o.idx_; }
    private:
        void advance_to_used() {
            while (idx_ < cap_ && !slots_[idx_].used) ++idx_;
        }
        const Slot* slots_;
        size_t idx_;
        size_t cap_;
    };

    Map() noexcept : slots_(nullptr), size_(0), cap_(0) {}

    Map(const Map& o) : slots_(nullptr), size_(0), cap_(0) {
        if (o.size_ > 0) {
            rehash(o.cap_);
            for (size_t i = 0; i < o.cap_; ++i) {
                if (o.slots_[i].used) {
                    (*this)[o.slots_[i].kv.first] = o.slots_[i].kv.second;
                }
            }
        }
    }

    Map(Map&& o) noexcept : slots_(o.slots_), size_(o.size_), cap_(o.cap_) {
        o.slots_ = nullptr;
        o.size_ = 0;
        o.cap_ = 0;
    }

    ~Map() { destroy_table(); }

    Map& operator=(const Map& o) {
        if (this != &o) {
            clear();
            if (o.size_ > 0) {
                reserve(o.size_);
                for (size_t i = 0; i < o.cap_; ++i) {
                    if (o.slots_[i].used) {
                        (*this)[o.slots_[i].kv.first] = o.slots_[i].kv.second;
                    }
                }
            }
        }
        return *this;
    }

    Map& operator=(Map&& o) noexcept {
        if (this != &o) {
            destroy_table();
            slots_ = o.slots_;
            size_ = o.size_;
            cap_ = o.cap_;
            o.slots_ = nullptr;
            o.size_ = 0;
            o.cap_ = 0;
        }
        return *this;
    }

    void clear() noexcept {
        if (slots_) {
            for (size_t i = 0; i < cap_; ++i) {
                if (slots_[i].used) {
                    slots_[i].kv.~Pair<K, V>();
                    slots_[i].used = 0;
                }
            }
        }
        size_ = 0;
    }

    void reserve(size_t count) {
        size_t need = 16;
        while (need * 2 < count * 3 + 4) need <<= 1;
        if (need > cap_) rehash(need);
    }

    size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    Iterator begin() noexcept { return Iterator(slots_, 0, cap_); }
    Iterator end() noexcept { return Iterator(slots_, cap_, cap_); }
    ConstIterator begin() const noexcept { return ConstIterator(slots_, 0, cap_); }
    ConstIterator end() const noexcept { return ConstIterator(slots_, cap_, cap_); }

    template <typename KeyLike>
    Iterator find(const KeyLike& key) noexcept {
        if (size_ == 0 || cap_ == 0) return end();
        size_t mask = cap_ - 1;
        size_t idx = static_cast<size_t>(hash_key(key)) & mask;
        for (size_t probe = 0; probe < cap_; ++probe) {
            if (!slots_[idx].used) return end();
            if (slots_[idx].kv.first == key) return Iterator(slots_, idx, cap_);
            idx = (idx + 1) & mask;
        }
        return end();
    }

    template <typename KeyLike>
    ConstIterator find(const KeyLike& key) const noexcept {
        if (size_ == 0 || cap_ == 0) return end();
        size_t mask = cap_ - 1;
        size_t idx = static_cast<size_t>(hash_key(key)) & mask;
        for (size_t probe = 0; probe < cap_; ++probe) {
            if (!slots_[idx].used) return end();
            if (slots_[idx].kv.first == key) return ConstIterator(slots_, idx, cap_);
            idx = (idx + 1) & mask;
        }
        return end();
    }

    V& operator[](const K& key) {
        if (cap_ == 0 || (size_ + 1) * 3 >= cap_ * 2) {
            rehash(cap_ == 0 ? 16 : cap_ * 2);
        }
        size_t mask = cap_ - 1;
        size_t idx = static_cast<size_t>(hash_key(key)) & mask;
        while (true) {
            if (!slots_[idx].used) {
                new (&slots_[idx].kv) Pair<K, V>(key, V());
                slots_[idx].used = 1;
                ++size_;
                return slots_[idx].kv.second;
            }
            if (slots_[idx].kv.first == key) {
                return slots_[idx].kv.second;
            }
            idx = (idx + 1) & mask;
        }
    }

private:
    void destroy_table() noexcept {
        clear();
        if (slots_) {
            kiri_wasm_free(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(slots_)));
            slots_ = nullptr;
        }
        cap_ = 0;
    }

    void rehash(size_t new_cap) {
        uint32_t ptr = kiri_wasm_alloc(static_cast<uint32_t>(new_cap * sizeof(Slot)));
        if (ptr == 0) return;
        Slot* ns = reinterpret_cast<Slot*>(static_cast<uintptr_t>(ptr));
        for (size_t i = 0; i < new_cap; ++i) ns[i].used = 0;

        size_t mask = new_cap - 1;
        if (slots_) {
            for (size_t i = 0; i < cap_; ++i) {
                if (!slots_[i].used) continue;
                size_t idx = static_cast<size_t>(hash_key(slots_[i].kv.first)) & mask;
                while (ns[idx].used) idx = (idx + 1) & mask;
                new (&ns[idx].kv) Pair<K, V>(move_val(slots_[i].kv));
                ns[idx].used = 1;
                slots_[i].kv.~Pair<K, V>();
            }
            kiri_wasm_free(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(slots_)));
        }
        slots_ = ns;
        cap_ = new_cap;
    }

    Slot* slots_;
    size_t size_;
    size_t cap_;
};

// =========================================================================
// Freestanding Set<T>
// =========================================================================

template <typename T>
class Set {
public:
    void insert(const T& v) {
        map_[v] = 1;
    }
    size_t size() const noexcept { return map_.size(); }
    void clear() noexcept { map_.clear(); }
private:
    Map<T, uint8_t> map_;
};

// =========================================================================
// Integer & Floating-Point String Formatting / Parsing
// =========================================================================

inline Str to_str_u64(uint64_t v) {
    char buf[32];
    int p = 0;
    if (v == 0) {
        buf[p++] = '0';
    } else {
        while (v > 0) {
            buf[p++] = static_cast<char>('0' + (v % 10));
            v /= 10;
        }
        for (int i = 0; i < p / 2; ++i) {
            char t = buf[i];
            buf[i] = buf[p - 1 - i];
            buf[p - 1 - i] = t;
        }
    }
    return Str(buf, static_cast<size_t>(p));
}

inline Str to_str_i64(int64_t v) {
    if (v < 0) {
        uint64_t uv = static_cast<uint64_t>(-(v + 1)) + 1ULL;
        return Str("-") + to_str_u64(uv);
    }
    return to_str_u64(static_cast<uint64_t>(v));
}

inline Str to_str(int v) { return to_str_i64(static_cast<int64_t>(v)); }
inline Str to_str(long v) { return to_str_i64(static_cast<int64_t>(v)); }
inline Str to_str(long long v) { return to_str_i64(static_cast<int64_t>(v)); }
inline Str to_str(unsigned int v) { return to_str_u64(static_cast<uint64_t>(v)); }
inline Str to_str(unsigned long v) { return to_str_u64(static_cast<uint64_t>(v)); }
inline Str to_str(unsigned long long v) { return to_str_u64(static_cast<uint64_t>(v)); }

inline bool parse_i64(StrView tok, int64_t& out) {
    if (tok.empty()) return false;
    size_t i = 0;
    bool neg = false;
    if (tok[0] == '-') {
        neg = true;
        ++i;
        if (i >= tok.size()) return false;
    }
    uint64_t acc = 0;
    const uint64_t limit = neg ? (static_cast<uint64_t>(max_int64()) + 1ULL) : static_cast<uint64_t>(max_int64());
    for (; i < tok.size(); ++i) {
        char c = tok[i];
        if (c < '0' || c > '9') return false;
        uint64_t d = static_cast<uint64_t>(c - '0');
        if (acc > (limit - d) / 10ULL) return false;
        acc = acc * 10ULL + d;
    }
    if (neg) {
        out = (acc == static_cast<uint64_t>(max_int64()) + 1ULL)
            ? (-max_int64() - 1)
            : -static_cast<int64_t>(acc);
    } else {
        out = static_cast<int64_t>(acc);
    }
    return true;
}

inline bool parse_f64(StrView tok, double& out) {
    if (tok.empty()) return false;
    size_t i = 0;
    bool neg = false;
    if (tok[i] == '-') { neg = true; ++i; }
    else if (tok[i] == '+') { ++i; }
    if (i >= tok.size()) return false;

    double val = 0.0;
    bool any_digit = false;
    while (i < tok.size() && tok[i] >= '0' && tok[i] <= '9') {
        val = val * 10.0 + static_cast<double>(tok[i] - '0');
        any_digit = true;
        ++i;
    }
    int frac_exp = 0;
    if (i < tok.size() && tok[i] == '.') {
        ++i;
        while (i < tok.size() && tok[i] >= '0' && tok[i] <= '9') {
            val = val * 10.0 + static_cast<double>(tok[i] - '0');
            --frac_exp;
            any_digit = true;
            ++i;
        }
    }
    if (!any_digit) return false;

    int exp10 = 0;
    if (i < tok.size() && (tok[i] == 'e' || tok[i] == 'E')) {
        ++i;
        bool exp_neg = false;
        if (i < tok.size() && tok[i] == '-') { exp_neg = true; ++i; }
        else if (i < tok.size() && tok[i] == '+') { ++i; }
        if (i >= tok.size() || tok[i] < '0' || tok[i] > '9') return false;
        while (i < tok.size() && tok[i] >= '0' && tok[i] <= '9') {
            if (exp10 < 10000) exp10 = exp10 * 10 + (tok[i] - '0');
            ++i;
        }
        if (exp_neg) exp10 = -exp10;
    }
    if (i != tok.size()) return false;

    int total_exp = exp10 + frac_exp;
    if (total_exp != 0 && val != 0.0) {
        int e = total_exp < 0 ? -total_exp : total_exp;
        double base = 10.0;
        double scale = 1.0;
        while (e > 0) {
            if (e & 1) scale *= base;
            base *= base;
            e >>= 1;
        }
        if (total_exp > 0) val *= scale;
        else val /= scale;
    }
    out = neg ? -val : val;
    return true;
}

// =========================================================================
// Freestanding Accurate FP64-Backed Math (Zero Host Imports)
// =========================================================================

namespace math {

inline float sqrt(float x) noexcept { return __builtin_sqrtf(x); }
inline double sqrt(double x) noexcept { return __builtin_sqrt(x); }

inline double ldexp_int(double x, int k) noexcept {
    if (x == 0.0 || k == 0) return x;
    if (k > 1023) {
        x *= 8.9884656743115795386e+307; // 2^1023
        k -= 1023;
        if (k > 1023) return (x >= 0.0) ? __builtin_inf() : -__builtin_inf();
    } else if (k < -1022) {
        x *= 2.2250738585072013831e-308; // 2^-1022
        k += 1022;
        if (k < -1022) return 0.0;
    }
    uint64_t bits = static_cast<uint64_t>(k + 1023) << 52;
    double scale = 0.0;
    __builtin_memcpy(&scale, &bits, sizeof(scale));
    return x * scale;
}

inline constexpr double EXP_P12 = 1.0 / 479001600.0;
inline constexpr double INV_LN2 = 1.44269504088896340736;
inline constexpr double LN2_HI  = 0.69314718036912381649;
inline constexpr double LN2_LO  = 1.90821492927058770002e-10;

// Use the same polynomial and evaluation order for doubles and SIMD pairs.
template <class T>
inline T exp_reduced(T r) noexcept {
    // Degree-12 Horner evaluation of exp(r) on |r| <= ln(2)/2
    T p = EXP_P12 * r + 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    return p * r + 1.0;
}

inline double exp(double x) noexcept {
    if (__builtin_isnan(x)) return x;
    if (x > 709.782712893384) return __builtin_inf();
    if (x < -745.1332191019412) return 0.0;
    double kd = __builtin_floor(x * INV_LN2 + 0.5);
    int k = static_cast<int>(kd);
    double r = (x - kd * LN2_HI) - kd * LN2_LO;

    return ldexp_int(exp_reduced(r), k);
}

inline float exp(float x) noexcept {
    return static_cast<float>(exp(static_cast<double>(x)));
}

template <class T>
inline T log_reduced(T m, T k) noexcept {
    T u = (m - 1.0) / (m + 1.0);
    T u2 = u * u;
    T poly = (1.0 / 17.0) * u2 + 1.0 / 15.0;
    poly = poly * u2 + 1.0 / 13.0;
    poly = poly * u2 + 1.0 / 11.0;
    poly = poly * u2 + 1.0 / 9.0;
    poly = poly * u2 + 1.0 / 7.0;
    poly = poly * u2 + 1.0 / 5.0;
    poly = poly * u2 + 1.0 / 3.0;
    poly = poly * u2 + 1.0;
    constexpr double LN2 = 0.69314718055994530942;
    return k * LN2 + 2.0 * u * poly;
}

inline double log(double x) noexcept {
    if (x == 0.0) return -__builtin_inf();
    if (x < 0.0) return __builtin_nan("");
    if (!__builtin_isfinite(x)) return x;
    // Normalize double subnormals before extracting the exponent.
    int adjust = 0;
    if (x < 0x1p-1022) {
        x *= 0x1p54;
        adjust = -54;
    }
    uint64_t bits = 0;
    __builtin_memcpy(&bits, &x, sizeof(bits));
    int k = static_cast<int>((bits >> 52) & 0x7FFu) - 1023 + adjust;
    bits = (bits & 0x000FFFFFFFFFFFFFULL) | (1023ULL << 52);
    double m = 0.0;
    __builtin_memcpy(&m, &bits, sizeof(m));
    if (m > 1.4142135623730950488) {
        m *= 0.5;
        ++k;
    }
    return log_reduced(m, static_cast<double>(k));
}

inline float log(float x) noexcept {
    return static_cast<float>(log(static_cast<double>(x)));
}

inline double pow(double a, double b) noexcept {
    if (b == 0.0 || a == 1.0) return 1.0;
    if (__builtin_isnan(a) || __builtin_isnan(b)) return __builtin_nan("");
    const double abs_a = __builtin_fabs(a);
    if (__builtin_isinf(b)) {
        if (abs_a == 1.0) return 1.0;
        return (abs_a > 1.0) == (b > 0.0) ? __builtin_inf() : 0.0;
    }
    const bool integral = b == __builtin_trunc(b);
    const bool odd = integral && __builtin_fabs(b) < 0x1p53 && (static_cast<int64_t>(b) & 1);
    if (abs_a == 0.0 || __builtin_isinf(a)) {
        const double mag = (abs_a == 0.0) == (b > 0.0) ? 0.0 : __builtin_inf();
        return odd ? __builtin_copysign(mag, a) : mag;
    }
    if (a < 0.0 && !integral) return __builtin_nan("");
    const double mag = exp(b * log(abs_a));
    return (a < 0.0 && odd) ? -mag : mag;
}

inline float pow(float a, float b) noexcept {
    return static_cast<float>(pow(static_cast<double>(a), static_cast<double>(b)));
}

inline float fabs(float x) noexcept { return __builtin_fabsf(x); }
inline double fabs(double x) noexcept { return __builtin_fabs(x); }

inline double floor(double x) noexcept { return __builtin_floor(x); }
inline float trunc(float x) noexcept { return __builtin_truncf(x); }
inline float round(float x) noexcept {
    return static_cast<float>(
        x >= 0.0f
            ? __builtin_floor(static_cast<double>(x) + 0.5)
            : -__builtin_floor(static_cast<double>(-x) + 0.5)
    );
}

constexpr double INV_PIO2 = 0.63661977236758134308;

template <class T>
inline void sincos_reduced(T x, T kd, T& sr, T& cr) noexcept {
    constexpr double PIO2_1   = 1.57079632673412561417;
    constexpr double PIO2_2   = 6.07710050650619224932e-11;
    constexpr double PIO2_3   = 2.02226624879595063154e-21;

    T r = ((x - kd * PIO2_1) - kd * PIO2_2) - kd * PIO2_3;
    T r2 = r * r;

    // sin(r) = r * (1 - r^2/3! + r^4/5! - r^6/7! + r^8/9! - r^10/11! + r^12/13!)
    T ps = -(1.0 / 6227020800.0) * r2 + 1.0 / 39916800.0;
    ps = -ps * r2 + 1.0 / 362880.0;
    ps = -ps * r2 + 1.0 / 5040.0;
    ps = -ps * r2 + 1.0 / 120.0;
    ps = -ps * r2 + 1.0 / 6.0;
    sr = r * (1.0 - r2 * ps);

    // cos(r) = 1 - r^2/2! + r^4/4! - r^6/6! + r^8/8! - r^10/10! + r^12/12!
    T pc = -(1.0 / 479001600.0) * r2 + 1.0 / 3628800.0;
    pc = -pc * r2 + 1.0 / 40320.0;
    pc = -pc * r2 + 1.0 / 720.0;
    pc = -pc * r2 + 1.0 / 24.0;
    pc = -pc * r2 + 0.5;
    cr = 1.0 - r2 * pc;
}

inline void sincos_impl(double x, double& out_sin, double& out_cos) noexcept {
    const double kd = __builtin_floor(x * INV_PIO2 + 0.5);
    const int64_t ki = static_cast<int64_t>(kd);
    double sr, cr;
    sincos_reduced(x, kd, sr, cr);
    int q = static_cast<int>(ki & 3);
    if (q == 0)      { out_sin =  sr; out_cos =  cr; }
    else if (q == 1) { out_sin =  cr; out_cos = -sr; }
    else if (q == 2) { out_sin = -sr; out_cos = -cr; }
    else             { out_sin = -cr; out_cos =  sr; }
}

inline double sin(double x) noexcept {
    double s = 0.0, c = 0.0;
    sincos_impl(x, s, c);
    return s;
}

inline double cos(double x) noexcept {
    double s = 0.0, c = 0.0;
    sincos_impl(x, s, c);
    return c;
}

inline float tanh(float x) noexcept {
    double dx = static_cast<double>(x);
    if (dx > 10.0) return 1.0f;
    if (dx < -10.0) return -1.0f;
    if (__builtin_fabs(dx) < 1e-4) {
        return static_cast<float>(dx - (dx * dx * dx) / 3.0);
    }
    double e2 = exp(2.0 * dx);
    return static_cast<float>((e2 - 1.0) / (e2 + 1.0));
}

template <class T>
inline T erf_poly(T ax) noexcept {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7, ~1 ULP in FP32)
    T t = 1.0 / (1.0 + 0.3275911 * ax);
    return (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
}

inline float erf(float x) noexcept {
    double ax = __builtin_fabs(static_cast<double>(x));
    double sign = (x < 0.0f) ? -1.0 : 1.0;
    if (ax >= 6.0) return static_cast<float>(sign);
    double poly = erf_poly(ax);
    double y = 1.0 - poly * exp(-ax * ax);
    return static_cast<float>(sign * y);
}

#if defined(__wasm_simd128__)
using F64x2 = double __attribute__((vector_size(16)));

// Keep the scalar FP64 polynomial and rounding. Promote two lanes at a
// time since WebAssembly SIMD does not support a four-lane double vector.
template <class Eval>
inline v128_t map_f64_pairs(v128_t x, Eval eval) noexcept {
    const v128_t lo = eval(wasm_f64x2_promote_low_f32x4(x));
    const v128_t hi = eval(wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(x, x, 2, 3, 2, 3)));
    return wasm_i32x4_shuffle(wasm_f32x4_demote_f64x2_zero(lo), wasm_f32x4_demote_f64x2_zero(hi), 0, 1, 4, 5);
}

// sin(x) and cos(x) share argument reduction. For |x| <= 2^51, kd
// and kd+1 fit the exact integer range of FP64. Adding 1 to the quadrant
// turns sin into cos without changing the rounding of the argument.
template <bool Cosine>
inline v128_t sincos_f32x4(v128_t x) noexcept {
    if (!wasm_i32x4_all_true(wasm_f32x4_le(wasm_f32x4_abs(x), wasm_f32x4_splat(0x1p51f)))) {
        auto eval = [](float v) { return static_cast<float>(Cosine ? cos(v) : sin(v)); };
        return wasm_f32x4_make(eval(wasm_f32x4_extract_lane(x, 0)), eval(wasm_f32x4_extract_lane(x, 1)),
                               eval(wasm_f32x4_extract_lane(x, 2)), eval(wasm_f32x4_extract_lane(x, 3)));
    }
    return map_f64_pairs(x, [](F64x2 v) {
        const F64x2 kd = wasm_f64x2_floor(v * INV_PIO2 + 0.5);
        F64x2 sr, cr;
        sincos_reduced(v, kd, sr, cr);
        // The bias keeps the exponent fixed at 52, exposing the low
        // two integer bits in the significand, including negative kd.
        const F64x2 q = kd + (Cosine ? 0x1.8p52 + 1.0 : 0x1.8p52);
        const auto one = wasm_i64x2_splat(1);
        const auto odd = wasm_i64x2_eq(wasm_v128_and(q, one), one);
        const auto sign = wasm_i64x2_shl(wasm_v128_and(q, wasm_i64x2_splat(2)), 62);
        return wasm_v128_xor(wasm_v128_bitselect(cr, sr, odd), sign);
    });
}

// The finite inputs to this helper lie in [-708,89]. The double exponent
// kd + 1023 then fits in the low bits of the significand after adding 2^52.
inline F64x2 exp_f64_pair(F64x2 v) noexcept {
    const F64x2 kd = wasm_f64x2_floor(v * INV_LN2 + 0.5);
    const F64x2 r = (v - kd * LN2_HI) - kd * LN2_LO;
    const F64x2 scale = wasm_i64x2_shl(kd + (0x1p52 + 1023.0), 52);
    return exp_reduced(r) * scale;
}

inline v128_t exp_f32x4(v128_t x) noexcept {
    x = wasm_f32x4_pmax(x, wasm_f32x4_splat(-104.0f));
    x = wasm_f32x4_pmin(x, wasm_f32x4_splat(89.0f));
    return map_f64_pairs(x, exp_f64_pair);
}

inline v128_t tanh_f32x4(v128_t x) noexcept {
    // tanh(±10) already rounds to ±1 in FP32.
    x = wasm_f32x4_pmax(x, wasm_f32x4_splat(-10.0f));
    x = wasm_f32x4_pmin(x, wasm_f32x4_splat(10.0f));
    const v128_t y = map_f64_pairs(x, [](F64x2 v) {
        const F64x2 e = exp_f64_pair(2.0 * v);
        return (e - 1.0) / (e + 1.0);
    });
    // For |x| < 1e-4, the scalar x^3/3 correction is < 0.06 FP32 ulp.
    // Adding zero preserves that rounding, including -0 - (-0) == +0.
    const auto small = wasm_f32x4_le(wasm_f32x4_abs(x), wasm_f32x4_splat(1.e-4f));
    return wasm_v128_bitselect(wasm_f32x4_add(x, wasm_f32x4_splat(0)), y, small);
}

inline v128_t erf_f32x4(v128_t x) noexcept {
    const v128_t a = wasm_f32x4_pmin(wasm_f32x4_abs(x), wasm_f32x4_splat(6.0f));
    const v128_t y = map_f64_pairs(a, [](F64x2 v) {
        return 1.0 - erf_poly(v) * exp_f64_pair(-v * v);
    });
    return wasm_v128_bitselect(wasm_f32x4_neg(y), y, wasm_f32x4_lt(x, wasm_f32x4_splat(0)));
}

inline v128_t log_f32x4(v128_t x) noexcept {
    const v128_t y = map_f64_pairs(x, [](F64x2 v) {
        // Every positive finite FP32 input becomes a normal double, even
        // subnormals. Extract its unbiased exponent and normalize to [1,2).
        const auto one = wasm_f64x2_splat(1.0);
        F64x2 k = wasm_v128_or(wasm_u64x2_shr(v, 52), wasm_f64x2_splat(0x1p52));
        k -= 0x1p52 + 1023.0;
        F64x2 m = wasm_v128_bitselect(v, one, wasm_i64x2_splat(0x000fffffffffffffLL));
        const auto high = wasm_f64x2_gt(m, wasm_f64x2_splat(1.4142135623730950488));
        const F64x2 half = wasm_v128_bitselect(wasm_f64x2_splat(0.5), one, high);
        const F64x2 adjust = wasm_v128_and(one, high);
        return log_reduced(m * half, k + adjust);
    });
    const v128_t zero = wasm_f32x4_splat(0);
    const v128_t inf = wasm_f32x4_splat(__builtin_inff());
    const v128_t nan = wasm_f32x4_splat(__builtin_nanf(""));
    v128_t out = wasm_v128_bitselect(y, x, wasm_f32x4_lt(x, inf));
    out = wasm_v128_bitselect(nan, out, wasm_f32x4_lt(x, zero));
    return wasm_v128_bitselect(wasm_f32x4_neg(inf), out, wasm_f32x4_eq(x, zero));
}
#endif

} // namespace math

} // namespace kiri

#endif // defined(__wasm__)
