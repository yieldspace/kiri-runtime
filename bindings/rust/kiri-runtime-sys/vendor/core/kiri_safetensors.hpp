#pragma once

/*
 * kiri_safetensors.hpp — Zero-dependency C++20 Safetensors Reader.
 *
 * Supports:
 *   1. POSIX zero-copy `mmap` file mapping (`open` + `fstat` + `mmap(PROT_READ, MAP_PRIVATE)`)
 *   2. In-memory buffer mode (`open_memory`) for `kiri_session_load_memory` and WASM
 *
 * Strictly validates header size, JSON schema, tensor data_offsets, dtypes, and shape byte sizes.
 */

#include "kiri_graph_ir.hpp"
#include "kiri_runtime.h"

#include "kiri_wasm_compat.hpp"

#if !defined(_WIN32) && !defined(__wasm__)
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define KIRI_HAS_POSIX_MMAP 1
#elif !defined(__wasm__)
#include <fstream>
#define KIRI_HAS_POSIX_MMAP 0
#else
#define KIRI_HAS_POSIX_MMAP 0
#endif

namespace kiri {

struct TensorView {
    const uint8_t* ptr = nullptr;
    KiriDType dtype = KIRI_DTYPE_F32;
    Vec<int64_t> shape;
    size_t nbytes = 0;

    int64_t numel() const {
        return static_cast<int64_t>(nbytes / dtype_nbytes(dtype));
    }
};

class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile() { close(); }

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    SafetensorsFile(SafetensorsFile&& other) noexcept {
        move_from(move_val(other));
    }

    SafetensorsFile& operator=(SafetensorsFile&& other) noexcept {
        if (this != &other) {
            close();
            move_from(move_val(other));
        }
        return *this;
    }

    void close() {
#if KIRI_HAS_POSIX_MMAP
        if (mmap_ptr_ != nullptr && mmap_size_ > 0) {
            ::munmap(mmap_ptr_, mmap_size_);
        }
        mmap_ptr_ = nullptr;
        mmap_size_ = 0;
#endif
        owned_buf_.clear();
        aligned_weights_.clear();
        base_ptr_ = nullptr;
        total_size_ = 0;
        tensors_.clear();
    }

    /**
     * Open a `.safetensors` file from disk using POSIX zero-copy `mmap(PROT_READ, MAP_PRIVATE)`.
     */
    bool open_file(const char* path, Str& err) {
        close();
        if (!path || path[0] == '\0') {
            err = "Safetensors path is empty";
            return false;
        }

#if KIRI_HAS_POSIX_MMAP
        int fd = ::open(path, O_RDONLY);
        if (fd < 0) {
            err = Str("Failed to open safetensors file '") + path + "': " + std::strerror(errno);
            return false;
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            err = Str("fstat failed on '") + path + "': " + std::strerror(errno);
            ::close(fd);
            return false;
        }
        if (st.st_size < 8) {
            err = "Safetensors file too small (< 8 bytes)";
            ::close(fd);
            return false;
        }
        size_t fsize = static_cast<size_t>(st.st_size);
        void* mapped = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd); // POSIX allows closing fd immediately after mmap
        if (mapped == MAP_FAILED) {
            err = Str("mmap failed on '") + path + "': " + std::strerror(errno);
            return false;
        }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (fsize >= (2u << 20)) {
            (void)::madvise(mapped, fsize, MADV_HUGEPAGE);
        }
#endif
        mmap_ptr_ = mapped;
        mmap_size_ = fsize;
        base_ptr_ = static_cast<const uint8_t*>(mapped);
        total_size_ = fsize;
#elif !defined(__wasm__)
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            err = Str("Failed to open safetensors file '") + path + "'";
            return false;
        }
        std::streamsize sz = ifs.tellg();
        if (sz < 8) {
            err = "Safetensors file too small (< 8 bytes)";
            return false;
        }
        ifs.seekg(0, std::ios::beg);
        owned_buf_.resize(static_cast<size_t>(sz));
        if (!ifs.read(reinterpret_cast<char*>(owned_buf_.data()), sz)) {
            err = Str("Failed to read safetensors file '") + path + "'";
            close();
            return false;
        }
        base_ptr_ = owned_buf_.data();
        total_size_ = owned_buf_.size();
#else
        err = "File-based safetensors loading is not supported on WASM; use open_memory";
        return false;
#endif

        if (!parse_header(err)) {
            close();
            return false;
        }
        return true;
    }

    /**
     * Open a `.safetensors` image directly from an in-memory buffer.
     * If `copy == false`, `buf` must remain alive for the lifetime of this object (zero-copy!).
     */
    bool open_memory(const uint8_t* buf, size_t len, bool copy, Str& err) {
        close();
        if (!buf || len < 8) {
            err = "Safetensors buffer is null or smaller than 8 bytes";
            return false;
        }
        if (copy) {
            owned_buf_.assign(buf, buf + len);
            base_ptr_ = owned_buf_.data();
        } else {
            base_ptr_ = buf;
        }
        total_size_ = len;

        if (!parse_header(err)) {
            close();
            return false;
        }
        return true;
    }

    const TensorView* find(const Str& name) const {
        auto it = tensors_.find(name);
        return (it == tensors_.end()) ? nullptr : &it->second;
    }

    bool has(const Str& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    size_t num_tensors() const { return tensors_.size(); }
    size_t total_bytes() const { return total_size_; }
    const Map<Str, TensorView>& tensors() const { return tensors_; }
    const uint8_t* raw_data() const noexcept { return base_ptr_; }
    size_t raw_size() const noexcept { return total_size_; }
    bool is_mmap() const noexcept {
#if KIRI_HAS_POSIX_MMAP
        return mmap_ptr_ != nullptr;
#else
        return false;
#endif
    }

private:
    static uint64_t read_u64_le(const uint8_t* p) {
        return static_cast<uint64_t>(p[0])
             | (static_cast<uint64_t>(p[1]) << 8)
             | (static_cast<uint64_t>(p[2]) << 16)
             | (static_cast<uint64_t>(p[3]) << 24)
             | (static_cast<uint64_t>(p[4]) << 32)
             | (static_cast<uint64_t>(p[5]) << 40)
             | (static_cast<uint64_t>(p[6]) << 48)
             | (static_cast<uint64_t>(p[7]) << 56);
    }

    KIRI_LOAD_ONLY bool parse_header(Str& err) {
        if (total_size_ < 8) {
            err = "Safetensors truncated (< 8 bytes)";
            return false;
        }
        uint64_t header_len_u64 = read_u64_le(base_ptr_);
        if (header_len_u64 == 0 || header_len_u64 > static_cast<uint64_t>(total_size_ - 8)) {
            err = "Invalid safetensors header length: " + to_str(header_len_u64)
                + " (total size " + to_str(total_size_) + ")";
            return false;
        }
        const size_t header_len = static_cast<size_t>(header_len_u64);
        const size_t data_base = 8 + header_len;
        const size_t data_region_size = total_size_ - data_base;

        StrView header_sv(reinterpret_cast<const char*>(base_ptr_ + 8), header_len);
        json::Value root;
        if (!json::parse(header_sv, root, err)) {
            err = "Safetensors JSON header parse error: " + err;
            return false;
        }
        if (!root.is_object()) {
            err = "Safetensors header must be a JSON object";
            return false;
        }

        tensors_.clear();
        tensors_.reserve(root.obj_val.size());

        for (const auto& kv : root.obj_val) {
            const Str& tname = kv.first;
            if (tname == "__metadata__") continue;

            const json::Value& meta = kv.second;
            if (!meta.is_object()) {
                err = "Safetensors entry '" + tname + "' is not an object";
                return false;
            }

            // dtype
            const json::Value* dt_v = meta.find("dtype");
            if (!dt_v || !dt_v->is_string()) {
                err = "Safetensors entry '" + tname + "' missing string 'dtype'";
                return false;
            }
            KiriDType dt = KIRI_DTYPE_F32;
            if (!parse_dtype(dt_v->str_val, dt)) {
                err = "Safetensors entry '" + tname + "' has unsupported dtype '" + dt_v->str_val + "'";
                return false;
            }

            // shape
            Vec<int64_t> shape;
            if (!meta.get_int_array("shape", shape)) {
                err = "Safetensors entry '" + tname + "' missing valid 'shape'";
                return false;
            }

            // data_offsets: [start, end]
            const json::Value* off_v = meta.find("data_offsets");
            if (!off_v || !off_v->is_array() || off_v->arr_val.size() != 2 ||
                !off_v->arr_val[0].is_int() || !off_v->arr_val[1].is_int()) {
                err = "Safetensors entry '" + tname + "' missing valid 2-element 'data_offsets'";
                return false;
            }
            int64_t start_i = off_v->arr_val[0].as_int(-1);
            int64_t end_i = off_v->arr_val[1].as_int(-1);
            if (start_i < 0 || end_i < start_i || static_cast<uint64_t>(end_i) > data_region_size) {
                err = "Safetensors entry '" + tname + "' has invalid data_offsets";
                return false;
            }
            size_t start = static_cast<size_t>(start_i);
            size_t end = static_cast<size_t>(end_i);
            size_t nbytes = end - start;

            // Validate numel * dtype_nbytes == nbytes (with overflow check)
            size_t elem_sz = dtype_nbytes(dt);
            size_t expected_bytes = elem_sz;
            for (int64_t d : shape) {
                if (d < 0 || d > max_index) {
                    err = "Safetensors entry '" + tname + "' has invalid shape dim";
                    return false;
                }
                size_t du = static_cast<size_t>(d);
                if (du > 0 && expected_bytes > max_size_t() / du) {
                    err = "Safetensors entry '" + tname + "' shape byte-size overflow";
                    return false;
                }
                expected_bytes *= du;
            }
            if (expected_bytes != nbytes) {
                err = "Safetensors entry '" + tname + "' byte size mismatch (expected "
                    + to_str(expected_bytes) + ", got " + to_str(nbytes) + ")";
                return false;
            }

            TensorView view;
            view.ptr = base_ptr_ + data_base + start;
            // Both a sliced caller buffer and a preceding byte-packed tensor
            // can violate the natural alignment required by typed kernels.
            if (nbytes && reinterpret_cast<uintptr_t>(view.ptr) % elem_sz) {
                auto& storage = aligned_weights_.emplace_back();
                storage.assign(view.ptr, view.ptr + nbytes);
                view.ptr = storage.data();
            }
            view.dtype = dt;
            view.shape = move_val(shape);
            view.nbytes = nbytes;
            tensors_[tname] = move_val(view);
        }

        return true;
    }

    void move_from(SafetensorsFile&& other) noexcept {
#if KIRI_HAS_POSIX_MMAP
        mmap_ptr_ = other.mmap_ptr_;
        mmap_size_ = other.mmap_size_;
        other.mmap_ptr_ = nullptr;
        other.mmap_size_ = 0;
#endif
        owned_buf_ = move_val(other.owned_buf_);
        aligned_weights_ = move_val(other.aligned_weights_);
        base_ptr_ = other.base_ptr_;
        total_size_ = other.total_size_;
        tensors_ = move_val(other.tensors_);
        other.base_ptr_ = nullptr;
        other.total_size_ = 0;
    }

#if KIRI_HAS_POSIX_MMAP
    void* mmap_ptr_ = nullptr;
    size_t mmap_size_ = 0;
#endif
    Vec<uint8_t> owned_buf_;
    Vec<Vec<uint8_t>> aligned_weights_;
    const uint8_t* base_ptr_ = nullptr;
    size_t total_size_ = 0;
    Map<Str, TensorView> tensors_;
};

} // namespace kiri
