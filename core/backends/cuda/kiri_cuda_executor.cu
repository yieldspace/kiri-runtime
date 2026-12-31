/*
 * kiri_cuda_executor.cu — Native CUDA Graph Executor (kiri-runtime v2, Phase 3).
 *
 * Engineered for maximum throughput on NVIDIA RTX 5090 (170 SMs, 1,792 GB/s, 96 MB L2)
 * and portable across SM 7.5+ (T4 / Ampere / Hopper / Blackwell):
 *   - Static GPU activation arena & static KV-cache buffers (zero malloc during run()).
 *   - Bulk H2D weight upload (including Pass D repacked weights & RoPE inv_freq).
 *   - RTX 5090 96 MB L2 persistence pinning for largest W4/W8 matrix (e.g. lm_head).
 *   - Split-K M==1 GEMV saturating all SMs even for small N (e.g. N=1024 on Qwen3-0.6B).
 *   - Direct horizontal scatter (QKV / Gate+Up) with zero scratch copies.
 *   - Single-capture `cudaGraph_t` replay using device-side `CudaStepState` (no re-capture
 *     as KV-cache length grows!).
 *   - GPU-only `generate()` loop with parallel argmax + zero per-token host sync.
 */

#include <cuda_runtime.h>

#include "kiri_cuda_backend.hpp"
#include "kiri_cuda_kernels_graph.cuh"
#include "../../kiri_session_internal.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace kiri::cuda {

namespace {

using namespace kiri::cuda::kernels;

inline size_t align_up_sz(size_t v, size_t a) noexcept {
    return (v + (a - 1)) & ~(a - 1);
}

inline uint32_t pow2_shift(uint32_t g) noexcept {
    if (g < 8u || (g & (g - 1u)) != 0u) return 0u;
    uint32_t s = 0u;
    while ((1u << s) < g) ++s;
    return s;
}

inline int group_cnt(int width, int group) noexcept {
    return (group <= 0) ? 1 : (1 + (width - 1) / group);
}

inline uint64_t fnv1a_step(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ull;
    return h;
}

struct CudaGlobalState {
    std::once_flag init_flag;
    std::mutex lut_mu;
    bool available = false;
    int num_sms = 1;
    int l2_persist_max = 0;
    std::string dev_name = "unavailable";
    float4* e8_lut[7] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};

    void ensure_init() noexcept {
        std::call_once(init_flag, [&]() {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
                available = false;
                return;
            }
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
                available = false;
                return;
            }
            available = true;
            num_sms = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 1;
            l2_persist_max = prop.persistingL2CacheMaxSize;
            dev_name = prop.name[0] ? std::string(prop.name) : std::string("CUDA GPU");
        });
    }

    float4* ensure_e8_lut(int k_level) noexcept {
        if (k_level < 2 || k_level > 4) return nullptr;
        std::lock_guard<std::mutex> lk(lut_mu);
        if (e8_lut[k_level]) return e8_lut[k_level];
        const int n_codes = (k_level == 2) ? 256 : (k_level == 3 ? 4096 : 65536);
        const size_t row_bytes = static_cast<size_t>((4 * k_level + 7) / 8);
        std::vector<uint8_t> codes(static_cast<size_t>(n_codes) * row_bytes, 0);
        for (int c = 0; c < n_codes; ++c) {
            uint8_t* dst = codes.data() + static_cast<size_t>(c) * row_bytes;
            if (k_level == 2) {
                dst[0] = static_cast<uint8_t>(c & 0xFF);
            } else if (k_level == 3) {
                dst[0] = static_cast<uint8_t>(c & 0xFF);
                dst[1] = static_cast<uint8_t>((c >> 8) & 0x0F);
            } else {
                dst[0] = static_cast<uint8_t>(c & 0xFF);
                dst[1] = static_cast<uint8_t>((c >> 8) & 0xFF);
            }
        }
        std::vector<float> scales(static_cast<size_t>(n_codes), 1.0f);
        std::vector<float> host_lut(static_cast<size_t>(n_codes) * 8, 0.0f);
        if (kiri_cpu_e8_dequant_rows(
                codes.data(), scales.data(), KIRI_DTYPE_F32,
                host_lut.data(), 0, n_codes, n_codes, 8, k_level, 1) != 0) {
            return nullptr;
        }
        float4* d_lut = nullptr;
        const size_t nb = host_lut.size() * sizeof(float);
        if (cudaMalloc(reinterpret_cast<void**>(&d_lut), nb) != cudaSuccess) return nullptr;
        if (cudaMemcpy(d_lut, host_lut.data(), nb, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(d_lut);
            return nullptr;
        }
        e8_lut[k_level] = d_lut;
        return d_lut;
    }
};

CudaGlobalState& get_global() {
    static CudaGlobalState st;
    return st;
}

struct CudaOpBinding {
    uint8_t* w[8] = {};
    float* rope_inv_freq = nullptr;
    bool gpu_supported = false;
};

struct GraphCacheEntry {
    uint64_t key = 0;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    uint32_t gpu_ops = 0;
};

class CudaGraphBackend final : public kiri::hal::GraphBackend {
public:
    ~CudaGraphBackend() override {
        for (auto& entry : graph_cache_) {
            if (entry.exec) cudaGraphExecDestroy(entry.exec);
            if (entry.graph) cudaGraphDestroy(entry.graph);
        }
        graph_cache_.clear();
        if (stream_) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
        for (uint8_t* p : d_kv_) {
            if (p) cudaFree(p);
        }
        d_kv_.clear();
        if (d_arena_) cudaFree(d_arena_);
        if (d_weights_) cudaFree(d_weights_);
        if (d_splitk_buf_) cudaFree(d_splitk_buf_);
        if (d_fwht_scratch_) cudaFree(d_fwht_scratch_);
        if (d_step_state_) cudaFree(d_step_state_);
        if (h_step_state_) cudaFreeHost(h_step_state_);
        if (d_out_tokens_) cudaFree(d_out_tokens_);
        if (d_stop_ids_) cudaFree(d_stop_ids_);
        if (d_prompt_ids_) cudaFree(d_prompt_ids_);
        if (d_dummy_) cudaFree(d_dummy_);
    }

    KiriBackendKind kind() const noexcept override { return KIRI_BACKEND_CUDA; }
    const char* name() const noexcept override { return "cuda"; }
    size_t repacked_bytes() const noexcept override { return repacked_bytes_; }
    uint32_t gpu_ops_dispatched() const noexcept override { return gpu_ops_dispatched_; }
    uint32_t cpu_fallback_ops() const noexcept override { return cpu_fallback_ops_; }

    bool compile(KiriSession& sess, const KiriSessionOptions& opts, kiri::Str& err) override {
        CudaGlobalState& gs = get_global();
        gs.ensure_init();
        if (!gs.available) {
            err = "No CUDA device available";
            return false;
        }
        if (opts.device_id > 0) {
            if (cudaSetDevice(opts.device_id) != cudaSuccess) {
                err = "cudaSetDevice failed";
                return false;
            }
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, opts.device_id > 0 ? opts.device_id : 0) == cudaSuccess) {
            num_sms_ = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : gs.num_sms;
            l2_persist_max_ = prop.persistingL2CacheMaxSize;
        } else {
            num_sms_ = gs.num_sms;
            l2_persist_max_ = gs.l2_persist_max;
        }
        opts_ = opts;

        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "cudaStreamCreateWithFlags failed";
            return false;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&d_dummy_), 64) != cudaSuccess) {
            err = "cudaMalloc dummy failed";
            return false;
        }
        cudaMemset(d_dummy_, 0, 64);

        // 1. Static GPU activation arena (host sess.arena stays allocated for I/O & fallback)
        const size_t arena_alloc = align_up_sz(sess.arena_bytes == 0 ? 64 : sess.arena_bytes, 256);
        if (cudaMalloc(reinterpret_cast<void**>(&d_arena_), arena_alloc) != cudaSuccess) {
            err = "cudaMalloc arena failed";
            return false;
        }
        cudaMemset(d_arena_, 0, arena_alloc);

        // 2. Static GPU KV-cache buffers
        d_kv_.resize(sess.kv_cache_slots.size(), nullptr);
        for (size_t i = 0; i < sess.kv_cache_slots.size(); ++i) {
            const size_t cap = align_up_sz(sess.kv_cache_slots[i].capacity_bytes == 0 ? 64 : sess.kv_cache_slots[i].capacity_bytes, 256);
            if (cudaMalloc(reinterpret_cast<void**>(&d_kv_[i]), cap) != cudaSuccess) {
                err = "cudaMalloc KV cache failed";
                return false;
            }
            cudaMemset(d_kv_[i], 0, cap);
        }

        // 3. Stage & bulk-upload weights (raw safetensors + Pass D repacked + RoPE inv_freq)
        std::vector<uint8_t> staging;
        std::unordered_map<const void*, size_t> ptr_to_off;
        size_t largest_pin_off = 0;
        size_t largest_pin_bytes = 0;

        auto stage_weight = [&](const TensorView* tv, bool candidate_l2) -> size_t {
            if (!tv || !tv->ptr || tv->nbytes == 0) return SIZE_MAX;
            auto it = ptr_to_off.find(tv->ptr);
            if (it != ptr_to_off.end()) return it->second;
            const size_t off = align_up_sz(staging.size(), 64);
            staging.resize(off + tv->nbytes);
            std::memcpy(staging.data() + off, tv->ptr, tv->nbytes);
            ptr_to_off[tv->ptr] = off;
            repacked_bytes_ += tv->nbytes;
            if (candidate_l2 && tv->nbytes > largest_pin_bytes) {
                largest_pin_bytes = tv->nbytes;
                largest_pin_off = off;
            }
            return off;
        };

        std::vector<size_t> rope_off(sess.rope_tables.size(), SIZE_MAX);
        for (size_t i = 0; i < sess.rope_tables.size(); ++i) {
            const auto& tab = sess.rope_tables[i];
            const size_t off = align_up_sz(staging.size(), 64);
            const size_t nb = tab.inv_freq.size() * sizeof(float);
            staging.resize(off + nb);
            float* dst = reinterpret_cast<float*>(staging.data() + off);
            for (size_t j = 0; j < tab.inv_freq.size(); ++j) {
                dst[j] = static_cast<float>(tab.inv_freq[j]);
            }
            rope_off[i] = off;
        }

        // Collect offsets & track GPU support / scratch requirements
        std::vector<size_t> w_offs(sess.ops.size() * 8, SIZE_MAX);
        size_t max_splitk_floats = 0;
        size_t max_fwht_scratch = 0;
        total_cpu_fallback_ops_ = 0;
        has_non_kv_runtime_shape_ops_ = false;
        bindings_.resize(sess.ops.size());

        for (size_t i = 0; i < sess.ops.size(); ++i) {
            const CompiledOp& op = sess.ops[i];
            if (op.kind == OpKind::LengthRegulate) has_non_kv_runtime_shape_ops_ = true;
            const bool l2_cand = (op.kind == OpKind::W4Linear || op.kind == OpKind::W8Linear);
            const TensorView* tvs[8] = {op.w0, op.w1, op.w2, op.w3, op.w4, op.w5, op.w6, op.w7};
            for (int k = 0; k < 8; ++k) {
                w_offs[i * 8 + k] = stage_weight(tvs[k], l2_cand && k == 0);
            }
            const bool sup = check_op_supported(op);
            bindings_[i].gpu_supported = sup;
            if (op.kind == OpKind::Nop || (op.kind == OpKind::Reshape && op.is_zero_copy_reshape)) {
                continue;
            }
            if (!sup) {
                total_cpu_fallback_ops_++;
                continue;
            }
            if (op.kind == OpKind::W4Linear || op.kind == OpKind::W8Linear) {
                const uint32_t sk = choose_split_k(op.N, op.K);
                if (sk > 1u) {
                    const size_t need = static_cast<size_t>(sk) * static_cast<size_t>(op.N);
                    if (need > max_splitk_floats) max_splitk_floats = need;
                }
            } else if (op.kind == OpKind::E8Linear) {
                if (!gs.ensure_e8_lut(op.k_level)) {
                    bindings_[i].gpu_supported = false;
                    total_cpu_fallback_ops_++;
                } else if (op.w2 != nullptr && !op.flag0) {
                    const size_t need = static_cast<size_t>(op.M) * static_cast<size_t>(op.K) * dtype_nbytes(op.in_dtypes[0]);
                    if (need > max_fwht_scratch) max_fwht_scratch = need;
                }
            }
        }

        if (!staging.empty()) {
            const size_t wsz = align_up_sz(staging.size(), 256);
            if (cudaMalloc(reinterpret_cast<void**>(&d_weights_), wsz) != cudaSuccess) {
                err = "cudaMalloc weights failed";
                return false;
            }
            if (cudaMemcpy(d_weights_, staging.data(), staging.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "cudaMemcpy weights H2D failed";
                return false;
            }
        }

        for (size_t i = 0; i < sess.ops.size(); ++i) {
            for (int k = 0; k < 8; ++k) {
                const size_t off = w_offs[i * 8 + k];
                bindings_[i].w[k] = (off != SIZE_MAX && d_weights_) ? (d_weights_ + off) : d_dummy_;
            }
            const int rti = sess.ops[i].rope_table_idx;
            if (rti >= 0 && static_cast<size_t>(rti) < rope_off.size() && rope_off[static_cast<size_t>(rti)] != SIZE_MAX && d_weights_) {
                bindings_[i].rope_inv_freq = reinterpret_cast<float*>(d_weights_ + rope_off[static_cast<size_t>(rti)]);
            }
        }

        // 4. RTX 5090 / Hopper / Ampere L2 persistence pinning (largest W4/W8 matrix, e.g. lm_head)
        if (opts.enable_l2_pin != 0 && l2_persist_max_ > 0 && d_weights_ && largest_pin_bytes > 0) {
            const size_t pin_bytes = std::min(largest_pin_bytes, static_cast<size_t>(l2_persist_max_));
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes) == cudaSuccess) {
                cudaStreamAttrValue attr{};
                attr.accessPolicyWindow.base_ptr = d_weights_ + largest_pin_off;
                attr.accessPolicyWindow.num_bytes = pin_bytes;
                attr.accessPolicyWindow.hitRatio = 1.0f;
                attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
                (void)cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr);
            }
        }

        if (max_splitk_floats > 0) {
            if (cudaMalloc(reinterpret_cast<void**>(&d_splitk_buf_), max_splitk_floats * sizeof(float)) != cudaSuccess) {
                err = "cudaMalloc splitk buffer failed";
                return false;
            }
        }
        if (max_fwht_scratch > 0) {
            if (cudaMalloc(reinterpret_cast<void**>(&d_fwht_scratch_), align_up_sz(max_fwht_scratch, 256)) != cudaSuccess) {
                err = "cudaMalloc fwht scratch failed";
                return false;
            }
        }
        if (cudaMalloc(reinterpret_cast<void**>(&d_step_state_), sizeof(CudaStepState)) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void**>(&h_step_state_), sizeof(CudaStepState), cudaHostAllocDefault) != cudaSuccess) {
            err = "Failed to allocate CudaStepState";
            return false;
        }
        std::memset(h_step_state_, 0, sizeof(CudaStepState));
        cudaMemcpy(d_step_state_, h_step_state_, sizeof(CudaStepState), cudaMemcpyHostToDevice);
        return true;
    }

    int reset_state(KiriSession&) override {
        if (h_step_state_) {
            std::memset(h_step_state_, 0, sizeof(CudaStepState));
        }
        if (d_step_state_ && stream_) {
            cudaMemcpyAsync(d_step_state_, h_step_state_, sizeof(CudaStepState), cudaMemcpyHostToDevice, stream_);
        }
        // NOTE: Keep captured cudaGraphExec_t intact so next generation replays immediately!
        return KIRI_OK;
    }

    int run(KiriSession& sess) override {
        gpu_ops_dispatched_ = 0;
        cpu_fallback_ops_ = 0;

        if (!sess.has_runtime_shape_ops && sess.shapes_dirty) {
            if (!kiri::propagate_runtime_shapes_cpu(sess)) {
                if (sess.last_error.empty()) sess.last_error = "Dynamic runtime shape propagation failed";
                return KIRI_ERR_SHAPE;
            }
            sess.shapes_dirty = false;
        }

        // Propagate shapes once up-front for runtime-shape-op graphs if no non-KV runtime shape ops
        const bool can_capture = (opts_.enable_graph_capture != 0) &&
                                 (total_cpu_fallback_ops_ == 0) &&
                                 !has_non_kv_runtime_shape_ops_;

        // Copy graph inputs H2D
        for (int32_t iid : sess.graph.input_ids) {
            auto it = sess.graph.id_to_index.find(iid);
            if (it == sess.graph.id_to_index.end()) continue;
            const size_t tidx = it->second;
            const auto& td = sess.graph.tensors[tidx];
            const size_t bytes = static_cast<size_t>(sess.runtime_shapes[tidx].numel()) * dtype_nbytes(td.dtype);
            if (bytes > 0) {
                cudaMemcpyAsync(d_arena_ + td.arena_offset, sess.arena + td.arena_offset,
                                bytes, cudaMemcpyHostToDevice, stream_);
            }
        }

        // Sync device step state from host KV metadata before launch
        if (!sess.kv_cache_slots.empty()) {
            const auto& kv0 = sess.kv_cache_slots[0];
            const int64_t t_new = kv0.layout.shape.ndim > kv0.axis ? kv0.layout.shape.dims[kv0.axis] : 1;
            const int64_t prev = kv0.cur_len;
            const int64_t max_len = kv0.max_len;
            const int64_t pos = (t_new >= max_len) ? 0 : ((kv0.layout.start + prev) % max_len);
            h_step_state_->kv_pos = pos;
            h_step_state_->kv_len = min_val(max_len, prev + t_new);
            h_step_state_->kv_start = (h_step_state_->kv_len == max_len) ? ((pos + min_val(t_new, max_len)) % max_len) : kv0.layout.start;
            cudaMemcpyAsync(d_step_state_, h_step_state_, sizeof(CudaStepState), cudaMemcpyHostToDevice, stream_);
        }

        int rc = KIRI_OK;
        if (can_capture) {
            // Propagate shapes for this call before keying/launching graph
            if (sess.has_runtime_shape_ops) {
                for (size_t i = 0; i < sess.ops.size(); ++i) {
                    if (!kiri::propagate_single_op_shape_cpu(sess, i, sess.last_error)) {
                        return KIRI_ERR_SHAPE;
                    }
                }
                sess.shapes_dirty = false;
            }
            const uint64_t key = compute_shape_key(sess);
            cudaGraphExec_t exec = get_or_capture_graph(sess, key, true, rc);
            if (rc != KIRI_OK) return rc;
            if (cudaGraphLaunch(exec, stream_) != cudaSuccess) {
                sess.last_error = "cudaGraphLaunch failed";
                return KIRI_ERR_INTERNAL;
            }
            sync_host_kv_metadata(sess);
        } else {
            rc = launch_all_ops(sess, false);
            if (rc != KIRI_OK) return rc;
            if (sess.has_runtime_shape_ops) sess.shapes_dirty = false;
        }

        // Copy graph outputs D2H
        for (int32_t oid : sess.graph.output_ids) {
            auto it = sess.graph.id_to_index.find(oid);
            if (it == sess.graph.id_to_index.end()) continue;
            const size_t tidx = it->second;
            const auto& td = sess.graph.tensors[tidx];
            const size_t bytes = static_cast<size_t>(sess.runtime_shapes[tidx].numel()) * dtype_nbytes(td.dtype);
            if (bytes > 0) {
                cudaMemcpyAsync(sess.arena + td.arena_offset, d_arena_ + td.arena_offset,
                                bytes, cudaMemcpyDeviceToHost, stream_);
            }
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            sess.last_error = "cudaStreamSynchronize failed";
            return KIRI_ERR_INTERNAL;
        }
        return KIRI_OK;
    }

    // Zero-per-token-sync GPU-only greedy decode loop using captured cudaGraph_t!
    int generate(
        KiriSession& sess,
        const int64_t* prompt_ids,
        int prompt_len,
        const KiriGenerateConfig& cfg,
        int64_t* out_tokens,
        int* out_num_tokens
    ) override {
        if (cfg.temperature > 0.0f || total_cpu_fallback_ops_ > 0 ||
            opts_.enable_graph_capture == 0 || has_non_kv_runtime_shape_ops_ ||
            sess.kv_cache_slots.empty() || sess.has_dynamic_dims) {
            return KIRI_ERR_UNSUPPORTED;
        }
        const char* tok_name = (cfg.token_input && cfg.token_input[0]) ? cfg.token_input : "input_ids";
        const char* pos_name = (cfg.pos_input && cfg.pos_input[0]) ? cfg.pos_input : nullptr;
        const char* log_name = (cfg.logits_output && cfg.logits_output[0]) ? cfg.logits_output : "logits";
        auto tit = sess.input_name_to_idx.find(tok_name);
        auto oit = sess.output_name_to_idx.find(log_name);
        if (tit == sess.input_name_to_idx.end() || oit == sess.output_name_to_idx.end()) {
            return KIRI_ERR_NOT_FOUND;
        }
        const size_t tok_idx = tit->second;
        const size_t log_idx = oit->second;
        const auto& tok_td = sess.graph.tensors[tok_idx];
        const auto& log_td = sess.graph.tensors[log_idx];
        uint8_t* d_pos_slot = nullptr;
        uint32_t pos_dt = 6u;
        if (pos_name) {
            auto pit = sess.input_name_to_idx.find(pos_name);
            if (pit == sess.input_name_to_idx.end()) return KIRI_ERR_NOT_FOUND;
            const auto& ptd = sess.graph.tensors[pit->second];
            d_pos_slot = d_arena_ + ptd.arena_offset;
            pos_dt = static_cast<uint32_t>(ptd.dtype);
        }

        const int64_t max_len = sess.kv_cache_slots[0].max_len;
        const uint64_t vocab = log_td.max_shape.empty() ? 1ull : static_cast<uint64_t>(log_td.max_shape.back());
        const size_t out_nel = static_cast<size_t>(sess.runtime_shapes[log_idx].numel());
        const size_t last_row_off = (out_nel >= vocab ? out_nel - vocab : 0) * dtype_nbytes(log_td.dtype);

        if (cfg.max_new_tokens > out_tokens_cap_) {
            if (d_out_tokens_) cudaFree(d_out_tokens_);
            out_tokens_cap_ = cfg.max_new_tokens;
            cudaMalloc(reinterpret_cast<void**>(&d_out_tokens_), static_cast<size_t>(out_tokens_cap_) * sizeof(int64_t));
        }
        if (prompt_len > prompt_cap_) {
            if (d_prompt_ids_) cudaFree(d_prompt_ids_);
            prompt_cap_ = prompt_len;
            cudaMalloc(reinterpret_cast<void**>(&d_prompt_ids_), static_cast<size_t>(prompt_cap_) * sizeof(int64_t));
        }
        if (cfg.num_stop_ids > stop_cap_) {
            if (d_stop_ids_) cudaFree(d_stop_ids_);
            stop_cap_ = cfg.num_stop_ids;
            cudaMalloc(reinterpret_cast<void**>(&d_stop_ids_), static_cast<size_t>(stop_cap_) * sizeof(int64_t));
        }
        cudaMemcpyAsync(d_prompt_ids_, prompt_ids, static_cast<size_t>(prompt_len) * sizeof(int64_t),
                        cudaMemcpyHostToDevice, stream_);
        if (cfg.num_stop_ids > 0 && cfg.stop_ids) {
            cudaMemcpyAsync(d_stop_ids_, cfg.stop_ids, static_cast<size_t>(cfg.num_stop_ids) * sizeof(int64_t),
                            cudaMemcpyHostToDevice, stream_);
        }

        // Ensure decode graph is captured once
        int rc = KIRI_OK;
        const uint64_t key = compute_shape_key(sess);
        cudaGraphExec_t exec = get_or_capture_graph(sess, key, true, rc);
        if (rc != KIRI_OK) return rc;

        // GPU-only prefill loop (zero host sync!)
        for (int i = 0; i < prompt_len; ++i) {
            kiri_cuda_set_step_token<<<1, 1, 0, stream_>>>(
                d_arena_ + tok_td.arena_offset, static_cast<uint32_t>(tok_td.dtype),
                d_pos_slot, pos_dt, d_step_state_, d_prompt_ids_, i, max_len
            );
            cudaGraphLaunch(exec, stream_);
        }

        // GPU-only autoregressive decode loop (zero per-token host sync!)
        int produced = cfg.max_new_tokens;
        for (int step = 0; step < cfg.max_new_tokens; ++step) {
            const int32_t advance = (step + 1 < cfg.max_new_tokens) ? 1 : 0;
            kiri_cuda_argmax_and_advance<<<1, 256, 0, stream_>>>(
                d_arena_ + log_td.arena_offset + last_row_off,
                static_cast<uint32_t>(log_td.dtype),
                vocab,
                d_arena_ + tok_td.arena_offset, static_cast<uint32_t>(tok_td.dtype),
                d_pos_slot, pos_dt, d_step_state_,
                d_out_tokens_, step, advance, max_len,
                d_stop_ids_, cfg.num_stop_ids
            );
            if (advance) {
                cudaGraphLaunch(exec, stream_);
            }
            if (cfg.num_stop_ids > 0 && ((step & 15) == 15 || step + 1 == cfg.max_new_tokens)) {
                cudaMemcpyAsync(h_step_state_, d_step_state_, sizeof(CudaStepState), cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);
                if (h_step_state_->stop_hit != 0) break;
            }
        }
        cudaMemcpyAsync(out_tokens, d_out_tokens_, static_cast<size_t>(cfg.max_new_tokens) * sizeof(int64_t),
                        cudaMemcpyDeviceToHost, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            sess.last_error = "CUDA generate synchronize failed";
            return KIRI_ERR_INTERNAL;
        }
        if (cfg.num_stop_ids > 0 && cfg.stop_ids) {
            for (int i = 0; i < cfg.max_new_tokens; ++i) {
                bool hit = false;
                for (int s = 0; s < cfg.num_stop_ids; ++s) {
                    if (out_tokens[i] == cfg.stop_ids[s]) { hit = true; break; }
                }
                if (hit) { produced = i + 1; break; }
            }
        }
        *out_num_tokens = produced;
        // Sync host KV lengths to reflect prompt + decode steps
        const int64_t total_steps = static_cast<int64_t>(prompt_len) + std::max(0, produced - 1);
        for (auto& slot : sess.kv_cache_slots) {
            slot.cur_len = min_val(slot.max_len, total_steps);
            slot.layout.start = (total_steps >= slot.max_len) ? (total_steps % slot.max_len) : 0;
        }
        return KIRI_OK;
    }

private:
    static bool is_gpu_float(KiriDType dt) noexcept {
        return dt == KIRI_DTYPE_F32 || dt == KIRI_DTYPE_F16 || dt == KIRI_DTYPE_BF16;
    }

    static bool check_op_supported(const CompiledOp& op) noexcept {
        switch (op.kind) {
            case OpKind::Nop:
            case OpKind::Reshape:
                return true;
            case OpKind::W4Linear:
            case OpKind::W8Linear:
                return op.w0 && op.w1 && is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype) &&
                       (op.horiz_count == 0 || (op.horiz_count >= 2 && op.horiz_count <= 3));
            case OpKind::Linear:
                return op.w0 && is_gpu_float(op.w0->dtype) && is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::E8Linear:
                return op.w0 && op.w1 && (op.k_level >= 2 && op.k_level <= 4) &&
                       op.w3 == nullptr && op.w5 == nullptr &&
                       (op.w2 == nullptr || op.flag0 || op.block_size <= 1024) &&
                       is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::SharedFwht:
                return op.w0 && op.n_head == op.K && op.block_size <= 1024 &&
                       is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::Embedding:
                return op.w0 && is_gpu_float(op.out_dtype) &&
                       (op.in_dtypes[0] == KIRI_DTYPE_I64 || op.in_dtypes[0] == KIRI_DTYPE_I32);
            case OpKind::RmsNorm:
            case OpKind::LayerNorm:
                return is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::FusedResidualRmsNorm:
                return op.in_dtypes[0] == op.in_dtypes[1] && is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::FusedSwiglu:
                return op.in_dtypes[0] == op.in_dtypes[1] && op.in_dtypes[0] == op.out_dtype && is_gpu_float(op.out_dtype);
            case OpKind::Silu:
            case OpKind::Gelu:
            case OpKind::Relu:
            case OpKind::Sigmoid:
            case OpKind::Tanh:
            case OpKind::Neg:
            case OpKind::Exp:
            case OpKind::Log:
            case OpKind::Sqrt:
            case OpKind::Sin:
            case OpKind::Cos:
            case OpKind::Scale:
            case OpKind::Cast:
                return is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::Add:
            case OpKind::Sub:
            case OpKind::Mul:
            case OpKind::Div:
            case OpKind::ResidualAdd:
                return op.num_inputs == 2 && is_gpu_float(op.in_dtypes[0]) &&
                       is_gpu_float(op.in_dtypes[1]) && is_gpu_float(op.out_dtype) &&
                       op.ndim <= KIRI_MAX_RANK;
            case OpKind::Transpose:
                return op.ndim <= KIRI_MAX_RANK && op.in_dtypes[0] == op.out_dtype;
            case OpKind::Slice:
                return op.in_dtypes[0] == op.out_dtype;
            case OpKind::Glu:
            case OpKind::Softmax:
            case OpKind::LogSoftmax:
                return is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::Rope:
                return op.rope_table_idx >= 0 && is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::KvCacheUpdate:
                return op.kv_slot_idx >= 0 && op.in_dtypes[0] == op.out_dtype;
            case OpKind::Sdpa:
                return is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.in_dtypes[1]) &&
                       is_gpu_float(op.in_dtypes[2]) && is_gpu_float(op.out_dtype) &&
                       op.D <= 256 && op.D_v <= 256;
            case OpKind::Conv1d:
                return op.w0 && is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.w0->dtype) && is_gpu_float(op.out_dtype);
            case OpKind::Matmul:
                return op.batch_ndim <= KIRI_MAX_RANK && is_gpu_float(op.in_dtypes[0]) &&
                       is_gpu_float(op.in_dtypes[1]) && is_gpu_float(op.out_dtype);
            default:
                return false;
        }
    }

    uint32_t choose_split_k(int N, int K) const noexcept {
        if (N <= 0 || K < 512) return 1u;
        const uint32_t blocks_n = static_cast<uint32_t>((N + 7) / 8);
        const uint32_t target = static_cast<uint32_t>(num_sms_ * 2);
        if (blocks_n >= target) return 1u;
        uint32_t sk = (target + blocks_n - 1u) / blocks_n;
        const uint32_t max_k_splits = static_cast<uint32_t>(K / 256);
        if (sk > max_k_splits) sk = max_k_splits;
        if (sk > 8u) sk = 8u;
        return sk < 1u ? 1u : sk;
    }

    uint64_t compute_shape_key(const KiriSession& sess) const noexcept {
        uint64_t h = 14695981039346656037ull;
        for (int32_t iid : sess.graph.input_ids) {
            auto it = sess.graph.id_to_index.find(iid);
            if (it == sess.graph.id_to_index.end()) continue;
            const auto& rs = sess.runtime_shapes[it->second];
            h = fnv1a_step(h, static_cast<uint64_t>(rs.ndim));
            for (int d = 0; d < rs.ndim; ++d) h = fnv1a_step(h, static_cast<uint64_t>(rs.dims[d]));
        }
        return h;
    }

    cudaGraphExec_t get_or_capture_graph(KiriSession& sess, uint64_t key, bool use_dev_state, int& rc) {
        rc = KIRI_OK;
        for (auto& e : graph_cache_) {
            if (e.key == key) {
                gpu_ops_dispatched_ = e.gpu_ops;
                return e.exec;
            }
        }
        if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            sess.last_error = "cudaStreamBeginCapture failed";
            rc = KIRI_ERR_INTERNAL;
            return nullptr;
        }
        rc = launch_all_ops(sess, use_dev_state);
        cudaGraph_t graph = nullptr;
        cudaError_t end_err = cudaStreamEndCapture(stream_, &graph);
        if (rc != KIRI_OK || end_err != cudaSuccess || !graph) {
            if (graph) cudaGraphDestroy(graph);
            if (rc == KIRI_OK) rc = KIRI_ERR_INTERNAL;
            sess.last_error = "cudaStreamEndCapture failed";
            return nullptr;
        }
        cudaGraphExec_t exec = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
        if (cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) {
#else
        if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
#endif
            cudaGraphDestroy(graph);
            sess.last_error = "cudaGraphInstantiate failed";
            rc = KIRI_ERR_INTERNAL;
            return nullptr;
        }
        if (graph_cache_.size() >= 8) {
            if (graph_cache_[0].exec) cudaGraphExecDestroy(graph_cache_[0].exec);
            if (graph_cache_[0].graph) cudaGraphDestroy(graph_cache_[0].graph);
            graph_cache_.erase(graph_cache_.begin());
        }
        graph_cache_.push_back(GraphCacheEntry{key, graph, exec, gpu_ops_dispatched_});
        return exec;
    }

    void sync_host_kv_metadata(KiriSession& sess) const {
        for (size_t i = 0; i < sess.ops.size(); ++i) {
            CompiledOp& op = sess.ops[i];
            if (op.kind != OpKind::KvCacheUpdate) continue;
            KvCacheSlot& slot = sess.kv_cache_slots[static_cast<size_t>(op.kv_slot_idx)];
            const RuntimeShape& s0 = sess.runtime_shapes[op.in_tensor_idx[0]];
            const int64_t t_new = op.in_axis_dim;
            const int64_t prev = slot.cur_len;
            const int64_t pos = (t_new >= slot.max_len) ? 0 : ((slot.layout.start + prev) % slot.max_len);
            const int64_t count = min_val(t_new, slot.max_len);
            slot.layout.shape = s0;
            slot.layout.outer = static_cast<size_t>(op.outer_size);
            slot.layout.inner = static_cast<size_t>(op.inner_size);
            slot.cur_len = min_val(slot.max_len, prev + t_new);
            if (slot.cur_len == slot.max_len) slot.layout.start = (pos + count) % slot.max_len;
            slot.layout.pending_readback = !slot.layout.materialize;
            RuntimeShape& sout = sess.runtime_shapes[op.out_tensor_idx];
            sout = s0;
            sout.dims[op.axis] = slot.cur_len;
            op.out_numel = static_cast<size_t>(sout.numel());
        }
    }

    uint8_t* d_ptr(const KiriSession& sess, size_t tidx) const noexcept {
        return d_arena_ + static_cast<size_t>(sess.graph.tensors[tidx].arena_offset);
    }

    int launch_all_ops(KiriSession& sess, bool use_dev_state) {
        gpu_ops_dispatched_ = 0;
        cpu_fallback_ops_ = 0;
        const size_t n_ops = sess.ops.size();
        for (size_t i = 0; i < n_ops; ++i) {
            CompiledOp& op = sess.ops[i];
            if (!use_dev_state && sess.has_runtime_shape_ops) {
                if (!kiri::propagate_single_op_shape_cpu(sess, i, sess.last_error)) {
                    return KIRI_ERR_SHAPE;
                }
            }
            if (op.kind == OpKind::Nop) continue;
            if (op.kind == OpKind::Reshape && op.is_zero_copy_reshape) continue;
            const CudaOpBinding& b = bindings_[i];
            if (!b.gpu_supported) {
                // Hybrid CPU fallback: sync inputs D2H -> execute on CPU -> copy output H2D
                for (int k = 0; k < op.num_inputs; ++k) {
                    const size_t tidx = op.in_tensor_idx[k];
                    const size_t nb = op.in_numels[k] * dtype_nbytes(op.in_dtypes[k]);
                    if (nb > 0) cudaMemcpyAsync(sess.arena + sess.graph.tensors[tidx].arena_offset,
                                                d_ptr(sess, tidx), nb, cudaMemcpyDeviceToHost, stream_);
                }
                cudaStreamSynchronize(stream_);
                int rc = kiri::execute_op_cpu(sess, op);
                if (rc != KIRI_OK) return rc;
                const size_t onb = op.out_numel * dtype_nbytes(op.out_dtype);
                if (onb > 0) cudaMemcpyAsync(d_ptr(sess, op.out_tensor_idx),
                                             sess.arena + sess.graph.tensors[op.out_tensor_idx].arena_offset,
                                             onb, cudaMemcpyHostToDevice, stream_);
                cpu_fallback_ops_++;
                continue;
            }
            int rc = launch_op(sess, op, b, use_dev_state);
            if (rc != KIRI_OK) return rc;
            gpu_ops_dispatched_++;
        }
        return KIRI_OK;
    }

    int launch_op(KiriSession& sess, CompiledOp& op, const CudaOpBinding& b, bool use_dev_state) {
        switch (op.kind) {
            case OpKind::Reshape: {
                uint8_t* src = d_ptr(sess, op.in_tensor_idx[0]);
                uint8_t* dst = d_ptr(sess, op.out_tensor_idx);
                if (src == dst) return KIRI_OK;
                uint64_t nb = static_cast<uint64_t>(op.out_numel) * dtype_nbytes(op.out_dtype);
                uint64_t n4 = (nb + 3ul) >> 2u;
                uint32_t blk = 256u, grd = static_cast<uint32_t>((n4 + blk - 1) / blk);
                if (grd > 0) kiri_cuda_copy_bytes<<<grd, blk, 0, stream_>>>(src, dst, nb);
                return KIRI_OK;
            }

            case OpKind::W4Linear:
            case OpKind::W8Linear: {
                const bool is_w4 = (op.kind == OpKind::W4Linear);
                LinearParams p{};
                p.M = static_cast<uint32_t>(op.M);
                p.N = static_cast<uint32_t>(op.N);
                p.K = static_cast<uint32_t>(op.K);
                p.group_size = static_cast<uint32_t>(op.group_size > 0 ? op.group_size : op.K);
                p.n_g = static_cast<uint32_t>(group_cnt(op.K, op.group_size));
                p.packed_stride = static_cast<uint32_t>((op.K + 1) / 2);
                p.g_shift = pow2_shift(p.group_size);
                p.sym = op.flag0 ? 1u : 0u;
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.s_dt = static_cast<uint32_t>(op.w1->dtype);
                p.z_dt = op.w2 ? static_cast<uint32_t>(op.w2->dtype) : 0u;
                p.b_dt = op.w3 ? static_cast<uint32_t>(op.w3->dtype) : 0u;
                p.out_dt = static_cast<uint32_t>(op.out_dtype);
                p.res_dt = op.fused_residual ? static_cast<uint32_t>(op.in_dtypes[1]) : 0u;
                p.has_bias = op.w3 ? 1u : 0u;
                p.fused_act = static_cast<uint32_t>(op.fused_act);
                p.fused_res = op.fused_residual ? 1u : 0u;
                p.res_alpha = op.fused_residual_alpha;
                p.split_k = (p.M == 1u) ? choose_split_k(op.N, op.K) : 1u;

                uint8_t *y0, *y1, *y2;
                if (op.horiz_count >= 2) {
                    p.N0 = static_cast<uint32_t>(op.horiz_N[0]);
                    p.N1 = (op.horiz_count >= 3) ? static_cast<uint32_t>(op.horiz_N[1]) : 0u;
                    y0 = d_ptr(sess, op.horiz_out_tidx[0]);
                    y1 = (op.horiz_count >= 3) ? d_ptr(sess, op.horiz_out_tidx[1]) : y0;
                    y2 = d_ptr(sess, op.horiz_out_tidx[op.horiz_count - 1]);
                } else {
                    p.N0 = p.N; p.N1 = 0u;
                    y0 = y1 = y2 = d_ptr(sess, op.out_tensor_idx);
                }
                uint8_t* x = d_ptr(sess, op.in_tensor_idx[0]);
                uint8_t* res = op.fused_residual ? d_ptr(sess, op.in_tensor_idx[1]) : d_dummy_;

                if (p.M == 1u && is_w4 && p.sym && p.x_dt == 0u) {
                    dim3 grid((p.N + 7u) / 8u, p.split_k, 1u);
                    kiri_cuda_w4_gemv_m1_splitk<<<grid, 128, 0, stream_>>>(
                        reinterpret_cast<const float*>(x), b.w[0], b.w[1], b.w[3],
                        y0, y1, y2, res, d_splitk_buf_, p);
                    if (p.split_k > 1u) {
                        uint32_t rb = 256u, rg = (p.N + rb - 1u) / rb;
                        kiri_cuda_splitk_reduce<<<rg, rb, 0, stream_>>>(d_splitk_buf_, b.w[3], y0, y1, y2, res, p);
                    }
                } else if (p.M == 1u && !is_w4) {
                    dim3 grid((p.N + 7u) / 8u, p.split_k, 1u);
                    kiri_cuda_w8_gemv_m1_splitk<<<grid, 128, 0, stream_>>>(
                        x, reinterpret_cast<const int8_t*>(b.w[0]), b.w[1], b.w[2], b.w[3],
                        y0, y1, y2, res, d_splitk_buf_, p);
                    if (p.split_k > 1u) {
                        uint32_t rb = 256u, rg = (p.N + rb - 1u) / rb;
                        kiri_cuda_splitk_reduce<<<rg, rb, 0, stream_>>>(d_splitk_buf_, b.w[3], y0, y1, y2, res, p);
                    }
                } else if (p.M <= 8u) {
                    uint32_t grd = (p.N + 3u) / 4u;
                    if (is_w4) kiri_cuda_w4_gemv_mn<<<grd, 128, 0, stream_>>>(x, b.w[0], b.w[1], b.w[2], b.w[3], y0, y1, y2, res, p);
                    else       kiri_cuda_w8_gemv_mn<<<grd, 128, 0, stream_>>>(x, reinterpret_cast<const int8_t*>(b.w[0]), b.w[1], b.w[2], b.w[3], y0, y1, y2, res, p);
                } else {
                    dim3 grid((p.N + 31u) / 32u, (p.M + 31u) / 32u, 1u);
                    if (is_w4) kiri_cuda_w4_wmma_gemm<<<grid, 128, 0, stream_>>>(x, b.w[0], b.w[1], b.w[2], b.w[3], y0, y1, y2, res, p);
                    else       kiri_cuda_w8_wmma_gemm<<<grid, 128, 0, stream_>>>(x, reinterpret_cast<const int8_t*>(b.w[0]), b.w[1], b.w[2], b.w[3], y0, y1, y2, res, p);
                }
                return KIRI_OK;
            }

            case OpKind::Linear: {
                LinearParams p{};
                p.M = static_cast<uint32_t>(op.M);
                p.N = static_cast<uint32_t>(op.N);
                p.K = static_cast<uint32_t>(op.K);
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.s_dt = static_cast<uint32_t>(op.w0->dtype);
                p.b_dt = op.w1 ? static_cast<uint32_t>(op.w1->dtype) : 0u;
                p.out_dt = static_cast<uint32_t>(op.out_dtype);
                p.res_dt = op.fused_residual ? static_cast<uint32_t>(op.in_dtypes[1]) : 0u;
                p.has_bias = op.w1 ? 1u : 0u;
                p.fused_act = static_cast<uint32_t>(op.fused_act);
                p.fused_res = op.fused_residual ? 1u : 0u;
                p.res_alpha = op.fused_residual_alpha;
                uint8_t* x = d_ptr(sess, op.in_tensor_idx[0]);
                uint8_t* y = d_ptr(sess, op.out_tensor_idx);
                uint8_t* res = op.fused_residual ? d_ptr(sess, op.in_tensor_idx[1]) : d_dummy_;
                if (p.M == 1u) {
                    kiri_cuda_dense_gemv_m1<<<(p.N + 3u) / 4u, 128, 0, stream_>>>(x, b.w[0], b.w[1], y, res, p);
                } else if (p.x_dt == 0u && p.s_dt == 0u) {
                    dim3 grid((p.N + 15u) / 16u, (p.M + 15u) / 16u, 1u);
                    kiri_cuda_dense_gemm_f32<<<grid, dim3(16u, 16u, 1u), 0, stream_>>>(x, b.w[0], b.w[1], y, res, p);
                } else {
                    dim3 grid((p.N + 31u) / 32u, (p.M + 31u) / 32u, 1u);
                    kiri_cuda_dense_wmma_gemm<<<grid, 128, 0, stream_>>>(x, b.w[0], b.w[1], y, res, p);
                }
                return KIRI_OK;
            }

            case OpKind::SharedFwht: {
                uint32_t M = static_cast<uint32_t>(op.M), K = static_cast<uint32_t>(op.K), blk = static_cast<uint32_t>(op.block_size);
                uint32_t n_b = M * (K / blk);
                uint32_t th = (blk < 256u) ? blk : 256u;
                kiri_cuda_shared_fwht<<<n_b, th, 0, stream_>>>(
                    d_ptr(sess, op.in_tensor_idx[0]), reinterpret_cast<const int8_t*>(b.w[0]),
                    d_ptr(sess, op.out_tensor_idx), M, K, blk,
                    static_cast<uint32_t>(op.in_dtypes[0]), static_cast<uint32_t>(op.out_dtype),
                    op.w0 ? 1u : 0u, op.flag0 ? 1u : 0u);
                return KIRI_OK;
            }

            case OpKind::E8Linear: {
                uint8_t* x = d_ptr(sess, op.in_tensor_idx[0]);
                if (op.w2 != nullptr && !op.flag0) {
                    uint32_t M = static_cast<uint32_t>(op.M), K = static_cast<uint32_t>(op.K), blk = static_cast<uint32_t>(op.block_size);
                    uint32_t n_b = M * (K / blk);
                    uint32_t th = (blk < 256u) ? blk : 256u;
                    kiri_cuda_shared_fwht<<<n_b, th, 0, stream_>>>(
                        x, reinterpret_cast<const int8_t*>(b.w[2]), d_fwht_scratch_,
                        M, K, blk, static_cast<uint32_t>(op.in_dtypes[0]), static_cast<uint32_t>(op.in_dtypes[0]), 1u, 0u);
                    x = d_fwht_scratch_;
                }
                float4* lut = get_global().ensure_e8_lut(op.k_level);
                E8Params p{};
                p.M = static_cast<uint32_t>(op.M); p.N = static_cast<uint32_t>(op.N); p.K = static_cast<uint32_t>(op.K);
                p.B_blk = static_cast<uint32_t>((op.K + 7) / 8); p.k_level = static_cast<uint32_t>(op.k_level);
                p.g_blk = static_cast<uint32_t>(op.group_blocks <= 0 ? p.B_blk : static_cast<uint32_t>(op.group_blocks));
                p.n_g = (p.B_blk + p.g_blk - 1u) / p.g_blk;
                p.row_bytes = static_cast<uint32_t>((p.B_blk * 4u * p.k_level + 7u) / 8u);
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.s_dt = static_cast<uint32_t>(op.w1->dtype);
                p.b_dt = op.w7 ? static_cast<uint32_t>(op.w7->dtype) : 0u; p.out_dt = static_cast<uint32_t>(op.out_dtype);
                p.res_dt = op.fused_residual ? static_cast<uint32_t>(op.in_dtypes[1]) : 0u;
                p.has_bias = op.w7 ? 1u : 0u; p.fused_act = static_cast<uint32_t>(op.fused_act);
                p.fused_res = op.fused_residual ? 1u : 0u; p.res_alpha = op.fused_residual_alpha;
                uint8_t* y = d_ptr(sess, op.out_tensor_idx);
                uint8_t* res = op.fused_residual ? d_ptr(sess, op.in_tensor_idx[1]) : d_dummy_;
                if (p.M == 1u) {
                    kiri_cuda_e8_gemv_m1<<<(p.N + 3u) / 4u, 128, 0, stream_>>>(x, b.w[0], b.w[1], b.w[7], lut, y, res, p);
                } else if (p.x_dt == 0u) {
                    dim3 grid((p.N + 15u) / 16u, (p.M + 15u) / 16u, 1u);
                    kiri_cuda_e8_gemm_f32<<<grid, dim3(16u, 16u, 1u), 0, stream_>>>(x, b.w[0], b.w[1], b.w[7], lut, y, res, p);
                } else {
                    dim3 grid((p.N + 31u) / 32u, (p.M + 31u) / 32u, 1u);
                    kiri_cuda_e8_wmma_gemm<<<grid, 128, 0, stream_>>>(x, b.w[0], b.w[1], b.w[7], lut, y, res, p);
                }
                return KIRI_OK;
            }

            case OpKind::Embedding: {
                EmbedParams p{};
                p.M = static_cast<uint32_t>(op.M); p.V = static_cast<uint32_t>(op.N); p.D = static_cast<uint32_t>(op.K);
                p.idx_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.w_dt = static_cast<uint32_t>(op.w0->dtype);
                p.s_dt = op.w1 ? static_cast<uint32_t>(op.w1->dtype) : 0u; p.out_dt = static_cast<uint32_t>(op.out_dtype);
                p.has_scales = op.w1 ? 1u : 0u;
                p.n_g = (op.w1 && op.w1->shape.size() >= 2) ? static_cast<uint32_t>(op.w1->shape[1]) : 1u;
                p.group_size = (op.group_size > 0) ? static_cast<uint32_t>(op.group_size) : ((p.D + p.n_g - 1u) / (p.n_g ? p.n_g : 1u));
                dim3 grid((p.D + 127u) / 128u, p.M, 1u);
                kiri_cuda_embedding<<<grid, 128, 0, stream_>>>(
                    d_ptr(sess, op.in_tensor_idx[0]), b.w[0], b.w[1], d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            case OpKind::RmsNorm:
            case OpKind::LayerNorm:
            case OpKind::FusedResidualRmsNorm: {
                NormParams p{};
                p.M = static_cast<uint32_t>(op.M); p.D = static_cast<uint32_t>(op.K); p.eps = op.f0;
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.w_dt = op.w0 ? static_cast<uint32_t>(op.w0->dtype) : 0u;
                p.b_dt = op.w1 ? static_cast<uint32_t>(op.w1->dtype) : 0u; p.y_dt = static_cast<uint32_t>(op.out_dtype);
                p.has_w = op.w0 ? 1u : 0u; p.has_b = op.w1 ? 1u : 0u;
                uint32_t th = (p.D >= 256u) ? 256u : (p.D >= 128u ? 128u : (p.D >= 64u ? 64u : 32u));
                if (op.kind == OpKind::RmsNorm) {
                    kiri_cuda_rms_norm<<<p.M, th, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), b.w[0], d_ptr(sess, op.out_tensor_idx), p);
                } else if (op.kind == OpKind::FusedResidualRmsNorm) {
                    kiri_cuda_fused_residual_rms_norm<<<p.M, th, 0, stream_>>>(
                        d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.in_tensor_idx[1]), b.w[0],
                        d_ptr(sess, op.aux_out_tensor_idx), d_ptr(sess, op.out_tensor_idx), p);
                } else {
                    kiri_cuda_layer_norm<<<p.M, th, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), b.w[0], b.w[1], d_ptr(sess, op.out_tensor_idx), p);
                }
                return KIRI_OK;
            }

            case OpKind::FusedSwiglu: {
                uint64_t n = static_cast<uint64_t>(op.out_numel);
                uint32_t blk = 256u, grd = static_cast<uint32_t>((n + blk - 1) / blk);
                kiri_cuda_fused_swiglu<<<grd, blk, 0, stream_>>>(
                    d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.in_tensor_idx[1]),
                    d_ptr(sess, op.out_tensor_idx), n, static_cast<uint32_t>(op.out_dtype));
                return KIRI_OK;
            }

            case OpKind::Silu: case OpKind::Gelu: case OpKind::Relu: case OpKind::Sigmoid:
            case OpKind::Tanh: case OpKind::Neg: case OpKind::Exp: case OpKind::Log:
            case OpKind::Sqrt: case OpKind::Sin: case OpKind::Cos: case OpKind::Scale: case OpKind::Cast: {
                UnaryParams p{};
                p.n = static_cast<uint64_t>(op.out_numel);
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.y_dt = static_cast<uint32_t>(op.out_dtype);
                p.alpha = op.f0; p.beta = op.scale_bias;
                switch (op.kind) {
                    case OpKind::Cast: p.opcode = 0u; break; case OpKind::Silu: p.opcode = 1u; break;
                    case OpKind::Gelu: p.opcode = op.flag0 ? 3u : 2u; break; case OpKind::Relu: p.opcode = 4u; break;
                    case OpKind::Sigmoid: p.opcode = 5u; break; case OpKind::Tanh: p.opcode = 6u; break;
                    case OpKind::Neg: p.opcode = 7u; break; case OpKind::Exp: p.opcode = 8u; break;
                    case OpKind::Log: p.opcode = 9u; break; case OpKind::Sqrt: p.opcode = 10u; break;
                    case OpKind::Sin: p.opcode = 11u; break; case OpKind::Cos: p.opcode = 12u; break;
                    case OpKind::Scale: p.opcode = 13u; break; default: p.opcode = 0u; break;
                }
                uint32_t blk = 256u, grd = static_cast<uint32_t>((p.n + blk - 1) / blk);
                if (grd > 0) kiri_cuda_unary_op<<<grd, blk, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            case OpKind::Add: case OpKind::Sub: case OpKind::Mul: case OpKind::Div: case OpKind::ResidualAdd: {
                BinaryParams p{};
                p.n = static_cast<uint64_t>(op.out_numel);
                p.a_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.b_dt = static_cast<uint32_t>(op.in_dtypes[1]);
                p.y_dt = static_cast<uint32_t>(op.out_dtype); p.alpha = op.f0;
                p.opcode = (op.kind == OpKind::Add) ? 0u : (op.kind == OpKind::Sub) ? 1u : (op.kind == OpKind::Mul) ? 2u : (op.kind == OpKind::Div) ? 3u : 4u;
                const bool needs_bcast = (op.ndim > 0) &&
                    (op.in_numels[0] != op.out_numel || op.in_numels[1] != op.out_numel);
                p.ndim = needs_bcast ? static_cast<uint32_t>(op.ndim) : 0u;
                for (uint32_t d = 0; d < p.ndim; ++d) {
                    p.strides_a[d] = op.strides_a[d]; p.strides_b[d] = op.strides_b[d]; p.out_strides[d] = op.out_strides[d];
                }
                uint32_t blk = 256u, grd = static_cast<uint32_t>((p.n + blk - 1) / blk);
                if (grd > 0) kiri_cuda_binary_op<<<grd, blk, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.in_tensor_idx[1]), d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            case OpKind::Transpose: {
                bool is_id = true;
                for (int d = 0; d < op.ndim; ++d) if (op.shape[d] > 1 && op.strides_a[d] != op.out_strides[d]) is_id = false;
                uint8_t* src = d_ptr(sess, op.in_tensor_idx[0]), *dst = d_ptr(sess, op.out_tensor_idx);
                if (is_id) {
                    if (src == dst) return KIRI_OK;
                    uint64_t nb = static_cast<uint64_t>(op.out_numel) * dtype_nbytes(op.out_dtype);
                    uint64_t n4 = (nb + 3ul) >> 2u;
                    kiri_cuda_copy_bytes<<<static_cast<uint32_t>((n4 + 255) / 256), 256, 0, stream_>>>(src, dst, nb);
                    return KIRI_OK;
                }
                TransposeParams p{};
                p.n = static_cast<uint64_t>(op.out_numel); p.elem_sz = static_cast<uint32_t>(dtype_nbytes(op.out_dtype)); p.ndim = static_cast<uint32_t>(op.ndim);
                for (int d = 0; d < op.ndim; ++d) { p.strides_a[d] = op.strides_a[d]; p.out_strides[d] = op.out_strides[d]; }
                kiri_cuda_transpose<<<static_cast<uint32_t>((p.n + 255) / 256), 256, 0, stream_>>>(src, dst, p);
                return KIRI_OK;
            }

            case OpKind::Slice: {
                SliceParams p{};
                p.outer = static_cast<uint64_t>(op.outer_size); p.out_axis = static_cast<uint64_t>(op.out_axis_dim);
                p.in_axis = static_cast<uint64_t>(op.in_axis_dim); p.inner = static_cast<uint64_t>(op.inner_size);
                p.start = static_cast<uint64_t>(op.slice_start); p.elem_sz = static_cast<uint32_t>(dtype_nbytes(op.out_dtype));
                uint64_t tot = p.outer * p.out_axis * p.inner;
                if (tot > 0) kiri_cuda_slice<<<static_cast<uint32_t>((tot + 255) / 256), 256, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            case OpKind::Glu: {
                GluParams p{};
                p.outer = static_cast<uint64_t>(op.M); p.half_dim = static_cast<uint64_t>(op.K); p.inner = 1ul;
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.y_dt = static_cast<uint32_t>(op.out_dtype);
                uint64_t tot = p.outer * p.half_dim;
                if (tot > 0) kiri_cuda_glu<<<static_cast<uint32_t>((tot + 255) / 256), 256, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            case OpKind::Softmax:
            case OpKind::LogSoftmax: {
                SoftmaxParams p{};
                p.outer = static_cast<uint64_t>(op.outer_size); p.axis_dim = static_cast<uint32_t>(op.in_axis_dim);
                p.inner = static_cast<uint64_t>(op.inner_size); p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.y_dt = static_cast<uint32_t>(op.out_dtype); p.is_log = (op.kind == OpKind::LogSoftmax) ? 1u : 0u;
                uint64_t tot = p.outer * p.inner;
                if (tot > 0) kiri_cuda_softmax<<<static_cast<uint32_t>((tot + 127) / 128), 128, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            case OpKind::Rope: {
                const RopeTable& tab = sess.rope_tables[static_cast<size_t>(op.rope_table_idx)];
                RopeParams p{};
                p.B = static_cast<uint32_t>(op.B); p.H = static_cast<uint32_t>(op.H); p.T = static_cast<uint32_t>(op.T_q);
                p.D = static_cast<uint32_t>(op.D); p.half_dim = static_cast<uint32_t>(tab.half);
                p.rotary_dim = static_cast<uint32_t>(op.rotary_dim > 0 ? op.rotary_dim : op.D);
                p.rope_offset = op.rope_offset; p.is_bthd = op.flag0 ? 1u : 0u; p.interleaved = op.flag1 ? 1u : 0u;
                p.has_dyn_pos = (op.flag2 && op.num_inputs >= 2) ? 1u : 0u;
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.pos_dt = p.has_dyn_pos ? static_cast<uint32_t>(op.in_dtypes[1]) : 0u;
                p.y_dt = static_cast<uint32_t>(op.out_dtype);
                uint32_t tx = p.half_dim < 32u ? p.half_dim : 32u;
                dim3 grid((p.half_dim + tx - 1u) / tx, p.B * p.H * p.T, 1u);
                kiri_cuda_rope<<<grid, tx, 0, stream_>>>(
                    d_ptr(sess, op.in_tensor_idx[0]), b.rope_inv_freq,
                    p.has_dyn_pos ? d_ptr(sess, op.in_tensor_idx[1]) : d_dummy_,
                    d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            case OpKind::KvCacheUpdate: {
                KvCacheSlot& slot = sess.kv_cache_slots[static_cast<size_t>(op.kv_slot_idx)];
                const RuntimeShape& s0 = sess.runtime_shapes[op.in_tensor_idx[0]];
                const int64_t t_new = op.in_axis_dim;
                const int64_t max_len = slot.max_len;
                const int64_t count = min_val(t_new, max_len);
                const int64_t skip = t_new - count;
                const uint32_t elem_sz = static_cast<uint32_t>(dtype_nbytes(op.out_dtype));

                KvUpdateParams p{};
                p.outer = static_cast<uint64_t>(op.outer_size); p.count = static_cast<uint64_t>(count);
                p.t_new = static_cast<uint64_t>(t_new); p.max_len = static_cast<uint64_t>(max_len);
                p.skip = static_cast<uint64_t>(skip); p.inner = static_cast<uint64_t>(op.inner_size);
                p.elem_sz = elem_sz; p.use_dev_state = use_dev_state ? 1u : 0u;
                if (!use_dev_state) {
                    const int64_t prev = slot.cur_len;
                    p.pos = static_cast<uint64_t>((t_new >= max_len) ? 0 : ((slot.layout.start + prev) % max_len));
                    slot.layout.shape = s0; slot.layout.outer = op.outer_size; slot.layout.inner = op.inner_size;
                    slot.cur_len = min_val(max_len, prev + t_new);
                    if (slot.cur_len == max_len) slot.layout.start = (static_cast<int64_t>(p.pos) + count) % max_len;
                    slot.layout.pending_readback = !slot.layout.materialize;
                    RuntimeShape& sout = sess.runtime_shapes[op.out_tensor_idx];
                    sout = s0; sout.dims[op.axis] = slot.cur_len;
                    op.out_numel = static_cast<size_t>(sout.numel());
                }
                uint64_t tot = p.outer * p.count * p.inner;
                if (tot > 0) {
                    kiri_cuda_kv_cache_update<<<static_cast<uint32_t>((tot + 255) / 256), 256, 0, stream_>>>(
                        d_ptr(sess, op.in_tensor_idx[0]), d_kv_[static_cast<size_t>(op.kv_slot_idx)], d_step_state_, p);
                }
                if (slot.layout.materialize && slot.cur_len > 0) {
                    KvMatParams mp{};
                    mp.outer = p.outer; mp.cur_len = static_cast<uint64_t>(slot.cur_len); mp.max_len = p.max_len;
                    mp.start = static_cast<uint64_t>(slot.layout.start); mp.inner = p.inner; mp.elem_sz = elem_sz;
                    mp.use_dev_state = use_dev_state ? 1u : 0u;
                    uint64_t mt = mp.outer * mp.cur_len * mp.inner;
                    kiri_cuda_kv_cache_materialize<<<static_cast<uint32_t>((mt + 255) / 256), 256, 0, stream_>>>(
                        d_kv_[static_cast<size_t>(op.kv_slot_idx)], d_ptr(sess, op.out_tensor_idx), d_step_state_, mp);
                }
                return KIRI_OK;
            }

            case OpKind::Sdpa: {
                SdpaParams p{};
                p.B = static_cast<uint32_t>(op.B); p.H = static_cast<uint32_t>(op.H); p.H_kv = static_cast<uint32_t>(op.H_kv);
                p.T_q = static_cast<uint32_t>(op.T_q); p.T_kv = static_cast<uint32_t>(op.T_kv);
                p.D = static_cast<uint32_t>(op.D); p.D_v = static_cast<uint32_t>(op.D_v);
                p.scale = op.f0; p.causal = op.flag0 ? 1u : 0u; p.upper_left = op.sdpa_upper_left ? 1u : 0u;
                p.has_mask = op.sdpa_has_mask ? 1u : 0u;
                p.q_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.k_dt = static_cast<uint32_t>(op.in_dtypes[1]);
                p.v_dt = static_cast<uint32_t>(op.in_dtypes[2]); p.o_dt = static_cast<uint32_t>(op.out_dtype);

                const int k_id = sess.kv_by_tensor[op.in_tensor_idx[1]];
                const auto* k_slot = k_id >= 0 ? &sess.kv_cache_slots[static_cast<size_t>(k_id)] : nullptr;
                const bool k_direct = k_slot && !k_slot->layout.materialize;
                uint8_t* k_ptr = k_direct ? d_kv_[static_cast<size_t>(k_id)] : d_ptr(sess, op.in_tensor_idx[1]);
                p.k_stride = k_direct ? static_cast<uint32_t>(k_slot->max_len) : p.T_kv;
                p.k_start = k_direct ? static_cast<uint32_t>(k_slot->layout.start) : 0u;

                const int v_id = sess.kv_by_tensor[op.in_tensor_idx[2]];
                const auto* v_slot = v_id >= 0 ? &sess.kv_cache_slots[static_cast<size_t>(v_id)] : nullptr;
                const bool v_direct = v_slot && !v_slot->layout.materialize;
                uint8_t* v_ptr = v_direct ? d_kv_[static_cast<size_t>(v_id)] : d_ptr(sess, op.in_tensor_idx[2]);
                p.v_stride = v_direct ? static_cast<uint32_t>(v_slot->max_len) : p.T_kv;
                p.v_start = v_direct ? static_cast<uint32_t>(v_slot->layout.start) : 0u;
                p.use_dev_state = (use_dev_state && k_direct && v_direct) ? 1u : 0u;

                uint8_t* m_ptr = d_dummy_;
                if (p.has_mask) {
                    if (op.w0) { m_ptr = b.w[0]; p.m_dt = static_cast<uint32_t>(op.w0->dtype); }
                    else { m_ptr = d_ptr(sess, op.in_tensor_idx[3]); p.m_dt = static_cast<uint32_t>(op.in_dtypes[3]); }
                    for (int d = 0; d < 4; ++d) p.m_stride[d] = op.mask_strides[d];
                }
                uint32_t n_blk = p.B * p.H * p.T_q;
                if ((p.use_dev_state || p.T_kv >= 64u) && p.D <= 128u && p.D_v == p.D) {
                    kiri_cuda_sdpa_splitkv<<<n_blk, 128, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), k_ptr, v_ptr, m_ptr, d_ptr(sess, op.out_tensor_idx), d_step_state_, p);
                } else {
                    kiri_cuda_sdpa_warp<<<n_blk, 32, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), k_ptr, v_ptr, m_ptr, d_ptr(sess, op.out_tensor_idx), d_step_state_, p);
                }
                return KIRI_OK;
            }

            case OpKind::Conv1d: {
                Conv1dParams p{};
                p.B = static_cast<uint32_t>(op.B); p.C_in = static_cast<uint32_t>(op.C_in); p.C_out = static_cast<uint32_t>(op.C_out);
                p.L_in = static_cast<uint32_t>(op.L_in); p.L_out = static_cast<uint32_t>(op.L_out); p.K_w = static_cast<uint32_t>(op.K_w);
                p.stride = static_cast<uint32_t>(op.stride_w); p.pad = static_cast<uint32_t>(op.pad_w); p.dil = static_cast<uint32_t>(op.dil_w);
                p.groups = static_cast<uint32_t>(op.groups); p.pad_mode = static_cast<uint32_t>(op.pad_mode);
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.w_dt = static_cast<uint32_t>(op.w0->dtype);
                p.b_dt = op.w1 ? static_cast<uint32_t>(op.w1->dtype) : 0u; p.y_dt = static_cast<uint32_t>(op.out_dtype); p.has_bias = op.w1 ? 1u : 0u;
                dim3 blk(64, 4, 1), grid((p.L_out + 63u) / 64u, (p.C_out + 3u) / 4u, p.B);
                kiri_cuda_conv1d<<<grid, blk, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), b.w[0], b.w[1], d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            case OpKind::Matmul: {
                MatmulParams p{};
                p.batch_count = static_cast<uint32_t>(op.batch_count); p.M = static_cast<uint32_t>(op.M); p.N = static_cast<uint32_t>(op.N); p.K = static_cast<uint32_t>(op.K);
                p.trans_a = op.flag1 ? 1u : 0u; p.trans_b = op.flag0 ? 1u : 0u; p.scale = op.f0;
                p.a_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.b_dt = static_cast<uint32_t>(op.in_dtypes[1]); p.o_dt = static_cast<uint32_t>(op.out_dtype);
                p.batch_ndim = static_cast<uint32_t>(op.batch_ndim);
                for (int d = 0; d < op.batch_ndim; ++d) {
                    p.batch_out_strides[d] = op.batch_out_strides[d]; p.batch_strides_a[d] = op.batch_strides_a[d]; p.batch_strides_b[d] = op.batch_strides_b[d];
                }
                dim3 blk(16, 8, 1), grid((p.N + 15u) / 16u, (p.M + 7u) / 8u, p.batch_count);
                kiri_cuda_matmul<<<grid, blk, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.in_tensor_idx[1]), d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            default:
                return KIRI_ERR_UNSUPPORTED;
        }
    }

    KiriSessionOptions opts_{};
    int num_sms_ = 1;
    int l2_persist_max_ = 0;
    cudaStream_t stream_ = nullptr;
    uint8_t* d_arena_ = nullptr;
    uint8_t* d_weights_ = nullptr;
    uint8_t* d_fwht_scratch_ = nullptr;
    uint8_t* d_dummy_ = nullptr;
    float* d_splitk_buf_ = nullptr;
    CudaStepState* d_step_state_ = nullptr;
    CudaStepState* h_step_state_ = nullptr;
    int64_t* d_out_tokens_ = nullptr;
    int64_t* d_stop_ids_ = nullptr;
    int64_t* d_prompt_ids_ = nullptr;
    int out_tokens_cap_ = 0;
    int stop_cap_ = 0;
    int prompt_cap_ = 0;
    std::vector<uint8_t*> d_kv_;
    std::vector<CudaOpBinding> bindings_;
    std::vector<GraphCacheEntry> graph_cache_;
    size_t repacked_bytes_ = 0;
    uint32_t total_cpu_fallback_ops_ = 0;
    uint32_t gpu_ops_dispatched_ = 0;
    uint32_t cpu_fallback_ops_ = 0;
    bool has_non_kv_runtime_shape_ops_ = false;
};

} // namespace

bool is_available() noexcept {
    get_global().ensure_init();
    return get_global().available;
}

const char* device_name() noexcept {
    get_global().ensure_init();
    return get_global().dev_name.c_str();
}

kiri::hal::GraphBackend* create_backend() noexcept {
    return new (std::nothrow) CudaGraphBackend();
}

} // namespace kiri::cuda
