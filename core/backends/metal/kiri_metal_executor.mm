/*
 * kiri_metal_executor.mm — Native Apple Silicon Metal Graph Executor (kiri-runtime v2).
 *
 * Design:
 *   - Runtime MSL compilation via `[MTLDevice newLibraryWithSource:options:error:]`
 *     (zero dependency on `xcrun metal` CLI).
 *   - Unified Memory zero-copy: `sess.arena`, `kv_cache_slots`, and page-aligned
 *     safetensors weights are shared directly between CPU and GPU (`MTLResourceStorageModeShared`).
 *   - Single `MTLCommandBuffer` + single `MTLComputeCommandEncoder` per inference call
 *     (only flushes if an exotic op requires zero-copy CPU fallback).
 *   - Zero heap allocations inside our own graph dispatch data structures during `run()`.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "kiri_metal_backend.hpp"
#include "kiri_metal_kernels_src.hpp"
#include "../../kiri_session_internal.hpp"
#include "../../kiri_trellis_decode.hpp"

#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace kiri::metal {

namespace {

inline size_t align_up_sz(size_t v, size_t a) noexcept {
    return (v + (a - 1)) & ~(a - 1);
}

inline uint32_t pow2_shift(uint32_t g) noexcept {
    if (g < 16u || (g & (g - 1u)) != 0u) return 0u;
    uint32_t s = 0u;
    while ((1u << s) < g) ++s;
    return s;
}

inline int group_cnt(int width, int group) noexcept {
    return (group <= 0) ? 1 : (1 + (width - 1) / group);
}

// Mirror of MSL structs (exact layout)
struct LinearParams {
    uint32_t M, N, K;
    uint32_t group_size, n_g, packed_stride, g_shift, sym;
    uint32_t x_dt, s_dt, z_dt, b_dt, out_dt, res_dt;
    uint32_t has_bias, fused_act, fused_res;
    float res_alpha;
    uint32_t N0, N1;
};

struct E8Params {
    uint32_t M, N, K;
    uint32_t B_blk, k_level, g_blk, n_g, row_bytes;
    uint32_t x_dt, s_dt, b_dt, out_dt, res_dt;
    uint32_t has_bias, fused_act, fused_res;
    float res_alpha;
    uint32_t sr_dt, has_scale_row;
};

struct TrellisParams {
    uint32_t M, N, K;
    uint32_t L, k_bits, tile_n, group_size, n_groups;
    uint32_t n_full, tb_full, tb_last;
    uint64_t full_region;
    uint32_t codebook_mode, seed;
    uint32_t x_dt, s_dt, sr_dt, b_dt, out_dt, res_dt;
    uint32_t has_scale_row, has_bias, fused_act, fused_res;
    float res_alpha;
    uint32_t _pad;
};

struct E8EmbedParams {
    uint32_t M, V, D, B_blk;
    uint32_t k_level, g_blk, n_g, row_bytes;
    uint32_t idx_dt, s_dt, sr_dt, out_dt;
    uint32_t has_scale_row;
};

struct Snake1dParams {
    uint32_t B, C, L;
    uint32_t x_dt, a_dt, y_dt;
};

struct ConcatChunkParams {
    uint64_t outer;
    uint64_t chunk_bytes;
    uint64_t out_outer_stride;
    uint64_t dst_col_off;
};

struct PadParams {
    uint64_t n;
    uint32_t ndim, pad_mode, elem_sz, out_dt;
    float pad_fval;
    uint32_t pad0;
    int64_t pad_ival;
    int64_t in_shape[8];
    int64_t in_strides[8];
    int64_t out_strides[8];
    int64_t pad_before[8];
};

struct EmbedParams {
    uint32_t M, V, D;
    uint32_t idx_dt, w_dt, s_dt, out_dt;
    uint32_t group_size, n_g, has_scales;
};

struct NormParams {
    uint32_t M, D;
    float eps;
    uint32_t x_dt, w_dt, b_dt, y_dt;
    uint32_t has_w, has_b;
};

struct UnaryParams {
    uint64_t n;
    uint32_t opcode, x_dt, y_dt;
    float alpha, beta;
};

struct BinaryParams {
    uint64_t n;
    uint32_t opcode, a_dt, b_dt, y_dt;
    float alpha;
    uint32_t ndim, pad0;
    int64_t strides_a[8];
    int64_t strides_b[8];
    int64_t out_strides[8];
};

struct TransposeParams {
    uint64_t n;
    uint32_t elem_sz, ndim, pad0;
    int64_t strides_a[8];
    int64_t out_strides[8];
};

struct SliceParams {
    uint64_t outer, out_axis, in_axis, inner, start;
    uint32_t elem_sz, pad0;
};

struct GluParams {
    uint64_t outer, half_dim, inner;
    uint32_t x_dt, y_dt, pad0;
};

struct SoftmaxParams {
    uint64_t outer;
    uint32_t axis_dim;
    uint64_t inner;
    uint32_t x_dt, y_dt, is_log;
};

struct RopeParams {
    uint32_t B, H, T, D;
    uint32_t half_dim, rotary_dim;
    int64_t rope_offset;
    uint32_t is_bthd, interleaved, has_dyn_pos;
    uint32_t x_dt, pos_dt, y_dt;
    float attention_factor;
};

struct KvUpdateParams {
    uint64_t outer, count, t_new, max_len, pos, skip, inner;
    uint32_t elem_sz, pad0;
};

struct KvMatParams {
    uint64_t outer, cur_len, max_len, start, inner;
    uint32_t elem_sz;
};

struct SdpaParams {
    uint32_t B, H, H_kv, T_q, T_kv, D, D_v;
    uint32_t k_stride, v_stride, k_start, v_start;
    float scale;
    uint32_t causal, upper_left, has_mask;
    uint32_t q_dt, k_dt, v_dt, m_dt, o_dt;
    int64_t m_stride[4];
};

struct Conv1dParams {
    uint32_t B, C_in, C_out, L_in, L_out, K_w;
    uint32_t stride, pad, dil, groups, pad_mode;
    uint32_t x_dt, w_dt, b_dt, y_dt, has_bias;
};

struct MatmulParams {
    uint32_t batch_count, M, N, K;
    uint32_t trans_a, trans_b;
    float scale;
    uint32_t a_dt, b_dt, o_dt, batch_ndim, pad0;
    int64_t batch_out_strides[8];
    int64_t batch_strides_a[8];
    int64_t batch_strides_b[8];
};

// Process-wide singleton Metal context (device + queue + compiled PSOs + procedural E8 LUTs)
struct MetalContext {
    std::once_flag init_flag;
    std::mutex lut_mu;
    bool ok = false;
    std::string dev_name = "unavailable";
    std::string init_error;

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLBuffer> dummy_buf = nil;

    id<MTLComputePipelineState> pso_copy_bytes = nil;
    id<MTLComputePipelineState> pso_w4_gemv_m1_sym_f32 = nil;
    id<MTLComputePipelineState> pso_w4_gemv_mn = nil;
    id<MTLComputePipelineState> pso_w4_gemm_tiled = nil;
    id<MTLComputePipelineState> pso_w8_gemv_m1 = nil;
    id<MTLComputePipelineState> pso_w8_gemv_mn = nil;
    id<MTLComputePipelineState> pso_w8_gemm_tiled = nil;
    id<MTLComputePipelineState> pso_dense_gemv_m1 = nil;
    id<MTLComputePipelineState> pso_dense_gemm_tiled = nil;
    id<MTLComputePipelineState> pso_e8_gemv_m1 = nil;
    id<MTLComputePipelineState> pso_e8_gemm_tiled = nil;
    id<MTLComputePipelineState> pso_trellis_gemv_kpar = nil;
    id<MTLComputePipelineState> pso_trellis_gemm_kpar = nil;
    id<MTLComputePipelineState> pso_trellis_gemm_mma = nil;
    std::mutex trellis_lut_mu;
    std::vector<std::tuple<int, int, uint32_t, id<MTLBuffer>>> trellis_luts;

    id<MTLBuffer> ensure_trellis_lut(int L, int mode, uint32_t seed) {
        std::lock_guard<std::mutex> lk(trellis_lut_mu);
        for (const auto& e : trellis_luts) {
            if (std::get<0>(e) == L && std::get<1>(e) == mode && std::get<2>(e) == seed) {
                return std::get<3>(e);
            }
        }
        const size_t count = size_t(1) << L;
        std::vector<float> host(count * 2u);
        for (size_t w = 0; w < count; ++w) {
            float u0 = 0.0f, u1 = 0.0f;
            kiri::trellis::decode_codeword(static_cast<uint32_t>(w), mode, seed, u0, u1);
            host[2u * w + 0u] = u0;
            host[2u * w + 1u] = u1;
        }
        id<MTLBuffer> buf = [device newBufferWithBytes:host.data()
                                                length:host.size() * sizeof(float)
                                               options:MTLResourceStorageModeShared];
        if (!buf) return nil;
        trellis_luts.emplace_back(L, mode, seed, buf);
        return buf;
    }
    id<MTLComputePipelineState> pso_shared_fwht = nil;
    id<MTLComputePipelineState> pso_embedding = nil;
    id<MTLComputePipelineState> pso_rms_norm = nil;
    id<MTLComputePipelineState> pso_fused_res_rms = nil;
    id<MTLComputePipelineState> pso_layer_norm = nil;
    id<MTLComputePipelineState> pso_fused_swiglu = nil;
    id<MTLComputePipelineState> pso_unary_op = nil;
    id<MTLComputePipelineState> pso_binary_op = nil;
    id<MTLComputePipelineState> pso_transpose = nil;
    id<MTLComputePipelineState> pso_slice = nil;
    id<MTLComputePipelineState> pso_glu = nil;
    id<MTLComputePipelineState> pso_softmax = nil;
    id<MTLComputePipelineState> pso_rope = nil;
    id<MTLComputePipelineState> pso_kv_update = nil;
    id<MTLComputePipelineState> pso_kv_materialize = nil;
    id<MTLComputePipelineState> pso_sdpa_sg = nil;
    id<MTLComputePipelineState> pso_sdpa_splitkv = nil;
    id<MTLComputePipelineState> pso_conv1d = nil;
    id<MTLComputePipelineState> pso_matmul = nil;
    id<MTLComputePipelineState> pso_e8_embedding = nil;
    id<MTLComputePipelineState> pso_snake1d = nil;
    id<MTLComputePipelineState> pso_concat_chunk = nil;
    id<MTLComputePipelineState> pso_pad = nil;
    id<MTLComputePipelineState> pso_copy_cast = nil;

    id<MTLBuffer> e8_lut[7] = {nil, nil, nil, nil, nil, nil, nil};

    bool ensure_init() {
        std::call_once(init_flag, [&]() {
            @autoreleasepool {
                device = MTLCreateSystemDefaultDevice();
                if (!device) {
                    init_error = "No Metal device available";
                    return;
                }
                NSString* nm = [device name];
                dev_name = nm ? std::string([nm UTF8String]) : "Apple Metal GPU";
                queue = [device newCommandQueue];
                if (!queue) {
                    init_error = "Failed to create MTLCommandQueue";
                    return;
                }
                MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
                if (@available(macOS 15.0, *)) {
                    opts.mathMode = MTLMathModeFast;
                } else
#endif
                {
                    #pragma clang diagnostic push
                    #pragma clang diagnostic ignored "-Wdeprecated-declarations"
                    opts.fastMathEnabled = YES;
                    #pragma clang diagnostic pop
                }
                NSError* err = nil;
                NSString* src = [NSString stringWithUTF8String:kMetalKernelsSource];
                library = [device newLibraryWithSource:src options:opts error:&err];
                if (!library) {
                    init_error = err ? std::string([[err localizedDescription] UTF8String])
                                     : "Failed to compile Metal shaders";
                    return;
                }
                auto make_pso = [&](const char* fn_name) -> id<MTLComputePipelineState> {
                    NSString* ns = [NSString stringWithUTF8String:fn_name];
                    id<MTLFunction> fn = [library newFunctionWithName:ns];
                    if (!fn) {
                        init_error = std::string("Missing Metal kernel: ") + fn_name;
                        return nil;
                    }
                    NSError* perr = nil;
                    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&perr];
                    if (!pso) {
                        init_error = perr ? std::string([[perr localizedDescription] UTF8String])
                                          : (std::string("Failed PSO: ") + fn_name);
                    }
                    return pso;
                };

                pso_copy_bytes        = make_pso("kiri_copy_bytes");
                pso_w4_gemv_m1_sym_f32= make_pso("kiri_w4_gemv_m1_sym_f32");
                pso_w4_gemv_mn        = make_pso("kiri_w4_gemv_mn");
                pso_w4_gemm_tiled     = make_pso("kiri_w4_gemm_tiled");
                pso_w8_gemv_m1        = make_pso("kiri_w8_gemv_m1");
                pso_w8_gemv_mn        = make_pso("kiri_w8_gemv_mn");
                pso_w8_gemm_tiled     = make_pso("kiri_w8_gemm_tiled");
                pso_dense_gemv_m1     = make_pso("kiri_dense_gemv_m1");
                pso_dense_gemm_tiled  = make_pso("kiri_dense_gemm_tiled");
                pso_e8_gemv_m1        = make_pso("kiri_e8_gemv_m1");
                pso_e8_gemm_tiled     = make_pso("kiri_e8_gemm_tiled");
                pso_trellis_gemv_kpar = make_pso("kiri_trellis_gemv_kpar");
                pso_trellis_gemm_kpar = make_pso("kiri_trellis_gemm_kpar");
                pso_trellis_gemm_mma  = make_pso("kiri_trellis_gemm_mma");
                pso_shared_fwht       = make_pso("kiri_shared_fwht");
                pso_embedding         = make_pso("kiri_embedding");
                pso_rms_norm          = make_pso("kiri_rms_norm");
                pso_fused_res_rms     = make_pso("kiri_fused_residual_rms_norm");
                pso_layer_norm        = make_pso("kiri_layer_norm");
                pso_fused_swiglu      = make_pso("kiri_fused_swiglu");
                pso_unary_op          = make_pso("kiri_unary_op");
                pso_binary_op         = make_pso("kiri_binary_op");
                pso_transpose         = make_pso("kiri_transpose");
                pso_slice             = make_pso("kiri_slice");
                pso_glu               = make_pso("kiri_glu");
                pso_softmax           = make_pso("kiri_softmax");
                pso_rope              = make_pso("kiri_rope");
                pso_kv_update         = make_pso("kiri_kv_cache_update");
                pso_kv_materialize    = make_pso("kiri_kv_cache_materialize");
                pso_sdpa_sg           = make_pso("kiri_sdpa_sg");
                pso_sdpa_splitkv      = make_pso("kiri_sdpa_splitkv");
                pso_conv1d            = make_pso("kiri_conv1d");
                pso_matmul            = make_pso("kiri_matmul");
                pso_e8_embedding      = make_pso("kiri_e8_embedding");
                pso_snake1d           = make_pso("kiri_snake1d");
                pso_concat_chunk      = make_pso("kiri_concat_chunk");
                pso_pad               = make_pso("kiri_pad");
                pso_copy_cast         = make_pso("kiri_copy_cast");

                if (!init_error.empty()) return;

                dummy_buf = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
                std::memset([dummy_buf contents], 0, 64);
                ok = true;
            }
        });
        return ok;
    }

    id<MTLBuffer> ensure_e8_lut(int k_level) {
        if (k_level < 2 || k_level > 4) return nil;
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
        const size_t out_bytes = static_cast<size_t>(n_codes) * 8 * sizeof(float);
        id<MTLBuffer> buf = [device newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
        if (!buf) return nil;
        int rc = kiri_cpu_e8_dequant_rows(
            codes.data(), scales.data(), KIRI_DTYPE_F32,
            static_cast<float*>([buf contents]),
            0, n_codes, n_codes, 8, k_level, 1
        );
        if (rc != 0) return nil;
        e8_lut[k_level] = buf;
        return buf;
    }
};

MetalContext& get_ctx() {
    static MetalContext ctx;
    return ctx;
}

struct BufRef {
    __unsafe_unretained id<MTLBuffer> buf = nil;
    size_t offset = 0;
};

struct MetalOpBinding {
    BufRef w[8];
    BufRef w_scale_row;
    BufRef rope_inv_freq;
    bool gpu_supported = false;
};

class MetalGraphBackend final : public kiri::hal::GraphBackend {
public:
    ~MetalGraphBackend() override {
        kv_bufs_.clear();
        bindings_.clear();
        arena_buf_ = nil;
        scratch_buf_ = nil;
        weights_buf_ = nil;
        extra_buf_ = nil;
    }

    KiriBackendKind kind() const noexcept override { return KIRI_BACKEND_METAL; }
    const char* name() const noexcept override { return "metal"; }
    size_t repacked_bytes() const noexcept override { return repacked_bytes_; }
    uint32_t gpu_ops_dispatched() const noexcept override { return gpu_ops_dispatched_; }
    uint32_t cpu_fallback_ops() const noexcept override { return cpu_fallback_ops_; }

    bool compile(KiriSession& sess, const KiriSessionOptions& opts, kiri::Str& err) override {
        (void)opts;
        MetalContext& ctx = get_ctx();
        if (!ctx.ensure_init()) {
            err = ctx.init_error.empty() ? "Metal initialization failed" : ctx.init_error.c_str();
            return false;
        }
        ctx_ = &ctx;

        // 1. Allocate Unified Memory activation arena (MTLResourceStorageModeShared)
        const size_t arena_alloc = align_up_sz(sess.arena_bytes == 0 ? 64 : sess.arena_bytes, 64);
        arena_buf_ = [ctx.device newBufferWithLength:arena_alloc options:MTLResourceStorageModeShared];
        if (!arena_buf_) {
            err = "Failed to allocate Metal shared activation arena";
            return false;
        }
        std::memset([arena_buf_ contents], 0, arena_alloc);
        sess.arena = static_cast<uint8_t*>([arena_buf_ contents]);
        sess.arena_owned_by_backend = true;

        // 2. Allocate Unified Memory KV-cache buffers
        kv_bufs_.resize(sess.kv_cache_slots.size(), nil);
        for (size_t i = 0; i < sess.kv_cache_slots.size(); ++i) {
            auto& slot = sess.kv_cache_slots[i];
            const size_t cap = align_up_sz(slot.capacity_bytes == 0 ? 64 : slot.capacity_bytes, 64);
            id<MTLBuffer> kb = [ctx.device newBufferWithLength:cap options:MTLResourceStorageModeShared];
            if (!kb) {
                err = "Failed to allocate Metal KV cache buffer";
                return false;
            }
            std::memset([kb contents], 0, cap);
            kv_bufs_[i] = kb;
            slot.data = static_cast<uint8_t*>([kb contents]);
            slot.owned_by_backend = true;
        }

        // 3. Wrap safetensors weights zero-copy (page-aligned) when possible
        const uint8_t* raw_ptr = sess.weights.raw_data();
        const size_t raw_sz = sess.weights.raw_size();
        const size_t page_sz = static_cast<size_t>(::getpagesize());
        if (raw_ptr && raw_sz > 0) {
            const bool ptr_aligned = (reinterpret_cast<uintptr_t>(raw_ptr) % page_sz) == 0;
            const size_t aligned_sz = align_up_sz(raw_sz, page_sz);
            if (ptr_aligned && (sess.weights.is_mmap() || (raw_sz % page_sz) == 0)) {
                weights_buf_ = [ctx.device newBufferWithBytesNoCopy:const_cast<uint8_t*>(raw_ptr)
                                                             length:aligned_sz
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
            }
            if (!weights_buf_) {
                weights_buf_ = [ctx.device newBufferWithBytes:raw_ptr
                                                       length:raw_sz
                                                      options:MTLResourceStorageModeShared];
            }
            if (!weights_buf_) {
                err = "Failed to wrap/copy weights into Metal buffer";
                return false;
            }
        }

        // 4. Pack non-contiguous / repacked / unaligned weights + RoPE inv_freq into extra_buf_
        std::vector<uint8_t> extra_staging;
        std::unordered_map<const void*, size_t> ptr_to_extra_off;
        auto resolve_weight = [&](const TensorView* tv) -> BufRef {
            if (!tv || !tv->ptr || tv->nbytes == 0) return {ctx.dummy_buf, 0};
            if (weights_buf_ && raw_ptr &&
                tv->ptr >= raw_ptr && tv->ptr + tv->nbytes <= raw_ptr + raw_sz) {
                const size_t off = static_cast<size_t>(tv->ptr - raw_ptr);
                // Metal device buffers are 256B+ aligned at offset 0; safetensors tensors
                // are 8-byte aligned (matching uint2 / float2 / long loads in MSL kernels).
                if ((off & 7u) == 0u) {
                    return {weights_buf_, off};
                }
            }
            auto it = ptr_to_extra_off.find(tv->ptr);
            if (it != ptr_to_extra_off.end()) {
                return {nil, it->second}; // patched to extra_buf_ below
            }
            const size_t off = align_up_sz(extra_staging.size(), 64);
            extra_staging.resize(off + tv->nbytes);
            std::memcpy(extra_staging.data() + off, tv->ptr, tv->nbytes);
            ptr_to_extra_off[tv->ptr] = off;
            repacked_bytes_ += tv->nbytes;
            return {nil, off};
        };

        // Grouped projections can refer directly to consecutive file ranges.
        // Otherwise gather once in the Metal buffer, never in session-owned RAM.
        auto resolve_group = [&](const CompiledOp& op, bool scales) -> BufRef {
            const auto* first = scales ? op.w1 : op.w0;
            if (!op.horiz_count) return resolve_weight(first);
            size_t bytes = 0;
            bool contiguous = true;
            for (int k = 0; k < op.horiz_count; ++k) {
                const auto& part = sess.ops[op.horiz_ops[k]];
                const auto* tv = scales ? part.w1 : part.w0;
                contiguous &= uintptr_t(tv->ptr) == uintptr_t(first->ptr) + bytes;
                bytes += tv->nbytes;
            }
            if (contiguous && weights_buf_ && raw_ptr && first->ptr >= raw_ptr &&
                first->ptr + bytes <= raw_ptr + raw_sz && ((first->ptr - raw_ptr) & 7) == 0)
                return resolve_weight(first);

            const size_t off = align_up_sz(extra_staging.size(), 64);
            extra_staging.resize(off + bytes);
            auto* dst = extra_staging.data() + off;
            for (int k = 0; k < op.horiz_count; ++k) {
                const auto& part = sess.ops[op.horiz_ops[k]];
                const auto* tv = scales ? part.w1 : part.w0;
                std::memcpy(dst, tv->ptr, tv->nbytes);
                dst += tv->nbytes;
            }
            repacked_bytes_ += bytes;
            return {nil, off};
        };

        std::vector<size_t> rope_extra_off(sess.rope_tables.size(), 0);
        for (size_t i = 0; i < sess.rope_tables.size(); ++i) {
            const auto& tab = sess.rope_tables[i];
            const size_t off = align_up_sz(extra_staging.size(), 64);
            const size_t nb = tab.inv_freq.size() * sizeof(float);
            extra_staging.resize(off + nb);
            float* dst = reinterpret_cast<float*>(extra_staging.data() + off);
            for (size_t j = 0; j < tab.inv_freq.size(); ++j) {
                dst[j] = static_cast<float>(tab.inv_freq[j]);
            }
            rope_extra_off[i] = off;
        }

        // 5. Bind every compiled op & determine GPU vs CPU fallback
        size_t max_fwht_scratch = 0;
        bindings_.resize(sess.ops.size());
        for (size_t i = 0; i < sess.ops.size(); ++i) {
            const CompiledOp& op = sess.ops[i];
            MetalOpBinding& b = bindings_[i];
            if (op.kind == OpKind::Nop) {
                b.gpu_supported = true;
                continue;
            }
            b.w[0] = resolve_group(op, false);
            b.w[1] = resolve_group(op, true);
            b.w[2] = resolve_weight(op.w2);
            b.w[3] = resolve_weight(op.w3);
            b.w[4] = resolve_weight(op.w4);
            b.w[5] = resolve_weight(op.w5);
            b.w[6] = resolve_weight(op.w6);
            b.w[7] = resolve_weight(op.w7);
            b.w_scale_row = resolve_weight(op.w_scale_row);
            if (op.rope_table_idx >= 0 && static_cast<size_t>(op.rope_table_idx) < rope_extra_off.size()) {
                b.rope_inv_freq = {nil, rope_extra_off[static_cast<size_t>(op.rope_table_idx)]};
            }
            b.gpu_supported = check_op_supported(op);
            if (op.kind == OpKind::Sdpa) {
                // The register arrays must fit the largest runtime width.
                const auto& q = sess.graph.tensors[op.in_tensor_idx[0]].max_shape;
                const auto& v = sess.graph.tensors[op.in_tensor_idx[2]].max_shape;
                b.gpu_supported = b.gpu_supported && q.back() <= 256 && v.back() <= 256;
            }
            if ((op.kind == OpKind::E8Linear || op.kind == OpKind::E8Embedding) && b.gpu_supported) {
                if (op.k_level <= 4 && !ctx.ensure_e8_lut(op.k_level)) {
                    b.gpu_supported = false;
                } else if (op.kind == OpKind::E8Linear && op.w2 != nullptr && !op.flag0) {
                    const size_t need = size_t(sess.graph.tensors[op.in_tensor_idx[0]].numel()) *
                                        dtype_nbytes(op.in_dtypes[0]);
                    if (need > max_fwht_scratch) max_fwht_scratch = need;
                }
            }
            if (op.kind == OpKind::TrellisLinear && b.gpu_supported) {
                if (op.trellis_codebook == kiri::trellis::kCodebookGaussInv &&
                    !ctx.ensure_trellis_lut(op.trellis_L, op.trellis_codebook, op.trellis_seed)) {
                    b.gpu_supported = false;
                } else if (op.w2 != nullptr && !op.flag0) {
                    const size_t need = size_t(sess.graph.tensors[op.in_tensor_idx[0]].numel()) *
                                        dtype_nbytes(op.in_dtypes[0]);
                    if (need > max_fwht_scratch) max_fwht_scratch = need;
                }
            }
        }

        if (!extra_staging.empty()) {
            const size_t esz = align_up_sz(extra_staging.size(), 64);
            extra_buf_ = [ctx.device newBufferWithLength:esz options:MTLResourceStorageModeShared];
            if (!extra_buf_) {
                err = "Failed to allocate Metal extra weights buffer";
                return false;
            }
            std::memcpy([extra_buf_ contents], extra_staging.data(), extra_staging.size());
        } else {
            extra_buf_ = ctx.dummy_buf;
        }
        // Patch nil buf refs to extra_buf_
        for (size_t i = 0; i < bindings_.size(); ++i) {
            for (int k = 0; k < 8; ++k) {
                if (bindings_[i].w[k].buf == nil) bindings_[i].w[k].buf = extra_buf_;
            }
            if (bindings_[i].w_scale_row.buf == nil) bindings_[i].w_scale_row.buf = extra_buf_;
            if (sess.ops[i].rope_table_idx >= 0 && bindings_[i].rope_inv_freq.buf == nil) {
                bindings_[i].rope_inv_freq.buf = extra_buf_;
            }
        }

        if (max_fwht_scratch > 0) {
            scratch_buf_ = [ctx.device newBufferWithLength:align_up_sz(max_fwht_scratch, 64)
                                                   options:MTLResourceStorageModeShared];
            if (!scratch_buf_) {
                err = "Failed to allocate Metal FWHT scratch buffer";
                return false;
            }
        }

        return true;
    }

    int reset_state(KiriSession&) override {
        return KIRI_OK;
    }

    int run(KiriSession& sess) override {
        @autoreleasepool {
            MetalContext& ctx = *ctx_;
            id<MTLCommandBuffer> cb = nil;
            id<MTLComputeCommandEncoder> enc = nil;

            auto ensure_enc = [&]() {
                if (!cb) {
                    cb = [ctx.queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                }
            };
            auto flush_enc = [&]() -> int {
                if (!cb) return KIRI_OK;
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                int rc = KIRI_OK;
                if ([cb status] == MTLCommandBufferStatusError) {
                    NSError* e = [cb error];
                    sess.last_error = e ? std::string([[e localizedDescription] UTF8String]).c_str()
                                        : "Metal command buffer execution failed";
                    rc = KIRI_ERR_INTERNAL;
                }
                enc = nil;
                cb = nil;
                return rc;
            };

            const size_t n_ops = sess.ops.size();
            gpu_ops_dispatched_ = 0;
            cpu_fallback_ops_ = 0;
            if (!sess.has_runtime_shape_ops && sess.shapes_dirty) {
                if (!kiri::propagate_runtime_shapes_cpu(sess)) {
                    if (sess.last_error.empty()) sess.last_error = "Dynamic runtime shape propagation failed";
                    return KIRI_ERR_SHAPE;
                }
                sess.shapes_dirty = false;
            }

            for (size_t i = 0; i < n_ops; ++i) {
                CompiledOp& op = sess.ops[i];
                if (sess.has_runtime_shape_ops) {
                    if (!kiri::propagate_single_op_shape_cpu(sess, i, sess.last_error)) {
                        int frc = flush_enc();
                        (void)frc;
                        if (sess.last_error.empty()) sess.last_error = "Dynamic shape propagation failed at op #" + kiri::to_str(i);
                        return KIRI_ERR_SHAPE;
                    }
                }
                if (op.kind == OpKind::Nop) continue;
                if (!op.out_numel && op.kind != OpKind::KvCacheUpdate && op.kind != OpKind::LengthRegulate) continue;
                if (op.kind == OpKind::Reshape && op.is_zero_copy_reshape) continue;

                const MetalOpBinding& b = bindings_[i];
                if (!b.gpu_supported) {
                    int frc = flush_enc();
                    if (frc != KIRI_OK) return frc;
                    int rc = kiri::execute_op_cpu(sess, op);
                    if (rc != KIRI_OK) {
                        sess.last_error = "CPU fallback op #" + kiri::to_str(i) + " failed with status " + kiri::to_str(rc);
                        return rc;
                    }
                    cpu_fallback_ops_++;
                    continue;
                }

                ensure_enc();
                int rc = encode_op(sess, ctx, enc, op, b);
                if (rc != KIRI_OK) {
                    (void)flush_enc();
                    sess.last_error = "Metal op #" + kiri::to_str(i) + " encode failed with status " + kiri::to_str(rc);
                    return rc;
                }
                gpu_ops_dispatched_++;
            }
            if (sess.has_runtime_shape_ops) sess.shapes_dirty = false;
            return flush_enc();
        }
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
                return op.w0 && op.w1 && (op.k_level >= 2 && op.k_level <= 6) &&
                       op.w3 == nullptr && op.w5 == nullptr &&
                       (op.w1->dtype != KIRI_DTYPE_U8 || op.w_scale_row != nullptr) &&
                       (op.w2 == nullptr || op.flag0 || op.block_size <= 1024) &&
                       is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::TrellisLinear:
                return op.w0 && op.w1 && op.w3 == nullptr && op.w_sp_row_ptr == nullptr &&
                       kiri::trellis::is_supported_L(op.trellis_L) &&
                       (op.trellis_k_bits >= 2 && op.trellis_k_bits <= 6 && op.trellis_k_bits < op.trellis_L) &&
                       (op.w1->dtype != KIRI_DTYPE_U8 || op.w_scale_row != nullptr) &&
                       (op.w2 == nullptr || op.flag0 || op.block_size <= 1024) &&
                       is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::E8Embedding:
                return op.w0 && op.w1 && (op.k_level >= 2 && op.k_level <= 6) &&
                       (op.w1->dtype != KIRI_DTYPE_U8 || op.w3 != nullptr) &&
                       (op.w2 == nullptr || (op.block_size <= 1024 && (op.K % op.block_size) == 0)) &&
                       is_gpu_float(op.out_dtype) &&
                       (op.in_dtypes[0] == KIRI_DTYPE_I64 || op.in_dtypes[0] == KIRI_DTYPE_I32);
            case OpKind::Snake1d:
                return op.w0 && is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.w0->dtype) && is_gpu_float(op.out_dtype);
            case OpKind::Concat:
                if (op.num_inputs < 1 || op.inner_size <= 0) return false;
                for (int j = 0; j < op.num_inputs; ++j)
                    if (op.in_dtypes[j] != op.out_dtype) return false;
                return true;
            case OpKind::Pad:
                return op.ndim <= KIRI_MAX_RANK;
            case OpKind::Constant:
                return op.w0 != nullptr;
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

    size_t arena_off(const KiriSession& sess, size_t tidx) const noexcept {
        return static_cast<size_t>(sess.graph.tensors[tidx].arena_offset);
    }

    void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint64_t total, NSUInteger tg = 128) const {
        if (total == 0) return;
        const NSUInteger max_t = [pso maxTotalThreadsPerThreadgroup];
        if (tg > max_t) tg = max_t;
        if (tg == 0) tg = 1;
        const NSUInteger groups = static_cast<NSUInteger>((total + tg - 1) / tg);
        [enc setComputePipelineState:pso];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }

    int encode_op(
        KiriSession& sess,
        MetalContext& ctx,
        id<MTLComputeCommandEncoder> enc,
        CompiledOp& op,
        const MetalOpBinding& b
    ) {
        switch (op.kind) {
            case OpKind::Reshape: {
                const size_t src_off = arena_off(sess, op.in_tensor_idx[0]);
                const size_t dst_off = arena_off(sess, op.out_tensor_idx);
                if (src_off == dst_off) return KIRI_OK;
                uint64_t nb = static_cast<uint64_t>(op.out_numel) * dtype_nbytes(op.out_dtype);
                [enc setComputePipelineState:ctx.pso_copy_bytes];
                [enc setBuffer:arena_buf_ offset:src_off atIndex:0];
                [enc setBuffer:arena_buf_ offset:dst_off atIndex:1];
                [enc setBytes:&nb length:sizeof(nb) atIndex:2];
                const uint64_t n4 = (nb + 3ul) >> 2u;
                dispatch_1d(enc, ctx.pso_copy_bytes, n4, 256);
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

                size_t y0_off, y1_off, y2_off;
                if (op.horiz_count >= 2) {
                    p.N0 = static_cast<uint32_t>(op.horiz_N[0]);
                    p.N1 = (op.horiz_count >= 3) ? static_cast<uint32_t>(op.horiz_N[1]) : 0u;
                    y0_off = arena_off(sess, op.horiz_out_tidx[0]);
                    y1_off = (op.horiz_count >= 3) ? arena_off(sess, op.horiz_out_tidx[1]) : y0_off;
                    y2_off = arena_off(sess, op.horiz_out_tidx[op.horiz_count - 1]);
                } else {
                    p.N0 = p.N; p.N1 = 0u;
                    y0_off = y1_off = y2_off = arena_off(sess, op.out_tensor_idx);
                }

                const size_t x_off = arena_off(sess, op.in_tensor_idx[0]);
                const size_t res_off = op.fused_residual ? arena_off(sess, op.in_tensor_idx[1]) : 0;
                [enc setBuffer:arena_buf_ offset:x_off atIndex:0];
                [enc setBuffer:b.w[0].buf offset:b.w[0].offset atIndex:1];
                [enc setBuffer:b.w[1].buf offset:b.w[1].offset atIndex:2];
                [enc setBuffer:b.w[2].buf offset:b.w[2].offset atIndex:3];
                [enc setBuffer:b.w[3].buf offset:b.w[3].offset atIndex:4];
                [enc setBuffer:arena_buf_ offset:y0_off atIndex:5];
                [enc setBuffer:arena_buf_ offset:y1_off atIndex:6];
                [enc setBuffer:arena_buf_ offset:y2_off atIndex:7];
                [enc setBuffer:arena_buf_ offset:res_off atIndex:8];
                [enc setBytes:&p length:sizeof(p) atIndex:9];

                if (p.M == 1u) {
                    if (is_w4 && p.sym && p.x_dt == 0u) {
                        [enc setComputePipelineState:ctx.pso_w4_gemv_m1_sym_f32];
                        const NSUInteger tg = static_cast<NSUInteger>((p.N + 15u) / 16u);
                        [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (!is_w4) {
                        [enc setComputePipelineState:ctx.pso_w8_gemv_m1];
                        const NSUInteger tg = static_cast<NSUInteger>((p.N + 15u) / 16u);
                        [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:ctx.pso_w4_gemv_mn];
                        const NSUInteger tg = static_cast<NSUInteger>((p.N + 3u) / 4u);
                        [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else if (p.M <= 8u) {
                    [enc setComputePipelineState:is_w4 ? ctx.pso_w4_gemv_mn : ctx.pso_w8_gemv_mn];
                    const NSUInteger tg = static_cast<NSUInteger>((p.N + 3u) / 4u);
                    [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:is_w4 ? ctx.pso_w4_gemm_tiled : ctx.pso_w8_gemm_tiled];
                    const NSUInteger gx = static_cast<NSUInteger>((p.N + 31u) / 32u);
                    const NSUInteger gy = static_cast<NSUInteger>((p.M + 15u) / 16u);
                    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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

                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:b.w[0].buf offset:b.w[0].offset atIndex:1];
                [enc setBuffer:b.w[1].buf offset:b.w[1].offset atIndex:2];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:3];
                [enc setBuffer:arena_buf_ offset:(op.fused_residual ? arena_off(sess, op.in_tensor_idx[1]) : 0) atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];

                if (p.M == 1u) {
                    [enc setComputePipelineState:ctx.pso_dense_gemv_m1];
                    const NSUInteger tg = static_cast<NSUInteger>((p.N + 3u) / 4u);
                    [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:ctx.pso_dense_gemm_tiled];
                    const NSUInteger gx = static_cast<NSUInteger>((p.N + 31u) / 32u);
                    const NSUInteger gy = static_cast<NSUInteger>((p.M + 15u) / 16u);
                    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                return KIRI_OK;
            }

            case OpKind::SharedFwht: {
                uint32_t M = static_cast<uint32_t>(op.M);
                uint32_t K = static_cast<uint32_t>(op.K);
                uint32_t blk = static_cast<uint32_t>(op.block_size);
                uint32_t x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                uint32_t y_dt = static_cast<uint32_t>(op.out_dtype);
                uint32_t has_s = op.w0 ? 1u : 0u;
                uint32_t inv = op.flag0 ? 1u : 0u;
                [enc setComputePipelineState:ctx.pso_shared_fwht];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:b.w[0].buf offset:b.w[0].offset atIndex:1];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:2];
                [enc setBytes:&M length:4 atIndex:3];
                [enc setBytes:&K length:4 atIndex:4];
                [enc setBytes:&blk length:4 atIndex:5];
                [enc setBytes:&x_dt length:4 atIndex:6];
                [enc setBytes:&y_dt length:4 atIndex:7];
                [enc setBytes:&has_s length:4 atIndex:8];
                [enc setBytes:&inv length:4 atIndex:9];
                const NSUInteger n_tg = static_cast<NSUInteger>(M * (K / blk));
                const NSUInteger tg_sz = (blk < 256u) ? blk : 256u;
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
                return KIRI_OK;
            }

            case OpKind::E8Linear: {
                id<MTLBuffer> x_buf = arena_buf_;
                size_t x_off = arena_off(sess, op.in_tensor_idx[0]);
                if (op.w2 != nullptr && !op.flag0) {
                    uint32_t M = static_cast<uint32_t>(op.M);
                    uint32_t K = static_cast<uint32_t>(op.K);
                    uint32_t blk = static_cast<uint32_t>(op.block_size);
                    uint32_t x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                    uint32_t has_s = 1u, inv = 0u;
                    [enc setComputePipelineState:ctx.pso_shared_fwht];
                    [enc setBuffer:arena_buf_ offset:x_off atIndex:0];
                    [enc setBuffer:b.w[2].buf offset:b.w[2].offset atIndex:1];
                    [enc setBuffer:scratch_buf_ offset:0 atIndex:2];
                    [enc setBytes:&M length:4 atIndex:3];
                    [enc setBytes:&K length:4 atIndex:4];
                    [enc setBytes:&blk length:4 atIndex:5];
                    [enc setBytes:&x_dt length:4 atIndex:6];
                    [enc setBytes:&x_dt length:4 atIndex:7];
                    [enc setBytes:&has_s length:4 atIndex:8];
                    [enc setBytes:&inv length:4 atIndex:9];
                    const NSUInteger n_tg = static_cast<NSUInteger>(M * (K / blk));
                    const NSUInteger tg_sz = (blk < 256u) ? blk : 256u;
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
                    x_buf = scratch_buf_;
                    x_off = 0;
                }
                id<MTLBuffer> lut = (op.k_level <= 4) ? ctx.ensure_e8_lut(op.k_level) : ctx.dummy_buf;
                E8Params p{};
                p.M = static_cast<uint32_t>(op.M);
                p.N = static_cast<uint32_t>(op.N);
                p.K = static_cast<uint32_t>(op.K);
                p.B_blk = static_cast<uint32_t>((op.K + 7) / 8);
                p.k_level = static_cast<uint32_t>(op.k_level);
                p.g_blk = static_cast<uint32_t>((op.group_blocks <= 0) ? p.B_blk : static_cast<uint32_t>(op.group_blocks));
                p.n_g = (p.B_blk + p.g_blk - 1u) / p.g_blk;
                p.row_bytes = static_cast<uint32_t>((p.B_blk * 4u * p.k_level + 7u) / 8u);
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.s_dt = static_cast<uint32_t>(op.w1->dtype);
                p.b_dt = op.w7 ? static_cast<uint32_t>(op.w7->dtype) : 0u;
                p.out_dt = static_cast<uint32_t>(op.out_dtype);
                p.res_dt = op.fused_residual ? static_cast<uint32_t>(op.in_dtypes[1]) : 0u;
                p.has_bias = op.w7 ? 1u : 0u;
                p.fused_act = static_cast<uint32_t>(op.fused_act);
                p.fused_res = op.fused_residual ? 1u : 0u;
                p.res_alpha = op.fused_residual_alpha;
                p.sr_dt = op.w_scale_row ? static_cast<uint32_t>(op.w_scale_row->dtype) : 0u;
                p.has_scale_row = (op.w1->dtype == KIRI_DTYPE_U8 && op.w_scale_row) ? 1u : 0u;

                [enc setBuffer:x_buf offset:x_off atIndex:0];
                [enc setBuffer:b.w[0].buf offset:b.w[0].offset atIndex:1];
                [enc setBuffer:b.w[1].buf offset:b.w[1].offset atIndex:2];
                [enc setBuffer:b.w[7].buf offset:b.w[7].offset atIndex:3];
                [enc setBuffer:lut offset:0 atIndex:4];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:5];
                [enc setBuffer:arena_buf_ offset:(op.fused_residual ? arena_off(sess, op.in_tensor_idx[1]) : 0) atIndex:6];
                [enc setBuffer:b.w_scale_row.buf offset:b.w_scale_row.offset atIndex:7];
                [enc setBytes:&p length:sizeof(p) atIndex:8];

                if (p.M == 1u && (p.K & 7u) == 0u) {
                    [enc setComputePipelineState:ctx.pso_e8_gemv_m1];
                    const NSUInteger tg = static_cast<NSUInteger>((p.N + 3u) / 4u);
                    [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:ctx.pso_e8_gemm_tiled];
                    const NSUInteger gx = static_cast<NSUInteger>((p.N + 31u) / 32u);
                    const NSUInteger gy = static_cast<NSUInteger>((p.M + 15u) / 16u);
                    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                return KIRI_OK;
            }

            case OpKind::TrellisLinear: {
                id<MTLBuffer> x_buf = arena_buf_;
                size_t x_off = arena_off(sess, op.in_tensor_idx[0]);
                if (op.w2 != nullptr && !op.flag0) {
                    uint32_t M = static_cast<uint32_t>(op.M);
                    uint32_t K = static_cast<uint32_t>(op.K);
                    uint32_t blk = static_cast<uint32_t>(op.block_size);
                    uint32_t x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                    uint32_t has_s = 1u, inv = 0u;
                    [enc setComputePipelineState:ctx.pso_shared_fwht];
                    [enc setBuffer:arena_buf_ offset:x_off atIndex:0];
                    [enc setBuffer:b.w[2].buf offset:b.w[2].offset atIndex:1];
                    [enc setBuffer:scratch_buf_ offset:0 atIndex:2];
                    [enc setBytes:&M length:4 atIndex:3];
                    [enc setBytes:&K length:4 atIndex:4];
                    [enc setBytes:&blk length:4 atIndex:5];
                    [enc setBytes:&x_dt length:4 atIndex:6];
                    [enc setBytes:&x_dt length:4 atIndex:7];
                    [enc setBytes:&has_s length:4 atIndex:8];
                    [enc setBytes:&inv length:4 atIndex:9];
                    const NSUInteger n_tg = static_cast<NSUInteger>(M * (K / blk));
                    const NSUInteger tg_sz = (blk < 256u) ? blk : 256u;
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
                    x_buf = scratch_buf_;
                    x_off = 0;
                }
                id<MTLBuffer> lut = (op.trellis_codebook == kiri::trellis::kCodebookGaussInv)
                    ? ctx.ensure_trellis_lut(op.trellis_L, op.trellis_codebook, op.trellis_seed)
                    : ctx.dummy_buf;
                const uint32_t n_full = static_cast<uint32_t>(op.N / op.trellis_tile_n);
                const uint32_t rem = static_cast<uint32_t>(op.N % op.trellis_tile_n);
                const uint32_t n_tiles = n_full + (rem > 0u ? 1u : 0u);
                TrellisParams p{};
                p.M = static_cast<uint32_t>(op.M);
                p.N = static_cast<uint32_t>(op.N);
                p.K = static_cast<uint32_t>(op.K);
                p.L = static_cast<uint32_t>(op.trellis_L);
                p.k_bits = static_cast<uint32_t>(op.trellis_k_bits);
                p.tile_n = static_cast<uint32_t>(op.trellis_tile_n);
                p.group_size = static_cast<uint32_t>(op.group_size);
                p.n_groups = (p.K + p.group_size - 1u) / p.group_size;
                p.n_full = n_full;
                p.tb_full = static_cast<uint32_t>(kiri::trellis::tile_bytes(op.trellis_tile_n, op.trellis_L, op.trellis_k_bits));
                p.tb_last = (rem > 0u) ? static_cast<uint32_t>(kiri::trellis::tile_bytes(static_cast<int>(rem), op.trellis_L, op.trellis_k_bits)) : 0u;
                p.full_region = uint64_t(p.n_full) * uint64_t(p.K) * uint64_t(p.tb_full);
                p.codebook_mode = static_cast<uint32_t>(op.trellis_codebook);
                p.seed = op.trellis_seed;
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.s_dt = static_cast<uint32_t>(op.w1->dtype);
                p.sr_dt = op.w_scale_row ? static_cast<uint32_t>(op.w_scale_row->dtype) : 0u;
                p.b_dt = op.w7 ? static_cast<uint32_t>(op.w7->dtype) : 0u;
                p.out_dt = static_cast<uint32_t>(op.out_dtype);
                p.res_dt = op.fused_residual ? static_cast<uint32_t>(op.in_dtypes[1]) : 0u;
                p.has_scale_row = (op.w1->dtype == KIRI_DTYPE_U8 && op.w_scale_row) ? 1u : 0u;
                p.has_bias = op.w7 ? 1u : 0u;
                p.fused_act = static_cast<uint32_t>(op.fused_act);
                p.fused_res = op.fused_residual ? 1u : 0u;
                p.res_alpha = op.fused_residual_alpha;

                const uint32_t sub_per_tile = (p.tile_n + 63u) / 64u;
                const bool use_mma = (p.M >= 16u) && ((p.tile_n & 31u) == 0u) && (ctx.pso_trellis_gemm_mma != nil);
                id<MTLComputePipelineState> t_pso = use_mma
                    ? ctx.pso_trellis_gemm_mma
                    : ((p.M <= 4u) ? ctx.pso_trellis_gemv_kpar : ctx.pso_trellis_gemm_kpar);
                [enc setComputePipelineState:t_pso];
                [enc setBuffer:x_buf offset:x_off atIndex:0];
                [enc setBuffer:b.w[0].buf offset:b.w[0].offset atIndex:1];
                [enc setBuffer:b.w[1].buf offset:b.w[1].offset atIndex:2];
                [enc setBuffer:(b.w_scale_row.buf ?: ctx.dummy_buf) offset:b.w_scale_row.offset atIndex:3];
                [enc setBuffer:(b.w[7].buf ?: ctx.dummy_buf) offset:b.w[7].offset atIndex:4];
                [enc setBuffer:lut offset:0 atIndex:5];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:6];
                [enc setBuffer:arena_buf_ offset:(op.fused_residual ? arena_off(sess, op.in_tensor_idx[1]) : 0) atIndex:7];
                [enc setBytes:&p length:sizeof(p) atIndex:8];
                if (use_mma) {
                    const NSUInteger gx = static_cast<NSUInteger>((p.N + 31u) / 32u);
                    const NSUInteger gy = static_cast<NSUInteger>((p.M + 15u) / 16u);
                    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (p.M <= 4u) {
                    [enc dispatchThreadgroups:MTLSizeMake(n_tiles * sub_per_tile, p.M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake(n_tiles * sub_per_tile, (p.M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }
                return KIRI_OK;
            }

            case OpKind::Embedding: {
                EmbedParams p{};
                p.M = static_cast<uint32_t>(op.M);
                p.V = static_cast<uint32_t>(op.N);
                p.D = static_cast<uint32_t>(op.K);
                p.idx_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.w_dt = static_cast<uint32_t>(op.w0->dtype);
                p.s_dt = op.w1 ? static_cast<uint32_t>(op.w1->dtype) : 0u;
                p.out_dt = static_cast<uint32_t>(op.out_dtype);
                p.has_scales = (op.w1 != nullptr) ? 1u : 0u;
                p.n_g = (op.w1 && op.w1->shape.size() >= 2) ? static_cast<uint32_t>(op.w1->shape[1]) : 1u;
                p.group_size = (op.group_size > 0) ? static_cast<uint32_t>(op.group_size)
                                                   : ((p.D + p.n_g - 1u) / (p.n_g ? p.n_g : 1u));
                [enc setComputePipelineState:ctx.pso_embedding];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:b.w[0].buf offset:b.w[0].offset atIndex:1];
                [enc setBuffer:b.w[1].buf offset:b.w[1].offset atIndex:2];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                const NSUInteger gx = (p.D + 127u) / 128u;
                [enc dispatchThreadgroups:MTLSizeMake(gx, p.M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return KIRI_OK;
            }

            case OpKind::RmsNorm:
            case OpKind::LayerNorm:
            case OpKind::FusedResidualRmsNorm: {
                NormParams p{};
                p.M = static_cast<uint32_t>(op.M);
                p.D = static_cast<uint32_t>(op.K);
                p.eps = op.f0;
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.w_dt = op.w0 ? static_cast<uint32_t>(op.w0->dtype) : 0u;
                p.b_dt = op.w1 ? static_cast<uint32_t>(op.w1->dtype) : 0u;
                p.y_dt = static_cast<uint32_t>(op.out_dtype);
                p.has_w = op.w0 ? 1u : 0u;
                p.has_b = op.w1 ? 1u : 0u;
                const NSUInteger tg = (p.D >= 256u) ? 256u : (p.D >= 128u ? 128u : (p.D >= 64u ? 64u : 32u));
                if (op.kind == OpKind::RmsNorm) {
                    [enc setComputePipelineState:ctx.pso_rms_norm];
                    [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                    [enc setBuffer:b.w[0].buf offset:b.w[0].offset atIndex:1];
                    [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:2];
                    [enc setBytes:&p length:sizeof(p) atIndex:3];
                } else if (op.kind == OpKind::FusedResidualRmsNorm) {
                    [enc setComputePipelineState:ctx.pso_fused_res_rms];
                    [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                    [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[1]) atIndex:1];
                    [enc setBuffer:b.w[0].buf offset:b.w[0].offset atIndex:2];
                    [enc setBuffer:arena_buf_ offset:arena_off(sess, op.aux_out_tensor_idx) atIndex:3];
                    [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                } else {
                    [enc setComputePipelineState:ctx.pso_layer_norm];
                    [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                    [enc setBuffer:b.w[0].buf offset:b.w[0].offset atIndex:1];
                    [enc setBuffer:b.w[1].buf offset:b.w[1].offset atIndex:2];
                    [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                }
                [enc dispatchThreadgroups:MTLSizeMake(p.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                return KIRI_OK;
            }

            case OpKind::FusedSwiglu: {
                uint64_t n = static_cast<uint64_t>(op.out_numel);
                uint32_t dt = static_cast<uint32_t>(op.out_dtype);
                [enc setComputePipelineState:ctx.pso_fused_swiglu];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[1]) atIndex:1];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:2];
                [enc setBytes:&n length:sizeof(n) atIndex:3];
                [enc setBytes:&dt length:sizeof(dt) atIndex:4];
                dispatch_1d(enc, ctx.pso_fused_swiglu, n, 256);
                return KIRI_OK;
            }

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
            case OpKind::Cast: {
                UnaryParams p{};
                p.n = static_cast<uint64_t>(op.out_numel);
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.y_dt = static_cast<uint32_t>(op.out_dtype);
                p.alpha = op.f0;
                p.beta = op.scale_bias;
                switch (op.kind) {
                    case OpKind::Cast:    p.opcode = 0u; break;
                    case OpKind::Silu:    p.opcode = 1u; break;
                    case OpKind::Gelu:    p.opcode = op.flag0 ? 3u : 2u; break;
                    case OpKind::Relu:    p.opcode = 4u; break;
                    case OpKind::Sigmoid: p.opcode = 5u; break;
                    case OpKind::Tanh:    p.opcode = 6u; break;
                    case OpKind::Neg:     p.opcode = 7u; break;
                    case OpKind::Exp:     p.opcode = 8u; break;
                    case OpKind::Log:     p.opcode = 9u; break;
                    case OpKind::Sqrt:    p.opcode = 10u; break;
                    case OpKind::Sin:     p.opcode = 11u; break;
                    case OpKind::Cos:     p.opcode = 12u; break;
                    case OpKind::Scale:   p.opcode = 13u; break;
                    default: p.opcode = 0u; break;
                }
                [enc setComputePipelineState:ctx.pso_unary_op];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                dispatch_1d(enc, ctx.pso_unary_op, p.n, 256);
                return KIRI_OK;
            }

            case OpKind::Add:
            case OpKind::Sub:
            case OpKind::Mul:
            case OpKind::Div:
            case OpKind::ResidualAdd: {
                BinaryParams p{};
                p.n = static_cast<uint64_t>(op.out_numel);
                p.a_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.b_dt = static_cast<uint32_t>(op.in_dtypes[1]);
                p.y_dt = static_cast<uint32_t>(op.out_dtype);
                p.alpha = op.f0;
                p.opcode = (op.kind == OpKind::Add) ? 0u :
                           (op.kind == OpKind::Sub) ? 1u :
                           (op.kind == OpKind::Mul) ? 2u :
                           (op.kind == OpKind::Div) ? 3u : 4u;
                const bool needs_bcast = (op.ndim > 0) &&
                    (op.in_numels[0] != op.out_numel || op.in_numels[1] != op.out_numel);
                p.ndim = needs_bcast ? static_cast<uint32_t>(op.ndim) : 0u;
                if (p.ndim > 0u) {
                    for (uint32_t d = 0; d < p.ndim; ++d) {
                        p.strides_a[d] = op.strides_a[d];
                        p.strides_b[d] = op.strides_b[d];
                        p.out_strides[d] = op.out_strides[d];
                    }
                }
                [enc setComputePipelineState:ctx.pso_binary_op];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[1]) atIndex:1];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                dispatch_1d(enc, ctx.pso_binary_op, p.n, 256);
                return KIRI_OK;
            }

            case OpKind::Transpose: {
                // Fast contiguous copy when effective identity (e.g. T=1 [1,1,H,D] <-> [1,H,1,D])
                bool is_identity = true;
                for (int d = 0; d < op.ndim; ++d) {
                    if (op.shape[d] > 1 && op.strides_a[d] != op.out_strides[d]) {
                        is_identity = false;
                        break;
                    }
                }
                const size_t src_off = arena_off(sess, op.in_tensor_idx[0]);
                const size_t dst_off = arena_off(sess, op.out_tensor_idx);
                if (is_identity) {
                    if (src_off == dst_off) return KIRI_OK;
                    uint64_t nb = static_cast<uint64_t>(op.out_numel) * dtype_nbytes(op.out_dtype);
                    [enc setComputePipelineState:ctx.pso_copy_bytes];
                    [enc setBuffer:arena_buf_ offset:src_off atIndex:0];
                    [enc setBuffer:arena_buf_ offset:dst_off atIndex:1];
                    [enc setBytes:&nb length:sizeof(nb) atIndex:2];
                    dispatch_1d(enc, ctx.pso_copy_bytes, (nb + 3ul) >> 2u, 256);
                    return KIRI_OK;
                }
                TransposeParams p{};
                p.n = static_cast<uint64_t>(op.out_numel);
                p.elem_sz = static_cast<uint32_t>(dtype_nbytes(op.out_dtype));
                p.ndim = static_cast<uint32_t>(op.ndim);
                for (int d = 0; d < op.ndim; ++d) {
                    p.strides_a[d] = op.strides_a[d];
                    p.out_strides[d] = op.out_strides[d];
                }
                [enc setComputePipelineState:ctx.pso_transpose];
                [enc setBuffer:arena_buf_ offset:src_off atIndex:0];
                [enc setBuffer:arena_buf_ offset:dst_off atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                dispatch_1d(enc, ctx.pso_transpose, p.n, 256);
                return KIRI_OK;
            }

            case OpKind::Slice: {
                SliceParams p{};
                p.outer = static_cast<uint64_t>(op.outer_size);
                p.out_axis = static_cast<uint64_t>(op.out_axis_dim);
                p.in_axis = static_cast<uint64_t>(op.in_axis_dim);
                p.inner = static_cast<uint64_t>(op.inner_size);
                p.start = static_cast<uint64_t>(op.slice_start);
                p.elem_sz = static_cast<uint32_t>(dtype_nbytes(op.out_dtype));
                [enc setComputePipelineState:ctx.pso_slice];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                dispatch_1d(enc, ctx.pso_slice, p.outer * p.out_axis * p.inner, 256);
                return KIRI_OK;
            }

            case OpKind::Glu: {
                GluParams p{};
                p.outer = static_cast<uint64_t>(op.M);
                p.half_dim = static_cast<uint64_t>(op.K);
                p.inner = 1ul;
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.y_dt = static_cast<uint32_t>(op.out_dtype);
                [enc setComputePipelineState:ctx.pso_glu];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                dispatch_1d(enc, ctx.pso_glu, p.outer * p.half_dim * p.inner, 256);
                return KIRI_OK;
            }

            case OpKind::Softmax:
            case OpKind::LogSoftmax: {
                SoftmaxParams p{};
                p.outer = static_cast<uint64_t>(op.outer_size);
                p.axis_dim = static_cast<uint32_t>(op.in_axis_dim);
                p.inner = static_cast<uint64_t>(op.inner_size);
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.y_dt = static_cast<uint32_t>(op.out_dtype);
                p.is_log = (op.kind == OpKind::LogSoftmax) ? 1u : 0u;
                [enc setComputePipelineState:ctx.pso_softmax];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                dispatch_1d(enc, ctx.pso_softmax, p.outer * p.inner, 128);
                return KIRI_OK;
            }

            case OpKind::Rope: {
                const RopeTable& tab = sess.rope_tables[static_cast<size_t>(op.rope_table_idx)];
                RopeParams p{};
                p.B = static_cast<uint32_t>(op.B);
                p.H = static_cast<uint32_t>(op.H);
                p.T = static_cast<uint32_t>(op.T_q);
                p.D = static_cast<uint32_t>(op.D);
                p.half_dim = static_cast<uint32_t>(tab.half);
                p.rotary_dim = static_cast<uint32_t>(op.rotary_dim > 0 ? op.rotary_dim : op.D);
                p.rope_offset = op.rope_offset;
                p.is_bthd = op.flag0 ? 1u : 0u;
                p.interleaved = op.flag1 ? 1u : 0u;
                p.has_dyn_pos = (op.flag2 && op.num_inputs >= 2) ? 1u : 0u;
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.attention_factor = static_cast<float>(tab.scaling.attention);
                p.pos_dt = p.has_dyn_pos ? static_cast<uint32_t>(op.in_dtypes[1]) : 0u;
                p.y_dt = static_cast<uint32_t>(op.out_dtype);

                [enc setComputePipelineState:ctx.pso_rope];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:b.rope_inv_freq.buf offset:b.rope_inv_freq.offset atIndex:1];
                [enc setBuffer:arena_buf_ offset:(p.has_dyn_pos ? arena_off(sess, op.in_tensor_idx[1]) : 0) atIndex:2];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                const NSUInteger total_v = static_cast<NSUInteger>(p.B * p.H * p.T);
                const NSUInteger tx = (p.half_dim < 32u) ? p.half_dim : 32u;
                const NSUInteger gx = (p.half_dim + tx - 1u) / tx;
                [enc dispatchThreadgroups:MTLSizeMake(gx, total_v, 1) threadsPerThreadgroup:MTLSizeMake(tx, 1, 1)];
                return KIRI_OK;
            }

            case OpKind::KvCacheUpdate: {
                KvCacheSlot& slot = sess.kv_cache_slots[static_cast<size_t>(op.kv_slot_idx)];
                const RuntimeShape& s0 = sess.runtime_shapes[op.in_tensor_idx[0]];
                const int64_t outer = op.outer_size;
                const int64_t t_new = op.in_axis_dim;
                const int64_t inner = op.inner_size;
                const int64_t max_len = slot.max_len;
                const size_t elem_sz = dtype_nbytes(op.out_dtype);
                const size_t slot_outer_bytes = static_cast<size_t>(max_len) * static_cast<size_t>(inner) * elem_sz;

                auto& layout = slot.layout;
                bool same_shape = (slot.cur_len != 0);
                for (int d = 0; d < s0.ndim; ++d) {
                    if (d != op.axis && s0.dims[d] != layout.shape.dims[d]) same_shape = false;
                }
                const int64_t previous = same_shape ? slot.cur_len : 0;
                if (!slot.ring && previous + t_new > max_len) return KIRI_ERR_SHAPE;
                if (outer <= 0 || inner <= 0 || t_new < 0 ||
                    static_cast<size_t>(outer) > slot.capacity_bytes / slot_outer_bytes) return KIRI_ERR_SHAPE;

                sess.state_invalid = true;
                layout.shape = s0;
                layout.outer = static_cast<size_t>(outer);
                layout.inner = static_cast<size_t>(inner);
                if (!same_shape || t_new >= max_len) layout.start = 0;
                const int64_t count = min_val(t_new, max_len);
                const int64_t pos = (t_new >= max_len) ? 0 : ((layout.start + previous) % max_len);
                const int64_t skip = t_new - count;

                if (count > 0) {
                    KvUpdateParams p{};
                    p.outer = static_cast<uint64_t>(outer);
                    p.count = static_cast<uint64_t>(count);
                    p.t_new = static_cast<uint64_t>(t_new);
                    p.max_len = static_cast<uint64_t>(max_len);
                    p.pos = static_cast<uint64_t>(pos);
                    p.skip = static_cast<uint64_t>(skip);
                    p.inner = static_cast<uint64_t>(inner);
                    p.elem_sz = static_cast<uint32_t>(elem_sz);
                    [enc setComputePipelineState:ctx.pso_kv_update];
                    [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                    [enc setBuffer:kv_bufs_[static_cast<size_t>(op.kv_slot_idx)] offset:0 atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    dispatch_1d(enc, ctx.pso_kv_update, p.outer * p.count * p.inner, 256);
                }

                layout.position = (same_shape ? layout.position : 0) + t_new;
                slot.cur_len = min_val(max_len, previous + t_new);
                if (slot.cur_len == max_len) layout.start = (pos + count) % max_len;
                layout.pending_readback = !layout.materialize;

                if (layout.materialize && slot.cur_len > 0) {
                    KvMatParams mp{};
                    mp.outer = static_cast<uint64_t>(outer);
                    mp.cur_len = static_cast<uint64_t>(slot.cur_len);
                    mp.max_len = static_cast<uint64_t>(max_len);
                    mp.start = static_cast<uint64_t>(layout.start);
                    mp.inner = static_cast<uint64_t>(inner);
                    mp.elem_sz = static_cast<uint32_t>(elem_sz);
                    [enc setComputePipelineState:ctx.pso_kv_materialize];
                    [enc setBuffer:kv_bufs_[static_cast<size_t>(op.kv_slot_idx)] offset:0 atIndex:0];
                    [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:1];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                    dispatch_1d(enc, ctx.pso_kv_materialize, mp.outer * mp.cur_len * mp.inner, 256);
                }

                RuntimeShape& sout = sess.runtime_shapes[op.out_tensor_idx];
                sout = s0;
                sout.dims[op.axis] = slot.cur_len;
                op.out_numel = static_cast<size_t>(sout.numel());
                const TensorSymMap& out_smap = sess.tensor_sym_maps[op.out_tensor_idx];
                for (int d = 0; d < sout.ndim && d < out_smap.ndim; ++d) {
                    int sym_i = out_smap.sym_idx[d];
                    if (sym_i >= 0) {
                        sess.sym_dims[static_cast<size_t>(sym_i)].cur_val = sout.dims[d];
                        sess.sym_dims[static_cast<size_t>(sym_i)].bound = true;
                    }
                }
                return KIRI_OK;
            }

            case OpKind::Sdpa: {
                SdpaParams p{};
                p.B = static_cast<uint32_t>(op.B);
                p.H = static_cast<uint32_t>(op.H);
                p.H_kv = static_cast<uint32_t>(op.H_kv);
                p.T_q = static_cast<uint32_t>(op.T_q);
                p.T_kv = static_cast<uint32_t>(op.T_kv);
                p.D = static_cast<uint32_t>(op.D);
                p.D_v = static_cast<uint32_t>(op.D_v);
                p.scale = op.f0;
                p.causal = op.flag0 ? 1u : 0u;
                p.upper_left = op.sdpa_upper_left ? 1u : 0u;
                p.has_mask = op.sdpa_has_mask ? 1u : 0u;
                p.q_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.k_dt = static_cast<uint32_t>(op.in_dtypes[1]);
                p.v_dt = static_cast<uint32_t>(op.in_dtypes[2]);
                p.o_dt = static_cast<uint32_t>(op.out_dtype);

                const int k_slot_id = sess.kv_by_tensor[op.in_tensor_idx[1]];
                const auto* k_slot = (k_slot_id >= 0) ? &sess.kv_cache_slots[static_cast<size_t>(k_slot_id)] : nullptr;
                const bool k_direct = k_slot && !k_slot->layout.materialize;
                id<MTLBuffer> k_buf = k_direct ? kv_bufs_[static_cast<size_t>(k_slot_id)] : arena_buf_;
                size_t k_off = k_direct ? 0 : arena_off(sess, op.in_tensor_idx[1]);
                p.k_stride = k_direct ? static_cast<uint32_t>(k_slot->max_len) : p.T_kv;
                p.k_start = k_direct ? static_cast<uint32_t>(k_slot->layout.start) : 0u;

                const int v_slot_id = sess.kv_by_tensor[op.in_tensor_idx[2]];
                const auto* v_slot = (v_slot_id >= 0) ? &sess.kv_cache_slots[static_cast<size_t>(v_slot_id)] : nullptr;
                const bool v_direct = v_slot && !v_slot->layout.materialize;
                id<MTLBuffer> v_buf = v_direct ? kv_bufs_[static_cast<size_t>(v_slot_id)] : arena_buf_;
                size_t v_off = v_direct ? 0 : arena_off(sess, op.in_tensor_idx[2]);
                p.v_stride = v_direct ? static_cast<uint32_t>(v_slot->max_len) : p.T_kv;
                p.v_start = v_direct ? static_cast<uint32_t>(v_slot->layout.start) : 0u;

                id<MTLBuffer> m_buf = ctx.dummy_buf;
                size_t m_off = 0;
                if (p.has_mask) {
                    if (op.w0) {
                        m_buf = b.w[0].buf; m_off = b.w[0].offset;
                        p.m_dt = static_cast<uint32_t>(op.w0->dtype);
                    } else {
                        m_buf = arena_buf_; m_off = arena_off(sess, op.in_tensor_idx[3]);
                        p.m_dt = static_cast<uint32_t>(op.in_dtypes[3]);
                    }
                    for (int d = 0; d < 4; ++d) p.m_stride[d] = op.mask_strides[d];
                }

                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:k_buf offset:k_off atIndex:1];
                [enc setBuffer:v_buf offset:v_off atIndex:2];
                [enc setBuffer:m_buf offset:m_off atIndex:3];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];

                const NSUInteger n_tg = static_cast<NSUInteger>(p.B * p.H * p.T_q);
                if (p.T_kv >= 64u && p.D <= 128u && p.D_v == p.D) {
                    [enc setComputePipelineState:ctx.pso_sdpa_splitkv];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:ctx.pso_sdpa_sg];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                return KIRI_OK;
            }

            case OpKind::Conv1d: {
                Conv1dParams p{};
                p.B = static_cast<uint32_t>(op.B);
                p.C_in = static_cast<uint32_t>(op.C_in);
                p.C_out = static_cast<uint32_t>(op.C_out);
                p.L_in = static_cast<uint32_t>(op.L_in);
                p.L_out = static_cast<uint32_t>(op.L_out);
                p.K_w = static_cast<uint32_t>(op.K_w);
                p.stride = static_cast<uint32_t>(op.stride_w);
                p.pad = static_cast<uint32_t>(op.pad_w);
                p.dil = static_cast<uint32_t>(op.dil_w);
                p.groups = static_cast<uint32_t>(op.groups);
                p.pad_mode = static_cast<uint32_t>(op.pad_mode);
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.w_dt = static_cast<uint32_t>(op.w0->dtype);
                p.b_dt = op.w1 ? static_cast<uint32_t>(op.w1->dtype) : 0u;
                p.y_dt = static_cast<uint32_t>(op.out_dtype);
                p.has_bias = op.w1 ? 1u : 0u;
                [enc setComputePipelineState:ctx.pso_conv1d];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:b.w[0].buf offset:b.w[0].offset atIndex:1];
                [enc setBuffer:b.w[1].buf offset:b.w[1].offset atIndex:2];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                const NSUInteger gx = (p.L_out + 63u) / 64u;
                const NSUInteger gy = (p.C_out + 3u) / 4u;
                [enc dispatchThreadgroups:MTLSizeMake(gx, gy, p.B) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                return KIRI_OK;
            }

            case OpKind::Matmul: {
                MatmulParams p{};
                p.batch_count = static_cast<uint32_t>(op.batch_count);
                p.M = static_cast<uint32_t>(op.M);
                p.N = static_cast<uint32_t>(op.N);
                p.K = static_cast<uint32_t>(op.K);
                p.trans_a = op.flag1 ? 1u : 0u;
                p.trans_b = op.flag0 ? 1u : 0u;
                p.scale = op.f0;
                p.a_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.b_dt = static_cast<uint32_t>(op.in_dtypes[1]);
                p.o_dt = static_cast<uint32_t>(op.out_dtype);
                p.batch_ndim = static_cast<uint32_t>(op.batch_ndim);
                for (int d = 0; d < op.batch_ndim; ++d) {
                    p.batch_out_strides[d] = op.batch_out_strides[d];
                    p.batch_strides_a[d] = op.batch_strides_a[d];
                    p.batch_strides_b[d] = op.batch_strides_b[d];
                }
                [enc setComputePipelineState:ctx.pso_matmul];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[1]) atIndex:1];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                const NSUInteger gx = (p.N + 15u) / 16u;
                const NSUInteger gy = (p.M + 7u) / 8u;
                [enc dispatchThreadgroups:MTLSizeMake(gx, gy, p.batch_count) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
                return KIRI_OK;
            }

            case OpKind::E8Embedding: {
                id<MTLBuffer> lut = (op.k_level <= 4) ? ctx.ensure_e8_lut(op.k_level) : ctx.dummy_buf;
                E8EmbedParams p{};
                p.M = static_cast<uint32_t>(op.M);
                p.V = static_cast<uint32_t>(op.N);
                p.D = static_cast<uint32_t>(op.K);
                p.B_blk = static_cast<uint32_t>((op.K + 7) / 8);
                p.k_level = static_cast<uint32_t>(op.k_level);
                p.g_blk = static_cast<uint32_t>((op.group_blocks <= 0) ? p.B_blk : static_cast<uint32_t>(op.group_blocks));
                p.n_g = (p.B_blk + p.g_blk - 1u) / p.g_blk;
                p.row_bytes = static_cast<uint32_t>((p.B_blk * 4u * p.k_level + 7u) / 8u);
                p.idx_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.s_dt = static_cast<uint32_t>(op.w1->dtype);
                p.sr_dt = op.w3 ? static_cast<uint32_t>(op.w3->dtype) : 0u;
                p.out_dt = static_cast<uint32_t>(op.out_dtype);
                p.has_scale_row = (op.w1->dtype == KIRI_DTYPE_U8 && op.w3) ? 1u : 0u;
                const size_t out_off = arena_off(sess, op.out_tensor_idx);
                [enc setComputePipelineState:ctx.pso_e8_embedding];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:b.w[0].buf offset:b.w[0].offset atIndex:1];
                [enc setBuffer:b.w[1].buf offset:b.w[1].offset atIndex:2];
                [enc setBuffer:b.w[3].buf offset:b.w[3].offset atIndex:3];
                [enc setBuffer:lut offset:0 atIndex:4];
                [enc setBuffer:arena_buf_ offset:out_off atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                const NSUInteger gx = (p.B_blk + 31u) / 32u;
                [enc dispatchThreadgroups:MTLSizeMake(gx, p.M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (op.w2 != nullptr) {
                    uint32_t M = p.M, K = p.D;
                    uint32_t blk = static_cast<uint32_t>(op.block_size > 0 ? op.block_size : op.K);
                    uint32_t dt = p.out_dt, has_s = 1u, inv = 1u;
                    [enc setComputePipelineState:ctx.pso_shared_fwht];
                    [enc setBuffer:arena_buf_ offset:out_off atIndex:0];
                    [enc setBuffer:b.w[2].buf offset:b.w[2].offset atIndex:1];
                    [enc setBuffer:arena_buf_ offset:out_off atIndex:2];
                    [enc setBytes:&M length:4 atIndex:3];
                    [enc setBytes:&K length:4 atIndex:4];
                    [enc setBytes:&blk length:4 atIndex:5];
                    [enc setBytes:&dt length:4 atIndex:6];
                    [enc setBytes:&dt length:4 atIndex:7];
                    [enc setBytes:&has_s length:4 atIndex:8];
                    [enc setBytes:&inv length:4 atIndex:9];
                    const NSUInteger n_tg = static_cast<NSUInteger>(M * (K / blk));
                    const NSUInteger tg_sz = (blk < 256u) ? blk : 256u;
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
                }
                return KIRI_OK;
            }

            case OpKind::Snake1d: {
                const auto& sh = sess.runtime_shapes[op.in_tensor_idx[0]];
                Snake1dParams p{};
                p.B = static_cast<uint32_t>(sh.dims[0]);
                p.C = static_cast<uint32_t>(sh.dims[1]);
                p.L = static_cast<uint32_t>(sh.dims[2]);
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.a_dt = static_cast<uint32_t>(op.w0->dtype);
                p.y_dt = static_cast<uint32_t>(op.out_dtype);
                [enc setComputePipelineState:ctx.pso_snake1d];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:b.w[0].buf offset:b.w[0].offset atIndex:1];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                const NSUInteger gx = (p.L + 127u) / 128u;
                [enc dispatchThreadgroups:MTLSizeMake(gx, p.B * p.C, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return KIRI_OK;
            }

            case OpKind::Concat: {
                const uint64_t elem_sz = dtype_nbytes(op.out_dtype);
                const uint64_t inner_bytes = static_cast<uint64_t>(op.inner_size) * elem_sz;
                const uint64_t out_outer_stride = static_cast<uint64_t>(op.out_axis_dim) * inner_bytes;
                const size_t dst_base = arena_off(sess, op.out_tensor_idx);
                uint64_t dst_col = 0;
                for (int i = 0; i < op.num_inputs; ++i) {
                    const uint64_t chunk_bytes = static_cast<uint64_t>(op.concat_dims[i]) * inner_bytes;
                    if (chunk_bytes == 0 || op.outer_size <= 0) { dst_col += chunk_bytes; continue; }
                    ConcatChunkParams p{};
                    p.outer = static_cast<uint64_t>(op.outer_size);
                    p.chunk_bytes = chunk_bytes;
                    p.out_outer_stride = out_outer_stride;
                    p.dst_col_off = dst_col;
                    [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[i]) atIndex:0];
                    [enc setBuffer:arena_buf_ offset:dst_base atIndex:1];
                    [enc setBytes:&p length:sizeof(p) atIndex:2];
                    uint64_t work = p.outer * p.chunk_bytes;
                    if ((p.chunk_bytes & 3ul) == 0ul && (p.out_outer_stride & 3ul) == 0ul && (p.dst_col_off & 3ul) == 0ul) {
                        work >>= 2u;
                    }
                    dispatch_1d(enc, ctx.pso_concat_chunk, work, 256);
                    dst_col += chunk_bytes;
                }
                return KIRI_OK;
            }

            case OpKind::Pad: {
                if (op.out_numel == 0) return KIRI_OK;
                PadParams p{};
                p.n = static_cast<uint64_t>(op.out_numel);
                p.ndim = static_cast<uint32_t>(op.ndim);
                p.pad_mode = static_cast<uint32_t>(op.pad_mode);
                p.elem_sz = static_cast<uint32_t>(dtype_nbytes(op.out_dtype));
                p.out_dt = static_cast<uint32_t>(op.out_dtype);
                p.pad_fval = op.f0;
                p.pad_ival = op.pad_int_value;
                for (int d = 0; d < op.ndim; ++d) {
                    p.in_shape[d] = op.shape[d];
                    p.in_strides[d] = op.strides_a[d];
                    p.out_strides[d] = op.out_strides[d];
                    p.pad_before[d] = op.pad_before[d];
                }
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.in_tensor_idx[0]) atIndex:0];
                [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:1];
                [enc setBytes:&p length:sizeof(p) atIndex:2];
                dispatch_1d(enc, ctx.pso_pad, p.n, 256);
                return KIRI_OK;
            }

            case OpKind::Constant: {
                if (op.out_numel == 0) return KIRI_OK;
                if (op.w0->dtype == op.out_dtype) {
                    uint64_t nb = static_cast<uint64_t>(op.out_numel) * dtype_nbytes(op.out_dtype);
                    [enc setBuffer:b.w[0].buf offset:b.w[0].offset atIndex:0];
                    [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:1];
                    [enc setBytes:&nb length:sizeof(nb) atIndex:2];
                    dispatch_1d(enc, ctx.pso_copy_bytes, (nb + 3ul) >> 2u, 256);
                } else {
                    uint64_t n = static_cast<uint64_t>(op.out_numel);
                    uint32_t s_dt = static_cast<uint32_t>(op.w0->dtype);
                    uint32_t d_dt = static_cast<uint32_t>(op.out_dtype);
                    [enc setBuffer:b.w[0].buf offset:b.w[0].offset atIndex:0];
                    [enc setBuffer:arena_buf_ offset:arena_off(sess, op.out_tensor_idx) atIndex:1];
                    [enc setBytes:&n length:sizeof(n) atIndex:2];
                    [enc setBytes:&s_dt length:4 atIndex:3];
                    [enc setBytes:&d_dt length:4 atIndex:4];
                    dispatch_1d(enc, ctx.pso_copy_cast, n, 256);
                }
                return KIRI_OK;
            }

            default:
                return KIRI_ERR_UNSUPPORTED;
        }
    }

    MetalContext* ctx_ = nullptr;
    id<MTLBuffer> arena_buf_ = nil;
    id<MTLBuffer> scratch_buf_ = nil;
    id<MTLBuffer> weights_buf_ = nil;
    id<MTLBuffer> extra_buf_ = nil;
    std::vector<id<MTLBuffer>> kv_bufs_;
    std::vector<MetalOpBinding> bindings_;
    size_t repacked_bytes_ = 0;
    uint32_t gpu_ops_dispatched_ = 0;
    uint32_t cpu_fallback_ops_ = 0;
};

} // namespace

bool is_available() noexcept {
    return get_ctx().ensure_init();
}

const char* device_name() noexcept {
    MetalContext& ctx = get_ctx();
    ctx.ensure_init();
    return ctx.dev_name.c_str();
}

kiri::hal::GraphBackend* create_backend() noexcept {
    return new (std::nothrow) MetalGraphBackend();
}

} // namespace kiri::metal
