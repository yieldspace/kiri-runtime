/*
 * kiri_device.hpp — Unified Hardware Abstraction Layer (HAL) for kiri-runtime v2.
 *
 * Freestanding-safe (zero heap dependency in header). Phase 2 (Native Metal) and
 * Phase 3 (Native CUDA) register concrete `GraphBackend` implementations here
 * without touching the shared Graph IR parser, runtime fusion, or arena planner.
 */

#pragma once

#include "kiri_runtime.h"
#include "kiri_wasm_compat.hpp"

#if defined(KIRI_WITH_METAL_EXECUTOR)
#include "../backends/metal/kiri_metal_backend.hpp"
#endif
#if defined(KIRI_WITH_CUDA_EXECUTOR)
#include "../backends/cuda/kiri_cuda_backend.hpp"
#endif

struct KiriSession;

namespace kiri::hal {

inline uint32_t available_backends_mask() noexcept {
    uint32_t mask = (1u << static_cast<uint32_t>(KIRI_BACKEND_CPU));
#if defined(KIRI_WITH_CUDA_EXECUTOR)
    if (kiri::cuda::is_available()) {
        mask |= (1u << static_cast<uint32_t>(KIRI_BACKEND_CUDA));
    }
#endif
#if defined(KIRI_WITH_METAL_EXECUTOR)
    if (kiri::metal::is_available()) {
        mask |= (1u << static_cast<uint32_t>(KIRI_BACKEND_METAL));
    }
#endif
    return mask;
}

inline KiriBackendKind select_backend(KiriBackendKind requested) noexcept {
    const uint32_t mask = available_backends_mask();
    if (requested == KIRI_BACKEND_AUTO) {
#if defined(KIRI_WITH_CUDA_EXECUTOR)
        if (mask & (1u << static_cast<uint32_t>(KIRI_BACKEND_CUDA))) return KIRI_BACKEND_CUDA;
#endif
#if defined(KIRI_WITH_METAL_EXECUTOR)
        if (mask & (1u << static_cast<uint32_t>(KIRI_BACKEND_METAL))) return KIRI_BACKEND_METAL;
#endif
        return KIRI_BACKEND_CPU;
    }
    if (requested == KIRI_BACKEND_CPU ||
        requested == KIRI_BACKEND_CUDA ||
        requested == KIRI_BACKEND_METAL ||
        requested == KIRI_BACKEND_WEBGPU) {
        if (mask & (1u << static_cast<uint32_t>(requested))) return requested;
    }
    return KIRI_BACKEND_CPU;
}

inline const char* device_name(KiriBackendKind kind) noexcept {
    switch (kind) {
        case KIRI_BACKEND_METAL:
#if defined(KIRI_WITH_METAL_EXECUTOR)
            return kiri::metal::device_name();
#else
            return "unavailable";
#endif
        case KIRI_BACKEND_CUDA:
#if defined(KIRI_WITH_CUDA_EXECUTOR)
            return kiri::cuda::device_name();
#else
            return "unavailable";
#endif
        case KIRI_BACKEND_WEBGPU:
            return "WebGPU";
        case KIRI_BACKEND_CPU:
        case KIRI_BACKEND_AUTO:
            return "CPU";
    }
    return "unknown";
}

inline const char* backend_name(KiriBackendKind kind) noexcept {
    switch (kind) {
        case KIRI_BACKEND_CPU:    return "cpu";
        case KIRI_BACKEND_CUDA:   return "cuda";
        case KIRI_BACKEND_METAL:  return "metal";
        case KIRI_BACKEND_WEBGPU: return "webgpu";
        case KIRI_BACKEND_AUTO:   return "auto";
    }
    return "unknown";
}

class GraphBackend {
public:
    virtual ~GraphBackend() = default;
    virtual KiriBackendKind kind() const noexcept = 0;
    virtual const char* name() const noexcept = 0;
    virtual bool compile(KiriSession& sess, const KiriSessionOptions& opts, kiri::Str& err) = 0;
    virtual int run(KiriSession& sess) = 0;
    virtual int reset_state(KiriSession& sess) = 0;
    virtual int sync_output_to_host(const KiriSession& sess, size_t tensor_idx) const {
        (void)sess; (void)tensor_idx;
        return KIRI_OK;
    }
    // The compile plan, not the previous run's dispatch counters, decides
    // whether a backend may call CPU operators in this session.
    virtual bool needs_cpu_workspace() const noexcept { return true; }
    virtual size_t device_scratch_bytes() const noexcept { return 0; }
    virtual size_t repacked_bytes() const noexcept { return 0; }
    virtual uint32_t gpu_ops_dispatched() const noexcept { return 0; }
    virtual uint32_t cpu_fallback_ops() const noexcept { return 0; }
    virtual int generate(
        KiriSession& sess,
        const int64_t* prompt_ids,
        int prompt_len,
        const KiriGenerateConfig& cfg,
        int64_t* out_tokens,
        int* out_num_tokens
    ) {
        (void)sess; (void)prompt_ids; (void)prompt_len;
        (void)cfg; (void)out_tokens; (void)out_num_tokens;
        return KIRI_ERR_UNSUPPORTED;
    }
};

} // namespace kiri::hal
