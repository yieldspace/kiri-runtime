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

struct KiriSession;

namespace kiri::hal {

inline uint32_t available_backends_mask() noexcept {
    uint32_t mask = (1u << static_cast<uint32_t>(KIRI_BACKEND_CPU));
#if defined(KIRI_WITH_CUDA_EXECUTOR)
    mask |= (1u << static_cast<uint32_t>(KIRI_BACKEND_CUDA));
#endif
#if defined(KIRI_WITH_METAL_EXECUTOR)
    mask |= (1u << static_cast<uint32_t>(KIRI_BACKEND_METAL));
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
    virtual size_t repacked_bytes() const noexcept { return 0; }
};

} // namespace kiri::hal
