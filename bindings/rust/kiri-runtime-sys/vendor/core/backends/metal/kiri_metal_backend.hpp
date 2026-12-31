/*
 * kiri_metal_backend.hpp — Pure C++20 interface for the Apple Silicon Metal Graph Executor.
 *
 * Implemented in Objective-C++ (`kiri_metal_executor.mm`).
 */

#pragma once

namespace kiri::hal {
class GraphBackend;
}

namespace kiri::metal {

bool is_available() noexcept;
const char* device_name() noexcept;
kiri::hal::GraphBackend* create_backend() noexcept;

} // namespace kiri::metal
