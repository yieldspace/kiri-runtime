/*
 * kiri_cuda_backend.hpp — Pure C++17/20 interface for the Native CUDA Graph Executor.
 *
 * Implemented in CUDA C++17 (`kiri_cuda_executor.cu`). Zero CUDA headers exposed here.
 */

#pragma once

namespace kiri::hal {
class GraphBackend;
}

namespace kiri::cuda {

bool is_available() noexcept;
const char* device_name() noexcept;
kiri::hal::GraphBackend* create_backend() noexcept;

} // namespace kiri::cuda
