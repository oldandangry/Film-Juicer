#pragma once

#include <cuda_runtime_api.h>

namespace JuicerTest {
    cudaError_t before_dir_pass(const char* stage, cudaStream_t stream);
    cudaError_t after_dir_pass(const char* stage, cudaStream_t stream);
} // namespace JuicerTest
