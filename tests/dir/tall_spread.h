#pragma once

#include "Cuda/Film/Dir.h"
#include <cuda_runtime_api.h>

namespace JuicerTest {
    // Tall-picture tests read the input before the in-place column sweep.
    cudaError_t capture_dir_lines(int lane, int width, int height, const float* source, cudaStream_t stream);
    cudaError_t compare_dir_lines(int lane, bool columns, int width, int height, const JuicerCuda::DirPart& part, const float* result, cudaStream_t stream);
    void reset_dir_lines();
    unsigned checked_dir_lines();
    unsigned checked_dir_receivers();
    cudaError_t compare_dir_arrival(const JuicerCuda::DirSpread& spread, int receiver, const float* device);
} // namespace JuicerTest
