#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace JuicerTest {

    struct YvvScratchCapacity {
        int rawPlanes;
        int tempPlanes;
    };

    enum class YvvGrid : std::uint8_t {
        Full,
        Half
    };

    void observe_yvv_group(YvvScratchCapacity capacity, YvvGrid grid) noexcept;
    cudaError_t reconstruct_half_grid_8x8(const float* reduced, float* accumulator, float weight, bool initialize, float secondWeight, float thirdWeight, cudaStream_t stream);
    bool force_sequential_half_grid() noexcept;
    cudaError_t after_half_grid_downsample(dim3 grid, bool initialize, cudaStream_t stream) noexcept;

} // namespace JuicerTest
