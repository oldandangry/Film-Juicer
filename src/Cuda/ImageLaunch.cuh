#pragma once

#include <algorithm>
#include <cstddef>

#include <cuda_runtime.h>

#include "Cuda/JuicerCudaResourceOperations.h"

#if defined(JUICER_TALL_FRAME_TESTS)
#include "../ofx/tall_frame_pixels.h"
namespace JuicerTest {
    cudaError_t after_launch(cudaError_t status, cudaStream_t stream);
    cudaError_t observe_launch(const void* kernel, dim3& grid, dim3 block, std::size_t firstRow, cudaStream_t stream);
} // namespace JuicerTest
#endif

namespace JuicerCuda {
    // All callers have admitted positive int dimensions. Even the partial
    // last block and its halo must be representable before bounds checks.
    constexpr unsigned block_count(int extent, unsigned tile) {
        return static_cast<unsigned>((static_cast<std::size_t>(extent) + tile - 1) / tile);
    }

    struct FirstRow {
        std::size_t value;
    };

    struct ImageLaunch {
        dim3 grid;
        dim3 block;
        std::size_t sharedBytes = 0;
        cudaStream_t stream = nullptr;
    };

    template <typename Kernel, typename... Args>
    cudaError_t launch_strided(ImageLaunch launch, Kernel kernel, const Args&... args) {
        launch.grid.y = std::min(launch.grid.y, ResourceOperations::image_block_rows());
#if defined(JUICER_TALL_FRAME_TESTS)
        if (const auto status = JuicerTest::observe_launch(reinterpret_cast<const void*>(kernel), launch.grid, launch.block, 0, launch.stream); status != cudaSuccess) {
            return status;
        }
#endif
        kernel<<<launch.grid, launch.block, launch.sharedBytes, launch.stream>>>(args...);
        auto status = cudaGetLastError();
#if defined(JUICER_TALL_FRAME_TESTS)
        status = JuicerTest::after_launch(status, launch.stream);
#endif
        return status;
    }

    template <typename Kernel, typename... Args>
    cudaError_t launch_rows(ImageLaunch launch, unsigned outputRowsPerBlock, Kernel kernel, const Args&... args) {
        const auto limit = ResourceOperations::image_block_rows();
        const auto total = launch.grid.y;
        for (std::size_t row = 0; row < total; row += limit) {
            launch.grid.y = std::min(limit, total - static_cast<unsigned>(row));
            const auto firstRow = row * outputRowsPerBlock;
#if defined(JUICER_TALL_FRAME_TESTS)
            if (const auto status = JuicerTest::observe_launch(reinterpret_cast<const void*>(kernel), launch.grid, launch.block, firstRow, launch.stream); status != cudaSuccess) {
                return status;
            }
#endif
            kernel<<<launch.grid, launch.block, launch.sharedBytes, launch.stream>>>(args..., FirstRow{firstRow});
            auto status = cudaGetLastError();
#if defined(JUICER_TALL_FRAME_TESTS)
            status = JuicerTest::after_launch(status, launch.stream);
#endif
            if (status != cudaSuccess) {
                return status;
            }
        }
        return cudaSuccess;
    }
} // namespace JuicerCuda
