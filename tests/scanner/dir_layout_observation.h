#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>

struct FjHostPreparation;

namespace JuicerCuda {
    struct Resources;
    struct FilmPayloadInput;
    struct FilmPreparedView;
    struct FilmPayloadPack;
} // namespace JuicerCuda

namespace JuicerTest {

    std::uint64_t dir_spread_finish(std::uint64_t raw) noexcept;
    void probe_dir_starts(JuicerCuda::Resources& resources, const FjHostPreparation* host, cudaStream_t stream);
    void observe_dir_resources(JuicerCuda::Resources& resources, bool reused) noexcept;
    void observe_dir_payload(const JuicerCuda::FilmPayloadInput& input, const JuicerCuda::FilmPreparedView& prepared, const JuicerCuda::FilmPayloadPack& payload) noexcept;
    void observe_dir_initialization(const int* flag, cudaStream_t stream);
    void observe_dir_source(const int* flag, int channel, cudaStream_t stream);
    void observe_dir_completion(const int* flag, cudaStream_t stream);

    struct DirScratchCapacity {
        int rawPlanes;
        int tempPlanes;
    };

    enum class DirGrid : std::uint8_t {
        Full,
        Half
    };

    void observe_wide_receiver(DirScratchCapacity capacity, DirGrid grid) noexcept;
    cudaError_t reconstruct_half_grid_8x8(const float* reduced, float* accumulator, std::array<float, 3> weights, bool initialize, cudaStream_t stream);
    bool force_sequential_half_grid() noexcept;
    cudaError_t after_half_grid_downsample(dim3 grid, bool initialize, cudaStream_t stream) noexcept;

} // namespace JuicerTest
