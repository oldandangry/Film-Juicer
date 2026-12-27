#include "Cuda/ImageLaunch.cuh"
#include "Cuda/Film/JuicerCudaScatterHalation.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <cuda_runtime.h>

#include "ScatterHalation.h"

#if defined(JUICER_TALL_FRAME_TESTS)
namespace JuicerTest {
    cudaError_t observe_sweep(const void* kernel, dim3& grid, unsigned threads, int begin, int end, bool reverse, cudaStream_t stream);
    cudaError_t after_sweep(const void* carry, cudaStream_t stream);
} // namespace JuicerTest
#endif

#if defined(JUICER_TEST_SEAMS) || defined(JUICER_TALL_FRAME_TESTS)
#include "halation_probe.h"
#endif

namespace {
    constexpr int kBlockWidth = 16;
    constexpr int kBlockHeight = 16;
    constexpr int kLineThreads = 128;
    constexpr int kYvvTileSize = 32;
    constexpr int kYvvPrefetchRows = 8;
    // Keep larger pairs serial. Their two sweep planes outgrow the 64 MiB
    // cache on the measured RTX 4080 and the vertical passes slow down.
    constexpr std::size_t kMaxPairedBouncePixels = (std::size_t{64} * 1024 * 1024) / (2 * sizeof(float));
    constexpr int kMaxFirTaps = static_cast<int>(ScatterHalationGaussianDescriptor{}.firWeights.size());
    constexpr int kLongHorizontalFirMinRadius = 7;

    enum class AccumulationMode : std::uint8_t {
        Initialize,
        Add
    };

    struct FirKernelArguments {
        int radius = 0;
        float weights[kMaxFirTaps]{};
    };


    __device__ int reflect_index(std::int64_t index, std::int64_t extent) {
        if (index >= 0 && index < extent) {
            return static_cast<int>(index);
        }
        if (index >= -extent && index < 0) {
            return static_cast<int>(-index - 1);
        }
        if (index >= extent && index < 2 * extent) {
            return static_cast<int>(2 * extent - 1 - index);
        }
        const auto period = 2 * extent;
        index %= period;
        if (index < 0) {
            index += period;
        }
        return static_cast<int>(index >= extent ? period - 1 - index : index);
    }

    __device__ float accumulate_weighted(
        float prior, // NOLINT(bugprone-easily-swappable-parameters) Keep the accumulator before the new weighted contribution.
        float value,
        float weight,
        AccumulationMode mode) {
        const float weighted = weight * value;
        return mode == AccumulationMode::Initialize ? weighted
                                                    : prior + weighted;
    }

    __device__ float finalize_scatter_value(
        float source, // NOLINT(bugprone-easily-swappable-parameters) Scatter combines the source with the filtered core and tail in this order.
        float core,
        float tail,
        float tailWeight, // NOLINT(bugprone-easily-swappable-parameters) The tail fraction mixes the lobes before the overall scatter amount applies.
        float scatterAmount) {
        const float coreTerm = (1.0f - tailWeight) * core;
        const float tailTerm = tailWeight * tail;
        const float scattered = coreTerm + tailTerm;
        const float sourceTerm = (1.0f - scatterAmount) * source;
        const float scatteredTerm = scatterAmount * scattered;
        return sourceTerm + scatteredTerm;
    }

    __global__ void clear_plane_kernel(float* plane, int width, int height, JuicerCuda::FirstRow firstRow) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(firstRow.value + static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y);
        if (x < width && y < height) {
            plane[static_cast<std::size_t>(y) * width + x] = 0.0f;
        }
    }

    __global__ void weighted_identity_kernel(
        const float* source,
        std::size_t sourceStride,
        float* accumulation,
        int width,
        int height,
        float weight,
        AccumulationMode mode,
        JuicerCuda::FirstRow firstRow) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(firstRow.value + static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y);
        if (x >= width || y >= height) {
            return;
        }
        const std::size_t sourceIndex =
            static_cast<std::size_t>(y) * sourceStride + x;
        const std::size_t accumulationIndex =
            static_cast<std::size_t>(y) * width + x;
        accumulation[accumulationIndex] = accumulate_weighted(
            accumulation[accumulationIndex],
            source[sourceIndex],
            weight,
            mode);
    }

    __global__ void fir_vertical_kernel(
        const float* source,
        std::size_t sourceStride,
        float* temporary,
        int width,
        int height,
        const __grid_constant__ FirKernelArguments filter,
        JuicerCuda::FirstRow firstRow) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(firstRow.value + static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y);
        if (x >= width || y >= height) {
            return;
        }

        float sum = 0.0f;
        if (y >= filter.radius && y < height - filter.radius) {
            const int tapCount = 2 * filter.radius + 1;
            const std::size_t firstSample =
                static_cast<std::size_t>(y + filter.radius) * sourceStride + x;
            // Unrolling makes each weight a fixed kernel-parameter load.
#pragma unroll
            for (int tap = 0; tap < kMaxFirTaps; ++tap) {
                if (tap == tapCount) {
                    break;
                }
                const float sample =
                    source[firstSample - static_cast<std::size_t>(tap) * sourceStride];
                sum += sample * filter.weights[tap];
            }
        } else {
            for (int offset = -filter.radius; offset <= filter.radius; ++offset) {
                const int reflectedY = reflect_index(static_cast<std::int64_t>(y) - offset, height);
                const float sample =
                    source[static_cast<std::size_t>(reflectedY) * sourceStride + x];
                sum += sample * filter.weights[offset + filter.radius];
            }
        }
        temporary[static_cast<std::size_t>(y) * width + x] = sum;
    }

    template <bool UseInterior>
    __global__ void fir_horizontal_accumulate_kernel(
        const float* temporary,
        float* accumulation,
        int width,
        int height,
        const __grid_constant__ FirKernelArguments filter,
        float componentWeight,
        AccumulationMode mode,
        JuicerCuda::FirstRow firstRow) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(firstRow.value + static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y);
        if (x >= width || y >= height) {
            return;
        }

        float sum = 0.0f;
        if (UseInterior && x >= filter.radius && x < width - filter.radius) {
            const int tapCount = 2 * filter.radius + 1;
            const float* firstSample =
                temporary + static_cast<std::size_t>(y) * width + (x - filter.radius);
            // Unrolling makes each weight a fixed kernel-parameter load.
#pragma unroll
            for (int tap = 0; tap < kMaxFirTaps; ++tap) {
                if (tap == tapCount) {
                    break;
                }
                sum += firstSample[tap] * filter.weights[tap];
            }
        } else {
            for (int offset = -filter.radius; offset <= filter.radius; ++offset) {
                const int reflectedX = reflect_index(static_cast<std::int64_t>(x) + offset, width);
                sum += temporary[static_cast<std::size_t>(y) * width + reflectedX] *
                       filter.weights[offset + filter.radius];
            }
        }
        const std::size_t index = static_cast<std::size_t>(y) * width + x;
        // Round the component product before adding the prior accumulator.
        const float weighted = __fmul_rn(componentWeight, sum);
        accumulation[index] = mode == AccumulationMode::Initialize
                                  ? weighted
                                  : accumulation[index] + weighted;
    }

    constexpr int kTailPairTileWidth = 64;
    constexpr int kTailPairTileHeight = 8;
    constexpr int kTailPairBlockWidth = 32;
    constexpr int kFirstTailRadius = 3;
    constexpr int kTailPairMaxHeight = 65535 * kTailPairTileHeight;

    template <int SecondRadius>
    __global__ void fir_scatter_tail_pair_kernel(
        const float* source,
        std::size_t sourceStride,
        float* accumulation,
        int width,
        int height,
        FirKernelArguments first,
        FirKernelArguments second,
        float firstWeight,
        float secondWeight) {
        constexpr int tileWidth = kTailPairTileWidth + 2 * SecondRadius;
        constexpr int tileHeight = kTailPairTileHeight + 2 * SecondRadius;
        constexpr int firstTapOffset = SecondRadius - kFirstTailRadius;
        __shared__ float input[tileHeight][tileWidth];
        __shared__ float firstVertical[kTailPairTileHeight][tileWidth];
        __shared__ float secondVertical[kTailPairTileHeight][tileWidth];

        const auto baseX = static_cast<std::int64_t>(blockIdx.x) * kTailPairTileWidth;
        const int baseY = static_cast<int>(blockIdx.y) * kTailPairTileHeight;
        // Each warp covers one tile row in two 32-pixel passes.
        const auto threadColumn = threadIdx.x;
        const auto threadRow = threadIdx.y;
        const int lane = threadColumn < kTailPairBlockWidth ? static_cast<int>(threadColumn) : 0;
        const int row = threadRow < kTailPairTileHeight ? static_cast<int>(threadRow) : 0;
        const bool interiorX = baseX >= SecondRadius && baseX + kTailPairTileWidth <= width - SecondRadius;
        const bool interiorY = baseY >= SecondRadius && baseY + kTailPairTileHeight <= height - SecondRadius;

        for (int tileY = row; tileY < tileHeight; tileY += kTailPairTileHeight) {
            const int sourceY = baseY + tileY - SecondRadius;
            const int reflectedY = interiorY ? sourceY : reflect_index(sourceY, height);
            const float* sourceRow = source + static_cast<std::size_t>(reflectedY) * sourceStride;
#pragma unroll
            for (int chunk = 0; chunk < tileWidth; chunk += kTailPairBlockWidth) {
                const int tileX = chunk + lane;
                if (tileX < tileWidth) {
                    const auto sourceX = baseX + tileX - SecondRadius;
                    const int reflectedX = interiorX ? sourceX : reflect_index(sourceX, width);
                    input[tileY][tileX] = sourceRow[reflectedX];
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int chunk = 0; chunk < tileWidth; chunk += kTailPairBlockWidth) {
            const int tileX = chunk + lane;
            if (tileX < tileWidth) {
                float firstSum = 0.0f;
                float secondSum = 0.0f;
#pragma unroll
                for (int tap = 0; tap <= 2 * SecondRadius; ++tap) {
                    const float sample = input[row + 2 * SecondRadius - tap][tileX];
                    secondSum = __fmaf_rn(sample, second.weights[tap], secondSum);
                    if (tap >= firstTapOffset && tap <= firstTapOffset + 2 * kFirstTailRadius) {
                        firstSum = __fmaf_rn(sample, first.weights[tap - firstTapOffset], firstSum);
                    }
                }
                firstVertical[row][tileX] = firstSum;
                secondVertical[row][tileX] = secondSum;
            }
        }
        __syncthreads();

        const int y = baseY + row;
        if (y >= height) {
            return;
        }
#pragma unroll
        for (int chunk = 0; chunk < kTailPairTileWidth; chunk += kTailPairBlockWidth) {
            const int tileX = chunk + lane;
            const auto x = baseX + tileX;
            if (x < width) {
                float firstSum = 0.0f;
                float secondSum = 0.0f;
#pragma unroll
                for (int tap = 0; tap <= 2 * SecondRadius; ++tap) {
                    secondSum = __fmaf_rn(secondVertical[row][tileX + tap], second.weights[tap], secondSum);
                    if (tap >= firstTapOffset && tap <= firstTapOffset + 2 * kFirstTailRadius) {
                        firstSum = __fmaf_rn(firstVertical[row][tileX + tap], first.weights[tap - firstTapOffset], firstSum);
                    }
                }

                // Round both weighted terms separately to prevent contraction with the sum.
                const float firstWeighted = __fmul_rn(firstWeight, firstSum);
                const float secondWeighted = __fmul_rn(secondWeight, secondSum);
                accumulation[static_cast<std::size_t>(y) * width + x] =
                    __fadd_rn(firstWeighted, secondWeighted);
            }
        }
    }

    cudaError_t launch_fir_scatter_tail_pair(
        const float* source,
        std::size_t sourceStride,
        float* accumulation,
        int width,
        int height,
        const ScatterHalationGaussianDescriptor& first,
        const ScatterHalationGaussianDescriptor& second,
        cudaStream_t stream) {
        FirKernelArguments firstFilter{};
        FirKernelArguments secondFilter{};
        for (std::size_t tap = 0; tap < first.firWeights.size(); ++tap) {
            firstFilter.weights[tap] = first.firWeights[tap];
            secondFilter.weights[tap] = second.firWeights[tap];
        }

        dim3 grid((width - 1) / kTailPairTileWidth + 1, (height - 1) / kTailPairTileHeight + 1);
        const dim3 block(kTailPairBlockWidth, kTailPairTileHeight);
        const auto launch = [&]<int SecondRadius>() {
#if defined(JUICER_TALL_FRAME_TESTS)
            if (const auto observed = JuicerTest::observe_launch(reinterpret_cast<const void*>(fir_scatter_tail_pair_kernel<SecondRadius>), grid, block, 0, stream); observed != cudaSuccess) {
                return observed;
            }
#endif
            fir_scatter_tail_pair_kernel<SecondRadius><<<grid, block, 0, stream>>>(
                source,
                sourceStride,
                accumulation,
                width,
                height,
                firstFilter,
                secondFilter,
                Spektrafilm::kScatterHalationExponentialAmplitudes[0],
                Spektrafilm::kScatterHalationExponentialAmplitudes[1]);
            const auto status = cudaGetLastError();
#if defined(JUICER_TALL_FRAME_TESTS)
            return JuicerTest::after_launch(status, stream);
#else
            return status;
#endif
        };
        return second.radius == 7 ? launch.operator()<7>() : launch.operator()<8>();
    }


    __global__ void fir_horizontal_scatter_core_kernel(
        const float* temporary,
        float* sourceAndDestination,
        std::size_t sourceStride,
        const float* tail,
        int width,
        int height,
        const __grid_constant__ FirKernelArguments filter,
        float tailWeight,
        float scatterAmount,
        JuicerCuda::FirstRow firstRow) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(firstRow.value + static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y);
        if (x >= width || y >= height) {
            return;
        }

        float core = 0.0f;
        for (int offset = -filter.radius; offset <= filter.radius; ++offset) {
            const int reflectedX = reflect_index(static_cast<std::int64_t>(x) + offset, width);
            core += temporary[static_cast<std::size_t>(y) * width + reflectedX] *
                    filter.weights[offset + filter.radius];
        }
        const std::size_t sourceIndex =
            static_cast<std::size_t>(y) * sourceStride + x;
        const std::size_t tailIndex = static_cast<std::size_t>(y) * width + x;
        const float source = sourceAndDestination[sourceIndex];
        sourceAndDestination[sourceIndex] = finalize_scatter_value(
            source, core, tail ? tail[tailIndex] : 0.0f, tailWeight, scatterAmount);
    }


    template <ScatterHalationGaussianKind Kind>
    using SweepScalar = std::conditional_t<Kind == ScatterHalationGaussianKind::YvvReplicateWide, double, float>;

    __device__ __forceinline__ void wide_step(
        double sample, double h, double g, double loss, double& average, double& place, double& speed) {
        average = __fma_rn(h, __dsub_rn(sample, average), average);
        speed = __fma_rn(g, __dsub_rn(average, place), __fma_rn(-loss, speed, speed));
        place = __dadd_rn(place, speed);
    }

    template <ScatterHalationGaussianKind Kind>
    __device__ __forceinline__ float yvv_step(float sample, float B, float B1, float B2, float B3, SweepScalar<Kind>& s1, SweepScalar<Kind>& s2, SweepScalar<Kind>& s3) {
        if constexpr (Kind == ScatterHalationGaussianKind::YvvReplicateWide) {
            wide_step(sample, B, B1, B2, s1, s2, s3);
            return __double2float_rn(s2);
        } else if constexpr (Kind == ScatterHalationGaussianKind::YvvReplicateFactored) {
            // Coefficients [h, g, t, 0] and state [p, y, previous difference].
            s1 += B * (sample - s1);
            s3 = B2 * s3 + B1 * (s1 - s2);
            s2 += s3;
            return s2;
        } else {
            const float value = B * sample + B1 * s1 + B2 * s2 + B3 * s3;
            s3 = s2;
            s2 = s1;
            s1 = value;
            return value;
        }
    }

    // Offsets are measured in forward sweep order, including for columns
    // whose first sample is in the last memory row.
    struct SweepBand {
        void* carry;
        int begin;
        int end;
        bool reverse;
    };

    template <typename Scalar>
    struct SweepState {
        Scalar first;
        Scalar second;
        Scalar third;
    };

    struct SweepExtent {
        int length;
        int lines;
        unsigned planes = 1;
    };

    template <typename Kernel, typename... Args>
    cudaError_t launch_sweep(SweepExtent extent, unsigned threads, void* carry, cudaStream_t stream, Kernel kernel, const Args&... args) {
        const int limit = JuicerCuda::ResourceOperations::halation_band_samples();
        const auto [length, lines, planes] = extent;
        const auto blocks = JuicerCuda::block_count(lines, threads);
        const auto submit = [&](SweepBand band) {
#if defined(JUICER_TALL_FRAME_TESTS)
            dim3 grid(blocks, planes);
            if (const auto observed = JuicerTest::observe_sweep(reinterpret_cast<const void*>(kernel), grid, threads, band.begin, band.end, band.reverse, stream); observed != cudaSuccess) {
                return observed;
            }
#else
            const dim3 grid(blocks, planes);
#endif
            kernel<<<grid, threads, 0, stream>>>(args..., band);
            const auto status = cudaGetLastError();
#if defined(JUICER_TALL_FRAME_TESTS)
            if (status == cudaSuccess) {
                return JuicerTest::after_sweep(band.carry, stream);
            }
#endif
            return status;
        };
        if (length <= limit) {
            return submit({nullptr, 0, length, false});
        }
        if (!carry) {
            return cudaErrorInvalidValue;
        }
        for (std::int64_t start = 0; start < length; start += limit) {
            const int end = static_cast<int>(std::min<std::int64_t>(length, start + limit));
            if (const auto status = submit({carry, static_cast<int>(start), end, false}); status != cudaSuccess) {
                return status;
            }
        }
        for (int end = length; end > 0;) {
            const int start = (end - 1) / limit * limit;
            if (const auto status = submit({carry, start, end, true}); status != cudaSuccess) {
                return status;
            }
            end = start;
        }
        return cudaSuccess;
    }

    template <ScatterHalationGaussianKind Kind>
    __device__ __forceinline__ void yvv_horizontal(
        const float* source,
        std::size_t sourceStride,
        float* temporary,
        int width,
        int height,
        float4 coefficients,
        SweepBand band) {
        const auto [B, B1, B2, B3] = coefficients;
        __shared__ float tile[kYvvTileSize][kYvvTileSize + 1];
        const int lane = static_cast<int>(threadIdx.x);
        const int firstRow = static_cast<int>(blockIdx.x) * kYvvTileSize;
        const int y = firstRow + lane;
        using State = SweepState<SweepScalar<Kind>>;
        auto* const states = static_cast<State*>(band.carry);
        // The loop spans at most one band. Widen only the final address.
        const int length = band.end - band.begin;
        if (!band.reverse) {
            const float first = y < height
                                    ? source[static_cast<std::size_t>(y) * sourceStride]
                                    : 0.0f;
            SweepScalar<Kind> w1 = first;
            SweepScalar<Kind> w2 = first;
            SweepScalar<Kind> w3 = Kind == ScatterHalationGaussianKind::YvvReplicate ? first : 0.0f;
            if (band.begin != 0 && y < height) {
                const auto prior = states[y];
                w1 = prior.first;
                w2 = prior.second;
                w3 = prior.third;
            }
            // One full warp cooperatively stages columns, then each lane recurs
            // through one row. Out-of-frame lanes still reach every warp barrier.
            for (int firstColumn = 0; firstColumn < length; firstColumn += kYvvTileSize) {
                const auto x = firstColumn + lane;
                const bool prefetchNext = length - x > kYvvTileSize;
#pragma unroll
                for (int row = 0; row < kYvvTileSize; ++row) {
                    const int sourceY = firstRow + row;
                    const std::size_t index = static_cast<std::size_t>(sourceY) * sourceStride + band.begin + x;
                    // Use the current tile's recurrence to give the next tile's reads time to arrive.
                    if (sourceY < height && prefetchNext) {
                        asm volatile("prefetch.global.L1 [%0];" : : "l"(source + (index + kYvvTileSize)));
                    }
                    tile[row][lane] = sourceY < height && x < length
                                          ? source[index]
                                          : 0.0f;
                }
                __syncwarp();
                const int columns = min(kYvvTileSize, length - firstColumn);
                for (int column = 0; column < columns; ++column) {
                    const float w = yvv_step<Kind>(tile[lane][column], B, B1, B2, B3, w1, w2, w3);
                    tile[lane][column] = w;
                }
                __syncwarp();
                for (int row = 0; row < kYvvTileSize; ++row) {
                    const int destinationY = firstRow + row;
                    if (destinationY < height && x < length) {
                        temporary[static_cast<std::size_t>(destinationY) * width + band.begin + x] = tile[row][lane];
                    }
                }
                __syncwarp();
            }

            if (states) {
                if (y < height) {
                    states[y] = {w1, w2, w3};
                }
                return;
            }
        }

        const float terminal = y < height
                                   ? temporary[static_cast<std::size_t>(y) * width + width - 1]
                                   : 0.0f;
        SweepScalar<Kind> y1 = terminal;
        SweepScalar<Kind> y2 = terminal;
        SweepScalar<Kind> y3 = Kind == ScatterHalationGaussianKind::YvvReplicate ? terminal : 0.0f;
        if (states && band.end != width && y < height) {
            const auto prior = states[y];
            y1 = prior.first;
            y2 = prior.second;
            y3 = prior.third;
        }
        for (int firstColumn = ((length - 1) / kYvvTileSize) * kYvvTileSize;
             firstColumn >= 0;
             firstColumn -= kYvvTileSize) {
            const auto x = firstColumn + lane;
            const bool prefetchNext = firstColumn >= kYvvTileSize;
#pragma unroll
            for (int row = 0; row < kYvvTileSize; ++row) {
                const int sourceY = firstRow + row;
                const std::size_t index = static_cast<std::size_t>(sourceY) * width + band.begin + x;
                if (sourceY < height && prefetchNext) {
                    asm volatile("prefetch.global.L1 [%0];" : : "l"(temporary + (index - kYvvTileSize)));
                }
                tile[row][lane] = sourceY < height && x < length
                                      ? temporary[index]
                                      : 0.0f;
            }
            __syncwarp();
            const int columns = min(kYvvTileSize, length - firstColumn);
            for (int column = columns - 1; column >= 0; --column) {
                const float value = yvv_step<Kind>(tile[lane][column], B, B1, B2, B3, y1, y2, y3);
                tile[lane][column] = value;
            }
            __syncwarp();
            for (int row = 0; row < kYvvTileSize; ++row) {
                const int destinationY = firstRow + row;
                if (destinationY < height && x < length) {
                    temporary[static_cast<std::size_t>(destinationY) * width + band.begin + x] = tile[row][lane];
                }
            }
            __syncwarp();
        }
        if (states && y < height) {
            states[y] = {y1, y2, y3};
        }
    }

    template <ScatterHalationGaussianKind Kind>
    __device__ __forceinline__ void yvv_vertical_accumulate(
        float* temporary, // NOLINT(bugprone-easily-swappable-parameters) Bind the recursion scratch before the accumulated plane.
        float* accumulation,
        int width,
        int height,
        float4 coefficients,
        float componentWeight,
        AccumulationMode mode,
        SweepBand band) {
        const auto [B, B1, B2, B3] = coefficients;
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (x >= width) {
            return;
        }

        using State = SweepState<SweepScalar<Kind>>;
        auto* const states = static_cast<State*>(band.carry);
        if (!band.reverse) {
            const std::size_t topIndex =
                static_cast<std::size_t>(height - 1) * width + x;
            const float first = temporary[topIndex];
            SweepScalar<Kind> w1 = first;
            SweepScalar<Kind> w2 = first;
            SweepScalar<Kind> w3 = Kind == ScatterHalationGaussianKind::YvvReplicate ? first : 0.0f;
            if (band.begin != 0) {
                const auto prior = states[x];
                w1 = prior.first;
                w2 = prior.second;
                w3 = prior.third;
            }
            // Prefetch independent inputs while preserving the ordered recurrence.
            for (std::int64_t firstRow = height - 1 - band.begin; firstRow >= height - band.end; firstRow -= kYvvPrefetchRows) {
                float values[kYvvPrefetchRows];
#pragma unroll
                for (int row = 0; row < kYvvPrefetchRows; ++row) {
                    const auto y = firstRow - row;
                    values[row] = y >= height - band.end ? temporary[static_cast<std::size_t>(y) * width + x] : 0.0f;
                }
#pragma unroll
                for (int row = 0; row < kYvvPrefetchRows; ++row) {
                    const auto y = firstRow - row;
                    if (y >= height - band.end) {
                        const std::size_t index = static_cast<std::size_t>(y) * width + x;
                        const float w = yvv_step<Kind>(values[row], B, B1, B2, B3, w1, w2, w3);
                        temporary[index] = w;
                    }
                }
            }

            if (states) {
                states[x] = {w1, w2, w3};
                return;
            }
        }

        const float terminal = temporary[x];
        SweepScalar<Kind> y1 = terminal;
        SweepScalar<Kind> y2 = terminal;
        SweepScalar<Kind> y3 = Kind == ScatterHalationGaussianKind::YvvReplicate ? terminal : 0.0f;
        if (states && band.end != height) {
            const auto prior = states[x];
            y1 = prior.first;
            y2 = prior.second;
            y3 = prior.third;
        }
        const bool initialize = mode == AccumulationMode::Initialize;
        for (std::int64_t firstRow = height - band.end; firstRow < height - band.begin; firstRow += kYvvPrefetchRows) {
            float values[kYvvPrefetchRows];
            float prior[kYvvPrefetchRows];
            // Issue the independent accumulator reads alongside the reverse-sweep inputs.
#pragma unroll
            for (int row = 0; row < kYvvPrefetchRows; ++row) {
                const auto y = firstRow + row;
                const std::size_t index = static_cast<std::size_t>(y) * width + x;
                values[row] = y < height - band.begin ? temporary[index] : 0.0f;
                prior[row] = !initialize && y < height - band.begin ? accumulation[index] : 0.0f;
            }
#pragma unroll
            for (int row = 0; row < kYvvPrefetchRows; ++row) {
                const auto y = firstRow + row;
                if (y < height - band.begin) {
                    const std::size_t index = static_cast<std::size_t>(y) * width + x;
                    const float value = yvv_step<Kind>(values[row], B, B1, B2, B3, y1, y2, y3);
                    accumulation[index] = initialize ? componentWeight * value
                                                     : __fmaf_rn(componentWeight, value, prior[row]);
                }
            }
        }
        if (states) {
            states[x] = {y1, y2, y3};
        }
    }

    float4 yvv_coefficients(const std::array<float, 4>& values) {
        return make_float4(values[0], values[1], values[2], values[3]);
    }

    template <ScatterHalationGaussianKind Kind>
    __global__ void yvv_horizontal_kernel(
        const float* source,
        std::size_t sourceStride,
        float* temporary,
        int width,
        int height, // NOLINT(bugprone-easily-swappable-parameters) The launch passes the image height before the leading YVV coefficient.
        float B,
        float B1,
        float B2,
        float B3,
        SweepBand band) {
        yvv_horizontal<Kind>(source, sourceStride, temporary, width, height, make_float4(B, B1, B2, B3), band);
    }

    template <ScatterHalationGaussianKind Kind>
    __global__ void yvv_vertical_accumulate_kernel(
        float* temporary, // NOLINT(bugprone-easily-swappable-parameters) Bind the recursion scratch before the accumulated plane.
        float* accumulation,
        int width,
        int height, // NOLINT(bugprone-easily-swappable-parameters) The launch passes the image height before the leading YVV coefficient.
        float B,
        float B1,
        float B2,
        float B3, // NOLINT(bugprone-easily-swappable-parameters) The final YVV coefficient precedes the component's contribution weight.
        float componentWeight,
        AccumulationMode mode,
        SweepBand band) {
        yvv_vertical_accumulate<Kind>(temporary, accumulation, width, height, make_float4(B, B1, B2, B3), componentWeight, mode, band);
    }

    struct BouncePair {
        float4 first;
        float4 second;
    };

    __global__ void bounce_horizontal_pair_kernel(float* reduced, int width, int height, BouncePair filters, SweepBand band) {
        const auto area = static_cast<std::size_t>(width) * height;
        const auto coefficients = blockIdx.y == 0 ? filters.first : filters.second;
        float* const temporary = reduced + (1 + blockIdx.y) * area;
        yvv_horizontal<ScatterHalationGaussianKind::YvvReplicate>(reduced, width, temporary, width, height, coefficients, band);
    }

    __global__ void bounce_vertical_pair_kernel(float* reduced, int width, int height, BouncePair filters, SweepBand band) {
        const auto area = static_cast<std::size_t>(width) * height;
        const auto coefficients = blockIdx.y == 0 ? filters.first : filters.second;
        float* const temporary = reduced + (1 + blockIdx.y) * area;
        float* const result = blockIdx.y == 0 ? reduced : reduced + 3 * area;
        yvv_vertical_accumulate<ScatterHalationGaussianKind::YvvReplicate>(temporary, result, width, height, coefficients, 1.0f, AccumulationMode::Initialize, band);
    }

    template <ScatterHalationGaussianKind Kind>
    __global__ void yvv_vertical_scatter_core_kernel(
        float* temporary, // NOLINT(bugprone-easily-swappable-parameters) Bind the recursion scratch before the in-place image plane.
        float* sourceAndDestination,
        std::size_t sourceStride,
        const float* tail,
        int width,
        int height, // NOLINT(bugprone-easily-swappable-parameters) The launch passes the image height before the leading YVV coefficient.
        float B,
        float B1,
        float B2,
        float B3, // NOLINT(bugprone-easily-swappable-parameters) Finish the YVV coefficients before supplying the tail mix and scatter amount.
        float tailWeight,
        float scatterAmount,
        SweepBand band) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (x >= width) {
            return;
        }

        using State = SweepState<SweepScalar<Kind>>;
        auto* const states = static_cast<State*>(band.carry);
        if (!band.reverse) {
            const std::size_t topIndex =
                static_cast<std::size_t>(height - 1) * width + x;
            const float first = temporary[topIndex];
            SweepScalar<Kind> w1 = first;
            SweepScalar<Kind> w2 = first;
            SweepScalar<Kind> w3 = Kind == ScatterHalationGaussianKind::YvvReplicate ? first : 0.0f;
            if (band.begin != 0) {
                const auto prior = states[x];
                w1 = prior.first;
                w2 = prior.second;
                w3 = prior.third;
            }
            // Prefetch independent inputs while preserving the ordered recurrence.
            for (std::int64_t firstRow = height - 1 - band.begin; firstRow >= height - band.end; firstRow -= kYvvPrefetchRows) {
                float values[kYvvPrefetchRows];
#pragma unroll
                for (int row = 0; row < kYvvPrefetchRows; ++row) {
                    const auto y = firstRow - row;
                    values[row] = y >= height - band.end ? temporary[static_cast<std::size_t>(y) * width + x] : 0.0f;
                }
#pragma unroll
                for (int row = 0; row < kYvvPrefetchRows; ++row) {
                    const auto y = firstRow - row;
                    if (y >= height - band.end) {
                        const std::size_t index = static_cast<std::size_t>(y) * width + x;
                        const float w = yvv_step<Kind>(values[row], B, B1, B2, B3, w1, w2, w3);
                        temporary[index] = w;
                    }
                }
            }

            if (states) {
                states[x] = {w1, w2, w3};
                return;
            }
        }

        const float terminal = temporary[x];
        SweepScalar<Kind> y1 = terminal;
        SweepScalar<Kind> y2 = terminal;
        SweepScalar<Kind> y3 = Kind == ScatterHalationGaussianKind::YvvReplicate ? terminal : 0.0f;
        if (states && band.end != height) {
            const auto prior = states[x];
            y1 = prior.first;
            y2 = prior.second;
            y3 = prior.third;
        }
        for (std::int64_t firstRow = height - band.end; firstRow < height - band.begin; firstRow += kYvvPrefetchRows) {
            float values[kYvvPrefetchRows];
#pragma unroll
            for (int row = 0; row < kYvvPrefetchRows; ++row) {
                const auto y = firstRow + row;
                values[row] = y < height - band.begin ? temporary[static_cast<std::size_t>(y) * width + x] : 0.0f;
            }
#pragma unroll
            for (int row = 0; row < kYvvPrefetchRows; ++row) {
                const auto y = firstRow + row;
                if (y < height - band.begin) {
                    const std::size_t filterIndex =
                        static_cast<std::size_t>(y) * width + x;
                    const float core = yvv_step<Kind>(values[row], B, B1, B2, B3, y1, y2, y3);
                    const std::size_t sourceIndex =
                        static_cast<std::size_t>(y) * sourceStride + x;
                    const float source = sourceAndDestination[sourceIndex];
                    sourceAndDestination[sourceIndex] = finalize_scatter_value(
                        source,
                        core,
                        tail ? tail[filterIndex] : 0.0f,
                        tailWeight,
                        scatterAmount);
                }
            }
        }
        if (states) {
            states[x] = {y1, y2, y3};
        }
    }

    __global__ void identity_scatter_core_kernel(
        float* sourceAndDestination,
        std::size_t sourceStride,
        const float* tail,
        int width,
        int height, // NOLINT(bugprone-easily-swappable-parameters) The launch passes the image height before the tail fraction.
        float tailWeight,
        float scatterAmount,
        JuicerCuda::FirstRow firstRow) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(firstRow.value + static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y);
        if (x >= width || y >= height) {
            return;
        }
        const std::size_t sourceIndex =
            static_cast<std::size_t>(y) * sourceStride + x;
        const std::size_t tailIndex = static_cast<std::size_t>(y) * width + x;
        const float source = sourceAndDestination[sourceIndex];
        sourceAndDestination[sourceIndex] = finalize_scatter_value(
            source, source, tail ? tail[tailIndex] : 0.0f, tailWeight, scatterAmount);
    }

    __global__ void bounce_downsample_kernel(
        const float* source, std::size_t stride, float* reduced, int width, int height, JuicerCuda::FirstRow firstRow) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(firstRow.value + static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y);
        if (x >= width || y >= height) {
            return;
        }
        const float* top = source + 2 * (static_cast<std::size_t>(y) * stride + static_cast<std::size_t>(x));
        const float* bottom = top + stride;
        reduced[static_cast<std::size_t>(y) * width + x] =
            ((top[0] + top[1]) + (bottom[0] + bottom[1])) * 0.25f;
    }

    __device__ float bounce_sample(
        const float* plane, int width, int height, int x, int y) { // NOLINT(bugprone-easily-swappable-parameters) The bounce plane extent precedes the full-grid sample coordinates.
        // The 2x2 means lie between full-grid centres. Clamp both neighbours
        // independently to continue the replicated YVV boundary.
        const int col = x / 2;
        const int row = y / 2;
        const int nearX = (x & 1) ? min(col + 1, width - 1) : max(col - 1, 0);
        const int nearY = (y & 1) ? min(row + 1, height - 1) : max(row - 1, 0);
        const float* a = plane + static_cast<std::size_t>(row) * width;
        const float* b = plane + static_cast<std::size_t>(nearY) * width;
        const float first = __fmaf_rn(0.75f, a[col], 0.25f * a[nearX]);
        const float second = __fmaf_rn(0.75f, b[col], 0.25f * b[nearX]);
        return __fmaf_rn(0.75f, first, 0.25f * second);
    }

    __device__ float reconstruct_bounce_sum(
        const float* first,
        const float* second,
        int width,
        int height,
        int x,
        int y,
        float firstWeight,
        float secondWeight, // NOLINT(bugprone-easily-swappable-parameters) Weight the second bounce before adding it to the partial sum.
        float prior) {
        float sum = __fmaf_rn(firstWeight, bounce_sample(first, width / 2, height / 2, x, y), prior);
        if (second) {
            sum = __fmaf_rn(secondWeight, bounce_sample(second, width / 2, height / 2, x, y), sum);
        }
        return sum;
    }

    __device__ float finalize_back_reflection_value(
        float source, float sum, float totalStrength, bool renormalize) {
        const float added = source + totalStrength * sum;
        return renormalize ? added / (1.0f + totalStrength) : added;
    }

    __global__ void bounce_reconstruct_kernel(
        const float* first, const float* second, float* accumulation, int width, int height, float firstWeight, float secondWeight, JuicerCuda::FirstRow firstRow) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(firstRow.value + static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y);
        if (x >= width || y >= height) {
            return;
        }
        const auto i = static_cast<std::size_t>(y) * width + x;
        accumulation[i] = reconstruct_bounce_sum(first, second, width, height, x, y, firstWeight, secondWeight, accumulation[i]);
    }

    __global__ void bounce_reconstruct_finalize_kernel(
        const float* first,
        const float* second,
        const float* accumulation,
        float* sourceAndDestination,
        std::size_t sourceStride, // NOLINT(bugprone-easily-swappable-parameters) The source stride belongs to the source planes and precedes the render extent.
        int width,
        int height,
        float firstWeight,
        float secondWeight, // NOLINT(bugprone-easily-swappable-parameters) The second bounce weight precedes the overall reflection strength.
        float totalStrength,
        bool renormalize,
        JuicerCuda::FirstRow firstRow) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(firstRow.value + static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y);
        if (x >= width || y >= height) {
            return;
        }
        const auto accumulationIndex = static_cast<std::size_t>(y) * width + x;
        // The last explicit RN FMA supplies the same Float32 sum as the packed store.
        const float sum = reconstruct_bounce_sum(first, second, width, height, x, y, firstWeight, secondWeight, accumulation[accumulationIndex]);
        const auto sourceIndex = static_cast<std::size_t>(y) * sourceStride + x;
        sourceAndDestination[sourceIndex] = finalize_back_reflection_value(
            sourceAndDestination[sourceIndex], sum, totalStrength, renormalize);
    }

    __global__ void back_reflection_finalize_kernel(
        float* sourceAndDestination,
        std::size_t sourceStride,
        const float* accumulation,
        int width,
        int height, // NOLINT(bugprone-easily-swappable-parameters) The image extent precedes the overall reflection strength.
        float totalStrength,
        bool renormalize,
        JuicerCuda::FirstRow firstRow) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(firstRow.value + static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y);
        if (x >= width || y >= height) {
            return;
        }
        const std::size_t sourceIndex =
            static_cast<std::size_t>(y) * sourceStride + x;
        const std::size_t accumulationIndex =
            static_cast<std::size_t>(y) * width + x;
        sourceAndDestination[sourceIndex] = finalize_back_reflection_value(
            sourceAndDestination[sourceIndex], accumulation[accumulationIndex], totalStrength, renormalize);
    }


    dim3 image_grid(int width, int height) {
        return dim3(
            JuicerCuda::block_count(width, kBlockWidth),
            JuicerCuda::block_count(height, kBlockHeight));
    }

    cudaError_t launch_clear(
        float* plane,
        int width,
        int height,
        cudaStream_t stream) {
        return JuicerCuda::launch_rows({image_grid(width, height), dim3(kBlockWidth, kBlockHeight), 0, stream}, kBlockHeight, clear_plane_kernel, plane, width, height);
    }


    cudaError_t launch_weighted_gaussian(
        void* sweep,
        const float* source,
        std::size_t sourceStride,
        float* temporary,
        float* accumulation,
        int width,
        int height,
        const ScatterHalationGaussianDescriptor& gaussian,
        float componentWeight,
        AccumulationMode mode,
        cudaStream_t stream) {
        const dim3 grid = image_grid(width, height);
        const dim3 block(kBlockWidth, kBlockHeight);
        switch (gaussian.kind) {
            case ScatterHalationGaussianKind::Identity:
                return JuicerCuda::launch_rows({grid, block, 0, stream}, kBlockHeight, weighted_identity_kernel, source, sourceStride, accumulation, width, height, componentWeight, mode);
            case ScatterHalationGaussianKind::FirReflect: {
                FirKernelArguments filter{};
                filter.radius = gaussian.radius;
                for (std::size_t index = 0; index < gaussian.firWeights.size(); ++index) {
                    filter.weights[index] = gaussian.firWeights[index];
                }
                if (const cudaError_t status = JuicerCuda::launch_rows({grid, block, 0, stream}, kBlockHeight, fir_vertical_kernel, source, sourceStride, temporary, width, height, filter); status != cudaSuccess) {
                    return status;
                }
                const auto launchHorizontal = [&]<bool UseInterior>() {
                    return JuicerCuda::launch_rows({grid, block, 0, stream}, kBlockHeight, fir_horizontal_accumulate_kernel<UseInterior>, temporary, accumulation, width, height, filter, componentWeight, mode);
                };
                if (filter.radius >= kLongHorizontalFirMinRadius) {
                    return launchHorizontal.operator()<true>();
                }
                return launchHorizontal.operator()<false>();
            }
            case ScatterHalationGaussianKind::YvvReplicate:
            case ScatterHalationGaussianKind::YvvReplicateFactored:
            case ScatterHalationGaussianKind::YvvReplicateWide: {
                const auto launch = [&]<ScatterHalationGaussianKind Kind>(const std::array<float, 4>& coefficients) {
                    const auto horizontal = launch_sweep({width, height}, kYvvTileSize, sweep, stream, yvv_horizontal_kernel<Kind>, source, sourceStride, temporary, width, height, coefficients[0], coefficients[1], coefficients[2], coefficients[3]);
                    if (horizontal != cudaSuccess) {
                        return horizontal;
                    }
                    constexpr unsigned verticalThreads = Kind == ScatterHalationGaussianKind::YvvReplicateWide ? 32 : kLineThreads;
                    return launch_sweep({height, width}, verticalThreads, sweep, stream, yvv_vertical_accumulate_kernel<Kind>, temporary, accumulation, width, height, coefficients[0], coefficients[1], coefficients[2], coefficients[3], componentWeight, mode);
                };
                if (gaussian.kind == ScatterHalationGaussianKind::YvvReplicateWide) {
                    return launch.template operator()<ScatterHalationGaussianKind::YvvReplicateWide>(gaussian.yvv);
                }
                return gaussian.kind == ScatterHalationGaussianKind::YvvReplicate
                           ? launch.template operator()<ScatterHalationGaussianKind::YvvReplicate>(gaussian.yvv)
                           : launch.template operator()<ScatterHalationGaussianKind::YvvReplicateFactored>(gaussian.yvv);
            }
        }
        return cudaErrorInvalidValue;
    }

    cudaError_t launch_scatter_core(
        void* sweep,
        float* sourceAndDestination,
        std::size_t sourceStride,
        float* temporary,
        const float* tail,
        int width,
        int height,
        const ScatterHalationGaussianDescriptor& gaussian,
        float tailWeight,
        float scatterAmount,
        cudaStream_t stream) {
        const dim3 grid = image_grid(width, height);
        const dim3 block(kBlockWidth, kBlockHeight);
        switch (gaussian.kind) {
            case ScatterHalationGaussianKind::Identity:
                return JuicerCuda::launch_rows({grid, block, 0, stream}, kBlockHeight, identity_scatter_core_kernel, sourceAndDestination, sourceStride, tail, width, height, tailWeight, scatterAmount);
            case ScatterHalationGaussianKind::FirReflect: {
                FirKernelArguments filter{};
                filter.radius = gaussian.radius;
                for (std::size_t index = 0; index < gaussian.firWeights.size(); ++index) {
                    filter.weights[index] = gaussian.firWeights[index];
                }
                if (const cudaError_t status = JuicerCuda::launch_rows({grid, block, 0, stream}, kBlockHeight, fir_vertical_kernel, sourceAndDestination, sourceStride, temporary, width, height, filter); status != cudaSuccess) {
                    return status;
                }
                return JuicerCuda::launch_rows({grid, block, 0, stream}, kBlockHeight, fir_horizontal_scatter_core_kernel, temporary, sourceAndDestination, sourceStride, tail, width, height, filter, tailWeight, scatterAmount);
            }
            case ScatterHalationGaussianKind::YvvReplicate:
            case ScatterHalationGaussianKind::YvvReplicateFactored:
            case ScatterHalationGaussianKind::YvvReplicateWide: {
                const auto launch = [&]<ScatterHalationGaussianKind Kind>(const std::array<float, 4>& coefficients) {
                    const auto horizontal = launch_sweep({width, height}, kYvvTileSize, sweep, stream, yvv_horizontal_kernel<Kind>, sourceAndDestination, sourceStride, temporary, width, height, coefficients[0], coefficients[1], coefficients[2], coefficients[3]);
                    if (horizontal != cudaSuccess) {
                        return horizontal;
                    }
                    return launch_sweep({height, width}, kLineThreads, sweep, stream, yvv_vertical_scatter_core_kernel<Kind>, temporary, sourceAndDestination, sourceStride, tail, width, height, coefficients[0], coefficients[1], coefficients[2], coefficients[3], tailWeight, scatterAmount);
                };
                if (gaussian.kind == ScatterHalationGaussianKind::YvvReplicateWide) {
                    return launch.template operator()<ScatterHalationGaussianKind::YvvReplicateWide>(gaussian.yvv);
                }
                return gaussian.kind == ScatterHalationGaussianKind::YvvReplicate
                           ? launch.template operator()<ScatterHalationGaussianKind::YvvReplicate>(gaussian.yvv)
                           : launch.template operator()<ScatterHalationGaussianKind::YvvReplicateFactored>(gaussian.yvv);
            }
        }
        return cudaErrorInvalidValue;
    }

    JuicerCuda::ScatterHalationLaunchResult failure(
        cudaError_t status,
        JuicerCuda::ScatterHalationLaunchStage stage,
        JuicerCuda::ScatterHalationLaunchChannel channel,
        int gaussianIndex = -1) {
        return {status, stage, channel, gaussianIndex};
    }
} // namespace

#if defined(JUICER_TEST_SEAMS) || defined(JUICER_TALL_FRAME_TESTS)
namespace JuicerTest {
    namespace {
        __global__ void wide_state_kernel(double* states, float h, float g, float loss) {
            double average = 0.0;
            double place = 0.0;
            double speed = 0.0;
            for (int i = 0; i <= 90; ++i) {
                wide_step(i == 0 ? 0.0 : 1.0, h, g, loss, average, place, speed);
                if (i == 3) {
                    states[0] = average;
                    states[1] = speed;
                }
            }
            states[2] = speed;
        }
    } // namespace

    cudaError_t probe_wide_state(double* states, const ScatterHalationGaussianDescriptor& filter) {
        wide_state_kernel<<<1, 1>>>(states, filter.yvv[0], filter.yvv[1], filter.yvv[2]);
        return cudaGetLastError();
    }

    cudaError_t probe_halation_blur(const JuicerCuda::ScatterHalationPreparedView& view, const ScatterHalationGaussianDescriptor& filter) {
        return launch_weighted_gaussian(view.sweep, view.currentCarrier.redSensitive, view.currentCarrier.rowStrideFloats, view.filterTemp, view.weightedAccumulation, view.fullFrameWidth, view.fullFrameHeight, filter, 1.0f, AccumulationMode::Initialize, nullptr);
    }
} // namespace JuicerTest
#endif

namespace JuicerCuda {
    ScatterHalationLaunchResult launch_scatter_halation(
        const ScatterHalationPreparedView& view,
        cudaStream_t stream) {
        const CameraFilmLinearExposurePlanes& carrier = view.currentCarrier;
        if (!view.descriptor || view.descriptor->recipeHash == 0 ||
            view.fullFrameWidth <= 0 || view.fullFrameHeight <= 0 ||
            !carrier.redSensitive || !carrier.greenSensitive ||
            !carrier.blueSensitive ||
            carrier.rowStrideFloats <
                static_cast<std::size_t>(view.fullFrameWidth) ||
            !view.filterTemp || !view.weightedAccumulation ||
            view.filterTemp == view.weightedAccumulation ||
            view.filterTemp == carrier.redSensitive ||
            view.filterTemp == carrier.greenSensitive ||
            view.filterTemp == carrier.blueSensitive ||
            view.weightedAccumulation == carrier.redSensitive ||
            view.weightedAccumulation == carrier.greenSensitive ||
            view.weightedAccumulation == carrier.blueSensitive ||
            carrier.redSensitive == carrier.greenSensitive ||
            carrier.redSensitive == carrier.blueSensitive ||
            carrier.greenSensitive == carrier.blueSensitive) {
            return failure(
                cudaErrorInvalidValue,
                ScatterHalationLaunchStage::Binding,
                ScatterHalationLaunchChannel::None);
        }

        const std::array<float*, 3> planes{{carrier.redSensitive,
                                            carrier.greenSensitive,
                                            carrier.blueSensitive}};
        constexpr std::array<ScatterHalationLaunchChannel, 3> channels{{ScatterHalationLaunchChannel::Red,
                                                                        ScatterHalationLaunchChannel::Green,
                                                                        ScatterHalationLaunchChannel::Blue}};
        const ScatterHalationFrameDescriptor& descriptor = *view.descriptor;
        for (std::size_t channelIndex = 0; channelIndex < planes.size();
             ++channelIndex) {
            float* const plane = planes[channelIndex];
            const ScatterHalationLaunchChannel channel = channels[channelIndex];
            const ScatterHalationChannelDescriptor& schedule =
                descriptor.channels[channelIndex];

            const bool skipScatter = descriptor.scatterAmount == 0.0f;
            if (!skipScatter) {
                cudaError_t status = cudaSuccess;
                if (schedule.tailWeight > 0.0f) {
                    const auto& first = schedule.tail[0];
                    const auto& second = schedule.tail[1];
                    const bool fusedPair =
                        view.fullFrameWidth <= std::numeric_limits<int>::max() / 2 &&
                        view.fullFrameHeight <= kTailPairMaxHeight &&
                        first.kind == ScatterHalationGaussianKind::FirReflect &&
                        second.kind == ScatterHalationGaussianKind::FirReflect &&
                        first.radius == kFirstTailRadius &&
                        (second.radius == 7 || second.radius == 8);
                    std::size_t gaussianIndex = 0;
                    if (fusedPair) {
                        // The pair initializes the accumulator for the third tail component.
                        status = launch_fir_scatter_tail_pair(
                            plane,
                            carrier.rowStrideFloats,
                            view.weightedAccumulation,
                            view.fullFrameWidth,
                            view.fullFrameHeight,
                            first,
                            second,
                            stream);
                        if (status != cudaSuccess) {
                            return failure(
                                status,
                                ScatterHalationLaunchStage::ScatterTailPair,
                                channel);
                        }
                        gaussianIndex = 2;
                    } else {
                        status = launch_clear(
                            view.weightedAccumulation,
                            view.fullFrameWidth,
                            view.fullFrameHeight,
                            stream);
                        if (status != cudaSuccess) {
                            return failure(
                                status,
                                ScatterHalationLaunchStage::ScatterAccumulatorClear,
                                channel);
                        }
                    }

                    for (; gaussianIndex < schedule.tail.size(); ++gaussianIndex) {
                        status = launch_weighted_gaussian(view.sweep,
                                                          plane,
                                                          carrier.rowStrideFloats,
                                                          view.filterTemp,
                                                          view.weightedAccumulation,
                                                          view.fullFrameWidth,
                                                          view.fullFrameHeight,
                                                          schedule.tail[gaussianIndex],
                                                          Spektrafilm::kScatterHalationExponentialAmplitudes
                                                              [gaussianIndex],
                                                          gaussianIndex == 0 ? AccumulationMode::Initialize
                                                                             : AccumulationMode::Add,
                                                          stream);
                        if (status != cudaSuccess) {
                            return failure(
                                status,
                                ScatterHalationLaunchStage::ScatterTail,
                                channel,
                                static_cast<int>(gaussianIndex));
                        }
                    }
                }

                status = launch_scatter_core(view.sweep,
                                             plane,
                                             carrier.rowStrideFloats,
                                             view.filterTemp,
                                             schedule.tailWeight > 0.0f ? view.weightedAccumulation : nullptr,
                                             view.fullFrameWidth,
                                             view.fullFrameHeight,
                                             schedule.core,
                                             schedule.tailWeight,
                                             descriptor.scatterAmount,
                                             stream);
                if (status != cudaSuccess) {
                    return failure(
                        status,
                        ScatterHalationLaunchStage::ScatterCore,
                        channel);
                }
            }

            if (schedule.totalStrength == 0.0f) {
                continue;
            }

            cudaError_t status = launch_clear(
                view.weightedAccumulation,
                view.fullFrameWidth,
                view.fullFrameHeight,
                stream);
            if (status != cudaSuccess) {
                return failure(
                    status,
                    ScatterHalationLaunchStage::BackReflectionAccumulatorClear,
                    channel);
            }
            bool finalizedByReconstruction = false;
            for (std::size_t gaussianIndex = 0;
                 gaussianIndex < descriptor.bounceCount;
                 ++gaussianIndex) {
                if (schedule.bounce[gaussianIndex].halfGrid) {
                    const bool paired = gaussianIndex == 1 && descriptor.bounceCount >= 3 && schedule.bounce[2].halfGrid;
                    const int width = view.fullFrameWidth / 2;
                    const int height = view.fullFrameHeight / 2;
                    const auto area = static_cast<std::size_t>(width) * height;
                    const bool batch = paired && area <= kMaxPairedBouncePixels &&
                                       schedule.bounce[1].kind == ScatterHalationGaussianKind::YvvReplicate &&
                                       schedule.bounce[2].kind == ScatterHalationGaussianKind::YvvReplicate &&
                                       std::max(width, height) <= JuicerCuda::ResourceOperations::halation_band_samples();
                    // Serial bounces share quarter 1 and store results in 2 and 3.
                    // Batched horizontals read 0 into 1 and 2. Only the following
                    // vertical launch on this stream may reuse 0 for the first result.
                    float* const reduced = view.filterTemp;
                    float* const sweep = reduced + area;
                    float* const first = batch ? reduced : sweep + area;
                    float* const second = paired ? reduced + 3 * area : nullptr;
                    const dim3 block(kBlockWidth, kBlockHeight);
                    status = JuicerCuda::launch_rows({image_grid(width, height), block, 0, stream}, kBlockHeight, bounce_downsample_kernel, plane, carrier.rowStrideFloats, reduced, width, height);
                    if (status != cudaSuccess) {
                        return failure(status, ScatterHalationLaunchStage::BackReflectionDownsample, channel, static_cast<int>(gaussianIndex));
                    }
                    const auto last = gaussianIndex + static_cast<std::size_t>(paired);
                    if (batch) {
                        const BouncePair filters{yvv_coefficients(schedule.bounce[1].yvv), yvv_coefficients(schedule.bounce[2].yvv)};
                        status = launch_sweep({width, height, 2}, kYvvTileSize, nullptr, stream, bounce_horizontal_pair_kernel, reduced, width, height, filters);
                        if (status == cudaSuccess) {
                            status = launch_sweep({height, width, 2}, kLineThreads, nullptr, stream, bounce_vertical_pair_kernel, reduced, width, height, filters);
                        }
                        if (status != cudaSuccess) {
                            return failure(status, ScatterHalationLaunchStage::BackReflectionBounce, channel);
                        }
                    } else {
                        for (auto index = gaussianIndex; index <= last; ++index) {
                            status = launch_weighted_gaussian(view.sweep,
                                                              reduced,
                                                              static_cast<std::size_t>(width),
                                                              sweep,
                                                              index == gaussianIndex ? first : second,
                                                              width,
                                                              height,
                                                              schedule.bounce[index],
                                                              1.0f,
                                                              AccumulationMode::Initialize,
                                                              stream);
                            if (status != cudaSuccess) {
                                return failure(status, ScatterHalationLaunchStage::BackReflectionBounce, channel, static_cast<int>(index));
                            }
                        }
                    }
                    const dim3 grid = image_grid(view.fullFrameWidth, view.fullFrameHeight);
                    const float firstWeight = descriptor.bounceWeights[gaussianIndex];
                    const float secondWeight = descriptor.bounceWeights[last];
                    finalizedByReconstruction = last + 1 == descriptor.bounceCount;
                    if (finalizedByReconstruction) {
                        // The sweeps have consumed the carrier. Reconstruction reads distinct reduced planes.
                        status = JuicerCuda::launch_rows({grid, block, 0, stream}, kBlockHeight, bounce_reconstruct_finalize_kernel, first, second, view.weightedAccumulation, plane, carrier.rowStrideFloats, view.fullFrameWidth, view.fullFrameHeight, firstWeight, secondWeight, schedule.totalStrength, descriptor.renormalize);
                    } else {
                        status = JuicerCuda::launch_rows({grid, block, 0, stream}, kBlockHeight, bounce_reconstruct_kernel, first, second, view.weightedAccumulation, view.fullFrameWidth, view.fullFrameHeight, firstWeight, secondWeight);
                    }
                    if (status != cudaSuccess) {
                        return failure(status, ScatterHalationLaunchStage::BackReflectionReconstruct, channel, static_cast<int>(gaussianIndex));
                    }
                    gaussianIndex = last;
                    continue;
                }
                status = launch_weighted_gaussian(view.sweep,
                                                  plane,
                                                  carrier.rowStrideFloats,
                                                  view.filterTemp,
                                                  view.weightedAccumulation,
                                                  view.fullFrameWidth,
                                                  view.fullFrameHeight,
                                                  schedule.bounce[gaussianIndex],
                                                  descriptor.bounceWeights[gaussianIndex],
                                                  gaussianIndex == 0 ? AccumulationMode::Initialize
                                                                     : AccumulationMode::Add,
                                                  stream);
                if (status != cudaSuccess) {
                    return failure(
                        status,
                        ScatterHalationLaunchStage::BackReflectionBounce,
                        channel,
                        static_cast<int>(gaussianIndex));
                }
#if defined(JUICER_TEST_SEAMS)
                if (gaussianIndex == 0 && channelIndex == 0) {
                    JuicerTest::observe_first_red_bounce(view, stream);
                }
#endif
            }

            if (finalizedByReconstruction) {
                continue;
            }

            status = JuicerCuda::launch_rows({image_grid(view.fullFrameWidth, view.fullFrameHeight), dim3(kBlockWidth, kBlockHeight), 0, stream}, kBlockHeight, back_reflection_finalize_kernel, plane, carrier.rowStrideFloats, view.weightedAccumulation, view.fullFrameWidth, view.fullFrameHeight, schedule.totalStrength, descriptor.renormalize);
            if (status != cudaSuccess) {
                return failure(
                    status,
                    ScatterHalationLaunchStage::BackReflectionFinalize,
                    channel);
            }
        }
        return {};
    }

} // namespace JuicerCuda
