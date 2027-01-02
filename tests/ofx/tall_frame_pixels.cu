#include "tall_frame_pixels.h"

#include <cstddef>
#include <cuda_runtime.h>

namespace JuicerTest {
    namespace {
        // Independent, serial 1a calculation at small sizes only. Preserve
        // float contraction order, including rounding g*(mean-place) before
        // the factored feedback FMA. Record state without ever reloading it.
        __global__ void reference_kernel(float* image, int width, int height, float4 b, bool direct, int samples, float3* states) {
            for (int line = 0; line < height + width; ++line) {
                const bool vertical = line >= height;
                const int count = vertical ? height : width;
                const int origin = vertical ? (height - 1) * width + (line - height) : line * width;
                const int step = vertical ? -width : 1;
                for (int pass = 0; pass < 2; ++pass) {
                    const float first = image[origin + (pass ? count - 1 : 0) * step];
                    float3 state{first, first, direct ? first : 0.F};
                    for (int i = 0; i < count; ++i) {
                        const int j = pass ? count - 1 - i : i;
                        auto& word = image[origin + j * step];
                        if (direct) {
                            word = __fmaf_rn(b.w, state.z, __fmaf_rn(b.z, state.y, __fmaf_rn(b.y, state.x, __fmul_rn(b.x, word))));
                            state = {word, state.x, state.y};
                        } else {
                            state.x = __fmaf_rn(b.x, word - state.x, state.x);
                            state.z = __fmaf_rn(b.z, state.z, __fmul_rn(b.y, state.x - state.y));
                            state.y += state.z;
                            word = state.y;
                        }
                        if ((line == 0 || line == height) && (pass ? j % samples == 0 : (j + 1 == count || (j + 1) % samples == 0))) {
                            *states++ = state;
                        }
                    }
                }
            }
        }

        __global__ void empty_kernel() {}

        constexpr unsigned kThreads = 256;

        __global__ void fill_kernel(float* source, Raster image, bool repeat) {
            const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const auto y = i / image.width;
            const auto x = i % image.width;
            if (y >= static_cast<unsigned>(image.height)) {
                return;
            }
            const auto row = repeat ? y % 64 : y;
            auto* pixel = source + y * image.pitch + 4 * x;
            pixel[0] = static_cast<float>((x + 31 * row) % 4093 + 1) / 4096.F;
            pixel[1] = static_cast<float>((13 * x + row) % 8191 + 1) / 8192.F;
            pixel[2] = static_cast<float>((7 * x + 17 * row) % 16381 + 1) / 16384.F;
            pixel[3] = static_cast<float>(image.width > image.height ? x : row) / 8388608.F;
        }

        __global__ void compare_kernel(const float* actual, const float* reference, const float* source, Raster image, int referenceHeight, unsigned* firstError) {
            const auto x = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (x >= static_cast<unsigned>(image.pitch)) {
                return;
            }
            for (std::size_t y = blockIdx.y; y < static_cast<unsigned>(image.height); y += gridDim.y) {
                const auto i = y * image.pitch + x;
                const auto expected = (y % referenceHeight) * image.pitch + x;
                const bool active = x < static_cast<std::size_t>(image.width) * 4U;
                const auto word = __float_as_uint(actual[i]);
                if (word != __float_as_uint(reference[expected]) ||
                    (active && (!isfinite(actual[i]) || (x % 4 == 3 && word != __float_as_uint(source[i])))) ||
                    (!active && word != 0xffffffffU)) {
                    atomicMin(firstError, static_cast<unsigned>(i));
                }
            }
        }
    } // namespace

    cudaError_t reference_states(float* image, int width, int height, const ScatterHalationGaussianDescriptor& filter, int samples, float3* states) {
        const auto& b = filter.yvv;
        reference_kernel<<<1, 1>>>(image, width, height, float4{b[0], b[1], b[2], b[3]}, filter.kind == ScatterHalationGaussianKind::YvvReplicate, samples, states);
        return cudaGetLastError();
    }

    cudaError_t zero_grid_status() {
        empty_kernel<<<0, 1>>>();
        return cudaGetLastError();
    }

    cudaError_t fill_source(float* source, Raster image, bool repeat) {
        const auto count = static_cast<std::size_t>(image.width) * image.height;
        fill_kernel<<<(count + kThreads - 1) / kThreads, kThreads>>>(source, image, repeat);
        return cudaGetLastError();
    }

    cudaError_t compare_pixels(const float* actual, const float* reference, const float* source, Raster image, int referenceHeight, unsigned* firstError) {
        const dim3 grid((image.pitch + kThreads - 1) / kThreads, image.height < 32768 ? image.height : 32768);
        compare_kernel<<<grid, kThreads>>>(actual, reference, source, image, referenceHeight, firstError);
        return cudaGetLastError();
    }
} // namespace JuicerTest
