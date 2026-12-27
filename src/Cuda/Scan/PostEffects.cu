#include "Cuda/ImageLaunch.cuh"
#include "Cuda/Scan/PostEffects.h"
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "Cuda/JuicerCudaDeviceHelpers.cuh"

#include "Cuda/JuicerCudaBlur.h"
#include "Cuda/JuicerCudaBlur.cuh"
#include "Cuda/Scan/OutputEncoding.cuh"

using JuicerCuda::apply_output_encoding_device;
using JuicerCuda::reflect_index_half_sample_wide_device;

namespace {

    struct GateCoordinate {
        std::int64_t pixel;
        int extent;
    };

    struct GateAxis {
        int lower;
        int upper;
        float fraction;
    };

    __device__ __forceinline__ GateAxis gate_axis(GateCoordinate coordinate) {
        const auto [pixel, extent] = coordinate;
        const float at = static_cast<float>(pixel) * 0.5f - 0.25f;
        const float position = fminf(fmaxf(at, 0.0f), static_cast<float>(extent - 1));
        // The float limit can round up past the last texel. Clamp in
        // integer space before computing either neighbour or address.
        const unsigned last = static_cast<unsigned>(extent - 1);
        const int lower = static_cast<int>(min(static_cast<unsigned>(floorf(position)), last));
        return {lower, lower < extent - 1 ? lower + 1 : lower, position - static_cast<float>(lower)};
    }

    struct GateTransmittanceSample {
        const float* mask = nullptr;
        GateCoordinate x{};
        GateCoordinate y{};
    };

    __device__ __forceinline__ float sample_gate_transmittance_device(GateTransmittanceSample sample) {
        const float* mask = sample.mask;
        const int width = sample.x.extent;
        const int height = sample.y.extent;
        if (!mask || width <= 0 || height <= 0) {
            return 0.0f;
        }
        const auto [x0, x1, tx] = gate_axis(sample.x);
        const auto [y0, y1, ty] = gate_axis(sample.y);
        const auto row0 = static_cast<std::size_t>(y0) * width;
        const auto row1 = static_cast<std::size_t>(y1) * width;
        const float m00 = ldg_f(mask + row0 + x0);
        const float m10 = ldg_f(mask + row0 + x1);
        const float m01 = ldg_f(mask + row1 + x0);
        const float m11 = ldg_f(mask + row1 + x1);
        const float m0 = m00 + (m10 - m00) * tx;
        const float m1 = m01 + (m11 - m01) * tx;
        return m0 + (m1 - m0) * ty;
    }

    struct VerticalUnsharpInput {
        float* output = nullptr;
        const float* horizontalBlur = nullptr;
        int width = 0;
        int height = 0;
        const float* kernel = nullptr;
        int radius = 0;
        float amount = 0.0f;
    };

    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters) The operands name the pixel, blur sum and sharpening amount at both call sites.
    __device__ __forceinline__ float unsharp_value(float source, double blurredSum, float amount) {
        const float blurred = (isfinite(blurredSum) && !isnan(blurredSum)) ? static_cast<float>(blurredSum) : 0.0f;
        const double v0 = static_cast<double>(source);
        const double vb = static_cast<double>(blurred);
        const double a = static_cast<double>(amount);
        const double outV = v0 + a * (v0 - vb);
        return (isfinite(outV) && !isnan(outV)) ? static_cast<float>(outV) : 0.0f;
    }

    constexpr int kUnsharpBlockWidth = 32;
    constexpr int kUnsharpBlockHeight = 8;
    constexpr int kUnsharpFiveTapRadius = 2;
    constexpr int kUnsharpRowsPerThread = 4;
    constexpr int kUnsharpOutputRows = kUnsharpRowsPerThread * kUnsharpBlockHeight;

    struct FiveTapUnsharpInput {
        const float* source = nullptr;
        float* output = nullptr;
        const float* kernel = nullptr;
        int width = 0;
        int height = 0;
        float amount = 0.0f;
    };

    __global__ void optics_unsharp_five_tap_kernel(FiveTapUnsharpInput input, JuicerCuda::FirstRow firstRow) {
        constexpr int radius = kUnsharpFiveTapRadius;
        constexpr int tapCount = 2 * radius + 1;
        constexpr int tileHeight = kUnsharpOutputRows + 2 * radius;
        constexpr int lanesPerRow = kUnsharpBlockWidth / 2;
        constexpr int rowStride = kUnsharpBlockHeight * 2;
        constexpr int rowsPerLane = kUnsharpOutputRows / rowStride;
        __shared__ float2 horizontal[tileHeight][lanesPerRow];

        // Each half warp owns one row of adjacent pixel pairs.
        const int lane = static_cast<int>(threadIdx.x) % lanesPerRow;
        const int localY = 2 * static_cast<int>(threadIdx.y) + static_cast<int>(threadIdx.x) / lanesPerRow;
        const auto left = static_cast<std::int64_t>(blockIdx.x) * kUnsharpBlockWidth;
        const auto top = static_cast<std::int64_t>(firstRow.value) + static_cast<std::int64_t>(blockIdx.y) * kUnsharpOutputRows;
        const auto x = left + std::int64_t{2} * lane;
        float weights[tapCount];
#pragma unroll
        for (int tap = 0; tap < tapCount; ++tap) {
            weights[tap] = input.kernel[tap];
        }

        const auto column = [width = input.width](std::int64_t index) {
            return index >= 0 && index < width ? static_cast<int>(index) : reflect_index_half_sample_wide_device(index, width);
        };
        const int firstX = column(x);
        const int secondX = column(x + 1);
        const auto haloX = lane == 0 ? x - radius : x + radius;
        const int haloRow = localY < radius ? localY : kUnsharpOutputRows + localY;
        float2 centers[rowsPerLane];
#pragma unroll
        for (int row = 0; row <= rowsPerLane; ++row) {
            // Only the first two full warps handle the four extra rows.
            const bool extra = row == rowsPerLane;
            if (extra && localY >= 2 * radius) {
                break;
            }
            const int tileY = extra ? haloRow : radius + localY + row * rowStride;
            const auto y = top + tileY - radius;
            const int sourceY = y >= 0 && y < input.height ? static_cast<int>(y) : reflect_index_half_sample_wide_device(y, input.height);
            const auto* source = input.source + static_cast<std::size_t>(sourceY) * input.width;
            const float2 center = make_float2(source[firstX], source[secondX]);
            if (!extra) {
                centers[row] = center;
            }

            constexpr unsigned mask = 0xffffffffU;
            float2 before = make_float2(__shfl_up_sync(mask, center.x, 1, lanesPerRow), __shfl_up_sync(mask, center.y, 1, lanesPerRow));
            float2 after = make_float2(__shfl_down_sync(mask, center.x, 1, lanesPerRow), __shfl_down_sync(mask, center.y, 1, lanesPerRow));
            if (lane == 0 || lane == lanesPerRow - 1) {
                const auto outside = make_float2(source[column(haloX)], source[column(haloX + 1)]);
                if (lane == 0) {
                    before = outside;
                } else {
                    after = outside;
                }
            }

            // Reuse the four common samples without changing either FMA chain.
            const double samples[tapCount + 1] = {before.x, before.y, center.x, center.y, after.x, after.y};
            double first = 0.0;
            double second = 0.0;
#pragma unroll
            for (int tap = 0; tap < tapCount; ++tap) {
                first = __fma_rn(samples[tap], static_cast<double>(weights[tap]), first);
                second = __fma_rn(samples[tap + 1], static_cast<double>(weights[tap]), second);
            }
            horizontal[tileY][lane] = make_float2(
                (isfinite(first) && !isnan(first)) ? static_cast<float>(first) : 0.0f,
                (isfinite(second) && !isnan(second)) ? static_cast<float>(second) : 0.0f);
        }
        __syncthreads();

#pragma unroll
        for (int row = 0; row < rowsPerLane; ++row) {
            const int tileY = localY + row * rowStride;
            const auto y = top + tileY;
#pragma unroll
            for (int offset = 0; offset < 2; ++offset) {
                if (x + offset >= input.width || y >= input.height) {
                    continue;
                }
                float acc = 0.0f;
#pragma unroll
                for (int tap = 0; tap < tapCount; ++tap) {
                    const auto values = horizontal[tileY + tap][lane];
                    acc = __fmaf_rn(offset == 0 ? values.x : values.y, weights[tap], acc);
                }
                const auto idx = static_cast<std::size_t>(y) * input.width + static_cast<std::size_t>(x + offset);
                const float source = offset == 0 ? centers[row].x : centers[row].y;

                // For finite results, the five FP32 FMAs differ from the FP64 sum rounded to FP32 by less than 2^106.
                // Allow for that error and the sharpening gain before narrowing the blur and the output.
                constexpr float blurErrorBound = 0x1p106f;
                const float magnitude = fmaxf(blurErrorBound, fmaxf(fabsf(acc), fabsf(source)));
                double sum = static_cast<double>(acc);
                if (__fmaf_rn(magnitude, input.amount, magnitude) >= 0x1p126f) {
                    sum = 0.0;
#pragma unroll
                    for (int tap = 0; tap < tapCount; ++tap) {
                        const auto values = horizontal[tileY + tap][lane];
                        sum = __fma_rn(static_cast<double>(offset == 0 ? values.x : values.y), static_cast<double>(weights[tap]), sum);
                    }
                }
                input.output[idx] = unsharp_value(source, sum, input.amount);
            }
        }
    }

    __global__ void optics_unsharp_vertical_combine_kernel(VerticalUnsharpInput input) {
        float* inOut = input.output;
        const float* JUICER_RESTRICT in = input.horizontalBlur;
        const int width = input.width;
        const int height = input.height;
        const float* JUICER_RESTRICT k = input.kernel;
        const int radius = input.radius;
        if (!inOut || !in || !k || radius <= 0 || width <= 0 || height <= 0) {
            return;
        }

        const std::size_t radiusCount = static_cast<std::size_t>(radius);
        const std::size_t kLen = 2U * radiusCount + 1U;
        const std::size_t tileW = static_cast<std::size_t>(blockDim.x);
        const std::size_t tileH = static_cast<std::size_t>(blockDim.y) + 2U * radiusCount;

        extern __shared__ float unsharpShared[];
        float* sWeights = unsharpShared;
        float* sTile = unsharpShared + kLen;

        const std::size_t tid = static_cast<std::size_t>(threadIdx.y) * static_cast<std::size_t>(blockDim.x) + static_cast<std::size_t>(threadIdx.x);
        const std::size_t tcount = static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(blockDim.y);
        const std::size_t xLocal = static_cast<std::size_t>(threadIdx.x);

        for (std::size_t i = tid; i < kLen; i += tcount) {
            sWeights[i] = k[i];
        }
        __syncthreads();

        const std::size_t widthCount = static_cast<std::size_t>(width);
        const std::size_t heightCount = static_cast<std::size_t>(height);
        const std::size_t blockYStep = static_cast<std::size_t>(blockDim.y) * static_cast<std::size_t>(gridDim.y);
        const std::size_t blockXStep = static_cast<std::size_t>(blockDim.x) * static_cast<std::size_t>(gridDim.x);
        for (std::size_t blockY = static_cast<std::size_t>(blockIdx.y) * static_cast<std::size_t>(blockDim.y); blockY < heightCount; blockY += blockYStep) {
            for (std::size_t blockX = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x); blockX < widthCount; blockX += blockXStep) {
                const std::size_t x = blockX + static_cast<std::size_t>(threadIdx.x);
                const std::size_t y = blockY + static_cast<std::size_t>(threadIdx.y);
                const bool inBounds = (x < widthCount && y < heightCount);
                const std::size_t xLoad = blockX + xLocal;
                if (xLoad < widthCount) {
                    for (std::size_t i = static_cast<std::size_t>(threadIdx.y); i < tileH; i += static_cast<std::size_t>(blockDim.y)) {
                        const std::int64_t yLoad = static_cast<std::int64_t>(blockY) + static_cast<std::int64_t>(i) - static_cast<std::int64_t>(radius);
                        const int yy = reflect_index_half_sample_wide_device(yLoad, height);
                        sTile[i * tileW + xLocal] =
                            in[static_cast<std::size_t>(yy) * widthCount + xLoad];
                    }
                }

                __syncthreads();

                if (inBounds) {
                    double acc = 0.0;
                    for (std::size_t kernelOffset = 0; kernelOffset < kLen; ++kernelOffset) {
                        const std::size_t tileY = static_cast<std::size_t>(threadIdx.y) + kernelOffset;
                        const float v = sTile[tileY * tileW + xLocal];
                        const float w = sWeights[kernelOffset];
                        acc += static_cast<double>(v) * static_cast<double>(w);
                    }
                    const std::size_t idx = y * widthCount + x;
                    inOut[idx] = unsharp_value(inOut[idx], acc, input.amount);
                }

                __syncthreads();
            }
        }
    }

    __device__ __forceinline__ int clamp_index_device(std::int64_t idx, int maxIndex) {
        if (idx < 0) {
            return 0;
        }
        if (idx > maxIndex) {
            return maxIndex;
        }
        return static_cast<int>(idx);
    }

    struct MitchellPlaneSample {
        const float* plane = nullptr;
        int width = 0;
        int height = 0;
        float x = 0.0f;
        float y = 0.0f;
    };

    __device__ __forceinline__ float sample_plane_mitchell_device(MitchellPlaneSample sample) {
        const float* JUICER_RESTRICT plane = sample.plane;
        const int width = sample.width;
        const int height = sample.height;
        float x = sample.x;
        float y = sample.y;
        if (!plane || width <= 0 || height <= 0) {
            return 0.0f;
        }

        const float maxX = static_cast<float>(width - 1);
        const float maxY = static_cast<float>(height - 1);
        x = fminf(fmaxf(x, 0.0f), maxX);
        y = fminf(fmaxf(y, 0.0f), maxY);

        const auto ix = static_cast<std::int64_t>(floorf(x));
        const auto iy = static_cast<std::int64_t>(floorf(y));
        const float tx = x - static_cast<float>(ix);
        const float ty = y - static_cast<float>(iy);

        float wx[4];
        float wy[4];
        wx[0] = mitchell_weight_device(tx + 1.0f);
        wx[1] = mitchell_weight_device(tx);
        wx[2] = mitchell_weight_device(tx - 1.0f);
        wx[3] = mitchell_weight_device(tx - 2.0f);
        wy[0] = mitchell_weight_device(ty + 1.0f);
        wy[1] = mitchell_weight_device(ty);
        wy[2] = mitchell_weight_device(ty - 1.0f);
        wy[3] = mitchell_weight_device(ty - 2.0f);

        const int maxXi = width - 1;
        const int maxYi = height - 1;
        double acc = 0.0;
        for (int j = 0; j < 4; ++j) {
            const int sy = clamp_index_device(iy + j - 1, maxYi);
            const double wyj = wy[j];
            const std::size_t row = static_cast<std::size_t>(sy) * static_cast<std::size_t>(width);
            for (int i = 0; i < 4; ++i) {
                const int sx = clamp_index_device(ix + i - 1, maxXi);
                acc += wyj * wx[i] * static_cast<double>(plane[row + static_cast<std::size_t>(sx)]);
            }
        }
        return static_cast<float>(acc);
    }

    __global__ void focused_scan_output_encode_kernel(
        const void* source,
        std::size_t sourceRowBytes,
        void* destination,
        std::size_t destinationRowBytes, // NOLINT(bugprone-easily-swappable-parameters) The destination buffer's byte stride precedes the render extent.
        int width,
        int height, // NOLINT(bugprone-easily-swappable-parameters) The render height precedes the source pixel's component count.
        int nComponents,
        JuicerCuda::OutputEncodingPayload encoding,
        const float* rgbR,
        const float* rgbG,
        const float* rgbB,
        int gateOffsetX,
        int gateOffsetY,
        JuicerCuda::GateWeavePayload weave,
        const float* gateTransmittance,
        int gateTransmittanceWidth,
        int gateTransmittanceHeight,
        JuicerCuda::FirstRow firstRow) {
        if (!source || !destination || !rgbR || !rgbG || !rgbB ||
            sourceRowBytes == 0 || destinationRowBytes == 0) {
            return;
        }
        const int nC = nComponents;
        if (!(nC == 3 || nC == 4)) {
            return;
        }
        const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
        const auto y = firstRow.value + static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
        if (x >= static_cast<unsigned int>(width) ||
            y >= static_cast<unsigned int>(height)) {
            return;
        }
        const std::size_t idx = static_cast<std::size_t>(y) *
                                    static_cast<std::size_t>(width) +
                                static_cast<std::size_t>(x);
        double rgbOut[3]{};
        if (weave.active != 0) {
            const float centerX = 0.5f * static_cast<float>(width - 1);
            const float centerY = 0.5f * static_cast<float>(height - 1);
            const float offsetX = static_cast<float>(x) - centerX;
            const float offsetY = static_cast<float>(y) - centerY;
            const float sourceX = weave.cosRot * offsetX -
                                  weave.sinRot * offsetY +
                                  centerX + weave.dxPx;
            const float sourceY = weave.sinRot * offsetX +
                                  weave.cosRot * offsetY +
                                  centerY + weave.dyPx;
            MitchellPlaneSample planeSample{};
            planeSample.width = width;
            planeSample.height = height;
            planeSample.x = sourceX;
            planeSample.y = sourceY;
            planeSample.plane = rgbR;
            rgbOut[0] = sample_plane_mitchell_device(planeSample);
            planeSample.plane = rgbG;
            rgbOut[1] = sample_plane_mitchell_device(planeSample);
            planeSample.plane = rgbB;
            rgbOut[2] = sample_plane_mitchell_device(planeSample);
        } else {
            rgbOut[0] = static_cast<double>(rgbR[idx]);
            rgbOut[1] = static_cast<double>(rgbG[idx]);
            rgbOut[2] = static_cast<double>(rgbB[idx]);
        }
        if (gateTransmittance && gateTransmittanceWidth > 0 && gateTransmittanceHeight > 0) {
            GateTransmittanceSample maskSample{};
            maskSample.mask = gateTransmittance;
            maskSample.x = {gateOffsetX + static_cast<std::int64_t>(x), gateTransmittanceWidth};
            maskSample.y = {gateOffsetY + static_cast<std::int64_t>(y), gateTransmittanceHeight};
            const double transmittance = static_cast<double>(sample_gate_transmittance_device(maskSample));
            rgbOut[0] *= transmittance;
            rgbOut[1] *= transmittance;
            rgbOut[2] *= transmittance;
        }

        apply_output_encoding_device(encoding, rgbOut);

        const std::size_t pixelBytes = static_cast<std::size_t>(nC) * sizeof(float);
        char* dstRow =
            reinterpret_cast<char*>(destination) + static_cast<std::size_t>(y) * destinationRowBytes;
        float* dstPix =
            reinterpret_cast<float*>(dstRow + static_cast<std::size_t>(x) * pixelBytes);
        dstPix[0] = static_cast<float>(rgbOut[0]);
        dstPix[1] = static_cast<float>(rgbOut[1]);
        dstPix[2] = static_cast<float>(rgbOut[2]);
        if (nC == 4) {
            const char* srcRow =
                reinterpret_cast<const char*>(source) +
                static_cast<std::size_t>(y) * sourceRowBytes;
            const float* srcPix =
                reinterpret_cast<const float*>(srcRow + static_cast<std::size_t>(x) * pixelBytes);
            dstPix[3] = srcPix[3];
        }
    }

} // namespace

extern "C" cudaError_t juicer_cuda_focused_scanner_post_output(
    const JuicerCuda::FilmScanRunParams* hParams,
    JuicerCuda::FocusedRgbPlanes rgb,
    float* dTmp,
    const float* dLensBlurKernel,
    int lensBlurRadius,
    const float* dUnsharpKernel,
    int unsharpRadius,
    float unsharpAmount,
    const JuicerCuda::FilmDefectsPayload* gateDefects,
    const JuicerCuda::GateWeavePayload* weave,
    const float* gateTransmittance,
    int gateTransmittanceWidth,
    int gateTransmittanceHeight,
    void* cudaStreamOpaque) {
    if (!hParams || !hParams->src || !hParams->dst || !rgb.r || !rgb.g || !rgb.b) {
        return cudaErrorInvalidValue;
    }
    const auto& params = *hParams;
    if (params.width <= 0 || params.height <= 0) {
        return cudaSuccess;
    }
    if (!(params.nComponents == 3 || params.nComponents == 4) ||
        params.srcRowBytes == 0 || params.dstRowBytes == 0) {
        return cudaErrorInvalidValue;
    }
    if ((gateTransmittance != nullptr) !=
            (gateTransmittanceWidth > 0 && gateTransmittanceHeight > 0) ||
        (gateTransmittance && !gateDefects)) {
        return cudaErrorInvalidValue;
    }
    cudaStream_t stream =
        cudaStreamOpaque ? reinterpret_cast<cudaStream_t>(cudaStreamOpaque) : nullptr;
    dim3 threads(kUnsharpBlockWidth, kUnsharpBlockHeight);
    dim3 blocks(
        JuicerCuda::block_count(params.width, threads.x),
        JuicerCuda::block_count(params.height, threads.y));

    auto blurPlane = [&](float* plane, const float* kernel, int radius) {
        return JuicerCuda::blur_plane_in_place(
            {plane, dTmp, params.width, params.height, kernel, radius},
            {blocks, threads, stream});
    };
    if (lensBlurRadius > 0 && dLensBlurKernel && !dTmp) {
        return cudaErrorInvalidValue;
    }
    if (unsharpRadius > 0 && dUnsharpKernel &&
        std::isfinite(static_cast<double>(unsharpAmount)) &&
        unsharpAmount > 0.0f &&
        !dTmp) {
        return cudaErrorInvalidValue;
    }

    cudaError_t error = cudaSuccess;
    const bool doLensBlur = lensBlurRadius > 0 && dLensBlurKernel;
    if (doLensBlur) {
        error = blurPlane(rgb.r, dLensBlurKernel, lensBlurRadius);
        if (error != cudaSuccess) {
            return error;
        }
        error = blurPlane(rgb.g, dLensBlurKernel, lensBlurRadius);
        if (error != cudaSuccess) {
            return error;
        }
        error = blurPlane(rgb.b, dLensBlurKernel, lensBlurRadius);
        if (error != cudaSuccess) {
            return error;
        }
    }

    const bool doUnsharp =
        unsharpRadius > 0 && dUnsharpKernel &&
        std::isfinite(static_cast<double>(unsharpAmount)) &&
        unsharpAmount > 0.0f;
    if (doUnsharp && unsharpRadius == kUnsharpFiveTapRadius) {
        const dim3 unsharpBlocks(blocks.x, JuicerCuda::block_count(params.height, kUnsharpOutputRows));
        // Scratch and RGB occupy four disjoint planes. The stream orders each
        // source plane's last read before the next channel overwrites it.
        const float* sources[] = {rgb.r, rgb.g, rgb.b};
        const JuicerCuda::FocusedRgbPlanes sharpened{dTmp, rgb.r, rgb.g};
        float* destinations[] = {sharpened.r, sharpened.g, sharpened.b};
        for (int channel = 0; channel < 3; ++channel) {
            error = JuicerCuda::launch_rows({unsharpBlocks, threads, 0, stream}, kUnsharpOutputRows, optics_unsharp_five_tap_kernel, FiveTapUnsharpInput{sources[channel], destinations[channel], dUnsharpKernel, params.width, params.height, unsharpAmount});
            if (error != cudaSuccess) {
                return error;
            }
        }
        rgb = sharpened;
    } else if (doUnsharp) {
        auto unsharpPlaneInPlace = [&](float* plane) {
            const int kernelLength = 2 * unsharpRadius + 1;
            const size_t verticalShared =
                (static_cast<size_t>(kernelLength) +
                 static_cast<size_t>(threads.x) *
                     static_cast<size_t>(threads.y + 2 * unsharpRadius)) *
                sizeof(float);
            const auto localError = JuicerCuda::launch_horizontal_blur(
                {plane, dTmp, params.width, params.height, dUnsharpKernel, unsharpRadius},
                {blocks, threads, stream},
                JuicerCuda::BlurPrecision::Double);
            if (localError != cudaSuccess) {
                return localError;
            }
            VerticalUnsharpInput unsharpInput{};
            unsharpInput.output = plane;
            unsharpInput.horizontalBlur = dTmp;
            unsharpInput.width = params.width;
            unsharpInput.height = params.height;
            unsharpInput.kernel = dUnsharpKernel;
            unsharpInput.radius = unsharpRadius;
            unsharpInput.amount = unsharpAmount;
#if defined(JUICER_TALL_FRAME_TESTS)
            JuicerTest::observe_output({plane, static_cast<std::size_t>(params.width), params.width, params.height, false});
#endif
            return JuicerCuda::launch_strided({blocks, threads, verticalShared, stream}, optics_unsharp_vertical_combine_kernel, unsharpInput);
        };
        error = unsharpPlaneInPlace(rgb.r);
        if (error != cudaSuccess) {
            return error;
        }
        error = unsharpPlaneInPlace(rgb.g);
        if (error != cudaSuccess) {
            return error;
        }
        error = unsharpPlaneInPlace(rgb.b);
        if (error != cudaSuccess) {
            return error;
        }
    }
    return JuicerCuda::launch_rows({blocks, threads, 0, stream}, threads.y, focused_scan_output_encode_kernel, params.src, params.srcRowBytes, params.dst, params.dstRowBytes, params.width, params.height, params.nComponents, params.scanStage.scanColor.encoding, rgb.r, rgb.g, rgb.b, gateDefects ? gateDefects->roiOffsetX : 0, gateDefects ? gateDefects->roiOffsetY : 0, weave ? *weave : JuicerCuda::GateWeavePayload{}, gateTransmittance, gateTransmittanceWidth, gateTransmittanceHeight);
}

#if defined(JUICER_TALL_FRAME_TESTS)
namespace JuicerTest {
    namespace {
        __global__ void gate_probe_kernel(GateProbe* probes, int count) {
            const int i = static_cast<int>(blockDim.x * blockIdx.x + threadIdx.x);
            if (i < count) {
                auto& probe = probes[i];
                const auto x = gate_axis({probe.pixel.x, probe.extent.x});
                const auto y = gate_axis({probe.pixel.y, probe.extent.y});
                probe.taps = {x.lower, x.upper, y.lower, y.upper};
                probe.fraction = {x.fraction, y.fraction};
            }
        }
    } // namespace

    cudaError_t gate_taps(GateProbe* probes, int count) {
        gate_probe_kernel<<<JuicerCuda::block_count(count, 64), 64>>>(probes, count);
        return cudaGetLastError();
    }
} // namespace JuicerTest
#endif
