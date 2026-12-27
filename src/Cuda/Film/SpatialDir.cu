#include "Cuda/Film/FilmLaunchers.h"
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "Cuda/JuicerCudaDeviceHelpers.cuh"
#include "Cuda/JuicerCudaPayloads.h"

#include "Cuda/Film/CameraFilmLinear.h"

#if defined(JUICER_TEST_SEAMS)
#include "dir_layout_observation.h"
#endif

namespace {

    using JuicerCuda::valid_camera_film_linear_planes;

    __device__ __forceinline__ int spatial_dir_reflect_index_device(int index, int size) {
        if (size <= 1) {
            return 0;
        }
        const int period = 2 * size;
        index %= period;
        if (index < 0) {
            index += period;
        }
        return index >= size ? period - 1 - index : index;
    }

    struct DirRawCorrectionOutputs {
        float* correctionY = nullptr;
        float* correctionM = nullptr;
        float* correctionC = nullptr;
        float* logRawB = nullptr;
        float* logRawG = nullptr;
        float* logRawR = nullptr;
    };

    __device__ __forceinline__ bool camera_film_linear_planes_active_device(
        const JuicerCuda::CameraFilmLinearExposurePlanes& planes) {
        return planes.redSensitive &&
               planes.greenSensitive &&
               planes.blueSensitive;
    }

    __device__ __forceinline__ void load_camera_film_linear_bgr_device(
        const JuicerCuda::CameraFilmLinearExposurePlanes& planes,
        int x,
        int y,
        float filmRawBgr[3]) {
        const std::size_t offset =
            static_cast<std::size_t>(y) * planes.rowStrideFloats +
            static_cast<std::size_t>(x);
        filmRawBgr[0] = ldg_f(planes.blueSensitive + offset);
        filmRawBgr[1] = ldg_f(planes.greenSensitive + offset);
        filmRawBgr[2] = ldg_f(planes.redSensitive + offset);
    }

    template <typename Params>
    __global__ void dir_raw_correction_source_build_kernel(
        Params params,
        DirRawCorrectionOutputs outputs,
        JuicerCuda::CameraFilmLinearExposurePlanes cameraFilmLinear) {
        const bool useCameraFilmLinear =
            camera_film_linear_planes_active_device(cameraFilmLinear);
        if (!useCameraFilmLinear &&
            (!params.src || params.srcRowBytes == 0)) {
            return;
        }
        if (!outputs.correctionY || !outputs.correctionM || !outputs.correctionC) {
            return;
        }
        const bool cacheLogRaw = outputs.logRawB || outputs.logRawG || outputs.logRawR;

        const int nC = params.nComponents;
        if (!(nC == 3 || nC == 4)) {
            return;
        }

        const std::size_t pixelBytes = static_cast<std::size_t>(nC) * sizeof(float);
        const int yStart =
            static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) +
            static_cast<int>(threadIdx.y);
        const int yStep = static_cast<int>(blockDim.y) * static_cast<int>(gridDim.y);
        const int xStart =
            static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
            static_cast<int>(threadIdx.x);
        const int xStep = static_cast<int>(blockDim.x) * static_cast<int>(gridDim.x);
        for (int y = yStart; y < params.height; y += yStep) {
            for (int x = xStart; x < params.width; x += xStep) {
                const float* srcPix = nullptr;
                if (!useCameraFilmLinear) {
                    const char* srcRow =
                        reinterpret_cast<const char*>(params.src) +
                        static_cast<std::size_t>(y) * params.srcRowBytes;
                    srcPix = reinterpret_cast<const float*>(
                        srcRow + static_cast<std::size_t>(x) * pixelBytes);
                }

                float logE_raw[3] = {0.0f, 0.0f, 0.0f};
                float logE_sanitized[3] = {0.0f, 0.0f, 0.0f};
                float layerPre[3] = {0.0f, 0.0f, 0.0f};
                FilmDevelopIntermediatesDevice intermediates{};
                intermediates.logERaw = logE_raw;
                intermediates.logESanitized = logE_sanitized;
                intermediates.layerPre = layerPre;
                if (useCameraFilmLinear) {
                    float filmRawBgr[3] = {0.0f, 0.0f, 0.0f};
                    load_camera_film_linear_bgr_device(
                        cameraFilmLinear,
                        x,
                        y,
                        filmRawBgr);
                    compute_logE_from_camera_film_linear_exposure_device(
                        params,
                        filmRawBgr,
                        intermediates);
                } else {
                    const float rgbIn[3] = {
                        srcPix[0],
                        srcPix[1],
                        srcPix[2]};
                    compute_logE_and_layer_pre_device(
                        params,
                        rgbIn,
                        intermediates);
                }

                const float D_cmy[3] = {layerPre[2], layerPre[1], layerPre[0]};
                const float layerDensities[3] = {D_cmy[2], D_cmy[1], D_cmy[0]};

                float outCorr[3] = {0.0f, 0.0f, 0.0f};
                const unsigned int failures = compute_dir_corrections_device(
                    params.filmDevelop.dir,
                    layerDensities,
                    outCorr);
                signal_dir_failure_device(params.scanStage.scanErrorFlag, failures);

                const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(params.width) + static_cast<size_t>(x);
                outputs.correctionY[idx] = outCorr[0];
                outputs.correctionM[idx] = outCorr[1];
                outputs.correctionC[idx] = outCorr[2];
                if (cacheLogRaw) {
                    if (outputs.logRawB) {
                        outputs.logRawB[idx] = logE_raw[0];
                    }
                    if (outputs.logRawG) {
                        outputs.logRawG[idx] = logE_raw[1];
                    }
                    if (outputs.logRawR) {
                        outputs.logRawR[idx] = logE_raw[2];
                    }
                }
            }
        }
    }

    template <typename Params>
    __global__ void dir_raw_correction_channel_source_build_kernel(
        Params params,
        int correctionChannel,
        float* rawCorrection,
        JuicerCuda::CameraFilmLinearExposurePlanes cameraFilmLinear) {
        const bool useCameraFilmLinear =
            camera_film_linear_planes_active_device(cameraFilmLinear);
        if ((!useCameraFilmLinear &&
             (!params.src || params.srcRowBytes == 0)) ||
            !rawCorrection) {
            return;
        }
        if (correctionChannel < 0 || correctionChannel >= 3) {
            return;
        }

        const int nC = params.nComponents;
        if (!(nC == 3 || nC == 4)) {
            return;
        }

        const std::size_t pixelBytes = static_cast<std::size_t>(nC) * sizeof(float);
        const int yStart =
            static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) +
            static_cast<int>(threadIdx.y);
        const int yStep = static_cast<int>(blockDim.y) * static_cast<int>(gridDim.y);
        const int xStart =
            static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
            static_cast<int>(threadIdx.x);
        const int xStep = static_cast<int>(blockDim.x) * static_cast<int>(gridDim.x);
        for (int y = yStart; y < params.height; y += yStep) {
            for (int x = xStart; x < params.width; x += xStep) {
                const float* srcPix = nullptr;
                if (!useCameraFilmLinear) {
                    const char* srcRow =
                        reinterpret_cast<const char*>(params.src) +
                        static_cast<std::size_t>(y) * params.srcRowBytes;
                    srcPix = reinterpret_cast<const float*>(
                        srcRow + static_cast<std::size_t>(x) * pixelBytes);
                }

                float logE_raw[3] = {0.0f, 0.0f, 0.0f};
                float logE_sanitized[3] = {0.0f, 0.0f, 0.0f};
                float layerPre[3] = {0.0f, 0.0f, 0.0f};
                FilmDevelopIntermediatesDevice intermediates{};
                intermediates.logERaw = logE_raw;
                intermediates.logESanitized = logE_sanitized;
                intermediates.layerPre = layerPre;
                if (useCameraFilmLinear) {
                    float filmRawBgr[3] = {0.0f, 0.0f, 0.0f};
                    load_camera_film_linear_bgr_device(
                        cameraFilmLinear,
                        x,
                        y,
                        filmRawBgr);
                    compute_logE_from_camera_film_linear_exposure_device(
                        params,
                        filmRawBgr,
                        intermediates);
                } else {
                    const float rgbIn[3] = {
                        srcPix[0],
                        srcPix[1],
                        srcPix[2]};
                    compute_logE_and_layer_pre_device(
                        params,
                        rgbIn,
                        intermediates);
                }

                const float D_cmy[3] = {layerPre[2], layerPre[1], layerPre[0]};
                const float layerDensities[3] = {D_cmy[2], D_cmy[1], D_cmy[0]};

                float outCorr[3] = {0.0f, 0.0f, 0.0f};
                const unsigned int failures = compute_dir_corrections_device(
                    params.filmDevelop.dir,
                    layerDensities,
                    outCorr);
                signal_dir_failure_device(params.scanStage.scanErrorFlag, failures);

                const size_t idx =
                    static_cast<size_t>(y) * static_cast<size_t>(params.width) +
                    static_cast<size_t>(x);
                rawCorrection[idx] = outCorr[correctionChannel];
            }
        }
    }

    template <typename Params>
    __global__ void dir_cached_log_raw_build_kernel(
        Params params,
        float* logRawB,
        float* logRawG,
        float* logRawR,
        JuicerCuda::CameraFilmLinearExposurePlanes cameraFilmLinear) {
        const bool useCameraFilmLinear =
            camera_film_linear_planes_active_device(cameraFilmLinear);
        if ((!useCameraFilmLinear &&
             (!params.src || params.srcRowBytes == 0)) ||
            !logRawB || !logRawG || !logRawR) {
            return;
        }

        const int nC = params.nComponents;
        if (!(nC == 3 || nC == 4)) {
            return;
        }

        const std::size_t pixelBytes = static_cast<std::size_t>(nC) * sizeof(float);
        const int yStart =
            static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) +
            static_cast<int>(threadIdx.y);
        const int yStep = static_cast<int>(blockDim.y) * static_cast<int>(gridDim.y);
        const int xStart =
            static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
            static_cast<int>(threadIdx.x);
        const int xStep = static_cast<int>(blockDim.x) * static_cast<int>(gridDim.x);
        for (int y = yStart; y < params.height; y += yStep) {
            for (int x = xStart; x < params.width; x += xStep) {
                const float* srcPix = nullptr;
                if (!useCameraFilmLinear) {
                    const char* srcRow =
                        reinterpret_cast<const char*>(params.src) +
                        static_cast<std::size_t>(y) * params.srcRowBytes;
                    srcPix = reinterpret_cast<const float*>(
                        srcRow + static_cast<std::size_t>(x) * pixelBytes);
                }

                float logE_raw[3] = {0.0f, 0.0f, 0.0f};
                float logE_sanitized[3] = {0.0f, 0.0f, 0.0f};
                float layerPre[3] = {0.0f, 0.0f, 0.0f};
                FilmDevelopIntermediatesDevice intermediates{};
                intermediates.logERaw = logE_raw;
                intermediates.logESanitized = logE_sanitized;
                intermediates.layerPre = layerPre;
                if (useCameraFilmLinear) {
                    float filmRawBgr[3] = {0.0f, 0.0f, 0.0f};
                    load_camera_film_linear_bgr_device(
                        cameraFilmLinear,
                        x,
                        y,
                        filmRawBgr);
                    compute_logE_from_camera_film_linear_exposure_device(
                        params,
                        filmRawBgr,
                        intermediates);
                } else {
                    const float rgbIn[3] = {
                        srcPix[0],
                        srcPix[1],
                        srcPix[2]};
                    compute_logE_and_layer_pre_device(
                        params,
                        rgbIn,
                        intermediates);
                }

                const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(params.width) + static_cast<size_t>(x);
                logRawB[idx] = logE_raw[0];
                logRawG[idx] = logE_raw[1];
                logRawR[idx] = logE_raw[2];
            }
        }
    }

    __global__ void spatial_dir_blur_horizontal_reflect_kernel(
        const float* JUICER_RESTRICT in,
        float* out,
        int width,
        int height,
        const float* JUICER_RESTRICT kernel,
        int radius) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
        if (x >= width || y >= height || !in || !out || !kernel || radius <= 0) {
            return;
        }
        double sum = 0.0;
        for (int offset = -radius; offset <= radius; ++offset) {
            const int sx = spatial_dir_reflect_index_device(x + offset, width);
            sum += static_cast<double>(
                       in[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(sx)]) *
                   static_cast<double>(kernel[offset + radius]);
        }
        out[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)] =
            isfinite(sum) ? static_cast<float>(sum) : 0.0f;
    }

    __global__ void spatial_dir_blur_vertical_reflect_accumulate_kernel(
        const float* JUICER_RESTRICT in,
        float* inOut,
        int width,
        int height,
        const float* JUICER_RESTRICT kernel,
        int radius, // NOLINT(bugprone-easily-swappable-parameters) Filter radius, then this component's weight, then overwrite or add.
        float weight,
        int initialize) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
        if (x >= width || y >= height || !in || !inOut || !kernel || radius <= 0) {
            return;
        }
        double sum = 0.0;
        for (int offset = -radius; offset <= radius; ++offset) {
            const int sy = spatial_dir_reflect_index_device(y + offset, height);
            sum += static_cast<double>(
                       in[static_cast<size_t>(sy) * static_cast<size_t>(width) + static_cast<size_t>(x)]) *
                   static_cast<double>(kernel[offset + radius]);
        }
        const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
        const float blurred = isfinite(sum) ? static_cast<float>(sum) : 0.0f;
        const float weighted = blurred * weight;
        inOut[idx] = initialize ? weighted : inOut[idx] + weighted;
    }

    enum class SpatialDirAccumulationMode : std::uint8_t {
        Initialize,
        Accumulate
    };

    __global__ void spatial_dir_identity_accumulate_kernel(
        const float* source,
        float weight,
        float* destination,
        std::size_t count,
        SpatialDirAccumulationMode mode) {
        const std::size_t index =
            static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (index >= count) {
            return;
        }
        const float weighted = source[index] * weight;
        destination[index] = mode == SpatialDirAccumulationMode::Initialize
                                 ? weighted
                                 : destination[index] + weighted;
    }

    __device__ __forceinline__ const float* spatial_dir_select_input_channel_device(
        const float* p0,
        const float* p1,
        const float* p2,
        int channel) {
        if (channel == 0) {
            return p0;
        }
        return channel == 1 ? p1 : p2;
    }

    __device__ __forceinline__ float* spatial_dir_select_output_channel_device(
        float* p0,
        float* p1,
        float* p2,
        int channel) {
        if (channel == 0) {
            return p0;
        }
        return channel == 1 ? p1 : p2;
    }

    // A full 4 × 2 tile occupies eight contiguous floats and fits in one 32-byte
    // sector when its start is sector aligned. Band offsets depend on width.
    // Right and bottom tiles pack only their valid columns and rows, so each
    // scratch plane still contains exactly width × height floats.
    // Both passes already carry scalar (x, y) coordinates and (width, height)
    // extents. Keep that fixed order so producer and consumer share the same index.
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    __device__ __forceinline__ std::size_t spatial_dir_channel_scratch_index(int x, int y, int width, int height) {
        const int tileX = x & ~3;
        const int tileY = y & ~1;
        const int tileWidth = min(4, width - tileX);
        const int tileHeight = min(2, height - tileY);
        return static_cast<std::size_t>(tileY) * width +
               static_cast<std::size_t>(tileX) * tileHeight +
               static_cast<std::size_t>((y - tileY) * tileWidth) + (x - tileX);
    }

    // Channel-fused YVV kernels intentionally group Y/M/C plane pointers and YVV coefficients.
    __global__ void spatial_dir_iir_horizontal_channels_kernel(
        const float* inputY,
        const float* inputM,
        const float* inputC,
        float* outputY,
        float* outputM,
        float* outputC,
        int width,
        int height,
        JuicerCuda::SpatialDirIirCoefficients coefficients,
        JuicerCuda::SpatialDirBoundarySpec boundary) {
        const int y = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int channel = static_cast<int>(blockIdx.y);
        if (y >= height || channel >= 3 || width <= 0) {
            return;
        }
        const float* input = spatial_dir_select_input_channel_device(inputY, inputM, inputC, channel);
        float* output = spatial_dir_select_output_channel_device(outputY, outputM, outputC, channel);
        if (!input || !output) {
            return;
        }
        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(width);
        const double anchor = static_cast<double>(input[row]);
        double state[3] = {anchor, anchor, anchor};
        for (int sample = 0; sample < boundary.initialWeightLength; ++sample) {
            const double delta =
                static_cast<double>(input[row + static_cast<std::size_t>(sample)]) - anchor;
#pragma unroll
            for (int history = 0; history < 3; ++history) {
                state[history] +=
                    boundary.initialWeights[history * boundary.initialWeightLength + sample] *
                    delta;
            }
        }
        for (int x = 0; x < width; ++x) {
            const size_t index = row + static_cast<size_t>(x);
            // Every eight logical columns, hint x + 16 in the input row when valid.
            if ((x & 7) == 0 && x < width - 16) {
                asm volatile("prefetch.global.L1 [%0];" : : "l"(input + index + 16));
            }
            const double value =
                coefficients.feedforward * static_cast<double>(input[index]) +
                coefficients.feedback[0] * state[0] +
                coefficients.feedback[1] * state[1] +
                coefficients.feedback[2] * state[2];
            output[spatial_dir_channel_scratch_index(x, y, width, height)] = static_cast<float>(value);
            state[2] = state[1];
            state[1] = state[0];
            state[0] = value;
        }
        const int terminalSize = boundary.terminalSize;
        double terminal[3] = {0.0, 0.0, 0.0};
        const double last = state[0];
        for (int terminalRow = 0; terminalRow < terminalSize; ++terminalRow) {
            double value = last;
            for (int terminalColumn = 0; terminalColumn < terminalSize; ++terminalColumn) {
                value += boundary.terminalMatrix[terminalRow * terminalSize + terminalColumn] *
                         (state[terminalSize - 1 - terminalColumn] - last);
            }
            terminal[terminalRow] = value;
            const int x = width - terminalSize + terminalRow;
            output[spatial_dir_channel_scratch_index(x, y, width, height)] = static_cast<float>(value);
        }
        for (int history = 0; history < terminalSize; ++history) {
            state[history] = terminal[history];
        }
        for (int x = width - terminalSize - 1; x >= 0; --x) {
            const size_t index = spatial_dir_channel_scratch_index(x, y, width, height);
            // Every four logical columns, hint x - 8 through the packed mapping,
            // which accounts for right and bottom tile compaction.
            if ((x & 3) == 0 && x >= 8) {
                const std::size_t ahead = spatial_dir_channel_scratch_index(x - 8, y, width, height);
                asm volatile("prefetch.global.L1 [%0];" : : "l"(output + ahead));
            }
            const double value =
                coefficients.feedforward * static_cast<double>(output[index]) +
                coefficients.feedback[0] * state[0] +
                coefficients.feedback[1] * state[1] +
                coefficients.feedback[2] * state[2];
            output[index] = static_cast<float>(value);
            state[2] = state[1];
            state[1] = state[0];
            state[0] = value;
        }
    }

    __global__ void spatial_dir_iir_vertical_accumulate_channels_kernel(
        const float* inputY,
        const float* inputM,
        const float* inputC,
        float* forwardTempY,
        float* forwardTempM,
        float* forwardTempC, // NOLINT(bugprone-easily-swappable-parameters) The final C recursion plane precedes the Y/M/C accumulation planes.
        float* inOutY,
        float* inOutM,
        float* inOutC,
        int width,
        int height,
        JuicerCuda::SpatialDirIirCoefficients coefficients,
        JuicerCuda::SpatialDirBoundarySpec boundary,
        float weight, // NOLINT(bugprone-easily-swappable-parameters) The component weight precedes the write-or-add flag.
        int initialize) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int channel = static_cast<int>(blockIdx.y);
        if (x >= width || channel >= 3 || height <= 0) {
            return;
        }
        const float* input = spatial_dir_select_input_channel_device(inputY, inputM, inputC, channel);
        float* forwardTemp = spatial_dir_select_output_channel_device(
            forwardTempY,
            forwardTempM,
            forwardTempC,
            channel);
        float* inOut = spatial_dir_select_output_channel_device(inOutY, inOutM, inOutC, channel);
        if (!input || !forwardTemp || !inOut) {
            return;
        }
        const size_t visualTop = spatial_dir_channel_scratch_index(x, height - 1, width, height);
        const double anchor = static_cast<double>(input[visualTop]);
        double state[3] = {anchor, anchor, anchor};
        for (int sample = 0; sample < boundary.initialWeightLength; ++sample) {
            const size_t index = spatial_dir_channel_scratch_index(x, height - 1 - sample, width, height);
            const double delta = static_cast<double>(input[index]) - anchor;
#pragma unroll
            for (int history = 0; history < 3; ++history) {
                state[history] +=
                    boundary.initialWeights[history * boundary.initialWeightLength + sample] *
                    delta;
            }
        }
        for (int visualY = 0; visualY < height; ++visualY) {
            const int y = height - 1 - visualY;
            const size_t index = spatial_dir_channel_scratch_index(x, y, width, height);
            const double value =
                coefficients.feedforward * static_cast<double>(input[index]) +
                coefficients.feedback[0] * state[0] +
                coefficients.feedback[1] * state[1] +
                coefficients.feedback[2] * state[2];
            forwardTemp[index] = static_cast<float>(value);
            state[2] = state[1];
            state[1] = state[0];
            state[0] = value;
        }
        const int terminalSize = boundary.terminalSize;
        double terminal[3] = {0.0, 0.0, 0.0};
        const double last = state[0];
        for (int terminalRow = 0; terminalRow < terminalSize; ++terminalRow) {
            double value = last;
            for (int terminalColumn = 0; terminalColumn < terminalSize; ++terminalColumn) {
                value += boundary.terminalMatrix[terminalRow * terminalSize + terminalColumn] *
                         (state[terminalSize - 1 - terminalColumn] - last);
            }
            terminal[terminalRow] = value;
            const int visualY = height - terminalSize + terminalRow;
            const int y = height - 1 - visualY;
            const size_t index = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
            const float weighted = static_cast<float>(value) * weight;
            inOut[index] = initialize ? weighted : inOut[index] + weighted;
        }
        for (int history = 0; history < terminalSize; ++history) {
            state[history] = terminal[history];
        }
        for (int visualY = height - terminalSize - 1; visualY >= 0; --visualY) {
            const int y = height - 1 - visualY;
            const size_t index = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
            const size_t scratch = spatial_dir_channel_scratch_index(x, y, width, height);
            const double value =
                coefficients.feedforward * static_cast<double>(forwardTemp[scratch]) +
                coefficients.feedback[0] * state[0] +
                coefficients.feedback[1] * state[1] +
                coefficients.feedback[2] * state[2];
            const float weighted = static_cast<float>(value) * weight;
            inOut[index] = initialize ? weighted : inOut[index] + weighted;
            state[2] = state[1];
            state[1] = state[0];
            state[0] = value;
        }
    }

    __global__ void spatial_dir_iir_horizontal_single_kernel(
        const float* input,
        float* output,
        int width,
        int height,
        JuicerCuda::SpatialDirIirCoefficients coefficients,
        JuicerCuda::SpatialDirBoundarySpec boundary) {
        const int y = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (y >= height || width <= 0 || !input || !output) {
            return;
        }
        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(width);
        const double anchor = static_cast<double>(input[row]);
        double state[3] = {anchor, anchor, anchor};
        for (int sample = 0; sample < boundary.initialWeightLength; ++sample) {
            const double delta =
                static_cast<double>(input[row + static_cast<std::size_t>(sample)]) - anchor;
#pragma unroll
            for (int history = 0; history < 3; ++history) {
                state[history] +=
                    boundary.initialWeights[history * boundary.initialWeightLength + sample] *
                    delta;
            }
        }
        for (int x = 0; x < width; ++x) {
            const size_t index = row + static_cast<size_t>(x);
            const double value =
                coefficients.feedforward * static_cast<double>(input[index]) +
                coefficients.feedback[0] * state[0] +
                coefficients.feedback[1] * state[1] +
                coefficients.feedback[2] * state[2];
            output[index] = static_cast<float>(value);
            state[2] = state[1];
            state[1] = state[0];
            state[0] = value;
        }
        const int terminalSize = boundary.terminalSize;
        double terminal[3] = {0.0, 0.0, 0.0};
        const double last = state[0];
        for (int terminalRow = 0; terminalRow < terminalSize; ++terminalRow) {
            double value = last;
            for (int terminalColumn = 0; terminalColumn < terminalSize; ++terminalColumn) {
                value += boundary.terminalMatrix[terminalRow * terminalSize + terminalColumn] *
                         (state[terminalSize - 1 - terminalColumn] - last);
            }
            terminal[terminalRow] = value;
            output[row + static_cast<std::size_t>(
                             width - terminalSize + terminalRow)] =
                static_cast<float>(value);
        }
        for (int history = 0; history < terminalSize; ++history) {
            state[history] = terminal[history];
        }
        for (int x = width - terminalSize - 1; x >= 0; --x) {
            const size_t index = row + static_cast<size_t>(x);
            const double value =
                coefficients.feedforward * static_cast<double>(output[index]) +
                coefficients.feedback[0] * state[0] +
                coefficients.feedback[1] * state[1] +
                coefficients.feedback[2] * state[2];
            output[index] = static_cast<float>(value);
            state[2] = state[1];
            state[1] = state[0];
            state[0] = value;
        }
    }

    __global__ void spatial_dir_iir_vertical_accumulate_single_kernel(
        const float* input,
        float* forwardTemp,
        float* inOut,
        int width,
        int height,
        JuicerCuda::SpatialDirIirCoefficients coefficients,
        JuicerCuda::SpatialDirBoundarySpec boundary,
        float weight, // NOLINT(bugprone-easily-swappable-parameters) The component weight precedes the write-or-add flag.
        int initialize) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (x >= width || height <= 0 || !input || !forwardTemp || !inOut) {
            return;
        }
        const size_t visualTop =
            static_cast<size_t>(height - 1) * static_cast<size_t>(width) + static_cast<size_t>(x);
        const double anchor = static_cast<double>(input[visualTop]);
        double state[3] = {anchor, anchor, anchor};
        for (int sample = 0; sample < boundary.initialWeightLength; ++sample) {
            const size_t index = static_cast<size_t>(height - 1 - sample) *
                                     static_cast<size_t>(width) +
                                 static_cast<size_t>(x);
            const double delta = static_cast<double>(input[index]) - anchor;
#pragma unroll
            for (int history = 0; history < 3; ++history) {
                state[history] +=
                    boundary.initialWeights[history * boundary.initialWeightLength + sample] *
                    delta;
            }
        }
        for (int visualY = 0; visualY < height; ++visualY) {
            const int y = height - 1 - visualY;
            const size_t index = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
            const double value =
                coefficients.feedforward * static_cast<double>(input[index]) +
                coefficients.feedback[0] * state[0] +
                coefficients.feedback[1] * state[1] +
                coefficients.feedback[2] * state[2];
            forwardTemp[index] = static_cast<float>(value);
            state[2] = state[1];
            state[1] = state[0];
            state[0] = value;
        }
        const int terminalSize = boundary.terminalSize;
        double terminal[3] = {0.0, 0.0, 0.0};
        const double last = state[0];
        for (int terminalRow = 0; terminalRow < terminalSize; ++terminalRow) {
            double value = last;
            for (int terminalColumn = 0; terminalColumn < terminalSize; ++terminalColumn) {
                value += boundary.terminalMatrix[terminalRow * terminalSize + terminalColumn] *
                         (state[terminalSize - 1 - terminalColumn] - last);
            }
            terminal[terminalRow] = value;
            const int visualY = height - terminalSize + terminalRow;
            const int y = height - 1 - visualY;
            const size_t index = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
            const float weighted = static_cast<float>(value) * weight;
            inOut[index] = initialize ? weighted : inOut[index] + weighted;
        }
        for (int history = 0; history < terminalSize; ++history) {
            state[history] = terminal[history];
        }
        for (int visualY = height - terminalSize - 1; visualY >= 0; --visualY) {
            const int y = height - 1 - visualY;
            const size_t index = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
            const double value =
                coefficients.feedforward * static_cast<double>(forwardTemp[index]) +
                coefficients.feedback[0] * state[0] +
                coefficients.feedback[1] * state[1] +
                coefficients.feedback[2] * state[2];
            const float weighted = static_cast<float>(value) * weight;
            inOut[index] = initialize ? weighted : inOut[index] + weighted;
            state[2] = state[1];
            state[1] = state[0];
            state[0] = value;
        }
    }

    template <typename T>
    struct DirPlanes {
        T* y = nullptr;
        T* m = nullptr;
        T* c = nullptr;
    };

    __global__ void spatial_dir_half_grid_downsample_kernel(
        DirPlanes<const float> raw,
        DirPlanes<float> reduced,
        int width,
        int height) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
        if (x >= width || y >= height) {
            return;
        }
        const int channel = static_cast<int>(blockIdx.z);
        const float* input = spatial_dir_select_input_channel_device(raw.y, raw.m, raw.c, channel);
        float* output = spatial_dir_select_output_channel_device(reduced.y, reduced.m, reduced.c, channel);
        const std::size_t stride = static_cast<std::size_t>(width) * 2;
        const std::size_t source = static_cast<std::size_t>(y) * 2 * stride + static_cast<std::size_t>(2 * x);
        output[static_cast<std::size_t>(y) * width + x] =
            (input[source] * 0.25f + input[source + 1] * 0.25f) +
            (input[source + stride] * 0.25f + input[source + stride + 1] * 0.25f);
    }

    __global__ void spatial_dir_half_grid_reconstruct_kernel(
        DirPlanes<const float> reduced,
        DirPlanes<float> accumulators,
        int width,
        int height,
        float weight,
        bool initialize,
        float secondWeight,
        float thirdWeight) {
        const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
        if (x >= width || y >= height) {
            return;
        }
        const int channel = static_cast<int>(blockIdx.z);
        const float* input = spatial_dir_select_input_channel_device(reduced.y, reduced.m, reduced.c, channel);
        float* output = spatial_dir_select_output_channel_device(accumulators.y, accumulators.m, accumulators.c, channel);
        const int halfWidth = width / 2;
        const int homeX = x / 2;
        const int homeY = y / 2;
        // Reduced sample j is centred at full-grid coordinate 2*j + 0.5.
        // A bilinear tap can reach only one sample beyond an edge. Reflect
        // about the outer half-pixel, which duplicates the endpoint there.
        const int nextX = min(max(homeX + ((x & 1) != 0 ? 1 : -1), 0), halfWidth - 1);
        const int nextY = min(max(homeY + ((y & 1) != 0 ? 1 : -1), 0), height / 2 - 1);
        const auto reconstruct = [&](const float* plane, float tailWeight) {
            const float* home = plane + static_cast<std::size_t>(homeY) * halfWidth;
            const float* next = plane + static_cast<std::size_t>(nextY) * halfWidth;
            const float near = __fmaf_rn(home[homeX], 0.75f, __fmul_rn(home[nextX], 0.25f));
            const float far = __fmaf_rn(next[homeX], 0.75f, __fmul_rn(next[nextX], 0.25f));
            const float sample = __fmaf_rn(near, 0.75f, __fmul_rn(far, 0.25f));
            // Round the weighted contribution separately from each accumulator add.
            return __fmul_rn(sample, tailWeight);
        };
        const std::size_t index = static_cast<std::size_t>(y) * width + x;
        const std::size_t count = static_cast<std::size_t>(halfWidth) * (height / 2);
        const float first = reconstruct(secondWeight > 0.0f ? input + 2 * count : input, weight);
        float sum = initialize ? first : __fadd_rn(output[index], first);
        if (secondWeight > 0.0f) {
            sum = __fadd_rn(sum, reconstruct(thirdWeight > 0.0f ? input + 3 * count : input, secondWeight));
        }
        if (thirdWeight > 0.0f) {
            sum = __fadd_rn(sum, reconstruct(input, thirdWeight));
        }
        output[index] = sum;
    }

    using DirComponents = std::span<const JuicerCuda::SpatialDirFilterSpec* const>;

    cudaError_t accumulate_half_grid_tails(
        DirPlanes<const float> raw,
        DirPlanes<float> accumulators,
        DirPlanes<float> temps,
        dim3 frame,
        DirComponents tails,
        bool initialize,
        cudaStream_t stream) {
        const unsigned int width = frame.x / 2;
        const unsigned int height = frame.y / 2;
        const std::size_t count = static_cast<std::size_t>(width) * height;
        // Quarters 0 and 1 hold the average and reusable sweep scratch.
        // Results before the last occupy quarters 2 and 3. Only the last
        // vertical pass can overwrite the average on this stream.
        const DirPlanes<float> forward{
            temps.y + count,
            temps.m ? temps.m + count : nullptr,
            temps.c ? temps.c + count : nullptr};
        const dim3 threads(32, 8);
        const dim3 reducedBlocks((width + 31) / 32, (height + 7) / 8, frame.z);
        spatial_dir_half_grid_downsample_kernel<<<reducedBlocks, threads, 0, stream>>>(
            raw, temps, static_cast<int>(width), static_cast<int>(height));
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) {
            return error;
        }
#if defined(JUICER_TEST_SEAMS)
        error = JuicerTest::after_half_grid_downsample(dim3(width, height, frame.z), initialize, stream);
        if (error != cudaSuccess) {
            return error;
        }
#endif
        const auto filter = [&](const JuicerCuda::SpatialDirFilterSpec& component, DirPlanes<float> output) {
            spatial_dir_iir_horizontal_channels_kernel<<<dim3((height + 31) / 32, frame.z), 32, 0, stream>>>(
                temps.y, temps.m, temps.c, forward.y, forward.m, forward.c, static_cast<int>(width), static_cast<int>(height), component.iir, component.horizontalBoundary);
            const cudaError_t horizontal = cudaGetLastError();
            if (horizontal != cudaSuccess) {
                return horizontal;
            }
            spatial_dir_iir_vertical_accumulate_channels_kernel<<<dim3((width + 127) / 128, frame.z), 128, 0, stream>>>(
                forward.y, forward.m, forward.c, forward.y, forward.m, forward.c, output.y, output.m, output.c, static_cast<int>(width), static_cast<int>(height), component.iir, component.verticalBoundary, 1.0f, 1);
            return cudaGetLastError();
        };
        for (std::size_t i = 0; i < tails.size(); ++i) {
            const std::size_t offset = i + 1 == tails.size() ? 0 : (2 + i) * count;
            error = filter(*tails[i], {temps.y + offset, temps.m ? temps.m + offset : nullptr, temps.c ? temps.c + offset : nullptr});
            if (error != cudaSuccess) {
                return error;
            }
        }
        const dim3 fullBlocks((frame.x + 31) / 32, (frame.y + 7) / 8, frame.z);
        spatial_dir_half_grid_reconstruct_kernel<<<fullBlocks, threads, 0, stream>>>(
            {temps.y, temps.m, temps.c}, accumulators, static_cast<int>(frame.x), static_cast<int>(frame.y), tails[0]->weight, initialize, tails.size() > 1 ? tails[1]->weight : 0.0f, tails.size() > 2 ? tails[2]->weight : 0.0f);
        return cudaGetLastError();
    }

    bool valid_spatial_dir_filter(const JuicerCuda::SpatialDirFilterSpec& component, int width, int height) {
        if (!std::isfinite(component.sigma) || component.sigma < 0.0f) {
            return false;
        }
        // The raw decoder admits half-grid eligibility. The resamplers need
        // even axes and at least one sample on each reduced axis.
        if (component.halfGrid &&
            (component.filterOperator != JuicerCuda::SpatialDirFilterOperator::YvvReflect ||
             width < 2 || width % 2 != 0 ||
             height < 2 || height % 2 != 0)) {
            return false;
        }
        switch (component.filterOperator) {
            case JuicerCuda::SpatialDirFilterOperator::Identity:
                return component.radius == 0 && !component.kernel;
            case JuicerCuda::SpatialDirFilterOperator::FirReflect:
                return component.sigma > 0.0f && component.sigma < 3.0f &&
                       component.radius > 0 && component.kernel;
            case JuicerCuda::SpatialDirFilterOperator::YvvReflect: {
                // Raw fj_cuda_render callers can bypass Rust coefficient admission.
                const double dc = component.iir.feedforward +
                                  component.iir.feedback[0] +
                                  component.iir.feedback[1] +
                                  component.iir.feedback[2];
                const auto validBoundary = [](const JuicerCuda::SpatialDirBoundarySpec& boundary,
                                              int length) {
                    return boundary.initialWeights &&
                           boundary.initialWeightLength > 0 &&
                           boundary.initialWeightLength <= length &&
                           boundary.terminalSize == (length < 3 ? length : 3);
                };
                return component.sigma >= 3.0f && !component.kernel &&
                       std::isfinite(component.iir.feedforward) &&
                       component.iir.feedforward > 0.0 &&
                       std::isfinite(component.iir.feedback[0]) &&
                       std::isfinite(component.iir.feedback[1]) &&
                       std::isfinite(component.iir.feedback[2]) &&
                       std::isfinite(dc) && std::abs(dc - 1.0) <= 1.0e-12 &&
                       validBoundary(component.horizontalBoundary, width / (component.halfGrid ? 2 : 1)) &&
                       validBoundary(component.verticalBoundary, height / (component.halfGrid ? 2 : 1));
            }
            case JuicerCuda::SpatialDirFilterOperator::None:
                break;
        }
        return false;
    }

} // namespace

template <typename Params>
static cudaError_t build_spatial_dir_impl(
    const Params& params,
    JuicerCuda::SpatialDirBuildRequest request) {
    float* rawCorrectionY = request.planes.rawCorrectionY;
    float* rawCorrectionM = request.planes.rawCorrectionM;
    float* rawCorrectionC = request.planes.rawCorrectionC;
    float* filteredCorrectionY = request.planes.filteredCorrectionY;
    float* filteredCorrectionM = request.planes.filteredCorrectionM;
    float* filteredCorrectionC = request.planes.filteredCorrectionC;
    float* filterTemp = request.planes.filterTemp;
    float* filterTempM = request.planes.filterTempM;
    float* filterTempC = request.planes.filterTempC;
    float* logRawB = request.planes.logRawB;
    float* logRawG = request.planes.logRawG;
    float* logRawR = request.planes.logRawR;
    void* cudaStreamOpaque = request.streamOpaque;
    if (params.width <= 0 || params.height <= 0) {
        return cudaSuccess;
    }
    const bool anyCameraFilmLinearPlane =
        request.cameraFilmLinear.redSensitive ||
        request.cameraFilmLinear.greenSensitive ||
        request.cameraFilmLinear.blueSensitive;
    const bool useCameraFilmLinear = valid_camera_film_linear_planes(
        request.cameraFilmLinear,
        params.width,
        params.height);
    if ((anyCameraFilmLinearPlane && !useCameraFilmLinear) ||
        (!useCameraFilmLinear &&
         (!params.src || params.srcRowBytes == 0 ||
          !(params.nComponents == 3 || params.nComponents == 4)))) {
        return cudaErrorInvalidValue;
    }
    const bool haveComponentStreamedYvvScratch =
        rawCorrectionY && !rawCorrectionM && !rawCorrectionC &&
        filteredCorrectionY && filteredCorrectionM && filteredCorrectionC && filterTemp &&
        !filterTempM && !filterTempC;
    const bool haveComponentStreamedScratch = haveComponentStreamedYvvScratch;
    if (!rawCorrectionY || (!haveComponentStreamedScratch && (!rawCorrectionM || !rawCorrectionC)) ||
        !filteredCorrectionY || !filteredCorrectionM || !filteredCorrectionC ||
        !filterTemp) {
        return cudaErrorInvalidValue;
    }
    const bool haveAliasedForwardYvvScratch =
        filterTempM && filterTempC;
    const bool haveLowScratchPairYvvScratch =
        filterTempM && !filterTempC;
    const bool haveSingleTempSequentialYvvScratch =
        rawCorrectionY && rawCorrectionM && rawCorrectionC &&
        filteredCorrectionY && filteredCorrectionM && filteredCorrectionC &&
        filterTemp && !filterTempM && !filterTempC;

    const JuicerCuda::SpatialDirFilterSpec* componentSpecs[4] = {
        &request.gaussian,
        &request.tails[0],
        &request.tails[1],
        &request.tails[2]};
    std::size_t activeCount = 0;
    for (const auto* spec : componentSpecs) {
        const auto& component = *spec;
        if (!std::isfinite(component.weight) || component.weight < 0.0f) {
            return cudaErrorInvalidValue;
        }
        if (!(component.weight > 0.0f)) {
            continue;
        }
        componentSpecs[activeCount++] = spec;
        if (!valid_spatial_dir_filter(component, params.width, params.height)) {
            return cudaErrorInvalidValue;
        }
    }
    if (activeCount == 0) {
        return cudaErrorInvalidValue;
    }

    cudaStream_t stream = cudaStreamOpaque ? reinterpret_cast<cudaStream_t>(cudaStreamOpaque) : nullptr;
    cudaError_t err = cudaSuccess;
    dim3 threads2D(32, 8);
    dim3 blocks2D(
        static_cast<unsigned int>((params.width + threads2D.x - 1) / threads2D.x),
        static_cast<unsigned int>((params.height + threads2D.y - 1) / threads2D.y));

    const auto launchCorrections = [&]() -> cudaError_t {
        DirRawCorrectionOutputs outputs{};
        outputs.correctionY = rawCorrectionY;
        outputs.correctionM = rawCorrectionM;
        outputs.correctionC = rawCorrectionC;
        outputs.logRawB = logRawB;
        outputs.logRawG = logRawG;
        outputs.logRawR = logRawR;
        dir_raw_correction_source_build_kernel<<<blocks2D, threads2D, 0, stream>>>(
            params,
            outputs,
            request.cameraFilmLinear);
        return cudaGetLastError();
    };

    const auto launchStreamedChannelCorrections = [&](int channel) -> cudaError_t {
        dir_raw_correction_channel_source_build_kernel<<<blocks2D, threads2D, 0, stream>>>(
            params,
            channel,
            rawCorrectionY,
            request.cameraFilmLinear);
        return cudaGetLastError();
    };

    if (!haveComponentStreamedScratch) {
        err = launchCorrections();
        if (err != cudaSuccess) {
            return err;
        }
#if defined(JUICER_TEST_SEAMS)
        JuicerTest::observe_dir_source(params.scanStage.scanErrorFlag, -1, stream);
#endif
    }

    auto accumulateFirPlane = [&](const float* rawCorrection, float* filteredCorrection, const float* k, int r, float sigma, // NOLINT(bugprone-easily-swappable-parameters) Radius and sigma describe the same FIR kernel.
                                  float weight,
                                  bool initialize)
        -> cudaError_t {
        if (!rawCorrection || !filteredCorrection || !(sigma > 0.0f) ||
            !(sigma < 3.0f) || !(weight >= 0.0f)) {
            return cudaErrorInvalidValue;
        }
        if (!k || r <= 0) {
            return cudaErrorInvalidValue;
        }
        spatial_dir_blur_horizontal_reflect_kernel<<<blocks2D, threads2D, 0, stream>>>(
            rawCorrection, filterTemp, params.width, params.height, k, r);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            return e;
        }
        spatial_dir_blur_vertical_reflect_accumulate_kernel<<<blocks2D, threads2D, 0, stream>>>(
            filterTemp,
            filteredCorrection,
            params.width,
            params.height,
            k,
            r,
            weight,
            initialize ? 1 : 0);
        return cudaGetLastError();
    };

    auto accumulateYvvChannels = [&](const float* raw0, const float* raw1, const float* raw2, float* filtered0, float* filtered1, float* filtered2, const JuicerCuda::SpatialDirFilterSpec& component, bool initialize) -> cudaError_t {
        if (!raw0 || !raw1 || !raw2 || !filtered0 || !filtered1 || !filtered2 ||
            !(component.weight >= 0.0f) ||
            !haveAliasedForwardYvvScratch) {
            return cudaErrorInvalidValue;
        }
        // The horizontal pass uses one thread per row in each channel, with
        // one warp per block.
        constexpr int horizontalThreads = 32;
        constexpr int verticalThreads = 128;
        spatial_dir_iir_horizontal_channels_kernel<<<
            dim3(static_cast<unsigned int>((params.height + horizontalThreads - 1) / horizontalThreads), 3),
            horizontalThreads,
            0,
            stream>>>(
            raw0,
            raw1,
            raw2,
            filterTemp,
            filterTempM,
            filterTempC,
            params.width,
            params.height,
            component.iir,
            component.horizontalBoundary);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            return e;
        }
        spatial_dir_iir_vertical_accumulate_channels_kernel<<<
            dim3(static_cast<unsigned int>((params.width + verticalThreads - 1) / verticalThreads), 3),
            verticalThreads,
            0,
            stream>>>(
            filterTemp,
            filterTempM,
            filterTempC,
            filterTemp,
            filterTempM,
            filterTempC,
            filtered0,
            filtered1,
            filtered2,
            params.width,
            params.height,
            component.iir,
            component.verticalBoundary,
            component.weight,
            initialize ? 1 : 0);
        return cudaGetLastError();
    };

    const float* rawCorrections[3] = {rawCorrectionY, rawCorrectionM, rawCorrectionC};
    float* filteredCorrections[3] = {filteredCorrectionY, filteredCorrectionM, filteredCorrectionC};
    auto accumulateYvvLowScratchPair = [&](const JuicerCuda::SpatialDirFilterSpec& component, bool initialize) -> cudaError_t {
        if (!rawCorrectionY || !rawCorrectionM || !rawCorrectionC ||
            !filteredCorrectionY || !filteredCorrectionM || !filteredCorrectionC ||
            !(component.weight >= 0.0f) || !haveLowScratchPairYvvScratch) {
            return cudaErrorInvalidValue;
        }
        const int threads = 128;
        const dim3 horizontalPairBlocks(
            static_cast<unsigned int>((params.height + threads - 1) / threads),
            2);
        const dim3 verticalPairBlocks(
            static_cast<unsigned int>((params.width + threads - 1) / threads),
            2);
        spatial_dir_iir_horizontal_channels_kernel<<<
            horizontalPairBlocks,
            threads,
            0,
            stream>>>(
            rawCorrectionY,
            rawCorrectionM,
            nullptr,
            filterTemp,
            filterTempM,
            nullptr,
            params.width,
            params.height,
            component.iir,
            component.horizontalBoundary);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            return e;
        }
        spatial_dir_iir_vertical_accumulate_channels_kernel<<<
            verticalPairBlocks,
            threads,
            0,
            stream>>>(
            filterTemp,
            filterTempM,
            nullptr,
            filterTemp,
            filterTempM,
            nullptr,
            filteredCorrectionY,
            filteredCorrectionM,
            nullptr,
            params.width,
            params.height,
            component.iir,
            component.verticalBoundary,
            component.weight,
            initialize ? 1 : 0);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            return e;
        }

        const dim3 horizontalSingleBlocks(
            static_cast<unsigned int>((params.height + threads - 1) / threads));
        const dim3 verticalSingleBlocks(
            static_cast<unsigned int>((params.width + threads - 1) / threads));
        spatial_dir_iir_horizontal_single_kernel<<<
            horizontalSingleBlocks,
            threads,
            0,
            stream>>>(
            rawCorrectionC,
            filterTemp,
            params.width,
            params.height,
            component.iir,
            component.horizontalBoundary);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            return e;
        }
        spatial_dir_iir_vertical_accumulate_single_kernel<<<
            verticalSingleBlocks,
            threads,
            0,
            stream>>>(
            filterTemp,
            filterTemp,
            filteredCorrectionC,
            params.width,
            params.height,
            component.iir,
            component.verticalBoundary,
            component.weight,
            initialize ? 1 : 0);
        return cudaGetLastError();
    };

    auto accumulateYvvSequentialSingleChannel = [&](const JuicerCuda::SpatialDirFilterSpec& component, bool initialize) -> cudaError_t {
        if (!(component.weight >= 0.0f) ||
            !haveSingleTempSequentialYvvScratch) {
            return cudaErrorInvalidValue;
        }
        const int threads = 128;
        const dim3 horizontalBlocks(
            static_cast<unsigned int>((params.height + threads - 1) / threads));
        const dim3 verticalBlocks(
            static_cast<unsigned int>((params.width + threads - 1) / threads));
        for (int channel = 0; channel < 3; ++channel) {
            spatial_dir_iir_horizontal_single_kernel<<<
                horizontalBlocks,
                threads,
                0,
                stream>>>(
                rawCorrections[channel],
                filterTemp,
                params.width,
                params.height,
                component.iir,
                component.horizontalBoundary);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                return e;
            }
            spatial_dir_iir_vertical_accumulate_single_kernel<<<
                verticalBlocks,
                threads,
                0,
                stream>>>(
                filterTemp,
                filterTemp,
                filteredCorrections[channel],
                params.width,
                params.height,
                component.iir,
                component.verticalBoundary,
                component.weight,
                initialize ? 1 : 0);
            e = cudaGetLastError();
            if (e != cudaSuccess) {
                return e;
            }
        }
        return cudaSuccess;
    };

    auto accumulateYvvComponentStreamed = [&](float* filteredCorrection, const JuicerCuda::SpatialDirFilterSpec& component, bool initialize) -> cudaError_t {
        if (!filteredCorrection || !(component.weight >= 0.0f) ||
            !haveComponentStreamedYvvScratch) {
            return cudaErrorInvalidValue;
        }
        const int threads = 128;
        const dim3 horizontalBlocks(
            static_cast<unsigned int>((params.height + threads - 1) / threads));
        const dim3 verticalBlocks(
            static_cast<unsigned int>((params.width + threads - 1) / threads));
        spatial_dir_iir_horizontal_single_kernel<<<
            horizontalBlocks,
            threads,
            0,
            stream>>>(
            rawCorrectionY,
            filterTemp,
            params.width,
            params.height,
            component.iir,
            component.horizontalBoundary);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            return e;
        }
        spatial_dir_iir_vertical_accumulate_single_kernel<<<
            verticalBlocks,
            threads,
            0,
            stream>>>(
            filterTemp,
            filterTemp,
            filteredCorrection,
            params.width,
            params.height,
            component.iir,
            component.verticalBoundary,
            component.weight,
            initialize ? 1 : 0);
        return cudaGetLastError();
    };

    const auto accumulateComponent = [&](DirComponents components, bool initialize) -> cudaError_t {
        const auto& component = *components.front();
        if (component.halfGrid) {
#if defined(JUICER_TEST_SEAMS)
            if (haveAliasedForwardYvvScratch) {
                JuicerTest::observe_yvv_group({.rawPlanes = 3, .tempPlanes = 3}, JuicerTest::YvvGrid::Half);
            } else {
                const int tempPlanes = haveLowScratchPairYvvScratch ? 2 : 1;
                JuicerTest::observe_yvv_group({.rawPlanes = 3, .tempPlanes = tempPlanes}, JuicerTest::YvvGrid::Half);
            }
#endif
            if (haveAliasedForwardYvvScratch) {
                return accumulate_half_grid_tails(
                    {rawCorrectionY, rawCorrectionM, rawCorrectionC},
                    {filteredCorrectionY, filteredCorrectionM, filteredCorrectionC},
                    {filterTemp, filterTempM, filterTempC},
                    dim3(static_cast<unsigned int>(params.width), static_cast<unsigned int>(params.height), 3),
                    components,
                    initialize,
                    stream);
            }
            for (int channel = 0; channel < 3; ++channel) {
                const cudaError_t error = accumulate_half_grid_tails(
                    {rawCorrections[channel]}, {filteredCorrections[channel]}, {filterTemp}, dim3(static_cast<unsigned int>(params.width), static_cast<unsigned int>(params.height)), components, initialize, stream);
                if (error != cudaSuccess) {
                    return error;
                }
            }
            return cudaSuccess;
        }
        if (component.filterOperator == JuicerCuda::SpatialDirFilterOperator::Identity) {
            const std::size_t count =
                static_cast<std::size_t>(params.width) * params.height;
            constexpr int threads = 256;
            const int blocks = static_cast<int>((count + threads - 1u) / threads);
            for (int channel = 0; channel < 3; ++channel) {
                spatial_dir_identity_accumulate_kernel<<<blocks, threads, 0, stream>>>(
                    rawCorrections[channel],
                    component.weight,
                    filteredCorrections[channel],
                    count,
                    initialize ? SpatialDirAccumulationMode::Initialize
                               : SpatialDirAccumulationMode::Accumulate);
                const cudaError_t componentError = cudaGetLastError();
                if (componentError != cudaSuccess) {
                    return componentError;
                }
            }
            return cudaSuccess;
        }
        if (component.filterOperator == JuicerCuda::SpatialDirFilterOperator::YvvReflect) {
            if (haveAliasedForwardYvvScratch) {
#if defined(JUICER_TEST_SEAMS)
                JuicerTest::observe_yvv_group({.rawPlanes = 3, .tempPlanes = 3}, JuicerTest::YvvGrid::Full);
#endif
                return accumulateYvvChannels(
                    rawCorrectionY,
                    rawCorrectionM,
                    rawCorrectionC,
                    filteredCorrectionY,
                    filteredCorrectionM,
                    filteredCorrectionC,
                    component,
                    initialize);
            }
            if (haveLowScratchPairYvvScratch) {
#if defined(JUICER_TEST_SEAMS)
                JuicerTest::observe_yvv_group({.rawPlanes = 3, .tempPlanes = 2}, JuicerTest::YvvGrid::Full);
#endif
                return accumulateYvvLowScratchPair(
                    component,
                    initialize);
            }
#if defined(JUICER_TEST_SEAMS)
            JuicerTest::observe_yvv_group({.rawPlanes = 3, .tempPlanes = 1}, JuicerTest::YvvGrid::Full);
#endif
            return accumulateYvvSequentialSingleChannel(
                component,
                initialize);
        }
        if (component.filterOperator != JuicerCuda::SpatialDirFilterOperator::FirReflect) {
            return cudaErrorInvalidValue;
        }
        for (int channel = 0; channel < 3; ++channel) {
            const cudaError_t componentErr = accumulateFirPlane(
                rawCorrections[channel],
                filteredCorrections[channel],
                component.kernel,
                component.radius,
                component.sigma,
                component.weight,
                initialize);
            if (componentErr != cudaSuccess) {
                return componentErr;
            }
        }
        return cudaSuccess;
    };

    auto accumulateStreamedComponent = [&](int channel, DirComponents components, bool initialize) -> cudaError_t {
        const auto& component = *components.front();
        if (channel < 0 || channel >= 3 || !(component.weight >= 0.0f)) {
            return cudaErrorInvalidValue;
        }
        float* filteredCorrection = filteredCorrections[static_cast<std::size_t>(channel)];
        if (component.halfGrid) {
#if defined(JUICER_TEST_SEAMS)
            if (channel == 0) {
                JuicerTest::observe_yvv_group({.rawPlanes = 1, .tempPlanes = 1}, JuicerTest::YvvGrid::Half);
            }
#endif
            return accumulate_half_grid_tails(
                {rawCorrectionY}, {filteredCorrection}, {filterTemp}, dim3(static_cast<unsigned int>(params.width), static_cast<unsigned int>(params.height)), components, initialize, stream);
        }
        if (component.filterOperator == JuicerCuda::SpatialDirFilterOperator::Identity) {
            const std::size_t count =
                static_cast<std::size_t>(params.width) * params.height;
            constexpr int threads = 256;
            const int blocks = static_cast<int>((count + threads - 1u) / threads);
            spatial_dir_identity_accumulate_kernel<<<blocks, threads, 0, stream>>>(
                rawCorrectionY,
                component.weight,
                filteredCorrection,
                count,
                initialize ? SpatialDirAccumulationMode::Initialize
                           : SpatialDirAccumulationMode::Accumulate);
            return cudaGetLastError();
        }
        if (component.filterOperator == JuicerCuda::SpatialDirFilterOperator::YvvReflect) {
#if defined(JUICER_TEST_SEAMS)
            if (channel == 0) {
                JuicerTest::observe_yvv_group({.rawPlanes = 1, .tempPlanes = 1}, JuicerTest::YvvGrid::Full);
            }
#endif
            return accumulateYvvComponentStreamed(
                filteredCorrection,
                component,
                initialize);
        }
        if (component.filterOperator != JuicerCuda::SpatialDirFilterOperator::FirReflect) {
            return cudaErrorInvalidValue;
        }
        return accumulateFirPlane(
            rawCorrectionY,
            filteredCorrection,
            component.kernel,
            component.radius,
            component.sigma,
            component.weight,
            initialize);
    };

    const auto accumulateComponents = [&](auto accumulate) -> cudaError_t {
        DirComponents remaining(componentSpecs, activeCount);
        while (!remaining.empty()) {
            // Group adjacent active tails only. A full-grid contribution
            // between two reduced filters must keep its position.
            std::size_t count = 1;
#if defined(JUICER_TEST_SEAMS)
            const bool shareResampling = remaining.front()->halfGrid && !JuicerTest::force_sequential_half_grid();
#else
            const bool shareResampling = remaining.front()->halfGrid;
#endif
            while (shareResampling && count < 3 && count < remaining.size() && remaining[count]->halfGrid) {
                ++count;
            }
            const cudaError_t error = accumulate(remaining.first(count), remaining.size() == activeCount);
            if (error != cudaSuccess) {
                return error;
            }
            remaining = remaining.subspan(count);
        }
        return cudaGetLastError();
    };

    if (!haveComponentStreamedYvvScratch) {
        return accumulateComponents(accumulateComponent);
    }
    for (int channel = 0; channel < 3; ++channel) {
        err = launchStreamedChannelCorrections(channel);
        if (err != cudaSuccess) {
            return err;
        }
#if defined(JUICER_TEST_SEAMS)
        JuicerTest::observe_dir_source(params.scanStage.scanErrorFlag, channel, stream);
#endif
        err = accumulateComponents([&](DirComponents components, bool initialize) {
            return accumulateStreamedComponent(channel, components, initialize);
        });
        if (err != cudaSuccess) {
            return err;
        }
    }
    return cudaSuccess;
}

template <typename Params>
static cudaError_t build_spatial_dir_cached_log_raw_impl(
    const Params& params,
    JuicerCuda::CameraFilmLinearExposurePlanes cameraFilmLinear,
    float* logRawB,
    float* logRawG,
    float* logRawR,
    void* cudaStreamOpaque) {
    if (params.width <= 0 || params.height <= 0) {
        return cudaSuccess;
    }
    const bool anyCameraFilmLinearPlane =
        cameraFilmLinear.redSensitive ||
        cameraFilmLinear.greenSensitive ||
        cameraFilmLinear.blueSensitive;
    const bool useCameraFilmLinear = valid_camera_film_linear_planes(
        cameraFilmLinear,
        params.width,
        params.height);
    if (!logRawB || !logRawG || !logRawR ||
        (anyCameraFilmLinearPlane && !useCameraFilmLinear) ||
        (!useCameraFilmLinear &&
         (!params.src || params.srcRowBytes == 0 ||
          !(params.nComponents == 3 || params.nComponents == 4)))) {
        return cudaErrorInvalidValue;
    }

    cudaStream_t stream = cudaStreamOpaque ? reinterpret_cast<cudaStream_t>(cudaStreamOpaque) : nullptr;
    const dim3 threads2D(32, 8);
    const dim3 blocks2D(
        static_cast<unsigned int>((params.width + threads2D.x - 1) / threads2D.x),
        static_cast<unsigned int>((params.height + threads2D.y - 1) / threads2D.y));
    dir_cached_log_raw_build_kernel<<<blocks2D, threads2D, 0, stream>>>(
        params,
        logRawB,
        logRawG,
        logRawR,
        cameraFilmLinear);
    return cudaGetLastError();
}

extern "C" cudaError_t juicer_cuda_build_spatial_dir_cached_log_raw(
    const JuicerCuda::FilmScanRunParams* hParams,
    float* logRawB,
    float* logRawG,
    float* logRawR,
    void* cudaStreamOpaque) {
    if (!hParams) {
        return cudaErrorInvalidValue;
    }
    return build_spatial_dir_cached_log_raw_impl(
        *hParams,
        {},
        logRawB,
        logRawG,
        logRawR,
        cudaStreamOpaque);
}

extern "C" cudaError_t
juicer_cuda_build_spatial_dir_cached_log_raw_from_camera_film_linear(
    const JuicerCuda::FilmScanRunParams* hParams,
    JuicerCuda::CameraFilmLinearExposurePlanes cameraFilmLinear,
    float* logRawB,
    float* logRawG,
    float* logRawR,
    void* cudaStreamOpaque) {
    if (!hParams) {
        return cudaErrorInvalidValue;
    }
    return build_spatial_dir_cached_log_raw_impl(
        *hParams,
        cameraFilmLinear,
        logRawB,
        logRawG,
        logRawR,
        cudaStreamOpaque);
}

extern "C" cudaError_t juicer_cuda_build_spatial_dir(
    const JuicerCuda::FilmScanRunParams* hParams,
    JuicerCuda::SpatialDirBuildRequest request) {
    if (!hParams) {
        return cudaErrorInvalidValue;
    }
    return build_spatial_dir_impl(*hParams, request);
}

#if defined(JUICER_TEST_SEAMS)
cudaError_t JuicerTest::reconstruct_half_grid_8x8(const float* reduced, float* accumulator, float weight, bool initialize, float secondWeight, float thirdWeight, cudaStream_t stream) {
    spatial_dir_half_grid_reconstruct_kernel<<<1, dim3(8, 8), 0, stream>>>(
        {reduced}, {accumulator}, 8, 8, weight, initialize, secondWeight, thirdWeight);
    return cudaGetLastError();
}
#endif
