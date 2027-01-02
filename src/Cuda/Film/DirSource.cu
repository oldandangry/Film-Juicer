#include "Cuda/Film/FilmLaunchers.h"

#include <algorithm>
#include <cstddef>
#include <cuda_runtime.h>

#include "Cuda/Film/CameraFilmLinear.h"
#include "Cuda/Film/CaptureDensity.cuh"
#include "Cuda/ImageLaunch.cuh"

#if defined(JUICER_TEST_SEAMS)
#include "dir_layout_observation.h"
#endif

#if defined(JUICER_TEST_SEAMS)
cudaError_t JuicerTest::observe_source(DirPicture value) {
    return cudaMemcpyToSymbol(picture, &value, sizeof(value));
}
#endif

namespace {
    using namespace JuicerCuda;

    static_assert(sizeof(FilmScanRunParams) + sizeof(DirSource) + sizeof(CameraFilmLinearExposurePlanes) + sizeof(FirstRow) <= 4096);

    // A zero receiver count rebuilds only the three log planes, after the
    // raw planes have been retired. Carrier borrowing always caches up front.
    __global__ void dir_source_kernel(FilmScanRunParams params, DirSource output, CameraFilmLinearExposurePlanes camera, FirstRow firstRow) {
        const auto x = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const auto y = firstRow.value + static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
        if (x >= static_cast<std::size_t>(params.width) || y >= static_cast<std::size_t>(params.height)) {
            return;
        }
        float logBgr[3]{};
        if (camera.redSensitive) {
            const auto offset = y * camera.rowStrideFloats + x;
            float raw[3]{camera.blueSensitive[offset], camera.greenSensitive[offset], camera.redSensitive[offset]};
            apply_film_route_correction_device(params, raw);
            compute_logE_raw_from_film_raw_device(params, raw, logBgr);
        } else {
            const auto* row = reinterpret_cast<const char*>(params.src) + y * params.srcRowBytes;
            const auto* rgb = reinterpret_cast<const float*>(row) + x * params.nComponents;
            compute_logE_raw_device(params, rgb, logBgr);
        }

        const auto index = y * params.width + x;
#if defined(JUICER_TEST_SEAMS)
        JuicerTest::supply_exposure(index, logBgr);
#endif
        if (output.count) {
            const auto& dev = params.filmDevelop;
            store_dir_source(dir_film(dev), dev.dir, logBgr, output, index, params.scanStage.scanErrorFlag);
#if defined(JUICER_TEST_SEAMS)
            if (index < JuicerTest::picture.count) {
                for (int c = 0; c < output.count; ++c) {
                    JuicerTest::picture.output[index].source[output.first + c] = output.raw[c][index];
                }
            }
#endif
        } else {
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                signal_dir_failure_device(params.scanStage.scanErrorFlag, isnan(logBgr[i]) ? 1u << i : 0u);
                output.logs[i][index] = logBgr[i];
            }
        }
    }

    cudaError_t launch_source(const FilmScanRunParams* params, CameraFilmLinearExposurePlanes camera, DirSource output, cudaStream_t stream) {
        if (!params || !params->filmDevelop.dir.active || !params->scanStage.scanErrorFlag ||
            params->width <= 0 || params->height <= 0) {
            return cudaErrorInvalidValue;
        }
        if (camera.redSensitive || camera.greenSensitive || camera.blueSensitive) {
            if (!valid_camera_film_linear_planes(camera, params->width, params->height)) {
                return cudaErrorInvalidValue;
            }
        } else if (!params->src || !params->srcRowBytes || (params->nComponents != 3 && params->nComponents != 4)) {
            return cudaErrorInvalidValue;
        }
        if (!output.count && (!output.logs[0] || !output.logs[1] || !output.logs[2])) {
            return cudaErrorInvalidValue;
        }
        const dim3 threads(32, 8);
        const dim3 blocks(block_count(params->width, threads.x), block_count(params->height, threads.y));
        return launch_rows({blocks, threads, 0, stream}, threads.y, dir_source_kernel, *params, output, camera);
    }
} // namespace

extern "C" cudaError_t juicer_cuda_build_spatial_dir_cached_log_raw(
    const JuicerCuda::FilmScanRunParams* hParams, float* logRawB, float* logRawG, float* logRawR, void* cudaStreamOpaque) {
    return launch_source(hParams, {}, {{}, {logRawB, logRawG, logRawR}, 0, 0}, static_cast<cudaStream_t>(cudaStreamOpaque));
}

extern "C" cudaError_t juicer_cuda_build_spatial_dir_cached_log_raw_from_camera_film_linear(
    const JuicerCuda::FilmScanRunParams* hParams, JuicerCuda::CameraFilmLinearExposurePlanes cameraFilmLinear, float* logRawB, float* logRawG, float* logRawR, void* cudaStreamOpaque) {
    return launch_source(hParams, cameraFilmLinear, {{}, {logRawB, logRawG, logRawR}, 0, 0}, static_cast<cudaStream_t>(cudaStreamOpaque));
}

extern "C" cudaError_t juicer_cuda_build_spatial_dir(
    const JuicerCuda::FilmScanRunParams* params, JuicerCuda::SpatialDirBuildRequest request) {
    const auto& p = request.planes;
    const bool single = !p.rawCorrectionC && !p.rawCorrectionM;
    if (!params || !p.rawCorrectionY || (!single && (!p.rawCorrectionM || !p.rawCorrectionC)) ||
        !p.filteredCorrectionC || !p.filteredCorrectionM || !p.filteredCorrectionY ||
        !p.filterTemp || (p.filterTempC && !p.filterTempM) || request.bandSamples <= 0 ||
        (single && (p.filterTempM || p.logRawB || p.logRawG || p.logRawR))) {
        return cudaErrorInvalidValue;
    }
    auto* const stream = static_cast<cudaStream_t>(request.streamOpaque);
    JuicerCuda::DirSpread spread{params->width, params->height, {}, request.carry, request.bandSamples, params->scanStage.scanErrorFlag, stream};
    std::copy_n(request.parts, 4, spread.parts);
    float* const results[]{p.filteredCorrectionC, p.filteredCorrectionM, p.filteredCorrectionY};
    float* const work[]{p.filterTemp, p.filterTempM, p.filterTempC};
    const int workCount = 1 + (p.filterTempM != nullptr) + (p.filterTempC != nullptr);
    JuicerCuda::DirSource source{{single ? p.rawCorrectionY : p.rawCorrectionC, p.rawCorrectionM, p.rawCorrectionY},
                                 {p.logRawB, p.logRawG, p.logRawR},
                                 0,
                                 single ? 1 : 3};
    JuicerCuda::DirPlanes receivers[3]{};
    for (int receiver = 0; receiver < 3; ++receiver) {
        if (single || !receiver) {
            source.first = receiver;
            if (const auto status = launch_source(params, request.cameraFilmLinear, source, stream); status != cudaSuccess) {
                return status;
            }
#if defined(JUICER_TEST_SEAMS)
            JuicerTest::observe_dir_source(spread.fault, single ? receiver : -1, stream);
#endif
        }
#if defined(JUICER_TEST_SEAMS)
        for (const auto& part : spread.parts) {
            if (part.participating && part.filter == JuicerCuda::DirFilter::Wide) {
                JuicerTest::observe_wide_receiver({single ? 1 : 3, workCount}, part.reduced ? JuicerTest::DirGrid::Half : JuicerTest::DirGrid::Full);
            }
        }
#endif
        receivers[receiver] = {source.raw[single ? 0 : receiver], work[receiver % workCount], results[receiver]};
        if (workCount < 3) {
            if (const auto status = JuicerCuda::spread_dir(spread, receiver, receivers[receiver]); status != cudaSuccess) {
                return status;
            }
        }
    }
    return workCount == 3 ? JuicerCuda::spread_dir(spread, receivers) : cudaSuccess;
}
