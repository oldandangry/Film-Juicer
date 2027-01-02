#pragma once

#include "Cuda/Film/DirDensity.cuh"

#if defined(JUICER_TEST_SEAMS)
#include "picture_probe.cuh"
#endif

namespace JuicerCuda {
    __device__ __forceinline__ DirFilm dir_film(const FilmDevelopPayload& dev) {
        return {dev.densR.x, {dev.densR.y, dev.densG.y, dev.densB.y}, dev.densR.n, dev.gammaFactorR};
    }

    __device__ __forceinline__ void develop_spread(const FilmDevelopPayload& dev, const float logBgr[3], std::size_t pixel, int* fault, float densityCmy[3]) {
        // The three arrivals may become this pixel's three density stores.
        const auto& spread = dev.spatialDir;
        const float arrival[3]{spread.filteredCorrectionC[pixel], spread.filteredCorrectionM[pixel], spread.filteredCorrectionY[pixel]};
        develop_dir(dir_film(dev), dev.dir, logBgr, fault, densityCmy, arrival);
#if defined(JUICER_TEST_SEAMS)
        JuicerTest::record_density(pixel, {logBgr, arrival, densityCmy});
#endif
    }

    template <bool FromCarrier = false, typename Params>
    __device__ __forceinline__ void load_spatial_dir_log_raw_for_final_develop_device(
        const Params& params,
        std::size_t pixelIndex,
        const float* rgbIn,
        float logE_raw[3]) {
        const JuicerCuda::FilmDevelopPayload& dev = params.filmDevelop;
        int cachedLogRawMask = 0;
        if (dev.spatialDir.logRawB) {
            logE_raw[0] = ldg_f(dev.spatialDir.logRawB + pixelIndex);
            cachedLogRawMask |= kJuicerLogRawMaskB;
        }
        if (dev.spatialDir.logRawG) {
            logE_raw[1] = ldg_f(dev.spatialDir.logRawG + pixelIndex);
            cachedLogRawMask |= kJuicerLogRawMaskG;
        }
        if (dev.spatialDir.logRawR) {
            logE_raw[2] = ldg_f(dev.spatialDir.logRawR + pixelIndex);
            cachedLogRawMask |= kJuicerLogRawMaskR;
        }
        const int missingLogRawMask = kJuicerLogRawMaskBgr & ~cachedLogRawMask;
        if (missingLogRawMask == 0) {
            return;
        }

        if constexpr (FromCarrier) {
            float corrected[3]{rgbIn[0], rgbIn[1], rgbIn[2]};
            apply_film_route_correction_device(params, corrected);
            float carrierLog[3]{};
            compute_logE_raw_from_film_raw_device(params, corrected, carrierLog);
            for (int channel = 0; channel < 3; ++channel) {
                if ((missingLogRawMask & (1 << channel)) != 0) {
                    logE_raw[channel] = carrierLog[channel];
                }
            }
        } else {
            compute_logE_raw_selected_device(params, rgbIn, missingLogRawMask, logE_raw);
        }
    }

    template <bool FromCarrier = false, typename Params>
    __device__ __forceinline__ void compute_capture_film_density_device(
        const Params& params,
        std::size_t pixel,
        const float rgbIn[3],
        float densityCmy[3]) {
        const JuicerCuda::FilmDevelopPayload& dev = params.filmDevelop;
        float logBgr[3]{};
        if (dev.spatialDir.active) {
            load_spatial_dir_log_raw_for_final_develop_device<FromCarrier>(params, pixel, rgbIn, logBgr);
#if defined(JUICER_TEST_SEAMS)
            // Ramp exposures also replace recomputation, leaving the actual
            // cached lanes untouched so a bad cache read remains visible.
            const auto& logs = dev.spatialDir;
            JuicerTest::supply_exposure(pixel, logBgr, (!logs.logRawB ? 1 : 0) | (!logs.logRawG ? 2 : 0) | (!logs.logRawR ? 4 : 0));
#endif
            develop_spread(dev, logBgr, pixel, params.scanStage.scanErrorFlag, densityCmy);
            return;
        }
        if constexpr (FromCarrier) {
            float corrected[3]{rgbIn[0], rgbIn[1], rgbIn[2]};
            apply_film_route_correction_device(params, corrected);
            compute_logE_raw_from_film_raw_device(params, corrected, logBgr);
        } else {
            compute_logE_raw_device(params, rgbIn, logBgr);
        }
#if defined(JUICER_TEST_SEAMS)
        JuicerTest::supply_exposure(pixel, logBgr);
#endif
        if (dev.dir.active) {
            develop_dir(dir_film(dev), dev.dir, logBgr, params.scanStage.scanErrorFlag, densityCmy, nullptr);
        } else {
            densityCmy[0] = read_finished_film(dev.densR, logBgr[2], dev.gammaFactorR).density;
            densityCmy[1] = read_finished_film(dev.densG, logBgr[1], dev.gammaFactorG).density;
            densityCmy[2] = read_finished_film(dev.densB, logBgr[0], dev.gammaFactorB).density;
        }
#if defined(JUICER_TEST_SEAMS)
        JuicerTest::record_density(pixel, {logBgr, nullptr, densityCmy});
#endif
    }
} // namespace JuicerCuda
