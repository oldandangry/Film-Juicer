// Cuda/JuicerCudaDeviceHelpers.cuh
// Shared CUDA device helpers for the film, scan, validation, and auto-exposure paths.
#pragma once

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "Cuda/Film/FilmTables.cuh"
#include "Cuda/JuicerCudaPayloads.h"
#include "juicer_cuda_api.h"

static __device__ __forceinline__ bool device_isfinite(float v) {
    return isfinite(v);
}

static __device__ __forceinline__ float device_sanitize_channel(float v) {
    return device_isfinite(v) ? v : 0.0f;
}

static __device__ __forceinline__ float device_sanitize_nonneg(float v) {
    return device_isfinite(v) ? fmaxf(0.0f, v) : 0.0f;
}

static __device__ __forceinline__ float ldg_f(const float* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)
    return __ldg(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ float sample_density_at_logE_device(
    const JuicerCuda::DeviceCurveView& curve,
    float logE,
    float gammaFactor) {
    if (!device_isfinite(logE)) {
        return nanf("");
    }

    const float xq = logE * gammaFactor;
    const int domainBegin = curve.domainBegin;
    const int domainEnd = curve.domainEnd;

    const float xmin = ldg_f(curve.x + domainBegin);
    const float xmax = ldg_f(curve.x + domainEnd);
    if (!(xmax >= xmin)) {
        return ldg_f(curve.y + domainBegin);
    }

    if (xq <= xmin) {
        return ldg_f(curve.y + domainBegin);
    }
    if (xq >= xmax) {
        return ldg_f(curve.y + domainEnd);
    }

    int left = domainBegin + 1;
    int right = domainEnd;
    int i1 = domainEnd + 1;
    while (left <= right) {
        const int mid = left + ((right - left) >> 1);
        const float xm = ldg_f(curve.x + mid);
        if (xq < xm) {
            i1 = mid;
            right = mid - 1;
        } else {
            left = mid + 1;
        }
    }
    if (i1 > domainEnd) {
        return ldg_f(curve.y + domainEnd);
    }

    const int i0 = i1 - 1;
    const float x0 = ldg_f(curve.x + i0);
    const float x1 = ldg_f(curve.x + i1);
    const float y0 = ldg_f(curve.y + i0);
    const float y1 = ldg_f(curve.y + i1);

    const float denom = x1 - x0;
    if (!(denom > 0.0f) || !device_isfinite(denom)) {
        return y0;
    }

    const float t = (xq - x0) / denom;
    return y0 + t * (y1 - y0);
}

struct ChromaticAdaptationDeviceInput {
    const float* xyz = nullptr;
    const float* sourceWhiteXYZ = nullptr;
    const float* destinationWhiteXYZ = nullptr;
};

struct InputCctfDecodingDevice {
    std::uint32_t inputColorSpaceIndex = FJ_INPUT_DWG;
    int applyCctfDecoding = 0;
};

static __device__ __forceinline__ void mul3(const float m[9], const float v[3], float dst[3]) {
    dst[0] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
    dst[1] = m[3] * v[0] + m[4] * v[1] + m[5] * v[2];
    dst[2] = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
}

static __device__ __forceinline__ void chromatic_adapt_XYZ_CAT02_device(
    ChromaticAdaptationDeviceInput input,
    float outXYZ[3]) {
    const float M[9] = {
        0.7328000f, 0.4296000f, -0.1624000f, -0.7036000f, 1.6975000f, 0.0061000f, 0.0030000f, 0.0136000f, 0.9834000f};
    const float M_inv[9] = {
        1.0961238f, -0.2788690f, 0.1827452f, 0.4543690f, 0.4735332f, 0.0720978f, -0.0096276f, -0.0056980f, 1.0153256f};

    float srcWhite[3] = {
        device_sanitize_nonneg(input.sourceWhiteXYZ[0]),
        device_sanitize_nonneg(input.sourceWhiteXYZ[1]),
        device_sanitize_nonneg(input.sourceWhiteXYZ[2])};
    float dstWhite[3] = {
        device_sanitize_nonneg(input.destinationWhiteXYZ[0]),
        device_sanitize_nonneg(input.destinationWhiteXYZ[1]),
        device_sanitize_nonneg(input.destinationWhiteXYZ[2])};

    const float srcY = (srcWhite[1] > 0.0f) ? srcWhite[1] : 1.0f;
    const float dstY = (dstWhite[1] > 0.0f) ? dstWhite[1] : 1.0f;
    const float srcScale = 1.0f / srcY;
    const float dstScale = 1.0f / dstY;
    srcWhite[0] *= srcScale;
    srcWhite[1] = 1.0f;
    srcWhite[2] *= srcScale;
    dstWhite[0] *= dstScale;
    dstWhite[1] = 1.0f;
    dstWhite[2] *= dstScale;

    float srcLMS[3];
    float dstLMS[3];
    float XYZ_LMS[3];
    mul3(M, srcWhite, srcLMS);
    mul3(M, dstWhite, dstLMS);
    mul3(M, input.xyz, XYZ_LMS);

    const float scale0 = (srcLMS[0] > 1e-6f) ? (dstLMS[0] / srcLMS[0]) : 1.0f;
    const float scale1 = (srcLMS[1] > 1e-6f) ? (dstLMS[1] / srcLMS[1]) : 1.0f;
    const float scale2 = (srcLMS[2] > 1e-6f) ? (dstLMS[2] / srcLMS[2]) : 1.0f;

    float adaptedLMS[3] = {
        scale0 * XYZ_LMS[0],
        scale1 * XYZ_LMS[1],
        scale2 * XYZ_LMS[2]};
    mul3(M_inv, adaptedLMS, outXYZ);
}

static __device__ __forceinline__ float decode_bt2020_channel_device(float v) {
    const float x = fmaxf(0.0f, device_sanitize_channel(v));
    constexpr float a = 1.09929681f;
    constexpr float threshold = 0.0812428791f;
    if (x < threshold) {
        return x / 4.5f;
    }
    return powf((x + (a - 1.0f)) / a, 1.0f / 0.45f);
}

static __device__ __forceinline__ float decode_srgb_channel_device(float v) {
    const float x = fmaxf(0.0f, device_sanitize_channel(v));
    constexpr float threshold = 0.04045f;
    if (x <= threshold) {
        return x / 12.92f;
    }
    return powf((x + 0.055f) / 1.055f, 2.4f);
}

// Camera log curves use normalised host codes, including extended range.
// Keep branch tests and the exponent in double precision at the curve knees.
static __device__ __forceinline__ float decode_input_channel_device(InputCctfDecodingDevice config, float channel) {
    const double code = static_cast<double>(device_sanitize_channel(channel));
    switch (config.inputColorSpaceIndex) {
        case FJ_INPUT_BT2020:
            return decode_bt2020_channel_device(channel);
        case FJ_INPUT_SRGB_REC709:
            return decode_srgb_channel_device(channel);
        case FJ_INPUT_DWG_INTERMEDIATE:
            return static_cast<float>(code <= 0.02740668 ? code / 10.44426855 : exp2(code / 0.07329248 - 7.0) - 0.0075);
        case FJ_INPUT_ACESCCT:
            return static_cast<float>(code <= 0.155251141552511 ? (code - 0.0729055341958355) / 10.5402377416545 : exp2(code * 17.52 - 9.72));
        case FJ_INPUT_SGAMUT3_CINE_SLOG3:
            return static_cast<float>(code >= 171.2102946929 / 1023.0
                                          ? pow(10.0, (code * 1023.0 - 420.0) / 261.5) * 0.19 - 0.01
                                          : (code * 1023.0 - 95.0) * 0.01125 / (171.2102946929 - 95.0));
        case FJ_INPUT_ARRI_LOGC3:
            // SUP 3.x, EI 800, linear scene exposure factor.
            return static_cast<float>(code > 5.367655 * 0.010591 + 0.092809
                                          ? (pow(10.0, (code - 0.385537) / 0.247190) - 0.052272) / 5.555556
                                          : (code - 0.092809) / 5.367655);
        case FJ_INPUT_ARRI_LOGC4:
            return static_cast<float>(code >= 0.0
                                          ? (exp2(14.0 * ((code * 1023.0 - 95.0) / 928.0) + 6.0) - 64.0) * 117.45 / 262128.0
                                          : code * 0.1135972086105891 - 0.01805699611991131);
        case FJ_INPUT_REC709_GAMMA24:
            return static_cast<float>(copysign(pow(fabs(code), 2.4), code));
        case FJ_INPUT_DWG:
        case FJ_INPUT_ACES2065_1:
        default:
            return device_sanitize_channel(channel);
    }
}

static __device__ __forceinline__ void apply_input_cctf_decoding_device(
    InputCctfDecodingDevice config,
    const float inRgb[3],
    float outRgb[3]) {
    for (int i = 0; i < 3; ++i) {
        outRgb[i] = config.applyCctfDecoding ? decode_input_channel_device(config, inRgb[i]) : device_sanitize_channel(inRgb[i]);
    }
}

static __device__ __forceinline__ void mat3_mul9_device(const float m[9], const float v[3], float out[3]) {
    out[0] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
    out[1] = m[3] * v[0] + m[4] * v[1] + m[5] * v[2];
    out[2] = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
}

static __device__ __forceinline__ void tri2quad_device(float tx, float ty, float& qx, float& qy) {
    const float denom = fmaxf(1.0f - tx, 1e-10f);
    float x = (1.0f - tx);
    x = x * x;
    const float y = ty / denom;
    qx = fminf(1.0f, fmaxf(0.0f, x));
    qy = fminf(1.0f, fmaxf(0.0f, y));
}

static __device__ __forceinline__ float film_tc_lut_at(
    const float* JUICER_RESTRICT lut,
    int N,
    int x,
    int y,
    int c) {
    const std::size_t idx = (static_cast<std::size_t>(x) * static_cast<std::size_t>(N) + static_cast<std::size_t>(y)) * 4u + static_cast<std::size_t>(c);
    return ldg_f(lut + idx);
}

static __device__ __forceinline__ int reflect_index_device(int idx, int size) {
    if (size <= 1) {
        return 0;
    }
    if (idx < 0) {
        return -idx;
    }
    if (idx >= size) {
        return 2 * (size - 1) - idx;
    }
    return idx;
}

static __device__ __forceinline__ float mitchell_weight_device(float t) {
    constexpr float B = 1.0f / 3.0f;
    constexpr float C = 1.0f / 3.0f;
    const float x = fabsf(t);
    if (x < 1.0f) {
        return (1.0f / 6.0f) * ((12.0f - 9.0f * B - 6.0f * C) * x * x * x + (-18.0f + 12.0f * B + 6.0f * C) * x * x + (6.0f - 2.0f * B));
    } else if (x < 2.0f) {
        return (1.0f / 6.0f) * ((-B - 6.0f * C) * x * x * x + (6.0f * B + 30.0f * C) * x * x + (-12.0f * B - 48.0f * C) * x + (8.0f * B + 24.0f * C));
    }
    return 0.0f;
}

static __device__ __forceinline__ void film_tc_cubic_coordinate_device(
    float normalized,
    int size,
    int& base,
    float& fraction) {
    const float coordinate =
        fminf(1.0f, fmaxf(0.0f, normalized)) * static_cast<float>(size - 1);
    if (coordinate >= static_cast<float>(size - 1)) {
        base = size - 2;
        fraction = 1.0f;
        return;
    }
    base = static_cast<int>(floorf(coordinate));
    fraction = coordinate - static_cast<float>(base);
}

static __device__ __forceinline__ float sample_film_tc_lut_cubic_device(
    const float* JUICER_RESTRICT lut,
    int size,
    int channel, // NOLINT(bugprone-easily-swappable-parameters) Select the TC channel before interpolating on the C and M axes.
    float tcC,
    float tcM) {
    int cBase = 0;
    int mBase = 0;
    float cFraction = 0.0f;
    float mFraction = 0.0f;
    film_tc_cubic_coordinate_device(tcC, size, cBase, cFraction);
    film_tc_cubic_coordinate_device(tcM, size, mBase, mFraction);

    const float wc[4] = {
        mitchell_weight_device(cFraction + 1.0f),
        mitchell_weight_device(cFraction),
        mitchell_weight_device(cFraction - 1.0f),
        mitchell_weight_device(cFraction - 2.0f)};
    const float wm[4] = {
        mitchell_weight_device(mFraction + 1.0f),
        mitchell_weight_device(mFraction),
        mitchell_weight_device(mFraction - 1.0f),
        mitchell_weight_device(mFraction - 2.0f)};

    float value = 0.0f;
    float weightSum = 0.0f;
    for (int dc = 0; dc < 4; ++dc) {
        const int c = reflect_index_device(cBase - 1 + dc, size);
        for (int dm = 0; dm < 4; ++dm) {
            const int m = reflect_index_device(mBase - 1 + dm, size);
            const float weight = wc[dc] * wm[dm];
            weightSum += weight;
            value += weight * film_tc_lut_at(lut, size, c, m, channel);
        }
    }
    return weightSum != 0.0f ? value / weightSum : 0.0f;
}

static __device__ __forceinline__ void convert_input_to_sRGB_device(
    const JuicerCuda::FilmRawPayload& cfg,
    const float rgbIn[3],
    float rgbSRGB[3]) {
    float linear[3];
    InputCctfDecodingDevice decoding{};
    decoding.inputColorSpaceIndex = cfg.inputColorSpaceIndex;
    decoding.applyCctfDecoding = cfg.applyCctfDecoding;
    apply_input_cctf_decoding_device(decoding, rgbIn, linear);

    float XYZ[3];
    mat3_mul9_device(cfg.inputRGBToXYZ, linear, XYZ);

    const float* xyzPtr = XYZ;
    float adapted[3];
    if (cfg.applyInputChromaticAdapt) {
        mat3_mul9_device(cfg.inputXYZAdapt, XYZ, adapted);
        xyzPtr = adapted;
    }

    float srgb[3];
    mat3_mul9_device(cfg.xyzToLinearSrgb, xyzPtr, srgb);

    rgbSRGB[0] = device_isfinite(srgb[0]) ? srgb[0] : 0.0f;
    rgbSRGB[1] = device_isfinite(srgb[1]) ? srgb[1] : 0.0f;
    rgbSRGB[2] = device_isfinite(srgb[2]) ? srgb[2] : 0.0f;
}

static __device__ __forceinline__ void convert_input_to_working_xyz_device(
    const JuicerCuda::FilmRawPayload& cfg,
    const float rgbIn[3],
    float workingXYZ[3]) {
    float linear[3];
    InputCctfDecodingDevice decoding{};
    decoding.inputColorSpaceIndex = cfg.inputColorSpaceIndex;
    decoding.applyCctfDecoding = cfg.applyCctfDecoding;
    apply_input_cctf_decoding_device(decoding, rgbIn, linear);

    float inputXYZ[3];
    mat3_mul9_device(cfg.inputRGBToXYZ, linear, inputXYZ);

    if (cfg.applyInputChromaticAdapt) {
        mat3_mul9_device(cfg.inputXYZAdapt, inputXYZ, workingXYZ);
    } else {
        workingXYZ[0] = inputXYZ[0];
        workingXYZ[1] = inputXYZ[1];
        workingXYZ[2] = inputXYZ[2];
    }

    workingXYZ[0] = device_sanitize_channel(workingXYZ[0]);
    workingXYZ[1] = device_sanitize_channel(workingXYZ[1]);
    workingXYZ[2] = device_sanitize_channel(workingXYZ[2]);
}

static __device__ __forceinline__ void film_tc_layer_exposures_device(
    const float workingXYZ[3],
    const float* JUICER_RESTRICT filmTcLut,
    int filmTcLutExtent,
    float E_out[3]) {
    if (!E_out) {
        return;
    }
    if (!filmTcLut || filmTcLutExtent != JuicerCuda::kFilmTcLutExtent) {
        E_out[0] = E_out[1] = E_out[2] = 0.0f;
        return;
    }

    const float XYZ[3] = {
        device_sanitize_channel(workingXYZ[0]),
        device_sanitize_channel(workingXYZ[1]),
        device_sanitize_channel(workingXYZ[2])};

    const float sumXYZ = XYZ[0] + XYZ[1] + XYZ[2];
    const float denom = fmaxf(sumXYZ, 1e-10f);

    const float x = XYZ[0] / denom;
    const float y = XYZ[1] / denom;

    float qx, qy;
    tri2quad_device(x, y, qx, qy);

    const float r = sample_film_tc_lut_cubic_device(
        filmTcLut,
        filmTcLutExtent,
        0,
        qx,
        qy);
    const float g = sample_film_tc_lut_cubic_device(
        filmTcLut,
        filmTcLutExtent,
        1,
        qx,
        qy);
    const float b = sample_film_tc_lut_cubic_device(
        filmTcLut,
        filmTcLutExtent,
        2,
        qx,
        qy);

    const float rSafe = device_isfinite(r) ? r : 0.0f;
    const float gSafe = device_isfinite(g) ? g : 0.0f;
    const float bSafe = device_isfinite(b) ? b : 0.0f;

    // lutIntegrated stores R,G,B; map to E_out order B,G,R.
    E_out[0] = device_sanitize_channel(sumXYZ * bSafe);
    E_out[1] = device_sanitize_channel(sumXYZ * gSafe);
    E_out[2] = device_sanitize_channel(sumXYZ * rSafe);
}

static __device__ void mallett_layer_exposures_device(
    const float rgbSRGB[3],
    const float* JUICER_RESTRICT mallettBasis,
    const float* JUICER_RESTRICT illum,
    int K,
    const float* JUICER_RESTRICT sensB,
    const float* JUICER_RESTRICT sensG,
    const float* JUICER_RESTRICT sensR,
    float E_out[3]) {
    if (!E_out) {
        return;
    }
    if (!rgbSRGB || !mallettBasis || !illum || !sensB || !sensG || !sensR || K <= 0) {
        E_out[0] = E_out[1] = E_out[2] = 0.0f;
        return;
    }

    const float r = fmaxf(0.0f, device_sanitize_channel(rgbSRGB[0]));
    const float g = fmaxf(0.0f, device_sanitize_channel(rgbSRGB[1]));
    const float b = fmaxf(0.0f, device_sanitize_channel(rgbSRGB[2]));

    float E_b = 0.0f;
    float E_g = 0.0f;
    float E_r = 0.0f;

    for (int i = 0; i < K; ++i) {
        const float illumI = ldg_f(illum + i);
        const std::ptrdiff_t basisOffset = static_cast<std::ptrdiff_t>(i) * 3;
        const float b0 = ldg_f(mallettBasis + basisOffset);
        const float b1 = ldg_f(mallettBasis + basisOffset + 1);
        const float b2 = ldg_f(mallettBasis + basisOffset + 2);
        const float spd = (r * b0 + g * b1 + b * b2) * illumI;
        if (!device_isfinite(spd)) {
            continue;
        }
        const float sb = ldg_f(sensB + i);
        const float sg = ldg_f(sensG + i);
        const float sr = ldg_f(sensR + i);
        if (isfinite(sb)) {
            E_b += spd * sb;
        }
        if (isfinite(sg)) {
            E_g += spd * sg;
        }
        if (isfinite(sr)) {
            E_r += spd * sr;
        }
    }

    E_out[0] = device_isfinite(E_b) ? fmaxf(0.0f, E_b) : 0.0f;
    E_out[1] = device_isfinite(E_g) ? fmaxf(0.0f, E_g) : 0.0f;
    E_out[2] = device_isfinite(E_r) ? fmaxf(0.0f, E_r) : 0.0f;
}

static __device__ __forceinline__ void reconstruct_film_raw_device(
    const JuicerCuda::FilmRawPayload& config,
    const JuicerCuda::FilmReconstructionPayload& reconstruction,
    const float rgbIn[3],
    float filmRaw[3]) {
    switch (config.rgbToRawMethod) {
        case JuicerCuda::kFilmRawMethodHanatos2025:
        case JuicerCuda::kFilmRawMethodArctic2026beta04:
        case JuicerCuda::kFilmRawMethodAthanor2027: {
            float workingXYZ[3] = {};
            convert_input_to_working_xyz_device(config, rgbIn, workingXYZ);
            film_tc_layer_exposures_device(
                workingXYZ,
                reconstruction.filmTcLut,
                reconstruction.filmTcLutExtent,
                filmRaw);
            return;
        }
        case JuicerCuda::kFilmRawMethodMallett2019: {
            float rgbSRGB[3] = {};
            convert_input_to_sRGB_device(config, rgbIn, rgbSRGB);
            mallett_layer_exposures_device(
                rgbSRGB,
                reconstruction.mallettBasis,
                reconstruction.tablesIllum,
                reconstruction.tablesK,
                reconstruction.sensB.y,
                reconstruction.sensG.y,
                reconstruction.sensR.y,
                filmRaw);
            for (int channel = 0; channel < 3; ++channel) {
                filmRaw[channel] = fmaxf(
                    0.0f,
                    filmRaw[channel] * config.mallettGreenMidgrayScale);
            }
            return;
        }
        default:
            // pack_film_payloads rejects unknown methods before launch. Leave filmRaw untouched.
            return;
    }
}

template <bool ApplyRouteCorrection, typename Params>
static __device__ __forceinline__ void compute_film_linear_exposure_device(
    const Params& params,
    const float rgbIn[3],
    float filmRaw[3]) {
    const JuicerCuda::FilmExposurePayload& expose = params.filmExpose;
    reconstruct_film_raw_device(
        params.filmRaw,
        expose.reconstruction,
        rgbIn,
        filmRaw);

    float autoExposureScale = 1.0f;
    if (expose.exposureScaleDevice) {
        const float deviceScale = *expose.exposureScaleDevice;
        if (isfinite(deviceScale) && deviceScale > 0.0f) {
            autoExposureScale = deviceScale;
        }
    }
    float exposureScale = autoExposureScale * expose.manualExposureScale;
    if constexpr (ApplyRouteCorrection) {
        exposureScale *= expose.routeCorrectionScale;
    }
    exposureScale =
        isfinite(exposureScale) && exposureScale > 0.0f ? exposureScale : 1.0f;
    for (int channel = 0; channel < 3; ++channel) {
        filmRaw[channel] = fmaxf(0.0f, filmRaw[channel] * exposureScale);
    }
}

template <typename Params>
static __device__ __forceinline__ void compute_camera_film_linear_exposure_device(
    const Params& params,
    const float rgbIn[3],
    float filmRaw[3]) {
    compute_film_linear_exposure_device<false>(params, rgbIn, filmRaw);
}

template <typename Params>
static __device__ __forceinline__ void apply_film_route_correction_device(
    const Params& params,
    float filmRaw[3]) {
    const float routeCorrectionScale = params.filmExpose.routeCorrectionScale;
    for (int i = 0; i < 3; ++i) {
        filmRaw[i] = fmaxf(0.0f, filmRaw[i] * routeCorrectionScale);
    }
}

template <typename Params>
static __device__ __forceinline__ void compute_film_raw_device(
    const Params& params,
    const float rgbIn[3],
    float filmRaw[3]) {
    compute_film_linear_exposure_device<true>(params, rgbIn, filmRaw);
}

template <typename Params>
static __device__ __forceinline__ void compute_logE_raw_from_film_raw_device(
    const Params& params,
    const float filmRaw[3],
    float logE_raw[3]) {
    (void)params;
    constexpr float kLogEps = 1e-10f;
    logE_raw[0] = log10f(fmaxf(filmRaw[0], 0.0f) + kLogEps);
    logE_raw[1] = log10f(fmaxf(filmRaw[1], 0.0f) + kLogEps);
    logE_raw[2] = log10f(fmaxf(filmRaw[2], 0.0f) + kLogEps);
}

template <typename Params>
static __device__ __forceinline__ void compute_logE_raw_device(
    const Params& params,
    const float rgbIn[3],
    float logE_raw[3]) {
    float filmRaw[3] = {0.0f, 0.0f, 0.0f};
    compute_film_raw_device(params, rgbIn, filmRaw);
    compute_logE_raw_from_film_raw_device(params, filmRaw, logE_raw);
}

static constexpr int kJuicerLogRawMaskB = 0x1;
static constexpr int kJuicerLogRawMaskG = 0x2;
static constexpr int kJuicerLogRawMaskR = 0x4;
static constexpr int kJuicerLogRawMaskBgr =
    kJuicerLogRawMaskB | kJuicerLogRawMaskG | kJuicerLogRawMaskR;

template <typename Params>
static __device__ __forceinline__ void compute_logE_raw_selected_device(
    const Params& params,
    const float rgbIn[3],
    int channelMask,
    float logE_raw[3]) {
    channelMask &= kJuicerLogRawMaskBgr;
    if (channelMask == 0) {
        return;
    }
    float fullLogRaw[3] = {0.0f, 0.0f, 0.0f};
    compute_logE_raw_device(params, rgbIn, fullLogRaw);
    if (channelMask & kJuicerLogRawMaskB) {
        logE_raw[0] = fullLogRaw[0];
    }
    if (channelMask & kJuicerLogRawMaskG) {
        logE_raw[1] = fullLogRaw[1];
    }
    if (channelMask & kJuicerLogRawMaskR) {
        logE_raw[2] = fullLogRaw[2];
    }
}

static __device__ __forceinline__ float density_to_light_sample_agx_device(float density, float illuminant) {
    constexpr float kLog2Of10 = 3.32192809488736234787f;
    const float transmitted = exp2f(-density * kLog2Of10) * illuminant;
    return isnan(transmitted) ? 0.0f : transmitted;
}

struct PrintWavelength {
    float4 dyeAndBaseDensity;
    float4 sensitivityAndIlluminant;
};

static __host__ __device__ inline bool valid_print_spectrum(const JuicerCuda::PrintExposePayload& expose) {
    const int count = expose.printIllumK;
    return count > 0 && expose.printIllumFiltered && expose.negTables.K == count &&
           expose.negTables.epsC && expose.negTables.epsM && expose.negTables.epsY &&
           expose.negTables.baseDensityMin && expose.printSensC.y &&
           expose.printSensM.y && expose.printSensY.y &&
           expose.printSensC.n >= count && expose.printSensM.n >= count && expose.printSensY.n >= count;
}

template <bool ShareSpectrum = false>
static __device__ __forceinline__ bool print_spectral_integrate_device(
    const JuicerCuda::PrintExposePayload& expose,
    const float D_cmy[3],
    float rawPrint[3],
    const PrintWavelength* spectrum = nullptr) {
    if (!D_cmy || !rawPrint) {
        return false;
    }

    if (!ShareSpectrum && !valid_print_spectrum(expose)) {
        rawPrint[0] = rawPrint[1] = rawPrint[2] = 0.0f;
        return false;
    }

    float accumC = 0.0f;
    float accumM = 0.0f;
    float accumY = 0.0f;
    for (int i = 0; i < expose.printIllumK; ++i) {
        float4 sensitivity;
        if constexpr (ShareSpectrum) {
            sensitivity = spectrum[i].sensitivityAndIlluminant;
        } else {
            sensitivity.x = ldg_f(expose.printSensC.y + i);
            sensitivity.y = ldg_f(expose.printSensM.y + i);
            sensitivity.z = ldg_f(expose.printSensY.y + i);
        }

        const bool activeC = !isnan(sensitivity.x);
        const bool activeM = !isnan(sensitivity.y);
        const bool activeY = !isnan(sensitivity.z);
        if (!activeC && !activeM && !activeY) {
            continue;
        }

        float densitySpectral;
        if constexpr (ShareSpectrum) {
            const float4 density = spectrum[i].dyeAndBaseDensity;
            // Vector loads can make the compiler round cyan first. Match scalar Print by
            // rounding magenta first, fusing cyan then yellow and adding the base separately.
            const float magenta = __fmul_rn(D_cmy[1], density.y);
            const float cyanMagenta = __fmaf_rn(D_cmy[0], density.x, magenta);
            densitySpectral = __fadd_rn(__fmaf_rn(D_cmy[2], density.z, cyanMagenta), density.w);
        } else {
            const float baseD = ldg_f(expose.negTables.baseDensityMin + i);
            densitySpectral =
                D_cmy[0] * ldg_f(expose.negTables.epsC + i) +
                D_cmy[1] * ldg_f(expose.negTables.epsM + i) +
                D_cmy[2] * ldg_f(expose.negTables.epsY + i) +
                baseD;
            sensitivity.w = ldg_f(expose.printIllumFiltered + i);
        }

        const float e = density_to_light_sample_agx_device(densitySpectral, sensitivity.w);

        if (activeC) {
            accumC += e * sensitivity.x;
        }
        if (activeM) {
            accumM += e * sensitivity.y;
        }
        if (activeY) {
            accumY += e * sensitivity.z;
        }
    }

    rawPrint[0] = accumC;
    rawPrint[1] = accumM;
    rawPrint[2] = accumY;
    return true;
}

static __device__ __forceinline__ void print_apply_exposure_scale_device(
    const JuicerCuda::PrintExposePayload& expose,
    float rawPrint[3]) {
    if (!rawPrint) {
        return;
    }

    const float expPrint = expose.printExposure;
    const float kMid = expose.printMidgrayFactor;

    rawPrint[0] *= kMid;
    rawPrint[1] *= kMid;
    rawPrint[2] *= kMid;

    const float preflash = expose.printPreflashExposure;
    if (isfinite(preflash) && preflash > 0.0f) {
        rawPrint[0] += expose.printPreflashRaw[0] * preflash;
        rawPrint[1] += expose.printPreflashRaw[1] * preflash;
        rawPrint[2] += expose.printPreflashRaw[2] * preflash;
    }

    rawPrint[0] *= expPrint;
    rawPrint[1] *= expPrint;
    rawPrint[2] *= expPrint;

    const float routeCorrectionScale = expose.routeCorrectionScale;
    rawPrint[0] *= routeCorrectionScale;
    rawPrint[1] *= routeCorrectionScale;
    rawPrint[2] *= routeCorrectionScale;
}

static __device__ __forceinline__ bool print_inner_raw_device(
    const JuicerCuda::PrintExposePayload& expose,
    const float filmDensityCmy[3],
    float innerRaw[3],
    float filmTransmittance) {
    if (!print_spectral_integrate_device(
            expose,
            filmDensityCmy,
            innerRaw)) {
        return false;
    }

    if (filmTransmittance != 1.0f) {
        innerRaw[0] *= filmTransmittance;
        innerRaw[1] *= filmTransmittance;
        innerRaw[2] *= filmTransmittance;
    }
    innerRaw[0] *= expose.printMidgrayFactor;
    innerRaw[1] *= expose.printMidgrayFactor;
    innerRaw[2] *= expose.printMidgrayFactor;
    if (expose.printPreflashExposure > 0.0f) {
        innerRaw[0] +=
            expose.printPreflashRaw[0] * expose.printPreflashExposure;
        innerRaw[1] +=
            expose.printPreflashRaw[1] * expose.printPreflashExposure;
        innerRaw[2] +=
            expose.printPreflashRaw[2] * expose.printPreflashExposure;
    }
    return true;
}

static __device__ __forceinline__ void print_linear_for_diffusion_device(
    const JuicerCuda::PrintExposePayload& expose,
    const float innerRaw[3],
    float linearForDiffusion[3]) {
    constexpr float kLogEps = 1e-10f;
    const float outerScale =
        expose.printExposure * expose.routeCorrectionScale;
    linearForDiffusion[0] =
        (fmaxf(innerRaw[0], 0.0f) + kLogEps) * outerScale;
    linearForDiffusion[1] =
        (fmaxf(innerRaw[1], 0.0f) + kLogEps) * outerScale;
    linearForDiffusion[2] =
        (fmaxf(innerRaw[2], 0.0f) + kLogEps) * outerScale;
}

static __device__ __forceinline__ void print_log_encode_device(
    const float rawPrint[3],
    float logPrint[3]) {
    if (!rawPrint || !logPrint) {
        return;
    }

    constexpr float kLogEps = 1e-10f;
    logPrint[0] = log10f(rawPrint[0] + kLogEps);
    logPrint[1] = log10f(rawPrint[1] + kLogEps);
    logPrint[2] = log10f(rawPrint[2] + kLogEps);
}

static __device__ __forceinline__ void print_log_encode_diffused_device(
    const float diffusedRaw[3],
    float logPrint[3]) {
    constexpr float kLogEps = 1e-10f;
    logPrint[0] = log10f(fmaxf(diffusedRaw[0], 0.0f) + kLogEps);
    logPrint[1] = log10f(fmaxf(diffusedRaw[1], 0.0f) + kLogEps);
    logPrint[2] = log10f(fmaxf(diffusedRaw[2], 0.0f) + kLogEps);
}

static __device__ __forceinline__ void print_sample_density_curves_device(
    const JuicerCuda::PrintDevelopPayload& develop,
    const float logPrint[3],
    float D_cmy[3]) {
    if (!logPrint || !D_cmy) {
        return;
    }

    D_cmy[0] = sample_density_at_logE_device(develop.printDcC, logPrint[0], 1.0f);
    D_cmy[1] = sample_density_at_logE_device(develop.printDcM, logPrint[1], 1.0f);
    D_cmy[2] = sample_density_at_logE_device(develop.printDcY, logPrint[2], 1.0f);
}

template <bool ShareSpectrum = false>
static __device__ __forceinline__ void apply_print_pipeline_device(
    const JuicerCuda::PrintExposePayload& expose,
    const JuicerCuda::PrintDevelopPayload& develop,
    float D_cmy[3],
    float filmTransmittance,
    [[maybe_unused]] float* capturedCyan = nullptr,
    const PrintWavelength* spectrum = nullptr) {
    if (!expose.active || !D_cmy) {
        return;
    }

    float rawPrint[3] = {0.0f, 0.0f, 0.0f};
    if (!print_spectral_integrate_device<ShareSpectrum>(expose, D_cmy, rawPrint, spectrum)) {
        D_cmy[0] = D_cmy[1] = D_cmy[2] = 0.0f;
        return;
    }

    if (filmTransmittance != 1.0f) {
        rawPrint[0] *= filmTransmittance;
        rawPrint[1] *= filmTransmittance;
        rawPrint[2] *= filmTransmittance;
    }
    print_apply_exposure_scale_device(expose, rawPrint);
    float logPrint[3] = {0.0f, 0.0f, 0.0f};
    print_log_encode_device(rawPrint, logPrint);
    print_sample_density_curves_device(develop, logPrint, D_cmy);
}

static __device__ __forceinline__ void signal_dir_failure_device(
    int* status,
    unsigned int channelMask) {
    if (status && channelMask != 0u) {
        constexpr unsigned int kDirFailure = 1u << 8u;
        atomicOr(
            reinterpret_cast<unsigned int*>(status),
            kDirFailure | ((channelMask & 0x7u) << 9u));
    }
}
