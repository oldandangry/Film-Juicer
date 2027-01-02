#pragma once

#include <cfloat>

#include <cuda_runtime.h>

#include "Cuda/JuicerCudaPayloads.h"

namespace JuicerCuda {
    struct FilmReading {
        float gradedLogExposure;
        float density;
    };

    __device__ __forceinline__ FilmReading read_finished_film(
        const DeviceCurveView& curve, float rawLogExposure, float gamma) {
        const float x = __fmul_rn(rawLogExposure, gamma);
        if (isnan(x)) {
            return {x, x};
        }
        int left = curve.domainBegin;
        int right = curve.domainEnd;
        if (x <= __ldg(curve.x + left)) {
            return {x, __ldg(curve.y + left)};
        }
        if (x >= __ldg(curve.x + right)) {
            return {x, __ldg(curve.y + right)};
        }

        // Keep the last equal interior knot on the left.
        while (right - left > 1) {
            const int mid = left + (right - left) / 2;
            if (x < __ldg(curve.x + mid)) {
                right = mid;
            } else {
                left = mid;
            }
        }
        const float a = __ldg(curve.x + left);
        const float b = __ldg(curve.x + right);
        const float gap = __fsub_rn(b, a);
        float fraction = 0.0f;
        if (gap >= FLT_MIN && isfinite(gap)) {
            fraction = __fdiv_rn(__fsub_rn(x, a), gap);
        } else {
            // Widen the original operands. An infinite knot keeps the lower sample.
            const double span = static_cast<double>(b) - a;
            if (!isinf(span)) {
                fraction = __double2float_rn((static_cast<double>(x) - a) / span);
            }
        }
        const float high = __ldg(curve.y + right);
        if (fraction == 1.0f) {
            return {x, high};
        }
        const float low = __ldg(curve.y + left);
        return {x, __fmaf_rn(fminf(1.0f, fmaxf(0.0f, fraction)), __fsub_rn(high, low), low)};
    }
} // namespace JuicerCuda
