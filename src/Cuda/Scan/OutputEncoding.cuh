#pragma once

#include "Cuda/JuicerCudaDeviceHelpers.cuh"

namespace JuicerCuda {
    __device__ __forceinline__ double clamp01d_device(double v) {
        if (v <= 0.0) {
            return 0.0;
        }
        if (v >= 1.0) {
            return 1.0;
        }
        return v;
    }
    __device__ __forceinline__ float encode_sRGB_device(float v) {
        if (v <= 0.0031308f) {
            return 12.92f * v;
        }
        return 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
    }

    __device__ __forceinline__ float encode_gamma_signed_device(float v, float exponent) {
        const float mag = powf(fabsf(v), exponent);
        return copysignf(mag, v);
    }

    __device__ __forceinline__ float encode_BT2020_device(float v, const JuicerCuda::CctfPayload& cctf) {
        if (v < cctf.b) {
            return v * 4.5f;
        }
        return cctf.a * powf(v, 0.45f) - (cctf.a - 1.0f);
    }

    __device__ __forceinline__ float encode_ProPhoto_device(float v, const JuicerCuda::CctfPayload& cctf) {
        if (v < cctf.linearCutoff) {
            return v * 16.0f;
        }
        return powf(v, cctf.gamma);
    }

    __device__ __forceinline__ float encode_DaVinciIntermediate_device(float v, const JuicerCuda::CctfPayload& cctf) {
        const float linear = fmaxf(0.0f, v);
        if (linear <= cctf.linearCutoff) {
            return linear * cctf.d;
        }
        return (log2f(linear + cctf.a) + cctf.b) * cctf.c;
    }

    __device__ __forceinline__ float encode_channel_device(const JuicerCuda::CctfPayload& cctf, float v) {
        switch (cctf.kind) {
            case 0:
                return v;
            case 1:
                return encode_gamma_signed_device(v, cctf.gamma);
            case 2:
                return encode_sRGB_device(v);
            case 3:
                return encode_BT2020_device(v, cctf);
            case 4:
                return encode_ProPhoto_device(v, cctf);
            case FJ_CCTF_DWG_INTERMEDIATE:
                return encode_DaVinciIntermediate_device(v, cctf);
            case FJ_CCTF_ACESCCT:
                if (v <= cctf.linearCutoff) {
                    return cctf.a * v + cctf.b;
                }
                return (log2f(v) + cctf.c) / cctf.d;
            default:
                return static_cast<float>(clamp01d_device(v));
        }
    }

    __device__ __forceinline__ void apply_output_encoding_device(const JuicerCuda::OutputEncodingPayload& enc, double rgb[3]) {
        if (!rgb) {
            return;
        }

        double linear[3];
        if (enc.inputIsOutputSpace) {
            linear[0] = rgb[0];
            linear[1] = rgb[1];
            linear[2] = rgb[2];
        } else {
            linear[0] =
                static_cast<double>(enc.dwgToOutput[0]) * rgb[0] +
                static_cast<double>(enc.dwgToOutput[1]) * rgb[1] +
                static_cast<double>(enc.dwgToOutput[2]) * rgb[2];
            linear[1] =
                static_cast<double>(enc.dwgToOutput[3]) * rgb[0] +
                static_cast<double>(enc.dwgToOutput[4]) * rgb[1] +
                static_cast<double>(enc.dwgToOutput[5]) * rgb[2];
            linear[2] =
                static_cast<double>(enc.dwgToOutput[6]) * rgb[0] +
                static_cast<double>(enc.dwgToOutput[7]) * rgb[1] +
                static_cast<double>(enc.dwgToOutput[8]) * rgb[2];
        }

        if (enc.mode == OutputEncoding::Mode::Encoded) {
            rgb[0] = encode_channel_device(enc.cctf, static_cast<float>(linear[0]));
            rgb[1] = encode_channel_device(enc.cctf, static_cast<float>(linear[1]));
            rgb[2] = encode_channel_device(enc.cctf, static_cast<float>(linear[2]));
        } else {
            rgb[0] = linear[0];
            rgb[1] = linear[1];
            rgb[2] = linear[2];
        }

        if (enc.mode != OutputEncoding::Mode::UnboundedLinear) {
            rgb[0] = clamp01d_device(rgb[0]);
            rgb[1] = clamp01d_device(rgb[1]);
            rgb[2] = clamp01d_device(rgb[2]);
        }
    }

    __device__ __forceinline__ void signal_scan_error_device(int* flag) {
        if (flag) {
            atomicOr(reinterpret_cast<unsigned int*>(flag), 1u);
        }
    }

    __device__ __forceinline__ bool narrow_scan_rgb_device(const double rgb[3], float scratch[3]) {
        scratch[0] = __double2float_rn(rgb[0]);
        scratch[1] = __double2float_rn(rgb[1]);
        scratch[2] = __double2float_rn(rgb[2]);
        return device_isfinite(scratch[0]) && device_isfinite(scratch[1]) && device_isfinite(scratch[2]);
    }

    __device__ __forceinline__ void write_scan_rgb_device(
        const OutputEncodingPayload& encoding, double rgb[3], float* destination, int* scanErrorFlag) {
        apply_output_encoding_device(encoding, rgb);
        if (encoding.mode == OutputEncoding::Mode::UnboundedLinear) {
            if (!narrow_scan_rgb_device(rgb, destination)) {
                signal_scan_error_device(scanErrorFlag);
                destination[0] = 0.0F;
                destination[1] = 0.0F;
                destination[2] = 0.0F;
            }
            return;
        }
        destination[0] = static_cast<float>(rgb[0]);
        destination[1] = static_cast<float>(rgb[1]);
        destination[2] = static_cast<float>(rgb[2]);
    }

} // namespace JuicerCuda
