#pragma once

#include <cfloat>
#include <type_traits>
#include <cuda_runtime.h>

#include "Cuda/Film/Dir.h"
#include "Cuda/JuicerCudaDeviceHelpers.cuh"

namespace JuicerCuda {
    // Fault bits follow the B/G/R logs, the reverse of the receiver index.
    struct DirFault {
        int* flag;
        unsigned mask;

        __device__ void check(bool valid) const {
            if (!valid) {
                signal_dir_failure_device(flag, mask);
            }
        }
    };

    __device__ inline DirFault dir_fault(int* flag, int receiver) {
        return {flag, 1u << (2 - receiver)};
    }

    // Both x and S use a float interpolation fraction. A query on S keeps its
    // double position through the search and both differences.
    template <typename Axis, typename Sample>
    __device__ inline Sample read_dir(const Axis* axis, const Sample* samples, int count, Axis position) {
        if (isnan(position)) {
            return nanf("");
        }
        int left = 0;
        int right = count - 1;
        if (position <= axis[left]) {
            return samples[left];
        }
        if (position >= axis[right]) {
            return samples[right];
        }
        while (right - left > 1) {
            const int mid = left + (right - left) / 2;
            if (position < axis[mid]) {
                right = mid;
            } else {
                left = mid;
            }
        }
        const double start = axis[left];
        const double span = __dsub_rn(axis[right], start);
        const double distance = __dsub_rn(position, start);
        const float gap = __double2float_rn(span);
        float fraction = 0;
        if (gap >= FLT_MIN && isfinite(gap)) {
            fraction = __fdiv_rn(__double2float_rn(distance), gap);
        } else if (!isinf(span)) {
            fraction = __double2float_rn(__ddiv_rn(distance, span));
        }
        const Sample high = samples[right];
        if (fraction == 1.0f) {
            return high;
        }
        const Sample low = samples[left];
        if constexpr (std::is_same_v<Sample, double>) {
            return __fma_rn(fraction, __dsub_rn(high, low), low);
        } else {
            return __fmaf_rn(fraction, __fsub_rn(high, low), low);
        }
    }

    __device__ inline double dir_hold(const double* table, float share, DirFault fault) {
        if (!isfinite(share)) {
            fault.check(false);
            return nan("");
        }
        const double offset = __dmul_rn(fminf(1, fmaxf(0, share)), 4096.0);
        const int index = min(static_cast<int>(offset), 4095);
        const double low = table[index];
        const double delta = __dsub_rn(table[index + 1], low);
        const double hold = __dadd_rn(low, __dmul_rn(__dsub_rn(offset, index), delta));
        fault.check(isfinite(hold));
        return hold;
    }

    __device__ inline float mix_dir(const DirTables& tables, int receiver, const float donor[3], DirFault fault) {
        const float red = __fmul_rn(donor[0], tables.weights[0][receiver]);
        const float green = __fmul_rn(donor[1], tables.weights[1][receiver]);
        const float blue = __fmul_rn(donor[2], tables.weights[2][receiver]);
        const float share = __fadd_rn(__fadd_rn(red, green), blue);
        fault.check(isfinite(share));
        return share;
    }

    __device__ inline void grade_dir(const DirFilm& film, const float logBgr[3], float gradedRgb[3], int* flag) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            gradedRgb[i] = __fmul_rn(logBgr[2 - i], film.gamma);
            dir_fault(flag, i).check(!isnan(gradedRgb[i]));
        }
    }

    __device__ inline void dir_donors(const DirFilm& film, const DirTables& tables, const float gradedRgb[3], float donor[3], int* flag) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            donor[i] = read_dir(film.axis, tables.shares[i], film.count, gradedRgb[i]);
            dir_fault(flag, i).check(isfinite(donor[i]));
        }
    }

    // Raw planes follow the dyes. A single-plane pass recomputes all donors
    // and selects the requested receiver. The logs always remain ungraded.
    struct DirSource {
        float* raw[3];
        float* logs[3];
        int first;
        int count;
    };

    __device__ inline void store_dir_source(const DirFilm& film, const DirTables& tables, const float logBgr[3], const DirSource& output, std::size_t pixelIndex, int* flag) {
        float graded[3];
        float donor[3];
        grade_dir(film, logBgr, graded, flag);
        dir_donors(film, tables, graded, donor, flag);
        for (int j = 0; j < output.count; ++j) {
            const int receiver = output.first + j;
            output.raw[j][pixelIndex] = mix_dir(tables, receiver, donor, dir_fault(flag, receiver));
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            if (output.logs[i]) {
                output.logs[i][pixelIndex] = logBgr[i];
            }
        }
    }

    __device__ inline float dir_density(const DirFilm& film, int receiver, const DirTables& tables, float graded, int* flag, float arrival) {
        const DirFault fault = dir_fault(flag, receiver);
        float donor[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            donor[i] = read_dir(film.axis, tables.shares[i], film.count, graded);
            fault.check(isfinite(donor[i]));
        }
        const float grey = mix_dir(tables, receiver, donor, fault);
        const double greyHold = dir_hold(tables.hold[receiver], grey, fault);
        const double arrivingHold = dir_hold(tables.hold[receiver], arrival, fault);
        const double difference = __dsub_rn(greyHold, arrivingHold);
        if (!isfinite(difference)) {
            fault.check(false);
            return nanf("");
        }
        const float* density = film.density[receiver];
        float result;
        if (difference == 0) {
            result = read_dir(film.axis, density, film.count, graded);
        } else {
            const double* scale = tables.scale[receiver];
            const double position = __dadd_rn(read_dir(film.axis, scale, film.count, graded), difference);
            if (!isfinite(position)) {
                fault.check(false);
                return nanf("");
            }
            result = read_dir(scale, density, film.count, position);
        }
        fault.check(isfinite(result));
        return result;
    }

    // Null arrivals mean no spread. Otherwise the caller has loaded all
    // three planes before any in-place stores.
    __device__ inline void develop_dir(const DirFilm& film, const DirTables& tables, const float logBgr[3], int* flag, float densityCmy[3], const float* arrival) {
        float graded[3];
        grade_dir(film, logBgr, graded, flag);
        float donor[3]{};
        if (!arrival) {
            dir_donors(film, tables, graded, donor, flag);
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float share = arrival ? arrival[j] : mix_dir(tables, j, donor, dir_fault(flag, j));
            densityCmy[j] = dir_density(film, j, tables, graded[j], flag, share);
        }
    }
} // namespace JuicerCuda
