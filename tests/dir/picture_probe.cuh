#pragma once

#include <cuda_runtime.h>
#include "picture_probe.h"

namespace JuicerTest {
    namespace {
        // Each instrumented translation unit owns its own symbol.
        __device__ DirPicture picture;

        __device__ __forceinline__ void supply_exposure(std::size_t pixel, float* logBgr, int lanes = 7) {
            if (picture.input && pixel < picture.count) {
                for (int c = 0; c < 3; ++c) {
                    if (lanes & (1 << (2 - c))) {
                        logBgr[2 - c] = picture.input[3 * pixel + c];
                    }
                }
            }
        }

        struct Reading {
            const float* logBgr;
            const float* arrival;
            const float* density;
        };

        __device__ __forceinline__ void record_density(std::size_t pixel, Reading reading) {
            if (pixel < picture.count) {
                auto& out = picture.output[pixel];
                for (int c = 0; c < 3; ++c) {
                    out.raw[c] = reading.logBgr[2 - c];
                    if (reading.arrival) {
                        out.arrival[c] = reading.arrival[c];
                    }
                    out.density[c] = reading.density[c];
                }
            }
        }
    } // namespace
} // namespace JuicerTest
