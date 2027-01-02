#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>
#include "ScatterHalation.h"

namespace JuicerTest {
    struct StrideOutput {
        float* plane;
        std::size_t pitch;
        int width;
        int height;
        bool overwrite;
    };
    void observe_output(StrideOutput output);

    struct GateProbe {
        int2 extent;
        int2 pixel;
        int4 taps;
        float2 fraction;
    };
    cudaError_t gate_taps(GateProbe* probes, int count);

    struct Raster {
        int width;
        int height;
        int pitch;
    };

    cudaError_t reference_states(float* image, int width, int height, const ScatterHalationGaussianDescriptor& filter, int samples, float3* states);
    cudaError_t zero_grid_status();
    cudaError_t fill_source(float* source, Raster image, bool repeat);
    cudaError_t compare_pixels(const float* actual, const float* reference, const float* source, Raster image, int referenceHeight, unsigned* firstError);
} // namespace JuicerTest
