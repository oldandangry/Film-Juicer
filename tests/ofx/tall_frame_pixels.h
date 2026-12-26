#pragma once

#include <cuda_runtime_api.h>
#include "ScatterHalation.h"

namespace JuicerTest {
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
