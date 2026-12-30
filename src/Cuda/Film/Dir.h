#pragma once

#include <cuda_runtime_api.h>

#include "Cuda/Film/DirValues.h"

namespace JuicerCuda {
    struct DirSpread {
        int width = 0;
        int height = 0;
        DirPart parts[4];
        DirLine* carry = nullptr;
        int bandSamples = 0;
        int* fault = nullptr;
        cudaStream_t stream = nullptr;
    };

    cudaError_t spread_dir(const DirSpread& spread, int receiver, DirPlanes planes);
} // namespace JuicerCuda
