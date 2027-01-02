#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

struct FjPreparedHostData;

namespace JuicerTest {
    struct DirPixel {
        float raw[3];
        float source[3];
        float arrival[3];
        float density[3];
    };

    // Test kernels run serially in the test's current context. Null input
    // observes the actual exposure. Non-null supplies film-space ramps.
    struct DirPicture {
        const float* input;
        DirPixel* output;
        std::size_t count;
    };

    cudaError_t observe_source(DirPicture value);
    cudaError_t observe_development(DirPicture value);
    cudaError_t observe_scan(DirPicture value);
    void observe_dir_tables(const FjPreparedHostData* prepared);
} // namespace JuicerTest
