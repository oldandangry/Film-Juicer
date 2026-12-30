#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace JuicerCuda {
    // All table indices follow the dyes C/M/Y (light R/G/B).
    struct DirTables {
        int active = 0;
        float weights[3][3]{};
        const float* shares[3]{};
        const double* scale[3]{};
        const double* hold[3]{};
    };

    struct DirFilm {
        const float* axis;
        const float* density[3];
        int count;
        float gamma;
    };

    enum class DirFilter : std::uint8_t {
        Identity,
        Short,
        Wide
    };

    struct DirPart {
        bool participating = false;
        bool reduced = false;
        DirFilter filter = DirFilter::Identity;
        float factor = 0;
        int reach = 0;
        float weights[19]{};
        double step[3]{};
        double turn[9]{};
        // Three doubles per sample, horizontal followed by vertical.
        const double* starts = nullptr;
    };

    struct DirLine {
        double average;
        double speed;
        double place;
        double first;
    };

    inline constexpr int kDirBandSamples = 32768;

    struct DirPlanes {
        const float* raw;
        float* work;
        float* arrival;
    };

    struct DirSpread {
        int width;
        int height;
        DirPart parts[4];
        DirLine* carry;
        int bandSamples;
        int* fault;
        cudaStream_t stream;
    };

    cudaError_t spread_dir(const DirSpread& spread, int receiver, DirPlanes planes);
} // namespace JuicerCuda
