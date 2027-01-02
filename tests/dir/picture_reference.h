#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "juicer_cuda_api.h"
#include "picture_probe.h"

namespace JuicerTest {
    // Own the submitted bytes only inside the test. Host views expire when
    // fj_cuda_render returns. Each call to inspect() copies a complete set.
    struct DirReference {
        struct Channel {
            std::vector<float> density;
            std::vector<float> shares;
            std::vector<double> scale;
            std::vector<double> hold;
            std::array<float, 3> weights{};
        };
        std::array<Channel, 3> channels;
        std::vector<float> axis;
        float gamma = 0;
        FjSpatialDir spread{};
        std::uint64_t recipe = 0;
        int calls = 0;

        void inspect(const FjPreparedHostData& prepared);
        float source(const float raw[3], int receiver) const;
        float density(const float raw[3], int receiver, float arrival) const;
        void check_picture(const std::vector<DirPixel>& pixels, int width, int height) const;
    };
} // namespace JuicerTest
