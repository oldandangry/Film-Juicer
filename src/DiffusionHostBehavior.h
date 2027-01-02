#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace Spektrafilm {

    struct DiffusionPsfComponents {
        static constexpr std::size_t kCount = 9;
        std::array<double, kCount> lambdaPixels{};
        std::array<double, kCount> redWeights{};
        std::array<double, kCount> greenWeights{};
        std::array<double, kCount> blueWeights{};
    };

    struct DiffusionPsfSampleDescriptor {
        DiffusionPsfComponents components;
        int radiusPixels = 0;
        std::uint64_t hash = 0;
    };

} // namespace Spektrafilm
