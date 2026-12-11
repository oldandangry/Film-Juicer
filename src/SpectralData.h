// Canonical spectral axis and native upload values.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace Spectral {

    inline constexpr float kLambdaMin = 380.0f;
    inline constexpr float kLambdaMax = 780.0f;
    inline constexpr float kDelta = 5.0f;
    inline constexpr int kNumSamples = static_cast<int>((kLambdaMax - kLambdaMin) / kDelta) + 1;
    static_assert(kNumSamples == 81, "Spectral grid must be 380..780 nm at 5 nm.");

    inline constexpr int kFilmTcLutExtent = 192;
    inline constexpr int kFilmTcLutChannels = 4;

    struct Curve {
        std::vector<float> lambda_nm;
        std::vector<float> linear;
    };

    struct SpectralShape {
        std::array<float, kNumSamples> wavelengths{};

        constexpr SpectralShape() : wavelengths{} {
            for (int i = 0; i < kNumSamples; ++i) {
                wavelengths[static_cast<std::size_t>(i)] = kLambdaMin + kDelta * static_cast<float>(i);
            }
        }
    };

    inline constexpr SpectralShape kReferenceShape{};

} // namespace Spectral
