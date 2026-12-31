#pragma once

#include <array>

#include <cuda_runtime_api.h>

#include "Cuda/JuicerCudaPayloads.h"

namespace JuicerTests {
    struct ColourSample {
        float decoded[3]{};
        float linear[3]{};
        float working[3]{};
        float srgb[3]{};
        float output[3]{};
        int error = 0;
    };

    cudaError_t launch_colour_sample(
        const JuicerCuda::OutputEncodingPayload& encoding,
        const JuicerCuda::FilmRawPayload& film,
        std::array<double, 3> rgb,
        ColourSample* output);

    struct ExposureChart {
        static constexpr int kWidth = 7;
        static constexpr int kHeight = 5;
        static constexpr int kPixels = kWidth * kHeight;
        float rgb[kPixels][3]{};
        float raw[kPixels][3]{};
        float manual[kPixels][3]{};
        float automatic[kPixels][3]{};
        float meterScale = 0.0F;
    };

    cudaError_t launch_exposure_chart(
        JuicerCuda::FilmRawPayload film,
        JuicerCuda::FilmReconstructionPayload reconstruction,
        ExposureChart* chart);

    struct SpectralSample {
        bool success;
        double xyz[3];
    };

    cudaError_t launch_spectral_sample(
        const JuicerCuda::ScannerSpectra& spectra,
        std::array<float, 3> density,
        SpectralSample* output,
        cudaStream_t stream);
} // namespace JuicerTests
