#pragma once

#include <optional>
#include <string>

#include "juicer_cuda_api.h"
#include "Cuda/JuicerCudaFilmPayloads.h"
#include "Cuda/Film/JuicerCudaHighlightBoost.h"
#include "FilmEffectsFrameDescriptors.h"
#include "Scanner.h"

namespace JuicerCuda {

    struct FrameRect;

    // Invocation-local fixed values. Large host tables remain separate borrowed spans.
    struct PreparedDescriptors {
        Spektrafilm::ScanRoute route = Spektrafilm::kDefaultScanRoute;
        Spektrafilm::ProfilePolarity capturePolarity = Spektrafilm::ProfilePolarity::Unsupported;
        Scanner::ScannerColorCorrectionDescriptor correction{};
        Scanner::ScannerPostEffectsDescriptor post{};
        Scanner::ColorRuntime color{};
        OutputGamutRecipe outputGamut{};
        std::optional<Spektrafilm::DiffusionFrameSetDescriptor> diffusion;
        std::optional<ScatterHalationFrameDescriptor> halation;
        std::optional<HighlightBoostDescriptor> highlightBoost;
        Spektrafilm::SpatialDirDescriptor spatialDir{};
        LegacyGrainPayloadInput grainPayload{};
        std::optional<Spektrafilm::LegacyGrainFrameDescriptor> grain;
        std::optional<Spektrafilm::FilmJuicerEffectsFrameDescriptor> effects;
    };

    bool decode_prepared_descriptors(
        const FjPreparedHostData& source,
        PreparedDescriptors& out,
        std::string& diagnostic,
        float pixelSizeUm,
        const FrameRect& renderWindow);

} // namespace JuicerCuda
