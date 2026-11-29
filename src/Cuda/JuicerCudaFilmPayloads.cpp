#include "Cuda/JuicerCudaFilmPayloads.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>

#include "Hash.h"

namespace {

    void copy_film_floats(float* dst, const float* src, int count) {
        for (int index = 0; index < count; ++index) {
            dst[index] = src[index];
        }
    }

    bool film_curve_ready(const JuicerCuda::DeviceCurveView& curve, int expectedSamples) {
        return curve.x && curve.y && curve.n == expectedSamples &&
               curve.domainBegin >= 0 && curve.domainEnd >= curve.domainBegin &&
               curve.domainEnd < curve.n;
    }

} // namespace

namespace JuicerCuda {

    bool pack_film_payloads(
        const FilmPayloadInput& input,
        const FilmPreparedView& prepared,
        const float* autoExposureScaleDevice,
        float routeCorrectionScale,
        FilmPayloadPack& out,
        std::string& diagnostic) {
        diagnostic.clear();
        out = FilmPayloadPack{};
        if (input.sensitivityHash == 0 ||
            prepared.finalSensitivityHash != input.sensitivityHash) {
            diagnostic = "ResourceDescriptorMismatch phase=3B field=final_sensitivity";
            return false;
        }
        if (input.densityCurvesHash == 0 ||
            prepared.normalizedDensityCurvesHash != input.densityCurvesHash) {
            diagnostic = "ResourceDescriptorMismatch phase=3B field=normalized_density_curves";
            return false;
        }
        const int densitySamples = static_cast<int>(input.densitySampleCount);
        if ((input.dirMode != DirNonlinearMode::Inactive)) {
            if (input.dirHash == 0 ||
                input.dirAxesHash == 0 ||
                prepared.dirCouplersHash != input.dirHash) {
                diagnostic = "ResourceDescriptorMismatch phase=3D-3 field=dirCouplers";
                return false;
            }
            if (!film_curve_ready(prepared.dirDensB, densitySamples) ||
                !film_curve_ready(prepared.dirDensG, densitySamples) ||
                !film_curve_ready(prepared.dirDensR, densitySamples)) {
                diagnostic = "MissingRequiredResource phase=3D-3 field=dir_density_device_curves";
                return false;
            }
        } else if (prepared.dirCouplersHash != 0) {
            diagnostic = "ResourceDescriptorMismatch phase=3D-3 field=disabled_dir_resources";
            return false;
        }
        if (!film_curve_ready(prepared.finalSensB, 81) ||
            !film_curve_ready(prepared.finalSensG, 81) ||
            !film_curve_ready(prepared.finalSensR, 81)) {
            diagnostic = "MissingRequiredResource phase=3B field=final_sensitivity_device_curves";
            return false;
        }
        if (densitySamples <= 0 ||
            !film_curve_ready(prepared.normalizedDensB, densitySamples) ||
            !film_curve_ready(prepared.normalizedDensG, densitySamples) ||
            !film_curve_ready(prepared.normalizedDensR, densitySamples)) {
            diagnostic = "MissingRequiredResource phase=3B field=normalized_density_device_curves";
            return false;
        }
        const bool tcMethod =
            input.method == Spektrafilm::RgbToRawMethod::Hanatos2025 ||
            input.method == Spektrafilm::RgbToRawMethod::Arctic2026beta04;
        if (tcMethod) {
            if (!prepared.filmTcLut ||
                prepared.filmTcLutExtent != kFilmTcLutExtent) {
                diagnostic = "MissingRequiredResource phase=3B field=film_tc_lut";
                return false;
            }
        } else if (input.method == Spektrafilm::RgbToRawMethod::Mallett2019) {
            if (!prepared.tablesIllum || prepared.tablesK != 81 ||
                !prepared.mallettBasis || prepared.mallettBasisK != 81) {
                diagnostic = "MissingRequiredResource phase=3B field=mallett_reconstruction";
                return false;
            }
        } else {
            diagnostic = "UnsupportedMode phase=3B field=rgb_to_raw_method";
            return false;
        }

        const float manualScale = std::exp2(input.manualExposureEv);
        if (!std::isfinite(input.manualExposureEv) ||
            !std::isfinite(manualScale) ||
            !(manualScale > 0.0f) ||
            !std::isfinite(routeCorrectionScale) ||
            !(routeCorrectionScale > 0.0f)) {
            diagnostic =
                "ResourceDescriptorMismatch phase=3B field=film_exposure_scale";
            return false;
        }
        if (input.method == Spektrafilm::RgbToRawMethod::Mallett2019 &&
            (!std::isfinite(input.mallettGreenMidgrayScale) ||
             !(input.mallettGreenMidgrayScale > 0.0f))) {
            diagnostic =
                "ResourceDescriptorMismatch phase=3B field=mallett_midgray_scale";
            return false;
        }
        out.filmRaw.inputColorSpaceIndex = input.inputColorSpace;
        out.filmRaw.applyCctfDecoding = input.inputCctfDecoding ? 1 : 0;
        out.filmRaw.applyInputChromaticAdapt = prepared.applyInputChromaticAdapt;
        static_assert(
            static_cast<int>(Spektrafilm::RgbToRawMethod::Hanatos2025) ==
            kFilmRawMethodHanatos2025);
        static_assert(
            static_cast<int>(Spektrafilm::RgbToRawMethod::Mallett2019) ==
            kFilmRawMethodMallett2019);
        static_assert(
            static_cast<int>(Spektrafilm::RgbToRawMethod::Arctic2026beta04) ==
            kFilmRawMethodArctic2026beta04);
        out.filmRaw.rgbToRawMethod = static_cast<int>(input.method);
        out.filmRaw.mallettGreenMidgrayScale = input.mallettGreenMidgrayScale;
        copy_film_floats(out.filmRaw.inputRGBToXYZ, prepared.inputRGBToXYZ, 9);
        copy_film_floats(out.filmRaw.inputXYZAdapt, prepared.inputXYZAdapt, 9);
        copy_film_floats(
            out.filmRaw.xyzToLinearSrgb,
            prepared.xyzToLinearSrgb,
            9);

        out.filmExposure.manualExposureScale = manualScale;
        out.filmExposure.routeCorrectionScale = routeCorrectionScale;
        out.filmExposure.exposureScaleDevice = autoExposureScaleDevice;
        out.filmExposure.reconstruction.sensB = prepared.finalSensB;
        out.filmExposure.reconstruction.sensG = prepared.finalSensG;
        out.filmExposure.reconstruction.sensR = prepared.finalSensR;
        if (tcMethod) {
            out.filmExposure.reconstruction.filmTcLut = prepared.filmTcLut;
            out.filmExposure.reconstruction.filmTcLutExtent =
                prepared.filmTcLutExtent;
        } else {
            out.filmExposure.reconstruction.tablesIllum = prepared.tablesIllum;
            out.filmExposure.reconstruction.tablesK = prepared.tablesK;
            out.filmExposure.reconstruction.mallettBasis = prepared.mallettBasis;
            out.filmExposure.reconstruction.mallettBasisK = prepared.mallettBasisK;
        }

        out.filmDevelop.gammaFactorB = input.gammaRgb[2];
        out.filmDevelop.gammaFactorG = input.gammaRgb[1];
        out.filmDevelop.gammaFactorR = input.gammaRgb[0];
        out.filmDevelop.densB = prepared.normalizedDensB;
        out.filmDevelop.densG = prepared.normalizedDensG;
        out.filmDevelop.densR = prepared.normalizedDensR;
        if ((input.dirMode != DirNonlinearMode::Inactive)) {
            static_assert(
                static_cast<int>(DirNonlinearMode::Inactive) ==
                static_cast<int>(DirMode::Inactive));
            static_assert(
                static_cast<int>(DirNonlinearMode::NegativeDonorLangmuir) ==
                static_cast<int>(DirMode::NegativeDonorLangmuir));
            static_assert(
                static_cast<int>(DirNonlinearMode::PositiveReceiverLangmuir) ==
                static_cast<int>(DirMode::PositiveReceiverLangmuir));
            out.filmDevelop.dir.mode =
                static_cast<DirMode>(input.dirMode);
            for (int donorBgr = 0; donorBgr < 3; ++donorBgr) {
                for (int receiverBgr = 0; receiverBgr < 3; ++receiverBgr) {
                    out.filmDevelop.dir.M[donorBgr * 3 + receiverBgr] =
                        input.dirMatrixRgb[2 - donorBgr][2 - receiverBgr];
                }
                out.filmDevelop.dir.dMax[donorBgr] =
                    input.densityMaxRgb[2 - donorBgr];
                out.filmDevelop.dir.dRef[donorBgr] =
                    input.densityRefRgb[2 - donorBgr];
                out.filmDevelop.dir.donorK[donorBgr] =
                    input.donorKRgb[2 - donorBgr];
                out.filmDevelop.dir.receiverCRef[donorBgr] =
                    input.receiverCRefRgb[2 - donorBgr];
                out.filmDevelop.dir.receiverKr[donorBgr] =
                    input.receiverKrRgb[2 - donorBgr];
            }
            out.filmDevelop.dirDensB = prepared.dirDensB;
            out.filmDevelop.dirDensG = prepared.dirDensG;
            out.filmDevelop.dirDensR = prepared.dirDensR;
        }
        return true;
    }

} // namespace JuicerCuda

namespace {

    template <typename Payload>
    void reset_payload_to_defaults(Payload& payload) noexcept {
        // Clang cannot synthesize assignment for payloads containing arrays
        // of restrict-qualified pointers, so reconstruct the aggregate in place.
        std::destroy_at(std::addressof(payload));
        std::construct_at(std::addressof(payload));
    }

    // NOLINTBEGIN(bugprone-easily-swappable-parameters) STBN helpers mirror the reviewed seed formula.
    int stbn_offset(
        std::uint64_t sessionSeed,
        int dimension,
        std::uint64_t salt) {
        if (dimension <= 0) {
            return 0;
        }
        const std::uint64_t hash =
            Hash::hash_uint64_values({sessionSeed, salt});
        return static_cast<int>(
            hash % static_cast<std::uint64_t>(dimension));
    }

    int stbn_frame_index(
        std::int64_t frameIndex,
        int frameCount,
        std::uint64_t sessionSeed) {
        if (frameCount <= 0) {
            return 0;
        }
        const std::int64_t phase = static_cast<std::int64_t>(
            sessionSeed % static_cast<std::uint64_t>(frameCount));
        const std::int64_t temporalIndex = frameIndex + phase;
        int frame = static_cast<int>(temporalIndex % frameCount);
        if (frame < 0) {
            frame += frameCount;
        }
        return frame;
    }
    // NOLINTEND(bugprone-easily-swappable-parameters)

    bool gaussian_binding_ready(
        const Spektrafilm::LegacyGrainGaussian& descriptor,
        const JuicerCuda::LegacyGrainPreparedGaussianView& prepared) {
        if (descriptor.radius <= 0) {
            return descriptor.hash == 0 && !prepared.active &&
                   !prepared.weights && prepared.radius == 0 &&
                   prepared.descriptorHash == 0;
        }
        return descriptor.hash != 0 && prepared.active &&
               prepared.descriptorHash == descriptor.hash &&
               prepared.weights &&
               prepared.radius == descriptor.radius &&
               prepared.sigma == descriptor.sigmaPx;
    }

    JuicerCuda::DefectDustPayload project_dust(const DefectDustRecipe& recipe) {
        JuicerCuda::DefectDustPayload payload{};
        payload.cellWidthMm = recipe.cellWidthMm;
        payload.cellHeightMm = recipe.cellHeightMm;
        payload.slotProbability = recipe.slotProbability;
        payload.softnessMinMm = recipe.softnessMinMm;
        payload.softnessMaxMm = recipe.softnessMaxMm;
        payload.softnessSizeCapFraction = recipe.softnessSizeCapFraction;
        payload.supportXMm = recipe.supportXMm;
        payload.supportYMm = recipe.supportYMm;
        payload.fiberFraction = recipe.fiberFraction;
        payload.fiberDriftFraction = recipe.fiberDriftFraction;
        payload.fiberFirstKnotMin = recipe.fiberFirstKnotMin;
        payload.fiberFirstKnotMax = recipe.fiberFirstKnotMax;
        payload.fiberSecondKnotMin = recipe.fiberSecondKnotMin;
        payload.fiberSecondKnotMax = recipe.fiberSecondKnotMax;
        payload.fiberInteriorWidthMinFraction = recipe.fiberInteriorWidthMinFraction;
        payload.fiberInteriorWidthMaxFraction = recipe.fiberInteriorWidthMaxFraction;
        payload.diameterMinMm = recipe.diameterMinMm;
        payload.diameterBulkMaxMm = recipe.diameterBulkMaxMm;
        payload.diameterMaxMm = recipe.diameterMaxMm;
        payload.diameterTailFraction = recipe.diameterTailFraction;
        payload.fiberLengthMinMm = recipe.fiberLengthMinMm;
        payload.fiberLengthMaxMm = recipe.fiberLengthMaxMm;
        payload.fiberWidthMinMm = recipe.fiberWidthMinMm;
        payload.fiberWidthMaxMm = recipe.fiberWidthMaxMm;
        payload.opacityFaintCumulative = recipe.opacityFaintCumulative;
        payload.opacityIntermediateCumulative = recipe.opacityIntermediateCumulative;
        payload.compactOpacityMin = recipe.compactOpacityMin;
        payload.compactOpacityFaintEnd = recipe.compactOpacityFaintEnd;
        payload.compactOpacityIntermediateEnd = recipe.compactOpacityIntermediateEnd;
        payload.compactOpacityMax = recipe.compactOpacityMax;
        payload.fiberOpacityMin = recipe.fiberOpacityMin;
        payload.fiberOpacityFaintEnd = recipe.fiberOpacityFaintEnd;
        payload.fiberOpacityIntermediateEnd = recipe.fiberOpacityIntermediateEnd;
        payload.fiberOpacityMax = recipe.fiberOpacityMax;
        payload.compactDominantAspectMin = recipe.compactDominantAspectMin;
        payload.compactDominantAspectMax = recipe.compactDominantAspectMax;
        payload.compactSubsidiaryScaleMin = recipe.compactSubsidiaryScaleMin;
        payload.compactSubsidiaryScaleMax = recipe.compactSubsidiaryScaleMax;
        payload.compactSubsidiaryAspectMin = recipe.compactSubsidiaryAspectMin;
        payload.compactSubsidiaryAspectMax = recipe.compactSubsidiaryAspectMax;
        payload.compactSubsidiaryOffsetMax = recipe.compactSubsidiaryOffsetMax;
        payload.compactSubsidiaryAngleMaxRadians = recipe.compactSubsidiaryAngleMaxRadians;
        return payload;
    }

    JuicerCuda::DefectScratchPayload project_scratch(const DefectScratchRecipe& recipe) {
        JuicerCuda::DefectScratchPayload payload{};
        payload.cellWidthMm = recipe.cellWidthMm;
        payload.cellHeightMm = recipe.cellHeightMm;
        payload.slotProbability = recipe.slotProbability;
        payload.softnessMinMm = recipe.softnessMinMm;
        payload.softnessMaxMm = recipe.softnessMaxMm;
        payload.softnessSizeCapFraction = recipe.softnessSizeCapFraction;
        payload.supportXMm = recipe.supportXMm;
        payload.supportYMm = recipe.supportYMm;
        payload.lengthMinMm = recipe.lengthMinMm;
        payload.lengthBulkMaxMm = recipe.lengthBulkMaxMm;
        payload.lengthMaxMm = recipe.lengthMaxMm;
        payload.lengthTailFraction = recipe.lengthTailFraction;
        payload.widthMinMm = recipe.widthMinMm;
        payload.widthBulkMaxMm = recipe.widthBulkMaxMm;
        payload.widthMaxMm = recipe.widthMaxMm;
        payload.widthTailFraction = recipe.widthTailFraction;
        payload.driftFraction = recipe.driftFraction;
        payload.firstKnotMin = recipe.firstKnotMin;
        payload.firstKnotMax = recipe.firstKnotMax;
        payload.secondKnotMin = recipe.secondKnotMin;
        payload.secondKnotMax = recipe.secondKnotMax;
        payload.interiorWidthMinFraction = recipe.interiorWidthMinFraction;
        payload.interiorWidthMaxFraction = recipe.interiorWidthMaxFraction;
        payload.interiorDepthMinFraction = recipe.interiorDepthMinFraction;
        payload.interiorDepthMaxFraction = recipe.interiorDepthMaxFraction;
        payload.endpointAbruptProbability = recipe.endpointAbruptProbability;
        payload.interruptionProbability = recipe.interruptionProbability;
        payload.gapCenterMin = recipe.gapCenterMin;
        payload.gapCenterMax = recipe.gapCenterMax;
        payload.gapSpanMin = recipe.gapSpanMin;
        payload.gapSpanMax = recipe.gapSpanMax;
        payload.scuffProbability = recipe.scuffProbability;
        payload.scuffLengthMaxMm = recipe.scuffLengthMaxMm;
        payload.scuffAngleMaxRadians = recipe.scuffAngleMaxRadians;
        payload.strengthMin = recipe.strengthMin;
        payload.strengthMax = recipe.strengthMax;
        return payload;
    }

} // namespace

namespace JuicerCuda {

    bool pack_legacy_grain_payload(
        const LegacyGrainPayloadInput& input,
        const PreparedLegacyGrainView& prepared,
        GrainPayload& outGrain,
        GrainKernelPayload& outKernels,
        std::string& diagnostic) {
        const auto& coefficients = input.coefficients;
        const bool active = (coefficients.flags & FJ_GRAIN_ACTIVE) != 0;
        const bool sublayers = (coefficients.flags & FJ_GRAIN_SUBLAYERS) != 0;
        reset_payload_to_defaults(outGrain);
        reset_payload_to_defaults(outKernels);
        diagnostic.clear();

        if (!active) {
            if (input.recipeHash != 0 || prepared.active || prepared.descriptor) {
                diagnostic =
                    "ResourceDescriptorMismatch phase=grain_payload field=inactive_state";
                return false;
            }
            return true;
        }
        if (input.recipeHash == 0 || !prepared.active || !prepared.descriptor) {
            diagnostic =
                "MissingRequiredResource phase=grain_payload field=prepared_view";
            return false;
        }

        const Spektrafilm::LegacyGrainFrameDescriptor& descriptor =
            *prepared.descriptor;
        if (!descriptor.active || descriptor.hash == 0 ||
            descriptor.recipeHash != input.recipeHash ||
            (descriptor.capturePolarity !=
                 Spektrafilm::ProfilePolarity::Negative &&
             descriptor.capturePolarity !=
                 Spektrafilm::ProfilePolarity::Positive) ||
            descriptor.renderExtent.width <= 0 ||
            descriptor.renderExtent.height <= 0 ||
            !(descriptor.pixelSizeUm > 0.0f) || descriptor.pitchPx <= 0) {
            diagnostic =
                "ResourceDescriptorMismatch phase=grain_payload field=descriptor";
            return false;
        }

        const auto& noise = prepared.staticNoise;
        if (!noise.stbn || noise.stbnWidth <= 0 || noise.stbnHeight <= 0 ||
            noise.stbnFrames <= 0) {
            diagnostic =
                "MissingRequiredResource phase=grain_payload field=stbn";
            return false;
        }
        if (!noise.wangTiles || !noise.wangLut || noise.wangWidth <= 0 ||
            noise.wangHeight <= 0 || noise.wangCount <= 0 ||
            noise.wangColors <= 0) {
            diagnostic =
                "ResourceDescriptorMismatch phase=grain_payload field=wang_identity";
            return false;
        }

        for (std::size_t index = 0;
             index < descriptor.correlation.size();
             ++index) {
            if (!gaussian_binding_ready(
                    descriptor.correlation[index],
                    prepared.correlation[index])) {
                diagnostic =
                    "ResourceDescriptorMismatch phase=grain_payload field=correlation_gaussian";
                return false;
            }
        }
        for (std::size_t layer = 0; layer < 3; ++layer) {
            for (std::size_t channel = 0; channel < 3; ++channel) {
                if (!gaussian_binding_ready(
                        descriptor.dyeCloud[layer][channel],
                        prepared.dyeCloud[layer][channel])) {
                    diagnostic =
                        "ResourceDescriptorMismatch phase=grain_payload field=dye_cloud_gaussian";
                    return false;
                }
            }
        }

        if (sublayers) {
            if (descriptor.densityCurvesLayersHash == 0 ||
                descriptor.densityCurvesLayersHash !=
                    input.densityLayersHash ||
                !prepared.densityLayers.active ||
                prepared.densityLayers.hash !=
                    descriptor.densityCurvesLayersHash) {
                diagnostic =
                    "MissingRequiredResource phase=grain_payload field=density_layers";
                return false;
            }
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const DeviceCurveView& baseCurve =
                    prepared.densityLayers.baseCurvesCmy[channel];
                if (!baseCurve.x || !baseCurve.y || baseCurve.n <= 0 ||
                    baseCurve.domainBegin < 0 ||
                    baseCurve.domainEnd < baseCurve.domainBegin ||
                    baseCurve.domainEnd >= baseCurve.n) {
                    diagnostic =
                        "MissingRequiredResource phase=grain_payload field=base_density_curve";
                    return false;
                }
            }
            for (std::size_t layer = 0; layer < 3; ++layer) {
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    if (!prepared.densityLayers.curves[layer][channel]) {
                        diagnostic =
                            "MissingRequiredResource phase=grain_payload field=density_layer_curve";
                        return false;
                    }
                }
            }
        } else if (descriptor.densityCurvesLayersHash != 0 ||
                   prepared.densityLayers.active ||
                   prepared.densityLayers.hash != 0) {
            diagnostic =
                "ResourceDescriptorMismatch phase=grain_payload field=inactive_density_layers";
            return false;
        }

        outGrain.active = 1;
        outGrain.sublayersActive = sublayers ? 1 : 0;
        outGrain.positiveFilm =
            descriptor.capturePolarity ==
                    Spektrafilm::ProfilePolarity::Positive
                ? 1
                : 0;
        outGrain.nSubLayers = static_cast<int>(coefficients.sublayer_count);
        outGrain.originX = descriptor.renderExtent.x;
        outGrain.originY = descriptor.renderExtent.y;
        outGrain.seedBase = descriptor.seedBase;
        outGrain.seedBaseNext = descriptor.seedBaseNext;
        outGrain.stbn = noise.stbn;
        outGrain.stbnWidth = noise.stbnWidth;
        outGrain.stbnHeight = noise.stbnHeight;
        outGrain.stbnFrames = noise.stbnFrames;
        outGrain.stbnOffsetX =
            stbn_offset(descriptor.sessionSeed, noise.stbnWidth, 0xA5u);
        outGrain.stbnOffsetY =
            stbn_offset(descriptor.sessionSeed, noise.stbnHeight, 0x5Au);
        outGrain.stbnFrame = stbn_frame_index(
            descriptor.frame0,
            noise.stbnFrames,
            descriptor.sessionSeed);
        outGrain.frameIndex = descriptor.frame0;
        outGrain.timeAlpha = descriptor.frameAlpha;
        outGrain.stbnSessionSeed = descriptor.sessionSeed;
        outGrain.clipToken = descriptor.clipToken;
        outGrain.wangTiles = noise.wangTiles;
        outGrain.wangLut = noise.wangLut;
        outGrain.wangWidth = noise.wangWidth;
        outGrain.wangHeight = noise.wangHeight;
        outGrain.wangCount = noise.wangCount;
        outGrain.wangColors = noise.wangColors;
        outGrain.wangCellMm = descriptor.wangCellMm;
        outGrain.breathingPeriodFrames = descriptor.breathingPeriodFrames;
        outGrain.breathingAmplitude = descriptor.breathingAmplitude;
        outGrain.breathingCellUmSmall = descriptor.breathingCellUmSmall;
        outGrain.breathingCellUmLarge = descriptor.breathingCellUmLarge;
        outGrain.breathingMix = descriptor.breathingMix;
        outGrain.breathingDriftUmPerFrame =
            descriptor.breathingDriftUmPerFrame;
        outGrain.debugView = static_cast<int>(coefficients.debug_view);
        outGrain.pixelSizeUm = descriptor.pixelSizeUm;
        outGrain.pitchPx = descriptor.pitchPx;
        outGrain.microStructure[0] = coefficients.micro_structure[0];
        outGrain.microStructure[1] = coefficients.micro_structure[1];
        outGrain.clumpTemporalMix = coefficients.clump_temporal_mix;
        outGrain.clumpMorphPeriodFrames =
            descriptor.clumpMorphPeriodFrames;
        outGrain.sizeMixWeightFine = descriptor.effectiveFineWeight;
        outGrain.sizeMixWeight = descriptor.effectiveCoarseWeight;
        outGrain.sizeMixWeightMid = descriptor.effectiveMidWeight;
        outGrain.sizeMixScale = coefficients.size_mix_scale;
        outGrain.sizeMixGain = descriptor.sizeMixGain;
        outGrain.amplitude = coefficients.amplitude;
        outGrain.chromaMix = coefficients.chroma_mix;
        outGrain.chromaSharedWeight = coefficients.chroma_shared_weight;
        outGrain.chromaIndWeight = coefficients.chroma_independent_weight;
        outGrain.debugScale = descriptor.debugScale;

        for (std::size_t channel = 0; channel < 3; ++channel) {
            outGrain.densityMin[channel] =
                coefficients.particle_density_min_cmy[channel];
            outGrain.uniformity[channel] = coefficients.uniformity_cmy[channel];
            outGrain.densityMax[channel] = descriptor.densityMaxCmy[channel];
            outGrain.nParticles[channel] = descriptor.nParticlesCmy[channel];
            outGrain.odParticle[channel] = descriptor.odParticleCmy[channel];
            outGrain.densityCurveCmy[channel] =
                sublayers
                    ? prepared.densityLayers.baseCurvesCmy[channel]
                    : DeviceCurveView{};
            outGrain.densityLayerAxisFinite[channel] =
                sublayers &&
                        ((coefficients.flags & (1u << (3u + channel))) != 0)
                    ? 1
                    : 0;
            if (sublayers) {
                for (std::size_t block = 0; block < 16; ++block) {
                    outGrain.densityLayerAxisBlockPrefixMax[channel][block] =
                        coefficients.layer_axis_block_prefix_max[channel][block];
                }
            }
        }
        for (std::size_t layer = 0; layer < 3; ++layer) {
            for (std::size_t channel = 0; channel < 3; ++channel) {
                outGrain.densityMinLayers[layer][channel] =
                    descriptor.densityMinLayers[layer][channel];
                outGrain.densityMaxLayers[layer][channel] =
                    descriptor.densityMaxLayers[layer][channel];
                outGrain.nParticlesLayers[layer][channel] =
                    descriptor.nParticlesLayers[layer][channel];
                outGrain.odParticleLayers[layer][channel] =
                    descriptor.odParticleLayers[layer][channel];
                outGrain.densityCurvesLayers[layer][channel] =
                    sublayers
                        ? prepared.densityLayers.curves[layer][channel]
                        : nullptr;
                outKernels.dyeKernel[layer][channel] =
                    prepared.dyeCloud[layer][channel].weights;
                outKernels.dyeRadius[layer][channel] =
                    prepared.dyeCloud[layer][channel].radius;
            }
        }

        outKernels.blurKernel = prepared.correlation[0].weights;
        outKernels.blurRadius = prepared.correlation[0].radius;
        outKernels.blurKernelMid = prepared.correlation[1].weights;
        outKernels.blurRadiusMid = prepared.correlation[1].radius;
        outKernels.blurKernelCoarse =
            prepared.correlation[2].weights;
        outKernels.blurRadiusCoarse =
            prepared.correlation[2].radius;
        return true;
    }

    bool pack_film_juicer_effects_payload(
        const Spektrafilm::FilmJuicerEffectsFrameDescriptor& descriptor,
        FilmDefectsPayload& outDefects,
        GateWeavePayload& outWeave,
        std::string& diagnostic) {
        outDefects = {};
        outWeave = {};
        diagnostic.clear();
        if (!descriptor.filmActive && !descriptor.gateOutputActive) {
            return true;
        }
        outDefects.filmDust = project_dust(descriptor.filmDust);
        outDefects.filmScratch = project_scratch(descriptor.filmScratch);
        outDefects.gateDust = project_dust(descriptor.gateDust);
        outDefects.gateScratch = project_scratch(descriptor.gateScratch);
        for (int i = 0; i < 4; ++i) {
            const auto& o = descriptor.origins[static_cast<std::size_t>(i)];
            outDefects.origins[i] = {o.cellX, o.cellY, o.localXMm, o.localYMm};
        }
        outDefects.sampleStepXMm = descriptor.sampleStepXMm;
        outDefects.sampleStepYMm = descriptor.sampleStepYMm;
        outDefects.roiOffsetX = descriptor.roiOffsetX;
        outDefects.roiOffsetY = descriptor.roiOffsetY;
        outDefects.sessionSeed = descriptor.sessionSeed;
        outDefects.clipToken = descriptor.clipToken;
        outWeave.active = descriptor.weaveActive ? 1 : 0;
        outWeave.dxPx = descriptor.weaveDxPx;
        outWeave.dyPx = descriptor.weaveDyPx;
        outWeave.cosRot = descriptor.weaveCosRot;
        outWeave.sinRot = descriptor.weaveSinRot;
        return true;
    }
} // namespace JuicerCuda
