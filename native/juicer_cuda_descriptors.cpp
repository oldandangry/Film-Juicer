#include "juicer_cuda_descriptors.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>

#include "Cuda/JuicerCudaExecutor.h"

namespace {

    static_assert(static_cast<std::uint32_t>(Spektrafilm::ScanRoute::NegativeDirectScan) == FJ_ROUTE_NEGATIVE_DIRECT);
    static_assert(static_cast<std::uint32_t>(Spektrafilm::ScanRoute::NegativePrintScan) == FJ_ROUTE_NEGATIVE_PRINT);
    static_assert(static_cast<std::uint32_t>(Spektrafilm::ScanRoute::PositiveDirectScan) == FJ_ROUTE_POSITIVE_DIRECT);
    static_assert(static_cast<std::uint32_t>(Spektrafilm::ScanRoute::PositivePrintScan) == FJ_ROUTE_POSITIVE_PRINT);
    static_assert(static_cast<std::uint32_t>(Spektrafilm::ProfilePolarity::Negative) == FJ_POLARITY_NEGATIVE);
    static_assert(static_cast<std::uint32_t>(Spektrafilm::ProfilePolarity::Positive) == FJ_POLARITY_POSITIVE);
    static_assert(static_cast<std::uint32_t>(JuicerCuda::DirFilter::Identity) == FJ_DIR_IDENTITY);
    static_assert(static_cast<std::uint32_t>(JuicerCuda::DirFilter::Short) == FJ_DIR_SHORT);
    static_assert(static_cast<std::uint32_t>(JuicerCuda::DirFilter::Wide) == FJ_DIR_WIDE);
    static_assert(static_cast<std::uint32_t>(ScatterHalationGaussianKind::Identity) == FJ_HALATION_IDENTITY);
    static_assert(static_cast<std::uint32_t>(ScatterHalationGaussianKind::FirReflect) == FJ_HALATION_FIR_REFLECT);
    static_assert(static_cast<std::uint32_t>(ScatterHalationGaussianKind::YvvReplicate) == FJ_HALATION_YVV_REPLICATE);
    static_assert(static_cast<std::uint32_t>(ScatterHalationGaussianKind::YvvReplicateWide) == FJ_HALATION_YVV_REPLICATE_WIDE);
    static_assert(static_cast<std::uint32_t>(ScatterHalationGaussianKind::YvvReplicateFactored) == FJ_HALATION_YVV_REPLICATE_FACTORED);
    static_assert(kHalationTailComponents == FJ_HALATION_TAIL_COMPONENTS);
    static_assert(kHalationMaxBounces == FJ_HALATION_MAX_BOUNCES);
    static_assert(static_cast<std::uint32_t>(OutputEncoding::ColorSpace::sRGB) == FJ_OUTPUT_SRGB);
    static_assert(static_cast<std::uint32_t>(OutputEncoding::ColorSpace::DCI_P3) == FJ_OUTPUT_DCI_P3);
    static_assert(static_cast<std::uint32_t>(OutputEncoding::ColorSpace::DisplayP3) == FJ_OUTPUT_DISPLAY_P3);
    static_assert(static_cast<std::uint32_t>(OutputEncoding::ColorSpace::AdobeRGB) == FJ_OUTPUT_ADOBE_RGB);
    static_assert(static_cast<std::uint32_t>(OutputEncoding::ColorSpace::ITU_R_BT2020) == FJ_OUTPUT_BT2020);
    static_assert(static_cast<std::uint32_t>(OutputEncoding::ColorSpace::ProPhotoRGB) == FJ_OUTPUT_PROPHOTO_RGB);
    static_assert(static_cast<std::uint32_t>(OutputEncoding::ColorSpace::ACES2065_1) == FJ_OUTPUT_ACES2065_1);
    static_assert(static_cast<std::uint32_t>(OutputEncoding::ColorSpace::DaVinciWideGamutIntermediate) == FJ_OUTPUT_DWG_INTERMEDIATE);
    static_assert(static_cast<std::uint32_t>(OutputEncoding::ColorSpace::Rec709) == FJ_OUTPUT_REC709);
    static_assert(static_cast<std::uint32_t>(OutputEncoding::ColorSpace::AcesCct) == FJ_OUTPUT_ACESCCT);

    bool invalid_descriptor(std::string& diagnostic, const char* field) {
        diagnostic = "MalformedPreparedHostData field=";
        diagnostic += field;
        return false;
    }

    template <typename Extent>
    Extent decode_extent(const FjExtent& source) {
        return {source.x, source.y, source.width, source.height};
    }

    DefectDust decode_dust(const FjDust& source) {
        DefectDust out{};
        out.cellWidthMm = source.cell_width_mm;
        out.cellHeightMm = source.cell_height_mm;
        out.slotProbability = source.slot_probability;
        out.softnessMinMm = source.softness_min_mm;
        out.softnessMaxMm = source.softness_max_mm;
        out.softnessSizeCapFraction = source.softness_size_cap_fraction;
        out.supportXMm = source.support_x_mm;
        out.supportYMm = source.support_y_mm;
        out.fiberFraction = source.fiber_fraction;
        out.fiberDriftFraction = source.fiber_drift_fraction;
        out.fiberFirstKnotMin = source.fiber_first_knot_min;
        out.fiberFirstKnotMax = source.fiber_first_knot_max;
        out.fiberSecondKnotMin = source.fiber_second_knot_min;
        out.fiberSecondKnotMax = source.fiber_second_knot_max;
        out.fiberInteriorWidthMinFraction = source.fiber_interior_width_min_fraction;
        out.fiberInteriorWidthMaxFraction = source.fiber_interior_width_max_fraction;
        out.diameterMinMm = source.diameter_min_mm;
        out.diameterBulkMaxMm = source.diameter_bulk_max_mm;
        out.diameterMaxMm = source.diameter_max_mm;
        out.diameterTailFraction = source.diameter_tail_fraction;
        out.fiberLengthMinMm = source.fiber_length_min_mm;
        out.fiberLengthMaxMm = source.fiber_length_max_mm;
        out.fiberWidthMinMm = source.fiber_width_min_mm;
        out.fiberWidthMaxMm = source.fiber_width_max_mm;
        out.opacityFaintCumulative = source.opacity_faint_cumulative;
        out.opacityIntermediateCumulative = source.opacity_intermediate_cumulative;
        out.compactOpacityMin = source.compact_opacity_min;
        out.compactOpacityFaintEnd = source.compact_opacity_faint_end;
        out.compactOpacityIntermediateEnd = source.compact_opacity_intermediate_end;
        out.compactOpacityMax = source.compact_opacity_max;
        out.fiberOpacityMin = source.fiber_opacity_min;
        out.fiberOpacityFaintEnd = source.fiber_opacity_faint_end;
        out.fiberOpacityIntermediateEnd = source.fiber_opacity_intermediate_end;
        out.fiberOpacityMax = source.fiber_opacity_max;
        out.compactDominantAspectMin = source.compact_dominant_aspect_min;
        out.compactDominantAspectMax = source.compact_dominant_aspect_max;
        out.compactSubsidiaryScaleMin = source.compact_subsidiary_scale_min;
        out.compactSubsidiaryScaleMax = source.compact_subsidiary_scale_max;
        out.compactSubsidiaryAspectMin = source.compact_subsidiary_aspect_min;
        out.compactSubsidiaryAspectMax = source.compact_subsidiary_aspect_max;
        out.compactSubsidiaryOffsetMax = source.compact_subsidiary_offset_max;
        out.compactSubsidiaryAngleMaxRadians = source.compact_subsidiary_angle_max_radians;
        return out;
    }

    DefectScratchRecipe decode_scratch(const FjScratch& source) {
        DefectScratchRecipe out{};
        out.cellWidthMm = source.cell_width_mm;
        out.cellHeightMm = source.cell_height_mm;
        out.slotProbability = source.slot_probability;
        out.softnessMinMm = source.softness_min_mm;
        out.softnessMaxMm = source.softness_max_mm;
        out.softnessSizeCapFraction = source.softness_size_cap_fraction;
        out.supportXMm = source.support_x_mm;
        out.supportYMm = source.support_y_mm;
        out.lengthMinMm = source.length_min_mm;
        out.lengthBulkMaxMm = source.length_bulk_max_mm;
        out.lengthMaxMm = source.length_max_mm;
        out.lengthTailFraction = source.length_tail_fraction;
        out.widthMinMm = source.width_min_mm;
        out.widthBulkMaxMm = source.width_bulk_max_mm;
        out.widthMaxMm = source.width_max_mm;
        out.widthTailFraction = source.width_tail_fraction;
        out.driftFraction = source.drift_fraction;
        out.firstKnotMin = source.first_knot_min;
        out.firstKnotMax = source.first_knot_max;
        out.secondKnotMin = source.second_knot_min;
        out.secondKnotMax = source.second_knot_max;
        out.interiorWidthMinFraction = source.interior_width_min_fraction;
        out.interiorWidthMaxFraction = source.interior_width_max_fraction;
        out.interiorDepthMinFraction = source.interior_depth_min_fraction;
        out.interiorDepthMaxFraction = source.interior_depth_max_fraction;
        out.endpointAbruptProbability = source.endpoint_abrupt_probability;
        out.interruptionProbability = source.interruption_probability;
        out.gapCenterMin = source.gap_center_min;
        out.gapCenterMax = source.gap_center_max;
        out.gapSpanMin = source.gap_span_min;
        out.gapSpanMax = source.gap_span_max;
        out.scuffProbability = source.scuff_probability;
        out.scuffLengthMaxMm = source.scuff_length_max_mm;
        out.scuffAngleMaxRadians = source.scuff_angle_max_radians;
        out.strengthMin = source.strength_min;
        out.strengthMax = source.strength_max;
        return out;
    }

    bool decode_halation_gaussian(
        const FjHalationGaussian& source,
        ScatterHalationGaussianDescriptor& out,
        std::string& diagnostic) {
        constexpr std::size_t kFirWeightCount = ScatterHalationGaussianDescriptor{}.firWeights.size();
        static_assert(kFirWeightCount == std::size(FjHalationGaussian{}.fir_weights));
        constexpr int kMaxFirRadius = static_cast<int>((kFirWeightCount - 1) / 2);
        out.halfGrid = (source.kind & FJ_HALATION_HALF_GRID) != 0;
        const auto kind = source.kind & ~FJ_HALATION_HALF_GRID;
        const bool fir = kind == FJ_HALATION_FIR_REFLECT;
        const bool wide = kind == FJ_HALATION_YVV_REPLICATE_WIDE;
        const bool yvv = wide || kind == FJ_HALATION_YVV_REPLICATE || kind == FJ_HALATION_YVV_REPLICATE_FACTORED;
        if ((!fir && !yvv && kind != FJ_HALATION_IDENTITY) || (out.halfGrid && !yvv) ||
            (fir ? source.radius < 1 || source.radius > kMaxFirRadius : source.radius != 0)) {
            return invalid_descriptor(diagnostic, "optics.scatter_halation.gaussian");
        }
        const std::size_t firCount = fir ? static_cast<std::size_t>(2 * source.radius + 1) : 0;
        for (std::size_t i = 0; i < out.firWeights.size(); ++i) {
            const float weight = source.fir_weights[i];
            if (i < firCount ? !std::isfinite(weight) || weight < 0.0f
                             : weight != 0.0f || std::signbit(weight)) {
                return invalid_descriptor(diagnostic, "optics.scatter_halation.fir_weights");
            }
        }
        if (yvv) {
            if (!std::all_of(std::begin(source.yvv), std::end(source.yvv), [](float value) {
                    return std::isfinite(value);
                })) {
                return invalid_descriptor(diagnostic, "optics.scatter_halation.yvv");
            }
            if (wide && (!std::all_of(source.yvv, source.yvv + 3, [](float factor) {
                    return factor > 0.0f && factor < 1.0f;
                }) || source.yvv[3] != 0.0f ||
                         std::signbit(source.yvv[3]))) {
                return invalid_descriptor(diagnostic, "optics.scatter_halation.wide_factors");
            }
            if (kind == FJ_HALATION_YVV_REPLICATE_FACTORED &&
                (!(source.yvv[0] > 0.0f && source.yvv[0] < 1.0f &&
                   source.yvv[1] > 0.0f && static_cast<double>(source.yvv[1]) < 2.0 * (1.0 + source.yvv[2]) &&
                   source.yvv[2] > 0.0f && source.yvv[2] < 1.0f) ||
                 source.yvv[3] != 0.0f || std::signbit(source.yvv[3]))) {
                return invalid_descriptor(diagnostic, "optics.scatter_halation.yvv_factors");
            }
        } else if (!std::all_of(std::begin(source.yvv), std::end(source.yvv), [](float value) {
                       return value == 0.0f && !std::signbit(value);
                   })) {
            return invalid_descriptor(diagnostic, "optics.scatter_halation.unused_yvv");
        }
        out.kind = static_cast<ScatterHalationGaussianKind>(kind);
        out.radius = source.radius;
        std::copy_n(source.fir_weights, out.firWeights.size(), out.firWeights.begin());
        std::copy_n(source.yvv, out.yvv.size(), out.yvv.begin());
        return true;
    }

    bool decode_diffusion(
        const FjDiffusion& source,
        Spektrafilm::DiffusionLinearStage stage,
        Spektrafilm::DiffusionStageFrameDescriptor& out,
        std::string& diagnostic) {
        if (source.hash == 0 || source.sample_hash == 0 || source.radius_px <= 0 ||
            !std::isfinite(source.scatter_fraction) ||
            !std::ranges::all_of(source.lambda_px, [](double value) {
                return std::isfinite(value) && value > 0.0;
            })) {
            return invalid_descriptor(diagnostic, "optics.diffusion");
        }
        const auto validWeight = [](double value) {
            return std::isfinite(value) && value >= 0.0;
        };
        if (!std::ranges::all_of(source.red_weights, validWeight) ||
            !std::ranges::all_of(source.green_weights, validWeight) ||
            !std::ranges::all_of(source.blue_weights, validWeight)) {
            return invalid_descriptor(diagnostic, "optics.diffusion.weights");
        }
        out.stage = stage;
        out.scatterFraction = source.scatter_fraction;
        out.hash = source.hash;
        std::ranges::copy(source.lambda_px, out.sample.components.lambdaPixels.begin());
        std::ranges::copy(source.red_weights, out.sample.components.redWeights.begin());
        std::ranges::copy(source.green_weights, out.sample.components.greenWeights.begin());
        std::ranges::copy(source.blue_weights, out.sample.components.blueWeights.begin());
        out.sample.radiusPixels = source.radius_px;
        out.sample.hash = source.sample_hash;
        return true;
    }

    bool decode_optics(
        const FjOptics& source, const JuicerCuda::FrameRect& renderWindow, JuicerCuda::PreparedDescriptors& out, std::string& diagnostic) {
        constexpr std::uint32_t kOpticsFlags =
            FJ_OPTICS_CAMERA_DIFFUSION | FJ_OPTICS_ENLARGER_DIFFUSION | FJ_OPTICS_SCATTER_HALATION | FJ_OPTICS_HIGHLIGHT_BOOST;
        if ((source.flags & ~kOpticsFlags) != 0 ||
            (!Spektrafilm::scan_route_is_print(out.route) &&
             (source.flags & FJ_OPTICS_ENLARGER_DIFFUSION) != 0)) {
            return invalid_descriptor(diagnostic, "optics.flags");
        }
        const bool camera = (source.flags & FJ_OPTICS_CAMERA_DIFFUSION) != 0;
        const bool enlarger = (source.flags & FJ_OPTICS_ENLARGER_DIFFUSION) != 0;
        if (camera || enlarger) {
            if (source.diffusion_hash == 0) {
                return invalid_descriptor(diagnostic, "optics.diffusion_hash");
            }
            Spektrafilm::DiffusionFrameSetDescriptor descriptor{};
            descriptor.route = out.route;
            descriptor.fullFrame = {source.full_frame.x, source.full_frame.y, source.full_frame.width, source.full_frame.height};
            descriptor.hash = source.diffusion_hash;
            if (camera) {
                Spektrafilm::DiffusionStageFrameDescriptor stage{};
                if (!decode_diffusion(source.camera, Spektrafilm::DiffusionLinearStage::CameraFilmLinear, stage, diagnostic)) {
                    return false;
                }
                descriptor.camera = stage;
            }
            if (enlarger) {
                Spektrafilm::DiffusionStageFrameDescriptor stage{};
                if (!decode_diffusion(source.enlarger, Spektrafilm::DiffusionLinearStage::EnlargerPrintLinear, stage, diagnostic)) {
                    return false;
                }
                descriptor.enlarger = stage;
            }
            out.diffusion = descriptor;
        } else if (source.diffusion_hash != 0) {
            return invalid_descriptor(diagnostic, "optics.inactive_diffusion");
        }
        if ((source.flags & FJ_OPTICS_SCATTER_HALATION) != 0) {
            const FjScatterHalation& halation = source.scatter_halation;
            const auto width = static_cast<std::int64_t>(renderWindow.x2) - renderWindow.x1;
            const auto height = static_cast<std::int64_t>(renderWindow.y2) - renderWindow.y1;
            const bool evenGrid = width >= 8 && height >= 8 && width % 2 == 0 && height % 2 == 0;
            if (halation.recipe_hash == 0) {
                return invalid_descriptor(diagnostic, "optics.scatter_halation.recipe_hash");
            }
            ScatterHalationFrameDescriptor descriptor{};
            descriptor.recipeHash = halation.recipe_hash;
            descriptor.scatterAmount = halation.scatter_amount;
            descriptor.bounceCount = halation.bounce_count;
            descriptor.renormalize = halation.renormalize != 0;
            if (!(descriptor.scatterAmount >= 0.0f && descriptor.scatterAmount <= 2.0f) ||
                descriptor.bounceCount > descriptor.bounceWeights.size() || halation.renormalize > 1 ||
                (descriptor.bounceCount == 0 && descriptor.renormalize)) {
                return invalid_descriptor(diagnostic, "optics.scatter_halation.schedule");
            }
            double weightSum = 0.0;
            for (std::size_t component = 0; component < descriptor.bounceWeights.size(); ++component) {
                const float weight = halation.bounce_weights[component];
                if (component < descriptor.bounceCount ? !(weight > 0.0f && weight <= 1.0f)
                                                       : weight != 0.0f || std::signbit(weight)) {
                    return invalid_descriptor(diagnostic, "optics.scatter_halation.bounce_weights");
                }
                descriptor.bounceWeights[component] = weight;
                weightSum += weight;
            }
            if (descriptor.bounceCount != 0 && std::abs(weightSum - 1.0) > 4 * std::numeric_limits<float>::epsilon()) {
                return invalid_descriptor(diagnostic, "optics.scatter_halation.bounce_weights");
            }
            bool hasReflection = false;
            for (std::size_t channel = 0; channel < descriptor.channels.size(); ++channel) {
                const FjHalationChannel& input = halation.channels[channel];
                ScatterHalationChannelDescriptor& output = descriptor.channels[channel];
                output.totalStrength = input.total_strength;
                output.tailWeight = input.tail_weight;
                if (!std::isfinite(output.totalStrength) || output.totalStrength < 0.0f ||
                    !(output.tailWeight >= 0.0f && output.tailWeight <= 1.0f)) {
                    return invalid_descriptor(diagnostic, "optics.scatter_halation.channel");
                }
                hasReflection |= output.totalStrength > 0.0f;
                if (!decode_halation_gaussian(input.core, output.core, diagnostic)) {
                    return false;
                }
                for (std::size_t component = 0; component < output.tail.size(); ++component) {
                    if (!decode_halation_gaussian(input.tail[component], output.tail[component], diagnostic)) {
                        return false;
                    }
                }
                if (output.core.halfGrid || std::any_of(output.tail.begin(), output.tail.end(), [](const auto& tail) {
                        return tail.halfGrid;
                    })) {
                    return invalid_descriptor(diagnostic, "optics.scatter_halation.scatter_grid");
                }
                for (std::size_t component = 0; component < output.bounce.size(); ++component) {
                    if (component >= descriptor.bounceCount && input.bounce[component].kind != FJ_HALATION_IDENTITY) {
                        return invalid_descriptor(diagnostic, "optics.scatter_halation.unused_bounce");
                    }
                    if (!decode_halation_gaussian(input.bounce[component], output.bounce[component], diagnostic)) {
                        return false;
                    }
                    if (output.bounce[component].halfGrid &&
                        ((component != 1 && component != 2) || !evenGrid || output.totalStrength == 0.0F)) {
                        return invalid_descriptor(diagnostic, "optics.scatter_halation.bounce_grid");
                    }
                }
            }
            if (hasReflection != (descriptor.bounceCount != 0)) {
                return invalid_descriptor(diagnostic, "optics.scatter_halation.reflection");
            }
            out.halation = descriptor;
        } else if (source.scatter_halation.recipe_hash != 0) {
            return invalid_descriptor(diagnostic, "optics.inactive_scatter_halation");
        }
        const auto& boost = source.highlight_boost;
        if ((source.flags & FJ_OPTICS_HIGHLIGHT_BOOST) != 0) {
            constexpr double maxGain = 1048576.0;
            if (boost.recipe_hash == 0 || !(boost.protection >= 0.184 && boost.protection <= 0.184 * maxGain) ||
                !(boost.sharpness >= 1.0 && boost.sharpness <= 28.0) || !(boost.peak_gain >= 1.0 && boost.peak_gain <= maxGain) ||
                source.full_frame.width <= 0 || source.full_frame.height <= 0) {
                return invalid_descriptor(diagnostic, "optics.highlight_boost");
            }
            out.highlightBoost = JuicerCuda::HighlightBoostDescriptor{boost.recipe_hash, boost.protection, boost.sharpness, boost.peak_gain};
        } else if (boost.recipe_hash != 0 || boost.protection != 0.0 || std::signbit(boost.protection) ||
                   boost.sharpness != 0.0 || std::signbit(boost.sharpness) ||
                   boost.peak_gain != 0.0 || std::signbit(boost.peak_gain)) {
            return invalid_descriptor(diagnostic, "optics.inactive_highlight_boost");
        }
        return true;
    }

    bool decode_spatial_dir(
        const FjSpatialDir& source,
        JuicerCuda::PreparedDescriptors& out,
        std::string& diagnostic) {
        const auto& extent = source.full_frame_extent;
        if (!source.active) {
            return (source.hash == 0 && source.recipe_hash == 0 &&
                    std::none_of(std::begin(source.parts), std::end(source.parts), [](const auto& part) {
                        return part.participating || part.share != 0;
                    })) ||
                   invalid_descriptor(diagnostic, "spatial_dir.inactive");
        }
        if (source.active != 1 || source.recipe_hash < 2 ||
            !std::isfinite(source.pixel_size_um) || source.pixel_size_um <= 0 ||
            extent.width <= 0 || extent.height <= 0) {
            return invalid_descriptor(diagnostic, "spatial_dir.identity");
        }
        auto& descriptor = out.spatialDir;
        descriptor.dirRecipeHash = source.recipe_hash;
        descriptor.support = Spektrafilm::DirDescriptorSupport::Supported;
        descriptor.fullFrameExtent = decode_extent<Spektrafilm::DirFrameExtent>(extent);
        descriptor.traceRouteLabel = Spektrafilm::scan_route_is_print(out.route) ? "print" : "direct";
        bool reduced = false;
        bool active = false;
        const auto finite = [](auto x) {
            return std::isfinite(x);
        };
        for (std::size_t i = 0; i < descriptor.slots.size(); ++i) {
            const auto& input = source.parts[i];
            const bool wide = input.filter == FJ_DIR_WIDE;
            if (input.participating != static_cast<unsigned>(input.share > 0) ||
                !finite(input.share) || input.share < 0 ||
                !finite(input.factor) || input.factor < 0 || input.factor > 1 ||
                !finite(input.sigma_px) || input.sigma_px < 0 ||
                input.filter > FJ_DIR_WIDE || (!input.participating && input.filter != FJ_DIR_IDENTITY) ||
                (input.filter == FJ_DIR_SHORT ? input.reach < 1 || input.reach > 9 : input.reach != 0) ||
                (input.participating && (wide != (input.sigma_px >= 3))) || (!wide && input.start_identity != 0) ||
                !std::all_of(std::begin(input.weights), std::end(input.weights), finite) ||
                !std::all_of(std::begin(input.step), std::end(input.step), finite) ||
                !std::all_of(std::begin(input.turn), std::end(input.turn), finite)) {
                return invalid_descriptor(diagnostic, "spatial_dir.part");
            }
            if (input.reduced > 1 ||
                (input.reduced && (i == 0 || input.sigma_px < (i == 1 ? 8.0 : 16.0) || (input.participating && !wide) ||
                                   extent.width < 8 || extent.height < 8 || extent.width % 2 != 0 || extent.height % 2 != 0)) ||
                (reduced && input.participating && !input.reduced)) {
                return invalid_descriptor(diagnostic, "spatial_dir.grid");
            }
            auto& slot = descriptor.slots[i];
            slot.sigmaPixels = input.sigma_px;
            slot.startIdentity = input.start_identity;
            auto& part = slot.part;
            part.participating = input.participating != 0;
            part.reduced = input.reduced != 0;
            part.filter = static_cast<JuicerCuda::DirFilter>(input.filter);
            part.reach = input.reach;
            part.factor = input.factor;
            std::copy_n(input.weights, 19, part.weights);
            std::copy_n(input.step, 3, part.step);
            std::copy_n(input.turn, 9, part.turn);
            active |= part.participating;
            reduced |= part.reduced && part.participating;
        }
        if (!active) {
            return invalid_descriptor(diagnostic, "spatial_dir.empty");
        }
        Spektrafilm::finish_spatial_dir_descriptor(source.hash, descriptor);
        return true;
    }

    Spektrafilm::LegacyGrainGaussian decode_grain_gaussian(const FjGrainGaussian& source) {
        return {source.sigma_px, source.radius, source.hash};
    }

    bool decode_grain(
        const FjVisualGrain& source,
        JuicerCuda::PreparedDescriptors& out,
        std::string& diagnostic) {
        constexpr std::uint32_t kGrainFlags =
            FJ_GRAIN_ACTIVE | FJ_GRAIN_SUBLAYERS | FJ_GRAIN_FULL_FRAME |
            FJ_GRAIN_AXIS_FINITE_C | FJ_GRAIN_AXIS_FINITE_M | FJ_GRAIN_AXIS_FINITE_Y;
        constexpr std::uint32_t kCoefficientFlags =
            FJ_GRAIN_ACTIVE | FJ_GRAIN_SUBLAYERS | FJ_GRAIN_AXIS_FINITE_C |
            FJ_GRAIN_AXIS_FINITE_M | FJ_GRAIN_AXIS_FINITE_Y;
        if ((source.flags & ~kGrainFlags) != 0 ||
            source.debug_view > FJ_GRAIN_DEBUG_MEAN_DENSITY ||
            source.sublayer_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            return invalid_descriptor(diagnostic, "grain.flags_or_count");
        }
        if ((source.flags & FJ_GRAIN_ACTIVE) == 0) {
            return (source.flags == 0 && source.recipe_hash == 0) ||
                   invalid_descriptor(diagnostic, "grain.inactive");
        }
        if (source.recipe_hash == 0 || source.sublayer_count == 0 ||
            (((source.flags & FJ_GRAIN_SUBLAYERS) != 0) != (source.density_layers_hash != 0)) ||
            source.render_extent.width <= 0 || source.render_extent.height <= 0 ||
            source.full_frame_extent.width <= 0 || source.full_frame_extent.height <= 0 ||
            source.pitch_px != source.full_frame_extent.height) {
            return invalid_descriptor(diagnostic, "grain.identity");
        }
        JuicerCuda::LegacyGrainPayloadInput& payload = out.grainPayload;
        payload.recipeHash = source.recipe_hash;
        payload.densityLayersHash = source.density_layers_hash;
        FjGrainCoefficients& coefficients = payload.coefficients;
        coefficients.flags = source.flags & kCoefficientFlags;
        coefficients.debugView = source.debug_view;
        coefficients.sublayerCount = source.sublayer_count;
        std::copy_n(source.micro_structure, 2, coefficients.microStructure);
        coefficients.clumpTemporalMix = source.clump_temporal_mix;
        coefficients.sizeMixScale = source.size_mix_scale;
        coefficients.amplitude = source.amplitude;
        coefficients.chromaMix = source.chroma_mix;
        coefficients.chromaSharedWeight = source.chroma_shared_weight;
        coefficients.chromaIndependentWeight = source.chroma_independent_weight;
        std::copy_n(source.particle_density_min_cmy, 3, coefficients.particleDensityMinCmy);
        std::copy_n(source.uniformity_cmy, 3, coefficients.uniformityCmy);
        constexpr std::uint32_t kAxisFlags[] = {
            FJ_GRAIN_AXIS_FINITE_C, FJ_GRAIN_AXIS_FINITE_M, FJ_GRAIN_AXIS_FINITE_Y};
        for (std::size_t channel = 0; channel < std::size(kAxisFlags); ++channel) {
            std::copy_n(source.layer_axis_block_prefix_max[channel], 16, coefficients.layerAxisBlockPrefixMax[channel]);
        }
        Spektrafilm::LegacyGrainFrameDescriptor descriptor{};
        descriptor.active = true;
        descriptor.capturePolarity = out.capturePolarity;
        descriptor.renderExtent = decode_extent<Spektrafilm::LegacyGrainFrameExtent>(source.render_extent);
        descriptor.fullFrameExtent = decode_extent<Spektrafilm::LegacyGrainFrameExtent>(source.full_frame_extent);
        descriptor.pixelSizeUm = source.pixel_size_um;
        descriptor.frame0 = source.frame0;
        descriptor.frameAlpha = source.frame_alpha;
        descriptor.seedBase = source.seed_base;
        descriptor.seedBaseNext = source.seed_base_next;
        descriptor.sessionSeed = source.session_seed;
        descriptor.clipToken = source.clip_token;
        descriptor.pitchPx = source.pitch_px;
        descriptor.breathingPeriodFrames = source.breathing_period_frames;
        descriptor.clumpMorphPeriodFrames = source.clump_morph_period_frames;
        descriptor.wangCellMm = source.wang_cell_mm;
        descriptor.breathingAmplitude = source.breathing_amplitude;
        descriptor.breathingCellUmSmall = source.breathing_cell_um_small;
        descriptor.breathingCellUmLarge = source.breathing_cell_um_large;
        descriptor.breathingMix = source.breathing_mix;
        descriptor.breathingDriftUmPerFrame = source.breathing_drift_um_per_frame;
        descriptor.debugScale = source.debug_scale;
        descriptor.effectiveFineWeight = source.size_mix_weights[0];
        descriptor.effectiveMidWeight = source.size_mix_weights[1];
        descriptor.effectiveCoarseWeight = source.size_mix_weights[2];
        descriptor.sizeMixGain = source.size_mix_gain;
        descriptor.requiresFullFrame = (source.flags & FJ_GRAIN_FULL_FRAME) != 0;
        descriptor.recipeHash = source.recipe_hash;
        descriptor.densityCurvesLayersHash = source.density_layers_hash;
        descriptor.scratchShape = Spektrafilm::legacy_grain_scratch_shape(coefficients);
        std::copy_n(source.density_max_cmy, 3, descriptor.densityMaxCmy.begin());
        std::copy_n(source.n_particles_cmy, 3, descriptor.nParticlesCmy.begin());
        std::copy_n(source.od_particle_cmy, 3, descriptor.odParticleCmy.begin());
        for (std::size_t layer = 0; layer < descriptor.dyeCloud.size(); ++layer) {
            descriptor.correlation[layer] = decode_grain_gaussian(source.correlation[layer]);
            std::copy_n(source.density_min_layers[layer], 3, descriptor.densityMinLayers[layer].begin());
            std::copy_n(source.density_max_layers[layer], 3, descriptor.densityMaxLayers[layer].begin());
            std::copy_n(source.n_particles_layers[layer], 3, descriptor.nParticlesLayers[layer].begin());
            std::copy_n(source.od_particle_layers[layer], 3, descriptor.odParticleLayers[layer].begin());
            for (std::size_t channel = 0; channel < descriptor.dyeCloud[layer].size(); ++channel) {
                descriptor.dyeCloud[layer][channel] = decode_grain_gaussian(source.dye_cloud[layer][channel]);
            }
        }
        const auto validGaussian = [](const FjGrainGaussian& value) {
            return value.radius == 0
                       ? (std::bit_cast<std::uint32_t>(value.sigma_px) == 0 && value.hash == 0)
                       : value.radius >= 1 && value.radius <= 75 && std::isfinite(value.sigma_px) && value.sigma_px > 0.0f;
        };
        bool requiresFullFrame = false;
        const auto checkGaussian = [&](const FjGrainGaussian& value) {
            requiresFullFrame = requiresFullFrame || value.radius > 0;
            return validGaussian(value);
        };
        if (!std::ranges::all_of(source.correlation, checkGaussian) ||
            !std::ranges::all_of(source.dye_cloud, [&](const auto& layer) {
                return std::ranges::all_of(layer, checkGaussian);
            }) ||
            requiresFullFrame != descriptor.requiresFullFrame || (requiresFullFrame && (source.render_extent.x != source.full_frame_extent.x || source.render_extent.y != source.full_frame_extent.y || source.render_extent.width != source.full_frame_extent.width || source.render_extent.height != source.full_frame_extent.height)) || !Spektrafilm::finish_legacy_grain_descriptor(descriptor)) {
            return invalid_descriptor(diagnostic, "grain.gaussian_or_domain");
        }
        out.grain = descriptor;
        return true;
    }

    bool decode_effects(
        const FjFilmEffects& source,
        JuicerCuda::PreparedDescriptors& out,
        std::string& diagnostic) {
        constexpr std::uint32_t kEffectsFlags =
            FJ_EFFECTS_WEAVE | FJ_EFFECTS_FILM | FJ_EFFECTS_GATE_TRANSMITTANCE |
            FJ_EFFECTS_GATE_OUTPUT | FJ_EFFECTS_FULL_FRAME;
        if ((source.flags & ~kEffectsFlags) != 0) {
            return invalid_descriptor(diagnostic, "effects.flags");
        }
        if ((source.flags & (FJ_EFFECTS_FILM | FJ_EFFECTS_GATE_OUTPUT)) == 0) {
            return (source.flags == 0 && source.hash == 0 && source.recipe_hash == 0) ||
                   invalid_descriptor(diagnostic, "effects.inactive");
        }
        if (source.hash == 0 || source.recipe_hash == 0) {
            return invalid_descriptor(diagnostic, "effects.identity");
        }
        const auto zero = [](float value) {
            return std::bit_cast<std::uint32_t>(value) == 0;
        };
        const bool weave = (source.flags & FJ_EFFECTS_WEAVE) != 0;
        const bool film = (source.flags & FJ_EFFECTS_FILM) != 0;
        const bool gate = (source.flags & FJ_EFFECTS_GATE_TRANSMITTANCE) != 0;
        const bool output = (source.flags & FJ_EFFECTS_GATE_OUTPUT) != 0;
        const bool full = (source.flags & FJ_EFFECTS_FULL_FRAME) != 0;
        if (output != (weave || gate) || full != weave ||
            (weave && (source.render_extent.x != source.full_frame_extent.x ||
                       source.render_extent.y != source.full_frame_extent.y ||
                       source.render_extent.width != source.full_frame_extent.width ||
                       source.render_extent.height != source.full_frame_extent.height)) ||
            ((film || gate) && (!std::isfinite(source.sample_step_x_mm) || !(source.sample_step_x_mm > 0) ||
                                !std::isfinite(source.sample_step_y_mm) || !(source.sample_step_y_mm > 0))) ||
            (!(film || gate) && (!zero(source.sample_step_x_mm) || !zero(source.sample_step_y_mm))) ||
            source.roi_offset_x < 0 || source.roi_offset_y < 0 ||
            (gate ? (source.gate_width <= 0 || source.gate_height <= 0 ||
                     source.gate_width > source.full_frame_extent.width || source.gate_height > source.full_frame_extent.height)
                  : (source.gate_width != 0 || source.gate_height != 0)) ||
            !std::isfinite(source.weave_dx_px) || !std::isfinite(source.weave_dy_px) ||
            !std::isfinite(source.weave_cos_rot) || !std::isfinite(source.weave_sin_rot) ||
            (!weave && (!zero(source.weave_dx_px) || !zero(source.weave_dy_px) ||
                        source.weave_cos_rot != 1.0f || !zero(source.weave_sin_rot)))) {
            return invalid_descriptor(diagnostic, "effects.geometry");
        }
        for (const FjDefectOrigin& origin : source.origins) {
            if (std::abs(static_cast<double>(origin.cell_x)) >= 4503599627370496.0 ||
                std::abs(static_cast<double>(origin.cell_y)) >= 4503599627370496.0 ||
                !std::isfinite(origin.local_x_mm) || origin.local_x_mm < 0 ||
                !std::isfinite(origin.local_y_mm) || origin.local_y_mm < 0) {
                return invalid_descriptor(diagnostic, "effects.origin");
            }
        }
        Spektrafilm::FilmJuicerEffectsFrameDescriptor descriptor{};
        descriptor.renderExtent = decode_extent<Spektrafilm::FilmJuicerEffectsFrameExtent>(source.render_extent);
        descriptor.fullFrameExtent = decode_extent<Spektrafilm::FilmJuicerEffectsFrameExtent>(source.full_frame_extent);
        descriptor.filmDust = decode_dust(source.film_dust);
        descriptor.filmScratch = decode_scratch(source.film_scratch);
        descriptor.gateDust = decode_dust(source.gate_dust);
        descriptor.gateScratch = decode_scratch(source.gate_scratch);
        for (std::size_t index = 0; index < descriptor.origins.size(); ++index) {
            const FjDefectOrigin& origin = source.origins[index];
            descriptor.origins[index] = {origin.cell_x, origin.cell_y, origin.local_x_mm, origin.local_y_mm};
        }
        descriptor.sampleStepXMm = source.sample_step_x_mm;
        descriptor.sampleStepYMm = source.sample_step_y_mm;
        descriptor.roiOffsetX = source.roi_offset_x;
        descriptor.roiOffsetY = source.roi_offset_y;
        descriptor.gateWidth = source.gate_width;
        descriptor.gateHeight = source.gate_height;
        descriptor.sessionSeed = source.session_seed;
        descriptor.clipToken = source.clip_token;
        descriptor.weaveActive = weave;
        descriptor.weaveDxPx = source.weave_dx_px;
        descriptor.weaveDyPx = source.weave_dy_px;
        descriptor.weaveCosRot = source.weave_cos_rot;
        descriptor.weaveSinRot = source.weave_sin_rot;
        descriptor.filmActive = film;
        descriptor.gateTransmittanceActive = gate;
        descriptor.gateOutputActive = output;
        descriptor.requiresFullFrame = full;
        descriptor.recipeHash = source.recipe_hash;
        descriptor.hash = source.hash;
        out.effects = descriptor;
        return true;
    }

} // namespace

namespace JuicerCuda {

    bool decode_prepared_descriptors(
        const FjPreparedHostData& source,
        PreparedDescriptors& out,
        std::string& diagnostic,
        const FrameRect& renderWindow) {
        out = {};
        diagnostic.clear();
        if (source.route > FJ_ROUTE_POSITIVE_PRINT ||
            source.capture_polarity > FJ_POLARITY_POSITIVE) {
            return invalid_descriptor(diagnostic, "route_or_polarity");
        }
        PreparedDescriptors decoded{};
        decoded.route = static_cast<Spektrafilm::ScanRoute>(source.route);
        decoded.capturePolarity = static_cast<Spektrafilm::ProfilePolarity>(source.capture_polarity);
        if (Spektrafilm::scan_route_metadata(decoded.route).capturePolarity != decoded.capturePolarity) {
            return invalid_descriptor(diagnostic, "route_polarity");
        }
        if ((source.scanner_correction.flags & ~FJ_CORRECTION_ACTIVE) != 0 ||
            (source.scanner_post.flags & ~FJ_POST_GLARE) != 0) {
            return invalid_descriptor(diagnostic, "scanner.flags");
        }
        decoded.correction.route = decoded.route;
        decoded.correction.active = (source.scanner_correction.flags & FJ_CORRECTION_ACTIVE) != 0;
        decoded.correction.xyzSlope = source.scanner_correction.xyz_slope;
        decoded.correction.xyzOffset = source.scanner_correction.xyz_offset;
        decoded.correction.exposureScale = source.scanner_correction.exposure_scale;
        decoded.post.route = decoded.route;
        decoded.post.glareActive = (source.scanner_post.flags & FJ_POST_GLARE) != 0;
        decoded.post.glarePercent = source.scanner_post.glare_percent;
        decoded.post.glareRoughness = source.scanner_post.glare_roughness;
        decoded.post.glareBlurSigmaPx = source.scanner_post.glare_blur_sigma_px;
        decoded.post.glareBlurRadius = source.scanner_post.glare_blur_radius;
        decoded.post.lensBlurSigmaPx = source.scanner_post.lens_blur_sigma_px;
        decoded.post.lensBlurRadius = source.scanner_post.lens_blur_radius;
        decoded.post.unsharpSigmaPx = source.scanner_post.unsharp_sigma_px;
        decoded.post.unsharpRadius = source.scanner_post.unsharp_radius;
        decoded.post.unsharpAmount = source.scanner_post.unsharp_amount;
        decoded.post.hash = source.scanner_post.hash;
        constexpr std::uint32_t kColorFlags =
            FJ_COLOR_ENCODE_CCTF | FJ_COLOR_INPUT_IS_OUTPUT_SPACE | FJ_COLOR_GAMUT_COMPRESSION | FJ_COLOR_UNBOUNDED_LINEAR;
        const FjOutputColor& color = source.output_color;
        const bool encoded = (color.flags & FJ_COLOR_ENCODE_CCTF) != 0;
        const bool unbounded = (color.flags & FJ_COLOR_UNBOUNDED_LINEAR) != 0;
        if (color.color_space > FJ_OUTPUT_ACESCCT || (color.flags & ~kColorFlags) != 0 || (encoded && unbounded)) {
            return invalid_descriptor(diagnostic, "output_color.tags");
        }
        if (color.encoding.schema != FJ_OUTPUT_ENCODING_SCHEMA ||
            color.encoding.cctf_kind > FJ_CCTF_ACESCCT) {
            return invalid_descriptor(diagnostic, "output_color.encoding");
        }
        decoded.color.preparedEncoding = color.encoding;
        std::copy_n(color.cat02, 9, decoded.color.cat02);
        std::copy_n(color.xyz_to_rgb, 9, decoded.color.xyzToRgb);
        std::copy_n(color.illuminant_xyz, 3, decoded.color.illuminantXYZ);
        decoded.color.encoding.colorSpace = static_cast<OutputEncoding::ColorSpace>(color.color_space);
        decoded.color.encoding.mode = OutputEncoding::Mode::ClippedLinear;
        if (encoded) {
            decoded.color.encoding.mode = OutputEncoding::Mode::Encoded;
        } else if (unbounded) {
            decoded.color.encoding.mode = OutputEncoding::Mode::UnboundedLinear;
        }
        decoded.color.encoding.inputIsOutputSpace = (color.flags & FJ_COLOR_INPUT_IS_OUTPUT_SPACE) != 0;
        OutputGamutRecipe& gamut = decoded.outputGamut;
        gamut.enabled = (color.flags & FJ_COLOR_GAMUT_COMPRESSION) != 0;
        gamut.hash = color.gamut_recipe_hash;
        // The recipe keeps its identity when disabled; the color runtime names active resources.
        decoded.color.outputGamutRecipeHash = gamut.enabled ? gamut.hash : 0;
        gamut.lightnessKneeThreshold = color.lightness_knee[0];
        gamut.lightnessKneeLimit = color.lightness_knee[1];
        gamut.lightnessKneePower = color.lightness_knee[2];
        gamut.chromaKneeThreshold = color.chroma_knee[0];
        gamut.chromaKneeLimit = color.chroma_knee[1];
        gamut.chromaKneePower = color.chroma_knee[2];
        std::copy_n(color.native_rgb_to_d65_xyz, 9, gamut.transform.nativeRgbToD65Xyz.begin());
        std::copy_n(color.d65_xyz_to_native_rgb, 9, gamut.transform.d65XyzToNativeRgb.begin());
        if (!decode_optics(source.optics, renderWindow, decoded, diagnostic) ||
            !decode_spatial_dir(source.spatial_dir, decoded, diagnostic) ||
            !decode_grain(source.grain, decoded, diagnostic) ||
            !decode_effects(source.effects, decoded, diagnostic)) {
            return false;
        }
        out = decoded;
        return true;
    }

} // namespace JuicerCuda
