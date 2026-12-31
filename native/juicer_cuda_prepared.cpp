#include "juicer_cuda_prepared.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>

#include "Cuda/JuicerCudaHostViews.h"
#include "Hash.h"

namespace {

    static_assert(static_cast<std::uint32_t>(Spektrafilm::RgbToRawMethod::Hanatos2025) == FJ_RAW_HANATOS_2025);
    static_assert(static_cast<std::uint32_t>(Spektrafilm::RgbToRawMethod::Mallett2019) == FJ_RAW_MALLETT_2019);
    static_assert(static_cast<std::uint32_t>(Spektrafilm::RgbToRawMethod::Arctic2026beta04) == FJ_RAW_ARCTIC_2026_BETA04);
    static_assert(static_cast<std::uint32_t>(Spektrafilm::RgbToRawMethod::Athanor2027) == FJ_RAW_ATHANOR_2027);

    bool malformed(std::string& diagnostic, const char* field) {
        diagnostic = "MalformedPreparedHostData field=";
        diagnostic += field;
        return false;
    }

    template <typename Span>
    bool exact_span(const Span& span, std::size_t count, const char* field, std::string& diagnostic) {
        if (span.count != count || ((count == 0) != (span.data == nullptr))) {
            return malformed(diagnostic, field);
        }
        // The producer owns the backing storage. Check the typed range before
        // constructing any native view, including the double DIR tables.
        using Value = std::remove_pointer_t<decltype(span.data)>;
        const auto address = reinterpret_cast<std::uintptr_t>(span.data);
        return (address % alignof(Value) == 0 &&
                count <= (std::numeric_limits<std::uintptr_t>::max() - address) / sizeof(Value)) ||
               malformed(diagnostic, field);
    }

    std::span<const float> floats(const FjFloatSpan& source) {
        return {source.data, source.count};
    }

    JuicerCuda::ThreeChannelSamplesView channel_samples(const FjFloatSpan& source) {
        // Five interleaved families may originate in native typed rows. Their
        // counts are validated before this representation-only byte view is made.
        return JuicerCuda::ThreeChannelSamplesView(std::span<const std::byte>{
            reinterpret_cast<const std::byte*>(source.data), source.count * sizeof(float)});
    }

    std::span<const std::uint8_t> bytes(const FjByteSpan& source) {
        return {source.data, source.count};
    }

    bool product(std::size_t left, std::size_t right, std::size_t& out) {
        if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
            return false;
        }
        out = left * right;
        return true;
    }

    bool validate_spans(const FjPreparedHostData& source, std::string& diagnostic) {
        const bool print = source.route == FJ_ROUTE_NEGATIVE_PRINT || source.route == FJ_ROUTE_POSITIVE_PRINT;
        const bool layers = (source.grain.flags & FJ_GRAIN_SUBLAYERS) != 0;
        const bool grain = (source.grain.flags & FJ_GRAIN_ACTIVE) != 0;
        const bool gamut = (source.output_color.flags & FJ_COLOR_GAMUT_COMPRESSION) != 0;
        const auto& exposure = source.film_exposure;
        const auto& development = source.film_development;
        const auto& dir = source.dir_couplers;
        if (exposure.method > FJ_RAW_ATHANOR_2027 || exposure.input_color_space > FJ_INPUT_REC709_GAMMA24 ||
            (exposure.flags & ~(FJ_FILM_DECODE_CCTF | FJ_FILM_ADAPT_INPUT | FJ_FILM_AUTO_EXPOSURE)) != 0 ||
            dir.active > 1 ||
            source.auto_exposure.method > FJ_METER_HIGHLIGHT_WEIGHTED ||
            (source.print.flags & ~FJ_PRINT_PREFLASH) != 0) {
            return malformed(diagnostic, "film_or_print_tag");
        }
        if ((!print && source.print.flags != 0) ||
            (dir.active ? dir.hash < 2 : dir.hash != 0) ||
            (!layers && development.density_layers_hash != 0)) {
            return malformed(diagnostic, "inactive_family");
        }
        if (!exact_span(source.film_profile_key, source.film_profile_key.count, "film_profile_key", diagnostic) ||
            !exact_span(source.print_profile_key, source.print_profile_key.count, "print_profile_key", diagnostic)) {
            return false;
        }
        const bool mallett = exposure.method == FJ_RAW_MALLETT_2019;
        if (!exact_span(exposure.sensitivity_rgb, std::size_t{81} * 3u, "film_exposure.sensitivity_rgb", diagnostic) ||
            !exact_span(exposure.tc_lut_rgba, mallett ? 0u : std::size_t{192} * 192u * 4u, "film_exposure.tc_lut_rgba", diagnostic) ||
            !exact_span(exposure.mallett_illuminant, mallett ? 81u : 0u, "film_exposure.mallett_illuminant", diagnostic) ||
            !exact_span(exposure.mallett_basis, mallett ? std::size_t{81} * 3u : 0u, "film_exposure.mallett_basis", diagnostic)) {
            return false;
        }
        const std::size_t samples = development.log_exposure.count;
        if (samples == 0 || samples > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 3u) {
            return malformed(diagnostic, "film_development.log_exposure.count");
        }
        if (!exact_span(development.log_exposure, samples, "film_development.log_exposure", diagnostic) ||
            !exact_span(development.density_rgb, samples * 3u, "film_development.density_rgb", diagnostic)) {
            return false;
        }
        for (const auto& layer : development.density_layers) {
            for (const auto& channel : layer) {
                if (!exact_span(channel, layers ? samples : 0u, "film_development.density_layers", diagnostic)) {
                    return false;
                }
            }
        }
        for (std::size_t i = 0; i < 3; ++i) {
            if (!exact_span(dir.shares[i], dir.active ? samples : 0u, "dir_couplers.shares", diagnostic) ||
                !exact_span(dir.scale[i], dir.active ? samples : 0u, "dir_couplers.scale", diagnostic) ||
                !exact_span(dir.hold[i], dir.active ? 4097u : 0u, "dir_couplers.hold", diagnostic)) {
                return false;
            }
            if (dir.active && (samples < 2 ||
                               development.gamma_rgb[i] != development.gamma_rgb[0] ||
                               !std::all_of(std::begin(dir.weights[i]), std::end(dir.weights[i]), [](float w) {
                                   return std::isfinite(w);
                               }))) {
                return malformed(diagnostic, "dir_couplers.inputs");
            }
        }
        const auto& scanner = source.scanner_spectra;
        for (const auto& spectrum : {scanner.dye_c, scanner.dye_m, scanner.dye_y, scanner.weighted_x, scanner.weighted_y, scanner.weighted_z}) {
            if (!exact_span(spectrum, 81u, "scanner_spectra", diagnostic)) {
                return false;
            }
        }
        if (!exact_span(scanner.base_density, scanner.base_density.count == 0 ? 0u : 81u, "scanner_spectra.base_density", diagnostic) ||
            !exact_span(source.output_color.gamut_cmax, gamut ? std::size_t{64} * 720u : 0u, "output_color.gamut_cmax", diagnostic)) {
            return false;
        }
        const auto& printInput = source.print;
        const std::size_t printSamples = print ? printInput.log_exposure.count : 0u;
        if (print && (printSamples == 0 || printSamples > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 3u)) {
            return malformed(diagnostic, "print.log_exposure.count");
        }
        const bool preflash = print && (printInput.flags & FJ_PRINT_PREFLASH) != 0;
        if (!exact_span(printInput.film_density_cmy, print ? std::size_t{81} * 3u : 0u, "print.film_density_cmy", diagnostic) ||
            !exact_span(printInput.film_base_density, print ? 81u : 0u, "print.film_base_density", diagnostic) ||
            !exact_span(printInput.sensitivity_cmy, print ? std::size_t{81} * 3u : 0u, "print.sensitivity_cmy", diagnostic) ||
            !exact_span(printInput.log_exposure, printSamples, "print.log_exposure", diagnostic) ||
            !exact_span(printInput.density_cmy, printSamples * 3u, "print.density_cmy", diagnostic) ||
            !exact_span(printInput.main_illuminant, print ? 81u : 0u, "print.main_illuminant", diagnostic) ||
            !exact_span(printInput.preflash_illuminant, preflash ? 81u : 0u, "print.preflash_illuminant", diagnostic)) {
            return false;
        }
        const auto& noise = source.noise;
        std::size_t stbnCount = 0;
        std::size_t wangCount = 0;
        std::size_t lutCount = 0;
        if (!grain && (noise.stbn_width != 0 || noise.stbn_height != 0 || noise.stbn_frames != 0 ||
                       noise.wang_width != 0 || noise.wang_height != 0 || noise.wang_tile_count != 0 || noise.wang_colors != 0)) {
            return malformed(diagnostic, "inactive_noise");
        }
        if (grain) {
            if (noise.stbn_width <= 0 || noise.stbn_height <= 0 || noise.stbn_frames <= 0 ||
                noise.wang_width <= 0 || noise.wang_height <= 0 || noise.wang_colors <= 0 ||
                noise.wang_tile_count == 0 || noise.wang_tile_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                !product(static_cast<std::size_t>(noise.stbn_width), static_cast<std::size_t>(noise.stbn_height), stbnCount) ||
                !product(stbnCount, static_cast<std::size_t>(noise.stbn_frames), stbnCount) ||
                !product(static_cast<std::size_t>(noise.wang_width), static_cast<std::size_t>(noise.wang_height), wangCount) ||
                !product(wangCount, noise.wang_tile_count, wangCount) ||
                !product(static_cast<std::size_t>(noise.wang_colors), static_cast<std::size_t>(noise.wang_colors), lutCount) ||
                !product(lutCount, lutCount, lutCount)) {
                return malformed(diagnostic, "noise.dimensions");
            }
        }
        return exact_span(noise.stbn, stbnCount, "noise.stbn", diagnostic) &&
               exact_span(noise.wang_tiles, wangCount, "noise.wang_tiles", diagnostic) &&
               exact_span(noise.wang_lut, lutCount, "noise.wang_lut", diagnostic);
    }

} // namespace

namespace JuicerCuda {
    std::uint64_t spectral_binding_digest(const FjPreparedHostData& source) {
        static_assert(std::endian::native == std::endian::little);
        const bool print = source.route == FJ_ROUTE_NEGATIVE_PRINT || source.route == FJ_ROUTE_POSITIVE_PRINT;
        const auto& key = print ? source.print_profile_key : source.film_profile_key;
        const auto& spectra = source.scanner_spectra;
        const auto& color = source.output_color;
        const auto& encoding = color.encoding;
        std::uint64_t digest = Hash::kFnvOffset;
        const auto word = [&digest](auto value) {
            Hash::hash_bytes_update(digest, &value, sizeof(value));
        };
        const auto samples = [&word](std::span<const float> values) {
            for (const float value : values) {
                if (std::isnan(value)) {
                    word(std::uint32_t{0x7fc00000});
                } else {
                    word(value == 0.0F ? std::uint32_t{0} : std::bit_cast<std::uint32_t>(value));
                }
            }
        };
        word(std::uint32_t{1});
        word(source.route);
        word(static_cast<std::uint64_t>(key.count));
        Hash::hash_bytes_update(digest, key.data, key.count);
        word(print ? source.print_profile_asset_version : source.film_profile_asset_version);
        for (const auto& lane : {spectra.dye_c, spectra.dye_m, spectra.dye_y, spectra.weighted_x, spectra.weighted_y, spectra.weighted_z}) {
            samples(floats(lane));
        }
        word(static_cast<std::uint8_t>(spectra.base_density.count != 0));
        samples(floats(spectra.base_density));
        samples(std::span<const float>{&spectra.inverse_y_normalization, 1});
        samples(color.illuminant_xyz);
        samples(color.cat02);
        samples(color.xyz_to_rgb);
        word(color.color_space);
        word(color.flags);
        word(encoding.schema);
        word(encoding.cctf_kind);
        const std::array coefficients{encoding.gamma, encoding.a, encoding.b, encoding.c, encoding.d, encoding.linear_cutoff};
        samples(coefficients);
        samples(encoding.dwg_to_output);
        return digest;
    }
} // namespace JuicerCuda

namespace {
    bool validate_frame_binding(const FjPreparedHostData& source, const JuicerCuda::ExecutionFrame& frame, const JuicerCuda::ResourceManager::SubmissionSnapshot& snapshot, std::string& diagnostic) {
        const auto& color = source.output_color;
        const std::uint64_t activeGamutHash = (color.flags & FJ_COLOR_GAMUT_COMPRESSION) != 0 ? color.gamut_recipe_hash : 0;
        const auto scannerHash = Hash::hash_uint64_values({JuicerCuda::spectral_binding_digest(source), activeGamutHash});
        const auto expected = JuicerCuda::ResourceManager::make_key_digests(
            source.recipe_hash, source.dir_couplers.hash, scannerHash, source.auto_exposure.hash);
        const double frameFloor = std::floor(frame.timeFrames);
        if (source.recipe_hash == 0 || snapshot.instanceToken.value == 0 || snapshot.snapshotId == 0 ||
            snapshot.keyDigests.uploadCoreHash != expected.uploadCoreHash ||
            snapshot.keyDigests.dirHash != expected.dirHash ||
            snapshot.keyDigests.scannerHash != expected.scannerHash ||
            snapshot.keyDigests.autoExposureHash != expected.autoExposureHash ||
            !std::isfinite(frame.timeFrames) || frame.timeFrames < -0x1p63 || frame.timeFrames >= 0x1p63 ||
            snapshot.frameToken.value != static_cast<std::uint64_t>(static_cast<std::int64_t>(frameFloor))) {
            return malformed(diagnostic, "submission_identity");
        }
        const auto sameRect = [](const FjRect& rect, const JuicerCuda::FrameRect& expectedRect) {
            return rect.x1 == expectedRect.x1 && rect.y1 == expectedRect.y1 &&
                   rect.x2 == expectedRect.x2 && rect.y2 == expectedRect.y2;
        };
        const auto sameExtent = [](const FjExtent& extent, const JuicerCuda::FrameRect& rect) {
            return extent.x == rect.x1 && extent.y == rect.y1 &&
                   extent.width == rect.x2 - rect.x1 && extent.height == rect.y2 - rect.y1;
        };
        const auto& meter = source.auto_exposure;
        const auto metering = JuicerCuda::make_auto_exposure_preview_descriptor(
            frame.sourceBounds, frame.sourceBounds, static_cast<Spektrafilm::AutoExposureMethod>(meter.method));
        if (!sameRect(meter.source_bounds, frame.sourceBounds) || !sameRect(meter.meter_bounds, frame.sourceBounds) ||
            meter.preview_width != metering.previewWidth || meter.preview_height != metering.previewHeight || meter.hash != metering.hash) {
            return malformed(diagnostic, "auto_exposure.frame");
        }
        if (source.spatial_dir.active &&
            (!source.dir_couplers.active || source.spatial_dir.recipe_hash != source.dir_couplers.hash ||
             !sameExtent(source.spatial_dir.full_frame_extent, frame.renderWindow) ||
             !sameExtent(source.spatial_dir.full_frame_extent, frame.fullFrameExtent))) {
            return malformed(diagnostic, "spatial_dir.frame");
        }
        if (source.grain.recipe_hash != 0 &&
            (!sameExtent(source.grain.render_extent, frame.renderWindow) ||
             !sameExtent(source.grain.full_frame_extent, frame.fullFrameExtent) ||
             source.grain.session_seed != frame.sessionSeed || source.grain.clip_token != frame.clipToken ||
             source.grain.pixel_size_um != frame.pixelSizeUm ||
             source.grain.frame0 != static_cast<std::int64_t>(frameFloor) ||
             source.grain.frame_alpha != static_cast<float>(std::clamp(frame.timeFrames - frameFloor, 0.0, 1.0)))) {
            return malformed(diagnostic, "grain.frame");
        }
        if (source.effects.hash != 0 &&
            (!sameExtent(source.effects.render_extent, frame.renderWindow) ||
             !sameExtent(source.effects.full_frame_extent, frame.fullFrameExtent) ||
             source.effects.full_frame_extent.x != frame.effectsGeometry.pixelDefinition.x ||
             source.effects.full_frame_extent.y != frame.effectsGeometry.pixelDefinition.y ||
             source.effects.full_frame_extent.width != frame.effectsGeometry.pixelDefinition.width ||
             source.effects.full_frame_extent.height != frame.effectsGeometry.pixelDefinition.height ||
             source.effects.session_seed != frame.sessionSeed || source.effects.clip_token != frame.clipToken)) {
            return malformed(diagnostic, "effects.frame");
        }
        if ((source.optics.diffusion_hash != 0 || source.optics.highlight_boost.recipe_hash != 0) &&
            (!sameExtent(source.optics.full_frame, frame.sourceBounds) ||
             !sameExtent(source.optics.full_frame, frame.renderWindow) ||
             !sameExtent(source.optics.full_frame, frame.fullFrameExtent))) {
            return malformed(diagnostic, "optics.frame");
        }
        if (!std::isfinite(source.enlarger_exposure_abs_bound) || source.enlarger_exposure_abs_bound < 0.0) {
            return malformed(diagnostic, "enlarger_exposure_abs_bound");
        }
        return true;
    }

    JuicerCuda::PrintResourceInput decode_print(const FjPrint& print) {
        JuicerCuda::PrintResourceInput out;
        out.filmChannelDensityCmy = channel_samples(print.film_density_cmy);
        out.filmBaseDensity = floats(print.film_base_density);
        out.printLogExposure = floats(print.log_exposure);
        out.printDensityCurvesCmy = channel_samples(print.density_cmy);
        out.printSensitivityCmy = channel_samples(print.sensitivity_cmy);
        out.mainIlluminant = floats(print.main_illuminant);
        out.preflashIlluminant = floats(print.preflash_illuminant);
        std::copy_n(print.preflash_raw_cmy, 3, out.preflashRawCmy.begin());
        out.normalizer = print.normalizer;
        auto& descriptors = out.descriptors;
        descriptors.filmDensityTablesHash = print.film_density_hash;
        descriptors.profileTablesHash = print.profile_tables_hash;
        descriptors.mainIlluminantHash = print.main_illuminant_hash;
        descriptors.preflashIlluminantHash = print.preflash_illuminant_hash;
        descriptors.mainCmyCc = {print.main_cc_cmy[0], print.main_cc_cmy[1], print.main_cc_cmy[2]};
        descriptors.preflashActive = (print.flags & FJ_PRINT_PREFLASH) != 0;
        return out;
    }

} // namespace

namespace JuicerCuda {

    bool execute_prepared_host_data(
        JuicerProcess::Root& root,
        const FjPreparedHostData& source,
        const ExecutionFrame& frame,
        ResourceManager::SubmissionSnapshot& snapshot,
        PendingContextLossRecovery& recovery,
        FjAbortCallback abortCallback,
        std::string& diagnostic,
        const FjHostPreparation* hostPreparation,
        bool thumbnail) {
        diagnostic.clear();
        PreparedDescriptors descriptors;
        if (!decode_prepared_descriptors(source, descriptors, diagnostic, frame.renderWindow) || !validate_spans(source, diagnostic) ||
            !validate_frame_binding(source, frame, snapshot, diagnostic)) {
            return false;
        }
        const ExecutionFrame boundFrame{
            frame.sourceBounds, frame.renderWindow, frame.fullFrameExtent, frame.sourceBase, frame.source, frame.destination, frame.sourceRowBytes, frame.destinationRowBytes, frame.components, frame.stream, descriptors.diffusion, descriptors.halation, frame.effectsGeometry, frame.pixelSizeUm, frame.timeFrames, frame.frameRate, frame.sessionSeed, frame.clipToken, frame.autoExposureDescriptor, frame.traceInfo, frame.traceVerbose};
        const auto& exposure = source.film_exposure;
        const auto& development = source.film_development;
        const auto& dir = source.dir_couplers;
        const bool print = Spektrafilm::scan_route_is_print(descriptors.route);
        FocusedRouteResourceInput focused;
        focused.route = descriptors.route;
        focused.filmRaw = {static_cast<Spektrafilm::RgbToRawMethod>(exposure.method), channel_samples(exposure.sensitivity_rgb), exposure.sensitivity_hash, exposure.tc_lut_hash};
        focused.filmDevelop.logExposure = floats(development.log_exposure);
        focused.filmDevelop.normalizedDensityCurvesRgb = channel_samples(development.density_rgb);
        focused.filmDevelop.normalizedDensityCurvesHash = development.density_curves_hash;
        focused.filmDevelop.densityCurvesLayersHash = development.density_layers_hash;
        focused.wantDensityLayers = (source.grain.flags & FJ_GRAIN_SUBLAYERS) != 0;
        focused.filmDevelop.densityCurvesLayersRequired = focused.wantDensityLayers;
        for (std::size_t channel = 0; channel < 3; ++channel) {
            focused.dirCouplers.shares[channel] = floats(dir.shares[channel]);
            focused.dirCouplers.scale[channel] = {dir.scale[channel].data, dir.scale[channel].count};
            focused.dirCouplers.hold[channel] = {dir.hold[channel].data, dir.hold[channel].count};
            for (std::size_t layer = 0; layer < 3; ++layer) {
                focused.filmDevelop.densityCurvesLayers[layer][channel] = floats(development.density_layers[layer][channel]);
            }
        }
        focused.dirCouplers.active = dir.active != 0;
        focused.dirCouplers.hash = dir.hash;
        const auto& spectra = source.scanner_spectra;
        focused.scannerTables = {floats(spectra.dye_c), floats(spectra.dye_m), floats(spectra.dye_y), floats(spectra.weighted_x), floats(spectra.weighted_y), floats(spectra.weighted_z), floats(spectra.base_density), spectra.inverse_y_normalization};
        focused.exposureSampleCount = 81;
        focused.exposureIlluminant = floats(exposure.mallett_illuminant);
        focused.filmTcLut = floats(exposure.tc_lut_rgba);
        focused.mallettBasis = floats(exposure.mallett_basis);
        focused.mallettAvailable = exposure.method == FJ_RAW_MALLETT_2019;
        focused.mallettRows = focused.mallettAvailable ? 81 : 0;
        focused.mallettColumns = focused.mallettAvailable ? 3 : 0;
        focused.outputGamut = {floats(source.output_color.gamut_cmax), source.output_color.gamut_table_hash, source.output_color.gamut_recipe_hash, descriptors.outputGamut.enabled};

        std::copy_n(exposure.input_rgb_to_xyz, 9, focused.inputRgbToXyz.begin());
        std::copy_n(exposure.input_xyz_adapt, 9, focused.inputXyzAdapt.begin());
        std::copy_n(exposure.xyz_to_linear_srgb, 9, focused.xyzToLinearSrgb.begin());
        focused.applyInputChromaticAdapt = (exposure.flags & FJ_FILM_ADAPT_INPUT) != 0;

        FilmPayloadInput film;
        film.inputColorSpace = static_cast<int>(exposure.input_color_space);
        film.inputCctfDecoding = (exposure.flags & FJ_FILM_DECODE_CCTF) != 0;
        film.method = focused.filmRaw.rgbToRawMethod;
        film.manualExposureEv = exposure.manual_exposure_ev;
        film.mallettGreenMidgrayScale = exposure.mallett_green_midgray_scale;
        film.sensitivityHash = exposure.sensitivity_hash;
        film.densityCurvesHash = development.density_curves_hash;
        film.densitySampleCount = development.log_exposure.count;
        std::copy_n(development.gamma_rgb, 3, film.gammaRgb.begin());
        film.dirActive = dir.active != 0;
        for (std::size_t channel = 0; channel < 3; ++channel) {
            std::copy_n(dir.weights[channel], 3, film.dirWeights[channel].begin());
        }
        film.dirHash = dir.hash;

        const auto& noise = source.noise;
        const StaticNoiseInput staticNoise{bytes(noise.stbn), bytes(noise.wang_tiles), bytes(noise.wang_lut), noise.stbn_width, noise.stbn_height, noise.stbn_frames, noise.wang_width, noise.wang_height, static_cast<int>(noise.wang_tile_count), noise.wang_colors};
        const std::string_view filmKey = source.film_profile_key.count == 0
                                             ? std::string_view{}
                                             : std::string_view(source.film_profile_key.data, source.film_profile_key.count);
        JuicerProcess::Root::PreparationIdentity identity;
        identity.scanRoute = descriptors.route;
        identity.capturePolarity = descriptors.capturePolarity;
        identity.filmProfileKey = filmKey;
        identity.filmProfileAssetVersionToken = source.film_profile_asset_version;
        if (print) {
            identity.paperProfileKey = {source.print_profile_key.data, source.print_profile_key.count};
            identity.paperProfileAssetVersionToken = source.print_profile_asset_version;
        }
        identity.scatterHalationHash = source.optics.scatter_halation.recipe_hash;
        identity.highlightBoostHash = source.optics.highlight_boost.recipe_hash;
        identity.grainHash = source.grain.recipe_hash;
        identity.grainDensityLayersHash = development.density_layers_hash;
        identity.grainActive = (source.grain.flags & FJ_GRAIN_ACTIVE) != 0;
        identity.effectsHash = source.effects.recipe_hash;
        identity.effectsActive = descriptors.effects.has_value();
        JuicerProcess::Root::PreparedFrameInput preparation{
            identity, focused, descriptors.color, descriptors.outputGamut, {}, &descriptors.post, &descriptors.spatialDir, descriptors.diffusion ? &*descriptors.diffusion : nullptr, descriptors.halation ? &*descriptors.halation : nullptr, descriptors.grain, descriptors.effects, &staticNoise, frame.renderWindow.x2 - frame.renderWindow.x1, frame.renderWindow.y2 - frame.renderWindow.y1};
        preparation.highlightBoostDescriptor = descriptors.highlightBoost ? &*descriptors.highlightBoost : nullptr;
        preparation.grainV2 = source.film_grain;
        preparation.enlargerExposureAbsBound = source.enlarger_exposure_abs_bound;
        if (source.film_grain && descriptors.grain) {
            diagnostic = "conflicting grain models";
            return false;
        }
        if (thumbnail && (source.film_grain || descriptors.grain)) {
            diagnostic = "thumbnail contains an active grain recipe";
            return false;
        }
        preparation.thumbnail = thumbnail;
        if (print) {
            preparation.print = decode_print(source.print);
        }
        execute_prepared(root, {preparation, descriptors, film, exposure.route_correction_scale, source.print.exposure, source.print.preflash_exposure, source.print.glare_hash, (exposure.flags & FJ_FILM_AUTO_EXPOSURE) != 0, boundFrame, snapshot, hostPreparation}, recovery, abortCallback);
        return true;
    }

} // namespace JuicerCuda
