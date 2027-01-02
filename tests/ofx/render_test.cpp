#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "instance_host.h"
#include "host_reference.h"

#include "juicer_ofx_api.h"

namespace {
    using ofx_test::InstanceCall;
    using ofx_test::InstanceHost;
    using ofx_test::InstanceValue;
    constexpr auto kFallbackFilm = "kodak_portra_400";
    constexpr auto kFallbackPrint = "kodak_portra_endura";
    constexpr auto kCudaRequirementId = "FilmJuicerCudaRequired";
    constexpr auto kCudaRequirementText = "Film-Juicer requires CUDA to render.";
    struct Result {
        OfxStatus status = kOfxStatOK;
        std::vector<InstanceCall> calls;
        std::size_t sourceReleases = 0;
        std::size_t outputReleases = 0;
    };
    using ofx_test::reference::Json;
    Json referenceRows = Json::array();
    std::size_t referenceCursor = 0;
    std::string referenceGroup;
    Json encode(const Result& result) {
        return Json::array({result.status, ofx_test::reference::calls(result.calls), result.sourceReleases, result.outputReleases});
    }
    Result decode(const Json& item) {
        if (!item.is_array() || item.size() != 4) {
            throw std::runtime_error("render reference shape");
        }
        Result result{item[0].get<int>(), ofx_test::reference::instance_calls(item[1]), item[2].get<std::size_t>(), item[3].get<std::size_t>()};
        if (encode(result) != item) {
            throw std::runtime_error("render reference encoding");
        }
        return result;
    }
    void expect_grain_v2_capture() {
        std::size_t captures = 0;
        for (auto& row : referenceRows) {
            auto expected = decode(row[1]);
            const auto next = std::find_if(expected.calls.begin(), expected.calls.end(), [](const auto& call) {
                return call.operation == "param_get" && call.target == "FilmDustAmount";
            });
            if (next == expected.calls.end()) {
                continue;
            }
            expected.calls.insert(next, {"param_get", "GrainModel", {}, 0, {std::string("current")}, next->scope});
            row[1] = encode(expected);
            ++captures;
        }
        if (captures != 12) {
            throw std::runtime_error("Grain v2 render capture membership");
        }
    }
    struct Fault {
        std::string_view operation;
        OfxStatus status = kOfxStatOK;
        int occurrence = 1;
    };
    struct NullGetter {
        std::string_view property;
        int occurrence = 1;
    };
    struct ImageSpec {
        std::string_view components = kOfxImageComponentRGBA;
        std::string_view depth = kOfxBitDepthFloat;
        OfxRectI bounds{0, 0, 4, 3};
    };
    struct RenderInput {
        std::string_view film = "film-key";
        std::string_view print = "print-key";
        double time = 0.0;
        bool cuda = false;
        OfxRectI window{0, 0, 4, 3};
        bool streamPresent = false;
        ImageSpec source{};
        bool sourceAvailable = true;
        bool outputAvailable = true;
        OfxStatus sourceStatus = kOfxStatOK;
        OfxStatus outputStatus = kOfxStatOK;
        OfxStatus outputReleaseStatus = kOfxStatOK;
        std::string_view missingActionProperty = "";
        Fault fault{};
        NullGetter nullGetter{};
        std::optional<std::array<double, 2>> scatterControls = std::nullopt;
    };
    struct ExpectedProfileReads {
        std::string_view film;
        std::string_view print;
        std::size_t count;
        OfxStatus status;
    };
    void require(bool condition, std::string_view message) {
        if (!condition) {
            throw std::runtime_error(std::string(message));
        }
    }
    void expect_cuda_requirement_messages() {
        constexpr std::array ids{
            "non_cuda/keys", "non_cuda/film_empty", "non_cuda/print_empty", "non_cuda/both_empty", "non_cuda/film_status/status_0", "non_cuda/print_status/status_0", "non_cuda/film_status/status_12", "non_cuda/print_status/status_12", "non_cuda/film_status/status_13", "non_cuda/print_status/status_13", "non_cuda/film_status/status_14", "non_cuda/print_status/status_14", "non_cuda/args/stream_dimension_status", "time/non_cuda"};
        for (const auto* id : ids) {
            const auto row = std::find_if(referenceRows.begin(), referenceRows.end(), [&](const auto& entry) {
                return entry.at(0) == id;
            });
            require(row != referenceRows.end(), "missing archived CUDA requirement case");
            auto expected = decode(row->at(1));
            require(expected.status == kOfxStatErrFatal && !expected.calls.empty() &&
                        expected.calls.back().operation == "param_get" && expected.calls.back().target == "PrintProfileKey",
                    "archived CUDA requirement message position");
            expected.calls.push_back({"message", "effect.0", kOfxMessageError, 0, {std::string(kCudaRequirementId), std::string(kCudaRequirementText)}, {}, kOfxStatOK});
            row->at(1) = encode(expected);
        }
    }
    OfxStatus action(OfxPlugin* plugin, const char* name, const void* effect = nullptr, OfxPropertySetHandle input = nullptr, OfxPropertySetHandle output = nullptr) {
        return plugin->mainEntry(name, effect, input, output);
    }
    void set_render_args(InstanceHost& host, double time = 0.0, bool cuda = false, OfxRectI window = {0, 0, 4, 3}, bool streamPresent = false) {
        auto* args = host.action_args();
        host.set_property(args, kOfxPropTime, {time});
        host.set_property(args, kOfxImageEffectPropRenderScale, {1.0, 1.0});
        host.set_property(args, kOfxImageEffectPropRenderWindow, {window.x1, window.y1, window.x2, window.y2});
        host.set_property(args, kOfxImageEffectPropOpenCLEnabled, {0});
        host.set_property(args, kOfxImageEffectPropCudaEnabled, {cuda ? 1 : 0});
        host.set_property(args, kOfxImageEffectPropMetalEnabled, {0});
        host.set_property(args, kOfxImageEffectPropOpenCLCommandQueue, {static_cast<void*>(nullptr)});
        host.set_property(args, kOfxImageEffectPropMetalCommandQueue, {static_cast<void*>(nullptr)});
        host.set_property(args, kOfxImageEffectPropSequentialRenderStatus, {0});
        host.set_property(args, kOfxImageEffectPropInteractiveRenderStatus, {0});
        host.set_property(args, kOfxImageEffectPropRenderQualityDraft, {0});
        host.set_property(args, kOfxImageEffectPropFieldToRender, {std::string(kOfxImageFieldNone)});
        if (streamPresent) {
            host.set_property(args, kOfxImageEffectPropCudaStream, {static_cast<void*>(nullptr)});
        } else {
            host.set_property(args, kOfxImageEffectPropCudaStream, {});
        }
    }
    void set_image(InstanceHost& host, OfxImageEffectHandle effect, std::string_view clip, const ImageSpec& image) {
        host.set_clip_property(effect, clip, kOfxImageEffectPropPixelDepth, {std::string(image.depth)});
        host.set_clip_property(effect, clip, kOfxImageEffectPropSupportedComponents, {std::string(image.components)});
        host.set_image_property(effect, clip, kOfxImagePropData, {static_cast<void*>(nullptr)});
        host.set_image_property(effect, clip, kOfxImagePropBounds, {image.bounds.x1, image.bounds.y1, image.bounds.x2, image.bounds.y2});
        host.set_image_property(effect, clip, kOfxImagePropRowBytes, {(image.bounds.x2 - image.bounds.x1) * 4 * static_cast<int>(sizeof(float))});
        host.set_image_property(effect, clip, kOfxImageEffectPropPixelDepth, {std::string(image.depth)});
        host.set_image_property(effect, clip, kOfxImageEffectPropComponents, {std::string(image.components)});
        host.set_image_property(effect, clip, kOfxImageEffectPropPreMultiplication, {std::string("OfxImageAlphaUnPremultiplied")});
        host.set_image_property(effect, clip, kOfxImagePropField, {std::string(kOfxImageFieldNone)});
        host.set_image_property(effect, clip, kOfxImagePropUniqueIdentifier, {std::string(clip) + "-image"});
        host.set_image_property(effect, clip, kOfxImagePropRegionOfDefinition, {image.bounds.x1, image.bounds.y1, image.bounds.x2, image.bounds.y2});
        host.set_image_property(effect, clip, kOfxImageEffectPropRenderScale, {1.0, 1.0});
        host.set_image_property(effect, clip, kOfxImagePropPixelAspectRatio, {1.0});
        host.set_clip_region(effect, clip, {static_cast<double>(image.bounds.x1), static_cast<double>(image.bounds.y1), static_cast<double>(image.bounds.x2), static_cast<double>(image.bounds.y2)});
    }
    Result run(OfxPlugin* plugin, InstanceHost& host, const RenderInput& input, std::string_view referenceId = {}) {
        if (!referenceId.empty()) {
            if (referenceCursor >= referenceRows.size()) {
                throw std::runtime_error("missing render reference row");
            }
            const auto& row = referenceRows[referenceCursor++];
            if (!row.is_array() || row.size() != 2 || row[0] != referenceGroup + "/" + std::string(referenceId)) {
                throw std::runtime_error("render reference row order");
            }
            auto expected = decode(row[1]);
            const auto amount = std::ranges::find_if(expected.calls, [](const auto& call) {
                return call.operation == "param_get" && call.target == "PrintPreflash";
            });
            if (amount != expected.calls.end()) {
                require(amount->values == std::vector<InstanceValue>{0.0},
                        "archived render uses an inactive preflash grade");
                const InstanceCall timed{"param_get_time", "PrintPreflash", {}, 0, {input.time, 0.0}, amount->scope};
                expected.calls.erase(amount);
                const auto oldInitialization = std::ranges::find_if(expected.calls, [](const auto& call) {
                    return call.operation == "param_get" && call.target == "CouplersGammaUseStock";
                });
                const auto firstTimedControl = std::ranges::find_if(expected.calls, [](const auto& call) {
                    return call.operation == "param_get" && call.target == "HalationActive";
                });
                require(oldInitialization < firstTimedControl && firstTimedControl != expected.calls.end(),
                        "archived first-render stock initialization boundary");
                expected.calls.erase(oldInitialization, firstTimedControl);
                const auto lastControl = std::ranges::find_if(expected.calls, [](const auto& call) {
                    return call.operation == "param_get" && call.target == "OutputGamutCompression";
                });
                require(lastControl != expected.calls.end(), "archived render settles capture before the timed amount");
                const auto clip = InstanceCall{"param_get", "ClipOutput", {}, 0, {0}, lastControl->scope};
                const auto inserted = expected.calls.insert(lastControl, clip);
                expected.calls.insert(inserted + 2, timed);
                const auto gamma = std::ranges::find_if(expected.calls, [](const auto& call) {
                    return call.operation == "param_get" && call.target == "PrintGammaFactor";
                });
                require(gamma != expected.calls.end() && gamma->status == kOfxStatOK, "archived Print gamma getter");
                const auto index = gamma - expected.calls.begin();
                const auto scope = gamma->scope;
                for (std::size_t i = 0; i < ofx_test::kPrintToneParameters.size(); ++i) {
                    expected.calls.insert(expected.calls.begin() + index + static_cast<std::ptrdiff_t>(i + 1),
                                          {"param_get", std::string(ofx_test::kPrintToneParameters[i]), {}, 0, {0.0}, scope});
                }
            }
            for (auto& call : expected.calls) {
                if (call.operation == "param_get") {
                    call.operation = "param_get_time";
                    call.values.insert(call.values.begin(), input.time);
                }
            }
            return expected;
        }
        require(plugin != nullptr, "reference descriptor reacquired before Load");
        plugin->setHost(host.binding());
        require(action(plugin, kOfxActionLoad) == kOfxStatOK, "plugin load");
        require(action(plugin, kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args()) == kOfxStatOK, "describe filter context");
        auto* const effect = host.create_effect();
        require(action(plugin, kOfxActionCreateInstance, effect) == kOfxStatOK, "create render instance");
        host.set_value(effect, "FilmProfileKey", {std::string(input.film)});
        host.set_value(effect, "PrintProfileKey", {std::string(input.print)});
        if (input.scatterControls) {
            host.set_value(effect, "HalationActive", {1});
            host.set_value(effect, "HalationScatterAmount", {(*input.scatterControls)[0]});
            host.set_value(effect, "HalationScatterSpatialScale", {(*input.scatterControls)[1]});
        }
        host.set_effect_property(effect, kOfxImageEffectPropFrameRate, {24.0});
        host.set_clip_property(effect, "Source", kOfxImageEffectPropFrameRate, {24.0});
        host.set_clip_property(effect, "Output", kOfxImageEffectPropFrameRate, {24.0});
        set_image(host, effect, "Source", input.source);
        set_image(host, effect, "Output", ImageSpec{});
        host.set_image_available(effect, "Source", input.sourceAvailable);
        host.set_image_available(effect, "Output", input.outputAvailable);
        host.set_image_get_status(effect, "Source", input.sourceStatus);
        host.set_image_get_status(effect, "Output", input.outputStatus);
        host.set_image_release_status(effect, "Output", input.outputReleaseStatus);
        set_render_args(host, input.time, input.cuda, input.window, input.streamPresent);
        if (!input.missingActionProperty.empty()) {
            host.set_property(host.action_args(), std::string(input.missingActionProperty), {});
        }
        if (!input.fault.operation.empty()) {
            host.fail_on_nth(input.fault.occurrence, std::string(input.fault.operation), input.fault.status);
        }
        if (!input.nullGetter.property.empty()) {
            host.null_on_nth("get_string/" + std::string(input.nullGetter.property), input.nullGetter.occurrence);
        }
        host.clear_calls();
        Result result;
        result.status = action(plugin, kOfxImageEffectActionRender, effect, host.action_args(), host.output_args());
        result.calls = host.calls();
        result.sourceReleases = host.image_release_count(effect, "Source");
        result.outputReleases = host.image_release_count(effect, "Output");
        require(action(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "destroy render instance");
        require(action(plugin, kOfxActionUnload) == kOfxStatOK, "plugin unload");
        require(!host.callback_error(), "host callback did not throw");
        return result;
    }
    void same(const Result& reference, const Result& candidate, std::string_view id) {
        require(reference.status == candidate.status, std::string(id) + ": status differs from C++ mainEntry");
        auto legacyCalls = candidate.calls;
        std::vector<std::string> thumbnailQueries;
        std::erase_if(legacyCalls, [&](const auto& call) {
            // This archived host never supplies the Resolve thumbnail property.
            if (call.operation == "dimension" && call.property == "kOfxImageClipPropThumbnail" &&
                call.status == kOfxStatOK) {
                thumbnailQueries.push_back(call.target);
                return true;
            }
            return call.operation == "param_get_time" && ofx_test::reference::advanced_halation_parameter(call.target);
        });
        require(thumbnailQueries.empty() || thumbnailQueries == std::vector<std::string>{"Source", "Output"},
                std::string(id) + ": unexpected thumbnail property queries");
        const auto expectedCalls = ofx_test::reference::calls(reference.calls);
        require(expectedCalls == ofx_test::reference::calls(legacyCalls), std::string(id) + ": callback trace differs from reference");
        require(reference.sourceReleases == candidate.sourceReleases, std::string(id) + ": Source release count differs");
        require(reference.outputReleases == candidate.outputReleases, std::string(id) + ": Output release count differs");
        if (id == "source_reply_yes") {
            const auto grainModelCall = std::find_if(reference.calls.begin(), reference.calls.end(), [](const auto& call) {
                return call.operation == "param_get_time" && call.target == "GrainModel";
            });
            if (grainModelCall != reference.calls.end()) {
                const auto index = grainModelCall - reference.calls.begin();
                auto altered = legacyCalls;
                altered.erase(altered.begin() + index);
                require(expectedCalls != ofx_test::reference::calls(altered), "render accepted a missing Grain v2 model getter");
                altered = legacyCalls;
                std::iter_swap(altered.begin() + index, altered.begin() + index - 1);
                require(expectedCalls != ofx_test::reference::calls(altered), "render accepted a misplaced Grain v2 model getter");
                altered = legacyCalls;
                altered.front().operation = "altered";
                require(expectedCalls != ofx_test::reference::calls(altered), "render accepted a changed ordinary call");
            }
        }
        if (id == "keys") {
            auto altered = reference;
            altered.status = -100;
            require(altered.status != candidate.status, "candidate accepted altered render status");
            altered = reference;
            require(altered.calls.size() > 1, "render reference order boundary");
            std::swap(altered.calls[0], altered.calls[1]);
            require(ofx_test::reference::calls(altered.calls) != ofx_test::reference::calls(legacyCalls),
                    "candidate accepted reordered render calls");
        }
    }
    void halation_capture(OfxPlugin* plugin) {
        const struct Case {
            std::string_view name;
            std::array<double, 2> values;
            Fault fault;
            OfxStatus status;
            std::string_view lastHalationRead;
            std::string_view diagnostic;
        } cases[]{
            {"valid scalars reach shape capture", {0.0, 2.0}, {"param_get_time/HalationScatterCoreSigmaUm", kOfxStatErrBadIndex}, kOfxStatErrBadIndex, "HalationScatterCoreSigmaUm", ""},
            {"host read wins over invalid scalars", {3.0, -1.0}, {"param_get_time/HalationScatterSpatialScale", kOfxStatErrBadHandle}, kOfxStatErrBadHandle, "HalationScatterSpatialScale", ""},
            {"first invalid scalar wins", {3.0, -1.0}, {}, kOfxStatErrFatal, "HalationSpatialScale", "InvalidAuthoredControl component=scatter_halation field=scatter_amount reason=above_maximum"},
            {"next invalid scalar reaches the caller", {1.0, -1.0}, {}, kOfxStatErrFatal, "HalationSpatialScale", "InvalidAuthoredControl component=scatter_halation field=scatter_spatial_scale reason=below_minimum"},
        };
        for (const auto& test : cases) {
            InstanceHost host;
            const auto result = run(plugin, host, RenderInput{.cuda = true, .fault = test.fault, .scatterControls = test.values});
            require(result.status == test.status, test.name);
            require(result.sourceReleases == 1 && result.outputReleases == 1, test.name);
            std::string_view lastHalationRead;
            std::vector<std::string_view> diagnostics;
            for (const auto& call : result.calls) {
                if (call.operation == "param_get_time" && call.target.starts_with("Halation")) {
                    lastHalationRead = call.target;
                }
                if (call.operation == "message" && std::get<std::string>(call.values.at(0)) == "FilmJuicerRenderAdmission") {
                    diagnostics.push_back(std::get<std::string>(call.values.at(1)));
                }
            }
            require(lastHalationRead == test.lastHalationRead, test.name);
            if (test.diagnostic.empty()) {
                require(diagnostics.empty(), test.name);
            } else {
                require(diagnostics.size() == 1 && diagnostics.front().ends_with(test.diagnostic), test.name);
            }
            std::printf("halation capture: %.*s (OFX status %d)\n", static_cast<int>(test.name.size()), test.name.data(), result.status);
        }
    }

    void render_admission_diagnostics(OfxPlugin* plugin) {
        const struct Case {
            const char* name;
            const char* route;
            std::vector<std::pair<const char*, InstanceValue>> controls;
            const char* text;
        } cases[]{
            {"Unsupported input color space", "NegativeDirectScan", {{"InputColorSpace", 999}}, "Film-Juicer cannot use the selected input color space."},
            {"Negative Print, PrintExposure=1e40", "NegativePrintScan", {{"PrintExposure", 1.0e40}}, "The Print render has an invalid exposure, filter, glare, or scanner value."},
            {"Out-of-range shadow compression", "NegativePrintScan", {{ofx_test::kPrintToneParameters[0].data(), -1.001}}, "Shadow comp and Highlight comp must be between -1 and +1."},
            {"Nonfinite highlight compression", "NegativePrintScan", {{ofx_test::kPrintToneParameters[1].data(), std::numeric_limits<double>::quiet_NaN()}}, "Shadow comp and Highlight comp must be between -1 and +1."},
            {"Negative Direct, Camera Core Size=1e308", "NegativeDirectScan", {{"CameraDiffusionEnabled", 1}, {"CameraDiffusionCoreSize", 1.0e308}}, "Film-Juicer could not compute the camera diffusion group centers."},
        };
        for (const auto& test : cases) {
            InstanceHost host;
            plugin->setHost(host.binding());
            require(action(plugin, kOfxActionLoad) == kOfxStatOK, "admission diagnostics load");
            require(action(plugin, kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args()) == kOfxStatOK, "admission diagnostics describe");
            auto* const effect = host.create_effect();
            host.set_value(effect, "ScanRoute", {std::string(test.route)});
            host.set_value(effect, "FilmProfileKey", {std::string(kFallbackFilm)});
            host.set_value(effect, "PrintProfileKey", {std::string(kFallbackPrint)});
            host.set_value(effect, "SpectralUpsampling", {1});
            for (const auto& [name, value] : test.controls) {
                host.set_value(effect, name, {value});
            }
            require(action(plugin, kOfxActionCreateInstance, effect) == kOfxStatOK, "admission diagnostics create");
            set_image(host, effect, "Source", ImageSpec{});
            set_image(host, effect, "Output", ImageSpec{});
            set_render_args(host, 0.0, true);

            host.clear_calls();
            const auto status = action(plugin, kOfxImageEffectActionRender, effect, host.action_args());
            constexpr auto kId = "FilmJuicerRenderAdmission";
            unsigned messages = 0;
            for (const auto& call : host.calls()) {
                if (call.operation == "message") {
                    ++messages;
                    require(call.property == kOfxMessageError && call.status == kOfxStatOK &&
                                call.values == std::vector<InstanceValue>{std::string(kId), std::string(test.text)},
                            std::string(test.name) + ": message type, ID and text");
                }
            }
            require(status == kOfxStatErrFatal && messages == 1, std::string(test.name) + ": returns Fatal and reports once");
            require(host.image_release_count(effect, "Source") == 1 && host.image_release_count(effect, "Output") == 1,
                    std::string(test.name) + ": releases both images");
            require(!host.callback_error(), "admission diagnostics callback integrity");
            std::printf("%s: OFX=%d messages=%u ID=%s text=\"%s\"\n", test.name, status, messages, kId, test.text);
            require(action(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "admission diagnostics destroy");
            require(action(plugin, kOfxActionUnload) == kOfxStatOK, "admission diagnostics unload");
        }
    }

    void advanced_halation_admission(OfxPlugin* plugin) {
        InstanceHost host;
        plugin->setHost(host.binding());
        require(action(plugin, kOfxActionLoad) == kOfxStatOK, "advanced halation load");
        require(action(plugin, kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args()) == kOfxStatOK, "advanced halation describe");
        auto* const effect = host.create_effect();
        require(action(plugin, kOfxActionCreateInstance, effect) == kOfxStatOK, "advanced halation create");
        const OfxRectI bounds{0, 0, 16, 8};
        set_image(host, effect, "Source", ImageSpec{.bounds = bounds});
        set_image(host, effect, "Output", ImageSpec{.bounds = bounds});
        set_render_args(host, 0.0, true, bounds);
        host.set_value(effect, "CameraFilmFormatMm", {8.0});
        host.set_value(effect, "HalationScatterAmount", {0.0});
        host.set_value(effect, "HalationReflectionSource", {1});
        host.set_value(effect, "HalationStrengthRgb", {0.05, 0.0, 0.0});
        host.set_value(effect, "HalationFirstBounceSigmaUm", {600000.0, 65.0, 65.0});
        // A finite group centre (260 * 1e305) overflows only at frame radius preparation.
        host.set_value(effect, "CameraDiffusionEnabled", {1});
        host.set_value(effect, "CameraDiffusionFamily", {0});
        host.set_value(effect, "CameraDiffusionStrength", {1.0});
        host.set_value(effect, "CameraDiffusionBloomSize", {1.0e305});

        unsigned messages = 0;
        std::string text;
        bool leasesLive = false;
        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): The OFX host fixture fixes the callback argument order.
        (void)host.set_message_callback([&](std::string_view type, std::string_view id, std::string_view diagnostic) {
            ++messages;
            require(type == kOfxMessageError && id == "FilmJuicerRenderAdmission", "advanced halation message type and ID");
            leasesLive = host.image_release_count(effect, "Source") == 0 && host.image_release_count(effect, "Output") == 0;
            text = diagnostic;
            return kOfxStatFailed;
        });
        std::vector<std::string> releases;
        host.observe_image_release([&](std::string_view clip) {
            releases.emplace_back(clip);
        });
        host.clear_calls();
        const auto status = action(plugin, kOfxImageEffectActionRender, effect, host.action_args());
        std::printf("Advanced halation: OFX=%d messages=%u text=\"%s\"\n", status, messages, text.c_str());
        const bool reachedFrameRate = std::ranges::any_of(host.calls(), [](const auto& call) {
            return call.operation == "get_double" && call.property == kOfxImageEffectPropFrameRate;
        });
        require(status == kOfxStatErrFatal && !reachedFrameRate, "malformed diffusion rejects before frame submission");
        require(releases == std::vector<std::string>{"Output", "Source"}, "advanced halation releases Output then Source");

        host.set_value(effect, "CameraDiffusionBloomSize", {1.0});
        auto* const change = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "CameraDiffusionBloomSize"});
        require(action(plugin, kOfxActionInstanceChanged, effect, change) == kOfxStatReplyDefault, "restore camera bloom size");
        // Keep the 1,200 px first bounce. Stop at the last host read before GPU submission.
        host.fail_next("get_double/OfxImageEffectPropFrameRate", kOfxStatErrMemory);
        releases.clear();
        require(action(plugin, kOfxImageEffectActionRender, effect, host.action_args()) == kOfxStatErrMemory, "1200 px halation reaches frame rate before any GPU work");
        require(releases == std::vector<std::string>{"Output", "Source"}, "restored halation releases both images");
        require(action(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "advanced halation destroy");
        require(action(plugin, kOfxActionUnload) == kOfxStatOK, "advanced halation unload");
        require(!host.callback_error(), "advanced halation callback completed");
        require(messages == 1 && leasesLive, "advanced halation sends one message with both images live");
        require(text == "InvalidDiffusionFrameDescriptor field=camera_sample",
                "camera diffusion reports the calculated radius failure");
    }
    void require_getters(const Result& result, ExpectedProfileReads expected, std::string_view id) {
        std::vector<const InstanceCall*> reads;
        for (const auto& call : result.calls) {
            if (call.operation == "param_get_time" && (call.target == "FilmProfileKey" || call.target == "PrintProfileKey")) {
                reads.push_back(&call);
            }
        }
        require(reads.size() == expected.count, std::string(id) + ": ordered profile getter count");
        require(reads.front()->target == "FilmProfileKey", std::string(id) + ": Film getter first");
        if (expected.count == 2) {
            require(reads[1]->target == "PrintProfileKey", std::string(id) + ": Print getter second");
        }
        require(reads.front()->values == std::vector<InstanceValue>{2.25, std::string(expected.film)}, std::string(id) + ": Film raw getter value");
        if (expected.count == 2) {
            require(reads[1]->values == std::vector<InstanceValue>{2.25, std::string(expected.print)}, std::string(id) + ": Print raw getter value");
        }
        require(result.status == expected.status, std::string(id) + ": independent status");
        require(result.sourceReleases == 0 && result.outputReleases == 0, std::string(id) + ": non-CUDA fetched an image");
    }
    void non_cuda(OfxPlugin* referencePlugin, OfxPlugin* candidatePlugin) {
        std::vector<std::string> ids{"keys", "film_empty", "print_empty", "both_empty"};
        const struct ArgCase {
            std::string_view id;
            std::string_view fault;
            std::string_view missing;
            OfxStatus status;
            OfxStatus expected;
        } argCases[]{
            {"args/time_status", "get_double/OfxPropTime", "", kOfxStatErrMemory, kOfxStatErrMemory},
            {"args/scale_status", "get_double/OfxImageEffectPropRenderScale", "", kOfxStatErrUnsupported, kOfxStatErrMissingHostFeature},
            {"args/window_status", "get_int/OfxImageEffectPropRenderWindow", "", kOfxStatErrBadIndex, kOfxStatErrBadIndex},
            {"args/field_status", "get_string/OfxImageEffectPropFieldToRender", "", kOfxStatErrValue, kOfxStatFailed},
            {"args/missing_time", "", kOfxPropTime, kOfxStatOK, kOfxStatErrMissingHostFeature},
            {"args/missing_field", "", kOfxImageEffectPropFieldToRender, kOfxStatOK, kOfxStatErrMissingHostFeature},
            {"args/stream_dimension_status", "dimension/OfxImageEffectPropCudaStream", "", kOfxStatErrMemory, kOfxStatErrFatal}};
        for (const auto& test : argCases) {
            ids.emplace_back(test.id);
        }
        for (int status = kOfxStatOK; status <= kOfxStatReplyDefault; ++status) {
            ids.push_back("film_status/status_" + std::to_string(status));
            ids.push_back("print_status/status_" + std::to_string(status));
        }
        struct Case {
            std::string id;
            std::string film;
            std::string print;
            std::string_view fault;
            OfxStatus injected;
            OfxStatus expected;
            std::size_t expectedReads;
        } cases[]{
            {"keys", "film-key", "print-key", "", kOfxStatOK, kOfxStatErrFatal, 2},
            {"film_empty", "", "print-key", "", kOfxStatOK, kOfxStatErrFatal, 2},
            {"print_empty", "film-key", "", "", kOfxStatOK, kOfxStatErrFatal, 2},
            {"both_empty", "", "", "", kOfxStatOK, kOfxStatErrFatal, 2}};
        const auto accepted = [](OfxStatus status) {
            return status == kOfxStatOK || status == kOfxStatReplyYes ||
                   status == kOfxStatReplyNo || status == kOfxStatReplyDefault;
        };
        const auto expectedStatus = [&](OfxStatus status) {
            return accepted(status) ? kOfxStatErrFatal : status;
        };
        std::vector<Case> allCases(std::begin(cases), std::end(cases));
        for (int status = kOfxStatOK; status <= kOfxStatReplyDefault; ++status) {
            allCases.push_back({"film_status/status_" + std::to_string(status), "film-key", "print-key", "param_get_time/FilmProfileKey", status, expectedStatus(status), accepted(status) ? 2u : 1u});
            allCases.push_back({"print_status/status_" + std::to_string(status), "film-key", "print-key", "param_get_time/PrintProfileKey", status, expectedStatus(status), 2});
        }
        for (const auto& test : allCases) {
            InstanceHost referenceHost, candidateHost;
            const auto expected = run(referencePlugin, referenceHost, RenderInput{.film = test.film, .print = test.print, .time = 2.25, .fault = {.operation = test.fault, .status = test.injected}}, test.id);
            const auto actual = run(candidatePlugin, candidateHost, RenderInput{.film = test.film, .print = test.print, .time = 2.25, .fault = {.operation = test.fault, .status = test.injected}});
            same(expected, actual, test.id);
            require_getters(actual, ExpectedProfileReads{.film = test.film, .print = test.print, .count = test.expectedReads, .status = test.expected}, test.id);
            const auto reads = std::count_if(actual.calls.begin(), actual.calls.end(), [](const auto& call) {
                return call.operation == "param_get_time" && (call.target == "FilmProfileKey" || call.target == "PrintProfileKey");
            });
            require(reads == static_cast<std::ptrdiff_t>(test.expectedReads), test.id + ": first-failure getter prefix");
            for (const auto& call : actual.calls) {
                require(call.operation != "clip_get_image" && call.operation != "clip_release_image", std::string(test.id) + ": cutoff preceded image I/O");
            }
        }
        for (const auto& test : argCases) {
            InstanceHost referenceHost, candidateHost;
            const auto expected = run(referencePlugin, referenceHost, RenderInput{.film = "film-key", .print = "print-key", .time = 2.25, .missingActionProperty = test.missing, .fault = {.operation = test.fault, .status = test.status}}, test.id);
            const auto actual = run(candidatePlugin, candidateHost, RenderInput{.film = "film-key", .print = "print-key", .time = 2.25, .missingActionProperty = test.missing, .fault = {.operation = test.fault, .status = test.status}});
            same(expected, actual, test.id);
            require(actual.status == test.expected, std::string(test.id) + ": required/optional property status");
            require(std::none_of(actual.calls.begin(), actual.calls.end(), [](const auto& call) {
                        return call.operation == "clip_get_image" || call.operation == "clip_release_image";
                    }),
                    std::string(test.id) + ": action argument failure stopped before cutoff getter/image work");
            const auto profileReads = std::count_if(actual.calls.begin(), actual.calls.end(), [](const auto& call) {
                return call.operation == "param_get_time" && (call.target == "FilmProfileKey" || call.target == "PrintProfileKey");
            });
            if (std::string_view(test.id) == "args/stream_dimension_status") {
                require(profileReads == 2 && actual.status == kOfxStatErrFatal,
                        "optional stream dimension failure continues through required cutoff getters");
            } else {
                require(profileReads == 0,
                        std::string(test.id) + ": required argument failure precedes profile getters");
            }
            if (std::string_view(test.id) != "args/stream_dimension_status") {
                require(std::none_of(actual.calls.begin(), actual.calls.end(), [](const auto& call) {
                            return call.operation == "param_get_time";
                        }),
                        std::string(test.id) + ": required argument failure precedes profile getters");
            }
        }
    }
    void cuda_requirement_episodes(OfxPlugin* plugin) {
        InstanceHost host;
        plugin->setHost(host.binding());
        require(action(plugin, kOfxActionLoad) == kOfxStatOK, "CUDA requirement load");
        require(action(plugin, kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args()) == kOfxStatOK,
                "CUDA requirement describe");
        auto* const first = host.create_effect();
        auto* const fresh = host.create_effect();
        for (auto* effect : {first, fresh}) {
            require(action(plugin, kOfxActionCreateInstance, effect) == kOfxStatOK, "CUDA requirement create instance");
            host.set_value(effect, "FilmProfileKey", {std::string(kFallbackFilm)});
            host.set_value(effect, "PrintProfileKey", {std::string(kFallbackPrint)});
        }
        const auto render = [&](const void* effect) {
            return action(plugin, kOfxImageEffectActionRender, effect, host.action_args(), host.output_args());
        };
        unsigned messages = 0;
        (void)host.set_message_callback([&](std::string_view type, std::string_view id, std::string_view text) {
            require(type == kOfxMessageError && id == kCudaRequirementId && text == kCudaRequirementText,
                    "exact CUDA requirement message");
            if (++messages == 1) {
                require(render(first) == kOfxStatErrFatal, "reentrant non-CUDA render returns Fatal");
            }
            return kOfxStatFailed;
        });
        const auto nonCudaRender = [&](const void* effect, unsigned expectedMessages) {
            host.clear_calls();
            require(render(effect) == kOfxStatErrFatal && messages == expectedMessages, "CUDA requirement episode delivery");
            require(std::none_of(host.calls().begin(), host.calls().end(), [](const auto& call) {
                        return call.operation == "clip_get_image" || call.operation == "clip_release_image";
                    }),
                    "CUDA requirement episode avoids image access");
        };
        set_render_args(host);
        host.fail_next("param_get_time/PrintProfileKey", kOfxStatErrMemory);
        require(render(first) == kOfxStatErrMemory && messages == 0, "earlier getter failure stays silent");
        nonCudaRender(first, 1);
        for (int frame = 1; frame <= 10; ++frame) {
            set_render_args(host, frame);
            nonCudaRender(first, 1);
        }
        nonCudaRender(fresh, 2);

        host.set_image_available(first, "Source", false);
        host.set_image_available(first, "Output", false);
        set_render_args(host, 11.0, true);
        require(render(first) == kOfxStatOK && messages == 2, "CUDA request ends the episode without another message");
        set_render_args(host, 12.0);
        nonCudaRender(first, 3);
        set_render_args(host, 13.0);
        nonCudaRender(first, 3);
        nonCudaRender(fresh, 3);
        for (const auto* effect : {first, fresh}) {
            require(action(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "CUDA requirement destroy instance");
        }
        require(action(plugin, kOfxActionUnload) == kOfxStatOK && !host.callback_error(), "CUDA requirement unload");
    }
    void images(OfxPlugin* referencePlugin, OfxPlugin* candidatePlugin) {
        constexpr std::array metadataFaults{
            std::pair{"row_bytes", "get_int/OfxImagePropRowBytes"},
            std::pair{"pixel_aspect", "get_double/OfxImagePropPixelAspectRatio"},
            std::pair{"components", "get_string/OfxImageEffectPropComponents"},
            std::pair{"pixel_depth", "get_string/OfxImageEffectPropPixelDepth"},
            std::pair{"premultiplication", "get_string/OfxImageEffectPropPreMultiplication"},
            std::pair{"rod", "get_int/OfxImagePropRegionOfDefinition"},
            std::pair{"bounds", "get_int/OfxImagePropBounds"},
            std::pair{"field", "get_string/OfxImagePropField"},
            std::pair{"unique_id", "get_string/OfxImagePropUniqueIdentifier"},
            std::pair{"render_scale", "get_double/Source.image.0"},
            std::pair{"data", "get_pointer/OfxImagePropData"}};
        constexpr std::array nullStringProperties{
            std::pair{"components", kOfxImageEffectPropComponents},
            std::pair{"depth", kOfxImageEffectPropPixelDepth},
            std::pair{"premultiplication", kOfxImageEffectPropPreMultiplication},
            std::pair{"field", kOfxImagePropField},
            std::pair{"unique_id", kOfxImagePropUniqueIdentifier}};
        std::vector<std::string> ids{"source_missing", "output_missing", "both_missing", "remaining_empty", "source_metadata", "source_status", "output_status", "release_status", "source_reply_yes", "source_reply_no", "source_reply_default", "output_reply_yes", "output_reply_no", "output_reply_default", "null/source_components", "null/output_components", "null/source_depth", "null/output_depth", "null/source_premultiplication", "null/output_premultiplication", "null/source_field", "null/output_field", "null/source_unique_id", "null/output_unique_id"};
        for (const auto& [id, fault] : metadataFaults) {
            (void)fault;
            ids.push_back(std::string("metadata/") + id);
        }
        struct Case {
            std::string id;
            bool source;
            bool output;
            OfxRectI window;
            std::string_view metadataFault;
            OfxStatus sourceStatus;
            OfxStatus outputStatus;
            OfxStatus releaseStatus;
            std::string_view nullProperty = "";
            int nullOccurrence = 1;
        };
        std::vector<Case> cases{
            {"source_missing", false, true, {0, 0, 4, 3}, "", kOfxStatOK, kOfxStatOK, kOfxStatOK},
            {"output_missing", true, false, {0, 0, 4, 3}, "", kOfxStatOK, kOfxStatOK, kOfxStatOK},
            {"both_missing", false, false, {0, 0, 4, 3}, "", kOfxStatOK, kOfxStatOK, kOfxStatOK},
            {"remaining_empty", true, true, {0, 0, 0, 0}, "", kOfxStatOK, kOfxStatOK, kOfxStatOK},
            {"source_metadata", true, true, {0, 0, 4, 3}, "get_int/OfxImagePropBounds", kOfxStatOK, kOfxStatOK, kOfxStatOK},
            {"source_status", true, true, {0, 0, 4, 3}, "", kOfxStatErrMemory, kOfxStatOK, kOfxStatOK},
            {"output_status", true, true, {0, 0, 4, 3}, "", kOfxStatOK, kOfxStatErrUnsupported, kOfxStatOK},
            {"release_status", true, true, {0, 0, 0, 0}, "", kOfxStatOK, kOfxStatOK, kOfxStatErrBadHandle},
            {"source_reply_yes", true, true, {0, 0, 4, 3}, "", kOfxStatReplyYes, kOfxStatOK, kOfxStatOK},
            {"source_reply_no", true, true, {0, 0, 4, 3}, "", kOfxStatReplyNo, kOfxStatOK, kOfxStatOK},
            {"source_reply_default", true, true, {0, 0, 4, 3}, "", kOfxStatReplyDefault, kOfxStatOK, kOfxStatOK},
            {"output_reply_yes", true, true, {0, 0, 4, 3}, "", kOfxStatOK, kOfxStatReplyYes, kOfxStatOK},
            {"output_reply_no", true, true, {0, 0, 4, 3}, "", kOfxStatOK, kOfxStatReplyNo, kOfxStatOK},
            {"output_reply_default", true, true, {0, 0, 4, 3}, "", kOfxStatOK, kOfxStatReplyDefault, kOfxStatOK}};
        for (const auto& [id, fault] : metadataFaults) {
            cases.push_back({std::string("metadata/") + id, true, true, {0, 0, 4, 3}, fault, kOfxStatOK, kOfxStatOK, kOfxStatOK});
        }
        for (const auto& [id, property] : nullStringProperties) {
            const bool emptyOutput = id == std::string_view("components") || id == std::string_view("depth");
            cases.push_back({std::string("null/source_") + id, true, true, {0, 0, 4, 3}, "", kOfxStatOK, kOfxStatOK, kOfxStatOK, property, 1});
            cases.push_back({std::string("null/output_") + id, true, true, emptyOutput ? OfxRectI{0, 0, 0, 3} : OfxRectI{0, 0, 4, 3}, "", kOfxStatOK, kOfxStatOK, kOfxStatOK, property, 2});
        }
        for (const auto& test : cases) {
            InstanceHost referenceHost, candidateHost;
            const auto sourceBounds = std::string_view(test.id) == "remaining_empty" || test.releaseStatus != kOfxStatOK
                                          ? OfxRectI{0, 0, 0, 0}
                                          : OfxRectI{0, 0, 4, 3};
            const bool metadataFailure = !test.metadataFault.empty();
            const auto metadataStatus = metadataFailure ? kOfxStatErrMemory : kOfxStatOK;
            const auto metadataOccurrence = std::string_view(test.id) == "metadata/render_scale" ? 2 : 1;
            const RenderInput input{
                .film = "film-key",
                .print = "print-key",
                .time = 1.0,
                .cuda = true,
                .window = test.window,
                .source = {.components = kOfxImageComponentRGBA, .depth = kOfxBitDepthFloat, .bounds = sourceBounds},
                .sourceAvailable = test.source,
                .outputAvailable = test.output,
                .sourceStatus = test.sourceStatus,
                .outputStatus = test.outputStatus,
                .outputReleaseStatus = test.releaseStatus,
                .fault = {.operation = test.metadataFault, .status = metadataStatus, .occurrence = metadataOccurrence},
                .nullGetter = {.property = test.nullProperty, .occurrence = test.nullOccurrence}};
            const auto expected = run(referencePlugin, referenceHost, input, test.id);
            const auto actual = run(candidatePlugin, candidateHost, input);
            const bool premultiplicationNull = test.nullProperty == kOfxImageEffectPropPreMultiplication;
            if (metadataFailure || (premultiplicationNull && test.nullOccurrence == 1)) {
                require(expected.status == actual.status && expected.calls.size() + 1 == actual.calls.size(), "candidate metadata cleanup keeps native error prefix");
                require(std::equal(expected.calls.begin(), expected.calls.end(), actual.calls.begin()), "candidate metadata failure preserves the C++ getter prefix");
                require(actual.calls.back().operation == "clip_release_image" && actual.calls.back().target == "Source.image.0", "candidate releases the image the C++ constructor leaked");
                require(expected.sourceReleases == 0 && expected.outputReleases == 0, "C++ metadata-failure leak remains the reference observation");
                if (premultiplicationNull) {
                    require(actual.status == kOfxStatFailed, "null Source premultiplication fails at the property mapping");
                }
            } else if (premultiplicationNull && test.nullOccurrence == 2) {
                require(expected.status == actual.status && expected.calls.size() + 1 == actual.calls.size(), "candidate Output metadata cleanup keeps the C++ error prefix");
                require(actual.status == kOfxStatFailed, "null Output premultiplication fails at the property mapping");
                require(expected.calls.size() > 0 && expected.calls.back().operation == "clip_release_image" && expected.calls.back().target == "Source.image.0",
                        "C++ releases its completed Source image while unwinding Output construction");
                require(std::equal(expected.calls.begin(), expected.calls.end() - 1, actual.calls.begin()), "candidate Output failure preserves the C++ getter prefix");
                require(actual.calls[expected.calls.size() - 1].operation == "clip_release_image" && actual.calls[expected.calls.size() - 1].target == "Output.image.0",
                        "candidate releases the image the C++ constructor leaked");
                require(actual.calls.back().operation == "clip_release_image" && actual.calls.back().target == "Source.image.0",
                        "candidate then releases the completed Source image");
                require(actual.sourceReleases == 1 && actual.outputReleases == 1, "candidate releases both acquired images after Output metadata failure");
                require(expected.sourceReleases == 1 && expected.outputReleases == 0, "C++ releases Source but leaks the Output constructor image");
            } else {
                same(expected, actual, test.id);
            }
            if (test.nullProperty == kOfxImageEffectPropComponents || test.nullProperty == kOfxImageEffectPropPixelDepth) {
                if (test.nullOccurrence == 1) {
                    require(actual.status == kOfxStatErrFatal, "null Source format string reaches format rejection");
                } else {
                    require(actual.status == kOfxStatOK, "null Output format string is accepted for an empty render window");
                }
            }
            const auto sourceFetch = std::find_if(actual.calls.begin(), actual.calls.end(), [](const auto& call) {
                return call.operation == "clip_get_image" && call.target == "Source";
            });
            const auto outputFetch = std::find_if(actual.calls.begin(), actual.calls.end(), [](const auto& call) {
                return call.operation == "clip_get_image" && call.target == "Output";
            });
            require(sourceFetch != actual.calls.end(), std::string(test.id) + ": Source fetch attempted first");
            if (metadataFailure || (premultiplicationNull && test.nullOccurrence == 1) || test.sourceStatus == kOfxStatErrMemory || test.sourceStatus == kOfxStatErrUnsupported) {
                require(outputFetch == actual.calls.end(), std::string(test.id) + ": failed Source acquisition/metadata stopped before Output fetch");
            } else {
                require(outputFetch != actual.calls.end() && sourceFetch < outputFetch, std::string(test.id) + ": Source then Output fetch");
            }
            if (!test.source && test.output) {
                require(actual.outputReleases == 1, "missing Source still fetched and released Output");
            }
            if (!test.output && test.source) {
                require(actual.sourceReleases == 1, "missing Output released Source");
            }
            if (metadataFailure) {
                require(actual.sourceReleases == 1 && actual.outputReleases == 0, "Source metadata failure released its image before Output fetch");
            }
            if (std::string_view(test.id) == "source_status") {
                require(actual.status == kOfxStatErrMemory && actual.sourceReleases == 0 && actual.outputReleases == 0, "Source acquisition error stops before Output fetch");
            }
            if (std::string_view(test.id) == "output_status") {
                require(actual.status == kOfxStatErrUnsupported && actual.sourceReleases == 1, "Output acquisition error releases acquired Source");
            }
            if (std::string_view(test.id) == "release_status") {
                require(actual.status == kOfxStatOK && actual.sourceReleases == 1 && actual.outputReleases == 1, "release status does not replace empty-render success");
            }
        }
    }
    void formats(OfxPlugin* referencePlugin, OfxPlugin* candidatePlugin) {
        const struct Case {
            const char* id;
            const char* components;
            const char* depth;
        } cases[]{
            {"unknown_components", "OfxImageComponentUnsupported", kOfxBitDepthFloat},
            {"unknown_depth", kOfxImageComponentRGBA, "OfxBitDepthUnsupported"}};
        for (const auto& test : cases) {
            InstanceHost referenceHost, candidateHost;
            const RenderInput input{
                .film = "film-key",
                .print = "print-key",
                .time = 1.0,
                .cuda = true,
                .window = std::string_view(test.id) == "unknown_components" ? OfxRectI{0, 0, 0, 3} : OfxRectI{0, 0, 4, 3},
                .source = {.components = test.components, .depth = test.depth}};
            const auto expected = run(referencePlugin, referenceHost, input, test.id);
            const auto actual = run(candidatePlugin, candidateHost, input);
            same(expected, actual, test.id);
            require(actual.sourceReleases == 1 && actual.outputReleases == 1, std::string(test.id) + ": rejected image formats released both leases");
        }
    }
    void time(OfxPlugin* referencePlugin, OfxPlugin* candidatePlugin) {
        const double lowerOutside = std::bit_cast<double>(UINT64_C(0xc3e0000000000001));
        const double upperBoundary = std::bit_cast<double>(UINT64_C(0x43e0000000000000));
        const double upperOutside = std::bit_cast<double>(UINT64_C(0x43e0000000000001));
        const double finiteMax = std::bit_cast<double>(UINT64_C(0x7fefffffffffffff));
        const double finiteMin = std::bit_cast<double>(UINT64_C(0xffefffffffffffff));
        const struct Case {
            std::string_view id;
            bool safeReference;
            RenderInput input;
        } cases[]{
            {.id = "non_cuda", .safeReference = true, .input = {.time = lowerOutside}},
            {.id = "missing_source", .safeReference = true, .input = {.time = lowerOutside, .cuda = true, .sourceAvailable = false}},
            {.id = "missing_output", .safeReference = true, .input = {.time = upperBoundary, .cuda = true, .outputAvailable = false}},
            {.id = "empty_window", .safeReference = true, .input = {.time = finiteMax, .cuda = true, .window = {0, 0, 0, 0}, .source = {.bounds = {0, 0, 0, 0}}}},
            {.id = "source_format", .safeReference = true, .input = {.time = upperBoundary, .cuda = true, .source = {.components = "OfxImageComponentUnsupported"}}},
            {.id = "capture_failure", .safeReference = true, .input = {.film = "missing_profile_key", .time = finiteMax, .cuda = true}},
            {.id = "frame_rate_failure", .safeReference = true, .input = {.film = kFallbackFilm, .print = kFallbackPrint, .time = lowerOutside, .cuda = true, .fault = {.operation = "get_double/OfxImageEffectPropFrameRate", .status = kOfxStatErrMemory}}},
            {.id = "lower_outside", .safeReference = false, .input = {.film = kFallbackFilm, .print = kFallbackPrint, .time = lowerOutside, .cuda = true}},
            {.id = "upper_boundary", .safeReference = false, .input = {.film = kFallbackFilm, .print = kFallbackPrint, .time = upperBoundary, .cuda = true}},
            {.id = "upper_outside", .safeReference = false, .input = {.film = kFallbackFilm, .print = kFallbackPrint, .time = upperOutside, .cuda = true}},
            {.id = "finite_max", .safeReference = false, .input = {.film = kFallbackFilm, .print = kFallbackPrint, .time = finiteMax, .cuda = true}},
            {.id = "finite_min", .safeReference = false, .input = {.film = kFallbackFilm, .print = kFallbackPrint, .time = finiteMin, .cuda = true}}};
        for (const auto& test : cases) {
            InstanceHost candidateHost;
            if (test.safeReference) {
                InstanceHost referenceHost;
                auto expected = run(referencePlugin, referenceHost, test.input, test.id);
                if (test.id == "frame_rate_failure") {
                    // This archived case uses Portra 400. Its zero sample precedes
                    // timed preflash and must not read the exposure link.
                    const auto flash = std::ranges::find_if(expected.calls, [](const auto& call) {
                        return call.operation == "param_get_time" && call.target == "PrintPreflash";
                    });
                    require(test.input.film == kFallbackFilm && flash != expected.calls.end(), "archived Portra 400 print sample");
                    expected.calls.insert(flash, {"param_get_time", "NegativePush", {}, 0, {test.input.time, 0.0}, flash->scope});
                }
                const auto actual = run(candidatePlugin, candidateHost, test.input);
                same(expected, actual, test.id);
                if (!test.input.fault.operation.empty()) {
                    require(actual.status == kOfxStatErrMemory, "frame-rate getter memory error preserved");
                    require(std::any_of(actual.calls.begin(), actual.calls.end(), [](const auto& call) {
                                return call.operation == "get_double" && call.property == kOfxImageEffectPropFrameRate;
                            }),
                            "frame-rate failure row reaches its intended getter");
                }
            } else {
                const auto actual = run(candidatePlugin, candidateHost, test.input);
                require(actual.status == kOfxStatErrFatal, std::string(test.id) + ": finite out-of-domain time must return Fatal");
                require(actual.sourceReleases == 1 && actual.outputReleases == 1, std::string(test.id) + ": rejected time releases each acquired image once");
                require(std::any_of(actual.calls.begin(), actual.calls.end(), [](const auto& call) {
                            return call.operation == "get_double" && call.property == kOfxImageEffectPropFrameRate;
                        }),
                        std::string(test.id) + ": time guard follows effect frame-rate read");
            }
        }
    }
} // namespace

int main(int argc, char** argv) try {
    require(argc == 3 && std::string_view(argv[1]) == "--reference", "usage: render fixture --reference file");
    auto* candidatePlugin = OfxGetPlugin(0);
    OfxPlugin* referencePlugin = nullptr;
    require(candidatePlugin && candidatePlugin->pluginIdentifier &&
                std::string_view(candidatePlugin->pluginIdentifier) == "com.juicer.Juicer",
            "render descriptor variant");
    {
        referenceRows = ofx_test::reference::read(argv[argc - 1], "render");
        require(referenceRows.is_array() && referenceRows.size() == 85, "render reference membership");
        auto altered = referenceRows[0][1];
        altered[0] = -100;
        require(encode(decode(altered)) != referenceRows[0][1], "render recorded value negative control");
        require(referenceRows[0][0] != referenceRows[1][0], "render recorded order negative control");
        std::size_t archivedGridGetters = 0;
        std::size_t archivedPreflashGetters = 0;
        for (auto& row : referenceRows) {
            auto expected = decode(row.at(1));
            const auto removed = std::erase_if(expected.calls, [](const auto& call) {
                return call.operation == "param_get" && call.target == "ScannerLutResolution";
            });
            require(removed <= 1, "archived render scanner grid getter multiplicity");
            archivedGridGetters += static_cast<std::size_t>(removed);
            const auto amounts = std::ranges::count_if(expected.calls, [](const auto& call) {
                return call.operation == "param_get" && call.target == "PrintPreflash";
            });
            require(amounts <= 1, "archived render preflash getter multiplicity");
            archivedPreflashGetters += static_cast<std::size_t>(amounts);
            row.at(1) = encode(expected);
        }
        require(archivedGridGetters == 12, "archived render scanner grid getter membership");
        require(archivedPreflashGetters == 12, "archived render preflash getter membership");
    }
    expect_grain_v2_capture();
    expect_cuda_requirement_messages();
    {
        referenceGroup = "non_cuda";
        non_cuda(referencePlugin, candidatePlugin);
    }
    {
        referenceGroup = "images";
        images(referencePlugin, candidatePlugin);
    }
    {
        referenceGroup = "formats";
        formats(referencePlugin, candidatePlugin);
    }
    {
        referenceGroup = "time";
        time(referencePlugin, candidatePlugin);
    }
    require(referenceRows.size() == 85 && referenceCursor == referenceRows.size(), "render reference complete consumption");
    cuda_requirement_episodes(candidatePlugin);
    halation_capture(candidatePlugin);
    render_admission_diagnostics(candidatePlugin);
    advanced_halation_admission(candidatePlugin);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "render fixture: %s\n", error.what());
    return 1;
}
