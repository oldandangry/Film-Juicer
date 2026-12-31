#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "ofxImageEffectExt.h"
#include "ofxParametricParam.h"

#include "context_host.h"
#include "host_reference.h"
#include "instance_host.h"

#include "juicer_ofx_api.h"

namespace {
    using ofx_test::ContextHost;
    using ofx_test::Definition;
    constexpr std::array<std::pair<std::string_view, std::string_view>, 127> kExpected{{
        {"InputGroup", kOfxParamTypeGroup},
        {"Exposure", kOfxParamTypeDouble},
        {"CameraMeteringMethod", kOfxParamTypeChoice},
        {"CameraAutoExposure", kOfxParamTypeBoolean},
        {"CameraFilmFormatPreset", kOfxParamTypeChoice},
        {"CameraFilmFormatMm", kOfxParamTypeDouble},
        {"FilmProfileKey", kOfxParamTypeStrChoice},
        {"SpectralUpsampling", kOfxParamTypeChoice},
        {"InputColorSpace", kOfxParamTypeChoice},
        {"InputCctfDecoding", kOfxParamTypeBoolean},
        {"InputAdvancedGroup", kOfxParamTypeGroup},
        {"InputCompression", kOfxParamTypeBoolean},
        {"Hanatos2025AdaptationWindow", kOfxParamTypeBoolean},
        {"Hanatos2025AdaptationSurface", kOfxParamTypeBoolean},
        {"PrintGroup", kOfxParamTypeGroup},
        {"PrintProfileKey", kOfxParamTypeStrChoice},
        {"ScanRoute", kOfxParamTypeStrChoice},
        {"PrintExposure", kOfxParamTypeDouble},
        {"PrintPreflash", kOfxParamTypeDouble},
        {"PrintExposureCompensation", kOfxParamTypeBoolean},
        {"EnlargerY", kOfxParamTypeDouble},
        {"EnlargerM", kOfxParamTypeDouble},
        {"EnlargerC", kOfxParamTypeDouble},
        {"TuningGroup", kOfxParamTypeGroup},
        {"FilmGammaFactor", kOfxParamTypeDouble},
        {"PrintGammaFactor", kOfxParamTypeDouble},
        {"Couplers", kOfxParamTypeGroup},
        {"CouplersActive", kOfxParamTypeBoolean},
        {"CouplersAmount", kOfxParamTypeDouble},
        {"CouplersInhibitionSameLayer", kOfxParamTypeDouble},
        {"CouplersInhibitionInterlayer", kOfxParamTypeDouble},
        {"CouplersDiffusionSizeUm", kOfxParamTypeDouble},
        {"CouplersAdvancedGroup", kOfxParamTypeGroup},
        {"CouplersLangmuirDonorKRgb", kOfxParamTypeDouble3D},
        {"CouplersLangmuirReceiverKRgb", kOfxParamTypeDouble3D},
        {"CouplersDiffusionTailUm", kOfxParamTypeDouble},
        {"CouplersDiffusionTailWeight", kOfxParamTypeDouble},
        {"CouplersGammaUseStock", kOfxParamTypeBoolean},
        {"CouplersGammaSameLayerRgb", kOfxParamTypeDouble3D},
        {"CouplersGammaInterlayerRToGb", kOfxParamTypeDouble2D},
        {"CouplersGammaInterlayerGToRb", kOfxParamTypeDouble2D},
        {"CouplersGammaInterlayerBToRg", kOfxParamTypeDouble2D},
        {"ScannerOptics", kOfxParamTypeGroup},
        {"ScannerMath", kOfxParamTypeGroup},
        {"ScannerLensBlurSigmaPx", kOfxParamTypeDouble},
        {"ScannerUnsharpMask", kOfxParamTypeDouble2D},
        {"ScannerBlackCorrection", kOfxParamTypeBoolean},
        {"ScannerWhiteCorrection", kOfxParamTypeBoolean},
        {"ScannerBlackLevel", kOfxParamTypeDouble},
        {"ScannerWhiteLevel", kOfxParamTypeDouble},
        {"HalationGroup", kOfxParamTypeGroup},
        {"HalationActive", kOfxParamTypeBoolean},
        {"HalationScatterAmount", kOfxParamTypeDouble},
        {"HalationScatterSpatialScale", kOfxParamTypeDouble},
        {"HalationAmount", kOfxParamTypeDouble},
        {"HalationSpatialScale", kOfxParamTypeDouble},
        {"GrainGroup", kOfxParamTypeGroup},
        {"GrainActive", kOfxParamTypeBoolean},
        {"GrainSublayersActive", kOfxParamTypeBoolean},
        {"GrainPreset", kOfxParamTypeChoice},
        {"GrainAmplitude", kOfxParamTypeDouble},
        {"GrainBlur", kOfxParamTypeDouble},
        {"GrainSharpness", kOfxParamTypeDouble},
        {"GrainChroma", kOfxParamTypeDouble},
        {"GrainTexture", kOfxParamTypeDouble},
        {"GrainAdvancedGroup", kOfxParamTypeGroup},
        {"GrainResetAdvanced", kOfxParamTypePushButton},
        {"GrainParticleAreaUm2", kOfxParamTypeDouble},
        {"GrainParticleScaleMaster", kOfxParamTypeDouble},
        {"GrainParticleScaleLayersMaster", kOfxParamTypeDouble},
        {"GrainDensityMinMaster", kOfxParamTypeDouble},
        {"GrainUniformityMaster", kOfxParamTypeDouble},
        {"GrainBlurDyeCloudsUm", kOfxParamTypeDouble},
        {"GrainSizeMixWeight", kOfxParamTypeDouble},
        {"GrainSizeMixWeightMid", kOfxParamTypeDouble},
        {"GrainSizeMixScale", kOfxParamTypeDouble},
        {"GrainMicroStructure", kOfxParamTypeDouble2D},
        {"GrainDebugView", kOfxParamTypeChoice},
        {"GrainParticleScale", kOfxParamTypeDouble3D},
        {"GrainParticleScaleLayers", kOfxParamTypeDouble3D},
        {"GrainDensityMin", kOfxParamTypeDouble3D},
        {"GrainUniformity", kOfxParamTypeDouble3D},
        {"GrainClumpTemporalMix", kOfxParamTypeDouble},
        {"GrainClumpMorphPeriodSec", kOfxParamTypeDouble},
        {"EffectsGroup", kOfxParamTypeGroup},
        {"GateWeaveAmount", kOfxParamTypeDouble},
        {"FilmDustAmount", kOfxParamTypeDouble},
        {"GateDustAmount", kOfxParamTypeDouble},
        {"FilmScratchAmount", kOfxParamTypeDouble},
        {"GateScratchAmount", kOfxParamTypeDouble},
        {"DiffusionGroup", kOfxParamTypeGroup},
        {"CameraDiffusionEnabled", kOfxParamTypeBoolean},
        {"CameraDiffusionFamily", kOfxParamTypeChoice},
        {"CameraDiffusionStrength", kOfxParamTypeDouble},
        {"CameraDiffusionSpatialScale", kOfxParamTypeDouble},
        {"CameraDiffusionHaloWarmth", kOfxParamTypeDouble},
        {"CameraDiffusionCoreIntensity", kOfxParamTypeDouble},
        {"CameraDiffusionCoreSize", kOfxParamTypeDouble},
        {"CameraDiffusionHaloIntensity", kOfxParamTypeDouble},
        {"CameraDiffusionHaloSize", kOfxParamTypeDouble},
        {"CameraDiffusionBloomIntensity", kOfxParamTypeDouble},
        {"CameraDiffusionBloomSize", kOfxParamTypeDouble},
        {"PrintDiffusionEnabled", kOfxParamTypeBoolean},
        {"PrintDiffusionFamily", kOfxParamTypeChoice},
        {"PrintDiffusionStrength", kOfxParamTypeDouble},
        {"PrintDiffusionSpatialScale", kOfxParamTypeDouble},
        {"PrintDiffusionHaloWarmth", kOfxParamTypeDouble},
        {"PrintDiffusionCoreIntensity", kOfxParamTypeDouble},
        {"PrintDiffusionCoreSize", kOfxParamTypeDouble},
        {"PrintDiffusionHaloIntensity", kOfxParamTypeDouble},
        {"PrintDiffusionHaloSize", kOfxParamTypeDouble},
        {"PrintDiffusionBloomIntensity", kOfxParamTypeDouble},
        {"PrintDiffusionBloomSize", kOfxParamTypeDouble},
        {"GlareGroup", kOfxParamTypeGroup},
        {"GlareActive", kOfxParamTypeBoolean},
        {"GlarePercent", kOfxParamTypeDouble},
        {"GlareRoughness", kOfxParamTypeDouble},
        {"GlareBlurSigmaPx", kOfxParamTypeDouble},
        {"PrintShadowCompensationFactor", kOfxParamTypeDouble},
        {"PrintShadowCompensationDensity", kOfxParamTypeDouble},
        {"PrintShadowCompensationTransition", kOfxParamTypeDouble},
        {"ReferenceIlluminant", kOfxParamTypeChoice},
        {"EnlargerIlluminant", kOfxParamTypeChoice},
        {"OutputEncodingGroup", kOfxParamTypeGroup},
        {"OutputColorSpace", kOfxParamTypeChoice},
        {"OutputCctfEncoding", kOfxParamTypeBoolean},
        {"OutputGamutCompression", kOfxParamTypeBoolean},
    }};
    void require(bool value, const std::string& message) {
        if (!value) {
            throw std::runtime_error(message);
        }
    }
    OfxStatus call(OfxPlugin* plugin, const char* action, const void* handle = nullptr, OfxPropertySetHandle input = nullptr) {
        return plugin->mainEntry(action, handle, input, nullptr);
    }
    OfxStatus describe(OfxPlugin* plugin, ContextHost& host) {
        return call(plugin, kOfxImageEffectActionDescribeInContext, host.effect_handle(), host.context_handle());
    }
    bool accepted(int status) {
        return status == kOfxStatOK || status == kOfxStatReplyYes || status == kOfxStatReplyNo || status == kOfxStatReplyDefault;
    }
    int property_result(int status) {
        if (status == kOfxStatErrUnknown || status == kOfxStatErrUnsupported) {
            return kOfxStatErrMissingHostFeature;
        }
        if (status == kOfxStatErrValue) {
            return kOfxStatFailed;
        }
        return status;
    }
    bool same(const ContextHost& a, const ContextHost& b) {
        if (ofx_test::reference::context(a)[3] != ofx_test::reference::context(b)[3]) {
            return false;
        }
        auto actual = b.calls;
#ifdef NDEBUG
        // OFXS omits this read when assertions are disabled.
        std::erase_if(actual, [](const auto& c) {
            return c.operation == "dimension" && c.property == kOfxParamPropChoiceEnum;
        });
#endif
        return ofx_test::reference::calls(a.calls) == ofx_test::reference::calls(actual);
    }
    void check_census(const ContextHost& host) {
        require(host.definitions.size() == kExpected.size() + 2, "definition count");
        require(host.definitions[0].name == "Source" && host.definitions[1].name == "Output" &&
                    host.definitions[0].type == kOfxTypeClip && host.definitions[1].type == kOfxTypeClip,
                "clip order");
        for (std::size_t i = 0; i < kExpected.size(); ++i) {
            require(host.definitions[i + 2].name == kExpected[i].first && host.definitions[i + 2].type == kExpected[i].second,
                    "declaration census at " + std::to_string(i));
        }
    }
    void check_choice_pairs(const ContextHost& host) {
        for (std::size_t i = 0; i < host.calls.size(); ++i) {
            const auto& c = host.calls[i];
            if (c.operation == "string" && c.property == kOfxParamPropChoiceEnum) {
                require(i >= 2 && i + 1 < host.calls.size(), "string choice trace length");
                require(host.calls[i - 2].operation == "dimension" && host.calls[i - 2].property == kOfxParamPropChoiceOption &&
                            host.calls[i - 1].operation == "dimension" && host.calls[i - 1].property == kOfxParamPropChoiceEnum &&
                            host.calls[i + 1].operation == "string" && host.calls[i + 1].property == kOfxParamPropChoiceOption &&
                            host.calls[i + 1].target == c.target && host.calls[i + 1].index == c.index,
                        "string choice append order");
            }
        }
    }
    std::vector<std::string> matrix_rows(std::string_view prefix, const std::vector<std::string>& names) {
        std::vector<std::string> rows;
        for (const auto& name : names) {
            for (int status = 0; status < 15; ++status) {
                rows.push_back(std::string(prefix) + "/" + name + "/" + std::to_string(status));
            }
        }
        return rows;
    }
    std::size_t call_end(const std::vector<ofx_test::ContextCall>& expected, std::string_view key, std::size_t start = 0) {
        const auto slash = key.find('/');
        const auto operation = key.substr(0, slash);
        const auto property = slash == std::string_view::npos ? std::string_view{} : key.substr(slash + 1);
        require(start <= expected.size(), "expected trace search range");
        const auto found = std::find_if(expected.begin() + static_cast<std::ptrdiff_t>(start), expected.end(), [&](const auto& c) {
            return c.operation == operation && c.property == property;
        });
        require(found != expected.end(), "missing expected operation " + std::string(key));
        return static_cast<std::size_t>(found - expected.begin()) + 1;
    }
    bool matches_trace(const ContextHost& actual, const std::vector<ofx_test::ContextCall>& expected, std::size_t count) {
        return !actual.callbackError && !expected.empty() && count <= expected.size() &&
               actual.calls.size() == count && std::equal(actual.calls.begin(), actual.calls.end(), expected.begin());
    }
    const Definition& definition(const ContextHost& host, std::string_view name) {
        const auto found = std::find_if(host.definitions.begin(), host.definitions.end(), [&](const auto& d) {
            return d.name == name;
        });
        require(found != host.definitions.end(), "missing definition " + std::string(name));
        return *found;
    }
    void historical_descriptor_projection(const ContextHost& actual, ContextHost& legacy) {
        using ofx_test::Value;
        constexpr std::array<std::string_view, 2> processingParameters{"NegativePush", "LinkCameraExposureToPush"};
        const auto& push = definition(actual, processingParameters[0]);
        const auto& link = definition(actual, processingParameters[1]);
        const auto& stock = definition(actual, "FilmProfileKey");
        const auto& upsampling = definition(actual, "SpectralUpsampling");
        require(&push == &stock + 1 && &link == &push + 1 && &upsampling == &link + 1 &&
                    push.type == kOfxParamTypeDouble && link.type == kOfxParamTypeBoolean,
                "Film processing declaration order and types");
        const auto& slider = push.properties;
        require(slider.at(kOfxPropLabel) == std::vector<Value>{std::string("Film Push/Pull")} &&
                    slider.at(kOfxParamPropHint) == std::vector<Value>{std::string("Changes development. Push for longer development, pull for shorter. Brightness and colour depend on the film. Most responses are estimates, including all -2 settings. Pre-pushed Portras and Kodachrome 64 ignore both controls.")} &&
                    slider.at(kOfxParamPropDefault) == std::vector<Value>{0.0} &&
                    slider.at(kOfxParamPropMin) == std::vector<Value>{-2.0} &&
                    slider.at(kOfxParamPropMax) == std::vector<Value>{2.0} &&
                    slider.at(kOfxParamPropDisplayMin) == std::vector<Value>{-2.0} &&
                    slider.at(kOfxParamPropDisplayMax) == std::vector<Value>{2.0} &&
                    slider.at(kOfxParamPropAnimates) == std::vector<Value>{1},
                "Film processing range and animation");
        require(link.properties.at(kOfxPropLabel) == std::vector<Value>{std::string("Change camera EV with Push/Pull")} &&
                    link.properties.at(kOfxParamPropHint) == std::vector<Value>{std::string("A +1 push gives the film one stop less light. A −1 pull gives it one stop more. Leave off for development alone. Brightness can still change.")} &&
                    link.properties.at(kOfxParamPropDefault) == std::vector<Value>{0} &&
                    link.properties.at(kOfxParamPropAnimates) == std::vector<Value>{0},
                "Processing exposure link default");
        for (const auto* control : {&push, &link}) {
            require(control->properties.at(kOfxParamPropParent) == std::vector<Value>{std::string("InputGroup")} &&
                        control->properties.at(kOfxParamPropEvaluateOnChange) == std::vector<Value>{1},
                    "Film processing parent and evaluation");
        }
        constexpr std::array<std::pair<std::string_view, std::string_view>, 3> preflashOffsets{{
            {"PrintPreflashY", "Preflash Y offset (Kodak CC)"},
            {"PrintPreflashM", "Preflash M offset (Kodak CC)"},
            {"PrintPreflashC", "Preflash C offset (Kodak CC)"},
        }};
        const auto amount = std::ranges::find_if(actual.definitions, [](const auto& d) {
            return d.name == "PrintPreflash";
        });
        require(actual.definitions.end() - amount > static_cast<std::ptrdiff_t>(preflashOffsets.size() + 1),
                "preflash offset declaration position");
        const auto firstOffset = amount + 1;
        const auto gamma = std::ranges::find_if(actual.definitions, [](const auto& d) {
            return d.name == "PrintGammaFactor";
        });
        require(actual.definitions.end() - gamma > static_cast<std::ptrdiff_t>(ofx_test::kPrintToneParameters.size() + 1),
                "print tone declaration position");
        const auto firstTone = gamma + 1;
        require(firstTone[2].name == "Couplers", "print tones are directly below print gamma");
        constexpr std::array labels{"Shadow comp", "Highlight comp"};
        for (std::size_t i = 0; i < labels.size(); ++i) {
            const auto& d = firstTone[static_cast<std::ptrdiff_t>(i)];
            const auto& p = d.properties;
            require(d.name == ofx_test::kPrintToneParameters[i] && d.type == kOfxParamTypeDouble &&
                        p.at(kOfxPropLabel) == std::vector<Value>{std::string(labels[i])} &&
                        p.at(kOfxParamPropParent) == std::vector<Value>{std::string("TuningGroup")} &&
                        p.at(kOfxParamPropDefault) == std::vector<Value>{0.0} &&
                        p.at(kOfxParamPropMin) == std::vector<Value>{-1.0} &&
                        p.at(kOfxParamPropMax) == std::vector<Value>{1.0} &&
                        p.at(kOfxParamPropDisplayMin) == std::vector<Value>{-1.0} &&
                        p.at(kOfxParamPropDisplayMax) == std::vector<Value>{1.0} &&
                        p.at(kOfxParamPropIncrement) == std::vector<Value>{0.05} &&
                        p.at(kOfxParamPropEvaluateOnChange) == std::vector<Value>{1} &&
                        p.at(kOfxParamPropAnimates) == std::vector<Value>{0},
                    "print tone descriptor properties");
        }
        for (std::size_t i = 0; i < preflashOffsets.size(); ++i) {
            const auto& d = firstOffset[static_cast<std::ptrdiff_t>(i)];
            const auto& [name, label] = preflashOffsets[i];
            const auto& p = d.properties;
            require(d.name == name && d.type == kOfxParamTypeDouble &&
                        p.at(kOfxPropLabel) == std::vector<Value>{std::string(label)} &&
                        p.at(kOfxParamPropParent) == std::vector<Value>{std::string("PrintGroup")} &&
                        p.at(kOfxParamPropDefault) == std::vector<Value>{0.0} &&
                        p.at(kOfxParamPropDisplayMin) == std::vector<Value>{-200.0} &&
                        p.at(kOfxParamPropDisplayMax) == std::vector<Value>{200.0} &&
                        p.at(kOfxParamPropIncrement) == std::vector<Value>{1.0} &&
                        p.at(kOfxParamPropAnimates) == std::vector<Value>{1} &&
                        !p.contains(kOfxParamPropMin) && !p.contains(kOfxParamPropMax) &&
                        !p.contains(kOfxParamPropDigits) &&
                        p.at(kOfxParamPropEnabled) == std::vector<Value>{1},
                    "preflash offset descriptor properties");
        }
        constexpr std::array<std::pair<std::string_view, std::string_view>, 14> advanced{{
            {"HalationAdvancedGroup", kOfxParamTypeGroup},
            {"HalationScatterCoreSigmaUm", kOfxParamTypeDouble3D},
            {"HalationScatterTailScaleUm", kOfxParamTypeDouble3D},
            {"HalationScatterTailWeight", kOfxParamTypeDouble3D},
            {"HalationReflectionSource", kOfxParamTypeChoice},
            {"HalationStrengthRgb", kOfxParamTypeDouble3D},
            {"HalationFirstBounceSigmaUm", kOfxParamTypeDouble3D},
            {"HalationBounceCount", kOfxParamTypeInteger},
            {"HalationBounceDecay", kOfxParamTypeDouble},
            {"HalationRenormalize", kOfxParamTypeBoolean},
            {"HalationHighlightGroup", kOfxParamTypeGroup},
            {"HalationHighlightBoostEv", kOfxParamTypeDouble},
            {"HalationHighlightProtectionEv", kOfxParamTypeDouble},
            {"HalationHighlightBoostRange", kOfxParamTypeDouble},
        }};
        const auto start = std::find_if(actual.definitions.begin(), actual.definitions.end(), [](const auto& d) {
            return d.name == "HalationSpatialScale";
        });
        require(start != actual.definitions.end() && actual.definitions.end() - start > static_cast<std::ptrdiff_t>(advanced.size()),
                "advanced halation declaration position");
        const auto first = start + 1;
        const auto after = first + static_cast<std::ptrdiff_t>(advanced.size());
        for (std::size_t i = 0; i < advanced.size(); ++i) {
            const auto& d = first[static_cast<std::ptrdiff_t>(i)];
            require(d.name == advanced[i].first && d.type == advanced[i].second, "advanced halation declaration order");
            const char* parent = "HalationAdvancedGroup";
            if (i == 0) {
                parent = "HalationGroup";
            } else if (i > 10) {
                parent = "HalationHighlightGroup";
            }
            require(d.properties.at(kOfxParamPropParent) == std::vector<Value>{std::string(parent)},
                    "advanced halation parent");
            if (d.type != kOfxParamTypeGroup) {
                require(d.properties.at(kOfxParamPropEvaluateOnChange) == std::vector<Value>{1}, "advanced halation evaluation");
                require(!std::get<std::string>(d.properties.at(kOfxParamPropHint).at(0)).empty(), "advanced halation hint");
            }
        }
        require(first->properties.at(kOfxPropLabel) == std::vector<Value>{std::string("Advanced Halation")} &&
                    first->properties.at(kOfxParamPropGroupOpen) == std::vector<Value>{0},
                "advanced halation group");
        const auto checkRgb = [&](std::string_view name, const std::vector<Value>& defaults, double maximum, double displayMax, double increment) {
            const auto& p = definition(actual, name).properties;
            require(p.at(kOfxParamPropDefault) == defaults && p.at(kOfxParamPropMin) == std::vector<Value>(3, 0.0) &&
                        p.at(kOfxParamPropMax) == std::vector<Value>(3, maximum) && p.at(kOfxParamPropDisplayMin) == std::vector<Value>(3, 0.0) &&
                        p.at(kOfxParamPropDisplayMax) == std::vector<Value>(3, displayMax) && p.at(kOfxParamPropIncrement) == std::vector<Value>{increment} &&
                        p.at(kOfxParamPropDimensionLabel) == std::vector<Value>{std::string("R"), std::string("G"), std::string("B")},
                    "advanced halation RGB descriptor " + std::string(name));
        };
        checkRgb("HalationScatterCoreSigmaUm", {2.2, 2.0, 1.6}, 1e6, 10.0, 0.5);
        checkRgb("HalationScatterTailScaleUm", {9.3, 9.7, 9.1}, 1e6, 40.0, 1.0);
        checkRgb("HalationScatterTailWeight", {0.78, 0.65, 0.67}, 1.0, 1.0, 0.01);
        checkRgb("HalationStrengthRgb", {0.05, 0.015, 0.0}, 1e6, 0.5, 0.005);
        checkRgb("HalationFirstBounceSigmaUm", {65.0, 65.0, 65.0}, 1e6, 150.0, 1.0);
        const auto& source = definition(actual, "HalationReflectionSource").properties;
        require(source.at(kOfxParamPropDefault) == std::vector<Value>{0} &&
                    source.at(kOfxParamPropChoiceOption) == std::vector<Value>{std::string("Profile"), std::string("Custom")},
                "advanced halation reflection choice");
        const auto& bounces = definition(actual, "HalationBounceCount").properties;
        require(bounces.at(kOfxParamPropDefault) == std::vector<Value>{3} && bounces.at(kOfxParamPropMin) == std::vector<Value>{1} &&
                    bounces.at(kOfxParamPropMax) == std::vector<Value>{5},
                "advanced halation bounce count");
        const auto& decay = definition(actual, "HalationBounceDecay").properties;
        require(decay.at(kOfxParamPropDefault) == std::vector<Value>{0.5} && decay.at(kOfxParamPropMin) == std::vector<Value>{0.0} &&
                    decay.at(kOfxParamPropMax) == std::vector<Value>{1.0} && decay.at(kOfxParamPropIncrement) == std::vector<Value>{0.05},
                "advanced halation decay");
        require(definition(actual, "HalationRenormalize").properties.at(kOfxParamPropDefault) == std::vector<Value>{1},
                "advanced halation renormalization");
        require(definition(actual, "HalationHighlightGroup").properties.at(kOfxPropLabel) == std::vector<Value>{std::string("Highlight Reconstruction")},
                "highlight reconstruction group");
        const auto checkScalar = [&](std::string_view name, double initial, double limit, double display, double increment) {
            const auto& p = definition(actual, name).properties;
            require(p.at(kOfxParamPropDefault) == std::vector<Value>{initial} &&
                        p.at(kOfxParamPropMin) == std::vector<Value>{0.0} && p.at(kOfxParamPropMax) == std::vector<Value>{limit} &&
                        p.at(kOfxParamPropDisplayMin) == std::vector<Value>{0.0} && p.at(kOfxParamPropDisplayMax) == std::vector<Value>{display} &&
                        p.at(kOfxParamPropIncrement) == std::vector<Value>{increment},
                    "highlight descriptor " + std::string(name));
        };
        checkScalar("HalationHighlightBoostEv", 0.0, 20.0, 8.0, 0.5);
        checkScalar("HalationHighlightProtectionEv", 4.0, 20.0, 10.0, 0.5);
        checkScalar("HalationHighlightBoostRange", 0.3, 1.0, 1.0, 0.05);

        constexpr std::array<std::pair<std::string_view, std::string_view>, 4> grainV2{{
            {"GrainModel", kOfxParamTypeStrChoice},
            {"FilmGrainAmountEv", kOfxParamTypeDouble},
            {"FilmGrainTexelPitchUm", kOfxParamTypeDouble},
            {"FilmGrainChromaFraction", kOfxParamTypeDouble},
        }};
        const auto grainFirst = std::find_if(after, actual.definitions.end(), [](const auto& d) {
            return d.name == "GrainActive";
        });
        require(actual.definitions.end() - grainFirst > static_cast<std::ptrdiff_t>(grainV2.size()),
                "Grain v2 declaration position");
        constexpr auto previousGrainHint = "Add grain to the negative.";
        require(grainFirst->properties.at(kOfxParamPropHint) == std::vector<Value>{std::string("Add grain to the developed camera film.")},
                "grain enable hint");
        const auto grain = grainFirst + 1;
        const auto grainAfter = grain + static_cast<std::ptrdiff_t>(grainV2.size());
        for (std::size_t i = 0; i < grainV2.size(); ++i) {
            const auto& d = grain[static_cast<std::ptrdiff_t>(i)];
            require(d.name == grainV2[i].first && d.type == grainV2[i].second &&
                        d.properties.at(kOfxParamPropParent) == std::vector<Value>{std::string("GrainGroup")} &&
                        d.properties.at(kOfxParamPropEvaluateOnChange) == std::vector<Value>{1},
                    "Grain v2 declaration");
        }
        require(grain->properties.at(kOfxParamPropDefault) == std::vector<Value>{std::string("current")} &&
                    grain->properties.at(kOfxParamPropChoiceEnum) ==
                        std::vector<Value>{std::string("current"), std::string("film_v1")},
                "saved grain model choice IDs and default");
        require(grain->properties.at(kOfxParamPropChoiceOption) ==
                    std::vector<Value>{std::string("Legacy"), std::string("Grain v2 (beta)")},
                "grain model display labels");
        const auto checkGrain = [](const auto& p, double initial, double min, double max) {
            require(p.at(kOfxParamPropDefault) == std::vector<Value>{initial} &&
                        p.at(kOfxParamPropMin) == std::vector<Value>{min} &&
                        p.at(kOfxParamPropMax) == std::vector<Value>{max} &&
                        p.at(kOfxParamPropSecret) == std::vector<Value>{1},
                    "Grain v2 control defaults and bounds");
        };
        checkGrain(grain[1].properties, 0.0, -3.0, 3.0);
        checkGrain(grain[2].properties, 1.0, 0.5, 4.0);
        checkGrain(grain[3].properties, 1.0, 0.0, 1.0);

        const auto& active = definition(actual, "HalationActive");
        constexpr auto previousHint = "Add profile-derived scatter and halation to the negative raw exposure.";
        require(active.properties.at(kOfxParamPropHint) == std::vector<Value>{std::string("Enable in-emulsion scatter and back-reflection in the capture film.")},
                "halation enable hint");
        legacy.definitions.assign(actual.definitions.begin(), first);
        legacy.definitions.insert(legacy.definitions.end(), after, grain);
        legacy.definitions.back().properties[kOfxParamPropHint] = {std::string(previousGrainHint)};
        legacy.definitions.insert(legacy.definitions.end(), grainAfter, actual.definitions.end());
        const auto activeIndex = static_cast<std::size_t>(&active - actual.definitions.data());
        legacy.definitions[activeIndex].properties[kOfxParamPropHint] = {std::string(previousHint)};
        std::erase_if(legacy.definitions, [&](const auto& d) {
            return std::ranges::any_of(preflashOffsets, [&](const auto& offset) {
                       return d.name == offset.first;
                   }) ||
                   std::ranges::find(ofx_test::kPrintToneParameters, d.name) != ofx_test::kPrintToneParameters.end() || std::ranges::find(processingParameters, d.name) != processingParameters.end();
        });

        const auto dirDefaults = std::array{
            std::pair{"CouplersGammaSameLayerRgb", std::vector<Value>{static_cast<double>(0.5159F), static_cast<double>(0.5934F), static_cast<double>(0.2829F)}},
            std::pair{"CouplersGammaInterlayerRToGb", std::vector<Value>{static_cast<double>(0.4032F), static_cast<double>(0.2488F)}},
            std::pair{"CouplersGammaInterlayerGToRb", std::vector<Value>{static_cast<double>(0.2227F), static_cast<double>(0.4340F)}},
            std::pair{"CouplersGammaInterlayerBToRg", std::vector<Value>{static_cast<double>(0.1829F), static_cast<double>(0.1799F)}},
        };
        const std::array archivedDirDefaults{
            std::vector<Value>{0.341, 0.324, 0.273},
            std::vector<Value>{0.355, 0.305},
            std::vector<Value>{0.154, 0.358},
            std::vector<Value>{0.171, 0.225},
        };
        std::array<int, dirDefaults.size()> dirTokens{};
        for (std::size_t index = 0; index < dirDefaults.size(); ++index) {
            const auto& [name, values] = dirDefaults[index];
            const auto& current = definition(actual, name);
            require(current.properties.at(kOfxParamPropDefault) == values,
                    "startup DIR strengths use the exact widened binary32 words");
            const auto projected = std::ranges::find(legacy.definitions, name, &Definition::name);
            require(projected != legacy.definitions.end(), "archived DIR declaration");
            projected->properties[kOfxParamPropDefault] = archivedDirDefaults[index];
            dirTokens[index] = static_cast<int>(&current - actual.definitions.data()) + 7;
        }

        // Normalize the mock's definition tokens after excluding the declared new controls.
        constexpr int firstDefinitionToken = 7;
        const auto firstToken = static_cast<int>(first - actual.definitions.begin()) + firstDefinitionToken;
        const auto afterToken = firstToken + static_cast<int>(advanced.size());
        const auto activeToken = static_cast<int>(activeIndex) + firstDefinitionToken;
        const auto grainToken = static_cast<int>(grain - actual.definitions.begin()) + firstDefinitionToken;
        const auto grainActiveToken = grainToken - 1;
        const auto grainAfterToken = grainToken + static_cast<int>(grainV2.size());
        const auto offsetToken = static_cast<int>(firstOffset - actual.definitions.begin()) + firstDefinitionToken;
        const auto afterOffsetToken = offsetToken + static_cast<int>(preflashOffsets.size());
        const auto toneToken = static_cast<int>(firstTone - actual.definitions.begin()) + firstDefinitionToken;
        const auto afterToneToken = toneToken + static_cast<int>(ofx_test::kPrintToneParameters.size());
        const auto processingToken = static_cast<int>(&push - actual.definitions.data()) + firstDefinitionToken;
        const auto afterProcessingToken = processingToken + static_cast<int>(processingParameters.size());
        for (auto call : actual.calls) {
            const auto defines = [&](const auto& d) {
                return d.first == call.property;
            };
            if ((call.target >= firstToken && call.target < afterToken) ||
                (call.target >= grainToken && call.target < grainAfterToken) ||
                (call.target >= offsetToken && call.target < afterOffsetToken) ||
                (call.target >= toneToken && call.target < afterToneToken) ||
                (call.target >= processingToken && call.target < afterProcessingToken) ||
                (call.operation == "param_define" &&
                 std::ranges::find(processingParameters, call.property) != processingParameters.end()) ||
                (call.operation == "param_define" &&
                 std::ranges::find(ofx_test::kPrintToneParameters, call.property) != ofx_test::kPrintToneParameters.end()) ||
                (call.operation == "param_define" &&
                 (std::any_of(advanced.begin(), advanced.end(), defines) ||
                  std::any_of(grainV2.begin(), grainV2.end(), defines) ||
                  std::any_of(preflashOffsets.begin(), preflashOffsets.end(), defines)))) {
                continue;
            }
            if (call.target == activeToken && call.property == kOfxParamPropHint) {
                call.value = std::string(previousHint);
            }
            if (call.target == grainActiveToken && call.property == kOfxParamPropHint) {
                call.value = std::string(previousGrainHint);
            }
            if (call.operation == "double" && call.property == kOfxParamPropDefault) {
                const auto tokens = std::span(dirTokens);
                const auto token = std::ranges::find(tokens, call.target);
                if (token != tokens.end()) {
                    const auto index = static_cast<std::size_t>(token - tokens.begin());
                    const auto lane = static_cast<std::size_t>(call.index);
                    require(call.value == dirDefaults[index].second.at(lane), "DIR descriptor setter word");
                    call.value = archivedDirDefaults[index].at(lane);
                }
            }
            const int target = call.target;
            if (target >= grainAfterToken) {
                call.target -= static_cast<int>(grainV2.size());
            }
            if (target >= afterToken) {
                call.target -= static_cast<int>(advanced.size());
            }
            if (target >= afterOffsetToken) {
                call.target -= static_cast<int>(preflashOffsets.size());
            }
            if (target >= afterToneToken) {
                call.target -= static_cast<int>(ofx_test::kPrintToneParameters.size());
            }
            if (target >= afterProcessingToken) {
                call.target -= static_cast<int>(processingParameters.size());
            }
            legacy.calls.push_back(std::move(call));
        }
    }
    void check_startup(const std::vector<ofx_test::ContextCall>& calls) {
        const std::vector<ofx_test::ContextCall> expected{
            {"fetch", "OfxImageEffectSuite", {}, 1, 0, 0}, {"fetch", "OfxPropertySuite", {}, 1, 0, 0}, {"fetch", "OfxParameterSuite", {}, 1, 0, 0}, {"fetch", "OfxMemorySuite", {}, 1, 0, 0}, {"fetch", "OfxMultiThreadSuite", {}, 1, 0, 0}, {"fetch", "OfxMessageSuite", {}, 1, 0, 0}, {"fetch", "OfxProgressSuite", {}, 1, 0, 0}, {"fetch", "OfxProgressSuite", {}, 2, 0, 0}, {"fetch", "OfxTimeLineSuite", {}, 1, 0, 0}, {"get_int", kOfxPropAPIVersion, {}, 0, 0, 0}, {"get_int", kOfxPropAPIVersion, {}, 1, 0, 0}, {"get_string", kOfxPropName, {}, 0, 0, 0}, {"get_string", kOfxPropLabel, {}, 0, 0, 0}, {"get_int", kOfxPropVersion, {}, 0, 0, 0}, {"get_int", kOfxPropVersion, {}, 1, 0, 0}, {"get_int", kOfxPropVersion, {}, 2, 0, 0}, {"get_string", kOfxPropVersionLabel, {}, 0, 0, 0}, {"get_int", kOfxImageEffectHostPropIsBackground, {}, 0, 0, 0}, {"get_int", kOfxImageEffectPropSupportsOverlays, {}, 0, 0, 0}, {"get_int", kOfxImageEffectPropSupportsMultiResolution, {}, 0, 0, 0}, {"get_int", kOfxImageEffectPropSupportsTiles, {}, 0, 0, 0}, {"get_int", kOfxImageEffectPropTemporalClipAccess, {}, 0, 0, 0}, {"get_int", kOfxImageEffectPropSupportsMultipleClipDepths, {}, 0, 0, 0}, {"get_int", kOfxImageEffectPropSupportsMultipleClipPARs, {}, 0, 0, 0}, {"get_int", kOfxImageEffectPropSetableFrameRate, {}, 0, 0, 0}, {"get_int", kOfxImageEffectPropSetableFielding, {}, 0, 0, 0}, {"get_int", kOfxImageEffectInstancePropSequentialRender, {}, 0, 0, 0}, {"get_int", kOfxParamHostPropSupportsStringAnimation, {}, 0, 0, 0}, {"get_int", kOfxParamHostPropSupportsCustomInteract, {}, 0, 0, 0}, {"get_int", kOfxParamHostPropSupportsChoiceAnimation, {}, 0, 0, 0}, {"get_int", kOfxParamHostPropSupportsStrChoiceAnimation, {}, 0, 0, 0}, {"get_int", kOfxParamHostPropSupportsBooleanAnimation, {}, 0, 0, 0}, {"get_int", kOfxParamHostPropSupportsCustomAnimation, {}, 0, 0, 0}, {"get_pointer", kOfxPropHostOSHandle, {}, 0, 0, 0}, {"get_int", kOfxParamHostPropSupportsParametricAnimation, {}, 0, 0, 0}, {"get_string", kOfxImageEffectPropOpenCLRenderSupported, {}, 0, 0, 0}, {"get_string", kOfxImageEffectPropCudaRenderSupported, {}, 0, 0, 0}, {"get_string", kOfxImageEffectPropCudaStreamSupported, {}, 0, 0, 0}, {"get_string", kOfxImageEffectPropMetalRenderSupported, {}, 0, 0, 0}, {"get_int", kOfxImageEffectPropRenderQualityDraft, {}, 0, 0, 0}, {"get_string", kOfxImageEffectHostPropNativeOrigin, {}, 0, 0, 0}, {"get_int", kOfxParamHostPropMaxParameters, {}, 0, 0, 0}, {"get_int", kOfxParamHostPropMaxPages, {}, 0, 0, 0}, {"get_int", kOfxParamHostPropPageRowColumnCount, {}, 0, 0, 0}, {"get_int", kOfxParamHostPropPageRowColumnCount, {}, 1, 0, 0}, {"dimension", kOfxImageEffectPropSupportedComponents, {}, 0, 0, 0}, {"dimension", kOfxImageEffectPropSupportedContexts, {}, 0, 0, 0}, {"dimension", kOfxImageEffectPropSupportedPixelDepths, {}, 0, 0, 0}};
        require(calls == expected, "OFXS startup sequence");
    }
    void reference_case(const ContextHost& host, const std::vector<ofx_test::ContextCall>& startup) {
        {
            check_census(host);
            require(!host.callbackError, "reference host callback");
        }
        {
            check_startup(startup);
        }
        auto mutation = [&](const char* id, auto change) {
            ContextHost copy;
            copy.calls = host.calls;
            copy.definitions = host.definitions;
            change(copy);
            require(!same(host, copy), std::string("comparator missed ") + id);
        };
        mutation("missing", [](auto& h) {
            h.definitions.pop_back();
        });
        mutation("extra", [](auto& h) {
            h.definitions.push_back(h.definitions.back());
        });
        mutation("type", [](auto& h) {
            h.definitions[2].type = "wrong";
        });
        mutation("default", [](auto& h) {
            h.definitions[3].properties[kOfxParamPropDefault] = {99.0};
        });
        mutation("option_order", [](auto& h) {
            auto& v = h.definitions[4].properties[kOfxParamPropChoiceOption];
            require(v.size() > 1, "option mutation control");
            std::swap(v[0], v[1]);
        });
        mutation("target", [](auto& h) {
            require(!h.calls.empty(), "target mutation control");
            h.calls.back().target += 1;
        });
        {
            require(matches_trace(host, host.calls, host.calls.size()), "complete trace positive control");
            ContextHost premature;
            premature.calls = host.calls;
            const auto first = call_end(host.calls, "string/OfxPropLabel");
            require(first < host.calls.size(), "premature trace control boundary");
            premature.calls.resize(first);
            require(!matches_trace(premature, host.calls, host.calls.size()), "premature success was accepted");
        }
        {
            const auto first = call_end(host.calls, "string/OfxPropLabel");
            const auto second = call_end(host.calls, "string/OfxPropLabel", first);
            require(second > first && host.calls[first - 1].target != host.calls[second - 1].target, "distinct failure control boundaries");
            ContextHost stopped;
            stopped.calls = host.calls;
            stopped.calls.resize(first);
            require(matches_trace(stopped, host.calls, first), "first failure positive control");
            stopped.calls = host.calls;
            stopped.calls.resize(second);
            require(!matches_trace(stopped, host.calls, first), "late matching failure was accepted");
        }
    }
    void retire_scanner_grid_from_reference(ContextHost& archive) {
        constexpr auto control = "ScannerLutResolution";
        const auto definition = std::find_if(archive.definitions.begin(), archive.definitions.end(), [](const auto& row) {
            return row.name == control;
        });
        require(definition != archive.definitions.end() && definition->type == kOfxParamTypeInteger,
                "archived scanner grid definition");
        require(std::count_if(archive.definitions.begin(), archive.definitions.end(), [](const auto& row) {
                    return row.name == control;
                }) == 1,
                "archived scanner grid definition count");
        constexpr int firstDefinitionToken = 7;
        const auto token = static_cast<int>(definition - archive.definitions.begin()) + firstDefinitionToken;
        archive.definitions.erase(definition);
        require(std::erase_if(archive.calls, [&](const auto& call) {
                    return call.target == token || (call.operation == "param_define" && call.property == control);
                }) == 10,
                "archived scanner grid call count");
        for (auto& call : archive.calls) {
            if (call.target > token) {
                --call.target;
            }
        }
    }
    void expect_athanor_choice(ContextHost& reference) {
        const auto index = &definition(reference, "SpectralUpsampling") - reference.definitions.data();
        auto& properties = reference.definitions[static_cast<std::size_t>(index)].properties;
        auto& choices = properties.at(kOfxParamPropChoiceOption);
        require(choices == std::vector<ofx_test::Value>{std::string("Hanatos"), std::string("Mallett"), std::string("Arctic")}, "archived spectral choices");
        constexpr int firstDefinitionToken = 7;
        const auto target = static_cast<int>(index) + firstDefinitionToken;
        const ofx_test::ContextCall previous{"string", kOfxParamPropHint, {}, 0, target, properties.at(kOfxParamPropHint).at(0)};
        const auto hint = std::find(reference.calls.begin(), reference.calls.end(), previous);
        require(hint != reference.calls.end(), "archived spectral hint");
        choices.emplace_back(std::string("Athanor"));
        hint->value = properties.at(kOfxParamPropHint).at(0) = std::string("Choose the spectral reconstruction method used for film exposure. Hanatos uses the Hanatos 2025 LUT when available; Mallett uses the Mallett 2019 sRGB basis reconstruction; Arctic and Athanor use the Arctic 2026 beta04 and Athanor 2027 reflectance LUTs respectively.");
        reference.calls.insert(hint, {{"dimension", kOfxParamPropChoiceOption, {}, 0, target, 0}, {"string", kOfxParamPropChoiceOption, {}, 3, target, std::string("Athanor")}});
    }
    void expect_retained_control_hints(ContextHost& reference) {
        constexpr auto hint = "This setting is saved with the project and currently has no effect on the rendered image.";
        constexpr int firstDefinitionToken = 7;
        for (const std::string_view name : {"PrintShadowCompensationFactor", "PrintShadowCompensationDensity", "PrintShadowCompensationTransition", "ReferenceIlluminant"}) {
            const auto index = &definition(reference, name) - reference.definitions.data();
            auto& properties = reference.definitions[static_cast<std::size_t>(index)].properties;
            const auto target = static_cast<int>(index) + firstDefinitionToken;
            const ofx_test::ContextCall hintCall{"string", kOfxParamPropHint, {}, 0, target, std::string(hint)};

            if (name == "ReferenceIlluminant") {
                require(!properties.contains(kOfxParamPropHint), "archived Reference illuminant had no hint");
                const ofx_test::ContextCall evaluate{"int", kOfxParamPropEvaluateOnChange, {}, 0, target, 1};
                const auto position = std::find(reference.calls.begin(), reference.calls.end(), evaluate);
                require(position != reference.calls.end(), "archived Reference illuminant hint position");
                reference.calls.insert(position, hintCall);
            } else {
                auto archivedHint = hintCall;
                archivedHint.value = properties.at(kOfxParamPropHint).at(0);
                const auto position = std::find(reference.calls.begin(), reference.calls.end(), archivedHint);
                require(position != reference.calls.end(), "archived hint call for " + std::string(name));
                *position = hintCall;
            }
            properties[kOfxParamPropHint] = {std::string(hint)};
        }
    }
    void expect_colour_controls(ContextHost& reference) {
        constexpr int firstToken = 7;
        const auto appendChoices = [&](const char* name, std::size_t oldCount, const auto& labels) {
            const auto index = &definition(reference, name) - reference.definitions.data();
            const auto target = static_cast<int>(index) + firstToken;
            auto& options = reference.definitions[static_cast<std::size_t>(index)].properties.at(kOfxParamPropChoiceOption);
            require(options.size() == oldCount, "archived colour menu size");
            auto position = std::ranges::find_if(reference.calls, [target](const auto& call) {
                return call.target == target && call.property == kOfxParamPropDefault;
            });
            require(position != reference.calls.end(), "colour menu default");
            for (const auto label : labels) {
                const auto option = static_cast<int>(options.size());
                options.emplace_back(std::string(label));
                position = reference.calls.insert(position, {{"dimension", kOfxParamPropChoiceOption, {}, 0, target, 0}, {"string", kOfxParamPropChoiceOption, {}, option, target, std::string(label)}});
                position += 2;
            }
        };
        appendChoices("InputColorSpace", 4, std::array{"DaVinci Wide Gamut / DaVinci Intermediate", "ACEScct (AP1)", "Sony S-Gamut3.Cine / S-Log3", "ARRI Wide Gamut 3 / LogC3 EI 800", "ARRI Wide Gamut 4 / LogC4", "Rec.709 / Gamma 2.4"});
        appendChoices("OutputColorSpace", 9, std::array{"ACEScct (AP1)"});

        // The new Boolean has the same parent, default and evaluation policy as gamut compression.
        const auto& gamut = definition(reference, "OutputGamutCompression");
        const auto slot = &gamut - reference.definitions.data();
        const int target = firstToken + static_cast<int>(slot);
        const std::string label = "Clip output";
        const std::string hint = "Limit linear RGB to 0-1. Turn off to keep negative values and highlights above 1.0. Output gamut compression can still reduce highlights.";
        auto clip = gamut;
        clip.name = "ClipOutput";
        clip.properties.at(kOfxPropLabel) = {label};
        clip.properties.at(kOfxParamPropHint) = {hint};
        reference.definitions.insert(reference.definitions.begin() + slot, clip);
        const auto position = std::ranges::find_if(reference.calls, [](const auto& call) {
            return call.operation == "param_define" && call.property == "OutputGamutCompression";
        });
        require(position != reference.calls.end(), "gamut checkbox declaration");
        for (auto& call : reference.calls) {
            if (call.target >= target) {
                ++call.target;
            }
        }
        reference.calls.insert(position, {{"param_define", "ClipOutput", kOfxParamTypeBoolean, 0, 0, 0}, {"string", kOfxPropLabel, {}, 0, target, label}, {"string", kOfxParamPropHint, {}, 0, target, hint}, {"int", kOfxParamPropDefault, {}, 0, target, 1}, {"string", kOfxParamPropParent, {}, 0, target, std::string("OutputEncodingGroup")}, {"int", kOfxParamPropEvaluateOnChange, {}, 0, target, 1}});
    }
    void expect_control_presentation(ContextHost& reference) {
        constexpr std::array controls{
            std::tuple{"InputCctfDecoding", "Decode input CCTF", "Enable to decode the selected input curve. Leave off for linear RGB in the selected colour space."},
            std::tuple{"OutputCctfEncoding", "Apply output CCTF", "Apply the selected output curve and clip RGB to 0-1. Turn off for linear RGB and control clipping with Clip output."},
            std::tuple{"CameraAutoExposure", "Auto exposure (camera)", "Sets starting exposure from the input. Turn off for a fixed starting exposure."},
            std::tuple{"CameraMeteringMethod", "Metering method", "Chooses which parts of the scene influence Auto."},
            std::tuple{"Exposure", "Camera offset (EV)", "Adds or removes light at the film, even with Auto on. +1 doubles the light. Print balance can reduce the visible change."},
            std::tuple{"PrintExposureCompensation", "Balance print for camera EV", "Enable to include the camera offset and linked change. Disable to balance the same film at zero offset. Both agree at zero total offset. A colour cast can remain."},
            std::tuple{"PrintExposure", "Print exposure (×)", "Adjusts light reaching the paper after balancing. 1× leaves it unchanged."},
        };
        for (const auto& [name, label, hint] : controls) {
            const auto index = &definition(reference, name) - reference.definitions.data();
            auto& properties = reference.definitions[static_cast<std::size_t>(index)].properties;
            const auto target = static_cast<int>(index) + 7;
            const ofx_test::ContextCall previousLabel{"string", kOfxPropLabel, {}, 0, target, properties.at(kOfxPropLabel).at(0)};
            const auto labelCall = std::ranges::find(reference.calls, previousLabel);
            require(labelCall != reference.calls.end(), "archived exposure label");
            labelCall->value = properties.at(kOfxPropLabel).at(0) = std::string(label);
            const ofx_test::ContextCall hintCall{"string", kOfxParamPropHint, {}, 0, target, std::string(hint)};
            if (properties.contains(kOfxParamPropHint)) {
                auto previousHint = hintCall;
                previousHint.value = properties.at(kOfxParamPropHint).at(0);
                const auto existing = std::ranges::find(reference.calls, previousHint);
                require(existing != reference.calls.end(), "archived exposure hint");
                *existing = hintCall;
            } else {
                const auto firstDefault = std::ranges::find_if(reference.calls, [target](const auto& row) {
                    return row.target == target && row.property == kOfxParamPropDefault && row.index == 0;
                });
                require(firstDefault != reference.calls.end(), "archived exposure default");
                reference.calls.insert(firstDefault, hintCall);
            }
            properties[kOfxParamPropHint] = {std::string(hint)};
        }
    }
    void filter_case(OfxPlugin* plugin, const ContextHost& reference) {
        ContextHost first, second;
        {
            require(describe(plugin, first) == kOfxStatOK && !first.callbackError, "candidate filter");
            ContextHost legacy;
            historical_descriptor_projection(first, legacy);
            const auto& clip = definition(legacy, "ClipOutput");
            const auto index = &clip - legacy.definitions.data();
            require(index > 0 && legacy.definitions[static_cast<std::size_t>(index - 1)].name == "OutputCctfEncoding" &&
                        clip.type == kOfxParamTypeBoolean,
                    "clip checkbox follows output encoding");
            require(same(reference, legacy), "candidate legacy descriptors differ from reference");
            legacy.definitions.erase(legacy.definitions.begin() + index);
            check_census(legacy);
            auto altered = ofx_test::reference::context(reference);
            altered[3][0][0] = "altered";
            ContextHost changed;
            ofx_test::reference::context(altered, changed);
            require(!same(changed, legacy), "candidate accepted altered reference definition");
            altered = ofx_test::reference::context(reference);
            std::swap(altered[3][0], altered[3][1]);
            ContextHost reordered;
            ofx_test::reference::context(altered, reordered);
            require(!same(reordered, legacy), "candidate accepted reordered reference definitions");
        }
        {
            require(describe(plugin, second) == kOfxStatOK && !second.callbackError && first.definitions == second.definitions && first.calls == second.calls, "fresh filter repeat");
        }
        {
            check_choice_pairs(first);
        }
    }
    void contexts_case(OfxPlugin* plugin) {
        const std::array pairs{std::pair{"generator", kOfxImageEffectContextGenerator}, std::pair{"transition", kOfxImageEffectContextTransition}, std::pair{"paint", kOfxImageEffectContextPaint}, std::pair{"general", kOfxImageEffectContextGeneral}, std::pair{"retimer", kOfxImageEffectContextRetimer}};
        for (const auto& [id, name] : pairs) {
            ContextHost host;
            host.context = name;
            require(describe(plugin, host) == kOfxStatOK && host.definitions.empty() && host.calls.size() == 4 && !host.callbackError, "nonfilter context");
        }
        {
            ContextHost host;
            host.context = "unknown";
            require(describe(plugin, host) == kOfxStatFailed && host.calls.size() == 4 && host.definitions.empty(), "unknown context");
        }
        {
            ContextHost host;
            require(call(plugin, kOfxImageEffectActionDescribeInContext, nullptr, host.context_handle()) == kOfxStatErrBadHandle && host.calls.empty(), "null effect");
        }
        {
            ContextHost host;
            require(call(plugin, kOfxImageEffectActionDescribeInContext, host.effect_handle()) == kOfxStatErrBadHandle && host.calls.empty(), "null input");
        }
        {
            ContextHost host;
            require(call(plugin, kOfxActionDescribe, host.effect_handle()) == kOfxStatOK && host.effectValues[kOfxImageEffectPropSupportedContexts] == std::vector<ofx_test::Value>{std::string(kOfxImageEffectContextFilter)}, "advertised contexts");
        }
    }
    void acquisitions_case(OfxPlugin* plugin, const ContextHost& baseline) {
        const std::vector<std::string> names{"effect_first", "param_set", "param_props", "get_string/OfxImageEffectPropContext"};
        auto ids = matrix_rows("status", names);
        for (const auto* id : {"null_first", "null_params_filter", "null_params_nonfilter", "null_param_props", "null_context", "failed_null_context", "failed_null_first"}) {
            ids.emplace_back(id);
        }
        for (const auto& name : names) {
            for (int status = 0; status < 15; ++status) {
                ContextHost host;
                host.statuses[name] = status;
                const auto result = describe(plugin, host);
                int expected = kOfxStatOK;
                if (!accepted(status)) {
                    expected = name.starts_with("get_string/") ? property_result(status) : status;
                }
                require(result == expected, "acquisition status " + name);
                const auto count = accepted(status) ? baseline.calls.size() : call_end(baseline.calls, name);
                require(matches_trace(host, baseline.calls, count), "exact acquisition trace " + name);
            }
        }
        {
            ContextHost h;
            h.nullOutputs["effect_first"] = true;
            require(describe(plugin, h) == kOfxStatErrBadHandle, "null first");
            require(matches_trace(h, baseline.calls, call_end(baseline.calls, "effect_first")), "null first trace");
        }
        {
            ContextHost h;
            h.nullOutputs["param_set"] = true;
            auto expected = baseline.calls;
            expected.erase(expected.begin() + static_cast<std::ptrdiff_t>(call_end(expected, "param_props") - 1));
            const auto count = call_end(expected, "param_define/InputGroup") - 1;
            require(describe(plugin, h) == kOfxStatErrBadHandle && h.definitions.size() == 2 && h.definitions[0].name == "Source" && h.definitions[1].name == "Output", "null params filter");
            require(matches_trace(h, expected, count), "null params filter trace");
        }
        {
            ContextHost h;
            h.nullOutputs["param_set"] = true;
            h.context = kOfxImageEffectContextGeneral;
            auto expected = baseline.calls;
            expected.erase(expected.begin() + static_cast<std::ptrdiff_t>(call_end(expected, "param_props") - 1));
            expected[call_end(expected, "get_string/OfxImageEffectPropContext") - 1].text = kOfxImageEffectContextGeneral;
            const auto count = call_end(expected, "get_string/OfxImageEffectPropContext");
            require(describe(plugin, h) == kOfxStatOK && h.definitions.empty(), "null params nonfilter");
            require(matches_trace(h, expected, count), "null params nonfilter trace");
        }
        {
            ContextHost h;
            h.nullOutputs["param_props"] = true;
            require(describe(plugin, h) == kOfxStatOK && h.definitions == baseline.definitions, "unused params properties");
            require(matches_trace(h, baseline.calls, baseline.calls.size()), "unused params properties trace");
        }
        {
            ContextHost h;
            h.nullOutputs["get_string"] = true;
            require(describe(plugin, h) == kOfxStatErrBadHandle, "null context");
            require(matches_trace(h, baseline.calls, call_end(baseline.calls, "get_string/OfxImageEffectPropContext")), "null context trace");
        }
        {
            ContextHost h;
            h.nullOutputs["get_string"] = true;
            h.statuses["get_string/OfxImageEffectPropContext"] = kOfxStatErrMemory;
            require(describe(plugin, h) == kOfxStatErrMemory, "failed null context precedence");
            require(matches_trace(h, baseline.calls, call_end(baseline.calls, "get_string/OfxImageEffectPropContext")), "failed null context trace");
        }
        {
            ContextHost h;
            h.nullOutputs["effect_first"] = true;
            h.statuses["effect_first"] = kOfxStatErrMemory;
            require(describe(plugin, h) == kOfxStatErrMemory, "failed null first precedence");
            require(matches_trace(h, baseline.calls, call_end(baseline.calls, "effect_first")), "failed null first trace");
        }
    }
    void definitions_case(OfxPlugin* plugin, const ContextHost& baseline) {
        const std::vector<std::string> kinds{"InputGroup", "Exposure", "CameraMeteringMethod", "CameraAutoExposure", "FilmProfileKey", "CouplersLangmuirDonorKRgb", "CouplersGammaInterlayerRToGb", "HalationBounceCount", "GrainResetAdvanced"};
        auto ids = matrix_rows("param", {"InputGroup"});
        for (const auto& name : kinds) {
            ids.push_back("kind/" + name);
        }
        for (int status = 0; status < 15; ++status) {
            ids.push_back("clip/" + std::to_string(status));
        }
        for (const auto* id : {"null_param", "null_clip", "failed_null_param", "failed_null_clip"}) {
            ids.emplace_back(id);
        }
        for (int status = 0; status < 15; ++status) {
            ContextHost h;
            h.statuses["param_define/InputGroup"] = status;
            require(describe(plugin, h) == (accepted(status) ? kOfxStatOK : status), "paramDefine status");
            const auto count = accepted(status) ? baseline.calls.size() : call_end(baseline.calls, "param_define/InputGroup");
            require(matches_trace(h, baseline.calls, count), "exact paramDefine trace");
        }
        for (const auto& name : kinds) {
            ContextHost h;
            h.statuses["param_define/" + name] = kOfxStatErrMemory;
            require(describe(plugin, h) == kOfxStatErrMemory, "param kind failure");
            require(matches_trace(h, baseline.calls, call_end(baseline.calls, "param_define/" + name)), "exact parameter kind trace");
        }
        {
            ContextHost h;
            h.nullOutputs["param_define"] = true;
            require(describe(plugin, h) == kOfxStatErrBadHandle, "null parameter");
            require(matches_trace(h, baseline.calls, call_end(baseline.calls, "param_define/InputGroup")), "null parameter trace");
        }
        {
            ContextHost h;
            h.nullOutputs["clip_define"] = true;
            require(describe(plugin, h) == kOfxStatErrBadHandle, "null clip");
            require(matches_trace(h, baseline.calls, call_end(baseline.calls, "clip_define/Source")), "null clip trace");
        }
        {
            ContextHost h;
            h.statuses["param_define/InputGroup"] = kOfxStatErrMemory;
            h.nullOutputs["param_define"] = true;
            require(describe(plugin, h) == kOfxStatErrMemory, "paramDefine status before null");
            require(matches_trace(h, baseline.calls, call_end(baseline.calls, "param_define/InputGroup")), "failed null parameter trace");
        }
        {
            ContextHost h;
            h.statuses["clip_define/Source"] = kOfxStatErrMemory;
            h.nullOutputs["clip_define"] = true;
            require(describe(plugin, h) == kOfxStatErrBadHandle, "clipDefine ignores status before null");
            require(matches_trace(h, baseline.calls, call_end(baseline.calls, "clip_define/Source")), "failed null clip trace");
        }
        for (int status = 0; status < 15; ++status) {
            ContextHost h;
            h.statuses["clip_define/Source"] = status;
            require(describe(plugin, h) == kOfxStatOK && h.definitions == baseline.definitions && h.calls == baseline.calls, "clip status ignored");
        }
    }
    void properties_case(OfxPlugin* plugin, const ContextHost& baseline) {
        const std::vector<std::string> operations{"string/OfxPropLabel", "int/OfxImageEffectPropSupportsTiles", "double/OfxParamPropDefault", "dimension/OfxImageEffectPropSupportedComponents"};
        auto ids = matrix_rows("required", operations);
        for (int status = 0; status < 15; ++status) {
            ids.push_back("hint/" + std::to_string(status));
            ids.push_back("open/" + std::to_string(status));
        }
        for (const auto* id : {"hint_then_required", "open_then_required", "append_nonzero", "negative_dimension", "negative_choice", "negative_enum", "unpaired_dimensions", "exact_double"}) {
            ids.emplace_back(id);
        }
        for (const auto& operation : operations) {
            for (int status = 0; status < 15; ++status) {
                ContextHost h;
                h.statuses[operation] = status;
                require(describe(plugin, h) == (accepted(status) ? kOfxStatOK : property_result(status)), "property status " + operation);
                const auto count = accepted(status) ? baseline.calls.size() : call_end(baseline.calls, operation);
                require(matches_trace(h, baseline.calls, count), "exact required property trace " + operation);
            }
        }
        for (int status = 0; status < 15; ++status) {
            for (const auto& [id, key] : {std::pair{"hint", "string/OfxParamPropHint"}, std::pair{"open", "int/OfxParamPropGroupOpen"}}) {
                ContextHost h;
                h.statuses[key] = status;
                require(describe(plugin, h) == kOfxStatOK && !h.callbackError && h.calls == baseline.calls, "suppressed property status");
            }
        }
        for (const auto& [id, key] : {std::pair{"hint_then_required", "string/OfxParamPropHint"}, std::pair{"open_then_required", "int/OfxParamPropGroupOpen"}}) {
            ContextHost h;
            h.statuses[key] = kOfxStatErrMemory;
            h.statusAfter[key] = {"double/OfxParamPropDefault", kOfxStatErrMemory};
            const auto trigger = call_end(baseline.calls, key);
            const auto count = call_end(baseline.calls, "double/OfxParamPropDefault", trigger);
            require(describe(plugin, h) == kOfxStatErrMemory, "later required failure precedence");
            require(matches_trace(h, baseline.calls, count), "exact later required failure trace");
        }
        {
            ContextHost h;
            h.dimensions[kOfxParamPropChoiceOption] = 2;
            h.dimensions[kOfxParamPropChoiceEnum] = 2;
            auto expected = baseline.calls;
            for (auto& c : expected) {
                if (c.operation == "string" && (c.property == kOfxParamPropChoiceOption || c.property == kOfxParamPropChoiceEnum)) {
                    c.index = 2;
                }
            }
            require(describe(plugin, h) == kOfxStatOK, "nonzero append");
            require(matches_trace(h, expected, expected.size()), "complete nonzero append trace");
            require(std::any_of(h.calls.begin(), h.calls.end(), [](const auto& c) {
                        return c.operation == "string" && c.property == kOfxParamPropChoiceEnum && c.index == 2;
                    }),
                    "append index");
            check_choice_pairs(h);
        }
        {
            ContextHost h;
            h.dimensions[kOfxImageEffectPropSupportedComponents] = -1;
            require(describe(plugin, h) == kOfxStatErrBadIndex, "negative dimension");
            require(matches_trace(h, baseline.calls, call_end(baseline.calls, "dimension/OfxImageEffectPropSupportedComponents")), "negative component dimension trace");
        }
        {
            ContextHost h;
            h.dimensions[kOfxParamPropChoiceOption] = -1;
            require(describe(plugin, h) == kOfxStatErrBadIndex, "negative choice dimension");
            require(matches_trace(h, baseline.calls, call_end(baseline.calls, "dimension/OfxParamPropChoiceOption")), "negative choice dimension trace");
        }
        {
            ContextHost h;
            h.dimensions[kOfxParamPropChoiceEnum] = -1;
            require(describe(plugin, h) == kOfxStatErrBadIndex, "negative enum dimension");
            require(matches_trace(h, baseline.calls, call_end(baseline.calls, "dimension/OfxParamPropChoiceEnum")), "negative enum dimension trace");
        }
        {
            ContextHost h;
            h.dimensions[kOfxParamPropChoiceOption] = 1;
            h.dimensions[kOfxParamPropChoiceEnum] = 0;
            auto expected = baseline.calls;
            const auto count = call_end(expected, "dimension/OfxParamPropChoiceEnum");
            for (std::size_t i = 0; i < count; ++i) {
                if (expected[i].operation == "string" && expected[i].property == kOfxParamPropChoiceOption) {
                    expected[i].index = 1;
                }
            }
            require(describe(plugin, h) == kOfxStatFailed, "mismatched dimensions");
            require(matches_trace(h, expected, count), "mismatched dimensions trace");
        }
        {
            require(std::any_of(baseline.calls.begin(), baseline.calls.end(), [](const auto& c) {
                        return c.operation == "double" && std::holds_alternative<double>(c.value) && std::get<double>(c.value) != 0.0;
                    }),
                    "double positive control");
        }
    }
    void catalog_case(const ContextHost& host, const ContextHost& reference) {
        for (const auto& [id, name, value] : {std::tuple{"film", "FilmProfileKey", "kodak_portra_400"}, std::tuple{"print", "PrintProfileKey", "kodak_portra_endura"}}) {
            const auto& d = definition(host, name);
            const auto& r = definition(reference, name);
            require(d.properties == r.properties && d.properties.at(kOfxParamPropDefault) == std::vector<ofx_test::Value>{std::string(value)}, "catalog default/equality");
            const auto& keys = d.properties.at(kOfxParamPropChoiceEnum);
            const auto& labels = d.properties.at(kOfxParamPropChoiceOption);
            require(!keys.empty() && keys.size() == labels.size(), "catalog options");
        }
        {
            const auto& p = definition(host, "ScanRoute").properties;
            require(p.at(kOfxParamPropChoiceEnum) == std::vector<ofx_test::Value>{std::string("NegativeDirectScan"), std::string("NegativePrintScan"), std::string("PositiveDirectScan"), std::string("PositivePrintScan")}, "route keys");
            require(p.at(kOfxParamPropChoiceOption) == std::vector<ofx_test::Value>{std::string("Negative direct scan"), std::string("Negative print scan"), std::string("Positive direct scan"), std::string("Positive print scan")}, "route labels");
        }
    }
    void reentry_case(OfxPlugin* plugin, const ContextHost& baseline) {
        {
            ContextHost h;
            int nested = -1;
            h.reentry = [&] {
                nested = call(plugin, kOfxActionUnload);
            };
            require(describe(plugin, h) == kOfxStatOK && nested == kOfxStatErrFatal && h.calls == baseline.calls && h.definitions == baseline.definitions, "reentrant unload");
        }
        ContextHost replacement;
        {
            ContextHost h;
            h.reentry = [&] {
                plugin->setHost(replacement.binding());
            };
            require(describe(plugin, h) == kOfxStatOK && h.calls == baseline.calls && h.definitions == baseline.definitions, "reentrant setHost held borrow");
            ContextHost next;
            require(describe(plugin, next) == kOfxStatFailed && next.calls.empty(), "rebind disposition");
            require(call(plugin, kOfxActionUnload) == kOfxStatOK, "rebind cleanup");
        }
        {
            plugin->setHost(replacement.binding());
            require(call(plugin, kOfxActionLoad) == kOfxStatOK, "rebind reload");
            ContextHost h;
            require(describe(plugin, h) == kOfxStatOK && h.definitions == baseline.definitions && h.calls == baseline.calls, "rebind recovery");
            require(call(plugin, kOfxActionUnload) == kOfxStatOK, "rebind final unload");
        }
    }
} // namespace

int main(int argc, char** argv) try {
    require(argc == 3 && std::string_view(argv[1]) == "--reference", "usage: context fixture --reference file");
    auto* candidate = OfxGetPlugin(0);
    require(candidate, "candidate descriptor");
    ContextHost oracle;
    ofx_test::reference::context(ofx_test::reference::read(argv[2], "context"), oracle);
    retire_scanner_grid_from_reference(oracle);
    require(std::erase_if(oracle.calls, [](const auto& call) {
                return call.operation == "effect_second";
            }) == 1,
            "archived duplicate descriptor acquisition count");
    reference_case(oracle, oracle.startup);
    expect_retained_control_hints(oracle);
    expect_athanor_choice(oracle);
    expect_control_presentation(oracle);
    expect_colour_controls(oracle);
    ContextHost binding;
    candidate->setHost(binding.binding());
    require(call(candidate, kOfxActionLoad) == kOfxStatOK, "candidate load");
    ContextHost baseline;
    require(describe(candidate, baseline) == kOfxStatOK && !baseline.callbackError, "candidate baseline");
    filter_case(candidate, oracle);
    contexts_case(candidate);
    acquisitions_case(candidate, baseline);
    definitions_case(candidate, baseline);
    properties_case(candidate, baseline);
    catalog_case(baseline, oracle);
    reentry_case(candidate, baseline);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "context fixture: %s\n", error.what());
    return 1;
}
