#include <algorithm>
#include <array>
#include <cstdio>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "ofxImageEffectExt.h"
#include "ofxMessage.h"

#include "instance_host.h"
#include "host_reference.h"

#include "juicer_ofx_api.h"

namespace {
    using ofx_test::InstanceCall;
    using ofx_test::InstanceHost;
    void require(bool condition, std::string_view message) {
        if (!condition) {
            throw std::runtime_error(std::string(message));
        }
    }
    OfxStatus call(OfxPlugin* plugin, const char* action, const void* handle = nullptr, OfxPropertySetHandle input = nullptr) {
        return plugin->mainEntry(action, handle, input, nullptr);
    }
    std::vector<std::string> handles(const std::vector<InstanceCall>& calls, std::string_view operation) {
        std::vector<std::string> result;
        for (const auto& entry : calls) {
            if (entry.operation == operation) {
                result.push_back(entry.property);
            }
        }
        return result;
    }
    using ofx_test::reference::advanced_halation_parameter;
    constexpr std::string_view kArchivedScannerGrid = "ScannerLutResolution";
    constexpr std::string_view kIntegerControl = "HalationBounceCount";
    constexpr std::array<std::string_view, 4> kGrainMasters{
        "GrainParticleScaleMaster", "GrainParticleScaleLayersMaster", "GrainDensityMinMaster", "GrainUniformityMaster"};

    void project_archived_control_reads(std::vector<InstanceCall>& calls) {
        const auto reads = [](const InstanceCall& call, std::string_view name) {
            return call.operation == "param_get" && call.target == name;
        };
        for (std::size_t i = 0; i + 3 < calls.size(); ++i) {
            if (reads(calls[i], "FilmProfileKey") && reads(calls[i + 1], "ScanRoute") &&
                reads(calls[i + 2], "FilmProfileKey") && reads(calls[i + 3], "ScanRoute") &&
                calls[i].scope == calls[i + 2].scope && calls[i + 1].scope == calls[i + 3].scope) {
                require(calls[i + 2].status == kOfxStatOK && calls[i + 3].status == kOfxStatOK &&
                            calls[i].values == calls[i + 2].values && calls[i + 1].values == calls[i + 3].values,
                        "archived route refresh repeats the same reads");
                calls.erase(calls.begin() + static_cast<std::ptrdiff_t>(i + 2),
                            calls.begin() + static_cast<std::ptrdiff_t>(i + 4));
            }
        }
    }

    void project_archived_creation_reads(std::vector<InstanceCall>& calls) {
        if (calls.size() >= 5 && calls[0].operation == "effect_properties" && calls[2] == calls[0] &&
            calls[1].property == kOfxImageEffectPropContext && calls[4] == calls[1] &&
            calls[3].operation == "set_pointer" && calls[3].property == kOfxPropInstanceData) {
            calls.erase(calls.begin() + 4);
            calls.erase(calls.begin() + 2);
        }
        std::erase_if(calls, [](const auto& call) {
            return call.operation == "param_get" && std::ranges::find(kGrainMasters, call.target) != kGrainMasters.end();
        });
        project_archived_control_reads(calls);
    }
    constexpr std::array<std::string_view, 2> kProcessingParameters{"NegativePush", "LinkCameraExposureToPush"};
    bool processing_parameter(std::string_view name) {
        return std::ranges::find(kProcessingParameters, name) != kProcessingParameters.end();
    }
    constexpr std::array<std::string_view, 5> kExposureWidgets{
        "NegativePush", "LinkCameraExposureToPush", "PrintExposureCompensation", "PrintExposure", "CameraMeteringMethod"};

    bool print_tone_parameter(std::string_view name) {
        return std::ranges::find(ofx_test::kPrintToneParameters, name) != ofx_test::kPrintToneParameters.end();
    }
    bool preflash_offset_parameter(std::string_view name) {
        return std::ranges::find(ofx_test::kPreflashOffsets, name) != ofx_test::kPreflashOffsets.end();
    }

    std::vector<InstanceCall> historical_instance_calls(std::vector<InstanceCall> calls, bool create = false) {
        std::erase_if(calls, [&](const InstanceCall& c) {
            if (c.operation == "param_handle") {
                return advanced_halation_parameter(c.property) || preflash_offset_parameter(c.property) || print_tone_parameter(c.property) || processing_parameter(c.property) || c.property == "ClipOutput";
            }
            if (c.operation == "param_properties" || c.operation == "param_get" ||
                (c.operation == "get_string" && c.property == kOfxParamPropType)) {
                return advanced_halation_parameter(c.target) || print_tone_parameter(c.target) || c.target == "ClipOutput" ||
                       (c.operation != "param_get" && processing_parameter(c.target)) ||
                       (c.operation != "param_get" && preflash_offset_parameter(c.target)) ||
                       (create && c.operation == "param_get" && (c.target == "CameraAutoExposure" || c.target == "OutputCctfEncoding")) ||
                       (c.operation == "param_get" && c.target == (create ? "HalationActive" : "GrainModel"));
            }
            constexpr std::string_view presentation = ".presentation";
            if (c.operation != "set_int" || c.property != kOfxParamPropEnabled || !c.target.ends_with(presentation)) {
                return false;
            }
            const auto name = std::string_view(c.target).substr(0, c.target.size() - presentation.size());
            return advanced_halation_parameter(name) || print_tone_parameter(name) || name == "ClipOutput" ||
                   std::ranges::find(kExposureWidgets, name) != kExposureWidgets.end();
        });
        return calls;
    }
    constexpr std::array<std::string_view, 4> kFilmParameters{
        "GrainModel", "FilmGrainAmountEv", "FilmGrainTexelPitchUm", "FilmGrainChromaFraction"};
    constexpr std::array<std::string_view, 21> kLegacyVisibility{
        "GrainSublayersActive", "GrainPreset", "GrainAmplitude", "GrainBlur", "GrainSharpness", "GrainChroma", "GrainTexture", "GrainResetAdvanced", "GrainParticleAreaUm2", "GrainParticleScaleMaster", "GrainParticleScaleLayersMaster", "GrainDensityMinMaster", "GrainUniformityMaster", "GrainBlurDyeCloudsUm", "GrainSizeMixWeight", "GrainSizeMixWeightMid", "GrainSizeMixScale", "GrainMicroStructure", "GrainDebugView", "GrainClumpTemporalMix", "GrainClumpMorphPeriodSec"};
    bool grain_v2_parameter(std::string_view name) {
        return std::find(kFilmParameters.begin(), kFilmParameters.end(), name) != kFilmParameters.end();
    }
    void project_legacy_grain_calls(std::vector<InstanceCall>& calls) {
        std::erase_if(calls, [](const InstanceCall& c) {
            if (c.operation == "param_handle") {
                return grain_v2_parameter(c.property);
            }
            if (c.operation == "param_get" || c.operation == "param_properties" ||
                (c.operation == "get_string" && c.property == kOfxParamPropType)) {
                return grain_v2_parameter(c.target);
            }
            constexpr std::string_view presentation = ".presentation";
            if (c.operation != "set_int" || c.property != kOfxParamPropSecret || !c.target.ends_with(presentation)) {
                return false;
            }
            const auto name = std::string_view(c.target).substr(0, c.target.size() - presentation.size());
            return grain_v2_parameter(name) ||
                   std::find(kLegacyVisibility.begin(), kLegacyVisibility.end(), name) != kLegacyVisibility.end();
        });
    }
    bool constructor_census(const std::vector<InstanceCall>& calls, bool legacy = false) {
        auto params = handles(calls, "param_handle");
        if (!legacy) {
            const auto first = std::find(params.begin(), params.end(), kFilmParameters.front());
            if (params.end() - first <= static_cast<std::ptrdiff_t>(kFilmParameters.size())) {
                return false;
            }
            const auto next = first + static_cast<std::ptrdiff_t>(kFilmParameters.size());
            if (*next != "GrainSublayersActive" || !std::equal(kFilmParameters.begin(), kFilmParameters.end(), first)) {
                return false;
            }
            params.erase(first, next);
        }
        const auto clips = handles(calls, "clip_handle");
        if (clips.size() != ofx_test::kInstanceClips.size()) {
            return false;
        }
        std::size_t i = 0;
        for (const auto& p : ofx_test::kInstanceParameters) {
            if (legacy && (advanced_halation_parameter(p.name) || preflash_offset_parameter(p.name) || print_tone_parameter(p.name) || processing_parameter(p.name) || p.name == "ClipOutput")) {
                continue;
            }
            if (i == params.size() || params[i++] != p.name) {
                return false;
            }
        }
        return i == params.size() && std::equal(clips.begin(), clips.end(), ofx_test::kInstanceClips.begin());
    }
    bool grain_hint_read(const InstanceCall& call) {
        return call.operation == "get_string" && call.target == "GrainChroma.presentation" && call.property == kOfxParamPropHint;
    }

    void insert_constructor_parameters(std::vector<InstanceCall>& calls, std::string_view before, std::span<const std::string_view> names) {
        const auto first = std::ranges::find_if(calls, [](const auto& call) {
            return call.operation == "param_handle";
        });
        require(first != calls.end(), "archived parameter admission begins");
        const auto next = std::find_if(first, calls.end(), [before](const auto& call) {
            return (call.operation == "param_handle" && call.property == before) ||
                   (before == "GrainPreset.presentation" && call.operation == "get_string" &&
                    call.target == before && call.property == kOfxPropLabel);
        });
        require(next != calls.end(), "archived parameter insertion boundary");
        const auto& scope = calls.front().target;
        std::vector<InstanceCall> admissions;
        for (const auto name : names) {
            admissions.push_back({"param_handle", first->target, std::string(name), 0, {}, {}});
            admissions.push_back({"get_string", std::string(name), kOfxParamPropType, 0, {}, scope});
            admissions.push_back({"param_properties", std::string(name), {}, 0, {}, scope});
        }
        calls.insert(next, admissions.begin(), admissions.end());
    }

    std::vector<InstanceCall> expected_constructor(std::vector<InstanceCall> calls) {
        require(calls.size() > 4 && calls[0].operation == "effect_properties" &&
                    calls[1].operation == "get_string" && calls[1].property == kOfxImageEffectPropContext &&
                    calls[3].operation == "param_set",
                "archived constructor acquisition prefix after read projection");
        const auto scope = calls.front().target;
        const auto publication = calls[2];
        require(publication.operation == "set_pointer" && publication.property == kOfxPropInstanceData &&
                    publication.values.size() == 1 && std::holds_alternative<void*>(publication.values.front()) &&
                    std::get<void*>(publication.values.front()),
                "archived constructor publication");
        calls[2] = {"get_pointer", scope, kOfxPropInstanceData, 0, {}, {}};
        const auto hint = std::ranges::find_if(calls, grain_hint_read);
        require(hint != calls.end() && std::next(hint) != calls.end() &&
                    std::next(hint)->operation == "param_get" && std::next(hint)->target == "FilmProfileKey",
                "archive presentation and initialization boundary");
        calls.insert(std::next(hint), publication);

        // The archive predates the advanced Halation and Film Grain admissions.
        // The harness's saved parameter table supplies the Halation group order.
        std::vector<std::string_view> halation;
        for (const auto& parameter : ofx_test::kInstanceParameters) {
            if (advanced_halation_parameter(parameter.name)) {
                halation.push_back(parameter.name);
            }
        }
        require(halation.size() == 12, "baseline halation admission count");
        insert_constructor_parameters(calls, "GrainActive", halation);
        insert_constructor_parameters(calls, "GrainSublayersActive", kFilmParameters);
        insert_constructor_parameters(calls, "PrintExposureCompensation", ofx_test::kPreflashOffsets);
        insert_constructor_parameters(calls, "OutputColorSpace", ofx_test::kPrintToneParameters);
        constexpr std::array<std::string_view, 1> clipOutput{"ClipOutput"};
        insert_constructor_parameters(calls, "OutputGamutCompression", clipOutput);
        insert_constructor_parameters(calls, "GrainPreset.presentation", kProcessingParameters);
        const auto gamma = std::ranges::find_if(calls, [](const auto& call) {
            return call.operation == "set_int" && call.target == "PrintGammaFactor.presentation" && call.property == kOfxParamPropEnabled;
        });
        require(gamma != calls.end(), "archived print gamma enablement");
        const auto gammaIndex = gamma - calls.begin();
        for (std::size_t i = 0; i < ofx_test::kPrintToneParameters.size(); ++i) {
            auto toneEnabled = *(calls.begin() + gammaIndex);
            toneEnabled.target = std::string(ofx_test::kPrintToneParameters[i]) + ".presentation";
            calls.insert(calls.begin() + gammaIndex + static_cast<std::ptrdiff_t>(i + 1), std::move(toneEnabled));
        }

        require(calls.back() == InstanceCall{"effect_properties", scope, {}, 0, {}, {}},
                "archived final instance check");
        // Baseline descriptor defaults select active profile halation, zero
        // highlight boost and the Legacy grain model.
        std::vector<InstanceCall> initialization;
        const auto setUi = [&](std::string_view name, const char* property, int value) {
            initialization.push_back({"set_int", std::string(name) + ".presentation", property, 0, {value}, scope});
        };
        for (const auto name : std::span(kExposureWidgets).first(4)) {
            setUi(name, kOfxParamPropEnabled, 1);
        }
        initialization.push_back({"param_get", "CameraAutoExposure", {}, 0, {1}, scope});
        setUi("CameraMeteringMethod", kOfxParamPropEnabled, 1);
        initialization.push_back({"param_get", "OutputCctfEncoding", {}, 0, {1}, scope});
        setUi("ClipOutput", kOfxParamPropEnabled, 0);
        initialization.push_back({"param_get", "HalationActive", {}, 0, {1}, scope});
        initialization.push_back({"param_get", "HalationReflectionSource", {}, 0, {0}, scope});
        for (const auto* name : {"HalationScatterCoreSigmaUm", "HalationScatterTailScaleUm", "HalationScatterTailWeight", "HalationReflectionSource", "HalationBounceCount", "HalationBounceDecay", "HalationRenormalize"}) {
            setUi(name, kOfxParamPropEnabled, 1);
        }
        setUi("HalationStrengthRgb", kOfxParamPropEnabled, 0);
        setUi("HalationFirstBounceSigmaUm", kOfxParamPropEnabled, 0);
        initialization.push_back({"param_get", "HalationHighlightBoostEv", {}, 0, {0.0}, scope});
        setUi("HalationHighlightProtectionEv", kOfxParamPropEnabled, 0);
        setUi("HalationHighlightBoostRange", kOfxParamPropEnabled, 0);
        initialization.push_back({"param_get", "GrainModel", {}, 0, {std::string("current")}, scope});
        for (const auto name : std::span(kFilmParameters).subspan(1)) {
            setUi(name, kOfxParamPropSecret, 1);
        }
        for (const auto name : kLegacyVisibility) {
            setUi(name, kOfxParamPropSecret, 0);
        }
        calls.insert(std::prev(calls.end()), initialization.begin(), initialization.end());
        return calls;
    }

    std::vector<InstanceCall> normalize_effect_calls(std::vector<InstanceCall> calls, std::string_view scope, const std::string& archivedScope) {
        const auto paramSet = std::string(scope) + ".params";
        for (auto& call : calls) {
            if (call.scope == scope) {
                call.scope = archivedScope;
            }
            if (call.target == scope) {
                call.target = archivedScope;
            } else if (call.target == paramSet) {
                call.target = archivedScope + ".params";
            }
        }
        return calls;
    }

    bool complete_create_matches(const std::vector<InstanceCall>& actual, std::string_view scope, const std::vector<InstanceCall>& expected) {
        // The reference representation records nullness in place of pointer addresses.
        using ofx_test::reference::calls;
        return actual.size() == expected.size() &&
               calls(normalize_effect_calls(actual, scope, expected.front().target)) == calls(expected);
    }

    void check_constructor_rejections(const std::vector<InstanceCall>& actual, std::string_view scope, const std::vector<InstanceCall>& expected) {
        const auto halation = std::ranges::find_if(actual, [](const auto& call) {
            return call.operation == "param_get" && call.target == "HalationActive";
        });
        require(halation != actual.end() && std::next(halation) != actual.end() &&
                    std::next(halation)->target == "HalationReflectionSource",
                "retained halation UI call boundary");
        const auto halationIndex = halation - actual.begin();
        auto altered = actual;
        altered.erase(altered.begin() + halationIndex);
        require(!complete_create_matches(altered, scope, expected), "ordered trace rejects a missing retained UI call");

        altered = actual;
        std::iter_swap(altered.begin() + halationIndex, altered.begin() + halationIndex + 1);
        require(!complete_create_matches(altered, scope, expected), "ordered trace rejects a reordered retained UI call");

        altered = actual;
        const auto hint = std::ranges::find_if(altered, grain_hint_read);
        require(hint != altered.end() && std::next(hint) != altered.end() &&
                    std::next(hint)->operation == "set_pointer" && std::next(hint)->property == kOfxPropInstanceData,
                "publication follows the retained presentation read");
        std::iter_swap(hint, std::next(hint));
        require(!complete_create_matches(altered, scope, expected), "ordered trace rejects publication before the retained presentation read");
    }

    bool failed_create_equivalent(std::vector<InstanceCall> actual, std::vector<InstanceCall> expected) {
        actual = historical_instance_calls(std::move(actual), true);
        project_legacy_grain_calls(actual);
        const auto isWrite = [](const InstanceCall& call) {
            return call.operation == "set_pointer" && call.property == kOfxPropInstanceData;
        };
        const auto isRead = [](const InstanceCall& call) {
            return call.operation == "get_pointer" && call.property == kOfxPropInstanceData;
        };
        if (std::any_of(actual.begin(), actual.end(), isWrite) || std::count_if(expected.begin(), expected.end(), isWrite) != 2) {
            return false;
        }
        auto publish = std::find_if(expected.begin(), expected.end(), isWrite);
        if (publish->values.size() != 1 || !std::holds_alternative<void*>(publish->values[0]) || !std::get<void*>(publish->values[0])) {
            return false;
        }
        auto clear = std::find_if(std::next(publish), expected.end(), isWrite);
        if (clear == expected.end() || clear->values.size() != 1 || !std::holds_alternative<void*>(clear->values[0]) || std::get<void*>(clear->values[0])) {
            return false;
        }
        if (std::any_of(expected.begin(), publish, [](const auto& call) {
                return call.operation == "param_handle";
            }) ||
            std::any_of(std::next(clear), expected.end(), [](const auto& call) {
                return call.operation == "param_handle";
            })) {
            return false;
        }
        expected.erase(clear);
        expected.erase(publish);
        if (ofx_test::reference::calls(actual) == ofx_test::reference::calls(expected)) {
            return true;
        }
        if (actual.size() != expected.size() + 1 || std::count_if(actual.begin(), actual.end(), isRead) != 1 ||
            std::any_of(expected.begin(), expected.end(), isRead)) {
            return false;
        }
        auto read = std::find_if(actual.begin(), actual.end(), isRead);
        if (std::any_of(actual.begin(), read, [](const auto& call) {
                return call.operation == "param_handle";
            })) {
            return false;
        }
        actual.erase(read);
        return ofx_test::reference::calls(actual) == ofx_test::reference::calls(expected);
    }
    struct HandleFault {
        std::string name;
        int injected;
        OfxStatus status;
        std::vector<std::string> params;
        std::vector<InstanceCall> calls;
    };
    std::vector<HandleFault> handle_faults(OfxPlugin* plugin, InstanceHost& host, bool includeNull, const std::vector<HandleFault>* expected = nullptr) {
        std::vector<HandleFault> results;
        auto append = [&](HandleFault value, std::string_view scope) {
            if (expected) {
                const auto& r = expected->at(results.size());
                if (value.name == kIntegerControl) {
                    require(r.name == kArchivedScannerGrid && value.injected == r.injected && value.status == r.status &&
                                !value.calls.empty() && value.calls.back().operation == "get_string" &&
                                value.calls.back().target == kIntegerControl && value.calls.back().property == kOfxParamPropType &&
                                !value.params.empty() && value.params.back() == kIntegerControl,
                            "integer type fault stops at the live type query");
                    results.push_back(std::move(value));
                    return;
                }
                auto legacyParams = value.params;
                std::erase_if(legacyParams, [](const auto& name) {
                    return advanced_halation_parameter(name) || grain_v2_parameter(name) || preflash_offset_parameter(name) || print_tone_parameter(name) || processing_parameter(name) || name == "ClipOutput";
                });
                require(value.name == r.name && value.injected == r.injected && value.status == r.status && legacyParams == r.params, "handle fault membership");
                const bool success = value.status == kOfxStatOK;
                const auto expectedCalls = success ? expected_constructor(r.calls) : r.calls;
                const auto matches = [&](const auto& trace) {
                    return success ? complete_create_matches(trace, scope, expectedCalls) : failed_create_equivalent(trace, expectedCalls);
                };
                require(matches(value.calls), "handle fault full continuation");
                auto shortened = value.calls;
                require(!shortened.empty(), "handle continuation boundary");
                shortened.pop_back();
                require(!matches(shortened), "handle premature success negative control");
                auto extended = value.calls;
                extended.push_back(value.calls.back());
                require(!matches(extended), "handle late stop negative control");
            }
            results.push_back(std::move(value));
        };
        const std::array names{"Exposure", "GrainParticleScale", "PrintShadowCompensationTransition"};
        for (std::size_t index = 0; index < names.size(); ++index) {
            ([&] {
                const char* name = names[index];
                for (int status = kOfxStatOK; status <= kOfxStatReplyDefault; ++status) {
                    auto* effect = host.create_effect();
                    host.clear_calls();
                    host.fail_next(std::string("param_handle/") + name, status);
                    const auto actual = call(plugin, kOfxActionCreateInstance, effect);
                    auto seen = handles(host.calls(), "param_handle");
                    auto calls = host.calls();
                    require(!seen.empty() && std::find(seen.begin(), seen.end(), name) != seen.end(), "fault boundary reached");
                    if (actual == kOfxStatOK) {
                        require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "fault success cleanup");
                    } else {
                        require(host.instance_data(effect) == nullptr, "fault rollback");
                    }
                    append({name, status, actual, std::move(seen), std::move(calls)}, host.effect_scope(effect));
                }
            })();
        }
        const std::array acquisitionIds{"source", "output", "parameter_properties", "parameter_type"};
        const std::array acquisitionFaults{"clip_handle/Source", "clip_handle/Output", "param_properties/Exposure", "get_string/OfxParamPropType"};
        for (std::size_t index = 0; index < acquisitionIds.size(); ++index) {
            ([&] {
                const char* operation = acquisitionFaults[index];
                for (int status = kOfxStatOK; status <= kOfxStatReplyDefault; ++status) {
                    auto* effect = host.create_effect();
                    host.clear_calls();
                    host.fail_next(operation, status);
                    const auto actual = call(plugin, kOfxActionCreateInstance, effect);
                    auto seen = handles(host.calls(), "param_handle");
                    auto calls = host.calls();
                    const auto slash = std::string_view(operation).find('/');
                    require(std::any_of(calls.begin(), calls.end(), [&](const auto& c) {
                                return c.operation == std::string_view(operation).substr(0, slash) &&
                                       (c.property == std::string_view(operation).substr(slash + 1) || c.target == std::string_view(operation).substr(slash + 1)) && c.status == status;
                            }),
                            "acquisition fault boundary reached");
                    if (actual == kOfxStatOK) {
                        require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "acquisition fault cleanup");
                    } else {
                        require(host.instance_data(effect) == nullptr, "acquisition fault rollback");
                    }
                    append({operation, status, actual, std::move(seen), std::move(calls)}, host.effect_scope(effect));
                }
            })();
        }
        const std::array typedNames{"Exposure", "CameraAutoExposure", "CameraFilmFormatPreset", "FilmProfileKey", "HalationBounceCount", "ScannerUnsharpMask", "CouplersLangmuirDonorKRgb", "GrainResetAdvanced"};
        ([&] {
            for (std::size_t index = 0; index < typedNames.size(); ++index) {
                ([&] {
                    const char* name = typedNames[index];
                    auto* effect = host.create_effect();
                    host.set_parameter_type(effect, name, "InvalidParameterType");
                    host.clear_calls();
                    const auto actual = call(plugin, kOfxActionCreateInstance, effect);
                    auto seen = handles(host.calls(), "param_handle");
                    auto calls = host.calls();
                    require(actual != kOfxStatOK && host.instance_data(effect) == nullptr, "type mismatch rollback");
                    append({name, -1, actual, std::move(seen), std::move(calls)}, host.effect_scope(effect));
                })();
            }
        })();
        if (includeNull) {
            ([&] {
                for (const auto* operation : {"param_handle/Exposure", "param_handle/PrintShadowCompensationTransition", "clip_handle/Source", "clip_handle/Output", "param_properties/Exposure"}) {
                    auto* effect = host.create_effect();
                    host.clear_calls();
                    host.null_next(operation);
                    const auto actual = call(plugin, kOfxActionCreateInstance, effect);
                    auto seen = handles(host.calls(), "param_handle");
                    auto calls = host.calls();
                    const auto slash = std::string_view(operation).find('/');
                    require(actual == kOfxStatErrBadHandle && host.instance_data(effect) == nullptr, "null handle rollback");
                    require(!calls.empty() && calls.back().operation == std::string_view(operation).substr(0, slash) &&
                                (calls.back().property == std::string_view(operation).substr(slash + 1) || calls.back().target == std::string_view(operation).substr(slash + 1)),
                            "null handle exact terminal call");
                    results.push_back({operation, -2, actual, std::move(seen), std::move(calls)});
                }
            })();
        }
        return results;
    }
    struct EditScenario {
        const char* id;
        const char* name;
        std::vector<ofx_test::InstanceValue> authored;
        const char* observed;
    };
    const std::vector<EditScenario>& edit_scenarios() {
        static const std::vector<EditScenario> cases{
            {"camera_manual", "CameraFilmFormatMm", {40.0}, "CameraFilmFormatPreset"},
            {"film_route", "FilmProfileKey", {std::string()}, "ScanRoute"},
            {"gamma_manual", "CouplersGammaSameLayerRgb", {0.2, 0.3, 0.4}, "CouplersGammaUseStock"},
            {"stock_defaults", "CouplersGammaUseStock", {1}, "CouplersGammaSameLayerRgb"},
            {"grain_preset", "GrainPreset", {1}, "GrainAmplitude"},
            {"grain_preset_fine", "GrainPreset", {0}, "GrainAmplitude"},
            {"grain_preset_coarse", "GrainPreset", {2}, "GrainAmplitude"},
            {"grain_reset", "GrainResetAdvanced", {}, "GrainParticleScaleMaster"},
            {"grain_masters", "GrainParticleScaleMaster", {1.5}, "GrainParticleScale"},
            {"grain_layers_master", "GrainParticleScaleLayersMaster", {1.6}, "GrainParticleScaleLayers"},
            {"grain_density_master", "GrainDensityMinMaster", {0.2}, "GrainDensityMin"},
            {"grain_uniformity_master", "GrainUniformityMaster", {0.8}, "GrainUniformity"},
            {"grain_linked", "GrainSharpness", {0.5}, "GrainTexture"}};
        return cases;
    }
    struct ActionScenario {
        const char* id;
        const char* reason;
        const char* type;
        const char* name;
        double time;
        bool nullArgs;
        bool failReason;
    };
    const std::array kActionScenarios{
        ActionScenario{"unrelated", kOfxChangeUserEdited, kOfxTypeClip, "Source", 0.0, false, false},
        ActionScenario{"plugin_edit", kOfxChangePluginEdited, kOfxTypeParameter, "Exposure", 0.0, false, false},
        ActionScenario{"time", kOfxChangeTime, kOfxTypeParameter, "Exposure", 123.0, false, false},
        ActionScenario{"null_args", kOfxChangeUserEdited, kOfxTypeParameter, "Exposure", 0.0, true, false},
        ActionScenario{"reason", "unknown-change-reason", kOfxTypeParameter, "Exposure", 0.0, false, false},
        ActionScenario{"name", kOfxChangeUserEdited, kOfxTypeParameter, "UnrelatedParameter", 0.0, false, false},
        ActionScenario{"status", kOfxChangeUserEdited, kOfxTypeParameter, "Exposure", 0.0, false, true}};
    struct ActionObservation {
        OfxStatus status;
        std::vector<InstanceCall> calls;
    };
    bool same_action(const ActionObservation& actual, const ActionObservation& expected) {
        return actual.status == expected.status && ofx_test::reference::calls(historical_instance_calls(actual.calls)) == ofx_test::reference::calls(expected.calls);
    }
    ActionObservation run_action(OfxPlugin* plugin, InstanceHost& host, OfxImageEffectHandle effect, const ActionScenario& scenario) {
        auto* args = scenario.nullArgs ? nullptr : host.change_args({scenario.reason, scenario.type, scenario.name}, scenario.time);
        host.clear_calls();
        if (scenario.failReason) {
            host.fail_next("get_string/OfxPropChangeReason", kOfxStatErrMemory);
        }
        const auto status = call(plugin, kOfxActionInstanceChanged, effect, args);
        return {status, host.calls()};
    }
    struct EditObservation {
        OfxStatus status;
        std::vector<InstanceCall> calls;
        std::vector<ofx_test::InstanceValue> value;
    };
    OfxStatus change(OfxPlugin* plugin, InstanceHost& host, OfxImageEffectHandle effect, const char* reason, const char* name);
    struct ControlFault {
        std::string operation;
        int injected;
        OfxStatus status;
        std::string scope;
        std::vector<InstanceCall> calls;
    };
    using PanelWrites = std::vector<std::pair<std::string, std::vector<ofx_test::InstanceValue>>>;
    PanelWrites panel_writes(const std::vector<InstanceCall>& calls) {
        PanelWrites writes;
        for (const auto& entry : calls) {
            if (entry.operation == "param_set" && !entry.values.empty()) {
                writes.emplace_back(entry.target, entry.values);
            }
        }
        return writes;
    }

    constexpr OfxTime kProbeTime = 17.25;
    OfxStatus probe_frame(OfxPlugin* plugin, InstanceHost& host, OfxImageEffectHandle effect) {
        auto* const args = host.action_args();
        host.set_property(args, kOfxPropTime, {kProbeTime});
        host.set_property(args, kOfxImageEffectPropRenderScale, {1.0, 1.0});
        host.set_property(args, kOfxImageEffectPropRenderWindow, {0, 0, 4, 3});
        host.set_property(args, kOfxImageEffectPropCudaEnabled, {1});
        host.set_property(args, kOfxImageEffectPropFieldToRender, {std::string(kOfxImageFieldNone)});
        for (const auto* clip : {"Source", "Output"}) {
            host.set_image_property(effect, clip, kOfxImagePropBounds, {0, 0, 4, 3});
            host.set_image_property(effect, clip, kOfxImagePropRegionOfDefinition, {0, 0, 4, 3});
            host.set_image_property(effect, clip, kOfxImagePropRowBytes, {16 * static_cast<int>(sizeof(float))});
        }
        // A successful host reading still terminates before device submission.
        host.set_effect_property(effect, kOfxImageEffectPropFrameRate, {});
        return call(plugin, kOfxImageEffectActionRender, effect, args);
    }

    bool accepted_host_status(OfxStatus status) {
        return status == kOfxStatOK || status == kOfxStatReplyYes ||
               status == kOfxStatReplyNo || status == kOfxStatReplyDefault;
    }

    struct ControlScenario {
        const char* id;
        const char* operation;
        const char* changed;
    };
    const std::array kControlScenarios{
        ControlScenario{"get", "param_get/Exposure", "Exposure"},
        ControlScenario{"set", "param_set/CameraFilmFormatMm", "CameraFilmFormatPreset"},
        ControlScenario{"get_boolean", "param_get/CameraAutoExposure", "Exposure"},
        ControlScenario{"get_choice", "param_get/CameraMeteringMethod", "Exposure"},
        ControlScenario{"get_integer", "param_get/HalationBounceCount", "Exposure"},
        ControlScenario{"get_pair", "param_get/ScannerUnsharpMask", "Exposure"},
        ControlScenario{"get_triplet", "param_get/GrainParticleScale", "Exposure"},
        ControlScenario{"get_string", "param_get/FilmProfileKey", "Exposure"},
        ControlScenario{"set_boolean", "param_set/CouplersGammaUseStock", "CouplersGammaSameLayerRgb"},
        ControlScenario{"set_integer", "param_set/CameraFilmFormatPreset", "CameraFilmFormatMm"},
        ControlScenario{"set_pair", "param_set/GrainMicroStructure", "GrainResetAdvanced"},
        ControlScenario{"set_triplet", "param_set/GrainParticleScale", "GrainParticleScaleMaster"},
        ControlScenario{"set_string", "param_set/ScanRoute", "FilmProfileKey"},
        ControlScenario{"property_enabled", "set_int/OfxParamPropEnabled", "Exposure"},
        ControlScenario{"property_secret", "set_int/OfxParamPropSecret", "Exposure"},
        ControlScenario{"hint_set", "set_string/OfxParamPropHint", "Exposure"}};
    void control_faults(OfxPlugin* plugin, InstanceHost& host, const std::vector<ControlFault>& archive) {
        std::size_t caseIndex = 0;
        for (const auto& scenario : kControlScenarios) {
            auto* effect = host.create_effect();
            require(call(plugin, kOfxActionCreateInstance, effect) == kOfxStatOK, "control fault create");
            host.set_value(effect, "GrainActive", {1});
            host.set_value(effect, "CameraAutoExposure", {1});
            const std::string_view operation(scenario.operation);
            const auto slash = operation.find('/');
            const auto target = operation.substr(slash + 1);
            const bool read = operation.starts_with("param_get/");
            if (target == kIntegerControl) {
                host.set_value(effect, "HalationActive", {1});
                host.set_value(effect, target, {4});
            }
            const auto callName = read ? std::string("param_get_time/") + std::string(target) : std::string(operation);
            for (int status = kOfxStatOK; status <= kOfxStatReplyDefault; ++status) {
                require(archive.at(caseIndex++).injected == status, "historical status case order");
                if (std::string_view(scenario.changed) == "CameraFilmFormatPreset") {
                    host.set_value(effect, scenario.changed, {1});
                }
                if (target == "ScanRoute") {
                    host.set_value(effect, "ScanRoute", {std::string("PositiveDirectScan")});
                }
                host.clear_calls();
                host.fail_next(callName, status);
                const auto result = read ? probe_frame(plugin, host, effect)
                                         : change(plugin, host, effect, kOfxChangeUserEdited, scenario.changed);
                const auto fault = std::ranges::find_if(host.calls(), [&](const auto& c) {
                    return c.operation == (read ? "param_get_time" : operation.substr(0, slash)) &&
                           (c.property == target || c.target == target) && c.status == status;
                });
                require(fault != host.calls().end(), std::string("control fault reached ") + callName);
                if (read) {
                    require(result == (accepted_host_status(status) ? kOfxStatErrBadIndex : status),
                            "typed read status and native submission cutoff");
                    const auto reads = host.parameter_reads();
                    require(!reads.empty() && std::ranges::all_of(reads, [](const auto& sample) {
                        return sample.time == kProbeTime;
                    }),
                            "only time-specific reads on an acquired frame");
                    if (!accepted_host_status(status)) {
                        require(reads.back().name == target && reads.back().status == status,
                                "first getter failure ends the reading");
                    }
                    require(host.calls()[host.calls().size() - 2].target.starts_with("Output.image.") &&
                                host.calls().back().target.starts_with("Source.image."),
                            "failed reading releases Output before Source");
                } else {
                    const bool optionalHint = scenario.id == std::string_view("hint_set");
                    int expected = status;
                    if (accepted_host_status(status) || optionalHint) {
                        expected = kOfxStatReplyDefault;
                    } else if (operation.starts_with("set_int/")) {
                        if (status == kOfxStatErrUnknown || status == kOfxStatErrUnsupported) {
                            expected = kOfxStatErrMissingHostFeature;
                        } else if (status == kOfxStatErrValue) {
                            expected = kOfxStatFailed;
                        }
                    }
                    require(result == expected,
                            "panel setter status at " + callName + " for " + std::to_string(status) + " returned " + std::to_string(result));
                    if (!accepted_host_status(status) && !optionalHint) {
                        require(std::next(fault) == host.calls().end(), "failed panel setter ends the edit");
                    }
                }
            }
            require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "control fault destroy");
        }
        require(caseIndex == archive.size(), "historical fault cases all exercised");
    }

    struct TypedScenario {
        const char* id;
        const char* operation;
        const char* target;
        const char* changed;
        bool fail;
    };
    const std::array kTypedScenarios{
        TypedScenario{"get_scalar", "param_get", "Exposure", "Exposure", false},
        TypedScenario{"get_integer", "param_get", "HalationBounceCount", "Exposure", false},
        TypedScenario{"get_boolean", "param_get", "CameraAutoExposure", "Exposure", false},
        TypedScenario{"get_choice", "param_get", "CameraMeteringMethod", "Exposure", false},
        TypedScenario{"get_pair", "param_get", "ScannerUnsharpMask", "Exposure", false},
        TypedScenario{"get_triplet", "param_get", "GrainParticleScale", "Exposure", false},
        TypedScenario{"get_string_copy", "param_get", "FilmProfileKey", "Exposure", false},
        TypedScenario{"set_scalar", "param_set", "CameraFilmFormatMm", "CameraFilmFormatPreset", false},
        TypedScenario{"set_integer", "param_set", "CameraFilmFormatPreset", "CameraFilmFormatMm", false},
        TypedScenario{"set_boolean", "param_set", "CouplersGammaUseStock", "CouplersGammaSameLayerRgb", false},
        TypedScenario{"set_pair", "param_set", "GrainMicroStructure", "GrainResetAdvanced", false},
        TypedScenario{"set_triplet", "param_set", "GrainParticleScale", "GrainParticleScaleMaster", false},
        TypedScenario{"set_string_copy", "param_set", "ScanRoute", "FilmProfileKey", false},
        TypedScenario{"fail", "param_get", "Exposure", "Exposure", true}};
    void typed_controls(OfxPlugin* plugin, InstanceHost& host, const std::vector<ControlFault>& archive) {
        require(archive.size() == kTypedScenarios.size(), "historical typed callback membership");
        auto* effect = host.create_effect();
        require(call(plugin, kOfxActionCreateInstance, effect) == kOfxStatOK, "typed consumer create");
        for (const auto& scenario : kTypedScenarios) {
            const bool read = std::string_view(scenario.operation) == "param_get";
            const std::string_view target = scenario.target;
            if (target == kIntegerControl) {
                host.set_value(effect, "HalationActive", {1});
                host.set_value(effect, target, {4});
            }
            if (std::string_view(scenario.changed) == "CameraFilmFormatPreset") {
                host.set_value(effect, scenario.changed, {1});
            }
            if (target == "ScanRoute") {
                host.set_value(effect, "ScanRoute", {std::string("PositivePrintScan")});
            }
            host.clear_calls();
            if (scenario.fail) {
                host.fail_next("param_get_time/Exposure", kOfxStatErrMemory);
            }
            const auto result = read ? probe_frame(plugin, host, effect)
                                     : change(plugin, host, effect, kOfxChangeUserEdited, scenario.changed);
            auto expected = read ? kOfxStatErrBadIndex : kOfxStatReplyDefault;
            if (scenario.fail) {
                expected = kOfxStatErrMemory;
            }
            require(result == expected, "typed callback result");
            const auto definitions = std::span(ofx_test::kInstanceParameters);
            const auto definition = std::ranges::find(definitions, target, &ofx_test::InstanceParamDefinition::name);
            require(definition != definitions.end(), "typed census lookup");
            if (read) {
                const auto samples = host.parameter_reads();
                const auto sample = std::ranges::find(samples, target, &ofx_test::InstanceParameterRead::name);
                require(sample != samples.end() && sample->kind == definition->kind &&
                            sample->time == kProbeTime && sample->values == host.value(effect, target) &&
                            sample->status == (scenario.fail ? kOfxStatErrMemory : kOfxStatOK),
                        "production timed getter returns its typed host value");
            } else {
                const auto writes = panel_writes(host.calls());
                const auto write = std::ranges::find_if(writes, [&](const auto& entry) {
                    return entry.first == target;
                });
                require(write != writes.end() && write->second == host.value(effect, target),
                        "production setter stores its typed value");
            }
        }
        require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "typed consumer destroy");
    }

    void panel_notice_rules(OfxPlugin* plugin, InstanceHost& host) {
        using Values = std::vector<ofx_test::InstanceValue>;
        auto* effect = host.create_effect();
        require(call(plugin, kOfxActionCreateInstance, effect) == kOfxStatOK, "create panel notice instance");
        require(panel_writes(host.calls()).empty(), "creation does not write control values");

        for (const auto* reason : {kOfxChangePluginEdited, kOfxChangeTime}) {
            for (const auto& test : edit_scenarios()) {
                if (std::string_view(test.name) == "FilmProfileKey" || std::string_view(test.name) == "CouplersGammaUseStock") {
                    continue;
                }
                if (!test.authored.empty()) {
                    host.set_value(effect, test.name, test.authored);
                }
                host.clear_calls();
                require(change(plugin, host, effect, reason, test.name) == kOfxStatReplyDefault && panel_writes(host.calls()).empty(),
                        std::string(test.name) + " writes only on a user notice");
            }
        }
        for (const auto* name : {"GrainParticleScale", "GrainParticleScaleLayers", "GrainDensityMin", "GrainUniformity", "GrainBlurDyeCloudsUm", "GrainSizeMixWeight", "GrainMicroStructure"}) {
            host.clear_calls();
            require(change(plugin, host, effect, kOfxChangeUserEdited, name) == kOfxStatReplyDefault && panel_writes(host.calls()).empty(),
                    std::string(name) + " does not write a linked destination when edited directly");
        }
        const PanelWrites textureWrites{{"GrainSizeMixWeight", {0.072}}, {"GrainMicroStructure", {50.0, 140.0}}};
        host.set_value(effect, "GrainTexture", {0.0});
        for (const auto* reason : {kOfxChangePluginEdited, kOfxChangeTime, kOfxChangeUserEdited}) {
            host.set_value(effect, "GrainSizeMixWeight", {0.25});
            host.set_value(effect, "GrainMicroStructure", {42.0, 159.0});
            host.clear_calls();
            const bool user = std::string_view(reason) == kOfxChangeUserEdited;
            require(change(plugin, host, effect, reason, "GrainTexture") == kOfxStatReplyDefault &&
                        panel_writes(host.calls()) == (user ? textureWrites : PanelWrites{}),
                    "the texture link writes its exact destinations only on a user notice");
            require(host.value(effect, "GrainSizeMixWeight") == (user ? textureWrites[0].second : Values{0.25}) &&
                        host.value(effect, "GrainMicroStructure") == (user ? textureWrites[1].second : Values{42.0, 159.0}),
                    "the texture link leaves exactly the predicted values in storage");
        }
        host.set_value(effect, "CameraFilmFormatMm", {44.0});
        host.set_value(effect, "CameraFilmFormatPreset", {0});
        host.clear_calls();
        require(change(plugin, host, effect, kOfxChangeUserEdited, "CameraFilmFormatPreset") == kOfxStatReplyDefault &&
                    panel_writes(host.calls()).empty() && host.value(effect, "CameraFilmFormatMm") == Values{44.0},
                "the Custom format leaves the stored millimetres alone");

        constexpr auto stock = "CouplersGammaUseStock";
        constexpr auto same = "CouplersGammaSameLayerRgb";
        constexpr auto red = "CouplersGammaInterlayerRToGb";
        constexpr auto green = "CouplersGammaInterlayerGToRb";
        constexpr auto blue = "CouplersGammaInterlayerBToRg";
        const Values first{static_cast<double>(0.2786F), static_cast<double>(0.1257F), static_cast<double>(0.3480F)};
        const Values second{static_cast<double>(0.1448F), static_cast<double>(0.2003F)};
        const Values later{0.6, 0.7};
        const PanelWrites twoAttempts{{same, first}, {red, second}};
        host.set_value(effect, "FilmProfileKey", {std::string("fujifilm_provia_100f")});
        host.set_value(effect, "ScanRoute", {std::string("PositivePrintScan")});
        host.set_value(effect, stock, {1});
        for (const bool store : {false, true}) {
            host.set_value(effect, same, {0.1, 0.2, 0.3});
            for (const auto* name : {red, green, blue}) {
                host.set_value(effect, name, later);
            }
            host.clear_calls();
            if (store) {
                host.store_then_fail_next(std::string("param_set/") + red, kOfxStatErrMemory);
            } else {
                host.fail_next(std::string("param_set/") + red, kOfxStatErrMemory);
            }
            require(change(plugin, host, effect, kOfxChangePluginEdited, stock) == kOfxStatErrMemory &&
                        panel_writes(host.calls()) == twoAttempts && host.calls().back().status == kOfxStatErrMemory,
                    "a refused stock setter ends the edit at the predicted attempt");
            require(host.value(effect, same) == first && host.value(effect, red) == (store ? second : later) &&
                        host.value(effect, green) == later && host.value(effect, blue) == later,
                    "the stock fields retain exactly the assignments that reached storage");
        }
        const PanelWrites allStrengths{
            {same, first},
            {red, second},
            {green, {static_cast<double>(0.0516F), static_cast<double>(0.1250F)}},
            {blue, {static_cast<double>(0.0518F), static_cast<double>(0.3089F)}},
        };
        for (const auto* reason : {kOfxChangeUserEdited, kOfxChangePluginEdited}) {
            host.clear_calls();
            require(change(plugin, host, effect, reason, stock) == kOfxStatReplyDefault && panel_writes(host.calls()) == allStrengths,
                    "repeating Use stock on writes all four strength controls once");
        }
        host.set_value(effect, stock, {0});
        for (const auto* reason : {kOfxChangeUserEdited, kOfxChangePluginEdited, kOfxChangeTime}) {
            host.clear_calls();
            require(change(plugin, host, effect, reason, stock) == kOfxStatReplyDefault && panel_writes(host.calls()).empty(),
                    "Use stock off preserves custom strengths");
        }
        const PanelWrites switchOff{{stock, {0}}};
        for (const auto* name : {same, red, green, blue}) {
            for (const auto* reason : {kOfxChangePluginEdited, kOfxChangeTime, kOfxChangeUserEdited}) {
                host.set_value(effect, stock, {1});
                host.clear_calls();
                const bool user = std::string_view(reason) == kOfxChangeUserEdited;
                require(change(plugin, host, effect, reason, name) == kOfxStatReplyDefault &&
                            panel_writes(host.calls()) == (user ? switchOff : PanelWrites{}) && host.value(effect, stock) == Values{user ? 0 : 1},
                        std::string(name) + " turns stock off only on a user notice");
            }
        }
        host.set_value(effect, "CameraFilmFormatPreset", {2});
        host.clear_calls();
        host.fail_next("set_int/OfxParamPropEnabled", kOfxStatErrMemory);
        const PanelWrites format{{"CameraFilmFormatMm", {36.0}}};
        require(change(plugin, host, effect, kOfxChangeUserEdited, "CameraFilmFormatPreset") == kOfxStatErrMemory &&
                    panel_writes(host.calls()) == format && host.value(effect, "CameraFilmFormatMm") == Values{36.0} &&
                    host.calls().back().property == kOfxParamPropEnabled && host.calls().back().status == kOfxStatErrMemory,
                "a late UI failure retains the permitted format assignment and ends the edit");
        require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "destroy panel notice instance");
    }

    struct ContextScenario {
        const char* id;
        const char* context;
    };
    const std::array kContextScenarios{
        ContextScenario{"context_filter", kOfxImageEffectContextFilter},
        ContextScenario{"context_generator", kOfxImageEffectContextGenerator},
        ContextScenario{"context_transition", kOfxImageEffectContextTransition},
        ContextScenario{"context_paint", kOfxImageEffectContextPaint},
        ContextScenario{"context_general", kOfxImageEffectContextGeneral},
        ContextScenario{"context_retimer", kOfxImageEffectContextRetimer},
        ContextScenario{"context_unknown", "unknown-context"}};
    struct ContextObservation {
        OfxStatus status;
        std::string scope;
        std::vector<InstanceCall> calls;
    };
    std::vector<ContextObservation> context_cases(OfxPlugin* plugin, InstanceHost& host, const std::vector<ContextObservation>* expected = nullptr) {
        std::vector<ContextObservation> observations;
        for (const auto& scenario : kContextScenarios) {
            ([&] {
                auto* effect = host.create_effect();
                host.set_effect_context(effect, scenario.context);
                host.clear_calls();
                const auto status = call(plugin, kOfxActionCreateInstance, effect);
                ContextObservation actual{status, host.effect_scope(effect), host.calls()};
                const bool unknown = std::string_view(scenario.id) == "context_unknown";
                require(status == (unknown ? kOfxStatFailed : kOfxStatOK), "context create status");
                if (expected) {
                    const auto& ref = expected->at(observations.size());
                    const auto trace = unknown ? ref.calls : expected_constructor(ref.calls);
                    require(actual.status == ref.status && complete_create_matches(actual.calls, actual.scope, trace),
                            "context full continuation");
                }
                if (unknown) {
                    require(host.instance_data(effect) == nullptr && actual.calls.size() == 2 && actual.calls.back().operation == "get_string" && actual.calls.back().property == kOfxImageEffectPropContext, "unknown context stop");
                } else {
                    require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "context destroy");
                }
                observations.push_back(std::move(actual));
            })();
        }
        if (expected) {
            ([&] {
                auto* effect = host.create_effect();
                host.null_next("get_string/OfxImageEffectPropContext");
                host.clear_calls();
                require(call(plugin, kOfxActionCreateInstance, effect) == kOfxStatErrBadHandle && host.instance_data(effect) == nullptr, "null context status");
                require(host.calls().size() == 2 && host.calls().back().operation == "get_string" && host.calls().back().property == kOfxImageEffectPropContext, "null context stop");
            })();
        }
        return observations;
    }
    struct AcquisitionScenario {
        const char* id{};
        const char* operation{};
        bool property = false;
        bool nullRejected = true;
    };
    const std::array kAcquisitionScenarios{
        AcquisitionScenario{"initial_effect", "effect_properties"},
        AcquisitionScenario{"initial_context", "get_string/OfxImageEffectPropContext", true},
        AcquisitionScenario{"existing_owner", "get_pointer/OfxPropInstanceData", true, false},
        AcquisitionScenario{"param_set", "param_set"},
        AcquisitionScenario{"param_set_properties", "param_set_properties"},
        AcquisitionScenario{"source_clip", "clip_handle/Source"},
        AcquisitionScenario{"output_clip", "clip_handle/Output"},
        AcquisitionScenario{"exposure_handle", "param_handle/Exposure"},
        AcquisitionScenario{"preflash_y_handle", "param_handle/PrintPreflashY"},
        AcquisitionScenario{"preflash_m_handle", "param_handle/PrintPreflashM"},
        AcquisitionScenario{"preflash_c_handle", "param_handle/PrintPreflashC"},
        AcquisitionScenario{"print_shadow_compression_handle", "param_handle/PrintShadowCompression"},
        AcquisitionScenario{"print_highlight_compression_handle", "param_handle/PrintHighlightCompression"},
        AcquisitionScenario{"exposure_type", "get_string/OfxParamPropType", true},
        AcquisitionScenario{"exposure_properties", "param_properties/Exposure"}};
    std::size_t acquisition_index(const std::vector<InstanceCall>& calls, const AcquisitionScenario& scenario) {
        const std::string_view operation = scenario.operation;
        const auto slash = operation.find('/');
        const auto target = slash == std::string_view::npos ? std::string_view{} : operation.substr(slash + 1);
        for (std::size_t i = 0; i < calls.size(); ++i) {
            if (calls[i].operation == operation.substr(0, slash) &&
                (target.empty() || calls[i].property == target || calls[i].target == target)) {
                return i;
            }
        }
        throw std::runtime_error("missing acquisition in native constructor");
    }
    void acquisition_diagnostic(const AcquisitionScenario& scenario, int injected, OfxStatus result, const std::vector<InstanceCall>& actual, const std::vector<InstanceCall>& expected) {
        using ofx_test::reference::calls;
        const auto actualTrace = calls(actual);
        const auto expectedTrace = calls(expected);
        std::size_t i = 0;
        while (i < actual.size() && i < expected.size() && actualTrace[i] == expectedTrace[i]) {
            ++i;
        }
        std::fprintf(stderr, "acquisition %s operation=%s injected=%d result=%d first_difference=%zu actual_count=%zu expected_count=%zu\n", scenario.id, scenario.operation, injected, result, i, actual.size(), expected.size());
        const auto print = [](const char* side, const InstanceCall& c) {
            std::fprintf(stderr, "%s operation=%s target=%s property=%s index=%d status=%d scope=%s values=%zu\n", side, c.operation.c_str(), c.target.c_str(), c.property.c_str(), c.index, c.status, c.scope.c_str(), c.values.size());
        };
        if (i < actual.size()) {
            print("actual", actual[i]);
        }
        if (i < expected.size()) {
            print("expected", expected[i]);
        }
    }
    void acquisition_cases(OfxPlugin* plugin, InstanceHost& host, const std::vector<InstanceCall>& native) {
        const auto expected = expected_constructor(native);
        const auto& archivedScope = expected.front().target;
        for (const auto& scenario : kAcquisitionScenarios) {
            for (int status = kOfxStatOK; status <= kOfxStatReplyDefault; ++status) {
                auto* effect = host.create_effect();
                const auto scope = host.effect_scope(effect);
                host.clear_calls();
                host.fail_next(scenario.operation, status);
                const auto result = call(plugin, kOfxActionCreateInstance, effect);
                const bool accepted = status == kOfxStatOK || status == kOfxStatReplyYes || status == kOfxStatReplyNo || status == kOfxStatReplyDefault;
                if (accepted) {
                    auto full = expected;
                    full[acquisition_index(full, scenario)].status = status;
                    const auto& actual = host.calls();
                    const bool equal = result == kOfxStatOK && complete_create_matches(actual, scope, full);
                    if (!equal) {
                        acquisition_diagnostic(scenario, status, result, normalize_effect_calls(actual, scope, archivedScope), full);
                    }
                    require(equal, "accepted acquisition full continuation");
                    if (scenario.operation == std::string_view("effect_properties") && status == kOfxStatOK) {
                        check_constructor_rejections(actual, scope, full);
                    }
                    require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "accepted acquisition destroy");
                } else {
                    auto stopped = expected;
                    const auto index = acquisition_index(stopped, scenario);
                    stopped[index].status = status;
                    stopped.resize(index + 1);
                    const auto actual = normalize_effect_calls(host.calls(), scope, archivedScope);
                    auto expectedStatus = status;
                    if (scenario.property) {
                        if (status == kOfxStatErrUnknown || status == kOfxStatErrUnsupported) {
                            expectedStatus = kOfxStatErrMissingHostFeature;
                        } else if (status == kOfxStatErrValue) {
                            expectedStatus = kOfxStatFailed;
                        }
                    }
                    const bool equal = result == expectedStatus && host.instance_data(effect) == nullptr && actual == stopped;
                    if (!equal) {
                        acquisition_diagnostic(scenario, status, result, actual, stopped);
                    }
                    require(equal, "failed acquisition exact prefix");
                }
            }
        }
        for (const auto& scenario : kAcquisitionScenarios) {
            if (!scenario.nullRejected) {
                continue; // Empty instance data is the ordinary constructor input.
            }
            auto* effect = host.create_effect();
            const auto scope = host.effect_scope(effect);
            host.clear_calls();
            host.null_next(scenario.operation);
            const auto status = call(plugin, kOfxActionCreateInstance, effect);
            const auto actual = normalize_effect_calls(host.calls(), scope, archivedScope);
            auto stopped = expected;
            stopped.resize(acquisition_index(stopped, scenario) + 1);
            const bool equal = status == kOfxStatErrBadHandle && host.instance_data(effect) == nullptr && actual == stopped;
            if (!equal) {
                acquisition_diagnostic(scenario, -1, status, actual, stopped);
            }
            require(equal, "null acquisition exact prefix");
        }
        std::puts("PASS 13 acquisition sites with all 15 statuses and 12 null-output prefixes");
        std::puts("PASS accepted acquisition rejects missing/reordered UI calls and misplaced publication");
    }
    struct Reference {
        std::vector<HandleFault> faults;
        std::vector<ControlFault> controls;
        std::vector<ControlFault> typed;
        std::vector<ContextObservation> contexts;
        std::vector<EditObservation> edits;
        std::vector<ActionObservation> actions;
        std::vector<ActionObservation> nestedChanges;
        std::vector<InstanceCall> create, ordinaryCreate, begin, change, end, edit, reentry, destroy;
        std::vector<ofx_test::InstanceValue> editedValue;
        OfxStatus beginStatus{}, changeStatus{}, endStatus{}, editStatus{}, reentryStatus{};
    };
    using ofx_test::reference::Json;
    template <class T, class F>
    Json encode_list(const std::vector<T>& items, F f) {
        auto out = Json::array();
        for (const auto& item : items) {
            out.push_back(f(item));
        }
        return out;
    }
    Json encode(const Reference& r) {
        using namespace ofx_test::reference;
        auto faults = encode_list(r.faults, [](const auto& x) {
            return Json::array({x.name, x.injected, x.status, x.params, calls(x.calls)});
        });
        auto controls = [](const auto& items) {
            return encode_list(items, [](const auto& x) {
                return Json::array({x.operation, x.injected, x.status, x.scope, calls(x.calls)});
            });
        };
        auto contexts = encode_list(r.contexts, [](const auto& x) {
            return Json::array({x.status, x.scope, calls(x.calls)});
        });
        auto edits = encode_list(r.edits, [](const auto& x) {
            return Json::array({x.status, calls(x.calls), values(x.value)});
        });
        auto actions = [](const auto& items) {
            return encode_list(items, [](const auto& x) {
                return Json::array({x.status, calls(x.calls)});
            });
        };
        return Json::array({faults, controls(r.controls), controls(r.typed), contexts, edits, actions(r.actions), actions(r.nestedChanges), calls(r.create), calls(r.ordinaryCreate), calls(r.begin), calls(r.change), calls(r.end), calls(r.edit), calls(r.reentry), calls(r.destroy), values(r.editedValue), r.beginStatus, r.changeStatus, r.endStatus, r.editStatus, r.reentryStatus});
    }
    Reference decode(const Json& record) {
        using namespace ofx_test::reference;
        if (!record.is_array() || record.size() != 21) {
            throw std::runtime_error("instance reference shape");
        }
        for (std::size_t i = 0; i < 7; ++i) {
            if (!record[i].is_array()) {
                throw std::runtime_error("instance reference collection");
            }
        }
        auto shape = [](const Json& x, std::size_t n) {
            if (!x.is_array() || x.size() != n) {
                throw std::runtime_error("instance reference row");
            }
        };
        Reference r;
        for (const auto& x : record[0]) {
            shape(x, 5);
            r.faults.push_back({x[0].get<std::string>(), x[1].get<int>(), x[2].get<int>(), x[3].get<std::vector<std::string>>(), instance_calls(x[4])});
        }
        auto controls = [&](const Json& rows, auto& out) {
            for (const auto& x : rows) {
                shape(x, 5);
                out.push_back({x[0].get<std::string>(), x[1].get<int>(), x[2].get<int>(), x[3].get<std::string>(), instance_calls(x[4])});
            }
        };
        controls(record[1], r.controls);
        controls(record[2], r.typed);
        for (const auto& x : record[3]) {
            shape(x, 3);
            r.contexts.push_back({x[0].get<int>(), x[1].get<std::string>(), instance_calls(x[2])});
        }
        for (const auto& x : record[4]) {
            shape(x, 3);
            r.edits.push_back({x[0].get<int>(), instance_calls(x[1]), instance_values(x[2])});
        }
        auto actions = [&](const Json& rows, auto& out) {
            for (const auto& x : rows) {
                shape(x, 2);
                out.push_back({x[0].get<int>(), instance_calls(x[1])});
            }
        };
        actions(record[5], r.actions);
        actions(record[6], r.nestedChanges);
        r.create = instance_calls(record[7]);
        r.ordinaryCreate = instance_calls(record[8]);
        r.begin = instance_calls(record[9]);
        r.change = instance_calls(record[10]);
        r.end = instance_calls(record[11]);
        r.edit = instance_calls(record[12]);
        r.reentry = instance_calls(record[13]);
        r.destroy = instance_calls(record[14]);
        r.editedValue = instance_values(record[15]);
        r.beginStatus = record[16].get<int>();
        r.changeStatus = record[17].get<int>();
        r.endStatus = record[18].get<int>();
        r.editStatus = record[19].get<int>();
        r.reentryStatus = record[20].get<int>();
        if (r.faults.size() != 113 || r.controls.size() != kControlScenarios.size() * 15 || r.contexts.size() != kContextScenarios.size() || r.actions.size() != kActionScenarios.size() || r.nestedChanges.size() != 2 || encode(r) != record) {
            throw std::runtime_error("instance reference membership");
        }
        const auto retireGridCalls = [](auto& calls) {
            return std::erase_if(calls, [](const auto& call) {
                return (call.operation == "param_handle" && call.property == kArchivedScannerGrid) ||
                       call.target == kArchivedScannerGrid || call.target == "ScannerLutResolution.presentation";
            });
        };
        require(retireGridCalls(r.create) == 3 && retireGridCalls(r.ordinaryCreate) == 3,
                "archived scanner grid constructor boundaries");
        for (auto& fault : r.faults) {
            std::erase(fault.params, kArchivedScannerGrid);
            retireGridCalls(fault.calls);
            project_archived_creation_reads(fault.calls);
        }
        project_archived_creation_reads(r.create);
        project_archived_creation_reads(r.ordinaryCreate);
        for (auto* calls : {&r.begin, &r.change, &r.end, &r.edit, &r.reentry, &r.destroy}) {
            retireGridCalls(*calls);
            project_archived_control_reads(*calls);
        }
        for (auto* group : {&r.controls, &r.typed}) {
            for (auto& observation : *group) {
                retireGridCalls(observation.calls);
                project_archived_control_reads(observation.calls);
            }
        }
        for (auto& context : r.contexts) {
            retireGridCalls(context.calls);
            project_archived_creation_reads(context.calls);
        }
        for (auto& edit : r.edits) {
            retireGridCalls(edit.calls);
            project_archived_control_reads(edit.calls);
        }
        for (auto* group : {&r.actions, &r.nestedChanges}) {
            for (auto& observation : *group) {
                retireGridCalls(observation.calls);
                project_archived_control_reads(observation.calls);
            }
        }
        return r;
    }
    void reference_record_case(const Reference& r) {
        {
            require(constructor_census(r.create, true), "reference constructor census");
        }
        {
            require(handles(r.create, "clip_handle") == std::vector<std::string>{"Source", "Output"}, "reference clip order");
        }
        auto missing = r.create;
        const auto first = std::find_if(missing.begin(), missing.end(), [](const auto& c) {
            return c.operation == "param_handle";
        });
        require(first != missing.end(), "constructor missing-control boundary");
        missing.erase(first);
        {
            require(!constructor_census(missing, true), "missing parameter negative control");
        }
        auto extra = r.create;
        extra.push_back({"param_handle", {}, "extra", 0, {}, {}});
        {
            require(!constructor_census(extra, true), "extra parameter negative control");
        }
        {
            std::vector<std::string> properties;
            for (const auto& c : r.change) {
                if (c.target == "change") {
                    properties.push_back(c.property);
                }
            }
            require(properties == std::vector<std::string>{kOfxPropChangeReason, kOfxPropTime, kOfxImageEffectPropRenderScale, kOfxImageEffectPropRenderScale, kOfxPropType, kOfxPropName}, "reference action property order");
        }
        {
            auto shortened = r.change;
            require(shortened.size() > 1, "change trace boundary");
            shortened.pop_back();
            require(same_action({r.changeStatus, r.change}, {r.changeStatus, r.change}) && !same_action({r.changeStatus, shortened}, {r.changeStatus, r.change}), "premature success negative control");
        }
        {
            auto extended = r.change;
            extended.push_back(r.change.back());
            require(!same_action({r.changeStatus, extended}, {r.changeStatus, r.change}), "late stop negative control");
        }
        {
            require(r.faults.size() == 113 && std::all_of(r.faults.begin() + 105, r.faults.end(), [](const auto& fault) {
                        return fault.injected == -1 && fault.status != kOfxStatOK;
                    }),
                    "reference type failures");
        }
    }
    OfxStatus change(OfxPlugin* plugin, InstanceHost& host, OfxImageEffectHandle effect, const char* reason, const char* name) {
        return call(plugin, kOfxActionInstanceChanged, effect, host.change_args({reason, kOfxTypeParameter, name}));
    }
    void saved_control_getters(OfxPlugin* plugin, InstanceHost& host) {
        using ofx_test::InstanceValue;
        const std::array saved{
            std::pair{"ReferenceIlluminant", InstanceValue{2}},
            std::pair{"PrintShadowCompensationFactor", InstanceValue{0.5}},
            std::pair{"PrintShadowCompensationDensity", InstanceValue{1.5}},
            std::pair{"PrintShadowCompensationTransition", InstanceValue{0.75}},
        };
        auto* effect = host.create_effect();
        for (const auto& [name, value] : saved) {
            host.set_value(effect, name, {value});
        }
        const auto getters = [&] {
            std::vector<InstanceCall> reads;
            for (const auto& entry : host.calls()) {
                if (entry.operation == "param_get_time") {
                    reads.push_back(entry);
                }
            }
            return reads;
        };
        require(call(plugin, kOfxActionCreateInstance, effect) == kOfxStatOK, "create saved-control instance");
        const auto* owner = host.instance_data(effect);
        const auto capture = [&] {
            return probe_frame(plugin, host, effect);
        };
        require(capture() == kOfxStatErrBadIndex, "initialize saved controls");
        host.clear_calls();
        require(capture() == kOfxStatErrBadIndex, "load saved controls");
        const auto expected = getters();
        const auto requireOrder = [&](const auto& names) {
            require(std::ranges::search(expected, names, {}, &InstanceCall::target).begin() != expected.end(),
                    "saved capture getter order");
        };
        requireOrder(std::array{"SpectralUpsampling", "ReferenceIlluminant", "EnlargerIlluminant"});
        requireOrder(std::array{"PrintShadowCompensationFactor", "PrintShadowCompensationDensity", "PrintShadowCompensationTransition", "GlareActive"});
        for (const auto& [name, value] : saved) {
            const auto target = std::ranges::find_if(expected, [name](const auto& entry) {
                return entry.target == name;
            });
            require(target != expected.end() && target->values == std::vector<InstanceValue>{kProbeTime, value},
                    std::string("saved getter value: ") + name);
            host.clear_calls();
            host.fail_next(std::string("param_get_time/") + name, kOfxStatErrMemory);
            require(capture() == kOfxStatErrMemory && host.instance_data(effect) == owner,
                    std::string("saved getter status and instance preservation: ") + name);
            const auto actual = getters();
            require(actual.size() == static_cast<std::size_t>(target - expected.begin()) + 1 &&
                        std::equal(actual.begin(), actual.end() - 1, expected.begin()) &&
                        actual.back().target == name && actual.back().status == kOfxStatErrMemory,
                    std::string("first failing saved getter: ") + name);
            host.clear_calls();
            require(capture() == kOfxStatErrBadIndex && getters() == expected,
                    std::string("saved getter recovery: ") + name);
        }
        host.set_value(effect, "SpectralUpsampling", {-1});
        host.clear_calls();
        require(change(plugin, host, effect, kOfxChangeUserEdited, "SpectralUpsampling") == kOfxStatReplyDefault,
                "unknown reconstruction refreshes spectral widgets");
        const std::vector<std::pair<std::string, int>> expectedWidgets{
            {"InputCompression.presentation", 1},
            {"Hanatos2025AdaptationWindow.presentation", 0},
            {"Hanatos2025AdaptationSurface.presentation", 0},
        };
        std::vector<std::pair<std::string, int>> widgets;
        for (const auto& entry : host.calls()) {
            if (entry.operation == "set_int" && entry.property == kOfxParamPropEnabled &&
                std::ranges::find(expectedWidgets, entry.target, &std::pair<std::string, int>::first) != expectedWidgets.end()) {
                widgets.emplace_back(entry.target, std::get<int>(entry.values.at(0)));
            }
        }
        require(widgets == expectedWidgets, "unknown reconstruction enables compression and disables Hanatos widgets");
        std::puts("PASS unknown reconstruction keeps the spectral widget settings");
        require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "release recovered instance");
    }

    void preflash_change_getters(OfxPlugin* plugin, InstanceHost& host) {
        auto* effect = host.create_effect();
        require(call(plugin, kOfxActionCreateInstance, effect) == kOfxStatOK, "create preflash change effect");
        for (const double amount : {0.0, 0.05}) {
            host.set_value(effect, "PrintPreflash", {amount});
            host.clear_calls();
            require(change(plugin, host, effect, kOfxChangeUserEdited, "PrintPreflash") == kOfxStatReplyDefault,
                    "preflash edit leaves frame reads to render");
            require(std::ranges::none_of(host.calls(), [](const auto& entry) {
                        return entry.operation == "param_get_time" || (entry.operation == "param_get" &&
                                                                       (entry.target.starts_with("PrintPreflash") || entry.target.starts_with("Enlarger")));
                    }) &&
                        panel_writes(host.calls()).empty(),
                    "preflash edit has no capture or value writes");
        }
        require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "destroy preflash change effect");
    }

    void exposure_availability(OfxPlugin* plugin, InstanceHost& host) {
        using Values = std::vector<ofx_test::InstanceValue>;
        using Widget = std::pair<std::string_view, int>;
        auto* effect = host.create_effect();
        host.set_value(effect, "FilmProfileKey", {std::string("kodak_portra_800_push1")});
        host.set_value(effect, "ScanRoute", {std::string("NegativeDirectScan")});
        host.set_value(effect, "CameraAutoExposure", {0});
        host.set_value(effect, "CouplersGammaUseStock", {0});
        host.set_value(effect, "NegativePush", {1.5});
        host.set_value(effect, "LinkCameraExposureToPush", {1});
        host.set_value(effect, "PrintExposure", {0.8});
        host.set_value(effect, "PrintExposureCompensation", {0});
        const auto availability = [&] {
            std::vector<Widget> values;
            for (const auto& entry : host.calls()) {
                if (entry.operation != "set_int" || entry.property != kOfxParamPropEnabled) {
                    continue;
                }
                for (const auto name : kExposureWidgets) {
                    if (entry.target == std::string(name) + ".presentation") {
                        require(entry.status == kOfxStatOK, "availability setter status");
                        values.emplace_back(name, std::get<int>(entry.values.at(0)));
                    }
                }
            }
            return values;
        };
        const auto notify = [&](const char* name, OfxStatus status = kOfxStatReplyDefault) {
            host.clear_calls();
            require(change(plugin, host, effect, kOfxChangeUserEdited, name) == status, "exposure panel notice");
            require(panel_writes(host.calls()).empty(), "exposure availability makes no value writes");
        };
        host.clear_calls();
        require(call(plugin, kOfxActionCreateInstance, effect) == kOfxStatOK, "create saved exposure grade");
        require(availability() == std::vector<Widget>{{"NegativePush", 0}, {"LinkCameraExposureToPush", 0}, {"PrintExposureCompensation", 0}, {"PrintExposure", 0}, {"CameraMeteringMethod", 0}},
                "reopen availability follows saved stock, route and Auto");

        host.set_value(effect, "ClipOutput", {0});
        for (const int encode : {0, 1, 0}) {
            host.set_value(effect, "OutputCctfEncoding", {encode});
            notify("OutputCctfEncoding");
            const auto& last = host.calls().back();
            require(last.operation == "set_int" && last.property == kOfxParamPropEnabled &&
                        last.target == "ClipOutput.presentation" && last.values == std::vector<ofx_test::InstanceValue>{1 - encode},
                    "clip availability follows output CCTF without changing the grade");
        }
        host.set_value(effect, "InputColorSpace", {9});
        notify("InputColorSpace");
        host.set_value(effect, "OutputColorSpace", {9});
        notify("OutputColorSpace");

        host.set_value(effect, "CameraAutoExposure", {1});
        host.reenter_next("param_get/CameraAutoExposure", [&] {
            host.fail_next("set_int/OfxParamPropEnabled", kOfxStatErrMemory);
        });
        notify("CameraAutoExposure", kOfxStatErrMemory);
        require(!host.calls().empty() && host.calls().back().target == "CameraMeteringMethod.presentation",
                "failed metering presentation terminates the callback");
        bool reentered = false;
        host.reenter_next("param_get/CameraAutoExposure", [&] {
            require(change(plugin, host, effect, kOfxChangePluginEdited, "Exposure") == kOfxStatReplyDefault,
                    "metering getter permits a reentrant notice");
            reentered = true;
        });
        notify("CameraAutoExposure");
        require(reentered && availability() == std::vector<Widget>{{"CameraMeteringMethod", 1}},
                "metering follows Auto and recovers after failure");

        host.set_value(effect, "FilmProfileKey", {std::string("kodak_portra_800")});
        notify("FilmProfileKey");
        require(availability() == std::vector<Widget>{{"NegativePush", 1}, {"LinkCameraExposureToPush", 1}, {"PrintExposureCompensation", 0}, {"PrintExposure", 0}},
                "supported stock restores development controls and preserves Direct");
        host.set_value(effect, "ScanRoute", {std::string("NegativePrintScan")});
        notify("ScanRoute");
        require(availability() == std::vector<Widget>{{"NegativePush", 1}, {"LinkCameraExposureToPush", 1}, {"PrintExposureCompensation", 1}, {"PrintExposure", 1}},
                "Print restores both print exposure controls at zero offset");
        require(host.value(effect, "NegativePush") == Values{1.5} &&
                    host.value(effect, "LinkCameraExposureToPush") == Values{1} &&
                    host.value(effect, "PrintExposure") == Values{0.8} &&
                    host.value(effect, "PrintExposureCompensation") == Values{0},
                "return preserves every saved exposure setting");
        host.set_value(effect, "NegativePush", {0.0});
        notify("NegativePush");
        require(availability().empty(), "zero stops do not disable Link or trigger presentation writes");
        require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "destroy saved exposure grade");
    }

    void print_tone_controls(OfxPlugin* plugin, InstanceHost& host) {
        using ofx_test::InstanceValue;
        const auto& [shadow, highlight] = ofx_test::kPrintToneParameters;
        auto* effect = host.create_effect();
        host.set_value(effect, shadow, {0.625});
        host.set_value(effect, highlight, {-0.625});
        require(call(plugin, kOfxActionCreateInstance, effect) == kOfxStatOK, "create print tone instance");
        const auto capture = [&](const char* name, OfxStatus status) {
            host.clear_calls();
            require(change(plugin, host, effect, kOfxChangeUserEdited, name) == status, "print tone change status");
        };
        const auto checkReads = [&](std::span<const std::string_view> expected, OfxStatus lastStatus = kOfxStatOK) {
            const auto gamma = std::ranges::find_if(host.calls(), [](const auto& entry) {
                return entry.operation == "param_get_time" && entry.target == "PrintGammaFactor";
            });
            require(gamma != host.calls().end() && gamma->status == kOfxStatOK, "print gamma is read before print tones");
            std::size_t index = 0;
            for (const auto& entry : host.calls()) {
                if (!print_tone_parameter(entry.target)) {
                    continue;
                }
                require(entry.operation == "param_get_time" && index < expected.size() && entry.target == expected[index] &&
                            &entry == &*gamma + 1 + index &&
                            entry.status == (index + 1 == expected.size() ? lastStatus : kOfxStatOK),
                        "print tone getter sequence or status");
                ++index;
            }
            require(index == expected.size(), "print tone getter membership");
        };
        const auto checkRoute = [&](const char* route, bool print) {
            host.set_value(effect, "ScanRoute", {std::string(route)});
            capture("ScanRoute", kOfxStatReplyDefault);
            const auto names = std::span(ofx_test::kPrintToneParameters);
            for (const auto name : names) {
                const auto presentation = std::string(name) + ".presentation";
                require(std::ranges::count_if(host.calls(), [&](const auto& entry) {
                            return entry.operation == "set_int" && entry.target == presentation &&
                                   entry.property == kOfxParamPropEnabled && entry.values == std::vector<InstanceValue>{static_cast<int>(print)};
                        }) == 1,
                        "print tone enablement follows the route");
            }
            require(host.value(effect, shadow) == std::vector<InstanceValue>{0.625} &&
                        host.value(effect, highlight) == std::vector<InstanceValue>{-0.625},
                    "print tone values survive route changes");
            require(panel_writes(host.calls()).empty(), "route notice does not write tones");
            host.clear_calls();
            require(probe_frame(plugin, host, effect) == kOfxStatErrBadIndex, "print tone frame reaches host cutoff");
            checkReads(print ? names.first(2) : names.first(0));
        };
        for (const auto& [film, print, direct] : {std::array{"kodak_portra_400", "NegativePrintScan", "NegativeDirectScan"},
                                                  std::array{"fujifilm_provia_100f", "PositivePrintScan", "PositiveDirectScan"}}) {
            host.set_value(effect, "FilmProfileKey", {std::string(film)});
            host.set_value(effect, "PrintProfileKey", {std::string("kodak_2383")});
            checkRoute(print, true);
            checkRoute(direct, false);
            checkRoute(print, true);
        }
        const auto names = std::span(ofx_test::kPrintToneParameters);
        for (std::size_t i = 0; i < names.size(); ++i) {
            host.clear_calls();
            host.fail_next("param_get_time/" + std::string(names[i]), kOfxStatErrMemory);
            require(probe_frame(plugin, host, effect) == kOfxStatErrMemory, "print tone fault reached");
            checkReads(names.first(i + 1), kOfxStatErrMemory);
            host.clear_calls();
            require(probe_frame(plugin, host, effect) == kOfxStatErrBadIndex, "next print tone frame recovers");
            checkReads(names);
        }
        host.set_value(effect, "PrintGammaFactor", {0.25});
        host.clear_calls();
        require(probe_frame(plugin, host, effect) == kOfxStatErrFatal, "invalid Print gamma precedes tone reads");
        checkReads({});
        require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "destroy print tone instance");
    }

    void gamma_control_getters(OfxPlugin* plugin, InstanceHost& host) {
        auto* effect = host.create_effect();
        host.set_value(effect, "ScanRoute", {std::string("NegativeDirectScan")});
        require(call(plugin, kOfxActionCreateInstance, effect) == kOfxStatOK, "create gamma-control instance");
        const auto capture = [&] {
            host.clear_calls();
            return probe_frame(plugin, host, effect);
        };
        require(capture() == kOfxStatErrBadIndex, "initialize gamma-control instance");
        using Getter = std::pair<std::string, OfxStatus>;
        const auto getters = [&] {
            std::vector<Getter> reads;
            for (const auto& entry : host.calls()) {
                if (entry.operation == "param_get_time" &&
                    (entry.target == "FilmGammaFactor" || entry.target == "PrintGammaFactor")) {
                    reads.emplace_back(entry.target, entry.status);
                }
            }
            return reads;
        };
        const Getter filmOk{"FilmGammaFactor", kOfxStatOK};
        const Getter printOk{"PrintGammaFactor", kOfxStatOK};
        host.set_value(effect, "PrintGammaFactor", {0.25});
        require(capture() == kOfxStatErrBadIndex && getters() == std::vector{filmOk, printOk},
                "Direct capture reads Film then Print");
        require(std::ranges::any_of(host.calls(), [](const auto& entry) {
                    return entry.operation == "param_get_time" && entry.target == "CameraDiffusionEnabled";
                }),
                "Direct capture continues after an out-of-range Print gamma");

        host.set_value(effect, "FilmGammaFactor", {5.0});
        host.fail_next("param_get_time/PrintGammaFactor", kOfxStatErrMemory);
        require(capture() == kOfxStatErrMemory &&
                    getters() == std::vector{filmOk, Getter{"PrintGammaFactor", kOfxStatErrMemory}},
                "Direct reports the failed Print getter before rejecting Film gamma");

        host.set_value(effect, "ScanRoute", {std::string("NegativePrintScan")});
        require(capture() == kOfxStatErrFatal && getters() == std::vector{filmOk, printOk},
                "Print capture reads both invalid gamma controls in order");

        std::vector<std::vector<ofx_test::InstanceValue>> messages;
        for (const auto& entry : host.calls()) {
            if (entry.operation == "message" && entry.property == kOfxMessageError) {
                messages.push_back(entry.values);
            }
        }
        const std::vector<ofx_test::InstanceValue> filmDiagnostic{
            std::string("FilmJuicerRenderAdmission"),
            std::string("InvalidAuthoredControl component=film_development field=film_gamma_factor"),
        };
        require(messages.size() == 1 && messages.front() == filmDiagnostic,
                "Film gamma supplies the first diagnostic when both Print-route values are invalid");
        require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "release gamma-control instance");
        std::puts("PASS gamma getters read Film then Print on both routes, report the host failure first, and diagnose Film first after successful reads");
    }

    void final_instance_check_rollback(OfxPlugin* plugin, InstanceHost& host, const Reference& reference) {
        for (const bool detachFails : {false, true}) {
            require(call(plugin, kOfxActionLoad) == kOfxStatOK, "rollback load");
            auto* effect = host.create_effect();
            const auto scope = host.effect_scope(effect);
            auto expected = expected_constructor(reference.ordinaryCreate);
            host.clear_calls();
            // effect_second formerly targeted a redundant prepublication read.
            // The second retained effect acquisition is now final_instance_check.
            if (detachFails) {
                host.null_on_nth("effect_properties", 2);
                host.fail_on_nth(2, "set_pointer/OfxPropInstanceData", kOfxStatErrMemory);
            } else {
                host.fail_on_nth(2, "effect_properties", kOfxStatErrMemory);
            }
            const auto result = call(plugin, kOfxActionCreateInstance, effect);
            require(result == (detachFails ? kOfxStatErrFatal : kOfxStatErrMemory), "rollback reports original error or fatal detach failure");
            expected.back().status = detachFails ? kOfxStatOK : kOfxStatErrMemory;
            expected.push_back({"set_pointer", expected.front().target, kOfxPropInstanceData, 0, {static_cast<void*>(nullptr)}, {}, detachFails ? kOfxStatErrMemory : kOfxStatOK});
            const auto& trace = host.calls();
            require(complete_create_matches(trace, scope, expected),
                    "rollback full trace includes publication, complete UI initialization, final check and null detach");
            check_constructor_rejections(trace, scope, expected);
            const auto publication = std::ranges::find_if(trace, [](const auto& entry) {
                return entry.operation == "set_pointer" && entry.property == kOfxPropInstanceData;
            });
            require(publication != trace.end(), "rollback publication");
            auto* const published = std::get<void*>(publication->values.front());
            require(published != nullptr, "published the live owner");
            if (detachFails) {
                require(host.instance_data(effect) == published, "failed detach keeps the published owner");
                require(change(plugin, host, effect, kOfxChangeUserEdited, "Exposure") == kOfxStatErrFatal,
                        "retained owner rejects ordinary actions");
                require(call(plugin, kOfxActionUnload) == kOfxStatErrFatal, "retained owner still holds the Runtime");
                require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "terminal destroy disposes retained owner");
            }
            require(host.instance_data(effect) == nullptr &&
                        call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatErrBadHandle,
                    "detached owner cannot be disposed a second time");
            // Unload requires the module to hold the last Runtime reference.
            require(call(plugin, kOfxActionUnload) == kOfxStatOK && !host.callback_error(), "rollback owner released exactly once");
        }
        std::puts("PASS both rollback traces reject missing/reordered UI calls and misplaced publication");
        std::puts("PASS final-instance rollback: original error, null detach and disposal; fatal detach failure, safe retention and terminal disposal");
    }

    void typed_parameter_samples() {
        using ofx_test::InstanceParamKind;
        using ofx_test::InstanceValue;

        InstanceHost host;
        auto* const effect = host.create_effect();
        const auto* binding = host.binding();
        const auto* effects = static_cast<const OfxImageEffectSuiteV1*>(
            binding->fetchSuite(binding->host, kOfxImageEffectSuite, 1));
        const auto* params = static_cast<const OfxParameterSuiteV1*>(
            binding->fetchSuite(binding->host, kOfxParameterSuite, 1));
        require(effects && params, "typed host suites");
        OfxParamSetHandle set = nullptr;
        require(effects->getParamSet(effect, &set) == kOfxStatOK, "typed host parameter set");
        const auto handle = [&](const char* name) {
            OfxParamHandle param = nullptr;
            require(params->paramGetHandle(set, name, &param, nullptr) == kOfxStatOK && param,
                    "typed test parameter handle");
            return param;
        };
        constexpr OfxTime time = 17.25;
        constexpr OfxTime otherTime = 19.5;
        const auto read = [&](OfxParamHandle param, InstanceParamKind kind, std::optional<OfxTime> sampleTime) -> std::vector<InstanceValue> {
            const auto get = [&]<class... Args>(Args... args) {
                if (sampleTime) {
                    return params->paramGetValueAtTime(param, *sampleTime, args...);
                }
                return params->paramGetValue(param, args...);
            };
            std::array<double, 3> lanes{};
            int integer = 0;
            char* string = nullptr;
            switch (kind) {
                case InstanceParamKind::Double:
                    require(get(&lanes[0]) == kOfxStatOK, "typed scalar getter");
                    return {lanes[0]};
                case InstanceParamKind::Double2D:
                    require(get(&lanes[0], &lanes[1]) == kOfxStatOK, "typed pair getter");
                    return {lanes[0], lanes[1]};
                case InstanceParamKind::Double3D:
                    require(get(&lanes[0], &lanes[1], &lanes[2]) == kOfxStatOK, "typed triplet getter");
                    return {lanes[0], lanes[1], lanes[2]};
                case InstanceParamKind::Integer:
                case InstanceParamKind::Boolean:
                case InstanceParamKind::Choice:
                    require(get(&integer) == kOfxStatOK, "typed integer getter");
                    return {integer};
                case InstanceParamKind::StringChoice:
                    require(get(&string) == kOfxStatOK && string, "typed string getter");
                    return {std::string(string)};
                case InstanceParamKind::PushButton:
                    throw std::runtime_error("push button has no readable value");
            }
            throw std::runtime_error("unknown typed test parameter");
        };
        struct Sample {
            const char* name;
            InstanceParamKind kind;
            std::vector<InstanceValue> current;
            std::vector<InstanceValue> timed;
        };
        const std::array samples{
            Sample{"Exposure", InstanceParamKind::Double, {-1.25}, {0.5}},
            Sample{"HalationBounceCount", InstanceParamKind::Integer, {1}, {3}},
            Sample{"CameraAutoExposure", InstanceParamKind::Boolean, {0}, {1}},
            Sample{"CameraMeteringMethod", InstanceParamKind::Choice, {0}, {1}},
            Sample{"ScannerUnsharpMask", InstanceParamKind::Double2D, {0.25, 0.5}, {0.75, 1.0}},
            Sample{"GrainParticleScale", InstanceParamKind::Double3D, {1.0, 2.0, 3.0}, {3.0, 2.0, 1.0}},
            Sample{"FilmProfileKey", InstanceParamKind::StringChoice, {std::string("kodak_portra_400")}, {std::string("fujifilm_provia_100f")}},
        };
        for (const auto& sample : samples) {
            auto* const param = handle(sample.name);
            host.set_value(effect, sample.name, sample.current);
            host.set_timed_value(effect, sample.name, time, sample.timed);
            host.clear_calls();
            require(read(param, sample.kind, time) == sample.timed &&
                        read(param, sample.kind, std::nullopt) == sample.current &&
                        read(param, sample.kind, otherTime) == sample.current &&
                        read(param, sample.kind, time) == sample.timed,
                    "timed override is independent of current value and request order");
            const auto records = host.parameter_reads();
            require(records.size() == 4, "all typed reads recorded");
            const std::array<std::optional<OfxTime>, 4> expectedTimes{time, std::nullopt, otherTime, time};
            for (std::size_t i = 0; i < records.size(); ++i) {
                const auto& record = records[i];
                const auto& values = expectedTimes[i] == time ? sample.timed : sample.current;
                require(record.order == i && record.name == sample.name && record.kind == sample.kind &&
                            record.time == expectedTimes[i] && record.status == kOfxStatOK && record.values == values,
                        "typed read records order, name, value, kind, time and status");
            }
        }

        for (const auto& sample : samples) {
            if (sample.kind != InstanceParamKind::Double3D && sample.kind != InstanceParamKind::StringChoice) {
                continue;
            }
            auto* const param = handle(sample.name);
            host.clear_calls();
            host.reuse_string_getter_storage(true);
            bool reentered = false;
            host.reenter_next("param_get_time/" + std::string(sample.name), [&] {
                reentered = true;
                const auto before = host.parameter_reads();
                require(before.size() == 1 && before[0].status == kOfxStatOK && before[0].values == sample.timed,
                        "outer sample recorded before reentry");
                const auto status = sample.kind == InstanceParamKind::StringChoice
                                        ? params->paramSetValueAtTime(param, time, std::get<std::string>(sample.current[0]).c_str())
                                        : params->paramSetValueAtTime(param, time, std::get<double>(sample.current[0]), std::get<double>(sample.current[1]), std::get<double>(sample.current[2]));
                require(status == kOfxStatOK, "nested timed setter");
                require(read(param, sample.kind, time) == sample.current, "nested read sees the setter");
            });
            require(read(param, sample.kind, time) == sample.timed && reentered, "outer read returns its frozen sample");
            const auto records = host.parameter_reads();
            require(records.size() == 2 && records[0].order == 0 && records[1].order == 2 &&
                        records[0].values == sample.timed && records[1].values == sample.current &&
                        host.calls()[1].operation == "param_set_time",
                    "nested setter and reads retain their actual order");
        }

        auto* const triple = handle("GrainParticleScale");
        host.clear_calls();
        host.fail_next("param_get_time/GrainParticleScale", kOfxStatErrMemory);
        std::array<double, 3> untouched{-1.0, -2.0, -3.0};
        require(params->paramGetValueAtTime(triple, time, &untouched[0], &untouched[1], &untouched[2]) == kOfxStatErrMemory &&
                    untouched == std::array{-1.0, -2.0, -3.0},
                "failed timed getter preserves all output lanes");
        const auto failure = host.parameter_reads();
        require(failure.size() == 1 && failure[0].kind == InstanceParamKind::Double3D &&
                    failure[0].time == time && failure[0].status == kOfxStatErrMemory,
                "timed getter records the actual failure");
        require(!host.callback_error(), "no exception escaped a typed host callback");
    }

    void candidate_cohort(OfxPlugin* plugin, InstanceHost& host, const Reference& reference) {
        plugin->setHost(host.binding());
        require(call(plugin, kOfxActionLoad) == kOfxStatOK, "candidate load");
        require(call(plugin, kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args()) == kOfxStatOK, "candidate context");
        auto* effect = host.create_effect();
        host.set_parameter_presentation(effect, "GrainChroma", kOfxParamPropHint, {std::string("returned hint")});
        host.return_string_on_failure_next("get_string/OfxParamPropHint", kOfxStatFailed);
        {
            host.clear_calls();
            require(call(plugin, kOfxActionCreateInstance, effect) == kOfxStatOK, "candidate create");
            require(host.instance_data(effect) != nullptr, "candidate publication");
            const auto scope = host.effect_scope(effect);
            const auto expected = expected_constructor(reference.create);
            require(complete_create_matches(host.calls(), scope, expected), "constructor continuation");
            auto changed = expected;
            require(!changed.empty(), "reference constructor trace boundary");
            changed.front().operation = "altered";
            require(!complete_create_matches(host.calls(), scope, changed), "candidate accepted altered constructor reference");
            auto reordered = expected;
            const auto first = std::find_if(reordered.begin(), reordered.end(), [](const auto& c) {
                return c.operation == "param_handle";
            });
            require(first != reordered.end(), "reference constructor first parameter");
            const auto second = std::find_if(std::next(first), reordered.end(), [](const auto& c) {
                return c.operation == "param_handle";
            });
            require(second != reordered.end(), "reference constructor second parameter");
            std::iter_swap(first, second);
            require(!complete_create_matches(host.calls(), scope, reordered), "candidate accepted reordered constructor reference");
            auto shortened = host.calls();
            require(!shortened.empty(), "constructor trace boundary");
            shortened.pop_back();
            require(!complete_create_matches(shortened, scope, expected), "constructor premature success negative control");
            auto extended = host.calls();
            extended.push_back(host.calls().back());
            require(!complete_create_matches(extended, scope, expected), "constructor late stop negative control");
            require(std::count_if(host.calls().begin(), host.calls().end(), [](const auto& c) {
                        return c.operation == "param_properties";
                    }) == static_cast<std::ptrdiff_t>(ofx_test::kInstanceParameters.size() + kFilmParameters.size()),
                    "second parameter properties acquired");
            for (const auto name : kGrainMasters) {
                require(std::ranges::count_if(host.calls(), [&](const auto& c) {
                            return c.operation == "param_handle" && c.property == name;
                        }) == 1 &&
                            std::ranges::count_if(host.calls(), [&](const auto& c) {
                                return c.operation == "get_string" && c.target == name && c.property == kOfxParamPropType;
                            }) == 1 &&
                            std::ranges::none_of(host.calls(), [&](const auto& c) {
                                return c.operation == "param_get" && c.target == name;
                            }),
                        "master handle and type admitted without reading its value");
            }
            require(std::any_of(host.calls().begin(), host.calls().end(), [](const auto& c) {
                        return c.operation == "get_string" && c.target == "GrainChroma" && c.property == kOfxParamPropType;
                    }),
                    "type property identity");
            require(std::any_of(host.calls().begin(), host.calls().end(), [](const auto& c) {
                        return c.operation == "get_string" && c.target == "GrainChroma.presentation" && c.property == kOfxParamPropHint && c.status == kOfxStatFailed;
                    }),
                    "optional hint property identity and failure");
        }
        {
            require(constructor_census(host.calls()), "candidate constructor census");
            auto actual = handle_faults(plugin, host, true, &reference.faults);
            require(actual.size() == reference.faults.size() + 5, "handle fault membership");
        }
        {
            void* original = host.instance_data(effect);
            require(call(plugin, kOfxActionCreateInstance, effect) == kOfxStatErrFatal && host.instance_data(effect) == original, "duplicate create preserves owner");
        }
        {
            require(call(plugin, kOfxActionCreateInstance) == kOfxStatErrBadHandle, "null create effect");
        }
        {
            auto* probe = host.create_effect();
            host.null_next("effect_properties");
            require(call(plugin, kOfxActionCreateInstance, probe) == kOfxStatErrBadHandle && host.instance_data(probe) == nullptr, "null effect properties");
        }
        {
            auto* probe = host.create_effect();
            host.fail_next("effect_properties", kOfxStatErrMemory);
            require(call(plugin, kOfxActionCreateInstance, probe) == kOfxStatErrMemory && host.instance_data(probe) == nullptr, "create acquisition failure");
        }
        {
            auto* probe = host.create_effect();
            int nested = -1;
            host.reenter_next("param_handle/Exposure", [&] {
                nested = change(plugin, host, probe, kOfxChangePluginEdited, "Exposure");
            });
            require(call(plugin, kOfxActionCreateInstance, probe) == kOfxStatOK && nested == kOfxStatErrBadHandle, "nested change before publication");
            require(call(plugin, kOfxActionDestroyInstance, probe) == kOfxStatOK, "before publication cleanup");
        }
        {
            host.clear_calls();
            require(call(plugin, kOfxActionBeginInstanceChanged, effect, host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "Exposure"})) == reference.beginStatus && ofx_test::reference::calls(host.calls()) == ofx_test::reference::calls(reference.begin), "begin action");
            host.clear_calls();
            require(change(plugin, host, effect, kOfxChangeUserEdited, "Exposure") == reference.changeStatus && panel_writes(host.calls()).empty(), "change action");
            require(std::any_of(host.calls().begin(), host.calls().end(), [](const auto& c) {
                        return c.operation == "set_string" && c.target == "GrainChroma.presentation" && c.property == kOfxParamPropHint && c.values == std::vector<ofx_test::InstanceValue>{std::string("returned hint")};
                    }),
                    "failed optional hint returned string retained");
            host.clear_calls();
            require(call(plugin, kOfxActionEndInstanceChanged, effect, host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "Exposure"})) == reference.endStatus && ofx_test::reference::calls(host.calls()) == ofx_test::reference::calls(reference.end), "end action");
        }
        {
            const auto& calls = reference.change;
            require(std::any_of(calls.begin(), calls.end(), [](const auto& c) {
                        return c.operation == "param_get";
                    }),
                    "current value getters");
            require(std::none_of(calls.begin(), calls.end(), [](const auto& c) {
                        return c.operation == "param_get_time";
                    }),
                    "change used animated getter");
        }
        {
            host.set_value(effect, "CameraFilmFormatPreset", {1});
            host.clear_calls();
            require(change(plugin, host, effect, kOfxChangeUserEdited, "CameraFilmFormatPreset") == reference.editStatus && panel_writes(host.calls()) == panel_writes(reference.edit), "camera preset continuation");
            require(host.value(effect, "CameraFilmFormatMm") == reference.editedValue, "camera preset value");
        }
        {
            host.set_value(effect, "CameraFilmFormatPreset", {2});
            host.clear_calls();
            host.reenter_next("param_set/CameraFilmFormatMm", [&] {
                require(change(plugin, host, effect, kOfxChangePluginEdited, "CameraFilmFormatMm") == reference.changeStatus, "candidate nested change");
            });
            require(change(plugin, host, effect, kOfxChangeUserEdited, "CameraFilmFormatPreset") == reference.reentryStatus && panel_writes(host.calls()) == panel_writes(reference.reentry), "nested edit continuation");
        }
        require(reference.edits.size() == edit_scenarios().size(), "edit membership");
        for (std::size_t i = 0; i < edit_scenarios().size(); ++i) {
            const auto& scenario = edit_scenarios()[i];
            const auto& expected = reference.edits[i];
            if (!scenario.authored.empty()) {
                host.set_value(effect, scenario.name, scenario.authored);
            }
            if (std::string_view(scenario.id) == "film_route") {
                host.set_value(effect, "ScanRoute", {std::string("PositiveDirectScan")});
            }
            host.clear_calls();
            require(change(plugin, host, effect, kOfxChangeUserEdited, scenario.name) == expected.status, "edit status");
            require(panel_writes(host.calls()) == panel_writes(expected.calls) &&
                        ofx_test::reference::values(host.value(effect, scenario.observed)) == ofx_test::reference::values(expected.value),
                    std::string("exact panel writes and stored values: ") + scenario.id);
            if (std::ranges::find(kGrainMasters, scenario.name) != kGrainMasters.end()) {
                require(std::ranges::count_if(host.calls(), [&](const auto& c) {
                            return c.operation == "param_get" && c.target == scenario.name;
                        }) == 1,
                        "master edit reads its current value");
            }
        }
        require(reference.actions.size() == kActionScenarios.size(), "action membership");
        for (std::size_t i = 0; i < kActionScenarios.size(); ++i) {
            const auto& scenario = kActionScenarios[i];
            const auto actual = run_action(plugin, host, effect, scenario);
            require(actual.status == reference.actions[i].status && panel_writes(actual.calls).empty() &&
                        std::ranges::none_of(actual.calls, [](const auto& entry) {
                            return entry.operation == "param_get_time";
                        }),
                    "notice status and absence of value writes or frame reads");
            if (std::string_view(scenario.id) == "name") {
                require(std::ranges::any_of(actual.calls, [](const auto& c) {
                            return c.operation == "set_int" && c.target == "PrintGammaFactor.presentation" && c.property == kOfxParamPropEnabled;
                        }),
                        "unknown saved name refreshes route UI");
            }
        }
        require(reference.nestedChanges.size() == 2, "nested change membership");
        for (std::size_t i = 0; i < reference.nestedChanges.size(); ++i) {
            const char* reason = i == 0 ? kOfxChangeUserEdited : kOfxChangeTime;
            host.set_value(effect, "CameraFilmFormatPreset", {1});
            host.clear_calls();
            int nested = -1;
            host.reenter_next("param_set/CameraFilmFormatMm", [&] {
                nested = change(plugin, host, effect, reason, "Exposure");
            });
            const auto status = change(plugin, host, effect, kOfxChangeUserEdited, "CameraFilmFormatPreset");
            require(nested == reference.changeStatus && status == reference.nestedChanges[i].status && panel_writes(host.calls()) == panel_writes(reference.nestedChanges[i].calls), "nested user/time continuation");
        }
        {
            auto* other = host.create_effect();
            require(call(plugin, kOfxActionCreateInstance, other) == kOfxStatOK, "second instance create");
            host.set_value(effect, "CameraFilmFormatPreset", {1});
            host.clear_calls();
            int nested = -1;
            host.reenter_next("param_set/CameraFilmFormatMm", [&] {
                nested = change(plugin, host, other, kOfxChangePluginEdited, "Exposure");
            });
            require(change(plugin, host, effect, kOfxChangeUserEdited, "CameraFilmFormatPreset") == reference.changeStatus && nested == reference.changeStatus, "other instance nested change");
            require(std::any_of(host.calls().begin(), host.calls().end(), [&](const auto& c) {
                        return c.operation == "param_get" && c.scope == host.effect_scope(other);
                    }),
                    "other instance was suppressed");
            require(call(plugin, kOfxActionDestroyInstance, other) == kOfxStatOK, "second instance destroy");
        }
        {
            int nested = -1;
            void* original = host.instance_data(effect);
            host.reenter_next("param_get_time/GrainChroma", [&] {
                nested = change(plugin, host, effect, kOfxChangePluginEdited, "Exposure");
            });
            require(probe_frame(plugin, host, effect) == kOfxStatErrBadIndex && nested == reference.changeStatus && host.instance_data(effect) == original, "nested edit during a timed frame reading");
        }
        {
            host.clear_calls();
            require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK, "candidate destroy");
            require(host.instance_data(effect) == nullptr, "candidate detached");
            require(ofx_test::reference::calls(host.calls()) == ofx_test::reference::calls(reference.destroy), "destroy continuation");
            const auto clear = std::find_if(host.calls().begin(), host.calls().end(), [](const auto& c) {
                return c.operation == "set_pointer" && c.property == kOfxPropInstanceData;
            });
            require(clear != host.calls().end() && std::next(clear) == host.calls().end(), "terminal pointer clear order");
            {
                require(call(plugin, kOfxActionDestroyInstance) == kOfxStatErrBadHandle, "null destroy");
            }
            {
                require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatErrBadHandle && host.instance_data(effect) == nullptr, "repeat destroy");
            }
        }
        control_faults(plugin, host, reference.controls);
        typed_controls(plugin, host, reference.typed);
        host.clear_calls();
        panel_notice_rules(plugin, host);
        const auto contexts = context_cases(plugin, host, &reference.contexts);
        require(contexts.size() == reference.contexts.size(), "context membership");
        acquisition_cases(plugin, host, reference.ordinaryCreate);
        saved_control_getters(plugin, host);
        gamma_control_getters(plugin, host);
        preflash_change_getters(plugin, host);
        exposure_availability(plugin, host);
        print_tone_controls(plugin, host);
        require(call(plugin, kOfxActionUnload) == kOfxStatOK && !host.callback_error(), "candidate unload");
        final_instance_check_rollback(plugin, host, reference);
    }

    void grain_v2_constructor(OfxPlugin* plugin, InstanceHost& host, const Reference& reference) {
        constexpr std::array parameters{
            std::pair{"GrainModel", kOfxParamTypeStrChoice},
            std::pair{"FilmGrainAmountEv", kOfxParamTypeDouble},
            std::pair{"FilmGrainTexelPitchUm", kOfxParamTypeDouble},
            std::pair{"FilmGrainChromaFraction", kOfxParamTypeDouble},
        };
        const auto expected = expected_constructor(reference.create);
        const auto& scope = expected.front().target;

        plugin->setHost(host.binding());
        require(call(plugin, kOfxActionLoad) == kOfxStatOK, "Grain v2 load");
        host.clear_calls();
        require(call(plugin, kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args()) == kOfxStatOK, "Grain v2 context");
        constexpr std::array controls{
            std::array{0.0, -3.0, 3.0, 0.1},
            std::array{1.0, 0.5, 4.0, 0.01},
            std::array{1.0, 0.0, 1.0, 0.01},
        };
        for (std::size_t i = 0; i < controls.size(); ++i) {
            const auto* name = parameters[i + 1].first;
            const auto [value, min, max, increment] = controls[i];
            for (const auto& [property, expected_value] : std::array{
                     std::pair{kOfxParamPropDefault, value},
                     std::pair{kOfxParamPropMin, min},
                     std::pair{kOfxParamPropMax, max},
                     std::pair{kOfxParamPropDisplayMin, min},
                     std::pair{kOfxParamPropDisplayMax, max},
                     std::pair{kOfxParamPropIncrement, increment},
                 }) {
                const auto setter = [&](const auto& entry) {
                    return entry.operation == "set_double" && entry.target == name &&
                           entry.property == property && entry.index == 0;
                };
                const auto entry = std::ranges::find_if(host.calls(), setter);
                require(entry != host.calls().end() && entry->status == kOfxStatOK &&
                            entry->values == std::vector<ofx_test::InstanceValue>{expected_value} &&
                            std::ranges::count_if(host.calls(), setter) == 1,
                        (std::string(name) + " unexpected descriptor property " + property).c_str());
            }
        }
        auto* effect = host.create_effect();
        {
            for (const auto& [name, type] : parameters) {
                host.set_parameter_type(effect, name, type);
            }
            host.set_parameter_presentation(effect, "GrainChroma", kOfxParamPropHint, {std::string("returned hint")});
            host.return_string_on_failure_next("get_string/OfxParamPropHint", kOfxStatFailed);
            host.clear_calls();
            require(call(plugin, kOfxActionCreateInstance, effect) == kOfxStatOK && host.instance_data(effect), "Grain v2 create and publish");
            require(complete_create_matches(host.calls(), host.effect_scope(effect), expected), "Grain v2 constructor continuation");
            auto altered = host.calls();
            const auto first = std::ranges::find_if(altered, [](const auto& call) {
                return call.operation == "param_handle" && call.property == kFilmParameters.front();
            });
            require(first != altered.end() && first != altered.begin(), "Grain v2 constructor call boundary");
            const auto index = first - altered.begin();
            altered.erase(first);
            require(!complete_create_matches(altered, host.effect_scope(effect), expected), "constructor accepted a missing Grain v2 call");
            altered = host.calls();
            std::iter_swap(altered.begin() + index, altered.begin() + index - 1);
            require(!complete_create_matches(altered, host.effect_scope(effect), expected), "constructor accepted a misplaced Grain v2 call");
            altered = host.calls();
            altered.front().operation = "altered";
            require(!complete_create_matches(altered, host.effect_scope(effect), expected), "constructor accepted a changed ordinary call");
        }
        {
            host.clear_calls();
            require(call(plugin, kOfxActionDestroyInstance, effect) == kOfxStatOK && !host.instance_data(effect), "Grain v2 destroy and detach");
            require(ofx_test::reference::calls(host.calls()) == ofx_test::reference::calls(reference.destroy), "Grain v2 destroy continuation");
        }
        {
            for (const auto& parameter : parameters) {
                host.set_parameter_type(effect, parameter.first, kOfxParamTypeInteger);
                host.clear_calls();
                require(call(plugin, kOfxActionCreateInstance, effect) == kOfxStatFailed && !host.instance_data(effect), "Grain v2 parameter type failure and rollback");
                require(!host.calls().empty() && host.calls().back() == InstanceCall{"get_string", parameter.first, kOfxParamPropType, 0, {}, scope}, "Grain v2 parameter type terminal");
                host.set_parameter_type(effect, parameter.first, parameter.second);
            }
        }
        require(call(plugin, kOfxActionUnload) == kOfxStatOK && !host.callback_error(), "Grain v2 unload");
    }
} // namespace

int main(int argc, char** argv) try {
    const bool grainV2 = argc > 1 && std::string_view(argv[1]) == "--grain-v2";
    require(argc == (grainV2 ? 4 : 3) && std::string_view(argv[argc - 2]) == "--reference", "usage: instance fixture [--grain-v2] --reference file");
    auto* candidate = OfxGetPlugin(0);
    require(candidate && candidate->pluginIdentifier &&
                std::string_view(candidate->pluginIdentifier) == "com.juicer.Juicer",
            "instance descriptor variant");
    const auto expected = decode(ofx_test::reference::read(argv[argc - 1], "instance"));
    InstanceHost candidateHost;
    if (grainV2) {
        grain_v2_constructor(candidate, candidateHost, expected);
    } else {
        typed_parameter_samples();
        reference_record_case(expected);
        candidate_cohort(candidate, candidateHost, expected);
    }
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "instance fixture: %s\n", error.what());
    return 1;
}
