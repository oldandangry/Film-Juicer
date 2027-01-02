#include <algorithm>
#include <array>
#include <cstdarg>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "ofxImageEffectExt.h"

#include "module_host.h"

namespace {
    OfxStatus unused_set_pointer(OfxPropertySetHandle, const char*, int, void*) noexcept {
        return kOfxStatFailed;
    }
    OfxStatus unused_get_int(OfxPropertySetHandle, const char*, int, int*) noexcept {
        return kOfxStatFailed;
    }
    OfxStatus unused_clip_image(OfxImageClipHandle, OfxTime, const OfxRectD*, OfxPropertySetHandle*) noexcept {
        return kOfxStatFailed;
    }
    OfxStatus unused_release_image(OfxPropertySetHandle) noexcept {
        return kOfxStatFailed;
    }
    OfxStatus unused_clip_region(OfxImageClipHandle, OfxTime, OfxRectD*) noexcept {
        return kOfxStatFailed;
    }
    int unused_abort(OfxImageEffectHandle) noexcept {
        return 0;
    }
    OfxStatus unused_get_double(OfxPropertySetHandle, const char*, int, double*) noexcept {
        return kOfxStatFailed;
    }
    OfxStatus unused_clip_handle(OfxImageEffectHandle, const char*, OfxImageClipHandle*, OfxPropertySetHandle*) noexcept {
        return kOfxStatFailed;
    }
    OfxStatus unused_param_handle(OfxParamSetHandle, const char*, OfxParamHandle*, OfxPropertySetHandle*) noexcept {
        return kOfxStatFailed;
    }
    OfxStatus unused_param_property(OfxParamHandle, OfxPropertySetHandle*) noexcept {
        return kOfxStatFailed;
    }
    OfxStatus unused_param_get(OfxParamHandle, ...) noexcept {
        return kOfxStatFailed;
    }
    OfxStatus unused_param_get_at_time(OfxParamHandle, OfxTime, ...) noexcept {
        return kOfxStatFailed;
    }
    OfxStatus unused_param_set(OfxParamHandle, ...) noexcept {
        return kOfxStatFailed;
    }
    OfxStatus record_message(void* handle, const char* type, const char* id, const char* format, ...) noexcept {
        auto& trace = ofx_test::messages;
        try {
            ofx_test::Message record{handle, type ? type : "", id ? id : "", format ? format : "", {}, false};
            if (record.format == "%s") {
                va_list arguments;
                va_start(arguments, format);
                const auto* text = va_arg(arguments, const char*);
                va_end(arguments);
                if (text) {
                    constexpr std::size_t capacity = 1024;
                    std::size_t length = 0;
                    while (length < capacity && text[length] != '\0') {
                        ++length;
                    }
                    record.terminated = length < capacity;
                    record.text.assign(text, length);
                }
            }
            trace.calls.push_back(std::move(record));
            if (trace.reentry) {
                auto callback = std::exchange(trace.reentry, {});
                callback();
            }
        } catch (...) {
            trace.callbackError = true;
        }
        return kOfxStatErrMemory;
    }
    OfxStatus unused_get_pointer(OfxPropertySetHandle, const char*, int, void**) noexcept {
        return kOfxStatFailed;
    }
} // namespace

namespace ofx_test {
    thread_local MessageTrace messages;

    Host::Host() {
        host.host = reinterpret_cast<OfxPropertySetHandle>(&_effectToken);
        host.fetchSuite = fetch;
        effect.getPropertySet = get_effect_properties;
        effect.getParamSet = get_params;
        parameter.paramSetGetPropertySet = get_param_properties;
        property.propSetString = set_string;
        property.propSetInt = set_int;
        property.propGetDimension = get_dimension;
        property.propGetString = get_string;
        property.propSetDouble = set_double;
        effect.clipDefine = define_clip;
        parameter.paramDefine = define_param;
        property.propSetPointer = unused_set_pointer;
        property.propGetDouble = unused_get_double;
        property.propGetInt = unused_get_int;
        effect.clipGetImage = unused_clip_image;
        effect.clipReleaseImage = unused_release_image;
        effect.clipGetRegionOfDefinition = unused_clip_region;
        effect.abort = unused_abort;
        effect.clipGetHandle = unused_clip_handle;
        parameter.paramGetHandle = unused_param_handle;
        parameter.paramGetPropertySet = unused_param_property;
        parameter.paramGetValue = unused_param_get;
        parameter.paramGetValueAtTime = unused_param_get_at_time;
        parameter.paramSetValue = unused_param_set;
        message.message = record_message;
        property.propGetPointer = unused_get_pointer;
    }

    OfxImageEffectHandle Host::effect_handle() {
        return reinterpret_cast<OfxImageEffectHandle>(&_effectToken);
    }
    void Host::reset_trace() {
        calls.clear();
        callbackError = false;
    }

    OfxStatus Host::record(Call call) {
        const std::string key = call.property.empty() ? call.operation : call.operation + "/" + call.property;
        calls.push_back(std::move(call));
        if (reentry) {
            auto callback = std::move(reentry);
            callback();
        }
        const auto found = statuses.find(key);
        return found == statuses.end() ? kOfxStatOK : found->second;
    }

    const void* Host::fetch(OfxPropertySetHandle raw, const char* name, int version) noexcept {
        auto& self = *reinterpret_cast<Token*>(raw)->owner;
        try {
            self.calls.push_back({"fetch", name, version, {}, 0, 0});
            if (self.reentry) {
                auto callback = std::move(self.reentry);
                callback();
            }
            if (version != 1 || self.missingSuite == name) {
                return nullptr;
            }
            if (std::strcmp(name, kOfxPropertySuite) == 0) {
                return &self.property;
            }
            if (std::strcmp(name, kOfxImageEffectSuite) == 0) {
                return &self.effect;
            }
            if (std::strcmp(name, kOfxParameterSuite) == 0) {
                return &self.parameter;
            }
            if (std::strcmp(name, kOfxMessageSuite) == 0) {
                return &self.message;
            }
            self.callbackError = true;
        } catch (...) {
            self.callbackError = true;
        }
        return nullptr;
    }

    OfxStatus Host::get_effect_properties(OfxImageEffectHandle raw, OfxPropertySetHandle* out) noexcept {
        auto& self = *reinterpret_cast<Token*>(raw)->owner;
        try {
            const char* key = "effect_first";
            const auto status = self.record({key, {}, 0, {}, 0, 0});
            *out = self.nullOutputs[key] ? nullptr : reinterpret_cast<OfxPropertySetHandle>(&self._first);
            return status;
        } catch (...) {
            self.callbackError = true;
            return kOfxStatFailed;
        }
    }
    OfxStatus Host::get_params(OfxImageEffectHandle raw, OfxParamSetHandle* out) noexcept {
        auto& self = *reinterpret_cast<Token*>(raw)->owner;
        try {
            const auto status = self.record({"param_set", {}, 0, {}, 0, 0});
            *out = self.nullOutputs["param_set"] ? nullptr : reinterpret_cast<OfxParamSetHandle>(&self._params);
            return status;
        } catch (...) {
            self.callbackError = true;
            return kOfxStatFailed;
        }
    }
    OfxStatus Host::get_param_properties(OfxParamSetHandle raw, OfxPropertySetHandle* out) noexcept {
        auto& self = *reinterpret_cast<Token*>(raw)->owner;
        try {
            const auto status = self.record({"param_props", {}, 0, {}, 0, 0});
            *out = self.nullOutputs["param_props"] ? nullptr : reinterpret_cast<OfxPropertySetHandle>(&self._paramProps);
            return status;
        } catch (...) {
            self.callbackError = true;
            return kOfxStatFailed;
        }
    }
    OfxStatus Host::set_string(OfxPropertySetHandle raw, const char* propertyName, int index, const char* value) noexcept {
        auto& token = *reinterpret_cast<Token*>(raw);
        try {
            constexpr std::array allowed{kOfxPropLabel, kOfxPropShortLabel, kOfxPropLongLabel, kOfxImageEffectPluginPropGrouping, kOfxImageEffectPropSupportedContexts, kOfxImageEffectPropSupportedPixelDepths, kOfxImageEffectPluginRenderThreadSafety, kOfxImageEffectPropCudaRenderSupported, kOfxImageEffectPropCudaStreamSupported};
            if (std::find(allowed.begin(), allowed.end(), std::string_view(propertyName)) == allowed.end()) {
                throw std::runtime_error("unexpected string property");
            }
            return token.owner->record({"string", propertyName, index, value, 0, token.target});
        } catch (...) {
            token.owner->callbackError = true;
            return kOfxStatFailed;
        }
    }
    OfxStatus Host::set_int(OfxPropertySetHandle raw, const char* propertyName, int index, int value) noexcept {
        auto& token = *reinterpret_cast<Token*>(raw);
        try {
            constexpr std::array allowed{kOfxImageEffectPluginPropSingleInstance, kOfxImageEffectPluginPropHostFrameThreading, kOfxImageEffectPropSupportsMultiResolution, kOfxImageEffectPropSupportsTiles};
            if (std::find(allowed.begin(), allowed.end(), std::string_view(propertyName)) == allowed.end()) {
                throw std::runtime_error("unexpected integer property");
            }
            return token.owner->record({"int", propertyName, index, {}, value, token.target});
        } catch (...) {
            token.owner->callbackError = true;
            return kOfxStatFailed;
        }
    }
    OfxStatus Host::get_string(OfxPropertySetHandle raw, const char*, int, char**) noexcept {
        reinterpret_cast<Token*>(raw)->owner->callbackError = true;
        return kOfxStatFailed;
    }
    OfxStatus Host::set_double(OfxPropertySetHandle raw, const char*, int, double) noexcept {
        reinterpret_cast<Token*>(raw)->owner->callbackError = true;
        return kOfxStatFailed;
    }
    OfxStatus Host::define_clip(OfxImageEffectHandle raw, const char*, OfxPropertySetHandle*) noexcept {
        reinterpret_cast<Token*>(raw)->owner->callbackError = true;
        return kOfxStatFailed;
    }
    OfxStatus Host::define_param(OfxParamSetHandle raw, const char*, const char*, OfxPropertySetHandle*) noexcept {
        reinterpret_cast<Token*>(raw)->owner->callbackError = true;
        return kOfxStatFailed;
    }
    OfxStatus Host::get_dimension(OfxPropertySetHandle raw, const char* propertyName, int* out) noexcept {
        auto& token = *reinterpret_cast<Token*>(raw);
        try {
            const std::string_view name(propertyName);
            if (name != kOfxImageEffectPropSupportedContexts && name != kOfxImageEffectPropSupportedPixelDepths) {
                throw std::runtime_error("unexpected dimension property");
            }
            *out = name == kOfxImageEffectPropSupportedContexts ? token.owner->contextDimension : token.owner->depthDimension;
            return token.owner->record({"dimension", propertyName, 0, {}, 0, token.target});
        } catch (...) {
            token.owner->callbackError = true;
            return kOfxStatFailed;
        }
    }
} // namespace ofx_test
