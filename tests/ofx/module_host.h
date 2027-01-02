#pragma once

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "ofxImageEffect.h"
#include "ofxMessage.h"
#include "ofxParam.h"
#include "ofxProperty.h"

namespace ofx_test {
    struct Call {
        std::string operation;
        std::string property;
        int index = 0;
        std::string text;
        int integer = 0;
        int target = 0;
    };

    struct Message {
        void* handle;
        std::string type;
        std::string id;
        std::string format;
        std::string text;
        bool terminated;
    };

    struct MessageTrace {
        std::vector<Message> calls;
        std::function<void()> reentry;
        bool callbackError = false;
    };

    extern thread_local MessageTrace messages;

    class Host {
    public:
        Host();
        ~Host() = default;
        Host(const Host&) = delete;
        Host& operator=(const Host&) = delete;
        OfxHost* binding() {
            return &host;
        }
        OfxImageEffectHandle effect_handle();
        void reset_trace();

        OfxHost host{};
        OfxPropertySuiteV1 property{};
        OfxImageEffectSuiteV1 effect{};
        OfxParameterSuiteV1 parameter{};
        OfxMessageSuiteV1 message{};
        std::vector<Call> calls;
        std::map<std::string, OfxStatus> statuses;
        std::map<std::string, bool> nullOutputs;
        std::string missingSuite;
        std::function<void()> reentry;
        bool callbackError = false;
        int contextDimension = 0;
        int depthDimension = 0;

    private:
        struct Token {
            Host* owner;
            int target;
        };
        Token _effectToken{this, 0};
        Token _first{this, 1};
        Token _params{this, 3};
        Token _paramProps{this, 4};

        OfxStatus record(Call call);
        static const void* fetch(OfxPropertySetHandle, const char*, int) noexcept;
        static OfxStatus get_effect_properties(OfxImageEffectHandle, OfxPropertySetHandle*) noexcept;
        static OfxStatus get_params(OfxImageEffectHandle, OfxParamSetHandle*) noexcept;
        static OfxStatus get_param_properties(OfxParamSetHandle, OfxPropertySetHandle*) noexcept;
        static OfxStatus set_string(OfxPropertySetHandle, const char*, int, const char*) noexcept;
        static OfxStatus set_int(OfxPropertySetHandle, const char*, int, int) noexcept;
        static OfxStatus get_string(OfxPropertySetHandle, const char*, int, char**) noexcept;
        static OfxStatus set_double(OfxPropertySetHandle, const char*, int, double) noexcept;
        static OfxStatus define_clip(OfxImageEffectHandle, const char*, OfxPropertySetHandle*) noexcept;
        static OfxStatus define_param(OfxParamSetHandle, const char*, const char*, OfxPropertySetHandle*) noexcept;
        static OfxStatus get_dimension(OfxPropertySetHandle, const char*, int*) noexcept;
    };
} // namespace ofx_test
