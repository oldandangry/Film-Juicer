#include "instance_host.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "ofxImageEffectExt.h"
#include "ofxMemory.h"
#include "ofxMessage.h"
#include "ofxMultiThread.h"
#include "ofxParamExt.h"
#include "ofxParametricParam.h"
#include "ofxOpenGLRender.h"
#include "ofxProperty.h"

namespace ofx_test {
    struct InstanceHost::Impl {
        struct Bag {
            Bag(Impl* owner, std::string name) : owner(owner), name(std::move(name)) {}
            ~Bag() = default;
            Bag(const Bag&) = delete;
            Bag& operator=(const Bag&) = delete;
            Impl* owner;
            std::string name;
            std::map<std::string, std::vector<InstanceValue>> properties;
            std::string scope;
        };
        struct Param {
            Param(Impl* owner, const std::string& name, InstanceParamKind kind)
                : bag(owner, name), presentation(owner, name + ".presentation"), kind(kind) {}
            ~Param() = default;
            Param(const Param&) = delete;
            Param& operator=(const Param&) = delete;
            Bag bag;
            Bag presentation;
            InstanceParamKind kind;
            std::vector<InstanceValue> values;
            std::map<OfxTime, std::vector<InstanceValue>> timedValues;
        };
        struct Clip {
            Clip(Impl* owner, std::string name) : bag(owner, std::move(name)) {
                bag.properties[kOfxImageEffectPropPixelDepth] = {std::string(kOfxBitDepthFloat)};
                bag.properties[kOfxImageEffectPropSupportedComponents] = {std::string(kOfxImageComponentRGBA)};
                bag.properties[kOfxImageEffectPropFrameRate] = {24.0};
                imageProperties[kOfxImagePropData] = {static_cast<void*>(nullptr)};
                imageProperties[kOfxImagePropBounds] = {0, 0, 0, 0};
                imageProperties[kOfxImagePropRowBytes] = {0};
                imageProperties[kOfxImageEffectPropPixelDepth] = {std::string(kOfxBitDepthFloat)};
                imageProperties[kOfxImageEffectPropComponents] = {std::string(kOfxImageComponentRGBA)};
                imageProperties[kOfxImageEffectPropPreMultiplication] = {std::string("OfxImageAlphaUnPremultiplied")};
                imageProperties[kOfxImagePropField] = {std::string(kOfxImageFieldNone)};
                imageProperties[kOfxImagePropUniqueIdentifier] = {std::string("instance-host-image")};
                imageProperties[kOfxImagePropRegionOfDefinition] = {0, 0, 0, 0};
                imageProperties[kOfxImageEffectPropRenderScale] = {1.0, 1.0};
                imageProperties[kOfxImagePropPixelAspectRatio] = {1.0};
            }
            ~Clip() = default;
            Clip(const Clip&) = delete;
            Clip& operator=(const Clip&) = delete;
            Bag bag;
            OfxRectD region{0.0, 0.0, 0.0, 0.0};
            OfxStatus imageStatus = kOfxStatOK;
            OfxStatus releaseStatus = kOfxStatOK;
            bool imageAvailable = true;
            std::size_t releases = 0;
            std::map<std::string, std::vector<InstanceValue>> imageProperties;
            struct Image {
                Image(Impl* owner, std::string name) : bag(owner, std::move(name)) {}
                Bag bag;
                std::string clipName;
            };
            std::vector<std::unique_ptr<Image>> images;
        };
        struct Effect {
            Effect(Impl* owner, const std::string& name) : bag(owner, name), paramSet(owner, name + ".params") {}
            ~Effect() = default;
            Effect(const Effect&) = delete;
            Effect& operator=(const Effect&) = delete;
            Bag bag;
            Bag paramSet;
            std::map<std::string, std::unique_ptr<Param>> params;
            std::map<std::string, std::unique_ptr<Clip>> clips;
        };
        OfxHost host{};
        OfxPropertySuiteV1 property{};
        OfxImageEffectSuiteV1 effectSuite{};
        OfxParameterSuiteV1 paramSuite{};
        OfxMessageSuiteV1 message{};
        OfxMemorySuiteV1 memory{};
        OfxMultiThreadSuiteV1 threads{};
        Bag hostBag{this, "host"}, context{this, "context"}, action{this, "action"}, output{this, "output"};
        std::vector<std::unique_ptr<Bag>> changes;
        Effect descriptor{this, "descriptor"};
        std::vector<std::unique_ptr<Effect>> effects;
        using Lock = std::unique_lock<std::mutex>;
        std::mutex mutex;
        std::vector<InstanceCall> trace;
        std::vector<InstanceParameterRead> parameterReads;
        std::string failOperation, reentryOperation, nullOperation;
        OfxStatus failStatus = kOfxStatOK;
        int failRemaining = 1;
        int nullRemaining = 1;
        std::function<void()> reentry;
        std::function<int()> abortCallback;
        std::function<void(std::string_view)> imageReleaseObserver;
        std::function<OfxStatus(std::string_view, std::string_view, std::string_view)> messageCallback;
        std::atomic<bool> error = false;
        bool failAfterStore = false;
        bool returnFailedString = false;
        bool reuseStringStorage = false;
        bool stringStorageUsed = false;
        bool abortRequested = false;
        std::size_t stringReuses = 0;

        static Bag& bag(void* p) {
            return *reinterpret_cast<Bag*>(p);
        }
        static Effect& effect(void* p) {
            return *reinterpret_cast<Effect*>(p);
        }
        static Param& param(void* p) {
            return *reinterpret_cast<Param*>(p);
        }
        static Clip& clip(void* p) {
            return *reinterpret_cast<Clip*>(p);
        }
        static Impl& owner(void* p) {
            return *bag(p).owner;
        }
        template <class F>
        static auto call_unlocked(Lock& lock, const F& callback) {
            lock.unlock();
            if constexpr (std::is_void_v<std::invoke_result_t<F>>) {
                callback();
                lock.lock();
            } else {
                const auto result = callback();
                lock.lock();
                return result;
            }
        }

        OfxStatus record(Lock& lock, InstanceCall call, std::string_view scope = {}, bool* storeFailure = nullptr, InstanceParameterRead* read = nullptr) {
            call.scope = scope;
            const std::string operation = call.operation;
            const std::string qualified = operation + "/" + call.property;
            const std::string targeted = operation + "/" + call.target;
            OfxStatus result = call.status;
            if ((operation == failOperation || qualified == failOperation || targeted == failOperation) && --failRemaining == 0) {
                failOperation.clear();
                result = failStatus;
                if (storeFailure) {
                    *storeFailure = failAfterStore;
                }
                failAfterStore = false;
            }
            call.status = result;
            if (read) {
                read->order = trace.size();
                read->status = result;
                parameterReads.push_back(std::move(*read));
            }
            trace.push_back(std::move(call));
            if (operation == reentryOperation || qualified == reentryOperation || targeted == reentryOperation) {
                reentryOperation.clear();
                const auto callback = std::move(reentry);
                if (callback) {
                    call_unlocked(lock, callback);
                }
            }
            return result;
        }
        bool take_null(const std::string& operation) {
            if (nullOperation != operation || --nullRemaining != 0) {
                return false;
            }
            nullOperation.clear();
            return true;
        }
        static bool accepted(OfxStatus status) noexcept {
            return status == kOfxStatOK || status == kOfxStatReplyYes ||
                   status == kOfxStatReplyNo || status == kOfxStatReplyDefault;
        }
        template <class F>
        static OfxStatus guarded(Impl& self, const F& f) noexcept {
            try {
                Lock lock(self.mutex);
                return f(lock);
            } catch (...) {
                self.error = true;
                return kOfxStatFailed;
            }
        }
        static const char* type(InstanceParamKind kind) {
            switch (kind) {
                case InstanceParamKind::Double:
                    return kOfxParamTypeDouble;
                case InstanceParamKind::Boolean:
                    return kOfxParamTypeBoolean;
                case InstanceParamKind::Choice:
                    return kOfxParamTypeChoice;
                case InstanceParamKind::StringChoice:
                    return kOfxParamTypeStrChoice;
                case InstanceParamKind::Integer:
                    return kOfxParamTypeInteger;
                case InstanceParamKind::Double2D:
                    return kOfxParamTypeDouble2D;
                case InstanceParamKind::Double3D:
                    return kOfxParamTypeDouble3D;
                case InstanceParamKind::PushButton:
                    return kOfxParamTypePushButton;
            }
            throw std::runtime_error("unknown parameter kind");
        }
        static InstanceParamKind kind(const char* name) {
            for (auto entry : kInstanceParameters) {
                if (entry.name == name) {
                    return entry.kind;
                }
            }
            throw std::runtime_error("unexpected instance parameter");
        }
        static const void* fetch(OfxPropertySetHandle raw, const char* name, int version) noexcept {
            auto& self = owner(raw);
            try {
                Lock lock(self.mutex);
                if (self.record(lock, {"fetch", "host", name, version, {}, {}}) != kOfxStatOK) {
                    return nullptr;
                }
                if (version != 1) {
                    return nullptr;
                }
                if (!std::strcmp(name, kOfxPropertySuite)) {
                    return &self.property;
                }
                if (!std::strcmp(name, kOfxImageEffectSuite)) {
                    return &self.effectSuite;
                }
                if (!std::strcmp(name, kOfxParameterSuite)) {
                    return &self.paramSuite;
                }
                if (!std::strcmp(name, kOfxMessageSuite)) {
                    return &self.message;
                }
                if (!std::strcmp(name, kOfxMemorySuite)) {
                    return &self.memory;
                }
                if (!std::strcmp(name, kOfxMultiThreadSuite)) {
                    return &self.threads;
                }
                return nullptr;
            } catch (...) {
                self.error = true;
                return nullptr;
            }
        }
        static OfxStatus set(Lock& lock, Bag& b, const char* key, int index, InstanceValue value, const char* op) {
            if (!key || index < 0) {
                return kOfxStatErrBadIndex;
            }
            bool storeFailure = false;
            const auto status = b.owner->record(lock, {op, b.name, key, index, {value}, {}}, b.scope, &storeFailure);
            if (!accepted(status) && !storeFailure) {
                return status;
            }
            auto& values = b.properties[key];
            if (values.size() <= static_cast<std::size_t>(index)) {
                values.resize(static_cast<std::size_t>(index) + 1, value);
            }
            values[static_cast<std::size_t>(index)] = std::move(value);
            return status;
        }
        template <class T>
        static OfxStatus get(Lock& lock, Bag& b, const char* key, int index, T* out, const char* op) {
            if (!key || !out || index < 0) {
                return kOfxStatErrBadIndex;
            }
            auto status = b.owner->record(lock, {op, b.name, key, index, {}, {}}, b.scope);
            if (!accepted(status)) {
                return status;
            }
            auto found = b.properties.find(key);
            if (found == b.properties.end()) {
                return kOfxStatErrUnknown;
            }
            if (static_cast<std::size_t>(index) >= found->second.size()) {
                return kOfxStatErrBadIndex;
            }
            auto* value = std::get_if<T>(&found->second[static_cast<std::size_t>(index)]);
            if (!value) {
                return kOfxStatErrValue;
            }
            *out = *value;
            return status;
        }
#define PROP_SET(NAME, TYPE, VALUE)                                                        \
    static OfxStatus NAME(OfxPropertySetHandle h, const char* n, int i, TYPE v) noexcept { \
        if (!h) {                                                                          \
            return kOfxStatErrBadHandle;                                                   \
        }                                                                                  \
        auto& b = bag(h);                                                                  \
        return guarded(*b.owner, [&](Lock& lock) {                                         \
            return set(lock, b, n, i, VALUE, #NAME);                                       \
        });                                                                                \
    }
        PROP_SET(set_int, int, v)
        PROP_SET(set_double, double, v)
        PROP_SET(set_pointer, void*, v)
        PROP_SET(set_string, const char*, std::string(v ? v : ""))
#undef PROP_SET
#define PROP_GET(NAME, TYPE)                                                                \
    static OfxStatus NAME(OfxPropertySetHandle h, const char* n, int i, TYPE* v) noexcept { \
        if (!h) {                                                                           \
            return kOfxStatErrBadHandle;                                                    \
        }                                                                                   \
        auto& b = bag(h);                                                                   \
        return guarded(*b.owner, [&](Lock& lock) {                                          \
            return get(lock, b, n, i, v, #NAME);                                            \
        });                                                                                 \
    }
        PROP_GET(get_int, int)
        PROP_GET(get_double, double)
        PROP_GET(get_pointer, void*)
#undef PROP_GET
        static OfxStatus get_string(OfxPropertySetHandle h, const char* n, int i, char** out) noexcept {
            if (!h) {
                return kOfxStatErrBadHandle;
            }
            auto& b = bag(h);
            return guarded(*b.owner, [&](Lock& lock) {
                auto status = b.owner->record(lock, {"get_string", b.name, n, i, {}, {}}, b.scope);
                const bool returnValue = b.owner->returnFailedString && std::strcmp(n, kOfxParamPropHint) == 0;
                if (returnValue) {
                    b.owner->returnFailedString = false;
                }
                if (!accepted(status) && !returnValue) {
                    return status;
                }
                if (b.owner->take_null(std::string("get_string/") + n)) {
                    *out = nullptr;
                    return status;
                }
                auto it = b.properties.find(n);
                if (it == b.properties.end()) {
                    return kOfxStatErrUnknown;
                }
                if (i < 0 || static_cast<std::size_t>(i) >= it->second.size()) {
                    return kOfxStatErrBadIndex;
                }
                auto* value = std::get_if<std::string>(&it->second[static_cast<std::size_t>(i)]);
                if (!value) {
                    return kOfxStatErrValue;
                }
                *out = value->data();
                return status;
            });
        }
        template <class T, class F>
        static OfxStatus array_get(OfxPropertySetHandle h, const char* n, int count, T* values, F getOne) noexcept {
            for (int i = 0; i < count; ++i) {
                auto status = getOne(h, n, i, &values[i]);
                if (!accepted(status)) {
                    return status;
                }
            }
            return kOfxStatOK;
        }
        template <class T, class F>
        static OfxStatus array_set(OfxPropertySetHandle h, const char* n, int count, const T* values, F setOne) noexcept {
            for (int i = 0; i < count; ++i) {
                auto status = setOne(h, n, i, values[i]);
                if (!accepted(status)) {
                    return status;
                }
            }
            return kOfxStatOK;
        }
#define ARRAY_PROP(NAME, TYPE)                                                                                       \
    static OfxStatus get_##NAME##_n(OfxPropertySetHandle h, const char* n, int count, TYPE* values) noexcept {       \
        return array_get(h, n, count, values, get_##NAME);                                                           \
    }                                                                                                                \
    static OfxStatus set_##NAME##_n(OfxPropertySetHandle h, const char* n, int count, const TYPE* values) noexcept { \
        return array_set(h, n, count, values, set_##NAME);                                                           \
    }
        ARRAY_PROP(int, int)
        ARRAY_PROP(double, double)
#undef ARRAY_PROP
        static OfxStatus reset(OfxPropertySetHandle h, const char* n) noexcept {
            if (!h) {
                return kOfxStatErrBadHandle;
            }
            auto& b = bag(h);
            return guarded(*b.owner, [&](Lock& lock) {
                auto status = b.owner->record(lock, {"reset", b.name, n, 0, {}, {}}, b.scope);
                if (accepted(status)) {
                    b.properties.erase(n);
                }
                return status;
            });
        }
        static OfxStatus dimension(OfxPropertySetHandle h, const char* n, int* out) noexcept {
            if (!h) {
                return kOfxStatErrBadHandle;
            }
            auto& b = bag(h);
            return guarded(*b.owner, [&](Lock& lock) {
                auto status = b.owner->record(lock, {"dimension", b.name, n, 0, {}, {}}, b.scope);
                if (!accepted(status)) {
                    return status;
                }
                auto it = b.properties.find(n);
                if (it == b.properties.end()) {
                    if (std::strcmp(n, kOfxParamPropChoiceOption) == 0 || std::strcmp(n, kOfxParamPropChoiceEnum) == 0) {
                        *out = 0;
                        return kOfxStatOK;
                    }
                    return kOfxStatErrUnknown;
                }
                *out = static_cast<int>(it->second.size());
                return status;
            });
        }
        static OfxStatus effect_props(OfxImageEffectHandle h, OfxPropertySetHandle* out) noexcept {
            if (!h) {
                return kOfxStatErrBadHandle;
            }
            auto& e = effect(h);
            return guarded(*e.bag.owner, [&](Lock& lock) {
                auto status = e.bag.owner->record(lock, {"effect_properties", e.bag.name, {}, 0, {}, {}});
                const bool null = e.bag.owner->take_null("effect_properties");
                *out = null ? nullptr : reinterpret_cast<OfxPropertySetHandle>(&e.bag);
                return status;
            });
        }
        static OfxStatus effect_params(OfxImageEffectHandle h, OfxParamSetHandle* out) noexcept {
            if (!h) {
                return kOfxStatErrBadHandle;
            }
            auto& e = effect(h);
            return guarded(*e.bag.owner, [&](Lock& lock) {
                auto status = e.bag.owner->record(lock, {"param_set", e.bag.name, {}, 0, {}, {}});
                const bool null = e.bag.owner->take_null("param_set");
                *out = null ? nullptr : reinterpret_cast<OfxParamSetHandle>(&e.paramSet);
                return status;
            });
        }
        Effect& effect_for_set(Bag& set) {
            if (&descriptor.paramSet == &set) {
                return descriptor;
            }
            for (auto& e : effects) {
                if (&e->paramSet == &set) {
                    return *e;
                }
            }
            throw std::runtime_error("unknown parameter set");
        }
        static OfxStatus clip_define(OfxImageEffectHandle h, const char* n, OfxPropertySetHandle* out) noexcept {
            if (!h) {
                return kOfxStatErrBadHandle;
            }
            auto& e = effect(h);
            return guarded(*e.bag.owner, [&](Lock& lock) {
                auto status = e.bag.owner->record(lock, {"clip_define", e.bag.name, n, 0, {}, {}});
                if (!accepted(status)) {
                    return status;
                }
                auto c = std::make_unique<Clip>(e.bag.owner, n);
                c->bag.properties[kOfxPropType] = {std::string(kOfxTypeClip)};
                c->bag.properties[kOfxImageClipPropOptional] = {1};
                c->bag.properties[kOfxImageEffectPropSupportedComponents] = {};
                auto* ptr = c.get();
                e.clips.emplace(n, std::move(c));
                *out = reinterpret_cast<OfxPropertySetHandle>(&ptr->bag);
                return status;
            });
        }
        static OfxStatus param_define(OfxParamSetHandle h, const char* t, const char* n, OfxPropertySetHandle* out) noexcept {
            if (!h) {
                return kOfxStatErrBadHandle;
            }
            auto& b = bag(h);
            return guarded(*b.owner, [&](Lock& lock) {
                auto status = b.owner->record(lock, {"param_define", b.name, n, 0, {std::string(t)}, {}});
                if (!accepted(status)) {
                    return status;
                }
                auto& e = b.owner->effect_for_set(b);
                auto p = std::make_unique<Param>(b.owner, n, InstanceParamKind::Double);
                p->bag.properties[kOfxPropType] = {std::string(kOfxTypeParameter)};
                p->bag.scope = b.scope;
                p->bag.properties[kOfxParamPropType] = {std::string(t)};
                p->bag.properties[kOfxParamPropEnabled] = {1};
                p->bag.properties[kOfxParamPropSecret] = {0};
                p->bag.properties[kOfxParamPropAnimates] = {1};
                p->bag.properties[kOfxParamPropChoiceOption] = {};
                p->bag.properties[kOfxParamPropChoiceEnum] = {};
                p->bag.properties[kOfxParamPropPageChild] = {};
                auto* ptr = p.get();
                e.params.emplace(n, std::move(p));
                *out = reinterpret_cast<OfxPropertySetHandle>(&ptr->bag);
                return status;
            });
        }
        static OfxStatus param_set_props(OfxParamSetHandle h, OfxPropertySetHandle* out) noexcept {
            if (!h || !out) {
                return kOfxStatErrBadHandle;
            }
            auto& b = bag(h);
            return guarded(*b.owner, [&](Lock& lock) {
                auto status = b.owner->record(lock, {"param_set_properties", b.name, {}, 0, {}, {}}, b.scope);
                if (!accepted(status)) {
                    return status;
                }
                *out = b.owner->take_null("param_set_properties") ? nullptr : reinterpret_cast<OfxPropertySetHandle>(h);
                return status;
            });
        }
        static OfxStatus clip_handle(OfxImageEffectHandle h, const char* n, OfxImageClipHandle* out, OfxPropertySetHandle* props) noexcept {
            if (!h) {
                return kOfxStatErrBadHandle;
            }
            auto& e = effect(h);
            return guarded(*e.bag.owner, [&](Lock& lock) {
                auto status = e.bag.owner->record(lock, {"clip_handle", e.bag.name, n, 0, {}, {}});
                if (!accepted(status)) {
                    return status;
                }
                auto it = e.clips.find(n);
                if (it == e.clips.end()) {
                    return kOfxStatErrUnknown;
                }
                const bool null = e.bag.owner->take_null("clip_handle/" + std::string(n));
                *out = null ? nullptr : reinterpret_cast<OfxImageClipHandle>(it->second.get());
                if (props) {
                    *props = null ? nullptr : reinterpret_cast<OfxPropertySetHandle>(&it->second->bag);
                }
                return status;
            });
        }
        static OfxStatus param_handle(OfxParamSetHandle h, const char* n, OfxParamHandle* out, OfxPropertySetHandle* props) noexcept {
            if (!h) {
                return kOfxStatErrBadHandle;
            }
            auto& b = bag(h);
            return guarded(*b.owner, [&](Lock& lock) {
                auto status = b.owner->record(lock, {"param_handle", b.name, n, 0, {}, {}});
                if (!accepted(status)) {
                    return status;
                }
                auto& e = b.owner->effect_for_set(b);
                auto it = e.params.find(n);
                if (it == e.params.end()) {
                    return kOfxStatErrUnknown;
                }
                const bool null = b.owner->take_null("param_handle/" + std::string(n));
                *out = null ? nullptr : reinterpret_cast<OfxParamHandle>(it->second.get());
                if (props) {
                    *props = null ? nullptr : reinterpret_cast<OfxPropertySetHandle>(&it->second->bag);
                }
                return status;
            });
        }
        static OfxStatus param_props(OfxParamHandle h, OfxPropertySetHandle* out) noexcept {
            if (!h || !out) {
                return kOfxStatErrBadHandle;
            }
            auto& p = param(h);
            return guarded(*p.bag.owner, [&](Lock& lock) {
                auto status = p.bag.owner->record(lock, {"param_properties", p.bag.name, {}, 0, {}, {}}, p.bag.scope);
                if (!accepted(status)) {
                    return status;
                }
                const bool null = p.bag.owner->take_null("param_properties/" + p.bag.name);
                *out = null ? nullptr : reinterpret_cast<OfxPropertySetHandle>(&p.presentation);
                return status;
            });
        }
        static OfxStatus clip_props(OfxImageClipHandle h, OfxPropertySetHandle* out) noexcept {
            if (!h || !out) {
                return kOfxStatErrBadHandle;
            }
            *out = reinterpret_cast<OfxPropertySetHandle>(&clip(h).bag);
            return kOfxStatOK;
        }
        static OfxStatus clip_get_image(OfxImageClipHandle raw, OfxTime time, const OfxRectD* region, OfxPropertySetHandle* out) noexcept {
            if (!raw || !out) {
                return kOfxStatErrBadHandle;
            }
            auto& c = clip(raw);
            return guarded(*c.bag.owner, [&](Lock& lock) {
                std::vector<InstanceValue> values{time};
                if (region) {
                    values.insert(values.end(), {region->x1, region->y1, region->x2, region->y2});
                }
                const auto callIndex = c.bag.owner->trace.size();
                const auto injected = c.bag.owner->record(lock, {"clip_get_image", c.bag.name, {}, 0, values, c.bag.scope});
                if (!accepted(injected)) {
                    *out = nullptr;
                    return injected;
                }
                if (!accepted(c.imageStatus) || !c.imageAvailable) {
                    *out = nullptr;
                    c.bag.owner->trace[callIndex].status = !c.imageAvailable && accepted(c.imageStatus)
                                                               ? kOfxStatFailed
                                                               : c.imageStatus;
                    return c.bag.owner->trace[callIndex].status;
                }
                auto image = std::make_unique<Clip::Image>(c.bag.owner, c.bag.name + ".image." + std::to_string(c.images.size()));
                image->clipName = c.bag.name;
                image->bag.scope = c.bag.scope;
                image->bag.properties = c.imageProperties;
                auto* ptr = image.get();
                c.images.push_back(std::move(image));
                *out = reinterpret_cast<OfxPropertySetHandle>(&ptr->bag);
                c.bag.owner->trace[callIndex].status = c.imageStatus;
                return c.imageStatus;
            });
        }
        static OfxStatus clip_release_image(OfxPropertySetHandle raw) noexcept {
            if (!raw) {
                return kOfxStatErrBadHandle;
            }
            auto& b = bag(raw);
            return guarded(*b.owner, [&](Lock& lock) {
                const auto separator = b.name.find(".image.");
                if (b.owner->imageReleaseObserver && separator != std::string::npos) {
                    const auto observer = b.owner->imageReleaseObserver;
                    call_unlocked(lock, [&] {
                        observer(std::string_view(b.name).substr(0, separator));
                    });
                }
                const auto callIndex = b.owner->trace.size();
                const auto injected = b.owner->record(lock, {"clip_release_image", b.name, {}, 0, {}, b.scope});
                if (separator != std::string::npos) {
                    const auto clipName = b.name.substr(0, separator);
                    for (auto& e : b.owner->effects) {
                        if (e->bag.name != b.scope) {
                            continue;
                        }
                        auto found = e->clips.find(clipName);
                        if (found != e->clips.end()) {
                            ++found->second->releases;
                            if (injected == kOfxStatOK && found->second->releaseStatus != kOfxStatOK) {
                                b.owner->trace[callIndex].status = found->second->releaseStatus;
                                return found->second->releaseStatus;
                            }
                            break;
                        }
                    }
                }
                return injected;
            });
        }
        static OfxStatus clip_region(OfxImageClipHandle raw, OfxTime time, OfxRectD* out) noexcept {
            if (!raw || !out) {
                return kOfxStatErrBadHandle;
            }
            auto& c = clip(raw);
            return guarded(*c.bag.owner, [&](Lock& lock) {
                const auto callIndex = c.bag.owner->trace.size();
                auto status = c.bag.owner->record(lock, {"clip_get_region", c.bag.name, {}, 0, {time}, c.bag.scope});
                if (!accepted(status)) {
                    return status;
                }
                *out = c.region;
                c.bag.owner->trace[callIndex].values.insert(c.bag.owner->trace[callIndex].values.end(), {out->x1, out->y1, out->x2, out->y2});
                return status;
            });
        }
        static int abort(OfxImageEffectHandle raw) noexcept {
            if (!raw) {
                return 1;
            }
            auto& e = effect(raw);
            try {
                Lock lock(e.bag.owner->mutex);
                const auto callback = e.bag.owner->abortCallback;
                const int value = callback ? call_unlocked(lock, callback) : static_cast<int>(e.bag.owner->abortRequested);
                const auto status = e.bag.owner->record(lock, {"abort", e.bag.name, {}, 0, {value}, {}});
                return accepted(status) ? value : 1;
            } catch (...) {
                e.bag.owner->error = true;
                return 1;
            }
        }
        static OfxStatus read_value(Lock& lock, Param& p, va_list args, std::optional<OfxTime> time) {
            auto& owner = *p.bag.owner;
            const auto timed = time ? p.timedValues.find(*time) : p.timedValues.end();
            const auto values = timed != p.timedValues.end() ? timed->second : p.values;
            InstanceParameterRead read{0, p.bag.name, p.kind, time, kOfxStatOK, values};
            auto legacyValues = values;
            if (time) {
                legacyValues.insert(legacyValues.begin(), *time);
            }
            const char* operation = time ? "param_get_time" : "param_get";
            static thread_local std::array<char, 4096> reusedString;
            OfxStatus initialStatus = kOfxStatOK;
            if (p.kind == InstanceParamKind::PushButton) {
                initialStatus = kOfxStatErrUnsupported;
            } else if (p.kind == InstanceParamKind::StringChoice && owner.reuseStringStorage &&
                       std::get<std::string>(values.at(0)).size() >= reusedString.size()) {
                initialStatus = kOfxStatErrValue;
            }
            const bool reuseStringStorage = owner.reuseStringStorage;
            const auto status = owner.record(lock, {operation, p.bag.name, {}, 0, std::move(legacyValues), {}, initialStatus}, p.bag.scope, nullptr, &read);
            if (!accepted(status)) {
                return status;
            }
            switch (p.kind) {
                case InstanceParamKind::Double:
                case InstanceParamKind::Double2D:
                case InstanceParamKind::Double3D:
                    for (const auto& value : values) {
                        *va_arg(args, double*) = std::get<double>(value);
                    }
                    break;
                case InstanceParamKind::StringChoice: {
                    const auto& value = std::get<std::string>(values.at(0));
                    // A nested getter can finish first. Publish this call's own string
                    // afterwards, in storage that remains live for the caller's copy.
                    if (reuseStringStorage) {
                        if (owner.stringStorageUsed) {
                            ++owner.stringReuses;
                        }
                        std::memcpy(reusedString.data(), value.c_str(), value.size() + 1);
                        owner.stringStorageUsed = true;
                        *va_arg(args, char**) = reusedString.data();
                    } else {
                        static thread_local std::string storage;
                        storage = value;
                        *va_arg(args, char**) = storage.data();
                    }
                    break;
                }
                case InstanceParamKind::Boolean:
                case InstanceParamKind::Choice:
                case InstanceParamKind::Integer:
                    *va_arg(args, int*) = std::get<int>(values.at(0));
                    break;
                case InstanceParamKind::PushButton:
                    return kOfxStatErrUnsupported;
            }
            return status;
        }
        static OfxStatus write_value(Lock& lock, Param& p, va_list args, std::optional<OfxTime> time) {
            std::vector<InstanceValue> values;
            switch (p.kind) {
                case InstanceParamKind::Double:
                    values.emplace_back(va_arg(args, double));
                    break;
                case InstanceParamKind::Double2D:
                    values.emplace_back(va_arg(args, double));
                    values.emplace_back(va_arg(args, double));
                    break;
                case InstanceParamKind::Double3D:
                    values.emplace_back(va_arg(args, double));
                    values.emplace_back(va_arg(args, double));
                    values.emplace_back(va_arg(args, double));
                    break;
                case InstanceParamKind::StringChoice: {
                    const auto* s = va_arg(args, const char*);
                    values.emplace_back(std::string(s ? s : ""));
                    break;
                }
                case InstanceParamKind::Boolean:
                case InstanceParamKind::Choice:
                case InstanceParamKind::Integer:
                    values.emplace_back(va_arg(args, int));
                    break;
                case InstanceParamKind::PushButton:
                    return kOfxStatErrUnsupported;
            }
            auto traceValues = values;
            if (time) {
                traceValues.insert(traceValues.begin(), *time);
            }
            const char* operation = time ? "param_set_time" : "param_set";
            bool storeFailure = false;
            const auto status = p.bag.owner->record(lock, {operation, p.bag.name, {}, 0, std::move(traceValues), {}}, p.bag.scope, &storeFailure);
            if (accepted(status) || storeFailure) {
                if (time) {
                    p.timedValues.insert_or_assign(*time, std::move(values));
                } else {
                    p.values = std::move(values);
                }
            }
            return status;
        }
        static OfxStatus param_get(OfxParamHandle h, ...) noexcept {
            if (!h) {
                return kOfxStatErrBadHandle;
            }
            auto& p = param(h);
            va_list args;
            va_start(args, h);
            auto status = guarded(*p.bag.owner, [&](Lock& lock) {
                return read_value(lock, p, args, std::nullopt);
            });
            va_end(args);
            return status;
        }
        static OfxStatus param_get_time(OfxParamHandle h, OfxTime time, ...) noexcept {
            if (!h) {
                return kOfxStatErrBadHandle;
            }
            auto& p = param(h);
            va_list args;
            va_start(args, time);
            auto status = guarded(*p.bag.owner, [&](Lock& lock) {
                return read_value(lock, p, args, time);
            });
            va_end(args);
            return status;
        }
        static OfxStatus param_set(OfxParamHandle h, ...) noexcept {
            if (!h) {
                return kOfxStatErrBadHandle;
            }
            auto& p = param(h);
            va_list args;
            va_start(args, h);
            auto status = guarded(*p.bag.owner, [&](Lock& lock) {
                return write_value(lock, p, args, std::nullopt);
            });
            va_end(args);
            return status;
        }
        static OfxStatus param_set_time(OfxParamHandle h, OfxTime time, ...) noexcept {
            if (!h) {
                return kOfxStatErrBadHandle;
            }
            auto& p = param(h);
            va_list args;
            va_start(args, time);
            auto status = guarded(*p.bag.owner, [&](Lock& lock) {
                return write_value(lock, p, args, time);
            });
            va_end(args);
            return status;
        }
        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): OFX mandates this variadic callback signature.
        static OfxStatus host_message(void* raw, const char* messageType, const char* messageId, const char* messageFormat, ...) noexcept {
            if (!raw || !messageFormat) {
                return kOfxStatErrBadHandle;
            }
            auto& e = effect(raw);
            va_list args;
            va_start(args, messageFormat);
            const OfxStatus status = guarded(*e.bag.owner, [&](Lock& lock) {
                va_list copy;
                va_copy(copy, args);
                const int size = std::vsnprintf(nullptr, 0, messageFormat, copy);
                va_end(copy);
                if (size < 0) {
                    return kOfxStatFailed;
                }
                std::vector<char> text(static_cast<std::size_t>(size) + 1);
                std::vsnprintf(text.data(), text.size(), messageFormat, args);
                const auto result = e.bag.owner->record(lock, {"message", e.bag.name, messageType ? messageType : "", 0, {std::string(messageId ? messageId : ""), std::string(text.data())}, {}});
                if (!accepted(result) || !e.bag.owner->messageCallback) {
                    return result;
                }
                const auto callback = e.bag.owner->messageCallback;
                return call_unlocked(lock, [&] {
                    return callback(messageType ? messageType : "", messageId ? messageId : "", text.data());
                });
            });
            va_end(args);
            return status;
        }
        Impl() {
            message.message = host_message;
            host.host = reinterpret_cast<OfxPropertySetHandle>(&hostBag);
            host.fetchSuite = fetch;
            property.propSetInt = set_int;
            property.propSetDouble = set_double;
            property.propSetString = set_string;
            property.propSetPointer = set_pointer;
            property.propSetIntN = set_int_n;
            property.propSetDoubleN = set_double_n;
            property.propGetIntN = get_int_n;
            property.propGetDoubleN = get_double_n;
            property.propReset = reset;
            property.propGetInt = get_int;
            property.propGetDouble = get_double;
            property.propGetString = get_string;
            property.propGetPointer = get_pointer;
            property.propGetDimension = dimension;
            effectSuite.getPropertySet = effect_props;
            effectSuite.getParamSet = effect_params;
            effectSuite.clipDefine = clip_define;
            effectSuite.clipGetHandle = clip_handle;
            effectSuite.clipGetPropertySet = clip_props;
            effectSuite.clipGetImage = clip_get_image;
            effectSuite.clipReleaseImage = clip_release_image;
            effectSuite.clipGetRegionOfDefinition = clip_region;
            effectSuite.abort = abort;
            paramSuite.paramDefine = param_define;
            paramSuite.paramSetGetPropertySet = param_set_props;
            paramSuite.paramGetHandle = param_handle;
            paramSuite.paramGetPropertySet = param_props;
            paramSuite.paramGetValue = param_get;
            paramSuite.paramGetValueAtTime = param_get_time;
            paramSuite.paramSetValue = param_set;
            paramSuite.paramSetValueAtTime = param_set_time;
            auto& h = hostBag.properties;
            h[kOfxPropType] = {std::string(kOfxTypeImageEffectHost)};
            h[kOfxPropName] = {std::string("FilmJuicerInstanceHost")};
            h[kOfxPropLabel] = {std::string("FilmJuicerInstanceHost")};
            h[kOfxPropVersionLabel] = {std::string("1")};
            h[kOfxPropAPIVersion] = {1, 4};
            h[kOfxPropVersion] = {1, 0, 0};
            h[kOfxImageEffectPropSupportedContexts] = {std::string(kOfxImageEffectContextFilter)};
            h[kOfxImageEffectPropSupportedComponents] = {std::string(kOfxImageComponentRGBA)};
            h[kOfxImageEffectPropSupportedPixelDepths] = {std::string(kOfxBitDepthFloat)};
            h[kOfxImageEffectPropCudaRenderSupported] = {std::string("true")};
            h[kOfxImageEffectPropCudaStreamSupported] = {std::string("true")};
            h[kOfxImageEffectHostPropNativeOrigin] = {std::string(kOfxHostNativeOriginBottomLeft)};
            for (const char* n : {kOfxImageEffectPropOpenCLRenderSupported, kOfxImageEffectPropMetalRenderSupported, kOfxImageEffectPropOpenGLRenderSupported}) {
                h[n] = {std::string("false")};
            }
            for (const char* n : {kOfxImageEffectHostPropIsBackground, kOfxImageEffectPropSupportsOverlays, kOfxImageEffectPropSupportsTiles, kOfxImageEffectPropTemporalClipAccess, kOfxImageEffectPropSupportsMultipleClipDepths, kOfxImageEffectPropSupportsMultipleClipPARs, kOfxImageEffectPropSetableFrameRate, kOfxImageEffectPropSetableFielding, kOfxParamHostPropSupportsCustomInteract, kOfxParamHostPropSupportsCustomAnimation, kOfxParamHostPropMaxPages}) {
                h[n] = {0};
            }
            for (const char* n : {kOfxImageEffectPropSupportsMultiResolution, kOfxParamHostPropSupportsStringAnimation, kOfxParamHostPropSupportsChoiceAnimation, kOfxParamHostPropSupportsStrChoiceAnimation, kOfxParamHostPropSupportsBooleanAnimation}) {
                h[n] = {1};
            }
            h[kOfxParamHostPropSupportsParametricAnimation] = {0};
            h[kOfxImageEffectPropRenderQualityDraft] = {0};
            h[kOfxImageEffectInstancePropSequentialRender] = {0};
            h[kOfxPropHostOSHandle] = {static_cast<void*>(nullptr)};
            h[kOfxParamHostPropMaxParameters] = {1024};
            h[kOfxParamHostPropPageRowColumnCount] = {0, 0};
            context.properties[kOfxImageEffectPropContext] = {std::string(kOfxImageEffectContextFilter)};
            descriptor.bag.properties[kOfxPropType] = {std::string(kOfxTypeImageEffect)};
            descriptor.bag.properties[kOfxPluginPropFilePath] = {std::string("FilmJuicerInstanceHost")};
            descriptor.bag.properties[kOfxImageEffectPropSupportedContexts] = {};
            descriptor.bag.properties[kOfxImageEffectPropSupportedPixelDepths] = {};
            descriptor.bag.properties[kOfxImageEffectPropClipPreferencesSlaveParam] = {};
            descriptor.paramSet.properties[kOfxPluginPropParamPageOrder] = {};
        }
        Effect& add_effect() {
            const std::string effectName = "effect." + std::to_string(effects.size());
            auto e = std::make_unique<Effect>(this, effectName);
            e->bag.properties[kOfxPropType] = {std::string(kOfxTypeImageEffectInstance)};
            e->bag.properties[kOfxImageEffectPropContext] = {std::string(kOfxImageEffectContextFilter)};
            e->bag.properties[kOfxPropInstanceData] = {static_cast<void*>(nullptr)};
            std::vector<InstanceParamDefinition> parameters(kInstanceParameters.begin(), kInstanceParameters.end());
            for (auto entry : std::array{
                     InstanceParamDefinition{"GrainModel", InstanceParamKind::StringChoice},
                     InstanceParamDefinition{"FilmGrainAmountEv", InstanceParamKind::Double},
                     InstanceParamDefinition{"FilmGrainTexelPitchUm", InstanceParamKind::Double},
                     InstanceParamDefinition{"FilmGrainChromaFraction", InstanceParamKind::Double},
                     InstanceParamDefinition{"ScannerLutResolution", InstanceParamKind::Integer},
                 }) {
                if (descriptor.params.contains(std::string(entry.name))) {
                    parameters.push_back(entry);
                }
            }
            for (auto entry : parameters) {
                auto p = std::make_unique<Param>(this, std::string(entry.name), entry.kind);
                p->bag.scope = effectName;
                p->bag.properties[kOfxParamPropType] = {std::string(type(entry.kind))};
                p->bag.properties[kOfxParamPropEnabled] = {1};
                p->bag.properties[kOfxParamPropSecret] = {0};
                auto found = descriptor.params.find(std::string(entry.name));
                if (found != descriptor.params.end()) {
                    p->bag.properties = found->second->bag.properties;
                    auto d = found->second->bag.properties.find(kOfxParamPropDefault);
                    if (d != found->second->bag.properties.end()) {
                        p->values = d->second;
                    }
                }
                p->presentation.properties = p->bag.properties;
                p->presentation.scope = effectName;
                if (p->values.empty()) {
                    switch (entry.kind) {
                        case InstanceParamKind::Double:
                            p->values = {0.0};
                            break;
                        case InstanceParamKind::Double2D:
                            p->values = {0.0, 0.0};
                            break;
                        case InstanceParamKind::Double3D:
                            p->values = {0.0, 0.0, 0.0};
                            break;
                        case InstanceParamKind::StringChoice:
                            p->values = {std::string()};
                            break;
                        case InstanceParamKind::PushButton:
                            break;
                        default:
                            p->values = {0};
                            break;
                    }
                }
                e->params.emplace(std::string(entry.name), std::move(p));
            }
            for (auto name : kInstanceClips) {
                auto c = std::make_unique<Clip>(this, std::string(name));
                c->bag.scope = effectName;
                auto found = descriptor.clips.find(std::string(name));
                if (found != descriptor.clips.end()) {
                    c->bag.properties = found->second->bag.properties;
                }
                c->bag.properties[kOfxPropType] = {std::string(kOfxTypeClip)};
                c->bag.properties[kOfxPropName] = {std::string(name)};
                if (!c->bag.properties.contains(kOfxImageEffectPropPixelDepth)) {
                    c->bag.properties[kOfxImageEffectPropPixelDepth] = {std::string(kOfxBitDepthFloat)};
                }
                if (!c->bag.properties.contains(kOfxImageEffectPropSupportedComponents)) {
                    c->bag.properties[kOfxImageEffectPropSupportedComponents] = {std::string(kOfxImageComponentRGBA)};
                }
                if (!c->bag.properties.contains(kOfxImageEffectPropFrameRate)) {
                    c->bag.properties[kOfxImageEffectPropFrameRate] = {24.0};
                }
                e->clips.emplace(std::string(name), std::move(c));
            }
            auto* ptr = e.get();
            effects.push_back(std::move(e));
            return *ptr;
        }
    };
    InstanceHost::InstanceHost()
        : _impl(std::make_unique<Impl>()) {}
    InstanceHost::~InstanceHost() = default;
    OfxHost* InstanceHost::binding() noexcept {
        return &_impl->host;
    }
    OfxImageEffectHandle InstanceHost::descriptor_handle() noexcept {
        return reinterpret_cast<OfxImageEffectHandle>(&_impl->descriptor);
    }
    OfxPropertySetHandle InstanceHost::context_args() noexcept {
        return reinterpret_cast<OfxPropertySetHandle>(&_impl->context);
    }
    OfxPropertySetHandle InstanceHost::action_args() noexcept {
        return reinterpret_cast<OfxPropertySetHandle>(&_impl->action);
    }
    OfxPropertySetHandle InstanceHost::output_args() noexcept {
        return reinterpret_cast<OfxPropertySetHandle>(&_impl->output);
    }
    OfxImageEffectHandle InstanceHost::create_effect() {
        const std::scoped_lock lock(_impl->mutex);
        return reinterpret_cast<OfxImageEffectHandle>(&_impl->add_effect());
    }
    OfxPropertySetHandle InstanceHost::change_args(const InstanceChange& change, double time) {
        const std::scoped_lock lock(_impl->mutex);
        auto args = std::make_unique<Impl::Bag>(_impl.get(), "change");
        auto& p = args->properties;
        p[kOfxPropChangeReason] = {std::string(change.reason)};
        p[kOfxPropType] = {std::string(change.type)};
        p[kOfxPropName] = {std::string(change.name)};
        p[kOfxPropTime] = {time};
        p[kOfxImageEffectPropRenderScale] = {1.0, 1.0};
        auto* result = args.get();
        _impl->changes.push_back(std::move(args));
        return reinterpret_cast<OfxPropertySetHandle>(result);
    }
    void InstanceHost::set_property(OfxPropertySetHandle handle, std::string_view key, std::vector<InstanceValue> values) {
        const std::scoped_lock lock(_impl->mutex);
        if (!handle) {
            throw std::invalid_argument("property handle is null");
        }
        auto& properties = Impl::bag(handle).properties;
        if (values.empty()) {
            properties.erase(std::string(key));
        } else {
            properties[std::string(key)] = std::move(values);
        }
    }
    std::vector<InstanceValue> InstanceHost::property(OfxPropertySetHandle handle, std::string_view key) const {
        const std::scoped_lock lock(_impl->mutex);
        if (!handle) {
            throw std::invalid_argument("property handle is null");
        }
        const auto& properties = Impl::bag(handle).properties;
        auto found = properties.find(std::string(key));
        return found == properties.end() ? std::vector<InstanceValue>{} : found->second;
    }
    void InstanceHost::set_value(OfxImageEffectHandle effect, std::string_view name, std::vector<InstanceValue> values) {
        const std::scoped_lock lock(_impl->mutex);
        Impl::effect(effect).params.at(std::string(name))->values = std::move(values);
    }
    void InstanceHost::set_timed_value(OfxImageEffectHandle effect, std::string_view name, OfxTime time, std::vector<InstanceValue> values) {
        const std::scoped_lock lock(_impl->mutex);
        auto& param = *Impl::effect(effect).params.at(std::string(name));
        if (param.kind == InstanceParamKind::PushButton || values.size() != param.values.size()) {
            throw std::invalid_argument("timed value requires the parameter's readable type and arity");
        }
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (values[i].index() != param.values[i].index()) {
                throw std::invalid_argument("timed value has the wrong parameter type");
            }
        }
        param.timedValues.insert_or_assign(time, std::move(values));
    }
    void InstanceHost::set_timed_double(OfxImageEffectHandle effect, std::string_view name, TimedDouble key) {
        const std::scoped_lock lock(_impl->mutex);
        auto& param = *Impl::effect(effect).params.at(std::string(name));
        if (param.kind != InstanceParamKind::Double) {
            throw std::invalid_argument("timed value requires a scalar Double");
        }
        param.timedValues.insert_or_assign(key.time, std::vector<InstanceValue>{key.value});
    }
    std::vector<InstanceValue> InstanceHost::value(OfxImageEffectHandle effect, std::string_view name) const {
        const std::scoped_lock lock(_impl->mutex);
        return Impl::effect(effect).params.at(std::string(name))->values;
    }
    void InstanceHost::set_effect_property(OfxImageEffectHandle effect, std::string_view key, std::vector<InstanceValue> values) {
        const std::scoped_lock lock(_impl->mutex);
        Impl::effect(effect).bag.properties[std::string(key)] = std::move(values);
    }
    void InstanceHost::set_clip_property(OfxImageEffectHandle effect, std::string_view clipName, const char* key, std::vector<InstanceValue> values) {
        auto& clip = *Impl::effect(effect).clips.at(std::string(clipName));
        set_property(reinterpret_cast<OfxPropertySetHandle>(&clip.bag), key, std::move(values));
    }
    void InstanceHost::set_image_property(OfxImageEffectHandle effect, std::string_view clipName, const char* key, std::vector<InstanceValue> values) {
        const std::scoped_lock lock(_impl->mutex);
        auto& clip = *Impl::effect(effect).clips.at(std::string(clipName));
        clip.imageProperties[std::string(key)] = std::move(values);
    }
    void InstanceHost::set_clip_region(OfxImageEffectHandle effect, std::string_view clipName, OfxRectD bounds) {
        const std::scoped_lock lock(_impl->mutex);
        Impl::effect(effect).clips.at(std::string(clipName))->region = bounds;
    }
    void InstanceHost::set_image_available(OfxImageEffectHandle effect, std::string_view clipName, bool available) {
        const std::scoped_lock lock(_impl->mutex);
        Impl::effect(effect).clips.at(std::string(clipName))->imageAvailable = available;
    }
    void InstanceHost::set_image_get_status(OfxImageEffectHandle effect, std::string_view clipName, OfxStatus status) {
        const std::scoped_lock lock(_impl->mutex);
        Impl::effect(effect).clips.at(std::string(clipName))->imageStatus = status;
    }
    void InstanceHost::set_image_release_status(OfxImageEffectHandle effect, std::string_view clipName, OfxStatus status) {
        const std::scoped_lock lock(_impl->mutex);
        Impl::effect(effect).clips.at(std::string(clipName))->releaseStatus = status;
    }
    std::size_t InstanceHost::image_release_count(OfxImageEffectHandle effect, std::string_view clipName) const {
        const std::scoped_lock lock(_impl->mutex);
        return Impl::effect(effect).clips.at(std::string(clipName))->releases;
    }
    void InstanceHost::set_abort(bool abort) noexcept {
        const std::scoped_lock lock(_impl->mutex);
        _impl->abortRequested = abort;
    }
    void InstanceHost::observe_image_release(std::function<void(std::string_view)> observer) {
        const std::scoped_lock lock(_impl->mutex);
        _impl->imageReleaseObserver = std::move(observer);
    }

    std::function<int()> InstanceHost::set_abort_callback(std::function<int()> callback) {
        const std::scoped_lock lock(_impl->mutex);
        return std::exchange(_impl->abortCallback, std::move(callback));
    }
    std::function<OfxStatus(std::string_view, std::string_view, std::string_view)> InstanceHost::set_message_callback(
        std::function<OfxStatus(std::string_view, std::string_view, std::string_view)> callback) {
        const std::scoped_lock lock(_impl->mutex);
        return std::exchange(_impl->messageCallback, std::move(callback));
    }
    void InstanceHost::clear_calls() {
        const std::scoped_lock lock(_impl->mutex);
        _impl->trace.clear();
        _impl->parameterReads.clear();
    }
    const std::vector<InstanceCall>& InstanceHost::calls() const noexcept {
        return _impl->trace;
    }
    std::vector<InstanceParameterRead> InstanceHost::parameter_reads() const {
        const std::scoped_lock lock(_impl->mutex);
        return _impl->parameterReads;
    }
    bool InstanceHost::callback_error() const noexcept {
        return _impl->error;
    }
    void InstanceHost::fail_next(std::string operation, OfxStatus status) {
        const std::scoped_lock lock(_impl->mutex);
        _impl->failOperation = std::move(operation);
        _impl->failRemaining = 1;
        _impl->failStatus = status;
        _impl->failAfterStore = false;
    }
    void InstanceHost::store_then_fail_next(std::string operation, OfxStatus status) {
        const std::scoped_lock lock(_impl->mutex);
        _impl->failOperation = std::move(operation);
        _impl->failStatus = status;
        _impl->failRemaining = 1;
        _impl->failAfterStore = true;
    }
    void InstanceHost::null_next(std::string operation) {
        null_on_nth(std::move(operation), 1);
    }
    void InstanceHost::null_on_nth(std::string operation, int occurrence) {
        const std::scoped_lock lock(_impl->mutex);
        _impl->nullOperation = std::move(operation);
        _impl->nullRemaining = occurrence;
    }
    void InstanceHost::fail_on_nth(int occurrence, std::string operation, OfxStatus status) {
        const std::scoped_lock lock(_impl->mutex);
        _impl->failOperation = std::move(operation);
        _impl->failRemaining = occurrence;
        _impl->failStatus = status;
        _impl->failAfterStore = false;
    }
    void InstanceHost::set_parameter_type(OfxImageEffectHandle effect, std::string_view name, std::string type) {
        const std::scoped_lock lock(_impl->mutex);
        Impl::effect(effect).params.at(std::string(name))->bag.properties[kOfxParamPropType] = {std::move(type)};
    }
    void* InstanceHost::instance_data(OfxImageEffectHandle effect) const {
        const std::scoped_lock lock(_impl->mutex);
        return std::get<void*>(Impl::effect(effect).bag.properties.at(kOfxPropInstanceData).at(0));
    }
    void InstanceHost::set_parameter_presentation(OfxImageEffectHandle effect, std::string_view name, std::string_view property, std::vector<InstanceValue> values) {
        const std::scoped_lock lock(_impl->mutex);
        Impl::effect(effect).params.at(std::string(name))->presentation.properties[std::string(property)] = std::move(values);
    }
    void InstanceHost::reuse_string_getter_storage(bool enabled) noexcept {
        const std::scoped_lock lock(_impl->mutex);
        _impl->reuseStringStorage = enabled;
        _impl->stringStorageUsed = false;
        _impl->stringReuses = 0;
    }
    std::size_t InstanceHost::string_getter_reuses() const noexcept {
        const std::scoped_lock lock(_impl->mutex);
        return _impl->stringReuses;
    }
    void InstanceHost::return_string_on_failure_next(std::string operation, OfxStatus status) {
        const std::scoped_lock lock(_impl->mutex);
        _impl->failOperation = std::move(operation);
        _impl->failStatus = status;
        _impl->failRemaining = 1;
        _impl->returnFailedString = true;
    }
    void InstanceHost::set_effect_context(OfxImageEffectHandle effect, std::string context) {
        const std::scoped_lock lock(_impl->mutex);
        Impl::effect(effect).bag.properties[kOfxImageEffectPropContext] = {std::move(context)};
    }
    std::string InstanceHost::effect_scope(OfxImageEffectHandle effect) const {
        const std::scoped_lock lock(_impl->mutex);
        return Impl::effect(effect).bag.name;
    }
    void InstanceHost::reenter_next(std::string operation, std::function<void()> callback) {
        const std::scoped_lock lock(_impl->mutex);
        _impl->reentryOperation = std::move(operation);
        _impl->reentry = std::move(callback);
    }
} // namespace ofx_test
