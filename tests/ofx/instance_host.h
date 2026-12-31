#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "ofxImageEffect.h"
#include "ofxParam.h"

namespace ofx_test {
    enum class InstanceParamKind : std::uint8_t {
        Double,
        Boolean,
        Choice,
        StringChoice,
        Integer,
        Double2D,
        Double3D,
        PushButton
    };

    struct InstanceParamDefinition {
        std::string_view name;
        InstanceParamKind kind;
        bool operator==(const InstanceParamDefinition&) const = default;
    };

    inline constexpr std::array<std::string_view, 2> kPrintToneParameters{"PrintShadowCompression", "PrintHighlightCompression"};

    // Handle acquisition order follows the independent C++ constructor and later control additions.
    inline constexpr std::array<InstanceParamDefinition, 132> kInstanceParameters{{{"Exposure", InstanceParamKind::Double},
                                                                                   {"CameraAutoExposure", InstanceParamKind::Boolean},
                                                                                   {"CameraFilmFormatPreset", InstanceParamKind::Choice},
                                                                                   {"CameraFilmFormatMm", InstanceParamKind::Double},
                                                                                   {"CameraMeteringMethod", InstanceParamKind::Choice},
                                                                                   {"FilmProfileKey", InstanceParamKind::StringChoice},
                                                                                   {"SpectralUpsampling", InstanceParamKind::Choice},
                                                                                   {"PrintProfileKey", InstanceParamKind::StringChoice},
                                                                                   {"ReferenceIlluminant", InstanceParamKind::Choice},
                                                                                   {"EnlargerIlluminant", InstanceParamKind::Choice},
                                                                                   {"InputColorSpace", InstanceParamKind::Choice},
                                                                                   {"InputCctfDecoding", InstanceParamKind::Boolean},
                                                                                   {"InputCompression", InstanceParamKind::Boolean},
                                                                                   {"Hanatos2025AdaptationWindow", InstanceParamKind::Boolean},
                                                                                   {"Hanatos2025AdaptationSurface", InstanceParamKind::Boolean},
                                                                                   {"ScanRoute", InstanceParamKind::StringChoice},
                                                                                   {"FilmGammaFactor", InstanceParamKind::Double},
                                                                                   {"PrintGammaFactor", InstanceParamKind::Double},
                                                                                   {kPrintToneParameters[0], InstanceParamKind::Double},
                                                                                   {kPrintToneParameters[1], InstanceParamKind::Double},
                                                                                   {"OutputColorSpace", InstanceParamKind::Choice},
                                                                                   {"OutputCctfEncoding", InstanceParamKind::Boolean},
                                                                                   {"ClipOutput", InstanceParamKind::Boolean},
                                                                                   {"OutputGamutCompression", InstanceParamKind::Boolean},
                                                                                   {"CouplersActive", InstanceParamKind::Boolean},
                                                                                   {"CouplersAmount", InstanceParamKind::Double},
                                                                                   {"CouplersInhibitionSameLayer", InstanceParamKind::Double},
                                                                                   {"CouplersInhibitionInterlayer", InstanceParamKind::Double},
                                                                                   {"CouplersDiffusionSizeUm", InstanceParamKind::Double},
                                                                                   {"CouplersLangmuirDonorKRgb", InstanceParamKind::Double3D},
                                                                                   {"CouplersLangmuirReceiverKRgb", InstanceParamKind::Double3D},
                                                                                   {"CouplersDiffusionTailUm", InstanceParamKind::Double},
                                                                                   {"CouplersDiffusionTailWeight", InstanceParamKind::Double},
                                                                                   {"CouplersGammaUseStock", InstanceParamKind::Boolean},
                                                                                   {"CouplersGammaSameLayerRgb", InstanceParamKind::Double3D},
                                                                                   {"CouplersGammaInterlayerRToGb", InstanceParamKind::Double2D},
                                                                                   {"CouplersGammaInterlayerGToRb", InstanceParamKind::Double2D},
                                                                                   {"CouplersGammaInterlayerBToRg", InstanceParamKind::Double2D},
                                                                                   {"ScannerLensBlurSigmaPx", InstanceParamKind::Double},
                                                                                   {"ScannerUnsharpMask", InstanceParamKind::Double2D},
                                                                                   {"ScannerBlackCorrection", InstanceParamKind::Boolean},
                                                                                   {"ScannerWhiteCorrection", InstanceParamKind::Boolean},
                                                                                   {"ScannerBlackLevel", InstanceParamKind::Double},
                                                                                   {"ScannerWhiteLevel", InstanceParamKind::Double},
                                                                                   {"PrintExposure", InstanceParamKind::Double},
                                                                                   {"PrintPreflash", InstanceParamKind::Double},
                                                                                   {"PrintPreflashY", InstanceParamKind::Double},
                                                                                   {"PrintPreflashM", InstanceParamKind::Double},
                                                                                   {"PrintPreflashC", InstanceParamKind::Double},
                                                                                   {"PrintExposureCompensation", InstanceParamKind::Boolean},
                                                                                   {"EnlargerY", InstanceParamKind::Double},
                                                                                   {"EnlargerM", InstanceParamKind::Double},
                                                                                   {"EnlargerC", InstanceParamKind::Double},
                                                                                   {"HalationActive", InstanceParamKind::Boolean},
                                                                                   {"HalationScatterAmount", InstanceParamKind::Double},
                                                                                   {"HalationScatterSpatialScale", InstanceParamKind::Double},
                                                                                   {"HalationAmount", InstanceParamKind::Double},
                                                                                   {"HalationSpatialScale", InstanceParamKind::Double},
                                                                                   {"HalationScatterCoreSigmaUm", InstanceParamKind::Double3D},
                                                                                   {"HalationScatterTailScaleUm", InstanceParamKind::Double3D},
                                                                                   {"HalationScatterTailWeight", InstanceParamKind::Double3D},
                                                                                   {"HalationReflectionSource", InstanceParamKind::Choice},
                                                                                   {"HalationStrengthRgb", InstanceParamKind::Double3D},
                                                                                   {"HalationFirstBounceSigmaUm", InstanceParamKind::Double3D},
                                                                                   {"HalationBounceCount", InstanceParamKind::Integer},
                                                                                   {"HalationBounceDecay", InstanceParamKind::Double},
                                                                                   {"HalationRenormalize", InstanceParamKind::Boolean},
                                                                                   {"HalationHighlightBoostEv", InstanceParamKind::Double},
                                                                                   {"HalationHighlightProtectionEv", InstanceParamKind::Double},
                                                                                   {"HalationHighlightBoostRange", InstanceParamKind::Double},
                                                                                   {"GrainActive", InstanceParamKind::Boolean},
                                                                                   {"GrainSublayersActive", InstanceParamKind::Boolean},
                                                                                   {"GrainPreset", InstanceParamKind::Choice},
                                                                                   {"GrainParticleAreaUm2", InstanceParamKind::Double},
                                                                                   {"GrainAmplitude", InstanceParamKind::Double},
                                                                                   {"GrainSharpness", InstanceParamKind::Double},
                                                                                   {"GrainChroma", InstanceParamKind::Double},
                                                                                   {"GrainTexture", InstanceParamKind::Double},
                                                                                   {"GrainParticleScaleMaster", InstanceParamKind::Double},
                                                                                   {"GrainParticleScaleLayersMaster", InstanceParamKind::Double},
                                                                                   {"GrainDensityMinMaster", InstanceParamKind::Double},
                                                                                   {"GrainUniformityMaster", InstanceParamKind::Double},
                                                                                   {"GrainParticleScale", InstanceParamKind::Double3D},
                                                                                   {"GrainParticleScaleLayers", InstanceParamKind::Double3D},
                                                                                   {"GrainDensityMin", InstanceParamKind::Double3D},
                                                                                   {"GrainUniformity", InstanceParamKind::Double3D},
                                                                                   {"GrainBlur", InstanceParamKind::Double},
                                                                                   {"GrainBlurDyeCloudsUm", InstanceParamKind::Double},
                                                                                   {"GrainSizeMixWeight", InstanceParamKind::Double},
                                                                                   {"GrainSizeMixWeightMid", InstanceParamKind::Double},
                                                                                   {"GrainSizeMixScale", InstanceParamKind::Double},
                                                                                   {"GrainClumpTemporalMix", InstanceParamKind::Double},
                                                                                   {"GrainClumpMorphPeriodSec", InstanceParamKind::Double},
                                                                                   {"GrainDebugView", InstanceParamKind::Choice},
                                                                                   {"GrainMicroStructure", InstanceParamKind::Double2D},
                                                                                   {"GrainResetAdvanced", InstanceParamKind::PushButton},
                                                                                   {"GateWeaveAmount", InstanceParamKind::Double},
                                                                                   {"FilmDustAmount", InstanceParamKind::Double},
                                                                                   {"GateDustAmount", InstanceParamKind::Double},
                                                                                   {"FilmScratchAmount", InstanceParamKind::Double},
                                                                                   {"GateScratchAmount", InstanceParamKind::Double},
                                                                                   {"CameraDiffusionEnabled", InstanceParamKind::Boolean},
                                                                                   {"CameraDiffusionFamily", InstanceParamKind::Choice},
                                                                                   {"CameraDiffusionStrength", InstanceParamKind::Double},
                                                                                   {"CameraDiffusionSpatialScale", InstanceParamKind::Double},
                                                                                   {"CameraDiffusionHaloWarmth", InstanceParamKind::Double},
                                                                                   {"CameraDiffusionCoreIntensity", InstanceParamKind::Double},
                                                                                   {"CameraDiffusionCoreSize", InstanceParamKind::Double},
                                                                                   {"CameraDiffusionHaloIntensity", InstanceParamKind::Double},
                                                                                   {"CameraDiffusionHaloSize", InstanceParamKind::Double},
                                                                                   {"CameraDiffusionBloomIntensity", InstanceParamKind::Double},
                                                                                   {"CameraDiffusionBloomSize", InstanceParamKind::Double},
                                                                                   {"PrintDiffusionEnabled", InstanceParamKind::Boolean},
                                                                                   {"PrintDiffusionFamily", InstanceParamKind::Choice},
                                                                                   {"PrintDiffusionStrength", InstanceParamKind::Double},
                                                                                   {"PrintDiffusionSpatialScale", InstanceParamKind::Double},
                                                                                   {"PrintDiffusionHaloWarmth", InstanceParamKind::Double},
                                                                                   {"PrintDiffusionCoreIntensity", InstanceParamKind::Double},
                                                                                   {"PrintDiffusionCoreSize", InstanceParamKind::Double},
                                                                                   {"PrintDiffusionHaloIntensity", InstanceParamKind::Double},
                                                                                   {"PrintDiffusionHaloSize", InstanceParamKind::Double},
                                                                                   {"PrintDiffusionBloomIntensity", InstanceParamKind::Double},
                                                                                   {"PrintDiffusionBloomSize", InstanceParamKind::Double},
                                                                                   {"GlareActive", InstanceParamKind::Boolean},
                                                                                   {"GlarePercent", InstanceParamKind::Double},
                                                                                   {"GlareRoughness", InstanceParamKind::Double},
                                                                                   {"GlareBlurSigmaPx", InstanceParamKind::Double},
                                                                                   {"PrintShadowCompensationFactor", InstanceParamKind::Double},
                                                                                   {"PrintShadowCompensationDensity", InstanceParamKind::Double},
                                                                                   {"PrintShadowCompensationTransition", InstanceParamKind::Double},
                                                                                   {"NegativePush", InstanceParamKind::Double},
                                                                                   {"LinkCameraExposureToPush", InstanceParamKind::Boolean}}};

    inline constexpr std::array<std::string_view, 2> kInstanceClips{{"Source", "Output"}};
    inline constexpr std::array<std::string_view, 3> kPreflashOffsets{"PrintPreflashY", "PrintPreflashM", "PrintPreflashC"};
    struct TimedDouble {
        OfxTime time;
        double value;
    };
    using InstanceValue = std::variant<int, double, std::string, void*>;
    struct InstanceCall {
        std::string operation;
        std::string target;
        std::string property;
        int index = 0;
        std::vector<InstanceValue> values;
        std::string scope;
        OfxStatus status = kOfxStatOK;
        bool operator==(const InstanceCall&) const = default;
    };

    struct InstanceParameterRead {
        std::size_t order;
        std::string name;
        InstanceParamKind kind;
        std::optional<OfxTime> time;
        OfxStatus status;
        std::vector<InstanceValue> values;
    };

    struct InstanceChange {
        const char* reason;
        const char* type;
        const char* name;
    };

    // Each host owns its descriptor, argument bags and all effects until destruction.
    class InstanceHost {
    public:
        InstanceHost();
        ~InstanceHost();
        InstanceHost(const InstanceHost&) = delete;
        InstanceHost& operator=(const InstanceHost&) = delete;
        OfxHost* binding() noexcept;
        OfxImageEffectHandle descriptor_handle() noexcept;
        OfxPropertySetHandle context_args() noexcept;
        OfxPropertySetHandle action_args() noexcept;
        OfxPropertySetHandle output_args() noexcept;
        OfxImageEffectHandle create_effect();
        OfxPropertySetHandle change_args(const InstanceChange& change, double time = 0.0);
        void set_property(OfxPropertySetHandle handle, std::string_view key, std::vector<InstanceValue> values);
        std::vector<InstanceValue> property(OfxPropertySetHandle handle, std::string_view key) const;
        void set_value(OfxImageEffectHandle effect, std::string_view name, std::vector<InstanceValue> values);
        void set_timed_value(OfxImageEffectHandle effect, std::string_view name, OfxTime time, std::vector<InstanceValue> values);
        void set_timed_double(OfxImageEffectHandle effect, std::string_view name, TimedDouble key);
        std::vector<InstanceValue> value(OfxImageEffectHandle effect,
                                         std::string_view name) const;
        void set_effect_property(OfxImageEffectHandle effect, std::string_view key, std::vector<InstanceValue> values);
        void set_clip_property(OfxImageEffectHandle effect, std::string_view clip, const char* key, std::vector<InstanceValue> values);
        void set_image_property(OfxImageEffectHandle effect, std::string_view clip, const char* key, std::vector<InstanceValue> values);
        void set_clip_region(OfxImageEffectHandle effect, std::string_view clip, OfxRectD bounds);
        void set_image_available(OfxImageEffectHandle effect, std::string_view clip, bool available);
        void set_image_get_status(OfxImageEffectHandle effect, std::string_view clip, OfxStatus status);
        void set_image_release_status(OfxImageEffectHandle effect, std::string_view clip, OfxStatus status);
        std::size_t image_release_count(OfxImageEffectHandle effect, std::string_view clip) const;
        void observe_image_release(std::function<void(std::string_view)> observer);
        void set_abort(bool abort) noexcept;
        // Fixture callbacks execute synchronously and exceptions are contained
        // by the host before returning through the foreign suite boundary.
        std::function<int()> set_abort_callback(std::function<int()> callback);
        std::function<OfxStatus(std::string_view, std::string_view, std::string_view)> set_message_callback(
            std::function<OfxStatus(std::string_view, std::string_view, std::string_view)> callback);
        void clear_calls();
        // Inspect the general trace between actions, after concurrent callbacks have joined.
        [[nodiscard]] const std::vector<InstanceCall>& calls() const noexcept;
        [[nodiscard]] std::vector<InstanceParameterRead> parameter_reads() const;
        [[nodiscard]] bool callback_error() const noexcept;
        // Invoked once at the selected operation; status applies to that operation.
        void fail_next(std::string operation, OfxStatus status);
        void fail_on_nth(int occurrence, std::string operation, OfxStatus status);
        void null_on_nth(std::string operation, int occurrence);
        void null_next(std::string operation);
        void store_then_fail_next(std::string operation, OfxStatus status);
        void set_parameter_type(OfxImageEffectHandle effect, std::string_view name, std::string type);
        void* instance_data(OfxImageEffectHandle effect) const;
        std::string effect_scope(OfxImageEffectHandle effect) const;
        void set_effect_context(OfxImageEffectHandle effect, std::string context);
        void set_parameter_presentation(OfxImageEffectHandle effect, std::string_view name, std::string_view property, std::vector<InstanceValue> values);
        void return_string_on_failure_next(std::string operation, OfxStatus status);
        void reuse_string_getter_storage(bool enabled) noexcept;
        [[nodiscard]] std::size_t string_getter_reuses() const noexcept;
        void reenter_next(std::string operation, std::function<void()> callback);

    private:
        struct Impl;
        std::unique_ptr<Impl> _impl;
    };
} // namespace ofx_test
