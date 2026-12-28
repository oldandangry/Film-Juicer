#pragma once

#include <cstdint>
#include <functional>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <unordered_map>

#include "Cuda/JuicerCudaFailure.h"

#include "RenderValues.h"
#include "FilmEffectsFrameDescriptors.h"

#include "Cuda/JuicerCudaFilmPayloads.h"
#include "Cuda/JuicerCudaResources.h"
#include "Cuda/JuicerCudaHostViews.h"
#include "Cuda/Film/JuicerCudaScatterHalation.h"
#include "Cuda/Film/JuicerCudaHighlightBoost.h"

struct FjCuda;
struct FjHostPreparation;
struct FjFilmGrain;
namespace Scanner {
    struct ScannerPostEffectsDescriptor;
} // namespace Scanner

namespace JuicerCuda {
    struct PendingContextLossRecovery;

    namespace GrainV2 {
        struct ProxyWorkspace;
    }
    namespace ResourceManager {
        struct DeviceContextKey;
        struct ScratchRequestDescriptor;
        struct SubmissionSnapshot;
        struct SubmissionTransaction;
    } // namespace ResourceManager
} // namespace JuicerCuda

namespace JuicerProcess::detail {

    struct GrainStaticInstanceState final {
        std::uint64_t latestSnapshotId = 0;
        bool active = false;
    };

    using GrainStaticInstanceMap =
        std::unordered_map<std::uint64_t, GrainStaticInstanceState>;

    struct GrainStaticMembershipChange final {
        std::uint64_t instanceToken = 0;
        std::uint64_t appliedSnapshotId = 0;
        GrainStaticInstanceState previous{};
        bool hadPrevious = false;
        bool applied = false;
    };

} // namespace JuicerProcess::detail

namespace JuicerProcess {

    namespace TestSupport {
        class RootLifetimeObserver;
    } // namespace TestSupport

    class Root {
    public:
        class FramePreparationToken final {
        public:
            FramePreparationToken() noexcept = default;
            ~FramePreparationToken();

            FramePreparationToken(const FramePreparationToken&) = delete;
            FramePreparationToken& operator=(const FramePreparationToken&) = delete;

            FramePreparationToken(FramePreparationToken&& other) noexcept;
            FramePreparationToken& operator=(FramePreparationToken&& other) noexcept;

            [[nodiscard]] bool active() const noexcept;

        private:
            friend class Root;

            explicit FramePreparationToken(Root* root) noexcept;
            void reset() noexcept;

            Root* _root = nullptr;
        };

        Root(const Root&) = delete;
        Root& operator=(const Root&) = delete;

        FramePreparationToken begin_frame_preparation() noexcept;
        bool retire_context(const FjCudaRetirement& identity, JuicerCuda::Failure& failure);
        struct AutoExposureBufferRequest {
            bool enabled = false;
            JuicerCuda::AutoExposurePreviewDescriptor descriptor{};
        };

        struct PreparationIdentity {
            Spektrafilm::ScanRoute scanRoute = Spektrafilm::kDefaultScanRoute;
            Spektrafilm::ProfilePolarity capturePolarity = Spektrafilm::ProfilePolarity::Unsupported;
            std::string_view filmProfileKey;
            std::uint64_t filmProfileAssetVersionToken = 0;
            std::string_view paperProfileKey;
            std::uint64_t paperProfileAssetVersionToken = 0;
            std::uint64_t scatterHalationHash = 0;
            std::uint64_t grainHash = 0;
            std::uint64_t grainDensityLayersHash = 0;
            bool grainActive = false;
            std::uint64_t effectsHash = 0;
            bool effectsActive = false;
            std::uint64_t highlightBoostHash = 0;
        };

        // Resolved invocation-local inputs borrowed through frame preparation.
        struct PreparedFrameInput {
            PreparationIdentity identity;
            const JuicerCuda::FocusedRouteResourceInput& focused;
            const Scanner::ColorRuntime& scannerColor;
            const OutputGamutRecipe& outputGamut;
            std::optional<JuicerCuda::PrintResourceInput> print;
            const Scanner::ScannerPostEffectsDescriptor* scannerPostEffects = nullptr;
            const Spektrafilm::SpatialDirDescriptor* spatialDirDescriptor = nullptr;
            const Spektrafilm::DiffusionFrameSetDescriptor* diffusionFrameSetDescriptor = nullptr;
            const ScatterHalationFrameDescriptor* scatterHalationDescriptor = nullptr;
            std::optional<Spektrafilm::LegacyGrainFrameDescriptor> legacyGrainDescriptor = std::nullopt;
            std::optional<Spektrafilm::FilmJuicerEffectsFrameDescriptor> effectsDescriptor = std::nullopt;
            // Active grain requires a call-local noise view borrowed through frame preparation.
            const JuicerCuda::StaticNoiseInput* noise = nullptr;
            int requestedWidth = 0;
            int requestedHeight = 0;
            const JuicerCuda::HighlightBoostDescriptor* highlightBoostDescriptor = nullptr;
            const FjFilmGrain* grainV2 = nullptr;
            double enlargerExposureAbsBound = 0.0;
            bool thumbnail = false;
        };

        class PreparedCudaFrame final {
        public:
            PreparedCudaFrame() noexcept;
            ~PreparedCudaFrame();

            PreparedCudaFrame(const PreparedCudaFrame&) = delete;
            PreparedCudaFrame& operator=(const PreparedCudaFrame&) = delete;

            struct WorkspaceConstructionFailure {};
            using WorkspaceDerivation = std::variant<std::monostate, JuicerCuda::ResourceManager::WorkspaceLayout, WorkspaceConstructionFailure>;

            class WorkspaceLeaseMarker final {
            public:
                WorkspaceLeaseMarker() noexcept = default;

                [[nodiscard]] bool active() const noexcept;

            private:
                friend class PreparedCudaFrame;

                explicit WorkspaceLeaseMarker(const WorkspaceDerivation& request, std::uint64_t leaseGeneration) noexcept;
                [[nodiscard]] const JuicerCuda::ResourceManager::WorkspaceLayout& layout() const noexcept;

                WorkspaceDerivation _request;
                std::uint64_t _leaseGeneration = 0;
            };

            struct KernelView {
                const float* weights = nullptr;
                int radius = 0;
                float sigma = 0.0f;
            };

            struct CaptureFilmDensityWorkspaceView {
                float* c = nullptr;
                float* m = nullptr;
                float* y = nullptr;
                Spektrafilm::ProfilePolarity polarity =
                    Spektrafilm::ProfilePolarity::Unsupported;
                bool active = false;
            };

            struct FocusedRgbWorkspaceView {
                float* r = nullptr;
                float* g = nullptr;
                float* b = nullptr;
                bool active = false;
            };

            struct LegacyGrainWorkspaceView {
                float* filterTemp = nullptr;
                float* scaleWork = nullptr;
                float* deltaAccum = nullptr;
                float* layerWork = nullptr;
                float* sharedDelta = nullptr;
                JuicerCuda::GrainFrameUniforms* frameUniforms = nullptr;
                Spektrafilm::LegacyGrainScratchShape scratchShape =
                    Spektrafilm::LegacyGrainScratchShape::None;
                bool active = false;
            };

            struct AutoExposureBufferView {
                JuicerCudaAutoExposureScratch scratch{};
                JuicerCudaAutoExposureDeviceState deviceState{};
                int weightsWidth = 0;
                int weightsHeight = 0;
                std::uint64_t keyHash = 0;
                bool active = false;
            };

            struct FocusedPreparedView {
                JuicerCuda::FilmPreparedView film{};
                const JuicerCuda::ScannerSpectra* scannerSpectra = nullptr;
                const Scanner::ColorRuntime* scannerColor = nullptr;
                const Gamut::OutputGamutTransform* outputGamutTransform = nullptr;
                const float* outputGamutCmax = nullptr;
                Spektrafilm::RgbToRawMethod selectedMethod = Spektrafilm::RgbToRawMethod::Hanatos2025;
                bool active = false;
            };

            using PrintPreparedView = JuicerCuda::PrintPreparedView;

            struct SpatialDirScratchView {
                float* rawCorrectionY = nullptr;
                float* rawCorrectionM = nullptr;
                float* rawCorrectionC = nullptr;
                float* filteredCorrectionY = nullptr;
                float* filteredCorrectionM = nullptr;
                float* filteredCorrectionC = nullptr;
                float* filterTemp = nullptr;
                float* filterTempM = nullptr;
                float* filterTempC = nullptr;
                float* logRawB = nullptr;
                float* logRawG = nullptr;
                float* logRawR = nullptr;
                std::uint64_t descriptorHash = 0;
                Spektrafilm::DirScratchTier scratchTier = Spektrafilm::DirScratchTier::Tier0;
                Spektrafilm::DirScratchPlaneRoles planeRoles{};
                Spektrafilm::DirScratchTier targetScratchTier = Spektrafilm::DirScratchTier::Tier0;
                Spektrafilm::DirScratchPlaneRoles targetPlaneRoles{};
                JuicerCuda::ResourceManager::DirFilteredStorage filteredStorage = JuicerCuda::ResourceManager::DirFilteredStorage::Dedicated;
                bool buildReady = false;
            };

            struct SpatialDirPreparedView {
                struct BoundaryView {
                    const double* horizontalWeights = nullptr;
                    const double* verticalWeights = nullptr;
                    int horizontalLength = 0;
                    int verticalLength = 0;
                    int horizontalTerminalSize = 0;
                    int verticalTerminalSize = 0;
                    std::array<double, 9> horizontalTerminalMatrix{};
                    std::array<double, 9> verticalTerminalMatrix{};
                };

                KernelView gaussian{};
                KernelView exponential[3]{};
                std::array<BoundaryView, 4> boundaries{};
                std::uint64_t descriptorHash = 0;
                bool active = false;
            };

            struct ScannerWorkspaceView {
                float* rgbR = nullptr;
                float* rgbG = nullptr;
                float* rgbB = nullptr;
                float* tmp = nullptr;
                float* glareBlur = nullptr;
                float* aux = nullptr;
                float* grainTmp = nullptr;
                float* grainTmpShared = nullptr;
                float* gateTransmittance = nullptr;
                float* filmDustTransmittance = nullptr;
                int gateTransmittanceWidth = 0;
                int gateTransmittanceHeight = 0;
                bool active = false;
                bool rgbAliasedFromSpatialDirFiltered = false;
                bool hasGateTransmittance = false;
            };

            struct ScannerPostEffectsPreparedView {
                ScannerWorkspaceView scratch{};
                KernelView lensBlur{};
                KernelView unsharp{};
                KernelView glare{};
                std::uint64_t descriptorHash = 0;
                bool active = false;
            };

            PreparedCudaFrame(PreparedCudaFrame&& other) noexcept;
            PreparedCudaFrame& operator=(PreparedCudaFrame&& other) noexcept;

            [[nodiscard]] bool active() const noexcept;
            // Requires successful preparation; identity remains available through finish.
            [[nodiscard]] const JuicerCuda::ResourceManager::SubmissionSnapshot& admitted_snapshot() const noexcept;
            [[nodiscard]] std::uint64_t admitted_context_epoch() const noexcept;
            [[nodiscard]] WorkspaceLeaseMarker workspace_lease() const noexcept;
            [[nodiscard]] CaptureFilmDensityWorkspaceView capture_film_density_workspace(
                const WorkspaceLeaseMarker& workspace) const noexcept;
            [[nodiscard]] FocusedRgbWorkspaceView focused_rgb_workspace(
                const WorkspaceLeaseMarker& workspace) const noexcept;
            [[nodiscard]] JuicerCuda::PreparedLegacyGrainView legacy_grain_resources() const noexcept;
            [[nodiscard]] const JuicerCuda::GrainV2::FilmQuad* grain_v2_bank() const noexcept;
            [[nodiscard]] JuicerCuda::GrainV2::ProxyWorkspace* grain_v2_proxy_workspace() const noexcept;
            [[nodiscard]] const Spektrafilm::FilmJuicerEffectsFrameDescriptor*
            film_juicer_effects_descriptor() const noexcept;
            [[nodiscard]] LegacyGrainWorkspaceView legacy_grain_workspace(
                const WorkspaceLeaseMarker& workspace) const noexcept;
            [[nodiscard]] AutoExposureBufferView auto_exposure_buffers() const noexcept;
            [[nodiscard]] FocusedPreparedView focused_resources() const noexcept;
            [[nodiscard]] PrintPreparedView print_resources() const noexcept;
            [[nodiscard]] JuicerCuda::Diffusion::DiffusionPreparedView
            diffusion_resources() const noexcept;
            [[nodiscard]] JuicerCuda::ScatterHalationPreparedView
            scatter_halation_resources() const noexcept;
            [[nodiscard]] JuicerCuda::CameraFilmLinearExposurePlanes camera_film_linear_carrier() const noexcept;
            bool enqueue_highlight_boost(
                JuicerCuda::CameraFilmLinearExposurePlanes carrier,
                void* cudaStreamOpaque,
                JuicerCuda::Failure& outError);
            bool check_highlight_boost(JuicerCuda::Failure& outError);
            void mark_diffusion_work_enqueued() noexcept;
            bool release_diffusion_resources_after_use(
                void* cudaStreamOpaque,
                JuicerCuda::Failure& outError);
            [[nodiscard]] SpatialDirScratchView spatial_dir_scratch(const WorkspaceLeaseMarker& workspace) const noexcept;
            [[nodiscard]] SpatialDirPreparedView spatial_dir_resources(
                const WorkspaceLeaseMarker& workspace,
                std::uint64_t descriptorHash) const noexcept;
            [[nodiscard]] ScannerWorkspaceView scanner_workspace(const WorkspaceLeaseMarker& workspace) const noexcept;
            [[nodiscard]] ScannerPostEffectsPreparedView scanner_post_effects_resources(
                const WorkspaceLeaseMarker& workspace,
                std::uint64_t descriptorHash) const noexcept;
            struct AutoExposureWeightsExtent {
                int width = 0;
                int height = 0;
            };

            struct AutoExposureMeteredResult {
                std::uint64_t keyHash = 0;
            };

            void mark_auto_exposure_weights_built(const AutoExposureWeightsExtent& weights) noexcept;
            void mark_auto_exposure_metered(const AutoExposureMeteredResult& result) noexcept;
            bool record_use(
                void* cudaStreamOpaque,
                JuicerCuda::Failure& outError);
            bool finish(void* cudaStreamOpaque, JuicerCuda::Failure& outError);
            void abort() noexcept;
            bool stage_optical_workspace(
                const WorkspaceLeaseMarker& workspace,
                void* cudaStreamOpaque,
                JuicerCuda::Failure& outError);
            bool prepare_spatial_dir_resources(
                const Spektrafilm::SpatialDirDescriptor& descriptor,
                const WorkspaceLeaseMarker& workspace,
                JuicerCuda::ResourceManager::DirWorkspaceReuse reuse,
                void* cudaStreamOpaque,
                JuicerCuda::Failure& outError,
                const FjHostPreparation* hostPreparation = nullptr);
            bool stage_spatial_dir_cached_log_raw_for_final_develop(
                const WorkspaceLeaseMarker& workspace,
                void* cudaStreamOpaque,
                JuicerCuda::Failure& outError);
            enum class ScanErrorStageResult : std::uint8_t {
                Ready,
                Failed,
                DeferredDirFailure
            };

            ScanErrorStageResult prepare_scan_error_stage(
                int*& outScanErrorFlag,
                void* cudaStreamOpaque,
                JuicerCuda::Failure& outError);
            // Read the live flags through frame-owned staging without consuming
            // them or publishing a deferred scanner result.
            bool read_scan_error_flags(
                void* cudaStreamOpaque,
                int& flags,
                JuicerCuda::Failure& outError);
            bool finalize_scan_error_stage(
                int* scanErrorFlag,
                void* cudaStreamOpaque,
                JuicerCuda::Failure& outError);
            bool checkpoint_large_scratch_transition(
                const WorkspaceLeaseMarker& workspace,
                void* cudaStreamOpaque,
                const char* stageTag,
                JuicerCuda::Failure& outError);
            [[nodiscard]] const char* failure_stage_tag() const noexcept;
            [[nodiscard]] const char* failure_prefix() const noexcept;

        private:
            friend class Root;

            struct State;

            explicit PreparedCudaFrame(std::unique_ptr<State> state) noexcept;

            [[nodiscard]] const JuicerCuda::ResourceManager::WorkspaceLayout& active_workspace_layout(
                const WorkspaceLeaseMarker& workspace) const noexcept;
            [[nodiscard]] std::array<float*, 3> filtered_dir_planes(
                const JuicerCuda::ResourceManager::WorkspaceLayout& layout) const noexcept;
            [[nodiscard]] bool workspace_marker_matches_current_frame(const WorkspaceLeaseMarker& workspace) const noexcept;
            bool validate_workspace_lease_marker(
                const WorkspaceLeaseMarker& workspace,
                std::string& outError) const;
            bool build_gaussian_kernel_slot(
                JuicerCuda::Resources::DeviceGaussianKernel& kernel,
                JuicerCuda::Resources::DeviceGaussianKernel& view,
                float sigma,
                int radius,
                JuicerCuda::Failure& outError,
                const FjHostPreparation* hostPreparation = nullptr);
            bool prepare_scanner_post_effects(
                const Scanner::ScannerPostEffectsDescriptor& descriptor,
                JuicerCuda::Failure& outError,
                const FjHostPreparation* hostPreparation = nullptr);
            bool prepare_legacy_grain_resources(
                Root& root,
                const JuicerCuda::StaticNoiseInput* noise,
                const JuicerCuda::ResourceManager::DeviceContextKey& deviceContextKey,
                void* cudaStreamOpaque,
                JuicerCuda::Failure& outError,
                const FjHostPreparation* hostPreparation = nullptr);

            std::unique_ptr<State> _state;
        };

        void invalidate_cuda_tables(const JuicerCuda::ResourceManager::DeviceContextKey& key, std::uint64_t epoch) noexcept;

        // Prepared-frame construction receives immutable render inputs captured before CUDA launch.
        PreparedCudaFrame prepare_cuda_frame(
            const JuicerCuda::ResourceManager::DeviceContextKey& deviceContextKey,
            const JuicerCuda::ResourceManager::SubmissionSnapshot& snapshot,
            const PreparedFrameInput& request,
            const AutoExposureBufferRequest& autoExposureBufferRequest,
            void* cudaStreamOpaque,
            JuicerCuda::PendingContextLossRecovery& recovery,
            JuicerCuda::Failure& outError,
            const FjHostPreparation* hostPreparation = nullptr);

    private:
        friend class TestSupport::RootLifetimeObserver;
        friend struct ::FjCuda;

        PreparedCudaFrame create_prepared_frame(void* cudaStreamOpaque, JuicerCuda::PendingContextLossRecovery& recovery, JuicerCuda::Failure& outError);
        PreparedCudaFrame prepare_cuda_frame(
            PreparedCudaFrame frame,
            const JuicerCuda::ResourceManager::DeviceContextKey& deviceContextKey,
            const JuicerCuda::ResourceManager::SubmissionSnapshot& snapshot,
            const PreparedFrameInput& request,
            const AutoExposureBufferRequest& autoExposureBufferRequest,
            void* cudaStreamOpaque,
            JuicerCuda::Failure& outError,
            const FjHostPreparation* hostPreparation = nullptr);

        Root();
        ~Root();

        void retire_grain_static_instance(std::uint64_t instanceToken);
        bool stop_frame_preparation() noexcept;
        bool shutdown(std::mutex& nativeCallMutex, JuicerCuda::Failure& outError);
        bool retire_known_contexts(JuicerCuda::Failure& outError);
        bool release_cuda_context_resource_owners() noexcept;
        void finish_frame_preparation() noexcept;
        bool wait_for_frame_preparation() noexcept;

        std::mutex _framePreparationMutex;
        std::condition_variable _framePreparationCv;
        std::uint32_t _activeFramePreparations = 0;
        using CudaResourceOwner = std::shared_ptr<JuicerCuda::Resources>;

        struct CudaResourcesDeleter final {
            JuicerCuda::Failure* checkedFailure = nullptr;
            void operator()(JuicerCuda::Resources* resources) const noexcept;
        };

        static void release_cuda_resources(CudaResourceOwner& owner, JuicerCuda::Failure& failure) noexcept;

        struct ContextCudaResourceKey final {
            JuicerCuda::ResourceManager::DeviceContextKey deviceContextKey{};
            std::uint64_t contextEpoch = 0;

            bool operator==(const ContextCudaResourceKey& other) const noexcept {
                return deviceContextKey == other.deviceContextKey &&
                       contextEpoch == other.contextEpoch;
            }
        };

        struct ContextCudaResourceKeyHash final {
            std::size_t operator()(const ContextCudaResourceKey& key) const noexcept {
                const std::size_t hContext =
                    JuicerCuda::ResourceManager::DeviceContextKeyHash{}(key.deviceContextKey);
                const std::size_t hEpoch = std::hash<std::uint64_t>{}(key.contextEpoch);
                return hContext ^ (hEpoch + 0x9e3779b9u + (hContext << 6u) + (hContext >> 2u));
            }
        };

        struct CudaContextResourceEntry final {
            CudaResourceOwner frameOwner;
            CudaResourceOwner grainOwner;
            detail::GrainStaticInstanceMap grainInstances;
        };

        using CudaContextResourceMap = std::unordered_map<
            ContextCudaResourceKey,
            CudaContextResourceEntry,
            ContextCudaResourceKeyHash>;

        bool begin_submission(
            JuicerCuda::ResourceManager::SubmissionTransaction& transaction,
            const JuicerCuda::ResourceManager::SubmissionSnapshot& snapshot,
            std::shared_ptr<JuicerCuda::DeviceAllocationLedger>& outDeviceLedger,
            JuicerCuda::Failure& outError);
        bool apply_grain_static_membership_and_copy_owner(
            const JuicerCuda::ResourceManager::DeviceContextKey& deviceContextKey,
            std::uint64_t contextEpoch,
            const std::shared_ptr<JuicerCuda::DeviceAllocationLedger>& deviceLedger,
            std::uint64_t instanceToken,
            std::uint64_t snapshotId,
            bool active,
            detail::GrainStaticMembershipChange& outChange,
            CudaResourceOwner& outOwner,
            JuicerCuda::Resources*& outResources,
            JuicerCuda::Failure& outError);
        void rollback_grain_static_membership(
            const ContextCudaResourceKey& contextKey,
            const detail::GrainStaticMembershipChange& change) noexcept;

        bool resolve_context_cuda_resources(
            const JuicerCuda::ResourceManager::DeviceContextKey& deviceContextKey,
            std::uint64_t contextEpoch,
            const std::shared_ptr<JuicerCuda::DeviceAllocationLedger>& deviceLedger,
            CudaResourceOwner& outResourceOwner,
            JuicerCuda::Resources*& outResources,
            JuicerCuda::Failure& outError);
        bool resolve_cuda_device_ledger(
            const JuicerCuda::ResourceManager::DeviceContextKey& deviceContextKey,
            std::shared_ptr<JuicerCuda::DeviceAllocationLedger>& outDeviceLedger,
            JuicerCuda::Failure& outError);
        bool resolve_cuda_frame_resources(
            const JuicerCuda::ResourceManager::DeviceContextKey& deviceContextKey,
            std::uint64_t contextEpoch,
            const JuicerCuda::ResourceManager::ResolvedMemoryBudget& memoryBudget,
            const std::shared_ptr<JuicerCuda::DeviceAllocationLedger>& deviceLedger,
            CudaResourceOwner& outResourceOwner,
            JuicerCuda::Resources*& outResources,
            JuicerCuda::Failure& outError);
        bool retire_cuda_context(
            const JuicerCuda::ResourceManager::DeviceContextKey& deviceContextKey,
            bool contextReset,
            JuicerCuda::Failure& outError,
            const FjCudaRetirement* identity = nullptr);

        bool _acceptFramePreparation = true;
        std::mutex _cudaResourcesMutex;
        std::unordered_map<int, std::shared_ptr<JuicerCuda::DeviceAllocationLedger>>
            _cudaDeviceLedgers;
        CudaContextResourceMap _cudaContextResources;
    };


} // namespace JuicerProcess
