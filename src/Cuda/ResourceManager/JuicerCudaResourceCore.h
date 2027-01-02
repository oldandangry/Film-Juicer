// Cuda/ResourceManager/JuicerCudaResourceCore.h
//
// Shared types and policy helpers for CUDA resource ownership and submission.
#pragma once

#include <cstdint>
#include <cstddef>
#include <functional>
#include <optional>
#include <variant>

#include "../../RenderValues.h"
#include "../../FilmEffectsFrameDescriptors.h"

namespace JuicerCuda {
    namespace ResourceManager {

        struct InstanceToken {
            std::uint64_t value = 0;
        };

        struct FrameToken {
            std::uint64_t value = 0;
        };

        struct DeviceContextKey {
            int deviceId = -1;
            void* contextOpaque = nullptr;

            bool operator==(const DeviceContextKey& other) const noexcept {
                return deviceId == other.deviceId && contextOpaque == other.contextOpaque;
            }
        };

        struct DeviceContextKeyHash {
            std::size_t operator()(const DeviceContextKey& key) const noexcept {
                const std::uintptr_t contextBits = reinterpret_cast<std::uintptr_t>(key.contextOpaque);
                const std::size_t hDevice = std::hash<int>{}(key.deviceId);
                const std::size_t hContext = std::hash<std::uintptr_t>{}(contextBits);
                return hDevice ^ (hContext + 0x9e3779b9u + (hDevice << 6u) + (hDevice >> 2u));
            }
        };

        struct KeyDigests {
            std::uint64_t uploadCoreHash = 0;
            std::uint64_t dirHash = 0;
            std::uint64_t scannerHash = 0;
            std::uint64_t autoExposureHash = 0;
        };

        struct ScratchRequestExtent {
            int requestedWidth = 0;
            int requestedHeight = 0;
        };

        struct ScratchRequestAttachments {
            bool needOptics = false;
            bool needBlurred = false;
            bool aliasScannerRgbFromSpatialDirFiltered = false;
            bool needAux = false;
            bool needSharedTmp = false;
            bool needGrainFrameUniforms = false;
            bool needGrainLayerWork = false;
            bool needGrainShared = false;
            bool needGateTransmittance = false;
            bool needFilmDustTransmittance = false;
            int gateWidth = 0;
            int gateHeight = 0;
        };

        enum class DirFilteredStorage : unsigned char {
            Dedicated,
            HalationCarrier
        };

        struct ScratchRequestDescriptor {
            bool needOptics = false;
            bool needSpatialDir = false;
            std::uint64_t spatialDirDescriptorHash = 0;
            Spektrafilm::DirScratchTier spatialDirScratchTier = Spektrafilm::DirScratchTier::Tier0;
            Spektrafilm::DirScratchPlaneRoles spatialDirPlaneRoles{};
            Spektrafilm::DirScratchTier spatialDirTargetScratchTier = Spektrafilm::DirScratchTier::Tier0;
            Spektrafilm::DirScratchPlaneRoles spatialDirTargetPlaneRoles{};
            DirFilteredStorage dirFilteredStorage = DirFilteredStorage::Dedicated;
            int requestedWidth = 0;
            int requestedHeight = 0;
            bool needBlurred = false;
            bool aliasScannerRgbFromSpatialDirFiltered = false;
            bool needAux = false;
            bool needSharedTmp = false;
            bool needGrainFrameUniforms = false;
            bool needGrainLayerWork = false;
            bool needGrainShared = false;
            bool needGateTransmittance = false;
            bool needFilmDustTransmittance = false;
            int gateWidth = 0;
            int gateHeight = 0;
            std::uint64_t generation = 0;

            [[nodiscard]] bool has_any_family() const noexcept {
                return needOptics || needSpatialDir;
            }
        };

        bool is_large_frame_extent(int width, int height) noexcept;
        bool should_shed_spatial_dir_scratch(const ScratchRequestDescriptor& request) noexcept;

        class ActiveDirScratch {
        public:
            struct Layout {
                Spektrafilm::DirScratchTier tier = Spektrafilm::DirScratchTier::Tier0;
                Spektrafilm::DirScratchPlaneRoles roles{};
            };

            static std::optional<ActiveDirScratch> create(
                std::uint64_t descriptorHash,
                const Layout& source,
                const Layout& target) noexcept;

        private:
            friend class WorkspaceLayout;
            ActiveDirScratch() = default;

            std::uint64_t _descriptorHash = 0;
            Layout _source;
            Layout _target;

            friend std::optional<ScratchRequestDescriptor> make_scratch_request_descriptor(
                const ScratchRequestExtent& extent,
                const std::variant<std::monostate, ActiveDirScratch>& spatialDir,
                const ScratchRequestAttachments& attachments) noexcept;
        };

        // Inactive DIR has no hash, tier or roles to contradict the selected state.
        using DirScratchRequest = std::variant<std::monostate, ActiveDirScratch>;

        enum class ScannerStorage : unsigned char {
            Absent,
            Dedicated,
            DirFiltered
        };

        enum class GrainStorage : unsigned char {
            Absent,
            Dedicated,
            DirRaw
        };

        enum class GlareBlurStorage : unsigned char {
            Absent,
            Dedicated,
            DirTempC
        };

        enum class DirWorkspaceReuse : unsigned char {
            None,
            GlareBlur,
            GlareBlurAndHalationCarrier,
            LargeFrameCombinedOnly
        };

        // A resolved native value, scoped by its consumer's frame lease. It owns no resources.
        class WorkspaceLayout final {
        public:
            // Grain's four raw attachment flags must be absent here; grainShape owns them.
            static std::optional<WorkspaceLayout> create(
                const ScratchRequestExtent& extent,
                const DirScratchRequest& spatialDir,
                const ScratchRequestAttachments& attachments,
                Spektrafilm::LegacyGrainScratchShape grainShape) noexcept;

            [[nodiscard]] const ScratchRequestDescriptor& allocation() const noexcept;
            [[nodiscard]] ScannerStorage scanner_storage() const noexcept;
            [[nodiscard]] GrainStorage grain_storage() const noexcept;
            [[nodiscard]] GlareBlurStorage glare_blur_storage() const noexcept;
            [[nodiscard]] Spektrafilm::LegacyGrainScratchShape grain_shape() const noexcept;
            [[nodiscard]] bool grain_uses_layers() const noexcept;
            [[nodiscard]] bool grain_uses_shared() const noexcept;
            bool operator==(const WorkspaceLayout& other) const noexcept;

            [[nodiscard]] std::optional<WorkspaceLayout> with_dir_layout(
                const ActiveDirScratch::Layout& source,
                const ActiveDirScratch::Layout& target) const noexcept;
            [[nodiscard]] std::optional<WorkspaceLayout> with_target_dir_layout() const noexcept;
            [[nodiscard]] WorkspaceLayout with_dir_glare_blur() const noexcept;
            [[nodiscard]] WorkspaceLayout with_halation_carrier_dir_filtered() const noexcept;

        private:
            WorkspaceLayout(ScratchRequestDescriptor allocation, ScannerStorage scanner, GrainStorage grain, Spektrafilm::LegacyGrainScratchShape shape, GlareBlurStorage glareBlur) noexcept;
            void use_dir_glare_blur() noexcept;

            ScratchRequestDescriptor _allocation;
            ScannerStorage _scanner;
            GrainStorage _grain;
            Spektrafilm::LegacyGrainScratchShape _grainShape;
            GlareBlurStorage _glareBlur;
        };

        std::optional<ScratchRequestDescriptor> make_scratch_request_descriptor(
            const ScratchRequestExtent& extent,
            const DirScratchRequest& spatialDir,
            const ScratchRequestAttachments& attachments) noexcept;

        bool scratch_request_descriptor_is_valid(const ScratchRequestDescriptor& descriptor) noexcept;
        std::uint64_t hash_scratch_request_descriptor(const ScratchRequestDescriptor& descriptor) noexcept;

        struct ResolvedMemoryBudget {
            std::uint64_t deviceBudgetBytes = 0;
            std::uint64_t allocationCapBytes = 0;
            int deviceId = -1;
        };

        struct SubmissionSnapshot {
            InstanceToken instanceToken{};
            FrameToken frameToken{};
            std::uint64_t snapshotId = 0;
            DeviceContextKey deviceContextKey{};
            KeyDigests keyDigests{};
            std::uint64_t contextEpoch = 0;
        };

        struct SubmissionTransaction {
            std::uint64_t transactionId = 0;
            std::uint64_t leaseGeneration = 0;
            SubmissionSnapshot snapshot{};
            std::uint64_t contextEpoch = 0;
            ResolvedMemoryBudget resolvedMemoryBudget{};
            bool active = false;
            bool committed = false;
        };

        std::uint64_t normalize_key_u64(std::uint64_t value) noexcept;

        KeyDigests make_key_digests(
            std::uint64_t uploadCoreHash,
            std::uint64_t dirHash,
            std::uint64_t scannerHash,
            std::uint64_t autoExposureHash) noexcept;

        KeyDigests normalize_key_digests(const KeyDigests& digests) noexcept;

    } // namespace ResourceManager
} // namespace JuicerCuda
