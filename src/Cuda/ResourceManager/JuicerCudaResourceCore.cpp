#include "JuicerCudaResourceCore.h"

#include <algorithm>
#include <limits>

namespace JuicerCuda::ResourceManager {

    namespace {
        constexpr std::uint64_t kLargeFrameThresholdPixels = static_cast<std::uint64_t>(7680ull * 4320ull);

        inline std::uint64_t area_pixels_for_extent(int width, int height) noexcept {
            if (width <= 0 || height <= 0) {
                return 0;
            }
            const std::uint64_t w = static_cast<std::uint64_t>(width);
            const std::uint64_t h = static_cast<std::uint64_t>(height);
            if (w != 0 && h > (std::numeric_limits<std::uint64_t>::max() / w)) {
                return std::numeric_limits<std::uint64_t>::max();
            }
            return w * h;
        }

        bool dir_roles_are_empty(const Spektrafilm::DirScratchPlaneRoles& roles) noexcept {
            return roles.rawCorrectionPlanes == 0 &&
                   roles.filteredCorrectionPlanes == 0 &&
                   roles.filterTempPlanes == 0 &&
                   roles.cachedLogRawPlanes == 0;
        }

        bool dir_layout_is_valid(const ActiveDirScratch::Layout& layout) noexcept {
            const auto& roles = layout.roles;
            if (layout.tier == Spektrafilm::DirScratchTier::Tier0) {
                return dir_roles_are_empty(roles);
            }
            return Spektrafilm::spatial_dir_roles_match_tier(layout.tier, roles);
        }
    } // namespace

    bool is_large_frame_extent(int width, int height) noexcept {
        const std::uint64_t area = area_pixels_for_extent(width, height);
        const int maxDim = std::max(width, height);
        return maxDim >= 7680 || area >= kLargeFrameThresholdPixels;
    }

    bool should_shed_spatial_dir_scratch(const ScratchRequestDescriptor& request) noexcept {
        return request.needSpatialDir && is_large_frame_extent(request.requestedWidth, request.requestedHeight);
    }

    std::optional<ActiveDirScratch> ActiveDirScratch::create(
        std::uint64_t descriptorHash, const Layout& source, const Layout& target) noexcept {
        if (descriptorHash == 0 || source.tier == Spektrafilm::DirScratchTier::Tier0 ||
            !dir_layout_is_valid(source) || !dir_layout_is_valid(target)) {
            return std::nullopt;
        }
        ActiveDirScratch active;
        active._descriptorHash = descriptorHash;
        active._source = source;
        active._target = target;
        return active;
    }

    namespace {
        bool full_tier2(Spektrafilm::DirScratchTier tier, const Spektrafilm::DirScratchPlaneRoles& roles) noexcept {
            return tier == Spektrafilm::DirScratchTier::Tier2 && roles.rawCorrectionPlanes == 3 &&
                   roles.filteredCorrectionPlanes == 3 && roles.filterTempPlanes == 3 && roles.cachedLogRawPlanes == 3;
        }

        bool scratch_request_structure_is_valid(const ScratchRequestDescriptor& descriptor) noexcept {
            if (descriptor.needGateTransmittance && (descriptor.gateWidth <= 0 || descriptor.gateHeight <= 0 ||
                                                     static_cast<std::uint64_t>(descriptor.gateWidth) * descriptor.gateHeight >
                                                         std::numeric_limits<std::size_t>::max() / sizeof(float))) {
                return false;
            }
            if (!descriptor.has_any_family()) {
                return false;
            }
            if (descriptor.requestedWidth <= 0 || descriptor.requestedHeight <= 0) {
                return false;
            }
            if (!descriptor.needSpatialDir) {
                if (descriptor.spatialDirDescriptorHash != 0 ||
                    descriptor.spatialDirScratchTier != Spektrafilm::DirScratchTier::Tier0 ||
                    !dir_roles_are_empty(descriptor.spatialDirPlaneRoles) ||
                    descriptor.spatialDirTargetScratchTier != Spektrafilm::DirScratchTier::Tier0 ||
                    !dir_roles_are_empty(descriptor.spatialDirTargetPlaneRoles)) {
                    return false;
                }
            } else {
                if (descriptor.spatialDirDescriptorHash == 0 ||
                    descriptor.spatialDirScratchTier == Spektrafilm::DirScratchTier::Tier0 ||
                    !dir_layout_is_valid({descriptor.spatialDirScratchTier, descriptor.spatialDirPlaneRoles}) ||
                    !dir_layout_is_valid({descriptor.spatialDirTargetScratchTier, descriptor.spatialDirTargetPlaneRoles})) {
                    return false;
                }
            }
            if (!descriptor.needOptics &&
                (descriptor.needBlurred ||
                 descriptor.aliasScannerRgbFromSpatialDirFiltered ||
                 descriptor.needAux ||
                 descriptor.needGrainFrameUniforms ||
                 descriptor.needGrainLayerWork ||
                 descriptor.needGrainShared ||
                 descriptor.needGateTransmittance || descriptor.needFilmDustTransmittance)) {
                return false;
            }
            const bool spatialDirNeedsSharedTmp =
                descriptor.needSpatialDir &&
                descriptor.spatialDirPlaneRoles.filterTempPlanes > 0;
            if ((spatialDirNeedsSharedTmp && !descriptor.needSharedTmp) ||
                (descriptor.needSharedTmp &&
                 !descriptor.needOptics &&
                 !spatialDirNeedsSharedTmp)) {
                return false;
            }
            if (descriptor.aliasScannerRgbFromSpatialDirFiltered &&
                (!descriptor.needOptics ||
                 !descriptor.needSpatialDir ||
                 descriptor.spatialDirPlaneRoles.filteredCorrectionPlanes != 3 ||
                 (descriptor.spatialDirTargetPlaneRoles.cachedLogRawPlanes != 0 &&
                  descriptor.spatialDirTargetPlaneRoles.cachedLogRawPlanes != 2 &&
                  descriptor.spatialDirTargetPlaneRoles.cachedLogRawPlanes != 3))) {
                return false;
            }
            if (descriptor.dirFilteredStorage != DirFilteredStorage::Dedicated &&
                (!descriptor.aliasScannerRgbFromSpatialDirFiltered || descriptor.needBlurred ||
                 descriptor.dirFilteredStorage != DirFilteredStorage::HalationCarrier ||
                 !full_tier2(descriptor.spatialDirScratchTier, descriptor.spatialDirPlaneRoles) ||
                 !full_tier2(descriptor.spatialDirTargetScratchTier, descriptor.spatialDirTargetPlaneRoles))) {
                return false;
            }
            return true;
        }
    } // namespace

    bool scratch_request_descriptor_is_valid(const ScratchRequestDescriptor& descriptor) noexcept {
        if (!descriptor.has_any_family()) {
            return descriptor.spatialDirDescriptorHash == 0 &&
                   descriptor.spatialDirScratchTier == Spektrafilm::DirScratchTier::Tier0 &&
                   dir_roles_are_empty(descriptor.spatialDirPlaneRoles) &&
                   descriptor.spatialDirTargetScratchTier == Spektrafilm::DirScratchTier::Tier0 &&
                   dir_roles_are_empty(descriptor.spatialDirTargetPlaneRoles) &&
                   descriptor.dirFilteredStorage == DirFilteredStorage::Dedicated &&
                   descriptor.requestedWidth == 0 && descriptor.requestedHeight == 0 &&
                   !descriptor.needBlurred && !descriptor.aliasScannerRgbFromSpatialDirFiltered &&
                   !descriptor.needAux && !descriptor.needSharedTmp && !descriptor.needGrainFrameUniforms &&
                   !descriptor.needGrainLayerWork && !descriptor.needGrainShared &&
                   !descriptor.needGateTransmittance && !descriptor.needFilmDustTransmittance &&
                   descriptor.gateWidth == 0 && descriptor.gateHeight == 0 && descriptor.generation == 0;
        }
        return scratch_request_structure_is_valid(descriptor) &&
               descriptor.generation == hash_scratch_request_descriptor(descriptor);
    }

    std::uint64_t hash_scratch_request_descriptor(const ScratchRequestDescriptor& descriptor) noexcept {
        constexpr std::uint64_t kFnvOffset = 14695981039346656037ull;
        constexpr std::uint64_t kFnvPrime = 1099511628211ull;
        std::uint64_t hash = kFnvOffset;
        auto mix = [&](std::uint64_t value) {
            hash ^= value;
            hash *= kFnvPrime;
        };
        mix(descriptor.needOptics ? 1ull : 0ull);
        mix(descriptor.needSpatialDir ? 1ull : 0ull);
        mix(descriptor.spatialDirDescriptorHash);
        mix(static_cast<std::uint64_t>(descriptor.spatialDirScratchTier));
        mix(static_cast<std::uint64_t>(descriptor.spatialDirTargetScratchTier));
        mix(static_cast<std::uint64_t>(descriptor.spatialDirPlaneRoles.rawCorrectionPlanes));
        mix(static_cast<std::uint64_t>(descriptor.spatialDirPlaneRoles.filteredCorrectionPlanes));
        mix(static_cast<std::uint64_t>(descriptor.spatialDirPlaneRoles.filterTempPlanes));
        mix(static_cast<std::uint64_t>(descriptor.spatialDirPlaneRoles.cachedLogRawPlanes));
        mix(static_cast<std::uint64_t>(descriptor.spatialDirTargetPlaneRoles.rawCorrectionPlanes));
        mix(static_cast<std::uint64_t>(descriptor.spatialDirTargetPlaneRoles.filteredCorrectionPlanes));
        mix(static_cast<std::uint64_t>(descriptor.spatialDirTargetPlaneRoles.filterTempPlanes));
        mix(static_cast<std::uint64_t>(descriptor.spatialDirTargetPlaneRoles.cachedLogRawPlanes));
        mix(static_cast<std::uint64_t>(descriptor.requestedWidth));
        mix(static_cast<std::uint64_t>(descriptor.requestedHeight));
        mix(descriptor.needBlurred ? 1ull : 0ull);
        mix(descriptor.aliasScannerRgbFromSpatialDirFiltered ? 1ull : 0ull);
        mix(descriptor.needAux ? 1ull : 0ull);
        mix(descriptor.needSharedTmp ? 1ull : 0ull);
        mix(descriptor.needGrainFrameUniforms ? 1ull : 0ull);
        mix(descriptor.needGrainLayerWork ? 1ull : 0ull);
        mix(descriptor.needGrainShared ? 1ull : 0ull);
        mix(descriptor.needGateTransmittance ? 1ull : 0ull);
        mix(descriptor.needFilmDustTransmittance ? 1ull : 0ull);
        mix(static_cast<std::uint64_t>(descriptor.gateWidth));
        mix(static_cast<std::uint64_t>(descriptor.gateHeight));
        if (descriptor.dirFilteredStorage != DirFilteredStorage::Dedicated) {
            mix(static_cast<std::uint64_t>(descriptor.dirFilteredStorage));
        }
        return hash;
    }

    std::optional<ScratchRequestDescriptor> make_scratch_request_descriptor(
        const ScratchRequestExtent& extent,
        const DirScratchRequest& spatialDir,
        const ScratchRequestAttachments& attachments) noexcept {
        ScratchRequestDescriptor descriptor{};
        descriptor.needOptics = attachments.needOptics;
        if (const auto* active = std::get_if<ActiveDirScratch>(&spatialDir)) {
            descriptor.needSpatialDir = true;
            descriptor.spatialDirDescriptorHash = active->_descriptorHash;
            descriptor.spatialDirScratchTier = active->_source.tier;
            descriptor.spatialDirPlaneRoles = active->_source.roles;
            descriptor.spatialDirTargetScratchTier = active->_target.tier;
            descriptor.spatialDirTargetPlaneRoles = active->_target.roles;
        }
        descriptor.requestedWidth = extent.requestedWidth;
        descriptor.requestedHeight = extent.requestedHeight;
        descriptor.needBlurred = attachments.needBlurred;
        descriptor.aliasScannerRgbFromSpatialDirFiltered = attachments.aliasScannerRgbFromSpatialDirFiltered;
        descriptor.needAux = attachments.needAux;
        descriptor.needSharedTmp = attachments.needSharedTmp;
        descriptor.needGrainFrameUniforms = attachments.needGrainFrameUniforms;
        descriptor.needGrainLayerWork = attachments.needGrainLayerWork;
        descriptor.needGrainShared = attachments.needGrainShared;
        descriptor.needGateTransmittance = attachments.needGateTransmittance;
        descriptor.needFilmDustTransmittance = attachments.needFilmDustTransmittance;
        descriptor.gateWidth = descriptor.needGateTransmittance ? attachments.gateWidth : 0;
        descriptor.gateHeight = descriptor.needGateTransmittance ? attachments.gateHeight : 0;
        if (!scratch_request_structure_is_valid(descriptor)) {
            return std::nullopt;
        }
        descriptor.generation = hash_scratch_request_descriptor(descriptor);
        return descriptor;
    }

    WorkspaceLayout::WorkspaceLayout(ScratchRequestDescriptor allocation, ScannerStorage scanner, GrainStorage grain, Spektrafilm::LegacyGrainScratchShape shape, GlareBlurStorage glareBlur) noexcept
        : _allocation(allocation), _scanner(scanner), _grain(grain), _grainShape(shape), _glareBlur(glareBlur) {
    }

    static bool select_grain_planes(Spektrafilm::LegacyGrainScratchShape grainShape, ScratchRequestAttachments& physical) noexcept {
        switch (grainShape) {
            case Spektrafilm::LegacyGrainScratchShape::None:
            case Spektrafilm::LegacyGrainScratchShape::Streamed:
                return true;
            case Spektrafilm::LegacyGrainScratchShape::StreamedShared:
                physical.needGrainShared = true;
                return true;
            case Spektrafilm::LegacyGrainScratchShape::StreamedLayers:
                physical.needGrainLayerWork = true;
                return true;
            case Spektrafilm::LegacyGrainScratchShape::StreamedLayersShared:
                physical.needGrainLayerWork = true;
                physical.needGrainShared = true;
                return true;
        }
        return false;
    }

    std::optional<WorkspaceLayout> WorkspaceLayout::create(
        const ScratchRequestExtent& extent, const DirScratchRequest& spatialDir, const ScratchRequestAttachments& attachments, Spektrafilm::LegacyGrainScratchShape grainShape) noexcept {
        if (attachments.needAux || attachments.needGrainFrameUniforms ||
            attachments.needGrainLayerWork || attachments.needGrainShared) {
            return std::nullopt;
        }
        auto physical = attachments;
        if (!select_grain_planes(grainShape, physical)) {
            return std::nullopt;
        }
        const auto* dir = std::get_if<ActiveDirScratch>(&spatialDir);
        if (attachments.aliasScannerRgbFromSpatialDirFiltered &&
            (!dir || dir->_target.roles.filteredCorrectionPlanes != 3)) {
            return std::nullopt;
        }
        const bool grainActive = grainShape != Spektrafilm::LegacyGrainScratchShape::None;
        const bool reuseRaw = grainActive && attachments.aliasScannerRgbFromSpatialDirFiltered && dir &&
                              dir->_source.roles.rawCorrectionPlanes == 3 && dir->_target.roles.rawCorrectionPlanes == 3;
        if (grainActive) {
            physical.needOptics = true;
            physical.needSharedTmp = true;
            physical.needBlurred = true;
            physical.needGrainFrameUniforms = true;
            physical.needAux = !reuseRaw;
            if (reuseRaw) {
                physical.needGrainLayerWork = false;
                physical.needGrainShared = false;
            }
        }
        const auto allocation = make_scratch_request_descriptor(extent, spatialDir, physical);
        if (!allocation) {
            return std::nullopt;
        }
        auto scanner = ScannerStorage::Absent;
        if (allocation->needOptics) {
            scanner = allocation->aliasScannerRgbFromSpatialDirFiltered ? ScannerStorage::DirFiltered : ScannerStorage::Dedicated;
        }
        auto grain = GrainStorage::Absent;
        if (grainActive) {
            grain = reuseRaw ? GrainStorage::DirRaw : GrainStorage::Dedicated;
        }
        const auto glareBlur = attachments.needBlurred ? GlareBlurStorage::Dedicated : GlareBlurStorage::Absent;
        return WorkspaceLayout(*allocation, scanner, grain, grainShape, glareBlur);
    }

    const ScratchRequestDescriptor& WorkspaceLayout::allocation() const noexcept {
        return _allocation;
    }

    ScannerStorage WorkspaceLayout::scanner_storage() const noexcept {
        return _scanner;
    }

    GrainStorage WorkspaceLayout::grain_storage() const noexcept {
        return _grain;
    }

    GlareBlurStorage WorkspaceLayout::glare_blur_storage() const noexcept {
        return _glareBlur;
    }

    Spektrafilm::LegacyGrainScratchShape WorkspaceLayout::grain_shape() const noexcept {
        return _grainShape;
    }

    bool WorkspaceLayout::grain_uses_layers() const noexcept {
        return _grainShape == Spektrafilm::LegacyGrainScratchShape::StreamedLayers ||
               _grainShape == Spektrafilm::LegacyGrainScratchShape::StreamedLayersShared;
    }

    bool WorkspaceLayout::grain_uses_shared() const noexcept {
        return _grainShape == Spektrafilm::LegacyGrainScratchShape::StreamedShared ||
               _grainShape == Spektrafilm::LegacyGrainScratchShape::StreamedLayersShared;
    }

    std::optional<WorkspaceLayout> WorkspaceLayout::with_dir_layout(
        const ActiveDirScratch::Layout& source, const ActiveDirScratch::Layout& target) const noexcept {
        const auto dir = ActiveDirScratch::create(_allocation.spatialDirDescriptorHash, source, target);
        if (!dir) {
            return std::nullopt;
        }
        ScratchRequestAttachments attachments;
        attachments.needOptics = _allocation.needOptics;
        attachments.needBlurred = _glareBlur != GlareBlurStorage::Absent;
        attachments.aliasScannerRgbFromSpatialDirFiltered = _allocation.aliasScannerRgbFromSpatialDirFiltered;
        attachments.needSharedTmp = _allocation.needSharedTmp;
        attachments.needGateTransmittance = _allocation.needGateTransmittance;
        attachments.needFilmDustTransmittance = _allocation.needFilmDustTransmittance;
        attachments.gateWidth = _allocation.gateWidth;
        attachments.gateHeight = _allocation.gateHeight;
        return create({_allocation.requestedWidth, _allocation.requestedHeight}, *dir, attachments, _grainShape);
    }

    std::optional<WorkspaceLayout> WorkspaceLayout::with_target_dir_layout() const noexcept {
        if (_allocation.dirFilteredStorage == DirFilteredStorage::HalationCarrier) {
            // Carrier backing is admitted only with identical build and final roles.
            return *this;
        }
        const ActiveDirScratch::Layout target{_allocation.spatialDirTargetScratchTier, _allocation.spatialDirTargetPlaneRoles};
        auto layout = with_dir_layout(target, target);
        if (layout && _glareBlur == GlareBlurStorage::DirTempC) {
            layout->use_dir_glare_blur();
        }
        return layout;
    }

    WorkspaceLayout WorkspaceLayout::with_dir_glare_blur() const noexcept {
        WorkspaceLayout layout = *this;
        if (_glareBlur == GlareBlurStorage::Dedicated && _scanner == ScannerStorage::DirFiltered &&
            _grain == GrainStorage::Absent &&
            full_tier2(_allocation.spatialDirScratchTier, _allocation.spatialDirPlaneRoles) &&
            full_tier2(_allocation.spatialDirTargetScratchTier, _allocation.spatialDirTargetPlaneRoles)) {
            layout.use_dir_glare_blur();
        }
        return layout;
    }

    WorkspaceLayout WorkspaceLayout::with_halation_carrier_dir_filtered() const noexcept {
        WorkspaceLayout layout = *this;
        if (_glareBlur == GlareBlurStorage::DirTempC) {
            layout._allocation.dirFilteredStorage = DirFilteredStorage::HalationCarrier;
            layout._allocation.generation = hash_scratch_request_descriptor(layout._allocation);
        }
        return layout;
    }

    void WorkspaceLayout::use_dir_glare_blur() noexcept {
        _glareBlur = GlareBlurStorage::DirTempC;
        _allocation.needBlurred = false;
        _allocation.generation = hash_scratch_request_descriptor(_allocation);
    }

    bool WorkspaceLayout::operator==(const WorkspaceLayout& other) const noexcept {
        const auto& a = _allocation;
        const auto& b = other._allocation;
        const auto rolesEqual = [](const auto& x, const auto& y) {
            return x.rawCorrectionPlanes == y.rawCorrectionPlanes && x.filteredCorrectionPlanes == y.filteredCorrectionPlanes &&
                   x.filterTempPlanes == y.filterTempPlanes && x.cachedLogRawPlanes == y.cachedLogRawPlanes;
        };
        return _scanner == other._scanner && _grain == other._grain && _grainShape == other._grainShape && _glareBlur == other._glareBlur &&
               a.needOptics == b.needOptics && a.needSpatialDir == b.needSpatialDir &&
               a.spatialDirDescriptorHash == b.spatialDirDescriptorHash && a.spatialDirScratchTier == b.spatialDirScratchTier &&
               a.spatialDirTargetScratchTier == b.spatialDirTargetScratchTier &&
               rolesEqual(a.spatialDirPlaneRoles, b.spatialDirPlaneRoles) && rolesEqual(a.spatialDirTargetPlaneRoles, b.spatialDirTargetPlaneRoles) &&
               a.dirFilteredStorage == b.dirFilteredStorage &&
               a.requestedWidth == b.requestedWidth && a.requestedHeight == b.requestedHeight &&
               a.needBlurred == b.needBlurred && a.aliasScannerRgbFromSpatialDirFiltered == b.aliasScannerRgbFromSpatialDirFiltered &&
               a.needAux == b.needAux && a.needSharedTmp == b.needSharedTmp && a.needGrainFrameUniforms == b.needGrainFrameUniforms &&
               a.needGrainLayerWork == b.needGrainLayerWork && a.needGrainShared == b.needGrainShared &&
               a.needGateTransmittance == b.needGateTransmittance && a.needFilmDustTransmittance == b.needFilmDustTransmittance &&
               a.gateWidth == b.gateWidth && a.gateHeight == b.gateHeight;
    }

} // namespace JuicerCuda::ResourceManager
