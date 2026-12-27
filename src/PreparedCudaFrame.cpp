#include "Cuda/Resources/ResourceInternals.h"
#include "PreparedCudaFrameState.h"
#include "PreparedFrameLayout.h"

#include "ProcessRoot.h"

#if defined(JUICER_TEST_SEAMS)
#include "dir_layout_observation.h"
#endif

#if defined(JUICER_TALL_FRAME_TESTS)
namespace JuicerTest {
    extern thread_local bool forceDedicatedFilter;
    void observe_filter(bool dedicated, bool carry);
} // namespace JuicerTest
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "Logging.h"
#include "Scanner.h"

#include <cuda_runtime.h>

#include "Cuda/JuicerCudaResourceOperations.h"
#include "Cuda/JuicerCudaFailure.h"
#include "Cuda/JuicerCudaResources.h"
#include "Cuda/JuicerCudaExecutor.h"
#include "Cuda/ResourceManager/JuicerCudaResourceManager.h"
#include "Cuda/Scan/JuicerCudaScannerBinding.h"

namespace JuicerProcess {

    using JuicerCuda::ResourceManager::DirWorkspaceReuse;
    using JuicerCuda::ResourceManager::WorkspaceLayout;

    namespace {

        bool dir_plane_roles_equal(
            const Spektrafilm::DirScratchPlaneRoles& a,
            const Spektrafilm::DirScratchPlaneRoles& b) noexcept {
            return a.rawCorrectionPlanes == b.rawCorrectionPlanes &&
                   a.filteredCorrectionPlanes == b.filteredCorrectionPlanes &&
                   a.filterTempPlanes == b.filterTempPlanes &&
                   a.cachedLogRawPlanes == b.cachedLogRawPlanes;
        }

        bool spatial_dir_descriptor_has_strict_yvv(
            const Spektrafilm::SpatialDirDescriptor& descriptor) noexcept {
            if (descriptor.scratchTier != Spektrafilm::DirScratchTier::Tier1IChannels ||
                descriptor.targetScratchTier != Spektrafilm::DirScratchTier::Tier2) {
                return false;
            }
            for (int component = 0; component < descriptor.filterPlan.componentCount; ++component) {
                const Spektrafilm::DirGaussianComponentPlan& plan =
                    descriptor.filterPlan.components[static_cast<std::size_t>(component)];
                if (plan.weight > 0.0f &&
                    plan.referenceOperator == Spektrafilm::DirReferenceOperator::SpektrafilmLargeYvvReflect) {
                    return true;
                }
            }
            return false;
        }

        Spektrafilm::DirScratchPlaneRoles strict_yvv_low_scratch_plane_roles() noexcept {
            Spektrafilm::DirScratchPlaneRoles roles{};
            roles.rawCorrectionPlanes = 3;
            roles.filteredCorrectionPlanes = 3;
            roles.filterTempPlanes = 2;
            roles.cachedLogRawPlanes = 0;
            return roles;
        }

        Spektrafilm::DirScratchPlaneRoles strict_yvv_single_temp_sequential_plane_roles() noexcept {
            Spektrafilm::DirScratchPlaneRoles roles{};
            roles.rawCorrectionPlanes = 3;
            roles.filteredCorrectionPlanes = 3;
            roles.filterTempPlanes = 1;
            roles.cachedLogRawPlanes = 0;
            return roles;
        }

        Spektrafilm::DirScratchPlaneRoles strict_yvv_component_streamed_plane_roles() noexcept {
            Spektrafilm::DirScratchPlaneRoles roles{};
            roles.rawCorrectionPlanes = 1;
            roles.filteredCorrectionPlanes = 3;
            roles.filterTempPlanes = 1;
            roles.cachedLogRawPlanes = 0;
            return roles;
        }

        Spektrafilm::DirScratchPlaneRoles strict_yvv_cached_lograw_alias_plane_roles() noexcept {
            Spektrafilm::DirScratchPlaneRoles roles{};
            roles.rawCorrectionPlanes = 3;
            roles.filteredCorrectionPlanes = 3;
            roles.filterTempPlanes = 3;
            roles.cachedLogRawPlanes = 3;
            return roles;
        }

        Spektrafilm::DirScratchPlaneRoles strict_yvv_cached_lograw_bg_alias_plane_roles() noexcept {
            Spektrafilm::DirScratchPlaneRoles roles = strict_yvv_cached_lograw_alias_plane_roles();
            roles.cachedLogRawPlanes = 2;
            return roles;
        }

        std::optional<WorkspaceLayout> strict_yvv_workspace_candidate(
            const WorkspaceLayout& base, Spektrafilm::DirScratchTier buildTier, const Spektrafilm::DirScratchPlaneRoles& buildRoles, Spektrafilm::DirScratchTier targetTier, const Spektrafilm::DirScratchPlaneRoles& targetRoles) noexcept {
            return base.with_dir_layout({buildTier, buildRoles}, {targetTier, targetRoles});
        }

        bool spatial_dir_alias_target_uses_build_roles(const WorkspaceLayout& layout) noexcept {
            const auto& request = layout.allocation();
            return layout.scanner_storage() == JuicerCuda::ResourceManager::ScannerStorage::DirFiltered &&
                   request.spatialDirTargetScratchTier == request.spatialDirScratchTier &&
                   dir_plane_roles_equal(request.spatialDirTargetPlaneRoles, request.spatialDirPlaneRoles);
        }

#if JUICER_DIAGNOSTICS_COMPILED
        const char* strict_yvv_candidate_label(
            const Spektrafilm::DirScratchPlaneRoles& roles) noexcept {
            if (roles.rawCorrectionPlanes == 3 &&
                roles.filterTempPlanes == 3 &&
                roles.cachedLogRawPlanes == 3) {
                return "strict_yvv_channels_aliased_forward_cached_lograw";
            }
            if (roles.rawCorrectionPlanes == 3 &&
                roles.filterTempPlanes == 3 &&
                roles.cachedLogRawPlanes == 2) {
                return "strict_yvv_channels_aliased_forward_cached_lograw_bg";
            }
            if (roles.rawCorrectionPlanes == 3 &&
                roles.filterTempPlanes == 3 &&
                roles.cachedLogRawPlanes == 0) {
                return "strict_yvv_channels_aliased_forward";
            }
            if (roles.rawCorrectionPlanes == 3 &&
                roles.filterTempPlanes == 2) {
                return "strict_yvv_low_scratch_pair";
            }
            if (roles.rawCorrectionPlanes == 3 &&
                roles.filterTempPlanes == 1) {
                return "strict_yvv_single_temp_sequential";
            }
            if (roles.rawCorrectionPlanes == 1 &&
                roles.filterTempPlanes == 1) {
                return "strict_yvv_component_streamed";
            }
            return "unknown";
        }

        void append_dir_plane_roles(std::string& msg, std::string_view prefix, const Spektrafilm::DirScratchPlaneRoles& roles) {
            const auto append = [&](const char* name, int count) {
                msg += ' ';
                msg += prefix;
                msg += name;
                msg += '=';
                msg += std::to_string(count);
            };
            append("raw_correction_planes", roles.rawCorrectionPlanes);
            append("filtered_correction_planes", roles.filteredCorrectionPlanes);
            append("filter_temp_planes", roles.filterTempPlanes);
            append("cached_log_raw_planes", roles.cachedLogRawPlanes);
        }

        void append_dir_tiers(std::string& msg, Spektrafilm::DirScratchTier tier, Spektrafilm::DirScratchTier targetTier) {
            msg += " scratch_tier=";
            msg += Spektrafilm::to_cstr(tier);
            msg += " target_scratch_tier=";
            msg += Spektrafilm::to_cstr(targetTier);
        }

        void trace_dir_request(const Spektrafilm::SpatialDirDescriptor& descriptor) {
            std::string msg = "event=spatial_dir_admission descriptor_hash=";
            msg += std::to_string(descriptor.hash);
            msg += " dir_recipe_hash=";
            msg += std::to_string(descriptor.dirRecipeHash);
            msg += " route=";
            msg += descriptor.traceRouteLabel ? descriptor.traceRouteLabel : "unknown";
            append_dir_tiers(msg, descriptor.scratchTier, descriptor.targetScratchTier);
            msg += " scratch_source=pending component_count=";
            msg += std::to_string(descriptor.filterPlan.componentCount);
            append_dir_plane_roles(msg, "", descriptor.planeRoles);
            append_dir_plane_roles(msg, "target_", descriptor.targetPlaneRoles);
            const auto appendExtent = [&](const char* field, const Spektrafilm::DirFrameExtent& extent) {
                msg += field;
                msg += std::to_string(extent.x) + "," + std::to_string(extent.y) + "," +
                       std::to_string(extent.width) + "x" + std::to_string(extent.height);
            };
            appendExtent(" render_extent=", descriptor.renderExtent);
            appendExtent(" full_frame_extent=", descriptor.fullFrameExtent);
            appendExtent(" filter_domain_extent=", descriptor.filterDomainExtent);
            JTRACE("DIR_DESCRIPTOR", msg);
        }

        void trace_dir_candidate(std::uint64_t descriptorHash, const WorkspaceLayout& candidate, int index) {
            const auto& allocation = candidate.allocation();
            std::string msg = "event=spatial_dir_scratch_candidate descriptor_hash=";
            msg += std::to_string(descriptorHash);
            msg += " candidate_index=";
            msg += std::to_string(index);
            msg += " strict_yvv_shape=";
            msg += strict_yvv_candidate_label(allocation.spatialDirPlaneRoles);
            append_dir_tiers(msg, allocation.spatialDirScratchTier, allocation.spatialDirTargetScratchTier);
            append_dir_plane_roles(msg, "", allocation.spatialDirPlaneRoles);
            append_dir_plane_roles(msg, "target_", allocation.spatialDirTargetPlaneRoles);
            JTRACE("DIR_DESCRIPTOR", msg);
        }

        void trace_dir_admission(std::uint64_t descriptorHash, const WorkspaceLayout& admitted) {
            const auto& allocation = admitted.allocation();
            std::string msg = "event=spatial_dir_scratch_admission descriptor_hash=";
            msg += std::to_string(descriptorHash);
            msg += " scratch_source=retained scratch_tier=";
            msg += Spektrafilm::to_cstr(allocation.spatialDirScratchTier);
            msg += " strict_yvv_shape=";
            msg += strict_yvv_candidate_label(allocation.spatialDirPlaneRoles);
            append_dir_plane_roles(msg, "", allocation.spatialDirPlaneRoles);
            JTRACE("DIR_DESCRIPTOR", msg);
        }

        void append_workspace_request_trace_fields(
            std::string& msg,
            const char* prefix,
            const WorkspaceLayout& request) {
            const Spektrafilm::DirScratchPlaneRoles& roles = request.allocation().spatialDirPlaneRoles;
            const Spektrafilm::DirScratchPlaneRoles& targetRoles =
                request.allocation().spatialDirTargetPlaneRoles;
            const std::string fieldPrefix = prefix && prefix[0] ? std::string(prefix) : "request";
            auto appendI32 = [&](const char* name, int value) {
                msg += " ";
                msg += fieldPrefix;
                msg += "_";
                msg += name;
                msg += "=";
                msg += std::to_string(value);
            };
            auto appendU64 = [&](const char* name, std::uint64_t value) {
                msg += " ";
                msg += fieldPrefix;
                msg += "_";
                msg += name;
                msg += "=";
                msg += std::to_string(static_cast<unsigned long long>(value));
            };
            auto appendBool = [&](const char* name, bool value) {
                appendI32(name, value ? 1 : 0);
            };
            auto appendCstr = [&](const char* name, const char* value) {
                msg += " ";
                msg += fieldPrefix;
                msg += "_";
                msg += name;
                msg += "=";
                msg += value && value[0] ? value : "unspecified";
            };

            appendBool("need_optics", request.allocation().needOptics);
            appendBool("need_spatial_dir", request.allocation().needSpatialDir);
            appendU64("spatial_dir_descriptor_hash", request.allocation().spatialDirDescriptorHash);
            appendCstr("spatial_dir_scratch_tier", Spektrafilm::to_cstr(request.allocation().spatialDirScratchTier));
            appendI32("raw_correction_planes", roles.rawCorrectionPlanes);
            appendI32("filtered_correction_planes", roles.filteredCorrectionPlanes);
            appendI32("filter_temp_planes", roles.filterTempPlanes);
            appendI32("cached_log_raw_planes", roles.cachedLogRawPlanes);
            appendCstr("spatial_dir_target_scratch_tier", Spektrafilm::to_cstr(request.allocation().spatialDirTargetScratchTier));
            appendI32("target_raw_correction_planes", targetRoles.rawCorrectionPlanes);
            appendI32("target_filtered_correction_planes", targetRoles.filteredCorrectionPlanes);
            appendI32("target_filter_temp_planes", targetRoles.filterTempPlanes);
            appendI32("target_cached_log_raw_planes", targetRoles.cachedLogRawPlanes);
            appendI32("requested_width", request.allocation().requestedWidth);
            appendI32("requested_height", request.allocation().requestedHeight);
            appendBool("need_blurred", request.allocation().needBlurred);
            appendBool(
                "alias_scanner_rgb_from_spatial_dir_filtered",
                request.allocation().aliasScannerRgbFromSpatialDirFiltered);
            appendBool("need_aux", (request.grain_storage() != JuicerCuda::ResourceManager::GrainStorage::Absent));
            appendBool("need_shared_tmp", request.allocation().needSharedTmp);
            appendBool(
                "need_grain_frame_uniforms",
                (request.grain_storage() != JuicerCuda::ResourceManager::GrainStorage::Absent));
            appendBool("need_grain_layer_work", request.grain_uses_layers());
            appendBool("need_grain_shared", request.grain_uses_shared());
            appendBool("need_gate_transmittance", request.allocation().needGateTransmittance);
        }

        void trace_workspace_request_mismatch(
            const JuicerCuda::ResourceManager::SubmissionTransaction& transaction,
            const WorkspaceLayout& activeRequest,
            const WorkspaceLayout& requestedRequest) {
            if (!JTRACE_ENABLED(1)) {
                return;
            }
            std::string msg = "event=frame_scratch_request_mismatch transaction_id=";
            msg += std::to_string(static_cast<unsigned long long>(transaction.transactionId));
            msg += " snapshot_id=";
            msg += std::to_string(static_cast<unsigned long long>(transaction.snapshot.snapshotId));
            append_workspace_request_trace_fields(msg, "active", activeRequest);
            append_workspace_request_trace_fields(msg, "requested", requestedRequest);
            JTRACE("MSADM", msg);
        }
#endif

    } // namespace

    static bool valid_grain_v2_frame(const FjFilmGrain& input, int width, int height) {
        using namespace JuicerCuda::GrainV2;
        const auto axisSupported = [renderedTexels = static_cast<double>(input.pitch)](int size) {
            return (size - 0.5) * renderedTexels < kPlacementCenterLimit;
        };
        const bool calibrated = input.sample_step[0] == 0.0 && input.sample_step[1] == 0.0;
        if (std::ranges::any_of(input.calibrated_border, [calibrated](std::uint8_t cells) {
                return cells > (calibrated ? 1 : 0);
            })) {
            return false;
        }
        const auto& [left, top, right, bottom] = input.calibrated_border;
        if (!std::isfinite(input.pitch) || input.pitch < kMinRenderedFootprint || input.pitch > kMaxFootprint ||
            !std::isfinite(input.temporal_fraction) || input.temporal_fraction < 0.F || input.temporal_fraction >= 1.F ||
            !std::isfinite(input.gain) || input.gain < 0.F ||
            !std::isfinite(input.chroma_fraction) || input.chroma_fraction < 0.F || input.chroma_fraction > 1.F ||
            width <= left + right || height <= top + bottom ||
            !axisSupported(width - left - right) ||
            !axisSupported(height - top - bottom)) {
            return false;
        }
        if (calibrated) {
            return input.sample_pitch == input.pitch;
        }
        if (!std::isfinite(input.sample_pitch) || input.sample_pitch < kMinProxySampleFootprint ||
            input.sample_pitch > kMaxFootprint) {
            return false;
        }

        enum class Axis : std::uint8_t {
            X,
            Y
        };
        const auto sampleAxisSupported = [&input, width, height](Axis axis) {
            const auto index = static_cast<std::size_t>(axis);
            const int size = axis == Axis::X ? width : height;
            const double extent = input.sample_extent[index];
            const double step = input.sample_step[index];
            const double start = input.sample_origin[index];
            if (!std::isfinite(extent) || extent <= 0.0 ||
                !std::isfinite(step) || step <= 0.0 || !std::isfinite(start) ||
                (std::ceil(extent) - 0.5) * input.sample_pitch >= kPlacementCenterLimit) {
                return false;
            }

            const auto rawEdge = [step, start](double pixel) {
                return std::fma(pixel, step, start);
            };
            if (!std::isfinite(rawEdge(0.0)) || !std::isfinite(rawEdge(size))) {
                return false;
            }
            const auto edge = [&rawEdge, extent](double pixel) {
                return std::clamp(rawEdge(pixel), 0.0, extent);
            };
            const double first = edge(0.0);
            const double last = edge(size);
            const double firstEnd = edge(1.0);
            const double lastStart = edge(size - 1.0);
            // One outward-rounded empty border can abut either Full edge,
            // but the axis and the neighbouring pixel must have support.
            return last > first &&
                   (firstEnd > first || (size > 1 && edge(2.0) > first)) &&
                   (lastStart < last || (size > 1 && edge(size - 2.0) < last));
        };
        return sampleAxisSupported(Axis::X) && sampleAxisSupported(Axis::Y);
    }

    static bool validate_legacy_grain_descriptor(
        const Root::PreparationIdentity& identity,
        const std::optional<Spektrafilm::LegacyGrainFrameDescriptor>& descriptor,
        std::string& outError) {
        if (!identity.grainActive) {
            if (descriptor.has_value()) {
                outError =
                    "CUDA received a legacy grain descriptor with legacy grain turned off.";
                return false;
            }
            return true;
        }
        if (!descriptor.has_value()) {
            outError =
                "CUDA is missing the descriptor for active legacy grain.";
            return false;
        }
        const Spektrafilm::LegacyGrainFrameDescriptor& frame = *descriptor;
        if (!frame.active ||
            frame.hash == 0 ||
            frame.recipeHash != identity.grainHash ||
            frame.capturePolarity != identity.capturePolarity ||
            frame.densityCurvesLayersHash !=
                identity.grainDensityLayersHash ||
            frame.scratchShape ==
                Spektrafilm::LegacyGrainScratchShape::None) {
            outError =
                "The legacy grain descriptor does not match the prepared grain settings.";
            return false;
        }
        return true;
    }

    static bool validate_film_juicer_effects_descriptor(
        const Root::PreparationIdentity& identity,
        const std::optional<Spektrafilm::FilmJuicerEffectsFrameDescriptor>& descriptor,
        std::string& outError) {
        if (!identity.effectsActive) {
            if (identity.effectsHash != 0 || descriptor.has_value()) {
                outError =
                    "CUDA received physical effects data while dust, scratches, and gate weave were disabled.";
                return false;
            }
            return true;
        }
        if (!descriptor.has_value()) {
            outError =
                "CUDA is missing the descriptor for active dust, scratches, or gate weave.";
            return false;
        }
        const Spektrafilm::FilmJuicerEffectsFrameDescriptor& frame =
            *descriptor;
        if (frame.hash == 0 || frame.recipeHash != identity.effectsHash) {
            outError =
                "The descriptor for dust, scratches, or gate weave does not match the prepared effect settings.";
            return false;
        }
        return true;
    }

    bool Root::PreparedCudaFrame::State::allocate_device_bytes(
        void** outPtr,
        std::size_t bytes,
        const char* label,
        JuicerCuda::Failure& outError) {
        outError = {};
        if (!outPtr || *outPtr || bytes == 0 || !label || !label[0] ||
            !resources || !deviceAllocations || !resources->deviceLedger) {
            outError.diagnostic = "invalid prepared-frame CUDA allocation request";
            return false;
        }

        JuicerCuda::TrackedDeviceAllocations::node_type node;
        if (!JuicerCuda::allocate_tracked_device_buffer(*resources, bytes, label, node, outError)) {
            return false;
        }
        void* const allocated = node.key();
        auto& records = (*deviceAllocations)->records;
        const bool collision = records.contains(allocated);
        records.insert(std::move(node));
        if (collision) {
            JuicerCuda::set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "prepared-frame allocation pointer collision");
            return false;
        }
        *outPtr = allocated;
        return true;
    }

    void Root::PreparedCudaFrame::State::detach_device_allocations() noexcept {
        // Early abort can arrive before an exact-context owner is attached.
        if (!resources || !deviceAllocations) {
            return;
        }
        const auto registration = *deviceAllocations;
        {
            const std::lock_guard lock(resources->m);
            if (registration->records.empty()) {
                resources->frameDeviceAllocations.erase(registration);
            } else {
                registration->active = false;
            }
        }
        deviceAllocations.reset();
    }

    bool Root::PreparedCudaFrame::State::transfer_remaining_device_allocations(
        JuicerCuda::Failure& outError,
        JuicerCuda::ResourceManager::ScratchRequestExtent halationCarrier) noexcept {
        using namespace JuicerCuda;
        outError = {{FJ_STATUS_SUCCESS, FJ_API_NONE, 0}, {}};
        if (!deviceAllocations) {
            return true;
        }

        auto& records = (*deviceAllocations)->records;
        std::optional<bool> producerCompleted;
        std::optional<FjStatus> waitLoss;
        const bool producerThreadMatches =
            producerStream != reinterpret_cast<void*>(cudaStreamPerThread) ||
            producerThread == std::this_thread::get_id();
        const bool producerMatches = producerThreadMatches &&
                                     resources->contextEpoch == transaction.contextEpoch;
        try {
            for (auto it = records.begin(); it != records.end();) {
                const auto record = it++;
                auto& allocation = record->second;
                Failure retireError;
                const bool alreadyComplete = allocation.frameCompletion == FrameAllocationCompletion::Proven;
                if (allocation.frameCompletion == FrameAllocationCompletion::Pending) {
                    const auto extent = record->first == scatterHalationCarrierBlock ? halationCarrier : ResourceManager::ScratchRequestExtent{};
                    if (producerMatches &&
                        retire_frame_scratch_allocation(
                            *resources, record->first, static_cast<std::size_t>(allocation.bytes()), allocation, producerStream, extent, retireError)) {
                        records.erase(record);
                        continue;
                    }
                    if (!producerCompleted.has_value()) {
                        Failure waitError;
                        if (producerMatches) {
                            producerCompleted = synchronize_frame_allocations(*resources, producerStream, waitError);
                            waitLoss = context_loss_status(waitError);
                        } else {
                            producerCompleted = false;
                        }
                    }
                    // An abort retry may retry adoption of an uncertain record.
                    // It cannot replace the failed producer wait with a new one.
                    allocation.frameCompletion = *producerCompleted
                                                     ? FrameAllocationCompletion::Proven
                                                     : FrameAllocationCompletion::LossOnly;
                    if (waitLoss) {
                        record_cleanup_context_loss(retireError, *waitLoss);
                    }
                    if (!producerMatches) {
                        JuicerCuda::set_failure(retireError, retireError.status, "frame allocation producer identity differs");
                    }
                }

                const bool completionProven = allocation.frameCompletion == FrameAllocationCompletion::Proven;
                Failure releaseError;
                if (completionProven && allocation.free_after_completion(releaseError)) {
                    records.erase(record);
                    if (context_loss(retireError)) {
                        retain_first_failure(outError, std::move(retireError));
                    }
                    continue;
                }
                if (alreadyComplete) {
                    // This buffer skipped retirement, so the free is its first failure.
                    retireError = std::move(releaseError);
                } else if (completionProven) {
                    retain_first_failure(retireError, std::move(releaseError));
                }
                if (retireError.diagnostic.empty()) {
                    JuicerCuda::set_failure(retireError, retireError.status, "frame allocation remains unreleased");
                }
                auto node = records.extract(record);
                Failure adoptionError;
                if (!adopt_failed_frame_allocation_record(*resources, node, completionProven, adoptionError)) {
                    records.insert(std::move(node));
                    retain_first_failure(retireError, std::move(adoptionError));
                }
                retain_first_failure(outError, std::move(retireError));
            }
        } catch (...) {
            JuicerLogging::discard_current_exception();
            Failure bookkeepingError;
            JuicerCuda::set_failure(bookkeepingError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "frame allocation transfer bookkeeping failed");
            retain_first_failure(outError, std::move(bookkeepingError));
        }
        return outError.status.category == FJ_STATUS_SUCCESS;
    }

    bool Root::PreparedCudaFrame::State::prepare_diffusion_resources(
        const JuicerCuda::ResourceManager::DeviceContextKey& contextKey,
        const Root::PreparationIdentity& identity,
        const Spektrafilm::DiffusionFrameSetDescriptor* frameSet,
        int requestedWidth,
        int requestedHeight,
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError) {
        outError = {};
        diffusionExecutionDescriptor = {};
        if (!frameSet) {
            if (!resources) {
                outError.diagnostic =
                    "MissingRequiredResource component=diffusion field=context_resources";
                return false;
            }
            return JuicerCuda::Diffusion::trim_inactive_diffusion_resources(
                resources->diffusion,
                contextKey,
                outError);
        }
        const Spektrafilm::ScanRoute route = identity.scanRoute;
        const Spektrafilm::ScanRouteMetadata& routeMetadata =
            Spektrafilm::scan_route_metadata(route);
        const bool printRoute = routeMetadata.printRoute;
        if (!resources || !resources->deviceLedger ||
            transaction.contextEpoch == 0 ||
            transaction.resolvedMemoryBudget.allocationCapBytes == 0 ||
            frameSet->route != route ||
            frameSet->fullFrame.width != requestedWidth ||
            frameSet->fullFrame.height != requestedHeight ||
            requestedWidth <= 0 || requestedHeight <= 0 ||
            (!printRoute && frameSet->enlarger.has_value())) {
            outError.diagnostic =
                "ResourceDescriptorMismatch component=diffusion field=preparation_request";
            return false;
        }

        const auto appendDiffusionFailureIdentity = [&]() noexcept {
            try {
                const JuicerCuda::DeviceLedgerSnapshot ledgerSnapshot =
                    resources->deviceLedger->snapshot();
                outError.diagnostic += " device_id=" + std::to_string(contextKey.deviceId);
                outError.diagnostic += " context=" + std::to_string(
                                                         static_cast<unsigned long long>(
                                                             reinterpret_cast<std::uintptr_t>(
                                                                 contextKey.contextOpaque)));
                outError.diagnostic += " epoch=" + std::to_string(
                                                       static_cast<unsigned long long>(
                                                           transaction.contextEpoch));
                outError.diagnostic += " device_budget_bytes=" + std::to_string(
                                                                     static_cast<unsigned long long>(
                                                                         transaction.resolvedMemoryBudget.deviceBudgetBytes));
                outError.diagnostic += " allocation_cap_bytes=" + std::to_string(
                                                                      static_cast<unsigned long long>(
                                                                          transaction.resolvedMemoryBudget.allocationCapBytes));
                outError.diagnostic += " ledger_reserved_bytes=" + std::to_string(
                                                                       static_cast<unsigned long long>(
                                                                           ledgerSnapshot.reservedBytes));
                outError.diagnostic += " ledger_committed_bytes=" + std::to_string(
                                                                        static_cast<unsigned long long>(
                                                                            ledgerSnapshot.committedBytes));
                outError.diagnostic += " ledger_retiring_bytes=" + std::to_string(
                                                                       static_cast<unsigned long long>(
                                                                           ledgerSnapshot.retiringBytes));
                outError.diagnostic += " frame_set_hash=" + std::to_string(
                                                                static_cast<unsigned long long>(
                                                                    frameSet->hash));
                outError.diagnostic += " execution_hash=" + std::to_string(
                                                                static_cast<unsigned long long>(
                                                                    diffusionExecutionDescriptor.hash));
                outError.diagnostic += " fft_width=" +
                                       std::to_string(diffusionExecutionDescriptor.layout.width);
                outError.diagnostic += " fft_height=" +
                                       std::to_string(diffusionExecutionDescriptor.layout.height);
                outError.diagnostic += " unique_spectra=" + std::to_string(
                                                                diffusionExecutionDescriptor.uniqueSpectrumCount);
                for (std::size_t index = 0;
                     index < diffusionExecutionDescriptor.uniqueSpectrumCount;
                     ++index) {
                    outError.diagnostic += " spectrum_key_" + std::to_string(index) + "=" +
                                           std::to_string(static_cast<unsigned long long>(
                                               diffusionExecutionDescriptor.spectrumKeys[index].hash));
                }
            } catch (...) {
                JuicerLogging::discard_current_exception();
            }
        };
        if (!Spektrafilm::build_diffusion_execution_descriptor(
                *frameSet,
                transaction.contextEpoch,
                transaction.resolvedMemoryBudget.allocationCapBytes,
                diffusionExecutionDescriptor,
                outError.diagnostic)) {
            appendDiffusionFailureIdentity();
            return false;
        }
        if (!JuicerCuda::Diffusion::prepare_diffusion_resources(
                resources->diffusion,
                contextKey,
                transaction.contextEpoch,
                resources->deviceLedger,
                *frameSet,
                diffusionExecutionDescriptor,
                cudaStreamOpaque,
                diffusionLease,
                outError)) {
            appendDiffusionFailureIdentity();
            diffusionExecutionDescriptor = {};
            return false;
        }
        return true;
    }

    bool Root::PreparedCudaFrame::State::prepare_scatter_halation_resources(
        const JuicerCuda::ResourceManager::DeviceContextKey& contextKey,
        const Root::PreparationIdentity& identity,
        const ScatterHalationFrameDescriptor* descriptor,
        const JuicerCuda::HighlightBoostDescriptor* boost,
        const Spektrafilm::DiffusionFrameSetDescriptor* frameSet,
        int requestedWidth,
        int requestedHeight,
        void* cudaStreamOpaque,
        JuicerCuda::TrackedDeviceBuffer*& donatedCarrier,
        JuicerCuda::Failure& outError) {
        outError = {};
        if (!descriptor && !boost) {
            return true;
        }
        if (!resources || !deviceAllocations || !transaction.active || transaction.committed ||
            scatterHalationDescriptor || scatterHalationFilterBlock ||
            scatterHalationCarrierBlock) {
            outError.diagnostic =
                "prepared scatter-halation resource state is not empty";
            return false;
        }

        auto& allocations = **deviceAllocations;
        const bool cameraCarrier = frameSet && frameSet->camera.has_value();
        const JuicerCuda::ScatterHalationCarrierSource carrierSource =
            cameraCarrier
                ? JuicerCuda::ScatterHalationCarrierSource::
                      CameraDiffusionStagePlanes
                : JuicerCuda::ScatterHalationCarrierSource::
                      DedicatedPreparedPlanes;
        JuicerCuda::SpatialDirRawPair rawPair;
        void* carrierBlock = nullptr;
        const auto* workspace = std::get_if<WorkspaceLayout>(&requestedWorkspace);
        if (descriptor && workspace) {
            const auto& request = workspace->allocation();
            if (request.needSpatialDir && request.spatialDirPlaneRoles.rawCorrectionPlanes == 3 &&
                request.requestedWidth == requestedWidth && request.requestedHeight == requestedHeight) {
                // Camera exposure overwrites all three dedicated planes before halation reads them.
                const bool reuseCarrier = !cameraCarrier && !JuicerCuda::ResourceManager::should_shed_spatial_dir_scratch(request);
                JuicerCuda::HalationCarrierHandoff handoff{transaction, {requestedWidth, requestedHeight}, allocations, carrierBlock};
                // Reclaim before taking the lease. Its prior-frame fence orders the
                // first halation write on this producer stream.
                if (!JuicerCuda::ResourceManager::command_checkpoint_large_scratch_transition(
                        transaction, *resources, request, cudaStreamOpaque, "halation_large_scratch_transition", outError, reuseCarrier ? &handoff : nullptr) ||
                    !ensure_scratch_workspace(*workspace, cudaStreamOpaque, outError)) {
                    return false;
                }
#if defined(JUICER_TALL_FRAME_TESTS)
                if (!JuicerTest::forceDedicatedFilter) {
#endif
                    bool canRetry = false;
                    if (!JuicerCuda::ResourceManager::command_prepare_spatial_dir_raw_pair(
                            transaction, *resources, request, cudaStreamOpaque, rawPair, canRetry, outError)) {
                        if (!canRetry) {
                            return false;
                        }
                        // The dedicated filter leaves the existing lower-memory DIR
                        // candidates available if early Y/M admission runs out of capacity.
                        outError = {};
                    }
#if defined(JUICER_TALL_FRAME_TESTS)
                }
#endif
            }
        }

        const bool dedicatedFilter = descriptor && !rawPair.y;
        ScatterHalationAllocationShape shape{};
        const auto failAdmission = [&](const char* fact, std::size_t allocated, const JuicerCuda::Failure& underlying) {
            outError.status = underlying.status;
            outError.cleanupContextLoss = underlying.cleanupContextLoss;
            if (descriptor) {
                set_scatter_halation_exact_admission_failure(
                    identity, *descriptor, requestedWidth, requestedHeight, carrierSource, shape, allocated, contextKey, transaction.contextEpoch, fact, underlying.diagnostic, outError.diagnostic);
            } else {
                outError.diagnostic = "HighlightBoostAdmissionFailure field=" + std::string(fact);
                if (!underlying.diagnostic.empty()) {
                    outError.diagnostic += " | " + underlying.diagnostic;
                }
            }
            return false;
        };
        if (cameraCarrier) {
            const JuicerCuda::Diffusion::DiffusionPreparedView diffusionView =
                diffusionLease.view();
            if (!diffusionLease.active() || !diffusionView.active ||
                diffusionView.executionDescriptor.contextEpoch !=
                    transaction.contextEpoch ||
                diffusionView.executionDescriptor.frameSetHash !=
                    frameSet->hash ||
                resources->ownerContextKey != contextKey ||
                resources->contextEpoch != transaction.contextEpoch) {
                return failAdmission("camera_diffusion_exact_context_lease", 0, {});
            }
        }

        const char* failedFact = nullptr;
        if (!derive_scatter_halation_allocation_shape(
                requestedWidth,
                requestedHeight,
                carrierSource,
                dedicatedFilter,
                descriptor,
                shape,
                failedFact)) {
            return failAdmission(failedFact, 0, {});
        }

        void* filterBlock = nullptr;
        JuicerCuda::Failure allocationError;
        if (dedicatedFilter && !allocate_device_bytes(
                                   &filterBlock,
                                   shape.filterBytes,
                                   "scatter halation filter scratch",
                                   allocationError)) {
            return failAdmission("filter_allocation_block", 0, allocationError);
        }

        if (carrierBlock) {
            const auto record = allocations.records.find(carrierBlock);
            if (record == allocations.records.end() || record->second.bytes() != shape.carrierBytes) {
                JuicerCuda::set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "halation carrier handoff size mismatch");
                return false;
            }
            donatedCarrier = &record->second;
        }
        if (!carrierBlock && carrierSource == JuicerCuda::ScatterHalationCarrierSource::DedicatedPreparedPlanes &&
            !allocate_device_bytes(
                &carrierBlock,
                shape.carrierBytes,
                descriptor ? "scatter halation dedicated carrier" : "highlight boost dedicated carrier",
                allocationError)) {
            return failAdmission("carrier_allocation_block", shape.filterBytes, allocationError);
        }

        if (shape.sweepBytes != 0 && !allocate_device_bytes(
                                         &scatterHalationSweep, shape.sweepBytes, "scatter halation line states", allocationError)) {
            return failAdmission("sweep_allocation_block", shape.filterBytes + shape.carrierBytes, allocationError);
        }

        scatterHalationFilterTemp = rawPair.y;
        scatterHalationWeightedAccumulation = rawPair.m;
        if (filterBlock) {
            auto* filterBytes = static_cast<std::byte*>(filterBlock);
            scatterHalationFilterBlock = filterBlock;
            scatterHalationFilterTemp = reinterpret_cast<float*>(filterBytes);
            scatterHalationWeightedAccumulation = reinterpret_cast<float*>(
                filterBytes + shape.filterSecondPlaneOffset);
        }
#if defined(JUICER_TALL_FRAME_TESTS)
        if (descriptor) {
            JuicerTest::observe_filter(filterBlock != nullptr, scatterHalationSweep != nullptr);
        }
#endif
        scatterHalationCarrierSource = carrierSource;
        if (carrierBlock) {
            auto* carrierBytes = static_cast<std::byte*>(carrierBlock);
            scatterHalationCarrierBlock = carrierBlock;
            scatterHalationCarrier.redSensitive =
                reinterpret_cast<float*>(carrierBytes);
            scatterHalationCarrier.greenSensitive = reinterpret_cast<float*>(
                carrierBytes + shape.carrierGreenPlaneOffset);
            scatterHalationCarrier.blueSensitive = reinterpret_cast<float*>(
                carrierBytes + shape.carrierBluePlaneOffset);
            scatterHalationCarrier.rowStrideFloats =
                static_cast<std::size_t>(requestedWidth);
        }
        scatterHalationFrameWidth = requestedWidth;
        scatterHalationFrameHeight = requestedHeight;
        if (descriptor) {
            scatterHalationDescriptor = *descriptor;
        }
        return true;
    }

    bool Root::PreparedCudaFrame::State::prepare_highlight_boost(
        const JuicerCuda::HighlightBoostDescriptor& descriptor,
        JuicerCuda::Failure& outError) {
        auto& stage = highlightBoostStage;
        void* workspace = nullptr;
        if (!allocate_device_bytes(&workspace, sizeof(JuicerCuda::HighlightBoostWorkspace), "highlight boost reduction and status", outError)) {
            return false;
        }
        stage.workspace = static_cast<JuicerCuda::HighlightBoostWorkspace*>(workspace);
        void* pinned = nullptr;
        if (!JuicerCuda::allocate_frame_status_staging(
                *resources, sizeof(JuicerCuda::HighlightBoostDisposition), pinned, stage.event, outError)) {
            return false;
        }
        stage.hostStatus = static_cast<JuicerCuda::HighlightBoostDisposition*>(pinned);
        stage.descriptor = descriptor;
        return true;
    }

    bool Root::PreparedCudaFrame::State::release_highlight_status(
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError) {
        outError = {};
        auto& boost = highlightBoostStage;
        if (!boost.hostStatus) {
            return true;
        }
        if (!resources) {
            outError.diagnostic = "CUDA resources unavailable for highlight status release";
            return false;
        }

        // Move the status event to the end of this frame's use before
        // transferring it. Freeing pinned memory can wait on later work.
        auto* const retireStream = reinterpret_cast<cudaStream_t>(cudaStreamOpaque);
        const bool needsFence = boost.eventRecorded || boost.copyPending;
        const auto recordStatus = needsFence ? cudaEventRecord(boost.event, retireStream) : cudaSuccess;
        const bool released = JuicerCuda::retire_frame_status_staging(
            *resources, boost.hostStatus, needsFence && recordStatus == cudaSuccess, recordStatus != cudaSuccess, outError);
        boost.hostStatus = nullptr;
        boost.event = nullptr;
        if (!released) {
            return false;
        }
        if (recordStatus != cudaSuccess) {
            JuicerCuda::set_failure(outError, JuicerCuda::runtime_failure_status(recordStatus), "highlight boost retirement event record failed");
            return false;
        }
        return true;
    }

    bool Root::PreparedCudaFrame::State::allocate_scan_error_stage(JuicerCuda::Failure& outError) {
        outError = {};
        return JuicerCuda::acquire_scan_error_buffer(*resources, scanErrorStage.buffer, outError);
    }

    bool Root::PreparedCudaFrame::State::release_scan_error_stage_after_use(
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError) {
        outError = {};
        ScanErrorFrameStage& stage = scanErrorStage;
        if (!stage.buffer.host) {
            return true;
        }
        if (!resources) {
            outError.diagnostic = "CUDA resources unavailable for frame scan-error stage release";
            return false;
        }

        remember_stream(cudaStreamOpaque);
        auto* const stream = reinterpret_cast<cudaStream_t>(lastCudaStreamOpaque);
        auto* const event = stage.buffer.event;
        outError.status = {FJ_STATUS_SUCCESS, FJ_API_NONE, 0};
        auto waitResult = cudaSuccess;
        if (stage.flagUsed) {
            const auto recordStatus = stage.readbackPending ? cudaSuccess : cudaEventRecord(event, stream);
            if (recordStatus == cudaSuccess) {
                if (JuicerCuda::retain_scan_error_readback(
                        *resources, stage.buffer, stage.identity, stage.readbackPending, stream, outError)) {
                    stage = {};
                    return true;
                }
                waitResult = cudaEventSynchronize(event);
            } else {
                outError = JuicerCuda::completion_failure(*resources, recordStatus, "record scan error buffer retirement failed", stream, event);
                waitResult = JuicerCuda::ResourceOperations::synchronize_stream(stream);
            }
        }
        if (waitResult == cudaSuccess) {
            JuicerCuda::Failure releaseError;
            if (!JuicerCuda::release_scan_error_buffer(*resources, stage.buffer.host, releaseError)) {
                JuicerCuda::retain_first_failure(outError, std::move(releaseError));
            }
        } else {
            JuicerCuda::retain_first_failure(outError, JuicerCuda::completion_failure(*resources, waitResult, "scan error buffer retirement wait failed", stream, event));
            JuicerCuda::quarantine_unfenced_frame_use(*resources);
        }
        stage = {};
        return outError.status.category == FJ_STATUS_SUCCESS;
    }

    bool Root::PreparedCudaFrame::State::allocate_auto_exposure_workspace(
        const JuicerCuda::AutoExposurePreviewDescriptor& descriptor,
        JuicerCuda::Failure& outError) {
        outError = {};
        const int meterWidth = descriptor.previewWidth;
        const int meterHeight = descriptor.previewHeight;
        if (meterWidth <= 0 || meterHeight <= 0) {
            outError.diagnostic = "auto-exposure meter dimensions invalid";
            return false;
        }

        const int blockX = 16;
        const int blockY = 16;
        const int gridX = (meterWidth + blockX - 1) / blockX;
        const int gridY = (meterHeight + blockY - 1) / blockY;
        const bool needsHistogram = descriptor.method == Spektrafilm::AutoExposureMethod::Median;
        const bool needsWeights = descriptor.method == Spektrafilm::AutoExposureMethod::CenterWeighted;
        const bool needsPartials = !needsHistogram;
        const int neededPartials = needsPartials ? gridX * gridY : 0;
        if (needsPartials && neededPartials <= 0) {
            outError.diagnostic = "auto-exposure partial count invalid";
            return false;
        }

        auto allocDevice = [&](auto*& ptr, std::size_t bytes, const char* label) -> bool {
            return allocate_device_bytes(
                reinterpret_cast<void**>(&ptr),
                bytes,
                label,
                outError);
        };

        AutoExposureFrameWorkspace next{};
        if (!allocDevice(next.deviceState.exposureScale, sizeof(float), "frame auto-exposure scale")) {
            return false;
        }
        if (needsHistogram &&
            (!allocDevice(next.scratch.maxYBits, sizeof(unsigned int), "frame auto-exposure maxYBits") ||
             !allocDevice(next.scratch.histogram, sizeof(unsigned int) * 2048u, "frame auto-exposure histogram"))) {
            return false;
        }
        if (needsWeights &&
            (!allocDevice(next.scratch.weightsX, static_cast<std::size_t>(meterWidth) * sizeof(float), "frame auto-exposure weightsX") ||
             !allocDevice(next.scratch.weightsY, static_cast<std::size_t>(meterHeight) * sizeof(float), "frame auto-exposure weightsY"))) {
            return false;
        }
        if (needsPartials &&
            (!allocDevice(
                 next.scratch.partialsA,
                 static_cast<std::size_t>(neededPartials) * sizeof(JuicerCudaAutoExposurePartial),
                 "frame auto-exposure partialsA") ||
             !allocDevice(
                 next.scratch.partialsB,
                 static_cast<std::size_t>(neededPartials) * sizeof(JuicerCudaAutoExposurePartial),
                 "frame auto-exposure partialsB"))) {
            return false;
        }

        next.scratch.partialCapacity = neededPartials;
        next.weightsXCapacity = needsWeights ? meterWidth : 0;
        next.weightsYCapacity = needsWeights ? meterHeight : 0;
        next.weightsWidth = 0;
        next.weightsHeight = 0;
        next.method = descriptor.method;
        next.keyHash = 0;
        next.active = true;
        autoExposureWorkspace = next;
        return true;
    }

    bool Root::PreparedCudaFrame::State::submit_frame_use_event(
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError) {
        outError = {};
        if (!resources || !transaction.active || transaction.committed) {
            outError.diagnostic = "prepared frame is not active for use-event submission";
            return false;
        }
        if (frameUseEventSubmitted) {
            return true;
        }
        remember_stream(cudaStreamOpaque);

        outError.status = {FJ_STATUS_SUCCESS, FJ_API_NONE, 0};
        const auto fence = [&](JuicerCuda::Resources& target, const char* label, bool& fenced) {
            if (fenced) {
                return;
            }
            JuicerCuda::Failure recordError;
            const auto* uses = &target == resources ? &gaussianUses : nullptr;
            const auto recording = JuicerCuda::record_frame_use_event(target, cudaStreamOpaque, label, recordError, uses);
            if (recording.recorded) {
                fenced = true;
                if (recording.retirementFailed) {
                    JuicerCuda::retain_first_failure(outError, std::move(recordError));
                }
                return;
            }
            const auto syncError = JuicerCuda::ResourceOperations::synchronize_stream(
                reinterpret_cast<cudaStream_t>(cudaStreamOpaque));
            fenced = syncError == cudaSuccess;
            if (fenced) {
                target.tableUploadPending = false;
            }
            if (fenced && !recording.retirementFailed && !JuicerCuda::context_loss(recordError)) {
#if JUICER_DIAGNOSTICS_COMPILED
                if (JTRACE_ENABLED(1)) {
                    try {
                        JTRACE("CUDALIFE", std::string("event=frame_use_event_fallback_sync label=") + label);
                    } catch (...) {
                        JuicerLogging::discard_current_exception();
                    }
                }
#endif
                return;
            }
            if (!fenced) {
                JuicerCuda::quarantine_unfenced_frame_use(target);
                std::array<char, 768> diagnostic{};
                const auto* reason = cudaGetErrorString(syncError);
                std::snprintf(diagnostic.data(), diagnostic.size(), "%s | cudaStreamSynchronize(frame use) failed: %s", recordError.diagnostic.empty() ? "frame use event submission failed" : recordError.diagnostic.c_str(), reason ? reason : "(unknown)");
                JuicerCuda::set_failure(recordError, recordError.status, diagnostic.data());
                JuicerCuda::record_cleanup_context_loss(recordError, JuicerCuda::runtime_failure_status(syncError));
            }
            JuicerCuda::retain_first_failure(outError, std::move(recordError));
        };

        fence(*resources, "frame use", frameResourcesFenced);
        if (grainStaticResources && (legacyGrainPrepared || grainStaticResources->tableUploadPending)) {
            fence(*grainStaticResources, "grain-static use", grainStaticResourcesFenced);
        }
        if (outError.status.category != FJ_STATUS_SUCCESS) {
            return false;
        }
        frameUseEventSubmitted = true;
#if JUICER_DIAGNOSTICS_COMPILED
        if (grainStaticResources && legacyGrainPrepared &&
            JTRACE_ENABLED(1)) {
            JTRACE(
                "GRAINLIFE",
                "event=grain_static_use_event_recorded before_owner_reset=1");
        }
#endif
        return true;
    }

    bool Root::PreparedCudaFrame::State::ensure_scratch_workspace(
        const WorkspaceLayout& request,
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError) {
        outError = {};
        if (!resources) {
            outError.diagnostic = "CUDA resources unavailable for frame scratch lease";
            return false;
        }
        if (scratchWorkspace.retainedLeaseActive) {
            if (scratchWorkspace.admittedLayout && !(*scratchWorkspace.admittedLayout == request)) {
#if JUICER_DIAGNOSTICS_COMPILED
                trace_workspace_request_mismatch(transaction, *scratchWorkspace.admittedLayout, request);
#endif
                outError.diagnostic = "prepared frame scratch workspace request mismatch";
                return false;
            }
            return true;
        }

        remember_stream(cudaStreamOpaque);
        if (!JuicerCuda::acquire_retained_frame_scratch_lease(
                *resources,
                transaction.leaseGeneration,
                cudaStreamOpaque,
                outError)) {
            return false;
        }
        // Cleanup keeps its projection even if the allocation command fails.
        scratchWorkspace.postFrameLayout = request;
        scratchWorkspace.retainedLeaseActive = true;
        return true;
    }

    bool Root::PreparedCudaFrame::State::release_scratch_workspace_after_use(
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError) {
        outError = {};
        FrameScratchWorkspace& workspace = scratchWorkspace;
        if (!workspace.retainedLeaseActive) {
            return true;
        }
        if (!resources) {
            outError.diagnostic = "CUDA resources unavailable for frame scratch release";
            return false;
        }

        remember_stream(cudaStreamOpaque);
        if (!JuicerCuda::release_retained_frame_scratch_lease(
                *resources,
                transaction.leaseGeneration,
                outError)) {
            if (outError.diagnostic.empty()) {
                outError.diagnostic = "retained frame scratch lease release failed";
            }
            return false;
        }
        workspace = FrameScratchWorkspace{};
        return true;
    }

    Root::PreparedCudaFrame::PreparedCudaFrame() noexcept = default;

    Root::PreparedCudaFrame::PreparedCudaFrame(std::unique_ptr<State> state) noexcept
        : _state(std::move(state)) {
    }

    Root::PreparedCudaFrame::~PreparedCudaFrame() {
        abort();
    }

    Root::PreparedCudaFrame::PreparedCudaFrame(PreparedCudaFrame&& other) noexcept
        : _state(std::move(other._state)) {
    }

    Root::PreparedCudaFrame& Root::PreparedCudaFrame::operator=(PreparedCudaFrame&& other) noexcept {
        if (this != &other) {
            abort();
            _state = std::move(other._state);
        }
        return *this;
    }

    Root::PreparedCudaFrame::WorkspaceLeaseMarker::WorkspaceLeaseMarker(
        const WorkspaceDerivation& request,
        std::uint64_t leaseGeneration) noexcept
        : _request(request), _leaseGeneration(leaseGeneration) {
    }

    bool Root::PreparedCudaFrame::WorkspaceLeaseMarker::active() const noexcept {
        return !std::holds_alternative<std::monostate>(_request) && _leaseGeneration != 0;
    }

    const WorkspaceLayout& Root::PreparedCudaFrame::WorkspaceLeaseMarker::layout() const noexcept {
        return *std::get_if<WorkspaceLayout>(&_request);
    }

    const JuicerCuda::ResourceManager::SubmissionSnapshot& Root::PreparedCudaFrame::admitted_snapshot() const noexcept {
        return _state->transaction.snapshot;
    }

    std::uint64_t Root::PreparedCudaFrame::admitted_context_epoch() const noexcept {
        return _state->transaction.contextEpoch;
    }

    bool Root::PreparedCudaFrame::active() const noexcept {
        return _state &&
               _state->resources &&
               _state->transaction.active &&
               !_state->transaction.committed;
    }

    JuicerCuda::ResourceManager::ScratchRequestDescriptor
    Root::PreparedCudaFrame::State::post_frame_scratch_request_descriptor() const noexcept {
        if (!scratchWorkspace.retainedLeaseActive || !scratchWorkspace.postFrameLayout) {
            return JuicerCuda::ResourceManager::ScratchRequestDescriptor{};
        }
        return scratchWorkspace.postFrameLayout->allocation();
    }

    Root::PreparedCudaFrame::WorkspaceLeaseMarker
    Root::PreparedCudaFrame::workspace_lease() const noexcept {
        if (!active() || std::holds_alternative<std::monostate>(_state->requestedWorkspace)) {
            return WorkspaceLeaseMarker{};
        }
        return WorkspaceLeaseMarker(_state->requestedWorkspace, _state->transaction.leaseGeneration);
    }

    const WorkspaceLayout& Root::PreparedCudaFrame::active_workspace_layout(
        const WorkspaceLeaseMarker& workspace) const noexcept {
        if (_state && _state->scratchWorkspace.retainedLeaseActive && _state->scratchWorkspace.admittedLayout &&
            _state->scratchWorkspace.admittedLayout->allocation().needSpatialDir &&
            workspace.layout().allocation().needSpatialDir &&
            _state->scratchWorkspace.admittedLayout->allocation().spatialDirDescriptorHash ==
                workspace.layout().allocation().spatialDirDescriptorHash) {
            return *_state->scratchWorkspace.admittedLayout;
        }
        return workspace.layout();
    }

    bool Root::PreparedCudaFrame::workspace_marker_matches_current_frame(
        const WorkspaceLeaseMarker& workspace) const noexcept {
        return _state &&
               _state->resources &&
               _state->transaction.active &&
               !_state->transaction.committed &&
               workspace.active() && std::holds_alternative<WorkspaceLayout>(workspace._request) &&
               workspace._leaseGeneration == _state->transaction.leaseGeneration;
    }

    bool Root::PreparedCudaFrame::validate_workspace_lease_marker(
        const WorkspaceLeaseMarker& workspace,
        std::string& outError) const {
        outError.clear();
        if (!_state || !_state->resources || !_state->transaction.active || _state->transaction.committed) {
            outError = "prepared frame is not active";
            return false;
        }
        if (!workspace.active()) {
            outError = "prepared frame workspace marker is not active";
            return false;
        }
        if (workspace._leaseGeneration != _state->transaction.leaseGeneration) {
            outError = "prepared frame workspace marker does not match current lease";
            return false;
        }
        if (std::holds_alternative<WorkspaceConstructionFailure>(workspace._request)) {
            outError = "invalid frame scratch request";
            return false;
        }
        return true;
    }

    bool Root::PreparedCudaFrame::finish(void* cudaStreamOpaque, JuicerCuda::Failure& outError) {
        outError = {};
        if (!_state || !_state->root || !_state->transaction.active || _state->transaction.committed) {
            outError.diagnostic = "prepared frame is not active";
            return false;
        }
        if (_state->highlightBoostStage.workspace && !_state->highlightBoostStage.accepted) {
            JuicerCuda::set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "highlight boost status was not accepted");
            return false;
        }
        _state->remember_stream(cudaStreamOpaque);
        if (!_state->submit_frame_use_event(cudaStreamOpaque, outError)) {
            if (outError.diagnostic.empty()) {
                JuicerCuda::set_failure(outError, outError.status, "frame use-event submission failed");
            }
            return false;
        }
        const auto postFrameScratchRequest = _state->post_frame_scratch_request_descriptor();
        JuicerCuda::Failure releaseError;
        if (!_state->release_highlight_status(
                cudaStreamOpaque,
                releaseError)) {
            outError = std::move(releaseError);
            if (outError.diagnostic.empty()) {
                JuicerCuda::set_failure(outError, outError.status, "highlight status release failed");
            }
            return false;
        }
        if (_state->diffusionLease.active() &&
            !JuicerCuda::Diffusion::release_diffusion_resources(
                _state->resources->diffusion,
                _state->diffusionLease,
                cudaStreamOpaque,
                false,
                releaseError)) {
            outError = std::move(releaseError);
            if (outError.diagnostic.empty()) {
                JuicerCuda::set_failure(outError, outError.status, "diffusion resource release failed");
            }
            return false;
        }
        if (!_state->release_scan_error_stage_after_use(cudaStreamOpaque, releaseError)) {
            outError = std::move(releaseError);
            if (outError.diagnostic.empty()) {
                JuicerCuda::set_failure(outError, outError.status, "frame scan-error stage release failed");
            }
            return false;
        }
        if (!_state->release_scratch_workspace_after_use(cudaStreamOpaque, releaseError)) {
            outError = std::move(releaseError);
            if (outError.diagnostic.empty()) {
                JuicerCuda::set_failure(outError, outError.status, "frame scratch workspace release failed");
            }
            return false;
        }
        JuicerCuda::ResourceManager::ScratchRequestExtent halationCarrier{};
        if (_state->scatterHalationDescriptor && postFrameScratchRequest.needSpatialDir &&
            !JuicerCuda::ResourceManager::should_shed_spatial_dir_scratch(postFrameScratchRequest)) {
            halationCarrier = {_state->scatterHalationFrameWidth, _state->scatterHalationFrameHeight};
        }
        if (!_state->transfer_remaining_device_allocations(releaseError, halationCarrier)) {
            outError = std::move(releaseError);
            if (outError.diagnostic.empty()) {
                JuicerCuda::set_failure(outError, outError.status, "remaining frame allocation transfer failed");
            }
            return false;
        }
        std::size_t reclaimedGaussianBytes = 0;
        if (!JuicerCuda::reap_gaussian_allocations(*_state->resources, reclaimedGaussianBytes, outError)) {
            return false;
        }
        if (!JuicerCuda::ResourceManager::command_shed_post_frame_scratch(
                _state->transaction,
                *_state->resources,
                postFrameScratchRequest,
                cudaStreamOpaque,
                "command_shed_post_frame_scratch_finish",
                outError)) {
            return false;
        }

        if (!JuicerCuda::ResourceManager::commit_submission(
                _state->transaction,
                cudaStreamOpaque,
                outError.diagnostic)) {
            return false;
        }
#if JUICER_DIAGNOSTICS_COMPILED
        if (_state->grainStaticOwner && JTRACE_ENABLED(1)) {
            const std::string message =
                std::string("event=grain_static_finish_owner_reset use_event_recorded=") +
                (_state->frameUseEventSubmitted ? "1" : "0");
            JTRACE("GRAINLIFE", message);
        }
#endif
        _state->detach_device_allocations();
        _state->gaussianUses = {};
        _state->resources = nullptr;
        _state->grainStaticResources = nullptr;
        _state->resourceOwner.reset();
        _state->grainStaticOwner.reset();
        return true;
    }

    void Root::PreparedCudaFrame::abort() noexcept {
        if (_state) {
            const auto cleanup = [this](const char* stage, auto&& release) noexcept {
                JuicerCuda::Failure failure;
                try {
                    if (release(failure)) {
                        return;
                    }
                } catch (...) {
                    JuicerLogging::discard_current_exception();
                }
                _state->recovery.observe(stage, failure);
#if JUICER_DIAGNOSTICS_COMPILED
                if (JTRACE_ENABLED(1)) {
                    try {
                        JTRACE("CUDA", std::string(stage) + " abort=1 error=" + failure.diagnostic);
                    } catch (...) {
                        JuicerLogging::discard_current_exception();
                    }
                }
#endif
            };
            auto* const stream = _state->lastCudaStreamOpaque;
            if (_state->resources && _state->transaction.active && !_state->transaction.committed) {
                cleanup("abort_frame_use_event", [&](auto& error) {
                    return _state->submit_frame_use_event(stream, error);
                });
            }
            const auto postFrameScratchRequest = _state->post_frame_scratch_request_descriptor();
            cleanup("highlight_status_release_failed", [&](auto& error) {
                return _state->release_highlight_status(stream, error);
            });
            if (_state->resources && _state->diffusionLease.active()) {
                cleanup("diffusion_resource_release_failed", [&](auto& error) {
                    return JuicerCuda::Diffusion::release_diffusion_resources(
                        _state->resources->diffusion, _state->diffusionLease, stream, true, error);
                });
            }
            cleanup("frame_scan_error_release_failed", [&](auto& error) {
                return _state->release_scan_error_stage_after_use(stream, error);
            });
            cleanup("frame_scratch_workspace_release_failed", [&](auto& error) {
                return _state->release_scratch_workspace_after_use(stream, error);
            });
            cleanup("frame_remaining_allocation_transfer_failed", [&](auto& error) {
                return _state->transfer_remaining_device_allocations(error);
            });
            if (_state->root && _state->resources && _state->transaction.active && !_state->transaction.committed) {
                cleanup("reap_gaussian_allocations_failed", [&](auto& error) {
                    std::size_t reclaimedBytes = 0;
                    return JuicerCuda::reap_gaussian_allocations(*_state->resources, reclaimedBytes, error);
                });
                cleanup("frame_post_frame_scratch_shed_failed", [&](auto& error) {
                    return JuicerCuda::ResourceManager::command_shed_post_frame_scratch(
                        _state->transaction, *_state->resources, postFrameScratchRequest, stream, "command_shed_post_frame_scratch_abort", error);
                });
            }
        }
        if (_state && _state->root && _state->transaction.active && !_state->transaction.committed) {
            JuicerCuda::ResourceManager::rollback_submission(_state->transaction);
#if JUICER_DIAGNOSTICS_COMPILED
            try {
                if (!_state->transaction.active && JTRACE_ENABLED(3)) {
                    const auto& snapshot = _state->transaction.snapshot;
                    JTRACE_VERBOSE("CUDALIFE",
                                   "event=frame_rollback snapshot_id=" + std::to_string(snapshot.snapshotId) +
                                       " instance_token=" + std::to_string(snapshot.instanceToken.value) +
                                       " use_fenced=" + (_state->frameUseEventSubmitted ? "1" : "0"));
                }
            } catch (...) {
                JuicerLogging::discard_current_exception();
            }
#endif
        }
        if (_state) {
#if JUICER_DIAGNOSTICS_COMPILED
            try {
                if (_state->grainStaticOwner && JTRACE_ENABLED(1)) {
                    const std::string message =
                        std::string("event=grain_static_abort_owner_reset use_event_recorded=") +
                        (_state->frameUseEventSubmitted ? "1" : "0");
                    JTRACE("GRAINLIFE", message);
                }
            } catch (...) {
                JuicerLogging::discard_current_exception();
            }
#endif
            if (_state->root && _state->resources && (_state->resources->completionFailed || (_state->grainStaticResources && _state->grainStaticResources->completionFailed))) {
                _state->root->invalidate_cuda_tables(_state->resources->ownerContextKey, _state->resources->contextEpoch);
            }
            _state->detach_device_allocations();
            _state->resources = nullptr;
            _state->grainStaticResources = nullptr;
            _state->resourceOwner.reset();
            _state->grainStaticOwner.reset();
        }
    }

    bool Root::PreparedCudaFrame::stage_optical_workspace(
        const WorkspaceLeaseMarker& workspace,
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (!validate_workspace_lease_marker(workspace, outError.diagnostic)) {
            return false;
        }
        const WorkspaceLayout& activeRequest = active_workspace_layout(workspace);
        if (!_state->ensure_scratch_workspace(activeRequest, cudaStreamOpaque, outError)) {
            const bool nonCapacityFailure =
                !JuicerCuda::allocation_capacity_exhausted(outError);
            _state->set_failure(
                PreparedCudaFailureStage{"acquire_frame_scratch_workspace"},
                nonCapacityFailure
                    ? "CUDA frame scratch workspace acquisition failed"
                    : "CUDA frame scratch allocation capacity exhausted");
            return false;
        }
        const auto& scratchRequest = (activeRequest).allocation();
        if (!JuicerCuda::ResourceManager::command_ensure_optics_scratch(
                _state->transaction,
                *_state->resources,
                scratchRequest,
                cudaStreamOpaque,
                outError)) {
            _state->set_failure(
                PreparedCudaFailureStage{"command_ensure_optics_scratch"},
                "CUDA optics scratch preparation failed");
            return false;
        }
        _state->scratchWorkspace.admittedLayout = activeRequest;
        _state->scratchWorkspace.postFrameLayout = activeRequest;
        return true;
    }

    bool Root::PreparedCudaFrame::prepare_spatial_dir_resources(
        const Spektrafilm::SpatialDirDescriptor& descriptor,
        const WorkspaceLeaseMarker& workspace,
        DirWorkspaceReuse reuse,
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError,
        const FjHostPreparation* hostPreparation) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (!validate_workspace_lease_marker(workspace, outError.diagnostic) || !workspace.layout().allocation().needSpatialDir) {
            if (outError.diagnostic.empty()) {
                outError.diagnostic = "spatial DIR workspace was not admitted";
            }
            return false;
        }
        if (descriptor.hash == 0 || descriptor.dirRecipeHash == 0 ||
            descriptor.filterPlan.componentCount <= 0 ||
            descriptor.filterPlan.componentCount > Spektrafilm::DirFilterPlan::kMaxComponents) {
            outError.diagnostic = "spatial DIR descriptor is invalid";
            return false;
        }
        const bool targetMatchesDescriptor =
            workspace.layout().allocation().spatialDirTargetScratchTier == descriptor.targetScratchTier &&
            dir_plane_roles_equal(
                workspace.layout().allocation().spatialDirTargetPlaneRoles,
                descriptor.targetPlaneRoles);
        const bool targetIsFusedScannerPostAlias =
            spatial_dir_alias_target_uses_build_roles(workspace.layout());
        if (workspace.layout().allocation().spatialDirDescriptorHash != descriptor.hash ||
            workspace.layout().allocation().spatialDirScratchTier != descriptor.scratchTier ||
            !dir_plane_roles_equal(workspace.layout().allocation().spatialDirPlaneRoles, descriptor.planeRoles) ||
            (!targetMatchesDescriptor && !targetIsFusedScannerPostAlias)) {
            outError.diagnostic = "spatial DIR workspace descriptor identity mismatch";
            return false;
        }
        if (!spatial_dir_roles_match_tier(descriptor.scratchTier, descriptor.planeRoles)) {
            outError.diagnostic = "spatial DIR descriptor requested unsupported scratch tier or plane roles";
            return false;
        }
        if (!spatial_dir_roles_match_tier(descriptor.targetScratchTier, descriptor.targetPlaneRoles)) {
            outError.diagnostic = "spatial DIR descriptor requested unsupported target scratch tier or plane roles";
            return false;
        }

        std::array<std::optional<WorkspaceLayout>, 6> scratchCandidates{};
        auto addScratchCandidate = [&](const std::optional<WorkspaceLayout>& selected) {
            if (!selected) {
                return;
            }
            const auto& candidate = *selected;
            for (auto& slot : scratchCandidates) {
                if (!slot) {
                    slot = candidate;
                    return;
                }
                const WorkspaceLayout& existing = *slot;
                if (existing.allocation().spatialDirScratchTier == candidate.allocation().spatialDirScratchTier &&
                    existing.allocation().spatialDirTargetScratchTier == candidate.allocation().spatialDirTargetScratchTier &&
                    dir_plane_roles_equal(existing.allocation().spatialDirPlaneRoles, candidate.allocation().spatialDirPlaneRoles) &&
                    dir_plane_roles_equal(
                        existing.allocation().spatialDirTargetPlaneRoles,
                        candidate.allocation().spatialDirTargetPlaneRoles)) {
                    return;
                }
            }
        };
        const bool strictYvv = spatial_dir_descriptor_has_strict_yvv(descriptor);
        const auto& extent = descriptor.renderExtent;
        const auto& filterExtent = descriptor.filterDomainExtent;
        bool carrierEligible = false;
        // Successful halation preparation registers one packed allocation for
        // these exact dimensions and establishes the three checked offsets.
        const bool combinedOnly = reuse == DirWorkspaceReuse::LargeFrameCombinedOnly;
        const bool allowCarrier = reuse == DirWorkspaceReuse::GlareBlurAndHalationCarrier ||
                                  (combinedOnly && JuicerCuda::ResourceManager::should_shed_spatial_dir_scratch(workspace.layout().allocation()));
        if (allowCarrier &&
            _state->scatterHalationCarrierBlock && _state->scatterHalationDescriptor && _state->deviceAllocations &&
            cudaStreamOpaque == _state->producerStream &&
            (cudaStreamOpaque != reinterpret_cast<void*>(cudaStreamPerThread) ||
             _state->producerThread == std::this_thread::get_id()) &&
            extent.x == filterExtent.x && extent.y == filterExtent.y &&
            extent.width == filterExtent.width && extent.height == filterExtent.height &&
            extent.width == _state->scatterHalationFrameWidth && extent.height == _state->scatterHalationFrameHeight) {
            const auto& plan = descriptor.filterPlan;
            // The core vertical initializes all three outputs after the source
            // build, and the active tails use the same parallel YVV operands.
            carrierEligible = plan.components[0].weight > 0.0f &&
                              std::all_of(plan.components.begin(), plan.components.begin() + plan.componentCount, [](const auto& component) {
                                  return component.weight == 0.0f ||
                                         component.referenceOperator == Spektrafilm::DirReferenceOperator::SpektrafilmLargeYvvReflect;
                              });
        }
        if (strictYvv) {
            const bool aliasTarget =
                spatial_dir_alias_target_uses_build_roles(workspace.layout());
            if (aliasTarget) {
                const Spektrafilm::DirScratchPlaneRoles cachedLogRawBuild =
                    strict_yvv_cached_lograw_alias_plane_roles();
                const Spektrafilm::DirScratchPlaneRoles cachedLogRawTarget = cachedLogRawBuild;
                addScratchCandidate(strict_yvv_workspace_candidate(
                    workspace.layout(),
                    Spektrafilm::DirScratchTier::Tier2,
                    cachedLogRawBuild,
                    Spektrafilm::DirScratchTier::Tier2,
                    cachedLogRawTarget));
                const Spektrafilm::DirScratchPlaneRoles cachedLogRawBgBuild =
                    strict_yvv_cached_lograw_bg_alias_plane_roles();
                const Spektrafilm::DirScratchPlaneRoles cachedLogRawBgTarget = cachedLogRawBgBuild;
                addScratchCandidate(strict_yvv_workspace_candidate(
                    workspace.layout(),
                    Spektrafilm::DirScratchTier::Tier2,
                    cachedLogRawBgBuild,
                    Spektrafilm::DirScratchTier::Tier2,
                    cachedLogRawBgTarget));
            }
            addScratchCandidate(workspace.layout());
            const Spektrafilm::DirScratchPlaneRoles lowScratchBuild =
                strict_yvv_low_scratch_plane_roles();
            Spektrafilm::DirScratchPlaneRoles lowScratchTarget = lowScratchBuild;
            lowScratchTarget.cachedLogRawPlanes =
                aliasTarget ? 0 : descriptor.targetPlaneRoles.cachedLogRawPlanes;
            addScratchCandidate(strict_yvv_workspace_candidate(
                workspace.layout(),
                Spektrafilm::DirScratchTier::Tier1IChannels,
                lowScratchBuild,
                aliasTarget ? Spektrafilm::DirScratchTier::Tier1IChannels : descriptor.targetScratchTier,
                lowScratchTarget));

            const Spektrafilm::DirScratchPlaneRoles singleTempBuild =
                strict_yvv_single_temp_sequential_plane_roles();
            Spektrafilm::DirScratchPlaneRoles singleTempTarget = singleTempBuild;
            singleTempTarget.cachedLogRawPlanes =
                aliasTarget ? 0 : descriptor.targetPlaneRoles.cachedLogRawPlanes;
            addScratchCandidate(strict_yvv_workspace_candidate(
                workspace.layout(),
                Spektrafilm::DirScratchTier::Tier1IChannels,
                singleTempBuild,
                aliasTarget ? Spektrafilm::DirScratchTier::Tier1IChannels : descriptor.targetScratchTier,
                singleTempTarget));

            const Spektrafilm::DirScratchPlaneRoles streamedBuild =
                strict_yvv_component_streamed_plane_roles();
            const Spektrafilm::DirScratchPlaneRoles streamedTarget = streamedBuild;
            addScratchCandidate(strict_yvv_workspace_candidate(
                workspace.layout(),
                Spektrafilm::DirScratchTier::Tier1IChannels,
                streamedBuild,
                Spektrafilm::DirScratchTier::Tier1IChannels,
                streamedTarget));
        } else {
            addScratchCandidate(workspace.layout());
        }
        if (!scratchCandidates.front()) {
            outError.diagnostic = "spatial DIR descriptor produced no supported scratch candidates";
            return false;
        }
#if JUICER_DIAGNOSTICS_COMPILED
        if (JTRACE_ENABLED(1)) {
            trace_dir_request(descriptor);
        }
#endif
        std::optional<WorkspaceLayout> admittedLayout;
        JuicerCuda::Failure scratchAdmissionError;
        bool canRetry = false;
        const JuicerCuda::SpatialDirRawPair borrowedRaw =
            _state->scatterHalationFilterBlock
                ? JuicerCuda::SpatialDirRawPair{}
                : JuicerCuda::SpatialDirRawPair{_state->scatterHalationFilterTemp, _state->scatterHalationWeightedAccumulation};
        for (std::size_t candidateIndex = 0; candidateIndex < scratchCandidates.size(); ++candidateIndex) {
            const auto& slot = scratchCandidates[candidateIndex];
            if (!slot) {
                break;
            }
            WorkspaceLayout candidate = *slot;
            if (!_state->scratchWorkspace.retainedLeaseActive &&
                !_state->ensure_scratch_workspace(candidate, cudaStreamOpaque, scratchAdmissionError)) {
                canRetry = false;
                outError = scratchAdmissionError;
                break;
            }
            // The lease stabilizes the inventory. Only Grain v2 can take temp C
            // on its own when the carrier is unavailable.
            const bool useCarrier = carrierEligible && !_state->resources->spatialDirScratch.has_owned_filtered_plane();
            if (strictYvv && reuse != DirWorkspaceReuse::None && (!combinedOnly || useCarrier)) {
                candidate = candidate.with_dir_glare_blur();
                if (useCarrier) {
                    candidate = candidate.with_halation_carrier_dir_filtered();
                }
            }
#if JUICER_DIAGNOSTICS_COMPILED
            if (JTRACE_ENABLED(1)) {
                trace_dir_candidate(descriptor.hash, candidate, static_cast<int>(candidateIndex));
            }
#endif

            const auto& scratchRequest = candidate.allocation();
            _state->scratchWorkspace.postFrameLayout = candidate;
            const bool candidateSucceeded = JuicerCuda::ResourceManager::command_ensure_spatial_dir_scratch(
                _state->transaction,
                *_state->resources,
                scratchRequest,
                cudaStreamOpaque,
                borrowedRaw,
                canRetry,
                scratchAdmissionError);
            if (!candidateSucceeded) {
                if (canRetry && candidateIndex + 1 < scratchCandidates.size() && scratchCandidates[candidateIndex + 1]) {
                    continue;
                }
                outError = scratchAdmissionError;
                break;
            }
            admittedLayout = candidate;
            _state->scratchWorkspace.admittedLayout = admittedLayout;
            _state->scratchWorkspace.postFrameLayout = admittedLayout;
            outError = {};
            break;
        }
        if (!admittedLayout) {
            if (outError.diagnostic.empty()) {
                outError.diagnostic = scratchAdmissionError.diagnostic.empty()
                                          ? "spatial DIR scratch admission failed"
                                          : scratchAdmissionError.diagnostic;
            }
            _state->set_failure(
                PreparedCudaFailureStage{"command_ensure_spatial_dir_scratch"},
                canRetry
                    ? "CUDA spatial DIR scratch allocation capacity exhausted"
                    : "CUDA spatial DIR scratch allocation failed");
            return false;
        }
#if JUICER_DIAGNOSTICS_COMPILED
        if (JTRACE_ENABLED(1)) {
            trace_dir_admission(descriptor.hash, *admittedLayout);
        }
#endif
        for (int slot = 0;
             slot < Spektrafilm::DirFilterPlan::kMaxComponents;
             ++slot) {
            const bool componentPresent =
                slot < descriptor.filterPlan.componentCount;
            const Spektrafilm::DirGaussianComponentPlan& component =
                descriptor.filterPlan.components[static_cast<std::size_t>(slot)];
            const bool activeFir =
                componentPresent && component.weight > 0.0f &&
                component.referenceOperator ==
                    Spektrafilm::DirReferenceOperator::SpektrafilmSmallFirReflect;
            const bool activeIir =
                componentPresent && component.weight > 0.0f &&
                component.referenceOperator ==
                    Spektrafilm::DirReferenceOperator::SpektrafilmLargeYvvReflect;
            if (!activeFir) {
                if (!JuicerCuda::clear_gaussian_kernel_binding(
                        *_state->resources,
                        _state->resources
                            ->spatialDirKernels[static_cast<std::size_t>(slot)],
                        outError)) {
                    _state->set_failure(
                        PreparedCudaFailureStage{
                            "command_clear_spatial_dir_kernel"},
                        "CUDA spatial DIR kernel binding clear failed");
                    return false;
                }
            } else {
                if (!JuicerCuda::ensure_spatial_dir_kernel(
                        *_state->resources,
                        {_state->resources->spatialDirKernels[static_cast<std::size_t>(slot)],
                         _state->spatialDirKernels[static_cast<std::size_t>(slot)],
                         _state->gaussianUses},
                        component.radius,
                        component.sigmaPixels,
                        outError,
                        hostPreparation)) {
                    _state->set_failure(
                        PreparedCudaFailureStage{"command_ensure_spatial_dir_kernel"},
                        "CUDA spatial DIR kernel upload failed");
                    return false;
                }
            }
            if (!activeIir) {
                if (!JuicerCuda::clear_spatial_dir_boundary_binding(
                        *_state->resources,
                        _state->resources
                            ->spatialDirBoundaries[static_cast<std::size_t>(slot)],
                        cudaStreamOpaque,
                        outError)) {
                    _state->set_failure(
                        PreparedCudaFailureStage{
                            "command_clear_spatial_dir_boundary"},
                        "CUDA spatial DIR boundary binding clear failed");
                    return false;
                }
            } else if (!JuicerCuda::ensure_spatial_dir_boundary(
                           *_state->resources,
                           _state->resources
                               ->spatialDirBoundaries[static_cast<std::size_t>(slot)],
                           component,
                           descriptor.filterDomainExtent.width / (component.halfGrid ? 2 : 1),
                           descriptor.filterDomainExtent.height / (component.halfGrid ? 2 : 1),
                           cudaStreamOpaque,
                           outError,
                           hostPreparation)) {
                _state->set_failure(
                    PreparedCudaFailureStage{
                        "command_ensure_spatial_dir_boundary"},
                    "CUDA spatial DIR reflected-boundary preparation failed");
                return false;
            }
        }
        _state->spatialDirDescriptor = descriptor;
        return true;
    }

    bool Root::PreparedCudaFrame::stage_spatial_dir_cached_log_raw_for_final_develop(
        const WorkspaceLeaseMarker& workspace,
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError) {
        outError = {};
        if (!validate_workspace_lease_marker(workspace, outError.diagnostic)) {
            return false;
        }
        const WorkspaceLayout& effectiveRequest = active_workspace_layout(workspace);
        if (!effectiveRequest.allocation().needSpatialDir ||
            effectiveRequest.allocation().spatialDirTargetPlaneRoles.cachedLogRawPlanes == 0) {
            return true;
        }
        if (effectiveRequest.allocation().spatialDirTargetPlaneRoles.cachedLogRawPlanes != 3) {
            outError.diagnostic = "spatial DIR cached log raw final target roles invalid";
            return false;
        }
        if (!_state->scratchWorkspace.retainedLeaseActive || !_state->scratchWorkspace.admittedLayout) {
            outError.diagnostic = "spatial DIR cached log raw staging requires an active scratch workspace";
            return false;
        }

        JuicerCuda::SpatialDirCachedLogRawStageStats stageStats{};
        _state->remember_stream(cudaStreamOpaque);
        const auto& scratchRequest = (effectiveRequest).allocation();
        const bool ok = JuicerCuda::ResourceManager::command_ensure_spatial_dir_cached_log_raw_stage(
            _state->transaction,
            *_state->resources,
            scratchRequest,
            cudaStreamOpaque,
            stageStats,
            outError);
        if (ok) {
            const auto staged = effectiveRequest.with_target_dir_layout();
            if (!staged) {
                outError.diagnostic = "invalid frame scratch request";
                return false;
            }
            _state->scratchWorkspace.admittedLayout = *staged;
            _state->scratchWorkspace.postFrameLayout = *staged;
        }

#if JUICER_DIAGNOSTICS_COMPILED
        if (JTRACE_ENABLED(1)) {
            const std::uint64_t descriptorHash = workspace.layout().allocation().spatialDirDescriptorHash;
            std::string msg = "event=spatial_dir_cached_log_raw_stage_for_final_develop";
            msg += " descriptor_hash=";
            msg += std::to_string(static_cast<unsigned long long>(descriptorHash));
            msg += " scratch_source=";
            msg += "retained";
            msg += " ok=";
            msg += ok ? "1" : "0";
            msg += " pending_scratch_bytes_before=";
            msg += std::to_string(static_cast<unsigned long long>(stageStats.pendingScratchBytesBefore));
            msg += " cached_log_raw_allocated_bytes=";
            msg += std::to_string(static_cast<unsigned long long>(stageStats.cachedLogRawAllocatedBytes));
            if (!outError.diagnostic.empty()) {
                msg += " error=";
                msg += outError.diagnostic;
            }
            JTRACE("DIR_DESCRIPTOR", msg);
        }
#endif
        if (!ok) {
            _state->set_failure(
                PreparedCudaFailureStage{"stage_spatial_dir_cached_log_raw_for_final_develop"},
                "CUDA spatial DIR cached log raw staging failed");
        }
        return ok;
    }

    bool Root::PreparedCudaFrame::prepare_scanner_post_effects(
        const Scanner::ScannerPostEffectsDescriptor& descriptor,
        JuicerCuda::Failure& outError,
        const FjHostPreparation* hostPreparation) {
        outError = {};
        const auto prepare = [&](JuicerCuda::Resources::DeviceGaussianKernel& slot,
                                 JuicerCuda::Resources::DeviceGaussianKernel& view,
                                 float sigma,
                                 int radius) {
            return descriptor.active() && sigma > 0.0f
                       ? build_gaussian_kernel_slot(slot, view, sigma, radius, outError, hostPreparation)
                       : JuicerCuda::clear_gaussian_kernel_binding(*_state->resources, slot, outError);
        };
        if (!prepare(
                _state->resources->scannerLensBlurKernel,
                _state->scannerLensBlur,
                descriptor.lensBlurSigmaPx,
                descriptor.lensBlurRadius) ||
            !prepare(
                _state->resources->scannerUnsharpKernel,
                _state->scannerUnsharp,
                descriptor.unsharpSigmaPx,
                descriptor.unsharpRadius) ||
            !prepare(
                _state->resources->scannerGlareKernel,
                _state->scannerGlare,
                descriptor.glareActive ? descriptor.glareBlurSigmaPx : 0.0f,
                descriptor.glareBlurRadius)) {
            return false;
        }
        _state->scannerPostEffectsDescriptor = descriptor;
        return true;
    }

    Root::PreparedCudaFrame::ScanErrorStageResult Root::PreparedCudaFrame::prepare_scan_error_stage(
        int*& outScanErrorFlag,
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError) {
        outError = {};
        outScanErrorFlag = nullptr;
        if (!_state || !_state->resources || !_state->transaction.active || _state->transaction.committed) {
            outError.diagnostic = "prepared frame is not active";
            return ScanErrorStageResult::Failed;
        }

        JuicerCuda::ScanErrorReadbackResult previousError{};
        if (!JuicerCuda::poll_scan_error_readbacks(
                *_state->resources,
                previousError,
                outError)) {
            _state->root->invalidate_cuda_tables(_state->resources->ownerContextKey, _state->resources->contextEpoch);
            _state->set_failure(
                PreparedCudaFailureStage{"scan_error_pending_readback"},
                "CUDA scan error validation failed");
            return ScanErrorStageResult::Failed;
        }
        if (previousError.status != 0) {
            _state->root->invalidate_cuda_tables(_state->resources->ownerContextKey, _state->resources->contextEpoch);
            _state->set_failure(
                PreparedCudaFailureStage{"scan_error_previous_readback"},
                "CUDA scan error validation failed");
            const bool deferredDirFailure = (previousError.status & (1 << 8)) != 0;
            outError.diagnostic = JuicerCuda::scan_error_diagnostic(previousError.status, previousError.identity);
            JTRACE("CUDA", std::string("FATAL: ") + outError.diagnostic);
            return deferredDirFailure ? ScanErrorStageResult::DeferredDirFailure : ScanErrorStageResult::Failed;
        }

        State::ScanErrorFrameStage& stage = _state->scanErrorStage;
        stage.identity.dirRecipeHash = _state->resources->filmDirHash;
        stage.identity.dirDescriptorHash = _state->spatialDirDescriptor.hash;
        outScanErrorFlag = stage.buffer.device;
        if (!outScanErrorFlag) {
            _state->set_failure(
                PreparedCudaFailureStage{"scan_error_flag_missing"},
                "CUDA scan error validation failed");
            outError.diagnostic = "scan error flag missing after allocation";
            return ScanErrorStageResult::Failed;
        }

        cudaStream_t stream = reinterpret_cast<cudaStream_t>(cudaStreamOpaque);
        stage.flagUsed = true;
        const cudaError_t flagErr = cudaMemsetAsync(outScanErrorFlag, 0, sizeof(int), stream);
        if (flagErr != cudaSuccess) {
            _state->set_failure(
                PreparedCudaFailureStage{"scan_error_flag_memset"},
                "CUDA scan error validation failed");
            outError = JuicerCuda::completion_failure(*_state->resources, flagErr, "CUDA scan error flag memset failed", stream, stage.buffer.event);
            return ScanErrorStageResult::Failed;
        }
#if defined(JUICER_TEST_SEAMS)
        JuicerTest::observe_dir_initialization(outScanErrorFlag, stream);
#endif
        return ScanErrorStageResult::Ready;
    }

    bool Root::PreparedCudaFrame::finalize_scan_error_stage(
        int* scanErrorFlag,
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError) {
        outError = {};
        if (!_state || !_state->resources || !_state->transaction.active || _state->transaction.committed) {
            outError.diagnostic = "prepared frame is not active";
            return false;
        }
        if (!scanErrorFlag) {
            _state->set_failure(
                PreparedCudaFailureStage{"scan_error_flag_missing"},
                "CUDA scan error validation failed");
            outError.diagnostic = "scan error flag missing after allocation";
            return false;
        }

        State::ScanErrorFrameStage& stage = _state->scanErrorStage;
        if (scanErrorFlag != stage.buffer.device) {
            _state->set_failure(
                PreparedCudaFailureStage{"scan_error_flag_mismatch"},
                "CUDA scan error validation failed");
            outError.diagnostic = "scan error flag does not match prepared frame stage";
            return false;
        }

        cudaEvent_t scanEvent = stage.buffer.event;
        cudaStream_t stream = reinterpret_cast<cudaStream_t>(cudaStreamOpaque);
        if (stage.buffer.host && scanEvent) {
#if defined(JUICER_TEST_SEAMS)
            JuicerTest::observe_dir_completion(scanErrorFlag, stream);
#endif
            const cudaError_t flagErr = JuicerCuda::ResourceOperations::read_scan_error(stage.buffer.host, scanErrorFlag, stream);
            if (flagErr != cudaSuccess) {
                _state->set_failure(
                    PreparedCudaFailureStage{"scan_error_flag_readback"},
                    "CUDA scan error validation failed");
                outError = JuicerCuda::completion_failure(*_state->resources, flagErr, "CUDA scan error flag readback failed", stream, stage.buffer.event);
                return false;
            }
            const cudaError_t evErr = cudaEventRecord(scanEvent, stream);
            if (evErr != cudaSuccess) {
                _state->set_failure(
                    PreparedCudaFailureStage{"scan_error_event_record"},
                    "CUDA scan error validation failed");
                outError = JuicerCuda::completion_failure(*_state->resources, evErr, "CUDA scan error event record failed", stream, stage.buffer.event);
                return false;
            }
            stage.readbackPending = true;
        } else {
            _state->set_failure(
                PreparedCudaFailureStage{"scan_error_staging_missing"},
                "CUDA scan error validation failed");
            outError.diagnostic = "scan error host/event staging missing after allocation";
            return false;
        }
        return true;
    }

    bool Root::PreparedCudaFrame::read_scan_error_flags(
        void* cudaStreamOpaque,
        int& flags,
        JuicerCuda::Failure& outError) {
        outError = {};
        if (!_state || !_state->transaction.active || _state->transaction.committed ||
            !_state->scanErrorStage.flagUsed || _state->scanErrorStage.readbackPending ||
            !_state->scanErrorStage.buffer.host) {
            JuicerCuda::set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "scan error flags are unavailable for the prepared frame");
            return false;
        }

        const auto& buffer = _state->scanErrorStage.buffer;
        auto* const stream = reinterpret_cast<cudaStream_t>(cudaStreamOpaque);
        const auto copyStatus = JuicerCuda::ResourceOperations::read_scan_error(buffer.host, buffer.device, stream);
        if (copyStatus != cudaSuccess) {
            JuicerCuda::set_failure(outError, JuicerCuda::runtime_failure_status(copyStatus), "scan error flag copy failed");
            return false;
        }
        const auto waitStatus = JuicerCuda::ResourceOperations::synchronize_stream(stream);
        if (waitStatus != cudaSuccess) {
            JuicerCuda::set_failure(outError, JuicerCuda::runtime_failure_status(waitStatus), "scan error flag wait failed");
            return false;
        }
        flags = *buffer.host;
        return true;
    }

    bool Root::PreparedCudaFrame::checkpoint_large_scratch_transition(
        const WorkspaceLeaseMarker& workspace,
        void* cudaStreamOpaque,
        const char* stageTag,
        JuicerCuda::Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (!validate_workspace_lease_marker(workspace, outError.diagnostic)) {
            return false;
        }
        if (_state->scratchWorkspace.retainedLeaseActive) {
            // Halation already ran this checkpoint before borrowing the raw pair.
            return true;
        }

        _state->remember_stream(cudaStreamOpaque);
        const auto& scratchRequest = workspace.layout().allocation();
        const char* failureStageTag =
            stageTag ? stageTag : "command_checkpoint_large_scratch_transition";
        if (!JuicerCuda::ResourceManager::command_checkpoint_large_scratch_transition(
                _state->transaction,
                *_state->resources,
                scratchRequest,
                cudaStreamOpaque,
                failureStageTag,
                outError)) {
            _state->set_failure(
                PreparedCudaFailureStage{failureStageTag},
                "CUDA large scratch transition checkpoint failed");
            return false;
        }
        return true;
    }

    bool Root::PreparedCudaFrame::build_gaussian_kernel_slot(
        JuicerCuda::Resources::DeviceGaussianKernel& kernel,
        JuicerCuda::Resources::DeviceGaussianKernel& view,
        float sigma,
        int radius,
        JuicerCuda::Failure& outError,
        const FjHostPreparation* hostPreparation) {
        outError = {};
        if (!_state || !_state->resources || !_state->transaction.active || _state->transaction.committed) {
            outError.diagnostic = "prepared frame is not active";
            return false;
        }

        if (!JuicerCuda::ensure_gaussian_kernel(
                *_state->resources,
                {kernel, view, _state->gaussianUses},
                sigma,
                radius,
                outError,
                hostPreparation)) {
            _state->set_failure(
                PreparedCudaFailureStage{"command_ensure_gaussian_kernel"},
                "CUDA gaussian kernel upload failed");
            return false;
        }
        return true;
    }

    bool Root::PreparedCudaFrame::prepare_legacy_grain_resources(
        Root& root,
        const JuicerCuda::StaticNoiseInput* noise,
        const JuicerCuda::ResourceManager::DeviceContextKey& deviceContextKey,
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError,
        const FjHostPreparation* hostPreparation) {
        outError = {};
        if (!_state || !_state->resources || !_state->transaction.active ||
            _state->transaction.committed) {
            outError.diagnostic = "prepared frame is not active";
            return false;
        }

        std::array<JuicerCuda::Resources::DeviceGaussianKernel*, 3> correlationSlots{
            &_state->resources->grainBlurKernel,
            &_state->resources->grainBlurKernelMid,
            &_state->resources->grainBlurKernelCoarse};
        const bool active = _state->legacyGrainDescriptor.has_value();
        if (active && !noise) {
            outError.diagnostic = "CUDA is missing the noise tables required by legacy grain.";
            return false;
        }

        const auto& snapshot = _state->transaction.snapshot;
        detail::GrainStaticMembershipChange membershipChange;
        if (!root.apply_grain_static_membership_and_copy_owner(
                deviceContextKey,
                _state->transaction.contextEpoch,
                _state->resources->deviceLedger,
                snapshot.instanceToken.value,
                snapshot.snapshotId,
                active,
                membershipChange,
                _state->grainStaticOwner,
                _state->grainStaticResources,
                outError)) {
            return false;
        }
        if (!active) {
            const auto clear = [&](JuicerCuda::Resources::DeviceGaussianKernel& slot) {
                return JuicerCuda::clear_gaussian_kernel_binding(*_state->resources, slot, outError);
            };
            for (auto* slot : correlationSlots) {
                if (!clear(*slot)) {
                    return false;
                }
            }
            for (auto& layer : _state->resources->grainDyeKernel) {
                for (auto& slot : layer) {
                    if (!clear(slot)) {
                        return false;
                    }
                }
            }
            return true;
        }

        const ContextCudaResourceKey contextKey{
            deviceContextKey,
            _state->transaction.contextEpoch};
        auto failPreparation = [&](const char* stageTag,
                                   const char* failurePrefix) {
            if (_state->grainStaticResources->completionFailed) {
                root.invalidate_cuda_tables(deviceContextKey, _state->transaction.contextEpoch);
            }
            root.rollback_grain_static_membership(
                contextKey,
                membershipChange);
            // The rollback may remove the last Root reference. Fence any
            // accepted noise DMA before the checked release can drain it.
            JuicerCuda::Failure fenceError;
            if (!_state->submit_frame_use_event(cudaStreamOpaque, fenceError)) {
                JuicerCuda::retain_first_failure(outError, std::move(fenceError));
            }
            _state->grainStaticResources = nullptr;
            Root::release_cuda_resources(_state->grainStaticOwner, outError);
            _state->set_failure(PreparedCudaFailureStage{stageTag}, failurePrefix);
            return false;
        };

        const Spektrafilm::LegacyGrainFrameDescriptor& descriptor =
            *_state->legacyGrainDescriptor;
        try {
            if (!JuicerCuda::wait_for_table_uploads(*_state->grainStaticResources, cudaStreamOpaque, outError)) {
                return failPreparation("wait_for_grain_uploads", "CUDA grain producer dependency failed");
            }
            const bool uploaded = JuicerCuda::ensure_grain_static_assets_uploaded(*_state->grainStaticResources, *noise, cudaStreamOpaque, outError);
            if (!uploaded) {
                return failPreparation(
                    "ensure_grain_static_assets_uploaded",
                    "CUDA grain-static upload failed");
            }

            const JuicerCuda::Resources& staticResources =
                *_state->grainStaticResources;
            if (!staticResources.noiseComplete || !staticResources.stbnData || !staticResources.wangTilesData ||
                !staticResources.wangLutData ||
                staticResources.stbnWidth <= 0 ||
                staticResources.stbnHeight <= 0 ||
                staticResources.stbnFrames <= 0 ||
                staticResources.wangWidth <= 0 ||
                staticResources.wangHeight <= 0 ||
                staticResources.wangCount <= 0 ||
                staticResources.wangColors <= 0) {
                outError.diagnostic =
                    "The prepared CUDA noise tables do not match the legacy grain settings.";
                return failPreparation(
                    "validate_grain_static_resources",
                    "CUDA grain-static identity validation failed");
            }

            const auto prepareGaussian =
                [&](const Spektrafilm::LegacyGrainGaussian& gaussian,
                    JuicerCuda::Resources::DeviceGaussianKernel& slot,
                    JuicerCuda::LegacyGrainPreparedGaussianView& outView) {
                    if (gaussian.radius <= 0) {
                        return gaussian.hash == 0 &&
                               JuicerCuda::clear_gaussian_kernel_binding(*_state->resources, slot, outError);
                    }
                    if (gaussian.hash == 0) {
                        outError.diagnostic =
                            "The Gaussian filter descriptor does not match the legacy grain settings.";
                        return false;
                    }
                    JuicerCuda::Resources::DeviceGaussianKernel view;
                    if (!build_gaussian_kernel_slot(
                            slot, view, gaussian.sigmaPx, gaussian.radius, outError, hostPreparation)) {
                        return false;
                    }
                    outView.weights = view.weights;
                    outView.radius = view.radius;
                    outView.sigma = view.sigma;
                    outView.descriptorHash = gaussian.hash;
                    outView.active = true;
                    return true;
                };

            for (std::size_t index = 0;
                 index < correlationSlots.size();
                 ++index) {
                if (!prepareGaussian(
                        descriptor.correlation[index],
                        *correlationSlots[index],
                        _state->preparedGrainCorrelation[index])) {
                    return failPreparation(
                        "prepare_legacy_grain_correlation",
                        "CUDA grain correlation Gaussian preparation failed");
                }
            }
            for (int layer = 0; layer < 3; ++layer) {
                for (int channel = 0; channel < 3; ++channel) {
                    if (!prepareGaussian(
                            descriptor.dyeCloud[static_cast<std::size_t>(layer)]
                                               [static_cast<std::size_t>(channel)],
                            _state->resources->grainDyeKernel[layer][channel],
                            _state->preparedGrainDyeCloud[layer][channel])) {
                        return failPreparation(
                            "prepare_legacy_grain_dye_cloud",
                            "CUDA grain dye-cloud Gaussian preparation failed");
                    }
                }
            }

            _state->preparedGrainDensityLayers =
                JuicerCuda::LegacyGrainPreparedDensityLayersView{};
            if (descriptor.densityCurvesLayersHash != 0) {
                const JuicerCuda::Resources& resources = *_state->resources;
                if (!resources.filmComplete || !resources.hasDensityCurvesLayers ||
                    resources.filmDensityLayersHash !=
                        descriptor.densityCurvesLayersHash) {
                    outError.diagnostic =
                        "CUDA is missing the identity of the prepared legacy grain density layers.";
                    return failPreparation(
                        "prepare_legacy_grain_density_layers",
                        "CUDA grain density-layer preparation failed");
                }
                const JuicerCuda::DeviceCurve* baseCurvesCmy[3] = {
                    &resources.densR,
                    &resources.densG,
                    &resources.densB};
                for (int channel = 0; channel < 3; ++channel) {
                    const JuicerCuda::DeviceCurve& baseCurve =
                        *baseCurvesCmy[channel];
                    if (!baseCurve.x || !baseCurve.y || baseCurve.n <= 0 ||
                        baseCurve.domainBegin < 0 ||
                        baseCurve.domainEnd < baseCurve.domainBegin ||
                        baseCurve.domainEnd >= baseCurve.n ||
                        resources.densityCurvesLayersChannelN[channel] !=
                            baseCurve.n) {
                        outError.diagnostic =
                            "The base density curve does not match the prepared legacy grain layers.";
                        return failPreparation(
                            "prepare_legacy_grain_density_layers",
                            "CUDA grain density-layer preparation failed");
                    }
                    _state->preparedGrainDensityLayers
                        .baseCurvesCmy[channel] = {
                        baseCurve.x,
                        baseCurve.y,
                        baseCurve.n,
                        baseCurve.domainBegin,
                        baseCurve.domainEnd};
                }
                for (int layer = 0; layer < 3; ++layer) {
                    for (int channel = 0; channel < 3; ++channel) {
                        const float* curve =
                            resources.densityCurvesLayers[layer][channel];
                        if (!curve) {
                            outError.diagnostic =
                                "CUDA is missing a required legacy grain density layer curve.";
                            return failPreparation(
                                "prepare_legacy_grain_density_layers",
                                "CUDA grain density-layer preparation failed");
                        }
                        _state->preparedGrainDensityLayers
                            .curves[layer][channel] = curve;
                    }
                }
                _state->preparedGrainDensityLayers.hash =
                    descriptor.densityCurvesLayersHash;
                _state->preparedGrainDensityLayers.active = true;
            }
            _state->legacyGrainPrepared = true;
        } catch (...) {
            root.rollback_grain_static_membership(contextKey, membershipChange);
            throw;
        }
        return true;
    }
    void Root::PreparedCudaFrame::mark_diffusion_work_enqueued() noexcept {
        if (!active() || !_state->diffusionLease.active()) {
            return;
        }
        JuicerCuda::Diffusion::mark_diffusion_work_enqueued(
            _state->diffusionLease);
    }

    bool Root::PreparedCudaFrame::release_diffusion_resources_after_use(
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError) {
        outError = {};
        if (!active() || !_state->resources ||
            !_state->diffusionLease.active()) {
            outError.diagnostic = "prepared diffusion lease is not active";
            return false;
        }
        _state->remember_stream(cudaStreamOpaque);
        return JuicerCuda::Diffusion::release_diffusion_resources(
            _state->resources->diffusion,
            _state->diffusionLease,
            cudaStreamOpaque,
            false,
            outError);
    }

    bool Root::PreparedCudaFrame::enqueue_highlight_boost(
        JuicerCuda::CameraFilmLinearExposurePlanes carrier,
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError) {
        if (!active()) {
            JuicerCuda::set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "highlight boost frame is inactive");
            return false;
        }
        auto& stage = _state->highlightBoostStage;
        if (!stage.workspace) {
            return true;
        }
        if (!stage.hostStatus || !stage.event || stage.eventRecorded || stage.copyPending) {
            JuicerCuda::set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "highlight boost frame status staging is invalid");
            return false;
        }
        _state->remember_stream(cudaStreamOpaque);
        auto* const stream = reinterpret_cast<cudaStream_t>(cudaStreamOpaque);
        const auto launch = JuicerCuda::launch_highlight_boost(
            stage.descriptor, carrier, _state->scatterHalationFrameWidth, _state->scatterHalationFrameHeight, stage.workspace, stream);
        if (launch.status != cudaSuccess) {
            using JuicerCuda::HighlightBoostLaunchStage;
            const char* label = "highlight boost launch failed";
            switch (launch.stage) {
                case HighlightBoostLaunchStage::Binding:
                    label = "highlight boost carrier binding failed";
                    break;
                case HighlightBoostLaunchStage::PartialReduction:
                    label = "highlight boost block reduction failed";
                    break;
                case HighlightBoostLaunchStage::FinalReduction:
                    label = "highlight boost final reduction failed";
                    break;
                case HighlightBoostLaunchStage::Apply:
                    label = "highlight boost apply failed";
                    break;
                case HighlightBoostLaunchStage::None:
                    break;
            }
            JuicerCuda::set_failure(outError, JuicerCuda::runtime_failure_status(launch.status), label);
            return false;
        }
        // Publish the staging dependency before the copy. After an API error,
        // retirement still needs a completion witness for that stream.
        stage.copyPending = true;
        if (const auto copyStatus = cudaMemcpyAsync(stage.hostStatus, &stage.workspace->disposition, sizeof(*stage.hostStatus), cudaMemcpyDeviceToHost, stream); copyStatus != cudaSuccess) {
            JuicerCuda::set_failure(outError, JuicerCuda::runtime_failure_status(copyStatus), "highlight boost status readback failed");
            return false;
        }
        if (const auto eventStatus = cudaEventRecord(stage.event, stream); eventStatus != cudaSuccess) {
            JuicerCuda::set_failure(outError, JuicerCuda::runtime_failure_status(eventStatus), "highlight boost status event record failed");
            return false;
        }
        stage.eventRecorded = true;
        return true;
    }

    bool Root::PreparedCudaFrame::check_highlight_boost(JuicerCuda::Failure& outError) {
        if (!active()) {
            JuicerCuda::set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "highlight boost frame is inactive");
            return false;
        }
        auto& stage = _state->highlightBoostStage;
        if (!stage.workspace) {
            return true;
        }
        if (!stage.hostStatus || !stage.eventRecorded) {
            JuicerCuda::set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "highlight boost status was not submitted");
            return false;
        }
        if (const auto status = cudaEventSynchronize(stage.event); status != cudaSuccess) {
            JuicerCuda::set_failure(outError, JuicerCuda::runtime_failure_status(status), "highlight boost status event wait failed");
            return false;
        }
        stage.copyPending = false;
        using JuicerCuda::HighlightBoostDisposition;
        switch (*stage.hostStatus) {
            case HighlightBoostDisposition::Applied:
            case HighlightBoostDisposition::Bypass:
                stage.accepted = true;
                return true;
            case HighlightBoostDisposition::InvalidCarrier:
                JuicerCuda::set_failure(outError, {FJ_STATUS_UNSUPPORTED_INPUT, FJ_API_NONE, 0}, "HighlightBoostInvalidCarrier");
                return false;
            case HighlightBoostDisposition::PeakOverflow:
                JuicerCuda::set_failure(outError, {FJ_STATUS_UNSUPPORTED_INPUT, FJ_API_NONE, 0}, "HighlightBoostPeakOverflow");
                return false;
        }
        JuicerCuda::set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "invalid highlight boost disposition");
        return false;
    }

    void Root::PreparedCudaFrame::mark_auto_exposure_weights_built(
        const AutoExposureWeightsExtent& weights) noexcept {
        if (!_state || !_state->resources || !_state->transaction.active || _state->transaction.committed) {
            return;
        }
        State::AutoExposureFrameWorkspace& workspace = _state->autoExposureWorkspace;
        workspace.weightsWidth = weights.width;
        workspace.weightsHeight = weights.height;
    }

    void Root::PreparedCudaFrame::mark_auto_exposure_metered(
        const AutoExposureMeteredResult& result) noexcept {
        if (!_state || !_state->resources || !_state->transaction.active || _state->transaction.committed) {
            return;
        }
        State::AutoExposureFrameWorkspace& workspace = _state->autoExposureWorkspace;
        workspace.keyHash = result.keyHash;
    }

    bool Root::PreparedCudaFrame::record_use(
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError) {
        outError = {};
        if (!_state || !_state->resources || !_state->transaction.active ||
            _state->transaction.committed) {
            outError.diagnostic = "prepared frame is not active for use-event submission";
            return false;
        }
        if (_state->frameUseEventSubmitted) {
            return true;
        }
        if (!_state->submit_frame_use_event(cudaStreamOpaque, outError)) {
            _state->set_failure(
                PreparedCudaFailureStage{"submit_frame_use_event"},
                "CUDA prepared-frame use fencing failed");
            return false;
        }
        return true;
    }

    const char* Root::PreparedCudaFrame::failure_stage_tag() const noexcept {
        return _state ? _state->failureStageTag : "prepare_frame";
    }

    const char* Root::PreparedCudaFrame::failure_prefix() const noexcept {
        return _state ? _state->failurePrefix : "CUDA prepared frame failed";
    }

    Root::PreparedCudaFrame Root::prepare_cuda_frame(
        const JuicerCuda::ResourceManager::DeviceContextKey& deviceContextKey,
        const JuicerCuda::ResourceManager::SubmissionSnapshot& snapshot,
        const PreparedFrameInput& request,
        const AutoExposureBufferRequest& autoExposureBufferRequest,
        void* cudaStreamOpaque,
        JuicerCuda::PendingContextLossRecovery& recovery,
        JuicerCuda::Failure& outError,
        const FjHostPreparation* hostPreparation) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        PreparedCudaFrame frame = create_prepared_frame(cudaStreamOpaque, recovery, outError);
        if (!frame._state) {
            return frame;
        }
        return prepare_cuda_frame(std::move(frame), deviceContextKey, snapshot, request, autoExposureBufferRequest, cudaStreamOpaque, outError, hostPreparation);
    }

    Root::PreparedCudaFrame Root::create_prepared_frame(
        void* cudaStreamOpaque, JuicerCuda::PendingContextLossRecovery& recovery, JuicerCuda::Failure& outError) {
        outError = {};
        std::unique_ptr<PreparedCudaFrame::State> state;
        try {
            state = std::make_unique<PreparedCudaFrame::State>(recovery);
        } catch (...) {
            outError.diagnostic = "failed to allocate CUDA prepared frame";
            return PreparedCudaFrame{};
        }

        PreparedCudaFrame frame(std::move(state));
        frame._state->root = this;
        frame._state->remember_stream(cudaStreamOpaque);
        frame._state->producerStream = cudaStreamOpaque;
        if (cudaStreamOpaque == reinterpret_cast<void*>(cudaStreamPerThread)) {
            frame._state->producerThread = std::this_thread::get_id();
        }
        frame._state->set_failure(
            PreparedCudaFailureStage{"prepare_cuda_frame"},
            "CUDA prepared frame failed");
        return frame;
    }

    Root::PreparedCudaFrame Root::prepare_cuda_frame(
        PreparedCudaFrame frame,
        const JuicerCuda::ResourceManager::DeviceContextKey& deviceContextKey,
        const JuicerCuda::ResourceManager::SubmissionSnapshot& snapshot,
        const PreparedFrameInput& request,
        const AutoExposureBufferRequest& autoExposureBufferRequest,
        void* cudaStreamOpaque,
        JuicerCuda::Failure& outError,
        const FjHostPreparation* hostPreparation) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        const Spektrafilm::ScanRoute route = request.identity.scanRoute;
        const Spektrafilm::ScanRouteMetadata& routeMetadata =
            Spektrafilm::scan_route_metadata(route);
        const bool printRoute = routeMetadata.printRoute;
        const auto appendRoute = [&]() noexcept {
            try {
                if (!outError.diagnostic.empty()) {
                    outError.diagnostic += ' ';
                }
                outError.diagnostic += "route=";
                outError.diagnostic += routeMetadata.key;
            } catch (...) {
                JuicerLogging::discard_current_exception();
            }
        };
        const auto recordFailure = [&](const char* stageTag, const char* prefix) {
            frame._state->recovery.observe(stageTag, outError);
            frame._state->set_failure(
                PreparedCudaFailureStage{stageTag},
                prefix);
            appendRoute();
        };
        const OutputGamutRecipe& outputGamut = request.outputGamut;
        // Explicit views supply these identities independently; reject conflicting bindings before submission.
        if (request.focused.route != route || request.identity.capturePolarity != routeMetadata.capturePolarity) {
            outError.diagnostic = "ResourceDescriptorMismatch component=cuda_frame_preparation field=route_identity";
            recordFailure(
                "validate_cuda_frame_preparation_request",
                "CUDA frame preparation request validation failed");
            return frame;
        }
        if (request.highlightBoostDescriptor
                ? request.highlightBoostDescriptor->recipeHash == 0 || request.highlightBoostDescriptor->recipeHash != request.identity.highlightBoostHash
                : request.identity.highlightBoostHash != 0) {
            outError.diagnostic = "ResourceDescriptorMismatch component=highlight_boost field=recipe_hash";
            recordFailure("validate_highlight_boost", "CUDA highlight boost request validation failed");
            return frame;
        }
        if (request.focused.outputGamut.enabled != outputGamut.enabled ||
            request.focused.outputGamut.recipeHash != outputGamut.hash ||
            (outputGamut.enabled && request.focused.outputGamut.cmax.empty()) ||
            (!outputGamut.enabled && !request.focused.outputGamut.cmax.empty())) {
            outError.diagnostic = "ResourceDescriptorMismatch component=cuda_frame_preparation field=output_gamut_binding";
            recordFailure(
                "validate_cuda_frame_preparation_request",
                "CUDA frame preparation request validation failed");
            return frame;
        }
        if (!validate_legacy_grain_descriptor(
                request.identity,
                request.legacyGrainDescriptor,
                outError.diagnostic)) {
            recordFailure(
                "validate_legacy_grain_descriptor",
                "CUDA Legacy grain descriptor validation failed");
            return frame;
        }
        if (!validate_film_juicer_effects_descriptor(
                request.identity,
                request.effectsDescriptor,
                outError.diagnostic)) {
            recordFailure(
                "validate_film_juicer_effects_descriptor",
                "CUDA effects descriptor validation failed");
            return frame;
        }
        frame._state->legacyGrainDescriptor =
            request.legacyGrainDescriptor;
        frame._state->effectsDescriptor = request.effectsDescriptor;
        if (printRoute) {
            if (!request.print) {
                outError.diagnostic = "CUDA is missing the print preparation request.";
                recordFailure(
                    "build_print_resource_descriptors",
                    "CUDA print resource descriptor construction failed");
                return frame;
            }
            frame._state->printDescriptors = request.print->descriptors;
            frame._state->printPreflashRawCmy = request.print->preflashRawCmy;
            frame._state->printNormalizer = request.print->normalizer;
        }
        if (request.identity.grainActive && !request.noise) {
            outError.diagnostic = "CUDA is missing the noise tables required by legacy grain.";
            appendRoute();
            frame.abort();
            return frame;
        }
        if (request.grainV2 && !valid_grain_v2_frame(*request.grainV2, request.requestedWidth, request.requestedHeight)) {
            const char* prefix = printRoute ? "print Grain v2 binding failed: invalid frame" : "direct Grain v2 binding failed: invalid frame";
            const char* detail = cudaGetErrorString(cudaErrorInvalidValue);
            std::array<char, 128> diagnostic{};
            const auto length = std::snprintf(diagnostic.data(), diagnostic.size(), "%s: %s", prefix, detail ? detail : "(unknown)");
            JuicerCuda::set_failure(outError, JuicerCuda::runtime_failure_status(cudaErrorInvalidValue), length < 0 ? prefix : diagnostic.data());
            frame._state->set_failure(
                PreparedCudaFailureStage{printRoute ? "print_grain_v2_binding" : "direct_grain_v2_binding"},
                prefix);
            return frame;
        }
        std::shared_ptr<JuicerCuda::DeviceAllocationLedger> deviceLedger;
        if (!begin_submission(
                frame._state->transaction,
                snapshot,
                deviceLedger,
                outError)) {
            recordFailure(
                "begin_submission",
                "CUDA frame begin_submission failed");
            return frame;
        }
        frame._state->recovery.submissionAdmitted = true;
        if (!derive_workspace_layout(
                request.identity,
                request.spatialDirDescriptor,
                request.scannerPostEffects,
                request.diffusionFrameSetDescriptor,
                request.scatterHalationDescriptor,
                request.legacyGrainDescriptor,
                request.grainV2 != nullptr,
                request.effectsDescriptor,
                request.identity.capturePolarity,
                request.requestedWidth,
                request.requestedHeight,
                deviceContextKey,
                frame._state->transaction.contextEpoch,
                frame._state->requestedWorkspace,
                outError.diagnostic)) {
            recordFailure(
                "derive_cuda_frame_workspace_request",
                "CUDA frame workspace derivation failed");
            frame.abort();
            return frame;
        }
        if (!resolve_cuda_frame_resources(
                deviceContextKey,
                frame._state->transaction.contextEpoch,
                frame._state->transaction.resolvedMemoryBudget,
                deviceLedger,
                frame._state->resourceOwner,
                frame._state->resources,
                outError)) {
            recordFailure(
                "resolve_cuda_resources",
                "CUDA frame resource acquisition failed");
            frame.abort();
            return frame;
        }
        if (!JuicerCuda::wait_for_table_uploads(*frame._state->resources, cudaStreamOpaque, outError)) {
            recordFailure("wait_for_table_uploads", "CUDA table producer dependency failed");
            frame.abort();
            return frame;
        }
        try {
            auto& resources = *frame._state->resources;
            const std::lock_guard lock(resources.m);
            frame._state->deviceAllocations = resources.frameDeviceAllocations.emplace(resources.frameDeviceAllocations.end());
        } catch (...) {
            JuicerLogging::discard_current_exception();
            JuicerCuda::set_failure(outError, {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0}, "failed to register frame device allocations");
            recordFailure("register_frame_device_allocations", "CUDA prepared-frame allocation registration failed");
            frame.abort();
            return frame;
        }
        if (request.grainV2 && !JuicerCuda::ensure_grain_v2_uploaded(
                                   *frame._state->resources, *request.grainV2, frame._state->grainV2Bank, outError)) {
            recordFailure("prepare_grain_v2", "CUDA Grain v2 bank preparation failed");
            frame.abort();
            return frame;
        }
        if (request.grainV2 &&
            JuicerCuda::GrainV2::proxy_sample_bound(request.grainV2->sample_extent, request.grainV2->sample_step) >
                JuicerCuda::GrainV2::kProxySerialSamples) {
            if (!frame._state->allocate_device_bytes(&frame._state->grainV2ProxyWorkspace,
                                                     sizeof(JuicerCuda::GrainV2::ProxyWorkspace),
                                                     "Film proxy transmission reduction",
                                                     outError)) {
                recordFailure("prepare_film_proxy", "CUDA Film proxy workspace preparation failed");
                frame.abort();
                return frame;
            }
        }

        if (!frame._state->prepare_diffusion_resources(
                deviceContextKey,
                request.identity,
                request.diffusionFrameSetDescriptor,
                request.requestedWidth,
                request.requestedHeight,
                cudaStreamOpaque,
                outError)) {
            recordFailure(
                "prepare_diffusion_resources",
                "CUDA diffusion resource preparation failed");
            frame.abort();
            return frame;
        }
        // The map keeps this node stable through preparation. Abort can release it on any failed step.
        JuicerCuda::TrackedDeviceBuffer* donatedCarrier = nullptr;
        if (!frame._state->prepare_scatter_halation_resources(
                deviceContextKey,
                request.identity,
                request.scatterHalationDescriptor,
                request.highlightBoostDescriptor,
                request.diffusionFrameSetDescriptor,
                request.requestedWidth,
                request.requestedHeight,
                cudaStreamOpaque,
                donatedCarrier,
                outError)) {
            recordFailure(
                "prepare_scatter_halation_resources",
                "CUDA scatter-halation resource preparation failed");
            frame.abort();
            return frame;
        }
        if (request.highlightBoostDescriptor &&
            !frame._state->prepare_highlight_boost(*request.highlightBoostDescriptor, outError)) {
            recordFailure("prepare_highlight_boost", "CUDA highlight boost resource preparation failed");
            frame.abort();
            return frame;
        }
        if (!JuicerCuda::prepare_focused_route_resources(
                *frame._state->resources,
                request.focused,
                cudaStreamOpaque,
                outError)) {
            recordFailure(
                "prepare_focused_route_resources",
                "CUDA focused route resource preparation failed");
            frame.abort();
            return frame;
        }
        if (printRoute) {
            const bool printPrepared = JuicerCuda::prepare_print_resources(
                *frame._state->resources, *request.print, cudaStreamOpaque, outError);
            if (!printPrepared) {
                recordFailure(
                    "prepare_print_resources",
                    "CUDA print resource preparation failed");
                frame.abort();
                return frame;
            }
        }
        frame._state->capturePolarity =
            request.identity.capturePolarity;
        frame._state->scanRoute =
            request.identity.scanRoute;
        frame._state->focusedInputRgbToXyz = request.focused.inputRgbToXyz;
        frame._state->focusedInputXyzAdapt = request.focused.inputXyzAdapt;
        frame._state->focusedXyzToLinearSrgb = request.focused.xyzToLinearSrgb;
        frame._state->focusedApplyInputChromaticAdapt = request.focused.applyInputChromaticAdapt;
        frame._state->focusedScannerColor = request.scannerColor;
        frame._state->focusedScannerSpectra = JuicerCuda::bind_scanner_spectra(request.focused.scannerTables);
        frame._state->focusedOutputGamutTransform =
            outputGamut.enabled ? std::optional{outputGamut.transform} : std::nullopt;
        const Scanner::ScannerPostEffectsDescriptor inactivePost{};
        if (!frame.prepare_scanner_post_effects(
                request.scannerPostEffects ? *request.scannerPostEffects : inactivePost,
                outError,
                hostPreparation)) {
            recordFailure("prepare_scanner_post_effects", "CUDA scanner post-effect preparation failed");
            frame.abort();
            return frame;
        }
        if (!request.spatialDirDescriptor || request.spatialDirDescriptor->hash == 0) {
            for (auto& slot : frame._state->resources->spatialDirKernels) {
                if (!JuicerCuda::clear_gaussian_kernel_binding(*frame._state->resources, slot, outError)) {
                    recordFailure("clear_spatial_dir_kernel", "CUDA spatial DIR kernel binding clear failed");
                    frame.abort();
                    return frame;
                }
            }
        }
        if (!frame._state->allocate_scan_error_stage(outError)) {
            recordFailure(
                "allocate_scan_error_stage",
                "CUDA scan error staging allocation failed");
            frame.abort();
            return frame;
        }
        auto& scanIdentity = frame._state->scanErrorStage.identity;
        const auto& admitted = frame._state->transaction;
        scanIdentity.contextEpoch = admitted.contextEpoch;
        scanIdentity.profileKey = request.identity.filmProfileKey;
        scanIdentity.scanRoute = static_cast<int>(request.identity.scanRoute);
        scanIdentity.capturePolarity = static_cast<int>(request.identity.capturePolarity);
        scanIdentity.submissionId = admitted.snapshot.snapshotId;
        scanIdentity.frameToken = admitted.snapshot.frameToken.value;
        scanIdentity.scannerHash = admitted.snapshot.keyDigests.scannerHash;
        scanIdentity.scannedProfileAssetVersion = printRoute ? request.identity.paperProfileAssetVersionToken
                                                             : request.identity.filmProfileAssetVersionToken;
        scanIdentity.paperProfileKey = request.identity.paperProfileKey;
        if (autoExposureBufferRequest.enabled &&
            !frame._state->allocate_auto_exposure_workspace(
                autoExposureBufferRequest.descriptor,
                outError)) {
            recordFailure(
                "allocate_auto_exposure_workspace",
                "CUDA auto-exposure workspace allocation failed");
            frame.abort();
            return frame;
        }
        // A thumbnail omits grain for this frame while preserving the instance's Legacy resources.
        if (!request.thumbnail && !frame.prepare_legacy_grain_resources(
                                      *this,
                                      request.noise,
                                      deviceContextKey,
                                      cudaStreamOpaque,
                                      outError,
                                      hostPreparation)) {
            frame._state->recovery.observe(frame.failure_stage_tag(), outError);
            appendRoute();
            frame.abort();
            return frame;
        }
#if JUICER_DIAGNOSTICS_COMPILED
        JuicerLogging::trace_best_effort(3, "GRAINLIFE", [&] {
            const auto& resources = *frame._state->resources;
            const auto* noise = frame._state->grainStaticResources;
            std::string slots;
            const auto appendSlot = [&](const auto& slot) {
                slots += ' ';
                slots += std::to_string(reinterpret_cast<std::uintptr_t>(slot.weights));
            };
            appendSlot(resources.grainBlurKernel);
            appendSlot(resources.grainBlurKernelMid);
            appendSlot(resources.grainBlurKernelCoarse);
            for (const auto& layer : resources.grainDyeKernel) {
                for (const auto& slot : layer) {
                    appendSlot(slot);
                }
            }
            return "event=legacy_bindings context=" + std::to_string(reinterpret_cast<std::uintptr_t>(deviceContextKey.contextOpaque)) +
                   " epoch=" + std::to_string(frame._state->transaction.contextEpoch) +
                   " thumbnail=" + std::to_string(request.thumbnail) +
                   " layers=" + std::to_string(resources.hasDensityCurvesLayers) +
                   " noise_input=" + std::to_string(request.noise && !request.noise->stbn.empty()) +
                   " noise=" + std::to_string(reinterpret_cast<std::uintptr_t>(noise ? noise->stbnData : nullptr)) +
                   "," + std::to_string(reinterpret_cast<std::uintptr_t>(noise ? noise->wangTilesData : nullptr)) +
                   "," + std::to_string(reinterpret_cast<std::uintptr_t>(noise ? noise->wangLutData : nullptr)) +
                   " slots=" + slots;
        });
#endif
        // Once the frame is published, even cancellation must fence work on the successor's stream.
        if (donatedCarrier) {
            donatedCarrier->frameCompletion = JuicerCuda::FrameAllocationCompletion::Pending;
        }
        return frame;
    }


} // namespace JuicerProcess
