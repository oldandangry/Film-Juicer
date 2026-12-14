#include "Cuda/Resources/ResourceInternals.h"

#include "Cuda/JuicerCudaResourceOperations.h"
#include "Cuda/JuicerCudaHostViews.h"
#include "Cuda/JuicerCudaDriver.h"
#include "Cuda/JuicerCudaPayloads.h"
#include "Cuda/ResourceManager/JuicerCudaResourceCore.h"
#include "Cuda/ResourceManager/JuicerCudaResourceManager.h"

#include "SpectralData.h"
#include "GamutCompression.h"
#include "Scanner.h"
#include "JuicerDirBoundary.h"
#include "juicer_host_preparation.h"

#include "Logging.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <new>
#include <numeric>
#include <atomic>
#include <span>
#include <sstream>
#include <exception>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace JuicerCuda {

    template <typename T>
    static void free_tracked_device_ptr_locked(Resources& resources, T*& pointer, Failure& failure) noexcept {
        free_owned_device_noexcept(resources, std::exchange(pointer, nullptr), &failure);
    }

    template <typename T>
    static bool acquire_scratch_plane(
        Resources& resources,
        std::unique_lock<std::mutex>& lock,
        T*& outPtr,
        std::size_t bytes,
        const char* label,
        Failure& outError) {
        // The active submission holds the owner. The optics and DIR views can
        // borrow each other's planes and the independently sized shared plane.
        const auto context = resources.ownerContextKey;
        const auto epoch = resources.contextEpoch;
        const auto lease = resources.retainedScratchLeaseGeneration;
        const auto optics = resources.scannerScratch;
        const auto dir = resources.spatialDirScratch;
        const auto* shared = resources.sharedTmpPlane;
        const auto sharedCapacity = resources.sharedTmpCapacityElements;
        const auto sharedWidth = resources.sharedTmpWidth;
        const auto sharedHeight = resources.sharedTmpHeight;

        void* pending = nullptr;
        lock.unlock();
        const bool allocated = allocate_owned_device(resources, &pending, bytes, label, outError);
        lock.lock();
        if (resources.ownerContextKey == context && resources.contextEpoch == epoch &&
            resources.retainedScratchLeaseGeneration == lease &&
            !resources.contextInvalidatedByProvenLoss && !resources.frameUseFenceQuarantined &&
            resources.scannerScratch == optics && resources.spatialDirScratch == dir &&
            resources.sharedTmpPlane == shared && resources.sharedTmpCapacityElements == sharedCapacity &&
            resources.sharedTmpWidth == sharedWidth && resources.sharedTmpHeight == sharedHeight) {
            outPtr = static_cast<T*>(pending);
            return allocated;
        }

        if (allocated || allocation_capacity_exhausted(outError)) {
            set_failure(outError, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "scratch allocation identity changed");
        }
        if (pending) {
            Failure cleanup;
            if (!free_unpublished_scratch_plane(resources, lock, pending, cleanup)) {
                outError = std::move(cleanup);
            }
        }
        return false;
    }

    void free_optics_scratch(Resources& resources, Resources::DeviceOpticsScratch& s, Failure& failure) noexcept {
        free_tracked_device_ptr_locked(resources, s.rgbR, failure);
        free_tracked_device_ptr_locked(resources, s.rgbG, failure);
        free_tracked_device_ptr_locked(resources, s.rgbB, failure);
        free_tracked_device_ptr_locked(resources, s.blurred, failure);
        s.blurredCapacityElements = 0;
        free_tracked_device_ptr_locked(resources, s.aux, failure);
        free_tracked_device_ptr_locked(
            resources,
            s.grainFrameUniforms,
            failure);
        free_tracked_device_ptr_locked(resources, s.grainTmp, failure);
        free_tracked_device_ptr_locked(resources, s.grainTmpShared, failure);
        s.tmp = nullptr;
        s.width = 0;
        s.height = 0;
        s.capacityElements = 0;
    }

    static bool retire_optics_blur_locked(Resources& resources, Resources::DeviceOpticsScratch& scratch, void* stream, const char* label, Failure& failure) {
        if (!scratch.blurred) {
            return true;
        }
        if (!retire_ptr_locked(resources, scratch.blurred, scratch.blurredCapacityElements * sizeof(float), Resources::RetireKind::DeviceFree, stream, label, failure, true)) {
            return false;
        }
        scratch.blurred = nullptr;
        scratch.blurredCapacityElements = 0;
        return true;
    }

    static bool retire_optics_scratch_locked(Resources& resources, Resources::DeviceOpticsScratch& s, void* cudaStreamOpaque, const char* label, Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        const size_t planeBytes = s.capacityElements * sizeof(float);
        if (s.rgbR) {
            if (!retire_ptr_locked(resources, s.rgbR, planeBytes, Resources::RetireKind::DeviceFree, cudaStreamOpaque, label, outError, true)) {
                return false;
            }
            s.rgbR = nullptr;
        }
        if (s.rgbG) {
            if (!retire_ptr_locked(resources, s.rgbG, planeBytes, Resources::RetireKind::DeviceFree, cudaStreamOpaque, label, outError, true)) {
                return false;
            }
            s.rgbG = nullptr;
        }
        if (s.rgbB) {
            if (!retire_ptr_locked(resources, s.rgbB, planeBytes, Resources::RetireKind::DeviceFree, cudaStreamOpaque, label, outError, true)) {
                return false;
            }
            s.rgbB = nullptr;
        }
        if (!retire_optics_blur_locked(resources, s, cudaStreamOpaque, label, outError)) {
            return false;
        }
        if (s.aux) {
            if (!retire_ptr_locked(resources, s.aux, planeBytes, Resources::RetireKind::DeviceFree, cudaStreamOpaque, label, outError, true)) {
                return false;
            }
            s.aux = nullptr;
        }
        if (s.grainFrameUniforms) {
            if (!retire_ptr_locked(
                    resources,
                    s.grainFrameUniforms,
                    sizeof(GrainFrameUniforms),
                    Resources::RetireKind::DeviceFree,
                    cudaStreamOpaque,
                    label,
                    outError,
                    true)) {
                return false;
            }
            s.grainFrameUniforms = nullptr;
        }
        if (s.grainTmp) {
            if (!retire_ptr_locked(resources, s.grainTmp, planeBytes, Resources::RetireKind::DeviceFree, cudaStreamOpaque, label, outError, true)) {
                return false;
            }
            s.grainTmp = nullptr;
        }
        if (s.grainTmpShared) {
            if (!retire_ptr_locked(resources, s.grainTmpShared, planeBytes, Resources::RetireKind::DeviceFree, cudaStreamOpaque, label, outError, true)) {
                return false;
            }
            s.grainTmpShared = nullptr;
        }

        s.tmp = nullptr;
        s.width = 0;
        s.height = 0;
        s.capacityElements = 0;
        return true;
    }

    void free_spatial_dir_scratch(Resources& resources, Resources::DeviceSpatialDirScratch& s, Failure& failure) noexcept {
        free_tracked_device_ptr_locked(resources, s.rawCorrectionY, failure);
        free_tracked_device_ptr_locked(resources, s.rawCorrectionM, failure);
        s.width = 0;
        s.height = 0;
        s.capacityElements = 0;
        free_tracked_device_ptr_locked(resources, s.rawCorrectionC, failure);
        free_tracked_device_ptr_locked(resources, s.filteredCorrectionY, failure);
        free_tracked_device_ptr_locked(resources, s.filteredCorrectionM, failure);
        free_tracked_device_ptr_locked(resources, s.filteredCorrectionC, failure);
        free_tracked_device_ptr_locked(resources, s.filterTempM, failure);
        free_tracked_device_ptr_locked(resources, s.filterTempC, failure);
        free_tracked_device_ptr_locked(resources, s.logRawB, failure);
        free_tracked_device_ptr_locked(resources, s.logRawG, failure);
        free_tracked_device_ptr_locked(resources, s.logRawR, failure);
        s.filterTemp = nullptr;
    }

    static bool retire_spatial_dir_scratch_locked(
        Resources& resources, Resources::DeviceSpatialDirScratch& scratch, void* streamOpaque, const char* label, Failure& outError, bool keepRawPair = false, std::unique_lock<std::mutex>* leaseLock = nullptr) {
        const auto bytes = scratch.capacityElements * sizeof(float);
        const std::array planes{
            &scratch.rawCorrectionY, &scratch.rawCorrectionM, &scratch.rawCorrectionC, &scratch.filteredCorrectionY, &scratch.filteredCorrectionM, &scratch.filteredCorrectionC, &scratch.filterTempM, &scratch.filterTempC, &scratch.logRawB, &scratch.logRawG, &scratch.logRawR};
        for (auto** plane : std::span(planes).subspan(keepRawPair ? 2 : 0)) {
            if (!*plane) {
                continue;
            }
            const bool retired = leaseLock
                                     ? retire_leased_scratch_plane(resources, *leaseLock, *plane, bytes, streamOpaque, label, outError)
                                     : retire_ptr_locked(resources, *plane, bytes, Resources::RetireKind::DeviceFree, streamOpaque, label, outError, true);
            if (!retired) {
                return false;
            }
            *plane = nullptr;
        }
        scratch.filterTemp = nullptr;
        if (!keepRawPair) {
            scratch.width = 0;
            scratch.height = 0;
            scratch.capacityElements = 0;
        }
        return true;
    }

    void free_shared_tmp_plane(Resources& resources, Failure& failure) noexcept {
        free_tracked_device_ptr_locked(
            resources,
            resources.sharedTmpPlane,
            failure);
        resources.sharedTmpPlane = nullptr;
        resources.sharedTmpWidth = 0;
        resources.sharedTmpHeight = 0;
        resources.sharedTmpCapacityElements = 0;
    }

    static bool optics_base_live_locked(const Resources& resources) noexcept {
        const auto& scratch = resources.scannerScratch;
        return scratch.rgbR || scratch.rgbG || scratch.rgbB ||
               scratch.grainFrameUniforms;
    }

    static bool optics_any_live_locked(const Resources::DeviceOpticsScratch& scratch) noexcept {
        return scratch.rgbR || scratch.rgbG || scratch.rgbB ||
               scratch.blurred || scratch.aux ||
               scratch.grainTmp || scratch.grainTmpShared ||
               scratch.grainFrameUniforms;
    }

    static bool optics_transition_retires_scratch(
        const Resources::DeviceOpticsScratch& scratch,
        const ResourceManager::ScratchRequestDescriptor& request,
        std::size_t requiredElements) noexcept {
        const bool baseLive = scratch.rgbR && scratch.rgbG && scratch.rgbB;
        return !request.needOptics || scratch.capacityElements < requiredElements ||
               (request.aliasScannerRgbFromSpatialDirFiltered ? baseLive : !baseLive);
    }

    static std::size_t optics_stage_live_bytes_locked(
        const Resources::DeviceOpticsScratch& scratch) noexcept {
        const std::size_t planeBytes = scratch.capacityElements * sizeof(float);
        std::size_t bytes = 0;
        auto addPlane = [&](const float* ptr) noexcept {
            if (ptr) {
                bytes += planeBytes;
            }
        };
        addPlane(scratch.rgbR);
        addPlane(scratch.rgbG);
        addPlane(scratch.rgbB);
        bytes += scratch.blurredCapacityElements * sizeof(float);
        addPlane(scratch.aux);
        if (scratch.grainFrameUniforms) {
            bytes += sizeof(GrainFrameUniforms);
        }
        addPlane(scratch.grainTmp);
        addPlane(scratch.grainTmpShared);
        return bytes;
    }

    static bool spatial_dir_base_live_locked(const Resources& resources) noexcept {
        const auto& scratch = resources.spatialDirScratch;
        return scratch.rawCorrectionY || scratch.rawCorrectionM || scratch.rawCorrectionC ||
               scratch.filteredCorrectionY || scratch.filteredCorrectionM ||
               scratch.filteredCorrectionC || scratch.filterTempM || scratch.filterTempC ||
               scratch.logRawB || scratch.logRawG || scratch.logRawR;
    }

    static std::size_t spatial_dir_stage_live_bytes_locked(
        const Resources::DeviceSpatialDirScratch& scratch) noexcept {
        const std::size_t planeBytes = scratch.capacityElements * sizeof(float);
        std::size_t bytes = 0;
        auto addPlane = [&](const float* ptr) noexcept {
            if (ptr) {
                bytes += planeBytes;
            }
        };
        addPlane(scratch.rawCorrectionY);
        addPlane(scratch.rawCorrectionM);
        addPlane(scratch.rawCorrectionC);
        addPlane(scratch.filteredCorrectionY);
        addPlane(scratch.filteredCorrectionM);
        addPlane(scratch.filteredCorrectionC);
        addPlane(scratch.filterTempM);
        addPlane(scratch.filterTempC);
        addPlane(scratch.logRawB);
        addPlane(scratch.logRawG);
        addPlane(scratch.logRawR);
        return bytes;
    }

    static bool spatial_dir_scratch_has_required_roles_locked(
        const Resources::DeviceSpatialDirScratch& scratch,
        const Spektrafilm::DirScratchPlaneRoles& planeRoles,
        bool needOwnedFiltered) noexcept {
        const bool hasThreeRaw =
            scratch.rawCorrectionY && scratch.rawCorrectionM && scratch.rawCorrectionC;
        const bool rawCorrectionMatch =
            (planeRoles.rawCorrectionPlanes == 3 && hasThreeRaw) ||
            (planeRoles.rawCorrectionPlanes == 1 && scratch.rawCorrectionY);
        const bool tier1Base =
            rawCorrectionMatch &&
            (!needOwnedFiltered ||
             (scratch.filteredCorrectionY && scratch.filteredCorrectionM && scratch.filteredCorrectionC));
        if (!tier1Base) {
            return false;
        }
        const bool hasAliasedForwardTemps =
            scratch.filterTempM && scratch.filterTempC;
        const bool channelTempsMatch =
            planeRoles.filterTempPlanes == 1 ||
            (planeRoles.filterTempPlanes == 2 && scratch.filterTempM) ||
            (planeRoles.filterTempPlanes == 3 && hasAliasedForwardTemps);
        const bool cachedLogRawMatch =
            planeRoles.cachedLogRawPlanes == 0 ||
            (planeRoles.cachedLogRawPlanes == 2 &&
             scratch.logRawB && scratch.logRawG) ||
            (planeRoles.cachedLogRawPlanes == 3 &&
             scratch.logRawB && scratch.logRawG && scratch.logRawR);
        return channelTempsMatch && cachedLogRawMatch;
    }

    static bool spatial_dir_scratch_has_retained_final_roles_locked(
        const Resources::DeviceSpatialDirScratch& scratch,
        const Spektrafilm::DirScratchPlaneRoles& planeRoles) noexcept {
        if (scratch.has_owned_filtered_plane() &&
            (!scratch.filteredCorrectionY || !scratch.filteredCorrectionM || !scratch.filteredCorrectionC)) {
            return false;
        }
        const bool cachedLogRawCompatible =
            (planeRoles.cachedLogRawPlanes == 0 &&
             scratch.logRawB == nullptr && scratch.logRawG == nullptr && scratch.logRawR == nullptr) ||
            (planeRoles.cachedLogRawPlanes == 2 && scratch.logRawR == nullptr) ||
            (planeRoles.cachedLogRawPlanes == 3);
        if (!cachedLogRawCompatible) {
            return false;
        }
        const bool filterTempsCompatible =
            planeRoles.filterTempPlanes == 3 ||
            (planeRoles.filterTempPlanes == 2 && !scratch.filterTempC) ||
            (!scratch.filterTempM && !scratch.filterTempC);
        return filterTempsCompatible;
    }

    static bool spatial_dir_request_needs_shared_tmp_plane(
        const Spektrafilm::DirScratchPlaneRoles& planeRoles) noexcept {
        return planeRoles.filterTempPlanes > 0;
    }

    static bool retire_shared_tmp_plane_locked(
        Resources& resources,
        void* cudaStreamOpaque,
        const char* label,
        Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (!resources.sharedTmpPlane) {
            return true;
        }

        const std::size_t bytes = resources.sharedTmpCapacityElements * sizeof(float);
        if (!retire_ptr_locked(
                resources,
                resources.sharedTmpPlane,
                bytes,
                Resources::RetireKind::DeviceFree,
                cudaStreamOpaque,
                label ? label : "shared tmp plane",
                outError,
                true)) {
            return false;
        }
        resources.sharedTmpPlane = nullptr;
        resources.sharedTmpWidth = 0;
        resources.sharedTmpHeight = 0;
        resources.sharedTmpCapacityElements = 0;
        resources.scannerScratch.tmp = nullptr;
        resources.spatialDirScratch.filterTemp = nullptr;
        return true;
    }

    static bool retire_orphaned_shared_tmp_plane_locked(
        Resources& resources,
        void* cudaStreamOpaque,
        const char* label,
        Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (!resources.sharedTmpPlane) {
            return true;
        }
        if (optics_base_live_locked(resources) || spatial_dir_base_live_locked(resources)) {
            return true;
        }
        return retire_shared_tmp_plane_locked(
            resources,
            cudaStreamOpaque,
            label ? label : "orphaned shared tmp plane",
            outError);
    }


    bool acquire_retained_frame_scratch_lease(
        Resources& resources,
        std::uint64_t leaseGeneration,
        void* cudaStreamOpaque,
        Failure& outError) {
        outError = {};
        if (leaseGeneration == 0) {
            outError.diagnostic = "retained frame scratch lease generation is invalid";
            return false;
        }

        const std::lock_guard<std::mutex> lock(resources.m);
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }
        if (!reap_retire_queue_checked_locked(resources, outError)) {
            return false;
        }

        if (resources.retainedScratchLeaseGeneration == leaseGeneration) {
            return true;
        }
        if (resources.retainedScratchLeaseGeneration != 0) {
            outError.diagnostic =
                "retained frame scratch lease is already active under the serialized render contract";
            return false;
        }
        if (!wait_for_frame_use_events_locked(
                resources,
                cudaStreamOpaque,
                "retained frame scratch lease",
                outError)) {
            return false;
        }
        resources.retainedScratchLeaseGeneration = leaseGeneration;
        return true;
    }

    bool release_retained_frame_scratch_lease(
        Resources& resources,
        std::uint64_t leaseGeneration,
        Failure& outError) {
        outError = {};
        if (leaseGeneration == 0) {
            outError.diagnostic = "retained frame scratch lease generation is invalid";
            return false;
        }

        const std::lock_guard<std::mutex> lock(resources.m);
        if (resources.retainedScratchLeaseGeneration == 0) {
            return true;
        }
        if (resources.retainedScratchLeaseGeneration != leaseGeneration) {
            outError.diagnostic = "retained frame scratch lease generation mismatch";
            return false;
        }
        resources.retainedScratchLeaseGeneration = 0;
        return true;
    }

    static bool rollback_dir_acquisition(
        Resources& resources, std::unique_lock<std::mutex>& lock, std::span<float* const> acquired, const char* label, Failure& outError);

    bool ensure_retained_spatial_dir_cached_log_raw_stage(
        Resources& resources,
        std::uint64_t leaseGeneration,
        const ResourceManager::ScratchRequestDescriptor& scratchRequest,
        void*,
        SpatialDirCachedLogRawStageStats& outStats,
        bool& outCanRetry,
        Failure& outError) {
        outStats = SpatialDirCachedLogRawStageStats{};
        outCanRetry = false;
        outError = {};
        if (leaseGeneration == 0) {
            outError.diagnostic = "retained spatial DIR cached log raw stage lease generation is invalid";
            return false;
        }
        if (!ResourceManager::scratch_request_descriptor_is_valid(scratchRequest)) {
            outError.diagnostic = "retained spatial DIR cached log raw stage request invalid";
            return false;
        }
        if (scratchRequest.dirFilteredStorage == ResourceManager::DirFilteredStorage::HalationCarrier) {
            outError.diagnostic = "carrier-backed spatial DIR requires source-built log exposure";
            return false;
        }
        if (scratchRequest.requestedWidth <= 0 || scratchRequest.requestedHeight <= 0) {
            outError.diagnostic = "retained spatial DIR cached log raw stage dimensions invalid";
            return false;
        }

        const std::size_t widthElements = static_cast<std::size_t>(scratchRequest.requestedWidth);
        const std::size_t heightElements = static_cast<std::size_t>(scratchRequest.requestedHeight);
        if (widthElements > (std::numeric_limits<std::size_t>::max() / heightElements)) {
            outError.diagnostic = "retained spatial DIR cached log raw stage element count overflow";
            return false;
        }
        const std::size_t requiredElements = widthElements * heightElements;
        if (requiredElements == 0 ||
            requiredElements > (std::numeric_limits<std::size_t>::max() / sizeof(float))) {
            outError.diagnostic = "retained spatial DIR cached log raw stage byte count overflow";
            return false;
        }
        std::unique_lock<std::mutex> lock(resources.m);
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }
        if (resources.retainedScratchLeaseGeneration != leaseGeneration) {
            outError.diagnostic = "retained spatial DIR cached log raw stage lease generation mismatch";
            return false;
        }
        if (!reap_retire_queue_checked_locked(resources, outError)) {
            return false;
        }

        Resources::DeviceSpatialDirScratch& scratch = resources.spatialDirScratch;
        outStats.pendingScratchBytesBefore = resources.retireScratchBytes;
        if (scratch.width != scratchRequest.requestedWidth ||
            scratch.height != scratchRequest.requestedHeight ||
            scratch.capacityElements < requiredElements ||
            !scratch.filteredCorrectionY || !scratch.filteredCorrectionM ||
            !scratch.filteredCorrectionC) {
            outError.diagnostic = "retained spatial DIR cached log raw stage missing filtered correction residency";
            return false;
        }
        if (scratch.logRawB && scratch.logRawG && scratch.logRawR) {
            return true;
        }

        const std::size_t bytes = scratch.capacityElements * sizeof(float);
        auto candidate = scratch;
        std::array<float*, 3> acquired{};
        std::size_t count = 0;
        const auto ensurePlane = [&](float*& plane, const char* label) {
            if (plane) {
                return true;
            }
            if (!acquire_scratch_plane(resources, lock, plane, bytes, label, outError)) {
                return false;
            }
            acquired[count++] = plane;
            return true;
        };

        if (!ensurePlane(candidate.logRawB, "retained spatial DIR final logRawB") ||
            !ensurePlane(candidate.logRawG, "retained spatial DIR final logRawG") ||
            !ensurePlane(candidate.logRawR, "retained spatial DIR final logRawR")) {
            outCanRetry = rollback_dir_acquisition(resources, lock, std::span(acquired).first(count), "spatial DIR cached log raw rollback failed: ", outError) &&
                          allocation_capacity_exhausted(outError);
            return false;
        }
        scratch = candidate;
        outStats.cachedLogRawAllocatedBytes = count * bytes;
        return true;
    }

    bool reclaim_large_scratch_transition(
        Resources& resources,
        const ResourceManager::ScratchRequestDescriptor& scratchRequest,
        void* cudaStreamOpaque,
        LargeScratchTransitionReclaimStats& outStats,
        Failure& outError,
        HalationCarrierHandoff* handoff) {
        outStats = LargeScratchTransitionReclaimStats{};
        outError = {};
        if (!ResourceManager::scratch_request_descriptor_is_valid(scratchRequest)) {
            outError.diagnostic = "large scratch transition request descriptor is invalid";
            return false;
        }
        const std::size_t requestedWidth = static_cast<std::size_t>(scratchRequest.requestedWidth);
        const std::size_t requestedHeight = static_cast<std::size_t>(scratchRequest.requestedHeight);
        if (requestedHeight != 0 &&
            requestedWidth > (std::numeric_limits<std::size_t>::max() / requestedHeight)) {
            outError.diagnostic = "large scratch transition element count overflow";
            return false;
        }
        const std::size_t requiredElements = requestedWidth * requestedHeight;

        bool retireOptics = false;
        {
            const std::lock_guard<std::mutex> lock(resources.m);
            retireOptics = resources.retainedScratchLeaseGeneration == 0 &&
                           optics_transition_retires_scratch(resources.scannerScratch, scratchRequest, requiredElements);
        }
        if (retireOptics) {
            const auto retired = resources.update_defect_transmittance(scratchRequest, 0, cudaStreamOpaque, outError);
            if (!retired) {
                return false;
            }
            outStats.opticsRetiredBytes = *retired;
        }

        std::size_t openingReclaimed = 0;
        if (handoff && !reap_scratch_queue(resources, handoff, openingReclaimed, outError)) {
            return false;
        }
        bool syncBeforeReap = false;
        {
            const std::lock_guard<std::mutex> lock(resources.m);
            if (!handoff && (!validate_resource_owner_locked(resources, outError) ||
                             !reap_retire_queue_checked_locked(resources, outError))) {
                return false;
            }
            outStats.pendingScratchBytesBefore = resources.retireScratchBytes;
            if (resources.retainedScratchLeaseGeneration != 0) {
                return true;
            }

            Resources::DeviceOpticsScratch& optics = resources.scannerScratch;
            if (optics_any_live_locked(optics) &&
                optics_transition_retires_scratch(optics, scratchRequest, requiredElements)) {
                outStats.opticsRetiredBytes += optics_stage_live_bytes_locked(optics);
                if (!retire_optics_scratch_locked(
                        resources,
                        optics,
                        cudaStreamOpaque,
                        "large scratch transition optics scratch",
                        outError)) {
                    return false;
                }
            }

            Resources::DeviceSpatialDirScratch& spatialDir = resources.spatialDirScratch;
            const std::size_t spatialDirBytesBefore =
                spatial_dir_stage_live_bytes_locked(spatialDir);
            if (spatialDirBytesBefore > 0) {
                const bool capacityMatch = spatialDir.capacityElements >= requiredElements;
                // The early checkpoint precedes the new frame carrier. A
                // packed retained inventory without filtered storage can be
                // rebound or refilled after the lease is acquired.
                const bool canRefillFiltered =
                    !spatialDir.has_owned_filtered_plane() &&
                    spatialDir.width == scratchRequest.requestedWidth &&
                    spatialDir.height == scratchRequest.requestedHeight;
                const bool rolesMatch =
                    scratchRequest.needSpatialDir &&
                    spatial_dir_scratch_has_required_roles_locked(
                        spatialDir,
                        scratchRequest.spatialDirPlaneRoles,
                        scratchRequest.dirFilteredStorage == ResourceManager::DirFilteredStorage::Dedicated && !canRefillFiltered);
                const bool retireSpatialDir =
                    !scratchRequest.needSpatialDir || !capacityMatch || !rolesMatch;
                if (retireSpatialDir) {
                    outStats.spatialDirRetiredBytes = spatialDirBytesBefore;
                    if (!retire_spatial_dir_scratch_locked(
                            resources,
                            spatialDir,
                            cudaStreamOpaque,
                            "large scratch transition spatial DIR scratch",
                            outError)) {
                        return false;
                    }
                }
            }

            const std::size_t sharedTmpBytesBefore =
                resources.sharedTmpPlane ? resources.sharedTmpCapacityElements * sizeof(float) : 0;
            if (!retire_orphaned_shared_tmp_plane_locked(
                    resources,
                    cudaStreamOpaque,
                    "large scratch transition shared tmp plane",
                    outError)) {
                return false;
            }
            if (sharedTmpBytesBefore > 0 && !resources.sharedTmpPlane) {
                outStats.sharedTmpRetiredBytes = sharedTmpBytesBefore;
            }

            syncBeforeReap =
                outStats.pendingScratchBytesBefore > 0 ||
                outStats.opticsRetiredBytes > 0 ||
                outStats.spatialDirRetiredBytes > 0 ||
                outStats.sharedTmpRetiredBytes > 0;
        }

        if (!syncBeforeReap) {
            return true;
        }

        const cudaStream_t stream = cudaStreamOpaque
                                        ? reinterpret_cast<cudaStream_t>(cudaStreamOpaque)
                                        : nullptr;
        const cudaError_t syncErr = cudaStreamSynchronize(stream);
        if (syncErr != cudaSuccess) {
            outError.status = runtime_failure_status(syncErr);
            outError.diagnostic = std::string("cudaStreamSynchronize(large scratch transition) failed: ") +
                                  (cudaGetErrorString(syncErr) ? cudaGetErrorString(syncErr) : "(unknown)");
            return false;
        }
        return reap_transition_allocations(resources, outStats.reclaimedBytes, outError, handoff);
    }


    bool shed_retained_scratch_after_frame(
        Resources& resources,
        void* cudaStreamOpaque,
        PostFrameScratchShedStats& outStats,
        Failure& outError) {
        outStats = PostFrameScratchShedStats{};
        outError = {};

        {
            const std::lock_guard<std::mutex> lock(resources.m);
            if (resources.retainedScratchLeaseGeneration != 0) {
                return true;
            }
        }
        const auto retired = resources.update_defect_transmittance({}, 0, cudaStreamOpaque, outError);
        if (!retired) {
            return false;
        }
        outStats.opticsRetiredBytes = *retired;

        bool syncBeforeReap = false;
        {
            const std::lock_guard<std::mutex> lock(resources.m);
            if (!validate_resource_owner_locked(resources, outError)) {
                return false;
            }
            if (!reap_retire_queue_checked_locked(resources, outError)) {
                return false;
            }
            outStats.pendingScratchBytesBefore = resources.retireScratchBytes;
            if (resources.retainedScratchLeaseGeneration != 0) {
                return true;
            }

            Resources::DeviceOpticsScratch& optics = resources.scannerScratch;
            if (optics_any_live_locked(optics)) {
                outStats.opticsRetiredBytes += optics_stage_live_bytes_locked(optics);
                if (!retire_optics_scratch_locked(
                        resources,
                        optics,
                        cudaStreamOpaque,
                        "post-frame optics scratch",
                        outError)) {
                    return false;
                }
            }

            Resources::DeviceSpatialDirScratch& spatialDir = resources.spatialDirScratch;
            outStats.spatialDirRetiredBytes = spatial_dir_stage_live_bytes_locked(spatialDir);
            if (outStats.spatialDirRetiredBytes > 0 &&
                !retire_spatial_dir_scratch_locked(
                    resources,
                    spatialDir,
                    cudaStreamOpaque,
                    "post-frame spatial DIR scratch",
                    outError)) {
                return false;
            }

            const std::size_t sharedTmpBytesBefore =
                resources.sharedTmpPlane ? resources.sharedTmpCapacityElements * sizeof(float) : 0;
            if (!retire_orphaned_shared_tmp_plane_locked(
                    resources,
                    cudaStreamOpaque,
                    "post-frame shared tmp plane",
                    outError)) {
                return false;
            }
            if (sharedTmpBytesBefore > 0 && !resources.sharedTmpPlane) {
                outStats.sharedTmpRetiredBytes = sharedTmpBytesBefore;
            }

            syncBeforeReap =
                outStats.pendingScratchBytesBefore > 0 ||
                outStats.opticsRetiredBytes > 0 ||
                outStats.spatialDirRetiredBytes > 0 ||
                outStats.sharedTmpRetiredBytes > 0;
        }

        if (!syncBeforeReap) {
            return true;
        }

        const cudaStream_t stream = cudaStreamOpaque
                                        ? reinterpret_cast<cudaStream_t>(cudaStreamOpaque)
                                        : nullptr;
        const cudaError_t syncErr = cudaStreamSynchronize(stream);
        if (syncErr != cudaSuccess) {
            outError.status = runtime_failure_status(syncErr);
            outError.diagnostic = std::string("cudaStreamSynchronize(post-frame scratch shed) failed: ") +
                                  (cudaGetErrorString(syncErr) ? cudaGetErrorString(syncErr) : "(unknown)");
            return false;
        }
        return reap_retired_allocations(resources, outStats.reclaimedBytes, outError);
    }

    static bool ensure_shared_tmp_plane(Resources& resources, std::unique_lock<std::mutex>& lock, int width, int height, void* cudaStreamOpaque, bool& outCanRetry, Failure& outError) {
        outCanRetry = false;
        constexpr const char* label = "shared tmp plane";
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (width <= 0 || height <= 0) {
            outError.diagnostic = "shared tmp plane dimensions invalid";
            return false;
        }

        const size_t requiredElements = static_cast<size_t>(width) * static_cast<size_t>(height);
        if (resources.sharedTmpPlane &&
            resources.sharedTmpCapacityElements >= requiredElements) {
            resources.sharedTmpWidth = width;
            resources.sharedTmpHeight = height;
            return true;
        }

        if (resources.sharedTmpPlane) {
            const size_t oldBytes = resources.sharedTmpCapacityElements * sizeof(float);
            if (!retire_ptr_locked(resources, resources.sharedTmpPlane, oldBytes, Resources::RetireKind::DeviceFree, cudaStreamOpaque, label, outError, true)) {
                return false;
            }
            resources.sharedTmpPlane = nullptr;
        }
        resources.sharedTmpWidth = 0;
        resources.sharedTmpHeight = 0;
        resources.sharedTmpCapacityElements = 0;

        const size_t bytes = requiredElements * sizeof(float);
        if (!acquire_scratch_plane(
                resources,
                lock,
                resources.sharedTmpPlane,
                bytes,
                label,
                outError)) {
            outCanRetry = allocation_capacity_exhausted(outError);
            return false;
        }

        resources.sharedTmpWidth = width;
        resources.sharedTmpHeight = height;
        resources.sharedTmpCapacityElements = requiredElements;
        return true;
    }

    Resources::DefectTransmittanceView Resources::defect_transmittance() const noexcept {
        return _defectTransmittance;
    }

    static void report_optics_rollback_failure(Failure& first, const Failure& cleanup, bool* outCanRetry) noexcept {
        if (outCanRetry) {
            *outCanRetry = false;
        }
        if (const auto loss = context_loss_status(cleanup)) {
            record_cleanup_context_loss(first, *loss);
        }
        try {
            first.diagnostic += " | optics rollback failed: ";
            first.diagnostic += cleanup.diagnostic;
        } catch (...) {
            JuicerLogging::discard_current_exception();
        }
    }

    static void rollback_optics_plane(Resources& resources, std::unique_lock<std::mutex>& lock, float* plane, Failure& first, bool* outCanRetry) noexcept {
        Failure cleanup;
        if (plane && !free_unpublished_scratch_plane(resources, lock, plane, cleanup)) {
            report_optics_rollback_failure(first, cleanup, outCanRetry);
        }
    }

    std::optional<std::size_t> Resources::update_defect_transmittance(
        const ResourceManager::ScratchRequestDescriptor& request,
        std::uint64_t expectedLease,
        void* streamOpaque,
        Failure& outError,
        bool* outCanRetry) {
        auto& resources = *this;
        if (outCanRetry) {
            *outCanRetry = false;
        }
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        const bool reclaim = expectedLease == 0;
        ResourceManager::DeviceContextKey context{};
        std::uint64_t epoch = 0;
        DefectTransmittanceView previousView;
        const std::array<std::size_t, 2> desired{
            request.needFilmDustTransmittance ? static_cast<std::size_t>(request.requestedWidth) * request.requestedHeight : 0,
            request.needGateTransmittance ? static_cast<std::size_t>(request.gateWidth) * request.gateHeight : 0};
        std::array<bool, 2> replace{};
        {
            const std::lock_guard<std::mutex> lock(resources.m);
            if (!validate_resource_owner_locked(resources, outError)) {
                return std::nullopt;
            }
            if (resources.retainedScratchLeaseGeneration != expectedLease) {
                outError.diagnostic = "defect attachment lease mismatch";
                return std::nullopt;
            }
            context = resources.ownerContextKey;
            epoch = resources.contextEpoch;
            previousView = _defectTransmittance;
            const std::array planes{previousView.filmDust, previousView.gate};
            for (std::size_t i = 0; i < planes.size(); ++i) {
                replace[i] = desired[i] == 0
                                 ? planes[i].pixels != nullptr
                                 : planes[i].capacityElements < desired[i] && (!reclaim || planes[i].pixels);
            }
            // A retained lease already orders the stream after prior frames.
            if (reclaim && (replace[0] || replace[1]) &&
                !wait_for_frame_use_events_locked(resources, streamOpaque, "defect transmittance", outError)) {
                return std::nullopt;
            }
        }
        const std::array previous{previousView.filmDust, previousView.gate};
        auto& events = _defectRetirementEvents;
        for (auto& event : events) {
            if (const auto status = event.destroy(); status != cudaSuccess) {
                set_failure(outError, runtime_failure_status(status), "defect attachment retirement event destruction failed");
                return std::nullopt;
            }
        }
        struct PendingAttachments {
            Resources& owner;
            std::array<RetiredEvent, 2>& events;
            Failure& failure;
            bool* outCanRetry;
            void* pointers[2]{};

            PendingAttachments(Resources& resources, std::array<RetiredEvent, 2>& retirementEvents, Failure& error, bool* canRetry) noexcept
                : owner(resources), events(retirementEvents), failure(error), outCanRetry(canRetry) {}
            PendingAttachments(const PendingAttachments&) = delete;
            PendingAttachments& operator=(const PendingAttachments&) = delete;
            ~PendingAttachments() {
                for (int i = 0; i < 2; ++i) {
                    if (pointers[i]) {
                        std::unique_lock lock(owner.m);
                        rollback_optics_plane(owner, lock, static_cast<float*>(pointers[i]), failure, outCanRetry);
                    }
                    if (const auto status = events[i].destroy(); status != cudaSuccess) {
                        Failure cleanup;
                        set_failure(cleanup, runtime_failure_status(status), "defect attachment retirement event destruction failed");
                        report_optics_rollback_failure(failure, cleanup, outCanRetry);
                    }
                }
            }
        } pending{resources, events, outError, outCanRetry};
        for (int i = 0; i < 2; ++i) {
            if (reclaim || !replace[i] || desired[i] == 0) {
                continue;
            }
            if (desired[i] > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
                outError.diagnostic = "defect attachment byte overflow";
                return std::nullopt;
            }
            if (!allocate_owned_device(resources, &pending.pointers[i], desired[i] * sizeof(float), i == 0 ? "film dust transmittance" : "gate transmittance", outError)) {
                if (outCanRetry) {
                    *outCanRetry = allocation_capacity_exhausted(outError);
                }
                return std::nullopt;
            }
        }
        for (int i = 0; i < 2; ++i) {
            if (replace[i] && previous[i].pixels) {
                cudaEvent_t event = nullptr;
                auto status = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
                // All previous events were destroyed before this exclusive build.
                std::destroy_at(&events[i]);
                std::construct_at(&events[i], event);
                if (status == cudaSuccess) {
                    status = ResourceOperations::record_event(event, reinterpret_cast<cudaStream_t>(streamOpaque));
                }
                if (status != cudaSuccess) {
                    set_failure(outError, runtime_failure_status(status), "defect attachment retirement fence failed");
                    return std::nullopt;
                }
            }
        }
        if (!validate_resource_owner_locked(resources, outError)) {
            return std::nullopt;
        }
        std::size_t retiringBytes = 0;
        {
            const std::lock_guard<std::mutex> lock(resources.m);
            if (resources.retainedScratchLeaseGeneration != expectedLease || resources.contextEpoch != epoch ||
                !(resources.ownerContextKey == context) || _defectTransmittance != previousView ||
                resources.contextInvalidatedByProvenLoss || resources.frameUseFenceQuarantined) {
                outError.diagnostic = "defect attachment publication identity mismatch";
                return std::nullopt;
            }
            // State precedes allocation bookkeeping; no CUDA call occurs under either lock.
            const std::lock_guard<std::mutex> recordsLock(resources.deviceAllocationRecordsMutex);
            std::size_t retiringCount = 0;
            std::array<TrackedDeviceAllocations::iterator, 2> retiring;
            for (int i = 0; i < 2; ++i) {
                if (replace[i] && previous[i].pixels) {
                    const auto record = resources.deviceAllocationRecords.find(previous[i].pixels);
                    if (record == resources.deviceAllocationRecords.end() ||
                        record->second.get() != previous[i].pixels ||
                        record->second.bytes() != previous[i].capacityElements * sizeof(float)) {
                        outError.diagnostic = "defect attachment retirement inventory mismatch";
                        return std::nullopt;
                    }
                    retiringBytes += previous[i].capacityElements * sizeof(float);
                    retiring[retiringCount++] = record;
                }
            }
            if (retiringBytes > std::numeric_limits<std::size_t>::max() - resources.retireBytes ||
                retiringBytes > std::numeric_limits<std::size_t>::max() - resources.retireScratchBytes) {
                outError.diagnostic = "defect attachment retirement byte overflow";
                return std::nullopt;
            }
            try {
                resources.retireQueue.reserve(resources.retireQueue.size() + retiringCount);
            } catch (...) {
                JuicerLogging::discard_current_exception();
                outError.diagnostic = "defect attachment retirement reservation failed";
                return std::nullopt;
            }
            if (retiringCount != 0 &&
                !retiring[0]->second.mark_retiring(outError, retiringCount == 2 ? &retiring[1]->second : nullptr)) {
                return std::nullopt;
            }
            std::size_t retireIndex = 0;
            for (int i = 0; i < 2; ++i) {
                if (!replace[i]) {
                    continue;
                }
                if (previous[i].pixels) {
                    Resources::RetireEntry entry{};
                    entry.bytes = previous[i].capacityElements * sizeof(float);
                    entry.kind = Resources::RetireKind::DeviceFree;
                    entry.scratchTier = true;
                    std::destroy_at(&entry.completion);
                    std::construct_at(&entry.completion, std::move(events[i]));
                    entry.completionRecorded = true;
                    const auto record = retiring[retireIndex++];
                    std::destroy_at(&entry.deviceBuffer);
                    std::construct_at(&entry.deviceBuffer, std::move(record->second));
                    resources.deviceAllocationRecords.erase(record);
                    resources.retireQueue.push_back(std::move(entry));
                }
                auto& plane = i == 0 ? _defectTransmittance.filmDust : _defectTransmittance.gate;
                plane = {static_cast<float*>(pending.pointers[i]), reclaim ? 0 : desired[i]};
                pending.pointers[i] = nullptr;
            }
            resources.retireBytes += retiringBytes;
            resources.retireScratchBytes += retiringBytes;
            if (!reclaim || replace[1]) {
                _defectTransmittance.gateWidth = _defectTransmittance.gate.pixels ? request.gateWidth : 0;
                _defectTransmittance.gateHeight = _defectTransmittance.gate.pixels ? request.gateHeight : 0;
            }
        }
        return retiringBytes;
    }

    bool ensure_optics_scratch(
        Resources& resources,
        const ResourceManager::ScratchRequestDescriptor& request,
        std::uint64_t expectedLease,
        void* cudaStreamOpaque,
        bool& outCanRetry,
        Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        outCanRetry = false;
        const int width = request.requestedWidth;
        const int height = request.requestedHeight;
        const bool needBlurredScratch = request.needBlurred;
        const bool aliasScannerRgbFromSpatialDirFiltered =
            request.aliasScannerRgbFromSpatialDirFiltered;
        const bool needAuxScratch = request.needAux;
        const bool needSharedTmpScratch = request.needSharedTmp;
        const bool needGrainFrameUniforms = request.needGrainFrameUniforms;
        const bool needGrainLayerWorkScratch = request.needGrainLayerWork;
        const bool needGrainSharedScratch = request.needGrainShared;

        if (width <= 0 || height <= 0) {
            outError.diagnostic = "optics scratch dimensions invalid";
            return false;
        }

        std::unique_lock<std::mutex> lock(resources.m);
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }
        if (resources.retainedScratchLeaseGeneration != expectedLease ||
            (expectedLease == 0 && (request.needFilmDustTransmittance || request.needGateTransmittance))) {
            outError.diagnostic = "optics scratch lease mismatch";
            return false;
        }

        const size_t requiredElements = static_cast<size_t>(width) * static_cast<size_t>(height);
        const bool capacityMatch = resources.scannerScratch.capacityElements >= requiredElements;
        const bool needScannerRgbScratch = !aliasScannerRgbFromSpatialDirFiltered;
        const bool haveBase =
            !needScannerRgbScratch ||
            (resources.scannerScratch.rgbR && resources.scannerScratch.rgbG &&
             resources.scannerScratch.rgbB);

        const bool replaceBase = !capacityMatch || !haveBase;
        auto& scratch = resources.scannerScratch;
        const auto acquire = [&](auto*& plane, std::size_t bytes, const char* label) {
            if (acquire_scratch_plane(resources, lock, plane, bytes, label, outError)) {
                return true;
            }
            outCanRetry = allocation_capacity_exhausted(outError);
            return false;
        };
        std::array<float*, 3> rgb{};
        const auto rollbackBase = [&] {
            for (auto* plane : rgb) {
                rollback_optics_plane(resources, lock, plane, outError, &outCanRetry);
            }
        };
        if (replaceBase) {
            if (optics_any_live_locked(resources.scannerScratch)) {
                if (!retire_optics_scratch_locked(resources, resources.scannerScratch, cudaStreamOpaque, "optics scratch", outError)) {
                    return false;
                }
            } else {
                scratch = {};
            }

            const size_t bytes = requiredElements * sizeof(float);
            if (needScannerRgbScratch) {
                constexpr std::array labels{"scannerScratch.rgbR", "scannerScratch.rgbG", "scannerScratch.rgbB"};
                for (std::size_t i = 0; i < rgb.size(); ++i) {
                    if (!acquire(rgb[i], bytes, labels[i])) {
                        rollbackBase();
                        return false;
                    }
                }
            }
        }

        if (needSharedTmpScratch) {
            if (!ensure_shared_tmp_plane(resources, lock, width, height, cudaStreamOpaque, outCanRetry, outError)) {
                if (replaceBase) {
                    rollbackBase();
                }
                return false;
            }
        }
        if (replaceBase) {
            scratch.rgbR = rgb[0];
            scratch.rgbG = rgb[1];
            scratch.rgbB = rgb[2];
            scratch.capacityElements = requiredElements;
        }
        scratch.width = width;
        scratch.height = height;
        resources.scannerScratch.tmp = needSharedTmpScratch ? resources.sharedTmpPlane : nullptr;
        const size_t planeBytes = resources.scannerScratch.capacityElements * sizeof(float);

        if (!needScannerRgbScratch) {
            auto retireRgbPlane = [&](float*& ptr, const char* label) {
                if (!ptr) {
                    return true;
                }
                if (!retire_ptr_locked(
                        resources,
                        ptr,
                        planeBytes,
                        Resources::RetireKind::DeviceFree,
                        cudaStreamOpaque,
                        label,
                        outError,
                        true)) {
                    return false;
                }
                ptr = nullptr;
                return true;
            };
            if (!retireRgbPlane(resources.scannerScratch.rgbR, "scannerScratch.rgbR alias release") ||
                !retireRgbPlane(resources.scannerScratch.rgbG, "scannerScratch.rgbG alias release") ||
                !retireRgbPlane(resources.scannerScratch.rgbB, "scannerScratch.rgbB alias release")) {
                return false;
            }
        }

        if (needBlurredScratch) {
            if (scratch.blurredCapacityElements < requiredElements) {
                constexpr auto label = "scannerScratch.blurred";
                float* replacement = nullptr;
                const auto bytes = requiredElements * sizeof(float);
                if (!replaceBase && expectedLease != 0) {
                    // The active submission holds the exact owner while the tracked plane is unpublished.
                    const auto context = resources.ownerContextKey;
                    const auto epoch = resources.contextEpoch;
                    const auto* const previous = scratch.blurred;
                    const auto previousCapacity = scratch.blurredCapacityElements;
                    void* pending = nullptr;
                    lock.unlock();
                    const bool allocated = allocate_owned_device(resources, &pending, bytes, label, outError);
                    lock.lock();
                    if (!allocated) {
                        outCanRetry = allocation_capacity_exhausted(outError);
                        return false;
                    }
                    replacement = static_cast<float*>(pending);
                    const bool sameBinding =
                        resources.retainedScratchLeaseGeneration == expectedLease &&
                        resources.ownerContextKey == context && resources.contextEpoch == epoch &&
                        !resources.contextInvalidatedByProvenLoss && !resources.frameUseFenceQuarantined &&
                        scratch.blurred == previous && scratch.blurredCapacityElements == previousCapacity;
                    if (!sameBinding) {
                        set_failure(outError, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "scannerScratch.blurred growth identity changed");
                    }
                    if (!sameBinding || (previous && !retire_leased_scratch_plane(
                                                         resources, lock, scratch.blurred, previousCapacity * sizeof(float), cudaStreamOpaque, "scannerScratch.blurred growth", outError))) {
                        rollback_optics_plane(resources, lock, replacement, outError, &outCanRetry);
                        return false;
                    }
                } else {
                    if (!acquire(replacement, bytes, label)) {
                        return false;
                    }
                    if (!retire_optics_blur_locked(resources, scratch, cudaStreamOpaque, "scannerScratch.blurred growth", outError)) {
                        rollback_optics_plane(resources, lock, replacement, outError, &outCanRetry);
                        return false;
                    }
                }
                scratch.blurred = replacement;
                scratch.blurredCapacityElements = requiredElements;
            }
        } else if (!retire_optics_blur_locked(resources, scratch, cudaStreamOpaque, "scannerScratch.blurred", outError)) {
            return false;
        }

        if (needAuxScratch) {
            if (!resources.scannerScratch.aux) {
                if (!acquire(scratch.aux, planeBytes, "scannerScratch.aux")) {
                    return false;
                }
            }
        } else {
            if (resources.scannerScratch.aux) {
                if (!retire_ptr_locked(resources, resources.scannerScratch.aux, planeBytes, Resources::RetireKind::DeviceFree, cudaStreamOpaque, "grain scratch", outError, true)) {
                    return false;
                }
                resources.scannerScratch.aux = nullptr;
            }
        }

        if (needGrainFrameUniforms) {
            if (!resources.scannerScratch.grainFrameUniforms) {
                if (!acquire(scratch.grainFrameUniforms, sizeof(GrainFrameUniforms), "scannerScratch.grainFrameUniforms")) {
                    return false;
                }
            }
        } else if (resources.scannerScratch.grainFrameUniforms) {
            if (!retire_ptr_locked(
                    resources,
                    resources.scannerScratch.grainFrameUniforms,
                    sizeof(GrainFrameUniforms),
                    Resources::RetireKind::DeviceFree,
                    cudaStreamOpaque,
                    "grain frame uniforms",
                    outError,
                    true)) {
                return false;
            }
            resources.scannerScratch.grainFrameUniforms = nullptr;
        }

        if (needGrainLayerWorkScratch) {
            if (!resources.scannerScratch.grainTmp) {
                if (!acquire(scratch.grainTmp, planeBytes, "scannerScratch.grainTmp")) {
                    return false;
                }
            }
        } else {
            if (resources.scannerScratch.grainTmp) {
                if (!retire_ptr_locked(resources, resources.scannerScratch.grainTmp, planeBytes, Resources::RetireKind::DeviceFree, cudaStreamOpaque, "grain mix scratch", outError, true)) {
                    return false;
                }
                resources.scannerScratch.grainTmp = nullptr;
            }
        }

        if (needGrainSharedScratch) {
            if (!resources.scannerScratch.grainTmpShared) {
                if (!acquire(scratch.grainTmpShared, planeBytes, "scannerScratch.grainTmpShared")) {
                    return false;
                }
            }
        } else {
            if (resources.scannerScratch.grainTmpShared) {
                if (!retire_ptr_locked(resources, resources.scannerScratch.grainTmpShared, planeBytes, Resources::RetireKind::DeviceFree, cudaStreamOpaque, "grain shared scratch", outError, true)) {
                    return false;
                }
                resources.scannerScratch.grainTmpShared = nullptr;
            }
        }

#if JUICER_DIAGNOSTICS_COMPILED
        const bool legacyScratch = scratch.grainFrameUniforms && scratch.blurred;
#endif
        lock.unlock();
#if JUICER_DIAGNOSTICS_COMPILED
        if (legacyScratch) {
            JuicerLogging::trace_best_effort(3, "GRAINLIFE", [] {
                return "event=legacy_scratch";
            });
        }
#endif
        return resources.update_defect_transmittance(request, expectedLease, cudaStreamOpaque, outError, &outCanRetry).has_value();
    }

    // These allocations never fed GPU work. Detach their views while the lease
    // excludes another admission, then release through Root's tracked records.
    // On failure the records remain reachable at exact-context drain, even when
    // only the ledger charge remains after a successful physical free.
    static bool rollback_dir_acquisition(
        Resources& resources, std::unique_lock<std::mutex>& lock, std::span<float* const> acquired, const char* label, Failure& outError) {
        const auto context = resources.ownerContextKey;
        const auto epoch = resources.contextEpoch;
        const auto lease = resources.retainedScratchLeaseGeneration;
        const bool preserveAllocationStatus = outError.distinctAllocationRuntimeError ||
                                              (outError.cleanupContextLoss && outError.status.category == FJ_STATUS_ALLOCATION_FAILURE);
        Failure cleanup{{FJ_STATUS_SUCCESS, FJ_API_NONE, 0}, {}};
        for (auto* plane : acquired) {
            Failure release;
            if (!free_unpublished_scratch_plane(resources, lock, plane, release)) {
                if (release.status.category == FJ_STATUS_ALLOCATION_FAILURE && release.status.api == FJ_API_CUDA_RUNTIME) {
                    release.status.category = FJ_STATUS_CUDA_FAILURE;
                }
                retain_first_failure(cleanup, std::move(release));
            }
        }
        if (cleanup.status.category != FJ_STATUS_SUCCESS) {
            if (preserveAllocationStatus) {
                if (const auto loss = context_loss_status(cleanup)) {
                    record_cleanup_context_loss(outError, *loss);
                }
            }
            try {
                if (preserveAllocationStatus) {
                    outError.diagnostic += " | ";
                    outError.diagnostic += label;
                    outError.diagnostic += cleanup.diagnostic;
                    outError.diagnostic += " (API " + std::to_string(cleanup.status.api) +
                                           ", code " + std::to_string(cleanup.status.native_code) + ')';
                } else {
                    if (const auto loss = context_loss_status(outError)) {
                        record_cleanup_context_loss(cleanup, *loss);
                    }
                    outError = std::move(cleanup);
                    outError.diagnostic.insert(0, label);
                }
            } catch (...) {
                JuicerLogging::discard_current_exception();
            }
            return false;
        }
        if (resources.ownerContextKey != context || resources.contextEpoch != epoch ||
            resources.retainedScratchLeaseGeneration != lease || resources.frameUseFenceQuarantined) {
            if (preserveAllocationStatus) {
                try {
                    outError.diagnostic += " | DIR rollback lease identity changed";
                } catch (...) {
                    JuicerLogging::discard_current_exception();
                }
            } else {
                const auto loss = context_loss_status(outError);
                set_failure(outError, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "DIR rollback lease identity changed");
                if (loss) {
                    record_cleanup_context_loss(outError, *loss);
                }
            }
            return false;
        }
        return true;
    }

    bool prepare_spatial_dir_raw_pair(
        Resources& resources,
        const ResourceManager::ScratchRequestDescriptor& request,
        std::uint64_t expectedLease,
        void*,
        SpatialDirRawPair& out,
        bool& outCanRetry,
        Failure& outError) {
        outCanRetry = false;
        std::unique_lock<std::mutex> lock(resources.m);
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }
        if (expectedLease == 0 || resources.retainedScratchLeaseGeneration != expectedLease ||
            request.spatialDirPlaneRoles.rawCorrectionPlanes != 3) {
            set_failure(outError, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "spatial DIR raw Y/M require a three-plane request and its retained scratch lease");
            return false;
        }

        const int width = request.requestedWidth;
        const int height = request.requestedHeight;
        const std::size_t elements = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        auto& scratch = resources.spatialDirScratch;
        if (spatial_dir_base_live_locked(resources)) {
            // These float planes use the requested width as their packed row stride.
            // All DIR planes share one capacity for allocation and retirement.
            if (scratch.width == width && scratch.height == height &&
                scratch.capacityElements == elements && scratch.rawCorrectionY && scratch.rawCorrectionM) {
                out = {scratch.rawCorrectionY, scratch.rawCorrectionM};
            }
            return true;
        }

        SpatialDirRawPair pair;
        const std::size_t bytes = elements * sizeof(float);
        if (!acquire_scratch_plane(resources, lock, pair.y, bytes, "spatial DIR rawCorrectionY", outError)) {
            outCanRetry = allocation_capacity_exhausted(outError);
            return false;
        }
        if (!acquire_scratch_plane(resources, lock, pair.m, bytes, "spatial DIR rawCorrectionM", outError)) {
            outCanRetry = rollback_dir_acquisition(resources, lock, std::span(&pair.y, 1), "spatial DIR rawCorrectionY rollback failed: ", outError) &&
                          allocation_capacity_exhausted(outError);
            return false;
        }
        scratch.rawCorrectionY = pair.y;
        scratch.rawCorrectionM = pair.m;
        scratch.width = width;
        scratch.height = height;
        scratch.capacityElements = elements;
        out = pair;
        return true;
    }

    bool ensure_spatial_dir_scratch(
        Resources& resources,
        const ResourceManager::ScratchRequestDescriptor& request,
        std::uint64_t expectedLease,
        void* cudaStreamOpaque,
        SpatialDirRawPair borrowedRaw,
        bool& outCanRetry,
        Failure& outError) {
        outError = {};
        outCanRetry = false;
        const int width = request.requestedWidth;
        const int height = request.requestedHeight;
        const auto& planeRoles = request.spatialDirPlaneRoles;
        if (width <= 0 || height <= 0 ||
            !Spektrafilm::spatial_dir_roles_match_tier(request.spatialDirScratchTier, planeRoles)) {
            outError.diagnostic = "spatial DIR scratch dimensions or tier/roles invalid";
            return false;
        }

        std::unique_lock<std::mutex> lock(resources.m);
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }
        if (expectedLease == 0 || resources.retainedScratchLeaseGeneration != expectedLease) {
            outError.diagnostic = "spatial DIR scratch lease mismatch";
            return false;
        }

        auto& scratch = resources.spatialDirScratch;
        const auto requiredElements = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        const bool needOwnedFiltered = request.dirFilteredStorage == ResourceManager::DirFilteredStorage::Dedicated;
        if (!needOwnedFiltered && scratch.has_owned_filtered_plane()) {
            outError.diagnostic = "carrier-backed spatial DIR conflicts with owned filtered planes in the current lease";
            return false;
        }
        const bool keepRawPair = borrowedRaw.y != nullptr;
        if (keepRawPair && (scratch.width != width || scratch.height != height ||
                            scratch.capacityElements != requiredElements ||
                            scratch.rawCorrectionY != borrowedRaw.y || scratch.rawCorrectionM != borrowedRaw.m)) {
            outError.diagnostic = "spatial DIR scratch lost the raw Y/M borrowed by halation";
            return false;
        }

        const bool capacityMatch = scratch.capacityElements >= requiredElements;
        const bool dimsMatch = scratch.width == width && scratch.height == height;
        const bool haveRequiredRoles = spatial_dir_scratch_has_required_roles_locked(scratch, planeRoles, needOwnedFiltered);
        const bool refill = !haveRequiredRoles && dimsMatch && capacityMatch &&
                            spatial_dir_scratch_has_retained_final_roles_locked(scratch, planeRoles);
        const bool rebuild = !refill && (!capacityMatch || !haveRequiredRoles);
        if (rebuild && spatial_dir_base_live_locked(resources) &&
            !retire_spatial_dir_scratch_locked(resources, scratch, cudaStreamOpaque, "spatial DIR scratch", outError, keepRawPair, &lock)) {
            return false;
        }

        // A successful rebuild retirement clears the capacity unless halation
        // still holds the exact-sized pair. Refills keep all surviving planes.
        const std::size_t capacityElements = std::max(requiredElements, scratch.capacityElements);
        const std::size_t bytes = capacityElements * sizeof(float);
        const auto previous = scratch;
        auto candidate = previous;
        std::array<float*, 11> acquired{};
        std::size_t count = 0;
        const auto acquire = [&](float*& plane, const char* label) {
            if (plane) {
                return true;
            }
            if (!acquire_scratch_plane(resources, lock, plane, bytes, label, outError)) {
                return false;
            }
            acquired[count++] = plane;
            return true;
        };
        const auto rollback = [&](bool acquisitionFailed) {
            outCanRetry = rollback_dir_acquisition(resources, lock, std::span(acquired).first(count), "spatial DIR scratch rollback failed: ", outError) &&
                          acquisitionFailed && allocation_capacity_exhausted(outError);
            return false;
        };

        // Preserve the established allocation order for cold and retained paths.
        if (!acquire(candidate.rawCorrectionY, "spatial DIR rawCorrectionY") ||
            (needOwnedFiltered &&
             (!acquire(candidate.filteredCorrectionY, "spatial DIR filteredCorrectionY") ||
              !acquire(candidate.filteredCorrectionM, "spatial DIR filteredCorrectionM") ||
              !acquire(candidate.filteredCorrectionC, "spatial DIR filteredCorrectionC"))) ||
            (planeRoles.rawCorrectionPlanes == 3 &&
             (!acquire(candidate.rawCorrectionM, "spatial DIR rawCorrectionM") ||
              !acquire(candidate.rawCorrectionC, "spatial DIR rawCorrectionC"))) ||
            (planeRoles.filterTempPlanes >= 2 && !acquire(candidate.filterTempM, "spatial DIR filterTempM")) ||
            (planeRoles.filterTempPlanes == 3 && !acquire(candidate.filterTempC, "spatial DIR filterTempC")) ||
            (planeRoles.cachedLogRawPlanes >= 1 && !acquire(candidate.logRawB, "spatial DIR logRawB")) ||
            (planeRoles.cachedLogRawPlanes >= 2 && !acquire(candidate.logRawG, "spatial DIR logRawG")) ||
            (planeRoles.cachedLogRawPlanes >= 3 && !acquire(candidate.logRawR, "spatial DIR logRawR"))) {
            return rollback(true);
        }

        const bool needSharedTmp = spatial_dir_request_needs_shared_tmp_plane(planeRoles);
        if (needSharedTmp) {
            if (resources.sharedTmpPlane && resources.sharedTmpCapacityElements < requiredElements &&
                !retire_leased_scratch_plane(resources, lock, resources.sharedTmpPlane, resources.sharedTmpCapacityElements * sizeof(float), cudaStreamOpaque, "spatial DIR shared tmp retirement", outError)) {
                return rollback(false);
            }
            bool sharedTmpCanRetry = false;
            if (!ensure_shared_tmp_plane(resources, lock, width, height, cudaStreamOpaque, sharedTmpCanRetry, outError)) {
                return rollback(sharedTmpCanRetry);
            }
        }

        if (scratch != previous || resources.retainedScratchLeaseGeneration != expectedLease ||
            resources.contextInvalidatedByProvenLoss || resources.frameUseFenceQuarantined) {
            set_failure(outError, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "spatial DIR scratch publication identity changed");
            return rollback(false);
        }
        scratch = candidate;
        scratch.filterTemp = needSharedTmp ? resources.sharedTmpPlane : nullptr;
        scratch.width = width;
        scratch.height = height;
        scratch.capacityElements = capacityElements;
        if (keepRawPair && planeRoles.rawCorrectionPlanes == 1 &&
            !retire_leased_scratch_plane(resources, lock, scratch.rawCorrectionM, bytes, cudaStreamOpaque, "spatial DIR unused rawCorrectionM", outError)) {
            // The frame has not published this candidate. Keep its inventory
            // intact for abort and drain while halation can still use M.
            return false;
        }
        return true;
    }


} // namespace JuicerCuda
