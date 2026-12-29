#pragma once

#include <optional>

#include "Cuda/JuicerCudaResources.h"
#include "Cuda/JuicerCudaHostViews.h"
#include "Cuda/JuicerCudaResourceOperations.h"

namespace JuicerCuda {

    inline constexpr std::size_t kStbnStagingBytes = 64ull * 1024ull * 1024ull;

    struct PinnedUploadContextKey {
        int deviceId = -1;
        void* contextOpaque = nullptr;

        std::uint64_t epoch = 0;

        bool operator==(const PinnedUploadContextKey&) const noexcept = default;
    };


    struct PinnedUploadReservation {
        bool staged = false;
        PinnedUploadContextKey key{};
        std::uint64_t blockId = 0;
        void* stagingPtr = nullptr;
        void* doneEventOpaque = nullptr;
    };

    struct StagedHostUpload {
        enum class Refusal : std::uint8_t {
            None,
            Oversize,
            Pressure
        };
        PinnedUploadReservation reservation;
        Refusal refusal = Refusal::None;
        // A reservation may poll events while the requesting owner is unlocked.
        const char* failedOperation = nullptr;
        cudaEvent_t failedEvent = nullptr;
        void report_failure(Resources& resources, void* stream, Failure& failure) const noexcept;

        StagedHostUpload() = default;
        StagedHostUpload(const StagedHostUpload&) = delete;
        StagedHostUpload& operator=(const StagedHostUpload&) = delete;
        ~StagedHostUpload() noexcept;
    };

    struct CurveUploadView {
        std::span<const float> axis;
        std::span<const float> samples;
    };

    bool validate_resource_owner_locked(Resources& resources, Failure& outError);

    // Only the resource manager commands call these.
    bool ensure_optics_scratch(
        Resources& resources,
        const ResourceManager::ScratchRequestDescriptor& request,
        std::uint64_t expectedLease,
        void* cudaStreamOpaque,
        bool& outCanRetry,
        Failure& outError);
    bool prepare_spatial_dir_raw_pair(
        Resources& resources,
        const ResourceManager::ScratchRequestDescriptor& request,
        std::uint64_t expectedLease,
        void* cudaStreamOpaque,
        SpatialDirRawPair& out,
        bool& outCanRetry,
        Failure& outError);
    bool ensure_spatial_dir_scratch(
        Resources& resources,
        const ResourceManager::ScratchRequestDescriptor& request,
        std::uint64_t expectedLease,
        void* cudaStreamOpaque,
        SpatialDirRawPair borrowedRaw,
        bool& outCanRetry,
        Failure& outError);

    bool allocate_tracked_device_buffer(
        Resources& resources,
        std::size_t bytes,
        const char* label,
        TrackedDeviceAllocations::node_type& node,
        Failure& outError);

    bool allocate_owned_device(
        Resources& resources,
        void** outPtr,
        std::size_t bytes,
        const char* label,
        Failure& outError);
    void free_owned_device_noexcept(Resources& resources, void* ptr, Failure* firstFailure) noexcept;
    bool free_owned_device(Resources& resources, void* ptr, Failure& outError) noexcept;
    bool free_unpublished_scratch_plane(Resources& resources, std::unique_lock<std::mutex>& lock, void* plane, Failure& outError);
    bool reap_transition_allocations(Resources& resources, std::size_t& reclaimedBytes, Failure& outError, HalationCarrierHandoff* handoff);
    bool reap_scratch_queue(Resources& resources, HalationCarrierHandoff* handoff, std::size_t& reclaimedBytes, Failure& outError);
    bool reap_retire_queue_checked_locked(Resources& resources, Failure& outError) noexcept;
    Failure completion_failure(Resources& resources, cudaError_t status, const char* operation, void* stream, cudaEvent_t event) noexcept;
    void reap_frame_use_events_locked(Resources& resources, Failure& failure) noexcept;
    bool wait_for_frame_use_events_locked(
        Resources& resources,
        void* cudaStreamOpaque,
        const char* label,
        Failure& outError);
    bool retire_ptr_locked(Resources& resources, void* ptr, std::size_t bytes, Resources::RetireKind kind, void* cudaStreamOpaque, const char* label, Failure& outError, bool scratchTier = false, TrackedDeviceBuffer* externalAllocation = nullptr);
    bool retire_leased_scratch_plane(
        Resources& resources, std::unique_lock<std::mutex>& lock, float*& plane, std::size_t bytes, void* streamOpaque, const char* label, Failure& outError);
    bool stage_host_to_device_copy(
        const PinnedUploadContextKey& key,
        const HostToDeviceCopyRequest& request,
        const void* src,
        std::size_t bytes,
        StagedHostUpload& staged,
        Failure& outError) noexcept;
    bool stage_upload_piece(
        const PinnedUploadContextKey& key,
        const HostToDeviceCopyRequest& request,
        const void* src,
        std::size_t bytes,
        StagedHostUpload& staged,
        Failure& outError) noexcept;
    bool enqueue_staged_host_to_device_copy(
        Resources& resources,
        const HostToDeviceCopyRequest& request,
        void* dst,
        std::size_t bytes,
        void* cudaStreamOpaque,
        StagedHostUpload& staged,
        bool overwrite,
        Failure& outError) noexcept;
    void discard_upload(Resources& resources, void* pointer, void* stream, Failure& failure) noexcept;
    bool alloc_and_upload_bytes(
        Resources& resources,
        void*& dst,
        const void* src,
        std::size_t bytes,
        void* cudaStreamOpaque,
        const HostToDeviceCopyRequest& request,
        Failure& outError);
    bool alloc_and_upload_bytes_locked(
        Resources& resources,
        void*& dst,
        const void* src,
        std::size_t bytes,
        void* cudaStreamOpaque,
        std::unique_lock<std::mutex>* resourcesLock,
        const HostToDeviceCopyRequest& request,
        Failure& outError);
    bool upload_noise_locked(Resources& resources, std::uint8_t*& destination, std::span<const std::uint8_t> source, void* stream, std::unique_lock<std::mutex>& lock, const HostToDeviceCopyRequest& request, Failure& error);
    bool upload_array_locked(
        Resources& resources,
        float*& dst,
        int currentN,
        const float* src,
        int n,
        void* cudaStreamOpaque,
        std::unique_lock<std::mutex>& resourcesLock,
        const char* label,
        Failure& outError);
    bool upload_curve_locked(
        Resources& resources,
        bool& setComplete,
        DeviceCurve& dst,
        const CurveUploadView& src,
        void* cudaStreamOpaque,
        std::unique_lock<std::mutex>& resourcesLock,
        const char* label,
        Failure& outError);
    bool upload_spectral_samples_locked(
        Resources& resources,
        DeviceCurve& dst,
        const std::vector<float>& src,
        void* cudaStreamOpaque,
        std::unique_lock<std::mutex>& resourcesLock,
        const char* label,
        Failure& outError);
    void free_curve(Resources& resources, DeviceCurve& c, Failure* firstFailure) noexcept;
    bool retire_curve_locked(Resources& resources, DeviceCurve& c, void* cudaStreamOpaque, const char* label, Failure& outError);
    void free_density_layers(Resources& resources, Failure& failure) noexcept;
    void free_film_tc_lut(Resources& resources, Failure& failure) noexcept;
    void free_output_gamut_table(Resources& resources, Failure& failure) noexcept;
    void free_mallett_basis(Resources& resources, Failure& failure) noexcept;
    void free_print_payloads(Resources& resources, Failure& failure) noexcept;
    void free_stbn(Resources& resources, Failure& failure) noexcept;
    void free_wang(Resources& resources, Failure& failure) noexcept;
    void free_tables(Resources& resources, Failure& failure) noexcept;
    void free_optics_scratch(Resources& resources, Resources::DeviceOpticsScratch& scratch, Failure& failure) noexcept;
    void free_spatial_dir_scratch(Resources& resources, Resources::DeviceSpatialDirScratch& scratch, Failure& failure) noexcept;
    void free_shared_tmp_plane(Resources& resources, Failure& failure) noexcept;
    void clear_gaussian_cache(Resources& resources) noexcept;

} // namespace JuicerCuda
