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


    ThreeChannelSamplesView::ThreeChannelSamplesView(std::span<const std::array<float, 3>> rows)
        : _samples(rows) {
    }

    ThreeChannelSamplesView::ThreeChannelSamplesView(std::span<const float> scalars)
        : _samples(std::as_bytes(scalars)) {
    }

    ThreeChannelSamplesView::ThreeChannelSamplesView(std::span<const std::byte> scalarBytes)
        : _samples(scalarBytes) {
    }

    std::span<const std::byte> ThreeChannelSamplesView::object_bytes() const noexcept {
        static_assert(sizeof(std::array<float, 3>) == 3u * sizeof(float));
        static_assert(std::is_trivially_copyable_v<std::array<float, 3>>);
        if (const auto* rows = std::get_if<std::span<const std::array<float, 3>>>(&_samples)) {
            return std::as_bytes(*rows);
        }
        return *std::get_if<std::span<const std::byte>>(&_samples);
    }

    std::size_t ThreeChannelSamplesView::sample_count() const noexcept {
        if (const auto* rows = std::get_if<std::span<const std::array<float, 3>>>(&_samples)) {
            return rows->size();
        }
        return std::get_if<std::span<const std::byte>>(&_samples)->size() / sizeof(std::array<float, 3>);
    }

    std::size_t ThreeChannelSamplesView::scalar_count() const noexcept {
        if (const auto* rows = std::get_if<std::span<const std::array<float, 3>>>(&_samples)) {
            return rows->size() * 3u;
        }
        return std::get_if<std::span<const std::byte>>(&_samples)->size() / sizeof(float);
    }

    std::array<float, 3> ThreeChannelSamplesView::sample(std::size_t index) const {
        if (const auto* rows = std::get_if<std::span<const std::array<float, 3>>>(&_samples)) {
            return (*rows)[index];
        }
        const auto bytes = *std::get_if<std::span<const std::byte>>(&_samples);
        std::array<float, 3> result{};
        std::memcpy(result.data(), bytes.data() + index * sizeof(result), sizeof(result));
        return result;
    }

    // Each producer has allocated the complete extent before entering this loop.
    // Proving both ends first bounds every offset and the final short copy.
    static bool valid_upload_span(const void* pointer, std::size_t bytes) noexcept {
        static_assert(sizeof(std::size_t) == 8 && sizeof(std::uintptr_t) == 8);
        return pointer && bytes <= static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) &&
               reinterpret_cast<std::uintptr_t>(pointer) <= std::numeric_limits<std::uintptr_t>::max() - bytes;
    }

    template <typename Sample>
    static bool overwrite_array_locked(
        Resources& resources,
        const HostToDeviceCopyRequest& request,
        Sample*& dst,
        const Sample* src,
        std::size_t bytes,
        void* cudaStreamOpaque,
        std::unique_lock<std::mutex>& resourcesLock,
        Failure& outError);

    // A failed fresh candidate can already be the target of an accepted DMA.
    // Drain only on rollback. If completion stays uncertain its tracked allocation
    // remains with the owner until frame fencing and context retirement.
    static bool can_discard_upload(Resources& resources, void* stream, Failure& failure) noexcept {
        if (!resources.tableUploadPending) {
            return true;
        }
        const auto status = ResourceOperations::synchronize_stream(static_cast<cudaStream_t>(stream));
        if (status != cudaSuccess) {
            resources.completionFailed = true;
            record_cleanup_context_loss(failure, runtime_failure_status(status));
            return false;
        }
        return true;
    }

    void discard_upload(Resources& resources, void* pointer, void* stream, Failure& failure) noexcept {
        if (pointer && can_discard_upload(resources, stream, failure)) {
            free_owned_device_noexcept(resources, pointer, &failure);
        }
    }

    static void discard_curve(Resources& resources, DeviceCurve& curve, void* stream, Failure& failure) noexcept {
        if ((curve.x || curve.y) && can_discard_upload(resources, stream, failure)) {
            free_curve(resources, curve, &failure);
        }
        curve = {};
    }

    static bool alloc_and_upload_array(Resources& resources, float*& dst, const float* src, int n, void* cudaStreamOpaque, const char* label, Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (!src || n <= 0) {
            outError.diagnostic = std::string(label) + " array is empty";
            return false;
        }
        const size_t bytes = static_cast<size_t>(n) * sizeof(float);
        if (!allocate_owned_device(
                resources,
                reinterpret_cast<void**>(&dst),
                bytes,
                label,
                outError)) {
            return false;
        }
        if (!enqueue_host_to_device_copy(
                resources,
                HostToDeviceCopyRequest{"alloc_and_upload_array", label},
                dst,
                src,
                bytes,
                cudaStreamOpaque,
                outError)) {
            discard_upload(resources, dst, cudaStreamOpaque, outError);
            dst = nullptr;
            return false;
        }
        return true;
    }

    static bool relock_resources_after_offlock_upload(
        Resources& resources,
        std::unique_lock<std::mutex>* resourcesLock,
        bool uploadSucceeded,
        Failure& outError) {
        if (!resourcesLock) {
            return true;
        }
        resourcesLock->lock();
        Failure relockError;
        if (validate_resource_owner_locked(resources, relockError) &&
            reap_retire_queue_checked_locked(resources, relockError)) {
            return true;
        }
        if (uploadSucceeded) {
            outError = std::move(relockError);
        } else {
            retain_first_failure(outError, std::move(relockError));
        }
        return false;
    }

    bool alloc_and_upload_bytes(
        Resources& resources,
        void*& dst,
        const void* src,
        std::size_t bytes,
        void* cudaStreamOpaque,
        const HostToDeviceCopyRequest& request,
        Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        const auto* label = request.label;
        if (!src || bytes == 0) {
            outError.diagnostic = std::string(label ? label : "buffer") + " buffer is empty";
            return false;
        }

        if (!allocate_owned_device(
                resources,
                &dst,
                bytes,
                label ? label : "buffer",
                outError)) {
            return false;
        }

        if (!enqueue_host_to_device_copy(
                resources,
                request,
                dst,
                src,
                bytes,
                cudaStreamOpaque,
                outError)) {
            discard_upload(resources, dst, cudaStreamOpaque, outError);
            dst = nullptr;
            return false;
        }

        return true;
    }

    bool alloc_and_upload_bytes_locked(
        Resources& resources,
        void*& dst,
        const void* src,
        std::size_t bytes,
        void* cudaStreamOpaque,
        std::unique_lock<std::mutex>* resourcesLock,
        const HostToDeviceCopyRequest& request,
        Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (resourcesLock) {
            resourcesLock->unlock();
        }
        const bool allocOk =
            alloc_and_upload_bytes(resources, dst, src, bytes, cudaStreamOpaque, request, outError);
        if (!relock_resources_after_offlock_upload(resources, resourcesLock, allocOk, outError)) {
            if (dst) {
                discard_upload(resources, dst, cudaStreamOpaque, outError);
                dst = nullptr;
            }
            return false;
        }
        return allocOk;
    }

    bool upload_noise_locked(Resources& resources, std::uint8_t*& destination, std::span<const std::uint8_t> source, void* stream, std::unique_lock<std::mutex>& lock, const HostToDeviceCopyRequest& request, Failure& error) {
        if (destination) {
            return overwrite_array_locked(resources, request, destination, source.data(), source.size(), stream, lock, error);
        }
        void* candidate = nullptr;
        if (!alloc_and_upload_bytes_locked(resources, candidate, source.data(), source.size(), stream, &lock, request, error)) {
            return false;
        }
        destination = static_cast<std::uint8_t*>(candidate);
        return true;
    }

    bool upload_array_locked(
        Resources& resources,
        float*& dst,
        int currentN,
        const float* src,
        int n,
        void* cudaStreamOpaque,
        std::unique_lock<std::mutex>& resourcesLock,
        const char* label,
        Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (!src || n <= 0) {
            outError.diagnostic = std::string(label ? label : "array") + " array is empty";
            return false;
        }

        const size_t bytes = static_cast<size_t>(n) * sizeof(float);
        if (dst && currentN == n) {
            return overwrite_array_locked(resources, {"upload_array_locked", label}, dst, src, bytes, cudaStreamOpaque, resourcesLock, outError);
        }

        float* tmp = nullptr;
        resourcesLock.unlock();
        const bool allocOk =
            alloc_and_upload_array(resources, tmp, src, n, cudaStreamOpaque, label, outError);
        if (!relock_resources_after_offlock_upload(resources, &resourcesLock, allocOk, outError)) {
            if (tmp) {
                discard_upload(resources, tmp, cudaStreamOpaque, outError);
            }
            return false;
        }
        if (!allocOk) {
            return false;
        }

        const size_t oldBytes = static_cast<size_t>(std::max(0, currentN)) * sizeof(float);
        if (dst) {
            if (!retire_ptr_locked(resources, dst, oldBytes, Resources::RetireKind::DeviceFree, cudaStreamOpaque, label, outError)) {
                discard_upload(resources, tmp, cudaStreamOpaque, outError);
                return false;
            }
        }

        dst = tmp;
        return true;
    }


    static bool overwrite_curve_locked(
        Resources& resources,
        DeviceCurve& dst,
        const CurveUploadView& src,
        void* cudaStreamOpaque,
        std::unique_lock<std::mutex>& resourcesLock,
        const char* label,
        Failure& outError);

    static bool alloc_and_upload_curve(
        Resources& resources,
        DeviceCurve& dst,
        const CurveUploadView& src,
        void* cudaStreamOpaque,
        Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        const int n = static_cast<int>(src.axis.size());
        const size_t bytes = src.axis.size_bytes();
        dst.domainBegin = 0;
        dst.domainEnd = n - 1;
        if (!allocate_owned_device(
                resources,
                reinterpret_cast<void**>(&dst.x),
                bytes,
                "curve.x",
                outError)) {
            free_curve(resources, dst, &outError);
            return false;
        }
        if (!allocate_owned_device(
                resources,
                reinterpret_cast<void**>(&dst.y),
                bytes,
                "curve.y",
                outError)) {
            free_curve(resources, dst, &outError);
            return false;
        }

        if (!enqueue_host_to_device_copy(
                resources,
                HostToDeviceCopyRequest{"alloc_and_upload_curve", "curve.x"},
                dst.x,
                src.axis.data(),
                bytes,
                cudaStreamOpaque,
                outError)) {
            discard_curve(resources, dst, cudaStreamOpaque, outError);
            outError.diagnostic = std::string("curve.x upload failed: ") + outError.diagnostic;
            return false;
        }
        if (!enqueue_host_to_device_copy(
                resources,
                HostToDeviceCopyRequest{"alloc_and_upload_curve", "curve.y"},
                dst.y,
                src.samples.data(),
                bytes,
                cudaStreamOpaque,
                outError)) {
            discard_curve(resources, dst, cudaStreamOpaque, outError);
            outError.diagnostic = std::string("curve.y upload failed: ") + outError.diagnostic;
            return false;
        }

        dst.n = n;
        return true;
    }

    bool upload_curve_locked(
        Resources& resources,
        bool& setComplete,
        DeviceCurve& dst,
        const CurveUploadView& src,
        void* cudaStreamOpaque,
        std::unique_lock<std::mutex>& resourcesLock,
        const char* label,
        Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        const size_t sampleCount = src.axis.size();
        if (sampleCount == 0 || src.samples.size() != sampleCount) {
            outError.diagnostic = std::string(label) + ": curve has no samples or mismatched arrays";
            return false;
        }
        if (sampleCount > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            !valid_upload_span(src.axis.data(), src.axis.size_bytes()) ||
            !valid_upload_span(src.samples.data(), src.samples.size_bytes())) {
            outError.diagnostic = std::string(label) + ": curve sample count invalid";
            return false;
        }
        const int n = static_cast<int>(sampleCount);

        // If the allocation matches, update in place to avoid alloc/free churn (common during slider scrubs).
        if (dst.x && dst.y && dst.n == n) {
            setComplete = false;
            if (!overwrite_curve_locked(resources, dst, src, cudaStreamOpaque, resourcesLock, label, outError)) {
                return false;
            }

            dst.domainBegin = 0;
            dst.domainEnd = n - 1;
            dst.n = n;
            return true;
        }

        DeviceCurve tmp{};
        resourcesLock.unlock();
        const bool allocOk =
            alloc_and_upload_curve(
                resources,
                tmp,
                src,
                cudaStreamOpaque,
                outError);
        if (!relock_resources_after_offlock_upload(resources, &resourcesLock, allocOk, outError)) {
            discard_curve(resources, tmp, cudaStreamOpaque, outError);
            return false;
        }
        if (!allocOk) {
            outError.diagnostic = std::string(label) + ": " + outError.diagnostic;
            return false;
        }

        setComplete = false;
        const size_t oldBytes = static_cast<size_t>(std::max(0, dst.n)) * sizeof(float);
        if (dst.x) {
            if (!retire_ptr_locked(resources, dst.x, oldBytes, Resources::RetireKind::DeviceFree, cudaStreamOpaque, label, outError)) {
                discard_curve(resources, tmp, cudaStreamOpaque, outError);
                return false;
            }
            dst.x = nullptr;
        }
        if (dst.y) {
            if (!retire_ptr_locked(resources, dst.y, oldBytes, Resources::RetireKind::DeviceFree, cudaStreamOpaque, label, outError)) {
                discard_curve(resources, tmp, cudaStreamOpaque, outError);
                return false;
            }
            dst.y = nullptr;
        }

        dst = tmp;
        return true;
    }

    static bool alloc_and_upload_spectral_samples(Resources& resources, DeviceCurve& dst, const std::vector<float>& src, void* cudaStreamOpaque, const char* label, Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (src.empty()) {
            outError.diagnostic = std::string(label) + " array is empty";
            return false;
        }
        const int n = static_cast<int>(src.size());
        if (n <= 0) {
            outError.diagnostic = std::string(label) + " sample count invalid";
            return false;
        }
        const size_t bytes = static_cast<size_t>(n) * sizeof(float);
        if (!allocate_owned_device(
                resources,
                reinterpret_cast<void**>(&dst.y),
                bytes,
                label,
                outError)) {
            free_curve(resources, dst, &outError);
            return false;
        }
        if (!enqueue_host_to_device_copy(
                resources,
                HostToDeviceCopyRequest{"alloc_and_upload_spectral_samples", label},
                dst.y,
                src.data(),
                bytes,
                cudaStreamOpaque,
                outError)) {
            discard_curve(resources, dst, cudaStreamOpaque, outError);
            return false;
        }
        dst.n = n;
        dst.domainBegin = 0;
        dst.domainEnd = n - 1;
        return true;
    }

    bool upload_spectral_samples_locked(
        Resources& resources,
        DeviceCurve& dst,
        const std::vector<float>& src,
        void* cudaStreamOpaque,
        std::unique_lock<std::mutex>& resourcesLock,
        const char* label,
        Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (src.empty() || src.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            outError.diagnostic = std::string(label ? label : "spectral samples") + " sample count invalid";
            return false;
        }

        const int n = static_cast<int>(src.size());
        if (n <= 0) {
            outError.diagnostic = std::string(label ? label : "spectral samples") + " sample count invalid";
            return false;
        }

        const size_t bytes = static_cast<size_t>(n) * sizeof(float);
        if (dst.y && dst.n == n) {
            if (!overwrite_array_locked(resources, {"upload_spectral_samples_locked", label}, dst.y, src.data(), bytes, cudaStreamOpaque, resourcesLock, outError)) {
                return false;
            }
            dst.n = n;
            dst.domainBegin = 0;
            dst.domainEnd = n - 1;
            return true;
        }

        DeviceCurve tmp{};
        resourcesLock.unlock();
        const bool allocOk =
            alloc_and_upload_spectral_samples(resources, tmp, src, cudaStreamOpaque, label, outError);
        if (!relock_resources_after_offlock_upload(resources, &resourcesLock, allocOk, outError)) {
            discard_curve(resources, tmp, cudaStreamOpaque, outError);
            return false;
        }
        if (!allocOk) {
            return false;
        }

        if (!retire_curve_locked(resources, dst, cudaStreamOpaque, label, outError)) {
            discard_curve(resources, tmp, cudaStreamOpaque, outError);
            return false;
        }

        dst = tmp;
        return true;
    }


    static bool validate_upload_owner_locked(
        Resources& resources,
        const ResourceManager::DeviceContextKey& key,
        std::uint64_t epoch,
        Failure& outError) {
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }
        if (resources.contextInvalidatedByProvenLoss || resources.contextEpoch != epoch ||
            !(resources.ownerContextKey == key)) {
            outError.diagnostic = "CUDA resource owner changed during upload staging";
            return false;
        }
        return true;
    }

    static bool overwrite_allocations_match_locked(
        Resources& resources,
        std::initializer_list<void*> pointers,
        std::size_t bytes) {
        const std::lock_guard<std::mutex> lock(resources.deviceAllocationRecordsMutex);
        return std::all_of(pointers.begin(), pointers.end(), [&](void* pointer) {
            const auto record = resources.deviceAllocationRecords.find(pointer);
            return record != resources.deviceAllocationRecords.end() && record->second.bytes() == bytes &&
                   record->second.state() == DeviceReservationState::Committed;
        });
    }

    template <typename Matches>
    static bool upload_pieces(
        Resources& resources, const HostToDeviceCopyRequest& request, void* dst, const void* src, std::size_t bytes, void* stream, std::unique_lock<std::mutex>* overwriteLock, Matches matches, Failure& error) {
        if (!valid_upload_span(dst, bytes) || !valid_upload_span(src, bytes)) {
            set_failure(error, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "invalid CUDA upload extent");
            return false;
        }
        constexpr std::size_t kPieceBytes = 16ull * 1024 * 1024;
        const auto limit = request.kind == UploadKind::Stbn && bytes == kStbnStagingBytes ? bytes : kPieceBytes;
        const auto key = resources.ownerContextKey;
        const auto epoch = resources.contextEpoch;
        const PinnedUploadContextKey stagingKey{key.deviceId, key.contextOpaque, epoch};
        for (std::size_t offset = 0; offset < bytes;) {
            const auto length = std::min(bytes - offset, limit);
            StagedHostUpload staged;
            if (overwriteLock) {
                overwriteLock->unlock();
            }
            const bool ready = stage_upload_piece(stagingKey, request, static_cast<const std::byte*>(src) + offset, length, staged, error);
            if (overwriteLock) {
                overwriteLock->lock();
            }
            // Fresh allocations are private to this call. Published destinations
            // must still match the whole allocation (both pointers for a pair).
            std::unique_lock fresh(resources.m, std::defer_lock);
            if (!overwriteLock) {
                fresh.lock();
            }
            if (!ready) {
                staged.report_failure(resources, stream, error);
                return false;
            }
            if (!validate_upload_owner_locked(resources, key, epoch, error)) {
                return false;
            }
            if (overwriteLock) {
                if (!matches()) {
                    set_failure(error, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "CUDA upload destination changed during staging");
                    return false;
                }
                if (!wait_for_frame_use_events_locked(resources, stream, request.label, error)) {
                    return false;
                }
            } else {
                fresh.unlock();
            }
            if (!enqueue_staged_host_to_device_copy(resources, request, static_cast<std::byte*>(dst) + offset, length, stream, staged, overwriteLock != nullptr, error)) {
                return false;
            }
            offset += length;
        }
        return true;
    }

    bool enqueue_host_to_device_copy(
        Resources& resources, const HostToDeviceCopyRequest& request, void* dst, const void* src, std::size_t bytes, void* cudaStreamOpaque, Failure& outError) noexcept try {
        outError = {};
        if (bytes == 0) {
            return true;
        }
        const auto privateAllocation = [] {
            return true;
        };
        return upload_pieces(resources, request, dst, src, bytes, cudaStreamOpaque, nullptr, privateAllocation, outError);
    } catch (...) {
        JuicerLogging::discard_current_exception();
        outError.diagnostic.clear();
        return false;
    }

    template <typename Sample>
    static bool overwrite_array_locked(
        Resources& resources, const HostToDeviceCopyRequest& request, Sample*& dst, const Sample* src, std::size_t bytes, void* cudaStreamOpaque, std::unique_lock<std::mutex>& resourcesLock, Failure& outError) {
        Sample* const destination = dst;
        const auto matches = [&] {
            return dst == destination && overwrite_allocations_match_locked(resources, {dst}, bytes);
        };
        return upload_pieces(resources, request, dst, src, bytes, cudaStreamOpaque, &resourcesLock, matches, outError);
    }

    static bool overwrite_curve_locked(
        Resources& resources, DeviceCurve& dst, const CurveUploadView& src, void* cudaStreamOpaque, std::unique_lock<std::mutex>& resourcesLock, const char* label, Failure& outError) {
        const DeviceCurve destination = dst;
        const std::size_t bytes = src.axis.size_bytes();
        const auto matches = [&] {
            return dst.x == destination.x && dst.y == destination.y && dst.n == destination.n &&
                   overwrite_allocations_match_locked(resources, {dst.x, dst.y}, bytes);
        };
        const std::string base = label ? label : "curve";
        const std::string labelX = base + ".x";
        const std::string labelY = base + ".y";
        return upload_pieces(resources, {"upload_curve_locked", labelX.c_str()}, destination.x, src.axis.data(), bytes, cudaStreamOpaque, &resourcesLock, matches, outError) &&
               upload_pieces(resources, {"upload_curve_locked", labelY.c_str()}, destination.y, src.samples.data(), bytes, cudaStreamOpaque, &resourcesLock, matches, outError);
    }

} // namespace JuicerCuda
