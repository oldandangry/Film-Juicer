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
#include "juicer_host_preparation.h"

#include "Logging.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdio>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <atomic>
#include <span>
#include <sstream>
#include <exception>
#include <type_traits>
#include <unordered_map>
#include <utility>

#if defined(JUICER_TEST_SEAMS)
#include "observed_operations.h"
namespace JuicerTest {
    cudaError_t spatial_dir_allocation_fault(const char* label) noexcept;
    void observe_dir_allocation(const char* label, void* pointer) noexcept;
    bool reject_dir_retirement_reservation(const char* label) noexcept;
    cudaError_t allocate_tracked_device(JuicerCuda::Resources& resources, void** pointer, std::size_t bytes, const char* label);
    cudaError_t peek_tracked_allocation_error(const char* label);
    cudaError_t consume_tracked_allocation_error(const char* label);
    void observe_dir_reclaim() noexcept;
    void observe_carrier_transfer(bool detached) noexcept;
    void before_owned_retire_poll(JuicerCuda::Resources& resources, const void* pointer, const char* label) noexcept;
    cudaError_t frame_retire_record_fault(void* pointer, const JuicerCuda::TrackedDeviceBuffer& allocation);
    bool reject_frame_adoption() noexcept;
    bool reject_frame_ledger_release(const JuicerCuda::TrackedDeviceBuffer& allocation) noexcept;
    void frame_ledger_released(const JuicerCuda::TrackedDeviceBuffer& allocation) noexcept;
    void visit_detached_frame_allocation(const JuicerCuda::Resources& resources, void* pointer, const JuicerCuda::TrackedDeviceBuffer& allocation, bool invalidating);
    void removed_frame_registration(const JuicerCuda::Resources& resources);
    cudaError_t free_frame_device(void* pointer, cudaError_t (*freeDevice)(void*));
    cudaError_t stream_wait_for_frame_use(cudaStream_t stream, cudaEvent_t event) noexcept;
    void before_frame_use_wait();
    void observe_gaussian_frame_use(JuicerCuda::Resources& resources);
} // namespace JuicerTest
#endif

namespace JuicerCuda {

    static bool drain_invalidated_host_allocations(Resources& resources, Failure& outError) noexcept;

    static bool free_scan_error_buffers(Resources& resources, Failure& outError) noexcept;

    static bool validate_resource_context_locked(
        Resources& resources,
        Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (resources.contextInvalidatedByProvenLoss) {
            set_failure(outError, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "CUDA resource owner epoch was invalidated");
            return false;
        }
        int cur = -1;
        const cudaError_t devErr = cudaGetDevice(&cur);
        if (devErr != cudaSuccess || cur < 0) {
            set_failure(outError, runtime_failure_status(devErr), "cudaGetDevice failed for cached resources");
            return false;
        }
        if (resources.ownerContextKey.deviceId != cur ||
            resources.deviceId != cur || resources.contextEpoch == 0 ||
            !resources.deviceLedger) {
            outError.diagnostic = "CUDA device mismatch for cached resources";
            return false;
        }
        void* currentContextOpaque = nullptr;
        std::string contextError;
        int contextCode = 0;
        bool queried = false;
        try {
            queried = query_current_cuda_context(currentContextOpaque, contextError, &contextCode);
        } catch (...) {
            if (contextCode == 0) {
                throw;
            }
        }
        if (!queried || currentContextOpaque != resources.ownerContextKey.contextOpaque) {
            set_failure(outError, driver_failure_status(contextCode), contextError.empty() ? "CUDA context query or identity mismatch for cached resources" : std::string_view(contextError));
            return false;
        }
        return true;
    }

    bool validate_resource_owner_locked(Resources& resources, Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (!validate_resource_context_locked(resources, outError)) {
            return false;
        }
        if (resources.frameUseFenceQuarantined) {
            outError.diagnostic = "CUDA resources quarantined after unfenced frame use";
            return false;
        }
        return true;
    }

    bool synchronize_frame_allocations(Resources& resources, void* stream, Failure& failure) {
        if (!validate_resource_context_locked(resources, failure)) {
            return false;
        }
        const auto code = ResourceOperations::synchronize_stream(reinterpret_cast<cudaStream_t>(stream));
        if (code == cudaSuccess) {
            return true;
        }
        set_failure(failure, runtime_failure_status(code), "frame allocation producer wait failed");
        return false;
    }

    struct DeferredDestroyQueue {
        Resources* head = nullptr;

        void push(Resources* resources) noexcept {
            resources->_deferredDestroyNext = head;
            head = resources;
        }

        Resources* pop() noexcept {
            auto* resources = head;
            head = resources->_deferredDestroyNext;
            resources->_deferredDestroyNext = nullptr;
            return resources;
        }

        [[nodiscard]] std::size_t size() const noexcept {
            std::size_t count = 0;
            for (auto* entry = head; entry; entry = entry->_deferredDestroyNext) {
                ++count;
            }
            return count;
        }

        void extract(const ResourceManager::DeviceContextKey& key, std::uint64_t epoch, DeferredDestroyQueue& ready) noexcept {
            auto** link = &head;
            while (*link) {
                auto* entry = *link;
                if (entry->ownerContextKey == key && entry->contextEpoch == epoch) {
                    *link = entry->_deferredDestroyNext;
                    ready.push(entry);
                } else {
                    link = &entry->_deferredDestroyNext;
                }
            }
        }

        void extract_invalidated(DeferredDestroyQueue& ready) noexcept {
            auto** link = &head;
            while (*link) {
                auto* entry = *link;
                if (entry->contextInvalidatedByProvenLoss) {
                    *link = entry->_deferredDestroyNext;
                    ready.push(entry);
                } else {
                    link = &entry->_deferredDestroyNext;
                }
            }
        }
    };

    static DeferredDestroyQueue& deferred_destroy_queue() noexcept {
        static DeferredDestroyQueue queue;
        return queue;
    }

    namespace {
        // Only queue links are protected. Nonthrowing acquisition allows an extracted
        // batch to restore ownership even during allocation or mutex-exception unwind.
        class DeferredDestroyLock final {
        public:
            DeferredDestroyLock() noexcept {
                while (_held.test_and_set(std::memory_order_acquire)) {
                    _held.wait(true, std::memory_order_relaxed);
                }
            }
            ~DeferredDestroyLock() {
                _held.clear(std::memory_order_release);
                _held.notify_one();
            }
            DeferredDestroyLock(const DeferredDestroyLock&) = delete;
            DeferredDestroyLock& operator=(const DeferredDestroyLock&) = delete;

        private:
            static inline std::atomic_flag _held = ATOMIC_FLAG_INIT;
        };

        struct DeferredDestroyBatch {
            DeferredDestroyBatch() = default;
            DeferredDestroyBatch(const DeferredDestroyBatch&) = delete;
            DeferredDestroyBatch& operator=(const DeferredDestroyBatch&) = delete;

            DeferredDestroyQueue entries;

            ~DeferredDestroyBatch() {
                const DeferredDestroyLock lock;
                while (entries.head) {
                    deferred_destroy_queue().push(entries.pop());
                }
            }
        };
    } // namespace

    static void defer_destroy(Resources* resources) noexcept {
        const DeferredDestroyLock lock;
        deferred_destroy_queue().push(resources);
    }

    static bool query_current_cuda_device(int& outDeviceId, std::string& outError) {
        outDeviceId = -1;
        outError.clear();
        const cudaError_t err = cudaGetDevice(&outDeviceId);
        if (err != cudaSuccess || outDeviceId < 0) {
            outError = std::string("cudaGetDevice failed: ") + (cudaGetErrorString(err) ? cudaGetErrorString(err) : "(unknown)");
            outDeviceId = -1;
            return false;
        }
        return true;
    }

    namespace {
        struct OwnerMatch {
            bool device = false;
            bool context = false;

            [[nodiscard]] bool matches() const noexcept {
                return device && context;
            }
        };

        struct TeardownFacts {
            OwnerMatch ownerMatch;
            bool switchAttempted = false;
            bool switchSucceeded = false;
        };
    } // namespace

    static OwnerMatch owner_matches_current(
        int ownerDeviceId,
        void* ownerContextOpaque,
        int currentDeviceId,
        bool currentDeviceValid,
        void* currentContextOpaque,
        bool currentContextValid) {
        return {
            .device = ownerDeviceId < 0 || (currentDeviceValid && currentDeviceId == ownerDeviceId),
            .context = ownerContextOpaque == nullptr ||
                       (currentContextValid && currentContextOpaque == ownerContextOpaque),
        };
    }

    static void trace_teardown_event(
        const char* stage,
        const char* outcome,
        int ownerDeviceId,
        void* ownerContextOpaque,
        int currentDeviceId,
        void* currentContextOpaque,
        TeardownFacts facts,
        std::size_t deferredQueueDepth,
        const std::string& detail) noexcept {
        try {
            if (!JTRACE_ENABLED(2)) {
                return;
            }
            const std::uintptr_t ownerContextBits =
                reinterpret_cast<std::uintptr_t>(ownerContextOpaque);
            const std::uintptr_t currentContextBits =
                reinterpret_cast<std::uintptr_t>(currentContextOpaque);
            std::ostringstream oss;
            oss << "stage=" << (stage ? stage : "unknown")
                << " outcome=" << (outcome ? outcome : "unknown")
                << " owner_device=" << ownerDeviceId
                << " current_device=" << currentDeviceId
                << " owner_context=" << ownerContextBits
                << " current_context=" << currentContextBits
                << " device_match=" << (facts.ownerMatch.device ? 1 : 0)
                << " context_match=" << (facts.ownerMatch.context ? 1 : 0)
                << " switch_attempted=" << (facts.switchAttempted ? 1 : 0)
                << " switch_succeeded=" << (facts.switchSucceeded ? 1 : 0)
                << " retire_attempted=0 retire_accepted=0"
                << " deferred_queue_depth=" << static_cast<unsigned long long>(deferredQueueDepth);
            if (!detail.empty()) {
                oss << " detail=" << detail;
            }
            JTRACE("MSTDN", oss.str());
        } catch (...) {
            JuicerLogging::discard_current_exception();
        }
    }

    static bool reap_deferred_destroy_queue(
        const char* stage,
        const ResourceManager::DeviceContextKey& requiredContext,
        std::uint64_t epoch,
        Failure* outError = nullptr) {
        DeferredDestroyBatch ready;
        std::size_t remainingDepth = 0;
        int currentDeviceId = -1;
        const cudaError_t deviceCode = cudaGetDevice(&currentDeviceId);
        const bool currentDeviceValid = deviceCode == cudaSuccess && currentDeviceId >= 0;
        if (!currentDeviceValid) {
            if (outError) {
                set_failure(*outError, runtime_failure_status(deviceCode), "deferred destruction could not query the current CUDA device");
            }
            return false;
        }
        void* currentContextOpaque = nullptr;
        std::string contextError;
        int contextCode = 0;
        bool currentContextValid = false;
        try {
            currentContextValid = query_current_cuda_context(currentContextOpaque, contextError, &contextCode);
        } catch (...) {
            if (contextCode == 0) {
                throw;
            }
        }
        if (!currentContextValid ||
            (requiredContext.deviceId != currentDeviceId || requiredContext.contextOpaque != currentContextOpaque)) {
            if (outError) {
                set_failure(*outError, driver_failure_status(contextCode), contextError.empty() ? "deferred destruction requires the exact current owner context" : std::string_view(contextError));
            }
            return false;
        }

        {
            const DeferredDestroyLock lock;
            deferred_destroy_queue().extract({currentDeviceId, currentContextOpaque}, epoch, ready.entries);
            remainingDepth = deferred_destroy_queue().size();
        }

        while (auto* resources = ready.entries.head) {
            trace_teardown_event(stage, "deferred_reap", resources->ownerContextKey.deviceId, resources->ownerContextKey.contextOpaque, currentDeviceId, currentContextOpaque, {.ownerMatch = {.device = true, .context = true}}, remainingDepth, contextError);
            Failure drainError;
            if (!drain_for_context_retire(*resources, drainError)) {
                if (outError) {
                    *outError = std::move(drainError);
                }
                // Restore the failed and all unprocessed entries exactly once.
                return false;
            }
            delete ready.entries.pop();
        }
        return true;
    }

    static void retry_invalidated_host_allocations() noexcept {
        DeferredDestroyQueue ready;
        {
            const DeferredDestroyLock lock;
            deferred_destroy_queue().extract_invalidated(ready);
        }
        while (ready.head) {
            auto* retained = ready.pop();
            Failure ignored;
            if (drain_invalidated_host_allocations(*retained, ignored)) {
                delete retained;
            } else {
                defer_destroy(retained);
            }
        }
    }

    void invalidate_deferred_resources_after_proven_context_loss(const ResourceManager::DeviceContextKey& key, std::uint64_t epoch) {
        DeferredDestroyQueue ready;
        {
            const DeferredDestroyLock lock;
            deferred_destroy_queue().extract(key, epoch, ready);
        }
        while (ready.head) {
            auto* retained = ready.pop();
            invalidate_resources_after_proven_context_loss(*retained);
            Failure ignored;
            if (drain_invalidated_host_allocations(*retained, ignored)) {
                delete retained;
            } else {
                defer_destroy(retained);
            }
        }
    }

    bool drain_deferred_resources(const ResourceManager::DeviceContextKey& key, std::uint64_t epoch, Failure& outError) {
        return reap_deferred_destroy_queue("context_retire", key, epoch, &outError);
    }

    TrackedDeviceBuffer::TrackedDeviceBuffer(void* pointer, DeviceByteReservation reservation) noexcept
        : _pointer(pointer), _reservation(std::move(reservation)) {
    }

    TrackedDeviceBuffer::TrackedDeviceBuffer(TrackedDeviceBuffer&& other) noexcept
        : frameCompletion(std::exchange(other.frameCompletion, FrameAllocationCompletion::Pending)),
          _pointer(std::exchange(other._pointer, nullptr)), _reservation(std::move(other._reservation)) {
    }

    bool TrackedDeviceBuffer::take(TrackedDeviceBuffer& other, Failure& failure) noexcept {
        if (this != &other) {
            if (_pointer || _reservation.active()) {
                set_failure(failure, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "device buffer transfer requires an empty destination");
                return false;
            }
            frameCompletion = std::exchange(other.frameCompletion, FrameAllocationCompletion::Pending);
            _pointer = std::exchange(other._pointer, nullptr);
            _reservation = std::move(other._reservation);
        }
        return true;
    }

    void TrackedDeviceBuffer::forget_after_context_loss() noexcept {
        _pointer = nullptr;
        _reservation = {};
    }

    bool TrackedDeviceBuffer::mark_retiring(Failure& failure, const TrackedDeviceBuffer* companion) noexcept try {
        if (!companion && _reservation.state() == DeviceReservationState::Retiring) {
            return true;
        }
        return _reservation.mark_retiring(failure.diagnostic, companion ? &companion->_reservation : nullptr);
    } catch (...) {
        set_failure(failure, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "device retirement bookkeeping failed");
        return false;
    }

    bool TrackedDeviceBuffer::recommit_after_completion(const DeviceAllocationLedger& owner, const DeviceReservationRequest& request, Failure& failure) {
        if (!_pointer || frameCompletion != FrameAllocationCompletion::Proven) {
            set_failure(failure, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "invalid retired frame allocation");
            return false;
        }
        return _reservation.recommit_after_completion(owner, request, failure);
    }

    bool TrackedDeviceBuffer::free_after_completion(Failure& failure) noexcept {
        return free_after_completion(failure, ResourceOperations::free_device);
    }

    bool TrackedDeviceBuffer::free_after_completion(Failure& failure, cudaError_t (*freeDevice)(void*)) noexcept try {
        if (!_reservation.active()) {
            return !_pointer;
        }
        if (!mark_retiring(failure)) {
            return false;
        }
        if (_pointer) {
            const auto status =
#if defined(JUICER_TEST_SEAMS)
                JuicerTest::free_frame_device(_pointer, freeDevice);
#else
                freeDevice(_pointer);
#endif
            if (status != cudaSuccess) {
                set_failure(failure, runtime_failure_status(status), "CUDA device buffer free failed");
                return false;
            }
            _pointer = nullptr;
        }
#if defined(JUICER_TEST_SEAMS)
        if (JuicerTest::reject_frame_ledger_release(*this)) {
            set_failure(failure, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "injected frame ledger release failure");
            return false;
        }
#endif
        const bool released = _reservation.release_after_physical_free(true, failure.diagnostic);
#if defined(JUICER_TEST_SEAMS)
        if (released) {
            JuicerTest::frame_ledger_released(*this);
        }
#endif
        return released;
    } catch (...) {
        set_failure(failure, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "CUDA device buffer release bookkeeping failed");
        return false;
    }

    bool RetiredEvent::take(RetiredEvent& other, Failure& failure) noexcept {
        if (this != &other) {
            if (_event) {
                set_failure(failure, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "event transfer requires an empty destination");
                return false;
            }
            _event = other.release();
        }
        return true;
    }

    cudaError_t RetiredEvent::destroy() noexcept {
        if (!_event) {
            return cudaSuccess;
        }
        const auto result = ResourceOperations::destroy_event(_event);
        if (result == cudaSuccess) {
            _event = nullptr;
        }
        return result;
    }

    bool PinnedBuffer::take(PinnedBuffer& other, Failure& failure) noexcept {
        if (this != &other) {
            if (_pointer) {
                set_failure(failure, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "pinned buffer transfer requires an empty destination");
                return false;
            }
            _pointer = std::exchange(other._pointer, nullptr);
        }
        return true;
    }

    cudaError_t PinnedBuffer::free_after_completion() noexcept {
        if (!_pointer) {
            return cudaSuccess;
        }
        const auto result = ResourceOperations::free_host(_pointer);
        if (result == cudaSuccess) {
            _pointer = nullptr;
        }
        return result;
    }

    bool allocate_tracked_device_buffer(
        Resources& resources,
        std::size_t bytes,
        const char* label,
        TrackedDeviceAllocations::node_type& node,
        Failure& outError) {
        TrackedDeviceAllocations staged;
        try {
            staged.try_emplace(nullptr);
            node = staged.extract(staged.begin());
        } catch (...) {
            set_failure(outError, {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0}, "failed to stage CUDA allocation record");
            return false;
        }

        DeviceByteReservation reservation;
        if (!resources.deviceLedger->reserve(
                {resources.ownerContextKey, resources.contextEpoch, static_cast<std::uint64_t>(bytes)},
                reservation,
                outError)) {
            return false;
        }

        void* allocated = nullptr;
#if defined(JUICER_TEST_SEAMS)
        const auto peek = [label] {
            return JuicerTest::peek_tracked_allocation_error(label);
        };
        const auto consume = [label] {
            return JuicerTest::consume_tracked_allocation_error(label);
        };
        const bool runtimeErrorSlotWasClear = peek() == cudaSuccess;
        const auto status = JuicerTest::allocate_tracked_device(resources, &allocated, bytes, label);
#else
        const auto peek = [] {
            return cudaPeekAtLastError();
        };
        const auto consume = [] {
            return cudaGetLastError();
        };
        const bool runtimeErrorSlotWasClear = peek() == cudaSuccess;
        const auto status = cudaMalloc(&allocated, bytes);
#endif
        if (status != cudaSuccess || !allocated) {
            auto failureStatus = runtime_failure_status(status);
            std::array<char, 320> message{};
            if (status == cudaErrorMemoryAllocation && !allocated && runtimeErrorSlotWasClear) {
                // Consume only a matching OOM. Either query can independently
                // report another Runtime failure on the issuing thread.
                const auto failurePeek = peek();
                const bool matchingOom = failurePeek == status;
                const auto observed = matchingOom ? consume() : failurePeek;
                if (observed != cudaSuccess && observed != status) {
                    outError.distinctAllocationRuntimeError = true;
                    const auto observedStatus = runtime_failure_status(observed);
                    if (observedStatus.category == FJ_STATUS_CONTEXT_LOSS) {
                        record_cleanup_context_loss(outError, observedStatus);
                    } else {
                        failureStatus = observedStatus;
                    }
                    std::snprintf(message.data(), message.size(), "%s after cudaMalloc(%s) refused memory: %s", matchingOom ? "cudaGetLastError" : "cudaPeekAtLastError", label, cudaGetErrorString(observed));
                    set_failure(outError, failureStatus, message.data());
                    return false;
                }
            }
            std::snprintf(message.data(), message.size(), "cudaMalloc(%s) failed: %s", label, cudaGetErrorString(status));
            set_failure(outError, failureStatus, message.data());
            return false;
        }
        if (!reservation.commit(static_cast<std::uint64_t>(bytes), outError.diagnostic)) {
            (void)cudaFree(allocated);
            return false;
        }
        node.key() = allocated;
        // The extracted node was default-constructed before CUDA acquisition.
        std::destroy_at(&node.mapped());
        std::construct_at(&node.mapped(), allocated, std::move(reservation));
        return true;
    }

    bool allocate_owned_device(
        Resources& resources,
        void** outPtr,
        std::size_t bytes,
        const char* label,
        Failure& outError) {
        outError = {};
        if (!outPtr || *outPtr || bytes == 0 || !label || !label[0] || !resources.deviceLedger) {
            outError.diagnostic = "invalid owned CUDA allocation request";
            return false;
        }
#if defined(JUICER_TEST_SEAMS)
        if (const auto fault = JuicerTest::spatial_dir_allocation_fault(label); fault != cudaSuccess) {
            set_failure(outError, runtime_failure_status(fault), label);
            return false;
        }
#endif
        TrackedDeviceAllocations::node_type node;
        if (!allocate_tracked_device_buffer(resources, bytes, label, node, outError)) {
            return false;
        }
        void* const allocated = node.key();
        {
            const std::lock_guard<std::mutex> lock(resources.deviceAllocationRecordsMutex);
            auto insertion = resources.deviceAllocationRecords.insert(std::move(node));
            node = std::move(insertion.node);
        }
        if (!node.empty()) {
            Failure ignored;
            (void)node.mapped().free_after_completion(ignored);
            set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "owned CUDA allocation pointer collision");
            return false;
        }
        *outPtr = allocated;
#if defined(JUICER_TEST_SEAMS)
        JuicerTest::observe_dir_allocation(label, allocated);
#endif
        return true;
    }

    bool free_owned_device(Resources& resources, void* ptr, Failure& outError) noexcept {
        outError = {};
        if (!ptr) {
            return true;
        }
        try {
            TrackedDeviceAllocations::node_type record;
            {
                const std::lock_guard<std::mutex> lock(resources.deviceAllocationRecordsMutex);
                record = resources.deviceAllocationRecords.extract(ptr);
            }
            if (record.empty()) {
                outError.diagnostic = "unregistered owned CUDA free";
                return false;
            }
            if (!record.mapped().free_after_completion(outError, ResourceOperations::free_device)) {
                const std::lock_guard<std::mutex> lock(resources.deviceAllocationRecordsMutex);
                // The key remains the lookup identity even if only the ledger
                // record is left after a successful physical free.
                resources.deviceAllocationRecords.insert(std::move(record));
                return false;
            }
            return true;
        } catch (...) {
            JuicerLogging::discard_current_exception();
            return false;
        }
    }

    void free_owned_device_noexcept(Resources& resources, void* ptr, Failure* firstFailure) noexcept {
        Failure cleanup;
        if (!free_owned_device(resources, ptr, cleanup) && firstFailure) {
            retain_first_failure(*firstFailure, std::move(cleanup));
        }
    }

    bool free_unpublished_scratch_plane(Resources& resources, std::unique_lock<std::mutex>& lock, void* plane, Failure& outError) {
        // The serialized NativeCall excludes other queue producers during this
        // release. The active submission holds the exact context owner.
        outError = {};
        try {
            resources.retireQueue.reserve(resources.retireQueue.size() + 1);
        } catch (const std::bad_alloc&) {
            set_failure(outError, {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0}, "failed to reserve scratch rollback retirement record");
            return false;
        }
        TrackedDeviceAllocations::node_type record;
        std::size_t bytes = 0;
        {
            const std::lock_guard recordsLock(resources.deviceAllocationRecordsMutex);
            const auto allocation = resources.deviceAllocationRecords.find(plane);
            if (allocation == resources.deviceAllocationRecords.end() || allocation->second.get() != plane) {
                set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "unregistered scratch rollback allocation");
                return false;
            }
            bytes = allocation->second.bytes();
            if (bytes > std::numeric_limits<std::size_t>::max() - resources.retireBytes ||
                bytes > std::numeric_limits<std::size_t>::max() - resources.retireScratchBytes) {
                set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "scratch rollback retirement byte accounting overflow");
                return false;
            }
            record = resources.deviceAllocationRecords.extract(allocation);
        }
        lock.unlock();
        const bool released = record.mapped().free_after_completion(outError);
        lock.lock();
        if (released) {
            return true;
        }
        if (record.mapped().get()) {
            const std::lock_guard recordsLock(resources.deviceAllocationRecordsMutex);
            resources.deviceAllocationRecords.insert(std::move(record));
        } else {
            // The plane never fed GPU work and its address is physically free.
            // The remaining reservation still belongs to this exact epoch.
            auto& entry = resources.retireQueue.emplace_back();
            std::destroy_at(&entry.deviceBuffer);
            std::construct_at(&entry.deviceBuffer, std::move(record.mapped()));
            entry.bytes = bytes;
            entry.scratchTier = true;
            resources.retireBytes += bytes;
            resources.retireScratchBytes += bytes;
        }
        return false;
    }

    static cudaError_t recycle_completion_event_locked(Resources& resources, RetiredEvent& event) noexcept {
        if (!event) {
            return cudaSuccess;
        }
        try {
            resources.completionEventPool.push_back(std::move(event));
            return cudaSuccess;
        } catch (...) {
            return event.destroy();
        }
    }

    static void retain_event_failure(Failure& first, cudaError_t status, const char* message) noexcept {
        Failure failure;
        set_failure(failure, runtime_failure_status(status), message);
        retain_first_failure(first, std::move(failure));
    }

    Failure completion_failure(Resources& resources, cudaError_t status, const char* operation, void* stream, cudaEvent_t event) noexcept {
        resources.invalidate_tables();
        resources.completionFailed = true;
        std::array<char, 512> diagnostic{};
        std::snprintf(diagnostic.data(), diagnostic.size(), "%s owner=%p context=%p epoch=%llu stream=%p event=%p", operation, static_cast<void*>(&resources), resources.ownerContextKey.contextOpaque, static_cast<unsigned long long>(resources.contextEpoch), stream, static_cast<void*>(event));
        Failure failure;
        set_failure(failure, runtime_failure_status(status), diagnostic.data());
        return failure;
    }

    static bool release_retired_resource(Resources::RetireEntry& entry, Failure& failure) noexcept {
        if (entry.kind == Resources::RetireKind::DeviceFree) {
            // A failed physical free must only be retried or drained.
            entry.halationCarrier = {};
            return entry.deviceBuffer.free_after_completion(failure);
        }
        if (const auto result = entry.pinnedBuffer.free_after_completion(); result != cudaSuccess) {
            set_failure(failure, runtime_failure_status(result), "retired pinned allocation free failed");
            return false;
        }
        return true;
    }

    static void erase_retire_entry(Resources& resources, std::size_t index) noexcept {
        auto& entry = resources.retireQueue[index];
        resources.retireBytes -= entry.bytes;
        if (entry.scratchTier) {
            resources.retireScratchBytes -= entry.bytes;
        }
        if (index + 1 != resources.retireQueue.size()) {
            std::destroy_at(&entry);
            std::construct_at(&entry, std::move(resources.retireQueue.back()));
        }
        resources.retireQueue.pop_back();
    }

    namespace {
        // Reserve storage outside resources.m. Select the queue entry only after reacquiring the lock.
        struct CarrierDestination {
            HalationCarrierHandoff& handoff;
            decltype(FrameDeviceAllocations::records)::node_type slot;
            std::size_t bytes = 0;
            bool duplicate = false;
        };
    } // namespace

    static std::size_t reap_retire_queue_locked(Resources& resources, Failure& failure, CarrierDestination* destination = nullptr) noexcept {
        std::size_t reclaimedBytes = 0;
        for (std::size_t index = 0; index < resources.retireQueue.size();) {
            auto& entry = resources.retireQueue[index];
            if (entry.stagingActive || entry.requiresContextDrain) {
                ++index;
                continue;
            }
            if (entry.completionRecorded) {
                const auto status = ResourceOperations::query_event(entry.completion.get());
                if (status != cudaSuccess) {
                    if (status != cudaErrorNotReady) {
                        retain_first_failure(failure, completion_failure(resources, status, "retired allocation completion query failed", nullptr, entry.completion.get()));
                    }
                    ++index;
                    continue;
                }
            }
            // Reuse requires a recorded producer event whose query succeeded on this pass.
            if (destination && destination->bytes == 0 && !destination->duplicate &&
                entry.completionRecorded && entry.completion &&
                entry.halationCarrier.requestedWidth > 0 && entry.halationCarrier.requestedHeight > 0 &&
                entry.halationCarrier.requestedWidth == destination->handoff.extent.requestedWidth &&
                entry.halationCarrier.requestedHeight == destination->handoff.extent.requestedHeight) {
                auto* const pointer = entry.deviceBuffer.get();
                if (destination->handoff.frame.records.contains(pointer)) {
                    destination->duplicate = true;
                    ++index;
                    continue;
                }
                // Hold resources.m from the query through removal so another reaper cannot recycle the event.
                // The event pool and frame node already have space for the transfer.
                if (const auto status = recycle_completion_event_locked(resources, entry.completion); status != cudaSuccess) {
                    retain_event_failure(failure, status, "carrier completion event disposal failed");
                    ++index;
                    continue;
                }
                auto& slot = destination->slot;
                slot.key() = pointer;
                destination->bytes = entry.bytes;
                std::destroy_at(&slot.mapped());
                std::construct_at(&slot.mapped(), std::move(entry.deviceBuffer));
                erase_retire_entry(resources, index);
                continue;
            }
            Failure release;
            if (!release_retired_resource(entry, release)) {
                retain_first_failure(failure, std::move(release));
                ++index;
                continue;
            }
            const auto status = entry.completionRecorded
                                    ? recycle_completion_event_locked(resources, entry.completion)
                                    : entry.completion.destroy();
            if (status != cudaSuccess) {
                retain_event_failure(failure, status, "retired completion event disposal failed");
                ++index;
                continue;
            }
            reclaimedBytes += entry.bytes;
            erase_retire_entry(resources, index);
        }
        return reclaimedBytes;
    }

    bool reap_retire_queue_checked_locked(Resources& resources, Failure& outError) noexcept {
        Failure retirementFailure{{FJ_STATUS_SUCCESS, FJ_API_NONE, 0}, {}};
        reap_retire_queue_locked(resources, retirementFailure);
        if (retirementFailure.status.category == FJ_STATUS_SUCCESS) {
            return true;
        }
        outError = std::move(retirementFailure);
        return false;
    }

    bool reap_scratch_queue(Resources& resources, HalationCarrierHandoff* handoff, std::size_t& reclaimedBytes, Failure& outError) {
        Failure failure{{FJ_STATUS_SUCCESS, FJ_API_NONE, 0}, {}};
        std::optional<CarrierDestination> destination;
        // A replaced pool and an unused node must be destroyed after unlock.
        std::optional<std::vector<RetiredEvent>> spare;
        std::unique_lock lock(resources.m);
        if (handoff && !handoff->carrier && !resources.retireQueue.empty()) {
            auto& pool = resources.completionEventPool;
            // Each entry can return at most one event. Recompute the bound
            // after every unlock, before inspecting any candidate or recording.
            while (!destination || pool.capacity() - pool.size() < resources.retireQueue.size()) {
                const auto capacity = pool.size() + resources.retireQueue.size();
                if (spare && spare->capacity() >= capacity) {
                    for (auto& event : pool) {
                        spare->emplace_back(std::move(event));
                    }
                    spare->swap(pool);
                    break;
                }
                const bool grow = pool.capacity() < capacity;
                lock.unlock();
                try {
                    if (!destination) {
#if defined(JUICER_TEST_SEAMS)
                        JuicerTest::observe_carrier_transfer(false);
#endif
                        auto& records = handoff->frame.records;
                        destination.emplace(*handoff, records.extract(records.emplace(nullptr, TrackedDeviceBuffer{})));
                    }
                    if (grow) {
                        spare.emplace().reserve(capacity);
                    }
                } catch (...) {
                    set_failure(outError, {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0}, "failed to reserve halation carrier handoff");
                    return false;
                }
                lock.lock();
            }
        }
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }
        if (destination) {
            const auto& transaction = handoff->transaction;
            if (!transaction.active || transaction.committed || !handoff->frame.active ||
                resources.ownerContextKey != transaction.snapshot.deviceContextKey || resources.contextEpoch != transaction.contextEpoch) {
                lock.unlock();
                set_failure(outError, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "invalid halation carrier handoff");
                return false;
            }
        }
        reclaimedBytes += reap_retire_queue_locked(resources, failure, destination ? &*destination : nullptr);
        lock.unlock();
        if (destination && destination->duplicate) {
            Failure duplicate;
            set_failure(duplicate, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "duplicate halation carrier pointer");
            retain_first_failure(failure, std::move(duplicate));
        }
        if (destination && destination->bytes != 0) {
            // The active submission pins the owner and epoch. Install the node before recommitting
            // so abort can free the buffer even if a sibling query or the ledger fails.
            const auto record = handoff->frame.records.insert(std::move(destination->slot));
            auto& buffer = record->second;
            buffer.frameCompletion = FrameAllocationCompletion::Proven;
#if defined(JUICER_TEST_SEAMS)
            JuicerTest::observe_carrier_transfer(true);
#endif
            if (failure.status.category == FJ_STATUS_SUCCESS) {
                const DeviceReservationRequest request{resources.ownerContextKey, resources.contextEpoch, destination->bytes};
                if (!buffer.recommit_after_completion(*resources.deviceLedger, request, outError)) {
                    return false;
                }
                handoff->carrier = record->first;
            }
        }
        outError = std::move(failure);
        return outError.status.category == FJ_STATUS_SUCCESS;
    }

    static bool drain_retire_queue_blocking(Resources& resources, Failure& outError) noexcept {
        outError = {{FJ_STATUS_SUCCESS, FJ_API_NONE, 0}, {}};
        for (std::size_t index = 0; index < resources.retireQueue.size();) {
            auto& entry = resources.retireQueue[index];
            Failure failure;
            if (entry.stagingActive) {
                set_failure(failure, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "frame status staging still leased");
                retain_first_failure(outError, std::move(failure));
                ++index;
                continue;
            }
            if (entry.completionRecorded || entry.requiresContextDrain) {
                const auto result = entry.requiresContextDrain ? cudaDeviceSynchronize() : cudaEventSynchronize(entry.completion.get());
                if (result != cudaSuccess) {
                    retain_first_failure(outError, completion_failure(resources, result, "retired allocation completion wait failed", nullptr, entry.completion.get()));
                    ++index;
                    continue;
                }
                entry.completionRecorded = false;
                entry.requiresContextDrain = false;
            }
            if (!release_retired_resource(entry, failure)) {
                retain_first_failure(outError, std::move(failure));
                ++index;
                continue;
            }
            if (const auto status = entry.completion.destroy(); status != cudaSuccess) {
                set_failure(failure, runtime_failure_status(status), "retired completion event destruction failed");
                retain_first_failure(outError, std::move(failure));
                ++index;
                continue;
            }
            erase_retire_entry(resources, index);
        }
        for (auto& event : resources.completionEventPool) {
            if (const auto status = event.destroy(); status != cudaSuccess) {
                Failure failure;
                set_failure(failure, runtime_failure_status(status), "pooled completion event destruction failed");
                retain_first_failure(outError, std::move(failure));
            }
        }
        if (outError.status.category != FJ_STATUS_SUCCESS) {
            return false;
        }
        resources.completionEventPool.clear();
        return true;
    }

    bool allocate_frame_status_staging(Resources& resources, std::size_t bytes, void*& host, cudaEvent_t& event, Failure& outError) {
        const std::lock_guard<std::mutex> lock(resources.m);
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }
        if (bytes > std::numeric_limits<std::size_t>::max() - resources.retireBytes) {
            set_failure(outError, {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0}, "frame status staging byte accounting overflow");
            return false;
        }
        try {
            resources.retireQueue.emplace_back();
        } catch (const std::bad_alloc&) {
            set_failure(outError, {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0}, "frame status staging retention failed");
            return false;
        }
        auto& entry = resources.retireQueue.back();
        entry.kind = Resources::RetireKind::HostPinnedFree;
        cudaEvent_t completion = nullptr;
        const auto createStatus = cudaEventCreateWithFlags(&completion, cudaEventDisableTiming);
        // This unpublished entry was just emplaced under the resource lock.
        std::destroy_at(&entry.completion);
        std::construct_at(&entry.completion, completion);
        if (createStatus != cudaSuccess || !completion) {
            set_failure(outError, runtime_failure_status(createStatus), "highlight boost status event allocation failed");
            return false;
        }
        void* pinned = nullptr;
        const auto allocationStatus = cudaMallocHost(&pinned, bytes);
        std::destroy_at(&entry.pinnedBuffer);
        std::construct_at(&entry.pinnedBuffer, pinned);
        if (pinned) {
            entry.bytes = bytes;
            resources.retireBytes += bytes;
        }
        if (allocationStatus != cudaSuccess || !pinned) {
            set_failure(outError, runtime_failure_status(allocationStatus), "highlight boost status staging allocation failed");
            return false;
        }
        entry.stagingActive = true;
        host = pinned;
        event = completion;
        return true;
    }

    bool retire_frame_status_staging(Resources& resources, void* host, bool completionRecorded, bool requiresContextDrain, Failure& outError) {
        const std::lock_guard<std::mutex> lock(resources.m);
        const auto entry = std::find_if(resources.retireQueue.begin(), resources.retireQueue.end(), [host](const auto& e) {
            return e.stagingActive && e.pinnedBuffer.get() == host;
        });
        if (entry == resources.retireQueue.end()) {
            set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "unregistered frame status staging");
            return false;
        }
        entry->stagingActive = false;
        entry->completionRecorded = completionRecorded;
        entry->requiresContextDrain = requiresContextDrain;
        if (completionRecorded || requiresContextDrain) {
            return true;
        }
        if (!release_retired_resource(*entry, outError)) {
            return false;
        }
        if (const auto status = entry->completion.destroy(); status != cudaSuccess) {
            set_failure(outError, runtime_failure_status(status), "highlight boost event destruction failed");
            return false;
        }
        erase_retire_entry(resources, static_cast<std::size_t>(entry - resources.retireQueue.begin()));
        return true;
    }

    static bool acquire_retire_event_locked(Resources& resources, RetiredEvent& outEvent, Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (outEvent) {
            set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "retire event acquisition requires an empty destination");
            return false;
        }
        while (!resources.completionEventPool.empty()) {
            std::destroy_at(&outEvent);
            std::construct_at(&outEvent, std::move(resources.completionEventPool.back()));
            resources.completionEventPool.pop_back();
            if (outEvent) {
                return true;
            }
        }
        cudaEvent_t ev = nullptr;
        const auto status = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        // The checked empty output is exclusive to this retirement operation.
        std::destroy_at(&outEvent);
        std::construct_at(&outEvent, ev);
        if (status != cudaSuccess || !ev) {
            set_failure(outError, runtime_failure_status(status), "cudaEventCreateWithFlags failed");
            return false;
        }
        return true;
    }

    void Resources::invalidate_tables() noexcept {
        filmComplete = false;
        outputGamutComplete = false;
        printFilmDensityComplete = false;
        printProfileComplete = false;
        printMainComplete = false;
        printPreflashComplete = false;
        noiseComplete = false;
        for (auto& starts : dirStarts) {
            starts.complete = false;
        }
    }

    static void reap_frame_events(Resources& resources, Failure& failure, bool uploadsOnly) noexcept {
        std::vector<Resources::PendingFrameUseEvent>& pending = resources.pendingFrameUseEvents;
        for (std::size_t i = 0; i < pending.size();) {
            Resources::PendingFrameUseEvent& entry = pending[i];
            if (uploadsOnly && !entry.uploadedTables) {
                ++i;
                continue;
            }
            if (entry.recorded) {
                const auto status = ResourceOperations::query_event(entry.event.get());
                if (status != cudaSuccess) {
                    if (status != cudaErrorNotReady) {
                        retain_first_failure(failure, completion_failure(resources, status, "frame use completion query failed", entry.stream, entry.event.get()));
                    }
                    ++i;
                    continue;
                }
            }
            const auto status = entry.recorded
                                    ? recycle_completion_event_locked(resources, entry.event)
                                    : entry.event.destroy();
            if (status == cudaSuccess) {
                // The erased event has completed and released its handle. Move
                // construction shifts the remaining owners without assignment
                // into a live completion-bound wrapper.
                for (std::size_t next = i + 1; next < pending.size(); ++next) {
                    std::destroy_at(&pending[next - 1]);
                    std::construct_at(&pending[next - 1], std::move(pending[next]));
                }
                pending.pop_back();
                continue;
            }
            retain_event_failure(failure, status, "frame use event disposal failed");
            ++i;
        }
    }

    void reap_frame_use_events_locked(Resources& resources, Failure& failure) noexcept {
        reap_frame_events(resources, failure, false);
    }

    static bool join_frame_events_locked(
        Resources& resources,
        void* cudaStreamOpaque,
        const char* label,
        bool uploadsOnly,
        Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        Failure eventFailure{{FJ_STATUS_SUCCESS, FJ_API_NONE, 0}, {}};
        reap_frame_events(resources, eventFailure, uploadsOnly);
        if (eventFailure.status.category != FJ_STATUS_SUCCESS) {
            outError = std::move(eventFailure);
            return false;
        }

        const cudaStream_t stream = cudaStreamOpaque
                                        ? reinterpret_cast<cudaStream_t>(cudaStreamOpaque)
                                        : nullptr;
        for (const Resources::PendingFrameUseEvent& entry : resources.pendingFrameUseEvents) {
            if (!entry.recorded || (uploadsOnly && !entry.uploadedTables)) {
                continue;
            }
            const cudaEvent_t ev = entry.event.get();
#if defined(JUICER_TEST_SEAMS)
            const cudaError_t waitErr = JuicerTest::stream_wait_for_frame_use(stream, ev);
#else
            const cudaError_t waitErr = cudaStreamWaitEvent(stream, ev, 0);
#endif
            if (waitErr != cudaSuccess) {
                std::array<char, 320> diagnostic{};
                std::snprintf(diagnostic.data(), diagnostic.size(), "cudaStreamWaitEvent before %s update failed", label ? label : "resource");
                outError = completion_failure(resources, waitErr, diagnostic.data(), stream, ev);
                return false;
            }
        }
        return true;
    }

    bool wait_for_table_uploads(Resources& resources, void* stream, Failure& outError) {
        const std::lock_guard lock(resources.m);
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }
        if (resources.tableUploadPending) {
            outError.diagnostic = "unfenced table upload at frame admission";
            return false;
        }
        return join_frame_events_locked(resources, stream, "table use", true, outError);
    }

    bool wait_for_frame_use_events_locked(Resources& resources, void* cudaStreamOpaque, const char* label, Failure& outError) {
        return join_frame_events_locked(resources, cudaStreamOpaque, label, false, outError);
    }

    namespace {
        struct RetireFenceRecord {
            cudaEvent_t event = nullptr;
            void* cudaStreamOpaque = nullptr;
            const char* label = nullptr;
#if defined(JUICER_TEST_SEAMS)
            TrackedDeviceBuffer* frameAllocation = nullptr;
#endif
        };
    } // namespace

    static bool record_retire_fence_locked(
        Resources& resources,
        const RetireFenceRecord& record,
        Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        cudaEvent_t retireEv = record.event;
        if (!retireEv) {
            outError.diagnostic = "retire fence event missing";
            return false;
        }
        const cudaStream_t stream = record.cudaStreamOpaque
                                        ? reinterpret_cast<cudaStream_t>(record.cudaStreamOpaque)
                                        : nullptr;
        if (!wait_for_frame_use_events_locked(resources, record.cudaStreamOpaque, record.label, outError)) {
            return false;
        }
        cudaError_t recErr = cudaSuccess;
#if defined(JUICER_TEST_SEAMS)
        if (record.frameAllocation) {
            recErr = JuicerTest::frame_retire_record_fault(record.frameAllocation->get(), *record.frameAllocation);
        }
#endif
        if (recErr == cudaSuccess) {
            recErr = cudaEventRecord(retireEv, stream);
        }
        if (recErr != cudaSuccess) {
            std::array<char, 320> diagnostic{};
            std::snprintf(diagnostic.data(), diagnostic.size(), "cudaEventRecord for %s retire failed", record.label ? record.label : "resource");
            set_failure(outError, runtime_failure_status(recErr), diagnostic.data());
            return false;
        }
        return true;
    }

    bool retire_ptr_locked(Resources& resources, void* ptr, std::size_t bytes, Resources::RetireKind kind, void* cudaStreamOpaque, const char* label, Failure& outError, bool scratchTier, TrackedDeviceBuffer* externalAllocation) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (!ptr) {
            return true;
        }
        if (bytes > std::numeric_limits<std::size_t>::max() -
                        resources.retireBytes ||
            (scratchTier &&
             bytes > std::numeric_limits<std::size_t>::max() -
                         resources.retireScratchBytes)) {
            outError.diagnostic = "CUDA retirement byte accounting overflow";
            return false;
        }

#if defined(JUICER_TEST_SEAMS)
        JuicerTest::before_owned_retire_poll(resources, ptr, label);
#endif
        if (!reap_retire_queue_checked_locked(resources, outError)) {
            return false;
        }

        try {
            resources.retireQueue.emplace_back();
        } catch (...) {
            JuicerLogging::discard_current_exception();
            set_failure(outError, {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0}, "failed to reserve CUDA retirement record");
            return false;
        }
        auto& entry = resources.retireQueue.back();
        entry.kind = Resources::RetireKind::EventOnly;
        const auto discardFence = [&] {
            const auto result = entry.completion.destroy();
            if (result == cudaSuccess) {
                resources.retireQueue.pop_back();
            } else {
                record_cleanup_context_loss(outError, runtime_failure_status(result));
            }
            return false;
        };
        if (!acquire_retire_event_locked(resources, entry.completion, outError)) {
            return discardFence();
        }
        const RetireFenceRecord fenceRecord{
            .event = entry.completion.get(),
            .cudaStreamOpaque = cudaStreamOpaque,
            .label = label,
#if defined(JUICER_TEST_SEAMS)
            .frameAllocation = externalAllocation,
#endif
        };
        if (!record_retire_fence_locked(resources, fenceRecord, outError)) {
            return discardFence();
        }

        if (kind == Resources::RetireKind::DeviceFree) {
            if (externalAllocation) {
                if (externalAllocation->get() != ptr || externalAllocation->bytes() != bytes ||
                    !externalAllocation->mark_retiring(outError)) {
                    if (outError.diagnostic.empty()) {
                        set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "invalid external CUDA retirement allocation");
                    }
                    return discardFence();
                }
                // The new queue entry is empty; installation cannot reject after
                // the fence record and ledger retirement have succeeded.
                std::destroy_at(&entry.deviceBuffer);
                std::construct_at(&entry.deviceBuffer, std::move(*externalAllocation));
            } else {
                const std::lock_guard<std::mutex> lock(resources.deviceAllocationRecordsMutex);
                const auto allocation = resources.deviceAllocationRecords.find(ptr);
                if (allocation == resources.deviceAllocationRecords.end() ||
                    allocation->second.bytes() != bytes) {
                    set_failure(outError, outError.status, "unregistered or size-mismatched CUDA retirement");
                    return discardFence();
                }
                if (!allocation->second.mark_retiring(outError)) {
                    return discardFence();
                }
                std::destroy_at(&entry.deviceBuffer);
                std::construct_at(&entry.deviceBuffer, std::move(allocation->second));
                resources.deviceAllocationRecords.erase(allocation);
            }
        }
        entry.bytes = bytes;
        entry.kind = kind;
        entry.scratchTier = scratchTier;
        entry.completionRecorded = true;
        resources.retireBytes += bytes;
        if (scratchTier) {
            resources.retireScratchBytes += bytes;
        }
        return true;
    }

    bool retire_leased_scratch_plane(
        Resources& resources, std::unique_lock<std::mutex>& lock, float*& plane, std::size_t bytes, void* streamOpaque, const char* label, Failure& outError) {
        // Opening the lease already ordered this stream after prior frames.
        // The active submission excludes context drain. NativeCall serializes
        // queue producers, preserving the reserved capacity while m is unlocked.
        outError = {};
        const auto lease = resources.retainedScratchLeaseGeneration;
        const auto context = resources.ownerContextKey;
        const auto epoch = resources.contextEpoch;
        const auto* const pointer = plane;
        if (lease == 0 || !pointer ||
            bytes > std::numeric_limits<std::size_t>::max() - resources.retireBytes ||
            bytes > std::numeric_limits<std::size_t>::max() - resources.retireScratchBytes) {
            set_failure(outError, outError.status, "invalid leased scratch retirement");
            return false;
        }
        try {
#if defined(JUICER_TEST_SEAMS)
            if (JuicerTest::reject_dir_retirement_reservation(label)) {
                throw std::bad_alloc{};
            }
#endif
            resources.retireQueue.reserve(resources.retireQueue.size() + 1);
        } catch (const std::bad_alloc&) {
            set_failure(outError, {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0}, "failed to reserve CUDA retirement record");
            return false;
        }

        cudaEvent_t event = nullptr;
        if (!resources.completionEventPool.empty()) {
            event = resources.completionEventPool.back().release();
            resources.completionEventPool.pop_back();
        }
        lock.unlock();
        auto status = event ? cudaSuccess : cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
        if (status == cudaSuccess) {
            status = ResourceOperations::record_event(event, reinterpret_cast<cudaStream_t>(streamOpaque));
        }
        lock.lock();
        RetiredEvent completion(event);
        if (status != cudaSuccess) {
            set_failure(outError, runtime_failure_status(status), label);
        } else if (resources.retainedScratchLeaseGeneration != lease || resources.ownerContextKey != context ||
                   resources.contextEpoch != epoch || plane != pointer || resources.frameUseFenceQuarantined) {
            set_failure(outError, outError.status, "leased scratch retirement identity changed");
        } else {
            const std::lock_guard<std::mutex> recordsLock(resources.deviceAllocationRecordsMutex);
            const auto allocation = resources.deviceAllocationRecords.find(plane);
            if (allocation == resources.deviceAllocationRecords.end() ||
                allocation->second.get() != plane || allocation->second.bytes() != bytes) {
                set_failure(outError, outError.status, "leased scratch retirement allocation mismatch");
            } else if (allocation->second.mark_retiring(outError)) {
                auto& entry = resources.retireQueue.emplace_back();
                std::destroy_at(&entry.deviceBuffer);
                std::construct_at(&entry.deviceBuffer, std::move(allocation->second));
                resources.deviceAllocationRecords.erase(allocation);
                std::destroy_at(&entry.completion);
                std::construct_at(&entry.completion, std::move(completion));
                entry.bytes = bytes;
                entry.scratchTier = true;
                entry.completionRecorded = true;
                resources.retireBytes += bytes;
                resources.retireScratchBytes += bytes;
                plane = nullptr;
                return true;
            }
        }
        lock.unlock();
        const auto cleanup = completion.destroy();
        lock.lock();
        if (cleanup != cudaSuccess) {
            record_cleanup_context_loss(outError, runtime_failure_status(cleanup));
            auto& entry = resources.retireQueue.emplace_back();
            entry.kind = Resources::RetireKind::EventOnly;
            std::destroy_at(&entry.completion);
            std::construct_at(&entry.completion, std::move(completion));
        }
        return false;
    }


    static void drain_detached_frame_allocations(Resources& resources, Failure& failure) noexcept {
        for (auto registration = resources.frameDeviceAllocations.begin();
             registration != resources.frameDeviceAllocations.end();) {
            if (registration->active) {
                ++registration;
                Failure activeError;
                set_failure(activeError, activeError.status, "CUDA context retains active frame allocations");
                retain_first_failure(failure, std::move(activeError));
                continue;
            }

            auto& records = registration->records;
            for (auto it = records.begin(); it != records.end();) {
#if defined(JUICER_TEST_SEAMS)
                JuicerTest::visit_detached_frame_allocation(resources, it->first, it->second, false);
#endif
                Failure releaseError;
                if (it->second.frameCompletion != FrameAllocationCompletion::Proven) {
                    set_failure(releaseError, releaseError.status, "CUDA context retains loss-only frame allocation");
                } else if (it->second.free_after_completion(releaseError)) {
                    it = records.erase(it);
                    continue;
                }
                retain_first_failure(failure, std::move(releaseError));
                ++it;
            }
            if (records.empty()) {
                registration = resources.frameDeviceAllocations.erase(registration);
#if defined(JUICER_TEST_SEAMS)
                JuicerTest::removed_frame_registration(resources);
#endif
            } else {
                ++registration;
            }
        }
    }

    // Explicit retirement excludes new uploads before waiting on the owner stream.
    static bool drain_gaussian_upload(Resources& resources, Failure& outError) noexcept {
        if (resources.gaussianUploadUnfenced) {
            const auto result = ResourceOperations::synchronize_stream(nullptr);
            if (result != cudaSuccess) {
                set_failure(outError, runtime_failure_status(result), "unpublished Gaussian upload drain failed");
                return false;
            }
            resources.gaussianUploadUnfenced = false;
        }
        return true;
    }

    static bool drain_all_resource_allocations(Resources& resources, Failure& outError) noexcept {
        outError = {{FJ_STATUS_SUCCESS, FJ_API_NONE, 0}, {}};
        for (Resources::PendingFrameUseEvent& entry : resources.pendingFrameUseEvents) {
            if (entry.recorded) {
#if defined(JUICER_TEST_SEAMS)
                JuicerTest::before_frame_use_wait();
#endif
                const auto result = cudaEventSynchronize(entry.event.get());
                if (result != cudaSuccess) {
                    retain_first_failure(outError, completion_failure(resources, result, "frame-use completion wait failed", entry.stream, entry.event.get()));
                } else {
                    entry.recorded = false;
                }
            }
        }
        Failure retireError;
        if (!drain_retire_queue_blocking(resources, retireError)) {
            retain_first_failure(outError, std::move(retireError));
        }
        Failure diffusionError;
        if (!Diffusion::drain_diffusion_resources(resources.diffusion, diffusionError)) {
            retain_first_failure(outError, std::move(diffusionError));
        }
        if (outError.status.category != FJ_STATUS_SUCCESS) {
            return false;
        }

        resources.invalidate_tables();
        free_curve(resources, resources.densB, &outError);
        free_curve(resources, resources.densG, &outError);
        free_curve(resources, resources.densR, &outError);
        free_density_layers(resources, outError);
        for (auto& receiver : resources.dirReceivers) {
            free_owned_device_noexcept(resources, receiver.shares, &outError);
            free_owned_device_noexcept(resources, receiver.scale, &outError);
            free_owned_device_noexcept(resources, receiver.hold, &outError);
            receiver = {};
        }
        free_curve(resources, resources.sensB, &outError);
        free_curve(resources, resources.sensG, &outError);
        free_curve(resources, resources.sensR, &outError);
        free_tables(resources, outError);
        clear_gaussian_cache(resources);
        for (auto& starts : resources.dirStarts) {
            free_owned_device_noexcept(resources, starts.weights, &outError);
            starts = Resources::DirStarts{};
        }
        free_optics_scratch(resources, resources.scannerScratch, outError);
        free_spatial_dir_scratch(
            resources,
            resources.spatialDirScratch,
            outError);
        free_shared_tmp_plane(resources, outError);
        free_stbn(resources, outError);
        free_wang(resources, outError);
        free_print_payloads(resources, outError);
        free_film_tc_lut(resources, outError);
        free_mallett_basis(resources, outError);
        free_output_gamut_table(resources, outError);
        Failure scanError;
        if (!free_scan_error_buffers(resources, scanError)) {
            retain_first_failure(outError, std::move(scanError));
            return false;
        }
        for (auto& [key, slot] : resources.grainV2Banks) {
            (void)key;
            Failure bankError;
            if (slot->bank && !free_owned_device(resources, slot->bank, bankError)) {
                retain_first_failure(outError, std::move(bankError));
                return false;
            }
            slot->bank = nullptr;
        }
        resources.grainV2Banks.clear();
        for (Resources::PendingFrameUseEvent& entry :
             resources.pendingFrameUseEvents) {
            if (const auto status = entry.event.destroy(); status != cudaSuccess) {
                Failure failure;
                set_failure(failure, runtime_failure_status(status), "frame use event destruction failed");
                retain_first_failure(outError, std::move(failure));
                continue;
            }
        }
        if (outError.status.category != FJ_STATUS_SUCCESS) {
            return false;
        }
        resources.pendingFrameUseEvents.clear();

        for (;;) {
            void* orphanedPtr = nullptr;
            {
                const std::lock_guard<std::mutex> allocationLock(
                    resources.deviceAllocationRecordsMutex);
                if (resources.deviceAllocationRecords.empty()) {
                    break;
                }
                orphanedPtr = resources.deviceAllocationRecords.begin()->first;
            }
            Failure freeError;
            if (!free_owned_device(resources, orphanedPtr, freeError)) {
                outError = std::move(freeError);
                break;
            }
        }

        drain_detached_frame_allocations(resources, outError);
        const std::lock_guard<std::mutex> allocationLock(
            resources.deviceAllocationRecordsMutex);
        if (outError.status.category == FJ_STATUS_SUCCESS &&
            resources.deviceAllocationRecords.empty() &&
            resources.frameDeviceAllocations.empty() &&
            resources.contextLossOnlyDeviceAllocationRecords.empty() &&
            resources.retireQueue.empty()) {
            return true;
        }
        if (outError.status.category == FJ_STATUS_SUCCESS) {
            set_failure(outError, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "CUDA context retains live allocations");
        }
        return false;
    }

    bool Resources::drain_defect_transmittance(Failure& outError) {
        if (_defectTransmittance.filmDust.pixels || _defectTransmittance.gate.pixels) {
            for (const auto& entry : pendingFrameUseEvents) {
                if (entry.recorded) {
                    if (const auto status = cudaEventSynchronize(entry.event.get()); status != cudaSuccess) {
                        set_failure(outError, runtime_failure_status(status), "context defect attachment completion wait failed");
                        return false;
                    }
                }
            }
        }
        for (auto& event : _defectRetirementEvents) {
            if (const auto status = event.destroy(); status != cudaSuccess) {
                set_failure(outError, runtime_failure_status(status), "defect attachment retirement event destruction failed");
                return false;
            }
        }
        if (!free_owned_device(*this, _defectTransmittance.filmDust.pixels, outError)) {
            return false;
        }
        {
            const std::lock_guard<std::mutex> lock(m);
            _defectTransmittance.filmDust = {};
        }
        if (!free_owned_device(*this, _defectTransmittance.gate.pixels, outError)) {
            return false;
        }
        {
            const std::lock_guard<std::mutex> lock(m);
            _defectTransmittance.gate = {};
            _defectTransmittance.gateWidth = 0;
            _defectTransmittance.gateHeight = 0;
        }
        return true;
    }

    Resources::~Resources() noexcept {
        try {
            if (contextInvalidatedByProvenLoss) {
                return;
            }
            Failure ignored;
            if (drain_gaussian_upload(*this, ignored) &&
                (!(_defectTransmittance.filmDust.pixels || _defectTransmittance.gate.pixels) ||
                 validate_resource_owner_locked(*this, ignored)) &&
                drain_defect_transmittance(ignored)) {
                (void)drain_all_resource_allocations(*this, ignored);
            }
        } catch (...) {
            JuicerLogging::discard_current_exception();
        }
    }

    bool drain_for_context_retire(Resources& resources, Failure& outError) noexcept try {
        outError = {};
        const std::lock_guard<std::mutex> servingLock(resources.servingUpdateMutex);
        if (resources.contextInvalidatedByProvenLoss) {
            return drain_invalidated_host_allocations(resources, outError);
        }
        // The explicit lifecycle owner has excluded new use. Destruction never
        // reenters Root policy; uncertainty stays in native retirement ownership.
        if (!validate_resource_context_locked(resources, outError)) {
            return false;
        }
        if (!drain_gaussian_upload(resources, outError)) {
            return false;
        }
        bool frameUseFenceQuarantined = false;
        {
            const std::lock_guard<std::mutex> resourceLock(resources.m);
            frameUseFenceQuarantined = resources.frameUseFenceQuarantined || resources.tableUploadPending;
        }
        if (frameUseFenceQuarantined) {
            const auto syncError = ResourceOperations::synchronize_context();
            if (syncError != cudaSuccess) {
                set_failure(outError, runtime_failure_status(syncError), "quarantined frame-use context synchronization failed");
                return false;
            }
            const std::lock_guard<std::mutex> resourceLock(resources.m);
            resources.frameUseFenceQuarantined = false;
            resources.tableUploadPending = false;
        }
        if (!resources.drain_defect_transmittance(outError)) {
            return false;
        }
        const std::lock_guard<std::mutex> resourceLock(resources.m);
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }
        if (!drain_all_resource_allocations(resources, outError)) {
            if (outError.diagnostic.empty()) {
                set_failure(outError, outError.status, "CUDA context resource drain retained failed physical frees");
            }
            return false;
        }
        return true;

    } catch (const std::bad_alloc&) {
        set_failure(outError, {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0}, "CUDA resource drain allocation failed");
        return false;
    } catch (const std::exception& detail) {
        set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, detail.what());
        return false;
    } catch (...) {
        set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "CUDA resource drain failed with unknown exception");
        return false;
    }

    void invalidate_resources_after_proven_context_loss(
        Resources& resources) noexcept {
        try {
            const std::lock_guard<std::mutex> servingLock(resources.servingUpdateMutex);
            const std::lock_guard<std::mutex> resourceLock(resources.m);
            const std::lock_guard<std::mutex> allocationLock(
                resources.deviceAllocationRecordsMutex);
            resources.contextInvalidatedByProvenLoss = true;
            Diffusion::invalidate_diffusion_resources_after_proven_context_loss(
                resources.diffusion);
            clear_gaussian_cache(resources);
            for (auto& starts : resources.dirStarts) {
                starts = Resources::DirStarts{};
            }
            resources.dirReceivers = {};
            resources.grainV2Banks.clear();
            resources.deviceAllocationRecords.clear();
            resources.contextLossOnlyDeviceAllocationRecords.clear();
#if defined(JUICER_TEST_SEAMS)
            for (const auto& registration : resources.frameDeviceAllocations) {
                for (const auto& [pointer, allocation] : registration.records) {
                    JuicerTest::visit_detached_frame_allocation(resources, pointer, allocation, true);
                }
            }
            const auto removedRegistrations = resources.frameDeviceAllocations.size();
#endif
            resources.frameDeviceAllocations.clear();
#if defined(JUICER_TEST_SEAMS)
            for (std::size_t index = 0; index < removedRegistrations; ++index) {
                JuicerTest::removed_frame_registration(resources);
            }
#endif
            for (std::size_t index = 0; index < resources.retireQueue.size();) {
                auto& entry = resources.retireQueue[index];
                entry.deviceBuffer.forget_after_context_loss();
                (void)entry.completion.release();
                // Pinned ownership survives loss even when its tag is malformed.
                // A repeated invalidation must retain the quarantine and charge.
                if (entry.kind != Resources::RetireKind::HostPinnedFree && !entry.pinnedBuffer) {
                    erase_retire_entry(resources, index);
                    continue;
                }
                entry.completionRecorded = false;
                entry.requiresContextDrain = false;
                entry.stagingActive = false;
                ++index;
            }
            resources.completionEventPool.clear();
            resources.pendingFrameUseEvents.clear();
            resources._defectTransmittance = {};
            for (auto& event : resources._defectRetirementEvents) {
                (void)event.release();
            }
            resources.pendingScanErrorReadbacks.clear();
            for (auto& slot : resources.scanErrorBuffers) {
                (void)slot.event.release();
                slot.device = nullptr;
                slot.leased = false;
            }
            resources.frameUseFenceQuarantined = false;
            resources.tableUploadPending = false;
            resources.gaussianUploadUnfenced = false;
        } catch (...) {
            JuicerLogging::discard_current_exception();
        }
    }

    static bool drain_invalidated_host_allocations(Resources& resources, Failure& outError) noexcept try {
        const std::lock_guard<std::mutex> lock(resources.m);
        outError = {{FJ_STATUS_SUCCESS, FJ_API_NONE, 0}, {}};
        for (std::size_t index = 0; index < resources.retireQueue.size();) {
            auto& entry = resources.retireQueue[index];
            if (entry.kind != Resources::RetireKind::HostPinnedFree) {
                set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "invalidated retire queue contains a non-host allocation");
                return false;
            }
            if (const auto status = entry.pinnedBuffer.free_after_completion(); status != cudaSuccess) {
                Failure failure;
                set_failure(failure, runtime_failure_status(status), "invalidated frame status staging free failed");
                retain_first_failure(outError, std::move(failure));
                ++index;
                continue;
            }
            erase_retire_entry(resources, index);
        }
        for (auto& slot : resources.scanErrorBuffers) {
            if (const auto status = slot.host.free_after_completion(); status != cudaSuccess) {
                Failure failure;
                set_failure(failure, runtime_failure_status(status), "invalidated scan error pinned buffer free failed");
                retain_first_failure(outError, std::move(failure));
            }
        }
        if (outError.status.category != FJ_STATUS_SUCCESS) {
            return false;
        }
        resources.scanErrorBuffers.clear();
        return true;
    } catch (...) {
        set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "invalidated pinned host disposal failed");
        return false;
    }

    Resources::Resources(
        const ResourceManager::DeviceContextKey& contextKey,
        std::uint64_t epoch,
        std::shared_ptr<DeviceAllocationLedger> ledger)
        : ownerContextKey(contextKey),
          contextEpoch(epoch),
          deviceLedger(std::move(ledger)),
          deviceId(contextKey.deviceId) {
    }

    Resources* create(
        const ResourceManager::DeviceContextKey& contextKey,
        std::uint64_t contextEpoch,
        std::shared_ptr<DeviceAllocationLedger> deviceLedger,
        Failure& outError) noexcept {
        try {
            outError = {};
            if (contextKey.deviceId < 0 || contextKey.contextOpaque == nullptr ||
                contextEpoch == 0 || deviceLedger == nullptr) {
                outError.diagnostic =
                    "ResourceDescriptorMismatch component=cuda_resources field=allocation_identity";
                return nullptr;
            }
            retry_invalidated_host_allocations();
            Failure deferredError;
            if (!reap_deferred_destroy_queue("create", contextKey, contextEpoch, &deferredError) && context_loss(deferredError)) {
                outError = std::move(deferredError);
                return nullptr;
            }
            return new Resources(
                contextKey,
                contextEpoch,
                std::move(deviceLedger));
        } catch (...) {
            try {
                outError.diagnostic = "failed to allocate exact-context CUDA resources";
            } catch (...) {
                JuicerLogging::discard_current_exception();
            }
            return nullptr;
        }
    }

    void destroy(Resources* resources, Failure* checkedFailure) noexcept {
        std::unique_ptr<Resources, decltype(&defer_destroy)> retained(resources, &defer_destroy);
        try {
            if (!resources) {
                return;
            }
            if (checkedFailure) {
                // Render-time release runs on the admitted owner context.
                Failure cleanup;
                if (!drain_deferred_resources(resources->ownerContextKey, resources->contextEpoch, cleanup) ||
                    !drain_for_context_retire(*resources, cleanup)) {
                    retain_first_failure(*checkedFailure, std::move(cleanup));
                    return;
                }
                delete retained.release();
                return;
            }

            if (resources->contextInvalidatedByProvenLoss) {
                Failure ignored;
                if (drain_invalidated_host_allocations(*resources, ignored)) {
                    delete retained.release();
                }
                return;
            }

            const auto ownerKey = resources->ownerContextKey;
            const auto ownerEpoch = resources->contextEpoch;
            reap_deferred_destroy_queue("destroy_pre", ownerKey, ownerEpoch);

            const int ownerDeviceId = resources->deviceId;
            void* ownerContextOpaque = resources->ownerContextKey.contextOpaque;
            int currentDeviceId = -1;
            std::string currentDeviceError;
            const bool currentDeviceValid = query_current_cuda_device(currentDeviceId, currentDeviceError);
            void* currentContextOpaque = nullptr;
            std::string currentContextError;
            const bool currentContextValid = query_current_cuda_context(currentContextOpaque, currentContextError);

            TeardownFacts facts{.ownerMatch = owner_matches_current(
                                    ownerDeviceId,
                                    ownerContextOpaque,
                                    currentDeviceId,
                                    currentDeviceValid,
                                    currentContextOpaque,
                                    currentContextValid)};

            const int restoreDeviceId = currentDeviceId;
            bool restoreDevice = false;

            if (!facts.ownerMatch.matches() && ownerDeviceId >= 0 &&
                (!currentDeviceValid || currentDeviceId != ownerDeviceId)) {
                facts.switchAttempted = true;
                const cudaError_t setErr = cudaSetDevice(ownerDeviceId);
                if (setErr == cudaSuccess) {
                    facts.switchSucceeded = true;
                    restoreDevice = currentDeviceValid && currentDeviceId != ownerDeviceId;

                    int switchedDeviceId = -1;
                    std::string switchedDeviceError;
                    const bool switchedDeviceValid = query_current_cuda_device(switchedDeviceId, switchedDeviceError);

                    void* switchedContextOpaque = nullptr;
                    std::string switchedContextError;
                    const bool switchedContextValid =
                        query_current_cuda_context(switchedContextOpaque, switchedContextError);

                    facts.ownerMatch = owner_matches_current(
                        ownerDeviceId,
                        ownerContextOpaque,
                        switchedDeviceId,
                        switchedDeviceValid,
                        switchedContextOpaque,
                        switchedContextValid);

                    if (switchedDeviceValid) {
                        currentDeviceId = switchedDeviceId;
                    }
                    if (switchedContextValid) {
                        currentContextOpaque = switchedContextOpaque;
                    }
                    if (!switchedDeviceError.empty()) {
                        currentDeviceError = switchedDeviceError;
                    }
                    if (!switchedContextError.empty()) {
                        currentContextError = switchedContextError;
                    }
                } else {
                    currentContextError = std::string("cudaSetDevice failed: ") + (cudaGetErrorString(setErr) ? cudaGetErrorString(setErr) : "(unknown)");
                }
            }

            if (facts.ownerMatch.matches()) {
                std::size_t deferredQueueDepth = 0;
                {
                    const DeferredDestroyLock lock;
                    deferredQueueDepth = deferred_destroy_queue().size();
                }
                std::string detail;
                if (!currentDeviceError.empty()) {
                    detail = currentDeviceError;
                }
                if (!currentContextError.empty()) {
                    if (!detail.empty()) {
                        detail += "; ";
                    }
                    detail += currentContextError;
                }
                trace_teardown_event(
                    "destroy",
                    "direct_free",
                    ownerDeviceId,
                    ownerContextOpaque,
                    currentDeviceId,
                    currentContextOpaque,
                    facts,
                    deferredQueueDepth,
                    detail);
                Failure drainError;
                if (!drain_for_context_retire(*resources, drainError)) {
                    if (restoreDevice && restoreDeviceId >= 0 &&
                        restoreDeviceId != ownerDeviceId) {
                        (void)cudaSetDevice(restoreDeviceId);
                    }
                    return;
                }
                delete retained.release();

                if (restoreDevice && restoreDeviceId >= 0 && restoreDeviceId != ownerDeviceId) {
                    (void)cudaSetDevice(restoreDeviceId);
                }
                reap_deferred_destroy_queue("destroy_post", ownerKey, ownerEpoch);
                return;
            }

            if (restoreDevice && restoreDeviceId >= 0 && restoreDeviceId != ownerDeviceId) {
                (void)cudaSetDevice(restoreDeviceId);
            }

            std::size_t deferredQueueDepth = 0;
            {
                const DeferredDestroyLock lock;
                deferred_destroy_queue().push(retained.release());
                deferredQueueDepth = deferred_destroy_queue().size();
            }

            std::string detail;
            if (!currentDeviceError.empty()) {
                detail = currentDeviceError;
            }
            if (!currentContextError.empty()) {
                if (!detail.empty()) {
                    detail += "; ";
                }
                detail += currentContextError;
            }
            trace_teardown_event(
                "destroy",
                "deferred_enqueue",
                ownerDeviceId,
                ownerContextOpaque,
                currentDeviceId,
                currentContextOpaque,
                facts,
                deferredQueueDepth,
                detail);
        } catch (...) {
            JuicerLogging::discard_current_exception();
            if (checkedFailure) {
                Failure cleanup;
                set_failure(cleanup, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "checked CUDA resource release failed");
                retain_first_failure(*checkedFailure, std::move(cleanup));
            }
        }
    }

    bool reap_retired_allocations(Resources& resources, std::size_t& reclaimedBytes, Failure& outError) {
        return reap_transition_allocations(resources, reclaimedBytes, outError, nullptr);
    }

    bool reap_transition_allocations(Resources& resources, std::size_t& reclaimedBytes, Failure& outError, HalationCarrierHandoff* handoff) {
#if defined(JUICER_TEST_SEAMS)
        JuicerTest::observe_dir_reclaim();
#endif
        Failure failure{{FJ_STATUS_SUCCESS, FJ_API_NONE, 0}, {}};
        if (!reap_gaussian_allocations(resources, reclaimedBytes, outError)) {
            retain_first_failure(failure, std::move(outError));
        }
        if (!reap_scratch_queue(resources, handoff, reclaimedBytes, outError)) {
            retain_first_failure(failure, std::move(outError));
        }
        outError = std::move(failure);
        return outError.status.category == FJ_STATUS_SUCCESS;
    }

    FrameUseEventResult record_frame_use_event(
        Resources& resources,
        void* cudaStreamOpaque,
        const char* label,
        Failure& outError,
        const Resources::GaussianFrameUses* gaussianUses) noexcept {
        outError = {{FJ_STATUS_SUCCESS, FJ_API_NONE, 0}, {}};
        FrameUseEventResult result;
        Failure recording;
        try {
            const std::lock_guard<std::mutex> lock(resources.m);
            if (!validate_resource_owner_locked(resources, recording)) {
                retain_first_failure(outError, std::move(recording));
                return result;
            }
            reap_retire_queue_locked(resources, outError);
            reap_frame_use_events_locked(resources, outError);
            result.retirementFailed = outError.status.category != FJ_STATUS_SUCCESS;

            // The producer still needs a fence when an older event fails.
            // An unrecorded entry stays owned if disposal fails or unwinds.
            auto& entry = resources.pendingFrameUseEvents.emplace_back();
            if (acquire_retire_event_locked(resources, entry.event, recording)) {
                auto* const stream = reinterpret_cast<cudaStream_t>(cudaStreamOpaque);
#if defined(JUICER_TEST_SEAMS)
                JuicerTest::before_frame_record(resources, stream, entry.event.get());
#endif
                const auto status = ResourceOperations::record_event(entry.event.get(), stream);
                if (status == cudaSuccess) {
                    entry.stream = stream;
                    entry.uploadedTables = std::exchange(resources.tableUploadPending, false);
                    entry.recorded = true;
                    if (gaussianUses) {
                        entry.gaussianUses = *gaussianUses;
#if defined(JUICER_TEST_SEAMS)
                        JuicerTest::observe_gaussian_frame_use(resources);
#endif
                    }
                    result.recorded = true;
                    return result;
                }
                std::array<char, 320> diagnostic{};
                std::snprintf(diagnostic.data(), diagnostic.size(), "cudaEventRecord(%s) failed owner=%p context=%p epoch=%llu stream=%p event=%p", label ? label : "frame use", static_cast<void*>(&resources), resources.ownerContextKey.contextOpaque, static_cast<unsigned long long>(resources.contextEpoch), static_cast<void*>(stream), static_cast<void*>(entry.event.get()));
                set_failure(recording, runtime_failure_status(status), diagnostic.data());
            }
            const auto destroyResult = entry.event.destroy();
            if (destroyResult == cudaSuccess) {
                resources.pendingFrameUseEvents.pop_back();
            }
            record_cleanup_context_loss(recording, runtime_failure_status(destroyResult));
        } catch (const std::bad_alloc&) {
            set_failure(recording, {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0}, "frame use event retention failed");
        } catch (...) {
            set_failure(recording, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "frame use event submission failed");
        }
        retain_first_failure(outError, std::move(recording));
        return result;
    }

    void quarantine_unfenced_frame_use(Resources& resources) noexcept {
        try {
            const std::lock_guard<std::mutex> lock(resources.m);
            resources.invalidate_tables();
            resources.completionFailed = true;
            resources.frameUseFenceQuarantined = true;
        } catch (...) {
            JuicerLogging::discard_current_exception();
        }
    }

    std::string scan_error_diagnostic(int status, const ScanErrorReadbackIdentity& producing) {
        const auto producingRoute = static_cast<Spektrafilm::ScanRoute>(producing.scanRoute);
        if ((status & (1 << 8)) != 0) {
            const int channels = (status >> 9) & 0x7;
            return "earlier CUDA DIR submission failed component=dir route=" +
                   std::string(Spektrafilm::scan_route_key(producingRoute)) +
                   " profile=" + producing.profileKey +
                   " polarity=" + std::to_string(producing.capturePolarity) +
                   " recipe_hash=" + std::to_string(producing.dirRecipeHash) +
                   " descriptor_hash=" +
                   std::to_string(producing.dirDescriptorHash) +
                   " submission_id=" + std::to_string(producing.submissionId) +
                   " context_epoch=" +
                   std::to_string(producing.contextEpoch) +
                   " channel_mask=" + std::to_string(channels) +
                   " requirement=finite_defined_receiver_arithmetic";
        } else {
            const bool paper = Spektrafilm::scan_route_is_print(producingRoute);
            return "earlier CUDA scan produced non-finite RGB route=" +
                   std::string(Spektrafilm::scan_route_key(producingRoute)) +
                   (paper ? " medium=paper profile=" : " medium=film profile=") +
                   (paper ? producing.paperProfileKey : producing.profileKey) +
                   " profile_asset_version=" + std::to_string(producing.scannedProfileAssetVersion) +
                   " submission_id=" + std::to_string(producing.submissionId) +
                   " frame_token=" + std::to_string(producing.frameToken) +
                   " scanner_hash=" + std::to_string(producing.scannerHash) +
                   " context_epoch=" + std::to_string(producing.contextEpoch);
        }
    }

    static bool free_scan_error_buffers(Resources& resources, Failure& outError) noexcept {
        for (auto& entry : resources.pendingScanErrorReadbacks) {
            if (const auto status = cudaEventSynchronize(entry.event); status != cudaSuccess) {
                outError = completion_failure(resources, status, "scan error buffer completion wait failed", entry.stream, entry.event);
                return false;
            }
            if (entry.hasReadback && *entry.host != 0) {
                entry.hasReadback = false;
                try {
                    set_failure(outError, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, scan_error_diagnostic(*entry.host, entry.identity));
                } catch (...) {
                    set_failure(outError, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "earlier CUDA scan failed during drain");
                }
                return false;
            }
        }
        resources.pendingScanErrorReadbacks.clear();
        for (auto& slot : resources.scanErrorBuffers) {
            if (const auto status = slot.event.destroy(); status != cudaSuccess) {
                set_failure(outError, runtime_failure_status(status), "scan error completion event destruction failed");
                return false;
            }
            if (const auto status = slot.host.free_after_completion(); status != cudaSuccess) {
                set_failure(outError, runtime_failure_status(status), "scan error pinned buffer free failed");
                return false;
            }
            if (!free_owned_device(resources, slot.device, outError)) {
                return false;
            }
            slot.device = nullptr;
        }
        resources.scanErrorBuffers.clear();
        return true;
    }

    static bool allocate_scan_error_slot(Resources& resources, std::unique_lock<std::mutex>& lock, Failure& outError) {
        // The frame holds the owner and NativeCall serializes pool and retire queue producers.
        auto& buffers = resources.scanErrorBuffers;
        const auto context = resources.ownerContextKey;
        const auto epoch = resources.contextEpoch;
        const auto previousSize = buffers.size();
        const auto* previousStorage = buffers.data();
        void* device = nullptr;
        int* pinned = nullptr;
        lock.unlock();
        const bool allocated = allocate_owned_device(resources, &device, sizeof(int), "frame scan error flag", outError);
        const auto pinnedStatus = allocated ? ResourceOperations::allocate_scan_error_host(&pinned) : cudaSuccess;
        lock.lock();

        if (!allocated) {
            return false;
        }
        if (pinnedStatus != cudaSuccess || !pinned) {
            set_failure(outError, runtime_failure_status(pinnedStatus), "allocate pinned scan error buffer failed");
        } else if (resources.ownerContextKey == context && resources.contextEpoch == epoch &&
                   !resources.contextInvalidatedByProvenLoss && !resources.frameUseFenceQuarantined &&
                   buffers.size() == previousSize && buffers.data() == previousStorage &&
                   (previousSize < 2 || std::ranges::all_of(buffers, &Resources::ScanErrorBufferSlot::leased))) {
            buffers.push_back({PinnedBuffer(pinned), {}, static_cast<int*>(device), false});
            return true;
        } else {
            set_failure(outError, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "scan error buffer inventory changed");
        }

        // The candidate was never leased or submitted. Failed frees stay with this owner.
        PinnedBuffer pendingHost(pinned);
        lock.unlock();
        free_owned_device_noexcept(resources, device, &outError);
        const auto hostFreeStatus = pendingHost.free_after_completion();
        lock.lock();
        if (hostFreeStatus != cudaSuccess) {
            record_cleanup_context_loss(outError, runtime_failure_status(hostFreeStatus));
            auto& entry = resources.retireQueue.emplace_back();
            entry.kind = Resources::RetireKind::HostPinnedFree;
            std::destroy_at(&entry.pinnedBuffer);
            std::construct_at(&entry.pinnedBuffer, std::move(pendingHost));
            entry.bytes = sizeof(int);
            resources.retireBytes += entry.bytes;
        }
        return false;
    }

    bool acquire_scan_error_buffer(Resources& resources, ScanErrorBuffer& outBuffer, Failure& outError) {
        outError = {};
        std::unique_lock<std::mutex> lock(resources.m);
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }

        auto& buffers = resources.scanErrorBuffers;
        // Prepare two independent leases at first use, before either can be pending.
        if (buffers.size() < 2 || std::ranges::all_of(buffers, &Resources::ScanErrorBufferSlot::leased)) {
            const auto capacity = std::max(std::size_t{2}, buffers.size() + 1);
            if (sizeof(int) > std::numeric_limits<std::size_t>::max() - resources.retireBytes) {
                set_failure(outError, {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0}, "scan error pinned rollback byte accounting overflow");
                return false;
            }
            try {
                buffers.reserve(capacity);
                resources.pendingScanErrorReadbacks.reserve(capacity);
                resources.retireQueue.reserve(resources.retireQueue.size() + 1);
            } catch (...) {
                set_failure(outError, {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0}, "reserve scan error buffers failed");
                return false;
            }
            while (buffers.size() < capacity) {
                if (!allocate_scan_error_slot(resources, lock, outError)) {
                    return false;
                }
            }
        }
        const auto available = std::ranges::find(buffers, false, &Resources::ScanErrorBufferSlot::leased);
        if (const auto status = available->event.destroy(); status != cudaSuccess) {
            set_failure(outError, runtime_failure_status(status), "retry scan error completion event destruction failed");
            return false;
        }
        cudaEvent_t event = nullptr;
        const auto status = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
        // Successful destruction above established an empty exclusive slot.
        std::destroy_at(&available->event);
        std::construct_at(&available->event, event);
        if (status != cudaSuccess || !event) {
            set_failure(outError, runtime_failure_status(status), "allocate scan error event failed");
            return false;
        }
        available->leased = true;
        outBuffer = {available->device, static_cast<int*>(available->host.get()), event};
        return true;
    }

    static bool release_scan_error_buffer_locked(Resources& resources, int* host, bool pendingReadback, Failure& outError) {
        auto& buffers = resources.scanErrorBuffers;
        const auto buffer = std::ranges::find(buffers, host, [](const auto& slot) {
            return static_cast<int*>(slot.host.get());
        });
        if (!host || buffer == buffers.end() || !buffer->leased) {
            set_failure(outError, outError.status, "scan error buffer lease missing");
            return false;
        }
        const auto status = buffer->event.destroy();
        buffer->leased = pendingReadback && status != cudaSuccess;
        if (status != cudaSuccess) {
            set_failure(outError, runtime_failure_status(status), "scan error completion event destruction failed");
            return false;
        }
        return true;
    }

    bool release_scan_error_buffer(Resources& resources, int* host, Failure& outError) {
        outError = {};
        const std::lock_guard<std::mutex> lock(resources.m);
        return release_scan_error_buffer_locked(resources, host, false, outError);
    }


    bool retain_scan_error_readback(
        Resources& resources,
        const ScanErrorBuffer& buffer,
        ScanErrorReadbackIdentity& identity,
        bool hasReadback,
        void* stream,
        Failure& outError) {
        outError = {};
        if (!buffer.host || !buffer.event) {
            set_failure(outError, outError.status, "scan error readback staging missing");
            return false;
        }

        const std::lock_guard<std::mutex> lock(resources.m);
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }

        try {
            static_assert(std::is_nothrow_move_assignable_v<ScanErrorReadbackIdentity>);
            auto& entry = resources.pendingScanErrorReadbacks.emplace_back();
            entry.host = buffer.host;
            entry.event = buffer.event;
            entry.identity = std::move(identity);
            entry.hasReadback = hasReadback;
            entry.stream = stream;
        } catch (...) {
            set_failure(outError, {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0}, "scan error readback retention failed");
            return false;
        }

        return true;
    }

    bool poll_scan_error_readbacks(
        Resources& resources,
        ScanErrorReadbackResult& outResult,
        Failure& outError) {
        outResult = ScanErrorReadbackResult{};
        outError = {};

        const std::lock_guard<std::mutex> lock(resources.m);
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }

        std::vector<Resources::PendingScanErrorReadback>& pending =
            resources.pendingScanErrorReadbacks;
        for (std::size_t i = 0; i < pending.size();) {
            Resources::PendingScanErrorReadback& entry = pending[i];
            cudaEvent_t ev = entry.event;
            if (!entry.host || !ev) {
                outError.diagnostic = "scan error buffer completion is missing its lease or event";
                return false;
            }

            const cudaError_t pollErr = ResourceOperations::query_event(ev);
            if (pollErr == cudaSuccess) {
                if (!release_scan_error_buffer_locked(resources, entry.host, true, outError)) {
                    return false;
                }
                if (entry.hasReadback && *entry.host != 0) {
                    outResult.status = *entry.host;
                    outResult.identity = std::move(entry.identity);
                }
                pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(i));
                if (outResult.status != 0) {
                    return true;
                }
                continue;
            }
            if (pollErr == cudaErrorNotReady) {
                ++i;
                continue;
            }

            outError = completion_failure(resources, pollErr, "CUDA scan error event query failed", entry.stream, ev);
            return false;
        }
        return true;
    }


    bool retire_frame_scratch_allocation(
        Resources& resources,
        void* ptr,
        std::size_t bytes,
        TrackedDeviceBuffer& allocation,
        void* cudaStreamOpaque,
        ResourceManager::ScratchRequestExtent halationCarrier,
        Failure& outError) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        if (!ptr) {
            return true;
        }

        const std::lock_guard<std::mutex> lock(resources.m);
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }
        if (!retire_ptr_locked(
                resources,
                ptr,
                bytes,
                Resources::RetireKind::DeviceFree,
                cudaStreamOpaque,
                "frame allocation",
                outError,
                true,
                &allocation)) {
            return false;
        }
        resources.retireQueue.back().halationCarrier = halationCarrier;
        return true;
    }

    bool adopt_failed_frame_allocation_record(
        Resources& resources,
        TrackedDeviceAllocations::node_type& allocationRecord,
        bool completionCertain,
        Failure& outError) noexcept {
        try {
            outError = {};
#if defined(JUICER_TEST_SEAMS)
            if (JuicerTest::reject_frame_adoption()) {
                set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "injected frame allocation adoption failure");
                return false;
            }
#endif
            if (allocationRecord.empty() || !allocationRecord.key() ||
                !allocationRecord.mapped().active()) {
                outError.diagnostic = "invalid failed frame allocation record";
                return false;
            }
            const std::lock_guard<std::mutex> lock(
                resources.deviceAllocationRecordsMutex);
            auto& destination = completionCertain
                                    ? resources.deviceAllocationRecords
                                    : resources.contextLossOnlyDeviceAllocationRecords;
            auto insertion = destination.insert(std::move(allocationRecord));
            if (!insertion.inserted) {
                allocationRecord = std::move(insertion.node);
                outError.diagnostic = "failed frame allocation pointer collision";
                return false;
            }
            return true;
        } catch (...) {
            JuicerLogging::discard_current_exception();
            try {
                outError.diagnostic = "failed frame allocation adoption failed";
            } catch (...) {
                JuicerLogging::discard_current_exception();
            }
            return false;
        }
    }


} // namespace JuicerCuda
