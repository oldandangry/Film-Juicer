#include "Cuda/Diffusion/CufftBinding.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <mutex>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>

#include <cuda.h>
#include <cuda_runtime.h>

#include "Cuda/Diffusion/DiffusionInternals.h"
#include "Cuda/Film/DirValues.h"
#include "Cuda/JuicerCudaResourceOperations.h"
#include "Cuda/Resources/ResourceInternals.h"
#include "Cuda/ResourceManager/JuicerCudaResourceCore.h"
#include "Cuda/ResourceManager/JuicerCudaResourceManager.h"
#include "juicer_host_preparation.h"
#include "allocation_fault.h"
#include "../ffi/failure_points.h"
#include "Cuda/JuicerCudaExecutor.h"

namespace {
    cudaError_t freeFault = cudaSuccess;
    unsigned freeAttempts = 0;
    void* failBuffer = nullptr;
    unsigned bufferFailures = 0;
    unsigned hostFrees = 0;
    void* lastFreedHost = nullptr;
    unsigned eventDestroys = 0;
    unsigned planFailures = 0;
    bool failHost = false;
    bool failEventDestroy = false;
    bool failPlanDestroy = false;
    cudaEvent_t pendingQuery = nullptr;
    cudaError_t recordFault = cudaSuccess;
    unsigned recordsBeforeFault = 0;
    thread_local void (*onRecordedEvent)(cudaEvent_t) = nullptr;
    cudaError_t waitFault = cudaSuccess;
    cudaStream_t failWaitStream = nullptr;
    cudaError_t contextWaitFault = cudaSuccess;
    void* contextLossBuffer = nullptr;
    cufftResult transformFault = CUFFT_SUCCESS;

    struct GaussianUploadProbe {
        std::array<void*, 2> candidates{};
        std::size_t copies = 0;
        std::size_t completions = 0;
        std::size_t frees = 0;
        cudaError_t copyFault = cudaSuccess;
        cudaError_t completionFault = cudaSuccess;
        void (*beforeCompletion)(void*) = nullptr;
        void* completionUser = nullptr;
        cudaHostFn_t hold = nullptr;
        void* holdUser = nullptr;
    };

    thread_local GaussianUploadProbe* gaussianProbe = nullptr;

    struct ObserveGaussianUpload {
        explicit ObserveGaussianUpload(GaussianUploadProbe& probe) {
            gaussianProbe = &probe;
        }
        ObserveGaussianUpload(const ObserveGaussianUpload&) = delete;
        ObserveGaussianUpload& operator=(const ObserveGaussianUpload&) = delete;
        ~ObserveGaussianUpload() {
            gaussianProbe = nullptr;
        }
    };

    void require(bool condition, const char* message) {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

#if defined(_WIN32)
    class ScopedCufft final {
    public:
        ScopedCufft() {
            JuicerCuda::Failure failure;
            if (!_binding.bind(failure)) {
                throw std::runtime_error(failure.diagnostic);
            }
            JuicerCuda::publish_cufft_api(&_binding.api());
        }
        ~ScopedCufft() {
            JuicerCuda::publish_cufft_api(nullptr);
        }
        ScopedCufft(const ScopedCufft&) = delete;
        ScopedCufft& operator=(const ScopedCufft&) = delete;

    private:
        JuicerCuda::CufftBinding _binding;
    };
#endif

    void check_failure_containment() {
        using namespace JuicerCuda;
        require(cudaSetDevice(0) == cudaSuccess && cudaFree(nullptr) == cudaSuccess, "initialize containment context");
        CUcontext context = nullptr;
        require(cuCtxGetCurrent(&context) == CUDA_SUCCESS && context, "get containment context");
        const ResourceManager::DeviceContextKey key{0, context};
        std::string diagnostic;
        auto ledger = DeviceAllocationLedger::create({0, 65536}, diagnostic);
        require(ledger && ledger->bind_or_validate_cap(65536, diagnostic), "bind containment ledger");
        Failure failure;

        DeviceByteReservation rejected;
        JuicerTest::fail_allocations(2);
        const bool reserved = ledger->reserve({key, 1, 64}, rejected, failure);
        const auto reserveFaults = JuicerTest::allocation_fault_count();
        require(!reserved && reserveFaults == 2 && failure.status.category == FJ_STATUS_ALLOCATION_FAILURE &&
                    ledger->snapshot().chargedBytes == 0 && !rejected.active(),
                "reserve and diagnostic allocation failures were not contained");
        std::puts("PASS D4 reserve: two allocation failures, false, no charge");

        for (const bool committed : {false, true}) {
            {
                DeviceByteReservation abandoned;
                require(ledger->reserve({key, 1, 64}, abandoned, failure), "reserve rollback witness");
                if (committed) {
                    require(abandoned.commit(64, diagnostic), "commit rollback witness");
                }
                JuicerTest::failureHook = [](JuicerTest::FailurePoint point, Failure*) {
                    if (point == JuicerTest::FailurePoint::LedgerRollback) {
                        throw std::bad_alloc{};
                    }
                    return false;
                };
            }
            JuicerTest::failureHook = {};
            require(ledger->snapshot().chargedBytes == 64 && ledger->snapshot().recordCount == 1, "rollback failure lost the retained charge");
            JuicerTest::failureHook = [](JuicerTest::FailurePoint point, Failure*) {
                if (point == JuicerTest::FailurePoint::LedgerLossRelease) {
                    JuicerTest::fail_allocations(2);
                    return true;
                }
                return false;
            };
            std::uint64_t released = 99;
            const bool lost = ledger->release_context_after_proven_loss(key, 1, released, diagnostic);
            const auto releaseFaults = JuicerTest::allocation_fault_count();
            JuicerTest::failureHook = {};
            require(!lost && releaseFaults == 2 && released == 0 && diagnostic.empty() && ledger->snapshot().chargedBytes == 64,
                    "proven-loss diagnostic failures were not contained");
            require(ledger->release_context_after_proven_loss(key, 1, released, diagnostic) && released == 64 && ledger->snapshot().chargedBytes == 0,
                    "retained rollback charge could not retire");
        }
        std::puts("PASS D4 destructor rollback: reserved and committed charges quarantined, later retired");
        std::puts("PASS D4 proven-loss release: two diagnostic failures, false, retained charge");

        void* first = nullptr;
        void* second = nullptr;
        require(cudaMalloc(&first, 64) == cudaSuccess && cudaMalloc(&second, 64) == cudaSuccess, "allocate move buffers");
        DeviceByteReservation firstCharge, secondCharge;
        require(ledger->reserve({key, 1, 64}, firstCharge, failure) && ledger->reserve({key, 1, 64}, secondCharge, failure), "reserve move buffers");
        require(firstCharge.commit(64, diagnostic) && secondCharge.commit(64, diagnostic), "commit move buffers");
        TrackedDeviceBuffer target(first, std::move(firstCharge)), source(second, std::move(secondCharge));
        require(!target.take(source, failure) && failure.status.category == FJ_STATUS_INTERNAL_FAILURE, "live device transfer was accepted");
        require(target.get() == first && source.get() == second && ledger->snapshot().chargedBytes == 128, "device move changed live ownership");
        require(target.free_after_completion(failure) && target.take(source, failure) && target.get() == second && !source.get() &&
                    target.free_after_completion(failure) && ledger->snapshot().chargedBytes == 0,
                "retry device transfer and release move buffers");
        std::puts("PASS D4 TrackedDeviceBuffer move: typed rejection, both handles and charges survive");

        cudaEvent_t firstEvent = nullptr, secondEvent = nullptr;
        require(cudaEventCreate(&firstEvent) == cudaSuccess && cudaEventCreate(&secondEvent) == cudaSuccess, "create move events");
        RetiredEvent eventTarget(firstEvent), eventSource(secondEvent);
        require(!eventTarget.take(eventSource, failure) && failure.status.category == FJ_STATUS_INTERNAL_FAILURE, "live event transfer was accepted");
        require(eventTarget.get() == firstEvent && eventSource.get() == secondEvent, "event move changed live handles");
        require(eventTarget.destroy() == cudaSuccess && eventTarget.take(eventSource, failure) && !eventSource &&
                    eventTarget.get() == secondEvent && eventTarget.destroy() == cudaSuccess,
                "retry event transfer and destroy move events");
        std::puts("PASS D4 RetiredEvent move: typed rejection, both handles survive");

        require(cudaMallocHost(&first, 64) == cudaSuccess && cudaMallocHost(&second, 64) == cudaSuccess, "allocate move pinned buffers");
        PinnedBuffer pinnedTarget(first), pinnedSource(second);
        require(!pinnedTarget.take(pinnedSource, failure) && failure.status.category == FJ_STATUS_INTERNAL_FAILURE, "live pinned transfer was accepted");
        require(pinnedTarget.get() == first && pinnedSource.get() == second, "pinned move changed live handles");
        require(pinnedTarget.free_after_completion() == cudaSuccess && pinnedTarget.take(pinnedSource, failure) && !pinnedSource &&
                    pinnedTarget.get() == second && pinnedTarget.free_after_completion() == cudaSuccess,
                "retry pinned transfer and free move pinned buffers");
        std::puts("PASS D4 PinnedBuffer move: typed rejection, both handles survive");

        Diffusion::CufftPlan planTarget, planSource;
        require(planTarget.create() == CUFFT_SUCCESS && planSource.create() == CUFFT_SUCCESS, "create move plans");
        const auto targetHandle = planTarget.get(), sourceHandle = planSource.get();
        require(!planTarget.take(planSource, failure) && failure.status.category == FJ_STATUS_INTERNAL_FAILURE, "live plan transfer was accepted");
        require(planTarget.get() == targetHandle && planSource.get() == sourceHandle, "plan move changed live handles");
        std::puts("PASS D4 CufftPlan move: typed rejection, both handles survive");
        require(planTarget.create() == CUFFT_INVALID_PLAN && planTarget.get() == targetHandle, "live FFT create lost its handle");
        require(planTarget.destroy_after_completion() == CUFFT_SUCCESS && planTarget.take(planSource, failure) && planSource.get() == 0 &&
                    planTarget.get() == sourceHandle && planTarget.destroy_after_completion() == CUFFT_SUCCESS,
                "retry plan transfer and destroy move plans");
        std::puts("PASS D4 CufftPlan create: CUFFT_INVALID_PLAN, original handle survives");

        auto quarantineLedger = DeviceAllocationLedger::create({0, 65536}, diagnostic);
        require(quarantineLedger != nullptr, "create dedicated quarantine ledger");
        const std::weak_ptr<DeviceAllocationLedger> ownerLifetime(quarantineLedger);
        auto quarantineOwner = std::make_unique<Resources>(key, 1, std::move(quarantineLedger));
        auto* const invalidated = quarantineOwner.get();
        require(ownerLifetime.use_count() == 1, "quarantine ledger must be owned only by Resources");
        invalidated->contextInvalidatedByProvenLoss = true;
        require(cudaMallocHost(&first, 64) == cudaSuccess, "allocate quarantine pinned buffer");
        {
            auto& entry = invalidated->retireQueue.emplace_back();
            PinnedBuffer quarantined(first);
            require(entry.pinnedBuffer.take(quarantined, failure), "attach quarantine pinned buffer");
            entry.kind = Resources::RetireKind::EventOnly;
            entry.bytes = invalidated->retireBytes = 64;
        }
        const auto freesBeforeQuarantine = hostFrees;
        require(!drain_for_context_retire(*invalidated, failure) && failure.status.category == FJ_STATUS_INTERNAL_FAILURE,
                "unexpected retire kind was not quarantined");
        destroy(quarantineOwner.release());
        const auto checkQuarantine = [&] {
            // The dedicated ledger has no other strong owner. Check lifetime
            // before touching Resources, including if a regression deleted it.
            require(!ownerLifetime.expired(), "deferred quarantine owner was deleted");
            require(ownerLifetime.use_count() == 1, "quarantine lifetime witness gained another owner");
            require(!drain_deferred_resources(key, 1, failure) && failure.status.category == FJ_STATUS_INTERNAL_FAILURE &&
                        failure.status.api == FJ_API_NONE && failure.status.native_code == 0 &&
                        failure.diagnostic == "invalidated retire queue contains a non-host allocation",
                    "deferred queue no longer owns the malformed quarantine");
            require(!ownerLifetime.expired(), "quarantine owner was deleted during membership check");
            require(invalidated->contextEpoch == 1 && invalidated->ownerContextKey == key &&
                        invalidated->retireQueue.size() == 1 && invalidated->retireBytes == 64,
                    "quarantine owner identity or charge changed");
            const auto& entry = invalidated->retireQueue.front();
            require(entry.kind == Resources::RetireKind::EventOnly && entry.pinnedBuffer.get() == first &&
                        entry.bytes == 64 && hostFrees == freesBeforeQuarantine,
                    "quarantine pointer, tag or charge changed, or it was freed prematurely");
        };
        checkQuarantine();
        for (unsigned retry = 0; retry < 2; ++retry) {
            invalidated->retireQueue.front().requiresContextDrain = true;
            invalidate_deferred_resources_after_proven_context_loss(key, 2);
            checkQuarantine();
            require(invalidated->retireQueue.front().requiresContextDrain, "successor epoch processed the quarantine");
            invalidate_deferred_resources_after_proven_context_loss(key, 1);
            checkQuarantine();
            require(!invalidated->retireQueue.front().requiresContextDrain, "matching epoch skipped quarantine invalidation");
        }
        invalidated->retireQueue.front().kind = Resources::RetireKind::HostPinnedFree;
        require(drain_for_context_retire(*invalidated, failure), "repaired quarantine drain failed");
        require(!ownerLifetime.expired(), "direct drain disposed its borrowed quarantine owner");
        require(invalidated->retireQueue.empty() && invalidated->retireBytes == 0 &&
                    hostFrees == freesBeforeQuarantine + 1 && lastFreedHost == first,
                "quarantine repair did not free once and clear the charge");
        invalidate_deferred_resources_after_proven_context_loss(key, 1);
        require(ownerLifetime.expired(), "final deferred disposal retained the quarantine owner");
        require(drain_deferred_resources(key, 1, failure) && hostFrees == freesBeforeQuarantine + 1, "quarantine owner disposal freed twice");
        std::puts("PASS D4 retire-queue kind: live deferred owner checked before reads; successor skips, matching processes twice; original pinned pointer and 64 bytes survive; repair frees once to zero; final owner expires");
        freeAttempts = hostFrees = eventDestroys = planFailures = 0;
        lastFreedHost = nullptr;
    }

    struct PendingWork {
        std::mutex mutex;
        std::condition_variable wake;
        bool released = false;
        std::atomic<bool> completed{false};
        std::promise<void> barrierEntered;
        std::atomic<bool> earlyFree{false};
        cudaStream_t stream = cudaStreamPerThread;

        static void CUDART_CB hold(void* data) {
            auto& work = *static_cast<PendingWork*>(data);
            std::unique_lock lock(work.mutex);
            (void)work.wake.wait_for(lock, std::chrono::seconds(10), [&] {
                return work.released;
            });
        }

        static void CUDART_CB complete(void* data) noexcept {
            static_cast<PendingWork*>(data)->completed.store(true);
        }

        PendingWork() = default;
        PendingWork(const PendingWork&) = delete;
        PendingWork& operator=(const PendingWork&) = delete;
        ~PendingWork() {
            release();
            (void)cudaStreamSynchronize(stream);
        }

        void release() {
            {
                const std::lock_guard lock(mutex);
                released = true;
            }
            wake.notify_all();
        }
    };

    PendingWork* pendingWork = nullptr;

    template <typename Drain>
    void check_cross_thread_drain(CUcontext context, PendingWork& work, const JuicerCuda::DeviceAllocationLedger& ledger, Drain drain) {
        const auto charged = ledger.snapshot().chargedBytes;
        pendingWork = &work;
        auto barrier = work.barrierEntered.get_future();
        auto retired = std::async(std::launch::async, [&] {
            return cuCtxSetCurrent(context) == CUDA_SUCCESS && drain();
        });
        const bool waitedForProducer = barrier.wait_for(std::chrono::seconds(2)) == std::future_status::ready &&
                                       retired.wait_for(std::chrono::milliseconds(50)) == std::future_status::timeout &&
                                       !work.completed.load();
        const bool heldCharge = ledger.snapshot().chargedBytes == charged;
        work.release();
        const bool success = retired.get();
        pendingWork = nullptr;
        require(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess, "finish per-thread producer stream");
        require(waitedForProducer && heldCharge && !work.earlyFree.load(),
                "retirement did not prove producer completion before freeing or uncharging");
        require(success && ledger.snapshot().recordCount == 0, "retirement after producer completion failed");
    }

    JuicerCuda::Resources* allocate(const JuicerCuda::ResourceManager::DeviceContextKey& key,
                                    const std::shared_ptr<JuicerCuda::DeviceAllocationLedger>& ledger) {
        auto resources = std::make_unique<JuicerCuda::Resources>(key, 1, ledger);
        JuicerCuda::Failure failure;
        JuicerCuda::DeviceByteReservation reservation;
        require(ledger->reserve({key, 1, 4096}, reservation, failure), "reserve 4 KiB");
        void* allocation = nullptr;
        require(cudaMalloc(&allocation, 4096) == cudaSuccess, "allocate 4 KiB");
        std::string diagnostic;
        require(reservation.commit(4096, diagnostic), "commit 4 KiB");
        resources->deviceAllocationRecords.try_emplace(allocation, allocation, std::move(reservation));
        return resources.release();
    }

    void check() {
        require(cuInit(0) == CUDA_SUCCESS, "initialize CUDA driver");
        CUdevice device{};
        require(cuDeviceGet(&device, 0) == CUDA_SUCCESS, "select device");
        std::array<CUcontext, 3> contexts{};
        for (auto& context : contexts) {
            require(cuCtxCreate(&context, nullptr, 0, device) == CUDA_SUCCESS, "create fixture context");
        }
        const JuicerCuda::ResourceManager::DeviceContextKey key{0, contexts[0]};
        const JuicerCuda::ResourceManager::DeviceContextKey unrelated{0, contexts[1]};
        std::string diagnostic;
        auto ledger = JuicerCuda::DeviceAllocationLedger::create({0, 65536}, diagnostic);
        require(ledger && ledger->bind_or_validate_cap(65536, diagnostic), "bind ledger cap");
        require(cuCtxSetCurrent(contexts[0]) == CUDA_SUCCESS, "make owner current");
        const std::array<JuicerCuda::Resources*, 2> resources{allocate(key, ledger), allocate(key, ledger)};
        require(cuCtxSetCurrent(contexts[1]) == CUDA_SUCCESS, "make unrelated owner current");
        auto* const other = allocate(unrelated, ledger);
        require(cuCtxSetCurrent(contexts[2]) == CUDA_SUCCESS, "make foreign context current");
        for (auto* resource : resources) {
            JuicerCuda::destroy(resource);
        }
        JuicerCuda::destroy(other);
        require(ledger->snapshot().chargedBytes == 12288 && ledger->snapshot().recordCount == 3, "deferred accounting before drain");
        JuicerCuda::Failure failure;
        require(!JuicerCuda::drain_deferred_resources(key, 1, failure), "foreign context drained the owning epoch");
        require(ledger->snapshot().recordCount == 3 && freeAttempts == 0, "foreign context discarded quarantined ownership");
        require(cuCtxSetCurrent(contexts[0]) == CUDA_SUCCESS, "restore exact owner");
        require(JuicerCuda::drain_deferred_resources(key, 2, failure), "empty successor epoch drain failed");
        require(ledger->snapshot().recordCount == 3 && freeAttempts == 0, "successor epoch drained older ownership");
        freeFault = cudaErrorContextIsDestroyed;
        require(JuicerCuda::create(key, 1, ledger, failure) == nullptr &&
                    failure.status.category == FJ_STATUS_CONTEXT_LOSS &&
                    failure.status.api == FJ_API_CUDA_RUNTIME &&
                    failure.status.native_code == cudaErrorContextIsDestroyed,
                "resource acquisition discarded a same-epoch deferred free loss");
        require(ledger->snapshot().recordCount == 3 && freeAttempts == 1, "acquisition dropped or retried a deferred owner after loss");
        // A runtime call fails after the exact-context batch has been detached.
        freeFault = cudaErrorInvalidValue;
        require(!JuicerCuda::drain_deferred_resources(key, 1, failure), "faulted drain succeeded");
        require(failure.status.category == FJ_STATUS_CUDA_FAILURE &&
                    failure.status.api == FJ_API_CUDA_RUNTIME &&
                    failure.status.native_code == cudaErrorInvalidValue,
                "drain lost the typed CUDA free failure");
        require(ledger->snapshot().chargedBytes == 12288 && ledger->snapshot().recordCount == 3,
                "failure discarded the batch or its ledger charges");
        require(freeAttempts == 2, "failed drain retried or freed a later entry");
        require(cuCtxSetCurrent(contexts[0]) == CUDA_SUCCESS, "restore owner after fault");
        require(JuicerCuda::drain_deferred_resources(key, 1, failure), "explicit drain after clearing fault");
        std::printf("after retry charged=%llu records=%llu attempts=%u\n",
                    static_cast<unsigned long long>(ledger->snapshot().chargedBytes),
                    static_cast<unsigned long long>(ledger->snapshot().recordCount),
                    freeAttempts);
        require(ledger->snapshot().chargedBytes == 4096 && ledger->snapshot().recordCount == 1, "failed or unprocessed owner lost, duplicated or unrelated owner freed");
        require(ledger->record_count_for_context(unrelated, 1) == 1, "unrelated exact-context entry changed");
        require(JuicerCuda::drain_deferred_resources(key, 1, failure), "empty drain failed");
        require(cuCtxSetCurrent(contexts[1]) == CUDA_SUCCESS, "restore unrelated owner");
        require(JuicerCuda::drain_deferred_resources(unrelated, 1, failure), "unrelated deferred drain");
        require(ledger->snapshot().chargedBytes == 0 && ledger->snapshot().recordCount == 0, "deferred ownership did not drain to zero");
        require(freeAttempts == 5u, "deferred entries duplicated or reprocessed");
        for (auto* context : contexts) {
            require(cuCtxDestroy(context) == CUDA_SUCCESS, "destroy fixture-owned context");
        }
    }
    void check_event_and_host_retirement() {
        using namespace JuicerCuda;
        CUcontext context = nullptr;
        require(cuCtxGetCurrent(&context) == CUDA_SUCCESS && context, "current event fixture context");
        const ResourceManager::DeviceContextKey key{0, context};
        std::string diagnostic;
        auto ledger = DeviceAllocationLedger::create({0, 65536}, diagnostic);
        require(ledger && ledger->bind_or_validate_cap(65536, diagnostic), "bind event fixture ledger");

        Failure failure;
        constexpr std::uint64_t epoch = 17;
        cudaStream_t stream = nullptr;
        require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "create resource stream");
        auto* resources = create(key, epoch, ledger, failure);
        require(resources != nullptr, "create event owner");

        recordFault = cudaErrorInvalidResourceHandle;
        failEventDestroy = true;
        require(!record_frame_use_event(*resources, stream, "fixture", failure).succeeded(), "failed record succeeded");
        require(failure.status.native_code == cudaErrorInvalidResourceHandle, "failed event cleanup replaced record status");
        require(resources->pendingFrameUseEvents.size() == 1 &&
                    resources->pendingFrameUseEvents.front().event &&
                    !resources->pendingFrameUseEvents.front().recorded,
                "unrecorded event escaped its owner");
        const auto beforeEventRetry = eventDestroys;
        require(!drain_for_context_retire(*resources, failure), "persistent event destroy failure drained");
        require(eventDestroys == beforeEventRetry && resources->pendingFrameUseEvents.front().event,
                "event handle disappeared while disposal failed");
        failEventDestroy = false;
        CUcontext foreign = nullptr;
        require(cuCtxCreate(&foreign, nullptr, 0, 0) == CUDA_SUCCESS, "create foreign event context");
        require(!record_frame_use_event(*resources, stream, "fixture", failure).succeeded(), "foreign context recorded a frame use event");
        require(eventDestroys == beforeEventRetry && resources->pendingFrameUseEvents.front().event,
                "foreign context attempted event disposal before owner validation");
        require(cuCtxDestroy(foreign) == CUDA_SUCCESS && cuCtxSetCurrent(context) == CUDA_SUCCESS, "restore event owner");
        require(drain_for_context_retire(*resources, failure), "event destruction retry failed");
        require(eventDestroys == beforeEventRetry + 1 && resources->pendingFrameUseEvents.empty(),
                "event destruction retry was not exactly once");

        ScanErrorBuffer scan{};
        require(acquire_scan_error_buffer(*resources, scan, failure), "acquire scan staging");
        failEventDestroy = true;
        require(!release_scan_error_buffer(*resources, scan.host, failure), "failed scan event destroy succeeded");
        require(resources->scanErrorBuffers.front().event.get() == scan.event,
                "failed scan event destroy dropped its handle");
        failEventDestroy = false;
        require(acquire_scan_error_buffer(*resources, scan, failure), "retry scan event disposal");

        void* highlight = nullptr;
        cudaEvent_t highlightEvent = nullptr;
        require(allocate_frame_status_staging(*resources, sizeof(int), highlight, highlightEvent, failure),
                "allocate highlight staging");
        require(cudaStreamSynchronize(stream) == cudaSuccess, "complete fixture work before synthetic loss");
        std::uint64_t released = 0;
        require(ledger->release_context_after_proven_loss(key, epoch, released, diagnostic) && released == 2 * sizeof(int),
                "invalidate only the two scan flag charges");
        invalidate_resources_after_proven_context_loss(*resources);

        failHost = true;
        const auto beforeHostRetry = hostFrees;
        const auto beforeDeviceRetry = freeAttempts;
        const auto beforeInvalidatedEvents = eventDestroys;
        require(!drain_for_context_retire(*resources, failure), "failed pinned frees drained");
        require(resources->retireQueue.size() == 1 && resources->retireBytes == sizeof(int) &&
                    resources->retireQueue.front().pinnedBuffer.get() == highlight &&
                    resources->scanErrorBuffers.front().host.get() == scan.host,
                "failed pinned frees discarded host handles or accounting");
        destroy(resources);
        auto* successor = create(key, epoch + 1, ledger, failure);
        require(successor != nullptr && ledger->record_count_for_context(key, epoch) == 0, "create successor epoch");
        require(hostFrees == beforeHostRetry && freeAttempts == beforeDeviceRetry && eventDestroys == beforeInvalidatedEvents,
                "new epoch disposed invalidated device resources or lost the host fault");

        failHost = false;
        require(drain_deferred_resources(key, epoch + 1, failure), "empty successor drain failed");
        require(hostFrees == beforeHostRetry, "successor drain consumed earlier epoch's host allocations");
        auto* trigger = create(key, epoch + 1, ledger, failure);
        require(trigger != nullptr && hostFrees == beforeHostRetry + 3 && freeAttempts == beforeDeviceRetry &&
                    eventDestroys == beforeInvalidatedEvents,
                "host retry was not isolated from invalidated device handles");
        destroy(trigger);
        destroy(successor);
        require(hostFrees == beforeHostRetry + 3, "host retry disposed a handle twice");
        require(cudaStreamDestroy(stream) == cudaSuccess, "destroy resource stream");
    }

    void check_frame_and_scratch_retirement(CUcontext context) {
        using namespace JuicerCuda;
        const ResourceManager::DeviceContextKey key{0, context};
        std::string diagnostic;
        auto ledger = DeviceAllocationLedger::create({0, 65536}, diagnostic);
        require(ledger && ledger->bind_or_validate_cap(65536, diagnostic), "bind frame fixture ledger");
        Failure failure;
        {
            Resources resources(key, 29, ledger);
            void* allocation = nullptr;
            require(allocate_owned_device(resources, &allocation, 4096, "fixture frame allocation", failure), "allocate tracked frame buffer");
            PendingWork work;
            require(cudaLaunchHostFunc(cudaStreamPerThread, PendingWork::hold, &work) == cudaSuccess, "gate per-thread frame use");
            require(cudaMemsetAsync(allocation, 0, 4096, cudaStreamPerThread) == cudaSuccess, "queue device use of tracked frame buffer");
            require(cudaLaunchHostFunc(cudaStreamPerThread, PendingWork::complete, &work) == cudaSuccess, "observe frame device work completion");
            recordFault = cudaErrorInvalidResourceHandle;
            require(!record_frame_use_event(resources, cudaStreamPerThread, "fixture frame", failure).succeeded(), "fault the frame fence");
            failWaitStream = cudaStreamPerThread;
            waitFault = cudaErrorInvalidValue;
            require(ResourceOperations::synchronize_stream(cudaStreamPerThread) == cudaErrorInvalidValue, "fault the immediate frame wait");
            quarantine_unfenced_frame_use(resources);
            waitFault = cudaSuccess;
            check_cross_thread_drain(context, work, *ledger, [&] {
                return drain_for_context_retire(resources, failure);
            });
        }
    }

    JuicerCuda::ResourceManager::ScratchRequestDescriptor dust_scratch_request(
        JuicerCuda::ResourceManager::ScratchRequestExtent render,
        bool film,
        JuicerCuda::ResourceManager::ScratchRequestExtent gate) {
        using namespace JuicerCuda::ResourceManager;
        ScratchRequestAttachments attachments{};
        attachments.needOptics = true;
        attachments.needFilmDustTransmittance = film;
        attachments.needGateTransmittance = gate.requestedWidth != 0;
        attachments.gateWidth = gate.requestedWidth;
        attachments.gateHeight = gate.requestedHeight;
        return make_scratch_request_descriptor(render, {}, attachments).value();
    }

    void check_tracked_allocation_oom(CUcontext context) {
        using namespace JuicerCuda;
        constexpr std::uint64_t epoch = 41;
        constexpr std::size_t refusedBytes = std::size_t{1} << 50;
        constexpr std::size_t retryBytes = 4096;
        std::string diagnostic;
        const auto ledger = DeviceAllocationLedger::create({0, refusedBytes + 1}, diagnostic);
        require(ledger && ledger->bind_or_validate_cap(refusedBytes + 1, diagnostic), "admit a request larger than CUDA can allocate");
        Resources resources({0, context}, epoch, ledger);
        Failure failure;
        void* pointer = nullptr;
        require(cudaPeekAtLastError() == cudaSuccess, "begin with a clear CUDA Runtime error slot");

        const auto checkRefusal = [&] {
            require(!allocate_owned_device(resources, &pointer, refusedBytes, "OOM regression", failure) && !pointer &&
                        failure.status.category == FJ_STATUS_ALLOCATION_FAILURE && failure.status.api == FJ_API_CUDA_RUNTIME &&
                        failure.status.native_code == cudaErrorMemoryAllocation &&
                        ledger->snapshot().chargedBytes == 0 && ledger->snapshot().recordCount == 0,
                    "preserve the typed device OOM and roll back its admitted reservation");
        };
        checkRefusal();
        require(cudaPeekAtLastError() == cudaSuccess, "consume the handled allocation OOM in the issuing Runtime slot");
        require(allocate_owned_device(resources, &pointer, retryBytes, "OOM recovery regression", failure) && pointer &&
                    ledger->record_count_for_context(resources.ownerContextKey, epoch) == 1 &&
                    ledger->snapshot().committedBytes == retryBytes && cudaPeekAtLastError() == cudaSuccess &&
                    free_owned_device(resources, pointer, failure) && ledger->snapshot().chargedBytes == 0,
                "the same exact-context owner can allocate and release after the refusal");
        pointer = nullptr;

        require(cudaMalloc(&pointer, refusedBytes) == cudaErrorMemoryAllocation && !pointer &&
                    cudaPeekAtLastError() == cudaErrorMemoryAllocation,
                "a real unhandled cudaMalloc OOM populates the Runtime slot");
        checkRefusal();
        require(cudaGetLastError() == cudaErrorMemoryAllocation, "preserve an OOM already present before the tracked call");
        std::puts("PASS tracked CUDA OOM: typed refusal, rollback, clean Runtime slot, and same-context recovery");
    }

    void check_halation_dir_scratch(CUcontext context) {
        using namespace JuicerCuda;
        using namespace JuicerCuda::ResourceManager;
        constexpr std::size_t planeBytes = std::size_t{16} * 16 * sizeof(float);
        constexpr std::uint64_t epoch = 32;
        const DeviceContextKey key{0, context};
        constexpr ActiveDirScratch::Layout layout{Spektrafilm::DirScratchTier::Tier1IChannels, {3, 3, 1, 0}};
        ScratchRequestAttachments attachments{};
        attachments.needSharedTmp = true;
        const auto request = make_scratch_request_descriptor({16, 16}, ActiveDirScratch::create(1, layout, layout).value(), attachments).value();
        const auto makeLedger = [](std::uint64_t cap) {
            std::string diagnostic;
            const auto ledger = DeviceAllocationLedger::create({0, cap}, diagnostic);
            require(ledger && ledger->bind_or_validate_cap(cap, diagnostic), "bind halation DIR fixture ledger");
            return ledger;
        };
        auto* const producer = cudaStreamPerThread;
        SubmissionTransaction transaction;
        transaction.active = true;
        transaction.leaseGeneration = 1;
        transaction.contextEpoch = epoch;
        transaction.snapshot.deviceContextKey = key;
        transaction.snapshot.contextEpoch = epoch;
        Failure failure;
        bool canRetry = false;
        {
            const auto ledger = makeLedger(planeBytes + 1);
            Resources resources(key, epoch, ledger);
            SpatialDirRawPair raw;
            require(acquire_retained_frame_scratch_lease(resources, transaction.leaseGeneration, producer, failure), "lease one-plane allocation budget");
            const auto freesBefore = freeAttempts;
            require(!command_prepare_spatial_dir_raw_pair(transaction, resources, request, producer, raw, canRetry, failure) &&
                        canRetry && allocation_capacity_exhausted(failure) && !raw.y && !raw.m &&
                        freeAttempts == freesBefore + 1 && ledger->snapshot().chargedBytes == 0,
                    "second raw allocation rolls back unpublished Y");
            require(release_retained_frame_scratch_lease(resources, transaction.leaseGeneration, failure), "release failed raw pair admission");
        }
        for (const auto fault : {cudaErrorInvalidValue, cudaErrorMemoryAllocation, cudaErrorContextIsDestroyed}) {
            const auto ledger = makeLedger(planeBytes + 1);
            Resources resources(key, epoch, ledger);
            SpatialDirRawPair raw;
            require(acquire_retained_frame_scratch_lease(resources, transaction.leaseGeneration, producer, failure), "lease rollback failure budget");
            freeFault = fault;
            const bool prepared = command_prepare_spatial_dir_raw_pair(transaction, resources, request, producer, raw, canRetry, failure);
            std::printf("Halation Y rollback: injected CUDA %d, received status %u/%u/%d, retiring %llu bytes (%s)\n",
                        static_cast<int>(fault),
                        failure.status.category,
                        failure.status.api,
                        failure.status.native_code,
                        static_cast<unsigned long long>(ledger->snapshot().retiringBytes),
                        failure.diagnostic.c_str());
            require(!prepared &&
                        !canRetry && !allocation_capacity_exhausted(failure) && failure.status.api == FJ_API_CUDA_RUNTIME && failure.status.native_code == fault &&
                        context_loss(failure) == (fault == cudaErrorContextIsDestroyed) &&
                        !raw.y && !raw.m && !resources.spatialDirScratch.rawCorrectionY &&
                        ledger->snapshot().retiringBytes == planeBytes,
                    "failed Y rollback preserves the cleanup result and leaves Y owned without publishing a pair");
            require(release_retained_frame_scratch_lease(resources, transaction.leaseGeneration, failure), "release the failed preparation lease");
            require(drain_for_context_retire(resources, failure) && ledger->snapshot().chargedBytes == 0,
                    "exact-context drain owns the unpublished allocation after rollback failure");
        }
        {
            const auto ledger = makeLedger(3 * planeBytes + 1);
            Resources resources(key, epoch, ledger);
            SpatialDirRawPair raw;
            require(acquire_retained_frame_scratch_lease(resources, transaction.leaseGeneration, producer, failure) &&
                        command_prepare_spatial_dir_raw_pair(transaction, resources, request, producer, raw, canRetry, failure),
                    "admit early raw pair without admitting the rest of DIR");
            const auto freesBefore = freeAttempts;
            require(!command_ensure_spatial_dir_scratch(transaction, resources, request, producer, raw, canRetry, failure) &&
                        canRetry && allocation_capacity_exhausted(failure) && ledger->snapshot().chargedBytes == 2 * planeBytes &&
                        freeAttempts == freesBefore + 1 &&
                        resources.spatialDirScratch.rawCorrectionY == raw.y && resources.spatialDirScratch.rawCorrectionM == raw.m,
                    "late admission rolls back only unpublished DIR planes");
            require(record_frame_use_event(resources, producer, "halation DIR failed admission", failure).succeeded() &&
                        release_retained_frame_scratch_lease(resources, transaction.leaseGeneration, failure) &&
                        drain_for_context_retire(resources, failure) && ledger->snapshot().chargedBytes == 0,
                    "abort-style release retires each borrowed plane exactly once");
        }
        const auto ledger = makeLedger(7 * planeBytes + 1);
        Resources resources(key, epoch, ledger);
        SpatialDirRawPair raw;
        require(acquire_retained_frame_scratch_lease(resources, transaction.leaseGeneration, producer, failure) &&
                    command_prepare_spatial_dir_raw_pair(transaction, resources, request, producer, raw, canRetry, failure) &&
                    raw.y && raw.m && raw.y != raw.m && ledger->snapshot().chargedBytes == 2 * planeBytes,
                "borrow separate packed planes under the current workspace lease");
        require(command_ensure_spatial_dir_scratch(transaction, resources, request, producer, raw, canRetry, failure) &&
                    resources.spatialDirScratch.rawCorrectionY == raw.y && resources.spatialDirScratch.rawCorrectionM == raw.m &&
                    resources.spatialDirScratch.rawCorrectionC && ledger->snapshot().chargedBytes == 7 * planeBytes,
                "complete DIR with the same Y/M allocations");
        cudaStream_t consumer = nullptr;
        require(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking) == cudaSuccess, "create next-frame stream");
        const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> consumerStream(consumer, cudaStreamDestroy);
        PendingWork work;
        require(cudaLaunchHostFunc(producer, PendingWork::hold, &work) == cudaSuccess &&
                    cudaMemsetAsync(raw.m, 0, planeBytes, producer) == cudaSuccess &&
                    record_frame_use_event(resources, producer, "halation DIR previous frame", failure).succeeded() &&
                    release_retained_frame_scratch_lease(resources, transaction.leaseGeneration, failure),
                "fence the previous producer while the borrowed plane is still in use");
        ++transaction.leaseGeneration;
        SpatialDirRawPair next;
        require(acquire_retained_frame_scratch_lease(resources, transaction.leaseGeneration, consumer, failure) &&
                    command_prepare_spatial_dir_raw_pair(transaction, resources, request, consumer, next, canRetry, failure) &&
                    next.y == raw.y && next.m == raw.m && cudaStreamQuery(consumer) == cudaErrorNotReady,
                "the next lease reuses both allocations and waits on the previous producer");
        PendingWork currentWork;
        currentWork.stream = consumer;
        require(cudaLaunchHostFunc(consumer, PendingWork::hold, &currentWork) == cudaSuccess &&
                    cudaMemsetAsync(next.m, 0, planeBytes, consumer) == cudaSuccess,
                "hold current producer work that writes M");
        for (const auto& higher : {
                 ActiveDirScratch::Layout{Spektrafilm::DirScratchTier::Tier2, {3, 3, 3, 3}},
                 ActiveDirScratch::Layout{Spektrafilm::DirScratchTier::Tier1IChannels, {3, 3, 2, 0}}}) {
            const auto higherRequest = make_scratch_request_descriptor({16, 16}, ActiveDirScratch::create(1, higher, higher).value(), attachments).value();
            require(!command_ensure_spatial_dir_scratch(transaction, resources, higherRequest, consumer, next, canRetry, failure) &&
                        canRetry && allocation_capacity_exhausted(failure) &&
                        resources.spatialDirScratch.rawCorrectionY == next.y && resources.spatialDirScratch.rawCorrectionM == next.m &&
                        ledger->snapshot().chargedBytes == 7 * planeBytes && cudaStreamQuery(consumer) == cudaErrorNotReady,
                    "clean capacity misses leave both borrowed planes with the pending halation producer");
        }
        constexpr ActiveDirScratch::Layout streamed{Spektrafilm::DirScratchTier::Tier1IChannels, {1, 3, 1, 0}};
        const auto streamedRequest = make_scratch_request_descriptor({16, 16}, ActiveDirScratch::create(1, streamed, streamed).value(), attachments).value();
        require(command_ensure_spatial_dir_scratch(transaction, resources, streamedRequest, consumer, next, canRetry, failure) &&
                    resources.spatialDirScratch.rawCorrectionY == next.y && !resources.spatialDirScratch.rawCorrectionM &&
                    ledger->snapshot().retiringBytes == planeBytes,
                "streamed DIR retains Y and retires its unused M behind halation");
        work.release();
        require(cudaStreamSynchronize(producer) == cudaSuccess, "drain the previous producer before checking M retirement");
        std::size_t reclaimed = 0;
        require(reap_retired_allocations(resources, reclaimed, failure) && reclaimed == 0 &&
                    ledger->snapshot().retiringBytes == planeBytes,
                "M remains charged while the current producer is still using it");
        currentWork.release();
        require(cudaMemsetAsync(next.y, 0, planeBytes, consumer) == cudaSuccess &&
                    record_frame_use_event(resources, consumer, "halation DIR next frame", failure).succeeded() &&
                    release_retained_frame_scratch_lease(resources, transaction.leaseGeneration, failure) &&
                    drain_for_context_retire(resources, failure) && ledger->snapshot().chargedBytes == 0,
                "drain both producers before releasing the workspace");
        std::puts("PASS halation DIR scratch: partial admission, pointer identity, cross-stream fence, and retirement");

        // A producer can be pending during abort. Keep the synthetic lease
        // small and release the producer before any synchronous drain.
        constexpr ActiveDirScratch::Layout full{Spektrafilm::DirScratchTier::Tier2, {3, 3, 3, 3}};
        attachments.needOptics = attachments.needBlurred = attachments.aliasScannerRgbFromSpatialDirFiltered = true;
        const auto dedicated = WorkspaceLayout::create({16, 16}, ActiveDirScratch::create(2, full, full).value(), attachments, Spektrafilm::LegacyGrainScratchShape::None).value();
        const auto combined = dedicated.with_dir_glare_blur().with_halation_carrier_dir_filtered();
        const auto& shared = combined.allocation();
        const auto sharedLedger = makeLedger(16 * planeBytes);
        Resources pool(key, epoch, sharedLedger);
        ++transaction.leaseGeneration;
        require(shared.dirFilteredStorage == DirFilteredStorage::HalationCarrier && !shared.needBlurred &&
                    shared.generation != dedicated.allocation().generation &&
                    acquire_retained_frame_scratch_lease(pool, transaction.leaseGeneration, producer, failure) &&
                    command_prepare_spatial_dir_raw_pair(transaction, pool, shared, producer, raw, canRetry, failure) &&
                    command_ensure_spatial_dir_scratch(transaction, pool, shared, producer, raw, canRetry, failure),
                "admit nine owned DIR planes with borrowed filtered backing");
        auto* const blur = pool.spatialDirScratch.filterTempC;
        const auto active = sharedLedger->snapshot();
        require(blur && !pool.spatialDirScratch.has_owned_filtered_plane() && active.committedBytes == 9 * planeBytes &&
                    active.retiringBytes + active.reservedBytes == 0,
                "combined backing charged borrowed storage");
        require(cudaMemsetAsync(blur, 0, planeBytes, producer) == cudaSuccess &&
                    cudaStreamSynchronize(producer) == cudaSuccess && cudaStreamQuery(consumer) == cudaSuccess,
                "start the successor with an idle stream and a cleared glare temporary");
        constexpr std::uint8_t sentinel = 0x5A;
        PendingWork pending;
        require(cudaLaunchHostFunc(producer, PendingWork::hold, &pending) == cudaSuccess &&
                    cudaMemsetAsync(blur, sentinel, planeBytes, producer) == cudaSuccess &&
                    record_frame_use_event(pool, producer, "pending glare blur", failure).succeeded() &&
                    release_retained_frame_scratch_lease(pool, transaction.leaseGeneration, failure),
                "record outstanding glare use");
        require(pool.pendingFrameUseEvents.size() == 1 && pool.pendingFrameUseEvents.front().recorded,
                "retain exactly the glare producer's completion event");
        auto* const producerDone = pool.pendingFrameUseEvents.front().event.get();
        require(cudaEventQuery(producerDone) == cudaErrorNotReady, "keep the glare producer gated during successor admission");
        ++transaction.leaseGeneration;
        require(acquire_retained_frame_scratch_lease(pool, transaction.leaseGeneration, consumer, failure),
                "admit successor while the glare producer is gated");
        // The idle consumer has only the lease acquisition's wait on the
        // single pending producer event. No successor work is queued yet.
        require(cudaEventQuery(producerDone) == cudaErrorNotReady && cudaStreamQuery(consumer) == cudaErrorNotReady,
                "the successor stream waits on the pending glare producer event");
        require(command_prepare_spatial_dir_raw_pair(transaction, pool, shared, consumer, next, canRetry, failure) &&
                    command_ensure_spatial_dir_scratch(transaction, pool, shared, consumer, next, canRetry, failure) &&
                    pool.spatialDirScratch.filterTempC == blur && sharedLedger->snapshot().chargedBytes == active.chargedBytes,
                "the combined layout retains its workspace and ledger charge on the successor");
        auto* const successorRead = pool.spatialDirScratch.rawCorrectionC;
        require(successorRead && cudaMemcpyAsync(successorRead, blur, sizeof(sentinel), cudaMemcpyDeviceToDevice, consumer) == cudaSuccess &&
                    cudaMemsetAsync(blur, 1, planeBytes, consumer) == cudaSuccess,
                "read the producer sentinel before the successor writes temp C");
        pending.release();
        std::uint8_t observed = 0;
        require(cudaStreamSynchronize(consumer) == cudaSuccess &&
                    cudaMemcpy(&observed, successorRead, sizeof(observed), cudaMemcpyDeviceToHost) == cudaSuccess && observed == sentinel,
                "successor observed the gated producer write");
        require(record_frame_use_event(pool, consumer, "successor DIR", failure).succeeded() &&
                    release_retained_frame_scratch_lease(pool, transaction.leaseGeneration, failure) &&
                    drain_for_context_retire(pool, failure) && sharedLedger->record_count_for_context(key, epoch) == 0 &&
                    sharedLedger->snapshot().chargedBytes == 0,
                "epoch drain releases all owned planes once");
        std::puts("PASS combined DIR backing: nine owners, pending glare successor, epoch drain");
    }


    void check_defect_transmittance(CUcontext context) {
        using namespace JuicerCuda;
        using namespace JuicerCuda::ResourceManager;
        constexpr std::uint64_t epoch = 30;
        constexpr std::uint64_t lease = 11;
        constexpr std::uint64_t cap = 4096;
        constexpr std::size_t baseBytes = sizeof(float) * 16 * 16 * 3;
        std::string diagnostic;
        const auto ledger = DeviceAllocationLedger::create({0, cap}, diagnostic);
        require(ledger && ledger->bind_or_validate_cap(cap, diagnostic), "bind dust fixture ledger");
        Resources resources({0, context}, epoch, ledger);
        Failure failure;
        auto* const stream = cudaStreamPerThread;
        bool canRetry = false;
        const auto prepare = [&](const ScratchRequestDescriptor& desired) {
            return ensure_optics_scratch(resources, desired, lease, stream, canRetry, failure);
        };
        const auto reap = [&] {
            require(cudaStreamSynchronize(stream) == cudaSuccess, "complete dust retirements");
            std::size_t reclaimed = 0;
            require(reap_retired_allocations(resources, reclaimed, failure), "reap dust retirements");
            return reclaimed;
        };
        require(acquire_retained_frame_scratch_lease(resources, lease, stream, failure), "acquire dust scratch lease");
        require(prepare(dust_scratch_request({16, 16}, false, {})), "allocate scanner base with no dust");
        const auto initialRequest = dust_scratch_request({8, 8}, true, {2, 2});
        require(prepare(initialRequest), "allocate film and gate transmittance");
        const auto initial = resources.defect_transmittance();
        const auto initialBytes = baseBytes + (64 + 4) * sizeof(float);
        require(initial.filmDust.pixels && initial.gate.pixels && initial.filmDust.pixels != initial.gate.pixels &&
                    initial.filmDust.capacityElements == 64 && initial.gate.capacityElements == 4 &&
                    initial.gateWidth == 2 && initial.gateHeight == 2 && ledger->snapshot().chargedBytes == initialBytes,
                "initial dust inventory and charge");
        require(prepare(initialRequest) && resources.defect_transmittance() == initial &&
                    ledger->snapshot().chargedBytes == initialBytes,
                "reuse both dust allocations");

        const auto beforeAllocationFault = freeAttempts;
        require(!prepare(dust_scratch_request({12, 10}, true, {12, 10})) &&
                    failure.status.category == FJ_STATUS_ALLOCATION_FAILURE &&
                    resources.defect_transmittance() == initial &&
                    ledger->snapshot().chargedBytes == initialBytes && ledger->snapshot().retiringBytes == 0 &&
                    freeAttempts == beforeAllocationFault + 1 && canRetry,
                "failed gate allocation rolls back only the unpublished film replacement");
        require(!ensure_optics_scratch(resources, initialRequest, lease + 1, stream, canRetry, failure) &&
                    resources.defect_transmittance() == initial,
                "reject stale scratch lease");
        CUcontext other = nullptr;
        require(cuCtxCreate(&other, nullptr, 0, 0) == CUDA_SUCCESS, "create a second context on the same device");
        const bool wrongContextRejected = !prepare(initialRequest);
        require(cuCtxDestroy(other) == CUDA_SUCCESS && cuCtxSetCurrent(context) == CUDA_SUCCESS, "restore dust fixture context");
        require(wrongContextRejected && resources.defect_transmittance() == initial &&
                    ledger->snapshot().chargedBytes == initialBytes,
                "reject same device with wrong context");

        const auto growBoth = dust_scratch_request({9, 8}, true, {3, 3});
        recordFault = cudaErrorInvalidResourceHandle;
        recordsBeforeFault = 1;
        failEventDestroy = true;
        const bool fenceRejected = !prepare(growBoth);
        failEventDestroy = false;
        require(fenceRejected && failure.status.native_code == cudaErrorInvalidResourceHandle &&
                    resources.defect_transmittance() == initial && ledger->snapshot().chargedBytes == initialBytes &&
                    ledger->snapshot().retiringBytes == 0,
                "failed gate fence rolls back both replacements and retains old charges");

        static Resources* recordingOwner = nullptr;
        recordingOwner = &resources;
        onRecordedEvent = [](cudaEvent_t) {
            const std::lock_guard lock(recordingOwner->m);
            ++recordingOwner->contextEpoch;
        };
        const auto beforeFenceRetry = eventDestroys;
        const bool staleEpochRejected = !prepare(growBoth);
        resources.contextEpoch = epoch;
        require(staleEpochRejected && eventDestroys == beforeFenceRetry + 4 &&
                    resources.defect_transmittance() == initial && ledger->snapshot().chargedBytes == initialBytes,
                "retry discards both failed fence handles and rejects epoch changed during preparation");
        onRecordedEvent = [](cudaEvent_t) {
            const std::lock_guard lock(recordingOwner->m);
            ++recordingOwner->retainedScratchLeaseGeneration;
        };
        const bool changedLeaseRejected = !prepare(growBoth);
        resources.retainedScratchLeaseGeneration = lease;
        recordingOwner = nullptr;
        require(changedLeaseRejected && resources.defect_transmittance() == initial &&
                    ledger->snapshot().chargedBytes == initialBytes,
                "reject lease changed before publication");

        require(prepare(dust_scratch_request({9, 8}, true, {2, 2})), "resize film while reusing gate");
        const auto filmGrown = resources.defect_transmittance();
        require(filmGrown.filmDust.pixels != initial.filmDust.pixels && filmGrown.filmDust.capacityElements == 72 &&
                    filmGrown.gate == initial.gate && reap() == 64 * sizeof(float),
                "independent film retirement");
        require(prepare(dust_scratch_request({9, 8}, true, {3, 3})), "resize gate while reusing film");
        const auto bothGrown = resources.defect_transmittance();
        require(bothGrown.filmDust == filmGrown.filmDust && bothGrown.gate.pixels != initial.gate.pixels &&
                    bothGrown.gate.capacityElements == 9 && bothGrown.gateWidth == 3 && bothGrown.gateHeight == 3 &&
                    reap() == 4 * sizeof(float),
                "independent gate retirement");
        require(prepare(dust_scratch_request({9, 8}, true, {2, 3})), "shrink gate extent within capacity");
        const auto smallerGate = resources.defect_transmittance();
        require(smallerGate.gate == bothGrown.gate && smallerGate.gateWidth == 2 && smallerGate.gateHeight == 3,
                "gate dimensions update on reuse");
        require(prepare(dust_scratch_request({9, 8}, false, {2, 3})) &&
                    !resources.defect_transmittance().filmDust.pixels && resources.defect_transmittance().gate == smallerGate.gate &&
                    reap() == 72 * sizeof(float),
                "disable film while keeping gate");
        require(prepare(dust_scratch_request({9, 8}, true, {})) &&
                    resources.defect_transmittance().filmDust.capacityElements == 72 &&
                    resources.defect_transmittance().gate == Resources::DefectTransmittanceView::Plane{} &&
                    resources.defect_transmittance().gateWidth == 0 && resources.defect_transmittance().gateHeight == 0 &&
                    reap() == 9 * sizeof(float),
                "disable gate while retaining film");
        require(prepare(growBoth), "restore both dust allocations");
        const auto old = resources.defect_transmittance();
        const std::array expected{0.25F, 0.75F};
        float* readback = nullptr;
        require(cudaMallocHost(&readback, sizeof(expected)) == cudaSuccess, "allocate pinned dust readback");
        const std::unique_ptr<float, decltype(&cudaFreeHost)> pinned(readback, cudaFreeHost);
        require(cudaMemcpy(old.filmDust.pixels, &expected[0], sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaMemcpy(old.gate.pixels, &expected[1], sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                "initialize both dust allocations");
        {
            PendingWork work;
            require(cudaLaunchHostFunc(stream, PendingWork::hold, &work) == cudaSuccess, "hold consumer stream");
            require(cudaMemcpyAsync(readback, old.filmDust.pixels, sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                        cudaMemcpyAsync(readback + 1, old.gate.pixels, sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                        cudaLaunchHostFunc(stream, PendingWork::complete, &work) == cudaSuccess,
                    "enqueue both GPU reads");
            const auto before = ledger->snapshot();
            const auto beforeReap = freeAttempts;
            require(prepare(dust_scratch_request({9, 8}, false, {})), "retire both allocations with pending GPU reads");
            std::size_t reclaimed = 0;
            require(reap_retired_allocations(resources, reclaimed, failure) && reclaimed == 0 && freeAttempts == beforeReap &&
                        !work.completed.load() && ledger->snapshot().chargedBytes == before.chargedBytes &&
                        ledger->snapshot().retiringBytes == (72 + 9) * sizeof(float) &&
                        resources.defect_transmittance() == Resources::DefectTransmittanceView{},
                    "pending GPU reads retain both physical allocations and charges");
            work.release();
            require(reap() == (72 + 9) * sizeof(float) && std::equal(expected.begin(), expected.end(), readback) &&
                        work.completed.load() &&
                        ledger->snapshot().chargedBytes == baseBytes && ledger->snapshot().retiringBytes == 0,
                    "both old allocations are freed after their GPU reads");
        }
        require(prepare(growBoth), "restore live dust for context drain");
        require(record_frame_use_event(resources, stream, "dust drain", failure).succeeded() &&
                    release_retained_frame_scratch_lease(resources, lease, failure),
                "finish dust frame use");
        const auto draining = resources.defect_transmittance();
        failBuffer = draining.gate.pixels;
        const bool drainRejected = !drain_for_context_retire(resources, failure);
        failBuffer = nullptr;
        const auto afterFailedDrain = resources.defect_transmittance();
        require(drainRejected && afterFailedDrain.filmDust == Resources::DefectTransmittanceView::Plane{} &&
                    afterFailedDrain.gate == draining.gate && afterFailedDrain.gateWidth == 3 && afterFailedDrain.gateHeight == 3 &&
                    ledger->snapshot().chargedBytes == baseBytes + 9 * sizeof(float),
                "failed gate free retains its ownership for retry");
        require(drain_for_context_retire(resources, failure) &&
                    resources.defect_transmittance() == Resources::DefectTransmittanceView{} &&
                    ledger->snapshot().recordCount == 0 && ledger->snapshot().chargedBytes == 0,
                "exact context drain retry clears both planes, gate extent and all charges");

        CUcontext lostContext = nullptr;
        require(cuCtxCreate(&lostContext, nullptr, 0, 0) == CUDA_SUCCESS, "create context for dust invalidation");
        const DeviceContextKey lostKey{0, lostContext};
        Resources lost(lostKey, epoch + 1, ledger);
        require(acquire_retained_frame_scratch_lease(lost, lease, stream, failure) &&
                    ensure_optics_scratch(lost, initialRequest, lease, stream, canRetry, failure),
                "populate both planes in the context to invalidate");
        const auto lostBytes = ledger->snapshot().chargedBytes;
        require(cuCtxDestroy(lostContext) == CUDA_SUCCESS && cuCtxSetCurrent(context) == CUDA_SUCCESS,
                "destroy dust context and restore the active context");
        std::uint64_t released = 0;
        const auto beforeLoss = freeAttempts;
        require(ledger->release_context_after_proven_loss(lostKey, epoch + 1, released, diagnostic) && released == lostBytes,
                "release proven-loss dust charges");
        invalidate_resources_after_proven_context_loss(lost);
        require(lost.defect_transmittance() == Resources::DefectTransmittanceView{} &&
                    drain_for_context_retire(lost, failure) && ledger->snapshot().recordCount == 0 && freeAttempts == beforeLoss,
                "invalidate both dust planes without submitting frees to another context");
        std::puts("PASS film and gate transmittance: reuse, independent resize and disable, allocation and fence rollback, context/epoch/lease rejection, GPU reads and drain");
    }

    void check_dust_checkpoint_order(CUcontext context) {
        using namespace JuicerCuda;
        constexpr std::uint64_t cap = 7000;
        constexpr std::uint64_t lease = 1;
        std::string diagnostic;
        const auto ledger = DeviceAllocationLedger::create({0, cap}, diagnostic);
        require(ledger && ledger->bind_or_validate_cap(cap, diagnostic), "bind dust checkpoint ledger");
        Resources resources({0, context}, 31, ledger);
        Failure failure;
        auto* const producer = cudaStreamPerThread;
        cudaStream_t consumer = nullptr;
        require(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking) == cudaSuccess, "create independent checkpoint stream");
        const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> consumerStream(consumer, cudaStreamDestroy);
        bool canRetry = false;
        require(acquire_retained_frame_scratch_lease(resources, lease, producer, failure) &&
                    ensure_optics_scratch(resources, dust_scratch_request({16, 16}, true, {4, 4}), lease, producer, canRetry, failure),
                "allocate RGB, film and gate scratch");
        const auto old = resources.defect_transmittance();
        const std::array expected{0.25F, 0.75F};
        float* readback = nullptr;
        require(cudaMallocHost(&readback, sizeof(expected)) == cudaSuccess, "allocate pinned checkpoint readback");
        const std::unique_ptr<float, decltype(&cudaFreeHost)> pinned(readback, cudaFreeHost);
        require(cudaMemcpy(old.filmDust.pixels, &expected[0], sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaMemcpy(old.gate.pixels, &expected[1], sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                "initialize both checkpoint witnesses");

        PendingWork work;
        require(cudaLaunchHostFunc(producer, PendingWork::hold, &work) == cudaSuccess &&
                    cudaMemcpyAsync(readback, old.filmDust.pixels, sizeof(float), cudaMemcpyDeviceToHost, producer) == cudaSuccess &&
                    cudaMemcpyAsync(readback + 1, old.gate.pixels, sizeof(float), cudaMemcpyDeviceToHost, producer) == cudaSuccess &&
                    cudaLaunchHostFunc(producer, PendingWork::complete, &work) == cudaSuccess,
                "enqueue both GPU reads on the previous frame stream");
        require(record_frame_use_event(resources, producer, "dust checkpoint producer", failure).succeeded() &&
                    release_retained_frame_scratch_lease(resources, lease, failure),
                "record producer completion and release its lease");

        const auto initial = ledger->snapshot();
        const auto beforeFree = freeAttempts;
        LargeScratchTransitionReclaimStats stats;
        pendingWork = &work;
        const auto stopObserving = [](PendingWork*) {
            pendingWork = nullptr;
        };
        const std::unique_ptr<PendingWork, decltype(stopObserving)> observed(&work, stopObserving);
        auto checkpoint = std::async(std::launch::async, [&] {
            onRecordedEvent = [](cudaEvent_t event) {
                // Give an incorrectly independent dust fence time to complete
                // before the checkpoint's opportunistic reap. An ordered fence
                // stays pending until the producer is released.
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
                while (cudaEventQuery(event) == cudaErrorNotReady && std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            };
            const bool reclaimed = cuCtxSetCurrent(context) == CUDA_SUCCESS &&
                                   reclaim_large_scratch_transition(resources, {}, consumerStream.get(), stats, failure);
            onRecordedEvent = nullptr;
            return reclaimed;
        });

        bool queued = false;
        unsigned earlyAttempts = 0;
        DeviceLedgerSnapshot held;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (std::chrono::steady_clock::now() < deadline) {
            {
                const std::lock_guard lock(resources.m);
                if (!resources.scannerScratch.rgbR) {
                    queued = true;
                    earlyAttempts = freeAttempts - beforeFree;
                    held = ledger->snapshot();
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const bool heldProducer = !work.completed.load();
        work.release();
        const bool reclaimed = checkpoint.get();
        require(cudaStreamSynchronize(producer) == cudaSuccess, "complete checkpoint producer");
        require(reclaimed && stats.reclaimedBytes == initial.chargedBytes &&
                    std::equal(expected.begin(), expected.end(), readback) &&
                    drain_for_context_retire(resources, failure) && ledger->snapshot().chargedBytes == 0 &&
                    ledger->snapshot().recordCount == 0,
                "checkpoint drains both old charges after both GPU reads complete");
        std::printf("Dust checkpoint while producer held: free attempts=%u charged=%llu retiring=%llu\n",
                    earlyAttempts,
                    static_cast<unsigned long long>(held.chargedBytes),
                    static_cast<unsigned long long>(held.retiringBytes));
        require(queued && heldProducer && earlyAttempts == 0 && !work.earlyFree.load() &&
                    held.chargedBytes == initial.chargedBytes && held.retiringBytes == initial.chargedBytes,
                "checkpoint attempted a free or lost a dust charge before the previous stream completed");
        std::puts("PASS dust checkpoint orders both masks behind the prior frame stream");
    }

    void check_dust_checkpoint_budget(CUcontext context) {
        using namespace JuicerCuda;
        using namespace JuicerCuda::ResourceManager;
        constexpr std::uint64_t cap = 7000;
        constexpr std::uint64_t lease = 1;
        constexpr ScratchRequestExtent initialGate{4, 4};
        auto* const stream = cudaStreamPerThread;
        for (const bool reuseGate : {false, true}) {
            const auto gate = reuseGate ? ScratchRequestExtent{2, 8} : ScratchRequestExtent{5, 5};
            std::string diagnostic;
            const auto ledger = DeviceAllocationLedger::create({0, cap}, diagnostic);
            require(ledger && ledger->bind_or_validate_cap(cap, diagnostic), "bind 7,000-byte dust transition ledger");
            Resources resources({0, context}, 32, ledger);
            Failure failure;
            bool canRetry = false;
            require(acquire_retained_frame_scratch_lease(resources, lease, stream, failure) &&
                        ensure_optics_scratch(resources, dust_scratch_request({16, 16}, true, initialGate), lease, stream, canRetry, failure),
                    "allocate RGB and masks at 16 by 16");
            const auto initial = resources.defect_transmittance();
            require(record_frame_use_event(resources, stream, "dust growth producer", failure).succeeded() &&
                        release_retained_frame_scratch_lease(resources, lease, failure),
                    "finish initial dust workspace");

            const auto next = dust_scratch_request({20, 20}, true, gate);
            LargeScratchTransitionReclaimStats stats;
            require(reclaim_large_scratch_transition(resources, next, stream, stats, failure), "reclaim before growing RGB");
            const auto afterCheckpoint = ledger->snapshot();
            const auto checkpointPlanes = resources.defect_transmittance();
            const auto retainedGate = reuseGate ? initial.gate : Resources::DefectTransmittanceView::Plane{};
            const auto checkpointGate = reuseGate ? initialGate : ScratchRequestExtent{};
            require(checkpointPlanes.filmDust == Resources::DefectTransmittanceView::Plane{} &&
                        checkpointPlanes.gate == retainedGate &&
                        checkpointPlanes.gateWidth == checkpointGate.requestedWidth &&
                        checkpointPlanes.gateHeight == checkpointGate.requestedHeight &&
                        afterCheckpoint.chargedBytes == (reuseGate ? 64U : 0U) &&
                        afterCheckpoint.retiringBytes == 0,
                    "checkpoint releases obsolete capacity and preserves the retained gate geometry and charge");
            require(acquire_retained_frame_scratch_lease(resources, lease + 1, stream, failure), "acquire the next dust workspace lease");
            const bool prepared = ensure_optics_scratch(resources, next, lease + 1, stream, canRetry, failure);
            std::printf("Dust checkpoint budget: cap=%llu checkpoint charge=%llu prepared=%d%s%s\n",
                        static_cast<unsigned long long>(cap),
                        static_cast<unsigned long long>(afterCheckpoint.chargedBytes),
                        static_cast<int>(prepared),
                        prepared ? "" : " diagnostic=",
                        prepared ? "" : failure.diagnostic.c_str());
            require(prepared, "the resized RGB and masks fit the 7,000-byte cap");
            const auto grown = resources.defect_transmittance();
            const std::uint64_t expectedCharge = reuseGate ? 6464 : 6500;
            require(grown.filmDust.capacityElements == 400 && grown.gate.capacityElements == (reuseGate ? 16U : 25U) &&
                        grown.gateWidth == gate.requestedWidth && grown.gateHeight == gate.requestedHeight &&
                        (!reuseGate || grown.gate == initial.gate) && ledger->snapshot().chargedBytes == expectedCharge,
                    "grown workspace has correct capacities, reused gate and ledger charge");
            require(drain_for_context_retire(resources, failure) && ledger->snapshot().chargedBytes == 0 &&
                        ledger->snapshot().recordCount == 0,
                    "grown dust workspace leaves zero residual charge");
        }
        std::puts("PASS dust checkpoint fits the 6,500-byte workspace and preserves the 4 by 4 gate until preparation publishes 2 by 8 on the same allocation");
    }

    void check_diffusion_retirement() {
        using namespace JuicerCuda;
        using namespace JuicerCuda::Diffusion;
        CUcontext context = nullptr;
        require(cuCtxGetCurrent(&context) == CUDA_SUCCESS && context, "current diffusion fixture context");
        const ResourceManager::DeviceContextKey key{0, context};
        constexpr std::uint64_t epoch = 23;
        constexpr std::uint64_t cap = std::uint64_t{64} * 1024 * 1024;
        std::string diagnostic;
        auto ledger = DeviceAllocationLedger::create({0, cap}, diagnostic);
        require(ledger && ledger->bind_or_validate_cap(cap, diagnostic), "bind diffusion fixture ledger");

        Spektrafilm::DiffusionFrameSetDescriptor frame{};
        frame.hash = 1;
        frame.fullFrame = {0, 0, 8, 6};
        auto& camera = frame.camera.emplace();
        camera.hash = 2;
        camera.sample.hash = 3;
        camera.sample.radiusPixels = 1;
        camera.sample.components.lambdaPixels.fill(1.);
        camera.sample.components.redWeights.fill(1. / 9.);
        camera.sample.components.greenWeights = camera.sample.components.redWeights;
        camera.sample.components.blueWeights = camera.sample.components.redWeights;

        Spektrafilm::DiffusionExecutionDescriptor execution{};
        require(Spektrafilm::make_plan_layout(32, 32, execution.layout), "make diffusion layout");
        execution.contextEpoch = epoch;
        execution.frameSetHash = frame.hash;
        execution.stageCount = execution.uniqueSpectrumCount = 1;
        execution.spectrumKeys[0] = {camera.sample.hash, {32, 32}, 4};
        execution.planKey = {{32, 32}, 5};
        execution.stagePlaneBytes = std::uint64_t{8} * 6 * 4 * sizeof(float);
        execution.reservedSharedWorkBytes = std::uint64_t{16} * 1024 * 1024;
        execution.planAllowanceBytes = std::uint64_t{128} * 1024;

        std::array<cudaStream_t, 2> streams{};
        for (auto& stream : streams) {
            require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "create diffusion stream");
        }
        Failure failure;
        const auto prepare = [&](DiffusionContextResources& owner, PreparedDiffusionLease& lease, cudaStream_t stream) {
            return prepare_diffusion_resources(owner, key, epoch, ledger, frame, execution, stream, lease, failure);
        };
        {
            DiffusionContextResources owner;
            PreparedDiffusionLease lease;
            recordFault = cudaErrorInvalidResourceHandle;
            failWaitStream = streams[0];
            waitFault = cudaErrorContextIsDestroyed;
            require(!prepare(owner, lease, streams[0]), "unrecorded spectrum build succeeded");
            require(failure.status.api == FJ_API_CUDA_RUNTIME && failure.status.native_code == cudaErrorInvalidResourceHandle &&
                        context_loss(failure) && !owner.hostLeaseActive && !lease.active(),
                    "unrecorded build lost primary status, cleanup loss or host claim");
            const auto& first = owner.spectra.front();
            const auto charge = ledger->snapshot().chargedBytes;
            auto* const firstSpectrum = first.spectra.red;
            require(charge > 0 && firstSpectrum && first.buildEvent && !first.buildEventRecorded && first.pendingWorkspaceMask == 1,
                    "failed build lost its producing workspace dependency");
            require(prepare(owner, lease, streams[1]), failure.diagnostic.c_str());
            require(first.spectra.red == firstSpectrum, "opportunistic reap freed an unfenced spectrum");
            recordFault = cudaErrorInvalidResourceHandle;
            require(release_diffusion_resources(owner, lease, streams[1], true, failure), "second stream fallback failed");
            require(first.spectra.red == firstSpectrum && first.pendingWorkspaceMask == 1,
                    "second stream wait discharged another stream's spectrum dependency");
            contextWaitFault = cudaErrorInvalidValue;
            require(!drain_diffusion_resources(owner, failure), "drain accepted an unfenced workspace");
            require(first.spectra.red == firstSpectrum && first.pendingWorkspaceMask == 1 && ledger->snapshot().chargedBytes == charge,
                    "blocking drain released the unfenced spectrum or its charge");
            waitFault = contextWaitFault = cudaSuccess;
            require(drain_diffusion_resources(owner, failure), "diffusion exact-owner retry failed");
            require(ledger->snapshot().recordCount == 0 && !first.spectra.red, "retry left spectrum ownership behind");
        }
        {
            DiffusionContextResources owner;
            PreparedDiffusionLease lease;
            transformFault = CUFFT_EXEC_FAILED;
            waitFault = cudaErrorContextIsDestroyed;
            require(!prepare(owner, lease, streams[0]), "faulted cuFFT build succeeded");
            require(failure.status.category == FJ_STATUS_CUFFT_FAILURE && failure.status.api == FJ_API_CUFFT &&
                        failure.status.native_code == CUFFT_EXEC_FAILED && context_loss(failure) && !owner.hostLeaseActive,
                    "preparation rollback replaced cuFFT failure or stranded the claim");
            waitFault = cudaSuccess;
            require(drain_diffusion_resources(owner, failure), "faulted cuFFT build did not retire");
            require(ledger->snapshot().recordCount == 0, "cuFFT rollback retained charges after completion");
        }
        for (const bool failFallback : {false, true}) {
            DiffusionContextResources owner;
            PreparedDiffusionLease lease;
            require(prepare(owner, lease, streams[0]), "prepare shared spectrum producer");
            const auto& spectrum = owner.spectra.front();
            auto* const shared = spectrum.spectra.red;
            require(release_diffusion_resources(owner, lease, streams[0], false, failure), "record first workspace completion");
            require(cudaStreamSynchronize(streams[0]) == cudaSuccess, "complete first workspace fixture commands");
            // Keep the first workspace in flight from admission's perspective,
            // without relying on a callback delay or on CUDA allocation timing.
            pendingQuery = owner.workspaces.front().completionEvent.get();
            require(prepare(owner, lease, streams[1]), "prepare second workspace with shared spectrum");
            require(lease.view().spectra.front().spectra.red == shared && spectrum.leased &&
                        spectrum.pendingWorkspaceMask == 1,
                    "second workspace did not lease the first workspace's spectrum");
            require(cudaMemcpyAsync(lease.view().execution.execution.transformBuffer, shared, execution.layout.transformBytes, cudaMemcpyDeviceToDevice, streams[1]) == cudaSuccess,
                    "enqueue shared spectrum use");
            mark_diffusion_work_enqueued(lease);
            recordFault = cudaErrorInvalidResourceHandle;
            failWaitStream = streams[1];
            waitFault = failFallback ? cudaErrorContextIsDestroyed : cudaSuccess;
            require(release_diffusion_resources(owner, lease, streams[1], true, failure) != failFallback,
                    "shared spectrum release missed its fallback result");
            require(spectrum.spectra.red == shared && spectrum.pendingWorkspaceMask == (failFallback ? 3 : 1),
                    "shared spectrum lost a dependency after fallback");
            if (failFallback) {
                require(failure.status.api == FJ_API_CUDA_RUNTIME && failure.status.native_code == cudaErrorInvalidResourceHandle &&
                            context_loss(failure),
                        "release fallback replaced record status or lost cleanup context loss");
                contextWaitFault = cudaErrorInvalidValue;
                require(!drain_diffusion_resources(owner, failure) && spectrum.spectra.red == shared &&
                            spectrum.pendingWorkspaceMask == 2,
                        "blocking drain discharged the unfenced consumer with the other workspace");
                waitFault = contextWaitFault = cudaSuccess;
            }
            pendingQuery = nullptr;
            require(drain_diffusion_resources(owner, failure), "retire both shared spectrum workspaces");
            require(ledger->snapshot().recordCount == 0 && !spectrum.spectra.red, "shared spectrum retry left ownership behind");
        }
        {
            DiffusionContextResources owner;
            PreparedDiffusionLease lease;
            require(prepare(owner, lease, cudaStreamPerThread), "prepare per-thread diffusion workspace");
            PendingWork work;
            require(cudaLaunchHostFunc(cudaStreamPerThread, PendingWork::hold, &work) == cudaSuccess, "gate per-thread spectrum use");
            const auto view = lease.view();
            require(cudaMemcpyAsync(view.execution.execution.transformBuffer, view.spectra.front().spectra.red, execution.layout.transformBytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread) == cudaSuccess,
                    "queue device use of diffusion spectrum and workspace");
            require(cudaLaunchHostFunc(cudaStreamPerThread, PendingWork::complete, &work) == cudaSuccess, "observe diffusion device work completion");
            mark_diffusion_work_enqueued(lease);
            recordFault = cudaErrorInvalidResourceHandle;
            failWaitStream = cudaStreamPerThread;
            waitFault = cudaErrorInvalidValue;
            const bool released = release_diffusion_resources(owner, lease, cudaStreamPerThread, false, failure);
            waitFault = cudaSuccess;
            const bool retained = !released && owner.spectra.front().pendingWorkspaceMask == 1 &&
                                  owner.spectra.front().spectra.red && ledger->snapshot().chargedBytes > 0;
            check_cross_thread_drain(context, work, *ledger, [&] {
                return drain_diffusion_resources(owner, failure);
            });
            require(retained && owner.spectra.front().pendingWorkspaceMask == 0, "per-thread release lost workspace dependency");
        }
        for (const bool evict : {false, true}) {
            DiffusionContextResources owner;
            PreparedDiffusionLease lease;
            const auto useSpectrum = [&](std::uint64_t hash) {
                camera.sample.hash = hash;
                execution.spectrumKeys[0].sampleHash = hash;
                execution.spectrumKeys[0].hash = hash;
                require(prepare(owner, lease, streams[0]), "prepare retained spectrum");
                require(release_diffusion_resources(owner, lease, streams[0], false, failure), "release retained spectrum");
                require(cudaStreamSynchronize(streams[0]) == cudaSuccess, "complete retained spectrum");
            };
            useSpectrum(11);
            useSpectrum(12);
            require(reap_completed(owner, failure), "reap completed spectrum producers");
            auto& first = owner.spectra.front();
            failBuffer = first.spectra.red;
            contextLossBuffer = first.spectra.green;
            if (evict) {
                camera.sample.hash = 13;
                execution.spectrumKeys[0].sampleHash = execution.spectrumKeys[0].hash = 13;
                require(!prepare(owner, lease, streams[0]), "eviction hid context loss by selecting a vacant slot");
                require(owner.spectra[2].state == SpectrumEntryState::Vacant, "eviction populated a spare slot after context loss");
            } else {
                require(!trim_inactive_diffusion_resources(owner, key, failure), "spectrum trim ignored retirement failure");
            }
            require(failure.status.api == FJ_API_CUDA_RUNTIME && failure.status.native_code == cudaErrorInvalidValue &&
                        context_loss(failure) && !owner.hostLeaseActive &&
                        first.spectra.red == failBuffer && first.spectra.green == contextLossBuffer,
                    "spectrum disposal lost the primary status, context loss, or failed handles");
            failBuffer = contextLossBuffer = nullptr;
            require(drain_diffusion_resources(owner, failure), "drain spectrum after mixed disposal errors");
            require(ledger->snapshot().recordCount == 0, "spectrum retry left ledger charges");
        }
        for (const bool failPlan : {false, true}) {
            DiffusionContextResources owner;
            PreparedDiffusionLease lease;
            require(prepare(owner, lease, streams[0]), failure.diagnostic.c_str());
            const auto& workspace = owner.workspaces.front();
            const auto r2c = workspace.r2cPlan.get();
            failBuffer = failPlan ? nullptr : workspace.transform.get();
            failPlanDestroy = failPlan;
            const auto previousFailures = failPlan ? planFailures : bufferFailures;
            require(release_diffusion_resources(owner, lease, streams[0], true, failure), "record workspace completion");
            require(cudaStreamSynchronize(streams[0]) == cudaSuccess, "complete workspace");
            for (unsigned attempt = 1; attempt <= 2; ++attempt) {
                require(!prepare(owner, lease, streams[1]), "persistent workspace disposal failure admitted work");
                require(failure.status.api == (failPlan ? FJ_API_CUFFT : FJ_API_CUDA_RUNTIME) &&
                            failure.status.native_code == (failPlan ? static_cast<int>(CUFFT_INTERNAL_ERROR) : static_cast<int>(cudaErrorInvalidValue)) &&
                            !owner.hostLeaseActive && !lease.active(),
                        "workspace disposal did not surface the typed failure or release the claim");
                require((failPlan ? planFailures : bufferFailures) == previousFailures + attempt * (failPlan ? 2u : 1u),
                        "admission retried a failed disposal");
                require((failPlan ? workspace.r2cPlan.get() == r2c && workspace.planAllowanceReservation.active() : workspace.transform.get() == failBuffer) &&
                            ledger->snapshot().chargedBytes > 0,
                        "failed disposal dropped a handle or its ledger charge");
            }
            failBuffer = nullptr;
            failPlanDestroy = false;
            require(prepare(owner, lease, streams[1]), failure.diagnostic.c_str());
            require(release_diffusion_resources(owner, lease, streams[1], false, failure), "release retry lease");
            require(drain_diffusion_resources(owner, failure), "drain retry lease");
            require(ledger->snapshot().recordCount == 0, "workspace retry did not release charges");
        }
        for (auto* stream : streams) {
            require(cudaStreamDestroy(stream) == cudaSuccess, "destroy diffusion stream");
        }
    }

    constexpr std::array kGaussianWeights{0.25F, 0.5F, 0.25F};

    FjStatus prepare_gaussian(void*, const FjGaussianKernelInput* input, FjGaussianKernelView* view, FjGaussianKernelFailure* failure, FjErrorBuffer*) {
        *failure = {};
        *view = {input->radius, input->sigma_px, {kGaussianWeights.data(), kGaussianWeights.size()}};
        return {FJ_STATUS_SUCCESS, FJ_API_NONE, 0};
    }

    struct GaussianFrame {
        JuicerCuda::Resources::DeviceGaussianKernel view{};
        JuicerCuda::Resources::GaussianFrameUses uses{};

        bool bind(JuicerCuda::Resources& resources, JuicerCuda::Resources::DeviceGaussianKernel& slot, JuicerCuda::Failure& failure) {
            const FjHostPreparation host{this, prepare_gaussian, nullptr};
            return JuicerCuda::ensure_gaussian_kernel(resources, {slot, view, uses}, 0.5F, 1, failure, &host);
        }
    };

    struct PublicationGate {
        std::mutex mutex;
        std::condition_variable wake;
        bool completionEntered = false;
        bool streamEntered = false;
        bool released = false;
        bool watchdog = false;

        static void CUDART_CB hold(void* user) {
            auto& gate = *static_cast<PublicationGate*>(user);
            std::unique_lock lock(gate.mutex);
            gate.streamEntered = true;
            gate.wake.notify_all();
            gate.watchdog = !gate.wake.wait_for(lock, std::chrono::seconds(5), [&] {
                return gate.released;
            });
        }

        static void before_completion(void* user) {
            auto& gate = *static_cast<PublicationGate*>(user);
            {
                const std::lock_guard lock(gate.mutex);
                gate.completionEntered = true;
            }
            gate.wake.notify_all();
        }
    };

    void check_gaussian_publication(const JuicerCuda::ResourceManager::DeviceContextKey& key,
                                    const std::shared_ptr<JuicerCuda::DeviceAllocationLedger>& ledger) {
        using namespace JuicerCuda;
        Resources resources(key, 1, ledger);
        Failure failure;
        GaussianFrame frame;
        cudaStream_t consumer = nullptr;
        require(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking) == cudaSuccess, "create independent Gaussian consumer");
        float* observed = nullptr;
        require(cudaMallocHost(reinterpret_cast<void**>(&observed), sizeof(kGaussianWeights)) == cudaSuccess, "pin Gaussian consumer output");
        PublicationGate gate;
        GaussianUploadProbe probe;
        probe.hold = PublicationGate::hold;
        probe.holdUser = &gate;
        probe.beforeCompletion = PublicationGate::before_completion;
        probe.completionUser = &gate;
        const ObserveGaussianUpload observe(probe);
        bool unpublished = false;
        bool completionBlocked = false;
        std::atomic<bool> returned = false;
        std::jthread releaser([&] {
            std::unique_lock lock(gate.mutex);
            const bool entered = gate.wake.wait_for(lock, std::chrono::seconds(2), [&] {
                return gate.completionEntered && gate.streamEntered;
            });
            if (entered) {
                {
                    const std::lock_guard cacheLock(resources.m);
                    unpublished = resources.gaussianKernelCache.empty() && resources.gaussianAllocations.empty() &&
                                  !resources.scannerLensBlurKernel.weights && !frame.view.weights;
                }
                completionBlocked = !gate.wake.wait_for(lock, std::chrono::milliseconds(25), [&] {
                    return returned.load();
                });
            }
            gate.released = true;
            gate.wake.notify_all();
        });

        const bool bound = frame.bind(resources, resources.scannerLensBlurKernel, failure);
        returned.store(true);
        gate.wake.notify_all();
        releaser.join();
        require(bound, failure.diagnostic.c_str());
        require(unpublished && completionBlocked && !gate.watchdog && probe.completions == 1,
                "Gaussian cache published without a pending product stream-zero completion");
        require(frame.view.weights == probe.candidates[0], "cold Gaussian view did not bind the uploaded allocation");
        require(cudaMemcpyAsync(observed, frame.view.weights, sizeof(kGaussianWeights), cudaMemcpyDeviceToHost, consumer) == cudaSuccess,
                "read Gaussian words on independent nonblocking stream");
        require(cudaStreamSynchronize(consumer) == cudaSuccess, "complete independent Gaussian read");
        require(std::equal(kGaussianWeights.begin(), kGaussianWeights.end(), observed), "independent stream saw different Gaussian words");
        require(cudaFreeHost(observed) == cudaSuccess && cudaStreamDestroy(consumer) == cudaSuccess, "dispose Gaussian consumer");
        frame.uses = {};
        require(drain_for_context_retire(resources, failure) && probe.frees == 1, "cold Gaussian allocation did not release exactly once");
        std::printf("PASS Gaussian cold publication: stream zero held, key/slot/view absent, independent consumer read %.2f %.2f %.2f from %p\n",
                    kGaussianWeights[0],
                    kGaussianWeights[1],
                    kGaussianWeights[2],
                    static_cast<void*>(frame.view.weights));
    }

    void check_gaussian_upload_failures(const JuicerCuda::ResourceManager::DeviceContextKey& key,
                                        const std::shared_ptr<JuicerCuda::DeviceAllocationLedger>& ledger) {
        using namespace JuicerCuda;
        for (const bool failCompletion : {false, true}) {
            Resources resources(key, 1, ledger);
            GaussianUploadProbe probe;
            const ObserveGaussianUpload observe(probe);
            (failCompletion ? probe.completionFault : probe.copyFault) = cudaErrorInvalidValue;
            GaussianFrame frame;
            Failure failure;
            require(!frame.bind(resources, resources.scannerLensBlurKernel, failure), "failed Gaussian upload bound a view");
            require(failure.status.category == FJ_STATUS_CUDA_FAILURE && failure.status.api == FJ_API_CUDA_RUNTIME &&
                        failure.status.native_code == cudaErrorInvalidValue,
                    "Gaussian upload lost its typed failure");
            require(probe.completions == static_cast<unsigned>(failCompletion) && probe.frees == 0 &&
                        resources.gaussianKernelCache.empty() && resources.gaussianAllocations.empty() &&
                        !resources.scannerLensBlurKernel.weights && !frame.view.weights &&
                        resources.deviceAllocationRecords.contains(probe.candidates[0]) &&
                        ledger->snapshot().chargedBytes == sizeof(kGaussianWeights),
                    "Gaussian failure published a view or lost the uncertain allocation");
            require(drain_for_context_retire(resources, failure), failure.diagnostic.c_str());
            require(probe.frees == 1 && ledger->snapshot().recordCount == 0, "Gaussian failure did not drain exactly once");
            std::printf("PASS Gaussian %s failure: typed CUDA %d, retained %zu bytes to owner drain, one free\n",
                        failCompletion ? "completion" : "copy",
                        static_cast<int>(cudaErrorInvalidValue),
                        sizeof(kGaussianWeights));
        }
    }

    void check_gaussian_duplicates(const JuicerCuda::ResourceManager::DeviceContextKey& key,
                                   const std::shared_ptr<JuicerCuda::DeviceAllocationLedger>& ledger) {
        using namespace JuicerCuda;
        for (const bool loseContext : {false, true}) {
            Resources resources(key, 1, ledger);
            GaussianUploadProbe probe;
            const ObserveGaussianUpload observe(probe);
            GaussianFrame outer;
            GaussianFrame inner;
            Failure failure;
            struct Insertion {
                Resources& resources;
                GaussianFrame& inner;
                GaussianUploadProbe& probe;
                bool loseContext;
            } insertion{resources, inner, probe, loseContext};
            probe.completionUser = &insertion;
            // Reenter at the unlocked lower-level completion boundary. The outer
            // allocation is already a miss, and the inner miss publishes first.
            probe.beforeCompletion = [](void* user) {
                const auto& state = *static_cast<const Insertion*>(user);
                Failure innerFailure;
                require(state.inner.bind(state.resources, state.resources.scannerUnsharpKernel, innerFailure),
                        innerFailure.diagnostic.c_str());
                if (state.loseContext) {
                    contextLossBuffer = state.probe.candidates.front();
                }
            };
            const bool succeeded = outer.bind(resources, resources.scannerLensBlurKernel, failure);
            contextLossBuffer = nullptr;
            require(probe.copies == 2 && probe.completions == 2 && probe.candidates[0] != probe.candidates[1] &&
                        resources.gaussianKernelCache.size() == 1 && resources.gaussianAllocations.size() == 1 &&
                        outer.view.weights == probe.candidates[1] && inner.view.weights == outer.view.weights &&
                        resources.gaussianAllocations.begin()->second->slots == 2,
                    "same-key miss did not bind both slots and frames to the insertion winner");
            if (loseContext) {
                require(!succeeded && failure.status.category == FJ_STATUS_CONTEXT_LOSS &&
                            failure.status.api == FJ_API_CUDA_RUNTIME && failure.status.native_code == cudaErrorContextIsDestroyed &&
                            probe.frees == 0 && resources.deviceAllocationRecords.contains(probe.candidates[0]),
                        "loser cleanup lost the context-loss status or discarded the record");
                // The fault substitutes for the driver's loss report. Keep the
                // physical context alive to verify successor-epoch accounting.
                void* pinned = nullptr;
                require(cudaMallocHost(&pinned, sizeof(kGaussianWeights)) == cudaSuccess, "allocate Gaussian readback");
                PendingWork queued;
                require(cudaLaunchHostFunc(cudaStreamPerThread, PendingWork::hold, &queued) == cudaSuccess, "gate Gaussian read");
                require(cudaMemcpyAsync(pinned, outer.view.weights, sizeof(kGaussianWeights), cudaMemcpyDeviceToHost, cudaStreamPerThread) == cudaSuccess,
                        "queue Gaussian read in the losing epoch");
                require(cudaLaunchHostFunc(cudaStreamPerThread, PendingWork::complete, &queued) == cudaSuccess, "track Gaussian read");
                require(record_frame_use_event(resources, cudaStreamPerThread, "Gaussian abort", failure, &outer.uses).succeeded(),
                        "fence aborted Gaussian frame");
                require(cudaEventQuery(resources.pendingFrameUseEvents.back().event.get()) == cudaErrorNotReady,
                        "Gaussian loss witness has no outstanding frame use");
                invalidate_resources_after_proven_context_loss(resources);
                require(resources.contextInvalidatedByProvenLoss && resources.pendingFrameUseEvents.empty() &&
                            resources.gaussianAllocations.empty() && resources.gaussianKernelCache.empty(),
                        "proven loss left reusable Gaussian state or a pending fence");
                std::uint64_t released = 0;
                std::string diagnostic;
                require(ledger->release_context_after_proven_loss(key, 1, released, diagnostic) &&
                            released == 2 * sizeof(kGaussianWeights) && probe.frees == 0,
                        "proven loss must invalidate both ledger records without a physical free");
                require(ledger->release_context_after_proven_loss(key, 1, released, diagnostic) && released == 0,
                        "loss invalidation released the same charge twice");
                queued.release();
                require(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess && queued.completed.load(),
                        "finish the physical CUDA read after simulated loss");
                require(std::equal(kGaussianWeights.begin(), kGaussianWeights.end(), static_cast<float*>(pinned)),
                        "outstanding read did not consume the winner's coefficient words");
                require(cudaFreeHost(pinned) == cudaSuccess, "dispose Gaussian readback");
                const auto savedCopies = probe.copies;
                probe.copies = 0;
                Resources successor(key, 2, ledger);
                GaussianFrame next;
                require(next.bind(successor, successor.scannerLensBlurKernel, failure), failure.diagnostic.c_str());
                require(next.view.weights != outer.view.weights && ledger->record_count_for_context(key, 2) == 1,
                        "successor epoch reused the invalidated Gaussian allocation");
                std::array<float, kGaussianWeights.size()> words{};
                require(cudaMemcpy(words.data(), next.view.weights, sizeof(words), cudaMemcpyDeviceToHost) == cudaSuccess &&
                            words == kGaussianWeights,
                        "successor epoch did not supply the coefficient words");
                next.uses = {};
                require(drain_for_context_retire(successor, failure) && probe.frees == 1 && ledger->snapshot().recordCount == 0,
                        "successor epoch did not release exactly once");
                std::printf("PASS Gaussian duplicate loss: %zu candidates, winner %p, one incomplete abort fence, 24 bytes invalidated, successor freed once\n",
                            savedCopies,
                            static_cast<void*>(outer.view.weights));
            } else {
                require(succeeded && probe.frees == 1 && ledger->snapshot().recordCount == 1,
                        "duplicate insertion did not release exactly one loser");
                require(drain_for_context_retire(resources, failure) && probe.frees == 2 && ledger->snapshot().recordCount == 0,
                        "Gaussian winner did not release exactly once");
                std::printf("PASS Gaussian duplicate: winner %p, loser %p, each freed once\n", probe.candidates[1], probe.candidates[0]);
            }
        }
    }

    void check_gaussian_cache(CUcontext context) {
        const JuicerCuda::ResourceManager::DeviceContextKey key{0, context};
        std::string diagnostic;
        const auto ledger = JuicerCuda::DeviceAllocationLedger::create({0, 65536}, diagnostic);
        require(ledger && ledger->bind_or_validate_cap(65536, diagnostic), "bind Gaussian ledger cap");
        check_gaussian_publication(key, ledger);
        require(ledger->snapshot().recordCount == 0, "cold publication left a ledger record");
        check_gaussian_upload_failures(key, ledger);
        check_gaussian_duplicates(key, ledger);
    }

    void check_retirement_failures() {
        CUcontext context = nullptr;
        require(cuCtxCreate(&context, nullptr, 0, 0) == CUDA_SUCCESS, "create regression fixture context");
        check_tracked_allocation_oom(context);
        check_event_and_host_retirement();
        check_frame_and_scratch_retirement(context);
        check_halation_dir_scratch(context);
        check_defect_transmittance(context);
        bool dustCheckpointPassed = true;
        for (const auto checkDustCheckpoint : {check_dust_checkpoint_order, check_dust_checkpoint_budget}) {
            try {
                checkDustCheckpoint(context);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "FAIL dust checkpoint: %s\n", error.what());
                dustCheckpointPassed = false;
            }
        }
        require(dustCheckpointPassed, "dust checkpoint regressions");
        check_diffusion_retirement();
        check_gaussian_cache(context);
        require(cuCtxDestroy(context) == CUDA_SUCCESS, "destroy regression fixture context");
    }
} // namespace

namespace JuicerCuda::ResourceOperations {
    int dir_band_samples() noexcept {
        return kDirBandSamples;
    }

    int halation_band_samples() noexcept {
        return 65536;
    }

    unsigned image_block_rows() noexcept {
        return 65535;
    }


    cudaError_t copy_grain_v2_bank(void* destination, const void* source, std::size_t bytes) {
        return cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice);
    }

    cudaError_t allocate_scan_error_host(int** destination) {
        return cudaMallocHost(reinterpret_cast<void**>(destination), sizeof(int));
    }
    cudaError_t meter_launch_status(MeterLaunch) {
        return cudaGetLastError();
    }
    cudaError_t allocate_upload(void** destination, std::size_t bytes) {
        return cudaMallocHost(destination, bytes);
    }
    cudaError_t create_upload_event(cudaEvent_t* event) {
        return cudaEventCreateWithFlags(event, cudaEventDisableTiming);
    }
    cudaError_t copy_upload(void* destination, const void* source, std::size_t bytes, cudaStream_t stream) {
        return cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice, stream);
    }
    cudaError_t copy_gaussian_weights(void* destination, const void* source, std::size_t bytes) {
        if (auto* probe = gaussianProbe) {
            probe->candidates.at(probe->copies++) = destination;
            if (probe->copyFault != cudaSuccess) {
                return std::exchange(probe->copyFault, cudaSuccess);
            }
            const auto status = cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice);
            return status == cudaSuccess && probe->hold ? cudaLaunchHostFunc(nullptr, probe->hold, probe->holdUser) : status;
        }
        return cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice);
    }

    cudaError_t read_scan_error(int* host, const int* device, cudaStream_t stream) {
        return cudaMemcpyAsync(host, device, sizeof(*host), cudaMemcpyDeviceToHost, stream);
    }
    cudaError_t wait_for_upload(cudaEvent_t event) noexcept {
        return cudaEventSynchronize(event);
    }

    cudaError_t query_event(cudaEvent_t event) noexcept {
        return event == pendingQuery ? cudaErrorNotReady : cudaEventQuery(event);
    }

    cudaError_t record_event(cudaEvent_t event, cudaStream_t stream) {
        auto fault = cudaSuccess;
        if (recordsBeforeFault != 0) {
            --recordsBeforeFault;
        } else {
            fault = std::exchange(recordFault, cudaSuccess);
        }
        const auto status = fault == cudaSuccess ? cudaEventRecord(event, stream) : fault;
        if (const auto observe = std::exchange(onRecordedEvent, nullptr); observe && status == cudaSuccess) {
            observe(event);
        }
        return status;
    }
    cudaError_t synchronize_stream(cudaStream_t stream) {
        if (auto* probe = gaussianProbe; probe && !stream) {
            ++probe->completions;
            if (const auto before = std::exchange(probe->beforeCompletion, nullptr)) {
                before(probe->completionUser);
            }
            if (probe->completionFault != cudaSuccess) {
                return std::exchange(probe->completionFault, cudaSuccess);
            }
        }
        return stream == failWaitStream && waitFault != cudaSuccess ? waitFault : cudaStreamSynchronize(stream);
    }

    cudaError_t synchronize_context() noexcept {
        if (pendingWork) {
            try {
                pendingWork->barrierEntered.set_value();
            } catch (...) {
                return cudaErrorUnknown;
            }
        }
        return contextWaitFault == cudaSuccess ? cudaDeviceSynchronize() : contextWaitFault;
    }

    cudaError_t free_device(void* pointer) {
        ++freeAttempts;
        if (pendingWork && !pendingWork->completed.load()) {
            pendingWork->earlyFree.store(true);
            return cudaErrorInvalidValue;
        }
        if (pointer == contextLossBuffer) {
            return cudaErrorContextIsDestroyed;
        }
        if (pointer == failBuffer) {
            ++bufferFailures;
            return cudaErrorInvalidValue;
        }
        const auto fault = std::exchange(freeFault, cudaSuccess);
        const auto result = fault == cudaSuccess ? cudaFree(pointer) : fault;
        if (gaussianProbe && result == cudaSuccess &&
            (pointer == gaussianProbe->candidates[0] || pointer == gaussianProbe->candidates[1])) {
            ++gaussianProbe->frees;
        }
        return result;
    }

    cudaError_t free_host(void* pointer) noexcept {
        if (failHost) {
            return cudaErrorInvalidValue;
        }
        const auto result = cudaFreeHost(pointer);
        hostFrees += result == cudaSuccess;
        if (result == cudaSuccess) {
            lastFreedHost = pointer;
        }
        return result;
    }

    cudaError_t destroy_event(cudaEvent_t event) noexcept {
        if (failEventDestroy) {
            return cudaErrorInvalidValue;
        }
        const auto result = cudaEventDestroy(event);
        eventDestroys += result == cudaSuccess;
        return result;
    }

    cufftResult destroy_plan(cufftHandle plan) noexcept {
        if (failPlanDestroy) {
            ++planFailures;
            return CUFFT_INTERNAL_ERROR;
        }
        return JuicerCuda::cufft_api().destroy(plan);
    }

    cufftResult execute_spectrum_r2c(cufftHandle plan, cufftReal* input, cufftComplex* output) noexcept {
        const auto fault = std::exchange(transformFault, CUFFT_SUCCESS);
        return fault == CUFFT_SUCCESS ? JuicerCuda::cufft_api().execR2c(plan, input, output) : fault;
    }
} // namespace JuicerCuda::ResourceOperations

int main() {
    try {
#if defined(_WIN32)
        const ScopedCufft cufft;
#endif
        check_failure_containment();
        check();
        check_retirement_failures();
        std::puts("PASS deferred resource ownership");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL deferred resource ownership: %s\n", error.what());
        return 1;
    }
}
