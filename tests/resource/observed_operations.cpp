#include "Cuda/Diffusion/CufftBinding.h"
#include "observed_operations.h"

#include <utility>
#include "Cuda/JuicerCudaResourceOperations.h"
#if defined(JUICER_TEST_SEAMS)
#include "Cuda/JuicerCudaResources.h"
#endif

namespace JuicerTest {
    thread_local Calls calls;
#if defined(JUICER_TEST_SEAMS)
    static thread_local TableTrace* trace = nullptr;
    TableTrace::TableTrace() {
        trace = this;
    }
    TableTrace::~TableTrace() {
        trace = nullptr;
    }

    void before_table_copy(JuicerCuda::Resources& resources, cudaStream_t stream, const char* label, void* destination) {
        if (!trace) {
            return;
        }
        trace->copies.push_back({&resources, resources.contextEpoch, stream, label, destination});
        if (trace->faultStream == stream && trace->faultEpoch == resources.contextEpoch) {
            if (trace->rejectCopy == trace->copies.size() || (!trace->rejectLabel.empty() && trace->rejectLabel == label)) {
                calls.nextCopy = cudaErrorInvalidValue;
                trace->fired = true;
            }
            if (trace->rejectStaging == trace->copies.size()) {
                calls.nextRecord = cudaErrorInvalidResourceHandle;
                trace->fired = true;
            }
        }
    }

    void before_frame_record(JuicerCuda::Resources& resources, cudaStream_t stream, cudaEvent_t event) {
        if (!trace) {
            return;
        }
        trace->fences.push_back({&resources, resources.contextEpoch, stream, event, resources.tableUploadPending});
        if (trace->faultStream == stream && trace->faultEpoch == resources.contextEpoch &&
            trace->rejectFence == trace->fences.size()) {
            calls.nextRecord = cudaErrorInvalidResourceHandle;
            if (trace->rejectDrain) {
                calls.nextSynchronization = cudaErrorInvalidValue;
            }
            trace->fired = true;
        }
    }
#endif

    const void* meter_source(const void* source) noexcept {
        return std::exchange(calls.rejectMeterSource, false) ? nullptr : source;
    }

    cudaError_t scanner_launch_status(cudaError_t status) noexcept {
        const auto fault = std::exchange(calls.scannerLaunchFault, cudaSuccess);
        return status == cudaSuccess ? fault : status;
    }

    cudaError_t diffusion_kernel_status(const char* stage, cudaError_t status) noexcept {
        if (status == cudaSuccess && calls.diffusionKernelFault == stage) {
            calls.diffusionKernelFault = {};
            return cudaErrorInvalidValue;
        }
        return status;
    }
} // namespace JuicerTest

namespace {
    void CUDART_CB write_dir_failure(void* host) {
        constexpr int kDirError = 1 << 8;
        constexpr int kDirChannelMask = 0b010 << 9;
        *static_cast<int*>(host) = kDirError | kDirChannelMask;
    }
} // namespace

namespace JuicerCuda::ResourceOperations {
    using JuicerTest::calls;
    int dir_band_samples() noexcept {
        return calls.dirBandSamples;
    }

    int halation_band_samples() noexcept {
        return calls.halationBandSamples;
    }

    unsigned image_block_rows() noexcept {
        return calls.imageBlockRows;
    }


    cudaError_t meter_launch_status(MeterLaunch launch) {
        const auto index = static_cast<std::size_t>(launch);
        ++calls.meterLaunches[index];
        const auto result = cudaGetLastError();
        const auto fault = std::exchange(calls.meterLaunchFaults[index], cudaSuccess);
        if (fault != cudaSuccess && calls.meterCleanupWaitFault != cudaSuccess) {
            calls.nextRecord = cudaErrorInvalidResourceHandle;
            calls.nextSynchronization = std::exchange(calls.meterCleanupWaitFault, cudaSuccess);
        }
        return result == cudaSuccess ? fault : result;
    }

    cudaError_t allocate_upload(void** destination, std::size_t bytes) {
        ++calls.uploadAllocations;
        const auto result = cudaMallocHost(destination, bytes);
        calls.lastUploadAllocation = *destination;
        return result;
    }

    cudaError_t create_upload_event(cudaEvent_t* event) {
        const auto result = cudaEventCreateWithFlags(event, cudaEventDisableTiming);
        calls.lastUploadEvent = *event;
        const auto fault = std::exchange(calls.nextCreateUploadEvent, cudaSuccess);
        return result == cudaSuccess && fault != cudaSuccess ? fault : result;
    }

    cudaError_t copy_upload(void* destination, const void* source, std::size_t bytes, cudaStream_t stream) {
        if (auto* trace = calls.uploads) {
            if (trace->count == trace->copies.size()) {
                return cudaErrorInvalidValue;
            }
            if (trace->rejectCopy == trace->count + 1) {
                trace->fired = true;
                return cudaErrorInvalidValue;
            }
        }
        const auto fault = std::exchange(calls.nextCopy, cudaSuccess);
        if (fault != cudaSuccess) {
            return fault;
        }
        if (const auto before = std::exchange(calls.beforeCopy, nullptr)) {
            before(stream, std::exchange(calls.beforeCopyUser, nullptr));
        }
        const auto result = cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice, stream);
        if (result == cudaSuccess) {
            if (auto* trace = calls.uploads) {
                trace->copies[trace->count++] = {destination, source, bytes, stream};
                trace->recording = true;
                if (trace->count == trace->rejectRecord) {
                    trace->fired = true;
                    calls.nextRecord = cudaErrorInvalidResourceHandle;
                    calls.nextSynchronization = trace->drainFault;
                }
            }
#if defined(JUICER_TEST_SEAMS)
            if (JuicerTest::trace) {
                JuicerTest::trace->copies.back().accepted = true;
            }
#endif
            ++calls.copies;
            calls.copyBytes += bytes;
            calls.lastStaging = const_cast<void*>(source);
        }
        return result;
    }

    cudaError_t copy_gaussian_weights(void* destination, const void* source, std::size_t bytes) {
        const auto result = cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice);
        if (result == cudaSuccess && calls.afterGaussianCopy) {
            calls.afterGaussianCopy(destination, bytes, calls.gaussianCopyUser);
        }
        return result;
    }

    cudaError_t copy_grain_v2_bank(void* destination, const void* source, std::size_t bytes) {
        const auto fault = std::exchange(calls.nextGrainBankCopy, cudaSuccess);
        return fault != cudaSuccess ? fault : cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice);
    }

    cudaError_t allocate_scan_error_host(int** destination) {
        const auto fault = std::exchange(calls.nextScanErrorHostAllocation, cudaSuccess);
        return fault != cudaSuccess ? fault : cudaMallocHost(reinterpret_cast<void**>(destination), sizeof(int));
    }

    cudaError_t read_scan_error(int* host, const int* device, cudaStream_t stream) {
        // The production event and pinned lease still fence the injected readback.
        const auto result = std::exchange(calls.nextScanDirFailure, false)
                                ? cudaLaunchHostFunc(stream, &write_dir_failure, host)
                                : cudaMemcpyAsync(host, device, sizeof(*host), cudaMemcpyDeviceToHost, stream);
        if (result == cudaSuccess) {
            ++calls.scanErrorReadbacks;
        }
        return result;
    }

    cudaError_t query_event(cudaEvent_t event) noexcept {
        if (calls.deferQuery && calls.deferQuery(event, calls.queryUser)) {
            return cudaErrorNotReady;
        }
        if (event == calls.queryFaultEvent) {
            if (calls.pendingQueriesBeforeFault != 0) {
                --calls.pendingQueriesBeforeFault;
                return cudaErrorNotReady;
            }
            const auto fault = std::exchange(calls.nextQuery, cudaSuccess);
            if (fault != cudaSuccess) {
#if defined(JUICER_TEST_SEAMS)
                auto* const tables = JuicerTest::trace;
                if (tables && tables->stagingQuery == event && calls.lastEvent == event) {
                    tables->queriedRecord = calls.eventRecords;
                }
#endif
                return fault;
            }
        }
        return cudaEventQuery(event);
    }

    cudaError_t wait_for_upload(cudaEvent_t event) noexcept {
        if (++calls.uploadWaits == 1) {
            calls.firstWait = event;
        }
        calls.lastWait = event;
        const auto fault = std::exchange(calls.nextWait, cudaSuccess);
        if (fault != cudaSuccess) {
            return fault;
        }
        if (calls.beforeUploadWait) {
            calls.beforeUploadWait(event, calls.waitUser);
        }
        return cudaEventSynchronize(event);
    }

    cudaError_t record_event(cudaEvent_t event, cudaStream_t stream) {
        const bool staging = calls.uploads && std::exchange(calls.uploads->recording, false);
        const auto fault = std::exchange(calls.nextRecord, cudaSuccess);
        if (fault != cudaSuccess) {
            calls.failedRecordEvent = event;
            return fault;
        }
        const auto result = cudaEventRecord(event, stream);
        if (result == cudaSuccess) {
            if (auto* trace = calls.uploads; staging) {
                auto& copy = trace->copies[trace->count - 1];
                if (!copy.event && copy.stream == stream) {
                    copy.event = event;
                    copy.record = calls.eventRecords + 1;
                }
            }
#if defined(JUICER_TEST_SEAMS)
            auto* const tables = JuicerTest::trace;
            // The first accepted table copy is immediately followed by its staging record.
            if (tables && tables->rejectStagingQuery && !tables->stagingQuery && tables->copies.size() == 1 &&
                tables->copies.front().accepted && tables->copies.front().epoch == tables->faultEpoch &&
                stream == tables->faultStream && tables->copies.front().stream == stream) {
                tables->stagingQuery = event;
                tables->copies.front().staging = event;
                tables->copies.front().record = calls.eventRecords + 1;
                calls.queryFaultEvent = event;
                calls.nextQuery = cudaErrorInvalidValue;
            }
            if (tables && !tables->fences.empty() && tables->fences.back().event == event) {
                tables->fences.back().recorded = true;
            }
#endif
            ++calls.eventRecords;
            calls.lastEvent = event;
        }
        return result;
    }

    cudaError_t synchronize_stream(cudaStream_t stream) {
        ++calls.synchronizations;
        if (const auto before = std::exchange(calls.beforeSynchronization, nullptr)) {
            before(stream, std::exchange(calls.beforeSynchronizationUser, nullptr));
        }
        if (calls.scheduledSynchronization && calls.scheduledSynchronization->call == calls.synchronizations) {
            const auto code = calls.scheduledSynchronization->code;
            calls.scheduledSynchronization.reset();
            return code;
        }
        const auto fault = std::exchange(calls.nextSynchronization, cudaSuccess);
        if (fault != cudaSuccess) {
            return fault;
        }
        if (calls.streamWaitFault != cudaSuccess && stream == calls.failedStream) {
            return calls.streamWaitFault;
        }
        return cudaStreamSynchronize(stream);
    }

    cudaError_t synchronize_context() noexcept {
        ++calls.contextSynchronizations;
        if (const auto before = std::exchange(calls.beforeContextSynchronization, nullptr)) {
            before(std::exchange(calls.beforeContextSynchronizationUser, nullptr));
        }
        const auto fault = std::exchange(calls.nextContextSynchronization, cudaSuccess);
        return fault == cudaSuccess ? cudaDeviceSynchronize() : fault;
    }

    cudaError_t free_device(void* pointer) {
        if (pointer == calls.deviceFreeFaultPointer) {
            calls.deviceFreeFaultPointer = nullptr;
            if (const auto fault = std::exchange(calls.targetedDeviceFreeFault, cudaSuccess); fault != cudaSuccess) {
                return fault;
            }
        }
        if (calls.deviceFreeFaultIndex < calls.deviceFreeFaults.size()) {
            const auto fault = calls.deviceFreeFaults[calls.deviceFreeFaultIndex++];
            if (fault != cudaSuccess) {
                if (calls.deviceFreeFaultIndex == calls.deviceFreeFaults.size() && calls.beforeLastDeviceFreeFault) {
                    std::exchange(calls.beforeLastDeviceFreeFault, nullptr)();
                }
                return fault;
            }
        }
        const auto result = cudaFree(pointer);
        if (result == cudaSuccess && calls.afterDeviceFree) {
            calls.afterDeviceFree(pointer);
        }
        return result;
    }

    cudaError_t free_host(void* pointer) noexcept {
        const auto fault = std::exchange(calls.nextFreeHost, cudaSuccess);
        const auto result = fault == cudaSuccess ? cudaFreeHost(pointer) : fault;
        calls.successfulHostFrees += result == cudaSuccess;
        if (result == cudaSuccess) {
            calls.lastHostFree = pointer;
        }
        return result;
    }

    cudaError_t destroy_event(cudaEvent_t event) noexcept {
        const bool observed = event == calls.observedDestroyEvent;
        const auto fault = !calls.observedDestroyEvent || observed ? std::exchange(calls.nextDestroyEvent, cudaSuccess) : cudaSuccess;
        const auto result = fault == cudaSuccess ? cudaEventDestroy(event) : fault;
        calls.successfulEventDestroys += result == cudaSuccess;
        if (result == cudaSuccess) {
            calls.lastDestroyedEvent = event;
            calls.observedEventDestroys += observed;
        }
        return result;
    }

    cufftResult destroy_plan(cufftHandle plan) noexcept {
        return JuicerCuda::cufft_api().destroy(plan);
    }

    cufftResult execute_spectrum_r2c(cufftHandle plan, cufftReal* input, cufftComplex* output) noexcept {
        const auto fault = std::exchange(calls.nextSpectrumTransform, CUFFT_SUCCESS);
        return fault == CUFFT_SUCCESS ? JuicerCuda::cufft_api().execR2c(plan, input, output) : fault;
    }
} // namespace JuicerCuda::ResourceOperations
