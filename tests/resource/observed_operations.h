#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <cuda_runtime_api.h>
#include <cufft.h>

namespace JuicerTest {
    struct SynchronizationFault {
        std::size_t call;
        cudaError_t code;
    };

    struct Calls {
        int halationBandSamples = 65536;
        unsigned imageBlockRows = 65535;
        std::array<cudaError_t, 2> meterLaunchFaults{};
        std::array<std::size_t, 2> meterLaunches{};
        cudaError_t meterCleanupWaitFault = cudaSuccess;
        cudaError_t scannerLaunchFault = cudaSuccess;
        std::string_view diffusionKernelFault;
        std::size_t uploadAllocations = 0;
        void* lastUploadAllocation = nullptr;
        cudaEvent_t lastUploadEvent = nullptr;
        void* lastHostFree = nullptr;
        cudaEvent_t lastDestroyedEvent = nullptr;
        bool forceDedicatedGlareBlur = false;
        std::size_t cachedLogDevelops = 0;
        std::size_t copies = 0;
        std::size_t copyBytes = 0;
        void (*afterGaussianCopy)(void*, std::size_t, void*) = nullptr;
        void* gaussianCopyUser = nullptr;
        cudaError_t nextCreateUploadEvent = cudaSuccess;
        cudaError_t nextFreeHost = cudaSuccess;
        cudaError_t nextDestroyEvent = cudaSuccess;
        cudaEvent_t observedDestroyEvent = nullptr;
        std::size_t observedEventDestroys = 0;
        std::size_t successfulHostFrees = 0;
        std::size_t successfulEventDestroys = 0;
        cudaError_t nextCopy = cudaSuccess;
        cudaError_t nextGrainBankCopy = cudaSuccess;
        cudaError_t nextScanErrorHostAllocation = cudaSuccess;
        cufftResult nextSpectrumTransform = CUFFT_SUCCESS;
        void (*beforeCopy)(cudaStream_t, void*) = nullptr;
        void* beforeCopyUser = nullptr;
        std::size_t scanErrorReadbacks = 0;
        cudaError_t nextRecord = cudaSuccess;
        cudaError_t nextQuery = cudaSuccess;
        cudaEvent_t failedRecordEvent = nullptr;
        cudaEvent_t queryFaultEvent = nullptr;
        bool (*deferQuery)(cudaEvent_t, void*) noexcept = nullptr;
        void* queryUser = nullptr;
        std::size_t pendingQueriesBeforeFault = 0;
        const char* lossStage = nullptr;
        cudaError_t nextSynchronization = cudaSuccess;
        void (*beforeSynchronization)(cudaStream_t, void*) = nullptr;
        void* beforeSynchronizationUser = nullptr;
        std::optional<SynchronizationFault> scheduledSynchronization;
        cudaStream_t failedStream = nullptr;
        cudaError_t streamWaitFault = cudaSuccess;
        cudaError_t nextContextSynchronization = cudaSuccess;
        std::size_t contextSynchronizations = 0;
        void (*beforeContextSynchronization)(void*) = nullptr;
        void* beforeContextSynchronizationUser = nullptr;
        std::array<cudaError_t, 2> deviceFreeFaults{};
        void* deviceFreeFaultPointer = nullptr;
        cudaError_t targetedDeviceFreeFault = cudaSuccess;
        std::size_t deviceFreeFaultIndex = 0;
        void (*beforeLastDeviceFreeFault)() noexcept = nullptr;
        void (*afterDeviceFree)(void*) = nullptr;
        std::size_t synchronizations = 0;
        std::size_t eventRecords = 0;
        cudaEvent_t lastEvent = nullptr;
        void* lastStaging = nullptr;
        bool rejectMeterSource = false;
        bool nextScanDirFailure = false;
    };
    extern thread_local Calls calls;
} // namespace JuicerTest
