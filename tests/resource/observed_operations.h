#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <cuda_runtime_api.h>
#include <cufft.h>
#include "Cuda/Film/DirValues.h"

namespace JuicerCuda {
    struct Resources;
}

namespace JuicerTest {
#if defined(JUICER_TEST_SEAMS)
    std::string implicit_completion_error(cudaError_t code);

    struct TableTrace {
        struct Copy {
            JuicerCuda::Resources* owner = nullptr;
            std::uint64_t epoch = 0;
            cudaStream_t stream = nullptr;
            std::string label;
            void* destination = nullptr;
            bool accepted = false;
            cudaEvent_t staging = nullptr;
            std::size_t record = 0;
        };
        struct Fence {
            JuicerCuda::Resources* owner = nullptr;
            std::uint64_t epoch = 0;
            cudaStream_t stream = nullptr;
            cudaEvent_t event = nullptr;
            bool upload = false;
            bool recorded = false;
        };
        std::vector<Copy> copies;
        std::vector<Fence> fences;
        cudaStream_t faultStream = nullptr;
        std::uint64_t faultEpoch = 0;
        std::size_t rejectCopy = 0;
        std::size_t rejectStaging = 0;
        std::size_t rejectFence = 0;
        std::string_view rejectLabel;
        bool rejectStagingQuery = false;
        bool rejectDrain = false;
        cudaEvent_t stagingQuery = nullptr;
        std::size_t queriedRecord = 0;
        bool fired = false;
        TableTrace();
        TableTrace(const TableTrace&) = delete;
        TableTrace& operator=(const TableTrace&) = delete;
        ~TableTrace();
    };
    void before_table_copy(JuicerCuda::Resources& resources, cudaStream_t stream, const char* label, void* destination);
    void before_frame_record(JuicerCuda::Resources& resources, cudaStream_t stream, cudaEvent_t event);
#endif
    struct SynchronizationFault {
        std::size_t call;
        cudaError_t code;
    };

    struct UploadTrace {
        struct Copy {
            void* destination = nullptr;
            const void* staging = nullptr;
            std::size_t bytes = 0;
            cudaStream_t stream = nullptr;
            cudaEvent_t event = nullptr;
            std::size_t record = 0;
        };
        std::array<Copy, 64> copies{};
        std::size_t count = 0;
        std::size_t rejectCopy = 0;
        std::size_t rejectRecord = 0;
        bool recording = false;
        cudaError_t drainFault = cudaSuccess;
        bool fired = false;
    };

    struct Calls {
        int dirBandSamples = JuicerCuda::kDirBandSamples;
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
        std::size_t cachedLogDevelops = 0;
        std::size_t copies = 0;
        std::size_t copyBytes = 0;
        UploadTrace* uploads = nullptr;
        std::size_t uploadWaits = 0;
        cudaEvent_t firstWait = nullptr;
        cudaEvent_t lastWait = nullptr;
        cudaError_t nextWait = cudaSuccess;
        void (*beforeUploadWait)(cudaEvent_t, void*) noexcept = nullptr;
        void* waitUser = nullptr;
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
        bool forceDedicatedGlareBlur = false;
        bool rejectMeterSource = false;
        bool nextScanDirFailure = false;
    };
    extern thread_local Calls calls;
} // namespace JuicerTest
