#include "Cuda/Scan/PrintDevelop.h"
#include "Cuda/Scan/PrintGlare.h"
#include "Cuda/Scan/SpectralScan.h"
#include "Cuda/Film/FilmLaunchers.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <array>
#include <bit>
#include <fstream>
#include <future>
#include <numbers>
#include <optional>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "../resource/allocation_fault.h"
#include "../resource/observed_operations.h"
#include "../ffi/failure_points.h"
#include "dir_layout_observation.h"
#include "../dir/picture_probe.h"
#include "../dir/record_words.h"

#include "Cuda/Diffusion/DiffusionInternals.h"
#include "Cuda/JuicerCudaExecutor.h"
#include "Cuda/JuicerCudaFilmPayloads.h"
#include "Cuda/JuicerCudaGrainV2.h"
#include "Cuda/JuicerCudaResourceOperations.h"
#include "Cuda/ResourceManager/JuicerCudaResourceManager.h"
#include "Cuda/Resources/ResourceInternals.h"
#include "Hash.h"
#include "Logging.h"
#include "ProcessRoot.h"
#include "juicer_cuda_api.h"
#include "juicer_cuda_descriptors.h"
#include "juicer_cuda_owner.h"
#include "juicer_cuda_prepared.h"

namespace JuicerCuda {
    struct CarrierAccounting {
        static std::uint64_t id(const TrackedDeviceBuffer& buffer) {
            return buffer._reservation._recordId;
        }
        static DeviceReservationState state(const DeviceAllocationLedger& ledger, std::uint64_t id) {
            return ledger.record_state(id);
        }
    };
} // namespace JuicerCuda

#if JUICER_DIAGNOSTICS_COMPILED
namespace JuicerScannerTrace {
    bool enabled(int minLevel);
    void write(const char* tag, const std::string& msg, bool flush);
} // namespace JuicerScannerTrace

namespace JuicerTest {
    static thread_local std::string_view throwingLegacyEvent;
}

namespace JuicerLogging {
    bool enabled(int minLevel) {
        return !JuicerTest::throwingLegacyEvent.empty() || JuicerScannerTrace::enabled(minLevel);
    }

    void write(const char* tag, const std::string& msg, bool flush) {
        auto& event = JuicerTest::throwingLegacyEvent;
        if (!event.empty() && tag && std::string_view(tag) == "GRAINLIFE" && msg.starts_with(event)) {
            event = {};
            throw std::bad_alloc{};
        }
        JuicerScannerTrace::write(tag, msg, flush);
    }
} // namespace JuicerLogging
#endif

namespace JuicerTest {
    void observe_ofx_dir_bindings(const JuicerProcess::Root::PreparedCudaFrame::SpatialDirScratchView& view, bool fused);
    void observe_ofx_scanner_bindings(const JuicerProcess::Root::PreparedCudaFrame::ScannerWorkspaceView& view) noexcept;
    void observe_ofx_print_consumer() noexcept;

    enum class DirPlaneFault : std::uint8_t {
        None,
        BuildTempC,
        FinalBuildPlanes,
        FinalFilteredAndCache,
        FinalCacheR
    };

    struct DirRollbackHold {
        std::span<std::unique_ptr<float, decltype(&cudaFree)>> sparePlanes;
        std::size_t planeBytes;
        void* firstPlane = nullptr;
        void (*beforeFirstFree)(void*) = nullptr;
    };

    struct CertifiedBoundary {
        FjDirPart part{};
        FjDirStartView view{};
        std::vector<double> weights;
    };

    struct DirBindings {
        std::optional<std::uint64_t> forceSpread;
        std::uint64_t rawSpread = 0;
        unsigned finishes = 0;
        unsigned preparations = 0;
        unsigned payloads = 0;
        unsigned gaussianRequests = 0;
        bool reused = false;
        JuicerCuda::Resources* resources = nullptr;
        std::uint64_t recipe = 0;
        std::uint64_t preparedRecipe = 0;
        std::uint64_t spreadOwner = 0;
        std::uint64_t descriptor = 0;
        std::array<float, 19> weights{};
        std::array<const void*, 9> prepared{};
        std::array<const void*, 9> payload{};
        bool active = false;
        unsigned initializations = 0;
        unsigned completions = 0;
        unsigned combined = 0;
        unsigned channels = 0;
        const int* flag = nullptr;
        bool sampleFlag = false;
        int sourceBits = 0;
        int finalBits = 0;
    };

    struct DirObservation {
        DirBindings* bindings = nullptr;
        std::span<const CertifiedBoundary> certifiedBoundaries;
        std::unique_ptr<float, decltype(&cudaFree)>* pendingBlurBacking = nullptr;
        JuicerCuda::Resources* undersizeBlur = nullptr;
        struct Allocation {
            std::string_view label;
            void* pointer = nullptr;
            void* user = nullptr;
            void (*acquired)(void*) = nullptr;
            cudaError_t freeFault = cudaSuccess;
            unsigned count = 0;
            void (*beforeAllocate)(JuicerCuda::Resources&, void*) = nullptr;
        } trackedAllocation;
        FjDirStartView boundary{};
        FjDirStartView replacement{};
        std::array<JuicerCuda::DirPart, 4> boundFilters{};
        bool checkInactiveTables = false;
        bool checkedInactiveTables = false;
        std::optional<double> startSigma;
        unsigned boundaryCalls = 0;
        bool forceSequentialHalfGrid = false;
        unsigned halfGridDownsamples = 0;
        unsigned halfGridInitializedChannels = 0;
        unsigned halfGridAccumulatedChannels = 0;
        std::array<unsigned, 2> halfGridExtent{};
        cudaError_t (*halfGridFault)(cudaStream_t, void*) = nullptr;
        void* halfGridFaultUser = nullptr;
        std::string_view unavailablePlane;
        cudaError_t allocationError = cudaErrorMemoryAllocation;
        cudaError_t rollbackFreeFault = cudaSuccess;
        void* tempC = nullptr;
        const void* rawM = nullptr;
        const void* retiredGlareBlur = nullptr;
        unsigned cFrees = 0;
        unsigned mFrees = 0;
        unsigned retiredGlareFrees = 0;
        unsigned retirementRejections = 0;
        unsigned reclaimsAfterFault = 0;
        unsigned transitionReaps = 0;
        unsigned blurRetireAttempts = 0;
        void (*beforeBlurRetirement)(JuicerCuda::Resources&, void*) = nullptr;
        void* blurRetirementUser = nullptr;
        void (*beforeMRetirement)(void*) = nullptr;
        void* retirementUser = nullptr;
        void (*onHalationCarrierAllocation)(void*) = nullptr;
        void (*onDirCapacityMiss)(void*) = nullptr;
        void (*onDirBuildScratch)(void*) = nullptr;
        void* pendingHalation = nullptr;
        DirRollbackHold* dirRollbackHold = nullptr;
        void* halationCarrier = nullptr;
        std::size_t halationCarrierBytes = 0;
        const JuicerCuda::Resources* carrierOwner = nullptr;
        JuicerCuda::DeviceLedgerSnapshot carrierReservation{};
        JuicerCuda::DeviceLedgerSnapshot carrierRetirement{};
        void (*beforeScannerLaunch)(void*) = nullptr;
        void* scannerLaunchUser = nullptr;
        const void* rawY = nullptr;
        std::array<float*, 3> scannerRgb{};
        const float* glareField = nullptr;
        const float* glareBlur = nullptr;
        unsigned scannerViews = 0;
        unsigned failedAllocations = 0;
        unsigned rawAllocations = 0;
        unsigned cacheStageAllocations = 0;
        unsigned halationFilterAllocations = 0;
        unsigned finalLayouts = 0;
        unsigned builds = 0;
        unsigned fullGridWidePasses = 0;
        unsigned halfGridWidePasses = 0;
        JuicerProcess::Root::PreparedCudaFrame::SpatialDirScratchView buildScratch{};
        JuicerProcess::Root::PreparedCudaFrame::SpatialDirScratchView finalScratch{};
        int availableRawPlanes = 0;
        int availableTempPlanes = 0;
        int cachedPlanes = 0;
        unsigned cachedLogDevelops = 0;
        unsigned cameraDevelops = 0;
        cudaError_t readback = cudaSuccess;
        const JuicerCuda::Resources* capacityOwner = nullptr;
        std::size_t planeCapacityBytes = 0;
        std::array<std::size_t, 12> buildPlaneBytes{};
        std::array<std::size_t, 12> finalPlaneBytes{};
        std::array<std::vector<float>, 6> planes;
        bool rejectBlurAllocation = false;
        bool rejectBlurRetirement = false;
        bool rejectCLedgerRelease = false;
        bool cLedgerReleasePending = false;
        bool rejectMRetirement = false;
        bool rawMReissued = false;
        bool scannerViewsMatch = true;
        bool dedicatedGlareBlur = false;
        bool useNonIdentityGaussian = false;
        bool observeScannerWithoutBlur = false;
        bool observeBackingOnly = false;
        bool guardHalationCarrier = false;
        DirPlaneFault planeFault = DirPlaneFault::None;
        bool invalidBoundary = false;
        bool failAllocationOnce = false;
        bool fusedDirScanner = false;
        bool finalBuildReady = false;
    };

    constinit thread_local DirObservation* dirObservation = nullptr;

    struct ReissuedDeviceAddress {
        alignas(float) char address{};
        bool live = false;
        unsigned allocations = 0;
        unsigned frees = 0;
    };

    constinit thread_local ReissuedDeviceAddress* reissuedDeviceAddress = nullptr;

    struct TrackedAllocationFailure {
        std::string_view label;
        cudaError_t failurePeek;
        cudaError_t consumeResult;
        JuicerCuda::Resources* dirOwner = nullptr;
        unsigned peeks = 0;
        unsigned allocations = 0;
        unsigned consumes = 0;
        std::uint64_t reservedBytes = 0;
        bool dirUnpublished = false;
    };

    constinit thread_local TrackedAllocationFailure* trackedAllocationFailure = nullptr;

    cudaError_t peek_tracked_allocation_error(const char* label) {
        auto* const failure = trackedAllocationFailure;
        if (failure && failure->label == label) {
            ++failure->peeks;
            return failure->allocations == 0 ? cudaSuccess : failure->failurePeek;
        }
        return cudaPeekAtLastError();
    }

    cudaError_t consume_tracked_allocation_error(const char* label) {
        auto* const failure = trackedAllocationFailure;
        if (failure && failure->label == label) {
            ++failure->consumes;
            return failure->consumeResult;
        }
        return cudaGetLastError();
    }

    cudaError_t allocate_tracked_device(JuicerCuda::Resources& resources, void** pointer, std::size_t bytes, const char* label) {
        const std::string_view role(label ? label : "");
        if (auto* const failure = trackedAllocationFailure; failure && failure->label == role) {
            ++failure->allocations;
            if (auto* const owner = failure->dirOwner) {
                failure->reservedBytes = owner->deviceLedger->snapshot().reservedBytes;
                failure->dirUnpublished = std::async(std::launch::async, [owner] {
                                              const std::unique_lock lock(owner->m, std::try_to_lock);
                                              return lock.owns_lock() && !owner->spatialDirScratch.rawCorrectionY &&
                                                     !owner->spatialDirScratch.rawCorrectionM;
                                          }).get();
            }
            return cudaErrorMemoryAllocation;
        }
        if (dirObservation && role == "scannerScratch.blurred") {
            if (std::exchange(dirObservation->rejectBlurAllocation, false)) {
                return cudaErrorMemoryAllocation;
            }
            if (auto* const backing = dirObservation->pendingBlurBacking) {
                *pointer = backing->release();
                return cudaSuccess;
            }
        }
        if (dirObservation && role == "scatter halation filter scratch") {
            ++dirObservation->halationFilterAllocations;
        }
        if (auto* const modeled = reissuedDeviceAddress) {
            if (modeled->live) {
                return cudaErrorMemoryAllocation;
            }
            *pointer = &modeled->address;
            modeled->live = true;
            ++modeled->allocations;
            return cudaSuccess;
        }
        if (dirObservation && role.starts_with("spatial DIR ")) {
            if (auto* const hold = dirObservation->dirRollbackHold; hold && hold->beforeFirstFree) {
                if (hold->sparePlanes.empty() || hold->planeBytes != bytes) {
                    ADD_FAILURE() << "Unexpected allocation while halation is held: " << role;
                    return cudaErrorInvalidValue;
                }
                *pointer = hold->sparePlanes.front().release();
                hold->sparePlanes = hold->sparePlanes.subspan(1);
                if (!hold->firstPlane) {
                    hold->firstPlane = *pointer;
                }
                return cudaSuccess;
            }
        }
        if (dirObservation && dirObservation->trackedAllocation.label == role && dirObservation->trackedAllocation.beforeAllocate) {
            dirObservation->trackedAllocation.beforeAllocate(resources, dirObservation->trackedAllocation.user);
        }
        const bool carrier = dirObservation && role == "scatter halation dedicated carrier";
        const bool guardCarrier = carrier && dirObservation->guardHalationCarrier;
        const auto status = cudaMalloc(pointer, bytes + (guardCarrier ? sizeof(std::uint32_t) : 0));
        if (dirObservation && status == cudaSuccess) {
            if (*pointer == dirObservation->rawM && dirObservation->mFrees != 0) {
                dirObservation->rawMReissued = true;
            }
            if (carrier) {
                if (dirObservation->observeBackingOnly) {
                    dirObservation->carrierOwner = &resources;
                    dirObservation->carrierReservation = resources.deviceLedger->snapshot();
                }
                dirObservation->halationCarrier = *pointer;
                dirObservation->halationCarrierBytes = bytes;
                if (guardCarrier) {
                    EXPECT_EQ(cudaMemset(static_cast<std::byte*>(*pointer) + bytes, 0x7b, sizeof(std::uint32_t)), cudaSuccess);
                }
                if (dirObservation->onHalationCarrierAllocation) {
                    dirObservation->onHalationCarrierAllocation(dirObservation->pendingHalation);
                }
            }
        }
        return status;
    }

    bool use_dedicated_glare_blur() noexcept {
        return calls.forceDedicatedGlareBlur || (dirObservation && dirObservation->dedicatedGlareBlur);
    }

    void observe_dir_reclaim() noexcept {
        if (dirObservation) {
            ++dirObservation->transitionReaps;
        }
        if (dirObservation && (dirObservation->retirementRejections != 0 ||
                               (dirObservation->beforeBlurRetirement && dirObservation->blurRetireAttempts != 0) ||
                               ((dirObservation->trackedAllocation.pointer || dirObservation->dirRollbackHold) &&
                                dirObservation->failedAllocations != 0) ||
                               ((dirObservation->tempC || dirObservation->cacheStageAllocations != 0) &&
                                dirObservation->failedAllocations != 0 &&
                                (dirObservation->failAllocationOnce || dirObservation->rejectCLedgerRelease)))) {
            ++dirObservation->reclaimsAfterFault;
        }
    }

    struct CarrierRace {
        bool detachFirst = false;
        std::promise<void> start;
        std::future<bool> reaper;
        bool completed = false;
    };
    static thread_local CarrierRace* carrierRace = nullptr;

    void observe_carrier_transfer(bool detached) noexcept {
        if (carrierRace && carrierRace->detachFirst == detached) {
            auto& race = *std::exchange(carrierRace, nullptr);
            try {
                race.start.set_value();
                race.completed = race.reaper.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
            } catch (...) {
                race.completed = false;
            }
        }
    }

    void before_owned_retire_poll(JuicerCuda::Resources& resources, const void* pointer, const char* label) noexcept {
        if (dirObservation && dirObservation->beforeBlurRetirement && dirObservation->retiredGlareBlur == pointer && label &&
            (std::string_view(label) == "scannerScratch.blurred" || std::string_view(label) == "optics scratch") &&
            ++dirObservation->blurRetireAttempts == 1) {
            dirObservation->beforeBlurRetirement(resources, dirObservation->blurRetirementUser);
        }
    }

    void observe_scanner_workspace(const JuicerProcess::Root::PreparedCudaFrame::ScannerWorkspaceView& view) noexcept {
        observe_ofx_scanner_bindings(view);
        if (dirObservation && (view.glareBlur || (view.active && dirObservation->observeScannerWithoutBlur))) {
            const std::array rgb{view.rgbR, view.rgbG, view.rgbB};
            if (dirObservation->scannerViews++ == 0) {
                dirObservation->glareField = view.tmp;
                dirObservation->glareBlur = view.glareBlur;
                dirObservation->scannerRgb = rgb;
            } else if (view.tmp != dirObservation->glareField || view.glareBlur != dirObservation->glareBlur ||
                       rgb != dirObservation->scannerRgb) {
                dirObservation->scannerViewsMatch = false;
            }
            if (dirObservation->builds > 0) {
                if (const auto before = std::exchange(dirObservation->beforeScannerLaunch, nullptr)) {
                    before(dirObservation->scannerLaunchUser);
                }
            }
        }
    }

    void observe_dir_allocation(const char* label, void* pointer) noexcept {
        if (dirObservation) {
            auto& tracked = dirObservation->trackedAllocation;
            if (tracked.label == label && ++tracked.count == 1) {
                tracked.pointer = pointer;
                if (tracked.freeFault != cudaSuccess) {
                    calls.deviceFreeFaultPointer = pointer;
                    calls.targetedDeviceFreeFault = tracked.freeFault;
                }
                if (tracked.acquired) {
                    tracked.acquired(tracked.user);
                }
            }
            if (std::string_view(label) == "spatial DIR filterTempC") {
                dirObservation->tempC = pointer;
            } else if (std::string_view(label) == "spatial DIR rawCorrectionM") {
                dirObservation->rawM = pointer;
                dirObservation->rawMReissued = false;
            } else if (std::string_view(label) == "spatial DIR rawCorrectionY") {
                dirObservation->rawY = pointer;
            }
        }
    }

    bool reject_dir_retirement_reservation(const char* label) noexcept {
        if (dirObservation && std::string_view(label) == "scannerScratch.blurred growth" &&
            std::exchange(dirObservation->rejectBlurRetirement, false)) {
            ++dirObservation->retirementRejections;
            return true;
        }
        if (dirObservation && dirObservation->rejectMRetirement &&
            std::string_view(label) == "spatial DIR unused rawCorrectionM") {
            ++dirObservation->retirementRejections;
            if (dirObservation->beforeMRetirement) {
                dirObservation->beforeMRetirement(dirObservation->retirementUser);
            }
            return true;
        }
        return false;
    }

    void before_capture_workspace_binding(const JuicerProcess::Root::PreparedCudaFrame& frame) noexcept {
        if (dirObservation && dirObservation->checkInactiveTables) {
            const auto print = frame.print_resources();
            const auto grain = frame.legacy_grain_resources();
            const auto focused = frame.focused_resources();
            EXPECT_TRUE(focused.active);
            EXPECT_FALSE(print.active || print.preflashActive || print.mainIlluminant || print.preflashIlluminant);
            const auto& density = print.filmDensityTables;
            EXPECT_FALSE(density.epsC || density.epsM || density.epsY || density.baseDensityMin);
            for (const auto& curve : {print.printSensC, print.printSensM, print.printSensY, print.printDcC, print.printDcM, print.printDcY}) {
                EXPECT_FALSE(curve.x || curve.y);
            }
            for (int i = 0; i < 3; ++i) {
                EXPECT_FALSE(focused.film.dir.shares[i] || focused.film.dir.hold[i] || focused.film.dir.scale[i]);
            }
            EXPECT_FALSE(grain.active || grain.staticNoise.stbn || grain.staticNoise.wangTiles || grain.staticNoise.wangLut);
            EXPECT_FALSE(focused.outputGamutCmax || focused.outputGamutTransform);
            dirObservation->checkedInactiveTables = true;
        }
        if (dirObservation && dirObservation->undersizeBlur) {
            auto& capacity = dirObservation->undersizeBlur->scannerScratch.blurredCapacityElements;
            if (capacity > 0) {
                --capacity;
            }
        }
    }

    cudaError_t spatial_dir_allocation_fault(const char* label) noexcept {
        if (!dirObservation) {
            return cudaSuccess;
        }
        const std::string_view plane(label);
        if (dirObservation->unavailablePlane == plane) {
            ++dirObservation->failedAllocations;
            if (dirObservation->onDirCapacityMiss) {
                dirObservation->onDirCapacityMiss(dirObservation->pendingHalation);
            }
            if (dirObservation->failAllocationOnce) {
                dirObservation->unavailablePlane = {};
            }
            if (dirObservation->rollbackFreeFault != cudaSuccess &&
                (!dirObservation->tempC || plane.starts_with("retained spatial DIR final logRaw"))) {
                calls.deviceFreeFaultIndex = 0;
                calls.deviceFreeFaults = {dirObservation->rollbackFreeFault, cudaSuccess};
            }
            return dirObservation->allocationError;
        }
        dirObservation->rawAllocations += plane.starts_with("spatial DIR rawCorrection");
        dirObservation->cacheStageAllocations += plane.starts_with("retained spatial DIR final logRaw");
        return cudaSuccess;
    }

    void adjust_dir_scratch_view(JuicerProcess::Root::PreparedCudaFrame::SpatialDirScratchView& scratch) noexcept {
        if (!dirObservation) {
            return;
        }
        if (dirObservation->capacityOwner) {
            // This witness renders serially under NativeCall. Reject a bad view
            // before a kernel can touch an undersized plane.
            const auto& records = dirObservation->capacityOwner->deviceAllocationRecords;
            auto& sizes = dirObservation->builds == 0 ? dirObservation->buildPlaneBytes : dirObservation->finalPlaneBytes;
            const std::array planes{scratch.rawCorrectionY, scratch.rawCorrectionM, scratch.rawCorrectionC, scratch.filteredCorrectionY, scratch.filteredCorrectionM, scratch.filteredCorrectionC, scratch.filterTemp, scratch.filterTempM, scratch.filterTempC, scratch.logRawB, scratch.logRawG, scratch.logRawR};
            for (std::size_t index = 0; index < planes.size(); ++index) {
                if (!planes[index]) {
                    continue;
                }
                const auto record = records.find(planes[index]);
                sizes[index] = record == records.end() ? 0 : record->second.bytes();
                if (sizes[index] != dirObservation->planeCapacityBytes) {
                    scratch.filteredCorrectionY = nullptr;
                }
            }
        }
        if (dirObservation->builds == 0) {
            dirObservation->buildScratch = scratch;
            if (dirObservation->onDirBuildScratch) {
                dirObservation->onDirBuildScratch(dirObservation->pendingHalation);
            }
            if (dirObservation->planeFault == DirPlaneFault::BuildTempC) {
                scratch.filterTempC = nullptr;
            }
            return;
        }
        switch (dirObservation->planeFault) {
            case DirPlaneFault::FinalBuildPlanes:
                scratch.rawCorrectionY = scratch.rawCorrectionM = scratch.rawCorrectionC = nullptr;
                scratch.filterTemp = scratch.filterTempM = scratch.filterTempC = nullptr;
                break;
            case DirPlaneFault::FinalFilteredAndCache:
                scratch.filteredCorrectionY = nullptr;
                scratch.logRawR = nullptr;
                break;
            case DirPlaneFault::FinalCacheR:
                scratch.logRawR = nullptr;
                break;
            case DirPlaneFault::None:
            case DirPlaneFault::BuildTempC:
                break;
        }
    }

    static DirBindings* dir_bindings() noexcept {
        return dirObservation ? dirObservation->bindings : nullptr;
    }

    std::uint64_t dir_spread_finish(std::uint64_t raw) noexcept {
        if (auto* const binding = dir_bindings()) {
            ++binding->finishes;
            binding->rawSpread = binding->forceSpread.value_or(raw);
            return binding->rawSpread;
        }
        return raw;
    }

    void observe_dir_resources(JuicerCuda::Resources& resources, bool reused) noexcept {
        if (auto* const binding = dir_bindings()) {
            ++binding->preparations;
            binding->resources = &resources;
            binding->reused = reused;
        }
    }

    void observe_dir_payload(const JuicerCuda::FilmPayloadInput& input, const JuicerCuda::FilmPreparedView& prepared, const JuicerCuda::FilmPayloadPack& payload) noexcept {
        if (auto* const binding = dir_bindings()) {
            ++binding->payloads;
            binding->recipe = input.dirHash;
            binding->preparedRecipe = prepared.dirCouplersHash;
            const auto& film = payload.filmDevelop;
            binding->active = film.dir.active != 0;
            for (std::size_t i = 0; i < 3; ++i) {
                binding->prepared[i] = prepared.dir.shares[i];
                binding->prepared[3 + i] = prepared.dir.scale[i];
                binding->prepared[6 + i] = prepared.dir.hold[i];
                binding->payload[i] = film.dir.shares[i];
                binding->payload[3 + i] = film.dir.scale[i];
                binding->payload[6 + i] = film.dir.hold[i];
            }
        }
    }

    static void sample_dir_flag(const int* flag, cudaStream_t stream, int& bits) {
        ASSERT_NE(flag, nullptr);
        ASSERT_EQ(cudaMemcpyAsync(&bits, flag, sizeof(bits), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }

    void observe_dir_initialization(const int* flag, cudaStream_t stream) {
        if (auto* const binding = dir_bindings()) {
            ++binding->initializations;
            binding->flag = flag;
            if (binding->sampleFlag) {
                int bits = -1;
                sample_dir_flag(flag, stream, bits);
                EXPECT_EQ(bits, 0);
            }
        }
    }

    void observe_dir_source(const int* flag, int channel, cudaStream_t stream) {
        if (auto* const binding = dir_bindings()) {
            if (channel < 0) {
                ++binding->combined;
            } else {
                binding->channels |= 1U << channel;
            }
            EXPECT_EQ(binding->initializations, 1U);
            EXPECT_NE(flag, nullptr);
            EXPECT_EQ(flag, binding->flag);
            if (binding->sampleFlag && flag) {
                // Before filtering, development or even the next streamed channel.
                int bits = 0;
                sample_dir_flag(flag, stream, bits);
                if (channel == 0) {
                    EXPECT_EQ(bits, 0);
                } else if (channel <= 1) {
                    binding->sourceBits = bits;
                } else {
                    EXPECT_EQ(bits, binding->sourceBits);
                }
            }
        }
    }

    void observe_dir_completion(const int* flag, cudaStream_t stream) {
        if (auto* const binding = dir_bindings()) {
            ++binding->completions;
            EXPECT_EQ(flag, binding->flag);
            if (binding->sampleFlag) {
                sample_dir_flag(flag, stream, binding->finalBits);
            }
        }
    }

    void observe_dir_build(const Spektrafilm::SpatialDirDescriptor& descriptor, std::uint64_t boundHash, const JuicerCuda::SpatialDirBuildRequest& request) noexcept {
        if (auto* const binding = dir_bindings()) {
            binding->spreadOwner = descriptor.dirRecipeHash;
            binding->descriptor = boundHash;
            std::copy_n(request.parts[0].weights, 19, binding->weights.begin());
        }
        if (dirObservation) {
            ++dirObservation->builds;
            std::ranges::copy(request.parts, dirObservation->boundFilters.begin());
        }
    }

    void observe_camera_exposure_develop(bool cachedLogBgr) noexcept {
        calls.cachedLogDevelops += cachedLogBgr;
        if (dirObservation) {
            if (cachedLogBgr) {
                ++dirObservation->cachedLogDevelops;
            } else {
                ++dirObservation->cameraDevelops;
            }
        }
    }

    void observe_wide_receiver(DirScratchCapacity capacity, DirGrid grid) noexcept {
        if (!dirObservation) {
            return;
        }
        auto& observation = *dirObservation;
        if (grid == DirGrid::Half) {
            ++observation.halfGridWidePasses;
        } else {
            ++observation.fullGridWidePasses;
        }
        observation.availableRawPlanes = capacity.rawPlanes;
        observation.availableTempPlanes = capacity.tempPlanes;
    }

    bool force_sequential_half_grid() noexcept {
        return dirObservation && dirObservation->forceSequentialHalfGrid;
    }

    cudaError_t after_half_grid_downsample(dim3 grid, bool initialize, cudaStream_t stream) noexcept {
        if (!dirObservation) {
            return cudaSuccess;
        }
        auto& observation = *dirObservation;
        ++observation.halfGridDownsamples;
        observation.halfGridExtent = {grid.x, grid.y};
        if (initialize) {
            observation.halfGridInitializedChannels += grid.z;
        } else {
            observation.halfGridAccumulatedChannels += grid.z;
        }
        return observation.halfGridFault
                   ? observation.halfGridFault(stream, observation.halfGridFaultUser)
                   : cudaSuccess;
    }

    void observe_dir_final(const JuicerProcess::Root::PreparedCudaFrame::SpatialDirScratchView& scratch,
                           int width,
                           int height,
                           cudaStream_t stream,
                           bool fused) {
        observe_ofx_dir_bindings(scratch, fused);
        if (!dirObservation) {
            return;
        }
        auto& observation = *dirObservation;
        ++observation.finalLayouts;
        observation.fusedDirScanner = fused;
        observation.finalScratch = scratch;
        observation.cachedPlanes = scratch.planeRoles.cachedLogRawPlanes;
        observation.finalBuildReady = scratch.buildReady;
        if (observation.observeBackingOnly) {
            return;
        }
        const std::array planes{scratch.filteredCorrectionY, scratch.filteredCorrectionM, scratch.filteredCorrectionC, scratch.logRawB, scratch.logRawG, scratch.logRawR};
        for (std::size_t channel = 0; channel < planes.size(); ++channel) {
            if (!planes[channel]) {
                continue;
            }
            auto& host = observation.planes[channel];
            host.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
            observation.readback = cudaMemcpyAsync(host.data(), planes[channel], host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
            if (observation.readback != cudaSuccess) {
                break;
            }
        }
        // The scanner may alias the correction planes immediately after this stage.
        const auto synchronized = cudaStreamSynchronize(stream);
        if (observation.readback == cudaSuccess) {
            observation.readback = synchronized;
        }
    }

    constinit thread_local decltype(&cudaGetDriverEntryPointByVersion) diffusionContextLookup = nullptr;

    enum class PrintSubmission : std::uint8_t {
        Exposure,
        DiffusionLoad,
        DiffusionCrop,
        Paper,
        Continuation,
        DevelopAndScan
    };

    struct PrintLaunch {
        PrintSubmission stage{};
        cudaStream_t stream{};
        std::array<const float*, 3> planes{};
        std::size_t stride{};
    };

    struct PrintLaunches {
        std::array<PrintLaunch, 8> entries{};
        std::size_t count{};
        float* exposureSamples = nullptr;
        std::size_t width{};
        std::size_t height{};
        cudaError_t sampleStatus = cudaSuccess;

        void append(PrintLaunch launch) noexcept {
            if (count < entries.size()) {
                entries[count] = launch;
            }
            ++count;
        }
    };

    constinit thread_local PrintLaunches* printLaunches = nullptr;

    void observe_print_continuation(cudaStream_t stream) noexcept {
        observe_ofx_print_consumer();
        if (printLaunches) {
            printLaunches->append({PrintSubmission::Continuation, stream});
        }
    }

    void observe_print_develop_and_scan(cudaStream_t stream) noexcept {
        observe_ofx_print_consumer();
        if (printLaunches) {
            printLaunches->append({PrintSubmission::DevelopAndScan, stream});
        }
    }

    void observe_enlarger_exposure(JuicerCuda::EnlargerPrintLinearExposurePlanes planes, cudaStream_t stream) noexcept {
        if (printLaunches) {
            printLaunches->append({PrintSubmission::Exposure, stream, {planes.redSensitiveCForming, planes.greenSensitiveMForming, planes.blueSensitiveYForming}, planes.rowStrideFloats});
        }
    }

    void observe_diffusion_tile_load(const float* input, std::size_t stride, cudaStream_t stream) noexcept {
        if (printLaunches) {
            auto& launches = *printLaunches;
            // This fixture submits one load/crop pair per channel after exposure.
            const auto channel = launches.count / 2;
            launches.append({PrintSubmission::DiffusionLoad, stream, {input}, stride});
            if (launches.exposureSamples && channel < 3 && stride >= launches.width && launches.sampleStatus == cudaSuccess) {
                // Queue a read of the actual input before diffusion can recycle its plane.
                const auto rowBytes = launches.width * sizeof(float);
                auto* const samples = launches.exposureSamples + channel * launches.width * launches.height;
                launches.sampleStatus = cudaMemcpy2DAsync(samples, rowBytes, input, stride * sizeof(float), rowBytes, launches.height, cudaMemcpyDeviceToHost, stream);
            }
        }
    }

    void observe_diffusion_tile_crop(const float* input, const float* output, std::size_t stride, cudaStream_t stream) noexcept {
        if (printLaunches) {
            printLaunches->append({PrintSubmission::DiffusionCrop, stream, {input, output}, stride});
        }
    }

    void observe_paper_development(JuicerCuda::EnlargerPrintLinearExposurePlanes planes, cudaStream_t stream) noexcept {
        observe_ofx_print_consumer();
        if (printLaunches) {
            printLaunches->append({PrintSubmission::Paper, stream, {planes.redSensitiveCForming, planes.greenSensitiveMForming, planes.blueSensitiveYForming}, planes.rowStrideFloats});
        }
    }
} // namespace JuicerTest

namespace JuicerProcess::TestSupport {
    class RootLifetimeObserver {
    public:
        static void check_other_epoch(FjCuda* owner, const JuicerCuda::Resources& current, auto&& detect) {
            // Same context, different epoch. These sentinels never submit GPU work.
            const Root::ContextCudaResourceKey key{current.ownerContextKey, current.contextEpoch + 1};
            const auto frameOwner = std::make_shared<JuicerCuda::Resources>(current.ownerContextKey, current.contextEpoch + 1, current.deviceLedger);
            const auto grainOwner = std::make_shared<JuicerCuda::Resources>(current.ownerContextKey, current.contextEpoch + 1, current.deviceLedger);
            frameOwner->filmComplete = frameOwner->outputGamutComplete = true;
            frameOwner->printFilmDensityComplete = frameOwner->printProfileComplete = true;
            frameOwner->printMainComplete = frameOwner->printPreflashComplete = true;
            for (auto& boundary : frameOwner->dirStarts) {
                boundary.complete = true;
            }
            grainOwner->noiseComplete = true;
            {
                const JuicerCuda::NativeCall call(owner);
                auto& map = call.root()._cudaContextResources;
                const auto [entry, inserted] = map.try_emplace(key);
                ASSERT_TRUE(inserted);
                entry->second.frameOwner = frameOwner;
                entry->second.grainOwner = grainOwner;
            }
            detect();
            const JuicerCuda::NativeCall call(owner);
            EXPECT_EQ(call.root()._cudaContextResources.erase(key), 1U);
            EXPECT_TRUE(frameOwner->filmComplete && frameOwner->outputGamutComplete && frameOwner->printFilmDensityComplete &&
                        frameOwner->printProfileComplete && frameOwner->printMainComplete && frameOwner->printPreflashComplete && grainOwner->noiseComplete);
            for (const auto& boundary : frameOwner->dirStarts) {
                EXPECT_TRUE(boundary.complete);
            }
        }

        static bool retire_context(Root& root, const JuicerCuda::ResourceManager::DeviceContextKey& key, JuicerCuda::Failure& failure) {
            return root.retire_cuda_context(key, false, failure, nullptr);
        }
    };
} // namespace JuicerProcess::TestSupport

namespace {
    struct StreamWork {
        std::mutex mutex;
        std::condition_variable wake;
        bool allowed = false;
        std::atomic<bool> finished{false};
        std::atomic<bool> entered{false};
        std::atomic<bool> timedOut{false};
        bool queued = false;
        unsigned queries = 0;
        cudaStream_t stream = nullptr;
        bool cancel = false;
        bool implicit = false;

        void release() {
            {
                const std::lock_guard lock(mutex);
                allowed = true;
            }
            wake.notify_all();
        }

        StreamWork() = default;
        StreamWork(const StreamWork&) = delete;
        StreamWork& operator=(const StreamWork&) = delete;
        ~StreamWork() {
            release();
            (void)cudaStreamSynchronize(stream);
        }

        static void CUDART_CB finish(void* user) {
            auto& work = *static_cast<StreamWork*>(user);
            std::unique_lock lock(work.mutex);
            work.entered.store(true);
            work.wake.notify_all();
            const bool released = work.wake.wait_for(lock, std::chrono::seconds(10), [&] {
                return work.allowed;
            });
            work.timedOut.store(!released);
            work.finished.store(released);
        }

        static std::uint32_t before_scan(void* user) {
            auto& work = *static_cast<StreamWork*>(user);
            if (++work.queries == 2) {
                work.queued = cudaLaunchHostFunc(work.stream, finish, &work) == cudaSuccess;
                EXPECT_TRUE(work.queued);
            }
            return work.cancel && work.queries == 3 ? FJ_ABORT_REQUESTED : FJ_ABORT_CONTINUE;
        }

        bool wait_until_entered() {
            std::unique_lock lock(mutex);
            return wake.wait_for(lock, std::chrono::seconds(2), [&] {
                return entered.load();
            });
        }

        static std::uint32_t after_scan(void* user) {
            auto& work = *static_cast<StreamWork*>(user);
            if (++work.queries != 3) {
                return FJ_ABORT_CONTINUE;
            }
            EXPECT_EQ(cudaLaunchHostFunc(work.stream, finish, &work), cudaSuccess);
            if (work.implicit) {
                JuicerTest::calls.beforeSynchronization = [](cudaStream_t, void* user) {
                    static_cast<StreamWork*>(user)->release();
                };
                JuicerTest::calls.beforeSynchronizationUser = &work;
            }
            return work.cancel ? FJ_ABORT_REQUESTED : FJ_ABORT_CONTINUE;
        }
    };

    constexpr std::array kGaussianA{0.25F, 0.5F, 0.25F};
    constexpr std::array kGaussianB{0.125F, 0.75F, 0.125F};

    struct GaussianObservations {
        struct Launch {
            void* stream = nullptr;
            const float* weights = nullptr;
        };
        JuicerCuda::Resources* resources = nullptr;
        std::array<void*, 3> candidates{};
        std::array<unsigned, 3> frees{};
        std::map<void*, std::size_t> liveWeights;
        std::vector<Launch> launches;
        std::size_t uploads = 0;
        bool observeOverlap = false;

        static void copied(void* pointer, std::size_t bytes, void* user) {
            auto& probe = *static_cast<GaussianObservations*>(user);
            EXPECT_TRUE(probe.liveWeights.emplace(pointer, bytes).second);
            if (probe.observeOverlap) {
                probe.candidates.at(probe.uploads++) = pointer;
            }
        }

        void freed(void* pointer) {
            liveWeights.erase(pointer);
            for (std::size_t index = 0; index < candidates.size(); ++index) {
                if (candidates[index] == pointer) {
                    ++frees[index];
                }
            }
        }
    };

    thread_local GaussianObservations* gaussianObservations = nullptr;

    struct ObserveGaussians {
        explicit ObserveGaussians(GaussianObservations& probe) {
            gaussianObservations = &probe;
            JuicerTest::calls.afterDeviceFree = [](void* pointer) {
                gaussianObservations->freed(pointer);
            };
            JuicerTest::calls.afterGaussianCopy = GaussianObservations::copied;
            JuicerTest::calls.gaussianCopyUser = &probe;
        }
        ObserveGaussians(const ObserveGaussians&) = delete;
        ObserveGaussians& operator=(const ObserveGaussians&) = delete;
        ~ObserveGaussians() {
            gaussianObservations = nullptr;
            JuicerTest::calls.afterDeviceFree = nullptr;
            JuicerTest::calls.afterGaussianCopy = nullptr;
            JuicerTest::calls.gaussianCopyUser = nullptr;
        }
    };

    enum class AllocationFault : std::uint8_t {
        Recovered,
        Detached,
        ProducerLoss,
        SecondaryLoss
    };

    struct AllocationRetirement {
        struct Record {
            void* pointer;
            const JuicerCuda::TrackedDeviceBuffer* buffer;
            std::uint64_t chargedBytes;
            unsigned physicalAttempts = 0;
            unsigned physicalFrees = 0;
            unsigned ledgerAttempts = 0;
            unsigned ledgerReleases = 0;
            unsigned drainVisits = 0;
            unsigned invalidations = 0;
        };
        struct GateRelease {
            const FjCuda* owner;
            FjCudaContext context;
            unsigned observations = 0;
            bool gateHeld = false;
            bool retryReleased = false;
            std::optional<bool> epochAccepted = std::nullopt;
        };

        AllocationFault fault;
        bool armed = true;
        std::vector<Record> records;
        unsigned adoptionRejections = 0;
        unsigned removedRegistrations = 0;
        std::shared_ptr<JuicerCuda::DeviceAllocationLedger> ledger;
        std::uint64_t chargesAtRemoval = 0;
        std::uint64_t recordsAtRemoval = 0;
        std::promise<void>* barrier = nullptr;
        StreamWork* producer = nullptr;
        unsigned producerWaits = 0;
        std::optional<GateRelease> gateRelease;

        explicit AllocationRetirement(AllocationFault selected) : fault(selected) {
            records.reserve(5);
        }
    };

    thread_local AllocationRetirement* observedAllocations = nullptr;

    struct ObserveAllocations {
        explicit ObserveAllocations(AllocationRetirement& retirement) {
            observedAllocations = &retirement;
        }
        ObserveAllocations(const ObserveAllocations&) = delete;
        ObserveAllocations& operator=(const ObserveAllocations&) = delete;
        ~ObserveAllocations() {
            observedAllocations = nullptr;
        }
    };
} // namespace

namespace JuicerTest {
    void observe_gaussian_frame_use(JuicerCuda::Resources& resources) {
        if (gaussianObservations) {
            gaussianObservations->resources = &resources;
        }
    }

    void observe_scanner_lens_weights(void* stream, const float* weights) {
        if (gaussianObservations && weights) {
            gaussianObservations->launches.push_back({stream, weights});
        }
    }

    cudaError_t frame_retire_record_fault(void* pointer, const JuicerCuda::TrackedDeviceBuffer& allocation) {
        if (!observedAllocations || !observedAllocations->armed) {
            return cudaSuccess;
        }
        auto& observed = *observedAllocations;
        if (observed.fault != AllocationFault::Detached && !observed.records.empty()) {
            return cudaSuccess;
        }
        observed.records.push_back({pointer, &allocation, allocation.bytes()});
        if (observed.producer) {
            calls.beforeSynchronization = [](cudaStream_t stream, void* user) {
                auto& retirement = *static_cast<AllocationRetirement*>(user);
                auto& producer = *retirement.producer;
                ++retirement.producerWaits;
                EXPECT_EQ(stream, producer.stream);
                EXPECT_FALSE(producer.finished.load());
                if (retirement.fault == AllocationFault::Recovered && stream == producer.stream) {
                    producer.release();
                }
            };
            calls.beforeSynchronizationUser = &observed;
        }
        if (observed.fault == AllocationFault::ProducerLoss) {
            // These operations are local to the thread that submitted the work.
            calls.failedStream = cudaStreamPerThread;
            calls.streamWaitFault = cudaErrorContextIsDestroyed;
        }
        if (observed.fault == AllocationFault::SecondaryLoss) {
            calls.nextDestroyEvent = cudaErrorContextIsDestroyed;
        }
        return cudaErrorInvalidResourceHandle;
    }

    bool reject_frame_adoption() noexcept {
        if (!observedAllocations || !observedAllocations->armed || observedAllocations->fault == AllocationFault::Recovered) {
            return false;
        }
        ++observedAllocations->adoptionRejections;
        return true;
    }

    bool reject_frame_ledger_release(const JuicerCuda::TrackedDeviceBuffer& allocation) noexcept {
        if (dirObservation && std::exchange(dirObservation->cLedgerReleasePending, false)) {
            return true;
        }
        if (!observedAllocations) {
            return false;
        }
        auto& observed = *observedAllocations;
        const auto found = std::ranges::find(observed.records, &allocation, &AllocationRetirement::Record::buffer);
        if (found == observed.records.end()) {
            return false;
        }
        ++found->ledgerAttempts;
        return observed.armed && observed.fault == AllocationFault::Detached && found == observed.records.begin() + 1;
    }

    void frame_ledger_released(const JuicerCuda::TrackedDeviceBuffer& allocation) noexcept {
        if (observedAllocations) {
            auto& records = observedAllocations->records;
            const auto record = std::ranges::find(records, &allocation, &AllocationRetirement::Record::buffer);
            if (record != records.end()) {
                ++record->ledgerReleases;
            }
        }
    }

    cudaError_t free_frame_device(void* pointer, cudaError_t (*freeDevice)(void*)) {
        if (auto* const modeled = reissuedDeviceAddress; modeled && pointer == &modeled->address) {
            if (!std::exchange(modeled->live, false)) {
                return cudaErrorInvalidValue;
            }
            ++modeled->frees;
            return cudaSuccess;
        }
        if (dirObservation) {
            if (auto* const hold = dirObservation->dirRollbackHold; hold && pointer == hold->firstPlane) {
                if (const auto before = std::exchange(hold->beforeFirstFree, nullptr)) {
                    before(dirObservation->pendingHalation);
                }
            }
        }
        if (dirObservation && dirObservation->carrierOwner && pointer == dirObservation->halationCarrier) {
            dirObservation->carrierRetirement = dirObservation->carrierOwner->deviceLedger->snapshot();
        }
        if (dirObservation && pointer == dirObservation->retiredGlareBlur) {
            const auto result = freeDevice(pointer);
            dirObservation->retiredGlareFrees += result == cudaSuccess;
            return result;
        }
        if (dirObservation && pointer == dirObservation->rawM && !dirObservation->rawMReissued) {
            const auto result = freeDevice(pointer);
            dirObservation->mFrees += result == cudaSuccess;
            return result;
        }
        if (dirObservation && pointer == dirObservation->tempC) {
            if (const auto fault = std::exchange(dirObservation->rollbackFreeFault, cudaSuccess); fault != cudaSuccess) {
                return fault;
            }
            const auto result = freeDevice(pointer);
            if (result == cudaSuccess) {
                ++dirObservation->cFrees;
                dirObservation->cLedgerReleasePending = std::exchange(dirObservation->rejectCLedgerRelease, false);
            }
            return result;
        }
        if (!observedAllocations) {
            return freeDevice(pointer);
        }
        auto& observed = *observedAllocations;
        const auto found = std::ranges::find(observed.records, pointer, &AllocationRetirement::Record::pointer);
        if (found == observed.records.end()) {
            return freeDevice(pointer);
        }
        ++found->physicalAttempts;
        if (observed.fault == AllocationFault::Recovered && observed.producer) {
            // Sample before cudaFree can synchronize outstanding producer work.
            const bool completed = observed.producer->finished.load();
            EXPECT_TRUE(completed) << "producer must complete before the first physical free";
            if (!completed) {
                observed.producer->release();
            }
        }
        if (observed.armed && found == observed.records.begin() &&
            (observed.fault == AllocationFault::Detached ||
             (observed.fault == AllocationFault::SecondaryLoss && found->physicalAttempts == 1))) {
            return cudaErrorInvalidValue;
        }
        const auto status = freeDevice(pointer);
        found->physicalFrees += status == cudaSuccess;
        return status;
    }

    void visit_detached_frame_allocation(const JuicerCuda::Resources& resources, void* pointer, const JuicerCuda::TrackedDeviceBuffer& allocation, bool invalidating) {
        if (!observedAllocations) {
            return;
        }
        auto& observed = *observedAllocations;
        const auto found = std::ranges::find(observed.records, pointer, &AllocationRetirement::Record::pointer);
        if (found == observed.records.end()) {
            ADD_FAILURE() << "unexpected detached frame allocation";
            return;
        }
        observed.ledger = resources.deviceLedger;
        EXPECT_EQ(&allocation, found->buffer);
        EXPECT_EQ(allocation.bytes(), invalidating ? 0U : found->chargedBytes);
        if (invalidating) {
            ++found->invalidations;
        } else {
            ++found->drainVisits;
        }
    }

    void removed_frame_registration(const JuicerCuda::Resources& resources) {
        if (observedAllocations) {
            auto& observed = *observedAllocations;
            ++observed.removedRegistrations;
            observed.chargesAtRemoval = resources.deviceLedger->snapshot().chargedBytes;
            observed.recordsAtRemoval = resources.deviceLedger->record_count_for_context(resources.ownerContextKey, resources.contextEpoch);
            EXPECT_TRUE(resources.frameDeviceAllocations.empty());
        }
    }

    void before_native_gate_release(const FjCuda* owner, bool gateHeld) noexcept {
        if (!observedAllocations || !observedAllocations->armed ||
            !observedAllocations->gateRelease || observedAllocations->records.empty()) {
            return;
        }
        auto& release = *observedAllocations->gateRelease;
        if (owner != release.owner) {
            return;
        }
        ++release.observations;
        release.gateHeld = gateHeld;
        const auto& record = observedAllocations->records.front();
        release.retryReleased = record.physicalAttempts == 2 && record.physicalFrees == 1 && record.ledgerReleases == 1;
        try {
            const auto& context = release.context;
            release.epochAccepted = JuicerCuda::ResourceManager::registry_accepts_epoch(
                {context.device_id, reinterpret_cast<void*>(context.context)}, context.epoch);
        } catch (...) {
            release.epochAccepted.reset();
        }
    }

    struct FrameUseWaitObservation {
        cudaStream_t stream = nullptr;
        cudaEvent_t event = nullptr;
        unsigned successfulWaits = 0;
        cudaError_t fault = cudaSuccess;
        bool fired = false;
        cudaEvent_t secondProducer = nullptr;
        unsigned secondWaits = 0;
    };

    constinit thread_local FrameUseWaitObservation frameUseWait{};

    cudaError_t stream_wait_for_frame_use(cudaStream_t stream, cudaEvent_t event) noexcept {
        if (stream == frameUseWait.stream && event == frameUseWait.event && frameUseWait.fault != cudaSuccess) {
            frameUseWait.fired = true;
            return std::exchange(frameUseWait.fault, cudaSuccess);
        }
        const auto result = cudaStreamWaitEvent(stream, event, 0);
        if (result == cudaSuccess && stream == frameUseWait.stream && event == frameUseWait.event) {
            ++frameUseWait.successfulWaits;
        }
        if (result == cudaSuccess && stream == frameUseWait.stream && event == frameUseWait.secondProducer) {
            ++frameUseWait.secondWaits;
        }
        return result;
    }

    void before_frame_use_wait() {
        if (observedAllocations && observedAllocations->barrier) {
            std::exchange(observedAllocations->barrier, nullptr)->set_value();
        }
    }
} // namespace JuicerTest

namespace {
    constexpr int kWidth = 8;
    constexpr int kHeight = 6;
    constexpr int kPitch = kWidth * 4 + 3;
    constexpr float kCanary = -9.F;
    constexpr std::array kFilmDensity{0.25F, 0.5F, 0.75F};
    constexpr std::array kPaperDensity{0.4F, 0.25F, 0.6F};
    constexpr std::array kDirStrength{0.25F, 0.5F, 0.75F};
    constexpr std::array kRadiusTwoUnsharpTaps{0.0625F, 0.25F, 0.375F, 0.25F, 0.0625F};
    constexpr float kRadiusTwoUnsharpSigma = 0.75F;
    constexpr float kFilmSlope = 0.125F;
    constexpr float kPaperSlope = 0.0625F;
    constexpr std::array kD50{0.96422F, 1.F, 0.82521F};
    constexpr std::array kD65{0.95047F, 1.F, 1.08883F};
    constexpr std::array kIdentity{1.F, 0.F, 0.F, 0.F, 1.F, 0.F, 0.F, 0.F, 1.F};
    constexpr float kGlare = 4.F;
    constexpr std::size_t kArea = std::size_t{kWidth} * kHeight;
    constexpr std::size_t kFrameWords = std::size_t{kPitch} * kHeight;
    constexpr std::size_t kSpectralSamples = 81;
    constexpr std::size_t kDensityInput = 2 + 6 * 2 + 2 * kSpectralSamples + 3 * kArea;

    enum class Schedule : std::uint8_t {
        Source,
        Planes,
        FusedDir
    };

    struct ScanExpectation {
        std::array<float, 3> density;
        std::array<float, 3> white;
        float glare;
    };

    template <std::size_t N>
    FjFloatSpan span(const std::array<float, N>& values) {
        return {values.data(), values.size()};
    }

    FjStatus gaussian(void*, const FjGaussianKernelInput* input, FjGaussianKernelView* output, FjGaussianKernelFailure* failure, FjErrorBuffer*) {
        if (auto* const binding = JuicerTest::dir_bindings()) {
            ++binding->gaussianRequests;
        }
        static constexpr std::array weights{0.25F, 0.5F, 0.25F};
        static constexpr std::array identity{0.F, 1.F, 0.F};
        if (input && input->radius == 2 && input->sigma_px == kRadiusTwoUnsharpSigma) {
            *failure = {};
            *output = {input->radius, input->sigma_px, span(kRadiusTwoUnsharpTaps)};
            return {FJ_STATUS_SUCCESS, FJ_API_NONE, 0};
        }
        if (!input || input->radius != 1) {
            return {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        }
        *failure = {};
        const auto& taps = [&]() -> const auto& {
            if (gaussianObservations && gaussianObservations->observeOverlap) {
                return input->sigma_px == 0.75F ? kGaussianB : kGaussianA;
            }
            return JuicerTest::dirObservation && !JuicerTest::dirObservation->useNonIdentityGaussian ? identity : weights;
        }();
        *output = {input->radius, input->sigma_px, span(taps)};
        return {FJ_STATUS_SUCCESS, FJ_API_NONE, 0};
    }

    FjStatus dir_start(void*, const FjDirStartInput* input, FjDirStartView* output, FjDirStartFailure* failure, FjErrorBuffer*) {
        auto* const observation = JuicerTest::dirObservation;
        if (observation) {
            ++observation->boundaryCalls;
        }
        if (observation && input && !observation->certifiedBoundaries.empty()) {
            for (const auto& boundary : observation->certifiedBoundaries) {
                if (input->identity == boundary.part.start_identity &&
                    input->sigma_px == boundary.part.sigma_px &&
                    input->width == boundary.view.width && input->height == boundary.view.height) {
                    *output = boundary.view;
                    *failure = {};
                    return {FJ_STATUS_SUCCESS, FJ_API_NONE, 0};
                }
            }
        } else if (observation && input && observation->replacement.weights.data &&
                   observation->replacement.identity == input->identity &&
                   observation->replacement.width == input->width && observation->replacement.height == input->height) {
            *output = observation->replacement;
            *failure = {};
            return {FJ_STATUS_SUCCESS, FJ_API_NONE, 0};
        } else if (observation && input && observation->boundary.identity == input->identity &&
                   observation->boundary.width == input->width && observation->boundary.height == input->height &&
                   (!observation->startSigma ||
                    *observation->startSigma == input->sigma_px)) {
            *output = observation->boundary;
            *failure = {};
            if (observation->invalidBoundary) {
                output->weights.data = nullptr;
            }
            return {FJ_STATUS_SUCCESS, FJ_API_NONE, 0};
        }
        *failure = {};
        failure->reason = FJ_DIR_START_REQUEST;
        return {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
    }

    struct Input {
        std::array<float, 81> cyan{1.F}, magenta{0.F, 1.F}, yellow{0.F, 0.F, 1.F};
        std::array<float, 81> light{}, zero{};
        std::array<float, 243> spectralRgb{};
        std::array<float, 2> axis{-6.F, 6.F};
        std::array<float, 6> filmCurves{}, paperCurves{};
        // A linear share and hold make the displacement independently
        // calculable from incident and arriving light in these binding tests.
        std::array<float, 2> shares{0.F, 1.F};
        std::array<double, 2> scale{-6., 6.};
        std::array<double, 4097> hold{};

        explicit Input(bool varying = false) {
            for (std::size_t i = 0; i < hold.size(); ++i) {
                hold[i] = static_cast<double>(i) / 1024.;
            }
            light.fill(1.F);
            spectralRgb.fill(1.F);
            std::ranges::copy(kFilmDensity, filmCurves.begin());
            std::ranges::copy(kFilmDensity, filmCurves.begin() + 3);
            std::ranges::copy(kPaperDensity, paperCurves.begin());
            std::ranges::copy(kPaperDensity, paperCurves.begin() + 3);
            if (varying) {
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    filmCurves[channel] -= 6.F * kFilmSlope;
                    filmCurves[channel + 3] += 6.F * kFilmSlope;
                    paperCurves[channel] -= 6.F * kPaperSlope;
                    paperCurves[channel + 3] += 6.F * kPaperSlope;
                }
            }
        }

        [[nodiscard]] FjPreparedHostData prepared(std::uint32_t route, Schedule schedule, bool coupling = false) const {
            const bool paper = (route & 1U) != 0;
            const bool positive = (route & 2U) != 0;
            FjPreparedHostData value{};
            value.route = route;
            value.capture_polarity = positive ? FJ_POLARITY_POSITIVE : FJ_POLARITY_NEGATIVE;
            value.film_profile_key = {"producer-film", 13};
            value.film_profile_asset_version = 41;
            value.recipe_hash = 25 + route;
            value.film_exposure.input_color_space = FJ_INPUT_SRGB_REC709;
            value.film_exposure.method = FJ_RAW_MALLETT_2019;
            value.film_exposure.route_correction_scale = 1.F;
            value.film_exposure.mallett_green_midgray_scale = 1.F;
            std::ranges::copy(kIdentity, value.film_exposure.input_rgb_to_xyz);
            std::ranges::copy(kIdentity, value.film_exposure.input_xyz_adapt);
            std::ranges::copy(kIdentity, value.film_exposure.xyz_to_linear_srgb);
            value.film_exposure.sensitivity_rgb = span(spectralRgb);
            value.film_exposure.mallett_basis = span(spectralRgb);
            value.film_exposure.mallett_illuminant = span(light);
            value.film_exposure.sensitivity_hash = 7;
            value.film_development.log_exposure = span(axis);
            value.film_development.density_rgb = span(filmCurves);
            std::ranges::fill(value.film_development.gamma_rgb, 1.F);
            value.film_development.density_curves_hash = 8;
            value.film_development.hash = 9;
            value.scanner_spectra = {span(yellow), span(magenta), span(cyan), span(cyan), span(magenta), span(yellow), paper ? span(zero) : FjFloatSpan{}, 1.F};
            value.scanner_correction = {FJ_CORRECTION_ACTIVE, 0.75F, 0.10F, 1.F};
            value.output_color.flags = FJ_COLOR_ENCODE_CCTF | FJ_COLOR_INPUT_IS_OUTPUT_SPACE;
            value.output_color.encoding.schema = FJ_OUTPUT_ENCODING_SCHEMA;
            value.output_color.encoding.cctf_kind = FJ_CCTF_GAMMA;
            value.output_color.encoding.gamma = 2.F;
            std::ranges::copy(kIdentity, value.output_color.cat02);
            std::ranges::copy(kIdentity, value.output_color.xyz_to_rgb);
            std::ranges::copy(kD50, value.output_color.illuminant_xyz);
            if (paper) {
                value.print_profile_key = {"producer-paper", 14};
                value.print_profile_asset_version = 51;
                auto& print = value.print;
                print.film_density_cmy = span(spectralRgb);
                print.film_base_density = span(zero);
                print.sensitivity_cmy = span(spectralRgb);
                print.log_exposure = span(axis);
                print.density_cmy = span(paperCurves);
                print.main_illuminant = span(light);
                print.normalizer = 1.F;
                print.exposure = 1.F;
                print.film_density_hash = 10;
                print.profile_tables_hash = 11;
                print.main_illuminant_hash = 12;
            }
            if (schedule != Schedule::Source) {
                value.scanner_post.hash = 13;
                value.scanner_post.lens_blur_sigma_px = 0.5F;
                value.scanner_post.lens_blur_radius = 1;
                if (paper) {
                    value.scanner_post.flags = FJ_POST_GLARE;
                    value.scanner_post.glare_percent = kGlare;
                    value.print.glare_hash = 14;
                }
            }
            if (schedule != Schedule::Source) {
                auto& dir = value.dir_couplers;
                dir.active = 1;
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    dir.weights[channel][channel] = coupling ? kDirStrength[channel] : 0.F;
                    dir.shares[channel] = span(shares);
                    dir.scale[channel] = {scale.data(), scale.size()};
                    dir.hold[channel] = {hold.data(), hold.size()};
                }
                dir.hash = 16;
                auto& spatial = value.spatial_dir;
                spatial.active = 1;
                spatial.recipe_hash = dir.hash;
                spatial.full_frame_extent = {0, 0, kWidth, kHeight};
                spatial.pixel_size_um = 1000;
                spatial.hash = 17;
                auto& filter = spatial.parts[0];
                filter.participating = 1;
                filter.filter = FJ_DIR_SHORT;
                filter.sigma_px = 0.5;
                filter.reach = 1;
                filter.share = 1;
                filter.factor = 1.F;
                filter.weights[0] = filter.weights[2] = 0.25F;
                filter.weights[1] = 0.5F;
            }
            if (schedule == Schedule::Planes) {
                // A film density consumer forces materialization even with spatial DIR.
                // Zero defect probabilities leave the developed density unchanged.
                auto& effects = value.effects;
                effects.flags = FJ_EFFECTS_FILM;
                effects.render_extent = effects.full_frame_extent = {0, 0, kWidth, kHeight};
                effects.sample_step_x_mm = effects.sample_step_y_mm = 1.F;
                effects.weave_cos_rot = 1.F;
                effects.recipe_hash = effects.hash = 18;
            }
            return value;
        }
    };

    FjPreparedHostData halation_dir_input(const Input& backing) {
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::FusedDir, true);
        input.optics.flags = FJ_OPTICS_SCATTER_HALATION;
        input.optics.full_frame = {0, 0, kWidth, kHeight};
        auto& halation = input.optics.scatter_halation;
        halation.recipe_hash = 19;
        halation.scatter_amount = 1.F;
        FjHalationGaussian fir{};
        fir.kind = FJ_HALATION_FIR_REFLECT;
        fir.radius = 1;
        std::ranges::copy(kGaussianA, fir.fir_weights);
        for (auto& channel : halation.channels) {
            channel.core = fir;
            channel.tail[0] = fir;
            channel.tail_weight = 0.25F;
        }
        return input;
    }

    void add_reduced_bounces(FjPreparedHostData& input) {
        input.optics.flags |= FJ_OPTICS_SCATTER_HALATION;
        input.optics.full_frame = input.spatial_dir.full_frame_extent;
        auto& schedule = input.optics.scatter_halation;
        schedule.recipe_hash = 23;
        schedule.bounce_count = 3;
        schedule.bounce_weights[0] = 4.F / 7.F;
        schedule.bounce_weights[1] = 2.F / 7.F;
        schedule.bounce_weights[2] = 1.F / 7.F;
        schedule.renormalize = 1;
        auto& red = schedule.channels[0];
        red.total_strength = 0.25F;
        red.bounce[0] = {FJ_HALATION_YVV_REPLICATE, 0, {}, {0.75F, 0.25F, 0.F, 0.F}};
        red.bounce[1] = {FJ_HALATION_YVV_REPLICATE | FJ_HALATION_HALF_GRID, 0, {}, {0.5F, 0.5F, 0.F, 0.F}};
        red.bounce[2] = {FJ_HALATION_YVV_REPLICATE | FJ_HALATION_HALF_GRID, 0, {}, {0.25F, 0.75F, 0.F, 0.F}};
    }

    class ProductionScan : public testing::Test {
    protected:
        void SetUp() override {
            ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
            ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&source, sizeof(pixels)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&output, sizeof(pixels)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&densityStage, (3 * kArea + kDensityInput) * sizeof(float)), cudaSuccess);
            ASSERT_EQ(fj_cuda_create(&owner, nullptr).category, FJ_STATUS_SUCCESS);
            pixels.fill(0.18F);
            ASSERT_EQ(cudaMemcpy(source, pixels.data(), sizeof(pixels), cudaMemcpyHostToDevice), cudaSuccess);
            frame.source = {reinterpret_cast<std::uintptr_t>(source), {0, 0, kWidth, kHeight}, kPitch * sizeof(float), FJ_COMPONENTS_RGBA, FJ_DEPTH_FLOAT32};
            frame.destination = {reinterpret_cast<std::uintptr_t>(output), frame.source.bounds, frame.source.row_bytes, FJ_COMPONENTS_RGBA, FJ_DEPTH_FLOAT32};
            frame.render_window = frame.full_frame_extent = frame.source.bounds;
            frame.effects_geometry.pixel_definition = {0, 0, kWidth, kHeight};
            frame.pixel_size_um = 1000.F;
            frame.frame_rate = 24.;
            frame.stream = reinterpret_cast<std::uintptr_t>(stream);
            frame.flags = FJ_FRAME_STREAM_PRESENT;
            const auto preview = JuicerCuda::make_auto_exposure_preview_descriptor({0, 0, kWidth, kHeight}, {0, 0, kWidth, kHeight}, {});
            meter = {frame.source.bounds, frame.source.bounds, preview.previewWidth, preview.previewHeight, 0, preview.hash};
            reset();
        }

        void TearDown() override {
            if (stream) {
                EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            }
            if (owner) {
                std::array<char, 512> message{};
                FjErrorBuffer error{message.data(), message.size(), 0};
                EXPECT_EQ(fj_cuda_destroy(owner, &error).category, FJ_STATUS_SUCCESS) << message.data();
            }
            if (source) {
                EXPECT_EQ(cudaFree(source), cudaSuccess);
            }
            if (output) {
                EXPECT_EQ(cudaFree(output), cudaSuccess);
            }
            if (densityStage) {
                EXPECT_EQ(cudaFree(densityStage), cudaSuccess);
            }
            if (stream) {
                EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
            }
        }

        [[nodiscard]] FjSubmission submission(const FjPreparedHostData& value, std::uint64_t id) const {
            const auto gamutHash = (value.output_color.flags & FJ_COLOR_GAMUT_COMPRESSION) ? value.output_color.gamut_recipe_hash : 0U;
            const auto binding = Hash::hash_uint64_values({JuicerCuda::spectral_binding_digest(value), gamutHash});
            const auto hashes = JuicerCuda::ResourceManager::make_key_digests(value.recipe_hash, value.dir_couplers.hash, binding, meter.hash);
            return {instanceToken, 0, id, hashes.uploadCoreHash, hashes.dirHash, hashes.scannerHash, hashes.autoExposureHash};
        }

        FjRenderOutcome render(FjPreparedHostData value, std::uint64_t id, FjAbortCallback abort = {}) {
            value.auto_exposure = meter;
            const auto selected = submission(value, id);
            frame.time_frames = 0.;
            FjCudaContext context{};
            std::array<char, 1024> text{};
            FjErrorBuffer error{text.data(), text.size(), 0};
            const auto inspected = fj_cuda_inspect(owner, &frame, &context, &error);
            if (inspected.category != FJ_STATUS_SUCCESS) {
                diagnostic.assign(text.data(), error.length);
                return {inspected, 0, {}};
            }
            const FjHostPreparation host{this, gaussian, dir_start};
            const auto outcome = fj_cuda_render(owner, &context, &frame, &selected, &value, &host, abort, &error);
            diagnostic.assign(text.data(), error.length);
            return outcome;
        }

        void reset() {
            std::array<float, kFrameWords> initial{};
            initial.fill(kCanary);
            ASSERT_EQ(cudaMemcpyAsync(output, initial.data(), sizeof(initial), cudaMemcpyHostToDevice, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        }

        void compare(const ScanExpectation& expectation, bool compareDensity = false) {
            const auto& [density, white, glare] = expectation;
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            std::array<float, kFrameWords> actual{};
            ASSERT_EQ(cudaMemcpy(actual.data(), output, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
            std::array<double, 3> xyz{};
            for (std::size_t channel = 0; channel < xyz.size(); ++channel) {
                xyz[channel] = std::pow(10., -static_cast<double>(density[channel])) + 1e-10;
            }
            const auto ratio = std::clamp(0.75 * xyz[1] + 0.10, 0., 1.) / (xyz[1] + 1e-10);
            for (std::size_t channel = 0; channel < xyz.size(); ++channel) {
                const auto linear = xyz[channel] * ratio + 0.01 * glare * white[channel];
                xyz[channel] = linear * linear;
            }
            for (int y = 0; y < kHeight; ++y) {
                const auto row = static_cast<std::size_t>(y) * kPitch;
                for (int lane = 0; lane < kPitch; ++lane) {
                    const auto index = row + lane;
                    if (lane >= kWidth * 4) {
                        EXPECT_EQ(actual[index], kCanary);
                    } else if (lane % 4 == 3) {
                        EXPECT_EQ(actual[index], pixels[index]);
                    } else {
                        EXPECT_NEAR(actual[index], xyz[lane % 4], 2e-5) << lane << ' ' << y;
                        if (compareDensity) {
                            // Undo the witness's gamma, uniform glare and
                            // affine luminance correction to observe density.
                            const auto green = index - lane % 4 + 1;
                            const auto greenLinear = std::sqrt(actual[green]) - 0.01 * glare * white[1];
                            const auto recoveredY = (greenLinear - 0.10) / 0.75;
                            const auto correction = greenLinear / recoveredY;
                            const auto measured = (std::sqrt(actual[index]) - 0.01 * glare * white[lane % 4]) / correction;
                            EXPECT_NEAR(-std::log10(measured - 1e-10), density[lane % 4], 5e-5) << lane << ' ' << y;
                        }
                    }
                }
            }
        }

        enum class PaperScanWitness : std::uint8_t {
            Standard,
            Cancelling
        };

        void compare_development(bool paper, PaperScanWitness witness = PaperScanWitness::Standard) {
            auto* c = densityStage;
            auto* m = c + kArea;
            auto* y = m + kArea;
            auto* axis = y + kArea;
            auto* film = axis + 2;
            auto* print = film + 6;
            auto* ones = print + 6;
            auto* zero = ones + kSpectralSamples;
            auto* camera = zero + kSpectralSamples;
            std::array<float, 3 * kArea + kDensityInput> backing{};
            backing.fill(kCanary);
            auto* values = backing.data() + 3 * kArea;
            values[0] = -6.F;
            values[1] = 6.F;
            for (std::size_t channel = 0; channel < kFilmDensity.size(); ++channel) {
                std::fill_n(values + 2 + 2 * channel, 2, kFilmDensity[channel]);
                std::fill_n(values + 8 + 2 * channel, 2, kPaperDensity[channel]);
            }
            std::fill_n(values + 14, kSpectralSamples, 1.F);
            std::fill_n(values + 14 + kSpectralSamples, kSpectralSamples, 0.F);
            std::fill_n(values + 14 + 2 * kSpectralSamples, 3 * kArea, 1.F);
            ASSERT_EQ(cudaMemcpyAsync(densityStage, backing.data(), sizeof(backing), cudaMemcpyHostToDevice, stream), cudaSuccess);
            const JuicerCuda::CameraFilmLinearExposurePlanes exposure{camera, camera + kArea, camera + 2 * kArea, kWidth};
            JuicerCuda::FilmScanRunParams direct{};
            direct.width = kWidth;
            direct.height = kHeight;
            direct.filmDevelop.densR = {axis, film, 2, 0, 1};
            direct.filmDevelop.densG = {axis, film + 2, 2, 0, 1};
            direct.filmDevelop.densB = {axis, film + 4, 2, 0, 1};
            JuicerCuda::PrintPipelineRunParams printRun{};
            if (paper) {
                printRun.width = kWidth;
                printRun.height = kHeight;
                printRun.filmDevelop = direct.filmDevelop;
                ASSERT_EQ(juicer_cuda_capture_density_from_camera_film_linear(&printRun, exposure, c, m, y, stream), cudaSuccess);
            } else {
                ASSERT_EQ(juicer_cuda_capture_density_from_camera_film_linear(&direct, exposure, c, m, y, stream), cudaSuccess);
            }
            const auto compare = [&](const std::array<float, 3>& expected) {
                std::array<float, 3 * kArea> actual{};
                ASSERT_EQ(cudaMemcpyAsync(actual.data(), densityStage, sizeof(actual), cudaMemcpyDeviceToHost, stream), cudaSuccess);
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                for (std::size_t channel = 0; channel < expected.size(); ++channel) {
                    const auto plane = std::span(actual).subspan(channel * kArea, kArea);
                    EXPECT_TRUE(std::ranges::all_of(plane, [&](float value) {
                        return value == expected[channel];
                    })) << "density channel "
                        << channel;
                }
            };
            compare(kFilmDensity);
            if (paper) {
                printRun.printExpose.active = 1;
                printRun.printExpose.negTables = {ones, ones, ones, zero, 81};
                printRun.printExpose.printIllumFiltered = ones;
                printRun.printExpose.printIllumK = 81;
                printRun.printExpose.printSensC = printRun.printExpose.printSensM = printRun.printExpose.printSensY =
                    {nullptr, ones, 81, 0, 80};
                printRun.printDevelop.printDcC = {axis, print, 2, 0, 1};
                printRun.printDevelop.printDcM = {axis, print + 2, 2, 0, 1};
                printRun.printDevelop.printDcY = {axis, print + 4, 2, 0, 1};
                ASSERT_EQ(juicer_cuda_print_focused_continue_from_capture_density(&printRun, c, m, y, nullptr, stream), cudaSuccess);
                compare(kPaperDensity);

                // Compare both launch paths at the in-place linear RGB boundary.
                // The smaller render leaves guards between the packed planes.
                printRun.width = kWidth - 1;
                printRun.height = kHeight - 1;
                printRun.src = source;
                printRun.dst = output;
                printRun.nComponents = 4;
                printRun.srcRowBytes = printRun.dstRowBytes = kPitch * sizeof(float);
                printRun.scanStage.scanErrorFlag = reinterpret_cast<int*>(camera + 2 * kArea);
                const auto renderArea = static_cast<std::size_t>(printRun.width) * static_cast<std::size_t>(printRun.height);
                auto& color = printRun.scanStage.scanColor;
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    color.cat02[4 * channel] = color.xyzToRgb[4 * channel] = 1.F;
                    color.illuminantXYZ[channel] = 1.F;
                    values[9 + 2 * channel] += 0.3F;
                    for (std::size_t pixel = 0; pixel < renderArea; ++pixel) {
                        backing[channel * kArea + pixel] =
                            kFilmDensity[channel] + 0.01F * static_cast<float>(pixel);
                    }
                }
                std::fill_n(values + 14 + 2 * kSpectralSamples, kArea, 0.65F);
                JuicerCuda::ScannerSpectra spectra{};
                if (witness == PaperScanWitness::Cancelling) {
                    spectra.wavelengths[0] = {0.F, 0.F, 0.F, 0.F, 1.F, 1.F, 1.F};
                    spectra.wavelengths[1] = {0.F, 0.F, 0.F, 0.F, -1.F, -1.F, -1.F};
                } else {
                    spectra.wavelengths[0] = {0.6F, 0.3F, 0.1F, 0.2F, 0.5F, 1.F, 1.5F};
                }
                spectra.inverseYNormalization = 1.F;
                for (const int effectCase : {0, 1, 2, 3}) {
                    SCOPED_TRACE(effectCase);
                    const float* dust = effectCase == 1 || effectCase == 3 ? camera : nullptr;
                    const float glare = effectCase >= 2 ? 2.F : 0.F;
                    const JuicerCuda::FocusedScannerPostEffectOptions options{3, -4, 17, glare, 0.25F};
                    color.xyzToRgb[0] = effectCase == 3 ? std::numeric_limits<float>::quiet_NaN() : 1.F;
                    std::array<std::array<std::uint32_t, 3 * kArea>, 2> results{};
                    for (const bool fused : {false, true}) {
                        ASSERT_EQ(cudaMemcpyAsync(densityStage, backing.data(), sizeof(backing), cudaMemcpyHostToDevice, stream), cudaSuccess);
                        ASSERT_EQ(cudaMemsetAsync(printRun.scanStage.scanErrorFlag, 0, sizeof(int), stream), cudaSuccess);
                        if (fused) {
                            ASSERT_EQ(JuicerCuda::launch_print_scan_from_capture_density(
                                          &printRun, spectra, c, m, y, dust, options, camera + kArea, nullptr, stream),
                                      cudaSuccess);
                        } else {
                            ASSERT_EQ(juicer_cuda_print_focused_continue_from_capture_density(&printRun, c, m, y, dust, stream), cudaSuccess);
                            ASSERT_EQ(juicer_cuda_print_focused_scan_linear_density_rgb(
                                          &printRun, spectra, c, m, y, c, m, y, camera + kArea, nullptr, options.glareOriginX, options.glareOriginY, options.glareSeed, glare, options.glareRoughness, nullptr, 0, stream),
                                      cudaSuccess);
                        }
                        auto& words = results[static_cast<std::size_t>(fused)];
                        int flag = -1;
                        ASSERT_EQ(cudaMemcpyAsync(words.data(), densityStage, sizeof(words), cudaMemcpyDeviceToHost, stream), cudaSuccess);
                        ASSERT_EQ(cudaMemcpyAsync(&flag, printRun.scanStage.scanErrorFlag, sizeof(flag), cudaMemcpyDeviceToHost, stream), cudaSuccess);
                        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                        EXPECT_EQ(flag, effectCase == 3 ? 1 : 0);
                    }
                    EXPECT_EQ(results[0], results[1]);
                    for (std::size_t channel = 0; channel < 3; ++channel) {
                        for (std::size_t pixel = 0; pixel < kArea; ++pixel) {
                            const auto word = results[1][channel * kArea + pixel];
                            if (pixel >= renderArea) {
                                EXPECT_EQ(word, std::bit_cast<std::uint32_t>(kCanary));
                            } else if (effectCase == 3) {
                                EXPECT_EQ(word, 0U);
                            } else if (witness == PaperScanWitness::Cancelling && effectCase < 2) {
                                EXPECT_EQ(word, std::bit_cast<std::uint32_t>(1e-10F));
                            } else {
                                EXPECT_GT(std::bit_cast<float>(word), 0.F);
                            }
                        }
                    }
                }
                ASSERT_EQ(JuicerCuda::launch_print_scan_from_capture_density(
                              &printRun, spectra, c, m, y, nullptr, {3, -4, 17, 2.F, 0.25F}, nullptr, nullptr, stream),
                          cudaErrorInvalidValue);
            }
        }

        cudaStream_t stream = nullptr;
        float* source = nullptr;
        float* output = nullptr;
        float* densityStage = nullptr;
        FjCuda* owner = nullptr;
        FjFrame frame{};
        FjAutoExposure meter{};
        std::uint64_t instanceToken = 1;
        std::string diagnostic;
        std::array<float, kFrameWords> pixels{};
    };

    class SharedPlace : public ProductionScan {
    protected:
        void TearDown() override {
            if (stream) {
                EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                EXPECT_EQ(JuicerTest::observe_development({}), cudaSuccess);
                EXPECT_EQ(JuicerTest::observe_scan({}), cudaSuccess);
            }
            EXPECT_EQ(cudaFree(samples), cudaSuccess);
            ProductionScan::TearDown();
        }

        JuicerTest::DirPixel* samples = nullptr;
    };

    TEST_F(SharedPlace, GreyAndLastDensityThroughResidency) {
        using JuicerTest::decode;
        const auto input = nlohmann::json::parse(std::ifstream(JUICER_DIR_REFERENCE "/activation.json")).at("custom").at(4);
        const auto axis = decode<float>(input.at("axis"));
        const auto density = decode<float>(input.at("normalized"));
        const auto& tables = input.at("tables");
        const auto weights = decode<float>(tables.at("weights"));
        ASSERT_EQ(axis.size(), 5U);
        ASSERT_EQ(density.size(), 15U);
        std::array<std::vector<double>, 3> scale, hold;
        std::array<std::vector<float>, 3> shares;
        std::vector<float> raw;
        for (const auto x : axis) {
            raw.insert(raw.end(), 3, x);
        }
        // At knot 2 this green exposure subtracts a positive hold too small
        // to move the double query off the tie. It must return knot 3.
        raw.insert(raw.end(), {axis[2], 3e-20F, 1.F});
        using Readings = std::array<JuicerTest::DirPixel, 6>;
        ASSERT_EQ(cudaMalloc(&samples, sizeof(Readings)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(densityStage, raw.data(), raw.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        for (const auto observe : {JuicerTest::observe_development, JuicerTest::observe_scan}) {
            ASSERT_EQ(observe({densityStage, samples, 6}), cudaSuccess);
        }
        const Input backing;
        std::uint64_t id = 0;
        for (const auto route : {FJ_ROUTE_NEGATIVE_DIRECT, FJ_ROUTE_NEGATIVE_PRINT}) {
            auto prepared = backing.prepared(route, Schedule::Source);
            prepared.film_development.log_exposure = {axis.data(), axis.size()};
            prepared.film_development.density_rgb = {density.data(), density.size()};
            auto& dir = prepared.dir_couplers;
            const auto draw = [&](Readings& result) {
                ASSERT_EQ(cudaMemsetAsync(samples, 0xff, sizeof(Readings), stream), cudaSuccess);
                ASSERT_EQ(render(prepared, ++id).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(result.data(), samples, sizeof(Readings), cudaMemcpyDeviceToHost), cudaSuccess);
            };
            Readings off{};
            ASSERT_NO_FATAL_FAILURE(draw(off));
            dir.active = 1;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                shares[channel] = decode<float>(tables.at("shares").at(channel));
                scale[channel] = decode<double>(tables.at("scale").at(channel));
                hold[channel] = decode<double>(tables.at("hold").at(channel));
                dir.shares[channel] = {shares[channel].data(), shares[channel].size()};
                dir.scale[channel] = {scale[channel].data(), scale[channel].size()};
                dir.hold[channel] = {hold[channel].data(), hold[channel].size()};
                for (std::size_t receiver = 0; receiver < 3; ++receiver) {
                    dir.weights[channel][receiver] = weights.at(channel * 3 + receiver);
                }
            }
            ASSERT_EQ(scale[0].at(2), scale[0].at(3));
            dir.hash = 81;
            ++prepared.recipe_hash;
            --dir.scale[0].count;
            ASSERT_NE(render(prepared, ++id).status.category, FJ_STATUS_SUCCESS);
            ++dir.scale[0].count;
            scale[0][3] = 0.;
            ASSERT_NE(render(prepared, ++id).status.category, FJ_STATUS_SUCCESS);
            scale[0][3] = scale[0][2];
            for (int repeat = 0; repeat < 2; ++repeat) {
                Readings active{};
                ASSERT_NO_FATAL_FAILURE(draw(active));
                for (std::size_t i = 0; i < axis.size(); ++i) {
                    ASSERT_EQ(std::memcmp(off[i].density, density.data() + 3 * i, 3 * sizeof(float)), 0);
                    ASSERT_EQ(std::memcmp(active[i].density, off[i].density, 3 * sizeof(float)), 0);
                }
                ASSERT_EQ(off.back().density[0], density[6]);
                ASSERT_EQ(active.back().density[0], density[9]);
            }
        }
    }

    TEST_F(ProductionScan, ExposedFilmAndPaperDevelopment) {
        compare_development(false);
        compare_development(true);
    }

    TEST_F(ProductionScan, CancellingWeightsSharePrintFloor) {
        compare_development(true, PaperScanWitness::Cancelling);
    }

    struct DustFixtureSize {
        float cellMm = 0.F;
        float diameterMm = 0.F;
    };

    static FjDust test_dust(DustFixtureSize size) {
        FjDust value{};
        value.cell_width_mm = value.cell_height_mm = size.cellMm;
        value.slot_probability = 0.75F;
        value.support_x_mm = value.support_y_mm = size.diameterMm;
        value.diameter_min_mm = value.diameter_bulk_max_mm = value.diameter_max_mm = size.diameterMm;
        value.opacity_faint_cumulative = 0.5F;
        value.opacity_intermediate_cumulative = 0.8F;
        value.compact_opacity_min = value.compact_opacity_faint_end = 0.5F;
        value.compact_opacity_intermediate_end = value.compact_opacity_max = 0.7F;
        value.compact_dominant_aspect_min = value.compact_dominant_aspect_max = 0.8F;
        value.compact_subsidiary_scale_min = value.compact_subsidiary_scale_max = 0.3F;
        value.compact_subsidiary_aspect_min = value.compact_subsidiary_aspect_max = 1.F;
        value.compact_subsidiary_offset_max = 0.5F;
        return value;
    }

    TEST_F(ProductionScan, FixedSeedFilmAndGateDust) {
        const Input backing(true);
        frame.session_seed = 0x984f2b76;
        frame.clip_token = 0xb3905ffe;
        std::uint64_t id = 1;
        for (const auto route : {FJ_ROUTE_NEGATIVE_DIRECT, FJ_ROUTE_NEGATIVE_PRINT}) {
            std::array<std::array<std::uint32_t, kFrameWords>, 4> frames{};
            const auto renderCase = [&](std::size_t index) {
                SCOPED_TRACE(testing::Message() << "route=" << route << " dust case=" << index);
                auto input = backing.prepared(route, Schedule::Source);
                auto& effects = input.effects;
                if (index != 0) {
                    effects.render_extent = effects.full_frame_extent = {0, 0, kWidth, kHeight};
                    effects.sample_step_x_mm = effects.sample_step_y_mm = 1.F;
                    effects.weave_cos_rot = 1.F;
                    effects.session_seed = frame.session_seed;
                    effects.clip_token = frame.clip_token;
                    effects.recipe_hash = effects.hash = 30 + index;
                    if ((index & 1U) != 0) {
                        effects.flags |= FJ_EFFECTS_FILM;
                        effects.film_dust = test_dust({.cellMm = 2.F, .diameterMm = 1.4F});
                    }
                    if ((index & 2U) != 0) {
                        effects.flags |= FJ_EFFECTS_GATE_TRANSMITTANCE | FJ_EFFECTS_GATE_OUTPUT;
                        effects.gate_width = kWidth / 2;
                        effects.gate_height = kHeight / 2;
                        effects.gate_dust = test_dust({.cellMm = 3.F, .diameterMm = 1.8F});
                    }
                }
                ASSERT_NO_FATAL_FAILURE(reset());
                ASSERT_EQ(render(input, id++).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                auto& words = frames[index];
                ASSERT_EQ(cudaMemcpy(words.data(), output, sizeof(words), cudaMemcpyDeviceToHost), cudaSuccess);
                for (std::size_t word = 0; word < words.size(); ++word) {
                    const auto lane = word % kPitch;
                    if (lane >= std::size_t{kWidth} * 4) {
                        EXPECT_EQ(words[word], std::bit_cast<std::uint32_t>(kCanary));
                    } else if (lane % 4 == 3) {
                        EXPECT_EQ(words[word], std::bit_cast<std::uint32_t>(pixels[word]));
                    } else {
                        EXPECT_TRUE(std::isfinite(std::bit_cast<float>(words[word])));
                    }
                }
            };
            for (std::size_t index = 0; index < frames.size(); ++index) {
                ASSERT_NO_FATAL_FAILURE(renderCase(index));
                for (std::size_t previous = 0; previous < index; ++previous) {
                    EXPECT_NE(frames[index], frames[previous]) << "route=" << route << " dust case=" << index;
                }
            }
            RecordProperty(route == FJ_ROUTE_NEGATIVE_DIRECT ? "Direct" : "Print", nlohmann::json(frames).dump());
        }
    }

    TEST_F(ProductionScan, GateWeaveRendersWithoutGateTransmittance) {
        const Input backing(true);
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        pixels[4] = 0.75F;
        ASSERT_EQ(cudaMemcpy(source, pixels.data(), sizeof(pixels), cudaMemcpyHostToDevice), cudaSuccess);
        const auto read = [&](std::uint64_t id, std::array<float, kFrameWords>& image) {
            ASSERT_EQ(render(input, id).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(image.data(), output, sizeof(image), cudaMemcpyDeviceToHost), cudaSuccess);
        };
        std::array<float, kFrameWords> clean{}, woven{};
        ASSERT_NO_FATAL_FAILURE(read(1, clean));
        auto& effects = input.effects;
        effects.flags = FJ_EFFECTS_WEAVE | FJ_EFFECTS_GATE_OUTPUT | FJ_EFFECTS_FULL_FRAME;
        effects.render_extent = effects.full_frame_extent = {0, 0, kWidth, kHeight};
        effects.weave_dx_px = 0.5F;
        effects.weave_cos_rot = 1.F;
        effects.recipe_hash = effects.hash = 34;
        ASSERT_NO_FATAL_FAILURE(read(2, woven));
        EXPECT_NE(woven, clean);
    }

    TEST_F(ProductionScan, ScanPathsByPolarity) {
        const Input backing(true);
        std::uint64_t id = 1;
        for (std::uint32_t route = 0; route <= FJ_ROUTE_POSITIVE_PRINT; ++route) {
            const bool paper = (route & 1U) != 0;
            for (const auto schedule : {Schedule::Source, Schedule::Planes, Schedule::FusedDir}) {
                SCOPED_TRACE(testing::Message() << "route=" << route << " schedule=" << static_cast<int>(schedule));
                auto prepared = backing.prepared(route, schedule, true);
                // A uniform 0.18 RGB patch and unit spectra give 81 * 0.54
                // at each film layer. The reflected FIR preserves this patch.
                const double filmLogExposure = std::log10(81. * 0.54);
                std::array<float, 3> density{};
                for (std::size_t channel = 0; channel < density.size(); ++channel) {
                    const double uncoupled = kFilmDensity[channel] + kFilmSlope * filmLogExposure;
                    density[channel] = static_cast<float>(uncoupled);
                }
                if (paper) {
                    // Every print wavelength sees the sum of the three dye
                    // densities, so log10(81 * transmission) reduces to this.
                    const auto printLogExposure = std::log10(81.) - density[0] - density[1] - density[2];
                    for (std::size_t channel = 0; channel < density.size(); ++channel) {
                        density[channel] = static_cast<float>(kPaperDensity[channel] + kPaperSlope * printLogExposure);
                    }
                }
                const bool glare = paper && schedule != Schedule::Source;
                const auto bound = JuicerCuda::spectral_binding_digest(prepared);
                for (const auto& white : std::array{kD50, glare ? kD65 : kD50, kD50}) {
                    std::ranges::copy(white, prepared.output_color.illuminant_xyz);
                    EXPECT_EQ(JuicerCuda::spectral_binding_digest(prepared) == bound, white == kD50);
                    reset();
                    ASSERT_EQ(render(prepared, id++).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                    compare({density, white, glare ? kGlare : 0.F}, true);
                    if (!glare) {
                        break;
                    }
                }
            }
        }
    }

    TEST_F(ProductionScan, LinearRangeAndDeferredOverflow) {
        const Input backing;
        std::uint64_t id = 1;
        for (const auto route : {FJ_ROUTE_NEGATIVE_DIRECT, FJ_ROUTE_NEGATIVE_PRINT}) {
            for (const auto schedule : {Schedule::Source, Schedule::Planes, Schedule::FusedDir}) {
                SCOPED_TRACE(testing::Message() << "route=" << route << " schedule=" << static_cast<int>(schedule));
                auto input = backing.prepared(route, schedule);
                auto& color = input.output_color;
                color.xyz_to_rgb[0] = -2.F;
                color.xyz_to_rgb[8] = 32.F;
                for (const auto encode : {0U, FJ_COLOR_ENCODE_CCTF}) {
                    SCOPED_TRACE(encode);
                    std::optional<std::array<float, kFrameWords>> bounded;
                    for (const bool clip : {true, false, true}) {
                        color.flags = FJ_COLOR_INPUT_IS_OUTPUT_SPACE | encode | (clip ? 0U : FJ_COLOR_UNBOUNDED_LINEAR);
                        reset();
                        ASSERT_EQ(render(input, id++).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                        std::array<float, kFrameWords> actual{};
                        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                        ASSERT_EQ(cudaMemcpy(actual.data(), output, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
                        for (int y = 0; y < kHeight; ++y) {
                            const auto row = static_cast<std::size_t>(y) * kPitch;
                            for (int x = 0; x < kWidth; ++x) {
                                const auto index = row + static_cast<std::size_t>(x) * 4;
                                if (clip) {
                                    EXPECT_EQ(actual[index], 0.F);
                                    EXPECT_EQ(actual[index + 2], 1.F);
                                } else {
                                    EXPECT_LT(actual[index], 0.F);
                                    EXPECT_GT(actual[index + 2], 1.F);
                                }
                                EXPECT_EQ(actual[index + 3], pixels[index + 3]);
                            }
                            EXPECT_EQ(actual[row + kPitch - 1], kCanary);
                        }
                        if (clip) {
                            if (bounded) {
                                EXPECT_EQ(actual, *bounded);
                            }
                            bounded = actual;
                        }
                    }
                    // A finite scratch value overflows only at the destination transform.
                    color.flags = FJ_COLOR_UNBOUNDED_LINEAR | encode;
                    color.encoding.dwg_to_output[8] = std::numeric_limits<float>::max();
                    const auto producerId = id++;
                    ASSERT_EQ(render(input, producerId).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                    color.flags = FJ_COLOR_INPUT_IS_OUTPUT_SPACE;
                    const auto result = render(input, id++);
                    EXPECT_EQ(result.status.category, FJ_STATUS_PREPARATION_FAILURE) << diagnostic;
                    EXPECT_EQ(result.flags, FJ_RENDER_ADMITTED);
                    EXPECT_NE(diagnostic.find("submission_id=" + std::to_string(producerId)), std::string::npos) << diagnostic;
                    ASSERT_EQ(render(input, id++).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                }
            }
        }
    }

    TEST_F(ProductionScan, InvalidColourDescriptors) {
        const Input backing;
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        JuicerCuda::PreparedDescriptors descriptors;
        std::string error;
        const auto decode = [&] {
            return JuicerCuda::decode_prepared_descriptors(input, descriptors, error, {0, 0, kWidth, kHeight});
        };
        auto& color = input.output_color;
        ASSERT_TRUE(decode()) << error;
        color.flags |= FJ_COLOR_UNBOUNDED_LINEAR;
        ASSERT_TRUE(decode()) << error;
        EXPECT_TRUE(descriptors.color.encoding.applyCctf);
        EXPECT_FALSE(descriptors.color.encoding.clip);
        color.flags = 16U;
        EXPECT_FALSE(decode());
        color.flags = FJ_COLOR_INPUT_IS_OUTPUT_SPACE;
        color.color_space = 10;
        EXPECT_FALSE(decode());
        color.color_space = FJ_OUTPUT_ACESCCT;
        color.encoding.cctf_kind = 7;
        EXPECT_FALSE(decode());
        color.encoding.cctf_kind = FJ_CCTF_ACESCCT;
        EXPECT_TRUE(decode()) << error;
        input.film_exposure.input_color_space = 10;
        EXPECT_NE(render(input, 1).status.category, FJ_STATUS_SUCCESS);
    }

    TEST_F(ProductionScan, DeferredFailureIdentifiesProducer) {
        const Input backing;
        std::uint64_t id = 1;
        for (const bool dir : {false, true}) {
            auto producer = backing.prepared(FJ_ROUTE_POSITIVE_DIRECT, Schedule::FusedDir);
            if (dir) {
                for (auto& donor : producer.dir_couplers.weights) {
                    donor[1] = std::numeric_limits<float>::max();
                }
            } else {
                producer.scanner_spectra.inverse_y_normalization = std::numeric_limits<float>::infinity();
            }
            const auto producingId = id++;
            ASSERT_EQ(render(producer, producingId).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            auto reporter = backing.prepared(FJ_ROUTE_POSITIVE_DIRECT, Schedule::FusedDir);
            reporter.film_profile_key = {"reporting-film", 14};
            reporter.film_profile_asset_version = 42;
            const auto result = render(reporter, id++);
            EXPECT_EQ(result.status.category, FJ_STATUS_PREPARATION_FAILURE) << diagnostic;
            EXPECT_EQ(result.status.api, FJ_API_NONE);
            EXPECT_EQ(result.status.native_code, 0);
            EXPECT_EQ(result.flags, FJ_RENDER_ADMITTED | (dir ? FJ_RENDER_DEFERRED_DIR_ERROR : 0U));
            EXPECT_NE(diagnostic.find("profile=producer-film"), std::string::npos) << diagnostic;
            EXPECT_EQ(diagnostic.find("reporting-film"), std::string::npos) << diagnostic;
            EXPECT_NE(diagnostic.find("submission_id=" + std::to_string(producingId)), std::string::npos) << diagnostic;
            if (dir) {
                EXPECT_NE(diagnostic.find("channel_mask=2"), std::string::npos) << diagnostic;
            }
            EXPECT_EQ(render(reporter, id++).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            compare({kFilmDensity, kD50, 0.F});
        }
        EXPECT_EQ(fj_cuda_retire_instance(owner, 1, nullptr).category, FJ_STATUS_SUCCESS);
        auto recovered = backing.prepared(FJ_ROUTE_POSITIVE_DIRECT, Schedule::Source);
        ASSERT_EQ(render(recovered, 1).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        compare({kFilmDensity, kD50, 0.F});
    }

    TEST_F(ProductionScan, RadiusTwoUnsharpExactness) {
        const Input backing(true);
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Planes);
        input.scanner_post = {};
        input.scanner_correction = {0, 1.F, 0.F, 1.F};
        input.output_color.flags = FJ_COLOR_INPUT_IS_OUTPUT_SPACE;
        const auto index = [](int x, int y, std::size_t channel) {
            return static_cast<std::size_t>(y) * kPitch + static_cast<std::size_t>(x) * 4 + channel;
        };
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                const float exposure = (x < kWidth / 2 ? 0.05F : 0.35F) + (y < kHeight / 2 ? 0.125F : 0.0F);
                pixels[index(x, y, 0)] = exposure;
                pixels[index(x, y, 1)] = 0.75F * exposure;
                pixels[index(x, y, 2)] = 0.5F * exposure;
                pixels[index(x, y, 3)] = static_cast<float>((x + 3 * y) % 9) * 0.125F;
            }
        }
        pixels[index(0, 0, 3)] = -0.0F;
        ASSERT_EQ(cudaMemcpyAsync(source, pixels.data(), sizeof(pixels), cudaMemcpyHostToDevice, stream), cudaSuccess);

        const auto read = [&](std::uint64_t id, std::array<float, kFrameWords>& image) {
            ASSERT_EQ(render(input, id).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(cudaMemcpyAsync(image.data(), output, sizeof(image), cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        };
        std::array<float, kFrameWords> bypass{};
        ASSERT_NO_FATAL_FAILURE(read(1, bypass));

        constexpr int radius = 2;
        constexpr float amount = 0.5F;
        input.scanner_post.hash = 13;
        input.scanner_post.unsharp_radius = radius;
        input.scanner_post.unsharp_sigma_px = kRadiusTwoUnsharpSigma;
        input.scanner_post.unsharp_amount = amount;
        ASSERT_NO_FATAL_FAILURE(reset());
        std::array<float, kFrameWords> actual{};
        ASSERT_NO_FATAL_FAILURE(read(2, actual));

        const auto reflect = [](int coordinate, int extent) {
            const int period = 2 * extent;
            const int wrapped = ((coordinate % period) + period) % period;
            return std::min(wrapped, period - 1 - wrapped);
        };
        const auto blur = [](const auto& sample, auto sum) {
            using Accumulator = decltype(sum);
            for (std::size_t tap = 0; tap < kRadiusTwoUnsharpTaps.size(); ++tap) {
                const int offset = static_cast<int>(tap) - radius;
                sum = std::fma(static_cast<Accumulator>(sample(offset)),
                               static_cast<Accumulator>(kRadiusTwoUnsharpTaps[tap]),
                               sum);
            }
            return static_cast<float>(sum);
        };
        const auto horizontal = [&](int x, int y, std::size_t channel) {
            const auto sample = [&](int offset) {
                return bypass[index(reflect(x + offset, kWidth), y, channel)];
            };
            return blur(sample, 0.0);
        };

        // The paired renders share the materialized capture path. Interior
        // RGB values make the bypass output a Float32 oracle input without clamping.
        bool differsFromBypass = false;
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    const auto word = index(x, y, channel);
                    ASSERT_GT(bypass[word], 0.0F) << x << ' ' << y << ' ' << channel;
                    ASSERT_LT(bypass[word], 1.0F) << x << ' ' << y << ' ' << channel;
                    const auto vertical = [&](int offset) {
                        return horizontal(x, reflect(y + offset, kHeight), channel);
                    };
                    const float blurred = blur(vertical, 0.0F);
                    const double original = static_cast<double>(bypass[word]);
                    const float expected = static_cast<float>(
                        std::fma(static_cast<double>(amount), original - static_cast<double>(blurred), original));
                    ASSERT_GT(expected, 0.0F) << x << ' ' << y << ' ' << channel;
                    ASSERT_LT(expected, 1.0F) << x << ' ' << y << ' ' << channel;
                    const auto expectedWord = std::bit_cast<std::uint32_t>(expected);
                    differsFromBypass |= expectedWord != std::bit_cast<std::uint32_t>(bypass[word]);
                    EXPECT_EQ(std::bit_cast<std::uint32_t>(actual[word]), expectedWord) << x << ' ' << y << ' ' << channel;
                }
                const auto alpha = index(x, y, 3);
                EXPECT_EQ(std::bit_cast<std::uint32_t>(actual[alpha]), std::bit_cast<std::uint32_t>(pixels[alpha])) << x << ' ' << y;
            }
            const auto row = static_cast<std::size_t>(y) * kPitch;
            for (std::size_t lane = std::size_t{kWidth} * 4; lane < kPitch; ++lane) {
                EXPECT_EQ(std::bit_cast<std::uint32_t>(actual[row + lane]), std::bit_cast<std::uint32_t>(kCanary)) << y << ' ' << lane;
            }
        }
        EXPECT_TRUE(differsFromBypass);
    }

    TEST_F(ProductionScan, NonuniformMaterializedDir) {
        const Input backing(true);
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Planes, true);
        input.scanner_post = {};
        input.scanner_correction = {0, 1.F, 0.F, 1.F};
        // Repeat a two-column bright band vertically to isolate the reflected
        // horizontal FIR. The film effects consumer still requires density planes.
        const auto exposure = [](int x) -> float {
            return x == 2 || x == 3 ? 0.65F : 0.02F;
        };
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                const auto index = static_cast<std::size_t>(y) * kPitch + static_cast<std::size_t>(x) * 4;
                std::fill_n(pixels.data() + index, 3, exposure(x));
            }
        }
        ASSERT_EQ(cudaMemcpyAsync(source, pixels.data(), sizeof(pixels), cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(render(input, 1).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        std::array<float, kFrameWords> actual{};
        ASSERT_EQ(cudaMemcpy(actual.data(), output, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
        const auto uncoupled = [&](int x, std::size_t channel) {
            return kFilmDensity[channel] + kFilmSlope * std::log10(243. * exposure(x));
        };
        const auto local = [&](int x, std::size_t channel) {
            return kDirStrength[channel] * (std::log10(243. * exposure(x)) + 6.) / 12.;
        };
        for (int y = 0; y < kHeight; ++y) {
            const auto row = std::span(actual).subspan(static_cast<std::size_t>(y) * kPitch, kPitch);
            for (int x = 0; x < kWidth; ++x) {
                const auto index = static_cast<std::size_t>(x) * 4;
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    const auto filtered = 0.25 * local(std::max(x - 1, 0), channel) +
                                          0.5 * local(x, channel) +
                                          0.25 * local(std::min(x + 1, kWidth - 1), channel);
                    const auto expected = uncoupled(x, channel) + 4. * kFilmSlope * (local(x, channel) - filtered);
                    const auto measured = -std::log10(std::sqrt(static_cast<double>(row[index + channel])) - 1e-10);
                    EXPECT_NEAR(measured, expected, 5e-5) << x << ' ' << y << ' ' << channel;
                    if (x == 2 || x == 3) {
                        const auto unfiltered = uncoupled(x, channel);
                        EXPECT_GT(std::abs(measured - unfiltered), 1e-3) << x << ' ' << y << ' ' << channel;
                    }
                }
                EXPECT_EQ(row[index + 3], 0.18F);
            }
            for (const auto guard : row.subspan(std::size_t{kWidth} * 4)) {
                EXPECT_EQ(guard, kCanary);
            }
        }
    }

    static FjFilmGrain test_grain_v2() {
        using namespace JuicerCuda::GrainV2;
        // A constant half-transmittance tile provides a valid summed-area
        // bank while the glare and DIR inputs vary spatially.
        static const auto bank = [] {
            std::vector<float> sums(kBankEntries);
            for (int y = 0; y < kTileStride; ++y) {
                for (int x = 0; x < kTileStride; ++x) {
                    sums[static_cast<std::size_t>(y) * kTileStride + x] = 0.5F * static_cast<float>(x * y);
                }
            }
            for (std::size_t tile = 1; tile < kBankEntries / kTileEntries; ++tile) {
                std::copy_n(sums.data(), kTileEntries, sums.data() + tile * kTileEntries);
            }
            return sums;
        }();
        FjFilmGrain grain{};
        grain.bank_hash = 250;
        grain.sums = {bank.data(), bank.size()};
        grain.pitch = grain.sample_pitch = grain.gain = 1.F;
        grain.seed = 32;
        for (auto& record : grain.records) {
            record.maximum_gross = 3.F;
            std::ranges::fill(record.mean_light, 0.5F);
            std::ranges::fill(record.mean_density, 0.30103F);
        }
        return grain;
    }


    class DirLayouts : public ProductionScan {
    protected:
        using Json = nlohmann::json;
        using Observation = JuicerTest::DirObservation;
        using Words = std::array<std::uint32_t, kFrameWords>;
        static constexpr int kPartialSide = 18;
        static constexpr std::size_t kPartialPixels = static_cast<std::size_t>(kPartialSide) * kPartialSide;
        using HalfGridPixels = std::vector<float>;
        struct HalfGridLayout {
            std::string_view unavailablePlane;
            int raw;
            int temp;
            unsigned downsampleLaunches;
        };
        static constexpr std::array kHalfGridLayouts{
            HalfGridLayout{"", 3, 3, 3},
            HalfGridLayout{"spatial DIR filterTempC", 3, 2, 3},
            HalfGridLayout{"spatial DIR filterTempM", 3, 1, 3},
            HalfGridLayout{"spatial DIR rawCorrectionM", 1, 1, 3},
        };

        void SetUp() override {
            ProductionScan::SetUp();
            ASSERT_FALSE(HasFatalFailure());
            std::ifstream fixtureFile(JUICER_DIR_LAYOUT_FIXTURE);
            ASSERT_TRUE(fixtureFile.is_open());
            fixtureFile >> fixture;
        }

        void new_owner() {
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(fj_cuda_destroy(owner, nullptr).category, FJ_STATUS_SUCCESS);
            owner = nullptr;
            ASSERT_EQ(fj_cuda_create(&owner, nullptr).category, FJ_STATUS_SUCCESS);
        }

        void set_frame(const Json& reference) {
            const auto width = reference.at("width").get<int>();
            const auto height = reference.at("height").get<int>();
            const auto origin = reference.at("origin").get<int>();
            const FjRect bounds{origin, origin, origin + width, origin + height};
            frame.source.bounds = frame.destination.bounds = bounds;
            frame.render_window = frame.full_frame_extent = bounds;
            frame.effects_geometry.pixel_definition = {origin, origin, width, height};
            const JuicerCuda::FrameRect sourceBounds{bounds.x1, bounds.y1, bounds.x2, bounds.y2};
            const auto preview = JuicerCuda::make_auto_exposure_preview_descriptor(sourceBounds, sourceBounds, {});
            meter = {bounds, bounds, preview.previewWidth, preview.previewHeight, 0, preview.hash};
            const auto exposures = reference.at("pixels").get<std::vector<float>>();
            const auto rowPixels = static_cast<std::size_t>(width);
            for (std::size_t y = 0; y < static_cast<std::size_t>(height); ++y) {
                for (std::size_t x = 0; x < rowPixels; ++x) {
                    const auto pixel = y * rowPixels + x;
                    const auto offset = y * kPitch + 4 * x;
                    std::fill_n(pixels.data() + offset, 3, exposures[pixel]);
                }
            }
            ASSERT_EQ(cudaMemcpyAsync(source, pixels.data(), sizeof(pixels), cudaMemcpyHostToDevice, stream), cudaSuccess);
            reset();
        }

        FjPreparedHostData prepared(const Json& reference, bool fused, Observation& observation) {
            auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::FusedDir, true);
            input.scanner_correction = {0, 1.F, 0.F, 1.F};
            if (!fused) {
                input.scanner_post = {};
            }
            auto& spatial = input.spatial_dir;
            const auto& bounds = frame.full_frame_extent;
            spatial.full_frame_extent =
                {bounds.x1, bounds.y1, bounds.x2 - bounds.x1, bounds.y2 - bounds.y1};
            const auto& record = wide_filter(fixture, reference.at("width").get<int>(), reference.at("height").get<int>(), 3.);
            spatial.parts[0] = bind_filter(record, observation.boundary, boundaryWeights, false);
            observation.startSigma = spatial.parts[0].sigma_px;
            return input;
        }

        static const Json& wide_filter(const Json& records, int width, int height, double sigma) {
            for (const auto& filter : records.at("filters")) {
                if (filter.at("width") == width && filter.at("height") == height && filter.at("sigma") == sigma) {
                    return filter;
                }
            }
            throw std::runtime_error("missing DIR start pair");
        }

        static FjDirPart bind_filter(const Json& record, FjDirStartView& view, std::vector<double>& weights, bool reduced) {
            FjDirPart part{};
            part.filter = FJ_DIR_WIDE;
            part.participating = 1;
            part.reduced = reduced;
            part.sigma_px = record.at("sigma").get<double>();
            part.share = 1;
            part.factor = 1;
            record.at("step").get_to(part.step);
            record.at("turn").get_to(part.turn);
            view.width = record.at("width").get<int>();
            view.height = record.at("height").get<int>();
            view.identity = part.start_identity = Hash::hash_uint64_values(
                {1, std::bit_cast<std::uint64_t>(part.sigma_px), static_cast<std::uint64_t>(view.width), static_cast<std::uint64_t>(view.height)});
            weights = record.at("starts").get<std::vector<double>>();
            view.weights = {weights.data(), weights.size()};
            return part;
        }

        [[nodiscard]] const Json& half_grid_fixture() const {
            return fixture;
        }

        void set_half_grid_frame(int width, int height, bool contrastStep = false) {
            halfGridPitch = static_cast<std::size_t>(width) * 4 + 3;
            const auto count = halfGridPitch * static_cast<std::size_t>(height);
            if (halfGridPixels.size() != count) {
                halfGridPixels.resize(count);
                float* deviceSource = nullptr;
                ASSERT_EQ(cudaMalloc(&deviceSource, count * sizeof(float)), cudaSuccess);
                halfGridSource.reset(deviceSource);
                float* deviceOutput = nullptr;
                ASSERT_EQ(cudaMalloc(&deviceOutput, count * sizeof(float)), cudaSuccess);
                halfGridOutput.reset(deviceOutput);
            }
            constexpr int origin = -3;
            const FjRect bounds{origin, origin, origin + width, origin + height};
            frame.source.address = reinterpret_cast<std::uintptr_t>(halfGridSource.get());
            frame.destination.address = reinterpret_cast<std::uintptr_t>(halfGridOutput.get());
            frame.source.row_bytes = frame.destination.row_bytes = static_cast<std::ptrdiff_t>(halfGridPitch * sizeof(float));
            frame.source.bounds = frame.destination.bounds = bounds;
            frame.render_window = frame.full_frame_extent = bounds;
            frame.effects_geometry.pixel_definition = {origin, origin, width, height};
            const JuicerCuda::FrameRect sourceBounds{bounds.x1, bounds.y1, bounds.x2, bounds.y2};
            const auto preview = JuicerCuda::make_auto_exposure_preview_descriptor(sourceBounds, sourceBounds, {});
            meter = {bounds, bounds, preview.previewWidth, preview.previewHeight, 0, preview.hash};
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    const auto word = static_cast<std::size_t>(y) * halfGridPitch + static_cast<std::size_t>(x) * 4;
                    halfGridPixels[word] = 0.125F + 0.012F * static_cast<float>((x + 3 * y) % 17);
                    halfGridPixels[word + 1] = 0.25F + 0.02F * static_cast<float>((2 * x + y) % 13);
                    halfGridPixels[word + 2] = 0.375F + 0.015F * static_cast<float>((x + y) % 11);
                    // A broad step survives both wide filters through the final density lookup.
                    if (contrastStep && x + y < width / 2) {
                        for (std::size_t channel = 0; channel < 3; ++channel) {
                            halfGridPixels[word + channel] *= 0.0625F;
                        }
                    }
                    halfGridPixels[word + 3] = 0.5F + 0.03125F * static_cast<float>((x ^ y) % 8);
                }
            }
            ASSERT_EQ(cudaMemcpyAsync(halfGridSource.get(), halfGridPixels.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream), cudaSuccess);
            reset_half_grid_output();
        }

        void reset_half_grid_output() {
            HalfGridPixels canary(halfGridPixels.size(), kCanary);
            ASSERT_EQ(cudaMemcpyAsync(halfGridOutput.get(), canary.data(), canary.size() * sizeof(float), cudaMemcpyHostToDevice, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        }

        enum class DirAccumulation : std::uint8_t {
            First,
            Add,
            IdentityOnly
        };

        FjPreparedHostData half_grid_base(std::uint32_t route, DirAccumulation accumulation) {
            const auto schedule = route == FJ_ROUTE_NEGATIVE_PRINT ? Schedule::Planes : Schedule::FusedDir;
            auto input = backing.prepared(route, schedule, true);
            input.scanner_correction = {0, 1.F, 0.F, 1.F};
            input.dir_couplers.weights[0][0] = -kDirStrength[0];
            const auto& bounds = frame.full_frame_extent;
            auto& spatial = input.spatial_dir;
            spatial.full_frame_extent =
                {bounds.x1, bounds.y1, bounds.x2 - bounds.x1, bounds.y2 - bounds.y1};
            if (schedule == Schedule::Planes) {
                input.effects.render_extent = input.effects.full_frame_extent = spatial.full_frame_extent;
                input.effects.session_seed = frame.session_seed;
                input.effects.clip_token = frame.clip_token;
            }
            for (auto& f : spatial.parts) {
                f = {};
            }
            auto& core = spatial.parts[0];
            core.participating = accumulation != DirAccumulation::First;
            core.share = core.participating ? 0.625 : 0.;
            core.factor = core.participating ? 1.F : 0.F;
            return input;
        }

        FjPreparedHostData half_grid_input(const Json& fixtures, Observation& observation, std::uint32_t route, DirAccumulation accumulation, bool reduced = true) {
            auto input = half_grid_base(route, accumulation);
            if (accumulation == DirAccumulation::IdentityOnly) {
                return input;
            }
            auto& spatial = input.spatial_dir;
            const int samples = spatial.full_frame_extent.width / (reduced ? 2 : 1);
            auto& tail = spatial.parts[3];
            tail = bind_filter(wide_filter(fixtures, samples, samples, 16.), observation.boundary, boundaryWeights, reduced);
            tail.share = 0.375;
            observation.startSigma = tail.sigma_px;
            return input;
        }

        FjPreparedHostData half_grid_pair(const Json& fixtures, Observation& observation, std::uint32_t route, DirAccumulation accumulation) {
            auto input = half_grid_input(fixtures, observation, route, accumulation);
            auto& components = input.spatial_dir.parts;
            components[2] = components[3];
            // Use unequal, non-dyadic decimal weights to exercise both rounding steps.
            components[2].share = 0.01948995F;
            components[3].share -= components[2].share;
            return input;
        }

        void load_tail(std::size_t slot, JuicerTest::CertifiedBoundary& boundary) {
            constexpr std::array sigmas{13.4, 38.09, 69.21};
            constexpr std::array shares{0.00489949, 0.01948995, 0.00561056};
            boundary.part = bind_filter(wide_filter(fixture, 64, 48, sigmas.at(slot)), boundary.view, boundary.weights, true);
            boundary.part.share = shares.at(slot);
        }

        static testing::AssertionResult corrections_ready(const Observation& observation, std::size_t count) {
            // The first failed copy stops the loop. Otherwise readback records stream synchronization.
            if (observation.readback != cudaSuccess) {
                return testing::AssertionFailure() << cudaGetErrorString(observation.readback);
            }
            for (std::size_t channel = 0; channel < 3; ++channel) {
                if (observation.planes[channel].size() != count) {
                    return testing::AssertionFailure() << "Missing correction " << channel;
                }
            }
            return testing::AssertionSuccess();
        }

        FjPreparedHostData thin_print(JuicerTest::CertifiedBoundary& boundary, Observation& observation) {
            auto input = half_grid_base(FJ_ROUTE_NEGATIVE_PRINT, DirAccumulation::IdentityOnly);
            input.effects = {};
            input.scanner_post.glare_roughness = 0.7F;
            input.scanner_post.glare_blur_sigma_px = 0.5F;
            input.scanner_post.glare_blur_radius = 1;
            input.optics = halation_dir_input(backing).optics;
            auto& spatial = input.spatial_dir;
            input.optics.full_frame = spatial.full_frame_extent;
            const auto& grid = spatial.full_frame_extent;
            const auto& record = wide_filter(fixture, grid.width, grid.height, 4.);
            boundary.part = bind_filter(record, boundary.view, boundary.weights, false);
            spatial.parts[0] = boundary.part;
            observation.observeBackingOnly = true;
            observation.certifiedBoundaries = {&boundary, 1};
            observation.useNonIdentityGaussian = true;
            return input;
        }

        struct ThinFrame {
            GaussianObservations* probe = nullptr;
            bool shared = false;
            std::size_t planeBytes = 0;
            JuicerCuda::DeviceLedgerSnapshot live{};
            std::uint64_t generation = 0;

            static void before_scan(void* user) {
                auto& frame = *static_cast<ThinFrame*>(user);
                const auto& observed = *JuicerTest::dirObservation;
                const auto& view = observed.buildScratch;
                ASSERT_NE(observed.carrierOwner, nullptr);
                const auto& root = *observed.carrierOwner;
                frame.live = root.deviceLedger->snapshot();
                frame.generation = root.retainedScratchLeaseGeneration;
                EXPECT_NE(frame.generation, 0U);
                EXPECT_EQ(frame.live.reservedBytes, 0U);
                EXPECT_EQ(frame.live.chargedBytes, frame.live.committedBytes + frame.live.retiringBytes);
                const auto& dir = root.spatialDirScratch;
                EXPECT_EQ(dir.has_owned_filtered_plane(), !frame.shared);
                EXPECT_EQ(root.scannerScratch.blurred == nullptr, frame.shared);
                EXPECT_EQ(observed.glareField, root.sharedTmpPlane);
                EXPECT_NE(observed.glareField, nullptr);
                EXPECT_NE(observed.glareField, observed.glareBlur);
                EXPECT_EQ(observed.glareBlur, frame.shared ? dir.filterTempC : root.scannerScratch.blurred);
                ASSERT_NE(observed.halationCarrier, nullptr);
                EXPECT_EQ(observed.halationCarrierBytes, 3 * frame.planeBytes);
                auto* const base = static_cast<float*>(observed.halationCarrier);
                const auto pixels = frame.planeBytes / sizeof(float);
                frame.probe->candidates = {base, base + pixels, base + 2 * pixels};
                const std::array filtered{view.filteredCorrectionC, view.filteredCorrectionM, view.filteredCorrectionY};
                EXPECT_EQ(observed.scannerRgb, filtered);
                if (frame.shared) {
                    EXPECT_EQ(filtered, (std::array{base, base + pixels, base + 2 * pixels}));
                }
                std::array planes{view.rawCorrectionY, view.rawCorrectionM, view.rawCorrectionC, view.filterTemp, view.filterTempM, view.filterTempC, view.logRawB, view.logRawG, view.logRawR, filtered[0], filtered[1], filtered[2]};
                std::ranges::sort(planes, std::less<>{});
                EXPECT_EQ(std::ranges::adjacent_find(planes), planes.end());
                for (auto* plane : planes) {
                    EXPECT_NE(plane, nullptr);
                }
            }
        };

        void check_half_grid_tails(std::span<const JuicerTest::CertifiedBoundary> boundaries);
        void check_half_grid_abort(unsigned tails, bool reducedBounces = false);

        void read_half_grid_output(HalfGridPixels& words, bool rendered) {
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            words.resize(halfGridPixels.size());
            ASSERT_EQ(cudaMemcpy(words.data(), halfGridOutput.get(), words.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            const auto extent = static_cast<std::size_t>(frame.render_window.x2 - frame.render_window.x1);
            for (std::size_t i = 0; i < words.size(); ++i) {
                if (!rendered || i % halfGridPitch >= extent * 4) {
                    EXPECT_EQ(words[i], kCanary);
                } else if (i % halfGridPitch % 4 == 3) {
                    EXPECT_EQ(std::bit_cast<std::uint32_t>(words[i]), std::bit_cast<std::uint32_t>(halfGridPixels[i]));
                } else {
                    EXPECT_TRUE(std::isfinite(words[i]));
                    EXPECT_NE(words[i], kCanary);
                }
            }
        }

        FjRenderOutcome observe(FjPreparedHostData input, Observation& observation, FjAbortCallback abort = {}) {
            double total = 0;
            for (auto& part : input.spatial_dir.parts) {
                if (part.share > 0) {
                    total += part.share;
                    part.factor = static_cast<float>(part.share / total);
                }
            }
            auto* const previous = std::exchange(JuicerTest::dirObservation, &observation);
            const auto outcome = render(input, ++submissionId, abort);
            JuicerTest::dirObservation = previous;
            EXPECT_TRUE(observation.scannerViewsMatch);
            return outcome;
        }

        FjPreparedHostData blurred_print(
            const Json& reference, Observation& observation, std::uint32_t route = FJ_ROUTE_NEGATIVE_PRINT, Schedule schedule = Schedule::Planes) {
            const auto dir = prepared(reference, true, observation);
            auto input = backing.prepared(route, schedule, true);
            input.spatial_dir = dir.spatial_dir;
            input.spatial_dir.recipe_hash = input.dir_couplers.hash;
            if (schedule == Schedule::Planes) {
                input.effects.render_extent = input.effects.full_frame_extent = dir.spatial_dir.full_frame_extent;
                input.effects.session_seed = frame.session_seed;
                input.effects.clip_token = frame.clip_token;
            }
            input.scanner_post.glare_roughness = 0.7F;
            input.scanner_post.glare_blur_sigma_px = 0.5F;
            input.scanner_post.glare_blur_radius = 1;
            return input;
        }

        void enable_legacy_grain(FjPreparedHostData& input) const {
            static constexpr std::array<std::uint8_t, 1> noise{0};
            input.film_grain = nullptr;
            input.noise = {{noise.data(), noise.size()}, 1, 1, 1, {noise.data(), noise.size()}, {noise.data(), noise.size()}, 1, 1, 1, 1};
            auto& grain = input.grain;
            grain.flags = FJ_GRAIN_ACTIVE;
            grain.recipe_hash = 91;
            grain.session_seed = frame.session_seed;
            grain.clip_token = frame.clip_token;
            grain.render_extent = grain.full_frame_extent = input.spatial_dir.full_frame_extent;
            grain.pixel_size_um = frame.pixel_size_um;
            grain.pitch_px = kHeight;
            grain.sublayer_count = 1;
            grain.debug_scale = grain.size_mix_gain = grain.size_mix_scale = grain.amplitude = 1.F;
            grain.chroma_mix = grain.chroma_independent_weight = 1.F;
            grain.size_mix_weights[0] = 1.F;
            grain.wang_cell_mm = 1.F;
            std::ranges::fill(grain.density_max_cmy, 1.F);
            std::ranges::fill(grain.n_particles_cmy, 1.F);
            std::ranges::fill(grain.od_particle_cmy, 0.1F);
        }

        void read_pixels(Words& words) {
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(words.data(), output, sizeof(words), cudaMemcpyDeviceToHost), cudaSuccess);
            const auto width = static_cast<std::size_t>(frame.render_window.x2 - frame.render_window.x1);
            const auto height = static_cast<std::size_t>(frame.render_window.y2 - frame.render_window.y1);
            for (std::size_t y = 0; y < height; ++y) {
                for (std::size_t x = 0; x < width; ++x) {
                    const auto word = y * kPitch + 4 * x;
                    EXPECT_NE(words[word], std::bit_cast<std::uint32_t>(kCanary));
                    EXPECT_EQ(words[word + 3], std::bit_cast<std::uint32_t>(pixels[word + 3]));
                }
            }
        }

        static void check_glare_binding(const Observation& observation, const JuicerCuda::Resources& resources, bool blurred) {
            EXPECT_GE(observation.scannerViews, 2U);
            ASSERT_NE(observation.glareField, nullptr);
            EXPECT_EQ(observation.glareField, resources.sharedTmpPlane);
            if (blurred) {
                ASSERT_NE(observation.glareBlur, nullptr);
                EXPECT_EQ(observation.glareBlur, resources.scannerScratch.blurred);
                EXPECT_NE(observation.glareBlur, observation.glareField);
                EXPECT_NE(observation.glareBlur, resources.spatialDirScratch.filterTempC);
                EXPECT_NE(resources.scannerGlareKernel.weights, nullptr);
            } else {
                EXPECT_EQ(observation.glareBlur, nullptr);
                EXPECT_EQ(resources.scannerGlareKernel.weights, nullptr);
            }
        }

        static void check_dir_layout(const Observation& observation, Spektrafilm::DirScratchTier tier, int raw, int temp, int cache) {
            const auto& build = observation.buildScratch;
            EXPECT_EQ(build.scratchTier, tier);
            EXPECT_EQ(build.planeRoles.rawCorrectionPlanes, raw);
            EXPECT_EQ(build.planeRoles.filteredCorrectionPlanes, raw == 0 ? 0 : 3);
            EXPECT_EQ(build.planeRoles.filterTempPlanes, temp);
            EXPECT_EQ(build.planeRoles.cachedLogRawPlanes, cache);
            EXPECT_EQ(observation.builds, raw == 0 ? 0U : 1U);
            EXPECT_EQ(observation.availableRawPlanes, raw);
            EXPECT_EQ(observation.availableTempPlanes, temp);
            EXPECT_EQ(observation.finalScratch.scratchTier, build.targetScratchTier);
            EXPECT_EQ(observation.finalScratch.planeRoles.rawCorrectionPlanes, build.targetPlaneRoles.rawCorrectionPlanes);
            EXPECT_EQ(observation.finalScratch.planeRoles.filteredCorrectionPlanes, build.targetPlaneRoles.filteredCorrectionPlanes);
            EXPECT_EQ(observation.finalScratch.planeRoles.filterTempPlanes, build.targetPlaneRoles.filterTempPlanes);
            EXPECT_EQ(observation.cachedPlanes, build.targetPlaneRoles.cachedLogRawPlanes);
        }

        void check_optics_retirement_capacity_failure(bool withSpare) {
            using namespace JuicerCuda;
            const auto& reference = fixture.at("cases").at(0);
            ASSERT_NO_FATAL_FAILURE(set_frame(reference));
            const auto grain = test_grain_v2();
            GaussianObservations probe;
            const ObserveGaussians watch(probe);
            Observation dedicated;
            dedicated.dedicatedGlareBlur = true;
            auto input = blurred_print(reference, dedicated);
            input.film_grain = &grain;
            ASSERT_EQ(observe(input, dedicated).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_NE(probe.resources, nullptr);
            auto& root = *probe.resources;
            auto* const previousBlur = root.scannerScratch.blurred;
            ASSERT_NE(previousBlur, nullptr);
            ASSERT_NO_FATAL_FAILURE(reset());

            Failure failure;
            std::size_t reaped = 0;
            ASSERT_TRUE(reap_retired_allocations(root, reaped, failure)) << failure.diagnostic;
            ASSERT_TRUE(root.retireQueue.empty());
            struct RetirementFault {
                void* olderPlane = nullptr;
                void* sparePlane = nullptr;
                cudaStream_t stream = nullptr;
                std::size_t earlierPolls = 0;
                bool armed = false;
            } fault{.stream = stream};
            ASSERT_TRUE(allocate_owned_device(root, &fault.olderPlane, sizeof(float), "optics witness older plane", failure)) << failure.diagnostic;
            if (withSpare) {
                ASSERT_TRUE(allocate_owned_device(root, &fault.sparePlane, sizeof(float), "optics witness spare plane", failure)) << failure.diagnostic;
            }
            probe.candidates = {fault.olderPlane, fault.sparePlane, previousBlur};
            {
                const std::lock_guard lock(root.m);
                ASSERT_TRUE(retire_ptr_locked(root, fault.olderPlane, sizeof(float), Resources::RetireKind::DeviceFree, stream, "optics witness older plane", failure)) << failure.diagnostic;
            }
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(root.retireQueue.size(), 1U);
            auto* const olderEvent = root.retireQueue.front().completion.get();
            ASSERT_EQ(cudaEventQuery(olderEvent), cudaSuccess);
            // Simulate a pending event so earlier preparation polls leave the completed record in the queue.
            JuicerTest::calls.queryFaultEvent = olderEvent;
            JuicerTest::calls.pendingQueriesBeforeFault = std::numeric_limits<std::size_t>::max();

            Observation shared;
            shared.boundary = dedicated.boundary;
            shared.retiredGlareBlur = previousBlur;
            shared.blurRetirementUser = &fault;
            shared.beforeBlurRetirement = [](Resources& root, void* user) {
                auto& fault = *static_cast<RetirementFault*>(user);
                fault.earlierPolls = std::numeric_limits<std::size_t>::max() - JuicerTest::calls.pendingQueriesBeforeFault;
                ASSERT_EQ(root.retireQueue.size(), 1U);
                EXPECT_EQ(root.retireQueue.front().deviceBuffer.get(), fault.olderPlane);
                if (fault.sparePlane) {
                    Failure retirement;
                    ASSERT_TRUE(retire_ptr_locked(root, fault.sparePlane, sizeof(float), Resources::RetireKind::DeviceFree, fault.stream, "optics witness spare plane", retirement)) << retirement.diagnostic;
                    auto* const spareEvent = root.retireQueue.back().completion.get();
                    ASSERT_EQ(cudaEventSynchronize(spareEvent), cudaSuccess);
                    // This independent charge is available on the following pass.
                    JuicerTest::calls.queryFaultEvent = spareEvent;
                    JuicerTest::calls.pendingQueriesBeforeFault = 1U;
                } else {
                    JuicerTest::calls.queryFaultEvent = nullptr;
                    JuicerTest::calls.pendingQueriesBeforeFault = 0U;
                }
                JuicerTest::calls.deviceFreeFaultPointer = fault.olderPlane;
                JuicerTest::calls.targetedDeviceFreeFault = cudaErrorMemoryAllocation;
                fault.armed = true;
            };
            const auto scanReadbacks = JuicerTest::calls.scanErrorReadbacks;
            const auto result = observe(input, shared);
            const bool consumedFreeFault = JuicerTest::calls.targetedDeviceFreeFault == cudaSuccess;
            JuicerTest::calls.queryFaultEvent = nullptr;
            JuicerTest::calls.pendingQueriesBeforeFault = 0U;
            JuicerTest::calls.deviceFreeFaultPointer = nullptr;
            JuicerTest::calls.targetedDeviceFreeFault = cudaSuccess;

            EXPECT_TRUE(fault.armed);
            EXPECT_GT(fault.earlierPolls, 0U);
            EXPECT_TRUE(consumedFreeFault);
            EXPECT_EQ(result.status.category, FJ_STATUS_ALLOCATION_FAILURE) << diagnostic;
            EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
            EXPECT_EQ(result.status.native_code, cudaErrorMemoryAllocation);
            EXPECT_TRUE(diagnostic.starts_with("CUDA device buffer free failed")) << diagnostic;
            EXPECT_EQ(result.flags, FJ_RENDER_ADMITTED);
            EXPECT_EQ(shared.blurRetireAttempts, 1U);
            EXPECT_EQ(shared.reclaimsAfterFault, 0U);
            EXPECT_EQ(shared.builds, 0U);
            EXPECT_EQ(shared.scannerViews, 0U);
            EXPECT_EQ(JuicerTest::calls.scanErrorReadbacks, scanReadbacks);
            EXPECT_EQ(root.scannerScratch.blurred, previousBlur);

            // The abort path can reclaim the older record after reporting the miss.
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            std::array<float, kFrameWords> actual{};
            ASSERT_EQ(cudaMemcpy(actual.data(), output, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_TRUE(std::ranges::all_of(actual, [](float value) {
                return value == kCanary;
            }));
            ASSERT_TRUE(reap_retired_allocations(root, reaped, failure)) << failure.diagnostic;
            EXPECT_EQ(probe.frees[0], 1U);
            EXPECT_EQ(probe.frees[1], withSpare ? 1U : 0U);
            EXPECT_EQ(probe.frees[2], 0U);
            EXPECT_EQ(root.retireBytes, 0U);
            const auto ledger = root.deviceLedger;
            const auto key = root.ownerContextKey;
            const auto epoch = root.contextEpoch;
            ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
            EXPECT_EQ(probe.frees[0], 1U);
            EXPECT_EQ(probe.frees[1], withSpare ? 1U : 0U);
            EXPECT_EQ(probe.frees[2], 1U);
            EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
        }

        void compare_layout(const Json& reference, const Observation& observation, Words& words) {
            ASSERT_EQ(observation.readback, cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(words.data(), output, sizeof(words), cudaMemcpyDeviceToHost), cudaSuccess);
            const auto tolerance = fixture.at("tolerance").get<double>();
            const auto width = reference.at("width").get<std::size_t>();
            const auto height = reference.at("height").get<std::size_t>();
            const auto logs = reference.at("log_exposure").get<std::vector<double>>();
            const auto correction = reference.at("arrival").get<std::array<std::vector<double>, 3>>();
            const auto expected = reference.at("output").get<std::array<std::vector<double>, 3>>();
            for (std::size_t channel = 0; channel < 3; ++channel) {
                ASSERT_EQ(observation.planes[channel].size(), logs.size());
                for (std::size_t index = 0; index < logs.size(); ++index) {
                    // The fixture uses RGB record order and the device stores Y/M/C.
                    EXPECT_NEAR(observation.planes[channel][index], correction[2 - channel][index], tolerance) << channel << ' ' << index;
                }
                const auto& cache = observation.planes[3 + channel];
                if (channel < static_cast<std::size_t>(observation.cachedPlanes)) {
                    ASSERT_EQ(cache.size(), logs.size());
                    for (std::size_t index = 0; index < logs.size(); ++index) {
                        EXPECT_NEAR(cache[index], logs[index], tolerance) << channel << ' ' << index;
                    }
                } else {
                    EXPECT_TRUE(cache.empty());
                }
            }
            for (std::size_t y = 0; y < kHeight; ++y) {
                for (std::size_t x = 0; x < kPitch; ++x) {
                    const auto word = y * kPitch + x;
                    if (y >= height || x >= 4 * width) {
                        EXPECT_EQ(words[word], std::bit_cast<std::uint32_t>(kCanary));
                    } else if (x % 4 == 3) {
                        EXPECT_EQ(words[word], std::bit_cast<std::uint32_t>(pixels[word]));
                    } else {
                        const auto pixel = y * width + x / 4;
                        EXPECT_NEAR(std::bit_cast<float>(words[word]), expected[x % 4][pixel], tolerance) << x << ' ' << y;
                    }
                }
            }
            std::printf("DIR layout %zux%zu raw=%d temp=%d cache=%d output words", width, height, observation.availableRawPlanes, observation.availableTempPlanes, observation.cachedPlanes);
            for (const auto word : words) {
                std::printf(" %08x", word);
            }
            std::printf("\n");
            for (int channel = 0; channel < observation.cachedPlanes; ++channel) {
                std::printf("DIR cache %d words", channel);
                for (const auto value : observation.planes[3 + static_cast<std::size_t>(channel)]) {
                    std::printf(" %08x", std::bit_cast<std::uint32_t>(value));
                }
                std::printf("\n");
            }
        }

        Json fixture;
        Input backing{true};
        std::vector<double> boundaryWeights;
        std::uint64_t submissionId = 0;
        std::unique_ptr<float, decltype(&cudaFree)> halfGridSource{nullptr, cudaFree};
        std::unique_ptr<float, decltype(&cudaFree)> halfGridOutput{nullptr, cudaFree};
        std::size_t halfGridPitch = 0;
        HalfGridPixels halfGridPixels;
    };

    TEST_F(DirLayouts, InvalidReducedBounceDescriptors) {
        auto input = halation_dir_input(backing);
        add_reduced_bounces(input);
        auto& red = input.optics.scatter_halation.channels[0];
        JuicerCuda::PreparedDescriptors descriptors;
        std::string error;
        const auto decode = [&](int width, int height) {
            return JuicerCuda::decode_prepared_descriptors(input, descriptors, error, {0, 0, width, height});
        };
        ASSERT_TRUE(decode(8, 8)) << error;
        ASSERT_TRUE(descriptors.halation);
        EXPECT_TRUE(descriptors.halation->channels[0].bounce[1].halfGrid);
        EXPECT_FALSE(decode(8, 9));
        EXPECT_FALSE(decode(9, 8));
        EXPECT_FALSE(decode(8, 6));
        EXPECT_FALSE(decode(6, 8));
        for (auto* filter : {&red.core, &red.tail[0], &red.bounce[0], &red.bounce[3]}) {
            const auto prior = *filter;
            *filter = red.bounce[1];
            EXPECT_FALSE(decode(8, 8));
            *filter = prior;
        }
        red.total_strength = 0.F;
        EXPECT_FALSE(decode(8, 8));
        red.total_strength = 0.25F;
        red.bounce[1] = red.core;
        red.bounce[1].kind |= FJ_HALATION_HALF_GRID;
        EXPECT_FALSE(decode(8, 8));
    }

    TEST_F(DirLayouts, WideHalationDescriptorValidation) {
        auto input = halation_dir_input(backing);
        add_reduced_bounces(input);
        auto& red = input.optics.scatter_halation.channels[0];
        constexpr FjHalationGaussian wide{FJ_HALATION_YVV_REPLICATE_WIDE, 0, {}, {0.03F, 0.003F, 0.07F, 0.F}};
        red.core = wide;
        red.bounce[1] = wide;
        red.bounce[1].kind |= FJ_HALATION_HALF_GRID;
        JuicerCuda::PreparedDescriptors descriptors;
        std::string error;
        const auto decode = [&] {
            return JuicerCuda::decode_prepared_descriptors(input, descriptors, error, {0, 0, 8, 8});
        };
        ASSERT_TRUE(decode()) << error;
        ASSERT_TRUE(descriptors.halation);
        const auto& reduced = descriptors.halation->channels[0].bounce[1];
        EXPECT_EQ(reduced.kind, ScatterHalationGaussianKind::YvvReplicateWide);
        EXPECT_TRUE(reduced.halfGrid);
        EXPECT_TRUE(std::ranges::equal(reduced.yvv, wide.yvv));
        for (const auto kind : {4U, 5U, 9U, 10U, 11U, 12U, 13U, 14U, 15U, 16U, 256U}) {
            red.core.kind = kind;
            EXPECT_FALSE(decode()) << kind;
        }
        for (int i = 0; i < 3; ++i) {
            for (const float invalid : {-1.F, 0.F, 1.F, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
                red.core = wide;
                red.core.yvv[i] = invalid;
                EXPECT_FALSE(decode());
            }
        }
        for (const float invalid : {-0.F, 1.F}) {
            red.core = wide;
            red.core.yvv[3] = invalid;
            EXPECT_FALSE(decode());
            red.core = wide;
            red.core.fir_weights[18] = invalid;
            EXPECT_FALSE(decode());
        }
        red.core = wide;
        red.core.radius = 1;
        EXPECT_FALSE(decode());
        red.core = wide;
        red.core.kind = FJ_HALATION_YVV_REPLICATE_FACTORED;
        ASSERT_TRUE(decode()) << error;
        red.core.yvv[2] = 1.F;
        EXPECT_FALSE(decode());
    }

    TEST_F(DirLayouts, ReducedBounceScratchParity) {
        const auto boundary = half_grid_fixture();
        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(kPartialSide, kPartialSide, true));
        for (const auto route : {FJ_ROUTE_NEGATIVE_DIRECT, FJ_ROUTE_NEGATIVE_PRINT}) {
            HalfGridPixels borrowed;
            for (const bool dedicated : {false, true}) {
                ASSERT_NO_FATAL_FAILURE(new_owner());
                ASSERT_NO_FATAL_FAILURE(reset_half_grid_output());
                Observation observation;
                if (dedicated) {
                    observation.unavailablePlane = "spatial DIR rawCorrectionM";
                    observation.failAllocationOnce = true;
                }
                auto input = half_grid_input(boundary, observation, route, DirAccumulation::First);
                add_reduced_bounces(input);
                ASSERT_EQ(observe(input, observation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                EXPECT_EQ(observation.halationFilterAllocations, dedicated ? 1U : 0U);
                HalfGridPixels rendered;
                ASSERT_NO_FATAL_FAILURE(read_half_grid_output(rendered, true));
                if (dedicated) {
                    EXPECT_EQ(rendered, borrowed);
                } else {
                    borrowed = rendered;
                }
            }
        }
    }

    TEST_F(DirLayouts, ReducedBounceBorderParity) {
        constexpr int width = 18;
        constexpr int height = 10;
        constexpr std::size_t stride = width + 3;
        constexpr std::size_t area = static_cast<std::size_t>(width) * height;
        constexpr std::size_t plane = stride * height;
        constexpr std::size_t count = 3 * plane + 2 * area + 1;
        float* memory = nullptr;
        ASSERT_EQ(cudaMalloc(&memory, count * sizeof(float)), cudaSuccess);
        const std::unique_ptr<float, decltype(&cudaFree)> storage(memory, cudaFree);
        auto input = halation_dir_input(backing);
        add_reduced_bounces(input);
        input.optics.scatter_halation.scatter_amount = 0.F;
        std::string error;
        JuicerCuda::PreparedDescriptors descriptors;
        ASSERT_TRUE(JuicerCuda::decode_prepared_descriptors(input, descriptors, error, {0, 0, width, height})) << error;
        ASSERT_TRUE(descriptors.halation);
        auto& schedule = *descriptors.halation;
        auto& red = schedule.channels[0];
        red.totalStrength = 0.317F;
        JuicerCuda::ScatterHalationPreparedView view{};
        view.descriptor = &schedule;
        view.fullFrameWidth = width;
        view.fullFrameHeight = height;
        view.currentCarrier = {memory, memory + plane, memory + 2 * plane, stride};
        view.filterTemp = memory + 3 * plane;
        view.weightedAccumulation = view.filterTemp + area;
        std::vector<float> raster(count, kCanary);
        std::vector<float> result(count);
        std::vector<float> reference(count);
        const auto launch = [&](const JuicerCuda::ScatterHalationPreparedView& preparedView, std::vector<float>& output) {
            ASSERT_EQ(cudaMemcpyAsync(memory, raster.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream), cudaSuccess);
            ASSERT_EQ(JuicerCuda::launch_scatter_halation(preparedView, stream).status, cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(output.data(), memory, count * sizeof(float), cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            EXPECT_EQ(output.back(), kCanary);
            EXPECT_TRUE(std::equal(output.begin() + plane, output.begin() + 3 * plane, raster.begin() + plane));
            for (std::size_t y = 0; y < height; ++y) {
                for (std::size_t x = width; x < stride; ++x) {
                    EXPECT_EQ(output[y * stride + x], kCanary);
                }
            }
        };
        const auto bits = [](float value) {
            return std::bit_cast<std::uint32_t>(value);
        };
        const auto run = [&](std::vector<float>& accumulation) {
            const auto bounceCount = schedule.bounceCount;
            const bool reducedLast = red.bounce[bounceCount - 1].halfGrid;
            for (const bool renormalize : {false, true}) {
                SCOPED_TRACE(renormalize);
                schedule.renormalize = renormalize;
                ASSERT_NO_FATAL_FAILURE(launch(view, result));
                const auto* sum = result.data() + 3 * plane + area;
                if (reducedLast) {
                    // A zero-weight identity bounce preserves the finite, nonnegative sum
                    // in this raster and forces the original packed store and separate blend.
                    ASSERT_LT(bounceCount, red.bounce.size());
                    auto separate = schedule;
                    separate.channels[0].bounce[bounceCount] = {};
                    separate.bounceWeights[bounceCount] = 0.F;
                    ++separate.bounceCount;
                    auto referenceView = view;
                    referenceView.descriptor = &separate;
                    ASSERT_NO_FATAL_FAILURE(launch(referenceView, reference));
                    sum = reference.data() + 3 * plane + area;
                }
                for (std::size_t y = 0; y < height; ++y) {
                    for (std::size_t x = 0; x < width; ++x) {
                        const auto pitchIndex = y * stride + x;
                        if (reducedLast) {
                            EXPECT_EQ(bits(result[pitchIndex]), bits(reference[pitchIndex])) << y << ' ' << x;
                        }
                        const float added = std::fma(red.totalStrength, sum[y * width + x], raster[pitchIndex]);
                        const float expected = renormalize ? added / (1.F + red.totalStrength) : added;
                        EXPECT_EQ(bits(result[pitchIndex]), bits(expected)) << y << ' ' << x;
                    }
                }
                accumulation.assign(sum, sum + area);
            }
        };
        const auto filters = red.bounce;
        const auto weights = schedule.bounceWeights;
        std::vector<float> pair;
        using Kind = ScatterHalationGaussianKind;
        for (const auto kind : {Kind::YvvReplicate, Kind::YvvReplicateFactored, Kind::YvvReplicateWide}) {
            SCOPED_TRACE(static_cast<int>(kind));
            red.bounce = filters;
            if (kind != Kind::YvvReplicate) {
                for (const int index : {1, 2}) {
                    auto& filter = red.bounce[index];
                    filter.kind = kind;
                    filter.yvv = {0.5F, index == 1 ? 0.5F : 0.25F, 0.125F, 0.F};
                }
            }
            for (std::size_t y = 0; y < height; ++y) {
                std::fill_n(raster.begin() + static_cast<std::ptrdiff_t>(y * stride), width, 1.F);
            }
            schedule.bounceCount = 3;
            schedule.bounceWeights = weights;
            ASSERT_NO_FATAL_FAILURE(run(pair));
            for (const float sample : pair) {
                EXPECT_FLOAT_EQ(sample, 1.F);
            }
            for (std::size_t y = 0; y < height; ++y) {
                std::fill_n(raster.begin() + static_cast<std::ptrdiff_t>(y * stride), width, 0.F);
            }
            raster[0] = 1.F;
            raster[4 * stride + 9] = 0.375F;
            ASSERT_NO_FATAL_FAILURE(run(pair));
            const auto pairedFilters = red.bounce;
            const auto isolate = [&](const ScatterHalationGaussianDescriptor& filter, std::vector<float>& samples) {
                red.bounce = {};
                if (filter.halfGrid) {
                    schedule.bounceCount = 2;
                    schedule.bounceWeights = {0.F, 1.F};
                    red.bounce[1] = filter;
                } else {
                    schedule.bounceCount = 1;
                    schedule.bounceWeights = {1.F};
                    red.bounce[0] = filter;
                }
                ASSERT_NO_FATAL_FAILURE(run(samples));
            };
            std::array<std::vector<float>, 3> isolated;
            for (std::size_t i = 0; i < isolated.size(); ++i) {
                ASSERT_NO_FATAL_FAILURE(isolate(pairedFilters[i], isolated[i]));
            }
            EXPECT_NE(isolated[1], isolated[2]);
            bool orderSensitive = false;
            for (std::size_t i = 0; i < area; ++i) {
                const float prior = weights[0] * isolated[0][i];
                const float expected = std::fma(weights[2], isolated[2][i], std::fma(weights[1], isolated[1][i], prior));
                EXPECT_EQ(std::bit_cast<std::uint32_t>(pair[i]), std::bit_cast<std::uint32_t>(expected));
                orderSensitive |= expected != std::fma(weights[1], isolated[1][i], std::fma(weights[2], isolated[2][i], prior));
            }
            EXPECT_TRUE(orderSensitive);

            // Full-size runs of the same recurrences distinguish a grid error from a slot error.
            auto fullSecondFilter = pairedFilters[1];
            auto fullThirdFilter = pairedFilters[2];
            fullSecondFilter.halfGrid = false;
            fullThirdFilter.halfGrid = false;
            std::vector<float> fullSecond;
            std::vector<float> fullThird;
            ASSERT_NO_FATAL_FAILURE(isolate(fullSecondFilter, fullSecond));
            ASSERT_NO_FATAL_FAILURE(isolate(fullThirdFilter, fullThird));
            ASSERT_NE(fullSecond, isolated[1]);
            ASSERT_NE(fullThird, isolated[2]);
            ASSERT_NE(fullSecond, fullThird);

            // Only bounce 3 qualifies. It must add to both full-grid contributions at its own weight.
            red.bounce = pairedFilters;
            red.bounce[1] = fullSecondFilter;
            schedule.bounceCount = 3;
            schedule.bounceWeights = weights;
            std::vector<float> thirdOnly;
            ASSERT_NO_FATAL_FAILURE(run(thirdOnly));
            for (std::size_t i = 0; i < area; ++i) {
                const float prior = std::fma(weights[1], fullSecond[i], weights[0] * isolated[0][i]);
                const float expected = std::fma(weights[2], isolated[2][i], prior);
                EXPECT_EQ(std::bit_cast<std::uint32_t>(thirdOnly[i]), std::bit_cast<std::uint32_t>(expected)) << i;
            }

            // Bounce 2 reconstructs to the packed sum before the full-grid bounce 3.
            red.bounce = pairedFilters;
            red.bounce[2] = fullThirdFilter;
            std::vector<float> secondThenFull;
            ASSERT_NO_FATAL_FAILURE(run(secondThenFull));
            for (std::size_t i = 0; i < area; ++i) {
                const float prior = std::fma(weights[1], isolated[1][i], weights[0] * isolated[0][i]);
                const float expected = std::fma(weights[2], fullThird[i], prior);
                EXPECT_EQ(bits(secondThenFull[i]), bits(expected)) << i;
            }

            // Resume on the full grid at bounce 4 after the shared reconstruction.
            red.bounce = pairedFilters;
            red.bounce[3] = fullSecondFilter;
            red.bounce[4] = fullThirdFilter;
            schedule.bounceCount = 5;
            schedule.bounceWeights = {16.F / 31.F, 8.F / 31.F, 4.F / 31.F, 2.F / 31.F, 1.F / 31.F};
            const auto& fiveWeights = schedule.bounceWeights;
            std::vector<float> five;
            ASSERT_NO_FATAL_FAILURE(run(five));
            for (std::size_t i = 0; i < area; ++i) {
                float expected = fiveWeights[0] * isolated[0][i];
                expected = std::fma(fiveWeights[1], isolated[1][i], expected);
                expected = std::fma(fiveWeights[2], isolated[2][i], expected);
                expected = std::fma(fiveWeights[3], fullSecond[i], expected);
                expected = std::fma(fiveWeights[4], fullThird[i], expected);
                EXPECT_EQ(std::bit_cast<std::uint32_t>(five[i]), std::bit_cast<std::uint32_t>(expected)) << i;
            }
        }
        // A unit recurrence isolates the box average and centre-aligned interpolation.
        schedule.bounceCount = 2;
        schedule.bounceWeights = {0.F, 1.F};
        red.bounce = {};
        red.bounce[1] = filters[1];
        red.bounce[1].yvv = {1.F, 0.F, 0.F, 0.F};
        ASSERT_NO_FATAL_FAILURE(run(pair));
        EXPECT_EQ(pair[0], 0.25F);
        EXPECT_EQ(pair[1], 0.1875F);
        EXPECT_EQ(pair[width + 1], 0.140625F);
        EXPECT_EQ(pair[2], 0.0625F);
        EXPECT_EQ(pair.back(), 0.F);
        raster[0] = 0.F;
        raster[(height - 1) * stride + width - 1] = 1.F;
        ASSERT_NO_FATAL_FAILURE(run(pair));
        EXPECT_EQ(pair.back(), 0.25F);
        EXPECT_EQ(pair[area - 2], 0.1875F);
        EXPECT_EQ(pair[area - width - 2], 0.140625F);
        EXPECT_EQ(pair[area - 3], 0.0625F);
        EXPECT_EQ(pair.front(), 0.F);
    }

    TEST_F(DirLayouts, HalfGridDispatchByLayout) {
        const auto boundary = half_grid_fixture();
        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(kPartialSide, kPartialSide));
        for (const auto route : {FJ_ROUTE_NEGATIVE_DIRECT, FJ_ROUTE_NEGATIVE_PRINT}) {
            SCOPED_TRACE(route);
            constexpr auto count = kPartialPixels;
            const bool fused = route == FJ_ROUTE_NEGATIVE_DIRECT;
            std::array<std::vector<float>, 3> firstPlanes;
            for (const auto accumulation : {DirAccumulation::First, DirAccumulation::Add}) {
                SCOPED_TRACE(static_cast<int>(accumulation));
                const bool first = accumulation == DirAccumulation::First;
                Observation baseline;
                Observation identity;
                HalfGridPixels baselineOutput{};
                // The additive reference combines the separately dispatched
                // first-active tail and identity lanes in accumulator order.
                if (!first) {
                    ASSERT_NO_FATAL_FAILURE(new_owner());
                    ASSERT_EQ(observe(half_grid_input(boundary, identity, route, DirAccumulation::IdentityOnly), identity).status.category,
                              FJ_STATUS_SUCCESS)
                        << diagnostic;
                    ASSERT_TRUE(corrections_ready(identity, kPartialPixels));
                    EXPECT_EQ(identity.halfGridDownsamples, 0U);
                }
                for (const auto& layout : kHalfGridLayouts) {
                    if (!fused && layout.temp != 3) {
                        continue;
                    }
                    SCOPED_TRACE(layout.unavailablePlane);
                    ASSERT_NO_FATAL_FAILURE(new_owner());
                    ASSERT_NO_FATAL_FAILURE(reset_half_grid_output());
                    Observation observation;
                    observation.unavailablePlane = layout.unavailablePlane;
                    const auto input = half_grid_input(boundary, observation, route, accumulation);
                    ASSERT_EQ(input.spatial_dir.parts[3].reduced, 1U);
                    ASSERT_EQ(observe(input, observation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                    EXPECT_EQ(observation.builds, 1U);
                    EXPECT_EQ(observation.finalLayouts, 1U);
                    EXPECT_EQ(observation.fusedDirScanner, fused);
                    ASSERT_TRUE(corrections_ready(observation, kPartialPixels));
                    EXPECT_EQ(observation.halfGridExtent, (std::array<unsigned, 2>{9, 9}));
                    EXPECT_EQ(observation.halfGridWidePasses, 3U);
                    EXPECT_EQ(observation.fullGridWidePasses, 0U);
                    EXPECT_EQ(observation.halfGridDownsamples, layout.downsampleLaunches);
                    EXPECT_EQ(observation.halfGridInitializedChannels, first ? 3U : 0U);
                    EXPECT_EQ(observation.halfGridAccumulatedChannels, first ? 0U : 3U);
                    EXPECT_EQ(observation.availableRawPlanes, layout.raw);
                    EXPECT_EQ(observation.availableTempPlanes, layout.temp);
                    EXPECT_EQ(observation.failedAllocations != 0, !layout.unavailablePlane.empty());
                    HalfGridPixels outputPixels{};
                    ASSERT_NO_FATAL_FAILURE(read_half_grid_output(outputPixels, true));

                    for (std::size_t c = 0; c < 3; ++c) {
                        ASSERT_EQ(observation.planes[c].size(), count);
                        if (!first) {
                            ASSERT_EQ(identity.planes[c].size(), count);
                            ASSERT_EQ(firstPlanes[c].size(), count);
                            for (std::size_t p = 0; p < count; ++p) {
                                const auto previous = identity.planes[c][p];
                                const volatile float weighted = 0.375F * (firstPlanes[c][p] - previous);
                                const float expected = previous + weighted;
                                ASSERT_EQ(std::bit_cast<std::uint32_t>(observation.planes[c][p]), std::bit_cast<std::uint32_t>(expected)) << p;
                            }
                        }
                    }
                    if (layout.unavailablePlane.empty()) {
                        if (first) {
                            const auto& positive = observation.planes[0];
                            const auto& negative = observation.planes[2];
                            EXPECT_GT(*std::min_element(positive.begin(), positive.end()), 0.F);
                            EXPECT_LT(*std::max_element(negative.begin(), negative.end()), 0.F);
                            EXPECT_NE(positive.front(), positive.back());
                            std::copy_n(observation.planes.begin(), 3, firstPlanes.begin());
                        }
                        baseline = std::move(observation);
                        baselineOutput = outputPixels;
                    } else {
                        for (std::size_t c = 0; c < 3; ++c) {
                            ASSERT_EQ(baseline.planes[c].size(), count);
                            for (std::size_t p = 0; p < count; ++p) {
                                ASSERT_EQ(std::bit_cast<std::uint32_t>(observation.planes[c][p]), std::bit_cast<std::uint32_t>(baseline.planes[c][p])) << p;
                            }
                        }
                        ASSERT_EQ(outputPixels.size(), baselineOutput.size());
                        for (std::size_t i = 0; i < outputPixels.size(); ++i) {
                            ASSERT_EQ(std::bit_cast<std::uint32_t>(outputPixels[i]), std::bit_cast<std::uint32_t>(baselineOutput[i])) << i;
                        }
                    }
                }
            }
        }
    }

    TEST_F(DirLayouts, HalfGridPairMatchesSequentialBits) {
        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(kPartialSide, kPartialSide));
        check_half_grid_tails({});
    }

    TEST_F(DirLayouts, HalfGridPairKeepsDistinctFilters) {
        std::array<JuicerTest::CertifiedBoundary, 2> boundaries{};
        ASSERT_NO_FATAL_FAILURE(load_tail(2U - 1, boundaries[0]));
        ASSERT_NO_FATAL_FAILURE(load_tail(3U - 1, boundaries[1]));
        const auto& first = boundaries[0].part;
        const auto& second = boundaries[1].part;
        ASSERT_NE(first.start_identity, second.start_identity);
        ASSERT_NE(first.sigma_px, second.sigma_px);
        ASSERT_NE(first.step[0], second.step[0]);
        ASSERT_GT(first.share, 0.F);
        ASSERT_GT(second.share, 0.F);
        ASSERT_NE(first.share, second.share);
        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(128, 96, true));
        ASSERT_NO_FATAL_FAILURE(check_half_grid_tails(boundaries));

        // Fixed weights isolate the effect of binding a filter to the wrong slot.
        Observation reference;
        HalfGridPixels expected;
        for (const auto& slots : {std::array{0U, 1U}, std::array{1U, 0U}, std::array{0U, 0U}, std::array{1U, 1U}}) {
            SCOPED_TRACE(testing::PrintToString(slots));
            ASSERT_NO_FATAL_FAILURE(new_owner());
            ASSERT_NO_FATAL_FAILURE(reset_half_grid_output());
            auto input = half_grid_base(FJ_ROUTE_NEGATIVE_DIRECT, DirAccumulation::First);
            auto& components = input.spatial_dir.parts;
            for (std::size_t i = 0; i < 2; ++i) {
                components[i + 2] = boundaries[slots[i]].part;
                components[i + 2].share = boundaries[i].part.share;
            }
            Observation result;
            result.certifiedBoundaries = boundaries;
            ASSERT_EQ(observe(input, result).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_TRUE(corrections_ready(result, std::size_t{128} * 96));
            EXPECT_EQ(result.halfGridDownsamples, 3U);
            HalfGridPixels outputPixels;
            ASSERT_NO_FATAL_FAILURE(read_half_grid_output(outputPixels, true));
            if (slots == std::array{0U, 1U}) {
                reference = std::move(result);
                expected = std::move(outputPixels);
            } else {
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    EXPECT_NE(result.planes[channel], reference.planes[channel]);
                }
                EXPECT_NE(outputPixels, expected);
            }
        }
    }

    TEST_F(DirLayouts, ReadbackFailureInvalidatesPlanes) {
        Observation sequential;
        Observation shared;
        for (auto* result : {&sequential, &shared}) {
            for (std::size_t channel = 0; channel < 3; ++channel) {
                result->planes[channel].resize(64);
            }
            ASSERT_TRUE(corrections_ready(*result, 64));
            result->readback = cudaErrorInvalidValue;
            EXPECT_FALSE(corrections_ready(*result, 64));
        }
        EXPECT_EQ(sequential.planes, shared.planes);
    }

    TEST_F(DirLayouts, HalfGridTripleMatchesSequential) {
        std::array<JuicerTest::CertifiedBoundary, 3> boundaries{};
        ASSERT_NO_FATAL_FAILURE(load_tail(1U - 1, boundaries[0]));
        ASSERT_NO_FATAL_FAILURE(load_tail(2U - 1, boundaries[1]));
        ASSERT_NO_FATAL_FAILURE(load_tail(3U - 1, boundaries[2]));
        const auto& first = boundaries[0].part;
        ASSERT_GE(first.sigma_px, 8.F);
        ASSERT_LT(first.sigma_px, 16.F);
        for (std::size_t i = 1; i < boundaries.size(); ++i) {
            const auto& previous = boundaries[i - 1].part;
            const auto& current = boundaries[i].part;
            ASSERT_LT(previous.sigma_px, current.sigma_px);
            ASSERT_NE(previous.start_identity, current.start_identity);
            ASSERT_NE(previous.step[0], current.step[0]);
            ASSERT_NE(previous.share, current.share);
        }
        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(128, 96, true));
        ASSERT_NO_FATAL_FAILURE(check_half_grid_tails(boundaries));

        // Both modes could bind the same wrong filter. Varying only slot 1 exposes that shared error.
        Observation reference;
        HalfGridPixels expected;
        for (const auto firstFilter : {0U, 1U, 2U}) {
            SCOPED_TRACE(firstFilter);
            ASSERT_NO_FATAL_FAILURE(new_owner());
            ASSERT_NO_FATAL_FAILURE(reset_half_grid_output());
            auto input = half_grid_base(FJ_ROUTE_NEGATIVE_DIRECT, DirAccumulation::First);
            auto& components = input.spatial_dir.parts;
            components[1] = boundaries[firstFilter].part;
            components[1].share = first.share;
            components[2] = boundaries[1].part;
            components[3] = boundaries[2].part;
            Observation result;
            result.certifiedBoundaries = boundaries;
            ASSERT_EQ(observe(input, result).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_TRUE(corrections_ready(result, std::size_t{128} * 96));
            EXPECT_EQ(result.halfGridDownsamples, 3U);
            HalfGridPixels outputPixels;
            ASSERT_NO_FATAL_FAILURE(read_half_grid_output(outputPixels, true));
            if (firstFilter == 0) {
                reference = std::move(result);
                expected = std::move(outputPixels);
            } else {
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    EXPECT_NE(result.planes[channel], reference.planes[channel]);
                }
                EXPECT_NE(outputPixels, expected);
            }
        }
    }

    TEST_F(DirLayouts, HalfGridOrderWithZeroWeights) {
        const auto& records = half_grid_fixture();
        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(kPartialSide, kPartialSide));
        Observation identity;
        Observation tail;
        const auto route = FJ_ROUTE_NEGATIVE_DIRECT;
        ASSERT_EQ(observe(half_grid_base(route, DirAccumulation::IdentityOnly), identity).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(observe(half_grid_input(records, tail, route, DirAccumulation::First), tail).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_TRUE(corrections_ready(identity, kPartialPixels));
        ASSERT_TRUE(corrections_ready(tail, kPartialPixels));
        // Skipped slots do not interrupt a reduced suffix. Non-reduced
        // contributions must precede it, even when the core is absent.
        for (const unsigned identitySlot : {0U, 1U, 2U, 3U}) {
            Observation observed;
            auto input = half_grid_input(records, observed, route, DirAccumulation::First);
            auto& parts = input.spatial_dir.parts;
            if (identitySlot == 3) {
                std::swap(parts[1], parts[3]);
            }
            parts[identitySlot].share = 0.625;
            parts[identitySlot].participating = 1;
            const auto outcome = observe(input, observed);
            if (identitySlot == 3) {
                EXPECT_EQ(outcome.status.category, FJ_STATUS_UNSUPPORTED_INPUT) << diagnostic;
                EXPECT_EQ(observed.builds, 0U);
                continue;
            }
            ASSERT_EQ(outcome.status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_TRUE(corrections_ready(observed, kPartialPixels));
            for (std::size_t channel = 0; channel < 3; ++channel) {
                for (std::size_t i = 0; i < kPartialPixels; ++i) {
                    const float prior = identity.planes[channel][i];
                    const float delta = tail.planes[channel][i] - prior;
                    const float expected = prior + static_cast<float>(static_cast<double>(delta) * 0.375);
                    EXPECT_EQ(std::bit_cast<std::uint32_t>(observed.planes[channel][i]), std::bit_cast<std::uint32_t>(expected));
                }
            }
        }
    }

    TEST_F(DirLayouts, HalfGridInterpolationRounding) {
        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(8, 8));
        // At (1,1) the 4x4 grid uses taps 0,1,4,5. The first tail is two planes past the second.
        std::array<float, 64> reduced{};
        const auto value = [](std::uint32_t word) {
            return std::bit_cast<float>(word);
        };
        reduced[32] = value(0x3f58ea6d);
        reduced[33] = value(0x3f6989ac);
        reduced[36] = value(0x3f2d302c);
        reduced[37] = value(0x3e173a89);
        reduced[0] = value(0x3f2b0486);
        reduced[1] = value(0x3f42d4a5);
        reduced[4] = value(0x3e4d17cd);
        reduced[5] = value(0x3e174165);
        const auto prior = value(0x3d4b9ef6);
        for (const bool triple : {false, true}) {
            if (triple) {
                // Move the second result to quarter 3. The last filter writes quarter 0.
                std::copy_n(reduced.begin(), 16, reduced.begin() + 48);
                std::fill_n(reduced.begin(), 16, value(0x3f334515));
            }
            ASSERT_EQ(cudaMemcpyAsync(halfGridSource.get(), reduced.data(), sizeof(reduced), cudaMemcpyHostToDevice, stream), cudaSuccess);
            for (const bool initialize : {true, false}) {
                auto* const pixel = halfGridOutput.get() + 9;
                ASSERT_EQ(cudaMemcpyAsync(pixel, &prior, sizeof(prior), cudaMemcpyHostToDevice, stream), cudaSuccess);
                ASSERT_EQ(JuicerTest::reconstruct_half_grid_8x8(halfGridSource.get(), halfGridOutput.get(), {value(0x3c9fa963), value(0x3eb6056a), triple ? value(0x3d0ee24f) : 0.F}, initialize, stream), cudaSuccess);
                std::uint32_t word = 0;
                ASSERT_EQ(cudaMemcpyAsync(&word, pixel, sizeof(word), cudaMemcpyDeviceToHost, stream), cudaSuccess);
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                // Corrected 3a blends each enlarged result into the running
                // result with separate float subtraction, multiply and add.
                if (triple) {
                    EXPECT_EQ(word, initialize ? 0x3f34b3ccU : 0x3e8431bdU);
                } else {
                    EXPECT_EQ(word, initialize ? 0x3f34c10dU : 0x3e7806b6U);
                }
            }
        }
    }

    void DirLayouts::check_half_grid_tails(std::span<const JuicerTest::CertifiedBoundary> boundaries) {
        const unsigned tails = boundaries.size() == 3 ? 3U : 2U;
        const auto boundary = half_grid_fixture();
        const auto width = static_cast<unsigned>(frame.render_window.x2 - frame.render_window.x1);
        const auto height = static_cast<unsigned>(frame.render_window.y2 - frame.render_window.y1);
        for (const auto route : {FJ_ROUTE_NEGATIVE_DIRECT, FJ_ROUTE_NEGATIVE_PRINT}) {
            SCOPED_TRACE(route);
            for (const auto accumulation : {DirAccumulation::First, DirAccumulation::Add}) {
                SCOPED_TRACE(static_cast<int>(accumulation));
                for (const auto& layout : kHalfGridLayouts) {
                    const auto unavailable = layout.unavailablePlane;
                    if (route == FJ_ROUTE_NEGATIVE_PRINT && !unavailable.empty()) {
                        continue;
                    }
                    SCOPED_TRACE(unavailable);
                    const unsigned launches = layout.downsampleLaunches;
                    Observation sequential;
                    Observation shared;
                    HalfGridPixels expected{};
                    HalfGridPixels actual{};
                    for (auto* observation : {&sequential, &shared}) {
                        ASSERT_NO_FATAL_FAILURE(new_owner());
                        ASSERT_NO_FATAL_FAILURE(reset_half_grid_output());
                        observation->unavailablePlane = unavailable;
                        observation->forceSequentialHalfGrid = observation == &sequential;
                        auto input = boundaries.empty() ? half_grid_pair(boundary, *observation, route, accumulation)
                                                        : half_grid_base(route, accumulation);
                        observation->certifiedBoundaries = boundaries;
                        for (std::size_t i = 0; i < boundaries.size(); ++i) {
                            input.spatial_dir.parts[i + 4 - tails] = boundaries[i].part;
                        }
                        ASSERT_EQ(observe(input, *observation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                        ASSERT_TRUE(corrections_ready(*observation, static_cast<std::size_t>(width) * height));
                        EXPECT_EQ(observation->availableRawPlanes, layout.raw);
                        EXPECT_EQ(observation->availableTempPlanes, layout.temp);
                        EXPECT_EQ(observation->halfGridExtent, (std::array<unsigned, 2>{width / 2, height / 2}));
                        EXPECT_EQ(observation->boundaryCalls, tails);
                        EXPECT_EQ(observation->failedAllocations != 0, !unavailable.empty());
                        EXPECT_EQ(observation->halfGridDownsamples, observation == &sequential ? tails * launches : launches);
                        EXPECT_EQ(observation->halfGridInitializedChannels, accumulation == DirAccumulation::First ? 3U : 0U);
                        EXPECT_EQ(observation->fusedDirScanner, route == FJ_ROUTE_NEGATIVE_DIRECT);
                        ASSERT_NO_FATAL_FAILURE(read_half_grid_output(observation == &sequential ? expected : actual, true));
                    }
                    EXPECT_EQ(shared.halfGridAccumulatedChannels, accumulation == DirAccumulation::First ? 0U : 3U);
                    EXPECT_EQ(sequential.halfGridAccumulatedChannels, shared.halfGridAccumulatedChannels + 3U * (tails - 1));
                    for (std::size_t channel = 0; channel < 3; ++channel) {
                        const auto& plane = shared.planes[channel];
                        const auto& reference = sequential.planes[channel];
                        for (std::size_t i = 0; i < plane.size(); ++i) {
                            ASSERT_EQ(std::bit_cast<std::uint32_t>(plane[i]), std::bit_cast<std::uint32_t>(reference[i])) << channel << " at " << i;
                        }
                    }
                    for (std::size_t i = 0; i < actual.size(); ++i) {
                        ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[i]), std::bit_cast<std::uint32_t>(expected[i])) << i;
                    }
                }
            }
        }
    }

    TEST_F(DirLayouts, HalfGridRejectsStaleBoundary) {
        const auto boundary = half_grid_fixture();
        constexpr auto route = FJ_ROUTE_NEGATIVE_DIRECT;
        constexpr auto first = DirAccumulation::First;
        const auto staleKey = Hash::hash_uint64_values({1, std::bit_cast<std::uint64_t>(16.), 8, 8});
        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(kPartialSide, kPartialSide));
        const auto reject = [&](Observation& observation, const FjPreparedHostData& input) {
            const auto outcome = observe(input, observation);
            EXPECT_EQ(outcome.status.category, FJ_STATUS_PREPARATION_FAILURE) << diagnostic;
            EXPECT_EQ(outcome.status.api, FJ_API_NONE);
            EXPECT_EQ(outcome.status.native_code, 0);
            EXPECT_NE(diagnostic.find("start failure reason=2"), std::string::npos) << diagnostic;
            EXPECT_EQ(observation.boundaryCalls, 1U);
            EXPECT_EQ(observation.builds, 0U);
            EXPECT_EQ(observation.halfGridDownsamples, 0U);
            HalfGridPixels outputPixels{};
            read_half_grid_output(outputPixels, false);
        };
        Observation cold;
        auto stale = half_grid_input(boundary, cold, route, first);
        stale.spatial_dir.parts[3].start_identity = staleKey;
        ASSERT_NO_FATAL_FAILURE(reject(cold, stale));

        ASSERT_NO_FATAL_FAILURE(new_owner());
        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(8, 8));
        Observation prime;
        JuicerCuda::Resources* root = nullptr;
        prime.trackedAllocation.label = "spatial DIR starts";
        prime.trackedAllocation.user = &root;
        prime.trackedAllocation.beforeAllocate = [](JuicerCuda::Resources& resources, void* user) {
            *static_cast<JuicerCuda::Resources**>(user) = &resources;
        };
        ASSERT_EQ(observe(half_grid_input(boundary, prime, route, first, false), prime).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_NE(root, nullptr);
        auto& binding = root->dirStarts[3];
        ASSERT_NE(binding.weights, nullptr);
        const auto* original = binding.weights;
        EXPECT_EQ(prime.boundaryCalls, 1U);
        EXPECT_EQ(prime.halfGridDownsamples, 0U);

        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(kPartialSide, kPartialSide));
        Observation warm;
        stale = half_grid_input(boundary, warm, route, first);
        stale.spatial_dir.parts[3].start_identity = staleKey;
        ASSERT_NO_FATAL_FAILURE(reject(warm, stale));
        EXPECT_EQ(binding.weights, original);
        EXPECT_EQ(binding.identity, staleKey);
        EXPECT_EQ((std::array{binding.width, binding.height}), (std::array<int, 2>{8, 8}));

        Observation valid;
        ASSERT_EQ(observe(half_grid_input(boundary, valid, route, first), valid).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        EXPECT_EQ(valid.boundaryCalls, 1U);
        EXPECT_EQ(valid.halfGridDownsamples, 3U);
        EXPECT_EQ((std::array{binding.width, binding.height}), (std::array<int, 2>{9, 9}));
        auto* const reduced = binding.weights;

        ASSERT_NO_FATAL_FAILURE(reset_half_grid_output());
        Observation wrongSigma;
        auto wrong = half_grid_input(boundary, wrongSigma, route, first);
        wrong.spatial_dir.parts[3].sigma_px = std::nextafter(16., 17.);
        ASSERT_NO_FATAL_FAILURE(reject(wrongSigma, wrong));
        EXPECT_EQ(binding.weights, reduced);

        Observation hit;
        ASSERT_EQ(observe(half_grid_input(boundary, hit, route, first), hit).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        EXPECT_EQ(hit.boundaryCalls, 0U);
        EXPECT_EQ(hit.halfGridDownsamples, 3U);
        ASSERT_TRUE(corrections_ready(valid, kPartialPixels));
        ASSERT_TRUE(corrections_ready(hit, kPartialPixels));
        EXPECT_EQ(hit.planes, valid.planes);
    }

    TEST_F(DirLayouts, HalfGridTailSlotParity) {
        const auto boundary = half_grid_fixture();
        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(kPartialSide, kPartialSide));
        Observation last;
        const auto input = half_grid_input(boundary, last, FJ_ROUTE_NEGATIVE_DIRECT, DirAccumulation::Add);
        ASSERT_EQ(observe(input, last).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        for (const auto slot : {1U, 2U}) {
            ASSERT_NO_FATAL_FAILURE(new_owner());
            ASSERT_NO_FATAL_FAILURE(reset_half_grid_output());
            Observation previous;
            auto moved = half_grid_input(boundary, previous, FJ_ROUTE_NEGATIVE_DIRECT, DirAccumulation::Add);
            std::swap(moved.spatial_dir.parts[slot], moved.spatial_dir.parts[3]);
            ASSERT_EQ(observe(moved, previous).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            EXPECT_EQ(previous.boundaryCalls, 1U);
            EXPECT_EQ(previous.halfGridDownsamples, 3U);
            EXPECT_EQ(previous.halfGridAccumulatedChannels, 3U);
            ASSERT_TRUE(corrections_ready(last, kPartialPixels));
            ASSERT_TRUE(corrections_ready(previous, kPartialPixels));
            EXPECT_EQ(previous.planes, last.planes);
        }
    }

    TEST_F(DirLayouts, HalfGridEligibilityRejection) {
        const auto boundary = half_grid_fixture();
        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(kPartialSide, kPartialSide));
        const auto reject = [&](const char* reason, const auto& invalidate) {
            SCOPED_TRACE(reason);
            Observation observation;
            auto input = half_grid_input(boundary, observation, FJ_ROUTE_NEGATIVE_DIRECT, DirAccumulation::First);
            invalidate(input.spatial_dir);
            const auto outcome = observe(input, observation);
            EXPECT_EQ(outcome.status.category, FJ_STATUS_UNSUPPORTED_INPUT) << diagnostic;
            EXPECT_EQ(outcome.status.api, FJ_API_NONE);
            EXPECT_EQ(outcome.status.native_code, 0);
            EXPECT_NE(diagnostic.find("spatial_dir."), std::string::npos) << diagnostic;
            EXPECT_EQ(observation.boundaryCalls, 0U);
            EXPECT_EQ(observation.builds, 0U);
            EXPECT_EQ(observation.halfGridDownsamples, 0U);
            HalfGridPixels outputPixels{};
            read_half_grid_output(outputPixels, false);
        };
        ASSERT_NO_FATAL_FAILURE(reject("Gaussian", [](FjSpatialDir& dir) {
            std::swap(dir.parts[0], dir.parts[3]);
        }));
        for (const auto slot : {1U, 2U, 3U}) {
            ASSERT_NO_FATAL_FAILURE(reject("below reduced threshold", [slot](FjSpatialDir& dir) {
                std::swap(dir.parts[slot], dir.parts[3]);
                dir.parts[slot].sigma_px = std::nextafter(slot == 1 ? 8.F : 16.F, 0.F);
            }));
        }
        ASSERT_NO_FATAL_FAILURE(reject("nonzero radius", [](FjSpatialDir& dir) {
            dir.parts[3].reach = 1;
        }));
        ASSERT_NO_FATAL_FAILURE(reject("zero weight", [](FjSpatialDir& dir) {
            dir.parts[3].share = 0.0F;
        }));
        ASSERT_NO_FATAL_FAILURE(reject("below minimum sigma", [](FjSpatialDir& dir) {
            dir.parts[3].sigma_px = 15.0F;
        }));
        ASSERT_NO_FATAL_FAILURE(reject("short even axis", [](FjSpatialDir& dir) {
            dir.full_frame_extent.width = 6;
        }));
        ASSERT_NO_FATAL_FAILURE(reject("odd axis", [](FjSpatialDir& dir) {
            --dir.full_frame_extent.height;
        }));
        ASSERT_NO_FATAL_FAILURE(reject("positive infinity sigma", [](FjSpatialDir& dir) {
            dir.parts[3].sigma_px = std::numeric_limits<float>::infinity();
        }));
        ASSERT_NO_FATAL_FAILURE(new_owner());
        ASSERT_NO_FATAL_FAILURE(reject("positive infinity weight", [](FjSpatialDir& dir) {
            dir.parts[3].share = std::numeric_limits<float>::infinity();
        }));
    }

    TEST_F(DirLayouts, HalfGridAbortFencesScratch) {
        check_half_grid_abort(1);
    }

    TEST_F(DirLayouts, HalfGridPairAbortFencesScratch) {
        check_half_grid_abort(2);
    }

    TEST_F(DirLayouts, HalfGridTripleAbortFencesScratch) {
        check_half_grid_abort(3);
    }

    TEST_F(DirLayouts, ReducedBounceAbortFencesScratch) {
        check_half_grid_abort(1, true);
    }

    void DirLayouts::check_half_grid_abort(unsigned tails, bool reducedBounces) {
        const auto boundary = half_grid_fixture();
        constexpr auto route = FJ_ROUTE_NEGATIVE_DIRECT;
        constexpr auto first = DirAccumulation::First;
        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(kPartialSide, kPartialSide));
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        const auto input = [&](Observation& observation) {
            auto prepared = tails == 1 ? half_grid_input(boundary, observation, route, first)
                                       : half_grid_pair(boundary, observation, route, first);
            if (tails == 3) {
                auto& components = prepared.spatial_dir.parts;
                components[1] = components[2];
                components[1].share = 0.00489949F;
                components[3].share -= components[1].share;
            }
            if (reducedBounces) {
                add_reduced_bounces(prepared);
            }
            return prepared;
        };
        Observation good;
        ASSERT_EQ(observe(input(good), good).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_NE(probe.resources, nullptr);
        auto& root = *probe.resources;
        ASSERT_TRUE(corrections_ready(good, kPartialPixels));
        HalfGridPixels goodPixels{};
        ASSERT_NO_FATAL_FAILURE(read_half_grid_output(goodPixels, true));
        ASSERT_NO_FATAL_FAILURE(reset_half_grid_output());

        StreamWork work;
        work.stream = stream;
        Observation fault;
        fault.halfGridFaultUser = &work;
        fault.halfGridFault = [](cudaStream_t active, void* user) {
            auto& hold = *static_cast<StreamWork*>(user);
            const auto queued = cudaLaunchHostFunc(active, StreamWork::finish, &hold);
            EXPECT_EQ(queued, cudaSuccess);
            return cudaErrorInvalidValue;
        };
        const auto failure = observe(input(fault), fault);
        EXPECT_EQ(failure.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
        EXPECT_EQ(failure.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(failure.status.native_code, cudaErrorInvalidValue);
        EXPECT_EQ(failure.flags, FJ_RENDER_ADMITTED);
        EXPECT_NE(diagnostic.find("direct spatial DIR build failed"), std::string::npos) << diagnostic;
        EXPECT_EQ(fault.halfGridDownsamples, 1U);
        EXPECT_EQ(fault.finalLayouts, 0U);
        ASSERT_TRUE(work.wait_until_entered());
        ASSERT_FALSE(root.pendingFrameUseEvents.empty());
        const auto& pending = root.pendingFrameUseEvents.back();
        ASSERT_TRUE(pending.recorded);
        auto* const abortEvent = pending.event.get();
        ASSERT_EQ(cudaEventQuery(abortEvent), cudaErrorNotReady);
        ASSERT_NE(root.spatialDirScratch.filterTemp, nullptr);

        cudaStream_t nextStream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&nextStream, cudaStreamNonBlocking), cudaSuccess);
        const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> next(nextStream, cudaStreamDestroy);
        ASSERT_NE(next.get(), stream);
        constexpr std::uint64_t lease = 225;
        JuicerCuda::Failure error;
        JuicerTest::frameUseWait = {.stream = next.get(), .event = abortEvent};
        const bool acquired = JuicerCuda::acquire_retained_frame_scratch_lease(root, lease, next.get(), error);
        const auto wait = std::exchange(JuicerTest::frameUseWait, JuicerTest::FrameUseWaitObservation{});
        ASSERT_TRUE(acquired) << error.diagnostic;
        EXPECT_EQ(wait.successfulWaits, 1U) << "scratch lease skipped the wait on the abort event";
        if (wait.successfulWaits == 1U) {
            EXPECT_EQ(cudaMemsetAsync(root.spatialDirScratch.filterTemp, 0, sizeof(float), next.get()), cudaSuccess);
            EXPECT_TRUE(JuicerCuda::record_frame_use_event(root, next.get(), "half-grid successor", error).succeeded());
        }
        EXPECT_TRUE(JuicerCuda::release_retained_frame_scratch_lease(root, lease, error));
        EXPECT_FALSE(work.finished.load());
        work.release();
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(next.get()), cudaSuccess);
        EXPECT_TRUE(work.finished.load());
        EXPECT_FALSE(work.timedOut.load());
        HalfGridPixels outputPixels{};
        ASSERT_NO_FATAL_FAILURE(read_half_grid_output(outputPixels, false));
        Observation successor;
        ASSERT_EQ(observe(input(successor), successor).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        EXPECT_EQ(successor.halfGridDownsamples, 3U);
        ASSERT_TRUE(corrections_ready(successor, kPartialPixels));
        EXPECT_EQ(successor.planes, good.planes);
        ASSERT_NO_FATAL_FAILURE(read_half_grid_output(outputPixels, true));
        EXPECT_EQ(outputPixels, goodPixels);

        const auto ledger = root.deviceLedger;
        const auto key = root.ownerContextKey;
        const auto epoch = root.contextEpoch;
        ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
    }

    void enable_gamut(FjPreparedHostData& input, const std::vector<float>& table) {
        auto& color = input.output_color;
        color.flags |= FJ_COLOR_GAMUT_COMPRESSION;
        color.gamut_cmax = {table.data(), table.size()};
        color.gamut_recipe_hash = 23;
        color.gamut_table_hash = 24;
        std::ranges::copy(kIdentity, color.native_rgb_to_d65_xyz);
        std::ranges::copy(kIdentity, color.d65_xyz_to_native_rgb);
        constexpr std::array knee{0.95F, 1.F, 1.6F};
        std::ranges::copy(knee, color.lightness_knee);
        std::ranges::copy(knee, color.chroma_knee);
    }

    void prepare_enlarger(FjFrame& frame, FjAutoExposure& meter, FjPreparedHostData& input);

    class TablePublication : public DirLayouts {
    protected:
        JuicerTest::TableTrace trace;
        cudaStream_t other = nullptr;

        void SetUp() override {
            DirLayouts::SetUp();
            ASSERT_FALSE(HasFatalFailure());
            ASSERT_EQ(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking), cudaSuccess);
        }

        void TearDown() override {
            JuicerTest::calls.queryFaultEvent = nullptr;
            JuicerTest::calls.deferQuery = nullptr;
            JuicerTest::calls.queryUser = nullptr;
            JuicerTest::calls.beforeSynchronization = nullptr;
            JuicerTest::calls.beforeSynchronizationUser = nullptr;
            JuicerTest::calls.nextQuery = cudaSuccess;
            JuicerTest::calls.nextSynchronization = cudaSuccess;
            JuicerTest::calls.nextScanDirFailure = false;
            if (other) {
                EXPECT_EQ(cudaStreamSynchronize(other), cudaSuccess);
                EXPECT_EQ(cudaStreamDestroy(other), cudaSuccess);
            }
            ProductionScan::TearDown();
        }

        enum class Fault : std::uint8_t {
            DeferredFlag,
            DeferredQuery,
            PrintWait,
            StagingQuery,
            FrameDrain,
            WangCopy,
            GrainDrain,
            GrainReap
        };

        void check_family_recovery(Fault fault);

        [[nodiscard]] std::vector<std::string> copy_labels() const {
            std::vector<std::string> result;
            for (const auto& copy : trace.copies) {
                // Allocation labels use curve.x/y. In-place copies name the supplying table.
                if (copy.label.ends_with(".x")) {
                    result.emplace_back("curve.x");
                } else if (copy.label.ends_with(".y")) {
                    result.emplace_back("curve.y");
                } else {
                    result.push_back(copy.label);
                }
            }
            return result;
        }

        void check_cuda(FjRenderOutcome result, cudaError_t code) {
            EXPECT_EQ(result.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
            EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME) << diagnostic;
            EXPECT_EQ(result.status.native_code, code) << diagnostic;
        }

        void check_observer(JuicerCuda::Resources& resources, const char* operation, cudaEvent_t event) {
            std::array<char, 320> identity{};
            std::snprintf(identity.data(), identity.size(), "%s owner=%p context=%p epoch=%llu stream=%p event=%p", operation, static_cast<void*>(&resources), resources.ownerContextKey.contextOpaque, static_cast<unsigned long long>(resources.contextEpoch), static_cast<void*>(stream), static_cast<void*>(event));
            EXPECT_NE(diagnostic.find(identity.data()), std::string::npos) << diagnostic;
        }

        void fail_print_wait(JuicerCuda::Resources& resources) {
            auto& calls = JuicerTest::calls;
            const auto savedFrame = frame;
            const auto savedMeter = meter;
            auto input = backing.prepared(FJ_ROUTE_NEGATIVE_PRINT, Schedule::Planes);
            ASSERT_NO_FATAL_FAILURE(prepare_enlarger(frame, meter, input));
            // A conservative finite bound requires the synchronous range check.
            input.enlarger_exposure_abs_bound = std::numeric_limits<float>::max();
            struct Readback {
                cudaStream_t stream;
                std::size_t before;
                bool fired;
            } readback{stream, calls.scanErrorReadbacks, false};
            calls.beforeSynchronizationUser = &readback;
            calls.beforeSynchronization = [](cudaStream_t selected, void* user) {
                auto& target = *static_cast<Readback*>(user);
                if (target.stream == selected && JuicerTest::calls.scanErrorReadbacks == target.before + 1) {
                    target.fired = true;
                    JuicerTest::calls.nextSynchronization = cudaErrorInvalidValue;
                }
            };
            const auto result = render(input, ++submissionId);
            frame = savedFrame;
            meter = savedMeter;
            ASSERT_TRUE(readback.fired) << diagnostic;
            check_cuda(result, cudaErrorInvalidValue);
            check_observer(resources, "enlarger diffusion input validation failed: scan error flag wait failed", nullptr);
        }

        void fail_noise_overwrite(Fault fault, const FjPreparedHostData& active, Observation& observation, JuicerCuda::Resources& grain, cudaEvent_t olderReader) {
            auto& calls = JuicerTest::calls;
            const auto* stbn = grain.stbnData;
            const auto* tiles = grain.wangTilesData;
            ASSERT_NO_FATAL_FAILURE(arm());
            trace.rejectLabel = "Wang.tiles";
            if (fault == Fault::GrainDrain) {
                trace.rejectFence = 2;
                trace.rejectDrain = true;
            } else if (fault == Fault::GrainReap) {
                // Leave the previous grain reader pending until the failed preparation fences STBN.
                calls.queryFaultEvent = olderReader;
                calls.nextQuery = cudaErrorInvalidValue;
                calls.queryUser = &trace;
                calls.deferQuery = [](cudaEvent_t event, void* user) noexcept {
                    return event == JuicerTest::calls.queryFaultEvent && !static_cast<JuicerTest::TableTrace*>(user)->fired;
                };
            }
            check_cuda(observe(active, observation), cudaErrorInvalidValue);
            calls.deferQuery = nullptr;
            calls.queryUser = nullptr;
            calls.queryFaultEvent = nullptr;
            EXPECT_EQ(calls.nextQuery, cudaSuccess);
            EXPECT_EQ(calls.nextSynchronization, cudaSuccess);
            ASSERT_TRUE(trace.fired) << diagnostic;
            EXPECT_NE(diagnostic.find("Wang.tiles"), std::string::npos) << diagnostic;
            ASSERT_GE(trace.copies.size(), 2U);
            const auto& accepted = trace.copies[trace.copies.size() - 2];
            ASSERT_EQ(accepted.label, "STBN");
            EXPECT_TRUE(accepted.accepted);
            EXPECT_EQ(accepted.owner, &grain);
            EXPECT_EQ(accepted.destination, stbn);
            EXPECT_EQ(trace.copies.back().label, "Wang.tiles");
            EXPECT_EQ(trace.copies.back().owner, &grain);
            EXPECT_EQ(trace.copies.back().destination, tiles);
            EXPECT_FALSE(trace.copies.back().accepted);
            EXPECT_FALSE(grain.noiseComplete);
            EXPECT_EQ(grain.stbnData, stbn);
            EXPECT_EQ(grain.wangTilesData, tiles);
            ASSERT_EQ(trace.fences.size(), 2U);
            const auto& fence = trace.fences.back();
            ASSERT_EQ(fence.owner, &grain);
            EXPECT_EQ(fence.epoch, grain.contextEpoch);
            EXPECT_EQ(fence.stream, stream);
            EXPECT_TRUE(fence.upload);
            EXPECT_EQ(fence.recorded, fault != Fault::GrainDrain);
            if (fault == Fault::GrainDrain) {
                EXPECT_EQ(calls.failedRecordEvent, fence.event);
                EXPECT_TRUE(grain.frameUseFenceQuarantined);
            } else if (fault == Fault::GrainReap) {
                EXPECT_TRUE(std::ranges::any_of(grain.pendingFrameUseEvents, [&](const auto& pending) {
                    return pending.recorded && pending.event.get() == olderReader;
                }));
            }
        }

        void arm() {
            trace.copies.clear();
            trace.fences.clear();
            trace.fired = false;
            trace.rejectLabel = {};
            trace.rejectStagingQuery = false;
            trace.rejectDrain = false;
            trace.stagingQuery = nullptr;
            trace.queriedRecord = 0;
            trace.rejectCopy = trace.rejectStaging = trace.rejectFence = 0;
            FjCudaContext context{};
            ASSERT_EQ(fj_cuda_inspect(owner, &frame, &context, nullptr).category, FJ_STATUS_SUCCESS);
            trace.faultEpoch = context.epoch;
            trace.faultStream = stream;
        }

        void picture(FjPreparedHostData input, Words& words, cudaStream_t selected, Observation* observed = nullptr) {
            ASSERT_NO_FATAL_FAILURE(arm());
            ASSERT_NO_FATAL_FAILURE(reset());
            frame.stream = reinterpret_cast<std::uintptr_t>(selected);
            Observation local;
            auto& observation = observed ? *observed : local;
            observation.observeBackingOnly = true;
            const auto outcome = observe(input, observation);
            frame.stream = reinterpret_cast<std::uintptr_t>(stream);
            ASSERT_EQ(outcome.status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(cudaStreamSynchronize(selected), cudaSuccess);
            ASSERT_NO_FATAL_FAILURE(read_pixels(words));
            for (const auto& copy : trace.copies) {
                EXPECT_TRUE(copy.accepted);
                EXPECT_EQ(copy.stream, selected);
                EXPECT_EQ(copy.epoch, trace.faultEpoch);
            }
        }

        void fail_copy(FjPreparedHostData input, std::size_t piece, Observation* observed = nullptr) {
            ASSERT_NO_FATAL_FAILURE(arm());
            trace.rejectCopy = piece;
            Observation local;
            local.observeBackingOnly = true;
            const auto outcome = observe(input, observed ? *observed : local);
            ASSERT_TRUE(trace.fired) << diagnostic;
            ASSERT_EQ(outcome.status.native_code, cudaErrorInvalidValue) << diagnostic;
            ASSERT_EQ(trace.copies.size(), piece);
            EXPECT_FALSE(trace.copies.back().accepted);
            for (std::size_t i = 0; i + 1 < piece; ++i) {
                EXPECT_TRUE(trace.copies[i].accepted);
            }
            ASSERT_FALSE(trace.fences.empty());
            EXPECT_TRUE(trace.fences.front().recorded);
            EXPECT_EQ(trace.fences.front().epoch, trace.faultEpoch);
        }

        void with_preflash(FjPreparedHostData& input) const {
            input.print.flags |= FJ_PRINT_PREFLASH;
            input.print.preflash_illuminant_hash = 25;
            input.print.preflash_illuminant = span(backing.light);
            input.print.preflash_exposure = 0.1F;
            std::ranges::fill(input.print.preflash_raw_cmy, 0.2F);
        }

        void with_layers(FjPreparedHostData& input, const std::array<float, 2>& layers) const {
            enable_legacy_grain(input);
            input.grain.flags |= FJ_GRAIN_SUBLAYERS;
            input.grain.sublayer_count = 3;
            input.grain.density_layers_hash = input.film_development.density_layers_hash = 43;
            for (int l = 0; l < 3; ++l) {
                for (int ch = 0; ch < 3; ++ch) {
                    input.film_development.density_layers[l][ch] = span(layers);
                    input.grain.density_max_layers[l][ch] = 1.F;
                    input.grain.n_particles_layers[l][ch] = 1.F;
                    input.grain.od_particle_layers[l][ch] = 0.1F;
                }
            }
        }
    };

    TEST_F(TablePublication, SelectedExposureAxisWithDirOff) {
        const std::array<float, 2> shifted{-4.F, 8.F};
        for (auto route : {FJ_ROUTE_NEGATIVE_DIRECT, FJ_ROUTE_NEGATIVE_PRINT}) {
            auto a = backing.prepared(route, Schedule::Source);
            auto b = a;
            b.film_development.log_exposure = span(shifted);
            Words first{}, second{}, actual{};
            ASSERT_NO_FATAL_FAILURE(new_owner());
            ASSERT_NO_FATAL_FAILURE(picture(b, second, stream));
            ASSERT_NO_FATAL_FAILURE(new_owner());
            ASSERT_NO_FATAL_FAILURE(picture(a, first, stream));
            EXPECT_NE(first, second);
            for (const bool change : {true, false}) {
                const auto& expectedAxis = change ? shifted : backing.axis;
                const auto& expected = change ? second : first;
                ASSERT_NO_FATAL_FAILURE(picture(change ? b : a, actual, change ? other : stream));
                EXPECT_EQ(actual, expected);
                ASSERT_EQ(trace.copies.size(), 14U);
                const auto& resources = *trace.copies.front().owner;
                EXPECT_EQ(resources.filmDensityCurvesHash, a.film_development.density_curves_hash);
                for (const auto* axis : {resources.densB.x, resources.densG.x, resources.densR.x}) {
                    std::array<float, 2> device{};
                    ASSERT_EQ(cudaMemcpy(device.data(), axis, sizeof(device), cudaMemcpyDeviceToHost), cudaSuccess);
                    EXPECT_EQ(device, expectedAxis);
                }
                ASSERT_NO_FATAL_FAILURE(picture(change ? b : a, actual, stream));
                EXPECT_TRUE(trace.copies.empty());
                EXPECT_EQ(actual, expected);
            }
        }
    }

    TEST_F(TablePublication, EveryInPlaceCopyHasIndependentReturnAndRetry) {
        const std::array<float, 2> layerA{0.1F, 0.2F}, layerB{0.2F, 0.35F};
        std::array<float, 81> light{};
        light.fill(0.75F);
        auto a = backing.prepared(FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir, true);
        with_layers(a, layerA);
        with_preflash(a);
        Input replacement(true);
        replacement.axis = {-4.F, 8.F};
        replacement.spectralRgb.fill(0.5F);
        replacement.filmCurves[1] += 0.125F;
        replacement.paperCurves[2] += 0.125F;
        const auto changed = replacement.prepared(FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir, true);
        Words first{}, second{}, actual{};
        ASSERT_NO_FATAL_FAILURE(picture(a, first, stream));
        ASSERT_EQ(trace.copies.size(), 32U + 13U + 3U);
        for (std::size_t group = 0; group < 5; ++group) {
            auto b = a;
            constexpr std::array<std::size_t, 5> counts{32, 4, 7, 1, 1};
            const auto count = counts[group];
            if (group == 0) {
                b.film_development = changed.film_development;
                ++b.film_development.density_curves_hash;
                b.dir_couplers = changed.dir_couplers;
                ++b.dir_couplers.hash;
                b.spatial_dir.recipe_hash = b.dir_couplers.hash;
                with_layers(b, layerB);
                ++b.grain.density_layers_hash;
                ++b.film_development.density_layers_hash;
            } else if (group == 1) {
                ++b.print.film_density_hash;
                b.print.film_density_cmy = changed.print.film_density_cmy;
                b.print.film_base_density = span(light);
            } else if (group == 2) {
                ++b.print.profile_tables_hash;
                b.print.log_exposure = changed.print.log_exposure;
                b.print.density_cmy = changed.print.density_cmy;
                b.print.sensitivity_cmy = changed.print.sensitivity_cmy;
            } else if (group == 3) {
                ++b.print.main_illuminant_hash;
                b.print.main_illuminant = span(light);
            } else {
                ++b.print.preflash_illuminant_hash;
                b.print.preflash_illuminant = span(light);
            }
            ASSERT_NO_FATAL_FAILURE(new_owner());
            ASSERT_NO_FATAL_FAILURE(picture(b, second, stream));
            for (std::size_t piece = 1; piece <= count; ++piece) {
                for (const bool retry : {false, true}) {
                    SCOPED_TRACE(testing::Message() << "group=" << group << " copy=" << piece << " retry=" << retry);
                    ASSERT_NO_FATAL_FAILURE(picture(a, actual, other));
                    EXPECT_EQ(actual, first);
                    ASSERT_NO_FATAL_FAILURE(fail_copy(b, piece));
                    const auto& resources = *trace.copies.back().owner;
                    const std::array complete{resources.filmComplete, resources.printFilmDensityComplete, resources.printProfileComplete, resources.printMainComplete, resources.printPreflashComplete};
                    EXPECT_FALSE(complete[group]);
                    EXPECT_EQ(std::ranges::count(complete, true), 4);
                    EXPECT_EQ(trace.fences.front().upload, piece > 1);
                    const auto failed = trace.copies.back();
                    ASSERT_NO_FATAL_FAILURE(picture(retry ? b : a, actual, other));
                    ASSERT_EQ(trace.copies.size(), count);
                    EXPECT_EQ(trace.copies[piece - 1].destination, failed.destination);
                    EXPECT_EQ(trace.copies[piece - 1].label, failed.label);
                    EXPECT_EQ(actual, retry ? second : first);
                    const auto& expectedLight = retry ? light : backing.light;
                    if (group >= 3) {
                        std::array<float, 81> device{};
                        ASSERT_EQ(cudaMemcpy(device.data(), failed.destination, sizeof(device), cudaMemcpyDeviceToHost), cudaSuccess);
                        EXPECT_EQ(device, expectedLight);
                    }
                    if (group == 0) {
                        for (const auto& row : resources.densityCurvesLayers) {
                            for (const auto* pointer : row) {
                                std::array<float, 2> device{};
                                ASSERT_EQ(cudaMemcpy(device.data(), pointer, sizeof(device), cudaMemcpyDeviceToHost), cudaSuccess);
                                EXPECT_EQ(device, retry ? layerB : layerA);
                            }
                        }
                    }
                }
            }
        }
    }

    TEST_F(TablePublication, TcLutReplacementBelongsToFilm) {
        const std::vector<float> original(std::size_t{192} * 192 * 4, 0.125F), changed(original.size(), 0.75F);
        auto a = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        auto& exposure = a.film_exposure;
        exposure.method = FJ_RAW_HANATOS_2025;
        exposure.mallett_illuminant = {};
        exposure.mallett_basis = {};
        exposure.tc_lut_hash = 46;
        exposure.tc_lut_rgba = {original.data(), original.size()};
        auto b = a;
        b.film_exposure.tc_lut_rgba = {changed.data(), changed.size()};
        ++b.film_exposure.tc_lut_hash;
        Words first{}, second{}, actual{};
        ASSERT_NO_FATAL_FAILURE(picture(b, second, stream));
        ASSERT_NO_FATAL_FAILURE(new_owner());
        ASSERT_NO_FATAL_FAILURE(picture(a, first, stream));
        const auto count = trace.copies.size();
        ASSERT_GT(count, 1U);
        for (const bool retry : {false, true}) {
            ASSERT_NO_FATAL_FAILURE(fail_copy(b, count));
            EXPECT_EQ(trace.copies.back().label, "film TC LUT");
            auto& resources = *trace.copies.back().owner;
            EXPECT_FALSE(resources.filmComplete);
            ASSERT_NO_FATAL_FAILURE(picture(retry ? b : a, actual, other));
            EXPECT_EQ(actual, retry ? second : first);
            EXPECT_EQ(trace.copies.size(), count);
            std::vector<float> device(original.size());
            ASSERT_EQ(cudaMemcpy(device.data(), resources.filmTcLut, device.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_EQ(device, retry ? changed : original);
        }
    }

    TEST_F(TablePublication, LegacyPartialUploadsFenceTheirOwner) {
        const auto a = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::FusedDir, true);
        auto b = a;
        enable_legacy_grain(b);
        Words first{}, second{}, actual{};
        ASSERT_NO_FATAL_FAILURE(picture(b, second, stream));
        ASSERT_NO_FATAL_FAILURE(new_owner());
        ASSERT_NO_FATAL_FAILURE(picture(a, first, stream));
        constexpr std::array labels{"STBN", "Wang.tiles", "Wang.lut"};
        for (std::size_t piece = 1; piece <= 3; ++piece) {
            for (const bool retry : {false, true}) {
                ASSERT_NO_FATAL_FAILURE(picture(a, actual, other));
                ASSERT_NO_FATAL_FAILURE(fail_copy(b, piece));
                EXPECT_EQ(trace.copies.back().label, labels[piece - 1]);
                EXPECT_NE(trace.copies.front().owner, trace.fences.front().owner);
                if (piece > 1) {
                    ASSERT_EQ(trace.fences.size(), 2U);
                    const auto& noise = trace.fences.back();
                    EXPECT_EQ(noise.owner, trace.copies.front().owner);
                    EXPECT_EQ(noise.stream, stream);
                    EXPECT_EQ(noise.epoch, trace.faultEpoch);
                    EXPECT_TRUE(noise.recorded);
                    EXPECT_TRUE(noise.upload);
                }
                ASSERT_NO_FATAL_FAILURE(picture(retry ? b : a, actual, other));
                EXPECT_EQ(actual, retry ? second : first);
                EXPECT_EQ(trace.copies.size(), retry ? 3U : 0U);
            }
        }
    }

    TEST_F(TablePublication, FailedGrainDependencyStopsBeforeUse) {
        auto active = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::FusedDir, true);
        enable_legacy_grain(active);
        Words expected{}, actual{};
        ASSERT_NO_FATAL_FAILURE(picture(active, expected, stream));
        ASSERT_EQ(trace.fences.size(), 2U);
        auto& resources = *trace.fences.front().owner;
        auto& grain = *trace.fences.back().owner;
        const auto* tiles = grain.wangTilesData;
        // Leave the active instance and its storage in place across a late error.
        JuicerTest::calls.nextScanDirFailure = true;
        ASSERT_NO_FATAL_FAILURE(picture(active, actual, stream));
        ASSERT_EQ(render(active, ++submissionId).status.category, FJ_STATUS_PREPARATION_FAILURE) << diagnostic;
        ASSERT_FALSE(grain.noiseComplete);
        ASSERT_NO_FATAL_FAILURE(arm());
        StreamWork pending;
        pending.stream = stream;
        ASSERT_EQ(render(active, ++submissionId, {StreamWork::after_scan, &pending}).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_TRUE(pending.wait_until_entered());
        ASSERT_EQ(trace.fences.size(), 2U);
        const auto producer = trace.fences.back();
        ASSERT_EQ(producer.owner, &grain);
        ASSERT_TRUE(producer.recorded && producer.upload);
        ASSERT_EQ(cudaEventQuery(producer.event), cudaErrorNotReady);
        const auto reads = JuicerTest::calls.scanErrorReadbacks;
        frame.stream = reinterpret_cast<std::uintptr_t>(other);
        JuicerTest::frameUseWait = {.stream = other, .event = producer.event, .fault = cudaErrorInvalidValue};
        const auto failed = render(active, ++submissionId);
        const auto waits = std::exchange(JuicerTest::frameUseWait, JuicerTest::FrameUseWaitObservation{});
        frame.stream = reinterpret_cast<std::uintptr_t>(stream);
        EXPECT_TRUE(waits.fired) << diagnostic;
        EXPECT_EQ(failed.status.native_code, cudaErrorInvalidValue) << diagnostic;
        EXPECT_EQ(JuicerTest::calls.scanErrorReadbacks, reads);
        EXPECT_FALSE(resources.filmComplete || grain.noiseComplete);
        EXPECT_EQ(cudaEventQuery(producer.event), cudaErrorNotReady);
        pending.release();
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_FALSE(pending.timedOut.load());
        ASSERT_NO_FATAL_FAILURE(picture(active, actual, other));
        EXPECT_EQ(actual, expected);
        EXPECT_EQ(trace.copies.size(), 23U + 3U); // Film and grain.
        EXPECT_EQ(grain.wangTilesData, tiles);
    }

    TEST_F(TablePublication, GamutCandidateKeepsUnchangedFilm) {
        const auto off = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        auto a = off;
        const std::vector<float> table(std::size_t{64} * 720, 1.F), changed(std::size_t{64} * 720, 0.5F);
        enable_gamut(a, table);
        auto b = a;
        b.output_color.gamut_cmax = {changed.data(), changed.size()};
        ++b.output_color.gamut_table_hash;
        Words first{}, second{}, actual{};
        ASSERT_NO_FATAL_FAILURE(picture(b, second, stream));
        ASSERT_NO_FATAL_FAILURE(new_owner());
        ASSERT_NO_FATAL_FAILURE(picture(a, first, stream));
        auto& resources = *trace.copies.front().owner;
        for (const bool retry : {false, true}) {
            const auto* old = resources.outputGamutCmax;
            ASSERT_NO_FATAL_FAILURE(fail_copy(b, 1));
            EXPECT_EQ(trace.copies.front().label, "output gamut Cmax");
            EXPECT_TRUE(resources.outputGamutComplete);
            EXPECT_EQ(resources.outputGamutCmax, old);
            ASSERT_NO_FATAL_FAILURE(picture(retry ? b : a, actual, other));
            EXPECT_EQ(actual, retry ? second : first);
            EXPECT_EQ(trace.copies.size(), retry ? 1U : 0U);
        }
        ++b.output_color.gamut_recipe_hash;
        ASSERT_NO_FATAL_FAILURE(picture(b, actual, stream));
        EXPECT_EQ(trace.copies.size(), 1U);
        ASSERT_NO_FATAL_FAILURE(picture(off, actual, other));
        EXPECT_TRUE(trace.copies.empty());
        EXPECT_FALSE(resources.outputGamutComplete);
        EXPECT_EQ(resources.outputGamutCmax, nullptr);
    }

    TEST_F(TablePublication, FailedAllocationKeepsPublishedGamut) {
        auto a = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        const std::vector<float> table(std::size_t{64} * 720, 1.F);
        enable_gamut(a, table);
        auto b = a;
        ++b.output_color.gamut_recipe_hash;
        Words first{}, actual{};
        ASSERT_NO_FATAL_FAILURE(picture(a, first, stream));
        const auto& resources = *trace.copies.front().owner;
        const auto* old = resources.outputGamutCmax;
        ASSERT_NO_FATAL_FAILURE(arm());
        JuicerTest::TrackedAllocationFailure refusal{"output gamut Cmax", cudaErrorMemoryAllocation, cudaErrorMemoryAllocation};
        JuicerTest::trackedAllocationFailure = &refusal;
        const auto result = render(b, ++submissionId);
        JuicerTest::trackedAllocationFailure = nullptr;
        EXPECT_GT(refusal.allocations, 0U);
        EXPECT_EQ(result.status.category, FJ_STATUS_ALLOCATION_FAILURE) << diagnostic;
        EXPECT_TRUE(trace.copies.empty());
        EXPECT_TRUE(resources.outputGamutComplete);
        EXPECT_EQ(resources.outputGamutCmax, old);
        ASSERT_NO_FATAL_FAILURE(picture(a, actual, other));
        EXPECT_EQ(actual, first);
        EXPECT_TRUE(trace.copies.empty());
    }

    TEST_F(TablePublication, SeparatePaperCurveCanFailBeforeReplacement) {
        const auto a = backing.prepared(FJ_ROUTE_NEGATIVE_PRINT, Schedule::Source);
        auto b = a;
        const std::array axis{-6.F, 0.F, 6.F};
        const std::array<float, 9> curves{0.F, 0.F, 0.F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F};
        b.print.log_exposure = span(axis);
        b.print.density_cmy = span(curves);
        ++b.print.profile_tables_hash;
        Words first{}, second{}, actual{};
        ASSERT_NO_FATAL_FAILURE(picture(b, second, stream));
        ASSERT_NO_FATAL_FAILURE(new_owner());
        ASSERT_NO_FATAL_FAILURE(picture(a, first, stream));
        auto& resources = *trace.copies.front().owner;
        for (const std::size_t part : {1U, 2U}) {
            for (const bool retry : {false, true}) {
                ASSERT_NO_FATAL_FAILURE(picture(a, actual, stream));
                const auto* old = resources.printDcC.x;
                const auto count = resources.deviceAllocationRecords.size();
                ASSERT_NO_FATAL_FAILURE(fail_copy(b, part));
                EXPECT_TRUE(resources.printProfileComplete);
                EXPECT_EQ(resources.printDcC.x, old);
                EXPECT_LE(resources.deviceAllocationRecords.size(), count);
                EXPECT_EQ(trace.fences.front().upload, part == 2U);
                ASSERT_NO_FATAL_FAILURE(picture(retry ? b : a, actual, other));
                EXPECT_EQ(trace.copies.size(), retry ? 7U : 0U);
                EXPECT_EQ(actual, retry ? second : first);
            }
        }
    }

    TEST_F(TablePublication, WideSlotsReplaceBothAxesOrKeepBoth) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        Observation observation;
        auto a = blurred_print(reference, observation, FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir);
        const auto single = a;
        for (auto& component : a.spatial_dir.parts) {
            component = single.spatial_dir.parts[0];
            component.share = 0.25F;
        }
        // Provider B differs in both axes while retaining the same extent and finite representation.
        auto replacement = boundaryWeights;
        const auto horizontal = 3U * static_cast<std::size_t>(observation.boundary.width);
        ASSERT_LT(horizontal, replacement.size());
        for (auto& weight : replacement) {
            weight = std::nextafter(weight, 1.0);
        }
        ASSERT_NE(replacement.front(), boundaryWeights.front());
        ASSERT_NE(replacement[horizontal], boundaryWeights[horizontal]);
        observation.replacement = observation.boundary;
        ++observation.replacement.identity;
        observation.replacement.weights.data = replacement.data();

        Words first{}, actual{};
        ASSERT_NO_FATAL_FAILURE(picture(a, first, stream, &observation));
        for (std::size_t slot = 0; slot < 4; ++slot) {
            SCOPED_TRACE(slot);
            auto b = a;
            b.spatial_dir.parts[slot].start_identity = observation.replacement.identity;
            Words second{};
            ASSERT_NO_FATAL_FAILURE(new_owner());
            observation.scannerViews = 0;
            ASSERT_NO_FATAL_FAILURE(picture(b, second, stream, &observation));
            for (const bool retry : {false, true}) {
                SCOPED_TRACE(retry);
                ASSERT_NO_FATAL_FAILURE(new_owner());
                observation.scannerViews = 0;
                ASSERT_NO_FATAL_FAILURE(picture(a, actual, stream, &observation));
                ASSERT_EQ(actual, first);
                auto& boundary = trace.fences.front().owner->dirStarts[slot];
                const auto check = [&](const std::vector<double>& expected) {
                    ASSERT_TRUE(boundary.complete);
                    ASSERT_NE(boundary.weights, nullptr);
                    ASSERT_EQ(boundary.bytes, expected.size() * sizeof(double));
                    const auto& binding = observation.boundFilters[slot];
                    ASSERT_EQ(binding.starts, boundary.weights);
                    ASSERT_EQ(boundary.width, observation.boundary.width);
                    ASSERT_EQ(boundary.height, observation.boundary.height);
                    std::vector<double> words(expected.size());
                    ASSERT_EQ(cudaMemcpy(words.data(), binding.starts, horizontal * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
                    ASSERT_EQ(cudaMemcpy(words.data() + horizontal, binding.starts + horizontal, (words.size() - horizontal) * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
                    EXPECT_EQ(std::memcmp(words.data(), expected.data(), boundary.bytes), 0);
                };
                ASSERT_NO_FATAL_FAILURE(check(boundaryWeights));
                const auto* old = boundary.weights;
                ASSERT_NO_FATAL_FAILURE(fail_copy(b, 1, &observation));
                EXPECT_EQ(trace.copies.back().label, "spatial DIR starts");
                EXPECT_EQ(boundary.weights, old);
                EXPECT_TRUE(boundary.complete);
                observation.boundFilters = {};
                ASSERT_NO_FATAL_FAILURE(picture(retry ? b : a, actual, other, &observation));
                EXPECT_EQ(trace.copies.size(), retry ? 1U : 0U);
                EXPECT_EQ(actual, retry ? second : first);
                ASSERT_NO_FATAL_FAILURE(check(retry ? replacement : boundaryWeights));
                ASSERT_NO_FATAL_FAILURE(picture(a, actual, stream, &observation));
                EXPECT_EQ(trace.copies.size(), retry ? 1U : 0U);
                EXPECT_EQ(actual, first);
                ASSERT_NO_FATAL_FAILURE(check(boundaryWeights));
            }
        }
        const auto& resources = *trace.fences.front().owner;
        ASSERT_NO_FATAL_FAILURE(picture(single, actual, other, &observation));
        for (std::size_t i = 1; i < 4; ++i) {
            EXPECT_FALSE(resources.dirStarts[i].complete);
            EXPECT_EQ(resources.dirStarts[i].weights, nullptr);
        }
    }

    void TablePublication::check_family_recovery(Fault fault) {
        using JuicerProcess::TestSupport::RootLifetimeObserver;
        auto& calls = JuicerTest::calls;
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        Observation observation;
        auto active = blurred_print(reference, observation, FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir);
        for (auto& component : active.spatial_dir.parts) {
            component = active.spatial_dir.parts[0];
            component.share = 0.25F;
        }
        enable_legacy_grain(active);
        with_preflash(active);
        const std::vector<float> table(std::size_t{64} * 720, 1.F);
        enable_gamut(active, table);
        const auto off = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        Words expected{}, direct{}, actual{};
        ASSERT_NO_FATAL_FAILURE(picture(off, direct, stream));
        const auto directCopies = copy_labels();
        ASSERT_EQ(directCopies.size(), 14U);
        ASSERT_NO_FATAL_FAILURE(new_owner());
        instanceToken = 1;
        ASSERT_NO_FATAL_FAILURE(picture(active, expected, stream, &observation));
        const auto activeCopies = copy_labels();
        ASSERT_EQ(activeCopies.size(), 23U + 13U + 1U + 3U + 4U);
        ASSERT_EQ(trace.fences.size(), 2U);
        auto& resources = *trace.fences.front().owner;
        auto& grain = *trace.fences.back().owner;
        const auto key = resources.ownerContextKey;
        const auto epoch = resources.contextEpoch;
        const auto ledger = resources.deviceLedger;
        const auto checkSets = [&](bool published) {
            EXPECT_EQ(resources.filmComplete, published);
            EXPECT_EQ(resources.outputGamutComplete, published);
            EXPECT_EQ(resources.printFilmDensityComplete, published);
            EXPECT_EQ(resources.printProfileComplete, published);
            EXPECT_EQ(resources.printMainComplete, published);
            EXPECT_EQ(resources.printPreflashComplete, published);
            EXPECT_EQ(grain.noiseComplete, published);
            for (const auto& boundary : resources.dirStarts) {
                EXPECT_EQ(boundary.complete, published);
            }
        };
        checkSets(true);
        const auto retire = [&] {
            ASSERT_NO_FATAL_FAILURE(new_owner());
            EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
        };

        // Member 1 keeps the original noise allocations alive throughout member 2's failure.
        instanceToken = 2;
        ASSERT_NO_FATAL_FAILURE(arm());
        cudaEvent_t olderReader = nullptr;
        const bool partial = fault == Fault::WangCopy || fault == Fault::GrainDrain || fault == Fault::GrainReap;
        const auto detect = [&] {
            if (fault == Fault::PrintWait) {
                fail_print_wait(resources);
            } else if (fault == Fault::StagingQuery || fault == Fault::FrameDrain) {
                auto changed = off;
                ++changed.film_exposure.sensitivity_hash;
                if (fault == Fault::StagingQuery) {
                    trace.rejectStagingQuery = true;
                    check_cuda(render(changed, ++submissionId), cudaErrorInvalidValue);
                    ASSERT_NE(trace.stagingQuery, nullptr) << diagnostic;
                    EXPECT_EQ(calls.queryFaultEvent, trace.stagingQuery);
                    EXPECT_EQ(calls.nextQuery, cudaSuccess);
                    calls.queryFaultEvent = nullptr;
                    check_observer(resources, "pinned staging completion query failed", trace.stagingQuery);
                    // Staging Y polls the new X generation before any later copy.
                    ASSERT_EQ(trace.copies.size(), 1U);
                    const auto& axis = trace.copies.front();
                    EXPECT_TRUE(axis.accepted && axis.label.ends_with(".x"));
                    EXPECT_EQ(axis.owner, &resources);
                    EXPECT_EQ(axis.epoch, epoch);
                    EXPECT_EQ(axis.stream, stream);
                    EXPECT_EQ(axis.staging, trace.stagingQuery);
                    EXPECT_GT(axis.record, 0U);
                    EXPECT_EQ(axis.record, trace.queriedRecord);
                } else {
                    trace.rejectFence = 1;
                    trace.rejectDrain = true;
                    check_cuda(render(changed, ++submissionId), cudaErrorInvalidResourceHandle);
                    ASSERT_TRUE(trace.fired);
                    ASSERT_FALSE(trace.fences.empty());
                    EXPECT_EQ(calls.failedRecordEvent, trace.fences.front().event);
                    EXPECT_TRUE(resources.frameUseFenceQuarantined);
                    EXPECT_NE(diagnostic.find("cudaStreamSynchronize(frame use)"), std::string::npos) << diagnostic;
                }
            } else {
                const bool driver = fault != Fault::DeferredFlag;
                instanceToken = 1;
                calls.nextScanDirFailure = !driver;
                ASSERT_EQ(observe(active, observation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                ASSERT_TRUE(trace.copies.empty());
                ASSERT_EQ(trace.fences.size(), 2U);
                olderReader = trace.fences.back().event;
                const auto id = submissionId;
                ASSERT_FALSE(resources.pendingScanErrorReadbacks.empty());
                if (driver) {
                    calls.queryFaultEvent = resources.pendingScanErrorReadbacks.back().event;
                    calls.nextQuery = cudaErrorInvalidValue;
                }
                instanceToken = 2;
                const auto outcome = render(off, ++submissionId);
                EXPECT_EQ(outcome.status.category, driver ? FJ_STATUS_CUDA_FAILURE : FJ_STATUS_PREPARATION_FAILURE) << diagnostic;
                EXPECT_EQ(calls.nextQuery, cudaSuccess);
                calls.queryFaultEvent = nullptr;
                EXPECT_NE(diagnostic.find(driver ? "event=" : "submission_id=" + std::to_string(id) + " "), std::string::npos) << diagnostic;
                EXPECT_EQ(copy_labels(), directCopies);
            }
        };
        ASSERT_NO_FATAL_FAILURE(RootLifetimeObserver::check_other_epoch(owner, resources, detect));
        EXPECT_EQ(calls.nextSynchronization, cudaSuccess);
        checkSets(false);
        if (fault == Fault::PrintWait || fault == Fault::StagingQuery) {
            ASSERT_EQ(trace.fences.size(), 1U);
            EXPECT_TRUE(trace.fences.front().recorded);
            EXPECT_FALSE(resources.frameUseFenceQuarantined || grain.frameUseFenceQuarantined);
        }

        if (partial) {
            ASSERT_NO_FATAL_FAILURE(RootLifetimeObserver::check_other_epoch(owner, resources, [&] {
                fail_noise_overwrite(fault, active, observation, grain, olderReader);
            }));
            if (fault != Fault::WangCopy) {
                checkSets(false);
            } else {
                EXPECT_TRUE(resources.filmComplete);
                const auto* stbn = grain.stbnData;
                const auto* tiles = grain.wangTilesData;
                ASSERT_NO_FATAL_FAILURE(picture(active, actual, other, &observation));
                EXPECT_EQ(actual, expected);
                std::vector<std::string> reloaded;
                for (const auto& copy : trace.copies) {
                    if (copy.owner == &grain) {
                        reloaded.push_back(copy.label);
                    }
                }
                EXPECT_EQ(reloaded, (std::vector<std::string>{"STBN", "Wang.tiles", "Wang.lut"}));
                EXPECT_EQ(grain.stbnData, stbn);
                EXPECT_EQ(grain.wangTilesData, tiles);
                checkSets(true);
                ASSERT_NO_FATAL_FAILURE(retire());
                return;
            }
        }

        const bool quarantined = fault == Fault::FrameDrain || fault == Fault::GrainDrain;
        if (quarantined) {
            EXPECT_GT(ledger->record_count_for_context(key, epoch), 0U);
            ASSERT_NO_FATAL_FAILURE(retire());
        }
        Observation inactive;
        inactive.checkInactiveTables = true;
        ASSERT_NO_FATAL_FAILURE(picture(off, actual, other, &inactive));
        EXPECT_EQ(actual, direct);
        EXPECT_TRUE(inactive.checkedInactiveTables);
        EXPECT_EQ(inactive.builds, 0U);
        EXPECT_EQ(copy_labels(), directCopies);
        ASSERT_NO_FATAL_FAILURE(picture(off, actual, stream));
        EXPECT_EQ(actual, direct);
        EXPECT_TRUE(trace.copies.empty());
        instanceToken = 1;
        // The intermediate enlarger frame may have resized scanner scratch.
        // Compare bindings within the recovered frame, using the same provider.
        Observation recoveredFrame;
        recoveredFrame.boundary = observation.boundary;
        ASSERT_NO_FATAL_FAILURE(picture(active, actual, other, &recoveredFrame));
        EXPECT_EQ(actual, expected);
        EXPECT_EQ(copy_labels(), activeCopies);
        if (!quarantined) {
            checkSets(true);
            ASSERT_NO_FATAL_FAILURE(retire());
        } else {
            EXPECT_NE(trace.faultEpoch, epoch);
            const auto& recovered = *trace.fences.front().owner;
            const auto newLedger = recovered.deviceLedger;
            const auto newEpoch = recovered.contextEpoch;
            ASSERT_NO_FATAL_FAILURE(new_owner());
            EXPECT_EQ(newLedger->record_count_for_context(key, newEpoch), 0U);
        }
    }

    TEST_F(TablePublication, LateErrorInvalidatesInactiveSets) {
        ASSERT_NO_FATAL_FAILURE(check_family_recovery(Fault::DeferredFlag));
        ASSERT_NO_FATAL_FAILURE(check_family_recovery(Fault::DeferredQuery));
    }

    TEST_F(TablePublication, PrintReadbackWaitInvalidatesBothOwners) {
        check_family_recovery(Fault::PrintWait);
    }

    TEST_F(TablePublication, RequestingStagingQueryInvalidatesBothOwners) {
        check_family_recovery(Fault::StagingQuery);
    }

    TEST_F(TablePublication, FailedProducerDrainInvalidatesBothOwners) {
        check_family_recovery(Fault::FrameDrain);
    }

    TEST_F(TablePublication, RetainedNoiseRetriesWholeSetAfterWangFailure) {
        check_family_recovery(Fault::WangCopy);
    }

    TEST_F(TablePublication, FailedGrainDrainInvalidatesBeforeRollback) {
        check_family_recovery(Fault::GrainDrain);
    }

    TEST_F(TablePublication, GrainReapInvalidatesBeforeRollback) {
        check_family_recovery(Fault::GrainReap);
    }

    TEST_F(TablePublication, AbortedProducerReportsAtDrain) {
        const auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        StreamWork work;
        work.stream = stream;
        work.cancel = true;
        JuicerTest::calls.nextScanDirFailure = true;
        ASSERT_EQ(render(input, 1, {StreamWork::after_scan, &work}).status.category, FJ_STATUS_CANCELLED) << diagnostic;
        work.release();
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_FALSE(JuicerTest::calls.nextScanDirFailure);
        ASSERT_FALSE(trace.fences.empty());
        const auto& resources = *trace.fences.front().owner;
        const auto ledger = resources.deviceLedger;
        const auto key = resources.ownerContextKey;
        const auto epoch = resources.contextEpoch;
        const JuicerCuda::NativeCall call(owner);
        JuicerCuda::Failure error;
        using JuicerProcess::TestSupport::RootLifetimeObserver;
        EXPECT_FALSE(RootLifetimeObserver::retire_context(call.root(), key, error));
        EXPECT_EQ(error.status.category, FJ_STATUS_PREPARATION_FAILURE) << error.diagnostic;
        EXPECT_NE(error.diagnostic.find("submission_id=1 "), std::string::npos) << error.diagnostic;
        EXPECT_TRUE(RootLifetimeObserver::retire_context(call.root(), key, error)) << error.diagnostic;
        EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
    }

    TEST_F(TablePublication, MissingFenceAndFailedDrainQuarantineWrites) {
        const auto a = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        auto b = a;
        ++b.film_exposure.sensitivity_hash;
        Words expected{}, actual{};
        ASSERT_NO_FATAL_FAILURE(picture(a, expected, stream));
        for (const bool staging : {false, true}) {
            ASSERT_NO_FATAL_FAILURE(arm());
            trace.rejectStaging = staging ? 1 : 0;
            trace.rejectFence = staging ? 0 : 1;
            JuicerTest::calls.nextSynchronization = cudaErrorInvalidValue;
            const auto outcome = render(b, ++submissionId);
            EXPECT_TRUE(trace.fired);
            EXPECT_EQ(outcome.status.native_code, cudaErrorInvalidResourceHandle) << diagnostic;
            EXPECT_EQ(JuicerTest::calls.nextSynchronization, cudaSuccess);
            EXPECT_NE(diagnostic.find(staging ? "cudaStreamSynchronize(pinned staging)" : "cudaStreamSynchronize(frame use)"), std::string::npos) << diagnostic;
            ASSERT_FALSE(trace.copies.empty());
            EXPECT_TRUE(trace.copies.front().accepted);
            auto& resources = *trace.copies.front().owner;
            EXPECT_TRUE(resources.frameUseFenceQuarantined);
            EXPECT_FALSE(resources.filmComplete);
            const auto copyCount = trace.copies.size();
            EXPECT_NE(render(a, ++submissionId).status.category, FJ_STATUS_SUCCESS);
            EXPECT_EQ(trace.copies.size(), copyCount);
            const auto epoch = resources.contextEpoch;
            const auto key = resources.ownerContextKey;
            const auto ledger = resources.deviceLedger;
            ASSERT_NO_FATAL_FAILURE(new_owner());
            EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
            ASSERT_NO_FATAL_FAILURE(picture(a, actual, other));
            EXPECT_NE(trace.faultEpoch, epoch);
            EXPECT_EQ(trace.copies.size(), 14U);
            EXPECT_EQ(actual, expected);
        }
    }

    TEST_F(TablePublication, StagingAndProducerRecordsAreDistinct) {
        const auto a = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        Words expected{}, actual{};
        ASSERT_NO_FATAL_FAILURE(picture(a, expected, stream));
        for (const bool staging : {true, false}) {
            ASSERT_NO_FATAL_FAILURE(new_owner());
            ASSERT_NO_FATAL_FAILURE(arm());
            trace.rejectStaging = staging ? 1 : 0;
            trace.rejectFence = staging ? 0 : 1;
            const auto syncs = JuicerTest::calls.synchronizations;
            ASSERT_EQ(render(a, ++submissionId).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            EXPECT_TRUE(trace.fired);
            ASSERT_EQ(trace.fences.size(), 1U);
            const auto& fence = trace.fences.front();
            EXPECT_TRUE(fence.upload);
            EXPECT_EQ(fence.recorded, staging);
            EXPECT_FALSE(fence.owner->tableUploadPending);
            EXPECT_EQ(JuicerTest::calls.synchronizations, syncs + 1);
            ASSERT_NO_FATAL_FAILURE(picture(a, actual, other));
            EXPECT_EQ(actual, expected);
            EXPECT_TRUE(trace.copies.empty());
        }
    }

    TEST_F(DirLayouts, ActiveHashReuse) {
        cudaStream_t other = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking), cudaSuccess);
        const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> next(other, cudaStreamDestroy);
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                const auto offset = static_cast<std::size_t>(y) * kPitch + 4U * static_cast<std::size_t>(x);
                const float level = x < kWidth / 2 ? 0.015F : 0.75F;
                pixels[offset] = level;
                pixels[offset + 1] = 0.5F * level;
                pixels[offset + 2] = 0.25F * level;
            }
        }
        ASSERT_EQ(cudaMemcpy(source, pixels.data(), sizeof(pixels), cudaMemcpyHostToDevice), cudaSuccess);

        // Keep exposure chromatic even with the synthetic unit basis.
        for (std::size_t i = 0; i < backing.spectralRgb.size(); i += 3) {
            backing.spectralRgb[i] = 0.5F;
            backing.spectralRgb[i + 2] = 0.25F;
        }
        using Bindings = JuicerTest::DirBindings;
        const auto draw = [&](const FjPreparedHostData& input, Bindings& binding, Words& words, bool second) {
            const bool active = input.dir_couplers.active != 0;
            const bool spatial = input.spatial_dir.recipe_hash != 0;
            auto* const selectedStream = second ? other : stream;
            frame.stream = reinterpret_cast<std::uintptr_t>(selectedStream);
            instanceToken = second ? 2 : 1;
            ASSERT_NO_FATAL_FAILURE(reset());
            Observation observation;
            observation.bindings = &binding;
            observation.useNonIdentityGaussian = true;
            observation.observeBackingOnly = true;
            EXPECT_EQ(submission(input, submissionId + 1).dir_hash, active ? input.dir_couplers.hash : 1U);
            ASSERT_EQ(observe(input, observation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(cudaStreamSynchronize(selectedStream), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(words.data(), output, sizeof(words), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(binding.preparations, 1U);
            ASSERT_EQ(binding.payloads, 1U);
            ASSERT_NE(binding.resources, nullptr);
            EXPECT_EQ(binding.recipe, input.dir_couplers.hash);
            EXPECT_EQ(binding.preparedRecipe, binding.recipe);
            EXPECT_EQ(binding.resources->filmDirHash, binding.recipe);
            EXPECT_EQ(binding.active, active);
            EXPECT_EQ(binding.payload, binding.prepared);
            for (const auto* pointer : binding.payload) {
                EXPECT_EQ(pointer != nullptr, active);
            }
            EXPECT_EQ(binding.finishes, spatial ? 1U : 0U);
            EXPECT_EQ(observation.builds, spatial ? 1U : 0U);
            EXPECT_EQ(binding.combined, observation.builds);
            EXPECT_EQ(binding.channels, 0U);
            EXPECT_EQ(binding.spreadOwner, input.spatial_dir.recipe_hash);
            EXPECT_TRUE(std::ranges::equal(binding.weights, input.spatial_dir.parts[0].weights));
            EXPECT_EQ(binding.initializations, 1U);
            EXPECT_EQ(binding.completions, 1U);
            if (spatial) {
                EXPECT_EQ(binding.spreadOwner, binding.recipe);
                if (binding.forceSpread) {
                    EXPECT_EQ(binding.rawSpread, *binding.forceSpread);
                }
                if (binding.rawSpread < 2) {
                    EXPECT_EQ(binding.descriptor, binding.rawSpread == 0 ? 2U : 3U);
                } else {
                    EXPECT_EQ(binding.descriptor, binding.rawSpread);
                }
                EXPECT_EQ(observation.buildScratch.descriptorHash, binding.descriptor);
            } else {
                EXPECT_EQ(binding.descriptor, 0U);
            }
        };
        const auto retire = [&](const JuicerCuda::Resources& resources) {
            const auto ledger = resources.deviceLedger;
            const auto key = resources.ownerContextKey;
            const auto epoch = resources.contextEpoch;
            ASSERT_GT(ledger->record_count_for_context(key, epoch), 0U);
            ASSERT_EQ(fj_cuda_retire_instance(owner, 1, nullptr).category, FJ_STATUS_SUCCESS);
            ASSERT_EQ(fj_cuda_retire_instance(owner, 2, nullptr).category, FJ_STATUS_SUCCESS);
            ASSERT_NO_FATAL_FAILURE(new_owner());
            EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
        };
        const auto repeat = [&](const FjPreparedHostData& input, const std::optional<std::uint64_t> forced, Words& control) {
            Bindings cold;
            cold.forceSpread = forced;
            ASSERT_NO_FATAL_FAILURE(draw(input, cold, control, false));
            EXPECT_FALSE(cold.reused);
            EXPECT_EQ(cold.gaussianRequests, 0U);
            for (const bool second : {false, true}) {
                Words words{};
                Bindings warm;
                // The ABI decodes the same immutable input on every call. Only device bindings persist.
                warm.forceSpread = forced;
                ASSERT_NO_FATAL_FAILURE(draw(input, warm, words, second));
                EXPECT_TRUE(warm.reused);
                EXPECT_EQ(warm.resources, cold.resources);
                EXPECT_EQ(warm.payload, cold.payload);
                EXPECT_EQ(warm.gaussianRequests, 0U);
                EXPECT_EQ(warm.weights, cold.weights);
                EXPECT_EQ(warm.descriptor, cold.descriptor);
                EXPECT_EQ(words, control);
            }
            ASSERT_NO_FATAL_FAILURE(retire(*cold.resources));
        };
        for (const auto route : {FJ_ROUTE_NEGATIVE_DIRECT, FJ_ROUTE_NEGATIVE_PRINT}) {
            SCOPED_TRACE(route);
            auto spread = backing.prepared(route, Schedule::FusedDir, true);
            spread.dir_couplers.weights[0][1] = 0.25F;
            spread.scanner_post = {};
            spread.print.glare_hash = 0;
            auto local = spread;
            local.spatial_dir = {};
            local.dir_couplers.hash = 17;
            auto off = spread;
            off.spatial_dir = {};
            off.dir_couplers = {};
            Words offWords{}, localWords{}, spreadWords{};
            ASSERT_NO_FATAL_FAILURE(repeat(off, {}, offWords));
            ASSERT_NO_FATAL_FAILURE(repeat(local, {}, localWords));
            ASSERT_NO_FATAL_FAILURE(repeat(spread, {}, spreadWords));
            ASSERT_NE(offWords, localWords);
            ASSERT_NE(localWords, spreadWords);
            ASSERT_NE(spreadWords, offWords);

            for (const auto& [raw, mapped] : std::array{std::pair{0U, 2U}, std::pair{1U, 3U}, std::pair{2U, 2U}, std::pair{3U, 3U}, std::pair{123U, 123U}}) {
                SCOPED_TRACE(raw);
                Words actual{};
                ASSERT_NO_FATAL_FAILURE(repeat(spread, raw, actual));
                EXPECT_EQ(actual, spreadWords);
                if (raw > 1) {
                    continue;
                }
                // Bind both reserved results of the Rust constructor through reuse.
                for (const bool spatial : {true, false}) {
                    SCOPED_TRACE(spatial);
                    auto forced = spatial ? spread : local;
                    forced.dir_couplers.hash = mapped;
                    if (spatial) {
                        forced.spatial_dir.recipe_hash = mapped;
                    }
                    ASSERT_NO_FATAL_FAILURE(repeat(forced, {}, actual));
                    EXPECT_EQ(actual, spatial ? spreadWords : localWords);
                }
            }

            const std::array shiftedAxis{-5.5F, 6.5F};
            auto shifted = spread;
            shifted.film_development.log_exposure = span(shiftedAxis);
            shifted.dir_couplers.hash = shifted.spatial_dir.recipe_hash = 19;
            Words shiftedWords{};
            ASSERT_NO_FATAL_FAILURE(repeat(shifted, {}, shiftedWords));
            ASSERT_NE(spreadWords, shiftedWords);
            const auto check = [&](const FjPreparedHostData& input, const Words& expected, bool second) {
                Bindings binding;
                Words words{};
                ASSERT_NO_FATAL_FAILURE(draw(input, binding, words, second));
                EXPECT_EQ(words, expected);
            };
            ASSERT_NO_FATAL_FAILURE(check(spread, spreadWords, false));
            ASSERT_NO_FATAL_FAILURE(check(off, offWords, true));
            ASSERT_NO_FATAL_FAILURE(check(spread, spreadWords, false));
            ASSERT_NO_FATAL_FAILURE(check(local, localWords, true));
            ASSERT_NO_FATAL_FAILURE(check(spread, spreadWords, false));
            ASSERT_NO_FATAL_FAILURE(check(local, localWords, true));
            ASSERT_NO_FATAL_FAILURE(check(shifted, shiftedWords, false));
            ASSERT_NO_FATAL_FAILURE(check(spread, spreadWords, true));

            Bindings before;
            Words words{};
            ASSERT_NO_FATAL_FAILURE(draw(shifted, before, words, false));
            ASSERT_EQ(words, shiftedWords);
            const auto ledger = before.resources->deviceLedger;
            const auto key = before.resources->ownerContextKey;
            const auto epoch = before.resources->contextEpoch;
            JuicerTest::calls.scannerLaunchFault = cudaErrorContextIsDestroyed;
            const auto lost = render(shifted, ++submissionId);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(std::exchange(JuicerTest::calls.scannerLaunchFault, cudaSuccess), cudaSuccess);
            ASSERT_EQ(lost.status.category, FJ_STATUS_CONTEXT_LOSS) << diagnostic;
            ASSERT_EQ(lost.flags, FJ_RENDER_ADMITTED | FJ_RENDER_CONTEXT_LOSS_PENDING);
            ASSERT_EQ(lost.retirement.context.epoch, epoch);
            ASSERT_EQ(lost.retirement.context.context, reinterpret_cast<std::uintptr_t>(key.contextOpaque));
            ASSERT_EQ(lost.retirement.context.device_id, key.deviceId);
            ASSERT_EQ(lost.retirement.instance_token, 1U);
            ASSERT_EQ(lost.retirement.submission_id, submissionId);
            ASSERT_EQ(fj_cuda_retire_context(owner, &lost.retirement, nullptr).category, FJ_STATUS_SUCCESS);
            EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
            Bindings recovered;
            ASSERT_NO_FATAL_FAILURE(draw(shifted, recovered, words, true));
            EXPECT_EQ(words, shiftedWords);
            EXPECT_FALSE(recovered.reused);
            EXPECT_EQ(recovered.resources->ownerContextKey, key);
            EXPECT_NE(recovered.resources->contextEpoch, epoch);
            ASSERT_NO_FATAL_FAILURE(check(spread, spreadWords, false));
            ASSERT_NO_FATAL_FAILURE(retire(*recovered.resources));
        }
    }

    TEST_F(DirLayouts, SourceFaultBlocksNextRequest) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        for (const auto route : {FJ_ROUTE_NEGATIVE_DIRECT, FJ_ROUTE_NEGATIVE_PRINT}) {
            for (const auto& [streamed, overflow] : {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}, std::pair{true, true}}) {
                SCOPED_TRACE(route);
                SCOPED_TRACE(streamed);
                SCOPED_TRACE(overflow);
                const bool print = route == FJ_ROUTE_NEGATIVE_PRINT;
                auto reporter = backing.prepared(print ? FJ_ROUTE_NEGATIVE_DIRECT : FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir, true);
                reporter.film_profile_key = {"reporting-film", 14};
                reporter.film_profile_asset_version = 42;
                reporter.dir_couplers.hash = reporter.spatial_dir.recipe_hash = 37;
                reporter.spatial_dir.hash = 38; // A new recipe changes the Rust spread hash too.
                const auto& bounds = frame.full_frame_extent;
                reporter.spatial_dir.full_frame_extent =
                    {bounds.x1, bounds.y1, bounds.x2 - bounds.x1, bounds.y2 - bounds.y1};
                const auto valid = [&](Words& words) {
                    ASSERT_NO_FATAL_FAILURE(reset());
                    Observation observation;
                    observation.useNonIdentityGaussian = true;
                    JuicerTest::DirBindings binding;
                    observation.bindings = &binding;
                    ASSERT_EQ(observe(reporter, observation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                    ASSERT_EQ(cudaMemcpy(words.data(), output, sizeof(words), cudaMemcpyDeviceToHost), cudaSuccess);
                    EXPECT_EQ(binding.combined, 1U);
                    EXPECT_EQ(binding.initializations, 1U);
                    EXPECT_EQ(binding.completions, 1U);
                };
                Words expected{};
                ASSERT_NO_FATAL_FAILURE(new_owner());
                ASSERT_NO_FATAL_FAILURE(valid(expected));
                ASSERT_NO_FATAL_FAILURE(new_owner());
                FjCudaContext context{};
                ASSERT_EQ(fj_cuda_inspect(owner, &frame, &context, nullptr).category, FJ_STATUS_SUCCESS);
                Observation sourceObservation;
                JuicerTest::DirBindings producerBinding;
                producerBinding.sampleFlag = true;
                sourceObservation.bindings = &producerBinding;
                sourceObservation.useNonIdentityGaussian = true;
                auto producer = backing.prepared(route, Schedule::FusedDir, true);
                if (streamed) {
                    sourceObservation.unavailablePlane = "spatial DIR rawCorrectionM";
                    producer.spatial_dir = prepared(reference, true, sourceObservation).spatial_dir;
                } else {
                    producer.spatial_dir.full_frame_extent = reporter.spatial_dir.full_frame_extent;
                }
                if (overflow) {
                    producer.output_color.flags = FJ_COLOR_UNBOUNDED_LINEAR;
                    producer.output_color.xyz_to_rgb[8] = 32.F;
                    producer.output_color.encoding.dwg_to_output[8] = std::numeric_limits<float>::max();
                }
                // Within DIR only the green receiver sum overflows.
                for (auto& donor : producer.dir_couplers.weights) {
                    donor[1] = std::numeric_limits<float>::max();
                }
                const auto reads = JuicerTest::calls.scanErrorReadbacks;
                ASSERT_EQ(observe(producer, sourceObservation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                const auto producingId = submissionId;
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                EXPECT_EQ(sourceObservation.failedAllocations > 0, streamed);
                EXPECT_EQ(producerBinding.combined, streamed ? 0U : 1U);
                EXPECT_EQ(producerBinding.channels, streamed ? 7U : 0U);
                EXPECT_EQ(producerBinding.initializations, 1U);
                EXPECT_EQ(producerBinding.completions, 1U);
                constexpr int kGreenFailure = (1 << 8) | (2 << 9);
                EXPECT_EQ(producerBinding.sourceBits, kGreenFailure);
                // Spectral scan can also flag the damaged density in bit zero.
                EXPECT_EQ(producerBinding.finalBits & ~1, kGreenFailure);
                if (overflow) {
                    EXPECT_EQ(producerBinding.finalBits, kGreenFailure | 1);
                }
                EXPECT_EQ(JuicerTest::calls.scanErrorReadbacks, reads + 1);
                ASSERT_GT(producerBinding.descriptor, 1U);
                ASSERT_EQ(producerBinding.recipe, producer.dir_couplers.hash);
                Observation detection;
                JuicerTest::DirBindings reportingBinding;
                detection.bindings = &reportingBinding;
                detection.useNonIdentityGaussian = true;
                const auto result = observe(reporter, detection);
                EXPECT_EQ(result.status.category, FJ_STATUS_PREPARATION_FAILURE) << diagnostic;
                EXPECT_EQ(result.status.api, FJ_API_NONE);
                EXPECT_EQ(result.status.native_code, 0);
                EXPECT_EQ(result.flags, FJ_RENDER_ADMITTED | FJ_RENDER_DEFERRED_DIR_ERROR);
                EXPECT_EQ(reportingBinding.finishes, 1U);
                EXPECT_NE(reportingBinding.rawSpread, producerBinding.descriptor);
                EXPECT_EQ(detection.builds, 0U);
                EXPECT_EQ(reportingBinding.combined, 0U);
                EXPECT_EQ(reportingBinding.channels, 0U);
                EXPECT_EQ(reportingBinding.initializations, 0U);
                EXPECT_EQ(reportingBinding.completions, 0U);
                EXPECT_EQ(JuicerTest::calls.scanErrorReadbacks, reads + 1);
                const std::string identity = std::string("route=") + (print ? "NegativePrintScan" : "NegativeDirectScan") +
                                             " profile=producer-film polarity=";
                EXPECT_NE(diagnostic.find(identity), std::string::npos) << diagnostic;
                const auto keys = " recipe_hash=" + std::to_string(producer.dir_couplers.hash) +
                                  " descriptor_hash=" + std::to_string(producerBinding.descriptor) +
                                  " submission_id=" + std::to_string(producingId) +
                                  " context_epoch=" + std::to_string(context.epoch) + " channel_mask=2 ";
                EXPECT_NE(diagnostic.find(keys), std::string::npos) << diagnostic;
                EXPECT_EQ(diagnostic.find("reporting-film"), std::string::npos);
                Words recovered{};
                ASSERT_NO_FATAL_FAILURE(valid(recovered));
                EXPECT_EQ(recovered, expected);
            }
        }
    }

    TEST_F(DirLayouts, WideAcrossLayouts) {
        struct Layout {
            std::string_view unavailablePlane;
            int raw;
            int temp;
            int cache;
        };
        constexpr std::array layouts{
            Layout{"", 3, 3, 3}, Layout{"spatial DIR logRawR", 3, 3, 2}, Layout{"spatial DIR logRawB", 3, 3, 0}, Layout{"spatial DIR filterTempC", 3, 2, 0}, Layout{"spatial DIR filterTempM", 3, 1, 0}, Layout{"spatial DIR rawCorrectionM", 1, 1, 0}};
        for (const auto& reference : fixture.at("cases")) {
            ASSERT_NO_FATAL_FAILURE(set_frame(reference));
            Words baseline{};
            std::array<std::vector<float>, 3> baselineCache;
            for (const auto& [unavailable, raw, temp, cache] : layouts) {
                SCOPED_TRACE(unavailable);
                ASSERT_NO_FATAL_FAILURE(new_owner());
                reset();
                Observation observation;
                observation.unavailablePlane = unavailable;
                ASSERT_EQ(observe(prepared(reference, true, observation), observation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                ASSERT_EQ(observation.builds, 1u);
                ASSERT_EQ(observation.fullGridWidePasses, 3U);
                EXPECT_EQ(observation.halfGridWidePasses, 0U);
                EXPECT_EQ(observation.availableRawPlanes, raw);
                EXPECT_EQ(observation.availableTempPlanes, temp);
                EXPECT_EQ(observation.cachedPlanes, cache);
                EXPECT_EQ(observation.failedAllocations > 0, !unavailable.empty());
                Words words{};
                ASSERT_NO_FATAL_FAILURE(compare_layout(reference, observation, words));
                if (unavailable.empty()) {
                    baseline = words;
                    std::copy_n(observation.planes.begin() + 3, 3, baselineCache.begin());
                } else {
                    const auto changed = std::inner_product(words.begin(), words.end(), baseline.begin(), 0u, std::plus<>{}, std::not_equal_to<>{});
                    EXPECT_EQ(changed, 0U);
                    for (int channel = 0; channel < cache; ++channel) {
                        EXPECT_EQ(observation.planes[static_cast<std::size_t>(3 + channel)], baselineCache[static_cast<std::size_t>(channel)]);
                    }
                }
            }
        }
    }

    TEST_F(DirLayouts, DedicatedGlareWithoutGrainV2) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        for (const auto* const plane : {"", "spatial DIR logRawR", "spatial DIR filterTempC", "spatial DIR filterTempM"}) {
            SCOPED_TRACE(plane);
            ASSERT_NO_FATAL_FAILURE(new_owner());
            Observation observation;
            observation.unavailablePlane = plane;
            ASSERT_EQ(observe(blurred_print(reference, observation), observation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(observation.builds, 1U);
            ASSERT_GE(observation.scannerViews, 2U);
            ASSERT_NE(probe.resources, nullptr);
            const auto& root = *probe.resources;
            EXPECT_EQ(observation.glareField, root.sharedTmpPlane);
            EXPECT_EQ(observation.glareBlur, root.scannerScratch.blurred);
            EXPECT_NE(observation.glareField, observation.glareBlur);
            if (*plane == '\0') {
                EXPECT_EQ(observation.availableTempPlanes, 3);
                EXPECT_EQ(observation.cachedPlanes, 3);
                const auto& dir = root.spatialDirScratch;
                ASSERT_NE(dir.filterTempM, nullptr);
                ASSERT_NE(dir.filterTempC, nullptr);
                EXPECT_NE(dir.filterTemp, dir.filterTempM);
                EXPECT_NE(dir.filterTemp, dir.filterTempC);
                EXPECT_NE(dir.filterTempM, dir.filterTempC);
                EXPECT_NE(observation.glareBlur, dir.filterTempC);
            }
        }
    }

    TEST_F(DirLayouts, NegativePrintReusesPlaneC) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        const auto grain = test_grain_v2();
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Observation dedicated;
        dedicated.dedicatedGlareBlur = true;
        auto input = blurred_print(reference, dedicated);
        input.film_grain = &grain;
        ASSERT_EQ(observe(input, dedicated).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_NE(probe.resources, nullptr);
        auto& root = *probe.resources;
        const auto* const c = root.spatialDirScratch.filterTempC;
        ASSERT_NE(c, nullptr);
        ASSERT_NE(dedicated.glareBlur, c);
        ASSERT_EQ(dedicated.glareBlur, root.scannerScratch.blurred);
        Words baseline{};
        ASSERT_EQ(cudaMemcpy(baseline.data(), output, sizeof(baseline), cudaMemcpyDeviceToHost), cudaSuccess);

        Observation shared;
        shared.boundary = dedicated.boundary;
        shared.retiredGlareBlur = dedicated.glareBlur;
        reset();
        ASSERT_EQ(observe(input, shared).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(probe.resources, &root);
        EXPECT_EQ(shared.availableTempPlanes, 3);
        EXPECT_EQ(shared.cachedPlanes, 3);
        EXPECT_GE(shared.scannerViews, 2U);
        EXPECT_EQ(shared.glareBlur, c);
        EXPECT_NE(shared.glareField, shared.glareBlur);
        EXPECT_EQ(root.scannerScratch.blurred, nullptr);
        EXPECT_EQ(root.spatialDirScratch.filterTempC, c);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        Words sharedPixels{};
        ASSERT_EQ(cudaMemcpy(sharedPixels.data(), output, sizeof(sharedPixels), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(sharedPixels, baseline);

        Observation restored;
        restored.boundary = dedicated.boundary;
        restored.dedicatedGlareBlur = true;
        restored.retiredGlareBlur = dedicated.glareBlur;
        reset();
        ASSERT_EQ(observe(input, restored).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(probe.resources, &root);
        EXPECT_EQ(shared.retiredGlareFrees + restored.retiredGlareFrees, 1U);
        EXPECT_EQ(restored.glareBlur, root.scannerScratch.blurred);
        EXPECT_NE(restored.glareBlur, c);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        Words restoredPixels{};
        ASSERT_EQ(cudaMemcpy(restoredPixels.data(), output, sizeof(restoredPixels), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(restoredPixels, baseline);
    }

    TEST_F(DirLayouts, LargePrintSharesFourPlanes) {
        using JuicerCuda::ResourceManager::DirFilteredStorage;
        JuicerTest::CertifiedBoundary boundary;
        frame.session_seed = 0x984f2b76;
        struct Raster {
            int width;
            int height;
            bool sharedFirst;
        };
        std::vector<Raster> cases{{7672, 540, false}, {7680, 540, false}};
        // An explicit measurement supplies one additional paired-start record.
        // Leave the two normal coverage cases in place on every invocation.
        const auto* path = std::getenv("FJ_DIR_PRINT_GRID");
        if (path) {
            auto record = Json::parse(std::ifstream(path));
            const auto width = record.at("width").get<int>();
            const auto height = record.at("height").get<int>();
            ASSERT_GE(std::min(width, height), 8);
            ASSERT_LE(std::max(width, height), 8850);
            ASSERT_LE(width * height, 8850 * 5520);
            ASSERT_EQ(record.at("sigma"), 4.);
            ASSERT_EQ(record.at("starts").size(), 3U * (static_cast<std::size_t>(width) + height));
            fixture.at("filters").push_back(std::move(record));
            cases.push_back({width, height, false});
            cases.push_back({width, height, true});
        }
        for (const auto& [width, height, sharedFirst] : cases) {
            SCOPED_TRACE(width);
            SCOPED_TRACE(height);
            const bool large = std::max(width, height) >= 7680 || width * height >= 33177600;
            std::size_t free = 0;
            std::size_t total = 0;
            if (path) {
                ASSERT_EQ(cudaMemGetInfo(&free, &total), cudaSuccess);
                ASSERT_GT(free, (std::size_t{3} << 30) + std::size_t{112} * width * height);
            }
            const auto planeBytes = static_cast<std::size_t>(width) * height * sizeof(float);
            ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(width, height, true));
            HalfGridPixels first;
            JuicerCuda::DeviceLedgerSnapshot control;
            std::array<std::size_t, 4> commands{};
            for (const bool forceDedicated : {!sharedFirst, sharedFirst}) {
                ASSERT_NO_FATAL_FAILURE(new_owner());
                ASSERT_NO_FATAL_FAILURE(reset_half_grid_output());
                GaussianObservations probe;
                const ObserveGaussians watch(probe);
                const bool shared = large && !forceDedicated;
                ThinFrame current{&probe, shared, planeBytes};
                Observation observation;
                observation.dedicatedGlareBlur = forceDedicated;
                observation.beforeScannerLaunch = ThinFrame::before_scan;
                observation.scannerLaunchUser = &current;
                const auto input = thin_print(boundary, observation);
                const auto counts = [] {
                    const auto& calls = JuicerTest::calls;
                    return std::array{calls.copies, calls.copyBytes, calls.synchronizations, calls.scanErrorReadbacks};
                };
                const auto before = counts();
                const auto start = std::chrono::steady_clock::now();
                const auto result = observe(input, observation);
                const auto returned = std::chrono::steady_clock::now();
                ASSERT_EQ(result.status.category, FJ_STATUS_SUCCESS) << diagnostic;
                EXPECT_EQ(result.flags, FJ_RENDER_ADMITTED);
                ASSERT_NE(current.generation, 0U);
                const auto& reservation = observation.carrierReservation;
                EXPECT_EQ(reservation.reservedBytes, 3 * planeBytes);
                EXPECT_EQ(reservation.chargedBytes, reservation.reservedBytes + reservation.committedBytes + reservation.retiringBytes);
                check_dir_layout(observation, Spektrafilm::DirScratchTier::Tier2, 3, 3, 3);
                EXPECT_EQ(observation.cachedPlanes, 3);
                EXPECT_EQ(observation.finalScratch.filteredStorage, shared ? DirFilteredStorage::HalationCarrier : DirFilteredStorage::Dedicated);
                EXPECT_EQ(observation.cachedLogDevelops, shared ? 1U : 0U);
                EXPECT_EQ(observation.cameraDevelops, shared ? 0U : 1U);
                const auto& root = *probe.resources;
                const auto ledger = root.deviceLedger;
                const auto tail = ledger->snapshot();
                EXPECT_EQ(root.retainedScratchLeaseGeneration, 0U);
                EXPECT_EQ(root.spatialDirScratch.rawCorrectionY == nullptr, large);
                EXPECT_EQ(root.scannerScratch.blurred == nullptr, large);
                EXPECT_EQ(root.sharedTmpPlane == nullptr, large);
                EXPECT_EQ(tail.reservedBytes, 0U);
                if (large) {
                    EXPECT_EQ(tail.retiringBytes, 0U);
                    EXPECT_EQ(probe.frees, (std::array<unsigned, 3>{1, 0, 0}));
                    const auto& retiring = observation.carrierRetirement;
                    EXPECT_GE(retiring.retiringBytes, 3 * planeBytes);
                    EXPECT_EQ(retiring.chargedBytes, retiring.committedBytes + retiring.retiringBytes + retiring.reservedBytes);
                    std::printf("Carrier reservation=%llu at release retiring=%llu committed=%llu\n",
                                static_cast<unsigned long long>(reservation.reservedBytes),
                                static_cast<unsigned long long>(retiring.retiringBytes),
                                static_cast<unsigned long long>(retiring.committedBytes));
                }
                auto delta = counts();
                for (std::size_t i = 0; i < delta.size(); ++i) {
                    delta[i] -= before[i];
                }
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                const auto ended = std::chrono::steady_clock::now();
                using Milliseconds = std::chrono::duration<double, std::milli>;
                std::printf("Print %dx%d sharedFirst=%d dedicated=%d return_ms=%.6f complete_ms=%.6f free_before=%zu\n",
                            width,
                            height,
                            sharedFirst,
                            forceDedicated,
                            Milliseconds(returned - start).count(),
                            Milliseconds(ended - start).count(),
                            free);
                HalfGridPixels output;
                ASSERT_NO_FATAL_FAILURE(read_half_grid_output(output, true));
                if (first.empty()) {
                    first = std::move(output);
                    control = current.live;
                    commands = delta;
                } else {
                    EXPECT_EQ(delta, commands);
                    const auto& dedicated = forceDedicated ? current.live : control;
                    const auto& normal = forceDedicated ? control : current.live;
                    EXPECT_EQ(dedicated.chargedBytes, normal.chargedBytes + (large ? 4 * planeBytes : 0));
                    EXPECT_EQ(dedicated.recordCount, normal.recordCount + (large ? 4 : 0));
                    ASSERT_EQ(output.size(), first.size());
                    EXPECT_EQ(std::memcmp(output.data(), first.data(), output.size() * sizeof(float)), 0);
                }
                std::printf("Print %d dedicated=%d lease=%llu live=%llu tail=%llu records=%llu words=%zu\n", width, forceDedicated, static_cast<unsigned long long>(current.generation), static_cast<unsigned long long>(current.live.chargedBytes), static_cast<unsigned long long>(tail.chargedBytes), static_cast<unsigned long long>(current.live.recordCount), first.size());
                ASSERT_NO_FATAL_FAILURE(new_owner());
                EXPECT_EQ(ledger->snapshot().chargedBytes, 0U);
            }
        }
    }

    TEST_F(DirLayouts, GrainOffPrintResizeRetention) {
        using JuicerCuda::ResourceManager::DirFilteredStorage;
        JuicerTest::CertifiedBoundary boundary;
        struct Raster {
            int width;
            int height;
            bool shared;
        };
        // The first inventory has room for the second raster. Neither its
        // filtered planes nor its glare plane should be displaced to force reuse.
        HalfGridPixels firstLarge;
        for (const auto& test : {Raster{7672, 542, false}, Raster{7680, 540, false}, Raster{640, 360, false}, Raster{7680, 540, true}}) {
            SCOPED_TRACE(test.width);
            ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(test.width, test.height, true));
            Observation observation;
            const auto input = thin_print(boundary, observation);
            ASSERT_EQ(observe(input, observation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            EXPECT_EQ(observation.finalScratch.filteredStorage, test.shared ? DirFilteredStorage::HalationCarrier : DirFilteredStorage::Dedicated);
            ASSERT_NE(observation.glareBlur, nullptr);
            EXPECT_EQ(observation.glareBlur == observation.buildScratch.filterTempC, test.shared);
            ASSERT_NE(observation.carrierOwner, nullptr);
            EXPECT_EQ(observation.carrierOwner->spatialDirScratch.has_owned_filtered_plane(), test.width < 7680);
            if (test.width == 7680) {
                HalfGridPixels output;
                ASSERT_NO_FATAL_FAILURE(read_half_grid_output(output, true));
                if (firstLarge.empty()) {
                    firstLarge = std::move(output);
                } else {
                    ASSERT_EQ(firstLarge.size(), output.size());
                    EXPECT_EQ(std::memcmp(firstLarge.data(), output.data(), output.size() * sizeof(float)), 0);
                }
            }
        }
    }

    TEST_F(DirLayouts, MixedPrintKeepsDedicatedStorage) {
        JuicerTest::CertifiedBoundary boundary;
        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(7680, 540, true));
        Observation mixed;
        auto input = thin_print(boundary, mixed);
        input.spatial_dir.parts[0].share = 0.75F;
        input.spatial_dir.parts[1].share = 0.25F;
        input.spatial_dir.parts[1].participating = 1;
        ASSERT_EQ(observe(input, mixed).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        EXPECT_EQ(mixed.finalScratch.filteredStorage, JuicerCuda::ResourceManager::DirFilteredStorage::Dedicated);
        EXPECT_NE(mixed.glareBlur, nullptr);
        EXPECT_NE(mixed.glareBlur, mixed.buildScratch.filterTempC);
        EXPECT_EQ(mixed.cameraDevelops, 1U);
    }

    TEST_F(DirLayouts, GrainOffPrintAbortRecovery) {
        using JuicerCuda::ResourceManager::DirFilteredStorage;
        using JuicerTest::DirPlaneFault;
        JuicerTest::CertifiedBoundary boundary;
        ASSERT_NO_FATAL_FAILURE(set_half_grid_frame(7680, 540, true));
        Observation control;
        control.dedicatedGlareBlur = true;
        const auto input = thin_print(boundary, control);
        ASSERT_EQ(observe(input, control).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        HalfGridPixels dedicated;
        ASSERT_NO_FATAL_FAILURE(read_half_grid_output(dedicated, true));
        ASSERT_NE(control.carrierOwner, nullptr);
        const auto& root = *control.carrierOwner;
        const auto ledger = root.deviceLedger;
        const auto tail = ledger->snapshot();
        enum class Fault : std::uint8_t {
            Carrier,
            Build,
            Final,
            Rollback,
            Log
        };
        for (const auto fault : {Fault::Carrier, Fault::Build, Fault::Final, Fault::Log, Fault::Rollback}) {
            SCOPED_TRACE(static_cast<int>(fault));
            ASSERT_NO_FATAL_FAILURE(reset_half_grid_output());
            Observation attempt;
            const auto request = thin_print(boundary, attempt);
            JuicerTest::TrackedAllocationFailure refusal{"scatter halation dedicated carrier", cudaErrorMemoryAllocation, cudaErrorMemoryAllocation};
            switch (fault) {
                case Fault::Carrier:
                    JuicerTest::trackedAllocationFailure = &refusal;
                    break;
                case Fault::Build:
                    attempt.planeFault = DirPlaneFault::BuildTempC;
                    break;
                case Fault::Final:
                    attempt.planeFault = DirPlaneFault::FinalCacheR;
                    break;
                case Fault::Rollback:
                    attempt.rollbackFreeFault = cudaErrorInvalidValue;
                    [[fallthrough]];
                case Fault::Log:
                    attempt.unavailablePlane = "spatial DIR logRawR";
                    break;
            }
            const auto outcome = observe(request, attempt);
            JuicerTest::trackedAllocationFailure = nullptr;
            EXPECT_EQ(outcome.flags, FJ_RENDER_ADMITTED);
            EXPECT_EQ(attempt.cachedLogDevelops, 0U);
            EXPECT_EQ(attempt.builds, fault == Fault::Final || fault == Fault::Log ? 1U : 0U);
            if (fault == Fault::Carrier) {
                EXPECT_GT(refusal.allocations, 0U);
                EXPECT_EQ(outcome.status.category, FJ_STATUS_ALLOCATION_FAILURE) << diagnostic;
                EXPECT_EQ(outcome.status.native_code, cudaErrorMemoryAllocation);
            } else if (fault == Fault::Build || fault == Fault::Final) {
                EXPECT_EQ(attempt.buildScratch.filteredStorage, DirFilteredStorage::HalationCarrier);
                EXPECT_EQ(outcome.status.category, FJ_STATUS_PREPARATION_FAILURE) << diagnostic;
            } else if (fault == Fault::Rollback) {
                EXPECT_EQ(attempt.failedAllocations, 1U);
                EXPECT_EQ(outcome.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
                EXPECT_EQ(outcome.status.native_code, cudaErrorInvalidValue);
            } else {
                EXPECT_GT(attempt.failedAllocations, 0U);
                ASSERT_EQ(outcome.status.category, FJ_STATUS_SUCCESS) << diagnostic;
                check_dir_layout(attempt, Spektrafilm::DirScratchTier::Tier2, 3, 3, 2);
                EXPECT_EQ(attempt.cameraDevelops, 1U);
                EXPECT_EQ(attempt.finalScratch.filteredStorage, DirFilteredStorage::Dedicated);
                EXPECT_NE(attempt.glareBlur, attempt.buildScratch.filterTempC);
            }
            HalfGridPixels actual;
            ASSERT_NO_FATAL_FAILURE(read_half_grid_output(actual, fault == Fault::Log));
            if (fault == Fault::Log) {
                EXPECT_EQ(std::memcmp(actual.data(), dedicated.data(), dedicated.size() * sizeof(float)), 0);
            }
            EXPECT_EQ(root.retainedScratchLeaseGeneration, 0U);
            EXPECT_EQ(ledger->snapshot().reservedBytes, 0U);
            EXPECT_FALSE(root.spatialDirScratch.has_owned_filtered_plane());
            ASSERT_NO_FATAL_FAILURE(reset_half_grid_output());
            Observation recovery;
            ASSERT_EQ(observe(thin_print(boundary, recovery), recovery).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            EXPECT_EQ(recovery.cachedLogDevelops, 1U);
            // A failed physical free restores the unpublished record to its
            // exact owner. It remains charged until the context drain.
            const auto recovered = ledger->snapshot();
            const auto held = fault == Fault::Rollback ? std::size_t{7680} * 540 * sizeof(float) : 0U;
            EXPECT_EQ(recovered.chargedBytes, tail.chargedBytes + held);
            EXPECT_EQ(recovered.retiringBytes, held);
            EXPECT_EQ(recovered.reservedBytes, 0U);
            EXPECT_EQ(recovered.committedBytes, tail.committedBytes);
            if (fault == Fault::Rollback) {
                EXPECT_TRUE(root.deviceAllocationRecords.contains(attempt.tempC));
            }
            ASSERT_NO_FATAL_FAILURE(read_half_grid_output(actual, true));
            EXPECT_EQ(std::memcmp(actual.data(), dedicated.data(), dedicated.size() * sizeof(float)), 0);
        }
        ASSERT_NO_FATAL_FAILURE(new_owner());
        EXPECT_EQ(ledger->snapshot().chargedBytes, 0U);
    }

    TEST_F(DirLayouts, PrintWithDedicatedHalationCarrier) {
        using namespace JuicerCuda::ResourceManager;
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        frame.session_seed = 0x984f2b76;
        const auto grain = test_grain_v2();
        Observation observation;
        observation.useNonIdentityGaussian = true;
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        auto input = blurred_print(reference, observation, FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir);
        input.film_grain = &grain;
        input.optics = halation_dir_input(backing).optics;
        input.optics.full_frame = input.spatial_dir.full_frame_extent;
        ASSERT_EQ(observe(input, observation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(observation.availableTempPlanes, 3);
        ASSERT_EQ(observation.cachedPlanes, 3);
        EXPECT_EQ(observation.cachedLogDevelops, 1U);
        EXPECT_EQ(observation.cameraDevelops, 0U);
        const auto& scratch = observation.finalScratch;
        EXPECT_EQ(scratch.filteredStorage, DirFilteredStorage::HalationCarrier);
        ASSERT_NE(observation.halationCarrier, nullptr);
        auto* const carrier = static_cast<float*>(observation.halationCarrier);
        const auto area = reference.at("width").get<std::size_t>() * reference.at("height").get<std::size_t>();
        EXPECT_EQ(scratch.filteredCorrectionC, carrier);
        EXPECT_EQ(scratch.filteredCorrectionM, carrier + area);
        EXPECT_EQ(scratch.filteredCorrectionY, carrier + 2 * area);
        EXPECT_EQ(observation.scannerRgb, (std::array{carrier, carrier + area, carrier + 2 * area}));
        EXPECT_GT(observation.scannerViews, 3U);
        ASSERT_NE(scratch.logRawB, nullptr);
        ASSERT_NE(scratch.logRawG, nullptr);
        ASSERT_NE(scratch.logRawR, nullptr);
        EXPECT_NE(scratch.logRawB, scratch.logRawG);
        EXPECT_NE(scratch.logRawB, scratch.logRawR);
        EXPECT_NE(scratch.logRawG, scratch.logRawR);
        ASSERT_NE(probe.resources, nullptr);
        const auto& retained = probe.resources->spatialDirScratch;
        EXPECT_FALSE(retained.has_owned_filtered_plane());
        Words shared{};
        ASSERT_NO_FATAL_FAILURE(read_pixels(shared));
        const auto width = static_cast<std::size_t>(reference.at("width").get<int>());
        const auto height = static_cast<std::size_t>(reference.at("height").get<int>());
        for (std::size_t index = 0; index < shared.size(); ++index) {
            if (index / kPitch >= height || index % kPitch >= 4 * width) {
                EXPECT_EQ(shared[index], std::bit_cast<std::uint32_t>(kCanary));
            }
        }

        // Refill independent filtered storage under the warm lease. A later
        // eligible frame keeps those already owned planes for that lease.
        for (const bool dedicatedGlare : {true, false}) {
            ASSERT_NO_FATAL_FAILURE(reset());
            Observation next;
            next.boundary = observation.boundary;
            next.useNonIdentityGaussian = true;
            next.dedicatedGlareBlur = dedicatedGlare;
            ASSERT_EQ(observe(input, next).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            EXPECT_EQ(next.finalScratch.filteredStorage, DirFilteredStorage::Dedicated);
            check_dir_layout(next, Spektrafilm::DirScratchTier::Tier2, 3, 3, 3);
            EXPECT_EQ(next.cachedLogDevelops, 0U);
            EXPECT_EQ(next.cameraDevelops, 1U);
            EXPECT_EQ(next.finalScratch.filteredCorrectionC, retained.filteredCorrectionC);
            EXPECT_EQ(next.finalScratch.rawCorrectionY, scratch.rawCorrectionY);
            EXPECT_EQ(next.finalScratch.filterTempC, scratch.filterTempC);
            Words dedicated{};
            ASSERT_NO_FATAL_FAILURE(read_pixels(dedicated));
            EXPECT_EQ(dedicated, shared);
        }

        ASSERT_NO_FATAL_FAILURE(new_owner());
        ASSERT_NO_FATAL_FAILURE(reset());
        Observation unblurred;
        unblurred.boundary = observation.boundary;
        unblurred.useNonIdentityGaussian = true;
        input.scanner_post.glare_blur_sigma_px = 0.F;
        input.scanner_post.glare_blur_radius = 0;
        ASSERT_EQ(observe(input, unblurred).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        check_dir_layout(unblurred, Spektrafilm::DirScratchTier::Tier2, 3, 3, 3);
        EXPECT_EQ(unblurred.finalScratch.filteredStorage, DirFilteredStorage::Dedicated);
        EXPECT_EQ(unblurred.cachedLogDevelops, 0U);
        EXPECT_EQ(unblurred.cameraDevelops, 1U);
    }

    TEST_F(DirLayouts, SiblingQueryFailureReleasesCarrier) {
        using namespace JuicerCuda;
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        frame.session_seed = 0x984f2b76;
        const auto grain = test_grain_v2();
        for (const bool afterWait : {false, true}) {
            for (const bool siblingFirst : {false, true}) {
                SCOPED_TRACE(::testing::Message() << "post-wait=" << afterWait << " sibling-first=" << siblingFirst);
                ASSERT_NO_FATAL_FAILURE(new_owner());
                GaussianObservations probe;
                const ObserveGaussians watch(probe);
                StreamWork hold;
                hold.stream = stream;
                Observation first;
                first.useNonIdentityGaussian = true;
                first.scannerLaunchUser = &hold;
                first.beforeScannerLaunch = [](void* user) {
                    auto& work = *static_cast<StreamWork*>(user);
                    work.queued = cudaLaunchHostFunc(work.stream, StreamWork::finish, &work) == cudaSuccess;
                };
                auto input = blurred_print(reference, first, FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir);
                input.film_grain = &grain;
                input.optics = halation_dir_input(backing).optics;
                input.optics.full_frame = input.spatial_dir.full_frame_extent;
                ASSERT_EQ(observe(input, first).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                ASSERT_TRUE(hold.queued && hold.wait_until_entered());
                hold.release();
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                ASSERT_FALSE(hold.timedOut.load());
                ASSERT_NE(probe.resources, nullptr);
                auto& root = *probe.resources;
                const auto ledger = root.deviceLedger;
                // Simulate a busy carrier during sibling retirement so both records reach the next checkpoint.
                ASSERT_EQ(root.retireQueue.size(), 1U);
                ASSERT_EQ(root.retireQueue.front().deviceBuffer.get(), first.halationCarrier);
                void* plane = nullptr;
                Failure retirement;
                ASSERT_TRUE(allocate_owned_device(root, &plane, sizeof(float), "sibling plane", retirement));
                JuicerTest::calls.queryFaultEvent = root.retireQueue.front().completion.get();
                JuicerTest::calls.nextQuery = cudaErrorNotReady;
                bool queued = false;
                {
                    const std::lock_guard lock(root.m);
                    queued = retire_ptr_locked(root, plane, sizeof(float), Resources::RetireKind::DeviceFree, stream, "sibling plane", retirement, true);
                }
                JuicerTest::calls.queryFaultEvent = nullptr;
                EXPECT_EQ(std::exchange(JuicerTest::calls.nextQuery, cudaSuccess), cudaSuccess);
                ASSERT_TRUE(queued) << retirement.diagnostic;
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                const auto before = ledger->snapshot();
                const auto carrierBytes = first.halationCarrierBytes;
                ASSERT_GT(carrierBytes, 0U);
                const auto other = before.chargedBytes - before.retiringBytes;
                auto& queue = root.retireQueue;
                const auto carrier = std::ranges::find_if(queue, [&](const auto& entry) {
                    return entry.deviceBuffer.get() == first.halationCarrier;
                });
                ASSERT_NE(carrier, queue.end());
                ASSERT_GT(carrier->halationCarrier.requestedWidth, 0);
                const auto sibling = std::ranges::find_if(queue, [&](const auto& entry) {
                    return entry.deviceBuffer.get() && entry.deviceBuffer.get() != first.halationCarrier && entry.completionRecorded;
                });
                ASSERT_NE(sibling, queue.end());
                auto* const producerEvent = carrier->completion.get();
                auto* const siblingEvent = sibling->completion.get();
                const auto carrierId = CarrierAccounting::id(carrier->deviceBuffer);
                const auto siblingId = CarrierAccounting::id(sibling->deviceBuffer);
                ASSERT_NE(carrierId, siblingId);
                ASSERT_EQ(CarrierAccounting::state(*ledger, carrierId), DeviceReservationState::Retiring);
                ASSERT_NE(producerEvent, siblingEvent);
                ASSERT_EQ(cudaEventQuery(producerEvent), cudaSuccess);
                ASSERT_EQ(cudaEventQuery(siblingEvent), cudaSuccess);
                probe.candidates = {first.halationCarrier, sibling->deviceBuffer.get(), nullptr};

                // Removing the head promotes the last entry, so these positions control which query runs first.
                std::vector<Resources::RetireEntry> ordered;
                ordered.reserve(queue.size());
                ordered.emplace_back(std::move(*(siblingFirst ? sibling : carrier)));
                for (auto it = queue.begin(); it != queue.end(); ++it) {
                    if (it != sibling && it != carrier) {
                        ordered.emplace_back(std::move(*it));
                    }
                }
                ordered.emplace_back(std::move(*(siblingFirst ? carrier : sibling)));
                queue.swap(ordered);

                Observation successor;
                successor.useNonIdentityGaussian = true;
                successor.boundary = first.boundary;
                struct Queries {
                    cudaEvent_t carrier = nullptr;
                    cudaEvent_t sibling = nullptr;
                    const Observation& frame;
                    bool afterWait;
                    unsigned carrierQueries = 0;
                    unsigned siblingQueries = 0;
                    bool siblingFirst = false;
                    unsigned faultPass = 0;
                    Queries(const Observation& successor, bool wait) : frame(successor), afterWait(wait) {}
                    Queries(const Queries&) = delete;
                    Queries& operator=(const Queries&) = delete;
                    Queries(Queries&&) = delete;
                    Queries& operator=(Queries&&) = delete;
                    ~Queries() {
                        auto& calls = JuicerTest::calls;
                        calls.queryUser = nullptr;
                        calls.deferQuery = nullptr;
                        calls.queryFaultEvent = nullptr;
                        calls.nextQuery = cudaSuccess;
                    }
                } queries{successor, afterWait};
                queries.carrier = producerEvent;
                queries.sibling = siblingEvent;
                auto& calls = JuicerTest::calls;
                calls.queryUser = &queries;
                calls.queryFaultEvent = siblingEvent;
                calls.nextQuery = cudaErrorInvalidValue;
                calls.deferQuery = [](cudaEvent_t event, void* user) noexcept {
                    auto& state = *static_cast<Queries*>(user);
                    if (event == state.carrier) {
                        ++state.carrierQueries;
                        return state.afterWait && state.carrierQueries == 1;
                    }
                    if (event == state.sibling && JuicerTest::calls.nextQuery != cudaSuccess) {
                        if (++state.siblingQueries == 1 && state.afterWait) {
                            return true;
                        }
                        state.faultPass = state.frame.transitionReaps;
                        state.siblingFirst = state.carrierQueries < state.siblingQueries;
                    }
                    return false;
                };
                const auto outcome = observe(input, successor);
                EXPECT_EQ(calls.nextQuery, cudaSuccess);
                calls.deferQuery = nullptr;
                calls.queryFaultEvent = nullptr;
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                const auto drained = ledger->snapshot();
                EXPECT_EQ(outcome.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
                EXPECT_EQ(outcome.status.api, FJ_API_CUDA_RUNTIME);
                EXPECT_EQ(outcome.status.native_code, cudaErrorInvalidValue);
                EXPECT_EQ(queries.siblingFirst, siblingFirst);
                EXPECT_EQ(queries.faultPass, afterWait ? 1U : 0U);
                EXPECT_EQ(queries.carrierQueries, afterWait ? 2U : 1U);
                EXPECT_EQ(queries.siblingQueries, queries.carrierQueries);
                EXPECT_EQ(successor.halationCarrier, nullptr);
                EXPECT_EQ(successor.finalScratch.filteredCorrectionC, nullptr);
                EXPECT_EQ(probe.frees[0], 1U);
                EXPECT_EQ(probe.frees[1], 1U);
                EXPECT_EQ(drained.chargedBytes, other);
                EXPECT_EQ(CarrierAccounting::state(*ledger, carrierId), DeviceReservationState::Released);
                EXPECT_EQ(CarrierAccounting::state(*ledger, siblingId), DeviceReservationState::Released);
                EXPECT_FALSE(std::ranges::any_of(queue, [&](const auto& entry) {
                    return entry.deviceBuffer.get() == first.halationCarrier;
                }));

                // A lingering carrier charge would bring this reservation exactly to the exclusive cap.
                ASSERT_LT(other + carrierBytes, before.capBytes);
                const auto requestBytes = before.capBytes - other - carrierBytes;
                {
                    DeviceByteReservation bank;
                    Failure failure;
                    const bool admitted = ledger->reserve({root.ownerContextKey, root.contextEpoch, requestBytes}, bank, failure);
                    std::printf("postWait=%d siblingFirst=%d carrierId=%llu event=%p siblingId=%llu event=%p H=%llu C=%llu B=%llu cap=%llu drained=%llu frees=%u admitted=%d\n",
                                afterWait,
                                siblingFirst,
                                static_cast<unsigned long long>(carrierId),
                                static_cast<void*>(producerEvent),
                                static_cast<unsigned long long>(siblingId),
                                static_cast<void*>(siblingEvent),
                                static_cast<unsigned long long>(other),
                                static_cast<unsigned long long>(carrierBytes),
                                static_cast<unsigned long long>(requestBytes),
                                static_cast<unsigned long long>(before.capBytes),
                                static_cast<unsigned long long>(drained.chargedBytes),
                                probe.frees[0],
                                admitted);
                    EXPECT_TRUE(admitted) << failure.diagnostic;
                }
                ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
                EXPECT_EQ(probe.frees[0], 1U);
                EXPECT_EQ(ledger->snapshot().chargedBytes, 0U);
            }
        }
    }

    TEST_F(DirLayouts, ScanFailureReleasesDonatedCarrier) {
        using namespace JuicerCuda;
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        const auto grain = test_grain_v2();
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Observation first;
        first.useNonIdentityGaussian = true;
        auto input = blurred_print(reference, first, FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir);
        input.film_grain = &grain;
        input.optics = halation_dir_input(backing).optics;
        input.optics.full_frame = input.spatial_dir.full_frame_extent;
        ASSERT_EQ(observe(input, first).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_NE(probe.resources, nullptr);
        auto& root = *probe.resources;
        const auto ledger = root.deviceLedger;
        ASSERT_EQ(root.retireQueue.size(), 1U);
        const auto id = CarrierAccounting::id(root.retireQueue.front().deviceBuffer);
        probe.candidates[0] = first.halationCarrier;
        Failure failure;
        ScanErrorReadbackResult readbacks;
        ASSERT_TRUE(poll_scan_error_readbacks(root, readbacks, failure));
        std::array<ScanErrorBuffer, 2> leases{};
        for (auto& lease : leases) {
            ASSERT_TRUE(acquire_scan_error_buffer(root, lease, failure));
        }
        const auto before = ledger->snapshot();
        Observation successor;
        successor.boundary = first.boundary;
        successor.useNonIdentityGaussian = true;
        successor.trackedAllocation = {
            .label = "frame scan error flag", .user = &probe, .beforeAllocate = [](Resources& resources, void* user) {
                EXPECT_EQ(static_cast<GaussianObservations*>(user)->frees[0], 0U);
                EXPECT_TRUE(resources.retireQueue.empty());
                EXPECT_EQ(resources.deviceLedger->snapshot().retiringBytes, 0U);
            }};
        JuicerTest::calls.nextScanErrorHostAllocation = cudaErrorInvalidValue;
        const auto outcome = observe(input, successor);
        EXPECT_EQ(std::exchange(JuicerTest::calls.nextScanErrorHostAllocation, cudaSuccess), cudaSuccess);
        EXPECT_EQ(outcome.status.native_code, cudaErrorInvalidValue) << diagnostic;
        EXPECT_EQ(successor.trackedAllocation.count, 1U);
        EXPECT_EQ(successor.halationCarrier, nullptr);
        EXPECT_EQ(successor.builds, 0U);
        EXPECT_EQ(probe.frees[0], 1U);
        EXPECT_EQ(CarrierAccounting::state(*ledger, id), DeviceReservationState::Released);
        EXPECT_EQ(ledger->snapshot().chargedBytes, before.chargedBytes - first.halationCarrierBytes);
        for (const auto& lease : leases) {
            EXPECT_TRUE(release_scan_error_buffer(root, lease.host, failure));
        }
        ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(probe.frees[0], 1U);
        EXPECT_EQ(ledger->snapshot().chargedBytes, 0U);
    }

    TEST_F(DirLayouts, CarrierTransferRacesReaper) {
        using namespace JuicerCuda;
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        const auto grain = test_grain_v2();
        for (const bool detachFirst : {false, true}) {
            SCOPED_TRACE(detachFirst);
            ASSERT_NO_FATAL_FAILURE(new_owner());
            GaussianObservations probe;
            const ObserveGaussians watch(probe);
            Observation first;
            first.useNonIdentityGaussian = true;
            auto input = blurred_print(reference, first, FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir);
            input.film_grain = &grain;
            input.optics = halation_dir_input(backing).optics;
            input.optics.full_frame = input.spatial_dir.full_frame_extent;
            ASSERT_EQ(observe(input, first).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_NE(probe.resources, nullptr);
            auto& root = *probe.resources;
            const auto ledger = root.deviceLedger;
            ASSERT_EQ(root.retireQueue.size(), 1U);
            const auto extent = root.retireQueue.front().halationCarrier;
            const auto id = CarrierAccounting::id(root.retireQueue.front().deviceBuffer);
            const auto bytes = first.halationCarrierBytes;
            Failure failure;
            TrackedDeviceAllocations::node_type second;
            ASSERT_TRUE(allocate_tracked_device_buffer(root, bytes, "second carrier", second, failure));
            probe.candidates = {first.halationCarrier, second.key(), nullptr};
            const auto secondId = CarrierAccounting::id(second.mapped());
            auto& calls = JuicerTest::calls;
            calls.queryFaultEvent = root.retireQueue.front().completion.get();
            calls.nextQuery = cudaErrorNotReady;
            const bool queued = retire_frame_scratch_allocation(root, second.key(), bytes, second.mapped(), stream, extent, failure);
            calls.queryFaultEvent = nullptr;
            EXPECT_EQ(std::exchange(calls.nextQuery, cudaSuccess), cudaSuccess);
            ASSERT_TRUE(queued);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(root.retireQueue.size(), 2U);
            auto* const event = root.retireQueue.front().completion.get();
            auto* const otherEvent = root.retireQueue.back().completion.get();
            ASSERT_NE(event, otherEvent);
            const auto before = ledger->snapshot();
            ResourceManager::SubmissionTransaction transaction;
            transaction.active = true;
            transaction.snapshot.deviceContextKey = root.ownerContextKey;
            transaction.contextEpoch = root.contextEpoch;
            FrameDeviceAllocations next;
            void* carrier = nullptr;
            HalationCarrierHandoff handoff{transaction, extent, next, carrier};
            std::size_t ordinaryBytes = 0;
            std::size_t checkpointBytes = 0;
            // Both producer queries fail. A secondary loss must not replace
            // the first CUDA error or move either record.
            calls.queryFaultEvent = event;
            calls.nextQuery = cudaErrorInvalidValue;
            calls.queryUser = otherEvent;
            calls.deferQuery = [](cudaEvent_t current, void* user) noexcept {
                if (current == user) {
                    JuicerTest::calls.queryFaultEvent = current;
                    JuicerTest::calls.nextQuery = cudaErrorContextIsDestroyed;
                }
                return false;
            };
            const bool polled = reap_scratch_queue(root, &handoff, checkpointBytes, failure);
            calls.deferQuery = nullptr;
            calls.queryUser = nullptr;
            calls.queryFaultEvent = nullptr;
            EXPECT_EQ(std::exchange(calls.nextQuery, cudaSuccess), cudaSuccess);
            EXPECT_FALSE(polled);
            EXPECT_EQ(failure.status.native_code, cudaErrorInvalidValue);
            ASSERT_TRUE(failure.cleanupContextLoss);
            EXPECT_EQ(failure.cleanupContextLoss->native_code, cudaErrorContextIsDestroyed);
            EXPECT_EQ(checkpointBytes, 0U);
            EXPECT_EQ(carrier, nullptr);
            EXPECT_TRUE(next.records.empty());
            EXPECT_EQ(ledger->snapshot().chargedBytes, before.chargedBytes);
            JuicerTest::CarrierRace race;
            race.detachFirst = detachFirst;
            const int device = root.deviceId;
            race.reaper = std::async(std::launch::async, [&, start = race.start.get_future()] {
                if (start.wait_for(std::chrono::seconds(5)) != std::future_status::ready || cudaSetDevice(device) != cudaSuccess) {
                    return false;
                }
                const ObserveGaussians count(probe);
                Failure error;
                return reap_retired_allocations(root, ordinaryBytes, error);
            });
            JuicerTest::carrierRace = &race;
            const bool success = reap_transition_allocations(root, checkpointBytes, failure, &handoff);
            JuicerTest::carrierRace = nullptr;
            EXPECT_TRUE(race.completed);
            ASSERT_TRUE(race.reaper.get());
            ASSERT_TRUE(success) << failure.diagnostic;
            EXPECT_TRUE(root.retireQueue.empty());
            EXPECT_EQ(root.retireBytes, 0U);
            EXPECT_EQ(root.retireScratchBytes, 0U);
            EXPECT_EQ(ordinaryBytes, detachFirst ? 0U : 2 * bytes);
            EXPECT_EQ(checkpointBytes, detachFirst ? bytes : 0U);
            EXPECT_EQ(ledger->snapshot().chargedBytes, before.chargedBytes - ordinaryBytes - checkpointBytes);
            for (auto* handle : {event, otherEvent}) {
                EXPECT_EQ(std::ranges::count(root.completionEventPool, handle, &RetiredEvent::get), 1);
            }
            EXPECT_EQ(probe.frees[1], 1U);
            EXPECT_EQ(CarrierAccounting::state(*ledger, secondId), DeviceReservationState::Released);
            EXPECT_EQ(probe.frees[0], detachFirst ? 0U : 1U);
            if (detachFirst) {
                ASSERT_EQ(carrier, first.halationCarrier);
                ASSERT_EQ(next.records.size(), 1U);
                auto& buffer = next.records.begin()->second;
                EXPECT_EQ(CarrierAccounting::id(buffer), id);
                EXPECT_EQ(buffer.state(), DeviceReservationState::Committed);
                EXPECT_EQ(buffer.frameCompletion, FrameAllocationCompletion::Proven);
                ASSERT_TRUE(buffer.free_after_completion(failure));
            } else {
                EXPECT_EQ(carrier, nullptr);
                EXPECT_TRUE(next.records.empty());
            }
            EXPECT_EQ(CarrierAccounting::state(*ledger, id), DeviceReservationState::Released);
            ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
            EXPECT_EQ(ledger->snapshot().chargedBytes, 0U);
            EXPECT_EQ(probe.frees, (std::array<unsigned, 3>{1, 1, 0}));
        }
    }

    TEST_F(DirLayouts, CarrierFreeRetryKeepsOneCharge) {
        using namespace JuicerCuda;
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        const auto grain = test_grain_v2();
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Observation first;
        first.useNonIdentityGaussian = true;
        auto input = blurred_print(reference, first, FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir);
        input.film_grain = &grain;
        input.optics = halation_dir_input(backing).optics;
        input.optics.full_frame = input.spatial_dir.full_frame_extent;
        ASSERT_EQ(observe(input, first).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_NE(probe.resources, nullptr);
        auto& root = *probe.resources;
        const auto ledger = root.deviceLedger;
        ASSERT_EQ(root.retireQueue.size(), 1U);
        auto& entry = root.retireQueue.front();
        auto* const event = entry.completion.get();
        const auto id = CarrierAccounting::id(entry.deviceBuffer);
        probe.candidates[0] = first.halationCarrier;
        const auto before = ledger->snapshot();
        ResourceManager::SubmissionTransaction transaction;
        transaction.active = true;
        transaction.snapshot.deviceContextKey = root.ownerContextKey;
        transaction.contextEpoch = root.contextEpoch;
        FrameDeviceAllocations next;
        void* carrier = nullptr;
        HalationCarrierHandoff handoff{transaction, entry.halationCarrier, next, carrier};
        std::size_t reclaimed = 0;
        Failure failure;
        // With no spare capacity, pool growth is the next allocation after the frame node.
        std::vector<RetiredEvent> saved;
        saved.swap(root.completionEventPool);
        for (const auto offset : {0U, 1U}) {
            JuicerTest::fail_allocation_after(offset);
            const bool success = reap_scratch_queue(root, &handoff, reclaimed, failure);
            EXPECT_TRUE(JuicerTest::take_allocation_fault());
            EXPECT_FALSE(success);
            EXPECT_EQ(failure.status.category, FJ_STATUS_ALLOCATION_FAILURE);
            EXPECT_EQ(carrier, nullptr);
            EXPECT_TRUE(next.records.empty());
            ASSERT_EQ(root.retireQueue.size(), 1U);
            EXPECT_EQ(entry.completion.get(), event);
            EXPECT_EQ(ledger->snapshot().chargedBytes, before.chargedBytes);
        }
        saved.swap(root.completionEventPool);
        next.records.emplace(first.halationCarrier, TrackedDeviceBuffer{});
        EXPECT_FALSE(reap_scratch_queue(root, &handoff, reclaimed, failure));
        EXPECT_EQ(failure.status.category, FJ_STATUS_PREPARATION_FAILURE);
        EXPECT_EQ(next.records.size(), 1U);
        next.records.clear();
        ASSERT_EQ(root.retireQueue.size(), 1U);
        EXPECT_EQ(CarrierAccounting::state(*ledger, id), DeviceReservationState::Retiring);
        EXPECT_EQ(reclaimed, 0U);

        // A rejected recommit must leave the original ID retiring.
        entry.deviceBuffer.frameCompletion = FrameAllocationCompletion::Proven;
        EXPECT_FALSE(entry.deviceBuffer.recommit_after_completion(*ledger, {root.ownerContextKey, root.contextEpoch, entry.bytes + 1}, failure));
        entry.deviceBuffer.frameCompletion = FrameAllocationCompletion::Pending;
        EXPECT_EQ(failure.status.category, FJ_STATUS_INTERNAL_FAILURE);
        EXPECT_EQ(CarrierAccounting::state(*ledger, id), DeviceReservationState::Retiring);
        auto& calls = JuicerTest::calls;
        calls.deviceFreeFaultPointer = first.halationCarrier;
        calls.targetedDeviceFreeFault = cudaErrorInvalidValue;
        EXPECT_FALSE(reap_retired_allocations(root, reclaimed, failure));
        calls.deviceFreeFaultPointer = nullptr;
        EXPECT_EQ(std::exchange(calls.targetedDeviceFreeFault, cudaSuccess), cudaSuccess);
        ASSERT_EQ(root.retireQueue.size(), 1U);
        EXPECT_EQ(entry.halationCarrier.requestedWidth, 0);
        EXPECT_EQ(probe.frees[0], 0U);
        EXPECT_EQ(ledger->snapshot().chargedBytes, before.chargedBytes);
        Observation retry;
        retry.cLedgerReleasePending = true;
        JuicerTest::dirObservation = &retry;
        const bool released = reap_scratch_queue(root, &handoff, reclaimed, failure);
        JuicerTest::dirObservation = nullptr;
        EXPECT_FALSE(released);
        EXPECT_FALSE(retry.cLedgerReleasePending);
        EXPECT_EQ(probe.frees[0], 1U);
        EXPECT_EQ(reclaimed, 0U);
        EXPECT_EQ(ledger->snapshot().chargedBytes, before.chargedBytes);
        ASSERT_TRUE(reap_scratch_queue(root, &handoff, reclaimed, failure));
        EXPECT_EQ(reclaimed, first.halationCarrierBytes);
        EXPECT_EQ(carrier, nullptr);
        EXPECT_TRUE(next.records.empty());
        EXPECT_EQ(CarrierAccounting::state(*ledger, id), DeviceReservationState::Released);
        ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(probe.frees[0], 1U);
        EXPECT_EQ(ledger->snapshot().chargedBytes, 0U);
    }

    TEST_F(DirLayouts, TaggedCarrierKeepsOneOwner) {
        using namespace JuicerCuda;
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        const auto grain = test_grain_v2();
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Observation first;
        first.useNonIdentityGaussian = true;
        auto input = blurred_print(reference, first, FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir);
        input.film_grain = &grain;
        input.optics = halation_dir_input(backing).optics;
        input.optics.full_frame = input.spatial_dir.full_frame_extent;
        // The frame-use query must fail after the carrier is tagged but before submission commits.
        auto& calls = JuicerTest::calls;
        calls.queryUser = &probe;
        calls.deferQuery = [](cudaEvent_t event, void* user) noexcept {
            auto& observed = *static_cast<GaussianObservations*>(user);
            const auto* root = observed.resources;
            if (!root || observed.candidates[0] || !std::ranges::any_of(root->pendingFrameUseEvents, [event](const auto& use) {
                    return use.event.get() == event;
                })) {
                return false;
            }
            for (const auto& entry : root->retireQueue) {
                if (entry.halationCarrier.requestedWidth > 0) {
                    observed.candidates[0] = entry.deviceBuffer.get();
                    JuicerTest::calls.queryFaultEvent = event;
                    JuicerTest::calls.nextQuery = cudaErrorInvalidValue;
                    return false;
                }
            }
            return true;
        };
        const auto outcome = observe(input, first);
        calls.deferQuery = nullptr;
        calls.queryUser = nullptr;
        calls.queryFaultEvent = nullptr;
        EXPECT_EQ(std::exchange(calls.nextQuery, cudaSuccess), cudaSuccess);
        ASSERT_NE(first.halationCarrier, nullptr);
        ASSERT_EQ(probe.candidates[0], first.halationCarrier);
        EXPECT_EQ(outcome.status.native_code, cudaErrorInvalidValue) << diagnostic;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        const auto ledger = probe.resources->deviceLedger;
        EXPECT_TRUE(probe.resources->frameDeviceAllocations.empty());
        EXPECT_EQ(probe.frees[0] + probe.resources->retireQueue.size(), 1U);
        ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(probe.frees[0], 1U);
        EXPECT_EQ(ledger->snapshot().chargedBytes, 0U);
    }

    TEST_F(DirLayouts, TransferredCarrierSurvivesAbort) {
        using namespace JuicerCuda;
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        frame.session_seed = 0x984f2b76;
        const auto grain = test_grain_v2();
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Observation first;
        first.useNonIdentityGaussian = true;
        auto input = blurred_print(reference, first, FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir);
        input.film_grain = &grain;
        input.optics = halation_dir_input(backing).optics;
        input.optics.full_frame = input.spatial_dir.full_frame_extent;
        ASSERT_EQ(observe(input, first).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_NE(first.halationCarrier, nullptr);
        ASSERT_NE(probe.resources, nullptr);
        auto& root = *probe.resources;
        const auto ledger = root.deviceLedger;
        probe.candidates[0] = first.halationCarrier;
        Words baseline{};
        ASSERT_NO_FATAL_FAILURE(read_pixels(baseline));
        const auto retired = std::ranges::find_if(root.retireQueue, [&](const auto& entry) {
            return entry.deviceBuffer.get() == first.halationCarrier;
        });
        ASSERT_NE(retired, root.retireQueue.end());
        const auto extent = retired->halationCarrier;
        ASSERT_GT(extent.requestedWidth, 0);
        auto* const event = retired->completion.get();
        ResourceManager::SubmissionTransaction transaction;
        transaction.active = true;
        transaction.snapshot.deviceContextKey = root.ownerContextKey;
        transaction.contextEpoch = root.contextEpoch;
        FrameDeviceAllocations unused;
        void* pointer = nullptr;
        Failure failure;
        HalationCarrierHandoff handoff{transaction, extent, unused, pointer};
        std::size_t reclaimed = 0;
        ++transaction.contextEpoch;
        EXPECT_FALSE(reap_transition_allocations(root, reclaimed, failure, &handoff));
        --transaction.contextEpoch;
        const auto charge = ledger->snapshot();
        JuicerTest::calls.queryFaultEvent = event;
        JuicerTest::calls.nextQuery = cudaErrorInvalidValue;
        EXPECT_FALSE(reap_transition_allocations(root, reclaimed, failure, &handoff));
        EXPECT_EQ(reclaimed, 0U);
        EXPECT_EQ(pointer, nullptr);
        JuicerTest::calls.queryFaultEvent = nullptr;
        EXPECT_EQ(JuicerTest::calls.nextQuery, cudaSuccess);
        EXPECT_EQ(failure.status.native_code, cudaErrorInvalidValue);
        EXPECT_TRUE(unused.records.empty());
        EXPECT_EQ(ledger->snapshot().retiringBytes, charge.retiringBytes);
        EXPECT_EQ(ledger->snapshot().chargedBytes, charge.chargedBytes);

        cudaStream_t other = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking), cudaSuccess);
        const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> next(other, cudaStreamDestroy);
        frame.stream = reinterpret_cast<std::uintptr_t>(other);
        for (const bool cancel : {false, true}) {
            ASSERT_NO_FATAL_FAILURE(reset());
            Observation successor;
            successor.useNonIdentityGaussian = true;
            successor.boundary = first.boundary;
            if (!cancel) {
                // A simulated miss at the first poll isolates reuse after the wait.
                JuicerTest::calls.queryFaultEvent = event;
                JuicerTest::calls.nextQuery = cudaErrorNotReady;
            }
            unsigned queries = 0;
            const auto outcome = observe(input, successor, cancel ? FjAbortCallback{[](void* data) -> std::uint32_t {
                                                                                        return ++*static_cast<unsigned*>(data) == 3 ? FJ_ABORT_REQUESTED : FJ_ABORT_CONTINUE;
                                                                                    },
                                                                                    &queries}
                                                                  : FjAbortCallback{});
            JuicerTest::calls.queryFaultEvent = nullptr;
            EXPECT_EQ(JuicerTest::calls.nextQuery, cudaSuccess);
            ASSERT_EQ(outcome.status.category, cancel ? FJ_STATUS_CANCELLED : FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(cudaStreamSynchronize(other), cudaSuccess);
            EXPECT_EQ(successor.halationCarrier, nullptr);
            EXPECT_EQ(successor.finalScratch.filteredCorrectionC, first.halationCarrier);
            EXPECT_EQ(probe.frees[0], 0U);
            EXPECT_EQ(std::ranges::count_if(root.retireQueue, [&](const auto& entry) {
                          return entry.deviceBuffer.get() == first.halationCarrier && entry.deviceBuffer.state() == DeviceReservationState::Retiring &&
                                 entry.completionRecorded && entry.halationCarrier.requestedWidth == (cancel ? 0 : extent.requestedWidth);
                      }),
                      1);
            if (!cancel) {
                Words repeated{};
                ASSERT_NO_FATAL_FAILURE(read_pixels(repeated));
                EXPECT_EQ(repeated, baseline);
            }
        }
        ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(probe.frees[0], 1U);
        EXPECT_EQ(ledger->snapshot().chargedBytes, 0U);
    }

    TEST_F(DirLayouts, CarrierHeldThroughSuccessorWait) {
        using namespace JuicerCuda;
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        frame.session_seed = 0x984f2b76;
        const auto grain = test_grain_v2();
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        cudaStream_t nextStream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&nextStream, cudaStreamNonBlocking), cudaSuccess);
        const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> next(nextStream, cudaStreamDestroy);

        for (const bool cancel : {false, true}) {
            SCOPED_TRACE(cancel);
            ASSERT_NO_FATAL_FAILURE(new_owner());
            probe = {};
            StreamWork hold;
            hold.stream = stream;
            Observation observation;
            observation.guardHalationCarrier = true;
            observation.useNonIdentityGaussian = true;
            observation.scannerLaunchUser = &hold;
            observation.beforeScannerLaunch = [](void* user) {
                auto& work = *static_cast<StreamWork*>(user);
                work.queued = cudaLaunchHostFunc(work.stream, StreamWork::finish, &work) == cudaSuccess;
            };
            auto input = blurred_print(reference, observation, FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir);
            input.film_grain = &grain;
            input.optics = halation_dir_input(backing).optics;
            input.optics.full_frame = input.spatial_dir.full_frame_extent;
            hold.cancel = cancel;
            const auto outcome = observe(input, observation, {[](void* user) -> std::uint32_t {
                                                                  auto& work = *static_cast<StreamWork*>(user);
                                                                  return ++work.queries == 3 && work.cancel ? FJ_ABORT_REQUESTED : FJ_ABORT_CONTINUE;
                                                              },
                                                              &hold});
            ASSERT_EQ(outcome.status.category, cancel ? FJ_STATUS_CANCELLED : FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(observation.finalScratch.filteredStorage, ResourceManager::DirFilteredStorage::HalationCarrier);
            ASSERT_TRUE(hold.queued);
            ASSERT_TRUE(hold.wait_until_entered());
            ASSERT_NE(probe.resources, nullptr);
            auto& root = *probe.resources;
            const auto ledger = root.deviceLedger;
            const auto key = root.ownerContextKey;
            const auto epoch = root.contextEpoch;
            const auto& scratch = observation.finalScratch;
            ASSERT_NE(scratch.filterTempC, nullptr);
            EXPECT_EQ(scratch.filterTempC, observation.glareBlur);
            probe.candidates = {scratch.filteredCorrectionC, scratch.filteredCorrectionM, scratch.filteredCorrectionY};
            EXPECT_EQ(probe.candidates[0], observation.halationCarrier);
            EXPECT_FALSE(root.spatialDirScratch.has_owned_filtered_plane());
            const auto checkCarrier = [&] {
                const auto retired = std::ranges::find_if(root.retireQueue, [&](const auto& entry) {
                    return entry.deviceBuffer.get() == observation.halationCarrier;
                });
                ASSERT_NE(retired, root.retireQueue.end());
                EXPECT_EQ(retired->bytes, observation.halationCarrierBytes);
                EXPECT_EQ(cudaEventQuery(retired->completion.get()), cudaErrorNotReady);
                EXPECT_GE(ledger->snapshot().retiringBytes, observation.halationCarrierBytes);
                EXPECT_EQ(probe.frees, (std::array<unsigned, 3>{0, 0, 0}));
            };
            ASSERT_NO_FATAL_FAILURE(checkCarrier());
            Failure failure;
            ResourceManager::SubmissionTransaction transaction;
            transaction.active = true;
            transaction.snapshot.deviceContextKey = key;
            transaction.contextEpoch = epoch;
            FrameDeviceAllocations nextFrame;
            void* carrier = nullptr;
            const ResourceManager::ScratchRequestExtent extent{reference.at("width").get<int>(), reference.at("height").get<int>()};
            HalationCarrierHandoff handoff{transaction, extent, nextFrame, carrier};
            std::size_t reclaimed = 0;
            ASSERT_TRUE(reap_transition_allocations(root, reclaimed, failure, &handoff)) << failure.diagnostic;
            EXPECT_EQ(carrier, nullptr);
            EXPECT_TRUE(nextFrame.records.empty());
            ASSERT_NO_FATAL_FAILURE(checkCarrier());
            constexpr std::uint64_t nextLease = 91;
            ASSERT_EQ(cudaStreamQuery(next.get()), cudaSuccess);
            ASSERT_TRUE(acquire_retained_frame_scratch_lease(root, nextLease, next.get(), failure)) << failure.diagnostic;
            ASSERT_EQ(cudaStreamQuery(next.get()), cudaErrorNotReady);
            EXPECT_FALSE(hold.finished.load());
            ASSERT_NO_FATAL_FAILURE(checkCarrier());
            ASSERT_EQ(cudaMemsetAsync(scratch.filterTempC, 0x5a, sizeof(float), next.get()), cudaSuccess);
            ASSERT_TRUE(record_frame_use_event(root, next.get(), "DIR carrier successor", failure).succeeded());
            ASSERT_TRUE(release_retained_frame_scratch_lease(root, nextLease, failure));

            hold.release();
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(next.get()), cudaSuccess);
            EXPECT_FALSE(hold.timedOut.load());
            std::uint32_t successor = 0;
            ASSERT_EQ(cudaMemcpy(&successor, scratch.filterTempC, sizeof(successor), cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_EQ(successor, 0x5a5a5a5aU);
            std::uint32_t guard = 0;
            ASSERT_EQ(cudaMemcpy(&guard, static_cast<std::byte*>(observation.halationCarrier) + observation.halationCarrierBytes, sizeof(guard), cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_EQ(guard, 0x7b7b7b7bU);
            // Neither a different extent nor an aborted producer can donate.
            if (!cancel) {
                ++handoff.extent.requestedWidth;
            }
            ASSERT_TRUE(reap_transition_allocations(root, reclaimed, failure, &handoff)) << failure.diagnostic;
            EXPECT_GE(reclaimed, observation.halationCarrierBytes);
            EXPECT_EQ(carrier, nullptr);
            EXPECT_TRUE(nextFrame.records.empty());
            EXPECT_EQ(probe.frees[0], 1U);
            ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
            EXPECT_EQ(probe.frees, (std::array<unsigned, 3>{1, 0, 0}));
            EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
            EXPECT_EQ(ledger->snapshot().chargedBytes, 0U);
        }
    }

    TEST_F(DirLayouts, CarrierLogMissRollback) {
        using namespace JuicerCuda;
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        frame.session_seed = 0x984f2b76;
        const auto grain = test_grain_v2();
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        const auto planeBytes = reference.at("width").get<std::size_t>() * reference.at("height").get<std::size_t>() * sizeof(float);
        Words baseline{};
        for (int attempt = 0; attempt < 3; ++attempt) {
            SCOPED_TRACE(attempt);
            ASSERT_NO_FATAL_FAILURE(new_owner());
            ASSERT_NO_FATAL_FAILURE(reset());
            probe = {};

            Observation primer;
            primer.useNonIdentityGaussian = true;
            auto input = blurred_print(reference, primer, FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir);
            input.film_grain = &grain;
            input.optics = halation_dir_input(backing).optics;
            input.optics.full_frame = input.spatial_dir.full_frame_extent;
            ASSERT_EQ(observe(input, primer).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_NO_FATAL_FAILURE(reset());
            ASSERT_NE(probe.resources, nullptr);
            auto& root = *probe.resources;
            ASSERT_FALSE(root.spatialDirScratch.has_owned_filtered_plane());

            // Reusing the primer's carrier would bypass the allocation hook that blocks the producer.
            std::size_t reaped = 0;
            Failure retirement;
            ASSERT_TRUE(reap_retired_allocations(root, reaped, retirement)) << retirement.diagnostic;

            std::vector<std::unique_ptr<float, decltype(&cudaFree)>> sparePlanes;
            // Dedicated filtered C/M/Y, raw C, temp M/C and cached log B/G
            // may all be acquired before the R-log fault is injected.
            constexpr std::size_t maxPlanesBeforeFault = 8;
            sparePlanes.reserve(maxPlanesBeforeFault);
            for (std::size_t i = 0; i < maxPlanesBeforeFault; ++i) {
                float* plane = nullptr;
                ASSERT_EQ(cudaMalloc(&plane, planeBytes), cudaSuccess);
                sparePlanes.emplace_back(plane, cudaFree);
            }
            cudaEvent_t event = nullptr;
            ASSERT_EQ(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), cudaSuccess);
            const std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)> halationComplete(event, cudaEventDestroy);

            Observation observation;
            observation.dedicatedGlareBlur = attempt == 0;
            observation.useNonIdentityGaussian = true;
            observation.boundary = primer.boundary;
            observation.unavailablePlane = "spatial DIR logRawR";
            observation.rollbackFreeFault = attempt == 2 ? cudaErrorMemoryAllocation : cudaSuccess;

            struct PendingHalation {
                StreamWork work;
                Observation& observation;
                GaussianObservations& probe;
                Resources& root;
                cudaEvent_t completion;
                JuicerTest::DirRollbackHold rollback;
                bool sawLogMiss = false;
                bool enteredRollback = false;

                void check_pending_raw_pair() const {
                    EXPECT_EQ(cudaEventQuery(completion), cudaErrorNotReady);
                    EXPECT_EQ(cudaStreamQuery(work.stream), cudaErrorNotReady);
                    EXPECT_FALSE(work.finished.load());
                    EXPECT_FALSE(work.timedOut.load());
                    check_raw_pair_ownership();
                }

                void check_raw_pair_ownership() const {
                    EXPECT_EQ(root.spatialDirScratch.rawCorrectionY, probe.candidates[0]);
                    EXPECT_EQ(root.spatialDirScratch.rawCorrectionM, probe.candidates[1]);
                    EXPECT_EQ(probe.frees, (std::array<unsigned, 3>{0, 0, 0}));
                    const std::lock_guard lock(root.deviceAllocationRecordsMutex);
                    for (void* plane : std::span(probe.candidates).first<2>()) {
                        const auto record = root.deviceAllocationRecords.find(plane);
                        ASSERT_NE(record, root.deviceAllocationRecords.end());
                        EXPECT_EQ(record->second.get(), plane);
                        EXPECT_EQ(record->second.state(), DeviceReservationState::Committed);
                        EXPECT_EQ(record->second.bytes(), rollback.planeBytes);
                    }
                }
            } pending{{}, observation, probe, root, halationComplete.get(), {sparePlanes, planeBytes}};
            pending.work.stream = stream;
            observation.pendingHalation = &pending;
            observation.onHalationCarrierAllocation = [](void* user) {
                auto& pending = *static_cast<PendingHalation*>(user);
                auto& scratch = pending.root.spatialDirScratch;
                ASSERT_NE(scratch.rawCorrectionY, nullptr);
                ASSERT_NE(scratch.rawCorrectionM, nullptr);
                pending.probe.candidates = {scratch.rawCorrectionY, scratch.rawCorrectionM, nullptr};
                // Keep the pair leased by halation and force the candidate to
                // acquire its other planes from the preallocated test backing.
                for (auto** plane : {&scratch.rawCorrectionC, &scratch.filterTempM, &scratch.filterTempC, &scratch.logRawB, &scratch.logRawG, &scratch.logRawR}) {
                    ASSERT_NE(*plane, nullptr);
                    Failure failure;
                    ASSERT_TRUE(free_owned_device(pending.root, *plane, failure)) << failure.diagnostic;
                    *plane = nullptr;
                }
                auto& work = pending.work;
                work.queued = cudaLaunchHostFunc(work.stream, StreamWork::finish, &work) == cudaSuccess;
                ASSERT_TRUE(work.queued);
                pending.observation.dirRollbackHold = &pending.rollback;
            };
            pending.rollback.beforeFirstFree = [](void* user) {
                auto& pending = *static_cast<PendingHalation*>(user);
                EXPECT_TRUE(pending.sawLogMiss);
                pending.check_pending_raw_pair();
                pending.enteredRollback = true;
                // Legacy cudaFree may synchronize the producer. Keep the
                // halation consumer held through rollback entry.
                pending.work.release();
            };
            observation.onDirCapacityMiss = [](void* user) {
                auto& pending = *static_cast<PendingHalation*>(user);
                if (!pending.sawLogMiss) {
                    ASSERT_TRUE(pending.work.wait_until_entered());
                    // This event follows all halation kernels on the held stream.
                    ASSERT_EQ(cudaEventRecord(pending.completion, pending.work.stream), cudaSuccess);
                    ASSERT_NO_FATAL_FAILURE(pending.check_pending_raw_pair());
                    pending.sawLogMiss = true;
                }
            };
            const auto result = observe(input, observation);
            pending.work.release();
            EXPECT_TRUE(pending.work.queued);
            EXPECT_TRUE(pending.sawLogMiss);
            EXPECT_TRUE(pending.enteredRollback);
            EXPECT_FALSE(pending.work.timedOut.load());
            EXPECT_EQ(observation.halationFilterAllocations, 0U);
            EXPECT_GE(observation.failedAllocations, 1U);
            ASSERT_NE(observation.halationCarrier, nullptr);
            ASSERT_NE(probe.resources, nullptr);
            ASSERT_NO_FATAL_FAILURE(pending.check_raw_pair_ownership());
            const auto ledger = root.deviceLedger;
            const auto key = root.ownerContextKey;
            const auto epoch = root.contextEpoch;
            if (attempt == 2) {
                EXPECT_EQ(result.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
                EXPECT_EQ(result.status.native_code, cudaErrorMemoryAllocation);
                EXPECT_EQ(observation.failedAllocations, 1U);
                EXPECT_EQ(observation.builds, 0U);
                EXPECT_EQ(observation.scannerViews, 0U);
                EXPECT_EQ(observation.reclaimsAfterFault, 0U);
                EXPECT_FALSE(root.spatialDirScratch.has_owned_filtered_plane());
            } else {
                ASSERT_EQ(result.status.category, FJ_STATUS_SUCCESS) << diagnostic;
                check_dir_layout(observation, Spektrafilm::DirScratchTier::Tier2, 3, 3, 2);
                EXPECT_EQ(observation.finalScratch.filteredStorage, ResourceManager::DirFilteredStorage::Dedicated);
                EXPECT_EQ(observation.buildScratch.rawCorrectionY, probe.candidates[0]);
                EXPECT_EQ(observation.buildScratch.rawCorrectionM, probe.candidates[1]);
                EXPECT_EQ(observation.cachedLogDevelops, 0U);
                EXPECT_EQ(observation.cameraDevelops, 1U);
                EXPECT_EQ(observation.glareBlur, root.scannerScratch.blurred);
                Words outputWords{};
                ASSERT_NO_FATAL_FAILURE(read_pixels(outputWords));
                if (attempt == 0) {
                    baseline = outputWords;
                } else {
                    EXPECT_EQ(outputWords, baseline);
                }
            }
            ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
            EXPECT_EQ(cudaEventQuery(halationComplete.get()), cudaSuccess);
            EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
            EXPECT_EQ(ledger->snapshot().chargedBytes, 0U);
        }
    }

    TEST_F(DirLayouts, OpticsRetirementFailureNoSpare) {
        check_optics_retirement_capacity_failure(false);
    }

    TEST_F(DirLayouts, OpticsRetirementFailureWithSpare) {
        check_optics_retirement_capacity_failure(true);
    }

    TEST_F(DirLayouts, BlurGrowthFailureFencesOldStorage) {
        using namespace JuicerCuda;
        const auto& full = fixture.at("cases").at(0);
        const auto& small = fixture.at("cases").at(1);
        const int fullWidth = full.at("width").get<int>();
        const int fullHeight = full.at("height").get<int>();
        const auto fullElements = static_cast<std::size_t>(fullWidth) * fullHeight;
        const auto smallElements = small.at("width").get<std::size_t>() * small.at("height").get<std::size_t>();
        ASSERT_GT(fullElements, smallElements);
        const auto grain = test_grain_v2();
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        ASSERT_NO_FATAL_FAILURE(set_frame(full));
        Observation primer;
        auto prime = blurred_print(full, primer);
        prime.film_grain = &grain;
        ASSERT_EQ(observe(prime, primer).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_NE(probe.resources, nullptr);
        auto& root = *probe.resources;
        ASSERT_EQ(root.scannerScratch.capacityElements, fullElements);
        ASSERT_EQ(root.scannerScratch.blurred, nullptr);

        constexpr std::size_t guardWords = 8;
        constexpr unsigned char guardByte = 0x5a;
        float* replacement = nullptr;
        ASSERT_EQ(cudaMalloc(&replacement, (fullElements + guardWords) * sizeof(float)), cudaSuccess);
        auto* const fullPointer = replacement;
        std::unique_ptr<float, decltype(&cudaFree)> backing(replacement, cudaFree);
        ASSERT_EQ(cudaMemset(fullPointer + fullElements, guardByte, guardWords * sizeof(float)), cudaSuccess);
        float* refusedPlane = nullptr;
        float* strandedPlane = nullptr;
        ASSERT_EQ(cudaMalloc(&refusedPlane, fullElements * sizeof(float)), cudaSuccess);
        std::unique_ptr<float, decltype(&cudaFree)> refusedBacking(refusedPlane, cudaFree);
        ASSERT_EQ(cudaMalloc(&strandedPlane, fullElements * sizeof(float)), cudaSuccess);
        std::unique_ptr<float, decltype(&cudaFree)> strandedBacking(strandedPlane, cudaFree);
        ASSERT_EQ(cudaMemset(strandedPlane, guardByte, fullElements * sizeof(float)), cudaSuccess);
        ASSERT_NO_FATAL_FAILURE(set_frame(small));
        Observation producer;
        producer.dedicatedGlareBlur = true;
        ASSERT_EQ(observe(blurred_print(small, producer), producer).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(probe.resources, &root);
        ASSERT_NE(producer.glareBlur, nullptr);
        auto* const smallPointer = root.scannerScratch.blurred;
        ASSERT_EQ(smallPointer, producer.glareBlur);
        ASSERT_EQ(root.scannerScratch.blurredCapacityElements, smallElements);
        ASSERT_EQ(root.scannerScratch.capacityElements, fullElements);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        Failure error;
        std::size_t reclaimed = 0;
        ASSERT_TRUE(reap_retired_allocations(root, reclaimed, error)) << error.diagnostic;

        cudaStream_t nextStream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&nextStream, cudaStreamNonBlocking), cudaSuccess);
        const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> next(nextStream, cudaStreamDestroy);
        constexpr std::uint64_t refusalLease = 90;
        probe.candidates[0] = smallPointer;
        probe.candidates[1] = fullPointer;
        const auto ledger = root.deviceLedger;
        const auto contextKey = root.ownerContextKey;
        const auto epoch = root.contextEpoch;
        const auto before = ledger->snapshot();
        const auto records = ledger->record_count_for_context(contextKey, epoch);

        ASSERT_TRUE(acquire_retained_frame_scratch_lease(root, refusalLease, next.get(), error)) << error.diagnostic;
        ResourceManager::ScratchRequestDescriptor growth;
        growth.requestedWidth = fullWidth;
        growth.requestedHeight = fullHeight;
        growth.needOptics = true;
        growth.needBlurred = true;
        growth.aliasScannerRgbFromSpatialDirFiltered = true;
        bool canRetry = false;
        Observation attempt;
        attempt.rejectBlurAllocation = true;
        auto* const previous = std::exchange(JuicerTest::dirObservation, &attempt);
        const bool allocated = ensure_optics_scratch(root, growth, refusalLease, next.get(), canRetry, error);
        JuicerTest::dirObservation = previous;
        const auto refusal = error.status;
        EXPECT_FALSE(allocated);
        EXPECT_FALSE(attempt.rejectBlurAllocation);
        EXPECT_TRUE(canRetry);
        EXPECT_EQ(refusal.category, FJ_STATUS_ALLOCATION_FAILURE) << error.diagnostic;
        EXPECT_EQ(refusal.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(refusal.native_code, cudaErrorMemoryAllocation);
        EXPECT_EQ(root.scannerScratch.blurred, producer.glareBlur);
        EXPECT_EQ(root.scannerScratch.blurredCapacityElements, smallElements);
        const auto afterFailure = ledger->snapshot();
        EXPECT_EQ(afterFailure.reservedBytes, before.reservedBytes);
        EXPECT_EQ(afterFailure.committedBytes, before.committedBytes);
        EXPECT_EQ(afterFailure.retiringBytes, before.retiringBytes);
        EXPECT_EQ(ledger->record_count_for_context(contextKey, epoch), records);
        EXPECT_EQ(probe.frees[0], 0U);

        for (auto* const pending : {&refusedBacking, &strandedBacking}) {
            const bool failFree = pending == &strandedBacking;
            auto* const pointer = pending->get();
            SCOPED_TRACE(failFree);
            probe.candidates[2] = pointer;
            attempt = {};
            attempt.rejectBlurRetirement = true;
            attempt.pendingBlurBacking = pending;
            attempt.trackedAllocation.label = "scannerScratch.blurred";
            attempt.trackedAllocation.user = &root;
            attempt.trackedAllocation.acquired = [](void* owner) {
                auto& resources = *static_cast<Resources*>(owner);
                EXPECT_TRUE(std::async(std::launch::async, [&] {
                                const std::unique_lock lock(resources.m, std::try_to_lock);
                                return lock.owns_lock();
                            }).get())
                    << "growth allocation kept the resource mutex";
            };
            if (failFree) {
                attempt.trackedAllocation.freeFault = cudaErrorInvalidValue;
            }
            canRetry = true;
            JuicerTest::dirObservation = &attempt;
            const bool grew = ensure_optics_scratch(root, growth, refusalLease, next.get(), canRetry, error);
            JuicerTest::dirObservation = previous;
            EXPECT_FALSE(grew);
            EXPECT_FALSE(canRetry);
            EXPECT_FALSE(attempt.rejectBlurRetirement);
            EXPECT_EQ(attempt.retirementRejections, 1U);
            EXPECT_EQ(attempt.trackedAllocation.pointer, pointer);
            EXPECT_EQ(error.status.category, FJ_STATUS_ALLOCATION_FAILURE) << error.diagnostic;
            EXPECT_EQ(error.status.api, FJ_API_NONE);
            EXPECT_EQ(error.status.native_code, 0);
            EXPECT_EQ(JuicerTest::calls.targetedDeviceFreeFault, cudaSuccess);
            EXPECT_EQ(root.scannerScratch.blurred, smallPointer);
            EXPECT_EQ(root.scannerScratch.blurredCapacityElements, smallElements);
            EXPECT_EQ(probe.frees[0], 0U);
            EXPECT_EQ(probe.frees[2], failFree ? 0U : 1U);
            EXPECT_EQ(root.deviceAllocationRecords.contains(pointer), failFree);
            const auto charge = ledger->snapshot();
            EXPECT_EQ(charge.reservedBytes, before.reservedBytes);
            EXPECT_EQ(charge.committedBytes, before.committedBytes);
            EXPECT_EQ(charge.retiringBytes, before.retiringBytes + (failFree ? fullElements * sizeof(float) : 0));
            EXPECT_EQ(ledger->record_count_for_context(contextKey, epoch), records + (failFree ? 1U : 0U));
            // Count the next generation independently even if the driver reissues an address.
            if (!failFree) {
                probe.frees[2] = 0;
            }
        }
        ASSERT_TRUE(release_retained_frame_scratch_lease(root, refusalLease, error)) << error.diagnostic;

        // The refusal cases use a real cudaFree. Hold the producer only for the cross-stream success case.
        constexpr std::uint64_t producingLease = 91;
        constexpr std::uint64_t growthLease = 92;
        StreamWork work;
        work.stream = stream;
        ASSERT_TRUE(acquire_retained_frame_scratch_lease(root, producingLease, stream, error)) << error.diagnostic;
        ASSERT_EQ(cudaLaunchHostFunc(stream, StreamWork::finish, &work), cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(smallPointer, 0, smallElements * sizeof(float), stream), cudaSuccess);
        ASSERT_TRUE(record_frame_use_event(root, stream, "dedicated blur producer", error).succeeded()) << error.diagnostic;
        ASSERT_TRUE(release_retained_frame_scratch_lease(root, producingLease, error)) << error.diagnostic;
        ASSERT_TRUE(work.wait_until_entered());
        ASSERT_FALSE(root.pendingFrameUseEvents.empty());
        ASSERT_EQ(cudaEventQuery(root.pendingFrameUseEvents.back().event.get()), cudaErrorNotReady);
        ASSERT_TRUE(acquire_retained_frame_scratch_lease(root, growthLease, next.get(), error)) << error.diagnostic;

        // Bypass cudaMalloc's synchronization to exercise retirement while the
        // producer is still pending. The replacement is real device memory.
        attempt = {};
        attempt.pendingBlurBacking = &backing;
        JuicerTest::dirObservation = &attempt;
        const bool grew = ensure_optics_scratch(root, growth, growthLease, next.get(), canRetry, error);
        JuicerTest::dirObservation = previous;
        ASSERT_TRUE(grew) << error.diagnostic;
        ASSERT_EQ(root.scannerScratch.blurred, fullPointer);
        ASSERT_EQ(root.scannerScratch.blurredCapacityElements, fullElements);
        ASSERT_EQ(root.deviceAllocationRecords.at(fullPointer).bytes(), fullElements * sizeof(float));
        const auto old = std::ranges::find_if(root.retireQueue, [&](const auto& entry) {
            return entry.deviceBuffer.get() == producer.glareBlur;
        });
        ASSERT_NE(old, root.retireQueue.end());
        EXPECT_EQ(old->deviceBuffer.bytes(), smallElements * sizeof(float));
        EXPECT_EQ(old->bytes, smallElements * sizeof(float));
        EXPECT_EQ(cudaEventQuery(old->completion.get()), cudaErrorNotReady);
        EXPECT_GE(ledger->snapshot().retiringBytes, smallElements * sizeof(float));
        EXPECT_EQ(probe.frees[0], 0U);
        ASSERT_EQ(cudaMemsetAsync(fullPointer, 0, fullElements * sizeof(float), next.get()), cudaSuccess);
        EXPECT_EQ(cudaStreamQuery(next.get()), cudaErrorNotReady);
        ASSERT_TRUE(record_frame_use_event(root, next.get(), "dedicated blur growth", error).succeeded()) << error.diagnostic;
        ASSERT_TRUE(release_retained_frame_scratch_lease(root, growthLease, error)) << error.diagnostic;
        work.release();
        ASSERT_EQ(cudaStreamSynchronize(next.get()), cudaSuccess);
        std::vector<unsigned char> untouched(fullElements * sizeof(float));
        ASSERT_EQ(cudaMemcpy(untouched.data(), strandedPlane, untouched.size(), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_TRUE(std::ranges::all_of(untouched, [](auto byte) {
            return byte == guardByte;
        }));
        EXPECT_TRUE(work.finished.load());
        EXPECT_FALSE(work.timedOut.load());
        ASSERT_TRUE(reap_retired_allocations(root, reclaimed, error)) << error.diagnostic;
        EXPECT_EQ(probe.frees[0], 1U);
        // The address can be reissued to an unrelated plane once this generation is free.
        probe.candidates[0] = nullptr;

        ASSERT_NO_FATAL_FAILURE(set_frame(full));
        Observation grown;
        ASSERT_EQ(observe(blurred_print(full, grown), grown).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(grown.glareBlur, fullPointer);
        Words pixels{};
        ASSERT_NO_FATAL_FAILURE(read_pixels(pixels));
        std::array<unsigned char, guardWords * sizeof(float)> guard{};
        ASSERT_EQ(cudaMemcpy(guard.data(), fullPointer + fullElements, guard.size(), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_TRUE(std::ranges::all_of(guard, [](auto byte) {
            return byte == guardByte;
        }));

        ASSERT_NO_FATAL_FAILURE(set_frame(small));
        Observation reuse;
        reuse.dedicatedGlareBlur = true;
        ASSERT_EQ(observe(blurred_print(small, reuse), reuse).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(probe.resources, &root);
        EXPECT_EQ(reuse.glareBlur, fullPointer);
        EXPECT_EQ(root.scannerScratch.blurredCapacityElements, fullElements);
        ASSERT_NO_FATAL_FAILURE(read_pixels(pixels));
        ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(probe.frees[0], 1U);
        EXPECT_EQ(probe.frees[1], 1U);
        EXPECT_EQ(probe.frees[2], 1U);
        EXPECT_EQ(ledger->record_count_for_context(contextKey, epoch), 0U);
        const auto settled = ledger->snapshot();
        EXPECT_EQ(settled.reservedBytes + settled.committedBytes + settled.retiringBytes, 0U);
        std::printf("Dedicated blur growth: CUDA status %d, refusal charges %llu/%llu/%llu bytes, %llu records, %zu -> %zu bytes, %zu guard bytes\n",
                    refusal.native_code,
                    static_cast<unsigned long long>(afterFailure.reservedBytes),
                    static_cast<unsigned long long>(afterFailure.committedBytes),
                    static_cast<unsigned long long>(afterFailure.retiringBytes),
                    static_cast<unsigned long long>(records),
                    smallElements * sizeof(float),
                    fullElements * sizeof(float),
                    guard.size());
    }

#if JUICER_DIAGNOSTICS_COMPILED
    TEST_F(DirLayouts, LegacyTraceKeepsRenderStatus) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        Observation ordinary;
        auto input = blurred_print(reference, ordinary);
        input.scanner_post = {};
        enable_legacy_grain(input);
        ASSERT_EQ(observe(input, ordinary).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        Words expected{};
        ASSERT_NO_FATAL_FAILURE(read_pixels(expected));

        constexpr std::string_view bindingEvent = "event=legacy_bindings ";
        Observation traced;
        ASSERT_NO_FATAL_FAILURE(reset());
        JuicerTest::throwingLegacyEvent = bindingEvent;
        const auto success = observe(input, traced).status;
        EXPECT_TRUE(std::exchange(JuicerTest::throwingLegacyEvent, {}).empty());
        ASSERT_EQ(success.category, FJ_STATUS_SUCCESS) << diagnostic;
        Words actual{};
        ASSERT_NO_FATAL_FAILURE(read_pixels(actual));
        EXPECT_EQ(actual, expected);

        FjStatus failed{};
        for (const auto event : {std::string_view{}, bindingEvent}) {
            SCOPED_TRACE(event);
            ASSERT_NO_FATAL_FAILURE(reset());
            Observation rejected;
            JuicerTest::throwingLegacyEvent = event;
            JuicerTest::calls.scannerLaunchFault = cudaErrorInvalidValue;
            const auto outcome = observe(input, rejected).status;
            EXPECT_TRUE(std::exchange(JuicerTest::throwingLegacyEvent, {}).empty());
            EXPECT_EQ(std::exchange(JuicerTest::calls.scannerLaunchFault, cudaSuccess), cudaSuccess);
            ASSERT_EQ(outcome.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
            if (event.empty()) {
                failed = outcome;
            } else {
                EXPECT_EQ(outcome.category, failed.category);
                EXPECT_EQ(outcome.api, failed.api);
                EXPECT_EQ(outcome.native_code, failed.native_code);
            }
        }
    }
#endif

    TEST_F(DirLayouts, UndersizedBlurStopsWork) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Observation primer;
        ASSERT_EQ(observe(blurred_print(reference, primer), primer).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_NE(probe.resources, nullptr);
        auto& root = *probe.resources;
        for (const bool legacy : {false, true}) {
            SCOPED_TRACE(legacy);
            ASSERT_NO_FATAL_FAILURE(reset());
            Observation rejected;
            rejected.undersizeBlur = &root;
            auto input = blurred_print(reference, rejected);
            if (legacy) {
                input.scanner_post = {};
                enable_legacy_grain(input);
            }
            auto* const plane = root.scannerScratch.blurred;
            const auto capacity = root.scannerScratch.blurredCapacityElements;
            ASSERT_NE(plane, nullptr);
            ASSERT_GT(capacity, 0U);
            constexpr unsigned char sentinel = 0x5a;
            ASSERT_EQ(cudaMemset(plane, sentinel, capacity * sizeof(float)), cudaSuccess);
            const auto result = observe(input, rejected);
            const auto undersized = std::exchange(root.scannerScratch.blurredCapacityElements, capacity);
            EXPECT_EQ(undersized, capacity - 1);
            EXPECT_EQ(result.status.category, FJ_STATUS_PREPARATION_FAILURE) << diagnostic;
            ASSERT_EQ(root.scannerScratch.blurred, plane);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            Words words{};
            ASSERT_EQ(cudaMemcpy(words.data(), output, sizeof(words), cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_TRUE(std::ranges::all_of(words, [](auto word) {
                return word == std::bit_cast<std::uint32_t>(kCanary);
            }));
            std::vector<unsigned char> contents(capacity * sizeof(float));
            ASSERT_EQ(cudaMemcpy(contents.data(), plane, contents.size(), cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_TRUE(std::ranges::all_of(contents, [](auto byte) {
                return byte == sentinel;
            }));
            Observation recovered;
            ASSERT_EQ(observe(input, recovered).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        }
        const auto ledger = root.deviceLedger;
        const auto key = root.ownerContextKey;
        const auto epoch = root.contextEpoch;
        probe.candidates[0] = root.scannerScratch.blurred;
        ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(probe.frees[0], 1U);
        EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
        const auto settled = ledger->snapshot();
        EXPECT_EQ(settled.reservedBytes + settled.committedBytes + settled.retiringBytes, 0U);
    }

    TEST_F(DirLayouts, GlareAbortFencesPlaneC) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        const auto grain = test_grain_v2();
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Observation observation;
        auto input = blurred_print(reference, observation);
        input.film_grain = &grain;
        StreamWork work;
        work.stream = stream;
        work.cancel = true;
        ASSERT_EQ(observe(input, observation, {StreamWork::after_scan, &work}).status.category, FJ_STATUS_CANCELLED) << diagnostic;
        ASSERT_TRUE(work.wait_until_entered());
        ASSERT_NE(probe.resources, nullptr);
        auto& root = *probe.resources;
        ASSERT_NE(observation.tempC, nullptr);
        EXPECT_EQ(observation.glareBlur, observation.tempC);
        EXPECT_EQ(root.retainedScratchLeaseGeneration, 0U);
        ASSERT_FALSE(root.pendingFrameUseEvents.empty());
        EXPECT_EQ(cudaEventQuery(root.pendingFrameUseEvents.back().event.get()), cudaErrorNotReady);
        const auto ledger = root.deviceLedger;
        const auto key = root.ownerContextKey;
        const auto epoch = root.contextEpoch;

        cudaStream_t nextStream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&nextStream, cudaStreamNonBlocking), cudaSuccess);
        const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> next(nextStream, cudaStreamDestroy);
        JuicerCuda::Failure failure;
        constexpr std::uint64_t nextLease = 91;
        ASSERT_TRUE(JuicerCuda::acquire_retained_frame_scratch_lease(root, nextLease, next.get(), failure)) << failure.diagnostic;
        ASSERT_EQ(cudaMemsetAsync(observation.tempC, 0, sizeof(float), next.get()), cudaSuccess);
        EXPECT_EQ(cudaStreamQuery(next.get()), cudaErrorNotReady);
        EXPECT_FALSE(work.finished.load());
        ASSERT_TRUE(JuicerCuda::record_frame_use_event(root, next.get(), "glare successor", failure).succeeded());
        ASSERT_TRUE(JuicerCuda::release_retained_frame_scratch_lease(root, nextLease, failure));

        work.release();
        ASSERT_EQ(cudaStreamSynchronize(next.get()), cudaSuccess);
        JuicerTest::dirObservation = &observation;
        const auto drained = fj_cuda_shutdown(owner, nullptr);
        JuicerTest::dirObservation = nullptr;
        EXPECT_EQ(drained.category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(observation.cFrees, 1U);
        EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
    }

    TEST_F(DirLayouts, GlareFallbackMatchesDedicated) {
        using Tier = Spektrafilm::DirScratchTier;
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        frame.session_seed = 0x984f2b76;
        const auto grain = test_grain_v2();
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        enum class Glare : std::uint8_t {
            Blurred,
            Unblurred,
            LegacyGrain
        };
        struct Case {
            std::string_view name;
            Tier tier;
            int raw;
            int temp;
            int cache;
            std::string_view unavailablePlane;
            std::uint32_t route = FJ_ROUTE_NEGATIVE_PRINT;
            Schedule schedule = Schedule::Planes;
            Glare glare = Glare::Blurred;
        };
        constexpr std::array cases{
            Case{"reduced cache", Tier::Tier2, 3, 3, 2, "spatial DIR logRawR"},
            Case{"two temps", Tier::Tier1IChannels, 3, 2, 0, "spatial DIR filterTempC"},
            Case{"one temp", Tier::Tier1IChannels, 3, 1, 0, "spatial DIR filterTempM"},
            Case{"DIR off", Tier::Tier0, 0, 0, 0, {}},
            Case{"glare blur off", Tier::Tier2, 3, 3, 3, {}, FJ_ROUTE_NEGATIVE_PRINT, Schedule::Planes, Glare::Unblurred},
            Case{"legacy grain", Tier::Tier2, 3, 3, 3, {}, FJ_ROUTE_NEGATIVE_PRINT, Schedule::Planes, Glare::LegacyGrain},
            Case{"positive staged cache", Tier::Tier1IChannels, 3, 3, 0, {}, FJ_ROUTE_POSITIVE_PRINT},
            Case{"fused negative", Tier::Tier2, 3, 3, 3, {}, FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir}};
        for (const auto& test : cases) {
            SCOPED_TRACE(test.name);
            Words baseline{};
            unsigned dedicatedMisses = 0;
            for (const bool dedicated : {true, false}) {
                SCOPED_TRACE(dedicated);
                ASSERT_NO_FATAL_FAILURE(new_owner());
                ASSERT_NO_FATAL_FAILURE(reset());
                probe.resources = nullptr;
                Observation observation;
                observation.unavailablePlane = test.unavailablePlane;
                observation.dedicatedGlareBlur = dedicated;
                observation.useNonIdentityGaussian = true;
                observation.observeScannerWithoutBlur = true;
                auto input = blurred_print(reference, observation, test.route, test.schedule);
                input.film_grain = &grain;
                if (test.raw == 0) {
                    input.spatial_dir = {};
                    input.dir_couplers = {};
                }
                const bool legacy = test.glare == Glare::LegacyGrain;
                const bool blurred = test.glare == Glare::Blurred;
                if (!blurred) {
                    input.scanner_post.glare_blur_sigma_px = 0.F;
                    input.scanner_post.glare_blur_radius = 0;
                }
                if (legacy) {
                    input.scanner_post.flags &= ~FJ_POST_GLARE;
                    enable_legacy_grain(input);
                } else if (test.schedule == Schedule::FusedDir) {
                    input.film_grain = nullptr;
                }
                ASSERT_EQ(observe(input, observation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
                ASSERT_NE(probe.resources, nullptr);
                auto& root = *probe.resources;
                check_dir_layout(observation, test.tier, test.raw, test.temp, test.cache);
                EXPECT_EQ(observation.failedAllocations > 0, !test.unavailablePlane.empty());
                ASSERT_NO_FATAL_FAILURE(check_glare_binding(observation, root, blurred));
                if (legacy) {
                    // The prepared legacy route requires scaleWork to bind this physical plane.
                    auto* const scaleWork = root.scannerScratch.blurred;
                    ASSERT_NE(scaleWork, nullptr);
                    EXPECT_NE(scaleWork, observation.glareField);
                    const std::lock_guard lock(root.deviceAllocationRecordsMutex);
                    EXPECT_TRUE(root.deviceAllocationRecords.contains(scaleWork));
                } else if (!blurred) {
                    EXPECT_EQ(root.scannerScratch.blurred, nullptr);
                }
                if (test.route == FJ_ROUTE_POSITIVE_PRINT) {
                    EXPECT_EQ(observation.cacheStageAllocations, 3U);
                    const auto& build = observation.buildScratch;
                    const auto& final = observation.finalScratch;
                    EXPECT_EQ(final.scratchTier, Tier::Tier2);
                    EXPECT_EQ(final.planeRoles.cachedLogRawPlanes, 3);
                    EXPECT_EQ((std::array{build.logRawB, build.logRawG, build.logRawR}), (std::array<float*, 3>{}));
                    EXPECT_EQ((std::array{final.logRawB, final.logRawG, final.logRawR}),
                              (std::array{root.spatialDirScratch.logRawB, root.spatialDirScratch.logRawG, root.spatialDirScratch.logRawR}));
                    EXPECT_NE(final.logRawB, nullptr);
                    EXPECT_NE(final.logRawG, nullptr);
                    EXPECT_NE(final.logRawR, nullptr);
                    EXPECT_EQ(build.filteredCorrectionY, final.filteredCorrectionY);
                    EXPECT_EQ(build.filteredCorrectionM, final.filteredCorrectionM);
                    EXPECT_EQ(build.filteredCorrectionC, final.filteredCorrectionC);
                }
                Words words{};
                ASSERT_NO_FATAL_FAILURE(read_pixels(words));
                if (dedicated) {
                    baseline = words;
                    dedicatedMisses = observation.failedAllocations;
                } else {
                    EXPECT_EQ(observation.failedAllocations, dedicatedMisses);
                    EXPECT_EQ(words, baseline);
                }
            }
            std::printf("Compared dedicated and normal selection at %.*s (raw=%d temp=%d build cache=%d)\n",
                        static_cast<int>(test.name.size()),
                        test.name.data(),
                        test.raw,
                        test.temp,
                        test.cache);
        }
    }

    TEST_F(DirLayouts, StagedLogCacheRecovery) {
        const auto& full = fixture.at("cases").at(0);
        const auto& crop = fixture.at("cases").at(1);
        Words fullWords{};
        unsigned frameIndex = 0;
        for (const auto* reference : {&full, &full, &crop, &crop, &full}) {
            ASSERT_NO_FATAL_FAILURE(set_frame(*reference));
            Observation observation;
            ASSERT_EQ(observe(prepared(*reference, false, observation), observation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            EXPECT_EQ(observation.availableRawPlanes, 3);
            EXPECT_EQ(observation.availableTempPlanes, 3);
            EXPECT_EQ(observation.cachedPlanes, 3);
            EXPECT_EQ(observation.cacheStageAllocations, frameIndex++ == 0 ? 3u : 0u);
            Words words{};
            ASSERT_NO_FATAL_FAILURE(compare_layout(*reference, observation, words));
            if (reference == &full) {
                if (fullWords == Words{}) {
                    fullWords = words;
                }
                EXPECT_EQ(words, fullWords);
            }
        }

        ASSERT_NO_FATAL_FAILURE(new_owner());
        reset();
        Observation failed;
        failed.unavailablePlane = "spatial DIR filteredCorrectionM";
        failed.allocationError = cudaErrorInvalidValue;
        const auto result = observe(prepared(full, false, failed), failed);
        EXPECT_EQ(result.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
        EXPECT_EQ(result.status.native_code, cudaErrorInvalidValue);
        EXPECT_EQ(failed.failedAllocations, 1u);
        EXPECT_EQ(failed.rawAllocations, 1u);
        EXPECT_EQ(failed.builds, 0u);
        Observation recovered;
        ASSERT_EQ(observe(prepared(full, false, recovered), recovered).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        EXPECT_EQ(recovered.rawAllocations, 3u);
        EXPECT_EQ(recovered.cacheStageAllocations, 3u);
        Words words{};
        ASSERT_NO_FATAL_FAILURE(compare_layout(full, recovered, words));
        EXPECT_EQ(words, fullWords);
    }

    TEST_F(DirLayouts, LogRollbackBlocksFinalDevelop) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Observation failed;
        failed.unavailablePlane = "retained spatial DIR final logRawR";
        failed.failAllocationOnce = true;
        failed.rollbackFreeFault = cudaErrorInvalidValue;
        const auto result = observe(prepared(reference, false, failed), failed);
        EXPECT_EQ(result.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
        EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(result.status.native_code, cudaErrorInvalidValue);
        EXPECT_EQ(failed.failedAllocations, 1U);
        EXPECT_EQ(failed.cacheStageAllocations, 2U);
        EXPECT_EQ(failed.reclaimsAfterFault, 0U);
        EXPECT_EQ(failed.builds, 1U);
        EXPECT_EQ(failed.finalLayouts, 0U);
        EXPECT_FALSE(failed.finalBuildReady);
        ASSERT_NE(probe.resources, nullptr);
        const auto& scratch = probe.resources->spatialDirScratch;
        EXPECT_EQ(scratch.logRawB, nullptr);
        EXPECT_EQ(scratch.logRawG, nullptr);
        EXPECT_EQ(scratch.logRawR, nullptr);
        EXPECT_NE(scratch.filteredCorrectionC, nullptr);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        std::array<float, kFrameWords> actual{};
        ASSERT_EQ(cudaMemcpy(actual.data(), output, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_TRUE(std::ranges::all_of(actual, [](float value) {
            return std::bit_cast<std::uint32_t>(value) == std::bit_cast<std::uint32_t>(kCanary);
        }));
    }

    TEST_F(DirLayouts, FailedLogGrowthKeepsCapacity) {
        const auto& full = fixture.at("cases").at(0);
        const auto& crop = fixture.at("cases").at(1);
        const auto fullElements = full.at("width").get<std::size_t>() * full.at("height").get<std::size_t>();
        ASSERT_GT(fullElements, crop.at("width").get<std::size_t>() * crop.at("height").get<std::size_t>());
        const auto fullBytes = fullElements * sizeof(float);
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        ASSERT_NO_FATAL_FAILURE(set_frame(full));
        Observation failed;
        failed.unavailablePlane = "retained spatial DIR final logRawR";
        failed.failAllocationOnce = true;
        const auto result = observe(prepared(full, false, failed), failed);
        EXPECT_EQ(result.status.category, FJ_STATUS_ALLOCATION_FAILURE) << diagnostic;
        EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(result.status.native_code, cudaErrorMemoryAllocation);
        EXPECT_EQ(failed.builds, 1U);
        EXPECT_EQ(failed.cacheStageAllocations, 2U);
        EXPECT_EQ(failed.finalLayouts, 0U);
        ASSERT_NE(probe.resources, nullptr);
        auto* const root = probe.resources;
        const auto& inventory = root->spatialDirScratch;
        auto* const retainedFiltered = inventory.filteredCorrectionC;
        ASSERT_NE(retainedFiltered, nullptr);
        EXPECT_EQ(inventory.capacityElements, fullElements);
        EXPECT_EQ(inventory.logRawB, nullptr);
        EXPECT_EQ(inventory.logRawG, nullptr);
        EXPECT_EQ(inventory.logRawR, nullptr);

        unsigned expectedStageAllocations = 3;
        for (const auto* reference : {&crop, &full}) {
            SCOPED_TRACE(reference->at("width").get<int>());
            ASSERT_NO_FATAL_FAILURE(set_frame(*reference));
            Observation successor;
            successor.capacityOwner = root;
            successor.planeCapacityBytes = fullBytes;
            const auto outcome = observe(prepared(*reference, false, successor), successor);
            std::array<std::size_t, 12> allPlaneBytes{};
            allPlaneBytes.fill(fullBytes);
            auto buildPlaneBytes = allPlaneBytes;
            std::fill(buildPlaneBytes.end() - 3, buildPlaneBytes.end(), 0);
            EXPECT_EQ(successor.buildPlaneBytes, buildPlaneBytes);
            EXPECT_EQ(successor.finalPlaneBytes, allPlaneBytes);
            ASSERT_EQ(outcome.status.category, FJ_STATUS_SUCCESS) << diagnostic;
            EXPECT_EQ(probe.resources, root);
            EXPECT_EQ(inventory.filteredCorrectionC, retainedFiltered);
            EXPECT_EQ(inventory.capacityElements, fullElements);
            EXPECT_EQ(successor.cacheStageAllocations, expectedStageAllocations);
            EXPECT_EQ(successor.rawAllocations, 0U);
            Words words{};
            ASSERT_NO_FATAL_FAILURE(compare_layout(*reference, successor, words));
            expectedStageAllocations = 0;
        }

        probe.candidates = {inventory.logRawB, inventory.logRawG, inventory.logRawR};
        auto withoutDir = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Planes);
        withoutDir.dir_couplers = {};
        withoutDir.spatial_dir = {};
        Observation retired;
        ASSERT_EQ(observe(withoutDir, retired).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        EXPECT_EQ(probe.resources, root);
        EXPECT_EQ(inventory.capacityElements, 0U);
        EXPECT_EQ(inventory.logRawB, nullptr);
        EXPECT_EQ(inventory.logRawG, nullptr);
        EXPECT_EQ(inventory.logRawR, nullptr);
        EXPECT_EQ(probe.frees, (std::array<unsigned, 3>{1, 1, 1}));
    }

    TEST_F(DirLayouts, RawCoefficientsAndFirstFailure) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        Observation boundaryFailure;
        auto input = prepared(reference, true, boundaryFailure);
        input.spatial_dir.parts[0].step[0] += 0.125;
        boundaryFailure.invalidBoundary = true;
        const auto first = observe(input, boundaryFailure);
        EXPECT_EQ(first.status.category, FJ_STATUS_PREPARATION_FAILURE) << diagnostic;
        EXPECT_NE(diagnostic.find("start result"), std::string::npos) << diagnostic;
        EXPECT_EQ(boundaryFailure.builds, 0u);

        Observation badSum;
        input = prepared(reference, true, badSum);
        input.spatial_dir.parts[0].step[0] = std::numeric_limits<double>::quiet_NaN();
        const auto second = observe(input, badSum);
        EXPECT_EQ(second.status.category, FJ_STATUS_UNSUPPORTED_INPUT) << diagnostic;
        EXPECT_EQ(second.status.native_code, 0);
        EXPECT_EQ(badSum.builds, 0u);
        EXPECT_EQ(badSum.fullGridWidePasses, 0U);
        EXPECT_EQ(badSum.halfGridWidePasses, 0U);

        Observation valid;
        ASSERT_EQ(observe(prepared(reference, true, valid), valid).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        Words words{};
        ASSERT_NO_FATAL_FAILURE(compare_layout(reference, valid, words));
    }

    TEST_F(DirLayouts, RejectsIncompleteDirTablesBeforeLaunch) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        for (int c = 0; c < 3; ++c) {
            for (int field = 0; field < 5; ++field) {
                SCOPED_TRACE(c);
                SCOPED_TRACE(field);
                Observation observation;
                auto input = prepared(reference, true, observation);
                auto& dir = input.dir_couplers;
                if (field == 0) {
                    --dir.shares[c].count;
                } else if (field == 1) {
                    ++dir.scale[c].count;
                } else if (field == 2) {
                    --dir.hold[c].count;
                } else if (field == 3) {
                    const auto address = reinterpret_cast<std::uintptr_t>(dir.scale[c].data);
                    dir.scale[c].data = reinterpret_cast<const double*>(address + 1);
                } else {
                    dir.hold[c].data = nullptr;
                }
                const auto outcome = observe(input, observation);
                EXPECT_EQ(outcome.status.category, FJ_STATUS_UNSUPPORTED_INPUT) << diagnostic;
                EXPECT_EQ(observation.builds, 0u);
            }
        }
        Observation valid;
        ASSERT_EQ(observe(prepared(reference, true, valid), valid).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        Words words{};
        ASSERT_NO_FATAL_FAILURE(compare_layout(reference, valid, words));
    }

    TEST_F(DirLayouts, RejectsPartialRenderWindow) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        Observation observation;
        auto input = prepared(reference, true, observation);
        --frame.render_window.x2;
        --input.spatial_dir.full_frame_extent.width;
        const auto outcome = observe(input, observation);
        EXPECT_EQ(outcome.status.category, FJ_STATUS_UNSUPPORTED_INPUT) << diagnostic;
        EXPECT_NE(diagnostic.find("spatial_dir.frame"), std::string::npos) << diagnostic;
        EXPECT_EQ(observation.builds, 0u);
    }

    TEST_F(DirLayouts, BuildAndFinalPlaneRequirements) {
        using JuicerTest::DirPlaneFault;
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        Observation missingBuildTemp;
        missingBuildTemp.planeFault = DirPlaneFault::BuildTempC;
        EXPECT_EQ(observe(prepared(reference, true, missingBuildTemp), missingBuildTemp).status.category, FJ_STATUS_PREPARATION_FAILURE) << diagnostic;
        EXPECT_NE(diagnostic.find("missing required spatial DIR build planes"), std::string::npos) << diagnostic;
        EXPECT_EQ(missingBuildTemp.builds, 0u);

        ASSERT_NO_FATAL_FAILURE(new_owner());
        Observation smaller;
        smaller.unavailablePlane = "spatial DIR filterTempC";
        ASSERT_EQ(observe(prepared(reference, true, smaller), smaller).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        EXPECT_EQ(smaller.availableTempPlanes, 2);
        EXPECT_EQ(smaller.builds, 1u);
        Words words{};
        ASSERT_NO_FATAL_FAILURE(compare_layout(reference, smaller, words));

        ASSERT_NO_FATAL_FAILURE(new_owner());
        reset();
        Observation finalOnly;
        finalOnly.planeFault = DirPlaneFault::FinalBuildPlanes;
        ASSERT_EQ(observe(prepared(reference, false, finalOnly), finalOnly).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        EXPECT_FALSE(finalOnly.finalBuildReady);
        ASSERT_NO_FATAL_FAILURE(compare_layout(reference, finalOnly, words));

        for (const auto& [fault, missing] : std::array{
                 std::pair{DirPlaneFault::FinalFilteredAndCache, "missing the filtered spatial DIR correction planes"},
                 std::pair{DirPlaneFault::FinalCacheR, "missing cached spatial DIR log exposure planes for final development"}}) {
            Observation missingFinal;
            missingFinal.planeFault = fault;
            EXPECT_EQ(observe(prepared(reference, false, missingFinal), missingFinal).status.category, FJ_STATUS_PREPARATION_FAILURE) << diagnostic;
            EXPECT_NE(diagnostic.find(missing), std::string::npos) << diagnostic;
            EXPECT_EQ(missingFinal.builds, 1u);
        }
    }

    TEST_F(DirLayouts, RefillsRetainedSourceCache) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        Observation bg;
        bg.unavailablePlane = "spatial DIR logRawR";
        ASSERT_EQ(observe(prepared(reference, true, bg), bg).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(bg.cachedPlanes, 2);
        Words bgWords{};
        ASSERT_NO_FATAL_FAILURE(compare_layout(reference, bg, bgWords));

        reset();
        Observation bgr;
        ASSERT_EQ(observe(prepared(reference, true, bgr), bgr).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(bgr.cachedPlanes, 3);
        EXPECT_EQ(bgr.rawAllocations, 0u);
        EXPECT_EQ(bgr.cacheStageAllocations, 0u);
        EXPECT_EQ(bgr.planes[3], bg.planes[3]);
        EXPECT_EQ(bgr.planes[4], bg.planes[4]);
        Words bgrWords{};
        ASSERT_NO_FATAL_FAILURE(compare_layout(reference, bgr, bgrWords));
        EXPECT_EQ(bgrWords, bgWords);
    }

    TEST_F(ProductionScan, HalationPairMissUsesDedicatedFilter) {
        const Input backing;
        const auto input = halation_dir_input(backing);
        JuicerTest::DirObservation observation;
        observation.unavailablePlane = "spatial DIR rawCorrectionM";
        observation.failAllocationOnce = true;
        JuicerTest::dirObservation = &observation;
        const auto fallback = render(input, 1);
        JuicerTest::dirObservation = nullptr;
        ASSERT_EQ(fallback.status.category, FJ_STATUS_SUCCESS) << diagnostic;
        EXPECT_EQ(observation.failedAllocations, 1U);
        // The early Y was rolled back and DIR subsequently allocated Y/M/C.
        EXPECT_EQ(observation.rawAllocations, 4U);
        EXPECT_EQ(observation.builds, 1U);
    }

    TEST_F(ProductionScan, HalationRollbackBlocksFallback) {
        const Input backing;
        const auto input = halation_dir_input(backing);
        GaussianObservations probe;
        const ObserveGaussians observe(probe);
        JuicerTest::DirObservation observation;
        observation.unavailablePlane = "spatial DIR rawCorrectionM";
        observation.failAllocationOnce = true;
        observation.rollbackFreeFault = cudaErrorInvalidValue;
        JuicerTest::dirObservation = &observation;
        const auto failed = render(input, 1);
        JuicerTest::dirObservation = nullptr;
        EXPECT_EQ(failed.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
        EXPECT_EQ(failed.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(failed.status.native_code, cudaErrorInvalidValue);
        EXPECT_NE(diagnostic.find("spatial DIR rawCorrectionY rollback failed"), std::string::npos);
        EXPECT_EQ(observation.failedAllocations, 1U);
        EXPECT_EQ(observation.rawAllocations, 1U);
        EXPECT_EQ(observation.builds, 0U);
        ASSERT_NE(probe.resources, nullptr);
        EXPECT_EQ(probe.resources->retainedScratchLeaseGeneration, 0U);
        EXPECT_EQ(probe.resources->spatialDirScratch.rawCorrectionY, nullptr);
        EXPECT_EQ(probe.resources->spatialDirScratch.rawCorrectionM, nullptr);
        EXPECT_GT(probe.resources->deviceLedger->snapshot().retiringBytes, 0U);
        ASSERT_EQ(render(input, 2).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        EXPECT_NE(probe.resources->spatialDirScratch.rawCorrectionM, nullptr);
    }

    class DirPreflight : public ProductionScan {
    protected:
        enum class Fault : std::uint8_t {
            TransitionDestroy,
            LeaseQuery,
            FocusedDestroy,
            PrintQuery
        };

        void TearDown() override {
            ProductionScan::TearDown();
            JuicerTest::calls.observedDestroyEvent = nullptr;
            JuicerTest::calls.queryFaultEvent = nullptr;
            JuicerTest::calls.nextDestroyEvent = cudaSuccess;
            JuicerTest::calls.nextQuery = cudaSuccess;
            JuicerTest::calls.pendingQueriesBeforeFault = 0;
            JuicerTest::calls.nextRecord = cudaSuccess;
        }

        static void seed_event_only(JuicerCuda::Resources& root, cudaEvent_t event, bool recorded = false) {
            const std::lock_guard lock(root.m);
            auto& retired = root.retireQueue.emplace_back();
            retired.kind = JuicerCuda::Resources::RetireKind::EventOnly;
            retired.completionRecorded = recorded;
            std::destroy_at(&retired.completion);
            std::construct_at(&retired.completion, event);
        }

        struct LossSite {
            const char* stage = nullptr;
            std::string_view diagnostic;
        };

        void check_context_loss(Fault fault, LossSite expected) {
            using namespace JuicerCuda;
            const Input backing;
            const bool borrow = fault == Fault::TransitionDestroy || fault == Fault::LeaseQuery;
            const auto route = fault == Fault::PrintQuery ? FJ_ROUTE_NEGATIVE_PRINT : FJ_ROUTE_NEGATIVE_DIRECT;
            const auto input = borrow ? halation_dir_input(backing) : backing.prepared(route, Schedule::FusedDir, true);
            GaussianObservations probe;
            const ObserveGaussians watch(probe);
            ASSERT_EQ(render(input, 1).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_NE(probe.resources, nullptr);
            ASSERT_NO_FATAL_FAILURE(reset());
            auto& root = *probe.resources;
            const auto key = root.ownerContextKey;
            const auto epoch = root.contextEpoch;
            const auto ledger = root.deviceLedger;
            FjCudaContext context{};
            ASSERT_EQ(fj_cuda_inspect(owner, &frame, &context, nullptr).category, FJ_STATUS_SUCCESS);
            ASSERT_EQ(context.epoch, epoch);
            cudaEvent_t event = nullptr;
            if (fault != Fault::LeaseQuery) {
                Failure cleanup;
                std::size_t reclaimedBytes = 0;
                ASSERT_TRUE(reap_retired_allocations(root, reclaimedBytes, cleanup)) << cleanup.diagnostic;
                ASSERT_TRUE(root.retireQueue.empty());
                ASSERT_EQ(root.retireBytes, 0U);
                ASSERT_EQ(root.retireScratchBytes, 0U);
                ASSERT_EQ(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), cudaSuccess);
                if (fault == Fault::PrintQuery) {
                    ASSERT_EQ(cudaEventRecord(event, stream), cudaSuccess);
                    ASSERT_EQ(cudaEventSynchronize(event), cudaSuccess);
                    seed_event_only(root, event, true);
                    JuicerTest::calls.queryFaultEvent = event;
                    JuicerTest::calls.pendingQueriesBeforeFault = 1;
                    JuicerTest::calls.nextQuery = cudaErrorContextIsDestroyed;
                } else {
                    seed_event_only(root, event);
                    JuicerTest::calls.nextDestroyEvent = cudaErrorContextIsDestroyed;
                }
            } else {
                // Keep a fence for the priming frame even if its automatic
                // fence has already completed and returned to the event pool.
                Failure cleanup;
                ASSERT_TRUE(record_frame_use_event(root, stream, "priming frame use", cleanup).succeeded()) << cleanup.diagnostic;
                ASSERT_FALSE(root.pendingFrameUseEvents.empty());
                ASSERT_TRUE(root.pendingFrameUseEvents.back().recorded);
                event = root.pendingFrameUseEvents.back().event.get();
                JuicerTest::calls.queryFaultEvent = event;
                JuicerTest::calls.nextQuery = cudaErrorContextIsDestroyed;
            }
            JuicerTest::calls.observedDestroyEvent = event;
            const auto destroys = JuicerTest::calls.observedEventDestroys;

            JuicerTest::DirObservation observation;
            JuicerTest::dirObservation = &observation;
            const auto result = render(input, 2);
            JuicerTest::dirObservation = nullptr;
            EXPECT_EQ(result.status.category, FJ_STATUS_CONTEXT_LOSS) << diagnostic;
            EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
            EXPECT_EQ(result.status.native_code, cudaErrorContextIsDestroyed);
            EXPECT_TRUE(diagnostic.starts_with(expected.diagnostic)) << diagnostic;
            EXPECT_STREQ(JuicerTest::calls.lossStage, expected.stage);
            EXPECT_EQ(observation.rawAllocations, 0U);
            EXPECT_EQ(observation.halationFilterAllocations, 0U);
            EXPECT_EQ(observation.builds, 0U);
            EXPECT_EQ(root.retainedScratchLeaseGeneration, 0U);
            ASSERT_EQ(result.flags, FJ_RENDER_ADMITTED | FJ_RENDER_CONTEXT_LOSS_PENDING);
            EXPECT_EQ(result.retirement.context.device_id, context.device_id);
            EXPECT_EQ(result.retirement.context.context, context.context);
            EXPECT_EQ(result.retirement.context.epoch, context.epoch);
            EXPECT_EQ(result.retirement.instance_token, 1U);
            EXPECT_EQ(result.retirement.submission_id, 2U);
            EXPECT_FALSE(ResourceManager::registry_accepts_epoch(key, epoch));
            EXPECT_EQ(render(input, 3).status.category, FJ_STATUS_CONTEXT_EPOCH_RETIRING);

            ASSERT_EQ(fj_cuda_retire_context(owner, &result.retirement, nullptr).category, FJ_STATUS_SUCCESS);
            EXPECT_EQ(JuicerTest::calls.observedEventDestroys, destroys + 1U);
            EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
            JuicerTest::calls.observedDestroyEvent = nullptr;
            JuicerTest::calls.queryFaultEvent = nullptr;
            ASSERT_EQ(render(input, 4).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_NE(probe.resources, nullptr);
            EXPECT_NE(probe.resources->contextEpoch, epoch);
        }
    };

    TEST_F(DirPreflight, TransitionDestroyLoss) {
        check_context_loss(Fault::TransitionDestroy, {.stage = "prepare_scatter_halation_resources", .diagnostic = "retired completion event disposal failed"});
    }

    TEST_F(DirPreflight, LeaseQueryLoss) {
        check_context_loss(Fault::LeaseQuery, {.stage = "prepare_scatter_halation_resources", .diagnostic = "frame use completion query failed"});
    }

    TEST_F(DirPreflight, FocusedDestroyLoss) {
        check_context_loss(Fault::FocusedDestroy, {.stage = "prepare_focused_route_resources", .diagnostic = "retired completion event disposal failed"});
    }

    TEST_F(DirPreflight, PrintRetirementQueryLoss) {
        check_context_loss(Fault::PrintQuery, {.stage = "prepare_print_resources", .diagnostic = "retired allocation completion query failed"});
    }

    TEST_F(DirPreflight, RetirementFailureSurvivesSync) {
        using namespace JuicerCuda;
        const Input backing;
        const auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::FusedDir, true);
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        for (const bool recordFails : {false, true}) {
            SCOPED_TRACE(recordFails);
            const auto id = recordFails ? 4U : 1U;
            ASSERT_EQ(render(input, id).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_NE(probe.resources, nullptr);
            ASSERT_NO_FATAL_FAILURE(reset());
            auto& root = *probe.resources;
            const auto ledger = root.deviceLedger;
            const auto context = root.ownerContextKey;
            const auto epoch = root.contextEpoch;
            cudaEvent_t event = nullptr;
            ASSERT_EQ(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), cudaSuccess);
            struct FrameUseFault {
                Resources& root;
                cudaEvent_t event = nullptr;
                bool recordFails = false;
                unsigned queries = 0;
                std::size_t records = 0;
                std::size_t synchronizations = 0;
            } fault{root, event, recordFails};
            const FjAbortCallback afterScan{
                [](void* user) -> std::uint32_t {
                    auto& fault = *static_cast<FrameUseFault*>(user);
                    if (++fault.queries == 3) {
                        seed_event_only(fault.root, fault.event);
                        JuicerTest::calls.observedDestroyEvent = fault.event;
                        JuicerTest::calls.nextDestroyEvent = fault.recordFails ? cudaErrorInvalidValue : cudaErrorContextIsDestroyed;
                        JuicerTest::calls.nextRecord = fault.recordFails ? cudaErrorContextIsDestroyed : cudaSuccess;
                        fault.records = JuicerTest::calls.eventRecords;
                        fault.synchronizations = JuicerTest::calls.synchronizations;
                    }
                    return FJ_ABORT_CONTINUE;
                },
                &fault};
            const auto destroys = JuicerTest::calls.observedEventDestroys;
            const auto result = render(input, id + 1U, afterScan);
            EXPECT_EQ(fault.queries, 3U);
            EXPECT_EQ(result.status.category, recordFails ? FJ_STATUS_CUDA_FAILURE : FJ_STATUS_CONTEXT_LOSS) << diagnostic;
            EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
            EXPECT_EQ(result.status.native_code, recordFails ? cudaErrorInvalidValue : cudaErrorContextIsDestroyed);
            EXPECT_TRUE(diagnostic.starts_with("retired completion event disposal failed")) << diagnostic;
            EXPECT_STREQ(JuicerTest::calls.lossStage, "prepared_frame_use_fence");
            EXPECT_EQ(JuicerTest::calls.eventRecords - fault.records, recordFails ? 0U : 1U);
            EXPECT_EQ(JuicerTest::calls.synchronizations - fault.synchronizations, recordFails ? 1U : 0U);
            ASSERT_EQ(result.flags, FJ_RENDER_ADMITTED | FJ_RENDER_CONTEXT_LOSS_PENDING);
            EXPECT_EQ(result.retirement.context.device_id, context.deviceId);
            EXPECT_EQ(result.retirement.context.context, reinterpret_cast<std::uintptr_t>(context.contextOpaque));
            EXPECT_EQ(result.retirement.context.epoch, epoch);
            EXPECT_EQ(result.retirement.instance_token, 1U);
            EXPECT_EQ(result.retirement.submission_id, id + 1U);
            EXPECT_FALSE(ResourceManager::registry_accepts_epoch(context, epoch));
            EXPECT_EQ(render(input, id + 2U).status.category, FJ_STATUS_CONTEXT_EPOCH_RETIRING);
            ASSERT_EQ(fj_cuda_retire_context(owner, &result.retirement, nullptr).category, FJ_STATUS_SUCCESS);
            EXPECT_EQ(JuicerTest::calls.observedEventDestroys, destroys + 1U);
            EXPECT_EQ(ledger->record_count_for_context(context, epoch), 0U);
            JuicerTest::calls.observedDestroyEvent = nullptr;
        }
    }

    class PreparedRollback : public ProductionScan {
    protected:
        using Resources = JuicerCuda::Resources;
        using Observation = JuicerTest::DirObservation;

        struct ScanErrorAllocations {
            Resources* resources = nullptr;
            bool replaceInventory = false;
            std::vector<std::optional<std::size_t>> slotCounts;

            static void before_allocate(Resources& owner, void* user) {
                auto& probe = *static_cast<ScanErrorAllocations*>(user);
                probe.resources = &owner;
                probe.slotCounts.push_back(std::async(std::launch::async, [&owner, &probe]() -> std::optional<std::size_t> {
                                               const std::unique_lock lock(owner.m, std::try_to_lock);
                                               if (!lock.owns_lock()) {
                                                   return std::nullopt;
                                               }
                                               auto& slots = owner.scanErrorBuffers;
                                               EXPECT_TRUE(std::ranges::all_of(slots, [](const auto& slot) {
                                                   return slot.device && slot.host;
                                               }));
                                               if (probe.replaceInventory) {
                                                   slots.reserve(slots.capacity() + 1);
                                               }
                                               return slots.size();
                                           }).get());
            }
        };

        void TearDown() override {
            JuicerTest::dirObservation = nullptr;
            JuicerTest::calls.deviceFreeFaultPointer = nullptr;
            JuicerTest::calls.targetedDeviceFreeFault = cudaSuccess;
            JuicerTest::calls.queryFaultEvent = nullptr;
            JuicerTest::calls.nextQuery = cudaSuccess;
            JuicerTest::calls.pendingQueriesBeforeFault = 0;
            JuicerTest::calls.nextRecord = cudaSuccess;
            JuicerTest::calls.nextDestroyEvent = cudaSuccess;
            JuicerTest::calls.nextGrainBankCopy = cudaSuccess;
            JuicerTest::calls.nextScanErrorHostAllocation = cudaSuccess;
            JuicerTest::calls.beforeCopy = nullptr;
            JuicerTest::calls.beforeCopyUser = nullptr;
            ProductionScan::TearDown();
        }

        FjRenderOutcome observe(FjPreparedHostData input, std::uint64_t id, Observation& observation) {
            JuicerTest::dirObservation = &observation;
            const auto outcome = render(input, id);
            JuicerTest::dirObservation = nullptr;
            EXPECT_EQ(observation.builds, 0U);
            return outcome;
        }

        void drain_loss(const FjRenderOutcome& result, Resources& root, GaussianObservations& probe, void* retainedPointer, const FjPreparedHostData& input, std::uint64_t id) {
            const auto key = root.ownerContextKey;
            const auto epoch = root.contextEpoch;
            const auto ledger = root.deviceLedger;
            ASSERT_EQ(result.flags, FJ_RENDER_ADMITTED | FJ_RENDER_CONTEXT_LOSS_PENDING) << diagnostic;
            EXPECT_EQ(result.retirement.context.device_id, key.deviceId);
            EXPECT_EQ(result.retirement.context.context, reinterpret_cast<std::uintptr_t>(key.contextOpaque));
            EXPECT_EQ(result.retirement.context.epoch, epoch);
            EXPECT_EQ(result.retirement.instance_token, 1U);
            EXPECT_EQ(result.retirement.submission_id, id);
            if (retainedPointer) {
                const auto pending = root.deviceAllocationRecords.find(retainedPointer);
                ASSERT_NE(pending, root.deviceAllocationRecords.end());
                EXPECT_EQ(pending->second.get(), retainedPointer);
                probe.candidates[0] = retainedPointer;
            }
            EXPECT_FALSE(JuicerCuda::ResourceManager::registry_accepts_epoch(key, epoch));
            EXPECT_EQ(render(input, id + 1U).status.category, FJ_STATUS_CONTEXT_EPOCH_RETIRING);
            ASSERT_EQ(fj_cuda_retire_context(owner, &result.retirement, nullptr).category, FJ_STATUS_SUCCESS);
            if (retainedPointer) {
                EXPECT_EQ(probe.frees[0], 1U);
            }
            EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
        }

        static FjPreparedHostData with_dust(const Input& backing) {
            auto input = backing.prepared(FJ_ROUTE_NEGATIVE_PRINT, Schedule::Planes, true);
            auto& effects = input.effects;
            effects.flags |= FJ_EFFECTS_GATE_TRANSMITTANCE | FJ_EFFECTS_GATE_OUTPUT;
            effects.film_dust = test_dust({.cellMm = 2.F, .diameterMm = 1.4F});
            effects.gate_dust = test_dust({.cellMm = 3.F, .diameterMm = 1.8F});
            effects.gate_width = kWidth / 2;
            effects.gate_height = kHeight / 2;
            return input;
        }

        void check_defect_rollback(bool reclaimAvailable, cudaError_t freeFault) {
            using namespace JuicerCuda;
            const Input backing;
            const auto input = with_dust(backing);
            GaussianObservations probe;
            const ObserveGaussians watch(probe);
            ASSERT_EQ(render(backing.prepared(FJ_ROUTE_NEGATIVE_PRINT, Schedule::Planes, true), 1U).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_NE(probe.resources, nullptr);
            auto& root = *probe.resources;
            const auto ledger = root.deviceLedger;
            const auto key = root.ownerContextKey;
            const auto epoch = root.contextEpoch;
            ASSERT_NO_FATAL_FAILURE(reset());
            Failure failure;
            std::size_t reaped = 0;
            ASSERT_TRUE(reap_retired_allocations(root, reaped, failure)) << failure.diagnostic;
            ASSERT_EQ(root.retireBytes, 0U);
            struct ReclaimablePlane {
                Resources& root;
                cudaStream_t stream = nullptr;
                void* pointer = nullptr;
                bool ready = false;
            } spare{root, stream};
            Observation observation;
            observation.trackedAllocation = {.label = "film dust transmittance", .freeFault = freeFault};
            observation.unavailablePlane = "gate transmittance";
            observation.failAllocationOnce = true;
            if (reclaimAvailable) {
                ASSERT_TRUE(allocate_owned_device(root, &spare.pointer, sizeof(float), "unrelated completed optics allocation", failure)) << failure.diagnostic;
                probe.candidates[1] = spare.pointer;
                observation.trackedAllocation.user = &spare;
                observation.trackedAllocation.acquired = [](void* user) {
                    auto& spare = *static_cast<ReclaimablePlane*>(user);
                    Failure retirement;
                    const std::lock_guard lock(spare.root.m);
                    ASSERT_TRUE(retire_ptr_locked(spare.root, spare.pointer, sizeof(float), Resources::RetireKind::DeviceFree, spare.stream, "unrelated completed optics allocation", retirement)) << retirement.diagnostic;
                    ASSERT_EQ(cudaStreamSynchronize(spare.stream), cudaSuccess);
                    spare.ready = true;
                };
            }
            JuicerTest::dirObservation = &observation;
            const auto result = render(input, 2U);
            JuicerTest::dirObservation = nullptr;
            if (freeFault == cudaSuccess) {
                ASSERT_EQ(result.status.category, FJ_STATUS_SUCCESS) << diagnostic;
                EXPECT_EQ(observation.failedAllocations, 1U);
                EXPECT_EQ(observation.trackedAllocation.count, 2U);
                EXPECT_EQ(observation.reclaimsAfterFault, 1U);
                EXPECT_TRUE(spare.ready);
                EXPECT_EQ(probe.frees[1], 1U);
                EXPECT_EQ(observation.builds, 1U);
                EXPECT_NE(root.defect_transmittance().filmDust.pixels, nullptr);
                EXPECT_NE(root.defect_transmittance().gate.pixels, nullptr);
                return;
            }
            EXPECT_EQ(observation.builds, 0U);
            EXPECT_EQ(result.status.category, FJ_STATUS_ALLOCATION_FAILURE) << diagnostic;
            EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
            EXPECT_EQ(result.status.native_code, cudaErrorMemoryAllocation);
            EXPECT_NE(diagnostic.find("optics rollback failed: CUDA device buffer free failed"), std::string::npos) << diagnostic;
            EXPECT_EQ(observation.failedAllocations, 1U);
            EXPECT_EQ(observation.trackedAllocation.count, 1U);
            EXPECT_EQ(observation.reclaimsAfterFault, 0U);
            EXPECT_EQ(spare.ready, reclaimAvailable);
            EXPECT_EQ(probe.frees[1], reclaimAvailable ? 1U : 0U);
            EXPECT_EQ(root.defect_transmittance().filmDust.pixels, nullptr);
            EXPECT_EQ(root.defect_transmittance().gate.pixels, nullptr);
            auto* const pending = observation.trackedAllocation.pointer;
            ASSERT_NE(pending, nullptr);
            if (freeFault == cudaErrorContextIsDestroyed) {
                EXPECT_STREQ(JuicerTest::calls.lossStage, "print_focused_workspace_stage");
                ASSERT_NO_FATAL_FAILURE(drain_loss(result, root, probe, pending, input, 2U));
            } else {
                EXPECT_EQ(result.flags, FJ_RENDER_ADMITTED);
                EXPECT_TRUE(ResourceManager::registry_accepts_epoch(key, epoch));
                EXPECT_TRUE(root.deviceAllocationRecords.contains(pending));
                probe.candidates[0] = pending;
                ASSERT_EQ(fj_cuda_destroy(std::exchange(owner, nullptr), nullptr).category, FJ_STATUS_SUCCESS);
                EXPECT_EQ(probe.frees[0], 1U);
                EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
            }
        }
    };

    TEST_F(PreparedRollback, DefectLossWithoutSpareBytes) {
        check_defect_rollback(false, cudaErrorContextIsDestroyed);
    }

    TEST_F(PreparedRollback, DefectLossWithSpareBytes) {
        check_defect_rollback(true, cudaErrorContextIsDestroyed);
    }

    TEST_F(PreparedRollback, DefectCleanupErrorStopsRetry) {
        check_defect_rollback(true, cudaErrorInvalidValue);
    }

    TEST_F(PreparedRollback, CleanDefectMissRetries) {
        check_defect_rollback(true, cudaSuccess);
    }

    TEST_F(PreparedRollback, DefectFenceKeepsDisposalLoss) {
        const Input backing;
        auto input = with_dust(backing);
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        ASSERT_EQ(render(input, 1U).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_NE(probe.resources, nullptr);
        auto& root = *probe.resources;
        const auto old = root.defect_transmittance();
        ASSERT_NE(old.gate.pixels, nullptr);
        ASSERT_NO_FATAL_FAILURE(reset());
        ++input.effects.gate_width;
        ++input.effects.hash;
        Observation observation;
        observation.trackedAllocation = {.label = "gate transmittance", .acquired = [](void*) {
                                             JuicerTest::calls.nextRecord = cudaErrorInvalidValue;
                                             JuicerTest::calls.nextDestroyEvent = cudaErrorContextIsDestroyed;
                                         }};
        JuicerTest::calls.failedRecordEvent = nullptr;
        const auto result = observe(input, 2U, observation);
        EXPECT_EQ(result.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
        EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(result.status.native_code, cudaErrorInvalidValue);
        EXPECT_TRUE(diagnostic.starts_with("defect attachment retirement fence failed")) << diagnostic;
        EXPECT_NE(diagnostic.find("event destruction failed"), std::string::npos);
        EXPECT_STREQ(JuicerTest::calls.lossStage, "print_focused_workspace_stage");
        EXPECT_EQ(root.defect_transmittance(), old);
        ASSERT_NE(observation.trackedAllocation.pointer, nullptr);
        EXPECT_FALSE(root.deviceAllocationRecords.contains(observation.trackedAllocation.pointer));
        auto* const event = JuicerTest::calls.failedRecordEvent;
        ASSERT_NE(event, nullptr);
        JuicerTest::calls.observedDestroyEvent = event;
        const auto destroys = JuicerTest::calls.observedEventDestroys;
        ASSERT_NO_FATAL_FAILURE(drain_loss(result, root, probe, nullptr, input, 2U));
        EXPECT_EQ(JuicerTest::calls.observedEventDestroys, destroys + 1U);
        JuicerTest::calls.observedDestroyEvent = nullptr;
    }

    TEST_F(PreparedRollback, ScannerRollbackKeepsFirstPlaneLoss) {
        const Input backing;
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_PRINT, Schedule::Source);
        input.scanner_post.hash = 13;
        input.scanner_post.lens_blur_sigma_px = 0.5F;
        input.scanner_post.lens_blur_radius = 1;
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Observation observation;
        observation.trackedAllocation = {.label = "scannerScratch.rgbR", .freeFault = cudaErrorContextIsDestroyed};
        observation.unavailablePlane = "scannerScratch.rgbG";
        observation.failAllocationOnce = true;
        const auto result = observe(input, 1U, observation);
        EXPECT_EQ(result.status.category, FJ_STATUS_ALLOCATION_FAILURE) << diagnostic;
        EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(result.status.native_code, cudaErrorMemoryAllocation);
        EXPECT_EQ(observation.reclaimsAfterFault, 0U);
        ASSERT_NE(probe.resources, nullptr);
        EXPECT_EQ(probe.resources->scannerScratch.rgbR, nullptr);
        ASSERT_NE(observation.trackedAllocation.pointer, nullptr);
        drain_loss(result, *probe.resources, probe, observation.trackedAllocation.pointer, input, 1U);
    }

    TEST_F(PreparedRollback, GamutFreeReportsSecondaryLoss) {
        using namespace JuicerCuda;
        const Input backing;
        const std::vector<float> table(std::size_t{64} * 720, 1.F);
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir, true);
        enable_gamut(input, table);
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        ASSERT_EQ(render(input, 1U).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_NE(probe.resources, nullptr);
        ASSERT_NO_FATAL_FAILURE(reset());
        auto& root = *probe.resources;
        const auto* const old = root.outputGamutCmax;
        ASSERT_NE(old, nullptr);
        struct RetirementQuery {
            Resources& root;
            cudaEvent_t event = nullptr;
        } query{root};
        ASSERT_EQ(cudaEventCreateWithFlags(&query.event, cudaEventDisableTiming), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(query.event, stream), cudaSuccess);
        ASSERT_EQ(cudaEventSynchronize(query.event), cudaSuccess);
        ++input.output_color.gamut_table_hash;
        Observation observation;
        observation.trackedAllocation = {.label = "output gamut Cmax", .user = &query, .acquired = [](void* user) {
                                             auto& query = *static_cast<RetirementQuery*>(user);
                                             const std::lock_guard lock(query.root.m);
                                             auto& entry = query.root.retireQueue.emplace_back();
                                             entry.kind = Resources::RetireKind::EventOnly;
                                             entry.completionRecorded = true;
                                             std::destroy_at(&entry.completion);
                                             std::construct_at(&entry.completion, query.event);
                                             JuicerTest::calls.queryFaultEvent = query.event;
                                             JuicerTest::calls.pendingQueriesBeforeFault = 1;
                                             JuicerTest::calls.nextQuery = cudaErrorInvalidValue;
                                         },
                                         .freeFault = cudaErrorContextIsDestroyed};
        const auto result = observe(input, 2U, observation);
        EXPECT_EQ(result.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
        EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(result.status.native_code, cudaErrorInvalidValue);
        EXPECT_TRUE(diagnostic.starts_with("retired allocation completion query failed")) << diagnostic;
        EXPECT_STREQ(JuicerTest::calls.lossStage, "prepare_focused_route_resources");
        EXPECT_EQ(root.outputGamutCmax, old);
        EXPECT_EQ(root.outputGamutTableHash, 24U);
        ASSERT_NE(observation.trackedAllocation.pointer, nullptr);
        drain_loss(result, root, probe, observation.trackedAllocation.pointer, input, 2U);
    }

    TEST_F(PreparedRollback, GrainUploadPreservesBothErrors) {
        const Input backing;
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir, true);
        const auto grain = test_grain_v2();
        input.film_grain = &grain;
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Observation observation;
        observation.trackedAllocation = {.label = "Grain v2 bank", .freeFault = cudaErrorContextIsDestroyed};
        JuicerTest::calls.nextGrainBankCopy = cudaErrorInvalidValue;
        const auto result = observe(input, 1U, observation);
        EXPECT_EQ(result.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
        EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(result.status.native_code, cudaErrorInvalidValue);
        EXPECT_TRUE(diagnostic.starts_with("CUDA Grain v2 bank upload failed")) << diagnostic;
        EXPECT_STREQ(JuicerTest::calls.lossStage, "prepare_grain_v2");
        ASSERT_NE(probe.resources, nullptr);
        EXPECT_TRUE(probe.resources->grainV2Banks.empty());
        ASSERT_NE(observation.trackedAllocation.pointer, nullptr);
        drain_loss(result, *probe.resources, probe, observation.trackedAllocation.pointer, input, 1U);
    }

    TEST_F(PreparedRollback, ScanErrorAllocationOutsideLock) {
        using namespace JuicerCuda;
        const Input backing;
        const auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        ScanErrorAllocations probe;
        Observation observation;
        observation.trackedAllocation = {
            .label = "frame scan error flag", .user = &probe, .beforeAllocate = ScanErrorAllocations::before_allocate};
        ASSERT_EQ(observe(input, 1U, observation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_NE(probe.resources, nullptr);
        const std::vector<std::optional<std::size_t>> cold{0U, 1U};
        EXPECT_EQ(probe.slotCounts, cold);
        auto& root = *probe.resources;
        ASSERT_EQ(root.scanErrorBuffers.size(), 2U);
        EXPECT_NE(root.scanErrorBuffers[0].device, root.scanErrorBuffers[1].device);
        EXPECT_NE(root.scanErrorBuffers[0].host.get(), root.scanErrorBuffers[1].host.get());

        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(observe(input, 2U, observation).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        EXPECT_EQ(probe.slotCounts, cold);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ScanErrorReadbackResult readbacks;
        Failure error;
        ASSERT_TRUE(poll_scan_error_readbacks(root, readbacks, error)) << error.diagnostic;
        EXPECT_TRUE(root.pendingScanErrorReadbacks.empty());

        std::array<ScanErrorBuffer, 3> leases{};
        ASSERT_TRUE(acquire_scan_error_buffer(root, leases[0], error)) << error.diagnostic;
        ASSERT_TRUE(acquire_scan_error_buffer(root, leases[1], error)) << error.diagnostic;
        JuicerTest::dirObservation = &observation;
        const bool grew = acquire_scan_error_buffer(root, leases[2], error);
        JuicerTest::dirObservation = nullptr;
        ASSERT_TRUE(grew) << error.diagnostic;
        const std::vector<std::optional<std::size_t>> grown{0U, 1U, 2U};
        EXPECT_EQ(probe.slotCounts, grown);
        ASSERT_EQ(root.scanErrorBuffers.size(), leases.size());
        for (std::size_t i = 0; i < leases.size(); ++i) {
            const auto& slot = root.scanErrorBuffers[i];
            EXPECT_EQ(slot.device, leases[i].device);
            EXPECT_EQ(slot.host.get(), leases[i].host);
            EXPECT_EQ(slot.event.get(), leases[i].event);
            EXPECT_TRUE(slot.leased);
            EXPECT_TRUE(release_scan_error_buffer(root, leases[i].host, error)) << error.diagnostic;
        }
    }

    TEST_F(PreparedRollback, StaleScanInventoryFreesCandidate) {
        const Input backing;
        const auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        ScanErrorAllocations probe;
        probe.replaceInventory = true;
        Observation observation;
        observation.trackedAllocation = {
            .label = "frame scan error flag", .user = &probe, .beforeAllocate = ScanErrorAllocations::before_allocate};
        const auto hostFrees = JuicerTest::calls.successfulHostFrees;
        const auto failed = observe(input, 1U, observation);
        EXPECT_EQ(failed.status.category, FJ_STATUS_PREPARATION_FAILURE) << diagnostic;
        EXPECT_TRUE(diagnostic.starts_with("scan error buffer inventory changed")) << diagnostic;
        const std::vector<std::optional<std::size_t>> cold{0U};
        EXPECT_EQ(probe.slotCounts, cold);
        ASSERT_NE(probe.resources, nullptr);
        ASSERT_NE(observation.trackedAllocation.pointer, nullptr);
        EXPECT_TRUE(probe.resources->scanErrorBuffers.empty());
        EXPECT_FALSE(probe.resources->deviceAllocationRecords.contains(observation.trackedAllocation.pointer));
        EXPECT_GT(JuicerTest::calls.successfulHostFrees, hostFrees);
    }

    TEST_F(PreparedRollback, PinnedScanMissKeepsFreeLoss) {
        const Input backing;
        const auto input = backing.prepared(FJ_ROUTE_NEGATIVE_PRINT, Schedule::FusedDir, true);
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Observation observation;
        observation.trackedAllocation = {.label = "frame scan error flag", .freeFault = cudaErrorContextIsDestroyed};
        JuicerTest::calls.nextScanErrorHostAllocation = cudaErrorMemoryAllocation;
        const auto result = observe(input, 1U, observation);
        EXPECT_EQ(result.status.category, FJ_STATUS_ALLOCATION_FAILURE) << diagnostic;
        EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(result.status.native_code, cudaErrorMemoryAllocation);
        EXPECT_TRUE(diagnostic.starts_with("allocate pinned scan error buffer failed")) << diagnostic;
        EXPECT_STREQ(JuicerTest::calls.lossStage, "allocate_scan_error_stage");
        ASSERT_NE(probe.resources, nullptr);
        EXPECT_TRUE(probe.resources->scanErrorBuffers.empty());
        ASSERT_NE(observation.trackedAllocation.pointer, nullptr);
        drain_loss(result, *probe.resources, probe, observation.trackedAllocation.pointer, input, 1U);
    }

    TEST_F(PreparedRollback, GrainOwnerDrainLoss) {
        const Input backing;
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        const std::array<std::uint8_t, 1> noise{0};
        input.noise = {{noise.data(), noise.size()}, 1, 1, 1, {noise.data(), noise.size()}, {noise.data(), noise.size()}, 1, 1, 1, 1};
        auto& grain = input.grain;
        grain.flags = FJ_GRAIN_ACTIVE;
        grain.recipe_hash = 91;
        grain.render_extent = grain.full_frame_extent = {0, 0, kWidth, kHeight};
        grain.pixel_size_um = frame.pixel_size_um;
        grain.pitch_px = kHeight;
        grain.sublayer_count = 1;
        grain.debug_scale = grain.size_mix_gain = grain.size_mix_scale = grain.amplitude = 1.F;
        grain.chroma_mix = grain.chroma_independent_weight = 1.F;
        grain.size_mix_weights[0] = 1.F;
        grain.wang_cell_mm = 1.F;
        std::ranges::fill(grain.density_max_cmy, 1.F);
        std::ranges::fill(grain.n_particles_cmy, 1.F);
        std::ranges::fill(grain.od_particle_cmy, 0.1F);
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Observation observation;
        observation.trackedAllocation = {.label = "STBN", .freeFault = cudaErrorContextIsDestroyed};
        observation.unavailablePlane = "Wang.lut";
        observation.failAllocationOnce = true;
        const auto result = observe(input, 1U, observation);
        EXPECT_EQ(result.status.category, FJ_STATUS_ALLOCATION_FAILURE) << diagnostic;
        EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(result.status.native_code, cudaErrorMemoryAllocation);
        EXPECT_NE(diagnostic.find("Wang.lut"), std::string::npos) << diagnostic;
        EXPECT_STREQ(JuicerTest::calls.lossStage, "ensure_grain_static_assets_uploaded");
        ASSERT_NE(probe.resources, nullptr);
        ASSERT_NE(observation.trackedAllocation.pointer, nullptr);
        probe.candidates[0] = observation.trackedAllocation.pointer;
        ASSERT_NO_FATAL_FAILURE(drain_loss(result, *probe.resources, probe, nullptr, input, 1U));
        EXPECT_EQ(probe.frees[0], 1U);
    }

    class DirRetirement : public ProductionScan {
    protected:
        using Resources = JuicerCuda::Resources;
        using Failure = JuicerCuda::Failure;
        static constexpr std::size_t kPlaneBytes = std::size_t{16} * 16 * sizeof(float);
        JuicerCuda::ResourceManager::SubmissionTransaction transaction;
        std::unique_ptr<Resources> resources;
        Failure failure;

        void SetUp() override {
            ProductionScan::SetUp();
            ASSERT_FALSE(HasFatalFailure());
            CUcontext context = nullptr;
            ASSERT_EQ(cuCtxGetCurrent(&context), CUDA_SUCCESS);
            ASSERT_NE(context, nullptr);
            constexpr std::uint64_t epoch = 32;
            constexpr std::uint64_t cap = 16 * kPlaneBytes;
            const JuicerCuda::ResourceManager::DeviceContextKey key{0, context};
            const auto ledger = JuicerCuda::DeviceAllocationLedger::create({0, cap}, diagnostic);
            ASSERT_TRUE(ledger && ledger->bind_or_validate_cap(cap, diagnostic)) << diagnostic;
            resources = std::make_unique<Resources>(key, epoch, ledger);
            transaction.active = true;
            transaction.leaseGeneration = 1;
            transaction.contextEpoch = epoch;
            transaction.snapshot.deviceContextKey = key;
            transaction.snapshot.contextEpoch = epoch;
            ASSERT_TRUE(JuicerCuda::acquire_retained_frame_scratch_lease(*resources, transaction.leaseGeneration, stream, failure))
                << failure.diagnostic;
        }

        void TearDown() override {
            if (resources) {
                if (resources->retainedScratchLeaseGeneration != 0) {
                    EXPECT_TRUE(JuicerCuda::release_retained_frame_scratch_lease(*resources, transaction.leaseGeneration, failure))
                        << failure.diagnostic;
                }
                EXPECT_TRUE(JuicerCuda::drain_for_context_retire(*resources, failure)) << failure.diagnostic;
                EXPECT_EQ(resources->deviceLedger->snapshot().chargedBytes, 0U);
                resources.reset();
            }
            ProductionScan::TearDown();
        }
    };

    TEST_F(DirRetirement, AllocationErrorsStayDistinct) {
        using namespace JuicerCuda;
        using namespace JuicerCuda::ResourceManager;
        constexpr ActiveDirScratch::Layout roles{Spektrafilm::DirScratchTier::Tier2, {3, 3, 3, 3}};
        const auto dir = ActiveDirScratch::create(1, roles, roles);
        ASSERT_TRUE(dir);
        ScratchRequestAttachments attachments;
        attachments.needSharedTmp = true;
        const auto request = make_scratch_request_descriptor({16, 16}, *dir, attachments);
        ASSERT_TRUE(request);
        auto& root = *resources;

        struct RuntimeErrors {
            cudaError_t peek;
            cudaError_t distinct;
            cudaError_t rollback = cudaSuccess;
        };
        constexpr std::array cases{
            RuntimeErrors{cudaErrorMemoryAllocation, cudaErrorInvalidValue},
            RuntimeErrors{cudaErrorMemoryAllocation, cudaErrorContextIsDestroyed},
            RuntimeErrors{cudaErrorLaunchFailure, cudaErrorLaunchFailure},
            RuntimeErrors{cudaErrorMemoryAllocation, cudaErrorLaunchFailure, cudaErrorInvalidValue},
            RuntimeErrors{cudaErrorMemoryAllocation, cudaErrorLaunchFailure, cudaErrorContextIsDestroyed}};
        for (const auto [peek, distinct, rollback] : cases) {
            SCOPED_TRACE(testing::Message() << "peek=" << peek << " distinct=" << distinct << " rollback=" << rollback);
            const bool allocationLoss = distinct == cudaErrorContextIsDestroyed;
            JuicerTest::DirObservation observation;
            observation.trackedAllocation = {.label = "spatial DIR rawCorrectionY", .freeFault = rollback};
            JuicerTest::TrackedAllocationFailure script{
                "spatial DIR rawCorrectionM", peek, distinct, &root};
            JuicerTest::dirObservation = &observation;
            JuicerTest::trackedAllocationFailure = &script;
            SpatialDirRawPair raw;
            bool retry = true;
            const bool prepared = command_prepare_spatial_dir_raw_pair(transaction, root, *request, stream, raw, retry, failure);
            JuicerTest::trackedAllocationFailure = nullptr;
            JuicerTest::dirObservation = nullptr;

            EXPECT_FALSE(prepared);
            EXPECT_FALSE(retry);
            EXPECT_FALSE(allocation_capacity_exhausted(failure));
            EXPECT_EQ(failure.status.category, allocationLoss ? FJ_STATUS_ALLOCATION_FAILURE : FJ_STATUS_CUDA_FAILURE);
            EXPECT_EQ(failure.status.api, FJ_API_CUDA_RUNTIME);
            EXPECT_EQ(failure.status.native_code, allocationLoss ? cudaErrorMemoryAllocation : distinct);
            EXPECT_EQ(context_loss(failure), allocationLoss || rollback == cudaErrorContextIsDestroyed);
            if (const auto secondary = context_loss_status(failure)) {
                EXPECT_EQ(secondary->api, FJ_API_CUDA_RUNTIME);
                EXPECT_EQ(secondary->native_code, cudaErrorContextIsDestroyed);
            }
            EXPECT_EQ(script.peeks, 2U);
            EXPECT_EQ(script.allocations, 1U);
            EXPECT_EQ(script.consumes, peek == cudaErrorMemoryAllocation ? 1U : 0U);
            EXPECT_EQ(script.reservedBytes, kPlaneBytes);
            EXPECT_TRUE(script.dirUnpublished);
            EXPECT_EQ(raw.y, nullptr);
            EXPECT_EQ(raw.m, nullptr);
            EXPECT_EQ(root.spatialDirScratch, Resources::DeviceSpatialDirScratch{});
            EXPECT_EQ(root.deviceLedger->snapshot().reservedBytes, 0U);
            ASSERT_EQ(observation.trackedAllocation.count, 1U);
            if (rollback != cudaSuccess) {
                EXPECT_TRUE(failure.diagnostic.starts_with("cudaGetLastError after cudaMalloc(spatial DIR rawCorrectionM)"));
                EXPECT_NE(failure.diagnostic.find("rollback failed: CUDA device buffer free failed (API " +
                                                  std::to_string(FJ_API_CUDA_RUNTIME) + ", code " +
                                                  std::to_string(rollback) + ')'),
                          std::string::npos)
                    << failure.diagnostic;
                auto* const y = observation.trackedAllocation.pointer;
                ASSERT_NE(y, nullptr);
                ASSERT_TRUE(root.deviceAllocationRecords.contains(y));
                EXPECT_EQ(root.deviceLedger->snapshot().retiringBytes, kPlaneBytes);
                EXPECT_EQ(root.deviceLedger->record_count_for_context(root.ownerContextKey, root.contextEpoch), 1U);
                GaussianObservations probe;
                const ObserveGaussians watch(probe);
                probe.candidates[0] = y;
                ASSERT_TRUE(release_retained_frame_scratch_lease(root, transaction.leaseGeneration, failure)) << failure.diagnostic;
                ASSERT_TRUE(drain_for_context_retire(root, failure)) << failure.diagnostic;
                EXPECT_EQ(probe.frees[0], 1U);
                ASSERT_TRUE(acquire_retained_frame_scratch_lease(root, transaction.leaseGeneration, stream, failure)) << failure.diagnostic;
            }
            EXPECT_TRUE(root.deviceAllocationRecords.empty());
            EXPECT_EQ(root.deviceLedger->snapshot().chargedBytes, 0U);
        }
    }

    TEST_F(DirRetirement, UploadRelockKeepsRetirementLoss) {
        using namespace JuicerCuda;
        auto& root = *resources;
        for (const bool copyFails : {false, true}) {
            SCOPED_TRACE(copyFails);
            cudaEvent_t event = nullptr;
            ASSERT_EQ(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), cudaSuccess);
            std::unique_lock lock(root.m);
            auto& retired = root.retireQueue.emplace_back();
            retired.kind = Resources::RetireKind::EventOnly;
            std::destroy_at(&retired.completion);
            std::construct_at(&retired.completion, event);
            JuicerTest::calls.nextDestroyEvent = cudaErrorContextIsDestroyed;
            JuicerTest::calls.nextCopy = copyFails ? cudaErrorInvalidValue : cudaSuccess;
            void* uploaded = nullptr;
            const float sample = 0.5F;
            EXPECT_FALSE(alloc_and_upload_bytes_locked(root, uploaded, &sample, sizeof(sample), stream, &lock, {"test", "test upload"}, failure));
            EXPECT_TRUE(lock.owns_lock());
            EXPECT_EQ(uploaded, nullptr);
            EXPECT_EQ(failure.status.category, copyFails ? FJ_STATUS_CUDA_FAILURE : FJ_STATUS_CONTEXT_LOSS);
            EXPECT_EQ(failure.status.api, FJ_API_CUDA_RUNTIME);
            EXPECT_EQ(failure.status.native_code, copyFails ? cudaErrorInvalidValue : cudaErrorContextIsDestroyed);
            ASSERT_TRUE(context_loss_status(failure));
            EXPECT_EQ(context_loss_status(failure)->native_code, cudaErrorContextIsDestroyed);
            ASSERT_EQ(root.retireQueue.size(), 1U);
            EXPECT_EQ(root.retireQueue.front().completion.get(), event);
            EXPECT_TRUE(root.deviceAllocationRecords.empty());
            lock.unlock();
            std::size_t reclaimedBytes = 0;
            ASSERT_TRUE(reap_retired_allocations(root, reclaimedBytes, failure)) << failure.diagnostic;
            EXPECT_EQ(reclaimedBytes, 0U);
            EXPECT_TRUE(root.retireQueue.empty());
        }
    }

    TEST_F(DirRetirement, FailedRetirementBlocksAdmission) {
        using namespace JuicerCuda;
        using namespace JuicerCuda::ResourceManager;
        constexpr ActiveDirScratch::Layout roles{Spektrafilm::DirScratchTier::Tier2, {3, 3, 3, 3}};
        const auto dir = ActiveDirScratch::create(1, roles, roles);
        ASSERT_TRUE(dir);
        ScratchRequestAttachments attachments;
        attachments.needSharedTmp = true;
        const auto request = make_scratch_request_descriptor({16, 16}, *dir, attachments);
        ASSERT_TRUE(request);
        auto& root = *resources;

        for (const bool progress : {false, true}) {
            SCOPED_TRACE(progress);
            void* faulted = nullptr;
            ASSERT_TRUE(allocate_owned_device(root, &faulted, kPlaneBytes, "older scratch", failure));
            void* other = nullptr;
            if (progress) {
                ASSERT_TRUE(allocate_owned_device(root, &other, kPlaneBytes, "other older scratch", failure));
                auto* otherPlane = static_cast<float*>(other);
                std::unique_lock lock(root.m);
                ASSERT_TRUE(retire_leased_scratch_plane(root, lock, otherPlane, kPlaneBytes, stream, "other older scratch", failure));
            }
            cudaEvent_t event = nullptr;
            {
                auto* faultedPlane = static_cast<float*>(faulted);
                std::unique_lock lock(root.m);
                ASSERT_TRUE(retire_leased_scratch_plane(root, lock, faultedPlane, kPlaneBytes, stream, "older scratch", failure));
                event = root.retireQueue.back().completion.get();
            }
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(root.retireScratchBytes, (progress ? 2 : 1) * kPlaneBytes);
            JuicerTest::calls.queryFaultEvent = event;
            JuicerTest::calls.nextQuery = cudaErrorContextIsDestroyed;
            JuicerTest::DirObservation observation;
            observation.unavailablePlane = "spatial DIR rawCorrectionM";
            observation.failAllocationOnce = true;
            JuicerTest::dirObservation = &observation;
            SpatialDirRawPair raw;
            bool retry = true;
            const bool admitted = progress ? command_ensure_spatial_dir_scratch(transaction, root, *request, stream, {}, retry, failure)
                                           : command_prepare_spatial_dir_raw_pair(transaction, root, *request, stream, raw, retry, failure);
            JuicerTest::dirObservation = nullptr;
            EXPECT_FALSE(admitted);
            EXPECT_FALSE(retry);
            EXPECT_TRUE(context_loss(failure));
            EXPECT_EQ(failure.status.api, FJ_API_CUDA_RUNTIME);
            EXPECT_EQ(failure.status.native_code, cudaErrorContextIsDestroyed);
            EXPECT_EQ(observation.failedAllocations, 1U);
            EXPECT_EQ(observation.rawAllocations, 1U);
            EXPECT_EQ(root.spatialDirScratch.rawCorrectionY, nullptr);
            EXPECT_EQ(root.spatialDirScratch.rawCorrectionM, nullptr);
            ASSERT_EQ(root.retireQueue.size(), 1U);
            EXPECT_EQ(root.retireQueue.front().deviceBuffer.get(), faulted);
            EXPECT_EQ(root.retireScratchBytes, kPlaneBytes);
            EXPECT_EQ(root.deviceLedger->snapshot().chargedBytes, kPlaneBytes);
            std::size_t reclaimed = 0;
            ASSERT_TRUE(reap_retired_allocations(root, reclaimed, failure)) << failure.diagnostic;
            EXPECT_EQ(reclaimed, kPlaneBytes);
        }
    }

    TEST_F(DirRetirement, ReclaimReportsFrameUseErrors) {
        using namespace JuicerCuda;
        auto& root = *resources;
        std::size_t reclaimed = 0;
        ASSERT_TRUE(record_frame_use_event(root, stream, "Gaussian frame use", failure).succeeded());
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        JuicerTest::calls.queryFaultEvent = root.pendingFrameUseEvents.back().event.get();
        JuicerTest::calls.nextQuery = cudaErrorNotReady;
        EXPECT_TRUE(reap_retired_allocations(root, reclaimed, failure));
        ASSERT_EQ(root.pendingFrameUseEvents.size(), 1U);
        JuicerTest::calls.nextQuery = cudaErrorContextIsDestroyed;
        EXPECT_FALSE(reap_retired_allocations(root, reclaimed, failure));
        EXPECT_TRUE(context_loss(failure));
        EXPECT_EQ(failure.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(failure.status.native_code, cudaErrorContextIsDestroyed);
        ASSERT_EQ(root.pendingFrameUseEvents.size(), 1U);
        EXPECT_TRUE(reap_retired_allocations(root, reclaimed, failure));
        EXPECT_TRUE(root.pendingFrameUseEvents.empty());

        JuicerTest::calls.nextRecord = cudaErrorInvalidResourceHandle;
        JuicerTest::calls.nextDestroyEvent = cudaErrorInvalidValue;
        EXPECT_FALSE(record_frame_use_event(root, stream, "Gaussian frame use", failure).succeeded());
        ASSERT_EQ(root.pendingFrameUseEvents.size(), 1U);
        EXPECT_FALSE(root.pendingFrameUseEvents.back().recorded);
        JuicerTest::calls.nextDestroyEvent = cudaErrorContextIsDestroyed;
        EXPECT_FALSE(reap_retired_allocations(root, reclaimed, failure));
        EXPECT_TRUE(context_loss(failure));
        EXPECT_EQ(failure.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(failure.status.native_code, cudaErrorContextIsDestroyed);
        ASSERT_EQ(root.pendingFrameUseEvents.size(), 1U);
        EXPECT_TRUE(reap_retired_allocations(root, reclaimed, failure));
        EXPECT_TRUE(root.pendingFrameUseEvents.empty());
    }

    TEST_F(DirRetirement, FailedRetirementKeepsPlaneAndEvent) {
        using namespace JuicerCuda;
        auto& root = *resources;
        void* allocation = nullptr;
        ASSERT_TRUE(allocate_owned_device(root, &allocation, kPlaneBytes, "leased DIR scratch", failure));
        auto* plane = static_cast<float*>(allocation);
        {
            std::unique_lock lock(root.m);
            JuicerTest::calls.nextRecord = cudaErrorInvalidResourceHandle;
            JuicerTest::calls.nextDestroyEvent = cudaErrorContextIsDestroyed;
            EXPECT_FALSE(retire_leased_scratch_plane(root, lock, plane, kPlaneBytes, stream, "leased DIR scratch", failure));
            EXPECT_EQ(failure.status.api, FJ_API_CUDA_RUNTIME);
            EXPECT_EQ(failure.status.native_code, cudaErrorInvalidResourceHandle);
            EXPECT_TRUE(context_loss(failure));
            EXPECT_EQ(plane, allocation);
            ASSERT_EQ(root.retireQueue.size(), 1U);
            EXPECT_EQ(root.retireQueue.front().kind, Resources::RetireKind::EventOnly);
            EXPECT_FALSE(root.retireQueue.front().completionRecorded);
            EXPECT_TRUE(root.deviceAllocationRecords.contains(allocation));
        }
        std::size_t reclaimed = 0;
        const auto destroys = JuicerTest::calls.successfulEventDestroys;
        EXPECT_TRUE(reap_retired_allocations(root, reclaimed, failure)) << failure.diagnostic;
        EXPECT_EQ(JuicerTest::calls.successfulEventDestroys, destroys + 1);
        EXPECT_EQ(reclaimed, 0U);
        EXPECT_TRUE(root.retireQueue.empty());
        EXPECT_TRUE(free_owned_device(root, plane, failure)) << failure.diagnostic;
    }

    TEST_F(DirRetirement, LedgerRollbackAllowsAddressReuse) {
        using namespace JuicerCuda;
        auto& root = *resources;
        JuicerTest::ReissuedDeviceAddress address;
        JuicerTest::DirObservation observation;
        const auto stopModel = [](JuicerTest::ReissuedDeviceAddress*) {
            JuicerTest::reissuedDeviceAddress = nullptr;
            JuicerTest::dirObservation = nullptr;
        };
        const std::unique_ptr<JuicerTest::ReissuedDeviceAddress, decltype(stopModel)> model(&address, stopModel);
        JuicerTest::reissuedDeviceAddress = &address;
        JuicerTest::dirObservation = &observation;
        void* original = nullptr;
        ASSERT_TRUE(allocate_owned_device(root, &original, kPlaneBytes, "original DIR scratch", failure));
        observation.cLedgerReleasePending = true;
        {
            std::unique_lock lock(root.m);
            EXPECT_FALSE(free_unpublished_scratch_plane(root, lock, static_cast<float*>(original), failure));
            EXPECT_EQ(failure.status.category, FJ_STATUS_INTERNAL_FAILURE);
            EXPECT_EQ(address.frees, 1U);
            EXPECT_FALSE(root.deviceAllocationRecords.contains(original));
            ASSERT_EQ(root.retireQueue.size(), 1U);
            EXPECT_EQ(root.retireQueue.front().deviceBuffer.get(), nullptr);
            EXPECT_EQ(root.deviceLedger->record_count_for_context(root.ownerContextKey, root.contextEpoch), 1U);
        }
        void* replacement = nullptr;
        ASSERT_TRUE(allocate_owned_device(root, &replacement, kPlaneBytes, "replacement DIR scratch", failure)) << failure.diagnostic;
        EXPECT_EQ(replacement, original);
        std::size_t reclaimed = 0;
        ASSERT_TRUE(reap_retired_allocations(root, reclaimed, failure)) << failure.diagnostic;
        EXPECT_EQ(reclaimed, kPlaneBytes);
        EXPECT_EQ(address.frees, 1U);
        EXPECT_EQ(root.deviceAllocationRecords.at(replacement).get(), replacement);
        EXPECT_EQ(root.deviceLedger->record_count_for_context(root.ownerContextKey, root.contextEpoch), 1U);
        ASSERT_TRUE(free_owned_device(root, replacement, failure)) << failure.diagnostic;
        EXPECT_EQ(address.allocations, 2U);
        EXPECT_EQ(address.frees, 2U);
        EXPECT_EQ(root.deviceLedger->record_count_for_context(root.ownerContextKey, root.contextEpoch), 0U);
    }

    TEST_F(DirLayouts, PlaneCRollbackStopsAdmission) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        for (const auto& [primary, fault] : {std::pair{cudaErrorMemoryAllocation, cudaErrorMemoryAllocation},
                                             std::pair{cudaErrorMemoryAllocation, cudaErrorContextIsDestroyed},
                                             std::pair{cudaErrorMemoryAllocation, cudaSuccess},
                                             std::pair{cudaErrorContextIsDestroyed, cudaErrorInvalidValue}}) {
            SCOPED_TRACE(static_cast<int>(primary));
            SCOPED_TRACE(static_cast<int>(fault));
            ASSERT_NO_FATAL_FAILURE(new_owner());
            GaussianObservations probe;
            const ObserveGaussians watch(probe);
            Observation observation;
            observation.unavailablePlane = "spatial DIR logRawB";
            observation.failAllocationOnce = true;
            observation.allocationError = primary;
            observation.rollbackFreeFault = fault;
            observation.rejectCLedgerRelease = fault == cudaSuccess;
            const auto failed = observe(prepared(reference, true, observation), observation);
            EXPECT_EQ(failed.status.category, fault == cudaSuccess ? FJ_STATUS_INTERNAL_FAILURE : fault == cudaErrorContextIsDestroyed ? FJ_STATUS_CONTEXT_LOSS
                                                                                                                                       : FJ_STATUS_CUDA_FAILURE)
                << diagnostic;
            EXPECT_EQ(failed.status.api, fault == cudaSuccess ? FJ_API_NONE : FJ_API_CUDA_RUNTIME);
            EXPECT_EQ(failed.status.native_code, static_cast<int>(fault));
            const bool loss = primary == cudaErrorContextIsDestroyed || fault == cudaErrorContextIsDestroyed;
            EXPECT_EQ((failed.flags & FJ_RENDER_CONTEXT_LOSS_PENDING) != 0, loss);
            EXPECT_EQ(observation.failedAllocations, 1U);
            EXPECT_EQ(observation.rawAllocations, 3U);
            EXPECT_EQ(observation.reclaimsAfterFault, 0U);
            EXPECT_EQ(observation.builds, 0U);
            ASSERT_NE(observation.tempC, nullptr);
            ASSERT_NE(probe.resources, nullptr);
            EXPECT_EQ(probe.resources->spatialDirScratch.filterTempC, nullptr);
            const auto ledger = probe.resources->deviceLedger;
            const auto key = probe.resources->ownerContextKey;
            const auto epoch = probe.resources->contextEpoch;
            const auto planeBytes = static_cast<std::uint64_t>(frame.full_frame_extent.x2 - frame.full_frame_extent.x1) *
                                    (frame.full_frame_extent.y2 - frame.full_frame_extent.y1) * sizeof(float);
            // Abort can reap the ledger-only reservation without another free.
            EXPECT_EQ(ledger->snapshot().retiringBytes, fault == cudaSuccess ? 0U : planeBytes);
            JuicerTest::dirObservation = &observation;
            const auto drained = fj_cuda_shutdown(owner, nullptr);
            JuicerTest::dirObservation = nullptr;
            EXPECT_EQ(drained.category, FJ_STATUS_SUCCESS);
            EXPECT_EQ(observation.cFrees, 1U);
            EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
        }
    }

    TEST_F(DirLayouts, FailedRefillKeepsAdmittedPlanes) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Observation twoTemp;
        twoTemp.unavailablePlane = "spatial DIR filterTempC";
        ASSERT_EQ(observe(blurred_print(reference, twoTemp), twoTemp).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(twoTemp.availableTempPlanes, 2);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_NE(probe.resources, nullptr);
        const auto* const filtered = probe.resources->spatialDirScratch.filteredCorrectionC;
        ASSERT_NE(filtered, nullptr);

        Observation refill;
        refill.unavailablePlane = "spatial DIR logRawB";
        refill.failAllocationOnce = true;
        refill.rollbackFreeFault = cudaErrorMemoryAllocation;
        // Use the same command under a lease to isolate retained refill from
        // the frame checkpoint, which may retire an incompatible earlier tier.
        using namespace JuicerCuda::ResourceManager;
        auto& root = *probe.resources;
        SubmissionTransaction transaction;
        transaction.active = true;
        transaction.leaseGeneration = 33;
        transaction.contextEpoch = root.contextEpoch;
        transaction.snapshot.deviceContextKey = root.ownerContextKey;
        transaction.snapshot.contextEpoch = root.contextEpoch;
        JuicerCuda::Failure failure;
        ASSERT_TRUE(JuicerCuda::acquire_retained_frame_scratch_lease(root, transaction.leaseGeneration, stream, failure));
        const ActiveDirScratch::Layout roles{Spektrafilm::DirScratchTier::Tier2, {3, 3, 3, 3}};
        const auto dir = ActiveDirScratch::create(1, roles, roles);
        ASSERT_TRUE(dir);
        ScratchRequestAttachments attachments;
        attachments.needSharedTmp = true;
        const auto request = make_scratch_request_descriptor({root.spatialDirScratch.width, root.spatialDirScratch.height}, *dir, attachments);
        ASSERT_TRUE(request);
        bool canRetry = true;
        JuicerTest::dirObservation = &refill;
        const auto admitted = command_ensure_spatial_dir_scratch(transaction, root, *request, stream, {}, canRetry, failure);
        JuicerTest::dirObservation = nullptr;
        EXPECT_FALSE(admitted);
        EXPECT_FALSE(canRetry);
        EXPECT_EQ(failure.status.category, FJ_STATUS_CUDA_FAILURE) << failure.diagnostic;
        EXPECT_EQ(failure.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(failure.status.native_code, cudaErrorMemoryAllocation);
        EXPECT_EQ(refill.failedAllocations, 1U);
        EXPECT_EQ(refill.rawAllocations, 0U);
        EXPECT_EQ(refill.reclaimsAfterFault, 0U);
        EXPECT_EQ(refill.builds, 0U);
        EXPECT_EQ(refill.scannerViews, 0U);
        EXPECT_EQ(probe.resources->spatialDirScratch.filteredCorrectionC, filtered);
        EXPECT_EQ(probe.resources->spatialDirScratch.filterTempC, nullptr);
        EXPECT_GT(probe.resources->deviceLedger->snapshot().retiringBytes, 0U);
        ASSERT_TRUE(JuicerCuda::release_retained_frame_scratch_lease(root, transaction.leaseGeneration, failure));
        JuicerTest::dirObservation = &refill;
        const auto drained = fj_cuda_shutdown(owner, nullptr);
        JuicerTest::dirObservation = nullptr;
        EXPECT_EQ(drained.category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(refill.cFrees, 1U);
    }

    TEST_F(DirLayouts, PendingHalationStreamsDir) {
        using namespace JuicerCuda;
        using Tier = Spektrafilm::DirScratchTier;
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        frame.session_seed = 0x984f2b76;
        const auto grain = test_grain_v2();
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Words baseline{};
        unsigned dedicatedMisses = 0;
        for (const bool dedicated : {true, false}) {
            SCOPED_TRACE(dedicated);
            ASSERT_NO_FATAL_FAILURE(new_owner());
            probe.resources = nullptr;
            Observation primer;
            primer.unavailablePlane = "spatial DIR logRawB";
            primer.useNonIdentityGaussian = true;
            auto input = blurred_print(reference, primer);
            input.film_grain = &grain;
            input.optics = halation_dir_input(backing).optics;
            input.optics.full_frame = input.spatial_dir.full_frame_extent;
            ASSERT_EQ(observe(input, primer).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_NE(probe.resources, nullptr);
            auto& root = *probe.resources;
            const auto ledger = root.deviceLedger;
            const auto key = root.ownerContextKey;
            const auto epoch = root.contextEpoch;
            auto& dir = root.spatialDirScratch;
            ASSERT_NE(dir.rawCorrectionY, nullptr);
            ASSERT_NE(dir.rawCorrectionM, nullptr);
            ASSERT_NE(dir.rawCorrectionC, nullptr);
            Failure failure;
            std::size_t reaped = 0;
            ASSERT_TRUE(reap_retired_allocations(root, reaped, failure)) << failure.diagnostic;
            ASSERT_NO_FATAL_FAILURE(reset());
            Observation observation;
            observation.unavailablePlane = "spatial DIR rawCorrectionC";
            observation.dedicatedGlareBlur = dedicated;
            observation.useNonIdentityGaussian = true;
            observation.boundary = primer.boundary;
            observation.rawY = dir.rawCorrectionY;
            observation.rawM = dir.rawCorrectionM;
            const auto planeElements = reference.at("width").get<std::size_t>() * reference.at("height").get<std::size_t>();
            struct PendingHalation {
                StreamWork work;
                Observation& observation;
                Resources& root;
                std::size_t planeBytes;
                bool sawMRetiring = false;
            } pending{{}, observation, root, planeElements * sizeof(float)};
            pending.work.stream = stream;
            observation.pendingHalation = &pending;
            observation.onHalationCarrierAllocation = [](void* user) {
                auto& pending = *static_cast<PendingHalation*>(user);
                auto& scratch = pending.root.spatialDirScratch;
                ASSERT_EQ(scratch.rawCorrectionY, pending.observation.rawY);
                ASSERT_EQ(scratch.rawCorrectionM, pending.observation.rawM);
                EXPECT_EQ(scratch.logRawB, nullptr);
                EXPECT_EQ(scratch.logRawG, nullptr);
                EXPECT_EQ(scratch.logRawR, nullptr);
                // The early halation lease is open. Leave its Y/M and the
                // filtered backing in place so the C misses require no
                // synchronous cudaFree of unpublished DIR allocations.
                for (auto** plane : {&scratch.rawCorrectionC, &scratch.filterTempM, &scratch.filterTempC}) {
                    ASSERT_NE(*plane, nullptr);
                    Failure failure;
                    ASSERT_TRUE(free_owned_device(pending.root, *plane, failure)) << failure.diagnostic;
                    *plane = nullptr;
                }
                if (!pending.observation.dedicatedGlareBlur) {
                    auto& work = pending.work;
                    work.queued = cudaLaunchHostFunc(work.stream, StreamWork::finish, &work) == cudaSuccess;
                    EXPECT_TRUE(work.queued);
                }
            };
            if (!dedicated) {
                observation.onDirCapacityMiss = [](void* user) {
                    auto& pending = *static_cast<PendingHalation*>(user);
                    auto& work = pending.work;
                    const auto& observation = pending.observation;
                    if (observation.failedAllocations == 1) {
                        ASSERT_TRUE(work.queued);
                        ASSERT_TRUE(work.wait_until_entered());
                    }
                    EXPECT_EQ(cudaStreamQuery(work.stream), cudaErrorNotReady);
                    EXPECT_FALSE(work.timedOut.load());
                    EXPECT_EQ(pending.root.spatialDirScratch.rawCorrectionY, observation.rawY);
                    EXPECT_EQ(pending.root.spatialDirScratch.rawCorrectionM, observation.rawM);
                    EXPECT_EQ(observation.mFrees, 0U);
                    const std::lock_guard lock(pending.root.deviceAllocationRecordsMutex);
                    const auto record = pending.root.deviceAllocationRecords.find(pending.root.spatialDirScratch.rawCorrectionM);
                    ASSERT_NE(record, pending.root.deviceAllocationRecords.end());
                    EXPECT_EQ(record->second.state(), DeviceReservationState::Committed);
                    EXPECT_EQ(record->second.bytes(), pending.planeBytes);
                };
                observation.onDirBuildScratch = [](void* user) {
                    auto& pending = *static_cast<PendingHalation*>(user);
                    const auto& observation = pending.observation;
                    const auto& scratch = observation.buildScratch;
                    EXPECT_EQ(scratch.rawCorrectionY, observation.rawY);
                    EXPECT_EQ(scratch.rawCorrectionM, nullptr);
                    EXPECT_EQ(pending.root.spatialDirScratch.rawCorrectionM, nullptr);
                    EXPECT_EQ(scratch.rawCorrectionC, nullptr);
                    EXPECT_NE(scratch.filterTemp, nullptr);
                    EXPECT_EQ(scratch.filterTempM, nullptr);
                    EXPECT_EQ(scratch.filterTempC, nullptr);
                    const auto retired = std::ranges::find_if(pending.root.retireQueue, [&](const auto& entry) {
                        return entry.deviceBuffer.get() == observation.rawM;
                    });
                    if (retired != pending.root.retireQueue.end()) {
                        pending.sawMRetiring = true;
                        EXPECT_EQ(retired->deviceBuffer.state(), DeviceReservationState::Retiring);
                        EXPECT_EQ(retired->bytes, pending.planeBytes);
                        EXPECT_TRUE(retired->completionRecorded);
                        EXPECT_EQ(cudaEventQuery(retired->completion.get()), cudaErrorNotReady);
                        const auto charge = pending.root.deviceLedger->snapshot();
                        EXPECT_GE(charge.retiringBytes, pending.planeBytes);
                        EXPECT_EQ(charge.chargedBytes, charge.committedBytes + charge.retiringBytes + charge.reservedBytes);
                    }
                    EXPECT_EQ(observation.mFrees, 0U);
                    pending.work.release();
                };
            }
            const auto result = observe(input, observation);
            pending.work.release();
            ASSERT_EQ(result.status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(probe.resources, &root);
            ASSERT_NE(observation.rawY, nullptr);
            ASSERT_NE(observation.rawM, nullptr);
            EXPECT_NE(observation.rawY, observation.rawM);
            EXPECT_EQ(observation.halationFilterAllocations, 0U);
            EXPECT_EQ(observation.rawAllocations, 0U);
            EXPECT_GT(observation.failedAllocations, 1U);
            EXPECT_EQ(observation.retirementRejections, 0U);
            check_dir_layout(observation, Tier::Tier1IChannels, 1, 1, 0);
            ASSERT_NO_FATAL_FAILURE(check_glare_binding(observation, root, true));

            Words words{};
            ASSERT_NO_FATAL_FAILURE(read_pixels(words));
            if (dedicated) {
                baseline = words;
                dedicatedMisses = observation.failedAllocations;
            } else {
                EXPECT_EQ(observation.failedAllocations, dedicatedMisses);
                EXPECT_EQ(words, baseline);
                EXPECT_TRUE(pending.sawMRetiring);
                EXPECT_TRUE(pending.work.finished.load());
                EXPECT_FALSE(pending.work.timedOut.load());
            }
            std::vector<float> glareHorizontal(planeElements);
            ASSERT_EQ(cudaMemcpy(glareHorizontal.data(), observation.glareBlur, planeElements * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            const auto [low, high] = std::ranges::minmax_element(glareHorizontal);
            EXPECT_LT(*low, *high);
            JuicerTest::dirObservation = &observation;
            const auto drained = fj_cuda_shutdown(owner, nullptr);
            JuicerTest::dirObservation = nullptr;
            ASSERT_EQ(drained.category, FJ_STATUS_SUCCESS);
            EXPECT_EQ(observation.mFrees, 1U);
            EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
            EXPECT_EQ(ledger->snapshot().chargedBytes, 0U);
            if (!dedicated) {
                std::printf("Pending halation through %u capacity misses, then streamed DIR, dedicated glare, one M free and exact-context drain\n",
                            observation.failedAllocations);
            }
        }
    }

    TEST_F(DirLayouts, FailedDirReservationKeepsPlaneM) {
        const auto& reference = fixture.at("cases").at(0);
        ASSERT_NO_FATAL_FAILURE(set_frame(reference));
        GaussianObservations probe;
        const ObserveGaussians watch(probe);
        Observation observation;
        // Halation can borrow Y/M early. All three-raw DIR candidates then miss C.
        observation.unavailablePlane = "spatial DIR rawCorrectionC";
        observation.rejectMRetirement = true;
        StreamWork work;
        work.stream = stream;
        observation.beforeMRetirement = [](void* user) {
            auto& pending = *static_cast<StreamWork*>(user);
            pending.queued = cudaLaunchHostFunc(pending.stream, StreamWork::finish, &pending) == cudaSuccess;
        };
        observation.retirementUser = &work;
        auto input = blurred_print(reference, observation);
        input.optics = halation_dir_input(backing).optics;
        input.optics.full_frame = input.spatial_dir.full_frame_extent;
        const auto failed = observe(input, observation);
        EXPECT_EQ(failed.status.category, FJ_STATUS_ALLOCATION_FAILURE) << diagnostic;
        EXPECT_EQ(failed.status.api, FJ_API_NONE);
        EXPECT_EQ(failed.status.native_code, 0);
        EXPECT_EQ(observation.retirementRejections, 1U);
        EXPECT_EQ(observation.reclaimsAfterFault, 0U);
        EXPECT_EQ(observation.builds, 0U);
        ASSERT_TRUE(work.queued);
        ASSERT_TRUE(work.wait_until_entered());
        ASSERT_FALSE(work.finished.load());
        ASSERT_NE(probe.resources, nullptr);
        auto& root = *probe.resources;
        const auto ledger = root.deviceLedger;
        const auto key = root.ownerContextKey;
        const auto epoch = root.contextEpoch;
        auto* const rawM = root.spatialDirScratch.rawCorrectionM;
        ASSERT_NE(rawM, nullptr);
        EXPECT_EQ(rawM, observation.rawM);
        EXPECT_EQ(observation.mFrees, 0U);
        ASSERT_FALSE(root.pendingFrameUseEvents.empty());
        EXPECT_EQ(cudaEventQuery(root.pendingFrameUseEvents.back().event.get()), cudaErrorNotReady);
        {
            const std::lock_guard lock(root.deviceAllocationRecordsMutex);
            EXPECT_EQ(root.deviceAllocationRecords.at(rawM).state(), JuicerCuda::DeviceReservationState::Committed);
        }
        work.release();
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        JuicerTest::dirObservation = &observation;
        const auto drained = fj_cuda_shutdown(owner, nullptr);
        JuicerTest::dirObservation = nullptr;
        ASSERT_EQ(drained.category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(observation.mFrees, 1U);
        EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
    }

    TEST_F(ProductionScan, HalationAbortFencesBorrowedScratch) {
        const Input backing;
        const auto input = halation_dir_input(backing);
        GaussianObservations probe;
        const ObserveGaussians observe(probe);
        ASSERT_EQ(render(input, 1).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_NE(probe.resources, nullptr);
        auto& resources = *probe.resources;
        const auto* const rawY = resources.spatialDirScratch.rawCorrectionY;
        const auto* const rawM = resources.spatialDirScratch.rawCorrectionM;
        ASSERT_NE(rawY, nullptr);
        ASSERT_NE(rawM, nullptr);
        ASSERT_NE(rawY, rawM);

        StreamWork work;
        work.stream = stream;
        work.cancel = true;
        const auto result = render(input, 2, {StreamWork::before_scan, &work});
        ASSERT_EQ(result.status.category, FJ_STATUS_CANCELLED) << diagnostic;
        ASSERT_EQ(work.queries, 3U);
        ASSERT_TRUE(work.queued);
        ASSERT_TRUE(work.wait_until_entered());
        ASSERT_FALSE(work.finished.load());
        ASSERT_FALSE(work.timedOut.load());
        ASSERT_FALSE(resources.pendingFrameUseEvents.empty());
        const auto& use = resources.pendingFrameUseEvents.back();
        ASSERT_TRUE(use.recorded);
        EXPECT_EQ(cudaEventQuery(use.event.get()), cudaErrorNotReady);
        EXPECT_EQ(resources.retainedScratchLeaseGeneration, 0U);
        EXPECT_EQ(resources.spatialDirScratch.rawCorrectionY, rawY);
        EXPECT_EQ(resources.spatialDirScratch.rawCorrectionM, rawM);

        work.release();
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(cudaEventQuery(use.event.get()), cudaSuccess);
        const auto ledger = resources.deviceLedger;
        const auto key = resources.ownerContextKey;
        const auto epoch = resources.contextEpoch;
        ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(ledger->record_count_for_context(key, epoch), 0U);
    }

    TEST_F(ProductionScan, ScannerGaussianABAReuse) {
        const Input backing(true);
        auto a = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Planes);
        a.dir_couplers = {};
        a.spatial_dir = {};
        a.scanner_correction = {0, 1.F, 0.F, 1.F};
        auto b = a;
        b.scanner_post.hash = 21;
        b.scanner_post.lens_blur_sigma_px = 0.75F;
        const auto exposure = [](int x) {
            return x == 2 || x == 3 ? 0.65F : 0.02F;
        };
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                const auto index = static_cast<std::size_t>(y) * kPitch + static_cast<std::size_t>(x) * 4;
                std::fill_n(pixels.data() + index, 3, exposure(x));
            }
        }
        ASSERT_EQ(cudaMemcpy(source, pixels.data(), sizeof(pixels), cudaMemcpyHostToDevice), cudaSuccess);

        struct Destinations {
            std::array<cudaStream_t, 2> streams{};
            std::array<float*, 3> outputs{};
            Destinations() = default;
            Destinations(const Destinations&) = delete;
            Destinations& operator=(const Destinations&) = delete;
            ~Destinations() noexcept {
                for (auto* selected : streams) {
                    if (selected) {
                        (void)cudaStreamDestroy(selected);
                    }
                }
                for (auto* pointer : outputs) {
                    if (pointer) {
                        (void)cudaFree(pointer);
                    }
                }
            }
        } additional;
        for (auto& additionalStream : additional.streams) {
            ASSERT_EQ(cudaStreamCreateWithFlags(&additionalStream, cudaStreamNonBlocking), cudaSuccess);
        }
        for (auto& destination : additional.outputs) {
            ASSERT_EQ(cudaMalloc(&destination, sizeof(pixels)), cudaSuccess);
        }

        GaussianObservations probe;
        probe.observeOverlap = true;
        const ObserveGaussians observe(probe);
        auto disabled = a;
        disabled.scanner_post = {};
        float* const spareOutput = additional.outputs.back();
        frame.destination.address = reinterpret_cast<std::uintptr_t>(spareOutput);
        ASSERT_EQ(render(disabled, 1).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_NE(probe.resources, nullptr);
        auto& resources = *probe.resources;
        const auto aKey = (static_cast<std::uint64_t>(a.scanner_post.lens_blur_radius) << 32u) |
                          std::bit_cast<std::uint32_t>(a.scanner_post.lens_blur_sigma_px);
        ASSERT_FALSE(resources.gaussianKernelCache.contains(aKey));
        ASSERT_EQ(resources.scannerLensBlurKernel.weights, nullptr);
        ASSERT_EQ(probe.uploads, 0U);
        ASSERT_TRUE(probe.launches.empty());

        const std::array streams{stream, additional.streams[0], additional.streams[1]};
        const std::array outputs{output, additional.outputs[0], additional.outputs[1]};
        std::array<StreamWork, 2> holds;
        holds[0].stream = streams[0];
        holds[1].stream = streams[1];
        // Release both before either StreamWork destructor can wait on a
        // stream with a dependency on the other one, even on assertion failure.
        const struct ReleaseHolds {
            std::array<StreamWork, 2>& holds;
            explicit ReleaseHolds(std::array<StreamWork, 2>& work) noexcept : holds(work) {}
            ReleaseHolds(const ReleaseHolds&) = delete;
            ReleaseHolds& operator=(const ReleaseHolds&) = delete;
            ~ReleaseHolds() {
                for (auto& hold : holds) {
                    hold.release();
                }
            }
        } releaseHolds{holds};

        std::array<cudaEvent_t, 3> fences{};
        const auto checkFrameUse = [&](std::size_t index, cudaEvent_t& fence, std::size_t recordsBefore) {
            ASSERT_GT(JuicerTest::calls.eventRecords, recordsBefore);
            EXPECT_EQ(probe.launches.back().stream, streams[index]);
            EXPECT_EQ(probe.launches.back().weights, probe.candidates[index]);
            auto* const weights = static_cast<float*>(probe.candidates[index]);
            const auto allocation = resources.gaussianAllocations.find(weights);
            ASSERT_NE(allocation, resources.gaussianAllocations.end());
            fence = JuicerTest::calls.lastEvent;
            const auto& events = resources.pendingFrameUseEvents;
            const auto use = std::ranges::find_if(events, [&](const auto& pending) {
                return pending.event.get() == fence;
            });
            ASSERT_NE(use, events.end());
            EXPECT_TRUE(use->recorded);
            ASSERT_TRUE(std::ranges::any_of(use->gaussianUses, [&](const auto& lease) {
                return lease.get() == allocation->second.get();
            }));
        };
        const auto bindAndQueue = [&](std::size_t index, const auto& input, FjAbortCallback abort) {
            frame.stream = reinterpret_cast<std::uintptr_t>(streams[index]);
            frame.destination.address = reinterpret_cast<std::uintptr_t>(outputs[index]);
            const auto recordsBefore = JuicerTest::calls.eventRecords;
            ASSERT_EQ(render(input, index + 2, abort).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(probe.uploads, index + 1);
            ASSERT_EQ(probe.launches.size(), index + 1);
            ASSERT_NO_FATAL_FAILURE(checkFrameUse(index, fences[index], recordsBefore));
            EXPECT_EQ(resources.scannerLensBlurKernel.weights, probe.candidates[index]);
        };
        const auto checkPending = [&](const StreamWork& hold, std::size_t index, cudaEvent_t fence) {
            ASSERT_TRUE(hold.queued);
            ASSERT_FALSE(hold.finished.load());
            ASSERT_FALSE(hold.timedOut.load());
            ASSERT_EQ(hold.queries, 3U);
            ASSERT_EQ(cudaEventQuery(fence), cudaErrorNotReady);
            EXPECT_EQ(probe.frees[index], 0U);
        };

        ASSERT_NO_FATAL_FAILURE(bindAndQueue(0, a, {StreamWork::before_scan, &holds[0]}));
        ASSERT_TRUE(holds[0].wait_until_entered());
        std::puts("Gaussian A1: A key absent before submit, one cold upload in the held frame, fresh output");
        ASSERT_NO_FATAL_FAILURE(bindAndQueue(1, b, {StreamWork::before_scan, &holds[1]}));
        ASSERT_NO_FATAL_FAILURE(checkPending(holds[0], 0, fences[0]));
        ASSERT_NO_FATAL_FAILURE(checkPending(holds[1], 1, fences[1]));
        ASSERT_NO_FATAL_FAILURE(bindAndQueue(2, a, {}));
        ASSERT_NO_FATAL_FAILURE(checkPending(holds[0], 0, fences[0]));
        ASSERT_NO_FATAL_FAILURE(checkPending(holds[1], 1, fences[1]));
        EXPECT_EQ(cudaEventQuery(fences[2]), cudaErrorNotReady);
        EXPECT_EQ(probe.uploads, 3U);
        EXPECT_EQ(probe.resources->gaussianKernelCache.size(), 1U);
        EXPECT_EQ(probe.resources->gaussianAllocations.size(), 3U);
        EXPECT_EQ(probe.liveWeights.size(), 3U);
        for (std::size_t index = 0; index < fences.size(); ++index) {
            ASSERT_NE(fences[index], nullptr);
            for (std::size_t previous = 0; previous < index; ++previous) {
                EXPECT_NE(probe.candidates[index], probe.candidates[previous]);
                EXPECT_NE(fences[index], fences[previous]);
            }
            std::printf("Gaussian %s: scanner weights %p, last-use fence %p pending, output %p\n",
                        std::array{"A1", "B", "A2"}[index],
                        probe.candidates[index],
                        static_cast<void*>(fences[index]),
                        static_cast<void*>(outputs[index]));
        }

        const auto compareOutput = [&](float* destination, const std::array<float, 3>& taps) {
            std::array<float, kFrameWords> actual{};
            ASSERT_EQ(cudaMemcpy(actual.data(), destination, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
            for (int y = 0; y < kHeight; ++y) {
                for (int x = 0; x < kWidth; ++x) {
                    const auto pixel = static_cast<std::size_t>(y) * kPitch + static_cast<std::size_t>(x) * 4;
                    for (std::size_t channel = 0; channel < 3; ++channel) {
                        double filtered = 0.0;
                        for (std::size_t tap = 0; tap < taps.size(); ++tap) {
                            const auto density = kFilmDensity[channel] +
                                                 kFilmSlope * std::log10(243. * exposure(std::clamp(x + static_cast<int>(tap) - 1, 0, kWidth - 1)));
                            filtered += taps[tap] * (std::pow(10., -density) + 1e-10);
                        }
                        EXPECT_NEAR(actual[pixel + channel], filtered * filtered, 5e-5) << x << ' ' << y << ' ' << channel;
                    }
                    EXPECT_EQ(actual[pixel + 3], 0.18F);
                }
            }
        };
        double aEdge = 0.0;
        double bEdge = 0.0;
        for (std::size_t tap = 0; tap < kGaussianA.size(); ++tap) {
            const auto transmission = std::pow(10., -kFilmSlope * std::log10(243. * exposure(1 + static_cast<int>(tap))));
            aEdge += kGaussianA[tap] * transmission;
            bEdge += kGaussianB[tap] * transmission;
        }
        EXPECT_GT(std::abs(aEdge * aEdge - bEdge * bEdge) * std::pow(10., -2 * kFilmDensity[0]), 1e-3);

        for (auto& hold : holds) {
            hold.release();
        }
        for (std::size_t index = 0; index < streams.size(); ++index) {
            ASSERT_EQ(cudaStreamSynchronize(streams[index]), cudaSuccess);
            EXPECT_EQ(cudaEventQuery(fences[index]), cudaSuccess);
        }
        for (const auto& hold : holds) {
            ASSERT_TRUE(hold.finished.load());
            ASSERT_FALSE(hold.timedOut.load());
        }
        ASSERT_NO_FATAL_FAILURE(compareOutput(outputs[0], kGaussianA));
        ASSERT_NO_FATAL_FAILURE(compareOutput(outputs[1], kGaussianB));
        ASSERT_NO_FATAL_FAILURE(compareOutput(outputs[2], kGaussianA));
        JuicerCuda::Failure failure;
        std::size_t reclaimed = 0;
        ASSERT_TRUE(JuicerCuda::reap_retired_allocations(*probe.resources, reclaimed, failure)) << failure.diagnostic;
        EXPECT_EQ(probe.frees, (std::array<unsigned, 3>{1, 1, 0}));
        EXPECT_EQ(probe.liveWeights.size(), 1U);
        EXPECT_EQ(reclaimed, 2 * sizeof(kGaussianA));
        auto* const a2 = static_cast<float*>(probe.candidates[2]);
        frame.destination.address = reinterpret_cast<std::uintptr_t>(spareOutput);
        ASSERT_EQ(cudaMemsetAsync(spareOutput, 0xff, sizeof(pixels), streams[2]), cudaSuccess);
        ASSERT_EQ(render(a, 5).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(cudaStreamSynchronize(streams[2]), cudaSuccess);
        ASSERT_EQ(probe.launches.size(), 4U);
        ASSERT_EQ(probe.uploads, 3U);
        EXPECT_EQ(probe.launches.back().stream, streams[2]);
        EXPECT_EQ(probe.launches.back().weights, a2);
        ASSERT_NO_FATAL_FAILURE(compareOutput(spareOutput, kGaussianA));
        std::printf("Gaussian A2 fresh write: same scanner weights %p, poisoned output %p matched A after A1 and B retired\n",
                    static_cast<void*>(a2),
                    static_cast<void*>(spareOutput));

        StreamWork abortHold;
        abortHold.stream = streams[2];
        abortHold.cancel = true;
        const auto recordsBeforeAbort = JuicerTest::calls.eventRecords;
        const FjAbortCallback cancel{StreamWork::before_scan, &abortHold};
        ASSERT_EQ(render(a, 6, cancel).status.category, FJ_STATUS_CANCELLED) << diagnostic;
        ASSERT_TRUE(abortHold.wait_until_entered());
        ASSERT_EQ(probe.launches.size(), 5U);
        ASSERT_EQ(probe.uploads, 3U);
        cudaEvent_t abortFence = nullptr;
        ASSERT_NO_FATAL_FAILURE(checkFrameUse(2, abortFence, recordsBeforeAbort));
        ASSERT_NO_FATAL_FAILURE(checkPending(abortHold, 2, abortFence));

        ASSERT_EQ(render(disabled, 7).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(probe.launches.size(), 5U);
        ASSERT_EQ(resources.scannerLensBlurKernel.weights, nullptr);
        ASSERT_FALSE(resources.gaussianKernelCache.contains(aKey));
        ASSERT_TRUE(JuicerCuda::reap_retired_allocations(resources, reclaimed, failure)) << failure.diagnostic;
        ASSERT_NO_FATAL_FAILURE(checkPending(abortHold, 2, abortFence));
        ASSERT_TRUE(resources.gaussianAllocations.contains(a2));
        EXPECT_EQ(resources.gaussianAllocations.at(a2)->slots, 0U);
        ASSERT_TRUE(probe.liveWeights.contains(a2));
        EXPECT_EQ(probe.liveWeights.at(a2), sizeof(kGaussianA));
        std::printf("Gaussian A2 abort: weights %p retained without a slot by pending frame fence %p, %zu bytes after reap\n",
                    static_cast<void*>(a2),
                    static_cast<void*>(abortFence),
                    probe.liveWeights.at(a2));

        abortHold.release();
        ASSERT_EQ(cudaStreamSynchronize(streams[2]), cudaSuccess);
        ASSERT_TRUE(abortHold.finished.load());
        ASSERT_FALSE(abortHold.timedOut.load());
        ASSERT_EQ(cudaEventQuery(abortFence), cudaSuccess);
        ASSERT_TRUE(JuicerCuda::reap_retired_allocations(resources, reclaimed, failure)) << failure.diagnostic;
        EXPECT_EQ(probe.frees, (std::array<unsigned, 3>{1, 1, 1}));
        EXPECT_TRUE(resources.gaussianAllocations.empty());
        EXPECT_TRUE(probe.liveWeights.empty());
        std::puts("Gaussian A1 and B fenced and freed once; A2 freed once after deliberate abort fence completion");
    }

    TEST_F(ProductionScan, GaussianResidencyBySlot) {
        const Input backing;
        const std::array<std::uint8_t, 1> noise{0};
        GaussianObservations probe;
        const ObserveGaussians observe(probe);
        std::uint64_t id = 0;
        float* sharedGrain = nullptr;
        // Columns describe the enabled radius-one slots in the prepared host
        // input. Zero means disabled. Two grain slots intentionally share a key.
        const auto check = [&](float lens, float dirSigma, float fine, float mid, bool legacy) {
            auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Planes);
            if (lens == 0.F) {
                input.scanner_post = {};
            } else {
                input.scanner_post.lens_blur_sigma_px = lens;
                input.scanner_post.hash = 100 + id;
            }
            if (dirSigma == 0.F) {
                input.dir_couplers = {};
                input.spatial_dir = {};
            } else {
                input.spatial_dir.parts[0].sigma_px = dirSigma;
            }
            if (legacy) {
                input.noise = {{noise.data(), noise.size()}, 1, 1, 1, {noise.data(), noise.size()}, {noise.data(), noise.size()}, 1, 1, 1, 1};
                auto& grain = input.grain;
                grain.flags = FJ_GRAIN_ACTIVE | ((fine > 0.F || mid > 0.F) ? FJ_GRAIN_FULL_FRAME : 0U);
                grain.recipe_hash = 200 + id;
                grain.render_extent = grain.full_frame_extent = {0, 0, kWidth, kHeight};
                grain.pixel_size_um = frame.pixel_size_um;
                grain.pitch_px = kHeight;
                grain.sublayer_count = 1;
                grain.debug_scale = grain.size_mix_gain = grain.size_mix_scale = grain.amplitude = 1.F;
                grain.chroma_mix = grain.chroma_independent_weight = 1.F;
                grain.size_mix_weights[1] = mid > 0.F ? 0.5F : 0.F;
                grain.size_mix_weights[0] = 1.F - grain.size_mix_weights[1];
                grain.wang_cell_mm = 1.F;
                std::ranges::fill(grain.density_max_cmy, 1.F);
                std::ranges::fill(grain.n_particles_cmy, 1.F);
                std::ranges::fill(grain.od_particle_cmy, 0.1F);
                grain.correlation[0] = fine > 0.F ? FjGrainGaussian{fine, 1, 95} : FjGrainGaussian{};
                grain.correlation[1] = mid > 0.F ? FjGrainGaussian{mid, 1, 95} : FjGrainGaussian{};
            }
            const std::array expectedSlots{lens, fine, mid};
            const auto key = [](float sigma) {
                return (std::uint64_t{1} << 32u) | std::bit_cast<std::uint32_t>(sigma);
            };
            std::map<std::uint64_t, std::size_t> expectedKeys;
            for (const auto sigma : expectedSlots) {
                if (sigma > 0.F) {
                    ++expectedKeys[key(sigma)];
                }
            }
            const auto expectedBytes = expectedKeys.size() * sizeof(kGaussianA);

            ASSERT_EQ(render(input, ++id).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_NE(probe.resources, nullptr);
            auto& resources = *probe.resources;
            JuicerCuda::Failure failure;
            std::size_t reclaimed = 0;
            ASSERT_TRUE(JuicerCuda::reap_retired_allocations(resources, reclaimed, failure)) << failure.diagnostic;
            CUcontext context = nullptr;
            ASSERT_EQ(cuCtxGetCurrent(&context), CUDA_SUCCESS);
            EXPECT_EQ(resources.ownerContextKey.contextOpaque, context);
            EXPECT_FALSE(resources.contextInvalidatedByProvenLoss);
            EXPECT_TRUE(resources.pendingFrameUseEvents.empty());
            const std::array slots{resources.scannerLensBlurKernel, resources.grainBlurKernel, resources.grainBlurKernelMid};
            for (std::size_t index = 0; index < slots.size(); ++index) {
                EXPECT_EQ(slots[index].sigma, expectedSlots[index]);
                EXPECT_EQ(slots[index].radius, expectedSlots[index] > 0.F ? 1 : 0);
                EXPECT_EQ(slots[index].weights != nullptr, expectedSlots[index] > 0.F);
                if (slots[index].weights) {
                    ASSERT_TRUE(resources.gaussianKernelCache.contains(key(expectedSlots[index])));
                    EXPECT_EQ(slots[index].weights, resources.gaussianKernelCache.at(key(expectedSlots[index]))->weights);
                }
            }
            EXPECT_FALSE(resources.scannerUnsharpKernel.weights || resources.scannerGlareKernel.weights || resources.grainBlurKernelCoarse.weights);
            for (const auto& layer : resources.grainDyeKernel) {
                for (const auto& slot : layer) {
                    EXPECT_EQ(slot.weights, nullptr);
                }
            }

            std::map<std::uint64_t, std::size_t> actualKeys;
            for (const auto& [identity, allocation] : resources.gaussianKernelCache) {
                actualKeys.emplace(identity, allocation->slots);
            }
            EXPECT_EQ(actualKeys, expectedKeys);
            EXPECT_EQ(resources.gaussianAllocations.size(), expectedKeys.size());
            EXPECT_EQ(probe.liveWeights.size(), expectedKeys.size());
            std::size_t bytes = 0;
            for (const auto& [pointer, count] : probe.liveWeights) {
                ASSERT_TRUE(resources.deviceAllocationRecords.contains(pointer));
                EXPECT_EQ(resources.deviceAllocationRecords.at(pointer).bytes(), count);
                bytes += count;
            }
            EXPECT_EQ(bytes, expectedBytes);
            if (id == 1) {
                sharedGrain = resources.grainBlurKernel.weights;
                EXPECT_EQ(resources.grainBlurKernelMid.weights, sharedGrain);
            } else if (id == 2) {
                EXPECT_EQ(resources.grainBlurKernelMid.weights, sharedGrain);
            } else if (id == 3) {
                EXPECT_FALSE(probe.liveWeights.contains(sharedGrain));
            }
            std::printf("Gaussian residency row %llu: lens %.4f DIR %.4f grain %.4f/%.4f, %zu keys, %zu live coefficient bytes\n",
                        static_cast<unsigned long long>(id),
                        lens,
                        dirSigma,
                        fine,
                        mid,
                        actualKeys.size(),
                        bytes);
        };

        ASSERT_NO_FATAL_FAILURE(check(0.5F, 0.625F, 0.75F, 0.75F, true));
        ASSERT_NO_FATAL_FAILURE(check(0.5F, 0.625F, 0.F, 0.75F, true));
        ASSERT_NO_FATAL_FAILURE(check(0.5F, 0.625F, 0.F, 0.F, true));
        ASSERT_NO_FATAL_FAILURE(check(0.5F, 0.6875F, 0.75F, 0.75F, true));
        for (int index = 0; index < 16; ++index) {
            ASSERT_NO_FATAL_FAILURE(check(1.F + static_cast<float>(index) / 16.F, 0.6875F, 0.F, 0.F, false));
        }
        ASSERT_NO_FATAL_FAILURE(check(0.F, 0.6875F, 0.F, 0.F, false));
        ASSERT_NO_FATAL_FAILURE(check(0.F, 0.F, 0.F, 0.F, false));
    }

    nlohmann::json diffusion_product(std::string_view name) {
        const auto fixture = nlohmann::json::parse(std::ifstream(JUICER_DIFFUSION_FRAME_FIXTURE));
        const auto& cases = fixture.at("products");
        const auto row = std::ranges::find_if(cases, [name](const nlohmann::json& value) {
            return value.at("input").at("name").get_ref<const std::string&>() == name;
        });
        if (row == cases.end()) {
            throw std::runtime_error("missing diffusion product " + std::string(name));
        }
        return *row;
    }

    double fixture_double(const nlohmann::json& word) {
        return std::bit_cast<double>(word.get<std::uint64_t>());
    }

    void read_diffusion_stage(FjDiffusion& wire, const nlohmann::json& row, const char* stageName) {
        const auto& stage = row.at("frame").at(stageName);
        const auto& components = row.at("samples").at(0).at("components");
        const auto readLanes = [&](const char* name, std::span<double, 9> out) {
            ASSERT_EQ(components.at(name).size(), out.size());
            std::ranges::transform(components.at(name), out.begin(), fixture_double);
        };
        wire.scatter_fraction = fixture_double(stage.at("scatter"));
        wire.radius_px = stage.at("sample").at("radius").get<int>();
        ASSERT_EQ(wire.radius_px, 1);
        wire.sample_hash = stage.at("sample").at("hash").get<std::uint64_t>();
        wire.hash = stage.at("hash").get<std::uint64_t>();
        readLanes("lambda", wire.lambda_px);
        readLanes("red", wire.red_weights);
        readLanes("green", wire.green_weights);
        readLanes("blue", wire.blue_weights);
    }

    void set_camera_diffusion(FjPreparedHostData& input, FjFrame& frame) {
        const auto row = diffusion_product("product/0/family/3");
        const auto& camera = row.at("frame").at("camera");
        input.optics.flags = FJ_OPTICS_CAMERA_DIFFUSION;
        input.optics.full_frame = {0, 0, kWidth, kHeight};
        input.optics.diffusion_hash = row.at("frame").at("hash").get<std::uint64_t>();
        ASSERT_NO_FATAL_FAILURE(read_diffusion_stage(input.optics.camera, row, "camera"));
        frame.pixel_size_um = static_cast<float>(fixture_double(camera.at("sample").at("pixel")));
    }

    void prepare_enlarger(FjFrame& frame, FjAutoExposure& meter, FjPreparedHostData& input) {
        const auto row = diffusion_product("product/1/2/landscape");
        const auto& descriptor = row.at("frame");
        ASSERT_TRUE(descriptor.at("camera").is_null());
        ASSERT_EQ(descriptor.at("route").get<unsigned>(), FJ_ROUTE_NEGATIVE_PRINT);
        const auto extent = descriptor.at("extent").get<std::array<int, 4>>();
        ASSERT_EQ(extent, (std::array{0, 0, 7, 5}));
        const auto [x0, y0, width, height] = extent;
        frame.source.bounds = frame.destination.bounds = frame.render_window = frame.full_frame_extent = {x0, y0, width, height};
        frame.effects_geometry.pixel_definition = {x0, y0, width, height};
        const auto preview = JuicerCuda::make_auto_exposure_preview_descriptor({x0, y0, width, height}, {x0, y0, width, height}, {});
        meter = {frame.source.bounds, frame.source.bounds, preview.previewWidth, preview.previewHeight, 0, preview.hash};
        const auto& enlarger = descriptor.at("enlarger");
        frame.pixel_size_um = static_cast<float>(fixture_double(enlarger.at("sample").at("pixel")));
        input.dir_couplers = {};
        input.spatial_dir = {};
        input.effects = {};
        input.optics.flags = FJ_OPTICS_ENLARGER_DIFFUSION;
        input.optics.full_frame = {x0, y0, width, height};
        input.optics.diffusion_hash = descriptor.at("hash").get<std::uint64_t>();
        ASSERT_NO_FATAL_FAILURE(read_diffusion_stage(input.optics.enlarger, row, "enlarger"));
    }

    TEST_F(ProductionScan, EnlargerDiffusionRotatesPlanes) {
        Input backing(true);
        for (std::size_t k = 0; k < kSpectralSamples; ++k) {
            backing.spectralRgb[3 * k] = 0.25F;
            backing.spectralRgb[3 * k + 1] = k % 2 == 0 ? 0.5F : 0.75F;
        }
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_PRINT, Schedule::Planes);
        ASSERT_NO_FATAL_FAILURE(prepare_enlarger(frame, meter, input));
        const auto width = frame.render_window.x2;
        const auto height = frame.render_window.y2;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const auto offset = static_cast<std::size_t>(y) * kPitch + static_cast<std::size_t>(x) * 4;
                pixels[offset] = x == 3 && y == 2 ? 0.85F : 0.03F;
                pixels[offset + 1] = 0.04F * static_cast<float>(y + 1);
                pixels[offset + 2] = 0.06F * static_cast<float>(x + 1);
                pixels[offset + 3] = 0.11F * static_cast<float>(x + y);
            }
        }
        ASSERT_EQ(cudaMemcpy(source, pixels.data(), sizeof(pixels), cudaMemcpyHostToDevice), cudaSuccess);

        using JuicerTest::PrintSubmission;
        const auto area = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
        float* hostExposure = nullptr;
        ASSERT_EQ(cudaMallocHost(&hostExposure, 3 * area * sizeof(float)), cudaSuccess);
        const auto freeExposure = [this](float* host) {
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            EXPECT_EQ(cudaFreeHost(host), cudaSuccess);
        };
        const std::unique_ptr<float, decltype(freeExposure)> samples(hostExposure, freeExposure);
        std::fill_n(samples.get(), 3 * area, std::numeric_limits<float>::quiet_NaN());
        JuicerTest::PrintLaunches active;
        active.exposureSamples = samples.get();
        active.width = static_cast<std::size_t>(width);
        active.height = static_cast<std::size_t>(height);
        JuicerTest::printLaunches = &active;
        const auto activeResult = render(input, 1);
        JuicerTest::printLaunches = nullptr;
        ASSERT_EQ(activeResult.status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(active.count, active.entries.size());
        const auto& [expose, redLoad, redCrop, greenLoad, greenCrop, blueLoad, blueCrop, develop] = active.entries;
        ASSERT_EQ(expose.stage, PrintSubmission::Exposure);
        ASSERT_EQ(develop.stage, PrintSubmission::Paper);
        ASSERT_EQ(expose.stride, static_cast<std::size_t>(width));
        EXPECT_EQ(develop.stride, expose.stride);
        const std::array loads{&redLoad, &greenLoad, &blueLoad};
        const std::array crops{&redCrop, &greenCrop, &blueCrop};
        for (std::size_t index = 0; index < loads.size(); ++index) {
            SCOPED_TRACE(index);
            const auto& load = *loads[index];
            const auto& crop = *crops[index];
            ASSERT_EQ(load.stage, PrintSubmission::DiffusionLoad);
            ASSERT_EQ(crop.stage, PrintSubmission::DiffusionCrop);
            std::printf("Diffusion channel %zu: load %p stride=%zu, crop %p -> %p stride=%zu\n",
                        index,
                        static_cast<const void*>(load.planes[0]),
                        load.stride,
                        static_cast<const void*>(crop.planes[0]),
                        static_cast<const void*>(crop.planes[1]),
                        crop.stride);
            ASSERT_EQ(load.stride, expose.stride) << "tile load stride (floats)";
            ASSERT_EQ(crop.stride, expose.stride) << "tile crop stride (floats)";
            EXPECT_EQ(load.planes[0], expose.planes[index]);
            EXPECT_EQ(crop.planes[0], load.planes[0]);
            EXPECT_EQ(crop.planes[1], develop.planes[index]);
            EXPECT_NE(crop.planes[0], crop.planes[1]);
            EXPECT_NE(expose.planes[index], nullptr);
        }
        EXPECT_NE(redCrop.planes[1], nullptr);
        EXPECT_TRUE(std::ranges::find(expose.planes, redCrop.planes[1]) == expose.planes.end());
        EXPECT_EQ(develop.planes, (std::array{redCrop.planes[1], expose.planes[0], expose.planes[1]}));
        for (const auto& submission : active.entries) {
            EXPECT_EQ(submission.stream, stream);
        }
        for (const auto& label : {std::pair{"Exposure RGB", expose}, std::pair{"Paper RGB", develop}}) {
            std::printf("%s: %p %p %p stride=%zu stream=%p\n", label.first, static_cast<const void*>(label.second.planes[0]), static_cast<const void*>(label.second.planes[1]), static_cast<const void*>(label.second.planes[2]), label.second.stride, static_cast<void*>(label.second.stream));
        }
        ASSERT_EQ(active.sampleStatus, cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        const std::span exposureSamples(samples.get(), 3 * area);
        for (std::size_t index = 0; index < loads.size(); ++index) {
            const auto plane = exposureSamples.subspan(index * area, area);
            EXPECT_TRUE(std::ranges::all_of(plane, [](float sample) {
                return std::isfinite(sample) && sample > 0.F;
            }));
            const auto [minimum, maximum] = std::ranges::minmax_element(plane);
            EXPECT_GT(*maximum, *minimum);
            const auto nextPlane = exposureSamples.subspan(((index + 1) % loads.size()) * area, area);
            EXPECT_FALSE(std::ranges::equal(plane, nextPlane));
            std::printf("Exposure channel %zu: %zu samples, range %.9g to %.9g\n",
                        index,
                        area,
                        static_cast<double>(*minimum),
                        static_cast<double>(*maximum));
        }
        std::array<float, kFrameWords> diffused{};
        ASSERT_EQ(cudaMemcpy(diffused.data(), output, sizeof(diffused), cudaMemcpyDeviceToHost), cudaSuccess);

        reset();
        input.optics = {};
        JuicerTest::PrintLaunches control;
        JuicerTest::printLaunches = &control;
        const auto controlResult = render(input, 2);
        JuicerTest::printLaunches = nullptr;
        ASSERT_EQ(controlResult.status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(control.count, 1U);
        EXPECT_EQ(control.entries.front().stage, PrintSubmission::DevelopAndScan);
        EXPECT_EQ(control.entries.front().stream, stream);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        std::array<float, kFrameWords> undiffused{};
        ASSERT_EQ(cudaMemcpy(undiffused.data(), output, sizeof(undiffused), cudaMemcpyDeviceToHost), cudaSuccess);
        float maxRgbChange = 0.F;
        std::size_t differentRgbWords = 0;
        for (int y = 0; y < kHeight; ++y) {
            for (int lane = 0; lane < kPitch; ++lane) {
                const auto index = static_cast<std::size_t>(y) * kPitch + static_cast<std::size_t>(lane);
                if (y >= height || lane >= 4 * width || lane % 4 == 3) {
                    const float expected = y >= height || lane >= 4 * width ? kCanary : pixels[index];
                    EXPECT_EQ(std::bit_cast<std::uint32_t>(diffused[index]), std::bit_cast<std::uint32_t>(expected));
                    EXPECT_EQ(std::bit_cast<std::uint32_t>(undiffused[index]), std::bit_cast<std::uint32_t>(expected));
                } else {
                    EXPECT_TRUE(std::isfinite(diffused[index]));
                    EXPECT_TRUE(std::isfinite(undiffused[index]));
                    maxRgbChange = std::max(maxRgbChange, std::abs(diffused[index] - undiffused[index]));
                    if (std::bit_cast<std::uint32_t>(diffused[index]) != std::bit_cast<std::uint32_t>(undiffused[index])) {
                        ++differentRgbWords;
                    }
                }
            }
        }
        std::printf("Enlarger off: fused Print development and scan; %zu different RGB words, maximum absolute delta %.9g\n",
                    differentRgbWords,
                    static_cast<double>(maxRgbChange));
    }

    TEST_F(ProductionScan, VersionedDiffusionContextLookup) {
        struct LookupCase {
            cudaError_t runtimeResult;
            cudaDriverEntryPointQueryResult queryResult;
            bool suppliesEntry;
            CUresult entryResult;
            FjStatus status;
            unsigned entryCalls;
            bool matches;
        };
        const std::array<LookupCase, 4> rows{{
            {cudaErrorInvalidValue, cudaDriverEntryPointVersionNotSufficent, true, CUDA_SUCCESS, {FJ_STATUS_CUDA_FAILURE, FJ_API_CUDA_RUNTIME, cudaErrorInvalidValue}, 0, false},
            {cudaSuccess, cudaDriverEntryPointSymbolNotFound, false, CUDA_SUCCESS, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, 0, false},
            {cudaSuccess, cudaDriverEntryPointSuccess, true, CUDA_ERROR_INVALID_VALUE, {FJ_STATUS_CUDA_FAILURE, FJ_API_CUDA_DRIVER, CUDA_ERROR_INVALID_VALUE}, 1, false},
            {cudaSuccess, cudaDriverEntryPointVersionNotSufficent, true, CUDA_SUCCESS, {FJ_STATUS_SUCCESS, FJ_API_NONE, 0}, 1, true},
        }};
        static thread_local const LookupCase* selected = nullptr;
        static thread_local CUcontext context = nullptr;
        static thread_local unsigned lookupCalls = 0;
        static thread_local unsigned entryCalls = 0;
        int device = -1;
        ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
        ASSERT_EQ(cuCtxGetCurrent(&context), CUDA_SUCCESS);
        ASSERT_NE(context, nullptr);
        for (const auto& row : rows) {
            selected = &row;
            lookupCalls = entryCalls = 0;
            // CUDA's versioned lookup supplies the positional version and flags.
            // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
            JuicerTest::diffusionContextLookup = [](const char* symbol, void** function, unsigned int version, unsigned long long flags, cudaDriverEntryPointQueryResult* query) -> cudaError_t {
                ++lookupCalls;
                EXPECT_STREQ(symbol, "cuCtxGetCurrent");
                EXPECT_EQ(version, 4000U);
                EXPECT_EQ(flags, cudaEnableDefault);
                *query = selected->queryResult;
                const auto entry = +[](CUcontext* current) -> CUresult {
                    ++entryCalls;
                    *current = context;
                    return selected->entryResult;
                };
                *function = selected->suppliesEntry ? reinterpret_cast<void*>(entry) : nullptr;
                return selected->runtimeResult;
            };
            JuicerCuda::Failure failure;
            const bool matches = JuicerCuda::Diffusion::current_owner_matches({device, context}, failure);
            JuicerTest::diffusionContextLookup = nullptr;
            EXPECT_EQ(matches, row.matches);
            EXPECT_EQ(lookupCalls, 1U);
            EXPECT_EQ(entryCalls, row.entryCalls);
            if (!matches) {
                const auto status = failure.status;
                EXPECT_EQ(status.category, row.status.category);
                EXPECT_EQ(status.api, row.status.api);
                EXPECT_EQ(status.native_code, row.status.native_code);
            }
            std::string expected;
            if (row.runtimeResult != cudaSuccess || !row.suppliesEntry) {
                expected = "cudaGetDriverEntryPointByVersion(cuCtxGetCurrent) failed runtime_code=" +
                           std::to_string(row.runtimeResult) + " query_status=" + std::to_string(row.queryResult);
            } else if (row.entryResult != CUDA_SUCCESS) {
                expected = "cuCtxGetCurrent(diffusion owner) failed";
            }
            EXPECT_EQ(failure.diagnostic, expected);
            std::printf("Versioned lookup: query_status=%d match=%d lookups=%u entry_calls=%u",
                        static_cast<int>(row.queryResult),
                        static_cast<int>(matches),
                        lookupCalls,
                        entryCalls);
            if (!matches) {
                std::printf(" status=%u/%u/%d", failure.status.category, failure.status.api, failure.status.native_code);
            }
            std::printf(" diagnostic='%s'\n", failure.diagnostic.c_str());
        }
    }

    TEST(FilmEffectsPayload, FilmAndGateDefectWords) {
        const auto words = []<std::size_t N>(std::array<std::uint32_t, N> values, std::uint32_t first) {
            for (std::size_t index = 0; index < values.size(); ++index) {
                values[index] = first + static_cast<std::uint32_t>(index) * 0x00010000U;
            }
            values.back() = 0x80000000U;
            return values;
        };
        const auto filmDust = words(std::array<std::uint32_t, 42>{}, 0x3a000000U);
        const auto filmScratch = words(std::array<std::uint32_t, 36>{}, 0x3b000000U);
        const auto gateDust = words(std::array<std::uint32_t, 42>{}, 0x3c000000U);
        const auto gateScratch = words(std::array<std::uint32_t, 36>{}, 0x3d000000U);
        const Input backing;
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        auto& effects = input.effects;
        effects.flags = FJ_EFFECTS_FILM | FJ_EFFECTS_GATE_TRANSMITTANCE | FJ_EFFECTS_GATE_OUTPUT;
        effects.render_extent = effects.full_frame_extent = {0, 0, kWidth, kHeight};
        effects.gate_width = kWidth / 2;
        effects.gate_height = kHeight / 2;
        effects.sample_step_x_mm = effects.sample_step_y_mm = 1.F;
        effects.weave_cos_rot = 1.F;
        effects.recipe_hash = effects.hash = 31;
        effects.film_dust = std::bit_cast<FjDust>(filmDust);
        effects.film_scratch = std::bit_cast<FjScratch>(filmScratch);
        effects.gate_dust = std::bit_cast<FjDust>(gateDust);
        effects.gate_scratch = std::bit_cast<FjScratch>(gateScratch);
        JuicerCuda::PreparedDescriptors descriptors;
        std::string error;
        ASSERT_TRUE(JuicerCuda::decode_prepared_descriptors(input, descriptors, error, {0, 0, kWidth, kHeight})) << error;
        ASSERT_TRUE(descriptors.effects);
        JuicerCuda::FilmDefectsPayload payload{};
        JuicerCuda::GateWeavePayload weave{};
        ASSERT_TRUE(JuicerCuda::pack_film_juicer_effects_payload(*descriptors.effects, payload, weave, error)) << error;
        const auto check = [](const char* label, const auto& actual, const auto& expected) {
            using Words = std::remove_cvref_t<decltype(expected)>;
            const auto actualWords = std::bit_cast<Words>(actual);
            EXPECT_EQ(actualWords, expected) << label;
            RecordProperty(label, nlohmann::json(actualWords).dump());
        };
        check("FilmDust", payload.filmDust, filmDust);
        check("FilmScratch", payload.filmScratch, filmScratch);
        check("GateDust", payload.gateDust, gateDust);
        check("GateScratch", payload.gateScratch, gateScratch);
    }

    TEST_F(ProductionScan, CameraDiffusionConvolutionParity) {
        const Input backing(true);
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        input.scanner_correction = {0, 1.F, 0.F, 1.F};
        ASSERT_NO_FATAL_FAILURE(set_camera_diffusion(input, frame));
        const auto& wire = input.optics.camera;
        const auto exposure = [](int x, int y) -> float {
            return x == 3 && y == 2 ? 0.8F : 0.02F;
        };
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                const auto index = static_cast<std::size_t>(y) * kPitch + static_cast<std::size_t>(x) * 4;
                std::fill_n(pixels.data() + index, 3, exposure(x, y));
            }
        }
        ASSERT_EQ(cudaMemcpy(source, pixels.data(), sizeof(pixels), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(render(input, 1).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        std::array<float, kFrameWords> actual{};
        ASSERT_EQ(cudaMemcpy(actual.data(), output, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);

        // Scalar nine-tap convolution of the archived C++ component words.
        // At this radius half-sample reflection clamps a one-pixel border.
        const std::array<std::span<const double, 9>, 3> weights{
            wire.red_weights, wire.green_weights, wire.blue_weights};
        for (std::size_t channel = 0; channel < weights.size(); ++channel) {
            std::array<double, 9> taps{};
            double sum = 0.;
            for (int index = 0; index < 9; ++index) {
                const auto radius = std::hypot(index % 3 - 1, index / 3 - 1);
                double value = 0.;
                for (std::size_t lane = 0; lane < 9; ++lane) {
                    const auto lambda = wire.lambda_px[lane];
                    value += weights[channel][lane] * std::exp(-radius / lambda) /
                             (2. * std::numbers::pi * lambda * lambda);
                }
                const auto tap = static_cast<double>(static_cast<float>(value));
                taps[static_cast<std::size_t>(index)] = tap;
                sum += tap;
            }
            for (int y = 0; y < kHeight; ++y) {
                for (int x = 0; x < kWidth; ++x) {
                    double filtered = 0.;
                    for (int index = 0; index < 9; ++index) {
                        const int xx = std::clamp(x + index % 3 - 1, 0, kWidth - 1);
                        const int yy = std::clamp(y + index / 3 - 1, 0, kHeight - 1);
                        filtered += taps[static_cast<std::size_t>(index)] / sum * exposure(xx, yy);
                    }
                    const auto mixed = std::lerp(static_cast<double>(exposure(x, y)), filtered, wire.scatter_fraction);
                    const auto density = kFilmDensity[channel] + kFilmSlope * std::log10(243. * mixed);
                    const auto index = static_cast<std::size_t>(y) * kPitch + static_cast<std::size_t>(x) * 4;
                    const auto observed = -std::log10(std::sqrt(static_cast<double>(actual[index + channel])) - 1e-10);
                    EXPECT_NEAR(observed, density, 5e-5) << x << ' ' << y << ' ' << channel;
                    EXPECT_EQ(actual[index + 3], 0.18F);
                }
            }
        }
    }

    TEST_F(ProductionScan, DiffusionRollbackKeepsCufftStatus) {
        const Input backing;
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        ASSERT_NO_FATAL_FAILURE(set_camera_diffusion(input, frame));
        JuicerTest::calls.nextSpectrumTransform = CUFFT_EXEC_FAILED;
        JuicerTest::calls.nextSynchronization = cudaErrorContextIsDestroyed;
        const auto failed = render(input, 1);
        EXPECT_EQ(failed.status.category, FJ_STATUS_CUFFT_FAILURE) << diagnostic;
        EXPECT_EQ(failed.status.api, FJ_API_CUFFT);
        EXPECT_EQ(failed.status.native_code, CUFFT_EXEC_FAILED);
        ASSERT_EQ(failed.flags, FJ_RENDER_ADMITTED | FJ_RENDER_CONTEXT_LOSS_PENDING) << diagnostic;
        EXPECT_EQ(failed.retirement.submission_id, 1U);
        CUcontext current = nullptr;
        ASSERT_EQ(cuCtxGetCurrent(&current), CUDA_SUCCESS);
        EXPECT_EQ(failed.retirement.context.context, reinterpret_cast<std::uintptr_t>(current));
        const auto rejected = render(input, 2);
        EXPECT_EQ(rejected.status.category, FJ_STATUS_CONTEXT_EPOCH_RETIRING) << diagnostic;
        EXPECT_EQ(rejected.flags, 0U);
        EXPECT_NE(diagnostic.find("retiring"), std::string::npos);
        ASSERT_EQ(fj_cuda_retire_context(owner, &failed.retirement, nullptr).category, FJ_STATUS_SUCCESS);
        ASSERT_EQ(render(input, 3).status.category, FJ_STATUS_SUCCESS) << diagnostic;
    }

    class DiffusionTrimFailure : public ProductionScan, public testing::WithParamInterface<bool> {};

    TEST_P(DiffusionTrimFailure, FailureClosesEpoch) {
        const Input backing;
        auto active = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        ASSERT_NO_FATAL_FAILURE(set_camera_diffusion(active, frame));
        ASSERT_EQ(render(active, 1).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        const auto inactive = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        JuicerTest::calls.deviceFreeFaultIndex = 0;
        JuicerTest::calls.deviceFreeFaults = {cudaErrorInvalidValue, cudaErrorContextIsDestroyed};
        if (GetParam()) {
            JuicerTest::calls.beforeLastDeviceFreeFault = []() noexcept {
                JuicerTest::fail_allocation_after(1);
            };
        }
        const auto failed = render(inactive, 2);
        const bool allocationFailed = JuicerTest::take_allocation_fault();
        EXPECT_EQ(JuicerTest::calls.deviceFreeFaultIndex, 2U);
        EXPECT_EQ(allocationFailed, GetParam());
        EXPECT_EQ(failed.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
        EXPECT_EQ(failed.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(failed.status.native_code, cudaErrorInvalidValue);
        EXPECT_NE(diagnostic.find("CUDA device buffer free failed"), std::string::npos);
        EXPECT_EQ(diagnostic.find("route=") == std::string::npos, GetParam()) << diagnostic;
        ASSERT_EQ(failed.flags, FJ_RENDER_ADMITTED | FJ_RENDER_CONTEXT_LOSS_PENDING) << diagnostic;
        EXPECT_EQ(failed.retirement.submission_id, 2U);
        const auto rejected = render(inactive, 3);
        EXPECT_EQ(rejected.flags, 0U);
        EXPECT_EQ(rejected.status.category, FJ_STATUS_CONTEXT_EPOCH_RETIRING) << diagnostic;
        EXPECT_NE(diagnostic.find("retiring"), std::string::npos);
        ASSERT_EQ(fj_cuda_retire_context(owner, &failed.retirement, nullptr).category, FJ_STATUS_SUCCESS);
        ASSERT_EQ(render(inactive, 4).status.category, FJ_STATUS_SUCCESS) << diagnostic;
    }

    INSTANTIATE_TEST_SUITE_P(Annotations, DiffusionTrimFailure, testing::Bool());

    TEST_F(ProductionScan, CancelBeforeAdmissionLeavesIdleEpoch) {
        const Input backing;
        frame.flags = 0;
        frame.stream = 0;
        FjCudaContext context{};
        ASSERT_EQ(fj_cuda_inspect(owner, &frame, &context, nullptr).category, FJ_STATUS_SUCCESS);
        for (const auto route : {FJ_ROUTE_NEGATIVE_DIRECT, FJ_ROUTE_NEGATIVE_PRINT}) {
            SCOPED_TRACE(route);
            const auto input = backing.prepared(route, Schedule::Source);
            unsigned queries = 0;
            const FjAbortCallback abort{
                [](void* user) -> std::uint32_t {
                    ++*static_cast<unsigned*>(user);
                    return FJ_ABORT_REQUESTED;
                },
                &queries};
            const auto copies = JuicerTest::calls.copies;
            const auto records = JuicerTest::calls.eventRecords;
            const auto syncs = JuicerTest::calls.synchronizations;
            const auto outcome = render(input, 1, abort);
            EXPECT_EQ(outcome.status.category, FJ_STATUS_CANCELLED) << diagnostic;
            EXPECT_EQ(outcome.flags, 0U);
            EXPECT_EQ(queries, 1U);
            EXPECT_EQ(JuicerTest::calls.copies, copies);
            EXPECT_EQ(JuicerTest::calls.eventRecords, records);
            EXPECT_EQ(JuicerTest::calls.synchronizations, syncs);
        }
        const FjCudaRetirement idle{context, 0, 0};
        EXPECT_EQ(fj_cuda_retire_context(owner, &idle, nullptr).category, FJ_STATUS_SUCCESS);
    }

    TEST_F(ProductionScan, PostScanCancelFencesFrame) {
        const Input backing;
        const auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        ASSERT_EQ(render(input, 1).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        reset();
        unsigned queries = 0;
        const FjAbortCallback abort{
            [](void* user) -> std::uint32_t {
                return ++*static_cast<unsigned*>(user) == 3 ? FJ_ABORT_REQUESTED : FJ_ABORT_CONTINUE;
            },
            &queries};
        const auto records = JuicerTest::calls.eventRecords;
        const auto outcome = render(input, 2, abort);
        EXPECT_EQ(queries, 3U);
        ASSERT_EQ(outcome.status.category, FJ_STATUS_CANCELLED) << diagnostic;
        EXPECT_NE(outcome.flags & FJ_RENDER_ADMITTED, 0U);
        EXPECT_EQ(JuicerTest::calls.eventRecords, records + 1);
        compare({kFilmDensity, kD50, 0.F});
        ASSERT_EQ(render(input, 3).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        compare({kFilmDensity, kD50, 0.F});
    }

    TEST_F(ProductionScan, AbortStatusAtNativeQuery) {
        const Input backing;
        const auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        struct Query {
            std::uint32_t result = FJ_ABORT_CONTINUE;
            unsigned count = 0;
        };
        constexpr std::uint32_t unknown = 49;
        std::uint64_t id = 1;
        ASSERT_EQ(render(input, id++).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        for (const auto& [result, category] : std::array{
                 std::pair{FJ_ABORT_CONTINUE, FJ_STATUS_SUCCESS},
                 std::pair{FJ_ABORT_REQUESTED, FJ_STATUS_CANCELLED},
                 std::pair{FJ_ABORT_CALLBACK_FAILURE, FJ_STATUS_INTERNAL_FAILURE},
                 std::pair{unknown, FJ_STATUS_UNSUPPORTED_INPUT},
             }) {
            SCOPED_TRACE(result);
            reset();
            Query query{result};
            const FjAbortCallback abort{
                [](void* user) -> std::uint32_t {
                    auto& query = *static_cast<Query*>(user);
                    return ++query.count == 3 ? query.result : FJ_ABORT_CONTINUE;
                },
                &query};
            const auto records = JuicerTest::calls.eventRecords;
            const auto outcome = render(input, id++, abort);
            EXPECT_EQ(outcome.status.category, category) << diagnostic;
            EXPECT_EQ(outcome.status.api, FJ_API_NONE);
            EXPECT_EQ(outcome.status.native_code, 0);
            EXPECT_NE(outcome.flags & FJ_RENDER_ADMITTED, 0U);
            EXPECT_EQ(JuicerTest::calls.eventRecords, records + 1);
            EXPECT_EQ(query.count, 3U);
            if (result == FJ_ABORT_CONTINUE) {
                compare({kFilmDensity, kD50, 0.F});
            }
        }
    }

    TEST_F(ProductionScan, ImplicitWaitFailureAfterCancel) {
        const Input backing;
        const auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        frame.flags = 0;
        frame.stream = 0;
        std::uint64_t id = 1;
        ASSERT_EQ(render(input, id++).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        struct CompletionAttempt {
            cudaError_t fault = cudaSuccess;
            unsigned queries = 0;
        };
        for (auto attempt : {CompletionAttempt{}, CompletionAttempt{cudaErrorInvalidValue}}) {
            SCOPED_TRACE(attempt.fault);
            reset();
            const FjAbortCallback abort{
                [](void* user) -> std::uint32_t {
                    auto& attempt = *static_cast<CompletionAttempt*>(user);
                    if (++attempt.queries == 3) {
                        JuicerTest::calls.nextSynchronization = attempt.fault;
                        return FJ_ABORT_REQUESTED;
                    }
                    return FJ_ABORT_CONTINUE;
                },
                &attempt};
            const auto records = JuicerTest::calls.eventRecords;
            const auto syncs = JuicerTest::calls.synchronizations;
            const auto outcome = render(input, id++, abort);
            EXPECT_EQ(attempt.queries, 3U);
            EXPECT_EQ(JuicerTest::calls.eventRecords, records + 1);
            EXPECT_EQ(JuicerTest::calls.synchronizations, syncs + 1);
            EXPECT_EQ(JuicerTest::calls.nextSynchronization, cudaSuccess);
            if (attempt.fault == cudaSuccess) {
                EXPECT_EQ(outcome.status.category, FJ_STATUS_CANCELLED) << diagnostic;
                EXPECT_EQ(cudaStreamQuery(nullptr), cudaSuccess);
            } else {
                EXPECT_EQ(outcome.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
                EXPECT_EQ(outcome.status.api, FJ_API_CUDA_RUNTIME);
                EXPECT_EQ(outcome.status.native_code, cudaErrorInvalidValue);
                EXPECT_EQ(diagnostic, JuicerTest::implicit_completion_error(cudaErrorInvalidValue));
            }
            // An injected synchronization failure does not drain the real stream.
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            compare({kFilmDensity, kD50, 0.F});
        }
        reset();
        ASSERT_EQ(render(input, id).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        compare({kFilmDensity, kD50, 0.F});
    }

    TEST_F(ProductionScan, DeferredDirProducerOnWaitFailure) {
        const Input backing;
        auto producer = backing.prepared(FJ_ROUTE_POSITIVE_DIRECT, Schedule::FusedDir);
        for (auto& donor : producer.dir_couplers.weights) {
            donor[1] = std::numeric_limits<float>::max();
        }
        frame.flags = 0;
        frame.stream = 0;
        ASSERT_EQ(render(producer, 1).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        auto reporter = backing.prepared(FJ_ROUTE_POSITIVE_DIRECT, Schedule::FusedDir);
        reporter.film_profile_key = {"reporting-film", 14};
        reporter.film_profile_asset_version = 42;
        FjCudaContext epoch{};
        ASSERT_EQ(fj_cuda_inspect(owner, &frame, &epoch, nullptr).category, FJ_STATUS_SUCCESS);
        const FjAbortCallback failCompletion{
            [](void*) -> std::uint32_t {
                JuicerTest::calls.nextSynchronization = cudaErrorContextIsDestroyed;
                return FJ_ABORT_CONTINUE;
            },
            nullptr};
        const auto result = render(reporter, 2, failCompletion);
        EXPECT_EQ(result.status.category, FJ_STATUS_CONTEXT_LOSS) << diagnostic;
        EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(result.status.native_code, cudaErrorContextIsDestroyed);
        EXPECT_EQ(result.flags, FJ_RENDER_ADMITTED | FJ_RENDER_DEFERRED_DIR_ERROR | FJ_RENDER_CONTEXT_LOSS_PENDING);
        EXPECT_EQ(result.retirement.context.context, epoch.context);
        EXPECT_EQ(result.retirement.context.epoch, epoch.epoch);
        EXPECT_EQ(result.retirement.instance_token, 1U);
        EXPECT_EQ(result.retirement.submission_id, 2U);
        EXPECT_EQ(render(reporter, 3).status.category, FJ_STATUS_CONTEXT_EPOCH_RETIRING) << diagnostic;
        ASSERT_EQ(fj_cuda_retire_context(owner, &result.retirement, nullptr).category, FJ_STATUS_SUCCESS);
        ASSERT_EQ(render(reporter, 4).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        compare({kFilmDensity, kD50, 0.F});
    }

    class DetachedFrameRetirement : public ProductionScan, public testing::WithParamInterface<bool> {};

    TEST_P(DetachedFrameRetirement, ShutdownReleasesOnce) {
        const bool abortAfterScan = GetParam();
        const Input backing;
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        input.film_exposure.flags |= FJ_FILM_AUTO_EXPOSURE;
        AllocationRetirement retirement(AllocationFault::Detached);
        const ObserveAllocations observe(retirement);
        unsigned queries = 0;
        const FjAbortCallback abort{[](void* user) -> std::uint32_t {
                                        return ++*static_cast<unsigned*>(user) == 3 ? FJ_ABORT_REQUESTED : FJ_ABORT_CONTINUE;
                                    },
                                    &queries};
        FjCudaContext context{};
        ASSERT_EQ(fj_cuda_inspect(owner, &frame, &context, nullptr).category, FJ_STATUS_SUCCESS);
        const auto outcome = render(input, 1, abortAfterScan ? abort : FjAbortCallback{});
        EXPECT_EQ(outcome.status.category, abortAfterScan ? FJ_STATUS_CANCELLED : FJ_STATUS_CUDA_FAILURE) << diagnostic;
        EXPECT_EQ(outcome.flags, FJ_RENDER_ADMITTED);
        if (abortAfterScan) {
            EXPECT_EQ(queries, 3U);
        } else {
            EXPECT_EQ(outcome.status.api, FJ_API_CUDA_RUNTIME);
            EXPECT_EQ(outcome.status.native_code, cudaErrorInvalidResourceHandle);
        }
        ASSERT_EQ(retirement.records.size(), 5U);
        EXPECT_EQ(retirement.adoptionRejections, abortAfterScan ? 2U : 4U);
        EXPECT_EQ(retirement.records[0].physicalFrees, 0U);
        EXPECT_EQ(retirement.records[0].ledgerAttempts, 0U);
        EXPECT_EQ(retirement.records[1].physicalAttempts, 1U);
        EXPECT_EQ(retirement.records[1].physicalFrees, 1U);
        EXPECT_EQ(retirement.records[1].ledgerReleases, 0U);
        EXPECT_EQ(retirement.removedRegistrations, 0U);
        const auto physicalAttempts = retirement.records.front().physicalAttempts;
        retirement.armed = false;
        std::array<char, 512> message{};
        FjErrorBuffer error{message.data(), message.size(), 0};
        ASSERT_EQ(fj_cuda_shutdown(owner, &error).category, FJ_STATUS_SUCCESS) << message.data();
        EXPECT_EQ(retirement.removedRegistrations, 1U);
        EXPECT_EQ(retirement.recordsAtRemoval, 0U);
        EXPECT_EQ(retirement.chargesAtRemoval, 0U);
        EXPECT_EQ(retirement.records[0].physicalAttempts, physicalAttempts + 1);
        EXPECT_EQ(retirement.records[1].physicalAttempts, 1U);
        for (std::size_t i = 0; i < retirement.records.size(); ++i) {
            SCOPED_TRACE(i);
            const auto& record = retirement.records[i];
            EXPECT_EQ(record.drainVisits, i < 2 ? 1U : 0U);
            EXPECT_EQ(record.physicalFrees, 1U);
            EXPECT_EQ(record.ledgerReleases, 1U);
            EXPECT_EQ(record.invalidations, 0U);
        }
        ASSERT_NE(retirement.ledger, nullptr);
        const JuicerCuda::ResourceManager::DeviceContextKey key{context.device_id, reinterpret_cast<void*>(context.context)};
        EXPECT_EQ(retirement.ledger->record_count_for_context(key, context.epoch), 0U);
        EXPECT_EQ(fj_cuda_destroy(owner, nullptr).category, FJ_STATUS_SUCCESS);
        owner = nullptr;
    }

    INSTANTIATE_TEST_SUITE_P(FinishAndAbort, DetachedFrameRetirement, testing::Bool(), [](const auto& info) {
        return info.param ? "Abort" : "Finish";
    });

    TEST_F(ProductionScan, FrameRecoveryNeedsCleanRelease) {
        const Input backing;
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        input.film_exposure.flags |= FJ_FILM_AUTO_EXPOSURE;
        FjCudaContext context{};
        ASSERT_EQ(fj_cuda_inspect(owner, &frame, &context, nullptr).category, FJ_STATUS_SUCCESS);
        const JuicerCuda::ResourceManager::DeviceContextKey key{context.device_id, reinterpret_cast<void*>(context.context)};
        std::uint64_t id = 1;
        for (const auto fault : {AllocationFault::Recovered, AllocationFault::SecondaryLoss}) {
            StreamWork producer;
            producer.stream = stream;
            AllocationRetirement retirement(fault);
            const ObserveAllocations observe(retirement);
            FjAbortCallback abort{};
            if (fault == AllocationFault::Recovered) {
                retirement.producer = &producer;
                abort = {StreamWork::after_scan, &producer};
            } else {
                ASSERT_TRUE(JuicerCuda::ResourceManager::registry_accepts_epoch(key, context.epoch));
                retirement.gateRelease = AllocationRetirement::GateRelease{owner, context};
            }
            const auto waits = JuicerTest::calls.synchronizations;
            const auto outcome = render(input, id++, abort);
            EXPECT_EQ(std::exchange(JuicerTest::calls.beforeSynchronization, nullptr), nullptr);
            JuicerTest::calls.beforeSynchronizationUser = nullptr;
            ASSERT_EQ(retirement.records.size(), 1U);
            EXPECT_EQ(JuicerTest::calls.synchronizations - waits, 1U);
            EXPECT_EQ(retirement.records[0].physicalFrees, 1U);
            EXPECT_EQ(retirement.records[0].ledgerReleases, 1U);
            if (fault == AllocationFault::Recovered) {
                EXPECT_EQ(producer.queries, 3U);
                EXPECT_EQ(retirement.producerWaits, 1U);
                EXPECT_TRUE(producer.finished.load());
                EXPECT_EQ(outcome.status.category, FJ_STATUS_SUCCESS) << diagnostic;
                EXPECT_EQ(outcome.flags, FJ_RENDER_ADMITTED);
                EXPECT_EQ(retirement.records[0].physicalAttempts, 1U);
                continue;
            }
            EXPECT_EQ(outcome.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
            EXPECT_EQ(outcome.status.api, FJ_API_CUDA_RUNTIME);
            EXPECT_EQ(outcome.status.native_code, cudaErrorInvalidResourceHandle);
            EXPECT_EQ(outcome.flags, FJ_RENDER_ADMITTED | FJ_RENDER_CONTEXT_LOSS_PENDING);
            EXPECT_EQ(outcome.retirement.context.context, context.context);
            EXPECT_EQ(outcome.retirement.context.epoch, context.epoch);
            EXPECT_EQ(outcome.retirement.instance_token, 1U);
            EXPECT_EQ(outcome.retirement.submission_id, id - 1);
            EXPECT_EQ(retirement.adoptionRejections, 1U);
            EXPECT_EQ(retirement.records[0].physicalAttempts, 2U);
            EXPECT_EQ(JuicerTest::calls.nextDestroyEvent, cudaSuccess);
            const auto& release = *retirement.gateRelease;
            EXPECT_EQ(release.observations, 1U);
            EXPECT_TRUE(release.gateHeld);
            EXPECT_TRUE(release.retryReleased);
            EXPECT_EQ(release.epochAccepted, std::optional{false})
                << "producing epoch must reject admission before the native gate releases";
            retirement.armed = false;
            EXPECT_EQ(render(input, id++).status.category, FJ_STATUS_CONTEXT_EPOCH_RETIRING);
            ASSERT_EQ(fj_cuda_retire_context(owner, &outcome.retirement, nullptr).category, FJ_STATUS_SUCCESS);
        }
        EXPECT_EQ(render(input, id).status.category, FJ_STATUS_SUCCESS) << diagnostic;
    }

    TEST_F(ProductionScan, QuarantineSurvivesDrain) {
        const Input backing;
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        input.film_exposure.flags |= FJ_FILM_AUTO_EXPOSURE;
        frame.stream = reinterpret_cast<std::uintptr_t>(cudaStreamPerThread);
        FjCudaContext context{};
        ASSERT_EQ(fj_cuda_inspect(owner, &frame, &context, nullptr).category, FJ_STATUS_SUCCESS);
        StreamWork work;
        work.stream = cudaStreamPerThread;
        AllocationRetirement retirement(AllocationFault::ProducerLoss);
        retirement.producer = &work;
        const ObserveAllocations observe(retirement);
        const auto outcome = render(input, 1, {StreamWork::after_scan, &work});
        JuicerTest::calls.streamWaitFault = cudaSuccess;
        JuicerTest::calls.failedStream = nullptr;
        EXPECT_EQ(std::exchange(JuicerTest::calls.beforeSynchronization, nullptr), nullptr);
        JuicerTest::calls.beforeSynchronizationUser = nullptr;
        EXPECT_EQ(work.queries, 3U);
        EXPECT_EQ(retirement.producerWaits, 1U);
        EXPECT_EQ(outcome.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
        EXPECT_EQ(outcome.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(outcome.status.native_code, cudaErrorInvalidResourceHandle);
        ASSERT_EQ(outcome.flags, FJ_RENDER_ADMITTED | FJ_RENDER_CONTEXT_LOSS_PENDING);
        ASSERT_EQ(retirement.records.size(), 1U);
        auto& quarantined = retirement.records.front();
        EXPECT_EQ(quarantined.physicalAttempts, 0U);
        EXPECT_EQ(quarantined.ledgerAttempts, 0U);
        EXPECT_EQ(retirement.adoptionRejections, 2U);
        EXPECT_EQ(outcome.retirement.context.device_id, context.device_id);
        EXPECT_EQ(outcome.retirement.context.context, context.context);
        EXPECT_EQ(outcome.retirement.context.epoch, context.epoch);
        EXPECT_EQ(outcome.retirement.instance_token, 1U);
        EXPECT_EQ(outcome.retirement.submission_id, 1U);
        EXPECT_FALSE(work.finished.load());

        retirement.armed = false;
        auto* const producingContext = reinterpret_cast<CUcontext>(context.context);
        const JuicerCuda::ResourceManager::DeviceContextKey key{context.device_id, producingContext};
        std::promise<void> barrier;
        auto entered = barrier.get_future();
        retirement.barrier = &barrier;
        auto worker = std::async(std::launch::async, [&] {
            EXPECT_EQ(cuCtxSetCurrent(producingContext), CUDA_SUCCESS);
            EXPECT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
            EXPECT_FALSE(work.finished.load());
            const ObserveAllocations observeOnWorker(retirement);
            const JuicerCuda::NativeCall call(owner);
            JuicerCuda::Failure failure;
            EXPECT_FALSE(JuicerProcess::TestSupport::RootLifetimeObserver::retire_context(call.root(), key, failure));
            return failure;
        });
        const bool reachedBarrier = entered.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
        EXPECT_TRUE(reachedBarrier);
        EXPECT_FALSE(work.finished.load());
        work.release();
        const auto failure = worker.get();
        retirement.barrier = nullptr;
        EXPECT_TRUE(work.finished.load());
        EXPECT_EQ(failure.status.category, FJ_STATUS_PREPARATION_FAILURE);
        EXPECT_EQ(failure.diagnostic, "CUDA context retains loss-only frame allocation");
        ASSERT_EQ(quarantined.drainVisits, 1U);
        EXPECT_EQ(quarantined.physicalAttempts, 0U);
        EXPECT_EQ(retirement.removedRegistrations, 0U);
        ASSERT_NE(retirement.ledger, nullptr);
        EXPECT_EQ(retirement.ledger->record_count_for_context(key, context.epoch), 1U);
        EXPECT_EQ(retirement.ledger->snapshot().chargedBytes, quarantined.chargedBytes);
        JuicerTest::failureHook = [](JuicerTest::FailurePoint point, JuicerCuda::Failure*) {
            if (point == JuicerTest::FailurePoint::LedgerLossRelease) {
                JuicerTest::fail_allocations(2);
                return true;
            }
            return false;
        };
        EXPECT_EQ(fj_cuda_retire_context(owner, &outcome.retirement, nullptr).category, FJ_STATUS_PREPARATION_FAILURE);
        EXPECT_EQ(JuicerTest::allocation_fault_count(), 2U);
        JuicerTest::failureHook = {};
        EXPECT_EQ(quarantined.invalidations, 0U);
        EXPECT_EQ(retirement.removedRegistrations, 0U);
        EXPECT_EQ(retirement.ledger->snapshot().chargedBytes, quarantined.chargedBytes);
        EXPECT_EQ(retirement.ledger->record_count_for_context(key, context.epoch), 1U);
        ASSERT_EQ(fj_cuda_retire_context(owner, &outcome.retirement, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(quarantined.physicalAttempts, 0U);
        EXPECT_EQ(quarantined.ledgerReleases, 0U);
        EXPECT_EQ(quarantined.invalidations, 1U);
        EXPECT_EQ(retirement.removedRegistrations, 1U);
        EXPECT_EQ(retirement.chargesAtRemoval, 0U);
        EXPECT_EQ(retirement.recordsAtRemoval, 0U);
        // The injected loss leaves the real context alive. The fixture owns
        // disposal of the allocation after the product forgets the handle.
        EXPECT_EQ(cudaFree(quarantined.pointer), cudaSuccess);
        FjCudaContext successor{};
        ASSERT_EQ(fj_cuda_inspect(owner, &frame, &successor, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_NE(successor.epoch, context.epoch);
        EXPECT_EQ(render(input, 2).flags, FJ_RENDER_ADMITTED) << diagnostic;
        EXPECT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
    }

    TEST_F(ProductionScan, AllocationLossRetiresProducerEpoch) {
        const Input backing;
        const auto input = halation_dir_input(backing);
        FjCudaContext context{};
        ASSERT_EQ(fj_cuda_inspect(owner, &frame, &context, nullptr).category, FJ_STATUS_SUCCESS);
        JuicerTest::TrackedAllocationFailure script{
            "scatter halation dedicated carrier", cudaErrorMemoryAllocation, cudaErrorContextIsDestroyed};
        JuicerTest::trackedAllocationFailure = &script;
        const auto outcome = render(input, 1U);
        JuicerTest::trackedAllocationFailure = nullptr;

        EXPECT_EQ(script.peeks, 2U);
        EXPECT_EQ(script.allocations, 1U);
        EXPECT_EQ(script.consumes, 1U);
        EXPECT_EQ(outcome.status.category, FJ_STATUS_ALLOCATION_FAILURE) << diagnostic;
        EXPECT_EQ(outcome.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(outcome.status.native_code, cudaErrorMemoryAllocation);
        ASSERT_EQ(outcome.flags, FJ_RENDER_ADMITTED | FJ_RENDER_CONTEXT_LOSS_PENDING);
        EXPECT_EQ(outcome.retirement.context.device_id, context.device_id);
        EXPECT_EQ(outcome.retirement.context.context, context.context);
        EXPECT_EQ(outcome.retirement.context.epoch, context.epoch);
        EXPECT_EQ(outcome.retirement.instance_token, 1U);
        EXPECT_EQ(outcome.retirement.submission_id, 1U);
        EXPECT_EQ(render(input, 2U).status.category, FJ_STATUS_CONTEXT_EPOCH_RETIRING);
        ASSERT_EQ(fj_cuda_retire_context(owner, &outcome.retirement, nullptr).category, FJ_STATUS_SUCCESS);

        FjCudaContext successor{};
        ASSERT_EQ(fj_cuda_inspect(owner, &frame, &successor, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(successor.context, context.context);
        EXPECT_NE(successor.epoch, context.epoch);
        EXPECT_EQ(render(input, 3U).status.category, FJ_STATUS_SUCCESS) << diagnostic;
    }

    TEST_F(ProductionScan, MeterLaunchLossRetiresEpoch) {
        using Launch = JuicerCuda::ResourceOperations::MeterLaunch;
        const Input backing;
        std::uint64_t id = 1;
        for (const auto route : {FJ_ROUTE_NEGATIVE_DIRECT, FJ_ROUTE_NEGATIVE_PRINT}) {
            auto input = backing.prepared(route, Schedule::Source);
            input.film_exposure.flags |= FJ_FILM_AUTO_EXPOSURE;
            input.auto_exposure = meter;
            for (const bool supplied : {false, true}) {
                frame.stream = supplied ? reinterpret_cast<std::uintptr_t>(stream) : 0;
                frame.flags = supplied ? FJ_FRAME_STREAM_PRESENT : 0U;
                for (const auto launch : {Launch::Weights, Launch::Meter}) {
                    SCOPED_TRACE(testing::Message() << "route=" << route << " supplied=" << supplied << " launch=" << static_cast<int>(launch));
                    FjCudaContext context{};
                    ASSERT_EQ(fj_cuda_inspect(owner, &frame, &context, nullptr).category, FJ_STATUS_SUCCESS);
                    JuicerTest::calls.meterLaunches = {};
                    JuicerTest::calls.meterLaunchFaults[static_cast<std::size_t>(launch)] = cudaErrorContextIsDestroyed;
                    const auto failedId = id++;
                    const auto outcome = render(input, failedId);
                    EXPECT_EQ(JuicerTest::calls.meterLaunches[0], 1U);
                    EXPECT_EQ(JuicerTest::calls.meterLaunches[1], launch == Launch::Meter ? 1U : 0U);
                    EXPECT_EQ(outcome.status.category, FJ_STATUS_CONTEXT_LOSS) << diagnostic;
                    EXPECT_EQ(outcome.status.api, FJ_API_CUDA_RUNTIME);
                    EXPECT_EQ(outcome.status.native_code, cudaErrorContextIsDestroyed);
                    ASSERT_EQ(outcome.flags, FJ_RENDER_ADMITTED | FJ_RENDER_CONTEXT_LOSS_PENDING);
                    EXPECT_EQ(outcome.retirement.context.device_id, context.device_id);
                    EXPECT_EQ(outcome.retirement.context.context, context.context);
                    EXPECT_EQ(outcome.retirement.context.epoch, context.epoch);
                    EXPECT_EQ(outcome.retirement.instance_token, 1U);
                    EXPECT_EQ(outcome.retirement.submission_id, failedId);
                    EXPECT_EQ(render(input, id++).status.category, FJ_STATUS_CONTEXT_EPOCH_RETIRING);
                    ASSERT_EQ(fj_cuda_retire_context(owner, &outcome.retirement, nullptr).category, FJ_STATUS_SUCCESS);
                    const auto selected = submission(input, id++);
                    const auto stale = fj_cuda_render(owner, &context, &frame, &selected, &input, nullptr, {}, nullptr);
                    EXPECT_EQ(stale.status.category, FJ_STATUS_PREPARATION_FAILURE);
                    EXPECT_EQ(stale.flags, 0U);
                    FjCudaContext successor{};
                    ASSERT_EQ(fj_cuda_inspect(owner, &frame, &successor, nullptr).category, FJ_STATUS_SUCCESS);
                    EXPECT_EQ(successor.context, context.context);
                    EXPECT_NE(successor.epoch, context.epoch);
                    const auto admitted = render(input, id++);
                    EXPECT_EQ(admitted.status.category, FJ_STATUS_SUCCESS) << diagnostic;
                    EXPECT_EQ(admitted.flags, FJ_RENDER_ADMITTED);
                    ASSERT_EQ(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(frame.stream)), cudaSuccess);
                }
            }
        }
    }

    TEST_F(ProductionScan, MeterRejectionKeepsPrimaryStatus) {
        const Input backing;
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        input.film_exposure.flags |= FJ_FILM_AUTO_EXPOSURE;
        const FjAutoExposure centerWeighted = meter;
        ASSERT_EQ(fj_cuda_metering(&frame.source.bounds, static_cast<std::uint32_t>(Spektrafilm::AutoExposureMethod::Median), &meter, nullptr).category, FJ_STATUS_SUCCESS);
        JuicerTest::calls.meterLaunches = {};
        const auto rejected = render(input, 1);
        EXPECT_EQ(rejected.status.category, FJ_STATUS_PREPARATION_FAILURE) << diagnostic;
        EXPECT_EQ(rejected.status.api, FJ_API_NONE);
        EXPECT_EQ(rejected.status.native_code, 0);
        EXPECT_EQ(rejected.flags, 0U);
        EXPECT_EQ(JuicerTest::calls.meterLaunches[0], 0U);
        EXPECT_EQ(JuicerTest::calls.meterLaunches[1], 0U);
        meter = centerWeighted;

        FjCudaContext context{};
        ASSERT_EQ(fj_cuda_inspect(owner, &frame, &context, nullptr).category, FJ_STATUS_SUCCESS);
        JuicerTest::calls.meterLaunchFaults[1] = cudaErrorInvalidValue;
        JuicerTest::calls.meterCleanupWaitFault = cudaErrorContextIsDestroyed;
        const auto outcome = render(input, 2);
        EXPECT_EQ(JuicerTest::calls.meterLaunches[0], 1U);
        EXPECT_EQ(JuicerTest::calls.meterLaunches[1], 1U);
        EXPECT_EQ(JuicerTest::calls.nextSynchronization, cudaSuccess);
        EXPECT_EQ(outcome.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
        EXPECT_EQ(outcome.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(outcome.status.native_code, cudaErrorInvalidValue);
        ASSERT_EQ(outcome.flags, FJ_RENDER_ADMITTED | FJ_RENDER_CONTEXT_LOSS_PENDING);
        EXPECT_EQ(outcome.retirement.context.context, context.context);
        EXPECT_EQ(outcome.retirement.context.epoch, context.epoch);
        EXPECT_EQ(outcome.retirement.instance_token, 1U);
        EXPECT_EQ(outcome.retirement.submission_id, 2U);
        ASSERT_EQ(fj_cuda_retire_context(owner, &outcome.retirement, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(render(input, 3).status.category, FJ_STATUS_SUCCESS) << diagnostic;
    }

    TEST_F(ProductionScan, StreamPresenceGovernsCompletion) {
        const Input backing;
        const auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        std::uint64_t id = 1;
        for (const auto mode : {0, 1, 2}) {
            frame.flags = mode == 0 ? 0U : FJ_FRAME_STREAM_PRESENT;
            auto* selectedStream = mode == 2 ? stream : nullptr;
            frame.stream = reinterpret_cast<std::uintptr_t>(selectedStream);
            ASSERT_EQ(render(input, id++).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(cudaStreamSynchronize(selectedStream), cudaSuccess);
            for (const bool cancel : {false, true}) {
                reset();
                StreamWork work;
                work.stream = selectedStream;
                work.cancel = cancel;
                work.implicit = mode == 0;
                const auto waits = JuicerTest::calls.synchronizations;
                const auto outcome = render(input, id++, {StreamWork::after_scan, &work});
                EXPECT_EQ(outcome.status.category, cancel ? FJ_STATUS_CANCELLED : FJ_STATUS_SUCCESS) << diagnostic;
                EXPECT_EQ(work.queries, 3U);
                EXPECT_EQ(work.finished.load(), work.implicit);
                EXPECT_EQ(cudaStreamQuery(selectedStream), work.implicit ? cudaSuccess : cudaErrorNotReady);
                EXPECT_EQ(JuicerTest::calls.synchronizations, waits + (work.implicit ? 1 : 0));
                EXPECT_EQ(JuicerTest::calls.beforeSynchronization, nullptr);
                work.release();
                ASSERT_EQ(cudaStreamSynchronize(selectedStream), cudaSuccess);
                EXPECT_TRUE(work.finished.load());
                compare({kFilmDensity, kD50, 0.F});
            }
        }
    }

    class TableStreams : public ProductionScan {
    protected:
        using Words = std::array<std::uint32_t, kFrameWords>;

        void SetUp() override {
            ProductionScan::SetUp();
            ASSERT_FALSE(HasFatalFailure());
            for (std::size_t i = 0; i < readers.size(); ++i) {
                ASSERT_EQ(cudaStreamCreateWithFlags(&readers[i], cudaStreamNonBlocking), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&outputs[i], sizeof(pixels)), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(outputs[i], output, sizeof(pixels), cudaMemcpyDeviceToDevice), cudaSuccess);
            }
            ASSERT_EQ(cudaMallocHost(&readback, sizeof(Words)), cudaSuccess);
        }

        void TearDown() override {
            JuicerTest::frameUseWait = {};
            JuicerTest::calls.queryFaultEvent = nullptr;
            JuicerTest::calls.nextQuery = cudaSuccess;
            for (std::size_t i = 0; i < readers.size(); ++i) {
                if (readers[i]) {
                    EXPECT_EQ(cudaStreamSynchronize(readers[i]), cudaSuccess);
                    EXPECT_EQ(cudaStreamDestroy(readers[i]), cudaSuccess);
                }
                if (outputs[i]) {
                    EXPECT_EQ(cudaFree(outputs[i]), cudaSuccess);
                }
            }
            if (readback) {
                EXPECT_EQ(cudaFreeHost(readback), cudaSuccess);
            }
            ProductionScan::TearDown();
        }

        enum class Dependency : std::uint8_t {
            Warm,
            Cold,
            TwoUploads,
            WaitFailure,
            QueryFailure,
            Overwrite
        };

        void check_dependency(Dependency dependency) {
            const Input backing;
            const auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
            JuicerTest::TableTrace trace;
            ASSERT_EQ(render(input, 1).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            Words expected{};
            ASSERT_EQ(cudaMemcpy(expected.data(), output, sizeof(expected), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_NO_FATAL_FAILURE(reset());
            ASSERT_FALSE(trace.copies.empty());
            auto& resources = *trace.copies.front().owner;
            // Allocate enough leases for A, B and C before placing the hold.
            JuicerCuda::Failure error;
            std::array<JuicerCuda::ScanErrorBuffer, 3> slots{};
            for (auto& slot : slots) {
                ASSERT_TRUE(acquire_scan_error_buffer(resources, slot, error)) << error.diagnostic;
            }
            for (auto& slot : slots) {
                ASSERT_TRUE(release_scan_error_buffer(resources, slot.host, error)) << error.diagnostic;
            }
            const bool cold = dependency != Dependency::Warm && dependency != Dependency::Overwrite;
            auto current = input;
            if (cold) {
                ++current.film_exposure.sensitivity_hash;
            }
            trace.copies.clear();
            StreamWork pending;
            pending.stream = stream;
            ASSERT_EQ(render(current, 2, {StreamWork::after_scan, &pending}).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            ASSERT_EQ(pending.queries, 3U);
            ASSERT_TRUE(pending.wait_until_entered());
            ASSERT_EQ(cudaStreamQuery(stream), cudaErrorNotReady);
            ASSERT_EQ(trace.fences.size(), 2U);
            const auto producer = trace.fences.back();
            ASSERT_TRUE(producer.recorded);
            ASSERT_EQ(producer.owner, &resources);
            ASSERT_EQ(producer.stream, stream);
            ASSERT_EQ(producer.upload, cold);
            ASSERT_EQ(trace.copies.empty(), !cold);
            ASSERT_EQ(cudaEventQuery(producer.event), cudaErrorNotReady);
            ASSERT_EQ(resources.retainedScratchLeaseGeneration, 0U);
            ASSERT_EQ(resources.spatialDirScratch.filterTemp, nullptr);
            const bool failWait = dependency == Dependency::WaitFailure;
            const bool failQuery = dependency == Dependency::QueryFailure;
            if (dependency == Dependency::Overwrite) {
                ++current.film_exposure.sensitivity_hash;
            }
            const auto firstFrame = frame;
            cudaEvent_t secondProducer = nullptr;
            if (dependency == Dependency::TwoUploads) {
                ++current.film_exposure.sensitivity_hash;
            }
            for (std::size_t i = 0; i < readers.size(); ++i) {
                trace.copies.clear();
                frame.stream = reinterpret_cast<std::uintptr_t>(readers[i]);
                frame.destination.address = reinterpret_cast<std::uintptr_t>(outputs[i]);
                JuicerTest::frameUseWait = {.stream = readers[i], .event = producer.event, .fault = (failWait && i == 0) ? cudaErrorInvalidValue : cudaSuccess};
                JuicerTest::frameUseWait.secondProducer = secondProducer;
                if (failQuery && i == 0) {
                    JuicerTest::calls.queryFaultEvent = producer.event;
                    JuicerTest::calls.nextQuery = cudaErrorInvalidValue;
                }
                const auto reads = JuicerTest::calls.scanErrorReadbacks;
                const auto outcome = render(current, 3 + i);
                frame = firstFrame;
                const auto waits = std::exchange(JuicerTest::frameUseWait, JuicerTest::FrameUseWaitObservation{});
                ASSERT_NE(outcome.flags & FJ_RENDER_ADMITTED, 0U);
                if (i == 0 && (failWait || failQuery)) {
                    ASSERT_EQ(outcome.status.native_code, cudaErrorInvalidValue) << diagnostic;
                    EXPECT_EQ(waits.fired, failWait);
                    EXPECT_EQ(JuicerTest::calls.nextQuery, cudaSuccess);
                    EXPECT_NE(diagnostic.find("event="), std::string::npos);
                    EXPECT_FALSE(resources.filmComplete);
                    EXPECT_TRUE(trace.copies.empty());
                    EXPECT_EQ(JuicerTest::calls.scanErrorReadbacks, reads);
                    EXPECT_EQ(cudaEventQuery(producer.event), cudaErrorNotReady);
                    continue;
                }
                ASSERT_EQ(outcome.status.category, FJ_STATUS_SUCCESS) << diagnostic;
                if (dependency == Dependency::Warm) {
                    EXPECT_EQ(waits.successfulWaits, 0U);
                    ASSERT_EQ(cudaMemcpyAsync(readback, outputs[i], sizeof(expected), cudaMemcpyDeviceToHost, readers[i]), cudaSuccess);
                    ASSERT_EQ(cudaStreamSynchronize(readers[i]), cudaSuccess);
                    EXPECT_EQ(*readback, expected);
                } else {
                    EXPECT_GE(waits.successfulWaits, 1U);
                    EXPECT_EQ(cudaStreamQuery(readers[i]), cudaErrorNotReady);
                }
                if (dependency == Dependency::TwoUploads && i == 0) {
                    const auto& writer = trace.fences.back();
                    ASSERT_TRUE(writer.upload && writer.recorded);
                    secondProducer = writer.event;
                    EXPECT_NE(secondProducer, producer.event);
                    EXPECT_EQ(cudaEventQuery(secondProducer), cudaErrorNotReady);
                } else if (secondProducer) {
                    EXPECT_EQ(waits.secondWaits, 1U);
                }
                EXPECT_EQ(trace.copies.empty(), !(failWait || failQuery || ((dependency == Dependency::TwoUploads || dependency == Dependency::Overwrite) && i == 0)));
                EXPECT_FALSE(pending.finished.load());
                EXPECT_FALSE(pending.timedOut.load());
                EXPECT_EQ(cudaStreamQuery(stream), cudaErrorNotReady);
                if (dependency == Dependency::Overwrite) {
                    break;
                }
            }
            pending.release();
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            EXPECT_FALSE(pending.timedOut.load());
            EXPECT_TRUE(pending.finished.load());
            ASSERT_NO_FATAL_FAILURE(compare({kFilmDensity, kD50, 0.F}));
            Words actual{};
            ASSERT_EQ(cudaMemcpy(actual.data(), output, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_EQ(actual, expected);
            for (std::size_t i = 0; i < readers.size(); ++i) {
                if ((i == 0 && (failWait || failQuery)) || (i == 1 && dependency == Dependency::Overwrite)) {
                    continue;
                }
                ASSERT_EQ(cudaStreamSynchronize(readers[i]), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(actual.data(), outputs[i], sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
                EXPECT_EQ(actual, expected);
            }
        }
        std::array<cudaStream_t, 2> readers{};
        std::array<float*, 2> outputs{};
        Words* readback = nullptr;
    };

    TEST_F(TableStreams, SameContextFramesOverlapOnDistinctStreams) {
        check_dependency(Dependency::Warm);
    }
    TEST_F(TableStreams, BothReadersJoinColdProducer) {
        check_dependency(Dependency::Cold);
    }
    TEST_F(TableStreams, ThirdStreamJoinsBothProducers) {
        check_dependency(Dependency::TwoUploads);
    }
    TEST_F(TableStreams, FailedWaitRetainsProducer) {
        check_dependency(Dependency::WaitFailure);
    }
    TEST_F(TableStreams, FailedQueryRetainsProducer) {
        check_dependency(Dependency::QueryFailure);
    }
    TEST_F(TableStreams, OverwriteJoinsReader) {
        check_dependency(Dependency::Overwrite);
    }

    TEST_F(ProductionScan, RejectionKeepsPriorUsePending) {
        const Input backing;
        const auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        ASSERT_EQ(render(input, 1).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        reset();

        CUcontext context = nullptr;
        ASSERT_EQ(cuCtxGetCurrent(&context), CUDA_SUCCESS);
        cudaStream_t other = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking), cudaSuccess);
        const auto destroyStream = [](cudaStream_t value) {
            EXPECT_EQ(cudaStreamDestroy(value), cudaSuccess);
        };
        const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(destroyStream)> ownedStream(other, destroyStream);
        StreamWork pending;
        pending.stream = stream;
        JuicerTest::calls.failedStream = stream;
        JuicerTest::calls.streamWaitFault = cudaErrorInvalidValue;
        const FjAbortCallback faultFence{[](void* user) -> std::uint32_t {
                                             const auto next = StreamWork::after_scan(user);
                                             if (static_cast<StreamWork*>(user)->queries == 3) {
                                                 JuicerTest::calls.nextRecord = cudaErrorInvalidResourceHandle;
                                             }
                                             return next;
                                         },
                                         &pending};
        ASSERT_EQ(render(input, 2, faultFence).status.native_code, cudaErrorInvalidResourceHandle) << diagnostic;
        ASSERT_EQ(cudaStreamQuery(stream), cudaErrorNotReady);

        frame.stream = reinterpret_cast<std::uintptr_t>(other);
        JuicerTest::calls.failedStream = other;
        const auto waits = JuicerTest::calls.synchronizations;
        const auto rejected = render(input, 3);
        EXPECT_EQ(rejected.status.category, FJ_STATUS_PREPARATION_FAILURE) << diagnostic;
        EXPECT_NE(diagnostic.find("quarantined"), std::string::npos);
        EXPECT_GT(JuicerTest::calls.synchronizations, waits) << "the rejected frame did not attempt abort fencing";
        EXPECT_EQ(cudaStreamSynchronize(other), cudaSuccess);
        EXPECT_EQ(cudaStreamQuery(stream), cudaErrorNotReady);
        JuicerTest::calls.streamWaitFault = cudaSuccess;

        std::promise<void> barrierEntered;
        auto barrier = barrierEntered.get_future();
        auto retiring = std::async(std::launch::async, [&] {
            if (cuCtxSetCurrent(context) != CUDA_SUCCESS) {
                return false;
            }
            JuicerTest::calls.beforeContextSynchronization = [](void* user) {
                static_cast<std::promise<void>*>(user)->set_value();
            };
            JuicerTest::calls.beforeContextSynchronizationUser = &barrierEntered;
            return fj_cuda_shutdown(owner, nullptr).category == FJ_STATUS_SUCCESS;
        });
        const bool stillPending = barrier.wait_for(std::chrono::seconds(2)) == std::future_status::ready &&
                                  retiring.wait_for(std::chrono::milliseconds(50)) == std::future_status::timeout &&
                                  !pending.finished.load();
        pending.release();
        EXPECT_TRUE(retiring.get()) << "could not retire after the original stream completed";
        EXPECT_TRUE(stillPending) << "the completed rejected stream displaced the original completion obligation";
    }

    TEST_F(ProductionScan, RecheckContextAndStreamOnAdmission) {
        const Input backing;
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        input.auto_exposure = meter;
        const auto selected = submission(input, 1);
        FjCudaContext context{};
        ASSERT_EQ(fj_cuda_inspect(owner, &frame, &context, nullptr).category, FJ_STATUS_SUCCESS);
        CUcontext original = nullptr;
        ASSERT_EQ(cuCtxGetCurrent(&original), CUDA_SUCCESS);
        CUcontext foreign = nullptr;
        ASSERT_EQ(cuCtxCreate(&foreign, nullptr, 0, 0), CUDA_SUCCESS);
        cudaStream_t foreignStream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&foreignStream, cudaStreamNonBlocking), cudaSuccess);
        const auto copies = JuicerTest::calls.copies;
        const auto moved = fj_cuda_render(owner, &context, &frame, &selected, &input, nullptr, {}, nullptr);
        EXPECT_NE(moved.status.category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(moved.flags, 0U);
        ASSERT_EQ(cuCtxSetCurrent(original), CUDA_SUCCESS);
        auto wrong = frame;
        wrong.stream = reinterpret_cast<std::uintptr_t>(foreignStream);
        const auto result = fj_cuda_render(owner, &context, &wrong, &selected, &input, nullptr, {}, nullptr);
        EXPECT_EQ(result.status.category, FJ_STATUS_UNSUPPORTED_INPUT);
        EXPECT_EQ(result.flags, 0U);
        EXPECT_EQ(JuicerTest::calls.copies, copies);
        ASSERT_EQ(cuCtxSetCurrent(foreign), CUDA_SUCCESS);
        EXPECT_EQ(cudaStreamDestroy(foreignStream), cudaSuccess);
        EXPECT_EQ(cuCtxDestroy(foreign), CUDA_SUCCESS);
        ASSERT_EQ(cuCtxSetCurrent(original), CUDA_SUCCESS);
        ASSERT_EQ(render(input, 1).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        compare({kFilmDensity, kD50, 0.F});
    }

    TEST_F(ProductionScan, AbortKeepsFrameUseFailure) {
        const Input backing;
        const auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        ASSERT_EQ(render(input, 1).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        reset();
        unsigned queries = 0;
        const FjAbortCallback injectAfterScan{
            [](void* user) -> std::uint32_t {
                auto& count = *static_cast<unsigned*>(user);
                if (++count == 3) {
                    JuicerTest::calls.nextRecord = cudaErrorInvalidResourceHandle;
                    JuicerTest::calls.nextSynchronization = cudaErrorInvalidValue;
                }
                return 0;
            },
            &queries};
        const auto syncs = JuicerTest::calls.synchronizations;
        const auto result = render(input, 2, injectAfterScan);
        ASSERT_EQ(queries, 3U);
        EXPECT_EQ(result.status.category, FJ_STATUS_CUDA_FAILURE) << diagnostic;
        EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(result.status.native_code, cudaErrorInvalidResourceHandle);
        EXPECT_NE(diagnostic.find("cudaEventRecord(frame use)"), std::string::npos) << diagnostic;
        EXPECT_NE(diagnostic.find("cudaStreamSynchronize(frame use)"), std::string::npos) << diagnostic;
        EXPECT_EQ(JuicerTest::calls.synchronizations, syncs + 2);
        EXPECT_EQ(cudaStreamQuery(stream), cudaSuccess);
        compare({kFilmDensity, kD50, 0.F});
        ASSERT_EQ(fj_cuda_retire_instance(owner, 1, nullptr).category, FJ_STATUS_SUCCESS);
        ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
        const auto destroyed = fj_cuda_destroy(owner, nullptr);
        owner = nullptr;
        ASSERT_EQ(destroyed.category, FJ_STATUS_SUCCESS);
        ASSERT_EQ(fj_cuda_create(&owner, nullptr).category, FJ_STATUS_SUCCESS);
        reset();
        ASSERT_EQ(render(input, 3).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        compare({kFilmDensity, kD50, 0.F});
    }

    class GrainOwnerFence : public ProductionScan, public testing::WithParamInterface<bool> {};

    TEST_F(ProductionScan, RetirementExceptionWithoutAllocation) {
        FjCudaContext context{};
        ASSERT_EQ(fj_cuda_inspect(owner, &frame, &context, nullptr).category, FJ_STATUS_SUCCESS);
        const FjCudaRetirement identity{context, 0, 0};
        for (int fault = 0; fault < 3; ++fault) {
            JuicerTest::failureHook = [fault](JuicerTest::FailurePoint point, JuicerCuda::Failure*) {
                if (point == JuicerTest::FailurePoint::ContextRetirement) {
                    if (fault == 1) {
                        JuicerCuda::ExecutionFailure exception{{{FJ_STATUS_CUDA_FAILURE, FJ_API_CUDA_RUNTIME, cudaErrorInvalidValue}, "original typed context retirement diagnostic"}};
                        JuicerTest::fail_allocations(1);
                        throw std::move(exception);
                    }
                    if (fault == 2) {
                        const std::bad_alloc exception;
                        JuicerTest::fail_allocations(1);
                        throw std::bad_alloc{exception};
                    }
                    const std::runtime_error exception("original standard context retirement diagnostic");
                    JuicerTest::fail_allocations(1);
                    throw std::runtime_error{exception};
                }
                return false;
            };
            std::array<char, 128> text{};
            FjErrorBuffer error{text.data(), text.size(), 0};
            const auto result = fj_cuda_retire_context(owner, &identity, &error);
            const auto allocations = JuicerTest::allocation_fault_count();
            JuicerTest::failureHook = {};
            EXPECT_EQ(allocations, 0U);
            EXPECT_EQ(result.category, fault == 1 ? FJ_STATUS_CUDA_FAILURE : fault == 2 ? FJ_STATUS_ALLOCATION_FAILURE
                                                                                        : FJ_STATUS_INTERNAL_FAILURE);
            EXPECT_EQ(result.api, fault == 1 ? FJ_API_CUDA_RUNTIME : FJ_API_NONE);
            EXPECT_EQ(result.native_code, fault == 1 ? cudaErrorInvalidValue : 0);
            EXPECT_STREQ(text.data(), fault == 1 ? "original typed context retirement diagnostic" : fault == 2 ? "CUDA context retirement allocation failed"
                                                                                                               : "original standard context retirement diagnostic");
        }
        EXPECT_EQ(fj_cuda_retire_context(owner, &identity, nullptr).category, FJ_STATUS_SUCCESS);
    }

    TEST_F(ProductionScan, GrainCreateFailureAtAbi) {
        const Input backing;
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        const std::array<std::uint8_t, 1> noise{0};
        input.noise = {{noise.data(), noise.size()}, 1, 1, 1, {noise.data(), noise.size()}, {noise.data(), noise.size()}, 1, 1, 1, 1};
        auto& grain = input.grain;
        grain.flags = FJ_GRAIN_ACTIVE;
        grain.recipe_hash = 91;
        grain.render_extent = grain.full_frame_extent = {0, 0, kWidth, kHeight};
        grain.pixel_size_um = frame.pixel_size_um;
        grain.pitch_px = kHeight;
        grain.sublayer_count = 1;
        grain.debug_scale = grain.size_mix_gain = grain.size_mix_scale = grain.amplitude = 1.F;
        grain.chroma_mix = grain.chroma_independent_weight = 1.F;
        grain.size_mix_weights[0] = 1.F;
        grain.wang_cell_mm = 1.F;
        std::ranges::fill(grain.density_max_cmy, 1.F);
        std::ranges::fill(grain.n_particles_cmy, 1.F);
        std::ranges::fill(grain.od_particle_cmy, 0.1F);
        unsigned creates = 0;
        JuicerTest::failureHook = [&](JuicerTest::FailurePoint point, JuicerCuda::Failure* failure) {
            if (point == JuicerTest::FailurePoint::GrainCreate) {
                ++creates;
                JuicerCuda::set_failure(*failure, {FJ_STATUS_CUDA_FAILURE, FJ_API_CUDA_RUNTIME, cudaErrorInvalidValue}, "specific grain-static resource create diagnostic");
                return true;
            }
            return false;
        };
        const auto result = render(input, 1);
        JuicerTest::failureHook = {};
        EXPECT_EQ(creates, 1U);
        EXPECT_EQ(result.status.category, FJ_STATUS_CUDA_FAILURE);
        EXPECT_EQ(result.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(result.status.native_code, cudaErrorInvalidValue);
        EXPECT_EQ(diagnostic, "specific grain-static resource create diagnostic route=NegativeDirectScan");
    }

    TEST_P(GrainOwnerFence, FrameFailureStillFencesOwner) {
        const Input backing;
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        const std::array<std::uint8_t, 1> noise{0};
        input.noise = {{noise.data(), noise.size()}, 1, 1, 1, {noise.data(), noise.size()}, {noise.data(), noise.size()}, 1, 1, 1, 1};
        auto& grain = input.grain;
        grain.flags = FJ_GRAIN_ACTIVE;
        grain.recipe_hash = 91;
        grain.render_extent = grain.full_frame_extent = {0, 0, kWidth, kHeight};
        grain.pixel_size_um = frame.pixel_size_um;
        grain.pitch_px = kHeight;
        grain.sublayer_count = 1;
        grain.debug_scale = grain.size_mix_gain = grain.size_mix_scale = grain.amplitude = 1.F;
        grain.chroma_mix = grain.chroma_independent_weight = 1.F;
        grain.size_mix_weights[0] = 1.F;
        grain.wang_cell_mm = 1.F;
        std::ranges::fill(grain.density_max_cmy, 1.F);
        std::ranges::fill(grain.n_particles_cmy, 1.F);
        std::ranges::fill(grain.od_particle_cmy, 0.1F);

        struct Injection {
            bool cancel = false;
            cudaStream_t stream = nullptr;
            unsigned queries = 0;
            std::size_t recordsAtFailure = 0;
        } injection{GetParam(), stream};
        const FjAbortCallback callback{[](void* user) -> std::uint32_t {
                                           auto& timing = *static_cast<Injection*>(user);
                                           if (++timing.queries != 3) {
                                               return FJ_ABORT_CONTINUE;
                                           }
                                           timing.recordsAtFailure = JuicerTest::calls.eventRecords;
                                           JuicerTest::calls.nextRecord = cudaErrorInvalidResourceHandle;
                                           JuicerTest::calls.failedStream = timing.stream;
                                           JuicerTest::calls.streamWaitFault = cudaErrorInvalidValue;
                                           return timing.cancel ? FJ_ABORT_REQUESTED : FJ_ABORT_CONTINUE;
                                       },
                                       &injection};
        const auto result = render(input, 1, callback);
        // Reaching the final callback requires the legacy grain route to have
        // bound scaleWork even though this direct route has no glare.
        ASSERT_EQ(injection.queries, 3U) << diagnostic;
        EXPECT_EQ(result.status.category, injection.cancel ? FJ_STATUS_CANCELLED : FJ_STATUS_CUDA_FAILURE) << diagnostic;
        if (!injection.cancel) {
            EXPECT_EQ(result.status.native_code, cudaErrorInvalidResourceHandle);
        }
        EXPECT_EQ(JuicerTest::calls.eventRecords, injection.recordsAtFailure + 1)
            << "grain static owner has no completion event";
        EXPECT_EQ(fj_cuda_retire_instance(owner, 1, nullptr).category, FJ_STATUS_SUCCESS);
        const auto contextWaits = JuicerTest::calls.contextSynchronizations;
        EXPECT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(JuicerTest::calls.contextSynchronizations, contextWaits + 1);
        JuicerTest::calls.streamWaitFault = cudaSuccess;
    }

    INSTANTIATE_TEST_SUITE_P(Completion, GrainOwnerFence, testing::Bool());

    TEST_F(ProductionScan, DestroySkipsLostInspectionEpoch) {
        const Input backing;
        const auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        ASSERT_EQ(render(input, 1).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        CUcontext current = nullptr;
        ASSERT_EQ(cuCtxGetCurrent(&current), CUDA_SUCCESS);
        ASSERT_NE(current, nullptr);

        CUcontext other = nullptr;
        ASSERT_EQ(cuCtxCreate(&other, nullptr, 0, 0), CUDA_SUCCESS);
        const auto destroyOther = [current](CUcontext context) {
            EXPECT_EQ(cuCtxSetCurrent(current), CUDA_SUCCESS);
            EXPECT_EQ(cuCtxDestroy(context), CUDA_SUCCESS);
        };
        std::unique_ptr<std::remove_pointer_t<CUcontext>, decltype(destroyOther)> otherContext(other, destroyOther);
        CUdeviceptr otherSource = 0, otherOutput = 0;
        ASSERT_EQ(cuMemAlloc(&otherSource, sizeof(pixels)), CUDA_SUCCESS);
        ASSERT_EQ(cuMemAlloc(&otherOutput, sizeof(pixels)), CUDA_SUCCESS);
        auto otherFrame = frame;
        otherFrame.source.address = otherSource;
        otherFrame.destination.address = otherOutput;
        otherFrame.stream = 0;
        otherFrame.flags = 0;
        FjCudaContext inspected{};
        ASSERT_EQ(fj_cuda_inspect(owner, &otherFrame, &inspected, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(inspected.context, reinterpret_cast<std::uintptr_t>(other));
        EXPECT_NE(inspected.epoch, 0U);
        ASSERT_EQ(cuMemFree(otherOutput), CUDA_SUCCESS);
        ASSERT_EQ(cuMemFree(otherSource), CUDA_SUCCESS);
        otherContext.reset();
        CUcontext restored = nullptr;
        ASSERT_EQ(cuCtxGetCurrent(&restored), CUDA_SUCCESS);
        ASSERT_EQ(restored, current);

        std::array<char, 512> message{};
        FjErrorBuffer error{message.data(), message.size(), 0};
        EXPECT_EQ(fj_cuda_destroy(std::exchange(owner, nullptr), &error).category, FJ_STATUS_SUCCESS) << message.data();
    }

    TEST_F(ProductionScan, SyncLossRetiresOnlyFailedEpoch) {
        namespace Registry = JuicerCuda::ResourceManager;
        const Input backing;
        auto input = backing.prepared(FJ_ROUTE_NEGATIVE_DIRECT, Schedule::Source);
        auto id = std::uint64_t{1};
        ASSERT_EQ(render(input, id++).status.category, FJ_STATUS_SUCCESS) << diagnostic;
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        CUcontext current = nullptr;
        ASSERT_EQ(cuCtxGetCurrent(&current), CUDA_SUCCESS);
        ASSERT_NE(current, nullptr);
        CUcontext other = nullptr;
        ASSERT_EQ(cuCtxCreate(&other, nullptr, 0, 0), CUDA_SUCCESS);
        const auto destroyOther = [](CUcontext context) {
            EXPECT_EQ(cuCtxDestroy(context), CUDA_SUCCESS);
        };
        const std::unique_ptr<std::remove_pointer_t<CUcontext>, decltype(destroyOther)> otherContext(other, destroyOther);
        ASSERT_EQ(cuCtxSetCurrent(current), CUDA_SUCCESS);
        const Registry::DeviceContextKey key{0, current}, otherKey{0, other};
        const auto otherEpoch = Registry::registry_inspect_context(otherKey);
        ASSERT_NE(otherEpoch, 0U);

        enum class LossSite : std::uint8_t {
            FrameUse,
            AbortFence,
            ImplicitCompletion,
            FrameUseThenImplicitCompletion,
            PinnedOverwrite
        };
        for (const auto site : {LossSite::FrameUse, LossSite::AbortFence, LossSite::ImplicitCompletion, LossSite::FrameUseThenImplicitCompletion, LossSite::PinnedOverwrite}) {
            SCOPED_TRACE(static_cast<int>(site));
            const auto previous = Registry::registry_inspect_context(key);
            ASSERT_NE(previous, 0U);
            if (site == LossSite::PinnedOverwrite) {
                ++input.film_development.density_curves_hash;
                ++input.film_development.hash;
                ++input.recipe_hash;
            }
            reset();
            input.auto_exposure = meter;
            auto inputFrame = frame;
            const bool implicit = site == LossSite::ImplicitCompletion || site == LossSite::FrameUseThenImplicitCompletion;
            if (implicit) {
                inputFrame.flags = 0;
                inputFrame.stream = 0;
            }
            std::array<char, 2048> text{};
            FjErrorBuffer error{text.data(), text.size(), 0};
            FjCudaContext context{};
            ASSERT_EQ(fj_cuda_inspect(owner, &inputFrame, &context, &error).category, FJ_STATUS_SUCCESS);
            const auto selected = submission(input, id++);
            struct Query {
                LossSite site = LossSite::FrameUse;
                unsigned count = 0;
            } query{site};
            FjAbortCallback abort{};
            const auto copies = JuicerTest::calls.copies;
            const auto syncs = JuicerTest::calls.synchronizations;
            const auto records = JuicerTest::calls.eventRecords;
            if (site == LossSite::PinnedOverwrite) {
                JuicerTest::calls.nextRecord = cudaErrorInvalidResourceHandle;
                JuicerTest::calls.nextSynchronization = cudaErrorContextIsDestroyed;
            } else {
                abort = {[](void* user) -> std::uint32_t {
                             auto& query = *static_cast<Query*>(user);
                             if (++query.count != 3) {
                                 return FJ_ABORT_CONTINUE;
                             }
                             if (query.site != LossSite::ImplicitCompletion) {
                                 JuicerTest::calls.nextRecord = cudaErrorInvalidResourceHandle;
                             }
                             if (query.site == LossSite::FrameUseThenImplicitCompletion) {
                                 // Rollback waits between the first fence and final completion.
                                 JuicerTest::calls.nextSynchronization = cudaErrorInvalidValue;
                                 JuicerTest::calls.scheduledSynchronization =
                                     JuicerTest::SynchronizationFault{JuicerTest::calls.synchronizations + 3, cudaErrorContextIsDestroyed};
                                 return FJ_ABORT_CONTINUE;
                             }
                             JuicerTest::calls.nextSynchronization = cudaErrorContextIsDestroyed;
                             return query.site == LossSite::FrameUse ? FJ_ABORT_CONTINUE : FJ_ABORT_REQUESTED;
                         },
                         &query};
            }
            const FjHostPreparation host{this, gaussian, nullptr};
            const auto outcome = fj_cuda_render(owner, &context, &inputFrame, &selected, &input, &host, abort, &error);
            EXPECT_EQ(JuicerTest::calls.nextRecord, cudaSuccess);
            EXPECT_EQ(JuicerTest::calls.nextSynchronization, cudaSuccess);
            EXPECT_FALSE(JuicerTest::calls.scheduledSynchronization);
            if (site == LossSite::PinnedOverwrite) {
                EXPECT_NE(std::string_view(text.data(), error.length).find("pinned staging"), std::string_view::npos) << text.data();
                EXPECT_EQ(JuicerTest::calls.copies, copies + 1);
                EXPECT_NE(JuicerTest::calls.lastStaging, nullptr);
            } else {
                EXPECT_EQ(query.count, 3U);
                if (site == LossSite::FrameUse || site == LossSite::FrameUseThenImplicitCompletion) {
                    EXPECT_NE(std::string_view(text.data(), error.length).find("frame use"), std::string_view::npos) << text.data();
                } else {
                    EXPECT_EQ(JuicerTest::calls.synchronizations, syncs + 1);
                    EXPECT_EQ(JuicerTest::calls.eventRecords, records + (implicit ? 1 : 0));
                    if (implicit) {
                        EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
                    }
                    compare({kFilmDensity, kD50, 0.F});
                }
            }
            if (site == LossSite::FrameUseThenImplicitCompletion) {
                EXPECT_EQ(JuicerTest::calls.synchronizations, syncs + 3);
                EXPECT_EQ(cudaStreamQuery(nullptr), cudaSuccess);
                compare({kFilmDensity, kD50, 0.F});
            }
            ASSERT_NE(outcome.flags & FJ_RENDER_CONTEXT_LOSS_PENDING, 0U);
            EXPECT_NE(outcome.flags & FJ_RENDER_ADMITTED, 0U);
            EXPECT_EQ(outcome.retirement.context.device_id, context.device_id);
            EXPECT_EQ(outcome.retirement.context.context, context.context);
            EXPECT_EQ(outcome.retirement.context.epoch, context.epoch);
            EXPECT_EQ(outcome.retirement.instance_token, selected.instance_token);
            EXPECT_EQ(outcome.retirement.submission_id, selected.submission_id);
            // Admission is already closed for this epoch, before retirement.
            EXPECT_EQ(render(input, id++).status.category, FJ_STATUS_CONTEXT_EPOCH_RETIRING);
            EXPECT_NE(diagnostic.find("retiring"), std::string::npos) << diagnostic;
            const FjCudaRetirement wrongId{context, selected.instance_token, selected.submission_id + 1};
            EXPECT_NE(fj_cuda_retire_context(owner, &wrongId, nullptr).category, FJ_STATUS_SUCCESS);
            ASSERT_EQ(fj_cuda_retire_context(owner, &outcome.retirement, nullptr).category, FJ_STATUS_SUCCESS);
            const auto status = outcome.status;
            if (site == LossSite::AbortFence) {
                EXPECT_EQ(status.category, FJ_STATUS_CANCELLED);
                EXPECT_EQ(status.api, FJ_API_NONE);
                EXPECT_EQ(status.native_code, 0);
            } else if (site == LossSite::ImplicitCompletion) {
                EXPECT_EQ(status.category, FJ_STATUS_CONTEXT_LOSS);
                EXPECT_EQ(status.api, FJ_API_CUDA_RUNTIME);
                EXPECT_EQ(status.native_code, cudaErrorContextIsDestroyed);
            } else {
                EXPECT_EQ(status.category, FJ_STATUS_CUDA_FAILURE);
                EXPECT_EQ(status.api, FJ_API_CUDA_RUNTIME);
                EXPECT_EQ(status.native_code, cudaErrorInvalidResourceHandle);
            }
            std::vector<Registry::DeviceContextKey> live;
            Registry::registry_snapshot_context_keys(live);
            EXPECT_EQ(std::ranges::find(live, key), live.end());
            EXPECT_NE(std::ranges::find(live, otherKey), live.end());
            EXPECT_EQ(Registry::registry_inspect_context(otherKey), otherEpoch);
            reset();
            ASSERT_EQ(render(input, id++).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            compare({kFilmDensity, kD50, 0.F});
            const auto recovered = Registry::registry_inspect_context(key);
            EXPECT_NE(recovered, previous);
            const auto before = JuicerTest::calls.copies;
            const auto lateSelection = submission(input, id++);
            for (const auto* delayed : {&selected, &lateSelection}) {
                const auto stale = fj_cuda_render(owner, &context, &inputFrame, delayed, &input, &host, {}, nullptr);
                EXPECT_EQ(stale.status.category, FJ_STATUS_PREPARATION_FAILURE);
                EXPECT_EQ(stale.flags, 0U);
            }
            EXPECT_EQ(JuicerTest::calls.copies, before);
            for (int retry = 0; retry < 2; ++retry) {
                EXPECT_NE(fj_cuda_retire_context(owner, &outcome.retirement, nullptr).category, FJ_STATUS_SUCCESS);
            }
            EXPECT_EQ(Registry::registry_inspect_context(key), recovered);
            ASSERT_EQ(render(input, id - 2).status.category, FJ_STATUS_SUCCESS) << diagnostic;
            compare({kFilmDensity, kD50, 0.F});
        }
        const FjCudaRetirement otherIdentity{{0, reinterpret_cast<std::uintptr_t>(other), otherEpoch}, 0, 0};
        EXPECT_EQ(fj_cuda_retire_context(owner, &otherIdentity, nullptr).category, FJ_STATUS_SUCCESS);
    }
} // namespace
