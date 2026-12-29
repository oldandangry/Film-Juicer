#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "Cuda/JuicerCudaHostViews.h"
#include "Cuda/JuicerCudaResourceOperations.h"
#include "Cuda/ResourceManager/JuicerCudaResourceManager.h"
#include "Cuda/Resources/ResourceInternals.h"
#include "juicer_cuda_api.h"
#include "RenderValues.h"

#include "allocation_fault.h"
#include "observed_operations.h"

using JuicerTest::calls;

namespace {
    using Json = nlohmann::json;
    using JuicerCuda::PinnedUploadPurgeDisposition;
    using JuicerCuda::StagedHostUpload;
    constexpr std::size_t kCap = std::size_t{128} * 1024u * 1024u;
    constexpr std::size_t kStbnBytes = std::size_t{64} * 1024u * 1024u;
    constexpr std::size_t kFilmLutBytes = 589824;

    void require_cuda(cudaError_t error) {
        if (error != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(error));
        }
    }

    class UploadGate final {
    public:
        explicit UploadGate(cudaStream_t stream) : _stream(stream) {
            require_cuda(cudaLaunchHostFunc(stream, &UploadGate::wait, this));
        }
        UploadGate(const UploadGate&) = delete;
        UploadGate& operator=(const UploadGate&) = delete;
        ~UploadGate() {
            release();
            // The fixture checks CUDA completion; teardown must not throw while
            // ensuring that the callback no longer refers to this gate.
            (void)cudaStreamSynchronize(_stream);
        }
        void release() noexcept {
            try {
                {
                    const std::lock_guard lock(_mutex);
                    _released = true;
                }
                _condition.notify_all();
            } catch (...) {
                _timedOut.store(true);
            }
        }
        [[nodiscard]] bool timed_out() const {
            return _timedOut.load();
        }

    private:
        static void CUDART_CB wait(void* pointer) {
            auto& gate = *static_cast<UploadGate*>(pointer);
            try {
                std::unique_lock lock(gate._mutex);
                if (!gate._condition.wait_for(lock, std::chrono::seconds(10), [&] {
                        return gate._released;
                    })) {
                    gate._timedOut.store(true);
                }
            } catch (...) {
                gate._timedOut.store(true);
            }
        }
        std::mutex _mutex;
        std::condition_variable _condition;
        bool _released = false;
        cudaStream_t _stream = nullptr;
        std::atomic<bool> _timedOut{false};
    };

    struct PairedGates {
        UploadGate first;
        UploadGate second;

        explicit PairedGates(std::array<cudaStream_t, 2> streams) : first(streams[0]), second(streams[1]) {}
        PairedGates(const PairedGates&) = delete;
        PairedGates& operator=(const PairedGates&) = delete;
        ~PairedGates() {
            // Independent host callbacks can serialize. Open both before
            // either UploadGate destructor waits for its stream.
            release();
        }
        void release() noexcept {
            first.release();
            second.release();
        }
    };


    class PinnedUpload : public testing::Test {
    protected:
        void SetUp() override {
            calls = {};
            require_cuda(cudaSetDevice(0));
            require_cuda(cudaFree(nullptr));
            CUcontext context = nullptr;
            ASSERT_EQ(cuCtxGetCurrent(&context), CUDA_SUCCESS);
            ASSERT_NE(context, nullptr);
            key = {0, context};
            std::string diagnostic;
            ledger = JuicerCuda::DeviceAllocationLedger::create({0, 8192}, diagnostic);
            ASSERT_TRUE(ledger && ledger->bind_or_validate_cap(8192, diagnostic)) << diagnostic;
            resources = std::make_unique<JuicerCuda::Resources>(key, 1, ledger);
            require_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            require_cuda(cudaMalloc(&destination, kCap));
        }

        void TearDown() override {
            if (stream) {
                EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            }
            resources.reset();
            if (ledger) {
                EXPECT_EQ(ledger->snapshot().chargedBytes, 0);
            }
            EXPECT_TRUE(JuicerCuda::purge_pinned_upload_staging_for_context(key.deviceId, key.contextOpaque, 1, PinnedUploadPurgeDisposition::NormalRetire, failure)) << failure.diagnostic;
            if (destination) {
                EXPECT_EQ(cudaFree(destination), cudaSuccess);
            }
            if (stream) {
                EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
            }
        }

        bool upload(const void* source, std::size_t bytes, std::size_t offset = 0) {
            return JuicerCuda::enqueue_host_to_device_copy(*resources,
                                                           {"resource_test", "test source"},
                                                           static_cast<std::uint8_t*>(destination) + offset,
                                                           source,
                                                           bytes,
                                                           stream,
                                                           failure);
        }

        bool stage(StagedHostUpload& staged, const std::vector<std::uint8_t>& source, std::uint64_t epoch = 1) {
            return JuicerCuda::stage_host_to_device_copy(
                {key.deviceId, key.contextOpaque, epoch}, {"resource_test", "test source"}, source.data(), source.size(), staged, failure);
        }

        bool warm_stbn_pair(StagedHostUpload& held, const std::vector<std::uint8_t>& stbn) {
            StagedHostUpload idle;
            return stage(held, stbn) && stage(idle, stbn);
        }

        bool purge(std::uint64_t epoch = 1) {
            return JuicerCuda::purge_pinned_upload_staging_for_context(
                key.deviceId, key.contextOpaque, epoch, PinnedUploadPurgeDisposition::NormalRetire, failure);
        }

        bool upload_without_trim(const std::vector<std::uint8_t>& source, std::size_t offset) {
            // Fail an attempted free immediately, before it can wait on a gate.
            const auto prior = std::exchange(calls.nextFreeHost, cudaErrorInvalidValue);
            const bool uploaded = upload(source.data(), source.size(), offset);
            const auto untouched = std::exchange(calls.nextFreeHost, prior);
            EXPECT_EQ(untouched, cudaErrorInvalidValue) << "attempted to trim pinned memory";
            EXPECT_EQ(calls.successfulHostFrees, 0U);
            EXPECT_EQ(calls.uploadAllocations, 2U);
            EXPECT_EQ(JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load(), kCap);
            return uploaded;
        }

        template <typename T>
        std::vector<T> read(const void* pointer, std::size_t count) {
            std::vector<T> output(count);
            require_cuda(cudaMemcpy(output.data(), pointer, output.size() * sizeof(T), cudaMemcpyDeviceToHost));
            return output;
        }

        JuicerCuda::ResourceManager::DeviceContextKey key{};
        std::shared_ptr<JuicerCuda::DeviceAllocationLedger> ledger;
        std::unique_ptr<JuicerCuda::Resources> resources;
        cudaStream_t stream = nullptr;
        void* destination = nullptr;
        JuicerCuda::Failure failure;
    };

    TEST_F(PinnedUpload, MetadataAllocationFailurePrecedesAnyCudaHandleAcquisition) {
        const std::array source{0.25F, 0.5F};
        // Initialize the policy before fault injection and force a new block for this epoch.
        ASSERT_TRUE(JuicerCuda::purge_pinned_upload_staging_for_context(
            key.deviceId, key.contextOpaque, 1, PinnedUploadPurgeDisposition::NormalRetire, failure))
            << failure.diagnostic;
        const auto initialCharge = JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load();
        const auto before = calls.uploadAllocations;
        JuicerTest::fail_allocation_after(0);
        const bool uploaded = upload(source.data(), sizeof(source));
        EXPECT_TRUE(JuicerTest::take_allocation_fault());
        EXPECT_FALSE(uploaded);
        EXPECT_EQ(failure.diagnostic, "test source: pinned staging pool_insert_failed");
        EXPECT_EQ(calls.uploadAllocations, before);
        EXPECT_EQ(JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load(), initialCharge);
        EXPECT_EQ(calls.copies, 0U);
        EXPECT_TRUE(upload(source.data(), sizeof(source))) << failure.diagnostic;
        EXPECT_EQ(calls.uploadAllocations, before + 1);
    }

    TEST_F(PinnedUpload, SharedRangeMetadataFailurePreservesSiblingAndCharge) {
        const std::vector<std::uint8_t> stbn(kStbnBytes);
        const std::vector<std::uint8_t> firstHalf(kStbnBytes / 2, 0x52);
        const std::vector<std::uint8_t> secondHalf(kStbnBytes / 2, 0x73);
        StagedHostUpload held;
        ASSERT_TRUE(warm_stbn_pair(held, stbn));
        auto* const base = static_cast<std::uint8_t*>(calls.lastUploadAllocation);
        const auto expectMetadataFailure = [&](const std::vector<std::uint8_t>& source) {
            StagedHostUpload rejected;
            auto* const lastEvent = calls.lastUploadEvent;
            // With one owner and no in-flight copies, each of the local and
            // global refreshes allocates one probe vector before range selection.
            JuicerTest::fail_allocation_after(2);
            const bool staged = stage(rejected, source);
            EXPECT_TRUE(JuicerTest::take_allocation_fault());
            EXPECT_FALSE(staged);
            EXPECT_FALSE(rejected.reservation.staged);
            EXPECT_FALSE(rejected.capExceeded);
            EXPECT_EQ(failure.status.category, FJ_STATUS_PREPARATION_FAILURE);
            EXPECT_EQ(failure.status.api, FJ_API_NONE);
            EXPECT_FALSE(JuicerCuda::allocation_capacity_exhausted(failure));
            EXPECT_EQ(failure.diagnostic, "test source: pinned staging shared range metadata allocation failed");
            EXPECT_EQ(calls.lastUploadEvent, lastEvent);
            EXPECT_EQ(calls.uploadAllocations, 2U);
            EXPECT_EQ(calls.successfulHostFrees, 0U);
            EXPECT_EQ(JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load(), kCap);
        };

        StagedHostUpload tail;
        {
            StagedHostUpload sibling;
            ASSERT_TRUE(stage(sibling, firstHalf));
            ASSERT_EQ(sibling.reservation.stagingPtr, base);
            // Appending at the tail requires a second slot.
            expectMetadataFailure(secondHalf);
            ASSERT_TRUE(stage(tail, secondHalf)) << failure.diagnostic;
            ASSERT_EQ(tail.reservation.stagingPtr, base + firstHalf.size());
            EXPECT_NE(tail.reservation.doneEventOpaque, sibling.reservation.doneEventOpaque);
            EXPECT_TRUE(std::equal(firstHalf.begin(), firstHalf.end(), base));
        }
        // The only free interval now precedes the reserved tail. Finding it
        // requires temporary storage for the occupied intervals.
        expectMetadataFailure(firstHalf);
        StagedHostUpload gap;
        ASSERT_TRUE(stage(gap, firstHalf)) << failure.diagnostic;
        EXPECT_EQ(gap.reservation.stagingPtr, base);
        EXPECT_TRUE(std::equal(secondHalf.begin(), secondHalf.end(), base + firstHalf.size()));
    }

    TEST_F(PinnedUpload, UnpublishedBlockRetainsBothHandlesAndCapacityUntilRetry) {
        const std::array source{0.25F, 0.5F};
        const auto charged = [] {
            return JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load();
        };
        const auto initialCharge = charged();
        const auto eventDestroys = calls.successfulEventDestroys;
        const auto hostFrees = calls.successfulHostFrees;
        // Return a real event along with a synthetic creation failure so both
        // of the unpublished handles are present on the rollback path.
        calls.nextCreateUploadEvent = cudaErrorInvalidResourceHandle;
        calls.nextDestroyEvent = cudaErrorContextIsDestroyed;
        calls.nextFreeHost = cudaErrorInvalidValue;
        EXPECT_FALSE(upload(source.data(), sizeof(source)));
        auto* const retainedPointer = calls.lastUploadAllocation;
        auto* const retainedEvent = calls.lastUploadEvent;
        ASSERT_NE(retainedPointer, nullptr);
        ASSERT_NE(retainedEvent, nullptr);
        EXPECT_EQ(failure.status.native_code, cudaErrorInvalidResourceHandle);
        EXPECT_TRUE(JuicerCuda::context_loss(failure));
        EXPECT_EQ(charged(), initialCharge + sizeof(source));
        EXPECT_EQ(calls.successfulEventDestroys, eventDestroys);
        EXPECT_EQ(calls.successfulHostFrees, hostFrees);
        EXPECT_EQ(calls.nextDestroyEvent, cudaSuccess);
        EXPECT_EQ(calls.nextFreeHost, cudaSuccess);
        EXPECT_EQ(calls.copies, 0U);

        ASSERT_TRUE(JuicerCuda::purge_pinned_upload_staging_for_context(
            key.deviceId, key.contextOpaque, 1, PinnedUploadPurgeDisposition::NormalRetire, failure))
            << failure.diagnostic;
        EXPECT_EQ(charged(), initialCharge);
        EXPECT_EQ(calls.successfulEventDestroys, eventDestroys + 1);
        EXPECT_EQ(calls.successfulHostFrees, hostFrees + 1);
        EXPECT_EQ(calls.lastDestroyedEvent, retainedEvent);
        EXPECT_EQ(calls.lastHostFree, retainedPointer);
        ASSERT_TRUE(JuicerCuda::purge_pinned_upload_staging_for_context(
            key.deviceId, key.contextOpaque, 1, PinnedUploadPurgeDisposition::NormalRetire, failure));
        EXPECT_EQ(calls.successfulEventDestroys, eventDestroys + 1);
        EXPECT_EQ(calls.successfulHostFrees, hostFrees + 1);
    }

    struct PrintUploadInput {
        std::array<float, 2> axis{-2.0f, 0.0f};
        std::array<std::array<float, 3>, 2> density{{{0.25f, 0.5f, 0.75f}, {1.0f, 1.25f, 1.5f}}};
        std::array<std::array<float, 3>, Spectral::kNumSamples> spectra{};
        std::array<std::array<float, 3>, Spectral::kNumSamples> sensitivities{};
        std::array<float, Spectral::kNumSamples> base{};
        JuicerCuda::PrintResourceInput input;

        PrintUploadInput() {
            base.fill(1.0f);
            input.descriptors.profileTablesHash = 1;
            input.descriptors.filmDensityTablesHash = 1;
            input.descriptors.mainIlluminantHash = 1;
            input.filmChannelDensityCmy = JuicerCuda::ThreeChannelSamplesView(spectra);
            input.filmBaseDensity = base;
            input.printLogExposure = axis;
            input.printDensityCurvesCmy = JuicerCuda::ThreeChannelSamplesView(density);
            input.printSensitivityCmy = JuicerCuda::ThreeChannelSamplesView(sensitivities);
        }

        void change_curve(std::uint64_t hash) {
            axis = {-1.5f, 0.5f};
            density[0][0] = 0.375f;
            density[1][0] = 1.125f;
            input.descriptors.profileTablesHash = hash;
        }

        [[nodiscard]] std::array<float, 2> cyan_samples() const {
            return {density[0][0], density[1][0]};
        }
    };


    std::array<float, 81> preflash_light(const Json& row) {
        const auto words = row.at("filtered_illuminant").get<std::array<std::uint32_t, 81>>();
        std::array<float, 81> light{};
        std::ranges::transform(words, light.begin(), [](std::uint32_t word) {
            return std::bit_cast<float>(word);
        });
        return light;
    }

    TEST_F(PinnedUpload, PrintResidencyAndFailedPreflashOverwrite) {
        const std::filesystem::path directory(JUICER_PREFLASH_FIXTURES);
        const auto manifest = Json::parse(std::ifstream(directory / "manifest.json"));
        const auto fixture = Json::parse(std::ifstream(directory /
                                                       manifest.at("presets").at(JUICER_TEST_PRESET_NAME).at("cases").get<std::string>()));
        const auto& cases = fixture.at("cases");
        ASSERT_EQ(cases.at(0).at("id"), "preflash-unit");
        ASSERT_EQ(cases.at(2).at("id"), "preflash-pattern");
        const auto lightA = preflash_light(cases.at(0));
        const auto lightB = preflash_light(cases.at(2));
        ASSERT_NE(lightA, lightB);
        PrintUploadInput print;
        print.input.mainIlluminant = lightA;
        print.input.descriptors.preflashActive = true;
        print.input.descriptors.preflashIlluminantHash = 1;
        print.input.preflashIlluminant = lightA;
        const auto prepare = [&] {
            if (!JuicerCuda::wait_for_table_uploads(*resources, stream, failure)) {
                return false;
            }
            const bool result = JuicerCuda::prepare_print_resources(*resources, print.input, stream, failure);
            JuicerCuda::Failure fence;
            EXPECT_TRUE(JuicerCuda::record_frame_use_event(*resources, stream, "direct table test", fence).succeeded()) << fence.diagnostic;
            return result;
        };
        ASSERT_TRUE(prepare()) << failure.diagnostic;
        require_cuda(cudaStreamSynchronize(stream));
        const auto* mainSlot = resources->printIllumFiltered;
        const auto filmHash = resources->printFilmDensityTablesDescriptorHash;
        const auto* preflashSlot = resources->printPreflashIllumFiltered;
        const auto* paperSlot = resources->printDcC.x;
        const auto charge = ledger->snapshot().chargedBytes;
        ASSERT_GT(charge, 0U);
        EXPECT_EQ(resources->printMainIlluminantDescriptorHash, 1U);
        EXPECT_EQ(resources->printPreflashIlluminantDescriptorHash, 1U);
        ASSERT_EQ(read<float>(preflashSlot, lightA.size()), std::vector<float>(lightA.begin(), lightA.end()));

        calls.copies = 0;
        calls.copyBytes = 0;
        ASSERT_TRUE(prepare()) << failure.diagnostic;
        EXPECT_EQ(calls.copies, 0U);
        EXPECT_EQ(calls.copyBytes, 0U);

        print.change_curve(2);
        ASSERT_TRUE(prepare()) << failure.diagnostic;
        require_cuda(cudaStreamSynchronize(stream));
        EXPECT_EQ(calls.copies, 7U);
        EXPECT_EQ(calls.copyBytes, sizeof(float) * (4 * print.axis.size() + 3 * print.sensitivities.size()));
        EXPECT_EQ(resources->printProfileTablesDescriptorHash, 2U);
        EXPECT_EQ(resources->printIllumFiltered, mainSlot);
        EXPECT_EQ(resources->printFilmDensityTablesDescriptorHash, filmHash);
        EXPECT_EQ(resources->printPreflashIllumFiltered, preflashSlot);
        EXPECT_EQ(ledger->snapshot().chargedBytes, charge);
        ASSERT_EQ(resources->printDcC.x, paperSlot);
        EXPECT_EQ(read<float>(paperSlot, print.axis.size()), std::vector<float>(print.axis.begin(), print.axis.end()));
        const auto cyan = print.cyan_samples();
        EXPECT_EQ(read<float>(resources->printDcC.y, cyan.size()), std::vector<float>(cyan.begin(), cyan.end()));

        for (const auto key : {2U, 1U}) {
            const auto& light = key == 2U ? lightB : lightA;
            print.input.descriptors.mainIlluminantHash = key;
            print.input.mainIlluminant = light;
            calls.copies = 0;
            calls.copyBytes = 0;
            ASSERT_TRUE(prepare()) << failure.diagnostic;
            require_cuda(cudaStreamSynchronize(stream));
            EXPECT_EQ(calls.copies, 1U);
            EXPECT_EQ(calls.copyBytes, sizeof(light));
            EXPECT_EQ(resources->printMainIlluminantDescriptorHash, key);
            ASSERT_EQ(resources->printIllumFiltered, mainSlot);
            EXPECT_EQ(read<float>(mainSlot, light.size()), std::vector<float>(light.begin(), light.end()));
            EXPECT_EQ(resources->printPreflashIllumFiltered, preflashSlot);
            EXPECT_EQ(resources->printPreflashIlluminantDescriptorHash, 1U);
            EXPECT_EQ(resources->printFilmDensityTablesDescriptorHash, filmHash);
            EXPECT_EQ(resources->printProfileTablesDescriptorHash, 2U);
            EXPECT_EQ(ledger->snapshot().chargedBytes, charge);
            ASSERT_TRUE(prepare()) << failure.diagnostic;
            EXPECT_EQ(calls.copies, 1U);
        }

        print.input.descriptors.preflashIlluminantHash = 2;
        print.input.preflashIlluminant = lightB;
        calls.copies = 0;
        calls.copyBytes = 0;
        calls.nextCopy = cudaErrorInvalidValue;
        EXPECT_FALSE(prepare());
        EXPECT_EQ(failure.status.category, FJ_STATUS_CUDA_FAILURE);
        EXPECT_EQ(failure.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(failure.status.native_code, cudaErrorInvalidValue);
        EXPECT_EQ(resources->printPreflashIlluminantDescriptorHash, 0U);
        EXPECT_FALSE(resources->printPreflashComplete);
        EXPECT_TRUE(resources->printFilmDensityComplete && resources->printProfileComplete && resources->printMainComplete);
        EXPECT_EQ(calls.copies, 0U);
        EXPECT_EQ(calls.copyBytes, 0U);
        ASSERT_TRUE(prepare()) << failure.diagnostic;
        require_cuda(cudaStreamSynchronize(stream));
        EXPECT_EQ(calls.copies, 1U);
        EXPECT_EQ(calls.copyBytes, sizeof(lightB));
        EXPECT_EQ(resources->printPreflashIlluminantDescriptorHash, 2U);
        EXPECT_EQ(resources->printPreflashIllumFiltered, preflashSlot);
        EXPECT_EQ(read<float>(preflashSlot, lightB.size()), std::vector<float>(lightB.begin(), lightB.end()));
        EXPECT_EQ(ledger->snapshot().chargedBytes, charge);
        ASSERT_TRUE(prepare()) << failure.diagnostic;
        EXPECT_EQ(calls.copies, 1U);
        EXPECT_EQ(calls.copyBytes, sizeof(lightB));

        print.input.descriptors.preflashActive = false;
        print.input.descriptors.preflashIlluminantHash = 0;
        print.input.preflashIlluminant = {};
        calls.copies = 0;
        calls.copyBytes = 0;
        ASSERT_TRUE(prepare()) << failure.diagnostic;
        EXPECT_EQ(calls.copies, 0U);
        EXPECT_EQ(calls.copyBytes, 0U);
        EXPECT_EQ(resources->printPreflashIllumFiltered, nullptr);
        EXPECT_EQ(resources->printPreflashIlluminantDescriptorHash, 0U);
        EXPECT_EQ(resources->printIllumFiltered, mainSlot);
        print.input.descriptors.preflashActive = true;
        print.input.descriptors.preflashIlluminantHash = 2;
        print.input.preflashIlluminant = lightB;
        ASSERT_TRUE(prepare()) << failure.diagnostic;
        require_cuda(cudaStreamSynchronize(stream));
        ASSERT_NE(resources->printPreflashIllumFiltered, nullptr);
        EXPECT_EQ(calls.copies, 1U);
        EXPECT_EQ(calls.copyBytes, sizeof(lightB));
        EXPECT_EQ(read<float>(resources->printPreflashIllumFiltered, lightB.size()), std::vector<float>(lightB.begin(), lightB.end()));
        ASSERT_TRUE(prepare()) << failure.diagnostic;
        EXPECT_EQ(calls.copies, 1U);
        EXPECT_EQ(resources->printIllumFiltered, mainSlot);
    }

    TEST_F(PinnedUpload, FilmCopiesLeaveStbnStagingAvailable) {
        std::vector<std::uint8_t> stbn(kStbnBytes, 0x31);
        const std::vector<std::uint8_t> filmLut(kFilmLutBytes, 0x52);
        const std::vector<std::uint8_t> density(1024, 0x73);
        const auto* const output = static_cast<std::uint8_t*>(destination);
        const std::size_t densityOffset = kStbnBytes + filmLut.size();
        ASSERT_TRUE(upload(stbn.data(), stbn.size())) << failure.diagnostic;
        require_cuda(cudaStreamSynchronize(stream));
        const auto* const warmBlock = calls.lastStaging;
        std::ranges::fill(stbn, 0x69);

        UploadGate gate(stream);
        ASSERT_TRUE(upload(filmLut.data(), filmLut.size(), kStbnBytes)) << failure.diagnostic;
        auto* const filmDone = calls.lastEvent;
        ASSERT_TRUE(upload(density.data(), density.size(), densityOffset)) << failure.diagnostic;
        ASSERT_TRUE(upload(stbn.data(), stbn.size())) << failure.diagnostic;
        EXPECT_EQ(calls.lastStaging, warmBlock);
        EXPECT_EQ(cudaEventQuery(filmDone), cudaErrorNotReady);
        EXPECT_EQ(JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load(),
                  kStbnBytes + filmLut.size() + density.size());

        gate.release();
        require_cuda(cudaStreamSynchronize(stream));
        EXPECT_FALSE(gate.timed_out());
        EXPECT_EQ(read<std::uint8_t>(output, stbn.size()), stbn);
        EXPECT_EQ(read<std::uint8_t>(output + kStbnBytes, filmLut.size()), filmLut);
        EXPECT_EQ(read<std::uint8_t>(output + densityOffset, density.size()), density);
    }

    TEST_F(PinnedUpload, WangCopiesFitWhileStbnIsPending) {
        std::vector<std::uint8_t> stbn(kStbnBytes, 0x31);
        const std::vector<std::uint8_t> filmLut(kFilmLutBytes, 0x52);
        const std::vector<std::uint8_t> wangTiles(std::size_t{1024} * 1024u, 0x73);
        const std::vector<std::uint8_t> wangLut(16, 0x84);
        const auto* const output = static_cast<std::uint8_t*>(destination);
        const std::size_t tilesOffset = kStbnBytes + filmLut.size();
        const std::size_t lutOffset = tilesOffset + wangTiles.size();
        ASSERT_TRUE(upload(stbn.data(), stbn.size())) << failure.diagnostic;
        require_cuda(cudaStreamSynchronize(stream));
        const auto* const warmBlock = calls.lastStaging;
        std::ranges::fill(stbn, 0x69);

        UploadGate filmGate(stream);
        ASSERT_TRUE(upload(filmLut.data(), filmLut.size(), kStbnBytes)) << failure.diagnostic;
        auto* const filmDone = calls.lastEvent;
        UploadGate stbnGate(stream);
        const bool stbnUploaded = upload(stbn.data(), stbn.size());
        // Release the first gate before any assertion can unwind the second gate.
        filmGate.release();
        ASSERT_TRUE(stbnUploaded) << failure.diagnostic;
        auto* const stbnDone = calls.lastEvent;
        const auto* const stbnBlock = calls.lastStaging;
        ASSERT_NE(filmDone, stbnDone);
        require_cuda(cudaEventSynchronize(filmDone));
        ASSERT_EQ(cudaEventQuery(stbnDone), cudaErrorNotReady);

        ASSERT_TRUE(upload(wangTiles.data(), wangTiles.size(), tilesOffset)) << failure.diagnostic;
        ASSERT_TRUE(upload(wangLut.data(), wangLut.size(), lutOffset)) << failure.diagnostic;
        EXPECT_EQ(stbnBlock, warmBlock);
        // The Wang lookup can reuse the completed film LUT's block.
        EXPECT_EQ(JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load(), lutOffset);

        stbnGate.release();
        require_cuda(cudaStreamSynchronize(stream));
        EXPECT_FALSE(filmGate.timed_out());
        EXPECT_FALSE(stbnGate.timed_out());
        EXPECT_EQ(read<std::uint8_t>(output, stbn.size()), stbn);
        EXPECT_EQ(read<std::uint8_t>(output + kStbnBytes, filmLut.size()), filmLut);
        EXPECT_EQ(read<std::uint8_t>(output + tilesOffset, wangTiles.size()), wangTiles);
        EXPECT_EQ(read<std::uint8_t>(output + lutOffset, wangLut.size()), wangLut);
    }

    TEST_F(PinnedUpload, SmallCopiesShareIdleStbnBlockAtCap) {
        std::vector<std::uint8_t> stbn(kStbnBytes, 0x31);
        const std::vector<std::uint8_t> tiles(std::size_t{1024} * 1024U, 0x73);
        const std::vector<std::uint8_t> lookup(16, 0x84);
        auto* const output = static_cast<std::uint8_t*>(destination);
        cudaStream_t other = nullptr;
        require_cuda(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking));
        const std::unique_ptr<CUstream_st, decltype(&cudaStreamDestroy)> otherStream(other, cudaStreamDestroy);

        // Force two allocations before closing either gate. Only the low
        // half of the device buffer will be overwritten by the Wang copies.
        StagedHostUpload pending;
        ASSERT_TRUE(stage(pending, stbn)) << failure.diagnostic;
        std::ranges::fill(stbn, 0x52);
        ASSERT_TRUE(upload(stbn.data(), stbn.size())) << failure.diagnostic;
        auto* const idleBase = calls.lastStaging;
        require_cuda(cudaEventSynchronize(calls.lastEvent));
        std::ranges::fill(stbn, 0x31);
        PairedGates gates({other, stream});
        ASSERT_TRUE(JuicerCuda::enqueue_staged_host_to_device_copy(
            *resources, {"resource_test", "pending STBN"}, output + kStbnBytes, kStbnBytes, other, pending, false, failure))
            << failure.diagnostic;
        auto* const pendingBase = calls.lastStaging;
        auto* const stbnDone = calls.lastEvent;
        ASSERT_NE(idleBase, pendingBase);
        ASSERT_EQ(cudaEventQuery(stbnDone), cudaErrorNotReady);
        ASSERT_EQ(calls.uploadAllocations, 2U);
        ASSERT_EQ(calls.successfulHostFrees, 0U);
        ASSERT_EQ(JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load(), kCap);

        const auto copies = calls.copies;
        const auto records = calls.eventRecords;
        ASSERT_TRUE(upload_without_trim(tiles, 0)) << failure.diagnostic;
        auto* const tilesDone = calls.lastEvent;
        const auto tilesAddress = reinterpret_cast<std::uintptr_t>(calls.lastStaging);
        ASSERT_EQ(calls.copies, copies + 1);
        ASSERT_EQ(calls.eventRecords, records + 1);
        ASSERT_NE(tilesDone, stbnDone);
        ASSERT_EQ(cudaEventQuery(stbnDone), cudaErrorNotReady);
        ASSERT_EQ(cudaEventQuery(tilesDone), cudaErrorNotReady);

        ASSERT_TRUE(upload_without_trim(lookup, tiles.size())) << failure.diagnostic;
        auto* const lookupDone = calls.lastEvent;
        const auto lookupAddress = reinterpret_cast<std::uintptr_t>(calls.lastStaging);
        ASSERT_EQ(calls.copies, copies + 2);
        ASSERT_EQ(calls.eventRecords, records + 2);
        ASSERT_NE(lookupDone, stbnDone);
        ASSERT_NE(lookupDone, tilesDone);
        const auto base = reinterpret_cast<std::uintptr_t>(idleBase);
        ASSERT_GE(tilesAddress, base);
        ASSERT_GE(lookupAddress, base);
        ASSERT_LE(tilesAddress - base, kStbnBytes - tiles.size());
        ASSERT_LE(lookupAddress - base, kStbnBytes - lookup.size());
        EXPECT_TRUE(tilesAddress + tiles.size() <= lookupAddress || lookupAddress + lookup.size() <= tilesAddress);
        for (auto* event : {stbnDone, tilesDone, lookupDone}) {
            ASSERT_EQ(cudaEventQuery(event), cudaErrorNotReady);
        }

        StagedHostUpload busy;
        ASSERT_FALSE(stage(busy, stbn));
        EXPECT_TRUE(busy.capExceeded);
        EXPECT_EQ(failure.status.category, FJ_STATUS_PREPARATION_FAILURE);
        EXPECT_FALSE(JuicerCuda::allocation_capacity_exhausted(failure));
        EXPECT_EQ(calls.copies, copies + 2);
        EXPECT_EQ(calls.eventRecords, records + 2);
        for (auto* event : {stbnDone, tilesDone, lookupDone}) {
            EXPECT_EQ(cudaEventQuery(event), cudaErrorNotReady);
        }
        gates.release();
        require_cuda(cudaStreamSynchronize(other));
        require_cuda(cudaStreamSynchronize(stream));
        EXPECT_FALSE(gates.first.timed_out());
        EXPECT_FALSE(gates.second.timed_out());
        EXPECT_EQ(read<std::uint8_t>(output + kStbnBytes, stbn.size()), stbn);
        EXPECT_EQ(read<std::uint8_t>(output, tiles.size()), tiles);
        EXPECT_EQ(read<std::uint8_t>(output + tiles.size(), lookup.size()), lookup);

        // Either block alone could mask a stranded range on its peer.
        UploadGate reuse(stream);
        std::ranges::fill(stbn, 0x95);
        ASSERT_TRUE(upload_without_trim(stbn, 0)) << failure.diagnostic;
        auto* const first = calls.lastStaging;
        auto* const firstDone = calls.lastEvent;
        std::ranges::fill(stbn, 0xa6);
        ASSERT_TRUE(upload_without_trim(stbn, kStbnBytes)) << failure.diagnostic;
        EXPECT_TRUE((first == idleBase && calls.lastStaging == pendingBase) ||
                    (first == pendingBase && calls.lastStaging == idleBase));
        EXPECT_NE(firstDone, calls.lastEvent);
        EXPECT_EQ(cudaEventQuery(firstDone), cudaErrorNotReady);
        EXPECT_EQ(cudaEventQuery(calls.lastEvent), cudaErrorNotReady);
        reuse.release();
        require_cuda(cudaStreamSynchronize(stream));
        EXPECT_FALSE(reuse.timed_out());
        EXPECT_EQ(read<std::uint8_t>(output + kStbnBytes, stbn.size()), stbn);
        std::ranges::fill(stbn, 0x95);
        EXPECT_EQ(read<std::uint8_t>(output, stbn.size()), stbn);
        EXPECT_EQ(calls.successfulEventDestroys, 0U);
        ASSERT_TRUE(JuicerCuda::purge_pinned_upload_staging_for_context(
            key.deviceId, key.contextOpaque, 1, PinnedUploadPurgeDisposition::NormalRetire, failure))
            << failure.diagnostic;
        EXPECT_EQ(calls.successfulHostFrees, 2U);
        EXPECT_EQ(calls.successfulEventDestroys, 3U);
        EXPECT_EQ(JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load(), 0U);
    }

    TEST_F(PinnedUpload, FilmRangesLeaveOneOfTwoIdleBlocksWhole) {
        const std::vector<std::uint8_t> stbn(kStbnBytes, 0x31);
        const std::vector<std::uint8_t> film(kFilmLutBytes, 0x52);
        const std::vector<std::uint8_t> density(1024, 0x73);
        {
            StagedHostUpload held;
            ASSERT_TRUE(warm_stbn_pair(held, stbn));
        }
        UploadGate gate(stream);
        ASSERT_TRUE(upload_without_trim(film, kStbnBytes)) << failure.diagnostic;
        auto* const filmDone = calls.lastEvent;
        ASSERT_TRUE(upload_without_trim(density, kStbnBytes + film.size())) << failure.diagnostic;
        auto* const densityDone = calls.lastEvent;
        ASSERT_TRUE(upload_without_trim(stbn, 0)) << failure.diagnostic;
        EXPECT_EQ(cudaEventQuery(filmDone), cudaErrorNotReady);
        EXPECT_EQ(cudaEventQuery(densityDone), cudaErrorNotReady);
        EXPECT_EQ(cudaEventQuery(calls.lastEvent), cudaErrorNotReady);
        gate.release();
        require_cuda(cudaStreamSynchronize(stream));
        EXPECT_FALSE(gate.timed_out());
        const auto* const output = static_cast<std::uint8_t*>(destination);
        EXPECT_EQ(read<std::uint8_t>(output, stbn.size()), stbn);
        EXPECT_EQ(read<std::uint8_t>(output + kStbnBytes, film.size()), film);
        EXPECT_EQ(read<std::uint8_t>(output + kStbnBytes + film.size(), density.size()), density);
    }

    TEST_F(PinnedUpload, MixedPoolStillTrimsOlderSmallBlocksForFilm) {
        constexpr std::size_t halfMiB = std::size_t{512} * 1024U;
        const std::vector<std::uint8_t> small(halfMiB);
        const std::vector<std::uint8_t> busy(kStbnBytes - 2 * halfMiB);
        const std::vector<std::uint8_t> stbn(kStbnBytes);
        const std::vector<std::uint8_t> film(kFilmLutBytes);
        // The pool ranks releases by whole steady-clock milliseconds.
        const auto waitForNextAge = [] {
            const auto tick = std::chrono::floor<std::chrono::milliseconds>(std::chrono::steady_clock::now());
            std::this_thread::sleep_until(tick + std::chrono::milliseconds(1));
        };
        StagedHostUpload held;
        {
            StagedHostUpload a;
            ASSERT_TRUE(stage(a, small));
            {
                StagedHostUpload b;
                ASSERT_TRUE(stage(b, small));
            }
            waitForNextAge();
        }
        waitForNextAge();
        ASSERT_TRUE(stage(held, busy));
        {
            StagedHostUpload warm;
            ASSERT_TRUE(stage(warm, stbn));
        }
        auto* const whole = calls.lastUploadAllocation;
        StagedHostUpload lut;
        StagedHostUpload noise;
        ASSERT_TRUE(stage(lut, film)) << failure.diagnostic;
        EXPECT_EQ(calls.successfulHostFrees, 2U);
        ASSERT_TRUE(stage(noise, stbn)) << failure.diagnostic;
        EXPECT_EQ(noise.reservation.stagingPtr, whole);
        EXPECT_EQ(JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load(),
                  busy.size() + stbn.size() + film.size());
    }

    TEST_F(PinnedUpload, CompletedRangeCanBeReusedWhileItsSiblingIsPending) {
        const std::vector<std::uint8_t> stbn(kStbnBytes, 0x31);
        const std::vector<std::uint8_t> half(kStbnBytes / 2, 0x52);
        StagedHostUpload held;
        ASSERT_TRUE(warm_stbn_pair(held, stbn));
        UploadGate gate(stream);
        ASSERT_TRUE(upload_without_trim(half, 0));
        auto* const base = calls.lastStaging;
        auto* const first = calls.lastEvent;
        ASSERT_TRUE(upload_without_trim(half, half.size()));
        auto* const second = calls.lastEvent;
        ASSERT_NE(first, second);
        gate.release();
        require_cuda(cudaStreamSynchronize(stream));
        EXPECT_FALSE(gate.timed_out());
        calls.queryUser = second;
        calls.deferQuery = [](cudaEvent_t event, void* user) noexcept {
            return event == user;
        };
        StagedHostUpload whole;
        EXPECT_FALSE(stage(whole, stbn));
        EXPECT_TRUE(whole.capExceeded);
        {
            StagedHostUpload gap;
            ASSERT_TRUE(stage(gap, half)) << failure.diagnostic;
            EXPECT_EQ(gap.reservation.stagingPtr, base);
            EXPECT_EQ(gap.reservation.doneEventOpaque, first);
            StagedHostUpload excess;
            EXPECT_FALSE(stage(excess, half));
            EXPECT_TRUE(excess.capExceeded);
        }
        calls.deferQuery = nullptr;
        ASSERT_TRUE(stage(whole, stbn)) << failure.diagnostic;
        EXPECT_EQ(whole.reservation.stagingPtr, base);
        EXPECT_EQ(calls.uploadAllocations, 2U);
        EXPECT_EQ(calls.successfulHostFrees, 0U);
    }

    TEST_F(PinnedUpload, RangeRollbackPreservesSiblingsAndForeignTrimRetainsEvents) {
        const std::vector<std::uint8_t> stbn(kStbnBytes);
        const std::vector<std::uint8_t> small(1024, 0x52);
        std::optional<StagedHostUpload> held(std::in_place);
        ASSERT_TRUE(warm_stbn_pair(*held, stbn));
        {
            StagedHostUpload sibling;
            ASSERT_TRUE(stage(sibling, small));
            StagedHostUpload foreign;
            EXPECT_FALSE(stage(foreign, small, 2));
            EXPECT_TRUE(foreign.capExceeded);
            calls.nextCreateUploadEvent = cudaErrorMemoryAllocation;
            EXPECT_FALSE(upload_without_trim(small, 0));
            EXPECT_EQ(failure.status.category, FJ_STATUS_CUDA_FAILURE);
            EXPECT_FALSE(JuicerCuda::allocation_capacity_exhausted(failure));
            EXPECT_EQ(calls.successfulEventDestroys, 1U);
            calls.nextCopy = cudaErrorInvalidValue;
            EXPECT_FALSE(upload_without_trim(small, 0));
            EXPECT_EQ(failure.status.native_code, cudaErrorInvalidValue);
            EXPECT_EQ(calls.copies, 0U);
            StagedHostUpload retry;
            ASSERT_TRUE(stage(retry, small));
            EXPECT_NE(retry.reservation.stagingPtr, sibling.reservation.stagingPtr);
            EXPECT_EQ(retry.reservation.doneEventOpaque, calls.lastUploadEvent);
            StagedHostUpload third;
            ASSERT_TRUE(stage(third, small));
            EXPECT_NE(third.reservation.doneEventOpaque, retry.reservation.doneEventOpaque);
        }
        // Only the shared parent can be trimmed. Its three events must
        // remain with epoch 1 even after the host allocation has gone.
        {
            StagedHostUpload foreign;
            EXPECT_TRUE(stage(foreign, small, 2)) << failure.diagnostic;
            EXPECT_EQ(calls.successfulHostFrees, 1U);
            EXPECT_EQ(calls.successfulEventDestroys, 1U);
            EXPECT_EQ(JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load(), kStbnBytes + small.size());
        }
        EXPECT_TRUE(purge(2));
        EXPECT_EQ(calls.successfulEventDestroys, 2U);
        EXPECT_EQ(JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load(), kStbnBytes);
        held.reset();
        ASSERT_TRUE(purge());
        EXPECT_EQ(calls.successfulHostFrees, 3U);
        EXPECT_EQ(calls.successfulEventDestroys, 6U);
        EXPECT_EQ(JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load(), 0U);
    }

    TEST_F(PinnedUpload, FailedRangeEventCleanupRetainsParentUntilPurgeRetry) {
        const std::vector<std::uint8_t> stbn(kStbnBytes);
        const std::vector<std::uint8_t> small(1024);
        {
            StagedHostUpload held;
            ASSERT_TRUE(warm_stbn_pair(held, stbn));
            {
                StagedHostUpload sibling;
                ASSERT_TRUE(stage(sibling, small));
                calls.nextCreateUploadEvent = cudaErrorInvalidResourceHandle;
                calls.nextDestroyEvent = cudaErrorContextIsDestroyed;
                EXPECT_FALSE(upload_without_trim(small, 0));
                EXPECT_EQ(failure.status.native_code, cudaErrorInvalidResourceHandle);
                EXPECT_TRUE(JuicerCuda::context_loss(failure));
                calls.observedDestroyEvent = calls.lastUploadEvent;
            }
            // Only the unpublished event now prevents whole-block reuse or trim.
            StagedHostUpload busy;
            EXPECT_FALSE(stage(busy, stbn));
            EXPECT_TRUE(busy.capExceeded);
            EXPECT_EQ(failure.status.category, FJ_STATUS_PREPARATION_FAILURE);
            EXPECT_FALSE(JuicerCuda::allocation_capacity_exhausted(failure));
            EXPECT_EQ(calls.copies, 0U);
            EXPECT_EQ(calls.successfulEventDestroys, 0U);
        }
        calls.nextDestroyEvent = cudaErrorInvalidValue;
        EXPECT_FALSE(purge());
        EXPECT_EQ(failure.status.native_code, cudaErrorInvalidValue);
        EXPECT_EQ(calls.successfulHostFrees, 1U);
        EXPECT_EQ(JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load(), kStbnBytes);
        ASSERT_TRUE(purge()) << failure.diagnostic;
        EXPECT_EQ(calls.observedEventDestroys, 1U);
        EXPECT_EQ(calls.successfulEventDestroys, 3U);
        EXPECT_EQ(calls.successfulHostFrees, 2U);
        EXPECT_EQ(JuicerCuda::ResourceManager::global_state().pinnedStagingBytes.load(), 0U);
    }

    TEST_F(PinnedUpload, RangeQueryLossQuarantinesTheParentForWholeReuse) {
        const std::vector<std::uint8_t> stbn(kStbnBytes);
        const std::vector<std::uint8_t> small(1024);
        StagedHostUpload held;
        ASSERT_TRUE(warm_stbn_pair(held, stbn));
        {
            StagedHostUpload first;
            ASSERT_TRUE(stage(first, small));
            ASSERT_TRUE(upload_without_trim(small, 0));
            calls.queryFaultEvent = calls.lastEvent;
        }
        require_cuda(cudaStreamSynchronize(stream));
        calls.nextQuery = cudaErrorContextIsDestroyed;
        EXPECT_FALSE(upload_without_trim(stbn, 0));
        EXPECT_TRUE(JuicerCuda::context_loss(failure));
        StagedHostUpload busy;
        EXPECT_FALSE(stage(busy, stbn));
        EXPECT_TRUE(busy.capExceeded);
        EXPECT_EQ(failure.status.category, FJ_STATUS_PREPARATION_FAILURE);
        EXPECT_EQ(calls.copies, 1U);
    }

    TEST_F(PinnedUpload, FailedRangeRecordCannotUsePreviousCompletion) {
        const std::vector<std::uint8_t> stbn(kStbnBytes);
        const std::vector<std::uint8_t> small(1024, 0x52);
        StagedHostUpload held;
        ASSERT_TRUE(warm_stbn_pair(held, stbn));
        std::optional<UploadGate> gate;
        {
            StagedHostUpload first;
            ASSERT_TRUE(stage(first, small));
            ASSERT_TRUE(upload_without_trim(small, 0));
            require_cuda(cudaStreamSynchronize(stream));
            auto* const previous = calls.lastEvent;
            gate.emplace(stream);
            calls.nextRecord = cudaErrorInvalidResourceHandle;
            calls.nextSynchronization = cudaErrorInvalidValue;
            EXPECT_FALSE(upload_without_trim(small, small.size()));
            EXPECT_EQ(failure.status.native_code, cudaErrorInvalidResourceHandle);
            EXPECT_EQ(calls.failedRecordEvent, previous);
            EXPECT_EQ(cudaEventQuery(previous), cudaSuccess);
        }
        StagedHostUpload busy;
        EXPECT_FALSE(stage(busy, stbn));
        EXPECT_TRUE(busy.capExceeded);
        EXPECT_EQ(failure.status.category, FJ_STATUS_PREPARATION_FAILURE);
        EXPECT_EQ(calls.copies, 2U);
        gate->release();
        require_cuda(cudaStreamSynchronize(stream));
        EXPECT_FALSE(gate->timed_out());
    }

    TEST_F(PinnedUpload, ExpiredSourceAndBusyPool) {
        std::vector<std::uint8_t> source(kCap + 1, 0x31);
        StagedHostUpload oversized;
        ASSERT_FALSE(stage(oversized, source));
        EXPECT_FALSE(oversized.reservation.staged);
        EXPECT_TRUE(oversized.capExceeded);
        EXPECT_EQ(failure.status.category, FJ_STATUS_PREPARATION_FAILURE);
        EXPECT_FALSE(JuicerCuda::allocation_capacity_exhausted(failure));
        EXPECT_EQ(calls.copies, 0U);
        source.resize(kCap);
        ASSERT_TRUE(upload(source.data(), source.size())) << failure.diagnostic;
        require_cuda(cudaStreamSynchronize(stream));
        const auto* warmed = calls.lastStaging;
        std::fill(source.begin(), source.end(), 0x69);
        UploadGate gate(stream);
        ASSERT_TRUE(upload(source.data(), source.size())) << failure.diagnostic;
        ASSERT_EQ(calls.lastStaging, warmed);
        auto* const event = calls.lastEvent;
        StagedHostUpload busy;
        ASSERT_FALSE(stage(busy, {0x52}));
        EXPECT_TRUE(busy.capExceeded);
        EXPECT_EQ(failure.status.category, FJ_STATUS_PREPARATION_FAILURE);
        EXPECT_FALSE(JuicerCuda::allocation_capacity_exhausted(failure));
        EXPECT_EQ(calls.copies, 2U);
        std::vector<std::uint8_t>().swap(source);
        EXPECT_EQ(cudaEventQuery(event), cudaErrorNotReady);
        gate.release();
        require_cuda(cudaEventSynchronize(event));
        const auto output = read<std::uint8_t>(destination, kCap);
        EXPECT_TRUE(std::ranges::all_of(output, [](std::uint8_t value) {
            return value == 0x69;
        }));
        EXPECT_FALSE(gate.timed_out());
    }

    TEST_F(PinnedUpload, ForeignContextCannotDisposeOfTheProducingEpoch) {
        constexpr std::array<std::uint8_t, 4> source{0x31, 0x52, 0x73, 0x94};
        ASSERT_TRUE(upload(source.data(), source.size())) << failure.diagnostic;
        require_cuda(cudaStreamSynchronize(stream));
        auto* const staging = calls.lastStaging;
        auto* const completion = calls.lastEvent;
        CUcontext foreign = nullptr;
        ASSERT_EQ(cuCtxCreate(&foreign, nullptr, 0, key.deviceId), CUDA_SUCCESS);
        const bool retired = JuicerCuda::purge_pinned_upload_staging_for_context(
            key.deviceId, key.contextOpaque, 1, PinnedUploadPurgeDisposition::NormalRetire, failure);
        EXPECT_FALSE(retired);
        EXPECT_EQ(failure.status.category, FJ_STATUS_PREPARATION_FAILURE);
        EXPECT_EQ(failure.status.api, FJ_API_NONE);
        EXPECT_EQ(cuCtxDestroy(foreign), CUDA_SUCCESS);
        ASSERT_EQ(cuCtxSetCurrent(reinterpret_cast<CUcontext>(key.contextOpaque)), CUDA_SUCCESS);
        ASSERT_TRUE(upload(source.data(), source.size())) << failure.diagnostic;
        EXPECT_EQ(calls.lastStaging, staging);
        EXPECT_EQ(calls.lastEvent, completion);
        require_cuda(cudaStreamSynchronize(stream));
        EXPECT_EQ(read<std::uint8_t>(destination, source.size()), (std::vector<std::uint8_t>{source.begin(), source.end()}));
    }

    TEST_F(PinnedUpload, CompletionQueryLossRetainsTheBlockAndRejectsTheUpload) {
        constexpr std::array<std::uint8_t, 4> source{0x31, 0x52, 0x73, 0x94};
        ASSERT_TRUE(upload(source.data(), source.size())) << failure.diagnostic;
        require_cuda(cudaStreamSynchronize(stream));
        auto* const event = calls.lastEvent;
        const auto copies = calls.copies;
        const auto destroys = calls.successfulEventDestroys;
        calls.queryFaultEvent = event;
        calls.nextQuery = cudaErrorContextIsDestroyed;
        EXPECT_FALSE(upload(source.data(), source.size()));
        EXPECT_EQ(failure.status.category, FJ_STATUS_CONTEXT_LOSS);
        EXPECT_EQ(failure.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(failure.status.native_code, cudaErrorContextIsDestroyed);
        EXPECT_EQ(calls.copies, copies);
        EXPECT_EQ(calls.successfulEventDestroys, destroys);
        EXPECT_EQ(cudaEventQuery(event), cudaSuccess);
        ASSERT_TRUE(JuicerCuda::purge_pinned_upload_staging_for_context(
            key.deviceId, key.contextOpaque, 1, PinnedUploadPurgeDisposition::NormalRetire, failure))
            << failure.diagnostic;
        EXPECT_EQ(calls.lastDestroyedEvent, event);
        EXPECT_EQ(calls.successfulEventDestroys, destroys + 1U);
    }

    TEST_F(PinnedUpload, RecoveredCopyStillReportsEventRecordContextLoss) {
        constexpr std::array<std::uint8_t, 4> source{0x31, 0x52, 0x73, 0x94};
        calls.nextRecord = cudaErrorContextIsDestroyed;
        EXPECT_FALSE(upload(source.data(), source.size()));
        EXPECT_EQ(failure.status.category, FJ_STATUS_CONTEXT_LOSS);
        EXPECT_EQ(failure.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(failure.status.native_code, cudaErrorContextIsDestroyed);
        EXPECT_EQ(calls.copies, 1U);
        EXPECT_EQ(calls.synchronizations, 1U);
        EXPECT_EQ(read<std::uint8_t>(destination, source.size()), (std::vector<std::uint8_t>{source.begin(), source.end()}));
    }

    class PinnedUploadRecordFailure : public PinnedUpload, public testing::WithParamInterface<cudaError_t> {};

    TEST_P(PinnedUploadRecordFailure, QuarantinedUploadCannotReuseAnOlderSuccessfulEvent) {
        constexpr std::size_t bytes = 4096;
        std::vector<std::uint8_t> source(bytes, 0x73);
        ASSERT_TRUE(upload(source.data(), bytes)) << failure.diagnostic;
        require_cuda(cudaStreamSynchronize(stream));
        auto* const event = calls.lastEvent;
        void* const quarantined = calls.lastStaging;
        UploadGate gate(stream);
        calls.nextRecord = GetParam();
        calls.nextSynchronization = cudaErrorInvalidValue;
        EXPECT_FALSE(upload(source.data(), bytes));
        EXPECT_EQ(failure.status.category, GetParam() == cudaErrorContextIsDestroyed ? FJ_STATUS_CONTEXT_LOSS : FJ_STATUS_CUDA_FAILURE);
        EXPECT_EQ(failure.status.api, FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(failure.status.native_code, GetParam());
        EXPECT_EQ(calls.nextSynchronization, cudaSuccess);
        EXPECT_NE(failure.diagnostic.find("cudaStreamSynchronize"), std::string::npos);
        EXPECT_EQ(cudaEventQuery(event), cudaSuccess);
        ASSERT_TRUE(upload(source.data(), bytes)) << failure.diagnostic;
        EXPECT_NE(calls.lastStaging, quarantined);
        gate.release();
        require_cuda(cudaStreamSynchronize(stream));
        EXPECT_EQ(read<std::uint8_t>(destination, bytes), source);
        EXPECT_FALSE(gate.timed_out());
        EXPECT_TRUE(JuicerCuda::purge_pinned_upload_staging_for_context(key.deviceId, key.contextOpaque, 1, PinnedUploadPurgeDisposition::NormalRetire, failure)) << failure.diagnostic;
    }

    INSTANTIATE_TEST_SUITE_P(RecordFailure, PinnedUploadRecordFailure, testing::Values(cudaErrorInvalidResourceHandle, cudaErrorContextIsDestroyed));

    TEST_F(PinnedUpload, DirColdCallbackInstallsBothMatricesAndStagesWeights) {
        const std::filesystem::path path(JUICER_DIR_BOUNDARY_FIXTURE);
        const auto context = Json::parse(std::ifstream(path));
        ASSERT_EQ(context.at("preset"), JUICER_TEST_PRESET_NAME);
        const auto fixture = Json::parse(std::ifstream(path.parent_path() / context.at("payload").get<std::string>()));
        const auto& rows = fixture.at("cases");
        const auto row = std::ranges::find_if(rows, [](const Json& item) {
            return item.at("input").at("name") == "literal-9x6";
        });
        ASSERT_NE(row, rows.end());
        ASSERT_TRUE(row->at("success").get<bool>());
        const auto& horizontal = row->at("horizontal");
        const auto& vertical = row->at("vertical");
        auto expected = horizontal.at("weights").get<std::vector<std::uint64_t>>();
        const auto verticalWeights = vertical.at("weights").get<std::vector<std::uint64_t>>();
        expected.insert(expected.end(), verticalWeights.begin(), verticalWeights.end());

        Spektrafilm::DirGaussianComponentPlan component{};
        component.sigmaPixels = 4.0F;
        component.weight = 1.F;
        component.radius = 12;
        component.referenceOperator = Spektrafilm::DirReferenceOperator::SpektrafilmLargeYvvReflect;
        component.iir.feedforward = 0.5;
        component.iir.feedback = {0.5, 0.0, 0.0};
        component.iir.normalizationDenominator = 2.0;
        component.iir.feedforwardNumerator = 1.0;
        component.iir.feedbackNumerators = {1.0, 0.0, 0.0};
        component.boundaryTruncationAccuracy = 1e-11;
        component.boundaryCertificationTolerance = 1e-6;
        component.boundaryDerivationVersion = 1;
        component.boundaryIdentity = row->at("key").get<std::uint64_t>();

        using Boundary = JuicerCuda::Resources::DeviceSpatialDirBoundary;
        Boundary& boundary = resources->spatialDirBoundaries[0];
        struct Preparation {
            FjDirBoundaryView view{};
            bool fail = true;
            unsigned calls = 0;
        } preparation{};
        auto candidate = std::make_unique<double[]>(expected.size());
        std::ranges::transform(expected, candidate.get(), [](std::uint64_t word) {
            return std::bit_cast<double>(word);
        });
        preparation.view = {
            candidate.get(), expected.size(), component.boundaryIdentity, 9, 6, static_cast<int>(horizontal.at("weights").size() / 3), static_cast<int>(vertical.at("weights").size() / 3), horizontal.at("terminal_size").get<int>(), vertical.at("terminal_size").get<int>(), {}, {}};
        for (std::size_t i = 0; i < 9; ++i) {
            preparation.view.horizontal_terminal[i] = std::bit_cast<double>(horizontal.at("terminal").at(i).get<std::uint64_t>());
            preparation.view.vertical_terminal[i] = std::bit_cast<double>(vertical.at("terminal").at(i).get<std::uint64_t>());
        }
        const FjHostPreparation host{&preparation, nullptr, [](void* user, const FjDirBoundaryInput* input, FjDirBoundaryView* out, FjDirBoundaryFailure* detail, FjErrorBuffer*) -> FjStatus {
                                         auto& data = *static_cast<Preparation*>(user);
                                         ++data.calls;
                                         EXPECT_EQ(input->component.boundary_identity, data.view.identity);
                                         EXPECT_EQ(input->width, data.view.width);
                                         EXPECT_EQ(input->height, data.view.height);
                                         if (data.fail) {
                                             detail->reason = FJ_DIR_BOUNDARY_ALLOCATION;
                                             return {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0};
                                         }
                                         *out = data.view;
                                         return {FJ_STATUS_SUCCESS, FJ_API_NONE, 0};
                                     }};
        cudaEvent_t staging = nullptr;
        const auto ensure = [&] {
            if (!JuicerCuda::wait_for_table_uploads(*resources, stream, failure)) {
                return false;
            }
            const bool result = JuicerCuda::ensure_spatial_dir_boundary(*resources, boundary, component, 9, 6, stream, failure, &host);
            staging = calls.lastEvent;
            JuicerCuda::Failure fence;
            EXPECT_TRUE(JuicerCuda::record_frame_use_event(*resources, stream, "direct table test", fence).succeeded()) << fence.diagnostic;
            return result;
        };
        EXPECT_FALSE(ensure());
        EXPECT_EQ(failure.status.category, FJ_STATUS_ALLOCATION_FAILURE);
        EXPECT_EQ(boundary.weights, nullptr);
        preparation.fail = false;

        std::optional<UploadGate> gate;
        calls.beforeCopyUser = &gate;
        calls.beforeCopy = [](cudaStream_t stream, void* target) {
            static_cast<std::optional<UploadGate>*>(target)->emplace(stream);
        };
        ASSERT_TRUE(ensure()) << failure.diagnostic;
        ASSERT_TRUE(gate);
        EXPECT_EQ(boundary.horizontalTerminalSize, preparation.view.horizontal_terminal_size);
        EXPECT_EQ(boundary.verticalTerminalSize, preparation.view.vertical_terminal_size);
        for (std::size_t i = 0; i < 9; ++i) {
            EXPECT_EQ(std::bit_cast<std::uint64_t>(boundary.horizontalTerminalMatrix[i]), horizontal.at("terminal").at(i).get<std::uint64_t>());
            EXPECT_EQ(std::bit_cast<std::uint64_t>(boundary.verticalTerminalMatrix[i]), vertical.at("terminal").at(i).get<std::uint64_t>());
        }
        auto* const first = boundary.weights;
        auto* const pending = staging;
        ASSERT_EQ(cudaEventQuery(pending), cudaErrorNotReady);
        EXPECT_TRUE(ensure()) << failure.diagnostic;
        EXPECT_EQ(preparation.calls, 2U);
        EXPECT_EQ(boundary.weights, first);
        candidate.reset();
        ASSERT_EQ(cudaEventQuery(pending), cudaErrorNotReady);
        gate->release();
        require_cuda(cudaEventSynchronize(pending));
        EXPECT_EQ(read<std::uint64_t>(boundary.weights, expected.size()), expected);
        EXPECT_FALSE(gate->timed_out());

        // Begin the old boundary's last read after the replacement allocates.
        // This keeps it pending through installation even with a synchronous
        // device allocator. The retirement event follows that queued read.
        gate.reset();
        candidate = std::make_unique<double[]>(expected.size());
        std::ranges::transform(expected, candidate.get(), [](std::uint64_t word) {
            return std::bit_cast<double>(word);
        });
        component.boundaryIdentity ^= 1U;
        preparation.view.identity = component.boundaryIdentity;
        preparation.view.weights = candidate.get();
        struct LastRead {
            std::optional<UploadGate>& gate;
            const double* oldWeights;
            void* destination;
            std::size_t bytes;
        } lastRead{gate, first, destination, expected.size() * sizeof(double)};
        calls.beforeCopyUser = &lastRead;
        calls.beforeCopy = [](cudaStream_t stream, void* user) {
            auto& read = *static_cast<LastRead*>(user);
            read.gate.emplace(stream);
            EXPECT_EQ(cudaMemcpyAsync(read.destination, read.oldWeights, read.bytes, cudaMemcpyDeviceToDevice, stream), cudaSuccess);
        };
        ASSERT_TRUE(ensure()) << failure.diagnostic;
        ASSERT_TRUE(gate);
        EXPECT_NE(boundary.weights, first);
        EXPECT_EQ(boundary.derivation.identity, component.boundaryIdentity);
        EXPECT_EQ(preparation.calls, 3U);
        EXPECT_EQ(cudaStreamQuery(stream), cudaErrorNotReady);
        candidate.reset();
        gate->release();
        require_cuda(cudaStreamSynchronize(stream));
        EXPECT_FALSE(gate->timed_out());
        EXPECT_EQ(read<std::uint64_t>(destination, expected.size()), expected);
        EXPECT_EQ(read<std::uint64_t>(boundary.weights, expected.size()), expected);
    }
} // namespace
