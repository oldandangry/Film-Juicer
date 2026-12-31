#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda.h>
#include <gtest/gtest.h>

#include "../resource/observed_operations.h"
#include "Cuda/ResourceManager/JuicerCudaResourceManager.h"
#include "ProcessRoot.h"
#include "Cuda/Resources/ResourceInternals.h"
#include "dir_layout_observation.h"
#include "Hash.h"
#include "juicer_cuda_api.h"
#include "juicer_cuda_owner.h"
#include "juicer_ofx_api.h"
#include "production_images.h"
#include "halation_probe.h"
#include "../ffi/failure_points.h"
#include "Cuda/JuicerCudaExecutor.h"

namespace {
    thread_local std::function<void(JuicerCuda::Resources&, const FjHostPreparation*, cudaStream_t)> startProbe;
    thread_local std::function<void(const JuicerCuda::ScatterHalationPreparedView&, cudaStream_t)> firstRedBounce;
} // namespace

void JuicerTest::probe_dir_starts(JuicerCuda::Resources& resources, const FjHostPreparation* host, cudaStream_t stream) {
    if (startProbe) {
        startProbe(resources, host, stream);
    }
}

void JuicerTest::observe_first_red_bounce(const JuicerCuda::ScatterHalationPreparedView& view, cudaStream_t stream) {
    if (firstRedBounce) {
        firstRedBounce(view, stream);
    }
}

namespace {
    thread_local std::function<void(FjCuda*, const FjCudaContext&, const FjSubmission&)> beforeRenderAdmission;
    constinit thread_local FjCudaContext admittedContext{};
    constinit thread_local FjCuda* admittedOwner = nullptr;
    thread_local std::function<void(const FjFrame&, cudaStream_t)> afterRenderWork;
    thread_local std::function<void(const FjRenderOutcome&, const FjErrorBuffer&)> renderOutcome;

    using JuicerCuda::ResourceManager::DirFilteredStorage;
    using JuicerCuda::ResourceManager::GlareBlurStorage;
    using PreparedCudaFrame = JuicerProcess::Root::PreparedCudaFrame;

    enum class ScanSchedule : std::uint8_t {
        MaterializedPrint,
        FusedPrint,
        Direct
    };

    struct WorkspaceBacking {
        std::optional<DirFilteredStorage> filtered = DirFilteredStorage::Dedicated;
        GlareBlurStorage blur = GlareBlurStorage::Dedicated;
        ScanSchedule scan = ScanSchedule::MaterializedPrint;
        bool filmDust = false;
    };

    struct WorkspaceObservation {
        void observe_aliases() noexcept {
            if (!dir || !scanner) {
                return;
            }
            blurAliasesDirTemp = scanner->glareBlur == dir->filterTempC;
            if (scanner->rgbAliasedFromSpatialDirFiltered) {
                rgbMatchesFiltered = scanner->rgbR == dir->filteredCorrectionC &&
                                     scanner->rgbG == dir->filteredCorrectionM &&
                                     scanner->rgbB == dir->filteredCorrectionY;
            }
        }

        void check_scanner() const {
            ASSERT_TRUE(scanner);
            EXPECT_TRUE(scannerViewsMatch);
            EXPECT_TRUE(scanner->active);
            EXPECT_EQ(scanner->glareBlur != nullptr, expected.blur != GlareBlurStorage::Absent);
            if (scanner->glareBlur) {
                EXPECT_NE(scanner->glareBlur, scanner->tmp);
            }
            if (dir && expected.blur != GlareBlurStorage::Absent) {
                EXPECT_EQ(blurAliasesDirTemp, expected.blur == GlareBlurStorage::DirTempC);
            }
            if (!expected.filtered) {
                EXPECT_FALSE(scanner->rgbAliasedFromSpatialDirFiltered);
            }
            EXPECT_TRUE(rgbMatchesFiltered);
            if (expected.filmDust) {
                EXPECT_NE(scanner->filmDustTransmittance, nullptr);
            }
        }

        WorkspaceBacking expected;
        std::optional<PreparedCudaFrame::SpatialDirScratchView> dir;
        std::optional<PreparedCudaFrame::ScannerWorkspaceView> scanner;
        bool scannerViewsMatch = true;
        bool blurAliasesDirTemp = false;
        bool rgbMatchesFiltered = true;
        bool printConsumed = false;
    };

    constinit thread_local WorkspaceObservation* ofxWorkspace = nullptr;

    struct ObserveWorkspace {
        explicit ObserveWorkspace(WorkspaceObservation& observation) noexcept {
            ofxWorkspace = &observation;
        }
        ObserveWorkspace(const ObserveWorkspace&) = delete;
        ObserveWorkspace& operator=(const ObserveWorkspace&) = delete;
        ~ObserveWorkspace() {
            ofxWorkspace = nullptr;
        }
    };
} // namespace

namespace JuicerTest {
    void observe_ofx_dir_bindings(const PreparedCudaFrame::SpatialDirScratchView& view, bool fused) {
        if (auto* const observation = ofxWorkspace) {
            ASSERT_TRUE(observation->expected.filtered);
            EXPECT_EQ(view.filteredStorage, *observation->expected.filtered);
            EXPECT_EQ(fused, observation->expected.scan == ScanSchedule::FusedPrint);
            EXPECT_NE(view.filteredCorrectionC, nullptr);
            EXPECT_NE(view.filteredCorrectionM, nullptr);
            EXPECT_NE(view.filteredCorrectionY, nullptr);
            EXPECT_NE(view.filteredCorrectionC, view.filteredCorrectionM);
            EXPECT_NE(view.filteredCorrectionC, view.filteredCorrectionY);
            EXPECT_NE(view.filteredCorrectionM, view.filteredCorrectionY);
            observation->dir = view;
            observation->observe_aliases();
        }
    }

    void observe_ofx_scanner_bindings(const PreparedCudaFrame::ScannerWorkspaceView& view) noexcept {
        if (auto* const observation = ofxWorkspace) {
            if (const auto& first = observation->scanner) {
                observation->scannerViewsMatch &= first->active == view.active &&
                                                  first->glareBlur == view.glareBlur && first->tmp == view.tmp &&
                                                  first->rgbAliasedFromSpatialDirFiltered == view.rgbAliasedFromSpatialDirFiltered &&
                                                  first->rgbR == view.rgbR && first->rgbG == view.rgbG && first->rgbB == view.rgbB &&
                                                  first->filmDustTransmittance == view.filmDustTransmittance;
            } else {
                observation->scanner = view;
                observation->observe_aliases();
            }
        }
    }

    void observe_ofx_print_consumer() noexcept {
        if (auto* const observation = ofxWorkspace) {
            observation->printConsumed = true;
        }
    }
} // namespace JuicerTest

std::string JuicerTest::implicit_completion_error(cudaError_t code) {
    // Capture the callback input independently of the failing native wait.
    std::array<char, 256> prefix{};
    std::snprintf(prefix.data(), prefix.size(), "absent stream completion failed owner=%p context=%p epoch=%llu stream=%p: ", static_cast<void*>(admittedOwner), reinterpret_cast<void*>(admittedContext.context), static_cast<unsigned long long>(admittedContext.epoch), static_cast<void*>(nullptr));
    return std::string(prefix.data()) + cudaGetErrorString(code);
}

void JuicerTest::after_render_work(const FjFrame& frame, void* stream) {
    if (afterRenderWork) {
        afterRenderWork(frame, reinterpret_cast<cudaStream_t>(stream));
    }
}

void JuicerTest::before_render_admission(FjCuda* owner, const FjCudaContext* context, const FjSubmission* submission) {
    if (owner && context && submission) {
        admittedContext = *context;
        admittedOwner = owner;
        if (beforeRenderAdmission) {
            beforeRenderAdmission(owner, *context, *submission);
        }
    }
}

void JuicerTest::observe_render_outcome(const FjRenderOutcome& outcome, const FjErrorBuffer* error, const char* lossStage) {
    calls.lossStage = lossStage;
    if (renderOutcome && error) {
        renderOutcome(outcome, *error);
    }
}

namespace {
    constexpr ofx_test::Case kDirect{"negative-direct", "negative-direct", "NegativeDirectScan", 0, 4};
    constexpr float kDestinationCanary = -9.F;

    int unload_child(bool fail) {
        ofx_test::InstanceHost host;
        auto* const plugin = fj_ofx_plugin(0);
        if (!plugin) {
            return 11;
        }
        plugin->setHost(host.binding());
        if (plugin->mainEntry(kOfxActionLoad, nullptr, nullptr, nullptr) != kOfxStatOK) {
            return 12;
        }
        JuicerTest::destroyEntries = JuicerTest::terminalPrechecks = 0;
        JuicerTest::firstDestroyObserved = false;
        unsigned faults = 0;
        JuicerTest::failureHook = [&](JuicerTest::FailurePoint point, JuicerCuda::Failure*) {
            if (fail && point == JuicerTest::FailurePoint::Shutdown) {
                ++faults;
                if (JuicerTest::destroyEntries != 1 || JuicerTest::terminalPrechecks != 1) {
                    std::_Exit(13);
                }
                throw JuicerCuda::ExecutionFailure{{{FJ_STATUS_CUDA_FAILURE, FJ_API_CUDA_RUNTIME, cudaErrorInvalidResourceHandle}, "original consuming shutdown failure"}};
            }
            return false;
        };
        const auto unloaded = plugin->mainEntry(kOfxActionUnload, nullptr, nullptr, nullptr);
        JuicerTest::failureHook = {};
        if (unloaded != (fail ? kOfxStatErrFatal : kOfxStatOK) ||
            JuicerTest::destroyEntries != 1 || JuicerTest::terminalPrechecks != 1 || faults != unsigned(fail)) {
            return 14;
        }
        if (fail) {
            // Observe the return delivered to Rust, before its error backing dies.
            // Unload has returned, so ordinary Runtime and Owner Drop have run.
            const auto consuming = JuicerTest::firstDestroyStatus;
            if (!JuicerTest::firstDestroyObserved || consuming.category != FJ_STATUS_CUDA_FAILURE ||
                consuming.api != FJ_API_CUDA_RUNTIME || consuming.native_code != cudaErrorInvalidResourceHandle ||
                std::string_view(JuicerTest::firstDestroyDiagnostic.data(), JuicerTest::firstDestroyDiagnosticLength) != "original consuming shutdown failure") {
                return 21;
            }
            std::array<char, 128> text{};
            FjErrorBuffer error{text.data(), text.size(), 0};
            const auto original = fj_cuda_shutdown(JuicerTest::destroyedOwner, &error);
            if (original.category != FJ_STATUS_CUDA_FAILURE || original.api != FJ_API_CUDA_RUNTIME ||
                original.native_code != cudaErrorInvalidResourceHandle ||
                std::string_view(text.data(), error.length) != "original consuming shutdown failure") {
                return 15;
            }
            FjCuda* candidate = nullptr;
            if (fj_cuda_create(&candidate, nullptr).category != FJ_STATUS_PREPARATION_FAILURE || candidate) {
                return 16;
            }
            if (plugin->mainEntry(kOfxActionLoad, nullptr, nullptr, nullptr) == kOfxStatOK || JuicerTest::destroyEntries != 1) {
                return 17;
            }
        } else {
            if (fj_cuda_check_terminal(JuicerTest::destroyedOwner, nullptr).category != FJ_STATUS_PREPARATION_FAILURE) {
                return 18;
            }
            if (plugin->mainEntry(kOfxActionLoad, nullptr, nullptr, nullptr) != kOfxStatOK) {
                return 19;
            }
            if (plugin->mainEntry(kOfxActionUnload, nullptr, nullptr, nullptr) != kOfxStatOK || JuicerTest::destroyEntries != 2) {
                return 20;
            }
        }
        std::fprintf(stderr, "OFX unload failure=%d prechecks=%u destroy_entries=%u retained=%d\n", unloaded, JuicerTest::terminalPrechecks, JuicerTest::destroyEntries, int(fail));
        return 0;
    }

    TEST(OfxUnload, NoRetryAfterFailedDrop) {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        ASSERT_EXIT(std::_Exit(unload_child(true)), testing::ExitedWithCode(0), "OFX unload failure=.*destroy_entries=1 retained=1");
    }

    TEST(OfxUnload, HealthyUnloadPermitsFreshLoad) {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        ASSERT_EXIT(std::_Exit(unload_child(false)), testing::ExitedWithCode(0), "OFX unload failure=0.*destroy_entries=2 retained=0");
    }

    class ImplicitStreamOfx : public testing::Test {
    protected:
        explicit ImplicitStreamOfx(ofx_test::Case test = kDirect) : renderCase(test) {}

        void SetUp() override {
            ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
            plugin = fj_ofx_plugin(0);
            ASSERT_NE(plugin, nullptr);
            plugin->setHost(host.binding());
            ASSERT_EQ(plugin->mainEntry(kOfxActionLoad, nullptr, nullptr, nullptr), kOfxStatOK);
            loaded = true;
            ASSERT_EQ(plugin->mainEntry(kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args(), nullptr), kOfxStatOK);
            auto* const candidate = host.create_effect();
            ofx_test::author_parameters(host, candidate, renderCase);
            host.set_value(candidate, "CouplersActive", {0});
            host.set_value(candidate, "GlareActive", {0});
            ASSERT_EQ(plugin->mainEntry(kOfxActionCreateInstance, candidate, nullptr, nullptr), kOfxStatOK);
            effect = candidate;
            ASSERT_EQ(cudaMalloc(&images.source, bytes()), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&images.destination, bytes()), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(images.source, source.data(), bytes(), cudaMemcpyHostToDevice), cudaSuccess);
            ofx_test::configure(host, effect, renderCase, images);
            host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {});
        }

        void TearDown() override {
            EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            if (effect) {
                EXPECT_EQ(plugin->mainEntry(kOfxActionDestroyInstance, effect, nullptr, nullptr), kOfxStatOK);
            }
            if (loaded) {
                EXPECT_EQ(plugin->mainEntry(kOfxActionUnload, nullptr, nullptr, nullptr), kOfxStatOK);
            }
            EXPECT_EQ(cudaFree(images.destination), cudaSuccess);
            EXPECT_EQ(cudaFree(images.source), cudaSuccess);
        }

        [[nodiscard]] std::size_t bytes() const {
            return source.size() * sizeof(float);
        }

        void render_and_read(OfxStatus expected, std::vector<float>& output) {
            ASSERT_EQ(cudaMemcpy(images.destination, canaries.data(), bytes(), cudaMemcpyHostToDevice), cudaSuccess);
            const auto sourceReleases = host.image_release_count(effect, "Source");
            const auto outputReleases = host.image_release_count(effect, "Output");
            EXPECT_EQ(plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr), expected);
            EXPECT_EQ(host.image_release_count(effect, "Source"), sourceReleases + 1);
            EXPECT_EQ(host.image_release_count(effect, "Output"), outputReleases + 1);
            EXPECT_FALSE(host.callback_error());
            // The injected failure skips the real stream wait.
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(output.data(), images.destination, bytes(), cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_TRUE(ofx_test::canaries_preserved(canaries, output, renderCase));
            EXPECT_TRUE(ofx_test::alpha_preserved(source, output, renderCase));
        }

        ofx_test::InstanceHost host;
        OfxPlugin* plugin = nullptr;
        OfxImageEffectHandle effect = nullptr;
        ofx_test::ImageBuffers images;
        const ofx_test::Case renderCase;
        const std::vector<float> source = ofx_test::initial_source(renderCase);
        const std::vector<float> canaries = std::vector<float>(source.size(), kDestinationCanary);
        bool loaded = false;
    };

    TEST_F(ImplicitStreamOfx, PackedDirStartUploads) {
        host.set_value(effect, "CouplersActive", {1});
        host.set_value(effect, "CouplersDiffusionSizeUm", {20.});
        auto* const change = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "CouplersActive"});
        ASSERT_EQ(plugin->mainEntry(kOfxActionInstanceChanged, effect, change, nullptr), kOfxStatReplyDefault);

        unsigned probes = 0;
        startProbe = [&](JuicerCuda::Resources& resources, const FjHostPreparation* preparation, cudaStream_t stream) {
            ++probes;
            ASSERT_TRUE(preparation && preparation->dir_start);
            std::size_t logical = 9 * sizeof(float);
            for (const auto& tables : resources.dirReceivers) {
                ASSERT_TRUE(tables.shares && tables.scale && tables.hold);
                ASSERT_EQ(tables.shareCount, 256);
                ASSERT_EQ(tables.scaleCount, 256);
                logical += 256 * sizeof(float) + (256 + 4097) * sizeof(double);
            }
            EXPECT_EQ(logical, 107580U);

            // Exercise the admitted frame's Rust backing with a table-only grid.
            struct Queries {
                const FjHostPreparation* host = nullptr;
                FjDirStartView last{};
                unsigned count = 0;
            } queries{preparation};
            const FjHostPreparation forwarded{&queries, nullptr, [](void* user, const FjDirStartInput* input, FjDirStartView* view, FjDirStartFailure* failure, FjErrorBuffer* error) {
                                                  auto& state = *static_cast<Queries*>(user);
                                                  ++state.count;
                                                  const auto status = state.host->dir_start(state.host->user, input, view, failure, error);
                                                  state.last = *view;
                                                  return status;
                                              }};
            JuicerCuda::StagedHostUpload occupied;
            JuicerCuda::Failure error;
            const auto key = resources.ownerContextKey;
            {
                const std::vector<std::uint8_t> data(64U << 20, 0x71);
                ASSERT_TRUE(JuicerCuda::stage_host_to_device_copy({key.deviceId, key.contextOpaque, resources.contextEpoch},
                                                                  {"test", "DIR occupancy"},
                                                                  data.data(),
                                                                  data.size(),
                                                                  occupied,
                                                                  error))
                    << error.diagnostic;
            }
            auto& starts = resources.dirStarts[0];
            Spektrafilm::DirSlot slot;
            slot.part.filter = JuicerCuda::DirFilter::Wide;
            slot.part.participating = true;
            slot.sigmaPixels = 3.;
            constexpr std::size_t kPiece = 16U << 20;
            unsigned requests = 0;
            cudaStream_t retry = nullptr;
            ASSERT_EQ(cudaStreamCreateWithFlags(&retry, cudaStreamNonBlocking), cudaSuccess);
            const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)> retryStream(retry, cudaStreamDestroy);
            ASSERT_NE(retry, stream);
            for (const auto piece : {1U, 5U, 9U}) {
                SCOPED_TRACE(piece);
                for (const auto& [height, reject] : {std::pair{5592397, 0U}, std::pair{5592398, piece}, std::pair{5592398, 0U}}) {
                    SCOPED_TRACE(height);
                    auto* const lane = reject ? stream : retryStream.get();
                    // The admitted Rust frame retains each successful callback's backing.
                    const auto previous = queries.last;
                    slot.startIdentity = Hash::hash_uint64_values({1, std::bit_cast<std::uint64_t>(3.), 8, static_cast<std::uint64_t>(height)});
                    const auto before = starts;
                    const auto bind = [&] {
                        return JuicerCuda::ensure_dir_starts(resources, starts, slot, 8, height, lane, error, &forwarded);
                    };
                    JuicerTest::UploadTrace trace;
                    trace.rejectCopy = reject;
                    JuicerTest::calls.uploads = &trace;
                    const auto success = bind();
                    JuicerTest::calls.uploads = nullptr;
                    ++requests;
                    ASSERT_EQ(queries.count, requests);
                    ASSERT_EQ(cudaStreamSynchronize(lane), cudaSuccess);
                    if (reject) {
                        ASSERT_FALSE(success);
                        ASSERT_TRUE(trace.fired);
                        ASSERT_EQ(trace.count, piece - 1);
                        ASSERT_EQ(error.status.native_code, cudaErrorInvalidValue);
                        ASSERT_TRUE(starts.complete);
                        ASSERT_EQ(starts.weights, before.weights);
                        ASSERT_EQ(starts.identity, before.identity);
                        ASSERT_EQ(starts.width, before.width);
                        ASSERT_EQ(starts.height, before.height);
                        ASSERT_EQ(starts.bytes, before.bytes);
                        ASSERT_EQ(starts.sigmaPixels, before.sigmaPixels);
                        auto retained = slot;
                        retained.startIdentity = before.identity;
                        ASSERT_TRUE(JuicerCuda::ensure_dir_starts(resources, starts, retained, 8, before.height, retry, error, &forwarded)) << error.diagnostic;
                        ASSERT_EQ(queries.count, requests);
                        ASSERT_EQ(starts.weights, before.weights);
                        ASSERT_EQ(previous.weights.count * sizeof(double), before.bytes);
                        std::vector<std::uint8_t> prior(before.bytes);
                        ASSERT_EQ(cudaMemcpy(prior.data(), starts.weights, before.bytes, cudaMemcpyDeviceToHost), cudaSuccess);
                        ASSERT_EQ(std::memcmp(prior.data(), previous.weights.data, before.bytes), 0);
                        std::printf("DIR starts refused piece %u after %zu copies, retained %zu bytes\n", piece, trace.count, before.bytes);
                        continue;
                    }
                    ASSERT_TRUE(success) << error.diagnostic;
                    const bool high = height == 5592398;
                    const std::size_t total = high ? 134217744U : 134217720U;
                    ASSERT_TRUE(starts.complete);
                    ASSERT_EQ(starts.identity, slot.startIdentity);
                    ASSERT_EQ(starts.width, 8);
                    ASSERT_EQ(starts.height, height);
                    ASSERT_EQ(starts.bytes, total);
                    ASSERT_EQ(queries.last.weights.count * sizeof(double), total);
                    ASSERT_EQ(trace.count, high ? 9U : 8U);
                    for (std::size_t i = 0; i < trace.count; ++i) {
                        const auto& copy = trace.copies[i];
                        EXPECT_EQ(copy.destination, reinterpret_cast<std::uint8_t*>(starts.weights) + i * kPiece);
                        EXPECT_EQ(copy.bytes, std::min(kPiece, total - i * kPiece));
                        EXPECT_EQ(copy.stream, lane);
                        EXPECT_NE(copy.event, nullptr);
                        EXPECT_GT(copy.record, 0U);
                    }
                    EXPECT_EQ(trace.copies[trace.count - 1].bytes, high ? 16U : 16777208U);
                    const auto* device = starts.weights;
                    ASSERT_TRUE(bind());
                    EXPECT_EQ(queries.count, requests);
                    EXPECT_EQ(starts.weights, device);
                    std::vector<std::uint8_t> actual(total);
                    ASSERT_EQ(cudaMemcpy(actual.data(), device, total, cudaMemcpyDeviceToHost), cudaSuccess);
                    ASSERT_EQ(std::memcmp(actual.data(), queries.last.weights.data, total), 0);
                    std::printf("DIR starts verified %zu bytes in %zu copies, final %zu bytes\n", total, trace.count, trace.copies[trace.count - 1].bytes);
                }
            }
            ASSERT_TRUE(JuicerCuda::clear_dir_starts(resources, starts, stream, error)) << error.diagnostic;
        };
        std::vector<float> output(source.size());
        render_and_read(kOfxStatOK, output);
        startProbe = {};
        EXPECT_EQ(probes, 1U);
    }

    enum class RenderFault : std::uint8_t {
        Scanner,
        Diffusion,
        MeterArguments,
        MeterLaunch
    };

    struct RenderFailureCase {
        const char* name;
        const char* route;
        RenderFault fault;
        const char* operation;
        const char* reason;
        const char* kernel = "";
        bool enlarger = false;
    };

    class RenderFailureOfx : public ImplicitStreamOfx, public testing::WithParamInterface<RenderFailureCase> {
    protected:
        RenderFailureOfx() : ImplicitStreamOfx({GetParam().name, GetParam().name, GetParam().route, 0, 4, 16, 8}) {}
    };

    TEST_P(RenderFailureOfx, NativeDiagnosticReachesHost) {
        const auto& test = GetParam();
        const bool invalidMeter = test.fault == RenderFault::MeterArguments;
        switch (test.fault) {
            case RenderFault::Scanner:
                JuicerTest::calls.scannerLaunchFault = cudaErrorInvalidValue;
                break;
            case RenderFault::Diffusion:
                host.set_value(effect, test.enlarger ? "PrintDiffusionEnabled" : "CameraDiffusionEnabled", {1});
                host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {static_cast<void*>(cudaStreamLegacy)});
                JuicerTest::calls.diffusionKernelFault = test.kernel;
                break;
            case RenderFault::MeterArguments:
            case RenderFault::MeterLaunch:
                host.set_value(effect, "CameraAutoExposure", {1});
                JuicerTest::calls.rejectMeterSource = invalidMeter;
                JuicerTest::calls.meterLaunchFaults[1] = invalidMeter ? cudaSuccess : cudaErrorInvalidValue;
                break;
        }

        unsigned nativeCalls = 0;
        unsigned messages = 0;
        FjRenderOutcome outcome{};
        std::string nativeText;
        std::string messageText;
        renderOutcome = [&](const FjRenderOutcome& result, const FjErrorBuffer& error) {
            ++nativeCalls;
            outcome = result;
            EXPECT_LT(error.length, error.capacity);
            EXPECT_EQ(error.data[error.length], '\0');
            nativeText.assign(error.data, error.length);
        };
        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): The OFX host fixture fixes the callback argument order.
        (void)host.set_message_callback([&](std::string_view type, std::string_view id, std::string_view diagnostic) {
            ++messages;
            EXPECT_EQ(type, kOfxMessageError);
            EXPECT_EQ(id, "FilmJuicerFilmRenderFailure");
            EXPECT_EQ(nativeCalls, 1U);
            EXPECT_EQ(host.image_release_count(effect, "Source"), 0U);
            EXPECT_EQ(host.image_release_count(effect, "Output"), 0U);
            messageText = diagnostic;
            return kOfxStatOK;
        });
        const auto status = plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr);
        renderOutcome = {};
        (void)host.set_message_callback({});
        std::printf("%s: FjStatus=(%u,%u,%d) flags=%u C=\"%s\" OFX=%d messages=%u text=\"%s\"\n", test.name, outcome.status.category, outcome.status.api, outcome.status.native_code, outcome.flags, nativeText.c_str(), status, messages, messageText.c_str());

        EXPECT_EQ(status, kOfxStatErrFatal);
        EXPECT_EQ(nativeCalls, 1U);
        EXPECT_EQ(messages, 1U);
        EXPECT_EQ(outcome.status.category, invalidMeter ? FJ_STATUS_PREPARATION_FAILURE : FJ_STATUS_CUDA_FAILURE);
        EXPECT_EQ(outcome.status.api, invalidMeter ? FJ_API_NONE : FJ_API_CUDA_RUNTIME);
        EXPECT_EQ(outcome.status.native_code, invalidMeter ? 0 : cudaErrorInvalidValue);
        EXPECT_EQ(outcome.flags, FJ_RENDER_ADMITTED);
        EXPECT_EQ(nativeText, std::string(test.operation) + ": " + test.reason);
        EXPECT_EQ(messageText, nativeText);
        EXPECT_EQ(host.image_release_count(effect, "Output"), 1U);
        EXPECT_EQ(host.image_release_count(effect, "Source"), 1U);
        EXPECT_TRUE(JuicerTest::calls.diffusionKernelFault.empty());
        EXPECT_EQ(JuicerTest::calls.scannerLaunchFault, cudaSuccess);
        EXPECT_FALSE(JuicerTest::calls.rejectMeterSource);
        EXPECT_EQ(JuicerTest::calls.meterLaunchFaults[1], cudaSuccess);
        JuicerTest::calls.diffusionKernelFault = {};
        JuicerTest::calls.scannerLaunchFault = cudaSuccess;
        JuicerTest::calls.rejectMeterSource = false;
        JuicerTest::calls.meterLaunchFaults[1] = cudaSuccess;
        std::vector<float> output(source.size());
        render_and_read(kOfxStatOK, output);
    }

    INSTANTIATE_TEST_SUITE_P(
        Production, RenderFailureOfx, testing::Values(RenderFailureCase{"DirectScan", "NegativeDirectScan", RenderFault::Scanner, "direct negative pipeline launch failed", "invalid argument"}, RenderFailureCase{"PrintScan", "NegativePrintScan", RenderFault::Scanner, "focused print pipeline launch failed", "invalid argument"}, RenderFailureCase{"DirectCamera", "NegativeDirectScan", RenderFault::Diffusion, "direct camera diffusion launch failed", "DiffusionLaunchFailure api=cuda code=1 stage=launch_multiply_spectrum", "launch_multiply_spectrum"}, RenderFailureCase{"PrintCamera", "NegativePrintScan", RenderFault::Diffusion, "print camera diffusion launch failed", "DiffusionLaunchFailure api=cuda code=1 stage=launch_multiply_spectrum", "launch_multiply_spectrum"}, RenderFailureCase{"PrintEnlarger", "NegativePrintScan", RenderFault::Diffusion, "print enlarger diffusion launch failed", "DiffusionLaunchFailure api=cuda code=1 stage=launch_crop_mix_tile", "launch_crop_mix_tile", true}, RenderFailureCase{"MeterArguments", "NegativeDirectScan", RenderFault::MeterArguments, "CUDA auto-exposure metering failed", "invalid arguments"}, RenderFailureCase{"MeterLaunch", "NegativeDirectScan", RenderFault::MeterLaunch, "CUDA auto-exposure metering failed", "meter_center_weighted partials kernel launch failed"}), [](const testing::TestParamInfo<RenderFailureCase>& info) {
            return info.param.name;
        });

    class AdvancedHalationOfx : public ImplicitStreamOfx {
    protected:
        AdvancedHalationOfx() : ImplicitStreamOfx({"advanced-halation", "negative-direct", "NegativeDirectScan", 0, 4, 16, 8}) {}
    };

    TEST_F(AdvancedHalationOfx, RejectedFrameRecovery) {
        host.set_value(effect, "CameraFilmFormatMm", {8.0});
        host.set_value(effect, "HalationActive", {1});
        host.set_value(effect, "HalationScatterAmount", {0.0});
        host.set_value(effect, "HalationReflectionSource", {1});
        host.set_value(effect, "HalationStrengthRgb", {0.05, 0.0, 0.0});
        host.set_value(effect, "HalationFirstBounceSigmaUm", {600000.0, 65.0, 65.0});
        host.set_value(effect, "CameraDiffusionEnabled", {1});
        host.set_value(effect, "CameraDiffusionFamily", {0});
        host.set_value(effect, "CameraDiffusionStrength", {1.0});
        host.set_value(effect, "CameraDiffusionBloomSize", {1.0e305});
        // Camera diffusion requires an explicit stream even for the default queue.
        host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {static_cast<void*>(cudaStreamLegacy)});
        unsigned submissions = 0;
        beforeRenderAdmission = [&](FjCuda*, const FjCudaContext&, const FjSubmission&) {
            ++submissions;
        };
        const auto rejected = plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr);
        beforeRenderAdmission = {};
        std::printf("Advanced halation: OFX=%d native submissions=%u\n", rejected, submissions);
        EXPECT_EQ(rejected, kOfxStatErrFatal);
        EXPECT_EQ(submissions, 0U);

        host.set_value(effect, "CameraDiffusionBloomSize", {1.0});
        auto* const change = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "CameraDiffusionBloomSize"});
        ASSERT_EQ(plugin->mainEntry(kOfxActionInstanceChanged, effect, change, nullptr), kOfxStatReplyDefault);
        std::vector<float> output(source.size());
        beforeRenderAdmission = [&](FjCuda*, const FjCudaContext&, const FjSubmission&) {
            ++submissions;
        };
        unsigned observations = 0;
        firstRedBounce = [&](const JuicerCuda::ScatterHalationPreparedView& view, cudaStream_t stream) {
            ++observations;
            ASSERT_EQ(view.fullFrameWidth, 16);
            ASSERT_EQ(view.fullFrameHeight, 8);
            const auto& filter = view.descriptor->channels[0].bounce[0];
            EXPECT_FALSE(filter.halfGrid);
            EXPECT_EQ(filter.kind, ScatterHalationGaussianKind::YvvReplicateWide);
            EXPECT_EQ(filter.yvv, JuicerTest::wide_filter(1200.0).yvv);
            std::array<float, std::size_t{16} * 8> blurred{};
            ASSERT_EQ(cudaMemcpyAsync(blurred.data(), view.weightedAccumulation, sizeof(blurred), cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            EXPECT_TRUE(std::ranges::all_of(blurred, [](float value) {
                return std::isfinite(value);
            }));
            EXPECT_TRUE(std::ranges::any_of(blurred, [](float value) {
                return value != 0.F;
            }));
        };
        render_and_read(kOfxStatOK, output);
        firstRedBounce = {};
        beforeRenderAdmission = {};
        EXPECT_EQ(submissions, 1U);
        EXPECT_EQ(observations, 1U);
        EXPECT_TRUE(std::ranges::all_of(output, [](float value) {
            return std::isfinite(value);
        }));
    }

    struct ImageUseGate {
        std::mutex mutex;
        std::condition_variable wake;
        bool released = false;
        std::atomic<bool> complete{false};
        std::atomic<bool> timedOut{false};
        std::promise<void> waitEntered;

        void release() {
            {
                const std::lock_guard lock(mutex);
                released = true;
            }
            wake.notify_all();
        }

        static void CUDART_CB complete_after_release(void* user) {
            auto& gate = *static_cast<ImageUseGate*>(user);
            std::unique_lock lock(gate.mutex);
            if (!gate.wake.wait_for(lock, std::chrono::seconds(10), [&] {
                    return gate.released;
                })) {
                gate.timedOut.store(true);
            }
            gate.complete.store(true);
        }
    };

    TEST_F(ImplicitStreamOfx, StreamControlsLeaseCompletion) {
        cudaStream_t nonblocking = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&nonblocking, cudaStreamNonBlocking), cudaSuccess);
        enum class Property : std::uint8_t {
            ErrUnknown,
            ReplyDefault,
            Absent,
            Null,
            Nonblocking
        };
        for (const auto property : {Property::ErrUnknown, Property::ReplyDefault, Property::Absent, Property::Null, Property::Nonblocking}) {
            SCOPED_TRACE(static_cast<int>(property));
            const bool absent = property == Property::Absent;
            const bool rejected = property == Property::ErrUnknown || property == Property::ReplyDefault;
            int expected = kOfxStatOK;
            if (property == Property::ErrUnknown) {
                expected = kOfxStatErrUnknown;
            } else if (property == Property::ReplyDefault) {
                expected = kOfxStatReplyDefault;
            }
            auto* const selected = property == Property::Nonblocking || rejected ? nonblocking : nullptr;
            host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, absent ? std::vector<ofx_test::InstanceValue>{} : std::vector<ofx_test::InstanceValue>{static_cast<void*>(selected)});
            if (rejected) {
                host.fail_next("get_pointer/OfxImageEffectPropCudaStream", expected);
            }
            host.clear_calls();
            ImageUseGate gate;
            std::future<void> releaser;
            if (absent) {
                releaser = std::async(std::launch::async, [&gate, waitEntered = gate.waitEntered.get_future()] {
                    if (waitEntered.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
                        gate.timedOut.store(true);
                    }
                    gate.release();
                });
            }
            unsigned admissions = 0;
            unsigned enqueues = 0;
            std::vector<std::pair<std::string, bool>> releases;
            beforeRenderAdmission = [&](FjCuda*, const FjCudaContext&, const FjSubmission&) {
                ++admissions;
            };
            afterRenderWork = [&](const FjFrame& frame, cudaStream_t stream) {
                EXPECT_EQ((frame.flags & FJ_FRAME_STREAM_PRESENT) != 0, !absent);
                EXPECT_EQ(stream, selected);
                EXPECT_EQ(frame.stream, reinterpret_cast<std::uintptr_t>(selected));
                if (cudaLaunchHostFunc(stream, ImageUseGate::complete_after_release, &gate) == cudaSuccess) {
                    ++enqueues;
                }
                if (absent) {
                    JuicerTest::calls.beforeSynchronization = [](cudaStream_t, void* user) {
                        static_cast<ImageUseGate*>(user)->waitEntered.set_value();
                    };
                    JuicerTest::calls.beforeSynchronizationUser = &gate;
                }
            };
            host.observe_image_release([&](std::string_view clip) {
                releases.emplace_back(clip, gate.complete.load());
            });
            const auto waits = JuicerTest::calls.synchronizations;
            const auto status = plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr);
            const bool completeAtReturn = gate.complete.load();
            host.observe_image_release({});
            beforeRenderAdmission = {};
            afterRenderWork = {};
            if (absent) {
                releaser.get();
            }
            gate.release();
            EXPECT_EQ(cudaStreamSynchronize(selected), cudaSuccess);
            EXPECT_FALSE(gate.timedOut.load());
            EXPECT_FALSE(host.callback_error());
            EXPECT_EQ(status, expected);
            EXPECT_EQ(admissions, rejected ? 0U : 1U);
            EXPECT_EQ(enqueues, rejected ? 0U : 1U);
            EXPECT_EQ(JuicerTest::calls.synchronizations - waits, absent ? 1U : 0U);
            EXPECT_EQ(completeAtReturn, absent);
            EXPECT_EQ(std::ranges::count_if(host.calls(), [](const auto& call) {
                          return call.operation == "clip_get_image";
                      }),
                      rejected ? 0 : 2);
            EXPECT_EQ(std::ranges::count_if(host.calls(), [](const auto& call) {
                          return call.operation == "get_pointer" && call.property == kOfxImageEffectPropCudaStream;
                      }),
                      1);
            if (rejected) {
                EXPECT_TRUE(releases.empty());
                EXPECT_FALSE(gate.complete.load());
            } else {
                const std::vector<std::pair<std::string, bool>> expectedReleases{{"Output", absent}, {"Source", absent}};
                EXPECT_EQ(releases, expectedReleases);
                EXPECT_TRUE(gate.complete.load());
            }
        }
        EXPECT_EQ(cudaStreamDestroy(nonblocking), cudaSuccess);
    }

    TEST_F(ImplicitStreamOfx, EarlyCancelPreservesPublishedId) {
        std::vector<FjSubmission> selections;
        auto& observe = beforeRenderAdmission;
        observe = [&](FjCuda*, const FjCudaContext&, const FjSubmission& selected) {
            selections.push_back(selected);
        };

        std::vector<float> expected(source.size()), actual(source.size());
        render_and_read(kOfxStatOK, expected);
        unsigned queries = 0;
        (void)host.set_abort_callback([&] {
            return ++queries == 3 ? 1 : 0;
        });
        host.set_property(host.action_args(), kOfxPropTime, {1.0});
        const auto syncs = JuicerTest::calls.synchronizations;
        EXPECT_EQ(plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr), kOfxStatOK);
        EXPECT_EQ(queries, 3U);
        EXPECT_EQ(JuicerTest::calls.synchronizations, syncs);
        (void)host.set_abort_callback({});
        host.set_property(host.action_args(), kOfxPropTime, {kDirect.time});
        render_and_read(kOfxStatOK, actual);
        observe = {};

        ASSERT_EQ(selections.size(), 3U);
        EXPECT_NE(selections[1].frame_token, selections[0].frame_token);
        EXPECT_NE(selections[1].submission_id, selections[0].submission_id);
        EXPECT_EQ(selections[2].frame_token, selections[0].frame_token);
        EXPECT_EQ(selections[2].submission_id, selections[0].submission_id);
        EXPECT_EQ(actual, expected);
    }

    TEST_F(ImplicitStreamOfx, EditsPreserveSampledFrame) {
        const auto edit = [&](double stops) {
            host.set_value(effect, "NegativePush", {stops});
            auto* const change = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "NegativePush"});
            EXPECT_EQ(plugin->mainEntry(kOfxActionInstanceChanged, effect, change, nullptr), kOfxStatReplyDefault);
        };
        host.set_value(effect, "LinkCameraExposureToPush", {1});
        std::vector<float> neutral(source.size()), pushed(source.size()), actual(source.size());
        render_and_read(kOfxStatOK, neutral);
        edit(1.0);
        render_and_read(kOfxStatOK, pushed);
        ASSERT_NE(std::memcmp(neutral.data(), pushed.data(), bytes()), 0);
        edit(0.0);

        const auto renderFrame = [&](double stops, const std::vector<float>& expected) {
            host.clear_calls();
            render_and_read(kOfxStatOK, actual);
            EXPECT_EQ(std::memcmp(actual.data(), expected.data(), bytes()), 0);
            unsigned stopReads = 0;
            unsigned linkReads = 0;
            for (const auto& read : host.parameter_reads()) {
                if (!read.time) {
                    continue;
                }
                if (read.name == "NegativePush") {
                    ++stopReads;
                    EXPECT_EQ(read.time, renderCase.time);
                    EXPECT_EQ(read.status, kOfxStatOK);
                    EXPECT_EQ(read.values, (std::vector<ofx_test::InstanceValue>{stops}));
                } else if (read.name == "LinkCameraExposureToPush") {
                    ++linkReads;
                    EXPECT_EQ(read.time, renderCase.time);
                    EXPECT_EQ(read.status, kOfxStatOK);
                    EXPECT_EQ(read.values, (std::vector<ofx_test::InstanceValue>{1}));
                }
            }
            EXPECT_EQ(stopReads, 1U);
            EXPECT_EQ(linkReads, stops == 0.0 ? 0U : 1U);
        };

        unsigned edits = 0;
        unsigned submissions = 0;
        beforeRenderAdmission = [&](FjCuda*, const FjCudaContext&, const FjSubmission&) {
            ++submissions;
        };
        host.reenter_next("param_get_time/NegativePush", [&] {
            ++edits;
            edit(1.0);
        });
        renderFrame(0.0, neutral);
        EXPECT_EQ(edits, 1U);
        EXPECT_EQ(submissions, 1U);

        submissions = 0;
        renderFrame(1.0, pushed);
        EXPECT_EQ(submissions, 1U);
        EXPECT_EQ(edits, 1U);

        // A selected snapshot survives the edit. The next frame gets the new state.
        submissions = 0;
        beforeRenderAdmission = [&](FjCuda*, const FjCudaContext&, const FjSubmission&) {
            ++submissions;
            edit(0.0);
        };
        renderFrame(1.0, pushed);
        EXPECT_EQ(submissions, 1U);

        submissions = 0;
        beforeRenderAdmission = [&](FjCuda*, const FjCudaContext&, const FjSubmission&) {
            ++submissions;
        };
        renderFrame(0.0, neutral);
        beforeRenderAdmission = {};
        EXPECT_EQ(submissions, 1U);
    }

    class DirEditsOfx : public ImplicitStreamOfx, public testing::WithParamInterface<bool> {
    protected:
        DirEditsOfx() : ImplicitStreamOfx({"dir-edits", GetParam() ? "negative-print" : "negative-direct", GetParam() ? "NegativePrintScan" : "NegativeDirectScan", 1, 4, 1024, 8, 0, 37.25}) {}

        void TearDown() override {
            beforeRenderAdmission = {};
            for (auto* const stream : streams) {
                if (stream) {
                    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                }
            }
            if (other) {
                EXPECT_EQ(plugin->mainEntry(kOfxActionDestroyInstance, other, nullptr, nullptr), kOfxStatOK);
            }
            ImplicitStreamOfx::TearDown();
            for (auto* const stream : streams) {
                if (stream) {
                    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
                }
            }
        }

        OfxImageEffectHandle other = nullptr;
        std::array<cudaStream_t, 2> streams{};
    };

    TEST_P(DirEditsOfx, EditsMatchColdRenders) {
        for (auto& stream : streams) {
            ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
        }
        struct Grade {
            double stops;
            int link;
            int dir;
        };
        constexpr std::array grades{Grade{0., 0, 1}, Grade{1.125, 0, 1}, Grade{1.125, 1, 1}, Grade{1.125, 1, 0}, Grade{-0.75, 1, 1}};
        const auto set = [&](OfxImageEffectHandle target, Grade grade) {
            host.set_value(target, "NegativePush", {grade.stops});
            host.set_value(target, "LinkCameraExposureToPush", {grade.link});
            host.set_value(target, "CouplersActive", {grade.dir});
        };
        const auto open = [&](OfxImageEffectHandle& target, Grade grade) {
            auto* const candidate = host.create_effect();
            ofx_test::author_parameters(host, candidate, renderCase);
            host.set_value(candidate, "GlareActive", {0});
            set(candidate, grade);
            ASSERT_EQ(plugin->mainEntry(kOfxActionCreateInstance, candidate, nullptr, nullptr), kOfxStatOK);
            target = candidate;
        };
        std::array<std::uint64_t, 2> tokens{};
        const auto draw = [&](OfxImageEffectHandle target, std::size_t lane, Grade grade, std::vector<float>& words) {
            images.stream = streams[lane];
            ofx_test::configure(host, target, renderCase, images);
            ASSERT_EQ(cudaMemcpyAsync(images.destination, canaries.data(), bytes(), cudaMemcpyHostToDevice, images.stream), cudaSuccess);
            host.clear_calls();
            unsigned submissions = 0;
            beforeRenderAdmission = [&](FjCuda*, const FjCudaContext&, const FjSubmission& selection) {
                ++submissions;
                tokens[lane] = selection.instance_token;
                EXPECT_EQ(selection.dir_hash > 1, grade.dir != 0);
            };
            const auto status = plugin->mainEntry(kOfxImageEffectActionRender, target, host.action_args(), nullptr);
            beforeRenderAdmission = {};
            ASSERT_EQ(status, kOfxStatOK);
            ASSERT_EQ(submissions, 1U);
            words.resize(source.size());
            ASSERT_EQ(cudaMemcpyAsync(words.data(), images.destination, bytes(), cudaMemcpyDeviceToHost, images.stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(images.stream), cudaSuccess);
            EXPECT_TRUE(ofx_test::canaries_preserved(canaries, words, renderCase));
            EXPECT_TRUE(ofx_test::alpha_preserved(source, words, renderCase));
            unsigned stops = 0;
            unsigned links = 0;
            unsigned active = 0;
            for (const auto& read : host.parameter_reads()) {
                if (!read.time) {
                    continue;
                }
                EXPECT_EQ(read.time, renderCase.time);
                if (read.name == "NegativePush") {
                    ++stops;
                    EXPECT_EQ(read.values, (std::vector<ofx_test::InstanceValue>{grade.stops}));
                } else if (read.name == "LinkCameraExposureToPush") {
                    ++links;
                    EXPECT_EQ(read.values, (std::vector<ofx_test::InstanceValue>{grade.link}));
                } else if (read.name == "CouplersActive") {
                    ++active;
                    EXPECT_EQ(read.values, (std::vector<ofx_test::InstanceValue>{grade.dir}));
                }
            }
            EXPECT_EQ(stops, 1U);
            EXPECT_EQ(links, grade.stops == 0. ? 0U : 1U);
            EXPECT_EQ(active, 1U);
        };

        ASSERT_EQ(plugin->mainEntry(kOfxActionDestroyInstance, effect, nullptr, nullptr), kOfxStatOK);
        effect = nullptr;
        std::array<std::vector<float>, grades.size()> controls;
        for (std::size_t i = 0; i < grades.size(); ++i) {
            ASSERT_NO_FATAL_FAILURE(open(other, grades[i]));
            ASSERT_NO_FATAL_FAILURE(draw(other, 1, grades[i], controls[i]));
            ASSERT_EQ(plugin->mainEntry(kOfxActionDestroyInstance, other, nullptr, nullptr), kOfxStatOK);
            other = nullptr;
            // Unload the submitted owner so every control starts without warm tables.
            ASSERT_EQ(plugin->mainEntry(kOfxActionUnload, nullptr, nullptr, nullptr), kOfxStatOK);
            loaded = false;
            ASSERT_EQ(plugin->mainEntry(kOfxActionLoad, nullptr, nullptr, nullptr), kOfxStatOK);
            loaded = true;
            if (i != 0) {
                ASSERT_NE(controls[i], controls[i - 1]);
            }
        }
        ASSERT_NO_FATAL_FAILURE(open(effect, grades[0]));
        ASSERT_NO_FATAL_FAILURE(open(other, grades[0]));
        std::vector<float> actual;
        for (const auto index : {0U, 1U, 1U, 2U, 3U, 2U, 4U, 0U}) {
            SCOPED_TRACE(index);
            for (const auto lane : {0U, 1U}) {
                auto* const target = lane == 0 ? effect : other;
                set(target, grades[index]);
                ASSERT_NO_FATAL_FAILURE(draw(target, lane, grades[index], actual));
                EXPECT_EQ(std::memcmp(actual.data(), controls[index].data(), bytes()), 0);
            }
            EXPECT_NE(tokens[0], tokens[1]);
        }
    }

    INSTANTIATE_TEST_SUITE_P(Routes, DirEditsOfx, testing::Bool(), [](const testing::TestParamInfo<bool>& info) {
        return info.param ? "Print" : "Direct";
    });

    class LargePrintOfx : public ImplicitStreamOfx {
    protected:
        LargePrintOfx() : ImplicitStreamOfx({"negative-print", "negative-print", "NegativePrintScan", 0, 4, 7680, 540}) {}

        void edit(const char* name, ofx_test::InstanceValue value) {
            host.set_value(effect, name, {std::move(value)});
            auto* const change = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, name});
            ASSERT_EQ(plugin->mainEntry(kOfxActionInstanceChanged, effect, change, nullptr), kOfxStatReplyDefault);
        }

        void enable_print() {
            edit("GlareActive", 1);
            edit("HalationActive", 1);
            edit("CouplersActive", 1);
        }
    };

    TEST_F(LargePrintOfx, EditsMatchDedicatedStorage) {
        ASSERT_NO_FATAL_FAILURE(enable_print());
        std::vector<float> dedicated(source.size()), actual(source.size());
        auto& calls = JuicerTest::calls;
        const auto compare = [&] {
            const auto prior = calls.cachedLogDevelops;
            calls.forceDedicatedGlareBlur = true;
            render_and_read(kOfxStatOK, dedicated);
            calls.forceDedicatedGlareBlur = false;
            EXPECT_EQ(calls.cachedLogDevelops, prior);
            render_and_read(kOfxStatOK, actual);
            EXPECT_EQ(calls.cachedLogDevelops, prior + 1);
            EXPECT_EQ(std::memcmp(dedicated.data(), actual.data(), bytes()), 0);
        };
        compare();
        const auto neutral = actual;
        for (const double stops : {-0.75, 1.125}) {
            edit("NegativePush", stops);
            compare();
            EXPECT_NE(actual, neutral);
            edit("LinkCameraExposureToPush", 1);
            compare();
            const auto linked = actual;
            edit("LinkCameraExposureToPush", 0);
            edit("Exposure", -stops);
            compare();
            EXPECT_EQ(std::memcmp(linked.data(), actual.data(), bytes()), 0);
            edit("Exposure", 0.0);
        }
        edit("NegativePush", 0.0);
        compare();
        EXPECT_EQ(std::memcmp(neutral.data(), actual.data(), bytes()), 0);
    }

    TEST_F(LargePrintOfx, IncompatibleSchedulesStayDedicated) {
        ASSERT_NO_FATAL_FAILURE(enable_print());
        std::vector<float> actual(source.size());
        auto& calls = JuicerTest::calls;
        const auto render = [&](WorkspaceBacking backing) {
            WorkspaceObservation observation{backing, {}, {}};
            const ObserveWorkspace observe(observation);
            const auto before = calls.cachedLogDevelops;
            ASSERT_NO_FATAL_FAILURE(render_and_read(kOfxStatOK, actual));
            ASSERT_NO_FATAL_FAILURE(observation.check_scanner());
            EXPECT_EQ(observation.dir.has_value(), backing.filtered.has_value());
            EXPECT_EQ(observation.printConsumed, backing.scan == ScanSchedule::MaterializedPrint);
            EXPECT_EQ(calls.cachedLogDevelops - before, backing.filtered == DirFilteredStorage::HalationCarrier ? 1U : 0U);
        };
        ASSERT_NO_FATAL_FAILURE(render({.filtered = DirFilteredStorage::HalationCarrier, .blur = GlareBlurStorage::DirTempC}));
        const auto baseline = actual;
        const auto checkEdit = [&](const char* option, ofx_test::InstanceValue value, WorkspaceBacking backing) {
            SCOPED_TRACE(option);
            ASSERT_NO_FATAL_FAILURE(edit(option, std::move(value)));
            ASSERT_NO_FATAL_FAILURE(render(backing));
            // A visible change from the same grade with this control reset
            // establishes that the altered work reached the output.
            EXPECT_NE(std::memcmp(actual.data(), baseline.data(), bytes()), 0);
        };

        checkEdit("HalationActive", 0, {.scan = ScanSchedule::FusedPrint});
        edit("HalationActive", 1);
        checkEdit("CouplersActive", 0, {.filtered = std::nullopt});
        edit("CouplersActive", 1);
        checkEdit("GlareActive", 0, {.blur = GlareBlurStorage::Absent});
        const auto glareOff = actual;
        edit("GlareActive", 1);
        checkEdit("GlareBlurSigmaPx", 0.0, {.blur = GlareBlurStorage::Absent});
        EXPECT_NE(std::memcmp(actual.data(), glareOff.data(), bytes()), 0);
        edit("GlareBlurSigmaPx", 0.5);

        for (const auto* option : {"HalationHighlightBoostEv", "GateWeaveAmount"}) {
            checkEdit(option, 0.5, {});
            edit(option, 0.0);
        }
        {
            SCOPED_TRACE("FilmDustAmount");
            edit("FilmDustAmount", 0.5);
            // Sparse dust can leave this raster clear at the sampled time.
            // The scanner binding still supplies its transmittance to Print.
            ASSERT_NO_FATAL_FAILURE(render({.filmDust = true}));
            edit("FilmDustAmount", 0.0);
        }
        // Diffusion requires a supplied producer stream. This fixture reads
        // back on the legacy default stream.
        host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {static_cast<void*>(cudaStreamLegacy)});
        for (const auto* option : {"CameraDiffusionEnabled", "PrintDiffusionEnabled"}) {
            checkEdit(option, 1, {});
            edit(option, 0);
        }
        checkEdit("GrainActive", 1, {});
        edit("GrainActive", 0);
        checkEdit("ScanRoute", std::string("NegativeDirectScan"), {.blur = GlareBlurStorage::Absent, .scan = ScanSchedule::Direct});
        edit("ScanRoute", std::string("NegativePrintScan"));
        checkEdit("FilmProfileKey", std::string("kodak_ektachrome_100"), {.blur = GlareBlurStorage::Absent, .scan = ScanSchedule::Direct});
        EXPECT_EQ(host.value(effect, "ScanRoute"), (std::vector<ofx_test::InstanceValue>{std::string("PositiveDirectScan")}));
        const auto positiveDirect = actual;
        checkEdit("ScanRoute", std::string("PositivePrintScan"), {});
        EXPECT_NE(std::memcmp(actual.data(), positiveDirect.data(), bytes()), 0);
    }

    enum class Pause : std::uint8_t {
        BeforeSelection,
        AfterSelection
    };

    class StaleOfxSelection : public ImplicitStreamOfx, public testing::WithParamInterface<Pause> {};

    TEST_P(StaleOfxSelection, SuccessorStaysIntact) {
        namespace Registry = JuicerCuda::ResourceManager;
        struct Selection {
            FjCudaContext context;
            FjSubmission submission;
        };
        auto& observe = beforeRenderAdmission;
        FjCudaRetirement idle{};
        FjCuda* native = nullptr;
        observe = [&](FjCuda* owner, const FjCudaContext& context, const FjSubmission&) {
            native = owner;
            idle = {context, 0, 0};
        };
        unsigned queries = 0;
        (void)host.set_abort_callback([&] {
            return ++queries == 3 ? 1 : 0;
        });
        EXPECT_EQ(plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr), kOfxStatOK);
        (void)host.set_abort_callback({});
        observe = {};
        ASSERT_EQ(queries, 3U);
        ASSERT_NE(native, nullptr);
        ASSERT_NE(idle.context.epoch, 0U);

        const auto operations = [] {
            const auto& calls = JuicerTest::calls;
            return std::array{calls.copies, calls.eventRecords, calls.synchronizations, calls.scanErrorReadbacks};
        };
        const auto nextTransaction = [] {
            return Registry::global_state().nextTransactionId.load(std::memory_order_relaxed);
        };
        const bool beforeSelection = GetParam() == Pause::BeforeSelection;
        std::optional<Selection> stale, successor;
        std::vector<float> expected(source.size()), actual(source.size());
        bool renderingSuccessor = false;
        auto successorOperations = operations();
        auto successorNextTransaction = nextTransaction();
        const auto retireAndRenderSuccessor = [&] {
            ASSERT_EQ(fj_cuda_retire_context(native, &idle, nullptr).category, FJ_STATUS_SUCCESS);
            renderingSuccessor = true;
            render_and_read(kOfxStatOK, expected);
            renderingSuccessor = false;
            successorOperations = operations();
            successorNextTransaction = nextTransaction();
        };
        observe = [&](FjCuda* owner, const FjCudaContext& context, const FjSubmission& submission) {
            EXPECT_EQ(owner, native);
            if (renderingSuccessor) {
                successor = {context, submission};
            } else {
                stale = {context, submission};
                if (!beforeSelection) {
                    retireAndRenderSuccessor();
                }
            }
        };
        queries = 0;
        (void)host.set_abort_callback([&] {
            if (!renderingSuccessor && ++queries == 2 && beforeSelection) {
                // The second Rust poll follows inspection and precedes ID selection.
                retireAndRenderSuccessor();
            }
            return 0;
        });
        const auto sourceReleases = host.image_release_count(effect, "Source");
        const auto outputReleases = host.image_release_count(effect, "Output");
        EXPECT_EQ(plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr), kOfxStatErrFatal);
        (void)host.set_abort_callback({});
        observe = {};

        ASSERT_TRUE(stale);
        ASSERT_TRUE(successor);
        EXPECT_EQ(queries, 2U);
        EXPECT_EQ(host.image_release_count(effect, "Source"), sourceReleases + 2);
        EXPECT_EQ(host.image_release_count(effect, "Output"), outputReleases + 2);
        EXPECT_FALSE(host.callback_error());
        EXPECT_EQ(stale->context.epoch, idle.context.epoch);
        EXPECT_NE(successor->context.epoch, idle.context.epoch);
        EXPECT_EQ(stale->context.context, successor->context.context);
        EXPECT_EQ(stale->submission.instance_token, successor->submission.instance_token);
        EXPECT_EQ(stale->submission.frame_token, successor->submission.frame_token);
        if (beforeSelection) {
            EXPECT_GT(stale->submission.submission_id, successor->submission.submission_id);
        } else {
            EXPECT_LT(stale->submission.submission_id, successor->submission.submission_id);
        }
        // Replay the retirement that removed A while B holds the same raw context.
        for (int replay = 0; replay < 2; ++replay) {
            EXPECT_EQ(fj_cuda_retire_context(native, &idle, nullptr).category, FJ_STATUS_PREPARATION_FAILURE);
        }
        EXPECT_EQ(operations(), successorOperations);
        EXPECT_EQ(nextTransaction(), successorNextTransaction);
        ASSERT_EQ(cudaMemcpy(actual.data(), images.destination, bytes(), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(actual, expected);

        std::optional<Selection> retry;
        observe = [&](FjCuda*, const FjCudaContext& context, const FjSubmission& submission) {
            retry = {context, submission};
        };
        render_and_read(kOfxStatOK, actual);
        observe = {};
        ASSERT_TRUE(retry);
        EXPECT_EQ(retry->context.epoch, successor->context.epoch);
        EXPECT_EQ(retry->submission.submission_id, successor->submission.submission_id);
        EXPECT_EQ(JuicerTest::calls.copies, successorOperations[0]);
        EXPECT_EQ(actual, expected);
    }

    INSTANTIATE_TEST_SUITE_P(
        Delay, StaleOfxSelection, testing::Values(Pause::BeforeSelection, Pause::AfterSelection), [](const testing::TestParamInfo<Pause>& info) {
            return info.param == Pause::BeforeSelection ? "BeforeSelection" : "AfterSelection";
        });

    class PortraCompletionOfx : public ImplicitStreamOfx {
    protected:
        PortraCompletionOfx() : ImplicitStreamOfx({"negative-direct", "negative-direct", "NegativeDirectScan", 0, 4, 1024, 8}) {}

        void set_grain(const char* model, int active) {
            host.set_value(effect, "GrainModel", {std::string(model)});
            host.set_value(effect, "GrainActive", {active});
            for (const auto* name : {"GrainModel", "GrainActive"}) {
                auto* const change = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, name});
                ASSERT_EQ(plugin->mainEntry(kOfxActionInstanceChanged, effect, change, nullptr), kOfxStatReplyDefault);
            }
        }
    };

    TEST_F(PortraCompletionOfx, GateWeaveNeedsFrameTiming) {
        host.set_value(effect, "GateWeaveAmount", {1.0});
        auto* const change = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "GateWeaveAmount"});
        ASSERT_EQ(plugin->mainEntry(kOfxActionInstanceChanged, effect, change, nullptr), kOfxStatReplyDefault);
        ASSERT_NO_FATAL_FAILURE(set_grain("film_v1", 1));
        std::vector<float> output(source.size());
        ASSERT_NO_FATAL_FAILURE(render_and_read(kOfxStatOK, output));

        host.set_effect_property(effect, kOfxImageEffectPropFrameRate, {0.0});
        const auto sourceReleases = host.image_release_count(effect, "Source");
        const auto outputReleases = host.image_release_count(effect, "Output");
        unsigned messages = 0;
        std::string messageId;
        std::string messageText;
        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): The OFX host fixture fixes the callback argument order.
        (void)host.set_message_callback([&](std::string_view type, std::string_view id, std::string_view diagnostic) {
            ++messages;
            messageId = id;
            messageText = diagnostic;
            EXPECT_EQ(type, kOfxMessageError);
            EXPECT_EQ(host.image_release_count(effect, "Source"), sourceReleases);
            EXPECT_EQ(host.image_release_count(effect, "Output"), outputReleases);
            return kOfxStatOK;
        });
        const auto status = plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr);
        (void)host.set_message_callback({});
        std::printf("Gate weave only, frame rate=0: OFX=%d messages=%u ID=%s text=\"%s\"\n", status, messages, messageId.c_str(), messageText.c_str());
        EXPECT_EQ(status, kOfxStatErrFatal);
        EXPECT_EQ(messages, 1U);
        EXPECT_EQ(messageId, "FilmJuicerFilmRenderFailure");
        EXPECT_EQ(messageText, "The frame geometry, timing, or effect settings are invalid for dust, scratches, or gate weave.");
        EXPECT_EQ(host.image_release_count(effect, "Source"), sourceReleases + 1);
        EXPECT_EQ(host.image_release_count(effect, "Output"), outputReleases + 1);
        EXPECT_FALSE(host.callback_error());
    }

    TEST_F(PortraCompletionOfx, CompletionFailureReachesHost) {
        struct GrainMode {
            const char* name;
            const char* model;
            int active;
            std::vector<float> pixels;
        };
        std::array modes{GrainMode{"grain off", "current", 0, {}},
                         GrainMode{"Legacy", "current", 1, {}},
                         GrainMode{"Grain v2", "film_v1", 1, {}}};
        std::vector<float> actual(source.size());
        for (auto& [name, model, active, expected] : modes) {
            SCOPED_TRACE(name);
            ASSERT_NO_FATAL_FAILURE(set_grain(model, active));

            expected.resize(source.size());
            ASSERT_NO_FATAL_FAILURE(render_and_read(kOfxStatOK, expected));
            for (const auto& [fault, status] :
                 std::array{std::pair{cudaSuccess, kOfxStatOK}, std::pair{cudaErrorInvalidValue, kOfxStatErrFatal}}) {
                SCOPED_TRACE(fault);
                unsigned queries = 0;
                (void)host.set_abort_callback([&] {
                    if (++queries != 5) {
                        return 0;
                    }
                    JuicerTest::calls.nextSynchronization = fault;
                    return 1;
                });
                const auto sourceReleases = host.image_release_count(effect, "Source");
                const auto outputReleases = host.image_release_count(effect, "Output");
                unsigned messages = 0;
                // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): The OFX host fixture fixes the callback argument order.
                (void)host.set_message_callback([&](std::string_view type, std::string_view id, std::string_view diagnostic) {
                    ++messages;
                    EXPECT_EQ(type, kOfxMessageError);
                    EXPECT_EQ(id, "FilmJuicerFilmRenderFailure");
                    EXPECT_EQ(diagnostic, JuicerTest::implicit_completion_error(fault));
                    EXPECT_EQ(host.image_release_count(effect, "Source"), sourceReleases);
                    EXPECT_EQ(host.image_release_count(effect, "Output"), outputReleases);
                    return kOfxStatOK;
                });
                const auto syncs = JuicerTest::calls.synchronizations;
                const auto records = JuicerTest::calls.eventRecords;
                render_and_read(status, actual);
                (void)host.set_message_callback({});
                (void)host.set_abort_callback({});
                EXPECT_EQ(messages, fault == cudaSuccess ? 0U : 1U);
                EXPECT_EQ(queries, 5U);
                EXPECT_EQ(JuicerTest::calls.synchronizations, syncs + 1);
                EXPECT_GT(JuicerTest::calls.eventRecords, records);
                EXPECT_EQ(JuicerTest::calls.nextSynchronization, cudaSuccess);
                EXPECT_EQ(actual, expected);
            }
            ASSERT_NO_FATAL_FAILURE(render_and_read(kOfxStatOK, actual));
            EXPECT_EQ(actual, expected);
        }
        EXPECT_NE(modes[1].pixels, modes[0].pixels);
        EXPECT_NE(modes[2].pixels, modes[0].pixels);
        EXPECT_NE(modes[2].pixels, modes[1].pixels);
    }

    TEST_F(PortraCompletionOfx, RetiringEpochRejectsGrainReentry) {
        namespace Registry = JuicerCuda::ResourceManager;
        std::vector<float> off(source.size()), expected(source.size()), actual(source.size());
        ASSERT_NO_FATAL_FAILURE(render_and_read(kOfxStatOK, off));
        ASSERT_NO_FATAL_FAILURE(set_grain("film_v1", 1));

        unsigned submissions = 0;
        FjCudaContext lastContext{};
        beforeRenderAdmission = [&](FjCuda*, const FjCudaContext& context, const FjSubmission&) {
            ++submissions;
            lastContext = context;
        };
        render_and_read(kOfxStatOK, expected);
        EXPECT_EQ(submissions, 1U);
        EXPECT_NE(expected, off);
        const auto failedEpoch = lastContext.epoch;
        const Registry::DeviceContextKey key{lastContext.device_id, reinterpret_cast<void*>(lastContext.context)};
        const auto registered = [&] {
            std::vector<Registry::DeviceContextKey> keys;
            Registry::registry_snapshot_context_keys(keys);
            return std::ranges::find(keys, key) != keys.end();
        };
        EXPECT_NE(failedEpoch, 0U);
        EXPECT_TRUE(Registry::registry_accepts_epoch(key, failedEpoch));

        unsigned queries = 0;
        (void)host.set_abort_callback([&] {
            if (++queries != 5) {
                return 0;
            }
            JuicerTest::calls.nextSynchronization = cudaErrorContextIsDestroyed;
            return 1;
        });
        const auto sourceReleases = host.image_release_count(effect, "Source");
        const auto outputReleases = host.image_release_count(effect, "Output");
        const auto waits = JuicerTest::calls.synchronizations;
        unsigned messages = 0;
        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): The OFX host fixture fixes the callback argument order.
        (void)host.set_message_callback([&](std::string_view type, std::string_view id, std::string_view diagnostic) {
            ++messages;
            EXPECT_EQ(type, kOfxMessageError);
            EXPECT_EQ(id, "FilmJuicerCudaContextLoss");
            EXPECT_EQ(diagnostic, JuicerTest::implicit_completion_error(cudaErrorContextIsDestroyed));
            if (messages != 1) {
                return kOfxStatOK;
            }
            EXPECT_EQ(submissions, 2U);
            EXPECT_EQ(lastContext.epoch, failedEpoch);
            EXPECT_TRUE(registered());
            EXPECT_FALSE(Registry::registry_accepts_epoch(key, failedEpoch));
            EXPECT_EQ(host.image_release_count(effect, "Source"), sourceReleases);
            EXPECT_EQ(host.image_release_count(effect, "Output"), outputReleases);
            EXPECT_EQ(JuicerTest::calls.synchronizations, waits + 1);

            EXPECT_EQ(plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr), kOfxStatErrFatal);
            EXPECT_EQ(submissions, 2U);
            EXPECT_EQ(queries, 5U);
            EXPECT_EQ(JuicerTest::calls.synchronizations, waits + 1);
            EXPECT_EQ(host.image_release_count(effect, "Source"), sourceReleases + 1);
            EXPECT_EQ(host.image_release_count(effect, "Output"), outputReleases + 1);
            EXPECT_TRUE(registered());
            EXPECT_FALSE(Registry::registry_accepts_epoch(key, failedEpoch));
            return kOfxStatOK;
        });
        EXPECT_EQ(plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr), kOfxStatErrFatal);
        (void)host.set_message_callback({});
        (void)host.set_abort_callback({});
        EXPECT_EQ(std::exchange(JuicerTest::calls.nextSynchronization, cudaSuccess), cudaSuccess);
        EXPECT_EQ(messages, 1U);
        EXPECT_EQ(host.image_release_count(effect, "Source"), sourceReleases + 2);
        EXPECT_EQ(host.image_release_count(effect, "Output"), outputReleases + 2);
        EXPECT_FALSE(host.callback_error());
        EXPECT_FALSE(registered());

        EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        render_and_read(kOfxStatOK, actual);
        beforeRenderAdmission = {};
        EXPECT_EQ(std::memcmp(actual.data(), expected.data(), bytes()), 0);
        EXPECT_EQ(submissions, 3U);
        EXPECT_NE(lastContext.epoch, failedEpoch);
        EXPECT_TRUE(Registry::registry_accepts_epoch(key, lastContext.epoch));
    }

    TEST_F(ImplicitStreamOfx, ReentryRejectsFailedEpoch) {
        std::vector<float> expected(source.size()), actual(source.size());
        ASSERT_NO_FATAL_FAILURE(render_and_read(kOfxStatOK, expected));
        unsigned queries = 0;
        (void)host.set_abort_callback([&] {
            if (++queries != 5) {
                return 0;
            }
            JuicerTest::calls.nextSynchronization = cudaErrorContextIsDestroyed;
            return 1;
        });
        unsigned messages = 0;
        (void)host.set_message_callback([&](std::string_view, std::string_view id, std::string_view) {
            EXPECT_EQ(id, "FilmJuicerCudaContextLoss");
            if (++messages == 1) {
                const auto input = host.image_release_count(effect, "Source");
                const auto output = host.image_release_count(effect, "Output");
                EXPECT_EQ(plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr), kOfxStatErrFatal);
                EXPECT_EQ(host.image_release_count(effect, "Source"), input + 1);
                EXPECT_EQ(host.image_release_count(effect, "Output"), output + 1);
            }
            return kOfxStatOK;
        });
        const auto input = host.image_release_count(effect, "Source");
        const auto output = host.image_release_count(effect, "Output");
        EXPECT_EQ(plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr), kOfxStatErrFatal);
        EXPECT_EQ(host.image_release_count(effect, "Source"), input + 2);
        EXPECT_EQ(host.image_release_count(effect, "Output"), output + 2);
        EXPECT_EQ(queries, 5U);
        EXPECT_EQ(messages, 1U);
        EXPECT_FALSE(host.callback_error());
        (void)host.set_abort_callback({});
        (void)host.set_message_callback({});
        ASSERT_NO_FATAL_FAILURE(render_and_read(kOfxStatOK, actual));
        EXPECT_EQ(actual, expected);
    }

    TEST_F(ImplicitStreamOfx, DeferredDirReentryAfterContextLoss) {
        namespace Registry = JuicerCuda::ResourceManager;
        host.set_value(effect, "CouplersActive", {1});
        auto* const change = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "CouplersActive"});
        ASSERT_EQ(plugin->mainEntry(kOfxActionInstanceChanged, effect, change, nullptr), kOfxStatReplyDefault);

        std::vector<float> expected(source.size()), actual(source.size());
        const auto producerReadbacks = JuicerTest::calls.scanErrorReadbacks;
        JuicerTest::calls.nextScanDirFailure = true;
        render_and_read(kOfxStatOK, expected);
        ASSERT_FALSE(std::exchange(JuicerTest::calls.nextScanDirFailure, false));
        ASSERT_EQ(JuicerTest::calls.scanErrorReadbacks, producerReadbacks + 1);

        CUcontext context = nullptr;
        ASSERT_EQ(cuCtxGetCurrent(&context), CUDA_SUCCESS);
        ASSERT_NE(context, nullptr);
        const Registry::DeviceContextKey key{0, context};
        const auto registered = [&] {
            std::vector<Registry::DeviceContextKey> keys;
            Registry::registry_snapshot_context_keys(keys);
            return std::ranges::find(keys, key) != keys.end();
        };
        ASSERT_TRUE(registered());
        const auto failedEpoch = Registry::registry_inspect_context(key);
        ASSERT_NE(failedEpoch, 0U);
        ASSERT_TRUE(Registry::registry_accepts_epoch(key, failedEpoch));

        unsigned queries = 0;
        (void)host.set_abort_callback([&] {
            ++queries;
            return 0;
        });
        const auto sourceReleases = host.image_release_count(effect, "Source");
        const auto outputReleases = host.image_release_count(effect, "Output");
        const auto syncs = JuicerTest::calls.synchronizations;
        const auto records = JuicerTest::calls.eventRecords;
        unsigned messages = 0;
        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): The OFX host fixture fixes the callback argument order.
        (void)host.set_message_callback([&](std::string_view, std::string_view id, std::string_view diagnostic) {
            EXPECT_EQ(id, "FilmJuicerDeferredCudaFailure");
            EXPECT_EQ(diagnostic, JuicerTest::implicit_completion_error(cudaErrorContextIsDestroyed));
            if (++messages != 1) {
                return kOfxStatOK;
            }
            EXPECT_TRUE(registered());
            EXPECT_FALSE(Registry::registry_accepts_epoch(key, failedEpoch));
            EXPECT_EQ(JuicerTest::calls.synchronizations, syncs + 1);
            EXPECT_EQ(JuicerTest::calls.eventRecords, records + 1);
            EXPECT_EQ(JuicerTest::calls.scanErrorReadbacks, producerReadbacks + 1);
            EXPECT_EQ(host.image_release_count(effect, "Source"), sourceReleases);
            EXPECT_EQ(host.image_release_count(effect, "Output"), outputReleases);

            const auto outerQueries = queries;
            EXPECT_GT(outerQueries, 0U);
            EXPECT_EQ(plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr), kOfxStatErrFatal);
            EXPECT_EQ(queries, outerQueries);
            EXPECT_EQ(JuicerTest::calls.synchronizations, syncs + 1);
            EXPECT_EQ(JuicerTest::calls.eventRecords, records + 1);
            EXPECT_EQ(JuicerTest::calls.scanErrorReadbacks, producerReadbacks + 1);
            EXPECT_EQ(host.image_release_count(effect, "Source"), sourceReleases + 1);
            EXPECT_EQ(host.image_release_count(effect, "Output"), outputReleases + 1);
            EXPECT_TRUE(registered());
            return kOfxStatOK;
        });
        JuicerTest::calls.nextSynchronization = cudaErrorContextIsDestroyed;
        EXPECT_EQ(plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr), kOfxStatErrFatal);
        (void)host.set_message_callback({});
        (void)host.set_abort_callback({});
        EXPECT_EQ(std::exchange(JuicerTest::calls.nextSynchronization, cudaSuccess), cudaSuccess);
        EXPECT_EQ(messages, 1U);
        EXPECT_EQ(host.image_release_count(effect, "Source"), sourceReleases + 2);
        EXPECT_EQ(host.image_release_count(effect, "Output"), outputReleases + 2);
        EXPECT_FALSE(host.callback_error());
        EXPECT_FALSE(registered());

        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        ASSERT_NO_FATAL_FAILURE(render_and_read(kOfxStatOK, actual));
        EXPECT_EQ(actual, expected);
        ASSERT_TRUE(registered());
        const auto recoveredEpoch = Registry::registry_inspect_context(key);
        EXPECT_NE(recoveredEpoch, failedEpoch);
        EXPECT_TRUE(Registry::registry_accepts_epoch(key, recoveredEpoch));
    }
} // namespace
