#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "juicer_cuda_api.h"
#include "juicer_cuda_owner.h"
#include "Cuda/JuicerCudaExecutor.h"
#include "Cuda/ResourceManager/JuicerCudaResourceManager.h"
#include "ProcessRoot.h"
#include "failure_points.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <barrier>
#include <bit>
#include <thread>
#include "Cuda/Diffusion/CufftBinding.h"
#endif

#if defined(JUICER_DRIVER_BOOTSTRAP_TEST)
namespace JuicerTest {
    thread_local bool (*allowDriverLookup)(const char* name) = nullptr;
}
#endif

namespace JuicerProcess::TestSupport {
    class RootLifetimeObserver {
    public:
        static void add_instance(Root& root) {
            root._cudaContextResources[{{0, reinterpret_cast<void*>(std::uintptr_t{1})}, 1}].grainInstances[71] = {23, true};
        }
        static bool has_instance(const Root& root) {
            const auto& instances = root._cudaContextResources.begin()->second.grainInstances;
            return instances.contains(71) && instances.at(71).active && instances.at(71).latestSnapshotId == 23;
        }
        static void remove_fixture(Root& root) {
            root._cudaContextResources.clear();
        }
    };
} // namespace JuicerProcess::TestSupport

namespace {
    FjFrame frame_at() {
        FjFrame frame{};
        frame.source = {0x1000, {-2, -3, 6, 5}, 144, FJ_COMPONENTS_RGBA, FJ_DEPTH_FLOAT32};
        frame.destination = {0x2000, {-4, -5, 4, 3}, 160, FJ_COMPONENTS_RGBA, FJ_DEPTH_FLOAT32};
        frame.render_window = {-1, -2, 3, 2};
        frame.full_frame_extent = frame.source.bounds;
        return frame;
    }

    class InspectHost : public testing::Test {
    protected:
        void SetUp() override {
            ASSERT_EQ(fj_cuda_create(&owner, nullptr).category, FJ_STATUS_SUCCESS);
        }
        void TearDown() override {
            JuicerTest::failureHook = {};
            if (owner) {
                EXPECT_EQ(fj_cuda_destroy(owner, nullptr).category, FJ_STATUS_SUCCESS);
            }
        }
        void closed_error(bool consuming, bool ordinary = false) {
            ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
            ASSERT_TRUE(JuicerCuda::registered_owner_closed(owner));
            const auto point = [=] {
                if (ordinary) {
                    return JuicerTest::FailurePoint::ClosedShutdownResult;
                }
                return consuming ? JuicerTest::FailurePoint::DestroyAdmission : JuicerTest::FailurePoint::ShutdownAdmission;
            }();
            JuicerTest::failureHook = [point, ordinary](JuicerTest::FailurePoint selected, JuicerCuda::Failure* failure) {
                if (selected == point) {
                    if (ordinary) {
                        JuicerCuda::set_failure(*failure, {FJ_STATUS_CUDA_FAILURE, FJ_API_CUDA_RUNTIME, cudaErrorInvalidValue}, "original terminal admission failure");
                        return true;
                    }
                    throw JuicerCuda::ExecutionFailure{{{FJ_STATUS_CUDA_FAILURE, FJ_API_CUDA_RUNTIME, cudaErrorInvalidValue}, "original terminal admission failure"}};
                }
                return false;
            };
            std::array<char, 128> text{};
            FjErrorBuffer error{text.data(), text.size(), 0};
            const auto result = consuming ? fj_cuda_destroy(owner, &error) : fj_cuda_shutdown(owner, &error);
            EXPECT_EQ(result.category, FJ_STATUS_CUDA_FAILURE);
            EXPECT_EQ(result.api, FJ_API_CUDA_RUNTIME);
            EXPECT_EQ(result.native_code, cudaErrorInvalidValue);
            EXPECT_STREQ(text.data(), "original terminal admission failure");
            EXPECT_TRUE(JuicerCuda::registered_owner_closed(owner));
            JuicerTest::failureHook = {};
            auto* const consumed = std::exchange(owner, nullptr);
            EXPECT_EQ(fj_cuda_destroy(consumed, nullptr).category, FJ_STATUS_SUCCESS);
            EXPECT_EQ(fj_cuda_check_terminal(consumed, nullptr).category, FJ_STATUS_PREPARATION_FAILURE);
        }
        void registration_and_invalid_diagnostic() {
            ASSERT_EQ(fj_cuda_shutdown(owner, nullptr).category, FJ_STATUS_SUCCESS);
            bool entered = false;
            JuicerTest::failureHook = [&](JuicerTest::FailurePoint point, JuicerCuda::Failure*) {
                if (point == JuicerTest::FailurePoint::DestroyAdmission && !entered) {
                    entered = true;
                    EXPECT_EQ(fj_cuda_destroy(owner, nullptr).category, FJ_STATUS_SUCCESS);
                }
                return false;
            };
            // The test reenters before the registration lock, consumes the owner,
            // and makes the outer locked recheck reject without a dereference.
            auto* const consumed = owner;
            EXPECT_EQ(fj_cuda_destroy(consumed, nullptr).category, FJ_STATUS_PREPARATION_FAILURE);
            owner = nullptr;
            EXPECT_TRUE(entered);
            JuicerTest::failureHook = {};
            ASSERT_EQ(fj_cuda_create(&owner, nullptr).category, FJ_STATUS_SUCCESS);
            std::array<char, 3> sentinel{'x', 'y', 'z'};
            FjErrorBuffer error{sentinel.data() + 1, std::numeric_limits<std::size_t>::max(), 42};
            const auto entries = JuicerTest::destroyEntries;
            auto* const invalidDiagnosticOwner = std::exchange(owner, nullptr);
            EXPECT_EQ(fj_cuda_destroy(invalidDiagnosticOwner, &error).category, FJ_STATUS_UNSUPPORTED_INPUT);
            EXPECT_EQ(JuicerTest::destroyEntries, entries + 1);
            EXPECT_EQ(error.length, 0U);
            EXPECT_EQ(sentinel, (std::array<char, 3>{'x', 'y', 'z'}));
            EXPECT_EQ(fj_cuda_check_terminal(invalidDiagnosticOwner, nullptr).category, FJ_STATUS_PREPARATION_FAILURE);
            ASSERT_EQ(fj_cuda_create(&owner, nullptr).category, FJ_STATUS_SUCCESS);
        }
        void oversized_retirement(const FjCudaContext* inspected = nullptr) {
            using Observer = JuicerProcess::TestSupport::RootLifetimeObserver;
            {
                const JuicerCuda::NativeCall call(owner);
                Observer::add_instance(call.root());
            }
            std::array<char, 3> sentinel{'x', 'y', 'z'};
            FjErrorBuffer error{sentinel.data() + 1, static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) + 1, 73};
            EXPECT_EQ(fj_cuda_retire_instance(owner, 71, &error).category, FJ_STATUS_UNSUPPORTED_INPUT);
            EXPECT_EQ(error.length, 0U);
            EXPECT_EQ(sentinel, (std::array<char, 3>{'x', 'y', 'z'}));
            {
                const JuicerCuda::NativeCall call(owner);
                EXPECT_TRUE(Observer::has_instance(call.root()));
            }
            EXPECT_EQ(fj_cuda_check_terminal(owner, nullptr).category, FJ_STATUS_SUCCESS);
            if (inspected) {
                const JuicerCuda::ResourceManager::DeviceContextKey key{inspected->device_id, reinterpret_cast<void*>(inspected->context)};
                EXPECT_TRUE(JuicerCuda::ResourceManager::registry_accepts_epoch(key, inspected->epoch));
                EXPECT_EQ(JuicerCuda::ResourceManager::registry_inspect_context(key), inspected->epoch);
            }
            EXPECT_EQ(fj_cuda_retire_instance(owner, 71, nullptr).category, FJ_STATUS_SUCCESS);
            const JuicerCuda::NativeCall call(owner);
            EXPECT_FALSE(Observer::has_instance(call.root()));
            Observer::remove_fixture(call.root());
        }
        void reject(const FjFrame& frame) {
            FjCudaContext context{73, 91, 17};
            std::array<char, 9> text{};
            FjErrorBuffer error{text.data(), text.size(), 42};
            const auto result = fj_cuda_inspect(owner, &frame, &context, &error);
            EXPECT_EQ(result.category, FJ_STATUS_UNSUPPORTED_INPUT) << text.data();
            EXPECT_EQ(result.api, FJ_API_NONE);
            EXPECT_EQ(result.native_code, 0);
            EXPECT_EQ(context.device_id, 73);
            EXPECT_EQ(context.context, 91U);
            EXPECT_EQ(context.epoch, 17U);
            EXPECT_EQ(error.length, text.size() - 1);
            EXPECT_EQ(text.back(), '\0');
        }
        FjCuda* owner = nullptr;
    };

#if !defined(JUICER_CUDA_INSPECT_GPU_TEST)
    TEST_F(InspectHost, ClosedSurvivesNonconsumingFailure) {
        closed_error(false);
    }

#if defined(_WIN32)
    TEST_F(InspectHost, CufftSiblingPathAtWin32Limit) {
        using JuicerCuda::cufft_sibling_path_for_test;
        struct Prefixes {
            std::wstring_view plain;
            std::wstring_view extended;
        };
        constexpr std::array kPaths{
            Prefixes{LR"(C:\)", LR"(\\?\C:\)"},
            Prefixes{LR"(\\server\share\)", LR"(\\?\UNC\server\share\)"},
        };
        constexpr std::wstring_view kDll = L"cufft64_12.dll";
        constexpr std::wstring_view kOfx = L"longmodule.ofx";
        static_assert(kOfx.size() == kDll.size());
        for (const auto& [plain, extended] : kPaths) {
            for (const std::size_t length : {MAX_PATH - 1, MAX_PATH}) {
                const auto directory = std::wstring(length - plain.size() - kDll.size() - 1, L'x') + L'\\';
                const auto plainDirectory = std::wstring(plain) + directory;
                const auto extendedDirectory = std::wstring(extended) + directory;
                const auto image = plainDirectory + kOfx.data();
                ASSERT_EQ(image.size(), length);
                const auto expected = (length < MAX_PATH ? plainDirectory : extendedDirectory) + kDll.data();
                EXPECT_EQ(cufft_sibling_path_for_test(image), expected);
                EXPECT_EQ(cufft_sibling_path_for_test(extendedDirectory + kOfx.data()), extendedDirectory + kDll.data());
                const auto shorterImage = plainDirectory + L"juicer.ofx";
                ASSERT_LT(shorterImage.size(), static_cast<std::size_t>(MAX_PATH));
                EXPECT_EQ(cufft_sibling_path_for_test(shorterImage), expected);
            }
        }
    }

    TEST_F(InspectHost, CufftCreateRacesAndReleases) {
        using JuicerTest::FailurePoint;
        using namespace JuicerCuda;
        ASSERT_EQ(fj_cuda_destroy(std::exchange(owner, nullptr), nullptr).category, FJ_STATUS_SUCCESS);
        constexpr wchar_t kDll[] = L"cufft64_12.dll";
        for (const bool inject : {false, true}) {
            std::barrier ready(2);
            struct Attempt {
                FjCuda* owner = nullptr;
                FjStatus status{};
                std::array<char, 1024> text{};
            };
            const auto create = [&](Attempt& attempt, bool reject) {
                JuicerTest::failureHook = [&](FailurePoint point, Failure*) {
                    if (point == (inject ? FailurePoint::CufftIdentityCompare : FailurePoint::CufftPublish)) {
                        ready.arrive_and_wait();
                        return reject;
                    }
                    return false;
                };
                FjErrorBuffer error{attempt.text.data(), attempt.text.size(), 0};
                attempt.status = fj_cuda_create(&attempt.owner, &error);
                JuicerTest::failureHook = {};
            };
            Attempt first;
            Attempt second;
            std::jthread contender([&] {
                create(first, inject);
            });
            create(second, false);
            contender.join();
            EXPECT_NE(first.owner != nullptr, second.owner != nullptr);
            const auto& winner = first.owner ? first : second;
            const auto& loser = first.owner ? second : first;
            EXPECT_EQ(winner.status.category, FJ_STATUS_SUCCESS);
            EXPECT_STREQ(winner.text.data(), "");
            EXPECT_EQ(loser.status.category, FJ_STATUS_PREPARATION_FAILURE);
            EXPECT_EQ(loser.status.api, FJ_API_NONE);
            EXPECT_EQ(loser.status.native_code, 0);
            EXPECT_NE(std::string_view(loser.text.data()).find(inject ? "identity mismatch" : "already has an owner"), std::string_view::npos);
            auto* const module = GetModuleHandleW(kDll);
            ASSERT_TRUE(winner.owner && module);
            const auto& table = cufft_api();
            EXPECT_EQ(std::bit_cast<FARPROC>(table.create), GetProcAddress(module, "cufftCreate"));
            EXPECT_EQ(std::bit_cast<FARPROC>(table.setAutoAllocation), GetProcAddress(module, "cufftSetAutoAllocation"));
            EXPECT_EQ(std::bit_cast<FARPROC>(table.makePlanMany), GetProcAddress(module, "cufftMakePlanMany"));
            EXPECT_EQ(std::bit_cast<FARPROC>(table.setWorkArea), GetProcAddress(module, "cufftSetWorkArea"));
            EXPECT_EQ(std::bit_cast<FARPROC>(table.setStream), GetProcAddress(module, "cufftSetStream"));
            EXPECT_EQ(std::bit_cast<FARPROC>(table.execR2c), GetProcAddress(module, "cufftExecR2C"));
            EXPECT_EQ(std::bit_cast<FARPROC>(table.execC2r), GetProcAddress(module, "cufftExecC2R"));
            EXPECT_EQ(std::bit_cast<FARPROC>(table.destroy), GetProcAddress(module, "cufftDestroy"));
            EXPECT_EQ(fj_cuda_shutdown(winner.owner, nullptr).category, FJ_STATUS_SUCCESS);
            EXPECT_EQ(GetModuleHandleW(kDll), module);
            EXPECT_EQ(fj_cuda_destroy(winner.owner, nullptr).category, FJ_STATUS_SUCCESS);
            EXPECT_EQ(GetModuleHandleW(kDll), nullptr);
        }
        JuicerTest::failureHook = [](FailurePoint point, Failure*) {
            return point == FailurePoint::CufftIdentityLookup;
        };
        std::array<char, 3> guarded{'a', 'b', 'c'};
        FjErrorBuffer error{guarded.data() + 1, 1, 99};
        const auto status = fj_cuda_create(&owner, &error);
        JuicerTest::failureHook = {};
        EXPECT_EQ(owner, nullptr);
        EXPECT_EQ(status.category, FJ_STATUS_PREPARATION_FAILURE);
        EXPECT_EQ(status.api, FJ_API_NONE);
        EXPECT_EQ(status.native_code, 0);
        EXPECT_EQ(error.length, 0U);
        EXPECT_EQ(guarded, (std::array<char, 3>{'a', '\0', 'c'}));
        EXPECT_EQ(GetModuleHandleW(kDll), nullptr);
        ASSERT_EQ(fj_cuda_create(&owner, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(fj_cuda_destroy(std::exchange(owner, nullptr), nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(GetModuleHandleW(kDll), nullptr);
    }
#endif
    TEST_F(InspectHost, ClosedSurvivesConsumingFailure) {
        closed_error(true);
    }
    TEST_F(InspectHost, ClosedSurvivesOrdinaryDestroyFailure) {
        closed_error(true, true);
    }
    TEST_F(InspectHost, DestroyRechecksRegistrationAndConsumesWithInvalidDiagnostic) {
        registration_and_invalid_diagnostic();
    }
    TEST_F(InspectHost, OversizedRetirementDiagnosticAllowsRetry) {
        oversized_retirement();
    }
    TEST_F(InspectHost, InvalidArgumentsLeaveOutputUnchanged) {
        auto frame = frame_at();
        FjCudaContext context{73, 91, 17};
        EXPECT_EQ(fj_cuda_inspect(nullptr, &frame, &context, nullptr).category, FJ_STATUS_UNSUPPORTED_INPUT);
        EXPECT_EQ(fj_cuda_inspect(owner, nullptr, &context, nullptr).category, FJ_STATUS_UNSUPPORTED_INPUT);
        EXPECT_EQ(fj_cuda_inspect(owner, &frame, nullptr, nullptr).category, FJ_STATUS_UNSUPPORTED_INPUT);
        FjErrorBuffer error{nullptr, 5, 42};
        EXPECT_EQ(fj_cuda_inspect(owner, &frame, &context, &error).category, FJ_STATUS_UNSUPPORTED_INPUT);
        EXPECT_EQ(context.device_id, 73);
        EXPECT_EQ(context.context, 91U);
    }

    TEST_F(InspectHost, RenderRejectsInvalidArgumentsBeforeCudaDiscovery) {
        auto frame = frame_at();
        frame.source.address = 0;
        const FjCudaContext context{0, 1, 1};
        const FjSubmission submission{1, 0, 1, 1, 1, 1, 1};
        const FjPreparedHostData prepared{};
        const auto category = [&](FjCuda* inputOwner, const FjCudaContext* inputContext, const FjFrame* inputFrame, const FjSubmission* inputSubmission, const FjPreparedHostData* inputPrepared, FjErrorBuffer* error) {
            return fj_cuda_render(inputOwner, inputContext, inputFrame, inputSubmission, inputPrepared, nullptr, {}, error).status.category;
        };
        EXPECT_EQ(category(nullptr, &context, &frame, &submission, &prepared, nullptr), FJ_STATUS_UNSUPPORTED_INPUT);
        EXPECT_EQ(category(owner, nullptr, &frame, &submission, &prepared, nullptr), FJ_STATUS_UNSUPPORTED_INPUT);
        EXPECT_EQ(category(owner, &context, nullptr, &submission, &prepared, nullptr), FJ_STATUS_UNSUPPORTED_INPUT);
        EXPECT_EQ(category(owner, &context, &frame, nullptr, &prepared, nullptr), FJ_STATUS_UNSUPPORTED_INPUT);
        EXPECT_EQ(category(owner, &context, &frame, &submission, nullptr, nullptr), FJ_STATUS_UNSUPPORTED_INPUT);
        EXPECT_EQ(category(reinterpret_cast<FjCuda*>(std::uintptr_t{1}), &context, &frame, &submission, &prepared, nullptr), FJ_STATUS_PREPARATION_FAILURE);
        EXPECT_EQ(category(owner, &context, &frame, &submission, &prepared, nullptr), FJ_STATUS_UNSUPPORTED_INPUT);
        FjErrorBuffer malformed{nullptr, 1, 99};
        EXPECT_EQ(category(owner, &context, &frame, &submission, &prepared, &malformed), FJ_STATUS_UNSUPPORTED_INPUT);
        EXPECT_EQ(malformed.length, 0U);
    }

    TEST_F(InspectHost, FlagsWindowsAndComponents) {
        auto frame = frame_at();
        constexpr std::uint32_t unsupportedFlag = std::uint32_t{1} << 31;
        frame.flags = FJ_FRAME_THUMBNAIL | unsupportedFlag;
        reject(frame);
        frame = frame_at();
        frame.stream = 1;
        reject(frame);
        for (const FjRect window : {FjRect{0, 0, 0, 1}, FjRect{0, 0, 1, 0}, FjRect{2, 0, 1, 1}, FjRect{-3, -2, 3, 2}, FjRect{-1, -2, 5, 2}, FjRect{-1, -4, 3, 2}, FjRect{-1, -2, 3, 4}}) {
            frame = frame_at();
            frame.render_window = window;
            reject(frame);
        }
        frame = frame_at();
        frame.full_frame_extent = {};
        reject(frame);
        frame = frame_at();
        frame.destination.components = FJ_COMPONENTS_RGB;
        reject(frame);
    }

    TEST_F(InspectHost, EachImageIsValidatedIndependently) {
        for (const bool source : {true, false}) {
            for (int fault = 0; fault < 14; ++fault) {
                SCOPED_TRACE(std::to_string(source) + ":" + std::to_string(fault));
                auto frame = frame_at();
                auto& image = source ? frame.source : frame.destination;
                switch (fault) {
                    case 0:
                        image.address = 0;
                        break;
                    case 1:
                        image.components = 1;
                        break;
                    case 2:
                        image.depth = 2;
                        break;
                    case 3:
                        image.bounds.x2 = image.bounds.x1;
                        break;
                    case 4:
                        image.bounds.y2 = image.bounds.y1 - 1;
                        break;
                    case 5:
                        image.row_bytes = 0;
                        break;
                    case 6:
                        image.row_bytes = -144;
                        break;
                    case 7:
                        image.row_bytes = 124;
                        break;
                    case 8:
                        image.row_bytes = std::numeric_limits<std::ptrdiff_t>::max() - 3;
                        break;
                    case 9:
                        image.address = std::numeric_limits<std::uintptr_t>::max() - 3;
                        break;
                    case 10:
                        image.bounds.x1 = std::numeric_limits<std::int32_t>::min();
                        image.bounds.x2 = std::numeric_limits<std::int32_t>::max();
                        break;
                    case 11:
                        image.address += 1;
                        break;
                    case 12:
                        image.row_bytes += 1;
                        break;
                    case 13:
                        image.bounds.y1 = frame.render_window.y1 + 1;
                        break;
                    default:
                        FAIL() << "Unknown image fault " << fault;
                }
                reject(frame);
            }
        }
    }

    TEST_F(InspectHost, EqualAndPartialAccessOverlap) {
        auto frame = frame_at();
        frame.destination = frame.source;
        reject(frame);
        frame.destination.address += 16;
        reject(frame);
    }

#endif

#if defined(JUICER_CUDA_INSPECT_GPU_TEST)
    class InspectGpu : public InspectHost {
    protected:
        void SetUp() override {
            InspectHost::SetUp();
            ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&source, 4096), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&destination, 4096), cudaSuccess);
        }
        void TearDown() override {
            EXPECT_EQ(cudaFree(source), cudaSuccess);
            EXPECT_EQ(cudaFree(destination), cudaSuccess);
            InspectHost::TearDown();
        }
        [[nodiscard]] FjFrame frame() const {
            auto result = frame_at();
            result.source.address = reinterpret_cast<std::uintptr_t>(source);
            result.destination.address = reinterpret_cast<std::uintptr_t>(destination);
            return result;
        }
        void* source = nullptr;
        void* destination = nullptr;
    };

    TEST_F(InspectGpu, BootstrapReportsOpenAndMissingSymbolFailures) {
#if defined(_WIN32)
        constexpr const char* library = "nvcuda.dll";
#else
        constexpr const char* library = "libcuda.so.1";
#endif
        static thread_local const char* rejectedName = nullptr;
        static thread_local std::array<const char*, 5> attempted{};
        static thread_local std::size_t attempts = 0;
        const auto input = frame();
        for (const bool failOpen : {true, false}) {
            rejectedName = failOpen ? library : "cuCtxGetCurrent";
            attempts = 0;
            JuicerTest::allowDriverLookup = [](const char* name) {
                if (attempts < attempted.size()) {
                    attempted[attempts] = name;
                }
                ++attempts;
                return std::strcmp(name, rejectedName) != 0;
            };
            FjCudaContext context{73, 91, 17};
            std::array<char, 128> text{};
            FjErrorBuffer error{text.data(), text.size(), 0};
            const auto result = fj_cuda_inspect(owner, &input, &context, &error);
            JuicerTest::allowDriverLookup = nullptr;

            EXPECT_EQ(result.category, FJ_STATUS_PREPARATION_FAILURE);
            EXPECT_EQ(result.api, FJ_API_NONE);
            EXPECT_EQ(result.native_code, 0);
            const auto expected = failOpen ? std::string(library) + " not available" : "cuCtxGetCurrent symbol not found";
            EXPECT_EQ(std::string(text.data(), error.length), expected);
            EXPECT_EQ(context.context, 91U);
            EXPECT_EQ(attempts, failOpen ? 1U : 5U);
            EXPECT_STREQ(attempted[0], library);
            if (!failOpen) {
                EXPECT_STREQ(attempted[1], "cuCtxGetCurrent");
                EXPECT_STREQ(attempted[2], "cuStreamGetCtx");
                EXPECT_STREQ(attempted[3], "cuPointerGetAttribute");
                EXPECT_STREQ(attempted[4], "cuMemGetAddressRange_v2");
            }
            std::printf("Bootstrap: %s (%u/%u/%d; %zu open/symbol requests)\n",
                        text.data(),
                        result.category,
                        result.api,
                        result.native_code,
                        attempts);
        }
    }

    TEST_F(InspectGpu, ExactIdentityAndDistinctOrigins) {
        const auto input = frame();
        FjCudaContext context{};
        EXPECT_EQ(fj_cuda_inspect(owner, &input, &context, nullptr).category, FJ_STATUS_SUCCESS);
        CUcontext current = nullptr;
        ASSERT_EQ(cuCtxGetCurrent(&current), CUDA_SUCCESS);
        EXPECT_EQ(context.device_id, 0);
        EXPECT_EQ(context.context, reinterpret_cast<std::uintptr_t>(current));
    }

    TEST_F(InspectGpu, ClosedSurvivesNonconsumingFailure) {
        closed_error(false);
    }
    TEST_F(InspectGpu, ClosedSurvivesConsumingFailure) {
        closed_error(true);
    }
    TEST_F(InspectGpu, ClosedSurvivesOrdinaryDestroyFailure) {
        closed_error(true, true);
    }
    TEST_F(InspectGpu, DestroyRechecksRegistrationAndConsumesWithInvalidDiagnostic) {
        registration_and_invalid_diagnostic();
    }
    TEST_F(InspectGpu, OversizedRetirementDiagnosticAllowsRetry) {
        const auto input = frame();
        FjCudaContext context{};
        ASSERT_EQ(fj_cuda_inspect(owner, &input, &context, nullptr).category, FJ_STATUS_SUCCESS);
        oversized_retirement(&context);
        EXPECT_TRUE(JuicerCuda::ResourceManager::registry_accepts_epoch({context.device_id, reinterpret_cast<void*>(context.context)}, context.epoch));
    }

    TEST_F(InspectGpu, RetirementPreservesExceptionAndInspectionRejectionDetails) {
        const auto input = frame();
        FjCudaContext context{};
        ASSERT_EQ(fj_cuda_inspect(owner, &input, &context, nullptr).category, FJ_STATUS_SUCCESS);
        const FjCudaRetirement identity{context, 0, 0};
        std::array<char, 128> text{};
        FjErrorBuffer error{text.data(), text.size(), 0};
        for (int fault = 0; fault < 4; ++fault) {
            JuicerTest::failureHook = [fault](JuicerTest::FailurePoint point, JuicerCuda::Failure*) {
                if (point == JuicerTest::FailurePoint::ContextRetirement) {
                    if (fault == 0) {
                        throw std::runtime_error("specific context retirement exception");
                    }
                    if (fault == 1) {
                        throw std::bad_alloc{};
                    }
                    if (fault == 2) {
                        throw JuicerCuda::ExecutionFailure{{{FJ_STATUS_CUFFT_FAILURE, FJ_API_CUFFT, CUFFT_INVALID_PLAN}, "specific typed context retirement detail"}};
                    }
                }
                return fault == 3 && point == JuicerTest::FailurePoint::InspectionRetirement;
            };
            const auto result = fj_cuda_retire_context(owner, &identity, &error);
            if (fault == 0) {
                EXPECT_EQ(result.category, FJ_STATUS_INTERNAL_FAILURE);
                EXPECT_STREQ(text.data(), "specific context retirement exception");
            } else if (fault == 1) {
                EXPECT_EQ(result.category, FJ_STATUS_ALLOCATION_FAILURE);
                EXPECT_STREQ(text.data(), "CUDA context retirement allocation failed");
            } else if (fault == 2) {
                EXPECT_EQ(result.category, FJ_STATUS_CUFFT_FAILURE);
                EXPECT_EQ(result.api, FJ_API_CUFFT);
                EXPECT_EQ(result.native_code, CUFFT_INVALID_PLAN);
                EXPECT_STREQ(text.data(), "specific typed context retirement detail");
            } else {
                EXPECT_EQ(result.category, FJ_STATUS_PREPARATION_FAILURE);
                EXPECT_STREQ(text.data(), "inspection-only context registry retire rejected");
                EXPECT_LT(error.length, text.size());
            }
        }
        JuicerTest::failureHook = {};
        EXPECT_EQ(fj_cuda_retire_context(owner, &identity, nullptr).category, FJ_STATUS_SUCCESS);
    }

    TEST_F(InspectGpu, RepeatedInspectionLeavesAnIdleRetirableEpoch) {
        const auto input = frame();
        FjCudaContext first{}, again{}, next{};
        ASSERT_EQ(fj_cuda_inspect(owner, &input, &first, nullptr).category, FJ_STATUS_SUCCESS);
        ASSERT_EQ(fj_cuda_inspect(owner, &input, &again, nullptr).category, FJ_STATUS_SUCCESS);
        ASSERT_NE(first.epoch, 0U);
        EXPECT_EQ(first.epoch, again.epoch);
        const FjCudaRetirement idle{first, 0, 0};
        ASSERT_EQ(fj_cuda_retire_context(owner, &idle, nullptr).category, FJ_STATUS_SUCCESS);
        ASSERT_EQ(fj_cuda_inspect(owner, &input, &next, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(next.context, first.context);
        EXPECT_NE(next.epoch, first.epoch);
        EXPECT_NE(fj_cuda_retire_context(owner, &idle, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(fj_cuda_inspect(owner, &input, &again, nullptr).category, FJ_STATUS_SUCCESS);
        EXPECT_EQ(again.epoch, next.epoch);
    }

    TEST_F(InspectGpu, AllocationCoverageIncludesFullSourceAndDestinationBounds) {
        for (const bool sourceImage : {true, false}) {
            auto input = frame();
            auto& image = sourceImage ? input.source : input.destination;
            image.address += 4096 - 128;
            reject(input);
        }
        auto input = frame();
        input.source.address += 4096 - (7 * 144 + 128);
        FjCudaContext context{};
        EXPECT_EQ(fj_cuda_inspect(owner, &input, &context, nullptr).category, FJ_STATUS_SUCCESS);
        input.source.address += sizeof(float);
        reject(input);
    }

    TEST_F(InspectGpu, RejectsHostMemoryAndForeignContext) {
        std::array<float, 400> host{};
        auto input = frame();
        input.destination.address = reinterpret_cast<std::uintptr_t>(host.data());
        reject(input);
        CUcontext original = nullptr;
        CUcontext other = nullptr;
        ASSERT_EQ(cuCtxGetCurrent(&original), CUDA_SUCCESS);
        ASSERT_EQ(cuCtxCreate(&other, nullptr, 0, 0), CUDA_SUCCESS);
        input = frame();
        reject(input);
        EXPECT_EQ(cuCtxDestroy(other), CUDA_SUCCESS);
        ASSERT_EQ(cuCtxSetCurrent(original), CUDA_SUCCESS);
    }

    TEST_F(InspectGpu, RejectsManagedMemory) {
        void* managed = nullptr;
        ASSERT_EQ(cudaMallocManaged(&managed, 4096), cudaSuccess);
        auto input = frame();
        input.destination.address = reinterpret_cast<std::uintptr_t>(managed);
        reject(input);
        EXPECT_EQ(cudaFree(managed), cudaSuccess);
    }

    TEST_F(InspectGpu, DeviceMismatchWhenTwoDevicesAreAvailable) {
        int devices = 0;
        ASSERT_EQ(cudaGetDeviceCount(&devices), cudaSuccess);
        if (devices < 2) {
            GTEST_SKIP() << "device mismatch requires two physical CUDA devices";
        }
        ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
        void* other = nullptr;
        ASSERT_EQ(cudaMalloc(&other, 4096), cudaSuccess);
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        auto input = frame();
        input.destination.address = reinterpret_cast<std::uintptr_t>(other);
        reject(input);
        EXPECT_EQ(cudaSetDevice(1), cudaSuccess);
        EXPECT_EQ(cudaFree(other), cudaSuccess);
        EXPECT_EQ(cudaSetDevice(0), cudaSuccess);
    }

    TEST_F(InspectGpu, SameAllocationDisjointRowsAreSupported) {
        auto input = frame();
        input.source = {reinterpret_cast<std::uintptr_t>(source), {0, 0, 2, 2}, 128, FJ_COMPONENTS_RGBA, FJ_DEPTH_FLOAT32};
        input.destination = input.source;
        input.destination.address += 32;
        input.render_window = input.source.bounds;
        input.full_frame_extent = input.source.bounds;
        FjCudaContext context{};
        EXPECT_EQ(fj_cuda_inspect(owner, &input, &context, nullptr).category, FJ_STATUS_SUCCESS);
        input.destination.address -= sizeof(float);
        reject(input);
    }
#endif
} // namespace
