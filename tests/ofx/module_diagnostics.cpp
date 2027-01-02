#include "Logging.h"
#include "module_diagnostics.h"

#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "ffi/failure_points.h"
#include "Cuda/JuicerCudaExecutor.h"
#include "juicer_cuda_api.h"
#include "module_host.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#if JUICER_DIAGNOSTICS_COMPILED
#include <latch>
#include <thread>
#endif

namespace {
    using JuicerTest::FailurePoint;
    using ofx_test::Host;
    using ofx_test::messages;

    void require(bool condition, const char* detail) {
        if (!condition) {
            throw std::runtime_error(detail);
        }
    }

    OfxStatus action(OfxPlugin* plugin, const char* name, const void* handle = nullptr) {
        return plugin->mainEntry(name, handle, nullptr, nullptr);
    }

    struct ExpectedMessage {
        std::string_view id;
        std::string_view text;
    };

    void expect_message(ExpectedMessage expected) {
        require(!messages.callbackError && !messages.reentry && messages.calls.size() == 1, "expected one message and successful callback assertions");
        const auto& message = messages.calls.front();
        require(!message.handle && message.type == kOfxMessageLog && message.id == expected.id && message.format == "%s", "lifecycle message metadata");
        require(message.terminated && message.text == expected.text, "bounded lifecycle message text");
        messages.calls.clear();
    }

    void expect_reserved(OfxPlugin* plugin, Host& host, Host* replacement) {
        const auto calls = host.calls.size();
        const auto checks = JuicerTest::terminalPrechecks;
        const auto destroys = JuicerTest::destroyEntries;
        const auto reenter = [&] {
            require(action(plugin, kOfxActionLoad) == kOfxStatFailed, "message callback reentered load");
            require(action(plugin, kOfxActionUnload) == kOfxStatErrFatal, "message callback reentered unload");
            require(action(plugin, kOfxActionDescribe, host.effect_handle()) == kOfxStatFailed, "message callback admitted describe");
        };
        reenter();
        if (replacement) {
            plugin->setHost(replacement->binding());
            reenter();
            require(replacement->calls.empty(), "replacement host acquired suites during message");
        }
        require(host.calls.size() == calls && JuicerTest::terminalPrechecks == checks && JuicerTest::destroyEntries == destroys, "message callback started a second lifecycle");
    }

    void expect_owner_conflict() {
        FjCuda* unexpected = nullptr;
        // Creation acquires the registration mutex even on conflict.
        require(fj_cuda_create(&unexpected, nullptr).category == FJ_STATUS_PREPARATION_FAILURE && !unexpected, "native owner registration changed or gate is active");
    }

    void expect_accepting_owner(FjCuda* owner) {
        expect_owner_conflict();
        // Retirement enters the native call gate and mutex without using CUDA.
        require(owner && fj_cuda_retire_instance(owner, 1, nullptr).category == FJ_STATUS_SUCCESS, "native owner lost admission");
    }

    void invalidated_load(OfxPlugin* plugin, Host& host) {
        Host replacement;
        plugin->setHost(host.binding());
        const auto destroys = JuicerTest::destroyEntries;
        host.reentry = [&] {
            plugin->setHost(replacement.binding());
        };
        require(action(plugin, kOfxActionLoad) == kOfxStatFailed && replacement.calls.empty(),
                "suite reentry did not invalidate the original Load");
        require(JuicerTest::destroyEntries == destroys + 1 && JuicerTest::destroyedOwner &&
                    fj_cuda_check_terminal(JuicerTest::destroyedOwner, nullptr).category == FJ_STATUS_PREPARATION_FAILURE,
                "invalidated Load did not consume the unpublished native candidate");
#if defined(_WIN32)
        require(!GetModuleHandleW(L"cufft64_12.dll"), "invalidated Load retained cuFFT");
#endif
        host.reset_trace();
        require(action(plugin, kOfxActionLoad) == kOfxStatOK && host.calls.size() == 4 && replacement.calls.empty(),
                "retry after rollback did not use the original host");
        require(action(plugin, kOfxActionUnload) == kOfxStatOK, "close retried Load");
        host.reset_trace();
    }

    void load_failure(OfxPlugin* plugin, Host& host) {
        Host replacement;
        FjCuda* external = nullptr;
        require(fj_cuda_create(&external, nullptr).category == FJ_STATUS_SUCCESS && external, "pre-own native runtime");
        plugin->setHost(host.binding());
        const auto destroys = JuicerTest::destroyEntries;
        messages.reentry = [&] {
            require(host.calls.size() == 4, "load failed before acquiring suites");
            expect_reserved(plugin, host, &replacement);
            expect_accepting_owner(external);
        };
        require(action(plugin, kOfxActionLoad) == kOfxStatFailed, "load primary status");
        expect_message({.id = "FilmJuicerLoad", .text = "CUDA runtime already has an owner"});
        require(action(plugin, kOfxActionDescribe, host.effect_handle()) == kOfxStatFailed, "failed load left a runtime admitted");
        require(JuicerTest::destroyEntries == destroys, "load failure consumed the pre-owned runtime");
        expect_accepting_owner(external);
        require(fj_cuda_destroy(external, nullptr).category == FJ_STATUS_SUCCESS, "close pre-owned runtime");
        host.reset_trace();
        require(action(plugin, kOfxActionLoad) == kOfxStatOK && host.calls.size() == 4 && replacement.calls.empty(), "load rollback lost original binding");
        std::puts("Post-suite load failure logged once, kept the external owner and retried the original binding");
    }

    void preflight_failure(OfxPlugin* plugin, Host& host) {
        Host replacement;
        const auto message = "CUDA terminal precheck failed at 100% " + std::string(1100, 'x');
        const auto destroys = JuicerTest::destroyEntries;
        FjCuda* owner = nullptr;
        const auto logger = std::exchange(host.message.message, nullptr);
#if defined(_WIN32)
        auto* const cufft = GetModuleHandleW(L"cufft64_12.dll");
        require(cufft != nullptr, "loaded owner has no cuFFT image");
#endif
        for (Host* invalidation : {static_cast<Host*>(nullptr), &replacement}) {
            JuicerTest::precheckFailure = JuicerTest::TerminalPrecheckFailure{{FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, message};
            messages.reentry = [&] {
                auto* const checked = JuicerTest::precheckedOwner;
                require(checked && (!owner || owner == checked), "preflight used a different owner");
                owner = checked;
                expect_reserved(plugin, host, invalidation);
                expect_accepting_owner(owner);
            };
            require(action(plugin, kOfxActionUnload) == kOfxStatErrFatal, "preflight primary status");
            require(!JuicerTest::precheckFailure, "preflight did not take the injected failure");
            expect_message({.id = "FilmJuicerClosePreflight", .text = std::string_view(message).substr(0, 1023)});
            require(JuicerTest::destroyEntries == destroys, "preflight consumed its runtime");
            expect_accepting_owner(owner);
#if defined(_WIN32)
            require(GetModuleHandleW(L"cufft64_12.dll") == cufft, "rejected preflight changed cuFFT identity");
#endif
            const auto expected = invalidation ? kOfxStatFailed : kOfxStatOK;
            require(action(plugin, kOfxActionDescribe, host.effect_handle()) == expected, "preflight restored the wrong admission state");
        }
        host.message.message = logger;
        require(action(plugin, kOfxActionUnload) == kOfxStatOK && JuicerTest::destroyEntries == destroys + 1 && JuicerTest::destroyedOwner == owner, "preflight retry did not consume the same owner once");
        require(fj_cuda_check_terminal(owner, nullptr).category == FJ_STATUS_PREPARATION_FAILURE, "successful retry left the native owner registered");
#if defined(_WIN32)
        require(!GetModuleHandleW(L"cufft64_12.dll"), "successful terminal retry retained cuFFT");
#endif
        require(messages.calls.empty(), "healthy retry logged");
        std::puts("Nonconsuming close failures logged 1023 terminated bytes, restored Loaded and InvalidLoaded, and retried the identical owner");
    }

    void consuming_failure(OfxPlugin* plugin, Host& host) {
        Host replacement;
        constexpr std::string_view text = "CUDA shutdown failed at 100%";
        host.reset_trace();
        require(action(plugin, kOfxActionLoad) == kOfxStatOK && host.calls.size() == 4, "load for consuming failure");
#if defined(_WIN32)
        auto* const cufft = GetModuleHandleW(L"cufft64_12.dll");
        require(cufft != nullptr, "loaded owner has no cuFFT image");
#endif
        JuicerTest::failureHook = [&](FailurePoint point, JuicerCuda::Failure*) {
            if (point == FailurePoint::Shutdown) {
                throw JuicerCuda::ExecutionFailure{{{FJ_STATUS_CUDA_FAILURE, FJ_API_CUDA_RUNTIME, 1}, std::string(text)}};
            }
            return false;
        };
        const auto destroys = JuicerTest::destroyEntries;
        messages.reentry = [&] {
            require(JuicerTest::destroyEntries == destroys + 1 && JuicerTest::destroyedOwner == JuicerTest::precheckedOwner, "consuming failure did not run exactly once");
            expect_reserved(plugin, host, &replacement);
            expect_owner_conflict();
            auto* const owner = JuicerTest::destroyedOwner;
            const auto terminal = fj_cuda_shutdown(owner, nullptr);
            require(terminal.category == FJ_STATUS_CUDA_FAILURE && terminal.api == FJ_API_CUDA_RUNTIME && terminal.native_code == 1, "native terminal disposition or registration gate");
            std::array<char, 64> reason{};
            FjErrorBuffer error{reason.data(), reason.size(), 0};
            const auto retired = fj_cuda_retire_instance(owner, 1, &error);
            require(retired.category == FJ_STATUS_PREPARATION_FAILURE && std::string_view(reason.data(), error.length) == "CUDA owner admission is closed", "retained owner call gate");
        };
        require(action(plugin, kOfxActionUnload) == kOfxStatErrFatal, "consuming close primary status");
        JuicerTest::failureHook = {};
        expect_message({.id = "FilmJuicerClose", .text = text});
        require(action(plugin, kOfxActionDescribe, host.effect_handle()) == kOfxStatFailed, "consumed runtime still admitted");
        host.reset_trace();
        require(action(plugin, kOfxActionLoad) == kOfxStatFailed && host.calls.size() == 4 && replacement.calls.empty(), "consuming failure did not restore the original binding or retained owner");
        expect_message({.id = "FilmJuicerLoad", .text = "CUDA runtime already has an owner"});
        require(action(plugin, kOfxActionUnload) == kOfxStatOK && JuicerTest::destroyEntries == destroys + 1 && messages.calls.empty(), "consumed Rust owner was retried or logged from Drop");
        expect_owner_conflict();
#if defined(_WIN32)
        require(GetModuleHandleW(L"cufft64_12.dll") == cufft, "uncertain destroy released the cuFFT image");
#endif
        std::puts("Consuming close failure logged once, dropped the Rust owner once and left the native failure registered for the next load");
    }

#if JUICER_DIAGNOSTICS_COMPILED
    struct LogPublication {
        std::latch readerReady{1};
        std::latch levelPublished{1};
        std::latch readerDone{1};
        bool pathReady = false;
    };
    LogPublication* publication = nullptr;
#endif
} // namespace

void ofx_test::lifecycle_diagnostics(OfxPlugin* plugin) {
    Host host;
    invalidated_load(plugin, host);
    load_failure(plugin, host);
    preflight_failure(plugin, host);
    consuming_failure(plugin, host);
    // Retained native metadata belongs to the process. This is the final case.
}

#if JUICER_DIAGNOSTICS_COMPILED
namespace JuicerLogging::TestSupport {
    void before_path_initialization() {
        if (publication) {
            publication->readerReady.wait();
        }
    }

    void level_published(bool pathReady) {
        if (publication) {
            publication->pathReady = pathReady;
            publication->levelPublished.count_down();
            // Hold call_once open while the second reader takes the fast path.
            publication->readerDone.wait();
        }
    }
} // namespace JuicerLogging::TestSupport

void ofx_test::debug_log_publication() {
    LogPublication witness;
    publication = &witness;
    {
        const std::jthread initializer([] {
            JuicerLogging::write("MODULE", "publication initializer", true);
        });
        const std::jthread reader([&] {
            witness.readerReady.count_down();
            witness.levelPublished.wait();
            // Skip the log access in an early-publication control.
            if (witness.pathReady) {
                JuicerLogging::write("MODULE", "publication reader", true);
            }
            witness.readerDone.count_down();
        });
    }
    publication = nullptr;
    require(witness.pathReady, "diagnostics level published before configured path initialization");
}

void ofx_test::debug_log_rotation() {
    JuicerLogging::write("MODULE", "rotation first", true);
    JuicerLogging::write("MODULE", "rotation second", true);
}
#endif
