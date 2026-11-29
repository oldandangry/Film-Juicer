#pragma once

#include <array>
#include <functional>

#include "Cuda/JuicerCudaFailure.h"

namespace JuicerTest {
    struct TerminalPrecheckFailure {
        FjStatus status;
        std::string_view diagnostic;
    };

    inline thread_local std::function<bool(FailurePoint, JuicerCuda::Failure*)> failureHook;
    inline thread_local std::optional<TerminalPrecheckFailure> precheckFailure;
    inline thread_local unsigned destroyEntries = 0;
    inline thread_local unsigned terminalPrechecks = 0;
    inline thread_local FjCuda* precheckedOwner = nullptr;
    inline thread_local FjCuda* destroyedOwner = nullptr;
    inline thread_local bool firstDestroyObserved = false;
    inline thread_local FjStatus firstDestroyStatus{};
    inline thread_local std::array<char, 128> firstDestroyDiagnostic{};
    inline thread_local std::size_t firstDestroyDiagnosticLength = 0;
} // namespace JuicerTest
