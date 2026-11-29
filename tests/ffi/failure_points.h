#pragma once

#include <array>
#include <functional>

#include "Cuda/JuicerCudaFailure.h"

namespace JuicerTest {
    inline thread_local std::function<bool(FailurePoint, JuicerCuda::Failure*)> failureHook;
    inline thread_local unsigned destroyEntries = 0;
    inline thread_local unsigned terminalPrechecks = 0;
    inline thread_local FjCuda* destroyedOwner = nullptr;
    inline thread_local bool firstDestroyObserved = false;
    inline thread_local FjStatus firstDestroyStatus{};
    inline thread_local std::array<char, 128> firstDestroyDiagnostic{};
    inline thread_local std::size_t firstDestroyDiagnosticLength = 0;
} // namespace JuicerTest
