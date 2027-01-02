#include "failure_points.h"

#include <algorithm>
#include <utility>

bool JuicerTest::failure_point(FailurePoint point, JuicerCuda::Failure* failure) {
    return failureHook && failureHook(point, failure);
}

void JuicerTest::destroy_entry(FjCuda* owner) noexcept {
    ++destroyEntries;
    destroyedOwner = owner;
}

void JuicerTest::terminal_precheck(FjCuda* owner) noexcept {
    ++terminalPrechecks;
    precheckedOwner = owner;
}

std::optional<FjStatus> JuicerTest::terminal_precheck_failure(FjErrorBuffer* error) noexcept {
    const auto failure = std::exchange(precheckFailure, std::nullopt);
    if (!failure) {
        return std::nullopt;
    }
    return JuicerCuda::write_status(failure->status, failure->diagnostic, error);
}

void JuicerTest::destroy_result(FjStatus result, const FjErrorBuffer* error) noexcept {
    if (destroyEntries == 1) {
        firstDestroyObserved = true;
        FjErrorBuffer captured{firstDestroyDiagnostic.data(), firstDestroyDiagnostic.size(), 0};
        const std::string_view diagnostic = error && error->data
                                                ? std::string_view{error->data, std::min(error->length, error->capacity)}
                                                : std::string_view{};
        firstDestroyStatus = JuicerCuda::write_status(result, diagnostic, &captured);
        firstDestroyDiagnosticLength = captured.length;
    }
}
