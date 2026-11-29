#include "failure_points.h"

#include <algorithm>

bool JuicerTest::failure_point(FailurePoint point, JuicerCuda::Failure* failure) {
    return failureHook && failureHook(point, failure);
}

void JuicerTest::destroy_entry(FjCuda* owner) noexcept {
    ++destroyEntries;
    destroyedOwner = owner;
}

void JuicerTest::terminal_precheck() noexcept {
    ++terminalPrechecks;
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
