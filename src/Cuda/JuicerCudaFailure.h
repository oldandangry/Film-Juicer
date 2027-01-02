#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "juicer_cuda_api.h"

#if defined(JUICER_FAILURE_TEST_SEAMS)
namespace JuicerCuda {
    struct Failure;
}
namespace JuicerTest {
    enum class FailurePoint : std::uint8_t {
        ShutdownAdmission,
        DestroyAdmission,
        Shutdown,
        ClosedShutdownResult,
        ContextRetirement,
        InspectionRetirement,
        GrainCreate,
        LedgerLossRelease,
        LedgerRollback,
        CufftIdentityLookup,
        CufftIdentityCompare,
        CufftPublish
    };
    bool failure_point(FailurePoint point, JuicerCuda::Failure* failure = nullptr);
    void destroy_entry(FjCuda* owner) noexcept;
    void destroy_result(FjStatus result, const FjErrorBuffer* error) noexcept;
    void terminal_precheck(FjCuda* owner) noexcept;
    std::optional<FjStatus> terminal_precheck_failure(FjErrorBuffer* error) noexcept;
} // namespace JuicerTest
#endif

namespace JuicerCuda {

    // Native preparation/execution failures use the ABI vocabulary at their origin.
    // A diagnostic-only helper has no external API code.
    struct Failure {
        FjStatus status{FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        std::string diagnostic;
        // Cleanup can prove context loss without replacing the operation's status.
        std::optional<FjStatus> cleanupContextLoss = std::nullopt;
        // A Runtime query reported an error distinct from the allocation refusal.
        bool distinctAllocationRuntimeError = false;
    };

    FjStatus runtime_failure_status(std::int32_t code) noexcept;
    FjStatus driver_failure_status(std::int32_t code) noexcept;
    FjStatus cufft_failure_status(std::int32_t code) noexcept;
    bool allocation_capacity_exhausted(const Failure& failure) noexcept;
    bool context_loss(const Failure& failure) noexcept;
    std::optional<FjStatus> context_loss_status(const Failure& failure) noexcept;
    void record_cleanup_context_loss(Failure& failure, FjStatus cleanupStatus) noexcept;
    // The destination starts at success and retains the first failure's origin.
    void retain_first_failure(Failure& first, Failure&& next) noexcept;
    // Diagnostic storage cannot replace an already selected failure origin.
    void set_failure(Failure& failure, FjStatus status, std::string_view diagnostic) noexcept;
    FjStatus write_status(FjStatus status, std::string_view diagnostic, FjErrorBuffer* error) noexcept;

} // namespace JuicerCuda
