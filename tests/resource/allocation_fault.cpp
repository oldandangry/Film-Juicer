#include "allocation_fault.h"
#include <cstdlib>
#include <new>
#include <optional>
#include <utility>

namespace {
    thread_local std::optional<std::size_t> allocationsBeforeFault;
    thread_local bool faultDelivered = false;
    thread_local std::size_t failuresRemaining = 0;
    thread_local std::size_t failureCount = 0;
} // namespace

namespace JuicerTest {
    void fail_allocations(std::size_t count) noexcept {
        failuresRemaining = count;
        failureCount = 0;
    }

    std::size_t allocation_fault_count() noexcept {
        failuresRemaining = 0;
        return std::exchange(failureCount, 0);
    }
    void fail_allocation_after(std::size_t successfulAllocations) noexcept {
        allocationsBeforeFault = successfulAllocations;
        faultDelivered = false;
    }

    bool take_allocation_fault() noexcept {
        allocationsBeforeFault.reset();
        return std::exchange(faultDelivered, false);
    }
} // namespace JuicerTest

void* operator new(std::size_t size) {
    if (failuresRemaining != 0) {
        --failuresRemaining;
        ++failureCount;
        throw std::bad_alloc{};
    }
    if (allocationsBeforeFault && (*allocationsBeforeFault)-- == 0) {
        allocationsBeforeFault.reset();
        faultDelivered = true;
        throw std::bad_alloc{};
    }
    if (void* pointer = std::malloc(size == 0 ? 1 : size)) {
        return pointer;
    }
    throw std::bad_alloc{};
}

void operator delete(void* block) noexcept {
    std::free(block);
}

void operator delete(void* block, std::size_t) noexcept {
    ::operator delete(block);
}
