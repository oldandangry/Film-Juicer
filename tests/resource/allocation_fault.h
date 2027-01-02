#pragma once

#include <cstddef>

namespace JuicerTest {
    void fail_allocation_after(std::size_t successfulAllocations) noexcept;
    void fail_allocations(std::size_t count) noexcept;
    std::size_t allocation_fault_count() noexcept;
    bool take_allocation_fault() noexcept;
} // namespace JuicerTest
