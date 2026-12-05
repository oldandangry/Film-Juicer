#pragma once

#include <cstdint>

namespace JuicerTest {

    enum class YvvLayout : std::uint8_t {
        ThreeTemp,
        TwoTempPair,
        Sequential,
        Streamed
    };

    void observe_yvv_layout(YvvLayout layout) noexcept;

} // namespace JuicerTest
