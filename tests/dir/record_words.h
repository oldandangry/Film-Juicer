#pragma once

#include <bit>
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <nlohmann/json.hpp>

namespace JuicerTest {
    template <typename T>
    std::vector<T> decode(const nlohmann::json& words) {
        using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        constexpr std::size_t digits = sizeof(T) * 2;
        std::string packed;
        if (words.is_array()) {
            for (const auto& word : words) {
                packed += word.get<std::string>();
            }
        } else {
            packed = words.get<std::string>();
        }
        if (packed.empty() || packed.size() % digits) {
            throw std::runtime_error("partial DIR table");
        }
        std::vector<T> result;
        for (std::size_t i = 0; i < packed.size(); i += digits) {
            Bits bits{};
            const auto* start = packed.data() + i;
            const auto parsed = std::from_chars(start, start + digits, bits, 16);
            if (parsed.ec != std::errc{} || parsed.ptr != start + digits) {
                throw std::runtime_error("invalid DIR table word");
            }
            result.push_back(std::bit_cast<T>(bits));
        }
        return result;
    }
} // namespace JuicerTest
