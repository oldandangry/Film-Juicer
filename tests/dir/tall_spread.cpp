#include "tall_spread.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <gtest/gtest.h>

namespace {
    // At most three simultaneous tails for each of the three receivers.
    thread_local std::array<std::vector<float>, 9> originals;
    constinit thread_local unsigned checked = 0;

    template <typename T>
    cudaError_t read(std::vector<T>& values, const T* data, std::size_t count, cudaStream_t stream) {
        values.resize(count);
        const auto status = cudaMemcpyAsync(values.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost, stream);
        return status == cudaSuccess ? cudaStreamSynchronize(stream) : status;
    }

    // Appendix D, whole lines in photographic order. No band calculation,
    // device indexing, or shared state with the production recurrence.
    void reference_line(const JuicerCuda::DirPart& part, const double* starts, std::vector<float>& values) {
        const double first = values.front();
        std::array<double, 3> state{};
        for (const float sample : values) {
            for (double& component : state) {
                component = std::fma(*starts++, sample - first, component);
            }
        }
        auto& [average, speed, place] = state;
        average += first;
        place += first;
        const auto pass = [&](float& sample) {
            average = std::fma(part.step[0], sample - average, average);
            speed = std::fma(part.step[1], average - place, std::fma(-part.step[2], speed, speed));
            place += speed;
            sample = static_cast<float>(place);
        };
        std::for_each(values.begin(), values.end(), pass);
        const auto turn = [&](std::size_t row) {
            const auto* weights = part.turn + 3 * row;
            return (average - first) * weights[0] + speed * weights[1] + (place - first) * weights[2];
        };
        state = {first + turn(0), turn(1), first + turn(2)};
        std::for_each(values.rbegin(), values.rend(), pass);
    }

    std::uint32_t ordered(float sample) {
        const auto bits = std::bit_cast<std::uint32_t>(sample);
        return bits >> 31 ? ~bits : bits | 0x80000000U;
    }

    // The full check uses the independently verified output of each sweep.
    // Keep this calculation in top-first order and expand rows before columns.
    constexpr std::size_t kWidth = 8;
    constexpr int kHeight = 131080;
    constexpr std::size_t kHalf = kWidth / 2;
    constexpr int kRows = kHeight / 2;

    struct TallMix {
        std::vector<float> reduced;
        std::vector<float> arrival;
        unsigned tails = 0;
        unsigned mask = 0;
    };

    thread_local TallMix mix;

    void reduce_source(const std::vector<float>& original) {
        mix.tails = 0;
        mix.arrival.clear();
        mix.reduced.resize(kHalf * kRows);
        for (int y = 0; y < kRows; ++y) {
            for (std::size_t x = 0; x < kHalf; ++x) {
                const auto* top = original.data() + (kHeight - 1 - 2 * y) * kWidth + 2 * x;
                const auto* bottom = top - kWidth;
                const float delta = (top[1] - top[0]) + (bottom[0] - top[0]) + (bottom[1] - top[0]);
                mix.reduced[y * kHalf + x] = top[0] + 0.25F * delta;
            }
        }
    }

    void add_tail(const std::vector<float>& filtered, float weight) {
        const auto quarter = [](float center, float other) {
            return center + 0.25F * (other - center);
        };
        std::vector<float> rows(kWidth * kRows);
        for (int y = 0; y < kRows; ++y) {
            const auto* row = filtered.data() + (kRows - y - 1) * kHalf;
            for (std::size_t x = 0; x < kHalf; ++x) {
                rows[y * kWidth + 2 * x] = quarter(row[x], row[x ? x - 1 : 0]);
                rows[y * kWidth + 2 * x + 1] = quarter(row[x], row[std::min(kHalf - 1, x + 1)]);
            }
        }
        for (int y = 0; y < kHeight; ++y) {
            const auto other = std::clamp(y / 2 + (y % 2 == 0 ? -1 : 1), 0, kRows - 1);
            for (std::size_t x = 0; x < kWidth; ++x) {
                const auto value = quarter(rows[y / 2 * kWidth + x], rows[other * kWidth + x]);
                auto& previous = mix.arrival[y * kWidth + x];
                previous += weight * (value - previous);
            }
        }
        ++mix.tails;
    }

    bool matches(const std::vector<float>& expected, const std::vector<float>& device, int width) {
        if (expected.size() != device.size() || expected.empty()) {
            return false;
        }
        const int height = static_cast<int>(expected.size()) / width;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const float value = expected[y * width + x];
                const float actual = device[(height - 1 - y) * width + x];
                if (!std::isfinite(value) || ordered(value) != ordered(actual)) {
                    ADD_FAILURE() << "DIR " << width << "x" << height << " x=" << x << " y=" << y
                                  << " actual " << ordered(actual) << " expected " << ordered(value);
                    return false;
                }
            }
        }
        return true;
    }
} // namespace

namespace JuicerTest {
    void reset_dir_lines() {
        checked = 0;
        for (auto& original : originals) {
            original.clear();
        }
        mix = {};
    }

    unsigned checked_dir_lines() {
        return checked;
    }

    unsigned checked_dir_receivers() {
        return mix.mask;
    }

    cudaError_t compare_dir_arrival(const JuicerCuda::DirSpread& spread, int receiver, const float* device) {
        if (spread.width != kWidth || spread.height != kHeight || spread.bandSamples != JuicerCuda::kDirBandSamples) {
            return cudaSuccess;
        }
        std::vector<float> actual;
        if (auto status = read(actual, device, kWidth * kHeight, spread.stream); status != cudaSuccess) {
            return status;
        }
        if (mix.tails != 3 || !matches(mix.arrival, actual, kWidth)) {
            return cudaErrorInvalidValue;
        }
        mix.mask |= 1U << receiver;
        std::printf("DIR independent receiver=%d reduction=%zu tails=%u arrival=%zu\n", receiver, mix.reduced.size(), mix.tails, actual.size());
        return cudaSuccess;
    }

    cudaError_t capture_dir_lines(int lane, int width, int height, const float* source, cudaStream_t stream) {
        return read(originals[lane], source, static_cast<std::size_t>(width) * height, stream);
    }

    cudaError_t compare_dir_lines(int lane, bool columns, int width, int height, const JuicerCuda::DirPart& part, const float* result, cudaStream_t stream) {
        const auto& original = originals[lane];
        const bool core = width == kWidth && height == kHeight;
        const bool reduced = width == kHalf && height == kRows;
        if (!columns && core) {
            reduce_source(original);
        }
        if (!columns && reduced && !matches(mix.reduced, original, kHalf)) {
            return cudaErrorInvalidValue;
        }
        const int length = columns ? height : width;
        const int lines = columns ? width : height;
        const auto* start = part.starts + (columns ? 3ULL * width : 0);
        std::vector<double> weights;
        std::vector<float> actual;
        if (auto status = read(weights, start, 3ULL * length, stream); status != cudaSuccess) {
            return status;
        }
        if (auto status = read(actual, result, original.size(), stream); status != cudaSuccess) {
            return status;
        }
        const bool full = std::max(width, height) <= 131080;
        std::vector<float> row(static_cast<std::size_t>(length));
        std::size_t words = 0;
        unsigned excursion = 0;
        // Longer grids cover one entire long line and transverse lines
        // bracketing every seam of both partitions, including each end.
        for (int line = 0; line < lines; ++line) {
            const auto seam = [&](int band) {
                return line % band == 0 || (line + 1) % band == 0;
            };
            if (!full && (length > 8 ? line != 0 : (line + 1 != lines && !seam(32768) && !seam(32749)))) {
                continue;
            }
            const auto address = [&](int i) {
                const int y = columns ? i : line;
                const int x = columns ? line : i;
                return static_cast<std::size_t>(height - 1 - y) * width + x;
            };
            for (int i = 0; i < length; ++i) {
                row[i] = original[address(i)];
            }
            const auto [low, high] = std::minmax_element(row.begin(), row.end());
            const float lo = *low, hi = *high;
            reference_line(part, weights.data(), row);
            for (int i = 0; i < length; ++i) {
                const float expected = row[i];
                const float observed = actual[address(i)];
                if (!std::isfinite(expected) || ordered(observed) != ordered(expected)) {
                    ADD_FAILURE() << "DIR line " << line << " sample " << i << " columns " << columns
                                  << " actual " << ordered(observed) << " expected " << ordered(expected);
                    return cudaErrorInvalidValue;
                }
                if (observed > hi) {
                    excursion = std::max(excursion, ordered(observed) - ordered(hi));
                } else if (observed < lo) {
                    excursion = std::max(excursion, ordered(lo) - ordered(observed));
                }
                ++words;
            }
            ++checked;
        }
        // Every word of actual above has just matched the whole-line
        // reference, including its rounding before the next operation.
        if (columns && core) {
            mix.arrival.resize(actual.size());
            for (int y = 0; y < kHeight; ++y) {
                std::copy_n(actual.data() + (kHeight - 1 - y) * kWidth, kWidth, mix.arrival.data() + y * kWidth);
            }
        }
        if (columns && reduced) {
            if (mix.arrival.size() != kHeight * kWidth) {
                return cudaErrorInvalidValue;
            }
            add_tail(actual, part.factor);
        }
        std::printf("DIR reference %dx%d columns=%d words=%zu full=%d excursion_steps=%u\n", width, height, columns, words, full, excursion);
        return cudaSuccess;
    }
} // namespace JuicerTest
