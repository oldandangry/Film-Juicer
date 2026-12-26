#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "halation_probe.h"

namespace {
    // Real pole and quadratic from the published cubic, solved at 90 decimal digits.
    struct Factors {
        double h;
        double g;
        double feedback;
    };

    Factors reference_factors(double sigma) {
        constexpr double r = 1.1668124662637434;
        constexpr double u = 2.2156676085814147;
        constexpr double v = 3.2036964894174847;
        const double q = 0.98711 * sigma - 0.96330;
        const double s = (q + u) * q + v;
        return {r / (q + r), v / s, q * q / s};
    }

} // namespace

ScatterHalationGaussianDescriptor JuicerTest::wide_filter(double sigma) {
    const auto factors = reference_factors(sigma);
    const double q = 0.98711 * sigma - 0.96330;
    constexpr double u = 2.2156676085814147;
    constexpr double v = 3.2036964894174847;
    const double loss = (q * u + v) / ((q + u) * q + v);
    ScatterHalationGaussianDescriptor filter;
    filter.kind = ScatterHalationGaussianKind::YvvReplicateWide;
    filter.yvv = {static_cast<float>(factors.h), static_cast<float>(factors.g), static_cast<float>(loss), 0.F};
    return filter;
}

namespace {
    using JuicerTest::wide_filter;

    enum class Split : std::uint8_t {
        None,
        Average,
        Outer,
        Inner
    };

    double multiply_add(double a, double b, double c, bool split) {
        if (split) {
            const volatile double product = a * b;
            return product + c;
        }
        return std::fma(a, b, c);
    }

    struct Sweep {
        double average = 0.0;
        double place = 0.0;
        double speed = 0.0;

        void advance(double sample, const std::array<float, 4>& words, Split split = Split::None) {
            average = multiply_add(words[0], sample - average, average, split == Split::Average);
            const double retained = multiply_add(-words[2], speed, speed, split == Split::Inner);
            speed = multiply_add(words[1], average - place, retained, split == Split::Outer);
            place += speed;
        }
    };

    TEST(WideHalation, UnroundedStateDistinguishesEachFusedOperation) {
        const auto filter = wide_filter(32.0);
        const auto witnesses = [&](Split split) {
            Sweep state{};
            std::array<double, 3> samples{};
            for (int i = 0; i <= 90; ++i) {
                state.advance(i == 0 ? 0.0 : 1.0, filter.yvv, split);
                if (i == 3) {
                    samples[0] = state.average;
                    samples[1] = state.speed;
                }
            }
            samples[2] = state.speed;
            return samples;
        };
        double* device = nullptr;
        ASSERT_EQ(cudaMalloc(&device, 3 * sizeof(double)), cudaSuccess);
        const std::unique_ptr<double, decltype(&cudaFree)> owner(device, cudaFree);
        ASSERT_EQ(JuicerTest::probe_wide_state(device, filter), cudaSuccess);
        std::array<double, 3> actual{};
        ASSERT_EQ(cudaMemcpy(actual.data(), device, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
        const auto fused = witnesses(Split::None);
        EXPECT_EQ(actual, fused);
        EXPECT_NE(witnesses(Split::Average)[0], fused[0]);
        EXPECT_NE(witnesses(Split::Outer)[1], fused[1]);
        EXPECT_NE(witnesses(Split::Inner)[2], fused[2]);
    }

    struct Raster {
        int width;
        int height;
        double sigma;
    };

    // Reference sweeps start at the stored terminal. The quality calculation keeps
    // double stores and full feedback, independently of the exact float-store check.
    void check_raster(Raster raster, const std::vector<float>& input) {
        const auto [width, height, sigma] = raster;
        const auto filter = wide_filter(sigma);
        const auto reference = reference_factors(sigma);
        auto exact = input;
        std::vector<double> quality(input.begin(), input.end());
        struct Line {
            int start;
            int stride;
            int count;
        };
        const auto sweep = [&](Line line) {
            const auto [start, stride, count] = line;
            Sweep state{exact[start], exact[start]};
            double average = quality[start];
            double place = average;
            double speed = 0.0;
            for (int j = 0; j < count; ++j) {
                const int i = start + j * stride;
                state.advance(exact[i], filter.yvv);
                exact[i] = static_cast<float>(state.place);
                average += reference.h * (quality[i] - average);
                speed = reference.feedback * speed + reference.g * (average - place);
                place += speed;
                quality[i] = place;
                if (!std::isfinite(exact[i]) || !std::isfinite(place) || !std::isfinite(state.speed) ||
                    !std::isfinite(state.average) || !std::isfinite(average) || !std::isfinite(speed)) {
                    FAIL() << "nonfinite sweep at " << i;
                }
            }
        };
        for (int y = 0; y < height; ++y) {
            sweep({y * width, 1, width});
            sweep({y * width + width - 1, -1, width});
        }
        for (int x = 0; x < width; ++x) {
            sweep({(height - 1) * width + x, -width, height});
            sweep({x, width, height});
        }
        const auto area = input.size();
        const auto bytes = area * sizeof(float);
        float* memory = nullptr;
        ASSERT_EQ(cudaMalloc(&memory, 5 * bytes), cudaSuccess);
        const std::unique_ptr<float, decltype(&cudaFree)> owner(memory, cudaFree);
        JuicerCuda::ScatterHalationPreparedView view{};
        view.fullFrameWidth = width;
        view.fullFrameHeight = height;
        view.currentCarrier = {memory, memory + area, memory + 2 * area, static_cast<std::size_t>(width)};
        view.filterTemp = memory + 3 * area;
        view.weightedAccumulation = memory + 4 * area;
        ASSERT_EQ(cudaMemset(memory, 0, 5 * bytes), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(memory, input.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(JuicerTest::probe_halation_blur(view, filter), cudaSuccess);
        std::vector<float> actual(area);
        ASSERT_EQ(cudaMemcpy(actual.data(), view.weightedAccumulation, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        double error = 0.0;
        std::size_t worst = 0;
        for (std::size_t i = 0; i < area; ++i) {
            ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[i]), std::bit_cast<std::uint32_t>(exact[i])) << i;
            const double difference = std::abs(actual[i] - quality[i]);
            if (difference > error) {
                error = difference;
                worst = i;
            }
        }
        const auto [low, high] = std::ranges::minmax(quality);
        const double peak = std::max(std::abs(low), std::abs(high));
        const double bound = peak * 1.0e-6;
        EXPECT_LE(error, bound);
        const auto [minimum, maximum] = std::ranges::minmax(actual);
        EXPECT_GE(minimum, low - bound);
        EXPECT_LE(maximum, high + bound);
        std::printf("Wide %dx%d sigma %.17g worst %zu device %.9g reference %.17g peak %.17g ppm %.9g\n",
                    width,
                    height,
                    sigma,
                    worst,
                    actual[worst],
                    quality[worst],
                    peak,
                    peak == 0.0 ? 0.0 : error * 1.0e6 / peak);

        ScatterHalationFrameDescriptor schedule{};
        schedule.recipeHash = 1;
        schedule.scatterAmount = 1.F;
        schedule.channels[0].core = filter;
        view.descriptor = &schedule;
        ASSERT_EQ(JuicerCuda::launch_scatter_halation(view, nullptr).status, cudaSuccess);
        ASSERT_EQ(cudaMemcpy(actual.data(), memory, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        for (std::size_t i = 0; i < area; ++i) {
            ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[i]), std::bit_cast<std::uint32_t>(exact[i])) << i;
        }
    }

    TEST(WideHalation, BothAxesAndScatterMatchExactAndUnroundedReferences) {
        for (const auto raster : {Raster{257, 33, 32.0}, Raster{16, 8, 1200.0}, Raster{16384, 1, 4200.0}, Raster{7, 24113, 678.680271129858}, Raster{8, 33696, 547.5599906331469}}) {
            const auto [width, height, sigma] = raster;
            const int length = std::max(width, height);
            SCOPED_TRACE(sigma);
            std::vector<float> pixels(static_cast<std::size_t>(width) * height);
            for (int pattern = 0; pattern < 10; ++pattern) {
                SCOPED_TRACE(pattern);
                for (int i = 0; i < width * height; ++i) {
                    const int j = width > height ? i % width : height - 1 - i / width;
                    const float ramp = static_cast<float>(j) / static_cast<float>(length - 1);
                    const float noise = static_cast<float>((static_cast<unsigned>(i) * 1664525U + 1013904223U) >> 8) / 16777216.F;
                    const bool window = j > length / 4 && j < length / 2;
                    const std::array signals{0.F, 1.F, j == 0 ? 0.F : 1.F, j == 0 ? 1.F : 1.0002F, j == length / 2 ? 1.F : 0.F, 1.F + 0.005F * ramp, noise, window ? 100000.F : 1.F, j == 1 ? 100000.F : 1.F, j < length / 2 ? 0.F : 1.F};
                    pixels[i] = signals[pattern];
                }
                ASSERT_NO_FATAL_FAILURE(check_raster(raster, pixels));
            }
        }
    }
} // namespace
