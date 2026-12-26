#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string_view>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "../resource/observed_operations.h"
#include "halation_probe.h"
#include "../ofx/tall_frame_pixels.h"

namespace {
    struct Sweep {
        std::string_view kernel;
        int begin;
        int end;
        bool reverse;
        std::array<double, 3> state{};
    };

    thread_local std::vector<Sweep> sweeps;
    thread_local unsigned refuse = 0;
    thread_local bool capture = false;
    thread_local cudaEvent_t start = nullptr;
    thread_local cudaEvent_t finish = nullptr;

    using Kind = ScatterHalationGaussianKind;
} // namespace

namespace JuicerTest {
    void observe_sweep(const void* kernel, dim3& grid, unsigned threads, int begin, int end, bool reverse, cudaStream_t stream) {
        const char* name = nullptr;
        ASSERT_EQ(cudaFuncGetName(&name, kernel), cudaSuccess);
        sweeps.push_back({name, begin, end, reverse});
        if (refuse == sweeps.size()) {
            grid.x = 0;
        }
        if (start) {
            std::printf("%s grid=%u threads=%u [%d,%d) reverse=%d ", name, grid.x, threads, begin, end, reverse);
            ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
        }
    }

    void after_sweep(const void* carry, cudaStream_t stream) {
        if (finish) {
            ASSERT_EQ(cudaEventRecord(finish, stream), cudaSuccess);
            ASSERT_EQ(cudaEventSynchronize(finish), cudaSuccess);
            float ms = 0.F;
            ASSERT_EQ(cudaEventElapsedTime(&ms, start, finish), cudaSuccess);
            std::printf("ms=%.6f\n", ms);
            std::fflush(stdout);
            ASSERT_LT(ms, 50.F);
        }
        if (carry && capture) {
            auto& data = sweeps.back().state;
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(data.data(), carry, sizeof(data), cudaMemcpyDeviceToHost), cudaSuccess);
        }
    }
} // namespace JuicerTest

namespace {
    void check_state(const std::vector<float>& input, int width, int height, const ScatterHalationGaussianDescriptor& filter, int samples) {
        std::size_t next = 0;
        auto work = input;
        struct Line {
            int origin;
            int stride;
            int length;
        };
        const auto line = [&](Line path, bool observe) {
            const auto [origin, stride, length] = path;
            if (observe && length <= samples) {
                ++next;
                observe = false;
            }
            for (const bool reverse : {false, true}) {
                const int startIndex = reverse ? length - 1 : 0;
                double first = work[origin + stride * startIndex], second = first, third = 0;
                for (int pos = 0; pos < length; ++pos) {
                    const int j = reverse ? length - 1 - pos : pos;
                    auto& stored = work[origin + stride * j];
                    first = std::fma(filter.yvv[0], stored - first, first);
                    third = std::fma(filter.yvv[1], first - second, std::fma(-filter.yvv[2], third, third));
                    second += third;
                    stored = static_cast<float>(second);
                    if (observe && (reverse ? j % samples == 0 : ((j + 1) % samples == 0 || j + 1 == length))) {
                        ASSERT_LT(next, sweeps.size());
                        const auto& sweep = sweeps[next++];
                        const std::array state{first, second, third};
                        ASSERT_EQ(std::memcmp(state.data(), sweep.state.data(), sizeof(state)), 0) << "band " << next << " reverse " << reverse;
                    }
                }
            }
        };
        for (int y = 0; y < height; ++y) {
            ASSERT_NO_FATAL_FAILURE(line({y * width, 1, width}, y == 0));
        }
        ASSERT_NO_FATAL_FAILURE(line({(height - 1) * width, -width, height}, true));
    }

    void exercise(int width, int height, const ScatterHalationGaussianDescriptor& filter, bool reduced) {
        const auto area = static_cast<std::size_t>(width) * height;
        const auto bytes = area * sizeof(float);
        const auto carryBytes = static_cast<std::size_t>(std::max(width, height)) * 3 * sizeof(double);
        float* memory = nullptr;
        ASSERT_EQ(cudaMalloc(&memory, 5 * bytes + carryBytes + 8), cudaSuccess);
        const std::unique_ptr<float, decltype(&cudaFree)> owner(memory, cudaFree);
        ASSERT_EQ(cudaMemset(memory, 0, 5 * bytes + carryBytes + 8), cudaSuccess);
        ScatterHalationFrameDescriptor schedule{};
        schedule.recipeHash = 1;
        schedule.scatterAmount = 1.F;
        auto& red = schedule.channels[0];
        red.core = filter;
        red.totalStrength = 0.015F;
        schedule.bounceCount = reduced ? 3 : 1;
        schedule.bounceWeights = {1.F, 0.5F, 0.25F};
        red.bounce[0] = filter;
        if (reduced) {
            red.bounce[1] = red.bounce[2] = filter;
            red.bounce[1].halfGrid = red.bounce[2].halfGrid = true;
        }

        JuicerCuda::ScatterHalationPreparedView view{};
        view.fullFrameWidth = width;
        view.fullFrameHeight = height;
        view.currentCarrier = {memory, memory + area, memory + 2 * area, static_cast<std::size_t>(width)};
        view.filterTemp = memory + 3 * area;
        view.weightedAccumulation = memory + 4 * area;
        view.sweep = memory + 5 * area + area % 2;
        view.descriptor = &schedule;
        std::vector<float> input(area), actual(area), expected(area);
        for (std::size_t i = 0; i < area; ++i) {
            input[i] = static_cast<float>((i * 197 + 41) % 1031) / 1031.F;
        }
        auto& band = JuicerTest::calls.halationBandSamples;
        const auto draw = [&](int samples, std::vector<float>& output) {
            band = samples;
            sweeps.clear();
            ASSERT_EQ(cudaMemcpy(memory, input.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(JuicerCuda::launch_scatter_halation(view, nullptr).status, cudaSuccess);
            ASSERT_EQ(cudaMemcpy(output.data(), memory, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_TRUE(std::ranges::all_of(output, [](float x) {
                return std::isfinite(x);
            }));
        };
        ASSERT_NO_FATAL_FAILURE(draw(65536, expected));
        if (start) {
            return;
        }
        const auto operators = sweeps.size();
        ASSERT_EQ(operators, reduced ? 8U : 4U);
        for (const int samples : {64, 37}) {
            capture = true;
            ASSERT_NO_FATAL_FAILURE(draw(samples, actual));
            capture = false;
            ASSERT_EQ(std::memcmp(expected.data(), actual.data(), bytes), 0);
            std::size_t index = 0;
            for (std::size_t op = 0; op < operators; ++op) {
                const int length = (op % 2 == 0 ? width : height) / (op >= 4 ? 2 : 1);
                const int count = (length + samples - 1) / samples;
                for (int step = 0; step < 2 * count; ++step) {
                    ASSERT_LT(index, sweeps.size());
                    const auto& sweep = sweeps[index++];
                    const bool reverse = step >= count;
                    const int part = reverse ? 2 * count - 1 - step : step;
                    EXPECT_EQ(sweep.begin, part * samples);
                    EXPECT_EQ(sweep.end, std::min(length, (part + 1) * samples));
                    EXPECT_EQ(sweep.reverse, reverse);
                }
            }
            ASSERT_EQ(index, sweeps.size());
            if (filter.kind == Kind::YvvReplicateWide) {
                ASSERT_NO_FATAL_FAILURE(check_state(input, width, height, filter, samples));
            } else {
                const auto n = 2 * ((width + samples - 1) / samples + (height + samples - 1) / samples);
                std::vector<float3> states(n);
                ASSERT_EQ(cudaMemcpy(memory, input.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
                auto* observed = reinterpret_cast<float3*>(memory + area);
                ASSERT_EQ(JuicerTest::reference_states(memory, width, height, filter, samples, observed), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(states.data(), observed, states.size() * sizeof(float3), cudaMemcpyDeviceToHost), cudaSuccess);
                for (std::size_t i = 0; i < states.size(); ++i) {
                    ASSERT_EQ(std::memcmp(&states[i], sweeps.at(i).state.data(), sizeof(float3)), 0) << i;
                }
            }
        }
        band = 64;
        sweeps.clear();
        refuse = 2;
        const auto failed = JuicerCuda::launch_scatter_halation(view, nullptr);
        refuse = 0;
        const auto refusal = JuicerTest::zero_grid_status();
        ASSERT_NE(refusal, cudaSuccess);
        EXPECT_EQ(failed.status, refusal);
        EXPECT_EQ(failed.stage, JuicerCuda::ScatterHalationLaunchStage::ScatterCore);
        EXPECT_EQ(failed.channel, JuicerCuda::ScatterHalationLaunchChannel::Red);
        EXPECT_EQ(sweeps.size(), 2U);
        ASSERT_NO_FATAL_FAILURE(draw(64, actual));
        EXPECT_EQ(std::memcmp(expected.data(), actual.data(), bytes), 0);
        band = 65536;
    }

    void all_forms(int width, int height, bool reduced) {
        for (auto filter : {ScatterHalationGaussianDescriptor{.kind = Kind::YvvReplicate, .yvv = {0.101F, 1.7F, -1.02F, 0.219F}},
                            ScatterHalationGaussianDescriptor{.kind = Kind::YvvReplicateFactored, .yvv = {0.14F, 0.048F, 0.72F, 0.F}},
                            JuicerTest::wide_filter(32.0)}) {
            SCOPED_TRACE(static_cast<int>(filter.kind));
            ASSERT_NO_FATAL_FAILURE(exercise(width, height, filter, reduced));
        }
    }

    void long_state(int width, int height) {
        const auto count = static_cast<std::size_t>(width) * height;
        const auto bytes = count * sizeof(float);
        float* memory = nullptr;
        ASSERT_EQ(cudaMalloc(&memory, 5 * bytes + 3 * sizeof(double) * std::min(width, height)), cudaSuccess);
        const std::unique_ptr<float, decltype(&cudaFree)> owner(memory, cudaFree);
        JuicerCuda::ScatterHalationPreparedView view{};
        view.fullFrameWidth = width;
        view.fullFrameHeight = height;
        view.currentCarrier = {memory, memory + count, memory + 2 * count, static_cast<std::size_t>(width)};
        view.filterTemp = memory + 3 * count;
        view.weightedAccumulation = memory + 4 * count;
        view.sweep = memory + 5 * count;
        const auto filter = JuicerTest::wide_filter(4200.0);
        std::vector<float> input(count);
        for (std::size_t i = 0; i < count; ++i) {
            input[i] = static_cast<float>(i % 1021) / 1024.F;
        }
        ASSERT_EQ(cudaMemcpy(memory, input.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
        sweeps.clear();
        capture = true;
        const auto status = JuicerTest::probe_halation_blur(view, filter);
        capture = false;
        ASSERT_EQ(status, cudaSuccess);
        ASSERT_NO_FATAL_FAILURE(check_state(input, width, height, filter, 65536));
    }

    TEST(HalationBands, Small) {
        ASSERT_NO_FATAL_FAILURE(all_forms(129, 193, false));
        ASSERT_NO_FATAL_FAILURE(all_forms(258, 386, true));
        ASSERT_NO_FATAL_FAILURE(long_state(131073, 4));
        ASSERT_NO_FATAL_FAILURE(long_state(4, 131073));
    }

    TEST(HalationBands, Preflight) {
        ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
        ASSERT_EQ(cudaEventCreate(&finish), cudaSuccess);
        for (const int length : {64, 256, 1024, 4096, 16384, 32768, 65536, 131072, 131073}) {
            std::size_t free = 0, total = 0;
            ASSERT_EQ(cudaMemGetInfo(&free, &total), cudaSuccess);
            std::printf("length=%d free=%zu total=%zu\n", length, free, total);
            ASSERT_GT(free, 2ULL << 30);
            all_forms(length, 8, false);
            if (HasFailure()) {
                break;
            }
            all_forms(8, length, false);
            if (HasFailure()) {
                break;
            }
        }
        EXPECT_EQ(cudaEventDestroy(start), cudaSuccess);
        EXPECT_EQ(cudaEventDestroy(finish), cudaSuccess);
        start = finish = nullptr;
    }
} // namespace
