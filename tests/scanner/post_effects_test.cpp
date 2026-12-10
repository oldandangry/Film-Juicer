#include "Cuda/Scan/PostEffects.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

namespace {
    TEST(ScannerPostEffects, RadiusTwoUnsharpProducesNegativeZero) {
        constexpr std::array plane{0.0F, 0x1p-100F};
        constexpr std::array taps{0.0625F, 0.25F, 0.375F, 0.25F, 0.0625F};
        constexpr float amount = 0x1p-60F;
        constexpr std::size_t rgbaWords = 4 * plane.size();
        constexpr std::array<float, rgbaWords> source{};
        static_assert(std::bit_cast<std::uint32_t>(plane.front()) == 0x00000000U);

        float* device = nullptr;
        ASSERT_EQ(cudaMalloc(&device, (3 * rgbaWords + taps.size()) * sizeof(float)), cudaSuccess);
        const std::unique_ptr<float, decltype(&cudaFree)> allocation(device, cudaFree);
        float* const scratch = device + 3 * plane.size();
        float* const deviceSource = device + rgbaWords;
        float* const deviceOutput = device + 2 * rgbaWords;
        float* const weights = device + 3 * rgbaWords;
        const JuicerCuda::FocusedRgbPlanes rgb{device, device + plane.size(), device + 2 * plane.size()};
        for (auto* channel : {rgb.r, rgb.g, rgb.b}) {
            ASSERT_EQ(cudaMemcpy(channel, plane.data(), sizeof(plane), cudaMemcpyHostToDevice), cudaSuccess);
        }
        ASSERT_EQ(cudaMemcpy(deviceSource, source.data(), sizeof(source), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(weights, taps.data(), sizeof(taps), cudaMemcpyHostToDevice), cudaSuccess);

        JuicerCuda::FilmScanRunParams params{};
        params.src = deviceSource;
        params.dst = deviceOutput;
        params.srcRowBytes = params.dstRowBytes = 4 * sizeof(float);
        params.width = 1;
        params.height = 2;
        params.nComponents = 4;
        ASSERT_EQ(juicer_cuda_focused_scanner_post_output(
                      &params, rgb, scratch, nullptr, 0, weights, 2, amount, nullptr, nullptr, nullptr, 0, 0, nullptr),
                  cudaSuccess);

        // Row zero's reflected taps read rows 1, 0, 0, 1, 1. Its vertical blur
        // is 3 * 2^-103 and the FP64 combine is -3 * 2^-163 before conversion.
        std::array<float, 3 * plane.size()> actual{};
        ASSERT_EQ(cudaMemcpy(actual.data(), device, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
        for (std::size_t rowZero = 0; rowZero < actual.size(); rowZero += plane.size()) {
            EXPECT_EQ(std::bit_cast<std::uint32_t>(actual[rowZero]), 0x80000000U);
        }
    }

    TEST(ScannerPostEffects, UnsharpPreservesFloat32WordsAtTileEdges) {
        constexpr std::array extents{
            std::pair{1, 1}, std::pair{2, 3}, std::pair{31, 7}, std::pair{32, 8}, std::pair{35, 17}};
        constexpr std::array cases{
            std::pair{0, 0.7F}, std::pair{1, 0.7F}, std::pair{2, 0.7F}, std::pair{3, 0.7F}, std::pair{2, 0.0F}};
        constexpr std::array kernel{0.011123F, 0.107691F, 0.244349F, 0.428579F, 0.133531F, 0.051935F, 0.022792F};
        const auto reflect = [](int coordinate, int extent) {
            const int period = 2 * extent;
            const int wrapped = ((coordinate % period) + period) % period;
            return std::min(wrapped, period - 1 - wrapped);
        };
        const auto float_result = [](double value) {
            return std::isfinite(value) ? static_cast<float>(value) : 0.0F;
        };

        for (const auto& [width, height] : extents) {
            const auto pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
            const auto index = [width](int x, int y) {
                return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                       static_cast<std::size_t>(x);
            };
            const std::size_t rgbaWords = 4 * pixels;
            std::vector<float> source(rgbaWords);
            std::vector<float> planes(3 * pixels);
            std::vector<float> actualPlanes(planes.size());
            std::vector<float> actual(rgbaWords);
            std::vector<float> horizontal(pixels);
            for (std::size_t i = 0; i < planes.size(); ++i) {
                planes[i] = static_cast<float>(static_cast<int>(i * 43 % 251) - 125) * 0.017213F;
            }
            if (pixels > 1) {
                planes[0] = -0.0F;
                planes[pixels - 1] = std::numeric_limits<float>::infinity();
                planes[2 * pixels] = std::numeric_limits<float>::quiet_NaN();
            }
            for (std::size_t i = 0; i < pixels; ++i) {
                source[4 * i + 3] = static_cast<float>(i % 7) * 0.125F;
            }

            float* device = nullptr;
            ASSERT_EQ(cudaMalloc(&device, (3 * rgbaWords + kernel.size()) * sizeof(float)), cudaSuccess);
            const std::unique_ptr<float, decltype(&cudaFree)> allocation(device, cudaFree);
            float* const scratch = device + 3 * pixels;
            float* const deviceSource = device + rgbaWords;
            float* const deviceOutput = device + 2 * rgbaWords;
            float* const weights = device + 3 * rgbaWords;
            ASSERT_EQ(cudaMemcpy(deviceSource, source.data(), rgbaWords * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(weights, kernel.data(), sizeof(kernel), cudaMemcpyHostToDevice), cudaSuccess);
            JuicerCuda::FilmScanRunParams params{};
            params.src = deviceSource;
            params.dst = deviceOutput;
            params.srcRowBytes = params.dstRowBytes = 4 * static_cast<std::size_t>(width) * sizeof(float);
            params.width = width;
            params.height = height;
            params.nComponents = 4;
            params.scanStage.scanColor.encoding.applyCctfEncoding = 0;

            for (const auto& [radius, amount] : cases) {
                SCOPED_TRACE(::testing::Message() << width << "x" << height << ", radius " << radius << ", amount " << amount);
                const bool enabled = radius > 0 && amount > 0.0F;
                ASSERT_EQ(cudaMemcpy(device, planes.data(), planes.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                ASSERT_EQ(juicer_cuda_focused_scanner_post_output(
                              &params, {device, device + pixels, device + 2 * pixels}, enabled ? scratch : nullptr, nullptr, 0, weights, radius, amount, nullptr, nullptr, nullptr, 0, 0, nullptr),
                          cudaSuccess);
                ASSERT_EQ(cudaMemcpy(actualPlanes.data(), device, actualPlanes.size() * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(actual.data(), deviceOutput, rgbaWords * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);

                for (std::size_t channel = 0; channel < 3; ++channel) {
                    const float* original = planes.data() + channel * pixels;
                    if (enabled) {
                        for (int y = 0; y < height; ++y) {
                            for (int x = 0; x < width; ++x) {
                                double acc = 0.0;
                                for (int tap = 0; tap <= 2 * radius; ++tap) {
                                    acc = std::fma(static_cast<double>(original[index(reflect(x + tap - radius, width), y)]),
                                                   static_cast<double>(kernel[static_cast<std::size_t>(tap)]),
                                                   acc);
                                }
                                horizontal[index(x, y)] = float_result(acc);
                            }
                        }
                    }
                    for (int y = 0; y < height; ++y) {
                        for (int x = 0; x < width; ++x) {
                            const auto pixel = index(x, y);
                            float value = original[pixel];
                            if (enabled) {
                                double acc = 0.0;
                                for (int tap = 0; tap <= 2 * radius; ++tap) {
                                    acc = std::fma(static_cast<double>(horizontal[index(x, reflect(y + tap - radius, height))]),
                                                   static_cast<double>(kernel[static_cast<std::size_t>(tap)]),
                                                   acc);
                                }
                                const double v0 = static_cast<double>(value);
                                value = float_result(std::fma(static_cast<double>(amount),
                                                              v0 - static_cast<double>(float_result(acc)),
                                                              v0));
                            }
                            ASSERT_EQ(std::bit_cast<std::uint32_t>(actualPlanes[channel * pixels + pixel]),
                                      std::bit_cast<std::uint32_t>(value))
                                << channel << " " << pixel;
                        }
                    }
                }
                for (std::size_t i = 3; i < rgbaWords; i += 4) {
                    ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[i]), std::bit_cast<std::uint32_t>(source[i])) << i;
                }
            }
        }
    }
} // namespace
