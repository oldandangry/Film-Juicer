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
        for (const float* destination : {scratch, rgb.r, rgb.g}) {
            std::uint32_t rowZero = 0;
            ASSERT_EQ(cudaMemcpy(&rowZero, destination, sizeof(rowZero), cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_EQ(rowZero, 0x80000000U);
        }
    }

    TEST(ScannerPostEffects, RadiusTwoUnsharpMatchesFloat64AtFloat32RangeLimit) {
        struct GaussianCase {
            std::uint32_t sigmaWord;
            std::array<std::uint32_t, 5> weights;
            std::array<std::uint32_t, 3> input;
            std::array<std::uint32_t, 3> expected;
        };
        // Float32 GaussianKernel words for sigma 0.5 and 0.505. Constant planes at
        // 1 x 1 make both reflected passes use the same sample on every tap.
        constexpr std::array cases{
            GaussianCase{0x3f000000U,
                         {0x398a575fU, 0x3dda02ddU, 0x3f495cb3U, 0x3dda02ddU, 0x398a575fU},
                         {0x7f7fffffU, 0xff7fffffU, 0x7f7fffffU},
                         {0x7f7fffffU, 0xff7fffffU, 0x7f7fffffU}},
            GaussianCase{0x3f0147aeU,
                         {0x39a09287U, 0x3de0d470U, 0x3f47a2c0U, 0x3de0d470U, 0x39a09287U},
                         {0x7f7ffffeU, 0xff7ffffeU, 0x7f7ffffeU},
                         {0U, 0U, 0U}},
        };
        constexpr std::array<float, 4> source{0.0F, 0.0F, 0.0F, 1.0F};
        constexpr std::size_t rgbaWords = source.size();

        float* device = nullptr;
        ASSERT_EQ(cudaMalloc(&device, (3 * rgbaWords + cases.front().weights.size()) * sizeof(float)), cudaSuccess);
        const std::unique_ptr<float, decltype(&cudaFree)> allocation(device, cudaFree);
        const JuicerCuda::FocusedRgbPlanes rgb{device, device + 1, device + 2};
        float* const scratch = device + 3;
        float* const deviceSource = device + rgbaWords;
        float* const deviceOutput = device + 2 * rgbaWords;
        float* const weights = device + 3 * rgbaWords;
        ASSERT_EQ(cudaMemcpy(deviceSource, source.data(), sizeof(source), cudaMemcpyHostToDevice), cudaSuccess);

        JuicerCuda::FilmScanRunParams params{};
        params.src = deviceSource;
        params.dst = deviceOutput;
        params.srcRowBytes = params.dstRowBytes = sizeof(source);
        params.width = 1;
        params.height = 1;
        params.nComponents = 4;

        for (const auto& test : cases) {
            SCOPED_TRACE(::testing::Message() << "sigma " << std::bit_cast<float>(test.sigmaWord));
            ASSERT_EQ(cudaMemcpy(device, test.input.data(), sizeof(test.input), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(weights, test.weights.data(), sizeof(test.weights), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(juicer_cuda_focused_scanner_post_output(
                          &params, rgb, scratch, nullptr, 0, weights, 2, 0.5F, nullptr, nullptr, nullptr, 0, 0, nullptr),
                      cudaSuccess);

            const std::array destinations{scratch, rgb.r, rgb.g};
            std::array<std::uint32_t, destinations.size()> actual{};
            for (std::size_t channel = 0; channel < destinations.size(); ++channel) {
                ASSERT_EQ(cudaMemcpy(&actual[channel], destinations[channel], sizeof(actual[channel]), cudaMemcpyDeviceToHost), cudaSuccess);
            }
            EXPECT_EQ(actual, test.expected);
        }
    }

    using GuardPlane = std::array<std::uint32_t, 5>;

    void check_unsharp_guard_centers(const std::array<GuardPlane, 3>& planes, float amount, const std::array<std::uint32_t, 3>& expected) {
        // Float32 GaussianKernel taps for sigma 0.7f (0x3f333333), radius two.
        constexpr std::array taps{0x3c1d9d71U, 0x3e525a96U, 0x3f11e5c9U, 0x3e525a96U, 0x3c1d9d71U};
        constexpr std::size_t pixels = GuardPlane{}.size();
        constexpr std::size_t rgbaWords = 4 * pixels;
        constexpr std::array<float, rgbaWords> source{};

        float* device = nullptr;
        ASSERT_EQ(cudaMalloc(&device, (3 * rgbaWords + taps.size()) * sizeof(float)), cudaSuccess);
        const std::unique_ptr<float, decltype(&cudaFree)> allocation(device, cudaFree);
        const JuicerCuda::FocusedRgbPlanes rgb{device, device + pixels, device + 2 * pixels};
        float* const scratch = device + 3 * pixels;
        float* const deviceSource = device + rgbaWords;
        float* const deviceOutput = device + 2 * rgbaWords;
        float* const weights = device + 3 * rgbaWords;
        const std::array channels{rgb.r, rgb.g, rgb.b};
        for (std::size_t i = 0; i < channels.size(); ++i) {
            ASSERT_EQ(cudaMemcpy(channels[i], planes[i].data(), sizeof(planes[i]), cudaMemcpyHostToDevice), cudaSuccess);
        }
        ASSERT_EQ(cudaMemcpy(deviceSource, source.data(), sizeof(source), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(weights, taps.data(), sizeof(taps), cudaMemcpyHostToDevice), cudaSuccess);

        JuicerCuda::FilmScanRunParams params{};
        params.src = deviceSource;
        params.dst = deviceOutput;
        params.srcRowBytes = params.dstRowBytes = 4 * sizeof(float);
        params.width = 1;
        params.height = static_cast<int>(pixels);
        params.nComponents = 4;
        ASSERT_EQ(juicer_cuda_focused_scanner_post_output(
                      &params, rgb, scratch, nullptr, 0, weights, 2, amount, nullptr, nullptr, nullptr, 0, 0, nullptr),
                  cudaSuccess);

        const std::array destinations{scratch, rgb.r, rgb.g};
        for (std::size_t i = 0; i < destinations.size(); ++i) {
            std::uint32_t center = 0;
            ASSERT_EQ(cudaMemcpy(&center, destinations[i] + pixels / 2, sizeof(center), cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_EQ(center, expected[i]) << "channel " << i;
        }
    }

    TEST(ScannerPostEffects, RadiusTwoUnsharpRangeGuardUsesAmount) {
        constexpr GuardPlane plane{0xff0d9bb1U, 0xff0d9babU, 0x7e000000U, 0xff0d9babU, 0xff0d9babU};
        // At 0.375, FP64 taps would store 0x7e700000. At 3.0, omitting the
        // amount from the guard would use FP32 taps and store 0x7f7fffff.
        constexpr std::array cases{std::pair{0.375F, 0x7e6fffffU}, std::pair{3.0F, 0x7f800000U}};
        for (const auto& [amount, expected] : cases) {
            SCOPED_TRACE(::testing::Message() << "amount " << amount);
            check_unsharp_guard_centers({plane, plane, plane}, amount, {expected, expected, expected});
        }
    }

    TEST(ScannerPostEffects, RadiusTwoUnsharpRangeGuardUsesOriginalCenter) {
        constexpr GuardPlane red{};
        constexpr GuardPlane green{0xfd55fe3dU, 0x7d4b39d8U, 0x7e5fe046U, 0xfd059075U, 0xfe17e034U};
        constexpr auto quarter = std::bit_cast<std::uint32_t>(0.25F);
        constexpr GuardPlane blue{quarter, quarter, quarter, quarter, quarter};
        // Only the original green center triggers the FP64 vertical sum. Using
        // its zero red destination for the guard gives 0x7e879bf2 instead.
        // Check the pre-encode word because both results clamp to white.
        check_unsharp_guard_centers({red, green, blue}, 0.5F, {0U, 0x7e879bf1U, quarter});
    }

    TEST(ScannerPostEffects, UnsharpPreservesFloat32WordsAtTileEdges) {
        constexpr std::array extents{
            std::pair{1, 1}, std::pair{2, 3}, std::pair{31, 7}, std::pair{32, 8}, std::pair{32, 16}, std::pair{35, 17}, std::pair{32, 32}, std::pair{35, 33}};
        struct SharpeningCase {
            int radius = 0;
            float amount = 0.0F;
            int lensRadius = 0;
        };
        constexpr std::array cases{
            SharpeningCase{0, 0.7F}, SharpeningCase{1, 0.7F}, SharpeningCase{2, 0.7F}, SharpeningCase{3, 0.7F}, SharpeningCase{2, 0.0F}, SharpeningCase{2, 0.7F, 1}, SharpeningCase{0, 0.0F, 2}, SharpeningCase{2, 0.7F, 2}};
        constexpr std::array kernel{0.011123F, 0.107691F, 0.244349F, 0.428579F, 0.133531F, 0.051935F, 0.022792F};
        const auto reflect = [](int coordinate, int extent) {
            const int period = 2 * extent;
            const int wrapped = ((coordinate % period) + period) % period;
            return std::min(wrapped, period - 1 - wrapped);
        };
        const auto floatResult = [](double value) {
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
            std::vector<float> lensPlane(pixels);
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
            ASSERT_EQ(cudaMalloc(&device, (3 * rgbaWords + kernel.size()) * sizeof(float) + sizeof(int)), cudaSuccess);
            const std::unique_ptr<float, decltype(&cudaFree)> allocation(device, cudaFree);
            float* detachedScratch = nullptr;
            if (width > 32) {
                ASSERT_EQ(cudaMalloc(&detachedScratch, pixels * sizeof(float)), cudaSuccess);
            }
            const std::unique_ptr<float, decltype(&cudaFree)> scratchAllocation(detachedScratch, cudaFree);
            float* const scratch = detachedScratch ? detachedScratch : device + 3 * pixels;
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
            params.scanStage.scanErrorFlag = reinterpret_cast<int*>(weights + kernel.size());
            params.scanStage.scanColor.encoding.inputIsOutputSpace = 1;
            params.scanStage.scanColor.encoding.applyCctf = false;
            params.scanStage.scanColor.encoding.clip = true;

            const JuicerCuda::FocusedRgbPlanes rgb{device, device + pixels, device + 2 * pixels};
            for (const auto& [radius, amount, lensRadius] : cases) {
                SCOPED_TRACE(::testing::Message() << width << "x" << height << ", radius " << radius << ", amount " << amount << ", lens radius " << lensRadius);
                const bool enabled = radius > 0 && amount > 0.0F;
                const auto blur = [&](int reach, const auto& sample, auto sum) {
                    using Accumulator = decltype(sum);
                    for (int tap = 0; tap <= 2 * reach; ++tap) {
                        sum = std::fma(static_cast<Accumulator>(sample(tap - reach)),
                                       static_cast<Accumulator>(kernel[static_cast<std::size_t>(tap)]),
                                       sum);
                    }
                    return floatResult(sum);
                };
                const int initialFlag = lensRadius > 0 && enabled ? 1 : 0;
                ASSERT_EQ(cudaMemcpy(params.scanStage.scanErrorFlag, &initialFlag, sizeof(int), cudaMemcpyHostToDevice), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(device, planes.data(), planes.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                if (lensRadius > 0 && !enabled) {
                    ASSERT_EQ(juicer_cuda_focused_scanner_post_output(
                                  &params, rgb, nullptr, weights, lensRadius, nullptr, 0, 0.0F, nullptr, nullptr, nullptr, 0, 0, nullptr),
                              cudaErrorInvalidValue);
                }
                ASSERT_EQ(juicer_cuda_focused_scanner_post_output(
                              &params, rgb, enabled || lensRadius > 0 ? scratch : nullptr, weights, lensRadius, weights, radius, amount, nullptr, nullptr, nullptr, 0, 0, nullptr),
                          cudaSuccess);
                // The expected layout comes from the workspace contract, independently of the encode pointers.
                const auto destinations = enabled && radius == 2 ? std::array{scratch, device, device + pixels} : std::array{device, device + pixels, device + 2 * pixels};
                for (std::size_t channel = 0; channel < destinations.size(); ++channel) {
                    ASSERT_EQ(cudaMemcpy(actualPlanes.data() + channel * pixels, destinations[channel], pixels * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
                }
                ASSERT_EQ(cudaMemcpy(actual.data(), deviceOutput, rgbaWords * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
                int flag = -1;
                ASSERT_EQ(cudaMemcpy(&flag, params.scanStage.scanErrorFlag, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
                EXPECT_EQ(flag, initialFlag);

                const auto blurHorizontal = [&](const float* plane, int reach) {
                    for (int y = 0; y < height; ++y) {
                        for (int x = 0; x < width; ++x) {
                            const auto sample = [&](int offset) {
                                return plane[index(reflect(x + offset, width), y)];
                            };
                            horizontal[index(x, y)] = blur(reach, sample, 0.0);
                        }
                    }
                };
                const auto blurVertical = [&](int reach, auto sum, int x, int y) {
                    const auto sample = [&](int offset) {
                        return horizontal[index(x, reflect(y + offset, height))];
                    };
                    return blur(reach, sample, sum);
                };
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    const float* original = planes.data() + channel * pixels;
                    if (lensRadius > 0) {
                        // Lens blur accumulates both axes in double and stores a float between passes.
                        blurHorizontal(original, lensRadius);
                        for (int y = 0; y < height; ++y) {
                            for (int x = 0; x < width; ++x) {
                                lensPlane[index(x, y)] = blurVertical(lensRadius, 0.0, x, y);
                            }
                        }
                        original = lensPlane.data();
                    }
                    if (enabled) {
                        blurHorizontal(original, radius);
                    }
                    for (int y = 0; y < height; ++y) {
                        for (int x = 0; x < width; ++x) {
                            const auto pixel = index(x, y);
                            float value = original[pixel];
                            if (enabled) {
                                // Only five-tap unsharp rounds each vertical FMA to Float32.
                                const float blurred = radius == 2 ? blurVertical(radius, 0.0F, x, y) : blurVertical(radius, 0.0, x, y);
                                const double v0 = static_cast<double>(value);
                                value = floatResult(std::fma(static_cast<double>(amount),
                                                             v0 - static_cast<double>(blurred),
                                                             v0));
                            }
                            ASSERT_EQ(std::bit_cast<std::uint32_t>(actualPlanes[channel * pixels + pixel]),
                                      std::bit_cast<std::uint32_t>(value))
                                << channel << " " << pixel;
                            // Unencoded RGB still goes through the encoder's output clamp.
                            const float encoded = value <= 0.0F ? 0.0F : std::min(value, 1.0F);
                            ASSERT_EQ(std::bit_cast<std::uint32_t>(actual[4 * pixel + channel]),
                                      std::bit_cast<std::uint32_t>(encoded))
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
