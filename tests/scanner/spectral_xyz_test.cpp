#include "spectral_xyz.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "Cuda/Scan/JuicerCudaScannerBinding.h"
#include "Cuda/Scan/PrintDevelop.h"
#include "Cuda/Scan/PrintGlare.h"
#include "Cuda/Scan/SpectralScan.h"

namespace {
    class SpectralScan : public testing::Test {
    protected:
        void SetUp() override {
            ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&output, sizeof(*output)), cudaSuccess);
        }

        void TearDown() override {
            if (output) {
                EXPECT_EQ(cudaFree(output), cudaSuccess);
            }
            if (stream) {
                EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
            }
        }

        void compare(const JuicerCuda::ScannerSpectra& spectra, std::array<float, 3> density, bool success, const std::array<double, 3>& expected) {
            ASSERT_EQ(JuicerTests::launch_spectral_sample(spectra, density, output, stream), cudaSuccess);
            JuicerTests::SpectralSample actual{};
            ASSERT_EQ(cudaMemcpyAsync(&actual, output, sizeof(actual), cudaMemcpyDeviceToHost, stream), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            EXPECT_EQ(actual.success, success);
            for (std::size_t channel = 0; channel < expected.size(); ++channel) {
                if (expected[channel] == 0.0 || expected[channel] == 1e-10) {
                    EXPECT_EQ(actual.xyz[channel], expected[channel]);
                } else {
                    EXPECT_NEAR(actual.xyz[channel], expected[channel], 1e-10 + 0.01 * std::abs(expected[channel]));
                }
            }
        }

        cudaStream_t stream = nullptr;
        JuicerTests::SpectralSample* output = nullptr;
    };

    TEST_F(SpectralScan, PreGlareXyzKeepsAllThreeDoublesAndSuccess) {
        std::array<float, 81> cyan{}, magenta{}, yellow{}, base{}, x{}, y{}, z{};
        cyan[0] = magenta[1] = yellow[2] = 1.0F;
        base[1] = 0.25F;
        x[0] = 0.25F;
        y[1] = 0.50F;
        z[2] = 0.75F;
        constexpr float inverseY = 2.0F;
        const auto spectra = JuicerCuda::bind_scanner_spectra({cyan, magenta, yellow, x, y, z, base, inverseY});
        constexpr std::array rows{
            std::array{0.0F, 0.0F, 0.0F},
            std::array{0.75F, 0.75F, 0.75F},
            std::array{0.04F, 0.12F, 0.19F},
            std::array{-0.15F, 0.08F, 0.41F},
            std::array{1.81F, 0.57F, 0.20F},
            std::array{1.2F, 2.2F, 1.7F},
            std::array{3.0F, 3.0F, 3.0F}};
        for (const auto& density : rows) {
            compare(spectra, density, true, {0.5 * std::pow(10.0, -static_cast<double>(density[0])) + 1e-10, std::pow(10.0, -static_cast<double>(density[1]) - 0.25) + 1e-10, 1.5 * std::pow(10.0, -static_cast<double>(density[2])) + 1e-10});
        }
        compare(spectra, {std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F}, false, {});
    }

    TEST_F(SpectralScan, CancelledAndSkippedWeightsReachTheFloorButNonfiniteScaledResultsFail) {
        constexpr float infinity = std::numeric_limits<float>::infinity();
        constexpr std::array floor{1e-10, 1e-10, 1e-10};
        JuicerCuda::ScannerSpectra spectra{};
        spectra.wavelengths[0] = {0.F, 0.F, 0.F, 0.F, 1.F, 1.F, 1.F};
        spectra.wavelengths[1] = {0.F, 0.F, 0.F, 0.F, -1.F, -1.F, -1.F};
        spectra.wavelengths[2] = {0.F, 0.F, 0.F, 0.F, infinity, -infinity, std::numeric_limits<float>::quiet_NaN()};
        spectra.inverseYNormalization = 1.F;
        compare(spectra, {}, true, floor);

        spectra.wavelengths[2].weightY = 0.5F;
        compare(spectra, {}, true, {floor[0], 0.5 + floor[1], floor[2]});

        spectra.wavelengths[2].weightY = -infinity;
        spectra.wavelengths[0].weightY = 0.F;
        compare(spectra, {}, true, floor);
        spectra.inverseYNormalization = infinity;
        compare(spectra, {}, false, {});
    }

    TEST(SpectralScanParity, FusedPrintMatchesScalarPrintAndPerWavelengthScan) {
        // The last 32 x 8 block has one pixel. Its other threads still supply Print coefficients.
        constexpr std::size_t width = 33;
        constexpr std::size_t height = 9;
        constexpr std::size_t pixels = width * height;
        constexpr std::size_t stride = pixels + 1;
        constexpr std::size_t samples = 81;
        constexpr float missing = std::numeric_limits<float>::quiet_NaN();
        constexpr float infinity = std::numeric_limits<float>::infinity();
        constexpr float guard = -9.F;
        constexpr std::array curve{-2.F, 2.F, 0.07F, 2.38F};
        std::array<float, 3 * stride> input{};
        for (std::size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<float>(1 + (i * 43) % 251) / 283.F;
        }
        for (std::size_t i = pixels; i < input.size(); i += stride) {
            input[i] = guard;
        }

        float* device = nullptr;
        constexpr auto words = input.size() + 8 * pixels + curve.size() + 5 * samples;
        ASSERT_EQ(cudaMalloc(&device, words * sizeof(float) + sizeof(int)), cudaSuccess);
        const std::unique_ptr<float, decltype(&cudaFree)> allocation(device, cudaFree);
        float* const c = device;
        float* const m = c + stride;
        float* const y = m + stride;
        float* const source = y + stride;
        float* const axis = source + 8 * pixels;
        float* const cyan = axis + curve.size();
        float* const magenta = cyan + samples;
        float* const yellow = magenta + samples;
        float* const base = yellow + samples;
        float* const sensitivity = base + samples;
        ASSERT_EQ(cudaMemcpy(axis, curve.data(), sizeof(curve), cudaMemcpyHostToDevice), cudaSuccess);
        std::array<float, samples> coefficients{};
        for (std::size_t i = 0; i < coefficients.size(); ++i) {
            coefficients[i] = 0.13F + static_cast<float>(i) * 0.0071F;
        }
        ASSERT_EQ(cudaMemcpy(cyan, coefficients.data(), sizeof(coefficients), cudaMemcpyHostToDevice), cudaSuccess);
        coefficients.fill(0.393F);
        ASSERT_EQ(cudaMemcpy(magenta, coefficients.data(), sizeof(coefficients), cudaMemcpyHostToDevice), cudaSuccess);
        coefficients.fill(0.812F);
        ASSERT_EQ(cudaMemcpy(yellow, coefficients.data(), sizeof(coefficients), cudaMemcpyHostToDevice), cudaSuccess);
        coefficients.fill(0.127F);
        ASSERT_EQ(cudaMemcpy(base, coefficients.data(), sizeof(coefficients), cudaMemcpyHostToDevice), cudaSuccess);
        coefficients.fill(0.61F);
        ASSERT_EQ(cudaMemcpy(sensitivity, coefficients.data(), sizeof(coefficients), cudaMemcpyHostToDevice), cudaSuccess);

        JuicerCuda::PrintPipelineRunParams params{};
        params.width = width;
        params.height = height;
        params.nComponents = 4;
        params.src = source;
        params.dst = source + 4 * pixels;
        params.srcRowBytes = params.dstRowBytes = 4 * width * sizeof(float);
        auto& expose = params.printExpose;
        expose.active = 1;
        expose.negTables = {cyan, magenta, yellow, base, samples};
        expose.printIllumFiltered = yellow;
        expose.printIllumK = samples;
        expose.printSensC = {nullptr, sensitivity, samples, 0, samples - 1};
        expose.printSensM = {nullptr, magenta, samples, 0, samples - 1};
        expose.printSensY = {nullptr, cyan, samples, 0, samples - 1};
        auto& develop = params.printDevelop;
        develop.printDcC = develop.printDcM = develop.printDcY = {axis, axis + 2, 2, 0, 1};
        params.scanStage.scanErrorFlag = reinterpret_cast<int*>(device + words);
        auto& color = params.scanStage.scanColor;
        for (std::size_t channel = 0; channel < 3; ++channel) {
            color.cat02[4 * channel] = color.xyzToRgb[4 * channel] = 1.F;
            color.illuminantXYZ[channel] = 1.F;
        }

        enum class Expected : std::uint8_t {
            Signal,
            Floor,
            Fault
        };
        JuicerCuda::ScannerSpectra spectra{};
        spectra.inverseYNormalization = 1.F;
        for (auto& sample : spectra.wavelengths) {
            sample = {0.F, 0.F, 0.F, 0.F, missing, missing, missing};
        }
        const auto compare = [&](const char* label, Expected expected) {
            SCOPED_TRACE(label);
            std::array<std::array<std::uint32_t, input.size()>, 2> results{};
            for (const bool fused : {false, true}) {
                SCOPED_TRACE(fused);
                ASSERT_EQ(cudaMemcpy(device, input.data(), sizeof(input), cudaMemcpyHostToDevice), cudaSuccess);
                const int priorFlag = expected == Expected::Signal ? 0 : 1 << 8;
                ASSERT_EQ(cudaMemcpy(params.scanStage.scanErrorFlag, &priorFlag, sizeof(int), cudaMemcpyHostToDevice), cudaSuccess);
                if (fused) {
                    ASSERT_EQ(JuicerCuda::launch_print_scan_from_capture_density(
                                  &params, spectra, c, m, y, nullptr, {}, nullptr, nullptr, nullptr),
                              cudaSuccess);
                } else {
                    ASSERT_EQ(juicer_cuda_print_focused_continue_from_capture_density(&params, c, m, y, nullptr, nullptr), cudaSuccess);
                    ASSERT_EQ(juicer_cuda_print_focused_scan_linear_density_rgb(
                                  &params, spectra, c, m, y, c, m, y, nullptr, nullptr, 0, 0, 0, 0.F, 0.F, nullptr, 0, nullptr),
                              cudaSuccess);
                }
                auto& rgb = results[static_cast<std::size_t>(fused)];
                ASSERT_EQ(cudaMemcpy(rgb.data(), device, sizeof(rgb), cudaMemcpyDeviceToHost), cudaSuccess);
                int flag = -1;
                ASSERT_EQ(cudaMemcpy(&flag, params.scanStage.scanErrorFlag, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
                EXPECT_EQ(flag, priorFlag | (expected == Expected::Fault ? 1 : 0));
                for (std::size_t start = 0; start < rgb.size(); start += stride) {
                    EXPECT_EQ(rgb[start + pixels], std::bit_cast<std::uint32_t>(guard));
                    if (expected == Expected::Signal) {
                        EXPECT_NE(rgb[start], rgb[start + 1]);
                    }
                }
            }
            for (std::size_t i = 0; i < input.size(); ++i) {
                ASSERT_EQ(results[0][i], results[1][i]) << i;
                if (i % stride == pixels) {
                    continue;
                }
                if (expected == Expected::Signal) {
                    const float value = std::bit_cast<float>(results[1][i]);
                    ASSERT_TRUE(std::isfinite(value) && value > 1e-10F) << i;
                } else {
                    ASSERT_EQ(results[1][i], std::bit_cast<std::uint32_t>(expected == Expected::Fault ? 0.F : 1e-10F)) << i;
                }
            }
        };

        compare("empty scan", Expected::Floor);
        spectra.inverseYNormalization = infinity;
        compare("empty scan with invalid normalization", Expected::Fault);
        spectra.inverseYNormalization = 1.F;
        spectra.wavelengths[38] = {0.6F, 0.3F, 0.1F, 0.2F, 0.5F, 1.F, 1.5F};
        spectra.wavelengths[39] = {0.2F, 0.7F, 0.4F, 0.1F, 1.F, 1.5F, 0.5F};
        spectra.wavelengths[40] = {0.1F, 0.2F, 0.8F, 0.3F, 1.5F, 0.5F, 1.F};
        compare("contiguous scan", Expected::Signal);
        auto& middle = spectra.wavelengths[39];
        const auto active = middle;
        middle.weightX = infinity;
        compare("partial XYZ weights", Expected::Signal);
        middle = active;
        middle.baseDensity = missing;
        compare("interior gap from missing base", Expected::Signal);
        middle = active;
        middle.dyeM = missing;
        compare("interior gap from missing dye", Expected::Signal);
        middle = spectra.wavelengths[0];
        compare("interior gap from inactive XYZ weights", Expected::Signal);
        middle = active;
        middle.dyeC = infinity;
        middle.weightX = middle.weightY = middle.weightZ = 0.F;
        compare("finite zero weights still check density", Expected::Fault);
        middle.weightX = missing;
        compare("partial weights still check density", Expected::Fault);
        middle = active;

        // A missing film base gives zero light. Multiplying it by infinity must still fault.
        ASSERT_EQ(cudaMemcpy(base + samples - 1, &missing, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        compare("missing film base", Expected::Signal);
        ASSERT_EQ(cudaMemcpy(sensitivity + samples - 1, &missing, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        compare("missing film base and inactive sensitivity", Expected::Signal);
        ASSERT_EQ(cudaMemcpy(sensitivity + samples - 1, &infinity, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        compare("missing film base and infinite cyan sensitivity", Expected::Fault);
        std::swap(expose.printSensC, expose.printSensM);
        compare("missing film base and infinite magenta sensitivity", Expected::Fault);
        std::swap(expose.printSensM, expose.printSensY);
        compare("missing film base and infinite yellow sensitivity", Expected::Fault);
    }
} // namespace
