#include "spectral_xyz.h"

#include <array>
#include <bit>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include "juicer_cuda_api.h"

#include "Cuda/JuicerCudaResources.h"
#include "Cuda/Scan/JuicerCudaScannerBinding.h"
#include "Cuda/Scan/PrintDevelop.h"
#include "Cuda/Scan/PrintGlare.h"
#include "Cuda/Scan/SpectralScan.h"

namespace {
    class ColourTransforms : public testing::Test {
    protected:
        JuicerTests::ColourSample* device = nullptr;
        JuicerTests::ColourSample sample{};
        JuicerCuda::OutputEncodingPayload encoding{};
        JuicerCuda::FilmRawPayload film{};

        void SetUp() override {
            ASSERT_EQ(cudaMalloc(&device, sizeof(*device)), cudaSuccess);
        }

        void TearDown() override {
            if (device) {
                EXPECT_EQ(cudaFree(device), cudaSuccess);
            }
        }

        void evaluate(unsigned int tag, std::array<double, 3> rgb) {
            sample = {};
            film.inputColorSpaceIndex = static_cast<int>(tag);
            // Preserve a previously reported DIR fault even when narrowing fails.
            sample.error = 1 << 8;
            ASSERT_EQ(cudaMemcpy(device, &sample, sizeof(sample), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(JuicerTests::launch_colour_sample(encoding, film, rgb, device), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(&sample, device, sizeof(sample), cudaMemcpyDeviceToHost), cudaSuccess);
        }

        static float channel(const nlohmann::json& word) {
            return std::bit_cast<float>(word.get<std::uint32_t>());
        }

        static void check_transfer(float actual, float expected) {
            EXPECT_NEAR(actual, expected, 2e-6F * std::max(1.0F, std::abs(expected)));
            if (std::abs(expected) >= std::numeric_limits<float>::min()) {
                EXPECT_EQ(std::signbit(actual), std::signbit(expected));
            }
        }
    };

    TEST_F(ColourTransforms, DecodeSelectedCurveOnce) {
        const auto vectors = nlohmann::json::parse(std::ifstream(FJ_COLOUR_FIXTURE));
        const auto& inputs = vectors.at("inputs");
        ASSERT_EQ(inputs.size(), 6U);
        unsigned int tag = 4;
        for (const auto& row : inputs) {
            SCOPED_TRACE(tag);
            ASSERT_EQ(row.at("tag"), tag);
            const auto& code = row.at("code");
            const auto& linear = row.at("linear");
            ASSERT_EQ(code.size(), 13U);
            ASSERT_EQ(code.size(), linear.size());
            for (std::size_t i = 0; i < code.size(); i += 3) {
                const auto second = (i + 1) % code.size();
                const auto third = (i + 2) % code.size();
                evaluate(tag, {channel(code.at(i)), channel(code.at(second)), channel(code.at(third))});
                for (std::size_t c = 0; c < 3; ++c) {
                    const auto index = (i + c) % code.size();
                    EXPECT_EQ(std::bit_cast<std::uint32_t>(sample.linear[c]), code.at(index).get<std::uint32_t>());
                    check_transfer(sample.decoded[c], channel(linear.at(index)));
                    if (index >= code.size() - 3) {
                        EXPECT_EQ(std::bit_cast<std::uint32_t>(sample.decoded[c]), linear.at(index).get<std::uint32_t>());
                    }
                }
            }
            constexpr auto kInfinity = std::numeric_limits<double>::infinity();
            evaluate(tag, {std::numeric_limits<double>::quiet_NaN(), kInfinity, -kInfinity});
            for (std::size_t c = 0; c < 3; ++c) {
                EXPECT_EQ(sample.linear[c], 0.0F);
                check_transfer(sample.decoded[c], channel(linear.at(2)));
            }
            ++tag;
        }
    }

    TEST_F(ColourTransforms, AdaptedReconstructionInputs) {
        const auto vectors = nlohmann::json::parse(std::ifstream(FJ_COLOUR_FIXTURE));
        film.applyInputChromaticAdapt = 1;
        for (const auto& row : vectors.at("inputs")) {
            const auto tag = row.at("tag").get<unsigned int>();
            SCOPED_TRACE(tag);
            for (const bool mallett : {false, true}) {
                const auto& adaptation = row.at(mallett ? "CAT02" : "CAT16");
                for (std::size_t i = 0; i < 9; ++i) {
                    film.inputRGBToXYZ[i] = channel(row.at("matrix").at(i));
                    film.inputXYZAdapt[i] = channel(adaptation.at(i));
                    film.xyzToLinearSrgb[i] = channel(vectors.at("xyz_to_srgb").at(i));
                }
                const auto& basis = row.at(mallett ? "CAT02_basis" : "CAT16_basis");
                film.applyCctfDecoding = 0;
                for (std::size_t primary = 0; primary < 3; ++primary) {
                    std::array<double, 3> rgb{};
                    rgb[primary] = 1.0;
                    evaluate(tag, rgb);
                    for (std::size_t i = 0; i < 3; ++i) {
                        check_transfer(mallett ? sample.srgb[i] : sample.working[i], channel(basis.at(3 * i + primary)));
                    }
                }
                const auto& patch = row.at(mallett ? "CAT02_patch" : "CAT16_patch");
                for (const bool decode : {false, true}) {
                    film.applyCctfDecoding = static_cast<int>(decode);
                    const auto& rgb = row.at(decode ? "code" : "linear");
                    evaluate(tag, {channel(rgb.at(4)), channel(rgb.at(5)), channel(rgb.at(6))});
                    for (std::size_t i = 0; i < 3; ++i) {
                        check_transfer(mallett ? sample.srgb[i] : sample.working[i], channel(patch.at(i)));
                    }
                }
            }
        }
    }

    using JuicerTests::ExposureChart;

    struct MeterBuffers {
        ExposureChart chart;
        JuicerCudaAutoExposurePartial partials[2]{};
        float weightsX[ExposureChart::kWidth]{};
        float weightsY[ExposureChart::kHeight]{};
        float basis[81][3]{};
        float illuminant[81]{};
        float sensitivity[3][81]{};
    };

    // Each patch uses the same codes as the staged OFX test. Meter the whole chart
    // before comparing either camera exposure, without film response or clipping.
    void observe_exposure(const JuicerCuda::AutoExposureSourceFormat& source, MeterBuffers* buffers, ExposureChart& chart) {
        JuicerCuda::AutoExposurePreviewDescriptor preview{};
        preview.sourceX2 = preview.meterX2 = preview.previewWidth = ExposureChart::kWidth;
        preview.sourceY2 = preview.meterY2 = preview.previewHeight = ExposureChart::kHeight;
        preview.method = Spektrafilm::AutoExposureMethod::CenterWeighted;
        JuicerCudaAutoExposureScratch scratch{};
        scratch.partialsA = &buffers->partials[0];
        scratch.partialsB = &buffers->partials[1];
        scratch.partialCapacity = 1;
        scratch.weightsX = buffers->weightsX;
        scratch.weightsY = buffers->weightsY;
        JuicerCuda::Failure failure;
        ASSERT_EQ(cudaMemcpy(&buffers->chart, &chart, sizeof(chart), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_TRUE(juicer_cuda_auto_exposure_meter_to_device(
            buffers->chart.rgb, ExposureChart::kWidth * sizeof(chart.rgb[0]), preview, source, scratch, {&buffers->chart.meterScale}, nullptr, failure))
            << failure.diagnostic;
        ASSERT_EQ(JuicerTests::launch_exposure_chart(source.filmRaw, source.reconstruction, &buffers->chart), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(&chart, &buffers->chart, sizeof(chart), cudaMemcpyDeviceToHost), cudaSuccess);
    }

    void check_exposure_pair(const ExposureChart& decoded, const ExposureChart& linear) {
        ASSERT_GT(linear.meterScale, 0.F);
        EXPECT_EQ(decoded.meterScale, linear.meterScale);
        double total = 0.0;
        double weightSum = 0.0;
        for (int i = 0; i < ExposureChart::kPixels; ++i) {
            SCOPED_TRACE(i);
            const double x = i % ExposureChart::kWidth - 0.5 * ExposureChart::kWidth;
            const int row = i / ExposureChart::kWidth;
            const double y = row - 0.5 * ExposureChart::kHeight;
            constexpr double kSigma = 0.2 * ExposureChart::kWidth;
            const double weight = std::exp(-(x * x + y * y) / (2.0 * kSigma * kSigma));
            weightSum += weight;
            for (int c = 0; c < 3; ++c) {
                const float raw = linear.raw[i][c];
                ASSERT_TRUE(std::isfinite(raw));
                total += weight * raw / 3.0;
                EXPECT_EQ(decoded.raw[i][c], raw);
                EXPECT_EQ(decoded.manual[i][c], linear.manual[i][c]);
                EXPECT_EQ(decoded.automatic[i][c], linear.automatic[i][c]);
                EXPECT_EQ(linear.manual[i][c], 0.5F * raw);
                EXPECT_EQ(linear.automatic[i][c], raw * (0.5F * linear.meterScale));
            }
        }
        ASSERT_GT(total, 0.0);
        // The meter targets mean raw 1. Its weights and per-pixel means are floats.
        EXPECT_NEAR(linear.meterScale, weightSum / total, 2e-6 * std::max(1.0, weightSum / total));
    }

    TEST_F(ColourTransforms, FilmRawAndCameraMeter) {
        const auto vectors = nlohmann::json::parse(std::ifstream(FJ_COLOUR_FIXTURE));
        MeterBuffers* buffers = nullptr;
        ASSERT_EQ(cudaMalloc(&buffers, sizeof(*buffers)), cudaSuccess);
        const std::unique_ptr<MeterBuffers, decltype(&cudaFree)> allocation(buffers, cudaFree);

        // Independent channel responses keep the Mallett integration sensitive to colour.
        MeterBuffers tables{};
        for (int i = 0; i < 81; ++i) {
            tables.basis[i][i % 3] = 1.F;
            tables.illuminant[i] = 1.F;
            tables.sensitivity[2 - i % 3][i] = 1.F / 27.F;
        }
        ASSERT_EQ(cudaMemcpy(buffers, &tables, sizeof(tables), cudaMemcpyHostToDevice), cudaSuccess);
        JuicerCuda::Failure failure;
        ASSERT_TRUE(juicer_cuda_auto_exposure_build_center_weight_tables(
            ExposureChart::kWidth, ExposureChart::kHeight, buffers->weightsX, buffers->weightsY, nullptr, failure))
            << failure.diagnostic;

        // A nonconstant table exercises both chromaticity coordinates of the three TC methods.
        constexpr std::size_t kExtent = JuicerCuda::kFilmTcLutExtent;
        std::vector<float> lut(kExtent * kExtent * 4);
        for (std::size_t i = 0; i < kExtent * kExtent; ++i) {
            const auto row = i / kExtent;
            lut[4 * i] = 0.25F + static_cast<float>(row) / kExtent;
            lut[4 * i + 1] = 0.5F + static_cast<float>(i % kExtent) / kExtent;
            lut[4 * i + 2] = 0.75F;
        }
        float* tc = nullptr;
        const auto bytes = lut.size() * sizeof(float);
        ASSERT_EQ(cudaMalloc(&tc, bytes), cudaSuccess);
        const std::unique_ptr<float, decltype(&cudaFree)> table(tc, cudaFree);
        ASSERT_EQ(cudaMemcpy(tc, lut.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);

        for (const int method : {JuicerCuda::kFilmRawMethodHanatos2025, JuicerCuda::kFilmRawMethodMallett2019, JuicerCuda::kFilmRawMethodArctic2026beta04, JuicerCuda::kFilmRawMethodAthanor2027}) {
            SCOPED_TRACE(method);
            JuicerCuda::AutoExposureSourceFormat source{};
            source.componentCount = 3;
            auto& config = source.filmRaw;
            config.rgbToRawMethod = method;
            config.applyInputChromaticAdapt = 1;
            auto& reconstruction = source.reconstruction;
            const bool mallett = method == JuicerCuda::kFilmRawMethodMallett2019;
            if (mallett) {
                reconstruction.mallettBasis = &buffers->basis[0][0];
                reconstruction.mallettBasisK = 81;
                reconstruction.tablesIllum = buffers->illuminant;
                reconstruction.tablesK = 81;
                reconstruction.sensB = {nullptr, buffers->sensitivity[0], 81, 0, 80};
                reconstruction.sensG = {nullptr, buffers->sensitivity[1], 81, 0, 80};
                reconstruction.sensR = {nullptr, buffers->sensitivity[2], 81, 0, 80};
            } else {
                reconstruction.filmTcLut = tc;
                reconstruction.filmTcLutExtent = JuicerCuda::kFilmTcLutExtent;
            }
            for (const auto& row : vectors.at("inputs")) {
                config.inputColorSpaceIndex = row.at("tag").get<int>();
                SCOPED_TRACE(config.inputColorSpaceIndex);
                for (std::size_t i = 0; i < 9; ++i) {
                    config.inputRGBToXYZ[i] = channel(row.at("matrix").at(i));
                    config.inputXYZAdapt[i] = channel(row.at(mallett ? "CAT02" : "CAT16").at(i));
                    config.xyzToLinearSrgb[i] = channel(vectors.at("xyz_to_srgb").at(i));
                }
                ExposureChart encoded{};
                ExposureChart linear{};
                for (int i = 0; i < ExposureChart::kPixels; ++i) {
                    for (int c = 0; c < 3; ++c) {
                        const auto patch = static_cast<std::size_t>(4 + (i % ExposureChart::kWidth + i / ExposureChart::kWidth + c) % 4);
                        encoded.rgb[i][c] = channel(row.at("code").at(patch));
                        linear.rgb[i][c] = channel(row.at("linear").at(patch));
                    }
                }
                config.applyCctfDecoding = 0;
                ASSERT_NO_FATAL_FAILURE(observe_exposure(source, buffers, linear));
                config.applyCctfDecoding = 1;
                ASSERT_NO_FATAL_FAILURE(observe_exposure(source, buffers, encoded));
                ASSERT_NO_FATAL_FAILURE(check_exposure_pair(encoded, linear));
            }
        }
    }

    TEST_F(ColourTransforms, AcesCctToeAndHighlights) {
        const auto vectors = nlohmann::json::parse(std::ifstream(FJ_COLOUR_FIXTURE));
        const auto ap1 = nlohmann::json::parse(std::ifstream(FJ_AP1_OUTPUT_FIXTURE));
        const auto& coefficients = ap1.at("cctf");
        encoding.cctf = {FJ_CCTF_ACESCCT, channel(coefficients.at(0)), channel(coefficients.at(1)), channel(coefficients.at(2)), channel(coefficients.at(3)), channel(coefficients.at(4)), channel(coefficients.at(5))};
        const auto& cases = vectors.at("acescct");
        ASSERT_EQ(cases.at("code").size(), 10U);
        for (std::size_t i = 0; i < 10; ++i) {
            const float linear = channel(cases.at("linear").at(i));
            const float code = channel(cases.at("code").at(i));
            evaluate(FJ_INPUT_ACESCCT, {linear, code, 0.0});
            check_transfer(sample.output[0], code);
            check_transfer(sample.decoded[1], linear);
            EXPECT_EQ(sample.error, 1 << 8);
        }
    }

    TEST_F(ColourTransforms, AcesCctEncodingKnee) {
        // Separate the two branches at the join so float rounding cannot hide a wrong comparison.
        constexpr float kCutoff = 0.0078125F;
        encoding.cctf = {FJ_CCTF_ACESCCT, 1.F, 0.F, 0.25F, 9.72F, 17.52F, kCutoff};
        evaluate(FJ_INPUT_DWG, {std::nextafter(kCutoff, 0.F), kCutoff, std::nextafter(kCutoff, 1.F)});
        EXPECT_EQ(sample.output[0], 0.25F);
        EXPECT_EQ(sample.output[1], 0.25F);
        check_transfer(sample.output[2], 0.155251145F);
    }

    TEST_F(ColourTransforms, EncodedRangeForEveryOutput) {
        const std::filesystem::path ap1(FJ_AP1_OUTPUT_FIXTURE);
        auto rows = nlohmann::json::parse(std::ifstream(ap1.parent_path() / "native.json")).at("entries");
        rows.push_back(nlohmann::json::parse(std::ifstream(ap1)));
        ASSERT_EQ(rows.size(), 10U);
        for (std::size_t tag = 0; tag < rows.size(); ++tag) {
            SCOPED_TRACE(tag);
            const auto& row = rows.at(tag);
            const auto& c = row.at("cctf");
            encoding.cctf = {row.at("kind").get<int>(), channel(c.at(0)), channel(c.at(1)), channel(c.at(2)), channel(c.at(3)), channel(c.at(4)), channel(c.at(5))};
            // Exceed the encoded range even for the two log curves.
            constexpr std::array<double, 3> kWedge{-0.01, 0.18, 1024.0};
            encoding.clip = false;
            evaluate(FJ_INPUT_DWG, kWedge);
            EXPECT_EQ(sample.error, 1 << 8);
            EXPECT_LT(sample.output[0], 0.F);
            EXPECT_GT(sample.output[1], 0.F);
            EXPECT_LT(sample.output[1], 1.F);
            EXPECT_GT(sample.output[2], 1.F);
            if (tag == FJ_OUTPUT_DWG_INTERMEDIATE) {
                check_transfer(sample.output[0], -0.01F * 10.44426855F);
                check_transfer(sample.output[1], 0.33604327F);
            }
            const float grey = sample.output[1];
            encoding.clip = true;
            evaluate(FJ_INPUT_DWG, kWedge);
            EXPECT_EQ(sample.error, 1 << 8);
            EXPECT_EQ(sample.output[0], 0.F);
            EXPECT_EQ(sample.output[1], grey);
            EXPECT_EQ(sample.output[2], 1.F);
        }
    }

    TEST_F(ColourTransforms, RangeAndOverflow) {
        for (const bool encode : {false, true}) {
            encoding.applyCctf = encode;
            for (const bool clip : {true, false}) {
                encoding.clip = clip;
                for (const double value : {0.125, static_cast<double>(std::numeric_limits<float>::max())}) {
                    evaluate(FJ_INPUT_DWG, {-value, 0.5, 4.0});
                    EXPECT_EQ(sample.output[0], clip ? 0.0 : -value);
                    EXPECT_EQ(sample.output[1], 0.5F);
                    EXPECT_EQ(sample.output[2], clip ? 1.0F : 4.0F);
                    EXPECT_EQ(sample.error, 1 << 8);
                }
                const float below = std::nextafter(0.0F, -1.0F);
                const float above = std::nextafter(1.0F, 2.0F);
                evaluate(FJ_INPUT_DWG, {below, above, std::nextafter(1.0F, 0.0F)});
                EXPECT_EQ(sample.output[0], clip ? 0.0F : below);
                EXPECT_EQ(sample.output[1], clip ? 1.0F : above);
                EXPECT_EQ(sample.output[2], std::nextafter(1.0F, 0.0F));
            }
            evaluate(FJ_INPUT_DWG, {0.5, std::numeric_limits<double>::max(), -1.0});
            EXPECT_EQ(sample.error, (1 << 8) | 1);
            for (const float channelValue : sample.output) {
                EXPECT_EQ(channelValue, 0.0F);
            }
            evaluate(FJ_INPUT_DWG, {1, 2, 4});
            EXPECT_EQ(sample.error, 1 << 8);
            EXPECT_EQ(sample.output[2], 4.0F);
        }
    }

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
