#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "Cuda/Film/FilmLaunchers.h"
#include "Cuda/JuicerCudaDeviceHelpers.cuh"

namespace {

    void require_cuda(cudaError_t status) {
        if (status != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }

    class DeviceFloats {
    public:
        explicit DeviceFloats(std::size_t count) : _count(count) {
            require_cuda(cudaMalloc(reinterpret_cast<void**>(&_data), count * sizeof(float)));
        }
        ~DeviceFloats() noexcept {
            const cudaError_t status = cudaFree(_data);
            if (status != cudaSuccess) {
                std::fprintf(stderr, "profile safety fixture cudaFree failed: %d\n", static_cast<int>(status));
                std::abort();
            }
        }
        DeviceFloats(const DeviceFloats&) = delete;
        DeviceFloats& operator=(const DeviceFloats&) = delete;

        [[nodiscard]] float* data() const noexcept {
            return _data;
        }
        void upload(std::span<const float> values) {
            if (values.size() != _count) {
                throw std::runtime_error("fixture upload count mismatch");
            }
            require_cuda(cudaMemcpy(_data, values.data(), _count * sizeof(float), cudaMemcpyHostToDevice));
        }
        [[nodiscard]] std::vector<float> download() const {
            std::vector<float> values(_count);
            require_cuda(cudaMemcpy(values.data(), _data, _count * sizeof(float), cudaMemcpyDeviceToHost));
            return values;
        }

    private:
        float* _data = nullptr;
        std::size_t _count;
    };

    // Historical 3b comparator only. Film no longer clamps infinite
    // exposure to an axis endpoint before multiplying by gamma.
    static __device__ __forceinline__ float previous_infinite_exposure(float logE, const JuicerCuda::DeviceCurveView& curve) {
        if (device_isfinite(logE) || isnan(logE)) {
            return logE;
        }
        const int begin = curve.domainBegin;
        const int end = curve.domainEnd;

        const float xmin = ldg_f(curve.x + begin);
        const float xmax = ldg_f(curve.x + end);
        if (!(xmax >= xmin)) {
            return logE;
        }
        return (logE > 0.0f) ? xmax : xmin;
    }

    __global__ void sample_curve_kernel(JuicerCuda::DeviceCurveView curve, const float* queries, float* out, int count) {
        const int index = static_cast<int>(threadIdx.x);
        if (index < count) {
            const float query = previous_infinite_exposure(queries[index], curve);
            out[index] = sample_density_at_logE_device(curve, query, 1.0f);
        }
    }

    struct CurveCase {
        std::span<const float> axis;
        std::span<const float> density;
        std::span<const float> queries;
        std::span<const float> expected;
    };

    void check_curve(const CurveCase& testCase) {
        DeviceFloats x(testCase.axis.size()), y(testCase.density.size()), query(testCase.queries.size()), out(testCase.queries.size());
        x.upload(testCase.axis);
        y.upload(testCase.density);
        query.upload(testCase.queries);
        const int count = static_cast<int>(testCase.axis.size());
        const JuicerCuda::DeviceCurveView curve{x.data(), y.data(), count, 0, count - 1};
        sample_curve_kernel<<<1, 32>>>(curve, query.data(), out.data(), static_cast<int>(testCase.queries.size()));
        require_cuda(cudaGetLastError());
        const auto actual = out.download();
        for (std::size_t sample = 0; sample < testCase.expected.size(); ++sample) {
            if (std::isnan(testCase.expected[sample])) {
                EXPECT_TRUE(std::isnan(actual[sample])) << sample;
            } else {
                EXPECT_EQ(actual[sample], testCase.expected[sample]) << sample;
            }
        }
    }

    TEST(ProfileCudaSafety, SingletonDuplicateAndInfiniteDomains) {
        require_cuda(cudaSetDevice(0));
        constexpr float kInf = std::numeric_limits<float>::infinity();
        constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
        // Defined endpoint/interpolation identities of the retained device operator.
        // Ordered infinite knots keep its nonfinite-denominator return of y0.
        check_curve({.axis = std::array{0.0f}, .density = std::array{5.0f}, .queries = std::array{-kInf, 0.0f, kInf, kNan}, .expected = std::array{5.0f, 5.0f, 5.0f, kNan}});
        check_curve({.axis = std::array{1.0f, 1.0f}, .density = std::array{5.0f, 7.0f}, .queries = std::array{0.0f, 1.0f, 2.0f}, .expected = std::array{5.0f, 5.0f, 7.0f}});
        check_curve({.axis = std::array{-kInf, -1.0f, 0.0f, 0.0f, 1.0f, kInf}, .density = std::array{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f}, .queries = std::array{-2.0f, -1.0f, 0.0f, 0.5f, 2.0f, -kInf, kInf, kNan}, .expected = std::array{0.0f, 1.0f, 3.0f, 3.5f, 4.0f, kNan, kNan, kNan}});
        std::vector<float> axis(257);
        for (std::size_t sample = 0; sample < axis.size(); ++sample) {
            axis[sample] = static_cast<float>(sample);
        }
        check_curve({.axis = axis, .density = axis, .queries = std::array{-kInf, 127.5f, kInf}, .expected = std::array{0.0f, 127.5f, 256.0f}});
    }

    __global__ void read_film_kernel(JuicerCuda::DeviceCurveView curve, const float* raw, float gamma, float* out, unsigned count) {
        const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < count) {
            const auto reading = JuicerCuda::read_finished_film(curve, raw[i], gamma);
            const float sanitized = previous_infinite_exposure(raw[i], curve);
            out[4 * i] = static_cast<float>(i);
            out[4 * i + 1] = reading.gradedLogExposure;
            out[4 * i + 2] = reading.density;
            out[4 * i + 3] = sample_density_at_logE_device(curve, sanitized, gamma);
        }
    }

    struct FilmBatch {
        std::span<const float> axis;
        std::span<const float> samples;
        std::span<const float> raw;
        float gamma = 1.0f;
        int begin = 0;
        int end = -1;
    };

    struct Reading {
        float graded;
        float density;
        float previous;
    };

    std::vector<Reading> read_film(const FilmBatch& batch) {
        DeviceFloats x(batch.axis.size()), y(batch.samples.size()), raw(batch.raw.size()), out(4 * batch.raw.size());
        x.upload(batch.axis);
        y.upload(batch.samples);
        raw.upload(batch.raw);
        // A missing store must not satisfy an expected NaN, including in the old sampler lane.
        require_cuda(cudaMemset(out.data(), 0xa5, 4 * batch.raw.size_bytes()));
        const int size = static_cast<int>(batch.axis.size());
        const JuicerCuda::DeviceCurveView curve{x.data(), y.data(), size, batch.begin, batch.end < 0 ? size - 1 : batch.end};
        const auto count = static_cast<unsigned>(batch.raw.size());
        read_film_kernel<<<(count + 127) / 128, 128>>>(curve, raw.data(), batch.gamma, out.data(), count);
        require_cuda(cudaGetLastError());
        const auto words = out.download();
        std::vector<Reading> readings;
        readings.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            if (words[4 * i] != static_cast<float>(i)) {
                throw std::runtime_error("missing film reading " + std::to_string(i));
            }
            readings.push_back({words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]});
        }
        return readings;
    }

    float decode_word(std::string_view word) {
        std::uint32_t bits = 0;
        const auto parsed = std::from_chars(word.data(), word.data() + word.size(), bits, 16);
        if (word.size() != 8 || parsed.ec != std::errc{} || parsed.ptr != word.data() + word.size()) {
            throw std::runtime_error("invalid film word");
        }
        return std::bit_cast<float>(bits);
    }

    std::vector<float> decode_words(const std::string& words) {
        std::vector<float> values;
        for (std::size_t i = 0; i < words.size(); i += 8) {
            values.push_back(decode_word(std::string_view(words).substr(i, 8)));
        }
        return values;
    }

    TEST(ProfileCudaSafety, FinishedFilmReference) {
        require_cuda(cudaSetDevice(0));
        using Json = nlohmann::json;
        const auto inputs = Json::parse(std::ifstream(JUICER_DIR_REFERENCE "/curves.json"));
        const auto reference = Json::parse(std::ifstream(JUICER_DIR_REFERENCE "/reader.json"));
        const auto& curves = reference.at("curves");
        const auto& grids = reference.at("grids");
        ASSERT_EQ(inputs.size(), 88U);
        ASSERT_EQ(curves.size(), inputs.size());
        ASSERT_EQ(grids.size(), 3U);
        std::set<std::pair<std::string, std::string>> keys;
        std::size_t readings = 0;
        std::size_t stored = 0;
        std::size_t shifted = 0;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto& input = inputs.at(i);
            const auto& curve = curves.at(i);
            const auto stock = input.at("stock").get<std::string>();
            const auto stops = input.at("stops").get<std::string>();
            SCOPED_TRACE(::testing::Message() << stock << " " << stops);
            ASSERT_TRUE(keys.emplace(stock, stops).second);
            ASSERT_EQ(curve.at("stock"), stock);
            ASSERT_EQ(curve.at("stops"), stops);
            const auto& grid = grids.at(curve.at("grid").get<std::size_t>());
            std::string axisWords;
            for (const auto& word : input.at("axis")) {
                axisWords += word.get<std::string>();
            }
            ASSERT_EQ(grid.at("axis"), axisWords);
            const auto axis = decode_words(axisWords);
            const auto positions = decode_words(grid.at("graded").get<std::string>());
            const auto cmy = decode_words(curve.at("cmy").get<std::string>());
            ASSERT_EQ(axis.size(), 256U);
            ASSERT_EQ(cmy.size(), 3 * positions.size());
            ASSERT_EQ(input.at("normalized").size(), 3 * axis.size());
            stored += cmy.size();
            constexpr std::array kGammas{0.05f, 0.5f, 1.0f, 1.375f, 4.0f};
            const auto& queries = grid.at("queries");
            ASSERT_EQ(queries.size(), kGammas.size());
            const auto targets = decode_words(queries.at(2).at("raw").get<std::string>());
            ASSERT_EQ(targets.size(), 1023U);
            for (std::size_t g = 0; g < kGammas.size(); ++g) {
                const auto& query = queries.at(g);
                const float gamma = decode_word(query.at("gamma").get<std::string>());
                ASSERT_EQ(gamma, kGammas[g]);
                const auto raw = decode_words(query.at("raw").get<std::string>());
                const auto indices = query.at("indices").get<std::vector<std::size_t>>();
                ASSERT_EQ(raw.size(), targets.size());
                ASSERT_EQ(indices.size(), raw.size());
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    std::vector<float> samples;
                    for (std::size_t j = channel; j < 3 * axis.size(); j += 3) {
                        samples.push_back(decode_word(input.at("normalized").at(j).get<std::string>()));
                    }
                    const auto actual = read_film({axis, samples, raw, gamma});
                    for (std::size_t j = 0; j < raw.size(); ++j) {
                        const auto& reading = actual.at(j);
                        const auto index = indices[j];
                        const auto expected = std::bit_cast<std::uint32_t>(cmy.at(3 * index + channel));
                        ASSERT_EQ(std::bit_cast<std::uint32_t>(reading.graded), std::bit_cast<std::uint32_t>(positions.at(index))) << gamma << " query " << j;
                        ASSERT_EQ(std::bit_cast<std::uint32_t>(reading.density), expected) << gamma << " channel " << channel << " query " << j;
                        ASSERT_EQ(std::bit_cast<std::uint32_t>(reading.previous), expected) << gamma << " channel " << channel << " query " << j;
                        shifted += channel == 0 && reading.graded != targets[j];
                        ++readings;
                    }
                }
            }
            std::printf("Finished film %s stops=%s matched 15345 density words\n", stock.c_str(), stops.c_str());
        }
        EXPECT_EQ(readings, 1'350'360U);
        EXPECT_EQ(stored, 312'438U);
        EXPECT_EQ(shifted, 26'542U);
    }

    TEST(ProfileCudaSafety, FinishedFilmExceptions) {
        require_cuda(cudaSetDevice(0));
        constexpr float kInf = std::numeric_limits<float>::infinity();
        constexpr std::array kAxis{0.0f, 1.0f, 2.0f};
        constexpr std::array kRamp{0.0f, 0.5f, 1.0f};
        const auto light = read_film({kAxis, kRamp, std::array{-kInf, 1.0f, 2.0f, 38.0f, kInf}, 0.5f});
        EXPECT_EQ(light[0].density, 0.0f);
        EXPECT_EQ(light[1].density, 0.25f);
        EXPECT_EQ(light[2].density, 0.5f);
        EXPECT_EQ(light[3].density, 1.0f);
        EXPECT_EQ(light[4].graded, kInf);
        EXPECT_EQ(light[4].density, light[3].density);
        EXPECT_EQ(light[4].previous, 0.5f);

        constexpr std::array kUnit{0.0f, 1.0f};
        const auto wide = read_film({std::array{-3e38f, 3e38f}, kUnit, std::array{0.0f}, 1.0f});
        EXPECT_EQ(wide[0].previous, 0.0f);
        EXPECT_EQ(wide[0].density, 0.5f);

        constexpr float kNear = -0x1p-26f;
        constexpr float kNeighbour = -0x1p-23f;
        constexpr std::array kAsymmetric{0.0f, 3 * 0x1p-24f, 1.0f + 3 * 0x1p-23f};
        const auto knot = read_film({std::array{-2.0f, -1.0f, 0.0f}, kAsymmetric, std::array{kNear, kNeighbour}, 1.0f});
        EXPECT_LT(knot[0].graded, 0.0f);
        EXPECT_EQ(knot[0].graded - (-1.0f), 1.0f);
        EXPECT_EQ(std::bit_cast<std::uint32_t>(knot[0].previous), 0x3f800004U);
        EXPECT_EQ(std::bit_cast<std::uint32_t>(knot[0].density), 0x3f800003U);
        EXPECT_EQ(knot[0].density, kAsymmetric.back());
        EXPECT_LT(knot[1].graded - (-1.0f), 1.0f);
        EXPECT_EQ(std::bit_cast<std::uint32_t>(knot[1].density), 0x3f800002U);
        EXPECT_EQ(knot[1].previous, knot[1].density);
    }

    TEST(ProfileCudaSafety, FinishedFilmDomains) {
        require_cuda(cudaSetDevice(0));
        constexpr float kInf = std::numeric_limits<float>::infinity();
        constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
        const auto check = [](const FilmBatch& batch, std::span<const float> expected) {
            const auto actual = read_film(batch);
            ASSERT_EQ(actual.size(), expected.size());
            for (std::size_t i = 0; i < actual.size(); ++i) {
                for (const float value : {actual[i].density, actual[i].previous}) {
                    if (std::isnan(expected[i])) {
                        EXPECT_TRUE(std::isnan(value)) << i;
                    } else {
                        EXPECT_EQ(std::bit_cast<std::uint32_t>(value), std::bit_cast<std::uint32_t>(expected[i])) << i;
                    }
                }
            }
        };
        check({std::array{1.0f}, std::array{0.5f}, std::array{-kInf, 1.0f, kInf, kNan}, 1.0f}, std::array{0.5f, 0.5f, 0.5f, kNan});
        check({std::array{1.0f, 1.0f}, std::array{5.0f, 7.0f}, std::array{0.0f, 1.0f, 2.0f}, 1.0f}, std::array{5.0f, 5.0f, 7.0f});
        check({std::array{-4.0f, 0.0f, 0.0f, 1.0f, 1.0f, 2.0f, 2.0f, 4.0f},
               std::array{9.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 9.0f},
               std::array{-1.0f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, kNan},
               1.0f,
               1,
               6},
              std::array{0.0f, 0.0f, 1.5f, 3.0f, 3.5f, 5.0f, 5.0f, kNan});
        check({std::array{-kInf, 0.0f, kInf}, std::array{2.0f, 3.0f, 5.0f}, std::array{-1.0f, 0.0f, 1.0f}, 1.0f}, std::array{2.0f, 3.0f, 3.0f});
        check({std::array{0.0f, 0x1p-148f}, std::array{0.0f, 1.0f}, std::array{0x1p-149f}, 1.0f}, std::array{0.5f});
    }

    void check_source_and_camera(const JuicerCuda::FilmDevelopPayload& film, const auto& check) {
        constexpr float kBright = std::numeric_limits<float>::max();
        constexpr std::array kSource{5.0f, 50.0f, 500.0f, 1e20f, 1e20f, 1e20f, kBright, kBright, kBright};
        DeviceFloats source(9), basis(9), light(3);
        source.upload(kSource);
        basis.upload(std::array{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f});
        light.upload(std::array{1.0f, 1.0f, 1.0f});
        JuicerCuda::FilmScanRunParams direct{};
        direct.width = 3;
        direct.height = 1;
        direct.src = source.data();
        direct.srcRowBytes = sizeof(kSource);
        direct.nComponents = 3;
        direct.filmRaw.rgbToRawMethod = JuicerCuda::kFilmRawMethodMallett2019;
        // The last finite RGB triplet overflows only at the production route correction.
        direct.filmExpose.routeCorrectionScale = 2.0f;
        auto& reconstruction = direct.filmExpose.reconstruction;
        reconstruction.mallettBasis = basis.data();
        reconstruction.mallettBasisK = reconstruction.tablesK = 3;
        reconstruction.tablesIllum = light.data();
        reconstruction.sensR = {nullptr, basis.data(), 3, 0, 2};
        reconstruction.sensG = {nullptr, basis.data() + 3, 3, 0, 2};
        reconstruction.sensB = {nullptr, basis.data() + 6, 3, 0, 2};
        direct.filmDevelop = film;
        const DeviceFloats red(3), green(3), blue(3), c(3), m(3), y(3);
        const JuicerCuda::CameraFilmLinearExposurePlanes planes{red.data(), green.data(), blue.data(), 3};
        require_cuda(juicer_cuda_camera_film_linear_exposure(&direct, planes, nullptr));
        ASSERT_EQ(red.download().back(), kBright);
        const auto clear = [&] {
            for (const auto* plane : {&c, &m, &y}) {
                require_cuda(cudaMemset(plane->data(), 0xff, 3 * sizeof(float)));
            }
        };
        const auto exercise = [&](const auto& run, const char* route) {
            SCOPED_TRACE(route);
            clear();
            require_cuda(juicer_cuda_capture_density(&run, c.data(), m.data(), y.data(), nullptr));
            check(c, m, y);
            SCOPED_TRACE("camera-linear");
            clear();
            require_cuda(juicer_cuda_capture_density_from_camera_film_linear(&run, planes, c.data(), m.data(), y.data(), nullptr));
            check(c, m, y);
        };
        exercise(direct, "Direct");
        exercise(JuicerCuda::PrintPipelineRunParams{direct, {}, {}}, "Print");
    }

    TEST(ProfileCudaSafety, SourceAndCameraReadFinishedFilmBeforeScanAndPrint) {
        require_cuda(cudaSetDevice(0));
        DeviceFloats axis(3), cyan(3), magenta(3), yellow(3);
        axis.upload(std::array{0.0f, 1.0f, 2.0f});
        cyan.upload(std::array{0.0f, 0.5f, 1.0f});
        magenta.upload(std::array{0.0f, 1.0f, 2.0f});
        yellow.upload(std::array{0.0f, 2.0f, 4.0f});
        JuicerCuda::FilmDevelopPayload film{};
        film.densR = {axis.data(), cyan.data(), 3, 0, 2};
        film.densG = {axis.data(), magenta.data(), 3, 0, 2};
        film.densB = {axis.data(), yellow.data(), 3, 0, 2};
        film.gammaFactorR = film.gammaFactorG = film.gammaFactorB = 0.5f;
        // Diagonal weights make grey and arriving shares identical for
        // every dye. Infinite log exposure still reaches the final knot.
        DeviceFloats shares(3), hold(std::size_t{4097} * 2);
        shares.upload(std::array{0.0f, 2.0f / 3.0f, 1.0f});
        require_cuda(cudaMemset(hold.data(), 0, 4097 * sizeof(double)));
        for (const bool active : {false, true}) {
            if (active) {
                film.dir.active = 1;
                for (int i = 0; i < 3; ++i) {
                    film.dir.weights[i][i] = 1;
                    film.dir.shares[i] = shares.data();
                    film.dir.hold[i] = reinterpret_cast<const double*>(hold.data());
                }
            }
            check_source_and_camera(film, [](const DeviceFloats& c, const DeviceFloats& m, const DeviceFloats& y) {
                constexpr float last = 1.0f;
                EXPECT_EQ(c.download(), (std::vector{0.25f, 1.0f, last}));
                EXPECT_EQ(m.download(), (std::vector{1.0f, 2.0f, 2 * last}));
                EXPECT_EQ(y.download(), (std::vector{3.0f, 4.0f, 4 * last}));
            });
        }
    }

    TEST(ProfileCudaSafety, PositiveInfinityWithNegativeUpperKnot) {
        require_cuda(cudaSetDevice(0));
        constexpr int kRows = 74;
        constexpr float kGamma = 4.0f;
        constexpr std::array kExpected{0x3e21c1c5U, 0x3e52d052U, 0x3e94f76bU};
        const auto inputs = nlohmann::json::parse(std::ifstream(JUICER_DIR_REFERENCE "/curves.json"));
        const auto portra = std::find_if(inputs.begin(), inputs.end(), [](const nlohmann::json& curve) {
            return curve.at("stock") == "kodak_portra_400" && curve.at("stops") == "0000000000000000";
        });
        ASSERT_NE(portra, inputs.end());
        std::array<float, kRows> axis{};
        std::array<std::array<float, kRows>, 3> samples{};
        for (std::size_t row = 0; row < axis.size(); ++row) {
            axis[row] = decode_word(portra->at("axis").at(row).get<std::string>());
            for (std::size_t channel = 0; channel < samples.size(); ++channel) {
                samples[channel][row] = decode_word(portra->at("normalized").at(3 * row + channel).get<std::string>());
            }
        }
        // Replacing positive infinity before gamma used to carry the upper knot below the first.
        ASSERT_TRUE(std::isfinite(axis.back()));
        ASSERT_LT(axis.back() * kGamma, axis.front());
        for (std::size_t channel = 0; channel < samples.size(); ++channel) {
            SCOPED_TRACE(channel);
            const auto actual = read_film({axis, samples[channel], std::array{std::numeric_limits<float>::infinity()}, kGamma});
            EXPECT_EQ(std::bit_cast<std::uint32_t>(actual[0].previous), 0U);
            EXPECT_EQ(std::bit_cast<std::uint32_t>(actual[0].graded), 0x7f800000U);
            EXPECT_EQ(std::bit_cast<std::uint32_t>(actual[0].density), kExpected[channel]);
        }

        DeviceFloats x(kRows), cyan(kRows), magenta(kRows), yellow(kRows);
        x.upload(axis);
        cyan.upload(samples[0]);
        magenta.upload(samples[1]);
        yellow.upload(samples[2]);
        JuicerCuda::FilmDevelopPayload film{};
        film.densR = {x.data(), cyan.data(), kRows, 0, kRows - 1};
        film.densG = {x.data(), magenta.data(), kRows, 0, kRows - 1};
        film.densB = {x.data(), yellow.data(), kRows, 0, kRows - 1};
        film.gammaFactorR = film.gammaFactorG = film.gammaFactorB = kGamma;
        check_source_and_camera(film, [&](const DeviceFloats& c, const DeviceFloats& m, const DeviceFloats& y) {
            EXPECT_EQ(std::bit_cast<std::uint32_t>(c.download()[2]), kExpected[0]);
            EXPECT_EQ(std::bit_cast<std::uint32_t>(m.download()[2]), kExpected[1]);
            EXPECT_EQ(std::bit_cast<std::uint32_t>(y.download()[2]), kExpected[2]);
        });
    }

    TEST(ProfileCudaSafety, PositiveInfinityWithInfiniteKnots) {
        require_cuda(cudaSetDevice(0));
        constexpr float kInf = std::numeric_limits<float>::infinity();
        constexpr std::array kExpected{0x3ffed8e4U, 0x3fe5f794U, 0x400a7ab8U};
        const auto profile = nlohmann::json::parse(std::ifstream(JUICER_DIR_REFERENCE "/../../../rust/film-juicer-core/tests/fixtures/film/dir/synthetic/infinities/profiles/kodak_portra_400.json"));
        const auto& data = profile.at("data");
        const auto axis = data.at("log_exposure").get<std::array<float, 2>>();
        ASSERT_EQ(axis, (std::array{-kInf, kInf}));
        const auto& amplitudes = data.at("density_curves_model").at("amplitudes");
        for (std::size_t channel = 0; channel < kExpected.size(); ++channel) {
            SCOPED_TRACE(channel);
            // At ordered infinities each negative layer contributes zero, then its full amplitude.
            const auto layers = amplitudes.at(channel).get<std::array<float, 3>>();
            const std::array samples{0.0f, layers[0] + layers[1] + layers[2]};
            const auto actual = read_film({axis, samples, std::array{kInf}, 1.0f});
            EXPECT_TRUE(std::isnan(actual[0].previous));
            EXPECT_EQ(std::bit_cast<std::uint32_t>(actual[0].graded), 0x7f800000U);
            EXPECT_EQ(std::bit_cast<std::uint32_t>(actual[0].density), kExpected[channel]);
        }
    }

    __global__ void coordinate_kernel(const float* normalized, float* out) {
        const int index = static_cast<int>(threadIdx.x);
        if (index < 9) {
            int base = 0;
            float fraction = 0.0f;
            film_tc_cubic_coordinate_device(normalized[index], 192, base, fraction);
            const auto offset = static_cast<std::size_t>(index) * 2u;
            out[offset] = static_cast<float>(base);
            out[offset + 1] = fraction;
        }
    }

    TEST(ProfileCudaSafety, ClampsBeforeFloatToIndexConversion) {
        require_cuda(cudaSetDevice(0));
        const std::array normalized{std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), -1.0f, 0.0f, 0.5f, 1.0f};
        DeviceFloats input(normalized.size()), output(normalized.size() * 2u);
        input.upload(normalized);
        coordinate_kernel<<<1, 32>>>(input.data(), output.data());
        require_cuda(cudaGetLastError());
        const auto actual = output.download();
        constexpr std::array<float, 9> kFilmBase{0, 0, 190, 0, 190, 0, 0, 95, 190};
        constexpr std::array<float, 9> kFilmFraction{0, 0, 1, 0, 1, 0, 0, 0.5f, 1};
        for (std::size_t sample = 0; sample < normalized.size(); ++sample) {
            EXPECT_EQ(actual[sample * 2], kFilmBase[sample]);
            EXPECT_EQ(actual[sample * 2 + 1], kFilmFraction[sample]);
        }
    }

    __global__ void lut_kernel(const float* filmLut, float* out) {
        const float xyz[3] = {1.0f, 1.0f, 1.0f};
        film_tc_layer_exposures_device(xyz, filmLut, 192, out);
    }

    TEST(ProfileCudaSafety, NonfiniteLutContentsAndNarrowingCoordinatesUseRealConsumers) {
        require_cuda(cudaSetDevice(0));
        std::vector<float> filmLut(std::size_t{192} * 192u * 4u, std::numeric_limits<float>::infinity());
        for (std::size_t sample = 0; sample < filmLut.size(); sample += 8) {
            filmLut[sample] = std::numeric_limits<float>::quiet_NaN();
        }
        DeviceFloats film(filmLut.size()), output(3);
        film.upload(filmLut);
        lut_kernel<<<1, 1>>>(film.data(), output.data());
        require_cuda(cudaGetLastError());
        const auto actual = output.download();
        // Film's existing computed-sample sanitation returns zero.
        for (std::size_t channel = 0; channel < 3; ++channel) {
            EXPECT_EQ(actual[channel], 0.0f);
        }
    }

    TEST(ProfileCudaSafety, DirectAndPrintDevelopmentUseVariableAndDuplicateAxes) {
        require_cuda(cudaSetDevice(0));
        // Actual production launchers consume the same C/M/Y device curves.
        // Powers of ten fall outside these domains; endpoints give exact values.
        for (const int count : {1, 17, 257}) {
            std::vector<float> axis(static_cast<std::size_t>(count), 0.0f);
            std::vector<float> density(static_cast<std::size_t>(count), 2.0f);
            axis.back() = count == 1 ? 0.0f : 1.0f;
            density.back() = count == 1 ? 2.0f : 4.0f;
            DeviceFloats x(axis.size()), yC(density.size()), yM(density.size()), yY(density.size()), red(2), green(2), blue(2), c(2), m(2), yellow(2);
            x.upload(axis);
            yC.upload(density);
            for (float& value : density) {
                value *= 2.0f;
            }
            yM.upload(density);
            for (float& value : density) {
                value *= 2.0f;
            }
            yY.upload(density);
            for (DeviceFloats* plane : {&red, &green, &blue}) {
                plane->upload(std::array{0.0f, 1000.0f});
            }
            const JuicerCuda::CameraFilmLinearExposurePlanes planes{red.data(), green.data(), blue.data(), 2};
            JuicerCuda::FilmScanRunParams direct{};
            direct.width = 2;
            direct.height = 1;
            direct.filmDevelop.densR = {x.data(), yC.data(), count, 0, count - 1};
            direct.filmDevelop.densG = {x.data(), yM.data(), count, 0, count - 1};
            direct.filmDevelop.densB = {x.data(), yY.data(), count, 0, count - 1};
            JuicerCuda::PrintPipelineRunParams print{};
            print.width = 2;
            print.height = 1;
            print.filmDevelop = direct.filmDevelop;
            for (const bool printRoute : {false, true}) {
                const auto status = printRoute ? juicer_cuda_capture_density_from_camera_film_linear(&print, planes, c.data(), m.data(), yellow.data(), nullptr)
                                               : juicer_cuda_capture_density_from_camera_film_linear(&direct, planes, c.data(), m.data(), yellow.data(), nullptr);
                require_cuda(status);
                float channelScale = 1.0f;
                for (const DeviceFloats* output : {&c, &m, &yellow}) {
                    const auto actual = output->download();
                    EXPECT_EQ(actual[0], 2.0f * channelScale) << count << " print=" << printRoute;
                    EXPECT_EQ(actual[1], (count == 1 ? 2.0f : 4.0f) * channelScale) << count << " print=" << printRoute;
                    channelScale *= 2.0f;
                }
            }
        }
    }

} // namespace
