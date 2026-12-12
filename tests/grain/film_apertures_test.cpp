#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "Cuda/JuicerCudaGrainV2Stage.h"
#include "Cuda/ResourceManager/JuicerCudaResourceManager.h"
#include "Hash.h"
#include "film_oracle.h"
#include "juicer_cuda_api.h"
#include "juicer_cuda_prepared.h"

namespace {
    namespace Film = JuicerCuda::GrainV2;
    constexpr std::uint32_t kSeed = 1764135136U;
    constexpr std::uint32_t kNextSeed = 195565897U;
    constexpr float kFraction = 0.375F;
    constexpr std::array kNet{0.15F, 0.40F, 0.8F};
    constexpr std::array kPositiveNet{0.25F, 2.F, 1.F};
    constexpr std::array kIdentity{1.F, 0.F, 0.F, 0.F, 1.F, 0.F, 0.F, 0.F, 1.F};
    constexpr float kCanary = -99.F;

    enum class CapturePolarity : std::uint8_t {
        Negative,
        Positive
    };

    struct Aperture {
        std::string name;
        bool print = false;
        std::array<double, 4> canonical{};
        std::array<int, 4> bounds{};
        std::array<double, 2> scale{};
        bool integrated = false;
        float samplePitch = 0.F;
        std::array<double, 2> extent{};
        std::array<double, 2> step{};
        std::array<double, 2> origin{};
        std::array<int, 4> border{};
    };

    template <typename T, std::size_t N>
    void read_array(std::istream& stream, std::array<T, N>& values) {
        for (auto& value : values) {
            stream >> value;
        }
    }

    std::array<double, 2> aperture_edges(const Aperture& row, std::size_t axis, int pixel) {
        const auto low = std::floor(row.canonical[axis]);
        const auto high = std::ceil(row.canonical[axis + 2]);
        const auto index = pixel + row.bounds[axis];
        return {std::clamp(index / row.scale[axis], low, high) - low,
                std::clamp((index + 1.) / row.scale[axis], low, high) - low};
    }

    double oracle_delta(const GrainPrototype::FilmBank& bank, int x, int y, int channel, float lookupNet) {
        const auto sample = [&](std::uint32_t seed) {
            return GrainPrototype::evaluate_sample(bank, {bank.tables.footprint, x, y, seed, channel, lookupNet, true}).delta;
        };
        const auto time = static_cast<double>(kFraction);
        return ((1. - time) * sample(kSeed) + time * sample(kNextSeed)) / std::hypot(1. - time, time);
    }

    double expected_delta(const GrainPrototype::FilmBank& bank, const Aperture& row, int x, int y, int channel, float lookupNet) {
        if (!row.integrated) {
            const auto [left, top, right, bottom] = row.border;
            if (x < left || y < top || x >= row.bounds[2] - row.bounds[0] - right ||
                y >= row.bounds[3] - row.bounds[1] - bottom) {
                return 0.;
            }
            return oracle_delta(bank, x - left, y - top, channel, lookupNet);
        }
        const auto [left, right] = aperture_edges(row, 0, x);
        const auto [top, bottom] = aperture_edges(row, 1, y);
        double light = 0.;
        for (int iy = static_cast<int>(top); iy < static_cast<int>(std::ceil(bottom)); ++iy) {
            for (int ix = static_cast<int>(left); ix < static_cast<int>(std::ceil(right)); ++ix) {
                const double area = (std::min(bottom, iy + 1.) - std::max(top, static_cast<double>(iy))) *
                                    (std::min(right, ix + 1.) - std::max(left, static_cast<double>(ix)));
                light += area * std::pow(10., -oracle_delta(bank, ix, iy, channel, lookupNet));
            }
        }
        return -std::log10(light / ((bottom - top) * (right - left)));
    }

    FjFilmGrain wire(const Aperture& row, const GrainPrototype::FilmBank& bank, std::uint64_t bankHash) {
        FjFilmGrain input{};
        input.bank_hash = bankHash;
        input.sums = {bank.sums.data(), bank.sums.size()};
        input.seed = kSeed;
        input.next_seed = kNextSeed;
        input.pitch = 37.5F;
        input.temporal_fraction = kFraction;
        input.gain = 1.F;
        input.chroma_fraction = 1.F;
        input.sample_pitch = row.samplePitch;
        std::ranges::copy(row.extent, input.sample_extent);
        std::ranges::copy(row.step, input.sample_step);
        std::ranges::copy(row.origin, input.sample_origin);
        std::ranges::transform(row.border, input.calibrated_border, [](int value) {
            return static_cast<std::uint8_t>(value);
        });
        for (int record = 0; record < Film::kRecords; ++record) {
            const auto& source = bank.tables.records[record];
            auto& output = input.records[record];
            output.minimum_gross = source.minimumGross;
            output.maximum_gross = source.maximumGross;
            output.offset = source.offset;
            for (int level = 0; level < Film::kLevels; ++level) {
                output.mean_light[level] = source.levels[level].meanLight;
                output.mean_density[level] = source.levels[level].meanDensity;
                output.correlation[level] = source.levels[level].correlation;
            }
        }
        return input;
    }

    template <std::size_t N>
    FjFloatSpan span(const std::array<float, N>& values) {
        return {values.data(), N};
    }

    struct CaptureInputs {
        std::array<float, 81> cyan{1.F}, magenta{0.F, 1.F}, yellow{0.F, 0.F, 1.F}, zero{};
        std::array<float, 81> light{};
        std::array<float, 243> camera{}, dyes{};
        std::array<float, 2> axis{-6.F, 6.F};
        std::array<float, 6> film;
        // The three separated spectral lanes give paper log exposure -filmDensity.
        std::array<float, 6> paper{0.F, 0.F, 0.F, 1.5F, 1.5F, 1.5F};

        explicit CaptureInputs(const std::array<float, 3>& net) : film{net[0], net[1], net[2], net[0], net[1], net[2]} {
            light.fill(1.F);
            camera.fill(1.F);
            dyes[0] = dyes[4] = dyes[8] = 1.F;
        }

        [[nodiscard]] FjPreparedHostData prepare(const Aperture& row, const FjFilmGrain& grain, FjAutoExposure meter, CapturePolarity polarity) const {
            FjPreparedHostData value{};
            const bool positive = polarity == CapturePolarity::Positive;
            if (positive) {
                value.route = row.print ? FJ_ROUTE_POSITIVE_PRINT : FJ_ROUTE_POSITIVE_DIRECT;
            } else {
                value.route = row.print ? FJ_ROUTE_NEGATIVE_PRINT : FJ_ROUTE_NEGATIVE_DIRECT;
            }
            value.capture_polarity = positive ? FJ_POLARITY_POSITIVE : FJ_POLARITY_NEGATIVE;
            value.film_profile_key = {"grain-v2-density-oracle", 23};
            value.film_profile_asset_version = 1;
            value.recipe_hash = 2 + value.route;
            value.film_exposure.input_color_space = FJ_INPUT_SRGB_REC709;
            value.film_exposure.method = FJ_RAW_MALLETT_2019;
            value.film_exposure.route_correction_scale = 1.F;
            value.film_exposure.mallett_green_midgray_scale = 1.F;
            std::ranges::copy(kIdentity, value.film_exposure.input_rgb_to_xyz);
            std::ranges::copy(kIdentity, value.film_exposure.input_xyz_adapt);
            std::ranges::copy(kIdentity, value.film_exposure.xyz_to_linear_srgb);
            value.film_exposure.sensitivity_rgb = span(camera);
            value.film_exposure.mallett_basis = span(camera);
            value.film_exposure.mallett_illuminant = span(light);
            value.film_exposure.sensitivity_hash = 4;
            value.film_development.log_exposure = span(axis);
            value.film_development.density_rgb = span(film);
            std::ranges::fill(value.film_development.gamma_rgb, 1.F);
            value.film_development.density_curves_hash = 5;
            value.film_development.hash = 6;
            value.scanner_spectra = {span(yellow), span(magenta), span(cyan), span(cyan), span(magenta), span(yellow), row.print ? span(zero) : FjFloatSpan{}, 1.F};
            value.scanner_correction = {0, 1.F, 0.F, 1.F};
            value.output_color.flags = FJ_COLOR_INPUT_IS_OUTPUT_SPACE;
            value.output_color.encoding.schema = FJ_OUTPUT_ENCODING_SCHEMA;
            std::ranges::copy(kIdentity, value.output_color.cat02);
            std::ranges::copy(kIdentity, value.output_color.xyz_to_rgb);
            std::ranges::fill(value.output_color.illuminant_xyz, 1.F);
            if (row.print) {
                value.print_profile_key = {"separated-paper", 15};
                value.print_profile_asset_version = 1;
                value.print.film_density_cmy = span(dyes);
                value.print.film_base_density = span(zero);
                value.print.sensitivity_cmy = span(dyes);
                value.print.log_exposure = span(axis);
                value.print.density_cmy = span(paper);
                value.print.main_illuminant = span(light);
                value.print.normalizer = 1.F;
                value.print.exposure = 1.F;
                value.print.film_density_hash = 7;
                value.print.profile_tables_hash = 8;
                value.print.main_illuminant_hash = 9;
            }
            value.auto_exposure = meter;
            value.film_grain = &grain;
            return value;
        }
    };

    void check_production_apertures(const char* bankDir, const char* tableDir, std::uint64_t bankHash, CapturePolarity polarity = CapturePolarity::Negative) {
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        const auto destroyOwner = [](FjCuda* cuda) {
            EXPECT_EQ(fj_cuda_destroy(cuda, nullptr).category, FJ_STATUS_SUCCESS);
        };
        FjCuda* rawOwner = nullptr;
        ASSERT_EQ(fj_cuda_create(&rawOwner, nullptr).category, FJ_STATUS_SUCCESS);
        const std::unique_ptr<FjCuda, decltype(destroyOwner)> owner(rawOwner, destroyOwner);
        cudaStream_t rawStream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&rawStream, cudaStreamNonBlocking), cudaSuccess);
        const auto destroyStream = [](cudaStream_t stream) {
            (void)cudaStreamDestroy(stream);
        };
        const std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(destroyStream)> stream(rawStream, destroyStream);

        const auto calibrated = GrainPrototype::read_film_bank(bankDir, 37.5F, tableDir);
        const auto full = GrainPrototype::read_film_bank(bankDir, 9.375F, tableDir);
        std::ifstream input(JUICER_GRAIN_APERTURE_WIRE);
        std::string schema;
        ASSERT_TRUE(static_cast<bool>(input >> schema));
        ASSERT_EQ(schema, "film-aperture-geometry-v1");
        const bool positive = polarity == CapturePolarity::Positive;
        const auto& net = positive ? kPositiveNet : kNet;
        const CaptureInputs inputs(net);
        std::vector<float> beforeCutoff;
        std::size_t cases = 0;
        for (Aperture row; input >> row.name; ++cases) {
            SCOPED_TRACE(row.name);
            input >> row.print;
            read_array(input, row.canonical);
            read_array(input, row.bounds);
            read_array(input, row.scale);
            input >> row.integrated >> row.samplePitch;
            read_array(input, row.extent);
            read_array(input, row.step);
            read_array(input, row.origin);
            ASSERT_TRUE(static_cast<bool>(input));
            std::string trailing;
            std::getline(input, trailing);
            if (!trailing.empty()) {
                std::istringstream tail(trailing);
                read_array(tail, row.border);
                ASSERT_TRUE(static_cast<bool>(tail));
            }
            const int width = row.bounds[2] - row.bounds[0];
            const int height = row.bounds[3] - row.bounds[1];
            const auto pitch = static_cast<std::size_t>(width) * 4 + 5;
            const auto words = pitch * height;
            const auto& bank = row.integrated ? full : calibrated;
            const auto descriptor = wire(row, bank, bankHash);
            constexpr float sourceWord = 0.18F;
            const std::vector<float> source(words, sourceWord);
            std::vector<float> host(words + 2, kCanary);
            float* raw = nullptr;
            const auto bytes = words * sizeof(float);
            const auto guardedBytes = host.size() * sizeof(float);
            ASSERT_EQ(cudaMalloc(&raw, bytes + guardedBytes), cudaSuccess);
            const auto deviceFree = [](float* data) {
                (void)cudaFree(data);
            };
            const std::unique_ptr<float, decltype(deviceFree)> device(raw, deviceFree);
            auto* guarded = raw + words;
            ASSERT_EQ(cudaMemcpyAsync(raw, source.data(), bytes, cudaMemcpyHostToDevice, rawStream), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(guarded, host.data(), guardedBytes, cudaMemcpyHostToDevice, rawStream), cudaSuccess);

            const auto [x1, y1, x2, y2] = row.bounds;
            const FjRect bounds{x1, y1, x2, y2};
            FjFrame frame{};
            const auto rowBytes = static_cast<std::ptrdiff_t>(pitch * sizeof(float));
            frame.source = {reinterpret_cast<std::uintptr_t>(raw), bounds, rowBytes, FJ_COMPONENTS_RGBA, FJ_DEPTH_FLOAT32};
            frame.destination = {reinterpret_cast<std::uintptr_t>(guarded + 1), bounds, frame.source.row_bytes, FJ_COMPONENTS_RGBA, FJ_DEPTH_FLOAT32};
            frame.render_window = frame.full_frame_extent = bounds;
            frame.pixel_size_um = 37.5F;
            frame.time_frames = 37.375;
            frame.frame_rate = 24.;
            frame.stream = reinterpret_cast<std::uintptr_t>(rawStream);
            frame.flags = FJ_FRAME_STREAM_PRESENT;
            const auto preview = JuicerCuda::make_auto_exposure_preview_descriptor({x1, y1, x2, y2}, {x1, y1, x2, y2}, {});
            const FjAutoExposure meter{bounds, bounds, preview.previewWidth, preview.previewHeight, 0, preview.hash};
            const auto prepared = inputs.prepare(row, descriptor, meter, polarity);
            FjCudaContext context{};
            std::array<char, 1024> text{};
            FjErrorBuffer error{text.data(), text.size(), 0};
            ASSERT_EQ(fj_cuda_inspect(owner.get(), &frame, &context, &error).category, FJ_STATUS_SUCCESS) << text.data();
            const auto render = [&](const FjPreparedHostData& state, std::uint64_t request, std::vector<float>& pixels) {
                const auto binding = Hash::hash_uint64_values({JuicerCuda::spectral_binding_digest(state), 0});
                const auto keys = JuicerCuda::ResourceManager::make_key_digests(state.recipe_hash, 0, binding, meter.hash);
                const FjSubmission submission{1, 37, request, keys.uploadCoreHash, keys.dirHash, keys.scannerHash, keys.autoExposureHash};
                ASSERT_EQ(fj_cuda_render(owner.get(), &context, &frame, &submission, &state, nullptr, {}, &error).status.category,
                          FJ_STATUS_SUCCESS)
                    << text.data();
                ASSERT_EQ(cudaMemcpyAsync(pixels.data(), guarded, guardedBytes, cudaMemcpyDeviceToHost, rawStream), cudaSuccess);
                ASSERT_EQ(cudaStreamSynchronize(rawStream), cudaSuccess);
            };
            const auto request = cases * 3 + 1;
            std::vector<float> clean;
            if (positive) {
                auto off = prepared;
                off.film_grain = nullptr;
                off.recipe_hash += 8;
                clean.resize(host.size());
                ASSERT_NO_FATAL_FAILURE(render(off, request, clean));
                std::vector<float> first(host.size());
                ASSERT_NO_FATAL_FAILURE(render(prepared, request + 1, first));
                EXPECT_NE(first, clean);
                ASSERT_NO_FATAL_FAILURE(render(prepared, request + 2, host));
                EXPECT_EQ(host, first);
            } else {
                ASSERT_NO_FATAL_FAILURE(render(prepared, request, host));
            }
            EXPECT_EQ(host.front(), kCanary);
            EXPECT_EQ(host.back(), kCanary);
            bool changed = false;
            for (int y = 0; y < height; ++y) {
                const auto line = std::span(host).subspan(1 + static_cast<std::size_t>(y) * pitch, pitch);
                for (int x = 0; x < width; ++x) {
                    EXPECT_EQ(line[static_cast<std::size_t>(x) * 4 + 3], sourceWord);
                }
                for (const auto value : line.subspan(static_cast<std::size_t>(width) * 4)) {
                    EXPECT_EQ(value, kCanary);
                }
            }
            for (int channel = 0; channel < 3; ++channel) {
                // The raw-bank oracle adds the offset before normalizing the lookup.
                const auto& record = bank.tables.records[channel];
                const float lookupNet = positive ? (record.maximumGross - net[channel]) - record.offset : net[channel];
                const auto film_density = [&](float transmission) {
                    const double scannerDensity = -std::log10(static_cast<double>(transmission) - 1e-10);
                    return row.print ? (0.75 - scannerDensity) * 8. : scannerDensity;
                };
                for (int y = 0; y < height; ++y) {
                    for (const int x : {0, 1, 3, 127, 255, width - 1}) {
                        const auto index = 1 + static_cast<std::size_t>(y) * pitch + 4 * static_cast<std::size_t>(x) + channel;
                        const double cleanDensity = positive ? film_density(clean[index]) : net[channel];
                        const double actual = film_density(host[index]) - cleanDensity;
                        if (positive) {
                            EXPECT_NEAR(cleanDensity, net[channel], 5e-5);
                        }
                        EXPECT_NEAR(actual, expected_delta(bank, row, x, y, channel, lookupNet), 5e-5)
                            << "physical net " << net[channel] << ", raw lookup net " << lookupNet
                            << ", record " << channel << ", pixel " << x << ',' << y;
                        changed |= std::abs(actual) > 5e-5;
                    }
                }
            }
            EXPECT_TRUE(changed);
            if (row.name == "cutoff-print") {
                beforeCutoff = host;
            } else if (row.name == "above-print") {
                EXPECT_NE(host, beforeCutoff);
            } else if (row.name == "restored-print") {
                EXPECT_EQ(host, beforeCutoff);
            }
        }
        EXPECT_EQ(cases, 8U);
    }

    TEST(GrainV2Apertures, ProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_TEST_BANK, JUICER_GRAIN_TEST_TABLES, 1);
    }

    TEST(GrainV2Apertures, CalibratedRasterCrossesTwoRowGridLimit) {
        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        constexpr int twoRowGridHeight = 2 * 65535;
        constexpr int tallHeight = twoRowGridHeight + 1;
        constexpr std::size_t bankBytes = std::size_t{Film::kRecords} * Film::kLevels *
                                          Film::kTileSide * Film::kTileSide * sizeof(Film::FilmQuad);
        constexpr std::size_t planeBytes = tallHeight * sizeof(float);
        const auto freeDevice = [](void* data) {
            EXPECT_EQ(cudaFree(data), cudaSuccess);
        };
        Film::FilmQuad* bank = nullptr;
        ASSERT_EQ(cudaMalloc(&bank, bankBytes), cudaSuccess);
        const std::unique_ptr<Film::FilmQuad, decltype(freeDevice)> bankOwner(bank, freeDevice);
        ASSERT_EQ(cudaMemset(bank, 0, bankBytes), cudaSuccess);
        float* density = nullptr;
        ASSERT_EQ(cudaMalloc(&density, Film::kRecords * planeBytes), cudaSuccess);
        const std::unique_ptr<float, decltype(freeDevice)> densityOwner(density, freeDevice);
        auto* const magenta = density + tallHeight;
        const Film::FilmPlanes planes{density, magenta, magenta + tallHeight};
        Film::FilmTables tables{};
        tables.footprint = 1.F;
        for (auto& record : tables.records) {
            record.maximumGross = 1.F;
            std::ranges::fill(record.levels, Film::FilmLevel{1.F, -1.F, 1.F});
        }
        Film::FilmFrame frame{};
        frame.width = frame.stride = 1;
        frame.pitch = tables.footprint;
        for (const int height : {twoRowGridHeight, tallHeight}) {
            SCOPED_TRACE(height);
            frame.height = height;
            ASSERT_EQ(cudaMemset(density, 0, Film::kRecords * planeBytes), cudaSuccess);
            ASSERT_EQ(Film::apply(bank, tables, frame, planes, nullptr), cudaSuccess);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            for (const auto* plane : {planes.cyan, planes.magenta, planes.yellow}) {
                float last = 0.F;
                ASSERT_EQ(cudaMemcpy(&last, plane + height - 1, sizeof(last), cudaMemcpyDeviceToHost), cudaSuccess);
                EXPECT_GT(last, 0.F);
            }
        }
    }

    TEST(GrainV2Apertures, GoldProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_GOLD_BANK, JUICER_GRAIN_GOLD_REFERENCE, 2);
    }

    TEST(GrainV2Apertures, EktarProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_EKTAR_BANK, JUICER_GRAIN_EKTAR_REFERENCE, 3);
    }

    TEST(GrainV2Apertures, C200ProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_C200_BANK, JUICER_GRAIN_C200_REFERENCE, 4);
    }

    TEST(GrainV2Apertures, Pro400HProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_PRO_400H_BANK, JUICER_GRAIN_PRO_400H_REFERENCE, 5);
    }

    TEST(GrainV2Apertures, Xtra400ProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_XTRA_400_BANK, JUICER_GRAIN_XTRA_400_REFERENCE, 6);
    }

    TEST(GrainV2Apertures, UltraMax400ProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_ULTRAMAX_400_BANK, JUICER_GRAIN_ULTRAMAX_400_REFERENCE, 7);
    }

    TEST(GrainV2Apertures, Verita200DProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_VERITA_200D_BANK, JUICER_GRAIN_VERITA_200D_REFERENCE, 8);
    }

    TEST(GrainV2Apertures, Vision3250DProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_VISION3_250D_BANK, JUICER_GRAIN_VISION3_250D_REFERENCE, 9);
    }

    TEST(GrainV2Apertures, Vision3500TProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_VISION3_500T_BANK, JUICER_GRAIN_VISION3_500T_REFERENCE, 10);
    }

    TEST(GrainV2Apertures, Provia100FProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_PROVIA_100F_BANK, JUICER_GRAIN_PROVIA_100F_REFERENCE, 11, CapturePolarity::Positive);
    }

    TEST(GrainV2Apertures, Ektachrome100ProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_EKTACHROME_100_BANK, JUICER_GRAIN_EKTACHROME_100_REFERENCE, 18, CapturePolarity::Positive);
    }

    TEST(GrainV2Apertures, Kodachrome64ProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_KODACHROME_64_BANK, JUICER_GRAIN_KODACHROME_64_REFERENCE, 19, CapturePolarity::Positive);
    }

    TEST(GrainV2Apertures, Velvia100ProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_VELVIA_100_BANK, JUICER_GRAIN_VELVIA_100_REFERENCE, 20, CapturePolarity::Positive);
    }

    TEST(GrainV2Apertures, Vision350DProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_VISION3_50D_BANK, JUICER_GRAIN_VISION3_50D_REFERENCE, 12);
    }

    TEST(GrainV2Apertures, Vision3200TProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_VISION3_200T_BANK, JUICER_GRAIN_VISION3_200T_REFERENCE, 13);
    }

    TEST(GrainV2Apertures, Portra160ProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_PORTRA_160_BANK, JUICER_GRAIN_PORTRA_160_REFERENCE, 14);
    }

    TEST(GrainV2Apertures, Portra800ProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_PORTRA_800_BANK, JUICER_GRAIN_PORTRA_800_REFERENCE, 15);
    }

    TEST(GrainV2Apertures, Portra800Push1ProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_PORTRA_800_PUSH1_BANK, JUICER_GRAIN_PORTRA_800_PUSH1_REFERENCE, 16);
    }

    TEST(GrainV2Apertures, Portra800Push2ProductionBindingAndSignedDensity) {
        check_production_apertures(JUICER_GRAIN_PORTRA_800_PUSH2_BANK, JUICER_GRAIN_PORTRA_800_PUSH2_REFERENCE, 17);
    }

    void check_independent_sampler(const std::filesystem::path& bankDirectory, const std::filesystem::path& referenceDirectory) {
        auto bank = GrainPrototype::read_film_bank(bankDirectory, 1.F, referenceDirectory);
        std::ifstream input(referenceDirectory / "reference.tsv");
        std::array<std::size_t, 3> counts{};
        float footprint = 0.F;
        double expected = 0.;
        GrainPrototype::FilmProbe probe{};
        while (input >> probe.pitch >> footprint >> probe.x >> probe.y >> probe.seed >> probe.record >> probe.net >> expected) {
            ASSERT_TRUE(footprint == 1.F || footprint == 9.375F || footprint == 32.F);
            if (bank.tables.footprint != footprint) {
                bank.tables = GrainPrototype::read_film_tables(bankDirectory, footprint, referenceDirectory);
            }
            ASSERT_GE(probe.record, 0);
            ASSERT_LT(probe.record, Film::kRecords);
            if (footprint == 1.F) {
                ++counts[0];
            } else if (footprint == 9.375F) {
                ++counts[1];
            } else {
                ++counts[2];
            }
            const auto result = GrainPrototype::evaluate_sample(bank, probe);
            EXPECT_NEAR(result.delta, expected, result.roundingBound)
                << probe.pitch << ' ' << probe.x << ' ' << probe.y << ' ' << probe.seed << ' ' << probe.record;
        }
        EXPECT_TRUE(input.eof());
        EXPECT_EQ(counts, (std::array<std::size_t, 3>{840, 840, 1680}));
    }

    TEST(GrainV2Apertures, PortraIndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_TEST_BANK, JUICER_GRAIN_TEST_TABLES);
    }

    TEST(GrainV2Apertures, GoldIndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_GOLD_BANK, JUICER_GRAIN_GOLD_REFERENCE);
    }

    TEST(GrainV2Apertures, EktarIndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_EKTAR_BANK, JUICER_GRAIN_EKTAR_REFERENCE);
    }

    TEST(GrainV2Apertures, C200IndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_C200_BANK, JUICER_GRAIN_C200_REFERENCE);
    }

    TEST(GrainV2Apertures, Pro400HIndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_PRO_400H_BANK, JUICER_GRAIN_PRO_400H_REFERENCE);
    }

    TEST(GrainV2Apertures, Xtra400IndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_XTRA_400_BANK, JUICER_GRAIN_XTRA_400_REFERENCE);
    }

    TEST(GrainV2Apertures, UltraMax400IndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_ULTRAMAX_400_BANK, JUICER_GRAIN_ULTRAMAX_400_REFERENCE);
    }

    TEST(GrainV2Apertures, Verita200DIndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_VERITA_200D_BANK, JUICER_GRAIN_VERITA_200D_REFERENCE);
    }

    TEST(GrainV2Apertures, Vision3250DIndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_VISION3_250D_BANK, JUICER_GRAIN_VISION3_250D_REFERENCE);
    }

    TEST(GrainV2Apertures, Vision3500TIndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_VISION3_500T_BANK, JUICER_GRAIN_VISION3_500T_REFERENCE);
    }

    TEST(GrainV2Apertures, Provia100FIndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_PROVIA_100F_BANK, JUICER_GRAIN_PROVIA_100F_REFERENCE);
    }

    TEST(GrainV2Apertures, Ektachrome100IndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_EKTACHROME_100_BANK, JUICER_GRAIN_EKTACHROME_100_REFERENCE);
    }

    TEST(GrainV2Apertures, Kodachrome64IndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_KODACHROME_64_BANK, JUICER_GRAIN_KODACHROME_64_REFERENCE);
    }

    TEST(GrainV2Apertures, Velvia100IndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_VELVIA_100_BANK, JUICER_GRAIN_VELVIA_100_REFERENCE);
    }

    TEST(GrainV2Apertures, Vision350DIndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_VISION3_50D_BANK, JUICER_GRAIN_VISION3_50D_REFERENCE);
    }

    TEST(GrainV2Apertures, Vision3200TIndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_VISION3_200T_BANK, JUICER_GRAIN_VISION3_200T_REFERENCE);
    }

    TEST(GrainV2Apertures, Portra160IndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_PORTRA_160_BANK, JUICER_GRAIN_PORTRA_160_REFERENCE);
    }

    TEST(GrainV2Apertures, Portra800IndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_PORTRA_800_BANK, JUICER_GRAIN_PORTRA_800_REFERENCE);
    }

    TEST(GrainV2Apertures, Portra800Push1IndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_PORTRA_800_PUSH1_BANK, JUICER_GRAIN_PORTRA_800_PUSH1_REFERENCE);
    }

    TEST(GrainV2Apertures, Portra800Push2IndependentSampler) {
        check_independent_sampler(JUICER_GRAIN_PORTRA_800_PUSH2_BANK, JUICER_GRAIN_PORTRA_800_PUSH2_REFERENCE);
    }
} // namespace
