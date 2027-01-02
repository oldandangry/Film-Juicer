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
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "Cuda/Film/DirDensity.cuh"
#include "dir_observation.h"
#include "record_words.h"
#include "picture_reference.h"

namespace {
    using Json = nlohmann::json;

    const Json& records() {
        static const auto tables = Json::parse(std::ifstream(JUICER_DIR_REFERENCE "/activation.json"));
        return tables;
    }

    const Json& curves() {
        static const auto films = Json::parse(std::ifstream(JUICER_DIR_REFERENCE "/curves.json"));
        return films;
    }

    using JuicerTest::decode;

    void check_cuda(cudaError_t status) {
        if (status != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }

    // One lifetime for the borrowed views and every test launch using them.
    class Storage {
    public:
        Storage() = default;
        Storage(const Storage&) = delete;
        Storage& operator=(const Storage&) = delete;
        ~Storage() noexcept {
            for (auto* ptr : _allocations) {
                if (cudaFree(ptr) != cudaSuccess) {
                    std::abort();
                }
            }
        }

        template <typename T>
        T* allocate(std::size_t count, int poison = 255) {
            _allocations.push_back(nullptr);
            check_cuda(cudaMalloc(&_allocations.back(), count * sizeof(T)));
            check_cuda(cudaMemset(_allocations.back(), poison, count * sizeof(T)));
            return static_cast<T*>(_allocations.back());
        }

        template <typename T>
        T* upload(const std::vector<T>& samples, std::size_t count) {
            if (samples.size() != count) {
                throw std::runtime_error("DIR fixture length mismatch");
            }
            auto* device = allocate<T>(count);
            check_cuda(cudaMemcpy(device, samples.data(), count * sizeof(T), cudaMemcpyHostToDevice));
            return device;
        }

    private:
        std::vector<void*> _allocations;
    };

    template <typename T>
    std::vector<T> download(const T* ptr, std::size_t count) {
        std::vector<T> host(count);
        check_cuda(cudaMemcpy(host.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }

    void exact(const float* ptr, const std::vector<float>& expected) {
        const auto actual = download(ptr, expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            ASSERT_EQ(std::bit_cast<unsigned>(expected[i]), std::bit_cast<unsigned>(actual[i])) << "sample " << i;
        }
    }

    struct CurveInput {
        const Json& axis;
        const Json& normalized;
        float gamma;
    };

    struct Film {
        JuicerCuda::DirFilm curve{};
        JuicerCuda::DirTables tables{};

        Film() = default;
        Film(Storage& storage, CurveInput input, const Json& record) {
            const auto& [axis, normalized, gamma] = input;
            const auto x = decode<float>(axis);
            const auto cmy = decode<float>(normalized);
            const auto weights = decode<float>(record.at("weights"));
            curve.axis = storage.upload(x, x.size());
            curve.count = static_cast<int>(x.size());
            curve.gamma = gamma;
            tables.active = 1;
            for (int j = 0; j < 3; ++j) {
                std::vector<float> column;
                for (std::size_t i = j; i < cmy.size(); i += 3) {
                    column.push_back(cmy[i]);
                }
                curve.density[j] = storage.upload(column, x.size());
                tables.shares[j] = storage.upload(decode<float>(record.at("shares").at(j)), x.size());
                tables.scale[j] = storage.upload(decode<double>(record.at("scale").at(j)), x.size());
                if (record.contains("hold")) {
                    tables.hold[j] = storage.upload(decode<double>(record.at("hold").at(j)), 4097);
                }
                for (int k = 0; k < 3; ++k) {
                    tables.weights[j][k] = weights.at(3 * j + k);
                }
            }
        }
    };

    __global__ void source_pixels(Film film, const float* logBgr, JuicerCuda::DirSource output, int* flag, int count, bool planar) {
        const int i = static_cast<int>(blockDim.x * blockIdx.x + threadIdx.x);
        if (i < count) {
            float logs[3];
            for (int j = 0; j < 3; ++j) {
                logs[j] = planar ? logBgr[(2 - j) * count + i] : logBgr[3 * i + j];
            }
            JuicerCuda::store_dir_source(film.curve, film.tables, logs, output, i, flag);
        }
    }

    __global__ void develop_pixels(Film film, const float* logBgr, JuicerCuda::DirSource source, float* planes, int* flag, int count, bool spatial) {
        const int i = static_cast<int>(blockDim.x * blockIdx.x + threadIdx.x);
        if (i >= count) {
            return;
        }
        float logs[3];
        float arrival[3]{};
        for (int j = 0; j < 3; ++j) {
            logs[j] = source.logs[j] ? source.logs[j][i] : logBgr[3 * i + j];
            if (spatial) {
                arrival[j] = planes[j * count + i];
            }
        }
        float density[3];
        JuicerCuda::develop_dir(film.curve, film.tables, logs, flag, density, spatial ? arrival : nullptr);
        for (int j = 0; j < 3; ++j) {
            planes[j * count + i] = density[j];
        }
    }

    void compare_pixels(CurveInput input, const Json& record, int count) {
        Storage storage;
        const Film film(storage, input, record);
        auto* flag = storage.allocate<int>(1, 0);
        const auto& pixels = record.at("pixels");
        ASSERT_EQ(pixels.size(), count);
        std::vector<float> raw;
        std::vector<float> expected[3];
        std::vector<float> densities;
        JuicerCuda::DirSource source{};
        source.count = 3;
        for (const auto& pixel : pixels) {
            const auto rgb = decode<float>(pixel.at("raw"));
            raw.insert(raw.end(), rgb.rbegin(), rgb.rend());
        }
        for (int j = 0; j < 3; ++j) {
            for (const auto& pixel : pixels) {
                expected[j].push_back(decode<float>(pixel.at("source")).at(j));
                densities.push_back(decode<float>(pixel.at("density")).at(j));
            }
            source.raw[j] = storage.allocate<float>(count);
        }
        const float* logs = storage.upload(raw, 3ULL * count);
        source_pixels<<<1, 64>>>(film, logs, source, flag, count, false);
        check_cuda(cudaGetLastError());
        for (int j = 0; j < 3; ++j) {
            exact(source.raw[j], expected[j]);
        }
        if (record.contains("hold")) {
            for (const bool spatial : {false, true}) {
                auto* planes = storage.allocate<float>(3ULL * count);
                if (spatial) {
                    for (int j = 0; j < 3; ++j) {
                        check_cuda(cudaMemcpy(planes + static_cast<std::size_t>(j) * count, source.raw[j], count * sizeof(float), cudaMemcpyDeviceToDevice));
                    }
                }
                develop_pixels<<<1, 64>>>(film, logs, source, planes, flag, count, spatial);
                check_cuda(cudaGetLastError());
                exact(planes, densities);
            }
        }
        EXPECT_EQ(download(flag, 1)[0], 0);
    }

    // Explicit study only. The Rust search emits real table bytes and
    // input pairs. Compute the comparison independently on each replay.
    TEST(DirStudy, Witnesses) {
        const auto* path = std::getenv("FJ_DIR_STUDY");
        ASSERT_NE(path, nullptr);
        std::ifstream input(path);
        ASSERT_TRUE(input);
        std::size_t visits = 0;
        for (std::string line; std::getline(input, line);) {
            const auto row = Json::parse(line);
            const auto name = row.at("name").get<std::string>();
            SCOPED_TRACE(name);
            const auto gamma = row.at("gamma").get<float>();
            Storage storage;
            const Film film(storage, {row.at("axis"), row.at("normalized"), gamma}, row);
            JuicerTest::DirReference reference;
            reference.axis = decode<float>(row.at("axis"));
            reference.gamma = gamma;
            reference.recipe = 2;
            const auto normalized = decode<float>(row.at("normalized"));
            for (int c = 0; c < 3; ++c) {
                auto& channel = reference.channels[c];
                for (std::size_t i = c; i < normalized.size(); i += 3) {
                    channel.density.push_back(normalized[i]);
                }
                channel.shares = decode<float>(row.at("shares").at(c));
                channel.hold = decode<double>(row.at("hold").at(c));
                channel.scale = decode<double>(row.at("scale").at(c));
                for (int i = 0; i < 3; ++i) {
                    channel.weights[i] = film.tables.weights[i][c];
                }
            }
            std::vector<float> raw;
            std::vector<float> expected[3], densities;
            for (const auto& words : row.at("pair")) {
                const auto point = decode<float>(words);
                ASSERT_EQ(point.size(), 3U);
                raw.insert(raw.end(), point.rbegin(), point.rend());
                for (int c = 0; c < 3; ++c) {
                    expected[c].push_back(reference.source(point.data(), c));
                }
            }
            ASSERT_EQ(raw.size(), 6U);
            auto* flag = storage.allocate<int>(1, 0);
            JuicerCuda::DirSource planes{};
            planes.count = 3;
            for (int c = 0; c < 3; ++c) {
                planes.raw[c] = storage.allocate<float>(2);
                for (std::size_t i = 0; i < 2; ++i) {
                    const float rgb[]{raw[3 * i + 2], raw[3 * i + 1], raw[3 * i]};
                    densities.push_back(reference.density(rgb, c, expected[c][i]));
                }
            }
            const auto* logs = storage.upload(raw, 6);
            source_pixels<<<1, 64>>>(film, logs, planes, flag, 2, false);
            check_cuda(cudaGetLastError());
            for (int c = 0; c < 3; ++c) {
                exact(planes.raw[c], expected[c]);
            }
            auto* result = storage.allocate<float>(6);
            develop_pixels<<<1, 64>>>(film, logs, planes, result, flag, 2, false);
            check_cuda(cudaGetLastError());
            exact(result, densities);
            ASSERT_EQ(download(flag, 1)[0], 0);
            const auto actual = download(result, 6);
            const auto channel = row.at("channel").get<std::size_t>();
            const double a = actual.at(2 * channel);
            const double b = actual.at(2 * channel + 1);
            const double difference = row.at("slide").get<bool>() ? b - a : a - b;
            EXPECT_EQ(difference, row.at("worst").get<double>());
            EXPECT_LE(difference, 0.0001);
            std::printf("device %s receiver=%zu from=%.12g to=%.12g wrong_way=%.12g\n", name.c_str(), channel, a, b, difference);
            ++visits;
        }
        EXPECT_TRUE(input.eof());
        EXPECT_GT(visits, 0U);
        std::printf("verified %zu device witnesses\n", visits);
    }

    TEST(Dir, Developments) {
        ASSERT_EQ(curves().size(), 88u);
        int complete = 0;
        for (std::size_t i = 0; i < curves().size(); ++i) {
            SCOPED_TRACE(i);
            const auto& record = records().at("stock").at(i);
            complete += record.contains("hold");
            compare_pixels({curves()[i].at("axis"), curves()[i].at("normalized"), 1}, record, 3);
        }
        EXPECT_EQ(complete, 6);
    }

    TEST(Dir, Custom) {
        ASSERT_EQ(records().at("custom").size(), 5u);
        for (const auto& input : records().at("custom")) {
            SCOPED_TRACE(input.at("gamma").dump());
            compare_pixels({input.at("axis"), input.at("normalized"), input.at("gamma").get<float>()}, input.at("tables"), 4);
        }
    }

    class Ramp : public testing::TestWithParam<int> {};

    TEST_P(Ramp, Interval) {
        static const auto inputs = Json::parse(std::ifstream(JUICER_DIR_REFERENCE "/reversals.json"));
        const auto& sample = inputs.at("cases").at(GetParam());
        const auto film = std::find_if(curves().begin(), curves().end(), [&](const Json& item) {
            return item.at("stock") == sample.at("stock") && item.at("stops") == "0000000000000000";
        });
        ASSERT_NE(film, curves().end());
        std::printf("PR 5 %s\n", sample.dump().c_str());
        compare_pixels({film->at("axis"), inputs.at("normalized").at(sample.at("curve").get<int>()), 1}, records().at("reversals").at(GetParam()), 42);
    }

    INSTANTIATE_TEST_SUITE_P(Reversals, Ramp, testing::Range(0, 21));

    std::vector<float> bottom_up(const Json& row, const char* key) {
        const auto samples = decode<float>(row.at(key));
        const auto width = row.at("width").get<std::ptrdiff_t>();
        const int height = row.at("height").get<int>();
        std::vector<float> plane;
        for (int y = height; y > 0; --y) {
            plane.insert(plane.end(), samples.begin() + (y - 1) * width, samples.begin() + y * width);
        }
        return plane;
    }

    JuicerCuda::DirSpread plan(Storage& storage, const Json& row, int band) {
        JuicerCuda::DirSpread spread{};
        spread.width = row.at("width").get<int>();
        spread.height = row.at("height").get<int>();
        spread.fault = storage.allocate<int>(1, 0);
        spread.bandSamples = band;
        spread.carry = storage.allocate<JuicerCuda::DirLine>(std::max(spread.width, spread.height));
        for (int i = 0; i < 4; ++i) {
            auto& part = spread.parts[i];
            const auto& slot = row.at("parts").at(i);
            part.participating = decode<double>(slot.at("share")).at(0) > 0;
            if (!part.participating) {
                continue;
            }
            part.factor = decode<float>(slot.at("factor")).at(0);
            part.reduced = slot.at("reduced").get<bool>();
            if (slot.contains("short")) {
                const auto weights = decode<float>(slot.at("short"));
                part.reach = static_cast<int>(weights.size() / 2);
                part.filter = part.reach ? JuicerCuda::DirFilter::Short : JuicerCuda::DirFilter::Identity;
                for (int j = 0; j <= 2 * part.reach; ++j) {
                    part.weights[j] = weights.at(j);
                }
            } else {
                part.filter = JuicerCuda::DirFilter::Wide;
                const auto step = decode<double>(slot.at("step"));
                const auto turn = decode<double>(slot.at("turn"));
                for (int j = 0; j < 3; ++j) {
                    part.step[j] = step.at(j);
                }
                for (int j = 0; j < 9; ++j) {
                    part.turn[j] = turn.at(j);
                }
                const int length = (spread.width + spread.height) / (part.reduced ? 2 : 1);
                part.starts = storage.upload(decode<double>(slot.at("starts")), 3ULL * length);
            }
        }
        return spread;
    }

    TEST(DirSpread, IdentityZero) {
        for (const float zero : {-0.0f, 0.0f}) {
            Storage storage;
            // Unit gamma. The diagonal negative gives weights of one and
            // saturates to the same words at the three knots.
            Film film;
            film.curve.axis = storage.upload<float>({0, 1, 2}, 3);
            film.curve.count = 3;
            film.curve.gamma = 1;
            film.tables.active = 1;
            JuicerCuda::DirSource source{};
            source.count = 3;
            for (int j = 0; j < 3; ++j) {
                film.tables.shares[j] = storage.upload<float>({zero, 0, 1}, 3);
                for (int k = 0; k < 3; ++k) {
                    film.tables.weights[j][k] = j == k ? 1.0f : 0.0f;
                }
                source.raw[j] = storage.allocate<float>(1);
            }
            auto* logs = storage.allocate<float>(3, 0);
            JuicerCuda::DirSpread spread{};
            spread.width = spread.height = 1;
            spread.parts[0].participating = true;
            spread.parts[0].factor = 1;
            spread.fault = storage.allocate<int>(1, 0);
            source_pixels<<<1, 1>>>(film, logs, source, spread.fault, 1, false);
            check_cuda(cudaGetLastError());
            for (int j = 0; j < 3; ++j) {
                exact(source.raw[j], {zero});
                auto* arrival = storage.allocate<float>(1);
                check_cuda(JuicerCuda::spread_dir(spread, j, {source.raw[j], nullptr, arrival}));
                exact(arrival, {0.0f});
                exact(source.raw[j], {zero});
            }
            EXPECT_EQ(download(spread.fault, 1)[0], 0);
        }
    }

    bool complete_arrival(const std::vector<float>& plane) {
        return std::all_of(plane.begin(), plane.end(), [](float v) {
            return std::isfinite(v);
        });
    }

    TEST(DirSpread, MissedLastStore) {
        Storage storage;
        auto* arrival = storage.allocate<float>(129);
        check_cuda(cudaMemset(arrival, 0, 128 * sizeof(float)));
        EXPECT_FALSE(complete_arrival(download(arrival, 129)));
        check_cuda(cudaMemset(arrival + 128, 0, sizeof(float)));
        EXPECT_TRUE(complete_arrival(download(arrival, 129)));
    }

    TEST(DirSpread, Reference) {
        for (int i = 1; i <= 23; ++i) {
            SCOPED_TRACE(i);
            const auto& row = records().at("spread").at(i);
            const auto source = bottom_up(row, "source");
            const auto expected = bottom_up(row, "arrival");
            for (const int band : {64, 1, 7}) {
                SCOPED_TRACE(band);
                Storage storage;
                const auto spread = plan(storage, row, band);
                auto* raw = storage.upload(source, source.size());
                auto* work = storage.allocate<float>(source.size());
                auto* arrival = storage.allocate<float>(source.size());
                check_cuda(JuicerCuda::spread_dir(spread, 0, {raw, work, arrival}));
                exact(arrival, expected);
                exact(raw, source);
                EXPECT_EQ(download(spread.fault, 1)[0], 0);
            }
        }
    }
    // The test uses the same table and pixel calls as both execution paths.
    // The packed three-plane carrier doubles as the arrival and density buffer.
    struct Layout {
        int raw;
        int work;
        int logs;
        bool borrowed;
        bool grouped = false;
    };

    std::vector<float> render_layout(const Json& row, Layout layout, int band, bool uniform) {
        Storage storage;
        const auto& input = records().at("custom").at(1);
        const Film film(storage, {input.at("axis"), input.at("normalized"), input.at("gamma").get<float>()}, input.at("tables"));
        auto spread = plan(storage, row, band);
        const int count = spread.width * spread.height;
        const auto planeSize = static_cast<std::size_t>(count);
        std::vector<float> raw(3ULL * count);
        for (int i = 0; i < 3 * count; ++i) {
            raw[i] = uniform ? -0.625f : static_cast<float>((i * 29 + 17) % 113 - 75) * 0.25f;
        }
        auto* light = storage.upload(raw, raw.size());
        auto* carrier = storage.allocate<float>(3ULL * count);
        if (layout.borrowed) {
            // Assemble the three input planes before borrowing them.
            for (int c = 0; c < 3; ++c) {
                std::vector<float> channel;
                channel.reserve(count);
                for (int i = 0; i < count; ++i) {
                    channel.push_back(raw[3 * i + 2 - c]);
                }
                check_cuda(cudaMemcpy(carrier + c * planeSize, channel.data(), count * sizeof(float), cudaMemcpyHostToDevice));
            }
        }
        JuicerCuda::DirSource source{};
        for (int i = 0; i < layout.raw; ++i) {
            source.raw[i] = storage.allocate<float>(count);
        }
        for (int i = 0; i < layout.logs; ++i) {
            source.logs[i] = storage.allocate<float>(count);
        }
        auto* work = storage.allocate<float>(planeSize * layout.work);
        source.count = layout.raw;
        for (int first = 0; first < 3; first += layout.raw) {
            source.first = first;
            source_pixels<<<(count + 63) / 64, 64>>>(film, layout.borrowed ? carrier : light, source, spread.fault, count, layout.borrowed);
            check_cuda(cudaGetLastError());
            JuicerCuda::DirPlanes receivers[3]{};
            for (int k = 0; k < layout.raw; ++k) {
                const int receiver = first + k;
                receivers[k] = {source.raw[k], work + (receiver % layout.work) * planeSize, carrier + receiver * planeSize};
                if (!layout.grouped) {
                    check_cuda(JuicerCuda::spread_dir(spread, receiver, receivers[k]));
                }
            }
            if (layout.grouped) {
                check_cuda(JuicerCuda::spread_dir(spread, receivers));
            }
        }
        auto result = download(carrier, 3ULL * count);
        for (int i = 0; i < layout.logs; ++i) {
            const auto logs = download(source.logs[i], count);
            for (int k = 0; k < count; ++k) {
                EXPECT_EQ(logs[k], raw[3 * k + i]);
                raw[3 * k + i] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        check_cuda(cudaMemcpy(light, raw.data(), raw.size() * sizeof(float), cudaMemcpyHostToDevice));
        develop_pixels<<<(count + 63) / 64, 64>>>(film, layout.borrowed ? nullptr : light, source, carrier, spread.fault, count, true);
        check_cuda(cudaGetLastError());
        const auto density = download(carrier, 3ULL * count);
        EXPECT_EQ(download(spread.fault, 1)[0], 0);
        result.insert(result.end(), density.begin(), density.end());
        EXPECT_TRUE(std::all_of(result.begin(), result.end(), [](float v) {
            return std::isfinite(v);
        }));
        if (uniform) {
            const auto expected = decode<float>(input.at("tables").at("pixels").at(2).at("density"));
            for (int j = 0; j < 3; ++j) {
                for (int i = 0; i < count; ++i) {
                    EXPECT_EQ(std::bit_cast<unsigned>(density[j * count + i]), std::bit_cast<unsigned>(expected.at(j)));
                }
            }
        }
        return result;
    }

    TEST(DirSpread, Layouts) {
        for (const int index : {4, 5, 6, 7, 8, 9, 10, 11, 14}) {
            SCOPED_TRACE(index);
            const auto& row = records().at("spread").at(index);
            for (const bool uniform : {false, true}) {
                const auto expected = render_layout(row, {3, 3, 3, false}, 64, uniform);
                for (const Layout layout : std::array<Layout, 7>{{{3, 3, 3, false}, {3, 3, 2, false}, {3, 3, 0, false}, {3, 2, 0, false}, {3, 1, 0, false}, {1, 1, 0, false}, {3, 3, 3, true}}}) {
                    if (layout.borrowed && index != 4 && index != 7 && index != 8 && index != 14) {
                        continue;
                    }
                    const auto actual = render_layout(row, layout, 7, uniform);
                    ASSERT_EQ(actual.size(), expected.size());
                    for (std::size_t i = 0; i < expected.size(); ++i) {
                        ASSERT_EQ(std::bit_cast<unsigned>(actual[i]), std::bit_cast<unsigned>(expected[i])) << i;
                    }
                    if (layout.work == 3) {
                        auto grouped = layout;
                        grouped.grouped = true;
                        for (const int band : {64, 7}) {
                            const auto together = render_layout(row, grouped, band, uniform);
                            ASSERT_EQ(together.size(), expected.size());
                            for (std::size_t i = 0; i < expected.size(); ++i) {
                                ASSERT_EQ(std::bit_cast<unsigned>(together[i]), std::bit_cast<unsigned>(expected[i])) << i;
                            }
                        }
                    }
                }
            }
        }
    }

    TEST(Dir, Faults) {
        const auto& input = records().at("custom").at(0);
        const float invalid = std::numeric_limits<float>::quiet_NaN();
        for (const std::string_view stage : {"log", "donor", "mix", "arrival", "hold", "scale", "density", "cached", "recomputed"}) {
            SCOPED_TRACE(std::string(stage));
            for (int receiver = 0; receiver < 3; ++receiver) {
                Storage storage;
                Film film(storage, {input.at("axis"), input.at("normalized"), input.at("gamma").get<float>()}, input.at("tables"));
                auto* flag = storage.allocate<int>(1, 0);
                JuicerCuda::DirSource source{};
                source.count = 1;
                source.first = receiver;
                source.raw[0] = storage.allocate<float>(1);
                auto* logs = storage.allocate<float>(3, 0);
                auto* planes = storage.allocate<float>(3, 0);
                if (stage == "mix" || stage == "donor" || stage == "log") {
                    if (stage == "mix") {
                        film.tables.weights[1][receiver] = invalid;
                    } else if (stage == "donor") {
                        film.tables.shares[receiver] = storage.allocate<float>(film.curve.count);
                    } else {
                        check_cuda(cudaMemset(logs + 2 - receiver, 255, sizeof(float)));
                    }
                    source_pixels<<<1, 1>>>(film, logs, source, flag, 1, false);
                    EXPECT_TRUE(std::isnan(download(source.raw[0], 1)[0]));
                } else {
                    if (stage == "arrival") {
                        const float infinity = std::numeric_limits<float>::infinity();
                        check_cuda(cudaMemcpy(planes + receiver, &infinity, sizeof(float), cudaMemcpyHostToDevice));
                    } else if (stage == "hold") {
                        film.tables.hold[receiver] = storage.allocate<double>(4097);
                    } else if (stage == "density") {
                        film.curve.density[receiver] = storage.allocate<float>(film.curve.count);
                    } else if (stage == "scale") {
                        // This film has an idle Y layer.
                        if (receiver == 2) {
                            continue;
                        }
                        film.tables.scale[receiver] = storage.allocate<double>(film.curve.count);
                    } else if (stage == "cached") {
                        source.logs[2 - receiver] = storage.allocate<float>(1);
                    } else {
                        check_cuda(cudaMemset(logs + 2 - receiver, 255, sizeof(float)));
                    }
                    develop_pixels<<<1, 1>>>(film, logs, source, planes, flag, 1, true);
                    EXPECT_FALSE(std::isfinite(download(planes + receiver, 1)[0]));
                }
                check_cuda(cudaGetLastError());
                EXPECT_EQ(download(flag, 1)[0], 0x100 | (0x200 << (2 - receiver)));
            }
        }
    }
    struct Observation {
        int launches = 0;
        int poisonAfter = 0;
        float* poison = nullptr;
        cudaEvent_t start = nullptr;
        cudaEvent_t end = nullptr;
        float maximum = 0;
        bool simulateStop = false;
        int refuse = 0;
        int* flag = nullptr;
        int fault = 0;
        std::string first;
    };

    Observation* observation = nullptr;

    class Observe {
    public:
        explicit Observe(Observation& probe) {
            observation = &probe;
        }
        ~Observe() {
            observation = nullptr;
        }
        Observe(const Observe&) = delete;
        Observe& operator=(const Observe&) = delete;
    };

    TEST(DirSpread, ReceiverFaults) {
        const auto& row = records().at("spread").at(1);
        const auto source = bottom_up(row, "source");
        for (int mask = 0; mask <= 7; ++mask) {
            SCOPED_TRACE(mask);
            Storage storage;
            const auto spread = plan(storage, row, 64);
            JuicerCuda::DirPlanes receivers[3]{};
            for (int i = 0; i < 3; ++i) {
                auto* raw = storage.upload(source, source.size());
                if (mask & (4 >> i)) {
                    check_cuda(cudaMemset(raw, 255, sizeof(float)));
                }
                receivers[i] = {raw, storage.allocate<float>(source.size()), storage.allocate<float>(source.size())};
            }
            Observation probe{};
            probe.flag = spread.fault;
            if (mask) {
                probe.refuse = 2;
            } else {
                probe.poisonAfter = 1;
                probe.poison = receivers[1].work;
            }
            const Observe observe(probe);
            const auto status = JuicerCuda::spread_dir(spread, receivers);
            EXPECT_EQ(probe.launches, 2);
            EXPECT_EQ(status, mask ? cudaErrorInvalidConfiguration : cudaSuccess);
            EXPECT_EQ(probe.first, mask ? "rows" : "columns");
            EXPECT_EQ(probe.fault, mask ? 0x100 | (mask << 9) : 0x500);
        }
    }

    TEST(DirSpread, ParallelTails) {
        // Three reductions, one row and one column launch, three enlargements.
        const auto& row = records().at("spread").at(9);
        const auto source = bottom_up(row, "source");
        const auto count = source.size();
        for (int receiver = 0; receiver < 3; ++receiver) {
            for (int quarter = 0; quarter <= 3; ++quarter) {
                SCOPED_TRACE(receiver);
                SCOPED_TRACE(quarter);
                Storage storage;
                const auto spread = plan(storage, row, 64);
                JuicerCuda::DirPlanes receivers[3]{};
                for (auto& plane : receivers) {
                    plane = {storage.upload(source, count), storage.allocate<float>(count), storage.allocate<float>(count)};
                }
                Observation probe{};
                probe.flag = spread.fault;
                // Poison Q0 before rows, or one of the three results before
                // columns. Refuse the launch following the first observation.
                probe.poisonAfter = quarter == 0 ? 3 : 4;
                probe.poison = receivers[receiver].work + quarter * (count / 4);
                probe.refuse = probe.poisonAfter + 2;
                const Observe observe(probe);
                EXPECT_EQ(JuicerCuda::spread_dir(spread, receivers), cudaErrorInvalidConfiguration);
                EXPECT_EQ(probe.launches, probe.refuse);
                EXPECT_EQ(probe.first, quarter == 0 ? "rows" : "columns");
                EXPECT_EQ(probe.fault, 0x100 | (0x800 >> receiver));
            }
        }
    }

    TEST(DirSpread, TailEnlargement) {
        // A wide core, tails alone, and a short core with zero-rounded factors.
        for (const auto& [index, coreLaunches] : std::array<std::array<int, 2>, 3>{{{8, 2}, {9, 0}, {11, 6}}}) {
            SCOPED_TRACE(index);
            const auto& row = records().at("spread").at(index);
            const auto source = bottom_up(row, "source");
            const auto expected = bottom_up(row, "arrival");
            const auto count = source.size();
            const int columns = coreLaunches + 5;
            for (int receiver = 0; receiver < 3; ++receiver) {
                SCOPED_TRACE(receiver);
                for (const int quarter : {3, 2, 0}) {
                    SCOPED_TRACE(quarter);
                    Storage storage;
                    const auto spread = plan(storage, row, 64);
                    JuicerCuda::DirPlanes receivers[3]{};
                    for (auto& plane : receivers) {
                        plane = {storage.upload(source, count), storage.allocate<float>(count), storage.allocate<float>(count)};
                    }
                    Observation probe{};
                    probe.flag = spread.fault;
                    probe.poisonAfter = columns;
                    probe.poison = receivers[receiver].work + quarter * (count / 4);
                    probe.refuse = columns + receiver + 2;
                    const Observe observe(probe);
                    const auto status = JuicerCuda::spread_dir(spread, receivers);
                    EXPECT_EQ(status, receiver == 2 ? cudaSuccess : cudaErrorInvalidConfiguration);
                    EXPECT_EQ(probe.launches, receiver == 2 ? columns + 3 : probe.refuse);
                    EXPECT_EQ(probe.first, "enlarge");
                    EXPECT_EQ(probe.fault, 0x100 | (0x800 >> receiver));
                    for (int i = 0; i < receiver; ++i) {
                        exact(receivers[i].arrival, expected);
                    }
                }
            }
        }
    }

    TEST(DirSpread, LocalFaults) {
        struct Injection {
            int row;
            int band;
            int poisonedAfter;
            const char* stage;
            int first;
        };
        // One 1 x 9 core, one row sweep and three column bands of each phase.
        for (const auto& test : std::array<Injection, 11>{{{1, 3, 0, "rows", 1}, {1, 3, 0, "start", 2}, {1, 3, 4, "forward", 5}, {4, 4, 0, "forward", 6}, {1, 3, 7, "reverse", 8}, {2, 1, 1, "short columns", 2}, {9, 64, 0, "reduce", 1}, {9, 64, 3, "enlarge", 4}, {3, 64, 1, "identity", 2}, {11, 64, 5, "enlarge", 6}, {11, 64, 0, "columns", 5}}}) {
            SCOPED_TRACE(test.stage);
            SCOPED_TRACE(test.first);
            Storage storage;
            const auto& row = records().at("spread").at(test.row);
            auto spread = plan(storage, row, test.band);
            const auto source = bottom_up(row, "source");
            auto* raw = storage.upload(source, source.size());
            auto* work = storage.allocate<float>(source.size());
            auto* arrival = storage.allocate<float>(source.size());
            Observation probe{};
            probe.refuse = test.first + 1;
            probe.flag = spread.fault;
            probe.poisonAfter = test.poisonedAfter;
            if (test.poisonedAfter) {
                if (test.row == 1) {
                    probe.poison = work + (test.first == 5 ? 8 : 0);
                } else if (test.row == 2) {
                    probe.poison = work;
                } else if (test.row == 9) {
                    probe.poison = work + 3 * source.size() / 4;
                } else {
                    probe.poison = arrival;
                }
            } else if (test.first == 1) {
                check_cuda(cudaMemset(raw, 255, sizeof(float)));
            } else if (test.first == 2) {
                auto starts = download(spread.parts[0].starts, 30);
                starts[3] = std::numeric_limits<double>::quiet_NaN();
                spread.parts[0].starts = storage.upload(starts, 30);
            } else if (test.row == 11) {
                // A zero-rounded update must still visit its reduced part.
                auto starts = download(spread.parts[1].starts, 33);
                starts[18] = std::numeric_limits<double>::quiet_NaN();
                spread.parts[1].starts = storage.upload(starts, 33);
            } else {
                spread.parts[0].turn[0] = std::numeric_limits<double>::quiet_NaN();
            }
            const Observe observe(probe);
            const auto status = JuicerCuda::spread_dir(spread, 1, {raw, work, arrival});
            EXPECT_EQ(probe.first, test.stage);
            EXPECT_EQ(probe.fault, 0x500);
            EXPECT_EQ(probe.launches, test.row == 2 ? test.first : test.first + 1);
            EXPECT_EQ(status, test.row == 2 ? cudaSuccess : cudaErrorInvalidConfiguration);
        }
    }

    TEST(DirSpread, CutoffFaults) {
        const auto layouts = Json::parse(std::ifstream(JUICER_DIR_REFERENCE "/layouts.json"));
        const auto& filter = layouts.at("filters").at(12);
        const int width = filter.at("width").get<int>();
        const int height = filter.at("height").get<int>();
        const auto starts = filter.at("starts").get<std::vector<double>>();
        ASSERT_EQ(starts.size(), 3ULL * (width + height));
        JuicerCuda::DirPart part{};
        part.participating = true;
        part.filter = JuicerCuda::DirFilter::Wide;
        filter.at("step").get_to(part.step);
        filter.at("turn").get_to(part.turn);
        // The 640 x 360 filter at sigma 4 drops terms from index 140 on both axes.
        constexpr int omitted = 140;
        ASSERT_EQ(std::ceil(40.0 / part.step[0]), omitted);
        ASSERT_GT(std::min(width, height), omitted + 1);
        for (const bool reduced : {false, true}) {
            SCOPED_TRACE(reduced ? "three tails" : "core");
            Storage storage;
            JuicerCuda::DirSpread spread{};
            spread.width = reduced ? 2 * width : width;
            spread.height = reduced ? 2 * height : height;
            spread.bandSamples = JuicerCuda::kDirBandSamples;
            spread.fault = storage.allocate<int>(1, 0);
            part.reduced = reduced;
            part.factor = 1;
            auto* table = storage.upload(starts, starts.size());
            part.starts = table;
            if (reduced) {
                // Only the middle tail has a damaged table. All receivers share it.
                spread.parts[2] = part;
                spread.parts[2].factor = 0.5f;
                part.starts = storage.upload(starts, starts.size());
                spread.parts[1] = part;
                spread.parts[3] = part;
                spread.parts[3].factor = 0.25f;
            } else {
                spread.parts[0] = part;
            }
            const auto count = static_cast<std::size_t>(spread.width) * spread.height;
            // Keep a known flat result and vary the other receivers along each axis.
            std::vector<float> samples(count, 0.5f);
            JuicerCuda::DirPlanes receivers[3]{};
            for (int i = 0; i < 3; ++i) {
                if (i != 0) {
                    for (std::size_t k = 0; k < count; ++k) {
                        const auto position = i == 1 ? k % spread.width : k / spread.width;
                        samples[k] = static_cast<float>(position % 53) / 52;
                    }
                }
                receivers[i] = {storage.upload(samples, count), storage.allocate<float>(count), storage.allocate<float>(count)};
            }
            const auto reset = [&] {
                check_cuda(cudaMemset(spread.fault, 0, sizeof(int)));
                for (const auto& plane : receivers) {
                    check_cuda(cudaMemset(plane.work, 255, count * sizeof(float)));
                    check_cuda(cudaMemset(plane.arrival, 255, count * sizeof(float)));
                }
            };
            reset();
            check_cuda(JuicerCuda::spread_dir(spread, receivers));
            ASSERT_EQ(download(spread.fault, 1)[0], 0);
            const std::vector<float> expected[]{std::vector<float>(count, 0.5f), download(receivers[1].arrival, count), download(receivers[2].arrival, count)};
            exact(receivers[0].arrival, expected[0]);
            for (const int i : {1, 2}) {
                ASSERT_TRUE(complete_arrival(expected[i]));
                ASSERT_NE(expected[i].front(), expected[i].back());
            }
            const auto checkArrivals = [&] {
                for (int i = 0; i < 3; ++i) {
                    SCOPED_TRACE(i);
                    exact(receivers[i].arrival, expected[i]);
                }
            };
            for (const bool columns : {false, true}) {
                const char* stage = columns ? "columns" : "rows";
                SCOPED_TRACE(stage);
                const int guard = 3 * ((columns ? width : 0) + omitted);
                ASSERT_LE(std::abs(starts.at(guard)), std::exp(-40.0));
                const int pass = (reduced ? 3 : 0) + (columns ? 2 : 1);
                const int launches = reduced ? 8 : 2;
                // Last included speed, the guard, then five words read only by the full sum.
                for (const int offset : {-2, 0, 1, 2, 3, 4, 5}) {
                    const int word = guard + offset;
                    SCOPED_TRACE(testing::Message() << "index=" << word / 3 - (columns ? width : 0) << " component=" << word % 3);
                    const double nan = std::numeric_limits<double>::quiet_NaN();
                    check_cuda(cudaMemcpy(table + word, &nan, sizeof(double), cudaMemcpyHostToDevice));
                    for (const bool full : {false, true}) {
                        if (full && offset <= 0) {
                            continue;
                        }
                        SCOPED_TRACE(full ? "forced full sum" : "original guard");
                        if (full) {
                            // Force the full sum without changing the injected word or any pixel.
                            const double weight = 1.0;
                            check_cuda(cudaMemcpy(table + guard, &weight, sizeof(double), cudaMemcpyHostToDevice));
                        }
                        const bool consumed = offset <= 0 || full;
                        for (const bool refuse : {false, true}) {
                            if (refuse && pass == launches) {
                                continue;
                            }
                            SCOPED_TRACE(refuse ? "refused successor" : "complete");
                            reset();
                            Observation probe{};
                            probe.flag = spread.fault;
                            probe.refuse = refuse ? pass + 1 : 0;
                            const Observe observe(probe);
                            const auto status = JuicerCuda::spread_dir(spread, receivers);
                            ASSERT_EQ(status, refuse ? cudaErrorInvalidConfiguration : cudaSuccess);
                            ASSERT_EQ(probe.launches, refuse ? probe.refuse : launches);
                            ASSERT_EQ(download(spread.fault, 1)[0], probe.fault);
                            EXPECT_EQ(probe.fault, consumed ? 0xf00 : 0);
                            EXPECT_EQ(probe.first, consumed ? stage : "");
                            if (!consumed && !refuse) {
                                checkArrivals();
                            }
                        }
                    }
                    check_cuda(cudaMemcpy(table, starts.data(), starts.size() * sizeof(double), cudaMemcpyHostToDevice));
                }
                reset();
                check_cuda(JuicerCuda::spread_dir(spread, receivers));
                EXPECT_EQ(download(spread.fault, 1)[0], 0);
                checkArrivals();
            }
        }
    }

    TEST(DirSpread, Stop) {
        Storage storage;
        const auto& row = records().at("spread").at(1);
        const auto spread = plan(storage, row, 1);
        auto* raw = storage.upload(bottom_up(row, "source"), 9);
        auto* work = storage.allocate<float>(9);
        auto* arrival = storage.allocate<float>(9);
        Observation probe{};
        probe.simulateStop = true;
        const Observe observe(probe);
        EXPECT_EQ(JuicerCuda::spread_dir(spread, 0, {raw, work, arrival}), cudaErrorNotReady);
        EXPECT_EQ(probe.launches, 1);
        check_cuda(cudaDeviceSynchronize());
    }

    // Explicit maintenance selection only. Synthetic uniform start weights
    // exercise the actual loads and recurrences, without timing preparation.
    TEST(DirPilot, Sweeps) {
        for (int length = 4096; length <= JuicerCuda::kDirBandSamples; length *= 2) {
            float maximum = 0;
            for (const bool vertical : {false, true}) {
                Storage storage;
                const auto& row = records().at("spread").at(1);
                auto spread = plan(storage, row, length);
                spread.width = vertical ? 8 : length;
                spread.height = vertical ? length : 8;
                const auto count = 8ULL * length;
                std::size_t freeBytes = 0;
                std::size_t total = 0;
                check_cuda(cudaMemGetInfo(&freeBytes, &total));
                const auto budget = 3 * count * sizeof(float) + 24ULL * (8 + length) + 8 * sizeof(JuicerCuda::DirLine);
                std::printf("extent=%dx%d free=%zu budget=%llu\n", spread.width, spread.height, freeBytes, static_cast<unsigned long long>(budget));
                ASSERT_GT(freeBytes, budget + (2ULL << 30));
                spread.carry = storage.allocate<JuicerCuda::DirLine>(8);
                std::vector<double> starts;
                for (const int n : {spread.width, spread.height}) {
                    for (int i = 0; i < n; ++i) {
                        starts.insert(starts.end(), {1.0 / n, 0, 1.0 / n});
                    }
                }
                spread.parts[0].starts = storage.upload(starts, starts.size());
                std::vector<float> samples(count);
                for (std::size_t i = 0; i < count; ++i) {
                    samples[i] = static_cast<float>(i % 53) / 52;
                }
                auto* raw = storage.upload(samples, count);
                auto* work = storage.allocate<float>(count);
                auto* arrival = storage.allocate<float>(count);
                Observation probe{};
                const Observe observe(probe);
                check_cuda(cudaEventCreate(&probe.start));
                check_cuda(cudaEventCreate(&probe.end));
                std::vector<float> reference;
                for (const int band : {length, length / 2 + 1}) {
                    spread.bandSamples = band;
                    const auto status = JuicerCuda::spread_dir(spread, 0, {raw, work, arrival});
                    if (status != cudaSuccess) {
                        check_cuda(cudaEventDestroy(probe.start));
                        check_cuda(cudaEventDestroy(probe.end));
                        FAIL() << "stopped on " << cudaGetErrorString(status);
                    }
                    ASSERT_EQ(download(spread.fault, 1)[0], 0);
                    if (reference.empty()) {
                        const auto whole = download(arrival, count);
                        ASSERT_TRUE(complete_arrival(whole));
                        reference = whole;
                    } else {
                        exact(arrival, reference);
                        ASSERT_FALSE(HasFailure());
                    }
                    check_cuda(cudaMemset(arrival, 255, sizeof(float) * count));
                    check_cuda(cudaMemset(work, 255, sizeof(float) * count));
                }
                maximum = std::max(maximum, probe.maximum);
                check_cuda(cudaEventDestroy(probe.start));
                check_cuda(cudaEventDestroy(probe.end));
            }
            std::printf("length=%d worst=%.6f\n", length, maximum);
            if (length < JuicerCuda::kDirBandSamples) {
                ASSERT_LT(maximum, 24.0f) << "stop before doubling";
            }
        }
    }
    TEST(DirSpread, FailedLaunch) {
        Storage storage;
        const auto& row = records().at("spread").at(2);
        const auto spread = plan(storage, row, 1);
        auto source = bottom_up(row, "source");
        source.back() = std::numeric_limits<float>::infinity();
        auto* raw = storage.upload(source, source.size());
        auto* work = storage.allocate<float>(source.size());
        auto* arrival = storage.allocate<float>(source.size());
        Observation probe{};
        probe.refuse = 2;
        probe.flag = spread.fault;
        const Observe observe(probe);
        EXPECT_EQ(JuicerCuda::spread_dir(spread, 2, {raw, work, arrival}), cudaErrorInvalidConfiguration);
        EXPECT_EQ(probe.launches, 2);
        EXPECT_EQ(probe.first, "short rows");
        EXPECT_EQ(download(spread.fault, 1)[0], 0x300);
    }
} // namespace

namespace JuicerTest {
    cudaError_t before_dir_pass(const char*, cudaStream_t stream) {
        if (observation && ++observation->launches == observation->refuse) {
            return cudaErrorInvalidConfiguration;
        }
        return observation && observation->start ? cudaEventRecord(observation->start, stream) : cudaSuccess;
    }

    cudaError_t after_dir_pass(const char* stage, cudaStream_t stream) {
        if (observation && observation->end) {
            check_cuda(cudaEventRecord(observation->end, stream));
            check_cuda(cudaEventSynchronize(observation->end));
            float ms = 0;
            check_cuda(cudaEventElapsedTime(&ms, observation->start, observation->end));
            observation->maximum = std::max(ms, observation->maximum);
            std::printf("pass=%s ms=%.6f\n", stage, ms);
            std::fflush(stdout);
            if (!(ms < 50)) {
                return cudaErrorNotReady;
            }
        }
        if (observation && observation->simulateStop) {
            return cudaErrorNotReady;
        }
        if (observation && observation->launches == observation->poisonAfter) {
            check_cuda(cudaMemsetAsync(observation->poison, 255, sizeof(float), stream));
        }
        if (observation && observation->flag && observation->first.empty()) {
            observation->fault = download(observation->flag, 1)[0];
            if (observation->fault) {
                observation->first = stage;
            }
        }
        return cudaSuccess;
    }
} // namespace JuicerTest
