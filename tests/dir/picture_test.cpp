#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "../ofx/production_images.h"
#include "juicer_ofx_api.h"
#include "picture_reference.h"
#include "record_words.h"

namespace {
    using Json = nlohmann::json;
    using JuicerTest::decode;
    using JuicerTest::DirPixel;
    using JuicerTest::DirReference;

    constinit thread_local DirReference* submitted = nullptr;

    const Json& developments() {
        static const auto films = Json::parse(std::ifstream(JUICER_DIR_REFERENCE "/curves.json"));
        return films;
    }

    const Json& tables() {
        static const auto records = Json::parse(std::ifstream(JUICER_DIR_REFERENCE "/activation.json"));
        return records;
    }

    void equal_words(const std::vector<float>& values, const Json& words) {
        const auto expected = decode<float>(words);
        ASSERT_EQ(values.size(), expected.size());
        ASSERT_EQ(std::memcmp(values.data(), expected.data(), values.size() * sizeof(float)), 0);
    }

    void check_tables(const Json& record, const DirReference& actual, const Json& axis, const Json& normalized) {
        ASSERT_NO_FATAL_FAILURE(equal_words(actual.axis, axis));
        std::vector<float> densities, weights;
        for (std::size_t i = 0; i < actual.axis.size(); ++i) {
            for (const auto& channel : actual.channels) {
                densities.push_back(channel.density.at(i));
            }
        }
        ASSERT_NO_FATAL_FAILURE(equal_words(densities, normalized));
        for (unsigned i = 0; i < 3; ++i) {
            const auto& channel = actual.channels[i];
            ASSERT_NO_FATAL_FAILURE(equal_words(channel.shares, record.at("shares").at(i)));
            for (const auto& receiver : actual.channels) {
                weights.push_back(receiver.weights[i]);
            }
            const auto scale = decode<double>(record.at("scale").at(i));
            ASSERT_EQ(scale.size(), channel.scale.size());
            for (std::size_t j = 0; j < scale.size(); ++j) {
                ASSERT_NEAR(scale[j], channel.scale[j], 1e-14);
                if (j) {
                    ASSERT_GT(channel.scale[j], channel.scale[j - 1]);
                }
            }
            std::uint64_t digest = 14695981039346656037ULL;
            for (const double entry : channel.hold) {
                ASSERT_TRUE(std::isfinite(entry));
                for (auto byte : std::bit_cast<std::array<unsigned char, 8>>(entry)) {
                    digest = (digest ^ byte) * 1099511628211ULL;
                }
            }
            ASSERT_EQ(digest, std::stoull(record.at("hold_digest").at(i).get<std::string>(), nullptr, 16));
        }
        ASSERT_NO_FATAL_FAILURE(equal_words(weights, record.at("weights")));
    }

    class DirProduction : public testing::Test {
    protected:
        void SetUp() override {
            ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
            plugin = fj_ofx_plugin(0);
            ASSERT_NE(plugin, nullptr);
            plugin->setHost(host.binding());
            ASSERT_EQ(plugin->mainEntry(kOfxActionLoad, nullptr, nullptr, nullptr), kOfxStatOK);
            loaded = true;
            ASSERT_EQ(plugin->mainEntry(kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args(), nullptr), kOfxStatOK);
        }

        void TearDown() override {
            if (effect) {
                close();
            }
            if (loaded) {
                EXPECT_EQ(plugin->mainEntry(kOfxActionUnload, nullptr, nullptr, nullptr), kOfxStatOK);
            }
        }

        void open(ofx_test::Case test, const std::string& stock, bool inspectPixels = true) {
            renderCase = test;
            source = ofx_test::initial_source(test);
            const auto n = static_cast<std::size_t>(test.width) * test.height;
            if (inspectPixels) {
                pixels.resize(n);
                ASSERT_EQ(cudaMalloc(&devicePixels, n * sizeof(DirPixel)), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&exposure, 3 * n * sizeof(float)), cudaSuccess);
            }
            ASSERT_EQ(cudaMalloc(&images.source, source.size() * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&images.destination, source.size() * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(images.source, source.data(), source.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            effect = host.create_effect();
            ofx_test::author_parameters(host, effect, test);
            host.set_value(effect, "FilmProfileKey", {stock});
            host.set_value(effect, "GlareActive", {0});
            ASSERT_EQ(plugin->mainEntry(kOfxActionCreateInstance, effect, nullptr, nullptr), kOfxStatOK);
            ofx_test::configure(host, effect, test, images);
            host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {});
        }

        void close() {
            EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            for (const auto observe : {JuicerTest::observe_source, JuicerTest::observe_development, JuicerTest::observe_scan}) {
                EXPECT_EQ(observe({}), cudaSuccess);
            }
            EXPECT_EQ(plugin->mainEntry(kOfxActionDestroyInstance, effect, nullptr, nullptr), kOfxStatOK);
            effect = nullptr;
            EXPECT_EQ(cudaFree(devicePixels), cudaSuccess);
            EXPECT_EQ(cudaFree(exposure), cudaSuccess);
            exposure = nullptr;
            devicePixels = nullptr;
            EXPECT_EQ(cudaFree(images.destination), cudaSuccess);
            EXPECT_EQ(cudaFree(images.source), cudaSuccess);
        }

        void submit() {
            reference = {};
            submitted = &reference;
            const auto status = plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr);
            submitted = nullptr;
            ASSERT_EQ(status, kOfxStatOK);
            ASSERT_FALSE(host.callback_error());
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            ASSERT_EQ(reference.calls, 1);
        }

        void render(const std::vector<float>& raw = {}) {
            const auto size = pixels.size();
            ASSERT_EQ(cudaMemset(devicePixels, 0xff, size * sizeof(DirPixel)), cudaSuccess);
            if (!raw.empty()) {
                ASSERT_EQ(raw.size(), 3 * size);
                ASSERT_EQ(cudaMemcpy(exposure, raw.data(), raw.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            }
            for (const auto observe : {JuicerTest::observe_source, JuicerTest::observe_development, JuicerTest::observe_scan}) {
                ASSERT_EQ(observe({raw.empty() ? nullptr : exposure, devicePixels, size}), cudaSuccess);
            }
            ASSERT_NO_FATAL_FAILURE(submit());
            ASSERT_EQ(cudaMemcpy(pixels.data(), devicePixels, size * sizeof(DirPixel), cudaMemcpyDeviceToHost), cudaSuccess);
            if (!raw.empty()) {
                for (std::size_t i = 0; i < size; ++i) {
                    for (int c = 0; c < 3; ++c) {
                        ASSERT_EQ(std::bit_cast<std::uint32_t>(raw[3 * i + c]), std::bit_cast<std::uint32_t>(pixels[i].raw[c]))
                            << "pixel " << i << " channel " << c << " spread " << reference.spread.active;
                    }
                }
            }
            ASSERT_NO_FATAL_FAILURE(reference.check_picture(pixels, renderCase.width, renderCase.height));
        }

        void read_picture(std::vector<float>& picture) {
            const auto row = static_cast<std::size_t>(renderCase.width) * renderCase.components;
            const auto pitch = (row + ofx_test::kProductionPitchPadding) * sizeof(float);
            picture.resize(row * renderCase.height);
            ASSERT_EQ(cudaMemset(images.destination, 0xff, source.size() * sizeof(float)), cudaSuccess);
            ASSERT_NO_FATAL_FAILURE(submit());
            ASSERT_EQ(cudaMemcpy2D(picture.data(), row * sizeof(float), images.destination, pitch, row * sizeof(float), renderCase.height, cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_TRUE(std::all_of(picture.begin(), picture.end(), [](float v) {
                return std::isfinite(v);
            }));
        }

        void grey_probes(double gamma) {
            host.set_value(effect, "FilmGammaFactor", {gamma});
            const float knot = reference.axis.at(71);
            const float interior = (knot + reference.axis.at(72)) / 2.F;
            for (const float x : {std::nextafter(knot, -INFINITY), knot, std::nextafter(knot, INFINITY), interior}) {
                const std::vector<float> grey(3 * pixels.size(), x / static_cast<float>(gamma));
                host.set_value(effect, "CouplersActive", {0});
                ASSERT_NO_FATAL_FAILURE(render(grey));
                const auto off = pixels;
                host.set_value(effect, "CouplersActive", {1});
                for (double core : {0., 200.}) {
                    host.set_value(effect, "CouplersDiffusionSizeUm", {core});
                    ASSERT_NO_FATAL_FAILURE(render(grey));
                    ASSERT_GT(reference.recipe, 1U);
                    ASSERT_EQ(reference.spread.active, core > 0.);
                    for (std::size_t i = 0; i < pixels.size(); ++i) {
                        ASSERT_EQ(std::memcmp(off[i].density, pixels[i].density, 3 * sizeof(float)), 0);
                    }
                }
            }
            host.set_value(effect, "FilmGammaFactor", {1.});
        }

        void ramp(const Json& record, const Json& axis, const Json& normalized) {
            std::vector<float> raw;
            const auto& samples = record.at("pixels");
            ASSERT_TRUE(samples.size() == 3 || samples.size() == pixels.size());
            for (std::size_t i = 0; i < pixels.size(); ++i) {
                const auto rgb = decode<float>(samples.at(i % samples.size()).at("raw"));
                raw.insert(raw.end(), rgb.begin(), rgb.end());
            }
            for (double core : {0., 200.}) {
                SCOPED_TRACE(core);
                host.set_value(effect, "CouplersDiffusionSizeUm", {core});
                ASSERT_NO_FATAL_FAILURE(render(raw));
                ASSERT_EQ(reference.spread.active, core > 0.);
                ASSERT_NO_FATAL_FAILURE(check_tables(record, reference, axis, normalized));
            }
        }

        ofx_test::InstanceHost host;
        OfxPlugin* plugin = nullptr;
        bool loaded = false;
        OfxImageEffectHandle effect = nullptr;
        ofx_test::Case renderCase{};
        ofx_test::ImageBuffers images{};
        std::vector<float> source;
        std::vector<DirPixel> pixels;
        DirReference reference;
        DirPixel* devicePixels = nullptr;
        float* exposure = nullptr;
    };

    constexpr std::array kRoutes{
        ofx_test::Case{"negative-direct", "negative-direct", "NegativeDirectScan", 0, 3},
        ofx_test::Case{"negative-print", "negative-print", "NegativePrintScan", 1, 4},
        ofx_test::Case{"positive-direct", "positive-direct", "PositiveDirectScan", 0, 3},
        ofx_test::Case{"positive-print", "positive-print", "PositivePrintScan", 0, 4}};

    TEST_F(DirProduction, Ordinary) {
        for (const auto& test : kRoutes) {
            SCOPED_TRACE(test.route);
            const bool slide = std::string_view(test.route).starts_with("Positive");
            ASSERT_NO_FATAL_FAILURE(open(test, slide ? "fujifilm_provia_100f" : "kodak_portra_400"));
            std::vector<std::uint32_t> first;
            for (int repeat = 0; repeat < 2; ++repeat) {
                ASSERT_NO_FATAL_FAILURE(render());
                ASSERT_TRUE(reference.spread.active);
                std::vector<std::uint32_t> words(static_cast<std::size_t>(test.width) * test.height * test.components);
                const auto row = static_cast<std::size_t>(test.width) * test.components;
                ASSERT_EQ(cudaMemcpy2D(words.data(), row * sizeof(float), images.destination, (row + ofx_test::kProductionPitchPadding) * sizeof(float), row * sizeof(float), test.height, cudaMemcpyDeviceToHost), cudaSuccess);
                if (repeat) {
                    ASSERT_EQ(words, first);
                } else {
                    first = words;
                }
            }
            ASSERT_NO_FATAL_FAILURE(close());
        }
    }

    TEST_F(DirProduction, FilterThresholds) {
        auto test = kRoutes.front();
        test.width = 3840;
        test.height = 2160;
        ASSERT_NO_FATAL_FAILURE(open(test, "kodak_portra_400", false));
        host.set_value(effect, "CameraFilmFormatMm", {35.});
        std::vector<float> first;
        std::vector<float> next;
        for (double tail : {17.94680362299816, 105.35568077830756}) {
            SCOPED_TRACE(tail);
            const bool reduced = tail > 100.;
            const int slot = reduced ? 3 : 2;
            host.set_value(effect, "CouplersDiffusionTailUm", {tail});
            ASSERT_NO_FATAL_FAILURE(read_picture(first));
            const auto plan = reference.spread;
            ASSERT_TRUE(plan.active);
            ASSERT_TRUE(plan.parts[slot].participating);
            ASSERT_EQ(plan.parts[slot].sigma_px, reduced ? 16. : 3.);
            ASSERT_EQ(plan.parts[slot].reduced, reduced);
            ASSERT_EQ(plan.parts[slot].filter, FJ_DIR_WIDE);
            for (int repeat = 0; repeat < 2; ++repeat) {
                if (repeat) {
                    const double below = std::nextafter(tail, 0.);
                    ASSERT_EQ(static_cast<float>(below), static_cast<float>(tail));
                    host.set_value(effect, "CouplersDiffusionTailUm", {below});
                    ASSERT_NO_FATAL_FAILURE(read_picture(next));
                    ASSERT_NE(reference.spread.hash, plan.hash);
                    ASSERT_FALSE(reference.spread.parts[slot].reduced);
                    ASSERT_EQ(reference.spread.parts[slot].filter, reduced ? FJ_DIR_WIDE : FJ_DIR_SHORT);
                    host.set_value(effect, "CouplersDiffusionTailUm", {tail});
                }
                ASSERT_NO_FATAL_FAILURE(read_picture(next));
                ASSERT_EQ(reference.spread.hash, plan.hash);
                ASSERT_EQ(reference.spread.parts[slot].start_identity, plan.parts[slot].start_identity);
                ASSERT_EQ(std::memcmp(first.data(), next.data(), first.size() * sizeof(float)), 0);
            }
        }
        const auto initial = reference;
        for (const auto* name : {"CouplersAmount", "FilmGammaFactor", "CameraFilmFormatMm"}) {
            SCOPED_TRACE(name);
            const bool format = std::string_view(name) == "CameraFilmFormatMm";
            const double value = format ? 35. : 1.;
            host.set_value(effect, name, {std::nextafter(value, 0.)});
            ASSERT_NO_FATAL_FAILURE(read_picture(next));
            if (format) {
                ASSERT_NE(reference.spread.pixel_size_um, initial.spread.pixel_size_um);
                ASSERT_NE(reference.spread.hash, initial.spread.hash);
            } else {
                ASSERT_NE(reference.recipe, initial.recipe);
            }
            host.set_value(effect, name, {value});
            ASSERT_NO_FATAL_FAILURE(read_picture(next));
            ASSERT_EQ(reference.recipe, initial.recipe);
            ASSERT_EQ(reference.spread.hash, initial.spread.hash);
            ASSERT_EQ(std::memcmp(first.data(), next.data(), first.size() * sizeof(float)), 0);
        }
        ASSERT_NO_FATAL_FAILURE(close());
    }

    TEST_F(DirProduction, Developments) {
        ASSERT_EQ(developments().size(), 88U);
        unsigned visits = 0;
        for (auto test : kRoutes) {
            test.width = 21;
            test.height = 2;
            const bool slide = std::string_view(test.route).starts_with("Positive");
            ASSERT_NO_FATAL_FAILURE(open(test, slide ? "fujifilm_provia_100f" : "kodak_portra_400"));
            host.set_value(effect, "LinkCameraExposureToPush", {0});
            host.set_value(effect, "CameraFilmFormatMm", {8.});
            for (std::size_t index = 0; index < developments().size(); ++index) {
                const auto& film = developments().at(index);
                if (film.at("positive") != slide) {
                    continue;
                }
                SCOPED_TRACE(test.route);
                SCOPED_TRACE(index);
                host.set_value(effect, "FilmProfileKey", {film.at("stock").get<std::string>()});
                host.set_value(effect, "NegativePush", {decode<double>(film.at("stops")).front()});
                ASSERT_NO_FATAL_FAILURE(ramp(tables().at("stock").at(index), film.at("axis"), film.at("normalized")));
                ASSERT_NO_FATAL_FAILURE(grey_probes(1.));
                ++visits;
            }
            ASSERT_NO_FATAL_FAILURE(close());
        }
        EXPECT_EQ(visits, 176U);
    }

    TEST_F(DirProduction, Reversals) {
        const auto inputs = Json::parse(std::ifstream(JUICER_DIR_REFERENCE "/reversals.json"));
        ASSERT_EQ(inputs.at("cases").size(), 21U);
        for (int route = 0; route < 2; ++route) {
            auto test = kRoutes[route];
            test.width = 21;
            test.height = 2;
            ASSERT_NO_FATAL_FAILURE(open(test, "kodak_vision3_50d"));
            host.set_value(effect, "LinkCameraExposureToPush", {0});
            host.set_value(effect, "CameraFilmFormatMm", {8.});
            for (std::size_t i = 0; i < inputs.at("cases").size(); ++i) {
                const auto& request = inputs.at("cases").at(i);
                SCOPED_TRACE(request.dump());
                SCOPED_TRACE(test.route);
                const auto film = std::find_if(developments().begin(), developments().end(), [&](const Json& row) {
                    return row.at("stock") == request.at("stock") && row.at("stops") == "0000000000000000";
                });
                ASSERT_NE(film, developments().end());
                const double amount = decode<float>(request.at("amount")).front();
                const double multiplier = request.at("multiplier").get<double>();
                host.set_value(effect, "FilmProfileKey", {request.at("stock").get<std::string>()});
                host.set_value(effect, "NegativePush", {request.at("hundredths").get<int>() / 100.});
                host.set_value(effect, "CouplersAmount", {amount});
                host.set_value(effect, "CouplersInhibitionSameLayer", {multiplier});
                host.set_value(effect, "CouplersInhibitionInterlayer", {multiplier});
                const auto& normalized = inputs.at("normalized").at(request.at("curve").get<int>());
                ASSERT_NO_FATAL_FAILURE(ramp(tables().at("reversals").at(i), film->at("axis"), normalized));
                ASSERT_NO_FATAL_FAILURE(grey_probes(1.));
                std::printf("PR 5 %s %s passed\n", test.route, request.dump().c_str());
            }
            ASSERT_NO_FATAL_FAILURE(close());
        }
    }

    TEST_F(DirProduction, CameraAndGrey) {
        for (auto test : kRoutes) {
            SCOPED_TRACE(test.route);
            test.width = 21;
            test.height = 2;
            const bool slide = std::string_view(test.route).starts_with("Positive");
            ASSERT_NO_FATAL_FAILURE(open(test, slide ? "fujifilm_provia_100f" : "kodak_portra_400"));
            host.set_value(effect, "CameraFilmFormatMm", {8.});
            for (const int halation : {0, 1}) {
                host.set_value(effect, "HalationActive", {halation});
                host.set_value(effect, "CouplersDiffusionSizeUm", {200.});
                host.set_value(effect, "CouplersAmount", {1.});
                ASSERT_NO_FATAL_FAILURE(render());
                ASSERT_TRUE(reference.spread.active);
                host.set_value(effect, "CouplersActive", {0});
                ASSERT_NO_FATAL_FAILURE(render());
                const auto off = pixels;
                host.set_value(effect, "CouplersActive", {1});
                host.set_value(effect, "CouplersAmount", {0.});
                ASSERT_NO_FATAL_FAILURE(render());
                ASSERT_EQ(reference.recipe, 0U);
                for (std::size_t i = 0; i < pixels.size(); ++i) {
                    EXPECT_EQ(std::memcmp(off[i].density, pixels[i].density, 3 * sizeof(float)), 0);
                }
            }
            host.set_value(effect, "CouplersAmount", {1.});
            host.set_value(effect, "CouplersGammaUseStock", {0});
            host.set_value(effect, "CouplersGammaSameLayerRgb", {0., 1., 1.});
            host.set_value(effect, "CouplersInhibitionInterlayer", {0.});
            for (const double gamma : {0.05, 1., 4.}) {
                ASSERT_NO_FATAL_FAILURE(grey_probes(gamma));
                const std::array<float, 3> idle{};
                ASSERT_EQ(reference.channels[0].weights, idle);
            }
            ASSERT_NO_FATAL_FAILURE(close());
        }
    }
} // namespace

void JuicerTest::observe_dir_tables(const FjPreparedHostData* prepared) {
    if (submitted && prepared) {
        submitted->inspect(*prepared);
    }
}
