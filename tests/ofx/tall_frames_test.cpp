#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <set>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string_view>
#include <string>

#include <gtest/gtest.h>

#include "../resource/observed_operations.h"
#include "juicer_ofx_api.h"
#include "Cuda/Film/FilmLaunchers.h"
#include "production_images.h"
#include "tall_frame_pixels.h"

namespace {
    struct Launch {
        std::string kernel;
        dim3 grid;
        dim3 block;
        std::size_t firstRow;
    };

    thread_local std::vector<Launch> launches;
    thread_local std::string_view reject;
    thread_local unsigned occurrence = 0;
    thread_local cudaEvent_t beginEvent = nullptr;
    thread_local cudaEvent_t endEvent = nullptr;
    thread_local cudaError_t launchError = cudaSuccess;
} // namespace

namespace JuicerTest {
    void observe_launch(const void* kernel, dim3& grid, dim3 block, std::size_t firstRow, cudaStream_t stream) {
        const char* name = nullptr;
        ASSERT_EQ(cudaFuncGetName(&name, kernel), cudaSuccess);
        launches.push_back({name, grid, block, firstRow});
        if (!reject.empty() && std::string_view(name).find(reject) != std::string_view::npos && --occurrence == 0) {
            // Refuse the actual launch. The production error path consumes
            // the first error before submitting another round.
            grid.y = 0;
        }
        if (beginEvent) {
            ASSERT_EQ(cudaEventRecord(beginEvent, stream), cudaSuccess);
        }
    }

    void after_launch(cudaError_t status, cudaStream_t stream) {
        if (status != cudaSuccess) {
            launchError = status;
            return;
        }
        if (endEvent) {
            ASSERT_EQ(cudaEventRecord(endEvent, stream), cudaSuccess);
            ASSERT_EQ(cudaEventSynchronize(endEvent), cudaSuccess);
            float ms = 0;
            ASSERT_EQ(cudaEventElapsedTime(&ms, beginEvent, endEvent), cudaSuccess);
            std::size_t free = 0, total = 0;
            ASSERT_EQ(cudaMemGetInfo(&free, &total), cudaSuccess);
            const auto& launch = launches.back();
            std::printf("launch %s grid=%ux%u block=%ux%u row=%zu free=%zu ms=%.6f\n", launch.kernel.c_str(), launch.grid.x, launch.grid.y, launch.block.x, launch.block.y, launch.firstRow, free, ms);
            EXPECT_LT(ms, 150.F);
        }
    }
} // namespace JuicerTest

namespace {
    void check_rounds(const std::vector<Launch>& full, unsigned cap) {
        std::size_t index = 0;
        for (const auto& reference : full) {
            if (reference.kernel.find("fir_scatter_tail_pair") != std::string::npos || reference.kernel.find("integrate_proxy_batch") != std::string::npos) {
                ASSERT_LT(index, launches.size());
                EXPECT_EQ(launches[index].kernel, reference.kernel);
                EXPECT_EQ(launches[index++].grid.y, reference.grid.y);
                std::printf("fixed grid=%ux%u block=%ux%u %s\n", reference.grid.x, reference.grid.y, reference.block.x, reference.block.y, reference.kernel.c_str());
                continue;
            }
            constexpr std::string_view striding[] = {"camera_film_linear_exposure_kernel", "develop_camera_film_linear_density_kernel", "grain_blur_vertical_accumulate_kernel", "grain_blur_vertical_accumulate_weighted_kernel", "scan_linear_density_rgb_kernel", "optics_unsharp_vertical_combine_kernel", "develop_print_density_kernel", "build_enlarger_print_linear_exposure_kernel", "develop_print_density_from_enlarger_linear_kernel", "optics_glare_generate_kernel", "optics_blur_horizontal_kernel", "optics_blur_vertical_kernel"};
            const bool stride = std::ranges::any_of(striding, [&](auto name) {
                return reference.kernel.find(name) != std::string::npos;
            });
            const auto tile = reference.kernel.find("optics_unsharp_five_tap_kernel") != std::string::npos ? 32U : reference.block.y;
            for (unsigned row = 0; row < reference.grid.y; row += cap) {
                ASSERT_LT(index, launches.size());
                const auto& launch = launches[index++];
                EXPECT_EQ(launch.kernel, reference.kernel);
                EXPECT_EQ(launch.block.x, reference.block.x);
                EXPECT_EQ(launch.block.y, reference.block.y);
                EXPECT_EQ(launch.grid.x, reference.grid.x);
                EXPECT_EQ(launch.grid.y, std::min(cap, reference.grid.y - row));
                EXPECT_EQ(launch.firstRow, row * tile);
                if (stride) {
                    break;
                }
            }
            std::printf("cap=%u grid=%ux%u block=%ux%u rounds=%u %s\n", cap, reference.grid.x, reference.grid.y, reference.block.x, reference.block.y, stride ? 1U : (reference.grid.y + cap - 1) / cap, reference.kernel.c_str());
        }
        ASSERT_EQ(index, launches.size());
    }

    // Some combinations of kernel pointer equality and cyan radii cannot
    // be authored independently through OFX. Bind those at the prepared API.
    TEST(LegacyGrain, PreparedLayers) {
        constexpr int width = 67;
        constexpr int height = 193;
        constexpr std::size_t count = static_cast<std::size_t>(width) * height;
        constexpr std::size_t bytes = count * sizeof(float);
        float* memory = nullptr;
        ASSERT_EQ(cudaMalloc(&memory, 8 * bytes + sizeof(JuicerCuda::GrainFrameUniforms)), cudaSuccess);
        const std::unique_ptr<float, decltype(&cudaFree)> owner(memory, cudaFree);
        auto* tables = memory + 7 * count;
        constexpr float values[]{0, 1, 2, 0, 0.2F, 0.7F, 0, 0.3F, 0.6F, 0, 0.5F, 0.7F, 0.13F, 0.59F, 0.28F, 0.21F, 0.72F, 0.07F, 0.31F, 0.42F, 0.27F, 0.03F, 0.1F, 0.59F, 0.2F, 0.08F, 0.05F, 0.1F, 0.15F, 0.4F, 0.15F, 0.1F, 0.05F};
        ASSERT_EQ(cudaMemcpy(tables, values, sizeof(values), cudaMemcpyHostToDevice), cudaSuccess);
        JuicerCuda::GrainPayload grain;
        grain.active = 1;
        grain.sublayersActive = 1;
        grain.pixelSizeUm = 6.48F;
        grain.seedBase = 73;
        grain.seedBaseNext = 74;
        grain.frameUniforms = reinterpret_cast<JuicerCuda::GrainFrameUniforms*>(memory + 8 * count);
        grain.chromaMix = 1.F;
        grain.chromaIndWeight = 1.F;
        grain.amplitude = 1.F;
        grain.sizeMixWeightFine = 0.63F;
        grain.sizeMixWeight = 0.37F;
        grain.sizeMixScale = 1.75F;
        grain.sizeMixGain = 1.125F;
        JuicerCuda::GrainKernelPayload prepared;
        prepared.blurRadius = 2;
        prepared.blurKernel = tables + 21;
        prepared.blurRadiusCoarse = 3;
        prepared.blurKernelCoarse = tables + 26;
        std::vector<float> input(count * 3), control(input.size()), actual(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<float>(i % 311) / 173.F;
        }
        std::set<std::string> seen;
        for (int variant = 0; variant < 4; ++variant) {
            for (int channel = 0; channel < 3; ++channel) {
                grain.densityMin[channel] = -0.07F;
                grain.densityMax[channel] = 2.F;
                grain.nParticles[channel] = 30.F;
                grain.odParticle[channel] = 0.05F;
                grain.uniformity[channel] = 0.5F;
                grain.densityCurveCmy[channel] = {tables, tables, 3, 0, 2};
                for (int layer = 0; layer < 3; ++layer) {
                    grain.densityCurvesLayers[layer][channel] = tables + 3U * static_cast<std::size_t>(layer + 1);
                    grain.densityMaxLayers[layer][channel] = 0.7F;
                    grain.nParticlesLayers[layer][channel] = 12.F + static_cast<float>(layer);
                    grain.odParticleLayers[layer][channel] = 0.04F;
                    const bool large = variant == 3 || (variant == 2 && layer == 2);
                    prepared.dyeRadius[layer][channel] = large ? 2 : 1;
                    prepared.dyeKernel[layer][channel] = tables + (large ? 21 : 12 + (variant == 0 ? 0 : 3 * layer));
                }
            }
            for (const auto time : {0.F, 0.375F}) {
                grain.timeAlpha = time;
                for (const int debug : {0, 1}) {
                    grain.debugView = debug;
                    std::printf("prepared Legacy variant=%d time=%g debug=%d\n", variant, time, debug);
                    std::vector<Launch> full;
                    for (const auto cap : {65535U, 3U, 5U}) {
                        JuicerTest::calls.imageBlockRows = cap;
                        launches.clear();
                        ASSERT_EQ(cudaMemset(memory, 0xff, 7 * bytes), cudaSuccess);
                        ASSERT_EQ(cudaMemcpy(memory, input.data(), 3 * bytes, cudaMemcpyHostToDevice), cudaSuccess);
                        ASSERT_EQ(juicer_cuda_apply_legacy_grain(&grain, &prepared, width, height, memory, memory + count, memory + 2 * count, memory + 3 * count, memory + 4 * count, memory + 5 * count, memory + 6 * count, nullptr, nullptr), cudaSuccess);
                        ASSERT_EQ(cudaMemcpy(actual.data(), memory, 3 * bytes, cudaMemcpyDeviceToHost), cudaSuccess);
                        ASSERT_TRUE(std::ranges::all_of(actual, [](float v) {
                            return std::isfinite(v);
                        }));
                        if (cap == 65535) {
                            control = actual;
                            full = launches;
                            for (const auto& item : full) {
                                seen.insert(item.kernel);
                            }
                        } else {
                            ASSERT_EQ(std::memcmp(control.data(), actual.data(), 3 * bytes), 0);
                            ASSERT_NO_FATAL_FAILURE(check_rounds(full, cap));
                        }
                    }
                }
            }
        }
        JuicerTest::calls.imageBlockRows = 65535;
        for (const auto* name : {"grain_layer_kernel", "grain_layer_current_frame_kernel", "grain_layer_triplet_kernel", "grain_layer_triplet_current_frame_kernel", "grain_layer_triplet_scale_pair_kernel", "grain_blur_vertical_accumulate_kernel", "grain_blur_vertical_accumulate_weighted_kernel", "optics_blur_horizontal_kernel"}) {
            EXPECT_TRUE(std::ranges::any_of(seen, [&](const auto& kernel) {
                return kernel.find(name) != std::string::npos;
            })) << name;
        }
        for (const auto* name : {"grain_cyan_layers_kernel", "grain_blur_tiled_kernel"}) {
            EXPECT_EQ(std::ranges::count_if(seen, [&](const auto& kernel) {
                          return kernel.find(name) != std::string::npos;
                      }),
                      2)
                << name;
        }
    }

    class TallFrames : public testing::Test {
    protected:
        void SetUp() override {
            ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
            plugin = fj_ofx_plugin(0);
            ASSERT_NE(plugin, nullptr);
            plugin->setHost(host.binding());
            (void)host.set_message_callback([this](std::string_view, std::string_view, std::string_view diagnostic) {
                message = diagnostic;
                std::printf("OFX %.*s\n", static_cast<int>(diagnostic.size()), diagnostic.data());
                return kOfxStatOK;
            });
            ASSERT_EQ(plugin->mainEntry(kOfxActionLoad, nullptr, nullptr, nullptr), kOfxStatOK);
            loaded = true;
            ASSERT_EQ(plugin->mainEntry(kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args(), nullptr), kOfxStatOK);
        }

        void TearDown() override {
            EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            if (effect) {
                EXPECT_EQ(plugin->mainEntry(kOfxActionDestroyInstance, effect, nullptr, nullptr), kOfxStatOK);
            }
            if (loaded) {
                EXPECT_EQ(plugin->mainEntry(kOfxActionUnload, nullptr, nullptr, nullptr), kOfxStatOK);
            }
            if (beginEvent) {
                EXPECT_EQ(cudaEventDestroy(beginEvent), cudaSuccess);
                EXPECT_EQ(cudaEventDestroy(endEvent), cudaSuccess);
                beginEvent = endEvent = nullptr;
            }
            EXPECT_EQ(cudaFree(images.destination), cudaSuccess);
            EXPECT_EQ(cudaFree(images.source), cudaSuccess);
        }

        void open(const char* route, int width, int height, bool device = false) {
            picture = {route, route, route, 0, 4, width, height};
            auto* const candidate = host.create_effect();
            ofx_test::author_parameters(host, candidate, picture);
            host.set_value(candidate, "CouplersActive", {0});
            host.set_value(candidate, "CouplersDiffusionSizeUm", {0.0});
            host.set_value(candidate, "CouplersDiffusionTailWeight", {0.0});
            host.set_value(candidate, "GlareActive", {0});
            ASSERT_EQ(plugin->mainEntry(kOfxActionCreateInstance, candidate, nullptr, nullptr), kOfxStatOK);
            effect = candidate;
            bytes = (static_cast<std::size_t>(width) * 4 + ofx_test::kProductionPitchPadding) * height * sizeof(float);
            if (!device) {
                source = ofx_test::initial_source(picture);
            }
            ASSERT_EQ(cudaMalloc(&images.source, bytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&images.destination, bytes), cudaSuccess);
            if (!device) {
                ASSERT_EQ(cudaMemcpy(images.source, source.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
            }
            ofx_test::configure(host, effect, picture, images);
            host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {});
        }

        void draw() {
            const auto before = std::chrono::steady_clock::now();
            ASSERT_EQ(cudaMemset(images.destination, 0xff, bytes), cudaSuccess);
            host.clear_calls();
            launches.clear();
            ASSERT_EQ(plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr), kOfxStatOK);
            ASSERT_FALSE(host.callback_error());
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            std::set<std::string> reads;
            for (const auto& read : host.parameter_reads()) {
                ASSERT_EQ(read.time, picture.time) << read.name;
                ASSERT_TRUE(reads.insert(read.name).second) << read.name;
            }
            ASSERT_TRUE(reads.contains("Exposure"));
            std::size_t free = 0, total = 0;
            ASSERT_EQ(cudaMemGetInfo(&free, &total), cudaSuccess);
            const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count();
            std::printf("draw %s %dx%d cap=%u timed=%zu launches=%zu free=%zu elapsed_ms=%.3f\n", picture.route, picture.width, picture.height, JuicerTest::calls.imageBlockRows, reads.size(), launches.size(), free, ms);
        }

        void render(std::vector<float>& output) {
            ASSERT_NO_FATAL_FAILURE(draw());
            ASSERT_EQ(cudaMemcpy(output.data(), images.destination, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_TRUE(ofx_test::alpha_preserved(source, output, picture));
            const auto pitch = static_cast<std::size_t>(picture.width) * 4 + ofx_test::kProductionPitchPadding;
            for (int y = 0; y < picture.height; ++y) {
                const auto* row = output.data() + static_cast<std::size_t>(y) * pitch;
                ASSERT_TRUE(std::all_of(row, row + 4U * static_cast<std::size_t>(picture.width), [](float x) {
                    return std::isfinite(x);
                })) << y;
            }
        }

        void compare(std::initializer_list<std::string_view> expected = {}) {
            std::vector<float> control(source.size()), actual(source.size());
            auto& limit = JuicerTest::calls.imageBlockRows;
            limit = 65535;
            ASSERT_NO_FATAL_FAILURE(render(control));
            const auto full = launches;
            ASSERT_FALSE(full.empty());
            for (const auto name : expected) {
                EXPECT_TRUE(std::ranges::any_of(full, [&](const Launch& item) {
                    return item.kernel.find(name) != std::string::npos;
                })) << name;
            }
            for (const auto cap : {3U, 5U}) {
                limit = cap;
                ASSERT_NO_FATAL_FAILURE(render(actual));
                ASSERT_EQ(std::memcmp(control.data(), actual.data(), bytes), 0);
                ASSERT_NO_FATAL_FAILURE(check_rounds(full, cap));
            }
            limit = 65535;
            std::printf("%s %dx%d %zu bytes matched\n", picture.route, picture.width, picture.height, bytes);
        }

        void ordinary(const char* route) {
            ASSERT_NO_FATAL_FAILURE(open(route, 67, 193));
            ASSERT_NO_FATAL_FAILURE(compare());
            ASSERT_NE(launches.front().kernel.find("pipeline_direct_kernel"), std::string::npos);
            JuicerTest::calls.imageBlockRows = 3;
            reject = "pipeline_direct_kernel";
            occurrence = 2;
            launches.clear();
            const auto status = plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr);
            reject = {};
            EXPECT_EQ(status, kOfxStatErrFatal);
            const bool print = std::string_view(route) == "NegativePrintScan";
            EXPECT_TRUE(message.starts_with(print ? "focused print pipeline launch failed" : "direct negative pipeline launch failed"));
            EXPECT_EQ(launchError, JuicerTest::zero_grid_status());
            EXPECT_EQ(launches.size(), 2U);
            ASSERT_NO_FATAL_FAILURE(compare());
            host.set_value(effect, "CouplersActive", {1});
            ASSERT_NO_FATAL_FAILURE(compare({"pipeline_direct_kernel"}));
            host.set_value(effect, "HalationActive", {1});
            launchError = cudaSuccess;
            reject = "camera_film_linear_exposure_kernel";
            occurrence = 1;
            launches.clear();
            const auto failed = plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr);
            reject = {};
            EXPECT_EQ(failed, kOfxStatErrFatal);
            EXPECT_TRUE(message.starts_with(print ? "print camera film-linear exposure launch failed" : "direct camera film-linear exposure launch failed"));
            EXPECT_EQ(launchError, JuicerTest::zero_grid_status());
            EXPECT_EQ(launches.size(), 1U);
            ASSERT_NO_FATAL_FAILURE(compare());
            host.set_value(effect, "CameraFilmFormatMm", {8.0});
            host.set_value(effect, "ScannerLensBlurSigmaPx", {0.5});
            host.set_value(effect, "ScannerUnsharpMask", {0.5, 0.7});
            ASSERT_NO_FATAL_FAILURE(compare({"fir_vertical", "fir_horizontal_accumulate", "back_reflection_finalize"}));
            host.set_value(effect, "GrainActive", {1});
            ASSERT_NO_FATAL_FAILURE(compare());
        }

        void geometry(int x, int y, double scale) {
            const std::vector<ofx_test::InstanceValue> bounds{x, y, x + picture.width, y + picture.height};
            host.set_property(host.action_args(), kOfxImageEffectPropRenderWindow, bounds);
            host.set_property(host.action_args(), kOfxImageEffectPropRenderScale, {scale, scale});
            for (const auto* clip : {"Source", "Output"}) {
                host.set_image_property(effect, clip, kOfxImagePropBounds, bounds);
                host.set_image_property(effect, clip, kOfxImagePropRegionOfDefinition, bounds);
                host.set_image_property(effect, clip, kOfxImageEffectPropRenderScale, {scale, scale});
                host.set_clip_region(effect, clip, OfxRectD{x / scale, y / scale, (x + picture.width) / scale, (y + picture.height) / scale});
            }
        }

        void optics(const char* route) {
            ASSERT_NO_FATAL_FAILURE(open(route, 66, 1538));
            geometry(-17, 11, 1.0);
            host.set_value(effect, "CameraFilmFormatMm", {8.0});
            host.set_value(effect, "HalationActive", {1});
            host.set_value(effect, "GlareActive", {1});
            host.set_value(effect, "ScannerLensBlurSigmaPx", {0.5});
            host.set_value(effect, "ScannerUnsharpMask", {0.5, 0.7});
            host.set_value(effect, "GrainModel", {std::string("film_v1")});
            host.set_value(effect, "GrainActive", {1});
            ASSERT_NO_FATAL_FAILURE(compare({"bounce_downsample", "bounce_reconstruct_finalize", "fir_scatter_tail_pair", "apply_quad", "clear_plane", "optics_blur_horizontal", "optics_blur_vertical", "unsharp_five_tap", "focused_scan_output_encode"}));
            host.set_value(effect, "GrainActive", {0});
            host.set_value(effect, "HalationReflectionSource", {1});
            host.set_value(effect, "HalationStrengthRgb", {0.015, 0.005, 0.0});
            for (int count : {4, 5}) {
                host.set_value(effect, "HalationBounceCount", {count});
                ASSERT_NO_FATAL_FAILURE(compare({"bounce_reconstruct_kernel"}));
            }
        }

        void materialize(const char* route) {
            ASSERT_NO_FATAL_FAILURE(open(route, 67, 193));
            geometry(-17, 11, 1.0);
            host.set_value(effect, "HalationActive", {1});
            host.set_value(effect, "HalationAmount", {0.0});
            host.set_value(effect, "HalationScatterAmount", {0.0});
            host.set_value(effect, "HalationHighlightBoostEv", {1.0});
            ASSERT_NO_FATAL_FAILURE(compare({"camera_film_linear_exposure", "pipeline_carrier"}));
            host.set_value(effect, "HalationHighlightBoostEv", {0.0});
            host.set_value(effect, "HalationActive", {0});
            host.set_value(effect, "ScannerLensBlurSigmaPx", {0.5});
            host.set_value(effect, "ScannerUnsharpMask", {1.5, 0.7});
            host.set_value(effect, "CouplersActive", {1});
            // The fused scanner consumes spatial DIR. This small frame
            // deliberately enables spread on both routes.
            host.set_value(effect, "CouplersDiffusionSizeUm", {20.0});
            host.set_value(effect, "CouplersDiffusionTailWeight", {0.03});
            ASSERT_NO_FATAL_FAILURE(compare({"optics_unsharp_vertical_combine", "pipeline_direct_kernel"}));
            host.set_value(effect, "CouplersActive", {0});
            host.set_value(effect, "FilmDustAmount", {0.8});
            ASSERT_NO_FATAL_FAILURE(compare({"focused_capture_film_density", "apply_film_defects"}));
            host.set_value(effect, "GateDustAmount", {0.8});
            ASSERT_NO_FATAL_FAILURE(compare({"focused_capture_film_density", "apply_film_defects", "gate_defect_transmittance"}));
        }

        std::string message;
        ofx_test::InstanceHost host;
        OfxPlugin* plugin = nullptr;
        bool loaded = false;
        OfxImageEffectHandle effect = nullptr;
        ofx_test::Case picture;
        ofx_test::ImageBuffers images;
        std::vector<float> source;
        std::size_t bytes = 0;
    };

    struct Extent {
        int width;
        int height;
    };

    class TallPicture : public TallFrames, public testing::WithParamInterface<Extent> {
    protected:
        void run(const char* route) {
            const auto [width, height] = GetParam();
            const JuicerTest::Raster raster{width, height, 4 * width + ofx_test::kProductionPitchPadding};
            std::size_t free = 0, total = 0;
            ASSERT_EQ(cudaMemGetInfo(&free, &total), cudaSuccess);
            const std::size_t plane = static_cast<std::size_t>(width) * height * sizeof(float);
            const std::size_t image = static_cast<std::size_t>(raster.pitch) * height * sizeof(float);
            std::printf("initial free=%zu total=%zu input=%zu output=%zu comparison=%zu plane=%zu\n", free, total, image, image, image, plane);
            ASSERT_GT(free, 3 * image + 30 * plane + (3ULL << 30));
            ASSERT_EQ(cudaEventCreate(&beginEvent), cudaSuccess);
            ASSERT_EQ(cudaEventCreate(&endEvent), cudaSuccess);
            ASSERT_NO_FATAL_FAILURE(open(route, width, height, true));
            unsigned* error = nullptr;
            ASSERT_EQ(cudaMalloc(&error, sizeof(unsigned)), cudaSuccess);
            const std::unique_ptr<unsigned, decltype(&cudaFree)> errorOwner(error, cudaFree);
            float* reference = nullptr;
            ASSERT_EQ(cudaMalloc(&reference, bytes), cudaSuccess);
            const std::unique_ptr<float, decltype(&cudaFree)> owner(reference, cudaFree);
            auto& limit = JuicerTest::calls.imageBlockRows;
            const auto check = [&](int referenceHeight) {
                ASSERT_EQ(cudaMemset(error, 0xff, sizeof(unsigned)), cudaSuccess);
                ASSERT_EQ(JuicerTest::compare_pixels(images.destination, reference, images.source, raster, referenceHeight, error), cudaSuccess);
                unsigned mismatch = 0;
                ASSERT_EQ(cudaMemcpy(&mismatch, error, sizeof(unsigned), cudaMemcpyDeviceToHost), cudaSuccess);
                ASSERT_EQ(mismatch, ~0U) << "row " << mismatch / raster.pitch << " word " << mismatch % raster.pitch;
            };
            for (const int active : {0, 1}) {
                host.set_value(effect, "CouplersActive", {active});
                std::printf("DIR=%d without spread\n", active);
                ASSERT_EQ(JuicerTest::fill_source(images.source, raster, true), cudaSuccess);
                limit = 65535;
                const int rows = std::min(height, 64);
                picture.height = rows;
                ofx_test::configure(host, effect, picture, images);
                host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {});
                ASSERT_NO_FATAL_FAILURE(draw());
                ASSERT_EQ(cudaMemcpy(reference, images.destination, static_cast<std::size_t>(rows) * raster.pitch * sizeof(float), cudaMemcpyDeviceToDevice), cudaSuccess);
                picture.height = height;
                ofx_test::configure(host, effect, picture, images);
                host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {});
                for (const unsigned cap : {65535U, 32749U}) {
                    limit = cap;
                    ASSERT_NO_FATAL_FAILURE(draw());
                    ASSERT_NO_FATAL_FAILURE(check(rows));
                }
            }

            ASSERT_EQ(JuicerTest::fill_source(images.source, raster, false), cudaSuccess);
            // Gather distinct pixels before overwriting the full output.
            // A compact ordinary render independently evaluates the two sides
            // of each round boundary with position-dependent effects off.
            limit = 65535;
            ASSERT_NO_FATAL_FAILURE(draw());
            std::set<int> samples{0, std::max(width, height) - 1};
            for (const int cap : {32749, 65535}) {
                for (int pos = cap * 8; pos < std::max(width, height); pos += cap * 8) {
                    samples.insert(pos - 1);
                    samples.insert(pos);
                }
            }
            std::vector<std::array<float, 4>> sampled;
            for (const int position : samples) {
                const auto offset = width > height ? 4 * position : position * raster.pitch;
                ASSERT_EQ(cudaMemcpy(sampled.emplace_back().data(), images.destination + offset, 4 * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(reference + (sampled.size() - 1) * 4, images.source + offset, 4 * sizeof(float), cudaMemcpyDeviceToDevice), cudaSuccess);
            }
            const auto fullPicture = picture;
            picture.width = static_cast<int>(samples.size());
            picture.height = 1;
            auto* const fullSource = images.source;
            images.source = reference;
            ofx_test::configure(host, effect, picture, images);
            images.source = fullSource;
            host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {});
            ASSERT_NO_FATAL_FAILURE(draw());
            std::vector<std::array<float, 4>> compact(samples.size());
            ASSERT_EQ(cudaMemcpy(compact.data(), images.destination, 16 * samples.size(), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(std::memcmp(compact.data(), sampled.data(), 16 * samples.size()), 0);
            picture = fullPicture;
            ofx_test::configure(host, effect, picture, images);
            host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {});
            host.set_value(effect, "HalationActive", {1});
            host.set_value(effect, "HalationScatterAmount", {0.0});
            host.set_value(effect, "HalationReflectionSource", {1});
            host.set_value(effect, "HalationStrengthRgb", {0.015, 0.0, 0.0});
            host.set_value(effect, "HalationBounceCount", {(height % 2 == 0 && width % 2 == 0) ? 3 : 1});
            host.set_value(effect, "GlareActive", {1});
            host.set_value(effect, "ScannerLensBlurSigmaPx", {0.5});
            host.set_value(effect, "ScannerUnsharpMask", {0.5, 0.7});
            limit = 65535;
            ASSERT_NO_FATAL_FAILURE(draw());
            ASSERT_EQ(cudaMemcpy(reference, images.destination, bytes, cudaMemcpyDeviceToDevice), cudaSuccess);
            limit = 32749;
            JuicerTest::calls.halationBandSamples = 32749;
            ASSERT_NO_FATAL_FAILURE(draw());
            ASSERT_NO_FATAL_FAILURE(check(height));
            JuicerTest::calls.halationBandSamples = 65536;
            host.set_value(effect, "HalationActive", {0});
            // The smallest supported rendered footprint is 0.25 texels.
            // At 120 mm and 0.5 um per texel this permits 960000 pixels.
            const bool v2 = std::max(width, height) <= 960000;
            host.set_value(effect, "CameraFilmFormatMm", {120.0});
            host.set_value(effect, "FilmGrainTexelPitchUm", {0.5});
            host.set_value(effect, "GrainModel", {std::string(v2 ? "film_v1" : "current")});
            host.set_value(effect, "GrainSublayersActive", {0});
            host.set_value(effect, "GrainBlur", {0.0});
            host.set_value(effect, "GrainActive", {1});
            host.set_value(effect, "FilmDustAmount", {0.1});
            host.set_value(effect, "GateDustAmount", {0.1});
            host.set_value(effect, "ScannerUnsharpMask", {1.5, 0.7});
            limit = 65535;
            ASSERT_NO_FATAL_FAILURE(draw());
            ASSERT_TRUE(std::ranges::any_of(launches, [&](const Launch& item) {
                return v2 ? item.kernel.find("apply_quad") != std::string::npos && item.block.y == (height <= 131070 ? 2U : 8U) : item.kernel.find("grain_apply_simple") != std::string::npos;
            }));
            ASSERT_EQ(cudaMemcpy(reference, images.destination, bytes, cudaMemcpyDeviceToDevice), cudaSuccess);
            limit = 32749;
            ASSERT_NO_FATAL_FAILURE(draw());
            ASSERT_NO_FATAL_FAILURE(check(height));
            limit = 65535;
            host.set_value(effect, "GrainActive", {0});
            host.set_value(effect, "FilmDustAmount", {0.0});
            host.set_value(effect, "GateDustAmount", {0.0});
            host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {static_cast<void*>(cudaStreamLegacy)});
            const bool print = std::string_view(route) == "NegativePrintScan";
            host.set_value(effect, print ? "PrintDiffusionEnabled" : "CameraDiffusionEnabled", {1});
            ASSERT_NO_FATAL_FAILURE(draw());
            ASSERT_EQ(cudaMemcpy(reference, images.destination, bytes, cudaMemcpyDeviceToDevice), cudaSuccess);
            limit = 32749;
            ASSERT_NO_FATAL_FAILURE(draw());
            ASSERT_NO_FATAL_FAILURE(check(height));
            limit = 65535;
        }
    };

    TEST_P(TallPicture, Direct) {
        run("NegativeDirectScan");
    }
    TEST_P(TallPicture, Print) {
        run("NegativePrintScan");
    }

    INSTANTIATE_TEST_SUITE_P(Real, TallPicture, testing::Values(Extent{8, 4096}, Extent{8, 16384}, Extent{8, 65536}, Extent{8, 131070}, Extent{7, 131071}, Extent{8, 262144}, Extent{8, 524280}, Extent{7, 524281}, Extent{8, 1048560}, Extent{7, 1048561}, Extent{8, 1048562}, Extent{8, 2097120}, Extent{7, 2097121}, Extent{8, 2097122}, Extent{8, 3145728}, Extent{8, 4194304}, Extent{7, 5592405}, Extent{8, 5592406}, Extent{4096, 8}, Extent{16384, 8}, Extent{65536, 8}, Extent{131073, 8}, Extent{262144, 8}, Extent{524281, 8}, Extent{1048560, 8}, Extent{2097121, 8}), [](const auto& info) {
        return std::to_string(info.param.width) + "x" + std::to_string(info.param.height);
    });

    TEST_F(TallFrames, DirectOptics) {
        optics("NegativeDirectScan");
    }
    TEST_F(TallFrames, PrintOptics) {
        optics("NegativePrintScan");
    }
    TEST_F(TallFrames, DirectMaterialize) {
        materialize("NegativeDirectScan");
    }
    TEST_F(TallFrames, PrintMaterialize) {
        materialize("NegativePrintScan");
    }

    TEST_F(TallFrames, PrintDiffusions) {
        ASSERT_NO_FATAL_FAILURE(open("NegativePrintScan", 67, 193));
        host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {static_cast<void*>(cudaStreamLegacy)});
        host.set_value(effect, "PrintExposure", {1.25});
        host.set_value(effect, "GrainActive", {1});
        host.set_value(effect, "GrainSublayersActive", {0});
        ASSERT_NO_FATAL_FAILURE(compare({"grain_apply_simple", "develop_print_and_scan_linear_rgb"}));
        host.set_value(effect, "CameraDiffusionEnabled", {1});
        ASSERT_NO_FATAL_FAILURE(compare({"develop_print_density_kernel"}));
        host.set_value(effect, "CameraDiffusionEnabled", {0});
        host.set_value(effect, "PrintDiffusionEnabled", {1});
        ASSERT_NO_FATAL_FAILURE(compare({"build_enlarger_print_linear_exposure", "develop_print_density_from_enlarger_linear"}));
    }

    TEST_F(TallFrames, PrintCarrier) {
        ASSERT_NO_FATAL_FAILURE(open("NegativePrintScan", 7680, 194));
        host.set_value(effect, "CouplersActive", {1});
        host.set_value(effect, "CouplersDiffusionSizeUm", {20.0});
        host.set_value(effect, "CouplersDiffusionTailWeight", {0.03});
        host.set_value(effect, "HalationActive", {1});
        host.set_value(effect, "GlareActive", {1});
        ASSERT_NO_FATAL_FAILURE(compare({"develop_cached_log_bgr_density"}));
        std::vector<float> unbanded(source.size()), banded(source.size());
        ASSERT_NO_FATAL_FAILURE(render(unbanded));
        // Re-run the same eligible P6 workspace with real sweep carries.
        JuicerTest::calls.halationBandSamples = 64;
        ASSERT_NO_FATAL_FAILURE(compare({"develop_cached_log_bgr_density"}));
        ASSERT_NO_FATAL_FAILURE(render(banded));
        EXPECT_EQ(std::memcmp(unbanded.data(), banded.data(), bytes), 0);
        JuicerTest::calls.halationBandSamples = 65536;
        host.set_value(effect, "GrainActive", {1});
        ASSERT_NO_FATAL_FAILURE(compare({"develop_camera_film_linear_density"}));
    }

    TEST_F(TallFrames, DirectProxy) {
        ASSERT_NO_FATAL_FAILURE(open("NegativeDirectScan", 5, 65));
        host.set_value(effect, "GrainModel", {std::string("film_v1")});
        host.set_value(effect, "GrainActive", {1});
        host.set_value(effect, "CameraFilmFormatMm", {40.0});
        host.set_value(effect, "FilmGrainTexelPitchUm", {0.5});
        geometry(0, 0, 0.5);
        ASSERT_NO_FATAL_FAILURE(compare({"apply_proxy"}));
        geometry(0, 0, 1.0 / 64.0);
        ASSERT_NO_FATAL_FAILURE(compare({"integrate_proxy_batch"}));
    }

    TEST_F(TallFrames, Direct) {
        ordinary("NegativeDirectScan");
    }

    TEST_F(TallFrames, Print) {
        ordinary("NegativePrintScan");
    }
} // namespace
