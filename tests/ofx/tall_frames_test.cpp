#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <memory>
#include <set>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string_view>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "../resource/observed_operations.h"
#include "juicer_ofx_api.h"
#include "Cuda/Film/FilmLaunchers.h"
#include "Cuda/JuicerCudaBlur.h"
#include "production_images.h"
#include "tall_frame_pixels.h"
#include "dir_observation.h"
#include "tall_spread.h"

namespace {
    struct Launch {
        std::string kernel;
        dim3 grid;
        dim3 block;
        std::size_t firstRow;
        std::vector<float> words;
        bool changed = false;
        int height = 0;
    };

    thread_local std::vector<Launch> launches;
    thread_local std::string_view reject;
    thread_local unsigned occurrence = 0;
    thread_local cudaEvent_t beginEvent = nullptr;
    thread_local cudaEvent_t endEvent = nullptr;
    thread_local JuicerTest::StrideOutput observed{};
    thread_local cudaError_t nextSetupError = cudaSuccess;
    thread_local std::vector<float> beforeStride;
    thread_local bool simulateStop = false;
    thread_local unsigned dirLaunches = 0;
    thread_local unsigned rejectDir = 0;
    thread_local unsigned reductions = 0;
    thread_local float longestDir = 0;
    thread_local int dedicated = -1;
    thread_local bool hasCarry = false;
    thread_local cudaError_t launchError = cudaSuccess;
} // namespace

namespace JuicerTest {
    thread_local bool forceDedicatedFilter = false;

    cudaError_t before_dir_pass(const char* stage, cudaStream_t stream) {
        ++dirLaunches;
        if (dirLaunches == rejectDir) {
            return cudaErrorInvalidConfiguration;
        }
        reductions += std::string_view(stage) == "reduce";
        return beginEvent ? cudaEventRecord(beginEvent, stream) : cudaSuccess;
    }

    cudaError_t after_dir_pass(const char* stage, cudaStream_t stream) {
        if (!endEvent) {
            return cudaSuccess;
        }
        cudaError_t status;
        float ms = 0;
        std::size_t free = 0, total = 0;
        if ((status = cudaEventRecord(endEvent, stream)) != cudaSuccess ||
            (status = cudaEventSynchronize(endEvent)) != cudaSuccess ||
            (status = cudaEventElapsedTime(&ms, beginEvent, endEvent)) != cudaSuccess ||
            (status = cudaMemGetInfo(&free, &total)) != cudaSuccess) {
            return status;
        }
        if (ms > longestDir || dirLaunches == 1) {
            std::printf("DIR peak stage=%s launch=%u free=%zu ms=%.6f\n", stage, dirLaunches, free, ms);
            std::fflush(stdout);
            longestDir = ms;
        }
        if (free <= (3ULL << 30)) {
            return cudaErrorMemoryAllocation;
        }
        return ms < 50.F ? cudaSuccess : cudaErrorLaunchTimeout;
    }

    void observe_filter(bool dedicatedFilter, bool carry) {
        dedicated = static_cast<int>(dedicatedFilter);
        hasCarry = carry;
    }

    void observe_output(StrideOutput output) {
        // Only the small ordinary and prepared scenes need intermediate
        // readback. The tall draws reserve a separate full-picture control.
        const bool capture = output.width <= 67 && (output.height == 193 || output.height == 1538);
        observed = capture ? output : StrideOutput{};
    }

    namespace {
        cudaError_t read_plane(StrideOutput output, std::vector<float>& words, cudaStream_t stream) {
            const auto pitch = static_cast<std::size_t>(output.width) * sizeof(float);
            words.resize(static_cast<std::size_t>(output.height) * output.width);
            const auto status = cudaMemcpy2DAsync(words.data(), pitch, output.plane, output.pitch * sizeof(float), pitch, output.height, cudaMemcpyDeviceToHost, stream);
            return status == cudaSuccess ? cudaStreamSynchronize(stream) : status;
        }
    } // namespace

    cudaError_t observe_launch(const void* kernel, dim3& grid, dim3 block, std::size_t firstRow, cudaStream_t stream) {
        // Setup errors bypass after_launch. Hand the borrowed output back
        // for readback only once setup has succeeded.
        const auto output = std::exchange(observed, {});
        const char* name = nullptr;
        if (const auto status = cudaFuncGetName(&name, kernel); status != cudaSuccess) {
            return status;
        }
        if (output.plane) {
            auto status = std::exchange(nextSetupError, cudaSuccess);
            if (status == cudaSuccess) {
                status = output.overwrite
                             ? cudaMemset2DAsync(output.plane, output.pitch * sizeof(float), 0xff, static_cast<std::size_t>(output.width) * sizeof(float), output.height, stream)
                             : read_plane(output, beforeStride, stream);
            }
            if (status != cudaSuccess) {
                return status;
            }
        }
        launches.push_back({name, grid, block, firstRow, {}});
        if (!reject.empty() && std::string_view(name).find(reject) != std::string_view::npos && --occurrence == 0) {
            // Refuse the actual launch. The production error path consumes
            // the first error before submitting another round.
            grid.y = 0;
        }
        if (output.plane) {
            observed = output;
            return cudaSuccess;
        }
        return beginEvent ? cudaEventRecord(beginEvent, stream) : cudaSuccess;
    }

    cudaError_t after_launch(cudaError_t status, cudaStream_t stream) {
        const auto output = std::exchange(observed, {});
        if (status != cudaSuccess) {
            launchError = status;
            return status;
        }
        auto& launch = launches.back();
        if (output.plane) {
            status = read_plane(output, launch.words, stream);
            if (status != cudaSuccess) {
                return status;
            }
            if (!std::ranges::all_of(launch.words, [](float v) {
                    return std::isfinite(v);
                })) {
                ADD_FAILURE() << "nonfinite intermediate " << launch.kernel;
                return cudaErrorInvalidValue;
            }
            // In-place kernels must consume the real previous values. Look
            // for a changed word in both the second iteration and last row.
            const auto changed = [&](unsigned row) {
                const auto offset = static_cast<std::size_t>(row) * output.width;
                return std::memcmp(beforeStride.data() + offset, launch.words.data() + offset, static_cast<std::size_t>(output.width) * sizeof(float)) != 0;
            };
            const auto next = launch.grid.y * launch.block.y;
            launch.height = output.height;
            launch.changed = output.overwrite || (next < static_cast<unsigned>(output.height) && changed(next) && changed(output.height - 1));
        }
        float ms = simulateStop ? 150.F : 0.F;
        if (endEvent) {
            if ((status = cudaEventRecord(endEvent, stream)) != cudaSuccess ||
                (status = cudaEventSynchronize(endEvent)) != cudaSuccess ||
                (status = cudaEventElapsedTime(&ms, beginEvent, endEvent)) != cudaSuccess) {
                return status;
            }
            std::size_t free = 0, total = 0;
            if ((status = cudaMemGetInfo(&free, &total)) != cudaSuccess) {
                return status;
            }
            std::printf("launch %s grid=%ux%u block=%ux%u row=%zu free=%zu ms=%.6f\n", launch.kernel.c_str(), launch.grid.x, launch.grid.y, launch.block.x, launch.block.y, launch.firstRow, free, ms);
            std::fflush(stdout);
            if (free <= (3ULL << 30)) {
                return cudaErrorMemoryAllocation;
            }
        }
        return ms < 150.F ? cudaSuccess : cudaErrorLaunchTimeout;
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
                    if (!reference.words.empty()) {
                        ASSERT_EQ(launch.words.size(), reference.words.size());
                        ASSERT_EQ(std::memcmp(launch.words.data(), reference.words.data(), launch.words.size() * sizeof(float)), 0) << launch.kernel;
                        ASSERT_TRUE(launch.changed) << launch.kernel;
                        std::printf("stride cap=%u next=%u tail=%d finite exact=%zu %s\n", cap, cap * tile, launch.height - 1, reference.words.size(), launch.kernel.c_str());
                    }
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
                    // Only the independent fine scale can borrow the still-empty accumulator.
                    const bool combined = variant == 1 && time == 0.F && debug == 0;
                    const bool paired = variant == 0 && time == 0.F && debug == 0;
                    constexpr std::string_view fineFilter = "grain_fine_dye_correlation_kernel";
                    constexpr std::string_view cyanFilter = "grain_cyan_dyes_kernel";
                    const auto apply = [&] {
                        return juicer_cuda_apply_legacy_grain(&grain, &prepared, width, height, memory, memory + count, memory + 2 * count, memory + 3 * count, memory + 4 * count, memory + 5 * count, memory + 6 * count, nullptr, nullptr);
                    };
                    std::vector<Launch> full;
                    for (const auto cap : {65535U, 3U, 5U}) {
                        JuicerTest::calls.imageBlockRows = cap;
                        launches.clear();
                        ASSERT_EQ(cudaMemset(memory, 0xff, 7 * bytes), cudaSuccess);
                        ASSERT_EQ(cudaMemcpy(memory, input.data(), 3 * bytes, cudaMemcpyHostToDevice), cudaSuccess);
                        if ((combined || paired) && cap == 3) {
                            const auto filter = paired ? fineFilter : cyanFilter;
                            reject = filter;
                            occurrence = 2;
                            const auto status = apply();
                            reject = {};
                            EXPECT_EQ(std::exchange(launchError, cudaSuccess), JuicerTest::zero_grid_status());
                            ASSERT_EQ(status, JuicerTest::zero_grid_status());
                            ASSERT_FALSE(launches.empty());
                            EXPECT_NE(launches.back().kernel.find(filter), std::string::npos);
                            EXPECT_EQ(launches.back().firstRow, cap * launches.back().block.y);
                            launches.clear();
                            if (paired) {
                                // Cyan reconstruction already changed the first density plane.
                                ASSERT_EQ(cudaMemcpy(memory, input.data(), 3 * bytes, cudaMemcpyHostToDevice), cudaSuccess);
                            }
                        }
                        ASSERT_EQ(apply(), cudaSuccess);
                        ASSERT_EQ(cudaMemcpy(actual.data(), memory, 3 * bytes, cudaMemcpyDeviceToHost), cudaSuccess);
                        ASSERT_TRUE(std::ranges::all_of(actual, [](float v) {
                            return std::isfinite(v);
                        }));
                        if (cap == 65535) {
                            control = actual;
                            full = launches;
                            const auto submissions = [&](std::string_view filter) {
                                return std::ranges::count_if(full, [&](const Launch& item) {
                                    return item.kernel.find(filter) != std::string::npos;
                                });
                            };
                            EXPECT_EQ(submissions(cyanFilter), combined ? 1 : 0);
                            EXPECT_EQ(submissions(fineFilter), paired ? 2 : 0);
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
            observed = {};
            nextSetupError = cudaSuccess;
            JuicerTest::forceDedicatedFilter = false;
            JuicerTest::calls.imageBlockRows = 65535;
            JuicerTest::calls.halationBandSamples = 65536;
            JuicerTest::calls.dirBandSamples = JuicerCuda::kDirBandSamples;
            JuicerTest::reset_dir_lines();
            rejectDir = 0;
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
            host.set_value(effect, "OutputCctfEncoding", {0});
            host.set_value(effect, "ClipOutput", {0});
            host.set_value(effect, "OutputColorSpace", {9});
            ASSERT_NO_FATAL_FAILURE(compare({"pipeline_direct_kernel"}));
            host.set_value(effect, "ScannerLensBlurSigmaPx", {0.5});
            ASSERT_NO_FATAL_FAILURE(compare({"focused_scan_output_encode_kernel"}));
            host.set_value(effect, "ScannerLensBlurSigmaPx", {0.0});
            host.set_value(effect, "OutputColorSpace", {0});
            host.set_value(effect, "ClipOutput", {1});
            host.set_value(effect, "OutputCctfEncoding", {1});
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
            host.set_value(effect, "CouplersDiffusionSizeUm", {200.});
            host.set_value(effect, "CameraFilmFormatMm", {8.});
            ASSERT_NO_FATAL_FAILURE(compare({"dir_source_kernel"}));
            JuicerTest::calls.imageBlockRows = 3;
            reject = "dir_source_kernel";
            occurrence = 2;
            launches.clear();
            const auto failedSource = plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr);
            reject = {};
            EXPECT_EQ(failedSource, kOfxStatErrFatal);
            EXPECT_EQ(launches.size(), 2U);
            EXPECT_EQ(launchError, JuicerTest::zero_grid_status());
            ASSERT_NO_FATAL_FAILURE(compare({"dir_source_kernel"}));
            JuicerTest::calls.dirBandSamples = 64;
            dirLaunches = 0;
            rejectDir = 2;
            const auto failedSpread = plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr);
            rejectDir = 0;
            EXPECT_EQ(failedSpread, kOfxStatErrFatal);
            EXPECT_EQ(dirLaunches, 2U);
            ASSERT_NO_FATAL_FAILURE(compare({"dir_source_kernel"}));
            JuicerTest::calls.dirBandSamples = JuicerCuda::kDirBandSamples;
            host.set_value(effect, "CouplersDiffusionSizeUm", {0.});
            host.set_value(effect, "CameraFilmFormatMm", {35.});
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

    // The short side is seven or eight pixels. Probe both edges across
    // every possible partition of the long side, including the last tail.
    std::vector<std::size_t> seam_offsets(JuicerTest::Raster raster) {
        const auto [width, height, pitch] = raster;
        std::set<std::size_t> offsets;
        const auto add = [&](int x, int y) {
            offsets.insert(static_cast<std::size_t>(y) * pitch + 4U * static_cast<std::size_t>(x));
        };
        const auto edges = [&](int x, int y) {
            add(x, 0);
            add(x, height - 1);
            add(0, y);
            add(width - 1, y);
        };
        edges(0, 0);
        edges(width - 1, height - 1);
        edges(1, 1);
        edges(width - 2, height - 2);
        // Grain v2 quad, ordinary, halation and five-tap output tiles.
        // Include reduced planes at their original full-resolution positions.
        for (const int scale : {1, 2}) {
            for (const int cap : {65535, 32749}) {
                for (const int tile : {2, 8, 16, 32}) {
                    const int stride = scale * cap * tile;
                    for (int y = stride; y < height; y += stride) {
                        edges(0, y - 1);
                        edges(0, y);
                    }
                }
            }
            // Rows start at the left, columns at the last memory row.
            for (const int band : {65536, 32768, 32749}) {
                const int step = band * scale;
                for (int x = step; x < width; x += step) {
                    edges(x - 1, 0);
                    edges(x, 0);
                }
                for (int y = height - step; y > 0; y -= step) {
                    edges(0, y - 1);
                    edges(0, y);
                }
            }
        }
        return {offsets.begin(), offsets.end()};
    }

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
            const auto starts = 24ULL * (width + height);
            const auto carry = sizeof(JuicerCuda::DirLine) * static_cast<std::size_t>(std::min(width, height));
            const bool reduced = height == 1048562 || height == 131080 || height == 65536;
            const auto startBudget = reduced ? 3 * starts : starts;
            std::printf("DIR start budget=%llu carry=%zu reserve=3GiB\n", static_cast<unsigned long long>(startBudget), carry);
            ASSERT_GT(free, 3 * image + 30 * plane + startBudget + carry + (3ULL << 30));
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
            const auto offsets = seam_offsets(raster);
            using Pixel = std::array<float, 4>;
            using Samples = std::vector<Pixel>;
            auto& band = JuicerTest::calls.halationBandSamples;
            const auto gather = [&](const char* scene, Samples& pixels) {
                pixels.resize(offsets.size());
                for (std::size_t i = 0; i < offsets.size(); ++i) {
                    ASSERT_EQ(cudaMemcpy(pixels[i].data(), images.destination + offsets[i], sizeof(Pixel), cudaMemcpyDeviceToHost), cudaSuccess);
                    ASSERT_TRUE(std::ranges::all_of(pixels[i], [](float v) {
                        return std::isfinite(v);
                    }));
                }
                std::printf("sampled %s %dx%d cap=%u band=%d positions=%zu rows=", scene, width, height, limit, band, offsets.size());
                for (const auto& launch : launches) {
                    if (launch.firstRow) {
                        std::printf("%zu,", launch.firstRow);
                    }
                }
                std::printf("\n");
            };
            const auto same = [&](const Samples& a, const Samples& b) {
                ASSERT_EQ(a.size(), b.size());
                for (std::size_t i = 0; i < a.size(); ++i) {
                    ASSERT_EQ(std::memcmp(a[i].data(), b[i].data(), sizeof(Pixel)), 0)
                        << "row " << offsets[i] / raster.pitch << " column " << (offsets[i] % raster.pitch) / 4;
                }
            };
            // Only the position-independent clean route can be compacted.
            // Collect both actual outputs before rebinding the clips.
            const auto fullPicture = picture;
            for (const int active : {0, 1}) {
                host.set_value(effect, "CouplersActive", {active});
                Samples real, forced;
                limit = 65535;
                ASSERT_NO_FATAL_FAILURE(draw());
                ASSERT_NO_FATAL_FAILURE(gather("clean", real));
                ASSERT_EQ(cudaMemcpy(reference, images.destination, bytes, cudaMemcpyDeviceToDevice), cudaSuccess);
                limit = 32749;
                ASSERT_NO_FATAL_FAILURE(draw());
                ASSERT_NO_FATAL_FAILURE(gather("clean", forced));
                ASSERT_NO_FATAL_FAILURE(check(height));
                for (std::size_t i = 0; i < offsets.size(); ++i) {
                    ASSERT_EQ(cudaMemcpy(reference + i * 4, images.source + offsets[i], sizeof(Pixel), cudaMemcpyDeviceToDevice), cudaSuccess);
                }
                limit = 65535;
                picture.width = static_cast<int>(offsets.size());
                picture.height = 1;
                auto* const fullSource = images.source;
                images.source = reference;
                ofx_test::configure(host, effect, picture, images);
                images.source = fullSource;
                host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {});
                ASSERT_NO_FATAL_FAILURE(draw());
                Samples compact(offsets.size());
                ASSERT_EQ(cudaMemcpy(compact.data(), images.destination, sizeof(Pixel) * offsets.size(), cudaMemcpyDeviceToHost), cudaSuccess);
                ASSERT_NO_FATAL_FAILURE(same(compact, real));
                ASSERT_NO_FATAL_FAILURE(same(compact, forced));
                picture = fullPicture;
                ofx_test::configure(host, effect, picture, images);
                host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {});
            }
            // Compare each seam to the same global pixels with the partition
            // moved off that seam. Never relocate a position-dependent input.
            const auto partition = [&](const char* scene, bool splitSweeps) {
                Samples real, other;
                limit = 65535;
                band = 65536;
                ASSERT_NO_FATAL_FAILURE(draw());
                ASSERT_NO_FATAL_FAILURE(gather(scene, real));
                ASSERT_EQ(cudaMemcpy(reference, images.destination, bytes, cudaMemcpyDeviceToDevice), cudaSuccess);
                limit = 32749;
                ASSERT_NO_FATAL_FAILURE(draw());
                ASSERT_NO_FATAL_FAILURE(gather(scene, other));
                ASSERT_NO_FATAL_FAILURE(same(real, other));
                ASSERT_NO_FATAL_FAILURE(check(height));
                limit = 65535;
                if (splitSweeps) {
                    band = 32749;
                    ASSERT_NO_FATAL_FAILURE(draw());
                    ASSERT_NO_FATAL_FAILURE(gather(scene, other));
                    ASSERT_NO_FATAL_FAILURE(same(real, other));
                    ASSERT_NO_FATAL_FAILURE(check(height));
                    band = 65536;
                }
            };
            // Exercise the ten panel formats across the ten required
            // heights and both authored bounds on the transposed scenes.
            constexpr std::array heights{524280, 524281, 1048560, 1048561, 1048562, 2097120, 2097121, 2097122, 5592405, 5592406};
            constexpr std::array formats{25., 36., 56., 70., 120., 11.66, 21.95, 24.89, 37.72, 70.4};
            const auto index = std::ranges::find(heights, height) - heights.begin();
            double mm = 35.;
            if (index < static_cast<int>(formats.size())) {
                mm = formats[index];
            } else if (width == 524281) {
                mm = 8.;
            } else if (width == 2097121) {
                mm = 120.;
            }
            host.set_value(effect, "CameraFilmFormatMm", {mm});
            host.set_value(effect, "CouplersDiffusionSizeUm", {200.});
            host.set_value(effect, "CouplersDiffusionTailWeight", {reduced ? 0.25 : 0.});
            host.set_value(effect, "CouplersDiffusionTailUm", {200.});
            Samples control;
            auto& dirBand = JuicerTest::calls.dirBandSamples;
            for (const int step : {32768, 32749}) {
                dirBand = step;
                limit = step == 32768 ? 65535U : 32749U;
                JuicerTest::reset_dir_lines();
                dirLaunches = reductions = 0;
                longestDir = 0;
                ASSERT_NO_FATAL_FAILURE(draw());
                ASSERT_GT(dirLaunches, 0U);
                ASSERT_EQ(reductions > 0, reduced);
                std::printf("DIR picture %dx%d format=%.17g band=%d launches=%u reductions=%u checked=%u max_ms=%.6f\n",
                            width,
                            height,
                            mm,
                            step,
                            dirLaunches,
                            reductions,
                            JuicerTest::checked_dir_lines(),
                            longestDir);
                if (step == 32768) {
                    ASSERT_GT(JuicerTest::checked_dir_lines(), 0U);
                    if (height == 131080) {
                        ASSERT_EQ(JuicerTest::checked_dir_receivers(), 7U);
                    }
                    ASSERT_NO_FATAL_FAILURE(gather("DIR", control));
                    ASSERT_EQ(cudaMemcpy(reference, images.destination, bytes, cudaMemcpyDeviceToDevice), cudaSuccess);
                } else {
                    Samples changed;
                    ASSERT_NO_FATAL_FAILURE(gather("DIR", changed));
                    ASSERT_NO_FATAL_FAILURE(same(control, changed));
                    ASSERT_NO_FATAL_FAILURE(check(height));
                }
            }
            dirBand = JuicerCuda::kDirBandSamples;
            host.set_value(effect, "CameraFilmFormatMm", {35.});
            host.set_value(effect, "CouplersDiffusionSizeUm", {0.});
            host.set_value(effect, "CouplersDiffusionTailWeight", {0.});
            host.set_value(effect, "HalationActive", {1});
            host.set_value(effect, "HalationScatterAmount", {0.0});
            host.set_value(effect, "HalationReflectionSource", {1});
            host.set_value(effect, "HalationStrengthRgb", {0.015, 0.0, 0.0});
            host.set_value(effect, "HalationBounceCount", {(height % 2 == 0 && width % 2 == 0) ? 3 : 1});
            host.set_value(effect, "GlareActive", {1});
            host.set_value(effect, "ScannerLensBlurSigmaPx", {0.5});
            host.set_value(effect, "ScannerUnsharpMask", {0.5, 0.7});
            ASSERT_NO_FATAL_FAILURE(partition("reflection", true));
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
            ASSERT_NO_FATAL_FAILURE(partition("grain", false));
            ASSERT_TRUE(std::ranges::any_of(launches, [&](const Launch& item) {
                return v2 ? item.kernel.find("apply_quad") != std::string::npos && item.block.y == (height <= 131070 ? 2U : 8U) : item.kernel.find("grain_apply_simple") != std::string::npos;
            }));
            if (v2 && height == 131070) {
                for (const unsigned seam : {65498U, 130996U}) {
                    ASSERT_TRUE(std::ranges::any_of(launches, [&](const Launch& item) {
                        return item.kernel.find("apply_quad") != std::string::npos && item.firstRow == seam;
                    }));
                }
            }
            host.set_value(effect, "GrainActive", {0});
            host.set_value(effect, "FilmDustAmount", {0.0});
            host.set_value(effect, "GateDustAmount", {0.0});
            host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {static_cast<void*>(cudaStreamLegacy)});
            const bool print = std::string_view(route) == "NegativePrintScan";
            host.set_value(effect, print ? "PrintDiffusionEnabled" : "CameraDiffusionEnabled", {1});
            ASSERT_NO_FATAL_FAILURE(partition("diffusion", false));
        }
    };

    TEST_P(TallPicture, Direct) {
        run("NegativeDirectScan");
    }
    TEST_P(TallPicture, Print) {
        run("NegativePrintScan");
    }

    INSTANTIATE_TEST_SUITE_P(Real, TallPicture, testing::Values(Extent{8, 4096}, Extent{8, 16384}, Extent{8, 65536}, Extent{8, 131070}, Extent{7, 131071}, Extent{8, 131080}, Extent{8, 262144}, Extent{8, 524280}, Extent{7, 524281}, Extent{8, 1048560}, Extent{7, 1048561}, Extent{8, 1048562}, Extent{8, 2097120}, Extent{7, 2097121}, Extent{8, 2097122}, Extent{8, 3145728}, Extent{8, 4194304}, Extent{7, 5592405}, Extent{8, 5592406}, Extent{4096, 8}, Extent{16384, 8}, Extent{65536, 8}, Extent{131073, 8}, Extent{262144, 8}, Extent{524281, 8}, Extent{1048560, 8}, Extent{2097121, 8}), [](const auto& info) {
        return std::to_string(info.param.width) + "x" + std::to_string(info.param.height);
    });

    TEST_F(TallFrames, DirectStop) {
        ASSERT_NO_FATAL_FAILURE(open("NegativeDirectScan", 67, 193));
        JuicerTest::calls.imageBlockRows = 3;
        launches.clear();
        simulateStop = true;
        const auto status = plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr);
        simulateStop = false;
        ASSERT_EQ(status, kOfxStatErrFatal);
        ASSERT_EQ(launches.size(), 1U);
        std::printf("controlled image stop after %zu submission\n", launches.size());
        ASSERT_NO_FATAL_FAILURE(compare());
    }

    TEST_F(TallFrames, DirectGateTaps) {
        // Evaluate coordinates only. No mask allocation or read for the
        // large dimensions, including the formerly out-of-bounds case.
        std::vector<JuicerTest::GateProbe> probes;
        for (const int length : {2, 7, 8, 193, 33554437, 33554438, 33554439, 33554440, 33554441, 33554442, 33554443}) {
            const int extent = (length + 1) / 2;
            for (int i = -2; i < 16; ++i) {
                const int pixel = length - 1 - i;
                probes.push_back({{1, extent}, {1, pixel}, {}, {}});
                probes.push_back({{extent, 1}, {pixel, 0}, {}, {}});
            }
        }
        JuicerTest::GateProbe* memory = nullptr;
        const auto bytesNeeded = probes.size() * sizeof(*memory);
        ASSERT_EQ(cudaMalloc(&memory, bytesNeeded), cudaSuccess);
        const std::unique_ptr<JuicerTest::GateProbe, decltype(&cudaFree)> owner(memory, cudaFree);
        ASSERT_EQ(cudaMemcpy(memory, probes.data(), bytesNeeded, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(JuicerTest::gate_taps(memory, static_cast<int>(probes.size())), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(probes.data(), memory, bytesNeeded, cudaMemcpyDeviceToHost), cudaSuccess);
        unsigned reproduced = 0;
        const auto axis = [&](int pixel, int extent, int2 indices, float fraction) {
            const auto [lo, hi] = indices;
            const float p = std::clamp(static_cast<float>(pixel) * 0.5F - 0.25F, 0.F, static_cast<float>(extent - 1));
            const int old = static_cast<int>(std::floor(p));
            if (pixel == 33554439 && extent == 16777220) {
                ASSERT_EQ(old, extent);
                ++reproduced;
            }
            ASSERT_GE(lo, 0);
            ASSERT_LT(hi, extent);
            ASSERT_EQ(lo, std::min(old, extent - 1));
            ASSERT_EQ(hi, std::min(old + 1, extent - 1));
            ASSERT_EQ(std::bit_cast<unsigned>(fraction), std::bit_cast<unsigned>(p - static_cast<float>(old)));
        };
        for (const auto& [extent, pixel, taps, fraction] : probes) {
            ASSERT_NO_FATAL_FAILURE(axis(pixel.x, extent.x, {taps.x, taps.y}, fraction.x));
            ASSERT_NO_FATAL_FAILURE(axis(pixel.y, extent.y, {taps.z, taps.w}, fraction.y));
        }
        EXPECT_GE(reproduced, 2U);
        std::printf("gate probes=%zu old last tap=16777220 bounded=16777219 both axes\n", probes.size());
    }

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

    TEST_F(TallFrames, PrintObserverSetupFailure) {
        // Keep both passes' storage live even if the failed setup leaks a borrow.
        constexpr int width = 67;
        constexpr int unobservedHeight = 194;
        constexpr std::size_t count = static_cast<std::size_t>(width) * unobservedHeight;
        constexpr std::size_t allocationBytes = (2 * count + 3) * sizeof(float);
        float* memory = nullptr;
        ASSERT_EQ(cudaMalloc(&memory, allocationBytes), cudaSuccess);
        const std::unique_ptr<float, decltype(&cudaFree)> owner(memory, cudaFree);
        ASSERT_EQ(cudaMemset(memory, 0, allocationBytes), cudaSuccess);
        JuicerCuda::BlurPass pass{memory, memory + count, width, 193, memory + 2 * count, 1};
        const JuicerCuda::BlurLaunch launch{dim3{3, 25}, dim3{32, 8}, nullptr};
        constexpr float marker = 1.F;
        ASSERT_EQ(cudaMemcpy(pass.output, &marker, sizeof(marker), cudaMemcpyHostToDevice), cudaSuccess);

        launches.clear();
        nextSetupError = cudaErrorMemoryAllocation;
        ASSERT_EQ(JuicerCuda::launch_horizontal_blur(pass, launch, JuicerCuda::BlurPrecision::Float), cudaErrorMemoryAllocation);
        ASSERT_EQ(observed.plane, nullptr);
        ASSERT_TRUE(launches.empty());
        float word = 0.F;
        ASSERT_EQ(cudaMemcpy(&word, pass.output, sizeof(word), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(word, marker);

        pass.height = unobservedHeight;
        ASSERT_EQ(JuicerCuda::launch_horizontal_blur(pass, launch, JuicerCuda::BlurPrecision::Float), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(&word, pass.output, sizeof(word), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(word, 0.F);
        ASSERT_EQ(launches.size(), 1U);
        EXPECT_TRUE(launches.front().words.empty());
        EXPECT_EQ(observed.plane, nullptr);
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
        for (const bool force : {false, true}) {
            JuicerTest::forceDedicatedFilter = force;
            for (const int samples : {65536, 64}) {
                JuicerTest::calls.halationBandSamples = samples;
                dedicated = -1;
                ASSERT_NO_FATAL_FAILURE(compare({"develop_cached_log_bgr_density"}));
                ASSERT_NO_FATAL_FAILURE(render(banded));
                ASSERT_EQ(dedicated, static_cast<int>(force));
                ASSERT_EQ(hasCarry, samples == 64);
                ASSERT_EQ(std::memcmp(unbanded.data(), banded.data(), bytes), 0);
                std::printf("fixed P6 dedicated=%d samples=%d carry=%d exact=%zu\n", dedicated, samples, hasCarry, bytes);
            }
        }
        JuicerTest::forceDedicatedFilter = false;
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
