#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <string_view>
#include <string>

#include <gtest/gtest.h>

#include "../resource/observed_operations.h"
#include "juicer_ofx_api.h"
#include "production_images.h"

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
} // namespace

namespace JuicerTest {
    void observe_launch(const void* kernel, dim3& grid, dim3 block, std::size_t firstRow, cudaStream_t) {
        const char* name = nullptr;
        ASSERT_EQ(cudaFuncGetName(&name, kernel), cudaSuccess);
        launches.push_back({name, grid, block, firstRow});
        if (!reject.empty() && std::string_view(name).find(reject) != std::string_view::npos && --occurrence == 0) {
            // Refuse the actual launch. The production error path consumes
            // cudaErrorInvalidConfiguration before submitting another round.
            grid.y = 0;
        }
    }
} // namespace JuicerTest

namespace {
    class TallFrames : public testing::Test {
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
            EXPECT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            if (effect) {
                EXPECT_EQ(plugin->mainEntry(kOfxActionDestroyInstance, effect, nullptr, nullptr), kOfxStatOK);
            }
            if (loaded) {
                EXPECT_EQ(plugin->mainEntry(kOfxActionUnload, nullptr, nullptr, nullptr), kOfxStatOK);
            }
            EXPECT_EQ(cudaFree(images.destination), cudaSuccess);
            EXPECT_EQ(cudaFree(images.source), cudaSuccess);
        }

        void open(const char* route, int width, int height) {
            picture = {route, route, route, 0, 4, width, height};
            auto* const candidate = host.create_effect();
            ofx_test::author_parameters(host, candidate, picture);
            host.set_value(candidate, "CouplersActive", {0});
            host.set_value(candidate, "CouplersDiffusionSizeUm", {0.0});
            host.set_value(candidate, "CouplersDiffusionTailWeight", {0.0});
            host.set_value(candidate, "GlareActive", {0});
            ASSERT_EQ(plugin->mainEntry(kOfxActionCreateInstance, candidate, nullptr, nullptr), kOfxStatOK);
            effect = candidate;
            source = ofx_test::initial_source(picture);
            bytes = source.size() * sizeof(float);
            ASSERT_EQ(cudaMalloc(&images.source, bytes), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&images.destination, bytes), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(images.source, source.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
            ofx_test::configure(host, effect, picture, images);
            host.set_property(host.action_args(), kOfxImageEffectPropCudaStream, {});
        }

        void render(std::vector<float>& output) {
            ASSERT_EQ(cudaMemset(images.destination, 0xff, bytes), cudaSuccess);
            host.clear_calls();
            launches.clear();
            ASSERT_EQ(plugin->mainEntry(kOfxImageEffectActionRender, effect, host.action_args(), nullptr), kOfxStatOK);
            ASSERT_FALSE(host.callback_error());
            ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(output.data(), images.destination, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_TRUE(ofx_test::alpha_preserved(source, output, picture));
            const auto pitch = static_cast<std::size_t>(picture.width) * 4 + ofx_test::kProductionPitchPadding;
            for (int y = 0; y < picture.height; ++y) {
                const auto* row = output.data() + static_cast<std::size_t>(y) * pitch;
                ASSERT_TRUE(std::all_of(row, row + 4 * picture.width, [](float x) {
                    return std::isfinite(x);
                })) << y;
            }
        }

        void compare() {
            std::vector<float> control(source.size()), actual(source.size());
            auto& limit = JuicerTest::calls.imageBlockRows;
            limit = 65535;
            ASSERT_NO_FATAL_FAILURE(render(control));
            const auto full = launches;
            ASSERT_FALSE(full.empty());
            for (const auto cap : {3U, 5U}) {
                limit = cap;
                ASSERT_NO_FATAL_FAILURE(render(actual));
                ASSERT_EQ(std::memcmp(control.data(), actual.data(), bytes), 0);
                std::size_t index = 0;
                for (const auto& reference : full) {
                    const bool stride = reference.kernel.find("scan_linear_density_rgb_kernel") != std::string::npos;
                    for (unsigned row = 0; row < reference.grid.y; row += cap) {
                        ASSERT_LT(index, launches.size());
                        const auto& launch = launches[index++];
                        EXPECT_EQ(launch.kernel, reference.kernel);
                        EXPECT_EQ(launch.block.x, reference.block.x);
                        EXPECT_EQ(launch.block.y, reference.block.y);
                        EXPECT_EQ(launch.grid.x, reference.grid.x);
                        EXPECT_EQ(launch.grid.y, std::min(cap, reference.grid.y - row));
                        EXPECT_EQ(launch.firstRow, row * launch.block.y);
                        if (stride) {
                            break;
                        }
                    }
                    std::printf("cap=%u grid=%ux%u block=%ux%u %s\n", cap, reference.grid.x, reference.grid.y, reference.block.x, reference.block.y, reference.kernel.c_str());
                }
                ASSERT_EQ(index, launches.size());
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
            EXPECT_NE(status, kOfxStatOK);
            EXPECT_EQ(launches.size(), 2U);
            ASSERT_NO_FATAL_FAILURE(compare());
            host.set_value(effect, "CouplersActive", {1});
            ASSERT_NO_FATAL_FAILURE(compare());
            host.set_value(effect, "HalationActive", {1});
            host.set_value(effect, "ScannerLensBlurSigmaPx", {0.5});
            host.set_value(effect, "ScannerUnsharpMask", {0.5, 0.7});
            ASSERT_NO_FATAL_FAILURE(compare());
            host.set_value(effect, "GrainActive", {1});
            ASSERT_NO_FATAL_FAILURE(compare());
        }

        ofx_test::InstanceHost host;
        OfxPlugin* plugin = nullptr;
        bool loaded = false;
        OfxImageEffectHandle effect = nullptr;
        ofx_test::Case picture;
        ofx_test::ImageBuffers images;
        std::vector<float> source;
        std::size_t bytes = 0;
    };

    TEST_F(TallFrames, Direct) {
        ordinary("NegativeDirectScan");
    }

    TEST_F(TallFrames, Print) {
        ordinary("NegativePrintScan");
    }
} // namespace
