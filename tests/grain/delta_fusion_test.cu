#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <stdexcept>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "Cuda/Film/FilmLaunchers.h"
#include "Cuda/Film/LegacyGrainKernels.cuh"

namespace {
    void require(bool condition, const char* message) {
        if (!condition) {
            throw std::runtime_error(message);
        }
    }

    void require_cuda(cudaError_t status) {
        if (status != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }

    class DeviceBuffer {
    public:
        explicit DeviceBuffer(std::size_t count) {
            require_cuda(cudaMalloc(&data, count * sizeof(float)));
        }
        ~DeviceBuffer() {
            (void)cudaFree(data);
        }
        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;
        float* data = nullptr;
    };

    float finite_or_zero(float value) {
        return std::isfinite(value) ? value : 0.0f;
    }

    int reflect(int coordinate, int extent) {
        int wrapped = coordinate % (2 * extent);
        if (wrapped < 0) {
            wrapped += 2 * extent;
        }
        return wrapped < extent ? wrapped : 2 * extent - wrapped - 1;
    }

    // Independent scalar FIR oracle. Explicit fma matches the grain FP32
    // convolution contract; no production blur or fused-store helper is used.
    std::vector<float> blur(const std::vector<float>& source, int width, int height, std::span<const float> weights) {
        const int radius = static_cast<int>(weights.size() / 2);
        std::vector<float> horizontal(source.size()), result(source.size());
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                float sum = 0.0f;
                for (int k = 0; k <= 2 * radius; ++k) {
                    sum = std::fma(source[y * width + reflect(x + k - radius, width)], weights[k], sum);
                }
                horizontal[y * width + x] = finite_or_zero(sum);
            }
        }
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                float sum = 0.0f;
                for (int k = 0; k <= 2 * radius; ++k) {
                    sum = std::fma(horizontal[reflect(y + k - radius, height) * width + x], weights[k], sum);
                }
                result[y * width + x] = finite_or_zero(sum);
            }
        }
        return result;
    }

    enum class Shape : std::uint8_t {
        Triplet,
        SeparateLayers,
        DistinctDyes,
        FinalLayerUnblurred,
        Unblurred,
        Simple
    };

    std::string shape_name(Shape shape) {
        switch (shape) {
            case Shape::Triplet:
                return "triplet";
            case Shape::SeparateLayers:
                return "separate-layers";
            case Shape::DistinctDyes:
                return "distinct-dyes";
            case Shape::FinalLayerUnblurred:
                return "final-layer-unblurred";
            case Shape::Unblurred:
                return "unblurred";
            case Shape::Simple:
                return "simple";
        }
        throw std::runtime_error("unknown grain shape");
    }

    std::string float_word(float value) {
        return std::to_string(std::bit_cast<std::uint32_t>(value));
    }

    std::string numerical_case_id(
        Shape shape,
        int width,
        int height,
        float minimum,
        float time,
        std::string_view weight = "normal") {
        return shape_name(shape) + "/" + std::to_string(width) + "x" +
               std::to_string(height) + "/minimum-" + float_word(minimum) +
               "/time-" + float_word(time) + "/weight-" + std::string(weight);
    }

    std::vector<std::string> numerical_case_ids() {
        const std::array shapes{Shape::Triplet, Shape::SeparateLayers, Shape::FinalLayerUnblurred, Shape::Unblurred, Shape::Simple};
        const std::array extents{std::array{1, 1}, std::array{1, 11}, std::array{33, 9}};
        const std::array minima{0.0f, -0.0f, 0.08f, -0.08f, -std::numeric_limits<float>::max()};
        const std::array times{0.0f, 0.375f};
        std::vector<std::string> ids;
        ids.reserve(154);
        for (const auto shape : shapes) {
            for (const auto extent : extents) {
                for (const auto minimum : minima) {
                    for (const auto time : times) {
                        ids.push_back(numerical_case_id(
                            shape, extent[0], extent[1], minimum, time));
                    }
                }
            }
        }
        for (const auto shape : {Shape::Triplet, Shape::SeparateLayers}) {
            ids.push_back(numerical_case_id(shape, 33, 9, 0.08f, 0.0f, "max"));
            ids.push_back(numerical_case_id(shape, 33, 9, 0.08f, 0.0f, "nan"));
        }
        return ids;
    }

    // At density 1 and zero uniformity the two sizes have Poisson means
    // 4 and 1. A byte of 50 after at most 32 high bytes stops only the
    // coarse draw. A following zero stops the fine draw. Each contributes
    // (draw number - 1) times its optical density (2 and 0.5 respectively).
    // Two consecutive 50s still exceed exp(-4), so repeating draw 32
    // instead of reading zero on draw 33 changes the fine count.
    // Only the final Float32 retime needs device rsqrt and contraction.
    __global__ void expected_stbn_samples(float* expected, float alpha, bool retime) {
        const auto blend = [=](float current, float next) {
            if (!retime) {
                return current;
            }
            const float weight = 1.0f - alpha;
            const float norm = rsqrtf(weight * weight + alpha * alpha + 1e-6f);
            return 1.0f + ((current - 1.0f) + (next - current) * alpha) * norm;
        };
        expected[0] = blend(75.5f, 78.0f);
        expected[1] = blend(78.0f, 0.5f);
        expected[2] = blend(80.5f, 73.0f);
        expected[3] = expected[0] + expected[1] + expected[2];
        expected[4] = blend(78.0f, 50.5f); // Simple averages before retiming.
    }

    struct StbnPitchCase {
        std::int64_t frame;
        int pitch;
        int height;
        int currentRow;
        int nextRow;
    };

    void check_stbn_sampling() {
        constexpr int width = 33;
        constexpr int height = 9;
        constexpr std::size_t pixels = static_cast<std::size_t>(width) * height;
        constexpr int channel = 2;
        constexpr std::size_t tileWidth = 512;
        const DeviceBuffer tile(2 * tileWidth * 512 / sizeof(float));
        const DeviceBuffer input(pixels);
        const DeviceBuffer output(5 * pixels);
        const DeviceBuffer expected(5);
        std::array<float, pixels> density{};
        density.fill(1.0f);
        require_cuda(cudaMemcpy(input.data, density.data(), sizeof(density), cudaMemcpyHostToDevice));

        // The last pixel in the partial block is at (-41, -83).
        JuicerCuda::GrainPayload grain{};
        grain.originX = -73;
        grain.originY = -91;
        grain.seedBase = 0xfedcb98765412345ULL;
        grain.seedBaseNext = 0x187bac0991ULL;
        grain.stbn = reinterpret_cast<const std::uint8_t*>(tile.data);
        grain.stbnWidth = tileWidth;
        grain.stbnFrames = 2;
        grain.stbnFrame = 1;
        grain.stbnOffsetX = 5;
        grain.stbnOffsetY = 7;
        grain.nSubLayers = 3;
        grain.densityMax[channel] = 2.0f;
        grain.nParticles[channel] = 8.0f;
        grain.odParticle[channel] = 1.0f;
        grain.sizeMixWeight = 0.5f;
        grain.sizeMixScale = 4.0f;
        for (int layer = 0; layer < 3; ++layer) {
            grain.densityMaxLayers[layer][channel] = 2.0f;
            grain.nParticlesLayers[layer][channel] = 8.0f;
            grain.odParticleLayers[layer][channel] = 1.0f;
        }

        // Exact integer residues of pitch * (frame + {0, 1}) modulo height,
        // evaluated before narrowing. Include products beyond 64 bits.
        constexpr auto large = std::int64_t{1} << 52;
        constexpr auto first = std::numeric_limits<std::int64_t>::min();
        constexpr auto last = std::numeric_limits<std::int64_t>::max();
        constexpr auto maxPitch = std::numeric_limits<int>::max();
        constexpr StbnPitchCase cases[]{
            {17, 4032, 512, 448, 384},
            {-17, 4097, 509, 84, 109},
            {large, 4096, 512, 0, 0},
            {-large, 4096, 512, 0, 0},
            {large, 4096, 509, 302, 326},
            {-large, 4096, 509, 207, 231},
            {first, maxPitch, 512, 0, 511},
            {last, maxPitch, 512, 1, 0},
            {first, maxPitch, 509, 71, 502},
            {last, maxPitch, 509, 7, 438}};
        constexpr float lower = 1e-6f;
        constexpr float upper = 0.999999f;
        const std::pair<float, bool> times[]{
            {std::nextafter(lower, 0.0f), false}, {lower, false}, {std::nextafter(lower, 1.0f), true}, {0.375f, true}, {std::nextafter(upper, 0.0f), true}, {upper, false}, {std::nextafter(upper, 1.0f), false}};
        const dim3 blocks(2, 2);
        const dim3 threads(32, 8);
        for (const auto& test : cases) {
            grain.frameIndex = test.frame;
            grain.pitchPx = test.pitch;
            grain.stbnHeight = test.height;
            std::vector<std::uint8_t> noise(2 * tileWidth * test.height, 255);
            // Independent low/high 16-bit SplitMix64 offsets for the two
            // seeds XOR {2, 12, 22}. The current plane is 1, next wraps to 0.
            // Apply the absolute pixel and session offsets (-36, -76).
            struct DrawStops {
                int2 coarse;
                int2 fine;
            };
            const auto stops = [&](int plane, DrawStops draws) {
                const int row = plane == 1 ? test.currentRow : test.nextRow;
                const auto index = [&](int2 offset) {
                    return (plane * test.height + (offset.y - 76 + row) % test.height) * tileWidth + (offset.x - 36) % tileWidth;
                };
                noise.at(index(draws.coarse)) = 50;
                noise.at(index(draws.fine)) = 0;
            };
            stops(1, {{9587, 62224}, {56841, 55456}});  // Draws 31, 32
            stops(1, {{36223, 25150}, {52112, 20975}}); // Draws 32, 33
            stops(1, {{57231, 48756}, {55293, 10081}}); // Draws 33, 34
            stops(0, {{6680, 43116}, {34773, 58048}});  // Draws 32, 33
            stops(0, {{48729, 1373}, {58887, 21558}});  // Draws 1, 2
            stops(0, {{54238, 26537}, {54754, 5762}});  // Draws 30, 31
            require_cuda(cudaMemcpy(tile.data, noise.data(), noise.size(), cudaMemcpyHostToDevice));
            for (const auto& [alpha, retime] : times) {
                grain.timeAlpha = alpha;
                require_cuda(cudaMemset(output.data, 0xff, 5 * pixels * sizeof(float)));
                for (int layer = 0; layer < 3; ++layer) {
                    grain_layer_kernel<<<blocks, threads>>>(grain, width, height, input.data, output.data + layer * pixels, channel, layer, {});
                    require_cuda(cudaGetLastError());
                }
                grain_layer_triplet_kernel<<<blocks, threads>>>(grain, width, height, input.data, output.data + 3 * pixels, channel, {});
                require_cuda(cudaGetLastError());
                grain_apply_simple_kernel<<<blocks, threads>>>(grain, width, height, input.data, output.data + 4 * pixels, channel, {});
                require_cuda(cudaGetLastError());
                expected_stbn_samples<<<1, 1>>>(expected.data, alpha, retime);
                require_cuda(cudaGetLastError());
                std::array<float, 5> reference{};
                std::array<float, 5 * pixels> actual{};
                require_cuda(cudaMemcpy(reference.data(), expected.data, sizeof(reference), cudaMemcpyDeviceToHost));
                require_cuda(cudaMemcpy(actual.data(), output.data, sizeof(actual), cudaMemcpyDeviceToHost));
                for (std::size_t i = 0; i < reference.size(); ++i) {
                    const float observed = actual[(i + 1) * pixels - 1];
                    if (std::bit_cast<std::uint32_t>(observed) != std::bit_cast<std::uint32_t>(reference[i])) {
                        std::cerr << "frame=" << test.frame << " pitch=" << test.pitch << " height=" << test.height
                                  << " alpha bits=" << float_word(alpha) << " sample=" << i
                                  << " observed=" << observed << " expected=" << reference[i] << '\n';
                        throw std::runtime_error("Legacy STBN particle sampling differs");
                    }
                }
            }
        }

        // High bytes keep the product above exp(-4) through the 1024 cap.
        grain.stbnHeight = 512;
        grain.sizeMixWeight = 0.0f;
        grain.timeAlpha = 0.0f;
        require_cuda(cudaMemset(tile.data, 255, 2 * tileWidth * grain.stbnHeight));
        grain_layer_kernel<<<blocks, threads>>>(grain, width, height, input.data, output.data, channel, 1, {});
        require_cuda(cudaGetLastError());
        float capped = 0.0f;
        require_cuda(cudaMemcpy(&capped, output.data + pixels - 1, sizeof(capped), cudaMemcpyDeviceToHost));
        require(capped == 1023.0f, "Legacy STBN Poisson draw cap");
        std::cout << "PASS: Legacy STBN sampling, " << std::size(cases) << " pitch cases x "
                  << std::size(times) << " times x 5 outputs and draw cap\n";
    }

    struct ParticleStbnTile {
        static constexpr int kWidth = 64;
        static constexpr int kHeight = 32;
        static constexpr int kFrames = 2;
        static constexpr std::size_t kBytes = static_cast<std::size_t>(kWidth) * kHeight * kFrames;
        DeviceBuffer tile{kBytes / sizeof(float)};

        ParticleStbnTile() {
            std::array<std::uint8_t, kBytes> noise{};
            for (std::size_t i = 0; i < noise.size(); ++i) {
                noise[i] = static_cast<std::uint8_t>((i * 73 + i / 31) % 256);
            }
            require_cuda(cudaMemcpy(tile.data, noise.data(), noise.size(), cudaMemcpyHostToDevice));
        }

        void bind(JuicerCuda::GrainPayload& grain) const {
            grain.stbn = reinterpret_cast<const std::uint8_t*>(tile.data);
            grain.stbnWidth = kWidth;
            grain.stbnHeight = kHeight;
            grain.stbnFrames = kFrames;
            grain.stbnFrame = 1;
        }
    };

    void check_particle_specialisation() {
        constexpr int width = 33;
        constexpr int height = 9;
        constexpr std::size_t pixels = static_cast<std::size_t>(width) * height;
        constexpr int channel = 2;
        constexpr float lower = 1e-6f;
        constexpr float upper = 0.999999f;
        const std::pair<float, bool> times[]{
            {0.0f, false},
            {std::nextafter(lower, 0.0f), false},
            {lower, false},
            {std::nextafter(lower, 1.0f), true},
            {0.375f, true},
            {std::nextafter(upper, 0.0f), true},
            {upper, false},
            {std::nextafter(upper, 1.0f), false}};
        const DeviceBuffer input(pixels);
        const DeviceBuffer output(2 * pixels);
        std::array<float, pixels> density{};
        density.fill(0.75f);
        require_cuda(cudaMemcpy(input.data, density.data(), sizeof(density), cudaMemcpyHostToDevice));

        const ParticleStbnTile tile;
        JuicerCuda::GrainPayload grain{};
        grain.seedBase = 0xfedcb98765412345ULL;
        grain.seedBaseNext = 0x187bac0991ULL;
        grain.originX = -73;
        grain.originY = -91;
        grain.pitchPx = 29;
        grain.nSubLayers = 3;
        grain.sizeMixScale = 1.0f;
        for (int layer = 0; layer < 3; ++layer) {
            grain.densityMaxLayers[layer][channel] = 2.0f;
            grain.nParticlesLayers[layer][channel] = 8.0f + static_cast<float>(layer);
            grain.odParticleLayers[layer][channel] = 0.75f;
        }

        const dim3 blocks(2, 2);
        const dim3 threads(32, 8);
        using Samples = std::array<float, 2 * pixels>;
        const auto sample = [&](bool specialised) {
            Samples result{};
            require_cuda(cudaMemset(output.data, 0xff, sizeof(result)));
            if (specialised) {
                grain_layer_current_frame_kernel<<<blocks, threads>>>(grain, width, height, input.data, output.data, channel, 1, {});
                require_cuda(cudaGetLastError());
                grain_layer_triplet_current_frame_kernel<<<blocks, threads>>>(grain, width, height, input.data, output.data + pixels, channel, {});
            } else {
                grain_layer_kernel<<<blocks, threads>>>(grain, width, height, input.data, output.data, channel, 1, {});
                require_cuda(cudaGetLastError());
                grain_layer_triplet_kernel<<<blocks, threads>>>(grain, width, height, input.data, output.data + pixels, channel, {});
            }
            require_cuda(cudaGetLastError());
            require_cuda(cudaMemcpy(result.data(), output.data, sizeof(result), cudaMemcpyDeviceToHost));
            return result;
        };

        for (const bool stbn : {true, false}) {
            if (stbn) {
                tile.bind(grain);
            } else {
                grain.stbn = nullptr;
            }
            for (const auto& [alpha, usesNext] : times) {
                require(uses_next_grain_frame(alpha) == usesNext, "Legacy host retime boundary");
                grain.timeAlpha = alpha;
                const Samples general = sample(false);
                // The specialised launch always uses the current frame. The
                // independent boundary table says when the general launch differs.
                const Samples current = sample(true);
                std::array<bool, 2> differs{};
                for (std::size_t i = 0; i < pixels; ++i) {
                    for (std::size_t plane = 0; plane < differs.size(); ++plane) {
                        const std::size_t index = plane * pixels + i;
                        require(std::isfinite(current[index]) && std::isfinite(general[index]), "Legacy particle output not written");
                        differs[plane] |= std::bit_cast<std::uint32_t>(general[index]) != std::bit_cast<std::uint32_t>(current[index]);
                    }
                }
                require(differs[0] == usesNext && differs[1] == usesNext, "Legacy current-frame particle equivalence and retime boundary");
            }
        }
        std::cout << "PASS: Legacy particle specialisation, both kernels with STBN and Philox across retime limits\n";
    }

    template <int Channel>
    void check_scale_pair_layers() {
        constexpr int width = 33;
        constexpr int height = 9;
        constexpr std::size_t pixels = static_cast<std::size_t>(width) * height;
        const dim3 blocks(2, 2);
        const dim3 threads(32, 8);
        const DeviceBuffer input(pixels);
        const DeviceBuffer output(4 * pixels);
        std::array<float, pixels> density{};
        for (std::size_t i = 0; i < pixels; ++i) {
            density[i] = static_cast<float>(i % 41) * 0.0625f - 0.125f;
        }
        require_cuda(cudaMemcpy(input.data, density.data(), sizeof(density), cudaMemcpyHostToDevice));
        const ParticleStbnTile tile;
        for (const bool stbn : {true, false}) {
            for (int layer = 0; layer < 3; ++layer) {
                JuicerCuda::GrainPayload fine{};
                fine.originX = -73;
                fine.originY = -91;
                fine.pitchPx = 29;
                fine.seedBase = 0xfedcb98765412345ULL;
                fine.uniformity[Channel] = 0.73f;
                if (stbn) {
                    tile.bind(fine);
                }
                // Zero counts on the two other layers isolate one contribution
                // with clump and breathing inactive.
                for (int i = 0; i < 3; ++i) {
                    fine.densityMaxLayers[i][Channel] = 1.25f + 0.5f * static_cast<float>(i);
                }
                fine.nParticlesLayers[layer][Channel] = 17.0f + static_cast<float>(layer);
                fine.odParticleLayers[layer][Channel] = 0.04f;
                auto coarse = fine;
                coarse.seedBase = 0x187bac0991ULL;
                coarse.nParticlesLayers[layer][Channel] = 6.0f + static_cast<float>(layer);
                coarse.odParticleLayers[layer][Channel] = 0.125f;
                GrainTripletScalePair pair{};
                pair.fineOutput = output.data;
                pair.coarseOutput = output.data + pixels;
                pair.coarseSeed = coarse.seedBase;
                pair.coarseParticles[layer] = coarse.nParticlesLayers[layer][Channel];
                pair.coarseOpticalDensities[layer] = coarse.odParticleLayers[layer][Channel];
                std::array<float, 4 * pixels> result{};
                require_cuda(cudaMemset(output.data, 0xff, sizeof(result)));
                require_cuda(launch_grain_triplet_scale_pair<Channel>({blocks, threads}, fine, width, height, input.data, pair));
                grain_layer_triplet_current_frame_kernel<<<blocks, threads>>>(fine, width, height, input.data, output.data + 2 * pixels, Channel, {});
                require_cuda(cudaGetLastError());
                grain_layer_triplet_current_frame_kernel<<<blocks, threads>>>(coarse, width, height, input.data, output.data + 3 * pixels, Channel, {});
                require_cuda(cudaGetLastError());
                require_cuda(cudaMemcpy(result.data(), output.data, sizeof(result), cudaMemcpyDeviceToHost));
                for (std::size_t i = 0; i < 2 * pixels; ++i) {
                    require(std::isfinite(result[i]) &&
                                std::bit_cast<std::uint32_t>(result[i]) == std::bit_cast<std::uint32_t>(result[i + 2 * pixels]),
                            "Legacy paired particles differ from separate scales");
                }
            }
        }
    }

    void check_layer_density_lookup() {
        constexpr int channel = 1;
        constexpr std::size_t samples = 256;
        const DeviceBuffer exposure(samples);
        const DeviceBuffer axis(samples);
        const DeviceBuffer layers(3 * samples);
        const DeviceBuffer input(1);
        const DeviceBuffer output(4);
        const DeviceBuffer tile(1);
        require_cuda(cudaMemset(tile.data, 127, sizeof(float)));

        JuicerCuda::GrainPayload grain{};
        grain.seedBase = 0xfedcb98765412345ULL;
        grain.seedBaseNext = 0x187bac0991ULL;
        grain.stbn = reinterpret_cast<const std::uint8_t*>(tile.data);
        grain.stbnWidth = 2;
        grain.stbnHeight = 2;
        grain.stbnFrames = 1;
        grain.nSubLayers = 3;
        grain.densityCurveCmy[channel] = {exposure.data, axis.data, samples, 0, samples - 1};
        grain.densityLayerAxisFinite[channel] = 1;
        // Signed prefix maxima stay the same when the dip moves to 16.
        auto& prefix = grain.densityLayerAxisBlockPrefixMax[channel];
        std::fill_n(prefix, 16, 2.0f);
        prefix[0] = 1.0f;
        prefix[15] = 4.0f;

        std::array<float, samples> logExposure{};
        for (std::size_t i = 0; i < samples; ++i) {
            logExposure[i] = static_cast<float>(i);
        }
        require_cuda(cudaMemcpy(exposure.data, logExposure.data(), sizeof(logExposure), cudaMemcpyHostToDevice));
        struct Layer {
            float at15;
            float at16;
            float minimum;
            float opticalDensity;
        };
        constexpr Layer values[]{
            {0.75f, 2.25f, 0.25f, 1.0f},
            {1.25f, 2.75f, 1.25f, 8.0f},
            {2.25f, 0.75f, 2.25f, 64.0f}};
        for (std::size_t layer = 0; layer < std::size(values); ++layer) {
            std::array<float, samples> ordinates{};
            ordinates[15] = values[layer].at15;
            ordinates[16] = values[layer].at16;
            float* curve = layers.data + layer * samples;
            require_cuda(cudaMemcpy(curve, ordinates.data(), sizeof(ordinates), cudaMemcpyHostToDevice));
            grain.densityCurvesLayers[layer][channel] = curve;
            grain.densityMinLayers[layer][channel] = values[layer].minimum;
            grain.densityMaxLayers[layer][channel] = 8.0f;
            grain.nParticlesLayers[layer][channel] = 8.0f;
            grain.odParticleLayers[layer][channel] = values[layer].opticalDensity;
        }

        // With zero uniformity the mean is the interpolated ordinate plus
        // its layer minimum. Constant draws give floor(mean / -ln(127.5/256))
        // particles. Each row lists the three weighted counts followed by their sum.
        // At 0.75 omitting the first minimum would drop its count from 1 to 0.
        struct LookupCase {
            float query;
            float axisAt16;
            std::array<float, 4> expected;
        };
        constexpr LookupCase cases[]{
            {0.75f, 2.0f, {1, 24, 320, 345}},
            {1.0f, 2.0f, {1, 24, 384, 409}},
            {1.5f, 2.0f, {2, 32, 320, 354}},
            {2.0f, 2.0f, {3, 40, 256, 299}},
            {1.0f, 0.5f, {1, 24, 384, 409}}};
        const dim3 threads(32, 8);
        for (const bool positive : {false, true}) {
            grain.positiveFilm = positive;
            const float sign = positive ? -1.0f : 1.0f;
            std::array<float, samples> total{};
            total.fill(sign * 0.0f);
            total[15] = sign;
            total[17] = sign * 0.5f;
            total[18] = sign;
            total[19] = sign * 2.0f;
            total[255] = sign * 4.0f;
            for (const auto& test : cases) {
                total[16] = sign * test.axisAt16;
                const float density = sign * test.query;
                require_cuda(cudaMemcpy(axis.data, total.data(), sizeof(total), cudaMemcpyHostToDevice));
                require_cuda(cudaMemcpy(input.data, &density, sizeof(density), cudaMemcpyHostToDevice));
                std::array<float, 4> actual{};
                require_cuda(cudaMemset(output.data, 0xff, sizeof(actual)));
                for (int layer = 0; layer < 3; ++layer) {
                    grain_layer_kernel<<<1, threads>>>(grain, 1, 1, input.data, output.data + layer, channel, layer, {});
                    require_cuda(cudaGetLastError());
                }
                grain_layer_triplet_kernel<<<1, threads>>>(grain, 1, 1, input.data, output.data + 3, channel, {});
                require_cuda(cudaGetLastError());
                require_cuda(cudaMemcpy(actual.data(), output.data, sizeof(actual), cudaMemcpyDeviceToHost));
                for (std::size_t i = 0; i < actual.size(); ++i) {
                    if (std::bit_cast<std::uint32_t>(actual[i]) != std::bit_cast<std::uint32_t>(test.expected[i])) {
                        std::cerr << "positiveFilm=" << positive << " query=" << test.query << " axisAt16=" << test.axisAt16
                                  << (i == 3 ? " triplet" : " layer=" + std::to_string(i))
                                  << " observed=" << actual[i] << " expected=" << test.expected[i] << '\n';
                        throw std::runtime_error("Legacy 256-entry layer density lookup differs");
                    }
                }
            }
        }
        std::cout << "PASS: Legacy 256-entry layer density lookup, " << std::size(cases)
                  << " cases x 2 film signs x 4 outputs\n";
    }

    enum class Correlation : std::uint8_t {
        None,
        SharedFilter,
        DistinctFilters,
        SharedScalePair
    };

    struct ChromaCase {
        float sharedWeight = 0.0f;
        float independentWeight = 1.0f;
        float amplitude = 1.0f;
        int debugView = 0;
    };

    struct ScaleMixCase {
        std::array<float, 3> weights;
        float gain;
    };

    void check_case(
        Shape shape,
        int width,
        int height,
        float densityMinimum,
        std::span<const float> weights,
        float timeAlpha,
        Correlation correlation = Correlation::None,
        ChromaCase chroma = {},
        std::optional<ScaleMixCase> mix = std::nullopt,
        const ParticleStbnTile* stbn = nullptr) {
        const bool correlate = correlation != Correlation::None;
        const bool distinctFilters = correlation == Correlation::DistinctFilters;
        const bool sharedChroma = chroma.sharedWeight > 0.0f;
        const bool sharedScalePair = correlation == Correlation::SharedScalePair;
        constexpr std::array fineTaps{0.03f, 0.1f, 0.59f, 0.2f, 0.08f};
        constexpr std::array wideTaps{0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.07f, 0.10f, 0.25f, 0.12f, 0.10f, 0.07f, 0.05f, 0.04f, 0.03f, 0.02f};
        const std::span<const float> fineCorrelation = sharedScalePair ? std::span<const float>(fineTaps) : weights;
        constexpr std::array coarseTaps{0.07f, 0.21f, 0.33f, 0.28f, 0.11f};
        constexpr std::array dyeTaps1{0.21f, 0.72f, 0.07f};
        constexpr std::array dyeTaps2{0.31f, 0.42f, 0.27f};
        const auto dyeTaps = [&](int layer) -> std::span<const float> {
            if (shape == Shape::DistinctDyes && layer > 0) {
                return layer == 1 ? std::span<const float>(dyeTaps1) : std::span<const float>(dyeTaps2);
            }
            return weights;
        };
        require(shape != Shape::DistinctDyes || weights.size() == dyeTaps1.size(), "distinct dye taps require radius one");
        const std::size_t count = static_cast<std::size_t>(width) * height;
        const std::size_t bytes = count * sizeof(float);
        const DeviceBuffer storage(count * (sharedChroma ? 10 : 9));
        const DeviceBuffer curves(12);
        const std::size_t dyeElements = 3 * weights.size();
        const std::size_t correlationElements = sharedScalePair ? fineTaps.size() + wideTaps.size() : 0;
        const DeviceBuffer kernels(dyeElements + (distinctFilters ? coarseTaps.size() : correlationElements));
        const DeviceBuffer uniforms((sizeof(JuicerCuda::GrainFrameUniforms) + sizeof(float) - 1) / sizeof(float));
        const std::array<float, 12> curveValues{0.0f, 1.0f, 2.0f, 0.0f, 0.2f, 0.7f, 0.0f, 0.3f, 0.6f, 0.0f, 0.5f, 0.7f};
        require_cuda(cudaMemcpy(curves.data, curveValues.data(), sizeof(curveValues), cudaMemcpyHostToDevice));
        for (int layer = 0; layer < 3; ++layer) {
            const auto taps = dyeTaps(layer);
            require_cuda(cudaMemcpy(kernels.data + weights.size() * layer, taps.data(), taps.size_bytes(), cudaMemcpyHostToDevice));
        }
        JuicerCuda::GrainPayload grain;
        JuicerCuda::GrainKernelPayload prepared;
        grain.active = 1;
        grain.sublayersActive = shape != Shape::Simple ? 1 : 0;
        grain.pixelSizeUm = 6.48f;
        grain.frameUniforms = reinterpret_cast<JuicerCuda::GrainFrameUniforms*>(uniforms.data);
        grain.seedBase = 73;
        grain.seedBaseNext = 74;
        grain.timeAlpha = timeAlpha;
        grain.chromaMix = sharedChroma ? 0.4f : 1.0f;
        grain.chromaSharedWeight = chroma.sharedWeight;
        grain.chromaIndWeight = chroma.independentWeight;
        grain.amplitude = chroma.amplitude;
        grain.debugView = chroma.debugView;
        grain.debugScale = 1.25f;
        if (stbn) {
            stbn->bind(grain);
        }
        for (int channel = 0; channel < 3; ++channel) {
            grain.densityMin[channel] = densityMinimum;
            grain.densityMax[channel] = 2.0f;
            grain.nParticles[channel] = 30.0f;
            grain.odParticle[channel] = 0.05f;
            grain.uniformity[channel] = 0.5f;
            grain.densityCurveCmy[channel] = {curves.data, curves.data, 3, 0, 2};
            for (int layer = 0; layer < 3; ++layer) {
                grain.densityCurvesLayers[layer][channel] = curves.data + 3u * static_cast<std::size_t>(layer + 1);
                grain.densityMaxLayers[layer][channel] = 0.7f;
                grain.nParticlesLayers[layer][channel] = 12.0f + static_cast<float>(layer);
                grain.odParticleLayers[layer][channel] = 0.04f;
                const bool unblurred = shape == Shape::Unblurred ||
                                       (shape == Shape::FinalLayerUnblurred && layer == 2);
                prepared.dyeRadius[layer][channel] = unblurred ? 0 : static_cast<int>(weights.size() / 2);
                prepared.dyeKernel[layer][channel] = unblurred ? nullptr : kernels.data + (shape == Shape::Triplet ? 0 : weights.size() * layer);
            }
        }
        if (correlate) {
            grain.sizeMixWeightFine = 0.63f;
            grain.sizeMixWeight = 0.37f;
            prepared.blurRadius = static_cast<int>(weights.size() / 2);
            prepared.blurRadiusCoarse = prepared.blurRadius;
            prepared.blurKernel = kernels.data;
            prepared.blurKernelCoarse = kernels.data;
            if (distinctFilters) {
                require(weights.size() == coarseTaps.size(), "distinct correlation filters must both have radius two");
                float* coarseKernel = kernels.data + dyeElements;
                require_cuda(cudaMemcpy(coarseKernel, coarseTaps.data(), sizeof(coarseTaps), cudaMemcpyHostToDevice));
                prepared.blurKernelCoarse = coarseKernel;
            }
            if (sharedScalePair) {
                grain.sizeMixScale = 1.75f;
                grain.sizeMixGain = 1.125f;
                float* fineKernel = kernels.data + dyeElements;
                float* coarseKernel = fineKernel + fineTaps.size();
                require_cuda(cudaMemcpy(fineKernel, fineTaps.data(), sizeof(fineTaps), cudaMemcpyHostToDevice));
                require_cuda(cudaMemcpy(coarseKernel, wideTaps.data(), sizeof(wideTaps), cudaMemcpyHostToDevice));
                prepared.blurRadius = 2;
                prepared.blurRadiusCoarse = 7;
                prepared.blurKernel = fineKernel;
                prepared.blurKernelCoarse = coarseKernel;
            }
            if (sharedChroma && !sharedScalePair) {
                grain.sizeMixWeightFine = 0.29f;
                grain.sizeMixWeightMid = 0.34f;
                grain.sizeMixGain = 1.125f;
                prepared.blurRadiusMid = prepared.blurRadius;
                prepared.blurKernelMid = kernels.data;
            }
        }
        if (mix) {
            grain.sizeMixWeightFine = mix->weights[0];
            grain.sizeMixWeightMid = mix->weights[1];
            grain.sizeMixWeight = mix->weights[2];
            grain.sizeMixGain = mix->gain;
            prepared.blurRadiusMid = prepared.blurRadius;
            prepared.blurKernelMid = prepared.blurKernel;
        }
        std::vector<float> source(count), sampled(count), expected(count), actual(count);
        const std::array<float, 10> edges{0.0f, -0.0f, 0.5f, 1.9f, -0.25f, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::max(), std::numeric_limits<float>::denorm_min()};
        for (std::size_t i = 0; i < count; ++i) {
            source[i] = edges[i % edges.size()];
        }
        for (int channel = 0; channel < 3; ++channel) {
            require_cuda(cudaMemcpy(storage.data + channel * count, source.data(), bytes, cudaMemcpyHostToDevice));
        }
        require_cuda(cudaMemset(storage.data + 3 * count, 0xff, 6 * bytes));
        const auto apply = [&](float* sharedDelta) {
            return juicer_cuda_apply_legacy_grain(
                &grain, &prepared, width, height, storage.data, storage.data + count, storage.data + 2 * count, storage.data + 3 * count, storage.data + 4 * count, storage.data + 5 * count, grain.sublayersActive != 0 ? storage.data + 6 * count : nullptr, sharedDelta, nullptr);
        };
        if (sharedChroma) {
            require(apply(nullptr) == cudaErrorInvalidValue, "Legacy shared chroma requires its scratch plane");
            require_cuda(cudaMemset(storage.data + 9 * count, 0xff, bytes));
        }
        require_cuda(apply(sharedChroma ? storage.data + 9 * count : nullptr));

        // Generate identical particles, then evaluate the original separate
        // blur/accumulate/bias/subtract sequence on the host, one channel at a time.
        const dim3 threads(32, 8);
        const dim3 blocks((width + 31) / 32, (height + 7) / 8);
        float* input = storage.data + 7 * count;
        float* output = storage.data + 8 * count;
        require_cuda(cudaMemcpy(input, source.data(), bytes, cudaMemcpyHostToDevice));
        grain_prepare_frame_uniforms_kernel<<<1, 1>>>(grain);
        require_cuda(cudaGetLastError());
        std::size_t differingWords = 0;
        bool gainOverflow = false;
        bool roundedGain = false;
        const auto accumulate = [&](int channel, std::uint64_t chromaSalt) {
            std::vector<float> accumulated(count, 0.0f);
            const auto sampleDelta = [&](std::uint64_t salt, float particleFactor) {
                JuicerCuda::GrainPayload pass = grain;
                pass.seedBase ^= chromaSalt ^ salt;
                pass.seedBaseNext ^= chromaSalt ^ salt;
                pass.sizeMixWeightFine = 1.0f;
                pass.sizeMixWeight = 0.0f;
                pass.sizeMixWeightMid = 0.0f;
                pass.sizeMixScale = 1.0f;
                pass.nParticles[channel] = grain.nParticles[channel] / particleFactor;
                pass.odParticle[channel] = grain.odParticle[channel] * particleFactor;
                for (int layer = 0; layer < 3; ++layer) {
                    pass.nParticlesLayers[layer][channel] = grain.nParticlesLayers[layer][channel] / particleFactor;
                    pass.odParticleLayers[layer][channel] = grain.odParticleLayers[layer][channel] * particleFactor;
                }
                std::fill(expected.begin(), expected.end(), 0.0f);
                const bool batched = shape == Shape::Triplet || shape == Shape::Unblurred;
                const int layers = batched || shape == Shape::Simple ? 1 : 3;
                for (int layer = 0; layer < layers; ++layer) {
                    if (shape == Shape::Simple) {
                        grain_apply_simple_kernel<<<blocks, threads>>>(pass, width, height, input, output, channel, {});
                    } else if (batched) {
                        grain_layer_triplet_kernel<<<blocks, threads>>>(pass, width, height, input, output, channel, {});
                    } else {
                        grain_layer_kernel<<<blocks, threads>>>(pass, width, height, input, output, channel, layer, {});
                    }
                    require_cuda(cudaGetLastError());
                    require_cuda(cudaMemcpy(sampled.data(), output, bytes, cudaMemcpyDeviceToHost));
                    if (shape != Shape::Simple && prepared.dyeRadius[layer][channel] > 0) {
                        sampled = blur(sampled, width, height, dyeTaps(layer));
                    }
                    for (std::size_t i = 0; i < count; ++i) {
                        expected[i] = shape == Shape::Simple ? sampled[i] : finite_or_zero(expected[i] + sampled[i]);
                    }
                }
                for (std::size_t i = 0; i < count; ++i) {
                    float value = expected[i];
                    if (densityMinimum != 0.0f) {
                        value = finite_or_zero(value - densityMinimum);
                    }
                    expected[i] = finite_or_zero(value - source[i]);
                }
            };
            const auto accumulateScale = [&](std::vector<float>& sums, float weight, std::span<const float> correlationTaps) {
                const bool applyCorrelation = correlate && chroma.debugView != 4 && chroma.debugView != 5;
                if (applyCorrelation) {
                    sampled = blur(expected, width, height, correlationTaps);
                }
                const auto& delta = applyCorrelation ? sampled : expected;
                for (std::size_t i = 0; i < count; ++i) {
                    sums[i] = finite_or_zero(std::fma(weight, delta[i], sums[i]));
                }
            };
            if (chroma.debugView >= 2 && chroma.debugView <= 5) {
                const bool coarse = chroma.debugView == 3 || chroma.debugView == 5;
                if (!coarse || grain.sizeMixWeight > 0.0f) {
                    sampleDelta(coarse ? 0x3C79AC492BA7B653ULL : 0xA24BAED4963EE407ULL, coarse ? grain.sizeMixScale : 1.0f);
                    accumulateScale(accumulated, 1.0f, coarse ? weights : fineCorrelation);
                }
                return accumulated;
            }
            if (grain.sizeMixWeightFine > 0.0f) {
                sampleDelta(0xA24BAED4963EE407ULL, 1.0f);
                accumulateScale(accumulated, grain.sizeMixWeightFine, fineCorrelation);
            }
            if (grain.sizeMixWeightMid > 0.0f) {
                sampleDelta(0x9F6C1E6B2C4D7A13ULL, std::sqrt(grain.sizeMixScale));
                accumulateScale(accumulated, grain.sizeMixWeightMid, weights);
            }
            std::vector<float> reusedFine;
            if (grain.sizeMixWeight > 0.0f) {
                sampleDelta(0x3C79AC492BA7B653ULL, grain.sizeMixScale);
                if (distinctFilters) {
                    // Hold the fine sum and sampled coarse delta fixed. Change only the coarse filter.
                    reusedFine = accumulated;
                    accumulateScale(reusedFine, grain.sizeMixWeight, weights);
                    accumulateScale(accumulated, grain.sizeMixWeight, coarseTaps);
                } else {
                    accumulateScale(accumulated, grain.sizeMixWeight, sharedScalePair ? std::span<const float>(wideTaps) : weights);
                }
            }
            for (std::size_t i = 0; i < count; ++i) {
                const float scaled = accumulated[i] * grain.sizeMixGain;
                gainOverflow |= !std::isfinite(scaled);
                roundedGain |= std::isfinite(scaled) && static_cast<double>(scaled) != static_cast<double>(accumulated[i]) * static_cast<double>(grain.sizeMixGain);
                accumulated[i] = finite_or_zero(scaled);
                if (distinctFilters) {
                    const float wrong = finite_or_zero(std::fma(1.0f, reusedFine[i], source[i]));
                    const float correct = finite_or_zero(std::fma(1.0f, accumulated[i], source[i]));
                    if (std::bit_cast<std::uint32_t>(wrong) != std::bit_cast<std::uint32_t>(correct)) {
                        ++differingWords;
                    }
                }
            }
            return accumulated;
        };
        std::vector<float> shared(count, 0.0f);
        if (sharedChroma) {
            shared = accumulate(1, 0x7E8A1B9D3F2C65A1ULL);
        }
        const float sharedWeight = std::clamp(chroma.sharedWeight, 0.0f, 1.0f);
        const float independentWeight = std::clamp(chroma.independentWeight, 0.0f, 1.0f);
        std::array<std::vector<float>, 3> reconstructed;
        bool mixedOverflow = false;
        for (int channel = 0; channel < 3; ++channel) {
            auto& channelResult = reconstructed[channel];
            channelResult = !sharedChroma || independentWeight > 0.0f
                                ? accumulate(channel, 0)
                                : std::vector<float>(count, 0.0f);
            if (sharedChroma) {
                // Materialize the old mixing pass. The original PTX rounds
                // the independent product before contracting the shared product.
                for (std::size_t i = 0; i < count; ++i) {
                    const float weightedIndependent = independentWeight * channelResult[i];
                    const float mixed = chroma.amplitude * std::fma(sharedWeight, shared[i], weightedIndependent);
                    mixedOverflow |= !std::isfinite(mixed) && std::isfinite(source[i]) && source[i] != 0.0f;
                    channelResult[i] = finite_or_zero(mixed);
                }
            }
            for (std::size_t i = 0; i < count; ++i) {
                const float mean = chroma.debugView == 0 ? source[i] : 0.0f;
                const float scale = sharedChroma ? 1.0f : chroma.amplitude;
                channelResult[i] = finite_or_zero(std::fma(scale, channelResult[i], mean));
            }
        }
        if (mix && mix->gain == std::numeric_limits<float>::max()) {
            require(gainOverflow, "Legacy scale gain oracle exercises overflow before reconstruction");
        }
        if (mix && chroma.debugView < 2 && mix->gain == 1.125f) {
            require(roundedGain, "Legacy scale gain oracle exercises Float32 multiplication rounding");
        }
        if (count > 1 && chroma.amplitude == std::numeric_limits<float>::max()) {
            require(mixedOverflow, "Legacy shared chroma oracle exercises mix sanitization before mean addition");
        }
        for (int channel = 0; channel < 3; ++channel) {
            require_cuda(cudaMemcpy(actual.data(), storage.data + channel * count, bytes, cudaMemcpyDeviceToHost));
            bool changedMean = false;
            for (std::size_t i = 0; i < count; ++i) {
                float reference = reconstructed[channel][i];
                if (chroma.debugView != 0) {
                    const float average = finite_or_zero((reconstructed[0][i] + reconstructed[1][i] + reconstructed[2][i]) * (1.0f / 3.0f));
                    reference = std::fma(average, grain.debugScale, 0.5f);
                }
                if (!std::isfinite(actual[i]) ||
                    std::bit_cast<std::uint32_t>(actual[i]) != std::bit_cast<std::uint32_t>(reference)) {
                    std::cerr << "shape=" << shape_name(shape) << " extent=" << width << 'x' << height
                              << " distinctFilters=" << distinctFilters << " stbn=" << (stbn != nullptr)
                              << " minimum=" << densityMinimum << " time=" << timeAlpha
                              << " channel=" << channel << " pixel=" << i << " actual=" << actual[i]
                              << " expected=" << reference << '\n';
                    throw std::runtime_error("Grain differs from the unfused numerical oracle");
                }
                changedMean |= std::isfinite(source[i]) && actual[i] != source[i];
            }
            if (sharedChroma && independentWeight == 0.0f && chroma.amplitude > 0.0f && chroma.debugView == 0) {
                require(changedMean, "Positive-amplitude shared-only grain must change a finite mean in each channel");
            }
        }
        if (distinctFilters) {
            require(differingWords > 0, "reusing the fine filter for coarse must change final Float32 words");
            std::cout << "PASS: Legacy distinct radius-two filters, " << shape_name(shape) << ' ' << width << 'x' << height
                      << ", fine reuse for coarse changes " << differingWords << '/' << 3 * count << " final Float32 words\n";
        }
    }
} // namespace

int main() try {
    const auto ids = numerical_case_ids();
    require(ids.size() == 154 && std::set<std::string>(ids.begin(), ids.end()).size() == ids.size(), "grain numerical case membership");
    require_cuda(cudaSetDevice(0));
    check_stbn_sampling();
    check_particle_specialisation();
    check_scale_pair_layers<1>();
    check_scale_pair_layers<2>();
    std::cout << "PASS: Legacy paired particles match separate scales for each M/Y layer with STBN and Philox\n";
    check_layer_density_lookup();
    std::size_t caseIndex = 0;
    for (const Shape shape : {Shape::Triplet, Shape::SeparateLayers, Shape::FinalLayerUnblurred, Shape::Unblurred, Shape::Simple}) {
        for (const auto extent : {std::array{1, 1}, std::array{1, 11}, std::array{33, 9}}) {
            for (const float minimum : {0.0f, -0.0f, 0.08f, -0.08f, -std::numeric_limits<float>::max()}) {
                for (const float time : {0.0f, 0.375f}) {
                    const auto id = numerical_case_id(shape, extent[0], extent[1], minimum, time);
                    require(ids.at(caseIndex++) == id, "grain numerical case dimensions match intended membership");
                    check_case(shape, extent[0], extent[1], minimum, std::array{0.25f, 0.5f, 0.25f}, time);
                }
            }
        }
    }
    for (const Shape shape : {Shape::Triplet, Shape::SeparateLayers}) {
        for (const auto& [weight, weight_name] : {
                 std::pair{std::numeric_limits<float>::max(), "max"},
                 std::pair{std::numeric_limits<float>::quiet_NaN(), "nan"}}) {
            const auto id = numerical_case_id(shape, 33, 9, 0.08f, 0.0f, weight_name);
            require(ids.at(caseIndex++) == id, "grain numerical case dimensions match intended membership");
            check_case(shape, 33, 9, 0.08f, std::array{weight, weight, weight}, 0.0f);
        }
    }
    require(caseIndex == ids.size(), "grain numerical case membership exhausted");
    std::cout << "PASS: " << caseIndex << " unfused grain numerical cases\n";
    // Asymmetric, non-dyadic taps expose reversal and rounding across tile seams.
    constexpr std::array fineTaps{0.03f, 0.1f, 0.59f, 0.2f, 0.08f};
    for (const Shape shape : {Shape::Triplet, Shape::SeparateLayers}) {
        for (const auto extent : {std::array{1, 1}, std::array{2, 1}, std::array{31, 7}, std::array{32, 8}, std::array{65, 17}}) {
            check_case(shape, extent[0], extent[1], -0.07f, std::array{0.13f, 0.59f, 0.28f}, 0.375f);
            check_case(shape, extent[0], extent[1], -0.07f, fineTaps, 0.375f, Correlation::SharedFilter);
        }
    }
    std::cout << "PASS: Legacy radius-one and radius-two dye blur with weighted correlation, 2 shapes x 5 extents x 2 kernels\n";
    check_case(Shape::Triplet, 65, 17, -0.07f, fineTaps, 0.375f, Correlation::DistinctFilters);
    for (const auto extent : {std::array{1, 1}, std::array{33, 9}, std::array{65, 17}}) {
        for (const float time : {0.0f, 0.375f}) {
            check_case(Shape::Triplet, extent[0], extent[1], -0.07f, std::array{0.13f, 0.59f, 0.28f}, time, Correlation::SharedScalePair, ChromaCase{0.72f, 0.39f, 0.91f, 0});
        }
    }
    check_case(Shape::Triplet, 65, 17, -0.07f, std::array{0.13f, 0.59f, 0.28f}, 0.0f, Correlation::SharedScalePair);
    for (const auto extent : {std::array{2, 1}, std::array{1, 2}, std::array{2, 3}, std::array{31, 15}, std::array{32, 16}, std::array{33, 17}, std::array{34, 18}, std::array{65, 33}}) {
        for (const auto chroma : {ChromaCase{}, ChromaCase{0.72f, 0.39f, 0.91f, 0}}) {
            check_case(Shape::Triplet, extent[0], extent[1], -0.07f, std::array{0.13f, 0.59f, 0.28f}, 0.0f, Correlation::SharedScalePair, chroma);
        }
    }
    std::cout << "PASS: Legacy shared and independent M/Y fine/coarse pairs and fractional retime fallback\n";

    for (const auto extent : {std::array{1, 1}, std::array{1, 11}, std::array{33, 9}}) {
        for (const float time : {0.0f, 0.375f}) {
            check_case(Shape::DistinctDyes, extent[0], extent[1], -0.07f, std::array{0.13f, 0.59f, 0.28f}, time, Correlation::SharedScalePair, ChromaCase{0.29f, 0.81f, 1.15f, 0});
            check_case(Shape::DistinctDyes, extent[0], extent[1], -0.07f, std::array{0.13f, 0.59f, 0.28f}, time, Correlation::SharedScalePair);
        }
    }
    std::cout << "PASS: Legacy distinct cyan dye taps with partial tiles and fractional retime fallback\n";

    for (const auto extent : {std::array{1, 1}, std::array{33, 9}}) {
        for (const auto chroma : {
                 ChromaCase{0.29f, 0.81f, 1.15f, 0},
                 ChromaCase{1.25f, 0.0f, -0.0f, 0},
                 ChromaCase{0.42f, 1.25f, std::numeric_limits<float>::max(), 0},
                 ChromaCase{0.61f, 0.39f, 0.91f, 1},
                 ChromaCase{0.0f, 1.0f, 1.15f, 1}}) {
            check_case(Shape::SeparateLayers, extent[0], extent[1], -0.07f, fineTaps, 0.375f, Correlation::SharedFilter, chroma);
        }
    }
    std::cout << "PASS: Legacy separate shared-chroma oracle, five cases at two extents\n";
    check_case(Shape::SeparateLayers, 33, 9, -0.07f, fineTaps, 0.375f, Correlation::SharedFilter, ChromaCase{1.25f, 0.0f, 1.15f, 0});
    std::cout << "PASS: Legacy positive-amplitude shared-only grain at 33x9\n";
    constexpr std::array dyeTaps{0.13f, 0.59f, 0.28f};
    {
        // Independent cyan can borrow the empty accumulator for fine. Coarse
        // must retain that sum, so it pairs layers 0 and 1 and samples 2 separately.
        const ParticleStbnTile tile;
        check_case(Shape::DistinctDyes, 97, 9, -0.07f, dyeTaps, 0.0f, Correlation::SharedScalePair, {}, std::nullopt, &tile);
        std::cout << "PASS: Legacy STBN independent cyan with two-layer coarse fallback at 97x9\n";
    }
    check_case(Shape::Simple, 33, 9, -0.07f, dyeTaps, 0.0f, Correlation::None, {}, ScaleMixCase{{1.0f, 0.0f, 0.0f}, std::numeric_limits<float>::max()});
    check_case(Shape::DistinctDyes, 33, 9, -0.07f, dyeTaps, 0.0f, Correlation::SharedFilter, ChromaCase{0.42f, 0.0f, 1.2f, 0}, ScaleMixCase{{0.0f, 1.0f, 0.0f}, 1.125f});
    check_case(Shape::DistinctDyes, 33, 9, -0.07f, dyeTaps, 0.0f, Correlation::SharedFilter, ChromaCase{0.42f, 0.81f, 1.2f, 1}, ScaleMixCase{{0.0f, 0.0f, 1.0f}, 1.125f});
    for (const int debugView : {2, 3, 4, 5}) {
        check_case(Shape::DistinctDyes, 33, 9, -0.07f, dyeTaps, 0.0f, Correlation::SharedFilter, ChromaCase{0.0f, 1.0f, 1.2f, debugView}, ScaleMixCase{{1.0f, 0.0f, 0.0f}, 1.125f});
        check_case(Shape::DistinctDyes, 33, 9, -0.07f, dyeTaps, 0.0f, Correlation::SharedFilter, ChromaCase{0.0f, 1.0f, 1.2f, debugView}, ScaleMixCase{{0.0f, 0.0f, 1.0f}, 1.125f});
    }
    std::cout << "PASS: Legacy last active scale gain, rounding, overflow and debug scale selection\n";
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
} catch (...) {
    std::fputs("Grain delta fusion test failed\n", stderr);
    return 1;
}
