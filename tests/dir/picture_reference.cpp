#include "picture_reference.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {
    // Appendix D applied to the bytes from the ABI. Use the standard
    // library search and explicit FMA only for the two film interpolators.
    template <class X, class Y>
    Y sample(const std::vector<X>& axis, const std::vector<Y>& values, X position) {
        if (position <= axis.front()) {
            return values.front();
        }
        if (position >= axis.back()) {
            return values.back();
        }
        const auto j = static_cast<std::size_t>(std::upper_bound(axis.begin(), axis.end(), position) - axis.begin());
        const double left = axis[j - 1];
        const double gap = axis[j] - left;
        const double d = position - left;
        const float span = static_cast<float>(gap);
        float f = 0.F;
        if (std::isnormal(span)) {
            f = static_cast<float>(d) / span;
        } else if (!std::isinf(gap)) {
            f = static_cast<float>(d / gap);
        }
        return f == 1.F ? values[j] : std::fma(static_cast<Y>(f), values[j] - values[j - 1], values[j - 1]);
    }

    double inhibition(const std::vector<double>& table, float share) {
        const double u = 4096. * std::clamp(share, 0.F, 1.F);
        const auto cell = std::min(static_cast<unsigned>(u), 4095U);
        const double change = (u - cell) * (table[cell + 1] - table[cell]);
        return table[cell] + change;
    }

    void equal_bits(float actual, float expected, const char* stage, std::size_t pixel, int receiver) {
        ASSERT_TRUE(std::isfinite(expected));
        EXPECT_EQ(std::bit_cast<std::uint32_t>(actual), std::bit_cast<std::uint32_t>(expected))
            << stage << " pixel " << pixel << " channel " << receiver;
    }

    // The small integrated cases use full-size short and identity slots.
    // Index in scanline order, reversing the vertical offset for OFX.
    std::vector<float> pass(const std::vector<float>& plane, const FjDirPart& part, int width, int height, bool vertical) {
        std::vector<float> result(plane.size());
        const int length = vertical ? height : width;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const auto p = static_cast<std::size_t>(y) * width + x;
                const double centre = plane[p];
                double delta = 0.;
                for (int offset = -part.reach; offset <= part.reach; ++offset) {
                    const int j = vertical ? height - 1 - y : x;
                    const int phase = (j + offset + 2 * length * (1 + part.reach)) % (2 * length);
                    const int k = std::min(phase, 2 * length - 1 - phase);
                    const auto q = static_cast<std::size_t>(vertical ? (height - 1 - k) * width + x : y * width + k);
                    delta += (plane[q] - centre) * part.weights[offset + part.reach];
                }
                result[p] = static_cast<float>(centre + delta);
            }
        }
        return result;
    }
} // namespace

namespace JuicerTest {
    void DirReference::inspect(const FjPreparedHostData& prepared) {
        ++calls;
        const auto& film = prepared.film_development;
        const auto& dir = prepared.dir_couplers;
        const auto n = film.log_exposure.count;
        ASSERT_GT(n, 1U);
        ASSERT_EQ(film.density_rgb.count, 3 * n);
        axis.assign(film.log_exposure.data, film.log_exposure.data + n);
        gamma = film.gamma_rgb[0];
        spread = prepared.spatial_dir;
        recipe = dir.hash;
        for (unsigned c = 0; c < 3; ++c) {
            ASSERT_EQ(gamma, film.gamma_rgb[c]);
            auto& channel = channels[c];
            channel.density.resize(n);
            for (std::size_t i = 0; i < n; ++i) {
                channel.density[i] = film.density_rgb.data[3 * i + c];
            }
            if (!dir.active) {
                ASSERT_EQ(recipe, 0U);
                continue;
            }
            ASSERT_GT(recipe, 1U);
            ASSERT_EQ(dir.shares[c].count, n);
            ASSERT_EQ(dir.scale[c].count, n);
            ASSERT_EQ(dir.hold[c].count, 4097U);
            channel.shares.assign(dir.shares[c].data, dir.shares[c].data + n);
            channel.scale.assign(dir.scale[c].data, dir.scale[c].data + n);
            channel.hold.assign(dir.hold[c].data, dir.hold[c].data + 4097);
            for (unsigned i = 0; i < 3; ++i) {
                channel.weights[i] = dir.weights[i][c];
            }
        }
    }

    float DirReference::source(const float raw[3], int receiver) const {
        float parts[3]{};
        for (int i = 0; i < 3; ++i) {
            const float donor = sample(axis, channels[i].shares, raw[i] * gamma);
            parts[i] = donor * channels[receiver].weights[i];
        }
        return (parts[0] + parts[1]) + parts[2];
    }

    float DirReference::density(const float raw[3], int receiver, float arrival) const {
        const float x = raw[receiver];
        const float grey[]{x, x, x};
        const auto& channel = channels[receiver];
        const float graded = x * gamma;
        const double change = recipe ? inhibition(channel.hold, source(grey, receiver)) - inhibition(channel.hold, arrival) : 0.;
        if (change == 0.) {
            return sample(axis, channel.density, graded);
        }
        const double query = sample(axis, channel.scale, graded) + change;
        return sample(channel.scale, channel.density, query);
    }

    void DirReference::check_picture(const std::vector<DirPixel>& pixels, int width, int height) const {
        ASSERT_EQ(pixels.size(), static_cast<std::size_t>(width) * height);
        ASSERT_EQ(calls, 1);
        ASSERT_FALSE(axis.empty());
        for (const auto& pixel : pixels) {
            for (const float value : pixel.raw) {
                ASSERT_FALSE(std::isnan(value));
            }
        }
        for (int c = 0; c < 3; ++c) {
            std::vector<float> mixed(pixels.size());
            if (recipe) {
                ASSERT_EQ(channels[c].shares.size(), axis.size());
                for (std::size_t p = 0; p < pixels.size(); ++p) {
                    mixed[p] = source(pixels[p].raw, c);
                    if (spread.active) {
                        equal_bits(pixels[p].source[c], mixed[p], "source", p, c);
                    }
                }
            }
            std::vector<float> arriving;
            if (spread.active) {
                ASSERT_NE(recipe, 0U);
                for (const auto& part : spread.parts) {
                    if (!part.participating) {
                        continue;
                    }
                    ASSERT_FALSE(part.reduced);
                    ASSERT_NE(part.filter, FJ_DIR_WIDE);
                    auto rows = pass(mixed, part, width, height, false);
                    auto next = pass(rows, part, width, height, true);
                    if (arriving.empty()) {
                        arriving = std::move(next);
                    } else {
                        for (std::size_t p = 0; p < arriving.size(); ++p) {
                            const float delta = part.factor * (next[p] - arriving[p]);
                            arriving[p] += delta;
                        }
                    }
                }
                ASSERT_EQ(arriving.size(), pixels.size());
            }
            for (std::size_t p = 0; p < pixels.size(); ++p) {
                const float share = spread.active ? arriving[p] : mixed[p];
                if (spread.active) {
                    equal_bits(pixels[p].arrival[c], share, "arrival", p, c);
                }
                equal_bits(pixels[p].density[c], density(pixels[p].raw, c, share), "density", p, c);
                if (testing::Test::HasFailure()) {
                    return;
                }
            }
        }
    }
} // namespace JuicerTest
