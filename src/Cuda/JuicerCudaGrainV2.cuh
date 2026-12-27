// Adapted from Fotufilm's FilmTiles.h and Random.h, via the Film-Juicer G3 sampler.
// Copyright 2026 MUAStudio Inc. SPDX-License-Identifier: Apache-2.0
// See tests/grain/fotufilm-notice.md for source identity and license.
#pragma once

#include "Cuda/ImageLaunch.cuh"

#include "Cuda/JuicerCudaGrainV2.h"

namespace JuicerCuda::GrainV2 {
    namespace {
        struct FilmBox {
            float left;
            float right;
            float top;
            float bottom;
        };

        __device__ std::uint32_t pcg(std::uint32_t input) {
            const auto state = input * 747796405U + 2891336453U;
            const auto word = ((state >> ((state >> 28U) + 4U)) ^ state) * 277803737U;
            return (word >> 22U) ^ word;
        }

        // Keep the upstream block-coordinate, frame-seed and lane ordering.
        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
        __device__ std::uint32_t placement_hash(int bx, int by, std::uint32_t seed, int laying, int record) {
            const auto lane = static_cast<std::uint32_t>(200 + 3 * laying + record);
            return pcg(static_cast<std::uint32_t>(bx) ^
                       pcg(static_cast<std::uint32_t>(by) ^ pcg(seed ^ (lane * 0x9E3779B9U))));
        }

        __device__ FilmBox place_box(FilmBox box, std::uint32_t hash) {
            const auto turn = (hash >> 16U) & 7U;
            if ((turn & 1U) != 0U) {
                const float left = kPlacementBlock - box.right;
                box.right = kPlacementBlock - box.left;
                box.left = left;
            }
            if ((turn & 2U) != 0U) {
                const float top = kPlacementBlock - box.bottom;
                box.bottom = kPlacementBlock - box.top;
                box.top = top;
            }
            if ((turn & 4U) != 0U) {
                box = {box.top, box.bottom, box.left, box.right};
            }
            const float offsetX = static_cast<float>(hash & 255U) + kPlacementMargin;
            const float offsetY = static_cast<float>((hash >> 8U) & 255U) + kPlacementMargin;
            return {box.left + offsetX, box.right + offsetX, box.top + offsetY, box.bottom + offsetY};
        }

        __device__ float seam_weight(float coordinate, float start) {
            const float leading = __saturatef((coordinate - start + kSeam) / (2 * kSeam));
            const float trailing = __saturatef((start + kPlacementBlock + kSeam - coordinate) / (2 * kSeam));
            return leading * trailing;
        }

        // Keep the projection fraction and the input/grained pivots in operand order.
        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
        __device__ void reduce_chroma_wide(const float (&input)[kRecords], float (&grained)[kRecords], float fraction, float inputPivot, float grainPivot) {
            constexpr double weights[kRecords]{0.2126, 0.7152, 0.0722};
            double inputLight[kRecords];
            double grainLight[kRecords];
            double inputLuminance = 0.0;
            double grainLuminance = 0.0;
            for (int record = 0; record < kRecords; ++record) {
                inputLight[record] = exp10(static_cast<double>(inputPivot) - input[record]);
                grainLight[record] = exp10(static_cast<double>(grainPivot) - grained[record]);
                inputLuminance += weights[record] * inputLight[record];
                grainLuminance += weights[record] * grainLight[record];
            }
            const double sharedScale = (1.0 - fraction) * grainLuminance / inputLuminance;
            for (int record = 0; record < kRecords; ++record) {
                grained[record] = static_cast<float>(grainPivot - log10(fraction * grainLight[record] + sharedScale * inputLight[record]));
            }
        }

        __device__ void reduce_chroma(const float (&input)[kRecords], float (&grained)[kRecords], float fraction) {
            // The G2 stills use the scalar CMY transmission as linear display RGB.
            // Mix toward the input's chromaticity at the sampled luminance. Separate
            // density pivots keep each set of transmission weights well scaled.
            constexpr float weights[kRecords]{0.2126F, 0.7152F, 0.0722F};
            const float inputPivot = fminf(input[0], fminf(input[1], input[2]));
            const float grainPivot = fminf(grained[0], fminf(grained[1], grained[2]));
            // Allow enough exponent range for transmission and its weighted
            // mixture when the higher-resolution bounds exceed the FP32 proof.
            if (fmaxf(input[0], fmaxf(input[1], input[2])) - inputPivot > 33.F ||
                fmaxf(grained[0], fmaxf(grained[1], grained[2])) - grainPivot > 33.F) {
                reduce_chroma_wide(input, grained, fraction, inputPivot, grainPivot);
                return;
            }
            float inputLight[kRecords];
            float grainLight[kRecords];
            float inputLuminance = 0.F;
            float grainLuminance = 0.F;
            for (int record = 0; record < kRecords; ++record) {
                inputLight[record] = exp10f(inputPivot - input[record]);
                grainLight[record] = exp10f(grainPivot - grained[record]);
                inputLuminance += weights[record] * inputLight[record];
                grainLuminance += weights[record] * grainLight[record];
            }
            const float sharedScale = (1.F - fraction) * grainLuminance / inputLuminance;
            for (int record = 0; record < kRecords; ++record) {
                grained[record] = grainPivot - log10f(fraction * grainLight[record] + sharedScale * inputLight[record]);
            }
        }

        struct FilmQuadLevel {
            const FilmQuad* quads;
            int texelStride;

            __device__ const FilmQuad& operator[](int texel) const {
                return quads[static_cast<std::ptrdiff_t>(texel * texelStride)];
            }
        };

        template <typename Scalar>
        __device__ Scalar sum_inside_quad(FilmQuadLevel sums, Scalar x, Scalar y) {
            const int ix = min(static_cast<int>(x), kTileSide - 1);
            const int iy = min(static_cast<int>(y), kTileSide - 1);
            const Scalar ax = x - static_cast<Scalar>(ix);
            const Scalar ay = y - static_cast<Scalar>(iy);
            const FilmQuad q = sums[iy * kTileSide + ix];
            const auto a = static_cast<Scalar>(q.topLeft);
            const auto b = static_cast<Scalar>(q.topRight);
            const auto c = static_cast<Scalar>(q.bottomLeft);
            const auto d = static_cast<Scalar>(q.bottomRight);
            const Scalar cross = d - b - c + a;
            return a + (b - a) * ax + (c - a) * ay + cross * ax * ay;
        }

        __device__ float density_delta_quad(FilmQuadLevel sums, const FilmBox& box, float area, FilmLevel level) {
            constexpr float side = kTileSide;
            const bool wrapRight = box.right >= side;
            const bool wrapLeft = box.left >= side;
            const bool wrapBottom = box.bottom >= side;
            const bool wrapTop = box.top >= side;
            const float right = wrapRight ? box.right - side : box.right;
            const float left = wrapLeft ? box.left - side : box.left;
            const float bottom = wrapBottom ? box.bottom - side : box.bottom;
            const float top = wrapTop ? box.top - side : box.top;
            float bottomRight = sum_inside_quad(sums, right, bottom);
            float bottomLeft = sum_inside_quad(sums, left, bottom);
            float topRight = sum_inside_quad(sums, right, top);
            float topLeft = sum_inside_quad(sums, left, top);

            // Ordered edges can wrap together. Reuse each strip but keep the
            // horizontal, vertical and diagonal additions in order per corner.
            if (wrapRight) {
                const float bottomStrip = sum_inside_quad(sums, side, bottom);
                const float topStrip = sum_inside_quad(sums, side, top);
                bottomRight += bottomStrip;
                topRight += topStrip;
                if (wrapLeft) {
                    bottomLeft += bottomStrip;
                    topLeft += topStrip;
                }
            }
            if (wrapBottom) {
                const float rightStrip = sum_inside_quad(sums, right, side);
                const float leftStrip = sum_inside_quad(sums, left, side);
                bottomRight += rightStrip;
                bottomLeft += leftStrip;
                if (wrapTop) {
                    topRight += rightStrip;
                    topLeft += leftStrip;
                }
            }
            if (wrapRight && wrapBottom) {
                const float corner = sums[kQuadsPerLevel - 1].bottomRight;
                bottomRight += corner;
                if (wrapLeft) {
                    bottomLeft += corner;
                }
                if (wrapTop) {
                    topRight += corner;
                }
                if (wrapLeft && wrapTop) {
                    topLeft += corner;
                }
            }
            const float integrated = bottomRight - bottomLeft - topRight + topLeft;
            const float light = level.meanLight + integrated / area;
            return -log10f(fmaxf(light, 1e-9F)) - level.meanDensity;
        }

        __device__ double texel_delta(FilmQuadLevel sums, int x, int y) {
            const FilmQuad q = sums[(y % kTileSide) * kTileSide + (x % kTileSide)];
            return (static_cast<double>(q.bottomRight) - q.bottomLeft) -
                   (static_cast<double>(q.topRight) - q.topLeft);
        }

        __device__ float density_delta_subtexel(FilmQuadLevel sums, const FilmBox& box, double width, FilmLevel level) {
            // The placement margin keeps these edges positive. Each axis
            // crosses at most one texel edge. Difference the SAT at texel
            // corners before weighting, so the light error does not grow as
            // the inverse area of the footprint.
            const int x = static_cast<int>(box.left);
            const int y = static_cast<int>(box.top);
            const double ax = fmax(width - (x + 1.0 - box.left), 0.0) / width;
            const double ay = fmax(width - (y + 1.0 - box.top), 0.0) / width;
            const double top = (1.0 - ax) * texel_delta(sums, x, y) + ax * texel_delta(sums, x + 1, y);
            const double bottom = (1.0 - ax) * texel_delta(sums, x, y + 1) + ax * texel_delta(sums, x + 1, y + 1);
            const float light = static_cast<float>(level.meanLight + (1.0 - ay) * top + ay * bottom);
            return -log10f(fmaxf(light, 1e-9F)) - level.meanDensity;
        }
        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters) SAT coordinates are ordered x, y.
        __device__ double periodic_prefix_quad(FilmQuadLevel sums, double x, double y) {
            const double nx = floor(x / kTileSide);
            const double ny = floor(y / kTileSide);
            const double tx = x - nx * kTileSide;
            const double ty = y - ny * kTileSide;
            const double side = kTileSide;
            // Whole periods, the two residual strips, and their shared corner.
            return sum_inside_quad(sums, tx, ty) +
                   nx * sum_inside_quad(sums, side, ty) +
                   ny * sum_inside_quad(sums, tx, side) +
                   nx * ny * sums[kQuadsPerLevel - 1].bottomRight;
        }

        __device__ float density_delta_periodic(FilmQuadLevel sums, const FilmBox& center, double width, FilmLevel level) {
            const double left = center.left - width * 0.5;
            const double top = center.top - width * 0.5;
            const double x0 = left - floor(left / kTileSide) * kTileSide;
            const double y0 = top - floor(top / kTileSide) * kTileSide;
            const double x1 = x0 + width;
            const double y1 = y0 + width;
            const double sum = periodic_prefix_quad(sums, x1, y1) -
                               periodic_prefix_quad(sums, x0, y1) -
                               periodic_prefix_quad(sums, x1, y0) +
                               periodic_prefix_quad(sums, x0, y0);
            const float light = static_cast<float>(level.meanLight + sum / (width * width));
            return -log10f(fmaxf(light, 1e-9F)) - level.meanDensity;
        }

        struct RecordBlend {
            int low;
            float fraction;
        };

        __device__ RecordBlend record_blend(const FilmTables& tables, int record, const float (&input)[kRecords]) {
            const auto& table = tables.records[record];
            const float net = input[record];
            // Reversal bank levels advance toward lower developed density.
            const float gross = tables.reverseDensityLookup ? table.maximumGross - net : net + table.offset;
            const float level = __saturatef((gross - table.minimumGross) /
                                            fmaxf(table.maximumGross - table.minimumGross, 1e-6F)) *
                                (kLevels - 1);
            const int low = min(static_cast<int>(level), kLevels - 2);
            const float fraction = level - static_cast<float>(low);
            return {low, fraction};
        }

        // Rotate and integrate independently for each record, even on a shared seam.
        __device__ float placement_delta(const FilmQuad* sums, const FilmTables& tables, RecordBlend blend, int record, FilmBox local, std::uint32_t hash) {
            const float footprint = tables.footprint;
            const auto* levels = tables.records[record].levels + blend.low;
            const auto lowLayout = film_quad_level_layout(record, blend.low);
            const auto highLayout = film_quad_level_layout(record, blend.low + 1);
            const FilmQuadLevel lowSums{sums + lowLayout.offset, lowLayout.texelStride};
            const FilmQuadLevel highSums{sums + highLayout.offset, highLayout.texelStride};
            if (footprint > kSingleWrapMaxFootprint) {
                const auto center = place_box(local, hash);
                const float low = density_delta_periodic(lowSums, center, footprint, levels[0]);
                const float high = density_delta_periodic(highSums, center, footprint, levels[1]);
                return low + (high - low) * blend.fraction;
            }
            FilmBox box = place_box(local, hash);
            float area = fmaxf((local.right - local.left) * (local.bottom - local.top), 1e-6F);
            if (footprint > kCalibratedMaxFootprint) {
                // Each center-weighted placement contributes its full
                // square in transmission. Translate the box to a first
                // corner in [0, 256), with at most one wrap per axis.
                const float dx = floorf(box.left / kTileSide) * kTileSide;
                const float dy = floorf(box.top / kTileSide) * kTileSide;
                box = {box.left - dx, box.right - dx, box.top - dy, box.bottom - dy};
                area = (box.right - box.left) * (box.bottom - box.top);
            }
            const bool subtexel = footprint < 1.F;
            const float low = subtexel ? density_delta_subtexel(lowSums, box, footprint, levels[0])
                                       : density_delta_quad(lowSums, box, area, levels[0]);
            const float high = subtexel ? density_delta_subtexel(highSums, box, footprint, levels[1])
                                        : density_delta_quad(highSums, box, area, levels[1]);
            return low + (high - low) * blend.fraction;
        }

        // The three records see the same blocks in the same row-major order.
        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
        __device__ void sample_laying_quad(const FilmQuad* sums, const FilmTables& tables, const RecordBlend (&blends)[kRecords], float cx, float cy, std::uint32_t seed, int laying, float (&totals)[kRecords]) {
            const float footprint = tables.footprint;
            const int firstX = static_cast<int>(floorf((cx - kSeam) / kPlacementBlock));
            const int lastX = static_cast<int>(floorf((cx + kSeam) / kPlacementBlock));
            const int firstY = static_cast<int>(floorf((cy - kSeam) / kPlacementBlock));
            const int lastY = static_cast<int>(floorf((cy + kSeam) / kPlacementBlock));
            const float half = footprint * 0.5F;
            const bool wide = footprint > kCalibratedMaxFootprint;
            const bool subtexel = footprint < 1.0F;
            const bool periodic = footprint > kSingleWrapMaxFootprint;
            float value[kRecords]{};
            float normSquared = 0;
            for (int by = firstY; by <= lastY; ++by) {
                const float top = static_cast<float>(by * kPlacementBlock);
                const float weightY = seam_weight(cy, top);
                for (int bx = firstX; bx <= lastX; ++bx) {
                    const float left = static_cast<float>(bx * kPlacementBlock);
                    const float weight = seam_weight(cx, left) * weightY;
                    if (weight == 0) {
                        continue;
                    }
                    FilmBox local{};
                    if (periodic) {
                        // Rotate the center before forming the Float64 square.
                        const float x = cx - left;
                        const float y = cy - top;
                        local = {x, x, y, y};
                    } else if (wide || subtexel) {
                        // Form edges in placement coordinates to keep their
                        // accuracy independent of the global edge.
                        const float x0 = (cx - left) - half;
                        const float y0 = (cy - top) - half;
                        local = {x0, x0 + footprint, y0, y0 + footprint};
                    } else {
                        // Preserve the calibrated global edge arithmetic.
                        const float x0 = cx - half;
                        const float y0 = cy - half;
                        local = {x0 - left, (x0 + footprint) - left, y0 - top, (y0 + footprint) - top};
                    }
#pragma unroll
                    for (int record = 0; record < kRecords; ++record) {
                        const auto hash = placement_hash(bx, by, seed, laying, record);
                        value[record] += weight * placement_delta(sums, tables, blends[record], record, local, hash);
                    }
                    normSquared += weight * weight;
                }
            }
            const float norm = sqrtf(fmaxf(normSquared, 1e-12F));
            for (int record = 0; record < kRecords; ++record) {
                totals[record] += value[record] / norm;
            }
        }

        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters) Pitch, seed and pixel coordinates follow the original sampler's operands.
        __device__ void sample_quad(const FilmQuad* sums, const FilmTables& tables, float pitch, std::uint32_t seed, int x, int y, const float (&input)[kRecords], float (&delta)[kRecords]) {
            RecordBlend blends[kRecords];
            for (int record = 0; record < kRecords; ++record) {
                blends[record] = record_blend(tables, record, input);
            }
            const float cx = (static_cast<float>(x) + 0.5F) * pitch;
            const float cy = (static_cast<float>(y) + 0.5F) * pitch;
            float sum[kRecords]{};
            for (int laying = 0; laying < kLayings; ++laying) {
                const int texelShift = kPlacementBlock * laying / kLayings;
                const float shift = static_cast<float>(texelShift);
                sample_laying_quad(sums, tables, blends, cx + shift, cy + shift, seed, laying, sum);
            }
            for (int record = 0; record < kRecords; ++record) {
                const auto& table = tables.records[record];
                const auto [low, fraction] = blends[record];
                const float other = 1 - fraction;
                const float kept = other * other + fraction * fraction +
                                   2 * fraction * other * table.levels[low].correlation;
                delta[record] = sum[record] / sqrtf(fmaxf(kept * kLayings, 1e-12F));
            }
        }

        // Coordinates are in the selected raster or Full sampling lattice.
        __device__ void grain_at(const FilmQuad* sums, const FilmTables& tables, const FilmFrame& frame, float pitch, int x, int y, const float (&input)[kRecords], float (&grained)[kRecords]) {
            float blended[kRecords];
            sample_quad(sums, tables, pitch, frame.seed, x, y, input, blended);
            const float t = frame.temporalFraction;
            if (t != 0.F) {
                float other[kRecords];
                sample_quad(sums, tables, pitch, frame.nextSeed, x, y, input, other);
                const float weight = 1.F - t;
                for (int record = 0; record < kRecords; ++record) {
                    blended[record] = (weight * blended[record] + t * other[record]) / sqrtf(weight * weight + t * t);
                }
            }
            bool changed = false;
            for (int record = 0; record < kRecords; ++record) {
                grained[record] = input[record];
                if (blended[record] != 0.F && frame.amounts[record] != 0.F) {
                    grained[record] += frame.amounts[record] * blended[record];
                    changed = changed || grained[record] != input[record];
                }
            }
            if (changed && frame.chromaFraction < 1.F) {
                reduce_chroma(input, grained, frame.chromaFraction);
            }
        }

        __global__ void apply_quad(const FilmQuad* sums, FilmTables tables, FilmFrame frame, FilmPlanes planes, JuicerCuda::FirstRow firstRow) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(firstRow.value + static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y);
            if (x >= frame.width || y >= frame.height) {
                return;
            }
            const auto index = static_cast<std::size_t>(y) * static_cast<std::size_t>(frame.stride) + static_cast<std::size_t>(x);
            const float input[kRecords]{planes.cyan[index], planes.magenta[index], planes.yellow[index]};
            float grained[kRecords];
            grain_at(sums, tables, frame, frame.pitch, x + frame.originX, y + frame.originY, input, grained);
            planes.cyan[index] = grained[0];
            planes.magenta[index] = grained[1];
            planes.yellow[index] = grained[2];
        }

        struct Aperture {
            double start;
            double end;

            [[nodiscard]] __device__ int first_cell() const {
                return static_cast<int>(start);
            }

            [[nodiscard]] __device__ int end_cell() const {
                return end > start ? static_cast<int>(ceil(end)) : first_cell();
            }

            [[nodiscard]] __device__ double overlap(int cell) const {
                return fmin(end, cell + 1.0) - fmax(start, static_cast<double>(cell));
            }
        };

        enum class ApertureAxis : std::uint8_t {
            X,
            Y
        };

        __device__ Aperture aperture(const ProxyGrid& grid, ApertureAxis axis, int pixel) {
            const auto index = static_cast<std::size_t>(axis);
            const auto edge = [&](double i) {
                return fmin(grid.extent[index], fmax(0.0, fma(i, grid.step[index], grid.origin[index])));
            };
            return {edge(pixel), edge(pixel + 1.0)};
        }

        // The Rust film bounds enclose the clean and grained density within
        // a 64 D span. Relative light and its area sum fit in Float64.
        __device__ void add_proxy_cell(const FilmQuad* sums, const FilmTables& tables, const FilmFrame& frame, int column, int row, const float (&input)[kRecords], double area, ApertureSum& integral) {
            float grained[kRecords];
            grain_at(sums, tables, frame, tables.footprint, column, row, input, grained);
            for (int record = 0; record < kRecords; ++record) {
                integral.light[record] += area * exp10(static_cast<double>(input[record]) - grained[record]);
            }
            integral.area += area;
        }

        __device__ void merge_proxy_sum(ApertureSum& total, const ApertureSum& partial) {
            for (int record = 0; record < kRecords; ++record) {
                total.light[record] += partial.light[record];
            }
            total.area += partial.area;
        }

        __device__ void write_proxy_density(FilmPlanes planes, std::size_t index, const ApertureSum& total) {
            if (total.area == 0.0) {
                return;
            }
            float* records[kRecords]{planes.cyan, planes.magenta, planes.yellow};
            for (int record = 0; record < kRecords; ++record) {
                // With zero grain the same overlap sums preserve the input word.
                if (total.light[record] != total.area) {
                    records[record][index] = static_cast<float>(records[record][index] - log10(total.light[record] / total.area));
                }
            }
        }

        __global__ void apply_proxy(const FilmQuad* sums, FilmTables tables, FilmFrame frame, FilmPlanes planes, JuicerCuda::FirstRow firstRow) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(firstRow.value + static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y);
            if (x >= frame.width || y >= frame.height) {
                return;
            }
            const auto index = static_cast<std::size_t>(y) * static_cast<std::size_t>(frame.stride) + static_cast<std::size_t>(x);
            const float input[kRecords]{planes.cyan[index], planes.magenta[index], planes.yellow[index]};
            const auto horizontal = aperture(frame.proxy, ApertureAxis::X, x + frame.originX);
            const auto vertical = aperture(frame.proxy, ApertureAxis::Y, y + frame.originY);
            ApertureSum total{};
            for (int row = vertical.first_cell(); row < vertical.end_cell(); ++row) {
                const double height = vertical.overlap(row);
                for (int column = horizontal.first_cell(); column < horizontal.end_cell(); ++column) {
                    add_proxy_cell(sums, tables, frame, column, row, input, horizontal.overlap(column) * height, total);
                }
            }
            write_proxy_density(planes, index, total);
        }

        constexpr unsigned int kProxyThreads = 128;

        struct ProxyBatch {
            std::size_t firstPixel;
            std::uint64_t firstSample;
            unsigned int blocksPerPixel;
            bool lastPass;
        };

        __global__ void integrate_proxy_batch(const FilmQuad* sums, FilmTables tables, FilmFrame frame, FilmPlanes planes, ProxyBatch batch) {
            const auto width = static_cast<std::size_t>(frame.width);
            const auto pixel = batch.firstPixel + blockIdx.y;
            const auto x = pixel % width;
            const auto y = pixel / width;
            const auto index = y * static_cast<std::size_t>(frame.stride) + x;
            const float input[kRecords]{planes.cyan[index], planes.magenta[index], planes.yellow[index]};
            const auto horizontal = aperture(frame.proxy, ApertureAxis::X, static_cast<int>(x) + frame.originX);
            const auto vertical = aperture(frame.proxy, ApertureAxis::Y, static_cast<int>(y) + frame.originY);
            const auto columns = static_cast<std::uint64_t>(horizontal.end_cell() - horizontal.first_cell());
            const auto rows = static_cast<std::uint64_t>(vertical.end_cell() - vertical.first_cell());
            const auto first = batch.firstSample + static_cast<std::uint64_t>(blockIdx.x) * kProxySamplesPerBlock;
            const auto count = columns * rows;
            const auto stop = first + kProxySamplesPerBlock;
            const auto end = stop < count ? stop : count;
            ApertureSum integral{};
            for (auto cell = first + threadIdx.x; cell < end; cell += kProxyThreads) {
                const auto column = horizontal.first_cell() + static_cast<int>(cell % columns);
                const auto row = vertical.first_cell() + static_cast<int>(cell / columns);
                add_proxy_cell(sums, tables, frame, column, row, input, horizontal.overlap(column) * vertical.overlap(row), integral);
            }
            __shared__ ApertureSum partial[kProxyThreads];
            partial[threadIdx.x] = integral;
            for (unsigned int stride = kProxyThreads / 2; stride != 0; stride /= 2) {
                __syncthreads();
                if (threadIdx.x < stride) {
                    merge_proxy_sum(partial[threadIdx.x], partial[threadIdx.x + stride]);
                }
            }
            if (threadIdx.x == 0) {
                frame.proxyWorkspace->partial[blockIdx.y][blockIdx.x] = partial[0];
            }
        }

        __global__ void combine_proxy_batch(FilmFrame frame, FilmPlanes planes, ProxyBatch batch) {
            const auto slot = threadIdx.x;
            auto& workspace = *frame.proxyWorkspace;
            ApertureSum total = batch.firstSample == 0 ? ApertureSum{} : workspace.total[slot];
            for (unsigned int block = 0; block < batch.blocksPerPixel; ++block) {
                merge_proxy_sum(total, workspace.partial[slot][block]);
            }
            if (batch.lastPass) {
                const auto pixel = batch.firstPixel + slot;
                const auto width = static_cast<std::size_t>(frame.width);
                const auto index = (pixel / width) * static_cast<std::size_t>(frame.stride) + pixel % width;
                write_proxy_density(planes, index, total);
            } else {
                workspace.total[slot] = total;
            }
        }

    } // namespace
} // namespace JuicerCuda::GrainV2
