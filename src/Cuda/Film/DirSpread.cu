#include "Cuda/Film/DirDensity.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(JUICER_TEST_SEAMS)
#include "dir_layout_observation.h"
#elif defined(JUICER_DIR_SPREAD_TESTS)
#include "dir_observation.h"
#if defined(JUICER_TALL_FRAME_TESTS)
#include "tall_spread.h"
#endif
#endif

namespace JuicerCuda {
    namespace {
        struct Grid {
            int width;
            int height;

            __host__ __device__ std::size_t pixels() const {
                return static_cast<std::size_t>(width) * height;
            }

            // Coordinates in photographic order. Memory begins with the bottom row.
            __device__ std::size_t index(int x, int y) const {
                return static_cast<std::size_t>(height - 1 - y) * width + x;
            }
        };

        __device__ float combine(float previous, float sample, float factor, bool initialize, DirFault fault) {
            fault.check(isfinite(sample));
            if (!initialize) {
                sample = __fadd_rn(previous, __fmul_rn(factor, __fsub_rn(sample, previous)));
                fault.check(isfinite(sample));
            }
            return sample;
        }

        struct Output {
            float* plane;
            float factor;
            bool initialize;
            DirFault fault;

            __device__ void store(std::size_t index, float sample) const {
                plane[index] = combine(initialize ? 0.0f : plane[index], sample, factor, initialize, fault);
            }
        };

        __device__ std::size_t pixel() {
            return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        }

        __device__ std::size_t stride() {
            return static_cast<std::size_t>(gridDim.x) * blockDim.x;
        }

        __global__ void identity_part(Grid grid, const float* raw, Output output) {
            for (auto i = pixel(); i < grid.pixels(); i += stride()) {
                // The radius-zero short pass adds a zero delta. This only
                // changes the sign of a negative zero. Raw remains untouched.
                output.store(i, __fadd_rn(raw[i], 0.0f));
            }
        }

        __device__ int mirror(int index, int offset, int count) {
            const auto period = 2LL * count;
            auto phase = (static_cast<long long>(index) + offset) % (2LL * count);
            if (phase < 0) {
                phase += period;
            }
            return static_cast<int>(phase < count ? phase : period - 1 - phase);
        }

        template <bool Columns>
        __global__ void short_pass(Grid grid, const float* source, DirPart part, Output output) {
            for (auto i = pixel(); i < grid.pixels(); i += stride()) {
                const int x = static_cast<int>(i % grid.width);
                const int y = grid.height - 1 - static_cast<int>(i / grid.width);
                const double centre = source[i];
                double sum = 0;
                for (int d = -part.reach; d <= part.reach; ++d) {
                    const auto j = Columns ? grid.index(x, mirror(y, d, grid.height)) : grid.index(mirror(x, d, grid.width), y);
                    const double delta = __dsub_rn(source[j], centre);
                    sum = __dadd_rn(sum, __dmul_rn(part.weights[d + part.reach], delta));
                }
                output.store(i, __double2float_rn(__dadd_rn(centre, sum)));
            }
        }

        __global__ void reduce_dir(Grid halfGrid, const float* source, Output output) {
            const Grid full{halfGrid.width * 2, halfGrid.height * 2};
            for (auto i = pixel(); i < halfGrid.pixels(); i += stride()) {
                const int x = 2 * static_cast<int>(i % halfGrid.width);
                const int y = 2 * (halfGrid.height - 1 - static_cast<int>(i / halfGrid.width));
                const float first = source[full.index(x, y)];
                const float right = __fsub_rn(source[full.index(x + 1, y)], first);
                const float down = __fsub_rn(source[full.index(x, y + 1)], first);
                const float diagonal = __fsub_rn(source[full.index(x + 1, y + 1)], first);
                const float delta = __fadd_rn(__fadd_rn(right, down), diagonal);
                output.store(i, __fadd_rn(first, __fmul_rn(0.25f, delta)));
            }
        }

        __device__ float quarter(float a, float b) {
            return __fadd_rn(a, __fmul_rn(0.25f, __fsub_rn(b, a)));
        }

        template <int Parts>
        struct Tails {
            const float* planes[Parts]{};
            float factors[Parts]{};
        };

        template <int Parts>
        __global__ void enlarge_dir(Grid grid, Tails<Parts> tails, float* arrival, bool initialize, DirFault fault) {
            const Grid small{grid.width / 2, grid.height / 2};
            for (auto i = pixel(); i < grid.pixels(); i += stride()) {
                const int x = static_cast<int>(i % grid.width);
                const int y = grid.height - 1 - static_cast<int>(i / grid.width);
                const int otherX = mirror(x / 2, x % 2 ? 1 : -1, small.width);
                const int otherY = mirror(y / 2, y % 2 ? 1 : -1, small.height);
                // Blend in slot order with a single store. Without a core, the first tail seeds the result.
                // Keep each rounding step and fault check even when a factor rounds to zero.
                float result = initialize ? 0.0f : arrival[i];
#pragma unroll
                for (int slot = 0; slot < Parts; ++slot) {
                    const auto* source = tails.planes[slot];
                    const float row = quarter(source[small.index(x / 2, y / 2)], source[small.index(otherX, y / 2)]);
                    const float next = quarter(source[small.index(x / 2, otherY)], source[small.index(otherX, otherY)]);
                    result = combine(result, quarter(row, next), tails.factors[slot], initialize && slot == 0, fault);
                }
                arrival[i] = result;
            }
        }

        __device__ bool valid_line(const DirLine& line) {
            return isfinite(line.average) && isfinite(line.speed) && isfinite(line.place) && isfinite(line.first);
        }

        __device__ float advance_line(DirLine& line, const double* step, float sample) {
            line.average = __fma_rn(step[0], __dsub_rn(sample, line.average), line.average);
            const double damped = __fma_rn(-step[2], line.speed, line.speed);
            line.speed = __fma_rn(step[1], __dsub_rn(line.average, line.place), damped);
            line.place = __dadd_rn(line.place, line.speed);
            return __double2float_rn(line.place);
        }

        __device__ double turn_component(const double* row, double average, double speed, double place) {
            const double sum = __dadd_rn(__dmul_rn(average, row[0]), __dmul_rn(speed, row[1]));
            return __dadd_rn(sum, __dmul_rn(place, row[2]));
        }

        __device__ void turn_line(DirLine& line, const double* turn) {
            const double average = __dsub_rn(line.average, line.first);
            const double speed = line.speed;
            const double place = __dsub_rn(line.place, line.first);
            line.average = __dadd_rn(line.first, turn_component(turn, average, speed, place));
            line.speed = turn_component(turn + 3, average, speed, place);
            line.place = __dadd_rn(line.first, turn_component(turn + 6, average, speed, place));
        }

        enum class Sweep : std::uint8_t {
            Whole,
            Start,
            Forward,
            Reverse
        };

        struct Band {
            int begin;
            int end;
            DirLine* carry;
        };

        struct FilterPlane {
            const float* raw;
            float* work;
            Output output;
        };

        struct FilterPlanes {
            FilterPlane receivers[3];
        };

        template <int Parts>
        struct WideBatch {
            FilterPlanes planes[Parts]{};
            DirPart parts[Parts]{};
        };

        template <bool Columns, Sweep Pass, int Parts = 1>
        __global__ void wide_pass(Grid grid, const __grid_constant__ WideBatch<Parts> batch, Band band) {
            const int length = Columns ? grid.height : grid.width;
            const int count = Columns ? grid.width : grid.height;
            if (pixel() >= static_cast<std::size_t>(count)) {
                return;
            }
            const unsigned slot = Parts == 1 ? 0 : blockIdx.z;
            const auto& plane = batch.planes[slot].receivers[blockIdx.y];
            const auto& part = batch.parts[slot];
            auto* const work = plane.work;
            const auto* source = Columns ? work : plane.raw;
            const Output output = Columns ? plane.output : Output{work, 1, true, plane.output.fault};
            const int line = static_cast<int>(pixel());
            const auto index = [&](int pos) {
                return Columns ? grid.index(line, pos) : grid.index(pos, line);
            };
            const auto prefetch = [&](int k) {
                if constexpr (!Columns && Pass == Sweep::Whole) {
                    // Lanes read different rows. Prefetch within each row during both the start sum and forward sweep.
                    if ((k & 7) == 0 && band.end - k > 16) {
                        asm volatile("prefetch.global.L1 [%0];" : : "l"(source + index(k + 16)));
                    }
                }
            };
            const auto fault = output.fault;
            DirLine state{};
            if constexpr (Pass != Sweep::Whole) {
                if (Pass != Sweep::Start || band.begin != 0) {
                    state = band.carry[line];
                    fault.check(valid_line(state));
                }
            }
            if constexpr (Pass == Sweep::Whole || Pass == Sweep::Start) {
                if (band.begin == 0) {
                    state.first = source[index(0)];
                }
                const auto* starts = part.starts + (Columns ? 3ULL * grid.width : 0);
                // Shorten only the start sum for whole lines. Both sweeps still visit every sample.
                // At the cutoff the slowest pole retains at most exp(-40) of its initial value.
                const double cutoff = Pass == Sweep::Whole ? __ddiv_ru(40.0, part.step[0]) : 0.0;
                const int prefix = cutoff > 0.0 && cutoff < band.end ? __double2int_ru(cutoff) : band.end;
                // The host validates all weights before upload, so skip rechecking unused terms.
                // A large or nonfinite first omitted average weight forces the full sum.
                const int startEnd = prefix < band.end && fabs(starts[3ULL * prefix]) <= 4.248354255291589e-18 ? prefix : band.end;
                for (int k = band.begin; k < startEnd; ++k) {
                    prefetch(k);
                    const double delta = __dsub_rn(source[index(k)], state.first);
                    const auto* row = starts + 3ULL * k;
                    state.average = __fma_rn(row[0], delta, state.average);
                    state.speed = __fma_rn(row[1], delta, state.speed);
                    state.place = __fma_rn(row[2], delta, state.place);
                }
                if (band.end == length) {
                    state.average = __dadd_rn(state.first, state.average);
                    state.place = __dadd_rn(state.first, state.place);
                }
                fault.check(valid_line(state));
            }
            if constexpr (Pass == Sweep::Whole || Pass == Sweep::Forward) {
                for (int k = band.begin; k < band.end; ++k) {
                    prefetch(k);
                    const auto i = index(k);
                    const float sample = advance_line(state, part.step, source[i]);
                    fault.check(isfinite(sample));
                    work[i] = sample;
                }
                fault.check(valid_line(state));
                if (band.end == length) {
                    turn_line(state, part.turn);
                    fault.check(valid_line(state));
                }
            }
            if constexpr (Pass == Sweep::Whole || Pass == Sweep::Reverse) {
                for (int k = band.end; k > band.begin;) {
                    const auto i = index(--k);
                    output.store(i, advance_line(state, part.step, work[i]));
                }
                fault.check(valid_line(state));
            }
            if constexpr (Pass != Sweep::Whole) {
                band.carry[line] = state;
            }
        }

        template <int Threads = 128, typename Kernel, typename... Args>
        cudaError_t launch(const DirSpread& spread, const char* stage, dim3 blocks, Kernel kernel, const Args&... args) {
#ifdef JUICER_DIR_SPREAD_TESTS
            if (const auto status = JuicerTest::before_dir_pass(stage, spread.stream); status != cudaSuccess) {
                return status;
            }
#else
            (void)stage;
#endif
            kernel<<<blocks, Threads, 0, spread.stream>>>(args...);
            const auto status = cudaGetLastError();
#ifdef JUICER_DIR_SPREAD_TESTS
            if (status == cudaSuccess) {
                return JuicerTest::after_dir_pass(stage, spread.stream);
            }
#endif
            return status;
        }

        int blocks_for(Grid grid) {
            return static_cast<int>(std::min<std::size_t>((grid.pixels() + 127) / 128, 65535));
        }

        template <bool Columns>
        cudaError_t sweep_bands(const DirSpread& spread, Grid grid, const WideBatch<1>& batch) {
            const int length = Columns ? grid.height : grid.width;
            const int lines = Columns ? grid.width : grid.height;
            if (!spread.carry || spread.bandSamples <= 0) {
                return cudaErrorInvalidValue;
            }
            const int blocks = 1 + (lines - 1) / 128;
            // Every start reads the original input. Columns overwrite that input
            // on the way out. Use the same boundaries in reverse on the way back.
            const int last = (length - 1) / spread.bandSamples;
            for (const Sweep pass : {Sweep::Start, Sweep::Forward, Sweep::Reverse}) {
                for (int i = 0; i <= last; ++i) {
                    const int begin = (pass == Sweep::Reverse ? last - i : i) * spread.bandSamples;
                    const Band band{begin, begin + std::min(length - begin, spread.bandSamples), spread.carry};
                    auto kernel = wide_pass<Columns, Sweep::Start>;
                    const char* stage = "start";
                    if (pass == Sweep::Forward) {
                        kernel = wide_pass<Columns, Sweep::Forward>;
                        stage = "forward";
                    } else if (pass == Sweep::Reverse) {
                        kernel = wide_pass<Columns, Sweep::Reverse>;
                        stage = "reverse";
                    }
                    if (const auto status = launch(spread, stage, blocks, kernel, grid, batch, band); status != cudaSuccess) {
                        return status;
                    }
                }
            }
            return cudaSuccess;
        }

        template <bool Columns, int Parts>
        cudaError_t sweep(const DirSpread& spread, Grid grid, const WideBatch<Parts>& batch, int count) {
#if defined(JUICER_TALL_FRAME_TESTS)
            const bool check = (!Columns || batch.planes[0].receivers[0].output.initialize) && spread.bandSamples == kDirBandSamples;
            for (int i = 0; check && i < count * Parts; ++i) {
                const auto& plane = batch.planes[i / count].receivers[i % count];
                if (const auto status = JuicerTest::capture_dir_lines(i, grid.width, grid.height, Columns ? plane.work : plane.raw, spread.stream); status != cudaSuccess) {
                    return status;
                }
            }
#endif
            const int length = Columns ? grid.height : grid.width;
            cudaError_t status;
            if (length <= spread.bandSamples) {
                const int lines = Columns ? grid.width : grid.height;
                // One warp per block spreads strided row reads across more SMs. Column lanes read adjacent pixels.
                constexpr int threads = Columns ? 128 : 32;
                const int blocks = 1 + (lines - 1) / threads;
                status = launch<threads>(spread, Columns ? "columns" : "rows", dim3(blocks, count, Parts), wide_pass<Columns, Sweep::Whole, Parts>, grid, batch, Band{0, length, nullptr});
            } else if constexpr (Parts == 1) {
                // Banded launches share one carry buffer and address only receiver slot zero.
                if (count != 1) {
                    return cudaErrorInvalidValue;
                }
                status = sweep_bands<Columns>(spread, grid, batch);
            } else {
                return cudaErrorInvalidValue;
            }
#if defined(JUICER_TALL_FRAME_TESTS)
            for (int i = 0; check && status == cudaSuccess && i < count * Parts; ++i) {
                const auto& plane = batch.planes[i / count].receivers[i % count];
                if (const auto compared = JuicerTest::compare_dir_lines(i, Columns, grid.width, grid.height, batch.parts[i / count], Columns ? plane.output.plane : plane.work, spread.stream); compared != cudaSuccess) {
                    return compared;
                }
            }
#endif
            return status;
        }

        template <int Parts>
        cudaError_t filter_wide(const DirSpread& spread, Grid grid, const WideBatch<Parts>& batch, int count) {
            if (const auto status = sweep<false>(spread, grid, batch, count); status != cudaSuccess) {
                return status;
            }
            return sweep<true>(spread, grid, batch, count);
        }

        cudaError_t filter_part(const DirSpread& spread, Grid grid, const FilterPlanes& planes, int count, const DirPart& part) {
            if (part.filter == DirFilter::Wide) {
                return filter_wide(spread, grid, WideBatch<1>{{planes}, {part}}, count);
            }
            for (int i = 0; i < count; ++i) {
                const auto& [raw, work, output] = planes.receivers[i];
                if (part.filter == DirFilter::Identity) {
                    if (const auto status = launch(spread, "identity", blocks_for(grid), identity_part, grid, raw, output); status != cudaSuccess) {
                        return status;
                    }
                } else if (part.filter == DirFilter::Short) {
                    const Output rows{work, 1, true, output.fault};
                    if (const auto status = launch(spread, "short rows", blocks_for(grid), short_pass<false>, grid, raw, part, rows); status != cudaSuccess) {
                        return status;
                    }
                    if (const auto status = launch(spread, "short columns", blocks_for(grid), short_pass<true>, grid, work, part, output); status != cudaSuccess) {
                        return status;
                    }
                } else {
                    return cudaErrorInvalidValue;
                }
            }
            return cudaSuccess;
        }

        bool batch_tails(const DirSpread& spread) {
#if defined(JUICER_TEST_SEAMS)
            if (JuicerTest::force_sequential_half_grid()) {
                return false;
            }
#endif
            for (int i = 1; i < 4; ++i) {
                const auto& part = spread.parts[i];
                if (!part.participating || !part.reduced || part.filter != DirFilter::Wide) {
                    return false;
                }
            }
            return true;
        }

        template <int Count>
        cudaError_t spread_parts(const DirSpread& spread, int first, const DirPlanes (&receivers)[Count]) {
            const Grid grid{spread.width, spread.height};
            const Grid small{grid.width / 2, grid.height / 2};
            bool initialize = true;
            int reduced = 0;
            for (const auto& part : spread.parts) {
                if (part.participating && part.reduced) {
                    ++reduced;
                }
            }
            // The three-receiver entry point already excluded banded sweeps.
            const bool together = Count == 3 && reduced == 3 && batch_tails(spread);
            bool reduce = true;
            for (const auto& part : spread.parts) {
                if (!part.participating) {
                    continue;
                }
                FilterPlanes planes{};
                for (int i = 0; i < Count; ++i) {
                    const auto& [raw, work, arrival] = receivers[i];
                    const DirFault fault{spread.fault, 1u << (2 - (first + i))};
                    if (!part.reduced) {
                        planes.receivers[i] = {raw, work, {arrival, part.factor, initialize, fault}};
                        continue;
                    }
                    // Each receiver reduces once to Q0. The ordered returns
                    // occupy Q3, Q2 and finally Q0 (or a suffix of these).
                    if (reduce) {
                        const Output input{work, 1, true, fault};
                        if (const auto status = launch(spread, "reduce", blocks_for(small), reduce_dir, small, raw, input); status != cudaSuccess) {
                            return status;
                        }
#if defined(JUICER_TEST_SEAMS)
                        const dim3 extent(static_cast<unsigned>(small.width), static_cast<unsigned>(small.height));
                        if (const auto status = JuicerTest::after_half_grid_downsample(extent, initialize, spread.stream); status != cudaSuccess) {
                            return status;
                        }
#endif
                    }
                    float* plane = reduced == 1 ? work : work + reduced * small.pixels();
                    planes.receivers[i] = {work, work + small.pixels(), {plane, 1, true, fault}};
                }
                if (together && part.reduced) {
                    // All tail rows finish reading Q0 before the columns run. Columns write Q3 and Q2
                    // in place and send Q1's result to Q0, so parallel tails need no extra scratch.
                    WideBatch<3> tails{};
                    for (int slot = 0; slot < 3; ++slot) {
                        tails.parts[slot] = spread.parts[slot + 1];
                        for (int i = 0; i < Count; ++i) {
                            float* input = receivers[i].work;
                            float* scratch = input + (3 - slot) * small.pixels();
                            float* result = slot == 2 ? input : scratch;
                            tails.planes[slot].receivers[i] = {input, scratch, {result, 1, true, planes.receivers[i].output.fault}};
                        }
                    }
                    if (const auto status = filter_wide(spread, small, tails, Count); status != cudaSuccess) {
                        return status;
                    }
                    for (int i = 0; i < Count; ++i) {
                        Tails<3> returns{};
                        for (int slot = 0; slot < 3; ++slot) {
                            returns.planes[slot] = tails.planes[slot].receivers[i].output.plane;
                            returns.factors[slot] = tails.parts[slot].factor;
                        }
                        if (const auto status = launch(spread, "enlarge", blocks_for(grid), enlarge_dir<3>, grid, returns, receivers[i].arrival, initialize, planes.receivers[i].output.fault); status != cudaSuccess) {
                            return status;
                        }
                    }
                    initialize = false;
                    break;
                }
                if (const auto status = filter_part(spread, part.reduced ? small : grid, planes, Count, part); status != cudaSuccess) {
                    return status;
                }
                if (part.reduced) {
#if defined(JUICER_TEST_SEAMS)
                    reduce = JuicerTest::force_sequential_half_grid();
#else
                    reduce = false;
#endif
                    --reduced;
                    for (int i = 0; i < Count; ++i) {
                        const auto& filtered = planes.receivers[i].output;
                        const Tails<1> tail{{filtered.plane}, {part.factor}};
                        if (const auto status = launch(spread, "enlarge", blocks_for(grid), enlarge_dir<1>, grid, tail, receivers[i].arrival, initialize, filtered.fault); status != cudaSuccess) {
                            return status;
                        }
                    }
                }
                initialize = false;
            }
            if (initialize) {
                return cudaErrorInvalidValue;
            }
#if defined(JUICER_TALL_FRAME_TESTS)
            for (int i = 0; i < Count; ++i) {
                if (const auto status = JuicerTest::compare_dir_arrival(spread, first + i, receivers[i].arrival); status != cudaSuccess) {
                    return status;
                }
            }
#endif
            return cudaSuccess;
        }
    } // namespace

    cudaError_t spread_dir(const DirSpread& spread, int receiver, DirPlanes planes) {
        const DirPlanes single[]{planes};
        return spread_parts(spread, receiver, single);
    }

    cudaError_t spread_dir(const DirSpread& spread, const DirPlanes (&receivers)[3]) {
        // A banded axis needs the frame's single carry buffer for the entire sweep.
        for (const auto& part : spread.parts) {
            if (part.participating && part.filter == DirFilter::Wide && std::max(spread.width, spread.height) / (part.reduced ? 2 : 1) > spread.bandSamples) {
                for (int i = 0; i < 3; ++i) {
                    if (const auto status = spread_dir(spread, i, receivers[i]); status != cudaSuccess) {
                        return status;
                    }
                }
                return cudaSuccess;
            }
        }
        return spread_parts(spread, 0, receivers);
    }
} // namespace JuicerCuda

#if defined(JUICER_TEST_SEAMS)
cudaError_t JuicerTest::reconstruct_half_grid_8x8(const float* reduced, float* accumulator, std::array<float, 3> weights, bool initialize, cudaStream_t stream) {
    const auto& [weight, secondWeight, thirdWeight] = weights;
    const auto apply = [&](const float* plane, JuicerCuda::Output output) {
        JuicerCuda::enlarge_dir<1><<<1, 128, 0, stream>>>(JuicerCuda::Grid{8, 8}, {{plane}, {output.factor}}, output.plane, output.initialize, output.fault);
        return cudaGetLastError();
    };
    auto status = apply(reduced + 32, {accumulator, weight, initialize, {}});
    if (status == cudaSuccess) {
        const auto* second = thirdWeight != 0.F ? reduced + 48 : reduced;
        status = apply(second, {accumulator, secondWeight, false, {}});
    }
    if (status == cudaSuccess && thirdWeight != 0.F) {
        status = apply(reduced, {accumulator, thirdWeight, false, {}});
    }
    return status;
}
#endif
