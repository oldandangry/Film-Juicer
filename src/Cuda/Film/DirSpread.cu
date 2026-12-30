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

        struct Output {
            float* plane;
            float factor;
            bool initialize;
            DirFault fault;

            __device__ void store(std::size_t index, float sample) const {
                fault.check(isfinite(sample));
                if (!initialize) {
                    const float previous = plane[index];
                    sample = __fadd_rn(previous, __fmul_rn(factor, __fsub_rn(sample, previous)));
                    fault.check(isfinite(sample));
                }
                plane[index] = sample;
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

        __global__ void enlarge_dir(Grid grid, const float* source, Output output) {
            const Grid small{grid.width / 2, grid.height / 2};
            for (auto i = pixel(); i < grid.pixels(); i += stride()) {
                const int x = static_cast<int>(i % grid.width);
                const int y = grid.height - 1 - static_cast<int>(i / grid.width);
                const int otherX = mirror(x / 2, x % 2 ? 1 : -1, small.width);
                const int otherY = mirror(y / 2, y % 2 ? 1 : -1, small.height);
                const float row = quarter(source[small.index(x / 2, y / 2)], source[small.index(otherX, y / 2)]);
                const float next = quarter(source[small.index(x / 2, otherY)], source[small.index(otherX, otherY)]);
                output.store(i, quarter(row, next));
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

        template <bool Columns, Sweep Pass>
        __global__ void wide_pass(Grid grid, const float* source, float* work, DirPart part, Output output, Band band) {
            const int length = Columns ? grid.height : grid.width;
            const int count = Columns ? grid.width : grid.height;
            if (pixel() >= static_cast<std::size_t>(count)) {
                return;
            }
            const int line = static_cast<int>(pixel());
            const auto index = [&](int pos) {
                return Columns ? grid.index(line, pos) : grid.index(pos, line);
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
                for (int k = band.begin; k < band.end; ++k) {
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

        template <typename Kernel, typename... Args>
        cudaError_t launch(const DirSpread& spread, const char* stage, int blocks, Kernel kernel, const Args&... args) {
#ifdef JUICER_DIR_SPREAD_TESTS
            if (const auto status = JuicerTest::before_dir_pass(stage, spread.stream); status != cudaSuccess) {
                return status;
            }
#else
            (void)stage;
#endif
            kernel<<<blocks, 128, 0, spread.stream>>>(args...);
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
        cudaError_t sweep_bands(const DirSpread& spread, Grid grid, const float* source, float* work, const DirPart& part, Output output) {
            const int length = Columns ? grid.height : grid.width;
            const int blocks = 1 + ((Columns ? grid.width : grid.height) - 1) / 128;
            if (length <= spread.bandSamples) {
                return launch(spread, Columns ? "columns" : "rows", blocks, wide_pass<Columns, Sweep::Whole>, grid, source, work, part, output, Band{0, length, nullptr});
            }
            if (!spread.carry || spread.bandSamples <= 0) {
                return cudaErrorInvalidValue;
            }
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
                    if (const auto status = launch(spread, stage, blocks, kernel, grid, source, work, part, output, band); status != cudaSuccess) {
                        return status;
                    }
                }
            }
            return cudaSuccess;
        }

        template <bool Columns>
        cudaError_t sweep(const DirSpread& spread, Grid grid, const float* source, float* work, const DirPart& part, Output output) {
#if defined(JUICER_TALL_FRAME_TESTS)
            const bool check = output.initialize && spread.bandSamples == kDirBandSamples;
            if (check) {
                if (const auto status = JuicerTest::capture_dir_lines(grid.width, grid.height, source, spread.stream); status != cudaSuccess) {
                    return status;
                }
            }
#endif
            const auto status = sweep_bands<Columns>(spread, grid, source, work, part, output);
#if defined(JUICER_TALL_FRAME_TESTS)
            if (check && status == cudaSuccess) {
                return JuicerTest::compare_dir_lines(Columns, grid.width, grid.height, part, output.plane, spread.stream);
            }
#endif
            return status;
        }

        cudaError_t filter_part(const DirSpread& spread, Grid grid, const float* raw, float* work, const DirPart& part, Output output) {
            const Output rows{work, 1, true, output.fault};
            switch (part.filter) {
                case DirFilter::Identity:
                    return launch(spread, "identity", blocks_for(grid), identity_part, grid, raw, output);
                case DirFilter::Short:
                    if (const auto status = launch(spread, "short rows", blocks_for(grid), short_pass<false>, grid, raw, part, rows); status != cudaSuccess) {
                        return status;
                    }
                    return launch(spread, "short columns", blocks_for(grid), short_pass<true>, grid, work, part, output);
                case DirFilter::Wide:
                    if (const auto status = sweep<false>(spread, grid, raw, work, part, rows); status != cudaSuccess) {
                        return status;
                    }
                    return sweep<true>(spread, grid, work, work, part, output);
            }
            return cudaErrorInvalidValue;
        }
    } // namespace

    cudaError_t spread_dir(const DirSpread& spread, int receiver, DirPlanes planes) {
        const auto [raw, work, arrival] = planes;
        const Grid grid{spread.width, spread.height};
        const DirFault fault{spread.fault, 1u << (2 - receiver)};
        bool initialize = true;
        int reduced = 0;
        for (const auto& part : spread.parts) {
            if (part.participating && part.reduced) {
                ++reduced;
            }
        }
        bool reduce = true;
        for (const auto& part : spread.parts) {
            if (!part.participating) {
                continue;
            }
            const Output output{arrival, part.factor, initialize, fault};
            if (part.reduced) {
                const Grid small{grid.width / 2, grid.height / 2};
                const auto quarterSize = small.pixels();
                // Q0 holds the source, Q1 the two sweeps. Q3 and Q2 hold
                // earlier parts. The last may replace Q0 after reading its rows.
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
                    reduce = JuicerTest::force_sequential_half_grid();
#else
                    reduce = false;
#endif
                }
                float* plane = reduced == 1 ? work : work + reduced * quarterSize;
                --reduced;
                if (const auto status = filter_part(spread, small, work, work + quarterSize, part, {plane, 1, true, fault}); status != cudaSuccess) {
                    return status;
                }
                if (const auto status = launch(spread, "enlarge", blocks_for(grid), enlarge_dir, grid, plane, output); status != cudaSuccess) {
                    return status;
                }
            } else if (const auto status = filter_part(spread, grid, raw, work, part, output); status != cudaSuccess) {
                return status;
            }
            initialize = false;
        }
        if (initialize) {
            return cudaErrorInvalidValue;
        }
#if defined(JUICER_TALL_FRAME_TESTS)
        return JuicerTest::compare_dir_arrival(spread, receiver, arrival);
#else
        return cudaSuccess;
#endif
    }
} // namespace JuicerCuda

#if defined(JUICER_TEST_SEAMS)
cudaError_t JuicerTest::reconstruct_half_grid_8x8(const float* reduced, float* accumulator, std::array<float, 3> weights, bool initialize, cudaStream_t stream) {
    const auto& [weight, secondWeight, thirdWeight] = weights;
    const auto apply = [&](const float* plane, JuicerCuda::Output output) {
        JuicerCuda::enlarge_dir<<<1, 128, 0, stream>>>(JuicerCuda::Grid{8, 8}, plane, output);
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
