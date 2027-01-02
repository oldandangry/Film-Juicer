"""Numerical and maintenance checks for the independent DIR reference."""

import json
import math
import runpy
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/generate-dir-reference.py"
dir_ref = SimpleNamespace(**runpy.run_path(str(SCRIPT)))
f32 = dir_ref.f32
GREEN_TO_RED = [[0.0] * 3, [0.25, 0.0, 0.0], [0.0] * 3]
RAMP = [[0.0] * 3, [0.5] * 3, [1.0] * 3]


def words(values):
    return [struct.pack(">f", x).hex() for x in values]


class FilmTests(unittest.TestCase):
    def test_equal_holds_read_finished_film_at_both_gamma_limits(self):
        for positive in (False, True):
            for gamma in (0.05, 4.0):
                film = dir_ref.prepare(
                    [-1, 0, 1], RAMP[::-1] if positive else RAMP, positive, GREEN_TO_RED, gamma=gamma
                )
                for light in (-math.inf, -0.75, -0.0, 0.375, math.inf):
                    graded = film.grade([light] * 3)
                    self.assertEqual(graded, [f32(f32(light) * f32(gamma))] * 3)
                    direct = [dir_ref.read(film.axis, column, graded[0]) for column in film.densities]
                    source = film.source(graded)
                    plan = dir_ref.spread_plan(10, 8, 0.01, 2.0, 42.0, 0.25)
                    spread = [dir_ref.spread([[s] * 10] * 8, plan) for s in source]
                    self.assertEqual(words(film.density(graded)), words(direct))
                    for y in range(8):
                        for x in range(10):
                            arriving = [plane[y][x] for plane in spread]
                            self.assertEqual(words(arriving), words(source))
                            self.assertEqual(words(film.density(graded, arriving)), words(direct))

    def test_dormant_paths_and_active_film_requirements(self):
        for settings in (dict(amount=0), dict(inter=0)):
            film = dir_ref.prepare([0, 1, 1], RAMP, False, GREEN_TO_RED, **settings)
            for receiver in film.receivers:
                self.assertEqual(receiver.scale, film.axis)
                self.assertFalse(any(receiver.hold))
            self.assertEqual(film.density([1] * 3), RAMP[-1])
        for axis in ([0, 1, 1], [-math.inf, 0, 1]):
            with self.assertRaisesRegex(ValueError, "exposures"):
                dir_ref.prepare(axis, RAMP, False, GREEN_TO_RED)
        with self.assertRaisesRegex(ValueError, "maximum"):
            dir_ref.prepare([0, 1], [[0, 0, 0], [1, 1, 0]], True, GREEN_TO_RED)

    def test_asymmetric_strengths_and_polarity(self):
        strengths = [[0.5, 0, 0], [0.25, 0, 0], [0, 1, 0]]
        for positive in (False, True):
            film = dir_ref.prepare(
                [-2, 0.25, 1],
                RAMP[::-1] if positive else RAMP,
                positive,
                strengths,
                same=0.5,
                inter=2,
                knee=(1.0, 1.0, 2.0),
            )
            red, green, blue = film.receivers
            self.assertEqual(red.weights, [f32(1 / 3), f32(2 / 3), 0.0])
            self.assertEqual(green.weights, [0, 0, 1])
            self.assertFalse(any(blue.weights))
            self.assertEqual(blue.scale, film.axis)
            self.assertEqual(film.shares[0][1], 0.5 if positive else f32(2 / 3))
            self.assertEqual(film.shares[2][1], 0.5 if positive else f32(0.6))
            for receiver in film.receivers:
                self.assertEqual(receiver.scale[1], film.axis[1])
                self.assertTrue(all(b > a for a, b in zip(receiver.scale, receiver.scale[1:], strict=False)))
            self.assertNotEqual(film.density([0.25, 1, -2])[0], film.densities[0][1])

    def test_slide_amount_after_receiver_saturation(self):
        # A long interval keeps the slope limit inactive. Doubling amount scales
        # the entire hold, even part way through the receiver's saturation curve.
        tables = [
            dir_ref.prepare([0, 10, 20], RAMP[::-1], True, GREEN_TO_RED, amount=a).receivers[0].hold for a in (0.5, 1.0)
        ]
        self.assertEqual(tables[1], [2 * v for v in tables[0]])
        self.assertGreater(tables[1][dir_ref.CELLS // 2], tables[1][-1] / 2)

    def test_envelope_interior_and_weighted_segment_order(self):
        levels, speeds = dir_ref.envelope([[0, 0.75, 1], [0, 0.25, 1], [0, 0, 1]], [1, 1], [0.5, 0.5, 0], 0)
        self.assertEqual(levels, sorted(levels))
        slopes = [(speeds[i + 1] - speeds[i]) / (levels[i + 1] - x) for i, x in enumerate(levels[:-1])]
        self.assertEqual(slopes, sorted(slopes, reverse=True))
        peak = 0.25 + 0.5 / dir_ref.CELLS
        cells = dir_ref.cell_maxima([0, peak, 1], [0, 2, 0])
        self.assertEqual(len(cells), dir_ref.CELLS)
        self.assertEqual(cells.index(max(cells)), int(0.25 * dir_ref.CELLS))
        self.assertEqual(max(cells), 2)
        slopes, limit = dir_ref.hold_slopes(2, 0, cells)
        self.assertEqual(limit, math.sqrt(2 * max(cells)))
        self.assertEqual(min(slopes), limit / max(cells))

    def test_invalid_arrival_is_local_but_invalid_light_contaminates_mix(self):
        film = dir_ref.prepare([0, 1, 2], RAMP, False, GREEN_TO_RED)
        graded = [1.0] * 3
        for bad in (math.inf, -math.inf, math.nan):
            pixels = film.density(graded, [bad, 0.0, 0.0])
            self.assertTrue(math.isnan(pixels[0]))
            self.assertEqual(pixels[1:], RAMP[1][1:])
        self.assertTrue(all(math.isnan(v) for v in film.density([1.0, math.nan, 1.0])))

    def test_equal_holds_bypass_the_derived_scale(self):
        film = dir_ref.prepare([-2, 0, 1], RAMP, False, GREEN_TO_RED)
        red = film.receivers[0]
        x = f32(0.375)
        share = film.source([x] * 3)[0]
        self.assertNotEqual(red.scale, film.axis)
        self.assertEqual(film.density([x] * 3, [share, 0, 0])[0], dir_ref.read(film.axis, film.densities[0], x))

    def test_hold_subtraction_before_scale_addition(self):
        film = dir_ref.prepare([-1, 0, 1], [[0, 0, 0], [0, 1, 0], [1, 1, 1]], False, GREEN_TO_RED)
        graded = film.grade([2.0**-56, -0.5 + 2.0**-24, 0.0])
        # Red reads a unit ramp. Adding the scale to the grey hold first
        # loses the 2^-56 term and rounds the density down to 3dbffffe.
        self.assertEqual(words(film.density(graded))[0], "3dbfffff")

    def test_overflow_film(self):
        film = dir_ref.prepare(
            [-3e38, 0, 1e-10, 1],
            [[0, 0, 0], [0.5, 0, 0.5], [1, 1, 1], [1.5, 1, 1.5]],
            False,
            [[0, 0, 0], [1, 0, 0], [0, 0, 0]],
        )
        red = film.receivers[0]
        self.assertTrue(math.isinf(f32(red.scale[0])))
        self.assertTrue(all(math.isfinite(x) for x in red.scale))
        self.assertEqual(film.density([0, 1, 0]), [film.densities[j][i] for j, i in enumerate((1, 3, 1))])


class RoundingTests(unittest.TestCase):
    def test_fused_binary32_straddles_a_midpoint(self):
        # The exact product is 1.5 plus one and a half ulps. A negative
        # perturbation survives a single rounding but disappears in binary64.
        a, b, c = 1.5, 1 + 2.0**-23, -(2.0**-60)
        lower = 1.5 + 2.0**-23
        self.assertEqual(dir_ref.fma32(a, b, c), lower)
        self.assertNotEqual(f32(math.fma(a, b, c)), lower)
        subnormal = 2.0**-149
        self.assertEqual(dir_ref.fma32(subnormal, 0.5, subnormal), 2 * subnormal)
        self.assertEqual(words([dir_ref.fma32(-subnormal, 0.5, 0.0)]), words([-0.0]))

    def test_last_interior_duplicate_and_outer_endpoints(self):
        axis = [0, 0, 1, 1, 2, 2]
        samples = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        for position, index in [(-math.inf, 0), (0, 0), (1, 3), (2, 5), (math.inf, 5)]:
            self.assertEqual(dir_ref.read(axis, samples, position), samples[index])
        self.assertTrue(math.isnan(dir_ref.read(axis, samples, math.nan)))
        self.assertEqual(dir_ref.read([1], [0.5], 1), 0.5)

    def test_extreme_gaps_and_rounded_upper_endpoint(self):
        for left, right in ((f32(-3e38), f32(3e38)), (0, 2.0**-148)):
            self.assertEqual(dir_ref.read([left, right], [0.0, 1.0], (left + right) / 2), 0.5)
        samples = [0, 3 * 2.0**-24, 1 + 3 * 2.0**-23]
        near = -(2.0**-26)
        self.assertEqual(dir_ref.read([-2, -1, 0], samples, near), samples[-1])
        self.assertGreater(f32(samples[1] + f32(samples[2] - samples[1])), samples[-1])

    def test_infinite_exposure_is_graded_before_reading(self):
        film = dir_ref.prepare([0, 1, 2], RAMP, False, GREEN_TO_RED, gamma=0.5, amount=0)
        self.assertEqual(film.density(film.grade([math.inf] * 3)), RAMP[-1])
        self.assertNotEqual(film.density(film.grade([film.axis[-1]] * 3)), RAMP[-1])

    def test_knots_and_adjacent_binary32(self):
        axis = [0.5, 1.0, 2.0]
        for x in (1.0 - 2.0**-24, 1.0, 1.0 + 2.0**-23):
            self.assertEqual(dir_ref.read(axis, axis, x), x)
            self.assertEqual(dir_ref.read(axis, axis, x, scale=True), x)


class SpreadTests(unittest.TestCase):
    def test_short_numerator_and_double_sum(self):
        weights = dir_ref.short_weights(2.0)
        self.assertEqual(len(weights), 13)
        self.assertEqual(words(weights[:1]), ["3b115f26"])
        self.assertEqual(weights, weights[::-1])

    def test_forward_storage_and_reverse_state(self):
        line = list(map(f32, [0.3, 0.01, 0.9, 0.125, 0.2, 1.0, 0.51]))
        q = 0.98711 * 3 - 0.96330
        start = dir_ref.wide_start(q, len(line))
        turn = dir_ref.wide_turn(q)
        self.assertEqual(start[0][0].hex(), "0x1.819e36aebceeep-2")
        self.assertEqual(turn[1][1].hex(), "0x1.75ac74b766a95p-3")
        stored, state = dir_ref.wide_forward(line, 3.0, start)
        self.assertEqual(
            words(stored), ["3ebf4a57", "3e9fad09", "3eaba8f3", "3eaffa1f", "3ea915da", "3ec7314d", "3ee6790b"]
        )
        self.assertEqual(state[2].hex(), "0x1.337dc41209516p-3")
        self.assertNotEqual(state[2], stored[-1] - line[0])
        self.assertEqual(
            words(dir_ref.filter_rows([line], 3.0)[0]),
            ["3eb997ac", "3ec0ea69", "3ece205d", "3edd3f0d", "3eee07fd", "3efd67a8", "3f02dc8c"],
        )

    def test_running_blend_on_even_and_odd_planes(self):
        for height, width, expected in (
            (8, 10, ["3ee34108", "3f0348a8", "3ef1ca47", "3f139d1a"]),
            (7, 9, ["3ee1b183", "3efadc26", "3efb9682", "3f0a40c8"]),
        ):
            plane = [[((7 * x * x + 13 * y + 3 * x * y + 5) % 41) / 41 for x in range(width)] for y in range(height)]
            plan = dir_ref.spread_plan(width, height, width / 1000, 2.0, 42.0, 0.25)
            for _ in range(2):
                image = dir_ref.spread(plane, plan)
                self.assertEqual(words([image[0][0], image[2][6], image[4][3], image[-1][-1]]), expected)

    def test_identity_adds_zero_only_with_an_active_core(self):
        strengths = [[4.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
        for zero, sign in ((-0.0, "80000000"), (0.0, "00000000")):
            film = dir_ref.prepare([0, 1, 2], [[zero] * 3, [0.0] * 3, [1.0] * 3], False, strengths)
            source = film.source(film.grade([0.0] * 3))
            self.assertEqual(words(source), [sign] * 3)
            for core, expected in ((0.0, sign), (20.0, "00000000")):
                plan = dir_ref.spread_plan(1, 1, 35.0, core, 200.0, 0.0)
                self.assertEqual(words([dir_ref.spread([[s]], plan)[0][0] for s in source]), [expected] * 3)

    def test_zero_width_zero_core_share_and_tiny_share(self):
        plane = [[0.25, 1.0, 0.0]]
        self.assertEqual(dir_ref.spread(plane, dir_ref.spread_plan(3, 1, 0.003, 0.0, 20.0, 1.0)), plane)
        tails = dir_ref.spread_plan(3, 1, 0.003, 1e-300, 20.0, 1.0)
        self.assertIsNone(tails[0].factor)
        self.assertNotEqual(dir_ref.spread(plane, tails), plane)
        tiny = dir_ref.spread_plan(3, 1, 0.003, 1.0, 20.0, 1e-100)
        self.assertTrue(all(part.share > 0 and part.factor == 0 for part in tiny[1:]))

    def test_uhd_thresholds_and_multiply_before_dividing(self):
        for tail, index, ratio, target in ((17.94680362299816, 2, 1.5236, 3.0), (105.35568077830756, 3, 2.7684, 32.0)):
            part = dir_ref.spread_plan(3840, 2160, 35.0, 27.3437495, tail, 0.25)[index]
            self.assertEqual(part.sigma_px, target)
            self.assertLess(tail / (35000.0 / 3840) * ratio, target)
            self.assertEqual(part.reduced, target == 32.0)
        self.assertLess(dir_ref.spread_plan(3840, 2160, 35.0, 27.3437495)[0].sigma_px, 3.0)

    def test_half_grid_thresholds(self):
        for slot, ratio, limit in ((1, 0.536, 16.0), (2, 1.5236, 32.0), (3, 2.7684, 32.0)):
            tail = limit / ratio
            for side in (6, 7, 8, 9, 10):
                for size in (math.nextafter(tail, 0.0), tail, math.nextafter(tail, math.inf)):
                    plan = dir_ref.spread_plan(10, side, 0.01, 100.0, size, 0.5)
                    self.assertFalse(plan[0].reduced)
                    self.assertEqual(plan[slot].reduced, side in (8, 10) and size * ratio >= limit)

    def test_mirrored_edges_and_one_pixel(self):
        for sigma in (0.0, 0.125, 2.0, math.nextafter(3.0, 0.0), 3.0, math.nextafter(3.0, 4.0), 4.5e38):
            self.assertEqual(dir_ref.filter_rows([[0.75]], sigma), [[0.75]])
        line = [0.125, 0.25, 0.5]
        for sigma in (2.0, 8.0):
            reflected = line[::-1] + line + line[::-1]
            centre = dir_ref.filter_rows([reflected], sigma)[0][3:6]
            self.assertEqual(words(centre), words(dir_ref.filter_rows([line], sigma)[0]))

    def test_reduce_and_enlarge_both_axes(self):
        small = [[0.0, 1.0], [0.5, 0.25]]
        full = [[x for value in row for x in (value, value)] for row in small for _ in range(2)]
        self.assertEqual(dir_ref.reduce_plane(full), small)
        large = dir_ref.enlarge_plane(small)
        self.assertEqual(large[0][1], 0.75 * small[0][0] + 0.25 * small[0][1])
        self.assertEqual(large[1][0], 0.75 * small[0][0] + 0.25 * small[1][0])
        self.assertEqual(large[-1][-1], small[-1][-1])


class RecordTests(unittest.TestCase):
    def test_reader_midpoint_distinguishes_fused_interpolation(self):
        record = dir_ref.load_curves(dir_ref.REFERENCE / "curves.json")[0]
        self.assertEqual((record["stock"], int(record["stops"], 16)), ("fujifilm_c200", 0))
        film = dir_ref.develop_reference(record, amount=0)
        a, b = film.axis[40:42]
        low, high = film.densities[0][40:42]
        x = f32((a + b) / 2)
        t = f32(f32(x - a) / f32(b - a))
        separate = f32(low + f32(t * f32(high - low)))
        fused = dir_ref.read(film.axis, film.densities[0], x)
        self.assertEqual(words([x, separate, fused]), ["bff1b1b4", "3d83f884", "3d83f885"])

    def test_reader_reaches_adjacent_words_and_rounds_nonunit_gamma(self):
        record = dir_ref.load_curves(dir_ref.REFERENCE / "curves.json")[0]
        queries, positions = dir_ref.reader_grid(record)
        axis = dir_ref.develop_reference(record, amount=0).axis
        self.assertEqual(len(queries), 5)
        for query in queries:
            gamma = struct.unpack(">f", bytes.fromhex(query["gamma"]))[0]
            raw = struct.unpack(">1023f", bytes.fromhex(query["raw"]))
            graded = [positions[i] for i in query["indices"]]
            self.assertEqual(words(graded), words(f32(x * gamma) for x in raw))
            if gamma == 1:
                self.assertEqual(words(raw[1:768:3]), record["axis"])
                for knot, below, above in zip(axis, raw[:768:3], raw[2:768:3], strict=True):
                    self.assertLess(below, knot)
                    self.assertGreater(above, knot)
                    for x in (below, above):
                        self.assertEqual(abs(int(words([x])[0], 16) - int(words([knot])[0], 16)), 1)
            if gamma == f32(0.05):
                self.assertNotEqual(words(graded[1:768:3]), record["axis"])

    def test_reader_output_is_reproducible_and_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reader.json"
            command = [sys.executable, "-B", "-S", str(SCRIPT), "--reader-output", str(path)]
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(
                path.read_bytes(), (dir_ref.REFERENCE / "reader.json").read_text(encoding="utf-8").encode()
            )
            path.write_bytes(b"keep")
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(path.read_bytes(), b"keep")

    def test_pixel_inputs_round_to_binary32(self):
        records = dir_ref.load_curves(dir_ref.REFERENCE / "curves.json")
        normal = next(r for r in records if r["stock"] == "fujifilm_c200" and int(r["stops"], 16) == 0)
        film = dir_ref.develop_reference(normal)
        graded = [-1.9] * 3
        self.assertEqual(words(film.source(graded))[0], "3d176d60")
        self.assertEqual(words(film.density(graded))[0], "3d7eec9a")
        self.assertEqual(words(film.density([0.0] * 3, [0.2, 0.3, 0.15]))[1], "3f7f508a")

    def test_portra_hold_is_not_fused(self):
        records = dir_ref.load_curves(dir_ref.REFERENCE / "curves.json")
        normal = next(r for r in records if r["stock"] == "kodak_portra_400" and int(r["stops"], 16) == 0)
        film = dir_ref.develop_reference(normal, gamma=1.5, amount=1.5)
        table = film.receivers[0].hold
        share = 0.00041691691149026155
        held = dir_ref.hold(table, share)
        self.assertEqual(held.hex(), "0x1.5037e282afdd8p-10")
        self.assertNotEqual(held, math.fma(share * 4096 - 1, table[2] - table[1], table[1]))

    def test_stock_decimals_are_not_widened_controls(self):
        records = dir_ref.load_curves(dir_ref.REFERENCE / "curves.json")
        normal = next(r for r in records if r["stock"] == "fujifilm_velvia_100" and int(r["stops"], 16) == 0)
        narrowed = [list(map(f32, row)) for row in normal["strengths"]]
        film = dir_ref.develop_reference(normal)
        rounded = dir_ref.develop_reference({**normal, "strengths": narrowed})
        graded = [film.axis[i] for i in (17, 125, 121)]
        self.assertNotEqual(film.density(graded), rounded.density(graded))

    def test_examples_are_deterministic(self):
        path = dir_ref.REFERENCE / "examples.json"
        expected = path.read_text(encoding="utf-8").encode()
        self.assertEqual(dir_ref.examples(), expected)
        self.assertEqual(dir_ref.examples(), expected)

    def test_activation_inputs_and_exclusive_output(self):
        records = dir_ref.load_curves(dir_ref.REFERENCE / "curves.json")
        inputs = json.loads((dir_ref.REFERENCE / "reversals.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "incomplete reversal"):
            list(dir_ref.reversal_inputs(records, dict(inputs, cases=inputs["cases"][1:])))
        inputs["normalized"][0] = inputs["normalized"][0][8:]
        with self.assertRaisesRegex(ValueError, "fractional development"):
            list(dir_ref.reversal_inputs(records, inputs))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "activation.json"
            command = [sys.executable, "-B", "-S", str(SCRIPT), "--activation-output", str(path)]
            subprocess.run(command, check=True, capture_output=True)
            dir_ref.verify_activation(path.read_bytes(), (dir_ref.REFERENCE / path.name).read_bytes())
            path.write_bytes(b"keep")
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(path.read_bytes(), b"keep")

    def test_only_independent_scales_have_an_allowance(self):
        def case(scale, hold):
            entry = {"scale": [struct.pack(">d", scale).hex()], "hold": [struct.pack(">d", hold).hex()]}
            return json.dumps({"stock": [entry], "reversals": [], "custom": []})

        one = case(1.0, 1.0)
        dir_ref.verify_activation(case(math.nextafter(1.0, 2.0), 1.0), one)
        with self.assertRaisesRegex(ValueError, "scale differs"):
            dir_ref.verify_activation(case(1.0 + 2e-14, 1.0), one)
        with self.assertRaisesRegex(ValueError, "tables"):
            dir_ref.verify_activation(case(1.0, math.nextafter(1.0, 2.0)), one)

    def test_wrong_word_missing_and_duplicate_case(self):
        records = dir_ref.load_curves(dir_ref.REFERENCE / "curves.json")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "curves.json"
            changed = records[0]["normalized"].copy()
            changed[-1] = f"{int(changed[-1], 16) ^ 1:08x}"
            for broken in (
                records[1:],
                [records[0], *records[:-1]],
                [{**records[0], "normalized": changed}, *records[1:]],
            ):
                path.write_text(json.dumps(broken), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "unexpected finished film inputs"):
                    dir_ref.load_curves(path)

    def test_output_is_exclusive_without_site_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "proposed.json"
            cmd = [sys.executable, "-B", "-S", str(SCRIPT), "--output", str(output)]
            subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(output.read_bytes(), dir_ref.examples())
            output.write_bytes(b"keep existing record")
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual(output.read_bytes(), b"keep existing record")
