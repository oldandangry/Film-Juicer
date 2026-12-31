#!/usr/bin/env python3
"""Independent DIR calculation for finished film curves. Python 3.13, standard library only."""

import argparse
import hashlib
import json
import math
import struct
from bisect import bisect_right
from dataclasses import dataclass
from decimal import Decimal, localcontext
from itertools import batched, pairwise
from pathlib import Path

CELLS = 4096
RGB = range(3)
FLOAT = struct.Struct(">f")


def f32(value):
    try:
        return FLOAT.unpack(FLOAT.pack(value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def fma32(a, b, c):
    """Round the exact product plus addend of three binary32 operands once."""
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)) or not a or not b:
        return a * b + c  # includes signed zero
    # In units of 2^-298 the entire operation is integral, even for subnormals.
    total = int(math.ldexp(a, 149)) * int(math.ldexp(b, 149)) + int(math.ldexp(c, 298))
    magnitude = abs(total)
    shift = max(149, magnitude.bit_length() - 24)
    significand, remainder = divmod(magnitude, 1 << shift)
    halfway = 1 << (shift - 1)
    if remainder > halfway or (remainder == halfway and significand & 1):
        significand += 1
    rounded = math.ldexp(significand, shift - 298)
    if rounded >= 2.0**128:
        rounded = math.inf
    return -rounded if total < 0 else rounded


def read(axis, samples, position, *, scale=False):
    """Interpolate using a binary32 fraction even on the binary64 scale."""
    # A pixel coordinate may be a stored scalar or a derived binary64 position.
    position = float(position)
    if math.isnan(position):
        return math.nan
    if position <= float(axis[0]):
        return float(samples[0])
    if position >= float(axis[-1]):
        return float(samples[-1])
    right = bisect_right(axis, position, key=float)
    left = right - 1
    start = float(axis[left])
    distance = position - start
    span = float(axis[right]) - start
    gap = f32(span)
    if 2.0**-126 <= gap < math.inf:
        fraction = f32(f32(distance) / gap)
    else:
        fraction = 0.0 if math.isinf(span) else f32(distance / span)
    high = float(samples[right])
    if fraction == 1.0:
        return high
    low = float(samples[left])
    delta = high - low
    if scale:
        return math.fma(fraction, delta, low)
    return fma32(fraction, f32(delta), low)


def hold(table, share):
    # Preparation supplies binary64 shares. Only pixel inputs round to binary32.
    share = float(share)
    if not math.isfinite(share):
        return math.nan
    offset = max(0.0, min(1.0, share)) * CELLS
    index = min(int(offset), CELLS - 1)
    # Subtract, multiply, add separately. The last cell includes its right endpoint.
    low = float(table[index])
    return low + (offset - index) * (float(table[index + 1]) - low)


def outline(shares, gaps, allowance):
    """Upper concave hull of one donor's possible (share, rise) pairs."""
    heights = {0.0: 0.0, 1.0: 0.0}
    for (first, last), gap in zip(pairwise(shares), gaps, strict=True):
        rise = (last - first) / gap * allowance
        for level in (first, last):
            heights[level] = max(heights.get(level, 0.0), rise)
    hull = []
    for level, rise in sorted(heights.items()):
        while len(hull) >= 2:
            x, y = hull[-2]
            mid_x, mid_y = hull[-1]
            if (mid_y - y) * (level - x) > (rise - y) * (mid_x - x):
                break
            hull.pop()
        hull.append((level, rise))
    return hull


def envelope(shares, gaps, weights, receiver):
    # Allocate each increment of mixed share to the steepest remaining segment.
    initial = 0.0
    segments = []
    for donor, weight in enumerate(weights):
        if weight:
            hull = outline(shares[donor], gaps, 1 if donor == receiver else 2)
            initial += weight * hull[0][1]
            for (x, y), (end, height) in pairwise(hull):
                segments.append(((height - y) / (end - x), weight * (end - x)))
    levels, speeds = [0.0], [initial]
    change = 0.0
    for slope, width in sorted(segments, reverse=True):
        change += slope * width
        levels.append(levels[-1] + width)
        speeds.append(initial + change)
    return levels, speeds


def cell_maxima(levels, speeds):
    """Sample both edges and retain every vertex inside the cell."""
    peaks = [0.0] * CELLS
    for level, speed in zip(levels, speeds, strict=True):
        cell = min(int(level * CELLS), CELLS - 1)
        peaks[cell] = max(peaks[cell], speed)
    left = 0
    previous = speeds[0]
    for cell in range(CELLS):
        edge = (cell + 1) / CELLS
        while left + 1 < len(levels) and levels[left + 1] <= edge:
            left += 1
        height = speeds[left]
        if edge > levels[left] and left + 1 < len(levels):
            slope = (speeds[left + 1] - height) / (levels[left + 1] - levels[left])
            height += slope * (edge - levels[left])
        peaks[cell] = max(peaks[cell], previous, height)
        previous = height
    return peaks


def hold_slopes(strength, saturation, fastest):
    edges = [1.0 + saturation * (i / CELLS) for i in range(CELLS + 1)]
    slopes = [strength / (a * b) for a, b in pairwise(edges)]
    limit = max(s * f for s, f in zip(slopes, fastest, strict=True))
    if limit > 1.0:
        limit = math.sqrt(limit)
        for i, speed in enumerate(fastest):
            if speed > 0:
                slopes[i] = min(slopes[i], limit / speed)
    return slopes, limit


def scale_axis(axis, gaps, grey, table, slopes, limit):
    cells = [min(CELLS - 1, max(0, int(v * CELLS))) for v in grey]
    steps = []
    for i, gap in enumerate(gaps):
        start, end = grey[i : i + 2]
        load = (hold(table, end) - hold(table, start)) / gap
        plain = 1.0 - load / 2 if abs(load) < 1e-6 else load / math.expm1(min(load, 700.0))
        left, right = sorted(cells[i : i + 2])
        touched = slopes[left : right + 1]
        rate = (end - start) / gap
        lowest = rate * (min(touched) if rate >= 0 else max(touched))
        steps.append(gap * max(plain, limit / 9, limit - lowest))
    anchor = min(range(len(axis)), key=lambda index: abs(axis[index]))
    scale = list(axis)
    for direction in (-1, 1):
        distance = 0.0
        for index in range(anchor + direction, len(axis) if direction > 0 else -1, direction):
            distance += steps[index if direction < 0 else index - 1]
            scale[index] = axis[anchor] + direction * distance
    return scale


@dataclass
class Receiver:
    weights: list[float]
    hold: list[float]
    scale: list[float]


@dataclass
class Film:
    axis: list[float]
    densities: list
    shares: list
    receivers: list[Receiver]
    gamma: float

    def grade(self, exposure):
        return [f32(f32(light) * self.gamma) for light in exposure]

    def source(self, graded):
        donors = [read(self.axis, column, f32(x)) for column, x in zip(self.shares, graded, strict=True)]
        return [mix(donors, receiver.weights) for receiver in self.receivers]

    def density(self, graded, arriving=None):
        if arriving is None:
            arriving = self.source(graded)
        output = []
        for j, receiver in enumerate(self.receivers):
            x = f32(graded[j])
            grey = mix([read(self.axis, column, x) for column in self.shares], receiver.weights)
            difference = hold(receiver.hold, grey) - hold(receiver.hold, f32(arriving[j]))
            if difference == 0:
                output.append(read(self.axis, self.densities[j], x))
            else:
                position = read(self.axis, receiver.scale, x, scale=True) + difference
                output.append(read(receiver.scale, self.densities[j], position))
        return output


def mix(donors, weights):
    red, green, blue = (f32(n * w) for n, w in zip(donors, weights, strict=True))
    return f32(f32(red + green) + blue)


def prepare(axis, normalized, positive, strengths, *, gamma=1.0, amount=1.0, knee=(1.0, 1.0, 1.0), same=1.0, inter=1.0):
    """Exposure-major CMY maps to the R, G, B donors. Strength rows send, columns receive."""
    axis = list(map(f32, axis))
    densities = [list(map(f32, column)) for column in zip(*normalized, strict=True)]
    if not axis or len(densities) != 3 or len(axis) != len(normalized):
        raise ValueError("expected an exposure and three densities per sample")
    gaps = [b - a for a, b in pairwise(axis)]
    unit = [[strengths[i][j] * (same if i == j else inter) for j in RGB] for i in RGB]
    active = amount > 0 and any(any(row) for row in unit)
    if active and any(not math.isfinite(gap) or gap <= 0 for gap in gaps):
        raise ValueError("active DIR needs finite increasing exposures")

    peaks, shares = [], []
    for i, column in enumerate(densities):
        maximum = max(column)
        if active and not (0 < maximum < math.inf):
            raise ValueError("active DIR needs a positive density maximum in each layer")
        if maximum <= 0:
            peaks.append(0.0)
            shares.append([0.0] * len(axis))
        elif positive:
            peaks.append(maximum)
            shares.append([f32((maximum - density) / maximum) for density in column])
        else:
            rho = 1.0 / knee[i]
            peaks.append(maximum * (1.0 + rho / 2) / (1.0 + rho))
            levels = (density / maximum for density in column)
            shares.append([f32((1.0 + rho) * s / (1.0 + rho * s)) for s in levels])

    receivers = []
    for j in RGB:
        contributions = [peaks[i] * unit[i][j] for i in RGB]
        total = contributions[0] + contributions[1] + contributions[2]
        weights = [f32(value / total) if total else 0.0 for value in contributions]
        saturation = 1.0 / knee[j] if positive else 0.0
        strength = gamma * amount * total * (1.0 + saturation / 2)
        table = [0.0]
        if strength:
            fastest = cell_maxima(*envelope(shares, gaps, weights, j))
            slopes, limit = hold_slopes(strength, saturation, fastest)
            cumulative = 0.0
            for slope in slopes:
                cumulative += slope
                table.append(cumulative / CELLS)
            red, green, blue = weights
            grey = [r * red + g * green + b * blue for r, g, b in zip(*shares, strict=True)]
            scale = scale_axis(axis, gaps, grey, table, slopes, limit)
        else:
            table = [0.0] * (CELLS + 1)
            scale = axis
        receivers.append(Receiver(weights, table, scale))
    return Film(axis, densities, shares, receivers, f32(gamma))


@dataclass(frozen=True)
class SpreadPart:
    sigma_px: float  # Full grid, even for a reduced tail.
    share: float
    reduced: bool
    factor: float | None


def spread_plan(width, height, film_mm, core_um=20.0, tail_um=200.0, weight=0.03):
    if core_um <= 0:
        return []
    pixel_um = film_mm * 1000 / max(width, height)
    can_reduce = min(width, height) >= 8 and width % 2 == height % 2 == 0
    heights = 0.1633, 0.6496, 0.1870
    height_sum = heights[0] + heights[1] + heights[2]
    sizes = [(core_um / pixel_um, 1 - weight, False)]
    for ratio, amplitude, limit in zip((0.5360, 1.5236, 2.7684), heights, (16, 32, 32), strict=True):
        sigma = tail_um * ratio / pixel_um
        sizes.append((sigma, weight * amplitude / height_sum, can_reduce and sigma >= limit))
    parts = []
    total = 0.0
    for sigma, share, reduced in sizes:
        factor = None
        if share > 0:
            total += share
            factor = f32(share / total)
        parts.append(SpreadPart(sigma, share, reduced, factor))
    return parts


def short_weights(sigma):
    reach = math.floor(3 * sigma + 0.5)
    if not reach:
        return [1.0]
    weights = []
    total = 0.0
    for offset in range(-reach, reach + 1):
        weight = math.exp(-(offset * offset) / (sigma * sigma * 2))
        total += weight
        weights.append(f32(weight))
    reciprocal = 1 / total
    return [f32(w * reciprocal) for w in weights]


def short_line(line, weights):
    count = len(line)
    out = []
    for index, centre in enumerate(line):
        delta = 0.0
        for offset, weight in enumerate(weights, -(len(weights) // 2)):
            # Each edge pixel appears twice in the repeating mirror.
            phase = (index + offset) % (2 * count)
            delta += weight * (line[min(phase, 2 * count - 1 - phase)] - centre)
        out.append(f32(centre + delta))
    return out


# The wide filter has one real pole and a complex conjugate pair. The two
# complex terms have equal real parts, so only one has to be evaluated.
DECAY, FREQUENCY = 1.2, 1.42
OSCILLATOR = complex(DECAY, FREQUENCY)
RATIO = DECAY / FREQUENCY
REAL_SHARE = 1 + RATIO * RATIO
PAIR_SHARE = complex(-0.5 * RATIO * RATIO, 0.5 * RATIO)


def complex_ratio(numerator, denominator):
    # Complex division in Python rearranges the terms. Round each component
    # against the same squared magnitude instead.
    product = numerator * denominator.conjugate()
    norm = denominator.real * denominator.real + denominator.imag * denominator.imag
    return complex(product.real / norm, product.imag / norm)


def mirror_weights(step, count):
    # Compose two lengths by multiplying their remaining fractions. Tracking
    # the fraction spent preserves tiny steps even when 1 - step rounds to 1.
    spent = 0j
    block = step
    length = 2 * count
    while length:
        if length & 1:
            spent += block - spent * block
        block += block - block * block
        length >>= 1
    # Sum all periods, then fold the second half of a period onto the first.
    weight = complex_ratio(step, spent)
    period = []
    for _ in range(2 * count):
        period.append(weight)
        weight -= step * weight
    return [period[i] + period[-1 - i] for i in range(count)]


def wide_state(real, pair, q):
    average = real / REAL_SHARE
    speed = -(DECAY * real + 2 * (OSCILLATOR * pair).real) / q
    return average, speed, real + 2 * pair.real


def wide_start(q, count):
    real = mirror_weights(complex(DECAY / (DECAY + q)), count)
    pair = mirror_weights(complex_ratio(OSCILLATOR, OSCILLATOR + q), count)
    return [wide_state(r.real * REAL_SHARE, PAIR_SHARE * z, q) for r, z in zip(real, pair, strict=True)]


def wide_turn(q):
    # Express each unit state as weighted pole responses. At the mirror,
    # each returning pole receives contributions from all three forward poles.
    poles = DECAY, OSCILLATOR, OSCILLATOR.conjugate()
    shares = REAL_SHARE, PAIR_SHARE, PAIR_SHARE.conjugate()
    columns = []
    for average, speed, place in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        real = REAL_SHARE * average
        pair = complex((place - real) / 2, (DECAY * place + q * speed) / (2 * FREQUENCY))
        responses = real, pair, pair.conjugate()
        back = []
        for i in (0, 1):
            pole = poles[i]
            response = 0j
            for other, share, signal in zip(poles, shares, responses, strict=True):
                incoming = pole * shares[i] * signal
                reflected = other * (pole + q) * (share * responses[i])
                response += complex_ratio(q * incoming + reflected, pole * other + q * (pole + other))
            back.append(response)
        columns.append(wide_state(back[0].real, back[1], q))
    return list(zip(*columns, strict=True))


def wide_pass(samples, q, state):
    size = DECAY * DECAY + FREQUENCY * FREQUENCY
    divisor = (DECAY + q) * (DECAY + q) + FREQUENCY * FREQUENCY
    slow = DECAY / (DECAY + q)
    pull, drag = size / divisor, (size + 2 * DECAY * q) / divisor
    average, speed, place = state
    stored = []
    for sample in samples:
        average = math.fma(slow, sample - average, average)
        speed = math.fma(pull, average - place, math.fma(-drag, speed, speed))
        place += speed
        stored.append(f32(place))
    return stored, (average, speed, place)


def wide_forward(line, sigma, start=None):
    q = 0.98711 * sigma - 0.96330
    if start is None:
        start = wide_start(q, len(line))
    first = line[0]
    state = [0.0, 0.0, 0.0]
    for sample, row in zip(line, start, strict=True):
        for i, weight in enumerate(row):
            state[i] = math.fma(weight, sample - first, state[i])
    stored, (average, speed, place) = wide_pass(line, q, (first + state[0], state[1], first + state[2]))
    return stored, (average - first, speed, place - first)


def filter_rows(plane, sigma):
    if sigma < 3:
        weights = short_weights(sigma)
        return [short_line(line, weights) for line in plane]
    q = 0.98711 * sigma - 0.96330
    start, turn = wide_start(q, len(plane[0])), wide_turn(q)
    out = []
    for line in plane:
        # Turn the unrounded state but read the rounded forward samples.
        stored, (average, speed, place) = wide_forward(line, sigma, start)
        a, b, c = (average * x + speed * y + place * z for x, y, z in turn)
        back, _ = wide_pass(reversed(stored), q, (line[0] + a, b, line[0] + c))
        out.append(back[::-1])
    return out


def reduce_plane(plane):
    out = []
    for y in range(0, len(plane), 2):
        top, bottom = plane[y], plane[y + 1]
        row = []
        for x in range(0, len(top), 2):
            first = top[x]
            delta = f32(f32(top[x + 1] - first) + f32(bottom[x] - first))
            delta = f32(delta + f32(bottom[x + 1] - first))
            row.append(f32(first + f32(0.25 * delta)))
        out.append(row)
    return out


def transpose(plane):
    return [list(row) for row in zip(*plane, strict=True)]


def blend(first, second, factor):
    return f32(first + f32(factor * f32(second - first)))


def enlarge_plane(plane):
    for _ in range(2):
        rows = []
        for line in plane:
            row = []
            for i, sample in enumerate(line):
                row.append(blend(sample, line[max(i - 1, 0)], 0.25))
                row.append(blend(sample, line[min(i + 1, len(line) - 1)], 0.25))
            rows.append(row)
        plane = transpose(rows)
    return plane


def spread(plane, parts):
    source = [[f32(sample) for sample in row] for row in plane]
    out = None
    for part in parts:
        if part.factor is None:
            continue
        grid = reduce_plane(source) if part.reduced else source
        sigma = part.sigma_px / 2 if part.reduced else part.sigma_px
        rows = filter_rows(grid, sigma)
        filtered = transpose(filter_rows(transpose(rows), sigma))
        if part.reduced:
            filtered = enlarge_plane(filtered)
        if out is None:
            out = filtered
        else:
            for row, samples in zip(out, filtered, strict=True):
                for i, sample in enumerate(samples):
                    row[i] = blend(row[i], sample, part.factor)
    return source if out is None else out


REFERENCE = Path(__file__).resolve().parents[1] / "tests/dir/reference"


def load_curves(path):
    records = json.loads(path.read_bytes())
    # Canonicalize JSON whitespace and key order, preserving case order and word spellings.
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    if digest != (REFERENCE / "curves.sha256").read_text(encoding="ascii").strip():
        raise ValueError(f"{path}: unexpected finished film inputs (SHA-256 {digest})")
    return records


def develop_reference(record, **controls):
    def decode(words):
        return [FLOAT.unpack(bytes.fromhex(word))[0] for word in words]

    axis = decode(record["axis"])
    samples = list(batched(decode(record["normalized"]), 3, strict=True))
    return prepare(axis, samples, record["positive"], record["strengths"], **controls)


def adjacent(x, direction):
    """Next binary32 value on either side of a finite knot."""
    if x == 0:
        return direction * 2.0**-149
    bits = int.from_bytes(FLOAT.pack(x), "big")
    bits += direction if x > 0 else -direction
    return FLOAT.unpack(bits.to_bytes(4, "big"))[0]


def reader_grid(record):
    axis = develop_reference(record, amount=0).axis
    targets = [x for knot in axis for x in (adjacent(knot, -1), knot, adjacent(knot, 1))]
    targets.extend(f32((a + b) / 2) for a, b in pairwise(axis))
    # A target is not always reachable. Index the actual rounded product.
    positions = {}
    queries = []
    for gamma in (0.05, 0.5, 1.0, 1.375, 4.0):
        film = develop_reference(record, amount=0, gamma=gamma)
        raw = [f32(x / film.gamma) for x in targets]
        indices = [positions.setdefault(x, len(positions)) for x in film.grade(raw)]
        queries.append(
            {"gamma": FLOAT.pack(film.gamma).hex(), "raw": b"".join(map(FLOAT.pack, raw)).hex(), "indices": indices}
        )
    return queries, list(positions)


def reader_records(records):
    grids = {}
    curves = []
    for record in records:
        axis = tuple(record["axis"])
        if axis not in grids:
            queries, positions = reader_grid(record)
            grids[axis] = (len(grids), queries, positions)
        index, _, positions = grids[axis]
        film = develop_reference(record, amount=0)
        densities = (read(film.axis, column, x) for x in positions for column in film.densities)
        curves.append(
            {
                "stock": record["stock"],
                "stops": record["stops"],
                "grid": index,
                "cmy": b"".join(map(FLOAT.pack, densities)).hex(),
            }
        )
    shared = [
        {"axis": "".join(axis), "graded": b"".join(map(FLOAT.pack, positions)).hex(), "queries": queries}
        for axis, (_, queries, positions) in grids.items()
    ]
    return (json.dumps({"grids": shared, "curves": curves}, indent=2) + "\n").encode()


def examples():
    # Green sends to red only. With unit maxima, both films have H(1) close
    # to 3/16 but the slide saturates at the receiver instead of the donor.
    strengths = [[0.0] * 3, [0.25, 0.0, 0.0], [0.0] * 3]
    results = {}
    for positive in (False, True):
        samples = [[0.0] * 3, [1.0] * 3]
        film = prepare([0.0, 1.0], samples[::-1] if positive else samples, positive, strengths)
        table = film.receivers[0].hold
        cases = []
        for exposure in ([0.5] * 3, [0.5, 1.0, 0.0]):
            graded = film.grade(exposure)
            cases.append(
                {
                    "log_exposure": exposure,
                    "source": [FLOAT.pack(v).hex() for v in film.source(graded)],
                    "density": [FLOAT.pack(v).hex() for v in film.density(graded)],
                }
            )
        results["positive" if positive else "negative"] = {
            "red_hold_half": struct.pack(">d", hold(table, 0.5)).hex(),
            "red_hold_full": struct.pack(">d", hold(table, 1.0)).hex(),
            "pixels": cases,
        }
    return (json.dumps(results, indent=2) + "\n").encode()


def packed(values, code="f"):
    return struct.pack(f">{len(values)}{code}", *values).hex()


def digest(values, code):
    # FNV-1a on little-endian words, independently of the Rust hash module.
    result = 0xCBF29CE484222325
    for byte in struct.pack(f"<{len(values)}{code}", *values):
        result = ((result ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{result:016x}"


def pixel_words(film, raw):
    graded = film.grade(raw)
    return dict(raw=packed(raw), source=packed(film.source(graded)), density=packed(film.density(graded)))


def table_words(film, complete, probes):
    weights = [w for row in zip(*(receiver.weights for receiver in film.receivers), strict=True) for w in row]
    sample = dict(
        weights=packed(weights),
        shares=[packed(column) for column in film.shares],
        scale=[packed(receiver.scale, "d") for receiver in film.receivers],
        hold_digest=[digest(receiver.hold, "d") for receiver in film.receivers],
        pixels=[pixel_words(film, raw) for raw in probes],
    )
    if complete:
        sample["hold"] = [packed(receiver.hold, "d") for receiver in film.receivers]
    return sample


def reversal_inputs(records, inputs):
    normal = {v["stock"]: v for v in records if int(v["stops"], 16) == 0}
    if len(inputs["cases"]) != 21 or len(inputs["normalized"]) != 15:
        raise ValueError("incomplete reversal inputs")
    for case in inputs["cases"]:
        base = normal[case["stock"]]
        words = inputs["normalized"][case["curve"]]
        if len(words) != 8 * len(base["normalized"]):
            raise ValueError("incomplete fractional development")
        curve = dict(base, normalized=[words[i : i + 8] for i in range(0, len(words), 8)])
        amount = FLOAT.unpack(bytes.fromhex(case["amount"]))[0]
        multiplier = case["multiplier"]
        film = develop_reference(curve, amount=amount, same=multiplier, inter=multiplier)
        channel, knot = case["channel"], case["knot"]
        a, b = film.axis[knot : knot + 2]
        positions = [adjacent(a, -1), a, adjacent(a, 1)]
        positions.extend(f32(a + (b - a) * i / 16) for i in range(1, 16))
        positions.extend([adjacent(b, -1), b, adjacent(b, 1)])
        probes = []
        for x in positions:
            probes.append([x] * 3)
            coloured = [film.axis[i] for i in (97, 52, 136)]
            coloured[channel] = x
            probes.append(coloured)
        yield table_words(film, True, probes)


def custom_inputs():
    maximum = float.fromhex("0x1.fffffep127")
    green = [[0.0] * 3, [0.25, 0.0, 0.0], [0.0] * 3]
    strengths = [[4.0, 0.25, 0.0], [0.125, 3.0, 0.0], [0.5, 1.0, 0.0]]
    samples = [[0, 0, 0], [0.7, 0.1, 0.4], [0.65, 0, 0.5], [1, 1, 1]]
    for slide, gamma in ((True, 4.0), (False, 0.05)):
        yield (
            [-2.0, -0.75, 0.0, 1.5],
            samples[::-1] if slide else samples,
            slide,
            strengths,
            gamma,
            2.0,
            [0.1, maximum, 2.0],
        )
    yield [-1, 0, 1], [[0, 0, 0], [0, 1, 0], [1, 1, 1]], False, green, 1.0, 1.0, [1.0] * 3
    yield (
        [-3e38, 0, 1e-10, 1],
        [[0, 0, 0], [0.5, 0, 0.5], [1, 1, 1], [1.5, 1, 1.5]],
        False,
        [[0, 0, 0], [1, 0, 0], [0, 0, 0]],
        1.0,
        1.0,
        [1.0] * 3,
    )

    # Appendix D. A donor doubles back, so two red places coincide.
    line = [0, 0.5, 1, 1.5, 2]
    yield (
        [-1, 0, 1e-20, 2e-20, 1],
        list(zip(line, [0, 1, 0, 0, 1], line, strict=True)),
        False,
        [[0, 0, 0], [1, 0, 0], [0, 0, 0]],
        1.0,
        1.0,
        [1.0] * 3,
    )


def filter_words(part, width, height):
    sigma = part.sigma_px / 2 if part.reduced else part.sigma_px
    result = dict(
        sigma=packed([sigma], "d"),
        share=packed([part.share], "d"),
        reduced=part.reduced,
        factor=packed([part.factor or 0.0]),
    )
    if part.factor is None:
        return result
    if sigma < 3.0:
        result["short"] = packed(short_weights(sigma))
    else:
        q = 0.98711 * sigma - 0.96330
        size = DECAY * DECAY + FREQUENCY * FREQUENCY
        divisor = (DECAY + q) * (DECAY + q) + FREQUENCY * FREQUENCY
        result["step"] = packed([DECAY / (DECAY + q), size / divisor, (size + 2 * DECAY * q) / divisor], "d")
        result["turn"] = packed([v for row in wide_turn(q) for v in row], "d")
        lengths = [n // 2 if part.reduced else n for n in (width, height)]
        starts = [v for n in lengths for row in wide_start(q, n) for v in row]
        result["start_digest"] = digest(starts, "d")
        if max(lengths) <= 64:
            result["starts"] = packed(starts, "d")
    return result


def spread_records():
    # Small grids use 1 micrometre pixels to place each threshold exactly.
    cases = [
        (1, 1, 0, 0, 1),
        (1, 9, 3, 0, 0),
        (13, 1, 2, 0, 0),
        (9, 7, 1e-80, 0, 0.5),
        (11, 9, 3.0, 7.0, 0.03),
        (8, 8, 2.0, 4.0, 0.2),
        (10, 8, 2.9999999999999996, 12, 0.3),
        (16, 10, 5, 22, 0.03),
        (8, 12, 4, 42, 0.25),
        (10, 8, 2, 42, 1),
        (8, 10, 1, 0, 1),
        (12, 10, 1, 42, 1e-60),
        (6, 8, 4, 42, 1),
        (10, 9, 4, 42, 1),
        (10, 8, 3, float.fromhex("0x1.fffffep127"), 0.03),
    ]
    for threshold, ratio in ((16, 0.5360), (32, 1.5236), (32, 2.7684)):
        edge = threshold / ratio
        cases.extend((10, 8, 2, t, 0.03) for t in (math.nextafter(edge, 0), edge, math.nextafter(edge, math.inf)))
    cases.extend(
        [
            (3840, 2160, 20, 17.94680362299816, 0.03),
            (3840, 2160, 20, 105.35568077830756, 0.03),
            (7680, 4320, 200, float.fromhex("0x1.fffffep127"), 1),
        ]
    )
    for width, height, core, tail, weight in cases:
        mm = 35.0 if width == 3840 else 8.0 if width == 7680 else max(width, height) / 1000
        parts = spread_plan(width, height, mm, core, tail, weight)
        row = dict(
            width=width,
            height=height,
            film_mm=mm,
            core=core,
            tail=tail,
            weight=weight,
            parts=[filter_words(part, width, height) for part in parts],
        )
        if max(width, height) <= 64:
            plane = [[f32(((x * 13 + y * 7 + x * y * 3) % 37) / 36) for x in range(width)] for y in range(height)]
            row["source"] = packed([v for line in plane for v in line])
            row["arrival"] = packed([v for line in spread(plane, parts) for v in line])
        yield row


def activation_records(records):
    stock = []
    for record in records:
        film = develop_reference(record)
        full = record["stock"] in ("fujifilm_velvia_100", "kodak_portra_400", "fujifilm_provia_100f") and int(
            record["stops"], 16
        ) in (0, 0x4000000000000000)
        probes = [[film.axis[i] for i in (17, 125, 121)], [-0.25, 0.5, -1.5], [0.375] * 3]
        stock.append(table_words(film, full, probes))
    cases = json.loads((REFERENCE / "reversals.json").read_bytes())
    custom = []
    for axis, samples, slide, strengths, gamma, amount, knee in custom_inputs():
        film = prepare(axis, samples, slide, strengths, gamma=gamma, amount=amount, knee=knee)
        probes = [[2**-56, -0.5 + 2**-24, 0.0], [0.0, 1.0, 0.0], [-0.625] * 3, [-math.inf, 0.1, math.inf]]
        custom.append(
            dict(
                axis=packed(film.axis),
                normalized=packed([v for row in samples for v in row]),
                slide=slide,
                strengths=strengths,
                gamma=gamma,
                amount=amount,
                knee=knee,
                tables=table_words(film, True, probes),
            )
        )
    result = dict(
        stock=stock, reversals=list(reversal_inputs(records, cases)), custom=custom, spread=list(spread_records())
    )
    return (json.dumps(result, indent=2) + "\n").encode()


def control_records(records):
    """Reuse the original native control *inputs*, including their float rounding."""
    directory = REFERENCE.parents[2] / "rust/film-juicer-core/tests/fixtures/film/dir"
    normal = {v["stock"]: v for v in records if int(v["stops"], 16) == 0}

    def inputs(platform):
        cases = json.loads((directory / f"{platform}.json").read_bytes())["cases"]
        return [(case["key"], case["controls"], case["gamma"][0]) for case in cases]

    def values(words):
        return [FLOAT.unpack(word.to_bytes(4, "big"))[0] for word in words]

    cases = inputs("windows")
    if len(cases) != 64 or cases != inputs("linux"):
        raise ValueError("DIR control inputs disagree")
    result = []
    for stock, controls, gamma in cases:
        amount = values(controls["amount"])[0]
        if not controls["active"] or not amount:
            result.append(None)
            continue
        curve = normal[stock]
        if not controls["stock"]:
            rr, gg, bb = values(controls["same"])
            rg, rb = values(controls["red"])
            gr, gb = values(controls["green"])
            br, bg = values(controls["blue"])
            curve = dict(curve, strengths=[[rr, rg, rb], [gr, gg, gb], [br, bg, bb]])
        same, inter = values(controls["inhibition"])
        film = develop_reference(
            curve,
            gamma=values([gamma])[0],
            amount=amount,
            same=same,
            inter=inter,
            knee=values(controls["receiver_k" if curve["positive"] else "donor_k"]),
        )
        result.append(
            dict(
                weights=packed([v for row in zip(*(r.weights for r in film.receivers), strict=True) for v in row]),
                shares=[digest(s, "f") for s in film.shares],
                hold=[digest(r.hold, "d") for r in film.receivers],
                scale=[packed(r.scale, "d") for r in film.receivers],
            )
        )
    return (json.dumps(result, indent=2) + "\n").encode()


def verify_activation(generated, recorded):
    """Only independent expm1 calculations can use the scale allowance."""
    if generated == recorded:
        return
    actual, expected = json.loads(generated), json.loads(recorded)
    groups = ("stock", "reversals", "custom")
    if isinstance(actual, list):
        actual, expected = {"controls": actual}, {"controls": expected}
        groups = ("controls",)
    for group in groups:
        for i, (left, right) in enumerate(zip(actual[group], expected[group], strict=True)):
            if group == "controls" and (left is None or right is None):
                continue
            if group == "custom":
                left, right = left["tables"], right["tables"]
            for a, b in zip(left.pop("scale"), right.pop("scale"), strict=True):
                fmt = f">{len(a) // 16}d"
                if len(a) != len(b):
                    raise ValueError(f"{group} {i}: scale length differs")
                values = zip(struct.unpack(fmt, bytes.fromhex(a)), struct.unpack(fmt, bytes.fromhex(b)), strict=True)
                if not all(abs(x - y) <= 1e-14 for x, y in values):
                    raise ValueError(f"{group} {i}: independently prepared scale differs")
    if actual != expected:
        raise ValueError("DIR tables, pixels or spread differ")


def layout_records():
    """Synthetic linear tables isolate binding, scratch and publication from film preparation."""
    path = REFERENCE.parents[1] / "scanner" / "dir-layouts.json"
    old = json.loads(path.read_bytes())
    axis = [-6.0, 6.0]
    strengths = [0.25, 0.5, 0.75]
    receivers = [
        Receiver([s if i == j else 0.0 for i in RGB], [v / 1024 for v in range(4097)], axis)
        for j, s in enumerate(strengths)
    ]
    film = Film(axis, [[s - 0.75, s + 0.75] for s in strengths], [[0.0, 1.0]] * 3, receivers, 1.0)
    cases = []
    for row in old["cases"]:
        width, height = row["width"], row["height"]
        # The platform log10 and pow functions disagree in the last bit.
        # Evaluate the synthetic scanner's two conversions before rounding to double.
        with localcontext(prec=60):
            logs = [float(Decimal(243.0 * v).log10()) for v in row["pixels"]]
        raw = [film.source([x] * 3) for x in logs]
        arrival = []
        for column in transpose(raw):
            plane = [column[i : i + width] for i in range(0, len(logs), width)]
            result = spread(plane[::-1], [SpreadPart(3.0, 1.0, False, 1.0)])
            arrival.append([v for line in result[::-1] for v in line])
        density = [film.density([x] * 3, a) for x, a in zip(logs, transpose(arrival), strict=True)]
        with localcontext(prec=60):
            output = [[float(Decimal(10) ** Decimal(-2.0 * d)) for d in column] for column in transpose(density)]
        cases.append(
            dict(
                width=width,
                height=height,
                origin=row["origin"],
                pixels=row["pixels"],
                log_exposure=logs,
                arrival=arrival,
                output=output,
            )
        )
    # Both axes use every sample, even in the long Print tests.
    filters = []
    grids = [(8, 6, 3.0), (6, 4, 3.0), (9, 6, 3.0), (8, 8, 16.0), (9, 9, 16.0), (18, 18, 16.0)]
    grids += [(64, 48, sigma) for sigma in (13.4, 38.09, 69.21)]
    grids += [(w, h, 4.0) for w, h in ((7672, 540), (7680, 540), (7672, 542), (640, 360))]
    for w, h, sigma in grids:
        q = 0.98711 * sigma - 0.96330
        words = filter_words(SpreadPart(sigma, 1.0, False, 1.0), w, h)

        def unpack(word):
            return struct.unpack(">" + "d" * (len(word) // 16), bytes.fromhex(word))

        starts = [v for n in (w, h) for row in wide_start(q, n) for v in row]
        filters.append(
            dict(width=w, height=h, sigma=sigma, step=unpack(words["step"]), turn=unpack(words["turn"]), starts=starts)
        )
    return (
        json.dumps(
            dict(cases=cases, filters=filters, tolerance=old["tolerance"]), separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="verify the inputs and small examples without writing")
    mode.add_argument("--output", type=Path, help="write the examples to a new file, refusing to replace any file")
    mode.add_argument("--reader-output", type=Path, help="write the finished film readings to a new file")
    mode.add_argument("--activation-output", type=Path, help="write the DIR tables, pixels and spread to a new file")
    mode.add_argument("--layout-output", type=Path, help="write the scanner and upload test records to a new file")
    mode.add_argument("--control-output", type=Path, help="write the historical-control DIR calculations to a new file")
    args = parser.parse_args()
    try:
        records = load_curves(REFERENCE / "curves.json")
        generated = examples()
        if args.check:
            path = REFERENCE / "examples.json"
            if path.read_text(encoding="utf-8").encode() != generated:
                raise ValueError(f"{path}: DIR examples differ")
            # Exercise each approved input explicitly, outside routine test discovery.
            for record in records:
                film = develop_reference(record)
                for receiver in film.receivers:
                    if not all(b > a for a, b in pairwise(receiver.scale)):
                        raise ValueError(f"{record['stock']} {record['stops']}: scale fails to increase")
                for x in film.axis:
                    grey = film.density([x] * 3)
                    direct = [read(film.axis, column, x) for column in film.densities]
                    if struct.pack(">3f", *grey) != struct.pack(">3f", *direct):
                        raise ValueError(f"{record['stock']} {record['stops']}: grey differs at {x}")
            path = REFERENCE / "reader.json"
            if path.read_text(encoding="utf-8").encode() != reader_records(records):
                raise ValueError(f"{path}: finished film readings differ")
            path = REFERENCE / "activation.json"
            verify_activation(activation_records(records), path.read_bytes())
            verify_activation(control_records(records), (REFERENCE / "controls.json").read_bytes())
            if layout_records() != (REFERENCE / "layouts.json").read_bytes():
                raise ValueError("DIR scanner layout records differ")
            print(
                f"Verified {len(records)} finished curves, readings, DIR examples, tables, pixels, reversals and spread"
            )
        elif args.layout_output:
            with args.layout_output.open("xb") as output:
                output.write(layout_records())
        elif args.control_output:
            with args.control_output.open("xb") as output:
                output.write(control_records(records))
        elif args.activation_output:
            with args.activation_output.open("xb") as output:
                output.write(activation_records(records))
        elif args.reader_output:
            with args.reader_output.open("xb") as output:
                output.write(reader_records(records))
        else:
            with args.output.open("xb") as output:
                output.write(generated)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
