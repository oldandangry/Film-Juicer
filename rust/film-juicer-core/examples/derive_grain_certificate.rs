//! Offline reproduction of the compiled Grain v2 certificate declarations.

use std::{
    env,
    error::Error,
    fmt::Write as _,
    fs::{self, File},
    io::{self, Read, Write as _},
    path::Path,
};

const RECORDS: usize = 3;
const LEVELS: usize = 17;
const RECORD_WORDS: usize = 3 + LEVELS;
const TILE: usize = 256;
const STRIDE: usize = 257;
const PADDED_STRIDE: usize = STRIDE + 40;
const BANDS: [f64; 9] = [1., 1.5, 2., 2.5, 3., 4., 6., 8., 10.];
const SCALED: [f64; 10] = [2., 4., 6., 8., 10., 12., 16., 20., 28., 37.5];
fn periodic_prefix(tile: &[f32]) -> (Vec<f64>, [f64; 2]) {
    let mut prefix = vec![0.0; PADDED_STRIDE * PADDED_STRIDE];
    let mut limits = [f64::INFINITY, f64::NEG_INFINITY];
    for row in 0..PADDED_STRIDE - 1 {
        let y = (row + TILE - 1) % TILE;
        let mut running = 0.0;
        for column in 0..PADDED_STRIDE - 1 {
            let x = (column + TILE - 1) % TILE;
            let top = y * STRIDE + x;
            let bottom = top + STRIDE;
            // Decode the represented texel deviation from the four
            // stored Float32 SAT words, with Float64 accumulation.
            let delta =
                f64::from(tile[bottom + 1]) - f64::from(tile[bottom]) - f64::from(tile[top + 1])
                    + f64::from(tile[top]);
            limits[0] = limits[0].min(delta);
            limits[1] = limits[1].max(delta);
            running += delta;
            prefix[(row + 1) * PADDED_STRIDE + column + 1] =
                prefix[row * PADDED_STRIDE + column + 1] + running;
        }
    }
    (prefix, limits)
}

fn rectangle(prefix: &[f64], x: usize, y: usize, w: usize, h: usize) -> f64 {
    let first = y * PADDED_STRIDE + x;
    let last = first + h * PADDED_STRIDE;
    prefix[last + w] - prefix[last] - prefix[first + w] + prefix[first]
}

fn rectangle_extrema(prefix: &[f64], width: f64, height: f64) -> [f64; 2] {
    // A translated rectangle integral is bilinear on each cell between
    // crossings of either edge with an integer coordinate. Enumerate all
    // cell corners as an integral rectangle plus the fractional strips on
    // either side of each axis, including their shared corner.
    let w = width.floor() as usize;
    let h = height.floor() as usize;
    let fx = width - w as f64;
    let fy = height - h as f64;
    let mut limits = [f64::INFINITY, f64::NEG_INFINITY];
    for y in 1..=TILE {
        for x in 1..=TILE {
            let center = rectangle(prefix, x, y, w, h);
            let vertical = [
                rectangle(prefix, x - 1, y, 1, h),
                rectangle(prefix, x + w, y, 1, h),
            ];
            let horizontal = [
                rectangle(prefix, x, y - 1, w, 1),
                rectangle(prefix, x, y + h, w, 1),
            ];
            for (x, vertical_strip) in [x - 1, x + w].into_iter().zip(vertical) {
                for (y, horizontal_strip) in [y - 1, y + h].into_iter().zip(horizontal) {
                    let corner = rectangle(prefix, x, y, 1, 1);
                    let sum =
                        center + fx * vertical_strip + fy * horizontal_strip + fx * fy * corner;
                    limits[0] = limits[0].min(sum);
                    limits[1] = limits[1].max(sum);
                }
            }
        }
    }
    limits.map(|value| value / (width * height))
}

fn band_extrema(prefix: &[f64], a: f64, b: f64) -> [f64; 2] {
    // With integral parts fixed, a translation corner's normalized
    // rectangle sum is (C + xU + yV + xyT) / ((w+x)(h+y)).
    // Holding either side fixed gives a fractional-linear function of
    // the other side. Its extrema occur on their interval endpoints,
    // with an additional cut at every integer side length.
    let ends = [a, b]
        .into_iter()
        .chain((a.ceil() as u32..=b.floor() as u32).map(f64::from));
    let mut limits = [f64::INFINITY, f64::NEG_INFINITY];
    for width in ends.clone() {
        for height in ends.clone() {
            let [lo, hi] = rectangle_extrema(prefix, width, height);
            limits = [limits[0].min(lo), limits[1].max(hi)];
        }
    }
    limits
}

fn read_words(path: &Path, word_count: usize) -> io::Result<Vec<f32>> {
    let expected_bytes = word_count * size_of::<f32>();
    let mut bytes = Vec::with_capacity(expected_bytes + 1);
    (|| -> io::Result<_> {
        File::open(path)?
            .take((expected_bytes + 1) as u64)
            .read_to_end(&mut bytes)
    })()
    .map_err(|error| io::Error::new(error.kind(), format!("read {}: {error}", path.display())))?;
    if bytes.len() != expected_bytes {
        return Err(io::Error::other(format!(
            "{}: expected {expected_bytes} bytes, found {}",
            path.display(),
            if bytes.len() > expected_bytes {
                format!("at least {}", bytes.len())
            } else {
                bytes.len().to_string()
            }
        )));
    }
    let words: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    if words.iter().any(|word| !word.is_finite()) {
        return Err(io::Error::other(format!(
            "{}: expected finite Float32 words",
            path.display()
        )));
    }
    Ok(words)
}

fn placement(
    texel: [f64; 2],
    sat: f64,
    mean: f64,
    prefix: &[f64],
    index: usize,
) -> ([f64; 2], f64) {
    let dev = texel[0].abs().max(texel[1].abs());
    if index == 0 {
        return (
            texel,
            32. * f64::EPSILON * sat + 0.5 * f64::from(f32::EPSILON) * (mean + dev),
        );
    }
    let a = BANDS[index - 1] - 1. / 64.;
    let b = BANDS[index] + 1. / 64.;
    (
        band_extrema(prefix, a, b),
        640. * 2_f64.powi(-24) * sat / a.powi(2) + 0.0005 * dev / a + 3e-7,
    )
}
fn relative_delta([lo, hi]: [f64; 2], round: f64, mean: f64) -> Result<[f64; 2], &'static str> {
    let dark = mean + lo - round;
    let light = mean + hi + round;
    if !(dark > 1e-9 && light.is_finite()) {
        return Err("density bounds require positive lower light and finite upper light");
    }
    Ok([
        -(light / mean).log10() - 0.00005,
        -(dark / mean).log10() + 0.00005,
    ])
}
fn extrema(values: impl IntoIterator<Item = f64>) -> [f64; 2] {
    values
        .into_iter()
        .fold([0., 0.], |[low, high], x| [low.min(x), high.max(x)])
}
struct PeriodicBounds {
    bands: [[i16; 4]; 16],
    strip_limit: f64,
    corner_limit: f64,
}

fn periodic(tile: &[f32], mean: f64) -> Result<PeriodicBounds, &'static str> {
    let p = |x, y| f64::from(tile[y * STRIDE + x]);
    if p(TILE, TILE) != 0. {
        return Err("periodic SAT requires a zero bottom-right word");
    }
    let strip_radius = |axis| {
        let edge = |i| if axis == 0 { p(i, TILE) } else { p(TILE, i) };
        let [lo, hi] = extrema((0..=TILE).map(edge));
        (
            hi - lo,
            (1..=TILE)
                .map(|i| (edge(i) - edge(i - 1)).abs())
                .fold(0., f64::max),
        )
    };
    let (px, sx) = strip_radius(0);
    let (py, sy) = strip_radius(1);
    let sat = tile.iter().map(|v| f64::from(v.abs())).fold(0., f64::max);
    let (_, [lo, hi]) = periodic_prefix(tile);
    let texel = lo.abs().max(hi.abs());
    let mut bands = [[0i16; 4]; 16];
    for side in 0..=128 {
        let edge_x: [f64; TILE] = std::array::from_fn(|x| p((x + side) % TILE, TILE) - p(x, TILE));
        let edge_y: [f64; TILE] = std::array::from_fn(|y| p(TILE, (y + side) % TILE) - p(TILE, y));
        let x = extrema(edge_x);
        let y = extrema(edge_y);
        let strip = [x[0] + y[0], x[1] + y[1]];
        let mut rect = [0.0_f64; 2];
        for (y, column) in edge_y.into_iter().enumerate() {
            let bottom = (y + side) % TILE;
            for (x, row) in edge_x.into_iter().enumerate() {
                let right = (x + side) % TILE;
                let integral = p(right, bottom) - p(x, bottom) - p(right, y)
                    + p(x, y)
                    + if x + side >= TILE { column } else { 0. }
                    + if y + side >= TILE { row } else { 0. };
                rect = [rect[0].min(integral), rect[1].max(integral)];
            }
        }
        let mut enclose = |band: usize, se: f64, ce: f64| {
            let limits = [
                ((strip[0] - se) / mean).floor(),
                ((strip[1] + se) / mean).ceil(),
                ((rect[0] - ce) / mean).floor(),
                ((rect[1] + ce) / mean).ceil(),
            ];
            for (j, limit) in limits.into_iter().enumerate() {
                let v = limit as i16;
                if f64::from(v) != limit {
                    return Err("periodic bound does not fit i16");
                }
                bands[band][j] = if j % 2 == 0 {
                    bands[band][j].min(v)
                } else {
                    bands[band][j].max(v)
                };
            }
            Ok(())
        };
        if side != 0 && side % 8 == 0 {
            enclose(side / 8 - 1, 0., 0.)?;
        }
        if side < 128 {
            enclose(side / 8, sx + sy, (2 * side + 1) as f64 * texel)?;
        }
    }
    Ok(PeriodicBounds {
        bands,
        strip_limit: (px + py) / mean,
        corner_limit: (4. * sat + px + py) / mean,
    })
}

fn paired(tiles: [&[f32]; 2], means: [f64; 2], lower: [[i16; 2]; 9]) -> [u16; 9] {
    let unpacked = tiles.map(periodic_prefix);
    let sat = tiles.map(|tile| tile.iter().map(|v| f64::from(v.abs())).fold(0., f64::max));
    let mut prefix = vec![0.; PADDED_STRIDE * PADDED_STRIDE];
    std::array::from_fn(|b| {
        let cap = [0, 1].map(|k| means[k] * 10_f64.powf(-f64::from(lower[b][k]) / 1000.));
        let error = [0, 1].map(|k| placement(unpacked[k].1, sat[k], means[k], &unpacked[k].0, b).1);
        for (i, v) in prefix.iter_mut().enumerate() {
            *v = unpacked[0].0[i] / cap[0] + unpacked[1].0[i] / cap[1];
        }
        let max = if b == 0 {
            (1..=TILE)
                .flat_map(|y| (1..=TILE).map(move |x| (x, y)))
                .map(|(x, y)| rectangle(&prefix, x, y, 1, 1))
                .fold(f64::NEG_INFINITY, f64::max)
        } else {
            band_extrema(&prefix, BANDS[b - 1] - 1. / 64., BANDS[b] + 1. / 64.)[1]
        };
        let sum = max + (means[0] + error[0]) / cap[0] + (means[1] + error[1]) / cap[1];
        let deficit = -2. * (sum / 2.).log10() - 0.0001;
        (deficit * 1000.).floor().max(0.) as u16
    })
}
struct TileBounds {
    placement: [[i16; 2]; 9],
    scaled: [[f64; 2]; 10],
    periodic: PeriodicBounds,
}

fn derive_certificate(raw: &[f32], sums: &[f32]) -> Result<String, Box<dyn Error>> {
    let tiles = sums.as_chunks::<{ STRIDE * STRIDE }>().0;
    // Records are in C/M/Y order. Each stores three metadata words and
    // the mean light for each exposure level in the same order as its SAT tiles.
    let means: [f64; RECORDS * LEVELS] =
        std::array::from_fn(|i| f64::from(raw[(i / LEVELS) * RECORD_WORDS + 3 + i % LEVELS]));
    let results = std::thread::scope(|scope| {
        let handles = std::array::from_fn::<_, RECORDS, _>(|record| {
            let means = &means;
            scope.spawn(move || {
                let mut rows = Vec::with_capacity(LEVELS);
                for level in 0..LEVELS {
                    let i = record * LEVELS + level;
                    let tile_error = |error| {
                        format!("record {}, level {level}: {error}", ["C", "M", "Y"][record])
                    };
                    let tile = &tiles[i];
                    let mean = means[i];
                    let (prefix, texel) = periodic_prefix(tile);
                    let sat = tile.iter().map(|v| f64::from(v.abs())).fold(0., f64::max);
                    let dev = texel[0].abs().max(texel[1].abs());
                    let mut tight = [[0; 2]; 9];
                    for (band, bounds) in tight.iter_mut().enumerate() {
                        let (limits, error) = placement(texel, sat, mean, &prefix, band);
                        let [lo, hi] = relative_delta(limits, error, mean).map_err(tile_error)?;
                        *bounds = [(lo * 1000.).floor() as i16, (hi * 1000.).ceil() as i16];
                    }
                    let mut scaled = [[0.0_f64; 2]; 10];
                    for quarter in 4..150 {
                        let low = f64::from(quarter) / 4.;
                        let high = low + 0.25;
                        let a = low - 1. / 64.;
                        let b = high + 1. / 64.;
                        let corners = rectangle_extrema(&prefix, a, a);
                        let covered = (a / b).powi(2);
                        let error =
                            640. * 2_f64.powi(-24) * sat / a.powi(2) + 0.0005 * dev / a + 3e-7;
                        let limits = std::array::from_fn(|j| {
                            covered * corners[j] + (1. - covered) * texel[j]
                        });
                        let [lo, hi] = relative_delta(limits, error, mean)
                            .map_err(tile_error)?
                            .map(|v| v * high);
                        let n = SCALED.iter().position(|&end| high <= end).unwrap();
                        scaled[n] = [scaled[n][0].min(lo), scaled[n][1].max(hi)];
                    }
                    rows.push(TileBounds {
                        placement: tight,
                        scaled,
                        periodic: periodic(tile, mean).map_err(tile_error)?,
                    });
                }
                Ok::<_, String>(rows)
            })
        });
        let mut results = Vec::with_capacity(RECORDS * LEVELS);
        for handle in handles {
            results.extend(handle.join().expect("tile bounds worker panicked")?);
        }
        Ok::<_, String>(results)
    })?;

    let pairs: [[[u16; 9]; LEVELS - 1]; RECORDS] = std::thread::scope(|scope| {
        let handles = std::array::from_fn::<_, RECORDS, _>(|record| {
            let res = &results;
            let means = &means;
            scope.spawn(move || {
                std::array::from_fn(|k| {
                    let i = record * LEVELS + k;
                    paired(
                        [&tiles[i], &tiles[i + 1]],
                        [means[i], means[i + 1]],
                        std::array::from_fn(|b| {
                            [res[i].placement[b][0], res[i + 1].placement[b][0]]
                        }),
                    )
                })
            })
        });
        handles.map(|h| h.join().unwrap())
    });
    // Retain the emitter's text layout so saved derivations can be compared byte for byte.
    let mut output = String::new();
    writeln!(
        output,
        "pub(super) const BRIGHT_PAIR_DEFICITS: [[[u16;16];3];9] = ["
    )?;
    let pair_bands: [[[u16; LEVELS - 1]; RECORDS]; BANDS.len()] = std::array::from_fn(|band| {
        std::array::from_fn(|record| std::array::from_fn(|level| pairs[record][level][band]))
    });
    for rows in pair_bands {
        writeln!(output, "{rows:?},")?;
    }
    writeln!(output, "];")?;
    writeln!(
        output,
        "pub(super) const PLACEMENT: [(f32, Extrema); 9] = ["
    )?;
    for (b, band) in BANDS.into_iter().enumerate() {
        let records: [[[i16; 17]; 2]; 3] = std::array::from_fn(|r| {
            std::array::from_fn(|j| {
                std::array::from_fn(|k| results[r * LEVELS + k].placement[b][j])
            })
        });
        writeln!(output, "({:?}, {:?}),", band, records)?;
    }
    writeln!(
        output,
        "];\npub(super) const SCALED_DELTAS: [(f32, [f64;2]);10]=["
    )?;
    for (b, band) in SCALED.into_iter().enumerate() {
        let [lo, hi] = results.iter().fold([0.0_f64; 2], |[lo, hi], res| {
            [lo.min(res.scaled[b][0]), hi.max(res.scaled[b][1])]
        });
        writeln!(
            output,
            "({:?}, [{:?}, {:?}]),",
            band,
            (lo * 100.).floor() / 100.,
            (hi * 100.).ceil() / 100.
        )?;
    }
    let [lo, hi] = results.iter().fold([0i16; 2], |[lo, hi], res| {
        [lo.min(res.placement[0][0]), hi.max(res.placement[0][1])]
    });
    writeln!(
        output,
        "];\npub(super) const SUBTEXEL_DELTAS: [f64;2]=[{:?},{:?}];",
        f64::from(lo) / 1000.,
        f64::from(hi) / 1000.
    )?;
    writeln!(output, "pub(super) const PERIODIC: [[[i16;4];51];16]=[")?;
    for b in 0..16 {
        let band: [[i16; 4]; 51] = std::array::from_fn(|i| results[i].periodic.bands[b]);
        writeln!(output, "{band:?},")?;
    }
    writeln!(output, "];")?;
    let strip = results
        .iter()
        .map(|r| r.periodic.strip_limit)
        .fold(0., f64::max);
    let corner = results
        .iter()
        .map(|r| r.periodic.corner_limit)
        .fold(0., f64::max);
    writeln!(
        output,
        "pub(super) const PERIODIC_STRIP_LIMIT: f64 = {:?};",
        strip.ceil()
    )?;
    writeln!(
        output,
        "pub(super) const PERIODIC_CORNER_LIMIT: f64 = {:?};",
        corner.ceil()
    )?;
    Ok(output)
}

fn publish(output: &Path, certificate: &str) -> io::Result<()> {
    // Keep the staging basename short and give it a different extension from the output.
    let temporary_extension = if output
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("tmp"))
    {
        "STG"
    } else {
        "TMP"
    };
    let process_id = std::process::id();
    let temporary = output.with_file_name(format!("{process_id:08X}.{temporary_extension}"));
    let mut file = File::create_new(&temporary).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("create {}: {error}", temporary.display()),
        )
    })?;
    let result = file.write_all(certificate.as_bytes()).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("write {}: {error}", temporary.display()),
        )
    });
    drop(file);
    // Link only after the staged file is complete. A competing writer cannot
    // cause this operation to replace an existing destination.
    let result = result.and_then(|()| {
        fs::hard_link(&temporary, output).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("publish {}: {error}", output.display()),
            )
        })
    });
    let cleanup = fs::remove_file(&temporary).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("remove {}: {error}", temporary.display()),
        )
    });
    result.and(cleanup)
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let (Some(bank), Some(output), None) = (args.next(), args.next(), args.next()) else {
        return Err("usage: derive_grain_certificate BANK_DIRECTORY OUTPUT_RS".into());
    };
    let bank = Path::new(&bank);
    let output = Path::new(&output);
    let name = output.file_name().ok_or("expected an output file path")?;
    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = parent
        .canonicalize()
        .map_err(|error| format!("open output directory {}: {error}", parent.display()))?;
    let bank = bank
        .canonicalize()
        .map_err(|error| format!("open bank directory {}: {error}", bank.display()))?;
    if parent.starts_with(&bank) {
        return Err("choose an output directory outside the bank directory".into());
    }
    let output = parent.join(name);
    match output.symlink_metadata() {
        Ok(_) => return Err(format!("output already exists: {}", output.display()).into()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("inspect {}: {error}", output.display()).into()),
    }
    let raw = read_words(&bank.join("records.f32"), RECORDS * RECORD_WORDS)?;
    let sums = read_words(&bank.join("sums.f32"), RECORDS * LEVELS * STRIDE * STRIDE)?;
    let certificate = derive_certificate(&raw, &sums)
        .map_err(|error| format!("derive certificate for {}: {error}", bank.display()))?;
    publish(&output, &certificate)?;
    Ok(())
}

fn main() -> std::process::ExitCode {
    if let Err(error) = run() {
        eprintln!("{error}");
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}
