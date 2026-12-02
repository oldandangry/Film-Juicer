//! Signed density allowances for the frozen Grain v2 banks.

use crate::assets::{GrainV2Bank, GrainV2Stock, GrainV2Table};
use crate::assets::grain::GrainV2Record;
use crate::assets::grain::{CALIBRATED_MAX_FOOTPRINT, SINGLE_WRAP_MAX_FOOTPRINT};
use crate::assets::grain::{MAX_FOOTPRINT, MIN_PROXY_SAMPLE_FOOTPRINT};
#[cfg(test)]
use crate::assets::grain::MIN_RENDERED_FOOTPRINT;
use crate::route::CapturePolarity;

use placement_extrema::Extrema;

#[path = "c200.rs"]
mod c200;
#[path = "ektachrome_100.rs"]
mod ektachrome_100;
#[path = "ektar.rs"]
mod ektar;
#[path = "gold.rs"]
mod gold;
#[path = "kodachrome_64.rs"]
mod kodachrome_64;
#[path = "velvia_100.rs"]
mod velvia_100;
#[path = "portra/placement_extrema.rs"]
mod placement_extrema;
#[path = "portra/periodic_extrema.rs"]
mod periodic_extrema;
#[path = "pro_400h.rs"]
mod pro_400h;
#[path = "provia_100f.rs"]
mod provia_100f;
#[path = "ultramax_400.rs"]
mod ultramax_400;
#[path = "verita_200d.rs"]
mod verita_200d;
#[path = "vision3_200t.rs"]
mod vision3_200t;
#[path = "portra_160.rs"]
mod portra_160;
#[path = "portra_800.rs"]
mod portra_800;
#[path = "portra_800_push1.rs"]
mod portra_800_push1;
#[path = "portra_800_push2.rs"]
mod portra_800_push2;
#[path = "vision3_250d.rs"]
mod vision3_250d;
#[path = "vision3_50d.rs"]
mod vision3_50d;
#[path = "vision3_500t.rs"]
mod vision3_500t;
#[path = "xtra_400.rs"]
mod xtra_400;
#[cfg(test)]
#[path = "portra/calibration_interval.rs"]
mod calibration_interval;
// Outward-rounded extrema of footprint times the single-placement OD delta
// from -log10(mean light), paired with each band's upper footprint.
// continuous_footprint_certificate recomputes these enclosures from the bank.
const SCALED_DELTAS: [(f32, [f64; 2]); 10] = [
    (2.0, [-0.91, 1.18]),
    (4.0, [-1.66, 1.99]),
    (6.0, [-2.12, 2.46]),
    (8.0, [-2.39, 2.75]),
    (10.0, [-2.52, 2.97]),
    (12.0, [-2.6, 3.11]),
    (16.0, [-2.64, 3.48]),
    (20.0, [-2.92, 3.89]),
    (28.0, [-3.06, 4.0]),
    (CALIBRATED_MAX_FOOTPRINT, [-3.31, 3.62]),
];
const MAX_SCALED_MEAN_SHIFT: f64 = 0.16;
const MIN_CORRELATION: f32 = 0.25;
// A sub-texel sample is a convex average of the represented texel lights.
// The bank certificate below verifies the extrema with the sampler's rounding.
const SUBTEXEL_DELTAS: [f64; 2] = [-0.464, 0.615];
const PERIODIC_ALLOWANCE_MIN_FOOTPRINT: f64 = 1536.0;
const PERIODIC_STRIP_LIMIT: f64 = 1322.0;
const PERIODIC_CORNER_LIMIT: f64 = 4298.0;
const LUMINANCE_WEIGHTS: [f64; 3] = [0.2126, 0.7152, 0.0722];

struct Certificate {
    placement: &'static [(f32, Extrema); 9],
    bright_deficits: &'static [[[u16; 16]; 3]; 9],
    scaled: &'static [(f32, [f64; 2]); 10],
    subtexel: [f64; 2],
    periodic: &'static [[[i16; 4]; 51]; 16],
    strip_limit: f64,
    corner_limit: f64,
}

fn certificate(stock: GrainV2Stock) -> Certificate {
    match stock {
        GrainV2Stock::Portra400 => Certificate {
            placement: &placement_extrema::BANDS,
            bright_deficits: &placement_extrema::BRIGHT_PAIR_DEFICITS,
            scaled: &SCALED_DELTAS,
            subtexel: SUBTEXEL_DELTAS,
            periodic: &periodic_extrema::BANDS,
            strip_limit: PERIODIC_STRIP_LIMIT,
            corner_limit: PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Gold200 => Certificate {
            placement: &gold::PLACEMENT,
            bright_deficits: &gold::BRIGHT_PAIR_DEFICITS,
            scaled: &gold::SCALED_DELTAS,
            subtexel: gold::SUBTEXEL_DELTAS,
            periodic: &gold::PERIODIC,
            strip_limit: gold::PERIODIC_STRIP_LIMIT,
            corner_limit: gold::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Ektar100 => Certificate {
            placement: &ektar::PLACEMENT,
            bright_deficits: &ektar::BRIGHT_PAIR_DEFICITS,
            scaled: &ektar::SCALED_DELTAS,
            subtexel: ektar::SUBTEXEL_DELTAS,
            periodic: &ektar::PERIODIC,
            strip_limit: ektar::PERIODIC_STRIP_LIMIT,
            corner_limit: ektar::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::C200 => Certificate {
            placement: &c200::PLACEMENT,
            bright_deficits: &c200::BRIGHT_PAIR_DEFICITS,
            scaled: &c200::SCALED_DELTAS,
            subtexel: c200::SUBTEXEL_DELTAS,
            periodic: &c200::PERIODIC,
            strip_limit: c200::PERIODIC_STRIP_LIMIT,
            corner_limit: c200::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Pro400H => Certificate {
            placement: &pro_400h::PLACEMENT,
            bright_deficits: &pro_400h::BRIGHT_PAIR_DEFICITS,
            scaled: &pro_400h::SCALED_DELTAS,
            subtexel: pro_400h::SUBTEXEL_DELTAS,
            periodic: &pro_400h::PERIODIC,
            strip_limit: pro_400h::PERIODIC_STRIP_LIMIT,
            corner_limit: pro_400h::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Xtra400 => Certificate {
            placement: &xtra_400::PLACEMENT,
            bright_deficits: &xtra_400::BRIGHT_PAIR_DEFICITS,
            scaled: &xtra_400::SCALED_DELTAS,
            subtexel: xtra_400::SUBTEXEL_DELTAS,
            periodic: &xtra_400::PERIODIC,
            strip_limit: xtra_400::PERIODIC_STRIP_LIMIT,
            corner_limit: xtra_400::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::UltraMax400 => Certificate {
            placement: &ultramax_400::PLACEMENT,
            bright_deficits: &ultramax_400::BRIGHT_PAIR_DEFICITS,
            scaled: &ultramax_400::SCALED_DELTAS,
            subtexel: ultramax_400::SUBTEXEL_DELTAS,
            periodic: &ultramax_400::PERIODIC,
            strip_limit: ultramax_400::PERIODIC_STRIP_LIMIT,
            corner_limit: ultramax_400::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Verita200D => Certificate {
            placement: &verita_200d::PLACEMENT,
            bright_deficits: &verita_200d::BRIGHT_PAIR_DEFICITS,
            scaled: &verita_200d::SCALED_DELTAS,
            subtexel: verita_200d::SUBTEXEL_DELTAS,
            periodic: &verita_200d::PERIODIC,
            strip_limit: verita_200d::PERIODIC_STRIP_LIMIT,
            corner_limit: verita_200d::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Vision3_250D => Certificate {
            placement: &vision3_250d::PLACEMENT,
            bright_deficits: &vision3_250d::BRIGHT_PAIR_DEFICITS,
            scaled: &vision3_250d::SCALED_DELTAS,
            subtexel: vision3_250d::SUBTEXEL_DELTAS,
            periodic: &vision3_250d::PERIODIC,
            strip_limit: vision3_250d::PERIODIC_STRIP_LIMIT,
            corner_limit: vision3_250d::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Vision3_500T => Certificate {
            placement: &vision3_500t::PLACEMENT,
            bright_deficits: &vision3_500t::BRIGHT_PAIR_DEFICITS,
            scaled: &vision3_500t::SCALED_DELTAS,
            subtexel: vision3_500t::SUBTEXEL_DELTAS,
            periodic: &vision3_500t::PERIODIC,
            strip_limit: vision3_500t::PERIODIC_STRIP_LIMIT,
            corner_limit: vision3_500t::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Provia100F => Certificate {
            placement: &provia_100f::PLACEMENT,
            bright_deficits: &provia_100f::BRIGHT_PAIR_DEFICITS,
            scaled: &provia_100f::SCALED_DELTAS,
            subtexel: provia_100f::SUBTEXEL_DELTAS,
            periodic: &provia_100f::PERIODIC,
            strip_limit: provia_100f::PERIODIC_STRIP_LIMIT,
            corner_limit: provia_100f::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Ektachrome100 => Certificate {
            placement: &ektachrome_100::PLACEMENT,
            bright_deficits: &ektachrome_100::BRIGHT_PAIR_DEFICITS,
            scaled: &ektachrome_100::SCALED_DELTAS,
            subtexel: ektachrome_100::SUBTEXEL_DELTAS,
            periodic: &ektachrome_100::PERIODIC,
            strip_limit: ektachrome_100::PERIODIC_STRIP_LIMIT,
            corner_limit: ektachrome_100::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Kodachrome64 => Certificate {
            placement: &kodachrome_64::PLACEMENT,
            bright_deficits: &kodachrome_64::BRIGHT_PAIR_DEFICITS,
            scaled: &kodachrome_64::SCALED_DELTAS,
            subtexel: kodachrome_64::SUBTEXEL_DELTAS,
            periodic: &kodachrome_64::PERIODIC,
            strip_limit: kodachrome_64::PERIODIC_STRIP_LIMIT,
            corner_limit: kodachrome_64::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Velvia100 => Certificate {
            placement: &velvia_100::PLACEMENT,
            bright_deficits: &velvia_100::BRIGHT_PAIR_DEFICITS,
            scaled: &velvia_100::SCALED_DELTAS,
            subtexel: velvia_100::SUBTEXEL_DELTAS,
            periodic: &velvia_100::PERIODIC,
            strip_limit: velvia_100::PERIODIC_STRIP_LIMIT,
            corner_limit: velvia_100::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Vision3_50D => Certificate {
            placement: &vision3_50d::PLACEMENT,
            bright_deficits: &vision3_50d::BRIGHT_PAIR_DEFICITS,
            scaled: &vision3_50d::SCALED_DELTAS,
            subtexel: vision3_50d::SUBTEXEL_DELTAS,
            periodic: &vision3_50d::PERIODIC,
            strip_limit: vision3_50d::PERIODIC_STRIP_LIMIT,
            corner_limit: vision3_50d::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Vision3_200T => Certificate {
            placement: &vision3_200t::PLACEMENT,
            bright_deficits: &vision3_200t::BRIGHT_PAIR_DEFICITS,
            scaled: &vision3_200t::SCALED_DELTAS,
            subtexel: vision3_200t::SUBTEXEL_DELTAS,
            periodic: &vision3_200t::PERIODIC,
            strip_limit: vision3_200t::PERIODIC_STRIP_LIMIT,
            corner_limit: vision3_200t::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Portra160 => Certificate {
            placement: &portra_160::PLACEMENT,
            bright_deficits: &portra_160::BRIGHT_PAIR_DEFICITS,
            scaled: &portra_160::SCALED_DELTAS,
            subtexel: portra_160::SUBTEXEL_DELTAS,
            periodic: &portra_160::PERIODIC,
            strip_limit: portra_160::PERIODIC_STRIP_LIMIT,
            corner_limit: portra_160::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Portra800 => Certificate {
            placement: &portra_800::PLACEMENT,
            bright_deficits: &portra_800::BRIGHT_PAIR_DEFICITS,
            scaled: &portra_800::SCALED_DELTAS,
            subtexel: portra_800::SUBTEXEL_DELTAS,
            periodic: &portra_800::PERIODIC,
            strip_limit: portra_800::PERIODIC_STRIP_LIMIT,
            corner_limit: portra_800::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Portra800Push1 => Certificate {
            placement: &portra_800_push1::PLACEMENT,
            bright_deficits: &portra_800_push1::BRIGHT_PAIR_DEFICITS,
            scaled: &portra_800_push1::SCALED_DELTAS,
            subtexel: portra_800_push1::SUBTEXEL_DELTAS,
            periodic: &portra_800_push1::PERIODIC,
            strip_limit: portra_800_push1::PERIODIC_STRIP_LIMIT,
            corner_limit: portra_800_push1::PERIODIC_CORNER_LIMIT,
        },
        GrainV2Stock::Portra800Push2 => Certificate {
            placement: &portra_800_push2::PLACEMENT,
            bright_deficits: &portra_800_push2::BRIGHT_PAIR_DEFICITS,
            scaled: &portra_800_push2::SCALED_DELTAS,
            subtexel: portra_800_push2::SUBTEXEL_DELTAS,
            periodic: &portra_800_push2::PERIODIC,
            strip_limit: portra_800_push2::PERIODIC_STRIP_LIMIT,
            corner_limit: portra_800_push2::PERIODIC_CORNER_LIMIT,
        },
    }
}

pub(super) fn density_range(
    bank: &GrainV2Bank,
    table: &GrainV2Table,
    gain: f32,
    chroma_fraction: f32,
    clean_maximum: [f32; 3],
) -> Option<[[f32; 3]; 2]> {
    projection_range(bank, table, gain, clean_maximum, chroma_fraction < 1.0)
        .map(|range| range.densities(chroma_fraction))
}

fn clean_density_parts(
    record: &GrainV2Record,
    clean_maximum: f64,
    level: usize,
    polarity: CapturePolarity,
) -> [[f64; 2]; 2] {
    let reversed = polarity == CapturePolarity::Positive;
    let interval = if reversed { 15 - level } else { level };
    let range = f64::from(record.maximum_gross) - f64::from(record.minimum_gross);
    let offset = if reversed {
        0.0
    } else {
        f64::from(record.minimum_gross) - f64::from(record.offset)
    };
    let level_density = |level: f64| offset + range * (level / 16.0);
    // Include the clamped tails and widen interior cuts for Float32 lookup arithmetic.
    let low = if interval == 0 {
        0.0
    } else {
        (level_density(interval as f64) - 0.0001).max(0.0)
    };
    let high = if interval == 15 {
        clean_maximum
    } else {
        (level_density((interval + 1) as f64) + 0.0001).min(clean_maximum)
    };
    let middle = level_density(interval as f64 + 0.5);
    let mut parts = [
        [low, high.min(middle + 0.0001)],
        [low.max(middle - 0.0001), high],
    ];
    // Return the two physical intervals in order of increasing bank fraction.
    if reversed {
        parts.reverse();
    }
    parts
}

fn projection_range(
    bank: &GrainV2Bank,
    table: &GrainV2Table,
    gain: f32,
    clean_maximum: [f32; 3],
    reduced_colour: bool,
) -> Option<ProjectionRange> {
    let certificate = certificate(bank.stock());
    let polarity = bank.stock().capture_polarity();
    let band = if table.footprint < 1.0 {
        0
    } else {
        certificate.placement[1..]
            .iter()
            .position(|&(end, _)| table.footprint <= end)?
            + 1
    };
    let (_, extrema) = certificate.placement[band];
    let mut minimum = [0.0_f64; 3];
    let mut maximum = clean_maximum.map(f64::from);
    let mut brackets = reduced_colour.then_some([[None; PROJECTION_BRACKETS]; 3]);
    // The represented positive weights obey sum(w)/sqrt(sum(w*w)) <= sqrt(n).
    // The staggered seam support gives a combined limit of 3. The coordinate
    // guard bounds Float32 spacing to at most 1/32 texel, well within the
    // separation between the two seam bands. A factor of 1.0001 covers the
    // up-to-four products and accumulation steps, square root, division, and
    // temporal normalization. The sqrt(2) temporal gain cancels the laying
    // factor.
    let gain = 3.0003 * f64::from(gain);
    for (channel, record) in bank.records().iter().enumerate() {
        let shift: [f64; 17] = std::array::from_fn(|level| {
            f64::from(table.mean_density[channel][level])
                + f64::from(record.mean_light[level]).log10()
        });
        for level in 0..16 {
            let bright_deficit = certificate.bright_deficits[band][channel][level];
            // Enclose rounding of the Float32 level normalization.
            let rho = f64::from(table.correlation[channel][level]) - 8.0 * f64::from(f32::EPSILON);
            let [lower, upper] = extrema[channel];
            let light = |k| shift[k] - f64::from(lower[k]) / 1000.0;
            let dark = |k| f64::from(upper[k]) / 1000.0 - shift[k];
            let a = light(level);
            let b = light(level + 1);
            // The two levels use the same rectangle. Its joint light cap
            // bounds the sum of the two deficits from the separate bright
            // extremes. At least min(t, 1-t) of that loss survives the blend.
            let loss = f64::from(bright_deficit) / 1000.0;
            let bright_parts = [
                adjacent_extreme(a, b - loss, rho, [0.0, 0.5]),
                adjacent_extreme(a - loss, b, rho, [0.5, 1.0]),
            ];
            // Couple the clean density with the fraction that produces
            // its grain. The two halves share the paired bright deficit
            // boundary at t=1/2, with outward clean endpoints.
            let clean_parts =
                clean_density_parts(record, f64::from(clean_maximum[channel]), level, polarity);
            for (part, [lo, hi]) in clean_parts.into_iter().enumerate() {
                if lo <= hi {
                    let brighter = gain * bright_parts[part];
                    let darker = gain
                        * adjacent_extreme(
                            dark(level),
                            dark(level + 1),
                            rho,
                            [[0.0, 0.5], [0.5, 1.0]][part],
                        );
                    minimum[channel] = minimum[channel].min(lo - brighter);
                    maximum[channel] = maximum[channel].max(hi + darker);
                    if let Some(brackets) = &mut brackets {
                        brackets[channel][2 * level + part] = Some(ProjectionBracket {
                            clean: [hi, lo].map(|d| 10.0_f64.powf(-d)),
                            multiplier: [-darker, brighter].map(|delta| 10.0_f64.powf(delta)),
                        });
                    }
                }
            }
        }
    }

    Some(ProjectionRange {
        lightest: minimum.map(|density| 10.0_f64.powf(-density)),
        darkest: maximum.map(|density| 10.0_f64.powf(-density)),
        reduced_colour: brackets.as_ref().map(reduced_colour_light),
    })
}

struct ProjectionRange {
    lightest: [f64; 3],
    darkest: [f64; 3],
    reduced_colour: Option<[[f64; 2]; 3]>,
}

impl ProjectionRange {
    fn densities(&self, chroma_fraction: f32) -> [[f32; 3]; 2] {
        let fraction = f64::from(chroma_fraction);
        let output: [[f32; 2]; 3] = std::array::from_fn(|i| {
            let [bright, dark] = if let Some(reduced) = &self.reduced_colour {
                [
                    fraction * self.lightest[i] + (1.0 - fraction) * reduced[i][1],
                    fraction * self.darkest[i] + (1.0 - fraction) * reduced[i][0],
                ]
            } else {
                [self.lightest[i], self.darkest[i]]
            };
            // Cover Float32 density addition and projection and the Float64
            // positive-weight proxy average and density reconstruction.
            [
                ((-bright.log10() - 0.002) as f32).next_down(),
                ((-dark.log10() + 0.002) as f32).next_up(),
            ]
        });
        [output.map(|range| range[0]), output.map(|range| range[1])]
    }
}

fn luminance(light: [f64; 3]) -> f64 {
    light
        .into_iter()
        .zip(LUMINANCE_WEIGHTS)
        .map(|(t, w)| t * w)
        .sum()
}

const PROJECTION_BRACKETS: usize = 32;

#[derive(Clone, Copy)]
struct ProjectionBracket {
    clean: [f64; 2],
    multiplier: [f64; 2],
}

fn reduced_colour_light(
    brackets: &[[Option<ProjectionBracket>; PROJECTION_BRACKETS]; 3],
) -> [[f64; 2]; 3] {
    let mut limits = [[f64::INFINITY, 0.0_f64]; 3];
    for &c in brackets[0].iter().flatten() {
        for &m in brackets[1].iter().flatten() {
            for &y in brackets[2].iter().flatten() {
                let corner_brackets = [c, m, y];
                // Output transmission at zero Colour is T_i times
                // sum(w_k*T_k*q_k)/sum(w_k*T_k). It is monotone in each
                // grain multiplier q_k. At fixed multipliers it increases
                // in T_i (the numerator has degree two in T_i) and is
                // fractional linear in each other T_k. Thus each clean
                // box reaches its extrema at corners. Keep the same clean
                // words for numerator, denominator and the target.
                for corner in 0..8 {
                    let clean =
                        std::array::from_fn(|k| corner_brackets[k].clean[(corner >> k) & 1]);
                    let inverse = 1.0 / luminance(clean);
                    let ratios: [f64; 2] = std::array::from_fn(|side| {
                        luminance(std::array::from_fn(|k| {
                            clean[k] * corner_brackets[k].multiplier[side]
                        })) * inverse
                    });
                    for (limit, light) in limits.iter_mut().zip(clean) {
                        limit[0] = limit[0].min(light * ratios[0]);
                        limit[1] = limit[1].max(light * ratios[1]);
                    }
                }
            }
        }
    }
    limits
}

fn adjacent_extreme(a: f64, b: f64, rho: f64, [low, high]: [f64; 2]) -> f64 {
    let a = a.max(0.0);
    let b = b.max(0.0);
    // Maximize ((1-t)a + tb) / sqrt((1-t)^2 + t^2 + 2rho t(1-t))
    // for t in [0,1]. The optimizing direction is the inverse of the
    // two-by-two correlation matrix times [a,b] if both entries are
    // positive. Otherwise the maximum is at an endpoint. Restrict that
    // maximum to the fraction interval used for this linear piece.
    let x = a - rho * b;
    let y = b - rho * a;
    let t = if x <= 0.0 {
        1.0
    } else if y <= 0.0 {
        0.0
    } else {
        y / (x + y)
    }
    .clamp(low, high);
    let s = 1.0 - t;
    (s * a + t * b) / (s * s + t * t + 2.0 * rho * s * t).sqrt()
}

pub(super) fn periodic_allowances(
    stock: GrainV2Stock,
    table: &GrainV2Table,
    gain: f32,
) -> Option<[f32; 2]> {
    let certificate = certificate(stock);
    let width = f64::from(table.footprint);
    if table.footprint <= SINGLE_WRAP_MAX_FOOTPRINT {
        return None;
    }
    let scale = |correlation: f32| {
        let norm_squared = 1.0 + f64::from(correlation) - 8.0 * f64::from(f32::EPSILON);
        f64::from(gain) * 3.012 * (2.0 / norm_squared).sqrt()
    };

    let allowance = if width < PERIODIC_ALLOWANCE_MIN_FOOTPRINT {
        let periods = (width / 256.0).round();
        let remainder = width - periods * 256.0;
        let band = ((remainder.abs() / 8.0) as usize).min(certificate.periodic.len() - 1);
        let area = width * width;
        let entries = &certificate.periodic[band];
        let mut allowance = 0.0_f64;
        for (record, extrema) in table.correlation.iter().zip(entries.as_chunks::<17>().0) {
            let delta = extrema.map(|[strip_lo, strip_hi, corner_lo, corner_hi]| {
                let [lo, hi] = if remainder < 0.0 {
                    [-f64::from(strip_hi), -f64::from(strip_lo)]
                } else {
                    [f64::from(strip_lo), f64::from(strip_hi)]
                };
                let lower = (periods * lo + f64::from(corner_lo)) / area - 1e-7;
                let upper = (periods * hi + f64::from(corner_hi)) / area + 1e-7;
                ((1.0 + upper) / (1.0 + lower)).log10() + 0.0001
            });
            for (level, &correlation) in record[..16].iter().enumerate() {
                allowance = allowance.max(scale(correlation) * delta[level].max(delta[level + 1]));
            }
        }
        allowance
    } else {
        // Each frozen tile has a zero whole-period total. An aperture consists
        // of whole periods, at most width / 256 copies of the residual strips,
        // and one wrapped residual rectangle. These limits are relative to the
        // bank's mean light and apply equally to calibration and rendering.
        let error =
            certificate.strip_limit / (256.0 * width) + certificate.corner_limit / (width * width);
        // The measured OD mean lies between the signed placement extremes.
        // Charge their full separation, including the light and log roundings.
        let delta = ((1.0 + error) / (1.0 - error)).log10() + 0.0001;
        let correlation = table
            .correlation
            .iter()
            .flat_map(|record| &record[..16])
            .copied()
            .fold(1.0, f32::min);
        delta * scale(correlation)
    };
    let allowance = ((allowance + 0.002) as f32).next_up();
    Some([-allowance, allowance])
}

pub(crate) fn allowances(bank: &GrainV2Bank, table: &GrainV2Table, gain: f32) -> Option<[f32; 2]> {
    let width = f64::from(table.footprint);
    if !(MIN_PROXY_SAMPLE_FOOTPRINT..=MAX_FOOTPRINT).contains(&table.footprint) {
        return None;
    }
    // Subdivide the placed rectangle into equal pieces with widths inside the
    // certificate. The full transmission average is a convex combination of
    // their averages, so it obeys the same bounds after the monotone -log10.
    // Local box construction keeps the side error below the certificate's
    // 1/64 texel allowance. For multiple periods, the Float64 prefix counts
    // their contributions and the residuals within that same error budget.
    let divisions = (width / f64::from(CALIBRATED_MAX_FOOTPRINT)).ceil();
    let certified_width = width / divisions;
    let certificate = certificate(bank.stock());
    let [lower, upper] = if width < 1.0 {
        certificate.subtexel.map(|delta| delta * width)
    } else {
        certificate
            .scaled
            .iter()
            .find(|&&(high, _)| certified_width <= f64::from(high))?
            .1
    };
    let calibrated = bank.stock() == GrainV2Stock::Portra400 && width >= 1.0 && divisions == 1.0;
    let mut mean_shift = [0.0_f64; 2];
    let mut min_correlation = 1.0_f32;
    for (r, record) in bank.records().iter().enumerate() {
        for (&light, mean) in record.mean_light.iter().zip(table.mean_density[r]) {
            let shift = width * (f64::from(mean) + f64::from(light).log10());
            if calibrated && !(-MAX_SCALED_MEAN_SHIFT..=MAX_SCALED_MEAN_SHIFT).contains(&shift) {
                return None;
            }
            mean_shift[0] = mean_shift[0].min(shift);
            mean_shift[1] = mean_shift[1].max(shift);
        }
        for &correlation in &table.correlation[r][..16] {
            if calibrated && correlation < MIN_CORRELATION {
                return None;
            }
            min_correlation = min_correlation.min(correlation);
        }
    }

    // In each dimension only one of the two half-block-shifted layings can
    // straddle a seam. The sum of their normalized weight gains is at most
    // max(sqrt(4) + 1, sqrt(2) + sqrt(2)) = 3. The adjacent-level denominator
    // is at least sqrt(1 + rho), and fractional time adds at most sqrt(2).
    // Round the seam gain up to include Float32 arithmetic.
    let mut level_norm_squared = 1.0 + f64::from(min_correlation);
    if !calibrated {
        // Bound Float32 evaluation of kept * kLayings at the measured rho,
        // including negative correlations permitted by table construction
        // for widths outside the calibrated interval.
        level_norm_squared -= 8.0 * f64::from(f32::EPSILON);
    }
    let scale = f64::from(gain) / width * 3.012 * (2.0 / level_norm_squared).sqrt();
    // Reduced chroma mixes transmission ratios with nonnegative weights.
    // Its exact OD delta remains between the pre-projection global extrema.
    // The additional 0.002 D covers exp/log projection and adding the delta.
    Some([
        (((divisions * lower - mean_shift[1]) * scale - 0.002) as f32).next_down(),
        (((divisions * upper - mean_shift[0]) * scale + 0.002) as f32).next_up(),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::Assets;
    use crate::{film, route::ScanRoute};
    use super::super::Bounds;
    use std::path::Path;

    mod certificate;

    const TILE: usize = 256;
    const STRIDE: usize = TILE + 1;
    const PADDED_STRIDE: usize = STRIDE + 40;

    fn assets() -> Assets {
        Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"))
    }

    fn development(assets: &Assets) -> film::Development {
        film::Development::new(
            assets.film("kodak_portra_400").unwrap(),
            film::Params {
                gamma_factor: 1.0,
                layers_required: false,
                requested_route: ScanRoute::NegativeDirect,
            },
        )
        .unwrap()
    }

    fn upper_pad(d: f32) -> f32 {
        // Across a span of at most 64 D the Float32 span and reciprocal
        // roundings can extend the reconstructed upper node by less than this.
        (d + 0.00002).next_up()
    }

    fn check_colour(
        development: &film::Development,
        widths: [f32; 2],
        at: impl Fn(f32) -> [[f32; 3]; 2],
    ) {
        // Each endpoint light is affine in Colour. Its density is monotone
        // in an axis-specific direction. Check the union over each interval
        // to cover mixed-sign spectral corners between the endpoints.
        let partitions = (0..32)
            .map(|n| n as f32 / 32.0)
            .chain((5..=24).map(|n| 1.0 - 2.0_f32.powi(-n)).skip(1))
            .chain([1.0]);
        let mut previous = at(0.0);
        for colour in partitions.skip(1) {
            let current = at(colour);
            let lo = std::array::from_fn(|k| previous[0][k].min(current[0][k]).next_down());
            let hi = std::array::from_fn(|k| upper_pad(previous[1][k].max(current[1][k])));
            Bounds::checked_grain_v2(development, lo, hi, true).unwrap_or_else(|error| {
                panic!("widths {widths:?}, interval ending at Colour {colour}, box {lo:?} to {hi:?}: {error}")
            });
            previous = current;
        }
    }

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
                let delta = f64::from(tile[bottom + 1])
                    - f64::from(tile[bottom])
                    - f64::from(tile[top + 1])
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

    fn certify_bright_pair(
        tiles: [&[f32]; 2],
        means: [f64; 2],
        record: usize,
        level: usize,
        certificate: &Certificate,
    ) {
        let unpacked = tiles.map(periodic_prefix);
        let sat_max = tiles.map(|tile| tile.iter().map(|v| f64::from(v.abs())).fold(0.0, f64::max));
        let max_deviation = unpacked
            .each_ref()
            .map(|(_, [lo, hi])| lo.abs().max(hi.abs()));
        let mut prefix = vec![0.0; PADDED_STRIDE * PADDED_STRIDE];
        for (band, &(end, extrema)) in certificate.placement.iter().enumerate() {
            let loss = certificate.bright_deficits[band][record][level];
            if loss == 0 {
                continue;
            }
            let cap = [0, 1].map(|k| {
                means[k] * 10.0_f64.powf(-f64::from(extrema[record][0][level + k]) / 1000.0)
            });
            for (i, value) in prefix.iter_mut().enumerate() {
                *value = unpacked[0].0[i] / cap[0] + unpacked[1].0[i] / cap[1];
            }
            let (maximum, error) = if band == 0 {
                let maximum = (1..=TILE)
                    .flat_map(|y| (1..=TILE).map(move |x| (x, y)))
                    .map(|(x, y)| rectangle(&prefix, x, y, 1, 1))
                    .fold(f64::NEG_INFINITY, f64::max);
                let error = [0, 1].map(|k| {
                    32.0 * f64::EPSILON * sat_max[k]
                        + 0.5 * f64::from(f32::EPSILON) * (means[k] + max_deviation[k])
                });
                (maximum, error)
            } else {
                let a = f64::from(certificate.placement[band - 1].0) - 1.0 / 64.0;
                let b = f64::from(end) + 1.0 / 64.0;
                let error = [0, 1].map(|k| {
                    640.0 * 2.0_f64.powi(-24) * sat_max[k] / a.powi(2)
                        + 0.0005 * max_deviation[k] / a
                        + 3e-7
                });
                (band_extrema(&prefix, a, b)[1], error)
            };
            let sum = maximum + (means[0] + error[0]) / cap[0] + (means[1] + error[1]) / cap[1];
            // The geometric mean of the two light ratios is at most
            // their arithmetic mean, including the signed log error.
            let deficit = -2.0 * (sum / 2.0).log10() - 0.0001;
            assert!(
                deficit >= f64::from(loss) / 1000.0,
                "pair band ending at {end}, record {record}, level {level}: {deficit} below {loss} millidensity"
            );
        }
    }

    fn check_placement_certificate(stock: GrainV2Stock) {
        let bank = assets().grain_v2_bank(stock).unwrap();
        let certificate = certificate(stock);
        let levels = bank.records().iter().flat_map(|record| record.mean_light);
        for (index, (tile, mean_light)) in bank
            .sums()
            .as_chunks::<{ STRIDE * STRIDE }>()
            .0
            .iter()
            .zip(levels)
            .enumerate()
        {
            let (prefix, texels) = periodic_prefix(tile);
            let sat_max = tile
                .iter()
                .map(|value| f64::from(value.abs()))
                .fold(0.0, f64::max);
            let max_deviation = texels[0].abs().max(texels[1].abs());
            let mean = f64::from(mean_light);
            // The sub-texel sampler differences stored SAT words and
            // blends normalized overlaps in Float64, then rounds light
            // once to Float32 before the same logarithm.
            let subtexel_error = 32.0 * f64::EPSILON * sat_max
                + 0.5 * f64::from(f32::EPSILON) * (mean + max_deviation);
            let darkest = mean + texels[0] - subtexel_error;
            let lightest = mean + texels[1] + subtexel_error;
            assert!(darkest > 1e-9 && lightest.is_finite());
            assert!(-(lightest / mean).log10() - 0.00005 >= certificate.subtexel[0]);
            assert!(-(darkest / mean).log10() + 0.00005 <= certificate.subtexel[1]);
            for (band, &(end, extrema)) in certificate.placement.iter().enumerate() {
                let [darkest, lightest] = if band == 0 {
                    [darkest, lightest]
                } else {
                    let a = f64::from(certificate.placement[band - 1].0) - 1.0 / 64.0;
                    let b = f64::from(end) + 1.0 / 64.0;
                    let [lo, hi] = band_extrema(&prefix, a, b);
                    let error = 640.0 * 2.0_f64.powi(-24) * sat_max / a.powi(2)
                        + 0.0005 * max_deviation / a
                        + 3e-7;
                    [mean + lo - error, mean + hi + error]
                };
                assert!(darkest > 1e-9 && lightest.is_finite());
                let lower = -(lightest / mean).log10() - 0.00005;
                let upper = -(darkest / mean).log10() + 0.00005;
                let [lo, hi] = extrema[index / 17].map(|side| f64::from(side[index % 17]) / 1000.0);
                assert!(
                    lo <= lower && upper <= hi,
                    "placement band ending at {end}, tile {index}: {lower} to {upper} exceeds [{lo}, {hi}]"
                );
            }
            for quarter in 4..150 {
                let low = f64::from(quarter) / 4.0;
                let high = low + 0.25;
                // Float32 right-edge construction can move a side length
                // by an ulp even at the most distant guarded placement.
                let a = low - 1.0 / 64.0;
                let b = high + 1.0 / 64.0;
                let corners = rectangle_extrema(&prefix, a, a);
                let covered = (a / b).powi(2);
                // Any rectangle with sides in [a, b] contains the a-square
                // at its lower corner. Bound the remaining average with the
                // decoded texel extrema. 640 * u * max|SAT| bounds the four
                // Float32 wrapped bilinear corner sums and their differences.
                // The width term covers the local/placed area discrepancy.
                let error = 640.0 * 2.0_f64.powi(-24) * sat_max / a.powi(2)
                    + 0.0005 * max_deviation / a
                    + 3e-7;
                let darkest = mean + covered * corners[0] + (1.0 - covered) * texels[0] - error;
                let lightest = mean + covered * corners[1] + (1.0 - covered) * texels[1] + error;
                assert!(
                    darkest > 1e-9 && lightest.is_finite(),
                    "{low} {darkest} {lightest}"
                );
                let lower = (-((lightest / mean).log10()) - 0.00005) * high;
                let upper = (-((darkest / mean).log10()) + 0.00005) * high;
                let &(_, [certified_lower, certified_upper]) = certificate
                    .scaled
                    .iter()
                    .find(|&&(end, _)| high <= f64::from(end))
                    .unwrap();
                assert!(
                    lower >= certified_lower && upper <= certified_upper,
                    "footprint {low} to {high}, mean {mean}: {lower} to {upper}"
                );
            }
        }
        let tiles = bank.sums().as_chunks::<{ STRIDE * STRIDE }>().0;
        for (r, record) in bank.records().iter().enumerate() {
            for k in 0..16 {
                certify_bright_pair(
                    [&tiles[17 * r + k], &tiles[17 * r + k + 1]],
                    [
                        f64::from(record.mean_light[k]),
                        f64::from(record.mean_light[k + 1]),
                    ],
                    r,
                    k,
                    &certificate,
                );
            }
        }
    }

    #[test]
    fn continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Portra400);
    }

    #[test]
    fn gold_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Gold200);
    }

    #[test]
    fn ektar_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Ektar100);
    }

    #[test]
    fn c200_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::C200);
    }

    #[test]
    fn pro_400h_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Pro400H);
    }

    #[test]
    fn xtra_400_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Xtra400);
    }

    #[test]
    fn ultramax_400_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::UltraMax400);
    }

    #[test]
    fn verita_200d_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Verita200D);
    }

    #[test]
    fn vision3_250d_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Vision3_250D);
    }

    #[test]
    fn vision3_500t_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Vision3_500T);
    }

    #[test]
    fn provia_100f_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Provia100F);
    }

    #[test]
    fn ektachrome_100_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Ektachrome100);
    }

    #[test]
    fn kodachrome_64_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Kodachrome64);
    }

    #[test]
    fn velvia_100_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Velvia100);
    }

    #[test]
    fn vision3_50d_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Vision3_50D);
    }

    #[test]
    fn vision3_200t_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Vision3_200T);
    }

    #[test]
    fn portra_160_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Portra160);
    }

    #[test]
    fn portra_800_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Portra800);
    }

    #[test]
    fn portra_800_push1_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Portra800Push1);
    }

    #[test]
    fn portra_800_push2_continuous_footprint_certificate() {
        check_placement_certificate(GrainV2Stock::Portra800Push2);
    }

    #[test]
    fn adjacent_extrema_enclose_fractional_levels() {
        for a in [0.0, 0.031, 0.5, 0.9] {
            for b in [0.0, 0.05, 0.7, 0.8] {
                for rho in [0.25, 0.53, 0.7, 0.99999] {
                    for [low, high] in [[0.0, 0.5], [0.5, 1.0], [0.0, 1.0]] {
                        let bound = adjacent_extreme(a, b, rho, [low, high]);
                        for j in 0..=128 {
                            let t = low + (high - low) * f64::from(j) / 128.0;
                            let value = ((1.0 - t) * a + t * b)
                                / (1.0 - 2.0 * t * (1.0 - t) * (1.0 - rho)).sqrt();
                            assert!(value <= bound + 1e-14);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn high_gain_boxes_cover_footprint_band_edges() {
        let assets = assets();
        let bank = assets.grain_v2_bank(GrainV2Stock::Portra400).unwrap();
        let development = development(&assets);
        let maximum = Bounds::grain_v2_clean_maximum(&development);
        let review = 1.953_125_f32;
        let bright_probe = 1.117_187_5_f32;
        let widths =
            [
                MIN_PROXY_SAMPLE_FOOTPRINT,
                0.25,
                0.5,
                f32::from_bits(0x3f39_6900),
                bright_probe.next_down(),
                bright_probe,
                bright_probe.next_up(),
                review.next_down(),
                review,
                review.next_up(),
                CALIBRATED_MAX_FOOTPRINT.next_down(),
                CALIBRATED_MAX_FOOTPRINT,
                CALIBRATED_MAX_FOOTPRINT.next_up(),
                SINGLE_WRAP_MAX_FOOTPRINT.next_down(),
                SINGLE_WRAP_MAX_FOOTPRINT,
                SINGLE_WRAP_MAX_FOOTPRINT.next_up(),
                256.0_f32.next_down(),
                256.0,
                256.0_f32.next_up(),
                MAX_FOOTPRINT,
            ]
            .into_iter()
            .chain([3840.0, 4832.0].into_iter().flat_map(|pixels| {
                [8.0_f32, 11.66].map(|mm| (f64::from(mm) * 2000.0 / pixels) as f32)
            }))
            .chain(
                placement_extrema::BANDS
                    .iter()
                    .flat_map(|&(end, _)| [end.next_down(), end, end.next_up()]),
            );
        for width in widths {
            let table = assets.grain_v2_table(&bank, width).unwrap();
            let [lower, upper] = allowances(&bank, &table, 16.0).unwrap();
            let original_hi = maximum.map(|d| upper_pad((d + upper).next_up()));
            if Bounds::checked_grain_v2(&development, [lower; 3], original_hi, false).is_ok() {
                continue;
            }
            let projection = projection_range(&bank, &table, 16.0, maximum, true).unwrap();
            check_colour(&development, [width; 2], |colour| {
                projection.densities(colour)
            });
        }
    }

    #[test]
    fn calibration_intervals_enclose_executed_words_and_signed_guards() {
        let assets = assets();
        let bank = assets.grain_v2_bank(GrainV2Stock::Portra400).unwrap();
        let development = development(&assets);
        assert!(bank.sums().iter().all(|s| s.abs() < 400.0));
        for (first, steps) in [
            (MIN_PROXY_SAMPLE_FOOTPRINT, 512),
            (f32::from_bits(1.0_f32.to_bits() - 128), 127),
            (1.0, 128),
            (1.117_187_5, 256),
            (f32::from_bits(1.5_f32.to_bits() - 256), 256),
            (1.5_f32.next_up(), 512),
            (1.953_125, 1024),
            (3.311_258_3, 512),
            (4.826_159, 256),
            (6.072_916_5, 256),
            (f32::from_bits(10.0_f32.to_bits() - 128), 128),
        ] {
            let last = f32::from_bits(first.to_bits() + steps);
            // The endpoint widths must select the same placement band.
            let band = |width| {
                if width < 1.0 {
                    0
                } else {
                    placement_extrema::BANDS[1..]
                        .iter()
                        .position(|&(end, _)| width <= end)
                        .unwrap()
                        + 1
                }
            };
            assert_eq!(band(first), band(last));
            let bounds = calibration_interval::normalize(&bank, first, last);
            for width in [first, f32::from_bits(first.to_bits() + steps / 2), last] {
                let actual = assets.grain_v2_table(&bank, width).unwrap();
                for (r, record) in bank.records().iter().enumerate() {
                    for k in 0..17 {
                        let [lo, hi] = bounds.mean.map(|side| side[r][k]);
                        assert!((lo..=hi).contains(&actual.mean_density[r][k]));
                        assert!(bounds.correlation[r][k] <= actual.correlation[r][k]);
                        if first >= 1.0 {
                            for mean in [lo, hi] {
                                let shift =
                                    f64::from(mean) + f64::from(record.mean_light[k]).log10();
                                assert!(shift.abs() * f64::from(last) <= MAX_SCALED_MEAN_SHIFT);
                            }
                            assert!(bounds.correlation[r][k] >= MIN_CORRELATION);
                        } else {
                            assert!(bounds.correlation[r][k] > -0.9997);
                        }
                    }
                }
            }

            certificate::check_calibration_interval(&assets, &bank, &development, first, last);
        }
        certificate::run(&assets, &bank, &development);
    }

    #[test]
    fn retained_calibrated_guards_follow_from_the_normalization_limits() {
        let assets = assets();
        let development = development(&assets);
        let maximum = Bounds::grain_v2_clean_maximum(&development);
        let mut start = 10.0;
        for &(end, [lower, upper]) in &SCALED_DELTAS[5..] {
            let scale = 16.0 * 3.012 * (2.0 / (1.0 + f64::from(MIN_CORRELATION))).sqrt() / start;
            let lo = (((lower - MAX_SCALED_MEAN_SHIFT) * scale - 0.002) as f32).next_down();
            let hi = (((upper + MAX_SCALED_MEAN_SHIFT) * scale + 0.002) as f32).next_up();
            Bounds::checked_grain_v2(
                &development,
                [lo; 3],
                maximum.map(|d| upper_pad((d + hi).next_up())),
                false,
            )
            .unwrap_or_else(|error| panic!("widths {start} to {end}: {error}"));
            start = f64::from(end);
        }
    }

    #[test]
    fn whole_period_tables_clear_the_retained_guards() {
        let assets = assets();
        let bank = assets.grain_v2_bank(GrainV2Stock::Portra400).unwrap();
        let development = development(&assets);
        let mut table = (*assets.grain_v2_table(&bank, TILE as f32).unwrap()).clone();
        let tiles = bank.sums().as_chunks::<{ STRIDE * STRIDE }>().0;
        assert!(bank.sums().iter().all(|s| s.abs() < 400.0));
        for (r, record) in bank.records().iter().enumerate() {
            for (k, &mean) in record.mean_light.iter().enumerate() {
                let complete = f64::from(tiles[17 * r + k][STRIDE * STRIDE - 1]);
                let light = f64::from(mean) + complete / (TILE * TILE) as f64;
                // A square of n whole periods has integral nÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â² times the
                // last SAT word for every placement. Each of the four
                // prefixes is bounded by 400*(n+1)ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â² and uses exact integer
                // coordinates here. With n>=1 the Float64 arithmetic
                // error divided by nÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â²*256ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â², plus the light addition, is
                // below 1e-12. Both ends round to the same light word.
                let [lo, hi] = [(light - 1e-12) as f32, (light + 1e-12) as f32];
                assert_eq!(lo.to_bits(), hi.to_bits());
                assert_eq!((-f64::from(lo).log10()) as f32, table.mean_density[r][k]);
                assert_eq!(table.correlation[r][k], 1.0);
            }
        }
        // The wide calibration centers its reduction on the first sample,
        // so uniform light gives exactly zero variance at every whole period.
        for width in (TILE..=MAX_FOOTPRINT as usize).step_by(TILE) {
            table.footprint = width as f32;
            let allowance = allowances(&bank, &table, 16.0).unwrap();
            Bounds::grain_v2(&development, allowance)
                .unwrap_or_else(|error| panic!("whole period {width}: {error}"));
        }
    }

    #[test]
    fn periodic_allowance_covers_the_frozen_bank_and_normalization_floor() {
        let assets = assets();
        let bank = assets.grain_v2_bank(GrainV2Stock::Portra400).unwrap();
        let development = development(&assets);
        let tiles = bank.sums().as_chunks::<{ STRIDE * STRIDE }>().0;
        let mut stripe_limit = 0.0_f64;
        let mut corner_limit = 0.0_f64;
        for (tile, mean) in tiles
            .iter()
            .zip(bank.records().iter().flat_map(|record| record.mean_light))
        {
            assert_eq!(tile[STRIDE * STRIDE - 1], 0.0);
            let range = |line: &[f32]| {
                let bounds = line.iter().fold([0.0_f64, 0.0], |[lo, hi], &word| {
                    [lo.min(f64::from(word)), hi.max(f64::from(word))]
                });
                bounds[1] - bounds[0]
            };
            let row = &tile[TILE * STRIDE..];
            let column: [f32; STRIDE] = std::array::from_fn(|row| tile[row * STRIDE + TILE]);
            let stripe = range(row) + range(&column);
            let prefix = tile
                .iter()
                .map(|&word| f64::from(word).abs())
                .fold(0.0, f64::max);
            // Each residual stripe is an edge-prefix difference. A
            // wrapped corner adds at most one difference per axis to
            // its four interior prefixes.
            stripe_limit = stripe_limit.max(stripe / f64::from(mean));
            corner_limit = corner_limit.max((4.0 * prefix + stripe) / f64::from(mean));
        }
        assert!(stripe_limit <= PERIODIC_STRIP_LIMIT);
        assert!(corner_limit <= PERIODIC_CORNER_LIMIT);

        let width = PERIODIC_ALLOWANCE_MIN_FOOTPRINT as f32;
        let measured = assets.grain_v2_table(&bank, width).unwrap();
        let retained =
            Bounds::grain_v2(&development, allowances(&bank, &measured, 16.0).unwrap()).unwrap();
        let selected = Bounds::for_grain_v2(&development, &bank, &measured, 16.0, 1.0).unwrap();
        assert_eq!(retained.hash(), selected.hash());

        let mut worst = (*measured).clone();
        // The production table accepts correlations strictly above this
        // floor. This synthetic table only exercises the enclosure limit.
        worst.correlation = [[(-0.9997_f32).next_up(); 17]; 3];
        let original = Bounds::grain_v2(&development, allowances(&bank, &worst, 16.0).unwrap());
        assert!(matches!(
            original,
            Err(film::density::Error::FilmProjectionSpan)
        ));
        let expected = Bounds::grain_v2(
            &development,
            periodic_allowances(GrainV2Stock::Portra400, &worst, 16.0).unwrap(),
        )
        .unwrap();
        for colour in [0.0, 0.5, 1.0] {
            let fallback = Bounds::for_grain_v2(&development, &bank, &worst, 16.0, colour).unwrap();
            assert_eq!(fallback.hash(), expected.hash());
        }
        worst.footprint = SINGLE_WRAP_MAX_FOOTPRINT;
        assert!(periodic_allowances(GrainV2Stock::Portra400, &worst, 16.0).is_none());
    }

    #[test]
    fn retained_periodic_guards_cover_the_bounded_table_statistics() {
        let assets = assets();
        let development = development(&assets);
        let maximum = Bounds::grain_v2_clean_maximum(&development);
        // The ratio w / ceil(w / 37.5) exceeds 28 for w > 255,
        // so only the final scaled band can contribute.
        let piece = 1.0 / (1.0 / 37.5 + 1.0 / 255.0);
        let scale = 16.0 * 3.012 * (2.0 / (0.25 - 8.0 * f64::from(f32::EPSILON))).sqrt();
        let [scaled_lower, scaled_upper] = SCALED_DELTAS.last().unwrap().1;
        let lower = (((scaled_lower / piece - 0.005) * scale - 0.002) as f32).next_down();
        let upper = (((scaled_upper / piece + 0.005) * scale + 0.002) as f32).next_up();
        Bounds::checked_grain_v2(
            &development,
            [lower; 3],
            maximum.map(|d| upper_pad((d + upper).next_up())),
            false,
        )
        .unwrap();
        Bounds::grain_v2(&development, [-20.5, 20.5]).unwrap();
    }

    #[test]
    fn computed_normalizers_cover_preview_footprints() {
        let assets = assets();
        let bank = assets.grain_v2_bank(GrainV2Stock::Portra400).unwrap();
        let geometries = [302, 604, 1208, 1920, 2416, 3840, 4832, 7418];
        let sizes = [0.5, 1.0, 4.0];
        let widths = geometries.into_iter().flat_map(|long_edge| {
            sizes.map(|size| (36_000.0 / f64::from(long_edge) / size) as f32)
        });
        let film_formats = [
            8.0, 11.66, 19.125, 21.95, 24.89, 25.0, 35.0, 37.72, 48.5, 56.0, 70.0, 70.4, 120.0,
        ]
        .into_iter()
        .flat_map(|mm| sizes.map(|size| (f64::from(mm as f32) * 1000.0 / 4832.0 / size) as f32));
        for width in (1..=150)
            .map(|quarter| quarter as f32 / 4.0)
            .chain([
                MIN_PROXY_SAMPLE_FOOTPRINT,
                MIN_PROXY_SAMPLE_FOOTPRINT.next_up(),
                MIN_RENDERED_FOOTPRINT.next_down(),
                MIN_RENDERED_FOOTPRINT.next_up(),
                1.0_f32.next_down(),
                1.0_f32.next_up(),
                CALIBRATED_MAX_FOOTPRINT.next_down(),
                CALIBRATED_MAX_FOOTPRINT.next_up(),
                128.0,
                SINGLE_WRAP_MAX_FOOTPRINT.next_down(),
                SINGLE_WRAP_MAX_FOOTPRINT,
                SINGLE_WRAP_MAX_FOOTPRINT.next_up(),
                256.0_f32.next_down(),
                256.0,
                256.0_f32.next_up(),
                512.0,
                (36_000.0 / 92.0) as f32,
                (240_000.0 / 92.0) as f32,
                MAX_FOOTPRINT.next_down(),
                MAX_FOOTPRINT,
            ])
            .chain(widths)
            .chain(film_formats)
        {
            let table = assets.grain_v2_table(&bank, width).unwrap();
            let [lower, upper] =
                allowances(&bank, &table, 16.0).unwrap_or_else(|| panic!("footprint {width}"));
            assert!(lower.is_finite() && upper.is_finite() && lower < 0.0 && upper > 0.0);
        }
    }
}
