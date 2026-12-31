//! Explicit, finite search on actual prepared tables. No search limit runs
//! during profile loading. Emit only the worst input pair per development
//! and its submitted bytes for a separate CUDA replay.
use super::{Params, Recipe, Tables, capture_defaults};
use crate::assets::Assets;
use crate::film::{self, Development, Processing};
use crate::profile::{FilmProfile, Polarity, load_film_source};
use crate::route::ScanRoute;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

const SEED: u64 = 11;
const LIMIT: f64 = 0.0001;

struct Draw(u64);

impl Draw {
    fn index(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as usize % n
    }
}

fn bracket<T: Copy + Into<f64>>(axis: &[T], p: f64) -> (usize, usize, f32) {
    let high = axis.partition_point(|&x| x.into() <= p);
    let low = high.saturating_sub(1);
    let high = high.min(axis.len() - 1);
    if low == high {
        return (low, high, 0.0);
    }
    let left = axis[low].into();
    let delta = axis[high].into() - left;
    let gap = delta as f32;
    let fraction = if gap.is_normal() {
        (p - left) as f32 / gap
    } else {
        ((p - left) / delta) as f32
    };
    (low, high, fraction)
}

fn interpolate((a, b, f): (usize, usize, f32), value: impl Fn(usize) -> f32) -> f32 {
    if f == 1.0 {
        value(b)
    } else {
        f.mul_add(value(b) - value(a), value(a))
    }
}

struct Search<'a> {
    film: &'a Development,
    gamma: f32,
    tables: &'a Tables,
    channel: usize,
}

impl Search<'_> {
    fn mix(&self, graded: [f32; 3]) -> f32 {
        let terms: [f32; 3] = std::array::from_fn(|i| {
            let at = bracket(self.film.log_exposure(), f64::from(graded[i]));
            interpolate(at, |p| self.tables.shares[i][p]) * self.tables.weights[i][self.channel]
        });
        (terms[0] + terms[1]) + terms[2]
    }

    fn hold(&self, share: f32) -> f64 {
        let offset = f64::from(share.clamp(0.0, 1.0)) * 4096.0;
        let i = (offset as usize).min(4095);
        let table = &self.tables.hold[self.channel];
        table[i] + (offset - i as f64) * (table[i + 1] - table[i])
    }

    fn position(&self, x: f32) -> f64 {
        let scale = &self.tables.scale[self.channel];
        let (a, b, f) = bracket(self.film.log_exposure(), f64::from(x));
        if f == 1.0 {
            scale[b]
        } else {
            f64::from(f).mul_add(scale[b] - scale[a], scale[a])
        }
    }

    fn density(&self, raw: [f32; 3]) -> f32 {
        let x = raw.map(|v| v * self.gamma);
        let c = self.channel;
        let change = self.hold(self.mix([x[c]; 3])) - self.hold(self.mix(x));
        let at = if change == 0.0 {
            bracket(self.film.log_exposure(), f64::from(x[c]))
        } else {
            bracket(&self.tables.scale[c], self.position(x[c]) + change)
        };
        let result = interpolate(at, |p| self.film.normalized_curves_cmy()[p][c]);
        assert!(result.is_finite());
        result
    }

    // Aim at the steepest final interval. Invert the hold, then solve
    // for the common share needed from the two other layers.
    fn aimed(&self) -> Vec<[f32; 3]> {
        let j = self.channel;
        let axis = self.film.log_exposure();
        let scale = &self.tables.scale[j];
        let density = self.film.normalized_curves_cmy();
        let slope = |i: usize| {
            f64::from((density[i + 1][j] - density[i][j]).abs()) / (scale[i + 1] - scale[i])
        };
        let steep = (0..axis.len() - 1)
            .max_by(|&a, &b| slope(a).total_cmp(&slope(b)))
            .unwrap();
        let target = (scale[steep] + scale[steep + 1]) / 2.0;
        let weight = f64::from(self.tables.weights[j][j]);
        let hold = &self.tables.hold[j];
        let mut points = Vec::new();
        for (i, &x) in axis.iter().enumerate() {
            let h = scale[i] + self.hold(self.mix([x; 3])) - target;
            if !(0.0..hold[4096]).contains(&h) || weight >= 1.0 {
                continue;
            }
            let (cell, _, f) = bracket(hold, h);
            let held = (cell as f64 + f64::from(f)) / 4096.0;
            let share = (held - weight * f64::from(self.tables.shares[j][i])) / (1.0 - weight);
            if (0.0..=1.0).contains(&share) {
                points.push(std::array::from_fn(|k| {
                    let light = if k == j {
                        x
                    } else {
                        interpolate(bracket(&self.tables.shares[k], share), |p| axis[p])
                    };
                    light / self.gamma
                }));
            }
        }
        points
    }
}

fn settings(amount: f64, multiplier: f64) -> Vec<(f64, Params)> {
    let mut stock = capture_defaults(true, true);
    stock.amount = amount;
    stock.inhibition_same_layer = multiplier;
    stock.inhibition_interlayer = multiplier;
    let mut result = vec![(1.0, stock)];
    for (gamma, amount) in [
        (0.05, 0.5),
        (0.25, 1.0),
        (1.0, 1.2),
        (1.25, 1.5),
        (1.5, 1.0),
        (1.5, 1.5),
        (2., 2.),
    ] {
        let mut p = capture_defaults(true, true);
        p.amount = amount;
        result.push((gamma, p));
    }
    for k in [0.1, 0.3, 1., 10., f64::from(f32::MAX)] {
        for kind in 0..5 {
            let mut p = capture_defaults(true, kind < 2);
            p.langmuir_receiver_k_rgb = [k; 3];
            p.langmuir_donor_k_rgb = [k; 3];
            p.amount = 2.;
            p.inhibition_same_layer = if kind == 0 { 1. } else { 2. };
            p.inhibition_interlayer = p.inhibition_same_layer;
            p.gamma_same_layer_rgb = [if kind == 4 { 0. } else { 4. }; 3];
            let across = [if kind == 3 { 0. } else { 4. }; 2];
            p.gamma_interlayer_r_to_gb = across;
            p.gamma_interlayer_g_to_rb = across;
            p.gamma_interlayer_b_to_rg = across;
            result.push((4., p));
        }
    }
    result
}

fn floats(values: &[f32]) -> String {
    let mut words = String::new();
    for x in values {
        write!(words, "{:08x}", x.to_bits()).unwrap();
    }
    words
}

fn doubles(values: &[f64]) -> String {
    let mut words = String::new();
    for x in values {
        write!(words, "{:016x}", x.to_bits()).unwrap();
    }
    words
}

fn evaluate(name: &str, film: &Development, controls: &[(f64, Params)]) -> Value {
    let mut draw = Draw(SEED);
    let slide = film.polarity() == Polarity::Positive;
    let axis = film.log_exposure();
    let mut worst = f64::NEG_INFINITY;
    let mut pair = [[0.0; 3]; 2];
    let mut choice = (0, 0);
    let mut count = 0u64;
    let mut aimed = 0u64;
    for (index, &(gamma, params)) in controls.iter().enumerate() {
        let recipe = Recipe::new(film, params, gamma).unwrap();
        let tables = recipe.tables().unwrap();
        let gamma = gamma as f32;
        for channel in 0..3 {
            let search = Search {
                film,
                gamma,
                tables,
                channel,
            };
            let targets = search.aimed();
            for point in 0..4096 {
                let mut a = if point % 2 == 0 && !targets.is_empty() {
                    aimed += 1;
                    targets[draw.index(targets.len())]
                } else {
                    std::array::from_fn(|_| axis[draw.index(axis.len())] / gamma)
                };
                for v in &mut a {
                    let step = v.abs().next_up() - v.abs();
                    *v += step * (draw.index(19) as f32 - 9.0);
                }
                let mut b = a;
                for _ in 0..=draw.index(24) {
                    b[channel] = b[channel].next_up();
                }
                let distance = f64::from(b[channel]) - f64::from(a[channel]);
                let graded = f64::from(b[channel] * gamma) - f64::from(a[channel] * gamma);
                if graded == 0.0 {
                    continue;
                }
                for k in 0..3 {
                    if k != channel {
                        let factor = draw.index(3) as f64;
                        b[k] = (f64::from(a[k]) + distance * factor) as f32;
                        // Require protection on both the raw and graded pair.
                        while b[k] > a[k]
                            && (f64::from(b[k]) - f64::from(a[k]) > 2. * distance
                                || f64::from(b[k] * gamma) - f64::from(a[k] * gamma) > 2. * graded)
                        {
                            b[k] = b[k].next_down();
                        }
                    }
                }
                let delta = f64::from(search.density(b)) - f64::from(search.density(a));
                let error = if slide { delta } else { -delta };
                count += 1;
                if error > worst {
                    worst = error;
                    choice = (index, channel);
                    pair = [a, b];
                }
            }
        }
    }
    let (index, channel) = choice;
    let (gamma, params) = controls[index];
    let recipe = Recipe::new(film, params, gamma).unwrap();
    let t = recipe.tables().unwrap();
    println!(
        "{name} pairs={count} aimed_candidates={aimed} setting={index} gamma={gamma} amount={} receiver={channel} wrong_way={worst:.12} raw={pair:?}",
        params.amount
    );
    json!({
        "name": name, "slide": slide, "index": index, "channel": channel, "gamma": gamma,
        "pair": pair.map(|x| floats(&x)), "pairs": count, "worst": worst,
        "axis": floats(axis), "normalized": floats(film.normalized_curves_cmy().as_flattened()),
        "weights": floats(t.weights.as_flattened()),
        "shares": t.shares.each_ref().map(|x| floats(x)),
        "scale": t.scale.each_ref().map(|x| doubles(x)),
        "hold": t.hold.each_ref().map(|x| doubles(x)),
    })
}

#[test]
#[ignore = "explicit rounding study with FJ_DIR_STUDY output and optional FJ_DIR_PROFILES inputs"]
fn protected_moves() {
    let path = std::env::var_os("FJ_DIR_STUDY").unwrap();
    let mut output = std::io::BufWriter::new(std::fs::File::create_new(path).unwrap());
    let mut largest = 0.0_f64;
    let mut total = 0_u64;
    let mut visits = 0;
    let mut run =
        |name: &str, profile: Arc<FilmProfile>, stops: f64, amount: f64, multiplier: f64| {
            let requested_route = match profile.info().polarity() {
                Polarity::Positive => ScanRoute::PositiveDirect,
                Polarity::Negative => ScanRoute::NegativeDirect,
            };
            let film = Development::with_processing(
                profile,
                film::Params {
                    gamma_factor: 1.0,
                    layers_required: false,
                    requested_route,
                },
                Processing::new(stops).unwrap().with_link(false),
            )
            .unwrap();
            let witness = evaluate(name, &film, &settings(amount, multiplier));
            largest = largest.max(witness["worst"].as_f64().unwrap());
            total += witness["pairs"].as_u64().unwrap();
            visits += 1;
            writeln!(output, "{witness}").unwrap();
        };
    if let Some(paths) = std::env::var_os("FJ_DIR_PROFILES") {
        for path in std::env::split_paths(&paths) {
            let profile = FilmProfile::new(load_film_source(&path).unwrap()).unwrap();
            run(
                path.file_stem().unwrap().to_str().unwrap(),
                Arc::new(profile),
                0.,
                1.,
                1.,
            );
        }
    } else {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let assets = Assets::new(root.join("Resources"));
        let read = |file: &str| -> Value {
            let input = std::fs::read(root.join("tests/dir/reference").join(file)).unwrap();
            serde_json::from_slice(&input).unwrap()
        };
        for row in read("curves.json").as_array().unwrap() {
            let stock = row["stock"].as_str().unwrap();
            let stops =
                f64::from_bits(u64::from_str_radix(row["stops"].as_str().unwrap(), 16).unwrap());
            run(
                &format!("{stock}/{stops}"),
                assets.film(stock).unwrap(),
                stops,
                1.,
                1.,
            );
        }
        for (i, row) in read("reversals.json")["cases"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let stock = row["stock"].as_str().unwrap();
            let stops = row["hundredths"].as_i64().unwrap() as f64 / 100.;
            let amount =
                f32::from_bits(u32::from_str_radix(row["amount"].as_str().unwrap(), 16).unwrap());
            run(
                &format!("pr5-{i}/{stock}/{stops}"),
                assets.film(stock).unwrap(),
                stops,
                f64::from(amount),
                row["multiplier"].as_f64().unwrap(),
            );
        }
        assert_eq!(visits, 109);
    }
    output.flush().unwrap();
    println!("seed={SEED} visits={visits} pairs={total} largest={largest:.12}");
    assert!(visits > 0 && total > 0 && largest <= LIMIT);
}
