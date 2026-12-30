use super::compounding::{Settings, Tables};
use super::spread::{self, Filter, Input, Plan};
use super::starts::{self, Request};
use super::test_support::{Finish, force};
use crate::assets::Assets;
use crate::film::{Development, Params, Processing};
use crate::frame::Domain;
use crate::hash;
use crate::route::ScanRoute;
use serde_json::Value;
use std::path::Path;

fn reference(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/dir/reference")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn words(v: &Value) -> Vec<f32> {
    let text = v.as_str().unwrap();
    assert_eq!(text.len() % 8, 0);
    (0..text.len())
        .step_by(8)
        .map(|i| f32::from_bits(u32::from_str_radix(&text[i..i + 8], 16).unwrap()))
        .collect()
}

fn check_words(values: &[f32], v: &Value) {
    let expected = words(v);
    assert_eq!(values.len(), expected.len());
    for (i, (a, b)) in values.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "float {i}");
    }
}

fn doubles(v: &Value) -> Vec<f64> {
    let text = v.as_str().unwrap();
    assert_eq!(text.len() % 16, 0);
    (0..text.len())
        .step_by(16)
        .map(|i| f64::from_bits(u64::from_str_radix(&text[i..i + 16], 16).unwrap()))
        .collect()
}

fn check_doubles(values: &[f64], v: &Value) {
    let expected = doubles(v);
    assert_eq!(values.len(), expected.len());
    for (i, (a, b)) in values.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "double {i}: {a} versus {b}");
    }
}

fn check_digest(values: &[f64], v: &Value) {
    let mut digest = hash::FNV_OFFSET;
    for value in values {
        hash::update_bytes(&mut digest, &value.to_le_bytes());
    }
    assert_eq!(format!("{digest:016x}"), v.as_str().unwrap());
}

fn check_tables(tables: &Tables, expected: &Value) {
    assert!(tables.hash > 1);
    check_words(tables.weights.as_flattened(), &expected["weights"]);
    for i in 0..3 {
        check_words(&tables.shares[i], &expected["shares"][i]);
        let hold = &tables.hold[i];
        assert_eq!(hold.len(), 4097);
        assert_eq!(hold[0], 0.0);
        assert!(hold.iter().all(|v| v.is_finite()));
        assert!(hold.windows(2).all(|p| p[0] <= p[1]));
        check_digest(hold, &expected["hold_digest"][i]);
        if let Some(full) = expected.get("hold") {
            check_doubles(hold, &full[i]);
        }
        let scale = &tables.scale[i];
        let independent = doubles(&expected["scale"][i]);
        assert_eq!(scale.len(), independent.len());
        for (pair, reference) in scale.windows(2).zip(independent.windows(2)) {
            assert!(pair[0] <= pair[1]);
            assert_eq!(pair[0] == pair[1], reference[0] == reference[1]);
        }
        for (k, (&a, b)) in scale.iter().zip(independent).enumerate() {
            assert!((a - b).abs() <= 1e-14, "receiver {i} scale[{k}] {a} vs {b}");
        }
    }
}

fn stock_settings(record: &Value) -> Settings {
    Settings {
        enabled: true,
        gamma: 1.0,
        amount: 1.0,
        same: 1.0,
        inter: 1.0,
        strengths: serde_json::from_value(record["strengths"].clone()).unwrap(),
        knee: [1.0; 3],
    }
}

fn develop(assets: &Assets, stock: &str, stops: f64, route: ScanRoute) -> Development {
    Development::with_processing(
        assets.film(stock).unwrap(),
        Params {
            gamma_factor: 1.0,
            layers_required: true,
            requested_route: route,
        },
        Processing::new(stops).unwrap().with_link(false),
    )
    .unwrap()
}

fn assets() -> Assets {
    Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"))
}

#[test]
fn post_development_tables() {
    let assets = assets();
    let records = reference("curves.json");
    let expected = reference("activation.json");
    let records = records.as_array().unwrap();
    assert_eq!(records.len(), 88);
    assert_eq!(expected["stock"].as_array().unwrap().len(), records.len());
    for (i, r) in records.iter().enumerate() {
        let stops = f64::from_bits(u64::from_str_radix(r["stops"].as_str().unwrap(), 16).unwrap());
        let route = if r["positive"].as_bool().unwrap() {
            ScanRoute::PositiveDirect
        } else {
            ScanRoute::NegativeDirect
        };
        let film = develop(&assets, r["stock"].as_str().unwrap(), stops, route);
        let tables = Tables::new(&film, stock_settings(r)).unwrap().unwrap();
        let recipe = super::Recipe::new(&film, super::capture_defaults(true, true), 1.0).unwrap();
        assert_eq!(recipe.tables(), Some(&tables));
        check_tables(recipe.tables().unwrap(), &expected["stock"][i]);
    }
}

fn reversal(
    index: usize,
    stock: &str,
    hundredths: i32,
    multiplier: f64,
    amount: u32,
    channel: usize,
    knot: usize,
) {
    let records = reference("curves.json");
    let inputs = reference("reversals.json");
    let expected = reference("activation.json");
    let row = &inputs["cases"][index];
    assert_eq!(row["stock"], stock);
    assert_eq!(row["hundredths"], hundredths);
    assert_eq!(row["multiplier"], multiplier);
    assert_eq!(row["amount"], format!("{amount:08x}"));
    assert_eq!(row["channel"], channel);
    assert_eq!(row["knot"], knot);
    let curve = row["curve"].as_u64().unwrap() as usize;
    let base = records
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["stock"] == stock && r["stops"] == "0000000000000000")
        .unwrap();
    let settings = Settings {
        amount: f64::from(f32::from_bits(amount)),
        same: multiplier,
        inter: multiplier,
        ..stock_settings(base)
    };
    let assets = assets();
    let mut direct = None;
    for route in [ScanRoute::NegativeDirect, ScanRoute::NegativePrint] {
        let film = develop(&assets, stock, f64::from(hundredths) / 100.0, route);
        assert_eq!(film.log_exposure().len(), 256);
        for (x, word) in film
            .log_exposure()
            .iter()
            .zip(base["axis"].as_array().unwrap())
        {
            assert_eq!(format!("{:08x}", x.to_bits()), *word);
        }
        check_words(
            film.normalized_curves_cmy().as_flattened(),
            &inputs["normalized"][curve],
        );
        let t = Tables::new(&film, settings).unwrap().unwrap();
        let mut controls = super::capture_defaults(true, true);
        controls.amount = settings.amount;
        controls.inhibition_same_layer = multiplier;
        controls.inhibition_interlayer = multiplier;
        let recipe = super::Recipe::new(&film, controls, 1.0).unwrap();
        assert_eq!(recipe.tables(), Some(&t));
        check_tables(recipe.tables().unwrap(), &expected["reversals"][index]);
        assert!(t.scale[channel][knot + 1] > t.scale[channel][knot]);
        assert!(t.hold[channel][4096] > 0.0);
        if let Some(key) = direct {
            assert_eq!(key, t.hash);
        }
        direct = Some(t.hash);
    }
}

macro_rules! reversal_cases {
    ($( $name:ident: $index:literal, $stock:literal, $stops:expr, $mult:literal, $amount:literal, $channel:literal, $knot:literal; )*) => {$(
        #[test]
        fn $name() {
            reversal($index, $stock, $stops, $mult, $amount, $channel, $knot);
        }
    )*};
}

reversal_cases! {
    reversal_01_vision3_50d: 0, "kodak_vision3_50d", 85, 1.0, 0x3f9bf665, 1, 69;
    reversal_02_vision3_250d: 1, "kodak_vision3_250d", 147, 1.0, 0x3fb3fbd3, 1, 76;
    reversal_03_vision3_500t: 2, "kodak_vision3_500t", 94, 1.0, 0x3fcb94ae, 2, 75;
    reversal_04_portra_800: 3, "kodak_portra_800", -99, 1.0, 0x3fe0f319, 1, 79;
    reversal_05_vision3_250d: 4, "kodak_vision3_250d", 147, 1.2, 0x3f95fc83, 1, 76;
    reversal_06_vision3_500t: 5, "kodak_vision3_500t", 102, 1.0, 0x3fc9ccf9, 2, 75;
    reversal_07_vision3_500t: 6, "kodak_vision3_500t", 108, 1.0, 0x3fc81be1, 2, 75;
    reversal_08_vision3_500t: 7, "kodak_vision3_500t", 111, 1.0, 0x3fc74b44, 2, 75;
    reversal_09_vision3_500t: 8, "kodak_vision3_500t", 118, 1.0, 0x3fc577bc, 2, 75;
    reversal_10_vision3_500t: 9, "kodak_vision3_500t", 94, 1.2, 0x3fa9a691, 2, 75;
    reversal_11_vision3_500t: 10, "kodak_vision3_500t", 101, 1.2, 0x3fa868bf, 2, 75;
    reversal_12_vision3_500t: 11, "kodak_vision3_500t", 111, 1.2, 0x3fa6140e, 2, 75;
    reversal_13_vision3_500t: 12, "kodak_vision3_500t", 113, 1.2, 0x3fa5a27c, 2, 75;
    reversal_14_vision3_500t: 13, "kodak_vision3_500t", 115, 1.2, 0x3fa532c1, 2, 75;
    reversal_15_vision3_500t: 14, "kodak_vision3_500t", 118, 1.2, 0x3fa48e72, 2, 75;
    reversal_16_portra_800: 15, "kodak_portra_800", -66, 1.0, 0x3fd3e2e3, 1, 77;
    reversal_17_portra_800: 16, "kodak_portra_800", 43, 1.0, 0x3fb22174, 1, 79;
    reversal_18_portra_800: 17, "kodak_portra_800", 46, 1.0, 0x3fb15252, 1, 79;
    reversal_19_portra_800: 18, "kodak_portra_800", -99, 1.2, 0x3fbb753f, 1, 79;
    reversal_20_portra_800: 19, "kodak_portra_800", 41, 1.2, 0x3f94e105, 1, 78;
    reversal_21_portra_800: 20, "kodak_portra_800", 43, 1.2, 0x3f947133, 1, 79;
}

#[test]
fn custom_controls_idle_receivers_and_overflow() {
    let expected = reference("activation.json");
    let cases = expected["custom"].as_array().unwrap();
    assert_eq!(cases.len(), 5);
    for row in cases {
        let axis = words(&row["axis"]);
        let flat = words(&row["normalized"]);
        let settings = Settings {
            gamma: row["gamma"].as_f64().unwrap(),
            amount: row["amount"].as_f64().unwrap(),
            knee: serde_json::from_value(row["knee"].clone()).unwrap(),
            ..stock_settings(row)
        };
        let slide = row["slide"].as_bool().unwrap();
        let tables = Tables::prepare(&axis, flat.as_chunks::<3>().0, slide, settings)
            .unwrap()
            .unwrap();
        check_tables(&tables, &row["tables"]);
        // Change just one multiplier. Compensate in its own strength
        // entries to reproduce the independently computed tables.
        for (same, inter) in [(2.0, 1.0), (1.0, 2.0)] {
            let mut adjusted = Settings {
                same,
                inter,
                ..settings
            };
            for (i, donor) in adjusted.strengths.iter_mut().enumerate() {
                for (j, strength) in donor.iter_mut().enumerate() {
                    *strength /= if i == j { same } else { inter };
                }
            }
            let equivalent = Tables::prepare(&axis, flat.as_chunks::<3>().0, slide, adjusted)
                .unwrap()
                .unwrap();
            check_tables(&equivalent, &row["tables"]);
        }
        assert!(tables.hold[2].iter().all(|&v| v == 0.0));
        assert_eq!(
            tables.scale[2],
            axis.iter().copied().map(f64::from).collect::<Vec<_>>()
        );
    }
}

#[test]
fn signed_zero_levels_keep_the_largest_rise() {
    let settings = Settings {
        enabled: true,
        gamma: 1.0,
        amount: 1.0,
        same: 1.0,
        inter: 1.0,
        strengths: [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        knee: [1.0; 3],
    };
    for (count, index) in [(3, 0), (4, 1), (4, 2)] {
        let axis = &[0.0, 1.0, 2.0, 3.0][..count];
        let build = |zero| {
            let mut rows = [[0.0; 3]; 4];
            rows[index] = [zero; 3];
            rows[count - 1] = [1.0; 3];
            Tables::prepare(axis, &rows[..count], false, settings)
                .unwrap()
                .unwrap()
        };
        let positive = build(0.0);
        let negative = build(-0.0);
        assert_eq!(positive.hash, negative.hash);
        for i in 0..3 {
            assert_eq!(negative.shares[i][index].to_bits(), (-0.0_f32).to_bits());
            assert_eq!(positive.shares[i][index].to_bits(), 0);
            // Both levels have unit maximum rise. Diagonal peak 4 × 3/4
            // gives a limit of 3 before the even split.
            assert_eq!(negative.hold[i][1], 3.0_f64.sqrt() / 4096.0);
        }
        assert_eq!(positive.hold, negative.hold);
        assert_eq!(positive.scale, negative.scale);
    }
}

#[test]
fn effective_controls_and_errors() {
    let records = reference("curves.json");
    let s = stock_settings(&records[0]);
    let axis = [-1.0, 0.0, 1.0];
    let c = [[0.0; 3], [0.25, 0.5, 0.75], [1.0; 3]];
    let build = |settings| {
        Tables::prepare(&axis, &c, false, settings)
            .unwrap()
            .unwrap()
    };
    let ordinary = build(s);
    for (raw, stored) in [(0, 2), (1, 3), (2, 2), (3, 3), (u64::MAX, u64::MAX)] {
        assert_eq!(force(Finish::Recipe, raw, || build(s)).hash, stored);
    }
    let different = 1.0 + 2.0_f64.powi(-30);
    assert_eq!(different as f32, 1.0);
    let adjusted = build(Settings {
        gamma: different,
        ..s
    });
    assert_ne!(ordinary.hash, adjusted.hash);
    assert_ne!(ordinary.hold, adjusted.hold);
    let mut strengths = s.strengths;
    strengths[0][1] += 1e-12;
    assert_eq!(strengths[0][1] as f32, s.strengths[0][1] as f32);
    for change in [
        Settings {
            amount: different,
            ..s
        },
        Settings {
            same: different,
            ..s
        },
        Settings {
            inter: different,
            ..s
        },
        Settings {
            knee: [different; 3],
            ..s
        },
        Settings { strengths, ..s },
    ] {
        assert_ne!(ordinary.hash, build(change).hash);
    }
    assert_ne!(
        ordinary.hash,
        Tables::prepare(&[-1.0, 0.0, 1.25], &c, false, s)
            .unwrap()
            .unwrap()
            .hash
    );
    assert_ne!(
        ordinary.hash,
        Tables::prepare(&axis, &c, true, s).unwrap().unwrap().hash
    );
    let mut changed = c;
    changed[1][0] = 0.5;
    assert_ne!(
        ordinary.hash,
        Tables::prepare(&axis, &changed, false, s)
            .unwrap()
            .unwrap()
            .hash
    );
    let duplicate = [0.0, 0.0, 1.0];
    let empty = [[0.0; 3]; 3];
    for off in [
        Settings {
            enabled: false,
            ..s
        },
        Settings { amount: 0.0, ..s },
        Settings {
            same: 0.0,
            inter: 0.0,
            ..s
        },
        Settings {
            strengths: [[0.0; 3]; 3],
            ..s
        },
    ] {
        assert!(
            Tables::prepare(&duplicate, &empty, false, off)
                .unwrap()
                .is_none()
        );
    }
    for bad in [duplicate, [0.0, f32::INFINITY, 1.0], [0.0, -1.0, 1.0]] {
        assert!(matches!(
            Tables::prepare(&bad, &empty, false, s),
            Err(super::Error::LogExposure { sample: 1 })
        ));
    }
    assert!(matches!(
        Tables::prepare(&axis, &empty, false, s),
        Err(super::Error::DensityMaximum)
    ));
    for gamma in [0.05, 4.0] {
        for amount in [f64::from_bits(1), 2.0] {
            let t = build(Settings {
                gamma,
                amount,
                same: 2.0,
                inter: 2.0,
                strengths: [[4.0; 3]; 3],
                knee: [0.1, 1.0, f64::from(f32::MAX)],
                ..s
            });
            assert!(t.scale.iter().all(|x| x.windows(2).all(|p| p[0] < p[1])));
            assert!(t.hold.iter().flatten().all(|v| v.is_finite()));
        }
    }
}

fn spread_input(row: &Value) -> Input {
    let extent = Domain {
        x: -7,
        y: 2,
        width: row["width"].as_i64().unwrap() as i32,
        height: row["height"].as_i64().unwrap() as i32,
    };
    Input {
        active: true,
        film_mm: row["film_mm"].as_f64().unwrap(),
        diffusion_size_um: row["core"].as_f64().unwrap(),
        diffusion_tail_um: row["tail"].as_f64().unwrap(),
        diffusion_tail_weight: row["weight"].as_f64().unwrap(),
        render_extent: extent,
        full_frame_extent: extent,
        recipe_hash: 42,
    }
}

#[test]
fn fixed_slots_thresholds_and_mirrored_starts() {
    let records = reference("activation.json");
    let rows = records["spread"].as_array().unwrap();
    assert_eq!(rows.len(), 27);
    for (i, row) in rows.iter().enumerate() {
        let input = spread_input(row);
        let Some(plan) = Plan::new(input).unwrap() else {
            assert_eq!(i, 0);
            continue;
        };
        assert_eq!(plan.parts.len(), row["parts"].as_array().unwrap().len());
        let repeat = Plan::new(input).unwrap().unwrap();
        assert_eq!(plan.hash(), repeat.hash());
        for p in [plan, repeat] {
            for (slot, part) in p.parts.iter().enumerate() {
                let record = &row["parts"][slot];
                check_doubles(&[part.share], &record["share"]);
                check_words(&[part.factor], &record["factor"]);
                assert_eq!(part.reduced, record["reduced"].as_bool().unwrap());
                if part.share == 0.0 {
                    continue;
                }
                check_doubles(&[part.sigma_px], &record["sigma"]);
                if let Some(short) = record.get("short") {
                    let count = words(short).len();
                    assert_eq!(2 * part.reach + 1, count);
                    if count == 1 {
                        assert_eq!(part.filter, Filter::Identity);
                    } else {
                        assert_eq!(part.filter, Filter::Short);
                        check_words(&part.weights[..count], short);
                        if part.sigma_px == 2.0 {
                            assert_eq!(part.weights[0].to_bits(), 0x3b115f26);
                        }
                    }
                } else {
                    assert_eq!(part.filter, Filter::Wide);
                    check_doubles(&part.step, &record["step"]);
                    check_doubles(part.turn.as_flattened(), &record["turn"]);
                    let [w, h] = p.grid(part);
                    let request = Request::new(part.sigma_px, w, h).unwrap();
                    let weights = request.weights().unwrap();
                    assert_eq!(weights.len(), (w + h) as usize);
                    check_digest(weights.as_flattened(), &record["start_digest"]);
                    if let Some(full) = record.get("starts") {
                        check_doubles(weights.as_flattened(), full);
                    }
                }
            }
            if input.diffusion_tail_um == 17.94680362299816 {
                assert_eq!(p.parts[2].sigma_px, 3.0);
                assert_eq!(p.parts[2].filter, Filter::Wide);
            }
            if input.diffusion_tail_um == 105.35568077830756 {
                assert_eq!(p.parts[3].sigma_px, 16.0);
                assert!(p.parts[3].reduced);
            }
            if input.diffusion_tail_weight == 1e-60 {
                assert!(p.parts[1..].iter().all(|part| part.share > 0.0
                    && part.factor == 0.0
                    && part.filter == Filter::Wide));
            }
        }
    }
}

#[test]
fn spread_identity_and_admission() {
    let records = reference("activation.json");
    let input = spread_input(&records["spread"][8]);
    let plan = |v| Plan::new(v).unwrap().unwrap();
    let first = plan(input);
    let different = 1.0 + 2.0_f64.powi(-30);
    for other in [
        Input {
            film_mm: input.film_mm * different,
            ..input
        },
        Input {
            recipe_hash: 43,
            ..input
        },
        Input {
            diffusion_size_um: input.diffusion_size_um * different,
            ..input
        },
        Input {
            diffusion_tail_weight: input.diffusion_tail_weight * different,
            ..input
        },
        Input {
            diffusion_tail_um: input.diffusion_tail_um * different,
            ..input
        },
    ] {
        assert_ne!(first.hash(), plan(other).hash());
    }
    let reduced = plan(Input {
        diffusion_tail_um: 40.0 / 1.5236,
        ..input
    });
    let full = plan(Input {
        diffusion_tail_um: 20.0 / 1.5236,
        ..input
    });
    assert_eq!(reduced.parts[2].sigma_px, full.parts[2].sigma_px);
    assert!(reduced.parts[2].reduced && !full.parts[2].reduced);
    assert_ne!(reduced.hash(), full.hash());
    let key = |s, w, h| Request::new(s, w, h).unwrap().key();
    for other in [
        key(4.0 * different, 10, 8),
        key(4.0, 8, 10),
        key(4.0, 8, 8),
        key(4.0, 10, 10),
    ] {
        assert_ne!(key(4.0, 10, 8), other);
    }
    for args in [
        (2.999, 1, 1),
        (f64::INFINITY, 1, 1),
        (3.0, 0, 1),
        (3.0, 1, -1),
    ] {
        assert_eq!(
            Request::new(args.0, args.1, args.2).unwrap_err(),
            starts::Error::Request
        );
    }
    let mut partial = input;
    partial.render_extent.x += 1;
    assert_eq!(
        Plan::new(partial).unwrap_err(),
        spread::Error::PartialRenderWindow
    );
    assert!(
        Plan::new(Input {
            active: false,
            ..partial
        })
        .unwrap()
        .is_none()
    );
    assert!(
        Plan::new(Input {
            diffusion_size_um: 0.0,
            ..partial
        })
        .unwrap()
        .is_none()
    );
}
