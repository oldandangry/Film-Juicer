#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use film_juicer_core::assets::Assets;
use film_juicer_core::film::{self, density, dir};
use film_juicer_core::profile::Polarity;
use film_juicer_core::route::ScanRoute;
use serde_json::{Value, json};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn original_exposure_case_id(case: &Value) -> String {
    format!(
        "{}/kind-{}/mode-{}/polarity-{}",
        case["case"].as_str().unwrap(),
        case["kind"].as_u64().unwrap(),
        case["mode"].as_u64().unwrap(),
        case["polarity"].as_u64().unwrap()
    )
}
fn fixture(kind: &str) -> Value {
    let preset = match (cfg!(windows), cfg!(debug_assertions)) {
        (false, true) => "linux-debug",
        (false, false) => "linux-release",
        (true, true) => "windows-clang-debug",
        (true, false) => "windows-clang-release",
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/film/dir");
    let read = |name| serde_json::from_slice::<Value>(&fs::read(root.join(name)).unwrap()).unwrap();
    let manifest = read("manifest.json");
    read(manifest["presets"][preset][kind].as_str().unwrap())
}
fn bits(v: &[f32]) -> Value {
    json!(v.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
}
fn controls_from_words<const N: usize>(v: &Value) -> [f64; N] {
    std::array::from_fn(|i| f64::from(f32::from_bits(v[i].as_u64().unwrap() as u32)))
}
fn params(v: &Value) -> dir::Params {
    dir::Params {
        active: v["active"].as_bool().unwrap(),
        amount: controls_from_words::<1>(&v["amount"])[0],
        inhibition_same_layer: controls_from_words::<2>(&v["inhibition"])[0],
        inhibition_interlayer: controls_from_words::<2>(&v["inhibition"])[1],
        diffusion_size_um: controls_from_words::<3>(&v["diffusion"])[0],
        diffusion_tail_um: controls_from_words::<3>(&v["diffusion"])[1],
        diffusion_tail_weight: controls_from_words::<3>(&v["diffusion"])[2],
        gamma_use_stock: v["stock"].as_bool().unwrap(),
        gamma_same_layer_rgb: controls_from_words(&v["same"]),
        gamma_interlayer_r_to_gb: controls_from_words(&v["red"]),
        gamma_interlayer_g_to_rb: controls_from_words(&v["green"]),
        gamma_interlayer_b_to_rg: controls_from_words(&v["blue"]),
        langmuir_donor_k_rgb: controls_from_words(&v["donor_k"]),
        langmuir_receiver_k_rgb: controls_from_words(&v["receiver_k"]),
    }
}
fn route(tag: u64) -> ScanRoute {
    match tag {
        0 => ScanRoute::NegativeDirect,
        1 => ScanRoute::NegativePrint,
        2 => ScanRoute::PositiveDirect,
        3 => ScanRoute::PositivePrint,
        _ => panic!("fixture route"),
    }
}
fn check_recipe(recipe: &dir::Recipe, active: bool) {
    assert_eq!(recipe.active(), active);
    assert_eq!(recipe.tables().is_some(), active);
    if let Some(tables) = recipe.tables() {
        assert!(recipe.hash() > 1);
        for i in 0..3 {
            assert!(tables.scale[i].windows(2).all(|p| p[0] < p[1]));
            assert!(tables.shares[i].iter().all(|v| v.is_finite()));
            assert_eq!(tables.hold[i].len(), 4097);
            assert!(
                tables.hold[i]
                    .windows(2)
                    .all(|p| p[0] <= p[1] && p[1].is_finite())
            );
        }
    } else {
        assert_eq!(recipe.hash(), 0);
    }
}

fn digest(bytes: impl Iterator<Item = u8>) -> String {
    let hash = bytes.fold(0xcbf29ce484222325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    });
    format!("{hash:016x}")
}

#[test]
fn exact_native_dir_and_bounds() {
    let assets = Assets::new(root().join("Resources"));
    let captured = fixture("values");
    let cases = captured["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 64);
    let ids: Vec<String> = cases
        .iter()
        .enumerate()
        .map(|(i, case)| {
            case["id"]
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("case/{i}"))
        })
        .collect();
    let rows_ids: Vec<_> = IntoIterator::into_iter(&ids)
        .map(|id| AsRef::<str>::as_ref(&id).to_owned())
        .collect();
    assert!(
        !rows_ids.is_empty(),
        "empty case set: {}",
        "native-dir-density-cases"
    );
    let rows_count = rows_ids.len();
    let mut rows_remaining = rows_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        rows_remaining.len(),
        rows_count,
        "duplicate case IDs: {}",
        "native-dir-density-cases"
    );
    let expected: Vec<Value> = serde_json::from_slice(
        &fs::read(root().join("tests/dir/reference/controls.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(cases.len(), expected.len());
    for ((case, id), tables) in cases.iter().zip(&ids).zip(expected) {
        let row = AsRef::<str>::as_ref(&(id)).to_owned();
        let development = film::Development::new(
            assets.film(case["key"].as_str().unwrap()).unwrap(),
            film::Params {
                gamma_factor: controls_from_words::<1>(&case["gamma"])[0] as f32,
                layers_required: false,
                requested_route: route(case["route"].as_u64().unwrap()),
            },
        )
        .unwrap();
        let recipe = dir::Recipe::new(
            &development,
            params(&case["controls"]),
            controls_from_words::<1>(&case["gamma"])[0],
        )
        .unwrap();
        check_recipe(&recipe, !tables.is_null());
        if let Some(actual) = recipe.tables() {
            let weights = actual
                .weights
                .as_flattened()
                .iter()
                .map(|w| format!("{:08x}", w.to_bits()))
                .collect::<String>();
            assert_eq!(weights, tables["weights"]);
            for j in 0..3 {
                assert_eq!(
                    digest(actual.shares[j].iter().copied().flat_map(f32::to_le_bytes)),
                    tables["shares"][j]
                );
                assert_eq!(
                    digest(actual.hold[j].iter().copied().flat_map(f64::to_le_bytes)),
                    tables["hold"][j]
                );
                let scale = tables["scale"][j].as_str().unwrap();
                assert_eq!(scale.len(), actual.scale[j].len() * 16);
                for (i, &sample) in actual.scale[j].iter().enumerate() {
                    let control = f64::from_bits(
                        u64::from_str_radix(&scale[16 * i..16 * (i + 1)], 16).unwrap(),
                    );
                    assert!(
                        (sample - control).abs() <= 1e-14,
                        "{row} channel {j} sample {i}"
                    );
                }
            }
        }
        let minimum = density::Minimum::new([0.07, 0.08, 0.12]).unwrap();
        assert_eq!(bits(minimum.cmy()), case["grain_minimum"]);
        let bounds = density::Bounds::new(&development, &minimum).unwrap();
        let v = json!({"route":case["route"],"medium":0,"polarity":if bounds.polarity()==Polarity::Negative{0}else{1},
            "source":if bounds.source()==density::Source::DirectFilm{0}else{1},"minimum":bits(bounds.minimum_cmy()),
            "maximum":bits(bounds.maximum_cmy()),"inverse":bits(bounds.inv_span_cmy()),
            "authored_minimum":bits(bounds.authored_minimum_cmy()),"authored_maximum":bits(bounds.authored_maximum_cmy()),"hash":bounds.hash()});
        assert_eq!(v, case["bounds"]);
        assert_eq!(bounds.route(), development.route());
        assert!(
            rows_remaining.remove(&row),
            "unexpected or repeated comparison: {row}"
        );
    }
    assert!(
        rows_remaining.is_empty(),
        "missing comparisons: {rows_remaining:?}"
    );
}

#[test]
fn original_exposure_spans_and_bypasses() {
    let default_controls = fixture("values")["cases"][2]["controls"].clone();
    let captured = fixture("f1");
    let cases = captured.as_array().unwrap();
    let ids: Vec<String> = cases.iter().map(original_exposure_case_id).collect();
    let rows_ids: Vec<_> = IntoIterator::into_iter(&ids)
        .map(|id| AsRef::<str>::as_ref(&id).to_owned())
        .collect();
    assert!(
        !rows_ids.is_empty(),
        "empty case set: {}",
        "original-exposure-span-bypasses"
    );
    let rows_count = rows_ids.len();
    let mut rows_remaining = rows_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        rows_remaining.len(),
        rows_count,
        "duplicate case IDs: {}",
        "original-exposure-span-bypasses"
    );
    for (case, id) in cases.iter().zip(&ids) {
        let row = AsRef::<str>::as_ref(&(id)).to_owned();
        let name = case["case"].as_str().unwrap();
        let resources = if matches!(name, "duplicates" | "singleton") {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/film/development/synthetic")
                .join(name)
        } else {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/film/dir/synthetic")
                .join(name)
        };
        let assets = Assets::new(resources);
        let development = film::Development::new(
            assets.film("kodak_portra_400").unwrap(),
            film::Params {
                gamma_factor: 1.0,
                layers_required: false,
                requested_route: ScanRoute::NegativeDirect,
            },
        )
        .unwrap();
        assert_eq!(bits(development.log_exposure()), case["axis"]);
        let mut controls = params(&default_controls);
        match case["kind"].as_u64().unwrap() {
            1 => controls.active = false,
            2 => controls.amount = 0.0,
            3 => {
                controls.inhibition_same_layer = 0.0;
                controls.inhibition_interlayer = 0.0;
            }
            4 => {
                controls.gamma_use_stock = false;
                controls.gamma_same_layer_rgb[0] = f64::INFINITY;
            }
            5 => controls.langmuir_donor_k_rgb[0] = 0.0,
            6 => controls.amount = -1.0,
            _ => {}
        }
        match case["kind"].as_u64().unwrap() {
            4 => assert!(
                dir::DirField::GammaSame
                    .checked(controls.gamma_same_layer_rgb[0])
                    .is_err()
            ),
            5 => assert!(
                dir::DirField::DonorK
                    .checked(controls.langmuir_donor_k_rgb[0])
                    .is_err()
            ),
            6 => assert!(dir::DirField::Amount.checked(controls.amount).is_err()),
            kind => {
                let result = dir::Recipe::new(&development, controls, 1.0);
                assert_eq!(result.is_ok(), case["success"].as_bool().unwrap(), "{name}");
                match result {
                    Ok(recipe) => check_recipe(&recipe, kind == 0),
                    Err(dir::Error::DensityMaximum) if name == "singleton" => {}
                    Err(dir::Error::LogExposure { sample: 1 }) if name != "singleton" => {}
                    Err(error) => panic!("{name} {error}"),
                }
            }
        }
        assert!(
            rows_remaining.remove(&row),
            "unexpected or repeated comparison: {row}"
        );
    }
    assert!(
        rows_remaining.is_empty(),
        "missing comparisons: {rows_remaining:?}"
    );
}

#[test]
fn minimum_keeps_zero_sign_and_rejects_before_clamp() {
    assert_eq!(
        bits(density::Minimum::new([-0.0, 0.0, 2.0]).unwrap().cmy()),
        json!([2147483648_u32, 0, 1065353216])
    );
    let values = [
        ("negative", -0.1),
        ("nan", f32::NAN),
        ("positive-infinity", f32::INFINITY),
        ("negative-infinity", f32::NEG_INFINITY),
    ];
    let rows_ids: Vec<_> = IntoIterator::into_iter(values.iter().map(|(id, _)| *id))
        .map(|id| AsRef::<str>::as_ref(&id).to_owned())
        .collect();
    assert!(
        !rows_ids.is_empty(),
        "empty case set: {}",
        "invalid-density-minimum-values"
    );
    let rows_count = rows_ids.len();
    let mut rows_remaining = rows_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        rows_remaining.len(),
        rows_count,
        "duplicate case IDs: {}",
        "invalid-density-minimum-values"
    );
    for (id, value) in values {
        let row = AsRef::<str>::as_ref(&(id)).to_owned();
        assert!(matches!(
            density::Minimum::new([value, 0.0, 0.0]),
            Err(density::Error::Minimum)
        ));
        assert!(
            rows_remaining.remove(&row),
            "unexpected or repeated comparison: {row}"
        );
    }
    assert!(
        rows_remaining.is_empty(),
        "missing comparisons: {rows_remaining:?}"
    );
}

#[test]
fn focused_native_conditionals_and_minima() {
    let assets = Assets::new(root().join("Resources"));
    let base = fixture("values");
    let cases = fixture("focused");
    let cases = cases.as_array().unwrap();
    let ids: Vec<String> = cases
        .iter()
        .enumerate()
        .map(|(i, case)| {
            case["key"]
                .as_str()
                .map(|key| {
                    format!(
                        "{key}/{}/{i}",
                        case["kind"]
                            .as_u64()
                            .unwrap_or_else(|| case["minimum_kind"].as_u64().unwrap_or(0))
                    )
                })
                .unwrap_or_else(|| format!("minimum/{i}"))
        })
        .collect();
    let rows_ids: Vec<_> = IntoIterator::into_iter(&ids)
        .map(|id| AsRef::<str>::as_ref(&id).to_owned())
        .collect();
    assert!(
        !rows_ids.is_empty(),
        "empty case set: {}",
        "focused-dir-conditionals-and-minima"
    );
    let rows_count = rows_ids.len();
    let mut rows_remaining = rows_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        rows_remaining.len(),
        rows_count,
        "duplicate case IDs: {}",
        "focused-dir-conditionals-and-minima"
    );
    for (case, id) in cases.iter().zip(&ids) {
        let row = AsRef::<str>::as_ref(&(id)).to_owned();
        let key = case["key"].as_str().unwrap();
        let selected = if key == "kodak_portra_400" {
            ScanRoute::NegativeDirect
        } else {
            ScanRoute::PositiveDirect
        };
        let development = film::Development::new(
            assets.film(key).unwrap(),
            film::Params {
                gamma_factor: 1.0,
                layers_required: false,
                requested_route: selected,
            },
        )
        .unwrap();
        if let Some(kind) = case["kind"].as_u64() {
            let mut controls = params(&base["cases"][2]["controls"]);
            match kind {
                0 => controls.diffusion_size_um = 0.0,
                1 => controls.diffusion_size_um = -1.0,
                2 => controls.diffusion_tail_weight = 0.0,
                3 => controls.diffusion_tail_weight = -1.0,
                4 => controls.diffusion_tail_um = 123.4567,
                5 => {
                    controls.active = false;
                    controls.amount = f64::NAN;
                }
                6 => controls.amount = f64::NAN,
                7 => controls.langmuir_donor_k_rgb[0] = 0.0,
                8 => controls.langmuir_receiver_k_rgb[0] = 0.0,
                9 => {
                    controls.gamma_use_stock = false;
                    controls.gamma_same_layer_rgb = [0.0; 3];
                    controls.gamma_interlayer_r_to_gb = [0.0; 2];
                    controls.gamma_interlayer_g_to_rb = [0.0; 2];
                    controls.gamma_interlayer_b_to_rg = [0.0; 2];
                }
                10 => {
                    controls.gamma_use_stock = false;
                    controls.gamma_same_layer_rgb[0] = 0.0;
                    controls.gamma_interlayer_g_to_rb[0] = 0.0;
                    controls.gamma_interlayer_b_to_rg[0] = 0.0;
                }
                11 => controls.langmuir_receiver_k_rgb[0] = f64::NAN,
                12 => controls.langmuir_donor_k_rgb[0] = f64::NAN,
                _ => panic!("focused fixture kind"),
            }
            use dir::DirField;
            let invalid = match kind {
                1 => Some((DirField::DiffusionCoreUm, controls.diffusion_size_um)),
                3 => Some((
                    DirField::DiffusionTailWeight,
                    controls.diffusion_tail_weight,
                )),
                6 => Some((DirField::Amount, controls.amount)),
                7 | 12 if development.polarity() == Polarity::Negative => {
                    Some((DirField::DonorK, controls.langmuir_donor_k_rgb[0]))
                }
                8 | 11 if development.polarity() == Polarity::Positive => {
                    Some((DirField::ReceiverK, controls.langmuir_receiver_k_rgb[0]))
                }
                _ => None,
            };
            if let Some((field, v)) = invalid {
                assert!(field.checked(v).is_err());
            } else {
                let recipe = dir::Recipe::new(&development, controls, 1.0).unwrap();
                check_recipe(&recipe, !matches!(kind, 5 | 9));
                assert_eq!(
                    bits(&[
                        recipe.diffusion_size_um() as f32,
                        recipe.diffusion_tail_um() as f32,
                        recipe.diffusion_tail_weight() as f32
                    ]),
                    case["diffusion"],
                    "{key} kind={kind}"
                );
                if kind == 10 {
                    let t = recipe.tables().unwrap();
                    assert!(t.hold[0].iter().all(|&v| v == 0.0));
                    assert!(t.weights.iter().all(|row| row[0] == 0.0));
                }
            }
        } else {
            let mut requested = [0.07, 0.08, 0.12];
            match case["minimum_kind"].as_u64().unwrap() {
                1 => requested = [-0.0, 0.0, 1.0],
                2 => requested = [2.0, 3.0, 4.0],
                3 => requested[0] = -0.1,
                4 => requested[0] = f32::INFINITY,
                5 => requested[0] = f32::NAN,
                6 => requested = [0.0; 3],
                _ => {}
            }
            let result = density::Minimum::new(requested);
            assert_eq!(result.is_ok(), case["minimum_success"].as_bool().unwrap());
            if let Ok(minimum) = result {
                assert_eq!(bits(minimum.cmy()), case["minimum"]);
                let bounds = density::Bounds::new(&development, &minimum).unwrap();
                assert_eq!(bits(bounds.minimum_cmy()), case["low"]);
                assert_eq!(bits(bounds.maximum_cmy()), case["high"]);
                assert_eq!(bits(bounds.inv_span_cmy()), case["inverse"]);
                assert_eq!(json!(bounds.hash()), case["hash"]);
            }
        }
        assert!(
            rows_remaining.remove(&row),
            "unexpected or repeated comparison: {row}"
        );
    }
    assert!(
        rows_remaining.is_empty(),
        "missing comparisons: {rows_remaining:?}"
    );
}
