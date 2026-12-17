//! Print gamma uses pre-C5 model/sample captures and independent native identity
//! replay. New unusual models use exact Gaussian endpoints and half responses.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use film_juicer_core::{assets::Assets, hash};
use film_juicer_core::print::capture_gamma;
use film_juicer_core::profile::{
    PrintTones, DensitySampleError, Polarity, PrintDensityError, PrintProfile, load_print_source,
};

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}
fn fixture(name: &str) -> Value {
    serde_json::from_slice(
        &fs::read(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/profile")
                .join(name),
        )
        .unwrap(),
    )
    .unwrap()
}
fn number(node: &Value) -> u64 {
    node.as_u64().unwrap()
}
fn doubles(node: &Value) -> Vec<f64> {
    node.as_array()
        .unwrap()
        .iter()
        .map(|n| f64::from_bits(number(n)))
        .collect()
}
fn coefficients(node: &Value) -> [[f64; 3]; 3] {
    serde_json::from_value::<[[u64; 3]; 3]>(node.clone())
        .unwrap()
        .map(|row| row.map(f64::from_bits))
}
fn model_bits(profile: &PrintProfile) -> [[[u64; 3]; 3]; 3] {
    [
        profile.density_model().centers(),
        profile.density_model().amplitudes(),
        profile.density_model().sigmas(),
    ]
    .map(|m| m.map(|r| r.map(f64::to_bits)))
}
fn totals_bits(totals: &[[f32; 3]]) -> Vec<[u32; 3]> {
    totals.iter().map(|r| r.map(f32::to_bits)).collect()
}

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::var_os("JUICER_TEST_ARTIFACT_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| repository().join("out/validation/rust-core"));
        let path = root.join(format!(
            "print-gamma-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn profile(&self, document: &Value) -> PrintProfile {
        let path = self.0.join("source.json");
        fs::write(&path, document.to_string()).unwrap();
        PrintProfile::new(load_print_source(&path).unwrap()).unwrap()
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
fn document(model: &Value, axis: &[f64]) -> Value {
    json!({
        "info": {"stock":"gamma-contract", "stage":"printing", "type":"negative"},
        "data": {
            "wavelengths": ([380.0;81].as_slice()),
            "log_sensitivity": ([[0.0;3];81].as_slice()),
            "channel_density": ([[0.0;3];81].as_slice()),
            "base_density": ([0.0;81].as_slice()),
            "log_exposure": axis,
            "density_curves_model": {
                "centers":coefficients(&model["centers"]),
                "amplitudes":coefficients(&model["amplitudes"]),
                "sigmas":coefficients(&model["sigmas"]),
            }
        }
    })
}
fn uniform_model(center: f64, amplitude: f64, sigma: f64) -> Value {
    json!({"centers": ([[center.to_bits(); 3]; 3]), "amplitudes": ([[amplitude.to_bits(); 3]; 3]), "sigmas": ([[sigma.to_bits(); 3]; 3])})
}

// This fixed-field composition is only a test consumer of the curve identity.
// The independent native replay supplies all expectations; no recipe is ported.
fn downstream(curve_hash: u64, gamma: u64, expected: &Value) -> [u64; 3] {
    let print = hash::u64s(&[23, 29, 31, curve_hash, gamma, 37]);
    let recipe = hash::u64s(&[
        number(&expected["asset_token"]),
        11,
        number(&expected["normalized_hash"]),
        13,
        17,
        19,
        print,
    ]);
    [print, recipe, hash::u64s(&[recipe, 41, 43, 47])]
}

#[test]
fn bundled_and_floor_gamma_samples_and_downstream_identities_match_captures() {
    let gamma_fixture = fixture("print-gamma.json");
    let density = fixture("density.json");
    let samples = fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/profile/density-samples.bin"),
    )
    .unwrap();
    let directory = Directory::new();
    let mut bundled = 0;
    let mut floors = 0;
    let mut sampled = 0;
    let captured_rows = gamma_fixture["captured"].as_array().unwrap();
    let cases_ids: Vec<_> =
        IntoIterator::into_iter(captured_rows.iter().map(|row| row["id"].as_str().unwrap()))
            .map(|id| AsRef::<str>::as_ref(&id).to_owned())
            .collect();
    assert!(
        !cases_ids.is_empty(),
        "empty case set: {}",
        "bundled-and-floor-gamma-captures"
    );
    let cases_count = cases_ids.len();
    let mut cases_remaining = cases_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        cases_remaining.len(),
        cases_count,
        "duplicate case IDs: {}",
        "bundled-and-floor-gamma-captures"
    );
    for captured in captured_rows {
        let id = captured["id"].as_str().unwrap();
        let row_case = AsRef::<str>::as_ref(&(id)).to_owned();
        let case = density["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["id"] == id)
            .unwrap();
        let axis = doubles(&density["axes"][number(&case["axis"]) as usize]);
        let key = case["profile"].as_str().unwrap();
        let profile = if key.is_empty() {
            floors += 1;
            directory.profile(&document(&captured["source_model"], &axis))
        } else {
            bundled += 1;
            PrintProfile::new(
                load_print_source(&repository().join(format!("Resources/profiles/{key}.json")))
                    .unwrap(),
            )
            .unwrap()
        };
        assert_eq!(
            profile
                .tables()
                .authored_log_exposure()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            axis.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "{id}"
        );
        let before = model_bits(&profile);
        let token = profile.asset_token();
        let baseline = totals_bits(profile.tables().density_curves());
        let gamma_bits = number(&case["gamma_bits"]);
        let gamma = f64::from_bits(gamma_bits);
        let curves = profile
            .sample_density_curves(gamma, PrintTones::default())
            .unwrap();
        let start = number(&case["sample_start"]) as usize;
        let expected: Vec<[u32; 3]> = (start..start + axis.len())
            .map(|i| {
                let row = &samples[i * 49..(i + 1) * 49];
                assert_eq!(row[0], 1);
                std::array::from_fn(|c| {
                    u32::from_le_bytes(row[1 + c * 4..5 + c * 4].try_into().unwrap())
                })
            })
            .collect();
        assert_eq!(totals_bits(curves.totals()), expected, "{id}");
        assert_eq!(
            curves.hash(),
            number(&case["identities"]["print_hash"]),
            "{id}"
        );
        let repeated = profile
            .sample_density_curves(gamma, PrintTones::default())
            .unwrap();
        assert_eq!(repeated.hash(), curves.hash(), "{id} reuse");
        assert_eq!(totals_bits(repeated.totals()), expected);
        assert_eq!(model_bits(&profile), before);
        assert_eq!(profile.asset_token(), token);
        assert_eq!(totals_bits(profile.tables().density_curves()), baseline);
        if gamma == 1.0 {
            assert_eq!(expected, baseline, "{id} identity branch");
        }
        let identities = &captured["downstream"];
        assert_eq!(
            downstream(curves.hash(), gamma_bits, identities),
            [
                number(&identities["print_recipe_hash"]),
                number(&identities["recipe_hash"]),
                number(&identities["glare_seed"])
            ],
            "{id} downstream"
        );
        sampled += axis.len();
        assert!(
            cases_remaining.remove(&row_case),
            "unexpected or repeated comparison: {row_case}"
        );
    }
    assert!(
        cases_remaining.is_empty(),
        "missing comparisons: {cases_remaining:?}"
    );
    assert_eq!((bundled, floors, sampled), (48, 30, 12_438));
}

#[test]
fn unusual_coefficients_succeed_through_print_gamma_without_readmission() {
    let fixtures = fixture("print-gamma.json");
    let directory = Directory::new();
    let analytical = fixtures["analytical"].as_array().unwrap();
    let cases_ids: Vec<_> =
        IntoIterator::into_iter(analytical.iter().map(|case| case["id"].as_str().unwrap()))
            .map(|id| AsRef::<str>::as_ref(&id).to_owned())
            .collect();
    assert!(
        !cases_ids.is_empty(),
        "empty case set: {}",
        "analytical-print-gamma-cases"
    );
    let cases_count = cases_ids.len();
    let mut cases_remaining = cases_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        cases_remaining.len(),
        cases_count,
        "duplicate case IDs: {}",
        "analytical-print-gamma-cases"
    );
    for case in analytical {
        let row = AsRef::<str>::as_ref(&(case["id"].as_str().unwrap())).to_owned();
        let profile = directory.profile(&document(&case["model"], &doubles(&case["axis"])));
        let curves = profile
            .sample_density_curves(
                f64::from_bits(number(&case["gamma_bits"])),
                PrintTones::default(),
            )
            .unwrap();
        assert_eq!(
            totals_bits(curves.totals()),
            serde_json::from_value::<Vec<[u32; 3]>>(case["totals"].clone()).unwrap(),
            "{}",
            case["id"]
        );
        assert_eq!(curves.hash(), number(&case["print_hash"]), "{}", case["id"]);
        assert!(curves.totals().iter().flatten().all(|v| v.is_finite()));
        assert!(
            cases_remaining.remove(&row),
            "unexpected or repeated comparison: {row}"
        );
    }
    assert!(
        cases_remaining.is_empty(),
        "missing comparisons: {cases_remaining:?}"
    );
}

#[test]
fn print_gamma_capture_checks_the_print_route_only() {
    for raw in [0.5, 2.0] {
        assert_eq!(capture_gamma(raw, true), Ok(raw));
    }
    for raw in [
        0.5_f64.next_down(),
        2.0_f64.next_up(),
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert_eq!(
            capture_gamma(raw, true),
            Err("InvalidAuthoredControl component=print_development field=print_gamma_factor"),
            "gamma={raw}"
        );
        assert_eq!(capture_gamma(raw, false).unwrap().to_bits(), raw.to_bits());
    }
}

#[test]
fn gamma_control_boundary_requires_only_finite_positive_values() {
    let directory = Directory::new();
    let profile = directory.profile(&document(&uniform_model(0., 1., 1.), &[0.]));
    let invalid = [
        ("positive-zero", 0.),
        ("negative-zero", -0.),
        ("negative-one", -1.),
        ("nan", f64::NAN),
        ("positive-infinity", f64::INFINITY),
        ("negative-infinity", f64::NEG_INFINITY),
    ];
    let invalid_rows_ids: Vec<_> = IntoIterator::into_iter(invalid.iter().map(|(id, _)| *id))
        .map(|id| AsRef::<str>::as_ref(&id).to_owned())
        .collect();
    assert!(
        !invalid_rows_ids.is_empty(),
        "empty case set: {}",
        "invalid-gamma-values"
    );
    let invalid_rows_count = invalid_rows_ids.len();
    let mut invalid_rows_remaining = invalid_rows_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        invalid_rows_remaining.len(),
        invalid_rows_count,
        "duplicate case IDs: {}",
        "invalid-gamma-values"
    );
    for (id, gamma) in invalid {
        let row = AsRef::<str>::as_ref(&(id)).to_owned();
        assert_eq!(
            profile
                .sample_density_curves(gamma, PrintTones::default())
                .unwrap_err(),
            PrintDensityError::InvalidGamma
        );
        assert!(
            invalid_rows_remaining.remove(&row),
            "unexpected or repeated comparison: {row}"
        );
    }
    assert!(
        invalid_rows_remaining.is_empty(),
        "missing comparisons: {invalid_rows_remaining:?}"
    );
    // Range admission stays with the recipe, and even an infinite adjusted sigma
    // can produce a finite half response through the approved sampler.
    let valid = [
        ("below-recipe-min", 0.25),
        ("above-recipe-max", 4.),
        ("min-subnormal", f64::from_bits(1)),
        ("max-finite", f64::MAX),
    ];
    let valid_rows_ids: Vec<_> = IntoIterator::into_iter(valid.iter().map(|(id, _)| *id))
        .map(|id| AsRef::<str>::as_ref(&id).to_owned())
        .collect();
    assert!(
        !valid_rows_ids.is_empty(),
        "empty case set: {}",
        "finite-positive-gamma-values"
    );
    let valid_rows_count = valid_rows_ids.len();
    let mut valid_rows_remaining = valid_rows_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        valid_rows_remaining.len(),
        valid_rows_count,
        "duplicate case IDs: {}",
        "finite-positive-gamma-values"
    );
    for (id, gamma) in valid {
        let row = AsRef::<str>::as_ref(&(id)).to_owned();
        assert_eq!(
            profile
                .sample_density_curves(gamma, PrintTones::default())
                .unwrap()
                .totals(),
            &[[1.5; 3]]
        );
        assert!(
            valid_rows_remaining.remove(&row),
            "unexpected or repeated comparison: {row}"
        );
    }
    assert!(
        valid_rows_remaining.is_empty(),
        "missing comparisons: {valid_rows_remaining:?}"
    );
}

#[test]
fn gamma_computed_failures_return_no_partial_curves_and_leave_baseline_usable() {
    let directory = Directory::new();
    let profile = directory.profile(&document(&uniform_model(2e38, 1., 2e38), &[0., 1.]));
    assert_eq!(
        profile
            .sample_density_curves(0.5, PrintTones::default())
            .unwrap_err(),
        PrintDensityError::Density {
            index: 0,
            source: DensitySampleError::NonfiniteLayer {
                channel: 0,
                layer: 0
            }
        }
    );
    assert!(
        profile
            .sample_density_curves(1., PrintTones::default())
            .is_ok()
    );

    let profile = directory.profile(&document(
        &uniform_model(-100., f64::from(f32::MAX), 1.),
        &[-400., -200.],
    ));
    assert_eq!(
        profile
            .sample_density_curves(0.5, PrintTones::default())
            .unwrap_err(),
        PrintDensityError::Density {
            index: 1,
            source: DensitySampleError::NonfiniteTotal { channel: 0 }
        }
    );
    assert_eq!(
        profile
            .sample_density_curves(1., PrintTones::default())
            .unwrap()
            .totals(),
        &[[0.; 3]; 2]
    );
}

#[test]
fn curve_identity_preserves_raw_axis_bits_count_and_sample_dependencies() {
    let directory = Directory::new();
    let model = uniform_model(0., 1., 1.);
    let base_document = document(&model, &[-0., 0.]);
    let base = directory.profile(&base_document);
    let base_curves = base
        .sample_density_curves(1., PrintTones::default())
        .unwrap();
    let changed_axis = directory.profile(&document(&model, &[0., 0.]));
    let changed_count = directory.profile(&document(&model, &[0.]));
    let changed_profiles = [
        ("axis-zero-sign", &changed_axis),
        ("sample-count", &changed_count),
    ];
    let identity_rows_ids: Vec<_> =
        IntoIterator::into_iter(changed_profiles.iter().map(|(id, _)| *id))
            .map(|id| AsRef::<str>::as_ref(&id).to_owned())
            .collect();
    assert!(
        !identity_rows_ids.is_empty(),
        "empty case set: {}",
        "gamma-curve-axis-identity-changes"
    );
    let identity_rows_count = identity_rows_ids.len();
    let mut identity_rows_remaining = identity_rows_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        identity_rows_remaining.len(),
        identity_rows_count,
        "duplicate case IDs: {}",
        "gamma-curve-axis-identity-changes"
    );
    for (id, profile) in changed_profiles {
        let row = AsRef::<str>::as_ref(&(id)).to_owned();
        assert_ne!(
            profile
                .sample_density_curves(1., PrintTones::default())
                .unwrap()
                .hash(),
            base_curves.hash()
        );
        assert!(
            identity_rows_remaining.remove(&row),
            "unexpected or repeated comparison: {row}"
        );
    }
    assert!(
        identity_rows_remaining.is_empty(),
        "missing comparisons: {identity_rows_remaining:?}"
    );
    let changed_model = directory.profile(&document(&uniform_model(0., 2., 1.), &[-0., 0.]));
    assert_ne!(
        changed_model
            .sample_density_curves(1., PrintTones::default())
            .unwrap()
            .hash(),
        base_curves.hash()
    );
    let mut excluded = base_document;
    excluded["info"]["name"] = json!("Another display label");
    excluded["data"]["channel_density"][0][0] = json!(2.);
    let excluded = directory.profile(&excluded);
    assert_ne!(excluded.asset_token(), base.asset_token());
    assert_eq!(
        excluded
            .sample_density_curves(1., PrintTones::default())
            .unwrap()
            .hash(),
        base_curves.hash()
    );
    // A change of gamma can leave totals and the content identity equal while
    // still changing the downstream recipe/glare seed through its own gamma lane.
    let second = base
        .sample_density_curves(2., PrintTones::default())
        .unwrap();
    assert_eq!(second.hash(), base_curves.hash());
    let fixed = json!({"asset_token":11,"normalized_hash":13});
    let first = downstream(base_curves.hash(), 1_f64.to_bits(), &fixed);
    let second = downstream(second.hash(), 2_f64.to_bits(), &fixed);
    assert!(first.iter().zip(second).all(|(a, b)| *a != b));
    // The opposite polarity changes actual samples away from the half response.
    let mut positive = document(&model, &[-1., 1.]);
    let negative = directory.profile(&positive);
    positive["info"]["type"] = json!("positive");
    let positive = directory.profile(&positive);
    assert_ne!(
        positive
            .sample_density_curves(1., PrintTones::default())
            .unwrap()
            .hash(),
        negative
            .sample_density_curves(1., PrintTones::default())
            .unwrap()
            .hash()
    );
}

#[test]
fn print_tone_coordinates_match_independent_values() {
    let directory = Directory::new();
    let axis = [-2.0, -0.70, -0.1, 0.0, 0.1, 0.40, 0.70, 2.0];
    let mut source = document(&uniform_model(0.92, 1.0, 0.4), &axis);
    let negative = directory.profile(&source);
    for (index, shadow, highlight, expected) in [
        (5, 1.0, 0.0, 0.265),
        (6, 1.0, 0.0, 0.46),
        (6, -1.0, 0.0, 0.94),
        (1, 0.0, 1.0, -0.46),
    ] {
        let tones = PrintTones::new(shadow, highlight).unwrap();
        let actual = negative.sample_density_curves(1.0, tones).unwrap();
        let expected = negative
            .density_model()
            .sample(Polarity::Negative, expected)
            .unwrap();
        assert_eq!(
            actual.totals()[index].map(f32::to_bits),
            expected.total.map(f32::to_bits)
        );
        for fixed in [0, 2, 3, 4, 7] {
            assert_eq!(
                actual.totals()[fixed].map(f32::to_bits),
                negative.tables().density_curves()[fixed].map(f32::to_bits)
            );
        }
    }

    let shadow = PrintTones::new(1.0, 0.0).unwrap();
    let adjusted = negative.sample_density_curves(2.0, shadow).unwrap();
    assert_eq!(adjusted.totals()[6], [1.5; 3]);

    source["info"]["type"] = json!("positive");
    let positive = directory.profile(&source);
    for (tones, index, mapped) in [
        (shadow, 1, -0.46),
        (PrintTones::new(0.0, 1.0).unwrap(), 6, 0.46),
    ] {
        let adjusted = positive.sample_density_curves(1.0, tones).unwrap();
        let expected = positive
            .density_model()
            .sample(Polarity::Positive, mapped)
            .unwrap();
        assert_eq!(
            adjusted.totals()[index].map(f32::to_bits),
            expected.total.map(f32::to_bits)
        );
    }
}

#[test]
fn print_tones_protect_tied_lookup_knots() {
    let directory = Directory::new();
    let model = uniform_model(0.1, 1.0, 1.0e-9);
    for axis in [
        [-0.1, 0.1, 0.1000000044, 0.10000001],
        [-0.1, 0.1000000044, 0.1, 0.10000001],
    ] {
        let profile = directory.profile(&document(&model, &axis));
        let coordinates = profile.tables().interpolation_log_exposure();
        assert_eq!(coordinates[1].to_bits(), coordinates[2].to_bits());
        let tones = PrintTones::new(-1.0, 0.0).unwrap();
        let adjusted = profile.sample_density_curves(1.0, tones).unwrap();
        assert_eq!(&adjusted.totals()[1..3], &[[1.5; 3]; 2]);
        assert_eq!(
            totals_bits(adjusted.totals()),
            totals_bits(profile.tables().density_curves())
        );
    }

    let axis = [-0.1, 0.1, 0.1000000053, 0.1000000125];
    let model = uniform_model(0.10000001, 1.0, 1.0e-9);
    let profile = directory.profile(&document(&model, &axis));
    let coordinates = profile.tables().interpolation_log_exposure();
    assert_eq!(coordinates[2].to_bits(), coordinates[3].to_bits());
    let tones = PrintTones::new(1.0, 0.0).unwrap();
    let adjusted = profile.sample_density_curves(1.0, tones).unwrap();
    assert_eq!(&adjusted.totals()[2..], &[[1.5; 3]; 2]);
}

#[test]
fn print_tones_admit_short_and_one_sided_axes_and_reject_invalid_amounts() {
    let directory = Directory::new();
    let model = uniform_model(0.0, 1.0, 1.0);
    let full = PrintTones::new(-1.0, 1.0).unwrap();
    for axis in [
        &[0.0][..],
        &[0.1],
        &[-0.1, 0.1],
        &[-2.0, -0.1, 0.0, 0.1, 2.0],
    ] {
        let profile = directory.profile(&document(&model, axis));
        let adjusted = profile.sample_density_curves(1.0, full).unwrap();
        assert_eq!(
            totals_bits(adjusted.totals()),
            totals_bits(profile.tables().density_curves())
        );
    }
    for (axis, shadow, highlight) in [([-2.0, -0.7, -0.1], 0.0, 1.0), ([0.1, 0.7, 2.0], -1.0, 0.0)]
    {
        let profile = directory.profile(&document(&model, &axis));
        let baseline = profile.tables().density_curves();
        let active = profile
            .sample_density_curves(1.0, PrintTones::new(shadow, highlight).unwrap())
            .unwrap();
        let inactive = profile
            .sample_density_curves(1.0, PrintTones::new(highlight, shadow).unwrap())
            .unwrap();
        assert_ne!(active.totals()[1], baseline[1]);
        for index in [0, 2] {
            assert_eq!(
                active.totals()[index].map(f32::to_bits),
                baseline[index].map(f32::to_bits)
            );
        }
        assert_eq!(totals_bits(inactive.totals()), totals_bits(baseline));
    }
    for invalid in [
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
        (-1.0_f64).next_down(),
        1.0_f64.next_up(),
    ] {
        assert!(PrintTones::new(invalid, 0.0).is_none());
        assert!(PrintTones::new(0.0, invalid).is_none());
    }
}

#[test]
fn print_tones_preserve_fixed_rows_and_move_each_side_on_every_stock() {
    let assets = Assets::new(repository().join("Resources"));
    let catalog = assets.catalog().unwrap();
    assert_eq!(catalog.prints().len(), 8);
    for stock in catalog.prints() {
        let key = stock.key();
        let profile = assets.print(key).unwrap();
        assert_eq!(profile.info().polarity(), Polarity::Negative, "{key}");
        let tables = profile.tables();
        let axis = tables.authored_log_exposure();
        for gamma in [0.5, 1.0, 2.0] {
            let curves = |shadow, highlight| {
                profile
                    .sample_density_curves(gamma, PrintTones::new(shadow, highlight).unwrap())
                    .unwrap()
            };
            let neutral = curves(0.0, 0.0);
            let mixed = curves(1.0, -1.0);
            for (shadow_side, edits) in [
                (true, [curves(1.0, 0.0), curves(-1.0, 0.0)]),
                (false, [curves(0.0, 1.0), curves(0.0, -1.0)]),
            ] {
                // All bundled stocks have the same bracket and reach the 1.2 cap.
                let pivot: f64 = if shadow_side { 0.019608 } else { -0.007843 };
                let limit = if shadow_side {
                    pivot + 1.2
                } else {
                    pivot - 1.2
                };
                let interval = pivot.min(limit)..pivot.max(limit);
                for (edit, positive_edit) in edits.iter().zip([true, false]) {
                    let mut moved = false;
                    for (i, &x) in axis.iter().enumerate() {
                        let old = neutral.totals()[i];
                        let new = edit.totals()[i];
                        let context = || {
                            format!(
                                "{key} gamma={gamma}, shadow side={shadow_side}, positive edit={positive_edit}, x={x}"
                            )
                        };
                        if x <= interval.start || x >= interval.end {
                            assert_eq!(
                                old.map(f32::to_bits),
                                new.map(f32::to_bits),
                                "{}",
                                context()
                            );
                        } else {
                            for (old, new) in old.into_iter().zip(new) {
                                if shadow_side == positive_edit {
                                    assert!(new <= old, "{}", context());
                                } else {
                                    assert!(new >= old, "{}", context());
                                }
                                moved |= old != new;
                            }
                        }
                        if (x > 0.0) == shadow_side && positive_edit == shadow_side {
                            assert_eq!(
                                mixed.totals()[i].map(f32::to_bits),
                                new.map(f32::to_bits),
                                "{}",
                                context()
                            );
                        }
                    }
                    assert!(
                        moved,
                        "{key} gamma={gamma}, shadow side={shadow_side}, positive edit={positive_edit}"
                    );
                }
            }
        }
    }
}
