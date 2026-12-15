//! Neutral calibration characterization from unchanged C++ at
//! 4c848d2f35ca8861b4e322a3891febfc807dc620. The FNV-1a expectation covers all
//! 160 bundled CMY triplets in sorted print/illuminant/film order, LE f32 bits.
//! Bundle deaddd9e79004008ff0bce40ba48de616d23456cf026c554bb9b111224744773;
//! spektrafilm 3bb2c2d2801ff68b92019cf1dbcbb133d60832bc. Bare -0 follows the
//! previously approved direct-Serde input contract, not native integer-zero bits.

#![forbid(unsafe_code)]

use std::error::Error as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use film_juicer_core::assets::Assets;
use film_juicer_core::data_io::calibration::{self, ErrorKind, Field, load_neutral_calibration};
use film_juicer_core::recipe::{
    self, Calibration, CalibrationError, ControlError, LensOperation, PrepareError, PreparedRoute,
};
use film_juicer_core::{
    capture, film,
    illuminant::{LensSampleError, LensSampleSource},
    route::ScanRoute,
};

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::var_os("JUICER_TEST_ARTIFACT_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| repository().join("out/validation/rust-core"));
        let path = root.join(format!(
            "calibration-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, bytes: &[u8]) -> PathBuf {
        let path = self.0.join("neutral.json");
        fs::write(&path, bytes).unwrap();
        path
    }
    fn json(&self, value: Value) -> PathBuf {
        self.write(&serde_json::to_vec(&value).unwrap())
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).expect("remove calibration test directory");
    }
}

const PRINTS: &[&str] = &[
    "fujifilm_crystal_archive_typeii",
    "kodak_2383",
    "kodak_2393",
    "kodak_ektacolor_edge",
    "kodak_endura_premier",
    "kodak_portra_endura",
    "kodak_supra_endura",
    "kodak_ultra_endura",
];
const FILMS: &[&str] = &[
    "fujifilm_c200",
    "fujifilm_pro_400h",
    "fujifilm_provia_100f",
    "fujifilm_velvia_100",
    "fujifilm_xtra_400",
    "kodak_ektachrome_100",
    "kodak_ektar_100",
    "kodak_gold_200",
    "kodak_kodachrome_64",
    "kodak_portra_160",
    "kodak_portra_400",
    "kodak_portra_800",
    "kodak_portra_800_push1",
    "kodak_portra_800_push2",
    "kodak_ultramax_400",
    "kodak_verita_200d",
    "kodak_vision3_200t",
    "kodak_vision3_250d",
    "kodak_vision3_500t",
    "kodak_vision3_50d",
];

const CANON: &str = "filters/lens_transmission/canon/canon_24_f28_is.csv";
const KG3: &str = "filters/heat_absorbing/schott/KG3.csv";
const FILM: &str = "profiles/kodak_portra_400.json";
const PAPER: &str = "profiles/kodak_portra_endura.json";
const CALIBRATION: &str = "filters/neutral_print_filters.json";

fn print_resources(directory: &Directory) {
    let resources = repository().join("Resources");
    for filename in [
        "cie1931_2deg.csv",
        FILM,
        PAPER,
        "luts/spectral_upsampling/mallett2019_basis.npy",
        "illuminants/D65.csv",
        "illuminants/D55.csv",
        "illuminants/D50.csv",
        "illuminants/T.csv",
        "illuminants/K75P.csv",
        KG3,
        CANON,
    ] {
        let target = directory.0.join(filename);
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        fs::copy(resources.join(filename), target).unwrap();
    }
}

fn print_params() -> capture::Params {
    let mut params = capture::defaults();
    params.film_profile_key = "kodak_portra_400".into();
    params.print_profile_key = "kodak_portra_endura".into();
    params.scan_route = ScanRoute::NegativePrint;
    params.spectral_upsampling_mode = 1;
    params.enlarger_illuminant = 3;
    params
}

fn set_illuminant(directory: &Directory, profile: &str, field: &str, label: &str) {
    let path = directory.0.join(profile);
    let mut document: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    document["info"][field] = json!(label);
    fs::write(path, serde_json::to_vec(&document).unwrap()).unwrap();
}

#[test]
fn print_illuminant_retains_selected_lens_cause() {
    let directory = Directory::new();
    print_resources(&directory);
    set_illuminant(&directory, FILM, "reference_illuminant", "D65");
    let mut params = print_params();
    params.enlarger_illuminant = 4;
    let state = recipe::prepare(&Assets::new(directory.0.clone()), &params).unwrap();
    let PreparedRoute::Print(print) = state.route() else {
        panic!("expected Print preparation");
    };
    assert_eq!(print.illuminant_key(), "TH-KG3-L");

    for (filter, source) in [
        (CANON, LensSampleSource::Canon),
        (KG3, LensSampleSource::Kg3),
    ] {
        let target = directory.0.join(filter);
        for (samples, sample, nm) in [
            ("385, 95\n780, 95\n", 0, 380),
            ("380, 95\n775, 95\n", 80, 780),
        ] {
            fs::write(&target, samples).unwrap();
            let assets = Assets::new(directory.0.clone());
            let Err(
                error @ PrepareError::LensIlluminant {
                    operation: LensOperation::PrintEnlarger,
                    error: cause,
                },
            ) = recipe::prepare(&assets, &params)
            else {
                panic!("expected typed enlarger lens failure for {filter} at {nm} nm");
            };
            assert_eq!(cause, LensSampleError { source, sample });
            assert!(
                error
                    .to_string()
                    .contains(&format!("sample {sample} ({nm} nm)"))
            );
            assert_eq!(
                error.source().unwrap().downcast_ref::<LensSampleError>(),
                Some(&cause)
            );

            params.enlarger_illuminant = 3;
            let plain = recipe::prepare(&assets, &params);
            if source == LensSampleSource::Canon {
                assert!(plain.is_ok());
            } else {
                assert!(matches!(
                    plain,
                    Err(PrepareError::Control(ControlError::PrintIlluminant))
                ));
            }
            params.enlarger_illuminant = 0;
            assert!(recipe::prepare(&assets, &params).is_ok());
            params.scan_route = ScanRoute::NegativeDirect;
            params.enlarger_illuminant = 4;
            assert!(recipe::prepare(&assets, &params).is_ok());
            params.scan_route = ScanRoute::NegativePrint;
        }
        fs::copy(repository().join("Resources").join(filter), target).unwrap();
    }
}

#[test]
fn illuminant_failure_is_partial_and_retried_after_source_release() {
    let directory = Directory::new();
    print_resources(&directory);
    let lens_path = directory.0.join(CANON);
    fs::write(&lens_path, "385, 95\n780, 95\n").unwrap();
    let assets = Assets::new(directory.0.clone());
    let failed = assets.illuminants().unwrap();
    let cause = LensSampleError {
        source: LensSampleSource::Canon,
        sample: 0,
    };
    assert_eq!(failed.tungsten_kg3_lens(), Err(cause));
    assert!(failed.tungsten_kg3().is_some());
    assert!(!std::sync::Arc::ptr_eq(
        &failed,
        &assets.illuminants().unwrap()
    ));

    fs::copy(repository().join("Resources").join(CANON), lens_path).unwrap();
    assets.release_cached_payloads().unwrap();
    let repaired = assets.illuminants().unwrap();
    assert!(
        repaired
            .tungsten_kg3_lens()
            .unwrap()
            .unwrap()
            .iter()
            .all(|sample| sample.is_finite())
    );
    assert!(std::sync::Arc::ptr_eq(
        &repaired,
        &assets.illuminants().unwrap()
    ));
    assert_eq!(failed.tungsten_kg3_lens(), Err(cause));
    assert_eq!(failed.d65(), repaired.d65());

    for filter in [KG3, CANON] {
        fs::write(directory.0.join(filter), "380, 95\n780, 95\n").unwrap();
    }
    assets.release_cached_payloads().unwrap();
    let margin = assets.illuminants().unwrap();
    assert!(margin.tungsten_kg3().is_none());
    assert!(
        margin
            .tungsten_kg3_lens()
            .unwrap()
            .unwrap()
            .iter()
            .all(|sample| sample.is_finite())
    );
    let mut params = print_params();
    params.enlarger_illuminant = 4;
    assert!(recipe::prepare(&assets, &params).is_ok());

    for filter in [CANON, KG3] {
        fs::remove_file(directory.0.join(filter)).unwrap();
        assets.release_cached_payloads().unwrap();
        assert_eq!(assets.illuminants().unwrap().tungsten_kg3_lens(), Ok(None));
        assert!(matches!(
            recipe::prepare(&assets, &params),
            Err(PrepareError::Control(ControlError::PrintIlluminant))
        ));
        fs::copy(
            repository().join("Resources").join(filter),
            directory.0.join(filter),
        )
        .unwrap();
    }
}

#[test]
fn illuminant_admission_preserves_route_and_input_precedence() {
    let directory = Directory::new();
    print_resources(&directory);
    set_illuminant(&directory, FILM, "reference_illuminant", "TH-KG3");
    let mut params = print_params();
    assert!(recipe::prepare(&Assets::new(directory.0.clone()), &params).is_ok());
    fs::write(directory.0.join(CANON), "380, 95\n775, 95\n").unwrap();
    let assets = Assets::new(directory.0.clone());
    assert!(matches!(
        recipe::prepare(&assets, &params),
        Err(PrepareError::LensIlluminant {
            operation: LensOperation::FilmSensitivity,
            error: LensSampleError {
                source: LensSampleSource::Canon,
                sample: 80
            },
        })
    ));
    params.print_gamma_factor = 0.0;
    assert!(matches!(
        recipe::prepare(&assets, &params),
        Err(PrepareError::Control(ControlError::PrintGamma))
    ));
    fs::write(directory.0.join(CALIBRATION), "[]").unwrap();
    assert!(matches!(
        recipe::prepare(&Assets::new(directory.0.clone()), &params),
        Err(PrepareError::Calibration(_))
    ));
    fs::remove_file(directory.0.join(CALIBRATION)).unwrap();
    params.print_gamma_factor = 1.0;
    params.spectral_upsampling_mode = 99;
    assert!(matches!(
        recipe::prepare(&assets, &params),
        Err(PrepareError::Control(ControlError::ReconstructionMethod))
    ));

    let hanatos = "luts/spectral_upsampling/irradiance_xy_tc.npy";
    fs::copy(
        repository().join("Resources").join(hanatos),
        directory.0.join(hanatos),
    )
    .unwrap();
    fs::copy(
        repository().join("Resources").join(CANON),
        directory.0.join(CANON),
    )
    .unwrap();
    fs::write(directory.0.join(KG3), "385, 95\n780, 95\n").unwrap();
    let assets = Assets::new(directory.0.clone());
    params.spectral_upsampling_mode = 0;
    assert!(matches!(
        recipe::prepare(&assets, &params),
        Err(PrepareError::Input(
            film::input::Error::MissingProjectionWhite
        ))
    ));
}

#[test]
fn viewing_illuminant_reports_the_selected_medium() {
    let directory = Directory::new();
    print_resources(&directory);
    set_illuminant(&directory, FILM, "reference_illuminant", "D65");
    set_illuminant(&directory, FILM, "viewing_illuminant", "TH-KG3-L");
    set_illuminant(&directory, PAPER, "viewing_illuminant", "TH-KG3-L");
    let mut params = print_params();
    for route in [ScanRoute::NegativeDirect, ScanRoute::NegativePrint] {
        params.scan_route = route;
        assert!(recipe::prepare(&Assets::new(directory.0.clone()), &params).is_ok());
    }
    fs::write(directory.0.join(CANON), "385, 95\n780, 95\n").unwrap();
    let assets = Assets::new(directory.0.clone());
    for (route, operation) in [
        (ScanRoute::NegativeDirect, LensOperation::FilmViewing),
        (ScanRoute::NegativePrint, LensOperation::PrintViewing),
    ] {
        params.scan_route = route;
        let Err(PrepareError::LensIlluminant {
            operation: actual,
            error,
        }) = recipe::prepare(&assets, &params)
        else {
            panic!("expected viewing illuminant failure for {route:?}");
        };
        assert_eq!(actual, operation);
        assert_eq!(
            error,
            LensSampleError {
                source: LensSampleSource::Canon,
                sample: 0
            }
        );
    }
}

#[test]
fn print_preparation_retains_calibration_cause() {
    let directory = Directory::new();
    print_resources(&directory);
    let path = directory.0.join(CALIBRATION);
    let mut params = print_params();

    for (input, field, diagnostic, selection) in [
        (
            "[]",
            Field::Root,
            "The neutral print calibration file must contain an object of print profiles.",
            None,
        ),
        (
            r#"{"kodak_portra_endura":{"TH-KG3":{"kodak_portra_400":[1,2]}}}"#,
            Field::CmyCc,
            "The neutral print calibration requires three CMY filter values for the selected profiles and illuminant.",
            Some(["kodak_portra_endura", "TH-KG3", "kodak_portra_400"]),
        ),
    ] {
        fs::write(&path, input).unwrap();
        // Calibration is evaluated before Print gamma.
        params.print_gamma_factor = 0.0;
        let assets = Assets::new(directory.0.clone());
        let Err(error @ PrepareError::Calibration(_)) = recipe::prepare(&assets, &params) else {
            panic!("expected calibration to be the first failure");
        };
        assert_eq!(error.to_string(), diagnostic);
        let wrapper = error
            .source()
            .unwrap()
            .downcast_ref::<CalibrationError>()
            .unwrap();
        assert!(matches!(
            (wrapper, field),
            (CalibrationError::Resource(_), Field::Root)
                | (CalibrationError::Entry(_), Field::CmyCc)
        ));
        let cause = wrapper
            .source()
            .unwrap()
            .downcast_ref::<calibration::Error>()
            .unwrap();
        assert_eq!(cause.path(), path);
        assert_eq!(cause.selection(), selection);
        assert_eq!(cause.kind(), ErrorKind::Malformed(field));
    }

    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();
    let Err(error @ PrepareError::Calibration(_)) =
        recipe::prepare(&Assets::new(directory.0.clone()), &params)
    else {
        panic!("expected calibration resource read failure");
    };
    assert_eq!(
        error.to_string(),
        "Film-Juicer could not read the neutral print calibration file."
    );
    let wrapper = error
        .source()
        .unwrap()
        .downcast_ref::<CalibrationError>()
        .unwrap();
    assert!(matches!(wrapper, CalibrationError::Resource(_)));
    let cause = wrapper
        .source()
        .unwrap()
        .downcast_ref::<calibration::Error>()
        .unwrap();
    assert_eq!(cause.path(), path);
    assert_eq!(cause.selection(), None);
    assert!(matches!(cause.kind(), ErrorKind::Read(_)));
    fs::remove_dir(&path).unwrap();

    params.print_gamma_factor = 1.0;
    for expected in [Calibration::MissingFile, Calibration::MissingEntry] {
        if expected == Calibration::MissingEntry {
            fs::write(&path, "{}").unwrap();
        }
        let state = recipe::prepare(&Assets::new(directory.0.clone()), &params).unwrap();
        let PreparedRoute::Print(print) = state.route() else {
            panic!("expected Print preparation");
        };
        assert_eq!(print.calibration(), expected);
    }
}

#[test]
fn bundled_calibration() {
    let calibration =
        load_neutral_calibration(repository().join("Resources/filters/neutral_print_filters.json"))
            .unwrap();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let ids: Vec<String> = PRINTS
        .iter()
        .flat_map(|print| {
            FILMS
                .iter()
                .map(move |film| format!("{print}/{film}/TH-KG3"))
        })
        .collect();
    let cases_ids: Vec<_> = IntoIterator::into_iter(&ids)
        .map(|id| AsRef::<str>::as_ref(&id).to_owned())
        .collect();
    assert!(
        !cases_ids.is_empty(),
        "empty case set: {}",
        "bundled-print-film-lookups"
    );
    let cases_count = cases_ids.len();
    let mut cases_remaining = cases_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        cases_remaining.len(),
        cases_count,
        "duplicate case IDs: {}",
        "bundled-print-film-lookups"
    );
    for print in PRINTS {
        for film in FILMS {
            let row = AsRef::<str>::as_ref(&(format!("{print}/{film}/TH-KG3"))).to_owned();
            let cmy = calibration.lookup(print, "TH-KG3", film).unwrap().unwrap();
            for byte in cmy.into_iter().flat_map(f32::to_le_bytes) {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
            assert!(
                cases_remaining.remove(&row),
                "unexpected or repeated comparison: {row}"
            );
        }
    }
    assert!(
        cases_remaining.is_empty(),
        "missing comparisons: {cases_remaining:?}"
    );
    assert_eq!(PRINTS.len() * FILMS.len(), 160);
    assert_eq!(hash, 0x3ef4_3845_b118_f2f9);
    let cmy = calibration
        .lookup("kodak_portra_endura", "TH-KG3", "kodak_portra_400")
        .unwrap()
        .unwrap();
    assert_eq!(cmy.map(f32::to_bits), [0, 1112497324, 1112343655]);
}

#[test]
fn missing_file_and_entry() {
    let directory = Directory::new();
    let path = directory.0.join("missing.json");
    let error = load_neutral_calibration(&path).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::MissingFile);
    assert_eq!(error.path(), path);
    assert_eq!(error.selection(), None);
    assert!(error.to_string().contains("missing.json"));
    let calibration =
        load_neutral_calibration(directory.json(json!({"paper":{"light":{"film":[1,2,3]}}})))
            .unwrap();
    let selections = [
        ["missing", "light", "film"],
        ["paper", "missing", "film"],
        ["paper", "light", "missing"],
        ["Paper", "light", "film"],
    ];
    let ids: Vec<String> = selections
        .iter()
        .enumerate()
        .map(|(i, _)| format!("missing-selection/{i}"))
        .collect();
    let rows_ids: Vec<_> = IntoIterator::into_iter(&ids)
        .map(|id| AsRef::<str>::as_ref(&id).to_owned())
        .collect();
    assert!(
        !rows_ids.is_empty(),
        "empty case set: {}",
        "missing-calibration-selection-paths"
    );
    let rows_count = rows_ids.len();
    let mut rows_remaining = rows_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        rows_remaining.len(),
        rows_count,
        "duplicate case IDs: {}",
        "missing-calibration-selection-paths"
    );
    for (keys, id) in selections.into_iter().zip(&ids) {
        let row = AsRef::<str>::as_ref(&(id)).to_owned();
        assert_eq!(calibration.lookup(keys[0], keys[1], keys[2]).unwrap(), None);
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
fn selected_branch_errors() {
    let directory = Directory::new();
    let cases = [
        (json!({"paper":[]}), Field::PrintProfile),
        (json!({"paper":{"light":null}}), Field::PrintIlluminant),
        (json!({"paper":{"light":{"film":{}}}}), Field::CmyCc),
        (json!({"paper":{"light":{"film":[1,2]}}}), Field::CmyCc),
        (json!({"paper":{"light":{"film":[1,2,3,4]}}}), Field::CmyCc),
        (json!({"paper":{"light":{"film":[1,null,3]}}}), Field::CmyCc),
        (json!({"paper":{"light":{"film":[1,true,3]}}}), Field::CmyCc),
        (json!({"paper":{"light":{"film":[1,"2",3]}}}), Field::CmyCc),
    ];
    let ids: Vec<String> = (0..cases.len())
        .map(|i| format!("selected-malformed-branch/{i}"))
        .collect();
    let rows_ids: Vec<_> = IntoIterator::into_iter(&ids)
        .map(|id| AsRef::<str>::as_ref(&id).to_owned())
        .collect();
    assert!(
        !rows_ids.is_empty(),
        "empty case set: {}",
        "selected-calibration-branch-errors"
    );
    let rows_count = rows_ids.len();
    let mut rows_remaining = rows_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        rows_remaining.len(),
        rows_count,
        "duplicate case IDs: {}",
        "selected-calibration-branch-errors"
    );
    for ((root, field), id) in cases.into_iter().zip(&ids) {
        let row = AsRef::<str>::as_ref(&(id)).to_owned();
        let path = directory.json(root);
        let calibration = load_neutral_calibration(&path).unwrap();
        let error = calibration.lookup("paper", "light", "film").unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Malformed(field));
        assert_eq!(error.path(), path);
        assert_eq!(error.selection(), Some(["paper", "light", "film"]));
        assert!(error.to_string().contains("paper/light/film"));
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
fn unused_malformed_branches() {
    let directory = Directory::new();
    let path = directory.json(json!({
        "paper":{"light":{"film":[0,88.428,105.3677],"bad":[null]},"bad":null},
        "bad":[]
    }));
    let calibration = load_neutral_calibration(path).unwrap();
    let selections = [
        ["bad", "light", "film"],
        ["paper", "bad", "film"],
        ["paper", "light", "bad"],
    ];
    let ids: Vec<String> = (0..selections.len())
        .map(|i| format!("unused-malformed-branch/{i}"))
        .collect();
    let rows_ids: Vec<_> = IntoIterator::into_iter(&ids)
        .map(|id| AsRef::<str>::as_ref(&id).to_owned())
        .collect();
    assert!(
        !rows_ids.is_empty(),
        "empty case set: {}",
        "unused-malformed-calibration-branches"
    );
    let rows_count = rows_ids.len();
    let mut rows_remaining = rows_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        rows_remaining.len(),
        rows_count,
        "duplicate case IDs: {}",
        "unused-malformed-calibration-branches"
    );
    for (keys, id) in selections.into_iter().zip(&ids) {
        let row = AsRef::<str>::as_ref(&(id)).to_owned();
        assert!(calibration.lookup(keys[0], keys[1], keys[2]).is_err());
        let cmy = calibration
            .lookup("paper", "light", "film")
            .unwrap()
            .unwrap();
        assert_eq!(cmy.map(f32::to_bits), [0, 1118886691, 1121107011]);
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
fn coefficient_conversion_bits() {
    let directory = Directory::new();
    let cases = [
        // Literal just above the f32 midpoint first rounds to that midpoint in f64.
        (
            b"{\"p\":{\"i\":{\"f\":[-0,-0.0,1.000000059604644775390626]}}}".as_slice(),
            [0x80000000, 0x80000000, 0x3f800000],
        ),
        (
            b"{\"p\":{\"i\":{\"f\":[1e300,-1e300,1e-300]}}}",
            [0x7f800000, 0xff800000, 0],
        ),
        (
            b"{\"p\":{\"i\":{\"f\":[-0e0,1e-0,1.000000059604645]}}}",
            [0x80000000, 0x3f800000, 0x3f800001],
        ),
    ];
    let ids = [
        "negative-zero-midpoint",
        "f64-overflow-underflow",
        "decimal-midpoint-neighbor",
    ];
    let rows_ids: Vec<_> = IntoIterator::into_iter(ids)
        .map(|id| AsRef::<str>::as_ref(&id).to_owned())
        .collect();
    assert!(
        !rows_ids.is_empty(),
        "empty case set: {}",
        "calibration-coefficient-conversion"
    );
    let rows_count = rows_ids.len();
    let mut rows_remaining = rows_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        rows_remaining.len(),
        rows_count,
        "duplicate case IDs: {}",
        "calibration-coefficient-conversion"
    );
    for ((bytes, expected), id) in cases.into_iter().zip(ids) {
        let row = AsRef::<str>::as_ref(&(id)).to_owned();
        let calibration = load_neutral_calibration(directory.write(bytes)).unwrap();
        assert_eq!(
            calibration
                .lookup("p", "i", "f")
                .unwrap()
                .unwrap()
                .map(f32::to_bits),
            expected
        );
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
fn malformed_root() {
    let directory = Directory::new();
    let documents = [
        b"".as_slice(),
        b"{",
        b"[]",
        b"null",
        b"{} trailing",
        b"{\"unused\":1e999}",
        b"{\"unused\":NaN}",
    ];
    let ids: Vec<String> = (0..documents.len())
        .map(|i| format!("malformed-json/{i}"))
        .collect();
    let rows_ids: Vec<_> = IntoIterator::into_iter(&ids)
        .map(|id| AsRef::<str>::as_ref(&id).to_owned())
        .collect();
    assert!(
        !rows_ids.is_empty(),
        "empty case set: {}",
        "malformed-calibration-root-documents"
    );
    let rows_count = rows_ids.len();
    let mut rows_remaining = rows_ids
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        rows_remaining.len(),
        rows_count,
        "duplicate case IDs: {}",
        "malformed-calibration-root-documents"
    );
    for (bytes, id) in documents.into_iter().zip(&ids) {
        let row = AsRef::<str>::as_ref(&(id)).to_owned();
        let error = load_neutral_calibration(directory.write(bytes)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Malformed(Field::Root));
        assert_eq!(error.selection(), None);
        assert!(
            rows_remaining.remove(&row),
            "unexpected or repeated comparison: {row}"
        );
    }
    assert!(
        rows_remaining.is_empty(),
        "missing comparisons: {rows_remaining:?}"
    );
    let calibration =
        load_neutral_calibration(directory.write(b"\xef\xbb\xbf{\"p\":{\"i\":{\"f\":[1,2,3]}}}"))
            .unwrap();
    assert_eq!(
        calibration.lookup("p", "i", "f").unwrap(),
        Some([1.0, 2.0, 3.0])
    );
}

#[test]
fn existing_unreadable_resource() {
    let directory = Directory::new();
    let error = load_neutral_calibration(&directory.0).unwrap_err();
    assert!(matches!(error.kind(), ErrorKind::Read(_)));
    assert_eq!(error.path(), directory.0);
}
