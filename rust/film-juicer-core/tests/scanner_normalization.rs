//! Characterization of the separate scanner white and weight reductions.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use film_juicer_core::assets::Assets;
use film_juicer_core::film::grain::grain_v2::{Controls, Raster, Selection};
use film_juicer_core::profile::Polarity;
use film_juicer_core::recipe::{
    self, ControlError, PrepareError, PreparedRoute, RenderFrame, RenderState,
};
use film_juicer_core::route::ScanRoute;
use film_juicer_core::scanner::NormalizationError;
use film_juicer_core::spectral::{self, Observer, Tables, WhiteError};
use film_juicer_core::{capture, hash};
use serde_json::{Value, json};

const WHITE_Y: u32 = 0x337f_fffe;

fn lanes(first: f32, second: f32) -> [f32; 81] {
    let mut samples = [0.0; 81];
    samples[..2].copy_from_slice(&[first, second]);
    samples
}

fn observer(weights: &[f32; 81]) -> Observer<'_> {
    Observer {
        x: weights,
        y: weights,
        z: weights,
    }
}

fn tables(illuminant: &[f32; 81], weights: &[f32; 81], illuminant_hash: u64) -> Tables {
    spectral::build_tables(spectral::Input {
        dyes_cmy: &[[0.0; 3]; 81],
        observer: observer(weights),
        illuminant,
        baseline: None,
        illuminant_hash,
    })
}

fn cancellation() -> ([f32; 81], [f32; 81]) {
    let mut illuminant = [1.0; 81];
    illuminant[0] = 1.0_f32.next_up();
    (illuminant, lanes(1.0_f32.next_down(), -1.0))
}

fn assert_cancelling_table(tables: &Tables) {
    for lane in tables.weighted_xyz() {
        assert_eq!(lane.map(f32::to_bits), lanes(1.0, -1.0).map(f32::to_bits));
    }
    assert_eq!(tables.white_xyz().map(f32::to_bits), [0; 3]);
    assert_eq!(tables.inv_yn().to_bits(), 1.0_f32.to_bits());
}

#[test]
fn scanner_spectral_reductions_round_products_at_different_boundaries() {
    let (illuminant, weights) = cancellation();
    let white = spectral::integrate_white(observer(&weights), &illuminant).unwrap();
    assert_eq!(white.xyz().map(f32::to_bits), [1.0_f32.to_bits(); 3]);
    assert_eq!(white.xy().map(f32::to_bits), [0x3eaa_aaab; 2]);

    let mut identity_samples = [1.0; 82];
    identity_samples[0] = f32::from_bits(0x3f80_0001);
    // The widened Y, (1 + 2^-23) * (1 - 2^-24) - 1, occupies slot 81.
    identity_samples[81] = f32::from_bits(WHITE_Y);
    assert_eq!(white.hash(), hash::finite_f32s(&identity_samples).unwrap());
    assert_ne!(white.hash(), 0);

    let tables = tables(&illuminant, &weights, white.hash());
    assert_cancelling_table(&tables);
    assert_eq!(tables.illuminant_hash(), white.hash());
    assert_ne!(tables.hash(), 0);
}

#[test]
fn scanner_spectral_reciprocal_and_white_rejection_boundaries() {
    let unit = [1.0; 81];
    for (weights, inverse, xyz) in [
        (lanes(2.0, 0.0), 0.5_f32, 1.0_f32),
        (lanes(-2.0, 0.0), 1.0, -2.0),
        (lanes(-0.0, 0.0), 1.0, 0.0),
        (lanes(1.0, -1.0), 1.0, 0.0),
        (lanes(f32::from_bits(1), 0.0), f32::INFINITY, f32::INFINITY),
    ] {
        let table = tables(&unit, &weights, 0);
        assert_eq!(table.inv_yn().to_bits(), inverse.to_bits());
        assert_eq!(table.white_xyz().map(f32::to_bits), [xyz.to_bits(); 3]);
        let white = spectral::integrate_white(observer(&weights), &unit);
        if weights[0] + weights[1] > 0.0 {
            assert_eq!(
                white.unwrap().xyz().map(f32::to_bits),
                [1.0_f32.to_bits(); 3]
            );
        } else {
            assert!(matches!(white, Err(WhiteError::InvalidLuminance(_))));
        }
    }

    let doubled = [2.0; 81];
    let overflow = lanes(f32::MAX, 0.0);
    let table = tables(&doubled, &overflow, 0);
    assert_eq!(
        table.weighted_xyz()[1][0].to_bits(),
        f32::INFINITY.to_bits()
    );
    assert_eq!(table.inv_yn().to_bits(), 0);
    assert!(table.white_xyz().iter().all(|sample| sample.is_nan()));
    assert!(matches!(
        spectral::integrate_white(observer(&overflow), &doubled),
        Err(WhiteError::NonfiniteHashOperand)
    ));

    let cancelling_overflow = lanes(f32::MAX, -f32::MAX);
    let table = tables(&doubled, &cancelling_overflow, 0);
    assert_eq!(
        table.weighted_xyz()[1][1].to_bits(),
        f32::NEG_INFINITY.to_bits()
    );
    assert_eq!(table.inv_yn().to_bits(), 1.0_f32.to_bits());
    assert!(table.white_xyz().iter().all(|sample| sample.is_nan()));
    assert!(
        matches!(spectral::integrate_white(observer(&cancelling_overflow), &doubled), Err(WhiteError::InvalidLuminance(sum)) if sum == 0.0)
    );

    for sample in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let weights = lanes(sample, 0.0);
        assert!(matches!(
            spectral::integrate_white(observer(&weights), &unit),
            Err(WhiteError::NonfiniteSample)
        ));
        let table = tables(&unit, &weights, 0);
        let expected = if sample == f32::INFINITY {
            0
        } else {
            1.0_f32.to_bits()
        };
        assert_eq!(table.inv_yn().to_bits(), expected);
        if sample == f32::NEG_INFINITY {
            assert_eq!(
                table.white_xyz().map(f32::to_bits),
                [f32::NEG_INFINITY.to_bits(); 3]
            );
        } else {
            assert!(table.white_xyz().iter().all(|sample| sample.is_nan()));
        }
    }
}

struct Directory(PathBuf);
impl Drop for Directory {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).expect("remove scanner normalization test directory");
    }
}

fn write_synthetic_resources(directory: &Path, viewing: &[f32; 81], weights: &[f32; 81]) {
    let resources = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources");
    for (profile, film) in [
        ("profiles/kodak_portra_400.json", true),
        ("profiles/kodak_ektachrome_100.json", true),
        ("profiles/kodak_portra_endura.json", false),
    ] {
        let path = directory.join(profile);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut document: Value =
            serde_json::from_slice(&fs::read(resources.join(profile)).unwrap()).unwrap();
        if film {
            document["info"]["reference_illuminant"] = json!("D65");
        }
        document["info"]["viewing_illuminant"] = json!("D55");
        fs::write(path, serde_json::to_vec(&document).unwrap()).unwrap();
    }
    for path in [
        "luts/spectral_upsampling/mallett2019_basis.npy",
        "grain/ektachrome-100/manifest.json",
        "grain/ektachrome-100/records.f32",
        "grain/ektachrome-100/sums.f32",
    ] {
        let target = directory.join(path);
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        fs::copy(resources.join(path), target).unwrap();
    }

    let mut reference = [1.0; 81];
    reference[0] = 2.0;
    reference[2] = 0.0;
    let mut cmf = String::new();
    let mut viewing_csv = String::new();
    let mut reference_csv = String::new();
    for index in 0..weights.len() {
        let nm = 380 + 5 * index;
        let weight = weights[index];
        writeln!(cmf, "{nm},{weight},{weight},{weight}").unwrap();
        writeln!(viewing_csv, "{nm},{}", viewing[index]).unwrap();
        writeln!(reference_csv, "{nm},{}", reference[index]).unwrap();
    }
    fs::create_dir(directory.join("illuminants")).unwrap();
    fs::write(directory.join("cie1931_2deg.csv"), cmf).unwrap();
    fs::write(directory.join("illuminants/D65.csv"), reference_csv).unwrap();
    fs::write(directory.join("illuminants/D55.csv"), viewing_csv).unwrap();
}

fn test_directory(case: &str) -> Directory {
    let root = std::env::var_os("JUICER_TEST_ARTIFACT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../out/validation/rust-core")
        });
    Directory(root.join(format!(
        "scanner-normalization-{case}-{}",
        std::process::id()
    )))
}

fn synthetic_params(route: ScanRoute, enabled: bool) -> capture::Params {
    let film = match route {
        ScanRoute::NegativeDirect | ScanRoute::NegativePrint => "kodak_portra_400",
        ScanRoute::PositiveDirect | ScanRoute::PositivePrint => "kodak_ektachrome_100",
    };
    capture::Params {
        film_profile_key: film.into(),
        print_profile_key: "kodak_portra_endura".into(),
        spectral_upsampling_mode: 1,
        enlarger_illuminant: 7,
        output_gamut_compression_enabled: 0,
        scan_route: route,
        scanner_black_correction: i32::from(enabled),
        scanner_white_correction: i32::from(enabled),
        ..capture::defaults()
    }
}

fn assert_scanner_normalization_error(
    result: Result<RenderState, PrepareError>,
    params: &capture::Params,
    expected_y_sum: f32,
) {
    let Err(error) = result else {
        panic!("expected scanner rejection for {:?}", params.scan_route);
    };
    let PrepareError::ScannerNormalization {
        route,
        profile_key,
        error: cause,
    } = &error
    else {
        panic!(
            "expected scanner normalization for {:?}, got {error:?}",
            params.scan_route
        );
    };
    assert_eq!(*route, params.scan_route);
    let is_print = matches!(route, ScanRoute::NegativePrint | ScanRoute::PositivePrint);
    let expected_key = if is_print {
        &params.print_profile_key
    } else {
        &params.film_profile_key
    };
    assert_eq!(profile_key, expected_key);
    match (expected_y_sum == 0.0, cause) {
        (true, NormalizationError::InvalidRoundedYSum(sum)) => {
            assert_eq!(sum.to_bits(), expected_y_sum.to_bits());
        }
        (
            false,
            NormalizationError::InvalidReciprocal {
                rounded_y_sum,
                reciprocal,
            },
        ) => {
            assert_eq!(rounded_y_sum.to_bits(), expected_y_sum.to_bits());
            assert_eq!(reciprocal.to_bits(), f32::INFINITY.to_bits());
        }
        _ => panic!("unexpected normalization cause: {error:?}"),
    }
    let message = error.to_string();
    assert!(message.contains(expected_key) && message.contains(&cause.to_string()));
    assert!(
        std::error::Error::source(&error)
            .unwrap()
            .is::<NormalizationError>()
    );
}

#[test]
fn scanner_normalization_rejects_cancellation_and_reciprocal_overflow_before_correction() {
    for (case, expected_y_sum) in [("cancellation", 0.0), ("reciprocal", f32::from_bits(1))] {
        let directory = test_directory(case);
        let (viewing, mut weights) = cancellation();
        weights[2] = expected_y_sum;
        write_synthetic_resources(&directory.0, &viewing, &weights);
        let assets = Assets::new(directory.0.clone());
        for route in [
            ScanRoute::NegativeDirect,
            ScanRoute::PositiveDirect,
            ScanRoute::NegativePrint,
            ScanRoute::PositivePrint,
        ] {
            for enabled in [false, true] {
                let params = synthetic_params(route, enabled);
                assert_scanner_normalization_error(
                    recipe::prepare(&assets, &params),
                    &params,
                    expected_y_sum,
                );
            }
        }
        let mut params = synthetic_params(ScanRoute::PositiveDirect, false);
        params.grain_v2 = Selection::GrainV2(Controls {
            amount_ev: 0.0,
            texel_pitch_um: 1.0,
            chroma_fraction: 1.0,
        });
        let frame = RenderFrame::Ordinary(Raster {
            rendered_long_edge_px: 1920,
            candidate_full_grid: None,
        });
        assert_scanner_normalization_error(
            recipe::prepare_for_frame(&assets, &params, frame),
            &params,
            expected_y_sum,
        );
    }
}

#[test]
fn scanner_normalization_preserves_earlier_control_and_integrated_white_failures() {
    let (viewing, weights) = cancellation();
    let directory = test_directory("controls");
    write_synthetic_resources(&directory.0, &viewing, &weights);
    let assets = Assets::new(directory.0.clone());
    for (route, expected) in [
        (ScanRoute::NegativeDirect, ControlError::DirectScanner),
        (ScanRoute::PositivePrint, ControlError::PrintInput),
    ] {
        let mut params = synthetic_params(route, true);
        params.scanner_black_level = f64::NAN;
        assert!(
            matches!(recipe::prepare(&assets, &params), Err(PrepareError::Control(error)) if error == expected)
        );
    }

    let directory = test_directory("integrated-white");
    let mut viewing = viewing;
    viewing[0] = 1.0;
    write_synthetic_resources(&directory.0, &viewing, &weights);
    let assets = Assets::new(directory.0.clone());
    let params = synthetic_params(ScanRoute::PositivePrint, true);
    assert!(matches!(
        recipe::prepare(&assets, &params),
        Err(PrepareError::Control(ControlError::ScannerPayload(
            ScanRoute::PositivePrint
        )))
    ));
}

#[test]
fn bundled_profiles_admit_scanner_normalization() {
    let resources = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources");
    let assets = Assets::new(resources);
    let catalog = assets.catalog().unwrap();
    assert!(
        catalog.unavailable().is_empty(),
        "{:?}",
        catalog.unavailable()
    );
    assert!(!catalog.prints().is_empty());
    for polarity in [Polarity::Negative, Polarity::Positive] {
        assert!(
            catalog
                .films()
                .iter()
                .any(|entry| entry.polarity() == polarity)
        );
    }
    for film in catalog.films() {
        let (direct, print) = match film.polarity() {
            Polarity::Negative => (ScanRoute::NegativeDirect, ScanRoute::NegativePrint),
            Polarity::Positive => (ScanRoute::PositiveDirect, ScanRoute::PositivePrint),
        };
        let routes = std::iter::once((direct, None)).chain(
            catalog
                .prints()
                .iter()
                .map(|paper| (print, Some(paper.key()))),
        );
        for (route, print_key) in routes {
            for enabled in [false, true] {
                let params = capture::Params {
                    film_profile_key: film.key().into(),
                    print_profile_key: print_key.unwrap_or_default().into(),
                    spectral_upsampling_mode: 1,
                    output_gamut_compression_enabled: 0,
                    scan_route: route,
                    scanner_black_correction: i32::from(enabled),
                    scanner_white_correction: i32::from(enabled),
                    ..capture::defaults()
                };
                let film_key = film.key();
                let print_key = print_key.unwrap_or("-");
                let state = recipe::prepare(&assets, &params).unwrap_or_else(|error| {
                    panic!(
                        "{route:?} film={film_key} print={print_key} correction={enabled}: {error}"
                    );
                });
                let correction = match state.route() {
                    PreparedRoute::Direct(direct) => direct.correction(),
                    PreparedRoute::Print(print) => print.correction(),
                };
                assert_eq!(
                    correction.trace().is_some(),
                    enabled && route != ScanRoute::NegativeDirect
                );
                let scanner = state.scanner();
                let inverse = scanner.tables().inv_yn();
                assert!(inverse.is_finite() && inverse > 0.0);
                println!(
                    "scanner-profile {route:?} {film_key} {print_key} {enabled} {:08x} {:016x} {:016x} {:016x} {:016x}",
                    inverse.to_bits(),
                    scanner.tables().hash(),
                    scanner.hash(),
                    correction.hash(),
                    state.hash(),
                );
            }
        }
    }
}
