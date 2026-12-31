//! Profile-derived resources and the spectral observer shared by both routes.

use std::sync::Arc;

use super::{ControlError, PrepareError};
use crate::assets::{AssetError, Assets, Illuminants, InputHull, SpectraLut};
use crate::capture::Params;
use crate::film::input::Method;
use crate::profile::{FilmProfile, IlluminantKind};
use crate::{film, illuminant, reconstruction, spectral};

pub(super) struct Observer {
    xyz: [[f32; 81]; 3],
}
impl Observer {
    fn acquire(assets: &Assets) -> Result<Self, PrepareError> {
        let rows = assets.cmf()?;
        if rows.rows().len() != 81 {
            return Err(ControlError::ExposureTables.into());
        }
        Ok(Self {
            xyz: std::array::from_fn(|c| std::array::from_fn(|i| rows.rows()[i][c + 1])),
        })
    }
    pub(super) fn borrow(&self) -> spectral::Observer<'_> {
        spectral::Observer {
            x: &self.xyz[0],
            y: &self.xyz[1],
            z: &self.xyz[2],
        }
    }
}

type IlluminantSelection = Result<Option<[f32; 81]>, illuminant::LensSampleError>;

pub(super) fn named_illuminant(curves: &Illuminants, label: &str) -> IlluminantSelection {
    let key = illuminant::normalize_label(label);
    Ok(match key.as_str() {
        "D65" => curves.d65().copied(),
        "D55" => curves.d55().copied(),
        "D50" => curves.d50().copied(),
        "TH-KG3-L" | "THKG3L" | "TH-KG3L" => curves.tungsten_kg3_lens()?.copied(),
        "TH-KG3" | "THKG3" => curves.tungsten_kg3().copied(),
        "T" | "INCANDESCENT" => curves.tungsten().copied(),
        "K75P" | "KINOTON75P" => curves.k75p().copied(),
        "EQUAL" | "EQUALENERGY" | "EQUAL-ENERGY" => Some(illuminant::equal_energy()),
        _ => None,
    })
}
pub(super) fn profile_illuminant(
    curves: &Illuminants,
    label: &str,
    kind: IlluminantKind,
) -> IlluminantSelection {
    match kind {
        IlluminantKind::Blackbody { temperature_kelvin } => {
            Ok(Some(illuminant::blackbody(temperature_kelvin as f32)))
        }
        IlluminantKind::Named => named_illuminant(curves, label),
    }
}
fn foundation_reference(curves: &Illuminants, profile: &FilmProfile) -> IlluminantSelection {
    if let IlluminantKind::Blackbody { temperature_kelvin } =
        profile.info().reference_illuminant_kind()
    {
        return Ok(Some(illuminant::blackbody(temperature_kelvin as f32)));
    }
    let label = illuminant::normalize_label(profile.info().reference_illuminant());
    Ok(match label.as_str() {
        "D65" => curves.d65().copied(),
        "D55" => curves.d55().copied(),
        "D50" => curves.d50().copied(),
        "T" | "TUNGSTEN" => curves.tungsten().copied(),
        // Film sensitivity uses the lens-filtered curve for this profile label.
        "TH-KG3" | "TUNGSTEN-KG3" => curves.tungsten_kg3_lens()?.copied(),
        _ => None,
    })
}

pub(super) struct FoundationInput {
    pub(super) illuminants: Arc<Illuminants>,
    pub(super) development: film::Development,
    pub(super) observer: Observer,
    pub(super) reference_samples: IlluminantSelection,
    pub(super) reference_white: Option<[f32; 3]>,
    pub(super) integrated_d65: Option<[f32; 3]>,
    pub(super) reconstructed_white: Option<reconstruction::ReferenceWhite>,
    pub(super) tc_source: Option<Arc<SpectraLut>>,
    pub(super) mallett: Option<Arc<[[f32; 3]; 81]>>,
    pub(super) hull: Option<Arc<InputHull>>,
}
pub(super) fn acquire_foundation(
    assets: &Assets,
    params: &Params,
    profile: Arc<FilmProfile>,
    layers_required: bool,
    processing: film::Processing,
) -> Result<FoundationInput, PrepareError> {
    let illuminants = assets.illuminants()?;
    let development = film::Development::with_processing(
        profile,
        film::Params {
            gamma_factor: params.film_gamma_factor as f32,
            layers_required,
            requested_route: params.scan_route,
        },
        processing,
    )
    .map_err(PrepareError::Development)?;
    let profile = development.profile();
    let reference_samples = foundation_reference(&illuminants, profile);
    let observer = Observer::acquire(assets)?;
    let reference_white_samples = profile_illuminant(
        &illuminants,
        profile.info().reference_illuminant(),
        profile.info().reference_illuminant_kind(),
    );
    let reference_white = reference_white_samples
        .ok()
        .flatten()
        .and_then(|samples| optional_white(observer.borrow(), &samples));
    let mut integrated_d65 = None;
    let mut reconstructed_white = None;
    let mut tc_source = None;
    let mut mallett = None;
    match Method::from_choice(params.spectral_upsampling_mode) {
        Some(Method::Hanatos2025) => {
            let source = assets.hanatos()?;
            if params.hanatos2025_adaptation_window != 0
                && let Some(white) = reference_white
            {
                let prepared = reconstruction::reference_white(
                    source.samples(),
                    profile
                        .processing_defaults()
                        .hanatos_spectral_gaussian_blur_default,
                    white,
                );
                reconstructed_white = match prepared {
                    Ok(white) => Some(white),
                    Err(error @ reconstruction::Error::AllocationFailure) => {
                        return Err(PrepareError::ReferenceWhite(error));
                    }
                    Err(_) => None,
                };
            }
            tc_source = Some(source);
        }
        Some(Method::Mallett2019) => mallett = Some(assets.mallett()?),
        Some(method @ (Method::Arctic2026Beta04 | Method::Athanor2027)) => {
            integrated_d65 = illuminants
                .d65()
                .and_then(|samples| optional_white(observer.borrow(), samples));
            tc_source = Some(if matches!(method, Method::Athanor2027) {
                assets.athanor()?
            } else {
                assets.arctic()?
            });
        }
        None => (),
    }
    let hull = if tc_source.is_some() && params.input_compression_enabled != 0 {
        match assets.input_hull() {
            Ok(hull) => Some(hull),
            Err(AssetError::Derived(
                crate::assets::DerivedError::Hull(_) | crate::assets::DerivedError::Resource(_),
            )) => None,
            Err(error) => return Err(error.into()),
        }
    } else {
        None
    };
    Ok(FoundationInput {
        illuminants,
        development,
        observer,
        reference_samples,
        reference_white,
        integrated_d65,
        reconstructed_white,
        tc_source,
        mallett,
        hull,
    })
}

pub(super) fn spectral_input<'a>(
    profile: &'a crate::profile::ProfileTables,
    minimum: &'a [f32; 81],
    samples: &'a [f32; 81],
    white: &spectral::White,
    observer: &'a Observer,
) -> spectral::Input<'a> {
    spectral::Input {
        dyes_cmy: profile.channel_density(),
        observer: observer.borrow(),
        illuminant: samples,
        baseline: Some(spectral::Baseline {
            minimum,
            midpoint: None,
        }),
        illuminant_hash: white.hash(),
    }
}

fn optional_white(observer: spectral::Observer<'_>, illuminant: &[f32; 81]) -> Option<[f32; 3]> {
    // Film input selects the required projection white and reports its absence.
    spectral::integrate_white(observer, illuminant)
        .ok()
        .map(|white| *white.xyz())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::{Captured, ShadowControls};
    use crate::profile::{Requirement, test_film_source};
    use crate::recipe::test_support::{assets, params};
    use crate::route::ScanRoute;
    use serde_json::{Value, json};

    #[test]
    fn reconstruction_choices_keep_capture_identity_and_backing() {
        let assets = assets();
        // Double DIR, gamma and format words with window on, surface off and compression on.
        // After the default word, each column toggles just one of those controls.
        for (choice, expected_hashes) in [
            (
                0,
                [
                    0x3a75_6635_918e_8e47,
                    0xdc40_bca3_b03e_43c6,
                    0xb809_57a6_836b_6de0,
                    0x7250_bade_4b06_c16f,
                ],
            ),
            (1, [0x7a62_8897_4dc0_3841; 4]),
            (
                2,
                [
                    0xb9ef_c4f6_08ca_34b4,
                    0xb9ef_c4f6_08ca_34b4,
                    0xb9ef_c4f6_08ca_34b4,
                    0x5507_426b_3c6a_65ce,
                ],
            ),
            (-1, [0xff09_6aa6_3e55_c7d9; 4]),
        ] {
            let controls = || params(ScanRoute::NegativeDirect, choice);
            let capture_hash = |controls: Params| {
                let film_key = controls.film_profile_key.as_bytes().to_vec();
                let print_key = controls.print_profile_key.as_bytes().to_vec();
                let (admitted, hash) =
                    Captured::new(controls, film_key, print_key, 0, ShadowControls::default())
                        .admit()
                        .unwrap();
                assert_eq!(admitted.spectral_upsampling_mode, choice);
                hash
            };
            let window = || Params {
                hanatos2025_adaptation_window: 0,
                ..controls()
            };
            let mut surface = controls();
            surface.hanatos2025_adaptation_surface = 1;
            let compression = || Params {
                input_compression_enabled: 0,
                ..controls()
            };
            let hashes = [
                capture_hash(controls()),
                capture_hash(window()),
                capture_hash(surface),
                capture_hash(compression()),
            ];
            assert_eq!(hashes, expected_hashes, "choice={choice}");
            let authored = controls();
            let profile = assets.film(&authored.film_profile_key).unwrap();
            let acquired = acquire_foundation(
                &assets,
                &authored,
                Arc::clone(&profile),
                false,
                film::Processing::default(),
            )
            .unwrap();
            let without_hull = acquire_foundation(
                &assets,
                &compression(),
                Arc::clone(&profile),
                false,
                film::Processing::default(),
            )
            .unwrap();
            let without_window = acquire_foundation(
                &assets,
                &window(),
                profile,
                false,
                film::Processing::default(),
            )
            .unwrap();
            assert!(without_hull.hull.is_none());
            assert!(without_window.reconstructed_white.is_none());
            assert_eq!(acquired.hull.is_some(), matches!(choice, 0 | 2));
            assert_eq!(acquired.reconstructed_white.is_some(), choice == 0);
            assert_eq!(acquired.integrated_d65.is_some(), choice == 2);
            let backing = match choice {
                0 => {
                    let source = acquired.tc_source.as_ref().unwrap();
                    assert!(Arc::ptr_eq(source, &assets.hanatos().unwrap()));
                    assert!(acquired.mallett.is_none());
                    format!("Hanatos {:016x}", source.asset_hash())
                }
                1 => {
                    assert!(acquired.tc_source.is_none());
                    assert!(Arc::ptr_eq(
                        acquired.mallett.as_ref().unwrap(),
                        &assets.mallett().unwrap()
                    ));
                    "Mallett basis".into()
                }
                2 => {
                    let source = acquired.tc_source.as_ref().unwrap();
                    assert!(Arc::ptr_eq(source, &assets.arctic().unwrap()));
                    assert!(acquired.mallett.is_none());
                    format!("Arctic {:016x}", source.asset_hash())
                }
                _ => {
                    assert!(acquired.tc_source.is_none());
                    assert!(acquired.mallett.is_none());
                    "none".into()
                }
            };
            println!(
                "choice={choice} hash/default-window-surface-compression={hashes:016x?} backing={backing} hull={} reconstructed_white={} integrated_d65={}",
                acquired.hull.is_some(),
                acquired.reconstructed_white.is_some(),
                acquired.integrated_d65.is_some()
            );
        }
    }

    fn pinned_curve(name: &str) -> [f32; 81] {
        let manifest: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/illuminants/manifest.json"
        ))
        .unwrap();
        let order = manifest["order"].as_array().unwrap();
        let index = order.iter().position(|label| label == name).unwrap();
        // The manifest records identical words on both native producers.
        let words = include_str!("../../tests/fixtures/illuminants/linux.bits");
        assert_eq!(words.lines().count(), order.len() * 2 * 81);
        let mut samples = words.lines().skip((index * 2 + 1) * 81);
        std::array::from_fn(|_| f32::from_bits(samples.next().unwrap().parse().unwrap()))
    }

    fn expected_white(samples: &[f32; 81]) -> [f32; 3] {
        let observer = include_str!("../../../../Resources/cie1931_2deg.csv");
        assert_eq!(observer.lines().count(), samples.len());
        let mut tristimulus = [0.0_f64; 3];
        for (&sample, row) in samples.iter().zip(observer.lines()) {
            let mut channels = row.split(',').skip(1);
            for sum in &mut tristimulus {
                let matching = channels.next().unwrap().parse::<f32>().unwrap();
                *sum += f64::from(sample) * f64::from(matching);
            }
            assert!(channels.next().is_none());
        }
        tristimulus.map(|value| (value / tristimulus[1]) as f32)
    }

    #[test]
    fn foundation_samples_and_named_white_use_their_own_illuminants() {
        let assets = assets();
        let curves = assets.illuminants().unwrap();
        let params = params(ScanRoute::NegativeDirect, 1);
        let mut document: Value = serde_json::from_str(include_str!(
            "../../../../Resources/profiles/kodak_portra_400.json"
        ))
        .unwrap();
        let d55 = pinned_curve("D55");
        let tungsten = pinned_curve("T");
        let kg3 = pinned_curve("TH-KG3");
        let kg3_lens = pinned_curve("TH-KG3-L");
        assert_ne!(kg3.map(f32::to_bits), kg3_lens.map(f32::to_bits));
        assert_ne!(expected_white(&kg3), expected_white(&kg3_lens));
        let blackbody = illuminant::blackbody(3400.0);

        for (label, kind, reference, white_curve) in [
            (" th_kg3 ", IlluminantKind::Named, Some(&kg3_lens), &kg3),
            (" th-kg3_l ", IlluminantKind::Named, None, &kg3_lens),
            (" d55 ", IlluminantKind::Named, Some(&d55), &d55),
            (" t ", IlluminantKind::Named, Some(&tungsten), &tungsten),
            (
                " \tBb+3.4e3 ",
                IlluminantKind::Blackbody {
                    temperature_kelvin: 3400.0,
                },
                Some(&blackbody),
                &blackbody,
            ),
        ] {
            document["info"]["reference_illuminant"] = json!(label);
            let source = test_film_source(&document).unwrap();
            assert_eq!(source.info().reference_illuminant(), label);
            assert_eq!(source.info().reference_illuminant_kind(), kind);
            let selected = profile_illuminant(&curves, label, kind).unwrap().unwrap();
            assert_eq!(
                selected.map(f32::to_bits),
                white_curve.map(f32::to_bits),
                "{label}"
            );

            let profile = Arc::new(FilmProfile::new(source).unwrap());
            let acquired = acquire_foundation(
                &assets,
                &params,
                profile,
                false,
                film::Processing::default(),
            )
            .unwrap();
            assert_eq!(
                acquired
                    .reference_samples
                    .unwrap()
                    .map(|curve| curve.map(f32::to_bits)),
                reference.map(|curve| curve.map(f32::to_bits)),
                "{label}"
            );
            assert_eq!(
                acquired.reference_white.unwrap(),
                expected_white(white_curve),
                "{label}"
            );
        }

        // Named lookup has its own aliases and never parses raw temperatures.
        for (label, expected) in [
            ("incandescent", Some(tungsten)),
            ("th-kg3l", Some(kg3_lens)),
            ("Bb+3.4e3", None),
            ("", None),
            (" _-?! ", None),
        ] {
            assert_eq!(
                named_illuminant(&curves, label).unwrap(),
                expected,
                "{label}"
            );
        }
        document["info"]["viewing_illuminant"] = json!("invalid viewing");
        for label in ["", " _-?! ", "BB_3400", "incandescent", "th-kg3l"] {
            document["info"]["reference_illuminant"] = json!(label);
            assert_eq!(
                test_film_source(&document).unwrap_err(),
                (
                    "info.reference_illuminant".to_owned(),
                    Requirement::Illuminant
                ),
                "{label}"
            );
        }
    }
}
