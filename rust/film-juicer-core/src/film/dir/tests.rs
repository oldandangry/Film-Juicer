use super::{self as dir};
use crate::{assets::Assets, film, route::ScanRoute};
use std::path::Path;

#[test]
fn active_hash_encoding() {
    use dir::test_support::{Finish, force};

    let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
    let development = film::Development::new(
        assets.film("kodak_portra_400").unwrap(),
        film::Params {
            gamma_factor: 1.0,
            layers_required: false,
            requested_route: ScanRoute::NegativeDirect,
        },
    )
    .unwrap();
    let controls = dir::capture_defaults(true, true);
    let build = || dir::Recipe::new(&development, controls, 1.0).unwrap();
    let ordinary = build();
    assert!(ordinary.hash() > 3);
    for (raw, stored) in [(0, 2), (1, 3), (2, 2), (3, 3), (u64::MAX, u64::MAX)] {
        let recipe = force(Finish::Recipe, raw, build);
        assert_eq!(recipe.hash(), stored);
        assert_eq!(
            recipe.tables().unwrap().scale,
            ordinary.tables().unwrap().scale
        );
    }
}

#[test]
fn controls_and_axis_error_order() {
    let resources = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/film/development/synthetic/duplicates");
    let duplicate_assets = Assets::new(resources);
    let duplicate = film::Development::new(
        duplicate_assets.film("kodak_portra_400").unwrap(),
        film::Params {
            gamma_factor: 1.0,
            layers_required: false,
            requested_route: ScanRoute::NegativeDirect,
        },
    )
    .unwrap();
    let controls = dir::capture_defaults(true, false);
    assert!(dir::DirField::GammaSame.checked(f64::INFINITY).is_err());
    assert!(dir::DirField::DonorK.checked(0.0).is_err());
    assert!(dir::DirField::Amount.checked(-1.0).is_err());
    assert!(matches!(
        dir::Recipe::new(&duplicate, controls, 1.0),
        Err(dir::Error::LogExposure { sample: 1 })
    ));
}
