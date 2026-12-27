use super::{self as dir};
use crate::{assets::Assets, film, route::ScanRoute};
use std::path::Path;

#[test]
fn active_finishes_reserve_both_inactive_words_and_fold_raw_axes() {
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
    let build = || dir::Recipe::new(&development, controls).unwrap();
    let ordinary = build();
    let axes = ordinary.compensated_axes_hash();
    assert!(axes > 3);
    // Serialize the negative-film v3 input independently, including both tail fields.
    let recipe_word = |raw: u64| {
        let mut bytes = 3_u64.to_le_bytes().to_vec();
        bytes.extend([0, 1]);
        for row in ordinary.matrix_rgb().iter().chain([
            ordinary.density_max_rgb(),
            ordinary.density_ref_rgb(),
            ordinary.donor_k_rgb(),
            ordinary.receiver_c_ref_rgb(),
            ordinary.receiver_kr_rgb(),
        ]) {
            bytes.extend(row.iter().flat_map(|v| v.to_le_bytes()));
        }
        bytes.extend(raw.to_le_bytes());
        bytes.extend(controls.diffusion_size_um.to_le_bytes());
        bytes.extend(controls.diffusion_tail_weight.to_le_bytes());
        bytes.extend(controls.diffusion_tail_um.to_le_bytes());
        crate::hash::bytes(&bytes)
    };
    assert_eq!(ordinary.hash(), recipe_word(axes));
    for (raw, stored) in [(0, 2), (1, 3), (2, 2), (3, 3), (u64::MAX, u64::MAX)] {
        let corrected = force(Finish::Axes, raw, build);
        assert_eq!(corrected.compensated_axes_hash(), stored);
        assert_eq!(corrected.hash(), recipe_word(raw));
        assert_eq!(
            corrected.compensated_axes_rgb(),
            ordinary.compensated_axes_rgb()
        );
        let recipe = force(Finish::Recipe, raw, build);
        assert_eq!(recipe.hash(), stored);
        assert_eq!(recipe.compensated_axes_hash(), axes);
    }
}

#[test]
fn matrix_and_axis_errors_precede_knees() {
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
    let mut matrix = controls;
    matrix.gamma_same_layer_rgb[0] = f32::INFINITY;
    assert!(matches!(
        dir::Recipe::new(&duplicate, matrix),
        Err(dir::Error::Matrix)
    ));

    let mut bad_k = controls;
    bad_k.langmuir_donor_k_rgb[0] = 0.0;
    assert!(matches!(
        dir::Recipe::new(&duplicate, bad_k),
        Err(dir::Error::LogExposure { sample: 1 })
    ));
}
