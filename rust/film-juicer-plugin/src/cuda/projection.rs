//! Immediate, borrowed projection of a completed core state into the CUDA ABI.
//!
//! The spans in this value refer to `state` or `noise`; callers must consume the
//! record before either borrow ends. This module performs field transport only.
#![forbid(unsafe_code)]

use film_juicer_core::{color, recipe, route::ScanRoute};

use super::sys;

fn float_span(values: &[f32]) -> sys::FjFloatSpan {
    if values.is_empty() {
        sys::FjFloatSpan {
            data: std::ptr::null(),
            count: 0,
        }
    } else {
        sys::FjFloatSpan {
            data: values.as_ptr(),
            count: values.len(),
        }
    }
}

fn byte_span(values: &[u8]) -> sys::FjByteSpan {
    if values.is_empty() {
        sys::FjByteSpan {
            data: std::ptr::null(),
            count: 0,
        }
    } else {
        sys::FjByteSpan {
            data: values.as_ptr(),
            count: values.len(),
        }
    }
}

fn string_view(value: &str) -> sys::FjStringView {
    if value.is_empty() {
        sys::FjStringView {
            data: std::ptr::null(),
            count: 0,
        }
    } else {
        sys::FjStringView {
            data: value.as_ptr().cast(),
            count: value.len(),
        }
    }
}

fn route_tag(route: ScanRoute) -> u32 {
    match route {
        ScanRoute::NegativeDirect => sys::FJ_ROUTE_NEGATIVE_DIRECT,
        ScanRoute::NegativePrint => sys::FJ_ROUTE_NEGATIVE_PRINT,
        ScanRoute::PositiveDirect => sys::FJ_ROUTE_POSITIVE_DIRECT,
        ScanRoute::PositivePrint => sys::FJ_ROUTE_POSITIVE_PRINT,
    }
}

fn capture_polarity(route: ScanRoute) -> u32 {
    match route {
        ScanRoute::NegativeDirect | ScanRoute::NegativePrint => sys::FJ_POLARITY_NEGATIVE,
        ScanRoute::PositiveDirect | ScanRoute::PositivePrint => sys::FJ_POLARITY_POSITIVE,
    }
}

fn input_space(space: color::InputSpace) -> u32 {
    match space {
        color::InputSpace::DaVinciWideGamut => sys::FJ_INPUT_DWG,
        color::InputSpace::Bt2020 => sys::FJ_INPUT_BT2020,
        color::InputSpace::Aces2065_1 => sys::FJ_INPUT_ACES2065_1,
        color::InputSpace::SrgbRec709 => sys::FJ_INPUT_SRGB_REC709,
        color::InputSpace::DaVinciIntermediate => sys::FJ_INPUT_DWG_INTERMEDIATE,
        color::InputSpace::AcesCct => sys::FJ_INPUT_ACESCCT,
        color::InputSpace::SonySLog3 => sys::FJ_INPUT_SGAMUT3_CINE_SLOG3,
        color::InputSpace::ArriLogC3 => sys::FJ_INPUT_ARRI_LOGC3,
        color::InputSpace::ArriLogC4 => sys::FJ_INPUT_ARRI_LOGC4,
        color::InputSpace::Rec709Gamma24 => sys::FJ_INPUT_REC709_GAMMA24,
    }
}

fn method_tag(method: film_juicer_core::film::input::Method) -> u32 {
    use film_juicer_core::film::input::Method;
    match method {
        Method::Hanatos2025 => sys::FJ_RAW_HANATOS_2025,
        Method::Mallett2019 => sys::FJ_RAW_MALLETT_2019,
        Method::Arctic2026Beta04 => sys::FJ_RAW_ARCTIC_2026_BETA04,
        Method::Athanor2027 => sys::FJ_RAW_ATHANOR_2027,
    }
}

fn empty_film_exposure() -> sys::FjFilmExposure {
    sys::FjFilmExposure {
        input_color_space: 0,
        method: 0,
        flags: 0,
        manual_exposure_ev: 0.0,
        route_correction_scale: 0.0,
        mallett_green_midgray_scale: 0.0,
        input_rgb_to_xyz: [0.0; 9],
        input_xyz_adapt: [0.0; 9],
        xyz_to_linear_srgb: [0.0; 9],
        sensitivity_rgb: float_span(&[]),
        tc_lut_rgba: float_span(&[]),
        mallett_illuminant: float_span(&[]),
        mallett_basis: float_span(&[]),
        sensitivity_hash: 0,
        tc_lut_hash: 0,
        hash: 0,
    }
}

fn empty_development() -> sys::FjFilmDevelopment {
    sys::FjFilmDevelopment {
        log_exposure: float_span(&[]),
        density_rgb: float_span(&[]),
        density_layers: [[float_span(&[]); 3]; 3],
        gamma_rgb: [0.0; 3],
        density_curves_hash: 0,
        density_layers_hash: 0,
        hash: 0,
    }
}

fn double_span(values: &[f64]) -> sys::FjDoubleSpan {
    sys::FjDoubleSpan {
        data: if values.is_empty() {
            std::ptr::null()
        } else {
            values.as_ptr()
        },
        count: values.len(),
    }
}

fn empty_dir() -> sys::FjDirCouplers {
    sys::FjDirCouplers {
        active: 0,
        weights: [[0.0; 3]; 3],
        shares: [float_span(&[]); 3],
        scale: [double_span(&[]); 3],
        hold: [double_span(&[]); 3],
        hash: 0,
    }
}

fn empty_print() -> sys::FjPrint {
    sys::FjPrint {
        film_density_cmy: float_span(&[]),
        film_base_density: float_span(&[]),
        sensitivity_cmy: float_span(&[]),
        log_exposure: float_span(&[]),
        density_cmy: float_span(&[]),
        main_illuminant: float_span(&[]),
        preflash_illuminant: float_span(&[]),
        flags: 0,
        main_cc_cmy: [0.0; 3],
        exposure: 0.0,
        preflash_exposure: 0.0,
        preflash_raw_cmy: [0.0; 3],
        normalizer: 0.0,
        film_density_hash: 0,
        profile_tables_hash: 0,
        main_illuminant_hash: 0,
        preflash_illuminant_hash: 0,
        glare_hash: 0,
    }
}

fn empty_noise() -> sys::FjStaticNoise {
    sys::FjStaticNoise {
        stbn: byte_span(&[]),
        stbn_width: 0,
        stbn_height: 0,
        stbn_frames: 0,
        wang_tiles: byte_span(&[]),
        wang_lut: byte_span(&[]),
        wang_width: 0,
        wang_height: 0,
        wang_tile_count: 0,
        wang_colors: 0,
    }
}

fn cctf_kind(kind: color::CctfKind) -> u32 {
    match kind {
        color::CctfKind::Linear => sys::FJ_CCTF_LINEAR,
        color::CctfKind::Gamma => sys::FJ_CCTF_GAMMA,
        color::CctfKind::Srgb => sys::FJ_CCTF_SRGB,
        color::CctfKind::Bt2020 => sys::FJ_CCTF_BT2020,
        color::CctfKind::ProPhoto => sys::FJ_CCTF_PROPHOTO,
        color::CctfKind::DavinciIntermediate => sys::FJ_CCTF_DWG_INTERMEDIATE,
        color::CctfKind::AcesCct => sys::FJ_CCTF_ACESCCT,
    }
}

fn scanner_correction(value: &film_juicer_core::scanner::Correction) -> sys::FjScannerCorrection {
    sys::FjScannerCorrection {
        flags: if value.active() {
            sys::FJ_CORRECTION_ACTIVE
        } else {
            0
        },
        xyz_slope: value.xyz_slope(),
        xyz_offset: value.xyz_offset(),
        exposure_scale: value.exposure_scale(),
    }
}

fn project_output_color(scanner: &recipe::ScannerOutput) -> sys::FjOutputColor {
    let color_recipe = scanner.color();
    let cctf = color_recipe.cctf();
    let transform = scanner.gamut().transform();
    let mut output_flags = sys::FJ_COLOR_INPUT_IS_OUTPUT_SPACE;
    let mode = color_recipe.output_mode();
    if mode.encode {
        output_flags |= sys::FJ_COLOR_ENCODE_CCTF;
    }
    if !mode.clip {
        output_flags |= sys::FJ_COLOR_UNBOUNDED_LINEAR;
    }
    if scanner.gamut().enabled() {
        output_flags |= sys::FJ_COLOR_GAMUT_COMPRESSION;
    }
    let (gamut_cmax, gamut_table_hash) = scanner
        .gamut()
        .boundary()
        .map_or((float_span(&[]), 0), |boundary| {
            (float_span(boundary.cmax()), boundary.hash())
        });
    sys::FjOutputColor {
        cat02: *color_recipe.cat02(),
        xyz_to_rgb: *color_recipe.xyz_to_rgb(),
        illuminant_xyz: *color_recipe.illuminant_xyz(),
        color_space: u32::from(color_recipe.output_space()),
        flags: output_flags,
        native_rgb_to_d65_xyz: *transform.native_rgb_to_d65_xyz(),
        d65_xyz_to_native_rgb: *transform.d65_xyz_to_native_rgb(),
        lightness_knee: recipe::OutputGamut::KNEE,
        chroma_knee: recipe::OutputGamut::KNEE,
        gamut_cmax,
        gamut_table_hash,
        gamut_recipe_hash: scanner.gamut().hash(),
        encoding: sys::FjOutputEncoding {
            schema: sys::FJ_OUTPUT_ENCODING_SCHEMA,
            cctf_kind: cctf_kind(cctf.kind),
            gamma: cctf.gamma,
            a: cctf.a,
            b: cctf.b,
            c: cctf.c,
            d: cctf.d,
            linear_cutoff: cctf.linear_cutoff,
            dwg_to_output: *color_recipe.dwg_to_output(),
        },
    }
}

pub(super) fn host_data(
    state: &recipe::RenderState,
    optics: &sys::FjOptics,
    descriptors: &super::edge::FrameDescriptors,
    preview: &sys::FjAutoExposure,
    noise: Option<&crate::asset_noise::NoiseView<'_>>,
) -> Result<sys::FjPreparedHostData, &'static str> {
    let route = state.development().route();
    let print_state = match state.route() {
        recipe::PreparedRoute::Direct(_) => None,
        recipe::PreparedRoute::Print(print) => Some(print),
    };
    let input = state.input();
    let color = input.color();
    let development = state.development();
    let film_tables = state.film_profile().tables();
    let scanner = state.scanner();
    let scanner_tables = scanner.tables();

    let mut film_exposure = empty_film_exposure();
    film_exposure.input_color_space = input_space(color.space());
    film_exposure.method = method_tag(input.method());
    film_exposure.flags = (if color.decode_cctf() {
        sys::FJ_FILM_DECODE_CCTF
    } else {
        0
    }) | sys::FJ_FILM_ADAPT_INPUT
        | (if input.auto_exposure_enabled() {
            sys::FJ_FILM_AUTO_EXPOSURE
        } else {
            0
        });
    film_exposure.manual_exposure_ev = input.manual_exposure_ev();
    film_exposure.route_correction_scale = match state.route() {
        recipe::PreparedRoute::Direct(direct) => direct.correction().exposure_scale(),
        recipe::PreparedRoute::Print(_) => 1.0,
    };
    film_exposure.mallett_green_midgray_scale = input.sensitivity().mallett_green_scale();
    film_exposure.input_rgb_to_xyz = *color.rgb_to_xyz();
    film_exposure.input_xyz_adapt = *color.xyz_adapt();
    film_exposure.xyz_to_linear_srgb = *color.xyz_to_linear_srgb();
    film_exposure.sensitivity_rgb = float_span(input.sensitivity().values_rgb().as_flattened());
    film_exposure.sensitivity_hash = input.sensitivity().hash();
    film_exposure.tc_lut_hash = input.tc_hash();
    film_exposure.hash = input.hash();
    match input.method() {
        film_juicer_core::film::input::Method::Mallett2019 => {
            film_exposure.mallett_illuminant = float_span(state.exposure_tables().illuminant());
            let basis = state
                .reconstruction()
                .mallett_basis()
                .ok_or("missing Mallett basis")?;
            film_exposure.mallett_basis = float_span(basis.as_flattened());
        }
        film_juicer_core::film::input::Method::Hanatos2025
        | film_juicer_core::film::input::Method::Arctic2026Beta04
        | film_juicer_core::film::input::Method::Athanor2027 => {
            let lut = state.reconstruction().tc_lut().ok_or("missing TC LUT")?;
            film_exposure.tc_lut_rgba = float_span(lut.samples());
        }
    }

    let mut film_development = empty_development();
    film_development.log_exposure = float_span(development.log_exposure());
    // ABI density_rgb slots are index-aligned with the core's CMY totals.
    film_development.density_rgb = float_span(development.normalized_curves_cmy().as_flattened());
    film_development.gamma_rgb = *development.gamma_rgb();
    film_development.density_curves_hash = development.normalized_curves_hash();
    film_development.hash = development.hash();
    if let Some(layers) = development.density_curves_layers() {
        for (layer_index, layer_values) in layers.iter().enumerate() {
            for (channel_index, channel_values) in layer_values.iter().enumerate() {
                film_development.density_layers[layer_index][channel_index] =
                    float_span(channel_values);
            }
        }
        film_development.density_layers_hash = development.layers_hash();
    }

    let mut dir = empty_dir();
    if let Some(tables) = state.dir().tables() {
        dir.active = 1;
        dir.weights = tables.weights;
        for i in 0..3 {
            dir.shares[i] = float_span(&tables.shares[i]);
            dir.scale[i] = double_span(&tables.scale[i]);
            dir.hold[i] = double_span(&tables.hold[i]);
        }
        dir.hash = tables.hash;
    }

    let active_correction = match state.route() {
        recipe::PreparedRoute::Direct(direct) => direct.correction(),
        recipe::PreparedRoute::Print(print) => print.correction(),
    };
    let correction = scanner_correction(active_correction);
    let post_fields = scanner.post_effects().fields();
    let post_values = post_fields.values();
    let post_radii = post_fields.radii();
    let scanner_post = sys::FjScannerPostEffects {
        flags: if post_fields.glare_active() {
            sys::FJ_POST_GLARE
        } else {
            0
        },
        glare_percent: post_values[0],
        glare_roughness: post_values[1],
        glare_blur_sigma_px: post_values[2],
        glare_blur_radius: post_radii[0],
        lens_blur_sigma_px: post_values[3],
        lens_blur_radius: post_radii[1],
        unsharp_sigma_px: post_values[4],
        unsharp_radius: post_radii[2],
        unsharp_amount: post_values[5],
        hash: scanner.post_effects().hash(),
    };

    let output_color = project_output_color(scanner);

    let mut print = empty_print();
    let mut print_profile_key = sys::FjStringView {
        data: std::ptr::null(),
        count: 0,
    };
    let mut print_profile_asset_version = 0;
    if let Some(print_state) = print_state {
        let profile = print_state.profile();
        let profile_tables = profile.tables();
        let descriptors = print_state.resource_descriptors();
        let exposure_params = print_state.exposure().params();
        let balance = print_state.balance();
        print_profile_key = string_view(print_state.key());
        print_profile_asset_version = profile.asset_token();
        print.film_density_cmy = float_span(film_tables.channel_density().as_flattened());
        print.film_base_density = float_span(development.base_density());
        print.sensitivity_cmy = float_span(profile_tables.linear_sensitivity().as_flattened());
        print.log_exposure = float_span(profile_tables.interpolation_log_exposure());
        print.density_cmy = float_span(print_state.curves().totals().as_flattened());
        print.main_illuminant = float_span(print_state.main_illuminant().samples());
        print.flags = if print_state.preflash().is_some() {
            sys::FJ_PRINT_PREFLASH
        } else {
            0
        };
        print.main_cc_cmy = *print_state.filters().main_cmy_cc();
        print.exposure = exposure_params.print_exposure;
        print.preflash_exposure = exposure_params.preflash_exposure;
        print.normalizer = balance.normalizer();
        if let Some(preflash) = print_state.preflash() {
            print.preflash_illuminant = float_span(preflash.illuminant().samples());
            print.preflash_raw_cmy = *preflash.raw().cmy();
        }
        print.film_density_hash = descriptors.film_density_hash();
        print.profile_tables_hash = descriptors.profile_tables_hash();
        print.main_illuminant_hash = descriptors.main_illuminant_hash();
        print.preflash_illuminant_hash = descriptors.preflash_illuminant_hash();
        print.glare_hash = print_state.glare_hash();
    }

    let dyes = scanner_tables.dyes_cmy();
    let weighted = scanner_tables.weighted_xyz();
    let scanner_spectra = sys::FjScannerSpectra {
        dye_y: float_span(&dyes[2]),
        dye_m: float_span(&dyes[1]),
        dye_c: float_span(&dyes[0]),
        weighted_x: float_span(&weighted[0]),
        weighted_y: float_span(&weighted[1]),
        weighted_z: float_span(&weighted[2]),
        base_density: if scanner_tables.has_baseline() {
            float_span(scanner_tables.baseline_min())
        } else {
            float_span(&[])
        },
        inverse_y_normalization: scanner_tables.inv_yn(),
    };
    let static_noise = if let Some(noise) = noise {
        let [stbn_width, stbn_height, stbn_frames] = noise.stbn_dimensions;
        let [wang_width, wang_height, wang_tile_count] = noise.wang_dimensions;
        sys::FjStaticNoise {
            stbn: byte_span(noise.stbn),
            stbn_width: i32::try_from(stbn_width).map_err(|_| "STBN width exceeds native range")?,
            stbn_height: i32::try_from(stbn_height)
                .map_err(|_| "STBN height exceeds native range")?,
            stbn_frames: i32::try_from(stbn_frames)
                .map_err(|_| "STBN frame count exceeds native range")?,
            wang_tiles: byte_span(noise.wang_tiles),
            wang_lut: byte_span(noise.wang_lut),
            wang_width: i32::try_from(wang_width).map_err(|_| "Wang width exceeds native range")?,
            wang_height: i32::try_from(wang_height)
                .map_err(|_| "Wang height exceeds native range")?,
            wang_tile_count,
            wang_colors: i32::try_from(noise.wang_colors)
                .map_err(|_| "Wang color count exceeds native range")?,
        }
    } else {
        empty_noise()
    };

    Ok(sys::FjPreparedHostData {
        route: route_tag(route),
        capture_polarity: capture_polarity(route),
        film_profile_key: string_view(state.film_key()),
        print_profile_key,
        film_profile_asset_version: state.film_profile().asset_token(),
        print_profile_asset_version,
        recipe_hash: state.hash(),
        film_exposure,
        auto_exposure: *preview,
        film_development,
        dir_couplers: dir,
        scanner_spectra,
        scanner_correction: correction,
        scanner_post,
        output_color,
        print,
        optics: *optics,
        spatial_dir: descriptors.spatial_dir,
        grain: descriptors.grain,
        effects: descriptors.effects,
        noise: static_noise,
        film_grain: std::ptr::null(),
        enlarger_exposure_abs_bound: print_state
            .and_then(|print| print.enlarger_exposure_abs_bound())
            .unwrap_or(0.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use film_juicer_core::{assets::Assets, capture};
    use std::path::Path;

    #[test]
    fn prepared_dir_identity() {
        use crate::{
            cuda::{edge::FramePolicy, frame, render},
            instance::Instance,
        };
        use film_juicer_core::frame::Domain;
        let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let bounds = sys::FjRect {
            x1: 0,
            y1: 0,
            x2: 1920,
            y2: 1080,
        };
        let image = sys::FjImage {
            address: 0,
            bounds,
            row_bytes: 0,
            components: 4,
            depth: 0,
        };
        let context = sys::FjCudaContext {
            device_id: 0,
            context: 5,
            epoch: 1,
        };
        let preview = sys::FjAutoExposure {
            source_bounds: bounds,
            meter_bounds: bounds,
            preview_width: 1920,
            preview_height: 1080,
            method: 0,
            hash: 7,
        };
        let mut params = capture::Params {
            film_profile_key: "kodak_portra_400".into(),
            spectral_upsampling_mode: 1,
            scan_route: ScanRoute::NegativeDirect,
            output_gamut_compression_enabled: 0,
            ..capture::defaults()
        };
        for (active, width) in [(false, 20.0), (true, 0.0), (true, 20.0)] {
            params.dir_couplers.active = active;
            params.dir_couplers.diffusion_size_um = width;
            let build = || recipe::prepare(&assets, &params).unwrap();
            let check = |state: recipe::RenderState| {
                let policy = FramePolicy::prepare(
                    &state,
                    Domain {
                        x: 0,
                        y: 0,
                        width: 1920,
                        height: 1080,
                    },
                )
                .unwrap();
                let raw = sys::FjFrame {
                    source: image,
                    destination: image,
                    render_window: bounds,
                    full_frame_extent: bounds,
                    stream: 0,
                    flags: 0,
                    pixel_size_um: policy.pixel_size_um(),
                    time_frames: 0.,
                    frame_rate: 24.,
                    session_seed: 42,
                    clip_token: 7,
                    effects_geometry: sys::FjEffectsGeometry {
                        pixel_definition: policy.raw().geometry.full_frame,
                        canonical_x: 0.,
                        canonical_y: 0.,
                        canonical_width: 1920.,
                        canonical_height: 1080.,
                        scale_x: 1.,
                        scale_y: 1.,
                        pixel_aspect_ratio: 1.,
                    },
                };
                let instance = Instance::new();
                instance.bind_identity(42, 1).unwrap();
                let mut first = None;
                for warm in [false, true] {
                    let descriptors = frame::prepare(&state, &raw)
                        .map_err(|e| e.diagnostic)
                        .unwrap();
                    let prepared =
                        host_data(&state, &policy.raw().optics, &descriptors, &preview, None)
                            .unwrap();
                    let dir = prepared.dir_couplers;
                    assert_eq!(dir.hash, state.dir().hash());
                    assert_eq!(dir.active != 0, active);
                    if let Some(tables) = state.dir().tables() {
                        assert!(dir.hash > 1);
                        assert_eq!(dir.weights, tables.weights);
                        for j in 0..3 {
                            assert_eq!(
                                (dir.shares[j].data, dir.shares[j].count),
                                (tables.shares[j].as_ptr(), 256)
                            );
                            assert_eq!(
                                (dir.scale[j].data, dir.scale[j].count),
                                (tables.scale[j].as_ptr(), 256)
                            );
                            assert_eq!(
                                (dir.hold[j].data, dir.hold[j].count),
                                (tables.hold[j].as_ptr(), 4097)
                            );
                        }
                    } else {
                        assert_eq!(dir.hash, 0);
                        for j in 0..3 {
                            assert_eq!(
                                (dir.shares[j].count, dir.scale[j].count, dir.hold[j].count),
                                (0, 0, 0)
                            );
                        }
                    }
                    let spread = active && width > 0.0;
                    assert_eq!(
                        prepared.spatial_dir.recipe_hash,
                        if spread { dir.hash } else { 0 }
                    );
                    assert_eq!(prepared.spatial_dir.active != 0, spread);
                    let (selection, selected) =
                        render::select_submission(&instance, &state, 0, &context, &preview)
                            .map_err(|e| e.diagnostic)
                            .unwrap();
                    assert_eq!(selected.dir_hash, if active { dir.hash } else { 1 });
                    assert_eq!(selection.reused, warm);
                    assert_eq!(
                        *first.get_or_insert(selected.submission_id),
                        selected.submission_id
                    );
                    instance.publish_submission(&selection.reservation).unwrap();
                }
            };
            check(build());
            #[cfg(feature = "dir-test-support")]
            if active {
                use film_juicer_core::film::dir::test_support::{Finish, force};
                for (raw, expected) in [(0, 2), (1, 3)] {
                    let recipe = force(Finish::Recipe, raw, build);
                    assert_eq!(recipe.dir().hash(), expected);
                    check(recipe);
                }
            }
        }
    }

    #[test]
    fn input_decoding_keeps_the_selected_matrices() {
        let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let mut params = capture::Params {
            film_profile_key: "kodak_portra_400".into(),
            scan_route: ScanRoute::NegativeDirect,
            output_gamut_compression_enabled: 0,
            ..capture::defaults()
        };
        for method in 0..4 {
            params.spectral_upsampling_mode = method;
            for tag in 0..10 {
                params.input_color_space = tag;
                params.input_cctf_decoding = 0;
                let linear = recipe::prepare(&assets, &params).unwrap();
                params.input_cctf_decoding = 1;
                let decoded = recipe::prepare(&assets, &params).unwrap();
                let a = linear.input().color();
                let b = decoded.input().color();
                assert_eq!(input_space(a.space()), u32::try_from(tag).unwrap());
                assert_eq!(a.space(), b.space());
                assert_eq!(a.rgb_to_xyz(), b.rgb_to_xyz());
                assert_eq!(a.xyz_adapt(), b.xyz_adapt());
                assert_eq!(a.nominal_white_xyz(), b.nominal_white_xyz());
                assert!(!a.decode_cctf() && b.decode_cctf());
                assert_ne!(linear.input().hash(), decoded.input().hash());
                assert_ne!(linear.hash(), decoded.hash());
            }
        }
        params.input_color_space = 10;
        assert!(matches!(
            recipe::prepare(&assets, &params),
            Err(recipe::PrepareError::Control(
                recipe::ControlError::InputColorSpace
            ))
        ));
    }

    #[test]
    fn clipping_changes_linear_and_encoded_range_identity() {
        let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let mut params = capture::Params {
            film_profile_key: "kodak_portra_400".into(),
            scan_route: ScanRoute::NegativeDirect,
            spectral_upsampling_mode: 1,
            ..capture::defaults()
        };
        assert_eq!(params.clip_output, 0);
        assert_eq!(params.output_cctf_encoding, 1);
        assert_eq!(params.output_gamut_compression_enabled, 1);
        for tag in 0..10 {
            params.output_color_space = tag;
            for gamut in [0, 1] {
                params.output_gamut_compression_enabled = gamut;
                for encode in [0, 1] {
                    params.output_cctf_encoding = encode;
                    let mut original = None;
                    for clip in [1, 0, 1] {
                        params.clip_output = clip;
                        let state = recipe::prepare(&assets, &params).unwrap();
                        let scanner = state.scanner();
                        let projected = project_output_color(scanner);
                        let unbounded = clip == 0;
                        assert_eq!(
                            projected.flags & sys::FJ_COLOR_UNBOUNDED_LINEAR != 0,
                            unbounded
                        );
                        assert_eq!(
                            projected.flags & sys::FJ_COLOR_ENCODE_CCTF != 0,
                            encode != 0
                        );
                        assert_eq!(
                            projected.flags & sys::FJ_COLOR_GAMUT_COMPRESSION != 0,
                            gamut != 0
                        );
                        assert_eq!(scanner.gamut().boundary().is_some(), gamut != 0);
                        if tag == 9 {
                            assert_eq!(projected.encoding.cctf_kind, sys::FJ_CCTF_ACESCCT);
                        }
                        let identities = [
                            state.hash(),
                            state.scanner_hash(),
                            scanner.color().hash(),
                            scanner.hash(),
                        ];
                        let (bounded, table, input) = *original.get_or_insert((
                            identities,
                            projected.gamut_table_hash,
                            state.input().hash(),
                        ));
                        for (a, b) in identities.into_iter().zip(bounded) {
                            assert_eq!(a != b, unbounded);
                        }
                        assert_eq!(table, projected.gamut_table_hash);
                        assert_eq!(input, state.input().hash());
                    }
                }
            }
        }
    }

    #[test]
    fn scanner_keeps_native_tag() {
        let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let mut params = capture::Params {
            film_profile_key: "kodak_portra_400".into(),
            spectral_upsampling_mode: 1,
            scan_route: ScanRoute::NegativeDirect,
            output_gamut_compression_enabled: 0,
            ..capture::defaults()
        };
        for tag in [
            sys::FJ_OUTPUT_SRGB,
            sys::FJ_OUTPUT_DCI_P3,
            sys::FJ_OUTPUT_DISPLAY_P3,
            sys::FJ_OUTPUT_ADOBE_RGB,
            sys::FJ_OUTPUT_BT2020,
            sys::FJ_OUTPUT_PROPHOTO_RGB,
            sys::FJ_OUTPUT_ACES2065_1,
            sys::FJ_OUTPUT_DWG_INTERMEDIATE,
            sys::FJ_OUTPUT_REC709,
            sys::FJ_OUTPUT_ACESCCT,
        ] {
            params.output_color_space = i32::try_from(tag).unwrap();
            let state = recipe::prepare(&assets, &params).unwrap();
            let projected = project_output_color(state.scanner());
            let space = color::OutputSpace::try_from(tag).unwrap();
            assert_eq!(projected.color_space, tag);
            assert_eq!(
                projected.xyz_to_rgb,
                *color::output_color(space).xyz_to_rgb()
            );
        }
        params.output_color_space = 10;
        assert!(matches!(
            recipe::prepare(&assets, &params),
            Err(recipe::PrepareError::Control(
                recipe::ControlError::OutputColorSpace
            ))
        ));
    }
}
