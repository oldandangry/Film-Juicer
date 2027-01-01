//! Identity of completed host controls before preparation admission.
use crate::film::{dir, grain, input::Method};
use crate::{color::OutputMode, hash, optics, profile::PrintTones, route::ScanRoute};

struct Mixer(u64);
impl Mixer {
    fn add(&mut self, v: u64) {
        self.0 ^= v
            .wrapping_add(0x9e3779b97f4a7c15)
            .wrapping_add(self.0 << 6)
            .wrapping_add(self.0 >> 2);
    }
    fn int(&mut self, v: i32) {
        self.add(v as u64);
    }
    fn string(&mut self, v: &[u8]) {
        self.add(v.len() as u64);
        if !v.is_empty() {
            self.add(hash::bytes(v));
        }
    }
    fn float(&mut self, v: f32) {
        self.add(u64::from(if v == 0.0 { 0 } else { v.to_bits() }));
    }
    fn double(&mut self, v: f64) {
        self.add(if v == 0.0 { 0 } else { v.to_bits() });
    }
    fn retained(&mut self, v: f64) {
        if v.is_finite() {
            self.add(u64::from((v as f32).to_bits()));
        }
    }
    fn canonical_retained(&mut self, v: f64) {
        if v.is_finite() {
            self.float(v as f32);
        }
    }
}
/// The linear print flash amount and its independent offsets in UI YMC order.
#[derive(Clone, Copy, Default)]
pub struct PreflashControls {
    pub exposure: f64,
    pub ymc_cc: [f64; 3],
}

/// Captured recipe inputs. Integer choices stay unadmitted until their
/// owning construction stage, preserving competing-failure precedence.
#[cfg_attr(test, derive(Clone))]
pub struct Params {
    pub print_exposure: f64,
    pub preflash: PreflashControls,
    pub print_gamma_factor: f64,
    pub print_tones: PrintTones,
    pub glare_percent: f64,
    pub glare_roughness: f64,
    pub glare_blur_sigma_px: f64,
    pub camera_exposure_compensation_ev: f64,
    pub camera_film_format_long_edge_mm: f64,
    pub film_gamma_factor: f64,
    pub scanner_lens_blur_sigma_px: f64,
    pub scanner_black_level: f64,
    pub scanner_white_level: f64,
    pub gate_weave_amount: f64,
    pub scanner_unsharp_mask: [f64; 2],
    pub print_ui_ymc_cc: [f64; 3],
    pub camera_filter_uv: [f64; 3],
    pub camera_filter_ir: [f64; 3],
    pub camera_diffusion: optics::DiffusionParams,
    pub enlarger_diffusion: optics::DiffusionParams,
    pub dir_couplers: dir::Params,
    pub film_profile_key: String,
    pub print_profile_key: String,
    pub spectral_upsampling_mode: i32,
    pub enlarger_illuminant: i32,
    pub normalize_print_exposure: i32,
    pub print_exposure_compensation: i32,
    pub input_color_space: i32,
    pub input_cctf_decoding: i32,
    pub input_compression_enabled: i32,
    pub hanatos2025_adaptation_window: i32,
    pub hanatos2025_adaptation_surface: i32,
    pub camera_auto_exposure_enabled: i32,
    pub camera_metering_method: i32,
    pub scatter_halation: HalationControls,
    pub highlight_boost: optics::highlight_boost::Controls,
    pub scanner_black_correction: i32,
    pub scanner_white_correction: i32,
    pub output_color_space: i32,
    pub output_cctf_encoding: i32,
    pub clip_output: i32,
    pub output_gamut_compression_enabled: i32,
    pub grain: grain::Params,
    pub grain_v2: grain::grain_v2::Selection,
    pub film_dust_amount: f32,
    pub film_scratch_amount: f32,
    pub gate_dust_amount: f32,
    pub gate_scratch_amount: f32,
    pub scan_route: ScanRoute,
    pub glare_active: bool,
    pub camera_filter_override: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HalationControls {
    pub active: bool,
    pub scatter_amount: f32,
    pub scatter_spatial_scale: f32,
    pub halation_amount: f32,
    pub halation_spatial_scale: f32,
    pub shape: optics::HalationShape,
    pub reflection: HalationReflectionSource,
}

#[derive(Clone, Copy, Debug, Default)]
pub enum HalationReflectionSource {
    #[default]
    Profile,
    Custom {
        strength: [f64; 3],
        first_sigma_um: [f64; 3],
    },
}

impl HalationReflectionSource {
    pub fn validate(self) -> Result<Self, optics::Error> {
        match self {
            Self::Profile => Ok(self),
            Self::Custom {
                strength,
                first_sigma_um,
            } => Ok(Self::Custom {
                strength: optics::halation_triplet(
                    strength,
                    optics::HALATION_MAX_AUTHORED,
                    optics::Field::ReflectionStrength,
                )?,
                first_sigma_um: optics::halation_triplet(
                    first_sigma_um,
                    optics::HALATION_MAX_AUTHORED,
                    optics::Field::FirstBounceSigma,
                )?,
            }),
        }
    }

    pub(crate) fn resolve(
        self,
        profile_sigma_um: [f32; 3],
        profile_strength: [f32; 3],
    ) -> Result<([f32; 3], [f32; 3]), optics::Error> {
        match self.validate()? {
            Self::Profile => Ok((profile_sigma_um, profile_strength)),
            Self::Custom {
                strength,
                first_sigma_um,
            } => Ok((first_sigma_um.map(|v| v as f32), strength.map(|v| v as f32))),
        }
    }
}

pub(crate) fn legacy_grain(
    grain: grain::Params,
    grain_v2: grain::grain_v2::Selection,
) -> grain::Params {
    if grain_v2.controls().is_some() {
        return grain::Params {
            active: false,
            ..grain
        };
    }
    grain
}

#[cfg(test)]
pub(crate) fn hash_params(p: &Params, film_key: &[u8], print_key: &[u8]) -> u64 {
    capture_identity(p, film_key, print_key, 0, ShadowControls::default())
}

#[cfg(test)]
#[test]
fn print_tones_participate_in_capture_identity_only_when_active_on_print() {
    let mut params = defaults();
    // The pinned print-tone key was recorded with clipped output.
    params.clip_output = 1;
    let identity =
        |params: &Params| hash_params(params, b"kodak_portra_400", b"kodak_portra_endura");
    for route in [
        ScanRoute::NegativePrint,
        ScanRoute::PositivePrint,
        ScanRoute::NegativeDirect,
        ScanRoute::PositiveDirect,
    ] {
        params.scan_route = route;
        let neutral = identity(&params);
        if route == ScanRoute::NegativePrint {
            // DIR, film gamma and format retain their double words.
            assert_eq!(neutral, 0xb83f_add4_161c_7946);
        }
        for (shadow, highlight) in [(0.65, 0.0), (0.0, -0.35), (0.65, -0.35), (1.0e-100, 0.0)] {
            params.print_tones = PrintTones::new(shadow, highlight).unwrap();
            assert_eq!(
                identity(&params) != neutral,
                route.is_print(),
                "{route:?} ({shadow}, {highlight})"
            );
        }
        for (shadow, highlight) in [(-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0), (0.0, 0.0)] {
            params.print_tones = PrintTones::new(shadow, highlight).unwrap();
            assert_eq!(identity(&params), neutral);
        }
        params.print_tones = PrintTones::default();
    }
}

#[cfg(test)]
#[test]
fn preflash_capture_mixes_cyan_only_at_nonzero_narrowed_print_values() {
    let mut params = defaults();
    let identity = |params: &Params| hash_params(params, b"film", b"paper");
    params.scan_route = ScanRoute::NegativePrint;
    params.preflash.exposure = 0.05;
    let neutral = identity(&params);
    for offset in [-0.0, -1.0e-100, 0.0] {
        params.preflash.ymc_cc[2] = offset;
        assert_eq!(identity(&params), neutral);
    }
    params.preflash.ymc_cc[2] = 10.0;
    assert_ne!(identity(&params), neutral);
    params.scan_route = ScanRoute::NegativeDirect;
    let direct = identity(&params);
    params.preflash = PreflashControls::default();
    assert_eq!(identity(&params), direct);
}

#[cfg(test)]
#[test]
fn clipping_changes_capture_for_both_encodings() {
    let mut params = defaults();
    let identity = |params: &Params| hash_params(params, b"film", b"paper");
    let mut keys = std::collections::HashSet::new();
    for encode in [0, 1] {
        params.output_cctf_encoding = encode;
        params.clip_output = 0;
        let unbounded = identity(&params);
        assert!(keys.insert(unbounded));
        params.clip_output = 1;
        assert!(keys.insert(identity(&params)));
        params.clip_output = 0;
        assert_eq!(identity(&params), unbounded);
    }
}

impl Params {
    pub(crate) fn output_mode(&self) -> OutputMode {
        OutputMode {
            encode: self.output_cctf_encoding != 0,
            clip: self.clip_output != 0,
        }
    }
}

fn capture_identity(
    params: &Params,
    film_key: &[u8],
    print_key: &[u8],
    reference_illuminant: i32,
    shadow: ShadowControls,
) -> u64 {
    let &Params {
        print_exposure,
        preflash,
        print_gamma_factor,
        print_tones,
        glare_percent,
        glare_roughness,
        glare_blur_sigma_px,
        camera_exposure_compensation_ev,
        camera_film_format_long_edge_mm,
        film_gamma_factor,
        scanner_lens_blur_sigma_px,
        scanner_black_level,
        scanner_white_level,
        gate_weave_amount,
        scanner_unsharp_mask: [unsharp_sigma_px, unsharp_amount],
        print_ui_ymc_cc,
        camera_filter_uv,
        camera_filter_ir,
        camera_diffusion,
        enlarger_diffusion,
        dir_couplers,
        // Admission fills the strings after hashing the original profile-key bytes.
        film_profile_key: _,
        print_profile_key: _,
        spectral_upsampling_mode,
        enlarger_illuminant,
        normalize_print_exposure,
        print_exposure_compensation,
        input_color_space,
        input_cctf_decoding,
        input_compression_enabled,
        hanatos2025_adaptation_window,
        hanatos2025_adaptation_surface,
        camera_auto_exposure_enabled,
        camera_metering_method,
        scatter_halation,
        highlight_boost,
        scanner_black_correction,
        scanner_white_correction,
        output_color_space,
        output_cctf_encoding,
        clip_output: _,
        output_gamut_compression_enabled,
        grain,
        grain_v2,
        film_dust_amount,
        film_scratch_amount,
        gate_dust_amount,
        gate_scratch_amount,
        scan_route,
        glare_active,
        camera_filter_override,
    } = params;
    let mut h = Mixer(0);
    h.string(film_key);
    let route = match scan_route {
        ScanRoute::NegativeDirect => 0,
        ScanRoute::NegativePrint => 1,
        ScanRoute::PositiveDirect => 2,
        ScanRoute::PositivePrint => 3,
    };
    h.add(route);
    if route == 1 || route == 3 {
        h.string(print_key);
        h.int(enlarger_illuminant);
        h.retained(print_exposure);
        h.retained(preflash.exposure);
        h.add(print_gamma_factor.to_bits());
        if !print_tones.is_neutral() {
            h.add(hash::bytes(b"print-tones"));
            h.double(print_tones.shadow_compression());
            h.double(print_tones.highlight_compression());
        }
        h.int(normalize_print_exposure);
        h.int(print_exposure_compensation);
        for v in print_ui_ymc_cc {
            h.canonical_retained(v);
        }
        let [y, m, c] = preflash.ymc_cc;
        h.canonical_retained(m);
        h.canonical_retained(y);
        if c.is_finite() && c as f32 != 0.0 {
            h.add(hash::bytes(b"preflash-cyan"));
            h.canonical_retained(c);
        }
    }
    h.int(spectral_upsampling_mode);
    h.int(reference_illuminant);
    let ShadowControls {
        factor,
        density,
        transition,
    } = shadow;
    for v in [
        bounded(factor, 0.0, 0.0, 1.0),
        bounded(density, 1.2, 0.0, 3.0),
        bounded(transition, 0.3, 0.0, 2.0),
    ] {
        h.add((v * 10000.0) as u64);
    }
    h.add(u64::from(glare_active));
    for v in [glare_percent, glare_roughness, glare_blur_sigma_px] {
        h.retained(v);
    }
    mix_dir_couplers(&mut h, dir_couplers);
    for v in [
        input_color_space,
        input_cctf_decoding,
        output_color_space,
        output_cctf_encoding,
        output_gamut_compression_enabled,
    ] {
        h.int(v);
    }
    if !params.output_mode().clip {
        // Retain the original suffix. The encoding flag already distinguishes the two curves.
        h.add(hash::bytes(b"unbounded-linear"));
    }
    let method = Method::from_choice(spectral_upsampling_mode);
    if matches!(method, Some(Method::Hanatos2025)) {
        h.int(hanatos2025_adaptation_window);
        h.int(hanatos2025_adaptation_surface);
    }
    if matches!(
        method,
        Some(Method::Hanatos2025 | Method::Arctic2026Beta04 | Method::Athanor2027)
    ) {
        h.int(input_compression_enabled);
    }
    h.add(u64::from(camera_filter_override));
    if camera_filter_override {
        for v in camera_filter_uv.into_iter().chain(camera_filter_ir) {
            h.retained(v);
        }
    }
    h.int(camera_auto_exposure_enabled);
    h.int(camera_metering_method);
    h.retained(camera_exposure_compensation_ev);
    h.double(camera_film_format_long_edge_mm);
    h.double(film_gamma_factor);
    mix_halation(&mut h, scatter_halation);
    for v in [scanner_lens_blur_sigma_px, unsharp_sigma_px, unsharp_amount] {
        h.retained(v);
    }
    h.int(scanner_black_correction);
    h.int(scanner_white_correction);
    h.retained(scanner_black_level);
    h.retained(scanner_white_level);
    h.add(0);
    h.add(optics::hash_diffusion_authored_controls(&camera_diffusion));
    h.add(3);
    h.add(optics::hash_diffusion_authored_controls(
        &enlarger_diffusion,
    ));
    // With grain disabled the prepared photographic state is shared. OFX
    // resolves per-frame dust and scratch geometry from the captured selection.
    if let Some(grain::grain_v2::Controls {
        amount_ev,
        texel_pitch_um,
        chroma_fraction,
    }) = grain_v2.controls()
    {
        // Preserve the capture identity across the model rename.
        h.add(hash::bytes(b"film-v1-grain"));
        for value in [amount_ev, texel_pitch_um, chroma_fraction] {
            h.add(u64::from(value.to_bits()));
        }
    }
    mix_legacy_grain(&mut h, legacy_grain(grain, grain_v2));
    if [
        f64::from(film_dust_amount),
        f64::from(film_scratch_amount),
        f64::from(gate_dust_amount),
        f64::from(gate_scratch_amount),
        gate_weave_amount,
    ]
    .into_iter()
    .any(|v| v.is_finite() && v > 0.0)
    {
        h.add(1);
        for v in [
            film_dust_amount,
            film_scratch_amount,
            gate_dust_amount,
            gate_scratch_amount,
        ] {
            h.canonical_retained(f64::from(v));
        }
        if gate_weave_amount.is_finite() {
            h.add(gate_weave_amount.to_bits());
        }
    }
    let optics::highlight_boost::Controls {
        boost_ev,
        protection_ev,
        range,
    } = highlight_boost;
    if boost_ev != 0.0 {
        h.add(hash::bytes(b"highlight-boost"));
        h.double(boost_ev);
        h.double(protection_ev);
        h.double(range);
    }
    h.0
}

fn mix_dir_couplers(h: &mut Mixer, couplers: dir::Params) {
    let dir::Params {
        active,
        amount,
        inhibition_same_layer,
        inhibition_interlayer,
        diffusion_size_um,
        diffusion_tail_um,
        diffusion_tail_weight,
        gamma_use_stock,
        gamma_same_layer_rgb,
        gamma_interlayer_r_to_gb,
        gamma_interlayer_g_to_rb,
        gamma_interlayer_b_to_rg,
        langmuir_donor_k_rgb,
        langmuir_receiver_k_rgb,
    } = couplers;
    h.add(u64::from(active));
    for v in [
        amount,
        inhibition_same_layer,
        inhibition_interlayer,
        diffusion_size_um,
        diffusion_tail_um,
        diffusion_tail_weight,
    ] {
        h.double(v);
    }
    h.add(u64::from(gamma_use_stock));
    for v in gamma_same_layer_rgb
        .into_iter()
        .chain(gamma_interlayer_r_to_gb)
        .chain(gamma_interlayer_g_to_rb)
        .chain(gamma_interlayer_b_to_rg)
        .chain(langmuir_donor_k_rgb)
        .chain(langmuir_receiver_k_rgb)
    {
        h.double(v);
    }
}

fn mix_halation(h: &mut Mixer, controls: HalationControls) {
    let HalationControls {
        active,
        scatter_amount,
        scatter_spatial_scale,
        halation_amount,
        halation_spatial_scale,
        shape,
        reflection,
    } = controls;
    h.add(u64::from(active));
    if !active {
        return;
    }
    for v in [
        scatter_amount,
        scatter_spatial_scale,
        halation_amount,
        halation_spatial_scale,
    ] {
        h.float(v);
    }

    // The exact and host-rounded default shapes share the untagged identity.
    let shape = shape.canonicalize_defaults();
    if shape != optics::HalationShape::default() {
        let optics::HalationShape {
            scatter_core_um,
            scatter_tail_um,
            scatter_tail_weight,
            bounce_count,
            bounce_decay,
            renormalize,
        } = shape;
        h.add(hash::bytes(b"halation-shape"));
        for v in scatter_core_um
            .into_iter()
            .chain(scatter_tail_um)
            .chain(scatter_tail_weight)
        {
            h.double(v);
        }
        h.int(bounce_count);
        h.double(bounce_decay);
        h.add(u64::from(renormalize));
    }
    match reflection {
        HalationReflectionSource::Profile => {
            // The film key identifies the profile-supplied reflection.
        }
        HalationReflectionSource::Custom {
            strength,
            first_sigma_um,
        } => {
            h.add(hash::bytes(b"halation-custom"));
            for v in strength.into_iter().chain(first_sigma_um) {
                h.double(v);
            }
        }
    }
}

fn mix_legacy_grain(h: &mut Mixer, grain: grain::Params) {
    let grain::Params {
        active,
        sublayers_active,
        particle_area_um2,
        particle_scale_cmy,
        particle_scale_layers,
        particle_density_min_cmy,
        uniformity_cmy,
        correlation_sigma_px,
        dye_cloud_blur_um,
        micro_structure,
        sublayer_count,
        amplitude,
        // The two derived weights below carry the captured Legacy chroma identity.
        chroma_mix: _,
        chroma_shared_weight,
        chroma_independent_weight,
        coarse_weight,
        mid_weight,
        size_mix_scale,
        clump_temporal_mix,
        clump_morph_period_sec,
        debug_view,
    } = grain;
    if active {
        h.add(1);
        h.add(u64::from(sublayers_active));
        for v in [particle_area_um2]
            .into_iter()
            .chain(particle_scale_cmy)
            .chain(particle_scale_layers)
            .chain(particle_density_min_cmy)
            .chain(uniformity_cmy)
            .chain([correlation_sigma_px, dye_cloud_blur_um])
            .chain(micro_structure)
        {
            h.retained(f64::from(v));
        }
        h.int(sublayer_count);
        for v in [
            amplitude,
            chroma_shared_weight,
            chroma_independent_weight,
            coarse_weight,
            mid_weight,
            size_mix_scale,
            clump_temporal_mix,
            clump_morph_period_sec,
        ] {
            h.retained(f64::from(v));
        }
        h.int(debug_view);
    }
}

/// Completed capture retains copied host keys until UTF-8 conversion.
pub struct Captured {
    params: Params,
    film_key: Vec<u8>,
    print_key: Vec<u8>,
    identity: u64,
}
impl Captured {
    pub fn new(
        params: Params,
        film_key: Vec<u8>,
        print_key: Vec<u8>,
        reference_illuminant: i32,
        shadow: ShadowControls,
    ) -> Self {
        let identity =
            capture_identity(&params, &film_key, &print_key, reference_illuminant, shadow);
        Self {
            params,
            film_key,
            print_key,
            identity,
        }
    }
    pub fn admit(mut self) -> Result<(Params, u64), std::string::FromUtf8Error> {
        self.params.film_profile_key = String::from_utf8(self.film_key)?;
        self.params.print_profile_key = String::from_utf8(self.print_key)?;
        Ok((self.params, self.identity))
    }
}
pub fn route(positive: bool, key: &[u8]) -> ScanRoute {
    let print = match key {
        b"NegativeDirectScan" | b"PositiveDirectScan" => false,
        b"NegativePrintScan" | b"PositivePrintScan" => true,
        _ => !positive,
    };
    match (positive, print) {
        (false, false) => ScanRoute::NegativeDirect,
        (false, true) => ScanRoute::NegativePrint,
        (true, false) => ScanRoute::PositiveDirect,
        (true, true) => ScanRoute::PositivePrint,
    }
}
pub fn route_key(route: ScanRoute) -> &'static [u8] {
    match route {
        ScanRoute::NegativeDirect => b"NegativeDirectScan",
        ScanRoute::NegativePrint => b"NegativePrintScan",
        ScanRoute::PositiveDirect => b"PositiveDirectScan",
        ScanRoute::PositivePrint => b"PositivePrintScan",
    }
}
pub fn default_route(positive: bool) -> ScanRoute {
    if positive {
        ScanRoute::PositiveDirect
    } else {
        ScanRoute::NegativePrint
    }
}
/// Initial snapshot values used before each ordered family capture completes.
pub fn defaults() -> Params {
    let diffusion = diffusion(false, 1, [0.5, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
    Params {
        print_exposure: 1.0,
        preflash: PreflashControls::default(),
        print_gamma_factor: 1.0,
        print_tones: PrintTones::default(),
        glare_percent: 0.03,
        glare_roughness: 0.7,
        glare_blur_sigma_px: 0.5,
        camera_exposure_compensation_ev: 0.0,
        camera_film_format_long_edge_mm: 35.0,
        film_gamma_factor: 1.0,
        scanner_lens_blur_sigma_px: 0.0,
        scanner_black_level: 0.01,
        scanner_white_level: 0.98,
        gate_weave_amount: 0.0,
        scanner_unsharp_mask: [0.7, 0.7],
        print_ui_ymc_cc: [0.0; 3],
        camera_filter_uv: [1.0, 410.0, 8.0],
        camera_filter_ir: [1.0, 675.0, 15.0],
        camera_diffusion: diffusion,
        enlarger_diffusion: diffusion,
        dir_couplers: dir::capture_defaults(true, true),
        film_profile_key: String::new(),
        print_profile_key: String::new(),
        spectral_upsampling_mode: 0,
        enlarger_illuminant: 3,
        normalize_print_exposure: 1,
        print_exposure_compensation: 1,
        input_color_space: 0,
        input_cctf_decoding: 0,
        input_compression_enabled: 1,
        hanatos2025_adaptation_window: 1,
        hanatos2025_adaptation_surface: 0,
        camera_auto_exposure_enabled: 1,
        camera_metering_method: 0,
        scatter_halation: HalationControls::default(),
        highlight_boost: optics::highlight_boost::Controls::default(),
        scanner_black_correction: 0,
        scanner_white_correction: 0,
        output_color_space: 0,
        output_cctf_encoding: 1,
        clip_output: 0,
        output_gamut_compression_enabled: 1,
        grain: grain::Params {
            active: false,
            sublayers_active: true,
            particle_area_um2: 0.2,
            particle_scale_cmy: [0.8, 1.0, 2.0],
            particle_scale_layers: [2.5, 1.0, 0.5],
            particle_density_min_cmy: [0.07, 0.08, 0.12],
            uniformity_cmy: [0.97, 0.97, 0.99],
            correlation_sigma_px: 0.65,
            dye_cloud_blur_um: 1.0,
            micro_structure: [0.2, 30.0],
            sublayer_count: 1,
            amplitude: 1.0,
            chroma_mix: 0.0,
            chroma_shared_weight: 1.0,
            chroma_independent_weight: 0.0,
            coarse_weight: 0.0,
            mid_weight: 0.0,
            size_mix_scale: 1.0,
            clump_temporal_mix: 0.0,
            clump_morph_period_sec: 8.0,
            debug_view: 0,
        },
        grain_v2: grain::grain_v2::Selection::Legacy,
        film_dust_amount: 0.0,
        film_scratch_amount: 0.0,
        gate_dust_amount: 0.0,
        gate_scratch_amount: 0.0,
        scan_route: ScanRoute::NegativePrint,
        glare_active: true,
        camera_filter_override: false,
    }
}

pub struct PrintControls {
    pub exposure: f64,
    pub exposure_compensation: bool,
    pub ymc: [f64; 3],
}
impl PrintControls {
    pub fn complete(self, p: &mut Params) {
        p.print_exposure = crate::exposure::finite_or(self.exposure, 1.0);
        p.print_exposure_compensation = i32::from(self.exposure_compensation);
        p.normalize_print_exposure = 1;
        p.print_ui_ymc_cc = self.ymc.map(|v| crate::exposure::finite_or(v, 0.0));
    }
}

fn bounded(value: f64, fallback: f64, lo: f64, hi: f64) -> f64 {
    if value.is_finite() {
        value.clamp(lo, hi)
    } else {
        fallback
    }
}
fn bounded_float(value: f64, fallback: f32, lo: f64, hi: f64) -> f32 {
    bounded(value, f64::from(fallback), lo, hi) as f32
}

pub struct GlareControls {
    pub active: bool,
    pub percent: f64,
    pub roughness: f64,
    pub blur: f64,
}
impl GlareControls {
    pub fn complete(self, p: &mut Params) {
        p.glare_active = self.active;
        p.glare_percent = f64::from(bounded_float(self.percent, 0.03, 0.0, 1.0));
        p.glare_roughness = f64::from(bounded_float(self.roughness, 0.7, 0.0, 1.0));
        p.glare_blur_sigma_px = f64::from(bounded_float(self.blur, 0.5, 0.0, 10.0));
    }
}

pub fn capture_levels(black: f64, white: f64) -> (f64, f64) {
    (
        bounded(black, 0.01, 0.0, 1.0),
        bounded(white, 0.98, 0.0, 1.0),
    )
}

/// Saved shadow controls contribute to capture reuse, even on Direct routes.
pub struct ShadowControls {
    pub factor: f64,
    pub density: f64,
    pub transition: f64,
}
#[cfg(test)]
impl Default for ShadowControls {
    fn default() -> Self {
        Self {
            factor: 0.0,
            density: 1.2,
            transition: 0.3,
        }
    }
}

pub struct EffectsControls {
    pub film_dust: f64,
    pub gate_dust: f64,
    pub film_scratch: f64,
    pub gate_scratch: f64,
    pub gate_weave: f64,
}
impl EffectsControls {
    pub fn complete(self, p: &mut Params) {
        p.film_dust_amount = bounded_float(self.film_dust, 0.0, 0.0, 10.0);
        p.gate_dust_amount = bounded_float(self.gate_dust, 0.0, 0.0, 10.0);
        p.film_scratch_amount = bounded_float(self.film_scratch, 0.0, 0.0, 10.0);
        p.gate_scratch_amount = bounded_float(self.gate_scratch, 0.0, 0.0, 10.0);
        p.gate_weave_amount = bounded(self.gate_weave, 0.0, 0.0, 10.0);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HalationControlField {
    ScatterAmount,
    ScatterSpatialScale,
    HalationAmount,
    HalationSpatialScale,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HalationControlReason {
    Nonfinite,
    BelowMinimum,
    AboveMaximum,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HalationControlError {
    pub field: HalationControlField,
    pub reason: HalationControlReason,
}

impl HalationControlError {
    pub fn diagnostic(self) -> &'static str {
        use HalationControlField as Field;
        use HalationControlReason as Reason;

        let by_reason = match self.field {
            Field::ScatterAmount => [
                "InvalidAuthoredControl component=scatter_halation field=scatter_amount reason=non_finite",
                "InvalidAuthoredControl component=scatter_halation field=scatter_amount reason=below_minimum",
                "InvalidAuthoredControl component=scatter_halation field=scatter_amount reason=above_maximum",
            ],
            Field::ScatterSpatialScale => [
                "InvalidAuthoredControl component=scatter_halation field=scatter_spatial_scale reason=non_finite",
                "InvalidAuthoredControl component=scatter_halation field=scatter_spatial_scale reason=below_minimum",
                "InvalidAuthoredControl component=scatter_halation field=scatter_spatial_scale reason=above_maximum",
            ],
            Field::HalationAmount => [
                "InvalidAuthoredControl component=scatter_halation field=halation_amount reason=non_finite",
                "InvalidAuthoredControl component=scatter_halation field=halation_amount reason=below_minimum",
                "InvalidAuthoredControl component=scatter_halation field=halation_amount reason=above_maximum",
            ],
            Field::HalationSpatialScale => [
                "InvalidAuthoredControl component=scatter_halation field=halation_spatial_scale reason=non_finite",
                "InvalidAuthoredControl component=scatter_halation field=halation_spatial_scale reason=below_minimum",
                "InvalidAuthoredControl component=scatter_halation field=halation_spatial_scale reason=above_maximum",
            ],
        };
        let [nonfinite, below, above] = by_reason;
        match self.reason {
            Reason::Nonfinite => nonfinite,
            Reason::BelowMinimum => below,
            Reason::AboveMaximum => above,
        }
    }
}

impl std::fmt::Display for HalationControlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.diagnostic())
    }
}

impl std::error::Error for HalationControlError {}

pub fn halation(active: bool, values: [f64; 4]) -> Result<HalationControls, HalationControlError> {
    use HalationControlField as Field;
    use HalationControlReason as Reason;

    let mut result = HalationControls {
        active,
        ..Default::default()
    };
    if !active {
        return Ok(result);
    }
    let fields = [
        Field::ScatterAmount,
        Field::ScatterSpatialScale,
        Field::HalationAmount,
        Field::HalationSpatialScale,
    ];
    let mut out = [0.0; 4];
    for ((field, raw), value) in fields.into_iter().zip(values).zip(&mut out) {
        let reason = if !raw.is_finite() {
            Some(Reason::Nonfinite)
        } else if raw < 0.0 {
            Some(Reason::BelowMinimum)
        } else if raw > 2.0 {
            Some(Reason::AboveMaximum)
        } else {
            None
        };
        if let Some(reason) = reason {
            return Err(HalationControlError { field, reason });
        }
        let v = raw as f32;
        *value = if v == 0.0 { 0.0 } else { v };
    }
    [
        result.scatter_amount,
        result.scatter_spatial_scale,
        result.halation_amount,
        result.halation_spatial_scale,
    ] = out;
    Ok(result)
}

#[cfg(test)]
#[test]
fn halation_bounds_preserve_values_and_first_invalid_control() {
    use HalationControlField as Field;
    use HalationControlReason as Reason;

    let valid = halation(true, [-0.0, 2.0, 1.25, 0.5]).unwrap();
    assert!(valid.active);
    assert_eq!(valid.scatter_amount.to_bits(), 0.0_f32.to_bits());
    assert_eq!(
        [
            valid.scatter_spatial_scale,
            valid.halation_amount,
            valid.halation_spatial_scale
        ],
        [2.0, 1.25, 0.5],
    );
    let rejected = [f64::INFINITY, -1.0, 3.0, f64::NAN];
    assert!(!halation(false, rejected).unwrap().active);
    for (index, (field, reason)) in [
        (Field::ScatterAmount, Reason::Nonfinite),
        (Field::ScatterSpatialScale, Reason::BelowMinimum),
        (Field::HalationAmount, Reason::AboveMaximum),
        (Field::HalationSpatialScale, Reason::Nonfinite),
    ]
    .into_iter()
    .enumerate()
    {
        let mut values = rejected;
        values[..index].fill(1.0);
        assert_eq!(
            halation(true, values).unwrap_err(),
            HalationControlError { field, reason },
        );
    }
}

pub fn diffusion(active: bool, family: i32, values: [f64; 9]) -> optics::DiffusionParams {
    optics::DiffusionParams {
        active,
        family: family.clamp(0, 3) as u32,
        strength: values[0],
        spatial_scale: values[1],
        halo_warmth: values[2],
        core_intensity: values[3],
        core_size: values[4],
        halo_intensity: values[5],
        halo_size: values[6],
        bloom_intensity: values[7],
        bloom_size: values[8],
    }
}
