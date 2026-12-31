//! Timed frame controls and host UI edits.

#![forbid(unsafe_code)]

use std::cell::RefCell;

use film_juicer_core::film::grain;
use film_juicer_core::optics::highlight_boost;
use film_juicer_core::profile::{self, Polarity, PrintTones, Role};
use film_juicer_core::capture::{HalationControls, HalationReflectionSource, PreflashControls};
use film_juicer_core::{capture, exposure, film, optics, print, state};
use film::dir::DirField;

use crate::instance::Instance;
use super::param_id::ParamId;
use super::host::{ParameterAccess, Status};
use super::instance::Controls;
use super::sys::OfxTime;

pub(super) enum CaptureError {
    Host(Status),
    Invalid(String),
}
impl From<Status> for CaptureError {
    fn from(status: Status) -> Self {
        Self::Host(status)
    }
}

// Tests replace only the typed value source. Key collection and the parameter
// walk are identical to the host path.
trait FrameSource {
    fn double(&self, id: ParamId) -> Result<f64, Status>;
    fn integer(&self, id: ParamId) -> Result<i32, Status>;
    fn double2(&self, id: ParamId) -> Result<[f64; 2], Status>;
    fn double3(&self, id: ParamId) -> Result<[f64; 3], Status>;
    fn string_bytes(&self, id: ParamId) -> Result<Vec<u8>, Status>;
}

struct TimedSource<'a> {
    access: ParameterAccess<'a>,
    time: OfxTime,
}
impl FrameSource for TimedSource<'_> {
    fn double(&self, id: ParamId) -> Result<f64, Status> {
        self.access.double_at_time(id, self.time)
    }
    fn integer(&self, id: ParamId) -> Result<i32, Status> {
        self.access.integer_at_time(id, self.time)
    }
    fn double2(&self, id: ParamId) -> Result<[f64; 2], Status> {
        self.access.double2_at_time(id, self.time)
    }
    fn double3(&self, id: ParamId) -> Result<[f64; 3], Status> {
        self.access.double3_at_time(id, self.time)
    }
    fn string_bytes(&self, id: ParamId) -> Result<Vec<u8>, Status> {
        self.access.string_at_time(id, self.time, None)
    }
}

struct FrameControls<S> {
    source: S,
    key: RefCell<Vec<u8>>,
}
impl<S: FrameSource> FrameControls<S> {
    fn new(source: S) -> Self {
        Self {
            source,
            key: RefCell::new(Vec::new()),
        }
    }
    fn record(&self, id: ParamId, bytes: &[u8], length: Option<usize>) -> Result<(), Status> {
        // Appending happens after the host call, with no RefCell borrow across it.
        let mut key = self.key.borrow_mut();
        let id = (id as usize).to_ne_bytes();
        let length = length.map(usize::to_ne_bytes);
        let capacity = id
            .len()
            .checked_add(bytes.len())
            .and_then(|size| size.checked_add(length.as_ref().map_or(0, |bytes| bytes.len())))
            .ok_or(Status::MEMORY)?;
        key.try_reserve(capacity).map_err(|_| Status::MEMORY)?;
        key.extend_from_slice(&id);
        if let Some(length) = length {
            key.extend_from_slice(&length);
        }
        key.extend_from_slice(bytes);
        Ok(())
    }
    fn double(&self, id: ParamId) -> Result<f64, Status> {
        let value = self.source.double(id)?;
        // Values that narrow to zero already share a preflash result within
        // their zero sign. C selects the neutral copy for either sign.
        let bits = if (id == ParamId::FilmProcessing && value == 0.0)
            || (id == ParamId::PrintPreflashC && value as f32 == 0.0)
        {
            0
        } else if matches!(
            id,
            ParamId::PrintPreflash | ParamId::PrintPreflashY | ParamId::PrintPreflashM
        ) && value as f32 == 0.0
        {
            f64::from(value as f32).to_bits()
        } else {
            value.to_bits()
        };
        self.record(id, &bits.to_ne_bytes(), None)?;
        Ok(value)
    }
    fn integer(&self, id: ParamId) -> Result<i32, Status> {
        let value = self.source.integer(id)?;
        self.record(id, &value.to_ne_bytes(), None)?;
        Ok(value)
    }
    fn processing(&self, stock: &str) -> Result<film::Processing, Status> {
        if !film::supports_processing(stock) {
            return Ok(film::Processing::default());
        }
        let stops = self.double(ParamId::FilmProcessing)?;
        let processing = film::Processing::new(stops).map_err(|_| Status::FAILED)?;
        if stops == 0.0 {
            return Ok(processing);
        }
        let id = ParamId::LinkProcessingExposure;
        let linked = self.source.integer(id)? != 0;
        self.record(id, &[u8::from(linked)], None)?;
        Ok(processing.with_link(linked))
    }
    fn double2(&self, id: ParamId) -> Result<[f64; 2], Status> {
        let values = self.source.double2(id)?;
        let [first, second] = values.map(f64::to_ne_bytes);
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(&first);
        bytes[8..].copy_from_slice(&second);
        self.record(id, &bytes, None)?;
        Ok(values)
    }
    fn double3(&self, id: ParamId) -> Result<[f64; 3], Status> {
        let values = self.source.double3(id)?;
        let [first, second, third] = values.map(f64::to_ne_bytes);
        let mut bytes = [0; 24];
        bytes[..8].copy_from_slice(&first);
        bytes[8..16].copy_from_slice(&second);
        bytes[16..].copy_from_slice(&third);
        self.record(id, &bytes, None)?;
        Ok(values)
    }
    fn string_bytes(&self, id: ParamId) -> Result<Vec<u8>, Status> {
        let value = self.source.string_bytes(id)?;
        self.record(id, &value, Some(value.len()))?;
        Ok(value)
    }

    fn frame_input(
        self,
        instance: &Instance,
        film_is_positive: impl FnOnce(&[u8]) -> Result<bool, Status>,
    ) -> Result<state::FrameInput<'_>, CaptureError> {
        let (params, preflash, processing) = read_controls(&self, film_is_positive)?;
        Ok(instance.frame_input(params, preflash, processing, self.key.into_inner()))
    }
}

pub(super) fn read_frame<'a>(
    instance: &'a Instance,
    access: ParameterAccess<'_>,
    time: OfxTime,
    film_is_positive: impl FnOnce(&[u8]) -> Result<bool, Status>,
) -> Result<state::FrameInput<'a>, CaptureError> {
    FrameControls::new(TimedSource { access, time }).frame_input(instance, film_is_positive)
}

fn invalid_diagnostic(text: &str) -> CaptureError {
    let mut diagnostic = String::new();
    if diagnostic.try_reserve_exact(text.len()).is_err() {
        return CaptureError::Host(Status::MEMORY);
    }
    diagnostic.push_str(text);
    CaptureError::Invalid(diagnostic)
}

fn diffusion(
    controls: &FrameControls<impl FrameSource>,
    print: bool,
) -> Result<optics::DiffusionParams, Status> {
    let names = if print {
        [
            ParamId::PrintDiffusionEnabled,
            ParamId::PrintDiffusionFamily,
            ParamId::PrintDiffusionStrength,
            ParamId::PrintDiffusionSpatialScale,
            ParamId::PrintDiffusionHaloWarmth,
            ParamId::PrintDiffusionCoreIntensity,
            ParamId::PrintDiffusionCoreSize,
            ParamId::PrintDiffusionHaloIntensity,
            ParamId::PrintDiffusionHaloSize,
            ParamId::PrintDiffusionBloomIntensity,
            ParamId::PrintDiffusionBloomSize,
        ]
    } else {
        [
            ParamId::CameraDiffusionEnabled,
            ParamId::CameraDiffusionFamily,
            ParamId::CameraDiffusionStrength,
            ParamId::CameraDiffusionSpatialScale,
            ParamId::CameraDiffusionHaloWarmth,
            ParamId::CameraDiffusionCoreIntensity,
            ParamId::CameraDiffusionCoreSize,
            ParamId::CameraDiffusionHaloIntensity,
            ParamId::CameraDiffusionHaloSize,
            ParamId::CameraDiffusionBloomIntensity,
            ParamId::CameraDiffusionBloomSize,
        ]
    };
    let active = controls.integer(names[0])? != 0;
    let family = controls.integer(names[1])?;
    let mut values = [0.0; 9];
    for (value, name) in values.iter_mut().zip(&names[2..]) {
        *value = controls.double(*name)?;
    }
    Ok(capture::diffusion(active, family, values))
}

fn capture_dir(
    controls: &FrameControls<impl FrameSource>,
    positive: bool,
) -> Result<film::dir::Params, CaptureError> {
    let active = controls.integer(ParamId::CouplersActive)? != 0;
    let stock = controls.integer(ParamId::CouplersGammaUseStock)? != 0;
    let mut dir = film::dir::capture_defaults(active, stock);
    if !active {
        return Ok(dir);
    }
    let checked = |field: DirField, raw| field.checked(raw).map_err(invalid_diagnostic);
    dir.amount = checked(DirField::Amount, controls.double(ParamId::CouplersAmount)?)?;
    if dir.amount == 0.0 {
        return Ok(dir);
    }
    dir.inhibition_same_layer = checked(
        DirField::InhibitionSame,
        controls.double(ParamId::CouplersInhibitionSameLayer)?,
    )?;
    dir.inhibition_interlayer = checked(
        DirField::InhibitionInter,
        controls.double(ParamId::CouplersInhibitionInterlayer)?,
    )?;
    dir.diffusion_size_um = checked(
        DirField::DiffusionCoreUm,
        controls.double(ParamId::CouplersDiffusionSizeUm)?,
    )?;
    if !stock {
        let same = controls.double3(ParamId::CouplersGammaSameLayerRgb)?;
        let r = controls.double2(ParamId::CouplersGammaInterlayerRToGb)?;
        let g = controls.double2(ParamId::CouplersGammaInterlayerGToRb)?;
        let b = controls.double2(ParamId::CouplersGammaInterlayerBToRg)?;
        for (dst, value) in dir.gamma_same_layer_rgb.iter_mut().zip(same) {
            *dst = checked(DirField::GammaSame, value)?;
        }
        for i in 0..2 {
            dir.gamma_interlayer_r_to_gb[i] = checked(DirField::GammaRToGb, r[i])?;
            dir.gamma_interlayer_g_to_rb[i] = checked(DirField::GammaGToRb, g[i])?;
            dir.gamma_interlayer_b_to_rg[i] = checked(DirField::GammaBToRg, b[i])?;
        }
    }
    let (name, field, destination) = if positive {
        (
            ParamId::CouplersLangmuirReceiverKRgb,
            DirField::ReceiverK,
            &mut dir.langmuir_receiver_k_rgb,
        )
    } else {
        (
            ParamId::CouplersLangmuirDonorKRgb,
            DirField::DonorK,
            &mut dir.langmuir_donor_k_rgb,
        )
    };
    for (dst, value) in destination.iter_mut().zip(controls.double3(name)?) {
        *dst = checked(field, value)?;
    }
    if dir.diffusion_size_um > 0.0 {
        dir.diffusion_tail_weight = checked(
            DirField::DiffusionTailWeight,
            controls.double(ParamId::CouplersDiffusionTailWeight)?,
        )?;
        if dir.diffusion_tail_weight > 0.0 {
            dir.diffusion_tail_um = checked(
                DirField::DiffusionTailUm,
                controls.double(ParamId::CouplersDiffusionTailUm)?,
            )?;
        }
    }
    Ok(dir)
}

fn invalid_halation(error: optics::Error) -> CaptureError {
    const PREFIX: &str = "InvalidAuthoredControl component=scatter_halation field=";
    let field = error.field().name();
    let channel = match error.channel() {
        Some(0) => " channel=R",
        Some(1) => " channel=G",
        Some(2) => " channel=B",
        _ => "",
    };
    let mut diagnostic = String::new();
    if diagnostic
        .try_reserve_exact(PREFIX.len() + field.len() + channel.len())
        .is_err()
    {
        return CaptureError::Host(Status::MEMORY);
    }
    diagnostic.push_str(PREFIX);
    diagnostic.push_str(field);
    diagnostic.push_str(channel);
    CaptureError::Invalid(diagnostic)
}

fn capture_halation(
    controls: &FrameControls<impl FrameSource>,
) -> Result<HalationControls, CaptureError> {
    if controls.integer(ParamId::HalationActive)? == 0 {
        return Ok(HalationControls::default());
    }
    let mut halation = capture::halation(
        true,
        [
            controls.double(ParamId::HalationScatterAmount)?,
            controls.double(ParamId::HalationScatterSpatialScale)?,
            controls.double(ParamId::HalationAmount)?,
            controls.double(ParamId::HalationSpatialScale)?,
        ],
    )
    .map_err(|error| invalid_diagnostic(error.diagnostic()))?;
    halation.shape = optics::HalationShape {
        scatter_core_um: controls.double3(ParamId::HalationScatterCoreSigmaUm)?,
        scatter_tail_um: controls.double3(ParamId::HalationScatterTailScaleUm)?,
        scatter_tail_weight: controls.double3(ParamId::HalationScatterTailWeight)?,
        bounce_count: controls.integer(ParamId::HalationBounceCount)?,
        bounce_decay: controls.double(ParamId::HalationBounceDecay)?,
        renormalize: controls.integer(ParamId::HalationRenormalize)? != 0,
    }
    .validate()
    .map_err(invalid_halation)?;
    halation.reflection = match controls.integer(ParamId::HalationReflectionSource)? {
        0 => HalationReflectionSource::Profile,
        1 => HalationReflectionSource::Custom {
            strength: controls.double3(ParamId::HalationStrengthRgb)?,
            first_sigma_um: controls.double3(ParamId::HalationFirstBounceSigmaUm)?,
        },
        _ => {
            return Err(invalid_diagnostic(
                "InvalidAuthoredControl component=scatter_halation field=reflection_source",
            ));
        }
    }
    .validate()
    .map_err(invalid_halation)?;
    Ok(halation)
}

fn capture_highlight_boost(
    controls: &FrameControls<impl FrameSource>,
) -> Result<highlight_boost::Controls, CaptureError> {
    let boost_ev =
        highlight_boost::Controls::validate_ev(controls.double(ParamId::HalationHighlightBoostEv)?)
            .map_err(|error| invalid_diagnostic(error.diagnostic()))?;
    if boost_ev == 0.0 {
        return Ok(highlight_boost::Controls::default());
    }
    highlight_boost::Controls {
        boost_ev,
        protection_ev: controls.double(ParamId::HalationHighlightProtectionEv)?,
        range: controls.double(ParamId::HalationHighlightBoostRange)?,
    }
    .validate()
    .map_err(|error| invalid_diagnostic(error.diagnostic()))
}

fn preflash_offsets(
    amount: f64,
    mut read: impl FnMut(ParamId) -> Result<f64, Status>,
) -> Result<[f64; 3], Status> {
    if amount as f32 > 0.0 {
        Ok([
            exposure::finite_or(read(ParamId::PrintPreflashY)?, 0.0),
            exposure::finite_or(read(ParamId::PrintPreflashM)?, 0.0),
            exposure::finite_or(read(ParamId::PrintPreflashC)?, 0.0),
        ])
    } else {
        Ok([0.0; 3])
    }
}

fn read_controls(
    controls: &FrameControls<impl FrameSource>,
    film_is_positive: impl FnOnce(&[u8]) -> Result<bool, Status>,
) -> Result<(capture::Params, PreflashControls, film::Processing), CaptureError> {
    let mut p = capture::defaults();
    p.scatter_halation = capture_halation(controls)?;
    p.highlight_boost = capture_highlight_boost(controls)?;
    p.camera_film_format_long_edge_mm =
        film::input::film_format_mm(controls.double(ParamId::CameraFilmFormatMm)?)
            .map_err(invalid_diagnostic)?;
    let film = profile::capture_key(Role::Film, controls.string_bytes(ParamId::FilmProfileKey)?)
        .map_err(|_| Status::MEMORY)?;
    let print = profile::capture_key(
        Role::Print,
        controls.string_bytes(ParamId::PrintProfileKey)?,
    )
    .map_err(|_| Status::MEMORY)?;
    let polarity = film_is_positive(&film)?;
    let route = controls.string_bytes(ParamId::ScanRoute)?;
    p.scan_route = capture::route(polarity, &route);
    p.spectral_upsampling_mode = controls.integer(ParamId::SpectralUpsampling)?;
    let reference_illuminant = controls.integer(ParamId::ReferenceIlluminant)?;
    p.enlarger_illuminant = controls.integer(ParamId::EnlargerIlluminant)?;
    let film_gamma = controls.double(ParamId::FilmGammaFactor)?;
    let print_gamma = controls.double(ParamId::PrintGammaFactor)?;
    p.film_gamma_factor = film::capture_gamma(film_gamma).map_err(invalid_diagnostic)?;
    p.print_gamma_factor =
        print::capture_gamma(print_gamma, p.scan_route.is_print()).map_err(invalid_diagnostic)?;
    if p.scan_route.is_print() {
        let shadow = controls.double(ParamId::PrintShadowCompression)?;
        let highlight = controls.double(ParamId::PrintHighlightCompression)?;
        p.print_tones = PrintTones::new(shadow, highlight).ok_or_else(|| {
            invalid_diagnostic("Shadow comp and Highlight comp must be between -1 and +1.")
        })?;
    }
    p.camera_diffusion = diffusion(controls, false)?;
    p.enlarger_diffusion = diffusion(controls, true)?;
    let print_exposure = controls.double(ParamId::PrintExposure)?;
    capture::PrintControls {
        exposure: print_exposure,
        exposure_compensation: controls.integer(ParamId::PrintExposureCompensation)? != 0,
        ymc: [
            controls.double(ParamId::EnlargerY)?,
            controls.double(ParamId::EnlargerM)?,
            controls.double(ParamId::EnlargerC)?,
        ],
    }
    .complete(&mut p);
    let shadow = capture::ShadowControls {
        factor: controls.double(ParamId::PrintShadowCompensationFactor)?,
        density: controls.double(ParamId::PrintShadowCompensationDensity)?,
        transition: controls.double(ParamId::PrintShadowCompensationTransition)?,
    };
    capture::GlareControls {
        active: controls.integer(ParamId::GlareActive)? != 0,
        percent: controls.double(ParamId::GlarePercent)?,
        roughness: controls.double(ParamId::GlareRoughness)?,
        blur: controls.double(ParamId::GlareBlurSigmaPx)?,
    }
    .complete(&mut p);
    p.input_color_space = controls.integer(ParamId::InputColorSpace)?;
    p.input_cctf_decoding = i32::from(controls.integer(ParamId::InputCctfDecoding)? != 0);
    p.input_compression_enabled = i32::from(controls.integer(ParamId::InputCompression)? != 0);
    p.hanatos2025_adaptation_window =
        i32::from(controls.integer(ParamId::Hanatos2025AdaptationWindow)? != 0);
    p.hanatos2025_adaptation_surface =
        i32::from(controls.integer(ParamId::Hanatos2025AdaptationSurface)? != 0);
    p.camera_exposure_compensation_ev = exposure::authored_ev(controls.double(ParamId::Exposure)?);
    p.camera_auto_exposure_enabled = i32::from(controls.integer(ParamId::CameraAutoExposure)? != 0);
    p.camera_metering_method = controls.integer(ParamId::CameraMeteringMethod)?;
    p.grain = capture_legacy_grain(controls)?;
    {
        use grain::grain_v2::{Controls as V2Controls, Selection};
        let model = controls.string_bytes(ParamId::GrainModel)?;
        p.grain_v2 = match model.as_slice() {
            b"current" => Selection::Legacy,
            b"film_v1" if !p.grain.active => Selection::GrainV2Disabled,
            b"film_v1" => Selection::GrainV2(V2Controls {
                amount_ev: controls.double(ParamId::GrainV2AmountEv)? as f32,
                texel_pitch_um: controls.double(ParamId::GrainV2TexelPitchUm)? as f32,
                chroma_fraction: controls.double(ParamId::GrainV2ChromaFraction)? as f32,
            }),
            _ => return Err(invalid_diagnostic("unsupported grain model")),
        };
    }
    capture::EffectsControls {
        film_dust: controls.double(ParamId::FilmDustAmount)?,
        gate_dust: controls.double(ParamId::GateDustAmount)?,
        film_scratch: controls.double(ParamId::FilmScratchAmount)?,
        gate_scratch: controls.double(ParamId::GateScratchAmount)?,
        gate_weave: controls.double(ParamId::GateWeaveAmount)?,
    }
    .complete(&mut p);
    p.dir_couplers = capture_dir(controls, polarity)?;
    p.scanner_lens_blur_sigma_px = controls.double(ParamId::ScannerLensBlurSigmaPx)?;
    p.scanner_unsharp_mask = controls.double2(ParamId::ScannerUnsharpMask)?;
    p.scanner_black_correction = i32::from(controls.integer(ParamId::ScannerBlackCorrection)? != 0);
    p.scanner_white_correction = i32::from(controls.integer(ParamId::ScannerWhiteCorrection)? != 0);
    let black = controls.double(ParamId::ScannerBlackLevel)?;
    let white = controls.double(ParamId::ScannerWhiteLevel)?;
    (p.scanner_black_level, p.scanner_white_level) = capture::capture_levels(black, white);
    p.output_color_space = controls.integer(ParamId::OutputColorSpace)?;
    p.output_cctf_encoding = i32::from(controls.integer(ParamId::OutputCctfEncoding)? != 0);
    p.clip_output = i32::from(controls.integer(ParamId::ClipOutput)? != 0);
    p.output_gamut_compression_enabled =
        i32::from(controls.integer(ParamId::OutputGamutCompression)? != 0);
    let (params, _) = capture::Captured::new(p, film, print, reference_illuminant, shadow)
        .admit()
        .map_err(|_| Status::FATAL)?;
    let processing = controls.processing(&params.film_profile_key)?;
    let preflash = if params.scan_route.is_print() {
        let amount = exposure::finite_or(controls.double(ParamId::PrintPreflash)?, 0.0);
        PreflashControls {
            exposure: amount,
            ymc_cc: preflash_offsets(amount, |id| controls.double(id))?,
        }
    } else {
        PreflashControls::default()
    };
    Ok((params, preflash, processing))
}

fn film_key(controls: &Controls<'_>) -> Result<Vec<u8>, Status> {
    profile::capture_key(Role::Film, controls.string_bytes(ParamId::FilmProfileKey)?)
        .map_err(|_| Status::MEMORY)
}

pub(super) fn positive(catalog: &profile::Catalog, key: &[u8]) -> bool {
    catalog
        .films()
        .iter()
        .find(|entry| entry.key().as_bytes() == key)
        .is_some_and(|entry| entry.polarity() == Polarity::Positive)
}

pub(super) fn initialize(controls: &Controls<'_>) -> Result<(), Status> {
    refresh_route_ui(controls, true)?;
    update_metering(controls)?;
    update_output_clipping(controls)?;
    update_halation(controls)?;
    update_highlight_boost(controls)?;
    update_grain_model(controls)?;
    Ok(())
}

fn refresh_route_ui(controls: &Controls<'_>, update_exposure: bool) -> Result<(), Status> {
    let key = film_key(controls)?;
    let positive = positive(controls.catalog()?.as_ref(), &key);
    let selection = controls.string_bytes(ParamId::ScanRoute)?;
    let print = capture::route(positive, &selection).is_print();
    update_diffusion(controls, print)?;
    update_gamma(controls, print, positive)?;
    update_spectral(controls)?;
    if update_exposure {
        let supported = std::str::from_utf8(&key).is_ok_and(film::supports_processing);
        controls.set_enabled(ParamId::FilmProcessing, supported)?;
        controls.set_enabled(ParamId::LinkProcessingExposure, supported)?;
        controls.set_enabled(ParamId::PrintExposureCompensation, print)?;
        controls.set_enabled(ParamId::PrintExposure, print)?;
    }
    Ok(())
}

fn update_output_clipping(controls: &Controls<'_>) -> Result<(), Status> {
    let linear = controls.integer(ParamId::OutputCctfEncoding)? == 0;
    controls.set_enabled(ParamId::ClipOutput, linear)
}

fn update_metering(controls: &Controls<'_>) -> Result<(), Status> {
    let auto = controls.integer(ParamId::CameraAutoExposure)? != 0;
    controls.set_enabled(ParamId::CameraMeteringMethod, auto)
}

fn update_halation(controls: &Controls<'_>) -> Result<(), Status> {
    let active = controls.integer(ParamId::HalationActive)? != 0;
    let custom = active && controls.integer(ParamId::HalationReflectionSource)? == 1;
    for name in [
        ParamId::HalationScatterCoreSigmaUm,
        ParamId::HalationScatterTailScaleUm,
        ParamId::HalationScatterTailWeight,
        ParamId::HalationReflectionSource,
        ParamId::HalationBounceCount,
        ParamId::HalationBounceDecay,
        ParamId::HalationRenormalize,
    ] {
        controls.set_enabled(name, active)?;
    }
    controls.set_enabled(ParamId::HalationStrengthRgb, custom)?;
    controls.set_enabled(ParamId::HalationFirstBounceSigmaUm, custom)
}

fn update_highlight_boost(controls: &Controls<'_>) -> Result<(), Status> {
    let active = controls.double(ParamId::HalationHighlightBoostEv)? > 0.0;
    controls.set_enabled(ParamId::HalationHighlightProtectionEv, active)?;
    controls.set_enabled(ParamId::HalationHighlightBoostRange, active)
}
fn update_grain_model(controls: &Controls<'_>) -> Result<(), Status> {
    let model = controls.string_bytes(ParamId::GrainModel)?;
    let grain_v2_selected = match model.as_slice() {
        b"current" => false,
        b"film_v1" => true,
        _ => return Err(Status::FAILED),
    };
    for name in [
        ParamId::GrainV2AmountEv,
        ParamId::GrainV2TexelPitchUm,
        ParamId::GrainV2ChromaFraction,
    ] {
        controls.set_secret(name, !grain_v2_selected)?;
    }
    for name in [
        ParamId::GrainSublayersActive,
        ParamId::GrainPreset,
        ParamId::GrainAmplitude,
        ParamId::GrainBlur,
        ParamId::GrainSharpness,
        ParamId::GrainChroma,
        ParamId::GrainTexture,
        ParamId::GrainResetAdvanced,
        ParamId::GrainParticleAreaUm2,
        ParamId::GrainParticleScaleMaster,
        ParamId::GrainParticleScaleLayersMaster,
        ParamId::GrainDensityMinMaster,
        ParamId::GrainUniformityMaster,
        ParamId::GrainBlurDyeCloudsUm,
        ParamId::GrainSizeMixWeight,
        ParamId::GrainSizeMixWeightMid,
        ParamId::GrainSizeMixScale,
        ParamId::GrainMicroStructure,
        ParamId::GrainDebugView,
        ParamId::GrainClumpTemporalMix,
        ParamId::GrainClumpMorphPeriodSec,
    ] {
        controls.set_secret(name, grain_v2_selected)?;
    }
    Ok(())
}

fn update_grain_chroma(controls: &Controls<'_>) -> Result<(), Status> {
    controls.set_enabled(ParamId::GrainChroma, true)?;
    controls.set_hint(ParamId::GrainChroma, controls.grain_chroma_hint())
}

fn update_grain_label(controls: &Controls<'_>, custom: bool) -> Result<(), Status> {
    let suffix: &[u8] = if custom { b" (Custom)" } else { b"" };
    let mut label = Vec::new();
    let length = controls
        .base_grain_label()
        .len()
        .checked_add(suffix.len())
        .ok_or(Status::MEMORY)?;
    label
        .try_reserve_exact(length)
        .map_err(|_| Status::MEMORY)?;
    label.extend_from_slice(controls.base_grain_label());
    if custom {
        label.extend_from_slice(suffix);
    }
    controls.set_label(ParamId::GrainPreset, &label)
}

fn apply_dir_defaults(controls: &Controls<'_>) -> Result<(), Status> {
    if controls.integer(ParamId::CouplersGammaUseStock)? == 0 {
        return Ok(());
    }
    let key = film_key(controls)?;
    if let Some(defaults) = controls.film_defaults(&key)? {
        controls.set_double3(
            ParamId::CouplersGammaSameLayerRgb,
            defaults.gamma_samelayer_rgb.map(|v| f64::from(v as f32)),
        )?;
        controls.set_double2(
            ParamId::CouplersGammaInterlayerRToGb,
            defaults
                .gamma_interlayer_r_to_gb
                .map(|v| f64::from(v as f32)),
        )?;
        controls.set_double2(
            ParamId::CouplersGammaInterlayerGToRb,
            defaults
                .gamma_interlayer_g_to_rb
                .map(|v| f64::from(v as f32)),
        )?;
        controls.set_double2(
            ParamId::CouplersGammaInterlayerBToRg,
            defaults
                .gamma_interlayer_b_to_rg
                .map(|v| f64::from(v as f32)),
        )?;
    }
    Ok(())
}

pub(super) fn change(
    controls: &Controls<'_>,
    id: Option<ParamId>,
    edit: bool,
    user: bool,
) -> Result<(), Status> {
    if user && id == Some(ParamId::CameraFilmFormatPreset) {
        if let Some(mm) =
            film::input::film_format_preset(controls.integer(ParamId::CameraFilmFormatPreset)?)
        {
            controls.set_double(ParamId::CameraFilmFormatMm, mm)?;
        }
    } else if user && id == Some(ParamId::CameraFilmFormatMm) {
        controls.set_integer(ParamId::CameraFilmFormatPreset, 0)?;
    }
    if user
        && matches!(
            id,
            Some(
                ParamId::CouplersGammaSameLayerRgb
                    | ParamId::CouplersGammaInterlayerRToGb
                    | ParamId::CouplersGammaInterlayerGToRb
                    | ParamId::CouplersGammaInterlayerBToRg
            )
        )
    {
        controls.set_integer(ParamId::CouplersGammaUseStock, 0)?;
    }
    if edit && id == Some(ParamId::FilmProfileKey) {
        let key = film_key(controls)?;
        let positive_film = positive(controls.catalog()?.as_ref(), &key);
        let selection = controls.string_bytes(ParamId::ScanRoute)?;
        let mismatch = match selection.as_slice() {
            b"NegativeDirectScan" | b"NegativePrintScan" => positive_film,
            b"PositiveDirectScan" | b"PositivePrintScan" => !positive_film,
            _ => false,
        };
        if mismatch {
            controls.set_string_bytes(
                ParamId::ScanRoute,
                capture::route_key(capture::default_route(positive_film)),
            )?;
        }
    }
    if user && id == Some(ParamId::GrainPreset) {
        let index = controls.integer(ParamId::GrainPreset)?;
        apply_grain_preset(controls, index)?;
        update_grain_label(controls, false)?;
        update_grain_chroma(controls)?;
        return Ok(());
    }
    if user && id == Some(ParamId::GrainResetAdvanced) {
        reset_grain_advanced(controls)?;
        update_grain_chroma(controls)?;
        return Ok(());
    }
    if user
        && matches!(
            id,
            Some(
                ParamId::GrainAmplitude
                    | ParamId::GrainBlur
                    | ParamId::GrainSharpness
                    | ParamId::GrainChroma
                    | ParamId::GrainTexture
                    | ParamId::GrainSublayersActive
                    | ParamId::GrainParticleAreaUm2
                    | ParamId::GrainParticleScaleMaster
                    | ParamId::GrainParticleScaleLayersMaster
                    | ParamId::GrainDensityMinMaster
                    | ParamId::GrainUniformityMaster
                    | ParamId::GrainParticleScale
                    | ParamId::GrainParticleScaleLayers
                    | ParamId::GrainDensityMin
                    | ParamId::GrainUniformity
                    | ParamId::GrainBlurDyeCloudsUm
                    | ParamId::GrainSizeMixWeight
                    | ParamId::GrainSizeMixWeightMid
                    | ParamId::GrainSizeMixScale
                    | ParamId::GrainMicroStructure
                    | ParamId::GrainClumpTemporalMix
                    | ParamId::GrainClumpMorphPeriodSec
            )
        )
    {
        update_grain_label(controls, true)?;
    }
    update_grain_chroma(controls)?;
    if user {
        for (master_name, triplet_name, control) in [
            (
                ParamId::GrainParticleScaleMaster,
                ParamId::GrainParticleScale,
                grain::GrainRatioControl::ParticleScale,
            ),
            (
                ParamId::GrainParticleScaleLayersMaster,
                ParamId::GrainParticleScaleLayers,
                grain::GrainRatioControl::ParticleScaleLayers,
            ),
            (
                ParamId::GrainDensityMinMaster,
                ParamId::GrainDensityMin,
                grain::GrainRatioControl::DensityMin,
            ),
            (
                ParamId::GrainUniformityMaster,
                ParamId::GrainUniformity,
                grain::GrainRatioControl::Uniformity,
            ),
        ] {
            if id == Some(master_name) {
                let master = controls.double(master_name)?;
                if master.is_finite() {
                    let values = controls.double3(triplet_name)?;
                    if let Some(values) = control.values(master, values) {
                        controls.set_double3(triplet_name, values)?;
                    }
                }
                break;
            }
        }
        if id == Some(ParamId::GrainSharpness) {
            let value = controls.double(ParamId::GrainSharpness)?;
            if let Some(blur) = grain::sharpness_link(value) {
                controls.set_double(ParamId::GrainBlurDyeCloudsUm, blur)?;
            }
        }
        if id == Some(ParamId::GrainTexture) {
            let value = controls.double(ParamId::GrainTexture)?;
            if let Some((weight, micro)) = grain::texture_link(value) {
                controls.set_double(ParamId::GrainSizeMixWeight, weight)?;
                controls.set_double2(ParamId::GrainMicroStructure, micro)?;
            }
        }
    }
    refresh_route_ui(
        controls,
        matches!(id, Some(ParamId::FilmProfileKey | ParamId::ScanRoute)),
    )?;
    if id == Some(ParamId::OutputCctfEncoding) {
        update_output_clipping(controls)?;
    }
    if id == Some(ParamId::CameraAutoExposure) {
        update_metering(controls)?;
    }
    if id == Some(ParamId::GrainModel) {
        update_grain_model(controls)?;
    }
    if matches!(
        id,
        Some(ParamId::HalationActive | ParamId::HalationReflectionSource)
    ) {
        update_halation(controls)?;
    }
    if id == Some(ParamId::HalationHighlightBoostEv) {
        update_highlight_boost(controls)?;
    }
    if edit
        && matches!(
            id,
            Some(ParamId::FilmProfileKey | ParamId::CouplersGammaUseStock)
        )
    {
        apply_dir_defaults(controls)?;
    }
    Ok(())
}

fn update_diffusion(controls: &Controls<'_>, print_route: bool) -> Result<(), Status> {
    let camera_enabled = controls.integer(ParamId::CameraDiffusionEnabled)? != 0;
    let print_enabled = controls.integer(ParamId::PrintDiffusionEnabled)? != 0;
    for (names, visible, enabled) in [
        (
            [
                ParamId::CameraDiffusionEnabled,
                ParamId::CameraDiffusionFamily,
                ParamId::CameraDiffusionStrength,
                ParamId::CameraDiffusionSpatialScale,
                ParamId::CameraDiffusionHaloWarmth,
                ParamId::CameraDiffusionCoreIntensity,
                ParamId::CameraDiffusionCoreSize,
                ParamId::CameraDiffusionHaloIntensity,
                ParamId::CameraDiffusionHaloSize,
                ParamId::CameraDiffusionBloomIntensity,
                ParamId::CameraDiffusionBloomSize,
            ],
            true,
            camera_enabled,
        ),
        (
            [
                ParamId::PrintDiffusionEnabled,
                ParamId::PrintDiffusionFamily,
                ParamId::PrintDiffusionStrength,
                ParamId::PrintDiffusionSpatialScale,
                ParamId::PrintDiffusionHaloWarmth,
                ParamId::PrintDiffusionCoreIntensity,
                ParamId::PrintDiffusionCoreSize,
                ParamId::PrintDiffusionHaloIntensity,
                ParamId::PrintDiffusionHaloSize,
                ParamId::PrintDiffusionBloomIntensity,
                ParamId::PrintDiffusionBloomSize,
            ],
            print_route,
            print_enabled,
        ),
    ] {
        for (index, name) in names.into_iter().enumerate() {
            controls.set_secret(name, !visible)?;
            controls.set_enabled(name, visible && (index == 0 || enabled))?;
        }
    }
    Ok(())
}

fn update_gamma(controls: &Controls<'_>, print_route: bool, positive: bool) -> Result<(), Status> {
    controls.set_enabled(ParamId::PrintGammaFactor, print_route)?;
    controls.set_enabled(ParamId::PrintShadowCompression, print_route)?;
    controls.set_enabled(ParamId::PrintHighlightCompression, print_route)?;
    let active = controls.integer(ParamId::CouplersActive)? != 0;
    let core = controls.double(ParamId::CouplersDiffusionSizeUm)?;
    let tail_weight = controls.double(ParamId::CouplersDiffusionTailWeight)?;
    controls.set_enabled(ParamId::CouplersLangmuirDonorKRgb, active && !positive)?;
    controls.set_enabled(ParamId::CouplersLangmuirReceiverKRgb, active && positive)?;
    controls.set_enabled(ParamId::CouplersDiffusionTailWeight, active && core > 0.0)?;
    controls.set_enabled(
        ParamId::CouplersDiffusionTailUm,
        active && core > 0.0 && tail_weight > 0.0,
    )
}

fn update_spectral(controls: &Controls<'_>) -> Result<(), Status> {
    let mode = controls.integer(ParamId::SpectralUpsampling)?;
    controls.set_enabled(ParamId::InputCompression, mode != 1)?;
    controls.set_enabled(ParamId::Hanatos2025AdaptationWindow, mode == 0)?;
    controls.set_enabled(ParamId::Hanatos2025AdaptationSurface, mode == 0)
}

fn write_grain_advanced(
    controls: &Controls<'_>,
    preset: grain::PresetDefaults,
    advanced: grain::AdvancedDefaults,
    edit: grain::GrainDefaultsEdit,
) -> Result<(), Status> {
    let values = grain::advanced_writes(preset, advanced, edit);
    controls.set_double(ParamId::GrainParticleAreaUm2, preset.particle_area_um2)?;
    for (master_name, triplet_name, master, triplet) in [
        (
            ParamId::GrainParticleScaleMaster,
            ParamId::GrainParticleScale,
            preset.particle_scale_master,
            values.triplets[0],
        ),
        (
            ParamId::GrainParticleScaleLayersMaster,
            ParamId::GrainParticleScaleLayers,
            preset.particle_scale_layers_master,
            values.triplets[1],
        ),
        (
            ParamId::GrainDensityMinMaster,
            ParamId::GrainDensityMin,
            preset.density_min_master,
            values.triplets[2],
        ),
        (
            ParamId::GrainUniformityMaster,
            ParamId::GrainUniformity,
            preset.uniformity_master,
            values.triplets[3],
        ),
    ] {
        controls.set_double(master_name, master)?;
        controls.set_double3(triplet_name, triplet)?;
    }
    controls.set_double(ParamId::GrainBlurDyeCloudsUm, values.blur_dye_clouds)?;
    controls.set_double(ParamId::GrainSizeMixWeight, values.size_mix_weight)?;
    controls.set_double(ParamId::GrainSizeMixWeightMid, values.mid_weight)?;
    controls.set_double(ParamId::GrainSizeMixScale, values.size_mix_scale)?;
    controls.set_double2(ParamId::GrainMicroStructure, values.micro_structure)?;
    controls.set_double(ParamId::GrainClumpTemporalMix, values.clump_temporal_mix)?;
    controls.set_double(
        ParamId::GrainClumpMorphPeriodSec,
        values.clump_morph_period_sec,
    )
}

fn apply_grain_preset(controls: &Controls<'_>, index: i32) -> Result<(), Status> {
    let preset = grain::preset_defaults(index);
    let advanced = grain::advanced_defaults(preset, preset.sharpness, preset.texture);
    controls.set_double(ParamId::GrainAmplitude, preset.amount_ev)?;
    controls.set_double(ParamId::GrainBlur, preset.size_px)?;
    controls.set_double(ParamId::GrainSharpness, preset.sharpness)?;
    controls.set_double(ParamId::GrainChroma, preset.chroma)?;
    controls.set_double(ParamId::GrainTexture, preset.texture)?;
    controls.set_integer(
        ParamId::GrainSublayersActive,
        i32::from(preset.sublayers_active),
    )?;
    write_grain_advanced(controls, preset, advanced, grain::GrainDefaultsEdit::Preset)
}

fn reset_grain_advanced(controls: &Controls<'_>) -> Result<(), Status> {
    let preset = grain::preset_defaults(controls.integer(ParamId::GrainPreset)?);
    let sharpness = controls.double(ParamId::GrainSharpness)?;
    let texture = controls.double(ParamId::GrainTexture)?;
    let advanced = grain::reset_advanced_defaults(preset, sharpness, texture);
    write_grain_advanced(controls, preset, advanced, grain::GrainDefaultsEdit::Reset)
}

fn capture_legacy_grain(
    controls: &FrameControls<impl FrameSource>,
) -> Result<grain::Params, Status> {
    let authored = grain::CaptureControls {
        active: controls.integer(ParamId::GrainActive)? != 0,
        preset: controls.integer(ParamId::GrainPreset)?,
        sublayers_active: controls.integer(ParamId::GrainSublayersActive)? != 0,
        amount_ev: controls.double(ParamId::GrainAmplitude)?,
        size_px: controls.double(ParamId::GrainBlur)?,
        sharpness: controls.double(ParamId::GrainSharpness)?,
        chroma: controls.double(ParamId::GrainChroma)?,
        texture: controls.double(ParamId::GrainTexture)?,
        particle_area_um2: controls.double(ParamId::GrainParticleAreaUm2)?,
        size_mix_scale: controls.double(ParamId::GrainSizeMixScale)?,
        coarse_weight: controls.double(ParamId::GrainSizeMixWeight)?,
        mid_weight: controls.double(ParamId::GrainSizeMixWeightMid)?,
        dye_cloud_blur_um: controls.double(ParamId::GrainBlurDyeCloudsUm)?,
        particle_scale_cmy: controls.double3(ParamId::GrainParticleScale)?,
        particle_scale_layers: controls.double3(ParamId::GrainParticleScaleLayers)?,
        particle_density_min_cmy: controls.double3(ParamId::GrainDensityMin)?,
        uniformity_cmy: controls.double3(ParamId::GrainUniformity)?,
        clump_temporal_mix: controls.double(ParamId::GrainClumpTemporalMix)?,
        clump_morph_period_sec: controls.double(ParamId::GrainClumpMorphPeriodSec)?,
        micro_structure: controls.double2(ParamId::GrainMicroStructure)?,
        debug_view: controls.integer(ParamId::GrainDebugView)?,
    };
    Ok(authored.complete())
}

#[cfg(test)]
mod render_read_tests {
    use super::*;
    use crate::ofx::param_id::Kind;
    use film_juicer_core::assets::Assets;
    use film_juicer_core::film::grain::grain_v2::Raster;
    use film_juicer_core::recipe::RenderFrame;
    use std::path::Path;
    use std::sync::Arc;

    struct Values<'a> {
        print: bool,
        positive: bool,
        advanced: bool,
        change: Option<(ParamId, usize)>,
        scalars: &'a [(ParamId, f64)],
        reads: &'a RefCell<Vec<&'static str>>,
    }

    impl Values<'_> {
        fn visited(&self, id: ParamId) {
            self.reads.borrow_mut().push(id.name().to_str().unwrap());
        }

        fn lane(&self, id: ParamId, lane: usize, value: f64) -> f64 {
            if self.change == Some((id, lane)) {
                value.next_up()
            } else {
                value
            }
        }
    }

    impl FrameSource for Values<'_> {
        fn double(&self, id: ParamId) -> Result<f64, Status> {
            self.visited(id);
            if let Some((_, value)) = self.scalars.iter().find(|(control, _)| *control == id) {
                return Ok(*value);
            }
            let value = match id.name().to_bytes() {
                b"FilmGammaFactor"
                | b"PrintGammaFactor"
                | b"FilmGrainTexelPitchUm"
                | b"HalationScatterSpatialScale"
                | b"HalationSpatialScale" => 1.0,
                b"CameraFilmFormatMm" => 36.0,
                b"HalationHighlightBoostEv" | b"PrintPreflash" if !self.advanced => 0.0,
                b"CouplersDiffusionSizeUm" | b"HalationHighlightProtectionEv" => 4.0,
                _ => 0.25,
            };
            Ok(self.lane(id, 0, value))
        }

        fn integer(&self, id: ParamId) -> Result<i32, Status> {
            self.visited(id);
            if let Some((_, value)) = self.scalars.iter().find(|(control, _)| *control == id) {
                return Ok(*value as i32);
            }
            let value = match id.name().to_bytes() {
                b"HalationActive" | b"GrainActive" | b"CouplersActive" => i32::from(self.advanced),
                b"HalationReflectionSource" => 1,
                b"HalationBounceCount" => 3,
                _ => 0,
            };
            Ok(if self.change == Some((id, 0)) {
                value ^ 1
            } else {
                value
            })
        }

        fn double2(&self, id: ParamId) -> Result<[f64; 2], Status> {
            self.visited(id);
            Ok([self.lane(id, 0, 0.25), self.lane(id, 1, 0.5)])
        }

        fn double3(&self, id: ParamId) -> Result<[f64; 3], Status> {
            self.visited(id);
            let values = if id == ParamId::HalationFirstBounceSigmaUm {
                [65.0; 3]
            } else {
                [0.25, 0.5, 0.75]
            };
            Ok(std::array::from_fn(|lane| {
                self.lane(id, lane, values[lane])
            }))
        }

        fn string_bytes(&self, id: ParamId) -> Result<Vec<u8>, Status> {
            self.visited(id);
            let changed = self.change == Some((id, 0));
            let value: &[u8] = match id.name().to_bytes() {
                b"FilmProfileKey" if self.positive && changed => b"fujifilm_velvia_100",
                b"FilmProfileKey" if self.positive => b"fujifilm_provia_100f",
                b"FilmProfileKey" if changed => b"kodak_ektar_100",
                b"FilmProfileKey" => b"kodak_portra_400",
                b"PrintProfileKey" if changed => b"kodak_2383",
                b"PrintProfileKey" => b"kodak_portra_endura",
                b"ScanRoute" if (self.positive != changed) && self.print => b"PositivePrintScan",
                b"ScanRoute" if self.print => b"NegativePrintScan",
                b"ScanRoute" if self.positive != changed => b"PositiveDirectScan",
                b"ScanRoute" => b"NegativeDirectScan",
                b"GrainModel" if !changed => b"film_v1",
                b"GrainModel" => b"current",
                _ => unreachable!("unexpected string control"),
            };
            Ok(value.to_vec())
        }
    }

    fn expected_getters(print: bool, positive: bool, advanced: bool) -> Vec<&'static str> {
        let mut names = vec!["HalationActive"];
        if advanced {
            names.extend([
                "HalationScatterAmount",
                "HalationScatterSpatialScale",
                "HalationAmount",
                "HalationSpatialScale",
                "HalationScatterCoreSigmaUm",
                "HalationScatterTailScaleUm",
                "HalationScatterTailWeight",
                "HalationBounceCount",
                "HalationBounceDecay",
                "HalationRenormalize",
                "HalationReflectionSource",
                "HalationStrengthRgb",
                "HalationFirstBounceSigmaUm",
            ]);
        }
        names.push("HalationHighlightBoostEv");
        if advanced {
            names.extend([
                "HalationHighlightProtectionEv",
                "HalationHighlightBoostRange",
            ]);
        }
        names.extend([
            "CameraFilmFormatMm",
            "FilmProfileKey",
            "PrintProfileKey",
            "ScanRoute",
            "SpectralUpsampling",
            "ReferenceIlluminant",
            "EnlargerIlluminant",
            "FilmGammaFactor",
            "PrintGammaFactor",
        ]);
        if print {
            names.extend(["PrintShadowCompression", "PrintHighlightCompression"]);
        }
        names.extend([
            "CameraDiffusionEnabled",
            "CameraDiffusionFamily",
            "CameraDiffusionStrength",
            "CameraDiffusionSpatialScale",
            "CameraDiffusionHaloWarmth",
            "CameraDiffusionCoreIntensity",
            "CameraDiffusionCoreSize",
            "CameraDiffusionHaloIntensity",
            "CameraDiffusionHaloSize",
            "CameraDiffusionBloomIntensity",
            "CameraDiffusionBloomSize",
            "PrintDiffusionEnabled",
            "PrintDiffusionFamily",
            "PrintDiffusionStrength",
            "PrintDiffusionSpatialScale",
            "PrintDiffusionHaloWarmth",
            "PrintDiffusionCoreIntensity",
            "PrintDiffusionCoreSize",
            "PrintDiffusionHaloIntensity",
            "PrintDiffusionHaloSize",
            "PrintDiffusionBloomIntensity",
            "PrintDiffusionBloomSize",
            "PrintExposure",
            "PrintExposureCompensation",
            "EnlargerY",
            "EnlargerM",
            "EnlargerC",
            "PrintShadowCompensationFactor",
            "PrintShadowCompensationDensity",
            "PrintShadowCompensationTransition",
            "GlareActive",
            "GlarePercent",
            "GlareRoughness",
            "GlareBlurSigmaPx",
            "InputColorSpace",
            "InputCctfDecoding",
            "InputCompression",
            "Hanatos2025AdaptationWindow",
            "Hanatos2025AdaptationSurface",
            "Exposure",
            "CameraAutoExposure",
            "CameraMeteringMethod",
            "GrainActive",
            "GrainPreset",
            "GrainSublayersActive",
            "GrainAmplitude",
            "GrainBlur",
            "GrainSharpness",
            "GrainChroma",
            "GrainTexture",
            "GrainParticleAreaUm2",
            "GrainSizeMixScale",
            "GrainSizeMixWeight",
            "GrainSizeMixWeightMid",
            "GrainBlurDyeCloudsUm",
            "GrainParticleScale",
            "GrainParticleScaleLayers",
            "GrainDensityMin",
            "GrainUniformity",
            "GrainClumpTemporalMix",
            "GrainClumpMorphPeriodSec",
            "GrainMicroStructure",
            "GrainDebugView",
            "GrainModel",
        ]);
        if advanced {
            names.extend([
                "FilmGrainAmountEv",
                "FilmGrainTexelPitchUm",
                "FilmGrainChromaFraction",
            ]);
        }
        names.extend([
            "FilmDustAmount",
            "GateDustAmount",
            "FilmScratchAmount",
            "GateScratchAmount",
            "GateWeaveAmount",
            "CouplersActive",
            "CouplersGammaUseStock",
        ]);
        if advanced {
            names.extend([
                "CouplersAmount",
                "CouplersInhibitionSameLayer",
                "CouplersInhibitionInterlayer",
                "CouplersDiffusionSizeUm",
                "CouplersGammaSameLayerRgb",
                "CouplersGammaInterlayerRToGb",
                "CouplersGammaInterlayerGToRb",
                "CouplersGammaInterlayerBToRg",
            ]);
            names.push(if positive {
                "CouplersLangmuirReceiverKRgb"
            } else {
                "CouplersLangmuirDonorKRgb"
            });
            names.extend(["CouplersDiffusionTailWeight", "CouplersDiffusionTailUm"]);
        }
        names.extend([
            "ScannerLensBlurSigmaPx",
            "ScannerUnsharpMask",
            "ScannerBlackCorrection",
            "ScannerWhiteCorrection",
            "ScannerBlackLevel",
            "ScannerWhiteLevel",
            "OutputColorSpace",
            "OutputCctfEncoding",
            "ClipOutput",
            "OutputGamutCompression",
            "NegativePush",
            "LinkCameraExposureToPush",
        ]);
        if print {
            names.push("PrintPreflash");
            if advanced {
                names.extend(["PrintPreflashY", "PrintPreflashM", "PrintPreflashC"]);
            }
        }
        names
    }

    #[test]
    fn key_covers_each_read_and_each_vector_component() {
        for (print, positive) in [(false, false), (true, false), (false, true), (true, true)] {
            let read = |advanced, change| {
                let reads = RefCell::new(Vec::new());
                let reader = FrameControls::new(Values {
                    print,
                    positive,
                    advanced,
                    change,
                    scalars: &[],
                    reads: &reads,
                });
                match read_controls(&reader, |_| Ok(positive)) {
                    Ok(_) => {}
                    Err(CaptureError::Host(status)) => {
                        panic!("fixture read failed with status {}", status.code())
                    }
                    Err(CaptureError::Invalid(text)) => panic!("fixture read rejected: {text}"),
                }
                (reader.key.into_inner(), reads.into_inner())
            };
            for advanced in [true, false] {
                let (original, reads) = read(advanced, None);
                assert_eq!(reads, expected_getters(print, positive, advanced));
                assert_eq!(read(advanced, None).0, original);
                if !advanced {
                    continue;
                }
                for name in reads {
                    let id = ParamId::from_bytes(name.as_bytes()).unwrap();
                    let lanes = match id.kind() {
                        Kind::Double2D => 2,
                        Kind::Double3D => 3,
                        Kind::Boolean
                        | Kind::Choice
                        | Kind::Double
                        | Kind::Integer
                        | Kind::StringChoice => 1,
                        Kind::Group | Kind::PushButton => {
                            panic!("unexpected readable control: {name}")
                        }
                    };
                    for lane in 0..lanes {
                        let (key, changed_reads) = read(advanced, Some((id, lane)));
                        assert!(key != original, "{name} lane {lane} did not change the key");
                        if lanes > 1 || id == ParamId::ScanRoute {
                            assert_eq!(
                                changed_reads,
                                expected_getters(print, positive, advanced),
                                "{name} lane {lane}"
                            );
                        }
                    }
                }
            }
        }
    }

    fn admitted_fixture<'a>(
        instance: &'a Instance,
        print: bool,
        advanced: bool,
        change: Option<(ParamId, usize)>,
        scalars: &[(ParamId, f64)],
    ) -> state::FrameInput<'a> {
        let reads = RefCell::new(Vec::new());
        let input = match FrameControls::new(Values {
            print,
            positive: false,
            advanced,
            change,
            scalars,
            reads: &reads,
        })
        .frame_input(instance, |_| Ok(false))
        {
            Ok(input) => input,
            Err(CaptureError::Host(status)) => panic!("fixture status {}", status.code()),
            Err(CaptureError::Invalid(text)) => panic!("fixture rejected: {text}"),
        };
        let offsets = ["PrintPreflashY", "PrintPreflashM", "PrintPreflashC"];
        let mut expected = expected_getters(print, false, advanced);
        if scalars
            .iter()
            .any(|&(id, value)| id == ParamId::FilmProcessing && value == 0.0)
        {
            expected.retain(|name| *name != "LinkCameraExposureToPush");
        }
        if let Some((_, amount)) = scalars.iter().find(|(id, _)| *id == ParamId::PrintPreflash) {
            expected.retain(|name| !offsets.contains(name));
            if print && *amount as f32 > 0.0 {
                expected.extend(offsets);
            }
        }
        assert_eq!(reads.into_inner(), expected);
        input
    }

    fn raster(rendered_long_edge_px: i32) -> RenderFrame {
        RenderFrame::Ordinary(Raster {
            rendered_long_edge_px,
            candidate_full_grid: None,
        })
    }

    #[test]
    fn admitted_reader_keys_preserve_frame_identity() {
        let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let instance = Instance::new();
        let request = |change| admitted_fixture(&instance, false, false, change, &[]);
        let prepare = |input| instance.admit_frame(input, &assets, raster(4832)).unwrap();
        assert_eq!(1.0_f64.next_up() as f32, 1.0);
        for change in [
            (ParamId::ScanRoute, 0),
            (ParamId::PrintGammaFactor, 0),
            (ParamId::FilmGammaFactor, 0),
            (ParamId::ScannerUnsharpMask, 1),
        ] {
            let first = prepare(request(None));
            assert!(Arc::ptr_eq(&first, &prepare(request(None))));
            assert!(
                !Arc::ptr_eq(&first, &prepare(request(Some(change)))),
                "{} component {}",
                change.0.name().to_str().unwrap(),
                change.1,
            );
        }
        let ordinary = prepare(request(None));
        let thumbnail = instance
            .admit_frame(
                request(Some((ParamId::Exposure, 0))),
                &assets,
                RenderFrame::Thumbnail,
            )
            .unwrap();
        assert!(!Arc::ptr_eq(&ordinary, &thumbnail));
        assert!(Arc::ptr_eq(&ordinary, &prepare(request(None))));

        let grain = || admitted_fixture(&instance, false, true, None, &[]);
        let full = prepare(grain());
        assert!(Arc::ptr_eq(&full, &prepare(grain())));
        let other_raster = instance
            .admit_frame(grain(), &assets, raster(7418))
            .unwrap();
        assert!(!Arc::ptr_eq(&full, &other_raster));
    }

    #[test]
    fn admitted_preflash_zero_signs_use_the_reader_key() {
        let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let instance = Instance::new();
        for id in [
            ParamId::PrintPreflash,
            ParamId::PrintPreflashY,
            ParamId::PrintPreflashM,
            ParamId::PrintPreflashC,
        ] {
            let prepare = |zero| {
                let scalars = [(id, zero), (ParamId::PrintPreflash, 0.05)];
                let input = admitted_fixture(&instance, true, false, None, &scalars);
                instance.admit_frame(input, &assets, raster(1920)).unwrap()
            };
            let positive = prepare(0.0);
            assert!(Arc::ptr_eq(&positive, &prepare(1.0e-100)));
            let negative = prepare(-0.0);
            assert!(Arc::ptr_eq(&negative, &prepare(-1.0e-100)));
            assert_eq!(
                Arc::ptr_eq(&positive, &negative),
                id == ParamId::PrintPreflashC
            );
        }
    }

    #[test]
    fn admitted_processing_uses_original_exposure_and_exact_stops() {
        use film_juicer_core::recipe::PreparedRoute;

        let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let instance = Instance::new();
        let fresh = Instance::new();
        for print in [false, true] {
            let admit = |instance: &Instance, exposure, stops, link| {
                let values = [
                    (ParamId::Exposure, exposure),
                    (ParamId::FilmProcessing, stops),
                    (ParamId::LinkProcessingExposure, link),
                ];
                instance
                    .admit_frame(
                        admitted_fixture(instance, print, false, None, &values),
                        &assets,
                        raster(1920),
                    )
                    .unwrap()
            };
            let mut last = admit(&instance, 2.0000001, 2.0, 1.0);
            assert_eq!(2.0_f64 as f32, 2.0000001_f64 as f32);
            for exposure in [2.0_f64, 2.0000001, 2.0] {
                let current = admit(&instance, exposure, 2.0, 1.0);
                let reference = admit(&fresh, exposure, 2.0, 1.0);
                let effective = (exposure - 2.0) as f32;
                assert!(!Arc::ptr_eq(&last, &current));
                assert!(Arc::ptr_eq(&current, &admit(&instance, exposure, 2.0, 1.0)));
                assert_eq!(current.input().manual_exposure_ev(), effective);
                assert_eq!(current.hash(), reference.hash());
                if let (PreparedRoute::Print(print), PreparedRoute::Print(reference)) =
                    (current.route(), reference.route())
                {
                    assert_eq!(print.exposure().params().camera_exposure_ev, effective);
                    assert_eq!(print.exposure().hash(), reference.exposure().hash());
                }
                last = current;
            }
            let other_tables = admit(&instance, 1.0, 1.0, 1.0);
            assert_eq!(other_tables.input().manual_exposure_ev(), 0.0);
            assert_ne!(other_tables.development().hash(), last.development().hash());
            let unlinked = admit(&instance, 1.0, 1.0, 0.0);
            assert_eq!(unlinked.input().manual_exposure_ev(), 1.0);
            assert_eq!(
                unlinked.development().hash(),
                other_tables.development().hash()
            );
            let normal = admit(&instance, 1.0, 0.0, 0.0);
            assert!(Arc::ptr_eq(&normal, &admit(&instance, 1.0, -0.0, 1.0)));
            assert!(!Arc::ptr_eq(&normal, &admit(&instance, 1.0, 1.0e-100, 0.0)));
        }
    }

    #[test]
    fn late_processing_reading_cannot_reuse_a_newer_picture() {
        let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let instance = Instance::new();
        let at = |exposure| {
            admitted_fixture(
                &instance,
                true,
                false,
                None,
                &[
                    (ParamId::Exposure, exposure),
                    (ParamId::FilmProcessing, 2.0),
                    (ParamId::LinkProcessingExposure, 1.0),
                ],
            )
        };
        let older = at(2.0);
        let new = instance
            .admit_frame(at(2.0000001), &assets, raster(1920))
            .unwrap();
        let old = instance.admit_frame(older, &assets, raster(1920)).unwrap();
        let settled = instance
            .admit_frame(at(2.0000001), &assets, raster(1920))
            .unwrap();
        assert_eq!(old.input().manual_exposure_ev(), 0.0);
        assert_ne!(
            old.input().manual_exposure_ev(),
            new.input().manual_exposure_ev()
        );
        assert!(!Arc::ptr_eq(&old, &settled));
        assert_eq!(new.hash(), settled.hash());
    }

    #[cfg(feature = "publication-test-support")]
    #[test]
    fn admitted_reader_keys_are_rechecked_after_waiting() {
        use film_juicer_core::recipe::PreparedRoute;
        use std::{sync::mpsc, thread, time::Duration};

        const RENDEZVOUS: Duration = Duration::from_secs(10);
        let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        for (changed, processing) in [(false, false), (true, false), (false, true), (true, true)] {
            let instance = Instance::new();
            let change = (changed && !processing).then_some((ParamId::ScanRoute, 0));
            let first = [
                (ParamId::Exposure, 2.0),
                (ParamId::FilmProcessing, 2.0),
                (ParamId::LinkProcessingExposure, 1.0),
                (ParamId::PrintExposureCompensation, 1.0),
            ];
            let mut second = first;
            if changed && processing {
                second[0].1 = 2.0000001;
            }
            let first = if processing { first.as_slice() } else { &[] };
            let second_values = if processing { second.as_slice() } else { &[] };
            let a = admitted_fixture(&instance, processing, false, None, first);
            let waiting = admitted_fixture(&instance, processing, false, change, second_values);
            let (entered_tx, entered_rx) = mpsc::channel();
            let (resume_tx, resume_rx) = mpsc::channel();
            let (waiting_tx, waiting_rx) = mpsc::sync_channel(1);
            thread::scope(|scope| {
                let instance = &instance;
                let assets = &assets;
                let builder = scope.spawn(move || {
                    state::test_support::pause_next_preparation(entered_tx, resume_rx);
                    instance.admit_frame(a, assets, raster(1920)).unwrap()
                });
                entered_rx.recv_timeout(RENDEZVOUS).unwrap();
                let waiter = scope.spawn(move || {
                    state::test_support::observe_next_rebuild_wait(waiting_tx);
                    instance.admit_frame(waiting, assets, raster(1920)).unwrap()
                });
                let reached_gate = waiting_rx.recv_timeout(RENDEZVOUS);
                resume_tx.send(()).unwrap();
                reached_gate.expect("the second request reached the held rebuild gate");
                let first = builder.join().unwrap();
                let second = waiter.join().unwrap();
                assert_eq!(Arc::ptr_eq(&first, &second), !changed);
                let settled = admitted_fixture(instance, processing, false, change, second_values);
                assert!(Arc::ptr_eq(
                    &second,
                    &instance.admit_frame(settled, assets, raster(1920)).unwrap()
                ));
                if processing {
                    let fresh = Instance::new();
                    let reference = fresh
                        .admit_frame(
                            admitted_fixture(&fresh, true, false, None, second_values),
                            assets,
                            raster(1920),
                        )
                        .unwrap();
                    let expected_ev = (second_values[0].1 - 2.0) as f32;
                    assert_eq!(
                        second.input().manual_exposure_ev().to_bits(),
                        expected_ev.to_bits()
                    );
                    let (PreparedRoute::Print(print), PreparedRoute::Print(reference)) =
                        (second.route(), reference.route())
                    else {
                        panic!("the processing requests must prepare Print");
                    };
                    assert!(print.exposure().params().compensate);
                    assert_eq!(
                        print.exposure().params().camera_exposure_ev.to_bits(),
                        expected_ev.to_bits()
                    );
                    assert_eq!(
                        print.balance().compensated_raw_rgb().map(f32::to_bits),
                        reference.balance().compensated_raw_rgb().map(f32::to_bits)
                    );
                    assert_eq!(
                        print.balance().normalizer().to_bits(),
                        reference.balance().normalizer().to_bits()
                    );
                }
            });
        }
    }
}
