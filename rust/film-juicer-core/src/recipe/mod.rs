//! Complete host photographic preparation. Construction is private until every
//! route, payload, reference, balance and identity has succeeded.

use std::fmt;
use std::ops::RangeInclusive;
use std::sync::Arc;
use std::{collections::TryReserveError, error::Error as StdError};

use crate::assets::{AssetError, Assets, InputHull, SpectraLut};
use crate::capture::{Params, PreflashControls};
use crate::data_io::calibration;
use crate::film::{self, density, dir, grain, input, reference};
use crate::profile::{FilmProfile, Polarity, PrintProfile, PrintDensityCurves};
use crate::route::ScanRoute;
use crate::{color, effects, gamut, hash, optics, print, reconstruction, scanner, spectral};

mod film_stage;
mod foundation;
mod print_stage;
mod scanner_stage;

#[cfg(test)]
use crate::capture::HalationControls;
#[cfg(test)]
use print_stage::print_glare_hash;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ControlError {
    GrainV2,
    DirectScanner,
    PrintGamma,
    PrintStage,
    PrintInput,
    ReferenceIlluminant,
    InputColorSpace,
    ReconstructionMethod,
    Meter,
    OutputColorSpace,
    ExposureTables,
    FilmReferenceIlluminant,
    PrintIlluminant,
    ScannerPayload(ScanRoute),
    Identity(ScanRoute),
}
impl fmt::Display for ControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::GrainV2 => {
                "Grain v2 requires a supported capture stock, a matching scan route (Negative Direct or Negative Print for negative stocks, Positive Direct or Positive Print for positive stocks), a supported camera film format and valid grain controls"
            }
            Self::DirectScanner => "Film-Juicer could not prepare the Direct scan output settings.",
            Self::PrintGamma => {
                "InvalidAuthoredControl component=print_development field=print_gamma_factor"
            }
            Self::PrintStage => "The selected print profile does not match the scan route.",
            Self::PrintInput => {
                "The Print render has an invalid exposure, filter, glare, or scanner value."
            }
            Self::ReferenceIlluminant => {
                "The selected reference illuminant is unavailable."
            }
            Self::InputColorSpace => "Film-Juicer cannot use the selected input color space.",
            Self::ReconstructionMethod => {
                "Film-Juicer cannot use the selected spectral upsampling method."
            }
            Self::Meter => "Film-Juicer cannot use the selected auto exposure method.",
            Self::OutputColorSpace => {
                "ResourceDescriptorMismatch component=output_gamut_recipe field=output_color_space"
            }
            Self::ExposureTables => {
                "MalformedRequiredResource component=focused_film_payload field=exposure_tables"
            }
            Self::FilmReferenceIlluminant => {
                "The film reference illuminant is unavailable."
            }
            Self::PrintIlluminant => "The print illuminant is unavailable.",
            Self::ScannerPayload(route) | Self::Identity(route) => {
                if route.is_print() { "Film-Juicer could not assemble render data for the Print route." }
                else { "Film-Juicer could not assemble render data for the Direct route." }
            },
        })
    }
}

impl StdError for ControlError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrainV2FootprintKind {
    Rendered,
    Sample,
}

#[derive(Debug)]
pub enum CalibrationError {
    Resource(Arc<calibration::Error>),
    Entry(calibration::Error),
}

impl CalibrationError {
    fn cause(&self) -> &calibration::Error {
        match self {
            Self::Resource(error) => error,
            Self::Entry(error) => error,
        }
    }
}

impl fmt::Display for CalibrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self.cause().kind() {
            calibration::ErrorKind::Read(_) | calibration::ErrorKind::MissingFile => {
                "Film-Juicer could not read the neutral print calibration file."
            }
            calibration::ErrorKind::Malformed(calibration::Field::Root) => {
                "The neutral print calibration file must contain an object of print profiles."
            }
            calibration::ErrorKind::Malformed(calibration::Field::PrintProfile) => {
                "The neutral print calibration has an invalid print profile entry."
            }
            calibration::ErrorKind::Malformed(calibration::Field::PrintIlluminant) => {
                "The neutral print calibration has an invalid print illuminant entry."
            }
            calibration::ErrorKind::Malformed(calibration::Field::CmyCc) => {
                "The neutral print calibration requires three CMY filter values for the selected profiles and illuminant."
            }
        })
    }
}

impl StdError for CalibrationError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        Some(self.cause())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LensOperation {
    PrintEnlarger,
    FilmSensitivity,
    FilmViewing,
    PrintViewing,
}

#[derive(Debug)]
pub enum PrepareError {
    Asset(AssetError),
    Development(film::Error),
    Control(ControlError),
    GrainV2Geometry,
    GrainV2Footprint {
        kind: GrainV2FootprintKind,
        long_edge_mm: f32,
        texel_pitch_um: f32,
        width_texels: f32,
        supported_texels: RangeInclusive<f32>,
    },
    Input(input::Error),
    Optics(optics::Error),
    HighlightBoost(optics::highlight_boost::Error),
    Minimum(density::Error),
    Grain(grain::Error),
    Effects(effects::Error),
    Dir {
        error: dir::Error,
        route: ScanRoute,
        stock: String,
    },
    Bounds(density::Error),
    ReferenceWhite(reconstruction::Error),
    Tc {
        method: input::Method,
        error: reconstruction::TcError,
    },
    Reference(reference::Error),
    PrintDevelopment(crate::profile::PrintDensityError),
    PrintComposition(print::CompositionError),
    LensIlluminant {
        operation: LensOperation,
        error: crate::illuminant::LensSampleError,
    },
    PrintIlluminant(print::Error),
    PrintBalance(print::BalanceError),
    PrintPreflash(print::PreflashError),
    Calibration(CalibrationError),
    OutputTransform(gamut::TransformError),
    ScannerNormalization {
        route: ScanRoute,
        profile_key: String,
        error: scanner::NormalizationError,
    },
    ScannerColor(scanner::ColorError),
    ScannerCorrection(scanner::CorrectionError),
    ScannerPostEffects(scanner::PostEffectsError),
    ContentsAllocation(TryReserveError),
}
impl PrepareError {
    /// Some film-input leaves contain their unwind before returning to the
    /// complete-state owner. That remains a panic, not an ordinary rejection.
    pub fn is_panic(&self) -> bool {
        matches!(self, Self::Input(input::Error::Panic(_)))
    }
}
impl From<AssetError> for PrepareError {
    fn from(error: AssetError) -> Self {
        Self::Asset(error)
    }
}
impl From<ControlError> for PrepareError {
    fn from(error: ControlError) -> Self {
        Self::Control(error)
    }
}
impl fmt::Display for PrepareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Asset(error) => error.fmt(f),
            Self::Development(error) => error.fmt(f),
            Self::Control(error) => error.fmt(f),
            Self::GrainV2Geometry => f.write_str("Grain v2 requires rendered frame geometry"),
            Self::GrainV2Footprint {
                kind,
                long_edge_mm,
                texel_pitch_um,
                width_texels,
                supported_texels,
            } => {
                let kind = match kind {
                    GrainV2FootprintKind::Rendered => "rendered",
                    GrainV2FootprintKind::Sample => "sample",
                };
                write!(
                    f,
                    "Grain v2 unsupported {kind} footprint (film_long_edge_mm={long_edge_mm}, grain_size_um={texel_pitch_um}, footprint_texels={}, supported_texels={}..={})",
                    f64::from(*width_texels),
                    f64::from(*supported_texels.start()),
                    f64::from(*supported_texels.end()),
                )
            }
            Self::Input(error) => error.fmt(f),
            Self::Optics(error) => error.fmt(f),
            Self::HighlightBoost(error) => error.fmt(f),
            Self::Minimum(_) => {
                f.write_str("Film-Juicer could not determine the minimum density for legacy grain.")
            }
            Self::Grain(_) => {
                f.write_str("Film-Juicer could not prepare legacy grain from the selected profile.")
            }
            Self::Effects(_) => f.write_str(
                "Film-Juicer could not prepare the physical settings for dust and scratches.",
            ),
            Self::Dir {
                error,
                route,
                stock,
            } => dir_diagnostic(error, *route, stock, f),
            Self::Bounds(
                error @ (density::Error::FilmNormalization
                | density::Error::FilmProjectionSpan
                | density::Error::FilmSpectralRange),
            ) => error.fmt(f),
            Self::Bounds(_) => {
                f.write_str("Film-Juicer could not determine the usable film density range.")
            }
            Self::ReferenceWhite(error) => error.fmt(f),
            Self::Tc { method, error } => {
                let name = match method {
                    input::Method::Hanatos2025 => "hanatos2025",
                    input::Method::Mallett2019 => "mallett2019",
                    input::Method::Arctic2026Beta04 => "arctic2026beta04",
                    input::Method::Athanor2027 => "athanor2027",
                };
                write!(f, "{error} method={name}")
            }
            Self::Reference(error) => error.fmt(f),
            Self::PrintDevelopment(_) => {
                f.write_str("Film-Juicer could not build the print development table.")
            }
            Self::PrintComposition(error) => error.fmt(f),
            Self::LensIlluminant { operation, error } => {
                let operation = match operation {
                    LensOperation::PrintEnlarger => "print enlarger illuminant",
                    LensOperation::FilmSensitivity => "film sensitivity illuminant",
                    LensOperation::FilmViewing => "film viewing illuminant",
                    LensOperation::PrintViewing => "print viewing illuminant",
                };
                write!(f, "Film-Juicer could not prepare the {operation}. {error}.")
            }
            Self::PrintIlluminant(_) => {
                f.write_str("Film-Juicer could not prepare the filtered print illuminant.")
            }
            Self::PrintBalance(print::BalanceError::Invalid) => {
                f.write_str("Film-Juicer could not compute the neutral print balance.")
            }
            Self::PrintBalance(_) => f.write_str(
                "Film-Juicer could not compute the raw print exposure for neutral balance.",
            ),
            Self::PrintPreflash(_) => {
                f.write_str("Film-Juicer could not compute the raw print preflash exposure.")
            }
            Self::Calibration(error) => error.fmt(f),
            Self::OutputTransform(error) => error.fmt(f),
            Self::ScannerNormalization {
                route,
                profile_key,
                error,
            } => write!(
                f,
                "Film-Juicer could not normalize the scanner viewing spectrum for {route:?} with profile {profile_key:?}. The {error}.",
            ),
            Self::ScannerColor(error) => error.fmt(f),
            Self::ScannerCorrection(error) => error.fmt(f),
            Self::ScannerPostEffects(error) => error.fmt(f),
            Self::ContentsAllocation(_) => {
                f.write_str("Complete render-state backing allocation failed")
            }
        }
    }
}
impl StdError for PrepareError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Asset(error) => Some(error),
            Self::Development(error) => Some(error),
            Self::Control(error) => Some(error),
            Self::Input(error) => Some(error),
            Self::Optics(error) => Some(error),
            Self::HighlightBoost(error) => Some(error),
            Self::Minimum(error) | Self::Bounds(error) => Some(error),
            Self::Grain(error) => Some(error),
            Self::Effects(error) => Some(error),
            Self::ReferenceWhite(error) => Some(error),
            Self::Tc { error, .. } => Some(error),
            Self::Reference(error) => Some(error),
            Self::PrintDevelopment(error) => Some(error),
            Self::PrintComposition(error) => Some(error),
            Self::LensIlluminant { error, .. } => Some(error),
            Self::PrintIlluminant(error) => Some(error),
            Self::PrintBalance(error) => Some(error),
            Self::PrintPreflash(error) => Some(error),
            Self::Calibration(error) => Some(error),
            Self::OutputTransform(error) => Some(error),
            Self::ScannerNormalization { error, .. } => Some(error),
            Self::ScannerColor(error) => Some(error),
            Self::ScannerCorrection(error) => Some(error),
            Self::ScannerPostEffects(error) => Some(error),
            Self::ContentsAllocation(error) => Some(error),
            Self::Dir { error, .. } => Some(error),
            Self::GrainV2Geometry | Self::GrainV2Footprint { .. } => None,
        }
    }
}

fn dir_diagnostic(
    error: &dir::Error,
    route: ScanRoute,
    stock: &str,
    f: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    use dir::Error;
    let (field, requirement, channel, sample) = match *error {
        Error::Matrix => ("matrix", "finite", None, None),
        Error::LogExposure { sample } => {
            ("log_exposure", "strictly_increasing", None, Some(sample))
        }
        Error::DensityMaximum => ("density_max", "finite_positive", None, None),
        Error::ReceiverK { channel } => (
            "receiver_k",
            "finite_positive_when_coupled",
            Some(channel),
            None,
        ),
        Error::DonorK { channel } => ("donor_k", "finite_positive", Some(channel), None),
        Error::DonorLangmuir { channel, sample } => (
            "donor_langmuir",
            "finite_defined",
            Some(channel),
            Some(sample),
        ),
        Error::ReceiverLangmuir { channel, sample } => (
            "receiver_langmuir",
            "finite_defined",
            Some(channel),
            Some(sample),
        ),
        Error::CompensatedAxis { channel, sample } => (
            "compensated_axis",
            "finite_float_representable",
            Some(channel),
            Some(sample),
        ),
        Error::Size | Error::Allocation => return write!(f, "{error}"),
        Error::ZeroIdentity => {
            return f.write_str(
                "Film-Juicer could not establish the identity of the DIR coupler data.",
            );
        }
    };
    write!(
        f,
        "component=dir route={} profile={stock} field={field}",
        route_key(route)
    )?;
    if let Some(channel) = channel {
        write!(f, " channel={channel}")?;
    }
    if let Some(sample) = sample {
        write!(f, " sample={sample}")?;
    }
    write!(f, " requirement={requirement}")
}

pub struct RenderState {
    contents: Vec<Contents>,
}

struct Contents {
    film_key: String,
    development: film::Development,
    input: input::Recipe,
    optics: optics::Recipe,
    minimum: density::Minimum,
    grain: grain::Recipe,
    grain_v2: Option<grain::grain_v2::Recipe>,
    effects: effects::Recipe,
    dir: dir::Recipe,
    #[cfg(test)]
    grain_v2_bounds: Option<density::Bounds>,
    exposure_tables: spectral::Tables,
    reconstruction: FilmReconstruction,
    input_hull: Option<Arc<InputHull>>,
    reference: reference::Reference,
    scanner: ScannerOutput,
    route: PreparedRoute,
    profile_route_hash: u64,
    hash: u64,
    scanner_hash: u64,
}

#[expect(
    clippy::large_enum_variant,
    reason = "The complete state has one fallibly reserved backing; inline route storage avoids another substantial allocation and preserves one completion owner."
)]
pub enum PreparedRoute {
    Direct(DirectState),
    Print(PrintState),
}
pub struct DirectState {
    correction: scanner::Correction,
}
pub struct PrintState {
    key: String,
    profile: Arc<PrintProfile>,
    gamma: f64,
    curves: PrintDensityCurves,
    calibration: Calibration,
    neutral_cmy_cc: [f32; 3],
    filters: print::Filters,
    exposure: print::Exposure,
    illuminant_key: &'static str,
    illuminant_hash: u64,
    source_illuminant: [f32; 81],
    main_illuminant: print::Illuminant,
    preflash: Option<Preflash>,
    balance: print::Balance,
    resource_descriptors: print::ResourceDescriptors,
    correction: scanner::Correction,
    enlarger_exposure_abs_bound: Option<f64>,
    glare_hash: u64,
    hash: u64,
}
pub struct Preflash {
    illuminant: print::Illuminant,
    raw: print::PreflashRaw,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Calibration {
    MissingFile,
    MissingEntry,
    Calibrated([f32; 3]),
}

pub struct ScannerOutput {
    params: ScannerParams,
    tables: spectral::Tables,
    color: scanner::Color,
    post_effects: scanner::PostEffects,
    gamut: OutputGamut,
    hash: u64,
}
#[derive(Clone, Copy)]
pub struct ScannerParams {
    pub output_space: color::OutputSpace,
    pub encode_cctf: bool,
    pub black_correction: bool,
    pub white_correction: bool,
    pub black_level: f32,
    pub white_level: f32,
    pub glare_active: bool,
    pub glare_percent: f32,
    pub glare_roughness: f32,
    pub glare_blur_sigma_px: f32,
    pub lens_blur_sigma_px: f32,
    pub unsharp_sigma_px: f32,
    pub unsharp_amount: f32,
}
pub struct OutputGamut {
    enabled: bool,
    transform: gamut::OutputTransform,
    boundary: Option<Arc<crate::assets::OutputBoundary>>,
    hash: u64,
}

pub struct FilmReconstruction {
    storage: ReconstructionStorage,
}
enum ReconstructionStorage {
    Tc {
        source: Arc<SpectraLut>,
        lut: triomphe::Arc<reconstruction::FilmTcLut>,
    },
    Mallett {
        basis: Arc<[[f32; 3]; 81]>,
    },
}

impl RenderState {
    pub fn film_key(&self) -> &str {
        &self.contents[0].film_key
    }
    pub fn film_profile(&self) -> &FilmProfile {
        self.contents[0].development.profile()
    }
    pub fn development(&self) -> &film::Development {
        &self.contents[0].development
    }
    pub fn input(&self) -> &input::Recipe {
        &self.contents[0].input
    }
    pub fn optics(&self) -> &optics::Recipe {
        &self.contents[0].optics
    }
    pub fn minimum(&self) -> &density::Minimum {
        &self.contents[0].minimum
    }
    pub fn legacy_grain(&self) -> &grain::Recipe {
        &self.contents[0].grain
    }
    pub fn grain_v2(&self) -> Option<&grain::grain_v2::Recipe> {
        self.contents[0].grain_v2.as_ref()
    }
    pub fn effects(&self) -> &effects::Recipe {
        &self.contents[0].effects
    }
    pub fn dir(&self) -> &dir::Recipe {
        &self.contents[0].dir
    }
    #[cfg(test)]
    pub(crate) fn grain_v2_bounds(&self) -> Option<&density::Bounds> {
        self.contents[0].grain_v2_bounds.as_ref()
    }
    /// Spectral exposure tables borrowed from the prepared render state.
    ///
    /// A caller can read the white coefficients while the state remains in scope.
    ///
    /// ```
    /// use film_juicer_core::recipe::RenderState;
    ///
    /// fn first_coefficient(state: RenderState) -> f32 {
    ///     let white = state.exposure_tables().white_xyz();
    ///     white[0]
    /// }
    /// ```
    ///
    /// ```compile_fail,E0505
    /// use film_juicer_core::recipe::RenderState;
    ///
    /// fn first_coefficient(state: RenderState) -> f32 {
    ///     let white = state.exposure_tables().white_xyz();
    ///     drop(state);
    ///     white[0]
    /// }
    /// ```
    pub fn exposure_tables(&self) -> &spectral::Tables {
        &self.contents[0].exposure_tables
    }
    pub fn reconstruction(&self) -> &FilmReconstruction {
        &self.contents[0].reconstruction
    }
    pub fn input_hull(&self) -> Option<&InputHull> {
        self.contents[0].input_hull.as_deref()
    }
    pub fn reference(&self) -> &reference::Reference {
        &self.contents[0].reference
    }
    pub fn scanner(&self) -> &ScannerOutput {
        &self.contents[0].scanner
    }
    pub fn route(&self) -> &PreparedRoute {
        &self.contents[0].route
    }
    pub fn profile_route_hash(&self) -> u64 {
        self.contents[0].profile_route_hash
    }
    pub fn hash(&self) -> u64 {
        self.contents[0].hash
    }
    pub fn upload_core_hash(&self) -> u64 {
        self.contents[0].hash
    }
    pub fn scanner_hash(&self) -> u64 {
        self.contents[0].scanner_hash
    }
}
impl DirectState {
    pub fn correction(&self) -> &scanner::Correction {
        &self.correction
    }
}
impl PrintState {
    pub fn glare_hash(&self) -> u64 {
        self.glare_hash
    }
    pub fn key(&self) -> &str {
        &self.key
    }
    pub fn profile(&self) -> &PrintProfile {
        &self.profile
    }
    pub fn gamma(&self) -> f64 {
        self.gamma
    }
    pub fn curves(&self) -> &PrintDensityCurves {
        &self.curves
    }
    pub fn calibration(&self) -> Calibration {
        self.calibration
    }
    pub fn neutral_cmy_cc(&self) -> &[f32; 3] {
        &self.neutral_cmy_cc
    }
    pub fn filters(&self) -> &print::Filters {
        &self.filters
    }
    pub fn exposure(&self) -> &print::Exposure {
        &self.exposure
    }
    pub fn illuminant_key(&self) -> &str {
        self.illuminant_key
    }
    pub fn illuminant_hash(&self) -> u64 {
        self.illuminant_hash
    }
    pub fn source_illuminant(&self) -> &[f32; 81] {
        &self.source_illuminant
    }
    pub fn main_illuminant(&self) -> &print::Illuminant {
        &self.main_illuminant
    }
    pub fn preflash(&self) -> Option<&Preflash> {
        self.preflash.as_ref()
    }
    pub fn balance(&self) -> &print::Balance {
        &self.balance
    }
    pub fn resource_descriptors(&self) -> &print::ResourceDescriptors {
        &self.resource_descriptors
    }
    /// Bounds each linear exposure component when using Portra's spectral exception.
    pub fn enlarger_exposure_abs_bound(&self) -> Option<f64> {
        self.enlarger_exposure_abs_bound
    }
    pub fn correction(&self) -> &scanner::Correction {
        &self.correction
    }
    pub fn hash(&self) -> u64 {
        self.hash
    }
}
impl Preflash {
    pub(crate) fn prepare_raw(
        film_base_density: &[f32; 81],
        illuminant: &[f32; 81],
        print_sensitivity: &[[f32; 3]; 81],
    ) -> Result<print::PreflashRaw, PrepareError> {
        print::PreflashRaw::new(film_base_density, illuminant, print_sensitivity)
            .map_err(PrepareError::PrintPreflash)
    }

    pub fn illuminant(&self) -> &print::Illuminant {
        &self.illuminant
    }
    pub fn raw(&self) -> &print::PreflashRaw {
        &self.raw
    }
}
impl ScannerOutput {
    pub fn params(&self) -> &ScannerParams {
        &self.params
    }
    pub fn tables(&self) -> &spectral::Tables {
        &self.tables
    }
    pub fn color(&self) -> &scanner::Color {
        &self.color
    }
    pub fn post_effects(&self) -> &scanner::PostEffects {
        &self.post_effects
    }
    pub fn gamut(&self) -> &OutputGamut {
        &self.gamut
    }
    pub fn hash(&self) -> u64 {
        self.hash
    }
}
impl OutputGamut {
    /// Threshold, limit and power shared by lightness and chroma compression.
    pub const KNEE: [f32; 3] = [0.95, 1.0, 1.6];

    pub fn enabled(&self) -> bool {
        self.enabled
    }
    pub fn transform(&self) -> &gamut::OutputTransform {
        &self.transform
    }
    pub fn boundary(&self) -> Option<&gamut::OutputBoundary> {
        self.boundary.as_ref().map(|entry| entry.boundary())
    }
    pub fn hash(&self) -> u64 {
        self.hash
    }
}
impl FilmReconstruction {
    pub fn tc_lut(&self) -> Option<&reconstruction::FilmTcLut> {
        match &self.storage {
            ReconstructionStorage::Tc { lut, .. } => Some(lut),
            ReconstructionStorage::Mallett { .. } => None,
        }
    }
    #[cfg(test)]
    pub(crate) fn source_lut(&self) -> Option<&SpectraLut> {
        match &self.storage {
            ReconstructionStorage::Tc { source, .. } => Some(source),
            ReconstructionStorage::Mallett { .. } => None,
        }
    }
    pub fn mallett_basis(&self) -> Option<&[[f32; 3]; 81]> {
        match &self.storage {
            ReconstructionStorage::Mallett { basis, .. } => Some(basis),
            ReconstructionStorage::Tc { .. } => None,
        }
    }
}

fn route_key(route: ScanRoute) -> &'static str {
    match route {
        ScanRoute::NegativeDirect => "NegativeDirectScan",
        ScanRoute::NegativePrint => "NegativePrintScan",
        ScanRoute::PositiveDirect => "PositiveDirectScan",
        ScanRoute::PositivePrint => "PositivePrintScan",
    }
}

fn route_tag(route: ScanRoute) -> u8 {
    match route {
        ScanRoute::NegativeDirect => 0,
        ScanRoute::NegativePrint => 1,
        ScanRoute::PositiveDirect => 2,
        ScanRoute::PositivePrint => 3,
    }
}
fn polarity_tag(polarity: Polarity) -> u8 {
    match polarity {
        Polarity::Negative => 0,
        Polarity::Positive => 1,
    }
}
fn update_floats(identity: &mut u64, values: &[f32]) {
    for value in values {
        hash::update_bytes(identity, &value.to_bits().to_le_bytes());
    }
}

fn profile_route_hash(params: &Params, film: &FilmProfile, print: Option<&PrintProfile>) -> u64 {
    let mut identity = hash::FNV_OFFSET;
    hash::update_bytes(&mut identity, params.film_profile_key.as_bytes());
    hash::update_bytes(&mut identity, &film.asset_token().to_le_bytes());
    hash::update_bytes(
        &mut identity,
        &[
            route_tag(params.scan_route),
            polarity_tag(film.info().polarity()),
        ],
    );
    if let Some(print) = print {
        hash::update_bytes(&mut identity, params.print_profile_key.as_bytes());
        hash::update_bytes(&mut identity, &print.asset_token().to_le_bytes());
    }
    identity
}
/// Complete one direct or print host state without frame-dependent grain.
pub fn prepare(assets: &Assets, params: &Params) -> Result<RenderState, PrepareError> {
    prepare_state(
        assets,
        params,
        params.preflash,
        None,
        None,
        film::Processing::default(),
    )
}

/// A normal render with its Grain v2 sampling geometry, or a host thumbnail.
#[derive(Clone, Copy)]
pub enum RenderFrame {
    /// The raster supplies sampling geometry when Grain v2 is active.
    Ordinary(grain::grain_v2::Raster),
    Thumbnail,
}
pub fn prepare_for_frame(
    assets: &Assets,
    params: &Params,
    frame: RenderFrame,
) -> Result<RenderState, PrepareError> {
    prepare_state(
        assets,
        params,
        params.preflash,
        Some(frame),
        None,
        film::Processing::default(),
    )
}

pub(crate) fn prepare_for_frame_with_previous(
    assets: &Assets,
    params: &Params,
    preflash: PreflashControls,
    frame: RenderFrame,
    previous: Option<&RenderState>,
    processing: film::Processing,
) -> Result<RenderState, PrepareError> {
    prepare_state(assets, params, preflash, Some(frame), previous, processing)
}

fn prepare_state(
    assets: &Assets,
    params: &Params,
    preflash: PreflashControls,
    frame: Option<RenderFrame>,
    previous: Option<&RenderState>,
    processing: film::Processing,
) -> Result<RenderState, PrepareError> {
    let profile = assets.film(&params.film_profile_key)?;
    if processing != film::Processing::default()
        && profile.info().stock() != params.film_profile_key
    {
        return Err(PrepareError::Development(film::Error::IncompatibleStock));
    }
    let grain_v2 = film_stage::prepare_grain_v2(assets, params, frame)?;
    let thumbnail = matches!(frame, Some(RenderFrame::Thumbnail));
    let mut legacy = crate::capture::legacy_grain(params.grain, params.grain_v2);
    legacy.active &= !thumbnail;
    let selected_print = if params.scan_route.is_print() {
        Some(assets.print(&params.print_profile_key)?)
    } else {
        None
    };
    let mut acquired = foundation::acquire_foundation(
        assets,
        params,
        profile,
        legacy.active && legacy.sublayers_active,
        processing,
    )?;
    let film = acquired.development.profile();
    let calibration = selected_print
        .as_ref()
        .map(|print| {
            print_stage::acquire_calibration(
                assets,
                film,
                print,
                print_stage::enlarger_illuminant(params.enlarger_illuminant),
            )
        })
        .transpose()?;
    let camera_ev = processing.camera_ev(params.camera_exposure_compensation_ev);
    print_stage::route_prechecks(
        params,
        camera_ev,
        preflash,
        selected_print.as_deref(),
        calibration,
    )?;
    let film_stage = film_stage::prepare(
        &acquired,
        params,
        camera_ev,
        selected_print.is_some(),
        legacy,
        grain_v2.as_ref(),
        thumbnail,
    )?;
    let profile_route_hash = profile_route_hash(params, film, selected_print.as_deref());

    let bounds = scanner_stage::correction_bounds(
        &acquired,
        params,
        &film_stage,
        selected_print.as_deref(),
    )?;
    let (transform, gamut_hash) = scanner_stage::output_policy(params)?;
    let scanner_params =
        scanner_stage::scanner_params(params, transform.space(), bounds.params, thumbnail);
    let print = selected_print
        .zip(calibration)
        .map(|(profile, calibration)| {
            print_stage::prepare(params, camera_ev, preflash, profile, calibration)
        })
        .transpose()?;
    let exposure = film_stage::prepare_exposure(&mut acquired, &film_stage.input, previous)?;
    let illumination = print
        .as_ref()
        .map(|print| print_stage::illuminate(&acquired.illuminants, print))
        .transpose()?;
    let reference =
        film_stage::prepare_reference(&acquired.development, &film_stage.input, &exposure)?;
    let film = acquired.development.profile();
    let print = print
        .zip(illumination)
        .map(|(print, illumination)| {
            let balance =
                print_stage::balance(&acquired.development, &print, &illumination, &reference)?;
            Ok::<_, PrepareError>((print, illumination, balance))
        })
        .transpose()?;
    let scanner = scanner_stage::prepare(
        assets,
        params,
        &acquired,
        print.as_ref().map(|(print, _, _)| print.profile.as_ref()),
        transform,
        gamut_hash,
        scanner_params,
    )?;
    let route = match print {
        Some((print, illumination, balance)) => PreparedRoute::Print(print_stage::finish(
            params,
            &acquired.development,
            print,
            illumination,
            balance,
            &scanner,
            &bounds,
        )?),
        None => PreparedRoute::Direct(scanner_stage::direct(
            &acquired, &reference, &scanner, &bounds,
        )?),
    };
    let viewing = match &route {
        PreparedRoute::Direct(_) => film.info().viewing_illuminant(),
        PreparedRoute::Print(print) => print.profile.info().viewing_illuminant(),
    };
    let (scanner, scanner_hash) = scanner_stage::finish(
        scanner,
        params.scan_route,
        film.info().polarity(),
        viewing,
        &reference,
    );
    let scanner_recipe_hash = scanner.hash;
    let film_stage::FilmStage {
        input,
        optics,
        minimum,
        grain,
        effects,
        dir,
        #[cfg(test)]
        grain_v2_bounds,
        ..
    } = film_stage;
    let film_stage::ExposureStage {
        tables: exposure_tables,
        reconstruction,
    } = exposure;
    let mut hash = match (&route, dir.active()) {
        (PreparedRoute::Direct(_), false) => hash::u64s(&[
            profile_route_hash,
            input.hash(),
            acquired.development.hash(),
            scanner_recipe_hash,
        ]),
        (PreparedRoute::Direct(_), true) => hash::u64s(&[
            profile_route_hash,
            input.hash(),
            acquired.development.hash(),
            dir.hash(),
            scanner_recipe_hash,
        ]),
        (PreparedRoute::Print(print), false) => hash::u64s(&[
            profile_route_hash,
            input.hash(),
            acquired.development.hash(),
            scanner_recipe_hash,
            print.hash(),
        ]),
        (PreparedRoute::Print(print), true) => hash::u64s(&[
            profile_route_hash,
            input.hash(),
            acquired.development.hash(),
            dir.hash(),
            scanner_recipe_hash,
            print.hash(),
        ]),
    };
    for optional in [optics.hash(), grain.hash(), effects.hash()] {
        if optional != 0 {
            hash = hash::u64s(&[hash, optional]);
        }
    }
    if let Some(grain_v2) = &grain_v2 {
        hash = hash::u64s(&[hash, grain_v2.hash()]);
    }
    if hash == 0 || scanner_hash == 0 || scanner_recipe_hash == 0 || scanner.color.hash() == 0 {
        return Err(ControlError::Identity(params.scan_route).into());
    }
    let contents = Contents {
        film_key: params.film_profile_key.clone(),
        development: acquired.development,
        input,
        optics,
        minimum,
        grain,
        grain_v2,
        effects,
        dir,
        #[cfg(test)]
        grain_v2_bounds,
        exposure_tables,
        reconstruction,
        input_hull: acquired.hull,
        reference,
        scanner,
        route,
        profile_route_hash,
        hash,
        scanner_hash,
    };
    let mut backing = Vec::new();
    backing
        .try_reserve_exact(1)
        .map_err(PrepareError::ContentsAllocation)?;
    backing.push(contents);
    Ok(RenderState { contents: backing })
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::path::Path;
    use std::sync::Weak;

    use super::*;

    pub(crate) fn assets() -> Assets {
        Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"))
    }
    pub(crate) fn output_boundary_weak(state: &RenderState) -> Weak<crate::assets::OutputBoundary> {
        Arc::downgrade(state.scanner().gamut.boundary.as_ref().unwrap())
    }
    pub(crate) fn params(route: ScanRoute, method: i32) -> Params {
        let diffusion = optics::DiffusionParams {
            active: false,
            family: 1,
            strength: 0.5,
            spatial_scale: 1.0,
            halo_warmth: 0.0,
            core_intensity: 1.0,
            core_size: 1.0,
            halo_intensity: 1.0,
            halo_size: 1.0,
            bloom_intensity: 1.0,
            bloom_size: 1.0,
        };
        Params {
            print_exposure: 1.0,
            preflash: PreflashControls::default(),
            print_gamma_factor: 1.0,
            print_tones: crate::profile::PrintTones::default(),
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
            dir_couplers: dir::Params {
                active: true,
                amount: 1.0,
                inhibition_same_layer: 1.0,
                inhibition_interlayer: 1.0,
                diffusion_size_um: 20.0,
                diffusion_tail_um: 200.0,
                diffusion_tail_weight: 0.03,
                gamma_use_stock: true,
                gamma_same_layer_rgb: [0.341, 0.324, 0.273],
                gamma_interlayer_r_to_gb: [0.355, 0.305],
                gamma_interlayer_g_to_rb: [0.154, 0.358],
                gamma_interlayer_b_to_rg: [0.171, 0.225],
                langmuir_donor_k_rgb: [1.0; 3],
                langmuir_receiver_k_rgb: [1.0; 3],
            },
            film_profile_key: if matches!(
                route,
                ScanRoute::PositiveDirect | ScanRoute::PositivePrint
            ) {
                "fujifilm_provia_100f"
            } else {
                "kodak_portra_400"
            }
            .into(),
            print_profile_key: "kodak_portra_endura".into(),
            spectral_upsampling_mode: method,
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
            scatter_halation: HalationControls {
                active: false,
                scatter_amount: 1.0,
                scatter_spatial_scale: 1.0,
                halation_amount: 1.0,
                halation_spatial_scale: 1.0,
                ..HalationControls::default()
            },
            highlight_boost: optics::highlight_boost::Controls::default(),
            scanner_black_correction: 0,
            scanner_white_correction: 0,
            output_color_space: 0,
            output_cctf_encoding: 1,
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
            scan_route: route,
            glare_active: true,
            camera_filter_override: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::test_support::{assets, params};

    #[test]
    fn grain_v2_checks_stock_polarity_before_raster_or_thumbnail_admission() {
        use grain::grain_v2::{Controls, Raster, Selection};

        let assets = assets();
        let raster = RenderFrame::Ordinary(Raster {
            rendered_long_edge_px: 3840,
            candidate_full_grid: None,
        });
        for route in [
            ScanRoute::NegativeDirect,
            ScanRoute::NegativePrint,
            ScanRoute::PositiveDirect,
            ScanRoute::PositivePrint,
        ] {
            use crate::route::CapturePolarity;
            let mut controls = params(route, 1);
            controls.grain_v2 = Selection::GrainV2(Controls {
                amount_ev: 0.0,
                texel_pitch_um: 1.0,
                chroma_fraction: 1.0,
            });
            for (key, supported) in [
                (
                    "fujifilm_provia_100f",
                    route.capture_polarity() == CapturePolarity::Positive,
                ),
                (
                    "kodak_ektachrome_100",
                    route.capture_polarity() == CapturePolarity::Positive,
                ),
                (
                    "kodak_kodachrome_64",
                    route.capture_polarity() == CapturePolarity::Positive,
                ),
                (
                    "kodak_portra_400",
                    route.capture_polarity() == CapturePolarity::Negative,
                ),
                (
                    "fujifilm_velvia_100",
                    route.capture_polarity() == CapturePolarity::Positive,
                ),
                (
                    "kodak_portra_160",
                    route.capture_polarity() == CapturePolarity::Negative,
                ),
                (
                    "kodak_portra_800",
                    route.capture_polarity() == CapturePolarity::Negative,
                ),
                (
                    "kodak_portra_800_push1",
                    route.capture_polarity() == CapturePolarity::Negative,
                ),
                (
                    "kodak_portra_800_push2",
                    route.capture_polarity() == CapturePolarity::Negative,
                ),
            ] {
                controls.film_profile_key = key.into();
                for (frame, grain_expected) in [(raster, true), (RenderFrame::Thumbnail, false)] {
                    let state = prepare_for_frame(&assets, &controls, frame);
                    if supported {
                        assert_eq!(
                            state.unwrap().grain_v2().is_some(),
                            grain_expected,
                            "{key} {route:?}"
                        );
                    } else {
                        assert!(
                            matches!(state, Err(PrepareError::Control(ControlError::GrainV2))),
                            "{key} {route:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn processing_grain_bounds_cover_both_routes() {
        let mut digest = hash::FNV_OFFSET;
        let mut count = 0;
        let assets = assets();
        let frame = RenderFrame::Ordinary(grain::grain_v2::Raster {
            rendered_long_edge_px: 1920,
            candidate_full_grid: None,
        });
        for route in [ScanRoute::NegativeDirect, ScanRoute::NegativePrint] {
            for stock in [
                "kodak_portra_800",
                "kodak_vision3_200t",
                "kodak_vision3_50d",
                "kodak_vision3_250d",
                "kodak_vision3_500t",
                "kodak_portra_160",
                "kodak_portra_400",
                "kodak_gold_200",
                "kodak_ultramax_400",
                "kodak_ektar_100",
                "fujifilm_c200",
                "fujifilm_pro_400h",
                "fujifilm_xtra_400",
                "kodak_verita_200d",
                "kodak_ektachrome_100",
                "fujifilm_provia_100f",
                "fujifilm_velvia_100",
            ] {
                let positive = matches!(
                    stock,
                    "kodak_ektachrome_100" | "fujifilm_provia_100f" | "fujifilm_velvia_100"
                );
                let route = if !positive {
                    route
                } else if route == ScanRoute::NegativeDirect {
                    ScanRoute::PositiveDirect
                } else {
                    ScanRoute::PositivePrint
                };
                let mut controls = params(route, 1);
                controls.film_profile_key = stock.into();
                controls.print_profile_key =
                    if stock.starts_with("kodak_vision3_") || stock == "kodak_verita_200d" {
                        "kodak_2383"
                    } else if !positive && stock.starts_with("fujifilm_") {
                        "fujifilm_crystal_archive_typeii"
                    } else {
                        "kodak_portra_endura"
                    }
                    .into();
                controls.grain_v2 =
                    grain::grain_v2::Selection::GrainV2(grain::grain_v2::Controls {
                        amount_ev: 0.0,
                        texel_pitch_um: 1.0,
                        chroma_fraction: 1.0,
                    });
                for stops in [
                    -2., -1.999999, -1.5, -1.000001, -1., -0.999999, -0.500001, -0.5, -0.499999,
                    -0.000001, -0., 0., 0.000001, 0.5, 0.999999, 1., 1.000001, 1.5, 1.999999, 2.,
                ] {
                    let state = prepare_for_frame_with_previous(
                        &assets,
                        &controls,
                        controls.preflash,
                        frame,
                        None,
                        film::Processing::new(stops).unwrap(),
                    )
                    .unwrap();
                    let bounds = state.grain_v2_bounds().unwrap();
                    let film = state.development();
                    for ch in 0..3 {
                        let top = film
                            .authored_curves_cmy()
                            .iter()
                            .map(|r| r[ch])
                            .fold(f32::NEG_INFINITY, f32::max);
                        assert_eq!(top, film.maximum_cmy()[ch]);
                    }
                    assert_ne!(film.normalized_curves_hash(), 0);
                    let warm = prepare_for_frame_with_previous(
                        &assets,
                        &controls,
                        controls.preflash,
                        frame,
                        Some(&state),
                        film::Processing::new(stops).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(warm.development().hash(), film.hash());
                    assert_eq!(
                        warm.development().normalized_curves_hash(),
                        film.normalized_curves_hash()
                    );
                    assert_eq!(
                        bounds.authored_maximum_cmy(),
                        state.development().maximum_cmy()
                    );
                    assert!(
                        bounds
                            .maximum_cmy()
                            .iter()
                            .zip(bounds.minimum_cmy())
                            .all(|(max, min)| min.is_finite() && max.is_finite() && max > min)
                    );

                    hash::update_bytes(&mut digest, &stops.to_le_bytes());
                    for value in bounds
                        .minimum_cmy()
                        .iter()
                        .chain(bounds.maximum_cmy())
                        .chain(bounds.authored_maximum_cmy())
                    {
                        hash::update_bytes(&mut digest, &value.to_le_bytes());
                    }
                    assert!(film.density_curves_layers().is_none());
                    count += 1;
                }
            }
        }
        // Frozen bounds in route, stock and signed-stop order.
        assert_eq!(count, 680);
        assert_eq!(digest, 0x9ef9e4e683997ebd);
    }

    #[test]
    fn portra_high_gain_checks_headroom_with_the_resolved_route() {
        let assets = assets();
        let frame = RenderFrame::Ordinary(grain::grain_v2::Raster {
            rendered_long_edge_px: 64_000,
            candidate_full_grid: None,
        });
        for route in [ScanRoute::NegativeDirect, ScanRoute::NegativePrint] {
            let mut params = params(route, 1);
            params.camera_film_format_long_edge_mm = 8.0;
            params.grain_v2 = grain::grain_v2::Selection::GrainV2(grain::grain_v2::Controls {
                amount_ev: 3.0,
                texel_pitch_um: 0.5,
                chroma_fraction: 0.0,
            });
            let state = prepare_for_frame(&assets, &params, frame).unwrap();
            let cap = state
                .grain_v2_bounds()
                .unwrap()
                .grain_transmission_cap()
                .unwrap();
            assert!(cap.iter().copied().fold(0.0, f64::max) > 1e30);
            if route == ScanRoute::NegativePrint {
                params.print_exposure = f64::from(f32::MAX);
                assert!(matches!(
                    prepare_for_frame(&assets, &params, frame),
                    Err(PrepareError::Bounds(density::Error::FilmSpectralRange))
                ));
            }
        }
    }

    #[test]
    fn ultramax_400_high_gain_keeps_the_standard_density_guards() {
        let assets = assets();
        for route in [ScanRoute::NegativeDirect, ScanRoute::NegativePrint] {
            let mut params = params(route, 1);
            params.film_profile_key = "kodak_ultramax_400".into();
            params.camera_film_format_long_edge_mm = 8.0;
            let controls = |amount_ev, chroma_fraction| {
                grain::grain_v2::Selection::GrainV2(grain::grain_v2::Controls {
                    amount_ev,
                    texel_pitch_um: 0.5,
                    chroma_fraction,
                })
            };
            let frame = |rendered_long_edge_px| {
                RenderFrame::Ordinary(grain::grain_v2::Raster {
                    rendered_long_edge_px,
                    candidate_full_grid: None,
                })
            };
            params.grain_v2 = controls(3.0, 0.0);
            assert!(matches!(
                prepare_for_frame(&assets, &params, frame(64_000)),
                Err(PrepareError::Bounds(density::Error::FilmSpectralRange))
            ));
            params.grain_v2 = controls(3.0, 1.0);
            assert!(matches!(
                prepare_for_frame(&assets, &params, frame(15_238)),
                Err(PrepareError::Bounds(density::Error::FilmProjectionSpan))
            ));
            params.grain_v2 = controls(3.0, 0.35);
            assert!(prepare_for_frame(&assets, &params, frame(1_920)).is_ok());
            params.grain_v2 = controls(2.5, 0.35);
            assert!(prepare_for_frame(&assets, &params, frame(4_832)).is_ok());
        }
    }

    #[test]
    fn vision3_narrow_footprints_keep_the_standard_density_guards() {
        use density::Error::{FilmProjectionSpan, FilmSpectralRange};

        let assets = assets();
        for route in [ScanRoute::NegativeDirect, ScanRoute::NegativePrint] {
            for (key, width, colour, rejected, passing_ev) in [
                ("kodak_vision3_250d", 64_000, 0.0, FilmSpectralRange, 2.5),
                ("kodak_vision3_250d", 16_000, 0.35, FilmSpectralRange, 2.5),
                ("kodak_vision3_500t", 64_000, 0.0, FilmSpectralRange, 2.0),
                ("kodak_vision3_500t", 16_000, 1.0, FilmProjectionSpan, 2.0),
                ("kodak_vision3_500t", 4_832, 0.35, FilmSpectralRange, 2.5),
            ] {
                let mut params = params(route, 1);
                params.film_profile_key = key.into();
                params.camera_film_format_long_edge_mm = 8.0;
                let controls = |amount_ev| {
                    grain::grain_v2::Selection::GrainV2(grain::grain_v2::Controls {
                        amount_ev,
                        texel_pitch_um: 0.5,
                        chroma_fraction: colour,
                    })
                };
                let frame = RenderFrame::Ordinary(grain::grain_v2::Raster {
                    rendered_long_edge_px: width,
                    candidate_full_grid: None,
                });
                params.grain_v2 = controls(3.0);
                assert!(
                    matches!(
                        (prepare_for_frame(&assets, &params, frame), rejected),
                        (
                            Err(PrepareError::Bounds(FilmSpectralRange)),
                            FilmSpectralRange
                        ) | (
                            Err(PrepareError::Bounds(FilmProjectionSpan)),
                            FilmProjectionSpan
                        )
                    ),
                    "{key}, {route:?}, {width}, Colour {colour}"
                );
                params.grain_v2 = controls(passing_ev);
                let recovered = prepare_for_frame(&assets, &params, frame).unwrap();
                assert!(recovered.grain_v2().is_some());
                assert!(
                    recovered
                        .grain_v2_bounds()
                        .unwrap()
                        .grain_transmission_cap()
                        .is_none()
                );
            }
        }
    }

    #[test]
    fn scanner_recipe_binds_the_raw_digest_after_the_profile_label() {
        let stock = assets();
        for (route, tags) in [
            (ScanRoute::NegativeDirect, [0_u8, 0, 0]),
            (ScanRoute::NegativePrint, [1_u8, 1, 0]),
            (ScanRoute::PositiveDirect, [2_u8, 0, 1]),
            (ScanRoute::PositivePrint, [3_u8, 1, 1]),
        ] {
            let state = prepare(&stock, &params(route, 1)).unwrap();
            let scanner = state.scanner();
            let (key, token, viewing) = match state.route() {
                PreparedRoute::Direct(_) => (
                    state.film_key(),
                    state.film_profile().asset_token(),
                    state.film_profile().info().viewing_illuminant(),
                ),
                PreparedRoute::Print(paper) => (
                    paper.key(),
                    paper.profile().asset_token(),
                    paper.profile().info().viewing_illuminant(),
                ),
            };
            let raw = scanner.color().spectral_binding_digest(
                tags[0],
                key,
                token,
                scanner.tables(),
                true,
            );
            let gamut = scanner.gamut().hash;
            assert_ne!(gamut, 0);
            let mut combined_stream = [0_u8; 16];
            combined_stream[..8].copy_from_slice(&raw.to_le_bytes());
            combined_stream[8..].copy_from_slice(&gamut.to_le_bytes());
            let combined = hash::bytes(&combined_stream);
            assert_eq!(state.scanner_hash(), combined);
            assert_ne!(combined, raw);

            let controls = scanner.params();
            let mut suffix = Vec::new();
            suffix.extend((controls.output_space as i32).to_le_bytes());
            suffix.extend([
                u8::from(controls.encode_cctf),
                u8::from(controls.black_correction),
                u8::from(controls.white_correction),
            ]);
            suffix.extend(controls.black_level.to_le_bytes());
            suffix.extend(controls.white_level.to_le_bytes());
            suffix.push(u8::from(controls.glare_active));
            for word in [
                controls.glare_percent,
                controls.glare_roughness,
                controls.glare_blur_sigma_px,
                controls.lens_blur_sigma_px,
                controls.unsharp_sigma_px,
                controls.unsharp_amount,
            ] {
                suffix.extend(word.to_le_bytes());
            }
            suffix.extend(state.reference().hash().to_le_bytes());
            suffix.extend(gamut.to_le_bytes());
            let label = viewing.as_bytes();
            let raw_bytes = raw.to_le_bytes();
            let recipe_bytes = [tags.as_slice(), label, &raw_bytes, &suffix].concat();
            let matches = |bytes: &[u8]| hash::bytes(bytes) == scanner.hash();
            assert!(matches(&recipe_bytes));

            let swapped = [tags.as_slice(), &raw_bytes, label, &suffix].concat();
            assert!(!matches(&swapped));
            let substituted = [tags.as_slice(), label, &combined.to_le_bytes(), &suffix].concat();
            assert!(!matches(&substituted));
            let mut mutated = recipe_bytes.clone();
            for index in [tags.len(), tags.len() + label.len()] {
                mutated[index] ^= 1;
                assert!(!matches(&mutated));
                mutated[index] ^= 1;
                assert!(matches(&mutated));
            }
        }
    }

    #[test]
    fn full_route_recipe_folds_the_surviving_owner_words() {
        let stock = assets();
        for (route, dir_enabled) in [
            (ScanRoute::NegativeDirect, true),
            (ScanRoute::NegativePrint, true),
            (ScanRoute::PositiveDirect, false),
            (ScanRoute::PositivePrint, false),
        ] {
            let mut controls = params(route, 1);
            controls.dir_couplers.active = dir_enabled;
            controls.grain.active = dir_enabled;
            assert_eq!(controls.camera_exposure_compensation_ev.to_bits(), 0);
            let mut identities = Vec::new();
            for exposure in [0.0, 0.25, 0.0] {
                controls.camera_exposure_compensation_ev = exposure;
                let state = prepare(&stock, &controls).unwrap();
                assert_eq!(state.dir().active(), dir_enabled);
                assert_eq!(state.legacy_grain().hash() != 0, dir_enabled);
                let mut base = Vec::new();
                base.extend(state.profile_route_hash().to_le_bytes());
                base.extend(state.input().hash().to_le_bytes());
                base.extend(state.development().hash().to_le_bytes());
                if dir_enabled {
                    base.extend(state.dir().hash().to_le_bytes());
                }
                base.extend(state.scanner().hash().to_le_bytes());
                if let PreparedRoute::Print(paper) = state.route() {
                    base.extend(paper.hash().to_le_bytes());
                }
                let fold = |bytes: &[u8]| {
                    let optional = [
                        state.optics().hash(),
                        state.legacy_grain().hash(),
                        state.effects().hash(),
                    ];
                    let result = optional.into_iter().filter(|&word| word != 0).fold(
                        hash::bytes(bytes),
                        |previous, next| {
                            let mut continuation = previous.to_le_bytes().to_vec();
                            continuation.extend(next.to_le_bytes());
                            hash::bytes(&continuation)
                        },
                    );
                    if let Some(grain_v2) = state.grain_v2() {
                        return hash::bytes(
                            &[result.to_le_bytes(), grain_v2.hash().to_le_bytes()].concat(),
                        );
                    }
                    result
                };
                assert_eq!(fold(&base), state.hash());
                assert_eq!(state.upload_core_hash(), state.hash());
                for index in [0, 8, 16, 24] {
                    base[index] ^= 1;
                    assert_ne!(fold(&base), state.hash());
                    base[index] ^= 1;
                }
                assert_eq!(fold(&base), state.hash());
                identities.push(state.hash());
            }
            assert_ne!(identities[0], identities[1]);
            assert_eq!(identities[0], identities[2]);
        }
    }

    #[test]
    fn athanor_uses_its_own_reflectance_and_compression_identity() {
        let assets = assets();
        let lut = assets.athanor().unwrap();
        assert_eq!(lut.asset_hash(), 0x9637_6c31_a799_95ca);
        assert!(Arc::ptr_eq(&lut, &assets.athanor().unwrap()));
        let mut controls = params(ScanRoute::NegativeDirect, 3);
        controls.input_compression_enabled = 1;
        let compressed = prepare(&assets, &controls).unwrap();
        assert_eq!(compressed.input().tc_source_hash(), lut.asset_hash());
        assert!(compressed.input().input_compression_active());
        controls.input_compression_enabled = 0;
        let uncompressed = prepare(&assets, &controls).unwrap();
        assert!(!uncompressed.input().input_compression_active());
        assert_ne!(compressed.input().tc_hash(), uncompressed.input().tc_hash());
        controls.spectral_upsampling_mode = 2;
        let arctic = prepare(&assets, &controls).unwrap();
        assert_eq!(
            arctic.input().color().projection_white_xyz(),
            uncompressed.input().color().projection_white_xyz()
        );
        assert_ne!(arctic.input().tc_hash(), uncompressed.input().tc_hash());
        assert_ne!(
            arctic.reconstruction().tc_lut().unwrap().samples(),
            uncompressed.reconstruction().tc_lut().unwrap().samples()
        );
    }

    #[test]
    fn all_routes_and_methods_complete_with_active_spatial_dir() {
        let assets = assets();
        let mut count = 0;
        let routes = [
            ScanRoute::NegativeDirect,
            ScanRoute::NegativePrint,
            ScanRoute::PositiveDirect,
            ScanRoute::PositivePrint,
        ];
        let cases_ids: Vec<_> =
            IntoIterator::into_iter(routes.iter().flat_map(|route| {
                (0..4).map(move |method| format!("{}/{method}", route_key(*route)))
            }))
            .map(|id| AsRef::<str>::as_ref(&id).to_owned())
            .collect();
        assert!(!cases_ids.is_empty(), "recipe-route-methods");
        let cases_count = cases_ids.len();
        let mut cases_remaining = cases_ids
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(cases_remaining.len(), cases_count, "recipe-route-methods");
        for route in routes {
            for method in 0..4 {
                let case =
                    AsRef::<str>::as_ref(&(format!("{}/{method}", route_key(route)))).to_owned();
                let state = prepare(&assets, &params(route, method)).unwrap_or_else(|error| {
                    panic!("route={} method={method}: {error}", route_key(route))
                });
                assert_eq!(state.development().route(), route);
                assert!(state.dir().active());
                assert_ne!(state.dir().hash(), 0);
                assert_eq!(
                    (
                        state.optics().hash(),
                        state.legacy_grain().hash(),
                        state.effects().hash()
                    ),
                    (0, 0, 0)
                );
                assert_ne!(state.hash(), 0);
                assert_ne!(state.scanner().hash(), 0);
                assert_ne!(state.scanner_hash(), 0);
                assert_ne!(state.reference().hash(), 0);
                assert_eq!(state.reconstruction().tc_lut().is_some(), method != 1);
                if let PreparedRoute::Print(print) = state.route() {
                    assert_ne!(print.balance().hash(), 0);
                    assert!(print.preflash().is_none());
                    assert_eq!(
                        print.curves().totals().len(),
                        print.profile().tables().interpolation_log_exposure().len()
                    );
                }
                count += 1;
                assert!(
                    cases_remaining.remove(&case),
                    "unexpected or repeated comparison: {case}"
                );
            }
        }
        assert_eq!(count, 16);
        assert!(
            cases_remaining.is_empty(),
            "missing comparisons: {cases_remaining:?}"
        );
    }
    #[test]
    fn direct_ignores_print_only_sources_and_controls() {
        let assets = assets();
        let mut params = params(ScanRoute::NegativeDirect, 1);
        let expected = prepare(&assets, &params).unwrap();
        params.print_profile_key = "absent-print-profile".into();
        params.print_gamma_factor = f64::NAN;
        params.print_exposure = f64::INFINITY;
        params.glare_percent = f64::NAN;
        let actual = prepare(&assets, &params).unwrap();
        assert_eq!(actual.hash(), expected.hash());
        assert_eq!(actual.scanner_hash(), expected.scanner_hash());
    }
    #[test]
    fn unknown_reconstruction_is_rejected_in_input_control_order() {
        let assets = assets();
        let mut controls = params(ScanRoute::NegativeDirect, -1);
        assert!(matches!(
            prepare(&assets, &controls),
            Err(PrepareError::Control(ControlError::ReconstructionMethod))
        ));
        controls.camera_metering_method = -1;
        assert!(matches!(
            prepare(&assets, &controls),
            Err(PrepareError::Control(ControlError::ReconstructionMethod))
        ));
        controls.input_color_space = -1;
        assert!(matches!(
            prepare(&assets, &controls),
            Err(PrepareError::Control(ControlError::InputColorSpace))
        ));
    }
    #[test]
    fn route_prechecks_precede_input_policy_after_development() {
        let assets = assets();
        let mut direct = params(ScanRoute::NegativeDirect, -1);
        direct.scanner_black_level = f64::NAN;
        direct.input_color_space = -1;
        assert!(matches!(
            prepare(&assets, &direct),
            Err(PrepareError::Control(ControlError::DirectScanner))
        ));
        direct.film_gamma_factor = 0.0;
        assert!(matches!(
            prepare(&assets, &direct),
            Err(PrepareError::Development(film::Error::InvalidGamma))
        ));
        let mut print = params(ScanRoute::NegativePrint, -1);
        for gamma in [
            0.5_f64.next_down(),
            2.0_f64.next_up(),
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            print.print_gamma_factor = gamma;
            assert!(
                matches!(
                    prepare(&assets, &print),
                    Err(PrepareError::Control(ControlError::PrintGamma))
                ),
                "gamma={gamma}"
            );
        }
        print.print_exposure = f64::NAN;
        for gamma in [0.5, 2.0] {
            print.print_gamma_factor = gamma;
            assert!(
                matches!(
                    prepare(&assets, &print),
                    Err(PrepareError::Control(ControlError::PrintInput))
                ),
                "gamma={gamma}"
            );
        }
    }
    #[test]
    fn state_holds_derived_backing_after_asset_release_and_drop() {
        let assets = assets();
        let state = prepare(&assets, &params(ScanRoute::NegativeDirect, 0)).unwrap();
        let hull = state.input_hull().unwrap().hull().xy().as_ptr();
        let boundary = state.scanner().gamut().boundary().unwrap().cmax().as_ptr();
        let tc = state.reconstruction().tc_lut().unwrap().samples().as_ptr();
        assets.release_cached_payloads().unwrap();
        drop(assets);
        assert_eq!(state.input_hull().unwrap().hull().xy().as_ptr(), hull);
        assert_eq!(
            state.scanner().gamut().boundary().unwrap().cmax().as_ptr(),
            boundary
        );
        assert_eq!(
            state.reconstruction().tc_lut().unwrap().samples().as_ptr(),
            tc
        );
        assert_eq!(
            state.development().log_exposure().len(),
            state.development().normalized_curves_cmy().len()
        );
    }

    #[test]
    fn print_tones_prepare_the_same_stock_table_across_routes_and_preflash() {
        use crate::profile::PrintTones;

        let assets = assets();
        let catalog = assets.catalog().unwrap();
        assert_eq!(catalog.prints().len(), 8);
        let frame = RenderFrame::Ordinary(grain::grain_v2::Raster {
            rendered_long_edge_px: 3840,
            candidate_full_grid: None,
        });
        let neutral_tones = PrintTones::default();
        let edited_tones = PrintTones::new(0.65, -0.35).unwrap();
        const GAMMA: f64 = 1.4;

        let bits = |curves: &PrintDensityCurves| {
            curves
                .totals()
                .iter()
                .map(|row| row.map(f32::to_bits))
                .collect::<Vec<_>>()
        };
        let flash_grades = [
            PreflashControls::default(),
            PreflashControls {
                exposure: 0.05,
                ymc_cc: [0.0, 0.0, 25.0],
            },
        ];
        for stock in catalog.prints() {
            let key = stock.key();
            let profile = assets.print(key).unwrap();
            let expected = profile.sample_density_curves(GAMMA, neutral_tones).unwrap();
            let edited = profile.sample_density_curves(GAMMA, edited_tones).unwrap();
            let unit_gamma = profile.sample_density_curves(1.0, edited_tones).unwrap();
            assert_ne!(bits(&edited), bits(&expected), "{key} neutral");
            assert_ne!(bits(&edited), bits(&unit_gamma), "{key} unit gamma");

            for route in [ScanRoute::NegativePrint, ScanRoute::PositivePrint] {
                let mut controls = params(route, 1);
                key.clone_into(&mut controls.print_profile_key);
                controls.print_gamma_factor = GAMMA;
                controls.scanner_black_correction = 1;
                controls.glare_active = true;
                for preflash in flash_grades {
                    controls.preflash = preflash;
                    controls.print_tones = neutral_tones;
                    let prepare = |controls: &Params| {
                        prepare_for_frame(&assets, controls, frame).unwrap_or_else(|error| {
                            panic!("{key} {route:?}, flash={}: {error}", preflash.exposure)
                        })
                    };
                    let neutral = prepare(&controls);
                    controls.print_tones = edited_tones;
                    let changed = prepare(&controls);
                    let (PreparedRoute::Print(neutral), PreparedRoute::Print(changed)) =
                        (neutral.route(), changed.route())
                    else {
                        panic!("{key}: expected print states");
                    };
                    assert_eq!(bits(neutral.curves()), bits(&expected), "{key} {route:?}");
                    assert_eq!(neutral.curves().hash(), expected.hash());
                    assert_eq!(bits(changed.curves()), bits(&edited), "{key} {route:?}");
                    assert_eq!(changed.curves().hash(), edited.hash());
                    assert_eq!(changed.balance().hash(), neutral.balance().hash());
                    assert_eq!(changed.calibration(), neutral.calibration());
                    assert_eq!(changed.correction().hash(), neutral.correction().hash());
                    assert!(neutral.correction().black_correction());
                    let before = neutral.resource_descriptors();
                    let after = changed.resource_descriptors();
                    assert_eq!(after.main_illuminant_hash(), before.main_illuminant_hash());
                    assert_eq!(
                        after.preflash_illuminant_hash(),
                        before.preflash_illuminant_hash()
                    );
                    assert_eq!(changed.glare_hash(), neutral.glare_hash());
                    assert_ne!(neutral.glare_hash(), 0);
                    let raw_bits = |print: &PrintState| {
                        print
                            .preflash()
                            .map(|preflash| preflash.raw().cmy().map(f32::to_bits))
                    };
                    assert_eq!(raw_bits(changed), raw_bits(neutral));
                    assert_eq!(neutral.preflash().is_some(), preflash.exposure > 0.0);
                }
            }
        }
    }

    #[test]
    fn print_tones_reuse_the_same_resource_when_only_the_capture_identity_changes() {
        use crate::profile::PrintTones;

        let assets = assets();
        let mut controls = params(ScanRoute::NegativePrint, 1);
        assert_eq!(controls.print_profile_key, "kodak_portra_endura");
        let neutral = prepare(&assets, &controls).unwrap();
        let identity = |params: &Params| {
            crate::capture::hash_params(
                params,
                params.film_profile_key.as_bytes(),
                params.print_profile_key.as_bytes(),
            )
        };
        let neutral_identity = identity(&controls);
        controls.print_tones = PrintTones::new(1.0e-100, 0.0).unwrap();
        assert_ne!(identity(&controls), neutral_identity);
        let changed = prepare(&assets, &controls).unwrap();
        let (PreparedRoute::Print(neutral), PreparedRoute::Print(changed)) =
            (neutral.route(), changed.route())
        else {
            panic!("expected Portra Endura Print states");
        };
        assert_eq!(changed.curves().hash(), neutral.curves().hash());
        assert_eq!(
            changed.resource_descriptors().profile_tables_hash(),
            neutral.resource_descriptors().profile_tables_hash()
        );
        assert_eq!(
            changed.curves().totals().len(),
            neutral.curves().totals().len()
        );
        assert!(
            changed
                .curves()
                .totals()
                .iter()
                .zip(neutral.curves().totals())
                .all(|(edited, stock)| { edited.map(f32::to_bits) == stock.map(f32::to_bits) })
        );
    }

    #[test]
    fn print_glare_identity_matches_reviewed_known_answers() {
        let mut params = scanner::PostEffectsParams {
            route: ScanRoute::NegativePrint,
            glare_active: true,
            glare_percent: f32::from_bits(0x3cf5_c28f),
            glare_roughness: f32::from_bits(0x3f33_3333),
            glare_blur_sigma_px: f32::from_bits(0x3f00_0000),
            lens_blur_sigma_px: 0.0,
            unsharp_sigma_px: 0.0,
            unsharp_amount: 0.0,
        };
        for (route, key, expected) in [
            (
                ScanRoute::NegativePrint,
                "kodak_portra_endura",
                0xf618_c9a2_7080_fb03,
            ),
            (
                ScanRoute::NegativePrint,
                "kodak_ultra_endura",
                0xf358_9058_de05_8d92,
            ),
            (
                ScanRoute::PositivePrint,
                "kodak_portra_endura",
                0xecf7_7afb_fba9_bf31,
            ),
            (
                ScanRoute::PositivePrint,
                "kodak_ultra_endura",
                0x0135_0cec_7669_ec74,
            ),
        ] {
            params.route = route;
            let original = scanner::describe_post_effects(params).unwrap();
            assert_eq!(print_glare_hash(route, key, &original), expected);

            let sharpened = scanner::describe_post_effects(scanner::PostEffectsParams {
                unsharp_sigma_px: 0.7,
                unsharp_amount: 0.7,
                ..params
            })
            .unwrap();
            assert_ne!(original.hash(), sharpened.hash());
            assert_eq!(print_glare_hash(route, key, &sharpened), expected);

            for inactive in [
                scanner::PostEffectsParams {
                    glare_active: false,
                    ..params
                },
                scanner::PostEffectsParams {
                    glare_percent: 0.0,
                    ..params
                },
            ] {
                let inactive = scanner::describe_post_effects(inactive).unwrap();
                assert_eq!(print_glare_hash(route, key, &inactive), 0);
            }
        }
    }
}
