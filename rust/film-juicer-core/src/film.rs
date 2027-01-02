//! Completed capture-film development; source tables remain in the retained profile.

pub mod input;
pub mod dir;
pub mod density;
pub mod grain;
pub mod reference;
mod processing;

use std::fmt;
use std::sync::Arc;

use crate::hash;
use crate::profile::{FilmProfile, Polarity};
use crate::route::{self, CapturePolarity, RouteSelection, ScanRoute};

const GAMMA_MIN: f64 = 0.05;
const GAMMA_MAX: f64 = 4.0;

pub struct Params {
    pub gamma_factor: f32,
    pub layers_required: bool,
    pub requested_route: ScanRoute,
}

pub struct Development {
    profile: Arc<FilmProfile>,
    // Sampled total CMY densities after subtracting each channel's sampled minimum.
    normalized_curves_cmy: Vec<[f32; 3]>,
    developed_minimum: Option<[f32; 81]>,
    developed_layers: Option<Layers>,
    translated_axis: Option<Vec<f32>>,
    developed_authored_cmy: Option<Vec<[f32; 3]>>,
    route: ScanRoute,
    polarity: Polarity,
    gamma_rgb: [f32; 3],
    // Extrema of model-sampled total densities at authored log exposures, in optical density units.
    minimum_cmy: [f32; 3],
    maximum_cmy: [f32; 3],
    layers_required: bool,
    normalized_curves_hash: u64,
    layers_hash: u64,
    hash: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidGamma,
    RouteMismatch,
    Size,
    Allocation,
    ZeroIdentity,
    InvalidStops,
    IncompatibleStock,
    IncompatibleGrid,
    LayerProportions,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidGamma => {
                "InvalidAuthoredControl component=film_development field=film_gamma_factor"
            }
            Self::RouteMismatch => "The selected capture profile does not match the scan route.",
            Self::InvalidStops => "Film Push/Pull must be finite and between -2 and +2 stops.",
            Self::IncompatibleStock => {
                "The selected film or polarity does not match the processing data."
            }
            Self::IncompatibleGrid => {
                "The selected film exposure grid does not match the processing data."
            }
            Self::LayerProportions => {
                "Film development could not resolve the authored layer proportions."
            }
            Self::Size => "film development normalized table size exceeds addressable storage",
            Self::Allocation => "film development table reservation failed",
            Self::ZeroIdentity => {
                "Film-Juicer could not establish the identity of the film density curves."
            }
        })
    }
}
impl std::error::Error for Error {}

fn curve_hash(samples: &[f32]) -> u64 {
    let pair = hash::f32s_with_nan_mask(samples);
    hash::u64s(&[pair.values, pair.nan_mask])
}

fn normalize_curves(curves: &mut [[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    // Complete profiles establish nonempty tables. Keep the first operand on
    // ordered ties and unordered comparisons, including either zero sign.
    let (mut minimum, mut maximum) = (curves[0], curves[0]);
    for row in curves.iter() {
        for (channel, &value) in row.iter().enumerate() {
            if value < minimum[channel] {
                minimum[channel] = value;
            }
            if maximum[channel] < value {
                maximum[channel] = value;
            }
        }
    }
    for row in curves {
        for (channel, value) in row.iter_mut().enumerate() {
            *value -= minimum[channel];
        }
    }
    (minimum, maximum)
}

/// Nominal lab compensation for one frame. A zero sample never reads or applies the link.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Processing {
    stops: f64,
    linked: bool,
}

impl Processing {
    pub fn new(stops: f64) -> Result<Self, Error> {
        if !(-2.0..=2.0).contains(&stops) {
            return Err(Error::InvalidStops);
        }
        Ok(Self {
            stops,
            linked: false,
        })
    }

    pub fn with_link(self, linked: bool) -> Self {
        Self {
            linked: self.stops != 0.0 && linked,
            ..self
        }
    }

    pub(crate) fn camera_ev(self, manual_ev: f64) -> f64 {
        if self.linked {
            manual_ev - self.stops
        } else {
            manual_ev
        }
    }
}

pub fn supports_processing(stock: &str) -> bool {
    processing::supported(stock)
}

type Layers = [[Vec<f32>; 3]; 3];

fn develop_layers(original: &Layers, targets: &[[f32; 3]]) -> Result<Layers, Error> {
    let mut layers: Layers = std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    for channel in layers.iter_mut().flatten() {
        channel
            .try_reserve_exact(targets.len())
            .map_err(|_| Error::Allocation)?;
    }
    for (i, row) in targets.iter().enumerate() {
        for (ch, &total) in row.iter().enumerate() {
            let sum = original
                .iter()
                .map(|layer| f64::from(layer[ch][i]))
                .sum::<f64>();
            if !sum.is_finite() || sum < 0.0 || (sum == 0.0 && total != 0.0) {
                return Err(Error::LayerProportions);
            }
            for (layer, source) in layers.iter_mut().zip(original) {
                let fraction = if sum == 0.0 {
                    0.0
                } else {
                    f64::from(source[ch][i]) / sum
                };
                layer[ch].push((f64::from(total) * fraction) as f32);
            }
        }
    }
    Ok(layers)
}

impl Development {
    pub fn profile(&self) -> &FilmProfile {
        &self.profile
    }

    pub fn new(profile: Arc<FilmProfile>, params: Params) -> Result<Self, Error> {
        Self::with_processing(profile, params, Processing::default())
    }

    pub(crate) fn with_processing(
        profile: Arc<FilmProfile>,
        params: Params,
        processing: Processing,
    ) -> Result<Self, Error> {
        if !(GAMMA_MIN as f32..=GAMMA_MAX as f32).contains(&params.gamma_factor) {
            return Err(Error::InvalidGamma);
        }
        let polarity = profile.info().polarity();
        let capture_polarity = match polarity {
            Polarity::Negative => CapturePolarity::Negative,
            Polarity::Positive => CapturePolarity::Positive,
        };
        let selection = match params.requested_route {
            ScanRoute::NegativeDirect | ScanRoute::PositiveDirect => RouteSelection::Direct,
            ScanRoute::NegativePrint | ScanRoute::PositivePrint => RouteSelection::Print,
        };
        let route = route::resolve(capture_polarity, selection);
        if route != params.requested_route {
            return Err(Error::RouteMismatch);
        }
        let authored = profile.tables().density_curves();
        let bytes = authored
            .len()
            .checked_mul(3)
            .and_then(|count| count.checked_mul(size_of::<f32>()))
            .ok_or(Error::Size)?;
        if bytes > isize::MAX as usize {
            return Err(Error::Size);
        }
        let capacity = authored.len();
        let mut normalized_curves_cmy = Vec::new();
        normalized_curves_cmy
            .try_reserve_exact(capacity)
            .map_err(|_| Error::Allocation)?;
        normalized_curves_cmy.extend_from_slice(authored);
        let (minimum_cmy, mut maximum_cmy) = normalize_curves(&mut normalized_curves_cmy);
        let mut developed_minimum = None;
        let mut translated_axis = None;
        let developed_authored_cmy = if processing.stops != 0.0 {
            let changes =
                processing::resolve(&profile, processing.stops, &mut normalized_curves_cmy)?;
            developed_minimum = changes.base;
            translated_axis = changes.axis;
            // Restore the normal sampled minimum once, independently of the spectral base.
            let mut developed = Vec::new();
            developed
                .try_reserve_exact(capacity)
                .map_err(|_| Error::Allocation)?;
            maximum_cmy = minimum_cmy;
            for row in &normalized_curves_cmy {
                let authored = std::array::from_fn(|channel| row[channel] + minimum_cmy[channel]);
                for (maximum, value) in maximum_cmy.iter_mut().zip(authored) {
                    if *maximum < value {
                        *maximum = value;
                    }
                }
                developed.push(authored);
            }
            Some(developed)
        } else {
            None
        };
        let mut normalized_curves_hash = curve_hash(normalized_curves_cmy.as_flattened());
        if let Some(axis) = &translated_axis {
            hash::update_bytes(&mut normalized_curves_hash, &curve_hash(axis).to_le_bytes());
        }
        let original = profile.tables().density_curves_layers();
        let developed_layers = match &developed_authored_cmy {
            Some(targets) if params.layers_required => Some(develop_layers(original, targets)?),
            _ => None,
        };
        let layers_hash = if params.layers_required {
            let mut identity = hash::FNV_OFFSET;
            for layer in developed_layers.as_ref().unwrap_or(original) {
                for channel in layer {
                    hash::update_bytes(&mut identity, &curve_hash(channel).to_le_bytes());
                }
            }
            identity
        } else {
            0
        };
        let gamma_rgb = [params.gamma_factor; 3];
        let mut identity = hash::FNV_OFFSET;
        hash::update_bytes(
            &mut identity,
            &[match polarity {
                Polarity::Negative => 0,
                Polarity::Positive => 1,
            }],
        );
        hash::update_bytes(&mut identity, &normalized_curves_hash.to_le_bytes());
        hash::update_bytes(&mut identity, &[u8::from(params.layers_required)]);
        if params.layers_required {
            hash::update_bytes(&mut identity, &layers_hash.to_le_bytes());
        }
        for gamma in gamma_rgb {
            hash::update_bytes(&mut identity, &gamma.to_bits().to_le_bytes());
        }
        if let Some(base) = &developed_minimum {
            hash::update_bytes(&mut identity, &curve_hash(base).to_le_bytes());
        }
        if normalized_curves_hash == 0 || identity == 0 {
            return Err(Error::ZeroIdentity);
        }
        Ok(Self {
            profile,
            normalized_curves_cmy,
            developed_minimum,
            developed_layers,
            translated_axis,
            developed_authored_cmy,
            route,
            polarity,
            gamma_rgb,
            minimum_cmy,
            maximum_cmy,
            layers_required: params.layers_required,
            normalized_curves_hash,
            layers_hash,
            hash: identity,
        })
    }

    pub fn base_density(&self) -> &[f32; 81] {
        self.developed_minimum
            .as_ref()
            .unwrap_or_else(|| self.profile.tables().base_density())
    }
    pub fn route(&self) -> ScanRoute {
        self.route
    }
    pub fn polarity(&self) -> Polarity {
        self.polarity
    }
    pub fn gamma_rgb(&self) -> &[f32; 3] {
        &self.gamma_rgb
    }
    pub fn minimum_cmy(&self) -> &[f32; 3] {
        &self.minimum_cmy
    }
    pub fn maximum_cmy(&self) -> &[f32; 3] {
        &self.maximum_cmy
    }
    pub fn layers_required(&self) -> bool {
        self.layers_required
    }
    pub fn log_exposure(&self) -> &[f32] {
        self.translated_axis
            .as_deref()
            .unwrap_or_else(|| self.profile.tables().interpolation_log_exposure())
    }
    pub fn authored_curves_cmy(&self) -> &[[f32; 3]] {
        self.developed_authored_cmy
            .as_deref()
            .unwrap_or_else(|| self.profile.tables().density_curves())
    }
    pub fn normalized_curves_cmy(&self) -> &[[f32; 3]] {
        &self.normalized_curves_cmy
    }
    /// Sampled layer densities in [layer][channel][exposure] order.
    /// The minimum subtraction applies to the total curves.
    pub fn density_curves_layers(&self) -> Option<&[[Vec<f32>; 3]; 3]> {
        self.layers_required.then(|| {
            self.developed_layers
                .as_ref()
                .unwrap_or_else(|| self.profile.tables().density_curves_layers())
        })
    }
    pub fn normalized_curves_hash(&self) -> u64 {
        self.normalized_curves_hash
    }
    pub fn layers_hash(&self) -> u64 {
        self.layers_hash
    }
    pub fn hash(&self) -> u64 {
        self.hash
    }
}

pub fn capture_gamma(raw: f64) -> Result<f64, &'static str> {
    if !(GAMMA_MIN..=GAMMA_MAX).contains(&raw) {
        Err("InvalidAuthoredControl component=film_development field=film_gamma_factor")
    } else {
        Ok(raw)
    }
}

#[cfg(test)]
mod tests {
    use super::{curve_hash, normalize_curves};
    use crate::hash;
    use std::path::PathBuf;

    #[test]
    fn native_primitive_extrema_subtraction_and_mask_boundaries() {
        let preset = match (cfg!(target_os = "windows"), cfg!(debug_assertions)) {
            (true, true) => "windows-clang-debug",
            (true, false) => "windows-clang-release",
            (false, true) => "linux-debug",
            (false, false) => "linux-release",
        };
        let root =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/film/development");
        let manifest = crate::test_capture::read(&root, "manifest.json");
        let fixture = crate::test_capture::read(
            &root,
            manifest["presets"][preset]["primitive"].as_str().unwrap(),
        );
        let normalization = fixture["normalization"].as_array().unwrap();
        let normalization_cases_ids: Vec<_> = IntoIterator::into_iter(
            normalization
                .iter()
                .enumerate()
                .map(|(index, _)| format!("normalization/{index}")),
        )
        .map(|id| AsRef::<str>::as_ref(&id).to_owned())
        .collect();
        assert!(
            !normalization_cases_ids.is_empty(),
            "film-primitive-normalization"
        );
        let normalization_cases_count = normalization_cases_ids.len();
        let mut normalization_cases_remaining = normalization_cases_ids
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            normalization_cases_remaining.len(),
            normalization_cases_count,
            "film-primitive-normalization"
        );
        for (index, row) in normalization.iter().enumerate() {
            let case = AsRef::<str>::as_ref(&(format!("normalization/{index}"))).to_owned();
            let mut curves: Vec<[f32; 3]> = row["authored"]
                .as_array()
                .unwrap()
                .iter()
                .map(|sample| {
                    std::array::from_fn(|channel| {
                        f32::from_bits(sample[channel].as_u64().unwrap() as u32)
                    })
                })
                .collect();
            let (minimum, maximum) = normalize_curves(&mut curves);
            assert_eq!(serde_json::json!(minimum.map(f32::to_bits)), row["minimum"]);
            assert_eq!(serde_json::json!(maximum.map(f32::to_bits)), row["maximum"]);
            assert_eq!(
                serde_json::json!(
                    curves
                        .iter()
                        .map(|samples| samples.map(f32::to_bits))
                        .collect::<Vec<_>>()
                ),
                row["normalized"]
            );
            assert_eq!(
                curve_hash(curves.as_flattened()),
                row["hash"].as_u64().unwrap()
            );
            assert!(
                normalization_cases_remaining.remove(&case),
                "unexpected or repeated comparison: {case}"
            );
        }
        assert!(
            normalization_cases_remaining.is_empty(),
            "missing comparisons: {normalization_cases_remaining:?}"
        );
        let hashes = fixture["hash"].as_array().unwrap();
        let hash_cases_ids: Vec<_> = IntoIterator::into_iter(
            hashes
                .iter()
                .enumerate()
                .map(|(index, _)| format!("hash/{index}")),
        )
        .map(|id| AsRef::<str>::as_ref(&id).to_owned())
        .collect();
        assert!(!hash_cases_ids.is_empty(), "film-primitive-hashes");
        let hash_cases_count = hash_cases_ids.len();
        let mut hash_cases_remaining = hash_cases_ids
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            hash_cases_remaining.len(),
            hash_cases_count,
            "film-primitive-hashes"
        );
        for (index, row) in hashes.iter().enumerate() {
            let case = AsRef::<str>::as_ref(&(format!("hash/{index}"))).to_owned();
            let samples: Vec<f32> = row["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|word| f32::from_bits(word.as_u64().unwrap() as u32))
                .collect();
            let pair = hash::f32s_with_nan_mask(&samples);
            assert_eq!(pair.values, row["value_hash"].as_u64().unwrap());
            assert_eq!(pair.nan_mask, row["mask_hash"].as_u64().unwrap());
            assert_eq!(curve_hash(&samples), row["hash"].as_u64().unwrap());
            assert!(
                hash_cases_remaining.remove(&case),
                "unexpected or repeated comparison: {case}"
            );
        }
        assert!(
            hash_cases_remaining.is_empty(),
            "missing comparisons: {hash_cases_remaining:?}"
        );
    }

    #[test]
    fn processing_controls_and_layer_failures() {
        use super::{Error, Processing, develop_layers};
        for stops in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -2.00001,
            2.00001,
        ] {
            assert_eq!(Processing::new(stops), Err(Error::InvalidStops));
        }
        for stops in [-0.0, 0.0] {
            assert_eq!(
                Processing::new(stops).unwrap().with_link(true),
                Processing::default()
            );
        }
        for stock in [
            "kodak_portra_800_push1",
            "kodak_portra_800_push2",
            "kodak_kodachrome_64",
            "unknown",
        ] {
            assert!(!super::supports_processing(stock));
        }
        let mut layers: super::Layers = std::array::from_fn(|_| std::array::from_fn(|_| vec![0.0]));
        assert_eq!(develop_layers(&layers, &[[0.0; 3]]).unwrap(), layers);
        assert_eq!(
            develop_layers(&layers, &[[1.0; 3]]).err(),
            Some(Error::LayerProportions)
        );
        for value in [-1.0, f32::NAN, f32::INFINITY] {
            layers[2][1][0] = value;
            assert_eq!(
                develop_layers(&layers, &[[0.0; 3]]).err(),
                Some(Error::LayerProportions)
            );
        }
        for (i, layer) in layers.iter_mut().enumerate() {
            layer[1][0] = [1.0, 2.0, 5.0][i];
        }
        let developed = develop_layers(&layers, &[[0.0, 4.0, 0.0]]).unwrap();
        assert_eq!(developed.map(|l| l[1][0]), [0.5, 1.0, 2.5]);
    }

    // Independent sweep over signed stops, three identities, normalized CMY and spectral base.
    const PROCESSING_DIGESTS: [(&str, u64); 17] = [
        ("fujifilm_c200", 0x428edced8ec50d8a_u64),
        ("fujifilm_pro_400h", 0xa8237dc2222efc68_u64),
        ("fujifilm_provia_100f", 0x8513dbd50f71eb0d_u64),
        ("fujifilm_velvia_100", 0xbdf98f3256f26e90_u64),
        ("fujifilm_xtra_400", 0xbaa19bc38743b6c5_u64),
        ("kodak_ektachrome_100", 0x4c7200e9a95029aa_u64),
        ("kodak_ektar_100", 0x391ff6bc554ed3a1_u64),
        ("kodak_gold_200", 0x6e7d352a0291b258_u64),
        ("kodak_portra_160", 0x62090c4603ab8721_u64),
        ("kodak_portra_400", 0x8f08471e9265d0df_u64),
        ("kodak_portra_800", 0xc1bbd349cc36dd24_u64),
        ("kodak_ultramax_400", 0x01abfd8f8c6e88fc_u64),
        ("kodak_verita_200d", 0x04ec34c586369f80_u64),
        ("kodak_vision3_200t", 0x22ed53001e3b36e9_u64),
        ("kodak_vision3_250d", 0x08ff605fb7dc5a12_u64),
        ("kodak_vision3_500t", 0x6c71a8b9d5e3f8fa_u64),
        ("kodak_vision3_50d", 0x20c17bf211981889_u64),
    ];

    #[test]
    fn processing_calibration_before_rounding() {
        // Widening a rounded endpoint can preserve its prepared words while losing
        // precision in fractional blends. Check every bound sample before evaluation.
        let hashes =
            PROCESSING_DIGESTS.map(|(stock, _)| super::processing::calibration_hash(stock));
        assert_eq!(hash::u64s(&hashes), 0x3fff82b2277d0f81);
    }

    #[test]
    fn dir_reference_development() {
        use super::{Development, Params, Processing};
        use crate::assets::Assets;
        use crate::profile::Polarity;
        use crate::route::ScanRoute;
        use std::collections::BTreeSet;

        #[derive(serde::Deserialize)]
        struct Curve {
            stock: String,
            stops: String,
            positive: bool,
            strengths: [[f64; 3]; 3],
            axis: Vec<String>,
            normalized: Vec<String>,
        }

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let path = root.join("tests/dir/reference/curves.json");
        let curves: Vec<Curve> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let assets = Assets::new(root.join("Resources"));
        let catalog = assets.catalog().unwrap();
        assert_eq!(catalog.films().len(), 20);
        let mut remaining = BTreeSet::new();
        for entry in catalog.films() {
            remaining.insert((entry.key(), 0.0_f64.to_bits()));
        }
        for (stock, _) in PROCESSING_DIGESTS {
            for stops in [-2.0_f64, -1.0, 1.0, 2.0] {
                remaining.insert((stock, stops.to_bits()));
            }
        }
        assert_eq!(remaining.len(), 88);
        for curve in &curves {
            let stock = curve.stock.as_str();
            let bits = u64::from_str_radix(&curve.stops, 16).unwrap();
            let stops = f64::from_bits(bits);
            assert!(
                remaining.remove(&(stock, bits)),
                "repeated or unexpected DIR input {stock} {bits:016x}"
            );
            let profile = assets.film(stock).unwrap();
            assert_eq!(profile.info().stock(), stock);
            let positive = profile.info().polarity() == Polarity::Positive;
            assert_eq!(positive, curve.positive, "{stock} {stops}");

            let defaults = profile.processing_defaults();
            let [[rr, rg, rb], [gr, gg, gb], [br, bg, bb]] = curve.strengths;
            assert_eq!(defaults.gamma_samelayer_rgb, [rr, gg, bb], "{stock}");
            assert_eq!(defaults.gamma_interlayer_r_to_gb, [rg, rb], "{stock}");
            assert_eq!(defaults.gamma_interlayer_g_to_rb, [gr, gb], "{stock}");
            assert_eq!(defaults.gamma_interlayer_b_to_rg, [br, bg], "{stock}");

            let params = Params {
                gamma_factor: 1.0,
                layers_required: true,
                requested_route: if positive {
                    ScanRoute::PositiveDirect
                } else {
                    ScanRoute::NegativeDirect
                },
            };
            let film =
                Development::with_processing(profile, params, Processing::new(stops).unwrap())
                    .unwrap();
            let check = |field: &str, values: &[f32], words: &[String]| {
                assert_eq!(values.len(), words.len(), "{stock} {stops} {field}");
                for (i, (value, word)) in values.iter().zip(words).enumerate() {
                    assert_eq!(
                        format!("{:08x}", value.to_bits()),
                        *word,
                        "{stock} {stops} {field}[{i}]"
                    );
                }
            };
            check("axis", film.log_exposure(), &curve.axis);
            check(
                "normalized CMY",
                film.normalized_curves_cmy().as_flattened(),
                &curve.normalized,
            );
        }
        assert!(remaining.is_empty(), "missing DIR inputs {remaining:?}");
    }

    #[test]
    fn processing_response_across_stocks_and_joins() {
        use super::{Development, Params, Processing};
        use crate::profile::{FilmProfile, load_film_source};
        use crate::route::ScanRoute;
        use std::sync::Arc;
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources/profiles");
        for (stock, expected) in PROCESSING_DIGESTS {
            assert!(super::supports_processing(stock));
            let mut digest = hash::FNV_OFFSET;
            let profile = Arc::new(
                FilmProfile::new(load_film_source(&root.join(format!("{stock}.json"))).unwrap())
                    .unwrap(),
            );
            let positive = profile.info().polarity() == super::Polarity::Positive;
            let route = if positive {
                ScanRoute::PositiveDirect
            } else {
                ScanRoute::NegativeDirect
            };
            processing_rejects_changed_knot(&root, stock, route);
            let prepare = |stops| {
                Development::with_processing(
                    Arc::clone(&profile),
                    Params {
                        gamma_factor: 1.0,
                        layers_required: true,
                        requested_route: route,
                    },
                    Processing::new(stops).unwrap(),
                )
                .unwrap()
            };
            let normal = prepare(0.0);
            let last = 200;
            let first = -200;
            let mut previous = prepare(f64::from(first) / 100.0);
            let mut samples = (first..=last)
                .map(|i| f64::from(i) / 100.0)
                .collect::<Vec<_>>();
            samples.extend([-2.0 / 3.0, -0.000001, 0.000001]);
            samples.push(-0.0);
            samples.extend([
                -1.999999, -1.000001, -0.999999, -0.500001, -0.499999, 0.999999, 1.000001, 1.999999,
            ]);
            samples.sort_by(f64::total_cmp);
            for i in samples {
                let current = prepare(i);

                hash::update_bytes(&mut digest, &i.to_le_bytes());
                for identity in [
                    current.hash(),
                    current.normalized_curves_hash(),
                    current.layers_hash(),
                ] {
                    hash::update_bytes(&mut digest, &identity.to_le_bytes());
                }
                for value in current
                    .normalized_curves_cmy()
                    .as_flattened()
                    .iter()
                    .chain(current.base_density())
                {
                    hash::update_bytes(&mut digest, &value.to_le_bytes());
                }
                if i == 0.0 {
                    assert_eq!(current.hash(), normal.hash());
                    assert!(
                        current.developed_layers.is_none()
                            && current.translated_axis.is_none()
                            && current.developed_minimum.is_none()
                    );
                }
                let dir = super::dir::Recipe::new(
                    &current,
                    super::dir::capture_defaults(true, true),
                    1.0,
                )
                .unwrap();
                assert_ne!(dir.hash(), 0);
                assert!(
                    dir.tables()
                        .unwrap()
                        .scale
                        .iter()
                        .all(|axis| axis.windows(2).all(|pair| pair[0] < pair[1])),
                    "{stock} DIR {i}"
                );
                if positive {
                    assert_eq!(
                        current.base_density().map(f32::to_bits),
                        normal.base_density().map(f32::to_bits)
                    );
                }
                if i >= 1.0 && matches!(stock, "kodak_vision3_50d" | "kodak_verita_200d") {
                    for amount in [1.01, 1.05, 1.10, 1.18, 1.19] {
                        let mut params = super::dir::capture_defaults(true, true);
                        params.amount = amount;
                        let probe = super::dir::Recipe::new(&current, params, 1.0).unwrap();
                        let ordered = probe
                            .tables()
                            .unwrap()
                            .scale
                            .iter()
                            .all(|axis| axis.windows(2).all(|a| a[0] < a[1]));
                        assert!(ordered, "{stock} {amount} {i}");
                        assert!(probe.tables().unwrap().hold.iter().all(|hold| {
                            hold.len() == 4097
                                && hold
                                    .windows(2)
                                    .all(|p| p[0].is_finite() && p[0] <= p[1] && p[1].is_finite())
                        }));
                    }
                }
                assert!(
                    dir.tables()
                        .unwrap()
                        .scale
                        .iter()
                        .all(|axis| axis.len() == 256 && axis.iter().all(|v| v.is_finite()))
                );
                if stock == "fujifilm_provia_100f" && i > 0.0 {
                    for (&before, &after) in
                        normal.log_exposure().iter().zip(current.log_exposure())
                    {
                        let expected =
                            (f64::from(before) - 0.25 * i * std::f64::consts::LOG10_2) as f32;
                        assert_eq!(after.to_bits(), expected.to_bits());
                    }
                } else {
                    assert_eq!(current.log_exposure(), normal.log_exposure());
                }
                assert_eq!(
                    current.base_density().map(f32::is_finite),
                    normal.base_density().map(f32::is_finite)
                );
                assert_eq!(current.minimum_cmy(), normal.minimum_cmy());
                if i == 0. {
                    assert_eq!(current.layers_hash(), normal.layers_hash());
                } else {
                    let layers = current.density_curves_layers().unwrap();
                    for (index, row) in current.authored_curves_cmy().iter().enumerate() {
                        for (ch, &target) in row.iter().enumerate() {
                            let sum = layers.iter().map(|layer| layer[ch][index]).sum::<f32>();
                            assert!((sum - target).abs() <= 4. * f32::EPSILON * target.max(1.));
                            assert!(layers.iter().all(|l| l[ch][index] >= 0.));
                        }
                    }
                    assert_eq!(current.layers_hash(), prepare(i).layers_hash());
                }
                for (j, row) in current.normalized_curves_cmy().iter().enumerate() {
                    for (ch, &value) in row.iter().enumerate() {
                        assert!(value.is_finite() && value >= 0.0);
                        assert!(
                            j == 0
                                || if positive {
                                    value <= current.normalized_curves_cmy()[j - 1][ch]
                                } else {
                                    value >= current.normalized_curves_cmy()[j - 1][ch]
                                },
                            "{stock} exposure {i} {j} {ch}"
                        );
                        assert!(
                            positive || value >= previous.normalized_curves_cmy()[j][ch],
                            "{stock} development {i} {j} {ch}"
                        );
                    }
                }
                previous = current;
            }

            assert_eq!(digest, expected, "{stock}");
        }
    }

    fn processing_rejects_changed_knot(
        root: &std::path::Path,
        stock: &str,
        route: crate::route::ScanRoute,
    ) {
        use super::{Development, Error, Params, Processing};
        use crate::profile::{FilmProfile, test_film_source};
        use std::sync::Arc;

        let bytes = std::fs::read(root.join(format!("{stock}.json"))).unwrap();
        let mut document: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let axis = document["data"]["log_exposure"].as_array_mut().unwrap();
        let original = axis[128].as_f64().unwrap() as f32;
        axis[128] = serde_json::json!(original.next_up());
        let profile = Arc::new(FilmProfile::new(test_film_source(&document).unwrap()).unwrap());
        let axis = profile.tables().interpolation_log_exposure();
        assert_eq!(axis[128], original.next_up(), "{stock}");
        assert!(axis.windows(2).all(|pair| pair[0] < pair[1]), "{stock}");

        let prepare = |stops| {
            Development::with_processing(
                Arc::clone(&profile),
                Params {
                    gamma_factor: 1.0,
                    layers_required: false,
                    requested_route: route,
                },
                Processing::new(stops).unwrap(),
            )
        };
        for zero in [0.0, -0.0] {
            let normal = prepare(zero).unwrap();
            assert_eq!(normal.log_exposure(), axis, "{stock} at {zero}");
        }
        for stops in [-0.5, 0.5] {
            assert_eq!(
                prepare(stops).err(),
                Some(Error::IncompatibleGrid),
                "{stock} at {stops}"
            );
        }
    }

    #[test]
    fn processing_checks_stock_and_grid_only_for_developed_tables() {
        use super::{Development, Params, Processing, Error};
        use crate::profile::{FilmProfile, test_film_source};
        use crate::route::ScanRoute;
        use std::sync::Arc;
        let mut document: serde_json::Value = serde_json::from_slice(include_bytes!(
            "../../../Resources/profiles/kodak_portra_400.json"
        ))
        .unwrap();
        let prepare = |document: &serde_json::Value, stops| {
            let profile = FilmProfile::new(test_film_source(document).unwrap()).unwrap();
            Development::with_processing(
                Arc::new(profile),
                Params {
                    gamma_factor: 1.0,
                    layers_required: false,
                    requested_route: ScanRoute::NegativeDirect,
                },
                Processing::new(stops).unwrap(),
            )
        };
        document["data"]["log_exposure"][0] = serde_json::json!(-3.001);
        assert!(prepare(&document, 0.0).is_ok());
        assert_eq!(
            prepare(&document, -0.5).err(),
            Some(Error::IncompatibleGrid)
        );
        document["info"]["stock"] = serde_json::json!("fujifilm_provia_100f");
        assert_eq!(
            prepare(&document, 0.5).err(),
            Some(Error::IncompatibleStock)
        );
    }
}
