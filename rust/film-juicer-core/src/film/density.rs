//! Capture-film scanner/enlarger bounds and the spektrafilm grain minimum.

use std::fmt;

use crate::hash;
use crate::profile::Polarity;
use crate::route::ScanRoute;
use super::Development;
pub(crate) mod grain_v2;

#[derive(Clone, Copy, Debug)]
pub struct Minimum {
    cmy: [f32; 3],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Source {
    DirectFilm,
    EnlargerFilm,
}

#[derive(Debug)]
pub enum Error {
    Minimum,
    Span { channel: usize },
    FilmNormalization,
    FilmProjectionSpan,
    FilmSpectralRange,
    ZeroIdentity,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Minimum => f.write_str("film grain minimum requires finite nonnegative CMY"),
            Self::Span { channel } => write!(
                f,
                "film density span requires finite positive result channel={channel}"
            ),
            Self::FilmNormalization => {
                f.write_str("Grain v2 normalization falls outside the bank density certificate")
            }
            Self::FilmProjectionSpan => {
                f.write_str("Grain v2 projection requires a finite CMY span within 64 D")
            }
            Self::FilmSpectralRange => {
                f.write_str("Grain v2 exceeds the scanner and enlarger transmission range")
            }
            Self::ZeroIdentity => f.write_str("film density bounds identity is zero"),
        }
    }
}
impl std::error::Error for Error {}

impl Minimum {
    pub fn new(cmy: [f32; 3]) -> Result<Self, Error> {
        if cmy.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(Error::Minimum);
        }
        Ok(Self {
            cmy: cmy.map(|v| v.clamp(0.0, 1.0)),
        })
    }

    pub fn cmy(&self) -> &[f32; 3] {
        &self.cmy
    }
}

pub struct Bounds {
    route: ScanRoute,
    polarity: Polarity,
    source: Source,
    minimum_cmy: [f32; 3],
    maximum_cmy: [f32; 3],
    inv_span_cmy: [f32; 3],
    authored_minimum_cmy: [f32; 3],
    authored_maximum_cmy: [f32; 3],
    hash: u64,
    grain_transmission_cap: Option<[f64; 81]>,
}

impl Bounds {
    pub fn new(development: &Development, minimum: &Minimum) -> Result<Self, Error> {
        Self::from_range(
            development,
            minimum.cmy.map(|v| -v),
            *development.maximum_cmy(),
        )
    }
    pub(crate) fn grain_v2(development: &Development, allowances: [f32; 2]) -> Result<Self, Error> {
        let [lower, upper] = allowances;
        let maximum_cmy = Self::grain_v2_clean_maximum(development).map(|d| (d + upper).next_up());
        Self::checked_grain_v2(development, [lower; 3], maximum_cmy, false)
    }
    pub(crate) fn for_grain_v2(
        development: &Development,
        bank: &crate::assets::GrainV2Bank,
        table: &crate::assets::GrainV2Table,
        gain: f32,
        chroma_fraction: f32,
    ) -> Result<Self, Error> {
        let allowances = grain_v2::allowances(bank, table, gain).ok_or(Error::FilmNormalization)?;
        // Preserve the admitted Grain v2 box. Where that
        // enclosure exceeds a safeguard, test the more precise certificate.
        let original = Self::grain_v2(development, allowances);
        if matches!(
            original,
            Err(Error::FilmProjectionSpan | Error::FilmSpectralRange)
        ) {
            if let Some([lo, hi]) = grain_v2::density_range(
                bank,
                table,
                gain,
                chroma_fraction,
                Self::grain_v2_clean_maximum(development),
            ) {
                let allow_route_check = bank.stock() == crate::assets::GrainV2Stock::Portra400;
                return Self::checked_grain_v2(development, lo, hi, allow_route_check);
            }
            if let Some(allowances) = grain_v2::periodic_allowances(bank.stock(), table, gain) {
                return Self::grain_v2(development, allowances);
            }
        }
        original
    }
    pub(crate) fn grain_v2_clean_maximum(development: &Development) -> [f32; 3] {
        // Development samples its normalized knots with capped linear
        // interpolation. Thinning by a factor in [0, 1] stays inside this
        // interval because it contains zero.
        std::array::from_fn(|channel| {
            let maximum = development.maximum_cmy()[channel];
            let minimum = development.minimum_cmy()[channel];
            maximum.max(maximum - minimum)
        })
    }
    fn checked_grain_v2(
        development: &Development,
        minimum_cmy: [f32; 3],
        maximum_cmy: [f32; 3],
        allow_route_check: bool,
    ) -> Result<Self, Error> {
        let lower = minimum_cmy.into_iter().fold(0.0, f32::min);
        let upper = maximum_cmy.into_iter().fold(0.0, f32::max);
        if !(0.0..=64.0).contains(&(f64::from(upper) - f64::from(lower))) {
            return Err(Error::FilmProjectionSpan);
        }
        let mut bounds = Self::from_range(development, minimum_cmy, maximum_cmy)?;
        let lo = bounds.minimum_cmy.map(f64::from);
        let hi = bounds.maximum_cmy.map(f64::from);
        let tables = development.profile().tables();
        if let Err(error) =
            check_spectral_floor(lo, hi, tables.channel_density(), development.base_density())
        {
            if !allow_route_check {
                return Err(error);
            }
            // Both prepared route owners must check these bounds against
            // the actual spectral multipliers before publishing a frame.
            bounds.grain_transmission_cap = Some(grain_transmission_cap(
                lo,
                hi,
                tables.channel_density(),
                development.base_density(),
            )?);
        }
        Ok(bounds)
    }

    fn from_range(
        development: &Development,
        minimum_cmy: [f32; 3],
        maximum_cmy: [f32; 3],
    ) -> Result<Self, Error> {
        let route = development.route();
        let source = match route {
            ScanRoute::NegativeDirect | ScanRoute::PositiveDirect => Source::DirectFilm,
            ScanRoute::NegativePrint | ScanRoute::PositivePrint => Source::EnlargerFilm,
        };
        let mut inv_span_cmy = [0.0; 3];
        for channel in 0..3 {
            let span = maximum_cmy[channel] - minimum_cmy[channel];
            if !span.is_finite() || span <= 0.0 {
                return Err(Error::Span { channel });
            }
            inv_span_cmy[channel] = 1.0 / span;
        }
        let mut result = Self {
            route,
            polarity: development.polarity(),
            source,
            minimum_cmy,
            maximum_cmy,
            inv_span_cmy,
            authored_minimum_cmy: *development.minimum_cmy(),
            authored_maximum_cmy: *development.maximum_cmy(),
            hash: hash::FNV_OFFSET,
            grain_transmission_cap: None,
        };
        let route_tag = match route {
            ScanRoute::NegativeDirect => 0,
            ScanRoute::NegativePrint => 1,
            ScanRoute::PositiveDirect => 2,
            ScanRoute::PositivePrint => 3,
        };
        let polarity_tag = match result.polarity {
            Polarity::Negative => 0,
            Polarity::Positive => 1,
        };
        let source_tag = match source {
            Source::DirectFilm => 0,
            Source::EnlargerFilm => 1,
        };
        hash::update_bytes(&mut result.hash, &[route_tag, 0, polarity_tag, source_tag]);
        for values in [
            &result.minimum_cmy,
            &result.maximum_cmy,
            &result.inv_span_cmy,
            &result.authored_minimum_cmy,
            &result.authored_maximum_cmy,
        ] {
            for value in values {
                hash::update_bytes(&mut result.hash, &value.to_bits().to_le_bytes());
            }
        }
        if result.hash == 0 {
            return Err(Error::ZeroIdentity);
        }
        Ok(result)
    }

    pub fn route(&self) -> ScanRoute {
        self.route
    }
    pub fn polarity(&self) -> Polarity {
        self.polarity
    }
    pub fn source(&self) -> Source {
        self.source
    }
    pub fn minimum_cmy(&self) -> &[f32; 3] {
        &self.minimum_cmy
    }
    pub fn maximum_cmy(&self) -> &[f32; 3] {
        &self.maximum_cmy
    }
    pub fn inv_span_cmy(&self) -> &[f32; 3] {
        &self.inv_span_cmy
    }
    pub fn authored_minimum_cmy(&self) -> &[f32; 3] {
        &self.authored_minimum_cmy
    }
    pub fn authored_maximum_cmy(&self) -> &[f32; 3] {
        &self.authored_maximum_cmy
    }
    pub fn hash(&self) -> u64 {
        self.hash
    }

    pub(crate) fn grain_transmission_cap(&self) -> Option<&[f64; 81]> {
        self.grain_transmission_cap.as_ref()
    }
}

// Up to 81 spectral terms and their subsequent Float32 scaling steps.
pub(crate) const GRAIN_FLOAT_HEADROOM: f64 = 1.0 + 128.0 * f32::EPSILON as f64;

pub(crate) fn check_grain_float(value: f64) -> Result<(), Error> {
    const LIMIT: f64 = f32::MAX as f64 / GRAIN_FLOAT_HEADROOM;
    if !(0.0..=LIMIT).contains(&value) {
        return Err(Error::FilmSpectralRange);
    }
    Ok(())
}

fn grain_transmission_cap(
    lo: [f64; 3],
    hi: [f64; 3],
    dyes: &[[f32; 3]; 81],
    baseline: &[f32; 81],
) -> Result<[f64; 81], Error> {
    let mut cap = [0.0; 81];
    for ((value, dyes), &base) in cap.iter_mut().zip(dyes).zip(baseline) {
        if base.is_nan() || dyes.iter().any(|dye| dye.is_nan()) {
            continue;
        }
        let mut density = f64::from(base);
        let mut magnitude = density.abs();
        let mut coefficient = 0.0;
        for (k, &dye) in dyes.iter().enumerate() {
            let dye = f64::from(dye);
            density += dye * if dye >= 0.0 { lo[k] } else { hi[k] };
            coefficient += dye.abs();
            magnitude += dye.abs() * lo[k].abs().max(hi[k].abs());
        }
        check_grain_float(magnitude)?;
        // Include reconstruction of the correction node, the signed dot
        // product, and the Float32 multiplier in the enlarger's exp2.
        let pad = 0.00002 * coefficient + 16.0 * f64::from(f32::EPSILON) * magnitude;
        *value = 10.0_f64.powf(pad - density);
        check_grain_float(*value)?;
    }
    Ok(cap)
}
fn check_spectral_floor(
    lo: [f64; 3],
    hi: [f64; 3],
    dyes: &[[f32; 3]],
    baseline: &[f32],
) -> Result<(), Error> {
    for (&dyes, &base) in dyes.iter().zip(baseline) {
        // Signed coefficients select the brightest corner of the reachable box.
        let [c, m, y] = std::array::from_fn(|k| if dyes[k] >= 0.0 { lo[k] } else { hi[k] });
        let density = c * f64::from(dyes[0])
            + m * f64::from(dyes[1])
            + y * f64::from(dyes[2])
            + f64::from(base);
        if density < -30.0 {
            return Err(Error::FilmSpectralRange);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{assets::Assets, film};

    #[test]
    fn film_spectral_floor_covers_the_evaluated_upper_node() {
        let assets =
            Assets::new(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let film = assets.film("kodak_portra_400").unwrap();
        let dyes = [[-1.0, 0.0, 0.0]];
        let baseline = [-5.0];
        for route in [ScanRoute::NegativeDirect, ScanRoute::NegativePrint] {
            let development = Development::new(
                film.clone(),
                film::Params {
                    gamma_factor: 1.0,
                    layers_required: false,
                    requested_route: route,
                },
            )
            .unwrap();
            let bounds = Bounds::from_range(&development, [0.0; 3], [25.0, 4.0, 3.0]).unwrap();
            assert!(check_spectral_floor([0.0; 3], [25.0, 4.0, 3.0], &dyes, &baseline).is_ok());
            let lo = bounds.minimum_cmy.map(f64::from);
            let hi = bounds.maximum_cmy.map(f64::from);
            let result = check_spectral_floor(lo, hi, &dyes, &baseline);
            assert_eq!(hi[0], 25.0);
            assert!(result.is_ok());
            assert!(matches!(
                check_spectral_floor(lo, hi, &dyes, &[baseline[0].next_down()]),
                Err(Error::FilmSpectralRange)
            ));
        }
    }
}
