//! Derive the uninhibited film scale from the finished development in RGB order.

mod compounding;
pub mod spread;
pub mod starts;
#[cfg(test)]
mod activation_tests;
#[cfg(test)]
mod rounding_tests;

use std::fmt;
use crate::profile::Polarity;
use super::Development;
use compounding::{Settings, Tables};

#[derive(Clone, Copy)]
pub struct Params {
    pub active: bool,
    pub amount: f64,
    pub inhibition_same_layer: f64,
    pub inhibition_interlayer: f64,
    pub diffusion_size_um: f64,
    pub diffusion_tail_um: f64,
    pub diffusion_tail_weight: f64,
    pub gamma_use_stock: bool,
    pub gamma_same_layer_rgb: [f64; 3],
    pub gamma_interlayer_r_to_gb: [f64; 2],
    pub gamma_interlayer_g_to_rb: [f64; 2],
    pub gamma_interlayer_b_to_rg: [f64; 2],
    pub langmuir_donor_k_rgb: [f64; 3],
    pub langmuir_receiver_k_rgb: [f64; 3],
}

#[derive(Debug)]
pub enum Error {
    LogExposure { sample: usize },
    DensityMaximum,
    Size,
    Allocation,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LogExposure { sample } => write!(
                f,
                "DIR log_exposure requires strictly_increasing finite span sample={sample}"
            ),
            Self::DensityMaximum => {
                f.write_str("DIR density maximum requires finite positive result")
            }
            Self::Size => f.write_str("DIR table exceeds addressable storage"),
            Self::Allocation => f.write_str("DIR table reservation failed"),
        }
    }
}
impl std::error::Error for Error {}

// Zero denotes inactivity and submission reserves one for a missing digest.
fn active_hash(raw: u64) -> u64 {
    match raw {
        0 => 2,
        1 => 3,
        _ => raw,
    }
}

#[cfg(any(test, feature = "dir-test-support"))]
#[doc(hidden)]
pub mod test_support {
    use std::cell::Cell;

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum Finish {
        Recipe,
    }

    thread_local! {
        static FORCED: Cell<Option<(Finish, u64)>> = const { Cell::new(None) };
    }

    pub fn force<T>(site: Finish, raw: u64, build: impl FnOnce() -> T) -> T {
        assert!(FORCED.replace(Some((site, raw))).is_none());
        let result = build();
        assert!(FORCED.take().is_none(), "DIR finish was not reached");
        result
    }

    pub(super) fn finish(site: Finish, hash: u64) -> u64 {
        if let Some((target, raw)) = FORCED.get()
            && target == site
        {
            FORCED.set(None);
            return raw;
        }
        hash
    }
}

pub struct Recipe {
    tables: Option<Tables>,
    diffusion_size_um: f64,
    diffusion_tail_um: f64,
    diffusion_tail_weight: f64,
}

impl Recipe {
    pub fn new(development: &Development, params: Params, gamma: f64) -> Result<Self, Error> {
        let defaults = development.profile.processing_defaults();
        let (same, red, green, blue) = if params.gamma_use_stock {
            (
                defaults.gamma_samelayer_rgb,
                defaults.gamma_interlayer_r_to_gb,
                defaults.gamma_interlayer_g_to_rb,
                defaults.gamma_interlayer_b_to_rg,
            )
        } else {
            (
                params.gamma_same_layer_rgb,
                params.gamma_interlayer_r_to_gb,
                params.gamma_interlayer_g_to_rb,
                params.gamma_interlayer_b_to_rg,
            )
        };

        let settings = Settings {
            enabled: params.active,
            amount: params.amount,
            gamma,
            same: params.inhibition_same_layer,
            inter: params.inhibition_interlayer,
            strengths: [
                [same[0], red[0], red[1]],
                [green[0], same[1], green[1]],
                [blue[0], blue[1], same[2]],
            ],
            knee: if development.polarity() == Polarity::Positive {
                params.langmuir_receiver_k_rgb
            } else {
                params.langmuir_donor_k_rgb
            },
        };
        let tables = Tables::new(development, settings)?;
        let core = if tables.is_some() {
            params.diffusion_size_um
        } else {
            0.0
        };
        let weight = if core > 0.0 {
            params.diffusion_tail_weight
        } else {
            0.0
        };
        Ok(Self {
            tables,
            diffusion_size_um: core,
            diffusion_tail_weight: weight,
            diffusion_tail_um: if weight > 0.0 {
                params.diffusion_tail_um
            } else {
                0.0
            },
        })
    }

    pub fn active(&self) -> bool {
        self.tables.is_some()
    }
    pub fn tables(&self) -> Option<&Tables> {
        self.tables.as_ref()
    }
    pub fn hash(&self) -> u64 {
        self.tables.as_ref().map_or(0, |tables| tables.hash)
    }
    pub fn diffusion_size_um(&self) -> f64 {
        self.diffusion_size_um
    }
    pub fn diffusion_tail_um(&self) -> f64 {
        self.diffusion_tail_um
    }
    pub fn diffusion_tail_weight(&self) -> f64 {
        self.diffusion_tail_weight
    }
}

pub fn capture_defaults(active: bool, gamma_use_stock: bool) -> Params {
    Params {
        active,
        gamma_use_stock,
        amount: 1.0,
        inhibition_same_layer: 1.0,
        inhibition_interlayer: 1.0,
        diffusion_size_um: 20.0,
        diffusion_tail_um: 200.0,
        diffusion_tail_weight: 0.03,
        gamma_same_layer_rgb: [0.341, 0.324, 0.273],
        gamma_interlayer_r_to_gb: [0.355, 0.305],
        gamma_interlayer_g_to_rb: [0.154, 0.358],
        gamma_interlayer_b_to_rg: [0.171, 0.225],
        langmuir_donor_k_rgb: [1.0; 3],
        langmuir_receiver_k_rgb: [1.0; 3],
    }
}

#[derive(Clone, Copy)]
pub enum DirField {
    Amount,
    InhibitionSame,
    InhibitionInter,
    DiffusionCoreUm,
    GammaSame,
    GammaRToGb,
    GammaGToRb,
    GammaBToRg,
    ReceiverK,
    DonorK,
    DiffusionTailWeight,
    DiffusionTailUm,
}
impl DirField {
    pub fn checked(self, raw: f64) -> Result<f64, &'static str> {
        let (min, max, range_error) = match self {
            Self::Amount => (
                0.0,
                2.0,
                "InvalidSnapshotControls component=dir field=amount requirement=finite_supported_range",
            ),
            Self::InhibitionSame => (
                0.0,
                2.0,
                "InvalidSnapshotControls component=dir field=inhibition_same requirement=finite_supported_range",
            ),
            Self::InhibitionInter => (
                0.0,
                2.0,
                "InvalidSnapshotControls component=dir field=inhibition_inter requirement=finite_supported_range",
            ),
            Self::DiffusionCoreUm => (
                0.0,
                200.0,
                "InvalidSnapshotControls component=dir field=diffusion_core_um requirement=finite_supported_range",
            ),
            Self::GammaSame => (
                0.0,
                4.0,
                "InvalidSnapshotControls component=dir field=gamma_same requirement=finite_supported_range",
            ),
            Self::GammaRToGb => (
                0.0,
                4.0,
                "InvalidSnapshotControls component=dir field=gamma_r_to_gb requirement=finite_supported_range",
            ),
            Self::GammaGToRb => (
                0.0,
                4.0,
                "InvalidSnapshotControls component=dir field=gamma_g_to_rb requirement=finite_supported_range",
            ),
            Self::GammaBToRg => (
                0.0,
                4.0,
                "InvalidSnapshotControls component=dir field=gamma_b_to_rg requirement=finite_supported_range",
            ),
            Self::ReceiverK => (
                0.1,
                f64::from(f32::MAX),
                "InvalidSnapshotControls component=dir field=receiver_k requirement=finite_supported_range",
            ),
            Self::DonorK => (
                0.1,
                f64::from(f32::MAX),
                "InvalidSnapshotControls component=dir field=donor_k requirement=finite_supported_range",
            ),
            Self::DiffusionTailWeight => (
                0.0,
                1.0,
                "InvalidSnapshotControls component=dir field=diffusion_tail_weight requirement=finite_supported_range",
            ),
            Self::DiffusionTailUm => (
                0.0,
                f64::from(f32::MAX),
                "InvalidSnapshotControls component=dir field=diffusion_tail_um requirement=finite_supported_range",
            ),
        };
        if !raw.is_finite() || raw < min || raw > max {
            return Err(range_error);
        }
        Ok(raw)
    }
}

#[cfg(test)]
mod tests;
