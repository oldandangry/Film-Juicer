//! Callback-local scatter/halation schedules, distinct from the cached GaussianKernel.

use super::{HALATION_MAX_BOUNCES, HALATION_TAIL_COMPONENTS};

#[derive(Clone, Copy, Debug)]
pub struct HalationFrameInput {
    pub scatter_active: bool,
    pub back_reflection_active: bool,
    pub scatter_amount: f32,
    pub scatter_spatial_scale: f32,
    pub halation_spatial_scale: f32,
    pub first_sigma_um: [f32; 3],
    pub total_strength: [f32; 3],
    pub recipe_hash: u64,
    pub scatter_core_um: [f64; 3],
    pub scatter_tail_um: [f64; 3],
    pub scatter_tail_weight: [f32; 3],
    pub bounce_weights: [f32; HALATION_MAX_BOUNCES],
    pub bounce_count: usize,
    pub renormalize: bool,
    pub legacy_scatter: bool,
    pub legacy_reflection: bool,
}

#[cfg(test)]
impl Default for HalationFrameInput {
    fn default() -> Self {
        Self {
            scatter_active: false,
            back_reflection_active: false,
            scatter_amount: 0.0,
            scatter_spatial_scale: 0.0,
            halation_spatial_scale: 0.0,
            first_sigma_um: [0.0; 3],
            total_strength: [0.0; 3],
            recipe_hash: 0,
            scatter_core_um: super::SCATTER_CORE_UM,
            scatter_tail_um: super::SCATTER_TAIL_UM,
            scatter_tail_weight: super::SCATTER_TAIL_WEIGHT.map(|v| v as f32),
            bounce_weights: super::LEGACY_BOUNCE_WEIGHTS,
            bounce_count: 3,
            renormalize: true,
            legacy_scatter: true,
            legacy_reflection: true,
        }
    }
}

impl From<&super::Halation> for HalationFrameInput {
    fn from(recipe: &super::Halation) -> Self {
        Self {
            scatter_active: recipe.scatter_active(),
            back_reflection_active: recipe.back_reflection_active(),
            scatter_amount: recipe.scatter_amount(),
            scatter_spatial_scale: recipe.scatter_spatial_scale(),
            halation_spatial_scale: recipe.halation_spatial_scale(),
            first_sigma_um: *recipe.first_sigma_um(),
            total_strength: *recipe.total_strength(),
            recipe_hash: recipe.hash(),
            scatter_core_um: recipe.scatter_core_um,
            scatter_tail_um: recipe.scatter_tail_um,
            scatter_tail_weight: recipe.scatter_tail_weight,
            bounce_weights: recipe.bounce_weights,
            bounce_count: recipe.bounce_count,
            renormalize: recipe.renormalize,
            legacy_scatter: recipe.legacy_scatter,
            legacy_reflection: recipe.legacy_reflection,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalationGaussianKind {
    Identity,
    FirReflect,
    YvvReplicate,
    YvvReplicateFactored,
    YvvReplicateWide,
}

#[derive(Clone, Copy, Debug)]
pub struct HalationGaussian {
    kind: HalationGaussianKind,
    half_grid: bool,
    radius: i32,
    fir_weights: [f32; 19],
    yvv: [f32; 4],
}

fn direct_coefficients(q: f64) -> [f64; 4] {
    let q2 = q * q;
    let q3 = q2 * q;
    let b0 = 1.57825 + 2.44413 * q + 1.4281 * q2 + 0.422205 * q3;
    let b1 = 2.44413 * q + 2.85619 * q2 + 1.26661 * q3;
    let b2 = -(1.4281 * q2 + 1.26661 * q3);
    let b3 = 0.422205 * q3;
    [1.0 - (b1 + b2 + b3) / b0, b1 / b0, b2 / b0, b3 / b0]
}

// Factor the normalized recurrence into a real pole and a second-order section.
// Check reconstruction in f64 before rounding the factors to f32.
fn factored_coefficients([b, a1, a2, a3]: [f64; 4]) -> Option<[f32; 4]> {
    if ![b, a1, a2, a3].iter().all(|value| value.is_finite()) || b <= 0.0 || a3 <= 0.0 {
        return None;
    }
    let c1 = 3.0 - 2.0 * a1 - a2;
    let c2 = 3.0 - a1;
    let polynomial = |h: f64| ((-h + c2) * h - c1) * h + b;
    if !(polynomial(0.0) > 0.0 && polynomial(1.0) < 0.0) {
        return None;
    }
    let mut low = 0.0;
    let mut high = 1.0;
    for _ in 0..64 {
        let mid = (low + high) * 0.5;
        if polynomial(mid) > 0.0 {
            low = mid;
        } else {
            high = mid;
        }
    }
    let h = (low + high) * 0.5;
    let real_pole = 1.0 - h;
    let t = a3 / real_pole;
    let g = b / h;
    let pair_sum = 1.0 + t - g;
    let reconstructed_a1 = real_pole + pair_sum;
    let reconstructed_a2 = -t - real_pole * pair_sum;
    let reconstructed_a3 = real_pole * t;
    const TOLERANCE: f64 = 2.0e-10;
    if !(h > 0.0
        && h < 1.0
        && t > 0.0
        && t < 1.0
        && g > 0.0
        && g < 2.0 * (1.0 + t)
        && g.is_finite())
        || (reconstructed_a1 - a1).abs() > TOLERANCE
        || (reconstructed_a2 - a2).abs() > TOLERANCE
        || (reconstructed_a3 - a3).abs() > TOLERANCE
    {
        return None;
    }
    let factors = [h as f32, g as f32, t as f32, 0.0];
    if !(factors[0] > 0.0
        && factors[0] < 1.0
        && factors[1] > 0.0
        && factors[1].is_finite()
        && factors[2] > 0.0
        && factors[2] < 1.0
        && f64::from(factors[1]) < 2.0 * (1.0 + f64::from(factors[2])))
    {
        return None;
    }
    Some(factors)
}

impl HalationGaussian {
    const IDENTITY: Self = Self {
        kind: HalationGaussianKind::Identity,
        half_grid: false,
        radius: 0,
        fir_weights: [0.0; 19],
        yvv: [0.0; 4],
    };

    fn new(
        sigma_px: f64,
        field: HalationFrameField,
        channel: usize,
        index: Option<usize>,
        legacy: bool,
    ) -> Result<Self, HalationFrameError> {
        let failed = || HalationFrameError::Gaussian {
            field,
            channel,
            index,
            sigma_px,
        };
        if !sigma_px.is_finite() {
            return Err(failed());
        }
        if sigma_px <= 0.0 {
            return Ok(Self::IDENTITY);
        }
        if sigma_px < 3.0 {
            let radius = (3.0 * sigma_px + 0.5) as i32;
            if radius == 0 {
                return Ok(Self::IDENTITY);
            }
            let count = (2 * radius + 1) as usize;
            let mut weights = [0.0; 19];
            let mut sum = 0.0;
            for (i, weight) in weights.iter_mut().enumerate().take(count) {
                let x = f64::from(i as i32 - radius);
                let value = (-(x * x) / (2.0 * sigma_px * sigma_px)).exp();
                if !value.is_finite() {
                    return Err(failed());
                }
                *weight = value;
                sum += value;
            }
            if !sum.is_finite() || sum <= 0.0 {
                return Err(failed());
            }
            let mut result = Self {
                kind: HalationGaussianKind::FirReflect,
                radius,
                ..Self::IDENTITY
            };
            for (i, weight) in weights.iter().enumerate().take(count) {
                let narrowed = (weight / sum) as f32;
                if !narrowed.is_finite() {
                    return Err(failed());
                }
                result.fir_weights[i] = super::canonical_float(narrowed);
            }
            return Ok(result);
        }

        let q = 0.98711 * sigma_px - 0.96330;
        if sigma_px >= 32.0 {
            // Factor the original cubic in d = q(1 - z^-1) before expansion.
            // Send the loss directly because the complementary feedback can round to one.
            const R: f64 = 1.1668124662637434;
            const U: f64 = 2.215_667_608_581_415;
            const V: f64 = 3.2036964894174847;
            let s = (q + U) * q + V;
            let h = (R / (q + R)) as f32;
            let g = (V / s) as f32;
            let loss = ((q * U + V) / s) as f32;
            if ![h, g, loss].iter().all(|&x| x > 0.0 && x < 1.0) {
                return Err(failed());
            }
            return Ok(Self {
                kind: HalationGaussianKind::YvvReplicateWide,
                yvv: [h, g, loss, 0.0],
                ..Self::IDENTITY
            });
        }
        let coefficients = direct_coefficients(q);
        if !coefficients.iter().all(|v| v.is_finite()) {
            return Err(failed());
        }
        let (kind, yvv) = if legacy {
            (
                HalationGaussianKind::YvvReplicate,
                coefficients.map(|v| v as f32),
            )
        } else {
            (
                HalationGaussianKind::YvvReplicateFactored,
                factored_coefficients(coefficients).ok_or_else(failed)?,
            )
        };
        let result = Self {
            kind,
            yvv,
            ..Self::IDENTITY
        };
        if !result.yvv.iter().all(|v| v.is_finite()) {
            return Err(failed());
        }
        Ok(result)
    }

    pub fn kind(&self) -> HalationGaussianKind {
        self.kind
    }
    pub fn half_grid(&self) -> bool {
        self.half_grid
    }
    pub fn radius(&self) -> i32 {
        self.radius
    }
    pub fn fir_weights(&self) -> &[f32; 19] {
        &self.fir_weights
    }
    pub fn yvv(&self) -> &[f32; 4] {
        &self.yvv
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HalationChannel {
    core: HalationGaussian,
    tail: [HalationGaussian; HALATION_TAIL_COMPONENTS],
    bounce: [HalationGaussian; HALATION_MAX_BOUNCES],
    tail_weight: f32,
    total_strength: f32,
}
impl HalationChannel {
    pub fn core(&self) -> &HalationGaussian {
        &self.core
    }
    pub fn tail(&self) -> &[HalationGaussian; HALATION_TAIL_COMPONENTS] {
        &self.tail
    }
    pub fn bounce(&self) -> &[HalationGaussian; HALATION_MAX_BOUNCES] {
        &self.bounce
    }
    pub fn total_strength(&self) -> f32 {
        self.total_strength
    }
    pub fn tail_weight(&self) -> f32 {
        self.tail_weight
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HalationFrame {
    recipe_hash: u64,
    scatter_amount: f32,
    bounce_weights: [f32; HALATION_MAX_BOUNCES],
    bounce_count: usize,
    renormalize: bool,
    channels: [HalationChannel; 3],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalationFrameField {
    ScatterCore,
    ScatterTail,
    Bounce,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HalationFrameError {
    PixelSize,
    BounceCount,
    Gaussian {
        field: HalationFrameField,
        channel: usize,
        index: Option<usize>,
        sigma_px: f64,
    },
}

impl std::fmt::Display for HalationFrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PixelSize => f.write_str("halation requires a finite, positive pixel size"),
            Self::BounceCount => {
                f.write_str("halation bounce count is outside the supported range")
            }
            Self::Gaussian {
                field,
                channel,
                index,
                sigma_px,
            } => write!(
                f,
                "invalid halation Gaussian field={field:?} channel={channel} index={index:?} sigma_px={sigma_px}"
            ),
        }
    }
}

impl std::error::Error for HalationFrameError {}

// Outside the control range, the new gain can underflow before the original
// cubic overflows. Preserve the first legacy overflow location on that error path.
fn legacy_bounce_error(
    error: HalationFrameError,
    channel: usize,
    slots: std::ops::Range<usize>,
    sigma: impl Fn(usize) -> f64,
) -> HalationFrameError {
    for slot in slots {
        let sigma_px = sigma(slot);
        let q = 0.98711 * sigma_px - 0.96330;
        if !direct_coefficients(q).iter().all(|v| v.is_finite()) {
            return HalationFrameError::Gaussian {
                field: HalationFrameField::Bounce,
                channel,
                index: Some(slot),
                sigma_px,
            };
        }
    }
    error
}

impl HalationFrame {
    /// Resolved scalars do not authenticate recipe provenance or admit CUDA storage.
    pub fn new(
        input: HalationFrameInput,
        pixel_size_um: f32,
        extent: [i32; 2],
    ) -> Result<Option<Self>, HalationFrameError> {
        if input.recipe_hash == 0 {
            return Ok(None);
        }
        if !pixel_size_um.is_finite() || pixel_size_um <= 0.0 {
            return Err(HalationFrameError::PixelSize);
        }
        if input.back_reflection_active && !(1..=HALATION_MAX_BOUNCES).contains(&input.bounce_count)
        {
            return Err(HalationFrameError::BounceCount);
        }
        const SIGMA_RATIOS: [f64; HALATION_TAIL_COMPONENTS] = [0.5360, 1.5236, 2.7684];
        #[expect(
            clippy::approx_constant,
            clippy::excessive_precision,
            reason = "preserve the native f64 bounce literal spellings and exact rounded values"
        )]
        const BOUNCE_MULTIPLIERS: [f64; HALATION_MAX_BOUNCES] = [
            1.0,
            1.4142135623730950488,
            1.7320508075688772935,
            2.0,
            2.23606797749979,
        ];
        let mut result = Self {
            recipe_hash: input.recipe_hash,
            scatter_amount: if input.scatter_active {
                super::canonical_float(input.scatter_amount)
            } else {
                0.0
            },
            bounce_weights: if input.back_reflection_active {
                input.bounce_weights
            } else {
                [0.0; HALATION_MAX_BOUNCES]
            },
            bounce_count: if input.back_reflection_active {
                input.bounce_count
            } else {
                0
            },
            renormalize: input.back_reflection_active && input.renormalize,
            channels: [HalationChannel {
                core: HalationGaussian::IDENTITY,
                tail: [HalationGaussian::IDENTITY; HALATION_TAIL_COMPONENTS],
                bounce: [HalationGaussian::IDENTITY; HALATION_MAX_BOUNCES],
                tail_weight: 0.0,
                total_strength: 0.0,
            }; 3],
        };
        let pixel = f64::from(pixel_size_um);
        // A broad bounce spans at least 7.5 samples on the reduced grid.
        const HALF_GRID_MIN_SIGMA_PX: f64 = 15.0;
        let even_grid = extent.iter().all(|&n| n >= 8 && n % 2 == 0);
        for (channel, output) in result.channels.iter_mut().enumerate() {
            if input.scatter_active {
                let scale = f64::from(input.scatter_spatial_scale);
                output.tail_weight = input.scatter_tail_weight[channel];
                if output.tail_weight != 1.0 {
                    let sigma =
                        super::ordered_max(input.scatter_core_um[channel] * scale / pixel, 1.0e-6);
                    output.core = HalationGaussian::new(
                        sigma,
                        HalationFrameField::ScatterCore,
                        channel,
                        None,
                        input.legacy_scatter,
                    )?;
                }
                for (index, tail) in output
                    .tail
                    .iter_mut()
                    .enumerate()
                    .filter(|_| output.tail_weight != 0.0)
                {
                    let sigma = super::ordered_max(
                        input.scatter_tail_um[channel] * SIGMA_RATIOS[index] * scale / pixel,
                        1.0e-6,
                    );
                    *tail = HalationGaussian::new(
                        sigma,
                        HalationFrameField::ScatterTail,
                        channel,
                        Some(index),
                        input.legacy_scatter,
                    )?;
                }
            }
            output.total_strength = if input.back_reflection_active {
                super::canonical_float(input.total_strength[channel])
            } else {
                0.0
            };
            if input.back_reflection_active
                && (input.legacy_reflection || output.total_strength > 0.0)
            {
                let first_sigma = f64::from(input.first_sigma_um[channel]);
                let scale = f64::from(input.halation_spatial_scale);
                let bounce_sigma = |index: usize| {
                    super::ordered_max(
                        first_sigma * BOUNCE_MULTIPLIERS[index] * scale / pixel,
                        1.0e-6,
                    )
                };
                for (index, bounce) in output.bounce[..result.bounce_count].iter_mut().enumerate() {
                    let sigma = bounce_sigma(index);
                    let half_grid = even_grid
                        && output.total_strength > 0.0
                        && matches!(index, 1 | 2)
                        && sigma >= HALF_GRID_MIN_SIGMA_PX;
                    *bounce = HalationGaussian {
                        half_grid,
                        ..HalationGaussian::new(
                            if half_grid { sigma * 0.5 } else { sigma },
                            HalationFrameField::Bounce,
                            channel,
                            Some(index),
                            input.legacy_reflection,
                        )
                        .map_err(|error| {
                            if input.legacy_reflection {
                                legacy_bounce_error(
                                    error,
                                    channel,
                                    index..result.bounce_count,
                                    bounce_sigma,
                                )
                            } else {
                                error
                            }
                        })?
                    };
                }
            }
        }
        Ok(Some(result))
    }
    pub fn recipe_hash(&self) -> u64 {
        self.recipe_hash
    }
    pub fn scatter_amount(&self) -> f32 {
        self.scatter_amount
    }
    pub fn bounce_weights(&self) -> &[f32; HALATION_MAX_BOUNCES] {
        &self.bounce_weights
    }
    pub fn bounce_count(&self) -> usize {
        self.bounce_count
    }
    pub fn renormalize(&self) -> bool {
        self.renormalize
    }
    pub fn channels(&self) -> &[HalationChannel; 3] {
        &self.channels
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::native_capture;
    use serde_json::{Value, json};

    #[test]
    fn resolved_recipe_copy_does_not_reapply_amount_or_retain_a_borrow() {
        let input = {
            let recipe = super::super::Halation::new(super::super::HalationParams {
                active: true,
                scatter_amount: 0.75,
                scatter_spatial_scale: 1.25,
                halation_amount: 2.0,
                halation_spatial_scale: 0.5,
                first_sigma_um: [65.0, 32.0, 9.0],
                primary_amount: [0.3, 0.0, 0.015],
                shape: super::super::HalationShape::default(),
                legacy_reflection: true,
            })
            .unwrap();
            let input = HalationFrameInput::from(&recipe);
            assert_eq!(input.recipe_hash, recipe.hash());
            assert_eq!(
                input.total_strength.map(f32::to_bits),
                recipe.total_strength().map(f32::to_bits)
            );
            assert_eq!(input.first_sigma_um, *recipe.first_sigma_um());
            input
        };
        let frame = HalationFrame::new(input, 10.0, [8, 8]).unwrap().unwrap();
        assert_eq!(frame.recipe_hash(), input.recipe_hash);
        assert_eq!(
            frame.scatter_amount().to_bits(),
            input.scatter_amount.to_bits()
        );
        for (channel, expected) in frame.channels().iter().zip(input.total_strength) {
            assert_eq!(channel.total_strength().to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn bounce_grids_preserve_physical_width_before_filter_selection() {
        let mut input = HalationFrameInput {
            recipe_hash: 1,
            back_reflection_active: true,
            halation_spatial_scale: 1.0,
            total_strength: [0.05, 0.015, 0.0],
            first_sigma_um: [11.23, 10.0, 40.0],
            scatter_active: true,
            scatter_spatial_scale: 8.0,
            ..Default::default()
        };
        for legacy in [true, false] {
            input.legacy_reflection = legacy;
            let make = |extent| HalationFrame::new(input, 1.0, extent).unwrap().unwrap();
            let frame = make([8, 10]);
            let full = make([7, 10]);
            for (c, channel) in frame.channels().iter().enumerate() {
                let prior = &full.channels()[c];
                assert_eq!(channel.core.yvv, prior.core.yvv);
                for (tail, old) in channel.tail.iter().zip(prior.tail) {
                    assert!(!tail.half_grid);
                    assert_eq!(tail.yvv, old.yvv);
                }
                for (i, filter) in channel.bounce.iter().enumerate() {
                    let reduced = (c == 0 && (1..=2).contains(&i)) || (c == 1 && i == 2);
                    assert_eq!(filter.half_grid, reduced);
                    assert_eq!(filter.kind, prior.bounce[i].kind);
                    if reduced {
                        let sigma =
                            f64::from(input.first_sigma_um[c]) * ((i + 1) as f64).sqrt() * 0.5;
                        let expected = HalationGaussian::new(
                            sigma,
                            HalationFrameField::Bounce,
                            c,
                            Some(i),
                            legacy,
                        )
                        .unwrap();
                        assert_eq!(filter.yvv, expected.yvv);
                        assert_ne!(filter.yvv, prior.bounce[i].yvv);
                    } else {
                        assert_eq!(filter.yvv, prior.bounce[i].yvv);
                    }
                }
            }
            for extent in [[6, 8], [8, 6], [9, 8], [8, 9]] {
                assert!(
                    make(extent)
                        .channels
                        .iter()
                        .all(|c| c.bounce.iter().all(|b| !b.half_grid))
                );
            }
        }
        input.first_sigma_um = [800.0; 3];
        let frame = HalationFrame::new(input, 1.0, [8, 8]).unwrap().unwrap();
        let second = frame.channels()[0].bounce()[1];
        assert!(second.half_grid());
        assert_eq!(second.kind(), HalationGaussianKind::YvvReplicateWide);
        assert_eq!(
            second.yvv,
            wide_words(400.0 * std::f64::consts::SQRT_2).map(f32::from_bits)
        );
    }

    #[test]
    fn bounce_threshold_and_custom_counts_are_per_slot() {
        let threshold = (15.0 / std::f64::consts::SQRT_2) as f32;
        let mut input = HalationFrameInput {
            recipe_hash: 1,
            back_reflection_active: true,
            halation_spatial_scale: 1.0,
            total_strength: [1.0; 3],
            first_sigma_um: [threshold.next_down(), threshold.next_up(), 40.0],
            ..Default::default()
        };
        for count in 1..=5 {
            input.bounce_count = count;
            input.bounce_weights = [0.0; 5];
            input.bounce_weights[..count].fill(1.0 / count as f32);
            let plan = HalationFrame::new(input, 1.0, [8, 8]).unwrap().unwrap();
            assert_eq!(plan.bounce_weights, input.bounce_weights);
            assert!(!plan.channels[0].bounce[1].half_grid);
            assert_eq!(plan.channels[1].bounce[1].half_grid, count >= 2);
            assert_eq!(
                plan.channels[2].bounce.map(|b| b.half_grid),
                [false, count >= 2, count >= 3, false, false]
            );
        }
        input.back_reflection_active = false;
        let inactive = HalationFrame::new(input, 1.0, [8, 8]).unwrap().unwrap();
        assert_eq!(inactive.bounce_count, 0);
        assert!(
            inactive
                .channels
                .iter()
                .all(|c| c.bounce.iter().all(|b| !b.half_grid))
        );
    }

    #[test]
    fn gaussian_identity_has_only_positive_zero_fields() {
        let sigmas = [
            ("negative", -1.0),
            ("negative-zero", -0.0),
            ("positive-zero", 0.0),
            ("small-positive", 1.0e-6),
        ];
        let cases_ids: Vec<_> = IntoIterator::into_iter(sigmas.iter().map(|(id, _)| *id))
            .map(|id| AsRef::<str>::as_ref(&id).to_owned())
            .collect();
        assert!(
            !cases_ids.is_empty(),
            "empty case set: {}",
            "halation-gaussian-identity"
        );
        let cases_count = cases_ids.len();
        let mut cases_remaining = cases_ids
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            cases_remaining.len(),
            cases_count,
            "duplicate case IDs: {}",
            "halation-gaussian-identity"
        );
        for (id, sigma) in sigmas {
            let case = AsRef::<str>::as_ref(&(id)).to_owned();
            let g = HalationGaussian::new(sigma, HalationFrameField::ScatterCore, 0, None, true)
                .unwrap();
            assert_eq!(g.kind(), HalationGaussianKind::Identity);
            assert_eq!(g.radius(), 0);
            assert_eq!(g.fir_weights().map(f32::to_bits), [0; 19]);
            assert_eq!(g.yvv().map(f32::to_bits), [0; 4]);
            assert!(
                cases_remaining.remove(&case),
                "unexpected or repeated comparison: {case}"
            );
        }
        assert!(
            cases_remaining.is_empty(),
            "missing comparisons: {cases_remaining:?}"
        );
    }

    #[test]
    fn advanced_factors_reconstruct_the_original_recurrence() {
        for sigma in [3.0, 8.0, 32.0_f64.next_down()] {
            let gaussian =
                HalationGaussian::new(sigma, HalationFrameField::ScatterCore, 0, None, false)
                    .unwrap();
            assert_eq!(gaussian.kind(), HalationGaussianKind::YvvReplicateFactored);
            let [h, g, t, reserved] = gaussian.yvv().map(f64::from);
            assert!(h > 0.0 && h < 1.0 && g > 0.0 && t > 0.0 && t < 1.0);
            assert!(g < 2.0 * (1.0 + t));
            assert_eq!(reserved.to_bits(), 0);

            let q = 0.98711 * sigma - 0.96330;
            let q2 = q * q;
            let q3 = q2 * q;
            let b0 = 1.57825 + 2.44413 * q + 1.4281 * q2 + 0.422205 * q3;
            let expected = [
                (2.44413 * q + 2.85619 * q2 + 1.26661 * q3) / b0,
                -(1.4281 * q2 + 1.26661 * q3) / b0,
                0.422205 * q3 / b0,
            ];
            let pole = 1.0 - h;
            let pair_sum = 1.0 + t - g;
            let actual = [pole + pair_sum, -t - pole * pair_sum, pole * t];
            for (actual, expected) in actual.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 2.0e-7, "sigma={sigma}");
            }
        }
        for (sigma, expected) in [
            (3.0, [0x3ebcc461, 0x3e8d20e0, 0x3eafdc3e, 0]),
            (8.0, [0x3e138802, 0x3d44ee67, 0x3f38af36, 0]),
        ] {
            let gaussian =
                HalationGaussian::new(sigma, HalationFrameField::Bounce, 2, Some(1), false)
                    .unwrap();
            assert_eq!(gaussian.yvv().map(f32::to_bits), expected);
        }
    }

    #[test]
    fn legacy_yvv_bits_and_advanced_boundaries_are_preserved() {
        let legacy =
            HalationGaussian::new(3.0, HalationFrameField::Bounce, 1, Some(2), true).unwrap();
        assert_eq!(legacy.kind(), HalationGaussianKind::YvvReplicate);
        assert_eq!(
            legacy.yvv().map(f32::to_bits),
            [0x3dd020cf, 0x3fd97dbf, 0xbf824147, 0x3e5e0bd7]
        );
        let below = f64::from_bits(3.0f64.to_bits() - 1);
        assert_eq!(
            HalationGaussian::new(below, HalationFrameField::ScatterTail, 1, Some(2), false)
                .unwrap()
                .kind(),
            HalationGaussianKind::FirReflect
        );
        let above = f64::from_bits(1024.0f64.to_bits() + 1);
        for sigma in [32.0, 64.0, 1024.0, above, 1200.0] {
            for legacy in [true, false] {
                let filter = HalationGaussian::new(
                    sigma,
                    HalationFrameField::ScatterTail,
                    1,
                    Some(2),
                    legacy,
                )
                .unwrap();
                assert_eq!(filter.kind(), HalationGaussianKind::YvvReplicateWide);
                assert_eq!(filter.yvv().map(f32::to_bits), wide_words(sigma));
                assert_eq!(filter.radius(), 0);
                assert_eq!(filter.fir_weights().map(f32::to_bits), [0; 19]);
            }
        }
        assert!(matches!(
            HalationGaussian::new(f64::INFINITY, HalationFrameField::Bounce, 1, Some(2), false),
            Err(HalationFrameError::Gaussian {
                field: HalationFrameField::Bounce,
                channel: 1,
                index: Some(2),
                sigma_px,
            }) if sigma_px.is_infinite()
        ));
        assert!(factored_coefficients([0.0, 0.0, 0.0, 1.0]).is_none());
        assert!(factored_coefficients([1.0, 1.0, 1.0, f64::NAN]).is_none());
        assert!(factored_coefficients([1.0, 0.0, 0.0, 1.0]).is_none());
    }

    // Independent factorization of 1.57825 + 2.44413d + 1.4281d² + 0.422205d³.
    // Newton's method on the real root -r, then polynomial division.
    fn wide_words(sigma: f64) -> [u32; 4] {
        let mut r = 1.0;
        for _ in 0..10 {
            let residual = ((0.422205 * r - 1.4281) * r + 2.44413) * r - 1.57825;
            r -= residual / ((3.0 * 0.422205 * r - 2.8562) * r + 2.44413);
        }
        let u = 1.4281 / 0.422205 - r;
        let v = 1.57825 / (0.422205 * r);
        let q = 0.98711 * sigma - 0.96330;
        let s = (q + u) * q + v;
        [r / (q + r), v / s, (q * u + v) / s, 0.0].map(|x| (x as f32).to_bits())
    }

    #[test]
    fn maximum_tail_preserves_loss_when_feedback_would_round_to_one() {
        let input = HalationFrameInput {
            recipe_hash: 1,
            scatter_active: true,
            legacy_scatter: false,
            scatter_spatial_scale: 2.0,
            scatter_tail_um: [super::super::HALATION_MAX_AUTHORED; 3],
            ..Default::default()
        };
        for (height, words) in [
            (5_592_406, [0x2fa7e520, 0x20818e23, 0x301f6891, 0]),
            (i32::MAX, [0x2b5fdc2c, 0x17e65207, 0x2bd48b6d, 0]),
        ] {
            let pitch = (8000.0 / f64::from(height)) as f32;
            let frame = HalationFrame::new(input, pitch, [4, height])
                .unwrap()
                .unwrap();
            let filter = frame.channels()[0].tail()[2];
            assert_eq!(filter.kind(), HalationGaussianKind::YvvReplicateWide);
            assert_eq!(filter.yvv().map(f32::to_bits), words);
            assert_eq!(1.0_f32 - filter.yvv()[2], 1.0);
        }
    }

    fn input(v: &Value) -> HalationFrameInput {
        let f = |key: &str, i: usize| f32::from_bits(v[key][i].as_u64().unwrap() as u32);
        HalationFrameInput {
            scatter_active: v["scatter_active"].as_bool().unwrap(),
            back_reflection_active: v["back_reflection_active"].as_bool().unwrap(),
            scatter_amount: f("scalars", 0),
            scatter_spatial_scale: f("scalars", 1),
            halation_spatial_scale: f("scalars", 2),
            first_sigma_um: std::array::from_fn(|i| f("first_sigma_um", i)),
            total_strength: std::array::from_fn(|i| f("total_strength", i)),
            recipe_hash: v["recipe_hash"].as_u64().unwrap(),
            ..HalationFrameInput::default()
        }
    }
    fn gaussian(v: &HalationGaussian) -> Value {
        let kind = match v.kind() {
            HalationGaussianKind::Identity => 0,
            HalationGaussianKind::FirReflect => 1,
            HalationGaussianKind::YvvReplicate => 2,
            HalationGaussianKind::YvvReplicateWide => 8,
            HalationGaussianKind::YvvReplicateFactored => {
                panic!("legacy fixture emitted factored YVV")
            }
        };
        json!({"kind":kind,"radius":v.radius(),"weights":v.fir_weights().map(f32::to_bits),"yvv":v.yvv().map(f32::to_bits)})
    }
    fn project(v: &HalationFrame) -> Value {
        json!({"recipe_hash":v.recipe_hash(),"scatter_amount":v.scatter_amount().to_bits(),
            "channels":v.channels().map(|c| json!({"core":gaussian(c.core()),"tail":c.tail().map(|g|gaussian(&g)),
                "bounce":c.bounce()[..3].iter().map(gaussian).collect::<Vec<_>>(),"strength":c.total_strength().to_bits()}))})
    }

    // Retain every original descriptor field except the wide kind and its four words.
    fn wide_descriptor(row: &Value) -> Value {
        let mut expected = row["descriptor"].clone();
        let name = row["input"]["name"].as_str().unwrap();
        let small = name == "pixel-small";
        let product = name.ends_with("/active/3");
        if !small && !product && name != "pixel-one" {
            return expected;
        }
        let pitch = f64::from(f32::from_bits(
            row["input"]["pixel_size_um"].as_u64().unwrap() as u32,
        ));
        let replace = |filter: &mut Value, sigma| {
            assert_eq!(filter["kind"], 2);
            filter["kind"] = json!(8);
            filter["yvv"] = json!(wide_words(sigma));
        };
        for (c, channel) in expected["channels"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            if small {
                replace(&mut channel["core"], [2.2, 2.0, 1.6][c] / pitch);
                for (j, ratio) in [0.536, 1.5236, 2.7684].into_iter().enumerate() {
                    replace(&mut channel["tail"][j], [9.3, 9.7, 9.1][c] * ratio / pitch);
                }
            }
            if small || product || c < 2 {
                let first = if product { 65.0 } else { [65.0, 32.0, 9.0][c] };
                for j in 0..3 {
                    replace(
                        &mut channel["bounce"][j],
                        first * ((j + 1) as f64).sqrt() / pitch,
                    );
                }
            }
        }
        expected
    }

    fn compare_case(row: &Value, checked: &Value) {
        let name = row["input"]["name"].as_str().unwrap();
        let result = HalationFrame::new(
            input(&row["input"]),
            f32::from_bits(row["input"]["pixel_size_um"].as_u64().unwrap() as u32),
            [0, 0], // Zero extent keeps this fixture on the full grid.
        );
        if matches!(name, "pixel-subnormal" | "scatter-scale-max") {
            assert_eq!(row["success"], true);
            assert_eq!(row["present"], true);
            let sigma_px = if name == "pixel-subnormal" {
                2.2 / f64::from(f32::from_bits(1))
            } else {
                2.2 * f64::from(f32::MAX) / 10.0
            };
            assert_eq!(wide_words(sigma_px)[1], 0);
            assert_eq!(
                result.unwrap_err(),
                HalationFrameError::Gaussian {
                    field: HalationFrameField::ScatterCore,
                    channel: 0,
                    index: None,
                    sigma_px,
                }
            );
            return;
        }
        if let Err(error) = result {
            let expected = &checked["cases"][name];
            match error {
                HalationFrameError::BounceCount => {
                    panic!("legacy frame returned an advanced failure: {error:?}")
                }
                HalationFrameError::PixelSize => assert_eq!(expected["reason"], 2),
                HalationFrameError::Gaussian {
                    field,
                    channel,
                    index,
                    sigma_px,
                } => {
                    assert_eq!(expected["reason"], 3);
                    let tag = match field {
                        HalationFrameField::ScatterCore => 2,
                        HalationFrameField::ScatterTail => 3,
                        HalationFrameField::Bounce => 4,
                    };
                    assert_eq!(expected["field"], tag);
                    assert_eq!(expected["channel"], channel);
                    assert_eq!(expected["index"], index.unwrap_or(3));
                    if expected["sigma_nan"].as_bool().unwrap() {
                        assert!(sigma_px.is_nan());
                    } else {
                        assert_eq!(expected["sigma_bits"], sigma_px.to_bits());
                    }
                }
            }
        }
        assert_eq!(row["success"], result.is_ok(), "{name} success");
        let descriptor = result.ok().flatten();
        assert_eq!(row["present"], descriptor.is_some(), "{name} presence");
        let actual = descriptor.as_ref().map_or(Value::Null, project);
        assert_eq!(wide_descriptor(row), actual, "{name} descriptor");
    }

    fn compare_capture(captured: &Value, manifest: &Value, root: &std::path::Path) {
        let inputs = native_capture::read(&root.join("inputs.json"));
        let checked = native_capture::read(&root.join(manifest["checked"].as_str().unwrap()));
        let cases: Vec<_> = inputs["cases"]
            .as_array()
            .unwrap()
            .iter()
            .map(|input| input["name"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(cases.len(), 52);
        assert_eq!(manifest["literal_count"], cases.len());
        let pixel_sizes = inputs["product_pixel_bits"].as_array().unwrap();
        let mut products = Vec::new();
        for route in 0..4 {
            products.push(format!("route/{route}/inactive"));
            products.extend((0..pixel_sizes.len()).map(|i| format!("route/{route}/active/{i}")));
        }
        assert_eq!(products.len(), 20);
        assert_eq!(manifest["product_count"], products.len());

        for (group, mut expected) in [("cases", cases), ("products", products)] {
            let mut compared = Vec::new();
            for row in captured[group].as_array().unwrap() {
                compare_case(row, &checked);
                compared.push(row["input"]["name"].as_str().unwrap());
            }
            expected.sort_unstable();
            compared.sort_unstable();
            assert_eq!(compared, expected, "Halation {group} identities");
            println!(
                "Halation compared {group}: {}",
                serde_json::to_string(&compared).unwrap()
            );
        }

        let mut compared_primitives = Vec::new();
        let mut primitive_differences = 0;
        for (index, primitive) in captured["primitives"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let bits = primitive["argument"].as_u64().unwrap();
            let exp = f64::from_bits(bits).exp().to_bits();
            // Exp differences are diagnostic. Schedule words above remain exact.
            primitive_differences += usize::from(exp != primitive["exp"].as_u64().unwrap());
            compared_primitives.push((index, bits));
        }
        let expected_primitives: Vec<_> = inputs["exp_arguments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|argument| argument.as_u64().unwrap())
            .enumerate()
            .collect();
        assert_eq!(expected_primitives.len(), 12);
        assert_eq!(
            compared_primitives, expected_primitives,
            "Halation primitive identities"
        );
        println!(
            "Halation compared primitives: {}",
            serde_json::to_string(&compared_primitives).unwrap()
        );
        println!("Halation comparison: {primitive_differences} f64 exp differences");
    }

    #[test]
    fn complete_native_capture() {
        let root = native_capture::root("halation-frame");
        let (manifest, captured) = native_capture::load(&root);
        compare_capture(&captured, &manifest, &root);
    }

    #[test]
    #[ignore = "explicit comparison with FJ_HALATION_NATIVE_CAPTURE"]
    fn external_native_capture() {
        let root = native_capture::root("halation-frame");
        let (manifest, _) = native_capture::load(&root);
        let path = std::env::var_os("FJ_HALATION_NATIVE_CAPTURE")
            .expect("provide a complete halation capture");
        let captured = native_capture::read(std::path::Path::new(&path));
        compare_capture(&captured, &manifest, &root);
    }

    #[test]
    #[should_panic(expected = "Halation primitive identities")]
    fn omitted_primitive_is_rejected() {
        let root = native_capture::root("halation-frame");
        let (manifest, mut captured) = native_capture::load(&root);
        captured["primitives"]
            .as_array_mut()
            .unwrap()
            .pop()
            .unwrap();
        compare_capture(&captured, &manifest, &root);
    }

    #[test]
    #[should_panic(expected = "Halation primitive identities")]
    fn wrong_primitive_identity_is_rejected() {
        let root = native_capture::root("halation-frame");
        let (manifest, mut captured) = native_capture::load(&root);
        let primitives = captured["primitives"].as_array_mut().unwrap();
        primitives[0] = primitives[1].clone();
        compare_capture(&captured, &manifest, &root);
    }

    #[test]
    #[should_panic(expected = "Halation primitive identities")]
    fn empty_primitive_sweep_is_rejected() {
        let root = native_capture::root("halation-frame");
        let (manifest, mut captured) = native_capture::load(&root);
        captured["primitives"].as_array_mut().unwrap().clear();
        compare_capture(&captured, &manifest, &root);
    }
}
