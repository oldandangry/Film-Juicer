//! Derive the film without inhibition on a new scale. The densities still
//! belong to the finished development. Only the device applies the holds.

use super::{Development, Error, Polarity, active_hash};
use crate::hash;

const CELLS: usize = 4096;

#[derive(Clone, Copy)]
pub struct Settings {
    pub enabled: bool,
    pub gamma: f64,
    pub amount: f64,
    pub same: f64,
    pub inter: f64,
    /// Rows send, columns receive, in RGB order before the two multipliers.
    pub strengths: [[f64; 3]; 3],
    /// Donor knees for negatives, receiver knees for slides.
    pub knee: [f64; 3],
}

#[derive(Debug, PartialEq)]
pub struct Tables {
    pub shares: [Vec<f32>; 3],
    pub weights: [[f32; 3]; 3],
    pub scale: [Vec<f64>; 3],
    pub hold: [Vec<f64>; 3],
    pub hash: u64,
}

fn storage<T>(count: usize) -> Result<Vec<T>, Error> {
    if count > isize::MAX as usize / size_of::<T>() {
        return Err(Error::Size);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::Allocation)?;
    Ok(values)
}

impl Tables {
    pub fn new(film: &Development, settings: Settings) -> Result<Option<Self>, Error> {
        Self::prepare(
            film.log_exposure(),
            film.normalized_curves_cmy(),
            film.polarity() == Polarity::Positive,
            settings,
        )
    }

    pub(super) fn prepare(
        axis: &[f32],
        densities: &[[f32; 3]],
        slide: bool,
        settings: Settings,
    ) -> Result<Option<Self>, Error> {
        let s = settings;
        if !s.enabled || s.amount <= 0.0 {
            return Ok(None);
        }
        let mut unit = s.strengths;
        for (i, row) in unit.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value *= if i == j { s.same } else { s.inter };
            }
        }
        if !unit.iter().flatten().any(|&v| v > 0.0) {
            return Ok(None);
        }

        // Development may have duplicate knots and infinite endpoints.
        // Active inhibition needs usable spans before computing any slopes.
        for (i, pair) in axis.windows(2).enumerate() {
            let span = f64::from(pair[1]) - f64::from(pair[0]);
            if !span.is_finite() || span <= 0.0 {
                return Err(Error::LogExposure { sample: i + 1 });
            }
        }
        let mut maxima = [0.0_f64; 3];
        for row in densities {
            for (peak, &density) in maxima.iter_mut().zip(row) {
                if !density.is_finite() {
                    return Err(Error::DensityMaximum);
                }
                *peak = peak.max(f64::from(density));
            }
        }
        if maxima.contains(&0.0) {
            return Err(Error::DensityMaximum);
        }

        let mut tables = Self {
            shares: std::array::from_fn(|_| Vec::new()),
            weights: [[0.0; 3]; 3],
            scale: std::array::from_fn(|_| Vec::new()),
            hold: std::array::from_fn(|_| Vec::new()),
            hash: 0,
        };
        let rho = s.knee.map(|k| 1.0 / k);
        let mut peaks = maxima;
        for (i, shares) in tables.shares.iter_mut().enumerate() {
            let maximum = maxima[i];
            let rate = rho[i];
            if !slide {
                peaks[i] = maximum * (1.0 + rate / 2.0) / (1.0 + rate);
            }
            *shares = storage(axis.len())?;
            for row in densities {
                let density = f64::from(row[i]);
                let share = if slide {
                    (maximum - density) / maximum
                } else {
                    let level = density / maximum;
                    (1.0 + rate) * level / (1.0 + rate * level)
                };
                shares.push(share as f32);
            }
        }

        for (j, &rate) in rho.iter().enumerate() {
            let contributions: [f64; 3] = std::array::from_fn(|i| peaks[i] * unit[i][j]);
            let total = contributions[0] + contributions[1] + contributions[2];
            if total > 0.0 {
                for (row, value) in tables.weights.iter_mut().zip(contributions) {
                    row[j] = (value / total) as f32;
                }
            }
            let saturation = if slide { rate } else { 0.0 };
            let strength = s.gamma * s.amount * total * (1.0 + saturation / 2.0);
            let scale = &mut tables.scale[j];
            *scale = storage(axis.len())?;
            scale.extend(axis.iter().copied().map(f64::from));
            let hold = &mut tables.hold[j];
            *hold = storage(CELLS + 1)?;
            hold.resize(CELLS + 1, 0.0);
            if strength == 0.0 {
                continue;
            }

            // Both the envelope and the grey load use the *stored* words.
            let weights = tables.weights.map(|row| f64::from(row[j]));
            let fastest = cell_maxima(axis, &tables.shares, weights, j)?;
            let (slopes, limit) = integrate(hold, &fastest, strength, saturation)?;
            let grey = |index: usize| {
                let [r, g, b] = &tables.shares;
                f64::from(r[index]) * weights[0]
                    + f64::from(g[index]) * weights[1]
                    + f64::from(b[index]) * weights[2]
            };
            derive_scale(axis, scale, grey, hold, &slopes, limit);
        }

        // Key the effective inputs, independent of the platform's expm1.
        let mut identity = hash::u64s(&[4, u64::from(slide), axis.len() as u64]);
        hash::update_resource_f32s(&mut identity, axis);
        hash::update_resource_f32s(&mut identity, densities.as_flattened());
        for v in [s.gamma, s.amount, s.same, s.inter]
            .into_iter()
            .chain(s.strengths.into_iter().flatten())
            .chain(s.knee)
        {
            hash::update_bytes(&mut identity, &v.to_le_bytes());
        }
        #[cfg(any(test, feature = "dir-test-support"))]
        let identity = super::test_support::finish(super::test_support::Finish::Recipe, identity);
        tables.hash = active_hash(identity);
        Ok(Some(tables))
    }
}

// Upper concave hull of one donor's possible (level, rise) pairs. The
// stronger protection applies between layers, not to the receiver itself.
fn outline(axis: &[f32], shares: &[f32], allowance: f64) -> Result<Vec<(f64, f64)>, Error> {
    let count = axis.len();
    let mut points = storage(count.checked_add(2).ok_or(Error::Size)?)?;
    points.push((0.0, 0.0));
    let mut previous = 0.0_f64;
    for (x, y) in axis.windows(2).zip(shares.windows(2)) {
        let level = f64::from(y[0]);
        let rise = (f64::from(y[1]) - level) / (f64::from(x[1]) - f64::from(x[0]));
        points.push((level, previous.max(rise) * allowance));
        previous = rise.max(0.0);
    }
    points.push((f64::from(shares[count - 1]), previous * allowance));
    points.push((1.0, 0.0));
    // Both signs of zero denote one level. Keep the highest rise first
    // without changing the share words used for pixel interpolation.
    points.sort_unstable_by(|a, b| {
        if a.0 == b.0 {
            b.1.total_cmp(&a.1)
        } else {
            a.0.total_cmp(&b.0)
        }
    });
    points.dedup_by(|a, b| a.0 == b.0);
    let mut used = 0;
    for i in 0..points.len() {
        let (x, y) = points[i];
        while used >= 2 {
            let (first, low) = points[used - 2];
            let (middle, high) = points[used - 1];
            if (high - low) * (x - first) > (y - low) * (middle - first) {
                break;
            }
            used -= 1;
        }
        points[used] = (x, y);
        used += 1;
    }
    points.truncate(used);
    Ok(points)
}

fn cell(level: f64) -> usize {
    ((level * CELLS as f64) as usize).min(CELLS - 1)
}

fn cell_maxima(
    axis: &[f32],
    shares: &[Vec<f32>; 3],
    weights: [f64; 3],
    receiver: usize,
) -> Result<Vec<f64>, Error> {
    let mut segments = storage((axis.len() + 1).checked_mul(3).ok_or(Error::Size)?)?;
    let mut initial = 0.0;
    for (i, &weight) in weights.iter().enumerate() {
        if weight == 0.0 {
            continue;
        }
        let hull = outline(axis, &shares[i], if i == receiver { 1.0 } else { 2.0 })?;
        initial += weight * hull[0].1;
        for pair in hull.windows(2) {
            let width = pair[1].0 - pair[0].0;
            segments.push(((pair[1].1 - pair[0].1) / width, weight * width));
        }
    }

    // Highest slope first, then widest segment. Accumulate the change
    // separately so the initial rise is added only once at each vertex.
    segments.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(b.1.total_cmp(&a.1)));
    let mut level = 0.0;
    let mut change = 0.0;
    let mut peaks = storage(CELLS)?;
    peaks.resize(CELLS, 0.0_f64);
    for point in &mut segments {
        level += point.1;
        change += point.0 * point.1;
        *point = (level, initial + change);
        let i = cell(level);
        peaks[i] = peaks[i].max(point.1);
    }
    let mut left = (0.0, initial);
    let mut previous = initial;
    let mut remaining = segments.as_slice();
    for (i, peak) in peaks.iter_mut().enumerate() {
        let edge = (i + 1) as f64 / CELLS as f64;
        while let Some((&point, rest)) = remaining.split_first() {
            if point.0 > edge {
                break;
            }
            left = point;
            remaining = rest;
        }
        let mut height = left.1;
        if edge > left.0
            && let Some(&(x, y)) = remaining.first()
        {
            height += (y - left.1) / (x - left.0) * (edge - left.0);
        }
        *peak = peak.max(previous).max(height);
        previous = height;
    }
    Ok(peaks)
}

fn integrate(
    hold: &mut [f64],
    fastest: &[f64],
    strength: f64,
    saturation: f64,
) -> Result<(Vec<f64>, f64), Error> {
    let mut slopes = storage(CELLS)?;
    let mut limit = 0.0_f64;
    let mut left = 1.0;
    for (i, speed) in fastest.iter().enumerate() {
        let right = 1.0 + saturation * ((i + 1) as f64 / CELLS as f64);
        let slope = strength / (left * right);
        limit = limit.max(slope * speed);
        slopes.push(slope);
        left = right;
    }
    if limit > 1.0 {
        limit = limit.sqrt();
        for (slope, &speed) in slopes.iter_mut().zip(fastest) {
            if speed > 0.0 {
                *slope = slope.min(limit / speed);
            }
        }
    }
    let mut cumulative = 0.0;
    for (sample, slope) in hold[1..].iter_mut().zip(&slopes) {
        cumulative += slope;
        *sample = cumulative / CELLS as f64;
    }
    Ok((slopes, limit))
}

fn derive_scale(
    axis: &[f32],
    scale: &mut [f64],
    grey: impl Fn(usize) -> f64,
    hold: &[f64],
    slopes: &[f64],
    limit: f64,
) {
    let held = |v: f64| {
        let offset = v.clamp(0.0, 1.0) * CELLS as f64;
        let i = cell(v);
        hold[i] + (offset - i as f64) * (hold[i + 1] - hold[i])
    };
    let step = |i: usize| {
        let gap = f64::from(axis[i + 1]) - f64::from(axis[i]);
        let (a, b) = (grey(i), grey(i + 1));
        let load = (held(b) - held(a)) / gap;
        let plain = if load.abs() < 1e-6 {
            1.0 - load / 2.0
        } else {
            load / load.min(700.0).exp_m1()
        };
        let rate = (b - a) / gap;
        let touched = &slopes[cell(a.min(b))..=cell(a.max(b))];
        let lowest = if rate >= 0.0 {
            rate * touched.iter().copied().fold(f64::INFINITY, f64::min)
        } else {
            rate * touched.iter().copied().fold(0.0, f64::max)
        };
        gap * plain.max(limit / 9.0).max(limit - lowest)
    };

    let mut anchor = 0;
    for i in 1..axis.len() {
        if axis[i].abs() < axis[anchor].abs() {
            anchor = i;
        }
    }
    let origin = scale[anchor];
    let mut distance = 0.0;
    for i in (0..anchor).rev() {
        distance += step(i);
        scale[i] = origin - distance;
    }
    distance = 0.0;
    for (i, sample) in scale.iter_mut().enumerate().skip(anchor + 1) {
        distance += step(i - 1);
        *sample = origin + distance;
    }
}
