//! Uniform processing on the authored film grid. Density arithmetic is in f64,
//! with deliberate f32 boundaries at the measured or estimated joins.

mod catalogue;
mod exposure_grid;
mod fujifilm_c200;
mod fujifilm_pro_400h;
mod fujifilm_provia_100f;
mod fujifilm_velvia_100;
mod fujifilm_xtra_400;
mod kodak_ektachrome_100;
mod kodak_ektar_100;
mod kodak_gold_200;
mod kodak_portra_160;
mod kodak_portra_400;
mod kodak_portra_800;
mod kodak_ultramax_400;
mod kodak_verita_200d;
mod kodak_vision3_200t;
mod kodak_vision3_250d;
mod kodak_vision3_500t;
mod kodak_vision3_50d;

use std::f64::consts::LOG10_2;

use super::{Error, FilmProfile, Polarity};
use catalogue::{Endpoint, Response, response};

pub(super) fn supported(stock: &str) -> bool {
    response(stock).is_some()
}

#[cfg(test)]
pub(super) fn calibration_hash(stock: &str) -> u64 {
    use crate::hash;

    let mut digest = hash::FNV_OFFSET;
    let mut add = |samples: &[f64]| {
        for sample in samples {
            hash::update_bytes(&mut digest, &sample.to_le_bytes());
        }
    };
    match response(stock).unwrap() {
        Response::Still { shorter, longer } => {
            add(shorter.as_flattened());
            add(longer.as_flattened());
        }
        Response::Motion {
            shorter,
            longer,
            upper,
        } => {
            for endpoint in [shorter, longer, upper] {
                add(endpoint.cmy.as_flattened());
                add(endpoint.minimum);
            }
        }
        Response::Slide {
            anchors,
            d55_offset,
            extra_push_ev,
        } => {
            add(anchors.as_flattened().as_flattened());
            add(&d55_offset);
            add(&[extra_push_ev]);
        }
    }
    digest
}

pub(super) struct Changes {
    pub(super) base: Option<[f32; 81]>,
    pub(super) axis: Option<Vec<f32>>,
}

// The subtraction form on pulls and weighted sum on pushes round differently.
// For the second pull stop, extend the actual binary32 first pull from normal.
enum Interval {
    Pull(f64),
    Push(f64),
    ExtendedPull { first: f64, extension: f64 },
}

impl Interval {
    fn negative(
        stops: f64,
        pull_weight: impl FnOnce(f64) -> f64,
        push_weight: impl FnOnce(f64) -> f64,
    ) -> Self {
        if stops < -1.0 {
            let u = -stops - 1.0;
            Self::ExtendedPull {
                first: pull_weight(-1.0),
                extension: 6.0 * u / (15.0 - u),
            }
        } else if stops < 0.0 {
            Self::Pull(pull_weight(stops))
        } else {
            Self::Push(push_weight(stops))
        }
    }

    fn blend(&self, a: f64, b: f64) -> f32 {
        match *self {
            Self::Pull(1.0) | Self::Push(1.0) => b as f32,
            Self::Pull(w) => (a + w * (b - a)) as f32,
            Self::Push(w) => ((1.0 - w) * a + w * b) as f32,
            Self::ExtendedPull { first, extension } => {
                let y = f64::from(Self::Pull(first).blend(a, b));
                (y + extension * (y - a)) as f32
            }
        }
    }

    fn apply(&self, curves: &mut [[f32; 3]], end: &[[f64; 3]; 256]) {
        for (row, endpoint) in curves.iter_mut().zip(end) {
            for (value, &sample) in row.iter_mut().zip(endpoint) {
                *value = self.blend(f64::from(*value), sample);
            }
        }
    }
}

fn reciprocal(start: f64, time: f64, end: f64) -> f64 {
    (1.0 / start - 1.0 / time) / (1.0 / start - 1.0 / end)
}

fn still(stops: f64) -> Interval {
    Interval::negative(
        stops,
        |p| -p,
        |p| reciprocal(195.0, 195.0 + 30.0 * p, 255.0),
    )
}

fn motion_interval(
    curves: &mut [[f32; 3]],
    minimum: &mut [f32; 81],
    interval: Interval,
    end: &Endpoint,
) -> Result<(), Error> {
    let samples = minimum
        .get_mut(5..5 + end.minimum.len())
        .ok_or(Error::IncompatibleGrid)?;
    for (value, &anchor) in samples.iter_mut().zip(end.minimum) {
        *value = interval.blend(f64::from(*value), anchor);
    }
    interval.apply(curves, end.cmy);
    Ok(())
}

type SlideTable = [[f32; 3]; 256];

fn sample<T: Copy + Into<f64>>(axis: &[f32; 256], rows: &[[T; 3]; 256], x: f64, ch: usize) -> f64 {
    let hi = axis.partition_point(|&v| f64::from(v) < x);
    if hi == 0 || hi == rows.len() {
        return rows[hi.min(rows.len() - 1)][ch].into();
    }
    let lo = hi - 1;
    let origin = f64::from(axis[lo]);
    let left = rows[lo][ch].into();
    let right = rows[hi][ch].into();
    let slope = (right - left) / (f64::from(axis[hi]) - origin);
    left + slope * (x - origin)
}

fn slide(
    curves: &mut SlideTable,
    axis: &[f32; 256],
    anchors: &[[[f64; 3]; 256]; 4],
    d55_offset: [f64; 3],
    stops: f64,
) {
    if stops < -1.0 {
        let u = -stops - 1.0;
        for (row, &x) in curves.iter_mut().zip(axis) {
            let exposure = f64::from(x) - u * LOG10_2;
            for (ch, value) in row.iter_mut().enumerate() {
                let grey = d55_offset[ch] + LOG10_2;
                let at = grey + (exposure - grey) / (1.0 + 0.035 * u);
                *value = sample(axis, &anchors[0], at, ch) as f32;
            }
        }
        return;
    }
    let (a, b, start, end) = if stops < -0.5 {
        (-0.5, -1.0, Some(&anchors[1]), &anchors[0])
    } else if stops < 0.0 {
        (0.0, -0.5, None, &anchors[1])
    } else if stops <= 1.0 {
        (0.0, 1.0, None, &anchors[2])
    } else {
        (1.0, 2.0, Some(&anchors[2]), &anchors[3])
    };
    if stops == b {
        for (row, anchor) in curves.iter_mut().zip(end) {
            *row = anchor.map(|density| density as f32);
        }
        return;
    }
    // Translated reads from the prepared normal can reach rows already written.
    let normal = *curves;
    let weight = (stops - a) / (b - a);
    let interval = if stops < 0.0 {
        Interval::Pull(weight)
    } else {
        Interval::Push(weight)
    };
    let extent = (b - a) * LOG10_2;
    for (row, &position) in curves.iter_mut().zip(axis) {
        let x = f64::from(position) + (stops - a) * LOG10_2;
        for (ch, value) in row.iter_mut().enumerate() {
            let first = match start {
                Some(anchor) => sample(axis, anchor, x, ch),
                None => sample(axis, &normal, x, ch),
            };
            *value = interval.blend(first, sample(axis, end, x - extent, ch));
        }
    }
}

pub(super) fn resolve(
    profile: &FilmProfile,
    stops: f64,
    curves: &mut [[f32; 3]],
) -> Result<Changes, Error> {
    let model = response(profile.info().stock()).ok_or(Error::IncompatibleStock)?;
    if (profile.info().polarity() == Polarity::Positive) != matches!(model, Response::Slide { .. })
    {
        return Err(Error::IncompatibleStock);
    }
    let axis = &exposure_grid::LOG_EXPOSURE;
    if profile.tables().interpolation_log_exposure() != axis || curves.len() != axis.len() {
        return Err(Error::IncompatibleGrid);
    }
    let mut changes = Changes {
        base: None,
        axis: None,
    };
    match model {
        Response::Still { shorter, longer } => {
            still(stops).apply(curves, if stops < 0.0 { shorter } else { longer });
        }
        Response::Motion {
            shorter,
            longer,
            upper,
        } => {
            let mut base = *profile.tables().base_density();
            if stops > 1.0 {
                // Both lower anchors are the actual f32 values at 220 seconds.
                motion_interval(curves, &mut base, Interval::Push(1.0), &longer)?;
                let w = reciprocal(220.0, 220.0 + 60.0 * (stops - 1.0), 280.0);
                motion_interval(curves, &mut base, Interval::Push(w), &upper)?;
            } else {
                let interval = Interval::negative(
                    stops,
                    |p| reciprocal(180.0, 180.0 + 30.0 * p, 140.0),
                    |p| reciprocal(180.0, 180.0 + 40.0 * p, 220.0),
                );
                motion_interval(
                    curves,
                    &mut base,
                    interval,
                    if stops < 0.0 { &shorter } else { &longer },
                )?;
            }
            changes.base = Some(base);
        }
        Response::Slide {
            anchors,
            d55_offset,
            extra_push_ev,
        } => {
            slide(
                curves.try_into().map_err(|_| Error::IncompatibleGrid)?,
                axis,
                anchors,
                d55_offset,
                stops,
            );
            // Placement is a coordinate change after dye interpolation, before gamma.
            if extra_push_ev != 0.0 && stops > 0.0 {
                let shift = extra_push_ev * stops * LOG10_2;
                let mut translated = Vec::new();
                translated
                    .try_reserve_exact(axis.len())
                    .map_err(|_| Error::Allocation)?;
                translated.extend(axis.iter().map(|&x| (f64::from(x) - shift) as f32));
                changes.axis = Some(translated);
            }
        }
    }
    Ok(changes)
}
