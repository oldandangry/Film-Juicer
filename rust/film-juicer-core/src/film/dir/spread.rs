//! Four fixed slots in mixing order. Sigma is expressed on the executing grid.

use super::starts;
use crate::frame::Domain;
use crate::hash;

#[derive(Clone, Copy, Debug)]
pub struct Input {
    pub active: bool,
    pub diffusion_size_um: f64,
    pub diffusion_tail_um: f64,
    pub diffusion_tail_weight: f64,
    pub film_mm: f64,
    pub render_extent: Domain,
    pub full_frame_extent: Domain,
    pub recipe_hash: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Filter {
    Identity,
    Short,
    Wide,
}

#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub sigma_px: f64,
    pub share: f64,
    pub factor: f32,
    pub reduced: bool,
    pub filter: Filter,
    pub reach: usize,
    pub weights: [f32; 19],
    pub step: [f64; 3],
    pub turn: [[f64; 3]; 3],
}

impl Part {
    fn new(sigma_px: f64, share: f64, reduced: bool, total: &mut f64) -> Self {
        let sigma_px = if reduced { sigma_px / 2.0 } else { sigma_px };
        let mut part = Self {
            sigma_px,
            share,
            factor: 0.0,
            reduced,
            filter: Filter::Identity,
            reach: 0,
            weights: [0.0; 19],
            step: [0.0; 3],
            turn: [[0.0; 3]; 3],
        };
        if share <= 0.0 {
            return part;
        }
        *total += share;
        part.factor = (share / *total) as f32;
        if sigma_px >= 3.0 {
            part.filter = Filter::Wide;
            (part.step, part.turn) = starts::coefficients(sigma_px);
        } else {
            let reach = (3.0 * sigma_px + 0.5) as usize;
            if reach > 0 {
                part.filter = Filter::Short;
                part.reach = reach;
                let weights = &mut part.weights[..=2 * reach];
                let mut sum = 0.0;
                for (i, weight) in weights.iter_mut().enumerate() {
                    let offset = i as f64 - reach as f64;
                    let raw = (-(offset * offset) / (sigma_px * sigma_px * 2.0)).exp();
                    sum += raw;
                    *weight = raw as f32;
                }
                let reciprocal = 1.0 / sum;
                for weight in weights {
                    *weight = (f64::from(*weight) * reciprocal) as f32;
                }
            }
        }
        part
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    PixelSizeUm,
    RenderExtent,
    FullFrameExtent,
    PartialRenderWindow,
    Core,
    Tail,
}

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub extent: Domain,
    pub pixel_size_um: f64,
    pub recipe_hash: u64,
    pub parts: [Part; 4],
}

impl Plan {
    pub fn new(input: Input) -> Result<Option<Self>, Error> {
        if !input.active || input.diffusion_size_um <= 0.0 {
            return Ok(None);
        }
        let extent = input.full_frame_extent;
        if !input.film_mm.is_finite() || input.film_mm <= 0.0 {
            return Err(Error::PixelSizeUm);
        }
        if input.render_extent.width <= 0 || input.render_extent.height <= 0 {
            return Err(Error::RenderExtent);
        }
        if extent.width <= 0 || extent.height <= 0 {
            return Err(Error::FullFrameExtent);
        }
        let pixel_size_um = input.film_mm * 1000.0 / f64::from(extent.width.max(extent.height));
        let core = input.diffusion_size_um / pixel_size_um;
        let weight = input.diffusion_tail_weight;
        if !core.is_finite() || !(0.0..=1.0).contains(&weight) {
            return Err(Error::Core);
        }
        if extent != input.render_extent {
            return Err(Error::PartialRenderWindow);
        }
        let tail = if weight > 0.0 {
            input.diffusion_tail_um
        } else {
            0.0
        };
        if !tail.is_finite() || tail < 0.0 {
            return Err(Error::Tail);
        }
        let even = extent.width >= 8
            && extent.height >= 8
            && extent.width % 2 == 0
            && extent.height % 2 == 0;
        let mut total = 0.0;
        let parts = std::array::from_fn(|slot| {
            if slot == 0 {
                return Part::new(core, 1.0 - weight, false, &mut total);
            }
            let (ratio, height, limit) = [
                (0.5360, 0.1633, 16.0),
                (1.5236, 0.6496, 32.0),
                (2.7684, 0.1870, 32.0),
            ][slot - 1];
            let sigma = tail * ratio / pixel_size_um;
            let share = weight * height / (0.1633 + 0.6496 + 0.1870);
            Part::new(sigma, share, even && sigma >= limit, &mut total)
        });
        Ok(Some(Self {
            extent,
            pixel_size_um,
            recipe_hash: input.recipe_hash,
            parts,
        }))
    }

    pub fn grid(&self, part: &Part) -> [i32; 2] {
        let spacing = if part.reduced { 2 } else { 1 };
        [self.extent.width / spacing, self.extent.height / spacing]
    }

    /// The native descriptor finishes this identity with the scratch roles.
    pub fn hash(&self) -> u64 {
        let mut key = hash::u64s(&[
            u64::from(starts::VERSION),
            self.recipe_hash,
            self.pixel_size_um.to_bits(),
        ]);
        for v in [
            self.extent.x,
            self.extent.y,
            self.extent.width,
            self.extent.height,
        ] {
            hash::update_bytes(&mut key, &v.to_le_bytes());
        }
        for part in self.parts {
            hash::update_bytes(
                &mut key,
                &[
                    u8::from(part.share > 0.0),
                    u8::from(part.reduced),
                    part.filter as u8,
                ],
            );
            hash::update_bytes(&mut key, &part.sigma_px.to_le_bytes());
            hash::update_bytes(&mut key, &part.share.to_le_bytes());
        }
        key
    }
}
