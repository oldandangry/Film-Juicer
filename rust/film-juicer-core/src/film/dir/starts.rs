//! Initial and turning states for the mirrored DIR recurrence.

use crate::hash;

pub const VERSION: u32 = 1;
const RATE: f64 = 1.2;
const SWING: f64 = 1.42;
const RATIO: f64 = RATE / SWING;
const PLAIN: f64 = 1.0 + RATIO * RATIO;
const PAIR: Complex = Complex(-0.5 * RATIO * RATIO, 0.5 * RATIO);

#[derive(Clone, Copy)]
struct Complex(f64, f64);

impl Complex {
    fn times(self, b: Self) -> Self {
        Self(self.0 * b.0 - self.1 * b.1, self.0 * b.1 + self.1 * b.0)
    }

    fn over(self, b: Self) -> Self {
        let norm = b.0 * b.0 + b.1 * b.1;
        Self(
            (self.0 * b.0 + self.1 * b.1) / norm,
            (self.1 * b.0 - self.0 * b.1) / norm,
        )
    }

    fn conjugate(self) -> Self {
        Self(self.0, -self.1)
    }
}

fn joined(real: f64, pair: Complex, q: f64) -> [f64; 3] {
    let speed = RATE * real + 2.0 * (RATE * pair.0 - SWING * pair.1);
    [real / PLAIN, -speed / q, real + 2.0 * pair.0]
}

pub(super) fn coefficients(sigma_px: f64) -> ([f64; 3], [[f64; 3]; 3]) {
    let q = 0.98711 * sigma_px - 0.96330;
    let size = RATE * RATE + SWING * SWING;
    let divisor = (RATE + q) * (RATE + q) + SWING * SWING;
    let step = [
        RATE / (RATE + q),
        size / divisor,
        (size + 2.0 * RATE * q) / divisor,
    ];
    let rates = [
        Complex(RATE, 0.0),
        Complex(RATE, SWING),
        Complex(RATE, -SWING),
    ];
    let shares = [Complex(PLAIN, 0.0), PAIR, PAIR.conjugate()];
    let mut turn = [[0.0; 3]; 3];
    for column in 0..3 {
        let average = f64::from(column == 0);
        let speed = f64::from(column == 1);
        let place = f64::from(column == 2);
        let real = PLAIN * average;
        let pair = Complex(
            (place - real) / 2.0,
            (RATE * place + q * speed) / (2.0 * SWING),
        );
        let parts = [Complex(real, 0.0), pair, pair.conjugate()];
        let mut responses = [Complex(0.0, 0.0); 2];
        for (i, response) in responses.iter_mut().enumerate() {
            let pole = rates[i];
            let far = Complex(pole.0 + q, pole.1);
            for j in 0..3 {
                let own = pole.times(shares[i]).times(parts[j]);
                let other = rates[j].times(far).times(shares[j].times(parts[i]));
                let both = pole.times(rates[j]);
                let piece = Complex(q * own.0 + other.0, q * own.1 + other.1).over(Complex(
                    both.0 + q * (pole.0 + rates[j].0),
                    both.1 + q * (pole.1 + rates[j].1),
                ));
                response.0 += piece.0;
                response.1 += piece.1;
            }
        }
        for (row, value) in turn.iter_mut().zip(joined(responses[0].0, responses[1], q)) {
            row[column] = value;
        }
    }
    (step, turn)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    Request,
    Size,
    Allocation,
    InvalidResult,
}

#[derive(Clone, Copy, Debug)]
pub struct Request {
    sigma_px: f64,
    width: usize,
    height: usize,
}

impl Request {
    pub fn new(sigma_px: f64, width: i32, height: i32) -> Result<Self, Error> {
        if !sigma_px.is_finite() || sigma_px < 3.0 || width <= 0 || height <= 0 {
            return Err(Error::Request);
        }
        Ok(Self {
            sigma_px,
            width: width as usize,
            height: height as usize,
        })
    }

    pub fn key(self) -> u64 {
        hash::u64s(&[
            u64::from(VERSION),
            self.sigma_px.to_bits(),
            self.width as u64,
            self.height as u64,
        ])
    }

    /// One packed pair, horizontal then vertical, with three doubles per sample.
    pub fn weights(self) -> Result<Vec<[f64; 3]>, Error> {
        let count = self
            .width
            .checked_add(self.height)
            .filter(|&n| n <= isize::MAX as usize / size_of::<[f64; 3]>())
            .ok_or(Error::Size)?;
        let mut weights = Vec::new();
        weights
            .try_reserve_exact(count)
            .map_err(|_| Error::Allocation)?;
        weights.resize(count, [0.0; 3]);
        let q = 0.98711 * self.sigma_px - 0.96330;
        let (rows, columns) = weights.split_at_mut(self.width);
        axis(q, rows);
        axis(q, columns);
        if weights.as_flattened().iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidResult);
        }
        Ok(weights)
    }
}

fn axis(q: f64, output: &mut [[f64; 3]]) {
    let steps = [
        Complex(RATE / (RATE + q), 0.0),
        Complex(RATE, SWING).over(Complex(RATE + q, SWING)),
    ];
    for (i, step) in steps.into_iter().enumerate() {
        // Double the fraction spent instead of rounding 1 - step to one.
        let mut spent = Complex(0.0, 0.0);
        let mut block = step;
        let mut length = 2 * output.len();
        while length > 0 {
            if length % 2 == 1 {
                let overlap = spent.times(block);
                spent.0 += block.0 - overlap.0;
                spent.1 += block.1 - overlap.1;
            }
            let overlap = block.times(block);
            block.0 += block.0 - overlap.0;
            block.1 += block.1 - overlap.1;
            length /= 2;
        }
        // Fold the second half of a period directly into the first.
        // Each slot temporarily holds the real pole and one conjugate pair.
        let mut weight = step.over(spent);
        for sample in output.iter_mut() {
            sample[i] = weight.0;
            if i == 1 {
                sample[2] = weight.1;
            }
            let change = step.times(weight);
            weight.0 -= change.0;
            weight.1 -= change.1;
        }
        for sample in output.iter_mut().rev() {
            sample[i] += weight.0;
            if i == 1 {
                sample[2] += weight.1;
            }
            let change = step.times(weight);
            weight.0 -= change.0;
            weight.1 -= change.1;
        }
    }
    for sample in output {
        *sample = joined(
            PLAIN * sample[0],
            PAIR.times(Complex(sample[1], sample[2])),
            q,
        );
    }
}
