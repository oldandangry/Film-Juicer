//! Safe model and application logic for Film-Juicer.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::print_stdout, clippy::print_stderr)
)]

pub mod route;
pub mod film;
pub mod profile;
pub mod data_io;
pub mod hash;
pub mod assets;
pub mod color;
pub mod illuminant;

pub mod spectral;
pub mod reconstruction;
pub mod exposure;

pub mod gamut;

pub mod effects;

pub mod optics;

pub mod print;
pub mod scanner;

pub mod frame;

pub mod recipe;
pub mod state;

pub mod capture;

#[cfg(test)]
#[path = "../tests/support/capture.rs"]
mod test_capture;
