//! Film-Juicer's Rust plug-in integration boundary.

#![deny(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::print_stdout, clippy::print_stderr)
)]

mod asset_noise;
mod cuda;
mod instance;
mod ofx;
#[expect(
    unsafe_code,
    reason = "the OS edge resolves the loaded module and reads the native clock"
)]
mod platform;
mod runtime;
mod submission;
