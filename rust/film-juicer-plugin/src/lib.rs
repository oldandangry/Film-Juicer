//! Film-Juicer's Rust plug-in integration boundary.

#![deny(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::panic,
        clippy::print_stderr,
        clippy::print_stdout,
        clippy::unreachable,
        clippy::unwrap_in_result,
        clippy::unwrap_used
    )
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
