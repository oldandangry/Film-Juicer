//! CUDA status values, foreign declarations and their bounded ABI evidence.

use std::fmt::{self, Write};

#[expect(
    unsafe_code,
    dead_code,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    reason = "bindgen emits foreign declarations and layout assertions with generated lint attributes, and ABI tests exercise the generated records"
)]
pub(super) mod sys;

#[expect(
    unsafe_code,
    reason = "the held-render edge admits foreign storage and dispatches synchronous scoped callbacks"
)]
pub(crate) mod edge;

#[expect(
    unsafe_code,
    reason = "the cold DIR callback projects into render-local backing"
)]
mod dir_boundary;
mod dir_frame;
mod effects_frame;
mod effects_projection;
mod geometry;
mod grain_frame;
#[expect(
    unsafe_code,
    reason = "Gaussian callback projection validates call-local foreign records"
)]
mod optics;

#[cfg(test)]
mod abi_tests;

mod frame;
#[cfg(test)]
pub(crate) fn projected_grain_v2(
    state: &film_juicer_core::recipe::RenderState,
    raw: &sys::FjFrame,
) -> Option<sys::FjFilmGrain> {
    frame::grain_v2(state, raw).unwrap_or_else(|_| panic!("Film ABI projection failed"))
}
mod frame_policy;
pub(crate) const GRAIN_V2_TIME_RANGE: std::ops::RangeInclusive<f64> = -1_000_000.0..=1_000_000.0;
#[expect(
    unsafe_code,
    reason = "call-local scanner and Gaussian candidates back the synchronous native preparation callbacks"
)]
mod host_preparation;
mod projection;
mod render;

#[expect(
    unsafe_code,
    reason = "the sole native owning handle confines construction, terminal FFI and justified thread traits to this edge"
)]
pub(crate) mod owner;
pub(crate) use owner::Owner;

#[derive(Clone, Copy)]
pub(crate) struct Failure {
    pub(crate) status: sys::FjStatus,
    diagnostic: [u8; 1024],
    length: usize,
}

impl Failure {
    pub(crate) fn new(category: u32, message: impl fmt::Display) -> Self {
        let mut failure = Self {
            status: sys::FjStatus {
                category,
                api: sys::FJ_API_NONE,
                native_code: 0,
            },
            diagnostic: [0; 1024],
            length: 0,
        };
        #[expect(
            clippy::let_underscore_must_use,
            reason = "The bounded writer always succeeds. A Display error must preserve the original status and any diagnostic prefix."
        )]
        let _ = write!(failure, "{message}");
        failure
    }

    pub(crate) fn diagnostic(&self) -> &str {
        // Formatting preserves UTF-8; native diagnostics stay raw bytes at the C edge.
        std::str::from_utf8(&self.diagnostic[..self.length])
            .unwrap_or("native terminal diagnostic is not UTF-8")
    }

    pub(crate) fn diagnostic_c_str(&self) -> &std::ffi::CStr {
        // Native output is NUL-terminated within capacity. Rust formatting
        // starts with zeroed storage and leaves room for the terminator.
        std::ffi::CStr::from_bytes_until_nul(&self.diagnostic[..=self.length])
            .unwrap_or(c"native terminal diagnostic is not terminated")
    }
}

impl Write for Failure {
    fn write_str(&mut self, message: &str) -> fmt::Result {
        let mut count = message.len().min(1023 - self.length);
        while !message.is_char_boundary(count) {
            count -= 1;
        }
        self.diagnostic[self.length..self.length + count]
            .copy_from_slice(&message.as_bytes()[..count]);
        self.length += count;
        Ok(())
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.diagnostic())
    }
}

impl fmt::Debug for Failure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Failure")
            .field("category", &self.status.category)
            .field("api", &self.status.api)
            .field("native_code", &self.status.native_code)
            .field("diagnostic", &self.diagnostic())
            .finish()
    }
}

pub(crate) use edge::FramePolicy;
