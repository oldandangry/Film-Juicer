//! Shipping OFX render sequencing across the flat CUDA boundary.

use super::*;
use crate::{instance::Instance, runtime::Runtime, submission};
use film_juicer_core::recipe::RenderState;
use std::panic::{AssertUnwindSafe, catch_unwind};

fn trace_flags() -> u32 {
    // SAFETY: This diagnostic query takes no owner and invokes no host code.
    unsafe { sys::fj_cuda_trace_flags() }
}

pub(crate) fn frame_trace_flags() -> u32 {
    trace_flags() & (sys::FJ_FRAME_TRACE_INFO | sys::FJ_FRAME_TRACE_VERBOSE)
}

pub(crate) fn trace_cutoff(bytes: &[u8]) {
    trace(sys::fj_cuda_trace_cutoff, bytes);
}

#[cfg(all(windows, debug_assertions, not(test)))]
pub(crate) fn trace_startup(message: std::fmt::Arguments<'_>) {
    write_startup(trace_flags(), message, |bytes| {
        trace(sys::fj_cuda_trace_startup, bytes);
    });
}

#[cfg(any(test, all(windows, debug_assertions)))]
fn write_startup(flags: u32, message: std::fmt::Arguments<'_>, sink: impl FnOnce(&[u8])) {
    use std::io::{Cursor, Write};

    if flags & sys::FJ_TRACE_STARTUP == 0 {
        return;
    }

    // Diagnostic formatting and delivery cannot change a startup action's result.
    #[expect(
        clippy::let_underscore_must_use,
        reason = "startup diagnostics are best effort"
    )]
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let mut bytes = [0; 1024];
        let mut cursor = Cursor::new(bytes.as_mut_slice());
        let _ = cursor.write_fmt(message);
        let count = usize::try_from(cursor.position()).unwrap_or(0);
        let bytes = &bytes[..count];
        let count = std::str::from_utf8(bytes).map_or_else(|error| error.valid_up_to(), str::len);
        sink(&bytes[..count]);
    }));
}

fn trace(sink: unsafe extern "C" fn(sys::FjStringView), bytes: &[u8]) {
    // SAFETY: The synchronous diagnostic sink retains no pointer.
    unsafe {
        sink(sys::FjStringView {
            data: bytes.as_ptr().cast(),
            count: bytes.len(),
        });
    };
}

pub(crate) struct Completion {
    outcome: sys::FjRenderOutcome,
    diagnostic: String,
    publication_failed: bool,
}

impl Completion {
    pub(crate) fn new(
        outcome: sys::FjRenderOutcome,
        mut diagnostic: String,
        publication: Result<(), submission::Error>,
    ) -> Self {
        if let Err(error) = publication
            && (outcome.status.category == sys::FJ_STATUS_CANCELLED || diagnostic.is_empty())
        {
            diagnostic = format!("Film-Juicer could not publish the render submission: {error}.");
        }
        Self {
            outcome,
            diagnostic,
            publication_failed: publication.is_err(),
        }
    }

    pub(crate) fn deferred_dir_error(&self) -> bool {
        self.outcome.flags & sys::FJ_RENDER_DEFERRED_DIR_ERROR != 0
    }

    pub(crate) fn context_loss_pending(&self) -> bool {
        self.outcome.flags & sys::FJ_RENDER_CONTEXT_LOSS_PENDING != 0
    }

    pub(crate) fn context_epoch_retiring(&self) -> bool {
        self.outcome.status.category == sys::FJ_STATUS_CONTEXT_EPOCH_RETIRING
    }

    pub(crate) fn diagnostic(&self) -> &str {
        &self.diagnostic
    }

    pub(crate) fn fatal(&self) -> bool {
        self.publication_failed || self.native_failed()
    }

    pub(crate) fn admitted_failure(&self) -> bool {
        self.outcome.flags & sys::FJ_RENDER_ADMITTED != 0
            && (self.native_failed()
                || (self.outcome.status.category == sys::FJ_STATUS_CANCELLED
                    && self.publication_failed))
    }

    fn native_failed(&self) -> bool {
        !matches!(
            self.outcome.status.category,
            sys::FJ_STATUS_SUCCESS | sys::FJ_STATUS_CANCELLED
        )
    }

    pub(crate) fn trace_failure(&self) {
        trace(sys::fj_cuda_trace_failure, self.diagnostic.as_bytes());
    }
}

/// # Safety
/// Frame addresses come from callback-local OFX image leases. The leases and
/// abort context remain valid on this thread until return.
#[expect(
    clippy::too_many_arguments,
    reason = "the edge borrows the existing callback owners and frame facts"
)]
pub(crate) unsafe fn render_callback(
    runtime: &Runtime,
    state: &RenderState,
    raw: &sys::FjFrame,
    policy: &FramePolicy,
    instance: &Instance,
    frame_token: u64,
    query: sys::FjAbortCallback,
    complete: impl FnOnce(&Completion) -> bool,
) -> bool {
    let completion = match catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: The caller retains the OFX image leases and abort backing.
        let frame = unsafe { frame(raw, frame_token) }?;
        let abort = abort(query);
        crate::cuda::render::render(
            runtime.native(),
            runtime.assets(),
            state,
            &frame,
            policy,
            instance,
            &abort,
        )
    })) {
        Ok(Ok(result)) => result,
        Ok(Err(failure)) => {
            Completion::new(failed_outcome(failure.status), failure.diagnostic, Ok(()))
        }
        Err(_) => Completion::new(
            failed_outcome(status(sys::FJ_STATUS_INTERNAL_FAILURE)),
            "prepared render panicked".to_owned(),
            Ok(()),
        ),
    };

    // The native gate and all Rust preparation borrows have ended. The host
    // may reenter while the faulted epoch remains marked in the registry.
    let fatal = catch_unwind(AssertUnwindSafe(|| complete(&completion))).unwrap_or(true);

    if completion.context_loss_pending() {
        let identity = completion.outcome.retirement;
        if let Err(failure) = runtime.native().retire_context(&identity) {
            trace(sys::fj_cuda_trace_failure, failure.diagnostic.as_bytes());
        }
        let context = identity.context;
        if let Err(error) = instance.invalidate_submission(
            identity.instance_token,
            context.device_id,
            context.context,
            context.epoch,
            identity.submission_id,
        ) {
            trace(sys::fj_cuda_trace_failure, error.to_string().as_bytes());
        }
    }
    fatal
}

#[cfg(test)]
mod tests {
    use super::{sys, write_startup};
    use std::{cell::Cell, fmt};

    struct Counted<'a>(&'a Cell<u32>);

    impl fmt::Display for Counted<'_> {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            self.0.set(self.0.get() + 1);
            formatter.write_str("startup")
        }
    }

    #[test]
    fn startup_formats_only_with_startup_capability() {
        let formats = Cell::new(0);
        let deliveries = Cell::new(0);
        let message = Counted(&formats);
        let sink = |bytes: &[u8]| {
            assert_eq!(bytes, b"startup");
            deliveries.set(deliveries.get() + 1);
        };
        for flags in [0, sys::FJ_FRAME_TRACE_INFO] {
            write_startup(flags, format_args!("{message}"), sink);
            assert_eq!(formats.get(), 0);
            assert_eq!(deliveries.get(), 0);
        }
        write_startup(
            sys::FJ_FRAME_TRACE_INFO | sys::FJ_TRACE_STARTUP,
            format_args!("{message}"),
            sink,
        );
        assert_eq!(formats.get(), 1);
        assert_eq!(deliveries.get(), 1);
    }
}
