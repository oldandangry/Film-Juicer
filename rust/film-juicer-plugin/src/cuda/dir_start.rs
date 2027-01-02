//! Packed horizontal and vertical starts for a cold DIR miss.

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use film_juicer_core::film::dir::starts::{Error, Request};
use super::{edge, sys::*};

const EMPTY_VIEW: FjDirStartView = FjDirStartView {
    weights: FjDoubleSpan {
        data: std::ptr::null(),
        count: 0,
    },
    identity: 0,
    width: 0,
    height: 0,
};

fn failure(reason: u32) -> FjDirStartFailure {
    FjDirStartFailure { reason }
}

impl From<Error> for FjDirStartFailure {
    fn from(error: Error) -> Self {
        failure(match error {
            Error::Request => FJ_DIR_START_REQUEST,
            Error::Size | Error::Allocation => FJ_DIR_START_ALLOCATION,
            Error::InvalidResult => FJ_DIR_START_RESULT,
        })
    }
}

const MESSAGES: [&str; 6] = [
    "",
    "spatial DIR start arguments are invalid",
    "spatial DIR start request is invalid",
    "spatial DIR start weights are invalid",
    "spatial DIR start allocation failed",
    "spatial DIR start preparation panicked",
];

fn status(reason: u32) -> FjStatus {
    FjStatus {
        category: match reason {
            FJ_DIR_START_NONE => FJ_STATUS_SUCCESS,
            FJ_DIR_START_RAW => FJ_STATUS_UNSUPPORTED_INPUT,
            FJ_DIR_START_ALLOCATION => FJ_STATUS_ALLOCATION_FAILURE,
            FJ_DIR_START_PANIC => FJ_STATUS_INTERNAL_FAILURE,
            _ => FJ_STATUS_PREPARATION_FAILURE,
        },
        api: FJ_API_NONE,
        native_code: 0,
    }
}

fn valid<T>(pointer: *const T) -> bool {
    !pointer.is_null()
        && (pointer as usize).is_multiple_of(align_of::<T>())
        && isize::try_from(size_of::<T>()).is_ok()
        && (pointer as usize).checked_add(size_of::<T>()).is_some()
}

/// # Safety
/// Non-null pointers refer to disjoint caller-owned ABI storage. This function
/// validates alignment and initializes the output records before calling body.
unsafe fn call(
    out: *mut FjDirStartView,
    details: *mut FjDirStartFailure,
    error: *mut FjErrorBuffer,
    body: impl FnOnce() -> Result<FjDirStartView, FjDirStartFailure>,
) -> FjStatus {
    let valid_out = valid(out);
    let valid_details = valid(details);
    // SAFETY: Clear each independently admitted peer before other admission.
    unsafe {
        if valid_out {
            out.write(EMPTY_VIEW);
        }
        if valid_details {
            details.write(failure(FJ_DIR_START_NONE));
        }
    }
    // SAFETY: Optional diagnostics have the same authorized storage/disjointness contract.
    let mut diagnostic = unsafe { edge::Diagnostic::admit(error) };
    let result = if !valid_out || !valid_details || diagnostic.is_err() {
        Err(failure(FJ_DIR_START_RAW))
    } else {
        catch_unwind(AssertUnwindSafe(body)).unwrap_or_else(|_| Err(failure(FJ_DIR_START_PANIC)))
    };
    match result {
        Ok(value) => {
            // SAFETY: Successful independent admission established exclusive output storage.
            unsafe {
                out.write(value);
            }
            status(FJ_DIR_START_NONE)
        }
        Err(rejected) => {
            if valid_details {
                // SAFETY: This peer was independently admitted, even on another raw failure.
                unsafe {
                    details.write(rejected);
                }
            }
            if let Ok(writer) = &mut diagnostic {
                let text = MESSAGES
                    .get(rejected.reason as usize)
                    .copied()
                    .unwrap_or("unknown spatial DIR start failure");
                writer.write(text);
            }
            status(rejected.reason)
        }
    }
}

/// # Safety
/// The native caller supplies live, disjoint callback records and the
/// outer render's backing. Invocations are synchronous and serial.
pub(super) unsafe extern "C" fn prepare(
    user: *mut c_void,
    input: *const FjDirStartInput,
    out: *mut FjDirStartView,
    details: *mut FjDirStartFailure,
    error: *mut FjErrorBuffer,
) -> FjStatus {
    // SAFETY: The callback contract establishes exclusive outputs and
    // serial access to the render-local backing once the records are checked.
    unsafe {
        call(out, details, error, || {
            if !valid(input) || !valid(user.cast::<super::host_preparation::Backing>()) {
                return Err(failure(FJ_DIR_START_RAW));
            }
            let request = &*input;
            let input = Request::new(request.sigma_px, request.width, request.height)?;
            if input.key() != request.identity {
                return Err(failure(FJ_DIR_START_REQUEST));
            }
            let backing = &mut *user.cast::<super::host_preparation::Backing>();
            backing
                .starts
                .try_reserve(1)
                .map_err(|_| failure(FJ_DIR_START_ALLOCATION))?;
            let weights = input.weights()?;
            let view = FjDirStartView {
                weights: FjDoubleSpan {
                    data: weights.as_flattened().as_ptr(),
                    count: weights.as_flattened().len(),
                },
                identity: input.key(),
                width: request.width,
                height: request.height,
            };
            backing.starts.push(weights);
            Ok(view)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn typed_errors_and_unwind_clear_borrowed_output() {
        for (reason, category) in [
            (FJ_DIR_START_NONE, FJ_STATUS_SUCCESS),
            (FJ_DIR_START_RAW, FJ_STATUS_UNSUPPORTED_INPUT),
            (FJ_DIR_START_REQUEST, FJ_STATUS_PREPARATION_FAILURE),
            (FJ_DIR_START_RESULT, FJ_STATUS_PREPARATION_FAILURE),
            (FJ_DIR_START_ALLOCATION, FJ_STATUS_ALLOCATION_FAILURE),
            (FJ_DIR_START_PANIC, FJ_STATUS_INTERNAL_FAILURE),
        ] {
            let mut view = EMPTY_VIEW;
            view.weights.count = 91;
            let mut details = failure(91);
            // SAFETY: The records are disjoint stack locals. Diagnostics are optional.
            let observed = unsafe {
                call(
                    &mut view,
                    &mut details,
                    std::ptr::null_mut(),
                    || match reason {
                        FJ_DIR_START_NONE => Ok(EMPTY_VIEW),
                        FJ_DIR_START_PANIC => panic!("exercise DIR unwind containment"),
                        _ => Err(failure(reason)),
                    },
                )
            };
            assert_eq!(observed.category, category);
            assert_eq!(details.reason, reason);
            assert_eq!(view.weights.count, 0);
            assert!(view.weights.data.is_null());
        }
    }

    #[test]
    fn paired_starts_borrow_through_later_calls() {
        let call = super::super::host_preparation::Call::new();
        let host = call.raw();
        let acquire = |request: FjDirStartInput| {
            let mut view = EMPTY_VIEW;
            let mut details = failure(0);
            // SAFETY: The call owns each returned span until this test ends.
            let status = unsafe {
                host.dir_start.unwrap()(
                    host.user,
                    &request,
                    &mut view,
                    &mut details,
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(status.category, self::status(details.reason).category);
            (view, details.reason)
        };
        let request = Request::new(4.0, 13, 7).unwrap();
        let input = FjDirStartInput {
            sigma_px: 4.0,
            width: 13,
            height: 7,
            identity: request.key(),
        };
        let (first, reason) = acquire(input);
        assert_eq!(reason, FJ_DIR_START_NONE);
        assert_eq!(first.weights.count, 60);
        for bad in [
            FjDirStartInput {
                width: 7,
                height: 13,
                ..input
            },
            FjDirStartInput {
                sigma_px: 4.0_f64.next_up(),
                ..input
            },
            FjDirStartInput { width: 0, ..input },
        ] {
            let (view, reason) = acquire(bad);
            assert_eq!(reason, FJ_DIR_START_REQUEST);
            assert!(view.weights.data.is_null());
        }
        for i in 1..10 {
            let other = Request::new(3.0, 5, i).unwrap();
            let (view, reason) = acquire(FjDirStartInput {
                sigma_px: 3.0,
                width: 5,
                height: i,
                identity: other.key(),
            });
            assert_eq!(reason, FJ_DIR_START_NONE);
            assert_eq!(view.weights.count, 3 * (5 + i as usize));
        }
        // SAFETY: The first vector remains held by call and has 60 doubles.
        let held = unsafe { std::slice::from_raw_parts(first.weights.data, first.weights.count) };
        assert_eq!(held, request.weights().unwrap().as_flattened());
    }
}
