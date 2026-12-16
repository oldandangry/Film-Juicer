//! Rust-owned OFX lifecycle and callbacks behind the native discovery facade.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};

use crate::runtime::Runtime;

mod actions;
mod default_actions;
mod render;
mod params;
mod param_id;
mod controls;
mod instance;
#[expect(
    unsafe_code,
    reason = "the OFX edge admits binary-lived host tables and creates callback-scoped capabilities"
)]
pub(crate) mod host;

use host::{Admission, Binding, Status, Suites};

struct Loaded {
    binding: Binding,
    suites: Suites,
    runtime: Arc<Runtime>,
}

enum Module {
    Unbound,
    Bound(Binding),
    Invalid(Option<Binding>),
    Loading(Binding),
    InvalidLoading(Binding),
    Loaded(Loaded),
    InvalidLoaded(Loaded),
    Closing(Binding),
    InvalidClosing(Binding),
}

static MODULE: Mutex<Module> = Mutex::new(Module::Unbound);

fn state() -> std::sync::MutexGuard<'static, Module> {
    // No foreign call or fallible construction holds this lock. A boundary
    // panic marks the recovered state invalid before another ordinary action.
    MODULE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn invalidated(previous: Module) -> Module {
    match previous {
        Module::Unbound | Module::Invalid(None) => Module::Invalid(None),
        Module::Bound(binding) | Module::Invalid(Some(binding)) => Module::Invalid(Some(binding)),
        Module::Loading(binding) | Module::InvalidLoading(binding) => {
            Module::InvalidLoading(binding)
        }
        Module::Loaded(loaded) | Module::InvalidLoaded(loaded) => Module::InvalidLoaded(loaded),
        Module::Closing(binding) | Module::InvalidClosing(binding) => {
            Module::InvalidClosing(binding)
        }
    }
}

fn bind(binding: impl FnOnce() -> Option<Binding>) {
    let mut state = state();
    // Reading the host record invokes no foreign code. Contain a void failure
    // and mark only this binding mutation before releasing the module lock.
    let disposition = match catch_unwind(AssertUnwindSafe(binding)) {
        Ok(binding)
            if matches!(
                *state,
                Module::Unbound | Module::Bound(_) | Module::Invalid(_)
            ) =>
        {
            *state = binding.map_or(Module::Invalid(None), Module::Bound);
            if binding.is_some() {
                "bound"
            } else {
                "invalid idle host"
            }
        }
        _ => {
            *state = invalidated(std::mem::replace(&mut *state, Module::Unbound));
            "invalidated lifecycle"
        }
    };
    drop(state);
    #[cfg(all(windows, debug_assertions, not(test)))]
    crate::cuda::edge::trace_startup(format_args!("setHost {disposition}"));
    #[cfg(not(all(windows, debug_assertions, not(test))))]
    let _ = disposition;
}

fn load() -> Result<(), Status> {
    let binding = {
        let mut state = state();
        let binding = match &*state {
            Module::Bound(binding) | Module::Invalid(Some(binding)) => *binding,
            Module::Unbound | Module::Invalid(None) => return Err(Status::BAD_HANDLE),
            Module::Loading(_)
            | Module::InvalidLoading(_)
            | Module::Loaded(_)
            | Module::InvalidLoaded(_)
            | Module::Closing(_)
            | Module::InvalidClosing(_) => return Err(Status::FAILED),
        };
        *state = Module::Loading(binding);
        binding
    };
    // The reservation remains exclusive through construction unwind AND complete
    // rollback. No outer panic mapper may mutate state after it is released.
    let result = catch_unwind(AssertUnwindSafe(|| {
        let suites = binding.suites()?;
        let directory = crate::platform::resource_directory();
        if directory.as_os_str().is_empty() {
            #[cfg(all(windows, debug_assertions, not(test)))]
            crate::cuda::edge::trace_startup(format_args!(
                "Load failed to resolve the Resources directory"
            ));
            return Err(Status::FAILED);
        }
        let runtime = Runtime::new(directory).map_err(|failure| {
            let status = Status::runtime(&failure);
            #[cfg(all(windows, debug_assertions, not(test)))]
            crate::cuda::edge::trace_startup(format_args!(
                "fj_cuda_create category={} api={} native_code={}",
                failure.status.category, failure.status.api, failure.status.native_code
            ));
            // Native creation has returned and Loading still excludes reentry.
            suites.log_lifecycle_failure(c"FilmJuicerLoad", &failure);
            status
        })?;
        let loaded = Loaded {
            binding,
            suites,
            runtime: Arc::new(runtime),
        };
        let mut state = state();
        if matches!(*state, Module::Loading(_)) {
            *state = Module::Loaded(loaded);
            return Ok(());
        }
        drop(state);
        drop(loaded);
        Err(Status::FAILED)
    }));
    match result {
        Ok(Ok(())) => Ok(()),
        result => {
            // Local owners have finished unwinding/dropping. Only this action
            // can release Loading/InvalidLoading, so no later lifecycle exists.
            let mut state = state();
            *state = if matches!(*state, Module::InvalidLoading(_)) {
                Module::Invalid(Some(binding))
            } else {
                Module::Bound(binding)
            };
            match result {
                Ok(Err(error)) => Err(error),
                _ => Err(Status::FAILED),
            }
        }
    }
}

fn fail_admission(admission: &Admission) {
    let mut state = state();
    if matches!(&*state, Module::Loaded(loaded) if admission.owns(&loaded.runtime)) {
        *state = invalidated(std::mem::replace(&mut *state, Module::Unbound));
    }
}

fn admit() -> Result<Admission, Status> {
    admit_action(false)
}

fn admit_action(terminal: bool) -> Result<Admission, Status> {
    let state = state();
    match &*state {
        Module::Loaded(loaded) => Ok(Admission::new(loaded.suites, Arc::clone(&loaded.runtime))),
        Module::InvalidLoaded(loaded) if terminal => {
            Ok(Admission::new(loaded.suites, Arc::clone(&loaded.runtime)))
        }
        Module::Unbound | Module::Invalid(None) => Err(Status::BAD_HANDLE),
        Module::Bound(_)
        | Module::Invalid(Some(_))
        | Module::Loading(_)
        | Module::InvalidLoading(_)
        | Module::InvalidLoaded(_)
        | Module::Closing(_)
        | Module::InvalidClosing(_) => Err(Status::FAILED),
    }
}

fn unload() -> Result<(), Status> {
    let loaded = {
        let mut state = state();
        let previous = std::mem::replace(&mut *state, Module::Unbound);
        let (loaded, invalid) = match previous {
            Module::Loaded(loaded) if Arc::strong_count(&loaded.runtime) == 1 => (loaded, false),
            Module::InvalidLoaded(loaded) if Arc::strong_count(&loaded.runtime) == 1 => {
                (loaded, true)
            }
            Module::Bound(binding) | Module::Invalid(Some(binding)) => {
                *state = Module::Bound(binding);
                return Ok(());
            }
            Module::Unbound | Module::Invalid(None) => return Ok(()),
            Module::Loading(_)
            | Module::InvalidLoading(_)
            | Module::Closing(_)
            | Module::InvalidClosing(_)
            | Module::Loaded(_)
            | Module::InvalidLoaded(_) => {
                // A transition or admitted callback still owns this exact state.
                *state = previous;
                return Err(Status::FATAL);
            }
        };
        *state = if invalid {
            Module::InvalidClosing(loaded.binding)
        } else {
            Module::Closing(loaded.binding)
        };
        loaded
    };
    let preflight_failure = catch_unwind(AssertUnwindSafe(|| loaded.runtime.check_close().err()));
    if !matches!(preflight_failure, Ok(None)) {
        if let Ok(Some(failure)) = preflight_failure {
            loaded
                .suites
                .log_lifecycle_failure(c"FilmJuicerClosePreflight", &failure);
        }
        let mut state = state();
        *state = if matches!(*state, Module::InvalidClosing(_)) {
            Module::InvalidLoaded(loaded)
        } else {
            Module::Loaded(loaded)
        };
        return Err(Status::FATAL);
    }
    // Closing excludes new admission and the count check excluded existing
    // callbacks. Keep the same owner even if that invariant is ever violated.
    let runtime = match Arc::try_unwrap(loaded.runtime) {
        Ok(runtime) => runtime,
        Err(runtime) => {
            *state() = Module::InvalidLoaded(Loaded { runtime, ..loaded });
            return Err(Status::FATAL);
        }
    };
    let result = match catch_unwind(AssertUnwindSafe(|| runtime.close().err())) {
        Ok(None) => Ok(()),
        Ok(Some(failure)) => {
            loaded
                .suites
                .log_lifecycle_failure(c"FilmJuicerClose", &failure);
            Err(Status::FATAL)
        }
        Err(_) => Err(Status::FATAL),
    };
    let mut state = state();
    *state = if matches!(*state, Module::InvalidClosing(_)) {
        Module::Invalid(Some(loaded.binding))
    } else {
        Module::Bound(loaded.binding)
    };
    result
}

#[expect(
    nonstandard_style,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    reason = "bindgen preserves foreign declarations and emits layout assertions with generated lint attributes"
)]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the bindings cover more of the OFX headers than the plug-in uses"
    )
)]
pub(super) mod sys;

#[cfg(test)]
mod abi_tests;

const fn ofx_str(bytes: &[u8]) -> &std::ffi::CStr {
    match std::ffi::CStr::from_bytes_with_nul(bytes) {
        Ok(value) => value,
        #[expect(
            clippy::panic,
            reason = "All callers pass bindgen OFX string constants with one trailing NUL and no interior NUL."
        )]
        Err(_) => panic!("generated OFX constant must be a C string"),
    }
}
