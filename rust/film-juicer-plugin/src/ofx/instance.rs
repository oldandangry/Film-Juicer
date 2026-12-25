//! Safe host-instance composition. Publication and submission stay in Instance.

#![forbid(unsafe_code)]

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use film_juicer_core::{profile, state};

use super::param_id::ParamId;
use super::controls::{self, CaptureError};
use super::host::{Admission, Callback, InstanceHandles, ParameterAccess, Status};

pub(crate) struct Owner {
    pub(super) loaded: Admission,
    pub(super) handles: InstanceHandles,
    pub(super) state: crate::instance::Instance,
    pub(super) reported_cuda_requirement: AtomicBool,
    setup_failed: AtomicBool,
    grain_label: Vec<u8>,
    chroma_hint: Vec<u8>,
}

// Host-call provenance is local to the synchronous callback chain. An unrelated
// user/time event or another instance must remain admitted during nested edits.
thread_local! { static HOST_CALL: Cell<Option<usize>> = const { Cell::new(None) }; }
thread_local! { static RENDER_READ: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) }; }
pub(super) struct RenderRead(usize);
impl RenderRead {
    pub(super) fn enter(owner: usize) -> Result<Option<Self>, Status> {
        RENDER_READ.with(|stack| {
            let mut stack = stack.borrow_mut();
            if stack.contains(&owner) {
                return Ok(None);
            }
            stack.try_reserve(1).map_err(|_| Status::MEMORY)?;
            stack.push(owner);
            Ok(Some(Self(owner)))
        })
    }
}
impl Drop for RenderRead {
    fn drop(&mut self) {
        RENDER_READ.with(|stack| {
            let owner = stack.borrow_mut().pop();
            debug_assert_eq!(owner, Some(self.0));
        });
    }
}

struct HostCall(Option<usize>);
impl HostCall {
    fn new(owner: &Owner) -> Self {
        Self(HOST_CALL.replace(Some(std::ptr::from_ref(owner) as usize)))
    }
}
impl Drop for HostCall {
    fn drop(&mut self) {
        HOST_CALL.set(self.0);
    }
}

pub(super) fn seed(clock: u64, address: u64) -> u64 {
    let mut fields = [0u8; 16];
    fields[..8].copy_from_slice(&clock.to_ne_bytes());
    fields[8..].copy_from_slice(&address.to_ne_bytes());
    let seed = film_juicer_core::hash::bytes(&fields);
    if seed == 0 { 1 } else { seed }
}

pub(crate) struct Controls<'a> {
    callback: &'a Callback<'a>,
    owner: &'a Owner,
}
impl Controls<'_> {
    fn access(&self) -> ParameterAccess<'_> {
        self.callback.parameter_access(&self.owner.handles)
    }
    pub(super) fn double(&self, name: ParamId) -> Result<f64, Status> {
        self.access().double(name)
    }
    pub(super) fn integer(&self, name: ParamId) -> Result<i32, Status> {
        self.access().integer(name)
    }
    pub(super) fn double3(&self, name: ParamId) -> Result<[f64; 3], Status> {
        self.access().double3(name)
    }
    pub(super) fn string_bytes(&self, name: ParamId) -> Result<Vec<u8>, Status> {
        self.access().string_bytes(name)
    }
    pub(super) fn set_double(&self, name: ParamId, value: f64) -> Result<(), Status> {
        self.owner
            .host_call(|| self.access().set_double(name, value))
    }
    pub(super) fn set_integer(&self, name: ParamId, value: i32) -> Result<(), Status> {
        self.owner
            .host_call(|| self.access().set_integer(name, value))
    }
    pub(super) fn set_double2(&self, name: ParamId, value: [f64; 2]) -> Result<(), Status> {
        self.owner
            .host_call(|| self.access().set_double2(name, value))
    }
    pub(super) fn set_double3(&self, name: ParamId, value: [f64; 3]) -> Result<(), Status> {
        self.owner
            .host_call(|| self.access().set_double3(name, value))
    }
    pub(super) fn set_string_bytes(&self, name: ParamId, value: &[u8]) -> Result<(), Status> {
        self.owner
            .host_call(|| self.access().set_string_bytes(name, value))
    }
    pub(super) fn set_enabled(&self, name: ParamId, value: bool) -> Result<(), Status> {
        self.owner
            .host_call(|| self.access().set_enabled(name, value))
    }
    pub(super) fn set_secret(&self, name: ParamId, value: bool) -> Result<(), Status> {
        self.owner
            .host_call(|| self.access().set_secret(name, value))
    }
    pub(super) fn set_label(&self, name: ParamId, value: &[u8]) -> Result<(), Status> {
        self.owner
            .host_call(|| self.access().set_label(name, value))
    }
    pub(super) fn set_hint(&self, name: ParamId, value: &[u8]) -> Result<(), Status> {
        self.owner.host_call(|| self.access().set_hint(name, value))
    }
    pub(super) fn base_grain_label(&self) -> &[u8] {
        &self.owner.grain_label
    }
    pub(super) fn grain_chroma_hint(&self) -> &[u8] {
        &self.owner.chroma_hint
    }
    pub(super) fn catalog(&self) -> Result<Arc<profile::Catalog>, Status> {
        self.owner.catalog()
    }
    pub(super) fn film_defaults(
        &self,
        key: &[u8],
    ) -> Result<Option<profile::FilmProcessingDefaults>, Status> {
        let key = std::str::from_utf8(key).map_err(|_| Status::FATAL)?;
        let film = match self.owner.loaded.runtime().assets().film(key) {
            Ok(film) => film,
            Err(error) => {
                use film_juicer_core::assets::AssetError;
                use film_juicer_core::profile::ProfileCompletionErrorKind;

                return match error {
                    AssetError::ProfileCompletion(error)
                        if error.kind == ProfileCompletionErrorKind::Capacity =>
                    {
                        Err(Status::MEMORY)
                    }
                    AssetError::ProfileCompletion(_)
                    | AssetError::MissingProfile { .. }
                    | AssetError::ProfileDecode(_) => Ok(None),
                    AssetError::Catalog(_)
                    | AssetError::ProfileCachePoisoned { .. }
                    | AssetError::Reconstruction(_)
                    | AssetError::Cmf(_)
                    | AssetError::CsvSource { .. }
                    | AssetError::CsvCachePoisoned { .. }
                    | AssetError::Calibration(_)
                    | AssetError::CalibrationCachePoisoned
                    | AssetError::Noise(_)
                    | AssetError::NoiseCachePoisoned
                    | AssetError::Derived(_)
                    | AssetError::GrainV2(..) => Err(Status::FATAL),
                };
            }
        };
        let defaults = film.processing_defaults();
        Ok(Some(profile::FilmProcessingDefaults {
            gamma_samelayer_rgb: defaults.gamma_samelayer_rgb,
            gamma_interlayer_r_to_gb: defaults.gamma_interlayer_r_to_gb,
            gamma_interlayer_g_to_rb: defaults.gamma_interlayer_g_to_rb,
            gamma_interlayer_b_to_rg: defaults.gamma_interlayer_b_to_rg,
            halation_first_sigma_um: defaults.halation_first_sigma_um,
            halation_primary_amount: defaults.halation_primary_amount,
            hanatos_spectral_gaussian_blur_default: defaults.hanatos_spectral_gaussian_blur_default,
        }))
    }
}

impl Owner {
    pub(super) fn new(callback: &Callback<'_>, handles: InstanceHandles) -> Result<Self, Status> {
        let access = callback.parameter_access(&handles);
        let label = access.label(ParamId::GrainPreset)?;
        let hint = access.hint(ParamId::GrainChroma)?;
        let grain_label = if label.is_empty() {
            super::host::copy_bytes(b"Grain Preset")?
        } else {
            label
        };
        let chroma_hint = if hint.is_empty() {
            super::host::copy_bytes(b"0 = achromatic, 1 = independent RGB grain.")?
        } else {
            hint
        };
        Ok(Self {
            loaded: callback.retain(),
            handles,
            state: crate::instance::Instance::new(),
            reported_cuda_requirement: AtomicBool::new(false),
            setup_failed: AtomicBool::new(false),
            grain_label,
            chroma_hint,
        })
    }
    pub(super) fn bind_address(&self, address: usize) -> Result<(), Status> {
        let now = crate::platform::clock_nanoseconds();
        let seed = seed(now.ok_or(Status::FATAL)?, address as u64);
        self.state
            .bind_identity(seed, seed)
            .map_err(|_| Status::FATAL)
    }
    pub(super) fn fail(&self) {
        self.setup_failed.store(true, Ordering::Release);
        self.state.block();
    }
    pub(super) fn require_live(&self) -> Result<(), Status> {
        if self.setup_failed.load(Ordering::Acquire) {
            Err(Status::FATAL)
        } else {
            Ok(())
        }
    }
    pub(super) fn host_call<T>(&self, operation: impl FnOnce() -> T) -> T {
        let _call = HostCall::new(self);
        operation()
    }
    pub(super) fn initialize(&self, callback: &Callback<'_>) -> Result<(), Status> {
        controls::initialize(&Controls {
            callback,
            owner: self,
        })
    }
    pub(super) fn retire(&self) -> Result<(), Status> {
        if let Some(identity) = self.state.identity() {
            let result = self
                .loaded
                .runtime()
                .native()
                .retire_instance(identity.instance_token);
            result.map_err(|_| Status::FATAL)?;
        }
        Ok(())
    }
    pub(super) fn changed(
        &self,
        callback: &Callback<'_>,
        name: &[u8],
        plugin: bool,
        user: bool,
    ) -> Result<(), Status> {
        self.require_live()?;
        if plugin && HOST_CALL.get() == Some(std::ptr::from_ref(self) as usize) {
            return Ok(());
        }
        controls::change(
            &Controls {
                callback,
                owner: self,
            },
            ParamId::from_bytes(name),
            user || plugin,
            user,
        )
    }

    fn catalog(&self) -> Result<Arc<profile::Catalog>, Status> {
        self.loaded
            .runtime()
            .assets()
            .catalog()
            .map_err(|_| Status::FAILED)
    }

    pub(super) fn read_frame(
        &self,
        callback: &Callback<'_>,
        time: super::sys::OfxTime,
    ) -> Result<state::FrameInput<'_>, CaptureError> {
        let _read = RenderRead::enter(std::ptr::from_ref(self) as usize)?.ok_or(Status::FAILED)?;
        let (captured, preflash, key) =
            controls::read_frame(callback.parameter_access(&self.handles), time, |film| {
                Ok(controls::positive(self.catalog()?.as_ref(), film))
            })?;
        let (params, _) = captured.admit().map_err(|_| Status::FATAL)?;
        Ok(self.state.frame_input(params, preflash, key))
    }
}

#[cfg(test)]
mod render_read_tests {
    use super::RenderRead;

    #[test]
    fn nested_render_read_is_bounded_and_guard_releases_on_unwind() {
        struct IntentionalUnwind;
        let panic = std::panic::catch_unwind(|| {
            let _outer = RenderRead::enter(1).ok().flatten().expect("first read");
            let _other = RenderRead::enter(2).ok().flatten().expect("other owner");
            assert!(RenderRead::enter(1).ok().flatten().is_none());
            assert!(RenderRead::enter(2).ok().flatten().is_none());
            std::panic::panic_any(IntentionalUnwind);
        })
        .expect_err("intentional guard unwind");
        assert!(panic.is::<IntentionalUnwind>());
        assert!(RenderRead::enter(1).ok().flatten().is_some());
        assert!(RenderRead::enter(2).ok().flatten().is_some());
    }
}
