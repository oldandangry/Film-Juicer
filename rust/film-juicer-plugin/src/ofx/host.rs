//! Raw host storage and callback-local capabilities. No foreign call holds MODULE.

use super::ofx_str;
use std::ffi::{CStr, c_char, c_void};
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::sync::Arc;

use crate::runtime::Runtime;

use super::sys;
#[cfg(all(windows, debug_assertions, not(test)))]
use crate::cuda::edge::trace_startup;

const IMAGE_EFFECT_ACTION_DESCRIBE_IN_CONTEXT: &[u8] =
    ofx_str(sys::kOfxImageEffectActionDescribeInContext).to_bytes();
const IMAGE_EFFECT_CONTEXT_FILTER: &[u8] = ofx_str(sys::kOfxImageEffectContextFilter).to_bytes();
const ACTION_LOAD: &[u8] = ofx_str(sys::kOfxActionLoad).to_bytes();
const ACTION_UNLOAD: &[u8] = ofx_str(sys::kOfxActionUnload).to_bytes();
const ACTION_DESCRIBE: &[u8] = ofx_str(sys::kOfxActionDescribe).to_bytes();
const ACTION_CREATE_INSTANCE: &[u8] = ofx_str(sys::kOfxActionCreateInstance).to_bytes();
const ACTION_DESTROY_INSTANCE: &[u8] = ofx_str(sys::kOfxActionDestroyInstance).to_bytes();
const ACTION_BEGIN_INSTANCE_CHANGED: &[u8] =
    ofx_str(sys::kOfxActionBeginInstanceChanged).to_bytes();
const ACTION_INSTANCE_CHANGED: &[u8] = ofx_str(sys::kOfxActionInstanceChanged).to_bytes();
const ACTION_END_INSTANCE_CHANGED: &[u8] = ofx_str(sys::kOfxActionEndInstanceChanged).to_bytes();
const IMAGE_EFFECT_ACTION_RENDER: &[u8] = ofx_str(sys::kOfxImageEffectActionRender).to_bytes();

mod instance_access;
mod image;
mod default_actions;
pub(super) use image::{Image, RenderArgs};
pub(crate) use instance_access::{InstanceHandles, ParameterAccess, copy_bytes};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Status(i32);

impl Status {
    pub(super) const FAILED: Self = Self(sys::kOfxStatFailed);
    pub(super) const FATAL: Self = Self(sys::kOfxStatErrFatal);
    pub(super) const BAD_HANDLE: Self = Self(sys::kOfxStatErrBadHandle);
    pub(super) const BAD_INDEX: Self = Self(sys::kOfxStatErrBadIndex);
    pub(super) const MEMORY: Self = Self(sys::kOfxStatErrMemory);
    const MISSING_FEATURE: Self = Self(sys::kOfxStatErrMissingHostFeature);

    pub(crate) fn code(self) -> i32 {
        self.0
    }

    pub(super) fn acquisition(code: i32) -> Result<(), Self> {
        match code {
            sys::kOfxStatOK
            | sys::kOfxStatReplyYes
            | sys::kOfxStatReplyNo
            | sys::kOfxStatReplyDefault => Ok(()),
            _ => Err(Self(code)),
        }
    }

    pub(super) fn property(code: i32) -> Result<(), Self> {
        Self::acquisition(code).map_err(|error| match error.0 {
            sys::kOfxStatErrUnknown | sys::kOfxStatErrUnsupported => Self::MISSING_FEATURE,
            sys::kOfxStatErrValue => Self::FAILED,
            _ => error,
        })
    }

    pub(super) fn runtime(error: &crate::cuda::Failure) -> Self {
        if error.status.category == crate::cuda::sys::FJ_STATUS_ALLOCATION_FAILURE {
            Self(sys::kOfxStatErrMemory)
        } else {
            Self::FAILED
        }
    }
}

impl Suites {
    pub(super) fn log_lifecycle_failure(self, id: &CStr, failure: &crate::cuda::Failure) {
        let text = failure.diagnostic_c_str();
        // SAFETY: The acquired V1 function remains live. This synchronous call
        // has no effect handle, and only the fixed format interprets percent signs.
        let _ = unsafe {
            (self.message)(
                std::ptr::null_mut(),
                ofx_str(sys::kOfxMessageLog).as_ptr(),
                id.as_ptr(),
                c"%s".as_ptr(),
                text.as_ptr(),
            )
        };
    }
}

#[derive(Clone, Copy)]
pub(super) struct Binding {
    handle: sys::OfxPropertySetHandle,
    fetch: unsafe extern "C" fn(sys::OfxPropertySetHandle, *const c_char, i32) -> *const c_void,
}

// SAFETY: OfxHost explicitly keeps its host handle and fetched APIs valid until
// binary unload. This copied binding lives only in the serialized module state;
// the lifecycle reserves Load before calling fetchSuite on the host action thread.
// It transfers no callback/image/context capability or permission for worker calls.
unsafe impl Send for Binding {}

#[derive(Clone, Copy)]
pub(super) struct Suites {
    effect_properties:
        unsafe extern "C" fn(sys::OfxImageEffectHandle, *mut sys::OfxPropertySetHandle) -> i32,
    parameters: unsafe extern "C" fn(sys::OfxImageEffectHandle, *mut sys::OfxParamSetHandle) -> i32,
    parameter_properties:
        unsafe extern "C" fn(sys::OfxParamSetHandle, *mut sys::OfxPropertySetHandle) -> i32,
    set_string:
        unsafe extern "C" fn(sys::OfxPropertySetHandle, *const c_char, i32, *const c_char) -> i32,
    set_int: unsafe extern "C" fn(sys::OfxPropertySetHandle, *const c_char, i32, i32) -> i32,
    dimension: unsafe extern "C" fn(sys::OfxPropertySetHandle, *const c_char, *mut i32) -> i32,
    get_string: unsafe extern "C" fn(
        sys::OfxPropertySetHandle,
        *const c_char,
        i32,
        *mut *mut c_char,
    ) -> i32,
    set_double: unsafe extern "C" fn(sys::OfxPropertySetHandle, *const c_char, i32, f64) -> i32,
    define_clip: unsafe extern "C" fn(
        sys::OfxImageEffectHandle,
        *const c_char,
        *mut sys::OfxPropertySetHandle,
    ) -> i32,
    define_parameter: unsafe extern "C" fn(
        sys::OfxParamSetHandle,
        *const c_char,
        *const c_char,
        *mut sys::OfxPropertySetHandle,
    ) -> i32,
    get_pointer: unsafe extern "C" fn(
        sys::OfxPropertySetHandle,
        *const c_char,
        i32,
        *mut *mut c_void,
    ) -> i32,
    set_pointer:
        unsafe extern "C" fn(sys::OfxPropertySetHandle, *const c_char, i32, *mut c_void) -> i32,
    get_int: unsafe extern "C" fn(sys::OfxPropertySetHandle, *const c_char, i32, *mut i32) -> i32,
    clip_image: unsafe extern "C" fn(
        sys::OfxImageClipHandle,
        f64,
        *const sys::OfxRectD,
        *mut sys::OfxPropertySetHandle,
    ) -> i32,
    release_image: unsafe extern "C" fn(sys::OfxPropertySetHandle) -> i32,
    clip_region: unsafe extern "C" fn(sys::OfxImageClipHandle, f64, *mut sys::OfxRectD) -> i32,
    abort: unsafe extern "C" fn(sys::OfxImageEffectHandle) -> i32,
    message:
        unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char, *const c_char, ...) -> i32,
    get_double:
        unsafe extern "C" fn(sys::OfxPropertySetHandle, *const c_char, i32, *mut f64) -> i32,
    clip_handle: unsafe extern "C" fn(
        sys::OfxImageEffectHandle,
        *const c_char,
        *mut sys::OfxImageClipHandle,
        *mut sys::OfxPropertySetHandle,
    ) -> i32,
    parameter_handle: unsafe extern "C" fn(
        sys::OfxParamSetHandle,
        *const c_char,
        *mut sys::OfxParamHandle,
        *mut sys::OfxPropertySetHandle,
    ) -> i32,
    parameter_property:
        unsafe extern "C" fn(sys::OfxParamHandle, *mut sys::OfxPropertySetHandle) -> i32,
    parameter_get: unsafe extern "C" fn(sys::OfxParamHandle, ...) -> i32,
    parameter_get_at_time: unsafe extern "C" fn(sys::OfxParamHandle, sys::OfxTime, ...) -> i32,
    parameter_set: unsafe extern "C" fn(sys::OfxParamHandle, ...) -> i32,
}

impl Binding {
    pub(super) fn suites(self) -> Result<Suites, Status> {
        // SAFETY: setHost admitted a binary-lived host handle/fetch function.
        // Load is reserved, but no lock is held across these reentrant calls.
        let (property, effect, parameter, message) = unsafe {
            (
                (self.fetch)(self.handle, ofx_str(sys::kOfxPropertySuite).as_ptr(), 1),
                (self.fetch)(self.handle, ofx_str(sys::kOfxImageEffectSuite).as_ptr(), 1),
                (self.fetch)(self.handle, ofx_str(sys::kOfxParameterSuite).as_ptr(), 1),
                (self.fetch)(self.handle, ofx_str(sys::kOfxMessageSuite).as_ptr(), 1),
            )
        };
        for (suite, name) in [
            (property, "OfxPropertySuite"),
            (effect, "OfxImageEffectSuite"),
            (parameter, "OfxParameterSuite"),
            (message, "OfxMessageSuite"),
        ] {
            if suite.is_null() {
                #[cfg(all(windows, debug_assertions, not(test)))]
                trace_startup(format_args!("fetchSuite {name} V1 unavailable"));
                #[cfg(not(all(windows, debug_assertions, not(test))))]
                let _ = name;
                return Err(Status::MISSING_FEATURE);
            }
        }
        // SAFETY: Each successful V1 fetch names the corresponding initialized
        // vendored suite. Copy tables locally; no host-storage reference escapes.
        let (property, effect, parameter, message) = unsafe {
            (
                property.cast::<sys::OfxPropertySuiteV1>().read(),
                effect.cast::<sys::OfxImageEffectSuiteV1>().read(),
                parameter.cast::<sys::OfxParameterSuiteV1>().read(),
                message.cast::<sys::OfxMessageSuiteV1>().read(),
            )
        };
        macro_rules! required {
            ($suite:ident.$slot:ident) => {
                $suite.$slot.ok_or_else(|| {
                    #[cfg(all(windows, debug_assertions, not(test)))]
                    trace_startup(format_args!(concat!(
                        "missing V1 function ",
                        stringify!($suite),
                        ".",
                        stringify!($slot)
                    )));
                    Status::MISSING_FEATURE
                })?
            };
        }
        let message = required!(message.message);
        Ok(Suites {
            effect_properties: required!(effect.getPropertySet),
            parameters: required!(effect.getParamSet),
            parameter_properties: required!(parameter.paramSetGetPropertySet),
            set_string: required!(property.propSetString),
            set_int: required!(property.propSetInt),
            dimension: required!(property.propGetDimension),
            get_string: required!(property.propGetString),
            set_double: required!(property.propSetDouble),
            define_clip: required!(effect.clipDefine),
            define_parameter: required!(parameter.paramDefine),
            get_pointer: required!(property.propGetPointer),
            set_pointer: required!(property.propSetPointer),
            get_int: required!(property.propGetInt),
            clip_image: required!(effect.clipGetImage),
            release_image: required!(effect.clipReleaseImage),
            clip_region: required!(effect.clipGetRegionOfDefinition),
            abort: required!(effect.abort),
            message,
            get_double: required!(property.propGetDouble),
            clip_handle: required!(effect.clipGetHandle),
            parameter_handle: required!(parameter.paramGetHandle),
            parameter_property: required!(parameter.paramGetPropertySet),
            parameter_get: required!(parameter.paramGetValue),
            parameter_get_at_time: required!(parameter.paramGetValueAtTime),
            parameter_set: required!(parameter.paramSetValue),
        })
    }
}

pub(crate) struct Admission {
    suites: Suites,
    // Excludes consuming close across catalog access and reentrant host calls.
    runtime: Arc<Runtime>,
}

impl Admission {
    pub(super) fn new(suites: Suites, runtime: Arc<Runtime>) -> Self {
        Self { suites, runtime }
    }

    pub(super) fn owns(&self, runtime: &Arc<Runtime>) -> bool {
        Arc::ptr_eq(&self.runtime, runtime)
    }

    pub(crate) fn runtime(&self) -> &Arc<Runtime> {
        &self.runtime
    }
    fn retained(&self) -> Self {
        Self::new(self.suites, Arc::clone(&self.runtime))
    }
}

pub(crate) struct Callback<'a> {
    loaded: &'a Admission,
    effect: sys::OfxImageEffectHandle,
    input: sys::OfxPropertySetHandle,
    _local: PhantomData<Rc<()>>,
}

impl<'a> Callback<'a> {
    pub(crate) fn retain(&self) -> Admission {
        self.loaded.retained()
    }
    fn new(
        loaded: &'a Admission,
        effect: sys::OfxImageEffectHandle,
        input: sys::OfxPropertySetHandle,
    ) -> Self {
        Self {
            loaded,
            effect,
            input,
            _local: PhantomData,
        }
    }

    fn descriptor_handles(
        &self,
    ) -> Result<(sys::OfxPropertySetHandle, sys::OfxParamSetHandle), Status> {
        let suites = self.loaded.suites;
        let mut first = std::ptr::null_mut();
        // SAFETY: mainEntry authorizes this live Describe effect handle for the
        // whole callback. Output is local; accepted status is checked before null.
        Status::acquisition(unsafe { (suites.effect_properties)(self.effect, &mut first) })?;
        if first.is_null() {
            return Err(Status::BAD_HANDLE);
        }
        let mut parameters = std::ptr::null_mut();
        // SAFETY: Same callback-live effect and disjoint local output.
        Status::acquisition(unsafe { (suites.parameters)(self.effect, &mut parameters) })?;
        if !parameters.is_null() {
            let mut unused = std::ptr::null_mut();
            // SAFETY: Successful acquisition supplies the callback-live param set.
            Status::acquisition(unsafe { (suites.parameter_properties)(parameters, &mut unused) })?;
        }
        Ok((first, parameters))
    }

    pub(crate) fn descriptor_properties(&self) -> Result<Properties<'_>, Status> {
        let (first, _) = self.descriptor_handles()?;
        Ok(Properties {
            callback: self,
            handle: first,
        })
    }

    pub(crate) fn context_parameters(&self) -> Result<Option<Parameters<'_>>, Status> {
        let (_, parameters) = self.descriptor_handles()?;
        let mut context = std::ptr::null_mut();
        // SAFETY: DescribeInContext admits a live input property handle. Resolve
        // its borrowed bytes before making another call into the host.
        Status::property(unsafe {
            (self.loaded.suites.get_string)(
                self.input,
                ofx_str(sys::kOfxImageEffectPropContext).as_ptr(),
                0,
                &mut context,
            )
        })?;
        if context.is_null() {
            return Err(Status::BAD_HANDLE);
        }
        // SAFETY: Accepted nonnull propGetString supplies a terminated string
        // until the next host call. No reference to its storage escapes here.
        let filter = match unsafe { CStr::from_ptr(context) }.to_bytes() {
            IMAGE_EFFECT_CONTEXT_FILTER => true,
            b"OfxImageEffectContextGenerator"
            | b"OfxImageEffectContextTransition"
            | b"OfxImageEffectContextPaint"
            | b"OfxImageEffectContextGeneral"
            | b"OfxImageEffectContextRetimer" => false,
            _ => return Err(Status::FAILED),
        };
        if !filter {
            return Ok(None);
        }
        Ok(Some(Parameters::new(self, parameters)))
    }

    pub(crate) fn define_clip(&self, name: &CStr) -> Result<Properties<'_>, Status> {
        let mut handle = std::ptr::null_mut();
        // SAFETY: The effect is callback-live, output local and name immutable.
        // OFXS deliberately ignores clipDefine's status; the output is required.
        let _ =
            unsafe { (self.loaded.suites.define_clip)(self.effect, name.as_ptr(), &mut handle) };
        if handle.is_null() {
            return Err(Status::BAD_HANDLE);
        }
        Ok(Properties {
            callback: self,
            handle,
        })
    }

    pub(crate) fn catalog(
        &self,
    ) -> Result<Option<Arc<film_juicer_core::profile::Catalog>>, Status> {
        let catalog = self.loaded.runtime.assets().catalog();
        match catalog {
            Ok(catalog) => {
                if i32::try_from(catalog.films().len()).is_err()
                    || i32::try_from(catalog.prints().len()).is_err()
                {
                    return Err(Status::FAILED);
                }
                Ok(Some(catalog))
            }
            Err(film_juicer_core::assets::AssetError::Catalog(error)) => {
                #[cfg(all(windows, debug_assertions, not(test)))]
                trace_startup(format_args!("Filter catalog: {error}"));
                #[cfg(not(all(windows, debug_assertions, not(test))))]
                drop(error);
                Ok(None)
            }
            Err(_) => Err(Status::FAILED),
        }
    }
}

pub(crate) struct Parameters<'a> {
    callback: &'a Callback<'a>,
    handle: sys::OfxParamSetHandle,
}

impl<'a> Parameters<'a> {
    fn new(callback: &'a Callback<'a>, handle: sys::OfxParamSetHandle) -> Self {
        Self { callback, handle }
    }

    pub(crate) fn define(&self, kind: &CStr, name: &CStr) -> Result<Properties<'_>, Status> {
        if self.handle.is_null() {
            return Err(Status::BAD_HANDLE);
        }
        let mut handle = std::ptr::null_mut();
        // SAFETY: The admitted nonnull parameter set and immediate C strings
        // remain live. Check acquisition status before requiring its output.
        Status::acquisition(unsafe {
            (self.callback.loaded.suites.define_parameter)(
                self.handle,
                kind.as_ptr(),
                name.as_ptr(),
                &mut handle,
            )
        })?;
        if handle.is_null() {
            return Err(Status::BAD_HANDLE);
        }
        Ok(Properties {
            callback: self.callback,
            handle,
        })
    }
}

pub(crate) struct Properties<'a> {
    callback: &'a Callback<'a>,
    handle: sys::OfxPropertySetHandle,
}

pub(super) enum OptionalProperty<'a> {
    ShortLabel(&'a CStr),
    LongLabel(&'a CStr),
    Hint(&'a CStr),
    ClosedGroup,
}

impl Properties<'_> {
    pub(super) fn set_optional(&self, property: OptionalProperty<'_>) {
        #[expect(
            clippy::let_underscore_must_use,
            reason = "OFXS treats host rejection of these presentation properties as nonfatal. Callers prepare any fallible storage first."
        )]
        let _ = match property {
            OptionalProperty::ShortLabel(label) => {
                self.set_string(ofx_str(sys::kOfxPropShortLabel), 0, label)
            }
            OptionalProperty::LongLabel(label) => {
                self.set_string(ofx_str(sys::kOfxPropLongLabel), 0, label)
            }
            OptionalProperty::Hint(hint) => {
                self.set_string(ofx_str(sys::kOfxParamPropHint), 0, hint)
            }
            OptionalProperty::ClosedGroup => {
                self.set_int(ofx_str(sys::kOfxParamPropGroupOpen), 0, 0)
            }
        };
    }

    pub(crate) fn set_catalog_string(
        &self,
        name: &CStr,
        index: i32,
        text: &str,
    ) -> Result<(), Status> {
        // Preserve std::string::c_str() prefix semantics without changing the
        // catalog's full keys or retaining owned foreign-string storage.
        let bytes = text.as_bytes();
        let end = bytes
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(bytes.len());
        let capacity = end.checked_add(1).ok_or(Status::MEMORY)?;
        let mut terminated = Vec::new();
        terminated
            .try_reserve_exact(capacity)
            .map_err(|_| Status::MEMORY)?;
        terminated.extend_from_slice(&bytes[..end]);
        terminated.push(0);
        let value = CStr::from_bytes_with_nul(&terminated).map_err(|_| Status::FAILED)?;
        self.set_string(name, index, value)
    }

    pub(crate) fn set_double(&self, name: &CStr, index: i32, value: f64) -> Result<(), Status> {
        // SAFETY: Same callback-bound property handle and immediate string borrow.
        Status::property(unsafe {
            (self.callback.loaded.suites.set_double)(self.handle, name.as_ptr(), index, value)
        })
    }
    pub(crate) fn set_string(&self, name: &CStr, index: i32, value: &CStr) -> Result<(), Status> {
        // SAFETY: Required property handle and copied suite remain callback-live;
        // C strings are immutable through this immediate foreign call.
        let code = unsafe {
            (self.callback.loaded.suites.set_string)(
                self.handle,
                name.as_ptr(),
                index,
                value.as_ptr(),
            )
        };
        #[cfg(all(windows, debug_assertions, not(test)))]
        if name.to_bytes() == ofx_str(sys::kOfxImageEffectPropCudaStreamSupported).to_bytes()
            && Status::acquisition(code).is_err()
        {
            trace_startup(format_args!("propSetString {name:?} raw_status={code}"));
        }
        Status::property(code)
    }

    pub(crate) fn set_int(&self, name: &CStr, index: i32, value: i32) -> Result<(), Status> {
        // SAFETY: Same callback-bound property handle and immediate string borrow.
        Status::property(unsafe {
            (self.callback.loaded.suites.set_int)(self.handle, name.as_ptr(), index, value)
        })
    }

    pub(crate) fn dimension(&self, name: &CStr) -> Result<i32, Status> {
        let mut dimension = 0;
        // SAFETY: Output is local initialized storage; no host pointer is retained.
        Status::property(unsafe {
            (self.callback.loaded.suites.dimension)(self.handle, name.as_ptr(), &mut dimension)
        })?;
        Ok(dimension)
    }
}

fn contained(operation: impl FnOnce() -> Result<(), Status>) -> i32 {
    let result = catch_unwind(AssertUnwindSafe(operation));
    match result {
        Ok(result) => result.map_or_else(Status::code, |()| sys::kOfxStatOK),
        Err(_) => sys::kOfxStatFailed,
    }
}

/// # Safety
/// A nonnull record is initialized and immutable through return. Its host handle
/// and fetched suite APIs remain valid until binary unload, as OfxHost requires.
unsafe extern "C" fn set_host(host: *mut sys::OfxHost) {
    let _ = contained(|| {
        super::bind(|| {
            if host.is_null() {
                None
            } else {
                // SAFETY: OFX caller supplies a live initialized host struct.
                // Copy only its binary-lived handle/fetch, with no foreign call.
                let host = unsafe { host.read() };
                host.fetchSuite
                    .filter(|_| !host.host.is_null())
                    .map(|fetch| Binding {
                        handle: host.host,
                        fetch,
                    })
            }
        });
        Ok(())
    });
}

/// # Safety
/// A nonnull action is terminated and live through return. Descriptor effects,
/// DescribeInContext input properties and acquired handles are callback-live. The caller
/// excludes callbacks after terminal unload; no borrowed handle may outlive it.
unsafe extern "C" fn main_entry(
    action: *const c_char,
    handle: *const c_void,
    input: sys::OfxPropertySetHandle,
    output: sys::OfxPropertySetHandle,
) -> i32 {
    #[cfg(all(windows, debug_assertions, not(test)))]
    let mut startup_action = None;
    let result = contained(|| {
        if action.is_null() {
            return Err(Status::BAD_HANDLE);
        }
        // SAFETY: A nonnull OFX action is a caller-owned terminated string live
        // through return. No numeric pointer test can establish that contract.
        let action = unsafe { CStr::from_ptr(action) };
        #[cfg(all(windows, debug_assertions, not(test)))]
        {
            startup_action = match action.to_bytes() {
                ACTION_LOAD => Some("Load"),
                ACTION_DESCRIBE => Some("Describe"),
                IMAGE_EFFECT_ACTION_DESCRIBE_IN_CONTEXT => Some("DescribeInContext"),
                _ => None,
            };
            if let Some(name) = startup_action {
                trace_startup(format_args!("{name} enter"));
            }
        }
        match action.to_bytes() {
            ACTION_LOAD => super::load(),
            ACTION_UNLOAD => super::unload(),
            ACTION_DESCRIBE | IMAGE_EFFECT_ACTION_DESCRIBE_IN_CONTEXT => {
                let in_context = action.to_bytes() == IMAGE_EFFECT_ACTION_DESCRIBE_IN_CONTEXT;
                if handle.is_null() || (in_context && input.is_null()) {
                    return Err(Status::BAD_HANDLE);
                }
                let admission = super::admit()?;
                let callback = Callback::new(&admission, handle.cast_mut().cast(), input);
                match catch_unwind(AssertUnwindSafe(|| {
                    if in_context {
                        super::actions::describe_in_context(&callback)
                    } else {
                        super::actions::describe(&callback)
                    }
                })) {
                    Ok(result) => result,
                    Err(_) => {
                        // Keep Admission live until matching-owner invalidation
                        // completes; terminal close cannot pass through this gap.
                        super::fail_admission(&admission);
                        Err(Status::FAILED)
                    }
                }
            }
            ACTION_CREATE_INSTANCE
            | ACTION_DESTROY_INSTANCE
            | ACTION_BEGIN_INSTANCE_CHANGED
            | ACTION_INSTANCE_CHANGED
            | ACTION_END_INSTANCE_CHANGED => {
                let create = action.to_bytes() == ACTION_CREATE_INSTANCE;
                let destroy = action.to_bytes() == ACTION_DESTROY_INSTANCE;
                if handle.is_null() || (!create && !destroy && input.is_null()) {
                    return Err(Status::BAD_HANDLE);
                }
                let admission = super::admit_action(destroy)?;
                let callback = Callback::new(&admission, handle.cast_mut().cast(), input);
                match catch_unwind(AssertUnwindSafe(|| {
                    if create {
                        callback.create()
                    } else if destroy {
                        callback.destroy()
                    } else {
                        callback.change_action(action.to_bytes() == ACTION_INSTANCE_CHANGED)?;
                        Err(Status(sys::kOfxStatReplyDefault))
                    }
                })) {
                    Ok(result) => result,
                    Err(_) => {
                        // Invalidate the matching original admission while its
                        // Runtime hold still excludes terminal module close.
                        super::fail_admission(&admission);
                        Err(Status::FATAL)
                    }
                }
            }
            IMAGE_EFFECT_ACTION_RENDER => {
                if handle.is_null() || input.is_null() {
                    return Err(Status::BAD_HANDLE);
                }
                let admission = super::admit()?;
                let callback = Callback::new(&admission, handle.cast_mut().cast(), input);
                match catch_unwind(AssertUnwindSafe(|| super::render::run(&callback))) {
                    Ok(result) => result,
                    Err(_) => {
                        super::fail_admission(&admission);
                        Err(Status::FATAL)
                    }
                }
            }
            bytes if super::default_actions::DefaultAction::from_bytes(bytes).is_some() => {
                let action = super::default_actions::DefaultAction::from_bytes(bytes)
                    .expect("matched action");
                if handle.is_null()
                    || (action.requires_input() && input.is_null())
                    || (action.requires_output() && output.is_null())
                {
                    return Err(Status::BAD_HANDLE);
                }
                let admission = super::admit()?;
                let callback = Callback::new(&admission, handle.cast_mut().cast(), input);
                match catch_unwind(AssertUnwindSafe(|| {
                    super::default_actions::run(&callback, action)?;
                    Err(Status(sys::kOfxStatReplyDefault))
                })) {
                    Ok(result) => result,
                    Err(_) => {
                        super::fail_admission(&admission);
                        Err(Status::FATAL)
                    }
                }
            }
            _ => Err(Status(sys::kOfxStatReplyDefault)),
        }
    });
    #[cfg(all(windows, debug_assertions, not(test)))]
    if let Some(name) = startup_action {
        trace_startup(format_args!("{name} status={result}"));
    }
    result
}

struct Descriptor(sys::OfxPlugin);

// SAFETY: This descriptor and its C string storage are immutable for the loaded
// binary lifetime. OFX receives its historical mutable pointer type but may not
// mutate the descriptor. This proof grants no traits to mutable host capabilities.
unsafe impl Sync for Descriptor {}

static DESCRIPTOR: Descriptor = Descriptor(sys::OfxPlugin {
    pluginApi: ofx_str(sys::kOfxImageEffectPluginApi).as_ptr(),
    apiVersion: 1,
    pluginIdentifier: c"com.juicer.Juicer".as_ptr(),
    pluginVersionMajor: 1,
    pluginVersionMinor: 0,
    setHost: Some(set_host),
    mainEntry: Some(main_entry),
});

#[cfg_attr(not(test), unsafe(no_mangle))]
extern "C" fn fj_ofx_plugin_count() -> i32 {
    // Constant discovery has no allocation, lock, foreign call or panic path.
    1
}

#[cfg_attr(not(test), unsafe(no_mangle))]
extern "C" fn fj_ofx_plugin(index: i32) -> *mut sys::OfxPlugin {
    if index == 0 {
        std::ptr::from_ref(&DESCRIPTOR.0).cast_mut()
    } else {
        std::ptr::null_mut()
    }
}

const _: extern "C" fn() -> i32 = fj_ofx_plugin_count;
const _: extern "C" fn(i32) -> *mut sys::OfxPlugin = fj_ofx_plugin;
