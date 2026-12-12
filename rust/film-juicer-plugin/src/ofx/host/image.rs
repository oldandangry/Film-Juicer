//! Callback-local OFX image and native render edge. Pixels remain host-owned.

use super::super::ofx_str;
use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

use crate::cuda;
use super::{Callback, InstanceHandles, Status, sys};

const IMAGE_COMPONENT_RGB: &[u8] = ofx_str(sys::kOfxImageComponentRGB).to_bytes();
const IMAGE_COMPONENT_RGBA: &[u8] = ofx_str(sys::kOfxImageComponentRGBA).to_bytes();
const BIT_DEPTH_FLOAT: &[u8] = ofx_str(sys::kOfxBitDepthFloat).to_bytes();
const IMAGE_OPAQUE: &[u8] = ofx_str(sys::kOfxImageOpaque).to_bytes();
const IMAGE_ALPHA_PREMULTIPLIED: &[u8] = ofx_str(sys::kOfxImagePreMultiplied).to_bytes();
const IMAGE_ALPHA_UN_PREMULTIPLIED: &[u8] = ofx_str(sys::kOfxImageUnPreMultiplied).to_bytes();

pub(crate) struct RenderArgs {
    pub(crate) time: f64,
    pub(crate) window: [i32; 4],
    pub(crate) scale: [f64; 2],
    pub(crate) cuda: bool,
    stream: usize,
    stream_present: bool,
}

pub(crate) struct Image<'a> {
    callback: &'a Callback<'a>,
    handle: sys::OfxPropertySetHandle,
    pub(crate) bounds: [i32; 4],
    pub(crate) definition: [i32; 4],
    pub(crate) scale: [f64; 2],
    pub(crate) pixel_aspect_ratio: f64,
    pub(crate) float_path: bool,
    address: usize,
    row_bytes: i32,
    components: u32,
    depth: u32,
    _local: PhantomData<Rc<()>>,
}

impl Drop for Image<'_> {
    fn drop(&mut self) {
        // SAFETY: Successful acquisition established this unique release
        // obligation before metadata decoding. The callback and original suite
        // remain live on this thread; release never retains the handle or retries.
        let result = catch_unwind(AssertUnwindSafe(|| unsafe {
            let _ = (self.callback.loaded.suites.release_image)(self.handle);
        }));
        if result.is_err() {
            super::super::fail_admission(self.callback.loaded);
        }
    }
}

impl Callback<'_> {
    pub(crate) fn thumbnail(&self, handles: &InstanceHandles) -> bool {
        enum Flag {
            Absent,
            Yes,
            Veto,
        }
        let name = c"kOfxImageClipPropThumbnail";
        let flags = handles.clip_properties.map(|properties| {
            let mut count = 0;
            // SAFETY: Source and Output property sets are retained with their
            // clip instances. The synchronous read holds no publication lock.
            let status =
                unsafe { (self.loaded.suites.dimension)(properties, name.as_ptr(), &mut count) };
            match status {
                sys::kOfxStatErrUnknown => return Flag::Absent,
                sys::kOfxStatOK if count == 1 => (),
                _ => return Flag::Veto,
            }
            let mut value = 0;
            // SAFETY: Same callback-live property set; the local output is disjoint
            // and discovery confirmed a scalar slot.
            let status =
                unsafe { (self.loaded.suites.get_int)(properties, name.as_ptr(), 0, &mut value) };
            if status == sys::kOfxStatOK && value == 1 {
                Flag::Yes
            } else {
                Flag::Veto
            }
        });
        matches!(
            flags,
            [Flag::Yes, Flag::Yes | Flag::Absent] | [Flag::Absent, Flag::Yes]
        )
    }

    fn image_string(
        &self,
        handle: sys::OfxPropertySetHandle,
        name: &CStr,
    ) -> Result<Vec<u8>, Status> {
        let mut value = std::ptr::null_mut();
        // SAFETY: This image lease retains the property handle on this callback
        // thread. The host initializes the local output; no lock spans reentry.
        Status::property(unsafe {
            (self.loaded.suites.get_string)(handle, name.as_ptr(), 0, &mut value)
        })?;
        // OFXS treats an accepted null image-property string as empty. Copy a
        // nonnull result before another host call can replace its backing.
        let bytes = if value.is_null() {
            &[]
        } else {
            // SAFETY: An accepted nonnull host string is terminated and remains
            // readable through the next host call. No borrowed bytes escape.
            unsafe { CStr::from_ptr(value) }.to_bytes()
        };
        super::instance_access::copy_bytes(bytes)
    }
    fn image_int(
        &self,
        handle: sys::OfxPropertySetHandle,
        name: &CStr,
        index: i32,
    ) -> Result<i32, Status> {
        let mut value = 0;
        // SAFETY: The callback owns an image lease and this initialized local output.
        Status::property(unsafe {
            (self.loaded.suites.get_int)(handle, name.as_ptr(), index, &mut value)
        })?;
        Ok(value)
    }
    fn image_double(
        &self,
        handle: sys::OfxPropertySetHandle,
        name: &CStr,
        index: i32,
    ) -> Result<f64, Status> {
        let mut value = 0.0;
        // SAFETY: Acquired properties remain callback-live; output is disjoint.
        Status::property(unsafe {
            (self.loaded.suites.get_double)(handle, name.as_ptr(), index, &mut value)
        })?;
        Ok(value)
    }
    pub(crate) fn render_args(&self) -> Result<RenderArgs, Status> {
        let time = self.action_double(ofx_str(sys::kOfxPropTime), 0)?;
        let scale = [
            self.action_double(ofx_str(sys::kOfxImageEffectPropRenderScale), 0)?,
            self.action_double(ofx_str(sys::kOfxImageEffectPropRenderScale), 1)?,
        ];
        let mut window = [0; 4];
        for (index, value) in window.iter_mut().enumerate() {
            *value = self.image_int(
                self.input,
                ofx_str(sys::kOfxImageEffectPropRenderWindow),
                index as i32,
            )?;
        }
        let _ = self.optional_int(c"OfxImageEffectPropOpenCLEnabled");
        let cuda = self.optional_int(ofx_str(sys::kOfxImageEffectPropCudaEnabled)) != 0;
        let _ = self.optional_int(c"OfxImageEffectPropMetalEnabled");
        let _ = self.optional_pointer(c"OfxImageEffectPropOpenCLCommandQueue");
        let mut dimension = 0;
        // SAFETY: Current action input and local output; this optional raw status
        // intentionally uses exact OK, independently of the pointer getter.
        let stream_present = unsafe {
            (self.loaded.suites.dimension)(
                self.input,
                ofx_str(sys::kOfxImageEffectPropCudaStream).as_ptr(),
                &mut dimension,
            )
        } == sys::kOfxStatOK
            && dimension > 0;
        let mut stream = std::ptr::null_mut();
        // SAFETY: The callback retains the input and suite. The local output
        // is unique and the opaque stream is forwarded without dereferencing.
        let status = unsafe {
            (self.loaded.suites.get_pointer)(
                self.input,
                ofx_str(sys::kOfxImageEffectPropCudaStream).as_ptr(),
                0,
                &mut stream,
            )
        };
        if stream_present && status != sys::kOfxStatOK {
            return Err(Status(status));
        }
        let _ = self.optional_pointer(c"OfxImageEffectPropMetalCommandQueue");
        for name in [
            ofx_str(sys::kOfxImageEffectPropSequentialRenderStatus),
            ofx_str(sys::kOfxImageEffectPropInteractiveRenderStatus),
            ofx_str(sys::kOfxImageEffectPropRenderQualityDraft),
        ] {
            let _ = self.optional_int(name);
        }
        let _ = self.action_field()?;
        Ok(RenderArgs {
            time,
            window,
            scale,
            cuda,
            stream: if stream_present { stream as usize } else { 0 },
            stream_present,
        })
    }
    pub(crate) fn fetch_image<'a>(
        &'a self,
        handles: &'a InstanceHandles,
        index: usize,
        time: f64,
    ) -> Result<Option<Image<'a>>, Status> {
        let mut handle = std::ptr::null_mut();
        // SAFETY: Stored clip is immutable through Destroy. Original action time
        // and unspecified region are passed unchanged; the host supplies properties.
        let status = unsafe {
            (self.loaded.suites.clip_image)(
                handles.clips[index],
                time,
                std::ptr::null(),
                &mut handle,
            )
        };
        if status == sys::kOfxStatFailed {
            return Ok(None);
        }
        Status::acquisition(status)?;
        if handle.is_null() {
            return Err(Status::BAD_HANDLE);
        }
        let mut image = Image {
            callback: self,
            handle,
            bounds: [0; 4],
            definition: [0; 4],
            scale: [0.0; 2],
            pixel_aspect_ratio: 0.0,
            float_path: false,
            address: 0,
            row_bytes: 0,
            components: 0,
            depth: 0,
            _local: PhantomData,
        };
        image.row_bytes = self.image_int(handle, ofx_str(sys::kOfxImagePropRowBytes), 0)?;
        image.pixel_aspect_ratio =
            self.image_double(handle, ofx_str(sys::kOfxImagePropPixelAspectRatio), 0)?;
        let components = self.image_string(handle, ofx_str(sys::kOfxImageEffectPropComponents))?;
        image.components = match components.as_slice() {
            IMAGE_COMPONENT_RGB => 3,
            IMAGE_COMPONENT_RGBA => 4,
            _ => 0,
        };
        let depth = self.image_string(handle, ofx_str(sys::kOfxImageEffectPropPixelDepth))?;
        image.depth = u32::from(depth == BIT_DEPTH_FLOAT);
        image.float_path =
            image.depth == 1 && (image.components != 0 || components == b"OfxImageComponentAlpha");
        let multiplication =
            self.image_string(handle, ofx_str(sys::kOfxImageEffectPropPreMultiplication))?;
        if !matches!(
            multiplication.as_slice(),
            IMAGE_OPAQUE | IMAGE_ALPHA_PREMULTIPLIED | IMAGE_ALPHA_UN_PREMULTIPLIED
        ) {
            return Err(Status::FAILED);
        }
        for (index, value) in image.definition.iter_mut().enumerate() {
            *value = self.image_int(
                handle,
                ofx_str(sys::kOfxImagePropRegionOfDefinition),
                index as i32,
            )?;
        }
        for (index, value) in image.bounds.iter_mut().enumerate() {
            *value = self.image_int(handle, ofx_str(sys::kOfxImagePropBounds), index as i32)?;
        }
        let _ = self.image_string(handle, ofx_str(sys::kOfxImagePropField))?;
        let _ = self.image_string(handle, ofx_str(sys::kOfxImagePropUniqueIdentifier))?;
        image.scale = [
            self.image_double(handle, ofx_str(sys::kOfxImageEffectPropRenderScale), 0)?,
            self.image_double(handle, ofx_str(sys::kOfxImageEffectPropRenderScale), 1)?,
        ];
        let mut address = std::ptr::null_mut();
        // SAFETY: The host's device address is copied as an opaque integer only.
        Status::property(unsafe {
            (self.loaded.suites.get_pointer)(
                handle,
                ofx_str(sys::kOfxImagePropData).as_ptr(),
                0,
                &mut address,
            )
        })?;
        image.address = address as usize;
        Ok(Some(image))
    }
    pub(crate) fn frame_rate(&self, handles: &InstanceHandles) -> Result<f64, Status> {
        self.image_double(
            handles.properties,
            ofx_str(sys::kOfxImageEffectPropFrameRate),
            0,
        )
    }
    pub(crate) fn canonical_region(
        &self,
        handles: &InstanceHandles,
        time: f64,
    ) -> Result<[f64; 4], Status> {
        let mut region = sys::OfxRectD {
            x1: 0.0,
            y1: 0.0,
            x2: 0.0,
            y2: 0.0,
        };
        // SAFETY: Source clip is retained; host writes this local canonical rectangle.
        Status::acquisition(unsafe {
            (self.loaded.suites.clip_region)(handles.clips[0], time, &mut region)
        })?;
        Ok([region.x1, region.y1, region.x2, region.y2])
    }
    pub(crate) fn message(&self, id: &CStr, text: &str) {
        // This is best-effort completion/admission delivery, after native unlock.
        // Fallible terminated storage avoids letting a diagnostic replace failure.
        if let Ok(bytes) = super::instance_access::terminated(text.as_bytes()) {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "a message the host rejects or panics on must not change the action's result"
            )]
            // SAFETY: All strings live through this synchronous variadic call.
            // A fixed %s treats arbitrary diagnostic percent signs as text.
            let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
                (self.loaded.suites.message)(
                    self.effect.cast(),
                    ofx_str(sys::kOfxMessageError).as_ptr(),
                    id.as_ptr(),
                    c"%s".as_ptr(),
                    bytes.as_ptr().cast::<std::ffi::c_char>(),
                )
            }));
        }
    }
}

impl InstanceHandles {
    fn clip_token(&self) -> u64 {
        self.clips[0] as usize as u64
    }
}

fn rect(bounds: [i32; 4]) -> cuda::sys::FjRect {
    cuda::sys::FjRect {
        x1: bounds[0],
        y1: bounds[1],
        x2: bounds[2],
        y2: bounds[3],
    }
}

impl Image<'_> {
    fn raw(&self) -> cuda::sys::FjImage {
        cuda::sys::FjImage {
            address: self.address,
            bounds: rect(self.bounds),
            row_bytes: self.row_bytes as isize,
            components: match self.components {
                3 => cuda::sys::FJ_COMPONENTS_RGB,
                4 => cuda::sys::FJ_COMPONENTS_RGBA,
                _ => cuda::sys::FJ_COMPONENTS_UNKNOWN,
            },
            depth: if self.depth == 1 {
                cuda::sys::FJ_DEPTH_FLOAT32
            } else {
                cuda::sys::FJ_DEPTH_UNKNOWN
            },
        }
    }
}

struct AbortAccess<'a> {
    callback: &'a Callback<'a>,
    failed: std::cell::Cell<bool>,
}

fn abort_result(failed: &std::cell::Cell<bool>, query: impl FnOnce() -> i32) -> u32 {
    match catch_unwind(AssertUnwindSafe(query)) {
        Ok(0) => cuda::sys::FJ_ABORT_CONTINUE,
        Ok(_) => cuda::sys::FJ_ABORT_REQUESTED,
        Err(_) => {
            failed.set(true);
            cuda::sys::FJ_ABORT_CALLBACK_FAILURE
        }
    }
}
/// # Safety
/// Native queries serially on the originating callback thread. `user` points to
/// the live stack AbortAccess and retained Callback/host suites. No exclusive
/// Rust borrow or publication lock spans host reentry; native never retains the
/// user pointer or calls it after the synchronous render returns.
unsafe extern "C" fn query_abort(user: *mut c_void) -> u32 {
    // SAFETY: The scoped native call retains this stack access, serially on this
    // callback thread. Only shared host access and a Cell are used; no locks or
    // mutable instance borrow spans reentry, and native never retains user.
    let access = unsafe { &*user.cast::<AbortAccess<'_>>() };
    let result = abort_result(&access.failed, || {
        // SAFETY: The effect and original suite are retained by the callback.
        unsafe { (access.callback.loaded.suites.abort)(access.callback.effect) }
    });
    if result == cuda::sys::FJ_ABORT_CALLBACK_FAILURE {
        super::super::fail_admission(access.callback.loaded);
    }
    result
}

impl Callback<'_> {
    #[expect(
        clippy::too_many_arguments,
        reason = "the immediate edge borrows the existing callback owners and resolved frame facts"
    )]
    pub(crate) fn render_native(
        &self,
        owner: &super::super::instance::Owner,
        state: &film_juicer_core::recipe::RenderState,
        source: &Image<'_>,
        destination: &Image<'_>,
        args: &RenderArgs,
        window: [i32; 4],
        policy: &cuda::FramePolicy,
        time: f64,
        frame_token: u64,
        frame_rate: f64,
        effects: cuda::sys::FjEffectsGeometry,
        frame_flags: u32,
    ) -> Result<(), Status> {
        let identity = owner.state.identity().ok_or(Status::FATAL)?;
        let raw = cuda::sys::FjFrame {
            source: source.raw(),
            destination: destination.raw(),
            render_window: rect(window),
            full_frame_extent: rect(source.bounds),
            stream: args.stream,
            flags: frame_flags
                | if args.stream_present {
                    cuda::sys::FJ_FRAME_STREAM_PRESENT
                } else {
                    0
                },
            pixel_size_um: policy.pixel_size_um(),
            time_frames: time,
            frame_rate,
            session_seed: identity.session_seed,
            clip_token: owner.handles.clip_token(),
            effects_geometry: effects,
        };
        let access = AbortAccess {
            callback: self,
            failed: std::cell::Cell::new(false),
        };
        let abort = cuda::sys::FjAbortCallback {
            query: Some(query_abort),
            user: std::ptr::from_ref(&access).cast_mut().cast(),
        };
        // SAFETY: Both leases, admitted immutable state, Runtime/native owner,
        // frame and abort backing live on this thread through synchronous return.
        // No raw device address is dereferenced in Rust; native validates device
        // facts, copies asynchronous host inputs and never retains callback tables.
        let fatal = unsafe {
            cuda::edge::render_callback(
                owner.loaded.runtime(),
                state,
                &raw,
                policy,
                &owner.state,
                frame_token,
                abort,
                |completion| {
                    complete_render(
                        completion,
                        state.grain_v2().is_some(),
                        access.failed.get(),
                        |id, text| self.message(id, text),
                        cuda::edge::Completion::trace_failure,
                    )
                    .is_err()
                },
            )
        };
        if fatal { Err(Status::FATAL) } else { Ok(()) }
    }
}

fn complete_render(
    completion: &cuda::edge::Completion,
    grain_v2_active: bool,
    abort_failed: bool,
    mut message: impl FnMut(&CStr, &str),
    trace_failure: impl FnOnce(&cuda::edge::Completion),
) -> Result<(), Status> {
    let urgent_message = if completion.deferred_dir_error() {
        Some(c"FilmJuicerDeferredCudaFailure")
    } else if completion.context_loss_pending() {
        Some(c"FilmJuicerCudaContextLoss")
    } else {
        None
    };
    if let Some(id) = urgent_message {
        message(id, completion.diagnostic());
    }
    if !completion.fatal() && !abort_failed {
        return Ok(());
    }
    trace_failure(completion);
    if urgent_message.is_none()
        && !completion.context_epoch_retiring()
        && (completion.admitted_failure() || grain_v2_active)
        && !completion.diagnostic().is_empty()
    {
        message(c"FilmJuicerFilmRenderFailure", completion.diagnostic());
    }
    Err(Status::FATAL)
}

#[cfg(test)]
mod completion_tests {
    use super::*;
    use crate::ofx::sys::{kOfxStatErrFatal, kOfxStatOK};
    use crate::submission;
    use cuda::sys::*;

    #[test]
    fn render_completion_reports_the_primary_failure_once() {
        const PUBLICATION: &str =
            "Film-Juicer could not publish the render submission: submission latch is poisoned.";
        const RENDER: &CStr = c"FilmJuicerFilmRenderFailure";
        const DIR: &CStr = c"FilmJuicerDeferredCudaFailure";
        const CONTEXT: &CStr = c"FilmJuicerCudaContextLoss";
        const ADMITTED: u32 = FJ_RENDER_ADMITTED;
        const LOST: u32 = FJ_RENDER_CONTEXT_LOSS_PENDING;
        let publication_error = Err(submission::Error::Poisoned);
        for (mode, grain_v2_active) in [("off", false), ("Legacy", false), ("Grain v2", true)] {
            let cases = [
                (
                    FJ_STATUS_CANCELLED,
                    0,
                    "CUDA render cancelled",
                    Ok(()),
                    None,
                ),
                (
                    FJ_STATUS_CANCELLED,
                    ADMITTED,
                    "CUDA render cancelled",
                    Ok(()),
                    None,
                ),
                (
                    FJ_STATUS_CANCELLED,
                    ADMITTED,
                    "CUDA render cancelled",
                    publication_error,
                    Some((RENDER, PUBLICATION)),
                ),
                (
                    FJ_STATUS_CANCELLED,
                    ADMITTED,
                    "",
                    publication_error,
                    Some((RENDER, PUBLICATION)),
                ),
                (
                    FJ_STATUS_CUDA_FAILURE,
                    ADMITTED,
                    "implicit stream wait failed",
                    publication_error,
                    Some((RENDER, "implicit stream wait failed")),
                ),
                (
                    FJ_STATUS_CUDA_FAILURE,
                    ADMITTED,
                    "",
                    publication_error,
                    Some((RENDER, PUBLICATION)),
                ),
                (
                    FJ_STATUS_SUCCESS,
                    ADMITTED,
                    "",
                    publication_error,
                    grain_v2_active.then_some((RENDER, PUBLICATION)),
                ),
                (
                    FJ_STATUS_CUDA_FAILURE,
                    ADMITTED | LOST,
                    "CUDA context lost",
                    publication_error,
                    Some((CONTEXT, "CUDA context lost")),
                ),
                (
                    FJ_STATUS_CUDA_FAILURE,
                    ADMITTED | LOST | FJ_RENDER_DEFERRED_DIR_ERROR,
                    "deferred DIR failed",
                    publication_error,
                    Some((DIR, "deferred DIR failed")),
                ),
                (
                    FJ_STATUS_CONTEXT_EPOCH_RETIRING,
                    0,
                    "CUDA context epoch is retiring",
                    Ok(()),
                    None,
                ),
            ];
            for (category, flags, diagnostic, publication, expected_message) in cases {
                let completion = cuda::edge::Completion::new(
                    FjRenderOutcome {
                        status: FjStatus {
                            category,
                            api: FJ_API_NONE,
                            native_code: 0,
                        },
                        flags,
                        retirement: FjCudaRetirement {
                            context: FjCudaContext {
                                device_id: 0,
                                context: 0,
                                epoch: 0,
                            },
                            instance_token: 0,
                            submission_id: 0,
                        },
                    },
                    diagnostic.to_owned(),
                    publication,
                );
                let mut messages = Vec::new();
                let status = complete_render(
                    &completion,
                    grain_v2_active,
                    false,
                    |id, text| messages.push((id.to_owned(), text.to_owned())),
                    |_| {},
                )
                .map_or_else(Status::code, |()| kOfxStatOK);
                let expected_status = if category == FJ_STATUS_CANCELLED && publication.is_ok() {
                    kOfxStatOK
                } else {
                    kOfxStatErrFatal
                };
                let case =
                    format!("{mode}, {category}, flags={flags}, {diagnostic:?}, {publication:?}");
                assert_eq!(status, expected_status, "{case}");
                assert_eq!(
                    messages,
                    expected_message
                        .into_iter()
                        .map(|(id, text)| (id.to_owned(), text.to_owned()))
                        .collect::<Vec<_>>(),
                    "{case}",
                );
            }
        }
    }
}

#[cfg(test)]
mod abort_tests {
    use super::*;

    #[test]
    fn ofx_abort_panic_is_contained_and_marks_the_callback_failed() {
        let failed = std::cell::Cell::new(false);
        assert_eq!(abort_result(&failed, || 0), cuda::sys::FJ_ABORT_CONTINUE);
        assert_eq!(abort_result(&failed, || 1), cuda::sys::FJ_ABORT_REQUESTED);
        assert!(!failed.get());
        assert_eq!(
            abort_result(&failed, || panic!("abort query test")),
            cuda::sys::FJ_ABORT_CALLBACK_FAILURE
        );
        assert!(failed.get());
        assert_eq!(abort_result(&failed, || 0), cuda::sys::FJ_ABORT_CONTINUE);
        assert!(failed.get());
    }
}
