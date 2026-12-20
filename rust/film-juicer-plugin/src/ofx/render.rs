//! Render sequencing over callback-local leases and existing complete owners.
#![forbid(unsafe_code)]

use std::ffi::CStr;
use std::fmt::{self, Write};
use std::sync::atomic::Ordering;

use film_juicer_core::{
    frame::{Bounds, Domain},
    recipe::PrepareError,
    route::ScanRoute,
    state,
};
use super::param_id::ParamId;
use super::host::{Callback, Status};
use crate::cuda;
use film_juicer_core::film::grain::grain_v2::{ProxyGrid, Raster, Selection};

// Admission delivery is best-effort. Formatting must not introduce an
// infallible allocation before the fallible host-message copy.
struct AdmissionText(String);

impl Write for AdmissionText {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.0.try_reserve(text.len()).map_err(|_| fmt::Error)?;
        self.0.push_str(text);
        Ok(())
    }
}

fn domain(bounds: [i32; 4]) -> Result<Domain, Status> {
    Domain::from_bounds(Bounds {
        x1: bounds[0],
        y1: bounds[1],
        x2: bounds[2],
        y2: bounds[3],
    })
    .map_err(|_| Status::FATAL)
}
struct CompleteFrameMapping {
    canonical: [f64; 4],
    candidate_full_grid: Option<ProxyGrid>,
}
struct AxisSupport {
    span: [f64; 2],
    empty: [bool; 2],
}
fn proxy_axis_support(
    bounds: [f64; 2],
    minimum: f64,
    extent: f64,
    scale: f64,
) -> Option<AxisSupport> {
    let [lower, upper] = bounds;
    let count = upper - lower;
    let origin = lower / scale - minimum;
    let step = scale.recip();
    let end = count.mul_add(step, origin);
    if count < 1.0
        || !origin.is_finite()
        || !end.is_finite()
        || !extent.is_finite()
        || extent <= 0.0
    {
        return None;
    }
    let edge = |i: f64| i.mul_add(step, origin).clamp(0.0, extent);
    let span = [edge(0.0), edge(count)];
    let empty = [edge(1.0) == span[0], edge(count - 1.0) == span[1]];
    // Match the kernel's clamped edges, including a positive neighbor for
    // each empty end. Native repeats this support check for raw callers.
    (span[0] < span[1]
        && (!empty[0] || (count > 1.0 && edge(2.0) > span[0]))
        && (!empty[1] || (count > 1.0 && edge(count - 2.0) < span[1])))
        .then_some(AxisSupport { span, empty })
}
fn complete_frame_mapping(
    args: &super::host::RenderArgs,
    source: &super::host::Image<'_>,
    destination: &super::host::Image<'_>,
    window: [i32; 4],
    canonical: [f64; 4],
) -> Option<CompleteFrameMapping> {
    let [scale_x, scale_y] = args.scale;
    let standard_scale =
        scale_x == scale_y && source.scale == args.scale && destination.scale == args.scale;
    let reduced = scale_x < 1.0 && scale_y < 1.0;
    let resized = reduced && source.scale == [1.0; 2] && destination.scale == [1.0; 2];
    if !(standard_scale || resized)
        || source.pixel_aspect_ratio != 1.0
        || destination.pixel_aspect_ratio != 1.0
        || destination.definition != source.definition
        || source.bounds != source.definition
        || destination.bounds != source.definition
        || window != source.definition
    {
        return None;
    }
    complete_frame_mapping_for_bounds(args.scale, source.definition, canonical, standard_scale)
}

fn complete_frame_mapping_for_bounds(
    scale: [f64; 2],
    definition: [i32; 4],
    canonical: [f64; 4],
    standard_scale: bool,
) -> Option<CompleteFrameMapping> {
    let [x1, y1, x2, y2] = canonical;
    let reduced = scale[0] < 1.0 && scale[1] < 1.0;
    if !canonical.into_iter().all(f64::is_finite)
        || x1 >= x2
        || y1 >= y2
        || !scale
            .into_iter()
            .all(|scale| scale.is_finite() && scale > 0.0)
    {
        return None;
    }
    let minimum = [x1.floor(), y1.floor()];
    let extent = [x2.ceil() - minimum[0], y2.ceil() - minimum[1]];
    for axis in 0..2 {
        let scale = scale[axis];
        let endpoints = [canonical[axis], canonical[axis + 2]];
        let scaled = endpoints.map(|endpoint| endpoint * scale);
        let outward = [scaled[0].floor(), scaled[1].ceil()];
        let observed = [f64::from(definition[axis]), f64::from(definition[axis + 2])];
        if !reduced {
            if observed != outward {
                return None;
            }
            continue;
        }
        let tight = std::array::from_fn(|edge| {
            let nearest = scaled[edge].round();
            if endpoints[edge] != 0.0 && nearest / endpoints[edge] == scale {
                nearest
            } else {
                outward[edge]
            }
        });
        let actual = proxy_axis_support(observed, minimum[axis], extent[axis], scale)?;
        let nominal = proxy_axis_support(outward, minimum[axis], extent[axis], scale);
        // Dropping a leading cell re-anchors the grid. Compare support at
        // BOTH ends after that change, even if the trailing bound did not move.
        let removable: [bool; 2] = std::array::from_fn(|edge| {
            (outward[edge] - tight[edge]).abs() == 1.0
                && nominal.as_ref().is_some_and(|nominal| {
                    nominal.empty[edge]
                        && actual.span[0] <= nominal.span[0]
                        && actual.span[1] >= nominal.span[1]
                })
        });
        if standard_scale {
            if !(0..2).all(|edge| {
                observed[edge] == outward[edge]
                    || (removable[edge] && observed[edge] == tight[edge])
            }) {
                return None;
            }
        } else if observed != tight {
            return None;
        }
    }
    Some(CompleteFrameMapping {
        canonical,
        candidate_full_grid: reduced.then(|| ProxyGrid {
            extent,
            step: scale.map(f64::recip),
            origin: std::array::from_fn(|axis| {
                f64::from(definition[axis]) / scale[axis] - minimum[axis]
            }),
            size: std::array::from_fn(|axis| definition[axis + 2] - definition[axis]),
        }),
    })
}
fn grain_v2_geometry_error(
    callback: &Callback<'_>,
    args: &super::host::RenderArgs,
    source: &super::host::Image<'_>,
    destination: &super::host::Image<'_>,
    window: [i32; 4],
    canonical: [f64; 4],
) -> Status {
    let mut text = AdmissionText(String::new());
    if write!(
        text,
        "Grain v2 requires complete square-pixel source and output images that agree with the action's canonical mapping. canonical={canonical:?} action_scale={:?} source_scale={:?} output_scale={:?} source_definition={:?} output_definition={:?} source_bounds={:?} output_bounds={:?} window={window:?} source_par={} output_par={} time={}",
        args.scale,
        source.scale,
        destination.scale,
        source.definition,
        destination.definition,
        source.bounds,
        destination.bounds,
        source.pixel_aspect_ratio,
        destination.pixel_aspect_ratio,
        args.time,
    )
    .is_ok()
    {
        callback.message(c"FilmJuicerFilmGrainGeometry", &text.0);
    }
    Status::FAILED
}
fn grain_v2_time_error(callback: &Callback<'_>, time: f64) -> Status {
    let range = cuda::GRAIN_V2_TIME_RANGE;
    let mut text = AdmissionText(String::new());
    if write!(
        text,
        "Grain v2 frame time must be finite and within {} to {} frames, inclusive. time={time}",
        range.start(),
        range.end(),
    )
    .is_ok()
    {
        callback.message(c"FilmJuicerFilmGrainTime", &text.0);
    }
    Status::FAILED
}

fn frame_position(time: f64) -> Result<(f64, u64), Status> {
    let time = if time.is_finite() { time } else { 0.0 };
    // Binary64 INT64_MAX rounds to the excluded upper endpoint. These exact
    // powers of two define the floor-to-i64 domain without a saturating cast.
    if !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&time) {
        return Err(Status::FATAL);
    }
    Ok((time, time.floor() as i64 as u64))
}

fn is_allocation(error: &state::Error) -> bool {
    use film_juicer_core::assets::{AssetError, DerivedError, GrainV2Error};
    use film_juicer_core::data_io::{ReadError, ReadErrorKind};
    use film_juicer_core::{film, illuminant, profile, reconstruction};

    match error {
        state::Error::CaptureFailed(failure) => {
            failure.kind() == state::CaptureFailureKind::Allocation
        }
        state::Error::Preparation(PrepareError::Asset(AssetError::Derived(
            DerivedError::Illuminant { error, .. },
        ))) => error.kind() == illuminant::ErrorKind::Capacity,
        state::Error::Preparation(error) => matches!(
            error,
            PrepareError::ContentsAllocation(_)
                | PrepareError::Asset(AssetError::GrainV2(
                    _,
                    GrainV2Error::Allocation(_) | GrainV2Error::OwnerAllocation,
                ))
                | PrepareError::Asset(AssetError::Derived(DerivedError::IlluminantCurveAllocation))
                | PrepareError::Asset(AssetError::CsvSource {
                    error: ReadError {
                        kind: ReadErrorKind::Capacity,
                        ..
                    },
                    ..
                })
                | PrepareError::Development(film::Error::Allocation)
                | PrepareError::ReferenceWhite(reconstruction::Error::AllocationFailure)
                | PrepareError::Dir {
                    error: film::dir::Error::Allocation | film::dir::Error::Size,
                    ..
                }
                | PrepareError::Tc {
                    error: reconstruction::TcError::AllocationFailure,
                    ..
                }
                | PrepareError::PrintDevelopment(profile::PrintDensityError::Capacity)
        ),
        state::Error::Uninitialized
        | state::Error::Capturing
        | state::Error::RefreshRequired
        | state::Error::InvalidCaptureTicket
        | state::Error::InvalidCaptureOperation
        | state::Error::Poisoned => false,
    }
}

fn admission_error(
    error: &state::Error,
    rendered_extent: Domain,
    scale: [f64; 2],
    message: impl FnOnce(&CStr, &str),
) -> Status {
    if matches!(
        error,
        state::Error::Uninitialized | state::Error::RefreshRequired | state::Error::Capturing
    ) {
        return Status::FAILED;
    }
    if is_allocation(error) {
        return Status::MEMORY;
    }
    let mut text = AdmissionText(String::new());
    let diagnostic = write!(text, "{error}").and_then(|()| {
        if matches!(
            error,
            state::Error::Preparation(PrepareError::GrainV2Footprint { .. })
        ) {
            write!(
                text,
                " (rendered={}x{}, action_scale={scale:?})",
                rendered_extent.width, rendered_extent.height,
            )
        } else {
            Ok(())
        }
    });
    if diagnostic.is_ok() {
        message(c"FilmJuicerRenderAdmission", &text.0);
    }
    Status::FATAL
}

fn cutoff(callback: &Callback<'_>, owner: &super::instance::Owner) -> Result<(), Status> {
    let access = callback.parameter_access(&owner.handles);
    let film = access.profile_key(ParamId::FilmProfileKey, b"kodak_portra_400")?;
    let print = access.profile_key(ParamId::PrintProfileKey, b"kodak_portra_endura")?;
    // Diagnostic allocation can return MEMORY even when tracing is disabled.
    let capacity = 192usize
        .checked_add(film.len())
        .and_then(|size| size.checked_add(print.len()))
        .ok_or(Status::MEMORY)?;
    let mut diagnostic = Vec::new();
    diagnostic
        .try_reserve_exact(capacity)
        .map_err(|_| Status::MEMORY)?;
    diagnostic.extend_from_slice(b"FATAL: SpektrafilmPixelPipelineNotImplementedForPhase1A at JuicerEffect::render backend=non-cuda filmProfileKey=");
    diagnostic.extend_from_slice(&film);
    diagnostic.extend_from_slice(b" printProfileKey=");
    diagnostic.extend_from_slice(&print);
    cuda::edge::trace_cutoff(&diagnostic);
    // Claim delivery before calling the host, which may reenter this instance.
    if !owner
        .reported_cuda_requirement
        .swap(true, Ordering::Relaxed)
    {
        callback.message(
            c"FilmJuicerCudaRequired",
            "Film-Juicer requires CUDA to render.",
        );
    }
    Err(Status::FATAL)
}

pub(super) fn run(callback: &Callback<'_>) -> Result<(), Status> {
    let owner = callback.instance()?;
    owner.require_live()?;
    let args = callback.render_args()?;
    if !args.cuda {
        return cutoff(callback, owner);
    }
    owner
        .reported_cuda_requirement
        .store(false, Ordering::Relaxed);
    // Declaration order makes Output release before Source on every return.
    let source = callback.fetch_image(&owner.handles, 0, args.time)?;
    let destination = callback.fetch_image(&owner.handles, 1, args.time)?;
    let (Some(source), Some(destination)) = (&source, &destination) else {
        return Ok(());
    };
    let trace_flags = cuda::edge::frame_trace_flags();
    if !source.float_path {
        return Err(Status::FATAL);
    }
    let mut window = args.window;
    if window[0] == window[2] && window[1] == window[3] {
        window = source.bounds;
    }
    if window[2] <= window[0] || window[3] <= window[1] {
        return Ok(());
    }
    let rendered_extent = domain(source.bounds)?;
    let assets = owner.loaded.runtime().assets();
    let mut input = owner.state.frame_input();
    if matches!(
        input,
        Err(state::Error::Uninitialized | state::Error::RefreshRequired)
    ) {
        let captured =
            owner.render_capture(callback, matches!(input, Err(state::Error::Uninitialized)))?;
        input = match captured {
            Some(input) => Ok(input),
            None => owner.state.frame_input(),
        };
    }
    if matches!(input, Err(state::Error::Capturing)) {
        let captured = owner.render_read(callback)?;
        input = match captured {
            Some(input) => Ok(input),
            None => owner.state.frame_input(),
        };
    }
    let input = match input {
        Ok(input) if input.is_print() => Ok(owner.sample_preflash(callback, input, args.time)?),
        input => input,
    };
    let film = input
        .as_ref()
        .map_or(Selection::Legacy, state::FrameInput::grain_v2);
    let film_active = film.controls().is_some();
    let thumbnail = input.is_ok() && callback.thumbnail(&owner.handles);
    let film_mapping = if film_active && !thumbnail {
        if !cuda::GRAIN_V2_TIME_RANGE.contains(&args.time) {
            return Err(grain_v2_time_error(callback, args.time));
        }
        let canonical = callback.canonical_region(&owner.handles, args.time)?;
        let Some(mapping) = complete_frame_mapping(&args, source, destination, window, canonical)
        else {
            return Err(grain_v2_geometry_error(
                callback,
                &args,
                source,
                destination,
                window,
                canonical,
            ));
        };
        Some(mapping)
    } else {
        None
    };

    let render_frame = if thumbnail {
        film_juicer_core::recipe::RenderFrame::Thumbnail
    } else {
        film_juicer_core::recipe::RenderFrame::Ordinary(Raster {
            rendered_long_edge_px: rendered_extent.width.max(rendered_extent.height),
            candidate_full_grid: film_mapping
                .as_ref()
                .and_then(|mapping| mapping.candidate_full_grid),
        })
    };
    let film_canonical = film_mapping.map(|mapping| mapping.canonical);
    let admitted = match input {
        Ok(input) => owner.state.admit_frame(input, assets, render_frame),
        Err(error) => Err(error),
    };
    let admitted = admitted.map_err(|error| {
        admission_error(&error, rendered_extent, args.scale, |id, text| {
            callback.message(id, text);
        })
    })?;
    let state = admitted.as_ref();
    let print = matches!(
        state.development().route(),
        ScanRoute::NegativePrint | ScanRoute::PositivePrint
    );
    if print && window != source.bounds {
        return Err(Status::FATAL);
    }
    if state.optics().highlight_boost().is_some()
        && (source.definition != source.bounds
            || destination.bounds != source.bounds
            || window != source.bounds)
    {
        callback.message(
            c"FilmJuicerHighlightBoost",
            "Highlight reconstruction requires the full source region, output image and render window.",
        );
        return Err(Status::FATAL);
    }
    let policy = cuda::FramePolicy::prepare(state, rendered_extent).map_err(|diagnostic| {
        callback.message(c"FilmJuicerRenderAdmission", &diagnostic);
        Status::FATAL
    })?;
    let mut effects = cuda::sys::FjEffectsGeometry {
        pixel_definition: cuda::sys::FjExtent {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        },
        canonical_x: 0.0,
        canonical_y: 0.0,
        canonical_width: 0.0,
        canonical_height: 0.0,
        scale_x: 0.0,
        scale_y: 0.0,
        pixel_aspect_ratio: 0.0,
    };
    if state.effects().active() {
        let canonical = match film_canonical {
            Some(region) => region,
            None => callback.canonical_region(&owner.handles, args.time)?,
        };
        let scale = source.scale;
        // Pre-resized preview images can report unit image scales. Dust and
        // scratches use the action scale when it describes the complete raster.

        let scale = if film.selected()
            && (film_canonical.is_some()
                || complete_frame_mapping(&args, source, destination, window, canonical).is_some())
        {
            args.scale
        } else {
            scale
        };
        let definition = domain(source.definition)?;
        effects = cuda::sys::FjEffectsGeometry {
            pixel_definition: cuda::sys::FjExtent {
                x: definition.x,
                y: definition.y,
                width: definition.width,
                height: definition.height,
            },
            canonical_x: canonical[0],
            canonical_y: canonical[1],
            canonical_width: canonical[2] - canonical[0],
            canonical_height: canonical[3] - canonical[1],
            scale_x: scale[0],
            scale_y: scale[1],
            pixel_aspect_ratio: source.pixel_aspect_ratio,
        };
    }
    let frame_rate = callback.frame_rate(&owner.handles)?;
    let frame_rate = if frame_rate.is_finite() && frame_rate > 0.0 {
        frame_rate
    } else {
        0.0
    };
    let (time, frame_token) = frame_position(args.time)?;
    let frame_flags = trace_flags
        | if thumbnail {
            cuda::sys::FJ_FRAME_THUMBNAIL
        } else {
            0
        };
    callback.render_native(
        owner,
        state,
        source,
        destination,
        &args,
        window,
        &policy,
        time,
        frame_token,
        frame_rate,
        effects,
        frame_flags,
    )
}

#[cfg(test)]
mod tests {
    use super::{admission_error, domain, frame_position, state};
    use crate::ofx::sys::{kOfxStatErrFatal, kOfxStatErrMemory, kOfxStatFailed};
    use film_juicer_core::assets::{AssetError, CsvSource, DerivedError, GrainV2Error, GrainV2Stock};
    use film_juicer_core::data_io::{ReadError, ReadErrorKind};
    use film_juicer_core::recipe::PrepareError;
    use film_juicer_core::{film, profile, reconstruction, route::ScanRoute};

    #[test]
    fn render_admission_allocation_returns_memory_without_a_message() {
        let reserve = || Vec::<u8>::new().try_reserve_exact(usize::MAX).unwrap_err();
        let bank = |error| PrepareError::Asset(AssetError::GrainV2(GrainV2Stock::Portra400, error));
        let dir = |error| PrepareError::Dir {
            error,
            route: ScanRoute::NegativeDirect,
            stock: "kodak_portra_400".to_owned(),
        };
        let errors = [
            PrepareError::ContentsAllocation(reserve()),
            bank(GrainV2Error::Allocation(reserve())),
            bank(GrainV2Error::OwnerAllocation),
            PrepareError::Asset(DerivedError::IlluminantCurveAllocation.into()),
            PrepareError::Asset(AssetError::CsvSource {
                source: CsvSource::Canon24F28Is,
                error: ReadError {
                    path: "filters/lens_transmission/canon/canon_24_f28_is.csv".into(),
                    kind: ReadErrorKind::Capacity,
                },
            }),
            PrepareError::Development(film::Error::Allocation),
            PrepareError::ReferenceWhite(reconstruction::Error::AllocationFailure),
            dir(film::dir::Error::Allocation),
            dir(film::dir::Error::Size),
            PrepareError::Tc {
                method: film::input::Method::Athanor2027,
                error: reconstruction::TcError::AllocationFailure,
            },
            PrepareError::PrintDevelopment(profile::PrintDensityError::Capacity),
        ]
        .into_iter()
        .map(state::Error::Preparation)
        .chain(std::iter::once(state::Error::CaptureFailed(
            state::CaptureFailure::new(
                state::CaptureFailureKind::Allocation,
                "parameter capture allocation failed",
            ),
        )));
        let extent = domain([0, 0, 16, 8]).unwrap();
        for error in errors {
            let status = admission_error(&error, extent, [1.0; 2], |id, text| {
                panic!("unexpected message {id:?}: {text}");
            });
            assert_eq!(status.code(), kOfxStatErrMemory, "{error}");
        }
    }

    #[test]
    fn render_admission_failure_reports_malformed_bank_and_contained_panic() {
        let extent = domain([0, 0, 16, 8]).unwrap();
        for (error, expected) in [
            (
                PrepareError::Asset(AssetError::GrainV2(
                    GrainV2Stock::Portra400,
                    GrainV2Error::Invalid("word count"),
                )),
                "Grain v2 for kodak_portra_400: invalid word count",
            ),
            (
                PrepareError::Input(film::input::Error::Panic(
                    film::input::Operation::Sensitivity,
                )),
                "asset boundary panic",
            ),
        ] {
            let mut messages = Vec::new();
            let status = admission_error(
                &state::Error::Preparation(error),
                extent,
                [1.0; 2],
                |id, text| {
                    messages.push((id.to_owned(), text.to_owned()));
                },
            );
            assert_eq!(status.code(), kOfxStatErrFatal);
            assert_eq!(
                messages,
                [(c"FilmJuicerRenderAdmission".to_owned(), expected.to_owned())]
            );
        }
    }

    #[test]
    fn render_admission_reports_selected_lens_cause_and_rejects_the_new_frame() {
        use film_juicer_core::assets::Assets;
        use film_juicer_core::capture;
        use film_juicer_core::recipe::{LensOperation, RenderFrame};
        use std::{
            fs,
            path::{Path, PathBuf},
        };

        struct Directory(PathBuf);
        impl Drop for Directory {
            fn drop(&mut self) {
                fs::remove_dir_all(&self.0).expect("remove render admission test directory");
            }
        }

        let repository = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let root = std::env::var_os("JUICER_TEST_ARTIFACT_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| repository.join("out/validation/rust-plugin"));
        let directory =
            Directory(root.join(format!("render-admission-lens-{}", std::process::id())));
        for path in [
            "cie1931_2deg.csv",
            "profiles/kodak_portra_400.json",
            "profiles/kodak_portra_endura.json",
            "luts/spectral_upsampling/mallett2019_basis.npy",
            "illuminants/D55.csv",
            "illuminants/D50.csv",
            "filters/heat_absorbing/schott/KG3.csv",
        ] {
            let target = directory.0.join(path);
            fs::create_dir_all(target.parent().unwrap()).unwrap();
            fs::copy(repository.join("Resources").join(path), target).unwrap();
        }
        let lens = directory
            .0
            .join("filters/lens_transmission/canon/canon_24_f28_is.csv");
        fs::create_dir_all(lens.parent().unwrap()).unwrap();
        fs::write(lens, "380, 95\n775, 95\n").unwrap();
        let assets = Assets::new(directory.0.clone());
        let publication = state::Publication::new();
        let params = |enlarger_illuminant| capture::Params {
            film_profile_key: "kodak_portra_400".into(),
            print_profile_key: "kodak_portra_endura".into(),
            spectral_upsampling_mode: 1,
            enlarger_illuminant,
            ..capture::defaults()
        };
        let publish = |params, mode, identity| {
            let state::CaptureStart::Started { capture } = publication.begin_capture(mode).unwrap()
            else {
                panic!("expected a new capture");
            };
            let state::SnapshotStart::Ready { write_revision } =
                publication.begin_snapshot(capture).unwrap()
            else {
                panic!("expected to read snapshot");
            };
            publication
                .install_frame(capture, write_revision, params, identity)
                .unwrap();
        };
        let frame = RenderFrame::Ordinary(film::grain::grain_v2::Raster {
            rendered_long_edge_px: 1920,
            candidate_full_grid: None,
        });
        publish(params(3), state::CaptureMode::Initial, 1);
        let healthy = publication
            .admit_render_frame(publication.frame_input().unwrap(), &assets, frame)
            .unwrap();
        assert_eq!(healthy.development().route(), ScanRoute::NegativePrint);

        publish(params(4), state::CaptureMode::Change, 2);
        let Err(
            error @ state::Error::Preparation(PrepareError::LensIlluminant {
                operation: LensOperation::PrintEnlarger,
                ..
            }),
        ) = publication.admit_render_frame(publication.frame_input().unwrap(), &assets, frame)
        else {
            panic!("expected the new snapshot to fail admission");
        };
        let mut messages = Vec::new();
        let status = admission_error(
            &error,
            domain([0, 0, 16, 8]).unwrap(),
            [1.0; 2],
            |id, text| {
                messages.push((id.to_owned(), text.to_owned()));
            },
        );
        assert_eq!(status.code(), kOfxStatErrFatal);
        assert_eq!(messages, [(c"FilmJuicerRenderAdmission".to_owned(),
            "Film-Juicer could not prepare the print enlarger illuminant. Canon 24 F2.8 IS lens filter produced a nonfinite value at sample 80 (780 nm).".to_owned(),
        )]);
        assert_eq!(healthy.development().route(), ScanRoute::NegativePrint);
    }

    #[test]
    fn render_admission_without_a_snapshot_returns_failed_without_a_message() {
        let extent = domain([0, 0, 16, 8]).unwrap();
        for error in [
            state::Error::Uninitialized,
            state::Error::RefreshRequired,
            state::Error::Capturing,
        ] {
            let status = admission_error(&error, extent, [1.0; 2], |id, text| {
                panic!("unexpected message {id:?}: {text}");
            });
            assert_eq!(status.code(), kOfxStatFailed);
        }
    }

    #[test]
    fn grain_v2_aperture_geometry_matches_native_wire_vectors() {
        use film_juicer_core::{
            assets::Assets,
            capture,
            film::grain::grain_v2::{Controls, ProxyGrid, Raster, Selection},
            recipe::{self, RenderFrame},
            route::ScanRoute,
        };
        use std::path::Path;

        let mut rows = include_str!("../../../../tests/grain/film-aperture-geometry.txt").lines();
        assert_eq!(rows.next(), Some("film-aperture-geometry-v1"));
        let assets = Assets::new(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let mut count = 0;
        for row in rows {
            let mut fields = row.split_whitespace();
            let name = fields.next().unwrap();
            let print = fields.next().unwrap() == "1";
            let canonical: [f64; 4] =
                std::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
            let bounds: [i32; 4] = std::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
            let scale: [f64; 2] = std::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
            let integrated = fields.next().unwrap() == "1";
            let pitch: f32 = fields.next().unwrap().parse().unwrap();
            let extent: [f64; 2] = std::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
            let step: [f64; 2] = std::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
            let origin: [f64; 2] = std::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
            let border: [u8; 4] =
                std::array::from_fn(|_| fields.next().map_or(0, |s| s.parse().unwrap()));
            assert_eq!(fields.next(), None, "{name}");
            let size: [i32; 2] = std::array::from_fn(|axis| bounds[axis + 2] - bounds[axis]);
            let candidate_full_grid = if name == "border-direct" {
                // Exercise the settled explicit raster case for an empty leading cell.
                Some(ProxyGrid {
                    extent: [3840., 16.],
                    step: [4.; 2],
                    origin: [0., -4.],
                    size,
                })
            } else {
                super::complete_frame_mapping_for_bounds(
                    scale,
                    bounds,
                    canonical,
                    scale[0] == scale[1],
                )
                .unwrap_or_else(|| panic!("invalid OFX geometry for {name}"))
                .candidate_full_grid
            };
            let raster = Raster {
                rendered_long_edge_px: size[0].max(size[1]),
                candidate_full_grid,
            };
            let mut params = capture::defaults();
            params.film_profile_key = "kodak_portra_400".into();
            params.print_profile_key = "kodak_portra_endura".into();
            params.scan_route = if print {
                ScanRoute::NegativePrint
            } else {
                ScanRoute::NegativeDirect
            };
            params.camera_film_format_long_edge_mm = 36.0;
            params.grain_v2 = Selection::GrainV2(Controls {
                amount_ev: 0.0,
                texel_pitch_um: 1.0,
                chroma_fraction: 1.0,
            });
            let state = recipe::prepare_for_frame(&assets, &params, RenderFrame::Ordinary(raster))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            use crate::cuda::{self, sys};
            let [x1, y1, x2, y2] = bounds;
            let rect = sys::FjRect { x1, y1, x2, y2 };
            let image = sys::FjImage {
                address: 0,
                bounds: rect,
                row_bytes: 0,
                components: 4,
                depth: 0,
            };
            let raw = sys::FjFrame {
                source: image,
                destination: image,
                render_window: rect,
                full_frame_extent: rect,
                stream: 0,
                flags: 0,
                pixel_size_um: 0.,
                time_frames: 37.375,
                frame_rate: 24.,
                session_seed: 42,
                clip_token: 0x1234,
                effects_geometry: sys::FjEffectsGeometry {
                    pixel_definition: sys::FjExtent {
                        x: x1,
                        y: y1,
                        width: size[0],
                        height: size[1],
                    },
                    canonical_x: canonical[0],
                    canonical_y: canonical[1],
                    canonical_width: canonical[2] - canonical[0],
                    canonical_height: canonical[3] - canonical[1],
                    scale_x: scale[0],
                    scale_y: scale[1],
                    pixel_aspect_ratio: 1.,
                },
            };
            let film = cuda::projected_grain_v2(&state, &raw)
                .unwrap_or_else(|| panic!("Film ABI projection inactive for {name}"));
            assert_eq!(
                (film.seed, film.next_seed),
                (1_764_135_136, 195_565_897),
                "{name}"
            );
            assert_eq!(film.temporal_fraction, 0.375, "{name}");
            assert_eq!(film.pitch, 37.5, "{name}");
            assert_eq!(film.sample_pitch, pitch, "{name}");
            assert_eq!(film.calibrated_border, border, "{name}");
            assert_eq!(film.sample_extent, extent, "{name}");
            assert_eq!(film.sample_step, step, "{name}");
            assert_eq!(film.sample_origin, origin, "{name}");
            assert_eq!(film.sample_step[0] > 0., integrated, "{name}");
            count += 1;
        }
        assert_eq!(count, 8);
    }

    #[test]
    fn frame_positions() {
        // Independently frozen binary64 inputs and literal token expectations.
        // No out-of-domain native conversion is executed as an oracle.
        let cases = [
            ("lower_outside", 0xc3e0_0000_0000_0001, None),
            (
                "lower_boundary",
                0xc3e0_0000_0000_0000,
                Some(0x8000_0000_0000_0000),
            ),
            (
                "lower_inside",
                0xc3df_ffff_ffff_ffff,
                Some(0x8000_0000_0000_0400),
            ),
            (
                "upper_inside",
                0x43df_ffff_ffff_ffff,
                Some(0x7fff_ffff_ffff_fc00),
            ),
            ("upper_boundary", 0x43e0_0000_0000_0000, None),
            ("upper_outside", 0x43e0_0000_0000_0001, None),
            ("finite_max", 0x7fef_ffff_ffff_ffff, None),
            ("finite_min", 0xffef_ffff_ffff_ffff, None),
            ("positive_zero", 0x0000_0000_0000_0000, Some(0)),
            ("negative_zero", 0x8000_0000_0000_0000, Some(0)),
            ("negative_half", 0xbfe0_0000_0000_0000, Some(u64::MAX)),
            (
                "below_negative_one",
                0xbff0_0000_0000_0001,
                Some(u64::MAX - 1),
            ),
            ("below_positive_one", 0x3fef_ffff_ffff_ffff, Some(0)),
            ("nan", 0x7ff8_0000_0000_0000, Some(0)),
            ("positive_infinity", 0x7ff0_0000_0000_0000, Some(0)),
            ("negative_infinity", 0xfff0_0000_0000_0000, Some(0)),
        ];
        let mut completed_cases = std::collections::BTreeSet::new();
        for (id, bits, expected) in cases {
            let input = f64::from_bits(bits);
            let position = frame_position(input);
            match expected {
                None => assert_eq!(position.expect_err(id).code(), kOfxStatErrFatal, "{id}"),
                Some(token) => {
                    let (time, actual_token) = position.expect(id);
                    assert_eq!(actual_token, token, "frame token for {id}");
                    assert_eq!(
                        time.to_bits(),
                        if input.is_finite() { bits } else { 0 },
                        "returned time bits for {id}"
                    );
                }
            }
            assert!(
                completed_cases.insert(id),
                "repeated frame-position case: {id}"
            );
        }
        assert_eq!(completed_cases.len(), 16, "completed frame-position cases");
    }
}
