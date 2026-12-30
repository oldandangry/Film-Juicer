//! Real allocation failures at the Portra cache and Grain v2 preparation boundaries.

#![deny(unsafe_code)]

use std::alloc::Layout;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::sync::atomic::AtomicUsize;

use film_juicer_core::assets::{
    AssetError, Assets, GrainV2Stock, GrainV2Bank, GrainV2Error, GrainV2Table,
};
use film_juicer_core::capture;
use film_juicer_core::film::grain::grain_v2::{Controls, Raster, Selection};
use film_juicer_core::recipe::{self, RenderFrame, PrepareError};
use film_juicer_core::route::ScanRoute;
use triomphe::Arc;

#[expect(
    unsafe_code,
    reason = "test-only injection at the real allocator boundary"
)]
mod allocation_fault {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FaultAllocator;
    static FAIL_ALIGNMENT: AtomicUsize = AtomicUsize::new(0);
    static SKIP_MATCHES: AtomicUsize = AtomicUsize::new(0);
    static FAIL_SIZE: AtomicUsize = AtomicUsize::new(0);

    // SAFETY: Successful allocations and all deallocations use System with the
    // original layout. A fault reports failure by returning null.
    unsafe impl GlobalAlloc for FaultAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if layout.align() == FAIL_ALIGNMENT.load(Ordering::Relaxed)
                && layout.size() == FAIL_SIZE.load(Ordering::Relaxed)
                && SKIP_MATCHES
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_sub(1))
                    .is_err()
                && FAIL_SIZE
                    .compare_exchange(layout.size(), 0, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
            {
                return ptr::null_mut();
            }
            // SAFETY: The caller supplies a valid nonzero allocation layout.
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            // SAFETY: The caller supplies the original System pointer and layout.
            unsafe { System.dealloc(pointer, layout) }
        }
    }

    #[global_allocator]
    static ALLOCATOR: FaultAllocator = FaultAllocator;

    // A path buffer can have the same size as the owner. Match alignment too.
    // This binary runs one test so no other test can consume the armed fault.
    pub fn fail_once<T>(layout: Layout, operation: impl FnOnce() -> T) -> T {
        fail_after(layout, 0, operation)
    }

    pub fn fail_after<T>(layout: Layout, matches: usize, operation: impl FnOnce() -> T) -> T {
        SKIP_MATCHES.store(matches, Ordering::Relaxed);
        let size = layout.size();
        FAIL_ALIGNMENT.store(layout.align(), Ordering::Relaxed);
        FAIL_SIZE.store(size, Ordering::Relaxed);
        let result = operation();
        assert_eq!(
            FAIL_SIZE.swap(0, Ordering::Relaxed),
            0,
            "{size}-byte allocation was not reached"
        );
        result
    }
}

fn shared_owner_layout<T>() -> Layout {
    // triomphe 0.1.17 uses a repr(C) atomic count followed by the value.
    Layout::new::<AtomicUsize>()
        .extend(Layout::new::<T>())
        .unwrap()
        .0
        .pad_to_align()
}

#[test]
fn portra_allocation_failure_preserves_cache_and_retry() {
    use allocation_fault::fail_once;

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let resource = root.join("Resources");
    let assets = Assets::new(resource.clone());
    let mut params = capture::defaults();
    params.film_profile_key = "kodak_portra_400".into();
    params.scan_route = ScanRoute::NegativeDirect;
    params.spectral_upsampling_mode = 1;
    params.camera_film_format_long_edge_mm = 8.0;
    params.grain_v2 = Selection::GrainV2(Controls {
        amount_ev: 0.0,
        texel_pitch_um: 4.0,
        chroma_fraction: 1.0,
    });
    let frame = RenderFrame::Ordinary(Raster {
        rendered_long_edge_px: 4_000,
        candidate_full_grid: None,
    });
    let prepare = || recipe::prepare_for_frame(&assets, &params, frame);
    let bank = assets.grain_v2_bank(GrainV2Stock::Portra400).unwrap();
    assert!(Arc::ptr_eq(
        &bank,
        &assets.grain_v2_bank(GrainV2Stock::Portra400).unwrap()
    ));
    assets.film(&params.film_profile_key).unwrap();
    // Exercise the real frame admission path. The first 256-float table
    // allocated by nonzero negative development belongs to the Legacy layers.
    {
        use film_juicer_core::film::{self, Processing};
        use film_juicer_core::state::{self, Publication};
        let publication = Publication::new();
        let frame_input = |stops: f64| {
            let mut controls = capture::defaults();
            controls.film_profile_key = "kodak_portra_400".into();
            controls.scan_route = ScanRoute::NegativeDirect;
            controls.spectral_upsampling_mode = 1;
            controls.grain.active = true;
            controls.grain.sublayers_active = true;
            let preflash = controls.preflash;
            publication.frame_input(
                controls,
                preflash,
                Processing::new(stops).unwrap(),
                stops.to_ne_bytes().to_vec(),
            )
        };
        let input = frame_input(0.0);
        let normal = publication
            .admit_render_frame(input, &assets, frame)
            .unwrap();
        let original = normal.development().hash();
        let develop = || {
            publication
                .admit_render_frame(frame_input(-1.25), &assets, frame)
                .map_err(Box::new)
        };
        let failure = fail_once(Layout::array::<f32>(256).unwrap(), develop);
        assert!(matches!(
            failure.as_ref().err().map(Box::as_ref),
            Some(state::Error::Preparation(PrepareError::Development(
                film::Error::Allocation
            )))
        ));
        assert!(std::sync::Arc::ptr_eq(
            &normal,
            &publication
                .admit_render_frame(frame_input(0.0), &assets, frame)
                .unwrap()
        ));
        let current = develop().unwrap();
        assert_ne!(current.development().hash(), original);
        assert!(current.development().density_curves_layers().is_some());
        assert_eq!(normal.development().hash(), original);
        // Isolate the DIR allocator from development, including the second
        // and third columns of each table. Retry against the same film.
        use film::dir::{self, starts};
        let build = || {
            dir::Recipe::new(
                current.development(),
                dir::capture_defaults(true, true),
                1.0,
            )
        };
        let expected = build().unwrap();
        for layout in [
            Layout::array::<f32>(256).unwrap(),
            Layout::array::<f64>(256).unwrap(),
            Layout::array::<f64>(4097).unwrap(),
        ] {
            for matches in 0..3 {
                assert!(matches!(
                    allocation_fault::fail_after(layout, matches, build),
                    Err(dir::Error::Allocation)
                ));
                assert_eq!(build().unwrap().tables(), expected.tables());
            }
        }
        let request = starts::Request::new(3.0, 13, 17).unwrap();
        assert_eq!(
            fail_once(Layout::array::<[f64; 3]>(30).unwrap(), || request.weights()),
            Err(starts::Error::Allocation)
        );
        assert_eq!(request.weights().unwrap().len(), 30);
    }
    let old_table = assets.grain_v2_table(&bank, 0.25).unwrap();

    let scratch = 17 * 128 * 128 * size_of::<f64>();
    let scratch_failure = fail_once(
        Layout::from_size_align(scratch, align_of::<f64>()).unwrap(),
        prepare,
    );
    assert!(matches!(
        scratch_failure,
        Err(PrepareError::Asset(AssetError::GrainV2(
            _,
            GrainV2Error::Allocation(_)
        )))
    ));
    assert!(Arc::ptr_eq(
        &old_table,
        &assets.grain_v2_table(&bank, 0.25).unwrap()
    ));

    let owner_failure = fail_once(shared_owner_layout::<GrainV2Table>(), prepare);
    assert!(matches!(
        owner_failure,
        Err(PrepareError::Asset(AssetError::GrainV2(
            _,
            GrainV2Error::OwnerAllocation
        )))
    ));
    assert!(Arc::ptr_eq(
        &old_table,
        &assets.grain_v2_table(&bank, 0.25).unwrap()
    ));

    let state = prepare().unwrap();
    let table = state.grain_v2().unwrap().table();
    assert_eq!(table.footprint().to_bits(), 0.5_f32.to_bits());
    assert!(std::ptr::eq(
        table,
        &*assets.grain_v2_table(&bank, 0.5).unwrap()
    ));

    let assets = Assets::new(resource.clone());
    let failed_bank = fail_once(shared_owner_layout::<GrainV2Bank>(), || {
        assets.grain_v2_bank(GrainV2Stock::Portra400)
    });
    assert!(matches!(
        failed_bank,
        Err(AssetError::GrainV2(_, GrainV2Error::OwnerAllocation))
    ));
    assert!(matches!(
        assets.grain_v2_bank(GrainV2Stock::Portra400),
        Err(AssetError::GrainV2(_, GrainV2Error::OwnerAllocation))
    ));

    let assets = Assets::new(resource);
    let sums_bytes = 3 * 17 * 257 * 257 * size_of::<f32>();
    let error = fail_once(
        Layout::from_size_align(sums_bytes, align_of::<f32>()).unwrap(),
        || assets.grain_v2_bank(GrainV2Stock::Portra400),
    )
    .unwrap_err();
    let cause = error
        .source()
        .unwrap()
        .downcast_ref::<GrainV2Error>()
        .unwrap();
    assert!(matches!(cause, GrainV2Error::Allocation(_)));
    assert!(cause.source().is_some());
    assert!(matches!(
        assets.grain_v2_bank(GrainV2Stock::Portra400),
        Err(AssetError::GrainV2(_, GrainV2Error::Allocation(_)))
    ));

    let scratch = std::env::var_os("JUICER_TEST_ARTIFACT_DIR")
        .map_or_else(
            || root.join("out/validation/rust-core"),
            std::path::PathBuf::from,
        )
        .join(format!("portra-allocation-{}", std::process::id()));
    let bank_dir = scratch.join("grain/portra-400");
    fs::create_dir_all(&bank_dir).unwrap();
    let assets = Assets::new(scratch.clone());
    let failed_io_error = fail_once(shared_owner_layout::<std::io::Error>(), || {
        assets.grain_v2_bank(GrainV2Stock::Portra400)
    });
    assert!(matches!(
        failed_io_error,
        Err(AssetError::GrainV2(_, GrainV2Error::OwnerAllocation))
    ));
    assert!(matches!(
        assets.grain_v2_bank(GrainV2Stock::Portra400),
        Err(AssetError::GrainV2(_, GrainV2Error::OwnerAllocation))
    ));

    fs::write(bank_dir.join("manifest.json"), b"{").unwrap();
    let assets = Assets::new(scratch.clone());
    let failed_manifest_error = fail_once(shared_owner_layout::<serde_json::Error>(), || {
        assets.grain_v2_bank(GrainV2Stock::Portra400)
    });
    assert!(matches!(
        failed_manifest_error,
        Err(AssetError::GrainV2(_, GrainV2Error::OwnerAllocation))
    ));
    assert!(matches!(
        assets.grain_v2_bank(GrainV2Stock::Portra400),
        Err(AssetError::GrainV2(_, GrainV2Error::OwnerAllocation))
    ));
    fs::remove_dir_all(scratch).unwrap();
}
