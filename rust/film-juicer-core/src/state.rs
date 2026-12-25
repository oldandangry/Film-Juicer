//! Per-instance publication of complete, immutable render states.

use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::assets::Assets;
use crate::capture::{Params, PreflashControls};
use crate::film::Processing;
use crate::film::grain::grain_v2::{Raster, Selection};
use crate::recipe::{self, PrepareError, RenderState};

#[derive(Debug)]
pub enum Error {
    FrameOwner,
    Preparation(PrepareError),
    Poisoned,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FrameOwner => f.write_str("frame controls belong to another publication"),
            Self::Preparation(error) => error.fmt(f),
            Self::Poisoned => f.write_str("render publication synchronization blocked or poisoned"),
        }
    }
}
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Preparation(error) => Some(error),
            Self::FrameOwner | Self::Poisoned => None,
        }
    }
}

/// One frame's complete reading. The key records the reader's original values,
/// independent of the capture and render hashes.
#[cfg_attr(test, derive(Clone))]
pub struct FrameInput<'a> {
    publication: &'a Publication,
    params: Params,
    preflash: PreflashControls,
    processing: Processing,
    controls_key: Vec<u8>,
}
impl FrameInput<'_> {
    pub fn grain_v2(&self) -> Selection {
        self.params.grain_v2
    }
}

#[derive(PartialEq)]
struct ReuseKey {
    controls: Vec<u8>,
    grain_v2_raster: Option<Raster>,
}

struct Published {
    key: ReuseKey,
    state: Arc<RenderState>,
}
#[derive(Default)]
struct State {
    published: Option<Published>,
    blocked: bool,
}
impl State {
    fn matching(&self, key: &ReuseKey) -> Option<&Arc<RenderState>> {
        self.published
            .as_ref()
            .filter(|published| published.key == *key)
            .map(|published| &published.state)
    }
}

/// The rebuild gate precedes the short state lock. Host calls, preparation
/// and destruction of retired render states happen outside the state lock.
#[derive(Default)]
pub struct Publication {
    state: Mutex<State>,
    rebuild: Mutex<()>,
}
impl Publication {
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> Result<MutexGuard<'_, State>, Error> {
        let state = self.state.lock().map_err(|_| Error::Poisoned)?;
        if state.blocked || self.rebuild.is_poisoned() {
            return Err(Error::Poisoned);
        }
        Ok(state)
    }

    pub fn require_live(&self) -> Result<(), Error> {
        drop(self.lock()?);
        Ok(())
    }

    pub fn block(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.blocked = true;
        }
    }

    pub fn frame_input(
        &self,
        params: Params,
        preflash: PreflashControls,
        processing: Processing,
        controls_key: Vec<u8>,
    ) -> FrameInput<'_> {
        FrameInput {
            publication: self,
            params,
            preflash,
            processing,
            controls_key,
        }
    }

    pub fn admit_render_frame(
        &self,
        input: FrameInput<'_>,
        assets: &Assets,
        frame: recipe::RenderFrame,
    ) -> Result<Arc<RenderState>, Error> {
        let preflash = input.preflash;
        let processing = input.processing;
        self.admit_frame_with(input, frame, |params, previous| {
            #[cfg(any(test, feature = "publication-test-support"))]
            test_support::pause_preparation();
            recipe::prepare_for_frame_with_previous(
                assets, params, preflash, frame, previous, processing,
            )
        })
    }

    #[cfg(test)]
    pub(crate) fn admit_render_frame_with(
        &self,
        input: FrameInput<'_>,
        frame: recipe::RenderFrame,
        prepare: impl FnOnce(&Params) -> Result<RenderState, PrepareError>,
    ) -> Result<Arc<RenderState>, Error> {
        self.admit_frame_with(input, frame, |params, _| prepare(params))
    }

    fn admit_frame_with(
        &self,
        input: FrameInput<'_>,
        frame: recipe::RenderFrame,
        prepare: impl FnOnce(&Params, Option<&RenderState>) -> Result<RenderState, PrepareError>,
    ) -> Result<Arc<RenderState>, Error> {
        if !std::ptr::eq(input.publication, self) {
            return Err(Error::FrameOwner);
        }
        let FrameInput {
            params,
            controls_key,
            ..
        } = input;
        let prepare = |previous: Option<&RenderState>| {
            prepare(&params, previous).map(Arc::new).map_err(|error| {
                if error.is_panic() {
                    self.block();
                }
                Error::Preparation(error)
            })
        };
        let raster = match frame {
            recipe::RenderFrame::Thumbnail => {
                self.require_live()?;
                return prepare(None);
            }
            recipe::RenderFrame::Ordinary(raster) => raster,
        };
        let key = ReuseKey {
            controls: controls_key,
            grain_v2_raster: params.grain_v2.controls().map(|_| raster),
        };
        if let Some(published) = self.lock()?.matching(&key) {
            return Ok(Arc::clone(published));
        }
        #[cfg(any(test, feature = "publication-test-support"))]
        test_support::observe_rebuild_contention(&self.rebuild);
        let _rebuild = self.rebuild.lock().map_err(|_| Error::Poisoned)?;
        let previous = {
            let state = self.lock()?;
            if let Some(published) = state.matching(&key) {
                return Ok(Arc::clone(published));
            }
            state
                .published
                .as_ref()
                .filter(|published| published.key.grain_v2_raster == key.grain_v2_raster)
                .map(|published| Arc::clone(&published.state))
        };
        let candidate = prepare(previous.as_deref())?;
        drop(previous);
        let retired = self.lock()?.published.replace(Published {
            key,
            state: Arc::clone(&candidate),
        });
        drop(retired);
        Ok(candidate)
    }
}

#[cfg(any(test, feature = "publication-test-support"))]
#[doc(hidden)]
pub mod test_support {
    use std::cell::Cell;
    use std::sync::{Mutex, TryLockError, mpsc};
    use std::time::Duration;

    struct PreparationPause {
        entered: mpsc::Sender<()>,
        resume: mpsc::Receiver<()>,
    }

    thread_local! {
        static REBUILD_WAITER: Cell<Option<mpsc::SyncSender<()>>> = const { Cell::new(None) };
        static PREPARATION_PAUSE: Cell<Option<PreparationPause>> = const { Cell::new(None) };
    }

    pub fn observe_next_rebuild_wait(observer: mpsc::SyncSender<()>) {
        REBUILD_WAITER.set(Some(observer));
    }

    pub fn pause_next_preparation(entered: mpsc::Sender<()>, resume: mpsc::Receiver<()>) {
        PREPARATION_PAUSE.set(Some(PreparationPause { entered, resume }));
    }

    pub(super) fn observe_rebuild_contention(rebuild: &Mutex<()>) {
        if let Some(waiting) = REBUILD_WAITER.take() {
            assert!(matches!(rebuild.try_lock(), Err(TryLockError::WouldBlock)));
            waiting.send(()).expect("contention observer disconnected");
        }
    }

    pub(super) fn pause_preparation() {
        if let Some(pause) = PREPARATION_PAUSE.take() {
            pause
                .entered
                .send(())
                .expect("preparation observer disconnected");
            pause
                .resume
                .recv_timeout(Duration::from_secs(10))
                .expect("preparation observer did not resume");
        }
    }
}

#[cfg(test)]
#[path = "../tests/support/calibration_directory.rs"]
mod calibration_directory;

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    use super::*;
    use crate::film;
    use crate::recipe::{self, PreparedRoute};
    use crate::recipe::test_support::{assets, output_boundary_weak, params};
    use crate::route::ScanRoute;

    const RENDEZVOUS: Duration = Duration::from_secs(10);
    const ORDINARY_RASTER: recipe::RenderFrame = recipe::RenderFrame::Ordinary(Raster {
        rendered_long_edge_px: 1920,
        candidate_full_grid: None,
    });

    fn direct() -> Params {
        params(ScanRoute::NegativeDirect, 1)
    }

    impl Publication {
        fn test_input(&self, identity: u64, params: Params) -> FrameInput<'_> {
            let preflash = params.preflash;
            self.frame_input(
                params,
                preflash,
                Processing::default(),
                identity.to_ne_bytes().to_vec(),
            )
        }

        fn admit_frame(
            &self,
            input: FrameInput<'_>,
            prepare: impl FnOnce(&Params) -> Result<RenderState, PrepareError>,
        ) -> Result<Arc<RenderState>, Error> {
            self.admit_render_frame_with(input, ORDINARY_RASTER, prepare)
        }
    }

    // Sample the retained arrays without cloning the tables.
    fn backing_words(state: &RenderState) -> [u32; 4] {
        [
            state.development().normalized_curves_cmy()[0][0].to_bits(),
            state.exposure_tables().weighted_xyz()[1][40].to_bits(),
            state.scanner().tables().weighted_xyz()[2][50].to_bits(),
            state.scanner().gamut().boundary().unwrap().cmax()[100].to_bits(),
        ]
    }
    #[test]
    fn matching_key_reuses_state() {
        let assets = assets();
        let publication = Publication::new();
        let input = publication.test_input(11, direct());
        let first = publication
            .admit_frame(input.clone(), |input| recipe::prepare(&assets, input))
            .unwrap();
        let curves = first.development().normalized_curves_cmy().as_ptr();
        let tables = first.scanner().tables().weighted_xyz().as_ptr();
        let boundary = first.scanner().gamut().boundary().unwrap().cmax().as_ptr();
        let words = backing_words(&first);
        let input = publication.test_input(11, direct());
        let same = publication
            .admit_frame(input.clone(), |_| panic!("same input rebuilt"))
            .unwrap();
        let back = publication
            .admit_frame(input.clone(), |_| panic!("equivalent input rebuilt"))
            .unwrap();
        assert!(Arc::ptr_eq(&first, &same));
        assert!(Arc::ptr_eq(&first, &back));
        assert_eq!(back.development().normalized_curves_cmy().as_ptr(), curves);
        assert_eq!(back.scanner().tables().weighted_xyz().as_ptr(), tables);
        assert_eq!(
            back.scanner().gamut().boundary().unwrap().cmax().as_ptr(),
            boundary
        );
        assert_eq!(backing_words(&back), words);

        // Print-only captured controls can differ while direct completed recipes agree.
        let mut changed = direct();
        changed.print_exposure = 2.0;
        let input = publication.test_input(13, changed);
        let changed = publication
            .admit_render_frame(input.clone(), &assets, ORDINARY_RASTER)
            .unwrap();
        assert!(!Arc::ptr_eq(&first, &changed));
        assert_eq!(first.hash(), changed.hash());
    }

    #[test]
    fn render_edits_share_only_the_matching_reconstruction_table() {
        use film::grain::grain_v2::{Controls, Raster, Selection};

        let assets = assets();
        let full = recipe::RenderFrame::Ordinary(Raster {
            rendered_long_edge_px: 1920,
            candidate_full_grid: None,
        });
        let other_raster = recipe::RenderFrame::Ordinary(Raster {
            rendered_long_edge_px: 960,
            candidate_full_grid: None,
        });
        for method in [0, 2] {
            let publication = Publication::new();
            let controls = |identity| {
                let mut authored = params(ScanRoute::NegativeDirect, method);
                authored.camera_film_format_long_edge_mm = 36.0;
                authored.grain_v2 = Selection::GrainV2(Controls {
                    amount_ev: 0.0,
                    texel_pitch_um: 1.0,
                    chroma_fraction: 1.0,
                });
                match identity {
                    2 => authored.scanner_unsharp_mask[1] = 1.0,
                    3 => authored.scanner_lens_blur_sigma_px = 0.5,
                    4 => authored.output_cctf_encoding = 1 - authored.output_cctf_encoding,
                    5 => authored.input_compression_enabled = 0,
                    _ => {}
                }
                authored
            };
            let admit = |identity, frame| {
                publication
                    .admit_render_frame(
                        publication.test_input(identity, controls(identity)),
                        &assets,
                        frame,
                    )
                    .unwrap()
            };
            let held = admit(1, full);
            let table = held.reconstruction().tc_lut().unwrap();

            for identity in 2..=4 {
                let state = admit(identity, full);
                let reference =
                    recipe::prepare_for_frame(&assets, &controls(identity), full).unwrap();
                let reference_table = reference.reconstruction().tc_lut().unwrap();
                assert!(std::ptr::eq(
                    state.reconstruction().tc_lut().unwrap(),
                    table
                ));
                assert!(
                    table
                        .samples()
                        .iter()
                        .zip(reference_table.samples())
                        .all(|(left, right)| left.to_bits() == right.to_bits())
                );
                assert_eq!(state.hash(), reference.hash());
                assert_eq!(state.scanner().hash(), reference.scanner().hash());
                assert!(!Arc::ptr_eq(&state, &held));
            }
            let initial = controls(1);
            assert_eq!(
                held.scanner().params().unsharp_amount,
                initial.scanner_unsharp_mask[1] as f32
            );
            assert_eq!(
                held.scanner().params().lens_blur_sigma_px,
                initial.scanner_lens_blur_sigma_px as f32
            );
            assert_eq!(
                held.scanner().params().encode_cctf,
                initial.output_cctf_encoding != 0
            );

            let changed_raster = admit(4, other_raster);
            let changed_raster_lut = changed_raster.reconstruction().tc_lut().unwrap();
            assert!(!std::ptr::eq(changed_raster_lut, table));
            let changed_inputs = admit(5, other_raster);
            let rebuilt = changed_inputs.reconstruction().tc_lut().unwrap();
            assert!(!std::ptr::eq(rebuilt, changed_raster_lut));
            let reference = recipe::prepare_for_frame(&assets, &controls(5), other_raster).unwrap();
            assert_eq!(changed_inputs.hash(), reference.hash());
        }
    }

    #[test]
    fn render_edits_rebuild_tc_table_for_different_source_backing() {
        use film::grain::grain_v2::{Controls, Raster, Selection};

        let initial_assets = assets();
        let edited_assets = assets();
        let frame = recipe::RenderFrame::Ordinary(Raster {
            rendered_long_edge_px: 1920,
            candidate_full_grid: None,
        });
        for method in [0, 2] {
            let publication = Publication::new();
            let controls = |unsharp_amount| {
                let mut authored = params(ScanRoute::NegativeDirect, method);
                authored.input_compression_enabled = 0;
                authored.scanner_unsharp_mask = [0.7, unsharp_amount];
                authored.camera_film_format_long_edge_mm = 36.0;
                authored.grain_v2 = Selection::GrainV2(Controls {
                    amount_ev: 0.0,
                    texel_pitch_um: 1.0,
                    chroma_fraction: 1.0,
                });
                authored
            };
            let admit = |input: FrameInput<'_>, assets: &Assets| {
                publication
                    .admit_render_frame(input.clone(), assets, frame)
                    .unwrap()
            };

            let input = publication.test_input(1, controls(0.7));
            let initial = admit(input, &initial_assets);
            let input = publication.test_input(2, controls(1.0));
            let edited = admit(input, &edited_assets);

            let initial_reconstruction = initial.reconstruction();
            let edited_reconstruction = edited.reconstruction();
            let initial_source = initial_reconstruction.source_lut().unwrap();
            let edited_source = edited_reconstruction.source_lut().unwrap();
            assert_eq!(initial_source.asset_hash(), edited_source.asset_hash());
            assert_ne!(
                initial_source.samples().as_ptr(),
                edited_source.samples().as_ptr()
            );
            assert!(!initial.input().input_compression_active());
            assert!(!edited.input().input_compression_active());
            assert_eq!(initial.input().tc_hash(), edited.input().tc_hash());
            assert!(
                !std::ptr::eq(
                    initial_reconstruction.tc_lut().unwrap(),
                    edited_reconstruction.tc_lut().unwrap()
                ),
                "method {method} reused a TC table with different source backing"
            );
        }
    }

    #[test]
    fn grain_v2_stock_switch_retains_bank_and_table() {
        use film::grain::grain_v2::{Controls, Raster, Selection};

        let assets = assets();
        let frame = recipe::RenderFrame::Ordinary(Raster {
            rendered_long_edge_px: 3840,
            candidate_full_grid: None,
        });
        for route in [ScanRoute::NegativeDirect, ScanRoute::NegativePrint] {
            let publication = Publication::new();
            let publish = |identity, stock: &str, bank_identity| {
                let mut captured = params(route, 1);
                captured.film_profile_key = stock.into();
                captured.camera_film_format_long_edge_mm = 36.0;
                captured.grain_v2 = Selection::GrainV2(Controls {
                    amount_ev: 0.0,
                    texel_pitch_um: 1.0,
                    chroma_fraction: 1.0,
                });
                let input = publication.test_input(identity, captured);
                let state = publication
                    .admit_render_frame_with(input.clone(), frame, |params| {
                        recipe::prepare_for_frame(&assets, params, frame)
                    })
                    .unwrap();
                let grain = state.grain_v2().unwrap();
                assert_eq!(state.development().route(), route);
                assert_eq!(state.development().profile().info().stock(), stock);
                assert_eq!(grain.bank().identity(), bank_identity, "{route:?} {stock}");
                assert_eq!(grain.table().footprint.to_bits(), 9.375_f32.to_bits());
                let warm = publication
                    .admit_render_frame_with(input.clone(), frame, |_| {
                        panic!("warm stock {stock} on {route:?} prepared again")
                    })
                    .unwrap();
                assert!(Arc::ptr_eq(&state, &warm));
                state
            };

            let portra = publish(1, "kodak_portra_400", 0x0aab_230d_54e9_f0d1);
            let portra_grain = portra.grain_v2().unwrap();
            let portra_bank = portra_grain.bank();
            let portra_table = portra_grain.table();

            let ektar = publish(2, "kodak_ektar_100", 0xbb6e_4cac_a51a_4cd1);
            let ektar_grain = ektar.grain_v2().unwrap();
            let gold = publish(3, "kodak_gold_200", 0xe451_c307_18a5_e4b5);
            let gold_grain = gold.grain_v2().unwrap();
            let gold_bank = gold_grain.bank();
            let gold_table = gold_grain.table();
            assert_ne!(portra_table.mean_density, gold_table.mean_density);
            assert_ne!(portra_table.correlation, gold_table.correlation);
            let held_portra = portra.grain_v2().unwrap();
            assert!(std::ptr::eq(held_portra.bank(), portra_bank));
            assert!(std::ptr::eq(held_portra.table(), portra_table));

            assert_ne!(ektar_grain.table().mean_density, portra_table.mean_density);
            assert_ne!(ektar_grain.table().mean_density, gold_table.mean_density);
            let restored_ektar = publish(4, "kodak_ektar_100", 0xbb6e_4cac_a51a_4cd1);
            let restored_ektar_grain = restored_ektar.grain_v2().unwrap();
            assert!(std::ptr::eq(
                restored_ektar_grain.bank(),
                ektar_grain.bank()
            ));
            assert!(std::ptr::eq(
                restored_ektar_grain.table(),
                ektar_grain.table()
            ));
            let restored = publish(5, "kodak_portra_400", 0x0aab_230d_54e9_f0d1);
            let restored_grain = restored.grain_v2().unwrap();
            assert!(std::ptr::eq(restored_grain.bank(), portra_bank));
            assert!(std::ptr::eq(restored_grain.table(), portra_table));
            let held_gold = gold.grain_v2().unwrap();
            assert!(std::ptr::eq(held_gold.bank(), gold_bank));
            assert!(std::ptr::eq(held_gold.table(), gold_table));
        }
    }

    #[test]
    fn thumbnail_omits_effects_without_replacing_the_legacy_timeline_recipe() {
        let assets = assets();
        let publication = Publication::new();
        let mut controls = params(ScanRoute::NegativePrint, 1);
        controls.grain.active = true;
        controls.scatter_halation.active = true;
        controls.highlight_boost = crate::optics::highlight_boost::Controls {
            boost_ev: 1.0,
            ..Default::default()
        };
        controls.camera_diffusion.active = true;
        controls.enlarger_diffusion.active = true;
        controls.scanner_lens_blur_sigma_px = 0.6;
        controls.glare_active = true;
        controls.film_dust_amount = 1.0;
        let input = publication.test_input(1, controls);
        let admit = |frame| {
            publication
                .admit_render_frame(input.clone(), &assets, frame)
                .unwrap()
        };

        let ordinary = admit(ORDINARY_RASTER);
        assert!(ordinary.legacy_grain().active());
        assert!(ordinary.development().density_curves_layers().is_some());
        assert!(ordinary.optics().camera_diffusion().active());
        assert!(ordinary.optics().enlarger_diffusion().active());
        assert_ne!(ordinary.optics().scatter_halation().hash(), 0);
        assert!(ordinary.optics().highlight_boost().is_some());
        assert!(ordinary.dir().diffusion_size_um() > 0.0);
        let scanner = ordinary.scanner().params();
        assert!(scanner.glare_active && scanner.glare_blur_sigma_px > 0.0);
        assert!(scanner.lens_blur_sigma_px > 0.0 && scanner.unsharp_amount > 0.0);

        let thumbnail = admit(recipe::RenderFrame::Thumbnail);
        assert!(!thumbnail.legacy_grain().active());
        assert!(thumbnail.development().density_curves_layers().is_none());
        assert_eq!(thumbnail.optics().hash(), 0);
        assert!(thumbnail.dir().active());
        assert_eq!(thumbnail.dir().matrix_rgb(), ordinary.dir().matrix_rgb());
        assert_eq!(thumbnail.dir().diffusion_size_um(), 0.0);
        assert_eq!(thumbnail.dir().diffusion_tail_um(), 0.0);
        let scanner = thumbnail.scanner().params();
        assert!(!scanner.glare_active);
        assert_eq!(scanner.glare_blur_sigma_px, 0.0);
        assert_eq!(scanner.lens_blur_sigma_px, 0.0);
        assert_eq!(scanner.unsharp_sigma_px, 0.0);
        assert_eq!(scanner.unsharp_amount, 0.0);
        assert!(thumbnail.effects().active());
        assert!(Arc::ptr_eq(&ordinary, &admit(ORDINARY_RASTER)));
    }

    #[test]
    fn grain_v2_preview_geometry_retains_matching_tables_and_bounds() {
        use film::grain::grain_v2::ProxyGrid;
        use recipe::GrainV2FootprintKind::{Rendered, Sample};

        let assets = assets();
        for route in [ScanRoute::NegativeDirect, ScanRoute::NegativePrint] {
            let publication = Publication::new();
            let film_params = |mm| {
                let mut captured = params(route, 1);
                captured.camera_film_format_long_edge_mm = mm;
                captured.grain_v2 = Selection::GrainV2(film::grain::grain_v2::Controls {
                    amount_ev: 3.0,
                    texel_pitch_um: 4.0,
                    chroma_fraction: 1.0,
                });
                captured
            };
            let input = publication.test_input(1, film_params(36.0));
            let admit_grid =
                |input: &FrameInput<'_>, rendered_long_edge_px, candidate_full_grid| {
                    let frame = recipe::RenderFrame::Ordinary(Raster {
                        rendered_long_edge_px,
                        candidate_full_grid,
                    });
                    publication.admit_render_frame_with(input.clone(), frame, |params| {
                        recipe::prepare_for_frame(&assets, params, frame)
                    })
                };
            let admit = |input: &FrameInput<'_>, long_edge| admit_grid(input, long_edge, None);
            let landscape = admit(&input, 4832).unwrap();
            let thumbnail = recipe::RenderFrame::Thumbnail;
            let clean = publication
                .admit_render_frame_with(input.clone(), thumbnail, |params| {
                    recipe::prepare_for_frame(&assets, params, thumbnail)
                })
                .unwrap();
            assert!(clean.grain_v2().is_none() && !clean.legacy_grain().active());
            assert!(Arc::ptr_eq(&landscape, &admit(&input, 4832).unwrap()));
            let portrait = admit(&input, 7418).unwrap();
            let landscape_grain = landscape.grain_v2().unwrap();
            let portrait_grain = portrait.grain_v2().unwrap();
            assert_eq!(
                landscape_grain.table().footprint.to_bits(),
                1.8625828_f32.to_bits()
            );
            assert_eq!(
                portrait_grain.table().footprint.to_bits(),
                1.2132651_f32.to_bits()
            );
            assert_ne!(
                landscape.grain_v2_bounds().unwrap().hash(),
                portrait.grain_v2_bounds().unwrap().hash()
            );
            assert_eq!(landscape.scanner_hash(), portrait.scanner_hash());
            assert_ne!(landscape.hash(), portrait.hash());
            assert!(matches!(
                admit(&input, 36001),
                Err(Error::Preparation(PrepareError::GrainV2Footprint { .. }))
            ));
            assert!(Arc::ptr_eq(&portrait, &admit(&input, 7418).unwrap()));
            let held_thumbnail = input.clone();
            let input = publication.test_input(2, film_params(11.66));
            let current = admit(&input, 4832).unwrap();
            let previous_thumbnail = publication
                .admit_render_frame_with(held_thumbnail, thumbnail, |params| {
                    // The held grade survives supersession and the build can take the state lock.
                    assert_eq!(
                        publication
                            .lock()
                            .unwrap()
                            .published
                            .as_ref()
                            .unwrap()
                            .key
                            .controls,
                        2u64.to_ne_bytes()
                    );
                    assert_eq!(params.camera_film_format_long_edge_mm, 36.0);
                    recipe::prepare_for_frame(&assets, params, thumbnail)
                })
                .unwrap();
            assert!(previous_thumbnail.grain_v2().is_none());
            assert!(Arc::ptr_eq(&current, &admit(&input, 4832).unwrap()));
            assert_eq!(
                current.grain_v2().unwrap().raster().rendered_long_edge_px,
                4832
            );
            assert_eq!(
                current.grain_v2().unwrap().table().footprint,
                (f64::from(11.66_f32) * 1000.0 / 4832.0 / 4.0) as f32
            );
            assert_ne!(
                landscape.grain_v2_bounds().unwrap().hash(),
                current.grain_v2_bounds().unwrap().hash()
            );
            assert_eq!(landscape_grain.table().footprint, 1.8625828);
            assert_eq!(landscape_grain.raster().rendered_long_edge_px, 4832);

            let input = publication.test_input(3, film_params(8.0));
            let proxy = |scale: f64| {
                admit_grid(
                    &input,
                    32,
                    Some(ProxyGrid {
                        extent: [32.0 * scale, 16.0 * scale],
                        step: [scale; 2],
                        origin: [0.0; 2],
                        size: [32, 16],
                    }),
                )
            };
            for (result, expected_kind, expected_width, minimum) in [
                (
                    admit(&input, 8192),
                    Rendered,
                    f32::from_bits(0x3e7a_0000),
                    0.25,
                ),
                (
                    proxy(512.0),
                    Sample,
                    f32::from_bits(0x3dfa_0000),
                    f32::from_bits(0x3e7a_0000),
                ),
            ] {
                let Err(Error::Preparation(PrepareError::GrainV2Footprint {
                    kind,
                    long_edge_mm,
                    texel_pitch_um,
                    width_texels,
                    supported_texels,
                })) = result
                else {
                    panic!("expected typed {expected_kind:?} footprint rejection");
                };
                assert_eq!(kind, expected_kind);
                assert_eq!(
                    (long_edge_mm, texel_pitch_um, width_texels),
                    (8.0, 4.0, expected_width)
                );
                assert_eq!(supported_texels, minimum..=240_000.0);
            }
            assert_eq!(
                proxy(256.0)
                    .unwrap()
                    .grain_v2()
                    .unwrap()
                    .table()
                    .footprint
                    .to_bits(),
                0x3e7a_0000
            );
        }
    }

    #[test]
    fn grain_v2_thumbnail_validates_authored_selection_without_publishing() {
        use film::grain::grain_v2::{Controls, Raster, Selection};
        use recipe::{ControlError, RenderFrame};

        let assets = assets();
        let controls = Controls {
            amount_ev: 0.0,
            texel_pitch_um: 1.0,
            chroma_fraction: 1.0,
        };
        let raster = Raster {
            rendered_long_edge_px: 4832,
            candidate_full_grid: None,
        };
        let timeline = RenderFrame::Ordinary(raster);
        let thumbnail = RenderFrame::Thumbnail;
        for (route, positive_route) in [
            (ScanRoute::NegativeDirect, ScanRoute::PositiveDirect),
            (ScanRoute::NegativePrint, ScanRoute::PositivePrint),
        ] {
            let publication = Publication::new();
            let authored = || {
                let mut captured = params(route, 1);
                captured.grain.active = true;
                captured.grain_v2 = Selection::GrainV2(controls);
                captured
            };
            let admit = |input: &FrameInput<'_>, frame| {
                publication.admit_render_frame_with(input.clone(), frame, |params| {
                    recipe::prepare_for_frame(&assets, params, frame)
                })
            };
            let input = publication.test_input(1, authored());
            let held = admit(&input, timeline).unwrap();
            assert!(held.grain_v2().unwrap().raster() == raster);
            assert!(!held.legacy_grain().active());
            let words = backing_words(&held);
            let assert_timeline_published = || {
                let state = publication.state.lock().unwrap();
                let published = state.published.as_ref().unwrap();
                assert_eq!(published.key.controls, 1u64.to_ne_bytes());
                assert!(Arc::ptr_eq(&published.state, &held));
                assert!(held.grain_v2().unwrap().raster() == raster);
                assert_eq!(backing_words(&held), words);
            };

            let clean = admit(&input, thumbnail).unwrap();
            let off = recipe::prepare(&assets, &params(route, 1)).unwrap();
            assert_eq!(clean.development().route(), route);
            assert!(clean.grain_v2().is_none() && !clean.legacy_grain().active());
            assert!(clean.grain_v2_bounds().is_none() && off.grain_v2_bounds().is_none());
            assert!(held.grain_v2_bounds().is_some());
            let source = Arc::downgrade(&clean);
            drop(clean);
            assert!(source.upgrade().is_none());
            assert_timeline_published();
            assert!(Arc::ptr_eq(&held, &admit(&input, timeline).unwrap()));

            let invalid = [
                (
                    "positive stock on negative route",
                    Params {
                        scan_route: route,
                        film_profile_key: "fujifilm_velvia_100".into(),
                        ..authored()
                    },
                ),
                (
                    "amount",
                    Params {
                        grain_v2: Selection::GrainV2(Controls {
                            amount_ev: 4.0,
                            ..controls
                        }),
                        ..authored()
                    },
                ),
                (
                    "pitch",
                    Params {
                        grain_v2: Selection::GrainV2(Controls {
                            texel_pitch_um: 0.25,
                            ..controls
                        }),
                        ..authored()
                    },
                ),
                (
                    "chroma",
                    Params {
                        grain_v2: Selection::GrainV2(Controls {
                            chroma_fraction: -0.1,
                            ..controls
                        }),
                        ..authored()
                    },
                ),
                (
                    "format",
                    Params {
                        camera_film_format_long_edge_mm: 7.0,
                        ..authored()
                    },
                ),
                (
                    "route",
                    Params {
                        scan_route: positive_route,
                        ..authored()
                    },
                ),
            ];
            for (index, (field, captured)) in invalid.into_iter().enumerate() {
                let identity = index as u64 + 2;
                let input = publication.test_input(identity, captured);
                for (name, frame) in [("thumbnail", thumbnail), ("timeline", timeline)] {
                    assert!(
                        matches!(
                            admit(&input, frame),
                            Err(Error::Preparation(PrepareError::Control(
                                ControlError::GrainV2
                            )))
                        ),
                        "{route:?} {name}: expected Film control rejection for {field}"
                    );
                    assert_timeline_published();
                }
            }
            let input = publication.test_input(1, authored());
            assert!(Arc::ptr_eq(&held, &admit(&input, timeline).unwrap()));
            assert_timeline_published();

            let input = publication.test_input(
                8,
                Params {
                    film_profile_key: "kodak_gold_200".into(),
                    ..params(route, 1)
                },
            );
            for frame in [timeline, thumbnail] {
                let gold = admit(&input, frame).unwrap();
                assert_eq!(gold.development().route(), route);
                assert!(gold.grain_v2().is_none() && !gold.legacy_grain().active());
            }
        }
    }

    #[test]
    fn grain_v2_proxy_publication_uses_full_grid_and_encloses_its_densities() {
        use crate::film::grain::grain_v2::{ProxyGrid, Raster, Sampling};
        let assets = assets();
        for route in [ScanRoute::NegativeDirect, ScanRoute::NegativePrint] {
            let publication = Publication::new();
            let mut captured = params(route, 1);
            captured.camera_film_format_long_edge_mm = 36.0;
            captured.grain_v2 = Selection::GrainV2(film::grain::grain_v2::Controls {
                amount_ev: 0.0,
                texel_pitch_um: 0.5,
                chroma_fraction: 0.24,
            });
            let input = publication.test_input(1, captured);
            let admit = |input: &FrameInput<'_>, rendered_long_edge_px, candidate_full_grid| {
                let frame = recipe::RenderFrame::Ordinary(Raster {
                    rendered_long_edge_px,
                    candidate_full_grid,
                });
                publication
                    .admit_render_frame_with(input.clone(), frame, |params| {
                        recipe::prepare_for_frame(&assets, params, frame)
                    })
                    .unwrap()
            };
            let full = admit(&input, 4832, None);
            let grid = ProxyGrid {
                extent: [4832.0, 2016.0],
                step: [8.0; 2],
                origin: [0.0; 2],
                size: [604, 252],
            };
            let eighth = admit(&input, 604, Some(grid));
            assert!(std::ptr::eq(
                full.grain_v2().unwrap().table(),
                eighth.grain_v2().unwrap().table(),
            ));
            assert_eq!(
                full.grain_v2_bounds().unwrap().hash(),
                eighth.grain_v2_bounds().unwrap().hash()
            );
            assert_eq!(full.scanner_hash(), eighth.scanner_hash());
            assert!(Arc::ptr_eq(&eighth, &admit(&input, 604, Some(grid))));
            let other = admit(
                &input,
                604,
                Some(ProxyGrid {
                    extent: [2416.0, 1008.0],
                    step: [4.0; 2],
                    ..grid
                }),
            );
            assert!(!Arc::ptr_eq(&eighth, &other));
            assert_ne!(
                eighth.grain_v2().unwrap().table().footprint,
                other.grain_v2().unwrap().table().footprint,
            );
            assert_eq!(
                eighth.grain_v2().unwrap().rendered_footprint_texels(),
                72000.0 / 604.0
            );
            assert_eq!(admit(&input, 4832, None).hash(), full.hash());

            let input = publication.test_input(
                2,
                Params {
                    camera_film_format_long_edge_mm: 120.0,
                    grain_v2: Selection::GrainV2(film::grain::grain_v2::Controls {
                        amount_ev: 0.0,
                        texel_pitch_um: 0.5,
                        chroma_fraction: 0.24,
                    }),
                    ..params(route, 1)
                },
            );
            let native = admit(&input, 4832, None);
            let same_pitch = admit(
                &input,
                4832,
                Some(ProxyGrid {
                    extent: [9664.0, 4032.0],
                    step: [2.0; 2],
                    origin: [0.0; 2],
                    size: [4832, 2016],
                }),
            );
            let native_grain = native.grain_v2().unwrap();
            let proxy_grain = same_pitch.grain_v2().unwrap();
            assert_eq!(
                native_grain.rendered_footprint_texels(),
                proxy_grain.rendered_footprint_texels()
            );
            assert!(matches!(
                native_grain.sampling(),
                Sampling::Calibrated([0, 0, 0, 0])
            ));
            assert!(matches!(proxy_grain.sampling(), Sampling::Integrated(_)));
            assert_eq!(
                native_grain.table().footprint,
                proxy_grain.table().footprint * 2.0
            );
            assert_ne!(
                native.grain_v2_bounds().unwrap().hash(),
                same_pitch.grain_v2_bounds().unwrap().hash()
            );
            assert_eq!(admit(&input, 4832, None).hash(), native.hash());
        }
    }

    #[test]
    fn zero_key_is_valid() {
        let assets = assets();
        let publication = Publication::new();
        let input = publication.test_input(0, direct());
        assert_eq!(input.controls_key, [0; 8]);
        let first = publication
            .admit_render_frame(input.clone(), &assets, ORDINARY_RASTER)
            .unwrap();
        let second = publication
            .admit_frame(input.clone(), |_| panic!("zero identity rebuilt"))
            .unwrap();
        assert!(Arc::ptr_eq(&first, &second));
    }

    #[test]
    fn route_changes_publish_complete_states() {
        let assets = assets();
        let publication = Publication::new();
        let routes = [
            ("negative-direct", ScanRoute::NegativeDirect),
            ("negative-print", ScanRoute::NegativePrint),
            ("positive-direct", ScanRoute::PositiveDirect),
            ("positive-print", ScanRoute::PositivePrint),
        ];
        let cases_ids: Vec<_> = IntoIterator::into_iter(routes.map(|(id, _)| id))
            .map(|id| AsRef::<str>::as_ref(&id).to_owned())
            .collect();
        assert!(!cases_ids.is_empty(), "publication-routes");
        let cases_count = cases_ids.len();
        let mut cases_remaining = cases_ids
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(cases_remaining.len(), cases_count, "publication-routes");
        let mut holds = Vec::new();
        for (index, (id, route)) in routes.into_iter().enumerate() {
            let case = AsRef::<str>::as_ref(&(id)).to_owned();
            let input = publication.test_input(index as u64, params(route, 1));
            let state = publication
                .admit_render_frame(input.clone(), &assets, ORDINARY_RASTER)
                .unwrap();
            assert_eq!(state.development().route(), route);
            assert_ne!(state.hash(), 0);
            assert_ne!(state.reference().hash(), 0);
            assert_ne!(state.scanner().hash(), 0);
            assert_ne!(state.scanner_hash(), 0);
            assert!(!state.development().normalized_curves_cmy().is_empty());
            match (route, state.route()) {
                (
                    ScanRoute::NegativeDirect | ScanRoute::PositiveDirect,
                    PreparedRoute::Direct(_),
                ) => {}
                (
                    ScanRoute::NegativePrint | ScanRoute::PositivePrint,
                    PreparedRoute::Print(print),
                ) => {
                    assert_ne!(print.balance().hash(), 0);
                    assert_eq!(
                        print.curves().totals().len(),
                        print.profile().tables().interpolation_log_exposure().len()
                    );
                }
                _ => panic!("wrong completed route"),
            }
            let words = backing_words(&state);
            holds.push((state, route, words));
            for (held, route, words) in &holds {
                assert_eq!(held.development().route(), *route);
                assert_eq!(backing_words(held), *words);
            }
            assert!(
                cases_remaining.remove(&case),
                "unexpected or repeated comparison: {case}"
            );
        }
        assert!(
            cases_remaining.is_empty(),
            "missing comparisons: {cases_remaining:?}"
        );
    }

    #[test]
    fn admitted_holds_survive_replacement_and_cache_release() {
        let assets = assets();
        let publication = Publication::new();
        let input = publication.test_input(1, direct());
        let held = publication
            .admit_render_frame(input, &assets, ORDINARY_RASTER)
            .unwrap();
        let weak = Arc::downgrade(&held);
        let boundary = output_boundary_weak(&held);
        let words = backing_words(&held);
        let address = held.scanner().gamut().boundary().unwrap().cmax().as_ptr();
        let input = publication.test_input(2, params(ScanRoute::PositivePrint, 1));
        let replacement = publication
            .admit_render_frame(input, &assets, ORDINARY_RASTER)
            .unwrap();
        let replacement_weak = Arc::downgrade(&replacement);
        assets.release_cached_payloads().unwrap();
        drop(assets);
        drop(publication);
        drop(replacement);
        assert!(replacement_weak.upgrade().is_none());
        assert!(weak.upgrade().is_some());
        assert!(boundary.upgrade().is_some());
        assert_eq!(backing_words(&held), words);
        assert_eq!(
            held.scanner().gamut().boundary().unwrap().cmax().as_ptr(),
            address
        );
        assert_eq!(Arc::strong_count(&held), 1);
        drop(held);
        assert!(weak.upgrade().is_none());
        assert!(boundary.upgrade().is_none());
    }

    #[test]
    fn concurrent_admission_builds_once() {
        let assets = assets();
        let publication = Publication::new();
        let builds = AtomicUsize::new(0);
        let (started_tx, started_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let (waiting_tx, waiting_rx) = mpsc::sync_channel(1);
        let (first, second) = thread::scope(|scope| {
            let publication = &publication;
            let assets = &assets;
            let builds = &builds;
            let first = scope.spawn(move || {
                publication.admit_frame(publication.test_input(1, direct()), |input| {
                    builds.fetch_add(1, Ordering::SeqCst);
                    started_tx.send(()).unwrap();
                    release_rx
                        .recv_timeout(RENDEZVOUS)
                        .expect("first builder was not released");
                    recipe::prepare(assets, input)
                })
            });
            started_rx
                .recv_timeout(RENDEZVOUS)
                .expect("first builder did not start");
            let second = scope.spawn(move || {
                test_support::observe_next_rebuild_wait(waiting_tx);
                publication.admit_frame(publication.test_input(1, direct()), |input| {
                    builds.fetch_add(1, Ordering::SeqCst);
                    recipe::prepare(assets, input)
                })
            });
            waiting_rx
                .recv_timeout(RENDEZVOUS)
                .expect("second admission did not encounter the held rebuild gate");
            release_tx.send(()).unwrap();
            let first = first.join();
            let second = second.join();
            (first.unwrap().unwrap(), second.unwrap().unwrap())
        });
        assert_eq!(builds.load(Ordering::SeqCst), 1);
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(backing_words(&first), backing_words(&second));
    }

    #[test]
    fn saved_capture_controls_invalidate_without_changing_prepared_film() {
        use crate::capture::{Captured, ShadowControls};
        use film::grain::grain_v2::{Controls, Raster, Selection};

        let assets = assets();
        for route in [ScanRoute::NegativeDirect, ScanRoute::NegativePrint] {
            let publication = Publication::new();
            let frame = recipe::RenderFrame::Ordinary(Raster {
                rendered_long_edge_px: 4832,
                candidate_full_grid: None,
            });
            let reading = |reference_illuminant, shadow| {
                let mut params = params(route, 1);
                params.grain_v2 = Selection::GrainV2(Controls {
                    amount_ev: 0.0,
                    texel_pitch_um: 1.0,
                    chroma_fraction: 1.0,
                });
                let (params, identity) = Captured::new(
                    params,
                    b"kodak_portra_400".to_vec(),
                    b"kodak_portra_endura".to_vec(),
                    reference_illuminant,
                    shadow,
                )
                .admit()
                .unwrap();
                (identity, publication.test_input(identity, params))
            };
            let admit = |input| {
                publication
                    .admit_render_frame_with(input, frame, |params| {
                        recipe::prepare_for_frame(&assets, params, frame)
                    })
                    .unwrap()
            };
            for (reference_illuminant, shadow) in [
                (2, ShadowControls::default()),
                (
                    0,
                    ShadowControls {
                        factor: 0.5,
                        ..ShadowControls::default()
                    },
                ),
                (
                    0,
                    ShadowControls {
                        density: 1.5,
                        ..ShadowControls::default()
                    },
                ),
                (
                    0,
                    ShadowControls {
                        transition: 0.75,
                        ..ShadowControls::default()
                    },
                ),
            ] {
                let (unchanged, input) = reading(0, ShadowControls::default());
                let first = admit(input.clone());
                assert_eq!(reading(0, ShadowControls::default()).0, unchanged);
                let same = publication
                    .admit_render_frame_with(input, frame, |_| {
                        panic!("unchanged saved controls rebuilt")
                    })
                    .unwrap();
                assert!(Arc::ptr_eq(&first, &same));
                let (edited, input) = reading(reference_illuminant, shadow);
                assert_ne!(unchanged, edited);
                let changed = admit(input);
                assert!(!Arc::ptr_eq(&first, &changed));
                assert_eq!(first.hash(), changed.hash());
                assert_eq!(
                    first.grain_v2().unwrap().hash(),
                    changed.grain_v2().unwrap().hash()
                );
                assert_eq!(backing_words(&first), backing_words(&changed));
                let state = publication.lock().unwrap();
                let published = state.published.as_ref().unwrap();
                assert_eq!(published.key.controls, edited.to_ne_bytes());
                assert!(Arc::ptr_eq(&published.state, &changed));
            }
        }
    }

    #[test]
    fn warm_grain_v2_frame_reuses_matching_raster_during_another_raster_build() {
        use film::grain::grain_v2::{Controls, Raster, Selection};

        let assets = assets();
        let publication = Publication::new();
        let mut params = direct();
        params.grain_v2 = Selection::GrainV2(Controls {
            amount_ev: 0.0,
            texel_pitch_um: 1.0,
            chroma_fraction: 1.0,
        });
        let input = publication.test_input(1, params);
        let frame = |rendered_long_edge_px| {
            recipe::RenderFrame::Ordinary(Raster {
                rendered_long_edge_px,
                candidate_full_grid: None,
            })
        };
        let first = frame(4832);
        let second = frame(7418);
        let held = publication
            .admit_render_frame_with(input.clone(), first, |params| {
                recipe::prepare_for_frame(&assets, params, first)
            })
            .unwrap();

        let (started_tx, started_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let (warm_tx, warm_rx) = mpsc::sync_channel(1);
        let (waiting_tx, waiting_rx) = mpsc::sync_channel(1);
        thread::scope(|scope| {
            let publication = &publication;
            let assets = &assets;
            let input = &input;
            let builder = scope.spawn(move || {
                publication
                    .admit_render_frame_with(input.clone(), second, |params| {
                        started_tx.send(()).unwrap();
                        release_rx.recv_timeout(RENDEZVOUS).unwrap();
                        recipe::prepare_for_frame(assets, params, second)
                    })
                    .unwrap()
            });
            started_rx.recv_timeout(RENDEZVOUS).unwrap();
            let warm = scope.spawn(move || {
                warm_tx
                    .send(
                        publication.admit_render_frame_with(input.clone(), first, |_| {
                            panic!("matching Film raster rebuilt")
                        }),
                    )
                    .unwrap();
            });
            let waiter = scope.spawn(move || {
                test_support::observe_next_rebuild_wait(waiting_tx);
                publication
                    .admit_render_frame_with(input.clone(), second, |_| {
                        panic!("matching Film raster rebuilt after waiting")
                    })
                    .unwrap()
            });
            let waiting = waiting_rx.recv_timeout(RENDEZVOUS);
            let before_release = warm_rx.recv_timeout(RENDEZVOUS);
            release_tx.send(()).unwrap();
            waiting.expect("different Film raster skipped the rebuild gate");
            let matched = before_release
                .expect("matching Film raster waited for the rebuild")
                .unwrap();
            warm.join().unwrap();
            assert!(Arc::ptr_eq(&held, &matched));
            let built = builder.join().unwrap();
            assert!(!Arc::ptr_eq(&held, &built));
            assert!(Arc::ptr_eq(&built, &waiter.join().unwrap()));
            let state = publication.lock().unwrap();
            let published = state.published.as_ref().unwrap();
            assert_eq!(published.key.controls, 1u64.to_ne_bytes());
            assert!(Arc::ptr_eq(&built, &published.state));
        });
    }

    #[test]
    fn poisoned_state_blocks_admission() {
        let cases_ids: Vec<_> = IntoIterator::into_iter(["state", "rebuild", "blocked"])
            .map(|id| AsRef::<str>::as_ref(&id).to_owned())
            .collect();
        assert!(!cases_ids.is_empty(), "publication-poison");
        let cases_count = cases_ids.len();
        let mut cases_remaining = cases_ids
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(cases_remaining.len(), cases_count, "publication-poison");
        for target in ["state", "rebuild", "blocked"] {
            let case = AsRef::<str>::as_ref(&(target)).to_owned();
            let assets = assets();
            let publication = Publication::new();
            let held = publication
                .admit_frame(publication.test_input(1, direct()), |input| {
                    recipe::prepare(&assets, input)
                })
                .unwrap();
            let frame = publication.test_input(1, direct());
            let thumbnail = publication.test_input(1, direct());
            let words = backing_words(&held);
            let panic = catch_unwind(AssertUnwindSafe(|| match target {
                "state" => {
                    let _state = publication.state.lock().unwrap();
                    panic!("intentional state poison");
                }
                "rebuild" => {
                    publication
                        .admit_frame(publication.test_input(2, direct()), |_| {
                            panic!("intentional rebuild poison");
                        })
                        .unwrap();
                }
                "blocked" => publication.block(),
                _ => unreachable!(),
            }));
            assert_eq!(panic.is_err(), target != "blocked");
            assert!(matches!(
                publication.admit_frame(publication.test_input(3, direct()), |_| panic!(
                    "poisoned admission built"
                )),
                Err(Error::Poisoned)
            ));
            assert!(matches!(
                publication.admit_render_frame_with(
                    thumbnail,
                    recipe::RenderFrame::Thumbnail,
                    |_| { panic!("terminal thumbnail admission entered preparation") }
                ),
                Err(Error::Poisoned)
            ));
            assert!(matches!(publication.require_live(), Err(Error::Poisoned)));
            assert!(matches!(
                publication.admit_render_frame(frame, &assets, ORDINARY_RASTER),
                Err(Error::Poisoned)
            ));
            if target == "state" {
                assert!(matches!(publication.require_live(), Err(Error::Poisoned)));
            } else {
                assert_eq!(publication.rebuild.is_poisoned(), target == "rebuild");
                let state = publication.state.lock().unwrap();
                let saved = state.published.as_ref().unwrap();
                assert_eq!(saved.key.controls, 1u64.to_ne_bytes());
                assert!(Arc::ptr_eq(&saved.state, &held));
            }
            assert_eq!(backing_words(&held), words);
            assert!(
                cases_remaining.remove(&case),
                "unexpected or repeated comparison: {case}"
            );
        }
        assert!(
            cases_remaining.is_empty(),
            "missing comparisons: {cases_remaining:?}"
        );
    }

    fn print_state(state: &RenderState) -> &recipe::PrintState {
        let PreparedRoute::Print(print) = state.route() else {
            panic!("expected Print state");
        };
        print
    }

    fn print_input<'a>(
        publication: &'a Publication,
        captured: &Params,
        preflash: PreflashControls,
    ) -> FrameInput<'a> {
        let [y, m, c] = preflash.ymc_cc;
        let key = [
            preflash.exposure,
            y,
            m,
            if c as f32 == 0.0 { 0.0 } else { c },
        ]
        .into_iter()
        .flat_map(|value| {
            let narrowed = value as f32;
            if narrowed == 0.0 {
                f64::from(narrowed)
            } else {
                value
            }
            .to_ne_bytes()
        })
        .collect();
        publication.frame_input(captured.clone(), preflash, Processing::default(), key)
    }

    #[test]
    fn print_frame_reuses_effective_preflash_and_isolates_thumbnails() {
        let assets = assets();
        let publication = Publication::new();
        let mut captured = params(ScanRoute::NegativePrint, 1);
        captured.preflash.exposure = f64::NAN;
        let base = PreflashControls {
            exposure: 0.05,
            ymc_cc: [0.0; 3],
        };
        let admit = |sample, frame| {
            publication.admit_render_frame(
                print_input(&publication, &captured, sample),
                &assets,
                frame,
            )
        };
        let original = admit(base, ORDINARY_RASTER).unwrap();
        assert_eq!(
            print_state(&original).exposure().params().preflash_exposure,
            0.05
        );
        let mut zero_cyan = base;
        zero_cyan.ymc_cc[2] = -1.0e-100;
        assert!(Arc::ptr_eq(
            &original,
            &admit(zero_cyan, ORDINARY_RASTER).unwrap()
        ));
        for channel in 0..3 {
            let timeline = admit(base, ORDINARY_RASTER).unwrap();
            let mut shifted = base;
            shifted.ymc_cc[channel] = 10.0;
            let thumbnail = admit(shifted, recipe::RenderFrame::Thumbnail).unwrap();
            assert_ne!(
                print_state(&thumbnail)
                    .resource_descriptors()
                    .preflash_illuminant_hash(),
                print_state(&original)
                    .resource_descriptors()
                    .preflash_illuminant_hash()
            );
            assert!(Arc::ptr_eq(
                &timeline,
                &admit(base, ORDINARY_RASTER).unwrap()
            ));
            let shifted_state = admit(shifted, ORDINARY_RASTER).unwrap();
            assert!(!Arc::ptr_eq(&timeline, &shifted_state));
            assert!(Arc::ptr_eq(
                &shifted_state,
                &admit(shifted, ORDINARY_RASTER).unwrap()
            ));
            let restored = admit(base, ORDINARY_RASTER).unwrap();
            assert_eq!(original.hash(), restored.hash());
        }
        let mut invalid = base;
        invalid.exposure = f64::MAX;
        assert!(matches!(
            admit(invalid, ORDINARY_RASTER),
            Err(Error::Preparation(PrepareError::Control(
                recipe::ControlError::PrintInput
            )))
        ));
        let restored = admit(base, ORDINARY_RASTER).unwrap();
        assert_eq!(original.hash(), restored.hash());

        let newest = publication
            .admit_render_frame(
                publication.test_input(2, direct()),
                &assets,
                ORDINARY_RASTER,
            )
            .unwrap();
        assert_eq!(newest.development().route(), ScanRoute::NegativeDirect);
        let earlier = admit(base, ORDINARY_RASTER).unwrap();
        assert_eq!(earlier.hash(), original.hash());
        assert_eq!(newest.development().route(), ScanRoute::NegativeDirect);
    }

    #[test]
    fn preflash_is_compared_again_when_waiting_for_a_builder() {
        let assets = assets();
        let a = PreflashControls {
            exposure: 0.05,
            ymc_cc: [0.0; 3],
        };
        let b = PreflashControls {
            exposure: 0.05,
            ymc_cc: [0.0, 0.0, 10.0],
        };
        for (requested, reused) in [(a, true), (b, false)] {
            let publication = Publication::new();
            let (started_tx, started_rx) = mpsc::sync_channel(1);
            let (release_tx, release_rx) = mpsc::sync_channel(1);
            let (waiting_tx, waiting_rx) = mpsc::sync_channel(1);
            thread::scope(|scope| {
                let publication = &publication;
                let assets = &assets;
                let builder = scope.spawn(move || {
                    publication
                        .admit_frame_with(
                            print_input(publication, &params(ScanRoute::NegativePrint, 1), a),
                            ORDINARY_RASTER,
                            |params, previous| {
                                started_tx.send(()).unwrap();
                                release_rx.recv_timeout(RENDEZVOUS).unwrap();
                                recipe::prepare_for_frame_with_previous(
                                    assets,
                                    params,
                                    a,
                                    ORDINARY_RASTER,
                                    previous,
                                    Processing::default(),
                                )
                            },
                        )
                        .unwrap()
                });
                started_rx.recv_timeout(RENDEZVOUS).unwrap();
                let waiter = scope.spawn(move || {
                    test_support::observe_next_rebuild_wait(waiting_tx);
                    publication
                        .admit_render_frame(
                            print_input(
                                publication,
                                &params(ScanRoute::NegativePrint, 1),
                                requested,
                            ),
                            assets,
                            ORDINARY_RASTER,
                        )
                        .unwrap()
                });
                let waiting = waiting_rx.recv_timeout(RENDEZVOUS);
                release_tx.send(()).unwrap();
                waiting.expect("the first lookup should miss an unpublished sample");
                let first = builder.join().unwrap();
                let next = waiter.join().unwrap();
                assert_eq!(Arc::ptr_eq(&first, &next), reused);
                assert_eq!(
                    print_state(&next).filters().preflash_cmy_cc()[0],
                    requested.ymc_cc[2] as f32
                );
            });
        }
    }

    #[test]
    fn warm_preflash_preserves_signed_zero_magenta_and_yellow() {
        let directory = calibration_directory::Directory::new();
        for axis in [0, 1] {
            let assets = assets();
            let neutral = if axis == 0 {
                "[0.0, 0.0, -0.0]"
            } else {
                "[0.0, -0.0, 0.0]"
            };
            let path = directory.write(
                format!(
                    r#"{{"kodak_portra_endura":{{"TH-KG3":{{"kodak_portra_400":{neutral}}}}}}}"#
                )
                .as_bytes(),
            );
            let calibration = crate::data_io::calibration::load_neutral_calibration(&path);
            assets
                .calibration_with(|_| calibration.map(Arc::new))
                .unwrap();
            let publication = Publication::new();
            let mut captured = params(ScanRoute::NegativePrint, 1);
            captured.preflash.exposure = 0.05;
            let mut first = None;
            let mut main = None;
            let mut negative = None;
            for offset in [0.0, -0.0, -1.0e-100] {
                let mut standalone = params(ScanRoute::NegativePrint, 1);
                standalone.preflash.exposure = 0.05;
                standalone.preflash.ymc_cc[axis] = offset;
                let fresh =
                    recipe::prepare_for_frame(&assets, &standalone, ORDINARY_RASTER).unwrap();
                let warm = publication
                    .admit_render_frame(
                        print_input(&publication, &captured, standalone.preflash),
                        &assets,
                        ORDINARY_RASTER,
                    )
                    .unwrap();
                let resolved = |state: &RenderState| {
                    let print = print_state(state);
                    let keys = print.resource_descriptors();
                    (
                        print.filters().preflash_cmy_cc()[2 - axis].to_bits(),
                        print.filters().hash(),
                        keys.main_illuminant_hash(),
                        keys.preflash_illuminant_hash(),
                    )
                };
                let words = resolved(&warm);
                assert_eq!(words, resolved(&fresh));
                assert_eq!(words.0, (offset as f32).to_bits());
                assert_eq!(words.2, *main.get_or_insert(words.2));
                if offset.is_sign_negative() {
                    assert_ne!(Some((words.1, words.3)), first);
                    assert!(Arc::ptr_eq(
                        negative.get_or_insert_with(|| Arc::clone(&warm)),
                        &warm
                    ));
                } else {
                    first = Some((words.1, words.3));
                }
            }
        }
    }

    #[test]
    fn failed_new_reading_keeps_the_last_success_and_does_not_substitute_it() {
        let assets = assets();
        let publication = Publication::new();
        let current = publication.test_input(1, direct());
        let held = publication
            .admit_render_frame(current.clone(), &assets, ORDINARY_RASTER)
            .unwrap();
        let invalid = Params {
            film_profile_key: "missing-profile".into(),
            ..direct()
        };
        assert!(matches!(
            publication.admit_render_frame(
                publication.test_input(2, invalid),
                &assets,
                ORDINARY_RASTER
            ),
            Err(Error::Preparation(_))
        ));
        let cached = publication
            .admit_frame(current, |_| panic!("failed frame replaced publication"))
            .unwrap();
        assert!(Arc::ptr_eq(&cached, &held));
    }

    #[test]
    fn frame_inputs_keep_their_owner_and_earlier_values() {
        let assets = assets();
        let publication = Publication::new();
        let other = Publication::new();
        let direct_input = publication.test_input(1, direct());
        let print_input = publication.test_input(2, params(ScanRoute::NegativePrint, 1));
        assert!(matches!(
            other.admit_frame(direct_input.clone(), |_| panic!(
                "other publication built a frame"
            )),
            Err(Error::FrameOwner)
        ));
        let print = publication
            .admit_render_frame(print_input, &assets, ORDINARY_RASTER)
            .unwrap();
        let direct = publication
            .admit_render_frame(direct_input, &assets, ORDINARY_RASTER)
            .unwrap();
        assert_eq!(direct.development().route(), ScanRoute::NegativeDirect);
        assert_eq!(print.development().route(), ScanRoute::NegativePrint);
    }
}
