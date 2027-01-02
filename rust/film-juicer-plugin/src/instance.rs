//! Safe per-effect publication orchestration. Host and CUDA owners stay outside.

#![forbid(unsafe_code)]
use std::sync::Arc;

use film_juicer_core::assets::Assets;
use film_juicer_core::capture::{Params, PreflashControls};
use film_juicer_core::{film, recipe, state};

use crate::submission::{self, Submission};

pub(crate) struct Instance {
    publication: state::Publication,
    submission: Submission,
}

impl Instance {
    pub(crate) fn new() -> Self {
        Self {
            publication: state::Publication::new(),
            submission: Submission::new(),
        }
    }
    pub(crate) fn bind_identity(&self, seed: u64, token: u64) -> Result<(), submission::Error> {
        self.submission.bind_identity(seed, token)
    }
    pub(crate) fn identity(&self) -> Option<submission::Identity> {
        self.submission.identity()
    }
    pub(crate) fn select_submission(
        &self,
        key: submission::Key,
    ) -> Result<submission::Selection, submission::Error> {
        self.submission.select(key)
    }
    pub(crate) fn publish_submission(
        &self,
        selection: &submission::Reservation,
    ) -> Result<(), submission::Error> {
        self.submission.publish(selection)
    }
    pub(crate) fn invalidate_submission(
        &self,
        instance: u64,
        device_id: i32,
        context: usize,
        epoch: u64,
        id: u64,
    ) -> Result<bool, submission::Error> {
        self.submission
            .invalidate(instance, device_id, context, epoch, id)
    }
    pub(crate) fn require_publication(&self) -> Result<(), state::Error> {
        self.publication.require_live()
    }
    pub(crate) fn frame_input(
        &self,
        params: Params,
        preflash: PreflashControls,
        processing: film::Processing,
        key: Vec<u8>,
    ) -> state::FrameInput<'_> {
        self.publication
            .frame_input(params, preflash, processing, key)
    }
    pub(crate) fn admit_frame(
        &self,
        input: state::FrameInput<'_>,
        assets: &Assets,
        frame: recipe::RenderFrame,
    ) -> Result<Arc<recipe::RenderState>, state::Error> {
        self.publication.admit_render_frame(input, assets, frame)
    }
    pub(crate) fn block(&self) {
        self.publication.block();
    }
}
