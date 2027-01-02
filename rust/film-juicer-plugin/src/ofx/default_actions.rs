//! Default image-effect actions and their ordered host reads.
#![forbid(unsafe_code)]

use super::{ofx_str, sys};
use super::host::{Callback, Status};

const IMAGE_EFFECT_ACTION_BEGIN_SEQUENCE_RENDER: &[u8] =
    ofx_str(sys::kOfxImageEffectActionBeginSequenceRender).to_bytes();
const IMAGE_EFFECT_ACTION_END_SEQUENCE_RENDER: &[u8] =
    ofx_str(sys::kOfxImageEffectActionEndSequenceRender).to_bytes();
const IMAGE_EFFECT_ACTION_GET_REGION_OF_DEFINITION: &[u8] =
    ofx_str(sys::kOfxImageEffectActionGetRegionOfDefinition).to_bytes();
const IMAGE_EFFECT_ACTION_GET_REGIONS_OF_INTEREST: &[u8] =
    ofx_str(sys::kOfxImageEffectActionGetRegionsOfInterest).to_bytes();
const IMAGE_EFFECT_ACTION_GET_FRAMES_NEEDED: &[u8] =
    ofx_str(sys::kOfxImageEffectActionGetFramesNeeded).to_bytes();
const IMAGE_EFFECT_ACTION_GET_CLIP_PREFERENCES: &[u8] =
    ofx_str(sys::kOfxImageEffectActionGetClipPreferences).to_bytes();
const IMAGE_EFFECT_ACTION_IS_IDENTITY: &[u8] =
    ofx_str(sys::kOfxImageEffectActionIsIdentity).to_bytes();
const IMAGE_EFFECT_ACTION_GET_TIME_DOMAIN: &[u8] =
    ofx_str(sys::kOfxImageEffectActionGetTimeDomain).to_bytes();
const ACTION_PURGE_CACHES: &[u8] = ofx_str(sys::kOfxActionPurgeCaches).to_bytes();
const ACTION_SYNC_PRIVATE_DATA: &[u8] = ofx_str(sys::kOfxActionSyncPrivateData).to_bytes();
const ACTION_BEGIN_INSTANCE_EDIT: &[u8] = ofx_str(sys::kOfxActionBeginInstanceEdit).to_bytes();
const ACTION_END_INSTANCE_EDIT: &[u8] = ofx_str(sys::kOfxActionEndInstanceEdit).to_bytes();

#[derive(Clone, Copy)]
pub(super) enum DefaultAction {
    BeginSequence,
    EndSequence,
    Identity,
    RegionOfDefinition,
    RegionsOfInterest,
    FramesNeeded,
    ClipPreferences,
    TimeDomain,
    PurgeCaches,
    SyncPrivateData,
    BeginEdit,
    EndEdit,
}

impl DefaultAction {
    pub(super) fn from_bytes(action: &[u8]) -> Option<Self> {
        Some(match action {
            IMAGE_EFFECT_ACTION_BEGIN_SEQUENCE_RENDER => Self::BeginSequence,
            IMAGE_EFFECT_ACTION_END_SEQUENCE_RENDER => Self::EndSequence,
            IMAGE_EFFECT_ACTION_IS_IDENTITY => Self::Identity,
            IMAGE_EFFECT_ACTION_GET_REGION_OF_DEFINITION => Self::RegionOfDefinition,
            IMAGE_EFFECT_ACTION_GET_REGIONS_OF_INTEREST => Self::RegionsOfInterest,
            IMAGE_EFFECT_ACTION_GET_FRAMES_NEEDED => Self::FramesNeeded,
            IMAGE_EFFECT_ACTION_GET_CLIP_PREFERENCES => Self::ClipPreferences,
            IMAGE_EFFECT_ACTION_GET_TIME_DOMAIN => Self::TimeDomain,
            ACTION_PURGE_CACHES => Self::PurgeCaches,
            ACTION_SYNC_PRIVATE_DATA => Self::SyncPrivateData,
            ACTION_BEGIN_INSTANCE_EDIT => Self::BeginEdit,
            ACTION_END_INSTANCE_EDIT => Self::EndEdit,
            _ => return None,
        })
    }

    pub(super) fn requires_input(self) -> bool {
        matches!(
            self,
            Self::BeginSequence
                | Self::EndSequence
                | Self::Identity
                | Self::RegionOfDefinition
                | Self::RegionsOfInterest
                | Self::FramesNeeded
        )
    }

    pub(super) fn requires_output(self) -> bool {
        matches!(
            self,
            Self::Identity
                | Self::RegionOfDefinition
                | Self::RegionsOfInterest
                | Self::FramesNeeded
                | Self::ClipPreferences
                | Self::TimeDomain
        )
    }
}

pub(super) fn run(callback: &Callback<'_>, action: DefaultAction) -> Result<(), Status> {
    callback.instance()?.require_live()?;
    match action {
        DefaultAction::BeginSequence | DefaultAction::EndSequence => {
            if matches!(action, DefaultAction::BeginSequence) {
                callback.action_double(ofx_str(sys::kOfxImageEffectPropFrameRange), 0)?;
                callback.action_double(ofx_str(sys::kOfxImageEffectPropFrameRange), 1)?;
                callback.action_double(ofx_str(sys::kOfxImageEffectPropFrameStep), 0)?;
            }
            scale(callback)?;
            callback.optional_int(c"OfxImageEffectPropOpenCLEnabled");
            callback.optional_int(ofx_str(sys::kOfxImageEffectPropCudaEnabled));
            callback.optional_int(c"OfxImageEffectPropMetalEnabled");
            callback.optional_pointer(c"OfxImageEffectPropOpenCLCommandQueue");
            callback.optional_pointer(ofx_str(sys::kOfxImageEffectPropCudaStream));
            callback.optional_pointer(c"OfxImageEffectPropMetalCommandQueue");
            callback.action_int(ofx_str(sys::kOfxPropIsInteractive), 0)?;
            callback.optional_int(ofx_str(sys::kOfxImageEffectPropSequentialRenderStatus));
            callback.optional_int(ofx_str(sys::kOfxImageEffectPropInteractiveRenderStatus));
        }
        DefaultAction::Identity => {
            callback.action_double(ofx_str(sys::kOfxPropTime), 0)?;
            scale(callback)?;
            for index in 0..4 {
                callback.action_int(ofx_str(sys::kOfxImageEffectPropRenderWindow), index)?;
            }
            callback.action_field()?;
        }
        DefaultAction::RegionOfDefinition => {
            scale(callback)?;
            callback.action_double(ofx_str(sys::kOfxPropTime), 0)?;
        }
        DefaultAction::RegionsOfInterest => {
            scale(callback)?;
            for index in 0..4 {
                callback.action_double(ofx_str(sys::kOfxImageEffectPropRegionOfInterest), index)?;
            }
            callback.action_double(ofx_str(sys::kOfxPropTime), 0)?;
        }
        DefaultAction::FramesNeeded => {
            callback.action_double(ofx_str(sys::kOfxPropTime), 0)?;
        }
        DefaultAction::ClipPreferences
        | DefaultAction::TimeDomain
        | DefaultAction::PurgeCaches
        | DefaultAction::SyncPrivateData
        | DefaultAction::BeginEdit
        | DefaultAction::EndEdit => {}
    }
    Ok(())
}

fn scale(callback: &Callback<'_>) -> Result<(), Status> {
    callback.action_double(ofx_str(sys::kOfxImageEffectPropRenderScale), 0)?;
    callback.action_double(ofx_str(sys::kOfxImageEffectPropRenderScale), 1)?;
    Ok(())
}
