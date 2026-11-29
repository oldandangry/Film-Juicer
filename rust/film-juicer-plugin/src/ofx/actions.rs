//! Authored descriptor actions; host operations retain their own status rules.

#![forbid(unsafe_code)]

use super::{ofx_str, sys};
use super::host::{Callback, Status};

pub(super) fn describe_in_context(callback: &Callback<'_>) -> Result<(), Status> {
    if let Some(parameters) = callback.context_parameters()? {
        super::params::describe(callback, &parameters)?;
    }
    Ok(())
}

pub(super) fn describe(callback: &Callback<'_>) -> Result<(), Status> {
    let properties = callback.descriptor_properties()?;
    let label = c"Juicer";
    properties.set_string(ofx_str(sys::kOfxPropLabel), 0, label)?;
    // OFXS setLabels suppresses only these two optional property failures.
    let _ = properties.set_string(ofx_str(sys::kOfxPropShortLabel), 0, label);
    let _ = properties.set_string(ofx_str(sys::kOfxPropLongLabel), 0, label);
    properties.set_string(
        ofx_str(sys::kOfxImageEffectPluginPropGrouping),
        0,
        c"Negative-juice",
    )?;
    let index = properties.dimension(ofx_str(sys::kOfxImageEffectPropSupportedContexts))?;
    properties.set_string(
        ofx_str(sys::kOfxImageEffectPropSupportedContexts),
        index,
        ofx_str(sys::kOfxImageEffectContextFilter),
    )?;
    let index = properties.dimension(ofx_str(sys::kOfxImageEffectPropSupportedPixelDepths))?;
    properties.set_string(
        ofx_str(sys::kOfxImageEffectPropSupportedPixelDepths),
        index,
        ofx_str(sys::kOfxBitDepthFloat),
    )?;
    properties.set_int(ofx_str(sys::kOfxImageEffectPluginPropSingleInstance), 0, 0)?;
    properties.set_int(
        ofx_str(sys::kOfxImageEffectPluginPropHostFrameThreading),
        0,
        0,
    )?;
    properties.set_int(
        ofx_str(sys::kOfxImageEffectPropSupportsMultiResolution),
        0,
        1,
    )?;
    properties.set_int(ofx_str(sys::kOfxImageEffectPropSupportsTiles), 0, 0)?;
    properties.set_string(
        ofx_str(sys::kOfxImageEffectPluginRenderThreadSafety),
        0,
        ofx_str(sys::kOfxImageEffectRenderUnsafe),
    )?;
    properties.set_string(
        ofx_str(sys::kOfxImageEffectPropCudaRenderSupported),
        0,
        c"true",
    )?;
    properties.set_string(
        ofx_str(sys::kOfxImageEffectPropCudaStreamSupported),
        0,
        c"true",
    )
}
