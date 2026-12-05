#pragma once

// Resolved film or gate dust settings shared by native host readers and CUDA.
struct DefectDust final {
    float cellWidthMm = 0.0f;
    float cellHeightMm = 0.0f;
    float slotProbability = 0.0f;
    float softnessMinMm = 0.0f;
    float softnessMaxMm = 0.0f;
    float softnessSizeCapFraction = 0.0f;
    float supportXMm = 0.0f;
    float supportYMm = 0.0f;
    float fiberFraction = 0.0f;
    float fiberDriftFraction = 0.0f;
    float fiberFirstKnotMin = 0.0f;
    float fiberFirstKnotMax = 0.0f;
    float fiberSecondKnotMin = 0.0f;
    float fiberSecondKnotMax = 0.0f;
    float fiberInteriorWidthMinFraction = 0.0f;
    float fiberInteriorWidthMaxFraction = 0.0f;
    float diameterMinMm = 0.0f;
    float diameterBulkMaxMm = 0.0f;
    float diameterMaxMm = 0.0f;
    float diameterTailFraction = 0.0f;
    float fiberLengthMinMm = 0.0f;
    float fiberLengthMaxMm = 0.0f;
    float fiberWidthMinMm = 0.0f;
    float fiberWidthMaxMm = 0.0f;
    float opacityFaintCumulative = 0.0f;
    float opacityIntermediateCumulative = 0.0f;
    float compactOpacityMin = 0.0f;
    float compactOpacityFaintEnd = 0.0f;
    float compactOpacityIntermediateEnd = 0.0f;
    float compactOpacityMax = 0.0f;
    float fiberOpacityMin = 0.0f;
    float fiberOpacityFaintEnd = 0.0f;
    float fiberOpacityIntermediateEnd = 0.0f;
    float fiberOpacityMax = 0.0f;
    float compactDominantAspectMin = 0.0f;
    float compactDominantAspectMax = 0.0f;
    float compactSubsidiaryScaleMin = 0.0f;
    float compactSubsidiaryScaleMax = 0.0f;
    float compactSubsidiaryAspectMin = 0.0f;
    float compactSubsidiaryAspectMax = 0.0f;
    float compactSubsidiaryOffsetMax = 0.0f;
    float compactSubsidiaryAngleMaxRadians = 0.0f;
};
