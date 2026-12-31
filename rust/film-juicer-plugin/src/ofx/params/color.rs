//! Input, print, glare and output descriptors.

use super::*;
use super::Property::*;

const RETAINED_CONTROL_HINT: &CStr =
    c"This setting is saved with the project and currently has no effect on the rendered image.";

pub(super) const INPUT: &[Descriptor] = &[
Descriptor::group(c"InputGroup", c"Input", &[
]),
Descriptor::parameter(ParamId::Exposure, c"Camera offset (EV)", &[
    Hint(c"Adds or removes light at the film, even with Auto on. +1 doubles the light. Print balance can reduce the visible change."),
    Double(DEFAULT, &[0.0]),
    Double(MIN, &[-8.0]),
    Double(MAX, &[8.0]),
    Double(DISPLAY_MIN, &[-4.0]),
    Double(DISPLAY_MAX, &[4.0]),
    Parent(c"InputGroup"),
]),
Descriptor::parameter(ParamId::CameraMeteringMethod, c"Metering method", &[
    Choices(&[c"Center-weighted", c"Average", c"Median", c"Partial", c"Matrix", c"Multi-zone", c"Highlight-weighted"]),
    Hint(c"Chooses which parts of the scene influence Auto."),
    Int(DEFAULT, 0),
    Parent(c"InputGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::CameraAutoExposure, c"Auto exposure (camera)", &[
    Hint(c"Sets starting exposure from the input. Turn off for a fixed starting exposure."),
    Int(DEFAULT, 1),
    Parent(c"InputGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::CameraFilmFormatPreset, c"Camera film format preset", &[
    Choices(&[c"Custom", c"APS-C film (25 mm)", c"35 mm / 135 (36 mm)", c"645 / 6x4.5 (56 mm)", c"6x7 (70 mm)", c"4x5 (120 mm)", c"Super 16 (11.66 mm)", c"35mm Academy (21.95 mm)", c"Super 35 (24.89 mm)", c"VistaVision 8-perf (37.72 mm)", c"IMAX/65mm (70.4 mm)"]),
    Int(DEFAULT, 0),
    Hint(c"Choose a film format preset; the selected long edge is written to the editable control below."),
    Parent(c"InputGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::CameraFilmFormatMm, c"Camera film format (mm)", &[
    Double(DEFAULT, &[35.0]),
    Double(MIN, &[8.0]),
    Double(MAX, &[120.0]),
    Double(DISPLAY_MIN, &[8.0]),
    Double(DISPLAY_MAX, &[120.0]),
    Double(INCREMENT, &[1.0]),
    Hint(c"Longest capture dimension in millimeters; used for micrometer-to-pixel conversions."),
    Parent(c"InputGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
];

pub(super) const INPUT_COLOR: &[Descriptor] = &[
Descriptor::parameter(ParamId::FilmProfileKey, c"Film stock", &[
    Profiles(Role::Film),
    Text(DEFAULT, &[c"kodak_portra_400"]),
    Parent(c"InputGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::FilmProcessing, c"Film Push/Pull", &[
    Hint(c"Changes development. Push for longer development, pull for shorter. Brightness and colour depend on the film. Most responses are estimates, including all -2 settings. Pre-pushed Portras and Kodachrome 64 ignore both controls."),
    Double(DEFAULT, &[0.0]),
    Double(MIN, &[-2.0]),
    Double(MAX, &[2.0]),
    Double(DISPLAY_MIN, &[-2.0]),
    Double(DISPLAY_MAX, &[2.0]),
    Int(ANIMATES, 1),
    Parent(c"InputGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::LinkProcessingExposure, c"Change camera EV with Push/Pull", &[
    Hint(c"A +1 push gives the film one stop less light. A −1 pull gives it one stop more. Leave off for development alone. Brightness can still change."),
    Int(DEFAULT, 0),
    Int(ANIMATES, 0),
    Parent(c"InputGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::SpectralUpsampling, c"Spectral upsampling", &[
    Choices(&[c"Hanatos", c"Mallett", c"Arctic", c"Athanor"]),
    Hint(c"Choose the spectral reconstruction method used for film exposure. Hanatos uses the Hanatos 2025 LUT when available; Mallett uses the Mallett 2019 sRGB basis reconstruction; Arctic and Athanor use the Arctic 2026 beta04 and Athanor 2027 reflectance LUTs respectively."),
    Int(DEFAULT, 0),
    Parent(c"InputGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::InputColorSpace, c"Input color space", &[
    Choices(&[c"DaVinci Wide Gamut", c"ITU-R BT.2020", c"ACES2065-1", c"sRGB / Rec.709", c"DaVinci Wide Gamut / DaVinci Intermediate", c"ACEScct (AP1)", c"Sony S-Gamut3.Cine / S-Log3", c"ARRI Wide Gamut 3 / LogC3 EI 800", c"ARRI Wide Gamut 4 / LogC4", c"Rec.709 / Gamma 2.4"]),
    Int(DEFAULT, 0),
    Parent(c"InputGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::InputCctfDecoding, c"Decode input CCTF", &[
    Hint(c"Enable to decode the selected input curve. Leave off for linear RGB in the selected colour space."),
    Int(DEFAULT, 0),
    Parent(c"InputGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::group(c"InputAdvancedGroup", c"Advanced", &[
    Closed,
    Parent(c"InputGroup"),
]),
Descriptor::parameter(ParamId::InputCompression, c"Input gamut compression", &[
    Hint(c"Compress out-of-domain input chromaticities before TC spectral reconstruction."),
    Int(DEFAULT, 1),
    Parent(c"InputAdvancedGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::Hanatos2025AdaptationWindow, c"hanatos2025 adaptation window", &[
    Hint(c"Apply the Hanatos 2025 bandpass adaptation window when reconstructing spectra."),
    Int(DEFAULT, 1),
    Parent(c"InputAdvancedGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::Hanatos2025AdaptationSurface, c"hanatos2025 adaptation surface", &[
    Hint(c"Apply the Hanatos 2025 surface adaptation polynomial when reconstructing spectra."),
    Int(DEFAULT, 0),
    Parent(c"InputAdvancedGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
];

pub(super) const PRINT: &[Descriptor] = &[
Descriptor::group(c"PrintGroup", c"Print", &[
]),
Descriptor::parameter(ParamId::PrintProfileKey, c"Print paper", &[
    Profiles(Role::Print),
    Text(DEFAULT, &[c"kodak_portra_endura"]),
    Parent(c"PrintGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::ScanRoute, c"Scan route", &[
    StringChoices(&[(c"NegativeDirectScan", c"Negative direct scan"), (c"NegativePrintScan", c"Negative print scan"), (c"PositiveDirectScan", c"Positive direct scan"), (c"PositivePrintScan", c"Positive print scan")]),
    Text(DEFAULT, &[c"NegativePrintScan"]),
    Parent(c"PrintGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::PrintExposure, c"Print exposure (×)", &[
    Hint(c"Adjusts light reaching the paper after balancing. 1× leaves it unchanged."),
    Double(DEFAULT, &[1.0]),
    Double(DISPLAY_MIN, &[0.1]),
    Double(DISPLAY_MAX, &[10.0]),
    Parent(c"PrintGroup"),
]),
Descriptor::parameter(ParamId::PrintPreflash, c"Print preflash", &[
    Double(DEFAULT, &[0.0]),
    Double(DISPLAY_MIN, &[0.0]),
    Double(DISPLAY_MAX, &[1.0]),
    Parent(c"PrintGroup"),
]),
Descriptor::parameter(ParamId::PrintPreflashY, c"Preflash Y offset (Kodak CC)", &[
    Hint(c"Shift yellow filtration for preflash only. Zero uses the calibrated neutral. Positive values reduce blue light."),
    Double(DEFAULT, &[0.0]),
    Double(DISPLAY_MIN, &[-200.0]),
    Double(DISPLAY_MAX, &[200.0]),
    Double(INCREMENT, &[1.0]),
    Int(ANIMATES, 1),
    Parent(c"PrintGroup"),
]),
Descriptor::parameter(ParamId::PrintPreflashM, c"Preflash M offset (Kodak CC)", &[
    Hint(c"Shift magenta filtration for preflash only. Zero uses the calibrated neutral. Positive values reduce green light."),
    Double(DEFAULT, &[0.0]),
    Double(DISPLAY_MIN, &[-200.0]),
    Double(DISPLAY_MAX, &[200.0]),
    Double(INCREMENT, &[1.0]),
    Int(ANIMATES, 1),
    Parent(c"PrintGroup"),
]),
Descriptor::parameter(ParamId::PrintPreflashC, c"Preflash C offset (Kodak CC)", &[
    Hint(c"Shift cyan filtration for preflash only. Zero uses the calibrated neutral. Positive values reduce red light."),
    Double(DEFAULT, &[0.0]),
    Double(DISPLAY_MIN, &[-200.0]),
    Double(DISPLAY_MAX, &[200.0]),
    Double(INCREMENT, &[1.0]),
    Int(ANIMATES, 1),
    Parent(c"PrintGroup"),
]),
Descriptor::parameter(ParamId::PrintExposureCompensation, c"Balance print for camera EV", &[
    Hint(c"Enable to include the camera offset and linked change. Disable to balance the same film at zero offset. Both agree at zero total offset. A colour cast can remain."),
    Int(DEFAULT, 1),
    Parent(c"PrintGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::EnlargerY, c"Enlarger Y offset (Kodak CC)", &[
    Double(DEFAULT, &[0.0]),
    Double(DISPLAY_MIN, &[-200.0]),
    Double(DISPLAY_MAX, &[200.0]),
    Double(INCREMENT, &[1.0]),
    Parent(c"PrintGroup"),
]),
Descriptor::parameter(ParamId::EnlargerM, c"Enlarger M offset (Kodak CC)", &[
    Double(DEFAULT, &[0.0]),
    Double(DISPLAY_MIN, &[-200.0]),
    Double(DISPLAY_MAX, &[200.0]),
    Double(INCREMENT, &[1.0]),
    Parent(c"PrintGroup"),
]),
Descriptor::parameter(ParamId::EnlargerC, c"Enlarger C offset (Kodak CC)", &[
    Hint(c"User cyan offset carried as FilmJuicerMainCFilterShift at the print recipe boundary."),
    Double(DEFAULT, &[0.0]),
    Double(DISPLAY_MIN, &[-200.0]),
    Double(DISPLAY_MAX, &[200.0]),
    Double(INCREMENT, &[1.0]),
    Parent(c"PrintGroup"),
]),
];

pub(super) const GLARE: &[Descriptor] = &[
    Descriptor::group(c"GlareGroup", c"Glare", &[Closed]),
    Descriptor::parameter(
        ParamId::GlareActive,
        c"Add glare",
        &[
            Int(DEFAULT, 1),
            Hint(c"Add glare to the print (scanner-stage stray light)."),
            Parent(c"GlareGroup"),
            Int(EVALUATE_ON_CHANGE, 1),
        ],
    ),
    Descriptor::parameter(
        ParamId::GlarePercent,
        c"Glare percent",
        &[
            Double(DEFAULT, &[0.03]),
            Double(MIN, &[0.0]),
            Double(MAX, &[1.0]),
            Double(DISPLAY_MIN, &[0.0]),
            Double(DISPLAY_MAX, &[0.5]),
            Double(INCREMENT, &[0.05]),
            Hint(c"Percentage of glare light (typ. 0.10-0.25). Value is in percent, not fraction."),
            Parent(c"GlareGroup"),
            Int(EVALUATE_ON_CHANGE, 1),
        ],
    ),
    Descriptor::parameter(
        ParamId::GlareRoughness,
        c"Glare roughness",
        &[
            Double(DEFAULT, &[0.7]),
            Double(MIN, &[0.0]),
            Double(MAX, &[1.0]),
            Double(DISPLAY_MIN, &[0.0]),
            Double(DISPLAY_MAX, &[1.0]),
            Hint(c"Glare roughness (0-1). Stddev = roughness * percent."),
            Parent(c"GlareGroup"),
            Int(EVALUATE_ON_CHANGE, 1),
        ],
    ),
    Descriptor::parameter(
        ParamId::GlareBlurSigmaPx,
        c"Glare blur sigma (px)",
        &[
            Double(DEFAULT, &[0.5]),
            Double(MIN, &[0.0]),
            Double(MAX, &[10.0]),
            Double(DISPLAY_MIN, &[0.0]),
            Double(DISPLAY_MAX, &[3.0]),
            Hint(c"Gaussian blur sigma in pixels applied to the glare field."),
            Parent(c"GlareGroup"),
            Int(EVALUATE_ON_CHANGE, 1),
        ],
    ),
    Descriptor::parameter(
        ParamId::PrintShadowCompensationFactor,
        c"Compensation removal factor",
        &[
            Double(DEFAULT, &[0.0]),
            Double(MIN, &[0.0]),
            Double(MAX, &[1.0]),
            Double(DISPLAY_MIN, &[0.0]),
            Double(DISPLAY_MAX, &[0.2]),
            Double(INCREMENT, &[0.05]),
            Hint(RETAINED_CONTROL_HINT),
            Parent(c"GlareGroup"),
            Int(EVALUATE_ON_CHANGE, 1),
        ],
    ),
    Descriptor::parameter(
        ParamId::PrintShadowCompensationDensity,
        c"Compensation removal density",
        &[
            Double(DEFAULT, &[1.2]),
            Double(MIN, &[0.0]),
            Double(MAX, &[3.0]),
            Double(DISPLAY_MIN, &[0.8]),
            Double(DISPLAY_MAX, &[2.0]),
            Hint(RETAINED_CONTROL_HINT),
            Parent(c"GlareGroup"),
            Int(EVALUATE_ON_CHANGE, 1),
        ],
    ),
    Descriptor::parameter(
        ParamId::PrintShadowCompensationTransition,
        c"Compensation removal transition",
        &[
            Double(DEFAULT, &[0.3]),
            Double(MIN, &[0.0]),
            Double(MAX, &[2.0]),
            Double(DISPLAY_MIN, &[0.0]),
            Double(DISPLAY_MAX, &[0.8]),
            Hint(RETAINED_CONTROL_HINT),
            Parent(c"GlareGroup"),
            Int(EVALUATE_ON_CHANGE, 1),
        ],
    ),
    Descriptor::parameter(
        ParamId::ReferenceIlluminant,
        c"Reference illuminant",
        &[
            Choices(&[
                c"D65",
                c"D55",
                c"D50",
                c"TH-KG3-L",
                c"T",
                c"K75P",
                c"Equal energy",
            ]),
            Int(DEFAULT, 0),
            Hint(RETAINED_CONTROL_HINT),
            Int(EVALUATE_ON_CHANGE, 1),
        ],
    ),
    Descriptor::parameter(
        ParamId::EnlargerIlluminant,
        c"Enlarger illuminant",
        &[
            Choices(&[
                c"D65",
                c"D55",
                c"D50",
                c"TH-KG3",
                c"TH-KG3-L",
                c"T",
                c"K75P",
                c"Equal energy",
            ]),
            Int(DEFAULT, 3),
            Int(EVALUATE_ON_CHANGE, 1),
        ],
    ),
];

pub(super) const OUTPUT: &[Descriptor] = &[
Descriptor::group(c"OutputEncodingGroup", c"Output encoding", &[
]),
Descriptor::parameter(ParamId::OutputColorSpace, c"Output color space", &[
    Choices(&[c"sRGB", c"DCI-P3", c"Display P3", c"Adobe RGB (1998)", c"ITU-R BT.2020", c"ProPhoto RGB", c"ACES2065-1", c"DaVinci Wide Gamut Intermediate", c"Rec. 709", c"ACEScct (AP1)"]),
    Int(DEFAULT, 0),
    Parent(c"OutputEncodingGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::OutputCctfEncoding, c"Apply output CCTF", &[
    Hint(c"Apply the selected output curve and clip RGB to 0-1. Turn off for linear RGB and control clipping with Clip output."),
    Int(DEFAULT, 1),
    Parent(c"OutputEncodingGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::ClipOutput, c"Clip output", &[
    Hint(c"Limit linear RGB to 0-1. Turn off to keep negative values and highlights above 1.0. Output gamut compression can still reduce highlights."),
    Int(DEFAULT, 1),
    Parent(c"OutputEncodingGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
Descriptor::parameter(ParamId::OutputGamutCompression, c"Output gamut compression", &[
    Hint(c"Compress destination-linear highlights and chroma before scanner optics."),
    Int(DEFAULT, 1),
    Parent(c"OutputEncodingGroup"),
    Int(EVALUATE_ON_CHANGE, 1),
]),
];
