//! Color preparation. XYZ operands are unsanitized; whites are Y-relative.

mod output;
pub use output::{Cctf, CctfKind, OutputColor, output_color};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum OutputSpace {
    Srgb,
    DciP3,
    DisplayP3,
    AdobeRgb,
    Bt2020,
    ProPhotoRgb,
    Aces2065,
    DaVinciWideGamut,
    Rec709,
    AcesCct,
}

pub(crate) const OUTPUT_COUNT: usize = OutputSpace::AcesCct as usize + 1;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OutputMode {
    pub encode: bool,
    pub clip: bool,
}

impl OutputMode {
    /// Preserve the original scanner tags and use 3 for unclipped encoded RGB.
    pub(crate) fn hash_tag(self) -> u8 {
        u8::from(self.encode) | (u8::from(!self.clip) << 1)
    }
}

impl TryFrom<u32> for OutputSpace {
    type Error = ();
    fn try_from(tag: u32) -> Result<Self, Self::Error> {
        match tag {
            0 => Ok(Self::Srgb),
            1 => Ok(Self::DciP3),
            2 => Ok(Self::DisplayP3),
            3 => Ok(Self::AdobeRgb),
            4 => Ok(Self::Bt2020),
            5 => Ok(Self::ProPhotoRgb),
            6 => Ok(Self::Aces2065),
            7 => Ok(Self::DaVinciWideGamut),
            8 => Ok(Self::Rec709),
            9 => Ok(Self::AcesCct),
            _ => Err(()),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Whites {
    pub source_xyz: [f32; 3],
    pub destination_xyz: [f32; 3],
}

const CAT16: [f32; 9] = [
    0.401288, 0.650173, -0.051461, -0.250268, 1.204414, 0.045854, -0.002079, 0.048952, 0.953127,
];

// Round the reciprocal in f32 before multiplying. Dividing each cofactor by the
// determinant directly can change the inverse.
const fn cat16_inverse() -> [f32; 9] {
    let m = CAT16;
    let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6]);
    let inv_det = 1.0 / det;
    [
        (m[4] * m[8] - m[5] * m[7]) * inv_det,
        (m[2] * m[7] - m[1] * m[8]) * inv_det,
        (m[1] * m[5] - m[2] * m[4]) * inv_det,
        (m[5] * m[6] - m[3] * m[8]) * inv_det,
        (m[0] * m[8] - m[2] * m[6]) * inv_det,
        (m[2] * m[3] - m[0] * m[5]) * inv_det,
        (m[3] * m[7] - m[4] * m[6]) * inv_det,
        (m[1] * m[6] - m[0] * m[7]) * inv_det,
        (m[0] * m[4] - m[1] * m[3]) * inv_det,
    ]
}
const CAT16_INVERSE: [f32; 9] = cat16_inverse();

fn multiply(matrix: [f32; 9], xyz: [f32; 3]) -> [f32; 3] {
    [
        matrix[0] * xyz[0] + matrix[1] * xyz[1] + matrix[2] * xyz[2],
        matrix[3] * xyz[0] + matrix[4] * xyz[1] + matrix[5] * xyz[2],
        matrix[6] * xyz[0] + matrix[7] * xyz[1] + matrix[8] * xyz[2],
    ]
}

fn normalize_white(mut xyz: [f32; 3]) -> [f32; 3] {
    for value in &mut xyz {
        // std::max(0.0f, value) selects the first operand on a zero tie.
        if !value.is_finite() || *value <= 0.0 {
            *value = 0.0;
        }
    }
    let y = if xyz[1] > 0.0 { xyz[1] } else { 1.0 };
    let inv_y = 1.0 / y;
    for value in &mut xyz {
        *value *= inv_y;
    }
    xyz[1] = 1.0;
    xyz
}

pub fn adapt_cat16(xyz: [f32; 3], whites: Whites) -> [f32; 3] {
    let source_lms = multiply(CAT16, normalize_white(whites.source_xyz));
    let destination_lms = multiply(CAT16, normalize_white(whites.destination_xyz));
    let mut lms = multiply(CAT16, xyz);
    for channel in 0..3 {
        let scale = if source_lms[channel] > 1e-6 {
            destination_lms[channel] / source_lms[channel]
        } else {
            1.0
        };
        lms[channel] *= scale;
    }
    multiply(CAT16_INVERSE, lms)
}

pub fn cat16_matrix(whites: Whites) -> [f32; 9] {
    let mut matrix = [0.0; 9];
    for column in 0..3 {
        let mut basis = [0.0; 3];
        basis[column] = 1.0;
        let adapted = adapt_cat16(basis, whites);
        for row in 0..3 {
            matrix[row * 3 + column] = adapted[row];
        }
    }
    matrix
}

const CAT02: [f32; 9] = [
    0.7328, 0.4296, -0.1624, -0.7036, 1.6975, 0.0061, 0.003, 0.0136, 0.9834,
];
const CAT02_INVERSE: [f32; 9] = [
    1.0961238, -0.278869, 0.1827452, 0.454369, 0.4735332, 0.0720978, -0.0096276, -0.005698,
    1.0153256,
];

pub fn adapt_cat02(xyz: [f32; 3], whites: Whites) -> [f32; 3] {
    let source_lms = multiply(CAT02, normalize_white(whites.source_xyz));
    let destination_lms = multiply(CAT02, normalize_white(whites.destination_xyz));
    let mut lms = multiply(CAT02, xyz);
    for channel in 0..3 {
        let scale = if source_lms[channel] > 1e-6 {
            destination_lms[channel] / source_lms[channel]
        } else {
            1.0
        };
        let value = lms[channel];
        lms[channel] = scale * value;
    }
    multiply(CAT02_INVERSE, lms)
}

pub fn cat02_matrix(whites: Whites) -> [f32; 9] {
    let mut matrix = [0.0; 9];
    for column in 0..3 {
        let mut basis = [0.0; 3];
        basis[column] = 1.0;
        let adapted = adapt_cat02(basis, whites);
        for row in 0..3 {
            matrix[row * 3 + column] = adapted[row];
        }
    }
    matrix
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum InputSpace {
    DaVinciWideGamut,
    Bt2020,
    Aces2065_1,
    SrgbRec709,
    DaVinciIntermediate,
    AcesCct,
    SonySLog3,
    ArriLogC3,
    ArriLogC4,
    Rec709Gamma24,
}

impl TryFrom<i32> for InputSpace {
    type Error = ();

    fn try_from(tag: i32) -> Result<Self, Self::Error> {
        match tag {
            0 => Ok(Self::DaVinciWideGamut),
            1 => Ok(Self::Bt2020),
            2 => Ok(Self::Aces2065_1),
            3 => Ok(Self::SrgbRec709),
            4 => Ok(Self::DaVinciIntermediate),
            5 => Ok(Self::AcesCct),
            6 => Ok(Self::SonySLog3),
            7 => Ok(Self::ArriLogC3),
            8 => Ok(Self::ArriLogC4),
            9 => Ok(Self::Rec709Gamma24),
            _ => Err(()),
        }
    }
}

#[derive(Clone, Copy)]
pub struct InputMatrices {
    pub rgb_to_xyz: [f32; 9],
    pub nominal_white_xyz: [f32; 3],
    pub xyz_to_linear_srgb: [f32; 9],
    pub d65_white_xyz: [f32; 3],
}

/// A complete immutable input transform, assembled by the film-input constructor.
pub struct InputColor {
    space: InputSpace,
    decode_cctf: bool,
    rgb_to_xyz: [f32; 9],
    xyz_adapt: [f32; 9],
    xyz_to_linear_srgb: [f32; 9],
    nominal_white_xyz: [f32; 3],
    projection_white_xyz: [f32; 3],
}
impl InputColor {
    pub(crate) fn from_matrices(
        space: InputSpace,
        decode_cctf: bool,
        matrices: InputMatrices,
        xyz_adapt: [f32; 9],
        projection_white_xyz: [f32; 3],
    ) -> Self {
        Self {
            space,
            decode_cctf,
            rgb_to_xyz: matrices.rgb_to_xyz,
            xyz_adapt,
            xyz_to_linear_srgb: matrices.xyz_to_linear_srgb,
            nominal_white_xyz: matrices.nominal_white_xyz,
            projection_white_xyz,
        }
    }
    pub fn space(&self) -> InputSpace {
        self.space
    }
    pub fn decode_cctf(&self) -> bool {
        self.decode_cctf
    }
    pub fn rgb_to_xyz(&self) -> &[f32; 9] {
        &self.rgb_to_xyz
    }
    pub fn xyz_adapt(&self) -> &[f32; 9] {
        &self.xyz_adapt
    }
    pub fn xyz_to_linear_srgb(&self) -> &[f32; 9] {
        &self.xyz_to_linear_srgb
    }
    pub fn nominal_white_xyz(&self) -> &[f32; 3] {
        &self.nominal_white_xyz
    }
    pub fn projection_white_xyz(&self) -> &[f32; 3] {
        &self.projection_white_xyz
    }
    pub fn to_conversion(&self) -> InputConversion {
        InputConversion {
            space: self.space,
            decode_cctf: self.decode_cctf,
            rgb_to_xyz: self.rgb_to_xyz,
            xyz_adaptation: Some(self.xyz_adapt),
        }
    }
}

#[derive(Clone, Copy)]
pub struct InputConversion {
    pub space: InputSpace,
    pub decode_cctf: bool,
    pub rgb_to_xyz: [f32; 9],
    pub xyz_adaptation: Option<[f32; 9]>,
}

pub struct ConvertedRgb {
    pub rgb: [f32; 3],
    pub xyz: [f32; 3],
}

#[expect(
    clippy::excessive_precision,
    reason = "Preserve the authored native f32 input matrix literals"
)]
const DWG_TO_XYZ: [f32; 9] = [
    0.70062239,
    0.14877482,
    0.10105872,
    0.27411851,
    0.87363190,
    -0.14775041,
    -0.09896291,
    -0.13789533,
    1.32591599,
];
#[expect(
    clippy::excessive_precision,
    reason = "The native DWG inverse is authored independently of its forward matrix"
)]
const XYZ_TO_DWG: [f32; 9] = [
    1.51667204,
    -0.28147805,
    -0.14696363,
    -0.46491710,
    1.25142378,
    0.17488461,
    0.07578536,
    0.08076209,
    0.76034476,
];
#[expect(
    clippy::excessive_precision,
    reason = "Preserve the authored native f32 input matrix literals"
)]
const BT2020_TO_XYZ: [f32; 9] = [
    0.63695806, 0.14461690, 0.16888097, 0.26270020, 0.67799807, 0.05930172, 0.00000000, 0.02807269,
    1.06098509,
];
#[expect(
    clippy::excessive_precision,
    reason = "Preserve the authored native f32 input matrix literals"
)]
const ACES_TO_XYZ: [f32; 9] = [
    0.95255238,
    0.00000000,
    0.00009368,
    0.34396645,
    0.72816610,
    -0.07213255,
    0.00000000,
    0.00000000,
    1.00882518,
];
// Native-white RGB to XYZ, row-major, rounded once from Colour 0.4.7.
const AP1_TO_XYZ: [f32; 9] = [
    0.6624542,
    0.1340042,
    0.15618768,
    0.27222872,
    0.67408174,
    0.053689517,
    -0.0055746497,
    0.0040607336,
    1.0103391,
];
const S_GAMUT3_CINE_TO_XYZ: [f32; 9] = [
    0.5990839,
    0.24892552,
    0.10244649,
    0.21507582,
    0.8850685,
    -0.10014432,
    -0.03206585,
    -0.02765839,
    1.148782,
];
const AWG3_TO_XYZ: [f32; 9] = [
    0.638008, 0.214704, 0.097744, 0.291954, 0.823841, -0.115795, 0.002798, -0.067034, 1.153294,
];
const AWG4_TO_XYZ: [f32; 9] = [
    0.7048583,
    0.1297603,
    0.11583731,
    0.25452417,
    0.78147775,
    -0.03600191,
    0.0,
    0.0,
    1.0890578,
];
const SRGB_TO_XYZ: [f32; 9] = [
    0.4124, 0.3576, 0.1805, 0.2126, 0.7152, 0.0722, 0.0193, 0.1192, 0.9505,
];
#[expect(
    clippy::excessive_precision,
    reason = "Preserve the authored decimal values at the native f32 precision for nominal input D65"
)]
const INPUT_D65: [f32; 3] = [0.95045590, 1.0, 1.08905780];
#[expect(
    clippy::excessive_precision,
    reason = "Preserve the authored native ACES nominal white"
)]
const INPUT_ACES_WHITE: [f32; 3] = [0.95264608, 1.0, 1.00882518];

fn inverse(m: [f32; 9]) -> [f32; 9] {
    let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if !det.is_finite() || det.abs() <= 1e-6 {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let inv_det = 1.0 / det;
    [
        (m[4] * m[8] - m[5] * m[7]) * inv_det,
        (m[2] * m[7] - m[1] * m[8]) * inv_det,
        (m[1] * m[5] - m[2] * m[4]) * inv_det,
        (m[5] * m[6] - m[3] * m[8]) * inv_det,
        (m[0] * m[8] - m[2] * m[6]) * inv_det,
        (m[2] * m[3] - m[0] * m[5]) * inv_det,
        (m[3] * m[7] - m[4] * m[6]) * inv_det,
        (m[1] * m[6] - m[0] * m[7]) * inv_det,
        (m[0] * m[4] - m[1] * m[3]) * inv_det,
    ]
}

pub fn input_matrices(space: InputSpace) -> InputMatrices {
    InputMatrices {
        rgb_to_xyz: match space {
            InputSpace::DaVinciWideGamut | InputSpace::DaVinciIntermediate => DWG_TO_XYZ,
            InputSpace::Bt2020 => BT2020_TO_XYZ,
            InputSpace::Aces2065_1 => ACES_TO_XYZ,
            InputSpace::SrgbRec709 | InputSpace::Rec709Gamma24 => SRGB_TO_XYZ,
            InputSpace::AcesCct => AP1_TO_XYZ,
            InputSpace::SonySLog3 => S_GAMUT3_CINE_TO_XYZ,
            InputSpace::ArriLogC3 => AWG3_TO_XYZ,
            InputSpace::ArriLogC4 => AWG4_TO_XYZ,
        },
        nominal_white_xyz: match space {
            InputSpace::Aces2065_1 | InputSpace::AcesCct => INPUT_ACES_WHITE,
            InputSpace::DaVinciWideGamut
            | InputSpace::Bt2020
            | InputSpace::SrgbRec709
            | InputSpace::DaVinciIntermediate
            | InputSpace::SonySLog3
            | InputSpace::ArriLogC3
            | InputSpace::ArriLogC4
            | InputSpace::Rec709Gamma24 => INPUT_D65,
        },
        xyz_to_linear_srgb: inverse(SRGB_TO_XYZ),
        d65_white_xyz: INPUT_D65,
    }
}

fn finite_channel(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

#[expect(
    clippy::excessive_precision,
    reason = "Retain native f32 decoder constants, reciprocal multiplication and threshold branches"
)]
pub fn decode_input(space: InputSpace, decode_cctf: bool, rgb: [f32; 3]) -> [f32; 3] {
    rgb.map(|channel| {
        let value = finite_channel(channel);
        if !decode_cctf {
            return value;
        }
        // Evaluate the extended curves at the actual binary32 sample in binary64.
        let code = f64::from(value);
        match space {
            InputSpace::DaVinciWideGamut | InputSpace::Aces2065_1 => return value,
            InputSpace::DaVinciIntermediate => {
                return if code <= 0.02740668 {
                    code / 10.44426855
                } else {
                    (code / 0.07329248 - 7.0).exp2() - 0.0075
                } as f32;
            }
            InputSpace::AcesCct => {
                return if code <= 0.155251141552511 {
                    (code - 0.0729055341958355) / 10.5402377416545
                } else {
                    (code * 17.52 - 9.72).exp2()
                } as f32;
            }
            InputSpace::SonySLog3 => {
                return if code >= 171.2102946929 / 1023.0 {
                    10_f64.powf((code * 1023.0 - 420.0) / 261.5) * 0.19 - 0.01
                } else {
                    (code * 1023.0 - 95.0) * 0.01125 / (171.2102946929 - 95.0)
                } as f32;
            }
            // LogC3 SUP 3.x, EI 800, linear scene exposure factor.
            InputSpace::ArriLogC3 => {
                return if code > 5.367655 * 0.010591 + 0.092809 {
                    (10_f64.powf((code - 0.385537) / 0.247190) - 0.052272) / 5.555556
                } else {
                    (code - 0.092809) / 5.367655
                } as f32;
            }
            InputSpace::ArriLogC4 => {
                return if code >= 0.0 {
                    let exponent = 14.0 * ((code * 1023.0 - 95.0) / 928.0) + 6.0;
                    (exponent.exp2() - 64.0) * 117.45 / 262128.0
                } else {
                    code * 0.1135972086105891 - 0.01805699611991131
                } as f32;
            }
            InputSpace::Rec709Gamma24 => return code.abs().powf(2.4).copysign(code) as f32,
            InputSpace::Bt2020 | InputSpace::SrgbRec709 => {}
        }
        // Native max(0, value) selects positive zero on either zero tie.
        let x = if value <= 0.0 { 0.0 } else { value };
        if matches!(space, InputSpace::Bt2020) {
            const A: f32 = 1.09929681;
            const INV_A: f32 = 1.0 / A;
            if x < 0.0812428791 {
                x / 4.5
            } else {
                ((x + (A - 1.0)) * INV_A).powf(2.2222222222)
            }
        } else if x <= 0.04045 {
            x / 12.92
        } else {
            const INV_SCALE: f32 = 1.0 / 1.055;
            ((x + 0.055) * INV_SCALE).powf(2.4)
        }
    })
}

fn input_xyz(input: InputConversion, rgb: [f32; 3]) -> [f32; 3] {
    let xyz = multiply(
        input.rgb_to_xyz,
        decode_input(input.space, input.decode_cctf, rgb),
    );
    match input.xyz_adaptation {
        Some(matrix) => multiply(matrix, xyz),
        None => xyz,
    }
}

pub fn input_to_dwg(
    input: InputConversion,
    rgb: [f32; 3],
    clamp_nonnegative: bool,
) -> ConvertedRgb {
    let xyz = input_xyz(input, rgb);
    let mut converted = multiply(XYZ_TO_DWG, xyz);
    if clamp_nonnegative {
        for channel in &mut converted {
            *channel = if *channel > 0.0 { *channel } else { 0.0 };
        }
    }
    ConvertedRgb {
        rgb: converted.map(finite_channel),
        // Sanitation of this observation must not change the target's operand.
        xyz: xyz.map(|channel| {
            let value = finite_channel(channel);
            if clamp_nonnegative && value < 0.0 {
                0.0
            } else {
                value
            }
        }),
    }
}

pub fn input_to_linear_srgb(
    input: InputConversion,
    rgb: [f32; 3],
    xyz_to_linear_srgb: [f32; 9],
) -> ConvertedRgb {
    let xyz = input_xyz(input, rgb);
    ConvertedRgb {
        rgb: multiply(xyz_to_linear_srgb, xyz).map(finite_channel),
        xyz: xyz.map(finite_channel),
    }
}

pub fn linear_srgb_to_xyz(rgb: [f32; 3]) -> [f32; 3] {
    multiply(SRGB_TO_XYZ, rgb)
}

pub fn dwg_to_xyz(rgb: [f32; 3]) -> [f32; 3] {
    multiply(DWG_TO_XYZ, rgb)
}

pub fn linear_rgb_to_adapted_xyz(
    rgb: [f32; 3],
    rgb_to_xyz: [f32; 9],
    xyz_adapt: [f32; 9],
) -> [f32; 3] {
    multiply(xyz_adapt, multiply(rgb_to_xyz, rgb))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_matches_the_initialized_native_capture() {
        assert_eq!(
            CAT16_INVERSE.map(f32::to_bits),
            [
                0x3fee583e, 0xbf8170ca, 0x3e18c46a, 0x3ec669e1, 0x3f1f172e, 0xbc13079e, 0xbc81c607,
                0xbd0bc47d, 0x3f86653c,
            ]
        );
    }

    #[test]
    fn input_inverse_fallback_boundary() {
        let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let threshold = 1e-6_f32;
        let determinants = [
            ("zero", 0.0, true),
            ("positive-threshold", threshold, true),
            ("negative-threshold", -threshold, true),
            (
                "below-threshold",
                f32::from_bits(threshold.to_bits() - 1),
                true,
            ),
            ("nan", f32::NAN, true),
            ("positive-infinity", f32::INFINITY, true),
            (
                "above-threshold",
                f32::from_bits(threshold.to_bits() + 1),
                false,
            ),
        ];
        let cases_ids: Vec<_> = IntoIterator::into_iter(determinants.iter().map(|(id, _, _)| *id))
            .map(|id| AsRef::<str>::as_ref(&id).to_owned())
            .collect();
        assert!(!cases_ids.is_empty(), "input-matrix-inverse-fallback");
        let cases_count = cases_ids.len();
        let mut cases_remaining = cases_ids
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(
            cases_remaining.len(),
            cases_count,
            "input-matrix-inverse-fallback"
        );
        for (id, det, expected_identity) in determinants {
            let case = AsRef::<str>::as_ref(&(id)).to_owned();
            let mut m = identity;
            m[0] = det;
            if expected_identity {
                assert_eq!(inverse(m), identity);
            } else {
                assert_ne!(inverse(m), identity);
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
}
