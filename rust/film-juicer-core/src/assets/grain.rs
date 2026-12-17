//! Frozen Grain v2 banks and exact-footprint tables. Adapted from Fotufilm's
//! GrainV2Tiles.swift, revision 87a3f46af093a9e6bf76acf21aca83d3b9e2c600.
use super::{AssetError, Assets};
use crate::hash;
use crate::route::CapturePolarity;
use serde::Deserialize;
use std::borrow::Cow;
use std::collections::TryReserveError;
use std::io::{self, ErrorKind, Read};
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicU64, Ordering},
};
use std::{fmt, fs::File, path::Path};
use triomphe::Arc;

pub(crate) const MIN_RENDERED_FOOTPRINT: f32 = 0.25;
// The 8 mm, Size 4 µm proxy of an 8192-pixel Full raster uses this cell pitch.
// Internal samples use the subtexel convex-light certificate below.
pub(crate) const MIN_PROXY_SAMPLE_FOOTPRINT: f32 = 8_000.0 / (8_192.0 * 4.0);
pub(crate) const CALIBRATED_MAX_FOOTPRINT: f32 = 37.5;
pub(crate) const SINGLE_WRAP_MAX_FOOTPRINT: f32 = 255.0;
// 120 mm at Size 0.5 µm on a one-pixel rendered long edge.
pub(crate) const MAX_FOOTPRINT: f32 = 240_000.0;

// Exact bank-texel limits shared with the native Film sampler and raw admission.
const _: () = {
    assert!(MIN_RENDERED_FOOTPRINT.to_bits() == 0x3e80_0000);
    assert!(MIN_PROXY_SAMPLE_FOOTPRINT.to_bits() == 0x3e7a_0000);
    assert!(CALIBRATED_MAX_FOOTPRINT.to_bits() == 0x4216_0000);
    assert!(SINGLE_WRAP_MAX_FOOTPRINT.to_bits() == 0x437f_0000);
    assert!(MAX_FOOTPRINT.to_bits() == 0x486a_6000);
};

const RECORDS: usize = 3;
const LEVELS: usize = 17;
const _: () = assert!(RECORDS == 3 && LEVELS == 17);
const STRIDE: usize = 257;
const TILE: usize = STRIDE * STRIDE;
const RECORD_WORDS: usize = 3 + LEVELS;
const TABLE_VERSION: u64 = 1;
const MANIFEST_LIMIT: usize = 4096;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GrainV2Stock {
    Portra400,
    Gold200,
    Ektar100,
    C200,
    Pro400H,
    Xtra400,
    UltraMax400,
    Verita200D,
    Vision3_250D,
    Vision3_500T,
    Provia100F,
    Ektachrome100,
    Kodachrome64,
    Velvia100,
    Vision3_50D,
    Vision3_200T,
    Portra160,
    Portra800,
    Portra800Push1,
    Portra800Push2,
}

struct BankSource {
    directory: &'static str,
    records_sha256: &'static str,
    sums_sha256: &'static str,
    records_hash: u64,
    sums_hash: u64,
}

impl GrainV2Stock {
    pub(super) const ALL: [Self; 20] = [
        Self::Portra400,
        Self::Gold200,
        Self::Ektar100,
        Self::C200,
        Self::Pro400H,
        Self::Xtra400,
        Self::UltraMax400,
        Self::Verita200D,
        Self::Vision3_250D,
        Self::Vision3_500T,
        Self::Provia100F,
        Self::Ektachrome100,
        Self::Kodachrome64,
        Self::Velvia100,
        Self::Vision3_50D,
        Self::Vision3_200T,
        Self::Portra160,
        Self::Portra800,
        Self::Portra800Push1,
        Self::Portra800Push2,
    ];

    pub(crate) fn for_profile(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|stock| stock.key() == key)
    }

    pub(crate) const fn capture_polarity(self) -> CapturePolarity {
        match self {
            Self::Provia100F | Self::Ektachrome100 | Self::Kodachrome64 | Self::Velvia100 => {
                CapturePolarity::Positive
            }
            Self::Portra400
            | Self::Gold200
            | Self::Ektar100
            | Self::C200
            | Self::Pro400H
            | Self::Xtra400
            | Self::UltraMax400
            | Self::Verita200D
            | Self::Vision3_250D
            | Self::Vision3_500T
            | Self::Vision3_50D
            | Self::Vision3_200T
            | Self::Portra160
            | Self::Portra800
            | Self::Portra800Push1
            | Self::Portra800Push2 => CapturePolarity::Negative,
        }
    }

    pub(crate) const fn key(self) -> &'static str {
        match self {
            Self::Portra400 => "kodak_portra_400",
            Self::Gold200 => "kodak_gold_200",
            Self::Ektar100 => "kodak_ektar_100",
            Self::C200 => "fujifilm_c200",
            Self::Pro400H => "fujifilm_pro_400h",
            Self::Xtra400 => "fujifilm_xtra_400",
            Self::UltraMax400 => "kodak_ultramax_400",
            Self::Verita200D => "kodak_verita_200d",
            Self::Vision3_250D => "kodak_vision3_250d",
            Self::Vision3_500T => "kodak_vision3_500t",
            Self::Provia100F => "fujifilm_provia_100f",
            Self::Ektachrome100 => "kodak_ektachrome_100",
            Self::Kodachrome64 => "kodak_kodachrome_64",
            Self::Velvia100 => "fujifilm_velvia_100",
            Self::Vision3_50D => "kodak_vision3_50d",
            Self::Vision3_200T => "kodak_vision3_200t",
            Self::Portra160 => "kodak_portra_160",
            Self::Portra800 => "kodak_portra_800",
            Self::Portra800Push1 => "kodak_portra_800_push1",
            Self::Portra800Push2 => "kodak_portra_800_push2",
        }
    }

    const fn source(self) -> BankSource {
        match self {
            Self::Portra400 => BankSource {
                directory: "grain/portra-400",
                records_sha256: "4f93fddfa05eb61886caa794503f858a2fb67a6977a6c4a48e2f6fd3c50dc039",
                sums_sha256: "99dbdf4692eb4c448827908c8388b2e9a5cb49a78317997621f9809cad650c36",
                records_hash: 0x46dc_7e80_294b_b5ca,
                sums_hash: 0x3057_93aa_65cd_47ba,
            },
            Self::Gold200 => BankSource {
                directory: "grain/gold-200",
                records_sha256: "1fc0a39ab8d0e46f8350c2a2b66934cc922f42e348ac3a6e0d4814b1329fa54d",
                sums_sha256: "0dabacd1b8759604cfc4ad824c932c1650c1ec9dc75e8909781fcd43a13acf8f",
                records_hash: 0x4c00_32c5_1a59_7a3e,
                sums_hash: 0xf7e0_0ac3_3376_91c0,
            },
            Self::Ektar100 => BankSource {
                directory: "grain/ektar-100",
                records_sha256: "fdb0914d4b92447f9c62ad361f62b033b84e8a0e74443d0f81d4aa72c76a3fc6",
                sums_sha256: "6f926ab3c463e5241a56cd942e353913abdf506fe5a2cd87d77386f741ddb7d5",
                records_hash: 0xa065_781c_a0d6_d643,
                sums_hash: 0xc94e_84d0_9b53_80bd,
            },
            Self::C200 => BankSource {
                directory: "grain/c200",
                records_sha256: "f03476e8093bf59131fdf590f7130fb67f7ab4dff637d0280a2bd394a0f17a79",
                sums_sha256: "e62f467a88154203d4c41eb73e240629f7d305862428e180698ee84e5e8631d7",
                records_hash: 0x8d96_5056_aa88_68eb,
                sums_hash: 0x6495_4216_0ce9_47f4,
            },
            Self::Pro400H => BankSource {
                directory: "grain/pro-400h",
                records_sha256: "63ae42e094706d9ff1b88685d78b0a35771a5e0489fbbaaf3fb56042181f42d8",
                sums_sha256: "8f237c15118c792509a25bf775d49f478ca1e29cd892cd6c8ba3895f9ea4c922",
                records_hash: 0x2cc5_4977_676f_6627,
                sums_hash: 0x2aa3_b1ce_4469_b576,
            },
            Self::Xtra400 => BankSource {
                directory: "grain/xtra-400",
                records_sha256: "4847031af3e92b1d7a9720f86f38a9ee365a06d87bbaee03f2859b207da50bb5",
                sums_sha256: "e57e2a0a984d423b0c7f44016e6153403e87273be5061a40c4ae79ff747ded21",
                records_hash: 0x2fa5_379c_e5ed_65bc,
                sums_hash: 0x74e7_23f8_bd8a_bc3c,
            },
            Self::UltraMax400 => BankSource {
                directory: "grain/ultramax-400",
                records_sha256: "2f746374c06319bb4f338cafd22ca86c7aa63bf0c363270b9398759bc3778e7e",
                sums_sha256: "6ef81a00a67fc44187e0766924bced087056653b8ec03b5a7ec70acc32945b8e",
                records_hash: 0xb224_8362_f2b9_d58f,
                sums_hash: 0x0e26_72bb_fb09_a467,
            },
            Self::Verita200D => BankSource {
                directory: "grain/verita-200d",
                records_sha256: "968dc181d9e47acb27fd7f67347e0ce7a4b13c0e5d58a68ac8d9d2d8a9f5b2cb",
                sums_sha256: "7577f42f2e52627aaaab621ed243bdab288ab1de2259d94ae74e583d0e74578f",
                records_hash: 0xa3f6_c655_3962_dab0,
                sums_hash: 0xc4b0_e1a2_2460_b49d,
            },
            Self::Vision3_250D => BankSource {
                directory: "grain/vision3-250d",
                records_sha256: "a09c8a10c6b50b99b3d8d56dd47b90c1c5962751d01a334d95161b5305d3f896",
                sums_sha256: "32f2c50fa7f831c52a9057e8cbee43b21ff55622ac96ce26e6ceecd112af7c00",
                records_hash: 0x4fbd_0048_18f1_bdc8,
                sums_hash: 0x2228_9116_18d5_8dde,
            },
            Self::Vision3_500T => BankSource {
                directory: "grain/vision3-500t",
                records_sha256: "61fe7004eb69a3cd5ecf1b9a7d9b476b876f7a3796cfaf80e4535bf69b4bc03f",
                sums_sha256: "115dc537fe4f1106d13c64476c77a368a22a4b0b6f1e2679e3c696a17487ff7c",
                records_hash: 0x7b5c_7597_651a_bc85,
                sums_hash: 0xfdaf_31f9_a9b5_98d6,
            },
            Self::Vision3_50D => BankSource {
                directory: "grain/vision3-50d",
                records_sha256: "faeb1a984757b6eef494f6e666235e9efe9a3c92f922b73e52f3dd7f687c4c26",
                sums_sha256: "0557431ebc0b12a0c57f5714219eefbe334b12d83ce914a0d3342b9eff07defc",
                records_hash: 0x1b8c_fead_1088_032f,
                sums_hash: 0x58eb_363a_449f_7a27,
            },
            Self::Vision3_200T => BankSource {
                directory: "grain/vision3-200t",
                records_sha256: "47a235700d72a9a01747921b493b44723da69ca3ccf1ce505338c550fcd362ef",
                sums_sha256: "87ad70753692f99347c6e8948ac42fb10c3525cdfdadea25b0e82c12fa4119bb",
                records_hash: 0x360b_650b_4723_6f45,
                sums_hash: 0xce16_2ff3_dce1_3abe,
            },
            Self::Portra160 => BankSource {
                directory: "grain/portra-160",
                records_sha256: "8262aba8e27dae9172b5e2a4b4f5edae7bbbabe555d2567a4328135efb5a560f",
                sums_sha256: "1142235d8ffba54778e74014de57f4e4715541bcef6b11947c821c0721d07a2b",
                records_hash: 0xe4d2_1324_5286_a3a6,
                sums_hash: 0xf743_ee18_d6e0_3a9f,
            },
            Self::Portra800 => BankSource {
                directory: "grain/portra-800",
                records_sha256: "3c11278ee80a4650dc79bd7997606c2c8e3620b03ecffb08cc12ee40c43a98cb",
                sums_sha256: "c14563bbe4307a924d910c0daefdb7bc82f5e458367044cfb09d33275c9af1e1",
                records_hash: 0xa097_0518_ba13_69fd,
                sums_hash: 0xa7c0_1315_d178_1a23,
            },
            Self::Portra800Push1 => BankSource {
                directory: "grain/portra-800-push1",
                records_sha256: "520ada7bdd046436513edb56a97ab51e5b14f4e8e23bf903dc1d2b65532f9457",
                sums_sha256: "152c18cb56c4262f3037a022035d74e3995527e31572132e458372ba04158ce6",
                records_hash: 0xda31_c076_2356_d2df,
                sums_hash: 0x56cc_7cea_0dc8_8c5d,
            },
            Self::Portra800Push2 => BankSource {
                directory: "grain/portra-800-push2",
                records_sha256: "b983dfad27ba9e9bfa190810121d5a35b312fa3c6aa7e79cd541a47053308225",
                sums_sha256: "a8e818ec0a5dfad8c00923c7472b1d656d74d1a9b28387011fd6292d10cfccda",
                records_hash: 0x5580_add8_0c32_5dce,
                sums_hash: 0xbcee_7b82_d009_379c,
            },
            Self::Provia100F => BankSource {
                directory: "grain/provia-100f",
                records_sha256: "abae5a3c1057d587852d71de33754058db13d8f9e39ddcfc41f1ce89bb3dacee",
                sums_sha256: "032c576273317d0bb736b8ef65701ed815915460b16ce914e59d2b8ff63eab8d",
                records_hash: 0x4ded_64fe_3e62_3a5d,
                sums_hash: 0xa896_3497_1a72_7594,
            },
            Self::Ektachrome100 => BankSource {
                directory: "grain/ektachrome-100",
                records_sha256: "a6c2bbd179daba41816cf2da5e48269afa4aa83a852a6d734f1183a4c3e613fd",
                sums_sha256: "b9d30e503bbf74d229fd668c0b5ac117bb70deeb876617f1519c0c6a3d81c287",
                records_hash: 0xfa1c_b36a_a43a_5fe2,
                sums_hash: 0xa1ac_1ab3_d32b_d68d,
            },
            Self::Kodachrome64 => BankSource {
                directory: "grain/kodachrome-64",
                records_sha256: "7fddbc79965b88a7c79451e0d3ade16f01b846470f6ae613981ab6603affd8f1",
                sums_sha256: "9ea8da18f99696fefa7bb3371485a9296eac5fdbb98985a83cf010eeb57fdc92",
                records_hash: 0x6522_1d2e_e01b_9419,
                sums_hash: 0xead0_4bb7_bfbf_c9a5,
            },
            Self::Velvia100 => BankSource {
                directory: "grain/velvia-100",
                records_sha256: "c14fe625bc6d64865d0cf968cc6029bbd0e9f62c08c715cfe1be9a5868acfbe0",
                sums_sha256: "7cd3c88229f0ce8e26c356a94b8de88211a99491b666781c9a236f27616a0a17",
                records_hash: 0x39c3_49cc_09f7_99f2,
                sums_hash: 0x326e_7143_9543_7902,
            },
        }
    }
}

#[derive(Default)]
pub(super) struct Cache {
    bank: OnceLock<Result<Arc<GrainV2Bank>, GrainV2Error>>,
    table: Mutex<Option<Arc<GrainV2Table>>>,
    table_request: AtomicU64,
}

#[derive(Debug, Clone)]
pub enum GrainV2Error {
    Io(Arc<io::Error>),
    Manifest(Arc<serde_json::Error>),
    Allocation(TryReserveError),
    OwnerAllocation,
    Invalid(&'static str),
    CachePoisoned,
}
impl GrainV2Error {
    fn io(error: io::Error) -> Self {
        match Arc::try_new(error) {
            Ok(error) => Self::Io(error),
            Err(_) => Self::OwnerAllocation,
        }
    }

    fn manifest(error: serde_json::Error) -> Self {
        match Arc::try_new(error) {
            Ok(error) => Self::Manifest(error),
            Err(_) => Self::OwnerAllocation,
        }
    }
}
impl fmt::Display for GrainV2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "resource: {e}"),
            Self::Manifest(e) => write!(f, "manifest: {e}"),
            Self::Allocation(e) => write!(f, "allocation: {e}"),
            Self::OwnerAllocation => f.write_str("shared allocation failed"),
            Self::Invalid(reason) => write!(f, "invalid {reason}"),
            Self::CachePoisoned => f.write_str("table cache poisoned"),
        }
    }
}
impl std::error::Error for GrainV2Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error.as_ref()),
            Self::Manifest(error) => Some(error.as_ref()),
            Self::Allocation(error) => Some(error),
            Self::OwnerAllocation | Self::Invalid(_) | Self::CachePoisoned => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GrainV2Record {
    pub minimum_gross: f32,
    pub maximum_gross: f32,
    pub offset: f32,
    pub mean_light: [f32; LEVELS],
}
#[derive(Debug)]
pub struct GrainV2Bank {
    stock: GrainV2Stock,
    records: [GrainV2Record; RECORDS],
    sums: Vec<f32>,
    identity: u64,
}
impl GrainV2Bank {
    pub(crate) fn stock(&self) -> GrainV2Stock {
        self.stock
    }
    pub fn records(&self) -> &[GrainV2Record; RECORDS] {
        &self.records
    }
    pub fn sums(&self) -> &[f32] {
        &self.sums
    }
    pub fn identity(&self) -> u64 {
        self.identity
    }
}
#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
pub struct GrainV2Table {
    pub(crate) footprint: f32,
    pub(crate) mean_density: [[f32; LEVELS]; RECORDS],
    pub(crate) correlation: [[f32; LEVELS]; RECORDS],
    bank_identity: u64,
    version: u64,
}

impl GrainV2Table {
    pub fn footprint(&self) -> f32 {
        self.footprint
    }
    pub fn mean_density(&self) -> &[[f32; LEVELS]; RECORDS] {
        &self.mean_density
    }
    pub fn correlation(&self) -> &[[f32; LEVELS]; RECORDS] {
        &self.correlation
    }
}

#[derive(Deserialize)]
struct Manifest<'a> {
    version: u32,
    #[serde(borrow)]
    stock: Cow<'a, str>,
    #[serde(borrow)]
    records: Cow<'a, str>,
    #[serde(borrow)]
    sums: Cow<'a, str>,
    #[serde(borrow)]
    records_sha256: Cow<'a, str>,
    #[serde(borrow)]
    sums_sha256: Cow<'a, str>,
}
fn read_retrying_interrupt(reader: &mut impl Read, bytes: &mut [u8]) -> io::Result<usize> {
    loop {
        match reader.read(bytes) {
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            result => return result,
        }
    }
}

fn words(path: &Path, count: usize) -> Result<Vec<f32>, GrainV2Error> {
    let file = File::open(path).map_err(GrainV2Error::io)?;
    if file.metadata().map_err(GrainV2Error::io)?.len() != (count * size_of::<f32>()) as u64 {
        return Err(GrainV2Error::Invalid("word count"));
    }
    read_words(file, count)
}

fn read_words(mut reader: impl Read, count: usize) -> Result<Vec<f32>, GrainV2Error> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(GrainV2Error::Allocation)?;
    let mut bytes = [0; 8192];
    let mut remaining = count * size_of::<f32>();
    while remaining > 0 {
        let chunk = &mut bytes[..remaining.min(8192)];
        reader.read_exact(chunk).map_err(|error| {
            if error.kind() == ErrorKind::UnexpectedEof {
                GrainV2Error::Invalid("word count")
            } else {
                GrainV2Error::io(error)
            }
        })?;
        values.extend(
            chunk
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes),
        );
        remaining -= chunk.len();
    }
    if read_retrying_interrupt(&mut reader, &mut bytes[..1]).map_err(GrainV2Error::io)? != 0 {
        return Err(GrainV2Error::Invalid("word count"));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(GrainV2Error::Invalid("nonfinite word"));
    }
    Ok(values)
}
fn load_bank(root: &Path, stock: GrainV2Stock) -> Result<GrainV2Bank, GrainV2Error> {
    let source = stock.source();
    let dir = root.join(source.directory);
    let mut file = File::open(dir.join("manifest.json")).map_err(GrainV2Error::io)?;
    let mut bytes = [0; MANIFEST_LIMIT + 1];
    let mut len = 0;
    while len < bytes.len() {
        let read =
            read_retrying_interrupt(&mut file, &mut bytes[len..]).map_err(GrainV2Error::io)?;
        if read == 0 {
            break;
        }
        len += read;
    }
    if len > MANIFEST_LIMIT {
        return Err(GrainV2Error::Invalid("manifest size"));
    }
    let manifest: Manifest<'_> =
        serde_json::from_slice(&bytes[..len]).map_err(GrainV2Error::manifest)?;
    if manifest.version != 1
        || manifest.stock != stock.key()
        || manifest.records != "records.f32"
        || manifest.sums != "sums.f32"
        || manifest.records_sha256 != source.records_sha256
        || manifest.sums_sha256 != source.sums_sha256
    {
        return Err(GrainV2Error::Invalid("manifest association or version"));
    }
    let raw = words(&dir.join("records.f32"), RECORDS * RECORD_WORDS)?;
    let sums = words(&dir.join("sums.f32"), RECORDS * LEVELS * TILE)?;
    let rh = hash::resource_f32s(&raw);
    let sh = hash::resource_f32s(&sums);
    if rh != source.records_hash || sh != source.sums_hash {
        return Err(GrainV2Error::Invalid("bank identity"));
    }
    for tile in sums.as_chunks::<TILE>().0 {
        if tile[..STRIDE].iter().any(|&v| v != 0.0) || (0..STRIDE).any(|y| tile[y * STRIDE] != 0.0)
        {
            return Err(GrainV2Error::Invalid("SAT border"));
        }
    }
    let records = std::array::from_fn(|r| {
        let start = r * RECORD_WORDS;
        GrainV2Record {
            minimum_gross: raw[start],
            maximum_gross: raw[start + 1],
            offset: raw[start + 2],
            mean_light: std::array::from_fn(|k| raw[start + 3 + k]),
        }
    });
    if records
        .iter()
        .any(|r| r.maximum_gross - r.minimum_gross < 1e-6)
    {
        return Err(GrainV2Error::Invalid("density range"));
    }
    let identity = hash::u64s(&[rh, sh]);
    Ok(GrainV2Bank {
        stock,
        records,
        sums,
        identity,
    })
}
impl Assets {
    pub fn grain_v2_bank(&self, stock: GrainV2Stock) -> Result<Arc<GrainV2Bank>, AssetError> {
        self.grain_v2[stock as usize]
            .bank
            .get_or_init(|| {
                Arc::try_new(load_bank(&self.resource_dir, stock)?)
                    .map_err(|_| GrainV2Error::OwnerAllocation)
            })
            .clone()
            .map_err(|error| AssetError::GrainV2(stock, error))
    }
    pub fn grain_v2_table(
        &self,
        bank: &GrainV2Bank,
        footprint: f32,
    ) -> Result<Arc<GrainV2Table>, AssetError> {
        let owner = &self.grain_v2[bank.stock as usize];
        let fail = |error| AssetError::GrainV2(bank.stock, error);
        if !(MIN_PROXY_SAMPLE_FOOTPRINT..=MAX_FOOTPRINT).contains(&footprint) {
            return Err(fail(GrainV2Error::Invalid("unsupported footprint")));
        }
        let request = {
            let cache = owner
                .table
                .lock()
                .map_err(|_| fail(GrainV2Error::CachePoisoned))?;
            if let Some(t) = cache.as_ref().filter(|t| {
                t.bank_identity == bank.identity
                    && t.footprint.to_bits() == footprint.to_bits()
                    && t.version == TABLE_VERSION
            }) {
                return Ok(Arc::clone(t));
            }
            owner
                .table_request
                .fetch_add(1, Ordering::Relaxed)
                .wrapping_add(1)
        };
        let result = Arc::try_new(measure(bank, footprint).map_err(fail)?)
            .map_err(|_| fail(GrainV2Error::OwnerAllocation))?;
        let mut cache = owner
            .table
            .lock()
            .map_err(|_| fail(GrainV2Error::CachePoisoned))?;
        if let Some(t) = cache.as_ref().filter(|t| {
            t.bank_identity == bank.identity
                && t.footprint.to_bits() == footprint.to_bits()
                && t.version == TABLE_VERSION
        }) {
            return Ok(Arc::clone(t));
        }
        if owner.table_request.load(Ordering::Relaxed) == request {
            *cache = Some(Arc::clone(&result));
        }
        Ok(result)
    }
}
fn pcg(input: u32) -> u32 {
    let state = input.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}
fn sum_at(s: &[f32], x: f64, y: f64) -> f64 {
    let ix = (x as usize).min(255);
    let iy = (y as usize).min(255);
    let ax = x - ix as f64;
    let ay = y - iy as f64;
    let a = f64::from(s[iy * STRIDE + ix]);
    let b = f64::from(s[iy * STRIDE + ix + 1]);
    let c = f64::from(s[(iy + 1) * STRIDE + ix]);
    let d = f64::from(s[(iy + 1) * STRIDE + ix + 1]);
    a + (b - a) * ax + (c - a) * ay + (d - b - c + a) * ax * ay
}
fn wrapped(s: &[f32], x: f64, y: f64) -> f64 {
    let px = if x >= 256.0 { x - 256.0 } else { x };
    let py = if y >= 256.0 { y - 256.0 } else { y };
    let mut sum = sum_at(s, px, py);
    if x >= 256.0 {
        sum += sum_at(s, 256.0, py);
    }
    if y >= 256.0 {
        sum += sum_at(s, px, 256.0);
    }
    if x >= 256.0 && y >= 256.0 {
        sum += sum_at(s, 256.0, 256.0);
    }
    sum
}
fn box_sum(s: &[f32], x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
    wrapped(s, x1, y1) - wrapped(s, x0, y1) - wrapped(s, x1, y0) + wrapped(s, x0, y0)
}

fn periodic_prefix(s: &[f32], x: f64, y: f64) -> f64 {
    let nx = (x / 256.0).floor();
    let ny = (y / 256.0).floor();
    let tx = x - nx * 256.0;
    let ty = y - ny * 256.0;
    sum_at(s, tx, ty)
        + nx * sum_at(s, 256.0, ty)
        + ny * sum_at(s, tx, 256.0)
        + nx * ny * f64::from(s[TILE - 1])
}

fn measure(bank: &GrainV2Bank, footprint: f32) -> Result<GrainV2Table, GrainV2Error> {
    let pitch = f64::from(footprint);
    let mut table = GrainV2Table {
        footprint,
        mean_density: [[0.0; LEVELS]; RECORDS],
        correlation: [[1.0; LEVELS]; RECORDS],
        bank_identity: bank.identity,
        version: TABLE_VERSION,
    };
    const SAMPLES: usize = 128 * 128;
    let mut fields = Vec::new();
    fields
        .try_reserve_exact(LEVELS * SAMPLES)
        .map_err(GrainV2Error::Allocation)?;
    fields.resize(LEVELS * SAMPLES, 0.0_f64);
    // The exact multiple above leaves no partial level.
    let fields = fields.as_chunks_mut::<SAMPLES>().0;
    for r in 0..RECORDS {
        let positions = (0..128 * 128).map(|i| {
            let x = f64::from((i % 128 * 7919) % 4096) * pitch;
            let y = f64::from((i / 128 * 104729) % 4096) * pitch;
            (x, y)
        });
        for k in (0..LEVELS).step_by(2) {
            let next = (k + 1).min(LEVELS - 1);
            for (i, (x, y)) in positions.clone().enumerate() {
                let bx = ((x + pitch / 2.0) / 128.0).floor() as u32;
                let by = ((y + pitch / 2.0) / 128.0).floor() as u32;
                let h =
                    pcg(bx
                        ^ pcg(
                            by ^ pcg(0x5a3f_1e1d ^ (200_u32 + r as u32).wrapping_mul(0x9e37_79b9))
                        ));
                let left = f64::from(bx) * 128.0;
                let top = f64::from(by) * 128.0;
                // Each footprint uses the same calibration positions and
                // centre-selected placement. Average its complete square.
                let (u0, u1, v0, v1) = (x - left, (x + pitch) - left, y - top, (y + pitch) - top);
                let area = ((u1 - u0) * (v1 - v0)).max(1e-6);
                let (mut p0, mut p1, mut q0, mut q1) = (u0, u1, v0, v1);
                let turn = (h >> 16) & 7;
                if turn & 1 != 0 {
                    (p0, p1) = (128.0 - u1, 128.0 - u0);
                }
                if turn & 2 != 0 {
                    (q0, q1) = (128.0 - v1, 128.0 - v0);
                }
                if turn & 4 != 0 {
                    (p0, p1, q0, q1) = (q0, q1, p0, p1);
                }
                let mut sx = 64.0 + f64::from(h % 256);
                let mut sy = 64.0 + f64::from((h >> 8) % 256);
                if footprint > CALIBRATED_MAX_FOOTPRINT {
                    // Move the lower corner into the first period.
                    sx -= (p0 + sx).div_euclid(256.0) * 256.0;
                    sy -= (q0 + sy).div_euclid(256.0) * 256.0;
                }
                for level in [k, next] {
                    let start = (r * LEVELS + level) * TILE;
                    let sums = &bank.sums[start..start + TILE];
                    let mean = bank.records[r].mean_light[level];
                    let light = if footprint > SINGLE_WRAP_MAX_FOOTPRINT {
                        let (x0, y0) = (p0 + sx, q0 + sy);
                        let (x1, y1) = (x0 + pitch, y0 + pitch);
                        let sum = periodic_prefix(sums, x1, y1)
                            - periodic_prefix(sums, x0, y1)
                            - periodic_prefix(sums, x1, y0)
                            + periodic_prefix(sums, x0, y0);
                        (f64::from(mean) + sum / (pitch * pitch)) as f32
                    } else {
                        let sum = box_sum(sums, p0 + sx, p1 + sx, q0 + sy, q1 + sy);
                        mean + (sum / area) as f32
                    };
                    fields[level][i] = -f64::from(light).max(1e-9).log10();
                }
            }
        }
        let means: [f64; LEVELS] = std::array::from_fn(|level| {
            let v = &fields[level];
            if footprint > SINGLE_WRAP_MAX_FOOTPRINT {
                // Exact periods can give constant light. Center before
                // summation so a constant field has exactly zero variance.
                let first = v[0];
                first + v.iter().map(|sample| sample - first).sum::<f64>() / v.len() as f64
            } else {
                v.iter().sum::<f64>() / v.len() as f64
            }
        });
        for (target, mean) in table.mean_density[r].iter_mut().zip(&means) {
            *target = *mean as f32;
        }
        for k in 0..LEVELS - 1 {
            let (mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0);
            for (&a, &b) in fields[k].iter().zip(&fields[k + 1]) {
                let a = a - means[k];
                let b = b - means[k + 1];
                aa += a * a;
                bb += b * b;
                ab += a * b;
            }
            table.correlation[r][k] = if aa > 0.0 && bb > 0.0 {
                (ab / (aa * bb).sqrt()).clamp(-1.0, 1.0) as f32
            } else {
                1.0
            };
        }
        if table.mean_density[r]
            .iter()
            .chain(&table.correlation[r])
            .any(|v| !v.is_finite())
            || table.correlation[r].iter().any(|&v| v <= -0.9997)
        {
            return Err(GrainV2Error::Invalid("computed normalization"));
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;
    use std::path::PathBuf;

    #[test]
    fn portra_word_eof_probe_retries_interrupted() {
        struct EofProbe<'a> {
            bytes: &'a [u8],
            interruptions: usize,
            trailing_error: Option<ErrorKind>,
        }

        impl Read for EofProbe<'_> {
            fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
                if bytes.len() != 1 {
                    return self.bytes.read(bytes);
                }
                assert!(self.bytes.len() <= 1, "probe before expected words");
                if self.interruptions == 0 {
                    self.interruptions += 1;
                    return Err(ErrorKind::Interrupted.into());
                }
                if let Some(kind) = self.trailing_error {
                    return Err(kind.into());
                }
                self.bytes.read(bytes)
            }
        }

        let mut data = [0; 5];
        data[..4].copy_from_slice(&1.25_f32.to_le_bytes());
        let mut reader = EofProbe {
            bytes: &data[..4],
            interruptions: 0,
            trailing_error: None,
        };
        assert_eq!(read_words(&mut reader, 1).unwrap(), [1.25]);
        assert_eq!(reader.interruptions, 1);

        reader.bytes = &data;
        reader.interruptions = 0;
        assert!(matches!(
            read_words(&mut reader, 1),
            Err(GrainV2Error::Invalid("word count"))
        ));
        assert_eq!(reader.interruptions, 1);

        reader.bytes = &data[..4];
        reader.interruptions = 0;
        reader.trailing_error = Some(ErrorKind::PermissionDenied);
        let error = read_words(&mut reader, 1).unwrap_err();
        let cause = error.source().unwrap().downcast_ref::<io::Error>().unwrap();
        assert_eq!(cause.kind(), ErrorKind::PermissionDenied);
        assert_eq!(reader.interruptions, 1);
    }

    #[test]
    fn frozen_tables_and_cache() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources");
        let assets = Assets::new(root);
        let bank = assets
            .grain_v2_bank(GrainV2Stock::Portra400)
            .expect("packaged Portra bank");
        let fixtures: [(f32, &[u8]); 7] = [
            (
                0.25,
                include_bytes!("../../../../tests/grain/portra-table-fixtures/footprint-0.25.f32"),
            ),
            (
                1.0,
                include_bytes!("../../../../tests/grain/portra-table-fixtures/footprint-1.f32"),
            ),
            (
                9.375,
                include_bytes!("../../../../tests/grain/portra-table-fixtures/footprint-9.375.f32"),
            ),
            (
                12.5,
                include_bytes!("../../../../tests/grain/portra-table-fixtures/footprint-12.5.f32"),
            ),
            (
                18.75,
                include_bytes!("../../../../tests/grain/portra-table-fixtures/footprint-18.75.f32"),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/portra-table-fixtures/footprint-32.f32"),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/portra-table-fixtures/footprint-37.5.f32"),
            ),
        ];
        compare_tables(&assets, &bank, &fixtures);
        assert!(assets.grain_v2_table(&bank, f32::NAN).is_err());
        assert!(
            assets
                .grain_v2_table(&bank, MIN_PROXY_SAMPLE_FOOTPRINT.next_down())
                .is_err()
        );
        assert!(
            assets
                .grain_v2_table(&bank, MAX_FOOTPRINT.next_up())
                .is_err()
        );
    }

    #[test]
    fn gold_tables_and_stock_switch() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources");
        let assets = Assets::new(root);
        let portra = assets.grain_v2_bank(GrainV2Stock::Portra400).unwrap();
        let portra_table = assets.grain_v2_table(&portra, 9.375).unwrap();
        let gold = assets.grain_v2_bank(GrainV2Stock::Gold200).unwrap();
        let fixtures: [(f32, &[u8]); 4] = [
            (
                1.0,
                include_bytes!("../../../../tests/grain/gold-reference/footprint-1.f32"),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/gold-reference/footprint-32.f32"),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/gold-reference/footprint-37.5.f32"),
            ),
            (
                9.375,
                include_bytes!("../../../../tests/grain/gold-reference/footprint-9.375.f32"),
            ),
        ];
        compare_tables(&assets, &gold, &fixtures);
        let gold_table = assets.grain_v2_table(&gold, 9.375).unwrap();
        assert_ne!(portra.identity(), gold.identity());
        assert_ne!(portra_table.mean_density, gold_table.mean_density);
        assert_ne!(portra_table.correlation, gold_table.correlation);
        let restored = assets.grain_v2_bank(GrainV2Stock::Portra400).unwrap();
        assert!(Arc::ptr_eq(&portra, &restored));
        assert!(Arc::ptr_eq(
            &portra_table,
            &assets.grain_v2_table(&restored, 9.375).unwrap()
        ));
        assert!(Arc::ptr_eq(
            &gold_table,
            &assets.grain_v2_table(&gold, 9.375).unwrap()
        ));
    }

    #[test]
    fn ektar_tables_match_swift() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources");
        let assets = Assets::new(root);
        let bank = assets.grain_v2_bank(GrainV2Stock::Ektar100).unwrap();
        let fixtures = [
            (
                1.0,
                include_bytes!("../../../../tests/grain/ektar-reference/footprint-1.f32")
                    .as_slice(),
            ),
            (
                9.375,
                include_bytes!("../../../../tests/grain/ektar-reference/footprint-9.375.f32")
                    .as_slice(),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/ektar-reference/footprint-32.f32")
                    .as_slice(),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/ektar-reference/footprint-37.5.f32")
                    .as_slice(),
            ),
        ];
        compare_tables(&assets, &bank, &fixtures);
    }

    #[test]
    fn invalid_gold_bank_does_not_poison_portra() {
        check_bank_failure_isolated(GrainV2Stock::Gold200);
    }

    #[test]
    fn invalid_ektar_bank_does_not_poison_portra() {
        check_bank_failure_isolated(GrainV2Stock::Ektar100);
    }

    #[test]
    fn c200_tables_match_swift() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources");
        let assets = Assets::new(root);
        let bank = assets.grain_v2_bank(GrainV2Stock::C200).unwrap();
        let fixtures = [
            (
                1.0,
                include_bytes!("../../../../tests/grain/c200-reference/footprint-1.f32").as_slice(),
            ),
            (
                9.375,
                include_bytes!("../../../../tests/grain/c200-reference/footprint-9.375.f32")
                    .as_slice(),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/c200-reference/footprint-32.f32")
                    .as_slice(),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/c200-reference/footprint-37.5.f32")
                    .as_slice(),
            ),
        ];
        compare_tables(&assets, &bank, &fixtures);
    }

    #[test]
    fn invalid_c200_bank_does_not_poison_portra() {
        check_bank_failure_isolated(GrainV2Stock::C200);
    }

    #[test]
    fn pro_400h_tables_match_swift() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources");
        let assets = Assets::new(root);
        let bank = assets.grain_v2_bank(GrainV2Stock::Pro400H).unwrap();
        let fixtures = [
            (
                1.0,
                include_bytes!("../../../../tests/grain/pro-400h-reference/footprint-1.f32")
                    .as_slice(),
            ),
            (
                9.375,
                include_bytes!("../../../../tests/grain/pro-400h-reference/footprint-9.375.f32")
                    .as_slice(),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/pro-400h-reference/footprint-32.f32")
                    .as_slice(),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/pro-400h-reference/footprint-37.5.f32")
                    .as_slice(),
            ),
        ];
        compare_tables(&assets, &bank, &fixtures);
    }

    #[test]
    fn invalid_pro_400h_bank_does_not_poison_portra() {
        check_bank_failure_isolated(GrainV2Stock::Pro400H);
    }

    #[test]
    fn xtra_400_tables_match_swift() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources");
        let assets = Assets::new(root);
        let bank = assets.grain_v2_bank(GrainV2Stock::Xtra400).unwrap();
        assert_eq!(bank.identity(), 0xc6d2_1382_eedf_4456);
        let fixtures = [
            (
                1.0,
                include_bytes!("../../../../tests/grain/xtra-400-reference/footprint-1.f32")
                    .as_slice(),
            ),
            (
                9.375,
                include_bytes!("../../../../tests/grain/xtra-400-reference/footprint-9.375.f32")
                    .as_slice(),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/xtra-400-reference/footprint-32.f32")
                    .as_slice(),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/xtra-400-reference/footprint-37.5.f32")
                    .as_slice(),
            ),
        ];
        compare_tables(&assets, &bank, &fixtures);
    }

    #[test]
    fn ultramax_400_tables_match_swift() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources");
        let assets = Assets::new(root);
        let bank = assets.grain_v2_bank(GrainV2Stock::UltraMax400).unwrap();
        assert_eq!(bank.identity(), 0x78a9_2d34_406e_30b1);
        let fixtures = [
            (
                1.0,
                include_bytes!("../../../../tests/grain/ultramax-400-reference/footprint-1.f32")
                    .as_slice(),
            ),
            (
                9.375,
                include_bytes!(
                    "../../../../tests/grain/ultramax-400-reference/footprint-9.375.f32"
                )
                .as_slice(),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/ultramax-400-reference/footprint-32.f32")
                    .as_slice(),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/ultramax-400-reference/footprint-37.5.f32")
                    .as_slice(),
            ),
        ];
        compare_tables(&assets, &bank, &fixtures);
    }

    #[test]
    fn vision3_500t_tables_match_swift() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources");
        let assets = Assets::new(root);
        let bank = assets.grain_v2_bank(GrainV2Stock::Vision3_500T).unwrap();
        assert_eq!(bank.identity(), 0x9f6b_d222_baef_a2f6);
        let fixtures = [
            (
                1.0,
                include_bytes!("../../../../tests/grain/vision3-500t-reference/footprint-1.f32")
                    .as_slice(),
            ),
            (
                9.375,
                include_bytes!(
                    "../../../../tests/grain/vision3-500t-reference/footprint-9.375.f32"
                )
                .as_slice(),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/vision3-500t-reference/footprint-32.f32")
                    .as_slice(),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/vision3-500t-reference/footprint-37.5.f32")
                    .as_slice(),
            ),
        ];
        compare_tables(&assets, &bank, &fixtures);
    }

    #[test]
    fn vision3_250d_tables_match_swift() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources");
        let assets = Assets::new(root);
        let bank = assets.grain_v2_bank(GrainV2Stock::Vision3_250D).unwrap();
        assert_eq!(bank.identity(), 0xe802_cce2_332d_4fec);
        let fixtures = [
            (
                1.0,
                include_bytes!("../../../../tests/grain/vision3-250d-reference/footprint-1.f32")
                    .as_slice(),
            ),
            (
                9.375,
                include_bytes!(
                    "../../../../tests/grain/vision3-250d-reference/footprint-9.375.f32"
                )
                .as_slice(),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/vision3-250d-reference/footprint-32.f32")
                    .as_slice(),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/vision3-250d-reference/footprint-37.5.f32")
                    .as_slice(),
            ),
        ];
        compare_tables(&assets, &bank, &fixtures);
    }

    #[test]
    fn verita_200d_tables_match_swift() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources");
        let assets = Assets::new(root);
        let bank = assets.grain_v2_bank(GrainV2Stock::Verita200D).unwrap();
        assert_eq!(bank.identity(), 0xd4e6_acc2_d751_5f56);
        let fixtures = [
            (
                1.0,
                include_bytes!("../../../../tests/grain/verita-200d-reference/footprint-1.f32")
                    .as_slice(),
            ),
            (
                9.375,
                include_bytes!("../../../../tests/grain/verita-200d-reference/footprint-9.375.f32")
                    .as_slice(),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/verita-200d-reference/footprint-32.f32")
                    .as_slice(),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/verita-200d-reference/footprint-37.5.f32")
                    .as_slice(),
            ),
        ];
        compare_tables(&assets, &bank, &fixtures);
    }

    #[test]
    fn provia_100f_tables_match_swift() {
        let assets = Assets::new(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let bank = assets.grain_v2_bank(GrainV2Stock::Provia100F).unwrap();
        assert_eq!(bank.identity(), 0x7038_7de1_3d70_ab30);
        let fixtures = [
            (
                1.0,
                include_bytes!("../../../../tests/grain/provia-100f-reference/footprint-1.f32")
                    .as_slice(),
            ),
            (
                9.375,
                include_bytes!("../../../../tests/grain/provia-100f-reference/footprint-9.375.f32")
                    .as_slice(),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/provia-100f-reference/footprint-32.f32")
                    .as_slice(),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/provia-100f-reference/footprint-37.5.f32")
                    .as_slice(),
            ),
        ];
        compare_tables(&assets, &bank, &fixtures);
    }

    #[test]
    fn vision3_50d_tables_match_swift() {
        let assets = Assets::new(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let bank = assets.grain_v2_bank(GrainV2Stock::Vision3_50D).unwrap();
        assert_eq!(bank.identity(), 0x33a6_b5a4_55b4_1520);
        let fixtures = [
            (
                1.0,
                include_bytes!("../../../../tests/grain/vision3-50d-reference/footprint-1.f32")
                    .as_slice(),
            ),
            (
                9.375,
                include_bytes!("../../../../tests/grain/vision3-50d-reference/footprint-9.375.f32")
                    .as_slice(),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/vision3-50d-reference/footprint-32.f32")
                    .as_slice(),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/vision3-50d-reference/footprint-37.5.f32")
                    .as_slice(),
            ),
        ];
        compare_tables(&assets, &bank, &fixtures);
    }

    #[test]
    fn vision3_200t_tables_match_swift() {
        let assets = Assets::new(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let bank = assets.grain_v2_bank(GrainV2Stock::Vision3_200T).unwrap();
        assert_eq!(bank.identity(), 0x9771_8342_d114_51b1);
        let fixtures = [
            (
                1.0,
                include_bytes!("../../../../tests/grain/vision3-200t-reference/footprint-1.f32")
                    .as_slice(),
            ),
            (
                9.375,
                include_bytes!(
                    "../../../../tests/grain/vision3-200t-reference/footprint-9.375.f32"
                )
                .as_slice(),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/vision3-200t-reference/footprint-32.f32")
                    .as_slice(),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/vision3-200t-reference/footprint-37.5.f32")
                    .as_slice(),
            ),
        ];
        compare_tables(&assets, &bank, &fixtures);
    }

    #[test]
    fn portra_160_tables_match_swift() {
        let assets = Assets::new(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let bank = assets.grain_v2_bank(GrainV2Stock::Portra160).unwrap();
        assert_eq!(bank.identity(), 0xafe3_25df_a498_e45a);
        let fixtures = [
            (
                1.0,
                include_bytes!("../../../../tests/grain/portra-160-reference/footprint-1.f32")
                    .as_slice(),
            ),
            (
                9.375,
                include_bytes!("../../../../tests/grain/portra-160-reference/footprint-9.375.f32")
                    .as_slice(),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/portra-160-reference/footprint-32.f32")
                    .as_slice(),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/portra-160-reference/footprint-37.5.f32")
                    .as_slice(),
            ),
        ];
        compare_tables(&assets, &bank, &fixtures);
    }

    fn check_bank_failure_isolated(stock: GrainV2Stock) {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        struct Scratch(PathBuf);
        impl Drop for Scratch {
            fn drop(&mut self) {
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "scratch cleanup must not replace the bank failure under test"
                )]
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let id = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("juicer-grain-bank-{}-{id}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let scratch = Scratch(root);
        let resources = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources");
        let portra = scratch.0.join("grain/portra-400");
        fs::create_dir_all(&portra).unwrap();
        for name in ["manifest.json", "records.f32", "sums.f32"] {
            fs::copy(
                resources.join("grain/portra-400").join(name),
                portra.join(name),
            )
            .unwrap();
        }
        let bank_directory = stock.source().directory;
        let rejected = scratch.0.join(bank_directory);
        let reject = |assets: &Assets| {
            let Err(AssetError::GrainV2(failed_stock, error)) = assets.grain_v2_bank(stock) else {
                panic!("{stock:?} asset failure lost its stock or kind");
            };
            assert_eq!(failed_stock, stock);
            error
        };
        let check_portra = |assets: &Assets| {
            let bank = assets.grain_v2_bank(GrainV2Stock::Portra400).unwrap();
            assets.grain_v2_table(&bank, 9.375).unwrap();
        };
        let check = || {
            let assets = Assets::new(scratch.0.clone());
            let error = reject(&assets);
            check_portra(&assets);
            error
        };
        assert!(matches!(check(), GrainV2Error::Io(error) if error.kind() == ErrorKind::NotFound));
        fs::create_dir(&rejected).unwrap();
        fs::copy(portra.join("manifest.json"), rejected.join("manifest.json")).unwrap();
        assert!(matches!(
            check(),
            GrainV2Error::Invalid("manifest association or version")
        ));
        fs::copy(
            resources.join(bank_directory).join("manifest.json"),
            rejected.join("manifest.json"),
        )
        .unwrap();
        if stock == GrainV2Stock::Ektar100 {
            let sums = rejected.join("sums.f32");
            fs::copy(
                resources.join(bank_directory).join("records.f32"),
                rejected.join("records.f32"),
            )
            .unwrap();
            let assets = Assets::new(scratch.0.clone());
            let (GrainV2Error::Io(first), GrainV2Error::Io(second)) =
                (reject(&assets), reject(&assets))
            else {
                panic!("missing Ektar sums must produce two I/O errors");
            };
            assert_eq!(first.kind(), ErrorKind::NotFound);
            assert_eq!(second.kind(), ErrorKind::NotFound);
            assert!(Arc::ptr_eq(&first, &second));
            check_portra(&assets);

            drop(File::create_new(&sums).unwrap());
            assert!(matches!(check(), GrainV2Error::Invalid("word count")));
            fs::remove_file(sums).unwrap();
        }
        fs::copy(portra.join("records.f32"), rejected.join("records.f32")).unwrap();
        fs::copy(
            resources.join(bank_directory).join("sums.f32"),
            rejected.join("sums.f32"),
        )
        .unwrap();
        assert!(matches!(check(), GrainV2Error::Invalid("bank identity")));
    }

    #[test]
    fn portra_800_tables_match_swift() {
        let assets = Assets::new(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Resources"));
        let bank = assets.grain_v2_bank(GrainV2Stock::Portra800).unwrap();
        assert_eq!(bank.identity(), 0x3351_2fff_46f5_7ee9);
        let fixtures = [
            (
                1.0,
                include_bytes!("../../../../tests/grain/portra-800-reference/footprint-1.f32")
                    .as_slice(),
            ),
            (
                2.0,
                include_bytes!("../../../../tests/grain/portra-800-reference/footprint-2.f32")
                    .as_slice(),
            ),
            (
                9.375,
                include_bytes!("../../../../tests/grain/portra-800-reference/footprint-9.375.f32")
                    .as_slice(),
            ),
            (
                32.0,
                include_bytes!("../../../../tests/grain/portra-800-reference/footprint-32.f32")
                    .as_slice(),
            ),
            (
                37.5,
                include_bytes!("../../../../tests/grain/portra-800-reference/footprint-37.5.f32")
                    .as_slice(),
            ),
        ];
        compare_tables(&assets, &bank, &fixtures);
    }

    #[test]
    fn portra_800_push_tables_match_swift() {
        let package = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let assets = Assets::new(package.join("Resources"));
        for (stock, reference, identity) in [
            (
                GrainV2Stock::Portra800Push1,
                "portra-800-push1-reference",
                0xdf29_6943_f392_e650,
            ),
            (
                GrainV2Stock::Portra800Push2,
                "portra-800-push2-reference",
                0x3179_94d2_3d1e_98bf,
            ),
        ] {
            let bank = assets.grain_v2_bank(stock).unwrap();
            assert_eq!(bank.identity(), identity);
            let directory = package.join("tests/grain").join(reference);
            for footprint in [1.0, 2.0, 9.375, 32.0, 37.5] {
                let expected =
                    std::fs::read(directory.join(format!("footprint-{footprint}.f32"))).unwrap();
                compare_tables(&assets, &bank, &[(footprint, &expected)]);
            }
        }
    }

    #[test]
    fn ektachrome_100_tables_match_swift() {
        let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let assets = Assets::new(package.join("Resources"));
        let bank = assets.grain_v2_bank(GrainV2Stock::Ektachrome100).unwrap();
        assert_eq!(bank.identity(), 0x9047_22ec_b62b_6bc6);
        let directory = package.join("tests/grain/ektachrome-100-reference");
        for footprint in [1.0, 2.0, 9.375, 32.0, 37.5] {
            let expected =
                std::fs::read(directory.join(format!("footprint-{footprint}.f32"))).unwrap();
            compare_tables(&assets, &bank, &[(footprint, &expected)]);
        }
    }

    #[test]
    fn kodachrome_64_tables_match_swift() {
        let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let assets = Assets::new(package.join("Resources"));
        let bank = assets.grain_v2_bank(GrainV2Stock::Kodachrome64).unwrap();
        assert_eq!(bank.identity(), 0xa1a6_4048_7aed_b7f3);
        let directory = package.join("tests/grain/kodachrome-64-reference");
        for footprint in [1.0, 2.0, 9.375, 32.0, 37.5] {
            let expected =
                std::fs::read(directory.join(format!("footprint-{footprint}.f32"))).unwrap();
            compare_tables(&assets, &bank, &[(footprint, &expected)]);
        }
    }

    #[test]
    fn velvia_100_tables_match_swift() {
        let package = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let assets = Assets::new(package.join("Resources"));
        let bank = assets.grain_v2_bank(GrainV2Stock::Velvia100).unwrap();
        assert_eq!(bank.identity(), 0x2d81_c217_68ed_2336);
        let directory = package.join("tests/grain/velvia-100-reference");
        for footprint in [1.0, 2.0, 9.375, 32.0, 37.5] {
            let expected =
                std::fs::read(directory.join(format!("footprint-{footprint}.f32"))).unwrap();
            compare_tables(&assets, &bank, &[(footprint, &expected)]);
        }
    }

    #[test]
    fn bundled_capture_catalog_matches_grain_banks() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Resources");
        let assets = Assets::new(root);
        let catalog = assets.catalog().unwrap();
        assert_eq!(catalog.films().len(), GrainV2Stock::ALL.len());
        for entry in catalog.films() {
            let key = entry.key();
            let stock = GrainV2Stock::for_profile(key)
                .unwrap_or_else(|| panic!("missing Grain v2 bank for {key}"));
            assert_eq!(stock.key(), key);
            assert_eq!(
                stock.capture_polarity() == CapturePolarity::Positive,
                entry.polarity() == crate::profile::Polarity::Positive,
                "{key}"
            );
            assert!(assets.grain_v2_bank(stock).is_ok(), "{key}");
        }
        assert!(GrainV2Stock::for_profile("unknown_capture_profile").is_none());
    }

    fn compare_tables(assets: &Assets, bank: &GrainV2Bank, fixtures: &[(f32, &[u8])]) {
        for &(footprint, bytes) in fixtures {
            let table = assets.grain_v2_table(bank, footprint).expect("footprint");
            let expected: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            for r in 0..RECORDS {
                for k in 0..LEVELS {
                    assert!(
                        (table.mean_density[r][k] - expected[r * 2 * LEVELS + k]).abs() <= 2e-6,
                        "mean {footprint} {r} {k}"
                    );
                    assert!(
                        (table.correlation[r][k] - expected[r * 2 * LEVELS + LEVELS + k]).abs()
                            <= 2e-6,
                        "correlation {footprint} {r} {k}: {} != {}",
                        table.correlation[r][k],
                        expected[r * 2 * LEVELS + LEVELS + k]
                    );
                }
            }
            assert!(Arc::ptr_eq(
                &table,
                &assets.grain_v2_table(bank, footprint).unwrap()
            ));
        }
    }
}
