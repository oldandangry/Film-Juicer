//! Exact keys and their calibration grids. Slide offsets are log10 exposure.

pub(super) struct Endpoint {
    pub(super) cmy: &'static [[f64; 3]; 256],
    // Contiguous common wavelengths beginning at 405 nm. The film owns the other slots.
    pub(super) minimum: &'static [f64],
}

pub(super) enum Response {
    Portra,
    Still {
        axis: &'static [f32; 256],
        shorter: &'static [[f64; 3]; 256],
        longer: &'static [[f64; 3]; 256],
    },
    Motion {
        axis: &'static [f32; 256],
        shorter: Endpoint,
        longer: Endpoint,
        upper: Endpoint,
    },
    Slide {
        axis: &'static [f32; 256],
        d55_offset: [f64; 3],
        extra_push_ev: f64,
        anchors: &'static [[[f32; 3]; 256]; 4],
    },
}

pub(super) fn response(stock: &str) -> Option<Response> {
    use super::development_data as data;
    use super::catalogue_data as catalogue;
    use super::upper_and_reversal as extra;
    match stock {
        "kodak_portra_800" => Some(Response::Portra),
        "kodak_vision3_50d" => Some(Response::Motion {
            axis: &data::VISION_50D_AXIS,
            shorter: Endpoint {
                cmy: &data::VISION_50D_PULL,
                minimum: &data::VISION_50D_PULL_BASE,
            },
            upper: Endpoint {
                cmy: &extra::KODAK_VISION3_50D,
                minimum: &extra::KODAK_VISION3_50D_BASE,
            },
            longer: Endpoint {
                cmy: &data::VISION_50D_PUSH,
                minimum: &data::VISION_50D_PUSH_BASE,
            },
        }),
        "kodak_vision3_200t" => Some(Response::Motion {
            axis: &data::VISION_200T_AXIS,
            shorter: Endpoint {
                cmy: &data::VISION_200T_PULL,
                minimum: &data::VISION_200T_PULL_BASE,
            },
            upper: Endpoint {
                cmy: &extra::KODAK_VISION3_200T,
                minimum: &extra::KODAK_VISION3_200T_BASE,
            },
            longer: Endpoint {
                cmy: &data::VISION_200T_PUSH,
                minimum: &data::VISION_200T_PUSH_BASE,
            },
        }),
        "kodak_vision3_250d" => Some(Response::Motion {
            axis: &data::VISION_250D_AXIS,
            shorter: Endpoint {
                cmy: &data::VISION_250D_PULL,
                minimum: &data::VISION_250D_PULL_BASE,
            },
            upper: Endpoint {
                cmy: &extra::KODAK_VISION3_250D,
                minimum: &extra::KODAK_VISION3_250D_BASE,
            },
            longer: Endpoint {
                cmy: &data::VISION_250D_PUSH,
                minimum: &data::VISION_250D_PUSH_BASE,
            },
        }),
        "kodak_vision3_500t" => Some(Response::Motion {
            axis: &data::VISION_500T_AXIS,
            shorter: Endpoint {
                cmy: &data::VISION_500T_PULL,
                minimum: &data::VISION_500T_PULL_BASE,
            },
            upper: Endpoint {
                cmy: &extra::KODAK_VISION3_500T,
                minimum: &extra::KODAK_VISION3_500T_BASE,
            },
            longer: Endpoint {
                cmy: &data::VISION_500T_PUSH,
                minimum: &data::VISION_500T_PUSH_BASE,
            },
        }),
        "kodak_portra_160" => Some(Response::Still {
            axis: &catalogue::KODAK_PORTRA_160_AXIS,
            shorter: &catalogue::KODAK_PORTRA_160_PULL,
            longer: &catalogue::KODAK_PORTRA_160_PUSH,
        }),
        "kodak_portra_400" => Some(Response::Still {
            axis: &catalogue::KODAK_PORTRA_400_AXIS,
            shorter: &catalogue::KODAK_PORTRA_400_PULL,
            longer: &catalogue::KODAK_PORTRA_400_PUSH,
        }),
        "kodak_gold_200" => Some(Response::Still {
            axis: &catalogue::KODAK_GOLD_200_AXIS,
            shorter: &catalogue::KODAK_GOLD_200_PULL,
            longer: &catalogue::KODAK_GOLD_200_PUSH,
        }),
        "kodak_ultramax_400" => Some(Response::Still {
            axis: &catalogue::KODAK_ULTRAMAX_400_AXIS,
            shorter: &catalogue::KODAK_ULTRAMAX_400_PULL,
            longer: &catalogue::KODAK_ULTRAMAX_400_PUSH,
        }),
        "kodak_ektar_100" => Some(Response::Still {
            axis: &catalogue::KODAK_EKTAR_100_AXIS,
            shorter: &catalogue::KODAK_EKTAR_100_PULL,
            longer: &catalogue::KODAK_EKTAR_100_PUSH,
        }),
        "fujifilm_c200" => Some(Response::Still {
            axis: &catalogue::FUJIFILM_C200_AXIS,
            shorter: &catalogue::FUJIFILM_C200_PULL,
            longer: &catalogue::FUJIFILM_C200_PUSH,
        }),
        "fujifilm_pro_400h" => Some(Response::Still {
            axis: &catalogue::FUJIFILM_PRO_400H_AXIS,
            shorter: &catalogue::FUJIFILM_PRO_400H_PULL,
            longer: &catalogue::FUJIFILM_PRO_400H_PUSH,
        }),
        "fujifilm_xtra_400" => Some(Response::Still {
            axis: &catalogue::FUJIFILM_XTRA_400_AXIS,
            shorter: &catalogue::FUJIFILM_XTRA_400_PULL,
            longer: &catalogue::FUJIFILM_XTRA_400_PUSH,
        }),
        "kodak_verita_200d" => Some(Response::Motion {
            axis: &catalogue::KODAK_VERITA_200D_AXIS,
            shorter: Endpoint {
                cmy: &catalogue::KODAK_VERITA_200D_PULL,
                minimum: &catalogue::KODAK_VERITA_200D_PULL_BASE,
            },
            upper: Endpoint {
                cmy: &extra::KODAK_VERITA_200D,
                minimum: &extra::KODAK_VERITA_200D_BASE,
            },
            longer: Endpoint {
                cmy: &catalogue::KODAK_VERITA_200D_PUSH,
                minimum: &catalogue::KODAK_VERITA_200D_PUSH_BASE,
            },
        }),
        "fujifilm_provia_100f" => Some(Response::Slide {
            axis: &extra::FUJIFILM_PROVIA_100F_AXIS,
            anchors: &extra::FUJIFILM_PROVIA_100F,
            d55_offset: [0.01679275460187108, 0.0, -0.00592837163591716],
            extra_push_ev: 0.25,
        }),
        "fujifilm_velvia_100" => Some(Response::Slide {
            axis: &extra::FUJIFILM_VELVIA_100_AXIS,
            anchors: &extra::FUJIFILM_VELVIA_100,
            d55_offset: [0.016804938081192537, 0.0, -0.010344110377075506],
            extra_push_ev: 0.0,
        }),
        "kodak_ektachrome_100" => Some(Response::Slide {
            axis: &extra::KODAK_EKTACHROME_100_AXIS,
            anchors: &extra::KODAK_EKTACHROME_100,
            d55_offset: [0.014228360522098249, 0.0, -0.026861604056064192],
            extra_push_ev: 0.0,
        }),
        _ => None,
    }
}
