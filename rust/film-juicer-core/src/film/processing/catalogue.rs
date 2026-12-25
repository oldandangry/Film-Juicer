//! Exact stock keys and their compiled film responses.

use super::{
    fujifilm_c200, fujifilm_pro_400h, fujifilm_provia_100f, fujifilm_velvia_100, fujifilm_xtra_400,
    kodak_ektachrome_100, kodak_ektar_100, kodak_gold_200, kodak_portra_160, kodak_portra_400,
    kodak_portra_800, kodak_ultramax_400, kodak_verita_200d, kodak_vision3_200t,
    kodak_vision3_250d, kodak_vision3_500t, kodak_vision3_50d,
};

pub(super) struct Endpoint {
    pub(super) cmy: &'static [[f64; 3]; 256],
    // Contiguous common wavelengths beginning at 405 nm. The film owns the other slots.
    pub(super) minimum: &'static [f64],
}

pub(super) enum Response {
    Still {
        shorter: &'static [[f64; 3]; 256],
        longer: &'static [[f64; 3]; 256],
    },
    Motion {
        shorter: Endpoint,
        longer: Endpoint,
        upper: Endpoint,
    },
    Slide {
        d55_offset: [f64; 3],
        extra_push_ev: f64,
        anchors: &'static [[[f32; 3]; 256]; 4],
    },
}

pub(super) fn response(stock: &str) -> Option<Response> {
    match stock {
        "fujifilm_c200" => Some(Response::Still {
            shorter: &fujifilm_c200::PULL_CMY,
            longer: &fujifilm_c200::PUSH_CMY,
        }),
        "fujifilm_pro_400h" => Some(Response::Still {
            shorter: &fujifilm_pro_400h::PULL_CMY,
            longer: &fujifilm_pro_400h::PUSH_CMY,
        }),
        "fujifilm_provia_100f" => Some(Response::Slide {
            anchors: &fujifilm_provia_100f::ANCHORS,
            d55_offset: fujifilm_provia_100f::D55_OFFSET,
            extra_push_ev: fujifilm_provia_100f::EXTRA_PUSH_EV,
        }),
        "fujifilm_velvia_100" => Some(Response::Slide {
            anchors: &fujifilm_velvia_100::ANCHORS,
            d55_offset: fujifilm_velvia_100::D55_OFFSET,
            extra_push_ev: fujifilm_velvia_100::EXTRA_PUSH_EV,
        }),
        "fujifilm_xtra_400" => Some(Response::Still {
            shorter: &fujifilm_xtra_400::PULL_CMY,
            longer: &fujifilm_xtra_400::PUSH_CMY,
        }),
        "kodak_ektachrome_100" => Some(Response::Slide {
            anchors: &kodak_ektachrome_100::ANCHORS,
            d55_offset: kodak_ektachrome_100::D55_OFFSET,
            extra_push_ev: kodak_ektachrome_100::EXTRA_PUSH_EV,
        }),
        "kodak_ektar_100" => Some(Response::Still {
            shorter: &kodak_ektar_100::PULL_CMY,
            longer: &kodak_ektar_100::PUSH_CMY,
        }),
        "kodak_gold_200" => Some(Response::Still {
            shorter: &kodak_gold_200::PULL_CMY,
            longer: &kodak_gold_200::PUSH_CMY,
        }),
        "kodak_portra_160" => Some(Response::Still {
            shorter: &kodak_portra_160::PULL_CMY,
            longer: &kodak_portra_160::PUSH_CMY,
        }),
        "kodak_portra_400" => Some(Response::Still {
            shorter: &kodak_portra_400::PULL_CMY,
            longer: &kodak_portra_400::PUSH_CMY,
        }),
        "kodak_portra_800" => Some(Response::Still {
            shorter: &kodak_portra_800::PULL_CMY,
            longer: &kodak_portra_800::PUSH_CMY,
        }),
        "kodak_ultramax_400" => Some(Response::Still {
            shorter: &kodak_ultramax_400::PULL_CMY,
            longer: &kodak_ultramax_400::PUSH_CMY,
        }),
        "kodak_verita_200d" => Some(Response::Motion {
            shorter: Endpoint {
                cmy: &kodak_verita_200d::PULL_CMY,
                minimum: &kodak_verita_200d::PULL_MINIMUM,
            },
            longer: Endpoint {
                cmy: &kodak_verita_200d::PUSH_CMY,
                minimum: &kodak_verita_200d::PUSH_MINIMUM,
            },
            upper: Endpoint {
                cmy: &kodak_verita_200d::PUSH_2_CMY,
                minimum: &kodak_verita_200d::PUSH_2_MINIMUM,
            },
        }),
        "kodak_vision3_200t" => Some(Response::Motion {
            shorter: Endpoint {
                cmy: &kodak_vision3_200t::PULL_CMY,
                minimum: &kodak_vision3_200t::PULL_MINIMUM,
            },
            longer: Endpoint {
                cmy: &kodak_vision3_200t::PUSH_CMY,
                minimum: &kodak_vision3_200t::PUSH_MINIMUM,
            },
            upper: Endpoint {
                cmy: &kodak_vision3_200t::PUSH_2_CMY,
                minimum: &kodak_vision3_200t::PUSH_2_MINIMUM,
            },
        }),
        "kodak_vision3_250d" => Some(Response::Motion {
            shorter: Endpoint {
                cmy: &kodak_vision3_250d::PULL_CMY,
                minimum: &kodak_vision3_250d::PULL_MINIMUM,
            },
            longer: Endpoint {
                cmy: &kodak_vision3_250d::PUSH_CMY,
                minimum: &kodak_vision3_250d::PUSH_MINIMUM,
            },
            upper: Endpoint {
                cmy: &kodak_vision3_250d::PUSH_2_CMY,
                minimum: &kodak_vision3_250d::PUSH_2_MINIMUM,
            },
        }),
        "kodak_vision3_500t" => Some(Response::Motion {
            shorter: Endpoint {
                cmy: &kodak_vision3_500t::PULL_CMY,
                minimum: &kodak_vision3_500t::PULL_MINIMUM,
            },
            longer: Endpoint {
                cmy: &kodak_vision3_500t::PUSH_CMY,
                minimum: &kodak_vision3_500t::PUSH_MINIMUM,
            },
            upper: Endpoint {
                cmy: &kodak_vision3_500t::PUSH_2_CMY,
                minimum: &kodak_vision3_500t::PUSH_2_MINIMUM,
            },
        }),
        "kodak_vision3_50d" => Some(Response::Motion {
            shorter: Endpoint {
                cmy: &kodak_vision3_50d::PULL_CMY,
                minimum: &kodak_vision3_50d::PULL_MINIMUM,
            },
            longer: Endpoint {
                cmy: &kodak_vision3_50d::PUSH_CMY,
                minimum: &kodak_vision3_50d::PUSH_MINIMUM,
            },
            upper: Endpoint {
                cmy: &kodak_vision3_50d::PUSH_2_CMY,
                minimum: &kodak_vision3_50d::PUSH_2_MINIMUM,
            },
        }),
        _ => None,
    }
}
