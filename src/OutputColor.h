#pragma once

#include <cstdint>

namespace OutputEncoding {

    enum class ColorSpace : std::uint8_t {
        sRGB = 0,
        DCI_P3,
        DisplayP3,
        AdobeRGB,
        ITU_R_BT2020,
        ProPhotoRGB,
        ACES2065_1,
        DaVinciWideGamutIntermediate,
        Rec709,
        AcesCct,
        Count
    };

    enum class Mode : std::uint8_t {
        ClippedLinear,
        Encoded,
        UnboundedLinear
    };

    struct Params {
        ColorSpace colorSpace = ColorSpace::sRGB;
        Mode mode = Mode::Encoded;
        bool inputIsOutputSpace = false;
    };

} // namespace OutputEncoding
