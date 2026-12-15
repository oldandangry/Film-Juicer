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
        Count
    };

    struct Params {
        ColorSpace colorSpace = ColorSpace::sRGB;
        bool applyCctfEncoding = true;
        bool inputIsOutputSpace = false;
    };

} // namespace OutputEncoding
