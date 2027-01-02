#pragma once

#include <cufft.h>

#if defined(_WIN32) && defined(JUICER_FAILURE_TEST_SEAMS)
#include <string>
#endif

namespace JuicerCuda {

    struct CufftApi {
        decltype(&cufftCreate) create;
        decltype(&cufftSetAutoAllocation) setAutoAllocation;
        decltype(&cufftMakePlanMany) makePlanMany;
        decltype(&cufftSetWorkArea) setWorkArea;
        decltype(&cufftSetStream) setStream;
        decltype(&cufftExecR2C) execR2c;
        decltype(&cufftExecC2R) execC2r;
        decltype(&cufftDestroy) destroy;
    };

#if defined(_WIN32)
    struct Failure;

    class CufftBinding final {
    public:
        CufftBinding() = default;
        ~CufftBinding() noexcept;
        CufftBinding(const CufftBinding&) = delete;
        CufftBinding& operator=(const CufftBinding&) = delete;
        CufftBinding(CufftBinding&&) = delete;
        CufftBinding& operator=(CufftBinding&&) = delete;

        // Bind once during unpublished owner construction.
        bool bind(Failure& failure);
        [[nodiscard]] const CufftApi& api() const noexcept {
            return _api;
        }

    private:
        void* _module = nullptr;
        CufftApi _api{};
    };

    void publish_cufft_api(const CufftApi* api) noexcept;
    const CufftApi& cufft_api() noexcept;
#if defined(JUICER_FAILURE_TEST_SEAMS)
    std::wstring cufft_sibling_path_for_test(const std::wstring& imagePath);
#endif
#else
    inline constexpr CufftApi kCufftApi{
        cufftCreate,
        cufftSetAutoAllocation,
        cufftMakePlanMany,
        cufftSetWorkArea,
        cufftSetStream,
        cufftExecR2C,
        cufftExecC2R,
        cufftDestroy,
    };

    constexpr const CufftApi& cufft_api() noexcept {
        return kCufftApi;
    }
#endif

} // namespace JuicerCuda
