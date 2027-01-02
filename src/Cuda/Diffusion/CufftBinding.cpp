#include "Cuda/Diffusion/CufftBinding.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "Cuda/JuicerCudaFailure.h"
#include "Logging.h"

namespace JuicerCuda {
    namespace {
        constexpr wchar_t kCufftName[] = L"cufft64_12.dll";

        // Under the registration mutex, install before the gOwner release
        // store and clear after shutdown with admitted readers excluded.
        // Direct plan fixtures hold this same view in their own isolated image.
        constinit const CufftApi* gCufftApi = nullptr;

        std::wstring module_path(HMODULE module, DWORD& error) {
            std::wstring path(MAX_PATH, L'\0');
            for (;;) {
                const DWORD size = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
                if (size == 0) {
                    error = GetLastError();
                    return {};
                }
                if (size < path.size()) {
                    path.resize(size);
                    return path;
                }
                if (path.size() >= 32768) {
                    error = ERROR_INSUFFICIENT_BUFFER;
                    return {};
                }
                path.resize(std::min(path.size() * 2, std::size_t{32768}));
            }
        }

        std::wstring open_path(const std::wstring& path) {
            if (path.size() < MAX_PATH || path.starts_with(LR"(\\?\)") || path.starts_with(LR"(\\.\)")) {
                return path;
            }
            if (path.starts_with(LR"(\\)")) {
                return LR"(\\?\UNC\)" + path.substr(2);
            }
            return LR"(\\?\)" + path;
        }

        std::wstring sibling_path(std::wstring imagePath) {
            const auto separator = imagePath.find_last_of(L'\\');
            if (separator == std::wstring::npos) {
                return {};
            }
            imagePath.replace(separator + 1, std::wstring::npos, kCufftName);
            return open_path(imagePath);
        }

        std::string utf8(const std::wstring& path) {
            const int size = WideCharToMultiByte(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), nullptr, 0, nullptr, nullptr);
            std::string result(static_cast<std::size_t>(size), '\0');
            if (size != 0 && !WideCharToMultiByte(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), result.data(), size, nullptr, nullptr)) {
                result.clear();
            }
            return result;
        }

        bool reject_binding(Failure& failure, std::string_view operation, DWORD error, const std::wstring& requested = {}, const std::wstring& mapped = {}, std::string_view symbol = {}) noexcept {
            constexpr FjStatus kStatus{FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
            set_failure(failure, kStatus, operation);
            try {
                std::string diagnostic(operation);
                if (!symbol.empty()) {
                    diagnostic += ' ';
                    diagnostic += symbol;
                }
                diagnostic += " for cufft64_12.dll";
                if (error != ERROR_SUCCESS) {
                    diagnostic += " (Win32 error " + std::to_string(error) + ')';
                }
                if (!requested.empty()) {
                    diagnostic += "; requested " + utf8(requested);
                }
                if (!mapped.empty()) {
                    diagnostic += "; mapped " + utf8(mapped);
                }
                failure.diagnostic = std::move(diagnostic);
            } catch (...) {
                // Preserve the selected acquisition failure if text cannot be built.
                JuicerLogging::discard_current_exception();
            }
#if JUICER_DIAGNOSTICS_COMPILED
            fj_cuda_trace_startup({failure.diagnostic.data(), failure.diagnostic.size()});
#endif
            return false;
        }

        const char* file_identity_error(const std::wstring& path, FILE_ID_INFO& identity, DWORD& error) {
            const auto absolute = open_path(path);
            const HANDLE file = CreateFileW(absolute.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
            if (file == INVALID_HANDLE_VALUE) {
                error = GetLastError();
                return "CreateFileW";
            }
            const bool found = GetFileInformationByHandleEx(file, FileIdInfo, &identity, sizeof(identity)) != 0;
            if (!found) {
                error = GetLastError();
            }
            CloseHandle(file);
            return found ? nullptr : "GetFileInformationByHandleEx";
        }
    } // namespace

    CufftBinding::~CufftBinding() noexcept {
        if (_module) {
            FreeLibrary(static_cast<HMODULE>(_module));
        }
    }

    bool CufftBinding::bind(Failure& failure) {
        HMODULE image = nullptr;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                reinterpret_cast<LPCWSTR>(&cufft_api),
                                &image)) {
            const DWORD error = GetLastError();
            return reject_binding(failure, "GetModuleHandleExW", error);
        }
        DWORD error = ERROR_SUCCESS;
        auto imagePath = module_path(image, error);
        if (imagePath.empty()) {
            return reject_binding(failure, "GetModuleFileNameW (owner)", error);
        }
        const auto requested = sibling_path(std::move(imagePath));
        if (requested.empty()) {
            return reject_binding(failure, "GetModuleFileNameW (no parent directory)", ERROR_SUCCESS);
        }
        const HMODULE module = LoadLibraryExW(requested.c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!module) {
            error = GetLastError();
            return reject_binding(failure, "LoadLibraryExW", error, requested);
        }
        _module = module;
        const auto mapped = module_path(module, error);
        if (mapped.empty()) {
            return reject_binding(failure, "GetModuleFileNameW (mapped)", error, requested);
        }
        FILE_ID_INFO expected{};
        FILE_ID_INFO actual{};
#if defined(JUICER_FAILURE_TEST_SEAMS)
        if (JuicerTest::failure_point(JuicerTest::FailurePoint::CufftIdentityLookup)) {
            return reject_binding(failure, "GetFileInformationByHandleEx (requested identity)", ERROR_ACCESS_DENIED, requested, mapped);
        }
#endif
        if (const auto* operation = file_identity_error(requested, expected, error)) {
            return reject_binding(failure, operation, error, requested, mapped);
        }
        if (const auto* operation = file_identity_error(mapped, actual, error)) {
            return reject_binding(failure, operation, error, requested, mapped);
        }
#if defined(JUICER_FAILURE_TEST_SEAMS)
        if (JuicerTest::failure_point(JuicerTest::FailurePoint::CufftIdentityCompare)) {
            actual.FileId.Identifier[0] ^= 1;
        }
#endif
        if (expected.VolumeSerialNumber != actual.VolumeSerialNumber ||
            std::memcmp(&expected.FileId, &actual.FileId, sizeof(expected.FileId)) != 0) {
            return reject_binding(failure, "File identity mismatch", ERROR_SUCCESS, requested, mapped);
        }
        const auto resolve = [&]<typename Function>(Function& address, const char* name) {
            const FARPROC entry = GetProcAddress(module, name);
            if (!entry) {
                const DWORD code = GetLastError();
                return reject_binding(failure, "GetProcAddress", code, requested, mapped, name);
            }
            address = std::bit_cast<Function>(entry);
            return true;
        };
        const bool bound = resolve(_api.create, "cufftCreate") &&
                           resolve(_api.setAutoAllocation, "cufftSetAutoAllocation") &&
                           resolve(_api.makePlanMany, "cufftMakePlanMany") &&
                           resolve(_api.setWorkArea, "cufftSetWorkArea") &&
                           resolve(_api.setStream, "cufftSetStream") &&
                           resolve(_api.execR2c, "cufftExecR2C") &&
                           resolve(_api.execC2r, "cufftExecC2R") &&
                           resolve(_api.destroy, "cufftDestroy");
#if JUICER_DIAGNOSTICS_COMPILED
        if (bound) {
            try {
                if (JuicerLogging::enabled(2)) {
                    const std::string message = "cuFFT bound; requested " + utf8(requested) + "; mapped " + utf8(mapped);
                    fj_cuda_trace_startup({message.data(), message.size()});
                }
            } catch (...) {
                JuicerLogging::discard_current_exception();
            }
        }
#endif
        return bound;
    }

    void publish_cufft_api(const CufftApi* api) noexcept {
        assert((gCufftApi == nullptr) != (api == nullptr));
        gCufftApi = api;
    }

    const CufftApi& cufft_api() noexcept {
        return *gCufftApi;
    }

#if defined(JUICER_FAILURE_TEST_SEAMS)
    std::wstring cufft_sibling_path_for_test(const std::wstring& imagePath) {
        return sibling_path(imagePath);
    }
#endif
} // namespace JuicerCuda
