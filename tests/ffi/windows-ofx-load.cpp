#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <climits>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "context_host.h"
#include "module_host.h"
#include "ofxImageEffectExt.h"

namespace {
    namespace fs = std::filesystem;

    constexpr wchar_t kCufftName[] = L"cufft64_12.dll";

    void require(bool condition, std::string_view detail) {
        if (!condition) {
            throw std::runtime_error(std::string(detail));
        }
    }

    bool has(std::string_view text, std::string_view needle) {
        return text.find(needle) != std::string_view::npos;
    }

    void restrict_path() {
        std::array<wchar_t, MAX_PATH> system{};
        const auto size = GetSystemDirectoryW(system.data(), static_cast<UINT>(system.size()));
        require(size && size < system.size(), "read System32 path");
        require(SetEnvironmentVariableW(L"PATH", system.data()) != 0, "restrict child PATH");
        require(SetEnvironmentVariableW(L"CUDA_VISIBLE_DEVICES", L"-1") != 0, "hide CUDA devices");
    }

    fs::path extended(const fs::path& path) {
        const auto native = path.wstring();
        if (native.starts_with(LR"(\\?\)")) {
            return path;
        }
        if (native.starts_with(LR"(\\)")) {
            return LR"(\\?\UNC\)" + native.substr(2);
        }
        return LR"(\\?\)" + native;
    }

    fs::path mapped_path(HMODULE module) {
        std::array<wchar_t, 32768> path{};
        const auto size = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
        require(size && size < path.size(), "read mapped image path");
        return fs::path(std::wstring_view(path.data(), size));
    }

    HMODULE mapped(const fs::path& path) {
        std::vector<HMODULE> modules(128);
        DWORD bytes = 0;
        for (;;) {
            require(K32EnumProcessModules(GetCurrentProcess(), modules.data(), static_cast<DWORD>(modules.size() * sizeof(HMODULE)), &bytes) != 0,
                    "enumerate mapped modules");
            if (bytes <= modules.size() * sizeof(HMODULE)) {
                break;
            }
            modules.resize(bytes / sizeof(HMODULE));
        }
        modules.resize(bytes / sizeof(HMODULE));
        for (auto* const module : modules) {
            const auto candidate = mapped_path(module);
            if (candidate.filename() == path.filename() && fs::equivalent(extended(candidate), extended(path))) {
                return module;
            }
        }
        return nullptr;
    }

    void require_mapped(const fs::path& path, const fs::path& alias = {}) {
        auto* const image = mapped(path);
        require(image != nullptr, "expected scratch image identity is not mapped");
        const auto actual = mapped_path(image);
        require(actual.is_absolute() && (extended(actual) == extended(path) || (!alias.empty() && extended(actual) == extended(alias))),
                "mapped image path differs from the requested scratch path");
    }

    class Image final {
    public:
        explicit Image(const fs::path& path) : _handle(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) {
            if (!_handle) {
                const DWORD error = GetLastError();
                throw std::runtime_error("LoadLibraryExW failed: " + std::to_string(error));
            }
        }
        ~Image() {
            if (_handle) {
                FreeLibrary(_handle);
            }
        }
        Image(const Image&) = delete;
        Image& operator=(const Image&) = delete;

        template <class Function>
        Function symbol(const char* name) const {
            const FARPROC entry = GetProcAddress(_handle, name);
            require(entry != nullptr, name);
            return std::bit_cast<Function>(entry);
        }

        void close() {
            require(FreeLibrary(_handle) != 0, "close mapped image");
            _handle = nullptr;
        }

    private:
        HMODULE _handle;
    };

    OfxPlugin& discover(const Image& image, std::wstring_view order) {
        const auto count = image.symbol<int (*)()>("OfxGetNumberOfPlugins");
        const auto at = image.symbol<OfxPlugin* (*)(int)>("OfxGetPlugin");
        OfxPlugin* plugin = nullptr;
        if (order == L"Concurrent") {
            constexpr int kThreads = 8;
            std::barrier start(kThreads);
            std::array<OfxPlugin*, kThreads> descriptors{};
            std::atomic<bool> valid{true};
            std::vector<std::jthread> threads;
            threads.reserve(descriptors.size());
            for (std::size_t index = 0; index < descriptors.size(); ++index) {
                threads.emplace_back([&, index] {
                    start.arrive_and_wait();
                    descriptors[index] = at(0);
                    if (count() != 1 || at(-1) || at(1)) {
                        valid.store(false);
                    }
                });
            }
            threads.clear();
            plugin = descriptors[0];
            require(valid && std::ranges::all_of(descriptors, [plugin](const auto* other) {
                        return other == plugin;
                    }),
                    "concurrent discovery must return one descriptor");
        } else if (order == L"IndexFirst") {
            plugin = at(0);
            require(count() == 1, "index-first count");
        } else {
            require(count() == 1, "count-first count");
            plugin = at(0);
        }
        require(plugin && plugin == at(0) && !at(-1) && !at(1) && !at(INT_MIN) && !at(INT_MAX) &&
                    plugin->setHost && plugin->mainEntry && plugin->apiVersion == 1 &&
                    plugin->pluginVersionMajor == 1 && plugin->pluginVersionMinor == 0 &&
                    std::strcmp(plugin->pluginApi, kOfxImageEffectPluginApi) == 0 &&
                    std::strcmp(plugin->pluginIdentifier, "com.juicer.Juicer") == 0,
                "stable OFX descriptor");
        return *plugin;
    }

    OfxStatus action(const OfxPlugin& plugin, const char* name, const void* effect = nullptr, OfxPropertySetHandle in = nullptr) {
        return plugin.mainEntry(name, effect, in, nullptr);
    }

    void load(const OfxPlugin& plugin, ofx_test::ContextHost& host, const fs::path& dll, const fs::path& alias = {}) {
        host.startup.clear();
        require(action(plugin, kOfxActionLoad) == kOfxStatOK, "OFX Load");
        require(host.startup.size() == 4 && host.startup.front().property == kOfxPropertySuite &&
                    host.startup.back().property == kOfxMessageSuite && !host.callbackError,
                "Load fetches the four required V1 suites");
        require_mapped(dll, alias);
    }

    void descriptions(const OfxPlugin& plugin, ofx_test::ContextHost& host, std::wstring_view test) {
        if (test == L"Property") {
            const std::string required = std::string("string/") + kOfxImageEffectPropCudaStreamSupported;
            for (const int code : {kOfxStatErrValue, kOfxStatErrUnknown, kOfxStatErrUnsupported}) {
                host.statuses[required] = code;
                const auto expected = code == kOfxStatErrValue ? kOfxStatFailed : kOfxStatErrMissingHostFeature;
                require(action(plugin, kOfxActionDescribe, host.effect_handle()) == expected, "required CUDA stream property status translation");
            }
            host.statuses.erase(required);
            host.statuses[std::string("string/") + kOfxPropShortLabel] = kOfxStatErrValue;
        }
        require(action(plugin, kOfxActionDescribe, host.effect_handle()) == kOfxStatOK, "OFX Describe");
        const auto status = action(plugin, kOfxImageEffectActionDescribeInContext, host.effect_handle(), host.context_handle());
        require(status == (test == L"Catalog" ? kOfxStatErrFatal : kOfxStatOK), "OFX Filter DescribeInContext");
        require(!host.definitions.empty() && !host.callbackError, "description reaches host callbacks");
    }

    void copy_private(const fs::path& source, const fs::path& target) {
        require(fs::copy_file(source, target) && !fs::equivalent(source, target), "expected a private scratch image");
    }

    [[nodiscard]] bool link_cufft(const fs::path& source, const fs::path& target) {
        // Legacy Windows deletion can require clearing the shared read-only attribute.
        const DWORD attributes = GetFileAttributesW(source.c_str());
        if (attributes == INVALID_FILE_ATTRIBUTES) {
            const DWORD error = GetLastError();
            throw std::system_error(static_cast<int>(error), std::system_category(), "read staged cuFFT attributes");
        }
        if ((attributes & FILE_ATTRIBUTE_READONLY) != 0) {
            copy_private(source, target);
            std::fprintf(stderr, "Read-only cuFFT, copied %ju bytes into scratch\n", fs::file_size(target));
            return false;
        }
        std::error_code error;
        fs::create_hard_link(source, target, error);
        if (!error) {
            require(fs::equivalent(source, target), "scratch cuFFT link must name the staged DLL");
            return true;
        }
        if (error.category() != std::system_category() ||
            (error.value() != ERROR_NOT_SAME_DEVICE && error.value() != ERROR_NOT_SUPPORTED && error.value() != ERROR_INVALID_FUNCTION)) {
            throw fs::filesystem_error("link staged cuFFT sibling", source, target, error);
        }
        copy_private(source, target);
        std::fprintf(stderr, "cuFFT hard link unavailable (Win32 %d), copied %ju bytes into scratch\n", error.value(), fs::file_size(target));
        return false;
    }

    void stage_resources(const fs::path& source, const fs::path& target) {
        fs::create_directories(target);
        std::size_t copied = 0;
        for (const auto& entry : fs::recursive_directory_iterator(source)) {
            const auto destination = target / entry.path().lexically_relative(source);
            if (entry.is_directory()) {
                fs::create_directory(destination);
            } else {
                std::error_code error;
                fs::create_hard_link(entry.path(), destination, error);
                if (error) {
                    fs::copy_file(entry.path(), destination);
                    ++copied;
                }
            }
        }
        if (copied != 0) {
            std::fprintf(stderr, "Copied %zu Resources files into scratch\n", copied);
        }
    }

    void rejected_load(const OfxPlugin& plugin, ofx_test::Host& host, std::wstring_view test) {
        if (test == L"Suite") {
            host.missingSuite = kOfxMessageSuite;
            plugin.setHost(host.binding());
            require(action(plugin, kOfxActionLoad) == kOfxStatErrMissingHostFeature, "missing Message V1");
            host.missingSuite.clear();
            host.message.message = nullptr;
            require(action(plugin, kOfxActionLoad) == kOfxStatErrMissingHostFeature, "missing Message V1 function");
            return;
        }
        plugin.setHost(host.binding());
        require(host.calls.empty(), "setHost fetches no suites");
        require(action(plugin, kOfxActionLoad) == kOfxStatFailed, "binding failure OFX status");
        const auto& trace = ofx_test::messages;
        require(trace.calls.size() == 1 && !trace.callbackError, "one Load message");
        const auto& message = trace.calls.front();
        const auto* const operation = test == L"Missing" ? "LoadLibraryExW" : "GetProcAddress cufftCreate";
        require(!message.handle && message.type == kOfxMessageLog && message.id == "FilmJuicerLoad" &&
                    message.format == "%s" && message.terminated && has(message.text, operation) &&
                    has(message.text, "cufft64_12.dll") && has(message.text, "%"),
                message.text);
        require(MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, message.text.data(), static_cast<int>(message.text.size()), nullptr, 0) > 0,
                "cuFFT diagnostic is not valid UTF-8");
    }

    void check_trace(const fs::path& log, std::wstring_view test, bool enabled) {
        std::ifstream input(log, std::ios::binary);
        const std::string contents{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
        if (!enabled) {
            require(!has(contents, "OFX_STARTUP"), "unexpected OFX startup trace");
            return;
        }
        require(has(contents, "OfxGetPlugin descriptor") && has(contents, "pid=") && has(contents, "module="),
                "missing immediate discovery trace");
        if (test == L"Suite") {
            require(has(contents, "fetchSuite OfxMessageSuite V1") && has(contents, "missing V1 function message.message"),
                    "missing suite and function traces");
        } else if (test == L"Property") {
            require(has(contents, kOfxImageEffectPropCudaStreamSupported) && has(contents, "raw_status="),
                    "missing required property raw status");
        } else if (test == L"Catalog") {
            require(has(contents, "Filter catalog:") && has(contents, "DescribeInContext status=2"),
                    "missing catalog failure trace");
        } else if (test == L"Missing") {
            require(has(contents, "LoadLibraryExW") && has(contents, "Load status=1"), "missing cuFFT failure trace");
        } else if (test == L"Unicode") {
            require(has(contents, "\xE6\xBC\xA2") && has(contents, "requested ") && has(contents, "mapped "),
                    "missing Unicode path trace");
        }
        std::fwrite(contents.data(), 1, contents.size(), stderr);
    }

    struct Paths {
        fs::path staged;
        fs::path root;
    };

    void exercise(std::wstring_view test, const Paths& paths, bool tracing, bool longOfx = false) {
        const auto& [staged, root] = paths;
        const bool scan = test == L"CountFirst" || test == L"IndexFirst" || test == L"Concurrent";
        fs::path contents = root / L"Contents";
        if (test == L"Unicode") {
            // Test the sibling-only boundary and then both paths over MAX_PATH.
            // Use explicit extended paths so the host manifest and policy are immaterial.
            const auto baseSize = (contents / "Win64/juicer.ofx").wstring().size();
            require(baseSize < 256, "scratch root too long for sibling-only boundary");
            if (longOfx) {
                const std::wstring component(170, L'\u6f22');
                contents = root / component / component / L"Contents";
            } else {
                contents = root / (std::wstring(L"\u6f22") + std::wstring(255 - baseSize, L'x')) / L"Contents";
            }
        }
        const auto bin = contents / L"Win64";
        const auto modulePath = bin / L"juicer.ofx";
        const auto dll = bin / kCufftName;
        fs::create_directories(extended(bin));
        copy_private(staged, extended(modulePath));
        if (!scan && test != L"Catalog") {
            stage_resources(staged.parent_path().parent_path() / "Resources", extended(contents / "Resources"));
        }
        const auto stagedCufft = staged.parent_path() / kCufftName;
        std::vector<fs::path> links;
        const auto share = [&](const fs::path& target) {
            if (link_cufft(stagedCufft, target)) {
                links.push_back(target);
            }
        };
        if (test == L"Export") {
            copy_private(staged, extended(dll));
        } else if (!scan && test != L"Missing") {
            share(extended(dll));
        }
        const auto preloadPath = root / "preload" / kCufftName;
        std::unique_ptr<Image> preload;
        if (test == L"Preload" || test == L"Missing") {
            fs::create_directory(preloadPath.parent_path());
            if (test == L"Preload") {
                // The namesake and the sibling must be different files.
                copy_private(stagedCufft, preloadPath);
                require(!fs::equivalent(dll, preloadPath), "preloaded namesake must not be the sibling");
            } else {
                share(preloadPath);
            }
            preload = std::make_unique<Image>(preloadPath);
            require_mapped(preloadPath);
        }
        require(test == L"Missing" || scan || !mapped(dll), "sibling mapped before discovery");
        auto* const initialDriver = GetModuleHandleW(L"nvcuda.dll");
        auto first = std::make_unique<ofx_test::ContextHost>();
        ofx_test::ContextHost second;
        ofx_test::Host failureHost;
        Image image(test == L"Unicode" ? extended(modulePath) : modulePath);
        require_mapped(modulePath);
        const auto& plugin = discover(image, test);
        if (scan) {
            plugin.setHost(first->binding());
            require(first->startup.empty() && first->calls.empty(), "abandoned setHost made no host calls");
        } else if (test == L"Missing" || test == L"Export" || test == L"Suite") {
            rejected_load(plugin, failureHost, test);
        } else {
            plugin.setHost(first->binding());
            require(first->startup.empty(), "setHost deferred suite fetch");
            load(plugin, *first, dll);
            descriptions(plugin, *first, test);
            require(action(plugin, kOfxActionUnload) == kOfxStatOK, "OFX Unload");
            if (test == L"Rebind") {
                require(!mapped(dll), "sibling retained before same-host reload");
                load(plugin, *first, dll);
                require(action(plugin, kOfxActionUnload) == kOfxStatOK, "same-host reload close");
                require(!mapped(dll), "sibling retained before host replacement");
                plugin.setHost(nullptr);
                require(action(plugin, kOfxActionLoad) == kOfxStatErrBadHandle, "invalid idle host clears binding");
                plugin.setHost(first->binding());
                first->startup.clear();
                plugin.setHost(second.binding());
                load(plugin, second, dll);
                require(first->startup.empty(), "idle replacement fetched only from B");
                require(action(plugin, kOfxActionUnload) == kOfxStatOK, "close replacement");
            }
        }
        require(GetModuleHandleW(L"nvcuda.dll") == initialDriver, "startup mapped the NVIDIA driver");
        require(test == L"Missing" || scan || !mapped(dll), "sibling retained after terminal action");
        if (preload) {
            require(mapped(preloadPath) != nullptr, "unrelated preload lost its reference");
            preload->close();
            require(!mapped(preloadPath), "unrelated preload count leaked");
        }
        if (test == L"Preload") {
            require(fs::remove(preloadPath), "remove closed test namesake");
            fs::create_hard_link(dll, preloadPath);
            if (std::ranges::find(links, extended(dll)) != links.end()) {
                links.push_back(preloadPath);
            }
            require(fs::equivalent(dll, preloadPath), "preloaded alias must name the same file");
            Image alias(preloadPath);
            require_mapped(preloadPath);
            load(plugin, *first, dll, preloadPath);
            require(action(plugin, kOfxActionUnload) == kOfxStatOK && mapped(preloadPath),
                    "hard-link alias did not survive the owner's release");
            alias.close();
            require(!mapped(dll), "hard-link alias reference leaked");
        }
        if (longOfx) {
            require(fs::remove(extended(dll)), "remove closed long-path sibling");
            links.clear();
            rejected_load(plugin, failureHost, L"Missing");
            require(ofx_test::messages.calls.front().text.size() >= 1021, "Unicode diagnostic did not reach its payload bound");
        }
        check_trace(root / L"startup.log", test, tracing);
        image.close();
        require(!mapped(modulePath), "OFX image did not unmap");
        if (test == L"Rebind") {
            first.reset();
            Image remapped(modulePath);
            require_mapped(modulePath);
            const auto& fresh = discover(remapped, L"IndexFirst");
            require(action(fresh, kOfxActionLoad) == kOfxStatErrBadHandle, "remap requires fresh setHost");
            fresh.setHost(second.binding());
            load(fresh, second, dll);
            require(action(fresh, kOfxActionUnload) == kOfxStatOK, "close remapped host");
            remapped.close();
            require(!mapped(modulePath) && !mapped(dll), "remapped image counts did not balance");
        }
        // Never let recursive cleanup change attributes through a shared name.
        for (const auto& path : links) {
            if (!DeleteFileW(path.c_str())) {
                const DWORD error = GetLastError();
                throw std::system_error(static_cast<int>(error), std::system_category(), "unlink scratch cuFFT");
            }
        }
    }

    int vendor(const wchar_t* path) {
        if (!std::filesystem::path(path).is_absolute()) {
            std::fwprintf(stderr, L"Vendor requires an absolute DLL path\n");
            return 2;
        }
        HMODULE module = LoadLibraryExW(path, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (module == nullptr) {
            const DWORD error = GetLastError();
            std::fwprintf(stderr, L"LoadLibraryExW failed (%lu) for %ls\n", error, path);
            return 1;
        }
        if (FreeLibrary(module) == 0) {
            const DWORD error = GetLastError();
            std::fwprintf(stderr, L"FreeLibrary failed (%lu) for %ls\n", error, path);
            return 1;
        }
        std::wprintf(L"Opened and released %ls\n", path);
        return 0;
    }

} // namespace

int wmain(int argc, wchar_t** argv) {
    try {
        restrict_path();
        if (argc == 3 && std::wstring_view(argv[1]) == L"Vendor") {
            return vendor(argv[2]);
        }
        if (argc == 4) {
            const std::wstring_view test(argv[1]);
            fs::path staged(argv[2]);
            require(staged.is_absolute(), "staged OFX path must be absolute");
            staged.make_preferred();
            auto root = fs::absolute(fs::path(argv[3]) / (L"ofx-load-%-" + std::to_wstring(GetCurrentProcessId()))).make_preferred();
            require(fs::create_directories(root), "create unique OFX load scratch");
            const auto log = root / L"startup.log";
            const bool disabled = GetEnvironmentVariableW(L"JUICER_TEST_NO_STARTUP_TRACE", nullptr, 0) != 0;
            const bool failedSink = GetEnvironmentVariableW(L"JUICER_TEST_FAILED_STARTUP_SINK", nullptr, 0) != 0;
            std::array<wchar_t, 2> level{};
            const auto used = GetEnvironmentVariableW(L"JUICER_DIAGNOSTICS", level.data(), static_cast<DWORD>(level.size()));
            if (disabled) {
                level = {L'0', L'\0'};
            } else if (used == 0) {
                level = {L'2', L'\0'};
            } else {
                require(used == 1 && level[0] >= L'0' && level[0] <= L'3', "test diagnostics level must be 0 through 3");
            }
            require(SetEnvironmentVariableW(L"JUICER_DIAGNOSTICS", level.data()) != 0, "set startup diagnostics level");
            require(SetEnvironmentVariableW(L"JUICER_DIAGNOSTICS_PATH", failedSink ? root.c_str() : log.c_str()) != 0, "set startup log path");
            const Paths paths{staged, root};
            const bool tracing = JUICER_EXPECT_STARTUP_TRACE && level[0] >= L'2' && !failedSink;
            exercise(test, paths, tracing);
            if (test == L"Unicode") {
                exercise(test, paths, tracing, true);
            }
            fs::remove_all(extended(root));
            require(!fs::exists(root), "scratch cleanup");
            std::wprintf(L"PASS %ls\n", argv[1]);
            return 0;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL Windows OFX load: %s\n", error.what());
        return 1;
    }
    std::fwprintf(stderr, L"Usage: JuicerWindowsOfxLoadTests Vendor <absolute-dll> | <case> <absolute-ofx> <scratch-root>\n");
    return 2;
}
