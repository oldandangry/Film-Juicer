#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <latch>
#include <map>
#include <ranges>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#endif

#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxImageEffectExt.h"
#include "ofxParam.h"
#include "ofxParamExt.h"
#include "instance_host.h"
#include "juicer_cuda_api.h"
#include "production_images.h"


namespace {
    using Json = nlohmann::json;
    using ofx_test::InstanceHost;
    using ofx_test::InstanceValue;
    constexpr std::array<std::string_view, 4> kPreflashParameters{
        "PrintPreflash", ofx_test::kPreflashOffsets[0], ofx_test::kPreflashOffsets[1], ofx_test::kPreflashOffsets[2]};
    constexpr std::array kPreflashOff{0.0};
    constexpr std::array kPreflashAt20{0.05, -3.0, 5.0, 0.0};
    constexpr std::array kPreflashAt30{0.05, -3.0, 5.0, 10.0};
    constexpr int kPitchPadding = 5;
    constexpr float kDestinationCanary = -8.0f;
    using ofx_test::alpha_preserved;
    using ofx_test::author_parameters;
    using ofx_test::canaries_preserved;
    using ofx_test::Case;
    using ofx_test::configure;
    using ofx_test::initial_source;
    constexpr std::array kOrdinaryCases{
        Case{"negative-direct", "negative-direct", "NegativeDirectScan", 0, 3},
        Case{"negative-print", "negative-print", "NegativePrintScan", 1, 4},
        Case{"positive-direct", "positive-direct", "PositiveDirectScan", 0, 3},
        Case{"positive-print", "positive-print", "PositivePrintScan", 0, 4}};
    constexpr std::array<std::string_view, 8> kCaseIds{
        "negative-direct/cold", "negative-direct/warm", "negative-print/cold", "negative-print/warm", "positive-direct/cold", "positive-direct/warm", "positive-print/cold", "positive-print/warm"};

    template <typename Edit, typename Render>
    std::vector<std::uint32_t> render_thumbnail_reference(InstanceHost& host, OfxImageEffectHandle effect, const Edit& edit, const Render& render) {
        using Values = std::vector<InstanceValue>;
        const std::array bypassed{
            std::pair{"CouplersDiffusionSizeUm", Values{0.0}},
            std::pair{"GrainActive", Values{0}},
            std::pair{"HalationActive", Values{0}},
            std::pair{"HalationHighlightBoostEv", Values{0.0}},
            std::pair{"CameraDiffusionEnabled", Values{0}},
            std::pair{"PrintDiffusionEnabled", Values{0}},
            std::pair{"ScannerLensBlurSigmaPx", Values{0.0}},
            std::pair{"ScannerUnsharpMask", Values{0.0, 0.0}},
            std::pair{"GlareActive", Values{0}},
        };
        std::array<Values, bypassed.size()> authored;
        for (std::size_t i = 0; i < bypassed.size(); ++i) {
            const auto& [name, disabled] = bypassed[i];
            authored[i] = host.value(effect, name);
            if (authored[i] != disabled) {
                edit(name, disabled);
            }
        }
        auto words = render();
        for (std::size_t i = 0; i < bypassed.size(); ++i) {
            const auto& [name, disabled] = bypassed[i];
            if (authored[i] != disabled) {
                edit(name, std::move(authored[i]));
            }
        }
        return words;
    }

    enum class GrainScenario : std::uint8_t {
        FullRaster,
        Hd,
        SmallFormatHighGain,
        UnitFootprintHighGain,
        EightMmProxy,
        ProxySequence,
        Portrait,
        SmallerFormats,
        LargerFormats,
        Thumbnails,
        ClippedQuarter,
        TimeEndpoint,
    };

    struct GrainCase {
        constexpr GrainCase(const Case& renderCase, GrainScenario scenario)
            : render(renderCase), scenario(scenario) {}

        Case render;
        GrainScenario scenario;
    };

    constexpr std::array kGrainV2Cases{
        GrainCase{{"negative-direct-quarter-size-half", "negative-direct", "NegativeDirectScan", 0, 4, 1208, 504}, GrainScenario::ProxySequence},
        GrainCase{{"negative-print-proxy-sequence", "negative-print", "NegativePrintScan", 0, 4, 1208, 504}, GrainScenario::ProxySequence},
        GrainCase{{"negative-direct-hd", "negative-direct", "NegativeDirectScan", 0, 4, 1920, 1080}, GrainScenario::Hd},
        GrainCase{{"negative-print-hd", "negative-print", "NegativePrintScan", 0, 4, 1920, 1080}, GrainScenario::Hd},
        GrainCase{{"negative-direct-uhd", "negative-direct", "NegativeDirectScan", 0, 4, 3840, 2160}, GrainScenario::FullRaster},
        GrainCase{{"negative-print-uhd", "negative-print", "NegativePrintScan", 0, 4, 3840, 2160}, GrainScenario::FullRaster},
        GrainCase{{"negative-direct-4832", "negative-direct", "NegativeDirectScan", 0, 4, 4832, 2016}, GrainScenario::FullRaster},
        GrainCase{{"negative-print-4832", "negative-print", "NegativePrintScan", 0, 4, 4832, 2016}, GrainScenario::FullRaster},
        GrainCase{{"negative-print-portrait", "negative-print", "NegativePrintScan", 0, 4, 5299, 7418}, GrainScenario::Portrait},
        GrainCase{{"negative-direct-smaller-formats", "negative-direct", "NegativeDirectScan", 0, 4, 4832, 2016}, GrainScenario::SmallerFormats},
        GrainCase{{"negative-print-smaller-formats", "negative-print", "NegativePrintScan", 0, 4, 4832, 2016}, GrainScenario::SmallerFormats},
        GrainCase{{"negative-direct-larger-formats", "negative-direct", "NegativeDirectScan", 0, 4, 92, 46}, GrainScenario::LargerFormats},
        GrainCase{{"negative-print-larger-formats", "negative-print", "NegativePrintScan", 0, 4, 92, 46}, GrainScenario::LargerFormats},
        GrainCase{{"negative-direct-thumbnails", "negative-direct", "NegativeDirectScan", 0, 4, 92, 46}, GrainScenario::Thumbnails},
        GrainCase{{"negative-print-thumbnails", "negative-print", "NegativePrintScan", 0, 4, 92, 46}, GrainScenario::Thumbnails},
        GrainCase{{"negative-direct-8mm-proxy", "negative-direct", "NegativeDirectScan", 0, 4, 32, 16}, GrainScenario::EightMmProxy},
        GrainCase{{"negative-print-8mm-proxy", "negative-print", "NegativePrintScan", 0, 4, 32, 16}, GrainScenario::EightMmProxy},
        GrainCase{{"negative-direct-clipped-quarter", "negative-direct", "NegativeDirectScan", 0, 4, 1208, 2}, GrainScenario::ClippedQuarter},
        GrainCase{{"negative-print-clipped-quarter", "negative-print", "NegativePrintScan", 0, 4, 1208, 2}, GrainScenario::ClippedQuarter},
        GrainCase{{"negative-direct-time-endpoint", "negative-direct", "NegativeDirectScan", 0, 4, 1920, 1080}, GrainScenario::TimeEndpoint},
        GrainCase{{"negative-print-time-endpoint", "negative-print", "NegativePrintScan", 0, 4, 1920, 1080}, GrainScenario::TimeEndpoint},
        GrainCase{{"negative-direct-small-format-high-gain", "negative-direct", "NegativeDirectScan", 0, 4, 4832, 96}, GrainScenario::SmallFormatHighGain},
        GrainCase{{"negative-print-small-format-high-gain", "negative-print", "NegativePrintScan", 0, 4, 4832, 96}, GrainScenario::SmallFormatHighGain},
        GrainCase{{"negative-direct-unit-footprint-high-gain", "negative-direct", "NegativeDirectScan", 0, 4, 16000, 96}, GrainScenario::UnitFootprintHighGain},
        GrainCase{{"negative-print-unit-footprint-high-gain", "negative-print", "NegativePrintScan", 0, 4, 16000, 96}, GrainScenario::UnitFootprintHighGain},
    };
    constexpr std::array kPositiveGrainCases{
        GrainCase{{"positive-direct-hd", "positive-direct", "PositiveDirectScan", 0, 4, 1920, 1080}, GrainScenario::Hd},
        GrainCase{{"positive-print-hd", "positive-print", "PositivePrintScan", 0, 4, 1920, 1080}, GrainScenario::Hd},
        GrainCase{{"positive-direct-small-format-high-gain", "positive-direct", "PositiveDirectScan", 0, 4, 4832, 96}, GrainScenario::SmallFormatHighGain},
        GrainCase{{"positive-print-small-format-high-gain", "positive-print", "PositivePrintScan", 0, 4, 4832, 96}, GrainScenario::SmallFormatHighGain},
        GrainCase{{"positive-direct-unit-footprint-high-gain", "positive-direct", "PositiveDirectScan", 0, 4, 16000, 96}, GrainScenario::UnitFootprintHighGain},
        GrainCase{{"positive-print-unit-footprint-high-gain", "positive-print", "PositivePrintScan", 0, 4, 16000, 96}, GrainScenario::UnitFootprintHighGain},
        GrainCase{{"positive-direct-8mm-proxy", "positive-direct", "PositiveDirectScan", 0, 4, 32, 16}, GrainScenario::EightMmProxy},
        GrainCase{{"positive-print-8mm-proxy", "positive-print", "PositivePrintScan", 0, 4, 32, 16}, GrainScenario::EightMmProxy},
    };

    const char* grain_scenario_name(GrainScenario scenario) {
        switch (scenario) {
            case GrainScenario::FullRaster:
                return "full raster";
            case GrainScenario::Hd:
                return "HD";
            case GrainScenario::SmallFormatHighGain:
                return "small-format high gain";
            case GrainScenario::UnitFootprintHighGain:
                return "unit-footprint high gain";
            case GrainScenario::EightMmProxy:
                return "8 mm proxy";
            case GrainScenario::ProxySequence:
                return "proxy sequence";
            case GrainScenario::Portrait:
                return "portrait";
            case GrainScenario::SmallerFormats:
                return "smaller formats";
            case GrainScenario::LargerFormats:
                return "larger formats";
            case GrainScenario::Thumbnails:
                return "thumbnails";
            case GrainScenario::ClippedQuarter:
                return "clipped quarter";
            case GrainScenario::TimeEndpoint:
                return "time endpoint";
        }
        return "unknown scenario";
    }

    // Each positive stock must complete this matrix independently of the cases above.
    constexpr std::array<std::string_view, 2> kRequiredPositiveRoutes{"PositiveDirectScan", "PositivePrintScan"};
    constexpr std::array kRequiredPositiveScenarios{
        GrainScenario::Hd,
        GrainScenario::SmallFormatHighGain,
        GrainScenario::UnitFootprintHighGain,
        GrainScenario::EightMmProxy,
    };

    constexpr std::string_view kGrainV2Admission = "Grain v2 requires a supported capture stock, a matching scan route (Negative Direct or Negative Print for negative stocks, Positive Direct or Positive Print for positive stocks), a supported camera film format and valid grain controls";
    constexpr char kVelvia100Key[] = "fujifilm_velvia_100";
    struct GrainGeometry {
        OfxRectD canonical{};
        OfxRectI bounds{};
        std::array<double, 2> scale{1.0, 1.0};
        std::array<double, 2> imageScale{1.0, 1.0};
    };
    constexpr GrainGeometry kEightMmProxy{{0, 0, 8192, 4096}, {0, 0, 32, 16}, {1.0 / 256, 1.0 / 256}};
    constexpr GrainGeometry kBelowMinimumSample{{0, 0, 16384, 8192}, {0, 0, 32, 16}, {1.0 / 512, 1.0 / 512}};
    constexpr GrainGeometry kClippedQuarter{{0, 4, 4832, 12}, {0, 0, 1208, 2}, {0.25, 0.125}};
    constexpr GrainGeometry kOffsetQuarter{{0, 4, 4832, 12}, {0, 1, 1208, 3}, {0.25, 0.25}};
    constexpr OfxRectD kShiftedRegion{1, 4, 3840, 8};
    constexpr GrainGeometry kShiftedQuarter{kShiftedRegion, {0, 1, 960, 2}, {0.25, 0.25}};
    constexpr GrainGeometry kShiftedClipped{kShiftedRegion, {0, 0, 960, 1}, {0.25, 0.125}};

    void set_grain_geometry(InstanceHost& host, OfxImageEffectHandle effect, const GrainGeometry& geometry) {
        const auto& [x1, y1, x2, y2] = geometry.bounds;
        const std::vector<InstanceValue> bounds{x1, y1, x2, y2};
        host.set_property(host.action_args(), kOfxImageEffectPropRenderWindow, bounds);
        host.set_property(host.action_args(), kOfxImageEffectPropRenderScale, {geometry.scale[0], geometry.scale[1]});
        for (const auto* clip : {"Source", "Output"}) {
            host.set_image_property(effect, clip, kOfxImagePropBounds, bounds);
            host.set_image_property(effect, clip, kOfxImagePropRegionOfDefinition, bounds);
            host.set_image_property(effect, clip, kOfxImageEffectPropRenderScale, {geometry.imageScale[0], geometry.imageScale[1]});
            host.set_clip_region(effect, clip, geometry.canonical);
        }
    }

    std::vector<float> flat_grain_source(const Case& test, float gray = 0.18F) {
        auto source = initial_source(test);
        const int pitch = test.width * test.components + kPitchPadding;
        for (int row = 0; row < test.height; ++row) {
            for (int column = 0; column < test.width; ++column) {
                const auto pixel = static_cast<std::size_t>(row) * pitch + static_cast<std::size_t>(column) * test.components;
                std::fill_n(source.data() + pixel, 3, gray);
            }
        }
        return source;
    }
    void require(bool condition, std::string_view message) {
        if (!condition) {
            throw std::runtime_error(std::string(message));
        }
    }
    void require_cuda(cudaError_t result, std::string_view operation) {
        if (result != cudaSuccess) {
            throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
        }
    }
    void report_cuda_teardown(cudaError_t status, const char* operation) noexcept {
        if (status != cudaSuccess) {
            std::fprintf(stderr, "secondary CUDA teardown failure (%s): %s\n", operation, cudaGetErrorString(status));
        }
    }
    class Module final {
    public:
        explicit Module(const std::filesystem::path& path, std::string_view error = "unable to load production OFX module") {
#ifdef _WIN32
            _handle = LoadLibraryW(path.c_str());
#else
            _handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
            require(_handle != nullptr, error);
        }
        Module(const Module&) = delete;
        Module& operator=(const Module&) = delete;
        ~Module() noexcept {
            if (_handle && !try_close()) {
#ifdef _WIN32
                std::fprintf(stderr, "secondary module close failure: FreeLibrary error %lu\n", GetLastError());
#else
                const char* error = dlerror();
                std::fprintf(stderr, "secondary module close failure: %s\n", error ? error : "dlclose failed");
#endif
            }
        }
        template <class T>
        T find_symbol(const char* name) const {
#ifdef _WIN32
            auto* address = GetProcAddress(_handle, name);
#else
            auto* address = dlsym(_handle, name);
#endif
            return reinterpret_cast<T>(address);
        }
        template <class T>
        T symbol(const char* name) const {
            const auto address = find_symbol<T>(name);
            require(address != nullptr, std::string("missing module export: ") + name);
            return address;
        }
        [[nodiscard]] std::filesystem::path loaded_path() const {
#ifdef _WIN32
            std::array<wchar_t, 32768> filename{};
            const auto length = GetModuleFileNameW(_handle, filename.data(), static_cast<DWORD>(filename.size()));
            require(length > 0 && length < filename.size(), "locate mapped OFX module");
            return filename.data();
#else
            Dl_info info{};
            require(dladdr(symbol<void*>("OfxGetPlugin"), &info) != 0 && info.dli_fname, "locate mapped OFX module");
            return info.dli_fname;
#endif
        }
        [[nodiscard]] bool loaded_from(const std::filesystem::path& path) const {
            return std::filesystem::equivalent(path, loaded_path());
        }
        void close() {
            require(_handle != nullptr, "production module already closed");
            require(try_close(), "production module unload failed");
        }

    private:
        [[nodiscard]] bool try_close() noexcept {
#ifdef _WIN32
            const bool closed = FreeLibrary(_handle) != 0;
#else
            const bool closed = dlclose(_handle) == 0;
#endif
            if (closed) {
                _handle = nullptr;
            }
            return closed;
        }
#ifdef _WIN32
        HMODULE _handle = nullptr;
#else
        void* _handle = nullptr;
#endif
    };
    // Discovery exercises the module on hosts without an installed CUDA driver.
    // Only the GPU paths resolve driver entry points.
    class CudaDriver final {
#ifdef _WIN32
        Module _library{"nvcuda.dll", "unable to load CUDA driver"};
#else
        Module _library{"libcuda.so.1", "unable to load CUDA driver"};
#endif

    public:
        const decltype(&cuInit) init = _library.symbol<decltype(&cuInit)>("cuInit");
        const decltype(&cuCtxGetCurrent) getCurrent = _library.symbol<decltype(&cuCtxGetCurrent)>("cuCtxGetCurrent");
        const decltype(&cuCtxSetCurrent) setCurrent = _library.symbol<decltype(&cuCtxSetCurrent)>("cuCtxSetCurrent");

        void check(CUresult result, std::string_view operation) const {
            if (result != CUDA_SUCCESS) {
                const char* name = nullptr;
                (void)_errorName(result, &name);
                throw std::runtime_error(std::string(operation) + ": " + (name ? name : "CUDA driver failure"));
            }
        }

    private:
        const decltype(&cuGetErrorName) _errorName = _library.symbol<decltype(&cuGetErrorName)>("cuGetErrorName");
    };

    struct ContextRestore final {
        const CudaDriver& driver;
        CUcontext original = nullptr;
        bool restored = false;
        ContextRestore(const CudaDriver& cudaDriver, CUcontext value) noexcept : driver(cudaDriver), original(value) {}
        ContextRestore(const ContextRestore&) = delete;
        ContextRestore& operator=(const ContextRestore&) = delete;
        ~ContextRestore() noexcept {
            if (!restored) {
                const auto status = driver.setCurrent(original);
                if (status != CUDA_SUCCESS) {
                    std::fprintf(stderr, "secondary CUDA context restore failure: driver status %d\n", static_cast<int>(status));
                }
            }
        }
        void restore() {
            driver.check(driver.setCurrent(original), "restore original CUDA context");
            CUcontext current = nullptr;
            driver.check(driver.getCurrent(&current), "check restored CUDA context");
            restored = current == original;
            require(restored, "original CUDA context was not restored");
        }
    };
    struct DeviceBuffers final : ofx_test::ImageBuffers {
        DeviceBuffers() = default;
        DeviceBuffers(const DeviceBuffers&) = delete;
        DeviceBuffers& operator=(const DeviceBuffers&) = delete;
        ~DeviceBuffers() noexcept {
            if (stream) {
                report_cuda_teardown(cudaStreamSynchronize(stream), "complete production stream");
            }
            if (destination) {
                report_cuda_teardown(cudaFree(destination), "free destination buffer");
            }
            if (source) {
                report_cuda_teardown(cudaFree(source), "free source buffer");
            }
            if (stream) {
                report_cuda_teardown(cudaStreamDestroy(stream), "destroy production stream");
            }
        }
        void release_images() {
            require_cuda(cudaFree(destination), "free destination buffer");
            destination = nullptr;
            require_cuda(cudaFree(source), "free source buffer");
            source = nullptr;
        }
        void close() {
            require_cuda(cudaStreamSynchronize(stream), "complete all production stream work");
            require_cuda(cudaStreamDestroy(stream), "destroy production stream");
            stream = nullptr;
        }
    };
    class Lifecycle final {
    public:
        Lifecycle(OfxPlugin* plugin, InstanceHost& host) : _plugin(plugin), _host(host) {}
        Lifecycle(const Lifecycle&) = delete;
        Lifecycle& operator=(const Lifecycle&) = delete;
        ~Lifecycle() noexcept {
            for (auto* effect : _effects) {
                if (effect) {
                    teardown(kOfxActionDestroyInstance, effect);
                }
            }
            if (_loaded) {
                teardown(kOfxActionUnload);
            }
        }
        OfxStatus call(const char* action, const void* effect = nullptr, OfxPropertySetHandle in = nullptr) const {
            return _plugin->mainEntry(action, effect, in, nullptr);
        }
        OfxStatus load() {
            _plugin->setHost(_host.binding());
            const auto status = call(kOfxActionLoad);
            _loaded = status == kOfxStatOK;
            return status;
        }
        void created(OfxImageEffectHandle effect) {
            try {
                _effects.push_back(effect);
            } catch (...) {
                teardown(kOfxActionDestroyInstance, effect);
                throw;
            }
        }
        OfxStatus destroy(OfxImageEffectHandle effect) {
            auto it = std::find(_effects.begin(), _effects.end(), effect);
            require(it != _effects.end() && *it, "effect lifecycle mismatch");
            *it = nullptr;
            return call(kOfxActionDestroyInstance, effect);
        }
        OfxStatus unload() {
            require(std::all_of(_effects.begin(), _effects.end(), [](auto* p) {
                        return p == nullptr;
                    }),
                    "module unload before effect destruction");
            _loaded = false;
            return call(kOfxActionUnload);
        }

    private:
        void teardown(const char* action, const void* effect = nullptr) const noexcept {
            const auto status = call(action, effect);
            if (status != kOfxStatOK) {
                std::fprintf(stderr, "secondary OFX teardown failure (%s): status %d\n", action, status);
            }
        }

        OfxPlugin* _plugin;
        InstanceHost& _host;
        std::vector<OfxImageEffectHandle> _effects;
        bool _loaded = false;
    };

    std::vector<float> active_pixels(const std::vector<float>& pitched, const Case& test) {
        const int pitch = test.width * test.components + kPitchPadding;
        std::vector<float> result;
        result.reserve(static_cast<std::size_t>(test.width) * static_cast<std::size_t>(test.height) *
                       static_cast<std::size_t>(test.components));
        for (int y = 0; y < test.height; ++y) {
            const auto begin = pitched.begin() + static_cast<std::ptrdiff_t>(y) * pitch;
            const auto rowSamples = static_cast<std::ptrdiff_t>(test.width) * test.components;
            result.insert(result.end(), begin, begin + rowSamples);
        }
        return result;
    }


    Json words_json(const std::vector<float>& values) {
        Json words = Json::array();
        for (const float value : values) {
            words.push_back(std::bit_cast<std::uint32_t>(value));
        }
        return words;
    }

    std::vector<float> words_floats(const Json& words) {
        std::vector<float> result;
        result.reserve(words.size());
        for (const auto& word : words) {
            result.push_back(std::bit_cast<float>(word.get<std::uint32_t>()));
        }
        return result;
    }

    std::array<std::vector<float>, kOrdinaryCases.size()> expected_pixels(const std::filesystem::path& path, const std::string& preset) {
        std::ifstream input(path);
        require(static_cast<bool>(input), "ordinary spectral fixture is unavailable");
        const Json fixture = Json::parse(input);
        require(path.filename() == "ordinary-" + preset + ".json" &&
                    fixture.at("schema") == "spectral-ordinary-v1" && fixture.at("preset") == preset,
                "ordinary spectral fixture identity");
        const std::string referencePreset = preset.ends_with("-release") ? preset.substr(0, preset.size() - 8) + "-debug" : preset;
        require(fixture.at("reference_preset") == referencePreset, "ordinary spectral fixture reference preset");
        const auto payloadName = fixture.at("payload").get<std::string>();
        require(payloadName == "ordinary-" + referencePreset + "-rows.json", "ordinary spectral fixture payload filename");
        const auto payload = Json::parse(std::ifstream(path.parent_path() / payloadName));
        require(payload.at("reference_preset") == referencePreset &&
                    payload.at("reference_sha256") == fixture.at("reference_sha256"),
                "ordinary spectral fixture payload reference");
        const auto& rows = payload.at("rows");
        require(rows.is_object() && rows.size() == kOrdinaryCases.size(), "ordinary spectral fixture membership");
        std::array<std::vector<float>, kOrdinaryCases.size()> result;
        for (std::size_t route = 0; route < kOrdinaryCases.size(); ++route) {
            const auto& test = kOrdinaryCases[route];
            const auto& row = rows.at(test.id);
            require(row.at("shape") == Json::array({test.height, test.width, test.components}) && row.at("route") == route &&
                        row.at("reconstruction") == test.reconstruction && row.at("grain") == 0 && row.at("glare") == 0 &&
                        row.at("frame_token") == test.time && row.at("frame_rate") == 24 &&
                        row.at("film") == (route < 2 ? "kodak_portra_400" : "fujifilm_provia_100f") &&
                        row.at("paper") == (test.components == 4 ? "kodak_portra_endura" : ""),
                    "ordinary spectral fixture controls");
            const auto source = active_pixels(initial_source(test), test);
            require(row.at("source_bits") == words_json(source), "ordinary spectral smoke source changed");
            const auto& output = row.at("output_bits");
            require(output.is_array() && output.size() == source.size() && std::ranges::all_of(output, [](const Json& word) {
                        return word.is_number_unsigned() && word.get<std::uint64_t>() <= std::numeric_limits<std::uint32_t>::max();
                    }),
                    "ordinary spectral fixture output words");
            result[route] = words_floats(output);
        }
        return result;
    }

    bool compare_fixture(const std::vector<float>& actual, const std::vector<float>& expected, int components) {
        if (actual.size() != expected.size()) {
            return false;
        }
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const double tolerance = 2.0e-4 + 3.0e-4 * std::abs(static_cast<double>(expected[i]));
            if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
                std::abs(static_cast<double>(actual[i]) - expected[i]) > tolerance ||
                (components == 4 && i % 4 == 3 &&
                 std::bit_cast<std::uint32_t>(actual[i]) != std::bit_cast<std::uint32_t>(expected[i]))) {
                return false;
            }
        }
        return true;
    }

    class StreamGate final {
    public:
        explicit StreamGate(cudaStream_t stream) : _stream(stream) {
            require_cuda(cudaLaunchHostFunc(stream, &wait, this), "gate supplied render stream");
        }

        StreamGate(const StreamGate&) = delete;
        StreamGate& operator=(const StreamGate&) = delete;
        ~StreamGate() {
            open();
            (void)cudaStreamSynchronize(_stream);
        }

        void open() {
            {
                const std::lock_guard lock(_mutex);
                _open = true;
            }
            _wake.notify_one();
        }

        [[nodiscard]] bool timed_out() const {
            return _timedOut.load();
        }

    private:
        static void CUDART_CB wait(void* user) {
            auto& gate = *static_cast<StreamGate*>(user);
            std::unique_lock lock(gate._mutex);
            gate._timedOut = !gate._wake.wait_for(lock, std::chrono::seconds(12), [&] {
                return gate._open;
            });
        }

        cudaStream_t _stream;
        std::mutex _mutex;
        std::condition_variable _wake;
        bool _open = false;
        std::atomic_bool _timedOut{false};
    };

    struct PassScratch {
        std::vector<float> initial;
        std::vector<float> output;
        std::vector<float> sourceAfter;
    };

    struct PassImages {
        const std::vector<float>& source;
        const std::vector<float>* expected = nullptr;
        bool holdStream = false;
        PassScratch* scratch = nullptr;
    };

    class PassCompletion final {
    public:
        explicit PassCompletion(cudaStream_t stream) : _stream(stream) {}
        PassCompletion(const PassCompletion&) = delete;
        PassCompletion& operator=(const PassCompletion&) = delete;
        ~PassCompletion() {
            if (!_complete) {
                const auto status = cudaStreamSynchronize(_stream);
                if (status != cudaSuccess) {
                    std::fprintf(stderr, "secondary render stream completion failure: %s\n", cudaGetErrorString(status));
                }
            }
        }

        void complete() {
            require_cuda(cudaStreamSynchronize(_stream), "complete render stream");
            _complete = true;
        }

    private:
        cudaStream_t _stream;
        bool _complete = false;
    };

    std::vector<std::uint32_t> run_pass(const CudaDriver& driver, Lifecycle& lifecycle, InstanceHost& host, OfxImageEffectHandle effect, const Case& test, const PassImages& images, DeviceBuffers& device) {
        const auto& [source, expected, holdStream, scratch] = images;
        const auto bytes = source.size() * sizeof(float);
        PassScratch local;
        auto& [initial, output, sourceAfter] = scratch ? *scratch : local;
        initial.assign(source.size(), kDestinationCanary);
        output.assign(source.size(), kDestinationCanary);
        // A held gate is destroyed first during unwinding. Drain before any
        // host upload storage can leave this scope or its caller's scope.
        PassCompletion completion(device.stream);
        require_cuda(cudaMemcpyAsync(device.source, source.data(), bytes, cudaMemcpyHostToDevice, device.stream), "upload deterministic source");
        require_cuda(cudaMemcpyAsync(device.destination, initial.data(), bytes, cudaMemcpyHostToDevice, device.stream), "reset destination canaries");
        require_cuda(cudaStreamSynchronize(device.stream), "complete image upload");
        const auto sourceBefore = host.image_release_count(effect, "Source");
        const auto outputBefore = host.image_release_count(effect, "Output");
        host.clear_calls();
        CUcontext before = nullptr, after = nullptr;
        driver.check(driver.getCurrent(&before), "inspect context before render");
        const auto gate = holdStream ? std::make_unique<StreamGate>(device.stream) : nullptr;
        const OfxStatus status = lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args());
        driver.check(driver.getCurrent(&after), "inspect context after render");
        if (gate) {
            require(cudaStreamQuery(device.stream) == cudaErrorNotReady && !gate->timed_out(),
                    "OFX returned with the supplied stream still gated");
            gate->open();
        }
        const auto hasMessage = [](const auto& call) {
            return call.operation == "message";
        };
        if (status != kOfxStatOK || std::ranges::any_of(host.calls(), hasMessage) || host.callback_error()) {
            Json messages = Json::array();
            for (const auto& call : host.calls()) {
                if (!hasMessage(call)) {
                    continue;
                }
                Json values = Json::array();
                for (const auto& value : call.values) {
                    const auto* text = std::get_if<std::string>(&value);
                    require(text != nullptr, "unexpected host message value");
                    values.push_back(*text);
                }
                messages.push_back(Json::array({call.target, call.property, std::move(values), call.status}));
            }
            throw std::runtime_error("OFX render callback " + std::string(test.id) + " returned " + std::to_string(status) + ": " + messages.dump());
        }
        const auto sourceReleases = host.image_release_count(effect, "Source") - sourceBefore;
        const auto outputReleases = host.image_release_count(effect, "Output") - outputBefore;
        require(sourceReleases == 1 && outputReleases == 1, "render did not release each acquired image once");
        require(before == after, "render changed current CUDA context");
        completion.complete();
        require_cuda(cudaMemcpy(output.data(), device.destination, bytes, cudaMemcpyDeviceToHost), "read rendered pixels");
        sourceAfter.assign(source.size(), 0.0f);
        require_cuda(cudaMemcpy(sourceAfter.data(), device.source, bytes, cudaMemcpyDeviceToHost), "read source after render");
        require(sourceAfter == source, "render modified source pixels or padding");
        const bool padding = canaries_preserved(initial, output, test);
        const bool alpha = alpha_preserved(source, output, test);
        require(padding && alpha, "render changed alpha or destination padding");
        if (!expected) {
            const auto rowSamples = static_cast<std::size_t>(test.width) * test.components;
            const auto pitch = rowSamples + kPitchPadding;
            const auto rows = static_cast<std::size_t>(test.height);
            const std::span<const float> readback(output);
            std::vector<std::uint32_t> outputWords;
            outputWords.reserve(rows * rowSamples);
            for (std::size_t row = 0; row < rows; ++row) {
                for (const float value : readback.subspan(row * pitch, rowSamples)) {
                    require(std::isfinite(value), "rendered pixels are nonfinite");
                    outputWords.push_back(std::bit_cast<std::uint32_t>(value));
                }
            }
            return outputWords;
        }
        const auto activeOutput = active_pixels(output, test);
        const bool finite = std::all_of(activeOutput.begin(), activeOutput.end(), [](float value) {
            return std::isfinite(value);
        });
        require(finite, "rendered pixels are nonfinite");
        require(compare_fixture(activeOutput, *expected, test.components), "rendered " + std::string(test.id) + (holdStream ? " with its stream gated" : "") + " differs from accepted fixture");
        std::vector<std::uint32_t> outputWords;
        outputWords.reserve(activeOutput.size());
        for (const float value : activeOutput) {
            outputWords.push_back(std::bit_cast<std::uint32_t>(value));
        }
        return outputWords;
    }

    Json report_fixture_pass(const Case& test, const char* pass, const std::vector<float>& source, const std::vector<std::uint32_t>& output, bool summary) {
        const auto shape = Json::array({test.height, test.width, test.components});
        Json row{{"case_id", std::string(test.id) + "/" + pass}, {"route", test.routeName}, {"pass", pass}, {"ofx_status", kOfxStatOK}, {"messages", Json::array()}, {"input_shape", shape}, {"output_shape", shape}, {"accepted_fixture_match", true}, {"finite_output", true}, {"alpha_preserved", true}, {"padding_preserved", true}, {"source_preserved", true}, {"stream_completed", true}, {"readback_complete", true}, {"context_preserved", true}, {"context_restored", false}, {"source_image_releases", 1}, {"output_image_releases", 1}, {"samples_compared", output.size()}};
        if (!summary) {
            row["input_f32_words"] = words_json(active_pixels(source, test));
            row["output_f32_words"] = output;
        }
        return row;
    }

    OfxPlugin* check_discovery(const Module& module, const std::filesystem::path& path, const char* expected) {
        require(module.loaded_from(path), "discovery loaded path differs from declared module");
        const auto count = module.symbol<int (*)()>("OfxGetNumberOfPlugins");
        const auto get = module.symbol<OfxPlugin* (*)(int)>("OfxGetPlugin");
        require(count() == 1 && !get(-1) && !get(1) && !get(std::numeric_limits<int>::min()) &&
                    !get(std::numeric_limits<int>::max()),
                "discovery plugin count or index bounds");
        auto* plugin = get(0);
        require(plugin && plugin == get(0) && plugin->pluginIdentifier &&
                    std::string_view(plugin->pluginIdentifier) == expected && plugin->setHost && plugin->mainEntry,
                std::string("discovery identity or entry points: ") + expected);
        return plugin;
    }


    struct EditedRenderInputs {
        std::filesystem::path module;
        std::filesystem::path fixture;
        std::filesystem::path preflashFixtures;
        std::filesystem::path artifacts;
        std::string preset;
    };

    class ScratchBundle final {
    public:
        enum class OnFailure : std::uint8_t {
            Remove,
            Retain
        };

        explicit ScratchBundle(const std::filesystem::path& artifacts, std::string_view label = "print-channel", OnFailure onFailure = OnFailure::Remove)
            : _directory(artifacts / std::string(label)), _onFailure(onFailure) {
            _directory += '-';
#ifdef _WIN32
            _directory += std::to_string(GetCurrentProcessId());
#else
            _directory += std::to_string(getpid());
#endif
            _directory += '-';
            _directory += std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
            std::filesystem::create_directories(artifacts);
            require(std::filesystem::create_directory(_directory), "fixture scratch collision: " + _directory.string());
        }

        ScratchBundle(const ScratchBundle&) = delete;
        ScratchBundle& operator=(const ScratchBundle&) = delete;
        ~ScratchBundle() noexcept {
            if (_removed) {
                return;
            }
            try {
                if (_onFailure == OnFailure::Retain) {
                    std::fprintf(stderr, "retained fixture scratch: %s\n", _directory.string().c_str());
                    return;
                }
                std::error_code error;
                std::filesystem::remove_all(_directory, error);
                if (error) {
                    std::fprintf(stderr, "secondary scratch cleanup failure (%d): %s\n", error.value(), _directory.string().c_str());
                }
            } catch (...) {
                std::fputs("could not remove isolated fixture bundle\n", stderr);
            }
        }

        [[nodiscard]] const std::filesystem::path& directory() const {
            return _directory;
        }

        void remove() {
            require(std::filesystem::remove_all(_directory) > 0 && !std::filesystem::exists(_directory),
                    "could not remove fixture scratch: " + _directory.string());
            _removed = true;
        }

    private:
        std::filesystem::path _directory;
        OnFailure _onFailure;
        bool _removed = false;
    };

    Json captured_preflash(const EditedRenderInputs& input) {
        const auto manifest = Json::parse(std::ifstream(input.preflashFixtures / "manifest.json"));
        const auto& selected = manifest.at("presets").at(input.preset);
        auto captured = Json::parse(std::ifstream(input.preflashFixtures / selected.at("native").get<std::string>()));
        auto cases = Json::parse(std::ifstream(input.preflashFixtures / selected.at("cases").get<std::string>()));
        captured["cases"] = std::move(cases.at("cases"));
        return captured;
    }

    constexpr const char* kViewingPaper = "portra_endura_viewing_d65";
    constexpr const char* kRetryFilm = "portra_400_base_plus_0125";

    std::filesystem::path bundle_with_print_edits(
        const EditedRenderInputs& input, const ScratchBundle& scratch, const Json& captured) {
        const auto product = input.module.parent_path().parent_path().parent_path();
        const auto bundle = scratch.directory() / product.filename();
        std::filesystem::copy(product, bundle, std::filesystem::copy_options::recursive | std::filesystem::copy_options::create_hard_links);
        const auto profiles = bundle / "Contents/Resources/profiles";
        const auto originalFilm = Json::parse(std::ifstream(profiles / "kodak_portra_400.json"));
        auto invalid = originalFilm;
        invalid.at("info").at("stock") = "preflash_power_overflow";
        invalid.at("info").at("name") = "Print preflash power overflow";
        const auto& cases = captured.at("cases");
        const auto failure = std::ranges::find_if(cases, [](const Json& row) {
            return row.at("id") == "preflash-power-overflow";
        });
        require(failure != cases.end() && failure->at("success") == false, "frozen preflash power failure missing");
        constexpr std::size_t sample = 40;
        auto& data = invalid.at("data");
        data.at("base_density").at(sample) = std::bit_cast<float>(failure->at("film_base_density").at(sample).get<std::uint32_t>());
        // Balance traverses developed dye density at this wavelength. Raw
        // preflash traverses the film base alone, which overflows the power.
        data.at("channel_density").at(sample) = {4096.0, 4096.0, 4096.0};
        std::ofstream output(profiles / "preflash_power_overflow.json");
        output << invalid;
        require(static_cast<bool>(output), "write isolated failing Print profile");

        auto retry = originalFilm;
        retry.at("info").at("stock") = kRetryFilm;
        auto& base = retry.at("data").at("base_density");
        require(base.size() == 81, "retry Film base must cover the fixed spectral axis");
        for (auto& value : base) {
            if (!value.is_null()) {
                value = value.get<double>() + 0.125;
            }
        }
        const auto writeProfile = [&](const char* key, const Json& profile) {
            std::ofstream file(profiles / (std::string(key) + ".json"));
            file << profile;
            file.close();
            require(static_cast<bool>(file), "write isolated edited profile");
        };
        writeProfile(kRetryFilm, retry);

        auto viewing = Json::parse(std::ifstream(profiles / "kodak_portra_endura.json"));
        auto& info = viewing.at("info");
        require(info.at("viewing_illuminant") == "D50", "original paper must be viewed under D50");
        info.at("viewing_illuminant") = "D65";
        // The loaded catalog retains each stock. Give the alternate specimen
        // a key and the same calibration; its paper samples are unchanged.
        info.at("stock") = kViewingPaper;
        writeProfile(kViewingPaper, viewing);
        const auto calibrationPath = bundle / "Contents/Resources/filters/neutral_print_filters.json";
        auto calibration = Json::parse(std::ifstream(calibrationPath));
        auto& paper = calibration.at("kodak_portra_endura");
        for (auto& entry : paper) {
            if (entry.contains("kodak_portra_400")) {
                const auto neutral = entry.at("kodak_portra_400");
                entry[kRetryFilm] = neutral;
            }
        }
        const auto sameCalibration = paper;
        calibration[kViewingPaper] = sameCalibration;
        require(std::filesystem::remove(calibrationPath), "detach calibration hard link in scratch bundle");
        std::ofstream calibrationOutput(calibrationPath);
        calibrationOutput << calibration;
        calibrationOutput.close();
        require(static_cast<bool>(calibrationOutput), "write isolated calibration with matching entries");
        return bundle / input.module.lexically_relative(product);
    }

#if JUICER_DIAGNOSTICS_COMPILED
    void set_trace_environment(const std::filesystem::path& path) {
#ifdef _WIN32
        require(_putenv_s("JUICER_DIAGNOSTICS", "3") == 0 &&
                    _putenv_s("JUICER_DIAGNOSTICS_PATH", path.string().c_str()) == 0,
                "configure resource diagnostics");
#else
        require(setenv("JUICER_DIAGNOSTICS", "3", 1) == 0 &&
                    setenv("JUICER_DIAGNOSTICS_PATH", path.c_str(), 1) == 0,
                "configure resource diagnostics");
#endif
    }

    struct PrintReceipt {
        std::array<std::uint64_t, 4> keys{};
        std::array<std::uintptr_t, 2> slots{};
        std::array<std::uint32_t, 3> raw{};
        std::uint64_t chargedBytes = 0;
        std::size_t copies = 0;
    };

    constexpr std::string_view kPrintReceiptPrefix = "PHASE4C_BALANCE | event=print_resource_preparation";

    struct RenderReceipt {
        std::uint64_t snapshot = 0;
        std::uint64_t instance = 0;
        std::uint64_t status = 0;
        std::uint64_t scanner = 0;
        std::uint64_t paper = 0;
        bool rollbackFenced = false;
        std::size_t submissions = 0;
    };

    constexpr std::string_view kRenderReceiptPrefix = "CUDALIFE | event=render_outcome ";

    RenderReceipt read_render_receipt(const std::filesystem::path& path, std::uintmax_t offset = 0) {
        constexpr std::string_view rollback = "CUDALIFE | event=frame_rollback ";
        std::ifstream trace(path, std::ios::binary);
        trace.seekg(static_cast<std::streamoff>(offset));
        std::string latest;
        std::size_t submissions = 0;
        std::vector<std::string> rollbacks;
        for (std::string line; std::getline(trace, line);) {
            if (line.starts_with(kRenderReceiptPrefix)) {
                latest = line.substr(kRenderReceiptPrefix.size());
                ++submissions;
            } else if (line.starts_with(rollback)) {
                rollbacks.push_back(std::move(line));
            }
        }
        require(!latest.empty(), "missing flushed native render outcome");
        std::istringstream fields(latest);
        const auto number = [&](std::string_view label) {
            std::string word;
            fields >> word;
            require(word.starts_with(label), "malformed native render outcome");
            return std::stoull(word.substr(label.size()));
        };
        RenderReceipt result{number("snapshot_id="), number("instance_token="), number("status="), number("scanner_hash="), number("paper_version=")};
        const auto fenced = std::string(rollback) + "snapshot_id=" + std::to_string(result.snapshot) +
                            " instance_token=" + std::to_string(result.instance) + " use_fenced=1";
        result.rollbackFenced = std::ranges::find(rollbacks, fenced) != rollbacks.end();
        result.submissions = submissions;
        return result;
    }

    PrintReceipt parse_print_receipt(const std::string& line) {
        const auto offset = line.find(" resident=");
        require(offset != std::string::npos, "missing Print residency receipt");
        std::string fields = line.substr(offset + 10);
        std::ranges::replace(fields, '/', ' ');
        std::istringstream input(fields);
        PrintReceipt receipt;
        std::string slotsLabel, chargeLabel, rawLabel;
        for (auto& key : receipt.keys) {
            input >> key;
        }
        input >> slotsLabel;
        require(slotsLabel.starts_with("slots="), "missing Print resident slots");
        receipt.slots[0] = std::stoull(slotsLabel.substr(6));
        input >> receipt.slots[1] >> chargeLabel >> rawLabel >> receipt.raw[1] >> receipt.raw[2];
        require(input && chargeLabel.starts_with("chargedBytes="), "missing Print allocation charge");
        receipt.chargedBytes = std::stoull(chargeLabel.substr(13));
        require(rawLabel.starts_with("raw="), "missing Print raw preflash");
        receipt.raw[0] = static_cast<std::uint32_t>(std::stoul(rawLabel.substr(4)));
        return receipt;
    }

    std::array<std::array<std::uint32_t, 81>, 2> read_resident_print_lights(const std::filesystem::path& path) {
        std::ifstream trace(path);
        std::string latest;
        for (std::string line; std::getline(trace, line);) {
            if (line.starts_with(kPrintReceiptPrefix)) {
                latest = line;
            }
        }
        const auto receipt = parse_print_receipt(latest);
        std::array<std::array<std::uint32_t, 81>, 2> lights{};
        for (std::size_t light = 0; light < lights.size(); ++light) {
            require(receipt.slots[light] != 0, "missing active Print light slot");
            require_cuda(cudaMemcpy(lights[light].data(), reinterpret_cast<const void*>(receipt.slots[light]), sizeof(lights[light]), cudaMemcpyDeviceToHost),
                         "read resident Print light words");
        }
        return lights;
    }

    void check_print_and_film_transfers(
        const std::filesystem::path& path, const std::vector<std::string_view>& printRenders, const Json& captured) {
        std::ifstream trace(path);
        require(static_cast<bool>(trace), "read production resource diagnostics");
        std::vector<PrintReceipt> print;
        std::vector<std::pair<std::uint64_t, std::size_t>> filmRefills;
        std::size_t printCopies = 0, curveCopies = 0;
        for (std::string line; std::getline(trace, line);) {
            if (line.starts_with("CUDA_UPLOAD | label=phase4B")) {
                ++printCopies;
            } else if (line.starts_with("CUDA_UPLOAD | label=focused film normalizedDens")) {
                ++curveCopies;
            } else if (line.starts_with("CUDA_UPLOAD | filmCurveHash=")) {
                // Allocation uses generic curve.x and curve.y labels. Keep
                // the cold hash even when no named overwrite preceded it.
                filmRefills.emplace_back(std::stoull(line.substr(line.find('=') + 1)), std::exchange(curveCopies, 0));
            } else if (line.starts_with(kPrintReceiptPrefix)) {
                auto receipt = parse_print_receipt(line);
                receipt.copies = std::exchange(printCopies, 0);
                print.push_back(receipt);
            }
        }
        for (const auto& [hash, copies] : filmRefills | std::views::take(3)) {
            std::cout << "film curve " << hash << " normalized overwrites=" << copies << '\n';
        }
        require(filmRefills.size() >= 3 &&
                    filmRefills[0].first != filmRefills[1].first && filmRefills[0].first == filmRefills[2].first &&
                    filmRefills[1].second == 6 && filmRefills[2].second == 6,
                "gated Portra thumbnail did not refill all normalized curve axes and samples after Ektar");
        require(print.size() == printRenders.size() && printCopies == 0, "unmatched Print preparations or copies");
        const auto receipt = [&](std::string_view operation) -> const PrintReceipt& {
            const auto found = std::ranges::find(printRenders, operation);
            require(found != printRenders.end(), "missing staged Print operation");
            return print[static_cast<std::size_t>(found - printRenders.begin())];
        };
        const auto& a = receipt("warm A");
        require(a.copies == 0 && a.slots[0] != 0 && a.slots[1] != 0 && a.chargedBytes != 0,
                "warm Print A did not retain both illuminants");
        for (const auto* edit : {"viewing only", "paper D50", "paper D65", "paper restored D50", "balance only", "active amount", "A after rejection"}) {
            const auto& result = receipt(edit);
            require(result.copies == 0 && result.keys == a.keys && result.slots == a.slots &&
                        result.chargedBytes == a.chargedBytes && result.raw == a.raw,
                    std::string(edit) + " changed Print uploads or residency");
        }
        const auto& main = receipt("main filter");
        require(main.copies == 1 && main.keys[0] == a.keys[0] && main.keys[1] == a.keys[1] &&
                    main.keys[2] != a.keys[2] && main.keys[3] == a.keys[3] && main.slots == a.slots &&
                    main.chargedBytes == a.chargedBytes,
                "main filter did not overwrite exactly the resident main illuminant");
        const auto& restored = receipt("restored main filter");
        require(restored.copies == 1 && restored.keys == a.keys && restored.slots == a.slots,
                "restoring the filter did not overwrite the main illuminant once");
        const auto& cyan = receipt("flash cyan");
        require(cyan.copies == 1 && std::equal(cyan.keys.begin(), cyan.keys.begin() + 3, a.keys.begin()) &&
                    cyan.keys[3] != a.keys[3] && cyan.slots == a.slots && cyan.raw != a.raw &&
                    cyan.chargedBytes == a.chargedBytes,
                "flash cyan did not overwrite exactly the resident flash illuminant");
        const auto& warmCyan = receipt("warm flash cyan");
        require(warmCyan.copies == 0 && warmCyan.keys == cyan.keys && warmCyan.slots == cyan.slots && warmCyan.raw == cyan.raw,
                "repeating flash cyan did not reuse the prepared light");
        const auto& neutralFlash = receipt("restored flash cyan");
        require(neutralFlash.copies == 1 && neutralFlash.keys == a.keys && neutralFlash.slots == a.slots && neutralFlash.raw == a.raw,
                "restoring flash cyan did not restore the original flash light once");
        for (const auto& [offName, returnedName, repeatedName] : {std::array{"negative keyed 10", "negative keyed 20 return", "negative keyed 20 repeat"},
                                                                  std::array{"positive keyed 10", "positive keyed 20 return", "positive keyed 20 repeat"}}) {
            const auto& off = receipt(offName);
            require(off.copies == 0 && off.keys[3] == 0 && off.slots[1] == 0 && off.raw == std::array<std::uint32_t, 3>{},
                    "inactive keyed flash retained a light or uploaded print data");
            const auto& returned = receipt(returnedName);
            const auto& repeated = receipt(repeatedName);
            require(returned.keys[3] != 0 && repeated.copies == 0 && repeated.keys == returned.keys &&
                        repeated.slots == returned.slots && repeated.raw == returned.raw,
                    "repeating keyed flash changed the warm Print transfers");
        }
        const auto& neutralTones = receipt("neutral print tones");
        const auto* previous = &neutralTones;
        for (const auto* operation : {"shadow compression", "highlight compression", "both print tones", "reset print tones"}) {
            const auto& result = receipt(operation);
            require(result.copies > 0 && result.keys[1] != previous->keys[1] &&
                        result.keys[0] == neutralTones.keys[0] && result.keys[2] == neutralTones.keys[2] &&
                        result.keys[3] == neutralTones.keys[3] && result.slots == neutralTones.slots && result.raw == neutralTones.raw,
                    std::string(operation) + " must change only the resident print profile tables");
            previous = &result;
        }
        require(previous->keys == neutralTones.keys, "reset must restore all neutral print keys");
        const auto& both = receipt("both print tones");
        const auto& repeat = receipt("repeat print tones");
        require(repeat.copies == 0 && repeat.keys == both.keys && repeat.slots == both.slots && repeat.raw == both.raw,
                "repeat of print tones must reuse all print resources");
        std::cout << "Print tone edits changed only the profile table key and repeated with zero Print uploads\n";
        const auto& products = captured.at("products");
        const auto expected = std::ranges::find_if(products, [](const Json& row) {
            return row.at("route") == 1 && row.at("mode") == 1 && row.at("variant") == 1;
        });
        require(expected != products.end(), "missing frozen Print A raw expectation");
        const auto aWords = expected->at("raw").get<std::array<std::uint32_t, 3>>();
        require(a.raw == aWords, "warm Print A did not project the frozen raw words");
        const auto& retry = receipt("valid retry");
        require(retry.copies == 4 && retry.keys[0] != a.keys[0] &&
                    std::equal(retry.keys.begin() + 1, retry.keys.end(), a.keys.begin() + 1) &&
                    retry.slots == a.slots && retry.chargedBytes == a.chargedBytes,
                "valid post-rejection retry must refill the film lanes and retain both lights and the paper tables");
        const auto transmission = std::pow(10.0, -0.125);
        for (std::size_t channel = 0; channel < aWords.size(); ++channel) {
            const auto predicted = static_cast<double>(std::bit_cast<float>(aWords[channel])) * transmission;
            require(retry.raw[channel] != aWords[channel] &&
                        std::abs(std::bit_cast<float>(retry.raw[channel]) - predicted) <= 1e-8 + 0.01 * predicted,
                    "changed Film preflash must differ from A and match the accepted base-transmission prediction");
        }
        std::cout << "Print D50/D65/D50 copies=0/0/0, changed Film copies=" << retry.copies
                  << ", raw A=" << aWords[0] << '/' << aWords[1] << '/' << aWords[2]
                  << ", raw retry=" << retry.raw[0] << '/' << retry.raw[1] << '/' << retry.raw[2] << '\n';
        std::cout << "Film curve refill copies=" << filmRefills[2].second
                  << ", staged Print A retained four keys, both illuminant slots and byte arrays, and "
                  << a.chargedBytes << " charged bytes after Rust rejection and zero-copy edits\n";
    }
#endif

    void require_timed_preflash(InstanceHost& host, OfxTime time, std::span<const double> values, OfxStatus lastStatus = kOfxStatOK) {
        std::size_t next = 0;
        for (const auto& call : host.calls()) {
            if (call.target.starts_with("PrintPreflash")) {
                require(call.operation == "param_get_time", "render must read preflash at the frame time");
                require(next < values.size() && next < kPreflashParameters.size() &&
                            call.target == kPreflashParameters[next] &&
                            call.values == std::vector<InstanceValue>{time, values[next]} &&
                            call.status == (next + 1 == values.size() ? lastStatus : kOfxStatOK),
                        "unexpected timed preflash getter, time, value or status");
                ++next;
            }
        }
        require(next == values.size(), "incomplete timed preflash reads");
    }

    void author_preflash_keys(InstanceHost& host, OfxImageEffectHandle effect) {
        host.set_timed_double(effect, "PrintPreflash", {.time = 10.0, .value = 0.0});
        for (std::size_t i = 0; i < kPreflashParameters.size(); ++i) {
            host.set_timed_double(effect, kPreflashParameters[i], {.time = 20.0, .value = kPreflashAt20[i]});
            host.set_timed_double(effect, kPreflashParameters[i], {.time = 30.25, .value = kPreflashAt30[i]});
        }
    }

    template <typename Edit, typename Render>
    void check_keyed_preflash(InstanceHost& host, OfxImageEffectHandle effect, bool negative, const Edit& edit, const Render& render) {
        const auto time = [&](double value) {
            host.set_property(host.action_args(), kOfxPropTime, {value});
        };
        const auto author = [&](std::span<const double> values) {
            for (std::size_t i = 0; i < kPreflashParameters.size(); ++i) {
                edit(kPreflashParameters[i].data(), {i < values.size() ? values[i] : 0.0});
            }
        };
        const auto at = [&](double frame, std::span<const double> values, std::string_view name) {
            time(frame);
            auto words = render(nullptr, false, name);
            require_timed_preflash(host, frame, values);
            return words;
        };
        const char* optics = negative ? "PrintDiffusionEnabled" : "ScannerBlackCorrection";
        edit(optics, {1});
        author(kPreflashOff);
        const auto off = at(10.0, kPreflashOff, negative ? "negative static 10" : "positive static 10");
        author(kPreflashAt20);
        const auto medium = at(20.0, kPreflashAt20, negative ? "negative static 20" : "positive static 20");
        author(kPreflashAt30);
        const auto cyan = at(30.25, kPreflashAt30, negative ? "negative static 30.25" : "positive static 30.25");
        require(off != medium && medium != cyan && off != cyan, "static preflash colors must differ");

        author(kPreflashOff);
        // These offsets remain authored while the current amount is zero.
        host.set_value(effect, "PrintPreflashC", {90.0});
        author_preflash_keys(host, effect);
        require(at(20.0, kPreflashAt20, negative ? "negative keyed 20" : "positive keyed 20") == medium &&
                    at(30.25, kPreflashAt30, negative ? "negative keyed 30.25" : "positive keyed 30.25") == cyan &&
                    at(10.0, kPreflashOff, negative ? "negative keyed 10" : "positive keyed 10") == off &&
                    at(20.0, kPreflashAt20, negative ? "negative keyed 20 return" : "positive keyed 20 return") == medium &&
                    at(20.0, kPreflashAt20, negative ? "negative keyed 20 repeat" : "positive keyed 20 repeat") == medium,
                "keyed preflash seeks differed from static grades");
        edit("PrintPreflash", {0.05});
        require(at(10.0, kPreflashOff, negative ? "negative keyed off with current on" : "positive keyed off with current on") == off,
                "positive current preflash enabled an inactive frame");
        host.set_clip_property(effect, "Source", kOfxImageClipPropThumbnail, {1});
        (void)at(30.25, kPreflashAt30, negative ? "negative keyed thumbnail" : "positive keyed thumbnail");
        host.set_clip_property(effect, "Source", kOfxImageClipPropThumbnail, {});
        require(at(20.0, kPreflashAt20, negative ? "negative keyed after thumbnail" : "positive keyed after thumbnail") == medium,
                "thumbnail displaced the keyed ordinary output");
        time(37.0);
        author(std::array{0.05});
        edit(optics, {0});
    }

    void check_timed_preflash_failures(const CudaDriver& driver, Lifecycle& lifecycle, InstanceHost& host, DeviceBuffers& device, [[maybe_unused]] const std::filesystem::path& trace) {
        constexpr Case test = kOrdinaryCases[1];
        const auto source = initial_source(test);
        const auto bytes = source.size() * sizeof(float);
        require_cuda(cudaMalloc(&device.source, bytes), "allocate timed preflash source");
        require_cuda(cudaMalloc(&device.destination, bytes), "allocate timed preflash destination");

        const auto makeEffect = [&] {
            auto* effect = host.create_effect();
            author_parameters(host, effect, test);
            host.set_value(effect, "GlareActive", {0});
            author_preflash_keys(host, effect);
            require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create timed preflash effect");
            lifecycle.created(effect);
            configure(host, effect, test, device);
            return effect;
        };
        const auto setTime = [&](OfxTime time) {
            host.set_property(host.action_args(), kOfxPropTime, {time});
        };
        const auto change = [&](OfxImageEffectHandle effect, const char* name) {
            return lifecycle.call(kOfxActionInstanceChanged, effect, host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, name}));
        };
        const auto render = [&](OfxImageEffectHandle effect, OfxTime time, std::span<const double> values) {
            setTime(time);
            auto words = run_pass(driver, lifecycle, host, effect, test, {source}, device);
            require_timed_preflash(host, time, values);
            return words;
        };
        const auto reject = [&](OfxImageEffectHandle effect, OfxStatus expected) {
            const auto priorCalls = host.calls().size();
#if JUICER_DIAGNOSTICS_COMPILED
            const auto priorTrace = std::filesystem::file_size(trace);
#endif
            const auto sourceReleases = host.image_release_count(effect, "Source");
            const auto outputReleases = host.image_release_count(effect, "Output");
            require_cuda(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal), "observe rejected timed preflash submission");
            const auto status = lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args());
            cudaGraph_t graph = nullptr;
            require_cuda(cudaStreamEndCapture(device.stream, &graph), "finish rejected timed preflash observation");
            std::size_t nodes = 0;
            const auto nodeStatus = cudaGraphGetNodes(graph, nullptr, &nodes);
            require_cuda(cudaGraphDestroy(graph), "destroy timed preflash observation graph");
            require_cuda(nodeStatus, "read timed preflash observation graph");
            if (status != expected || nodes != 0) {
                throw std::runtime_error("rejected timed preflash frame expected OFX status " + std::to_string(expected) +
                                         ", observed OFX status " + std::to_string(status) + ", CUDA graph nodes " + std::to_string(nodes));
            }
#if JUICER_DIAGNOSTICS_COMPILED
            std::ifstream interval(trace, std::ios::binary);
            interval.seekg(static_cast<std::streamoff>(priorTrace));
            require(static_cast<bool>(interval), "read the rejected frame's native observation interval");
            for (std::string line; std::getline(interval, line);) {
                require(!line.starts_with(kRenderReceiptPrefix), "rejected frame reached native submission");
            }
#endif
            require(host.image_release_count(effect, "Source") == sourceReleases + 1 &&
                        host.image_release_count(effect, "Output") == outputReleases + 1,
                    "rejected timed preflash frame must release both images once");
            std::vector<std::string_view> released;
            for (const auto& entry : std::span(host.calls()).subspan(priorCalls)) {
                if (entry.operation == "clip_release_image") {
                    released.push_back(std::string_view(entry.target).substr(0, entry.target.find('.')));
                }
            }
            require(released == std::vector<std::string_view>{"Output", "Source"},
                    "rejected frame releases Output before Source");
        };

        // Keep the fault armed across the malformed request. The valid positive
        // control must consume it at the timed amount getter.
        {
            auto* effect = makeEffect();
            const auto validPaper = host.value(effect, "PrintProfileKey");
            host.set_value(effect, "PrintProfileKey", {std::string(1, static_cast<char>(0xff))});
            setTime(20.0);
            host.clear_calls();
            host.fail_next("param_get_time/PrintPreflash", kOfxStatErrMemory);
            const std::vector<float> sentinel(source.size(), kDestinationCanary);
            require_cuda(cudaMemcpy(device.destination, sentinel.data(), bytes, cudaMemcpyHostToDevice), "seed rejected frame output");
            reject(effect, kOfxStatErrFatal);
            require_timed_preflash(host, 20.0, std::span<const double>{});
            auto output = source;
            require_cuda(cudaMemcpy(output.data(), device.destination, bytes, cudaMemcpyDeviceToHost), "read rejected frame output");
            require(output == sentinel, "malformed paper key leaves the entire destination untouched");
            host.set_value(effect, "PrintProfileKey", validPaper);
            host.clear_calls();
            reject(effect, kOfxStatErrMemory);
            require_timed_preflash(host, 20.0, std::span(kPreflashAt20).first(1), kOfxStatErrMemory);
            require_cuda(cudaMemcpy(output.data(), device.destination, bytes, cudaMemcpyDeviceToHost), "read timed amount fault output");
            require(output == sentinel, "timed amount fault leaves the entire destination untouched");
            const auto recovered = render(effect, 20.0, kPreflashAt20);
            auto* oracle = makeEffect();
            require(recovered == render(oracle, 20.0, kPreflashAt20),
                    "valid paper recovers to the independent grade after the timed fault");
            require(lifecycle.destroy(oracle) == kOfxStatOK, "destroy paired paper-key oracle");
            require(lifecycle.destroy(effect) == kOfxStatOK, "destroy paired paper-key fault effect");
        }
        enum class Request : std::uint8_t {
            Fresh,
            AfterStockWrite,
            DuringStockWrite,
            Warm
        };
        for (const auto request : {Request::Fresh, Request::AfterStockWrite, Request::DuringStockWrite, Request::Warm}) {
            for (std::size_t index = 0; index < kPreflashParameters.size(); ++index) {
                auto* effect = makeEffect();
                if (request == Request::Warm) {
                    (void)render(effect, 10.0, kPreflashOff);
                } else if (request == Request::AfterStockWrite) {
                    require(change(effect, "CouplersGammaUseStock") == kOfxStatReplyDefault, "explicit stock write");
                }
                host.clear_calls();
                setTime(20.0);
                host.fail_next("param_get_time/" + std::string(kPreflashParameters[index]), kOfxStatErrMemory);
                if (request == Request::DuringStockWrite) {
                    bool nested = false;
                    host.reenter_next("param_set/CouplersGammaSameLayerRgb", [&] {
                        nested = true;
                        reject(effect, kOfxStatErrMemory);
                        require_timed_preflash(host, 20.0, std::span(kPreflashAt20).first(index + 1), kOfxStatErrMemory);
                    });
                    require(change(effect, "CouplersGammaUseStock") == kOfxStatReplyDefault && nested,
                            "frame fault during an actual stock write did not affect the edit");
                } else {
                    reject(effect, kOfxStatErrMemory);
                }
                require_timed_preflash(host, 20.0, std::span(kPreflashAt20).first(index + 1), kOfxStatErrMemory);
                require(std::ranges::count_if(host.calls(), [](const auto& call) {
                            return call.operation == "param_get_time" && call.target == "PrintExposure";
                        }) == 1,
                        "failed frame made one timed reading");
                require(std::ranges::count_if(host.calls(), [](const auto& call) {
                            return call.operation == "param_set" && call.target.starts_with("CouplersGamma");
                        }) == (request == Request::DuringStockWrite ? 4 : 0),
                        "only the explicit panel edit writes stock strengths");
                const auto off = render(effect, 10.0, kPreflashOff);
                require(render(effect, 30.25, kPreflashAt30) != off, "timed fault did not recover without another change");
                require(lifecycle.destroy(effect) == kOfxStatOK, "destroy timed preflash effect");
            }
        }

        auto* effect = makeEffect();
        const auto original = render(effect, 20.0, kPreflashAt20);
        const auto exposure = [&](double value) {
            host.set_value(effect, "Exposure", {value});
            require(change(effect, "Exposure") == kOfxStatReplyDefault, "superseding camera exposure edit");
        };
        host.clear_calls();
        host.fail_next("param_get_time/PrintPreflashM", kOfxStatErrUnsupported);
        host.reenter_next("param_get_time/PrintPreflashM", [&] {
            exposure(0.5);
        });
        reject(effect, kOfxStatErrUnsupported);
        require_timed_preflash(host, 20.0, std::span(kPreflashAt20).first(3), kOfxStatErrUnsupported);
        const auto edited = render(effect, 20.0, kPreflashAt20);
        require(edited != original, "timed failure displaced the superseding edit");

        host.clear_calls();
        host.reenter_next("param_get_time/PrintPreflashC", [&] {
            exposure(0.0);
            exposure(0.5);
        });
        require(render(effect, 20.0, kPreflashAt20) == edited,
                "edit and undo during the reading preserve the already sampled Exposure");
        require(render(effect, 20.0, kPreflashAt20) == edited, "settled request after undo");

        bool recursive = false;
        host.reenter_next("param_get_time/PrintPreflash", [&] {
            reject(effect, kOfxStatFailed);
            recursive = true;
        });
        host.clear_calls();
        const auto sourceReleases = host.image_release_count(effect, "Source");
        const auto outputReleases = host.image_release_count(effect, "Output");
        require(lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args()) == kOfxStatOK && recursive,
                "recursive timed sample must fail only the nested render");
        require_timed_preflash(host, 20.0, kPreflashAt20);
        require(host.image_release_count(effect, "Source") == sourceReleases + 2 &&
                    host.image_release_count(effect, "Output") == outputReleases + 2,
                "recursive and outer renders must each release their images once");
        require(render(effect, 20.0, kPreflashAt20) == edited, "recursive timed sample displaced the outer grade");

        host.set_value(effect, "CameraFilmFormatPreset", {2});
        host.store_then_fail_next("param_set/CameraFilmFormatMm", kOfxStatErrMemory);
        require(change(effect, "CameraFilmFormatPreset") == kOfxStatErrMemory, "physical write failure retains its status");
        host.clear_calls();
        require(host.value(effect, "CameraFilmFormatMm") == std::vector<InstanceValue>{36.0},
                "camera format actually stored before the failed setter returned");
        (void)render(effect, 20.0, kPreflashAt20);
        require(lifecycle.destroy(effect) == kOfxStatOK, "destroy timed reentry effect");
        device.release_images();
        std::cout << "Timed preflash passed all 16 getter faults and recovered, including a frame during a real stock edit\n";
    }

    void check_first_restored_frames(const CudaDriver& driver, Lifecycle& lifecycle, InstanceHost& host, DeviceBuffers& device) {
        using Values = std::vector<InstanceValue>;
        constexpr Case test{"first-restored-frame", "direct", "NegativeDirectScan", 1, 4, 33, 17};
        const auto source = initial_source(test);
        const auto bytes = source.size() * sizeof(float);
        require_cuda(cudaMalloc(&device.source, bytes), "allocate restore source");
        require_cuda(cudaMalloc(&device.destination, bytes), "allocate restore output");

        const std::array names{"CouplersGammaSameLayerRgb", "CouplersGammaInterlayerRToGb", "CouplersGammaInterlayerGToRb", "CouplersGammaInterlayerBToRg"};
        const auto widened = [](std::initializer_list<float> values) {
            Values result;
            for (float value : values) {
                result.emplace_back(static_cast<double>(value));
            }
            return result;
        };
        const std::array portra{widened({0.5159F, 0.5934F, 0.2829F}), widened({0.4032F, 0.2488F}), widened({0.2227F, 0.4340F}), widened({0.1829F, 0.1799F})};
        const std::array provia{widened({0.2786F, 0.1257F, 0.3480F}), widened({0.1448F, 0.2003F}), widened({0.0516F, 0.1250F}), widened({0.0518F, 0.3089F})};
        // Decimal stock values from tests/dir/reference/curves.json. Panel
        // writes above deliberately retain their historical float rounding.
        const std::array portraStock{Values{0.5159, 0.5934, 0.2829}, Values{0.4032, 0.2488}, Values{0.2227, 0.4340}, Values{0.1829, 0.1799}};
        const std::array proviaStock{Values{0.2786, 0.1257, 0.3480}, Values{0.1448, 0.2003}, Values{0.0516, 0.1250}, Values{0.0518, 0.3089}};
        bool distinguishedStock = false;
        const auto uncreated = [&] {
            auto* effect = host.create_effect();
            host.set_value(effect, "GrainActive", {0});
            host.set_value(effect, "SpectralUpsampling", {1});
            host.set_value(effect, "CameraFilmFormatMm", {36.0});
            return effect;
        };
        const auto create = [&](OfxImageEffectHandle effect) {
            require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create independent restore instance");
            lifecycle.created(effect);
            configure(host, effect, test, device);
        };
        const auto make = [&] {
            auto* effect = uncreated();
            create(effect);
            return effect;
        };
        const auto notify = [&](OfxImageEffectHandle effect, const char* reason, const char* name) {
            return lifecycle.call(kOfxActionInstanceChanged, effect, host.change_args({reason, kOfxTypeParameter, name}));
        };
        for (const bool slide : {false, true}) {
            const char* film = slide ? "fujifilm_provia_100f" : "kodak_portra_400";
            const char* route = slide ? "PositiveDirectScan" : "NegativeDirectScan";
            for (const bool omitted : {false, true}) {
                for (const char* reason : {kOfxChangeUserEdited, kOfxChangePluginEdited, kOfxChangeTime, "echo"}) {
                    auto* effect = make();
                    auto* oracle = make();
                    for (auto* graded : {effect, oracle}) {
                        host.set_value(graded, "FilmProfileKey", {std::string(film)});
                        host.set_value(graded, "ScanRoute", {std::string(route)});
                    }
                    const Values explicitRgb{slide ? 0.341 : 0.2, 0.324, 0.273};
                    if (!omitted) {
                        host.set_value(effect, names[0], explicitRgb);
                    }
                    const bool stockWrite = std::string_view(reason) == kOfxChangeUserEdited ||
                                            std::string_view(reason) == kOfxChangePluginEdited;
                    auto predicted = stockWrite && slide ? provia : portra;
                    if (!stockWrite && !omitted) {
                        predicted[0] = explicitRgb;
                    }
                    host.clear_calls();
                    if (std::string_view(reason) == "echo") {
                        bool echoed = false;
                        host.reenter_next("set_int/OfxParamPropEnabled", [&] {
                            echoed = true;
                            require(notify(effect, kOfxChangePluginEdited, "FilmProfileKey") == kOfxStatReplyDefault,
                                    "guarded stock echo succeeded");
                        });
                        require(notify(effect, kOfxChangeTime, "FilmProfileKey") == kOfxStatReplyDefault && echoed,
                                "restore reaches a real echo");
                    } else {
                        require(notify(effect, reason, "FilmProfileKey") == kOfxStatReplyDefault, "restore film notice");
                    }
                    std::size_t writes = 0;
                    for (const auto& entry : host.calls()) {
                        if (entry.operation == "param_set" && !entry.values.empty()) {
                            require(stockWrite && writes < names.size() && entry.target == names[writes] &&
                                        entry.values == predicted[writes] && entry.status == kOfxStatOK,
                                    "restore panel setter has the predicted order and value");
                            ++writes;
                        }
                    }
                    require(writes == (stockWrite ? names.size() : 0) &&
                                host.value(effect, "ScanRoute") == Values{std::string(route)},
                            "exact restore setters preserve the literal matching route");
                    for (std::size_t index = 0; index < names.size(); ++index) {
                        require(host.value(effect, names[index]) == predicted[index], "restore retains the last actual assignment");
                        host.set_value(oracle, names[index], predicted[index]);
                    }
                    host.set_value(effect, "CouplersGammaUseStock", {0});
                    host.set_value(oracle, "CouplersGammaUseStock", {0});
                    const auto first = run_pass(driver, lifecycle, host, effect, test, {source}, device);
                    require(std::ranges::none_of(host.calls(), [](const auto& entry) {
                                return entry.operation == "param_get" || (entry.operation == "param_set" && !entry.values.empty());
                            }),
                            "first restored frame uses only its timed reads and makes no panel writes");
                    require(first == run_pass(driver, lifecycle, host, oracle, test, {source}, device),
                            "first picture matches the independently predicted silent grade");
                    require(lifecycle.destroy(effect) == kOfxStatOK && lifecycle.destroy(oracle) == kOfxStatOK,
                            "release both restore instances");
                }
            }
        }
        for (const char* reason : {kOfxChangeUserEdited, kOfxChangePluginEdited, kOfxChangeTime}) {
            const bool mayWrite = std::string_view(reason) != kOfxChangeTime;
            for (const bool slide : {false, true}) {
                const auto* film = slide ? "fujifilm_provia_100f" : "kodak_ektar_100";
                const auto* direct = slide ? "PositiveDirectScan" : "NegativeDirectScan";
                const auto* print = slide ? "PositivePrintScan" : "NegativePrintScan";
                for (const std::string_view stored : {"NegativeDirectScan", "NegativePrintScan", "PositiveDirectScan", "PositivePrintScan"}) {
                    const bool writesRoute = mayWrite && (stored.starts_with("Positive") != slide);
                    const auto predicted = writesRoute ? std::string_view(slide ? direct : print) : stored;
                    const bool executesPrint = predicted.ends_with("PrintScan");
                    auto* effect = make();
                    auto* oracle = make();
                    host.set_value(effect, "ScanRoute", {std::string(stored)});
                    host.set_value(effect, "CouplersGammaUseStock", {0});
                    host.set_value(effect, "FilmProfileKey", {std::string(film)});
                    host.clear_calls();
                    require(notify(effect, reason, "FilmProfileKey") == kOfxStatReplyDefault, "film-only route notice");
                    std::size_t count = 0;
                    for (const auto& entry : host.calls()) {
                        if (entry.operation == "param_set" && !entry.values.empty()) {
                            require(writesRoute && entry.target == "ScanRoute" && entry.values == Values{std::string(predicted)} &&
                                        entry.status == kOfxStatOK,
                                    "only the predicted polarity correction writes a value");
                            ++count;
                        }
                    }
                    require(count == static_cast<std::size_t>(writesRoute) && host.value(effect, "ScanRoute") == Values{std::string(predicted)},
                            "the literal route agrees with the predicted last setter");
                    const auto first = run_pass(driver, lifecycle, host, effect, test, {source}, device);
                    const auto reads = host.parameter_reads();
                    require((std::ranges::find(reads, "PrintPreflash", &ofx_test::InstanceParameterRead::name) != reads.end()) == executesPrint,
                            "the first frame executes the predicted Print or Direct route");
                    host.set_value(oracle, "FilmProfileKey", {std::string(film)});
                    host.set_value(oracle, "CouplersGammaUseStock", {0});
                    host.set_value(oracle, "ScanRoute", {std::string(executesPrint ? print : direct)});
                    require(first == run_pass(driver, lifecycle, host, oracle, test, {source}, device),
                            "the first route picture matches an independent instance without resetting the tested route");
                    require(lifecycle.destroy(effect) == kOfxStatOK && lifecycle.destroy(oracle) == kOfxStatOK,
                            "release film-only route instances");
                }
            }
        }

        constexpr auto kPortra = "kodak_portra_400";
        constexpr auto kProvia = "fujifilm_provia_100f";
        constexpr auto kNegativeDirect = "NegativeDirectScan";
        constexpr auto kNegativePrint = "NegativePrintScan";
        constexpr auto kPositiveDirect = "PositiveDirectScan";
        constexpr auto kPositivePrint = "PositivePrintScan";
        constexpr auto kFilm = "FilmProfileKey";
        constexpr auto kRoute = "ScanRoute";
        constexpr auto kUseStock = "CouplersGammaUseStock";
        constexpr auto kFormatMm = "CameraFilmFormatMm";
        using Strengths = std::array<Values, 4>;
        using Assignments = std::vector<std::pair<std::string_view, Values>>;
        struct Write {
            std::string_view name;
            Values values;
            OfxStatus status = kOfxStatOK;
        };
        struct Grade {
            const char* film;
            const char* route;
            int stock;
            Strengths strengths;
            double formatMm = 36.0;
        };
        struct Notice {
            const char* name;
            const char* reason;
            std::vector<Write> writes;
            OfxStatus status = kOfxStatReplyDefault;
            std::string_view lastProperty = "";
        };
        struct RestoreStep {
            const char* label;
            Grade grade;
            Assignments assignments;
            std::optional<Notice> notice = std::nullopt;
        };
        const auto assign = [&](OfxImageEffectHandle effect, const Assignments& assignments) {
            for (const auto& [name, values] : assignments) {
                host.set_value(effect, name, values);
            }
        };
        const auto stockWrites = [&](const Strengths& strengths) {
            std::vector<Write> writes;
            writes.reserve(names.size());
            for (std::size_t lane = 0; lane < names.size(); ++lane) {
                writes.push_back({names[lane], strengths[lane]});
            }
            return writes;
        };
        auto portraSaved = portra;
        portraSaved[0] = {0.2, 0.324, 0.273};
        auto proviaSaved = portra;
        proviaSaved[0] = {0.341, 0.324, 0.273};
        auto mismatchWrites = stockWrites(provia);
        mismatchWrites.insert(mismatchWrites.begin(), {kRoute, {std::string(kPositiveDirect)}});
        const auto start = [&](const Assignments& assignments) {
            auto* effect = uncreated();
            assign(effect, assignments);
            host.clear_calls();
            create(effect);
            require(std::ranges::none_of(host.calls(), [](const auto& entry) {
                        return entry.operation == "param_set" && !entry.values.empty();
                    }),
                    "creating with saved controls does not write their values");
            return effect;
        };
        const auto checkpoint = [&](OfxImageEffectHandle effect, const RestoreStep& step) {
            assign(effect, step.assignments);
            host.clear_calls();
            std::span<const Write> writes;
            if (step.notice) {
                const auto& notice = *step.notice;
                writes = notice.writes;
                require(notify(effect, notice.reason, notice.name) == notice.status, std::string(step.label) + " notice status");
                if (notice.status != kOfxStatReplyDefault) {
                    require(!host.calls().empty() && host.calls().back().status == notice.status &&
                                (notice.lastProperty.empty() || host.calls().back().property == notice.lastProperty),
                            std::string(step.label) + " the edit ends at the refused operation");
                }
            }
            std::size_t next = 0;
            for (const auto& entry : host.calls()) {
                if (entry.operation == "param_set" && !entry.values.empty()) {
                    require(next < writes.size(), std::string(step.label) + " unexpected panel setter");
                    const auto& expected = writes[next++];
                    require(entry.target == expected.name && entry.values == expected.values && entry.status == expected.status,
                            std::string(step.label) + " panel setter order, value and status");
                }
            }
            const auto& grade = step.grade;
            require(next == writes.size() && host.value(effect, kFilm) == Values{std::string(grade.film)} &&
                        host.value(effect, kRoute) == Values{std::string(grade.route)} && host.value(effect, kUseStock) == Values{grade.stock} &&
                        host.value(effect, kFormatMm) == Values{grade.formatMm},
                    std::string(step.label) + " predicted storage and setter count");
            for (std::size_t lane = 0; lane < names.size(); ++lane) {
                require(host.value(effect, names[lane]) == grade.strengths[lane], std::string(step.label) + " surviving strength " + names[lane]);
            }
            const auto picture = run_pass(driver, lifecycle, host, effect, test, {source}, device);
            require(std::ranges::none_of(host.calls(), [](const auto& entry) {
                        return (entry.operation == "param_set" && !entry.values.empty()) || entry.operation == "param_get";
                    }),
                    std::string(step.label) + " frame uses only timed reads");
            const auto reads = host.parameter_reads();
            require((std::ranges::find(reads, "PrintPreflash", &ofx_test::InstanceParameterRead::name) != reads.end()) ==
                        std::string_view(grade.route).ends_with("PrintScan"),
                    std::string(step.label) + " executes the predicted route");
            auto* oracle = uncreated();
            assign(oracle, {{kFilm, {std::string(grade.film)}}, {kRoute, {std::string(grade.route)}}, {kUseStock, {0}}, {kFormatMm, {grade.formatMm}}});
            const bool isSlide = std::string_view(grade.film) == kProvia;
            const auto& profileStrengths = isSlide ? proviaStock : portraStock;
            const auto& strengths = grade.stock == 0 ? grade.strengths : profileStrengths;
            for (std::size_t lane = 0; lane < names.size(); ++lane) {
                host.set_value(oracle, names[lane], strengths[lane]);
            }
            create(oracle);
            require(picture == run_pass(driver, lifecycle, host, oracle, test, {source}, device),
                    std::string(step.label) + " first picture matches the independently seeded grade");
            if (grade.stock && !distinguishedStock) {
                const auto& narrowed = isSlide ? provia : portra;
                for (std::size_t lane = 0; lane < names.size(); ++lane) {
                    host.set_value(oracle, names[lane], narrowed[lane]);
                }
                distinguishedStock = picture != run_pass(driver, lifecycle, host, oracle, test, {source}, device);
            }
            require(lifecycle.destroy(oracle) == kOfxStatOK, "release restore checkpoint oracle");
            return picture;
        };
        const auto exercise = [&](const Assignments& beforeCreate, std::initializer_list<RestoreStep> steps) {
            auto* effect = start(beforeCreate);
            for (const auto& step : steps) {
                (void)checkpoint(effect, step);
            }
            require(lifecycle.destroy(effect) == kOfxStatOK, "release ordered restore instance");
        };
        exercise({{kFilm, {std::string(kPortra)}}, {kRoute, {std::string(kNegativeDirect)}}, {kUseStock, {0}}, {names[0], portraSaved[0]}},
                 {{"Portra supplied before create without notice", {kPortra, kNegativeDirect, 0, portraSaved}, {}}});
        exercise({{kFilm, {std::string(kProvia)}}, {kRoute, {std::string(kPositiveDirect)}}},
                 {{"omitted Provia strengths with stock on", {kProvia, kPositiveDirect, 1, portra}, {}},
                  {"stock off reveals omitted Provia startup strengths", {kProvia, kPositiveDirect, 0, portra}, {{kUseStock, {0}}}}});
        exercise({{kFilm, {std::string(kPortra)}}, {kRoute, {std::string(kNegativePrint)}}, {names[0], proviaSaved[0]}},
                 {{"mismatched film notice corrects route and supersedes custom RGB", {kProvia, kPositiveDirect, 1, provia}, {{kFilm, {std::string(kProvia)}}}, Notice{kFilm, kOfxChangePluginEdited, mismatchWrites}},
                  {"first settled frame after the host's final route assignment", {kProvia, kPositivePrint, 0, provia}, {{kRoute, {std::string(kPositivePrint)}}, {kUseStock, {0}}}}});
        exercise({{kFilm, {std::string(kPortra)}}, {kRoute, {std::string(kNegativeDirect)}}},
                 {{"first interrupted frame after notice and before the saved strengths arrive", {kPortra, kNegativeDirect, 1, portra}, {}, Notice{kFilm, kOfxChangeUserEdited, stockWrites(portra)}},
                  {"first settled frame after the host's final strength assignment", {kPortra, kNegativeDirect, 0, portraSaved}, {{names[0], portraSaved[0]}, {kUseStock, {0}}}}});
        exercise({{kFilm, {std::string(kProvia)}}, {kRoute, {std::string(kPositiveDirect)}}, {kUseStock, {0}}, {names[0], proviaSaved[0]}},
                 {{"first frame before a late notice", {kProvia, kPositiveDirect, 0, proviaSaved}, {}},
                  {"late film notice supersedes the earlier custom RGB", {kProvia, kPositiveDirect, 1, provia}, {{kUseStock, {1}}}, Notice{kFilm, kOfxChangeUserEdited, stockWrites(provia)}},
                  {"stock off reveals the late notice's stored strengths", {kProvia, kPositiveDirect, 0, provia}, {{kUseStock, {0}}}}});

        const Strengths faultGrade{Values{0.1, 0.2, 0.3}, Values{0.6, 0.7}, Values{0.6, 0.7}, Values{0.6, 0.7}};
        for (const bool store : {false, true}) {
            auto* effect = start({{kFilm, {std::string(kProvia)}}, {kRoute, {std::string(kPositivePrint)}}, {names[0], faultGrade[0]}, {names[1], faultGrade[1]}, {names[2], faultGrade[2]}, {names[3], faultGrade[3]}});
            const auto fault = "param_set/" + std::string(names[1]);
            if (store) {
                host.store_then_fail_next(fault, kOfxStatErrMemory);
            } else {
                host.fail_next(fault, kOfxStatErrMemory);
            }
            auto surviving = faultGrade;
            surviving[0] = provia[0];
            if (store) {
                surviving[1] = provia[1];
            }
            const auto stockPicture = checkpoint(effect, {store ? "stock-on frame after a setter stores then fails" : "stock-on frame after a setter fails before storage", {kProvia, kPositivePrint, 1, surviving}, {}, Notice{kUseStock, kOfxChangePluginEdited, {{names[0], provia[0]}, {names[1], provia[1], kOfxStatErrMemory}}, kOfxStatErrMemory}});
            const auto revealed = checkpoint(effect, {"stock-off frame reveals just the surviving setter prefix", {kProvia, kPositivePrint, 0, surviving}, {{kUseStock, {0}}}});
            require(stockPicture != revealed, "the partial custom group is distinguishable from the stock-on picture");
            require(lifecycle.destroy(effect) == kOfxStatOK, "release partial strength restore instance");
        }
        {
            auto* effect = start({{kFilm, {std::string(kProvia)}}, {kRoute, {std::string(kPositiveDirect)}}, {kFormatMm, {44.0}}});
            bool reachedUi = false;
            host.reenter_next("set_int/OfxParamPropEnabled", [&] {
                reachedUi = true;
                require(host.value(effect, kFormatMm) == Values{36.0}, "format assignment preceded the late UI fault");
            });
            host.fail_next("set_int/OfxParamPropEnabled", kOfxStatErrMemory);
            (void)checkpoint(effect, {"first frame after the required UI update fails", {kProvia, kPositiveDirect, 1, portra}, {{"CameraFilmFormatPreset", {2}}}, Notice{"CameraFilmFormatPreset", kOfxChangeUserEdited, {{kFormatMm, {36.0}}}, kOfxStatErrMemory, kOfxParamPropEnabled}});
            require(reachedUi, "late UI fault reached after the format setter");
            require(lifecycle.destroy(effect) == kOfxStatOK, "release late UI restore instance");
        }
        device.release_images();
        require(distinguishedStock, "first-frame comparison must detect stock narrowed to panel precision");
        std::puts("First restored pictures matched all 16 independent grades, including omitted RGB and guarded echoes");
        std::puts("Twenty-four film-only notices matched the predicted route writes, route and first picture");
        std::puts("Ordered, interrupted and refused restores matched independently predicted storage and first pictures");
    }

    void check_full_resolution_drag(const CudaDriver& driver, Lifecycle& lifecycle, InstanceHost& host, DeviceBuffers& device, [[maybe_unused]] const std::filesystem::path& trace) {
        constexpr Case test{"full-resolution-drag", "negative-direct", "NegativeDirectScan", 1, 4, 3840, 2160, 0, 37.25};
        constexpr std::array printTones{-0.125, 0.25};
        const auto source = initial_source(test);
        const auto bytes = source.size() * sizeof(float);
        require_cuda(cudaMalloc(&device.source, bytes), "allocate full resolution source");
        require_cuda(cudaMalloc(&device.destination, bytes), "allocate full resolution output");
        const auto make = [&] {
            auto* effect = host.create_effect();
            author_parameters(host, effect, test);
            host.set_value(effect, "ScannerUnsharpMask", {0.6, 0.2});
            require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create drag frame instance");
            lifecycle.created(effect);
            configure(host, effect, test, device);
            return effect;
        };
        auto* moving = make();
        auto* oracle = make();
        std::pair<std::size_t, std::size_t> panelCalls{};
        // Portra Direct with stock DIR, halation off, zero highlight boost and grain off.
        const std::set<std::string_view> expectedControls{
            "HalationActive",
            "HalationHighlightBoostEv",
            "CameraFilmFormatMm",
            "FilmProfileKey",
            "PrintProfileKey",
            "ScanRoute",
            "SpectralUpsampling",
            "ReferenceIlluminant",
            "EnlargerIlluminant",
            "FilmGammaFactor",
            "PrintGammaFactor",
            "CameraDiffusionEnabled",
            "CameraDiffusionFamily",
            "CameraDiffusionStrength",
            "CameraDiffusionSpatialScale",
            "CameraDiffusionHaloWarmth",
            "CameraDiffusionCoreIntensity",
            "CameraDiffusionCoreSize",
            "CameraDiffusionHaloIntensity",
            "CameraDiffusionHaloSize",
            "CameraDiffusionBloomIntensity",
            "CameraDiffusionBloomSize",
            "PrintDiffusionEnabled",
            "PrintDiffusionFamily",
            "PrintDiffusionStrength",
            "PrintDiffusionSpatialScale",
            "PrintDiffusionHaloWarmth",
            "PrintDiffusionCoreIntensity",
            "PrintDiffusionCoreSize",
            "PrintDiffusionHaloIntensity",
            "PrintDiffusionHaloSize",
            "PrintDiffusionBloomIntensity",
            "PrintDiffusionBloomSize",
            "PrintExposure",
            "PrintExposureCompensation",
            "EnlargerY",
            "EnlargerM",
            "EnlargerC",
            "PrintShadowCompensationFactor",
            "PrintShadowCompensationDensity",
            "PrintShadowCompensationTransition",
            "GlareActive",
            "GlarePercent",
            "GlareRoughness",
            "GlareBlurSigmaPx",
            "InputColorSpace",
            "InputCctfDecoding",
            "InputCompression",
            "Hanatos2025AdaptationWindow",
            "Hanatos2025AdaptationSurface",
            "Exposure",
            "CameraAutoExposure",
            "CameraMeteringMethod",
            "GrainActive",
            "GrainPreset",
            "GrainSublayersActive",
            "GrainAmplitude",
            "GrainBlur",
            "GrainSharpness",
            "GrainChroma",
            "GrainTexture",
            "GrainParticleAreaUm2",
            "GrainSizeMixScale",
            "GrainSizeMixWeight",
            "GrainSizeMixWeightMid",
            "GrainBlurDyeCloudsUm",
            "GrainParticleScale",
            "GrainParticleScaleLayers",
            "GrainDensityMin",
            "GrainUniformity",
            "GrainClumpTemporalMix",
            "GrainClumpMorphPeriodSec",
            "GrainMicroStructure",
            "GrainDebugView",
            "GrainModel",
            "FilmDustAmount",
            "GateDustAmount",
            "FilmScratchAmount",
            "GateScratchAmount",
            "GateWeaveAmount",
            "CouplersActive",
            "CouplersGammaUseStock",
            "CouplersAmount",
            "CouplersInhibitionSameLayer",
            "CouplersInhibitionInterlayer",
            "CouplersDiffusionSizeUm",
            "CouplersLangmuirDonorKRgb",
            "CouplersDiffusionTailWeight",
            "CouplersDiffusionTailUm",
            "ScannerLensBlurSigmaPx",
            "ScannerUnsharpMask",
            "ScannerBlackCorrection",
            "ScannerWhiteCorrection",
            "ScannerBlackLevel",
            "ScannerWhiteLevel",
            "OutputColorSpace",
            "OutputCctfEncoding",
            "ClipOutput",
            "OutputGamutCompression",
            "NegativePush",
        };
        struct DragControls {
            double amount = 1.0;
            double exposure = 0.0;
            double stops = 0.0;
            bool linked = false;
            bool print = false;
        };
        const auto interactive = [&](bool enabled) {
            host.set_property(host.action_args(), kOfxImageEffectPropInteractiveRenderStatus, {static_cast<int>(enabled)});
            host.set_property(host.action_args(), kOfxImageEffectPropRenderQualityDraft, {static_cast<int>(enabled)});
        };
        const auto still = [&] {
            interactive(false);
            return run_pass(driver, lifecycle, host, oracle, test, {source}, device);
        };
        const auto drag = [&](DragControls grade, const std::vector<InstanceValue>& unsharp) {
            interactive(true);
#if JUICER_DIAGNOSTICS_COMPILED
            const auto begin = std::filesystem::file_size(trace);
#endif
            auto words = run_pass(driver, lifecycle, host, moving, test, {source}, device);
#if JUICER_DIAGNOSTICS_COMPILED
            const auto receipt = read_render_receipt(trace, begin);
            require(receipt.submissions == 1 && receipt.status == FJ_STATUS_SUCCESS,
                    "each drag request has exactly one successful native submission");
#endif
            const auto reads = host.parameter_reads();
            const auto [panelBegin, panelEnd] = std::exchange(panelCalls, {});
            auto remaining = expectedControls;
            if (grade.stops != 0.0) {
                remaining.insert("LinkCameraExposureToPush");
            }
            if (grade.print) {
                remaining.insert(ofx_test::kPrintToneParameters.begin(), ofx_test::kPrintToneParameters.end());
                remaining.insert(kPreflashParameters.begin(), kPreflashParameters.end());
            }
            std::size_t previousOrder = 0;
            std::string_view previousName;
            for (const auto& sample : reads) {
                if (!sample.time && sample.order >= panelBegin && sample.order < panelEnd) {
                    continue;
                }
                require(sample.time == test.time && sample.status == kOfxStatOK,
                        "drag getter must succeed at the requested subframe: " + sample.name);
                require(remaining.erase(sample.name) == 1, "unexpected or repeated drag getter: " + sample.name);
                require(previousName.empty() || sample.order > previousOrder, "drag getter order");
                if (sample.name == "CouplersAmount") {
                    require(sample.values == std::vector<InstanceValue>{grade.amount}, "drag sampled DIR amount");
                } else if (sample.name == "Exposure") {
                    require(sample.values == std::vector<InstanceValue>{grade.exposure}, "drag sampled the expected Exposure");
                } else if (sample.name == "ScanRoute") {
                    require(sample.values == std::vector<InstanceValue>{std::string(grade.print ? "NegativePrintScan" : test.route)},
                            "drag sampled the expected route");
                } else if (sample.name == ofx_test::kPrintToneParameters[0]) {
                    require(previousName == "PrintGammaFactor" && sample.values == std::vector<InstanceValue>{printTones[0]},
                            "drag sampled Print shadow compression after Print gamma");
                } else if (sample.name == ofx_test::kPrintToneParameters[1]) {
                    require(previousName == ofx_test::kPrintToneParameters[0] && sample.values == std::vector<InstanceValue>{printTones[1]},
                            "drag sampled Print highlight compression after shadow compression");
                } else if (sample.name == "ScannerUnsharpMask") {
                    require(sample.values == unsharp, "drag sampled the expected unsharp tuple");
                } else if (sample.name == "NegativePush") {
                    require(previousName == "OutputGamutCompression" && sample.values == std::vector<InstanceValue>{grade.stops},
                            "drag sampled development after ordinary controls");
                } else if (sample.name == "LinkCameraExposureToPush") {
                    require(previousName == "NegativePush" &&
                                sample.values == std::vector<InstanceValue>{static_cast<int>(grade.linked)},
                            "drag sampled timed Boolean immediately after development");
                } else if (sample.name == "PrintPreflash") {
                    require(previousName == (grade.stops != 0.0 ? "LinkCameraExposureToPush" : "NegativePush"),
                            "drag sampled preflash after the applicable processing controls");
                }
                previousOrder = sample.order;
                previousName = sample.name;
            }
            if (!remaining.empty()) {
                throw std::runtime_error("missing drag getter: " + std::string(*remaining.begin()));
            }
            if (grade.print) {
                require_timed_preflash(host, test.time, kPreflashAt20);
                require(previousName == "PrintPreflashC", "drag completed its read with Print preflash");
            }
            return words;
        };
        for (const double amount : {1., 1.2, 1.8, 2., 1.}) {
            host.set_value(oracle, "CouplersAmount", {amount});
            host.set_value(moving, "CouplersAmount", {0.});
            host.set_timed_double(moving, "CouplersAmount", {.time = test.time, .value = amount});
            const auto ordinary = still();
            require(ordinary == drag({.amount = amount}, {0.6, 0.2}), "full-resolution DIR drag and settled frame differ");
        }
        for (const double exposure : {0.0, 0.125, 0.5, 0.875, 0.0}) {
            host.set_value(oracle, "Exposure", {exposure});
            host.set_value(moving, "Exposure", {-1.0});
            host.set_timed_double(moving, "Exposure", {.time = test.time, .value = exposure});
            const auto ordinary = still();
            const auto dragged = drag({.exposure = exposure}, {0.6, 0.2});
            require(ordinary == dragged, "interactive draft request must match the full-resolution ordinary frame");
        }
        OfxStatus editStatus = kOfxStatFailed;
        {
            host.reenter_next("param_get_time/Exposure", [&] {
                // Exposure has already been returned by the host. A later vector in
                // this same reading sees the edit from the other thread.
                const std::jthread edit([&] {
                    host.set_timed_double(moving, "Exposure", {.time = test.time, .value = 0.875});
                    host.set_value(moving, "ScannerUnsharpMask", {0.9, 0.4});
                    auto* args = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "ScannerUnsharpMask"});
                    const auto begin = host.calls().size();
                    editStatus = lifecycle.call(kOfxActionInstanceChanged, moving, args);
                    panelCalls = {begin, host.calls().size()};
                });
            });
            const auto crossed = drag({.exposure = 0.0}, {0.9, 0.4});
            require(editStatus == kOfxStatReplyDefault, "the cross-thread edit ran during the reading");
            host.set_value(oracle, "ScannerUnsharpMask", {0.9, 0.4});
            require(crossed == still(),
                    "the crossing frame uses the early exposure and later unsharp values exactly");
            host.set_value(oracle, "Exposure", {0.875});
            const auto settled = drag({.exposure = 0.875}, {0.9, 0.4});
            require(settled != crossed && settled == still(),
                    "the next settled frame uses both edited values exactly");
        }
        for (const double stops : {-2.0, -0.75, -0.0, 0.25, 1.5, 2.0, 0.0}) {
            host.set_timed_double(moving, "NegativePush", {.time = test.time, .value = stops});
            host.set_timed_value(moving, "LinkCameraExposureToPush", test.time, {1});
            host.set_value(oracle, "NegativePush", {stops});
            host.set_value(oracle, "Exposure", {0.875 - stops});
            const auto dragged = drag({.exposure = 0.875, .stops = stops, .linked = true}, {0.9, 0.4});
            require(dragged == still(),
                    "each Push/Pull drag request matches its full-resolution manual equivalent");
        }
        {
            host.set_timed_double(moving, "NegativePush", {.time = test.time, .value = 1.0});
            host.reenter_next("param_get_time/NegativePush", [&] {
                host.set_timed_double(moving, "NegativePush", {.time = test.time, .value = 1.5});
                host.set_timed_value(moving, "LinkCameraExposureToPush", test.time, {0});
            });
            const auto processingCrossed = drag({.exposure = 0.875, .stops = 1.0}, {0.9, 0.4});
            host.set_value(oracle, "Exposure", {0.875});
            host.set_value(oracle, "NegativePush", {1.0});
            require(processingCrossed == still(),
                    "crossing frame keeps sampled stops and reads later Link");
            const auto processingSettled = drag({.exposure = 0.875, .stops = 1.5}, {0.9, 0.4});
            host.set_value(oracle, "NegativePush", {1.5});
            require(processingSettled != processingCrossed && processingSettled == still(),
                    "settled Push/Pull frame uses both settled values");
        }

        for (std::size_t i = 0; i < printTones.size(); ++i) {
            host.set_timed_double(moving, ofx_test::kPrintToneParameters[i], {.time = test.time, .value = printTones[i]});
        }
        for (std::size_t i = 0; i < kPreflashParameters.size(); ++i) {
            host.set_timed_double(moving, kPreflashParameters[i], {.time = test.time, .value = kPreflashAt20[i]});
        }
        host.reenter_next("param_get_time/ScanRoute", [&] {
            // The host has sampled Direct. Later getters see the new stop
            // and Link, while the next request also sees the Print route.
            host.set_value(moving, "ScanRoute", {std::string("NegativePrintScan")});
            host.set_timed_double(moving, "NegativePush", {.time = test.time, .value = 0.75});
            host.set_timed_value(moving, "LinkCameraExposureToPush", test.time, {1});
            auto* args = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "ScanRoute"});
            const auto begin = host.calls().size();
            editStatus = lifecycle.call(kOfxActionInstanceChanged, moving, args);
            panelCalls = {begin, host.calls().size()};
        });
        editStatus = kOfxStatFailed;
        const auto routeCrossed = drag({.exposure = 0.875, .stops = 0.75, .linked = true}, {0.9, 0.4});
        require(editStatus == kOfxStatReplyDefault, "the route notice ran during the timed route getter");
        host.set_value(oracle, "Exposure", {0.125});
        host.set_value(oracle, "NegativePush", {0.75});
        require(routeCrossed == still(), "crossing route frame keeps Direct with the later linked stops");

        const auto routeSettled = drag({.exposure = 0.875, .stops = 0.75, .linked = true, .print = true}, {0.9, 0.4});
        host.set_value(oracle, "ScanRoute", {std::string("NegativePrintScan")});
        for (std::size_t i = 0; i < printTones.size(); ++i) {
            host.set_value(oracle, ofx_test::kPrintToneParameters[i], {printTones[i]});
        }
        const auto withoutPreflash = still();
        for (std::size_t i = 0; i < kPreflashParameters.size(); ++i) {
            host.set_value(oracle, kPreflashParameters[i], {kPreflashAt20[i]});
        }
        require(routeSettled != routeCrossed && routeSettled != withoutPreflash && routeSettled == still(),
                "settled Print route matched its full-resolution manual grade with visible preflash");
        require(lifecycle.destroy(moving) == kOfxStatOK && lifecycle.destroy(oracle) == kOfxStatOK, "destroy drag effects");
        device.release_images();
        std::puts("Five DIR amount requests matched ordinary 3840 by 2160 pictures exactly");
        std::puts("Five drag requests, a crossing edit and its settled frame matched ordinary 3840 by 2160 pictures exactly");
        std::puts("Seven Push/Pull drag requests and the crossing and settled frames matched 3840 by 2160 pictures exactly");
        std::puts("A 3840 by 2160 Direct-to-Print crossing and settled frame matched ordinary grades with observable timed preflash");
    }

    void check_wide_halation(const CudaDriver& driver, Lifecycle& lifecycle, InstanceHost& host, DeviceBuffers& device) {
        constexpr Case test{"wide-halation", "negative-direct", "NegativeDirectScan", 1, 4, 16, 8, 0, 29.25};
        const auto source = initial_source(test);
        const auto bytes = source.size() * sizeof(float);
        require_cuda(cudaMalloc(&device.source, bytes), "allocate wide halation source");
        require_cuda(cudaMalloc(&device.destination, bytes), "allocate wide halation output");
        const auto open = [&] {
            auto* effect = host.create_effect();
            author_parameters(host, effect, test);
            host.set_value(effect, "CameraFilmFormatMm", {8.0});
            host.set_value(effect, "HalationActive", {1});
            host.set_value(effect, "HalationScatterAmount", {0.0});
            host.set_value(effect, "HalationReflectionSource", {1});
            host.set_value(effect, "HalationStrengthRgb", {0.05, 0.0, 0.0});
            host.set_value(effect, "HalationFirstBounceSigmaUm", {600000.0, 65.0, 65.0});
            require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create wide halation");
            lifecycle.created(effect);
            configure(host, effect, test, device);
            return effect;
        };
        auto* effect = open();
        const auto first = run_pass(driver, lifecycle, host, effect, test, {source}, device);
        const auto reads = host.parameter_reads();
        require(std::ranges::count_if(reads, [&](const auto& read) {
                    return read.name == "HalationFirstBounceSigmaUm" && read.time == test.time &&
                           read.values == std::vector<InstanceValue>{600000.0, 65.0, 65.0};
                }) == 1,
                "one timed read of the 1200 px bounce");
        host.set_value(effect, "HalationActive", {0});
        require(first != run_pass(driver, lifecycle, host, effect, test, {source}, device), "wide reflection changes the picture");
        require(lifecycle.destroy(effect) == kOfxStatOK, "close wide halation");
        auto* reopened = open();
        require(first == run_pass(driver, lifecycle, host, reopened, test, {source}, device), "first restored wide picture");
        require(lifecycle.destroy(reopened) == kOfxStatOK, "destroy restored wide halation");
        device.release_images();
    }

    void check_typed_timed_frames(const CudaDriver& driver, Lifecycle& lifecycle, InstanceHost& host, DeviceBuffers& device) {
        using Values = std::vector<InstanceValue>;
        struct Setting {
            const char* name;
            Values initial;
            Values timed;
        };
        const std::array settings{
            Setting{"Exposure", {0.0}, {0.5}},
            Setting{"HalationActive", {1}, {0}},
            Setting{"HalationBounceCount", {1}, {3}},
            Setting{"OutputColorSpace", {0}, {1}},
            Setting{"ScannerUnsharpMask", {0.5, 0.2}, {0.5, 0.8}},
            Setting{"CouplersGammaSameLayerRgb", {0.3, 0.4, 0.5}, {0.3, 0.4, 0.7}},
            Setting{"FilmProfileKey", {std::string("kodak_portra_400")}, {std::string("kodak_ektar_100")}},
        };
        constexpr std::array routes{
            Case{"timed-control-direct", "negative-direct", "NegativeDirectScan", 1, 4, 97, 63, 0, 29.25},
            Case{"timed-control-print", "negative-print", "NegativePrintScan", 1, 4, 97, 63, 0, 29.25},
        };
        for (const auto& test : routes) {
            const auto source = initial_source(test);
            const auto bytes = source.size() * sizeof(float);
            require_cuda(cudaMalloc(&device.source, bytes), "allocate typed timed source");
            require_cuda(cudaMalloc(&device.destination, bytes), "allocate typed timed output");
            const auto make = [&](const Setting& setting, const Values& value) {
                auto* effect = host.create_effect();
                author_parameters(host, effect, test);
                host.set_value(effect, "HalationActive", {1});
                host.set_value(effect, "GrainActive", {0});
                host.set_value(effect, "GlareActive", {0});
                host.set_value(effect, "CouplersGammaUseStock", {0});
                host.set_value(effect, setting.name, value);
                require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create typed timed instance");
                lifecycle.created(effect);
                configure(host, effect, test, device);
                return effect;
            };
            for (const auto& setting : settings) {
                auto* effect = make(setting, setting.initial);
                const auto initial = run_pass(driver, lifecycle, host, effect, test, {source}, device);
                host.set_timed_value(effect, setting.name, test.time, setting.timed);
                const auto changed = run_pass(driver, lifecycle, host, effect, test, {source}, device);
                const auto reads = host.parameter_reads();
                require(std::ranges::count(reads, setting.name, &ofx_test::InstanceParameterRead::name) == 1,
                        std::string("one timed read of ") + setting.name);
                const auto read = std::ranges::find(reads, setting.name, &ofx_test::InstanceParameterRead::name);
                require(read->time == test.time && read->values == setting.timed && read->status == kOfxStatOK &&
                            host.value(effect, setting.name) == setting.initial,
                        std::string("the timed getter used its own settings for ") + setting.name);
                auto* oracle = make(setting, setting.timed);
                require(changed != initial && changed == run_pass(driver, lifecycle, host, oracle, test, {source}, device),
                        std::string("timed edit matches a fresh frame for ") + setting.name);
                host.set_timed_value(effect, setting.name, test.time, setting.initial);
                require(initial == run_pass(driver, lifecycle, host, effect, test, {source}, device),
                        std::string("timed return matches the preceding grade for ") + setting.name);
                require(lifecycle.destroy(effect) == kOfxStatOK && lifecycle.destroy(oracle) == kOfxStatOK,
                        "destroy typed timed instances");
            }
            device.release_images();
        }
        std::puts("All seven timed control types matched independently seeded Direct and Print frames and returned exactly");
    }

    std::vector<std::vector<std::uint32_t>> dir_comparison_frames(const std::filesystem::path& path, const CudaDriver& driver, bool linked) {
        constexpr std::array ramps{
            Case{"ektar-direct", "negative-direct", "NegativeDirectScan", 1, 4, 512, 16, 0, 18.25},
            Case{"ektar-print", "negative-print", "NegativePrintScan", 1, 4, 512, 16, 0, 18.25},
            Case{"provia-direct", "positive-direct", "PositiveDirectScan", 1, 4, 512, 16, 0, 18.25},
            Case{"provia-print", "positive-print", "PositivePrintScan", 1, 4, 512, 16, 0, 18.25},
        };
        constexpr std::array amounts{1.0, 1.14, 1.15, 1.16, 1.19, 1.20, 1.21, 1.0};
        constexpr std::array extraRamps{
            Case{"50d-print", "negative-print", "NegativePrintScan", 1, 4, 512, 16, 0, 18.25},
            Case{"verita-direct", "negative-direct", "NegativeDirectScan", 1, 4, 512, 16, 0, 18.25},
        };
        std::vector cases(ramps.begin(), ramps.end());
        if (linked) {
            cases.insert(cases.end(), extraRamps.begin(), extraRamps.end());
        }
        const Module module(path);
        InstanceHost host;
        Lifecycle lifecycle(check_discovery(module, path, "com.juicer.Juicer"), host);
        require(lifecycle.load() == kOfxStatOK, "load unpushed DIR module");
        require(lifecycle.call(kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args()) == kOfxStatOK,
                "describe unpushed DIR module");
        DeviceBuffers device;
        require_cuda(cudaStreamCreateWithFlags(&device.stream, cudaStreamNonBlocking), "create unpushed DIR stream");
        std::vector<std::vector<std::uint32_t>> frames;
        for (const auto& test : cases) {
            const bool positive = std::string_view(test.route).starts_with("Positive");
            const std::string_view id(test.id);
            auto* effect = host.create_effect();
            const auto* stock = positive ? "fujifilm_provia_100f" : "kodak_ektar_100";
            if (id.starts_with("50d")) {
                stock = "kodak_vision3_50d";
            } else if (id.starts_with("verita")) {
                stock = "kodak_verita_200d";
            }
            host.set_value(effect, "FilmProfileKey", {std::string(stock)});
            host.set_value(effect, "PrintProfileKey", {std::string("kodak_2383")});
            host.set_value(effect, "ScanRoute", {std::string(test.route)});
            host.set_value(effect, "CameraAutoExposure", {0});
            host.set_value(effect, "GrainActive", {0});
            host.set_value(effect, "GlareActive", {0});
            if (linked) {
                host.set_value(effect, "NegativePush", {2.0});
                host.set_value(effect, "LinkCameraExposureToPush", {1});
                host.set_value(effect, "CouplersGammaUseStock", {1});
            }
            require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create unpushed DIR instance");
            lifecycle.created(effect);
            auto source = initial_source(test);
            const auto components = static_cast<std::size_t>(test.components);
            const auto pitch = static_cast<std::size_t>(test.width) * components + kPitchPadding;
            for (int row = 0; row < test.height; ++row) {
                for (int column = 0; column < test.width; ++column) {
                    const float level = std::exp2(-9.0F + 13.0F * static_cast<float>(column) / static_cast<float>(test.width - 1));
                    const float color = row < test.height / 2 ? 1.0F : 0.6F;
                    const auto pixel = static_cast<std::size_t>(row) * pitch + static_cast<std::size_t>(column) * components;
                    source[pixel] = level * color;
                    source[pixel + 1] = level;
                    source[pixel + 2] = level / color;
                }
            }
            const auto bytes = source.size() * sizeof(float);
            require_cuda(cudaMalloc(&device.source, bytes), "allocate unpushed DIR source");
            require_cuda(cudaMalloc(&device.destination, bytes), "allocate unpushed DIR output");
            configure(host, effect, test, device);
            const auto start = frames.size();
            for (const double amount : amounts) {
                host.set_value(effect, "CouplersAmount", {amount});
                if (linked && id == "provia-direct") {
                    host.set_value(effect, "CouplersInhibitionSameLayer", {amount});
                    host.set_value(effect, "CouplersInhibitionInterlayer", {amount});
                }
                auto* args = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "CouplersAmount"});
                require(lifecycle.call(kOfxActionInstanceChanged, effect, args) == kOfxStatReplyDefault, "edit unpushed DIR amount");
                require(host.value(effect, "ScanRoute") == std::vector<InstanceValue>{std::string(test.route)}, "preserve comparison route");
                frames.push_back(run_pass(driver, lifecycle, host, effect, test, {source}, device));
            }
            require(frames[start] == frames.back(), std::string(test.id) + " return to DIR defaults");
            require(std::ranges::any_of(std::span(frames).subspan(start + 1, amounts.size() - 2), [&](const auto& stress) {
                        return stress != frames[start];
                    }),
                    std::string(test.id) + " responds to DIR stress");
            require(lifecycle.destroy(effect) == kOfxStatOK, "destroy unpushed DIR instance");
            device.release_images();
            std::printf("%s: %zu %s DIR grades at %s returned to the default picture\n",
                        test.id,
                        amounts.size(),
                        linked ? "linked +2" : "unpushed",
                        path.string().c_str());
        }
        device.close();
        require(lifecycle.unload() == kOfxStatOK, "unload unpushed DIR module");
        return frames;
    }

    int compare_dir(const std::filesystem::path& parent, const std::filesystem::path& candidate, bool linked) {
        const CudaDriver driver;
        driver.check(driver.init(0), "initialize CUDA for DIR comparison");
        CUcontext original = nullptr;
        driver.check(driver.getCurrent(&original), "read original CUDA context");
        const ContextRestore restore(driver, original);
        require_cuda(cudaSetDevice(0), "select DIR comparison device");
        const auto baseline = dir_comparison_frames(parent, driver, linked);
        const auto proposed = dir_comparison_frames(candidate, driver, linked);
        require(baseline.size() == proposed.size(), "DIR comparison frame count");
        for (std::size_t index = 0; index < baseline.size(); ++index) {
            require(baseline[index] == proposed[index], "DIR frame " + std::to_string(index) + " differs from the reference");
        }
        std::printf("All %zu parent and candidate DIR frames matched exactly\n", baseline.size());
        return 0;
    }

    template <typename Edit, typename Render>
    void check_athanor_meter(const Case& test, const Edit& edit, const Render& render) {
        // Portra 400 (D55), linear BT.2020, center-weighted meter, scanner corrections off.
        auto red = initial_source(test);
        const int pitch = test.width * test.components + kPitchPadding;
        for (int row = 0; row < test.height; ++row) {
            for (int column = 0; column < test.width; ++column) {
                const auto pixel = static_cast<std::size_t>(row) * pitch + static_cast<std::size_t>(column) * test.components;
                red[pixel] = 0.25F;
                red[pixel + 1] = 0.0F;
                red[pixel + 2] = 0.0F;
            }
        }

        edit("InputColorSpace", {1});
        edit("InputCompression", {0});
        const auto uncompressed = render(red);
        edit("InputCompression", {1});
        const auto compressed = render(red);
        edit("CameraAutoExposure", {1});
        const auto automatic = render(red);
        edit("CameraAutoExposure", {0});

        // Independent CAT16 + Mitchell reference. A uniform meter targets raw 1,
        // so manual EV = log2(3 / sum(raw)). Compressed raw is
        // (1.2442758, 0.0298475, 0.0545820). Keep compression on for both controls.
        edit("Exposure", {1.1749413});
        const auto expected = render(red);
        edit("Exposure", {1.3662205}); // Scale from the uncompressed table.
        const auto wrongScale = render(red);
        edit("Exposure", {0.0});
        edit("InputColorSpace", {0});

        // run_pass returns finite active words without row padding.
        const auto maxRgbDelta = [&](const auto& a, const auto& b) {
            float delta = 0.0F;
            require(a.size() == b.size() && !a.empty(), "Athanor render dimensions");
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (i % test.components < 3) {
                    delta = std::max(delta, std::abs(std::bit_cast<float>(a[i]) - std::bit_cast<float>(b[i])));
                }
            }
            return delta;
        };
        const float compressionDelta = maxRgbDelta(uncompressed, compressed);
        const float meterError = maxRgbDelta(automatic, expected);
        const float wrongScaleDelta = maxRgbDelta(automatic, wrongScale);
        std::cout << "Athanor max absolute RGB differences: compression=" << compressionDelta
                  << " meter=" << meterError << " wrongScale=" << wrongScaleDelta << '\n';
        require(compressionDelta > 1.0e-3F, "Athanor compression did not change saturated BT.2020 red");
        require(meterError <= 2.0e-5F, "Athanor meter disagrees with compressed reference exposure");
        require(wrongScaleDelta > 1.0e-3F, "Athanor meter cannot distinguish the uncompressed exposure scale");
    }

    void check_late_processing_completion(const CudaDriver& driver, Lifecycle& lifecycle, InstanceHost& host, DeviceBuffers& device) {
        constexpr Case test{"linked-print-completion", "negative-print", "NegativePrintScan", 1, 4, 192, 96, 0, 37.25};
        constexpr double oldExposure = 2.0;
        constexpr double newExposure = 2.0000001;
        static_assert(static_cast<float>(oldExposure) == static_cast<float>(newExposure));
        const auto source = initial_source(test);
        const auto bytes = source.size() * sizeof(float);
        require_cuda(cudaMalloc(&device.source, bytes), "allocate linked Print source");
        require_cuda(cudaMalloc(&device.destination, bytes), "allocate linked Print output");
        const auto make = [&](double exposure, int link) {
            auto* effect = host.create_effect();
            author_parameters(host, effect, test);
            host.set_value(effect, "Exposure", {exposure});
            host.set_value(effect, "NegativePush", {2.0});
            host.set_value(effect, "LinkCameraExposureToPush", {link});
            host.set_value(effect, "GlareActive", {0});
            require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create linked Print completion effect");
            lifecycle.created(effect);
            configure(host, effect, test, device);
            return effect;
        };
        const auto fresh = [&](double exposure) {
            auto* effect = make(exposure - 2.0, 0);
            auto words = run_pass(driver, lifecycle, host, effect, test, {source}, device);
            require(lifecycle.destroy(effect) == kOfxStatOK, "destroy fresh manual Print reference");
            return words;
        };
        const auto oldReference = fresh(oldExposure);
        const auto newReference = fresh(newExposure);
        require(oldReference != newReference, "linked Print collision must have distinct fresh pictures");

        auto* effect = make(0.0, 1);
        host.set_timed_double(effect, "Exposure", {.time = test.time, .value = oldExposure});
        DeviceBuffers successor;
        require_cuda(cudaStreamCreateWithFlags(&successor.stream, cudaStreamNonBlocking), "create successor Print stream");
        require_cuda(cudaMalloc(&successor.source, bytes), "allocate successor Print source");
        require_cuda(cudaMalloc(&successor.destination, bytes), "allocate successor Print output");
        const std::vector<float> canaries(source.size(), kDestinationCanary);
        auto output = canaries;
        PassCompletion completion(device.stream);
        require_cuda(cudaMemcpyAsync(device.source, source.data(), bytes, cudaMemcpyHostToDevice, device.stream), "upload older Print source");
        require_cuda(cudaMemcpyAsync(device.destination, canaries.data(), bytes, cudaMemcpyHostToDevice, device.stream), "seed older Print output");
        require_cuda(cudaStreamSynchronize(device.stream), "complete older Print uploads");
        std::vector<std::uint32_t> newer;
        host.reenter_next(std::string("get_double/") + kOfxImageEffectPropFrameRate, [&] {
            // The older callback owns its admitted Print state and both
            // image leases here. Complete and read back the successor before
            // returning from this one-shot host callback.
            host.set_timed_double(effect, "Exposure", {.time = test.time, .value = newExposure});
            configure(host, effect, test, successor);
            newer = run_pass(driver, lifecycle, host, effect, test, {source}, successor);
        });
        require(lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args()) == kOfxStatOK && !host.callback_error(),
                "older linked Print render completes after the successor");
        require(newer == newReference, "successor linked Print picture matches the fresh manual reference");
        require(host.image_release_count(effect, "Source") == 2 && host.image_release_count(effect, "Output") == 2,
                "both linked Print requests release their acquired images once");
        completion.complete();
        require_cuda(cudaMemcpy(output.data(), device.destination, bytes, cudaMemcpyDeviceToHost), "read older Print output");
        require(canaries_preserved(canaries, output, test) &&
                    std::ranges::equal(active_pixels(output, test), oldReference, {}, [](float value) {
                        return std::bit_cast<std::uint32_t>(value);
                    }),
                "older linked Print picture matches its own fresh manual reference");
        configure(host, effect, test, device);
        require(run_pass(driver, lifecycle, host, effect, test, {source}, device) == newReference,
                "settled linked Print picture returns to the newer fresh reference");
        require(lifecycle.destroy(effect) == kOfxStatOK, "destroy linked Print completion effect");
        device.release_images();
        std::puts("An admitted linked Print frame finished after its successor, and both pictures and the settled frame matched distinct fresh references");
    }

    struct ControlTestInputs {
        std::filesystem::path module;
        std::filesystem::path artifacts;
        std::filesystem::path colourFixture{};
    };

    // Each settled control is a new effect restored before create. The moving
    // instance has different current values and gets no change notifications.
    void check_dir_controls(const CudaDriver& driver, Lifecycle& lifecycle, InstanceHost& host, DeviceBuffers& device, [[maybe_unused]] const std::filesystem::path& trace) {
        using Values = std::vector<InstanceValue>;
        using Grade = std::map<std::string, Values>;
        constexpr double kMaximum = std::numeric_limits<float>::max();
        struct Range {
            const char* name;
            unsigned lanes;
            double low;
            double high;
        };
        for (auto test : kOrdinaryCases) {
            const bool slide = std::string_view(test.route).starts_with("Positive");
            const auto* k = slide ? "CouplersLangmuirReceiverKRgb" : "CouplersLangmuirDonorKRgb";
            const std::array ranges{
                Range{"FilmGammaFactor", 1, 0.05, 4.}, Range{"CameraFilmFormatMm", 1, 8., 120.}, Range{"CouplersAmount", 1, 0., 2.}, Range{"CouplersInhibitionSameLayer", 1, 0., 2.}, Range{"CouplersInhibitionInterlayer", 1, 0., 2.}, Range{"CouplersDiffusionSizeUm", 1, 0., 200.}, Range{"CouplersDiffusionTailWeight", 1, 0., 1.}, Range{"CouplersDiffusionTailUm", 1, 0., kMaximum}, Range{"CouplersGammaSameLayerRgb", 3, 0., 4.}, Range{"CouplersGammaInterlayerRToGb", 2, 0., 4.}, Range{"CouplersGammaInterlayerGToRb", 2, 0., 4.}, Range{"CouplersGammaInterlayerBToRg", 2, 0., 4.}, Range{k, 3, 0.1, kMaximum}};
            test.width = 192;
            test.height = 96;
            test.components = 4;
            const auto source = initial_source(test);
            const auto bytes = source.size() * sizeof(float);
            require_cuda(cudaMalloc(&device.source, bytes), "allocate DIR source");
            require_cuda(cudaMalloc(&device.destination, bytes), "allocate DIR destination");
            const auto make = [&](const Grade& saved) {
                auto* effect = host.create_effect();
                author_parameters(host, effect, test);
                host.set_value(effect, "FilmProfileKey", {std::string(slide ? "fujifilm_provia_100f" : "kodak_portra_400")});
                host.set_value(effect, "GlareActive", {0});
                for (const auto& [name, values] : saved) {
                    host.set_value(effect, name, values);
                }
                require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create DIR control instance");
                lifecycle.created(effect);
                configure(host, effect, test, device);
                return effect;
            };
            auto* moving = make({});
            Grade initial{{"CouplersActive", {1}}, {"CouplersGammaUseStock", {0}}};
            for (const auto& range : ranges) {
                initial.emplace(range.name, host.value(moving, range.name));
            }
            initial["CameraFilmFormatMm"] = {8.};
            initial["CouplersDiffusionSizeUm"] = {150.};
            std::size_t frames = 0, getters = 0;
            const auto render = [&](OfxImageEffectHandle effect, const Grade& grade, unsigned flags) {
                host.set_property(host.action_args(), kOfxPropTime, {test.time});
                host.set_property(host.action_args(), kOfxImageEffectPropInteractiveRenderStatus, {static_cast<int>(flags & 1U)});
                host.set_property(host.action_args(), kOfxImageEffectPropRenderQualityDraft, {static_cast<int>(flags >> 1)});
#if JUICER_DIAGNOSTICS_COMPILED
                const auto begin = std::filesystem::exists(trace) ? std::filesystem::file_size(trace) : 0;
#endif
                auto words = run_pass(driver, lifecycle, host, effect, test, {source}, device);
#if JUICER_DIAGNOSTICS_COMPILED
                const auto receipt = read_render_receipt(trace, begin);
                require(receipt.submissions == 1 && receipt.status == FJ_STATUS_SUCCESS, "one successful DIR submission per request");
#endif
                ++frames;
                std::set<std::string> seen;
                for (const auto& read : host.parameter_reads()) {
                    require(read.time == test.time && read.status == kOfxStatOK && seen.insert(read.name).second,
                            "one timed read per control: " + read.name);
                    if (const auto it = grade.find(read.name); it != grade.end()) {
                        require(read.values == it->second, "unexpected DIR control sample: " + read.name);
                    }
                }
                getters += seen.size();
                const auto positive = [&](const char* name) {
                    return std::get<double>(grade.at(name).front()) > 0.;
                };
                const bool on = std::get<int>(grade.at("CouplersActive").front()) != 0;
                const bool active = on && positive("CouplersAmount");
                for (const auto& [name, value] : grade) {
                    bool required = true;
                    if (name == "CouplersAmount") {
                        required = on;
                    } else if (name.starts_with("Couplers") && name != "CouplersActive" && name != "CouplersGammaUseStock") {
                        required = active;
                        if (name.starts_with("CouplersGamma")) {
                            required &= std::get<int>(grade.at("CouplersGammaUseStock").front()) == 0;
                        } else if (name.starts_with("CouplersDiffusionTail")) {
                            required &= positive("CouplersDiffusionSizeUm") && (name.ends_with("Weight") || positive("CouplersDiffusionTailWeight"));
                        }
                    }
                    require(seen.contains(name) == required, "conditional DIR read: " + name);
                }
                return words;
            };
            std::size_t edits = 0;
            const auto compare = [&](const Grade& grade) {
                constexpr std::array times{37.25, 4., 19.75};
                test.time = times[edits % times.size()];
                for (const auto& [name, values] : grade) {
                    host.set_timed_value(moving, name, test.time, values);
                }
                const auto picture = render(moving, grade, static_cast<unsigned>(edits % 3 + 1));
                auto* settled = make(grade);
                require(picture == render(settled, grade, 0), "full-resolution drag differs from first settled frame " + std::to_string(edits));
                require(lifecycle.destroy(settled) == kOfxStatOK, "release freshly restored DIR instance");
                ++edits;
                return picture;
            };
            const auto baseline = compare(initial);
            require(compare(initial) == baseline, "warm DIR frame");
            auto off = initial;
            off["CouplersActive"] = {0};
            const auto inactive = compare(off);
            require(inactive != baseline, "active DIR visible in control picture");
            for (const bool high : {false, true}) {
                auto combined = initial;
                for (const auto& range : ranges) {
                    const Values end(range.lanes, high ? range.high : range.low);
                    combined[range.name] = end;
                    auto one = initial;
                    one[range.name] = end;
                    const auto picture = compare(one);
                    if (!high && std::string_view(range.name) == "CouplersAmount") {
                        require(picture == inactive, "zero DIR amount");
                    }
                }
                compare(combined);
            }
            auto idle = initial;
            idle["CouplersInhibitionSameLayer"] = idle["CouplersInhibitionInterlayer"] = {0.};
            require(compare(idle) == inactive, "zero effective strength");
            auto stock = initial;
            stock["CouplersGammaUseStock"] = {1};
            const auto fromStock = compare(stock);
            stock["CouplersGammaSameLayerRgb"] = {4., 4., 4.};
            require(compare(stock) == fromStock, "dormant custom change");
            for (double amount : {0.00001, 0.18, 0.77, 1.20, std::nextafter(1.20, 2.), 1.78, 2., 1.20, 0.18}) {
                auto grade = initial;
                grade["CouplersAmount"] = {amount};
                compare(grade);
            }
            require(compare(initial) == baseline, "return to original DIR picture");
            require(lifecycle.destroy(moving) == kOfxStatOK, "release moving DIR instance");
            device.release_images();
            std::cout << test.route << " DIR edits=" << edits << " frames=" << frames << " timed getters=" << getters << '\n';
        }
    }

    void check_processing_edits(const CudaDriver& driver, Lifecycle& lifecycle, InstanceHost& host, DeviceBuffers& device, [[maybe_unused]] const std::filesystem::path& trace) {
        using Values = std::vector<InstanceValue>;
        for (const auto& test : kOrdinaryCases) {
            const bool positive = std::string_view(test.route).starts_with("Positive");
            const auto* stock = positive ? "fujifilm_provia_100f" : "kodak_portra_400";
            auto* effect = host.create_effect();
            author_parameters(host, effect, test);
            host.set_value(effect, "FilmProfileKey", {std::string(stock)});
            host.set_value(effect, "GlareActive", {0});
            require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create processing effect");
            lifecycle.created(effect);
            const auto source = initial_source(test);
            const auto bytes = source.size() * sizeof(float);
            require_cuda(cudaMalloc(&device.source, bytes), "allocate processing source");
            require_cuda(cudaMalloc(&device.destination, bytes), "allocate processing destination");
            configure(host, effect, test, device);
            const auto edit = [&](const char* name, Values values) {
                host.set_value(effect, name, std::move(values));
                auto* args = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, name});
                require(lifecycle.call(kOfxActionInstanceChanged, effect, args) == kOfxStatReplyDefault, name);
            };
            const auto render = [&](double stops, bool active = true, std::optional<int> timedLink = std::nullopt) {
                auto pixels = run_pass(driver, lifecycle, host, effect, test, {source}, device);
                const auto reads = host.parameter_reads();
                std::vector<std::string_view> suffix;
                for (const auto& read : reads) {
                    if (read.name == "NegativePush") {
                        require(read.time == test.time && read.values == Values{stops}, "processing key or time");
                        suffix.push_back(read.name);
                    }
                    if (read.name == "LinkCameraExposureToPush") {
                        const auto expected = timedLink ? Values{*timedLink} : host.value(effect, read.name);
                        require(read.time == test.time && read.values == expected, "Link Boolean or time");
                        suffix.push_back(read.name);
                    }
                    if (read.name == "PrintPreflash") {
                        suffix.push_back(read.name);
                    }
                }
                std::vector<std::string_view> expected;
                if (active) {
                    expected.push_back("NegativePush");
                    if (stops != 0.0) {
                        expected.push_back("LinkCameraExposureToPush");
                    }
                }
                if (std::string_view(test.route).ends_with("PrintScan")) {
                    expected.push_back("PrintPreflash");
                }
                require(suffix == expected, "processing and preflash read order");
                return pixels;
            };
            require(host.value(effect, "NegativePush") == Values{0.0} && host.value(effect, "LinkCameraExposureToPush") == Values{0}, "old grade defaults");
            const auto normal = render(0.0);
            edit("LinkCameraExposureToPush", {1});
            edit("NegativePush", {-0.0});
            require(render(-0.0) == normal, "linked negative zero");
            for (const double stops : {-2.0, -0.5, 1.5, 2.0}) {
                edit("NegativePush", {stops});
                const auto linked = render(stops);
                require(linked != normal && host.value(effect, "Exposure") == Values{0.0}, "nominal compensation changed saved exposure");
                edit("LinkCameraExposureToPush", {0});
                const auto fixed = render(stops);
                require(fixed != normal && fixed != linked, "fixed camera response");
                edit("Exposure", {-stops});
                require(render(stops) == linked, "linked and manual grades differ");
                edit("Exposure", {0.0});
                edit("LinkCameraExposureToPush", {1});
                require(render(stops) == linked, "warm return changed linked pixels");
            }
            const auto saved = render(2.0);
            const auto selectStock = [&](const char* key) {
                edit("FilmProfileKey", {std::string(key)});
                require(host.value(effect, "ScanRoute") == Values{std::string(test.route)} &&
                            host.value(effect, "NegativePush") == Values{2.0} && host.value(effect, "Exposure") == Values{0.0},
                        "stock switch changed grade or route");
            };
            for (const auto* inactive : {"kodak_portra_800_push1", "kodak_portra_800_push2", "kodak_kodachrome_64"}) {
                if (positive == (std::string_view(inactive) == "kodak_kodachrome_64")) {
                    selectStock(inactive);
                    const auto off = render(2.0, false);
                    edit("NegativePush", {0.0});
                    require(render(0.0, false) == off, "inactive stock applied processing");
                    edit("NegativePush", {2.0});
                }
            }
            selectStock(stock);
            require(render(2.0) == saved, "stock return lost the saved grade");
            edit("NegativePush", {-0.75});
            const auto fractional = render(-0.75);
            host.set_timed_double(effect, "NegativePush", {.time = test.time, .value = 2.0});
            require(render(2.0) == saved, "keyed grade differed from static");
            host.set_timed_double(effect, "NegativePush", {.time = test.time, .value = -0.75});
            require(render(-0.75) == fractional, "keyed grade return changed pixels");
            host.set_timed_value(effect, "LinkCameraExposureToPush", test.time, {0});
            require(render(-0.75, true, 0) != fractional, "timed Boolean overrides the current Link");
            host.set_timed_value(effect, "LinkCameraExposureToPush", test.time, {1});
            require(render(-0.75, true, 1) == fractional, "timed Link returns exactly");

            const std::vector<float> canaries(source.size(), kDestinationCanary);
            const auto reject = [&](OfxStatus status, std::string_view last) {
                require_cuda(cudaMemcpy(device.destination, canaries.data(), bytes, cudaMemcpyHostToDevice), "seed rejected processing output");
#if JUICER_DIAGNOSTICS_COMPILED
                const auto priorTrace = std::filesystem::file_size(trace);
#endif
                const auto sourceReleases = host.image_release_count(effect, "Source");
                const auto outputReleases = host.image_release_count(effect, "Output");
                host.clear_calls();
                require(lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args()) == status,
                        "processing rejection status");
                require(host.image_release_count(effect, "Source") == sourceReleases + 1 &&
                            host.image_release_count(effect, "Output") == outputReleases + 1,
                        "processing rejection releases both images once");
                const auto reads = host.parameter_reads();
                require(!reads.empty() && reads.back().name == last, "processing rejection stops before later getters");
                std::vector<std::string_view> released;
                for (const auto& entry : host.calls()) {
                    if (entry.operation == "clip_release_image") {
                        released.push_back(std::string_view(entry.target).substr(0, entry.target.find('.')));
                    }
                }
                require(released == std::vector<std::string_view>{"Output", "Source"},
                        "processing rejection releases Output before Source");
                require_cuda(cudaStreamSynchronize(device.stream), "complete rejected processing stream");
                std::vector<float> output(source.size());
                require_cuda(cudaMemcpy(output.data(), device.destination, bytes, cudaMemcpyDeviceToHost), "read rejected processing output");
                require(output == canaries, "processing rejection leaves the entire destination untouched");
#if JUICER_DIAGNOSTICS_COMPILED
                std::ifstream interval(trace, std::ios::binary);
                interval.seekg(static_cast<std::streamoff>(priorTrace));
                require(static_cast<bool>(interval), "read rejected processing native observation interval");
                for (std::string line; std::getline(interval, line);) {
                    require(!line.starts_with(kRenderReceiptPrefix), "processing rejection produced a native outcome");
                }
#endif
            };
            for (const double stops : {-2.01, 2.01, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
                host.set_timed_double(effect, "NegativePush", {.time = test.time, .value = stops});
                reject(kOfxStatFailed, "NegativePush");
            }
            host.set_timed_double(effect, "NegativePush", {.time = test.time, .value = -0.75});
            host.fail_next("param_get_time/NegativePush", kOfxStatErrMemory);
            reject(kOfxStatErrMemory, "NegativePush");
            host.fail_next("param_get_time/LinkCameraExposureToPush", kOfxStatErrUnsupported);
            reject(kOfxStatErrUnsupported, "LinkCameraExposureToPush");
            require(render(-0.75, true, 1) == fractional, "processing rejected reads recover");

            host.set_timed_double(effect, "NegativePush", {.time = test.time, .value = 2.0});
            for (const int autoExposure : {0, 1}) {
                edit("CameraAutoExposure", {autoExposure});
                for (const double offset : {0.0, 0.5, 2.0}) {
                    std::array<std::vector<std::uint32_t>, 2> linkedPictures;
                    for (const int balance : {0, 1}) {
                        edit("PrintExposureCompensation", {balance});
                        host.set_value(effect, "Exposure", {offset});
                        host.set_timed_value(effect, "LinkCameraExposureToPush", test.time, {1});
                        linkedPictures[static_cast<std::size_t>(balance)] = render(2.0, true, 1);
                        host.set_value(effect, "Exposure", {offset - 2.0});
                        host.set_timed_value(effect, "LinkCameraExposureToPush", test.time, {0});
                        require(render(2.0, true, 0) == linkedPictures[static_cast<std::size_t>(balance)],
                                "metered linked and manual development match");
                    }
                    if (offset == 2.0 || std::string_view(test.route).ends_with("DirectScan")) {
                        require(linkedPictures[0] == linkedPictures[1], "print balance has no effect at zero offset or on Direct");
                    } else if (!positive) {
                        require(linkedPictures[0] != linkedPictures[1], "print balance changes a nonzero-offset negative Print");
                    }
                }
            }

            auto* reopened = host.create_effect();
            author_parameters(host, reopened, test);
            host.set_value(reopened, "FilmProfileKey", {std::string(stock)});
            host.set_value(reopened, "GlareActive", {0});
            host.set_value(reopened, "NegativePush", {2.0});
            host.set_value(reopened, "LinkCameraExposureToPush", {1});
            require(lifecycle.call(kOfxActionCreateInstance, reopened) == kOfxStatOK, "reopen saved Push/Pull grade");
            lifecycle.created(reopened);
            configure(host, reopened, test, device);
            require(run_pass(driver, lifecycle, host, reopened, test, {source}, device) == saved,
                    "first reopened picture matches the saved grade without warming");
            require(lifecycle.destroy(reopened) == kOfxStatOK, "destroy reopened processing effect");
            require(lifecycle.destroy(effect) == kOfxStatOK, "destroy processing effect");
            device.release_images();
            std::cout << test.route << " signed processing, manual match, key and stock return passed\n";
        }
        std::puts("Invalid stops and timed processing getter faults stopped with untouched destination and Output then Source releases");
#if JUICER_DIAGNOSTICS_COMPILED
        std::puts("Rejected processing requests produced zero Debug native outcomes");
#endif
        check_late_processing_completion(driver, lifecycle, host, device);
    }

    // Independent scalar equations evaluated in double using the retained catalogue words.
    double reference_encoding(const Json& entry, double x) {
        const auto coefficient = [&](std::size_t index) {
            return static_cast<double>(std::bit_cast<float>(entry.at("cctf").at(index).get<std::uint32_t>()));
        };
        switch (entry.at("kind").get<unsigned int>()) {
            case FJ_CCTF_LINEAR:
                return x;
            case FJ_CCTF_GAMMA:
                return std::copysign(std::pow(std::abs(x), coefficient(0)), x);
            case FJ_CCTF_SRGB:
                return x <= 0.0031308 ? 12.92 * x : 1.055 * std::pow(x, 1.0 / 2.4) - 0.055;
            case FJ_CCTF_BT2020:
                return x < coefficient(2) ? 4.5 * x : coefficient(1) * (std::pow(x, 0.45) - 1.0) + 1.0;
            case FJ_CCTF_PROPHOTO:
                return x < coefficient(5) ? 16.0 * x : std::pow(x, coefficient(0));
            case FJ_CCTF_DWG_INTERMEDIATE:
                return x <= coefficient(5) ? x * coefficient(4) : (std::log2(x + coefficient(1)) + coefficient(2)) * coefficient(3);
            case FJ_CCTF_ACESCCT:
                return x <= coefficient(5) ? coefficient(1) * x + coefficient(2) : (std::log2(x) + coefficient(3)) / coefficient(4);
            default:
                throw std::runtime_error("unknown output curve fixture");
        }
    }

    void check_colour_controls(const CudaDriver& driver, Lifecycle& lifecycle, InstanceHost& host, DeviceBuffers& device, const std::filesystem::path& fixture) {
        const auto vectors = Json::parse(std::ifstream(fixture));
        const auto& inputs = vectors.at("inputs");
        require(inputs.size() == 6, "extended colour menu membership");
        const auto outputDirectory = fixture.parent_path().parent_path() / "output-color";
        auto outputs = Json::parse(std::ifstream(outputDirectory / "native.json")).at("entries");
        outputs.push_back(Json::parse(std::ifstream(outputDirectory / "acescct.json")));
        require(outputs.size() == 10, "output colour menu membership");
        for (std::size_t route = 0; route < kOrdinaryCases.size(); ++route) {
            auto test = kOrdinaryCases[route];
            test.reconstruction = static_cast<int>(route);
            auto* effect = host.create_effect();
            author_parameters(host, effect, test);
            if (route >= 2) {
                host.set_value(effect, "FilmProfileKey", {std::string("fujifilm_provia_100f")});
            }
            host.set_value(effect, "GlareActive", {0});
            host.set_value(effect, "CameraAutoExposure", {static_cast<int>(route % 2)});
            host.set_value(effect, "InputCompression", {static_cast<int>(route % 2)});
            host.set_value(effect, "CouplersActive", {static_cast<int>(route / 2)});
            host.set_value(effect, "OutputGamutCompression", {0});
            require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create colour grade");
            lifecycle.created(effect);
            const auto source = initial_source(test);
            const auto bytes = source.size() * sizeof(float);
            require_cuda(cudaMalloc(&device.source, bytes), "allocate colour chart");
            require_cuda(cudaMalloc(&device.destination, bytes), "allocate colour result");
            configure(host, effect, test, device);
            const auto timed = [&](const char* name, int value) {
                host.set_timed_value(effect, name, test.time, {value});
            };
            const auto render = [&](const auto& chart) {
                return run_pass(driver, lifecycle, host, effect, test, {chart}, device);
            };
            const auto components = static_cast<std::size_t>(test.components);
            const auto pitch = static_cast<std::size_t>(test.width) * components + kPitchPadding;
            for (const auto& input : inputs) {
                const int tag = input.at("tag").get<int>();
                timed("InputColorSpace", tag);
                auto encoded = source;
                auto linear = source;
                for (std::size_t y = 0; y < static_cast<std::size_t>(test.height); ++y) {
                    for (std::size_t x = 0; x < static_cast<std::size_t>(test.width); ++x) {
                        for (std::size_t c = 0; c < 3; ++c) {
                            const auto offset = y * pitch + x * components + c;
                            const auto patch = 4 + (x + y + c) % 4;
                            encoded[offset] = std::bit_cast<float>(input.at("code").at(patch).get<std::uint32_t>());
                            linear[offset] = std::bit_cast<float>(input.at("linear").at(patch).get<std::uint32_t>());
                        }
                    }
                }
                timed("InputCctfDecoding", 0);
                const auto original = render(encoded);
                const auto reference = render(linear);
                timed("InputCctfDecoding", 1);
                const auto decoded = render(encoded);
                const auto label = std::string(test.id) + " input " + std::to_string(tag);
                require(decoded == reference, label + " differs from the independently linearised chart");
                require(decoded != original, label + " did not decode");
                timed("InputCctfDecoding", 0);
                require(original == render(encoded), label + " failed to restore linear input");
                host.set_clip_property(effect, "Source", kOfxImageClipPropThumbnail, {1});
                const auto thumbnail = render(linear);
                timed("InputCctfDecoding", 1);
                require(thumbnail == render(encoded), label + " thumbnail did not decode");
                host.set_clip_property(effect, "Source", kOfxImageClipPropThumbnail, {});
                timed("InputCctfDecoding", 0);
            }
            timed("InputColorSpace", 0);
            auto chart = source;
            for (std::size_t y = 0; y < static_cast<std::size_t>(test.height); ++y) {
                for (std::size_t x = 0; x < static_cast<std::size_t>(test.width); ++x) {
                    const auto patch = (x + 3 * y) % 8;
                    for (std::size_t c = 0; c < 3; ++c) {
                        chart[y * pitch + x * components + c] = (patch & (1U << c)) ? 16.0F : 0.0F;
                    }
                }
            }
            // Sharpen the edges of the eight RGB cube corners to force excursions at the writer.
            host.set_timed_value(effect, "ScannerUnsharpMask", test.time, {1.25, 3.0});
            const auto checkOutput = [&](int tag, bool thumbnail) {
                const auto label = std::string(test.id) + " output " + std::to_string(tag) + (thumbnail ? " thumbnail" : "");
                timed("OutputColorSpace", tag);
                timed("OutputCctfEncoding", 0);
                timed("ClipOutput", 1);
                const auto clipped = render(chart);
                timed("ClipOutput", 0);
                const auto linear = render(chart);
                timed("OutputCctfEncoding", 1);
                const auto encoded = render(chart);
                timed("ClipOutput", 1);
                const auto clippedCode = render(chart);
                timed("ClipOutput", 0);
                require(encoded == render(chart), label + " lost unclipped encoding after clip edit");
                timed("OutputCctfEncoding", 0);
                require(linear == render(chart), label + " lost unbounded setting across encoding");
                bool negative = false;
                bool highlight = false;
                for (std::size_t i = 0; i < linear.size(); ++i) {
                    if (i % components == 3) {
                        continue;
                    }
                    const auto value = std::bit_cast<float>(linear[i]);
                    negative |= value < 0.0F;
                    highlight |= value > 1.0F;
                    require(std::bit_cast<float>(clipped[i]) == std::clamp(value, 0.0F, 1.0F), label + " wrong clipped value");
                    const auto code = std::bit_cast<float>(encoded[i]);
                    const double expected = reference_encoding(outputs.at(static_cast<std::size_t>(tag)), value);
                    require(std::abs(code - expected) <= 2e-6 * std::max(1.0, std::abs(expected)), label + " incorrect unclipped encoding");
                    if (expected < 0.0) {
                        require(code < 0.0F, label + " lost negative code");
                    }
                    const auto limited = std::bit_cast<float>(clippedCode[i]);
                    require(limited == std::clamp(code, 0.0F, 1.0F) && std::abs(limited - std::clamp(expected, 0.0, 1.0)) <= 2e-6,
                            label + " incorrect clipped encoding");
                }
                require(negative && clipped != linear, label + " missing negative range");
                // Thumbnails omit sharpening. Negative Print has less headroom in wide gamuts.
                if (!thumbnail && (route != 1 || tag == 0)) {
                    require(highlight, label + " missing highlight range");
                }
                if (tag == 0) {
                    timed("OutputColorSpace", 9);
                    timed("OutputCctfEncoding", 1);
                    const auto acescct = render(chart);
                    require(acescct != encoded, label + " did not distinguish ACEScct and sRGB");
                    timed("OutputColorSpace", tag);
                    timed("OutputCctfEncoding", 0);
                    // Author all keys first, then seek out of order without editing the controls.
                    for (const int step : {1, 2}) {
                        const double time = test.time + step;
                        host.set_timed_value(effect, "OutputColorSpace", time, {step == 2 ? 9 : tag});
                        host.set_timed_value(effect, "OutputCctfEncoding", time, {static_cast<int>(step == 2)});
                        host.set_timed_value(effect, "ClipOutput", time, {static_cast<int>(step == 1)});
                        host.set_timed_value(effect, "ScannerUnsharpMask", time, {1.25, 3.0});
                    }
                    const auto checkTime = [&](double time, const auto& expected) {
                        host.set_property(host.action_args(), kOfxPropTime, {time});
                        require(render(chart) == expected, label + " timed output mismatch");
                    };
                    checkTime(test.time + 2, acescct);
                    checkTime(test.time + 1, clipped);
                    checkTime(test.time, linear);
                }
                timed("OutputCctfEncoding", 1);
                timed("ClipOutput", 1);
                require(clippedCode == render(chart), label + " restored encoded clipping changed pixels");
                timed("OutputCctfEncoding", 0);
                require(clipped == render(chart), label + " restored clipping changed pixels");
            };
            for (int tag = 0; tag < 10; ++tag) {
                checkOutput(tag, false);
            }
            host.set_clip_property(effect, "Source", kOfxImageClipPropThumbnail, {1});
            checkOutput(0, true);
            host.set_clip_property(effect, "Source", kOfxImageClipPropThumbnail, {});
            timed("OutputColorSpace", 10);
            require(lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args()) == kOfxStatErrFatal, "invalid timed output was accepted");
            timed("OutputColorSpace", 9);
            timed("InputColorSpace", 10);
            require(lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args()) == kOfxStatErrFatal, "invalid timed input was accepted");
            timed("InputColorSpace", 0);
            timed("ClipOutput", 0);
            // On positive stock, a corrected white reaches the AP1 lightness knee before sharpening.
            host.set_timed_value(effect, "ScannerUnsharpMask", test.time, {0.0, 0.0});
            timed("ScannerWhiteCorrection", 1);
            host.set_timed_value(effect, "ScannerWhiteLevel", test.time, {1.0});
            const auto uncompressed = render(chart);
            timed("OutputGamutCompression", 1);
            const auto compressed = render(chart);
            require(compressed == render(chart), "AP1 gamut reuse after recovery");
            if (route >= 2) {
                bool reduced = false;
                for (std::size_t i = 0; i < uncompressed.size(); ++i) {
                    const auto value = std::bit_cast<float>(uncompressed[i]);
                    reduced |= value > 1.0F && value - std::bit_cast<float>(compressed[i]) > 0.01F;
                }
                require(reduced, "AP1 compression did not reduce the white patch");
            }
            timed("OutputGamutCompression", 0);
            require(uncompressed == render(chart), "AP1 compression did not restore linear RGB");
            require(lifecycle.destroy(effect) == kOfxStatOK, "destroy colour grade");
            device.release_images();
        }
    }

    int control_tests(const ControlTestInputs& input, std::string_view mode) {
        const CudaDriver driver;
        driver.check(driver.init(0), "initialize CUDA driver");
        CUcontext original = nullptr;
        driver.check(driver.getCurrent(&original), "read CUDA context");
        ContextRestore restore(driver, original);
        require_cuda(cudaSetDevice(0), "select CUDA device");
#if JUICER_DIAGNOSTICS_COMPILED
        const ScratchBundle scratch(input.artifacts, mode.substr(2));
        const auto trace = scratch.directory() / "native.log";
        set_trace_environment(trace);
#else
        const std::filesystem::path trace;
#endif
        Module module(input.module);
        InstanceHost host;
        Lifecycle lifecycle(check_discovery(module, input.module, "com.juicer.Juicer"), host);
        require(lifecycle.load() == kOfxStatOK, "load processing module");
        require(lifecycle.call(kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args()) == kOfxStatOK,
                "describe processing module");
        DeviceBuffers device;
        require_cuda(cudaStreamCreateWithFlags(&device.stream, cudaStreamNonBlocking), "create processing stream");
        if (mode == "--colour-controls") {
            check_colour_controls(driver, lifecycle, host, device, input.colourFixture);
        } else if (mode == "--dir-controls") {
            check_dir_controls(driver, lifecycle, host, device, trace);
        } else {
            check_processing_edits(driver, lifecycle, host, device, trace);
        }
        device.close();
        require(lifecycle.unload() == kOfxStatOK && !host.callback_error(), "unload processing module");
        module.close();
        restore.restore();
        require(restore.restored, "processing context restoration");
        return 0;
    }

    int frame_and_print_edits(const EditedRenderInputs& input) {
        const auto expected = expected_pixels(input.fixture, input.preset);
        const ScratchBundle scratch(input.artifacts);
        const auto captured = captured_preflash(input);
        const auto path = bundle_with_print_edits(input, scratch, captured);
        const CudaDriver driver;
        driver.check(driver.init(0), "initialize CUDA driver");
        CUcontext original = nullptr;
        driver.check(driver.getCurrent(&original), "read CUDA context");
        ContextRestore restore(driver, original);
        require_cuda(cudaSetDevice(0), "select CUDA device");
        const auto trace = scratch.directory() / "resources.log";
#if JUICER_DIAGNOSTICS_COMPILED
        set_trace_environment(trace);
        std::vector<std::string_view> printRenders;
#endif
        Module module(path);
        InstanceHost host;
        Lifecycle lifecycle(check_discovery(module, path, "com.juicer.Juicer"), host);
        require(lifecycle.load() == kOfxStatOK, "load staged module for edited renders");
        require(lifecycle.call(kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args()) == kOfxStatOK,
                "describe staged module for edited renders");
        DeviceBuffers device;
        require_cuda(cudaStreamCreateWithFlags(&device.stream, cudaStreamNonBlocking), "create nonblocking render stream");
        for (std::size_t route = 0; route < kOrdinaryCases.size(); ++route) {
            const auto& test = kOrdinaryCases[route];
            auto* effect = host.create_effect();
            author_parameters(host, effect, test);
            host.set_value(effect, "GlareActive", {0});
            if (route >= 2) {
                host.set_value(effect, "FilmProfileKey", {std::string("fujifilm_provia_100f")});
            }
            require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create edited-render effect");
            lifecycle.created(effect);
            const auto source = initial_source(test);
            const auto bytes = source.size() * sizeof(float);
            require_cuda(cudaMalloc(&device.source, bytes), "allocate source");
            require_cuda(cudaMalloc(&device.destination, bytes), "allocate destination");
            configure(host, effect, test, device);
            const auto edit = [&](const char* name, std::vector<InstanceValue> values) {
                host.set_value(effect, name, std::move(values));
                auto* args = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, name});
                require(lifecycle.call(kOfxActionInstanceChanged, effect, args) == kOfxStatReplyDefault,
                        std::string("edit ") + name);
            };
            const auto render = [&](const std::vector<float>* expectation = nullptr, bool hold = false, [[maybe_unused]] std::string_view operation = {}) {
                auto words = run_pass(driver, lifecycle, host, effect, test, {source, expectation, hold}, device);
#if JUICER_DIAGNOSTICS_COMPILED
                if (route % 2 != 0) {
                    printRenders.push_back(operation);
                }
#endif
                return words;
            };
            const auto ordinary = render(&expected[route]);
            const auto& [shadow, highlight] = ofx_test::kPrintToneParameters;
            if (route % 2 == 0) {
                edit(shadow.data(), {0.625});
                edit(highlight.data(), {-0.625});
                require(render() == ordinary, "Direct route used stored print tone controls");
                edit(shadow.data(), {0.0});
                edit(highlight.data(), {0.0});
            }
            if (route == 0) {
                edit("PrintPreflash", {0.05});
                edit("PrintPreflashC", {100.0});
                require(render() == ordinary, "direct route used the stored preflash color");
                require_timed_preflash(host, test.time, {});
                edit("PrintPreflashC", {0.0});
                edit("PrintPreflash", {0.0});
                const std::array saved{
                    std::pair{"ReferenceIlluminant", InstanceValue{0}},
                    std::pair{"PrintShadowCompensationFactor", InstanceValue{0.0}},
                    std::pair{"PrintShadowCompensationDensity", InstanceValue{1.2}},
                    std::pair{"PrintShadowCompensationTransition", InstanceValue{0.3}},
                };
                for (const auto& [name, defaultValue] : saved) {
                    const auto authored = host.value(effect, name);
                    host.set_value(effect, name, {defaultValue});
                    host.clear_calls();
                    host.fail_next(std::string("param_get_time/") + name, kOfxStatErrMemory);
                    const auto sourceReleases = host.image_release_count(effect, "Source");
                    const auto outputReleases = host.image_release_count(effect, "Output");
                    require(lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args()) == kOfxStatErrMemory &&
                                host.image_release_count(effect, "Source") == sourceReleases + 1 &&
                                host.image_release_count(effect, "Output") == outputReleases + 1,
                            std::string("saved getter failure preserves status and releases both images: ") + name);
                    const auto reads = host.parameter_reads();
                    require(!reads.empty() && reads.back().name == name && reads.back().status == kOfxStatErrMemory,
                            std::string("frame stops at the failed saved getter: ") + name);
                    edit(name, {defaultValue});
                    require(render(&expected[route]) == ordinary, std::string("saved control edit preserves pixels: ") + name);
                    edit(name, authored);
                    require(render(&expected[route]) == ordinary, std::string("saved control restored: ") + name);
                }
            }
            if (route == 0) {
                const auto thumbnail = render_thumbnail_reference(host, effect, edit, [&] {
                    return render();
                });
                edit("FilmProfileKey", {std::string("kodak_ektar_100")});
                edit("ScanRoute", {std::string(test.route)});
                const auto ektar = render();
                require(ektar != ordinary, "Ektar must replace the warmed Portra curves");
                edit("FilmProfileKey", {std::string("kodak_portra_400")});
                edit("ScanRoute", {std::string(test.route)});
                edit("GrainModel", {std::string("film_v1")});
                edit("GrainActive", {1});
                host.set_clip_property(effect, "Source", kOfxImageClipPropThumbnail, {1});
                require(render(nullptr, true) == thumbnail, "queued Portra thumbnail differs from the manually simplified grade");

                unsigned queries = 0;
                const auto sourceReleases = host.image_release_count(effect, "Source");
                const auto outputReleases = host.image_release_count(effect, "Output");
                const std::vector<float> canaries(source.size(), kDestinationCanary);
                require_cuda(cudaMemcpyAsync(device.destination, canaries.data(), bytes, cudaMemcpyHostToDevice, device.stream),
                             "reset cancelled frame output");
                require_cuda(cudaStreamSynchronize(device.stream), "complete cancelled frame output reset");
#if JUICER_DIAGNOSTICS_COMPILED
                const auto beforeAbort = std::filesystem::file_size(trace);
#endif
                {
                    StreamGate gate(device.stream);
                    const auto prior = host.set_abort_callback([&]() {
                        return ++queries == 5 ? 1 : 0;
                    });
                    const auto status = lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args());
                    (void)host.set_abort_callback(prior);
                    require(status == kOfxStatOK && queries == 5, "post-enqueue abort did not reach the native completion query");
#if JUICER_DIAGNOSTICS_COMPILED
                    const auto outcome = read_render_receipt(trace, beforeAbort);
                    require(outcome.status == FJ_STATUS_CANCELLED && outcome.rollbackFenced,
                            "the cancelled invocation must report native cancellation and rollback with its use fenced");
                    std::cout << "Native cancellation snapshot=" << outcome.snapshot << " use_fenced=1\n";
#endif
                    require(cudaStreamQuery(device.stream) == cudaErrorNotReady && !gate.timed_out(),
                            "pending work disappeared before post-enqueue abort returned");
                    gate.open();
                    require_cuda(cudaStreamSynchronize(device.stream), "complete work submitted by the cancelled frame");
                }
                std::vector<float> cancelled(source.size());
                require_cuda(cudaMemcpy(cancelled.data(), device.destination, bytes, cudaMemcpyDeviceToHost), "read cancelled frame output");
                require(canaries_preserved(canaries, cancelled, test) && alpha_preserved(source, cancelled, test) &&
                            std::ranges::equal(active_pixels(cancelled, test), thumbnail, {}, [](float value) {
                                return std::bit_cast<std::uint32_t>(value);
                            }),
                        "cancelled frame did not enqueue the guarded Portra thumbnail behind the gate");
                require(host.image_release_count(effect, "Source") == sourceReleases + 1 &&
                            host.image_release_count(effect, "Output") == outputReleases + 1,
                        "cancelled render did not release both images once");
                require(render() == thumbnail, "thumbnail after queued abort did not recover");
                host.set_clip_property(effect, "Source", kOfxImageClipPropThumbnail, {});
                edit("GrainActive", {0});
                edit("GrainModel", {std::string("current")});
                require(render(&expected[route]) == ordinary, "ordinary render after the thumbnail did not recover");

                // Keep the first three curve refills exclusive to the Portra/Ektar/Portra check.
                edit("SpectralUpsampling", {2});
                const auto arctic = render();
                edit("SpectralUpsampling", {3});
                const auto athanor = render();
                require(athanor != arctic && athanor != ordinary, "Athanor must use its own table");
                check_athanor_meter(test, edit, [&](const std::vector<float>& red) {
                    return run_pass(driver, lifecycle, host, effect, test, {red, nullptr, false}, device);
                });
                require(render() == athanor, "Athanor did not recover after compression and metering edits");
                edit("SpectralUpsampling", {0});
                require(render(&expected[route]) == ordinary, "Hanatos changed after switching from Athanor");
            }
            if (route % 2 != 0) {
                edit("PrintPreflash", {0.05});
                const auto preflashed = render();
                require(preflashed != ordinary && render() == preflashed, "preflash did not change and then reuse output");
                if (route == 1) {
                    edit("Exposure", {0.5});
                    const auto a = render();
                    require(render(nullptr, false, "warm A") == a, "warm Print A changed pixels");
#if JUICER_DIAGNOSTICS_COMPILED
                    const auto lightsA = read_resident_print_lights(trace);
#endif
                    edit("OutputCctfEncoding", {0});
                    require(render(nullptr, false, "viewing only") != a, "viewing edit did not change encoding");
                    edit("OutputCctfEncoding", {1});
                    require(render() == a, "restoring viewing did not restore Print A");
                    const auto d50 = render(nullptr, false, "paper D50");
#if JUICER_DIAGNOSTICS_COMPILED
                    const auto d50Binding = read_render_receipt(trace);
#endif
                    edit("PrintProfileKey", {std::string(kViewingPaper)});
                    require(render(nullptr, false, "paper D65") != d50, "D65 viewing metadata did not change the guarded output");
#if JUICER_DIAGNOSTICS_COMPILED
                    const auto d65Binding = read_render_receipt(trace);
#endif
                    edit("PrintProfileKey", {std::string("kodak_portra_endura")});
                    require(render(nullptr, false, "paper restored D50") == d50, "restored D50 did not recover the guarded output");
#if JUICER_DIAGNOSTICS_COMPILED
                    const auto restoredBinding = read_render_receipt(trace);
                    require(d50Binding.scanner != d65Binding.scanner && d50Binding.scanner == restoredBinding.scanner &&
                                d50Binding.paper != d65Binding.paper && d50Binding.paper == restoredBinding.paper,
                            "paper viewing metadata did not change and restore the production scanner binding");
#endif
                    edit("PrintExposureCompensation", {0});
                    require(render(nullptr, false, "balance only") != a, "balance edit did not change normalization");
                    edit("PrintExposureCompensation", {1});
                    require(render() == a, "restoring balance did not restore Print A");
                    edit("PrintPreflash", {0.125});
                    require(render(nullptr, false, "active amount") != a, "active preflash amount did not change Print exposure");
                    edit("PrintPreflash", {0.05});
                    require(render() == a, "restoring preflash amount did not restore Print A");
                    edit("EnlargerY", {2.1234567890123});
                    const auto mainFilter = render(nullptr, false, "main filter");
                    require(mainFilter != a, "main filter edit did not change Print A");
                    std::cout << "preflash-cmy-active-main-filter " << Json(mainFilter).dump() << '\n';
                    edit("EnlargerY", {0.0});
                    require(render(nullptr, false, "restored main filter") == a, "restoring main filter did not restore Print A");
                    edit("PrintPreflashC", {10.0});
                    const auto cyan = render(nullptr, false, "flash cyan");
                    require(cyan != a && render(nullptr, false, "warm flash cyan") == cyan, "cyan flash edit must change and reuse pixels");
#if JUICER_DIAGNOSTICS_COMPILED
                    const auto lightsCyan = read_resident_print_lights(trace);
                    require(lightsCyan[0] == lightsA[0] && lightsCyan[1] != lightsA[1], "cyan changed the wrong resident light");
#endif
                    edit("PrintPreflashC", {0.0});
                    require(render(nullptr, false, "restored flash cyan") == a, "restoring cyan did not restore Print A");
                    edit("FilmProfileKey", {std::string("preflash_power_overflow")});
                    edit("ScanRoute", {std::string(test.route)});
                    const auto sourceReleases = host.image_release_count(effect, "Source");
                    const auto outputReleases = host.image_release_count(effect, "Output");
                    host.clear_calls();
                    require_cuda(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal), "observe rejected Print submissions");
                    const auto status = lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args());
                    cudaGraph_t graph = nullptr;
                    require_cuda(cudaStreamEndCapture(device.stream, &graph), "finish rejected Print submission observation");
                    std::size_t nodes = 0;
                    const auto nodeStatus = cudaGraphGetNodes(graph, nullptr, &nodes);
                    require_cuda(cudaGraphDestroy(graph), "destroy rejected Print submission graph");
                    require_cuda(nodeStatus, "read rejected Print submission graph");
                    require(status == kOfxStatErrFatal && nodes == 0, "Rust channel rejection submitted native work");
                    require(host.image_release_count(effect, "Source") == sourceReleases + 1 &&
                                host.image_release_count(effect, "Output") == outputReleases + 1,
                            "Rust channel rejection did not release both images once");
                    constexpr auto kPreflashFailure = "Film-Juicer could not compute the raw print preflash exposure.";
                    const auto messages = std::ranges::count_if(host.calls(), [&](const auto& call) {
                        if (call.operation != "message") {
                            return false;
                        }
                        require(call.property == kOfxMessageError && call.status == kOfxStatOK &&
                                    call.values == std::vector<InstanceValue>{std::string("FilmJuicerRenderAdmission"), std::string(kPreflashFailure)},
                                "the failed stock must report Rust preflash construction");
                        return true;
                    });
                    require(messages == 1, "the failed Print must deliver one admission message");
                    edit("FilmProfileKey", {std::string("kodak_portra_400")});
                    edit("ScanRoute", {std::string(test.route)});
                    require(render(nullptr, false, "A after rejection") == a, "rejecting the Rust channel changed warm A");
#if JUICER_DIAGNOSTICS_COMPILED
                    require(read_resident_print_lights(trace) == lightsA, "rejecting the Rust channel changed resident Print A light words");
#endif
                    edit("PrintPreflash", {0.125});
                    edit("FilmProfileKey", {std::string(kRetryFilm)});
                    edit("ScanRoute", {std::string(test.route)});
                    const auto retry = render(nullptr, false, "valid retry");
                    require(retry != a && render() == retry, "valid authored retry did not change and then reuse pixels");
                    edit("FilmProfileKey", {std::string("kodak_portra_400")});
                    edit("ScanRoute", {std::string(test.route)});
                    edit("PrintPreflash", {0.05});
                    edit("Exposure", {0.0});
                    require(render() == preflashed, "restoring exposure did not restore preflashed pixels");

                    edit("PrintGammaFactor", {1.4});
                    edit("PrintPreflashC", {25.0});
                    for (const bool diffuse : {false, true}) {
                        edit("PrintDiffusionEnabled", {static_cast<int>(diffuse)});
                        const auto grade = [&](std::string_view label) {
                            return render(nullptr, false, diffuse ? std::string_view{} : label);
                        };
                        const auto neutral = grade("neutral print tones");
                        edit(shadow.data(), {0.65});
                        const auto shadowOnly = grade("shadow compression");
                        edit(shadow.data(), {0.0});
                        edit(highlight.data(), {-0.35});
                        const auto highlightOnly = grade("highlight compression");
                        edit(shadow.data(), {0.65});
                        const auto combined = grade("both print tones");
                        require(shadowOnly != neutral && highlightOnly != neutral && combined != neutral &&
                                    combined != shadowOnly && combined != highlightOnly,
                                "print tone edits must change ordinary and diffused grades with gamma and colored flash");
                        require(grade("repeat print tones") == combined, "print tone repeat changed pixels");
                        edit(shadow.data(), {0.0});
                        edit(highlight.data(), {0.0});
                        require(grade("reset print tones") == neutral, "print tone reset must restore its own neutral grade");

                        if (!diffuse) {
                            edit(shadow.data(), {1.001});
                            const auto sourceBefore = host.image_release_count(effect, "Source");
                            const auto outputBefore = host.image_release_count(effect, "Output");
                            require(lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args()) == kOfxStatErrFatal &&
                                        host.image_release_count(effect, "Source") == sourceBefore + 1 &&
                                        host.image_release_count(effect, "Output") == outputBefore + 1,
                                    "invalid print tone must reject a warmed frame and release both images");
                            edit(shadow.data(), {0.0});
                            require(render() == neutral, "valid print tone must recover the warmed grade");
                        }
                        std::cout << (diffuse ? "Diffused" : "Ordinary") << " Print tone edits, repeat and reset passed with gamma 1.4 and cyan preflash\n";
                    }
                    edit("PrintDiffusionEnabled", {0});
                    edit("PrintPreflashC", {0.0});
                    edit("PrintGammaFactor", {1.0});
                    require(render() == preflashed, "restoring gamma and flash must restore the prior grade");
                }
                check_keyed_preflash(host, effect, route == 1, edit, render);
                require(render(nullptr, false, route == 1 ? "negative static flash restored" : "positive static flash restored") == preflashed,
                        "restoring the controls after keyed preflash changed the original grade");
                edit("PrintProfileKey", {std::string("fujifilm_crystal_archive_typeii")});
                const auto otherPaper = render();
                require(otherPaper != preflashed && render() == otherPaper, "paper edit did not change and then reuse output");
                edit("PrintProfileKey", {std::string("kodak_portra_endura")});
                require(render() == preflashed, "paper A/B/A render did not restore preflash output");
                edit("PrintPreflash", {0.0});
                require(render(&expected[route]) == ordinary, "disabling preflash did not restore specimen A");
            }
            edit("ScannerLensBlurSigmaPx", {0.6});
            const auto fused = render();
            require(fused != ordinary, "fused DIR scan skipped the scanner post stage");
            // A post stage with no spatial DIR carrier uses the density planes.
            edit("CouplersActive", {0});
            const auto plane = render();
            require(render() == plane, "repeat of materialized scan was unstable");
            edit("ScannerLensBlurSigmaPx", {0.0});
            edit("CouplersActive", {1});
            require(render(&expected[route]) == ordinary, "restoring the source schedule changed output");
            require(lifecycle.destroy(effect) == kOfxStatOK, "destroy edited-render effect");
            device.release_images();
        }
#if JUICER_DIAGNOSTICS_COMPILED
        check_print_and_film_transfers(trace, printRenders, captured);
#endif
        constexpr Case ramp{"print-tones-ramp", "negative-print", "NegativePrintScan", 1, 4, 64, 8};
        auto* rampEffect = host.create_effect();
        author_parameters(host, rampEffect, ramp);
        host.set_value(rampEffect, "GlareActive", {0});
        host.set_value(rampEffect, "OutputCctfEncoding", {0});
        require(lifecycle.call(kOfxActionCreateInstance, rampEffect) == kOfxStatOK, "create neutral ramp");
        lifecycle.created(rampEffect);
        auto rampSource = initial_source(ramp);
        constexpr auto width = static_cast<std::size_t>(ramp.width);
        constexpr auto components = static_cast<std::size_t>(ramp.components);
        constexpr auto pitch = width * components + kPitchPadding;
        for (int y = 0; y < ramp.height; ++y) {
            for (int x = 0; x < ramp.width; ++x) {
                const auto pixel = static_cast<std::size_t>(y) * pitch + static_cast<std::size_t>(x) * components;
                const auto gray = std::exp2(-10.0f + 11.0f * static_cast<float>(x) / static_cast<float>(ramp.width - 1));
                std::fill_n(rampSource.begin() + static_cast<std::ptrdiff_t>(pixel), 3, gray);
            }
        }
        const auto rampBytes = rampSource.size() * sizeof(float);
        require_cuda(cudaMalloc(&device.source, rampBytes), "allocate neutral ramp source");
        require_cuda(cudaMalloc(&device.destination, rampBytes), "allocate neutral ramp destination");
        configure(host, rampEffect, ramp, device);
        const auto renderRamp = [&] {
            return run_pass(driver, lifecycle, host, rampEffect, ramp, {rampSource}, device);
        };
        const auto neutralRamp = renderRamp();
        const auto patchMean = [&](std::span<const std::uint32_t> words, int column) {
            double sum = 0.0;
            for (const int y : {3, 4}) {
                for (int x = column - 1; x <= column + 1; ++x) {
                    const auto pixel = (static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)) * components;
                    for (std::size_t channel = 0; channel < 3; ++channel) {
                        const float value = std::bit_cast<float>(words[pixel + channel]);
                        require(value > 0.0f && value < 1.0f, "print-tone ramp patch must remain unclipped");
                        sum += value;
                    }
                }
            }
            return sum / 18.0;
        };
        constexpr std::array patchColumns{35, 55};
        for (std::size_t i = 0; i < ofx_test::kPrintToneParameters.size(); ++i) {
            const auto name = ofx_test::kPrintToneParameters[i];
            const auto edit = [&](double value) {
                host.set_value(rampEffect, name, {value});
                auto* const args = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, name.data()});
                require(lifecycle.call(kOfxActionInstanceChanged, rampEffect, args) == kOfxStatReplyDefault,
                        "edit print-tone ramp control");
            };
            const auto patch = [&](double value) {
                edit(value);
                return patchMean(renderRamp(), patchColumns[i]);
            };
            const double neutral = patchMean(neutralRamp, patchColumns[i]);
            const double negative = patch(-0.625);
            const double low = patch(0.60);
            const double fractional = patch(0.625);
            const double high = patch(0.65);
            const bool lighterToTheRight = i == 0;
            require(lighterToTheRight ? negative < neutral && neutral < low && low < fractional && fractional < high
                                      : negative > neutral && neutral > low && low > fractional && fractional > high,
                    std::string(name) + " failed the direction or fractional input check");
            edit(0.0);
            require(renderRamp() == neutralRamp, "reset must restore the neutral ramp");
            std::cout << name << " patch means (-0.625 / 0 / +0.60 / +0.625 / +0.65): "
                      << negative << " / " << neutral << " / " << low << " / " << fractional << " / " << high << '\n';
        }
        require(lifecycle.destroy(rampEffect) == kOfxStatOK, "destroy neutral ramp");
        device.release_images();
        check_timed_preflash_failures(driver, lifecycle, host, device, trace);
        check_first_restored_frames(driver, lifecycle, host, device);
        check_full_resolution_drag(driver, lifecycle, host, device, trace);
        check_typed_timed_frames(driver, lifecycle, host, device);
        check_wide_halation(driver, lifecycle, host, device);
        device.close();
        require(lifecycle.unload() == kOfxStatOK && !host.callback_error(), "unload edited-render module");
        module.close();
        restore.restore();
        return 0;
    }

    struct GrainLook {
        std::filesystem::path module, source, destination;
        int width, height;
        const char* profile;
        bool positive;
    };

    int grain_look(const GrainLook& request) {
        const auto& [path, sourcePath, destination, width, height, profile, positive] = request;
        require(width > 0 && height > 0 && width <= 16384 && height <= 16384, "invalid comparison raster");
        require(std::filesystem::create_directory(destination), "comparison destination already exists");
        const CudaDriver driver;
        driver.check(driver.init(0), "initialize CUDA for the grain comparison");
        CUcontext original = nullptr;
        driver.check(driver.getCurrent(&original), "read original CUDA context");
        ContextRestore restore(driver, original);
        require_cuda(cudaSetDevice(0), "select comparison CUDA device");
        Module module(path);
        const auto get = module.symbol<OfxPlugin* (*)(int)>("OfxGetPlugin");
        InstanceHost host;
        Lifecycle lifecycle(get(0), host);
        require(lifecycle.load() == kOfxStatOK, "load grain comparison module");
        require(lifecycle.call(kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args()) == kOfxStatOK,
                "describe grain comparison context");

        const auto rowWords = static_cast<std::size_t>(width) * 4;
        const auto rowBytes = static_cast<std::streamsize>(rowWords * sizeof(float));
        const auto pitch = rowWords + kPitchPadding;
        std::vector<float> source(pitch * height);
        std::ifstream input(sourcePath, std::ios::binary);
        for (int y = 0; y < height; ++y) {
            require(static_cast<bool>(input.read(reinterpret_cast<char*>(source.data() + pitch * y), rowBytes)),
                    "comparison source must contain a complete linear BT.2020 Float32 RGBA raster");
        }
        require(input.peek() == std::ifstream::traits_type::eof(), "comparison source has trailing bytes");

        DeviceBuffers device;
        require_cuda(cudaStreamCreateWithFlags(&device.stream, cudaStreamNonBlocking), "create comparison stream");
        const auto bytes = source.size() * sizeof(float);
        require_cuda(cudaMalloc(&device.source, bytes), "allocate comparison source");
        require_cuda(cudaMalloc(&device.destination, bytes), "allocate comparison destination");
        const auto routes = positive
                                ? std::array{std::pair{"direct", "PositiveDirectScan"}, std::pair{"print", "PositivePrintScan"}}
                                : std::array{std::pair{"direct", "NegativeDirectScan"}, std::pair{"print", "NegativePrintScan"}};
        for (const auto& [name, route] : routes) {
            const Case test{name, name, route, 0, 4, width, height, 1, 37.0};
            auto* effect = host.create_effect();
            require(host.value(effect, "GrainModel") == std::vector<InstanceValue>{std::string("current")},
                    "comparison requires the Legacy descriptor default");
            host.set_value(effect, "CameraAutoExposure", {0});
            host.set_value(effect, "CameraFilmFormatPreset", {2});
            host.set_value(effect, "CameraFilmFormatMm", {36.0});
            host.set_value(effect, "FilmProfileKey", {std::string(profile)});
            host.set_value(effect, "ScanRoute", {std::string(route)});
            require(host.value(effect, "ScanRoute") == std::vector<InstanceValue>{std::string(route)},
                    "comparison did not select the intended route");
            host.set_value(effect, "InputColorSpace", {1});
            host.set_value(effect, "ScannerUnsharpMask", {0.0, 0.0});
            host.set_value(effect, "GrainActive", {positive ? 0 : 1});
            require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create grain comparison effect");
            lifecycle.created(effect);
            configure(host, effect, test, device);
            const auto initial = run_pass(driver, lifecycle, host, effect, test, {source}, device);
            host.set_value(effect, "GrainModel", {std::string("film_v1")});
            auto* args = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "GrainModel"});
            require(lifecycle.call(kOfxActionInstanceChanged, effect, args) == kOfxStatReplyDefault, "select Grain v2");
            if (positive) {
                host.set_value(effect, "GrainActive", {1});
                args = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "GrainActive"});
                require(lifecycle.call(kOfxActionInstanceChanged, effect, args) == kOfxStatReplyDefault, "enable positive grain");
            }
            const auto film = run_pass(driver, lifecycle, host, effect, test, {source}, device);
            require(film != initial, "grain comparison produced equal words");
            for (const auto& [engine, words] : std::array{
                     std::pair{positive ? "clean" : "legacy", &initial}, std::pair{"grain-v2", &film}}) {
                std::ofstream stream(destination / (std::string(name) + "-" + engine + ".f32"), std::ios::binary);
                stream.write(reinterpret_cast<const char*>(words->data()),
                             static_cast<std::streamsize>(words->size() * sizeof(std::uint32_t)));
                require(static_cast<bool>(stream), "write grain comparison output");
            }
            require(lifecycle.destroy(effect) == kOfxStatOK, "destroy grain comparison effect");
        }
        device.close();
        require(lifecycle.unload() == kOfxStatOK && !host.callback_error(), "unload grain comparison module");
        module.close();
        restore.restore();
        return 0;
    }

    struct GrainBankFailureInputs {
        std::filesystem::path module;
        std::filesystem::path artifacts;
        const char* bankDirectory;
        const char* profile;
        bool positive;
    };

    std::filesystem::file_type plain_file_type(const std::filesystem::path& path) {
        namespace fs = std::filesystem;
        const auto type = fs::symlink_status(path).type();
        if (type == fs::file_type::not_found) {
            return type;
        }
        require(type == fs::file_type::regular || type == fs::file_type::directory,
                "unexpected bundle member type: " + path.string());
#ifdef _WIN32
        const auto attributes = GetFileAttributesW(path.c_str());
        require(attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_REPARSE_POINT) == 0,
                "invalid or reparse-point bundle member: " + path.string());
#endif
        return type;
    }

    void check_directory_path(const std::filesystem::path& path, bool create) {
        namespace fs = std::filesystem;
        require(path.is_absolute() && path == path.lexically_normal(), "expected normalized absolute bundle path");
        auto current = path.root_path();
        for (const auto& part : path.relative_path()) {
            current /= part;
            const auto type = plain_file_type(current);
            if (type == fs::file_type::not_found && create) {
                require(fs::create_directory(current), "could not create fixture parent: " + current.string());
            } else {
                require(type == fs::file_type::directory, "expected fixture directory: " + current.string());
            }
        }
    }

    std::map<std::filesystem::path, std::filesystem::file_type> bundle_members(const std::filesystem::path& root) {
        std::map<std::filesystem::path, std::filesystem::file_type> members;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
            const auto type = plain_file_type(entry.path());
            const auto relative = entry.path().lexically_relative(root);
            require(!relative.empty() && relative.is_relative() && *relative.begin() != ".." &&
                        (type == std::filesystem::file_type::directory || type == std::filesystem::file_type::regular) &&
                        members.emplace(relative, type).second,
                    "invalid or duplicate bundle member: " + entry.path().string());
        }
        return members;
    }

    bool link_unavailable(const std::error_code& error) {
        if (error == std::errc::cross_device_link || error == std::errc::operation_not_supported ||
            error == std::errc::function_not_supported) {
            return true;
        }
#ifdef _WIN32
        return error.category() == std::system_category() &&
               (error.value() == ERROR_NOT_SAME_DEVICE || error.value() == ERROR_NOT_SUPPORTED ||
                error.value() == ERROR_INVALID_FUNCTION);
#else
        return false;
#endif
    }

    void create_empty_bank(const std::filesystem::path& path) {
#ifdef _WIN32
        auto* const file = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        require(file != INVALID_HANDLE_VALUE, "cannot exclusively create empty bank: " + path.string());
        require(CloseHandle(file) != 0, "cannot close empty bank: " + path.string());
#else
        const int file = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        require(file >= 0, "cannot exclusively create empty bank: " + path.string());
        require(close(file) == 0, "cannot close empty bank: " + path.string());
#endif
    }

    bool matching_file_bytes(const std::filesystem::path& lhs, const std::filesystem::path& rhs) {
        std::ifstream original(lhs, std::ios::binary);
        std::ifstream duplicate(rhs, std::ios::binary);
        require(original && duplicate, "open copied fixture file for verification: " + rhs.string());
        std::array<char, 65536> originalBytes{}, duplicateBytes{};
        for (;;) {
            original.read(originalBytes.data(), originalBytes.size());
            duplicate.read(duplicateBytes.data(), duplicateBytes.size());
            if (original.gcount() != duplicate.gcount() ||
                !std::equal(originalBytes.begin(), originalBytes.begin() + original.gcount(), duplicateBytes.begin())) {
                return false;
            }
            if (!original || !duplicate) {
                return original.eof() && duplicate.eof() && !original.bad() && !duplicate.bad();
            }
        }
    }

    std::filesystem::path isolate_grain_bank(const GrainBankFailureInputs& input, const ScratchBundle& scratch, bool missing) {
        namespace fs = std::filesystem;
        const auto module = fs::absolute(input.module).lexically_normal();
        const auto product = module.parent_path().parent_path().parent_path();
        const auto moduleMember = module.lexically_relative(product);
        const auto bundle = scratch.directory() / product.filename();
        const auto bank = fs::path("Contents/Resources/grain") / input.bankDirectory;
        const auto omitted = bank / "sums.f32";
        const auto records = bank / "records.f32";
        const auto manifest = bank / "manifest.json";
        auto expected = bundle_members(product);
        for (const auto& file : {moduleMember, omitted, records, manifest}) {
            require(expected.contains(file) && expected.at(file) == fs::file_type::regular,
                    "missing regular file in staged bundle: " + file.string());
        }
        const auto catalog = Json::parse(std::ifstream(product / manifest));
        require(catalog.at("version") == 1 && catalog.at("stock") == input.profile &&
                    catalog.at("provenance").at("polarity") == (input.positive ? "positive" : "negative") &&
                    catalog.at("records") == "records.f32" && catalog.at("sums") == "sums.f32" &&
                    std::string_view(input.profile) != "kodak_portra_400",
                "bank fault registration differs from the staged stock catalog");
        // Grain v2 has three records, each with three density words and 17 levels.
        constexpr std::uintmax_t kRecordsBytes = sizeof(float) * 3 * (3 + 17);
        require(fs::file_size(product / records) == kRecordsBytes &&
                    std::ifstream(product / records, std::ios::binary).peek() != std::char_traits<char>::eof(),
                "invalid staged grain bank records");
        require(fs::create_directory(bundle), "create private bank bundle root: " + bundle.string());
        std::set<fs::path> copied;
        std::uintmax_t copyBytes = 0;
        for (const auto& [relative, type] : expected) {
            if (relative == omitted) {
                continue;
            }
            const auto source = product / relative;
            const auto target = bundle / relative;
            if (type == fs::file_type::directory) {
                require(fs::create_directory(target), "fixture directory collision: " + target.string());
                continue;
            }
            require(!fs::equivalent(source, product / omitted), "staged file aliases the fault target: " + source.string());
            std::error_code error;
#ifdef _WIN32
            constexpr bool privateModule = false;
#else
            // Linux can retain the first mapping after dlclose. The second Load
            // needs a new inode so dlopen cannot return the first module path.
            const bool privateModule = !missing && relative == moduleMember;
#endif
            if (!privateModule) {
                fs::create_hard_link(source, target, error);
                if (!error) {
                    continue;
                }
                if (!link_unavailable(error)) {
                    throw fs::filesystem_error("link immutable fixture member", source, target, error);
                }
            }
            require(fs::copy_file(source, target), "copy private fixture member: " + target.string());
            const auto bytes = fs::file_size(target);
            copyBytes += bytes;
            copied.insert(relative);
            std::cout << "Bank private copy " << relative << " bytes=" << bytes
                      << " reason=" << (privateModule ? "distinct OFX loader identity" : error.message()) << '\n';
        }
        if (missing) {
            expected.erase(omitted);
        } else {
            create_empty_bank(bundle / omitted);
        }
        require(bundle_members(bundle) == expected, "scratch membership differs beyond the bank fault");
        for (const auto& [relative, type] : expected) {
            if (type != fs::file_type::regular) {
                continue;
            }
            const auto target = bundle / relative;
            const bool linked = fs::equivalent(product / relative, target);
            if (relative == omitted) {
                require(!linked && fs::hard_link_count(target) == 1 && fs::file_size(target) == 0,
                        "empty bank fault must be private");
            } else if (copied.contains(relative)) {
                require(!linked && matching_file_bytes(product / relative, target),
                        "private copy differs from staged member: " + target.string());
            } else {
                require(linked, "fixture link identity changed: " + target.string());
            }
        }
        require(Json::parse(std::ifstream(bundle / manifest)) == catalog &&
                    std::ifstream(bundle / records, std::ios::binary).peek() != std::char_traits<char>::eof(),
                "scratch manifest and records must remain readable");
        std::cout << "Bank scratch " << bundle << " private copy bytes=" << copyBytes << '\n';
        return bundle / moduleMember;
    }

    void check_bank_module_path(const Module& module, const std::filesystem::path& expected) {
        const auto actual = std::filesystem::absolute(module.loaded_path()).lexically_normal();
        const auto resources = [](const std::filesystem::path& path) {
            return path.parent_path().parent_path() / "Resources";
        };
        const auto samePath = [](const std::filesystem::path& left, const std::filesystem::path& right) {
#ifdef _WIN32
            return CompareStringOrdinal(left.c_str(), -1, right.c_str(), -1, TRUE) == CSTR_EQUAL;
#else
            return left == right;
#endif
        };
        require(samePath(actual, expected) && samePath(resources(actual), resources(expected)),
                "bank fixture mapped " + actual.string() + " instead of " + expected.string());
    }

    int grain_bank_failure(const GrainBankFailureInputs& input) {
        const std::string_view directory = input.bankDirectory;
        require(!directory.empty() && directory.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") == std::string_view::npos,
                "expected a grain bank directory name");
        const auto product = std::filesystem::absolute(input.module).lexically_normal().parent_path().parent_path().parent_path();
        const auto artifacts = std::filesystem::absolute(input.artifacts).lexically_normal();
        check_directory_path(product, false);
        const auto stage = product.parent_path();
        const auto relative = std::filesystem::relative(artifacts, stage);
        require((!relative.empty() && *relative.begin() == "..") ||
                    (relative.empty() && artifacts.root_name() != stage.root_name()),
                "bank fixture scratch must be outside the staged bundle");
        check_directory_path(artifacts, true);
        const CudaDriver driver;
        driver.check(driver.init(0), "initialize CUDA driver");
        CUcontext original = nullptr;
        driver.check(driver.getCurrent(&original), "read original CUDA context");
        ContextRestore restore(driver, original);
        require_cuda(cudaSetDevice(0), "select CUDA device");
        for (const bool missing : {true, false}) {
            ScratchBundle scratch(artifacts, input.bankDirectory, ScratchBundle::OnFailure::Retain);
            const auto modulePath = isolate_grain_bank(input, scratch, missing);
            Module module(modulePath);
            check_bank_module_path(module, modulePath);
            InstanceHost host;
            Lifecycle lifecycle(check_discovery(module, modulePath, "com.juicer.Juicer"), host);
            require(lifecycle.load() == kOfxStatOK, "load grain bank failure fixture");
            require(lifecycle.call(kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args()) == kOfxStatOK,
                    "describe grain bank failure fixture");
            for (const bool print : {false, true}) {
                const Case test{"grain-bank-failure", print ? "negative-print" : "negative-direct", print ? "NegativePrintScan" : "NegativeDirectScan", 0, 4, 1920, 96};
                const auto* failingRoute = test.route;
                if (input.positive) {
                    failingRoute = print ? "PositivePrintScan" : "PositiveDirectScan";
                }
                auto* effect = host.create_effect();
                author_parameters(host, effect, test);
                host.set_value(effect, "GrainActive", {1});
                host.set_value(effect, "GrainModel", {std::string("film_v1")});
                require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create grain bank failure effect");
                lifecycle.created(effect);
                const auto source = initial_source(test);
                DeviceBuffers device;
                require_cuda(cudaStreamCreateWithFlags(&device.stream, cudaStreamNonBlocking), "create grain bank failure stream");
                const auto bytes = source.size() * sizeof(float);
                require_cuda(cudaMalloc(&device.source, bytes), "allocate grain bank failure source");
                require_cuda(cudaMalloc(&device.destination, bytes), "allocate grain bank failure destination");
                configure(host, effect, test, device);
                auto render = [&] {
                    return run_pass(driver, lifecycle, host, effect, test, {source}, device);
                };
                auto change = [&](const char* name, std::vector<InstanceValue> value) {
                    host.set_value(effect, name, std::move(value));
                    auto* args = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, name});
                    require(lifecycle.call(kOfxActionInstanceChanged, effect, args) == kOfxStatReplyDefault,
                            "edit grain bank failure control");
                };
                const auto portra = render();
                change("FilmProfileKey", {std::string(input.profile)});
                change("ScanRoute", {std::string(failingRoute)});
                require(host.value(effect, "FilmProfileKey") == std::vector<InstanceValue>{std::string(input.profile)} &&
                            host.value(effect, "ScanRoute") == std::vector<InstanceValue>{std::string(failingRoute)} &&
                            !host.callback_error(),
                        "bank fault did not select the intended profile and route");
                host.clear_calls();
                const auto sourceBefore = host.image_release_count(effect, "Source");
                const auto outputBefore = host.image_release_count(effect, "Output");
                require(lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args()) == kOfxStatErrFatal,
                        "invalid grain bank must fail render admission");
                require(host.image_release_count(effect, "Source") == sourceBefore + 1 &&
                            host.image_release_count(effect, "Output") == outputBefore + 1,
                        "invalid grain bank render did not release each image once");
                const auto expected = std::string("Grain v2 for ") + input.profile +
                                      (missing ? ": resource:" : ": invalid word count");
                const auto messages = std::ranges::count_if(host.calls(), [&expected](const auto& call) {
                    if (call.operation != "message") {
                        return false;
                    }
                    require(call.property == kOfxMessageError && call.status == kOfxStatOK && call.values.size() == 2 &&
                                call.values[0] == InstanceValue{std::string("FilmJuicerRenderAdmission")} &&
                                std::get<std::string>(call.values[1]).find(expected) != std::string::npos,
                            "grain bank failure lost the stock or asset error");
                    return true;
                });
                require(messages == 1 && !host.callback_error(), "expected one grain bank admission error");
                change("FilmProfileKey", {std::string("kodak_portra_400")});
                change("ScanRoute", {std::string(test.route)});
                require(host.value(effect, "FilmProfileKey") == std::vector<InstanceValue>{std::string("kodak_portra_400")} &&
                            host.value(effect, "ScanRoute") == std::vector<InstanceValue>{std::string(test.route)},
                        "bank recovery did not restore the Portra profile and route");
                require(render() == portra, "Portra did not recover its exact pixels after grain bank failure");
                require(lifecycle.destroy(effect) == kOfxStatOK, "destroy grain bank failure effect");
                device.close();
                device.release_images();
                std::cout << (missing ? "Missing " : "Truncated ") << input.profile << " bank rejected on "
                          << failingRoute << "; Portra pixels restored\n";
            }
            require(lifecycle.unload() == kOfxStatOK && !host.callback_error(), "unload grain bank failure fixture");
            module.close();
            scratch.remove();
        }
        restore.restore();
        return 0;
    }

    int portra_print_diffusion(const std::filesystem::path& path) {
        const CudaDriver driver;
        driver.check(driver.init(0), "initialize CUDA driver");
        CUcontext original = nullptr;
        driver.check(driver.getCurrent(&original), "read original CUDA context");
        const ContextRestore restore(driver, original);
        require_cuda(cudaSetDevice(0), "select CUDA device");
        Module module(path);
        InstanceHost host;
        Lifecycle lifecycle(check_discovery(module, path, "com.juicer.Juicer"), host);
#ifdef _WIN32
        require(!GetModuleHandleW(L"cufft64_12.dll"), "cuFFT already mapped before Portra Load");
#endif
        require(lifecycle.load() == kOfxStatOK, "load staged Portra diffusion effect");
#ifdef _WIN32
        require(GetModuleHandleW(L"cufft64_12.dll") != nullptr, "Portra Load did not map cuFFT");
#endif
        require(lifecycle.call(kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args()) == kOfxStatOK,
                "describe staged Portra diffusion effect");
        const Case test{"portra-print-diffusion", "negative-print", "NegativePrintScan", 0, 4, 16000, 16};
        auto* effect = host.create_effect();
        author_parameters(host, effect, test);
        host.set_value(effect, "GlareActive", {0});
        host.set_value(effect, "CameraFilmFormatMm", {8.0});
        host.set_value(effect, "GrainModel", {std::string("film_v1")});
        host.set_value(effect, "GrainActive", {1});
        host.set_value(effect, "FilmGrainAmountEv", {3.0});
        host.set_value(effect, "FilmGrainTexelPitchUm", {0.5});
        host.set_value(effect, "FilmGrainChromaFraction", {0.0});
        require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create Portra diffusion effect");
        lifecycle.created(effect);

        const auto source = initial_source(test);
        const auto bytes = source.size() * sizeof(float);
        DeviceBuffers device;
        require_cuda(cudaStreamCreateWithFlags(&device.stream, cudaStreamNonBlocking), "create Portra diffusion stream");
        require_cuda(cudaMalloc(&device.source, bytes), "allocate Portra diffusion source");
        require_cuda(cudaMalloc(&device.destination, bytes), "allocate Portra diffusion destination");
        configure(host, effect, test, device);
        host.set_property(host.action_args(), kOfxPropTime, {37.375});
        const auto edit = [&](const char* name, InstanceValue value) {
            host.set_value(effect, name, {std::move(value)});
            auto* args = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, name});
            require(lifecycle.call(kOfxActionInstanceChanged, effect, args) == kOfxStatReplyDefault,
                    std::string("edit Portra diffusion control ") + name);
        };
        const auto render = [&] {
            return run_pass(driver, lifecycle, host, effect, test, {source}, device);
        };
        const auto ordinary = render();
        edit("PrintDiffusionEnabled", 1);
        const auto diffused = render();
        require(diffused != ordinary, "enlarger diffusion must change the normal Portra pixels");
        std::cout << "Normal one-texel Portra Print render with active diffusion completed\n";

        edit("PrintPreflash", 1e33);
        const std::vector<float> canaries(source.size(), kDestinationCanary);
        std::vector<float> output(source.size());
        require_cuda(cudaMemcpyAsync(device.destination, canaries.data(), bytes, cudaMemcpyHostToDevice, device.stream),
                     "reset extreme preflash output");
        const auto sourceBefore = host.image_release_count(effect, "Source");
        const auto outputBefore = host.image_release_count(effect, "Output");
        host.clear_calls();
        const auto status = lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args());
        require_cuda(cudaStreamSynchronize(device.stream), "complete extreme preflash render stream");
        require_cuda(cudaMemcpy(output.data(), device.destination, bytes, cudaMemcpyDeviceToHost), "read extreme preflash output");
        const auto expectedError = std::ranges::any_of(host.calls(), [](const auto& call) {
            return call.operation == "message" && call.values.size() == 2 &&
                   call.values[0] == InstanceValue{std::string("FilmJuicerFilmRenderFailure")} &&
                   std::get<std::string>(call.values[1]).find("enlarger diffusion exceeds the Float32 transform range") != std::string::npos;
        });
        const bool released = host.image_release_count(effect, "Source") == sourceBefore + 1 &&
                              host.image_release_count(effect, "Output") == outputBefore + 1;
        const bool callbacksOk = !host.callback_error();
        const bool untouched = output == canaries;
        const bool finiteOutput = std::ranges::all_of(output, [](float value) {
            return std::isfinite(value);
        });
        std::cout << Json{{"preflash", 1e33},
                          {"sample_width", 1.0},
                          {"ofx_status", status},
                          {"expected_diagnostic", expectedError},
                          {"destination_untouched", untouched},
                          {"finite_output", finiteOutput},
                          {"released_both_images_once", released}}
                         .dump()
                  << '\n';
        edit("PrintPreflash", 0.0);
        require(render() == diffused, "restoring preflash must recover the exact paused diffusion frame");
        std::cout << "Original paused Portra diffusion frame recovered word for word\n";
        require(status == kOfxStatErrFatal && expectedError && released && untouched && callbacksOk,
                "extreme preflash must be rejected before writing pixels");
        // The large Print witness can wait for exposure range readback and
        // scratch retirement in Render. Warm camera diffusion on a small
        // direct frame so the gate can remain closed until terminal actions.
        const Case warmTest{"portra-fft-teardown", "negative-direct", "NegativeDirectScan", 0, 4, 192, 96};
        edit("ScanRoute", std::string(warmTest.route));
        edit("PrintDiffusionEnabled", 0);
        edit("CameraDiffusionEnabled", 1);
        edit("GrainActive", 0);
        configure(host, effect, warmTest, device);
        host.set_property(host.action_args(), kOfxPropTime, {37.375});
        const auto warmSource = initial_source(warmTest);
        (void)run_pass(driver, lifecycle, host, effect, warmTest, {warmSource}, device);
        // The first pass retires the large Print frame's DIR tables. Let the
        // next pass collect them after stream completion, before closing the gate.
        (void)run_pass(driver, lifecycle, host, effect, warmTest, {warmSource}, device);
        {
            StreamGate gate(device.stream);
            require(lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args()) == kOfxStatOK,
                    "submit warm FFT with gated stream");
            require(cudaStreamQuery(device.stream) == cudaErrorNotReady && !gate.timed_out(),
                    "warm FFT was not outstanding on return");
            std::latch teardown(1);
            const std::jthread release([&] {
                teardown.wait();
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                gate.open();
            });
            std::cout << "Warm FFT pending at teardown entry\n"
                      << std::flush;
            teardown.count_down();
            require(lifecycle.destroy(effect) == kOfxStatOK, "destroy Portra diffusion effect");
            require(lifecycle.unload() == kOfxStatOK, "unload Portra diffusion runtime");
            require(cudaStreamQuery(device.stream) == cudaSuccess && !gate.timed_out(),
                    "Portra runtime returned before finishing the outstanding FFT");
            std::cout << "Warm FFT stream complete at Unload return\n"
                      << std::flush;
        }
        device.close();
        module.close();
#ifdef _WIN32
        require(!GetModuleHandleW(L"cufft64_12.dll") && !GetModuleHandleW(L"juicer.ofx"),
                "Portra module or sibling remained mapped after close");
#endif
        return 0;
    }

    enum class GrainV2Witness : std::uint8_t {
        Baseline,
        Thumbnails,
        XtraAndUltraMax,
        VeritaAndVision3,
        Provia,
        Ektachrome,
        Kodachrome,
        Velvia,
        Vision3Daylight50AndTungsten200,
        Portra160,
        Portra800,
        Portra800Pushes
    };

    bool runs_grain_scenario(GrainV2Witness witness, GrainScenario scenario) {
        switch (witness) {
            case GrainV2Witness::Baseline:
                return scenario != GrainScenario::UnitFootprintHighGain && scenario != GrainScenario::Thumbnails;
            case GrainV2Witness::Thumbnails:
                return scenario == GrainScenario::Thumbnails;
            case GrainV2Witness::XtraAndUltraMax:
                return scenario == GrainScenario::Hd || scenario == GrainScenario::SmallFormatHighGain;
            case GrainV2Witness::VeritaAndVision3:
            case GrainV2Witness::Vision3Daylight50AndTungsten200:
                return scenario == GrainScenario::Hd || scenario == GrainScenario::SmallFormatHighGain ||
                       scenario == GrainScenario::UnitFootprintHighGain;
            case GrainV2Witness::Portra160:
            case GrainV2Witness::Portra800:
                return scenario == GrainScenario::Hd || scenario == GrainScenario::UnitFootprintHighGain ||
                       scenario == GrainScenario::EightMmProxy;
            case GrainV2Witness::Portra800Pushes:
                return scenario == GrainScenario::Hd || scenario == GrainScenario::UnitFootprintHighGain;
            case GrainV2Witness::Provia:
            case GrainV2Witness::Ektachrome:
            case GrainV2Witness::Kodachrome:
            case GrainV2Witness::Velvia:
                return true;
        }
        return false;
    }

    struct ExpectedGrainCase {
        std::string id;
        std::string route;
        std::string_view routeControl;
        GrainScenario scenario;
        int width, height;
    };

    std::vector<ExpectedGrainCase> expected_grain_cases(GrainV2Witness witness, std::string_view thumbnailRoute) {
        struct Raster {
            GrainScenario scenario;
            int width, height;
            std::string_view direct, print;
        };
        // This order and these dimensions are independent of the case catalog
        // and its scenario selector. Empty suffixes omit a single route.
        constexpr std::array rasters{
            Raster{GrainScenario::ProxySequence, 1208, 504, "quarter-size-half", "proxy-sequence"},
            Raster{GrainScenario::Hd, 1920, 1080, "hd", "hd"},
            Raster{GrainScenario::FullRaster, 3840, 2160, "uhd", "uhd"},
            Raster{GrainScenario::FullRaster, 4832, 2016, "4832", "4832"},
            Raster{GrainScenario::Portrait, 5299, 7418, "", "portrait"},
            Raster{GrainScenario::SmallerFormats, 4832, 2016, "smaller-formats", "smaller-formats"},
            Raster{GrainScenario::LargerFormats, 92, 46, "larger-formats", "larger-formats"},
            Raster{GrainScenario::Thumbnails, 92, 46, "thumbnails", "thumbnails"},
            Raster{GrainScenario::EightMmProxy, 32, 16, "8mm-proxy", "8mm-proxy"},
            Raster{GrainScenario::ClippedQuarter, 1208, 2, "clipped-quarter", "clipped-quarter"},
            Raster{GrainScenario::TimeEndpoint, 1920, 1080, "time-endpoint", "time-endpoint"},
            Raster{GrainScenario::SmallFormatHighGain, 4832, 96, "small-format-high-gain", "small-format-high-gain"},
            Raster{GrainScenario::UnitFootprintHighGain, 16000, 96, "unit-footprint-high-gain", "unit-footprint-high-gain"},
        };
        std::vector<ExpectedGrainCase> cases;
        const auto append = [&](const Raster& raster, bool positive) {
            for (const bool print : {false, true}) {
                const auto suffix = print ? raster.print : raster.direct;
                const auto route = std::string(positive ? "positive-" : "negative-") + (print ? "print" : "direct");
                if (!suffix.empty() && (thumbnailRoute.empty() || thumbnailRoute == route)) {
                    constexpr std::array<std::string_view, 4> controls{
                        "NegativeDirectScan", "NegativePrintScan", "PositiveDirectScan", "PositivePrintScan"};
                    cases.push_back({route + "-" + std::string(suffix), route, controls[2 * static_cast<unsigned>(positive) + static_cast<unsigned>(print)], raster.scenario, raster.width, raster.height});
                }
            }
        };
        const auto add = [&](std::initializer_list<GrainScenario> scenarios, bool positive = false) {
            for (const auto scenario : scenarios) {
                for (const auto& raster : rasters) {
                    if (raster.scenario == scenario) {
                        append(raster, positive);
                    }
                }
            }
        };
        switch (witness) {
            case GrainV2Witness::Baseline:
                add({GrainScenario::ProxySequence, GrainScenario::Hd, GrainScenario::FullRaster, GrainScenario::Portrait, GrainScenario::SmallerFormats, GrainScenario::LargerFormats, GrainScenario::EightMmProxy, GrainScenario::ClippedQuarter, GrainScenario::TimeEndpoint, GrainScenario::SmallFormatHighGain});
                break;
            case GrainV2Witness::Thumbnails:
                add({GrainScenario::Thumbnails});
                break;
            case GrainV2Witness::XtraAndUltraMax:
                add({GrainScenario::Hd, GrainScenario::SmallFormatHighGain});
                break;
            case GrainV2Witness::VeritaAndVision3:
            case GrainV2Witness::Vision3Daylight50AndTungsten200:
                add({GrainScenario::Hd, GrainScenario::SmallFormatHighGain, GrainScenario::UnitFootprintHighGain});
                break;
            case GrainV2Witness::Portra160:
            case GrainV2Witness::Portra800:
                add({GrainScenario::Hd, GrainScenario::EightMmProxy, GrainScenario::UnitFootprintHighGain});
                break;
            case GrainV2Witness::Portra800Pushes:
                add({GrainScenario::Hd, GrainScenario::UnitFootprintHighGain});
                break;
            case GrainV2Witness::Provia:
            case GrainV2Witness::Ektachrome:
            case GrainV2Witness::Kodachrome:
            case GrainV2Witness::Velvia:
                add({GrainScenario::Hd, GrainScenario::SmallFormatHighGain, GrainScenario::UnitFootprintHighGain, GrainScenario::EightMmProxy}, true);
                break;
        }
        return cases;
    }

    struct GrainSelection {
        std::string_view stock;
        std::string_view route = ""; // Empty uses the case's route control.
    };

    std::vector<GrainSelection> expected_grain_selections(GrainV2Witness witness, const ExpectedGrainCase& test, bool captureFrames) {
        constexpr auto* portra = "kodak_portra_400";
        constexpr auto* gold = "kodak_gold_200";
        constexpr auto* ektar = "kodak_ektar_100";
        constexpr auto* provia = "fujifilm_provia_100f";
        constexpr auto* ektachrome = "kodak_ektachrome_100";
        constexpr auto* kodachrome = "kodak_kodachrome_64";
        constexpr auto* velvia = "fujifilm_velvia_100";
        const bool print = test.route.ends_with("-print");
        const auto* negativeRoute = print ? "NegativePrintScan" : "NegativeDirectScan";
        const auto* positiveRoute = print ? "PositivePrintScan" : "PositiveDirectScan";
        const bool hd = test.scenario == GrainScenario::Hd;
        // Include each recovery and saved-route edit in order. The expected
        // controls come from the case table, independently of the edit callers.
        switch (witness) {
            case GrainV2Witness::Baseline:
                switch (test.scenario) {
                    case GrainScenario::Hd:
                        return {{ektar}, {gold}, {velvia}, {gold}, {ektachrome, positiveRoute}, {ektachrome}, {gold}, {ektar}, {"fujifilm_c200"}, {"fujifilm_pro_400h"}, {"fujifilm_c200"}, {"fujifilm_pro_400h"}, {ektar}, {gold}, {portra}};
                    case GrainScenario::SmallFormatHighGain:
                        return {{gold}, {ektar}, {portra}};
                    case GrainScenario::EightMmProxy:
                        return {{gold}, {ektar}};
                    case GrainScenario::LargerFormats:
                        return {{ektar}, {portra}};
                    default:
                        return {};
                }
            case GrainV2Witness::Thumbnails:
                return {};
            case GrainV2Witness::XtraAndUltraMax:
                if (hd) {
                    return {{"fujifilm_xtra_400"}, {"kodak_ultramax_400"}, {"fujifilm_xtra_400"}, {portra}};
                }
                return {{"fujifilm_xtra_400"}, {"kodak_ultramax_400"}, {"fujifilm_xtra_400"}};
            case GrainV2Witness::VeritaAndVision3:
                if (hd) {
                    return {{portra}, {"kodak_verita_200d"}, {"kodak_vision3_250d"}, {"kodak_vision3_500t"}, {"kodak_verita_200d"}, {portra}};
                }
                return {{"kodak_verita_200d"}, {"kodak_vision3_250d"}, {"kodak_vision3_500t"}};
            case GrainV2Witness::Vision3Daylight50AndTungsten200:
                if (hd) {
                    return {{"kodak_vision3_250d"}, {"kodak_vision3_50d"}, {"kodak_vision3_200t"}, {"kodak_vision3_50d"}, {"kodak_vision3_250d"}};
                }
                return {{"kodak_vision3_50d"}, {"kodak_vision3_200t"}};
            case GrainV2Witness::Portra160:
            case GrainV2Witness::Portra800: {
                const auto* trial = witness == GrainV2Witness::Portra160 ? "kodak_portra_160" : "kodak_portra_800";
                if (test.scenario == GrainScenario::EightMmProxy) {
                    return {{trial}, {gold}, {ektar}};
                }
                if (!hd) {
                    return {{trial}};
                }
                if (captureFrames) {
                    return {{portra}, {trial}, {portra}, {trial}, {portra}};
                }
                return {{portra}, {trial}, {portra}, {trial}};
            }
            case GrainV2Witness::Portra800Pushes:
                if (hd) {
                    return {{"kodak_portra_800"}, {"kodak_portra_800_push1"}, {"kodak_portra_800_push2"}, {"kodak_portra_800_push1"}, {"kodak_portra_800"}};
                }
                return {{"kodak_portra_800_push1"}, {"kodak_portra_800_push2"}};
            case GrainV2Witness::Provia:
                if (hd) {
                    return {{portra, negativeRoute}, {provia}, {portra, negativeRoute}, {provia}, {velvia}, {provia}};
                }
                return {{provia}};
            case GrainV2Witness::Ektachrome:
                if (hd) {
                    return {{provia}, {ektachrome}, {provia}, {ektachrome}, {portra, negativeRoute}, {velvia}, {ektachrome}};
                }
                return {{ektachrome}};
            case GrainV2Witness::Kodachrome:
                if (hd) {
                    return {{ektachrome}, {kodachrome}, {ektachrome}, {kodachrome}, {kodachrome, negativeRoute}, {kodachrome}, {portra, negativeRoute}, {velvia}, {kodachrome}};
                }
                return {{kodachrome}};
            case GrainV2Witness::Velvia:
                if (hd) {
                    return {{provia}, {velvia}, {provia}, {velvia}, {velvia, negativeRoute}, {velvia}, {portra, negativeRoute}, {velvia}};
                }
                return {{velvia}};
        }
        return {};
    }

    void check_legacy_thumbnail_host(const CudaDriver& driver, Lifecycle& lifecycle, InstanceHost& host, DeviceBuffers& device) {
        const Case test{"legacy-thumbnail-host", "negative-print", "NegativePrintScan", 0, 4, 604, 252};
        auto* effect = host.create_effect();
        author_parameters(host, effect, test);
        host.set_value(effect, "GrainModel", {std::string("current")});
        host.set_value(effect, "GrainActive", {1});
        host.set_value(effect, "GrainSublayersActive", {1});
        // Resolve nonzero dye-cloud radii on the small witness frame.
        host.set_value(effect, "CameraFilmFormatMm", {8.0});
        host.set_value(effect, "GrainBlurDyeCloudsUm", {10.0});
        require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "create Legacy thumbnail effect");
        lifecycle.created(effect);
        const auto source = initial_source(test);
        require_cuda(cudaMalloc(&device.source, source.size() * sizeof(float)), "allocate Legacy thumbnail source");
        require_cuda(cudaMalloc(&device.destination, source.size() * sizeof(float)), "allocate Legacy thumbnail output");
        configure(host, effect, test, device);
        const auto edit = [&](const char* name, std::vector<InstanceValue> values) {
            host.set_value(effect, name, std::move(values));
            auto* const args = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, name}, test.time);
            return lifecycle.call(kOfxActionInstanceChanged, effect, args);
        };
        const auto change = [&](const char* name, std::vector<InstanceValue> values) {
            require(edit(name, std::move(values)) == kOfxStatReplyDefault, std::string("Legacy thumbnail edit ") + name);
        };
        const auto flag = [&](std::vector<InstanceValue> values) {
            host.set_clip_property(effect, "Source", kOfxImageClipPropThumbnail, std::move(values));
        };
        const auto render = [&] {
            return run_pass(driver, lifecycle, host, effect, test, {source}, device);
        };
        using Read = std::pair<std::string_view, std::string_view>;
        const auto checkReads = [&](bool initial, std::initializer_list<Read> expected) {
            const auto& calls = host.calls();
            auto sourceImage = calls.size();
            auto outputImage = calls.size();
            auto firstCapture = calls.size();
            std::size_t lastCapture = 0;
            auto firstQuery = calls.size();
            std::vector<Read> reads;
            for (std::size_t i = 0; i < calls.size(); ++i) {
                const auto& call = calls[i];
                if (call.operation == "clip_get_image") {
                    if (call.target == "Source") {
                        sourceImage = i;
                    }
                    if (call.target == "Output") {
                        outputImage = i;
                    }
                }
                if (call.operation == "param_get") {
                    firstCapture = std::min(firstCapture, i);
                    lastCapture = i;
                }
                if (call.property == kOfxImageClipPropThumbnail) {
                    firstQuery = std::min(firstQuery, i);
                    reads.emplace_back(call.target, call.operation);
                }
            }
            require(sourceImage < outputImage && outputImage < firstQuery, "thumbnail query preceded image acquisition");
            if (initial) {
                require(outputImage < firstCapture && lastCapture < firstQuery,
                        "thumbnail query preceded initial grade capture");
            }
            require(std::ranges::equal(reads, expected), "incorrect thumbnail dimension/get order or count");
        };

        flag({1});
        const auto coldThumbnail = render();
        checkReads(true, {{"Source", "dimension"}, {"Source", "get_int"}, {"Output", "dimension"}});
        flag({});
        const auto legacy = render();
        require(legacy != coldThumbnail, "Legacy grade matched the simplified thumbnail");
        host.set_property(host.action_args(), kOfxImageEffectPropRenderQualityDraft, {1});
        require(render() == legacy, "untagged draft did not match ordinary Legacy words");
        checkReads(false, {{"Source", "dimension"}, {"Output", "dimension"}});
        host.set_property(host.action_args(), kOfxImageEffectPropRenderQualityDraft, {0});
        flag({1});
        require(render() == coldThumbnail, "warm tagged Legacy words changed");
        flag({});
        require(render() == legacy, "ordinary Legacy did not recover after the thumbnail");
        change("GrainActive", {0});
        const auto off = render();
        require(off != legacy, "authored Legacy grain-off frame still used grain");
        require(render_thumbnail_reference(host, effect, change, render) == coldThumbnail,
                "cold Legacy thumbnail differed from the manually simplified grade");

        // A nested edit at the Source property read supersedes the captured grade.
        // The returned thumbnail still owns the immutable input acquired before reentry.
        const auto exposure = host.value(effect, "Exposure");
        const auto editedExposure = std::get<double>(exposure.at(0)) + 1.0;
        OfxStatus nested = kOfxStatFailed;
        flag({1});
        host.reenter_next(std::string("dimension/") + kOfxImageClipPropThumbnail, [&] {
            nested = edit("Exposure", {editedExposure});
        });
        require(render() == coldThumbnail && nested == kOfxStatReplyDefault,
                "reentrant thumbnail did not finish its held grade after the nested edit");
        require(render() != coldThumbnail, "subsequent thumbnail did not see nested exposure edit");
        flag({});
        require(render() != off, "subsequent ordinary frame did not see nested exposure edit");
        change("Exposure", exposure);
        require(render() == off, "ordinary words did not recover after reverting nested edit");
        flag({1, 0});
        require(render() == off, "non-scalar thumbnail flag simplified the frame");
        checkReads(false, {{"Source", "dimension"}, {"Output", "dimension"}});
        require(lifecycle.destroy(effect) == kOfxStatOK, "destroy Legacy thumbnail effect");
        device.release_images();
    }

#if JUICER_DIAGNOSTICS_COMPILED
    void check_legacy_thumbnail_residency(const std::filesystem::path& tracePath) {
        struct Frame {
            std::string bindings;
            std::vector<std::string> coefficientUploads;
            int launches = 0;
            int noiseUploads = 0;
            int scratch = 0;
            int membership = 0;
            bool retired = false;
        };
        std::ifstream trace(tracePath);
        require(static_cast<bool>(trace), "read staged Legacy resource trace");
        std::array<Frame, 6> frames;
        std::size_t index = 0;
        for (std::string line; index < frames.size() && std::getline(trace, line);) {
            auto& frame = frames[index];
            if (line.starts_with("GRAINLIFE | event=legacy_bindings")) {
                require(frame.bindings.empty(), "duplicate Legacy binding observation");
                frame.bindings = line;
            } else if (line.starts_with("GRAINLIFE | event=legacy_launch")) {
                ++frame.launches;
            } else if (line.starts_with("GRAINLIFE | event=legacy_noise_upload phase=required")) {
                ++frame.noiseUploads;
            } else if (line.starts_with("GRAINLIFE | event=legacy_gaussian_upload ")) {
                frame.coefficientUploads.push_back(line);
            } else if (line.starts_with("GRAINLIFE | event=legacy_scratch")) {
                ++frame.scratch;
            } else if (line.starts_with("GRAINLIFE | event=grain_static_membership")) {
                ++frame.membership;
                frame.retired |= line.find("root_owner_retired_after_unlock=1") != std::string::npos;
            } else if (line.starts_with("CUDALIFE | event=render_outcome ")) {
                ++index;
            }
        }
        require(index == frames.size(), "incomplete Legacy residency trace");
        const auto field = [](const Frame& frame, std::string_view key) {
            const std::string_view text = frame.bindings;
            const auto pos = text.find(key);
            require(pos != std::string_view::npos, "missing Legacy binding field");
            const auto value = text.substr(pos + key.size());
            return key == "slots=" ? value : value.substr(0, value.find(' '));
        };
        const auto& [cold, ordinary, draft, warm, returned, off] = frames;
        constexpr std::string_view emptySlots = " 0 0 0 0 0 0 0 0 0 0 0 0";
        for (const auto& frame : frames) {
            require(field(frame, "context=") == field(ordinary, "context=") &&
                        field(frame, "epoch=") == field(ordinary, "epoch="),
                    "Legacy witness changed CUDA context or epoch");
        }
        for (const auto* frame : {&cold, &warm, &off}) {
            require(frame->launches == 0 && frame->scratch == 0 && frame->noiseUploads == 0 &&
                        field(*frame, "layers=") == "0" && field(*frame, "noise_input=") == "0" &&
                        field(*frame, "noise=") == "0,0,0",
                    "inactive Legacy frame prepared or used grain inputs");
        }
        for (const auto* frame : {&ordinary, &draft, &returned}) {
            require(frame->launches == 1 && frame->scratch > 0 && frame->membership == 1 && !frame->retired &&
                        field(*frame, "layers=") == "1" && field(*frame, "noise_input=") == "1" &&
                        field(*frame, "noise=") == field(ordinary, "noise="),
                    "ordinary Legacy frame lost its static noise or grain work");
        }
        require(field(ordinary, "noise=") != "0,0,0" && ordinary.noiseUploads == 1 && draft.noiseUploads == 0 && returned.noiseUploads == 0,
                "Legacy noise refilled after the first ordinary frame");
        require(field(cold, "slots=") == emptySlots &&
                    field(draft, "slots=") == field(ordinary, "slots=") && field(warm, "slots=") == field(ordinary, "slots=") &&
                    field(returned, "slots=") == field(ordinary, "slots="),
                "thumbnail changed the resident Legacy Gaussian bindings");
        std::istringstream slotValues{std::string(field(ordinary, "slots="))};
        std::array<std::uintptr_t, 3> correlation{};
        std::array<std::uintptr_t, 9> dyeCloud{};
        for (auto& slot : correlation) {
            require(static_cast<bool>(slotValues >> slot), "missing Legacy correlation slot");
        }
        for (auto& slot : dyeCloud) {
            require(static_cast<bool>(slotValues >> slot), "missing Legacy dye-cloud slot");
        }
        require((slotValues >> std::ws).eof(), "unexpected Legacy Gaussian slots");
        const auto bound = [](auto slot) {
            return slot != 0;
        };
        require(std::ranges::any_of(correlation, bound) && std::ranges::any_of(dyeCloud, bound),
                "ordinary Legacy frame did not bind both correlation and dye-cloud Gaussians");
        require(!ordinary.coefficientUploads.empty(), "first ordinary Legacy frame did not upload Gaussian coefficients");
        for (const auto* frame : {&cold, &draft, &warm, &returned, &off}) {
            require(frame->coefficientUploads.empty(), "Legacy Gaussian coefficients uploaded outside the first ordinary frame");
        }
        require(cold.membership == 0 && warm.membership == 0 &&
                    field(cold, "thumbnail=") == "1" && field(warm, "thumbnail=") == "1" &&
                    off.membership == 1 && off.retired && field(off, "slots=") == emptySlots,
                "only authored grain-off should tear down the Legacy membership and slots");

        constexpr std::array phaseNames{"cold-tag", "ordinary", "draft", "warm-tag", "ordinary-return", "authored-off"};
        for (std::size_t i = 0; i < frames.size(); ++i) {
            const auto& frame = frames[i];
            std::cout << "Legacy thumbnail residency "
                      << Json{{"phase", phaseNames[i]},
                              {"bindings", frame.bindings},
                              {"noise_upload_required", frame.noiseUploads},
                              {"coefficient_uploads", frame.coefficientUploads},
                              {"scratch", frame.scratch},
                              {"launches", frame.launches},
                              {"membership", frame.membership},
                              {"retired", frame.retired}}
                             .dump()
                      << '\n';
        }
    }
#endif

    int grain_v2_witness(const std::filesystem::path& path, GrainV2Witness witness, const std::filesystem::path& captures = {}, std::string_view thumbnailRoute = {}, Json* thumbnailRows = nullptr) {
        require(path.filename() == "juicer.ofx", "expected standard module");
        const auto resources = path.parent_path().parent_path() / "Resources";
        for (const auto* stock : {"portra-400", "gold-200", "ektar-100", "c200", "pro-400h", "xtra-400", "ultramax-400", "verita-200d", "vision3-250d", "vision3-500t", "provia-100f", "vision3-50d", "vision3-200t", "portra-160", "portra-800", "portra-800-push1", "portra-800-push2", "ektachrome-100", "kodachrome-64", "velvia-100"}) {
            for (const auto* file : {"manifest.json", "records.f32", "sums.f32"}) {
                const auto bankPath = resources / "grain" / stock / file;
                require(std::filesystem::is_regular_file(bankPath), "staged grain bank missing " + bankPath.string());
            }
        }
        const CudaDriver driver;
        driver.check(driver.init(0), "initialize CUDA driver");
        CUcontext original = nullptr;
        driver.check(driver.getCurrent(&original), "read original CUDA context");
        ContextRestore restore(driver, original);
        require_cuda(cudaSetDevice(0), "select CUDA device");
        if (thumbnailRoute == "negative-direct") {
#if JUICER_DIAGNOSTICS_COMPILED
            const ScratchBundle thumbnailTrace(captures, "legacy-thumbnail");
            const auto trace = thumbnailTrace.directory() / "resources.log";
            set_trace_environment(trace);
#endif
            // A fresh module lifetime isolates this cold-to-warm sequence
            // from pinned staging used by the stock and flag matrix below.
            Module legacyModule(path);
            InstanceHost legacyHost;
            Lifecycle legacyLifecycle(check_discovery(legacyModule, path, "com.juicer.Juicer"), legacyHost);
            require(legacyLifecycle.load() == kOfxStatOK, "load Legacy thumbnail module");
            require(legacyLifecycle.call(kOfxImageEffectActionDescribeInContext, legacyHost.descriptor_handle(), legacyHost.context_args()) == kOfxStatOK,
                    "describe Legacy thumbnail context");
            DeviceBuffers legacyDevice;
            require_cuda(cudaStreamCreateWithFlags(&legacyDevice.stream, cudaStreamNonBlocking), "create Legacy thumbnail stream");
            check_legacy_thumbnail_host(driver, legacyLifecycle, legacyHost, legacyDevice);
            legacyDevice.close();
            require(legacyLifecycle.unload() == kOfxStatOK && !legacyHost.callback_error(), "unload Legacy thumbnail module");
            legacyModule.close();
#if JUICER_DIAGNOSTICS_COMPILED
            check_legacy_thumbnail_residency(trace);
#ifdef _WIN32
            require(_putenv_s("JUICER_DIAGNOSTICS", "0") == 0, "disable Legacy thumbnail diagnostics");
#else
            require(setenv("JUICER_DIAGNOSTICS", "0", 1) == 0, "disable Legacy thumbnail diagnostics");
#endif
            std::cout << "Legacy thumbnail checked: initial OFX query order, draft, reentry, cold and warm residency, authored-off teardown\n";
#endif
        }
        Module module(path);
        const auto count = module.symbol<int (*)()>("OfxGetNumberOfPlugins");
        const auto get = module.symbol<OfxPlugin* (*)(int)>("OfxGetPlugin");
        require(count() == 1 && get(0) && get(0)->pluginIdentifier &&
                    std::string_view(get(0)->pluginIdentifier) == "com.juicer.Juicer",
                "preview discovery identity");
        InstanceHost host;
        Lifecycle lifecycle(get(0), host);
        require(lifecycle.load() == kOfxStatOK, "preview load");
        require(lifecycle.call(kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args()) == kOfxStatOK,
                "preview context description");
        DeviceBuffers device;
        require_cuda(cudaStreamCreateWithFlags(&device.stream, cudaStreamNonBlocking), "create preview stream");
        Json routes = Json::array();
        std::set<std::pair<std::string_view, GrainScenario>> completedPositiveCases;
        bool allPassed = true;
        const bool xtraAndUltraMax = witness == GrainV2Witness::XtraAndUltraMax;
        const bool veritaAndVision3 = witness == GrainV2Witness::VeritaAndVision3;
        constexpr std::array cinemaStocks{"kodak_verita_200d", "kodak_vision3_250d", "kodak_vision3_500t"};
        const bool vision3Trial = witness == GrainV2Witness::Vision3Daylight50AndTungsten200;
        const bool portra160 = witness == GrainV2Witness::Portra160;
        const bool portra800 = witness == GrainV2Witness::Portra800;
        const bool portraTrial = portra160 || portra800;
        const auto* portraTrialKey = portra160 ? "kodak_portra_160" : "kodak_portra_800";
        const bool portra800Pushes = witness == GrainV2Witness::Portra800Pushes;
        constexpr std::array portraPushStocks{"kodak_portra_800_push1", "kodak_portra_800_push2"};
        constexpr std::array vision3TrialStocks{"kodak_vision3_50d", "kodak_vision3_200t"};
        const bool provia = witness == GrainV2Witness::Provia;
        const bool ektachrome = witness == GrainV2Witness::Ektachrome;
        const bool kodachrome = witness == GrainV2Witness::Kodachrome;
        const bool velvia = witness == GrainV2Witness::Velvia;
        const bool positiveWitness = provia || ektachrome || kodachrome || velvia;
        const auto cases = positiveWitness ? std::span<const GrainCase>(kPositiveGrainCases) : std::span<const GrainCase>(kGrainV2Cases);
        const auto expectedCases = expected_grain_cases(witness, thumbnailRoute);
        std::vector<std::size_t> selectionsCompleted;
        for (const auto& [test, scenario] : cases) {
            if (!runs_grain_scenario(witness, scenario) || (!thumbnailRoute.empty() && thumbnailRoute != test.routeName)) {
                continue;
            }
            const auto caseIndex = selectionsCompleted.size();
            require(caseIndex < expectedCases.size(), "extra Grain v2 witness case");
            const auto& expected = expectedCases[caseIndex];
            require(expected.id == test.id && expected.route == test.routeName &&
                        expected.routeControl == test.route && expected.scenario == scenario &&
                        expected.width == test.width && expected.height == test.height && test.components == 4,
                    "unexpected Grain v2 selection at " + expected.id);
            const auto expectedSelections = expected_grain_selections(witness, expected, !captures.empty());
            auto& selectionsSeen = selectionsCompleted.emplace_back(0);
            const bool hd = scenario == GrainScenario::Hd;
            const bool smallFormatHighGain = scenario == GrainScenario::SmallFormatHighGain;
            const bool unitFootprintHighGain = scenario == GrainScenario::UnitFootprintHighGain;
            const bool eightMmProxy = scenario == GrainScenario::EightMmProxy;
            auto* effect = host.create_effect();
            const auto amountDefault = host.value(effect, "FilmGrainAmountEv");
            const auto sizeDefault = host.value(effect, "FilmGrainTexelPitchUm");
            const auto colourDefault = host.value(effect, "FilmGrainChromaFraction");
            require(amountDefault == std::vector<InstanceValue>{0.0} &&
                        sizeDefault == std::vector<InstanceValue>{1.0} &&
                        colourDefault == std::vector<InstanceValue>{1.0},
                    "preview descriptor slider defaults");
            author_parameters(host, effect, test);
            require(host.value(effect, "FilmProfileKey") == std::vector<InstanceValue>{std::string("kodak_portra_400")} &&
                        host.value(effect, "ScanRoute") == std::vector<InstanceValue>{std::string(expected.routeControl)},
                    "unexpected initial Grain v2 stock or route: " + expected.id);
            const bool proxySequence = scenario == GrainScenario::ProxySequence;
            const bool smallerFormats = scenario == GrainScenario::SmallerFormats;
            const bool largerFormats = scenario == GrainScenario::LargerFormats;
            const bool thumbnails = scenario == GrainScenario::Thumbnails;
            const bool clippedQuarter = scenario == GrainScenario::ClippedQuarter;
            const bool timeEndpoint = scenario == GrainScenario::TimeEndpoint;
            if (proxySequence || smallerFormats || thumbnails || eightMmProxy || clippedQuarter || timeEndpoint || smallFormatHighGain || unitFootprintHighGain) {
                host.set_value(effect, "GlareActive", {0});
            }
            host.set_value(effect, "CameraFilmFormatPreset", {2});
            host.set_value(effect, "CameraFilmFormatMm", {36.0});
            require(lifecycle.call(kOfxActionCreateInstance, effect) == kOfxStatOK, "preview create");
            lifecycle.created(effect);
            Case renderTest = test;
            auto source = smallFormatHighGain || unitFootprintHighGain ? flat_grain_source(renderTest) : initial_source(renderTest);
            const auto bytes = source.size() * sizeof(float);
            require_cuda(cudaMalloc(&device.source, bytes), "allocate preview source");
            require_cuda(cudaMalloc(&device.destination, bytes), "allocate preview destination");
            configure(host, effect, test, device);
            std::string lastEdit = "initial grain-off state";
            auto change = [&](const char* name, std::vector<InstanceValue> value) {
                lastEdit = name;
                host.set_value(effect, name, std::move(value));
                auto* args = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, name});
                require(lifecycle.call(kOfxActionInstanceChanged, effect, args) == kOfxStatReplyDefault,
                        "preview control change");
                // A route edit completes a profile/route request or changes
                // the saved route of the current stock on its own.
                if (std::string_view(name) == "ScanRoute") {
                    require(selectionsSeen < expectedSelections.size(), "extra Grain v2 stock/route transition: " + expected.id);
                    const auto stock = host.value(effect, "FilmProfileKey");
                    const auto route = host.value(effect, "ScanRoute");
                    require(stock.size() == 1 && route.size() == 1, "Grain v2 stock/route readback: " + expected.id);
                    const auto& actualStock = std::get<std::string>(stock.front());
                    const auto& actualRoute = std::get<std::string>(route.front());
                    const auto& selection = expectedSelections[selectionsSeen];
                    const auto expectedRoute = selection.route.empty() ? expected.routeControl : selection.route;
                    if (actualStock != selection.stock || actualRoute != expectedRoute) {
                        std::string error = "unexpected Grain v2 stock/route transition ";
                        error.append(std::to_string(selectionsSeen + 1)).append(" for ").append(expected.id);
                        error.append(": expected ").append(selection.stock).append("/").append(expectedRoute);
                        error.append(", got ").append(actualStock).append("/").append(actualRoute);
                        throw std::runtime_error(error);
                    }
                    ++selectionsSeen;
                }
            };
            const auto selectStock = [&](const char* key, const char* route) {
                change("FilmProfileKey", {std::string(key)});
                // The profile edit sets the stock's default scan route.
                change("ScanRoute", {std::string(route)});
                require(host.value(effect, "FilmProfileKey") == std::vector<InstanceValue>{std::string(key)} &&
                            host.value(effect, "ScanRoute") == std::vector<InstanceValue>{std::string(route)},
                        "stock switch did not select the requested profile and route");
            };
            const auto changeStock = [&](const char* key) {
                selectStock(key, test.route);
            };
            // Full-raster passes share one shape and finish before the next edit.
            // Saved frames and the source never borrow the readback storage.
            PassScratch scratch;
            const PassImages images{.source = source, .scratch = scenario == GrainScenario::FullRaster ? &scratch : nullptr};
            auto render = [&](double time) {
                host.set_property(host.action_args(), kOfxPropTime, {time});
                try {
                    return run_pass(driver, lifecycle, host, effect, renderTest, images, device);
                } catch (const std::exception& error) {
                    throw std::runtime_error(lastEdit + " at frame " + std::to_string(time) + ": " + error.what());
                }
            };
            const auto thumbnailReference = [&](double time) {
                return render_thumbnail_reference(host, effect, change, [&] {
                    return render(time);
                });
            };
            const auto checkVelviaTimelineAndThumbnail = [&](double time) {
                changeStock(kVelvia100Key);
                const auto on = render(time);
                change("GrainActive", {0});
                const auto off = render(time);
                require(on != off, "Velvia Grain v2 did not change timeline pixels");
                change("GrainActive", {1});
                const auto thumbnail = thumbnailReference(time);
                host.set_clip_property(effect, "Output", kOfxImageClipPropThumbnail, {1});
                require(render(time) == thumbnail, "Velvia thumbnail did not match the manually simplified grade");
                host.set_clip_property(effect, "Output", kOfxImageClipPropThumbnail, {});
                require(render(time) == on, "Velvia did not recover its fixed timeline frame after the thumbnail");
            };
            const auto checkStockSampling = [&](double time, const char* key) {
                const std::string stock(key);
                changeStock(key);
                const auto full = render(time);
                require(render(37.0) != full, stock + " integer and fractional frames must differ");
                change("GrainActive", {0});
                const auto off = render(time);
                require(off != full, stock + " Grain v2 did not change delivered pixels");
                change("GrainModel", {std::string("current")});
                change("GrainActive", {1});
                const auto legacy = render(time);
                require(legacy != off && legacy != full, stock + " Legacy did not select a distinct grain path");
                change("GrainModel", {std::string("film_v1")});
                const auto thumbnail = thumbnailReference(time);
                host.set_clip_property(effect, "Output", kOfxImageClipPropThumbnail, {1});
                require(render(time) == thumbnail, stock + " flagged thumbnail did not match the manually simplified grade");
                host.set_clip_property(effect, "Output", kOfxImageClipPropThumbnail, {});
                require(render(time) == full, stock + " timeline did not recover after the flagged thumbnail");

                set_grain_geometry(host, effect, {{0, 0, 3840, 2160}, {0, 0, 1920, 1080}, {0.5, 0.5}});
                const auto calibratedProxy = render(time);
                // This aligned calibrated proxy keeps the same rendered
                // raster and grain footprint as the Full case.
                change("GrainActive", {0});
                require(render(time) != calibratedProxy, stock + " calibrated proxy was inactive");
                change("GrainActive", {1});
                require(render(time) == calibratedProxy, stock + " calibrated proxy was not repeatable");

                set_grain_geometry(host, effect, {{0, 0, 1920, 1080}, {0, 0, 1920, 1080}});
                change("CameraFilmFormatMm", {40.0});
                change("FilmGrainTexelPitchUm", {0.5});
                const auto wideFull = render(time);
                set_grain_geometry(host, effect, {{0, 0, 3840, 2160}, {0, 0, 1920, 1080}, {0.5, 0.5}});
                const auto integratedProxy = render(time);
                change("GrainActive", {0});
                require(render(time) != integratedProxy && wideFull != integratedProxy,
                        stock + " integrated proxy was not distinct and active");
                change("GrainActive", {1});
                require(render(time) == integratedProxy, stock + " integrated proxy was not repeatable");
                set_grain_geometry(host, effect, {{0, 0, 1920, 1080}, {0, 0, 1920, 1080}});
                return full;
            };

            const auto checkNegativeStock = [&](double time, const char* key, double highGainEv = 3.0) {
                const auto full = checkStockSampling(time, key);
                const std::string stock(key);
                change("CameraFilmFormatMm", {8.0});
                change("FilmGrainAmountEv", {highGainEv});
                change("FilmGrainChromaFraction", {0.35});
                const auto smallFormat = render(time);
                change("GrainActive", {0});
                require(render(time) != smallFormat, stock + " small-format grain was inactive at high gain");
                change("GrainActive", {1});
                if (xtraAndUltraMax) {
                    // This is just above one texel at 8 mm and a 1920-pixel Full raster.
                    change("FilmGrainTexelPitchUm", {4.0});
                    require(render(time) != smallFormat, stock + " near-texel high-gain render ignored Size");
                }
                change("CameraFilmFormatPreset", {2});
                change("FilmGrainAmountEv", amountDefault);
                change("FilmGrainTexelPitchUm", sizeDefault);
                change("FilmGrainChromaFraction", colourDefault);
                require(render(time) == full, stock + " stock did not recover its Full output");
                return full;
            };
            if (portraTrial && hd) {
                constexpr double time = 37.375;
                change("GrainActive", {1});
                change("GrainModel", {std::string("film_v1")});
                changeStock("kodak_portra_400");
                const auto control = render(time);
                const auto trial = checkNegativeStock(time, portraTrialKey);
                require(trial != control, "the Portra trial and Portra 400 must deliver distinct output");
                changeStock("kodak_portra_400");
                require(render(time) == control, "Portra 400 did not recover after the Portra trial");
                changeStock(portraTrialKey);
                require(render(time) == trial, "the Portra trial did not recover after Portra 400");
                if (!captures.empty()) {
                    std::filesystem::create_directories(captures);
                    const auto capture = [&](std::string_view stock, std::string_view mode, const std::vector<std::uint32_t>& rgba) {
                        const auto filename = std::string(test.routeName) + "-" + std::string(stock) + "-" + std::string(mode) + ".rgba";
                        std::ofstream output(captures / filename, std::ios::binary);
                        const auto bytes = std::as_bytes(std::span(rgba));
                        output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
                        require(static_cast<bool>(output), "could not capture Portra review frame");
                    };
                    const auto* trialLabel = portra160 ? "160" : "800";
                    capture(trialLabel, "on", trial);
                    change("GrainActive", {0});
                    capture(trialLabel, "off", render(time));
                    changeStock("kodak_portra_400");
                    capture("400", "off", render(time));
                    capture("400", "on", control);
                }
                const auto* stockSwitch = portra160 ? "portra_400_160_400_160_word_exact" : "portra_400_800_400_800_word_exact";
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {stockSwitch, true}, {"legacy_and_grain_off", true}, {"thumbnail_and_fractional_time", true}, {"calibrated_and_integrated_proxy", true}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "Portra trial destroy");
                device.release_images();
                continue;
            }
            if (portra800Pushes && hd) {
                constexpr double time = 37.375;
                change("GrainActive", {1});
                change("GrainModel", {std::string("film_v1")});
                changeStock("kodak_portra_800");
                const auto normal = render(time);
                const auto push1 = checkNegativeStock(time, portraPushStocks[0]);
                const auto push2 = checkNegativeStock(time, portraPushStocks[1]);
                require(normal != push1 && normal != push2 && push1 != push2,
                        "normal and both pushed Portra 800 profiles must deliver distinct output");
                changeStock(portraPushStocks[0]);
                require(render(time) == push1, "Push 1 did not recover its fixed-time words after Push 2");
                changeStock("kodak_portra_800");
                require(render(time) == normal, "normal Portra 800 did not recover its fixed-time words after both pushes");
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"stocks", portraPushStocks}, {"stock_switch_recovery_word_exact", true}, {"legacy_and_grain_off", true}, {"thumbnail_and_fractional_time", true}, {"calibrated_and_integrated_proxy", true}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "Portra 800 pushes destroy");
                device.release_images();
                continue;
            }
            if (vision3Trial && hd) {
                constexpr double time = 37.375;
                change("GrainActive", {1});
                change("GrainModel", {std::string("film_v1")});
                changeStock("kodak_vision3_250d");
                const auto control = render(time);
                const auto daylight = checkNegativeStock(time, vision3TrialStocks[0]);
                const auto tungsten = checkNegativeStock(time, vision3TrialStocks[1]);
                require(control != daylight && control != tungsten && daylight != tungsten,
                        "Vision3 250D, 50D and 200T must produce distinct Grain v2 words");
                changeStock(vision3TrialStocks[0]);
                require(render(time) == daylight, "50D did not recover its fixed-time words after 200T");
                changeStock("kodak_vision3_250d");
                require(render(time) == control, "250D did not recover its fixed-time words after 50D and 200T");
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"stocks", vision3TrialStocks}, {"vision3_250d_50d_200t_50d_250d_word_exact", true}, {"legacy_and_grain_off", true}, {"thumbnail_and_fractional_time", true}, {"calibrated_and_integrated_proxy", true}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "Vision3 50D and 200T destroy");
                device.release_images();
                continue;
            }
            if (veritaAndVision3 && hd) {
                constexpr double time = 37.375;
                change("GrainActive", {1});
                change("GrainModel", {std::string("film_v1")});
                changeStock("kodak_portra_400");
                const auto portra = render(time);
                const auto verita = checkNegativeStock(time, cinemaStocks[0]);
                const auto daylight = checkNegativeStock(time, cinemaStocks[1]);
                const auto tungsten = checkNegativeStock(time, cinemaStocks[2], 2.5);
                require(verita != daylight && verita != tungsten && daylight != tungsten,
                        "VERITA and Vision3 stocks must produce distinct Grain v2 words");
                changeStock(cinemaStocks[0]);
                require(render(time) == verita, "VERITA did not recover its fixed-time words after both Vision3 stocks");
                changeStock("kodak_portra_400");
                require(render(time) == portra, "Portra did not recover its fixed-time words after VERITA and Vision3");
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"stocks", cinemaStocks}, {"verita_250d_500t_verita_portra", true}, {"legacy_and_grain_off", true}, {"thumbnail_and_fractional_time", true}, {"calibrated_and_integrated_proxy", true}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "VERITA and Vision3 destroy");
                device.release_images();
                continue;
            }
            if (xtraAndUltraMax && hd) {
                constexpr double time = 37.375;
                change("GrainActive", {1});
                change("GrainModel", {std::string("film_v1")});
                const auto portra = render(time);
                const auto xtra = checkNegativeStock(time, "fujifilm_xtra_400");
                const auto ultramax = checkNegativeStock(time, "kodak_ultramax_400");
                require(xtra != ultramax, "X-Tra and Ultramax must produce distinct Grain v2 words");
                changeStock("fujifilm_xtra_400");
                require(render(time) == xtra, "X-Tra did not recover its fixed-time words after Ultramax");
                changeStock("kodak_portra_400");
                require(render(time) == portra, "Portra did not recover its fixed-time words after X-Tra and Ultramax");
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"stocks", {"fujifilm_xtra_400", "kodak_ultramax_400"}}, {"xtra_ultramax_xtra_portra", true}, {"legacy_and_grain_off", true}, {"thumbnail_and_fractional_time", true}, {"calibrated_and_integrated_proxy", true}, {"small_format_high_gain_reduced_colour", true}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "stock pair destroy");
                device.release_images();
                continue;
            }
            const auto rejectAdmission = [&](std::string_view expected, bool diagnosticHasGeometry = false) {
                host.clear_calls();
                const auto sourceBefore = host.image_release_count(effect, "Source");
                const auto outputBefore = host.image_release_count(effect, "Output");
                require(lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args()) == kOfxStatErrFatal,
                        "unsupported grain render was not rejected");
                require(host.image_release_count(effect, "Source") == sourceBefore + 1 &&
                            host.image_release_count(effect, "Output") == outputBefore + 1,
                        "rejected grain render did not release each image once");
                require(std::ranges::any_of(host.calls(), [expected, diagnosticHasGeometry](const auto& call) {
                            return call.operation == "message" && call.values.size() == 2 &&
                                   call.values[0] == InstanceValue{std::string("FilmJuicerRenderAdmission")} &&
                                   (diagnosticHasGeometry ? std::get<std::string>(call.values[1]).starts_with(expected)
                                                          : std::get<std::string>(call.values[1]) == expected);
                        }),
                        "rejected grain render did not report the expected admission diagnostic");
            };
            if (portra160 && unitFootprintHighGain) {
                constexpr double time = 37.375;
                changeStock("kodak_portra_160");
                change("GrainModel", {std::string("film_v1")});
                change("CameraFilmFormatMm", {8.0});
                change("FilmGrainTexelPitchUm", {0.5});
                const auto off = render(time);
                change("GrainActive", {1});
                change("FilmGrainAmountEv", {3.0});
                const auto fullColour = render(time);
                require(fullColour != off && render(time) == fullColour, "Portra 160 full Colour at gain 16 was inactive or unstable");
                for (const double colour : {0.0, 0.35}) {
                    change("FilmGrainChromaFraction", {colour});
                    change("FilmGrainAmountEv", {2.75});
                    const auto passing = render(time);
                    require(passing != off, "Portra 160 reduced Colour was inactive at +2.75 EV");
                    change("FilmGrainAmountEv", {3.0});
                    rejectAdmission("Grain v2 exceeds the scanner and enlarger transmission range");
                    change("FilmGrainAmountEv", {2.75});
                    require(render(time) == passing, "Portra 160 did not recover its exact reduced-Colour pixels");
                }
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"full_colour_gain_16_repeatable", true}, {"reduced_colour_spectral_rejection_and_exact_recovery", true}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "Portra 160 high-gain destroy");
                device.release_images();
                continue;
            }
            if (portra800 && unitFootprintHighGain) {
                constexpr double time = 37.375;
                constexpr double recoveryEv = 2.7;
                changeStock(portraTrialKey);
                change("GrainModel", {std::string("film_v1")});
                change("CameraFilmFormatMm", {8.0});
                change("FilmGrainTexelPitchUm", {0.5});
                const auto off = render(time);
                change("GrainActive", {1});
                for (const double colour : {0.0, 0.35, 1.0}) {
                    change("FilmGrainChromaFraction", {colour});
                    change("FilmGrainAmountEv", {recoveryEv});
                    const auto passing = render(time);
                    require(passing != off, "Portra 800 grain was inactive at +2.7 EV");
                    change("FilmGrainAmountEv", {3.0});
                    rejectAdmission("Grain v2 exceeds the scanner and enlarger transmission range");
                    change("FilmGrainAmountEv", {recoveryEv});
                    require(render(time) == passing, "Portra 800 did not recover its exact pixels");
                }
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"spectral_rejection_and_exact_recovery", true}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "Portra 800 high-gain destroy");
                device.release_images();
                continue;
            }
            if (portra800Pushes && unitFootprintHighGain) {
                constexpr double time = 37.375;
                constexpr double recoveryEv = 2.75;
                change("GrainModel", {std::string("film_v1")});
                change("CameraFilmFormatMm", {8.0});
                change("FilmGrainTexelPitchUm", {0.5});
                for (std::size_t stockIndex = 0; stockIndex < portraPushStocks.size(); ++stockIndex) {
                    change("GrainActive", {0});
                    const auto* stock = portraPushStocks[stockIndex];
                    changeStock(stock);
                    const auto off = render(time);
                    change("GrainActive", {1});
                    for (const double colour : {0.0, 0.35, 1.0}) {
                        change("FilmGrainChromaFraction", {colour});
                        change("FilmGrainAmountEv", {recoveryEv});
                        const auto passing = render(time);
                        require(passing != off, std::string(stock) + " grain was inactive at +2.75 EV");
                        change("FilmGrainAmountEv", {3.0});
                        // At one texel, monochrome Push 1 crosses the spectral floor.
                        if (stockIndex == 0 && colour == 0.0) {
                            rejectAdmission("Grain v2 exceeds the scanner and enlarger transmission range");
                            change("FilmGrainAmountEv", {recoveryEv});
                            require(render(time) == passing, "Push 1 did not recover its fixed-time words after spectral rejection");
                        } else {
                            const auto high = render(time);
                            require(high != passing && render(time) == high, std::string(stock) + " did not repeat its +3 EV render");
                        }
                    }
                }
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"push1_spectral_rejection_and_exact_recovery", true}, {"push2_gain_16_repeatable", true}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "Portra 800 pushes high-gain destroy");
                device.release_images();
                continue;
            }
            if (positiveWitness) {
                constexpr double time = 37.375;
                constexpr auto* proviaKey = "fujifilm_provia_100f";
                constexpr auto* ektachromeKey = "kodak_ektachrome_100";
                const auto* key = [&] {
                    if (velvia) {
                        return kVelvia100Key;
                    }
                    if (kodachrome) {
                        return "kodak_kodachrome_64";
                    }
                    return ektachrome ? ektachromeKey : proviaKey;
                }();
                const auto completePositiveCase = [&](Json row, const char* destroyError) {
                    routes.push_back(std::move(row));
                    require(lifecycle.destroy(effect) == kOfxStatOK, destroyError);
                    device.release_images();
                    require(completedPositiveCases.emplace(test.route, scenario).second,
                            "duplicate positive Grain v2 pair: " + std::string(test.route) + "/" + grain_scenario_name(scenario));
                };
                if (!hd) {
                    constexpr double formatMm = 8.0;
                    constexpr double sizeUm = 0.5;
                    constexpr double highGainEv = 3.0;
                    constexpr double recoveryEv = 2.25;
                    constexpr std::array colours{0.0, 0.35, 1.0};
                    changeStock(key);
                    change("GrainModel", {std::string("film_v1")});
                    change("CameraFilmFormatMm", {formatMm});
                    change("FilmGrainTexelPitchUm", {sizeUm});
                    change("FilmGrainAmountEv", {highGainEv});
                    if (eightMmProxy) {
                        set_grain_geometry(host, effect, kEightMmProxy);
                    }
                    const auto off = render(time);
                    change("GrainActive", {1});
                    if (kodachrome || velvia) {
                        constexpr auto* spectralGuard = "Grain v2 exceeds the scanner and enlarger transmission range";
                        constexpr auto* projectionGuard = "Grain v2 projection requires a finite CMY span within 64 D";
                        const auto nearestPass = [&] {
                            if (eightMmProxy) {
                                return velvia ? std::array{2.20, 2.25, 2.35} : std::array{2.55, 2.55, 2.70};
                            }
                            if (unitFootprintHighGain) {
                                return velvia ? std::array{2.20, 2.20, 2.35} : std::array{2.50, 2.55, 2.65};
                            }
                            return velvia ? std::array{2.30, 2.30, 2.45} : std::array{2.65, 2.65, 2.75};
                        }();
                        const auto fullWidth = eightMmProxy ? static_cast<int>(kEightMmProxy.canonical.x2 - kEightMmProxy.canonical.x1) : test.width;
                        const float sampleFootprint = static_cast<float>(formatMm * 1000.0 / (fullWidth * sizeUm));
                        const float renderedFootprint = static_cast<float>(formatMm * 1000.0 / (test.width * sizeUm));
                        Json result{{"case_id", test.id}, {"route", test.routeName}, {"stock", key}, {"width", test.width}, {"full_width", fullWidth}, {"format_mm", formatMm}, {"size_um", sizeUm}, {"rendered_footprint_texels", renderedFootprint}, {"sample_footprint_texels", sampleFootprint}};
                        auto& guardCases = result["guard_cases"] = Json::array();
                        for (std::size_t i = 0; i < colours.size(); ++i) {
                            const bool projectionAtMax = !smallFormatHighGain || i == colours.size() - 1;
                            const double spectralFailEv = nearestPass[i] + 0.05;
                            change("FilmGrainChromaFraction", {colours[i]});
                            change("FilmGrainAmountEv", {nearestPass[i]});
                            const auto passing = render(time);
                            require(passing != off, "positive grain was inactive at the recovery setting");
                            change("FilmGrainAmountEv", {highGainEv});
                            rejectAdmission(projectionAtMax ? projectionGuard : spectralGuard);
                            change("FilmGrainAmountEv", {nearestPass[i]});
                            require(render(time) == passing, "positive stock did not recover its fixed frame after maximum gain rejection");
                            change("FilmGrainAmountEv", {spectralFailEv});
                            rejectAdmission(spectralGuard);
                            change("FilmGrainAmountEv", {nearestPass[i]});
                            require(render(time) == passing, "positive stock did not recover its fixed frame after the adjacent spectral rejection");
                            guardCases.push_back({
                                {"colour", colours[i]},
                                {"maximum_gain_rejection", {{"amount_ev", highGainEv}, {"ofx_status", kOfxStatErrFatal}, {"guard", projectionAtMax ? "FilmProjectionSpan" : "FilmSpectralRange"}}},
                                {"adjacent_spectral_rejection", {{"amount_ev", spectralFailEv}, {"ofx_status", kOfxStatErrFatal}, {"guard", "FilmSpectralRange"}}},
                                {"recovery", {{"amount_ev", nearestPass[i]}, {"active_and_word_exact_after_each_rejection", true}}},
                            });
                        }
                        if (eightMmProxy) {
                            constexpr GrainGeometry wideProxy{{0, 0, 128, 64}, {0, 0, 32, 16}, {0.25, 0.25}};
                            set_grain_geometry(host, effect, wideProxy);
                            change("FilmGrainAmountEv", {highGainEv});
                            const auto wide = render(time);
                            change("GrainActive", {0});
                            require(render(time) != wide, "positive grain was inactive at a 125-texel sample");
                            change("GrainActive", {1});
                            require(render(time) == wide, "positive integrated proxy with a 125-texel sample did not repeat");
                            result["integrated_proxy_success"] = {
                                {"width", wideProxy.bounds.x2 - wideProxy.bounds.x1},
                                {"full_width", static_cast<int>(wideProxy.canonical.x2 - wideProxy.canonical.x1)},
                                {"rendered_footprint_texels", renderedFootprint},
                                {"format_mm", formatMm},
                                {"size_um", sizeUm},
                                {"colour", colours.back()},
                                {"sample_footprint_texels", 125.0},
                                {"amount_ev", highGainEv},
                                {"active_and_repeatable", true},
                            };
                        }
                        completePositiveCase(std::move(result), "destroy maximum-gain positive witness");
                        continue;
                    }
                    for (const double colour : colours) {
                        change("FilmGrainChromaFraction", {colour});
                        if (ektachrome) {
                            change("FilmGrainAmountEv", {recoveryEv});
                            const auto passing = render(time);
                            require(passing != off, "E100 grain was inactive at the recovery setting");
                            change("FilmGrainAmountEv", {highGainEv});
                            rejectAdmission("Grain v2 projection requires a finite CMY span within 64 D");
                            change("FilmGrainAmountEv", {recoveryEv});
                            require(render(time) == passing, "E100 did not recover its fixed frame after projection rejection");
                            change("FilmGrainAmountEv", {highGainEv});
                        } else {
                            const auto on = render(time);
                            require(on != off && render(time) == on, "maximum-gain positive grain must be active and repeatable");
                        }
                    }
                    Json result{{"case_id", test.id}, {"route", test.routeName}, {"width", test.width}, {"format_mm", formatMm}, {"size_um", sizeUm}, {"colour", colours}, {"integrated_proxy", eightMmProxy}};
                    if (ektachrome) {
                        result["full_width"] = eightMmProxy ? static_cast<int>(kEightMmProxy.canonical.x2 - kEightMmProxy.canonical.x1) : test.width;
                        result["projection_rejection"] = {{"amount_ev", highGainEv}, {"ofx_status", kOfxStatErrFatal}};
                        result["projection_recovery"] = {{"amount_ev", recoveryEv}, {"active_and_word_exact", true}};
                        if (eightMmProxy) {
                            constexpr GrainGeometry wideProxy{{0, 0, 128, 64}, {0, 0, 32, 16}, {0.25, 0.25}};
                            set_grain_geometry(host, effect, wideProxy);
                            const auto wide = render(time);
                            change("GrainActive", {0});
                            require(render(time) != wide, "E100 grain was inactive at maximum gain with a 125-texel sample");
                            change("GrainActive", {1});
                            require(render(time) == wide, "E100 integrated proxy with a 125-texel sample did not repeat");
                            result["integrated_proxy_success"] = {
                                {"width", wideProxy.bounds.x2 - wideProxy.bounds.x1},
                                {"full_width", static_cast<int>(wideProxy.canonical.x2 - wideProxy.canonical.x1)},
                                {"sample_footprint_texels", 125.0},
                                {"amount_ev", highGainEv},
                                {"colour", colours.back()},
                                {"active_and_repeatable", true},
                            };
                        }
                    } else {
                        result["amount_ev"] = highGainEv;
                        result["active_and_repeatable"] = true;
                    }
                    completePositiveCase(std::move(result), "destroy maximum-gain positive witness");
                    continue;
                }
                const auto* negativeRoute = std::string_view(test.route) == "PositivePrintScan" ? "NegativePrintScan" : "NegativeDirectScan";
                change("GlareActive", {0});
                change("GrainActive", {1});
                change("GrainModel", {std::string("film_v1")});
                if (ektachrome || kodachrome || velvia) {
                    const auto* comparisonKey = kodachrome ? ektachromeKey : proviaKey;
                    changeStock(comparisonKey);
                    const auto comparisonFrame = render(time);
                    const auto selectedFrame = checkStockSampling(time, key);
                    require(selectedFrame != comparisonFrame, "positive stocks must deliver distinct output");
                    change("CameraFilmFormatPreset", {2});
                    change("FilmGrainTexelPitchUm", sizeDefault);
                    changeStock(comparisonKey);
                    require(render(time) == comparisonFrame, "comparison stock did not recover after the positive stock edit");
                    changeStock(key);
                    require(render(time) == selectedFrame, "positive stock did not recover after the comparison stock edit");
                    if (kodachrome || velvia) {
                        selectStock(key, negativeRoute);
                        require(render(time) == selectedFrame, "OFX route did not follow the positive stock polarity");
                        changeStock(key);
                    }
                    selectStock("kodak_portra_400", negativeRoute);
                    const auto negative = render(time);
                    require(negative != selectedFrame && render(time) == negative,
                            "negative stock did not select a distinct repeatable frame");
                    if (!velvia) {
                        checkVelviaTimelineAndThumbnail(time);
                    }
                    changeStock(key);
                    require(render(time) == selectedFrame, "positive stock did not recover after stock switching");
                    set_grain_geometry(host, effect, {{0, 0, 3840, 2160}, {0, 0, 1920, 1080}, {0.5, 0.5}});
                    change("FilmGrainTexelPitchUm", {0.5});
                    change("FilmGrainChromaFraction", {0.35});
                    change("FilmGrainAmountEv", {3.0});
                    const auto cutoff = render(time);
                    change("GrainActive", {0});
                    require(render(time) != cutoff, "positive grain was inactive at the calibrated proxy limit");
                    change("GrainActive", {1});
                    const double nextFormatMm = std::nextafter(36.F, 37.F);
                    change("CameraFilmFormatMm", {nextFormatMm});
                    if (kodachrome || velvia) {
                        const auto integrated = render(time);
                        change("GrainActive", {0});
                        require(render(time) != integrated && integrated != cutoff, "integrated proxy was inactive at the transition");
                        change("GrainActive", {1});
                        require(render(time) == integrated, "integrated proxy did not repeat at the transition");
                        change("CameraFilmFormatMm", {36.0});
                        require(render(time) == cutoff, "calibrated proxy did not recover its exact frame");
                        completePositiveCase({
                                                 {"case_id", test.id},
                                                 {"route", test.routeName},
                                                 {velvia ? "provia_velvia_provia_velvia_word_exact" : "ektachrome_kodachrome_ektachrome_kodachrome_word_exact", true},
                                                 {"saved_negative_route_normalized", true},
                                                 {velvia ? "negative_switch_and_recovery" : "negative_and_velvia_timeline_thumbnail_recovery", true},
                                                 {"legacy_and_grain_off", true},
                                                 {"thumbnail_and_fractional_time", true},
                                                 {"calibrated_and_integrated_proxy", true},
                                                 {"proxy_transition", {{"format_mm", 36.0}, {"next_format_mm", nextFormatMm}, {"width", 1920}, {"full_width", 3840}, {"size_um", 0.5}, {"amount_ev", 3.0}, {"colour", 0.35}, {"calibrated_rendered_texels", 37.5}, {"calibrated_sample_texels", 37.5}, {"integrated_rendered_texels", static_cast<float>(nextFormatMm * 1000.0 / (1920.0 * 0.5))}, {"integrated_sample_texels", static_cast<float>(nextFormatMm * 1000.0 / (3840.0 * 0.5))}, {"both_active_and_word_exact", true}}},
                                             },
                                             "destroy positive stock witness");
                        continue;
                    }
                    rejectAdmission("Grain v2 exceeds the scanner and enlarger transmission range");
                    change("FilmGrainAmountEv", {2.75});
                    const auto integrated = render(time);
                    require(integrated != cutoff && render(time) == integrated, "E100 integrated proxy did not recover");
                    change("CameraFilmFormatMm", {36.0});
                    change("FilmGrainAmountEv", {3.0});
                    require(render(time) == cutoff, "E100 did not recover its exact calibrated proxy frame");
                    completePositiveCase({{"case_id", test.id}, {"route", test.routeName}, {"provia_ektachrome_provia_ektachrome_word_exact", true}, {"negative_and_velvia_timeline_thumbnail_recovery", true}, {"legacy_and_grain_off", true}, {"thumbnail_and_fractional_time", true}, {"calibrated_and_integrated_proxy", true}, {"proxy_transition_rejection_and_recovery", true}}, "destroy E100 witness");
                    continue;
                }
                selectStock("kodak_portra_400", negativeRoute);
                const auto portra = render(time);
                const auto positive = checkStockSampling(time, proviaKey);
                change("CameraFilmFormatPreset", {2});
                change("FilmGrainTexelPitchUm", sizeDefault);
                selectStock("kodak_portra_400", negativeRoute);
                require(render(time) == portra, "Portra did not recover after the Provia edit");
                changeStock(proviaKey);
                require(render(time) == positive, "Provia did not recover after the Portra edit");
                checkVelviaTimelineAndThumbnail(time);
                changeStock(proviaKey);
                require(render(time) == positive, "Provia did not recover after the Velvia edit");
                change("CameraFilmFormatMm", {8.0});
                change("FilmGrainTexelPitchUm", {0.5});
                change("FilmGrainAmountEv", {3.0});
                set_grain_geometry(host, effect, {{0, 0, 3840, 2160}, {0, 0, 1920, 1080}, {0.5, 0.5}});
                change("GrainActive", {0});
                const auto off = render(time);
                change("GrainActive", {1});
                for (const double colour : {0.0, 0.35, 1.0}) {
                    change("FilmGrainChromaFraction", {colour});
                    const auto on = render(time);
                    require(on != off && render(time) == on, "maximum-gain calibrated Provia proxy must be active and repeatable");
                }
                completePositiveCase({{"case_id", test.id}, {"route", test.routeName}, {"full_active_and_repeatable", true}, {"legacy_and_grain_off", true}, {"thumbnail_and_fractional_time", true}, {"calibrated_and_integrated_proxy", true}, {"portra_provia_portra_provia_word_exact", true}, {"velvia_timeline_thumbnail_and_provia_recovery", true}, {"maximum_gain_calibrated_proxy", true}}, "destroy Provia witness");
                continue;
            }
            if (vision3Trial) {
                constexpr double time = 37.375;
                change("GrainModel", {std::string("film_v1")});
                change("CameraFilmFormatMm", {8.0});
                change("FilmGrainTexelPitchUm", {0.5});
                Json stocks = Json::array();
                for (const auto* key : vision3TrialStocks) {
                    changeStock(key);
                    change("GrainActive", {0});
                    const auto off = render(time);
                    change("GrainActive", {1});
                    for (const double colour : {0.35, 1.0}) {
                        change("FilmGrainChromaFraction", {colour});
                        change("FilmGrainAmountEv", {2.75});
                        const auto passing = render(time);
                        require(passing != off, "Vision3 high-gain render was inactive");
                        change("FilmGrainAmountEv", {3.0});
                        const bool rejected = unitFootprintHighGain && key == vision3TrialStocks[1] && colour == 0.35;
                        if (rejected) {
                            rejectAdmission("Grain v2 exceeds the scanner and enlarger transmission range");
                            change("FilmGrainAmountEv", {2.75});
                            require(render(time) == passing, "200T did not recover its paused frame after the spectral rejection");
                        } else {
                            const auto maximum = render(time);
                            require(maximum != passing && render(time) == maximum,
                                    "maximum-gain Vision3 grain must respond to Amount and repeat exactly");
                        }
                        stocks.push_back({{"stock", key}, {"colour", colour}, {"plus_3_ev_rejected", rejected}, {"passing_ev", 2.75}});
                    }
                }
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"width", test.width}, {"size_um", 0.5}, {"format_mm", 8}, {"stocks", std::move(stocks)}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "Vision3 50D and 200T high-gain destroy");
                device.release_images();
                continue;
            }
            if (veritaAndVision3) {
                constexpr double time = 37.375;
                constexpr std::string_view spectral = "Grain v2 exceeds the scanner and enlarger transmission range";
                change("GrainActive", {1});
                change("GrainModel", {std::string("film_v1")});
                change("CameraFilmFormatMm", {8.0});
                change("FilmGrainTexelPitchUm", {0.5});
                change("FilmGrainChromaFraction", {0.35});
                Json stocks = Json::array();
                for (const auto* key : cinemaStocks) {
                    const std::string_view stock(key);
                    changeStock(key);
                    const double recoveryEv = unitFootprintHighGain && stock == cinemaStocks[2] ? 2.0 : 2.5;
                    change("FilmGrainAmountEv", {recoveryEv});
                    const auto passing = render(time);
                    change("FilmGrainAmountEv", {3.0});
                    const bool rejected = stock == cinemaStocks[2] || (unitFootprintHighGain && stock == cinemaStocks[1]);
                    if (rejected) {
                        rejectAdmission(spectral);
                        if (unitFootprintHighGain && stock == cinemaStocks[2]) {
                            change("FilmGrainChromaFraction", {1.0});
                            rejectAdmission("Grain v2 projection requires a finite CMY span within 64 D");
                            change("FilmGrainChromaFraction", {0.35});
                        }
                        change("FilmGrainAmountEv", {recoveryEv});
                        require(render(time) == passing, "high-gain rejection changed the recovered paused frame");
                    } else {
                        require(render(time) != passing, "high-gain render ignored Amount");
                    }
                    stocks.push_back({{"stock", key}, {"passing_ev", recoveryEv}, {"plus_3_ev_rejected", rejected}});
                }
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"width", test.width}, {"size_um", 0.5}, {"colour", 0.35}, {"format_mm", 8}, {"stocks", std::move(stocks)}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "VERITA and Vision3 high-gain destroy");
                device.release_images();
                continue;
            }
            if (xtraAndUltraMax) {
                constexpr double time = 37.375;
                change("GrainActive", {1});
                change("GrainModel", {std::string("film_v1")});
                change("CameraFilmFormatMm", {8.0});
                change("FilmGrainTexelPitchUm", {0.5});
                change("FilmGrainChromaFraction", {0.35});
                changeStock("fujifilm_xtra_400");
                change("FilmGrainAmountEv", {3.0});
                const auto xtra = render(time);

                changeStock("kodak_ultramax_400");
                change("FilmGrainAmountEv", {2.5});
                const auto highGain = render(time);
                change("FilmGrainAmountEv", {3.0});
                rejectAdmission("Grain v2 exceeds the scanner and enlarger transmission range");
                change("FilmGrainAmountEv", {2.5});
                require(render(time) == highGain, "Ultramax frame did not recover after the high-gain rejection");
                change("FilmGrainTexelPitchUm", {4.0});
                change("FilmGrainAmountEv", {3.0});
                const auto subtexel = render(time);
                change("GrainActive", {0});
                require(render(time) != subtexel, "Ultramax subtexel grain was inactive");
                change("GrainActive", {1});
                change("FilmGrainTexelPitchUm", {0.5});
                changeStock("fujifilm_xtra_400");
                require(render(time) == xtra, "X-Tra did not recover after the Ultramax admission checks");
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"ultramax_high_gain_recovery", true}, {"subtexel_grain_active", true}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "stock pair small-format destroy");
                device.release_images();
                continue;
            }
            if (smallFormatHighGain) {
                constexpr double time = 0.0;
                struct Request {
                    int width, height;
                    double mm, amount, colour;
                };
                constexpr std::array requests{
                    Request{4832, 96, 8.0, 3.0, 1.0},
                    Request{4832, 96, 11.66, 3.0, 1.0},
                    Request{3840, 96, 8.0, 3.0, 1.0},
                    Request{3840, 96, 11.66, 3.0, 1.0},
                    Request{4832, 2016, 8.0, 3.0, 1.0},
                    Request{4832, 2016, 11.66, 3.0, 1.0},
                    Request{1920, 96, 8.0, 3.0, 1.0},
                    Request{1920, 96, 11.66, 3.0, 1.0},
                    Request{4832, 96, 8.0, 2.0, 1.0},
                    Request{4832, 96, 36.0, 3.0, 1.0},
                    Request{16000, 16, 8.0, 3.0, 0.0},
                };
                auto full = [&](int width, int height) {
                    device.release_images();
                    renderTest.width = width;
                    renderTest.height = height;
                    source = flat_grain_source(renderTest);
                    const auto imageBytes = source.size() * sizeof(float);
                    require_cuda(cudaMalloc(&device.source, imageBytes), "allocate Full source");
                    require_cuda(cudaMalloc(&device.destination, imageBytes), "allocate Full destination");
                    configure(host, effect, renderTest, device);
                };
                change("GrainModel", {std::string("film_v1")});
                change("GrainActive", {1});
                const auto reference = render(time);
                Json rows = Json::array();
                std::set<std::tuple<int, int, double>> highGain;
                for (const auto& [width, height, mm, amount, colour] : requests) {
                    if (renderTest.width != width || renderTest.height != height) {
                        full(width, height);
                    }
                    change("GrainActive", {0});
                    change("CameraFilmFormatMm", {mm});
                    change("FilmGrainAmountEv", {amount});
                    change("FilmGrainTexelPitchUm", {0.5});
                    change("FilmGrainChromaFraction", {colour});
                    require(host.value(effect, "CameraFilmFormatPreset") == std::vector<InstanceValue>{0} &&
                                host.value(effect, "CameraFilmFormatMm") == std::vector<InstanceValue>{mm} &&
                                host.value(effect, "FilmGrainAmountEv") == std::vector<InstanceValue>{amount} &&
                                host.value(effect, "FilmGrainTexelPitchUm") == std::vector<InstanceValue>{0.5} &&
                                host.value(effect, "FilmGrainChromaFraction") == std::vector<InstanceValue>{colour},
                            "effective Grain v2 settings differ from the high-gain request");
                    const double frame = colour == 1.0 ? time : 37.375;
                    const auto off = render(frame);
                    change("GrainActive", {1});
                    const auto sampleWidth = static_cast<float>(static_cast<double>(static_cast<float>(mm)) * 2000.0 / width);
                    Json row{{"width", width}, {"height", height}, {"mm", mm}, {"amount_ev", amount}, {"size_um", 0.5}, {"colour", colour}, {"sample_width", sampleWidth}, {"grain_changes_output", false}};
                    try {
                        const auto on = render(frame);
                        require(on != off, "Grain v2 did not change matched grain-off pixels");
                        if (colour < 1.0) {
                            require(render(frame) == on, "Portra high-gain reduced Colour did not repeat");
                            row["paused_frame_repeats"] = true;
                        }
                        row["grain_changes_output"] = true;
                        row["ofx_status"] = kOfxStatOK;
                        row["finite_rgb"] = true;
                        row["alpha_padding_source_preserved"] = true;
                        row["released_both_images_once"] = true;
                        if (height == 96 && width == 4832 && amount == 3.0 && mm == 8.0) {
                            changeStock("kodak_gold_200");
                            change("GrainActive", {0});
                            const auto goldOff = render(37.375);
                            change("GrainActive", {1});
                            require(render(37.375) != goldOff, "Gold high-gain Grain v2 did not change delivered pixels");
                            row["gold_high_gain_fractional"] = true;
                            changeStock("kodak_ektar_100");
                            change("GrainActive", {0});
                            const auto ektarOff = render(37.375);
                            change("GrainActive", {1});
                            const auto ektar = render(37.375);
                            require(ektar != ektarOff, "Ektar high-gain Grain v2 did not change delivered pixels");
                            change("FilmGrainChromaFraction", {0.0});
                            const auto ektarZeroColour = render(37.375);
                            require(ektarZeroColour != ektar && ektarZeroColour != ektarOff,
                                    "Ektar high-gain zero Colour did not change active grain");
                            change("FilmGrainChromaFraction", colourDefault);
                            require(render(37.375) == ektar, "Ektar high-gain Colour edit did not recover");
                            changeStock("kodak_portra_400");
                            row["ektar_high_gain_fractional_and_zero_colour"] = true;
                        }
                        if (mm != 36.0 && width != 1920 && amount == 3.0 && colour == 1.0) {
                            require(highGain.emplace(width, height, mm).second, "repeated high-gain Full combination");
                        }
                    } catch (const std::exception& error) {
                        row["failure"] = error.what();
                    }
                    std::cout << test.id << ' ' << row.dump() << '\n';
                    rows.push_back(std::move(row));
                }
                full(test.width, test.height);
                change("CameraFilmFormatMm", {36.0});
                change("FilmGrainAmountEv", amountDefault);
                change("FilmGrainTexelPitchUm", sizeDefault);
                change("FilmGrainChromaFraction", colourDefault);
                require(render(time) == reference, "restored 36 mm Grain v2 frame changed");
                const std::set expected{
                    std::tuple{3840, 96, 8.0},
                    std::tuple{3840, 96, 11.66},
                    std::tuple{4832, 96, 8.0},
                    std::tuple{4832, 96, 11.66},
                    std::tuple{4832, 2016, 8.0},
                    std::tuple{4832, 2016, 11.66},
                };
                const bool passed = highGain == expected && std::ranges::all_of(rows, [](const auto& row) {
                                        return row.contains("ofx_status") && !row.contains("failure");
                                    });
                allPassed = allPassed && passed;
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"renders", std::move(rows)}, {"paused_36mm_returned", true}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "preview destroy");
                device.release_images();
                continue;
            }
            if (timeEndpoint) {
                constexpr double below29 = 0.29 * 100.0;
                static_assert(below29 < 29.0);
                const auto clean = render(29.0);
                change("GrainModel", {std::string("film_v1")});
                change("GrainActive", {1});
                const auto frame29 = render(below29);
                require(render(29.0) == frame29, "Grain v2 words differ just below and at frame 29");
                require(frame29 != clean, "Grain v2 at frame 29 did not change grain-off pixels");
                const auto frame38 = render(37.99999999);
                require(render(38.0) == frame38, "Grain v2 words differ just below and at frame 38");
                const auto frame0 = render(-1e-8);
                require(render(0.0) == frame0, "Grain v2 words differ across the negative-to-zero endpoint");
                require(frame29 != frame38 && frame29 != frame0 && frame38 != frame0, "distinct Grain v2 frame seeds did not change pixels");
                require(render(below29) == frame29, "Grain v2 did not return bit-exactly to the earlier paused frame");

                struct Diagnostic {
                    std::string_view id;
                    std::string_view text;
                };
                const auto reject = [&](double time, const Diagnostic& expected) {
                    host.set_property(host.action_args(), kOfxPropTime, {time});
                    const auto sourceBefore = host.image_release_count(effect, "Source");
                    const auto outputBefore = host.image_release_count(effect, "Output");
                    host.clear_calls();
                    require(lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args()) == kOfxStatFailed && !host.callback_error(),
                            "Grain v2 admission did not return kOfxStatFailed");
                    require(host.image_release_count(effect, "Source") == sourceBefore + 1 &&
                                host.image_release_count(effect, "Output") == outputBefore + 1,
                            "Grain v2 admission failure did not release both images exactly once");
                    int messages = 0;
                    for (const auto& call : host.calls()) {
                        if (call.operation != "message") {
                            continue;
                        }
                        ++messages;
                        require(call.property == kOfxMessageError && call.values.size() == 2 &&
                                    std::get<std::string>(call.values[0]) == expected.id &&
                                    std::get<std::string>(call.values[1]).starts_with(expected.text),
                                "Grain v2 admission reported the wrong diagnostic");
                    }
                    require(messages == 1, "expected exactly one Grain v2 admission diagnostic");
                };
                for (const double limit : {-1'000'000.0, 1'000'000.0}) {
                    (void)render(limit);
                    reject(std::nextafter(limit, limit * 2.0),
                           {"FilmJuicerFilmGrainTime", "Grain v2 frame time must be finite and within -1000000 to 1000000 frames, inclusive."});
                    require(render(29.0) == frame29, "Grain v2 did not recover after time rejection");
                }
                const OfxRectD canonical{0.0, 0.0, static_cast<double>(test.width), static_cast<double>(test.height)};
                auto mismatch = canonical;
                ++mismatch.x2;
                host.set_clip_region(effect, "Source", mismatch);
                reject(29.0, {"FilmJuicerFilmGrainGeometry", "Grain v2 requires complete square-pixel source and output images"});
                host.set_clip_region(effect, "Source", canonical);
                require(render(29.0) == frame29, "Grain v2 did not recover after geometry rejection");
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"equal_endpoint_words_at", {29, 38, 0}}, {"film_changes_output", true}, {"distinct_seeds_change_output", true}, {"paused_repeat", true}, {"accepted_time_limits", {-1'000'000, 1'000'000}}, {"time_and_geometry_recovered", true}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "preview destroy");
                device.release_images();
                continue;
            }
            if (eightMmProxy || clippedQuarter) {
                if (portraTrial) {
                    changeStock(portraTrialKey);
                }
                source = flat_grain_source(test);
                change("CouplersActive", {0});
                change("GrainModel", {std::string("film_v1")});
                change("FilmGrainAmountEv", {0.0});
                change("FilmGrainChromaFraction", {1.0});
                change("FilmGrainTexelPitchUm", {eightMmProxy ? 4.0 : 1.0});
                if (eightMmProxy) {
                    change("CameraFilmFormatPreset", {0});
                    change("CameraFilmFormatMm", {8.0});
                }
                set_grain_geometry(host, effect, eightMmProxy ? kEightMmProxy : kClippedQuarter);
                change("GrainActive", {0});
                const auto clean = render(0.0);
                change("GrainActive", {1});
                const auto paused = render(0.0);
                require(paused != clean && render(0.0) == paused, "expected active grain and an exact paused repeat");
                if (eightMmProxy) {
                    set_grain_geometry(host, effect, kBelowMinimumSample);
                    rejectAdmission("Grain v2 unsupported sample footprint (film_long_edge_mm=8, grain_size_um=4, footprint_texels=0.1220703125, supported_texels=0.244140625..=240000) (rendered=32x16, action_scale=", true);
                    set_grain_geometry(host, effect, kEightMmProxy);
                    require(render(0.0) == paused, "minimum-width proxy did not recover bit-exactly");
                }
                if (clippedQuarter) {
                    set_grain_geometry(host, effect, kOffsetQuarter);
                    change("GrainActive", {0});
                    require(render(0.0) == clean, "clipped and square Quarter clean RGB words differ");
                    change("GrainActive", {1});
                    require(render(0.0) == paused, "clipped and square Quarter grained RGB words differ");

                    device.release_images();
                    renderTest.width = 960;
                    renderTest.height = 1;
                    source = flat_grain_source(renderTest);
                    const auto shiftedBytes = source.size() * sizeof(float);
                    require_cuda(cudaMalloc(&device.source, shiftedBytes), "allocate shifted source");
                    require_cuda(cudaMalloc(&device.destination, shiftedBytes), "allocate shifted destination");
                    configure(host, effect, renderTest, device);
                    set_grain_geometry(host, effect, kShiftedQuarter);
                    change("GrainActive", {0});
                    const auto shiftedClean = render(0.0);
                    change("GrainActive", {1});
                    const auto shiftedV2 = render(0.0);
                    // This pixel straddles the first 128-texel placement seam.
                    require(!std::equal(shiftedV2.begin() + 12, shiftedV2.begin() + 15, shiftedClean.begin() + 12),
                            "shifted seam interior did not receive Grain v2");
                    set_grain_geometry(host, effect, kShiftedClipped);
                    require(render(0.0) == shiftedV2, "equivalent shifted Grain v2 delivered words differ");
                    change("GrainActive", {0});
                    require(render(0.0) == shiftedClean, "equivalent shifted clean delivered words differ");
                    set_grain_geometry(host, effect, kShiftedQuarter);
                    change("GrainActive", {1});
                    require(render(0.0) == shiftedV2, "Grain v2 did not return to the first shifted encoding");
                    std::cout << test.id << " equivalent shifted delivered words; active seam interior\n";
                }
                Json row{{"case_id", test.id}, {"route", test.routeName}, {"paused_repeat", true}};
                if (eightMmProxy) {
                    row["sample_footprint_recovered"] = true;
                    // At 1:256 each pixel integrates 256 Full cells per axis.
                    // Gold must therefore use the prepared proxy workspace.
                    changeStock("kodak_gold_200");
                    change("GrainActive", {0});
                    const auto cleanGold = render(0.0);
                    change("GrainActive", {1});
                    const auto proxyGold = render(0.0);
                    require(proxyGold != cleanGold && proxyGold == render(0.0),
                            "Gold workspace-backed proxy was not active and repeatable");
                    row["gold_integrated_proxy_workspace"] = true;
                    changeStock("kodak_ektar_100");
                    change("GrainActive", {0});
                    const auto cleanEktar = render(0.0);
                    change("GrainActive", {1});
                    const auto proxyEktar = render(0.0);
                    require(proxyEktar != cleanEktar && proxyEktar == render(0.0),
                            "Ektar workspace-backed sub-texel proxy was not active and repeatable");
                    row["ektar_integrated_proxy_workspace"] = true;
                }
                routes.push_back(std::move(row));
                require(lifecycle.destroy(effect) == kOfxStatOK, "preview destroy");
                device.release_images();
                continue;
            }
            if (proxySequence || smallerFormats || largerFormats || thumbnails) {
                auto resize = [&](int width, int height) {
                    device.release_images();
                    renderTest.width = width;
                    renderTest.height = height;
                    source = initial_source(renderTest);
                    const auto imageBytes = source.size() * sizeof(float);
                    require_cuda(cudaMalloc(&device.source, imageBytes), "allocate proxy source");
                    require_cuda(cudaMalloc(&device.destination, imageBytes), "allocate proxy destination");
                    configure(host, effect, renderTest, device);
                };
                auto geometry = [&](int divisor) {
                    resize(4832 / divisor, 2016 / divisor);
                    const double scale = 1.0 / divisor;
                    host.set_property(host.action_args(), kOfxImageEffectPropRenderScale, {scale, scale});
                    for (const auto* clip : {"Source", "Output"}) {
                        host.set_image_property(effect, clip, kOfxImageEffectPropRenderScale, {scale, scale});
                        host.set_clip_region(effect, clip, OfxRectD{0.0, 0.0, 4832.0, 2016.0});
                    }
                };
                change("GrainModel", {std::string("film_v1")});
                if (thumbnails) {
                    constexpr double time = 158.0;
                    change("HalationActive", {1});
                    change("HalationHighlightBoostEv", {1.0});
                    change("CameraDiffusionEnabled", {1});
                    change("PrintDiffusionEnabled", {1});
                    change("ScannerLensBlurSigmaPx", {1.0});
                    change("ScannerUnsharpMask", {0.7, 0.7});
                    change("GlareActive", {1});
                    Json rows = Json::array();
                    Json flags = Json::array();
                    Json mismatches = Json::array();
                    auto sourceFlag = [&](std::vector<InstanceValue> values) {
                        host.set_clip_property(effect, "Source", kOfxImageClipPropThumbnail, std::move(values));
                    };
                    auto outputFlag = [&](std::vector<InstanceValue> values) {
                        host.set_clip_property(effect, "Output", kOfxImageClipPropThumbnail, std::move(values));
                    };
                    const auto reject = [&](OfxStatus expected, std::string_view id, std::string_view text) {
                        host.set_property(host.action_args(), kOfxPropTime, {time});
                        const auto sourceBefore = host.image_release_count(effect, "Source");
                        const auto outputBefore = host.image_release_count(effect, "Output");
                        host.clear_calls();
                        const auto status = lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args());
                        require(status == expected && !host.callback_error(),
                                std::string(id) + ": unexpected render status " + std::to_string(status));
                        require(host.image_release_count(effect, "Source") == sourceBefore + 1 &&
                                    host.image_release_count(effect, "Output") == outputBefore + 1,
                                "rejected thumbnail witness render did not release both images exactly once");
                        int messages = 0;
                        for (const auto& call : host.calls()) {
                            if (call.operation != "message") {
                                continue;
                            }
                            ++messages;
                            require(call.property == kOfxMessageError && call.values.size() == 2 &&
                                        std::get<std::string>(call.values[0]) == id &&
                                        std::get<std::string>(call.values[1]).starts_with(text),
                                    "unexpected thumbnail witness rejection diagnostic");
                        }
                        require(messages == 1, "expected one thumbnail witness rejection diagnostic");
                    };
                    for (const auto& [width, height] : std::array{std::pair{92, 46}, std::pair{151, 63}, std::pair{100, 50}}) {
                        const std::vector<InstanceValue> scale{width / 4832.0, height / 2016.0};
                        auto resized = [&] {
                            resize(width, height);
                            host.set_property(host.action_args(), kOfxImageEffectPropRenderScale, scale);
                            for (const auto* clip : {"Source", "Output"}) {
                                host.set_clip_region(effect, clip, OfxRectD{0.0, 0.0, 4832.0, 2016.0});
                            }
                        };
                        resized();
                        sourceFlag({});
                        outputFlag({});
                        change("GrainActive", {0});
                        change("FilmDustAmount", {0.0});
                        change("FilmScratchAmount", {0.0});
                        const auto clean = render(time);
                        change("FilmDustAmount", {10.0});
                        change("FilmScratchAmount", {10.0});
                        // Use Legacy at the physical image scale as the processed reference.
                        change("GrainModel", {std::string("current")});
                        for (const auto* clip : {"Source", "Output"}) {
                            host.set_image_property(effect, clip, kOfxImageEffectPropRenderScale, scale);
                        }
                        const auto artifacts = render(time);
                        require(artifacts != clean, "dust and scratches did not change the processed reference");
                        change("GrainModel", {std::string("film_v1")});
                        for (const auto* clip : {"Source", "Output"}) {
                            host.set_image_property(effect, clip, kOfxImageEffectPropRenderScale, {1.0, 1.0});
                        }
                        require(render(time) == artifacts, "unit image scales changed grain-off artifact geometry");
                        change("GrainActive", {1});
                        const auto grained = render(time);
                        require(grained != artifacts, "absent thumbnail flag suppressed Grain v2");
                        const auto thumbnail = thumbnailReference(time);
                        require(thumbnail != grained, "thumbnail effects did not change the output");
                        if (width == 92) {
                            struct FlagCase {
                                const char* id;
                                std::vector<InstanceValue> source;
                                std::vector<InstanceValue> output;
                                bool thumbnail = false;
                            };
                            // Empty storage erases the property. Only one or two
                            // scalar ones without any explicit veto select the thumbnail recipe.
                            const std::array flagCases{
                                FlagCase{"absent-absent", {}, {}},
                                FlagCase{"source-one", {1}, {}, true},
                                FlagCase{"output-one", {}, {1}, true},
                                FlagCase{"both-one", {1}, {1}, true},
                                FlagCase{"source-zero", {0}, {}},
                                FlagCase{"output-zero", {}, {0}},
                                FlagCase{"both-zero", {0}, {0}},
                                FlagCase{"source-one-output-zero", {1}, {0}},
                                FlagCase{"source-zero-output-one", {0}, {1}},
                                FlagCase{"source-two", {2}, {}},
                                FlagCase{"output-two", {}, {2}},
                                FlagCase{"source-two-output-one", {2}, {1}},
                                FlagCase{"source-one-output-two", {1}, {2}},
                                FlagCase{"source-vector", {1, 0}, {}},
                                FlagCase{"output-vector", {}, {1, 0}},
                                FlagCase{"source-vector-output-one", {1, 0}, {1}},
                                FlagCase{"source-one-output-vector", {1}, {1, 0}},
                                FlagCase{"source-string", {std::string("1")}, {}},
                                FlagCase{"output-string", {}, {std::string("1")}},
                                FlagCase{"source-string-output-one", {std::string("1")}, {1}},
                                FlagCase{"source-one-output-string", {1}, {std::string("1")}},
                            };
                            for (const auto& entry : flagCases) {
                                sourceFlag(entry.source);
                                outputFlag(entry.output);
                                lastEdit = std::string("thumbnail flag ") + entry.id;
                                require(render(time) == (entry.thumbnail ? thumbnail : grained),
                                        std::string("wrong thumbnail flag pixels: ") + entry.id);
                                flags.push_back(Json::array({entry.id, entry.thumbnail ? "thumbnail-reference" : "timeline-film"}));
                            }

                            sourceFlag({1});
                            outputFlag({1});
                            struct FlagFault {
                                const char* operation;
                                OfxStatus status;
                            };
                            for (const auto& [operation, status] : std::array{
                                     FlagFault{"dimension", kOfxStatFailed},
                                     FlagFault{"dimension", kOfxStatErrUnsupported},
                                     FlagFault{"get_int", kOfxStatErrUnknown},
                                     FlagFault{"get_int", kOfxStatErrUnsupported},
                                 }) {
                                const auto property = std::string(operation) + "/" + kOfxImageClipPropThumbnail;
                                auto checkFault = [&](std::string_view clip) {
                                    const auto words = render(time);
                                    const auto hits = std::count_if(host.calls().begin(), host.calls().end(), [&](const auto& call) {
                                        return call.target == clip && call.property == kOfxImageClipPropThumbnail &&
                                               call.operation == operation && call.status == status;
                                    });
                                    require(hits == 1, "thumbnail property fault did not reach its intended clip and operation");
                                    require(words == grained, "thumbnail property fault suppressed Grain v2");
                                    flags.push_back(Json::array({clip, operation, status, "timeline-film"}));
                                };
                                host.fail_next(property, status);
                                checkFault("Source");
                                host.fail_on_nth(2, property, status);
                                checkFault("Output");
                            }
                            require(render(time) == thumbnail, "valid flags did not recover after the property faults");

                            // Invalid but still captured as enabled Grain v2; geometry
                            // and stock are unchanged so they cannot mask rejection.
                            change("FilmGrainAmountEv", {4.0});
                            const auto rejectFilmControls = [&] {
                                reject(kOfxStatErrFatal, "FilmJuicerRenderAdmission", kGrainV2Admission);
                            };
                            rejectFilmControls();
                            sourceFlag({});
                            outputFlag({});
                            rejectFilmControls();
                            change("FilmGrainAmountEv", amountDefault);
                            require(render(time) == grained, "restored Grain v2 controls did not recover timeline words");
                            sourceFlag({1});
                            require(render(time) == thumbnail, "restored Grain v2 controls did not recover thumbnail words");
                            sourceFlag({});
                            change("FilmGrainAmountEv", {1.0});
                            require(render(time) != grained, "valid Grain v2 amount edit did not change delivered pixels");
                            change("FilmGrainAmountEv", amountDefault);
                            require(render(time) == grained, "timeline did not return to the original Grain v2 amount words");
                        }
                        sourceFlag({1});
                        outputFlag({});
                        require(render(time) == thumbnail, "Source thumbnail did not match the manually simplified grade");
                        sourceFlag({});
                        geometry(8);
                        const auto timeline = render(time);
                        resized();
                        outputFlag({1});
                        require(render(time) == thumbnail, "Output thumbnail did not match the manually simplified grade");
                        geometry(8);
                        outputFlag({});
                        require(render(time) == timeline, "timeline Grain v2 changed after a flagged thumbnail");
                        rows.push_back({{"width", width}, {"height", height}, {"artifacts_change_pixels", true}, {"film_differs_from_artifacts", true}, {"processed_thumbnail_matches", true}, {"timeline_returned", true}});
                    }
                    for (const auto& [rasterWidth, mappedWidth] : std::array{std::pair{100, 101}, std::pair{101, 100}}) {
                        resize(rasterWidth, 50);
                        for (const auto* clip : {"Source", "Output"}) {
                            host.set_clip_region(effect, clip, OfxRectD{0.0, 0.0, 4832.0, 2016.0});
                        }
                        host.set_property(host.action_args(), kOfxImageEffectPropRenderScale, {mappedWidth / 4832.0, 50.0 / 2016.0});
                        reject(kOfxStatFailed, "FilmJuicerFilmGrainGeometry", "Grain v2 requires complete square-pixel source and output images");
                        mismatches.push_back(Json::array({rasterWidth, mappedWidth, kOfxStatFailed}));
                    }
                    geometry(8);
                    change("GrainActive", {0});
                    const auto off = render(time);
                    change("GrainModel", {std::string("current")});
                    for (const auto* clip : {"Source", "Output"}) {
                        host.set_image_property(effect, clip, kOfxImageEffectPropRenderScale, {1.0, 1.0});
                    }
                    const auto legacyThumbnail = thumbnailReference(time);
                    geometry(8);
                    change("GrainActive", {1});
                    const auto legacy = render(time);
                    require(legacy != off, "Legacy grain did not change grain-off effects pixels");
                    for (const auto* clip : {"Source", "Output"}) {
                        host.set_image_property(effect, clip, kOfxImageEffectPropRenderScale, {1.0, 1.0});
                    }
                    const auto legacyUnit = render(time);
                    require(legacyUnit != legacy, "Legacy did not use its source image scale");
                    sourceFlag({1});
                    outputFlag({1});
                    require(render(time) == legacyThumbnail && legacyThumbnail != legacyUnit,
                            "Legacy thumbnail did not match the manually simplified grade");
                    sourceFlag({});
                    outputFlag({});
                    geometry(8);
                    require(render(time) == legacy, "Legacy did not recover when the source image scale returned");
                    routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"renders", std::move(rows)}, {"flag_raster", {92, 46}}, {"flag_checks", std::move(flags)}, {"property_faults_recovered", true}, {"film_controls_rejected", {{"thumbnail", kOfxStatErrFatal}, {"timeline", kOfxStatErrFatal}, {"diagnostic", "FilmJuicerRenderAdmission"}, {"recovered", true}}}, {"film_amount_edit_changed_words_and_returned", true}, {"one_pixel_mismatches", std::move(mismatches)}, {"current_image_scale_preserved", true}, {"images_released_once", true}});
                    require(lifecycle.destroy(effect) == kOfxStatOK, "preview destroy");
                    device.release_images();
                    continue;
                }
                if (smallerFormats || largerFormats) {
                    Json rows = Json::array();
                    auto selectFormat = [&](int preset, double mm) {
                        if (preset == 0) {
                            change("CameraFilmFormatMm", {mm});
                        } else {
                            change("CameraFilmFormatPreset", {preset});
                        }
                        require(host.value(effect, "CameraFilmFormatPreset") == std::vector<InstanceValue>{preset} &&
                                    host.value(effect, "CameraFilmFormatMm") == std::vector<InstanceValue>{mm},
                                "effective film format differs from the host edit");
                    };
                    const double frameTime = largerFormats ? 158.0 : 37.0;
                    auto filmFrame = [&](double mm, double size) {
                        change("FilmGrainTexelPitchUm", {size});
                        lastEdit += " for " + std::to_string(mm) + " mm at Size " + std::to_string(size);
                        auto frame = render(frameTime);
                        const auto footprint = (mm * 1000.0) / std::max(renderTest.width, renderTest.height) / size;
                        rows.push_back({{"mm", mm}, {"size_um", size}, {"width", renderTest.width}, {"height", renderTest.height}, {"expected_footprint", footprint}, {"ofx_status", kOfxStatOK}});
                        return frame;
                    };
                    change("GrainActive", {1});
                    if (largerFormats) {
                        // Resolve project-open geometry as recorded at time 158.
                        constexpr double scaleX = 92.0 / 4832.0;
                        constexpr double scaleY = 46.0 / 2016.0;
                        host.set_property(host.action_args(), kOfxImageEffectPropRenderScale, {scaleX, scaleY});
                        for (const auto* clip : {"Source", "Output"}) {
                            host.set_image_property(effect, clip, kOfxImageEffectPropRenderScale, {1.0, 1.0});
                            host.set_clip_region(effect, clip, OfxRectD{0.0, 0.0, 4832.0, 2016.0});
                        }
                        for (const auto& [preset, mm] : std::array{std::pair{2, 36.0}, std::pair{5, 120.0}}) {
                            selectFormat(preset, mm);
                            for (const double size : {0.5, 1.0, 4.0}) {
                                (void)filmFrame(mm, size);
                            }
                        }
                        const auto thumbnail = render(158.0);
                        host.set_image_property(effect, "Output", kOfxImageEffectPropRenderScale, {scaleX, scaleY});
                        host.clear_calls();
                        require(lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args()) == kOfxStatFailed,
                                "thumbnail with inconsistent image scales was not rejected");
                        host.set_image_property(effect, "Output", kOfxImageEffectPropRenderScale, {1.0, 1.0});
                        require(render(158.0) == thumbnail, "thumbnail did not recover after scale rejection");

                        changeStock("kodak_ektar_100");
                        selectFormat(5, 120.0);
                        change("FilmGrainTexelPitchUm", {0.5});
                        change("FilmGrainAmountEv", {3.0});
                        change("FilmGrainChromaFraction", {0.35});
                        change("GrainActive", {0});
                        const auto ektarOff = render(frameTime);
                        change("GrainActive", {1});
                        const auto ektarPeriodic = render(frameTime);
                        require(ektarPeriodic != ektarOff && ektarPeriodic == render(frameTime),
                                "Ektar 120 mm wide periodic render was not active and repeatable");
                        changeStock("kodak_portra_400");
                        change("FilmGrainAmountEv", amountDefault);
                        change("FilmGrainChromaFraction", colourDefault);

                        geometry(1);
                        for (const auto& [preset, mm] : std::array{std::pair{9, 37.72}, std::pair{0, 48.5}, std::pair{3, 56.0}, std::pair{4, 70.0}, std::pair{10, 70.4}, std::pair{5, 120.0}}) {
                            selectFormat(preset, mm);
                            (void)filmFrame(mm, 1.0);
                        }
                        change("CouplersActive", {0});
                        change("GlareActive", {0});
                        const auto native = filmFrame(120.0, 0.5);
                        set_grain_geometry(host, effect, {{0, 0, 9664, 4032}, {0, 0, 4832, 2016}, {0.5, 0.5}});
                        require(render(frameTime) != native, "equal rendered pitch reused native Full grain on the proxy");
                        set_grain_geometry(host, effect, {{0, 0, 4832, 2016}, {0, 0, 4832, 2016}, {1.0, 1.0}});
                        require(render(frameTime) == native, "120 mm native Full did not return bit-exactly after the proxy");
                        std::cout << test.id << " 120 mm equal-pitch Full/proxy/Full passed\n";
                        change("CouplersActive", {1});
                        change("GlareActive", {1});
                        (void)filmFrame(120.0, 4.0);
                        geometry(2);
                        (void)filmFrame(120.0, 0.5);
                        geometry(8);
                        (void)filmFrame(120.0, 0.5);
                        routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"renders", std::move(rows)}, {"thumbnail_recovered", true}, {"ektar_120mm_wide_periodic", true}});
                        require(lifecycle.destroy(effect) == kOfxStatOK, "preview destroy");
                        device.release_images();
                        continue;
                    }
                    selectFormat(2, 36.0);
                    const auto reference = filmFrame(36.0, 1.0);
                    selectFormat(6, 11.66);
                    require(filmFrame(11.66, 1.0) != reference, "the format edit did not change the delivered image");
                    selectFormat(2, 36.0);
                    require(filmFrame(36.0, 1.0) == reference, "36 mm output changed after paused format edits");
                    for (const auto& [preset, mm] : std::array{std::pair{2, 36.0}, std::pair{0, 35.0}, std::pair{8, 24.89}, std::pair{6, 11.66}}) {
                        selectFormat(preset, mm);
                        for (const double size : {0.5, 1.0, 4.0}) {
                            if (size != 1.0 || (preset != 2 && preset != 6)) {
                                (void)filmFrame(mm, size);
                            }
                        }
                    }
                    selectFormat(0, 8.0);
                    const auto smaller = filmFrame(8.0, 4.0);
                    change("GrainActive", {0});
                    const auto off = render(37.0);
                    require(smaller != off, "8 mm Grain v2 did not change delivered pixels");
                    change("GrainModel", {std::string("current")});
                    change("GrainActive", {1});
                    require(render(37.0) != off, "8 mm Legacy did not change delivered pixels");

                    resize(8192, 16);
                    change("GrainModel", {std::string("film_v1")});
                    selectFormat(0, 8.0);
                    change("FilmGrainTexelPitchUm", {4.0});
                    rejectAdmission("Grain v2 unsupported rendered footprint (film_long_edge_mm=8, grain_size_um=4, footprint_texels=0.244140625, supported_texels=0.25..=240000) (rendered=8192x16, action_scale=", true);

                    geometry(2);
                    selectFormat(6, 11.66);
                    (void)filmFrame(11.66, 4.0);
                    routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"renders", std::move(rows)}, {"paused_36mm_returned", true}, {"current_and_off_at_8mm", true}, {"footprint_recovered", true}});
                    require(lifecycle.destroy(effect) == kOfxStatOK, "preview destroy");
                    device.release_images();
                    continue;
                }
                for (const int divisor : {1, 2, 4, 8}) {
                    geometry(divisor);
                    change("GrainActive", {0});
                    const auto off = render(37.0);
                    change("GrainActive", {1});
                    for (double size : {0.5, 1.0, 4.0}) {
                        change("FilmGrainTexelPitchUm", {size});
                        require(render(37.0) != off, "proxy Grain v2 did not change delivered pixels");
                    }
                }
                change("FilmGrainTexelPitchUm", {0.5});
                geometry(1);
                const auto full = render(37.0);
                geometry(4);
                const auto paused = render(37.0);
                require(render(38.0) != paused, "wide proxy grain did not advance on a static source");
                require(render(37.0) == paused, "wide proxy did not return bit-exactly to the paused frame");
                geometry(1);
                require(render(37.0) == full, "Full output changed after Quarter");
                host.set_property(host.action_args(), kOfxImageEffectPropRenderScale, {0.5, 0.5});
                host.clear_calls();
                require(lifecycle.call(kOfxImageEffectActionRender, effect, host.action_args()) == kOfxStatFailed,
                        "inconsistent action scale was not rejected");
                const auto& calls = host.calls();
                require(std::any_of(calls.begin(), calls.end(), [](const auto& call) {
                            return call.operation == "message" && !call.values.empty() &&
                                   call.values.front() == InstanceValue{std::string("FilmJuicerFilmGrainGeometry")};
                        }),
                        "inconsistent action scale did not report geometry error");
                host.set_property(host.action_args(), kOfxImageEffectPropRenderScale, {1.0, 1.0});
                require(render(37.0) == full, "valid frame did not recover after geometry error");
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"proxy_scales", {1.0, 0.5, 0.25, 0.125}}, {"sizes_um", {0.5, 1.0, 4.0}}, {"wide_proxy_advanced_and_returned", true}, {"full_returned", true}, {"geometry_recovered", true}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "preview destroy");
                device.release_images();
                continue;
            }
            const auto off = render(37.0);
            change("GrainActive", {1});
            if (scenario == GrainScenario::Portrait) {
                change("GrainModel", {std::string("film_v1")});
                const auto film = render(37.0);
                require(film != off, "portrait Grain v2 did not change delivered pixels");
                change("FilmGrainTexelPitchUm", {4.0});
                const auto maxSize = render(37.0);
                require(maxSize != film && maxSize != off, "portrait maximum Size did not change delivered pixels");
                routes.push_back({{"case_id", test.id}, {"route", test.routeName}, {"width", test.width}, {"height", test.height}, {"film_changes_output", true}, {"max_size_changes_output", true}});
                require(lifecycle.destroy(effect) == kOfxStatOK, "preview destroy");
                device.release_images();
                continue;
            }
            const auto legacy = render(37.0);
            require(legacy != off, "Legacy grain did not change delivered pixels");
            change("GrainDebugView", {1});
            const auto diagnostic = render(37.0);
            require(diagnostic != legacy, "Legacy debug view did not change delivered pixels");
            change("GrainModel", {std::string("film_v1")});
            const auto film = render(37.0);
            require(film != off, "Grain v2 did not change delivered pixels");
            change("FilmGrainChromaFraction", {1.0});
            require(render(37.0) == film, "explicit Colour 1 changed default Grain v2 output");
            for (const auto& [name, values, reset] : std::array{
                     std::tuple{"FilmGrainAmountEv", std::array{-3.0, 1.25, 3.0}, amountDefault},
                     std::tuple{"FilmGrainTexelPitchUm", std::array{0.5, 1.5, 4.0}, sizeDefault},
                     std::tuple{"FilmGrainChromaFraction", std::array{0.0, 0.5, 0.2406350076198578}, colourDefault},
                 }) {
                for (double value : values) {
                    change(name, {value});
                    lastEdit += "=" + std::to_string(value);
                    const auto edited = render(37.0);
                    require(edited != off && edited != film, "Grain v2 slider did not change the delivered image");
                }
                change(name, reset);
                require(render(37.0) == film, "descriptor-default reset did not restore Grain v2 output");
            }
            change("FilmGrainAmountEv", {3.0});
            for (double size : {0.5, 4.0}) {
                change("FilmGrainTexelPitchUm", {size});
                for (double colour : {0.0, 1.0}) {
                    change("FilmGrainChromaFraction", {colour});
                    require(render(37.5) != off, "combined Grain v2 slider extrema produced grain-off output");
                }
            }
            change("FilmGrainAmountEv", amountDefault);
            change("FilmGrainTexelPitchUm", sizeDefault);
            change("FilmGrainChromaFraction", colourDefault);
            require(render(37.0) == film, "paused Grain v2 frame changed");
            const auto later = render(38.0);
            require(later != film, "Grain v2 frame seed did not change");
            require(render(37.0) == film, "out-of-order Grain v2 frame changed");
            const auto fractional = render(37.5);
            require(fractional != film && fractional != later, "fractional Grain v2 frame did not change");
            change("GrainModel", {std::string("current")});
            require(render(37.0) == diagnostic, "saved Legacy debug view changed after Grain v2");
            change("GrainDebugView", {0});
            require(render(37.0) == legacy, "Legacy output changed after Grain v2");
            change("GrainActive", {0});
            require(render(37.0) == off, "grain-off output changed after model edits");
            Json row{{"case_id", test.id}, {"route", test.routeName}, {"width", test.width}, {"height", test.height}, {"film_changes_output", true}, {"paused_repeat", true}, {"out_of_order_repeat", true}, {"fractional_distinct", true}, {"current_changes_output", true}, {"off_restored", true}};
            if (hd) {
                constexpr double time = 37.375;
                change("GrainActive", {1});
                change("GrainModel", {std::string("film_v1")});
                const auto portra = render(time);
                changeStock("kodak_ektar_100");
                const auto ektar = render(time);
                require(ektar != portra && render(time) == ektar, "Ektar did not select distinct, repeatable Grain v2 words");
                require(render(37.0) != ektar, "Ektar integer and fractional time produced the same words");
                changeStock("kodak_gold_200");
                const auto gold = render(time);
                require(gold != portra && gold != ektar && render(time) == gold, "Gold did not select distinct, repeatable Grain v2 words");
                require(render(time + 0.25) != gold, "Gold fractional time did not change Grain v2 output");
                change("GrainActive", {0});
                const auto goldOff = render(time);
                require(goldOff != gold, "Gold Grain v2 did not change delivered pixels");
                change("GrainModel", {std::string("current")});
                change("GrainActive", {1});
                const auto goldLegacy = render(time);
                require(goldLegacy != goldOff && goldLegacy != gold, "Gold Legacy did not select a distinct grain path");
                change("GrainModel", {std::string("film_v1")});
                const auto goldThumbnail = thumbnailReference(time);
                host.set_clip_property(effect, "Output", kOfxImageClipPropThumbnail, {1});
                require(render(time) == goldThumbnail, "Gold flagged thumbnail did not match the manually simplified grade");
                host.set_clip_property(effect, "Output", kOfxImageClipPropThumbnail, {});
                checkVelviaTimelineAndThumbnail(time);
                changeStock("kodak_gold_200");
                require(render(time) == gold, "Gold did not recover its fixed-time words after the Velvia edit");
                // OFX capture derives polarity from the stock even with a saved negative key.
                const auto* positiveRoute = std::string_view(test.route) == "NegativePrintScan"
                                                ? "PositivePrintScan"
                                                : "PositiveDirectScan";
                selectStock("kodak_ektachrome_100", positiveRoute);
                const auto ektachromePositive = render(time);
                change("ScanRoute", {std::string(test.route)});
                require(host.value(effect, "ScanRoute") == std::vector<InstanceValue>{std::string(test.route)} &&
                            render(time) == ektachromePositive,
                        "E100 OFX route did not follow the capture stock polarity");
                changeStock("kodak_gold_200");
                require(render(time) == gold, "Gold did not recover its fixed-time words after model and thumbnail edits");
                // At 40 mm and Size 0.5, the rendered pitch is over the
                // 37.5-texel cutoff while Full cells use half that pitch.
                change("CameraFilmFormatMm", {40.0});
                change("FilmGrainTexelPitchUm", {0.5});
                const auto wideGold = render(time);
                set_grain_geometry(host, effect, {{0, 0, 3840, 2160}, {0, 0, 1920, 1080}, {0.5, 0.5}});
                const auto proxyGold = render(time);
                require(proxyGold != wideGold && proxyGold == render(time), "Gold integrated proxy was not distinct and repeatable");
                set_grain_geometry(host, effect, {{0, 0, 1920, 1080}, {0, 0, 1920, 1080}});
                change("CameraFilmFormatPreset", {2});
                change("FilmGrainTexelPitchUm", sizeDefault);
                require(render(time) == gold, "Gold did not return to the original Full output");

                changeStock("kodak_ektar_100");
                require(render(time) == ektar, "Ektar did not return to its fixed-time words after Gold");
                change("GrainActive", {0});
                const auto ektarOff = render(time);
                require(ektarOff != ektar, "Ektar Grain v2 did not change delivered pixels");
                change("GrainModel", {std::string("current")});
                change("GrainActive", {1});
                const auto ektarLegacy = render(time);
                require(ektarLegacy != ektarOff && ektarLegacy != ektar, "Ektar Legacy did not select a distinct grain path");
                change("GrainModel", {std::string("film_v1")});
                const auto ektarThumbnail = thumbnailReference(time);
                host.set_clip_property(effect, "Output", kOfxImageClipPropThumbnail, {1});
                require(render(time) == ektarThumbnail, "Ektar flagged thumbnail did not match the manually simplified grade");
                host.set_clip_property(effect, "Output", kOfxImageClipPropThumbnail, {});
                require(render(time) == ektar, "Ektar timeline did not recover after the flagged thumbnail");

                change("FilmGrainAmountEv", {-3.0});
                change("FilmGrainTexelPitchUm", {4.0});
                const auto ektarLowGain = render(time);
                require(ektarLowGain != ektarOff && ektarLowGain != ektar, "Ektar minimum Amount and maximum Size were inactive");
                change("FilmGrainAmountEv", amountDefault);
                change("CameraFilmFormatMm", {40.0});
                change("FilmGrainTexelPitchUm", {0.5});
                const auto wideEktar = render(time);
                set_grain_geometry(host, effect, {{0, 0, 3840, 2160}, {0, 0, 1920, 1080}, {0.5, 0.5}});
                change("GrainActive", {0});
                const auto proxyEktarOff = render(time);
                change("GrainActive", {1});
                const auto proxyEktar = render(time);
                require(proxyEktar != wideEktar && proxyEktar != proxyEktarOff && proxyEktar == render(time),
                        "Ektar integrated proxy was not distinct, active and repeatable");
                set_grain_geometry(host, effect, {{0, 0, 1920, 1080}, {0, 0, 1920, 1080}});
                change("CameraFilmFormatPreset", {2});
                change("FilmGrainTexelPitchUm", sizeDefault);
                require(render(time) == ektar, "Ektar did not return to the original Full output");
                const auto c200 = checkNegativeStock(time, "fujifilm_c200");
                const auto pro400h = checkNegativeStock(time, "fujifilm_pro_400h");
                require(c200 != pro400h, "Fujifilm stock edit did not change delivered pixels");
                changeStock("fujifilm_c200");
                require(render(time) == c200, "C200 did not recover its fixed-time words after Pro 400H");
                changeStock("fujifilm_pro_400h");
                require(render(time) == pro400h, "Pro 400H did not recover its fixed-time words after C200");
                changeStock("kodak_ektar_100");
                require(render(time) == ektar, "Ektar did not recover its fixed-time words after the Fujifilm stocks");
                changeStock("kodak_gold_200");
                require(render(time) == gold, "Gold did not recover its fixed-time words after the Fujifilm stocks");
                changeStock("kodak_portra_400");
                require(render(time) == portra, "Portra did not recover its fixed-time words after the Fujifilm stocks");
                row["fujifilm"] = {{"c200_pro_400h_fixed_time_returns", true}, {"legacy_and_grain_off", true}, {"thumbnail_and_fractional_time", true}, {"calibrated_and_integrated_proxy", true}, {"small_format_high_gain_reduced_colour", true}, {"ektar_gold_portra_restored", true}};
                row["ektar"] = {{"legacy_and_grain_off", true}, {"thumbnail_and_timeline", true}, {"minimum_amount_maximum_size", true}, {"integer_and_fractional", true}, {"integrated_proxy", true}, {"portra_ektar_gold_ektar_portra", true}};
                row["gold"] = {{"current_and_film", true}, {"thumbnail_and_off", true}, {"velvia_timeline_thumbnail_and_gold_recovery", true}, {"integrated_proxy", true}, {"portra_gold_portra", true}};
            }
            routes.push_back(std::move(row));
            require(lifecycle.destroy(effect) == kOfxStatOK, "preview destroy");
            device.release_images();
        }
        device.close();
        require(lifecycle.unload() == kOfxStatOK && !host.callback_error(), "preview unload");
        module.close();
        restore.restore();
        require(!expectedCases.empty() && routes.size() == expectedCases.size() && selectionsCompleted.size() == expectedCases.size(),
                "incomplete Grain v2 witness cases");
        for (std::size_t i = 0; i < expectedCases.size(); ++i) {
            const auto& expected = expectedCases[i];
            require(routes.at(i).at("case_id") == expected.id && routes.at(i).at("route") == expected.route,
                    "missing or misordered Grain v2 witness row: " + expected.id);
            require(selectionsCompleted[i] == expected_grain_selections(witness, expected, !captures.empty()).size(),
                    "missing Grain v2 stock/route transition: " + expected.id);
        }
        if (positiveWitness) {
            for (const auto& [route, scenario] : completedPositiveCases) {
                require(std::ranges::find(kRequiredPositiveRoutes, route) != kRequiredPositiveRoutes.end() &&
                            std::ranges::find(kRequiredPositiveScenarios, scenario) != kRequiredPositiveScenarios.end(),
                        "unexpected positive Grain v2 pair: " + std::string(route) + "/" + grain_scenario_name(scenario));
            }
            for (const auto route : kRequiredPositiveRoutes) {
                for (const auto scenario : kRequiredPositiveScenarios) {
                    require(completedPositiveCases.contains({route, scenario}),
                            "missing positive Grain v2 pair: " + std::string(route) + "/" + grain_scenario_name(scenario));
                }
            }
        } else if (witness == GrainV2Witness::Thumbnails) {
            require(thumbnailRows && expectedCases.size() == 1 && !thumbnailRoute.empty(),
                    "incomplete thumbnail recipe witness cases");
            thumbnailRows->push_back(std::move(routes.front()));
            return allPassed ? 0 : 1;
        }
        std::cout << "CTEST_FULL_OUTPUT\n";
        std::cout << Json{{"schema", "film-v1-witness-v1"}, {"routes", routes}, {"context_restored", true}}.dump() << '\n';
        return allPassed && std::cout ? 0 : 1;
    }


} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc > 1 ? argv[1] : "";
        if (argc == 4 && (mode == "--compare-unpushed-dir" || mode == "--compare-linked-dir")) {
            return compare_dir(argv[2], argv[3], mode == "--compare-linked-dir");
        }
        if (argc == 5 && mode == "--colour-controls") {
            return control_tests({argv[2], argv[3], argv[4]}, mode);
        }
        if ((argc == 3 || argc == 4) && (mode == "--film-processing" || mode == "--dir-controls")) {
            return control_tests({.module = argv[2], .artifacts = argc == 4 ? std::filesystem::path(argv[3]) : std::filesystem::temp_directory_path()}, mode);
        }
        if (argc == 7) {
            constexpr std::array profiles{
                std::pair{"--gold-look", "kodak_gold_200"},
                std::pair{"--provia-look", "fujifilm_provia_100f"},
                std::pair{"--ektachrome-look", "kodak_ektachrome_100"},
                std::pair{"--kodachrome-look", "kodak_kodachrome_64"},
                std::pair{"--velvia-look", kVelvia100Key}};
            for (const auto& [option, profile] : profiles) {
                if (mode == option) {
                    return grain_look({.module = argv[2], .source = argv[3], .destination = argv[4], .width = std::stoi(argv[5]), .height = std::stoi(argv[6]), .profile = profile, .positive = mode != "--gold-look"});
                }
            }
        }
        if (argc == 7 && std::string_view(argv[1]) == "--frame-and-print-edits") {
            return frame_and_print_edits({argv[2], argv[3], argv[4], argv[5], argv[6]});
        }
        if (argc == 7 && std::string_view(argv[1]) == "--grain-bank-failure") {
            const std::string_view polarity(argv[6]);
            require(polarity == "negative" || polarity == "positive", "expected a bank capture polarity");
            return grain_bank_failure({.module = argv[2], .artifacts = argv[3], .bankDirectory = argv[4], .profile = argv[5], .positive = polarity == "positive"});
        }
        if (argc == 3 && std::string_view(argv[1]) == "--portra-print-diffusion") {
            return portra_print_diffusion(argv[2]);
        }
        if (argc >= 3 && std::string_view(argv[1]) == "--grain-v2-witness") {
            require(argc == 3, "preview witness arguments");
            return grain_v2_witness(argv[2], GrainV2Witness::Baseline);
        }
        if (argc == 4 && mode == "--thumbnail-witness") {
            // Each route has its own module lifetime and pinned staging pool.
            Json routes = Json::array();
            for (const auto* route : {"negative-direct", "negative-print"}) {
                if (const auto status = grain_v2_witness(argv[2], GrainV2Witness::Thumbnails, argv[3], route, &routes); status != 0) {
                    return status;
                }
            }
            std::cout << "CTEST_FULL_OUTPUT\n";
            std::cout << Json{{"schema", "film-v1-witness-v1"}, {"routes", routes}, {"context_restored", true}}.dump() << '\n';
            return std::cout ? 0 : 1;
        }
        if (argc == 3 && std::string_view(argv[1]) == "--grain-v2-xtra-ultramax-witness") {
            return grain_v2_witness(argv[2], GrainV2Witness::XtraAndUltraMax);
        }
        if (argc == 3 && std::string_view(argv[1]) == "--grain-v2-verita-vision3-witness") {
            return grain_v2_witness(argv[2], GrainV2Witness::VeritaAndVision3);
        }
        if (argc == 3 && std::string_view(argv[1]) == "--grain-v2-provia-witness") {
            return grain_v2_witness(argv[2], GrainV2Witness::Provia);
        }
        if (argc == 3 && mode == "--grain-v2-ektachrome-witness") {
            return grain_v2_witness(argv[2], GrainV2Witness::Ektachrome);
        }
        if (argc == 3 && mode == "--grain-v2-kodachrome-witness") {
            return grain_v2_witness(argv[2], GrainV2Witness::Kodachrome);
        }
        if (argc == 3 && mode == "--grain-v2-velvia-witness") {
            return grain_v2_witness(argv[2], GrainV2Witness::Velvia);
        }
        if (argc == 3 && std::string_view(argv[1]) == "--grain-v2-vision3-50d-200t-witness") {
            return grain_v2_witness(argv[2], GrainV2Witness::Vision3Daylight50AndTungsten200);
        }
        if ((argc == 3 || argc == 4) && std::string_view(argv[1]) == "--grain-v2-portra-160-witness") {
            const auto captures = argc == 4 ? std::filesystem::path(argv[3]) : std::filesystem::path{};
            return grain_v2_witness(argv[2], GrainV2Witness::Portra160, captures);
        }
        if ((argc == 3 || argc == 4) && std::string_view(argv[1]) == "--grain-v2-portra-800-witness") {
            const auto captures = argc == 4 ? std::filesystem::path(argv[3]) : std::filesystem::path{};
            return grain_v2_witness(argv[2], GrainV2Witness::Portra800, captures);
        }
        if (argc == 3 && std::string_view(argv[1]) == "--grain-v2-portra-800-push-witness") {
            return grain_v2_witness(argv[2], GrainV2Witness::Portra800Pushes);
        }
        const bool summary = argc == 6 && std::string_view(argv[5]) == "--summary";
        require(argc == 5 || summary, "usage: JuicerProductionPreparedRenderProbe module Resources ordinary-${preset}.json preset [--summary]");
        const std::filesystem::path modulePath(argv[1]);
        const auto resources = modulePath.parent_path().parent_path() / "Resources";
        require(std::filesystem::is_directory(resources), "module Resources directory unavailable");
        require(std::filesystem::path(argv[2]).lexically_normal() == resources.lexically_normal(), "ordinary smoke requires the staged module Resources");
        const auto expected = expected_pixels(argv[3], argv[4]);
        const CudaDriver driver;
        driver.check(driver.init(0), "initialize CUDA driver");
        CUcontext original = nullptr;
        driver.check(driver.getCurrent(&original), "read original CUDA context");
        ContextRestore restore(driver, original);
        require_cuda(cudaSetDevice(0), "select CUDA device");
        Module module(modulePath);
        using Count = int (*)();
        using Get = OfxPlugin* (*)(int);
        const auto count = module.symbol<Count>("OfxGetNumberOfPlugins");
        const auto get = module.symbol<Get>("OfxGetPlugin");
        require(count() == 1 && get(-1) == nullptr && get(1) == nullptr, "production discovery membership");
        auto* plugin = get(0);
        require(plugin && plugin->pluginApi && std::string_view(plugin->pluginApi) == kOfxImageEffectPluginApi &&
                    plugin->pluginIdentifier && std::string_view(plugin->pluginIdentifier) == "com.juicer.Juicer" &&
                    plugin->apiVersion == 1 && plugin->pluginVersionMajor == 1 && plugin->pluginVersionMinor == 0 &&
                    plugin->setHost && plugin->mainEntry && get(0) == plugin,
                "production descriptor contract");
        InstanceHost host;
        Lifecycle lifecycle(plugin, host);
        const OfxStatus load = lifecycle.load();
        require(load == kOfxStatOK, "production module load failed");
        require(lifecycle.call(kOfxImageEffectActionDescribeInContext, host.descriptor_handle(), host.context_args()) == kOfxStatOK,
                "production context description failed");
        DeviceBuffers device;
        require_cuda(cudaStreamCreateWithFlags(&device.stream, cudaStreamNonBlocking), "create production stream");
        Json rows = Json::array(), destroyStatuses = Json::array();
        int effectsCreated = 0, effectsDestroyed = 0;
        for (std::size_t index = 0; index < kOrdinaryCases.size(); ++index) {
            const auto& test = kOrdinaryCases[index];
            auto* effect = host.create_effect();
            author_parameters(host, effect, test);
            host.set_value(effect, "GlareActive", {0});
            if (index >= 2) {
                host.set_value(effect, "FilmProfileKey", {std::string("fujifilm_provia_100f")});
            }
            const auto create = lifecycle.call(kOfxActionCreateInstance, effect);
            require(create == kOfxStatOK, "production instance creation failed");
            lifecycle.created(effect);
            ++effectsCreated;
            if (index == 0) {
                require(host.value(effect, "GrainModel") == std::vector<InstanceValue>{std::string("current")}, "grain model default");
                require(host.value(effect, "FilmGrainAmountEv") == std::vector<InstanceValue>{0.0} &&
                            host.value(effect, "FilmGrainTexelPitchUm") == std::vector<InstanceValue>{1.0} &&
                            host.value(effect, "FilmGrainChromaFraction") == std::vector<InstanceValue>{1.0},
                        "Grain v2 control defaults");
                host.set_value(effect, "GrainDebugView", {3});
                host.set_value(effect, "GrainModel", {std::string("film_v1")});
                auto* args = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "GrainModel"});
                require(lifecycle.call(kOfxActionInstanceChanged, effect, args) == kOfxStatReplyDefault, "switch to Grain v2");
                host.set_value(effect, "GrainModel", {std::string("current")});
                args = host.change_args({kOfxChangeUserEdited, kOfxTypeParameter, "GrainModel"});
                require(lifecycle.call(kOfxActionInstanceChanged, effect, args) == kOfxStatReplyDefault, "switch to Legacy");
                require(host.value(effect, "GrainDebugView") == std::vector<InstanceValue>{3}, "Legacy debug view retained");
                host.set_value(effect, "GrainDebugView", {0});
            }
            const auto source = initial_source(test);
            const auto bytes = source.size() * sizeof(float);
            require_cuda(cudaMalloc(&device.source, bytes), "allocate source buffer");
            require_cuda(cudaMalloc(&device.destination, bytes), "allocate destination buffer");
            configure(host, effect, test, device);
            const PassImages images{.source = source, .expected = &expected[index]};
            const auto cold = run_pass(driver, lifecycle, host, effect, test, images, device);
            rows.push_back(report_fixture_pass(test, "cold", source, cold, summary));
            const auto warm = run_pass(driver, lifecycle, host, effect, test, images, device);
            require(warm == cold, "warm output differs from cold output");
            rows.push_back(report_fixture_pass(test, "warm", source, warm, summary));
            const auto destroy = lifecycle.destroy(effect);
            destroyStatuses.push_back(destroy);
            require(destroy == kOfxStatOK, "production instance destruction failed");
            ++effectsDestroyed;
            device.release_images();
        }
        device.close();
        const OfxStatus unload = lifecycle.unload();
        require(unload == kOfxStatOK && !host.callback_error(), "production module unload action failed");
        module.close();
        restore.restore();
        require(restore.restored && effectsCreated == effectsDestroyed, "production render lifecycle did not complete");
        require(rows.size() == kCaseIds.size(), "incomplete production prepared-render comparisons");
        for (std::size_t index = 0; index < kCaseIds.size(); ++index) {
            require(rows.at(index).at("case_id").get_ref<const std::string&>() == kCaseIds[index], "unexpected production prepared-render case");
        }
        for (auto& row : rows) {
            row["context_restored"] = restore.restored;
        }
        const Json report{{"rows", std::move(rows)}, {"lifecycle", {{"module_load_status", load}, {"effects_created", effectsCreated}, {"effects_destroyed", effectsDestroyed}, {"destroy_statuses", std::move(destroyStatuses)}, {"module_unload_status", unload}, {"context_restored", restore.restored}}}};
        const auto output = report.dump();
        if (std::fwrite(output.data(), 1, output.size(), stdout) != output.size() || std::fputc('\n', stdout) == EOF || std::fflush(stdout) != 0) {
            return 1;
        }
        return 0;
    } catch (const std::exception& error) {
        (void)std::fputs(error.what(), stderr);
        (void)std::fputc('\n', stderr);
        return 1;
    } catch (...) {
        (void)std::fputs("unknown production OFX render failure\n", stderr);
        return 1;
    }
}
