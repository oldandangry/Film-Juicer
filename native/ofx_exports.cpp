#include "juicer_ofx_api.h"
#include "juicer_cuda_api.h"
#include "Logging.h"

#if defined(_WIN32) && JUICER_DIAGNOSTICS_COMPILED
#include <string_view>

namespace {
    void trace_startup(std::string_view text) noexcept {
        fj_cuda_trace_startup({text.data(), text.size()});
    }
} // namespace
#endif

#if defined(_WIN32)
#define FJ_OFX_DISCOVERY OfxExport
#else
#define FJ_OFX_DISCOVERY OfxExport __attribute__((visibility("default")))
#endif

extern "C" {

FJ_OFX_DISCOVERY int OfxGetNumberOfPlugins(void) {
#if defined(_WIN32) && JUICER_DIAGNOSTICS_COMPILED
    trace_startup("OfxGetNumberOfPlugins enter");
#endif
    const int count = fj_ofx_plugin_count();
#if defined(_WIN32) && JUICER_DIAGNOSTICS_COMPILED
    trace_startup(count == 1 ? "OfxGetNumberOfPlugins count=1" : "OfxGetNumberOfPlugins unexpected count");
#endif
    return count;
}

FJ_OFX_DISCOVERY OfxPlugin* OfxGetPlugin(int index) {
#if defined(_WIN32) && JUICER_DIAGNOSTICS_COMPILED
    trace_startup("OfxGetPlugin enter");
#endif
    auto* const plugin = fj_ofx_plugin(index);
#if defined(_WIN32) && JUICER_DIAGNOSTICS_COMPILED
    trace_startup(plugin ? "OfxGetPlugin descriptor" : "OfxGetPlugin null");
#endif
    return plugin;
}
}
