#pragma once

#include "ofxCore.h"

namespace ofx_test {
    void lifecycle_diagnostics(OfxPlugin* plugin);

#if JUICER_DIAGNOSTICS_COMPILED
    void debug_log_publication();
    void debug_log_rotation();
#endif
} // namespace ofx_test
