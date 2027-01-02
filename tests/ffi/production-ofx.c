#include <limits.h>
#include <stddef.h>
#include <string.h>
#include <wchar.h>

#include "ofx_bindings.h"

#if defined(_WIN32)
#include <stdio.h>
#include <windows.h>
#else
#include <dlfcn.h>
#endif

typedef int (*PluginCount)(void);
typedef OfxPlugin* (*PluginAt)(int);
_Static_assert(sizeof(OfxStatus) == 4 && sizeof(OfxTime) == 8, "OFX scalar ABI");
_Static_assert(sizeof(OfxPlugin) == 48 && _Alignof(OfxPlugin) == 8, "OFX descriptor ABI");
_Static_assert(offsetof(OfxPlugin, setHost) == 32 && offsetof(OfxPlugin, mainEntry) == 40, "OFX callback ABI");

#if defined(_WIN32)
int wmain(int argc, wchar_t** argv) {
    if (argc != 2) {
        return 1;
    }
    HMODULE module = LoadLibraryW(argv[1]);
    if (!module) {
        const DWORD error = GetLastError();
        fwprintf(stderr, L"LoadLibraryW failed (%lu) for %ls\n", error, argv[1]);
        return 2;
    }
    PluginCount count;
    PluginAt pluginAt;
    FARPROC countSymbol = GetProcAddress(module, "OfxGetNumberOfPlugins");
    FARPROC pluginSymbol = GetProcAddress(module, "OfxGetPlugin");
#else
int main(int argc, char** argv) {
    if (argc != 2) {
        return 1;
    }
    void* module = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!module) {
        return 2;
    }
    PluginCount count;
    PluginAt pluginAt;
    void* countSymbol = dlsym(module, "OfxGetNumberOfPlugins");
    void* pluginSymbol = dlsym(module, "OfxGetPlugin");
#endif
    _Static_assert(sizeof(count) == sizeof(countSymbol) && sizeof(pluginAt) == sizeof(pluginSymbol), "platform function-pointer ABI");
    memcpy(&count, &countSymbol, sizeof(count));
    memcpy(&pluginAt, &pluginSymbol, sizeof(pluginAt));
    int result = 0;
    if (!count || !pluginAt || count() != 1 || pluginAt(-1) || pluginAt(1) || pluginAt(INT_MIN) || pluginAt(INT_MAX)) {
        result = 3;
    } else {
        const OfxPlugin* plugin = pluginAt(0);
        if (!plugin || plugin != pluginAt(0) || !plugin->setHost || !plugin->mainEntry ||
            strcmp(plugin->pluginApi, kOfxImageEffectPluginApi) != 0 ||
            plugin->apiVersion != kOfxImageEffectPluginApiVersion ||
            strcmp(plugin->pluginIdentifier, "com.juicer.Juicer") != 0 ||
            plugin->pluginVersionMajor != 1 || plugin->pluginVersionMinor != 0) {
            result = 4;
        }
    }
#if defined(_WIN32)
    if (!FreeLibrary(module)) {
        return 5;
    }
#else
    if (dlclose(module) != 0) {
        return 5;
    }
#endif
    return result;
}
