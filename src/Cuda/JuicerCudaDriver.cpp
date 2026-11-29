#include "Cuda/JuicerCudaDriver.h"

#include <cuda.h>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <dlfcn.h>
#endif

#if defined(JUICER_DRIVER_BOOTSTRAP_TEST)
namespace JuicerTest {
    extern thread_local bool (*allow_driver_lookup)(const char* name);
}
#endif

namespace JuicerCuda {

    namespace {

        using CuStreamGetCtxFn = CUresult(CUDAAPI*)(CUstream, CUcontext*);
        using CuCtxGetCurrentFn = CUresult(CUDAAPI*)(CUcontext*);
        using CuPointerGetAttributeFn = CUresult(CUDAAPI*)(void*, CUpointer_attribute, CUdeviceptr);
        using CuMemGetAddressRangeFn = CUresult(CUDAAPI*)(CUdeviceptr*, std::size_t*, CUdeviceptr);

        struct CudaDriverDispatch {
            CuStreamGetCtxFn cuStreamGetCtx = nullptr;
            CuCtxGetCurrentFn cuCtxGetCurrent = nullptr;
            CuPointerGetAttributeFn cuPointerGetAttribute = nullptr;
            CuMemGetAddressRangeFn cuMemGetAddressRange = nullptr;
            const char* loadError = nullptr;
        };

        CudaDriverDispatch load_cuda_driver_dispatch() {
            CudaDriverDispatch result;
            // Retain the loader reference for process lifetime: deferred cleanup
            // can query the driver after individual instances have been destroyed.
#if defined(_WIN32)
            constexpr auto libraryName = "nvcuda.dll";
            constexpr auto unavailable = "nvcuda.dll not available";
            const auto open = [](const char* name) {
                return LoadLibraryA(name);
            };
            const auto find = [](HMODULE module, const char* name) {
                return GetProcAddress(module, name);
            };
#elif defined(__linux__)
            constexpr auto libraryName = "libcuda.so.1";
            constexpr auto unavailable = "libcuda.so.1 not available";
            const auto open = [](const char* name) {
                return dlopen(name, RTLD_NOW | RTLD_LOCAL);
            };
            const auto find = [](void* module, const char* name) {
                return dlsym(module, name);
            };
#else
            result.loadError = "cuCtxGetCurrent loader unsupported on this platform";
            return result;
#endif
#if defined(_WIN32) || defined(__linux__)
            auto* const module =
#if defined(JUICER_DRIVER_BOOTSTRAP_TEST)
                JuicerTest::allow_driver_lookup && !JuicerTest::allow_driver_lookup(libraryName) ? nullptr :
#endif
                                                                                                 open(libraryName);
            if (!module) {
                result.loadError = unavailable;
                return result;
            }
            const auto symbol = [&](const char* name) {
#if defined(JUICER_DRIVER_BOOTSTRAP_TEST)
                if (JuicerTest::allow_driver_lookup && !JuicerTest::allow_driver_lookup(name)) {
                    return decltype(find(module, name)){};
                }
#endif
                return find(module, name);
            };
            result.cuCtxGetCurrent = reinterpret_cast<CuCtxGetCurrentFn>(symbol("cuCtxGetCurrent"));
            result.cuStreamGetCtx = reinterpret_cast<CuStreamGetCtxFn>(symbol("cuStreamGetCtx"));
            result.cuPointerGetAttribute = reinterpret_cast<CuPointerGetAttributeFn>(symbol("cuPointerGetAttribute"));
            result.cuMemGetAddressRange = reinterpret_cast<CuMemGetAddressRangeFn>(symbol("cuMemGetAddressRange_v2"));
            if (!result.cuCtxGetCurrent) {
                result.loadError = "cuCtxGetCurrent symbol not found";
            }
            return result;
#endif
        }

        const CudaDriverDispatch& cuda_driver_dispatch() {
#if defined(JUICER_DRIVER_BOOTSTRAP_TEST)
            if (JuicerTest::allow_driver_lookup) {
                thread_local CudaDriverDispatch injected;
                injected = load_cuda_driver_dispatch();
                return injected;
            }
#endif
            static const CudaDriverDispatch dispatch = load_cuda_driver_dispatch();
            return dispatch;
        }

    } // namespace

    bool query_current_cuda_context(void*& outContextOpaque, std::string& outError, int* nativeCode) {
        outContextOpaque = nullptr;
        outError.clear();
        if (nativeCode) {
            *nativeCode = 0;
        }

        const CudaDriverDispatch& dispatch = cuda_driver_dispatch();
        if (!dispatch.cuCtxGetCurrent) {
            outError = dispatch.loadError ? dispatch.loadError : "driver dispatch unavailable";
            return false;
        }

        CUcontext currentContext = nullptr;
        const CUresult result = dispatch.cuCtxGetCurrent(&currentContext);
        if (result != CUDA_SUCCESS) {
            if (nativeCode) {
                *nativeCode = static_cast<int>(result);
            }
            outError = std::string("cuCtxGetCurrent failed (code=") + std::to_string(static_cast<int>(result)) + ")";
            return false;
        }
        if (!currentContext) {
            outError = "current CUDA context is null";
            return false;
        }

        outContextOpaque = reinterpret_cast<void*>(currentContext);
        return true;
    }

    bool query_cuda_pointer_context(std::uintptr_t address, void*& outContext, int& nativeCode, std::string& outError) {
        outContext = nullptr;
        nativeCode = 0;
        outError.clear();
        const auto& dispatch = cuda_driver_dispatch();
        if (!dispatch.cuPointerGetAttribute) {
            outError = "cuPointerGetAttribute unavailable";
            return false;
        }
        CUcontext context = nullptr;
        const CUresult result = dispatch.cuPointerGetAttribute(&context, CU_POINTER_ATTRIBUTE_CONTEXT, address);
        if (result != CUDA_SUCCESS) {
            nativeCode = static_cast<int>(result);
            outError = "cuPointerGetAttribute(CONTEXT) failed";
            return false;
        }
        outContext = reinterpret_cast<void*>(context);
        return true;
    }

    bool query_cuda_stream_context(std::uintptr_t stream, void*& outContext, int& nativeCode, std::string& outError) {
        outContext = nullptr;
        nativeCode = 0;
        outError.clear();
        const auto& dispatch = cuda_driver_dispatch();
        if (!dispatch.cuStreamGetCtx) {
            outError = "cuStreamGetCtx unavailable";
            return false;
        }
        CUcontext context = nullptr;
        const CUresult result = dispatch.cuStreamGetCtx(reinterpret_cast<CUstream>(stream), &context);
        if (result != CUDA_SUCCESS) {
            nativeCode = static_cast<int>(result);
            outError = "cuStreamGetCtx failed";
            return false;
        }
        outContext = reinterpret_cast<void*>(context);
        return true;
    }

    bool query_cuda_allocation(std::uintptr_t address, CudaAllocation& allocation, int& nativeCode, std::string& outError) {
        allocation = {};
        nativeCode = 0;
        outError.clear();
        const auto& dispatch = cuda_driver_dispatch();
        if (!dispatch.cuPointerGetAttribute || !dispatch.cuMemGetAddressRange) {
            outError = "CUDA allocation query symbols unavailable";
            return false;
        }
        CUdeviceptr base = 0;
        std::size_t bytes = 0;
        const CUresult result = dispatch.cuMemGetAddressRange(&base, &bytes, address);
        if (result != CUDA_SUCCESS) {
            nativeCode = static_cast<int>(result);
            outError = "cuMemGetAddressRange failed";
            return false;
        }
        allocation = {static_cast<std::uintptr_t>(base), bytes};
        return true;
    }

} // namespace JuicerCuda
