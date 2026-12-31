#include "Cuda/Diffusion/CufftBinding.h"
#include "Cuda/JuicerCudaResourceOperations.h"
#include "Cuda/Film/DirValues.h"

namespace JuicerCuda::ResourceOperations {
    int dir_band_samples() noexcept {
        return kDirBandSamples;
    }

    int halation_band_samples() noexcept {
        return 65536;
    }

    unsigned image_block_rows() noexcept {
        return 65535;
    }

    cudaError_t meter_launch_status(MeterLaunch) {
        return cudaGetLastError();
    }

    cudaError_t allocate_upload(void** destination, std::size_t bytes) {
        return cudaMallocHost(destination, bytes);
    }

    cudaError_t create_upload_event(cudaEvent_t* event) {
        return cudaEventCreateWithFlags(event, cudaEventDisableTiming);
    }

    cudaError_t copy_upload(void* destination, const void* source, std::size_t bytes, cudaStream_t stream) {
        return cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice, stream);
    }

    cudaError_t copy_gaussian_weights(void* destination, const void* source, std::size_t bytes) {
        return cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice);
    }

    cudaError_t copy_grain_v2_bank(void* destination, const void* source, std::size_t bytes) {
        return cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice);
    }

    cudaError_t allocate_scan_error_host(int** destination) {
        return cudaMallocHost(reinterpret_cast<void**>(destination), sizeof(int));
    }

    cudaError_t read_scan_error(int* host, const int* device, cudaStream_t stream) {
        return cudaMemcpyAsync(host, device, sizeof(*host), cudaMemcpyDeviceToHost, stream);
    }

    cudaError_t query_event(cudaEvent_t event) noexcept {
        return cudaEventQuery(event);
    }

    cudaError_t wait_for_upload(cudaEvent_t event) noexcept {
        return cudaEventSynchronize(event);
    }

    cudaError_t record_event(cudaEvent_t event, cudaStream_t stream) {
        return cudaEventRecord(event, stream);
    }

    cudaError_t synchronize_stream(cudaStream_t stream) {
        return cudaStreamSynchronize(stream);
    }

    cudaError_t synchronize_context() noexcept {
        return cudaDeviceSynchronize();
    }

    cudaError_t free_device(void* pointer) {
        return cudaFree(pointer);
    }

    cudaError_t free_host(void* pointer) noexcept {
        return cudaFreeHost(pointer);
    }

    cudaError_t destroy_event(cudaEvent_t event) noexcept {
        return cudaEventDestroy(event);
    }

    cufftResult destroy_plan(cufftHandle plan) noexcept {
        return JuicerCuda::cufft_api().destroy(plan);
    }

    cufftResult execute_spectrum_r2c(cufftHandle plan, cufftReal* input, cufftComplex* output) noexcept {
        return JuicerCuda::cufft_api().execR2c(plan, input, output);
    }
} // namespace JuicerCuda::ResourceOperations
