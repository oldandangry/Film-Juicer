#pragma once

#include "Cuda/ImageLaunch.cuh"

#include "Cuda/JuicerCudaPayloads.h"

#include <cstdint>

__host__ __device__ __forceinline__ bool uses_next_grain_frame(float timeAlpha) {
    return timeAlpha > 1e-6f && timeAlpha < 0.999999f;
}

__global__ void grain_prepare_frame_uniforms_kernel(JuicerCuda::GrainPayload grain);

struct GrainTripletScalePair {
    float* fineOutput = nullptr;
    float* coarseOutput = nullptr;
    std::uint64_t coarseSeed = 0;
    float coarseParticles[3]{};
    float coarseOpticalDensities[3]{};
};

template <int Channel>
cudaError_t launch_grain_triplet_scale_pair(
    JuicerCuda::ImageLaunch launch, const JuicerCuda::GrainPayload& fine, int width, int height, const float* inDensity, const GrainTripletScalePair& pair);

__global__ void grain_apply_simple_kernel(
    JuicerCuda::GrainPayload grain, int width, int height, const float* inDensity, float* outGrain, int channelIndex, JuicerCuda::FirstRow firstRow);

__global__ void __maxnreg__(79) grain_layer_kernel(
    JuicerCuda::GrainPayload grain, int width, int height, const float* inDensity, float* outGrain, int channelIndex, int sublayerIndex, JuicerCuda::FirstRow firstRow);

__global__ void __maxnreg__(79) grain_layer_triplet_kernel(
    JuicerCuda::GrainPayload grain, int width, int height, const float* inDensity, float* outGrain, int channelIndex, JuicerCuda::FirstRow firstRow);

__global__ void __maxnreg__(79) grain_layer_current_frame_kernel(
    JuicerCuda::GrainPayload grain,
    int width,
    int height,
    const float* inDensity,
    float* outGrain,
    int channelIndex,
    int sublayerIndex,
    JuicerCuda::FirstRow firstRow);

__global__ void __maxnreg__(79) grain_layer_triplet_current_frame_kernel(
    JuicerCuda::GrainPayload grain,
    int width,
    int height,
    const float* inDensity,
    float* outGrain,
    int channelIndex,
    JuicerCuda::FirstRow firstRow);
