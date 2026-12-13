#pragma once

#include "Cuda/JuicerCudaPayloads.h"

// The delta fusion test launches these kernels directly. The other grain kernels are private.
__global__ void grain_prepare_frame_uniforms_kernel(JuicerCuda::GrainPayload grain);

__global__ void grain_apply_simple_kernel(
    JuicerCuda::GrainPayload grain, int width, int height, const float* inDensity, float* outGrain, int channelIndex);

__global__ void __maxnreg__(79) grain_layer_kernel(
    JuicerCuda::GrainPayload grain, int width, int height, const float* inDensity, float* outGrain, int channelIndex, int sublayerIndex);

__global__ void __maxnreg__(79) grain_layer_triplet_kernel(
    JuicerCuda::GrainPayload grain, int width, int height, const float* inDensity, float* outGrain, int channelIndex);
