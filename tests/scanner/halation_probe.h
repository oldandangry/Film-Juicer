#pragma once

#include "Cuda/Film/JuicerCudaScatterHalation.h"
#include "ScatterHalation.h"

namespace JuicerTest {
    void observe_first_red_bounce(const JuicerCuda::ScatterHalationPreparedView& view, cudaStream_t stream);
    ScatterHalationGaussianDescriptor wide_filter(double sigma);
    cudaError_t probe_wide_state(double* states, const ScatterHalationGaussianDescriptor& filter);
    cudaError_t probe_halation_blur(const JuicerCuda::ScatterHalationPreparedView& view, const ScatterHalationGaussianDescriptor& filter);
} // namespace JuicerTest
