#include "Cuda/Resources/ResourceInternals.h"

#include "Cuda/JuicerCudaResourceOperations.h"
#include "Cuda/JuicerCudaHostViews.h"
#include "Cuda/JuicerCudaDriver.h"
#include "Cuda/JuicerCudaPayloads.h"
#include "Cuda/ResourceManager/JuicerCudaResourceCore.h"
#include "Cuda/ResourceManager/JuicerCudaResourceManager.h"

#include "SpectralData.h"
#include "GamutCompression.h"
#include "Scanner.h"
#include "JuicerDirBoundary.h"
#include "juicer_host_preparation.h"

#include "Logging.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <new>
#include <numeric>
#include <atomic>
#include <span>
#include <sstream>
#include <exception>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace JuicerCuda {

    void clear_gaussian_cache(Resources& resources) noexcept {
        resources.scannerLensBlurKernel = {};
        resources.scannerUnsharpKernel = {};
        resources.scannerGlareKernel = {};
        resources.grainBlurKernel = {};
        resources.grainBlurKernelMid = {};
        resources.grainBlurKernelCoarse = {};
        for (auto& kernels : resources.grainDyeKernel) {
            for (auto& kernel : kernels) {
                kernel = {};
            }
        }
        resources.spatialDirKernels = {};
        resources.gaussianKernelCache.clear();
        resources.gaussianAllocations.clear();
    }

    static void drop_gaussian_slot_locked(
        Resources& resources, Resources::DeviceGaussianKernel& slot) {
        if (!slot.weights) {
            return;
        }
        auto& allocation = *resources.gaussianAllocations.at(slot.weights);
        if (--allocation.slots == 0) {
            resources.gaussianKernelCache.erase(allocation.key);
        }
        slot = {};
    }

    static bool bind_gaussian_locked(
        Resources& resources,
        GaussianBinding binding,
        Resources::GaussianAllocation& allocation,
        int radius,
        float sigma,
        Failure& outError) {
        auto& uses = binding.frameUses;
        const Resources::GaussianFrameUses::iterator use = std::ranges::find_if(uses, [&](const auto& lease) {
            return !lease || lease.get() == &allocation;
        });
        if (use == uses.end()) {
            set_failure(outError, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "Gaussian frame lease capacity exceeded");
            return false;
        }
        if (!*use) {
            *use = resources.gaussianAllocations.at(allocation.weights);
        }
        if (binding.slot.weights != allocation.weights) {
            drop_gaussian_slot_locked(resources, binding.slot);
            ++allocation.slots;
            binding.slot = {allocation.weights, radius, sigma};
        }
        binding.view = binding.slot;
        return true;
    }

    bool reap_gaussian_allocations(Resources& resources, std::size_t& reclaimedBytes, Failure& outError) {
        reclaimedBytes = 0;
        outError = {};
        for (;;) {
            decltype(Resources::gaussianAllocations)::node_type retired;
            {
                const std::lock_guard lock(resources.m);
                if (!validate_resource_owner_locked(resources, outError)) {
                    return false;
                }
                Failure eventFailure{{FJ_STATUS_SUCCESS, FJ_API_NONE, 0}, {}};
                reap_frame_use_events_locked(resources, eventFailure);
                if (eventFailure.status.category != FJ_STATUS_SUCCESS) {
                    outError = std::move(eventFailure);
                    return false;
                }
                const auto ready = std::ranges::find_if(resources.gaussianAllocations, [](const auto& entry) {
                    return entry.second->slots == 0 && entry.second.use_count() == 1;
                });
                if (ready == resources.gaussianAllocations.end()) {
                    return true;
                }
                retired = resources.gaussianAllocations.extract(ready);
            }
            if (!free_owned_device(resources, retired.key(), outError)) {
                const std::lock_guard lock(resources.m);
                resources.gaussianAllocations.insert(std::move(retired));
                return false;
            }
            reclaimedBytes += retired.mapped()->bytes;
        }
    }

    static bool ensure_cached_gaussian_kernel(
        Resources& resources,
        GaussianBinding binding,
        int radius,
        float sigma,
        const char* label,
        Failure& outError,
        const FjHostPreparation* hostPreparation) {
        outError = {};
        const auto key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(radius)) << 32u) |
                         std::bit_cast<std::uint32_t>(sigma);
        {
            const std::lock_guard lock(resources.m);
            if (!validate_resource_owner_locked(resources, outError)) {
                return false;
            }
            const auto cached = resources.gaussianKernelCache.find(key);
            if (cached != resources.gaussianKernelCache.end()) {
                return bind_gaussian_locked(resources, binding, *cached->second, radius, sigma, outError);
            }
        }

        FjGaussianKernelView view{};
        const FjHostPreparation emptyPreparation{};
        const auto& preparation = hostPreparation ? *hostPreparation : emptyPreparation;
        if (!prepare_gaussian_kernel(preparation, {radius, sigma}, view, outError)) {
            return false;
        }
        const std::span<const float> weights{view.weights.data, view.weights.count};
        const std::size_t bytes = weights.size_bytes();
        void* candidate = nullptr;
        if (!allocate_owned_device(resources, &candidate, bytes, label, outError)) {
            return false;
        }
        const auto copyStatus = ResourceOperations::copy_gaussian_weights(candidate, weights.data(), bytes);
        const auto completionStatus = copyStatus == cudaSuccess
                                          ? ResourceOperations::synchronize_stream(nullptr)
                                          : copyStatus;
        if (completionStatus != cudaSuccess) {
            // The ledger record stays with the epoch until stream zero is
            // drained or its context is proven lost.
            {
                const std::lock_guard lock(resources.m);
                resources.gaussianUploadUnfenced = true;
            }
            set_failure(outError, runtime_failure_status(completionStatus), copyStatus == cudaSuccess ? "Gaussian stream-zero upload completion failed" : "Gaussian pageable upload failed");
            return false;
        }

#if JUICER_DIAGNOSTICS_COMPILED
        const auto* const slot = &binding.slot;
        const bool correlation = slot == &resources.grainBlurKernel || slot == &resources.grainBlurKernelMid ||
                                 slot == &resources.grainBlurKernelCoarse;
        const bool dyeCloud = std::ranges::any_of(resources.grainDyeKernel, [slot](const auto& layer) {
            return std::ranges::any_of(layer, [slot](const auto& kernel) {
                return slot == &kernel;
            });
        });
        if (correlation || dyeCloud) {
            JuicerLogging::trace_best_effort(3, "GRAINLIFE", [&] {
                return std::string("event=legacy_gaussian_upload family=") + (correlation ? "correlation" : "dye-cloud") +
                       " key=" + std::to_string(key) + " bytes=" + std::to_string(bytes);
            });
        }
#endif
        auto* candidateWeights = static_cast<float*>(candidate);
        bool keepCandidate = false;
        bool success = false;
        {
            const std::lock_guard lock(resources.m);
            if (validate_resource_owner_locked(resources, outError)) {
                const auto winner = resources.gaussianKernelCache.find(key);
                if (winner != resources.gaussianKernelCache.end()) {
                    success = bind_gaussian_locked(resources, binding, *winner->second, radius, sigma, outError);
                } else {
                    try {
                        auto allocation = std::make_shared<Resources::GaussianAllocation>(
                            Resources::GaussianAllocation{key, candidateWeights, bytes});
                        resources.gaussianAllocations.emplace(candidateWeights, allocation);
                        resources.gaussianKernelCache.emplace(key, allocation.get());
                        success = bind_gaussian_locked(resources, binding, *allocation, radius, sigma, outError);
                        keepCandidate = success;
                    } catch (const std::bad_alloc&) {
                        set_failure(outError, {FJ_STATUS_ALLOCATION_FAILURE, FJ_API_NONE, 0}, "Gaussian cache bookkeeping allocation failed");
                    }
                    if (!keepCandidate) {
                        resources.gaussianKernelCache.erase(key);
                        resources.gaussianAllocations.erase(candidateWeights);
                    }
                }
            }
        }
        if (!keepCandidate) {
            Failure cleanup;
            if (!free_owned_device(resources, candidate, cleanup)) {
                if (success) {
                    outError = std::move(cleanup);
                } else {
                    retain_first_failure(outError, std::move(cleanup));
                }
                return false;
            }
        }
        return success;
    }

    bool ensure_spatial_dir_kernel(
        Resources& resources,
        GaussianBinding binding,
        int radius,
        float sigma,
        Failure& outError,
        const FjHostPreparation* hostPreparation) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        constexpr int kMaxRadius = 2048;
        if (!std::isfinite(sigma) || sigma <= 0.0f || radius <= 0 || radius > kMaxRadius) {
            outError.diagnostic = "spatial DIR kernel radius exceeds prepared-frame limit";
            return false;
        }
        return ensure_cached_gaussian_kernel(
            resources,
            binding,
            radius,
            sigma,
            "spatial DIR kernel",
            outError,
            hostPreparation);
    }

    bool ensure_spatial_dir_boundary(
        Resources& resources,
        Resources::DeviceSpatialDirBoundary& boundary,
        const Spektrafilm::DirGaussianComponentPlan& component,
        int width,
        int height,
        void* cudaStreamOpaque,
        Failure& outError,
        const FjHostPreparation* hostPreparation) {
        outError = {};
        if (component.referenceOperator !=
                Spektrafilm::DirReferenceOperator::SpektrafilmLargeYvvReflect ||
            !(component.weight > 0.0f) || component.boundaryIdentity == 0 || width <= 0 || height <= 0) {
            outError.diagnostic = "spatial DIR reflected-boundary request is invalid";
            return false;
        }
        const auto input = JuicerDirBoundary::project_input(component, {width, height});
        const auto derivation = JuicerDirBoundary::derivation(input);
        {
            const std::lock_guard<std::mutex> lock(resources.m);
            if (!validate_resource_owner_locked(resources, outError) ||
                !reap_retire_queue_checked_locked(resources, outError)) {
                return false;
            }
            if (boundary.complete && boundary.weights && boundary.derivation == derivation) {
                return true;
            }
        }

        FjDirBoundaryView view{};
        if (!JuicerDirBoundary::prepare(hostPreparation, input, view, outError)) {
            return false;
        }
        // prepare admitted both lengths, their combined count and the entire
        // double span. Keep one allocation and one publication for both axes.
        const std::size_t bytes = view.count * sizeof(double);
        void* candidateRaw = nullptr;
        if (!alloc_and_upload_bytes(
                resources,
                candidateRaw,
                view.weights,
                bytes,
                cudaStreamOpaque,
                {"alloc_and_upload_bytes", "spatial DIR reflected boundary"},
                outError)) {
            return false;
        }

        bool keepCandidate = false;
        bool success = false;
        {
            const std::lock_guard<std::mutex> lock(resources.m);
            if (validate_resource_owner_locked(resources, outError) &&
                reap_retire_queue_checked_locked(resources, outError)) {
                if (boundary.complete && boundary.weights && boundary.derivation == derivation) {
                    keepCandidate = false;
                    success = true;
                } else {
                    boundary.complete = false;
                    if (!boundary.weights ||
                        retire_ptr_locked(
                            resources,
                            boundary.weights,
                            boundary.bytes,
                            Resources::RetireKind::DeviceFree,
                            cudaStreamOpaque,
                            "spatial DIR reflected boundary",
                            outError)) {
                        boundary.weights = static_cast<double*>(candidateRaw);
                        boundary.bytes = bytes;
                        boundary.horizontalLength = view.horizontal_length;
                        boundary.verticalLength = view.vertical_length;
                        boundary.horizontalTerminalSize = view.horizontal_terminal_size;
                        boundary.verticalTerminalSize = view.vertical_terminal_size;
                        std::copy_n(view.horizontal_terminal, boundary.horizontalTerminalMatrix.size(), boundary.horizontalTerminalMatrix.begin());
                        std::copy_n(view.vertical_terminal, boundary.verticalTerminalMatrix.size(), boundary.verticalTerminalMatrix.begin());
                        boundary.derivation = derivation;
                        boundary.complete = true;
                        keepCandidate = true;
                        success = true;
                    }
                }
            }
        }
        if (!keepCandidate) {
            if (success) {
                outError = {{FJ_STATUS_SUCCESS, FJ_API_NONE, 0}, {}};
            }
            discard_upload(resources, candidateRaw, cudaStreamOpaque, outError);
            return success && outError.status.category == FJ_STATUS_SUCCESS;
        }
        return success;
    }

    bool clear_spatial_dir_boundary_binding(
        Resources& resources,
        Resources::DeviceSpatialDirBoundary& boundary,
        void* cudaStreamOpaque,
        Failure& outError) {
        outError = {};
        const std::lock_guard<std::mutex> lock(resources.m);
        if (!validate_resource_owner_locked(resources, outError) ||
            !reap_retire_queue_checked_locked(resources, outError)) {
            return false;
        }
        boundary.complete = false;
        if (boundary.weights &&
            !retire_ptr_locked(
                resources,
                boundary.weights,
                boundary.bytes,
                Resources::RetireKind::DeviceFree,
                cudaStreamOpaque,
                "spatial DIR reflected boundary clear",
                outError)) {
            return false;
        }
        boundary = Resources::DeviceSpatialDirBoundary{};
        return true;
    }

    bool clear_gaussian_kernel_binding(
        Resources& resources,
        Resources::DeviceGaussianKernel& kernel,
        Failure& outError) {
        outError = {};
        const std::lock_guard<std::mutex> lock(resources.m);
        if (!kernel.weights) {
            return true;
        }
        if (!validate_resource_owner_locked(resources, outError)) {
            return false;
        }
        drop_gaussian_slot_locked(resources, kernel);
        return true;
    }

    bool ensure_gaussian_kernel(
        Resources& resources,
        GaussianBinding binding,
        float sigma,
        int radius,
        Failure& outError,
        const FjHostPreparation* hostPreparation) {
        outError.status = {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0};
        constexpr int kMaxRadius = 75;
        if (!std::isfinite(sigma) || sigma <= 0.0f || radius <= 0 ||
            radius > kMaxRadius) {
            outError.diagnostic = "gaussian descriptor is invalid";
            return false;
        }
        return ensure_cached_gaussian_kernel(
            resources,
            binding,
            radius,
            sigma,
            "gaussian kernel",
            outError,
            hostPreparation);
    }

} // namespace JuicerCuda
