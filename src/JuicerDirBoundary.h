#pragma once

#include <array>
#include <cstdint>

#include "juicer_cuda_api.h"

namespace JuicerCuda {
    struct Failure;
}
namespace Spektrafilm {
    struct DirGaussianComponentPlan;
}

namespace JuicerDirBoundary {
    // Same fields and bits as the Rust boundary key, plus the key supplied by
    // the caller. Sigma, weight and the FIR radius do not enter the YVV solve.
    struct Derivation {
        std::array<std::uint64_t, 9> coefficients{};
        std::uint64_t truncationAccuracy = 0;
        std::uint64_t certificationTolerance = 0;
        std::uint64_t identity = 0;
        std::array<int, 2> extent{};
        std::uint32_t version = 0;

        bool operator==(const Derivation&) const = default;
    };

    FjDirBoundaryInput project_input(const Spektrafilm::DirGaussianComponentPlan&, std::array<int, 2> dimensions);
    Derivation derivation(const FjDirBoundaryInput&);
    bool prepare(const FjHostPreparation*, const FjDirBoundaryInput&, FjDirBoundaryView&, JuicerCuda::Failure&);
} // namespace JuicerDirBoundary
