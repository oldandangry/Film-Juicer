#include "RenderValues.h"

#include <algorithm>

#include "Hash.h"

#if defined(JUICER_TEST_SEAMS)
#include "dir_layout_observation.h"
#endif

namespace {

    template <typename T>
    void hash_value(std::uint64_t& hash, const T& value) {
        Hash::hash_bytes_update(hash, &value, sizeof(value));
    }
    void hash_dir_plane_roles(std::uint64_t& hash, const Spektrafilm::DirScratchPlaneRoles& roles) {
        hash_value(hash, roles.rawCorrectionPlanes);
        hash_value(hash, roles.filteredCorrectionPlanes);
        hash_value(hash, roles.filterTempPlanes);
        hash_value(hash, roles.cachedLogRawPlanes);
    }

} // namespace

namespace Spektrafilm {
    void finish_spatial_dir_descriptor(std::uint64_t planHash, SpatialDirDescriptor& out) {
        const bool wide = std::any_of(out.slots.begin(), out.slots.end(), [](const DirSlot& slot) {
            return slot.part.participating && slot.part.filter == JuicerCuda::DirFilter::Wide;
        });
        out.scratchTier = wide ? DirScratchTier::Tier1IChannels : DirScratchTier::Tier1F;
        out.planeRoles = {3, 3, wide ? 3 : 1, 0};
        out.targetScratchTier = wide ? DirScratchTier::Tier2 : out.scratchTier;
        out.targetPlaneRoles = out.planeRoles;
        out.targetPlaneRoles.cachedLogRawPlanes = wide ? 3 : 0;

        std::uint64_t hash = planHash;
        hash_value(hash, out.scratchTier);
        hash_value(hash, out.targetScratchTier);
        hash_dir_plane_roles(hash, out.planeRoles);
        hash_dir_plane_roles(hash, out.targetPlaneRoles);
#if defined(JUICER_TEST_SEAMS)
        hash = JuicerTest::dir_spread_finish(hash);
#endif
        // Only active descriptors reach this finish. Reserve both inactive words.
        out.hash = hash < 2 ? hash + 2 : hash;
    }
} // namespace Spektrafilm
