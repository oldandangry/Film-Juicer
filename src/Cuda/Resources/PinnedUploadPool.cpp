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
#if defined(JUICER_TEST_SEAMS)
#include "observed_operations.h"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <atomic>
#include <optional>
#include <span>
#include <sstream>
#include <exception>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace JuicerCuda {

    namespace {
        struct PinnedUploadContextKeyHash {
            std::size_t operator()(const PinnedUploadContextKey& key) const noexcept {
                const std::size_t hDevice = std::hash<int>{}(key.deviceId);
                const std::size_t hContext = std::hash<std::uintptr_t>{}(
                    reinterpret_cast<std::uintptr_t>(key.contextOpaque));
                const auto context = hDevice ^ (hContext + 0x9e3779b9u + (hDevice << 6u) + (hDevice >> 2u));
                return context ^ std::hash<std::uint64_t>{}(key.epoch);
            }
        };

        constexpr std::size_t kPinnedUploadStagingMaxBytes =
            128ull * 1024ull * 1024ull;
        constexpr std::size_t kStbnStagingBytes = 64ull * 1024ull * 1024ull;

        enum class PinnedUploadState : std::uint8_t {
            Available = 0,
            Reserved,
            InFlight,
            Quarantined,
            Unpublished
        };

        struct PinnedUploadRange {
            std::size_t offset = 0;
            std::size_t bytes = 0;
        };

        struct PinnedUploadSlot {
            PinnedUploadRange range;
            RetiredEvent completion;
            PinnedUploadState state = PinnedUploadState::Unpublished;
        };

        struct PinnedUploadBlock {
            std::uint64_t id = 0;
            PinnedBuffer buffer;
            std::size_t capacity = 0;
            std::uint64_t lastTouchedMs = 0;
            // Ordinary uploads use one range spanning the allocation. Cache
            // additional events only up to the peak number of concurrent copies.
            std::vector<PinnedUploadSlot> slots{1};

            [[nodiscard]] bool available() const noexcept {
                return std::ranges::all_of(slots, [](const auto& slot) {
                    return slot.state == PinnedUploadState::Available;
                });
            }
        };

        struct PinnedUploadPool {
            std::vector<PinnedUploadBlock> blocks;
            std::uint64_t nextBlockId = 1;
            std::size_t totalBytes = 0;
        };

        struct PinnedUploadStagingPolicyState {
            // Serializes reserve/trim/allocation operations. The state mutex below is
            // never held across CUDA calls.
            std::mutex reservationMutex;
            std::mutex mutex;
            std::unordered_map<PinnedUploadContextKey, PinnedUploadPool, PinnedUploadContextKeyHash> pools;
            std::size_t totalBytesAllContexts = 0;
        };
    } // namespace

    static PinnedUploadStagingPolicyState& pinned_upload_staging_policy_state() {
        static PinnedUploadStagingPolicyState state;
        return state;
    }


    static std::uint64_t pinned_upload_now_ms() noexcept {
        using Clock = std::chrono::steady_clock;
        const auto now = Clock::now().time_since_epoch();
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
    }

    static void publish_pinned_upload_staging_bytes(std::size_t bytes) {
        ResourceManager::global_state().pinnedStagingBytes.store(
            static_cast<std::uint64_t>(bytes), std::memory_order_relaxed);
    }

    static std::size_t published_pinned_upload_staging_bytes() noexcept {
        return static_cast<std::size_t>(
            ResourceManager::global_state().pinnedStagingBytes.load(
                std::memory_order_relaxed));
    }

    static void trace_pinned_staging_event(
        const char* stage,
        const char* eventName,
        const char* reason,
        const PinnedUploadContextKey& key,
        std::size_t bytes,
        std::size_t totalBytes) noexcept {
        if (!JTRACE_ENABLED(2)) {
            return;
        }
        try {
            std::ostringstream oss;
            oss << "stage=" << (stage ? stage : "unknown")
                << " event=" << (eventName ? eventName : "unknown")
                << " reason=" << (reason ? reason : "none")
                << " device_id=" << key.deviceId
                << " context=" << reinterpret_cast<std::uintptr_t>(key.contextOpaque)
                << " bytes=" << bytes
                << " cap_bytes=" << kPinnedUploadStagingMaxBytes
                << " total_bytes=" << totalBytes;
            JTRACE("MSPIN", oss.str());
        } catch (...) {
            JuicerLogging::discard_current_exception();
        }
    }

    static PinnedUploadBlock* find_pinned_upload_block_locked(
        PinnedUploadStagingPolicyState& policyState,
        const PinnedUploadContextKey& key,
        std::uint64_t blockId) {
        const auto poolIt = policyState.pools.find(key);
        if (poolIt == policyState.pools.end()) {
            return nullptr;
        }
        for (PinnedUploadBlock& block : poolIt->second.blocks) {
            if (block.id == blockId) {
                return &block;
            }
        }
        return nullptr;
    }

    namespace {
        struct PinnedUploadCompletionProbe {
            PinnedUploadContextKey key{};
            std::uint64_t blockId = 0;
            std::size_t slotIndex = 0;
            cudaEvent_t event = nullptr;
        };
    } // namespace

    static void refresh_pinned_block_completions(
        PinnedUploadStagingPolicyState& policyState,
        const PinnedUploadContextKey& requestingOwner,
        bool allContexts,
        std::optional<cudaEvent_t>& failedQuery,
        Failure& failure) {
        std::vector<PinnedUploadCompletionProbe> probes;
        {
            const std::lock_guard<std::mutex> lock(policyState.mutex);
            for (auto& poolEntry : policyState.pools) {
                if (!allContexts && !(poolEntry.first == requestingOwner)) {
                    continue;
                }
                probes.reserve(probes.size() + poolEntry.second.blocks.size());
                for (PinnedUploadBlock& block : poolEntry.second.blocks) {
                    for (std::size_t i = 0; i < block.slots.size(); ++i) {
                        const auto& slot = block.slots[i];
                        if (slot.state == PinnedUploadState::InFlight) {
                            probes.push_back({poolEntry.first, block.id, i, slot.completion.get()});
                        }
                    }
                }
            }
        }

        for (const PinnedUploadCompletionProbe& probe : probes) {
            const cudaError_t queryErr = probe.event ? ResourceOperations::query_event(probe.event) : cudaErrorInvalidResourceHandle;
            PinnedUploadState nextState = PinnedUploadState::Quarantined;
            if (queryErr == cudaSuccess) {
                nextState = PinnedUploadState::Available;
            } else if (queryErr == cudaErrorNotReady) {
                continue;
            }

            std::size_t blockBytes = 0;
            {
                const std::lock_guard<std::mutex> lock(policyState.mutex);
                PinnedUploadBlock* block =
                    find_pinned_upload_block_locked(
                        policyState,
                        probe.key,
                        probe.blockId);
                if (!block || probe.slotIndex >= block->slots.size()) {
                    continue;
                }
                auto& slot = block->slots[probe.slotIndex];
                if (slot.state != PinnedUploadState::InFlight || slot.completion.get() != probe.event) {
                    continue;
                }
                slot.state = nextState;
                blockBytes = block->capacity;
                if (nextState == PinnedUploadState::Available) {
                    block->lastTouchedMs = pinned_upload_now_ms();
                }
            }

            if (nextState == PinnedUploadState::Quarantined) {
                if (probe.key == requestingOwner) {
                    if (!failedQuery) {
                        failedQuery = probe.event;
                    }
                    Failure queryFailure;
                    set_failure(queryFailure, runtime_failure_status(queryErr), "pinned staging completion query failed");
                    retain_first_failure(failure, std::move(queryFailure));
                }
                const char* reason = cudaGetErrorString(queryErr);
                trace_pinned_staging_event(
                    "completion_query",
                    "quarantine",
                    reason ? reason : "event_query_failed",
                    probe.key,
                    blockBytes,
                    published_pinned_upload_staging_bytes());
            }
        }
    }

    static int pick_reusable_pinned_block_locked(
        PinnedUploadPool& pool,
        std::size_t requiredBytes) {
        int bestIndex = -1;
        std::size_t bestCapacity = std::numeric_limits<std::size_t>::max();
        for (std::size_t i = 0; i < pool.blocks.size(); ++i) {
            const PinnedUploadBlock& block = pool.blocks[i];
            if (!block.available() || !block.buffer || !block.slots.front().completion || block.capacity < requiredBytes) {
                continue;
            }
            // Do not let a smaller in-flight copy occupy the capacity of an STBN upload.
            if (block.capacity == kStbnStagingBytes && requiredBytes < kStbnStagingBytes) {
                continue;
            }
            if (block.capacity < bestCapacity) {
                bestCapacity = block.capacity;
                bestIndex = static_cast<int>(i);
            }
        }
        return bestIndex;
    }

    static bool pinned_upload_pool_is_empty_locked(const PinnedUploadPool& pool) {
        return pool.blocks.empty() && pool.totalBytes == 0;
    }

    namespace {
        struct DetachedPinnedUploadBlock {
            PinnedUploadContextKey key{};
            PinnedUploadBlock block{};
        };
    } // namespace

    static std::vector<DetachedPinnedUploadBlock> collect_pressure_trim_blocks_locked(
        PinnedUploadStagingPolicyState& policyState,
        std::size_t requiredBytes) {
        struct Candidate {
            PinnedUploadContextKey key;
            std::uint64_t blockId;
            std::uint64_t lastTouchedMs;
        };
        std::vector<Candidate> candidates;
        for (const auto& [key, pool] : policyState.pools) {
            for (const auto& block : pool.blocks) {
                if (block.available() && block.buffer) {
                    candidates.push_back({key, block.id, block.lastTouchedMs});
                }
            }
        }
        std::ranges::sort(candidates, {}, &Candidate::lastTouchedMs);
        std::vector<DetachedPinnedUploadBlock> detached;
        detached.reserve(candidates.size());
        std::size_t trimmedBytes = 0;
        for (const auto& candidate : candidates) {
            if (trimmedBytes >= requiredBytes) {
                break;
            }
            auto& pool = policyState.pools.at(candidate.key);
            const auto block = std::ranges::find(pool.blocks, candidate.blockId, &PinnedUploadBlock::id);
            trimmedBytes += block->capacity;
            pool.totalBytes -= block->capacity;
            detached.push_back({candidate.key, std::move(*block)});
            // The detached block now owns the handles. Preserve the remaining
            // pool order with move construction into each vacated slot.
            for (auto next = block + 1; next != pool.blocks.end(); ++next) {
                std::destroy_at(&*(next - 1));
                std::construct_at(&*(next - 1), std::move(*next));
            }
            pool.blocks.pop_back();
        }
        return detached;
    }

    static std::size_t destroy_detached_pinned_upload_blocks(
        std::vector<DetachedPinnedUploadBlock>& blocks,
        const PinnedUploadContextKey& current,
        const char* stage,
        std::size_t totalBytes,
        Failure& failure) noexcept {
        std::size_t freedBytes = 0;
        for (auto& [key, block] : blocks) {
            if (const auto status = block.buffer.free_after_completion(); status != cudaSuccess) {
                block.slots.front().state = PinnedUploadState::Quarantined;
                block.slots.front().range = {0, block.capacity};
                if (key == current) {
                    Failure release;
                    set_failure(release, runtime_failure_status(status), "pinned staging pressure trim free failed");
                    retain_first_failure(failure, std::move(release));
                }
                trace_pinned_staging_event(stage, "quarantine", cudaGetErrorString(status), key, block.capacity, totalBytes);
                continue;
            }
            freedBytes += block.capacity;
            trace_pinned_staging_event(stage, "trim", "cap_pressure", key, block.capacity, totalBytes);
            block.capacity = 0;
            // The host allocation is reusable capacity after completion. Its
            // context-local event stays with the original epoch for destruction.
            if (key == current) {
                for (auto& slot : block.slots) {
                    if (const auto status = slot.completion.destroy(); status != cudaSuccess) {
                        Failure release;
                        set_failure(release, runtime_failure_status(status), "pinned staging pressure trim event destruction failed");
                        retain_first_failure(failure, std::move(release));
                    }
                }
            }
        }
        return freedBytes;
    }

    static void reserve_pinned_range_locked(
        PinnedUploadBlock& block,
        PinnedUploadRange range,
        PinnedUploadReservation& reservation) {
        const auto available = std::ranges::find(block.slots, PinnedUploadState::Available, &PinnedUploadSlot::state);
        auto& slot = available == block.slots.end() ? block.slots.emplace_back() : *available;
        slot.range = range;
        slot.state = PinnedUploadState::Reserved;
        block.lastTouchedMs = pinned_upload_now_ms();
        reservation.staged = true;
        reservation.blockId = block.id;
        reservation.stagingPtr = static_cast<std::uint8_t*>(block.buffer.get()) + range.offset;
        reservation.doneEventOpaque = slot.completion.get();
    }

    static bool reserve_reusable_pinned_upload_block_locked(
        PinnedUploadStagingPolicyState& policyState,
        const PinnedUploadContextKey& key,
        std::size_t bytes,
        PinnedUploadReservation& outReservation) {
        const auto poolIt = policyState.pools.find(key);
        if (poolIt == policyState.pools.end()) {
            return false;
        }
        const int blockIndex =
            pick_reusable_pinned_block_locked(poolIt->second, bytes);
        if (blockIndex < 0) {
            return false;
        }

        PinnedUploadBlock& block =
            poolIt->second.blocks[static_cast<std::size_t>(blockIndex)];
        reserve_pinned_range_locked(block, {0, block.capacity}, outReservation);
        return true;
    }

    static std::optional<PinnedUploadRange> find_pinned_upload_gap(
        const PinnedUploadBlock& block, std::size_t bytes) {
        // Most requests append at the end. Sort only when we need to
        // recover a gap left by an earlier completion or rollback.
        std::size_t tail = 0;
        std::size_t remaining = block.capacity;
        for (const auto& slot : block.slots) {
            if (slot.state != PinnedUploadState::Available) {
                tail = std::max(tail, slot.range.offset + slot.range.bytes);
                remaining -= slot.range.bytes;
            }
        }
        if (bytes <= block.capacity - tail) {
            return PinnedUploadRange{tail, bytes};
        }
        if (bytes > remaining) {
            return std::nullopt;
        }
        std::vector<PinnedUploadRange> occupied;
        occupied.reserve(block.slots.size());
        for (const auto& slot : block.slots) {
            if (slot.state != PinnedUploadState::Available) {
                occupied.push_back(slot.range);
            }
        }
        std::ranges::sort(occupied, {}, &PinnedUploadRange::offset);
        std::size_t start = 0;
        for (const auto& range : occupied) {
            if (bytes <= range.offset - start) {
                return PinnedUploadRange{start, bytes};
            }
            start = range.offset + range.bytes;
        }
        return std::nullopt;
    }

    static bool reserve_shared_stbn_range_locked(
        PinnedUploadStagingPolicyState& policyState,
        std::size_t bytes,
        PinnedUploadReservation& reservation) {
        if (bytes >= kStbnStagingBytes) {
            return false;
        }
        const auto owner = policyState.pools.find(reservation.key);
        if (owner == policyState.pools.end()) {
            return false;
        }
        auto& blocks = owner->second.blocks;
        // A mixed pool can trim smaller blocks and still serve a whole STBN.
        // Count charged allocations, ignoring retained event-only records.
        if (std::ranges::count(blocks, kStbnStagingBytes, &PinnedUploadBlock::capacity) != 2) {
            return false;
        }

        PinnedUploadBlock* idle = nullptr;
        for (auto& block : blocks) {
            if (block.capacity != kStbnStagingBytes || !block.buffer || !block.slots.front().completion) {
                continue;
            }
            if (block.available()) {
                idle = &block;
                continue;
            }
            // Pack an existing shared allocation before consuming its idle peer.
            if (const auto gap = find_pinned_upload_gap(block, bytes)) {
                reserve_pinned_range_locked(block, *gap, reservation);
                return true;
            }
        }
        if (!idle) {
            return false;
        }
        reserve_pinned_range_locked(*idle, {0, bytes}, reservation);
        return true;
    }

    static bool create_pinned_upload_event(RetiredEvent& completion, Failure& failure) {
        cudaEvent_t event = nullptr;
        const auto status = ResourceOperations::create_upload_event(&event);
        std::destroy_at(&completion);
        std::construct_at(&completion, event);
        if (status == cudaSuccess && event) {
            return true;
        }
        auto origin = runtime_failure_status(status == cudaSuccess ? cudaErrorInvalidResourceHandle : status);
        if (status == cudaErrorMemoryAllocation) {
            origin.category = FJ_STATUS_CUDA_FAILURE;
        }
        set_failure(failure, origin, "cudaEventCreateWithFlags(pinned staging) failed");
        return false;
    }

    static PinnedUploadReservation reserve_pinned_upload_block(
        const PinnedUploadContextKey& key,
        std::size_t bytes,
        const char* stage,
        StagedHostUpload& staged,
        Failure& outError) {
        PinnedUploadReservation result{};
        if (bytes == 0) {
            return result;
        }

        result.key = key;
        if (key.deviceId < 0 || !key.contextOpaque) {
            outError.diagnostic = "pinned staging invalid_resource_owner";
            return result;
        }
        if (bytes > kPinnedUploadStagingMaxBytes) {
            staged.capExceeded = true;
            outError.diagnostic = "pinned staging cap_exceeded";
            return result;
        }

        PinnedUploadStagingPolicyState& policyState = pinned_upload_staging_policy_state();
        const std::lock_guard<std::mutex> reservationLock(
            policyState.reservationMutex);
        Failure retirementFailure{{FJ_STATUS_SUCCESS, FJ_API_NONE, 0}, {}};
        refresh_pinned_block_completions(policyState, result.key, false, staged.failedQuery, retirementFailure);
        if (retirementFailure.status.category != FJ_STATUS_SUCCESS) {
            outError = std::move(retirementFailure);
            return result;
        }

        bool capPressure = false;
        {
            const std::lock_guard<std::mutex> lock(policyState.mutex);
            if (reserve_reusable_pinned_upload_block_locked(
                    policyState,
                    result.key,
                    bytes,
                    result)) {
                return result;
            }

            if (policyState.totalBytesAllContexts >
                kPinnedUploadStagingMaxBytes - bytes) {
                capPressure = true;
            }
        }

        std::vector<DetachedPinnedUploadBlock> detachedBlocks;
        if (capPressure) {
            refresh_pinned_block_completions(policyState, result.key, true, staged.failedQuery, retirementFailure);
            if (retirementFailure.status.category != FJ_STATUS_SUCCESS) {
                outError = std::move(retirementFailure);
                return result;
            }

            std::size_t totalBytesAfterTrim = 0;
            std::size_t requiredTrimBytes = 0;
            {
                const std::lock_guard<std::mutex> lock(policyState.mutex);
                if (reserve_reusable_pinned_upload_block_locked(
                        policyState,
                        result.key,
                        bytes,
                        result)) {
                    return result;
                }

                requiredTrimBytes =
                    (policyState.totalBytesAllContexts >
                     kPinnedUploadStagingMaxBytes - bytes)
                        ? policyState.totalBytesAllContexts -
                              (kPinnedUploadStagingMaxBytes - bytes)
                        : 0;
                if (requiredTrimBytes > 0) {
                    try {
                        if (reserve_shared_stbn_range_locked(policyState, bytes, result)) {
                            return result;
                        }
                    } catch (const std::bad_alloc&) {
                        // Gap search and slot growth both allocate before claiming the range.
                        set_failure(outError, {FJ_STATUS_PREPARATION_FAILURE, FJ_API_NONE, 0}, "pinned staging shared range metadata allocation failed");
                        return result;
                    }
                    detachedBlocks = collect_pressure_trim_blocks_locked(
                        policyState,
                        requiredTrimBytes);
                }
                totalBytesAfterTrim = policyState.totalBytesAllContexts;
            }

            const std::size_t freedBytes = destroy_detached_pinned_upload_blocks(
                detachedBlocks,
                result.key,
                stage,
                totalBytesAfterTrim,
                retirementFailure);
            {
                const std::lock_guard<std::mutex> lock(policyState.mutex);
                for (auto& [key, block] : detachedBlocks) {
                    if (!block.buffer && std::ranges::none_of(block.slots, [](const auto& slot) {
                            return slot.completion.get() != nullptr;
                        })) {
                        continue;
                    }
                    auto& pool = policyState.pools.at(key);
                    pool.totalBytes += block.capacity;
                    pool.blocks.push_back(std::move(block));
                }
                policyState.totalBytesAllContexts =
                    (policyState.totalBytesAllContexts >= freedBytes)
                        ? policyState.totalBytesAllContexts - freedBytes
                        : 0;
                for (auto it = policyState.pools.begin();
                     it != policyState.pools.end();) {
                    if (pinned_upload_pool_is_empty_locked(it->second)) {
                        it = policyState.pools.erase(it);
                    } else {
                        ++it;
                    }
                }
                totalBytesAfterTrim = policyState.totalBytesAllContexts;
                publish_pinned_upload_staging_bytes(totalBytesAfterTrim);
            }
            if (retirementFailure.status.category != FJ_STATUS_SUCCESS) {
                outError = std::move(retirementFailure);
                return result;
            }
            trace_pinned_staging_event(
                stage,
                "cap_hit",
                detachedBlocks.empty() ? "capacity_rechecked" : "pressure_trim",
                result.key,
                bytes,
                totalBytesAfterTrim);
            if (totalBytesAfterTrim > kPinnedUploadStagingMaxBytes - bytes) {
                staged.capExceeded = true;
                outError.diagnostic = "pinned staging cap_exceeded";
                return result;
            }
        }

        PinnedUploadPool* pool = nullptr;
        PinnedUploadBlock* block = nullptr;
        std::size_t totalBytes = 0;
        try {
            const std::lock_guard<std::mutex> lock(policyState.mutex);
            pool = &policyState.pools[result.key];
            block = &pool->blocks.emplace_back();
            block->id = pool->nextBlockId++;
            block->capacity = bytes;
            block->slots.front().range = {0, bytes};
            pool->totalBytes += bytes;
            policyState.totalBytesAllContexts += bytes;
            totalBytes = policyState.totalBytesAllContexts;
            publish_pinned_upload_staging_bytes(totalBytes);
        } catch (...) {
            JuicerLogging::discard_current_exception();
            set_failure(outError, outError.status, "pinned staging pool_insert_failed");
            return result;
        }

        // The reservation lock keeps the slot in place. Unpublished entries have
        // no borrowers and retain both handles and capacity during rollback.
        const auto discard = [&] {
            const auto eventStatus = block->slots.front().completion.destroy();
            const auto hostStatus = block->buffer.free_after_completion();
            record_cleanup_context_loss(outError, runtime_failure_status(eventStatus));
            record_cleanup_context_loss(outError, runtime_failure_status(hostStatus));
            if (hostStatus == cudaSuccess) {
                const std::lock_guard<std::mutex> lock(policyState.mutex);
                pool->totalBytes -= block->capacity;
                policyState.totalBytesAllContexts -= block->capacity;
                block->capacity = 0;
                publish_pinned_upload_staging_bytes(policyState.totalBytesAllContexts);
                if (!block->slots.front().completion) {
                    pool->blocks.pop_back();
                }
            }
        };

        void* pinnedPtr = nullptr;
        const auto allocErr = ResourceOperations::allocate_upload(&pinnedPtr, bytes);
        std::destroy_at(&block->buffer);
        std::construct_at(&block->buffer, pinnedPtr);
        if (allocErr != cudaSuccess || !pinnedPtr) {
            // Host staging exhaustion must not select device reclaim.
            FjStatus status = runtime_failure_status(allocErr);
            if (allocErr == cudaErrorMemoryAllocation) {
                status.category = FJ_STATUS_CUDA_FAILURE;
            }
            set_failure(outError, status, "cudaMallocHost(pinned staging) failed");
            discard();
            return result;
        }

        auto& slot = block->slots.front();
        if (!create_pinned_upload_event(slot.completion, outError)) {
            discard();
            return result;
        }

        {
            const std::lock_guard<std::mutex> lock(policyState.mutex);
            block->lastTouchedMs = pinned_upload_now_ms();
            slot.state = PinnedUploadState::Reserved;
            result.blockId = block->id;
            result.stagingPtr = pinnedPtr;
            result.doneEventOpaque = slot.completion.get();
            result.staged = true;
        }

        trace_pinned_staging_event(
            stage,
            "alloc",
            "new_block",
            result.key,
            bytes,
            totalBytes);
        return result;
    }

    static PinnedUploadSlot* find_reserved_slot_locked(
        PinnedUploadBlock& block,
        const PinnedUploadReservation& reservation) noexcept {
        for (auto& slot : block.slots) {
            if (slot.state == PinnedUploadState::Reserved &&
                slot.completion.get() == reservation.doneEventOpaque &&
                static_cast<std::uint8_t*>(block.buffer.get()) + slot.range.offset == reservation.stagingPtr) {
                return &slot;
            }
        }
        return nullptr;
    }

    static bool create_range_event(PinnedUploadReservation& reservation, Failure& failure) {
        // The reserved interval excludes reuse and trim. Epoch retirement
        // cannot start during the submission. Create outside both pool locks.
        RetiredEvent created;
        const bool ready = create_pinned_upload_event(created, failure);
        if (!ready) {
            record_cleanup_context_loss(failure, runtime_failure_status(created.destroy()));
        }

        auto& policy = pinned_upload_staging_policy_state();
        std::unique_lock lock(policy.mutex);
        auto* block = find_pinned_upload_block_locked(policy, reservation.key, reservation.blockId);
        auto* slot = block ? find_reserved_slot_locked(*block, reservation) : nullptr;
        if (!slot || !slot->completion.take(created, failure)) {
            lock.unlock();
            record_cleanup_context_loss(failure, runtime_failure_status(created.destroy()));
            if (ready) {
                set_failure(failure, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "pinned staging range ownership was lost");
            }
            return false;
        }
        if (!ready) {
            // A failed destroy keeps the handle for the owning epoch's purge.
            slot->state = slot->completion ? PinnedUploadState::Unpublished : PinnedUploadState::Available;
            reservation = {};
            return false;
        }
        reservation.doneEventOpaque = slot->completion.get();
        return true;
    }

    static bool transition_pinned_upload_reservation(
        const PinnedUploadReservation& reservation,
        PinnedUploadState nextState) {
        if (!reservation.staged || reservation.blockId == 0) {
            return false;
        }

        PinnedUploadStagingPolicyState& policyState = pinned_upload_staging_policy_state();
        const std::lock_guard<std::mutex> lock(policyState.mutex);
        PinnedUploadBlock* block = find_pinned_upload_block_locked(
            policyState,
            reservation.key,
            reservation.blockId);
        auto* slot = block ? find_reserved_slot_locked(*block, reservation) : nullptr;
        if (!slot) {
            return false;
        }

        slot->state = nextState;
        if (nextState == PinnedUploadState::Available) {
            block->lastTouchedMs = pinned_upload_now_ms();
        }
        return true;
    }

    static bool return_pinned_upload_reservation(
        const PinnedUploadReservation& reservation) {
        return transition_pinned_upload_reservation(
            reservation,
            PinnedUploadState::Available);
    }

    StagedHostUpload::~StagedHostUpload() noexcept {
        if (reservation.staged) {
            try {
                (void)return_pinned_upload_reservation(reservation);
            } catch (...) {
                JuicerLogging::discard_current_exception();
            }
        }
    }

    namespace {
        enum class PinnedUploadCompletionResult : std::uint8_t {
            InFlight = 0,
            CompletedAfterExceptionalSync,
            Quarantined
        };
    } // namespace

    static PinnedUploadCompletionResult complete_enqueued_pinned_upload(
        const PinnedUploadReservation& reservation,
        cudaStream_t stream,
        const char* stage,
        Resources* overwriteOwner,
        Failure& outError) {
        const auto retainUnfencedDestination = [&] {
            if (overwriteOwner) {
                // The caller owns resources.m and the destination is still published.
                overwriteOwner->frameUseFenceQuarantined = true;
            }
        };
        outError = {};
        const cudaError_t recordErr = ResourceOperations::record_event(
            reinterpret_cast<cudaEvent_t>(reservation.doneEventOpaque), stream);
        if (recordErr == cudaSuccess) {
            if (transition_pinned_upload_reservation(
                    reservation,
                    PinnedUploadState::InFlight)) {
                return PinnedUploadCompletionResult::InFlight;
            }
            retainUnfencedDestination();
            outError.diagnostic = "pinned staging reservation ownership was lost";
            return PinnedUploadCompletionResult::Quarantined;
        }

        // Resolve completion and reservation ownership before allocating diagnostics.
        const cudaError_t syncErr = ResourceOperations::synchronize_stream(stream);
        if (syncErr == cudaSuccess) {
            const auto recordingStatus = runtime_failure_status(recordErr);
            if (recordingStatus.category == FJ_STATUS_CONTEXT_LOSS) {
                set_failure(outError, recordingStatus, "cudaEventRecord(pinned staging) failed");
            }
            if (!transition_pinned_upload_reservation(
                    reservation,
                    PinnedUploadState::Available)) {
                outError.diagnostic = "pinned staging reservation ownership was lost";
                return PinnedUploadCompletionResult::Quarantined;
            }
            trace_pinned_staging_event(
                stage,
                "event_record_failed",
                "stream_sync_completed",
                reservation.key,
                0,
                published_pinned_upload_staging_bytes());
            return PinnedUploadCompletionResult::CompletedAfterExceptionalSync;
        }

        retainUnfencedDestination();
        const bool quarantined = transition_pinned_upload_reservation(
            reservation,
            PinnedUploadState::Quarantined);
        const char* syncReason = cudaGetErrorString(syncErr);
        const char* recordReason = cudaGetErrorString(recordErr);
        std::array<char, 640> diagnostic{};
        std::snprintf(diagnostic.data(), diagnostic.size(), "cudaEventRecord(pinned staging) failed: %s | cudaStreamSynchronize(pinned staging) failed: %s%s", recordReason ? recordReason : "(unknown)", syncReason ? syncReason : "(unknown)", quarantined ? "" : " | pinned staging reservation ownership was lost");
        set_failure(outError, runtime_failure_status(recordErr), diagnostic.data());
        record_cleanup_context_loss(outError, runtime_failure_status(syncErr));
        trace_pinned_staging_event(
            stage,
            "quarantine",
            "event_record_and_stream_sync_failed",
            reservation.key,
            0,
            published_pinned_upload_staging_bytes());
        return PinnedUploadCompletionResult::Quarantined;
    }

    void StagedHostUpload::report_failed_query(Resources& resources, void* stream, Failure& failure) const noexcept {
        if (failedQuery && reservation.key.contextOpaque == resources.ownerContextKey.contextOpaque &&
            reservation.key.deviceId == resources.ownerContextKey.deviceId && reservation.key.epoch == resources.contextEpoch) {
            // Preserve the first status and any later cleanup loss from the poll.
            auto observed = completion_failure(resources, static_cast<cudaError_t>(failure.status.native_code), "pinned staging completion query failed", stream, *failedQuery);
            failure.diagnostic = std::move(observed.diagnostic);
        }
    }

    bool stage_host_to_device_copy(
        const PinnedUploadContextKey& key,
        const HostToDeviceCopyRequest& request,
        const void* src,
        std::size_t bytes,
        StagedHostUpload& staged,
        Failure& outError) noexcept try {
        outError = {};
        staged.capExceeded = false;
        staged.failedQuery.reset();
        staged.reservation = reserve_pinned_upload_block(key, bytes, request.stage, staged, outError);
        if (!staged.reservation.staged ||
            (!staged.reservation.doneEventOpaque && !create_range_event(staged.reservation, outError))) {
            outError.diagnostic = std::string(request.label ? request.label : "upload") + ": " + outError.diagnostic;
            return false;
        }

        // The caller's storage expires at return, including local split/generated tables.
        std::memcpy(staged.reservation.stagingPtr, src, bytes);
        return true;
    } catch (...) {
        JuicerLogging::discard_current_exception();
        outError.diagnostic.clear();
        return false;
    }

    bool enqueue_staged_host_to_device_copy(
        Resources& resources,
        const HostToDeviceCopyRequest& request,
        void* dst,
        std::size_t bytes,
        void* cudaStreamOpaque,
        StagedHostUpload& staged,
        bool overwrite,
        Failure& outError) noexcept try {
        const cudaStream_t stream = reinterpret_cast<cudaStream_t>(cudaStreamOpaque);
        const PinnedUploadReservation reservation = std::exchange(staged.reservation, {});
#if defined(JUICER_TEST_SEAMS)
        JuicerTest::before_table_copy(resources, stream, request.label, dst);
#endif
        const cudaError_t copyErr = ResourceOperations::copy_upload(dst, reservation.stagingPtr, bytes, stream);
        if (copyErr != cudaSuccess) {
            const bool returned = return_pinned_upload_reservation(reservation);
            outError.status = runtime_failure_status(copyErr);
            outError.diagnostic = std::string("cudaMemcpyAsync(") + (request.label ? request.label : "upload") + " pinned staging) failed: " + cudaGetErrorString(copyErr);
            if (!returned) {
                outError.diagnostic += " | failed to return pinned staging reservation";
            }
            return false;
        }

        // The DMA already owns its destination even if staging cannot record completion.
        resources.tableUploadPending = true;
        const PinnedUploadCompletionResult completion =
            complete_enqueued_pinned_upload(reservation, stream, request.stage, overwrite ? &resources : nullptr, outError);
        if (completion == PinnedUploadCompletionResult::Quarantined) {
            resources.completionFailed = true;
            return false;
        }
        if (completion == PinnedUploadCompletionResult::CompletedAfterExceptionalSync) {
            if (context_loss(outError)) {
                return false;
            }
            outError = {};
        }
#if JUICER_DIAGNOSTICS_COMPILED
        if (JTRACE_ENABLED(3) && request.label) {
            try {
                JTRACE_VERBOSE("CUDA_UPLOAD", std::string("label=") + request.label + " bytes=" + std::to_string(bytes));
            } catch (...) {
                JuicerLogging::discard_current_exception();
            }
        }
#endif
        return true;
    } catch (...) {
        // Pool/diagnostic allocation failure must still reach the caller's device rollback.
        // Any enqueued copy has reached its terminal reservation state before formatting.
        JuicerLogging::discard_current_exception();
        outError.diagnostic.clear();
        return false;
    }

    bool enqueue_host_to_device_copy(
        Resources& resources,
        const HostToDeviceCopyRequest& request,
        void* dst,
        const void* src,
        std::size_t bytes,
        void* cudaStreamOpaque,
        Failure& outError) noexcept try {
        outError = {};
        if (bytes == 0) {
            return true;
        }
        if (!dst || !src) {
            outError.diagnostic = std::string(request.label ? request.label : "copy") + " upload args invalid";
            return false;
        }
        const PinnedUploadContextKey key = resources.deviceId == resources.ownerContextKey.deviceId
                                               ? PinnedUploadContextKey{resources.deviceId, resources.ownerContextKey.contextOpaque, resources.contextEpoch}
                                               : PinnedUploadContextKey{};
        StagedHostUpload staged;
        if (!stage_host_to_device_copy(key, request, src, bytes, staged, outError)) {
            if (staged.failedQuery) {
                const std::lock_guard lock(resources.m);
                staged.report_failed_query(resources, cudaStreamOpaque, outError);
            }
            return false;
        }
        return enqueue_staged_host_to_device_copy(resources, request, dst, bytes, cudaStreamOpaque, staged, false, outError);
    } catch (...) {
        JuicerLogging::discard_current_exception();
        outError.diagnostic.clear();
        return false;
    }

    bool purge_pinned_upload_staging_for_context(
        int deviceId,
        void* contextOpaque,
        std::uint64_t epoch,
        PinnedUploadPurgeDisposition disposition,
        Failure& failure) noexcept try {
        const PinnedUploadContextKey key{deviceId, contextOpaque, epoch};
        auto& state = pinned_upload_staging_policy_state();
        const std::lock_guard<std::mutex> reservationLock(state.reservationMutex);
        PinnedUploadPool* pool = nullptr;
        {
            const std::lock_guard<std::mutex> lock(state.mutex);
            const auto found = state.pools.find(key);
            if (found == state.pools.end()) {
                return true;
            }
            pool = &found->second;
        }

        void* current = nullptr;
        int driverCode = 0;
        std::string diagnostic;
        const bool currentOwner = query_current_cuda_context(current, diagnostic, &driverCode) && current == contextOpaque;
        const bool provenLoss = disposition == PinnedUploadPurgeDisposition::ProvenContextLoss;
        if (!currentOwner && !provenLoss) {
            set_failure(failure, driver_failure_status(driverCode), "pinned upload retirement requires its producing CUDA context");
            return false;
        }
        bool drainRequired = false;
        if (currentOwner) {
            const std::lock_guard<std::mutex> lock(state.mutex);
            drainRequired = std::ranges::any_of(pool->blocks, [](const auto& block) {
                return std::ranges::any_of(block.slots, [](const auto& slot) {
                    return slot.state == PinnedUploadState::Reserved ||
                           slot.state == PinnedUploadState::Quarantined;
                });
            });
        }
        if (drainRequired) {
            const auto status = cudaDeviceSynchronize();
            if (status != cudaSuccess && !(provenLoss && runtime_failure_status(status).category == FJ_STATUS_CONTEXT_LOSS)) {
                set_failure(failure, runtime_failure_status(status), "pinned upload context drain failed");
                return false;
            }
        }

        // The retiring registry epoch can no longer admit uploads. The
        // reservation lock prevents other epochs from trimming these blocks.
        for (auto& block : pool->blocks) {
            for (auto& slot : block.slots) {
                if (!provenLoss && !drainRequired && slot.state == PinnedUploadState::InFlight) {
                    const auto status = cudaEventSynchronize(slot.completion.get());
                    if (status != cudaSuccess) {
                        set_failure(failure, runtime_failure_status(status), "pinned upload completion wait failed");
                        return false;
                    }
                }
                slot.state = PinnedUploadState::Available;
                if (provenLoss) {
                    (void)slot.completion.release();
                } else if (const auto status = slot.completion.destroy(); status != cudaSuccess) {
                    set_failure(failure, runtime_failure_status(status), "pinned upload completion event destruction failed");
                    return false;
                }
            }
            if (const auto status = block.buffer.free_after_completion(); status != cudaSuccess) {
                set_failure(failure, runtime_failure_status(status), "pinned upload allocation free failed");
                return false;
            }
            {
                const std::lock_guard<std::mutex> lock(state.mutex);
                pool->totalBytes -= block.capacity;
                state.totalBytesAllContexts -= block.capacity;
                block.capacity = 0;
                publish_pinned_upload_staging_bytes(state.totalBytesAllContexts);
            }
        }
        const std::lock_guard<std::mutex> lock(state.mutex);
        state.pools.erase(key);
        return true;
    } catch (...) {
        set_failure(failure, {FJ_STATUS_INTERNAL_FAILURE, FJ_API_NONE, 0}, "pinned upload retirement bookkeeping failed");
        return false;
    }

} // namespace JuicerCuda
