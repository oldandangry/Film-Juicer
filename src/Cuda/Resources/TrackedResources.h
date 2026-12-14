#pragma once

#include <cstdint>
#include <map>
#include <utility>

#include <cuda_runtime_api.h>

#include "Cuda/JuicerCudaDeviceLedger.h"

namespace JuicerCuda {

    enum class FrameAllocationCompletion : std::uint8_t {
        Pending,
        Proven,
        LossOnly
    };

    // These handles move within one context epoch. The owning frame or pool
    // must prove completion before release, or retain them for context
    // retirement. Destruction alone cannot establish either fact.
    // Replacement uses an explicit fallible transfer: a live destination and
    // its source both retain ownership on rejection. Container relocation uses
    // the nonthrowing move constructor after the old element has been released.
    class TrackedDeviceBuffer final {
    public:
        TrackedDeviceBuffer() noexcept = default;
        TrackedDeviceBuffer(void* pointer, DeviceByteReservation reservation) noexcept;
        ~TrackedDeviceBuffer() = default;
        TrackedDeviceBuffer(const TrackedDeviceBuffer&) = delete;
        TrackedDeviceBuffer& operator=(const TrackedDeviceBuffer&) = delete;
        TrackedDeviceBuffer(TrackedDeviceBuffer&& other) noexcept;
        TrackedDeviceBuffer& operator=(TrackedDeviceBuffer&& other) = delete;
        [[nodiscard]] bool take(TrackedDeviceBuffer& other, Failure& failure) noexcept;

        [[nodiscard]] void* get() const noexcept {
            return _pointer;
        }
        [[nodiscard]] std::uint64_t bytes() const noexcept {
            return _reservation.bytes();
        }
        [[nodiscard]] DeviceReservationState state() const noexcept {
            return _reservation.state();
        }
        [[nodiscard]] bool active() const noexcept {
            return _reservation.active();
        }
        void forget_after_context_loss() noexcept;
        bool mark_retiring(Failure& failure, const TrackedDeviceBuffer* companion = nullptr) noexcept;
        bool recommit_after_completion(const DeviceAllocationLedger& owner, const DeviceReservationRequest& request, Failure& failure);
        bool free_after_completion(Failure& failure) noexcept;
        bool free_after_completion(Failure& failure, cudaError_t (*freeDevice)(void*)) noexcept;

        FrameAllocationCompletion frameCompletion = FrameAllocationCompletion::Pending;

    private:
        friend struct CarrierAccounting;
        void* _pointer = nullptr;
        DeviceByteReservation _reservation;
    };

    using TrackedDeviceAllocations = std::map<void*, TrackedDeviceBuffer>;

    class RetiredEvent final {
    public:
        RetiredEvent() noexcept = default;
        explicit RetiredEvent(cudaEvent_t event) noexcept : _event(event) {}
        ~RetiredEvent() = default;
        RetiredEvent(const RetiredEvent&) = delete;
        RetiredEvent& operator=(const RetiredEvent&) = delete;
        RetiredEvent(RetiredEvent&& other) noexcept : _event(other.release()) {}
        RetiredEvent& operator=(RetiredEvent&& other) = delete;
        [[nodiscard]] bool take(RetiredEvent& other, Failure& failure) noexcept;

        [[nodiscard]] cudaEvent_t get() const noexcept {
            return _event;
        }
        explicit operator bool() const noexcept {
            return _event != nullptr;
        }
        cudaEvent_t release() noexcept {
            return std::exchange(_event, nullptr);
        }
        cudaError_t destroy() noexcept;

    private:
        cudaEvent_t _event = nullptr;
    };

    class PinnedBuffer final {
    public:
        PinnedBuffer() noexcept = default;
        explicit PinnedBuffer(void* pointer) noexcept : _pointer(pointer) {}
        ~PinnedBuffer() = default;
        PinnedBuffer(const PinnedBuffer&) = delete;
        PinnedBuffer& operator=(const PinnedBuffer&) = delete;
        PinnedBuffer(PinnedBuffer&& other) noexcept : _pointer(std::exchange(other._pointer, nullptr)) {}
        PinnedBuffer& operator=(PinnedBuffer&& other) = delete;
        [[nodiscard]] bool take(PinnedBuffer& other, Failure& failure) noexcept;

        [[nodiscard]] void* get() const noexcept {
            return _pointer;
        }
        explicit operator bool() const noexcept {
            return _pointer != nullptr;
        }
        cudaError_t free_after_completion() noexcept;

    private:
        void* _pointer = nullptr;
    };

} // namespace JuicerCuda
