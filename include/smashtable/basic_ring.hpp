/**
 *  @file include/smashtable/basic_ring.hpp
 *  @author Ash Vardanian
 *  @date September 15, 2026
 *  @brief A fixed-capacity first-in first-out ring, one allocation, for batching and read-ahead.
 *
 *  Capacity is a power of two chosen at @c make, and the ring never grows. Two 32-bit counters of
 *  pushes and pops wrap together, so their difference is the size and their low bits are the slots,
 *  and a full ring is told apart from an empty one without a spare slot.
 */
#pragma once
#include <cassert> // `assert`
#include <cstddef> // `std::size_t`
#include <cstdint> // `std::uint32_t`

#include <memory>      // `std::allocator_traits`
#include <new>         // placement `new`
#include <span>        // `std::span`
#include <type_traits> // `std::is_nothrow_move_constructible_v`
#include <utility>     // `std::exchange`, `std::move`

#include "smashtable/shared.hpp"

namespace ashvardanian::smashtable {

/** Whether @c push_evicting had to drop the oldest element to make room. */
enum class ring_eviction_t : bool {
    kept_every_element_k,
    evicted_oldest_k,
};

/** A first-in first-out ring of at most @c capacity elements of @p value_type_, which a failed push
 *  reports. */
template <typename value_type_, an_allocator<value_type_> allocator_type_ = default_allocator<value_type_>>
class basic_ring {
  public:
    using value_t = value_type_;
    using value_type = value_t; // ? STL compatibility

    using allocator_t = allocator_type_;
    using allocator_type = allocator_t; // ? STL compatibility

    /** The largest capacity, so a size always fits the 32-bit counters. */
    static constexpr std::size_t capacity_limit_k = std::size_t {1} << 31;

    static_assert(std::allocator_traits<allocator_t>::propagate_on_container_move_assignment::value,
                  "a noexcept move takes over the other's blocks, so their allocator must come along");
    static_assert(std::is_nothrow_move_constructible_v<value_t> && std::is_nothrow_move_assignable_v<value_t>,
                  "basic_ring moves elements in noexcept code, so they must move without throwing");

  private:
    value_t *slots_ {nullptr};
    std::uint32_t capacity_ {0};
    std::uint32_t pushed_ {0};
    std::uint32_t popped_ {0};
    SMASHTABLE_NO_UNIQUE_ADDRESS_ allocator_t allocator_ {};

    [[nodiscard]] value_t &slot_(this basic_ring &self, std::uint32_t counter) noexcept {
        return self.slots_[counter & (self.capacity_ - 1)];
    }
    [[nodiscard]] value_t const &slot_(this basic_ring const &self, std::uint32_t counter) noexcept {
        return self.slots_[counter & (self.capacity_ - 1)];
    }

    void release_() noexcept {
        clear();
        if (slots_) allocator_.deallocate(slots_, capacity_);
        slots_ = nullptr;
        capacity_ = 0;
        pushed_ = 0;
        popped_ = 0;
    }

  public:
    basic_ring() noexcept = default;

    explicit basic_ring(allocator_t allocator) noexcept : allocator_(std::move(allocator)) {}

    ~basic_ring() noexcept { release_(); }

    basic_ring(basic_ring &&other) noexcept
        : slots_(std::exchange(other.slots_, nullptr)), capacity_(std::exchange(other.capacity_, 0)),
          pushed_(std::exchange(other.pushed_, 0)), popped_(std::exchange(other.popped_, 0)),
          allocator_(std::move(other.allocator_)) {}

    basic_ring &operator=(basic_ring &&other) noexcept {
        if (this == &other) return *this;
        release_();
        slots_ = std::exchange(other.slots_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0);
        pushed_ = std::exchange(other.pushed_, 0);
        popped_ = std::exchange(other.popped_, 0);
        allocator_ = std::move(other.allocator_);
        return *this;
    }

    basic_ring(basic_ring const &) = delete;
    basic_ring &operator=(basic_ring const &) = delete;

    /**
     *  @brief An empty ring of @p capacity slots, where zero allocates nothing and holds nothing.
     *  @return The ring.
     *
     *  @par Statuses:
     *  - @c invalid_argument_k A capacity that is not a power of two up to @c capacity_limit_k.
     */
    static expected<basic_ring> make(std::size_t capacity, allocator_t allocator = {}) noexcept {
        if (capacity > capacity_limit_k || (capacity & (capacity - 1)) != 0) return invalid_argument_k;
        basic_ring ring(std::move(allocator));
        if (capacity != 0) {
            ring.slots_ = ring.allocator_.allocate(capacity);
            if (!ring.slots_) return out_of_memory_heap_k;
            ring.capacity_ = static_cast<std::uint32_t>(capacity);
        }
        return expected<basic_ring>(std::move(ring), success_k);
    }

    [[nodiscard]] bool empty() const noexcept { return pushed_ == popped_; }
    [[nodiscard]] bool full() const noexcept { return size() == capacity_; }
    [[nodiscard]] std::size_t size() const noexcept { return static_cast<std::uint32_t>(pushed_ - popped_); }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t free_space() const noexcept { return capacity_ - size(); }

    /** The element the next pop removes; the ring must not be empty. */
    [[nodiscard]] value_t &oldest(this basic_ring &self) noexcept {
        assert(!self.empty() && "oldest requires a non-empty ring");
        return self.slot_(self.popped_);
    }
    [[nodiscard]] value_t const &oldest(this basic_ring const &self) noexcept {
        assert(!self.empty() && "oldest requires a non-empty ring");
        return self.slot_(self.popped_);
    }

    /** The element the last push added; the ring must not be empty. */
    [[nodiscard]] value_t &newest(this basic_ring &self) noexcept {
        assert(!self.empty() && "newest requires a non-empty ring");
        return self.slot_(self.pushed_ - 1);
    }
    [[nodiscard]] value_t const &newest(this basic_ring const &self) noexcept {
        assert(!self.empty() && "newest requires a non-empty ring");
        return self.slot_(self.pushed_ - 1);
    }

    /** The element @p index places after the oldest, without bounds checking. */
    [[nodiscard]] value_t &operator[](this basic_ring &self, std::size_t index) noexcept {
        assert(index < self.size() && "index out of bounds");
        return self.slot_(self.popped_ + static_cast<std::uint32_t>(index));
    }
    [[nodiscard]] value_t const &operator[](this basic_ring const &self, std::size_t index) noexcept {
        assert(index < self.size() && "index out of bounds");
        return self.slot_(self.popped_ + static_cast<std::uint32_t>(index));
    }

    /** The element @p index places after the oldest, or null past the newest. */
    [[nodiscard]] value_t *at(this basic_ring &self, std::size_t index) noexcept {
        return index < self.size() ? &self.slot_(self.popped_ + static_cast<std::uint32_t>(index)) : nullptr;
    }
    [[nodiscard]] value_t const *at(this basic_ring const &self, std::size_t index) noexcept {
        return index < self.size() ? &self.slot_(self.popped_ + static_cast<std::uint32_t>(index)) : nullptr;
    }

    /** Appends @p element to a ring known not to be full. */
    status_t push(assume_reserved_t, value_t &&element) noexcept {
        assert(!full() && "push with assume_reserved requires a free slot");
        new (&slot_(pushed_)) value_t(std::move(element));
        ++pushed_;
        return success_k;
    }

    /** Appends @p element, or answers @c capacity_exhausted_k and leaves the ring alone. */
    status_t push(value_t &&element) noexcept {
        if (full()) return capacity_exhausted_k;
        return push(assume_reserved, std::move(element));
    }

    /** Appends @p element, first moving the oldest into @p evicted when the ring is full. Capacity
     *  must be nonzero. */
    [[nodiscard]] ring_eviction_t push_evicting(value_t &&element, value_t &evicted) noexcept {
        assert(capacity_ != 0 && "a ring without slots cannot hold the newest element");
        ring_eviction_t eviction = ring_eviction_t::kept_every_element_k;
        if (full()) {
            evicted = std::move(slot_(popped_));
            pop();
            eviction = ring_eviction_t::evicted_oldest_k;
        }
        [[maybe_unused]] status_t const status = push(assume_reserved, std::move(element));
        return eviction;
    }

    /** Destroys the oldest element; the ring must not be empty. */
    void pop() noexcept {
        assert(!empty() && "pop requires a non-empty ring");
        slot_(popped_).~value_t();
        ++popped_;
    }

    /** Moves the oldest element into @p destination and removes it, or answers
     *  @c operation_would_block_k. */
    status_t pop_into(value_t &destination) noexcept {
        if (empty()) return operation_would_block_k;
        destination = std::move(slot_(popped_));
        pop();
        return success_k;
    }

    /** Copies as many of @p elements as fit, oldest first, and returns how many. */
    std::size_t push_many(std::span<value_t const> elements) noexcept
        requires std::is_nothrow_copy_constructible_v<value_t>
    {
        std::size_t const accepted = min_of(elements.size(), free_space());
        for (std::size_t index = 0; index < accepted; ++index) {
            new (&slot_(pushed_)) value_t(elements[index]);
            ++pushed_;
        }
        return accepted;
    }

    /** Moves as many elements as @p destination holds out of the ring, oldest first, and returns
     *  how many. */
    std::size_t pop_many(std::span<value_t> destination) noexcept {
        std::size_t const delivered = min_of(destination.size(), size());
        for (std::size_t index = 0; index < delivered; ++index) {
            destination[index] = std::move(slot_(popped_));
            pop();
        }
        return delivered;
    }

    /** Destroys every element and keeps the slots. */
    void clear() noexcept {
        while (!empty()) pop();
    }
};

} // namespace ashvardanian::smashtable
