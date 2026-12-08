/**
 *  @file include/smashtable/hash_layout.hpp
 *  @author Ash Vardanian
 *  @date October 20, 2025
 *  @brief Shared vocabulary of open-addressed hash tables: bucket metadata, slot refs, storage.
 *
 *  @section hash_layout_overview Overview
 *
 *  Two tables are carved from the same memory layout - a growable single-threaded one and a pinned
 *  concurrently-readable one - and this header is everything they have in common. Neither table
 *  names the other; the only thing that travels between them is a @c hash_storage, moved by value.
 *
 *  @section hash_layout_memory Memory Layout
 *
 *  One allocation, three regions at cache-line offsets, so compaction can keep the keys and values
 *  and drop the headers without copying:
 *
 *  @code{.cpp}
 *  // Layout: [keys_region | values_region | headers_region]
 *  key_t *keys = (key_t *)memory;                         // Direct indexing: keys[slot]
 *  mapped_t *values = (mapped_t *)(memory + keys_bytes);  // Direct indexing: values[slot]
 *  hash_bucket_head_t *headers = ...;                     // Bucket indexing: headers[slot / 32]
 *  @endcode
 *
 *  The offsets are multiples of the cache line; the base is only as aligned as the allocator makes
 *  it, which for @c std::allocator is the default new alignment, so a region boundary shares a line
 *  with its neighbour rather than starting one. An over-aligned key or value is not accommodated.
 *
 *  @section hash_layout_bucket Bucket Size
 *
 *  Each slot costs 2 bits of metadata, and 32 slots share one 64-bit header. That is 4× denser than
 *  Google's SwissTable, which spends a byte per slot; the update stays inside a single 64-bit
 *  atomic, and it matches an NVIDIA warp for the cooperative-group probing that NVIDIA's
 *  cuCollections targets.
 *
 *  @see Google's SwissTable: https://abseil.io/docs/cpp/guides/container
 *  @see NVIDIA's GPU-friendly cuCollections: https://github.com/NVIDIA/cuCollections
 */
#pragma once
#include <cassert> // `assert`
#include <cstddef> // `std::byte`, `std::size_t`
#include <cstdint> // `std::uint32_t`, `std::uint64_t`
#include <cstring> // `std::memcpy`, `std::memset`

#include <atomic>      // `std::atomic_ref`
#include <bit>         // `std::popcount`, `std::countr_zero`
#include <limits>      // `std::numeric_limits`
#include <span>        // `std::span`
#include <type_traits> // `std::is_same`, `std::conditional_t`
#include <utility>     // `std::declval`, `std::move`

#include "smashtable/row_layout.hpp" // `key128_t`
#include "smashtable/shared.hpp"

namespace ashvardanian::smashtable {

#pragma region Bucket Metadata

/** Number of slots sharing one bucket header, sized so the header fits a 64-bit atomic. */
inline constexpr std::size_t hash_bucket_capacity_k = 32;

/**
 *  @brief Bucket header containing metadata for @c hash_bucket_capacity_k slots.
 *
 *  Two parallel 32-bit bitmasks - population, deletion - give each slot two bits, four states.
 *
 *  @section hash_layout_slot_state_encoding Slot State Encoding
 *
 *  Each slot's state is determined by corresponding bits in both masks:
 *  - @c 00 (populations=0, deletions=0): Free slot, never used or fully freed
 *  - @c 01 (populations=0, deletions=1): Deleted slot, tombstone from lazy deletion
 *  - @c 10 (populations=1, deletions=0): Populated slot with valid key-value pair
 *  - @c 11 (populations=1, deletions=1): Locked slot, temporarily held for atomic operations
 *
 *  @c lanes exposes the two 32-bit halves separately - @c populations has a set bit for every
 *  populated or locked slot, @c deletions one for every deleted or locked slot. @c u64 views both
 *  at once, which is what enables atomic operations on the entire header (2 × 32 bits = 64 bits).
 */
union hash_bucket_head_t {

    struct {
        std::uint32_t populations;
        std::uint32_t deletions;
    } lanes;
    std::uint64_t u64;
};

static_assert(sizeof(hash_bucket_head_t) == sizeof(std::uint64_t),
              "both lanes share one 64-bit word, so a single atomic flips a slot's two state bits together");

/** Bitmask selecting one slot within a bucket header lane. */
using hash_bucket_mask_t = std::uint32_t;

/** A key a lookup compares a window at a time: a 4- or 8-byte integer, read as unsigned, or a
 *  @c key128_t. */
template <typename key_type_>
concept a_window_key = (std::is_integral_v<key_type_> && !std::is_same_v<key_type_, bool> &&
                        (std::is_same_v<std::make_unsigned_t<key_type_>, std::uint32_t> ||
                         std::is_same_v<std::make_unsigned_t<key_type_>, std::uint64_t>)) ||
                       std::is_same_v<key_type_, key128_t>;

/** The four states a slot can be in, spelled out by the two header lanes. */
enum class hash_slot_state_t : std::uint8_t {

    /** Never used, or fully freed. */
    free_k = 0,

    /** Tombstone left behind by a lazy deletion. */
    deleted_k = 1,

    /** Holds a live key, and a value when the table is a map. */
    populated_k = 2,

    /** Temporarily held by a thread performing an atomic operation. */
    locked_k = 3,
};

/** Reads the state of the slot selected by @p mask out of both header lanes. */
constexpr hash_slot_state_t hash_slot_state_of(hash_bucket_head_t const &head, hash_bucket_mask_t mask) noexcept {
    std::uint32_t const populated = (head.lanes.populations & mask) != 0;
    std::uint32_t const deleted = (head.lanes.deletions & mask) != 0;
    return static_cast<hash_slot_state_t>(populated * 2u + deleted);
}

/** Drives the slot selected by @p mask into the @c free_k state. */
constexpr void hash_mark_free(hash_bucket_head_t &head, hash_bucket_mask_t mask) noexcept {
    head.lanes.populations &= ~mask;
    head.lanes.deletions &= ~mask;
}

/** Drives the slot selected by @p mask into the @c populated_k state. */
constexpr void hash_mark_populated(hash_bucket_head_t &head, hash_bucket_mask_t mask) noexcept {
    head.lanes.populations |= mask;
    head.lanes.deletions &= ~mask;
}

/** Drives the slot selected by @p mask into the @c deleted_k state. */
constexpr void hash_mark_deleted(hash_bucket_head_t &head, hash_bucket_mask_t mask) noexcept {
    head.lanes.populations &= ~mask;
    head.lanes.deletions |= mask;
}

/**
 *  @brief Scaling schema that computes the required number of slots for a target element count.
 *
 *  Caps the load factor at 75%, through a 4/3 multiplier, so linear probing cannot degenerate, and
 *  rounds every slot count up to a power of two so the modulo is a bitwise AND.
 *
 *  The 75% load factor strikes a balance between memory efficiency and probe length:
 *  - Too high (>85%): Linear probing degrades into long search chains
 *  - Too low (<60%): Wastes memory without significant performance gain
 *  - 75%: Industry standard, keeps average probe length under 2 hops
 *
 *  @note The minimum slot count equals @c hash_bucket_capacity_k, at least one full bucket.
 *
 *  @c raw carries the widened count itself. The primary constructor budgets for a target @b element
 *  count and applies the load factor, while @c from_slots takes the slot count directly, for
 *  callers that already sized the storage. @c is_addressable reports whether the probe masks can
 *  address the count, which requires a power of two.
 *
 *  A request too large to round up to a power of two keeps @c unrepresentable_k, which is not a
 *  power of two and therefore not addressable, so the factories refuse it instead of silently
 *  handing back the smallest possible table.
 */
struct hash_slots_count_t {

    /** A count that no power of two covers, and which @c is_addressable therefore rejects. */
    inline static constexpr std::size_t unrepresentable_k = (std::numeric_limits<std::size_t>::max)();

    std::size_t raw = 0;

    operator std::size_t() const noexcept { return raw; }
    explicit constexpr hash_slots_count_t() noexcept {}
    explicit constexpr hash_slots_count_t(std::size_t elements) noexcept {
        if (elements == 0) return;
        // The load-factor budget wraps before the rounding even gets a chance to.
        if (elements > unrepresentable_k / 4ul) {
            raw = unrepresentable_k;
            return;
        }
        std::size_t const needed_slots = (elements * 4ul) / 3ul;
        // We calculate the bucket index with AND masks, so it must be a power of two.
        std::size_t const rounded_slots = roundup_to_pow2(needed_slots);
        raw = rounded_slots ? max_of(rounded_slots, hash_bucket_capacity_k) : unrepresentable_k;
    }

    static constexpr hash_slots_count_t from_slots(std::size_t slots) noexcept {
        hash_slots_count_t result;
        if (slots == 0) return result;
        std::size_t const rounded_slots = roundup_to_pow2(slots);
        result.raw = rounded_slots ? max_of(rounded_slots, hash_bucket_capacity_k) : unrepresentable_k;
        return result;
    }

    constexpr bool is_addressable() const noexcept {
        return raw == 0 || (raw >= hash_bucket_capacity_k && (raw & (raw - 1)) == 0);
    }
};

#pragma endregion Bucket Metadata

#pragma region Layouts

/**
 *  @brief Metadata extraction template that derives type information for hash table elements.
 *
 *  Computes element types, sizes and alignment requirements from the element and hasher parameters,
 *  and takes the hasher's return type as the @c offset_t that indexes slots.
 *
 *  Provides three views of a stored element:
 *  - @c value_t: mutable reference pair <tt>mapping<key const&, mapped&></tt> for iteration.
 *  - @c value_const_t: immutable reference pair <tt>mapping<key const&, mapped const&></tt> for lookups.
 *  - @c value_copy_t: owned pair <tt>mapping<key, mapped></tt> for extraction.
 *
 *  @tparam value_type_ Key type for sets, or @c mapping<K,V> for maps. May be const-qualified.
 *  @tparam hasher_type_ Hash function object, must be callable with the key type.
 *
 *  @see std::hash reference: https://en.cppreference.com/w/cpp/utility/hash
 */
template <typename value_type_, typename hasher_type_>
struct hash_layout_for {
    using key_t = std::remove_reference_t<value_type_>;
    using mapped_t = void;
    using mapped_storage_t = placeholder_t;
    using value_t = key_t;
    using value_const_t = key_t;
    using value_copy_t = key_t;
    using hasher_t = hasher_type_;
    using offset_t = decltype(hasher_type_ {}(std::declval<key_t>()));

    // The region offsets are cache-line multiples, but the base is only as aligned as the allocator
    // makes it, so anything over-aligned would land off its own boundary.
    static_assert(alignof(key_t) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__,
                  "An over-aligned key is not accommodated by the single default-aligned allocation");

    inline static constexpr bool has_values_k = false;
    inline static constexpr std::size_t bytes_for_keys_k =
        roundup_to_multiple<std::size_t, cache_line_bytes_k>(sizeof(key_t) * hash_bucket_capacity_k);
    inline static constexpr std::size_t bytes_for_values_k = 0;
    inline static constexpr std::size_t bytes_in_bucket_k =
        bytes_for_keys_k + bytes_for_values_k + sizeof(hash_bucket_head_t);

    static constexpr bool will_memcpy_keys() noexcept { return std::is_trivially_copy_constructible<key_t>(); }
    static constexpr bool will_memcpy_vals() noexcept { return false; }
};

template <typename key_type_, typename mapped_type_, typename hasher_type_>
struct hash_layout_for<mapping<key_type_, mapped_type_>, hasher_type_> {

    using key_t = std::remove_reference_t<key_type_>;
    using mapped_t = std::remove_reference_t<mapped_type_>;
    using mapped_storage_t = mapped_t;
    using value_t = mapping<key_t const &, mapped_t &>;
    using value_const_t = mapping<key_t const &, mapped_t const &>;
    using value_copy_t = mapping<key_t, mapped_t>;
    using hasher_t = hasher_type_;
    using offset_t = decltype(hasher_type_ {}(std::declval<key_t>()));

    // The region offsets are cache-line multiples, but the base is only as aligned as the allocator
    // makes it, so anything over-aligned would land off its own boundary.
    static_assert(alignof(key_t) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__,
                  "An over-aligned key is not accommodated by the single default-aligned allocation");
    static_assert(alignof(mapped_t) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__,
                  "An over-aligned value is not accommodated by the single default-aligned allocation");

    inline static constexpr bool has_values_k = true;
    inline static constexpr std::size_t bytes_for_keys_k =
        roundup_to_multiple<std::size_t, cache_line_bytes_k>(sizeof(key_t) * hash_bucket_capacity_k);
    inline static constexpr std::size_t bytes_for_values_k =
        roundup_to_multiple<std::size_t, cache_line_bytes_k>(sizeof(mapped_t) * hash_bucket_capacity_k);
    inline static constexpr std::size_t bytes_in_bucket_k =
        bytes_for_keys_k + bytes_for_values_k + sizeof(hash_bucket_head_t);

    static constexpr bool will_memcpy_keys() noexcept { return std::is_trivially_copy_constructible<key_t>(); }
    static constexpr bool will_memcpy_vals() noexcept { return std::is_trivially_copy_constructible<mapped_t>(); }
};

/** Const-qualified elements reuse the unqualified layout, adding @c const to every view. */
template <typename value_type_, typename hasher_type_>
struct hash_layout_for<value_type_ const, hasher_type_> {

    using unqualified_t = hash_layout_for<value_type_, hasher_type_>;
    using key_t = typename unqualified_t::key_t const;
    using mapped_t = typename unqualified_t::mapped_t const;
    using mapped_storage_t = typename unqualified_t::mapped_storage_t const;
    using value_t = typename unqualified_t::value_const_t;
    using value_const_t = typename unqualified_t::value_const_t;
    using value_copy_t = typename unqualified_t::value_copy_t;
    using hasher_t = hasher_type_;
    using offset_t = typename unqualified_t::offset_t;

    inline static constexpr bool has_values_k = unqualified_t::has_values_k;
    inline static constexpr std::size_t bytes_for_keys_k = unqualified_t::bytes_for_keys_k;
    inline static constexpr std::size_t bytes_for_values_k = unqualified_t::bytes_for_values_k;
    inline static constexpr std::size_t bytes_in_bucket_k = unqualified_t::bytes_in_bucket_k;

    static constexpr bool will_memcpy_keys() noexcept { return unqualified_t::will_memcpy_keys(); }
    static constexpr bool will_memcpy_vals() noexcept { return unqualified_t::will_memcpy_vals(); }
};

static_assert(hash_layout_for<int, hash<int>>::will_memcpy_keys(),
              "integer sets duplicate by one memcpy of the bucket block");
static_assert(hash_layout_for<mapping<int, int>, hash<int>>::will_memcpy_keys(),
              "integer maps duplicate by one memcpy of the bucket block");

/** Defers to @c hash for whatever key arrives, rather than fixing one at declaration. */
struct default_hash_t {

    template <typename key_type_>
    static std::size_t operator()(key_type_ const &key) noexcept {
        return hash<key_type_> {}(key);
    }
};

#pragma endregion Layouts

#pragma region Slot References

/**
 *  @brief Smart reference to a hash table slot, addressing it as base pointers plus a slot index.
 *  @tparam value_type_ Key type for sets, or @c mapping<K,V> for maps. May be const-qualified.
 *  @tparam hasher_type_ Hash function object, only used to derive the offset type.
 *
 *  Probing advances @c slot_ by one, so a step costs a single integer increment rather than three
 *  pointer recomputations. Sets carry no values region and leave @c values_ null.
 *
 *  @c keys_, @c values_ and @c headers_ are the bases of the three regions, the first two indexed
 *  by the absolute @c slot_ and the last by the bucket that owns it. The aliases restate the
 *  layout's own key, value, element and offset types, plus @c dereference_t, which is the element
 *  view for maps and a key reference for sets.
 *
 *  @c header_ref and @c mask_in_bucket resolve the owning header and the single bit inside it;
 *  @c key, @c key_ref, @c value and @c value_ref reach the two payload regions; the @c is_ and
 *  @c mark_ families read and write the slot's two bits. Locking is what a threaded reference
 *  overrides, so here @c lock, @c unlock and @c try_lock collapse to nothing.
 */
template <typename value_type_, typename hasher_type_>
struct hash_slot_ref {

    using layout_t = hash_layout_for<value_type_, hasher_type_>;
    using key_t = typename layout_t::key_t;
    using mapped_t = typename layout_t::mapped_t;
    using mapped_storage_t = typename layout_t::mapped_storage_t;
    using value_t = typename layout_t::value_t;
    using offset_t = typename layout_t::offset_t;

    inline static constexpr bool has_values_k = layout_t::has_values_k;
    using dereference_t = std::conditional_t<has_values_k, value_t, key_t const &>;

    key_t *keys_ {};
    mapped_storage_t *values_ {};
    hash_bucket_head_t *headers_ {};
    offset_t slot_ {};

    constexpr hash_bucket_head_t &header_ref() const noexcept { return headers_[slot_ / hash_bucket_capacity_k]; }

    constexpr hash_bucket_mask_t mask_in_bucket() const noexcept {
        return hash_bucket_mask_t {1} << (slot_ % hash_bucket_capacity_k);
    }

    constexpr key_t &key_ref() const noexcept { return keys_[slot_]; }
    constexpr key_t const &key() const noexcept { return keys_[slot_]; }
    constexpr mapped_storage_t &value_ref() const noexcept { return values_[slot_]; }
    constexpr mapped_storage_t const &value() const noexcept { return values_[slot_]; }

    constexpr bool is_free() const noexcept {
        return hash_slot_state_of(header_ref(), mask_in_bucket()) == hash_slot_state_t::free_k;
    }
    constexpr bool is_deleted() const noexcept {
        return hash_slot_state_of(header_ref(), mask_in_bucket()) == hash_slot_state_t::deleted_k;
    }
    constexpr bool is_populated() const noexcept {
        return hash_slot_state_of(header_ref(), mask_in_bucket()) == hash_slot_state_t::populated_k;
    }
    constexpr bool is_locked() const noexcept {
        return hash_slot_state_of(header_ref(), mask_in_bucket()) == hash_slot_state_t::locked_k;
    }

    constexpr void mark_free() const noexcept { hash_mark_free(header_ref(), mask_in_bucket()); }
    constexpr void mark_populated() const noexcept { hash_mark_populated(header_ref(), mask_in_bucket()); }
    constexpr void mark_deleted() const noexcept { hash_mark_deleted(header_ref(), mask_in_bucket()); }

    constexpr void lock() const noexcept {}
    constexpr void unlock() const noexcept {}

    constexpr dereference_t operator*() const noexcept {
        if constexpr (has_values_k) return value_t {key(), value_ref()};
        else return key();
    }
};

/**
 *  @brief Thread-safe smart reference to a hash table slot with metadata accessors.
 *  @tparam value_type_ Key type for sets, or @c mapping<K,V> for maps. May be const-qualified.
 *  @tparam hasher_type_ Hash function object, only used to derive the offset type.
 *  @tparam waiting_policy_type_ Decides what a core does between the attempts of @c lock(). The
 *      default spends nothing, leaving the spin a bare retry loop.
 *  @tparam atomic_reference_ The reference the header word is owned through, for one operation at a
 *      time. One spelling the extended verbs posts the release rather than reading it back.
 *
 *  Ideally, we would want to avoid Compare-And-Swap @b (CAS) loops for locking individual slots. On
 *  the locking path, we can use a @c fetch_or atomic operation to set both bits (populated +
 *  deleted) simultaneously and transition to the locked state. If the previous value indicates the
 *  slot was already locked, we retry until we acquire the lock.
 *
 *  The intuition of using the @c fetch_and for the inverse operation, however, is wrong. When
 *  unlocking, we need to restore the previous state (populated/deleted) of the slot or transition
 *  to the new one, depending on the @c mark_populated()/mark_deleted()/mark_free() calls made while
 *  the slot was locked.
 *
 *  The bits outside the active ones in each 32-bit word shouldn't be changed. The active ones may
 *  have to be flipped. Assuming the value of the relevant bits couldn't have changed, we can use
 *  @c fetch_xor to control the result with one more atomic and no compare-and-swap loop.
 *  @b XOR-is-all-you-need!
 *
 *  Neither path is lock-free in the technical sense: @c lock() spins until it wins the slot, so a
 *  thread stopped between @c lock() and @c unlock() blocks every prober that reaches that slot.
 *  What the pair buys is that the whole table is never locked, and that no slot state needs a CAS
 *  retry. What a losing prober does with its core in the meantime is @c waiting_policy_type_, which
 *  is where a caller that owns the hardware spends a stall instead of an issue slot.
 *
 *  This doesn't resolve @b false-sharing issues native to such a densely packed design, but still
 *  results in very low contention if the duration of atomic operations under the lock is comparable
 *  to CPU's memory latency.
 */
template <typename value_type_, typename hasher_type_,
          a_waiting_policy<std::uint64_t const *, std::uint64_t> waiting_policy_type_ = bare_waiting_policy_t,
          template <typename> class atomic_reference_ = atomic_ref>
class hash_atomic_slot_ref : public hash_slot_ref<value_type_, hasher_type_> {

    using base_t = hash_slot_ref<value_type_, hasher_type_>;

    /** The reference each operation below wraps the header word in, scoped to a single use. */
    using word_ref_t = atomic_reference_<std::uint64_t>;

    /** State the slot will be driven into once @c unlock() lands. */
    hash_bucket_head_t mutable future_header_ {};

    /** What a prober that lost the slot does with its core before trying again. */
    SMASHTABLE_NO_UNIQUE_ADDRESS_ waiting_policy_type_ waiting_ {};

    /** Both lanes of this slot's bit, the exact footprint the lock owns. */
    constexpr hash_bucket_head_t header_mask_() const noexcept {
        hash_bucket_head_t mask {};
        mask.lanes.populations = base_t::mask_in_bucket();
        mask.lanes.deletions = base_t::mask_in_bucket();
        return mask;
    }

  public:
    /** The staged header, not the shared one, so reads under the lock stay private. */
    constexpr hash_bucket_head_t &header_ref() const noexcept { return future_header_; }

    /** Whether the staged state is @c free_k. */
    constexpr bool is_free() const noexcept {
        return hash_slot_state_of(header_ref(), base_t::mask_in_bucket()) == hash_slot_state_t::free_k;
    }

    /** Whether the staged state is @c deleted_k. */
    constexpr bool is_deleted() const noexcept {
        return hash_slot_state_of(header_ref(), base_t::mask_in_bucket()) == hash_slot_state_t::deleted_k;
    }

    /** Whether the staged state is @c populated_k. */
    constexpr bool is_populated() const noexcept {
        return hash_slot_state_of(header_ref(), base_t::mask_in_bucket()) == hash_slot_state_t::populated_k;
    }

    /** Whether the staged state is @c locked_k. */
    constexpr bool is_locked() const noexcept {
        return hash_slot_state_of(header_ref(), base_t::mask_in_bucket()) == hash_slot_state_t::locked_k;
    }

    /** Stages @c free_k, which @c unlock() then publishes. */
    constexpr void mark_free() const noexcept { hash_mark_free(header_ref(), base_t::mask_in_bucket()); }

    /** Stages @c populated_k, which @c unlock() then publishes. */
    constexpr void mark_populated() const noexcept { hash_mark_populated(header_ref(), base_t::mask_in_bucket()); }

    /** Stages @c deleted_k, which @c unlock() then publishes. */
    constexpr void mark_deleted() const noexcept { hash_mark_deleted(header_ref(), base_t::mask_in_bucket()); }

    /**
     *  @brief Spins on @c fetch_or until this thread is the one that observed a non-locked slot.
     *  @warning On a device this spin only makes progress under independent thread scheduling,
     *      since 32 slots share one header and a warp probing one bucket serializes through here.
     *  @note The reference is a temporary rather than a named variable because a @c constexpr
     *      function may not define a variable of non-literal type before C++23. It costs nothing -
     *      the reference only carries the address it was handed.
     */
    constexpr void lock() const noexcept {
        hash_bucket_head_t const header_mask = header_mask_();
        std::uint64_t const *const watched = &base_t::header_ref().u64;
        for (std::size_t attempts_spent = 0;; ++attempts_spent) {
            // Read until the two bits are not both set, then claim: a locked slot costs no store.
            std::uint64_t const observed = word_ref_t(base_t::header_ref().u64).load(memory_order_relaxed_k);
            if ((observed & header_mask.u64) == header_mask.u64) {
                waiting_(watched, observed, attempts_spent);
                continue;
            }
            std::uint64_t const previous =
                word_ref_t(base_t::header_ref().u64).fetch_or(header_mask.u64, memory_order_acquire_k);
            future_header_.u64 = previous & header_mask.u64;
            if (future_header_.u64 != header_mask.u64) break;
            // A lost race found both bits already set, so the OR changed nothing and the word this
            // thread now waits on is the one it just read back.
            waiting_(watched, previous, attempts_spent);
        }
    }

    /** Drives the two owned bits from @c locked_k to whatever was staged, with one posted xor. */
    constexpr void unlock() const noexcept {
        // The bits we care about are now set to 11 (locked).
        // After this procedure they must be set to either 00, 01, or 10, depending on the "future header".
        hash_bucket_head_t const header_mask = header_mask_();
        assert(popcount(header_mask.u64) == 2 && "only 2 bits must be set in the mask.");

        // Let's compute the "differences" between the old locked state and the new desired state:
        // - for "freed" slots 00: 11 ^ 00 = 11
        // - for "deleted" slots 01: 11 ^ 01 = 10
        // - for "populated" slots 10: 11 ^ 10 = 01
        std::uint64_t const header_differences = header_mask.u64 ^ future_header_.u64;
        assert(popcount(header_differences) >= 1 && popcount(header_differences) <= 2 &&
               "only 1 or 2 bits can form the difference.");

        // Now if we only XOR the differences:
        // - going from "locked" state to "freed" state: 11 ^ 11 = 00
        // - going from "locked" state to "deleted" state: 11 ^ 10 = 01
        // - going from "locked" state to "populated" state: 11 ^ 01 = 10
        atomic_post_flip_bits<atomic_reference_>(base_t::header_ref().u64, header_differences, memory_order_release_k);
    }
};

#pragma endregion Slot References

#pragma region Bucket Algorithms

/** The slots of a window a probe may still match, and whether a free slot ends the probe there. */
struct hash_window_slots_t {
    hash_bucket_mask_t candidates;
    bool ends_probe;
};

/** Reads the @p width_ slots starting at slot @p window of the bucket @p head describes, for a
 *  probe entering them at slot @p entry: the live slots from @p entry up to the first free one. */
template <std::size_t width_>
    requires(hash_bucket_capacity_k % width_ == 0)
constexpr hash_window_slots_t hash_window_slots(hash_bucket_head_t const &head, std::size_t window,
                                                std::size_t entry) noexcept {
    hash_bucket_mask_t const whole = ~hash_bucket_mask_t {0} >> (hash_bucket_capacity_k - width_);
    unsigned const shift = static_cast<unsigned>(window % hash_bucket_capacity_k);
    hash_bucket_mask_t const populations = (head.lanes.populations >> shift) & whole;
    hash_bucket_mask_t const deletions = (head.lanes.deletions >> shift) & whole;
    hash_bucket_mask_t const from = (whole << (entry - window)) & whole;
    hash_bucket_mask_t const freed = ~(populations | deletions) & from;
    hash_bucket_mask_t const before_free = freed ? (freed & (0u - freed)) - 1u : whole;
    return {populations & ~deletions & from & before_free, freed != 0};
}

/**
 *  @brief Walks the probe run entered at slot @p entry a window at a time, handing @p on_match each
 *      populated slot whose key equals @p wanted until it halts, as @c hand_over reads its answer.
 *
 *  Each window takes @c row_kit_type_::mask_equal_width_k keys starting at a multiple of that
 *  width, compares them with one @c mask_equal, and masks the answer down to the live slots before
 *  the first free one. A deleted slot hides keys behind it, so only a free one ends the walk, and
 *  @p slots_count bounds it, so a full table ends it too.
 *
 *  @param[in] headers The headers region, indexed by bucket.
 *  @param[in] keys The keys region, indexed by slot, every key satisfying @c a_window_key.
 *  @param[in] slots_count The slot count, a power of two, at least one window.
 *  @param[in] entry The home slot of @p wanted, already masked to the table.
 *  @param[in] wanted The key to find.
 *  @param[in] on_match Receives the slot index of each match, in probe order.
 */
template <typename row_kit_type_, typename key_type_, typename offset_type_, typename on_match_type_>
void walk_hash_windows(hash_bucket_head_t const *headers, key_type_ const *keys, offset_type_ slots_count,
                       offset_type_ entry, std::type_identity_t<key_type_> const &wanted,
                       on_match_type_ &&on_match) noexcept {
    static_assert(a_window_key<key_type_>, "only 4-, 8- and 16-byte keys compare a window at a time");
    using word_t = typename std::conditional_t<std::is_integral_v<key_type_>, std::make_unsigned<key_type_>,
                                               std::type_identity<key_type_>>::type;
    constexpr std::size_t mask_equal_width_k = row_kit_type_::mask_equal_width_k;
    offset_type_ const offset_mask = slots_count - 1;
    offset_type_ const windows_count = slots_count / mask_equal_width_k;
    offset_type_ offset = entry;
    for (offset_type_ windows = 0; windows <= windows_count; ++windows) {
        offset_type_ const window = offset & ~offset_type_ {mask_equal_width_k - 1};
        hash_window_slots_t slots =
            hash_window_slots<mask_equal_width_k>(headers[window / hash_bucket_capacity_k], window, offset);
        // The last step wraps onto the first window, already seen from the entry on.
        if (windows == windows_count) slots.candidates &= (hash_bucket_mask_t {1} << (entry - window)) - 1;
        if (slots.candidates) {
            std::span<word_t const, mask_equal_width_k> const window_keys(
                reinterpret_cast<word_t const *>(keys + window), mask_equal_width_k);
            hash_bucket_mask_t matched =
                row_kit_type_::mask_equal(window_keys, static_cast<word_t>(wanted)) & slots.candidates;
            for (; matched; matched &= matched - 1)
                if (hand_over(on_match, window + static_cast<offset_type_>(countr_zero(matched))) ==
                    walk_control_t::halt_k)
                    return;
        }
        if (slots.ends_probe) return;
        offset = (window + mask_equal_width_k) & offset_mask;
    }
}

/**
 *  @brief Iterates over the populated slots of a bucket by scanning its population bitmap.
 *
 *  Skips empty and deleted slots outright through @c countr_zero, rather than walking every one.
 *
 *  @param[in,out] slot Reference to a slot in the bucket. Its @c slot_ field is modified during
 *      iteration to point to each populated slot sequentially.
 *  @param[in] callback Functor invoked for each populated slot, receiving @c hash_slot_ref.
 *  @return Whether the bucket ran out or a halting callback stopped the walk first.
 */
template <typename value_type_, typename hasher_type_, typename callback_type_>
walk_control_t for_each_in_hash_bucket(hash_slot_ref<value_type_, hasher_type_> &slot,
                                       callback_type_ &&callback) noexcept {

    using offset_t = typename hash_slot_ref<value_type_, hasher_type_>::offset_t;
    offset_t const bucket_start = (slot.slot_ / hash_bucket_capacity_k) * hash_bucket_capacity_k;

    hash_bucket_head_t const &head = slot.header_ref();
    assert(!(head.lanes.populations & head.lanes.deletions) &&
           "A locked slot would be skipped: this walk is only sound on a table nobody is probing");
    hash_bucket_mask_t populations_left = head.lanes.populations & ~head.lanes.deletions;
    while (populations_left) {
        offset_t const index_in_bucket = static_cast<offset_t>(countr_zero(populations_left));
        slot.slot_ = bucket_start + index_in_bucket;
        if (hand_over(callback, slot) == walk_control_t::halt_k) return walk_control_t::halt_k;
        populations_left &= populations_left - 1;
    }
    return walk_control_t::resume_k;
}

#pragma endregion Bucket Algorithms

#pragma region Storage

/**
 *  @brief The one allocation a table is carved from, and the counters describing it.
 *
 *  Owns the buffer and the elements inside it, and frees both, so a table holding one needs no
 *  destructor of its own. This is also the only thing that passes between a growable table and a
 *  pinned one, which is what lets that hand-off be a move of a value rather than one type reaching
 *  into the other.
 *
 *  @tparam value_type_ Key type for sets, or @c mapping<K,V> for maps.
 *  @tparam hasher_type_ Hash function object, only used to derive the offset type.
 *  @tparam allocator_type_ Supplies and reclaims the single byte buffer.
 */
template <typename value_type_, typename hasher_type_, an_allocator<std::byte> allocator_type_>
struct hash_storage {

    using layout_t = hash_layout_for<value_type_, hasher_type_>;
    using key_t = typename layout_t::key_t;
    using mapped_storage_t = typename layout_t::mapped_storage_t;
    using offset_t = typename layout_t::offset_t;
    using allocator_t = allocator_type_;
    using slot_ref_t = hash_slot_ref<value_type_, hasher_type_>;

    /** Whether the element carries a mapped value, making the table a map rather than a set. */
    inline static constexpr bool has_values_k = layout_t::has_values_k;

    /** Bytes one bucket occupies across all three regions, header included. */
    inline static constexpr std::size_t bytes_in_bucket_k = layout_t::bytes_in_bucket_k;

    /** Whether teardown must run a key destructor. */
    inline static constexpr bool destruct_keys_k = !std::is_trivially_destructible<key_t>();

    /** Whether teardown must run a value destructor. */
    inline static constexpr bool destruct_values_k =
        has_values_k && !std::is_trivially_destructible<mapped_storage_t>();

    /** Base of the single allocation the three regions are carved from. */
    std::byte *memory {};

    /** Keys region, indexed by slot. */
    key_t *keys {};

    /** Values region, indexed by slot, null for sets. */
    mapped_storage_t *values {};

    /** Headers region, indexed by bucket. */
    hash_bucket_head_t *headers {};

    /** Total number of slots, always a power of two. */
    offset_t slots_count {};

    /** Rehash trigger at the 75% load factor. */
    offset_t growth_threshold {};

    /** Count of populated slots. */
    alignas(atomic_alignment<offset_t>) offset_t populated_count {};

    /** Count of deleted slots still holding tombstones. */
    alignas(atomic_alignment<offset_t>) offset_t deleted_count {};

    /** Supplies and reclaims the single byte buffer behind the three regions. */
    SMASHTABLE_NO_UNIQUE_ADDRESS_ allocator_t allocator {};

    hash_storage() noexcept = default;
    explicit hash_storage(allocator_t allocator_state) noexcept : allocator(std::move(allocator_state)) {}
    hash_storage(hash_storage &&other) noexcept { swap(other); }
    hash_storage &operator=(hash_storage &&other) noexcept {
        swap(other);
        return *this;
    }
    hash_storage(hash_storage const &) = delete;
    hash_storage &operator=(hash_storage const &) = delete;
    ~hash_storage() noexcept {
        destroy_elements();
        deallocate();
    }

    /**
     *  @brief Allocates and zeroes the buffer for @p slots, keeping @p allocator for its release.
     *  @return An empty storage when the request is unrepresentable or the allocation fails, which
     *      @c is_allocated reports.
     */
    [[nodiscard]] static hash_storage make(hash_slots_count_t slots, allocator_t allocator_state) noexcept {

        hash_storage result(std::move(allocator_state));

        // Every probe masks with `slots_count - 1`, so a count that is not a power of two turns
        // the probe sequence into an endless walk rather than a wrong answer.
        if (!slots.is_addressable()) return result;

        // The byte count is the second place a huge request wraps, and a wrapped one would allocate
        // a fraction of what the regions then address.
        std::size_t const buckets = slots.raw / hash_bucket_capacity_k;
        if (buckets > (std::numeric_limits<std::size_t>::max)() / bytes_in_bucket_k) return result;

        std::size_t const needed_bytes = memory_usage(slots);
        if (!needed_bytes) return result;

        result.memory = result.allocator.allocate(needed_bytes);
        if (!result.memory) return result;

        std::memset(result.memory, 0, needed_bytes);
        result.slots_count = static_cast<offset_t>(slots.raw);
        result.growth_threshold = result.slots_count * 3ul / 4ul;
        result.retarget_regions();
        return result;
    }

    /** Total memory needed for the three regions of a table this size. */
    static constexpr std::size_t memory_usage(hash_slots_count_t slots) noexcept {
        return (slots.raw / hash_bucket_capacity_k) * bytes_in_bucket_k;
    }

    /** Whether a buffer is behind the three regions. */
    bool is_allocated() const noexcept { return memory != nullptr; }

    offset_t bucket_count() const noexcept { return slots_count / hash_bucket_capacity_k; }
    std::size_t size_bytes() const noexcept { return bucket_count() * bytes_in_bucket_k; }

    /** Recomputes the three region pointers from @c memory and @c slots_count. */
    void retarget_regions() noexcept {
        std::size_t const buckets = static_cast<std::size_t>(slots_count) / hash_bucket_capacity_k;
        keys = reinterpret_cast<key_t *>(memory);
        if constexpr (has_values_k) {
            values = reinterpret_cast<mapped_storage_t *>(memory + layout_t::bytes_for_keys_k * buckets);
            headers = reinterpret_cast<hash_bucket_head_t *>(
                memory + (layout_t::bytes_for_keys_k + layout_t::bytes_for_values_k) * buckets);
        }
        else {
            values = nullptr;
            headers = reinterpret_cast<hash_bucket_head_t *>(memory + layout_t::bytes_for_keys_k * buckets);
        }
    }

    /** Points @p slot at the three regions and at @p slot_index within them. */
    template <typename slot_ref_type_>
    constexpr void retarget_slot(slot_ref_type_ &slot, offset_t slot_index) const noexcept {
        slot.keys_ = keys;
        slot.values_ = values;
        slot.headers_ = headers;
        slot.slot_ = slot_index;
    }

    /** Runs the destructors of every live key and value, leaving the headers as they are. */
    void destroy_elements() noexcept {
        if constexpr (destruct_keys_k || destruct_values_k) {
            if (!memory) return;
            slot_ref_t slot;
            retarget_slot(slot, 0);
            offset_t const buckets = bucket_count();
            for (offset_t bucket_index = 0; bucket_index != buckets; ++bucket_index) {
                slot.slot_ = bucket_index * hash_bucket_capacity_k;
                for_each_in_hash_bucket(slot, [](slot_ref_t const &live) noexcept {
                    if constexpr (destruct_keys_k) live.key_ref().~key_t();
                    if constexpr (destruct_values_k) live.value_ref().~mapped_storage_t();
                });
            }
        }
    }

    /** Destroys every element and zeroes the headers, keeping the buffer: a slot's state lives in
     *  its header alone, so the keys and values left behind are never taken for elements. */
    void clear() noexcept {
        if (!memory) return;
        destroy_elements();
        std::memset(headers, 0, static_cast<std::size_t>(bucket_count()) * sizeof(hash_bucket_head_t));
        populated_count = 0;
        deleted_count = 0;
    }

    /**
     *  @brief Returns the buffer to the allocator and drops every pointer and counter.
     *  @warning Elements are not destroyed, so call @c clear or @c destroy_elements first.
     */
    void deallocate() noexcept {
        if (memory) allocator.deallocate(memory, size_bytes());
        memory = nullptr;
        keys = nullptr;
        values = nullptr;
        headers = nullptr;
        slots_count = 0;
        growth_threshold = 0;
        populated_count = 0;
        deleted_count = 0;
    }

    /** A cheap copy-less exchange of the buffer, the counters and the allocator. */
    void swap(hash_storage &other) noexcept {
        std::swap(memory, other.memory);
        std::swap(keys, other.keys);
        std::swap(values, other.values);
        std::swap(headers, other.headers);
        std::swap(slots_count, other.slots_count);
        std::swap(growth_threshold, other.growth_threshold);
        std::swap(populated_count, other.populated_count);
        std::swap(deleted_count, other.deleted_count);
        if constexpr (!std::is_empty<allocator_t>::value) std::swap(allocator, other.allocator);
    }
};

#pragma endregion Storage

} // namespace ashvardanian::smashtable
