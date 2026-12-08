/**
 *  @file include/smashtable/atomic_hash_table.hpp
 *  @author Ash Vardanian
 *  @date December 21, 2021
 *  @brief A pinned open-addressed hash table: fixed capacity, per-slot atomicity, no iterators.
 *
 *  @section atomic_hash_table_why_a_second_type Why a Second Type
 *
 *  A table that can grow can never be read concurrently: growing repoints the key, value and header
 *  regions that every live slot reference has already cached. This table cannot grow, which is what
 *  makes every operation on it sound from any number of threads, and it is a separate type so that
 *  nothing in the growable table's surface - @c reserve, @c rehash, iterators - is reachable here.
 *
 *  The two share only @c hash_layout.hpp. An allocation travels between them as a @c hash_storage:
 *  @c adopt takes one over, @c release hands it back, and neither type names the other.
 *
 *  @section atomic_hash_table_what_atomic_means What Atomicity Is Promised
 *
 *  Each operation is atomic with respect to the slot it touches, and nothing wider. There is no
 *  global lock and no reallocation, but the table is @b not lock-free: a slot is taken by spinning
 *  on @c fetch_or over its two header bits, so a thread descheduled while holding a slot blocks
 *  every other prober that walks onto it. What the name promises is that no caller has to serialize
 *  the table from outside, not that a stalled thread cannot stall its neighbours.
 *
 *  A multi-slot statement is therefore not atomic: @c size and @c deleted_count are relaxed reads
 *  that a concurrent writer is already moving, and two operations on two keys interleave freely.
 *
 *  @section atomic_hash_table_what_is_absent What Is Absent, and Why
 *
 *  No @c begin, no @c end, no @c for_each: a snapshot of a table other threads are mutating is not
 *  a snapshot. No @c at: it hands out a reference that a concurrent erase invalidates. No
 *  @c reserve, @c rehash or @c shrink_to_fit: reallocation is the thing pinning forbids. Reads take
 *  a callback instead, which is the shape every other collection in this library already uses.
 *
 *  Tombstones only accumulate while pinned, since compaction needs a rehash. @c deleted_count is
 *  what tells a caller it is time to hand the storage back to a growable table and compact it.
 *
 *  @section atomic_hash_table_gpu Portability to GPUs
 *
 *  The slot protocol underneath is one @c fetch_or to take a slot and one @c fetch_xor to release
 *  it, over a 64-bit bucket header shared by 32 slots - one warp. Those reach a device through the
 *  @c atomic_ref alias in @c shared.hpp, and the fixed capacity is the same constraint device code
 *  wants anyway, so this type is the one that ports.
 *
 *  A kernel calls this table unchanged when built with @c nvcc @c --expt-relaxed-constexpr, which
 *  is what makes the @c constexpr surface here device-callable. What the caller must supply is a
 *  hasher, an equality and an allocator that are themselves device-usable: the defaults reach
 *  @c std::hash and @c std::allocator, neither of which exists on a device. The table object and
 *  its storage have to sit in memory the device can address, which in practice means
 *  @c cudaMallocManaged.
 *
 *  Independent thread scheduling is required, so @c sm_70 and newer, because the slot protocol
 *  blocks: 32 slots share one header, so a warp probing one bucket serializes through @c lock, and
 *  on older hardware the lanes that lost the @c fetch_or spin in lockstep with the lane that won,
 *  which never gets to run its unlock. That is a livelock, not a slow path.
 */
#pragma once
#include <cassert> // `assert`
#include <cstddef> // `std::byte`, `std::size_t`
#include <cstdint> // `std::uint64_t`

#include <concepts>    // `std::equivalence_relation`
#include <type_traits> // `std::is_trivially_destructible`
#include <utility>     // `std::move`, `std::forward`

#include "smashtable/hash_layout.hpp"

namespace ashvardanian::smashtable {

#pragma region Atomic Table

/**
 *  @brief A fixed-capacity open-addressed table whose operations are atomic over the slot they
 *      touch, through per-slot spin locks, and over nothing wider.
 *
 *  Built by adopting an allocation someone else sized, which is what guarantees the capacity was
 *  reserved before any thread could observe the table.
 *
 *  @warning Not lock-free. A slot is held between @c lock and @c unlock, so a thread stopped in
 *      between blocks every other prober that reaches that slot; see the file header.
 *
 *  @tparam value_type_ Stored element - a bare key for a set, a @c mapping for a map.
 *  @tparam hasher_type_ Hashes a key to a slot index.
 *  @tparam equals_type_ Compares two keys for equality.
 *  @tparam allocator_type_ Supplies the single byte buffer the table is carved from.
 *  @tparam waiting_policy_type_ Decides what a prober does with its core while a slot is held.
 *  @tparam atomic_reference_ The reference every header word and counter is owned through.
 */
template <typename value_type_, typename hasher_type_ = default_hash_t, typename equals_type_ = equal_to_t,
          an_allocator<std::byte> allocator_type_ = default_allocator_t,
          a_waiting_policy<std::uint64_t const *, std::uint64_t> waiting_policy_type_ = bare_waiting_policy_t,
          template <typename> class atomic_reference_ = atomic_ref>
    requires a_key_hasher<hasher_type_, typename hash_layout_for<value_type_, hasher_type_>::key_t> &&
             std::equivalence_relation<equals_type_ const &, typename hash_layout_for<value_type_, hasher_type_>::key_t,
                                       typename hash_layout_for<value_type_, hasher_type_>::key_t>
class atomic_hash_table {

    using layout_t = hash_layout_for<value_type_, hasher_type_>;

  public:
    /** Every stored element: the key itself for a set, a @c mapping of both halves for a map. */
    using value_t = typename layout_t::value_t;

    /** The key half, which is the whole element for a set. */
    using key_t = typename layout_t::key_t;

    /** The mapped half, @c void for a set. */
    using mapped_t = typename layout_t::mapped_t;

  private:
    using mapped_storage_t = typename layout_t::mapped_storage_t;
    using offset_t = typename layout_t::offset_t;

    /** Whether the element carries a mapped value, making this table a map rather than a set. */
    inline static constexpr bool has_values_k = layout_t::has_values_k;

    /** Whether erasure and teardown must run a key destructor. */
    inline static constexpr bool destruct_keys_k = !std::is_trivially_destructible<key_t>();

    /** Whether erasure and teardown must run a value destructor. */
    inline static constexpr bool destruct_values_k =
        has_values_k && !std::is_trivially_destructible<mapped_storage_t>();

    using hasher_t = hasher_type_;
    using equals_t = equals_type_;
    using allocator_t = allocator_type_;
    using storage_t = hash_storage<value_type_, hasher_type_, allocator_type_>;
    using slot_ref_t = hash_atomic_slot_ref<value_type_, hasher_t, waiting_policy_type_, atomic_reference_>;
    using const_slot_ref_t = hash_atomic_slot_ref<value_type_ const, hasher_t, waiting_policy_type_, atomic_reference_>;

    static_assert(std::is_unsigned<offset_t>(),
                  "probing wraps hashes modulo the slot count, which only unsigned arithmetic defines");

  public:
    /** STL-compatibility definitions, narrowed to what a pinned table can honestly provide. */
    using key_type = key_t;
    using mapped_type = mapped_t;
    using value_type = value_t;
    using owned_value_type = typename layout_t::value_copy_t;
    using size_type = offset_t;
    using hasher = hasher_t;
    using key_equal = equals_t;
    using allocator_type = allocator_t;
    using storage_type = storage_t;

    /** Traits the transactional adapters dispatch on. */
    using is_associative = std::bool_constant<has_values_k>;
    using is_transactional = std::false_type;

  private:
    /** The single allocation, the three regions carved from it, and the counters. */
    storage_t storage_;

    /** Hashes a key down to its initial probe offset. */
    SMASHTABLE_NO_UNIQUE_ADDRESS_ hasher_t hasher_ {};

    /** Decides whether a probed key matches the wanted one. */
    SMASHTABLE_NO_UNIQUE_ADDRESS_ equals_t equals_ {};

  public:
    atomic_hash_table(hasher_t hasher = {}, equals_t equals = {}) noexcept
        : hasher_(std::move(hasher)), equals_(std::move(equals)) {}

    atomic_hash_table(atomic_hash_table &&other) noexcept { swap(other); }
    atomic_hash_table &operator=(atomic_hash_table &&other) noexcept {
        swap(other);
        return *this;
    }
    atomic_hash_table(atomic_hash_table const &) = delete;
    atomic_hash_table &operator=(atomic_hash_table const &) = delete;

    /** Surrenders the allocation, leaving this table empty. */
    [[nodiscard]] storage_t release() && noexcept { return std::move(storage_); }

    /** Takes ownership of an allocation another table built. */
    [[nodiscard]] static atomic_hash_table adopt(storage_t &&storage, hasher_t hasher = {},
                                                 equals_t equals = {}) noexcept {
        atomic_hash_table table(std::move(hasher), std::move(equals));
        table.storage_ = std::move(storage);
        return table;
    }

    /** A cheap copy-less exchange of the allocation and the two functors. */
    void swap(atomic_hash_table &other) noexcept {
        storage_.swap(other.storage_);
        if constexpr (!std::is_empty<hasher_t>::value) std::swap(hasher_, other.hasher_);
        if constexpr (!std::is_empty<equals_t>::value) std::swap(equals_, other.equals_);
    }

#pragma region Metadata

    /** Live elements. Read atomically but relaxed, so it may lag a concurrent writer - the count is
     *  a statistic here, and other threads are moving it while this returns. */
    constexpr offset_t size() const noexcept { return atomic_load<atomic_reference_>(storage_.populated_count); }
    constexpr bool empty() const noexcept { return size() == 0; }

    /** Slots this table will never exceed, since it cannot grow. */
    constexpr offset_t capacity() const noexcept { return max_of(storage_.growth_threshold, size()); }
    constexpr offset_t slots_count() const noexcept { return storage_.slots_count; }

    /** Tombstones left by @c erase, which only ever grow while the table is pinned. Compaction
     *  needs a rehash, so this is the signal to hand the storage to a growable table. */
    constexpr offset_t deleted_count() const noexcept { return atomic_load<atomic_reference_>(storage_.deleted_count); }

    hasher hash_function() const noexcept { return hasher_; }
    key_equal key_eq() const noexcept { return equals_; }
    allocator_type get_allocator() const noexcept { return storage_.allocator; }

#pragma endregion Metadata

#pragma region Lookups

    /** Invokes one of the two callbacks, the found one under the matching slot's lock. Reads arrive
     *  through a callback rather than a reference, since a concurrent erase would invalidate
     *  anything handed back. */
    template <typename comparable_key_type_, typename callback_found_type_, typename callback_missing_type_ = no_op_t>
    constexpr status_t find(comparable_key_type_ &&wanted, callback_found_type_ &&callback_found,
                            callback_missing_type_ &&callback_missing = {}) const noexcept {
        if (!probe_to_find_<const_slot_ref_t>(std::forward<comparable_key_type_>(wanted),
                                              std::forward<callback_found_type_>(callback_found)))
            callback_missing();
        return success_k;
    }

    /**
     *  @brief Reports whether a key equivalent to @p wanted is present.
     *  @param[in] wanted Key to probe for.
     *  @return Whether the key is present. The probe takes each slot's lock and allocates nothing,
     *      so it never refuses.
     */
    template <typename comparable_key_type_>
    expected<bool> contains(comparable_key_type_ &&wanted) const noexcept {
        return probe_to_find_<const_slot_ref_t>(std::forward<comparable_key_type_>(wanted), no_op_t {});
    }

    /** Deleted: a reference into a slot is invalid the moment another thread erases it. */
    template <typename comparable_key_type_ = key_t const &>
    void at(comparable_key_type_ &&) = delete;

    /** Deleted: a snapshot of a table other threads are mutating is not a snapshot. */
    void begin() = delete;
    void end() = delete;

#pragma endregion Lookups

#pragma region Modifications

    /**
     *  @brief Inserts, or overwrites the value when the key is already present.
     *
     *  @par Statuses:
     *  - @c capacity_exhausted_k No slot along the probe sequence was free. A pinned table can
     *    genuinely fill up, so this reports rather than asserts.
     */
    template <typename convertible_key_type_, typename convertible_mapped_type_>
    constexpr status_t emplace(convertible_key_type_ &&key, convertible_mapped_type_ &&value) noexcept {
        static_assert(has_values_k, "a two-argument emplace stores a mapped value, which a set has no room for");
        return probe_to_upsert_(
            key,
            [&](slot_ref_t &unused_slot) noexcept {
                new (&unused_slot.key_ref()) key_t(std::forward<convertible_key_type_>(key));
                new (&unused_slot.value_ref()) mapped_storage_t(std::forward<convertible_mapped_type_>(value));
            },
            [&](slot_ref_t &equal_slot) noexcept {
                equal_slot.value_ref() = std::forward<convertible_mapped_type_>(value);
            });
    }

    /**
     *  @brief Inserts the key, doing nothing when an equal one is already present.
     *
     *  @par Statuses:
     *  - @c capacity_exhausted_k No slot along the sequence was free.
     */
    template <typename convertible_key_type_>
    constexpr status_t emplace(convertible_key_type_ &&key) noexcept {
        static_assert(!has_values_k, "a one-argument emplace names a key alone, which leaves a map's value unset");
        return probe_to_upsert_(
            key,
            [&](slot_ref_t &unused_slot) noexcept {
                new (&unused_slot.key_ref()) key_t(std::forward<convertible_key_type_>(key));
            },
            no_op_t {});
    }

    /**
     *  @brief Overwrites the value of an existing key, doing nothing when it is absent.
     *  @note Contention has no status of its own: a taken slot is waited on rather than refused.
     *
     *  @par Statuses:
     *  - @c key_not_found_k No equal key was there.
     */
    template <typename comparable_key_type_, typename convertible_mapped_type_>
    constexpr status_t update(comparable_key_type_ &&key, convertible_mapped_type_ &&new_value) noexcept {
        static_assert(has_values_k, "update() replaces the mapped value, which a set does not store");
        bool const found =
            probe_to_find_<slot_ref_t>(std::forward<comparable_key_type_>(key), [&](slot_ref_t const &slot) noexcept {
                slot.value_ref() = std::forward<convertible_mapped_type_>(new_value);
            });
        return found ? success_k : key_not_found_k;
    }

    /**
     *  @brief Leaves a tombstone rather than freeing the slot, so probe sequences stay intact.
     *  @note Contention has no status of its own: a taken slot is waited on rather than refused.
     *
     *  @par Statuses:
     *  - @c key_not_found_k No equal key was there.
     */
    template <typename comparable_key_type_>
    constexpr status_t erase(comparable_key_type_ &&key) noexcept {
        bool const found =
            probe_to_find_<slot_ref_t>(std::forward<comparable_key_type_>(key), [&](slot_ref_t const &slot) noexcept {
                if constexpr (destruct_keys_k) slot.key_ref().~key_t();
                if constexpr (destruct_values_k) slot.value_ref().~mapped_storage_t();
                slot.mark_deleted();
                atomic_post_add<atomic_reference_>(storage_.deleted_count, offset_t {1}, memory_order_release_k);
                atomic_post_sub<atomic_reference_>(storage_.populated_count, offset_t {1}, memory_order_release_k);
            });
        return found ? success_k : key_not_found_k;
    }

#pragma endregion Modifications

  private:
#pragma region Probes

    /**
     *  @brief Walks the probe sequence of @p wanted, invoking @p callback under the matching lock.
     *  @tparam slot_ref_type_ The mutable or read-only atomic reference, depending on the caller.
     *  @return Whether a match was found. A free slot ends the sequence, a tombstone continues it.
     */
    template <typename slot_ref_type_, typename comparable_key_type_, typename callback_type_>
    constexpr bool probe_to_find_(comparable_key_type_ &&wanted, callback_type_ &&callback) const noexcept {

        if (!storage_.slots_count) [[unlikely]]
            return false;

        offset_t const offset_mask = storage_.slots_count - 1;
        offset_t offset = hasher_(wanted) & offset_mask;
        slot_ref_type_ slot;
        for (offset_t probes = 0; probes != storage_.slots_count; ++probes, offset = (offset + 1) & offset_mask) {
            storage_.retarget_slot(slot, offset);
            slot.lock();
            // Only populated slots compare, since a key's equality may read uninitialized memory.
            bool const matched = slot.is_populated() && equals_(slot.key(), wanted);
            if (matched) callback(slot);
            bool const ends_run = matched || slot.is_free();
            slot.unlock();
            if (ends_run) return matched;
        }
        return false;
    }

    /**
     *  @brief Walks the probe sequence of @p wanted, building or overwriting the equal one.
     *
     *  The heap is never touched here, so the refusal names the exhausted probe rather than an
     *  allocation: a table saturated with tombstones needs a rehash, and no amount of free memory
     *  changes its answer.
     *
     *  Exactly one slot is locked at a time. A tombstone is walked past rather than held: probe
     *  order is monotone only modulo the slot count, so a thread carrying a lock across the wrap
     *  would meet its own bit and spin on itself, and two writers holding one tombstone each would
     *  deadlock on the other's. Tombstones are therefore reclaimed only by a rehash, which is what
     *  pinning already asks a caller to hand the storage back for.
     *
     *  @par Statuses:
     *  - @c capacity_exhausted_k No slot along the sequence was free.
     */
    template <typename comparable_key_type_, typename callback_unused_type_, typename callback_equal_type_>
    constexpr status_t probe_to_upsert_(comparable_key_type_ &&wanted, callback_unused_type_ &&call_unused,
                                        callback_equal_type_ &&call_equal) noexcept {

        if (!storage_.slots_count) [[unlikely]]
            return capacity_exhausted_k;

        offset_t const offset_mask = storage_.slots_count - 1;
        offset_t offset = hasher_(wanted) & offset_mask;
        slot_ref_t current;

        // Bounded by the table itself: a pinned table genuinely fills up, and spinning is the wrong
        // way to discover that - it hangs a thread, or a whole warp, with nothing to show.
        for (offset_t probes = 0; probes != storage_.slots_count; ++probes) {
            storage_.retarget_slot(current, offset);
            current.lock();

            if (current.is_populated()) {
                // We have found a filled slot and must check for match.
                if (equals_(current.key(), wanted)) {
                    call_equal(current);
                    current.unlock();
                    return success_k;
                }
                current.unlock();
            }
            else if (current.is_deleted()) { current.unlock(); }
            else {
                call_unused(current);
                current.mark_populated();
                // Under the lock and released, as `erase` subtracts: a relaxed post could land after the
                // unlock and let the eraser take the count through zero.
                atomic_post_add<atomic_reference_>(storage_.populated_count, offset_t {1}, memory_order_release_k);
                current.unlock();
                return success_k;
            }

            offset = (offset + 1) & offset_mask;
        }

        return capacity_exhausted_k;
    }

#pragma endregion Probes
};

#pragma endregion Atomic Table

#pragma region Aliases

template <typename key_type_, typename mapped_type_, typename hasher_type_ = default_hash_t,
          typename equals_type_ = equal_to_t, typename allocator_type_ = default_allocator_t,
          a_waiting_policy<std::uint64_t const *, std::uint64_t> waiting_policy_type_ = bare_waiting_policy_t,
          template <typename> class atomic_reference_ = atomic_ref>
using atomic_hash_map = atomic_hash_table<mapping<key_type_, mapped_type_>, hasher_type_, equals_type_, allocator_type_,
                                          waiting_policy_type_, atomic_reference_>;

template <typename key_type_, typename hasher_type_ = default_hash_t, typename equals_type_ = equal_to_t,
          typename allocator_type_ = default_allocator_t,
          a_waiting_policy<std::uint64_t const *, std::uint64_t> waiting_policy_type_ = bare_waiting_policy_t,
          template <typename> class atomic_reference_ = atomic_ref>
using atomic_hash_set =
    atomic_hash_table<key_type_, hasher_type_, equals_type_, allocator_type_, waiting_policy_type_, atomic_reference_>;

static_assert(a_tagged_collection<atomic_hash_set<std::uint64_t>> &&
                  a_tagged_collection<atomic_hash_map<std::uint64_t, double>>,
              "a pinned table names its element, its key and its shape like every other container");
static_assert(a_set_shaped_store<atomic_hash_set<std::uint64_t>> &&
                  a_map_shaped_store<atomic_hash_map<std::uint64_t, double>>,
              "the set and map aliases of one table must not resolve to the same shape");

#pragma endregion Aliases

} // namespace ashvardanian::smashtable
