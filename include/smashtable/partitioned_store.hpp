/**
 *  @file include/smashtable/partitioned_store.hpp
 *  @author Ash Vardanian
 *  @date October 16, 2022
 *  @brief Shards a transactional store across independently locked partitions, so writers touching
 *      different keys rarely contend.
 */
#pragma once
#include <cassert> // `assert`
#include <cstddef> // `std::size_t`
#include <cstdint> // `std::uint8_t`, `std::uint64_t`

#include <array>       // `std::array`
#include <bit>         // `std::countr_zero`
#include <type_traits> // `std::is_same`
#include <utility>     // `std::declval`, `std::exchange`

#include "smashtable/shared.hpp"

namespace ashvardanian::smashtable {

/** Moves the objects @p sequence_ names out of @p from into a fixed-size array. */
template <typename type_, std::size_t... sequence_>
constexpr std::array<type_, sizeof...(sequence_)> move_to_array(type_ *from,
                                                                std::index_sequence<sequence_...>) noexcept {
    return {{std::move(from[sequence_])...}};
}

/**
 *  @brief Builds a fixed-size array from @p generator, or nothing at all if any element refuses.
 *
 *  The generator hands back an @c expected per element, and a single failure destroys the prefix
 *  already built, so no half-populated array is ever observable. The scratch buffer the elements
 *  are assembled in is raw storage this function owns, so every element it constructs it also
 *  destroys - a moved-from element still has a destructor to run.
 */
template <typename type_, std::size_t count_, typename generator_type_>
inline expected<std::array<type_, count_>> generate_array_safely(generator_type_ &&generator) noexcept {
    alignas(type_) char raw_parts_mem[count_ * sizeof(type_)];
    type_ *raw_parts = reinterpret_cast<type_ *>(raw_parts_mem);
    for (std::size_t partition_index = 0; partition_index != count_; ++partition_index) {

        auto new_part = generator(partition_index);
        if (!new_part) {
            // The prefix goes back before the reason does, so no half-populated array is observable -
            // and the reason travels, because a default-constructed `expected` says only `unknown_k`.
            for (std::size_t destructed_index = 0; destructed_index != partition_index; ++destructed_index)
                raw_parts[destructed_index].~type_();
            return new_part.status();
        }
        new (raw_parts + partition_index) type_(std::move(*new_part));
    }

    std::array<type_, count_> moved = move_to_array(raw_parts, std::make_index_sequence<count_> {});
    for (std::size_t partition_index = 0; partition_index != count_; ++partition_index)
        raw_parts[partition_index].~type_();
    return moved;
}

/**
 *  @brief Hashes inputs to route them into separate sets, which can be concurrent, or have a
 *      separate state-full allocator attached.
 *
 *  Every partition is a member of one order, so a stamp means the same thing in each and sixteen
 *  partitions embed one order rather than sixteen. As many commits may be in flight as there are
 *  partitions to hold disjoint lock sets, and no more, which is what sizes it. The set owns that
 *  order, unless it was built into one it shares with other stores, which a @c transaction_group
 *  then commits under one stamp.
 *
 *  @tparam store_type_ Type of the wrapped store, like @c monotonic_store.
 *  @tparam hash_type_ Keys that compare equal must have the same hashes.
 *  @tparam shared_mutex_type_ Mutex type to use for partition locking, like @c std::shared_mutex.
 *  @tparam partitions_count_ Number of partitions to split the store into, default 16.
 *  @tparam order_type_ The commit order every partition is a member of, like @c basic_commit_order,
 *      whose reference also owns the partition epochs.
 *
 *  @warning Every callback runs with at least one partition lock held, and the mutex is not
 *      recursive, so a callback that calls back into this store - or into anything that eventually
 *      does - deadlocks against itself. Copy out what it needs and do the rest after it returns.
 *  @warning Moving a store leaves every open transaction pointing at the husk, whose partitions are
 *      empty and whose mutexes guard nothing, so commits land nowhere and report success. Move only
 *      a store no transaction is open on and no other thread is touching.
 *
 *  The walks that revise or erase a window hold every partition at once, while the enumerating and
 *  sampling walks hold one at a time, each saying which in its own docblock.
 */
template <typename store_type_, typename hash_type_ = hash<typename store_type_::identifier_t>,
          typename shared_mutex_type_ = spin_shared_mutex_t, std::size_t partitions_count_ = 16,
          typename order_type_ = basic_commit_order<partitions_count_>>
class partitioned_store {

  public:
    static constexpr std::size_t partitions_k = partitions_count_;
    using store_t = partitioned_store;
    using hash_t = hash_type_;
    using order_t = order_type_;
    static_assert(order_t::ring_k >= partitions_k, "as many commits may be in flight as there are partitions");
    using inner_store_t = typename rebound_order_of<store_type_, order_t>::type;
    using inner_transaction_t = typename inner_store_t::transaction_t;
    using mutex_t = shared_mutex_type_;
    using shared_lock_t = shared_lock<mutex_t>;
    using unique_lock_t = unique_lock<mutex_t>;

    /** One partition's lock, alone on its cache line so taking it does not invalidate the other
     *  partitions'. */
    struct alignas(cache_line_bytes_k) padded_mutex_t : mutex_t {};

    using mutexes_t = std::array<padded_mutex_t, partitions_k>;

    /** How many times each partition has been written, so a cached read can be told it is stale. */
    using epoch_t = std::size_t;

    /** One partition's write count, alone on its cache line for the same reason its lock is. */
    struct alignas(cache_line_bytes_k) padded_epoch_t {
        epoch_t writes = 0;
    };

    using epochs_t = std::array<padded_epoch_t, partitions_k>;

    /** A cursor's own copy of every partition's write count, which it alone reads and so needs no
     *  padding. */
    using epoch_counts_t = std::array<epoch_t, partitions_k>;
    using partitions_t = std::array<inner_store_t, partitions_k>;
    using partition_transactions_t = std::array<inner_transaction_t, partitions_k>;

    using value_t = typename inner_store_t::value_t;
    using value_type = value_t; // ? STL style
    using key_type = typename mapping_key_type_or_itself<value_t>::type;
    using mapped_type = typename mapped_value_type_or_void<value_t>::type;
    using is_associative = std::bool_constant<a_mapping<value_t>>;
    using is_transactional = std::true_type;

    /**
     *  @brief A reader takes and releases one partition's lock at a time, so it can catch a commit
     *      half-applied however the commit itself was written - unless what a reader sees is
     *      decided by a stamp rather than by what happens to be published when it looks.
     *
     *  A part in a shared order is stamped, and one stamp spans every partition of a commit: a
     *  reader that fixed its snapshot below that stamp sees none of the commit and one at or above
     *  it sees all of it, whatever order the partitions were written in. Such a part keeps its own
     *  promise whole. A part deciding visibility any other way is capped at @c read_committed_k,
     *  which is the weakest level named and so the floor a cap can reach.
     */
    static constexpr isolation_t isolation_k = partitions_k == 1 || a_store_in_a_shared_order<inner_store_t>
                                                   ? inner_store_t::isolation_k
                                                   : isolation_t::read_committed_k;

    // A cap this set computes must be a property of the part, never an accident of which concepts
    // bind: every `if constexpr` on `a_store_in_a_shared_order` has a clean `else`, so a concept
    // that stops binding drops `isolation_k` to `read_committed_k` and turns the one-stamp commit
    // off with no diagnostic. A transaction answering at a stamp is spelled apart from the shard
    // protocol's signature, so the two disagreeing means the cap is a wiring accident.
    static_assert(!(requires(typename inner_store_t::transaction_t const &part) {
        part.snapshot();
    } && inner_store_t::isolation_k != isolation_t::read_committed_k) || a_store_in_a_shared_order<inner_store_t>,
                  "a part answering at a stamp must be reachable through the shard protocol");

    using comparator_t = typename inner_store_t::comparator_t;
    using identifier_t = typename inner_store_t::identifier_t;
    using generation_t = typename inner_store_t::generation_t;

    // A part that records its reads must be the part this set marks partitions for.
    // `a_read_validating_store` is an atomic constraint over `isolation_k`, so moving or renaming
    // that member leaves it unsatisfied, not ill-formed. Ten of its uses here are an `if constexpr`
    // with no `else`, so going quiet stops every partition being marked, leaves the read set empty,
    // and lets a serializable part go on advertising a level nothing validates. Naming the member
    // the concept reads turns that silence into a hard error, since an absent member is ill-formed
    // here where it is merely unsatisfied inside the constraint.
    static_assert(std::is_same_v<decltype(inner_store_t::isolation_k), isolation_t const>,
                  "a part names its level `isolation_k`, which is the member `a_read_validating_store` reads");

    /** Whether the wrapped transaction decides and writes in two steps rather than one. */
    static constexpr bool inner_transaction_splits_commit_k = a_transaction_with_split_commit<inner_transaction_t>;

    /** Whether a partition answers reads at a stamp somebody else pinned, registering nothing
     *  itself. */
    static constexpr bool inner_reads_at_a_stamp_k =
        a_store_in_a_shared_order<inner_store_t> &&
        requires(inner_store_t const &store, generation_t stamp) { store.reader_at(stamp); };

    /** Whether a partition stages a window's writes invisibly and publishes them under a stamp it
     *  is handed, letting one stamp span every partition of a store-level window write. */
    static constexpr bool inner_publishes_under_a_stamp_k =
        a_store_in_a_shared_order<inner_store_t> &&
        requires(typename inner_store_t::publication_t &publication, commit_stamp_t stamp) {
            publication.publish_under(stamp);
            publication.prune_published();
        };

    /**
     *  @brief Whether an open transaction walks reads unrecorded, and records a window on demand,
     *      so a merged walk records only the handed-off prefix.
     *
     *  One gate over several methods, unlike the surfaces in @c shared.hpp: a cursor without the
     *  watches records nothing a commit can validate, so only the pair is the capability.
     */
    static constexpr bool inner_transaction_walks_unrecorded_k =
        requires(inner_transaction_t const &transaction, identifier_t const &key) {
            transaction.cursor();
            transaction.cursor_from(key);
            transaction.watch_range(key, key);
            transaction.watch_range_from(key);
            transaction.watch_range_up_to(key);
        };

    /** What an all-partition walk does with a partition that refuses. */
    enum class refusal_policy_t : std::uint8_t {

        /** The walk returns the first refusal, leaving every partition after it untouched. */
        stop_at_first_k,

        /** Every partition is attempted whatever its neighbours answered, and the last refusal is
         *  reported. */
        attempt_every_k,

        /** Every partition stages before one stamp publishes them all, so a refusal publishes
         *  nothing. */
        all_or_nothing_k,
    };

    /** What every store-level window write keeps, which one stamp across the partitions makes
     *  whole. */
    static constexpr refusal_policy_t window_writes_policy_k =
        inner_publishes_under_a_stamp_k ? refusal_policy_t::all_or_nothing_k : refusal_policy_t::attempt_every_k;

    /**
     *  @brief What a refusal from each all-partition method says about the partitions it skipped.
     *
     *  Two behaviours live under one type, and the returned status cannot tell them apart: under
     *  @c stop_at_first_k the partitions after the refusal are untouched, while under
     *  @c attempt_every_k every partition was attempted and an unknown subset applied. Naming the
     *  policy per method is what lets a caller — and a test — know which answer it just received.
     */
    static constexpr refusal_policy_t clear_policy_k = refusal_policy_t::stop_at_first_k;
    static constexpr refusal_policy_t reserve_policy_k = refusal_policy_t::stop_at_first_k;
    static constexpr refusal_policy_t erase_range_policy_k = window_writes_policy_k;
    static constexpr refusal_policy_t erase_from_policy_k = window_writes_policy_k;
    static constexpr refusal_policy_t erase_up_to_policy_k = window_writes_policy_k;
    static constexpr refusal_policy_t update_range_policy_k = window_writes_policy_k;

  private:
    /** Whether a scan over a set of partition indices stopped on a marked partition. */
    enum class marked_presence_t : std::uint8_t {

        /** Nothing was marked at or above where the scan started, so the walk is over. */
        none_marked_k,

        /** The scan stopped on the lowest marked partition at or above where it started. */
        one_marked_k,
    };

    /** Where a scan over a set of partition indices stopped. @c index is only meaningful once
     *  @c presence says a partition was found, which is why the two travel together rather than as
     *  an index with a reserved value. */
    struct marked_partition_t {

        /** Whether @c index names a partition at all. */
        marked_presence_t presence = marked_presence_t::none_marked_k;

        /** The marked partition, meaningful only under @c one_marked_k. */
        std::size_t index = 0;
    };

    /**
     *  @brief A bitset of partition indices sized to @c partitions_k rather than capped by it.
     *
     *  Iterating set bits rather than scanning every partition is the point: a transaction usually
     *  reaches one or two of them, and only those may be locked.
     */
    struct touched_partitions_t {
        static constexpr std::size_t bits_per_word_k = 64;
        static constexpr std::size_t words_k = (partitions_k + bits_per_word_k - 1) / bits_per_word_k;

        std::array<std::uint64_t, words_k> words {};

        /** Marks @p partition_index as reached. */
        void mark(std::size_t partition_index) noexcept {
            words[partition_index / bits_per_word_k] |= std::uint64_t {1} << (partition_index % bits_per_word_k);
        }

        /** Unmarks every partition. */
        void clear() noexcept { words.fill(0); }

        /** The lowest marked partition, when any of them is marked. */
        marked_partition_t first_marked() const noexcept { return scan_from_(0); }

        /** The lowest marked partition above @p partition_index, when there is one. */
        marked_partition_t next_marked(std::size_t partition_index) const noexcept {
            return scan_from_(partition_index + 1);
        }

      private:
        marked_partition_t scan_from_(std::size_t partition_index) const noexcept {
            for (std::size_t word_index = partition_index / bits_per_word_k; word_index < words_k; ++word_index) {
                std::uint64_t left = words[word_index];
                // Mask off the bits below where this scan starts, only in the word it starts in.
                if (word_index == partition_index / bits_per_word_k) {
                    std::size_t const bit = partition_index % bits_per_word_k;
                    left &= bit == 0 ? ~std::uint64_t {0} : ~std::uint64_t {0} << bit;
                }
                if (left)
                    return {marked_presence_t::one_marked_k,
                            word_index * bits_per_word_k + static_cast<std::size_t>(countr_zero(left))};
            }
            return {};
        }
    };

    /**
     *  @brief Whether a merged walk can hold one key per partition between its steps.
     *
     *  A walk answers in one order across sixteen independently ordered partitions, which it can
     *  only do by remembering the smallest key each one is offering. That remembering is a copy, so
     *  a key that can be copied neither by its constructor nor by its own @c copy cannot be walked
     *  in merged order - it can still be written, read by its own key, and enumerated in no
     *  particular order, none of which hold a key between two walk steps.
     */
    static constexpr bool identifier_survives_a_walk_k =
        std::is_copy_constructible_v<identifier_t> || a_type_with_copy_method<identifier_t>;

    /** Makes @p front a copy of the key of @p element, answering the refusal of a key that copies
     *  through its own @c copy, such as one owning the bytes of a string. */
    static status_t take_front_(identifier_t &front, value_t const &element) noexcept {
        if constexpr (std::is_copy_constructible_v<identifier_t>) {
            front = identifier_t(element);
            return success_k;
        }
        else {
            auto [copied, status] = copy_safely<identifier_t>(mapping_key_or_itself(element));
            if (failed(status)) return status;
            front = std::move(copied);
            return success_k;
        }
    }

    /**
     *  @brief Which partition owns @p comparable, hashing what it is handed rather than a copy.
     *
     *  A key that is already the identifier is hashed through the reference, so a move-only key
     *  reaches a partition at all and a heavy one is not duplicated per lookup. A comparable of
     *  some other type is converted first, since the hasher only promises to answer for the
     *  identifier and a differently-typed hash would send a lookup to the wrong partition.
     */
    template <typename comparable_type_>
    std::size_t bucket_(comparable_type_ const &comparable) const noexcept {
        auto const &key = mapping_key_or_itself(comparable);
        using key_t = std::remove_cvref_t<decltype(key)>;
        if constexpr (std::is_same_v<key_t, identifier_t>) return partition_of_(hasher_(key));
        else return partition_of_(hasher_(identifier_t(key)));
    }

    /** Picks a partition from the top hash bits, as a table inside one slots by the low bits. */
    template <typename hashed_type_>
    static constexpr std::size_t partition_of_(hashed_type_ const hashed) noexcept {
        if constexpr (partitions_k == 1) return 0;
        else return static_cast<std::size_t>(hashed / ((std::numeric_limits<hashed_type_>::max)() / partitions_k + 1));
    }

    /**
     *  @brief Holds every partition for its own lifetime, taking them in ascending index order.
     *
     *  Order is the whole of the deadlock argument: every caller wants all of them, and every
     *  caller asks in this same sequence, so two threads cannot each hold what the other is waiting
     *  for. Acquiring what is available and spinning for the rest has no such argument - two
     *  threads that win disjoint subsets wait on each other for good, since neither lets go.
     *
     *  @tparam lock_type_ Either @c unique_lock_t or @c shared_lock_t, naming which of the two the
     *      whole array is taken under.
     */
    template <typename lock_type_>
    class every_part_lock {
        static constexpr bool exclusive_k = std::is_same<lock_type_, unique_lock_t>();
        static_assert(exclusive_k || std::is_same<lock_type_, shared_lock_t>(),
                      "a lock is either exclusive or shared, and any other type would take the shared path");

        mutexes_t &mutexes_;

      public:
        explicit every_part_lock(mutexes_t &mutexes) noexcept : mutexes_(mutexes) {
            for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index) {
                if constexpr (exclusive_k) mutexes_[partition_index].lock();
                else mutexes_[partition_index].lock_shared();
            }
        }
        ~every_part_lock() noexcept {
            for (std::size_t partition_index = partitions_k; partition_index != 0; --partition_index) {
                if constexpr (exclusive_k) mutexes_[partition_index - 1].unlock();
                else mutexes_[partition_index - 1].unlock_shared();
            }
        }
        every_part_lock(every_part_lock const &) = delete;
        every_part_lock &operator=(every_part_lock const &) = delete;
    };

    /**
     *  @brief Records that a partition changed, ordered so its new contents become visible along
     *      with the count.
     *
     *  A cursor caches one key per partition between steps, so comparing counts tells it which to
     *  re-read without locking all sixteen each time.
     */
    static void note_written_(epoch_t &epoch) noexcept {
        // Indivisible: `for_all` counts a whole-store write after releasing every partition, where it
        // can interleave with a single-partition write counting under its own lock.
        atomic_post_add<order_t::template atomic_reference>(epoch, epoch_t {1}, memory_order_release_k);
    }

    /** The count a reader last saw, paired with whatever it read under it. */
    static epoch_t epoch_seen_(epoch_t const &epoch) noexcept {
        return typename order_t::template atomic_reference<epoch_t>(const_cast<epoch_t &>(epoch))
            .load(memory_order_acquire_k);
    }

    /**
     *  @brief Holds one partition exclusively, and records that it changed when the write is done.
     *
     *  Taking this rather than the bare mutex is what keeps the write count honest: a writer cannot
     *  forget to move it, because moving it is part of giving the lock back. A refused write moves
     *  it too, which costs a reader one re-probe and never costs it a key.
     */
    class writing_part_lock_t {
        mutex_t &mutex_;
        epoch_t &epoch_;

      public:
        writing_part_lock_t(mutex_t &mutex, epoch_t &epoch) noexcept : mutex_(mutex), epoch_(epoch) { mutex_.lock(); }
        ~writing_part_lock_t() noexcept {
            note_written_(epoch_);
            mutex_.unlock();
        }
        writing_part_lock_t(writing_part_lock_t const &) = delete;
        writing_part_lock_t &operator=(writing_part_lock_t const &) = delete;
    };

    /** How long an all-partition walk holds the partitions it visits. */
    enum class locking_policy_t : std::uint8_t {

        /** One partition is held while visited, then given back before the next is taken. */
        one_at_a_time_k,

        /** Every partition is held for the whole walk, so the visits are one write rather than
         *  many. */
        all_at_once_k,
    };

    /** Visits every partition index ascending, reporting refusals as @p refusal_ says to. */
    template <refusal_policy_t refusal_, typename step_type_>
    static status_t for_all_indices_(step_type_ &&step) noexcept {
        status_t status = success_k;
        for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index) {
            status_t const one = step(partition_index);
            if (!failed(one)) continue;
            if constexpr (refusal_ == refusal_policy_t::stop_at_first_k) return one;
            else status = one;
        }
        return status;
    }

    /**
     *  @brief Runs @p callable over every partition, under @p locking_, reporting refusals under
     *      @p refusal_.
     *
     *  Ascending order either way, blocking. Taking whichever partitions happen to be free and
     *  retrying the rest reads as politer, but it shares no order with @c every_part_lock, and two
     *  all-partition operations without a common order are two operations that can wait on each
     *  other for good.
     */
    template <typename lock_type_, locking_policy_t locking_, refusal_policy_t refusal_, typename partitions_type_,
              typename mutexes_type_, typename callable_type_>
    status_t for_all(partitions_type_ &parts, mutexes_type_ &mutexes, callable_type_ &&callable) noexcept {
        constexpr bool writing_k = std::is_same<lock_type_, unique_lock_t>();
        if constexpr (locking_ == locking_policy_t::all_at_once_k) {
            status_t answered = success_k;
            {
                every_part_lock<lock_type_> _ {mutexes};
                answered = for_all_indices_<refusal_>(
                    [&](std::size_t partition_index) noexcept { return callable(parts[partition_index]); });
            }
            // Counted after the whole hold rather than per partition, since nothing may read a front
            // while every partition is held anyway.
            if constexpr (writing_k)
                for (padded_epoch_t &epoch : epochs_) note_written_(epoch.writes);
            return answered;
        }
        else
            return for_all_indices_<refusal_>([&](std::size_t partition_index) noexcept {
                if constexpr (writing_k) {
                    writing_part_lock_t lock {mutexes[partition_index], epochs_[partition_index].writes};
                    return callable(parts[partition_index]);
                }
                else {
                    lock_type_ lock {mutexes[partition_index]};
                    return callable(parts[partition_index]);
                }
            });
    }

    /**
     *  @brief Stages @p stage in each partition's publication, then publishes all under one stamp.
     *
     *  Every partition is held exclusively from the first staging to the last prune, and the stamp
     *  is drawn only once all of them staged, so a snapshot either names that stamp and sees the
     *  write in every partition or does not and sees it in none. A refusal while staging drops what
     *  every partition filed and publishes nothing. At @c strict_serializable_k the call waits for
     *  its own publication after releasing the partitions, as a sharded commit does.
     */
    template <typename stage_type_>
    status_t publish_every_part_(stage_type_ &&stage) noexcept
        requires inner_publishes_under_a_stamp_k
    {
        using publication_t = typename inner_store_t::publication_t;
        status_t published = success_k;
        std::size_t staged = 0;
        commit_stamp_t stamp {};
        {
            every_part_lock<unique_lock_t> _ {mutexes_};
            // Declared inside the hold, so a refusal's publications roll back before the partitions go.
            auto [opened, opened_status] = generate_array_safely<publication_t, partitions_k>(
                [&](std::size_t partition_index) { return partitions_[partition_index].publication(); });
            published = opened_status;
            for (std::size_t partition_index = 0; succeeded(published) && partition_index != partitions_k;
                 ++partition_index) {
                published = stage(opened[partition_index]);
                staged += opened[partition_index].staged_count();
            }
            if (succeeded(published) && staged != 0) {
                typename order_t::commit_in_flight_t in_flight;
                order_->begin_commit(in_flight);
                for (publication_t &part : opened) part.publish_under(in_flight.stamp());
                order_->end_commit(in_flight);
                for (publication_t &part : opened) part.prune_published();
                stamp = in_flight.stamp();
            }
        }
        for (padded_epoch_t &epoch : epochs_) note_written_(epoch.writes);
        if constexpr (at_least(isolation_k, isolation_t::strict_serializable_k))
            if (succeeded(published) && staged != 0) order_->await_published(stamp);
        return published;
    }

    /** Whether a partition still has a key to contribute to a merged walk. */
    enum class front_state_t : std::uint8_t {

        /** Every key this partition holds has already been handed to the step. */
        exhausted_k,

        /** The partition's smallest unvisited key is waiting in the front. */
        holds_a_key_k,
    };

    /** One key per partition, the smallest each has left to contribute. */
    using fronts_t = std::array<identifier_t, partitions_k>;

    /** Whether each of those fronts holds anything. */
    using front_states_t = std::array<front_state_t, partitions_k>;

    /** Which partition's front is the smallest, when any of them still holds one. */
    static marked_partition_t smallest_front_(comparator_t const &comparator, fronts_t const &fronts,
                                              front_states_t const &states) noexcept {
        marked_partition_t smallest;
        for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index) {
            if (states[partition_index] != front_state_t::holds_a_key_k) continue;
            if (smallest.presence == marked_presence_t::one_marked_k &&
                !comparator(fronts[partition_index], fronts[smallest.index]))
                continue;
            smallest = {marked_presence_t::one_marked_k, partition_index};
        }
        return smallest;
    }

    /**
     *  @brief Walks the merged order of every partition, smallest key first, until @p step halts.
     *
     *  A front per partition, refilled from that partition's own successor once its key is
     *  consumed. Where the walk begins is @p seed_front's business alone, which lets one walk
     *  answer a bound, a range and an ordinal without knowing which of them it serves.
     *
     *  Static, so a transaction drives it over its own array of partition transactions rather than
     *  needing a second copy written against those.
     *
     *  @param[in] seed_front Fills one partition's front with the key that partition contributes.
     *  @param[in] step Receives the partition index and the key, and says whether to carry on.
     *  @warning Every partition must already be held for the length of the walk, and @p step runs
     *      under all of them - so a step reaching back into this store deadlocks against a mutex
     *      that does not recurse.
     *
     *  What @p seed_front and @p step could not do is theirs to report, and neither answers here.
     *
     *  @par Statuses:
     *  - Any status a key's @c copy or a partition's @c upper_bound returns passes through
     *    unchanged, as recording a validated read allocates and a walk can fail early.
     */
    template <typename parts_type_, typename seed_type_, typename step_type_>
    static status_t walk_merged_(comparator_t const &comparator, parts_type_ &parts, seed_type_ &&seed_front,
                                 step_type_ &&step) noexcept {
        static_assert(identifier_survives_a_walk_k,
                      "a merged walk remembers one key per partition, so the identifier must be copyable");

        fronts_t fronts;
        front_states_t states {};
        status_t walked = success_k;

        // A partition whose front was lost would have its keys skipped, so the walk stops there
        status_t kept = success_k;
        for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index)
            seed_front(partition_index, [&](value_t const &element) noexcept {
                kept = first_failure(kept, take_front_(fronts[partition_index], element));
                states[partition_index] = front_state_t::holds_a_key_k;
            });

        while (succeeded(kept)) {
            marked_partition_t const smallest = smallest_front_(comparator, fronts, states);
            if (smallest.presence != marked_presence_t::one_marked_k) return walked;
            if (step(smallest.index, fronts[smallest.index]) == walk_control_t::halt_k) return walked;

            // The bound outlives the front it came from, since refilling the front is what overwrites it.
            identifier_t const consumed = std::move(fronts[smallest.index]);
            states[smallest.index] = front_state_t::exhausted_k;
            walked =
                first_failure(walked, parts[smallest.index].upper_bound(consumed, [&](value_t const &element) noexcept {
                    kept = first_failure(kept, take_front_(fronts[smallest.index], element));
                    states[smallest.index] = front_state_t::holds_a_key_k;
                }));
        }
        return first_failure(walked, kept);
    }

    /**
     *  @brief Seeds every front with the smallest key its partition holds, for a walk with no lower
     *      bound at all.
     *
     *  A store that names its smallest member answers straight away. One that does not, but counts
     *  its members, reaches the same key through its zeroth ordinal - which is why an ordinal walk
     *  works at all over a core that keeps subtree counts and nothing else.
     */
    auto seed_from_the_start_() const noexcept
        requires a_store_with_a_merged_walk<inner_store_t>
    {
        return [this](std::size_t partition_index, auto &&fill) noexcept {
            // Only one of these exists on a given inner store, so the other branch has to be discarded
            // rather than merely unevaluated - a ternary would instantiate both.
            if constexpr (a_store_with_smallest<inner_store_t>) {
                [[maybe_unused]] status_t const seeded = partitions_[partition_index].smallest(fill, no_op_t {});
            }
            else { [[maybe_unused]] status_t const seeded = partitions_[partition_index].select(0, fill, no_op_t {}); }
        };
    }

    /**
     *  @brief Hands @p callback_found the first merged key, wherever @p seed_front starts the walk.
     *
     *  Every partition is taken once, for the one answer, so the bound is read against a single
     *  moment rather than against sixteen. Under the held locks the winning key cannot be erased
     *  between being chosen and being read, which is what leaves this with no retry to make.
     */
    template <typename parts_type_, typename mutexes_type_, typename seed_type_, typename callback_found_type_,
              typename callback_missing_type_>
    static status_t first_merged_(comparator_t const &comparator, parts_type_ &parts, mutexes_type_ &mutexes,
                                  seed_type_ &&seed_front, callback_found_type_ &&callback_found,
                                  callback_missing_type_ &&callback_missing) noexcept {

        every_part_lock<shared_lock_t> _ {mutexes};
        bool delivered = false;
        status_t answered = success_k;
        status_t const walked = walk_merged_(
            comparator, parts, seed_front, [&](std::size_t partition_index, identifier_t const &key) noexcept {
                answered = parts[partition_index].find(key, callback_found, no_op_t {});
                delivered = true;
                return walk_control_t::halt_k;
            });
        if (!delivered) callback_missing();
        return first_failure(walked, answered);
    }

    /**
     *  @brief Hands @p callback, in merged order, every member from the fronts @p seed_front opens
     *      up to @p upper, excluded, or to the last member where @p upper is @c unbounded.
     *  @param[in] seed_front Opens one partition's front, as <tt>seed_front(part, fill)</tt>, and answers
     *      what that read reported.
     *  @warning Every partition must already be held, as @c walk_merged_ requires.
     *
     *  @par Statuses:
     *  - Any status @p seed_front, a partition's @c find or the merged walk returns passes through
     *    unchanged, the first one met.
     */
    template <typename parts_type_, typename seed_type_, typename upper_type_, typename callback_type_>
    static status_t range_merged_(comparator_t const &comparator, parts_type_ &parts, seed_type_ &&seed_front,
                                  upper_type_ const &upper, callback_type_ &callback) noexcept {
        status_t reached = success_k;
        status_t const walked = walk_merged_(
            comparator, parts,
            [&](std::size_t partition_index, auto &&fill) noexcept {
                reached = first_failure(reached, seed_front(parts[partition_index], fill));
            },
            [&](std::size_t partition_index, identifier_t const &key) noexcept {
                if constexpr (!std::same_as<upper_type_, unbounded_t>)
                    if (!comparator(key, upper)) return walk_control_t::halt_k;
                walk_control_t control = walk_control_t::resume_k;
                reached = first_failure(
                    reached, parts[partition_index].find(
                                 key, [&](value_t const &element) noexcept { control = hand_over(callback, element); },
                                 no_op_t {}));
                return control;
            });
        return first_failure(reached, walked);
    }

    /**
     *  @brief Hands @p callback, in descending merged order, every member of ( @p until, @p from ].
     *
     *  A front per partition, as @c walk_merged_ keeps, holding the greatest key that partition has
     *  left. Each front is filled through the partition's own descending @c range, which a refill
     *  asks from the key just consumed, taking the first key strictly below it.
     *
     *  @warning Every partition must already be held, as @c walk_merged_ requires.
     *
     *  @par Statuses:
     *  - Any status a key's @c copy, a partition's descending @c range or its @c find returns
     *    passes through unchanged, the first one met.
     */
    template <typename parts_type_, typename from_type_, typename until_type_, typename callback_type_>
    static status_t range_merged_down_(comparator_t const &comparator, parts_type_ &parts, from_type_ const &from,
                                       until_type_ const &until, callback_type_ &callback) noexcept {
        static_assert(identifier_survives_a_walk_k,
                      "a merged walk remembers one key per partition, so the identifier must be copyable");

        fronts_t fronts;
        front_states_t states {};
        status_t walked = success_k;
        status_t kept = success_k;
        auto const fill_front = [&](std::size_t partition_index, auto const &bound, auto const &admits) noexcept {
            states[partition_index] = front_state_t::exhausted_k;
            walked =
                first_failure(walked, parts[partition_index].range(
                                          bound, until,
                                          [&](value_t const &element) noexcept {
                                              if (!admits(mapping_key_or_itself<value_t>(element)))
                                                  return walk_control_t::resume_k;
                                              kept = first_failure(kept, take_front_(fronts[partition_index], element));
                                              states[partition_index] = front_state_t::holds_a_key_k;
                                              return walk_control_t::halt_k;
                                          },
                                          descending));
        };
        for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index)
            fill_front(partition_index, from, [](identifier_t const &) noexcept { return true; });

        while (succeeded(kept)) {
            marked_partition_t largest;
            for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index) {
                if (states[partition_index] != front_state_t::holds_a_key_k) continue;
                if (largest.presence == marked_presence_t::one_marked_k &&
                    !comparator(fronts[largest.index], fronts[partition_index]))
                    continue;
                largest = {marked_presence_t::one_marked_k, partition_index};
            }
            if (largest.presence != marked_presence_t::one_marked_k) break;

            walk_control_t control = walk_control_t::resume_k;
            walked = first_failure(
                walked,
                parts[largest.index].find(
                    fronts[largest.index],
                    [&](value_t const &element) noexcept { control = hand_over(callback, element); }, no_op_t {}));
            if (control == walk_control_t::halt_k) break;
            identifier_t const consumed = std::move(fronts[largest.index]);
            fill_front(largest.index, consumed,
                       [&](identifier_t const &key) noexcept { return comparator(key, consumed); });
        }
        return first_failure(walked, kept);
    }

  public:
    /**
     *  @brief A resumable walk of the merged order that holds no lock between its steps.
     *
     *  The position is held by value rather than as an iterator, which is what makes erasing the
     *  key the cursor stands on harmless: the next step asks for the first key at or after it and
     *  is answered by the successor. Each partition's smallest unvisited key is cached beside the
     *  write count it was read under, so a step re-probes only the partitions somebody has written
     *  since - none of them, in a store nobody is writing, which is where the cost goes from
     *  sixteen probes per element to one.
     *
     *  What it promises: no key is handed over twice, nothing fails, and every key present for the
     *  whole walk is handed over exactly once. A key inserted ahead of the cursor is seen, because
     *  the insert moved the count its partition's front was cached under. A key inserted behind it
     *  is missed, which is what walking without holding the store means.
     */
    class ordered_cursor_t {
        static_assert(std::is_copy_constructible_v<identifier_t>,
                      "a cursor remembers one key per partition and never fails, so the identifier must be copyable");

        friend class partitioned_store;

        partitioned_store const *store_ {nullptr};

        /** Each partition's smallest key not yet handed over. */
        fronts_t fronts_;

        /** Whether each of those fronts holds anything. */
        front_states_t states_ {};

        /** The write count each front was read under, which is what dates it. */
        epoch_counts_t seen_epochs_ {};

        /** The bound every step is taken from - the one given, then the last key handed over. */
        identifier_t position_;

        /** Where the next step begins, not the same question before and after the first. */
        cursor_seed_t seed_ {cursor_seed_t::the_smallest_k};

        /** The key the walk stops before, meaningful only under @c up_to_the_bound_k. */
        identifier_t bound_;
        cursor_limit_t limit_ {cursor_limit_t::the_whole_keyspace_k};

        /** Latched by the step that reaches the bound, so later steps skip the re-probe. */
        cursor_reach_t reach_ {cursor_reach_t::walking_k};

        /** Begins at the least key of the merged order. Every front settles here rather than on the
         *  first step, so @c exhausted answers about the store rather than about whether anybody
         *  has asked yet. */
        explicit ordered_cursor_t(partitioned_store const &store) noexcept
            : store_(&store), seed_(cursor_seed_t::the_smallest_k) {
            seed_every_front_();
        }

        /** Begins at the first member ordered at or after @p from. The bound is taken before the
         *  fronts settle, because each is read against it. */
        explicit ordered_cursor_t(partitioned_store const &store, identifier_t from) noexcept
            : store_(&store), position_(std::move(from)), seed_(cursor_seed_t::the_given_bound_k) {
            seed_every_front_();
        }

        /** Reads one partition's front at the seed this cursor is standing on. */
        void seed_one_front_(std::size_t partition_index, epoch_t written) noexcept {
            states_[partition_index] = front_state_t::exhausted_k;
            shared_lock_t _ {store_->mutexes_[partition_index]};
            auto fill = [&](value_t const &element) noexcept {
                fronts_[partition_index] = identifier_t(element);
                states_[partition_index] = front_state_t::holds_a_key_k;
            };
            inner_store_t const &part = store_->partitions_[partition_index];
            switch (seed_) {
            case cursor_seed_t::the_smallest_k: store_->seed_from_the_start_()(partition_index, fill); break;
            case cursor_seed_t::the_given_bound_k: {
                [[maybe_unused]] status_t const seeded = part.lower_bound(position_, fill, no_op_t {});
                break;
            }
            case cursor_seed_t::past_the_last_k: {
                [[maybe_unused]] status_t const seeded = part.upper_bound(position_, fill, no_op_t {});
                break;
            }
            }
            seen_epochs_[partition_index] = written;
        }

        /** Reads every partition's front, which is how a cursor starts knowing anything. */
        void seed_every_front_() noexcept {
            for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index)
                seed_one_front_(partition_index, epoch_seen_(store_->epochs_[partition_index].writes));
        }

        /**
         *  @brief Re-reads the front of every partition written since it was last looked at.
         *
         *  A front is only stale if somebody wrote its partition, and the constructor has already
         *  read every one of them - so an unchanged count means the cached key still stands.
         */
        void refresh_stale_fronts_() noexcept {
            for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index) {
                epoch_t const written = epoch_seen_(store_->epochs_[partition_index].writes);
                if (written == seen_epochs_[partition_index]) continue;
                seed_one_front_(partition_index, written);
            }
        }

      public:
        /** Default-constructs an empty @c ordered_cursor_t. */
        ordered_cursor_t() noexcept = default;

        /** Whether every partition is spent, so the walk has nothing left to hand over. */
        [[nodiscard]] bool exhausted() const noexcept {
            if (reach_ == cursor_reach_t::spent_k) return true;
            for (front_state_t state : states_)
                if (state == front_state_t::holds_a_key_k) return false;
            return true;
        }

        /**
         *  @brief Hands @p callback_found the next merged-order key, or reports the walk is over.
         *
         *  One partition is held while its key is read, and none between calls - so a walk may be
         *  suspended anywhere without holding the store, but @p callback_found itself runs under
         *  that one partition's lock and must not write to it.
         */
        template <typename callback_found_type_ = no_op_t, typename callback_missing_type_ = no_op_t>
        void next(callback_found_type_ &&callback_found, callback_missing_type_ &&callback_missing = {}) noexcept {
            while (true) {
                refresh_stale_fronts_();
                marked_partition_t const smallest = smallest_front_(store_->comparator_, fronts_, states_);
                if (smallest.presence != marked_presence_t::one_marked_k) {
                    callback_missing();
                    return;
                }

                identifier_t const chosen = fronts_[smallest.index];
                // The least remaining key is at or past the bound, so nothing below it can follow.
                if (limit_ == cursor_limit_t::up_to_the_bound_k && !store_->comparator_(chosen, bound_)) {
                    reach_ = cursor_reach_t::spent_k;
                    callback_missing();
                    return;
                }
                bool delivered = false;
                {
                    // One hold covers handing the key over and refilling the front behind it, so a step
                    // over a store nobody is writing costs exactly one partition acquisition.
                    shared_lock_t _ {store_->mutexes_[smallest.index]};
                    inner_store_t const &part = store_->partitions_[smallest.index];

                    // Inclusive, so a key erased since it was cached is answered by its successor rather
                    // than by a miss - the same probe covers both, and neither needs a second pass.
                    [[maybe_unused]] status_t const bounded = part.lower_bound(
                        chosen,
                        [&](value_t const &element) noexcept {
                            identifier_t landed(element);
                            fronts_[smallest.index] = landed;
                            if (store_->comparator_(chosen, landed)) return;
                            callback_found(element);
                            position_ = std::move(landed);
                            delivered = true;
                        },
                        [&]() noexcept { states_[smallest.index] = front_state_t::exhausted_k; });
                    seen_epochs_[smallest.index] = epoch_seen_(store_->epochs_[smallest.index].writes);

                    if (delivered) {
                        states_[smallest.index] = front_state_t::exhausted_k;
                        [[maybe_unused]] status_t const refilled = part.upper_bound(
                            position_,
                            [&](value_t const &element) noexcept {
                                fronts_[smallest.index] = identifier_t(element);
                                states_[smallest.index] = front_state_t::holds_a_key_k;
                            },
                            no_op_t {});
                    }
                }

                if (!delivered) continue; // The front rose or emptied; whichever it was, retry the minimum.
                seed_ = cursor_seed_t::past_the_last_k;
                return;
            }
        }
    };

    /** A walk of every member in ascending order, resumable and holding no lock between steps. */
    [[nodiscard]] ordered_cursor_t cursor() const noexcept
        requires a_store_with_both_bounds<inner_store_t> && (a_store_with_a_merged_walk<inner_store_t>)
    {
        return ordered_cursor_t {*this};
    }

    /** The same walk, begun at the first member ordered at or after @p from. */
    [[nodiscard]] ordered_cursor_t cursor_from(identifier_t from) const noexcept
        requires a_store_with_both_bounds<inner_store_t>
    {
        return ordered_cursor_t {*this, std::move(from)};
    }

    /** The same walk, stopping before @p upper. */
    [[nodiscard]] ordered_cursor_t cursor_up_to(identifier_t upper) const noexcept
        requires a_store_with_both_bounds<inner_store_t> && (a_store_with_a_merged_walk<inner_store_t>)
    {
        ordered_cursor_t walking {*this};
        walking.bound_ = std::move(upper);
        walking.limit_ = cursor_limit_t::up_to_the_bound_k;
        return walking;
    }

    /** The same walk over [ @p from, @p upper ). */
    [[nodiscard]] ordered_cursor_t cursor_range(identifier_t from, identifier_t upper) const noexcept
        requires a_store_with_both_bounds<inner_store_t>
    {
        ordered_cursor_t walking {*this, std::move(from)};
        walking.bound_ = std::move(upper);
        walking.limit_ = cursor_limit_t::up_to_the_bound_k;
        return walking;
    }

  private:
    /** Every partition read at one stamp, each as a reader built on the spot and registering
     *  nothing. */
    struct partitions_at_t {
        partitions_t const &partitions;
        generation_t stamp;

        /** A reader of partition @p partition_index at the pinned stamp. */
        [[nodiscard]] auto operator[](std::size_t partition_index) const noexcept {
            return partitions[partition_index].reader_at(stamp);
        }
    };

  public:
    /**
     *  @brief A read-only view of all partitions at one stamp that records and settles nothing.
     *
     *  One claim on the shared order pins the stamp for every partition, and each read asks the
     *  partition owning its key at that stamp. No read writes to the reader, so any number of
     *  threads may read through one reader at once with no lock of their own; the partition locks
     *  every read already takes shared are what keep a writer out of the partition being read.
     *
     *  @section partitioned_store_reader_costs Costs
     *
     *  Opening counts a snapshot into a bucket of the order, and closing takes it back out. A point
     *  read takes one partition's lock shared, which uncontended is one compare-exchange to acquire
     *  and one subtraction to release; a range read takes every partition shared, ascending, for
     *  the length of its walk, as @c range does. Neither touches the order, marks a partition,
     *  allocates or validates anything.
     *
     *  The claim holds the low-water mark at or below the stamp, so no partition prunes a version
     *  published after it while the reader is open: retention grows by one entry per commit to a
     *  key for as long as the reader lives, and commits pay for it in longer version runs to step
     *  over and validate. Closing gives nothing back at once - a key's tail goes on the next commit
     *  touching it, or on @c vacuum. A transaction adopting the stamp takes a claim of its own
     *  beside this one.
     */
    class reader_t {
        friend class partitioned_store;

        /** The shard set every read is answered from, null in a moved-from reader. */
        partitioned_store const *store_ {nullptr};

        /** The one claim pinning the stamp for every partition. */
        mutable typename order_t::snapshot_claim_t claim_ {};

        /** The stamp every read is answered at. */
        generation_t snapshot_ {0};

        explicit reader_t(partitioned_store const &store) noexcept
            : store_(&store), snapshot_(store.order_->take_snapshot(claim_)) {}

        /** A reader at @p stamp, registering nothing, as another claim on the order pins it. */
        reader_t(partitioned_store const &store, generation_t stamp) noexcept : store_(&store), snapshot_(stamp) {}

      public:
        reader_t(reader_t &&other) noexcept
            : store_(std::exchange(other.store_, nullptr)), claim_(std::move(other.claim_)),
              snapshot_(other.snapshot_) {}

        reader_t &operator=(reader_t &&other) noexcept {
            if (this == &other) return *this;
            store_ = std::exchange(other.store_, nullptr);
            claim_ = std::move(other.claim_);
            snapshot_ = other.snapshot_;
            return *this;
        }

        reader_t(reader_t const &) = delete;
        reader_t &operator=(reader_t const &) = delete;

        /** The stamp every read through this reader is answered at. */
        [[nodiscard]] generation_t snapshot() const noexcept { return snapshot_; }

        /** Finds the member equal to @p comparable at this reader's stamp, under its partition's
         *  shared lock. */
        template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
                  typename callback_missing_type_ = no_op_t>
        status_t find(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                      callback_missing_type_ &&callback_missing = {}) const noexcept {
            std::size_t const partition_index = store_->bucket_(comparable);
            shared_lock_t _ {store_->mutexes_[partition_index]};
            return store_->partitions_[partition_index].reader_at(snapshot_).find(
                std::forward<comparable_type_>(comparable), std::forward<callback_found_type_>(callback_found),
                std::forward<callback_missing_type_>(callback_missing));
        }

        /**
         *  @brief Hands @p callback every member of [ @p lower, @p upper ) at this reader's stamp,
         *      in merged order.
         *  @note A callback answering @c walk_control_t stops the walk where it says to.
         *  @warning Every partition is held shared for the walk, and @p callback runs under each.
         */
        template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
                  typename callback_type_ = no_op_t>
        status_t range(lower_type_ &&lower, upper_type_ &&upper, callback_type_ &&callback) const noexcept
            requires a_store_with_range<inner_store_t>
        {
            every_part_lock<shared_lock_t> _ {store_->mutexes_};
            partitions_at_t const parts {store_->partitions_, snapshot_};
            return range_merged_(
                store_->comparator_, parts,
                [&](auto const &part, auto &&fill) noexcept { return part.lower_bound(lower, fill, no_op_t {}); },
                upper, callback);
        }

        /**
         *  @brief Hands @p callback every member at or after @p lower at this reader's stamp,
         *      with no upper end, in merged order.
         *  @note A callback answering @c walk_control_t stops the walk where it says to.
         *  @warning Every partition is held shared for the walk, and @p callback runs under each.
         */
        template <typename lower_type_ = identifier_t, typename callback_type_ = no_op_t>
        status_t range_from(lower_type_ &&lower, callback_type_ &&callback) const noexcept
            requires a_store_with_range<inner_store_t>
        {
            every_part_lock<shared_lock_t> _ {store_->mutexes_};
            partitions_at_t const parts {store_->partitions_, snapshot_};
            return range_merged_(
                store_->comparator_, parts,
                [&](auto const &part, auto &&fill) noexcept { return part.lower_bound(lower, fill, no_op_t {}); },
                unbounded, callback);
        }

        /**
         *  @brief Hands @p callback every member of ( @p until, @p from ] at this reader's stamp,
         *      greatest first, in merged order. Either bound may be @c unbounded.
         *  @note A callback answering @c walk_control_t stops the walk where it says to.
         *  @warning Every partition is held shared for the walk, and @p callback runs under each.
         */
        template <typename from_type_ = identifier_t, typename until_type_ = identifier_t,
                  typename callback_type_ = no_op_t>
        status_t range(from_type_ const &from, until_type_ const &until, callback_type_ &&callback,
                       descending_t) const noexcept
            requires a_store_with_descending_range<inner_store_t>
        {
            every_part_lock<shared_lock_t> _ {store_->mutexes_};
            partitions_at_t const parts {store_->partitions_, snapshot_};
            return range_merged_down_(store_->comparator_, parts, from, until, callback);
        }

        /**
         *  @brief Hands @p callback every version still held that was committed above @p stamp
         *      and at or below this reader's stamp, as a partition's own reader hands them over.
         *  @note A callback answering @c walk_control_t stops the walk where it says to.
         *  @warning One partition at a time is held shared, and @p callback runs under it.
         *
         *  Partition by partition, and inside one by key and then by stamp, so the versions of one
         *  key still arrive together, oldest first. Misses nothing while @p stamp is at or above
         *  @c low_water_mark, as each partition's own walk does.
         */
        template <typename callback_type_ = no_op_t>
        status_t for_each_version_after(generation_t stamp, callback_type_ &&callback) const noexcept
            requires a_store_with_range<inner_store_t>
        {
            static_assert(
                is_safe_callback_for<callback_type_, identifier_t const &, generation_t, presence_t, value_t const &>,
                "the callback runs in noexcept code, so it takes key, stamp, presence and value and never throws");
            walk_control_t control = walk_control_t::resume_k;
            status_t walked = success_k;
            for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index) {
                shared_lock_t _ {store_->mutexes_[partition_index]};
                walked = first_failure(
                    walked, store_->partitions_[partition_index].reader_at(snapshot_).for_each_version_after(
                                stamp, [&](identifier_t const &key, generation_t committed, presence_t presence,
                                           value_t const &value) noexcept {
                                    control = hand_over(callback, key, committed, presence, value);
                                    return control;
                                }));
                if (control == walk_control_t::halt_k) break;
            }
            return walked;
        }
    };

    /** A transaction spanning every partition, taking each partition's lock only for the
     *  calls that reach it. */
    class transaction_t {
        friend class partitioned_store;

        /** The shard set this transaction reaches through, held by pointer rather than reference. A
         *  reference member deletes the defaulted move assignment, and a transaction that moves but
         *  cannot be move-assigned is one no container can hold. */
        partitioned_store *store_ {nullptr};

        /** One inner transaction per partition, opened on one snapshot and generation where
         *  @c a_store_in_a_shared_order<inner_store_t>, and otherwise each under its own lock at
         *  its own moment. */
        partition_transactions_t partitions_;

        /**
         *  @brief Which partitions this transaction reached, by write or by read, so an untouched
         *      one is never locked.
         *
         *  A partition read but not written is marked too, since a part nothing marked is a part
         *  the commit never asks. One bit each, in as many words as @c partitions_k needs, and the
         *  walks below visit only the bits that are set - a transaction touching two of a hundred
         *  pays for two. @c mutable because a read marks it and a read is @c const.
         */
        mutable touched_partitions_t touched_ {};

        /**
         *  @brief Whether this transaction's writes are sitting in their partitions, invisible.
         *
         *  Carried here rather than read off a partition, because a partition this transaction
         *  never reached is still @c pending_k - so a write landing in one after @c stage would be
         *  taken, and the commit would then meet a marked partition that was never staged.
         */
        staging_t staging_ {staging_t::pending_k};

        /** The one claim on the snapshot every partition of this transaction reads at. A part
         *  registers nothing of its own, so the order counts this transaction once rather than once
         *  per partition, and the low-water mark answers for all of them together. */
        SMASHTABLE_NO_UNIQUE_ADDRESS_ mutable typename order_t::snapshot_claim_t claim_ {};

        /** The stamp this transaction's own commit published, which it may not read below. Zero
         *  whenever this transaction is already reading at or above whatever it committed. */
        mutable generation_t unsettled_stamp_ {0};

        /** The stamp this transaction's last successful commit published under, zero before its
         *  first. */
        generation_t committed_stamp_ {0};
        static_assert(std::is_nothrow_move_constructible<inner_transaction_t>(),
                      "moves relocate every partition's transaction inside noexcept code, so they must not throw");

        /**
         *  @brief Undoes every staged write in its partition, each under that partition's own lock.
         *
         *  A staged version lives in a partition's core, which every other thread reaches under
         *  that partition's lock, so dropping it has to take the lock too - and a partition
         *  transaction's own destructor runs bare. A pending transaction holds nothing in any
         *  partition and returns at once.
         */
        void unwind_() noexcept {
            if (!store_ || staging_ != staging_t::staged_k) return;
            for (marked_partition_t reached = touched_.first_marked();
                 reached.presence == marked_presence_t::one_marked_k; reached = touched_.next_marked(reached.index)) {
                writing_part_lock_t lock {store_->mutexes_[reached.index], store_->epochs_[reached.index].writes};
                inner_transaction_t &part = partitions_[reached.index];
                if constexpr (a_store_in_a_shared_order<inner_store_t>) {
                    [[maybe_unused]] status_t const unwound = part.reset_at(claim_.snapshot());
                }
                else { [[maybe_unused]] status_t const unwound = part.reset(); }
            }
            staging_ = staging_t::pending_k;
        }

        /**
         *  @brief Moves onto the snapshot this transaction's own commit created, once it is whole.
         *
         *  Deferred rather than done inside the commit, because the watermark is held back by every
         *  commit drawn earlier and still writing itself out: waiting there would make each commit
         *  wait for the slowest commit overlapping it, and a transaction that commits and goes away
         *  - which is nearly every transaction - never wanted the new snapshot at all. So the wait
         *    is paid by the next operation, and only when there is one.
         */
        void settle_snapshot_() const noexcept {
            if constexpr (a_store_in_a_shared_order<inner_store_t>) {
                if (unsettled_stamp_ == 0) return;
                order_t &order = *store_->order_;
                order.await_published(static_cast<commit_stamp_t>(unsettled_stamp_));
                opened_at_t const reopened {.snapshot = order.take_snapshot(claim_),
                                            .generation = order.next_generation()};
                // Where a transaction reads is its own state, which the const read paths below own as
                // much as the writing ones do - the partitions themselves are not being written here.
                auto &parts = const_cast<partition_transactions_t &>(partitions_);
                for (inner_transaction_t &part : parts) part.reopen_at(reopened);
                unsettled_stamp_ = 0;
            }
        }

        /**
         *  @brief Walks every partition's cursor in merged order, handing @p callback each member
         *      @p within admits, then records in each partition only the window it handed out.
         *
         *  The cursors look ahead in every partition to learn which key comes next, and record
         *  nothing while they do. A walk the callback stops therefore records, from
         *  @c serializable_k up, the window from its start to the key it stopped on in every
         *  partition and that key in its own, so a commit past the stopping point refuses nothing;
         *  a walk that runs out records the whole window.
         *
         *  @param[in] seed Opens one partition's cursor where the window starts.
         *  @param[in] within Whether a key is still inside the window.
         *  @param[in] record Records one partition's window, handed the key the walk stopped on, or
         *      null when it ran out. Never called below @c serializable_k, where there is no read
         *      set to grow.
         *  @warning Every partition is held shared for the walk, and @p callback runs under each.
         */
        template <typename seed_type_, typename within_type_, typename record_type_, typename callback_type_>
        status_t walk_window_(seed_type_ &&seed, within_type_ &&within, [[maybe_unused]] record_type_ &&record,
                              callback_type_ &&callback) const noexcept
            requires inner_transaction_walks_unrecorded_k
        {
            using cursor_t = decltype(std::declval<inner_transaction_t const &>().cursor());
            settle_snapshot_();
            if constexpr (a_read_validating_store<inner_store_t>) mark_every_part_();

            every_part_lock<shared_lock_t> _ {store_->mutexes_};
            std::array<cursor_t, partitions_k> cursors;
            for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index)
                cursors[partition_index] = seed(partitions_[partition_index]);

            [[maybe_unused]] value_t const *stopped = nullptr;
            [[maybe_unused]] std::size_t stopped_in = 0;
            while (true) {
                value_t const *smallest = nullptr;
                std::size_t smallest_in = 0;
                for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index)
                    cursors[partition_index].peek([&](value_t const &element) noexcept {
                        if (smallest && !store_->comparator_(mapping_key_or_itself<value_t>(element),
                                                             mapping_key_or_itself<value_t>(*smallest)))
                            return;
                        smallest = &element;
                        smallest_in = partition_index;
                    });
                if (!smallest || !within(mapping_key_or_itself<value_t>(*smallest))) break;
                if (hand_over(callback, *smallest) == walk_control_t::halt_k) {
                    stopped = smallest;
                    stopped_in = smallest_in;
                    break;
                }
                cursors[smallest_in].advance();
            }

            if constexpr (!a_read_validating_store<inner_store_t>) return success_k;
            else {
                // Recorded before the locks go, while the key the walk stopped on is still where it was read.
                identifier_t const *const stopped_key = stopped ? &mapping_key_or_itself<value_t>(*stopped) : nullptr;
                status_t recorded = success_k;
                for (inner_transaction_t const &part : partitions_)
                    recorded = first_failure(recorded, record(part, stopped_key));
                if (stopped_key)
                    recorded =
                        first_failure(recorded, partitions_[stopped_in].find(*stopped_key, no_op_t {}, no_op_t {}));
                return recorded;
            }
        }

        /**
         *  @brief Marks every partition, which is what a read seeding all of them has reached.
         *
         *  An ordered walk seeds each partition and files a read in each, so a commit asking only
         *  the partitions a write happened to touch would validate none of them.
         */
        void mark_every_part_() const noexcept {
            for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index)
                touched_.mark(partition_index);
        }

        /**
         *  @brief Runs @p callable over every partition, in ascending order, and never stops early.
         *
         *  Stopping on the first refusal would leave the partitions after it untouched while the
         *  ones before it had already acted, and nothing would record which side each fell on. The
         *  last refusal is reported. Marks each partition as it goes, since @c stage and @c commit
         *  walk only the marked ones and would otherwise never publish what this staged.
         */
        template <typename callable_type_>
        status_t for_parts_(callable_type_ &&callable) noexcept {
            status_t status = success_k;
            for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index) {
                touched_.mark(partition_index);
                writing_part_lock_t lock {store_->mutexes_[partition_index], store_->epochs_[partition_index].writes};
                status_t const one = callable(partitions_[partition_index]);
                if (failed(one)) status = one;
            }
            return status;
        }

        /** The same walk, restricted to the partitions this transaction reached. */
        template <typename callable_type_>
        status_t for_touched_parts_(callable_type_ &&callable) noexcept {
            status_t status = success_k;
            for (marked_partition_t reached = touched_.first_marked();
                 reached.presence == marked_presence_t::one_marked_k; reached = touched_.next_marked(reached.index)) {
                writing_part_lock_t lock {store_->mutexes_[reached.index], store_->epochs_[reached.index].writes};
                status_t const one = callable(partitions_[reached.index]);
                if (failed(one)) status = one;
            }
            return status;
        }

        /**
         *  @brief Asks every reached partition whether it may commit, before any of them writes.
         *
         *  A part that answered success may keep its own lock for the publication, so where a later
         *  one refuses, every part asked before it gives its hold back, and the refusal leaves no
         *  lock behind but the partition locks the caller drops on return.
         */
        status_t validate_reached_parts_() noexcept {
            for (marked_partition_t reached = touched_.first_marked();
                 reached.presence == marked_presence_t::one_marked_k; reached = touched_.next_marked(reached.index))
                if (status_t const refused = partitions_[reached.index].validate_for_commit(); failed(refused)) {
                    for (marked_partition_t validated = touched_.first_marked(); validated.index != reached.index;
                         validated = touched_.next_marked(validated.index))
                        partitions_[validated.index].release_validation();
                    return refused;
                }
            return success_k;
        }

        /** Takes every partition @p reached marks, ascending, for a hold that outlives one step. */
        void hold_parts_(touched_partitions_t const &reached) noexcept {
            for (marked_partition_t held = reached.first_marked(); held.presence == marked_presence_t::one_marked_k;
                 held = reached.next_marked(held.index))
                store_->mutexes_[held.index].lock();
        }

        /** Gives back every partition @c hold_parts_ took, recording that each changed. */
        void release_parts_(touched_partitions_t const &reached) noexcept {
            for (marked_partition_t held = reached.first_marked(); held.presence == marked_presence_t::one_marked_k;
                 held = reached.next_marked(held.index)) {
                note_written_(store_->epochs_[held.index].writes);
                store_->mutexes_[held.index].unlock();
            }
        }

        /** Pulls the staged writes of every partition @p staged marks back, which the caller holds,
         *  keeping them for a retry. */
        status_t rollback_parts_(touched_partitions_t const &staged) noexcept {
            status_t unwound = success_k;
            for (marked_partition_t landed = staged.first_marked(); landed.presence == marked_presence_t::one_marked_k;
                 landed = staged.next_marked(landed.index))
                unwound = first_failure(unwound, partitions_[landed.index].rollback());
            return unwound;
        }

      public:
        transaction_t() noexcept(std::is_nothrow_default_constructible_v<comparator_t>)
            requires std::is_default_constructible_v<comparator_t>
        = default;
        transaction_t(partitioned_store &db, partition_transactions_t &&partition_transactions,
                      typename order_t::snapshot_claim_t &&claim = {}) noexcept
            : store_(&db), partitions_(std::move(partition_transactions)), claim_(std::move(claim)) {}

        /** Takes over @p other entirely, leaving it with nothing staged and no store. */
        transaction_t(transaction_t &&other) noexcept
            : store_(std::exchange(other.store_, nullptr)), partitions_(std::move(other.partitions_)),
              touched_(other.touched_), staging_(std::exchange(other.staging_, staging_t::pending_k)),
              claim_(std::move(other.claim_)), unsettled_stamp_(other.unsettled_stamp_),
              committed_stamp_(other.committed_stamp_) {}

        /** Unwinds whatever this transaction staged, under its partition locks, then takes over
         *  @p other. */
        transaction_t &operator=(transaction_t &&other) noexcept {
            if (this == &other) return *this;
            unwind_();
            store_ = std::exchange(other.store_, nullptr);
            partitions_ = std::move(other.partitions_);
            touched_ = other.touched_;
            staging_ = std::exchange(other.staging_, staging_t::pending_k);
            claim_ = std::move(other.claim_);
            unsettled_stamp_ = other.unsettled_stamp_;
            committed_stamp_ = other.committed_stamp_;
            return *this;
        }

        /** Unwinds whatever this transaction staged, under its partition locks. */
        ~transaction_t() noexcept { unwind_(); }

        transaction_t(transaction_t const &) = delete;
        transaction_t &operator=(transaction_t const &) = delete;

        /**
         *  @brief Stamp of this transaction's last successful commit, or zero before its first.
         *
         *  Drawn once every reached partition has validated under its lock, so a commit that
         *  returned before another opened carries the smaller stamp, and two commits reaching a
         *  common partition are stamped in the order they took it. The watermark publishes stamps
         *  in the same order, so a caller may number commits by this.
         */
        [[nodiscard]] generation_t commit_stamp() const noexcept
            requires a_store_in_a_shared_order<inner_store_t>
        {
            return committed_stamp_;
        }

        /** The stamp every read of this transaction is answered at. */
        [[nodiscard]] generation_t snapshot() const noexcept
            requires a_store_in_a_shared_order<inner_store_t>
        {
            settle_snapshot_();
            return partitions_.front().snapshot();
        }

        /**
         *  @brief Holds every reached partition and asks each whether it may commit, before any
         *      of them has written.
         *
         *  Asking and writing one partition at a time cannot report a refusal honestly: a partition
         *  refusing after its neighbours published would leave the caller retrying a transaction
         *  half of which already landed. So a refusal gives the partitions back having written
         *  nothing and the transaction stays staged and retryable, while an answer of success keeps
         *  them held for @c publish_under or @c release_validation. Only the reached partitions are
         *  held, ascending, which is the order every other multi-partition walk here takes them in.
         */
        status_t validate_for_commit() noexcept
            requires inner_transaction_splits_commit_k
        {
            settle_snapshot_();
            hold_parts_(touched_);
            status_t const refused = validate_reached_parts_();
            if (failed(refused)) release_parts_(touched_);
            return refused;
        }

        /**
         *  @brief Publishes every reached partition, drawing the stamp where they share an order,
         *      and gives the partitions back.
         *
         *  The stamp is drawn before the first partition is written and the watermark is only moved
         *  once the last one has been, so a reader either names the stamp and sees the whole
         *  commit, or does not name it and sees none of it - whatever order the partitions were
         *  written in, and however long the walk took. Where this transaction itself reads follows
         *  in @c settle_snapshot_, not here.
         *
         *  @warning Only called after @c validate_for_commit answered success, with nothing since.
         */
        void publish_under() noexcept
            requires inner_transaction_splits_commit_k
        {
            if constexpr (a_store_in_a_shared_order<inner_store_t>) {
                order_t &order = *store_->order_;
                typename order_t::commit_in_flight_t in_flight;
                order.begin_commit(in_flight);
                for (marked_partition_t reached = touched_.first_marked();
                     reached.presence == marked_presence_t::one_marked_k; reached = touched_.next_marked(reached.index))
                    partitions_[reached.index].publish_under(in_flight.stamp());
                order.end_commit(in_flight);

                // The claim on the old snapshot goes back at once, so a long-lived transaction
                // committing in a loop stops pinning the very versions it is superseding. The next
                // operation takes a fresh one in `settle_snapshot_`, where there is one.
                claim_.retire();

                // Reclaimed with the partitions still held: a group holds its later participants
                // here, so taking one of these back would wait on a group waiting on those.
                for (marked_partition_t reached = touched_.first_marked();
                     reached.presence == marked_presence_t::one_marked_k; reached = touched_.next_marked(reached.index))
                    partitions_[reached.index].prune_committed();
                release_parts_(touched_);

                // Released first on purpose: what the wait costs is the tail of whatever older
                // commit is still writing itself out, and no partition lock is carried into that.
                if constexpr (at_least(isolation_k, isolation_t::strict_serializable_k))
                    order.await_published(in_flight.stamp());
                unsettled_stamp_ = static_cast<generation_t>(in_flight.stamp());
                committed_stamp_ = unsettled_stamp_;
            }
            else {
                for (marked_partition_t reached = touched_.first_marked();
                     reached.presence == marked_presence_t::one_marked_k; reached = touched_.next_marked(reached.index))
                    partitions_[reached.index].publish_under();
                release_parts_(touched_);
            }
            touched_.clear();
            staging_ = staging_t::pending_k;
        }

        /** Publishes every reached partition under @p stamp, which the group drew, and keeps them
         *  for @c prune_committed: given up here and taken back there, they deadlock two groups. */
        void publish_under(commit_stamp_t stamp) noexcept
            requires a_store_in_a_shared_order<inner_store_t>
        {
            for (marked_partition_t reached = touched_.first_marked();
                 reached.presence == marked_presence_t::one_marked_k; reached = touched_.next_marked(reached.index))
                partitions_[reached.index].publish_under(stamp);
            committed_stamp_ = static_cast<generation_t>(stamp);
            staging_ = staging_t::pending_k;
        }

        /** Gives back what @c validate_for_commit kept, where another participant refused and
         *  nothing will publish. */
        void release_validation() noexcept
            requires inner_transaction_splits_commit_k
        {
            for (marked_partition_t reached = touched_.first_marked();
                 reached.presence == marked_presence_t::one_marked_k; reached = touched_.next_marked(reached.index))
                partitions_[reached.index].release_validation();
            release_parts_(touched_);
        }

        /** Reads every partition at @p stamp, which the group's claim pins, from here on. */
        void adopt_snapshot(generation_t stamp) noexcept
            requires a_store_in_a_shared_order<inner_store_t>
        {
            for (inner_transaction_t &part : partitions_) part.adopt_snapshot(stamp);
        }

        /** Reads every partition at @p opened.snapshot, which the group's claim pins, and dates
         *  later writes under @p opened.generation. */
        void reopen_at(opened_at_t opened) noexcept
            requires a_store_in_a_shared_order<inner_store_t>
        {
            for (inner_transaction_t &part : partitions_) part.reopen_at(opened);
        }

        /** Leaves the shard set and gives back any claim, keeping every part's buffers for the
         *  next @c open_at. Nothing may be staged or pending. */
        void close() noexcept
            requires a_store_in_a_shared_order<inner_store_t>
        {
            assert(staging_ == staging_t::pending_k &&
                   touched_.first_marked().presence != marked_presence_t::one_marked_k &&
                   "closing over a reached partition");
            for (inner_transaction_t &part : partitions_) part.close();
            claim_.retire();
            store_ = nullptr;
        }

        /** Opens a closed transaction on @p store, every part at @p opened, which a group's claim
         *  pins. Takes no partition lock, since a closed part holds nothing in any store. */
        void open_at(partitioned_store &store, opened_at_t opened) noexcept
            requires a_store_in_a_shared_order<inner_store_t>
        {
            assert(!store_ && "opening a transaction still bound to a shard set");
            for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index)
                partitions_[partition_index].open_at(store.partitions_[partition_index], opened);
            store_ = &store;
            touched_.clear();
            unsettled_stamp_ = 0;
            committed_stamp_ = 0;
        }

        /** Reclaims what a group commit superseded in every reached partition, under the hold its
         *  validation took, then gives the partitions back and forgets which it reached. */
        void prune_committed() noexcept
            requires a_store_in_a_shared_order<inner_store_t>
        {
            for (marked_partition_t reached = touched_.first_marked();
                 reached.presence == marked_presence_t::one_marked_k; reached = touched_.next_marked(reached.index))
                partitions_[reached.index].prune_committed();
            release_parts_(touched_);
            touched_.clear();
        }

        /** Discards every staged and pending change and reads at @p stamp, which the group's claim
         *  pins. */
        status_t reset_at(generation_t stamp) noexcept
            requires a_store_in_a_shared_order<inner_store_t>
        {
            staging_ = staging_t::pending_k;
            status_t const status =
                for_parts_([stamp](inner_transaction_t &part) noexcept { return part.reset_at(stamp); });
            touched_.clear();
            return status;
        }

        /** The same, under a generation the group drew as well, locking only the reached
         *  partitions, since no other holds anything to discard. */
        status_t reset_at(opened_at_t opened) noexcept
            requires a_store_in_a_shared_order<inner_store_t>
        {
            staging_ = staging_t::pending_k;
            status_t const status =
                for_touched_parts_([opened](inner_transaction_t &part) noexcept { return part.reset_at(opened); });
            for (inner_transaction_t &part : partitions_) part.reopen_at(opened);
            touched_.clear();
            return status;
        }

        /** Discards every staged and pending change, across every partition. */
        status_t reset() noexcept {
            settle_snapshot_();
            // A reset discards the staged writes along with everything else, so the guard on them goes too.
            staging_ = staging_t::pending_k;
            if constexpr (a_store_in_a_shared_order<inner_store_t>) {
                // One snapshot and one generation for every partition, as opening the transaction
                // drew them. Only a reached partition holds anything to discard under its lock;
                // where the rest read is this transaction's own state.
                order_t &order = *store_->order_;
                opened_at_t const reopened {.snapshot = order.take_snapshot(claim_),
                                            .generation = order.next_generation()};
                status_t const status = for_touched_parts_(
                    [reopened](inner_transaction_t &part) noexcept { return part.reset_at(reopened); });
                for (inner_transaction_t &part : partitions_) part.reopen_at(reopened);
                touched_.clear();
                return status;
            }
            else {
                // `std::mem_fn(&inner_transaction_t::reset)` is cute... but we don't like heavy includes.
                auto status = for_parts_([](inner_transaction_t &part) noexcept { return part.reset(); });
                // Every partition was visited whatever it answered, and a reset keeps nothing to retry.
                touched_.clear();
                return status;
            }
        }

        /**
         *  @brief Pulls every reached partition's staged writes back, so the transaction can retry.
         *
         *  The marks say which partitions this transaction reached, not what it has staged, so they
         *  survive - an inner rollback keeps its changes for the retry, and clearing the marks
         *  would leave the next @c stage and @c commit walking nothing and reporting success.
         */
        status_t rollback() noexcept {
            settle_snapshot_();
            // `std::mem_fn(&inner_transaction_t::rollback)` is cute... but we don't like heavy includes.
            // A part only read since the stage has nothing staged, which fails no rollback.
            status_t const unwound = for_touched_parts_([](inner_transaction_t &part) noexcept {
                status_t const one = part.rollback();
                return one == operation_not_permitted_k ? success_k : one;
            });
            if (failed(unwound)) {
                [[maybe_unused]] status_t const discarded = reset();
                return unwound;
            }
            staging_ = staging_t::pending_k;
            return success_k;
        }

        /**
         *  @brief Stages each reached partition, undoing the landed ones if a later one refuses.
         *
         *  A partial stage is never observable. Partitions are taken ascending, so a group racing
         *  for the same set meets this one in a consistent order; the undo walks the staged prefix
         *  and rolls it back rather than resetting it, keeping the caller's writes for a retry. A
         *  rollback that fails has lost a write, so the whole transaction is reset and that status
         *  is returned instead of the refusal.
         */
        status_t stage() noexcept {
            settle_snapshot_();
            // Every reached partition stays held until the stage lands or unwinds, so no writer
            // meets the claims of a stage a later partition is about to refuse
            hold_parts_(touched_);
            touched_partitions_t staged;
            status_t status = success_k;
            for (marked_partition_t reached = touched_.first_marked();
                 reached.presence == marked_presence_t::one_marked_k; reached = touched_.next_marked(reached.index)) {
                status = partitions_[reached.index].stage();
                if (failed(status)) break;
                staged.mark(reached.index);
            }
            if (succeeded(status)) {
                staging_ = staging_t::staged_k;
                release_parts_(touched_);
                return status;
            }

            status_t const unwound = rollback_parts_(staged);
            release_parts_(touched_);
            if (failed(unwound)) {
                [[maybe_unused]] status_t const discarded = reset();
                return unwound;
            }
            return status;
        }

        /**
         *  @brief Stages and publishes every reached partition under one hold of each, or none.
         *
         *  What @c stage followed by @c commit answers, without giving the partitions back between
         *  the two: a partition refusing its stage rolls the staged ones back and leaves the
         *  transaction pending, and one refusing its validation leaves it staged, both with every
         *  partition given back. Reaching no partition, it succeeds without drawing a stamp.
         */
        status_t stage_and_commit() noexcept
            requires inner_transaction_splits_commit_k
        {
            settle_snapshot_();
            if (touched_.first_marked().presence != marked_presence_t::one_marked_k) return success_k;
            hold_parts_(touched_);
            touched_partitions_t staged;
            status_t status = success_k;
            for (marked_partition_t reached = touched_.first_marked();
                 reached.presence == marked_presence_t::one_marked_k; reached = touched_.next_marked(reached.index)) {
                status = partitions_[reached.index].stage();
                if (failed(status)) break;
                staged.mark(reached.index);
            }
            if (failed(status)) {
                status_t const unwound = rollback_parts_(staged);
                release_parts_(touched_);
                if (failed(unwound)) {
                    [[maybe_unused]] status_t const discarded = reset();
                    return unwound;
                }
                return status;
            }
            staging_ = staging_t::staged_k;
            if (status_t const refused = validate_reached_parts_(); failed(refused)) {
                release_parts_(touched_);
                return refused;
            }
            publish_under();
            return success_k;
        }

        /**
         *  @brief Publishes every reached partition, or none of them.
         *
         *  Both paths ask every reached partition whether it may commit before any of them writes,
         *  so a refusal is reported over nothing and the transaction stays staged and retryable.
         *  They differ only in where the stamp comes from: one order shared across the partitions,
         *  or each engine stamping its own versions.
         */
        status_t commit() noexcept {
            if (staging_ != staging_t::staged_k) return operation_not_permitted_k;
            if (status_t const refused = validate_for_commit(); failed(refused)) return refused;
            publish_under();
            return success_k;
        }

        /** Records @p id, so a commit refuses if another transaction changed it. */
        status_t watch(identifier_t const &id) noexcept {
            settle_snapshot_();
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;
            std::size_t partition_index = store_->bucket_(id);
            touched_.mark(partition_index);
            shared_lock_t _ {store_->mutexes_[partition_index]};
            return partitions_[partition_index].watch(id);
        }

        /** Looks @p comparable up in its partition, at this transaction's snapshot. */
        template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
                  typename callback_missing_type_ = no_op_t>
        status_t find(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                      callback_missing_type_ &&callback_missing = {}) const noexcept {
            settle_snapshot_();
            std::size_t partition_index = store_->bucket_(comparable);
            if constexpr (a_read_validating_store<inner_store_t>) touched_.mark(partition_index);
            shared_lock_t _ {store_->mutexes_[partition_index]};
            return partitions_[partition_index].find(std::forward<comparable_type_>(comparable),
                                                     std::forward<callback_found_type_>(callback_found),
                                                     std::forward<callback_missing_type_>(callback_missing));
        }

        /** Copies out the member equal to @p comparable, including this transaction's writes. */
        template <typename comparable_type_ = identifier_t>
        expected<value_t> find_copy(comparable_type_ &&comparable) const noexcept {
            expected<value_t> result {status_t::key_not_found_k};
            status_t const looked_up = find(
                std::forward<comparable_type_>(comparable),
                [&](value_t const &value) noexcept { result = copy_safely(value); }, no_op_t {});
            if (failed(looked_up)) return looked_up;
            return result;
        }

        /** Whether @p comparable is there, including this transaction's own writes. */
        template <typename comparable_type_ = identifier_t>
        expected<bool> contains(comparable_type_ &&comparable) const noexcept {
            settle_snapshot_();
            std::size_t partition_index = store_->bucket_(comparable);
            if constexpr (a_read_validating_store<inner_store_t>) touched_.mark(partition_index);
            shared_lock_t _ {store_->mutexes_[partition_index]};
            return partitions_[partition_index].contains(std::forward<comparable_type_>(comparable));
        }

        /** Finds the member equal to @p comparable and records what it saw into the read set. The
         *  watching counterpart to @c find, and the one that can fail, as recording allocates. */
        template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
                  typename callback_missing_type_ = no_op_t>
        status_t find_and_watch(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                                callback_missing_type_ &&callback_missing = {}) noexcept {
            settle_snapshot_();
            std::size_t partition_index = store_->bucket_(comparable);
            touched_.mark(partition_index);
            shared_lock_t _ {store_->mutexes_[partition_index]};
            return partitions_[partition_index].find_and_watch(std::forward<comparable_type_>(comparable),
                                                               std::forward<callback_found_type_>(callback_found),
                                                               std::forward<callback_missing_type_>(callback_missing));
        }

        /** The first member this transaction reads at or after @p comparable, from any part. */
        template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
                  typename callback_missing_type_ = no_op_t>
        status_t lower_bound(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                             callback_missing_type_ &&callback_missing = {}) const noexcept
            requires a_store_with_transaction_lower_bound<inner_store_t>
        {
            settle_snapshot_();
            if constexpr (a_read_validating_store<inner_store_t>) mark_every_part_();
            status_t seeded = success_k;
            status_t const merged = store_t::first_merged_(
                store_->comparator_, partitions_, store_->mutexes_,
                [&](std::size_t partition_index, auto &&fill) noexcept {
                    seeded =
                        first_failure(seeded, partitions_[partition_index].lower_bound(comparable, fill, no_op_t {}));
                },
                std::forward<callback_found_type_>(callback_found),
                std::forward<callback_missing_type_>(callback_missing));
            return first_failure(seeded, merged);
        }

        /** The first member this transaction reads strictly after @p comparable, from any part. */
        template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
                  typename callback_missing_type_ = no_op_t>
        status_t upper_bound(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                             callback_missing_type_ &&callback_missing = {}) const noexcept
            requires a_store_with_transaction_upper_bound<inner_store_t>
        {
            settle_snapshot_();
            if constexpr (a_read_validating_store<inner_store_t>) mark_every_part_();
            status_t seeded = success_k;
            status_t const merged = store_t::first_merged_(
                store_->comparator_, partitions_, store_->mutexes_,
                [&](std::size_t partition_index, auto &&fill) noexcept {
                    seeded =
                        first_failure(seeded, partitions_[partition_index].upper_bound(comparable, fill, no_op_t {}));
                },
                std::forward<callback_found_type_>(callback_found),
                std::forward<callback_missing_type_>(callback_missing));
            return first_failure(seeded, merged);
        }

        /**
         *  @brief Hands @p callback every member at or after @p lower, with no upper end.
         *  @note A callback answering @c walk_control_t stops the walk where it says to.
         *  @warning Every partition is held shared for the walk, as @c range holds them.
         */
        template <typename lower_type_ = identifier_t, typename callback_type_ = no_op_t>
        status_t range_from(lower_type_ &&lower, callback_type_ &&callback) const noexcept
            requires a_store_with_transaction_both_bounds<inner_store_t>
        {
            if constexpr (inner_transaction_walks_unrecorded_k)
                return walk_window_([&](inner_transaction_t const &part) noexcept { return part.cursor_from(lower); },
                                    [](identifier_t const &) noexcept { return true; },
                                    [&](inner_transaction_t const &part, identifier_t const *stopped) noexcept {
                                        return stopped ? part.watch_range(lower, *stopped)
                                                       : part.watch_range_from(lower);
                                    },
                                    callback);
            settle_snapshot_();
            if constexpr (a_read_validating_store<inner_store_t>) mark_every_part_();
            every_part_lock<shared_lock_t> _ {store_->mutexes_};
            return store_t::range_merged_(
                store_->comparator_, partitions_,
                [&](auto const &part, auto &&fill) noexcept { return part.lower_bound(lower, fill, no_op_t {}); },
                unbounded, callback);
        }

        /**
         *  @brief Hands @p callback every member of ( @p until, @p from ], greatest first, in
         *      merged order. Either bound may be @c unbounded, which runs to that end.
         *  @note A callback answering @c walk_control_t stops the walk where it says to. From
         *      @c serializable_k up each partition records the window its own descent read, down to
         *      the front it last offered, so a commit just below the stopping key may still refuse.
         *  @warning Every partition is held shared for the walk, as @c range holds them.
         */
        template <typename from_type_ = identifier_t, typename until_type_ = identifier_t,
                  typename callback_type_ = no_op_t>
        status_t range(from_type_ const &from, until_type_ const &until, callback_type_ &&callback,
                       descending_t) const noexcept
            requires a_store_with_transaction_descending_range<inner_store_t>
        {
            settle_snapshot_();
            if constexpr (a_read_validating_store<inner_store_t>) mark_every_part_();
            every_part_lock<shared_lock_t> _ {store_->mutexes_};
            return store_t::range_merged_down_(store_->comparator_, partitions_, from, until, callback);
        }

        /**
         *  @brief Hands @p callback every member before @p upper, @p upper excluded, with no lower
         *      end. Each partition seeds from its own smallest, sparing callers a layout's floor.
         *  @note A callback answering @c walk_control_t stops the walk where it says to.
         *  @warning Every partition is held shared for the walk, as @c range holds them.
         */
        template <typename upper_type_ = identifier_t, typename callback_type_ = no_op_t>
        status_t range_up_to(upper_type_ &&upper, callback_type_ &&callback) const noexcept
            requires a_store_with_transaction_smallest<inner_store_t> &&
                     a_store_with_transaction_upper_bound<inner_store_t>
        {
            if constexpr (inner_transaction_walks_unrecorded_k)
                return walk_window_([](inner_transaction_t const &part) noexcept { return part.cursor(); },
                                    [&](identifier_t const &key) noexcept { return store_->comparator_(key, upper); },
                                    [&](inner_transaction_t const &part, identifier_t const *stopped) noexcept {
                                        return stopped ? part.watch_range_up_to(*stopped)
                                                       : part.watch_range_up_to(upper);
                                    },
                                    callback);
            settle_snapshot_();
            if constexpr (a_read_validating_store<inner_store_t>) mark_every_part_();
            every_part_lock<shared_lock_t> _ {store_->mutexes_};
            return store_t::range_merged_(
                store_->comparator_, partitions_,
                [](auto const &part, auto &&fill) noexcept { return part.smallest(fill, no_op_t {}); }, upper,
                callback);
        }

        /**
         *  @brief Seeds every front with the smallest key its partition's transaction reads.
         *
         *  The transaction-level twin of @c seed_from_the_start_ , reaching the same key through
         *  the zeroth ordinal where a partition counts its members but does not name its smallest.
         */
        auto seed_transactions_from_the_start_() const noexcept
            requires a_store_with_transaction_smallest<inner_store_t> || a_store_with_transaction_select<inner_store_t>
        {
            return [this](std::size_t partition_index, auto &&fill) noexcept {
                if constexpr (a_store_with_transaction_smallest<inner_store_t>) {
                    [[maybe_unused]] status_t const seeded = partitions_[partition_index].smallest(fill, no_op_t {});
                }
                else {
                    [[maybe_unused]] status_t const seeded = partitions_[partition_index].select(0, fill, no_op_t {});
                }
            };
        }

        /**
         *  @brief The smallest member this transaction reads, which may live in any partition.
         *
         *  Every partition is held shared for the one answer, so the minimum and the read of it
         *  happen at the same moment rather than in two probes a writer can slip between.
         */
        template <typename callback_found_type_ = no_op_t, typename callback_missing_type_ = no_op_t>
        status_t smallest(callback_found_type_ &&callback_found,
                          callback_missing_type_ &&callback_missing = {}) const noexcept
            requires a_store_with_transaction_upper_bound<inner_store_t> &&
                     (a_store_with_transaction_smallest<inner_store_t> ||
                      a_store_with_transaction_select<inner_store_t>)
        {
            settle_snapshot_();
            if constexpr (a_read_validating_store<inner_store_t>) mark_every_part_();
            every_part_lock<shared_lock_t> _ {store_->mutexes_};
            bool delivered = false;
            status_t reached = success_k;
            status_t const walked = store_t::walk_merged_(
                store_->comparator_, partitions_, seed_transactions_from_the_start_(),
                [&](std::size_t partition_index, identifier_t const &key) noexcept {
                    reached =
                        first_failure(reached, partitions_[partition_index].find(key, callback_found, no_op_t {}));
                    delivered = true;
                    return walk_control_t::halt_k;
                });
            if (!delivered) callback_missing();
            return first_failure(reached, walked);
        }

        /**
         *  @brief The element at zero-based @p ordinal of the order this transaction reads.
         *
         *  A partition counts only its own ordinals, so the global one is reached by merging rather
         *  than by descending a subtree count - linear in @p ordinal, not logarithmic in the size.
         */
        template <typename callback_found_type_ = no_op_t, typename callback_missing_type_ = no_op_t>
        status_t select(std::size_t ordinal, callback_found_type_ &&callback_found,
                        callback_missing_type_ &&callback_missing = {}) const noexcept
            requires a_store_with_transaction_select<inner_store_t> &&
                     a_store_with_transaction_upper_bound<inner_store_t>
        {
            settle_snapshot_();
            if constexpr (a_read_validating_store<inner_store_t>) mark_every_part_();
            every_part_lock<shared_lock_t> _ {store_->mutexes_};
            std::size_t position = 0;
            bool delivered = false;
            status_t reached = success_k;
            status_t const walked = store_t::walk_merged_(
                store_->comparator_, partitions_, seed_transactions_from_the_start_(),
                [&](std::size_t partition_index, identifier_t const &key) noexcept {
                    if (position++ != ordinal) return walk_control_t::resume_k;
                    reached =
                        first_failure(reached, partitions_[partition_index].find(key, callback_found, no_op_t {}));
                    delivered = true;
                    return walk_control_t::halt_k;
                });
            if (!delivered) callback_missing();
            return first_failure(reached, walked);
        }

        /**
         *  @brief How many members this transaction orders before @p comparable.
         *
         *  Counted through the merged order for the same reason @c select is, and under the same
         *  held locks, so the count and the order it counts are one moment.
         */
        template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
                  typename callback_missing_type_ = no_op_t>
        status_t rank(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                      callback_missing_type_ &&callback_missing = {}) const noexcept
            requires a_store_with_transaction_rank<inner_store_t> && a_store_with_transaction_upper_bound<inner_store_t>
        {
            settle_snapshot_();
            if constexpr (a_read_validating_store<inner_store_t>) mark_every_part_();
            every_part_lock<shared_lock_t> _ {store_->mutexes_};
            std::size_t counted = 0;
            bool found = false;
            status_t const walked =
                store_t::walk_merged_(store_->comparator_, partitions_, seed_transactions_from_the_start_(),
                                      [&](std::size_t, identifier_t const &key) noexcept {
                                          if (store_->comparator_(key, comparable))
                                              return ++counted, walk_control_t::resume_k;
                                          found = !store_->comparator_(comparable, key);
                                          return walk_control_t::halt_k;
                                      });
            if (found) callback_found(counted);
            else callback_missing();
            return walked;
        }

        /**
         *  @brief Hands @p callback each member of [ @p lower, @p upper ) it reads, in order.
         *
         *  Merged across the partitions rather than concatenated, so a transactional scan answers
         *  in the order an ordered container promises.
         *
         *  @note A callback answering @c walk_control_t stops the walk where it says to.
         *  @warning Every partition is held shared for the walk, and @p callback runs under each.
         */
        template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
                  typename callback_type_ = no_op_t>
        status_t range(lower_type_ &&lower, upper_type_ &&upper, callback_type_ &&callback) const noexcept
            requires a_store_with_transaction_both_bounds<inner_store_t>
        {
            if constexpr (inner_transaction_walks_unrecorded_k)
                return walk_window_([&](inner_transaction_t const &part) noexcept { return part.cursor_from(lower); },
                                    [&](identifier_t const &key) noexcept { return store_->comparator_(key, upper); },
                                    [&](inner_transaction_t const &part, identifier_t const *stopped) noexcept {
                                        return stopped ? part.watch_range(lower, *stopped)
                                                       : part.watch_range(lower, upper);
                                    },
                                    callback);
            settle_snapshot_();
            if constexpr (a_read_validating_store<inner_store_t>) mark_every_part_();
            every_part_lock<shared_lock_t> _ {store_->mutexes_};
            return store_t::range_merged_(
                store_->comparator_, partitions_,
                [&](auto const &part, auto &&fill) noexcept { return part.lower_bound(lower, fill, no_op_t {}); },
                upper, callback);
        }

        /** Buffers an insert or overwrite of @p element in its partition. */
        status_t upsert(value_t &&element) noexcept {
            settle_snapshot_();
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;
            std::size_t partition_index = store_->bucket_(element);
            touched_.mark(partition_index);
            return partitions_[partition_index].upsert(std::move(element));
        }

        /**
         *  @brief Stages a write of every element of [ @p first, @p last ), each owned by partition
         *      @p index, in that partition alone, whether or not the keys are there.
         *  @tparam tags_types_ Promises about the range, which the partition reads:
         *      @c assume_sorted_t lets one whose staging is still empty build it in one O(n) pass.
         *
         *  A writer buckets its rows by @c partition_of first; a row of another partition would be
         *  filed where no lookup finds it, which a debug build asserts against. No lock is taken,
         *  as @c upsert takes none.
         *
         *  @par Statuses:
         *  - @c invalid_argument_k @p index names no partition, or the partition refuses the range
         *    under its promise.
         *  - @c operation_not_permitted_k The transaction is already staged.
         *  - Any other status the partition's range @c upsert returns passes through unchanged.
         */
        template <a_readable_iterator input_iterator_type_, typename... tags_types_>
        status_t upsert_partition(std::size_t index, input_iterator_type_ first, input_iterator_type_ last,
                                  tags_types_... tags) noexcept
            requires(a_range_promise<tags_types_> && ...) &&
                    requires(inner_transaction_t &part) { part.upsert(first, last, tags...); }
        {
            settle_snapshot_();
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;
            if (index >= partitions_k) return invalid_argument_k;
            if constexpr (a_multipass_iterator<input_iterator_type_>)
                for (input_iterator_type_ row = first; row != last; ++row)
                    assert(store_->bucket_(*row) == index && "every row of a partition's range hashes into it");
            touched_.mark(index);
            return partitions_[index].upsert(first, last, tags...);
        }

        /** Stages an erase, reporting @c key_not_found_k when this transaction reads no such key.
         *  The owning partition is held shared, because the staging now reads before it writes. */
        template <typename callback_found_type_ = no_op_t, typename callback_missing_type_ = no_op_t>
        status_t erase(identifier_t const &id, callback_found_type_ &&callback_found = {},
                       callback_missing_type_ &&callback_missing = {}) noexcept {
            settle_snapshot_();
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;
            std::size_t partition_index = store_->bucket_(id);
            touched_.mark(partition_index);
            shared_lock_t _ {store_->mutexes_[partition_index]};
            return partitions_[partition_index].erase(id, std::forward<callback_found_type_>(callback_found),
                                                      std::forward<callback_missing_type_>(callback_missing));
        }

        /**
         *  @brief Stages @p element only if its key is free, refusing rather than writing over it.
         *
         *  One key lives in one partition, so the refusal is decided by the one partition that owns
         *  it and carries the inner store's promise whole - unlike a walk crossing partitions. The
         *  lock is taken, unlike @c upsert: a strict insert reads its partition to learn whether
         *  the key is already there.
         */
        status_t insert(value_t &&element) noexcept
            requires a_store_with_transaction_insert<inner_store_t>
        {
            settle_snapshot_();
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;
            std::size_t partition_index = store_->bucket_(element);
            touched_.mark(partition_index);
            shared_lock_t _ {store_->mutexes_[partition_index]};
            return partitions_[partition_index].insert(std::move(element));
        }

        /**
         *  @brief Stages @p element only if its key is free, and says which branch was taken.
         *  @param[in] element The element to insert.
         *  @param[in] callback_inserted Receives the element once staged.
         *  @param[in] callback_existing Receives the element present, which refused the insert.
         */
        template <typename callback_inserted_type_, typename callback_existing_type_>
        status_t insert(value_t &&element, callback_inserted_type_ &&callback_inserted,
                        callback_existing_type_ &&callback_existing) noexcept
            requires a_store_with_transaction_insert_naming_occupant<inner_store_t>
        {
            settle_snapshot_();
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;
            std::size_t partition_index = store_->bucket_(element);
            touched_.mark(partition_index);
            shared_lock_t _ {store_->mutexes_[partition_index]};
            return partitions_[partition_index].insert(std::move(element),
                                                       std::forward<callback_inserted_type_>(callback_inserted),
                                                       std::forward<callback_existing_type_>(callback_existing));
        }

        /** Stages @p element only if its key is already taken, refusing to create one. */
        status_t update(value_t &&element) noexcept
            requires a_store_with_transaction_update<inner_store_t>
        {
            settle_snapshot_();
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;
            std::size_t partition_index = store_->bucket_(element);
            touched_.mark(partition_index);
            shared_lock_t _ {store_->mutexes_[partition_index]};
            return partitions_[partition_index].update(std::move(element));
        }

        /** Stages @p element only if its key is free, leaving an incumbent untouched. */
        status_t insert_if_missing(value_t &&element) noexcept
            requires a_store_with_transaction_insert_if_missing<inner_store_t>
        {
            settle_snapshot_();
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;
            std::size_t partition_index = store_->bucket_(element);
            touched_.mark(partition_index);
            shared_lock_t _ {store_->mutexes_[partition_index]};
            return partitions_[partition_index].insert_if_missing(std::move(element));
        }

        /** Hands @p callback every member equal to @p comparable, which one partition owns
         *  outright. */
        template <typename comparable_type_ = identifier_t, typename callback_type_ = no_op_t>
        status_t equal_range(comparable_type_ &&comparable, callback_type_ &&callback) const noexcept
            requires a_store_with_transaction_equal_range<inner_store_t>
        {
            settle_snapshot_();
            std::size_t partition_index = store_->bucket_(comparable);
            if constexpr (a_read_validating_store<inner_store_t>) touched_.mark(partition_index);
            shared_lock_t _ {store_->mutexes_[partition_index]};
            return partitions_[partition_index].equal_range(std::forward<comparable_type_>(comparable),
                                                            std::forward<callback_type_>(callback));
        }

#pragma region Transaction Range Operations

        /** How many members equal @p comparable, which one partition alone can answer. */
        template <typename comparable_type_ = identifier_t>
        expected<std::size_t> count(comparable_type_ &&comparable) const noexcept
            requires a_store_with_transaction_count<inner_store_t>
        {
            settle_snapshot_();
            std::size_t const partition_index = store_->bucket_(comparable);
            if constexpr (a_read_validating_store<inner_store_t>) touched_.mark(partition_index);
            shared_lock_t _ {store_->mutexes_[partition_index]};
            return partitions_[partition_index].count(std::forward<comparable_type_>(comparable));
        }

        /**
         *  @brief Copies out the first member at or after @p comparable in the merged order.
         *
         *  Answered through this transaction's own bound rather than one partition's, since the
         *  smallest successor may live in any of them.
         */
        template <typename comparable_type_ = identifier_t>
        expected<value_t> lower_bound_copy(comparable_type_ &&comparable) const noexcept
            requires a_store_with_transaction_both_bounds<inner_store_t>
        {
            expected<value_t> result {status_t::key_not_found_k};
            status_t const answered = lower_bound(
                std::forward<comparable_type_>(comparable),
                [&](value_t const &value) noexcept { result = copy_safely(value); }, no_op_t {});
            if (failed(answered)) return answered;
            return result;
        }

        /** Copies out the first member after @p comparable in the merged order. */
        template <typename comparable_type_ = identifier_t>
        expected<value_t> upper_bound_copy(comparable_type_ &&comparable) const noexcept
            requires a_store_with_transaction_both_bounds<inner_store_t>
        {
            expected<value_t> result {status_t::key_not_found_k};
            status_t const answered = upper_bound(
                std::forward<comparable_type_>(comparable),
                [&](value_t const &value) noexcept { result = copy_safely(value); }, no_op_t {});
            if (failed(answered)) return answered;
            return result;
        }

        /**
         *  @brief Stages a tombstone over [ @p lower, @p upper ) in every partition.
         *
         *  The window spans the whole keyspace and a key's partition is its hash, so every
         *  partition is asked. Each answers for its own share, and the union is the window.
         */
        template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
                  typename callback_type_ = no_op_t>
        status_t erase_range(lower_type_ &&lower, upper_type_ &&upper, callback_type_ &&callback) noexcept
            requires a_store_with_transaction_erase_range<inner_store_t>
        {
            settle_snapshot_();
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;
            return for_parts_(
                [&](inner_transaction_t &part) noexcept { return part.erase_range(lower, upper, callback); });
        }

        /** Stages a tombstone for every member at or after @p lower, in every partition. */
        template <typename lower_type_ = identifier_t, typename callback_type_ = no_op_t>
        status_t erase_from(lower_type_ &&lower, callback_type_ &&callback) noexcept
            requires a_store_with_transaction_erase_from<inner_store_t>
        {
            settle_snapshot_();
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;
            return for_parts_([&](inner_transaction_t &part) noexcept { return part.erase_from(lower, callback); });
        }

        /** Stages a tombstone for every member before @p upper, in every partition. */
        template <typename upper_type_ = identifier_t, typename callback_type_ = no_op_t>
        status_t erase_up_to(upper_type_ &&upper, callback_type_ &&callback) noexcept
            requires a_store_with_transaction_erase_up_to<inner_store_t>
        {
            settle_snapshot_();
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;
            return for_parts_([&](inner_transaction_t &part) noexcept { return part.erase_up_to(upper, callback); });
        }

        /** Stages a tombstone for every member this transaction reads, in every partition. Every
         *  partition is attempted whatever its neighbours answered, and the last refusal is
         *  reported - the same as the bounded erases beside it, and unlike the store's own
         *  @c clear. */
        status_t clear() noexcept
            requires a_store_with_transaction_clear<inner_store_t>
        {
            settle_snapshot_();
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;
            return for_parts_([](inner_transaction_t &part) noexcept { return part.clear(); });
        }

        /** Hands @p callback each member in [ @p lower, @p upper ) to revise, in every part. */
        template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
                  typename callback_type_ = no_op_t>
        status_t update_range(lower_type_ &&lower, upper_type_ &&upper, callback_type_ &&callback) noexcept
            requires a_store_with_transaction_update_range<inner_store_t>
        {
            settle_snapshot_();
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;
            return for_parts_(
                [&](inner_transaction_t &part) noexcept { return part.update_range(lower, upper, callback); });
        }

        /** Draws one member uniformly from [ @p lower, @p upper ) of the merged order. */
        template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
                  typename generator_type_ = no_op_t, typename callback_type_ = no_op_t>
        status_t sample_one(lower_type_ &&lower, upper_type_ &&upper, generator_type_ &&generator,
                            callback_type_ &&callback) const noexcept
            requires a_store_with_transaction_both_bounds<inner_store_t> &&
                     a_uniform_random_bit_generator<std::remove_cvref_t<generator_type_>>
        {
            std::size_t counted = 0;
            if (status_t const measured = range(lower, upper, [&](value_t const &) noexcept { ++counted; });
                failed(measured))
                return measured;
            if (!counted) return success_k;

            std::size_t skipped = draw_below(generator, counted);
            bool drawn = false;
            return range(lower, upper, [&](value_t const &value) noexcept {
                if (drawn) return;
                if (skipped) --skipped;
                else {
                    callback(value);
                    drawn = true;
                }
            });
        }

        /** Fills @p reservoir with up to @p capacity members drawn from [ @p lower, @p upper ). */
        template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
                  typename generator_type_ = no_op_t,
                  an_indexed_writable_iterator<value_t> output_iterator_type_ = value_t *>
        status_t sample_reservoir(lower_type_ &&lower, upper_type_ &&upper, generator_type_ &&generator,
                                  std::size_t &seen, std::size_t capacity,
                                  output_iterator_type_ &&reservoir) const noexcept
            requires a_store_with_transaction_both_bounds<inner_store_t> &&
                     a_uniform_random_bit_generator<std::remove_cvref_t<generator_type_>>
        {
            static_assert(std::is_nothrow_copy_assignable_v<value_t>,
                          "a reservoir copies into the caller's buffer, so the member must copy without throwing");
            return range(lower, upper, [&](value_t const &value) noexcept {
                if (seen < capacity) reservoir[seen] = value;
                else if (std::size_t const slot = draw_below(generator, seen + 1); slot < capacity)
                    reservoir[slot] = value;
                ++seen;
            });
        }

#pragma endregion Transaction Range Operations

        /**
         *  @brief Hands @p callback every member this transaction reads, in no particular order.
         *  @note A callback answering @c walk_control_t stops the walk where it says to, leaving
         *      the partitions above the one it stopped in unvisited.
         */
        template <typename callback_type_ = no_op_t>
        status_t for_each(callback_type_ &&callback) const noexcept
            requires a_store_with_transaction_for_each<inner_store_t>
        {
            settle_snapshot_();
            if constexpr (a_read_validating_store<inner_store_t>) mark_every_part_();
            for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index) {
                shared_lock_t lock {store_->mutexes_[partition_index]};
                walk_control_t control = walk_control_t::resume_k;
                status_t const visited = partitions_[partition_index].for_each([&](value_t const &element) noexcept {
                    control = hand_over(callback, element);
                    return control;
                });
                if (failed(visited)) return visited;
                if (control == walk_control_t::halt_k) return success_k;
            }
            return success_k;
        }

        /**
         *  @brief The generation every part of this transaction was opened on.
         *
         *  A shard set draws one generation and opens every partition on it, so any part answers
         *  for all of them; a part keeping its own counter is read from the first partition, which
         *  is the one every other single-answer query here consults.
         */
        [[nodiscard]] generation_t generation() const noexcept { return partitions_[0].generation(); }

        /** Sizes every part's watch list, splitting @p size the way the store splits a reserve. */
        status_t reserve(std::size_t size) noexcept
            requires a_store_with_transaction_reserve<inner_store_t>
        {
            status_t status = success_k;
            for (inner_transaction_t &part : partitions_)
                if (status_t const one = part.reserve(size / partitions_k); failed(one)) status = one;
            return status;
        }

        /** Whether anything is staged in any part, which is transaction-local and needs no lock. */
        [[nodiscard]] bool has_changes() const noexcept
            requires a_store_with_transaction_has_changes<inner_store_t>
        {
            for (inner_transaction_t const &part : partitions_)
                if (part.has_changes()) return true;
            return false;
        }

        /** How many writes are staged across every part, which is transaction-local and needs no
         *  lock. */
        [[nodiscard]] std::size_t changes_count() const noexcept
            requires a_store_with_transaction_changes_count<inner_store_t>
        {
            std::size_t counted = 0;
            for (inner_transaction_t const &part : partitions_) counted += part.changes_count();
            return counted;
        }
    };

  private:
    mutable mutexes_t mutexes_;

    /** One write count per partition, moved by every exclusive hold of the matching mutex. */
    epochs_t epochs_ {};
    partitions_t partitions_;

    /** The order this set owns, which every partition is a member of unless the set was built into
     *  another one. Empty, and free, for a part that keeps no stamps. Mutable, since a reader of a
     *  const store still counts a snapshot, which is bookkeeping rather than the store's data. */
    SMASHTABLE_NO_UNIQUE_ADDRESS_ mutable order_t own_order_ {};

    /** The order every partition is a member of, so a stamp means the same thing in each: this
     *  set's own, or the one it was built into and shares with other stores. */
    order_t *order_ {&own_order_};

    /** Held rather than default-constructed per call: a hasher carrying state answers differently
     *  from a fresh one, so rebuilding it would discard what the store was given. */
    SMASHTABLE_NO_UNIQUE_ADDRESS_ hash_t hasher_ {};

    /** Held rather than default-constructed per call, for the same reason @c hasher_ is: a stateful
     *  comparator loses what the store was given if it is rebuilt fresh. */
    SMASHTABLE_NO_UNIQUE_ADDRESS_ comparator_t comparator_ {};

    friend class transaction_t;

    partitioned_store(partitions_t &&parts, hash_t const &hasher = {}, comparator_t const &comparator = {}) noexcept
        : partitions_(std::move(parts)), hasher_(hasher), comparator_(comparator) {
        seat_order_in_parts_();
    }

    /**
     *  @warning @p other must have no open transaction and no other thread touching it.
     */
    partitioned_store &operator=(partitioned_store &&other) noexcept {
        every_part_lock<unique_lock_t> _ {mutexes_};
        partitions_ = std::move(other.partitions_);
        adopt_order_of_(other);
        hasher_ = other.hasher_;
        comparator_ = other.comparator_;
        return *this;
    }

    /** Seats this set's order in every partition, which is what makes them one snapshot. */
    void seat_order_in_parts_() noexcept {
        if constexpr (requires(inner_store_t &part) { part.join_order(*order_); })
            for (inner_store_t &part : partitions_) part.join_order(*order_);
    }

    /** Takes over @p other's place in its order, and its stamps and readers where the order was
     *  its own, then re-points the partitions that held them. */
    void adopt_order_of_(partitioned_store &other) noexcept {
        bool const shared = other.order_ != &other.own_order_;
        order_ = shared ? other.order_ : &own_order_;
        if constexpr (a_store_in_a_shared_order<inner_store_t>)
            if (!shared) own_order_.adopt(other.own_order_);
        seat_order_in_parts_();
    }

    /**
     *  @brief Opens one transaction per partition at @p snapshot, which @p claim already pins, or
     *      none at all.
     *
     *  A stamped part opens on that one snapshot and on one generation drawn here: reading two
     *  partitions at two stamps is what would make the snapshot a lie, and a commit landing between
     *  two of these locks is exactly how that would happen.
     */
    expected<transaction_t> open_transaction_(typename order_t::snapshot_claim_t &&claim,
                                              [[maybe_unused]] generation_t snapshot) noexcept {
        [[maybe_unused]] generation_t generation = 0;
        if constexpr (a_store_in_a_shared_order<inner_store_t>) generation = order_->next_generation();
        return open_transaction_(std::move(claim), opened_at_t {snapshot, generation});
    }

    /** The same, at a generation already drawn. */
    expected<transaction_t> open_transaction_(typename order_t::snapshot_claim_t &&claim,
                                              [[maybe_unused]] opened_at_t opened) noexcept {
        // Ascending order, one lock at a time, like every other all-partition walk here.
        auto maybe = generate_array_safely<inner_transaction_t, partitions_k>([&](std::size_t partition_index) {
            writing_part_lock_t lock {mutexes_[partition_index], epochs_[partition_index].writes};
            if constexpr (a_store_in_a_shared_order<inner_store_t>)
                return partitions_[partition_index].transaction_at(opened);
            else return partitions_[partition_index].transaction();
        });
        if (!maybe) return maybe.status();

        return transaction_t(*this, std::move(*maybe), std::move(claim));
    }

    static expected<partitions_t> new_parts() noexcept {
        return generate_array_safely<inner_store_t, partitions_k>([](std::size_t) { return inner_store_t::make(); });
    }

    static expected<partitions_t> new_parts(comparator_t const &comparator) noexcept {
        // Backends differ in whether they also take an allocator here, so the shape is detected rather
        // than assumed - a tree seeds both policies, a `std::set`-backed store only the comparator.
        return generate_array_safely<inner_store_t, partitions_k>([&](std::size_t) {
            if constexpr (requires { inner_store_t::make(comparator, typename inner_store_t::allocator_t {}); })
                return inner_store_t::make(comparator, typename inner_store_t::allocator_t {});
            else return inner_store_t::make(comparator);
        });
    }

    template <typename allocator_type_>
    static expected<partitions_t> new_parts(comparator_t const &comparator, allocator_type_ const &allocator) noexcept {
        return generate_array_safely<inner_store_t, partitions_k>(
            [&](std::size_t) { return inner_store_t::make(comparator, allocator); });
    }

    template <typename allocator_type_>
    static expected<partitions_t> new_parts_sharing(allocator_type_ const &allocator) noexcept {
        return generate_array_safely<inner_store_t, partitions_k>(
            [&](std::size_t) { return inner_store_t::make(allocator); });
    }

  public:
    partitioned_store() noexcept(std::is_nothrow_default_constructible_v<comparator_t>)
        requires std::is_default_constructible_v<comparator_t>
    {
        seat_order_in_parts_();
    }

    /** Builds an empty store into @p order, which it shares with every other store built into it,
     *  so a @c transaction_group over them publishes under one stamp. */
    explicit partitioned_store(order_t &order) noexcept
        requires a_store_in_a_shared_order<inner_store_t>
        : order_(&order) {
        seat_order_in_parts_();
    }

    /**
     *  @warning @p other must have no open transaction and no other thread touching it.
     */
    partitioned_store(partitioned_store &&other) noexcept
        : partitions_(std::move(other.partitions_)), hasher_(other.hasher_), comparator_(other.comparator_) {
        adopt_order_of_(other);
    }

    /** How many entries the partitions hold together, read with every partition held shared. */
    [[nodiscard]] std::size_t size() const noexcept {
        std::size_t total = 0;
        every_part_lock<shared_lock_t> _ {mutexes_};
        for (auto const &part : partitions_) total += part.size();
        return total;
    }

    /** Whether every partition is empty. */
    [[nodiscard]] bool empty() const noexcept { return size() == 0; }

    /** Builds a store with every partition allocated, reporting a failed allocation as a status. */
    static expected<partitioned_store> make() noexcept {
        auto [parts, status] = new_parts();
        if (failed(status)) return status;
        return partitioned_store {std::move(parts)};
    }

    /**
     *  @brief Builds a store whose every partition shares one comparator and one hasher.
     *  @param[in] comparator The instance every comparison consults, within and across partitions.
     *  @param[in] hasher The instance that maps an identifier to its partition.
     *  @return The store.
     *
     *  @par Statuses:
     *  - Any status a partition's @c make returns passes through unchanged.
     */
    static expected<partitioned_store> make(comparator_t const &comparator, hash_t const &hasher) noexcept {
        expected<partitions_t> parts = new_parts(comparator);
        if (!parts) return parts.status();
        return partitioned_store {std::move(*parts), hasher, comparator};
    }

    /**
     *  @brief Builds a store whose every partition allocates through a copy of @p allocator.
     *  @param[in] allocator Copied once per partition, so a stateful one accounts for each apart.
     *  @return The store.
     *
     *  @par Statuses:
     *  - Any status a partition's @c make returns passes through unchanged.
     */
    template <typename allocator_type_>
        requires requires(allocator_type_ const &allocator) { inner_store_t::make(allocator); }
    static expected<partitioned_store> make(allocator_type_ const &allocator) noexcept {
        auto [parts, status] = new_parts_sharing(allocator);
        if (failed(status)) return status;
        return partitioned_store {std::move(parts)};
    }

    /**
     *  @brief Builds partitions sharing a comparator, a hasher and copies of one allocator.
     *  @param[in] comparator Comparator shared by every partition.
     *  @param[in] hasher Hasher routing a key to its partition.
     *  @param[in] allocator Copied once per partition, so a stateful one accounts for each apart.
     *  @return The store.
     *
     *  @par Statuses:
     *  - Any status a partition's @c make returns passes through unchanged.
     */
    template <typename allocator_type_>
        requires requires(comparator_t const &comparator, allocator_type_ const &allocator) {
            inner_store_t::make(comparator, allocator);
        }
    static expected<partitioned_store> make(comparator_t const &comparator, hash_t const &hasher,
                                            allocator_type_ const &allocator) noexcept {
        expected<partitions_t> parts = new_parts(comparator, allocator);
        if (!parts) return parts.status();
        return partitioned_store {std::move(*parts), hasher, comparator};
    }

    /** Opens one transaction per partition, or none at all. Each partition is taken exclusively
     *  while its transaction is built, since opening one reads the live container and draws a fresh
     *  generation from it. */
    expected<transaction_t> transaction() noexcept {
        typename order_t::snapshot_claim_t claim;
        [[maybe_unused]] generation_t snapshot = 0;
        if constexpr (a_store_in_a_shared_order<inner_store_t>) snapshot = order_->take_snapshot(claim);
        return open_transaction_(std::move(claim), snapshot);
    }

    /**
     *  @brief Opens one transaction per partition at a snapshot and a generation a group drew.
     *
     *  Registers nothing: the group's claim pins the snapshot for every store it spans, so the
     *  transaction must not outlive the group.
     */
    expected<transaction_t> transaction_at(opened_at_t opened) noexcept
        requires a_store_in_a_shared_order<inner_store_t>
    {
        return open_transaction_({}, opened);
    }

    /**
     *  @brief Opens a transaction reading every partition at @p reader's stamp, not the newest one.
     *
     *  The transaction takes a claim of its own beside the reader's, so either may close first. Its
     *  reads and writes are validated at commit against everything published after that stamp,
     *  exactly as a fresh transaction's are against its own: from @c serializable_k up every read,
     *  at @c snapshot_k what it watched and wrote.
     */
    expected<transaction_t> transaction(reader_t const &reader) noexcept
        requires inner_reads_at_a_stamp_k
    {
        assert(reader.store_ == this && "a transaction adopts the stamp of a reader of its own store");
        typename order_t::snapshot_claim_t claim;
        generation_t const snapshot = order_->share_snapshot(reader.claim_, claim);
        return open_transaction_(std::move(claim), snapshot);
    }

    /** Opens a reader pinned at the newest published stamp, which records and settles nothing. */
    [[nodiscard]] reader_t reader() const noexcept
        requires inner_reads_at_a_stamp_k
    {
        return reader_t {*this};
    }

    /** A reader at @p stamp that registers nothing, for a store sharing its order with the reader
     *  or transaction whose claim pins @p stamp, and which it must not outlive. */
    [[nodiscard]] reader_t reader_at(generation_t stamp) const noexcept
        requires inner_reads_at_a_stamp_k
    {
        return reader_t {*this, stamp};
    }

    /** The order this store is a member of, which it owns unless it was built into a shared one. */
    [[nodiscard]] order_t &order() noexcept
        requires a_store_in_a_shared_order<inner_store_t>
    {
        return *order_;
    }

    /** The order every partition draws stamps from, read-only. */
    [[nodiscard]] order_t const &order() const noexcept
        requires a_store_in_a_shared_order<inner_store_t>
    {
        return *order_;
    }

    /** Inserts or overwrites @p element in its partition, under that partition's lock. */
    status_t upsert(value_t &&element) noexcept {
        std::size_t partition_index = bucket_(element);
        writing_part_lock_t _ {mutexes_[partition_index], epochs_[partition_index].writes};
        return partitions_[partition_index].upsert(std::move(element));
    }

    /**
     *  @brief Removes one element, reporting whether it was there. Touches only the partition that
     *      owns the key, so the rest stay unlocked.
     *  @param[in] comparable Anything the inner store compares against, convertible to identifiers.
     *  @param[in] callback_found Receives the element that was removed.
     *  @param[in] callback_missing Fires when no such element existed.
     *
     *  @par Statuses:
     *  - @c key_not_found_k The element is absent, so the answer is available without a second
     *    probe.
     *  - Any other status the owning partition's @c erase returns passes through unchanged.
     */
    template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
              typename callback_missing_type_ = no_op_t>
    status_t erase(comparable_type_ &&comparable, callback_found_type_ &&callback_found = {},
                   callback_missing_type_ &&callback_missing = {}) noexcept {
        std::size_t partition_index = bucket_(comparable);
        writing_part_lock_t _ {mutexes_[partition_index], epochs_[partition_index].writes};
        return partitions_[partition_index].erase(std::forward<comparable_type_>(comparable),
                                                  std::forward<callback_found_type_>(callback_found),
                                                  std::forward<callback_missing_type_>(callback_missing));
    }

    /** Which partition owns @p comparable, so a bulk writer buckets its rows by partition. */
    template <typename comparable_type_ = identifier_t>
    std::size_t partition_of(comparable_type_ const &comparable) const noexcept {
        return bucket_(comparable);
    }

    /** Inserts or overwrites every element of a range through one transaction. */
    template <a_readable_iterator elements_begin_type_,
              an_iterator_sentinel<elements_begin_type_> elements_end_type_ = elements_begin_type_>
    status_t upsert(elements_begin_type_ begin, elements_end_type_ end) noexcept {
        // This might be implemented more efficiently, but using
        // a transaction beneath looks like the most straightforward approach.
        auto opened = transaction();
        // A transaction that cannot open failed to allocate its per-partition state; nothing was
        // compared against anything, so this is not a serialization conflict.
        if (!opened) return out_of_memory_heap_k;
        status_t const staged = stage_each<value_t>(
            begin, end, [&](value_t &&candidate) noexcept { return opened->upsert(std::move(candidate)); });
        if (failed(staged)) return staged;
        if (status_t const sealed = opened->stage(); failed(sealed)) return sealed;
        return opened->commit();
    }

    /** Looks @p comparable up in its partition, under that partition's shared lock. */
    template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
              typename callback_missing_type_ = no_op_t>
    status_t find(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                  callback_missing_type_ &&callback_missing = {}) const noexcept {
        std::size_t partition_index = bucket_(comparable);
        shared_lock_t _ {mutexes_[partition_index]};
        return partitions_[partition_index].find(std::forward<comparable_type_>(comparable),
                                                 std::forward<callback_found_type_>(callback_found),
                                                 std::forward<callback_missing_type_>(callback_missing));
    }

    /** Whether @p comparable is there, asking only the partition that owns it. */
    template <typename comparable_type_ = identifier_t>
    expected<bool> contains(comparable_type_ &&comparable) const noexcept {
        std::size_t partition_index = bucket_(comparable);
        shared_lock_t _ {mutexes_[partition_index]};
        return partitions_[partition_index].contains(std::forward<comparable_type_>(comparable));
    }

    /** Number of elements matching @p comparable, which is 0 or 1 for unique keys. */
    template <typename comparable_type_ = identifier_t>
    expected<std::size_t> count(comparable_type_ &&comparable) const noexcept {
        auto const [present, status] = contains(std::forward<comparable_type_>(comparable));
        if (failed(status)) return status;
        return present ? std::size_t {1} : std::size_t {0};
    }

    /** Inserts one element only if its key is absent, leaving an incumbent untouched. */
    status_t insert_if_missing(value_t &&element) noexcept {
        std::size_t partition_index = bucket_(element);
        writing_part_lock_t lock {mutexes_[partition_index], epochs_[partition_index].writes};
        return partitions_[partition_index].insert_if_missing(std::move(element));
    }

    /**
     *  @brief Inserts one element, saying which of the two happened rather than leaving it implied.
     *  @param[in] element The element to insert.
     *  @param[in] callback_inserted Receives the element once stored.
     *  @param[in] callback_existing Receives the element present, which declined the insert.
     */
    template <typename callback_inserted_type_, typename callback_existing_type_>
    status_t insert_if_missing(value_t &&element, callback_inserted_type_ &&callback_inserted,
                               callback_existing_type_ &&callback_existing) noexcept {
        std::size_t partition_index = bucket_(element);
        writing_part_lock_t lock {mutexes_[partition_index], epochs_[partition_index].writes};
        return partitions_[partition_index].insert_if_missing(std::move(element),
                                                              std::forward<callback_inserted_type_>(callback_inserted),
                                                              std::forward<callback_existing_type_>(callback_existing));
    }

    /** Inserts one element, refusing with the inner store's own status when the key is taken. One
     *  key lives in one partition, so the refusal is decided under a single lock and carries the
     *  inner store's promise whole. */
    status_t insert(value_t &&element) noexcept
        requires a_store_with_insert<inner_store_t>
    {
        std::size_t partition_index = bucket_(element);
        writing_part_lock_t _ {mutexes_[partition_index], epochs_[partition_index].writes};
        return partitions_[partition_index].insert(std::move(element));
    }

    /**
     *  @brief Inserts one element, saying which of the two happened rather than leaving it implied.
     *  @param[in] element The element to insert.
     *  @param[in] callback_inserted Receives the element once stored.
     *  @param[in] callback_existing Receives the element present, which refused the insert.
     */
    template <typename callback_inserted_type_, typename callback_existing_type_>
    status_t insert(value_t &&element, callback_inserted_type_ &&callback_inserted,
                    callback_existing_type_ &&callback_existing) noexcept
        requires a_store_with_insert_naming_occupant<inner_store_t>
    {
        std::size_t partition_index = bucket_(element);
        writing_part_lock_t _ {mutexes_[partition_index], epochs_[partition_index].writes};
        return partitions_[partition_index].insert(std::move(element),
                                                   std::forward<callback_inserted_type_>(callback_inserted),
                                                   std::forward<callback_existing_type_>(callback_existing));
    }

    /** Writes one element only if its key is already taken, refusing to create one. */
    status_t update(value_t &&element) noexcept
        requires a_store_with_update<inner_store_t>
    {
        std::size_t partition_index = bucket_(element);
        writing_part_lock_t _ {mutexes_[partition_index], epochs_[partition_index].writes};
        return partitions_[partition_index].update(std::move(element));
    }

    /**
     *  @brief Inserts every element of [ @p begin, @p end ) whose key is free, keeping incumbents.
     *
     *  All-or-nothing across every partition the batch reaches: nothing is visible until the
     *  commit, and a refusal before it unwinds every reservation the batch took. Writing element by
     *  element under a partition lock would publish a prefix another thread could read.
     */
    template <a_readable_iterator elements_begin_type_,
              an_iterator_sentinel<elements_begin_type_> elements_end_type_ = elements_begin_type_>
    status_t insert_if_missing(elements_begin_type_ begin, elements_end_type_ end) noexcept {
        auto opened = transaction();
        // A transaction that cannot open failed to allocate its per-partition state; nothing was
        // compared against anything, so this is not a serialization conflict.
        if (!opened) return out_of_memory_heap_k;
        status_t const staged = stage_each<value_t>(
            begin, end, [&](value_t &&candidate) noexcept { return opened->insert_if_missing(std::move(candidate)); });
        if (failed(staged)) return staged;
        if (status_t const sealed = opened->stage(); failed(sealed)) return sealed;
        return opened->commit();
    }

    /** The first element ordered strictly after @p comparable, which may live in any partition. */
    template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
              typename callback_missing_type_ = no_op_t>
    status_t upper_bound(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                         callback_missing_type_ &&callback_missing = {}) const noexcept
        requires a_store_with_upper_bound<inner_store_t>
    {
        status_t seeded = success_k;
        status_t const merged = first_merged_(
            comparator_, partitions_, mutexes_,
            [&](std::size_t partition_index, auto &&fill) noexcept {
                seeded = first_failure(seeded, partitions_[partition_index].upper_bound(comparable, fill, no_op_t {}));
            },
            std::forward<callback_found_type_>(callback_found), std::forward<callback_missing_type_>(callback_missing));
        return first_failure(seeded, merged);
    }

    /**
     *  @brief The smallest member of the merged order, which may live in any partition.
     *
     *  Every partition is held shared for the one answer, so the minimum and the read of it happen
     *  at the same moment rather than in two probes a writer can slip between.
     */
    template <typename callback_found_type_ = no_op_t, typename callback_missing_type_ = no_op_t>
    status_t smallest(callback_found_type_ &&callback_found,
                      callback_missing_type_ &&callback_missing = {}) const noexcept
        requires a_store_with_both_bounds<inner_store_t> && (a_store_with_a_merged_walk<inner_store_t>)
    {
        return first_merged_(comparator_, partitions_, mutexes_, seed_from_the_start_(),
                             std::forward<callback_found_type_>(callback_found),
                             std::forward<callback_missing_type_>(callback_missing));
    }

    /**
     *  @brief Removes the smallest member of the merged order and hands it over.
     *
     *  @warning Every partition is held @b exclusively for the one removal, because the winning
     *      partition must not lose its front between being chosen and being popped.
     *
     *  A pop-heavy workload therefore serializes against every other writer, the one operation here
     *  that sharding cannot make cheaper.
     */
    template <typename callback_found_type_ = no_op_t, typename callback_missing_type_ = no_op_t>
    status_t pop_smallest(callback_found_type_ &&callback_found = {},
                          callback_missing_type_ &&callback_missing = {}) noexcept
        requires a_store_with_both_bounds<inner_store_t> && a_store_with_pop_smallest<inner_store_t> &&
                 (a_store_with_a_merged_walk<inner_store_t>)
    {
        every_part_lock<unique_lock_t> _ {mutexes_};
        std::size_t chosen = partitions_k;
        status_t const walked = walk_merged_(comparator_, partitions_, seed_from_the_start_(),
                                             [&](std::size_t partition_index, identifier_t const &) noexcept {
                                                 chosen = partition_index;
                                                 return walk_control_t::halt_k;
                                             });
        if (failed(walked)) return walked;
        if (chosen == partitions_k) {
            callback_missing();
            return status_t::key_not_found_k;
        }
        // The partition holding the least front holds the least member, so its own pop is the answer.
        return partitions_[chosen].pop_smallest(std::forward<callback_found_type_>(callback_found),
                                                std::forward<callback_missing_type_>(callback_missing));
    }

    /** Copies out the smallest member and removes it, or reports @c key_not_found_k. */
    expected<value_t> pop_smallest_copy() noexcept
        requires a_store_with_both_bounds<inner_store_t> && a_store_with_pop_smallest<inner_store_t> &&
                 (a_store_with_a_merged_walk<inner_store_t>)
    {
        expected<value_t> result {status_t::key_not_found_k};
        status_t const popped =
            pop_smallest([&](value_t const &value) noexcept { result = copy_safely(value); }, no_op_t {});
        if (failed(popped)) return popped;
        return result;
    }

    /** Copies out the smallest member, or reports @c key_not_found_k. */
    expected<value_t> smallest_copy() const noexcept
        requires a_store_with_both_bounds<inner_store_t> && (a_store_with_a_merged_walk<inner_store_t>)
    {
        expected<value_t> result {status_t::key_not_found_k};
        status_t const looked_up =
            smallest([&](value_t const &value) noexcept { result = copy_safely(value); }, no_op_t {});
        if (failed(looked_up)) return looked_up;
        return result;
    }

    /**
     *  @brief The first element at or after @p comparable, which may live in any partition.
     *
     *  Every partition is asked for its own bound under one set of locks, so the exact match and
     *  the cross-partition minimum are read at the same moment rather than in two probes a writer
     *  can slip between.
     */
    template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
              typename callback_missing_type_ = no_op_t>
    status_t lower_bound(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                         callback_missing_type_ &&callback_missing = {}) const noexcept
        requires a_store_with_lower_bound<inner_store_t>
    {
        status_t seeded = success_k;
        status_t const merged = first_merged_(
            comparator_, partitions_, mutexes_,
            [&](std::size_t partition_index, auto &&fill) noexcept {
                seeded = first_failure(seeded, partitions_[partition_index].lower_bound(comparable, fill, no_op_t {}));
            },
            std::forward<callback_found_type_>(callback_found), std::forward<callback_missing_type_>(callback_missing));
        return first_failure(seeded, merged);
    }

    /** Copies out the member equal to @p comparable, or reports @c key_not_found_k. */
    template <typename comparable_type_ = identifier_t>
    expected<value_t> find_copy(comparable_type_ &&comparable) const noexcept {
        expected<value_t> result {status_t::key_not_found_k};
        status_t const looked_up = find(
            std::forward<comparable_type_>(comparable),
            [&](value_t const &value) noexcept { result = copy_safely(value); }, no_op_t {});
        if (failed(looked_up)) return looked_up;
        return result;
    }

    /** Copies out the first element ordered at or after @p comparable. */
    template <typename comparable_type_ = identifier_t>
    expected<value_t> lower_bound_copy(comparable_type_ &&comparable) const noexcept
        requires a_store_with_lower_bound<inner_store_t>
    {
        expected<value_t> result {status_t::key_not_found_k};
        status_t const bounded = lower_bound(
            std::forward<comparable_type_>(comparable),
            [&](value_t const &value) noexcept { result = copy_safely(value); }, no_op_t {});
        if (failed(bounded)) return bounded;
        return result;
    }

    /** Copies out the first element ordered strictly after @p comparable. */
    template <typename comparable_type_ = identifier_t>
    expected<value_t> upper_bound_copy(comparable_type_ &&comparable) const noexcept
        requires a_store_with_upper_bound<inner_store_t>
    {
        expected<value_t> result {status_t::key_not_found_k};
        status_t const bounded = upper_bound(
            std::forward<comparable_type_>(comparable),
            [&](value_t const &value) noexcept { result = copy_safely(value); }, no_op_t {});
        if (failed(bounded)) return bounded;
        return result;
    }

    /**
     *  @brief Hands @p callback every member of [ @p lower, @p upper ) in one ascending order.
     *
     *  The partitions are merged rather than concatenated, so the sequence is the one an ordered
     *  container promises whatever the key's hash happened to be. Each element costs a comparison
     *  per partition and one descent to refill the front it came from, against the single iterator
     *  step a concatenated walk would take - the price of the order being right.
     *
     *  @note A callback answering @c walk_control_t stops the walk where it says to.
     *  @warning Every partition is held shared for the length of the walk, so every writer waits,
     *      and @p callback runs under all of them: reaching back into this store deadlocks.
     */
    template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
              typename callback_type_ = no_op_t>
    status_t range(lower_type_ &&lower, upper_type_ &&upper, callback_type_ &&callback) const noexcept
        requires a_store_with_range<inner_store_t>
    {
        every_part_lock<shared_lock_t> _ {mutexes_};
        return walk_merged_(
            comparator_, partitions_,
            [&](std::size_t partition_index, auto &&fill) noexcept {
                [[maybe_unused]] status_t const seeded =
                    partitions_[partition_index].lower_bound(lower, fill, no_op_t {});
            },
            [&](std::size_t partition_index, identifier_t const &key) noexcept {
                if (!comparator_(key, upper)) return walk_control_t::halt_k;
                walk_control_t control = walk_control_t::resume_k;
                [[maybe_unused]] status_t const answered = partitions_[partition_index].find(
                    key, [&](value_t const &element) noexcept { control = hand_over(callback, element); }, no_op_t {});
                return control;
            });
    }

    /**
     *  @brief Hands @p callback every member of ( @p until, @p from ] in one descending order, the
     *      merge @c range runs, greatest first. Either bound may be @c unbounded.
     *  @note A callback answering @c walk_control_t stops the walk where it says to.
     *  @warning Every partition is held shared for the length of the walk, as @c range holds them.
     */
    template <typename from_type_ = identifier_t, typename until_type_ = identifier_t,
              typename callback_type_ = no_op_t>
    status_t range(from_type_ const &from, until_type_ const &until, callback_type_ &&callback,
                   descending_t) const noexcept
        requires a_store_with_descending_range<inner_store_t>
    {
        every_part_lock<shared_lock_t> _ {mutexes_};
        return range_merged_down_(comparator_, partitions_, from, until, callback);
    }

    /**
     *  @brief Erases the half-open range from every partition.
     *
     *  Over parts in one order one stamp covers the window, so no reader sees it half-erased.
     *
     *  @par Statuses:
     *  - Any status a partition's @c erase_range returns passes through as @c erase_range_policy_k
     *    scopes it: the first refusal where parts publish under a stamp, publishing nothing, and
     *    elsewhere the last, after every partition was tried and an unreported subset erased.
     */
    template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
              typename callback_type_ = no_op_t>
    status_t erase_range(lower_type_ &&lower, upper_type_ &&upper, callback_type_ &&callback = {}) noexcept
        requires a_store_with_erase_range<inner_store_t>
    {
        if constexpr (inner_publishes_under_a_stamp_k)
            return publish_every_part_([&](typename inner_store_t::publication_t &part) noexcept {
                return part.erase_range(lower, upper, callback);
            });
        else
            return for_all<unique_lock_t, locking_policy_t::all_at_once_k, refusal_policy_t::attempt_every_k>(
                partitions_, mutexes_,
                [&](inner_store_t &part) noexcept { return part.erase_range(lower, upper, callback); });
    }

    /**
     *  @brief Erases every element at or after @p lower from every partition.
     *
     *  @par Statuses:
     *  - Any status a partition's @c erase_from returns passes through unchanged, scoped by the
     *    policy @c erase_from_policy_k exactly as @c erase_range scopes its own.
     */
    template <typename lower_type_ = identifier_t, typename callback_type_ = no_op_t>
    status_t erase_from(lower_type_ &&lower, callback_type_ &&callback = {}) noexcept
        requires a_store_with_erase_from<inner_store_t>
    {
        if constexpr (inner_publishes_under_a_stamp_k)
            return publish_every_part_(
                [&](typename inner_store_t::publication_t &part) noexcept { return part.erase_from(lower, callback); });
        else
            return for_all<unique_lock_t, locking_policy_t::all_at_once_k, refusal_policy_t::attempt_every_k>(
                partitions_, mutexes_, [&](inner_store_t &part) noexcept { return part.erase_from(lower, callback); });
    }

    /**
     *  @brief Erases every element before @p upper from every partition.
     *
     *  @par Statuses:
     *  - Any status a partition's @c erase_up_to returns passes through unchanged, scoped by the
     *    policy @c erase_up_to_policy_k exactly as @c erase_range scopes its own.
     */
    template <typename upper_type_ = identifier_t, typename callback_type_ = no_op_t>
    status_t erase_up_to(upper_type_ &&upper, callback_type_ &&callback = {}) noexcept
        requires a_store_with_erase_up_to<inner_store_t>
    {
        if constexpr (inner_publishes_under_a_stamp_k)
            return publish_every_part_([&](typename inner_store_t::publication_t &part) noexcept {
                return part.erase_up_to(upper, callback);
            });
        else
            return for_all<unique_lock_t, locking_policy_t::all_at_once_k, refusal_policy_t::attempt_every_k>(
                partitions_, mutexes_, [&](inner_store_t &part) noexcept { return part.erase_up_to(upper, callback); });
    }

    /**
     *  @brief Rewrites the mapped side over [ @p lower, @p upper ) in every partition.
     *
     *  Every partition is held exclusively for the length of the walk, as @c erase_range holds
     *  them, so the window is revised as one write rather than sixteen; over parts in one order it
     *  also goes out under one stamp, so no reader sees it half revised.
     *
     *  @param[in] lower Lower bound (inclusive).
     *  @param[in] upper Upper bound (exclusive).
     *  @param[in] callback Invoked with (key const &, mapped &) per element. Must be @c noexcept.
     *
     *  @par Statuses:
     *  - Any status a partition's @c update_range returns passes through unchanged, scoped by the
     *    policy @c update_range_policy_k exactly as @c erase_range scopes its own. A partition
     *    whose own walk cannot fail always succeeds.
     */
    template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
              typename callback_type_ = no_op_t>
    status_t update_range(lower_type_ &&lower, upper_type_ &&upper, callback_type_ &&callback) noexcept
        requires a_store_with_update_range<inner_store_t>
    {
        if constexpr (inner_publishes_under_a_stamp_k)
            return publish_every_part_([&](typename inner_store_t::publication_t &part) noexcept {
                return part.update_range(lower, upper, callback);
            });
        else
            return for_all<unique_lock_t, locking_policy_t::all_at_once_k, refusal_policy_t::attempt_every_k>(
                partitions_, mutexes_,
                [&](inner_store_t &part) noexcept { return part.update_range(lower, upper, callback); });
    }

    /**
     *  @brief Hands @p callback every member the store holds, in no particular order.
     *
     *  One partition is locked shared at a time, ascending, as @c sample_reservoir takes them -
     *  holding all sixteen for the length of an enumeration would stall every writer in the store
     *  for as long as the caller takes to consume it.
     *
     *  What that buys and what it costs, stated rather than left to be inferred: a key's partition
     *  is fixed by its hash and never changes, so an element present in the store for the whole
     *  walk is visited @b exactly @b once - it cannot be missed by being moved ahead of the cursor,
     *  nor seen twice by being moved behind it, and the partition holding it is locked while it is
     *  read. An element inserted or erased during the walk @b may @b or @b may @b not be seen,
     *  according to whether its partition had already been visited. The first guarantee is the one
     *  a caller enumerating a container depends on; the second is the one it has to tolerate.
     *
     *  @note A callback answering @c walk_control_t stops the walk where it says to, leaving the
     *      partitions above the one it stopped in unvisited.
     */
    template <typename callback_type_ = no_op_t>
    status_t for_each(callback_type_ &&callback) const noexcept
        requires a_store_with_for_each<inner_store_t>
    {
        // One snapshot, then one partition lock at a time against it: a commit spanning the partitions
        // is wholly below the snapshot or wholly above it, so the walk cannot meet half of one. Holding
        // every lock instead would stall every writer for as long as the caller takes to consume.
        if constexpr (a_store_in_a_shared_order<inner_store_t>) {
            auto reader = const_cast<partitioned_store &>(*this).transaction();
            if (!reader) return reader.status();
            return reader->for_each(std::forward<callback_type_>(callback));
        }
        else {
            // No order to draw from, which is why `isolation_k` answers `read_committed_k` here.
            for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index) {
                shared_lock_t lock {mutexes_[partition_index]};
                walk_control_t control = walk_control_t::resume_k;
                status_t const visited = partitions_[partition_index].for_each([&](value_t const &element) noexcept {
                    control = hand_over(callback, element);
                    return control;
                });
                if (failed(visited)) return visited;
                if (control == walk_control_t::halt_k) return success_k;
            }
            return success_k;
        }
    }

    /**
     *  @brief Frees every version no reader can still reach, one partition at a time.
     *  @return How many versions were reclaimed across all partitions.
     *
     *  @par Statuses:
     *  - Any status a partition's @c vacuum returns passes through unchanged. A partition whose
     *    sweep cannot refuse always answers with a count.
     */
    expected<std::size_t> vacuum() noexcept
        requires a_store_with_vacuum<inner_store_t>
    {
        std::size_t reclaimed = 0;
        // Ascending order, one partition at a time, like every other all-partition walk here.
        for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index) {
            writing_part_lock_t lock {mutexes_[partition_index], epochs_[partition_index].writes};
            auto const [one, status] = partitions_[partition_index].vacuum();
            if (failed(status)) return status;
            reclaimed += one;
        }
        return reclaimed;
    }

    /**
     *  @brief Frees the unreachable versions of every key in [ @p lower, @p upper ), one partition
     *      at a time.
     *  @return How many versions were reclaimed across all partitions.
     *
     *  @par Statuses:
     *  - Any status a partition's @c vacuum returns passes through unchanged.
     */
    template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t>
    expected<std::size_t> vacuum(lower_type_ &&lower, upper_type_ &&upper) noexcept
        requires a_store_with_vacuum_window<inner_store_t>
    {
        std::size_t reclaimed = 0;
        for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index) {
            writing_part_lock_t lock {mutexes_[partition_index], epochs_[partition_index].writes};
            auto const [one, status] = partitions_[partition_index].vacuum(lower, upper);
            if (failed(status)) return status;
            reclaimed += one;
        }
        return reclaimed;
    }

    /**
     *  @brief Hands @p callback_found the element at zero-based @p ordinal in merged order.
     *
     *  A partition knows only its own ordinals, so the global one is reached by merging the
     *  partitions rather than by descending a subtree count: linear in @p ordinal, not logarithmic
     *  in the size. Every partition is held shared for the length of that merge, so the position is
     *  answered against one order rather than sixteen probes.
     *
     *  @param[in] ordinal Zero-based position in merged order.
     *  @param[in] callback_found Callback to receive a @c value_t const &. Must be @c noexcept.
     *  @param[in] callback_missing Fires when fewer elements are there. Must be @c noexcept.
     */
    template <typename callback_found_type_ = no_op_t, typename callback_missing_type_ = no_op_t>
    status_t select(std::size_t ordinal, callback_found_type_ &&callback_found,
                    callback_missing_type_ &&callback_missing = {}) const noexcept
        requires a_store_with_select<inner_store_t>
    {
        every_part_lock<shared_lock_t> _ {mutexes_};
        std::size_t position = 0;
        bool delivered = false;
        status_t const walked = walk_merged_(comparator_, partitions_, seed_from_the_start_(),
                                             [&](std::size_t partition_index, identifier_t const &key) noexcept {
                                                 if (position++ != ordinal) return walk_control_t::resume_k;
                                                 [[maybe_unused]] status_t const answered =
                                                     partitions_[partition_index].find(key, callback_found, no_op_t {});
                                                 delivered = true;
                                                 return walk_control_t::halt_k;
                                             });
        if (failed(walked)) return walked;
        if (!delivered) callback_missing();
        return success_k;
    }

    /**
     *  @brief Hands @p callback_found how many elements the store orders before @p comparable.
     *      Counted by the same merge @c select walks, so it costs the rank rather than a descent.
     *  @param[in] comparable Any key comparable with stored entries.
     *  @param[in] callback_found Callback to receive a @c std::size_t. Must be @c noexcept.
     *  @param[in] callback_missing Fires when @p comparable is not there at all. Must be
     *      @c noexcept.
     */
    template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
              typename callback_missing_type_ = no_op_t>
    status_t rank(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                  callback_missing_type_ &&callback_missing = {}) const noexcept
        requires a_store_with_rank<inner_store_t>
    {
        every_part_lock<shared_lock_t> _ {mutexes_};
        std::size_t position = 0;
        bool found = false;
        status_t const walked = walk_merged_(comparator_, partitions_, seed_from_the_start_(),
                                             [&](std::size_t, identifier_t const &key) noexcept {
                                                 if (comparator_(key, comparable)) {
                                                     ++position;
                                                     return walk_control_t::resume_k;
                                                 }
                                                 found = !comparator_(comparable, key);
                                                 return walk_control_t::halt_k;
                                             });
        if (failed(walked)) return walked;
        if (found) callback_found(position);
        else callback_missing();
        return success_k;
    }

    /**
     *  @brief Hands one element of the range to @p callback, drawn from a single random partition.
     *
     *  @warning The draw is uniform only if every partition holds a similar number of in-range
     *      entries, and it takes one lock. The reservoir overload below walks all of them instead,
     *      so a call site that needs the whole range weighted correctly wants that one.
     */
    template <typename lower_type_, typename upper_type_, typename generator_type_, typename callback_type_ = no_op_t>
    status_t sample_one(lower_type_ &&lower, upper_type_ &&upper, generator_type_ &&generator,
                        callback_type_ &&callback) const noexcept
        requires a_store_with_sample_one<inner_store_t> &&
                 a_uniform_random_bit_generator<std::remove_cvref_t<generator_type_>>
    {
        std::size_t partition_index = generator() % partitions_k;
        shared_lock_t _ {mutexes_[partition_index]};
        return partitions_[partition_index].sample_one(
            std::forward<lower_type_>(lower), std::forward<upper_type_>(upper),
            std::forward<generator_type_>(generator), std::forward<callback_type_>(callback));
    }

    /**
     *  @brief Fills @p reservoir with up to @p reservoir_capacity elements of the range, weighting
     *      every partition by how many in-range entries it actually holds.
     *
     *  @warning One partition is locked at a time rather than all of them, so a writer moving an
     *      entry between partitions can have it sampled twice or not at all.
     */
    template <typename lower_type_, typename upper_type_, typename generator_type_,
              an_indexed_writable_iterator<value_t> output_iterator_type_>
    status_t sample_reservoir(lower_type_ &&lower, upper_type_ &&upper, generator_type_ &&generator, std::size_t &seen,
                              std::size_t reservoir_capacity, output_iterator_type_ &&reservoir) const noexcept
        requires a_store_with_sample_reservoir<inner_store_t> &&
                 a_uniform_random_bit_generator<std::remove_cvref_t<generator_type_>>
    {
        // Ascending order, blocking, like every other all-partition walk here.
        status_t sampled = success_k;
        for (std::size_t partition_index = 0; partition_index != partitions_k; ++partition_index) {
            shared_lock_t lock {mutexes_[partition_index]};
            // A partition that refuses leaves the reservoir short, so its cause outlives the loop.
            sampled = first_failure(sampled, partitions_[partition_index].sample_reservoir(
                                                 lower, upper, generator, seen, reservoir_capacity, reservoir));
        }
        return sampled;
    }

    /**
     *  @brief Empties every partition in place, stopping where one refuses.
     *
     *  Each partition clears itself rather than being replaced by a fresh one: a replacement leaves
     *  an open transaction referring to contents that are gone, and it would have to rebuild the
     *  comparator and allocator the partition was given.
     *
     *  @par Statuses:
     *  - Any status a partition's @c clear returns passes through unchanged and stops the walk,
     *    after which the partitions above the refusing one still hold everything they held.
     */
    status_t clear() noexcept {
        return for_all<unique_lock_t, locking_policy_t::one_at_a_time_k, refusal_policy_t::stop_at_first_k>(
            partitions_, mutexes_, [](inner_store_t &part) noexcept { return part.clear(); });
    }

    /**
     *  @brief Sizes every partition for its share of @p size, stopping where one refuses.
     *
     *  @par Statuses:
     *  - Any status a partition's @c reserve returns passes through unchanged and stops the walk,
     *    after which the partitions above the refusing one are sized as they were.
     */
    status_t reserve(std::size_t size) noexcept {
        return for_all<unique_lock_t, locking_policy_t::one_at_a_time_k, refusal_policy_t::stop_at_first_k>(
            partitions_, mutexes_, [size](inner_store_t &part) noexcept { return part.reserve(size / partitions_k); });
    }

    /** Hands @p callback every member equal to @p comparable, which one partition owns outright. */
    template <typename comparable_type_ = identifier_t, typename callback_type_ = no_op_t>
    status_t equal_range(comparable_type_ &&comparable, callback_type_ &&callback) const noexcept
        requires a_store_with_equal_range<inner_store_t>
    {
        std::size_t partition_index = bucket_(comparable);
        shared_lock_t _ {mutexes_[partition_index]};
        return partitions_[partition_index].equal_range(std::forward<comparable_type_>(comparable),
                                                        std::forward<callback_type_>(callback));
    }

    /** How many versions every partition holds together, published and staged alike. */
    [[nodiscard]] std::size_t versions_count() const noexcept
        requires a_store_with_versions_count<inner_store_t>
    {
        std::size_t counted = 0;
        every_part_lock<shared_lock_t> _ {mutexes_};
        for (auto const &part : partitions_) counted += part.versions_count();
        return counted;
    }

    /** How many versions of @p comparable are still held, by the one partition that owns it. */
    template <typename comparable_type_ = identifier_t>
    [[nodiscard]] std::size_t versions_count(comparable_type_ const &comparable) const noexcept
        requires a_store_with_versions_count<inner_store_t>
    {
        std::size_t partition_index = bucket_(comparable);
        shared_lock_t _ {mutexes_[partition_index]};
        return partitions_[partition_index].versions_count(comparable);
    }

    /** The newest snapshot no open transaction sits below, which is what @c vacuum prunes to. The
     *  oldest of the partitions' answers, so no partition prunes past a reader another still
     *  counts, which for partitions sharing one order is the single answer all of them give.
     *  Pruning frees no version committed above it, so a version walk from a stamp at or above
     *  the mark misses nothing. */
    [[nodiscard]] generation_t low_water_mark() const noexcept
        requires a_store_with_low_water_mark<inner_store_t>
    {
        every_part_lock<shared_lock_t> _ {mutexes_};
        generation_t oldest = partitions_[0].low_water_mark();
        for (auto const &part : partitions_)
            if (generation_t const one = part.low_water_mark(); one < oldest) oldest = one;
        return oldest;
    }

    /** Writes @p element whether or not its key is taken, spelled as a partition spells it. */
    status_t insert_or_assign(value_t &&element) noexcept
        requires a_store_with_insert_or_assign<inner_store_t>
    {
        std::size_t partition_index = bucket_(element);
        writing_part_lock_t _ {mutexes_[partition_index], epochs_[partition_index].writes};
        return partitions_[partition_index].insert_or_assign(std::move(element));
    }
};

#pragma region Aliases

/**
 *  @brief A set-shaped store sharded across independently locked partitions, spelled
 *      @c partitioned_set<monotonic_avl_set<key_t>>.
 *
 *  The wrapper is one class whichever shape it holds, so the shape is a constraint rather than a
 *  second spelling: naming the set alias over a store of mappings has no substitution, and neither
 *  does naming @c partitioned_map over a store of plain keys. Two aliases that accept the same
 *  arguments would name the same type and catch nothing.
 */
template <a_set_shaped_store set_store_type_, typename hash_type_ = hash<typename set_store_type_::identifier_t>,
          typename shared_mutex_type_ = spin_shared_mutex_t, std::size_t partitions_count_ = 16,
          typename order_type_ = basic_commit_order<partitions_count_>>
using partitioned_set =
    partitioned_store<set_store_type_, hash_type_, shared_mutex_type_, partitions_count_, order_type_>;

/** A map-shaped store sharded across independently locked partitions, spelled
 *  @c partitioned_map<monotonic_avl_map<key_t, value_t>>. */
template <a_map_shaped_store map_store_type_, typename hash_type_ = hash<typename map_store_type_::identifier_t>,
          typename shared_mutex_type_ = spin_shared_mutex_t, std::size_t partitions_count_ = 16,
          typename order_type_ = basic_commit_order<partitions_count_>>
using partitioned_map =
    partitioned_store<map_store_type_, hash_type_, shared_mutex_type_, partitions_count_, order_type_>;

#pragma endregion Aliases

} // namespace ashvardanian::smashtable
