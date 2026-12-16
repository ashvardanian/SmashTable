/**
 *  @file test/sharded_concurrency.hpp
 *  @author Ash Vardanian
 *  @date August 17, 2026
 *  @brief Suites for the thread-safety wrappers, each naming a defect that went on passing every
 *      other suite in the tree.
 *
 *  @section test_sharded_concurrency_scope Scope
 *
 *  Most of what is here drives @c partitioned_store, whose sixteen independently locked parts are
 *  what the defects lived between. @c test_locked_store_forwards_construction_and_writes drives
 *  @c locked_store instead, the single-mutex wrapper, where forwarding is the same question asked
 *  of one lock rather than sixteen.
 *
 *  @section test_sharded_concurrency_oracles Oracles
 *
 *  Most suites assert a concrete outcome. A threaded one folds its tallies into atomics its main
 *  thread reads after the join, and the few checks that do run inside a worker guard a status the
 *  very next line depends on, returning there rather than carrying a broken value forward.
 *
 *  Two are different. @c check_sharded_walks_never_race_erasures and
 *  @c check_sharded_lower_bound_probes_twice drive a walker reading a key an eraser is freeing,
 *  which nothing but ThreadSanitizer can see, so their tallies check that the probes ran and TSan
 *  is the oracle for what they found.
 *
 *  @section test_sharded_concurrency_threads Threading
 *
 *  Where the overlap has to be provable, a gate holds one side until the other is inside its loop,
 *  so a schedule that meant to cross the two cannot pass by running them one after the other.
 *  Several suites spawn no thread at all - a signature checked by @c static_assert, the bookkeeping
 *  of the builder that assembles a partition array, the forwarding of one wrapper, and the
 *  schedules whose transactions run one after another on the calling thread.
 *
 *  @section test_sharded_concurrency_levels Isolation Levels
 *
 *  A wrapper carries the level of the store beneath it, so what a suite may assert of a shard set
 *  depends on that store. The thresholds are @c whole_commits_from_k, @c repeatable_reads_from_k
 *  and @c validated_reads_from_k from @c test_consistency.hpp, and each is asserted from both
 *  sides: an anomaly a level permits is a promise that level makes. Only the wait a strict commit
 *  performs is one-sided, because the cheaper level answering sooner is a measurement, not a claim.
 */
#pragma once
#include <cstddef> // `std::size_t`
#include <cstdint> // `std::uint64_t`, `std::uintptr_t`

#include <atomic>      // `std::atomic`
#include <chrono>      // `std::chrono::milliseconds`
#include <iterator>    // `std::make_move_iterator`
#include <set>         // `std::set`
#include <string>      // `std::string`
#include <thread>      // `std::thread`
#include <type_traits> // `std::is_same`
#include <vector>      // `std::vector`

#include <smashtable/locked_store.hpp>

#include "harness.hpp"
#include "consistency.hpp"

namespace ashvardanian::smashtable::test {

#pragma region Sharded Concurrency

inline constexpr std::size_t sharded_threads_count_k = 4;

/**
 *  @brief A range walk is a read, and the wrapper must have no second overload that says otherwise.
 *
 *  Both wrappers once carried a non-const @c range differing from its const twin only in taking the
 *  lock exclusively, while handing the callback a @c value_t const & either way. A non-const handle
 *  binds the non-const overload, so every reader through one serialized - on the sharded wrapper by
 *  taking all sixteen mutexes. Binding the specialization is the assertion: it must convert to the
 *  const signature and to no non-const one, beside the descending overload taking a fourth tag.
 */
template <typename container_type_>
void check_range_walk_takes_partitions_shared() {

    using container_t = container_type_;
    using member_t = typename container_t::value_type;
    using probe_key_t = decltype(trivial_id_to_key<member_t>(0));
    using probe_callback_t = void (*)(typename container_t::value_t const &) noexcept;

    using const_range_t = status_t (container_t::*)(probe_key_t &&, probe_key_t &&, probe_callback_t &&) const noexcept;
    using mutable_range_t = status_t (container_t::*)(probe_key_t &&, probe_key_t &&, probe_callback_t &&) noexcept;
    [[maybe_unused]] const_range_t const range_member =
        &container_t::template range<probe_key_t, probe_key_t, probe_callback_t>;
    static_assert(
        !requires {
            static_cast<mutable_range_t>(&container_t::template range<probe_key_t, probe_key_t, probe_callback_t>);
        }, "range must be a single const overload, so a non-const handle still reads under a shared lock");
}

/**
 *  @brief Concurrent range walks crossing a writer that erases and refills whole spans.
 *
 *  @c range and @c erase_range hold every partition for the length of the walk, and each used to
 *  release them by hand - one unlock loop per call site, five of them, any of which an early return
 *  would have skipped. One guard now owns the release. ThreadSanitizer is the oracle; the returned
 *  status is checked because it was discarded before there was one.
 *
 *  A walk crossing the writer meets a span that is emptied or refilled, so its element count lands
 *  anywhere between half the span and all of it and cannot be pinned. What can is the half the
 *  writer never touches, which is asserted key by key after the join.
 */
template <typename container_type_>
void check_sharded_range_walks_share_partitions(std::size_t key_span = 256) {
    std::size_t const rounds = scaled_iterations(40);

    using container_t = container_type_;
    using member_t = typename container_t::value_type;

    check_range_walk_takes_partitions_shared<container_t>();
    // The one-mutex wrapper carried the same redundant pair, so it is checked over the same store.
    if constexpr (requires { typename container_t::inner_store_t; })
        check_range_walk_takes_partitions_shared<locked_store<typename container_t::inner_store_t>>();

    container_t container;
    std::vector<member_t> batch;
    batch.reserve(key_span);
    for (std::size_t identifier = 0; identifier < key_span; ++identifier)
        batch.push_back(trivial_id_to_member<member_t>(identifier, identifier));

    // A bulk upsert opens a transaction underneath, and a refusal there is an allocation failure -
    // never the serialization conflict this once reported.
    auto const seeded = container.upsert(std::make_move_iterator(batch.begin()), std::make_move_iterator(batch.end()));
    expect_equal(seeded, success_k);
    expect_true(seeded != status_t::consistency_k, "a bulk upsert that cannot open is out of memory, not in conflict");
    expect_equal(container.size(), key_span);

    std::atomic<std::size_t> elements_seen {0};
    std::vector<std::thread> threads;
    threads.reserve(sharded_threads_count_k + 1);

    // The writer empties a span and puts it back, so a walker holding the partitions shared has to
    // wait for it and it for them.
    threads.emplace_back([&]() noexcept {
        for (std::size_t round = 0; round != rounds; ++round) {
            [[maybe_unused]] status_t const cleared =
                container.erase_range(trivial_id_to_key<member_t>(0), trivial_id_to_key<member_t>(key_span / 2),
                                      [](auto const &) noexcept {});
            for (std::size_t identifier = 0; identifier < key_span / 2; ++identifier) {
                [[maybe_unused]] auto const restored =
                    container.upsert(trivial_id_to_member<member_t>(identifier, identifier));
            }
        }
    });

    for (std::size_t thread_index = 0; thread_index != sharded_threads_count_k; ++thread_index)
        threads.emplace_back([&]() noexcept {
            std::size_t counted = 0;
            for (std::size_t round = 0; round != rounds; ++round)
                expect_equal(container.range(trivial_id_to_key<member_t>(0), trivial_id_to_key<member_t>(key_span),
                                             [&](auto const &) noexcept { ++counted; }),
                             success_k);
            elements_seen += counted;
        });

    for (auto &thread : threads) thread.join();
    expect_true(elements_seen.load() != 0, "the walkers must have seen something, or this proves nothing");

    // The half the writer never touched is still whole, so a walk that skipped an unlock or lost an
    // element to the erasing writer would show here.
    for (std::size_t identifier = key_span / 2; identifier < key_span; ++identifier) {
        expect_equal(container.contains(trivial_id_to_key<member_t>(identifier)), true);
    }

    // Erasing everything reports a status now, and the collection must be empty afterwards.
    expect_equal(container.erase_range(trivial_id_to_key<member_t>(0), trivial_id_to_key<member_t>(key_span * 2)),
                 success_k);
    expect_equal(container.size(), std::size_t {0});
}

/**
 *  @brief @c lower_bound is an exact probe followed by a successor probe, each locked on its own.
 *
 *  Quiescent, the two-probe shape is invisible: an exact match answers itself and a missing key
 *  answers with its successor. Under a concurrent writer it is neither atomic nor repeatable, which
 *  is what the documented warning says and what this drives under ThreadSanitizer.
 */
template <typename container_type_>
void check_sharded_lower_bound_probes_twice(std::size_t key_span = 128) {
    std::size_t const rounds = scaled_iterations(60);

    using container_t = container_type_;
    using member_t = typename container_t::value_type;

    container_t container;
    for (std::size_t identifier = 0; identifier < key_span; identifier += 2)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier, identifier)), success_k);

    // Quiescent: the exact probe answers for an even key, the successor probe for an odd one.
    for (std::size_t identifier = 0; identifier + 2 < key_span; identifier += 2) {
        expect_equal(container.lower_bound_copy(trivial_id_to_key<member_t>(identifier)).status(), success_k,
                     "an element present at the bound is its own lower bound");
        expect_equal(container.lower_bound_copy(trivial_id_to_key<member_t>(identifier + 1)).status(), success_k,
                     "a bound between elements answers with the next one");
    }

    std::atomic<std::size_t> answers {0};
    std::vector<std::thread> threads;
    threads.reserve(sharded_threads_count_k + 1);

    threads.emplace_back([&]() noexcept {
        for (std::size_t round = 0; round != rounds; ++round)
            for (std::size_t identifier = 0; identifier < key_span; identifier += 2) {
                [[maybe_unused]] auto const erased = container.erase(trivial_id_to_key<member_t>(identifier));
                [[maybe_unused]] auto const restored =
                    container.upsert(trivial_id_to_member<member_t>(identifier, identifier));
            }
    });

    for (std::size_t thread_index = 0; thread_index != sharded_threads_count_k; ++thread_index)
        threads.emplace_back([&]() noexcept {
            std::size_t answered = 0;
            for (std::size_t round = 0; round != rounds; ++round)
                for (std::size_t identifier = 0; identifier < key_span; ++identifier)
                    if (container.lower_bound_copy(trivial_id_to_key<member_t>(identifier))) ++answered;
            answers += answered;
        });

    for (auto &thread : threads) thread.join();
    // A liveness guard, not the oracle: what this suite drives is a data race, which only
    // ThreadSanitizer can see. A zero here would mean the probes never ran.
    expect_true(answers.load() != 0, "the probes must have answered something, or this proves nothing");
}

/**
 *  @brief An erase-heavy writer against several walkers stepping the merged order.
 *
 *  Every ordered step of a sharded collection scans all partitions for the smallest successor and
 *  then re-reads it, and that re-read once ran with no partition lock held.
 *
 *  The oracle is ThreadSanitizer, because the race is a read of freed bytes rather than a wrong
 *  answer. A walker crossing the eraser breaks off wherever the churn leaves it, so how far the
 *  threaded walks get is not a number this can pin; only the post-join walk is asserted exactly.
 */
template <typename container_type_>
void check_sharded_walks_never_race_erasures(std::size_t key_span = 400) {
    std::size_t const rounds = scaled_iterations(200);

    using container_t = container_type_;
    using member_t = typename container_t::value_type;

    container_t container;
    for (std::size_t identifier = 0; identifier < key_span; ++identifier)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier, identifier)), success_k);

    // One walk of the merged order from the seed it is handed, exclusive, answering how many keys it
    // stepped over before running out of successors.
    auto walk_from = [&](auto cursor) noexcept {
        std::size_t stepped = 0;
        for (; stepped != key_span; ++stepped) {
            bool advanced = false;
            expect_equal(container.upper_bound(cursor,
                                               [&](auto const &element) noexcept {
                                                   cursor = decltype(cursor)(mapping_key_or_itself(element));
                                                   advanced = true;
                                               }),
                         success_k);
            if (!advanced) break;
        }
        return stepped;
    };

    std::atomic<std::size_t> steps_walked {0};
    std::vector<std::thread> threads;
    threads.reserve(sharded_threads_count_k + 1);

    // The eraser churns the same span the walkers are crossing, so a key can vanish between the scan
    // that found it and the read that follows.
    threads.emplace_back([&]() noexcept {
        for (std::size_t round = 0; round != rounds; ++round)
            for (std::size_t identifier = 0; identifier < key_span; identifier += 2) {
                [[maybe_unused]] auto const erased = container.erase(trivial_id_to_key<member_t>(identifier));
                [[maybe_unused]] auto const restored =
                    container.upsert(trivial_id_to_member<member_t>(identifier, identifier));
            }
    });

    for (std::size_t thread_index = 0; thread_index != sharded_threads_count_k; ++thread_index)
        threads.emplace_back([&]() noexcept {
            std::size_t walked = 0;
            for (std::size_t round = 0; round != rounds; ++round) walked += walk_from(trivial_id_to_key<member_t>(0));
            steps_walked += walked;
        });

    for (auto &thread : threads) thread.join();
    expect_true(steps_walked.load() != 0, "the walkers must have made progress, or this proves nothing");

    // The same walk driven by a comparable that is not the identifier, which is what keeps the
    // heterogeneous API reachable: the bound travels to each partition as it arrived, never narrowed
    // to @c identifier_t first. The eraser is joined, so every key the writer took it put back.
    using comparator_t = typename container_t::comparator_t;
    if constexpr (requires { typename comparator_t::value_type; }) {
        using probe_key_t = typename comparator_t::value_type;
        // One short of the whole store: the walk seeds from a default-constructed probe, which orders
        // at the smallest identifier, and an exclusive bound steps past it.
        expect_equal(walk_from(probe_key_t {}), key_span - 1,
                     "a heterogeneous bound must walk everything above its seed");
    }
}

/**
 *  @brief The scratch storage a partition array is assembled in must be aligned and emptied.
 *
 *  Partitions and their transactions are placement-new'd into a local buffer and then moved into
 *  the array that gets returned. The buffer is raw storage the builder owns, so every element it
 *  built it has to destroy - a moved-from element still has a destructor - and the buffer has to be
 *  aligned for the element rather than for @c char.
 */
inline void check_partition_array_leaves_no_scratch_behind() {

    /** The lifetime events the elements below report, owned by this call rather than the process. */
    struct tally_t {
        std::size_t constructed = 0;
        std::size_t destructed = 0;
        std::size_t misaligned_sources = 0;
    };
    tally_t tally;

    /** Counts its own lifetime events into the caller's tally, so a skipped destructor is arithmetic. */
    struct counted_t {
        alignas(64) std::uint64_t payload = 0;
        tally_t &tally;

        explicit counted_t(tally_t &into) noexcept : tally(into) { ++tally.constructed; }
        counted_t(counted_t &&other) noexcept : tally(other.tally) {
            ++tally.constructed;
            // The move source is the object sitting in the builder's scratch storage.
            if (reinterpret_cast<std::uintptr_t>(&other) % alignof(counted_t) != 0) ++tally.misaligned_sources;
        }
        ~counted_t() noexcept { ++tally.destructed; }
    };

    auto const offer = [&tally](std::size_t) noexcept { return expected<counted_t> {counted_t {tally}}; };
    expect_equal(generate_array_safely<counted_t, 16>(offer).status(), success_k,
                 "every element was offered, so the array must be there");
    expect_equal(tally.misaligned_sources, std::size_t {0});
    expect_equal(tally.constructed, tally.destructed);
}

/**
 *  @brief Every transaction opened concurrently must receive its own generation.
 *
 *  A generation is what tells one transaction's staged writes from another's, so two transactions
 *  sharing one can discard each other's work. The counter behind it was a plain increment, which
 *  several threads opening transactions at once could read and write together.
 */
template <typename store_type_>
void check_concurrent_transactions_get_distinct_generations(std::size_t per_thread = 500) {

    using store_t = store_type_;
    using generation_t = typename store_t::generation_t;

    auto [store, status] = store_t::make();
    if (!expect_equal(status, success_k, "the store must build")) return;

    std::vector<std::vector<generation_t>> observed(sharded_threads_count_k);
    std::vector<std::thread> threads;
    threads.reserve(sharded_threads_count_k);

    for (std::size_t thread_index = 0; thread_index != sharded_threads_count_k; ++thread_index)
        threads.emplace_back([&, thread_index]() noexcept {
            auto &mine = observed[thread_index];
            mine.reserve(per_thread);
            for (std::size_t opened = 0; opened != per_thread; ++opened) {
                auto [transaction, transaction_status] = store.transaction();
                if (succeeded(transaction_status)) mine.push_back(transaction.generation());
            }
        });
    for (auto &thread : threads) thread.join();

    std::set<generation_t> distinct;
    std::size_t total = 0;
    for (auto const &mine : observed)
        for (generation_t generation : mine) {
            distinct.insert(generation);
            ++total;
        }

    expect_true(total != 0, "no transaction opened at all");
    expect_equal(distinct.size(), total, "two transactions were handed the same generation");
}

/**
 *  @brief A stage that fails on one partition must leave every other partition untouched.
 *
 *  Staging walks the partitions a transaction wrote, one lock at a time. Returning on the first
 *  refusal leaves the partitions before it holding reservations no commit will ever publish and no
 *  rollback will ever find, so the undo has to walk back over them.
 *
 *  A watch moved from outside is what refuses, since the per-store refusal plan is spent by the
 *  store's own methods and a transaction reaches its partitions without passing through them.
 */
template <typename container_type_>
void check_sharded_stage_unwinds_on_partial_failure(std::size_t key_span = 64) {

    using container_t = container_type_;
    using member_t = typename container_t::value_type;
    using hash_t = typename container_t::hash_t;

    // Both a collection and a transaction are built out of the same per-partition array builder, so
    // its bookkeeping is checked here rather than given a suite of its own.
    check_partition_array_leaves_no_scratch_behind();

    container_t container;

    // The stage takes the partitions ascending, so the refusal is aimed at the highest one this
    // transaction reaches and every partition below it stages before the undo walks back.
    std::size_t conflicting_identifier = 0;
    std::size_t conflicting_partition = 0;
    for (std::size_t identifier = 0; identifier < key_span; ++identifier) {
        std::size_t const partition = hash_t {}(trivial_id_to_key<member_t>(identifier)) % container_t::partitions_k;
        if (partition < conflicting_partition) continue;
        conflicting_partition = partition;
        conflicting_identifier = identifier;
    }
    expect_equal(conflicting_partition, container_t::partitions_k - 1,
                 "the refusal must land on the last partition, or the undo has less than everything to walk");

    auto [transaction, status] = container.transaction();
    if (!expect_equal(status, success_k, "a transaction must open")) return;
    expect_equal(transaction.watch(trivial_id_to_key<member_t>(conflicting_identifier)), success_k);

    // Spread writes across partitions, so a refusal partway through has predecessors to undo.
    for (std::size_t identifier = 0; identifier < key_span; ++identifier)
        expect_equal(transaction.upsert(trivial_id_to_member<member_t>(identifier, identifier)), success_k);

    // Publish over the watched key from outside, so the stage is refused where the watch sits.
    {
        auto [interloper, interloper_status] = container.transaction();
        if (!expect_equal(interloper_status, success_k, "the interloping transaction must open")) return;
        expect_equal(interloper.upsert(trivial_id_to_member<member_t>(conflicting_identifier, key_span)), success_k);
        expect_equal(interloper.stage(), success_k);
        expect_equal(interloper.commit(), success_k);
    }

    status_t const refused = transaction.stage();
    expect_true(failed(refused), "a moved watch must refuse the stage");
    expect_equal(refused, status_t::read_conflict_k);

    // An undo that never ran leaves the staged prefix holding its writes, so a change set that is
    // whole again is what says every partition handed them back.
    expect_equal(transaction.changes_count(), key_span,
                 "a refused stage must roll every partition it staged back into the transaction");

    // Whatever the outcome, nothing may be visible and nothing may be left reserved: a later
    // transaction writing the same keys must find every one of them free to take.
    auto [follower, follower_status] = container.transaction();
    if (!expect_equal(follower_status, success_k, "a transaction must open after the unwind")) return;
    for (std::size_t identifier = 0; identifier < key_span; ++identifier)
        expect_equal(follower.upsert(trivial_id_to_member<member_t>(identifier, identifier + key_span)), success_k);
    expect_equal(follower.stage(), success_k);
    expect_equal(follower.commit(), success_k);

    for (std::size_t identifier = 0; identifier < key_span; ++identifier) {
        expect_equal(container.find_copy(trivial_id_to_key<member_t>(identifier)).status(), success_k,
                     "every key the follower committed must be visible");
    }
    expect_equal(container.size(), key_span);
}

/** A comparator the caller must supply, since a container cannot manufacture one. */
struct no_default_less_t {
    using is_transparent = void;
    int tag;
    no_default_less_t() = delete;
    explicit no_default_less_t(int chosen) noexcept : tag(chosen) {}
    template <typename first_type_, typename second_type_>
    bool operator()(first_type_ const &first, second_type_ const &second) const noexcept {
        return first < second;
    }
};

/**
 *  @brief The locked wrapper forwards construction, erase and conditional insert.
 *
 *  A comparator with no default constructor is the case that forced the forwarding form: a wrapper
 *  that manufactured its own would have to default-construct one, and the Python binding's
 *  comparator holds a function pointer that must come from the caller.
 */
inline void test_locked_store_forwards_construction_and_writes() {

    using entry_t = mapping<std::uint64_t, std::uint64_t>;
    using inner_t = monotonic_avl_map<std::uint64_t, std::uint64_t, no_default_less_t, std::allocator<entry_t>>;
    using guarded_t = locked_store<inner_t>;

    auto made = guarded_t::make(no_default_less_t {7}, std::allocator<entry_t> {});
    if (!expect_true(made.has_value(), "a comparator without a default constructor must still reach the inner store"))
        return;
    auto &store = *made;
    expect_equal(store.upsert({1, 100}), success_k);

    bool inserted = false, existing = false;
    expect_equal(store.insert_if_missing(
                     {1, 999}, [&](entry_t const &) noexcept { inserted = true; },
                     [&](entry_t const &) noexcept { existing = true; }),
                 success_k);
    expect_true(!inserted && existing, "an occupied key must report the incumbent, not a fresh insert");

    bool found = false, missing = false;
    expect_equal(
        store.erase(
            std::uint64_t {1}, [&](entry_t const &) noexcept { found = true; }, [&]() noexcept { missing = true; }),
        success_k);
    expect_true(found && !missing, "erase must report presence without a second probe");
    expect_equal(store.size(), 0u);
}

/** What one reader thread saw, summed after the join rather than under an atomic. */
struct commit_span_tally_t {
    std::size_t passes = 0;
    std::size_t torn = 0;
    std::size_t unrepeatable = 0;
    std::size_t refused = 0;
    std::size_t missing = 0;
};

/** One pass over every key: what the first key held, and each way the pass went wrong. */
struct commit_span_sweep_t {
    std::size_t first_value = 0;
    bool torn = false;
    bool missing = false;
    bool refused = false;
};

/**
 *  @brief Reads every key once, reporting the first key's value and each way the pass went wrong.
 *
 *  Tearing and unrepeatability are independent: a pass whose keys disagreed still read the first
 *  key at some commit, and that value is what a second pass is compared against.
 */
template <typename member_type_, typename reader_type_>
static commit_span_sweep_t read_every_key(reader_type_ &reader, std::size_t keys_count) noexcept {
    commit_span_sweep_t pass;
    std::size_t found = 0;
    for (std::size_t identifier = 0; identifier != keys_count; ++identifier) {
        status_t const read = reader.find(
            trivial_id_to_key<member_type_>(identifier),
            [&](auto const &member) noexcept {
                std::size_t const observed = static_cast<std::size_t>(member.mapped);
                if (found++ == 0) pass.first_value = observed;
                else if (observed != pass.first_value) pass.torn = true;
            },
            [&]() noexcept { pass.missing = true; });
        if (failed(read)) pass.refused = true;
    }
    return pass;
}

/**
 *  @brief Whether a reader crossing a commit that spans partitions sees all of it, or may see half.
 *
 *  A commit takes and releases one partition lock at a time, so its writes land one partition after
 *  another and a reader opening in the middle of the walk can catch half of them. What denies that
 *  is the stamp: the reader fixes one snapshot for every partition, the commit draws one stamp for
 *  every partition, and the watermark only moves once the last partition has been written. A part
 *  that keeps no stamp leaves a snapshot drawn per partition instead, which caps the shard set at
 *  @c read_committed_k and shows up here within a few rounds as two rounds read at once.
 *
 *  Readers loop until the writer has spent its rounds, so how many passes each takes is set by the
 *  scheduler and only the fact that one was taken can be asserted. Tearing is asserted from both
 *  sides out of those tallies; whether a pair of passes straddled a commit is not, so the licence a
 *  weaker rung carries is pinned by a schedule at the end instead.
 */
template <typename container_type_>
void check_commit_spans_partitions_matches_isolation(std::size_t keys_count = 16) {
    std::size_t const rounds = scaled_iterations(300);

    using container_t = container_type_;
    using member_t = typename container_t::value_type;

    container_t container;
    for (std::size_t identifier = 0; identifier != keys_count; ++identifier)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier, 0)), success_k);

    std::atomic<bool> writing {true};

    /** Holds the writer until every reader is inside its loop, so the two provably overlap. */
    std::atomic<std::size_t> readers_ready {0};
    // One slot per reader, written only by its owner and read only after the join, so never atomic.
    std::vector<commit_span_tally_t> tallies(sharded_threads_count_k);
    std::vector<std::thread> threads;
    threads.reserve(sharded_threads_count_k + 1);

    // Every round writes the same value to every key, so any two keys disagreeing is a commit read
    // half applied - the one thing a snapshot spanning the partitions has to make impossible.
    threads.emplace_back([&]() noexcept {
        expect_true(spin_until([&] { return readers_ready.load() == sharded_threads_count_k; }));
        for (std::size_t round = 1; round <= rounds; ++round) {
            auto [writer, status] = container.transaction();
            if (failed(status)) break;
            status_t staged = success_k;
            for (std::size_t identifier = 0; identifier != keys_count && succeeded(staged); ++identifier)
                staged = writer.upsert(trivial_id_to_member<member_t>(identifier, round));
            if (succeeded(staged)) staged = writer.stage();
            if (succeeded(staged)) { [[maybe_unused]] status_t const committed = writer.commit(); }
        }
        writing.store(false);
    });

    for (std::size_t thread_index = 0; thread_index != sharded_threads_count_k; ++thread_index)
        threads.emplace_back([&, thread_index]() noexcept {
            commit_span_tally_t &tally = tallies[thread_index];
            ++readers_ready;
            while (writing.load()) {
                auto [reader, status] = container.transaction();
                if (failed(status)) continue;
                commit_span_sweep_t const first = read_every_key<member_t>(reader, keys_count);
                commit_span_sweep_t const second = read_every_key<member_t>(reader, keys_count);
                // Four independent questions, so none of them is an `else` of another.
                ++tally.passes;
                tally.torn += first.torn + second.torn;
                tally.missing += first.missing + second.missing;
                tally.refused += first.refused + second.refused;
                tally.unrepeatable += first.first_value != second.first_value;
            }
        });

    for (auto &thread : threads) thread.join();

    commit_span_tally_t total;
    for (commit_span_tally_t const &tally : tallies) {
        total.passes += tally.passes;
        total.torn += tally.torn;
        total.unrepeatable += tally.unrepeatable;
        total.refused += tally.refused;
        total.missing += tally.missing;
    }

    // The gate above starts the writer only once every reader is looping, so this can only trip if a
    // reader gave up before taking a single pass.
    expect_true(total.passes != std::size_t {0}, "no reader ever crossed the writer, so this proves nothing");
    expect_equal(total.refused, std::size_t {0}, "a point read inside an open transaction must not fail");
    expect_equal(total.missing, std::size_t {0},
                 "every key was seeded before the readers started, so none may go missing");

    if constexpr (at_least(container_t::isolation_k, whole_commits_from_k))
        expect_equal(total.torn, std::size_t {0}, "a reader saw one commit half applied across partitions");
    else expect_true(total.torn != std::size_t {0}, "a level that licenses a torn walk never produced one");

    // Repeating the walk inside one transaction is a separate promise, which only a snapshot makes.
    if constexpr (at_least(container_t::isolation_k, repeatable_reads_from_k)) {
        expect_equal(total.unrepeatable, std::size_t {0}, "one transaction read two different commits");
    }
    else {
        // Whether any threaded pair straddled a commit is the scheduler's to decide, so the licence
        // below the rung is pinned by a schedule rather than counted out of the race above.
        auto [reader, status] = container.transaction();
        if (!expect_equal(status, success_k)) return;
        commit_span_sweep_t const before = read_every_key<member_t>(reader, keys_count);
        expect_equal(container.upsert(trivial_id_to_member<member_t>(0, before.first_value + 1)), success_k);

        commit_span_sweep_t const after = read_every_key<member_t>(reader, keys_count);
        expect_true(after.first_value != before.first_value,
                    "a level below repeatable reads must show a commit landing mid-transaction");
    }
}

/**
 *  @brief A stage or commit that refuses must have published nothing, whichever partition refused.
 *
 *  A refusal is the caller's signal to retry, so a commit that refuses after publishing part of
 *  itself makes the retry apply that part twice. Several writers over one key set conflict on
 *  nearly every round here, which is what makes the refusals frequent enough to check.
 */
template <typename container_type_>
void test_refused_commit_publishes_nothing() {
    constexpr std::size_t keys_count = 128;
    std::size_t const rounds = scaled_iterations(60);

    using container_t = container_type_;
    using member_t = typename container_t::value_type;

    container_t container;
    for (std::size_t identifier = 0; identifier != keys_count; ++identifier)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier, 0)), success_k);

    std::atomic<std::size_t> commit_refusals {0};
    std::atomic<std::size_t> published_refusals {0};
    std::vector<std::thread> threads;
    threads.reserve(sharded_threads_count_k);

    // Counts one refusal and looks for the marker it staged, which must be nowhere in the container.
    auto note_refusal = [&](std::size_t marker) noexcept {
        ++commit_refusals;
        bool published = false;
        for (std::size_t identifier = 0; identifier != keys_count && !published; ++identifier)
            expect_equal(container.find(
                             trivial_id_to_key<member_t>(identifier),
                             [&](auto const &member) noexcept {
                                 published = published || static_cast<std::size_t>(member.mapped) == marker;
                             },
                             []() noexcept {}),
                         success_k);
        if (published) ++published_refusals;
    };

    // Two writers over one key, staged in order: the first claims the key and the second is
    // refused, so the suite proves its point on every schedule rather than on a lucky interleaving.
    // The racing threads below widen the interleavings it proves it over.
    {
        auto [first, first_status] = container.transaction();
        auto [second, second_status] = container.transaction();
        if (!expect_equal(first_status, success_k)) return;
        if (!expect_equal(second_status, success_k)) return;
        expect_equal(first.upsert(trivial_id_to_member<member_t>(0, 1)), success_k);
        expect_equal(second.upsert(trivial_id_to_member<member_t>(0, 2)), success_k);
        expect_equal(first.stage(), success_k);
        expect_equal(second.stage(), status_t::write_conflict_k,
                     "a second writer over one key must be refused for writing it");
        expect_equal(first.commit(), success_k);
        note_refusal(2);
        [[maybe_unused]] status_t const undone = second.reset();
    }

    // Every attempt writes a value no other attempt writes, so finding one after a refusal is proof
    // that the refused commit published something.
    for (std::size_t thread_index = 0; thread_index != sharded_threads_count_k; ++thread_index)
        threads.emplace_back([&, thread_index]() noexcept {
            std::size_t attempt = 0;
            for (std::size_t round = 0; round != rounds; ++round)
                while (true) {
                    std::size_t const marker = (thread_index + 1) * 1000000 + (++attempt);
                    auto [writer, status] = container.transaction();
                    if (failed(status)) return;
                    status_t staged = success_k;
                    for (std::size_t identifier = 0; identifier != keys_count && succeeded(staged); ++identifier)
                        staged = writer.upsert(trivial_id_to_member<member_t>(identifier, marker));
                    if (succeeded(staged)) staged = writer.stage();
                    if (conflicted(staged)) note_refusal(marker);
                    if (failed(staged)) {
                        [[maybe_unused]] status_t const undone = writer.reset();
                        continue;
                    }
                    if (succeeded(writer.commit())) break;

                    note_refusal(marker);
                    [[maybe_unused]] status_t const undone = writer.reset();
                }
        });

    for (auto &thread : threads) thread.join();
    expect_equal(published_refusals.load(), 0, "a commit that refused had already published its writes");
    // The staged pair above guarantees one, so this can only trip if a refusal stopped being counted.
    expect_true(commit_refusals.load() != 0, "no commit ever refused, so nothing here was exercised");
}

/**
 *  @brief An enumeration must see every element that was there for the whole of it, exactly once.
 *
 *  The sharded enumeration takes one partition at a time rather than all of them, so a writer runs
 *  alongside it and the walk is not a snapshot. What it still owes the caller is that nothing which
 *  stayed put is missed or counted twice - a key's partition is fixed by its hash, so it can
 *  neither be moved ahead of the cursor nor behind it. The churned keys carry the other half of the
 *  promise: they may or may not turn up, and either answer is allowed, but never twice in one walk.
 */
template <typename container_type_>
void check_sharded_enumeration_sees_every_stable_element(std::size_t stable_count = 128,
                                                         std::size_t churn_count = 128) {
    std::size_t const rounds = scaled_iterations(40);

    using container_t = container_type_;
    using member_t = typename container_t::value_type;

    container_t container;
    for (std::size_t identifier = 0; identifier != stable_count; ++identifier)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier)), success_k);

    std::atomic<bool> churning {true};
    std::atomic<bool> churn_started {false};
    std::atomic<std::size_t> walks_taken {0};
    std::atomic<std::size_t> stable_misses {0};
    std::atomic<std::size_t> repeat_visits {0};

    std::thread writer([&]() noexcept {
        churn_started.store(true);
        for (std::size_t round = 0; round != rounds; ++round) {
            for (std::size_t offset = 0; offset != churn_count; ++offset) [[maybe_unused]]
                status_t const written = container.upsert(trivial_id_to_member<member_t>(stable_count + offset));
            for (std::size_t offset = 0; offset != churn_count; ++offset) [[maybe_unused]]
                status_t const removed = container.erase(trivial_id_to_key<member_t>(stable_count + offset));
        }
        churning.store(false);
    });

    std::vector<std::thread> walkers;
    walkers.reserve(sharded_threads_count_k);
    for (std::size_t thread_index = 0; thread_index != sharded_threads_count_k; ++thread_index)
        walkers.emplace_back([&]() noexcept {
            std::vector<std::size_t> visits(stable_count + churn_count, 0);
            expect_true(spin_until([&] { return churn_started.load(); }));
            do {
                for (std::size_t &seen : visits) seen = 0;
                expect_equal(container.for_each([&](member_t const &member) noexcept {
                    std::size_t const identifier = static_cast<std::size_t>(member.unique_id);
                    if (identifier < visits.size()) ++visits[identifier];
                }),
                             success_k);
                for (std::size_t identifier = 0; identifier != stable_count; ++identifier)
                    if (visits[identifier] == 0) ++stable_misses;
                for (std::size_t identifier = 0; identifier != visits.size(); ++identifier)
                    if (visits[identifier] > 1) ++repeat_visits;
                ++walks_taken;
            } while (churning.load());
        });

    writer.join();
    for (auto &walker : walkers) walker.join();

    expect_true(walks_taken.load() >= sharded_threads_count_k,
                "every walker must complete a walk begun after the writer started, or this proves nothing");
    expect_equal(stable_misses.load(), 0, "an element present for the whole walk was never handed over");
    expect_equal(repeat_visits.load(), 0, "one walk handed the same key to the callback twice");
}

/**
 *  @brief Pauses one comparison, catching a commit between drawing its stamp and publishing it.
 *
 *  A commit's stamp holds the watermark down for every commit drawn after it, and the only
 *  injectable thing called between @c begin_commit and @c end_commit is the comparator the publish
 *  walk uses. So the gate lives here: whichever thread compares @c gated_key_k stops until it is
 *  let go, and its stamp stays in flight meanwhile.
 */
struct publication_gate_t {
    static constexpr std::int64_t gated_key_k = 777;

    static inline std::atomic<bool> armed {false};
    static inline std::atomic<bool> reached {false};
    static inline std::atomic<bool> holding {false};

    static void arm() noexcept {
        reached.store(false, std::memory_order_release);
        holding.store(true, std::memory_order_release);
        armed.store(true, std::memory_order_release);
    }
    static void release() noexcept {
        holding.store(false, std::memory_order_release);
        armed.store(false, std::memory_order_release);
    }
    static void wait_until_reached() noexcept {
        expect_true(spin_until([] { return reached.load(std::memory_order_acquire); }));
    }
    static void pass(std::int64_t key) noexcept {
        if (key != gated_key_k || !armed.load(std::memory_order_acquire)) return;
        reached.store(true, std::memory_order_release);
        expect_true(spin_until([] { return !holding.load(std::memory_order_acquire); }));
    }
};

/** Orders keys as @c less_t does, and stops on the gated one so a commit can be held open. */
struct gated_less_t {
    using is_transparent = void;
    template <typename first_type_, typename second_type_>
    bool operator()(first_type_ const &first, second_type_ const &second) const noexcept {
        publication_gate_t::pass(static_cast<std::int64_t>(first));
        return first < second;
    }
};

/**
 *  @brief A transaction opening after a commit returned must see that commit.
 *
 *  Serializability alone does not promise it: a commit drawn earlier and still writing itself out
 *  holds the watermark below the stamp just published, so a transaction opening afterwards can read
 *  at a snapshot that predates a commit which has already answered its caller. The gate makes that
 *  window deliberate rather than hoped for, by stopping an earlier commit mid-publication.
 */
template <typename container_type_>
void check_commit_is_visible_to_what_opens_after_it() {

    using container_t = container_type_;
    using member_t = typename container_t::value_type;
    constexpr bool waits_k = at_least(container_t::isolation_k, isolation_t::strict_serializable_k);

    auto [store, status] = container_t::make(gated_less_t {}, hash<std::int64_t> {});
    if (!expect_equal(status, success_k)) return;

    expect_equal(store.upsert(member_t {publication_gate_t::gated_key_k, 0}), success_k);

    // The second key must land in another partition, or the later commit waits on the mutex the held
    // one owns and the test times the wrong wait.
    std::size_t const gated_partition =
        hash<std::int64_t> {}(publication_gate_t::gated_key_k) % container_t::partitions_k;
    std::int64_t later_key = 1;
    while (hash<std::int64_t> {}(later_key) % container_t::partitions_k == gated_partition) ++later_key;

    // Opened before the gate arms, because opening a transaction takes every partition lock in turn:
    // one of them belongs to the held commit, so a transaction opened during the hold would be waiting
    // on a mutex rather than on the watermark, which is not the wait under test.
    auto [writer, writer_status] = store.transaction();
    if (!expect_equal(writer_status, success_k)) return;

    // The earlier commit, stopped inside its own publication, so its stamp stays in flight and pins the
    // watermark one below itself for as long as the gate holds.
    auto [holder, holder_status] = store.transaction();
    if (!expect_equal(holder_status, success_k)) return;
    expect_equal(holder.upsert(member_t {publication_gate_t::gated_key_k, 1}), success_k);
    expect_equal(holder.stage(), success_k);

    publication_gate_t::arm();
    std::thread earlier {[&]() noexcept { [[maybe_unused]] status_t const answered = holder.commit(); }};
    publication_gate_t::wait_until_reached();

    std::atomic<bool> reached_commit {false};
    std::atomic<bool> answered_commit {false};
    std::atomic<bool> saw_its_own_commit {false};
    std::thread later {[&]() noexcept {
        [[maybe_unused]] status_t const wrote = writer.upsert(member_t {later_key, 42});
        [[maybe_unused]] status_t const staged = writer.stage();
        reached_commit.store(true, std::memory_order_release);
        [[maybe_unused]] status_t const committed = writer.commit();
        answered_commit.store(true, std::memory_order_release);

        // Opening this one is itself the question: a strict commit has already waited by the time it
        // returns, so nothing is held and the snapshot it draws covers its own write.
        auto [reader, reader_status] = store.transaction();
        if (!expect_equal(reader_status, success_k)) return;
        bool found = false;
        [[maybe_unused]] status_t const read =
            reader.find(later_key, [&](member_t const &member) noexcept { found = member.mapped == 42; }, no_op_t {});
        saw_its_own_commit.store(found, std::memory_order_release);
    }};

    expect_true(spin_until([&] { return reached_commit.load(std::memory_order_acquire); }));

    // Nothing below races. The gate holds an older stamp in flight, so the watermark cannot reach the
    // later one, and a strict commit has no state in which it is allowed to answer - the sleep only
    // keeps the check from passing vacuously. That the cheaper level answers sooner is a measurement,
    // not something a second thread can assert.
    if constexpr (waits_k) {
        std::this_thread::sleep_for(std::chrono::milliseconds {50});
        expect_true(!answered_commit.load(std::memory_order_acquire),
                    "a strict commit cannot answer while an earlier commit still pins the watermark");
    }

    publication_gate_t::release();
    later.join();
    earlier.join();

    if constexpr (waits_k)
        expect_true(saw_its_own_commit.load(std::memory_order_acquire),
                    "a transaction opened after a strict commit returned must see it");

    // Both writes land at either level; only when they become visible differs.
    bool gated_is_current = false;
    bool later_is_current = false;
    expect_equal(store.find(
                     publication_gate_t::gated_key_k,
                     [&](member_t const &member) noexcept { gated_is_current = member.mapped == 1; }, no_op_t {}),
                 success_k);
    expect_equal(
        store.find(
            later_key, [&](member_t const &member) noexcept { later_is_current = member.mapped == 42; }, no_op_t {}),
        success_k);
    expect_true(gated_is_current);
    expect_true(later_is_current);
}

/**
 *  @brief A window a sharded transaction read is validated at commit, where the level says so.
 *
 *  A partitioned transaction publishes only the partitions it marked, so an ordered read that seeds
 *  every partition and marks none files its window where the commit never looks. The key committed
 *  into that window is then missed by a store advertising the very level meant to catch it.
 *
 *  Timeline:
 *      T1:  range(20, 80) over every partition  →  upsert(a key outside it)
 *
 *      T2:  upsert(45), inside T1's window  →  stage()  →  commit()
 *
 *      T1:  stage()  →  commit()  →  phantom from @c validated_reads_from_k up, lands below it
 */
template <typename container_type_>
void check_sharded_window_read_is_validated() {

    using container_t = container_type_;
    using member_t = typename container_t::value_type;

    static_assert(container_t::is_associative::value,
                  "the suite writes mapped values and reads them back, which only a map stores");
    static_assert(container_t::is_transactional::value,
                  "the suite stages its writes in transactions, which only a transactional store opens");

    constexpr trivial_id_t span_k = 200, seeded_every_k = 10;
    constexpr trivial_id_t window_lower_k = 20, window_upper_k = 80;
    container_t container;
    for (trivial_id_t identifier = 0; identifier < span_k; identifier += seeded_every_k)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier, int(identifier))), success_k);

    // Both bounds are seeded keys, so the half-open window holds one key per step across it.
    auto [reader, status] = container.transaction();
    if (!expect_equal(status, success_k)) return;
    std::size_t seen = 0;
    expect_equal(reader.range(trivial_key_t {window_lower_k}, trivial_key_t {window_upper_k},
                              [&](auto const &) noexcept { ++seen; }),
                 success_k);
    expect_equal(seen, std::size_t {(window_upper_k - window_lower_k) / seeded_every_k},
                 "the window must hold every key seeded into it");

    // Written outside the window, so only the recorded read can refuse this transaction.
    expect_equal(reader.upsert(trivial_id_to_member<member_t>(span_k + 1, 1)), success_k);

    auto [other, other_status] = container.transaction();
    if (!expect_equal(other_status, success_k)) return;
    expect_equal(other.upsert(trivial_id_to_member<member_t>(45, 45)), success_k);
    expect_equal(other.stage(), success_k);
    expect_equal(other.commit(), success_k);

    status_t const staged = reader.stage();
    status_t const answered = succeeded(staged) ? reader.commit() : staged;

    if constexpr (at_least(container_t::isolation_k, validated_reads_from_k)) {
        expect_equal(answered, status_t::phantom_conflict_k,
                     "a key committed into a scanned window must refuse the commit");
    }
    else { expect_equal(answered, success_k); }
}

/** A group over two stores in one order is read whole: a reader pinning one store's snapshot and
 *  reading the other at the same stamp sees one round in both, whatever the interleaving. */
template <typename container_type_>
void test_group_commit_is_read_whole_across_stores() {
    std::size_t const rounds = scaled_iterations(300);

    using container_t = container_type_;
    using member_t = typename container_t::value_type;
    using order_t = typename container_t::order_t;

    order_t order;
    container_t first {order}, second {order};
    expect_equal(first.upsert(trivial_id_to_member<member_t>(1, 0)), success_k);
    expect_equal(second.upsert(trivial_id_to_member<member_t>(1, 0)), success_k);

    std::atomic<bool> writing {true};
    std::atomic<std::size_t> readers_ready {0};
    std::atomic<std::size_t> torn {0};
    std::atomic<std::size_t> passes {0};
    std::vector<std::thread> threads;
    threads.reserve(sharded_threads_count_k + 1);

    // Every round writes the same value into both stores, so the two disagreeing is a group read half applied.
    threads.emplace_back([&]() noexcept {
        expect_true(spin_until([&] { return readers_ready.load() == sharded_threads_count_k; }));
        for (std::size_t round = 1; round <= rounds; ++round) {
            auto [group, status] = make_transaction_group(first, second);
            if (failed(status)) break;
            status_t staged = group.template participant<0>().upsert(trivial_id_to_member<member_t>(1, round));
            if (succeeded(staged))
                staged = group.template participant<1>().upsert(trivial_id_to_member<member_t>(1, round));
            if (succeeded(staged)) staged = group.stage();
            if (succeeded(staged)) { [[maybe_unused]] status_t const committed = group.commit(); }
        }
        writing.store(false);
    });

    for (std::size_t thread_index = 0; thread_index != sharded_threads_count_k; ++thread_index)
        threads.emplace_back([&]() noexcept {
            ++readers_ready;
            while (writing.load()) {
                auto [pinned, pinned_status] = first.transaction();
                if (failed(pinned_status)) continue;
                // The peer reads at the very stamp the first transaction pinned, which its claim keeps retained.
                auto [peer, peer_status] =
                    second.transaction_at(opened_at_t {pinned.snapshot(), order.next_generation()});
                if (failed(peer_status)) continue;
                commit_span_sweep_t const here = read_every_key<member_t>(pinned, 2);
                commit_span_sweep_t const there = read_every_key<member_t>(peer, 2);
                if (here.refused || there.refused) continue;
                ++passes;
                if (here.first_value != there.first_value) ++torn;
            }
        });

    for (std::thread &thread : threads) thread.join();
    expect_true(passes.load() != 0, "the readers must have overlapped the writer");
    expect_equal(torn.load(), std::size_t {0}, "a group in one order is never read half applied");
}

/** Tests that a group over stores in no shared order refuses whole, and that groups racing over
 *  one key neither deadlock on what each still holds nor land in different orders. */
template <typename first_type_, typename second_type_>
void check_group_across_orders_commits_whole() {
    std::size_t const rounds = scaled_iterations(1000);

    using first_member_t = typename first_type_::value_type;
    using second_member_t = typename second_type_::value_type;
    static_assert(transaction_group<first_type_, second_type_>::asks_before_writing_k,
                  "a partitioned store is asked before any participant writes");

    // Members ascend in address, so the group validates the watched store last.
    struct {
        first_type_ first;
        second_type_ second;
    } stores;
    expect_equal(stores.second.upsert(trivial_id_to_member<second_member_t>(0, 0)), success_k);
    {
        auto [group, status] = make_transaction_group(stores.first, stores.second);
        if (!expect_equal(status, success_k)) return;
        expect_equal(group.template participant<0>().upsert(trivial_id_to_member<first_member_t>(1, 1)), success_k);
        expect_equal(group.template participant<1>().watch(trivial_id_to_key<second_member_t>(0)), success_k);
        expect_equal(group.stage(), success_k);
        expect_equal(stores.second.upsert(trivial_id_to_member<second_member_t>(0, 1)), success_k);
        expect_true(failed(group.commit()));
        expect_equal(stores.first.size(), std::size_t {0});
        expect_equal(group.staging(), staging_t::staged_k);
        expect_equal(group.rollback(), success_k);
    }

    std::vector<std::thread> threads;
    threads.reserve(sharded_threads_count_k);
    for (std::size_t thread_index = 0; thread_index != sharded_threads_count_k; ++thread_index)
        threads.emplace_back([&, thread_index]() noexcept {
            for (std::size_t round = 0; round != rounds; ++round) {
                auto [group, group_status] = make_transaction_group(stores.first, stores.second);
                if (failed(group_status)) break;
                std::size_t const value = 2 + round * sharded_threads_count_k + thread_index;
                [[maybe_unused]] status_t const committed =
                    group.commit_with([&](auto &first, auto &second) noexcept -> status_t {
                        status_t status = first.upsert(trivial_id_to_member<first_member_t>(0, value));
                        if (succeeded(status)) status = second.upsert(trivial_id_to_member<second_member_t>(0, value));
                        return status;
                    });
            }
        });
    for (std::thread &thread : threads) thread.join();

    auto [first_reader, first_status] = stores.first.transaction();
    auto [second_reader, second_status] = stores.second.transaction();
    if (!expect_equal(first_status, success_k)) return;
    if (!expect_equal(second_status, success_k)) return;
    expect_equal(read_every_key<first_member_t>(first_reader, 1).first_value,
                 read_every_key<second_member_t>(second_reader, 1).first_value);
}

/**
 *  @brief Staged transactions of a locked store go out of scope while readers walk it.
 *
 *  A staged version lives in the store's core, which every reader reaches under the store's mutex,
 *  so a transaction dropped while staged has to take that mutex to pull its versions back out.
 *  ThreadSanitizer is the oracle; the counts are checked because a torn walk may still finish.
 */
template <typename store_type_>
void test_a_dropped_staged_transaction_is_unwound_under_the_lock() {
    std::size_t const rounds = scaled_iterations(2000);

    using member_t = typename store_type_::value_type;
    constexpr trivial_id_t stable_count_k = 64;

    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != stable_count_k; ++identifier)
        expect_equal(store.upsert(trivial_id_to_member<member_t>(identifier, 1)), success_k);

    std::atomic<bool> dropping {true};
    std::atomic<std::size_t> readers_ready {0};
    std::vector<std::size_t> torn_walks(sharded_threads_count_k, 0);
    std::vector<std::thread> threads;
    threads.reserve(sharded_threads_count_k);
    for (std::size_t thread_index = 0; thread_index != sharded_threads_count_k; ++thread_index)
        threads.emplace_back([&, thread_index]() noexcept {
            ++readers_ready;
            do {
                std::size_t seen = 0;
                [[maybe_unused]] status_t const walked = store.for_each([&](member_t const &) noexcept { ++seen; });
                if (seen != stable_count_k) ++torn_walks[thread_index];
            } while (dropping.load());
        });

    expect_true(spin_until([&] { return readers_ready.load() == sharded_threads_count_k; }));
    for (std::size_t round = 0; round != rounds; ++round) {
        auto [abandoned, status] = store.transaction();
        if (!expect_equal(status, success_k)) break;
        for (trivial_id_t identifier = 0; identifier != 8; ++identifier) {
            trivial_id_t const fresh = static_cast<trivial_id_t>(1000 + (round % 64) * 8 + identifier);
            expect_equal(abandoned.upsert(trivial_id_to_member<member_t>(fresh, 9)), success_k);
            expect_equal(abandoned.upsert(trivial_id_to_member<member_t>(identifier, 9)), success_k);
        }
        expect_equal(abandoned.stage(), success_k);
    }
    dropping.store(false);
    for (std::thread &thread : threads) thread.join();

    std::size_t torn = 0;
    for (std::size_t const count : torn_walks) torn += count;
    expect_equal(torn, std::size_t {0}, "a walk met a staged version or missed a published one");
    expect_equal(store.size(), std::size_t {stable_count_k});
    if constexpr (requires { store.versions_count(); })
        expect_equal(store.versions_count(), std::size_t {stable_count_k},
                     "a dropped transaction left staged versions behind");
}

#pragma endregion Sharded Concurrency
} // namespace ashvardanian::smashtable::test
