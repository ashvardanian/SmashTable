/**
 *  @file test/monotonic_hash.cpp
 *  @author Ash Vardanian
 *  @date August 17, 2026
 *  @brief Test instantiations for the transactional store over an open-addressed hash table, which
 *      answers points rather than windows.
 *
 *  The point-access surface is all an unordered core supplies - insert, upsert, update, erase,
 *  find, watch and the two-phase commit - so there are no bounds, no ranges and no order statistics
 *  here. Around it run the commit-stamp, fixture-coverage and transactional-consistency families.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cstddef> // `std::size_t`

#include <vector> // `std::vector`

#include <smashtable/monotonic_store.hpp>

#include "harness.hpp"
#include "fixtures.hpp"
#include "surfaces.hpp"

namespace ashvardanian::smashtable::test {

#pragma region Type Aliases

/**
 *  Tests: Baseline transactional correctness over the cheapest possible key.
 *  Heterogeneous lookup: ✗.
 *  Copy: Trivial.
 *  Memory: Stack.
 *  Transaction: ✓.
 */
using transactional_trivial_set_t = monotonic_hash_set<trivial_key_t>;

/**
 *  Heterogeneous lookup: ✓, over @c string_view.
 *  Copy: .copy() → expected<T>.
 *  Memory: Heap |.
 *  Transaction: ✓ Tests: Watch copy OOM, rollback with a heap-allocating key.
 */
using transactional_heavy_set_t = monotonic_hash_set<heavy_key_t>;

/**
 *  Tests: Transactional map operations, value overwrites.
 *  Heterogeneous lookup: ✗.
 *  Copy: Trivial, over `key & value`.
 *  Memory: Stack.
 *  Transaction: ✓.
 *  Value: int.
 */
using transactional_trivial_map_t = monotonic_hash_map<trivial_key_t, int>;

/**
 *  Tests: Rollback with non-trivial values.
 *  Heterogeneous lookup: ✗.
 *  Copy: Key trivial, value .copy().
 *  Memory: Heap, over @c value Transaction: ✓ Value: guarded_payload_t.
 */
using transactional_composite_map_t = monotonic_hash_map<composite_key_t, guarded_payload_t>;

/**
 *  Tests: Dual-heap staging and rollback.
 *  Heterogeneous lookup: ✓, over @c string_view.
 *  Copy: .copy() on key & value.
 *  Memory: Heap, over @c both |.
 *  Transaction: ✓ Value: guarded_payload_t.
 */
using transactional_heavy_map_t = monotonic_hash_map<heavy_key_t, guarded_payload_t>;

/**
 *  Tests: Refusals of the slab, and what a capacity hint asks the allocator for.
 *  Heterogeneous lookup: ✗.
 *  Copy: Trivial, over key and value.
 *  Memory: Tracked.
 *  Transaction: ✓.
 *  Value: int.
 */
using transactional_tracking_map_t =
    monotonic_hash_map<trivial_key_t, int, default_hash_t, equal_to_t, stateful_allocator_t>;

/** The store over an element of a shared case's choosing. */
template <typename value_type_>
using monotonic_hash_set_family = monotonic_hash_set<value_type_>;

#pragma endregion Type Aliases

#pragma region Helpers

/** Where @p member's key sits in @p keys, or one slot past the last where none of them is it. */
template <typename member_type_, typename key_type_>
static std::size_t key_slot(member_type_ const &member, std::vector<key_type_> const &keys) noexcept {
    for (std::size_t slot = 0; slot != keys.size(); ++slot)
        if (mapping_key_or_itself<member_type_>(member) == keys[slot]) return slot;
    return keys.size();
}

#pragma endregion Helpers

#pragma region Point Access Tests

/** Tests that the four insert strategies differ exactly as documented */
template <typename container_type_>
static void check_point_insert_strategies() {

    using container_t = container_type_;
    using member_t = typename container_t::value_type;

    container_t container;
    auto [first, status] = container.transaction();
    if (!expect_equal(status, success_k)) return;

    expect_equal(first.insert(trivial_id_to_member<member_t>(1)), success_k);
    expect_equal(first.insert(trivial_id_to_member<member_t>(1)), status_t::key_already_exists_k);
    expect_equal(first.insert_if_missing(trivial_id_to_member<member_t>(1)), success_k);
    expect_equal(first.upsert(trivial_id_to_member<member_t>(1)), success_k);
    expect_equal(first.update(trivial_id_to_member<member_t>(1)), success_k);
    expect_equal(first.update(trivial_id_to_member<member_t>(2)), status_t::key_not_found_k);

    expect_equal(first.stage(), success_k);
    expect_equal(first.commit(), success_k);
    expect_equal(container.size(), 1);
    expect_equal(container.contains(trivial_id_to_key<member_t>(1)), true);
    expect_equal(container.contains(trivial_id_to_key<member_t>(2)), false);
}

/** Tests that an erase staged in a transaction only becomes visible on commit */
template <typename container_type_>
static void check_point_erase_visibility() {

    using container_t = container_type_;
    using member_t = typename container_t::value_type;

    container_t container;
    for (std::size_t index = 0; index < 8; ++index)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(index)), success_k);
    expect_equal(container.size(), 8);

    auto [erasing, status] = container.transaction();
    if (!expect_equal(status, success_k)) return;
    for (std::size_t index = 0; index < 4; ++index)
        expect_equal(erasing.erase(trivial_id_to_key<member_t>(index)), success_k);
    expect_equal(erasing.stage(), success_k);
    for (std::size_t index = 0; index < 4; ++index) {
        expect_equal(container.contains(trivial_id_to_key<member_t>(index)), true);
    }

    expect_equal(erasing.commit(), success_k);
    for (std::size_t index = 0; index < 4; ++index) {
        expect_equal(container.contains(trivial_id_to_key<member_t>(index)), false);
    }
    for (std::size_t index = 4; index < 8; ++index) {
        expect_equal(container.contains(trivial_id_to_key<member_t>(index)), true);
    }
}

/** Tests that a rollback pulls every staged version back and leaves the store as it was */
template <typename container_type_>
static void check_point_rollback_restores_store() {

    using container_t = container_type_;
    using member_t = typename container_t::value_type;

    container_t container;
    expect_equal(container.upsert(trivial_id_to_member<member_t>(1)), success_k);

    auto [writing, status] = container.transaction();
    if (!expect_equal(status, success_k)) return;
    for (std::size_t index = 1; index <= 5; ++index)
        expect_equal(writing.upsert(trivial_id_to_member<member_t>(index)), success_k);
    expect_equal(writing.stage(), success_k);
    expect_equal(writing.rollback(), success_k);

    expect_equal(container.size(), 1);
    expect_equal(container.contains(trivial_id_to_key<member_t>(1)), true);
    for (std::size_t index = 2; index <= 5; ++index) {
        expect_equal(container.contains(trivial_id_to_key<member_t>(index)), false);
    }

    // The rolled-back versions are still the transaction's, so a second staging lands them all
    expect_equal(writing.stage(), success_k);
    expect_equal(writing.commit(), success_k);
    expect_equal(container.size(), 5);
}

/** Tests that staging enough keys to outgrow the slab several times loses none of them */
template <typename container_type_>
static void check_point_staging_survives_growth(std::size_t size = 500) {

    using container_t = container_type_;
    using member_t = typename container_t::value_type;

    container_t container;
    auto [writing, status] = container.transaction();
    if (!expect_equal(status, success_k)) return;
    for (std::size_t index = 0; index < size; ++index)
        expect_equal(writing.upsert(trivial_id_to_member<member_t>(index)), success_k);
    expect_equal(writing.stage(), success_k);
    expect_equal(writing.commit(), success_k);

    expect_equal(container.size(), size);
    for (std::size_t index = 0; index < size; ++index) {
        expect_equal(container.contains(trivial_id_to_key<member_t>(index)), true);
    }
}

/** Tests that the unordered walk reports every member once, over a store and over a transaction */
template <typename container_type_>
static void check_point_enumeration_visits_every_member() {

    using container_t = container_type_;
    using member_t = typename container_t::value_type;
    using key_t = decltype(trivial_id_to_key<member_t>(0));
    std::size_t const size = 8;

    container_t container;
    std::size_t empty_visits = 0;
    expect_equal(container.for_each([&](member_t const &) noexcept { ++empty_visits; }), success_k);
    expect_equal(empty_visits, 0);

    // The keys are materialized up front, since a heap-allocating one cannot be built inside a
    // `noexcept` callback, and a tally of one per key is what proves nothing was reported twice.
    std::vector<key_t> keys;
    for (std::size_t index = 0; index < size; ++index) {
        keys.push_back(trivial_id_to_key<member_t>(index));
        expect_equal(container.upsert(trivial_id_to_member<member_t>(index)), success_k);
    }

    // One slot per key, plus a trailing one for whatever no key claims.
    std::vector<std::size_t> tally(size + 1, 0);
    std::size_t visits = 0;
    expect_equal(container.for_each([&](member_t const &member) noexcept {
        ++visits;
        ++tally[key_slot<member_t>(member, keys)];
    }),
                 success_k);
    expect_equal(visits, container.size());
    for (std::size_t index = 0; index < size; ++index) expect_equal(tally[index], 1);

    // A transaction reports its own staged writes and hides its own tombstones.
    auto [writing, status] = container.transaction();
    if (!expect_equal(status, success_k)) return;
    expect_equal(writing.erase(trivial_id_to_key<member_t>(0)), success_k);
    expect_equal(writing.upsert(trivial_id_to_member<member_t>(size)), success_k);

    std::vector<std::size_t> staged_tally(size + 1, 0);
    std::size_t staged_visits = 0;
    expect_equal(writing.for_each([&](member_t const &member) noexcept {
        ++staged_visits;
        ++staged_tally[key_slot<member_t>(member, keys)];
    }),
                 success_k);
    expect_equal(staged_visits, size);
    expect_equal(staged_tally[0], 0);
    for (std::size_t index = 1; index < size; ++index) expect_equal(staged_tally[index], 1);

    // Nothing the transaction staged is published, so the store still reports what it did before.
    expect_equal(writing.stage(), success_k);
    std::size_t published_visits = 0;
    expect_equal(container.for_each([&](member_t const &) noexcept { ++published_visits; }), success_k);
    expect_equal(published_visits, size);
}

static void test_enumeration_visits_every_member() {
    check_point_enumeration_visits_every_member<transactional_trivial_set_t>();
    check_point_enumeration_visits_every_member<transactional_heavy_set_t>();
    check_point_enumeration_visits_every_member<transactional_trivial_map_t>();
    check_point_enumeration_visits_every_member<transactional_composite_map_t>();
    check_point_enumeration_visits_every_member<transactional_heavy_map_t>();
}

static void test_insert_strategies() {
    check_point_insert_strategies<transactional_trivial_set_t>();
    check_point_insert_strategies<transactional_heavy_set_t>();
    check_point_insert_strategies<transactional_trivial_map_t>();
    check_point_insert_strategies<transactional_composite_map_t>();
    check_point_insert_strategies<transactional_heavy_map_t>();
}

static void test_erase_visibility() {
    check_point_erase_visibility<transactional_trivial_set_t>();
    check_point_erase_visibility<transactional_heavy_set_t>();
    check_point_erase_visibility<transactional_trivial_map_t>();
    check_point_erase_visibility<transactional_composite_map_t>();
    check_point_erase_visibility<transactional_heavy_map_t>();
}

static void test_rollback_restores_store() {
    check_point_rollback_restores_store<transactional_trivial_set_t>();
    check_point_rollback_restores_store<transactional_heavy_set_t>();
    check_point_rollback_restores_store<transactional_trivial_map_t>();
    check_point_rollback_restores_store<transactional_composite_map_t>();
    check_point_rollback_restores_store<transactional_heavy_map_t>();
}

static void test_staging_survives_growth() {
    check_point_staging_survives_growth<transactional_trivial_set_t>();
    check_point_staging_survives_growth<transactional_heavy_set_t>();
    check_point_staging_survives_growth<transactional_trivial_map_t>();
    check_point_staging_survives_growth<transactional_composite_map_t>();
    check_point_staging_survives_growth<transactional_heavy_map_t>();
}

#pragma endregion Point Access Tests

#pragma region Consistency and Transaction Tests

/**
 *  @brief Tests that a watch on an erased version records the shape validation re-derives.
 *
 *  The tombstone is built by hand because the public surface hides one: a caller that kept the
 *  version it erased holds exactly this, and handing it back must not doom every later commit.
 */
template <typename container_type_>
static void check_watch_on_erased_version_commits() {

    using container_t = container_type_;
    using member_t = typename container_t::value_type;
    using versioned_entry_t = typename container_t::versioned_entry_t;

    container_t container;
    {
        auto [writer, writer_status] = container.transaction();
        if (!expect_equal(writer_status, success_k)) return;
        expect_equal(writer.insert(trivial_id_to_member<member_t>(1)), success_k);
        expect_equal(writer.stage(), success_k);
        expect_equal(writer.commit(), success_k);
    }

    generation_t erased_generation = 0;
    {
        auto [eraser, eraser_status] = container.transaction();
        if (!expect_equal(eraser_status, success_k)) return;
        expect_equal(eraser.erase(trivial_id_to_key<member_t>(1)), success_k);
        erased_generation = eraser.generation();
        expect_equal(eraser.stage(), success_k);
        expect_equal(eraser.commit(), success_k);
    }
    expect_equal(container.contains(trivial_id_to_key<member_t>(1)), false);

    auto [watcher, watcher_status] = container.transaction();
    if (!expect_equal(watcher_status, success_k)) return;
    versioned_entry_t tombstone {trivial_id_to_member<member_t>(1)};
    tombstone.generation = erased_generation;
    tombstone.presence = presence_t::erased_k;
    expect_equal(watcher.watch(tombstone), success_k);
    expect_equal(watcher.insert(trivial_id_to_member<member_t>(2)), success_k);
    expect_equal(watcher.stage(), success_k);
    expect_equal(watcher.commit(), success_k);
    expect_equal(container.contains(trivial_id_to_key<member_t>(2)), true);
}

static void test_watch_on_erased_version_commits() {
    check_watch_on_erased_version_commits<transactional_trivial_set_t>();
}

#pragma endregion Consistency and Transaction Tests

#pragma region Reserve

/**
 *  @brief A capacity hint reaches the slab the table grows, rather than being swallowed.
 *
 *  The ledger is what makes the difference observable: a hint that is honoured asks the allocator
 *  for a slab before any element is written, and a hint that is merely accepted asks for nothing.
 */
static void test_reserve_reaches_the_slab() {
    using member_t = mapping<trivial_key_t, int>;
    using ledgered_entry_t = transactional_tracking_map_t::versioned_entry_t;
    constexpr std::size_t reserved_k = 64;

    allocation_ledger_t ledger;
    {
        transactional_tracking_map_t container {stateful_allocator_t {ledger}};
        expect_equal(ledger.allocations, std::size_t {0});

        expect_equal(container.reserve(reserved_k), success_k);
        expect_equal(ledger.allocations, std::size_t {1});
        // The allocator hands out bytes, so the one slab has to cover what the reserved entries occupy.
        expect_true(ledger.largest_request_elements() >= reserved_k * sizeof(ledgered_entry_t));

        for (trivial_id_t identifier = 0; identifier != reserved_k; ++identifier)
            expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier, 1)), success_k);
        expect_equal(container.size(), reserved_k);
        // Honoured rather than merely accepted: the writes the hint covered grew nothing.
        expect_equal(ledger.allocations, std::size_t {1});
    }
    ledger.check_balanced();

    // A slab the budget refuses is reported rather than thrown, which is the whole point of a status.
    allocation_ledger_t starved;
    starved.refuse_everything();
    {
        transactional_tracking_map_t container {stateful_allocator_t {starved}};
        expect_equal(container.reserve(reserved_k), status_t::out_of_memory_heap_k);
        expect_equal(container.size(), 0);
    }
    starved.check_balanced();
}

#pragma endregion Reserve

using budgeted_transactional_set_t = monotonic_hash_set<budgeted_key_t>;

} // namespace ashvardanian::smashtable::test

using namespace ashvardanian::smashtable::test;

int main(int argc, char **argv) {
    start_test_run(argc, argv);

    run_store_cases<transactional_trivial_set_t>("transactional_trivial_set_t");
    run_store_cases<transactional_heavy_set_t>("transactional_heavy_set_t");
    run_store_cases<transactional_trivial_map_t>("transactional_trivial_map_t");
    run_store_cases<transactional_tracking_map_t>("transactional_tracking_map_t");
    run_store_cases<transactional_composite_map_t>("transactional_composite_map_t");
    run_store_cases<transactional_heavy_map_t>("transactional_heavy_map_t");
    run_element_cases<monotonic_hash_set_family>("monotonic_hash_set");

    run_test_case("test_insert_strategies", test_insert_strategies);
    run_test_case("test_enumeration_visits_every_member", test_enumeration_visits_every_member);
    run_test_case("test_erase_visibility", test_erase_visibility);
    run_test_case("test_rollback_restores_store", test_rollback_restores_store);
    run_test_case("test_staging_survives_growth", test_staging_survives_growth);

    run_test_case("test_watch_on_erased_version_commits", test_watch_on_erased_version_commits);

    run_test_case("test_reserve_reaches_the_slab", test_reserve_reaches_the_slab);

    return finish_test_run();
}
