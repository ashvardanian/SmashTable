/**
 *  @file test/snapshot_store.cpp
 *  @author Ash Vardanian
 *  @date August 17, 2026
 *  @brief Test instantiations for @c snapshot_store.
 *
 *  Covers the promise that separates it from @c monotonic_store - a read answered at the stamp the
 *  transaction opened on - over both an ordered core and the open-addressed table, since the
 *  composite-key representation is uniform.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cstddef> // `std::size_t`
#include <cstdint> // `std::uint8_t`

#include <algorithm>   // `std::find`, `std::max_element`, `std::sort`, `std::next_permutation`
#include <atomic>      // `std::atomic`
#include <chrono>      // `std::chrono::steady_clock`
#include <map>         // `std::map`
#include <numeric>     // `std::iota`
#include <optional>    // `std::optional`
#include <string_view> // `std::string_view`
#include <thread>      // `std::thread`
#include <vector>      // `std::vector`

#include <forkunion.hpp>

#include <smashtable/locked_store.hpp>
#include <smashtable/snapshot_store.hpp>
#include <smashtable/monotonic_store.hpp>
#include <smashtable/partitioned_store.hpp>
#include <smashtable/reference_store.hpp>

#include "harness.hpp"
#include "fixtures.hpp"
#include "batch_atomicity.hpp"
#include "consistency.hpp"
#include "fuzz.hpp"
#include "sharded_concurrency.hpp"
#include "surface_parity.hpp"

namespace fu = ashvardanian::forkunion;

namespace ashvardanian::smashtable::test {

#pragma region Type Aliases

/**
 *  Tests: Snapshot reads, phantom-free ranges, run-based reclamation on a linked core.
 *  Ordering: ✓.
 *  Copy: Trivial, over `key & value`.
 *  Memory: Stack.
 */
using snapshot_avl_map_t =
    snapshot_avl_map<trivial_key_t, int, std::less<trivial_key_t>, std::allocator<mapping<trivial_key_t, int>>>;

/** The same core and members at the serializable level, so a suite can compare the two directly. */
using serializable_avl_map_t =
    serializable_avl_map<trivial_key_t, int, std::less<trivial_key_t>, std::allocator<mapping<trivial_key_t, int>>>;

/** Serializable over an allocator that can be told to refuse, so a read can be made to fail. */
using budgeted_serializable_avl_map_t =
    serializable_avl_map<trivial_key_t, int, std::less<trivial_key_t>, stateful_allocator<mapping<trivial_key_t, int>>>;

/** The same members one rung down, where nothing is recorded and so nothing can fail to be. */
using budgeted_snapshot_avl_map_t =
    snapshot_avl_map<trivial_key_t, int, std::less<trivial_key_t>, stateful_allocator<mapping<trivial_key_t, int>>>;

/** Serializable and real-time ordered, so it must refuse everything the rung below refuses. */
using strict_serializable_avl_map_t = strict_serializable_avl_map<trivial_key_t, int, std::less<trivial_key_t>,
                                                                  std::allocator<mapping<trivial_key_t, int>>>;

/**
 *  Tests: The same suites over the weight-balanced core.
 *  Ordering: ✓.
 *  Copy: Trivial, over `key & value`.
 *  Memory: Stack.
 */
using snapshot_wb_map_t =
    snapshot_wb_map<trivial_key_t, int, std::less<trivial_key_t>, std::allocator<mapping<trivial_key_t, int>>>;

/**
 *  Tests: What an order statistic costs, since every comparison this comparator makes is counted.
 *  Ordering: ✓.
 *  Copy: Trivial, over `key & value`.
 *  Memory: Stack.
 */
using snapshot_ranked_map_t =
    snapshot_wb_map<trivial_key_t, int, counting_comparator_t, std::allocator<mapping<trivial_key_t, int>>>;

/**
 *  Tests: Composite keys on the open-addressed core, where equality separates versions.
 *  Ordering: ✗.
 *  Copy: Trivial, over `key & value`.
 *  Memory: Stack.
 */
using snapshot_hash_map_t = snapshot_hash_map<trivial_key_t, int>;

/**
 *  Tests: Staging and reclamation with a key that allocates.
 *  Ordering: ✗.
 *  Copy: .copy() → expected<T>.
 *  Memory: Heap.
 */
using snapshot_heavy_set_t = snapshot_hash_set<heavy_key_t>;

/** The status of @c foreign_expected, an enumeration SmashTable has never seen. */
enum class foreign_status_t { succeeded_k, refused_k };

/** A result shaped like another library's own: a value paired with a status, success tested through
 *  @c explicit @c operator @c bool, and nothing of SmashTable's @c expected. */
template <typename value_type_>
struct foreign_expected {
    value_type_ value;
    foreign_status_t status;

    explicit operator bool() const noexcept { return status == foreign_status_t::succeeded_k; }
};

/** A move-only key copying through @c foreign_expected, and refusing to copy while it is empty. */
struct foreign_key_t {
    std::string_view text;

    foreign_key_t() noexcept = default;
    explicit foreign_key_t(std::string_view text_view) noexcept : text(text_view) {}
    foreign_key_t(foreign_key_t &&) noexcept = default;
    foreign_key_t &operator=(foreign_key_t &&) noexcept = default;

    foreign_expected<foreign_key_t> copy() const noexcept {
        if (text.empty()) return {foreign_key_t {}, foreign_status_t::refused_k};
        return {foreign_key_t {text}, foreign_status_t::succeeded_k};
    }

    char const *data() const noexcept { return text.data(); }
    std::size_t size() const noexcept { return text.size(); }
    bool operator==(foreign_key_t const &) const noexcept = default;
};

/**
 *  Tests: A key whose copy answers another library's expected-like result.
 *  Ordering: ✗.
 *  Copy: .copy() → expected-like.
 *  Memory: Stack.
 */
using foreign_key_map_t = strict_serializable_hash_map<foreign_key_t, int>;

/**
 *  Tests: One snapshot and one stamp shared by sixteen independently locked partitions.
 *  Ordering: ✓.
 *  Copy: Trivial, over `key & value`.
 *  Memory: Stack.
 */
using sharded_snapshot_map_t = partitioned_store<snapshot_avl_map_t>;

/** The mutex and the commit order with every shared word owned through ForkUnion's reference for
 *  this build, and every wait handed to its waiter, which no sanitizer sees into. */
using forkunion_mutex_t = spin_shared_mutex<fu::preferred_yield_t, fu::preferred_atomic_ref>;
using forkunion_order_t =
    basic_commit_order<16, 4, order_sharing_t::shared_k, fu::preferred_yield_t, fu::preferred_atomic_ref>;

static_assert(an_extended_atomic_ref<fu::preferred_atomic_ref<std::uint64_t>, std::uint64_t>,
              "a reference short of the concept would pass as a ForkUnion case over the fallback loops");
static_assert(an_extended_atomic_ref<fu::preferred_atomic_ref<std::uint32_t>, std::uint32_t>,
              "the mutex word is narrower than a stamp, and must reach the same verbs");

/**
 *  Tests: Sixteen stamped partitions locked, ordered and waited on through ForkUnion.
 *  Ordering: ✓.
 *  Copy: Trivial, over key and value.
 *  Memory: Stack.
 */
using sharded_snapshot_map_forkunion_t =
    partitioned_map<snapshot_avl_map_t, hash<trivial_key_t>, forkunion_mutex_t, 16, forkunion_order_t>;

/** The same map behind one mutex, which is what a group of stores on one order is made of. */
using locked_snapshot_map_t = locked_store<snapshot_avl_map_t>;

/** The same again behind a mutex that fails the suite rather than wait on its own thread, so a
 *  refused group that left a lock behind cannot hang it. */
using solitary_locked_snapshot_map_t = locked_store<snapshot_avl_map_t, solitary_mutex_t>;

/** The same two cores built into a shared order rather than each making its own, which is what a
 *  group of stores is. */
using grouped_snapshot_map_t = typename snapshot_avl_map_t::template rebind_order<commit_order_t>;
using grouped_serializable_map_t = typename serializable_avl_map_t::template rebind_order<commit_order_t>;

/** The same map behind one mutex, where sharding has nothing to weaken. */
using monotonic_avl_map_t =
    monotonic_avl_map<trivial_key_t, int, std::less<trivial_key_t>, std::allocator<mapping<trivial_key_t, int>>>;

/** A part that decides visibility by what is published, not by a stamp, so sharding caps it. */
using sharded_monotonic_map_t = partitioned_store<monotonic_avl_map_t>;

/** The same map over an allocator that can be told to refuse, so a stage or a rollback can fail. */
using budgeted_monotonic_avl_map_t =
    monotonic_avl_map<trivial_key_t, int, std::less<trivial_key_t>, stateful_allocator<mapping<trivial_key_t, int>>>;

/** The @c std::set-backed oracle, which the range surfaces are checked against. */
using reference_avl_map_t =
    reference_map<trivial_key_t, int, std::less<trivial_key_t>, std::allocator<mapping<trivial_key_t, int>>>;

/** The oracle behind sixteen partition locks, so the sharded suites can be checked against it. */
using sharded_reference_map_t = partitioned_store<reference_avl_map_t>;

/** The weight-balanced part of the lower isolation level, which is where its ordinals live. */
using monotonic_wb_map_t =
    monotonic_wb_map<trivial_key_t, int, std::less<trivial_key_t>, std::allocator<mapping<trivial_key_t, int>>>;

/** The lower isolation level over the open-addressed core, where only an unordered walk exists. */
using monotonic_hash_map_t = monotonic_hash_map<trivial_key_t, int>;

/** Whether a store offers the open-ended range erases, which only an ordered core can answer. */
template <typename store_type_>
concept a_store_with_open_ended_erase = requires(store_type_ &store) {
    store.erase_from(trivial_key_t {0});
    store.erase_up_to(trivial_key_t {0});
};

static_assert(a_store_with_open_ended_erase<snapshot_avl_map_t>, "an ordered core walks the keyspace from either end");
static_assert(a_store_with_open_ended_erase<monotonic_avl_map_t>, "the same surface, one isolation level down");
static_assert(a_store_with_open_ended_erase<reference_avl_map_t>, "the oracle is ordered by construction");
static_assert(!a_store_with_open_ended_erase<snapshot_hash_map_t>,
              "an unordered core refuses these exactly as it refuses `erase_range`");

static_assert(sharded_snapshot_map_t::isolation_k == isolation_t::snapshot_k,
              "sixteen partitions sharing one order keep the promise the part makes alone");
static_assert(partitioned_store<snapshot_avl_map_t, hash<trivial_key_t>, spin_shared_mutex_t, 1>::isolation_k ==
                  isolation_t::snapshot_k,
              "a single partition never had anything to weaken");
static_assert(sharded_monotonic_map_t::isolation_k == isolation_t::read_committed_k,
              "a part without a stamp is still caught between two partition locks");
static_assert(partitioned_store<monotonic_avl_map_t, hash<trivial_key_t>, spin_shared_mutex_t, 1>::isolation_k ==
                  monotonic_avl_map_t::isolation_k,
              "one partition of an unstamped part is exactly the part");

#pragma endregion Type Aliases

#pragma region Helpers

/** The value stored under @p identifier, or @c key_not_found_k where the key is not readable. */
template <typename readable_type_>
static expected<int> mapped_or_absent(readable_type_ const &readable, trivial_id_t identifier) noexcept {
    expected<int> observed {status_t::key_not_found_k};
    expect_equal(readable.find(
                     trivial_key_t {identifier}, [&](auto const &member) noexcept { observed = member.mapped; },
                     []() noexcept {}),
                 success_k);
    return observed;
}

/** The identifier at @p ordinal, or @c key_not_found_k where the ordinal is past the last key. */
template <typename readable_type_>
static expected<trivial_id_t> selected_or_absent(readable_type_ const &readable, std::size_t ordinal) noexcept {
    expected<trivial_id_t> drawn {status_t::key_not_found_k};
    expect_equal(readable.select(
                     ordinal, [&](auto const &member) noexcept { drawn = member.key.unique_id; }, []() noexcept {}),
                 success_k);
    return drawn;
}

/** The ordinal of @p identifier, or @c key_not_found_k where no readable version holds it. */
template <typename readable_type_>
static expected<std::size_t> ranked_or_absent(readable_type_ const &readable, trivial_id_t identifier) noexcept {
    expected<std::size_t> position {status_t::key_not_found_k};
    expect_equal(
        readable.rank(
            trivial_key_t {identifier}, [&](std::size_t ordinal) noexcept { position = ordinal; }, []() noexcept {}),
        success_k);
    return position;
}

/** How many versions a sweep reclaimed, insisting the sweep could run at all. */
template <typename store_type_, typename... bounds_types_>
[[nodiscard]] static std::size_t vacuumed(store_type_ &store, bounds_types_ &&...bounds) {
    auto const [reclaimed, status] = store.vacuum(std::forward<bounds_types_>(bounds)...);
    if (!expect_equal(status, success_k)) return 0;
    return reclaimed;
}

/** Publishes @p value under @p identifier through a committed transaction. */
template <typename store_type_>
static void commit_write(store_type_ &store, trivial_id_t identifier, int value) {
    using member_t = typename store_type_::value_type;
    auto [writer, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    expect_equal(writer.upsert(trivial_id_to_member<member_t>(identifier, value)), success_k);
    expect_equal(writer.stage(), success_k);
    expect_equal(writer.commit(), success_k);
}

/** Erases @p identifier through a committed transaction. */
template <typename store_type_>
static void commit_erase(store_type_ &store, trivial_id_t identifier) {
    auto [writer, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    expect_equal(writer.erase(trivial_key_t {identifier}), success_k);
    expect_equal(writer.stage(), success_k);
    expect_equal(writer.commit(), success_k);
}

#pragma endregion Helpers

#pragma region Isolation Tests

/** Tests that the store advertises Snapshot Isolation and meets the optimistic store contract */
template <typename store_type_>
static void test_isolation_traits() {
    static_assert(store_type_::isolation_k == isolation_t::snapshot_k,
                  "the store exists to promise Snapshot Isolation");
    static_assert(at_least(store_type_::isolation_k, isolation_t::monotonic_atomic_view_k),
                  "Snapshot Isolation subsumes what `monotonic_store` promises");
    static_assert(an_optimistically_concurrent_store<store_type_>,
                  "the store stages, validates and commits like every other optimistic store");
    static_assert(store_type_::is_transactional::value,
                  "the store reports itself transactional, so generic code reaches its transactions");

    store_type_ store;
    expect_true(store.empty());
    expect_equal(store.versions_count(), 0);
}

/** Tests that a read repeated inside one transaction survives an external commit */
template <typename store_type_>
static void test_repeated_read_is_stable() {

    store_type_ store;
    commit_write(store, 1, 100);
    commit_write(store, 2, 200);

    auto [reader, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    expect_equal(mapped_or_absent(reader, 1), 100);

    commit_write(store, 1, 111);
    commit_erase(store, 2);
    expect_equal(mapped_or_absent(store, 1), 111);
    expect_equal(mapped_or_absent(store, 2), status_t::key_not_found_k);

    // The snapshot was fixed when the reader opened, so neither commit reaches it.
    expect_equal(mapped_or_absent(reader, 1), 100);
    expect_equal(mapped_or_absent(reader, 2), 200);
    expect_equal(reader.contains(trivial_key_t {2}), true);
}

/** Tests that a transaction reads its own writes before and after they are published */
template <typename store_type_>
static void test_reads_own_writes() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    commit_write(store, 1, 100);

    auto [writer, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    expect_equal(writer.upsert(trivial_id_to_member<member_t>(1, 101)), success_k);
    expect_equal(mapped_or_absent(writer, 1), 101);
    expect_equal(mapped_or_absent(store, 1), 100);

    expect_equal(writer.stage(), success_k);
    expect_equal(writer.commit(), success_k);
    expect_equal(mapped_or_absent(store, 1), 101);
    expect_equal(mapped_or_absent(writer, 1), 101);
}

/** Tests that a range walked twice inside one transaction admits no phantom */
template <typename store_type_>
static void test_range_admits_no_phantoms() {
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != 10; identifier += 2) commit_write(store, identifier, 10);

    auto [reader, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;

    auto collect = [&]() {
        std::vector<trivial_id_t> seen;
        expect_equal(reader.range(trivial_key_t {0}, trivial_key_t {10},
                                  [&](auto const &member) noexcept { seen.push_back(member.key.unique_id); }),
                     success_k);
        return seen;
    };

    std::vector<trivial_id_t> const first = collect();
    expect_equal(first.size(), 5);

    // Every shape of external change at once: an insertion inside the window, an overwrite, an erase.
    commit_write(store, 3, 33);
    commit_write(store, 4, 44);
    commit_erase(store, 6);

    std::vector<trivial_id_t> const second = collect();
    expect_true(first == second);
    expect_equal(mapped_or_absent(reader, 4), 10);

    std::vector<trivial_id_t> outside;
    expect_equal(store.range(trivial_key_t {0}, trivial_key_t {10},
                             [&](auto const &member) noexcept { outside.push_back(member.key.unique_id); }),
                 success_k);
    expect_equal(outside.size(), 5);
}

/** Tests that the bounds a transaction reports also come from its own snapshot */
template <typename store_type_>
static void test_bounds_follow_the_snapshot() {
    store_type_ store;
    commit_write(store, 2, 20);
    commit_write(store, 6, 60);

    auto [reader, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    commit_write(store, 4, 40);

    trivial_id_t after_two = 0;
    expect_equal(reader.upper_bound(
                     trivial_key_t {2}, [&](auto const &member) noexcept { after_two = member.key.unique_id; },
                     []() noexcept { expect_true(false, "the reader's snapshot still holds key 6"); }),
                 success_k);
    expect_equal(after_two, 6);

    trivial_id_t from_three = 0;
    expect_equal(reader.lower_bound(
                     trivial_key_t {3}, [&](auto const &member) noexcept { from_three = member.key.unique_id; },
                     []() noexcept { expect_true(false, "the reader's snapshot still holds key 6"); }),
                 success_k);
    expect_equal(from_three, 6);

    trivial_id_t published = 0;
    expect_equal(store.lower_bound(
                     trivial_key_t {3}, [&](auto const &member) noexcept { published = member.key.unique_id; },
                     []() noexcept { expect_true(false, "key 4 is published"); }),
                 success_k);
    expect_equal(published, 4);
}

#pragma endregion Isolation Tests

#pragma region Conflict Tests

/** Tests that the first of two transactions writing one key keeps it */
template <typename store_type_>
static void test_first_committer_wins() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    commit_write(store, 1, 100);

    auto [early, early_status] = store.transaction();
    if (!expect_equal(early_status, success_k)) return;
    auto [late, late_status] = store.transaction();
    if (!expect_equal(late_status, success_k)) return;

    expect_equal(early.upsert(trivial_id_to_member<member_t>(1, 111)), success_k);
    expect_equal(late.upsert(trivial_id_to_member<member_t>(1, 222)), success_k);

    expect_equal(early.stage(), success_k);
    expect_equal(early.commit(), success_k);

    // The loser is turned away rather than overwriting a version it never read.
    expect_equal(late.stage(), status_t::write_conflict_k);
    expect_equal(mapped_or_absent(store, 1), 111);
}

/** A staged transaction reserves the keys it writes and watches, so a rival is refused at stage
 *  rather than at commit, and lands once the reservation is given back. */
template <typename store_type_>
static void test_conflict_caught_after_staging() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    commit_write(store, 1, 100);

    auto [early, early_status] = store.transaction();
    if (!expect_equal(early_status, success_k)) return;
    auto [late, late_status] = store.transaction();
    if (!expect_equal(late_status, success_k)) return;

    expect_equal(early.upsert(trivial_id_to_member<member_t>(1, 111)), success_k);
    expect_equal(late.upsert(trivial_id_to_member<member_t>(1, 222)), success_k);

    expect_equal(early.stage(), success_k);
    expect_equal(late.stage(), status_t::write_conflict_k);
    expect_equal(mapped_or_absent(store, 1), 100);
    expect_equal(early.rollback(), success_k);
    expect_equal(late.stage(), success_k);
    expect_equal(late.commit(), success_k);
    expect_equal(mapped_or_absent(store, 1), 222);

    // A watch shares its key with other watches and with nothing written, not even a direct write.
    auto [watcher, watcher_status] = store.transaction();
    if (!expect_equal(watcher_status, success_k)) return;
    auto [fellow, fellow_status] = store.transaction();
    if (!expect_equal(fellow_status, success_k)) return;
    auto [writer, writer_status] = store.transaction();
    if (!expect_equal(writer_status, success_k)) return;

    expect_equal(watcher.watch(trivial_key_t {1}), success_k);
    expect_equal(fellow.watch(trivial_key_t {1}), success_k);
    expect_equal(writer.upsert(trivial_id_to_member<member_t>(1, 333)), success_k);

    expect_equal(watcher.stage(), success_k);
    expect_equal(fellow.stage(), success_k);
    expect_equal(writer.stage(), status_t::write_conflict_k);
    expect_equal(store.upsert(trivial_id_to_member<member_t>(1, 444)), status_t::write_conflict_k);
    expect_equal(watcher.commit(), success_k);
    [[maybe_unused]] std::size_t const swept = vacuumed(store);
    expect_equal(writer.stage(), status_t::write_conflict_k);
    expect_equal(fellow.rollback(), success_k);
    expect_equal(writer.stage(), success_k);
    expect_equal(writer.commit(), success_k);
    expect_equal(mapped_or_absent(store, 1), 333);
}

/** Tests that a watch on a key someone else published over refuses the commit */
template <typename store_type_>
static void test_watch_refuses_lost_update() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    commit_write(store, 1, 100);
    commit_write(store, 2, 200);

    auto [reader, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    int observed = -1;
    expect_equal(
        reader.find_and_watch(
            trivial_key_t {1}, [&](auto const &member) noexcept { observed = member.mapped; }, []() noexcept {}),
        success_k);
    expect_equal(observed, 100);
    expect_equal(reader.upsert(trivial_id_to_member<member_t>(2, 222)), success_k);

    commit_write(store, 1, 111);
    expect_equal(reader.stage(), status_t::read_conflict_k);
    expect_equal(mapped_or_absent(store, 2), 200);
}

/** Tests that a watch on an absent key refuses a commit that raced an insert */
template <typename store_type_>
static void test_watch_records_absence() {
    using member_t = typename store_type_::value_type;
    store_type_ store;

    auto [reader, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    bool missed = false;
    expect_equal(reader.find_and_watch(
                     trivial_key_t {1}, [](auto const &) noexcept {}, [&]() noexcept { missed = true; }),
                 success_k);
    expect_true(missed);
    expect_equal(reader.upsert(trivial_id_to_member<member_t>(2, 222)), success_k);

    commit_write(store, 1, 111);
    expect_equal(reader.stage(), status_t::read_conflict_k);
}

/** Tests that a watch on an absent key refuses a commit that inserted and erased it since */
template <typename store_type_>
static void test_watch_spans_insert_then_erase() {
    using member_t = typename store_type_::value_type;
    store_type_ store;

    auto [reader, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    bool missed = false;
    expect_equal(reader.find_and_watch(
                     trivial_key_t {1}, [](auto const &) noexcept {}, [&]() noexcept { missed = true; }),
                 success_k);
    expect_true(missed);
    expect_equal(reader.upsert(trivial_id_to_member<member_t>(2, 222)), success_k);

    // The key is back to missing, and two commits the reader never saw sit between the two absences,
    // so resolving to the same shape is not the key having stood still.
    commit_write(store, 1, 111);
    commit_erase(store, 1);
    expect_equal(mapped_or_absent(store, 1), status_t::key_not_found_k);
    expect_equal(reader.stage(), status_t::read_conflict_k);
}

/** Tests that rollback hands staged writes back and lets a retry commit them */
template <typename store_type_>
static void test_rollback_returns_writes() {
    using member_t = typename store_type_::value_type;
    store_type_ store;

    auto [writer, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    expect_equal(writer.upsert(trivial_id_to_member<member_t>(1, 100)), success_k);
    expect_equal(writer.upsert(trivial_id_to_member<member_t>(2, 200)), success_k);
    expect_equal(writer.stage(), success_k);
    expect_equal(writer.changes_count(), 0);

    expect_equal(writer.rollback(), success_k);
    expect_equal(writer.changes_count(), 2);
    expect_equal(store.versions_count(), 0);
    expect_true(store.empty());

    expect_equal(writer.stage(), success_k);
    expect_equal(writer.commit(), success_k);
    expect_equal(store.size(), 2);
    expect_equal(mapped_or_absent(store, 2), 200);
}

/** Tests that an abandoned transaction leaves nothing behind and unpins the mark */
template <typename store_type_>
static void test_abandoned_transaction_leaves_nothing() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    commit_write(store, 1, 100);

    {
        auto [abandoned, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        expect_equal(abandoned.upsert(trivial_id_to_member<member_t>(1, 111)), success_k);
        expect_equal(abandoned.stage(), success_k);
        expect_equal(store.versions_count(trivial_key_t {1}), 2);
        expect_equal(store.open_snapshots(), 1);
    }

    expect_equal(store.open_snapshots(), 0);
    expect_equal(store.versions_count(trivial_key_t {1}), 1);
    expect_equal(mapped_or_absent(store, 1), 100);
}

#pragma endregion Conflict Tests

#pragma region Reclamation Tests

/** Tests that with nothing open a key falls back to a single version on the next commit */
template <typename store_type_>
static void test_version_tail_collapses() {
    store_type_ store;
    for (int value = 0; value != 8; ++value) {
        commit_write(store, 1, value);
        expect_equal(store.open_snapshots(), 0);
        expect_equal(store.versions_count(trivial_key_t {1}), 1);
        expect_equal(store.versions_count(), 1);
    }
    expect_equal(mapped_or_absent(store, 1), 7);
    expect_equal(vacuumed(store), 0);
}

/** Tests that an open transaction pins the versions its snapshot still reaches */
template <typename store_type_>
static void test_open_transaction_pins_versions() {
    store_type_ store;
    commit_write(store, 1, 100);

    {
        auto [reader, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        commit_write(store, 1, 111);
        commit_write(store, 1, 222);

        // The mark cannot pass the reader, so the version it opened on stays reachable.
        expect_equal(store.versions_count(trivial_key_t {1}), 3);
        expect_equal(vacuumed(store), 0);
        expect_equal(store.versions_count(trivial_key_t {1}), 3);
        expect_equal(mapped_or_absent(reader, 1), 100);
    }

    expect_equal(store.open_snapshots(), 0);
    expect_equal(vacuumed(store), 2);
    expect_equal(store.versions_count(trivial_key_t {1}), 1);
    expect_equal(mapped_or_absent(store, 1), 222);
}

/** Tests that a committed tombstone is reclaimed once the mark passes the erasure */
template <typename store_type_>
static void test_tombstones_are_reclaimed() {
    store_type_ store;
    commit_write(store, 1, 100);
    commit_write(store, 2, 200);

    {
        auto [reader, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        commit_erase(store, 1);

        // The erasure hides the key from every reader that can see it, and pins it for the one that cannot.
        expect_equal(mapped_or_absent(store, 1), status_t::key_not_found_k);
        expect_equal(mapped_or_absent(reader, 1), 100);
        expect_equal(store.size(), 1);
        expect_equal(store.versions_count(trivial_key_t {1}), 2);
        expect_equal(vacuumed(store), 0);
    }

    expect_equal(vacuumed(store), 2);
    expect_equal(store.versions_count(trivial_key_t {1}), 0);
    expect_equal(store.versions_count(), 1);
    expect_equal(store.size(), 1);
    expect_equal(mapped_or_absent(store, 2), 200);
}

/** Tests that an erase committed with nothing open costs the store no entry at all */
template <typename store_type_>
static void test_erase_with_nothing_open_costs_nothing() {
    store_type_ store;
    commit_write(store, 1, 100);
    commit_erase(store, 1);

    expect_equal(store.versions_count(trivial_key_t {1}), 0);
    expect_equal(store.versions_count(), 0);
    expect_true(store.empty());
    expect_equal(vacuumed(store), 0);
}

/** Tests that a direct write outside any transaction publishes and prunes on the spot */
template <typename store_type_>
static void test_direct_writes_prune_themselves() {
    using member_t = typename store_type_::value_type;
    store_type_ store;

    for (int value = 0; value != 8; ++value)
        expect_equal(store.upsert(trivial_id_to_member<member_t>(1, value)), success_k);
    expect_equal(store.versions_count(), 1);
    expect_equal(mapped_or_absent(store, 1), 7);

    expect_equal(store.erase(trivial_key_t {1}), success_k);
    expect_equal(store.versions_count(), 0);
    expect_equal(store.erase(trivial_key_t {1}), status_t::key_not_found_k);
    expect_true(store.empty());
}

/** Tests that neither a direct write nor a sweep touches a version an open transaction staged */
template <typename store_type_>
static void test_pruning_spares_staged_versions() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    commit_write(store, 1, 100);

    auto [writer, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    expect_equal(writer.upsert(trivial_id_to_member<member_t>(1, 111)), success_k);
    expect_equal(writer.stage(), success_k);
    expect_equal(store.versions_count(trivial_key_t {1}), 2);

    // A staged version carries no stamp, so no mark can reach past it, and it claims its key.
    expect_equal(store.upsert(trivial_id_to_member<member_t>(1, 999)), status_t::write_conflict_k);
    expect_equal(vacuumed(store), 0);
    expect_equal(store.versions_count(trivial_key_t {1}), 2);
    expect_equal(mapped_or_absent(store, 1), 100);

    expect_equal(writer.rollback(), success_k);
    expect_equal(writer.changes_count(), 1);
    expect_equal(store.upsert(trivial_id_to_member<member_t>(1, 999)), success_k);
    expect_equal(mapped_or_absent(store, 1), 999);
}

/** Tests that many keys and many versions survive a single sweep intact */
template <typename store_type_>
static void test_bulk_sweep_keeps_every_reader_whole() {
    using member_t = typename store_type_::value_type;
    constexpr trivial_id_t keys_k = 64;
    constexpr int rounds_k = 3;
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) commit_write(store, identifier, 0);

    {
        auto [reader, reader_status] = store.transaction();
        if (!expect_equal(reader_status, success_k)) return;
        for (int round = 1; round <= rounds_k; ++round) {
            auto [writer, writer_status] = store.transaction();
            if (!expect_equal(writer_status, success_k)) return;
            for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier)
                expect_equal(writer.upsert(trivial_id_to_member<member_t>(identifier, round)), success_k);
            expect_equal(writer.stage(), success_k);
            expect_equal(writer.commit(), success_k);
        }

        for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) {
            expect_equal(mapped_or_absent(reader, identifier), 0);
            expect_equal(mapped_or_absent(store, identifier), rounds_k);
        }
        expect_equal(store.versions_count(), keys_k * (rounds_k + 1));
    }

    expect_equal(vacuumed(store), keys_k * rounds_k);
    expect_equal(store.versions_count(), keys_k);
    expect_equal(store.size(), keys_k);
}

/** The oldest snapshot any open reader answers at, which is what retention may not pass. */
template <typename store_type_>
static generation_t oldest_open_snapshot(
    store_type_ const &store, std::vector<std::optional<typename store_type_::transaction_t>> const &readers) {
    // A reader opens at or below the stamp it found, so the published one is the answer when none is open.
    generation_t oldest = store.published_stamp();
    for (auto const &reader : readers)
        if (reader) oldest = min_of(oldest, reader->snapshot());
    return oldest;
}

/** Tests that the mark never passes the oldest open snapshot, through every arrival and departure
 *  order. It is a bound rather than an equality: readers are counted by bucket, so once two of them
 *  share one the mark answers that bucket's floor, which is at or below the older of the two. */
template <typename store_type_>
static void test_low_water_mark_tracks_the_oldest_reader() {
    using transaction_t = typename store_type_::transaction_t;
    constexpr std::size_t readers_k = 4;

    std::vector<std::size_t> closing_order(readers_k);
    std::iota(closing_order.begin(), closing_order.end(), std::size_t {0});
    do {
        store_type_ store;
        std::vector<std::optional<transaction_t>> readers(readers_k);

        for (std::size_t index = 0; index != readers_k; ++index) {
            commit_write(store, 1, static_cast<int>(index));
            auto [opened, status] = store.transaction();
            if (!expect_equal(status, success_k)) return;
            readers[index].emplace(std::move(opened));
            expect_equal(store.open_snapshots(), index + 1);
            expect_true(store.low_water_mark() <= oldest_open_snapshot(store, readers));
        }

        for (std::size_t position = 0; position != readers_k; ++position) {
            readers[closing_order[position]].reset();
            expect_equal(store.open_snapshots(), readers_k - position - 1);
            expect_true(store.low_water_mark() <= oldest_open_snapshot(store, readers));
            commit_write(store, 2, static_cast<int>(position));
            expect_true(store.low_water_mark() <= oldest_open_snapshot(store, readers));
        }

        expect_equal(store.open_snapshots(), 0);
        expect_equal(store.low_water_mark(), store.published_stamp(),
                     "with every reader gone the mark catches the watermark exactly");
    } while (std::next_permutation(closing_order.begin(), closing_order.end()));
}

/** Tests that a bucket that never empties still lets the mark follow its oldest reader */
template <typename store_type_>
static void test_rolling_readers_keep_reclamation_moving() {
    using transaction_t = typename store_type_::transaction_t;
    store_type_ store;
    commit_write(store, 1, 0);

    std::optional<transaction_t> holding;
    auto [first, first_status] = store.transaction();
    if (!expect_equal(first_status, success_k)) return;
    holding.emplace(std::move(first));

    for (int round = 1; round != 64; ++round) {
        commit_write(store, 1, round);

        // The next reader arrives before the one before it leaves, so no bucket ever empties -
        // which is the shape a service with one perpetually open transaction has.
        auto [opened, opened_status] = store.transaction();
        if (!expect_equal(opened_status, success_k)) return;
        std::optional<transaction_t> next;
        next.emplace(std::move(opened));
        expect_equal(store.open_snapshots(), 2);
        holding = std::move(next);

        expect_equal(store.open_snapshots(), 1);
        expect_true(store.low_water_mark() <= holding->snapshot());
        // The reader that left took its version with it, so the round keeps the write and its base.
        expect_equal(store.versions_count(trivial_key_t {1}), 2);
    }

    holding.reset();
    expect_equal(store.open_snapshots(), 0);
    expect_equal(mapped_or_absent(store, 1), 63);
}

/** Tests that a reader that stays holds retention at its own snapshot once older ones leave */
template <typename store_type_>
static void test_long_lived_reader_holds_its_own_snapshot() {
    using transaction_t = typename store_type_::transaction_t;
    store_type_ store;
    commit_write(store, 1, 0);

    std::optional<transaction_t> early;
    auto [opened_early, opened_early_status] = store.transaction();
    if (!expect_equal(opened_early_status, success_k)) return;
    early.emplace(std::move(opened_early));

    commit_write(store, 1, 1);
    auto [keeper, keeper_status] = store.transaction();
    if (!expect_equal(keeper_status, success_k)) return;
    expect_true(early->snapshot() < keeper.snapshot());

    early.reset();
    expect_true(store.low_water_mark() <= keeper.snapshot());

    for (int round = 2; round != 16; ++round) {
        commit_write(store, 1, round);
        {
            auto [churning, churning_status] = store.transaction();
            expect_equal(churning_status, success_k);
            expect_equal(store.open_snapshots(), 2);
            expect_true(store.low_water_mark() <= keeper.snapshot());
        }
        expect_equal(store.open_snapshots(), 1);
        expect_true(store.low_water_mark() <= keeper.snapshot());
        expect_equal(mapped_or_absent(keeper, 1), 1);
    }
}

#pragma endregion Reclamation Tests

#pragma region Point Access Tests

/** Tests that the four insert strategies differ exactly as documented */
template <typename store_type_>
static void test_point_insert_strategies() {
    using member_t = typename store_type_::value_type;

    store_type_ store;

    auto [writer, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    expect_equal(writer.insert(trivial_id_to_member<member_t>(1)), success_k);
    expect_equal(writer.insert(trivial_id_to_member<member_t>(1)), status_t::key_already_exists_k);
    expect_equal(writer.insert_if_missing(trivial_id_to_member<member_t>(1)), success_k);
    expect_equal(writer.upsert(trivial_id_to_member<member_t>(1)), success_k);
    expect_equal(writer.update(trivial_id_to_member<member_t>(1)), success_k);
    expect_equal(writer.update(trivial_id_to_member<member_t>(2)), status_t::key_not_found_k);
    expect_equal(writer.stage(), success_k);
    expect_equal(writer.commit(), success_k);
    expect_equal(store.size(), 1);

    expect_equal(store.insert(trivial_id_to_member<member_t>(1)), status_t::key_already_exists_k);
    expect_equal(store.insert_if_missing(trivial_id_to_member<member_t>(1)), success_k);
    expect_equal(store.insert(trivial_id_to_member<member_t>(2)), success_k);
    expect_equal(store.update(trivial_id_to_member<member_t>(3)), status_t::key_not_found_k);
    expect_equal(store.size(), 2);
    expect_equal(store.count(trivial_key_t {2}), std::size_t {1});
}

/** Tests that a key allocating on every copy stages, commits and reclaims like a trivial one */
static void test_heavy_keys_round_trip() {

    snapshot_heavy_set_t store;

    {
        auto [writer, writer_status] = store.transaction();
        if (!expect_equal(writer_status, success_k)) return;
        for (trivial_id_t identifier = 0; identifier != 16; ++identifier) {
            auto [key, key_status] = heavy_key_t::make(identifier);
            if (!expect_equal(key_status, success_k)) return;
            expect_equal(writer.upsert(std::move(key)), success_k);
        }
        expect_equal(writer.stage(), success_k);
        expect_equal(writer.commit(), success_k);
    }
    expect_equal(store.size(), 16);

    auto [probe, status] = heavy_key_t::make(trivial_id_t {3});
    if (!expect_equal(status, success_k)) return;
    expect_equal(store.contains(probe), true);
    expect_equal(store.erase(probe), success_k);
    expect_equal(store.contains(probe), false);
    expect_equal(store.versions_count(), 15);
}

/** Tests that a key copying through another library's result stages, commits and erases, and that
 *  a refused copy reads as @c unknown_k */
static void test_foreign_expected_keys_round_trip() {

    foreign_key_map_t store;

    {
        auto [writer, writer_status] = store.transaction();
        if (!expect_equal(writer_status, success_k)) return;
        expect_equal(writer.upsert(mapping<foreign_key_t, int> {foreign_key_t {"alpha"}, 1}), success_k);
        expect_equal(writer.upsert(mapping<foreign_key_t, int> {foreign_key_t {"beta"}, 2}), success_k);
        expect_equal(writer.stage(), success_k);
        expect_equal(writer.commit(), success_k);
    }
    expect_equal(store.size(), 2);
    expect_equal(store.contains(foreign_key_t {"beta"}), true);
    expect_equal(store.erase(foreign_key_t {"alpha"}), success_k);
    expect_equal(store.contains(foreign_key_t {"alpha"}), false);

    auto copied = copy_safely(foreign_key_t {"gamma"});
    if (!expect_equal(copied.status(), success_k)) return;
    expect_equal(copied->text, std::string_view {"gamma"});
    expect_equal(copy_safely(foreign_key_t {}).status(), unknown_k);
}

/** Tests that a group spanning a snapshot store and a monotonic one commits both together */
static void test_group_spans_both_stores() {
    using snapshot_t = snapshot_avl_map_t;
    using monotonic_t =
        monotonic_avl_map<trivial_key_t, int, std::less<trivial_key_t>, std::allocator<mapping<trivial_key_t, int>>>;
    using snapshot_member_t = typename snapshot_t::value_type;
    using monotonic_member_t = typename monotonic_t::value_type;

    snapshot_t snapshots;
    monotonic_t monotonics;

    auto [group, status] = make_transaction_group(snapshots, monotonics);
    if (!expect_equal(status, success_k)) return;
    expect_equal(group.template participant<0>().upsert(trivial_id_to_member<snapshot_member_t>(1, 100)), success_k);
    expect_equal(group.template participant<1>().upsert(trivial_id_to_member<monotonic_member_t>(1, 100)), success_k);

    expect_equal(group.stage(), success_k);
    expect_equal(snapshots.size(), 0);
    expect_equal(monotonics.size(), 0);

    expect_equal(group.commit(), success_k);
    expect_equal(snapshots.size(), 1);
    expect_equal(monotonics.size(), 1);
    expect_equal(mapped_or_absent(snapshots, 1), 100);
    expect_equal(mapped_or_absent(monotonics, 1), 100);
}

#pragma endregion Point Access Tests

#pragma region Cursor Tests

/** Collects every key @p cursor still has, stepping it to exhaustion. */
template <typename cursor_type_>
static std::vector<trivial_id_t> drain_cursor(cursor_type_ cursor) {
    std::vector<trivial_id_t> seen;
    for (; !cursor.exhausted(); cursor.advance())
        cursor.peek([&](auto const &member) noexcept { seen.push_back(member.key.unique_id); },
                    []() noexcept { expect_true(false, "a settled cursor always stands on a key"); });
    return seen;
}

/** Tests that the cursor yields every visible key once, over tombstones and version tails alike */
template <typename store_type_>
static void test_cursor_yields_each_key_once() {
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != 10; ++identifier) commit_write(store, identifier, 0);

    // An open reader pins the mark, so nothing below it is reclaimed and several versions of one key
    // stay visible at the published stamp at once - which is what the cursor must collapse to one key.
    auto [pin, pin_status] = store.transaction();
    expect_equal(pin_status, success_k);
    for (int round = 1; round != 4; ++round)
        for (trivial_id_t identifier : {trivial_id_t {0}, trivial_id_t {3}, trivial_id_t {7}})
            commit_write(store, identifier, round);
    commit_erase(store, 5);
    commit_erase(store, 8);

    expect_equal(store.versions_count(trivial_key_t {3}), 4);
    expect_equal(store.versions_count(trivial_key_t {5}), 2);

    std::vector<trivial_id_t> const expected {0, 1, 2, 3, 4, 6, 7, 9};
    expect_true(drain_cursor(store.visible_keys()) == expected);

    // The push-style walk and the resumable one must never disagree.
    std::vector<trivial_id_t> pushed;
    expect_equal(store.range(trivial_key_t {0}, trivial_key_t {10},
                             [&](auto const &member) noexcept { pushed.push_back(member.key.unique_id); }),
                 success_k);
    expect_true(pushed == expected);

    std::vector<trivial_id_t> const from_four {4, 6, 7, 9};
    expect_true(drain_cursor(store.visible_keys_from(trivial_key_t {4})) == from_four);
    // Key 5 is a tombstone that still holds entries, so the cursor must step over its whole run.
    std::vector<trivial_id_t> const from_five {6, 7, 9};
    expect_true(drain_cursor(store.visible_keys_from(trivial_key_t {5})) == from_five);

    auto standing = store.visible_keys_from(trivial_key_t {6});
    auto [copied, copied_status] = standing.peek_copy();
    if (!expect_equal(copied_status, success_k)) return;
    expect_equal(copied.key.unique_id, 6);
    expect_equal(standing.snapshot(), store.published_stamp());

    // A cursor past the last key is exhausted rather than standing on nothing.
    auto beyond = store.visible_keys_from(trivial_key_t {10});
    expect_true(beyond.exhausted());
    expect_true(!store.visible_keys().exhausted());
}

/** Tests that a transaction's own range is sorted where staged and committed keys interleave */
template <typename store_type_>
static void test_transaction_range_is_sorted() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != 10; identifier += 2) commit_write(store, identifier, 10);

    auto [writer, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    for (trivial_id_t identifier : {trivial_id_t {1}, trivial_id_t {3}, trivial_id_t {9}})
        expect_equal(writer.upsert(trivial_id_to_member<member_t>(identifier, 20)), success_k);
    expect_equal(writer.upsert(trivial_id_to_member<member_t>(2, 22)), success_k);
    expect_equal(writer.erase(trivial_key_t {6}), success_k);

    std::vector<trivial_id_t> seen;
    std::vector<int> values;
    expect_equal(writer.range(trivial_key_t {0}, trivial_key_t {10},
                              [&](auto const &member) noexcept {
                                  seen.push_back(member.key.unique_id);
                                  values.push_back(member.mapped);
                              }),
                 success_k);

    std::vector<trivial_id_t> const expected {0, 1, 2, 3, 4, 8, 9};
    expect_true(seen == expected);
    // The staged overwrite of key 2 speaks for it, and the staged tombstone hides key 6 entirely.
    std::vector<int> const expected_values {10, 20, 22, 20, 10, 10, 20};
    expect_true(values == expected_values);

    // A walk stopped after two members has met the two smallest, not the two it wrote.
    std::vector<trivial_id_t> page;
    expect_equal(writer.range(trivial_key_t {0}, trivial_key_t {10},
                              [&](auto const &member) noexcept {
                                  page.push_back(member.key.unique_id);
                                  return page.size() == 2 ? walk_control_t::halt_k : walk_control_t::resume_k;
                              }),
                 success_k);
    std::vector<trivial_id_t> const expected_page {0, 1};
    expect_true(page == expected_page);

    // Both bounds fall on staged keys, the lower one included and the upper one not.
    std::vector<trivial_id_t> bounded;
    expect_equal(writer.range(trivial_key_t {2}, trivial_key_t {9},
                              [&](auto const &member) noexcept { bounded.push_back(member.key.unique_id); }),
                 success_k);
    std::vector<trivial_id_t> const expected_bounded {2, 3, 4, 8};
    expect_true(bounded == expected_bounded);

    // A window that opens on a staged key and closes inside the committed ones stays sorted too.
    std::vector<trivial_id_t> window;
    expect_equal(writer.range(trivial_key_t {1}, trivial_key_t {5},
                              [&](auto const &member) noexcept { window.push_back(member.key.unique_id); }),
                 success_k);
    std::vector<trivial_id_t> const expected_window {1, 2, 3, 4};
    expect_true(window == expected_window);
}

#pragma endregion Cursor Tests

#pragma region Publication Tests

/** Tests that a many-key publication is observed all-or-nothing, never as a prefix */
template <typename store_type_>
static void test_publication_is_all_or_nothing() {
    using member_t = typename store_type_::value_type;
    constexpr trivial_id_t keys_k = 8;
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) commit_write(store, identifier, 0);

    auto [earlier, earlier_status] = store.transaction();
    if (!expect_equal(earlier_status, success_k)) return;
    generation_t const before = store.published_stamp();

    auto [group, group_status] = store.publication();
    if (!expect_equal(group_status, success_k)) return;
    expect_equal(group.reserve(keys_k), success_k);
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier)
        expect_equal(group.upsert(trivial_id_to_member<member_t>(identifier, 1)), success_k);
    expect_equal(group.staged_count(), keys_k);

    // Filed and unstamped, so neither the store nor any reader can see any of it.
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier)
        expect_equal(mapped_or_absent(store, identifier), 0);
    expect_equal(store.published_stamp(), before);

    expect_equal(group.publish(), success_k);
    expect_equal(group.staged_count(), 0);

    // One stamp for the whole group, so a snapshot names all of it or none of it.
    expect_equal(store.published_stamp(), before + 1);
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) {
        expect_equal(mapped_or_absent(store, identifier), 1);
        expect_equal(mapped_or_absent(earlier, identifier), 0);
    }

    auto [later, later_status] = store.transaction();
    if (!expect_equal(later_status, success_k)) return;
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier)
        expect_equal(mapped_or_absent(later, identifier), 1);
}

/** Tests that a publication erases through tombstones and undoes itself when discarded */
template <typename store_type_>
static void test_publication_erases_and_discards() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != 4; ++identifier) commit_write(store, identifier, 10);

    auto [reader, reader_status] = store.transaction();
    if (!expect_equal(reader_status, success_k)) return;

    {
        auto [group, group_status] = store.publication();
        if (!expect_equal(group_status, success_k)) return;
        expect_equal(group.erase(trivial_key_t {1}), success_k);
        expect_equal(group.erase(trivial_key_t {2}), success_k);
        expect_equal(group.publish(), success_k);
    }
    expect_equal(store.size(), 2);
    expect_equal(mapped_or_absent(store, 1), status_t::key_not_found_k);
    // The erasure is a tombstone, so the snapshot that opened before it still reads the key.
    expect_equal(mapped_or_absent(reader, 1), 10);
    expect_equal(mapped_or_absent(reader, 2), 10);

    {
        auto [abandoned, abandoned_status] = store.publication();
        if (!expect_equal(abandoned_status, success_k)) return;
        expect_equal(abandoned.upsert(trivial_id_to_member<member_t>(0, 99)), success_k);
        expect_equal(abandoned.upsert(trivial_id_to_member<member_t>(3, 99)), success_k);
        expect_equal(store.versions_count(trivial_key_t {0}), 2);
    }
    expect_equal(mapped_or_absent(store, 0), 10);
    expect_equal(store.versions_count(trivial_key_t {0}), 1);
    expect_equal(store.size(), 2);

    // A publication stamped under a shared stamp and then dropped unpruned counts itself out once,
    // so a staged transaction's claim on another key still stands after it.
    auto [holder, holder_status] = store.transaction();
    if (!expect_equal(holder_status, success_k)) return;
    expect_equal(holder.upsert(trivial_id_to_member<member_t>(3, 55)), success_k);
    expect_equal(holder.stage(), success_k);
    {
        auto [split, split_status] = store.publication();
        if (!expect_equal(split_status, success_k)) return;
        expect_equal(split.upsert(trivial_id_to_member<member_t>(0, 77)), success_k);
        typename store_type_::order_t::commit_in_flight_t in_flight;
        store.order().begin_commit(in_flight);
        split.publish_under(in_flight.stamp());
        store.order().end_commit(in_flight);
    }
    expect_equal(store.upsert(trivial_id_to_member<member_t>(3, 66)), status_t::write_conflict_k);
    expect_equal(holder.rollback(), success_k);
}

/** Tests that clearing is refused while a transaction still holds a snapshot */
template <typename store_type_>
static void test_clear_refuses_open_readers() {
    store_type_ store;
    commit_write(store, 1, 100);

    {
        auto [reader, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        expect_equal(store.clear(), status_t::operation_not_permitted_k);
        expect_equal(mapped_or_absent(reader, 1), 100);
    }

    // A publication holds no snapshot, yet clearing beside it would wipe what it staged
    {
        auto [publication, publication_status] = store.publication();
        if (!expect_equal(publication_status, success_k)) return;
        expect_equal(publication.upsert(trivial_id_to_member<typename store_type_::value_type>(2, 200)), success_k);
        expect_equal(store.clear(), status_t::operation_not_permitted_k);
        expect_equal(publication.publish(), success_k);
    }
    expect_equal(mapped_or_absent(store, 2), 200);

    expect_equal(store.open_snapshots(), 0);
    expect_equal(store.clear(), success_k);
    expect_true(store.empty());
    expect_equal(store.versions_count(), 0);
}

#pragma endregion Publication Tests

#pragma region Range Operation Tests

/** Every key @p readable shows in [ @p lower, @p upper ), in order. */
template <typename readable_type_>
static std::vector<trivial_id_t> keys_in_range(readable_type_ const &readable, trivial_id_t lower, trivial_id_t upper) {
    std::vector<trivial_id_t> seen;
    expect_equal(readable.range(trivial_key_t {lower}, trivial_key_t {upper},
                                [&](auto const &member) noexcept { seen.push_back(member.key.unique_id); }),
                 success_k);
    return seen;
}

/** Tests that a single-key lookup answers through the range surface as well */
template <typename store_type_>
static void test_equal_range_collapses_to_find() {
    store_type_ store;
    commit_write(store, 1, 100);
    commit_write(store, 2, 200);
    commit_erase(store, 2);

    std::vector<int> found;
    expect_equal(
        store.equal_range(trivial_key_t {1}, [&](auto const &member) noexcept { found.push_back(member.mapped); }),
        success_k);
    if (!expect_equal(found.size(), 1)) return;
    expect_equal(found[0], 100);

    found.clear();
    expect_equal(
        store.equal_range(trivial_key_t {2}, [&](auto const &member) noexcept { found.push_back(member.mapped); }),
        success_k);
    expect_true(found.empty());

    auto [reader, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    expect_equal(reader.upsert(trivial_id_to_member<typename store_type_::value_type>(2, 222)), success_k);
    found.clear();
    expect_equal(
        reader.equal_range(trivial_key_t {2}, [&](auto const &member) noexcept { found.push_back(member.mapped); }),
        success_k);
    if (!expect_equal(found.size(), 1)) return;
    expect_equal(found[0], 222);
}

/** Tests that a range erase is all-or-nothing to a reader that opened before it */
template <typename store_type_>
static void test_erase_range_is_all_or_nothing() {
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != 10; ++identifier) commit_write(store, identifier, 0);

    auto [reader, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;

    generation_t const before = store.published_stamp();
    std::vector<trivial_id_t> retired;
    expect_equal(store.erase_range(trivial_key_t {2}, trivial_key_t {8},
                                   [&](auto const &member) noexcept { retired.push_back(member.key.unique_id); }),
                 success_k);

    // One stamp for the whole window is what makes it indivisible: a reader either names that stamp or
    // does not, so there is no observable moment where half the keys are gone.
    expect_equal(store.published_stamp(), before + 1);
    expect_equal(retired.size(), 6);
    expect_equal(store.size(), 4);

    std::vector<trivial_id_t> const remaining = keys_in_range(store, 0, 10);
    if (!expect_equal(remaining.size(), 4)) return;
    expect_equal(remaining[0], 0);
    expect_equal(remaining[3], 9);

    // The older snapshot keeps every key it opened on, all ten of them, not a prefix.
    std::vector<trivial_id_t> const observed = keys_in_range(reader, 0, 10);
    if (!expect_equal(observed.size(), 10)) return;
    for (trivial_id_t identifier = 0; identifier != 10; ++identifier) expect_equal(observed[identifier], identifier);

    expect_equal(store.erase_range(trivial_key_t {0}, trivial_key_t {0}), success_k);
    expect_equal(store.size(), 4);
}

/** Every key @p store shows, in order, which the open-ended erases are checked against. */
template <typename store_type_>
static std::vector<trivial_id_t> every_key(store_type_ const &store) {
    return keys_in_range(store, 0, 1000);
}

/** Publishes the keys 10, 20, 30 and 40, so a bound can also fall between two of them. */
template <typename store_type_>
static void fill_decades(store_type_ &store) {
    using member_t = typename store_type_::value_type;
    for (trivial_id_t identifier = 10; identifier <= 40; identifier += 10)
        expect_equal(store.upsert(trivial_id_to_member<member_t>(identifier, static_cast<int>(identifier))), success_k);
}

/** Tests that an erase with no upper bound takes its lower bound with it */
template <typename store_type_>
static void test_erase_from_includes_its_bound() {
    store_type_ empty;
    expect_equal(empty.erase_from(trivial_key_t {7}), success_k);
    expect_equal(empty.size(), 0);

    // A bound falling between two keys takes everything after the gap.
    store_type_ between;
    fill_decades(between);
    std::vector<trivial_id_t> retired;
    expect_equal(between.erase_from(trivial_key_t {25},
                                    [&](auto const &member) noexcept { retired.push_back(member.key.unique_id); }),
                 success_k);
    if (!expect_equal(retired.size(), 2)) return;
    expect_equal(retired[0], 30);
    expect_equal(retired[1], 40);
    std::vector<trivial_id_t> const kept = every_key(between);
    if (!expect_equal(kept.size(), 2)) return;
    expect_equal(kept[0], 10);
    expect_equal(kept[1], 20);

    // The bound itself goes, which is the end `erase_range` includes.
    store_type_ on_key;
    fill_decades(on_key);
    expect_equal(on_key.erase_from(trivial_key_t {30}), success_k);
    std::vector<trivial_id_t> const survivors = every_key(on_key);
    if (!expect_equal(survivors.size(), 2)) return;
    expect_equal(survivors[0], 10);
    expect_equal(survivors[1], 20);

    // Below every key the store empties, above every key nothing moves.
    store_type_ below;
    fill_decades(below);
    expect_equal(below.erase_from(trivial_key_t {5}), success_k);
    expect_equal(below.size(), 0);

    store_type_ above;
    fill_decades(above);
    expect_equal(above.erase_from(trivial_key_t {45}), success_k);
    expect_equal(above.size(), 4);
    expect_equal(every_key(above).size(), 4);
}

/** Tests that an erase with no lower bound stops short of its upper bound */
template <typename store_type_>
static void test_erase_up_to_excludes_its_bound() {
    store_type_ empty;
    expect_equal(empty.erase_up_to(trivial_key_t {7}), success_k);
    expect_equal(empty.size(), 0);

    store_type_ between;
    fill_decades(between);
    std::vector<trivial_id_t> retired;
    expect_equal(between.erase_up_to(trivial_key_t {25},
                                     [&](auto const &member) noexcept { retired.push_back(member.key.unique_id); }),
                 success_k);
    if (!expect_equal(retired.size(), 2)) return;
    expect_equal(retired[0], 10);
    expect_equal(retired[1], 20);
    std::vector<trivial_id_t> const kept = every_key(between);
    if (!expect_equal(kept.size(), 2)) return;
    expect_equal(kept[0], 30);
    expect_equal(kept[1], 40);

    // The bound itself stays, which is the end `erase_range` excludes.
    store_type_ on_key;
    fill_decades(on_key);
    expect_equal(on_key.erase_up_to(trivial_key_t {30}), success_k);
    std::vector<trivial_id_t> const survivors = every_key(on_key);
    if (!expect_equal(survivors.size(), 2)) return;
    expect_equal(survivors[0], 30);
    expect_equal(survivors[1], 40);

    store_type_ below;
    fill_decades(below);
    expect_equal(below.erase_up_to(trivial_key_t {5}), success_k);
    expect_equal(below.size(), 4);

    store_type_ above;
    fill_decades(above);
    expect_equal(above.erase_up_to(trivial_key_t {45}), success_k);
    expect_equal(above.size(), 0);
}

/** Tests that the reporting @c insert_if_missing fires the same callback on the same outcome */
template <typename store_type_>
static void test_insert_if_missing_reports_outcome() {
    using member_t = typename store_type_::value_type;
    store_type_ store;

    expected<int> inserted_mapped;
    std::size_t existing_calls = 0;
    expect_equal(store.insert_if_missing(
                     trivial_id_to_member<member_t>(1, 100),
                     [&](auto const &member) noexcept { inserted_mapped = member.mapped; },
                     [&](auto const &) noexcept { ++existing_calls; }),
                 success_k);
    if (!expect_true(inserted_mapped.has_value(), "the callback that separates the two cases never fired")) return;
    expect_equal(*inserted_mapped, 100);
    expect_equal(existing_calls, 0);

    // The second call declines, which is still a success, so only the callback separates the cases.
    expected<int> existing_mapped;
    std::size_t inserted_calls = 0;
    expect_equal(store.insert_if_missing(
                     trivial_id_to_member<member_t>(1, 999), [&](auto const &) noexcept { ++inserted_calls; },
                     [&](auto const &member) noexcept { existing_mapped = member.mapped; }),
                 success_k);
    if (!expect_true(existing_mapped.has_value(), "the callback that separates the two cases never fired")) return;
    expect_equal(*existing_mapped, 100);
    expect_equal(inserted_calls, 0);
    expect_equal(mapped_or_absent(store, 1), 100);
}

/** Tests that a range update publishes new versions rather than rewriting what readers hold */
template <typename store_type_>
static void test_update_range_leaves_readers_alone() {
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != 6; ++identifier) commit_write(store, identifier, 10);

    auto [reader, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;

    generation_t const before = store.published_stamp();
    expect_equal(store.update_range(trivial_key_t {1}, trivial_key_t {4},
                                    [](auto const &, int &mapped) noexcept { mapped += 1; }),
                 success_k);
    expect_equal(store.published_stamp(), before + 1);

    expect_equal(mapped_or_absent(store, 0), 10);
    expect_equal(mapped_or_absent(store, 1), 11);
    expect_equal(mapped_or_absent(store, 3), 11);
    expect_equal(mapped_or_absent(store, 4), 10);
    expect_equal(store.size(), 6);

    for (trivial_id_t identifier = 0; identifier != 6; ++identifier)
        expect_equal(mapped_or_absent(reader, identifier), 10);
}

/** Tests that a bounded vacuum reclaims only the runs inside its window */
template <typename store_type_>
static void test_bounded_vacuum_sweeps_whole_runs() {
    constexpr trivial_id_t keys_k = 6;
    constexpr trivial_id_t midpoint_k = keys_k / 2;
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) {
        auto [reader, status] = store.transaction();
        expect_equal(status, success_k);
        commit_write(store, identifier, 1);
        commit_write(store, identifier, 2);
    }

    // Each key was written twice under a reader pinning the first, so both versions carry.
    expect_equal(store.open_snapshots(), 0);
    expect_equal(store.versions_count(), keys_k * 2);

    expect_equal(vacuumed(store, trivial_key_t {0}, trivial_key_t {midpoint_k}), midpoint_k);
    for (trivial_id_t identifier = 0; identifier != midpoint_k; ++identifier)
        expect_equal(store.versions_count(trivial_key_t {identifier}), 1);
    expect_equal(store.size(), keys_k);

    expect_equal(vacuumed(store, trivial_key_t {midpoint_k}, trivial_key_t {keys_k}), keys_k - midpoint_k);
    expect_equal(store.versions_count(), keys_k);
    expect_equal(store.size(), keys_k);
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier)
        expect_equal(mapped_or_absent(store, identifier), 2);
}

/** Tests that reservoir sampling draws only readable keys, once each per pass */
template <typename store_type_>
static void test_sample_reservoir_draws_visible_keys() {
    using member_t = typename store_type_::value_type;
    constexpr trivial_id_t keys_k = 20;
    constexpr trivial_id_t erased_stride_k = 2;
    constexpr trivial_id_t window_k = 4;

    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) commit_write(store, identifier, 0);
    for (trivial_id_t identifier = 0; identifier != keys_k; identifier += erased_stride_k)
        commit_erase(store, identifier);

    split_mix_generator_t generator {case_stream_key()};
    std::vector<member_t> reservoir(4);
    std::size_t seen = 0;
    expect_equal(store.sample_reservoir(trivial_key_t {0}, trivial_key_t {keys_k}, generator, seen, reservoir.size(),
                                        reservoir.begin()),
                 success_k);

    expect_equal(seen, keys_k - keys_k / erased_stride_k);
    for (std::size_t slot = 0; slot != reservoir.size(); ++slot) {
        expect_true(reservoir[slot].key.unique_id % erased_stride_k != 0u);
        expect_equal(store.contains(reservoir[slot].key), true);
    }

    seen = 0;
    expect_equal(store.sample_reservoir(trivial_key_t {0}, trivial_key_t {window_k}, generator, seen, reservoir.size(),
                                        reservoir.begin()),
                 success_k);
    expect_equal(seen, window_k - window_k / erased_stride_k);
}

/** Tests that the bulk modifiers commit as one group and refuse the strict clash */
template <typename store_type_>
static void test_bulk_modifiers_commit_together() {
    using member_t = typename store_type_::value_type;

    store_type_ store;

    std::vector<member_t> batch;
    for (trivial_id_t identifier = 0; identifier != 5; ++identifier)
        batch.push_back(trivial_id_to_member<member_t>(identifier, 1));

    generation_t const before = store.published_stamp();
    expect_equal(store.insert(batch.begin(), batch.end()), success_k);
    expect_equal(store.published_stamp(), before + 1);
    expect_equal(store.size(), 5);

    // The strict variant probes what is published, so a batch overlapping a stored key is refused whole.
    std::vector<member_t> clashing;
    clashing.push_back(trivial_id_to_member<member_t>(9, 1));
    clashing.push_back(trivial_id_to_member<member_t>(3, 1));
    expect_equal(store.insert(clashing.begin(), clashing.end()), status_t::key_already_exists_k);
    expect_equal(store.size(), 5);
    expect_equal(store.contains(trivial_key_t {9}), false);

    expect_equal(store.insert_if_missing(clashing.begin(), clashing.end()), success_k);
    expect_equal(store.size(), 6);
    expect_equal(mapped_or_absent(store, 3), 1);

    std::vector<member_t> revised;
    for (trivial_id_t identifier = 0; identifier != 5; ++identifier)
        revised.push_back(trivial_id_to_member<member_t>(identifier, 2));
    expect_equal(store.update(revised.begin(), revised.end()), success_k);
    for (trivial_id_t identifier = 0; identifier != 5; ++identifier)
        expect_equal(mapped_or_absent(store, identifier), 2);

    std::vector<member_t> absent;
    absent.push_back(trivial_id_to_member<member_t>(77, 3));
    expect_equal(store.update(absent.begin(), absent.end()), status_t::key_not_found_k);
    expect_equal(store.contains(trivial_key_t {77}), false);

    std::vector<member_t> mixed;
    mixed.push_back(trivial_id_to_member<member_t>(0, 5));
    mixed.push_back(trivial_id_to_member<member_t>(42, 5));
    expect_equal(store.upsert(mixed.begin(), mixed.end()), success_k);
    expect_equal(mapped_or_absent(store, 0), 5);
    expect_equal(mapped_or_absent(store, 42), 5);

    expect_equal(store.insert(batch.end(), batch.end()), success_k);
}

#pragma endregion Range Operation Tests

#pragma region Order Statistic Tests

/** Tests that the ordinal and the rank agree with the ordered walk, tombstones discounted */
template <typename store_type_>
static void test_order_statistics_match_the_walk() {
    constexpr trivial_id_t keys_k = 12;
    constexpr trivial_id_t erased_stride_k = 3;
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) commit_write(store, identifier, 0);
    for (trivial_id_t identifier = 0; identifier != keys_k; identifier += erased_stride_k)
        commit_erase(store, identifier);

    std::vector<trivial_id_t> const expected_order = keys_in_range(store, 0, keys_k);
    if (!expect_equal(expected_order.size(), keys_k - keys_k / erased_stride_k)) return;
    expect_equal(store.ranked_size(), store.size());

    for (std::size_t ordinal = 0; ordinal != expected_order.size(); ++ordinal) {
        expect_equal(selected_or_absent(store, ordinal), expected_order[ordinal]);
        expect_equal(ranked_or_absent(store, expected_order[ordinal]), ordinal);
    }

    expect_equal(selected_or_absent(store, expected_order.size()), status_t::key_not_found_k);
    expect_equal(ranked_or_absent(store, 0), status_t::key_not_found_k);
}

/** Tests that the ordinal descends on the stored counts rather than walking the keys */
static void test_order_statistics_cost_a_logarithm() {
    using member_t = typename snapshot_ranked_map_t::value_type;
    std::size_t const size = 4096;

    snapshot_ranked_map_t store;
    std::vector<member_t> batch;
    for (trivial_id_t identifier = 0; identifier != size; ++identifier)
        batch.push_back(trivial_id_to_member<member_t>(identifier, 0));
    expect_equal(store.upsert(batch.begin(), batch.end()), success_k);
    expect_equal(store.size(), size);
    expect_equal(store.ranked_size(), size);

    counting_call_tally_t::reset();
    auto const [drawn, drawn_status] = selected_or_absent(store, size / 2);
    expect_equal(drawn_status, success_k);
    expect_equal(drawn, size / 2);
    // A select reads only the stored subtree counts, so it never consults the comparator at all.
    expect_equal(counting_call_tally_t::comparisons_count(), 0);

    counting_call_tally_t::reset();
    auto const [ranked, ranked_status] = ranked_or_absent(store, size - 1);
    expect_equal(ranked_status, success_k);
    expect_equal(ranked, size - 1);
    // Both halves of a rank on the last key: the probe deciding it is readable, and the descent summing
    // the counts to its left. Only the balance policy or the shape of that probe moves this.
    expect_equal(counting_call_tally_t::comparisons_count(), 91);
}

/** Tests that a transaction's ordinal counts its own staged writes into the committed order */
template <typename store_type_>
static void test_transaction_order_statistics_merge() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != 10; identifier += 2) commit_write(store, identifier, 0);

    auto [writer, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    expect_equal(writer.upsert(trivial_id_to_member<member_t>(5, 1)), success_k);
    expect_equal(writer.erase(trivial_key_t {4}), success_k);

    std::vector<trivial_id_t> const expected_order = keys_in_range(writer, 0, 10);
    if (!expect_equal(expected_order.size(), 5)) return;

    for (std::size_t ordinal = 0; ordinal != expected_order.size(); ++ordinal) {
        expect_equal(selected_or_absent(writer, ordinal), expected_order[ordinal]);
        expect_equal(ranked_or_absent(writer, expected_order[ordinal]), ordinal);
    }

    expect_equal(selected_or_absent(writer, expected_order.size()), status_t::key_not_found_k);
    expect_equal(ranked_or_absent(writer, 4), status_t::key_not_found_k);
}

/** Tests that the augmented counts follow every publication path, not only the point writes */
static void test_ranked_size_tracks_every_write() {
    using member_t = typename snapshot_wb_map_t::value_type;
    snapshot_wb_map_t store;

    std::vector<member_t> batch;
    for (trivial_id_t identifier = 0; identifier != 16; ++identifier)
        batch.push_back(trivial_id_to_member<member_t>(identifier, 0));
    expect_equal(store.insert(batch.begin(), batch.end()), success_k);
    expect_equal(store.ranked_size(), store.size());

    expect_equal(store.erase_range(trivial_key_t {4}, trivial_key_t {12}), success_k);
    expect_equal(store.ranked_size(), store.size());
    expect_equal(store.ranked_size(), 8);

    expect_equal(store.update_range(trivial_key_t {0}, trivial_key_t {16},
                                    [](auto const &, int &mapped) noexcept { mapped = 7; }),
                 success_k);
    expect_equal(store.ranked_size(), store.size());

    commit_write(store, 100, 1);
    commit_erase(store, 100);
    expect_equal(store.ranked_size(), store.size());

    [[maybe_unused]] std::size_t const swept = vacuumed(store);
    expect_equal(store.ranked_size(), store.size());

    auto [abandoned, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    expect_equal(abandoned.upsert(trivial_id_to_member<member_t>(200, 1)), success_k);
    expect_equal(abandoned.stage(), success_k);
    expect_equal(store.ranked_size(), store.size());
    expect_equal(abandoned.rollback(), success_k);
    expect_equal(store.ranked_size(), store.size());
}

#pragma endregion Order Statistic Tests

#pragma region Enumeration Tests

/** Identifiers an unordered enumeration reports, sorted so an ordered core cannot flatter it. */
template <typename readable_type_>
static std::vector<trivial_id_t> keys_enumerated(readable_type_ const &readable) {
    std::vector<trivial_id_t> seen;
    expect_equal(readable.for_each([&](auto const &member) noexcept { seen.push_back(member.key.unique_id); }),
                 success_k);
    std::sort(seen.begin(), seen.end());
    return seen;
}

/** Tests that the unordered walk reports every visible element once, and nothing else at all */
template <typename store_type_>
static void check_for_each_visits_every_element_once() {

    store_type_ store;
    expect_true(keys_enumerated(store).empty());

    for (trivial_id_t identifier = 0; identifier != 12; ++identifier) commit_write(store, identifier, 0);
    for (trivial_id_t identifier = 0; identifier != 12; identifier += 3) commit_erase(store, identifier);

    std::vector<trivial_id_t> const seen = keys_enumerated(store);
    if (!expect_equal(seen.size(), store.size())) return;
    if (!expect_equal(seen.size(), 8)) return;
    for (std::size_t slot = 0; slot != seen.size(); ++slot) {
        expect_equal(store.contains(trivial_key_t {seen[slot]}), true);
        // A key reported twice would sort next to itself, and a tombstone would sort in among the rest.
        if (slot) expect_true(seen[slot] != seen[slot - 1]);
        expect_true(seen[slot] % 3 != 0u);
    }
}

/** Tests that a transaction enumerates its own staged writes and nobody else's */
template <typename store_type_>
static void check_for_each_merges_staged_writes() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != 4; ++identifier) commit_write(store, identifier, 0);

    auto [writer, writer_status] = store.transaction();
    if (!expect_equal(writer_status, success_k)) return;
    expect_equal(writer.upsert(trivial_id_to_member<member_t>(9, 1)), success_k);
    expect_equal(writer.erase(trivial_key_t {1}), success_k);

    // A second transaction stages a key without publishing it, which neither side may enumerate.
    auto [other, other_status] = store.transaction();
    if (!expect_equal(other_status, success_k)) return;
    expect_equal(other.upsert(trivial_id_to_member<member_t>(7, 1)), success_k);
    expect_equal(other.stage(), success_k);

    std::vector<trivial_id_t> const merged = keys_enumerated(writer);
    std::vector<trivial_id_t> const expected_merged {0, 2, 3, 9};
    expect_true(merged == expected_merged);

    std::vector<trivial_id_t> const published = keys_enumerated(store);
    std::vector<trivial_id_t> const expected_published {0, 1, 2, 3};
    expect_true(published == expected_published);

    expect_equal(other.rollback(), success_k);
}

/** Tests that an enumeration answers at the reader's snapshot rather than at the newest commit */
template <typename store_type_>
static void check_for_each_follows_the_snapshot() {
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != 4; ++identifier) commit_write(store, identifier, 0);

    auto [reader, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;

    commit_write(store, 4, 1);
    commit_erase(store, 0);

    std::vector<trivial_id_t> const observed = keys_enumerated(reader);
    std::vector<trivial_id_t> const expected_observed {0, 1, 2, 3};
    expect_true(observed == expected_observed);

    std::vector<trivial_id_t> const published = keys_enumerated(store);
    std::vector<trivial_id_t> const expected_published {1, 2, 3, 4};
    expect_true(published == expected_published);
}

/** Tests that an ordinal answers with one element rather than with every element after it */
template <typename store_type_>
static void check_select_answers_exactly_once() {
    trivial_id_t const size = 8;
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != size; ++identifier) commit_write(store, identifier, 0);

    for (trivial_id_t ordinal = 0; ordinal != size; ++ordinal) {
        std::size_t found_count = 0;
        std::size_t missing_count = 0;
        trivial_id_t drawn = size;
        expect_equal(store.select(
                         ordinal,
                         [&](auto const &member) noexcept {
                             drawn = member.key.unique_id;
                             ++found_count;
                         },
                         [&]() noexcept { ++missing_count; }),
                     success_k);
        expect_equal(found_count, 1u);
        expect_equal(missing_count, 0u);
        expect_equal(drawn, ordinal);
    }

    std::size_t overshot_found = 0;
    std::size_t overshot_missing = 0;
    expect_equal(store.select(
                     size, [&](auto const &) noexcept { ++overshot_found; }, [&]() noexcept { ++overshot_missing; }),
                 success_k);
    expect_equal(overshot_found, 0u);
    expect_equal(overshot_missing, 1u);
}

/** Tests that a transaction's ordinal fires once as well, over its merged order */
template <typename store_type_>
static void check_transaction_select_answers_exactly_once() {
    trivial_id_t const size = 8;
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != size; ++identifier) commit_write(store, identifier, 0);

    auto [reader, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;

    for (trivial_id_t ordinal = 0; ordinal != size; ++ordinal) {
        std::size_t found_count = 0;
        std::size_t missing_count = 0;
        trivial_id_t drawn = size;
        expect_equal(reader.select(
                         ordinal,
                         [&](auto const &member) noexcept {
                             drawn = member.key.unique_id;
                             ++found_count;
                         },
                         [&]() noexcept { ++missing_count; }),
                     success_k);
        expect_equal(found_count, 1u);
        expect_equal(missing_count, 0u);
        expect_equal(drawn, ordinal);
    }
}

static void test_enumeration_visits_every_element_once() {
    check_for_each_visits_every_element_once<snapshot_avl_map_t>();
    check_for_each_visits_every_element_once<snapshot_wb_map_t>();
    check_for_each_visits_every_element_once<snapshot_hash_map_t>();
    check_for_each_visits_every_element_once<monotonic_avl_map_t>();
    check_for_each_visits_every_element_once<monotonic_hash_map_t>();
    check_for_each_visits_every_element_once<reference_avl_map_t>();
}

static void test_enumeration_merges_staged_writes() {
    check_for_each_merges_staged_writes<snapshot_avl_map_t>();
    check_for_each_merges_staged_writes<snapshot_hash_map_t>();
    check_for_each_merges_staged_writes<monotonic_avl_map_t>();
    check_for_each_merges_staged_writes<monotonic_hash_map_t>();
    check_for_each_merges_staged_writes<reference_avl_map_t>();
}

static void test_enumeration_follows_the_snapshot() {
    check_for_each_follows_the_snapshot<snapshot_avl_map_t>();
    check_for_each_follows_the_snapshot<snapshot_wb_map_t>();
    check_for_each_follows_the_snapshot<snapshot_hash_map_t>();
}

static void test_order_statistics_select_answers_exactly_once() {
    check_select_answers_exactly_once<snapshot_wb_map_t>();
    check_select_answers_exactly_once<snapshot_ranked_map_t>();
    check_select_answers_exactly_once<monotonic_wb_map_t>();
    check_transaction_select_answers_exactly_once<snapshot_wb_map_t>();
    check_transaction_select_answers_exactly_once<monotonic_wb_map_t>();
}

#pragma endregion Enumeration Tests

#pragma region Surface Convergence Tests

/** The oracle, the lower isolation level, and this one, over a key that only moves. */
using snapshot_heavy_map_t =
    snapshot_avl_map<heavy_key_t, int, std::less<void>, std::allocator<mapping<heavy_key_t, int>>>;
using monotonic_heavy_map_t =
    monotonic_avl_map<heavy_key_t, int, std::less<void>, std::allocator<mapping<heavy_key_t, int>>>;
using reference_heavy_map_t = reference_map<heavy_key_t, int, std::less<void>>;

/** Whether a mutator that can fail reports through a status rather than through @c void. */
template <typename store_type_>
constexpr bool update_range_reports_a_status =
    std::is_same_v<status_t, decltype(std::declval<store_type_ &>().update_range(
                                 std::declval<typename store_type_::identifier_t const &>(),
                                 std::declval<typename store_type_::identifier_t const &>(), std::declval<no_op_t>()))>;

/** Whether a sweep answers with a count, or the reason it could not run, never zero for both. */
template <typename store_type_>
constexpr bool vacuum_reports_through_expected =
    std::is_same_v<expected<std::size_t>, decltype(std::declval<store_type_ &>().vacuum())>;

/** Whether an ordered walk may be asked to visit a window without being handed a callback. */
template <typename store_type_>
constexpr bool range_defaults_its_callback =
    requires(store_type_ const &store, typename store_type_::identifier_t const &key) { store.range(key, key); };

/** Whether an insert that declines to overwrite may report only the branch a caller cares about. */
template <typename store_type_>
constexpr bool insert_if_missing_takes_one_callback =
    requires(store_type_ &store, typename store_type_::value_type &&element, no_op_t callback) {
        store.insert_if_missing(std::move(element), callback);
    };

/** Whether a store refuses a key that is not already there, in the single and the batch form. */
template <typename store_type_>
constexpr bool refuses_an_absent_key =
    requires(store_type_ &store, typename store_type_::value_type &&element, typename store_type_::value_type *cursor) {
        store.update(std::move(element));
        store.update(cursor, cursor);
    };

/** Whether a store and its transactions both answer for a first key, without being asked an
 *  ordinal. Spelled from the level pairs the parity fold drives, so both levels share one. */
template <typename store_type_>
constexpr bool answers_a_smallest =
    smallest_pair_t::at_store<store_type_> && smallest_pair_t::at_transaction<store_type_>;

/** Whether a store and its transactions both answer ordinals, from those same pairs. */
template <typename store_type_>
constexpr bool answers_ordinals = select_pair_t::at_store<store_type_> && select_pair_t::at_transaction<store_type_> &&
                                  rank_pair_t::at_store<store_type_> && rank_pair_t::at_transaction<store_type_>;

static_assert(answers_a_smallest<snapshot_avl_map_t>, "an ordered store opens a merged walk with a first key");
static_assert(answers_a_smallest<snapshot_wb_map_t>, "an ordered store opens a merged walk with a first key");
static_assert(answers_a_smallest<monotonic_avl_map_t>, "an ordered store opens a merged walk with a first key");
static_assert(!answers_a_smallest<snapshot_hash_map_t>, "an unordered core has no first key to name");
static_assert(!answers_ordinals<snapshot_avl_map_t>,
              "the AVL core keeps no subtree counts, which is why the seed must not ask for an ordinal");

static_assert(update_range_reports_a_status<snapshot_avl_map_t>, "a mutator that can fail needs a channel");
static_assert(update_range_reports_a_status<monotonic_avl_map_t>, "a mutator that can fail needs a channel");
static_assert(update_range_reports_a_status<reference_avl_map_t>, "a mutator that can fail needs a channel");

static_assert(vacuum_reports_through_expected<snapshot_avl_map_t>, "zero must not mean 'could not run'");
static_assert(vacuum_reports_through_expected<monotonic_avl_map_t>, "zero must not mean 'could not run'");
static_assert(vacuum_reports_through_expected<reference_avl_map_t>, "zero must not mean 'could not run'");

static_assert(range_defaults_its_callback<snapshot_avl_map_t>, "the trailing callback is optional everywhere");
static_assert(range_defaults_its_callback<monotonic_avl_map_t>, "the trailing callback is optional everywhere");
static_assert(range_defaults_its_callback<reference_avl_map_t>, "the trailing callback is optional everywhere");

static_assert(insert_if_missing_takes_one_callback<snapshot_avl_map_t>, "one call shape across the engines");
static_assert(insert_if_missing_takes_one_callback<monotonic_avl_map_t>, "one call shape across the engines");
static_assert(insert_if_missing_takes_one_callback<reference_avl_map_t>, "one call shape across the engines");

static_assert(refuses_an_absent_key<snapshot_avl_map_t>, "all four insert strategies, on every engine");
static_assert(refuses_an_absent_key<monotonic_avl_map_t>, "all four insert strategies, on every engine");
static_assert(refuses_an_absent_key<reference_avl_map_t>, "all four insert strategies, on every engine");

static_assert(answers_ordinals<snapshot_wb_map_t>, "an engine that can rank must rank at both levels");
static_assert(answers_ordinals<monotonic_wb_map_t>, "an engine that can rank must rank at both levels");
static_assert(answers_ordinals<reference_avl_map_t>, "the oracle ranks by walking, which is always possible");

static_assert(sample_one_surface_t::offered<snapshot_avl_map_t>, "every ordered engine draws one key");
static_assert(sample_one_surface_t::offered<monotonic_avl_map_t>, "every ordered engine draws one key");
static_assert(sample_one_surface_t::offered<reference_avl_map_t>, "every ordered engine draws one key");

static_assert(transaction_equal_range_surface_t::offered<reference_avl_map_t>,
              "the oracle answers a point range inside a transaction, like its siblings");

/** Whether a store's self-alias is reachable, which is what makes it public vocabulary. */
template <typename store_type_>
constexpr bool names_itself = std::is_same_v<typename store_type_::store_t, store_type_>;

static_assert(names_itself<snapshot_avl_map_t>, "an engine names itself, as every wrapper does");
static_assert(names_itself<monotonic_avl_map_t>, "an engine names itself, as every wrapper does");
static_assert(names_itself<reference_avl_map_t>, "an engine names itself, as every wrapper does");
static_assert(names_itself<locked_store<snapshot_avl_map_t>>, "a wrapper names itself, as every engine does");
static_assert(names_itself<partitioned_store<snapshot_avl_map_t>>, "a wrapper names itself, as every engine does");

/**
 *  @brief Whether a watch borrows the identifier it is given and copies a fetched version through
 *      @c copy_safely, both of which must compile for a key that only moves.
 *
 *  Naming the addresses is the whole check: these bodies are only instantiated when something names
 *  them, so a move-only key would otherwise never reach them.
 */
template <typename store_type_>
[[nodiscard]] constexpr bool watch_borrows_and_copies_safely() noexcept {
    using transaction_t = typename store_type_::transaction_t;
    using identifier_t = typename store_type_::identifier_t;
    using versioned_entry_t = typename store_type_::versioned_entry_t;

    // Naming both overloads is the whole check - each declaration fails to compile unless the member
    // exists with that exact signature. Comparing the pointers adds nothing, and under a sanitizer's
    // instrumentation a pointer-to-member compared against null stops being a constant expression.
    [[maybe_unused]] constexpr status_t (transaction_t::*by_identifier)(identifier_t const &) = &transaction_t::watch;
    [[maybe_unused]] constexpr status_t (transaction_t::*by_version)(versioned_entry_t const &) = &transaction_t::watch;
    return true;
}

static_assert(watch_borrows_and_copies_safely<snapshot_heavy_map_t>(), "a watch spans both call shapes");
static_assert(watch_borrows_and_copies_safely<monotonic_heavy_map_t>(), "a watch spans both call shapes");
static_assert(watch_borrows_and_copies_safely<reference_heavy_map_t>(), "a watch spans both call shapes");

/** An insert that declines to overwrite says which branch it took, given only one callback. */
template <typename store_type_>
static void test_insert_if_missing_reports_the_fresh_insert() {
    using member_t = typename store_type_::value_type;
    store_type_ store;

    std::size_t inserted = 0;
    expect_equal(
        store.insert_if_missing(trivial_id_to_member<member_t>(1, 10), [&](auto const &) noexcept { ++inserted; }),
        success_k);
    expect_equal(inserted, 1);

    expect_equal(
        store.insert_if_missing(trivial_id_to_member<member_t>(1, 20), [&](auto const &) noexcept { ++inserted; }),
        success_k);
    expect_equal(inserted, 1);
    expect_equal(mapped_or_absent(store, 1), 10);
}

/** A strict write refuses an absent key, singly and in a batch, changing nothing when it does. */
template <typename store_type_>
static void test_update_refuses_an_absent_key() {
    using member_t = typename store_type_::value_type;
    store_type_ store;

    expect_true(store.update(trivial_id_to_member<member_t>(1, 10)) == status_t::key_not_found_k);
    expect_equal(mapped_or_absent(store, 1), status_t::key_not_found_k);

    expect_equal(store.upsert(trivial_id_to_member<member_t>(1, 10)), success_k);
    expect_equal(store.update(trivial_id_to_member<member_t>(1, 20)), success_k);
    expect_equal(mapped_or_absent(store, 1), 20);

    member_t present_and_absent[2] = {trivial_id_to_member<member_t>(1, 30), trivial_id_to_member<member_t>(2, 40)};
    expect_true(store.update(std::make_move_iterator(present_and_absent),
                             std::make_move_iterator(present_and_absent + 2)) == status_t::key_not_found_k);
    expect_equal(mapped_or_absent(store, 1), 20);
    expect_equal(mapped_or_absent(store, 2), status_t::key_not_found_k);

    member_t both_present[1] = {trivial_id_to_member<member_t>(1, 50)};
    expect_equal(store.update(std::make_move_iterator(both_present), std::make_move_iterator(both_present + 1)),
                 success_k);
    expect_equal(mapped_or_absent(store, 1), 50);
}

/** Every engine's ordinals must agree with the walk the oracle answers them by. */
template <typename store_type_>
static void test_ordinals_agree_with_the_oracle() {
    constexpr trivial_id_t keys_k = 16;
    store_type_ store;
    reference_avl_map_t oracle;

    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) {
        commit_write(store, identifier, int(identifier));
        commit_write(oracle, identifier, int(identifier));
    }
    for (trivial_id_t identifier = 0; identifier < keys_k; identifier += 3) {
        commit_erase(store, identifier);
        commit_erase(oracle, identifier);
    }
    expect_equal(store.size(), oracle.size());

    // An answer carries its own absence, so an engine that reports nothing cannot pass by holding a seed.
    for (std::size_t ordinal = 0; ordinal != oracle.size() + 2; ++ordinal) {
        auto const [expected_key, expected_key_status] = selected_or_absent(oracle, ordinal);
        auto const [observed_key, observed_key_status] = selected_or_absent(store, ordinal);
        expect_equal(observed_key_status, expected_key_status, "an ordinal one of them answered and the other did not");
        if (succeeded(expected_key_status)) expect_equal(observed_key, expected_key);
    }

    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) {
        auto const [expected_rank, expected_rank_status] = ranked_or_absent(oracle, identifier);
        auto const [observed_rank, observed_rank_status] = ranked_or_absent(store, identifier);
        expect_equal(observed_rank_status, expected_rank_status, "a key one of them ranked and the other did not");
        if (succeeded(expected_rank_status)) expect_equal(observed_rank, expected_rank);
    }
}

/** The oracle's transaction ranks over the merge of what it staged and what is committed. */
static void test_oracle_transaction_ordinals_include_staged_writes() {
    using member_t = typename reference_avl_map_t::value_type;
    reference_avl_map_t oracle;
    for (trivial_id_t identifier = 0; identifier != 8; identifier += 2) commit_write(oracle, identifier, 0);

    auto [staging, status] = oracle.transaction();
    if (!expect_equal(status, success_k)) return;
    expect_equal(staging.upsert(trivial_id_to_member<member_t>(3, 1)), success_k);
    expect_equal(staging.erase(trivial_key_t {4}), success_k);

    // Committed 0, 2, 6 with 4 tombstoned, plus a staged 3, so the walk reads 0, 2, 3, 6.
    trivial_id_t const expected_order[4] = {0, 2, 3, 6};
    for (std::size_t ordinal = 0; ordinal != 4; ++ordinal)
        expect_equal(selected_or_absent(staging, ordinal), expected_order[ordinal]);

    expect_equal(ranked_or_absent(staging, 3), std::size_t {2});
    expect_equal(ranked_or_absent(staging, 4), status_t::key_not_found_k);

    std::size_t staged_visits = 0;
    expect_equal(staging.equal_range(trivial_key_t {3}, [&](auto const &) noexcept { ++staged_visits; }), success_k);
    expect_equal(staged_visits, 1);

    std::size_t tombstoned_visits = 0;
    expect_equal(staging.equal_range(trivial_key_t {4}, [&](auto const &) noexcept { ++tombstoned_visits; }),
                 success_k);
    expect_equal(tombstoned_visits, 0);
}

/** A single draw lands inside its window and never names a key the newest commit hides. */
template <typename store_type_>
static void test_sample_one_draws_from_the_visible_window() {
    constexpr trivial_id_t keys_k = 16;
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier)
        commit_write(store, identifier, int(identifier));
    for (trivial_id_t identifier = 0; identifier < keys_k; identifier += 2) commit_erase(store, identifier);

    split_mix_generator_t generator {case_stream_key()};
    std::size_t drawn = 0;
    bool saw_lowest = false;
    bool saw_highest = false;
    for (int attempt = 0; attempt != 256; ++attempt)
        expect_equal(store.sample_one(trivial_key_t {4}, trivial_key_t {12}, generator,
                                      [&](auto const &member) noexcept {
                                          ++drawn;
                                          expect_true(member.key.unique_id >= 4);
                                          expect_true(member.key.unique_id < 12);
                                          expect_true(member.key.unique_id % 2 == 1);
                                          saw_lowest |= member.key.unique_id == 5;
                                          saw_highest |= member.key.unique_id == 11;
                                      }),
                     success_k);
    expect_equal(drawn, 256);
    expect_true(saw_lowest && saw_highest);

    std::size_t out_of_range = 0;
    expect_equal(store.sample_one(trivial_key_t {100}, trivial_key_t {200}, generator,
                                  [&](auto const &) noexcept { ++out_of_range; }),
                 success_k);
    expect_equal(out_of_range, 0);
}

/**
 *  @brief The smallest key is the one a full walk reports first, and nothing when none is readable.
 *
 *  Driven over a store whose entries are all tombstoned as well, since a key whose newest published
 *  version is an erase is present in the core and readable by nobody.
 */
template <typename store_type_>
static void test_smallest_opens_the_walk() {
    using member_t = typename store_type_::value_type;
    store_type_ store;

    expect_equal(
        store.smallest([](member_t const &) noexcept { expect_true(false, "an empty store has no first key"); },
                       [&]() noexcept {}),
        success_k);

    for (trivial_id_t identifier : {40, 10, 30, 20})
        expect_equal(store.upsert(trivial_id_to_member<member_t>(identifier, static_cast<int>(identifier))), success_k);

    trivial_id_t walked_first = 0;
    expect_equal(store.range(trivial_key_t {0}, trivial_key_t {1000},
                             [&](member_t const &member) noexcept {
                                 if (!walked_first) walked_first = mapping_key_or_itself(member).unique_id;
                             }),
                 success_k);

    trivial_id_t answered = 0;
    std::size_t missing_count = 0;
    expect_equal(
        store.smallest([&](member_t const &member) noexcept { answered = mapping_key_or_itself(member).unique_id; },
                       [&]() noexcept { ++missing_count; }),
        success_k);
    expect_equal(missing_count, 0);
    expect_equal(answered, walked_first);
    expect_equal(answered, 10);

    // Erasing the incumbent has to move the answer on, not merely hide it.
    expect_equal(store.erase(trivial_id_to_key<member_t>(10)), success_k);
    expect_equal(
        store.smallest([&](member_t const &member) noexcept { answered = mapping_key_or_itself(member).unique_id; },
                       no_op_t {}),
        success_k);
    expect_equal(answered, 20);

    for (trivial_id_t identifier : {20, 30, 40})
        expect_equal(store.erase(trivial_id_to_key<member_t>(identifier)), success_k);
    missing_count = 0;
    expect_equal(
        store.smallest([](member_t const &) noexcept { expect_true(false, "a fully tombstoned store reads nothing"); },
                       [&]() noexcept { ++missing_count; }),
        success_k);
    expect_equal(missing_count, 1);
}

/** A transaction opens on its own snapshot and staged writes, not on the newest commit. */
template <typename store_type_>
static void test_smallest_answers_at_the_readers_snapshot() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    for (trivial_id_t identifier : {30, 40})
        expect_equal(store.upsert(trivial_id_to_member<member_t>(identifier, static_cast<int>(identifier))), success_k);

    auto [reader, reader_status] = store.transaction();
    if (!expect_equal(reader_status, success_k)) return;

    trivial_id_t answered = 0;
    expect_equal(
        reader.smallest([&](member_t const &member) noexcept { answered = mapping_key_or_itself(member).unique_id; },
                        no_op_t {}),
        success_k);
    expect_equal(answered, 30);

    // Only a reader holding a stamp is shielded from a commit landing under it; a monotonic reader
    // holds none and is meant to see the newest published state, which is the level it advertises.
    expect_equal(store.upsert(trivial_id_to_member<member_t>(10, 10)), success_k);
    expect_equal(
        reader.smallest([&](member_t const &member) noexcept { answered = mapping_key_or_itself(member).unique_id; },
                        no_op_t {}),
        success_k);
    if constexpr (at_least(store_type_::isolation_k, isolation_t::snapshot_k)) { expect_equal(answered, 30); }
    else { expect_equal(answered, 10); }

    // Its own staged write does move it, at either level, so the key is put below everything committed
    // rather than between - which would only answer the same on a reader that is shielded.
    expect_equal(reader.upsert(trivial_id_to_member<member_t>(5, 5)), success_k);
    expect_equal(
        reader.smallest([&](member_t const &member) noexcept { answered = mapping_key_or_itself(member).unique_id; },
                        no_op_t {}),
        success_k);
    expect_equal(answered, 5);

    // A fresh reader opens on the committed key whether or not the earlier one was shielded from it.
    auto [later, later_status] = store.transaction();
    if (!expect_equal(later_status, success_k)) return;
    expect_equal(
        later.smallest([&](member_t const &member) noexcept { answered = mapping_key_or_itself(member).unique_id; },
                       no_op_t {}),
        success_k);
    expect_equal(answered, 10);
}

#pragma endregion Surface Convergence Tests

#pragma region Sharded Isolation Tests

/** The smallest identifier the sharded store routes to @p partition_index. */
template <typename store_type_>
static trivial_id_t identifier_in_partition(std::size_t partition_index) {
    using hash_t = typename store_type_::hash_t;
    using identifier_t = typename store_type_::identifier_t;
    hash_t const hasher {};
    for (trivial_id_t identifier = 0; identifier != 4096; ++identifier)
        if (hasher(identifier_t {trivial_key_t {identifier}}) % store_type_::partitions_k == partition_index)
            return identifier;
    expect_true(false, "sixteen partitions out of four thousand keys is not a hash function");
    return 0;
}

/** One identifier per partition, so a transaction over them reaches every one of them. */
template <typename store_type_>
static std::vector<trivial_id_t> one_identifier_per_partition() {
    std::vector<trivial_id_t> identifiers;
    identifiers.reserve(store_type_::partitions_k);
    for (std::size_t partition_index = 0; partition_index != store_type_::partitions_k; ++partition_index)
        identifiers.push_back(identifier_in_partition<store_type_>(partition_index));
    return identifiers;
}

/** Publishes @p value under every one of @p identifiers through a single committed transaction */
template <typename store_type_>
static void commit_write_many(store_type_ &store, std::vector<trivial_id_t> const &identifiers, int value) {
    using member_t = typename store_type_::value_type;
    auto [writer, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    for (trivial_id_t identifier : identifiers)
        expect_equal(writer.upsert(trivial_id_to_member<member_t>(identifier, value)), success_k);
    expect_equal(writer.stage(), success_k);
    expect_equal(writer.commit(), success_k);
}

/** Tests that a reader answers every partition at the one snapshot it opened on */
template <typename store_type_>
static void test_sharded_reader_holds_one_snapshot() {
    store_type_ store;
    auto const identifiers = one_identifier_per_partition<store_type_>();
    commit_write_many(store, identifiers, 100);

    auto [reader, reader_status] = store.transaction();
    if (!expect_equal(reader_status, success_k)) return;

    // Two rounds land while the reader is open, each spanning every partition. Neither may show.
    commit_write_many(store, identifiers, 200);
    commit_write_many(store, identifiers, 300);

    for (trivial_id_t identifier : identifiers) expect_equal(mapped_or_absent(reader, identifier), 100);

    // The reader's own writes are its own, in whichever partition they land.
    using member_t = typename store_type_::value_type;
    expect_equal(reader.upsert(trivial_id_to_member<member_t>(identifiers.front(), 111)), success_k);
    expect_equal(mapped_or_absent(reader, identifiers.front()), 111);

    // A reader opening after both rounds sees the newer of them, whole.
    auto [fresh, fresh_status] = store.transaction();
    if (!expect_equal(fresh_status, success_k)) return;
    for (trivial_id_t identifier : identifiers) expect_equal(mapped_or_absent(fresh, identifier), 300);
}

/**
 *  @brief Tests that a transaction reused after its own commit reads that commit in every partition
 *
 *  The snapshot a commit creates is taken on the way into the next operation rather than on the way
 *  out of the commit, so this is what proves the deferral is invisible.
 */
template <typename store_type_>
static void test_sharded_transaction_reads_its_own_commit() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    auto const identifiers = one_identifier_per_partition<store_type_>();
    commit_write_many(store, identifiers, 100);

    auto [writer, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    for (int round = 2; round != 5; ++round) {
        for (trivial_id_t identifier : identifiers)
            expect_equal(writer.upsert(trivial_id_to_member<member_t>(identifier, round * 100)), success_k);
        expect_equal(writer.stage(), success_k);
        expect_equal(writer.commit(), success_k);

        // The same transaction, still open, answers every partition at the stamp it just published.
        for (trivial_id_t identifier : identifiers) expect_equal(mapped_or_absent(writer, identifier), round * 100);
    }

    // A reset moves the transaction forward, never back to a snapshot below its own commits.
    expect_equal(writer.reset(), success_k);
    for (trivial_id_t identifier : identifiers) expect_equal(mapped_or_absent(writer, identifier), 400);
    for (trivial_id_t identifier : identifiers) expect_equal(mapped_or_absent(store, identifier), 400);
}

/** Tests that a range walked inside one transaction admits no key committed after it opened */
template <typename store_type_>
static void test_sharded_range_admits_no_phantoms() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    auto const identifiers = one_identifier_per_partition<store_type_>();
    commit_write_many(store, identifiers, 100);

    auto [reader, reader_status] = store.transaction();
    if (!expect_equal(reader_status, success_k)) return;

    // The predicate is evaluated through the transaction, over a span wide enough that every
    // partition answers part of it.
    auto count_present = [&]() noexcept {
        std::size_t seen = 0;
        for (trivial_id_t candidate = 0; candidate != 64; ++candidate) {
            auto const [present, present_status] = reader.contains(trivial_key_t {candidate});
            if (!expect_equal(present_status, success_k)) return seen;
            if (present) ++seen;
        }
        return seen;
    };
    std::size_t const before = count_present();
    expect_equal(before, identifiers.size());

    // A whole second generation of keys arrives across every partition, and none of it may appear.
    std::vector<trivial_id_t> intruders;
    for (trivial_id_t candidate = 0; candidate != 64; ++candidate)
        if (std::find(identifiers.begin(), identifiers.end(), candidate) == identifiers.end())
            intruders.push_back(candidate);
    commit_write_many(store, intruders, 900);

    expect_equal(count_present(), before);

    // The transaction's own insert is not a phantom - it is the transaction's own writing.
    expect_equal(reader.upsert(trivial_id_to_member<member_t>(intruders.front(), 7)), success_k);
    expect_equal(count_present(), before + 1);
}

/**
 *  @brief Tests that one reader pins the version tail of every partition, not only the ones it read
 *
 *  Reclamation prunes to the oldest snapshot anybody holds, and a partition answering that question
 *  from its own readers would answer "nobody" for every partition this reader has yet to touch -
 *  and free the very version it is entitled to when it gets there.
 */
template <typename store_type_>
static void test_sharded_mark_pins_every_partition() {
    store_type_ store;
    auto const identifiers = one_identifier_per_partition<store_type_>();
    commit_write_many(store, identifiers, 100);

    {
        auto [reader, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;

        // Enough rounds that a version tail left unpinned would be collapsed several times over,
        // each round committed through a partition lock this reader is not holding.
        for (int round = 1; round != 8; ++round) commit_write_many(store, identifiers, 100 + round);

        // Every partition still answers with the version the reader opened on.
        for (trivial_id_t identifier : identifiers) expect_equal(mapped_or_absent(reader, identifier), 100);
    }

    // Once the reader has left, nothing is pinned and the next commit collapses the tails again.
    commit_write_many(store, identifiers, 500);
    for (trivial_id_t identifier : identifiers) expect_equal(mapped_or_absent(store, identifier), 500);
}

#pragma endregion Sharded Isolation Tests

#pragma region Write Skew

/**
 *  @brief Whether two transactions can each read a shared invariant and break it between them.
 *
 *  The classic write skew: two keys hold a total nobody may drive to zero, two transactions each
 *  read both keys, and each clears the one the other did not. Their write sets are disjoint, so
 *  first-committer-wins never fires - it only ever compares what was @b written. Only a level that
 *  validates what was @b read can refuse the second one.
 *
 *  @return Whether the second transaction committed, which is the anomaly occurring.
 */
template <typename store_type_>
[[nodiscard]] static bool write_skew_commits() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    commit_write(store, 1, 1);
    commit_write(store, 2, 1);

    auto [first, first_status] = store.transaction();
    if (!expect_equal(first_status, success_k)) return false;
    auto [second, second_status] = store.transaction();
    if (!expect_equal(second_status, success_k)) return false;

    // Each reads both keys and concludes the other one covers the invariant.
    std::size_t first_total = 0, second_total = 0;
    for (trivial_id_t key = 1; key != 3; ++key) {
        expect_equal(first.find(
                         trivial_id_to_key<member_t>(key),
                         [&](member_t const &held) noexcept { first_total += static_cast<std::size_t>(held.mapped); },
                         no_op_t {}),
                     success_k);
        expect_equal(second.find(
                         trivial_id_to_key<member_t>(key),
                         [&](member_t const &held) noexcept { second_total += static_cast<std::size_t>(held.mapped); },
                         no_op_t {}),
                     success_k);
    }
    expect_equal(first_total, 2u);
    expect_equal(second_total, 2u);

    expect_equal(first.upsert(trivial_id_to_member<member_t>(1, 0)), success_k);
    expect_equal(second.upsert(trivial_id_to_member<member_t>(2, 0)), success_k);

    expect_equal(first.stage(), success_k);
    expect_equal(first.commit(), success_k);

    if (failed(second.stage())) return false;
    return succeeded(second.commit());
}

/** Snapshot isolation admits write skew, and the serializable level refuses it. */
static void test_write_skew_separates_the_levels() {
    expect_true(write_skew_commits<snapshot_avl_map_t>(),
                "snapshot isolation compares only written keys, so it must admit write skew");
    expect_true(!write_skew_commits<serializable_avl_map_t>(),
                "validating the read set is what refuses a transaction whose read was overwritten");
}

#pragma endregion Write Skew

/**
 *  @brief A key appearing inside a watched window refuses the transaction that walked it.
 *
 *  A phantom is not a change to any key the reader saw - it is a key that was not there to be seen,
 *  so no per-key watch can catch it. Recording the window is what makes it visible to a validator.
 */
static void test_phantom_insert_refuses_the_walker() {
    using store_t = serializable_avl_map_t;
    using member_t = typename store_t::value_type;
    store_t store;
    commit_write(store, 10, 1);
    commit_write(store, 30, 1);

    auto [walker, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    std::size_t seen = 0;
    expect_equal(walker.range(trivial_id_to_key<member_t>(0), trivial_id_to_key<member_t>(100),
                              [&](member_t const &) noexcept { ++seen; }),
                 success_k);
    expect_equal(seen, 2u);

    commit_write(store, 20, 1); // lands inside the window the walker recorded

    expect_equal(walker.stage(), status_t::phantom_conflict_k);
}

/** An erase inside a watched window refuses too, since it publishes a tombstone in the window. */
static void test_phantom_erase_refuses_the_walker() {
    using store_t = serializable_avl_map_t;
    using member_t = typename store_t::value_type;
    store_t store;
    commit_write(store, 10, 1);
    commit_write(store, 30, 1);

    auto [walker, walker_status] = store.transaction();
    if (!expect_equal(walker_status, success_k)) return;
    expect_equal(walker.range(trivial_id_to_key<member_t>(0), trivial_id_to_key<member_t>(100), no_op_t {}), success_k);

    auto [eraser, eraser_status] = store.transaction();
    if (!expect_equal(eraser_status, success_k)) return;
    expect_equal(eraser.erase(trivial_id_to_key<member_t>(10)), success_k);
    expect_equal(eraser.stage(), success_k);
    expect_equal(eraser.commit(), success_k);

    expect_equal(walker.stage(), status_t::phantom_conflict_k);
}

/**
 *  @brief A scan by repeated bounds is refused by a key that appears in the window it crossed.
 *
 *  Navigating by @c lower_bound is the natural way to walk an ordered store, so each bound has to
 *  record the span it crossed, otherwise a key landing behind the scan leaves the commit unrefused.
 */
static void test_phantom_refuses_a_bounded_scan() {
    using store_t = serializable_avl_map_t;
    using member_t = typename store_t::value_type;
    store_t store;
    commit_write(store, 10, 1);
    commit_write(store, 30, 1);

    auto [reader, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;

    // Step the window [10, 40) the way a caller would, by bounds rather than by a range call.
    std::size_t counted = 0;
    trivial_id_t at = 10;
    while (true) {
        expected<trivial_id_t> next {status_t::key_not_found_k};
        expect_equal(
            reader.lower_bound(
                trivial_id_to_key<member_t>(at),
                [&](member_t const &member) noexcept { next = mapping_key_or_itself<member_t>(member).unique_id; },
                no_op_t {}),
            success_k);
        if (!next || *next >= 40) break;
        ++counted;
        at = *next + 1;
    }
    expect_equal(counted, 2u);

    commit_write(store, 20, 1); // inside a window the scan crossed but never named before

    expect_equal(reader.stage(), status_t::phantom_conflict_k);
}

/**
 *  @brief An ordinal read is refused by a key below it and left alone by one above it.
 *
 *  @c select and @c rank depend on how many keys precede their answer, so their window ends where
 *  the answer does. Recording them as whole-keyspace reads would be safe and would make every
 *  ordinal read conflict with every commit anywhere, which is the difference this pins.
 */
static void test_ordinal_window_ignores_a_commit_above_it() {
    using store_t = serializable_avl_map_t;

    // A commit above the ordinal's answer leaves it alone.
    {
        store_t store;
        for (trivial_id_t identifier : {10, 20, 30}) commit_write(store, identifier, 1);
        auto [reader, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        expect_equal(reader.select(0, no_op_t {}, no_op_t {}), success_k);
        commit_write(store, 99, 1); // ordered after the key `select(0)` landed on
        expect_equal(reader.stage(), success_k);
        expect_equal(reader.commit(), success_k);
    }

    // A commit below it moves the answer, so it must refuse.
    {
        store_t store;
        for (trivial_id_t identifier : {10, 20, 30}) commit_write(store, identifier, 1);
        auto [reader, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        expect_equal(reader.select(1, no_op_t {}, no_op_t {}), success_k);
        commit_write(store, 5, 1); // ordered before the key `select(1)` landed on
        expect_equal(reader.stage(), status_t::phantom_conflict_k);
    }
}

/** Each way a transaction can lose names itself, so a retry loop knows whether to bother. */
static void test_each_refusal_names_its_cause() {
    using store_t = serializable_avl_map_t;
    using member_t = typename store_t::value_type;

    // A key this transaction wrote was published over.
    {
        store_t store;
        commit_write(store, 1, 1);
        auto [writer, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        expect_equal(writer.upsert(trivial_id_to_member<member_t>(1, 7)), success_k);
        commit_write(store, 1, 2);
        expect_equal(writer.stage(), status_t::write_conflict_k);
    }

    // A key this transaction read was published over.
    {
        store_t store;
        commit_write(store, 1, 1);
        auto [reader, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        expect_equal(reader.find(trivial_id_to_key<member_t>(1), no_op_t {}, no_op_t {}), success_k);
        expect_equal(reader.upsert(trivial_id_to_member<member_t>(2, 7)), success_k);
        commit_write(store, 1, 2);
        expect_equal(reader.stage(), status_t::read_conflict_k);
    }

    // A window this transaction read gained a member.
    {
        store_t store;
        commit_write(store, 10, 1);
        auto [walker, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        expect_equal(walker.range(trivial_id_to_key<member_t>(0), trivial_id_to_key<member_t>(100), no_op_t {}),
                     success_k);
        commit_write(store, 50, 1);
        expect_equal(walker.stage(), status_t::phantom_conflict_k);
    }
}

/** A read of the whole keyspace names no key, so any commit at all refuses it. */
static void test_unbounded_read_refuses_any_commit() {
    using store_t = serializable_avl_map_t;
    store_t store;
    commit_write(store, 1, 1);

    auto [walker, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    expect_equal(walker.for_each(no_op_t {}), success_k);

    commit_write(store, 999, 1); // anywhere at all, since the read covered everything

    expect_equal(walker.stage(), status_t::phantom_conflict_k);
}

/**
 *  @brief A read of one store's whole keyspace is refused by a commit to that store only.
 *
 *  Two stores sharing an order share its stamps, not their keys, so a commit to the sibling moves
 *  nothing the walker read, however many times the walker commits and reads again.
 */
static void test_unbounded_read_ignores_a_commit_to_a_sibling_store() {
    using store_t = grouped_serializable_map_t;
    using member_t = typename store_t::value_type;
    commit_order_t order;
    store_t walked {order}, sibling {order};
    commit_write(walked, 1, 1);

    auto [walker, status] = walked.transaction();
    if (!expect_equal(status, success_k)) return;
    for (trivial_id_t round = 0; round != 3; ++round) {
        expect_equal(walker.for_each(no_op_t {}), success_k);
        expect_equal(walker.upsert(trivial_id_to_member<member_t>(2, static_cast<int>(round))), success_k);
        commit_write(sibling, 999, static_cast<int>(round));
        expect_equal(walker.stage(), success_k, "the sibling's commit wrote none of the walked keys");
        expect_equal(walker.commit(), success_k);
    }

    expect_equal(walker.for_each(no_op_t {}), success_k);
    commit_write(walked, 999, 1);
    expect_equal(walker.stage(), status_t::phantom_conflict_k);
}

/**
 *  @brief A read that cannot be recorded reports it where it happened, not only at the commit.
 *
 *  A validated read has to be written down before it can be validated, and writing it down
 *  allocates. Latching the failure and answering success left the caller an answer it had no reason
 *  to distrust and a transaction that could never commit, so the reason now travels out of the read
 *  that lost it. The latch stays as well, because a caller may discard the status and the commit
 *  still has to refuse.
 */
static void test_serializable_a_read_reports_what_it_could_not_record() {
    using store_t = budgeted_serializable_avl_map_t;
    using member_t = typename store_t::value_type;

    allocation_ledger_t ledger;
    {
        store_t store {typename store_t::allocator_t(ledger)};
        expect_equal(store.upsert(trivial_id_to_member<member_t>(1, 1)), success_k);
        expect_equal(store.upsert(trivial_id_to_member<member_t>(2, 1)), success_k);

        auto [reader, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;

        // Everything the transaction needed is already allocated, so the next request is the read set's.
        ledger.refuse_everything();
        std::size_t seen = 0;
        status_t const answered = reader.find(
            trivial_key_t {1}, [&](member_t const &held) noexcept { seen = static_cast<std::size_t>(held.mapped); },
            no_op_t {});
        expect_equal(answered, status_t::out_of_memory_heap_k,
                     "a read that could not be recorded must say so at the read");
        expect_equal(seen, 1u, "and it must still answer, because what it read is not in doubt");

        // A commit lands, so validation has to consult the read set rather than take its fast path.
        ledger.allow(unlimited_budget_k);
        expect_equal(store.upsert(trivial_id_to_member<member_t>(3, 1)), success_k);
        expect_equal(reader.upsert(trivial_id_to_member<member_t>(2, 5)), success_k);
        expect_equal(reader.stage(), status_t::read_conflict_k,
                     "a read it cannot name is a read it cannot prove untouched");
        expect_equal(reader.reset(), success_k);
    }
    ledger.check_balanced();
}

/** One rung down nothing is recorded, so the same refused allocator leaves the read untouched. */
static void test_an_unvalidated_read_records_nothing_to_lose() {
    using store_t = budgeted_snapshot_avl_map_t;
    using member_t = typename store_t::value_type;

    allocation_ledger_t ledger;
    {
        store_t store {typename store_t::allocator_t(ledger)};
        expect_equal(store.upsert(trivial_id_to_member<member_t>(1, 1)), success_k);

        auto [reader, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;

        ledger.refuse_everything();
        std::size_t seen = 0;
        expect_equal(
            reader.find(
                trivial_key_t {1}, [&](member_t const &held) noexcept { seen = static_cast<std::size_t>(held.mapped); },
                no_op_t {}),
            success_k);
        expect_equal(seen, 1u);
        ledger.allow(unlimited_budget_k);
    }
    ledger.check_balanced();
}

/**
 *  @brief A transaction reset after a whole-keyspace read can commit again.
 *
 *  Reading everything records that the read set names no key, which refuses any commit that saw a
 *  newer stamp - correct while that read stands. A reset clears the reads it was refusing for, so
 *  leaving the refusal behind left a transaction that could never commit again however many times
 *  it was reset.
 */
static void test_serializable_reset_clears_a_whole_keyspace_read() {
    using store_t = serializable_avl_map_t;
    using member_t = typename store_t::value_type;

    store_t store;
    expect_equal(store.upsert(trivial_id_to_member<member_t>(1)), success_k);

    auto [reader, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    expect_equal(reader.for_each(no_op_t {}), success_k);

    // Somebody commits, so the whole-keyspace read is now stale and the transaction must refuse.
    expect_equal(store.upsert(trivial_id_to_member<member_t>(2)), success_k);
    expect_equal(reader.stage(), status_t::phantom_conflict_k);

    // Reset drops that read. What follows is a fresh transaction in all but name, and must commit.
    expect_equal(reader.reset(), success_k);
    expect_equal(reader.upsert(trivial_id_to_member<member_t>(3)), success_k);

    // A commit lands on a key this transaction never read, after the reset - so validation has to look
    // past its fast path and consult the read set, which is where an uncleared refusal would be found.
    expect_equal(store.upsert(trivial_id_to_member<member_t>(4)), success_k);
    expect_equal(reader.stage(), success_k);
    expect_true(succeeded(reader.commit()), "a reset transaction must not inherit the refusal it was reset from");
    expect_equal(store.size(), 4u);
}

/**
 *  @brief The transaction's range surface answers from the transaction, not from the store.
 *
 *  A store-level walk inside a transaction would read past its own staging and write around it,
 *  which is the whole reason these exist at the transaction at all. Each is asked to see a staged
 *  write the store has not published, and each erasing walk to stage rather than publish.
 */
template <typename store_type_>
static void test_transaction_range_surface_sees_its_own_writes() {
    using store_t = store_type_;
    using member_t = typename store_t::value_type;

    store_t store;
    for (std::size_t identifier = 0; identifier != 8; ++identifier)
        expect_equal(store.upsert(trivial_id_to_member<member_t>(identifier)), success_k);

    auto [writer, writer_status] = store.transaction();
    if (!expect_equal(writer_status, success_k)) return;

    // A staged member the store has not published must be visible to every read on this transaction.
    expect_equal(writer.upsert(trivial_id_to_member<member_t>(100)), success_k);
    expect_equal(writer.count(trivial_id_to_key<member_t>(100)), std::size_t {1},
                 "a staged key must be counted by the transaction that staged it");
    expect_equal(store.count(trivial_id_to_key<member_t>(100)), std::size_t {0},
                 "and must stay invisible to the store until it commits");

    auto [bounded, bounded_status] = writer.lower_bound_copy(trivial_id_to_key<member_t>(100));
    if (!expect_equal(bounded_status, success_k)) return;
    expect_equal(mapping_key_or_itself<member_t>(bounded), trivial_id_to_key<member_t>(100),
                 "a bound copy must reach the transaction's own staged member");

    // An erasing walk stages tombstones; the store keeps its members until the commit lands.
    std::size_t erased = 0;
    expect_equal(writer.erase_range(trivial_id_to_key<member_t>(2), trivial_id_to_key<member_t>(5),
                                    [&](member_t const &) noexcept { ++erased; }),
                 success_k);
    expect_equal(erased, std::size_t {3}, "the window held three members");
    expect_equal(writer.count(trivial_id_to_key<member_t>(3)), std::size_t {0},
                 "an erased key must be gone from the transaction that erased it");
    expect_equal(store.count(trivial_id_to_key<member_t>(3)), std::size_t {1},
                 "and must remain in the store until the commit lands");

    expect_equal(writer.stage(), success_k);
    expect_equal(writer.commit(), success_k);
    expect_equal(store.count(trivial_id_to_key<member_t>(3)), std::size_t {0},
                 "the commit publishes what the transaction staged");
    expect_equal(store.count(trivial_id_to_key<member_t>(100)), std::size_t {1});
}

#pragma region Pinned Reader Tests

/** Sixteen strictly serializable partitions in one order, which is what the in-memory engine
 *  instantiates. */
using sharded_strict_map_t = partitioned_store<strict_serializable_avl_map_t>;

/** How long a threaded suite below may run before its writer stops early, so the binary fits a CI
 *  budget. */
inline constexpr std::chrono::milliseconds threaded_budget_k {1500};

/** Rounds a threaded suite runs before the budget may cut it short, so a slow build still races. */
inline constexpr std::size_t least_rounds_k = 8;

static_assert(
    requires(locked_store<snapshot_avl_map_t>::transaction_t const &transaction) { transaction.commit_stamp(); },
    "the lock wrapper forwards the stamp its store's transaction reports");

/** Stages and commits @p transaction, answering the first refusal either step met. */
template <typename transaction_type_>
[[nodiscard]] static status_t stage_and_commit(transaction_type_ &transaction) noexcept {
    status_t const staged = transaction.stage();
    return failed(staged) ? staged : transaction.commit();
}

/** Tests that a locked transaction's one-hold commit publishes and refuses as its two steps do. */
static void test_one_hold_commit_matches_stage_then_commit() {
    using store_t = locked_snapshot_map_t;
    using member_t = typename store_t::value_type;
    store_t store;

    auto [joined, joined_status] = store.transaction();
    if (!expect_equal(joined_status, success_k)) return;
    auto [split, split_status] = store.transaction();
    if (!expect_equal(split_status, success_k)) return;
    expect_equal(joined.upsert(trivial_id_to_member<member_t>(1, 10)), success_k);
    expect_equal(joined.stage_and_commit(), success_k);
    expect_equal(mapped_or_absent(store, 1), 10);
    expect_true(joined.commit_stamp() > 0);

    expect_equal(joined.upsert(trivial_id_to_member<member_t>(7, 70)), success_k);
    expect_equal(split.upsert(trivial_id_to_member<member_t>(7, 72)), success_k);
    commit_write(store, 7, 71);
    status_t const refusal = stage_and_commit(split);
    expect_equal(refusal, status_t::write_conflict_k);
    expect_equal(joined.stage_and_commit(), refusal);
    expect_equal(mapped_or_absent(store, 7), 71, "a refused validation publishes nothing");
    expect_equal(store.size(), 2u);

    expect_equal(joined.reset(), success_k);
    expect_equal(joined.upsert(trivial_id_to_member<member_t>(7, 73)), success_k);
    expect_equal(joined.stage_and_commit(), success_k, "the refusal kept neither the hold nor a staged version");
    expect_equal(mapped_or_absent(store, 7), 73);
    expect_equal(store.size(), 2u);
}

/** Tests that a transaction's commit stamp follows the order commits went out in, whichever
 *  transaction opened first. */
template <typename store_type_>
static void test_commit_stamp_follows_commit_order() {
    using member_t = typename store_type_::value_type;
    store_type_ store;

    auto [first, first_status] = store.transaction();
    if (!expect_equal(first_status, success_k)) return;
    auto [second, second_status] = store.transaction();
    if (!expect_equal(second_status, success_k)) return;
    expect_equal(first.commit_stamp(), 0, "no commit has gone out yet");

    expect_equal(second.upsert(trivial_id_to_member<member_t>(2, 20)), success_k);
    expect_equal(stage_and_commit(second), success_k);
    expect_equal(first.upsert(trivial_id_to_member<member_t>(1, 10)), success_k);
    expect_equal(stage_and_commit(first), success_k);
    expect_true(second.commit_stamp() > 0);
    expect_true(first.commit_stamp() > second.commit_stamp(), "the later commit carries the larger stamp");

    // A reader opened after both reads at or above the newer stamp.
    auto const pinned = store.reader();
    expect_true(pinned.snapshot() >= first.commit_stamp());

    // A refused commit leaves the stamp where the last successful one put it.
    generation_t const kept = first.commit_stamp();
    expect_equal(first.upsert(trivial_id_to_member<member_t>(7, 70)), success_k);
    commit_write(store, 7, 71);
    expect_equal(stage_and_commit(first), status_t::write_conflict_k);
    expect_equal(first.commit_stamp(), kept);

    // The same transaction committing again moves past every stamp before it.
    expect_equal(first.reset(), success_k);
    expect_equal(first.upsert(trivial_id_to_member<member_t>(1, 11)), success_k);
    expect_equal(stage_and_commit(first), success_k);
    expect_true(first.commit_stamp() > kept);
}

/** Tests that a store-level window write over every partition goes out under one stamp, which is
 *  the behaviour @c erase_range_policy_k names where the parts share an order. */
template <typename store_type_>
static void test_window_writes_publish_under_one_stamp() {
    static_assert(store_type_::erase_range_policy_k == store_type_::refusal_policy_t::all_or_nothing_k,
                  "this suite is for the sharded stores whose parts share an order");
    store_type_ store;
    auto const identifiers = one_identifier_per_partition<store_type_>();
    trivial_id_t const upper = *std::max_element(identifiers.begin(), identifiers.end()) + 1;
    commit_write_many(store, identifiers, 1);

    generation_t const before_erase = store.reader().snapshot();
    expect_equal(store.erase_range(trivial_key_t {0}, trivial_key_t {upper}), success_k);
    expect_equal(store.reader().snapshot() - before_erase, generation_t {1},
                 "every partition's tombstones publish under the one stamp the window drew");
    for (trivial_id_t identifier : identifiers)
        expect_equal(mapped_or_absent(store, identifier).status(), status_t::key_not_found_k);

    commit_write_many(store, identifiers, 2);
    generation_t const before_update = store.reader().snapshot();
    expect_equal(store.update_range(trivial_key_t {0}, trivial_key_t {upper},
                                    [](trivial_key_t const &, int &mapped) noexcept { mapped += 10; }),
                 success_k);
    expect_equal(store.reader().snapshot() - before_update, generation_t {1}, "and so does a window update");
    for (trivial_id_t identifier : identifiers) expect_equal(mapped_or_absent(store, identifier), 12);
}

/** Tests that a reader answers every read at its stamp through commits, erasures and reclamation */
template <typename store_type_>
static void test_reader_holds_its_stamp() {
    using member_t = typename store_type_::value_type;
    constexpr trivial_id_t keys_k = 32;
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) commit_write(store, identifier, 100);

    {
        auto const pinned = store.reader();
        for (int round = 1; round != 5; ++round)
            for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier)
                commit_write(store, identifier, 100 + round);
        commit_erase(store, 3);
        [[maybe_unused]] std::size_t const swept = vacuumed(store);
        expect_true(store.low_water_mark() <= pinned.snapshot(), "the reader's claim holds the mark at its stamp");

        for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier)
            expect_equal(mapped_or_absent(pinned, identifier), 100, "a pinned read ignores every later commit");

        trivial_id_t expected = 0;
        std::size_t mismatched = 0;
        expect_equal(pinned.range(trivial_key_t {0}, trivial_key_t {keys_k},
                                  [&](member_t const &member) noexcept {
                                      if (member.key.unique_id != expected++ || member.mapped != 100) ++mismatched;
                                  }),
                     success_k);
        expect_equal(expected, keys_k, "a pinned walk hands over every key its stamp reads, the erased one included");
        expect_equal(mismatched, 0u, "in order, at the values the stamp reads");

        std::size_t handed = 0;
        expect_equal(pinned.range(trivial_key_t {0}, trivial_key_t {keys_k},
                                  [&](member_t const &) noexcept {
                                      return ++handed == 5 ? walk_control_t::halt_k : walk_control_t::resume_k;
                                  }),
                     success_k);
        expect_equal(handed, 5u, "a pinned walk stops where its callback says");

        expect_equal(mapped_or_absent(store, 0), 104, "the store itself reads the newest commit");
        expect_equal(mapped_or_absent(store, 3).status(), status_t::key_not_found_k);
        expect_true(store.versions_count() > keys_k, "every version the stamp still names is retained");
    }

    // Nothing is pinned once the reader closes, so a sweep collapses every key to the one it reads.
    [[maybe_unused]] std::size_t const reclaimed = vacuumed(store);
    expect_equal(store.versions_count(), keys_k - 1, "one version per live key, and none for the erased one");
}

/** Tests that a reader walks from a bound to the very last key at its stamp, the largest one a key
 *  can take included, which no exclusive upper bound could reach. */
template <typename store_type_>
static void test_reader_walks_from_a_bound_to_the_end() {
    using member_t = typename store_type_::value_type;
    constexpr trivial_id_t keys_k = 32, lower_k = 20;
    constexpr trivial_id_t largest_k = (std::numeric_limits<trivial_id_t>::max)();
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) commit_write(store, identifier, 100);
    commit_write(store, largest_k, 100);

    auto const pinned = store.reader();
    commit_write(store, keys_k, 100);
    commit_write(store, lower_k + 1, 101);
    commit_erase(store, lower_k + 2);

    std::vector<trivial_id_t> seen;
    std::size_t mismatched = 0;
    expect_equal(pinned.range_from(trivial_key_t {lower_k},
                                   [&](member_t const &member) noexcept {
                                       seen.push_back(member.key.unique_id);
                                       if (member.mapped != 100) ++mismatched;
                                   }),
                 success_k);
    std::vector<trivial_id_t> expected;
    for (trivial_id_t identifier = lower_k; identifier != keys_k; ++identifier) expected.push_back(identifier);
    expected.push_back(largest_k);
    expect_true(seen == expected, "every key from the bound on, in order, at the reader's stamp");
    expect_equal(mismatched, 0u, "at the values the stamp reads");

    std::size_t handed = 0;
    expect_equal(pinned.range_from(trivial_key_t {lower_k},
                                   [&](member_t const &) noexcept {
                                       return ++handed == 5 ? walk_control_t::halt_k : walk_control_t::resume_k;
                                   }),
                 success_k);
    expect_equal(handed, 5u, "a walk with no upper end still stops where its callback says");
}

/** Tests that one reader serves several threads with no lock of their own while writers commit,
 *  erase windows and reclaim. */
template <typename store_type_>
static void test_reader_serves_threads_without_a_lock() {
    std::size_t const rounds = scaled_iterations(60);
    using member_t = typename store_type_::value_type;
    constexpr trivial_id_t keys_k = 64;
    constexpr std::size_t readers_k = 3;
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) commit_write(store, identifier, 1);

    auto const deadline = std::chrono::steady_clock::now() + threaded_budget_k;
    std::atomic<std::size_t> rounds_run {0};
    auto const pinned = store.reader();
    std::atomic<bool> readers_inside {false};
    std::atomic<bool> writing_done {false};
    std::atomic<std::size_t> passes {0}, adoptions {0}, wrong {0};
    std::vector<std::thread> threads;

    threads.emplace_back([&]() noexcept {
        expect_true(spin_until([&] { return readers_inside.load(std::memory_order_acquire); }));
        for (std::size_t round = 0; round != rounds; ++round) {
            if (round >= least_rounds_k && std::chrono::steady_clock::now() >= deadline) break;
            auto [writer, status] = store.transaction();
            if (!expect_equal(status, success_k)) break;
            for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier)
                expect_equal(writer.upsert(trivial_id_to_member<member_t>(identifier, int(round) + 2)), success_k);
            expect_equal(stage_and_commit(writer), success_k);
            expect_equal(store.erase_range(trivial_key_t {10}, trivial_key_t {20}), success_k);
            [[maybe_unused]] status_t const ignored = store.vacuum().status();
            rounds_run.fetch_add(1, std::memory_order_relaxed);
        }
        writing_done.store(true, std::memory_order_release);
    });

    for (std::size_t reader_index = 0; reader_index != readers_k; ++reader_index)
        threads.emplace_back([&]() noexcept {
            do {
                for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) {
                    int observed = -1;
                    [[maybe_unused]] status_t const found = pinned.find(
                        trivial_key_t {identifier}, [&](member_t const &member) noexcept { observed = member.mapped; },
                        no_op_t {});
                    if (observed != 1) wrong.fetch_add(1, std::memory_order_relaxed);
                }
                std::size_t walked = 0;
                [[maybe_unused]] status_t const ranged =
                    pinned.range(trivial_key_t {0}, trivial_key_t {keys_k}, [&](member_t const &member) noexcept {
                        if (member.key.unique_id != walked++ || member.mapped != 1)
                            wrong.fetch_add(1, std::memory_order_relaxed);
                    });
                if (walked != keys_k) wrong.fetch_add(1, std::memory_order_relaxed);
                passes.fetch_add(1, std::memory_order_relaxed);
                readers_inside.store(true, std::memory_order_release);
            } while (!writing_done.load(std::memory_order_acquire));
        });

    // A transaction adopting the stamp counts a snapshot of its own beside the reader's claim, over and over.
    threads.emplace_back([&]() noexcept {
        do {
            auto [adopted, adopted_status] = store.transaction(pinned);
            if (!expect_equal(adopted_status, success_k)) return;
            for (trivial_id_t identifier = 0; identifier < keys_k; identifier += 7) {
                auto const [observed, observed_status] = mapped_or_absent(adopted, identifier);
                if (failed(observed_status) || observed != 1) wrong.fetch_add(1, std::memory_order_relaxed);
            }
            adoptions.fetch_add(1, std::memory_order_relaxed);
        } while (!writing_done.load(std::memory_order_acquire));
    });

    for (std::thread &thread : threads) thread.join();
    expect_equal(wrong.load(), 0u,
                 "no read through the reader or an adoption may see a later commit or a freed version");
    expect_true(rounds_run.load() >= least_rounds_k, "the budget may shorten the run, never skip the race");
    expect_true(passes.load() > 0u);
    expect_true(adoptions.load() > 0u);
}

/** Tests that a transaction adopting a reader's stamp reads what the reader reads and is validated
 *  against every later commit. */
template <typename store_type_>
static void test_adopted_stamp_is_validated() {
    using member_t = typename store_type_::value_type;
    store_type_ store;
    commit_write(store, 1, 10);
    commit_write(store, 2, 20);
    auto const pinned = store.reader();
    commit_write(store, 1, 11);

    {
        auto [adopted, status] = store.transaction(pinned);
        if (!expect_equal(status, success_k)) return;
        expect_equal(mapped_or_absent(adopted, 1), 10, "an adoption reads at the stamp, not at the newest commit");
        expect_equal(adopted.upsert(trivial_id_to_member<member_t>(1, 12)), success_k);
        expect_equal(stage_and_commit(adopted), status_t::write_conflict_k,
                     "writing a key published over since the stamp is a lost update at every level");
    }
    {
        auto [adopted, status] = store.transaction(pinned);
        if (!expect_equal(status, success_k)) return;
        expect_equal(mapped_or_absent(adopted, 1), 10);
        expect_equal(adopted.upsert(trivial_id_to_member<member_t>(3, 30)), success_k);
        if constexpr (at_least(store_type_::isolation_k, isolation_t::serializable_k))
            expect_equal(stage_and_commit(adopted), status_t::read_conflict_k,
                         "a read of a key published over since the stamp is refused from serializable up");
        else expect_equal(stage_and_commit(adopted), success_k);
    }
    if constexpr (!at_least(store_type_::isolation_k, isolation_t::serializable_k)) {
        auto [adopted, status] = store.transaction(pinned);
        if (!expect_equal(status, success_k)) return;
        expect_equal(adopted.watch(trivial_key_t {1}), success_k);
        expect_equal(adopted.upsert(trivial_id_to_member<member_t>(4, 40)), success_k);
        expect_equal(stage_and_commit(adopted), status_t::read_conflict_k,
                     "a watched key published over since the stamp is refused at snapshot isolation too");
    }
    {
        auto [adopted, status] = store.transaction(pinned);
        if (!expect_equal(status, success_k)) return;
        expect_equal(mapped_or_absent(adopted, 2), 20);
        expect_equal(adopted.upsert(trivial_id_to_member<member_t>(2, 21)), success_k);
        expect_equal(stage_and_commit(adopted), success_k);
        expect_true(adopted.commit_stamp() > pinned.snapshot());
        expect_equal(mapped_or_absent(store, 2), 21);
    }
}

/** Tests that an adopting transaction keeps the stamp pinned after the reader it adopted from
 *  closes */
template <typename store_type_>
static void test_adoption_outlives_the_reader() {
    constexpr trivial_id_t keys_k = 8;
    store_type_ store;
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) commit_write(store, identifier, 1);

    auto [adopted, status] = [&]() {
        auto const pinned = store.reader();
        return store.transaction(pinned);
    }();
    if (!expect_equal(status, success_k)) return;

    for (int round = 2; round != 6; ++round) {
        for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier) commit_write(store, identifier, round);
        [[maybe_unused]] std::size_t const swept = vacuumed(store);
    }
    for (trivial_id_t identifier = 0; identifier != keys_k; ++identifier)
        expect_equal(mapped_or_absent(adopted, identifier), 1, "the adoption's own claim keeps its versions");
}

/** The three ordered walks a page can be read through. */
enum class page_walk_t : std::uint8_t { range_k, range_from_k, range_up_to_k };

/** Reads @p page_size members from the smallest key through @p walk, answering the last key handed
 *  over. */
template <typename transaction_type_>
static trivial_id_t read_a_page(transaction_type_ const &transaction, page_walk_t walk, std::size_t page_size,
                                trivial_id_t upper) {
    std::size_t handed = 0;
    trivial_id_t last = 0;
    auto const step = [&](auto const &member) noexcept {
        last = member.key.unique_id;
        return ++handed == page_size ? walk_control_t::halt_k : walk_control_t::resume_k;
    };
    switch (walk) {
    case page_walk_t::range_k:
        expect_equal(transaction.range(trivial_key_t {0}, trivial_key_t {upper}, step), success_k);
        break;
    case page_walk_t::range_from_k: expect_equal(transaction.range_from(trivial_key_t {0}, step), success_k); break;
    case page_walk_t::range_up_to_k:
        expect_equal(transaction.range_up_to(trivial_key_t {upper}, step), success_k);
        break;
    }
    expect_equal(handed, page_size, "the page must be full, or it records the whole window");
    return last;
}

/** Tests that a page read through any ordered walk records only what it handed over, so commits
 *  past it refuse nothing. */
template <typename store_type_>
static void test_page_ignores_commits_past_its_last_key() {
    using member_t = typename store_type_::value_type;
    constexpr trivial_id_t keys_k = 100, spacing_k = 10, page_k = 10;
    constexpr trivial_id_t upper_k = keys_k * spacing_k;
    constexpr trivial_id_t last_on_page_k = (page_k - 1) * spacing_k;
    constexpr bool validated_k = at_least(store_type_::isolation_k, isolation_t::serializable_k);
    trivial_id_t next_outside = upper_k * 2;

    for (page_walk_t const walk : {page_walk_t::range_k, page_walk_t::range_from_k, page_walk_t::range_up_to_k}) {
        store_type_ store;
        for (trivial_id_t index = 0; index != keys_k; ++index) commit_write(store, index * spacing_k, int(index));

        {
            auto [paging, status] = store.transaction();
            if (!expect_equal(status, success_k)) return;
            expect_equal(read_a_page(paging, walk, page_k, upper_k), last_on_page_k);
            // Past the page: an insert beside its last key, an update, an erase, and an insert past the window.
            commit_write(store, last_on_page_k + 5, 1);
            commit_write(store, 50 * spacing_k, 1);
            commit_erase(store, 70 * spacing_k);
            commit_write(store, upper_k + 5, 1);
            expect_equal(paging.upsert(trivial_id_to_member<member_t>(next_outside++, 1)), success_k);
            expect_true(succeeded(stage_and_commit(paging)), "a commit past the page's last key must not refuse it");
        }
        {
            auto [paging, status] = store.transaction();
            if (!expect_equal(status, success_k)) return;
            expect_equal(read_a_page(paging, walk, page_k, upper_k), last_on_page_k);
            commit_write(store, 4 * spacing_k + 5, 1);
            expect_equal(paging.upsert(trivial_id_to_member<member_t>(next_outside++, 1)), success_k);
            if constexpr (validated_k)
                expect_equal(stage_and_commit(paging), status_t::phantom_conflict_k,
                             "an insert inside the page is still a phantom from serializable up");
            else expect_equal(stage_and_commit(paging), success_k);
        }
        {
            auto [paging, status] = store.transaction();
            if (!expect_equal(status, success_k)) return;
            trivial_id_t const stopped = read_a_page(paging, walk, page_k, upper_k);
            commit_write(store, stopped, -1);
            expect_equal(paging.upsert(trivial_id_to_member<member_t>(next_outside++, 1)), success_k);
            if constexpr (validated_k)
                expect_equal(stage_and_commit(paging), status_t::read_conflict_k,
                             "the key a page stopped on is a key it read");
            else expect_equal(stage_and_commit(paging), success_k);
        }
    }
}

/** Tests that no reader ever sees a store-level window write spanning partitions half applied */
template <typename store_type_>
static void test_window_writes_are_never_seen_half_applied() {
    std::size_t const rounds = scaled_iterations(200);
    using member_t = typename store_type_::value_type;
    constexpr std::size_t readers_k = 3;
    store_type_ store;
    auto const identifiers = one_identifier_per_partition<store_type_>();
    trivial_id_t const upper = *std::max_element(identifiers.begin(), identifiers.end()) + 1;
    commit_write_many(store, identifiers, 1);

    auto const deadline = std::chrono::steady_clock::now() + threaded_budget_k;
    std::atomic<bool> readers_inside {false};
    std::atomic<bool> writing_done {false};
    std::atomic<std::size_t> rounds_run {0}, observations {0}, torn {0}, saw_empty {0}, saw_filled {0};
    std::vector<std::thread> threads;

    threads.emplace_back([&]() noexcept {
        expect_true(spin_until([&] { return readers_inside.load(std::memory_order_acquire); }));
        for (std::size_t round = 0; round != rounds; ++round) {
            if (round >= least_rounds_k && std::chrono::steady_clock::now() >= deadline) break;
            expect_equal(store.erase_range(trivial_key_t {0}, trivial_key_t {upper}), success_k);
            while (saw_empty.load(std::memory_order_relaxed) == 0 && std::chrono::steady_clock::now() < deadline)
                std::this_thread::yield();
            commit_write_many(store, identifiers, int(round) + 2);
            expect_equal(store.update_range(trivial_key_t {0}, trivial_key_t {upper},
                                            [](trivial_key_t const &, int &mapped) noexcept { mapped += 1000; }),
                         success_k);
            rounds_run.fetch_add(1, std::memory_order_relaxed);
        }
        writing_done.store(true, std::memory_order_release);
    });

    // Every partition holds one key, so a window write lands in all of them or, seen whole, in none.
    auto const tally = [&](auto const &readable) noexcept {
        std::size_t present = 0;
        std::size_t distinct = 0;
        int first_value = 0;
        for (trivial_id_t identifier : identifiers) {
            [[maybe_unused]] status_t const found = readable.find(
                trivial_key_t {identifier},
                [&](member_t const &member) noexcept {
                    if (present++ == 0) first_value = member.mapped;
                    else if (member.mapped != first_value) ++distinct;
                },
                no_op_t {});
        }
        if ((present != 0 && present != identifiers.size()) || distinct != 0)
            torn.fetch_add(1, std::memory_order_relaxed);
        (present == 0 ? saw_empty : saw_filled).fetch_add(1, std::memory_order_relaxed);
        observations.fetch_add(1, std::memory_order_relaxed);
    };

    for (std::size_t reader_index = 0; reader_index != readers_k; ++reader_index)
        threads.emplace_back([&]() noexcept {
            do {
                tally(store.reader());
                auto [opened, status] = store.transaction();
                if (expect_equal(status, success_k)) tally(opened);
                readers_inside.store(true, std::memory_order_release);
            } while (!writing_done.load(std::memory_order_acquire));
        });

    for (std::thread &thread : threads) thread.join();
    expect_equal(torn.load(), 0u, "a snapshot names a window write's one stamp or does not");
    expect_true(rounds_run.load() >= least_rounds_k, "the budget may shorten the run, never skip the race");
    expect_true(observations.load() > 0u);
    expect_true(saw_filled.load() > 0u, "and the readers met the window both erased and filled");
    expect_true(saw_empty.load() > 0u);
}

/** Tests that a staged sharded transaction destroyed, reset or assigned over takes its versions
 *  back under the partition locks. */
template <typename store_type_>
static void test_staged_transaction_unwinds_under_partition_locks() {
    std::size_t const rounds = scaled_iterations(150);
    using member_t = typename store_type_::value_type;
    store_type_ store;
    auto const identifiers = one_identifier_per_partition<store_type_>();
    commit_write_many(store, identifiers, 1);
    [[maybe_unused]] std::size_t const swept = vacuumed(store);
    std::size_t const settled = store.versions_count();

    auto const stage_everything = [&](auto &transaction) {
        for (trivial_id_t identifier : identifiers)
            expect_equal(transaction.upsert(trivial_id_to_member<member_t>(identifier, 2)), success_k);
        expect_equal(transaction.stage(), success_k);
        expect_equal(store.versions_count(), settled + identifiers.size(),
                     "staging files one invisible version per key");
    };

    {
        auto [staged, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        stage_everything(staged);
    }
    expect_equal(store.versions_count(), settled, "a staged transaction going away takes its versions back");

    {
        auto [staged, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        stage_everything(staged);
        expect_equal(staged.reset(), success_k);
        expect_equal(store.versions_count(), settled, "a reset takes them back too");
    }

    {
        auto [staged, staged_status] = store.transaction();
        if (!expect_equal(staged_status, success_k)) return;
        auto [fresh, fresh_status] = store.transaction();
        if (!expect_equal(fresh_status, success_k)) return;
        stage_everything(staged);
        staged = std::move(fresh);
        expect_equal(store.versions_count(), settled,
                     "a staged transaction assigned over unwinds before it is replaced");
        expect_equal(staged.upsert(trivial_id_to_member<member_t>(identifiers.front(), 3)), success_k);
        expect_equal(stage_and_commit(staged), success_k);
    }
    expect_equal(mapped_or_absent(store, identifiers.front()), 3);
    for (std::size_t index = 1; index != identifiers.size(); ++index)
        expect_equal(mapped_or_absent(store, identifiers[index]), 1,
                     "nothing an unwound transaction staged was published");

    // Walkers crossing the partitions while staged transactions are abandoned under them.
    std::atomic<bool> walking_done {false};
    std::atomic<std::size_t> walks {0}, wrong {0};
    auto const deadline = std::chrono::steady_clock::now() + threaded_budget_k;
    std::size_t rounds_run = 0;
    std::thread walker([&]() noexcept {
        do {
            std::size_t present = 0;
            [[maybe_unused]] status_t const ranged =
                store.range(trivial_key_t {0}, trivial_key_t {4096}, [&](member_t const &) noexcept { ++present; });
            if (present != identifiers.size()) wrong.fetch_add(1, std::memory_order_relaxed);
            walks.fetch_add(1, std::memory_order_relaxed);
        } while (!walking_done.load(std::memory_order_acquire));
    });
    for (; rounds_run != rounds; ++rounds_run) {
        if (rounds_run >= least_rounds_k && std::chrono::steady_clock::now() >= deadline) break;
        auto [abandoned, status] = store.transaction();
        if (!expect_equal(status, success_k)) break;
        for (trivial_id_t identifier : identifiers)
            expect_equal(abandoned.upsert(trivial_id_to_member<member_t>(identifier + 5000, 9)), success_k);
        expect_equal(abandoned.stage(), success_k);
    }
    walking_done.store(true, std::memory_order_release);
    walker.join();
    expect_equal(wrong.load(), 0u, "no walk may meet a staged version or a half-removed node");
    expect_true(rounds_run >= least_rounds_k, "the budget may shorten the run, never skip the race");
    expect_true(walks.load() > 0u);
    expect_equal(store.versions_count(), settled, "every abandoned stage was taken back");
}

#pragma endregion Pinned Reader Tests

#pragma region Version Walk Tests

/** One published version, as the commit log records it and a version walk hands it over. */
struct logged_version_t {
    trivial_id_t key {0};
    generation_t stamp {0};
    presence_t presence {presence_t::present_k};
    int mapped {0};

    friend bool operator==(logged_version_t const &, logged_version_t const &) noexcept = default;
};

/** What a store holds, key by key, so a replay of its history can be compared with the oracle. */
using contents_t = std::map<trivial_id_t, int>;

/** What @p store reads now, key by key. */
template <typename store_type_>
static contents_t contents_of(store_type_ const &store) {
    contents_t contents;
    expect_equal(store.for_each([&](auto const &member) noexcept { contents[member.key.unique_id] = member.mapped; }),
                 success_k);
    return contents;
}

/** Every version @p reader walks after @p stamp, halting after @p limit of them. */
template <typename reader_type_>
static std::vector<logged_version_t> versions_after(reader_type_ const &reader, generation_t stamp,
                                                    std::size_t limit = (std::numeric_limits<std::size_t>::max)()) {
    std::vector<logged_version_t> walked;
    expect_equal(reader.for_each_version_after(
                     stamp,
                     [&](auto const &key, generation_t committed, presence_t presence, auto const &member) noexcept {
                         walked.push_back({key.unique_id, committed, presence,
                                           presence == presence_t::present_k ? member.mapped : 0});
                         return walked.size() == limit ? walk_control_t::halt_k : walk_control_t::resume_k;
                     }),
                 success_k);
    return walked;
}

/** Commits up to three distinct keys to @p store and the @p oracle alike, logging each version. */
template <typename store_type_>
static void commit_logged_round(store_type_ &store, fuzz_oracle_t &oracle, split_mix_generator_t &generator,
                                std::vector<logged_version_t> &log) {
    using member_t = typename store_type_::value_type;
    auto [writer, writer_status] = store.transaction();
    if (!expect_equal(writer_status, success_k)) return;
    std::vector<logged_version_t> written;
    trivial_id_t const first = trivial_id_t(generator() % fuzz_keyspace_k);
    std::size_t const count = 1 + generator() % 3;
    for (std::size_t offset = 0; offset != count; ++offset) {
        // Seven is coprime with the keyspace, so three steps never land on one key twice.
        trivial_id_t const key = trivial_id_t((first + offset * 7) % fuzz_keyspace_k);
        auto const [present, present_status] = oracle.contains(trivial_key_t {key});
        if (!expect_equal(present_status, success_k)) return;
        if (present && generator() % 3 == 0) {
            expect_equal(writer.erase(trivial_key_t {key}), success_k);
            expect_equal(oracle.erase(trivial_key_t {key}), success_k);
            written.push_back({key, 0, presence_t::erased_k, 0});
            continue;
        }
        int const value = int(generator() % 1000);
        expect_equal(writer.upsert(trivial_id_to_member<member_t>(key, value)), success_k);
        expect_equal(oracle.upsert(trivial_id_to_member<member_t>(key, value)), success_k);
        written.push_back({key, 0, presence_t::present_k, value});
    }
    expect_equal(stage_and_commit(writer), success_k);
    for (logged_version_t &version : written) version.stamp = writer.commit_stamp();
    log.insert(log.end(), written.begin(), written.end());
}

/** Erases a window of @p store and the @p oracle alike under one stamp, logging each tombstone. */
template <typename store_type_>
static void erase_logged_window(store_type_ &store, fuzz_oracle_t &oracle, split_mix_generator_t &generator,
                                std::vector<logged_version_t> &log) {
    using member_t = typename store_type_::value_type;
    trivial_id_t const lower = trivial_id_t(generator() % fuzz_keyspace_k);
    trivial_id_t const upper = lower + trivial_id_t(generator() % 6);
    std::vector<trivial_id_t> erased;
    expect_equal(oracle.erase_range(trivial_key_t {lower}, trivial_key_t {upper},
                                    [&](member_t const &member) noexcept { erased.push_back(member.key.unique_id); }),
                 success_k);
    expect_equal(store.erase_range(trivial_key_t {lower}, trivial_key_t {upper}, no_op_t {}), success_k);
    for (trivial_id_t const key : erased)
        log.push_back({key, store.order().published_stamp(), presence_t::erased_k, 0});
}

/** A reader pinning history, beside what the oracle held at its stamp. */
template <typename reader_type_>
struct logged_pin {
    reader_type_ reader;
    contents_t contents;
};

/**
 *  @brief Checks each pin's version walk against the log, and its replay against the oracle.
 *
 *  The walk is taken through a fresh reader, so a pin's stamp is only the lower end of the window.
 *  Replaying the walk onto what the oracle held at the pin's stamp must land on what it holds now.
 */
template <typename store_type_, typename pins_type_>
static void check_version_walks(store_type_ const &store, fuzz_oracle_t const &oracle, pins_type_ const &pins,
                                std::vector<logged_version_t> const &log) {
    constexpr bool partitioned_k = requires { store_type_::partitions_k; };
    auto const sort_by_key_and_stamp = [](std::vector<logged_version_t> &versions) {
        std::sort(versions.begin(), versions.end(), [](logged_version_t const &first, logged_version_t const &second) {
            return first.key != second.key ? first.key < second.key : first.stamp < second.stamp;
        });
    };
    auto const now = store.reader();
    contents_t const current = contents_of(oracle);
    for (auto const &pin : pins) {
        generation_t const pinned = pin.reader.snapshot();
        expect_true(store.low_water_mark() <= pinned, "an open pin holds the mark at or below its stamp");

        std::vector<logged_version_t> walked = versions_after(now, pinned);
        std::vector<logged_version_t> expected;
        for (logged_version_t const &version : log)
            if (version.stamp > pinned && version.stamp <= now.snapshot()) expected.push_back(version);

        std::vector<trivial_id_t> finished_keys;
        for (std::size_t index = 1; index < walked.size(); ++index) {
            logged_version_t const &previous = walked[index - 1], &current_version = walked[index];
            if (previous.key == current_version.key) {
                expect_true(previous.stamp < current_version.stamp, "a key's versions arrive oldest first");
                continue;
            }
            finished_keys.push_back(previous.key);
            expect_true(
                std::find(finished_keys.begin(), finished_keys.end(), current_version.key) == finished_keys.end(),
                "the versions of one key arrive together");
            if constexpr (!partitioned_k)
                expect_true(previous.key < current_version.key, "a single store walks its keys in order");
        }

        contents_t replayed = pin.contents;
        for (logged_version_t const &version : walked)
            if (version.presence == presence_t::present_k) replayed[version.key] = version.mapped;
            else replayed.erase(version.key);
        expect_true(replayed == current, "the history above a pin replays onto its contents as the oracle's now");

        std::size_t const page = min_of<std::size_t>(walked.size(), 3);
        std::vector<logged_version_t> const halted = versions_after(now, pinned, page);
        expect_true(page == 0 || std::equal(halted.begin(), halted.end(), walked.begin()),
                    "a halted walk hands over a prefix of the whole one");
        expect_equal(halted.size(), page, "a walk stops where its callback says");

        sort_by_key_and_stamp(walked);
        sort_by_key_and_stamp(expected);
        expect_true(walked == expected, "a walk hands over every logged version in its window, once");

        // Through the pin itself from the oldest pin, so the window's upper end is the pin's stamp.
        generation_t const oldest = pins.front().reader.snapshot();
        std::vector<logged_version_t> through_the_pin = versions_after(pin.reader, oldest);
        std::vector<logged_version_t> up_to_the_pin;
        for (logged_version_t const &version : log)
            if (version.stamp > oldest && version.stamp <= pinned) up_to_the_pin.push_back(version);
        sort_by_key_and_stamp(through_the_pin);
        sort_by_key_and_stamp(up_to_the_pin);
        expect_true(through_the_pin == up_to_the_pin, "a walk ends at its own reader's stamp");
    }
}

/** Tests that a version walk hands over every commit and removal above a pinned stamp, across pins
 *  opening and closing, window erasures and sweeps. */
template <typename store_type_>
static void test_version_walk_matches_the_commit_log() {
    std::size_t const rounds = scaled_iterations(240);
    using reader_t = typename store_type_::reader_t;
    constexpr std::size_t pins_k = 4;
    split_mix_generator_t generator {case_stream_key()};
    store_type_ store;
    fuzz_oracle_t oracle;
    std::vector<logged_version_t> log;
    std::vector<logged_pin<reader_t>> pins;

    for (std::size_t round = 0; round != rounds; ++round) {
        switch (generator() % 8) {
        case 0:
            if (pins.size() != pins_k) pins.push_back({store.reader(), contents_of(oracle)});
            break;
        case 1: {
            if (!pins.empty()) pins.erase(pins.begin() + std::ptrdiff_t(generator() % pins.size()));
            [[maybe_unused]] std::size_t const reclaimed = vacuumed(store);
            break;
        }
        case 2: erase_logged_window(store, oracle, generator, log); break;
        default: commit_logged_round(store, oracle, generator, log); break;
        }
        if (round % 16 == 15) check_version_walks(store, oracle, pins, log);
    }
    check_version_walks(store, oracle, pins, log);

    // With every pin gone the mark passes the oldest stamp, which is how a caller learns that
    // history below it may be gone.
    generation_t const oldest = pins.empty() ? 0 : pins.front().reader.snapshot();
    pins.clear();
    commit_logged_round(store, oracle, generator, log);
    [[maybe_unused]] std::size_t const reclaimed = vacuumed(store);
    expect_equal(store.low_water_mark(), store.order().published_stamp(), "nothing open, nothing pinned");
    expect_true(store.low_water_mark() > oldest, "the mark moves past a released pin once commits follow it");
}

#pragma endregion Version Walk Tests

#pragma region Descending Walk Tests

/** A bound of a descending walk, where none stands for @c unbounded. */
using descent_bound_t = std::optional<trivial_id_t>;

/** The keys @p view hands over walking ( @p until, @p from ] greatest first, halting after
 *  @p limit of them. */
template <typename view_type_>
static std::vector<trivial_id_t> keys_down(view_type_ const &view, descent_bound_t from, descent_bound_t until,
                                           std::size_t limit = (std::numeric_limits<std::size_t>::max)()) {
    std::vector<trivial_id_t> walked;
    auto const step = [&](auto const &member) noexcept {
        walked.push_back(member.key.unique_id);
        return walked.size() == limit ? walk_control_t::halt_k : walk_control_t::resume_k;
    };
    if (from && until)
        expect_equal(view.range(trivial_key_t {*from}, trivial_key_t {*until}, step, descending), success_k);
    else if (from) expect_equal(view.range(trivial_key_t {*from}, unbounded, step, descending), success_k);
    else if (until) expect_equal(view.range(unbounded, trivial_key_t {*until}, step, descending), success_k);
    else expect_equal(view.range(unbounded, unbounded, step, descending), success_k);
    return walked;
}

/** Checks that @p view descends between each pair of @p bounds as @p ascending reads, reversed. */
template <typename view_type_>
static void check_descents_reverse(view_type_ const &view, std::vector<trivial_id_t> const &ascending,
                                   std::vector<descent_bound_t> const &bounds) {
    std::vector<trivial_id_t> const reversed(ascending.rbegin(), ascending.rend());
    for (descent_bound_t const from : bounds)
        for (descent_bound_t const until : bounds) {
            std::vector<trivial_id_t> expected;
            for (trivial_id_t const key : reversed)
                if ((!from || key <= *from) && (!until || key > *until)) expected.push_back(key);
            expect_true(keys_down(view, from, until) == expected, "a descent reads the forward walk reversed");
            std::size_t const page = min_of<std::size_t>(expected.size(), 3);
            if (page == 0) continue;
            expect_true(std::vector<trivial_id_t>(expected.begin(), expected.begin() + std::ptrdiff_t(page)) ==
                            keys_down(view, from, until, page),
                        "a descent stops where its callback says");
        }
}

/** Tests that a descent between any bounds, the first and last keys and either open end included,
 *  reads the forward walk reversed: inside a transaction with staged writes, through the store,
 *  and through a reader at an older stamp. */
template <typename store_type_>
static void test_descending_range_reverses_the_forward_walk() {
    using member_t = typename store_type_::value_type;
    constexpr trivial_id_t keys_k = 24, spacing_k = 5;
    constexpr trivial_id_t largest_k = (std::numeric_limits<trivial_id_t>::max)();
    store_type_ store;
    for (trivial_id_t index = 1; index <= keys_k; ++index) commit_write(store, index * spacing_k, int(index));
    commit_write(store, largest_k, 0);
    commit_erase(store, 3 * spacing_k);
    std::vector<descent_bound_t> const bounds {
        std::nullopt,  0,        spacing_k, spacing_k + 1, 10 * spacing_k, 10 * spacing_k + 2, keys_k * spacing_k,
        largest_k - 1, largest_k};
    auto const ascending_through = [](auto const &view) {
        std::vector<trivial_id_t> ascending;
        expect_equal(
            view.range_from(trivial_key_t {0},
                            [&](member_t const &member) noexcept { ascending.push_back(member.key.unique_id); }),
            success_k);
        return ascending;
    };
    {
        auto [writer, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        expect_equal(writer.upsert(trivial_id_to_member<member_t>(2 * spacing_k + 1, -1)), success_k);
        expect_equal(writer.upsert(trivial_id_to_member<member_t>(6 * spacing_k, -6)), success_k);
        expect_equal(writer.upsert(trivial_id_to_member<member_t>(3 * spacing_k, -3)), success_k);
        expect_equal(writer.erase(trivial_key_t {8 * spacing_k}), success_k);
        expect_equal(writer.erase(trivial_key_t {largest_k}), success_k);
        std::vector<trivial_id_t> const ascending = ascending_through(writer);
        expect_true(std::find(ascending.begin(), ascending.end(), 8 * spacing_k) == ascending.end());
        check_descents_reverse(writer, ascending, bounds);
    }
    if constexpr (a_store_with_descending_range<store_type_>) {
        auto [fresh, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        std::vector<trivial_id_t> const newest = ascending_through(fresh);
        check_descents_reverse(store, newest, bounds);
    }
    if constexpr (requires { store.reader(); }) {
        auto const pinned = store.reader();
        commit_write(store, 4 * spacing_k + 1, 1);
        commit_erase(store, 5 * spacing_k);
        commit_erase(store, largest_k);
        auto [adopted, status] = store.transaction(pinned);
        if (!expect_equal(status, success_k)) return;
        std::vector<trivial_id_t> const at_the_stamp = ascending_through(adopted);
        expect_equal(at_the_stamp.back(), largest_k, "the reader's stamp still reads the largest key");
        check_descents_reverse(pinned, at_the_stamp, bounds);
    }
}

/** Tests that a descending page records the window from its stopping key up to its bound and
 *  nothing below it, so only a commit inside the page refuses it. */
template <typename store_type_>
static void test_descending_page_records_what_it_handed_over() {
    using member_t = typename store_type_::value_type;
    constexpr trivial_id_t keys_k = 100, spacing_k = 10, page_k = 5;
    constexpr trivial_id_t upper_k = 50 * spacing_k, stopped_k = upper_k - (page_k - 1) * spacing_k;
    constexpr bool validated_k = at_least(store_type_::isolation_k, isolation_t::serializable_k);
    struct probe_t {
        trivial_id_t written;
        status_t refusal;
    };
    trivial_id_t next_outside = keys_k * spacing_k * 2;

    for (probe_t const probe :
         {probe_t {stopped_k - 5, success_k}, probe_t {upper_k + 5, success_k},
          probe_t {stopped_k + 5, status_t::phantom_conflict_k}, probe_t {upper_k, status_t::read_conflict_k}}) {
        store_type_ store;
        for (trivial_id_t index = 0; index != keys_k; ++index) commit_write(store, index * spacing_k, int(index));
        auto [paging, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        std::size_t handed = 0;
        trivial_id_t last = 0;
        expect_equal(paging.range(
                         trivial_key_t {upper_k}, unbounded,
                         [&](member_t const &member) noexcept {
                             last = member.key.unique_id;
                             return ++handed == page_k ? walk_control_t::halt_k : walk_control_t::resume_k;
                         },
                         descending),
                     success_k);
        expect_equal(last, stopped_k, "the page stops where its callback says");
        commit_write(store, probe.written, -1);
        expect_equal(paging.upsert(trivial_id_to_member<member_t>(next_outside++, 1)), success_k);
        expect_equal(stage_and_commit(paging), validated_k ? probe.refusal : success_k,
                     "only a commit inside the page, its bound included, refuses it from serializable up");
    }

    // A page from the top reaches past the largest key, so only a commit below its stop is outside.
    constexpr trivial_id_t topmost_stop_k = (keys_k - page_k) * spacing_k;
    for (probe_t const probe :
         {probe_t {topmost_stop_k - 5, success_k}, probe_t {keys_k * spacing_k + 5, status_t::phantom_conflict_k}}) {
        store_type_ store;
        for (trivial_id_t index = 0; index != keys_k; ++index) commit_write(store, index * spacing_k, int(index));
        auto [paging, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        std::size_t handed = 0;
        trivial_id_t last = 0;
        expect_equal(paging.range(
                         unbounded, unbounded,
                         [&](member_t const &member) noexcept {
                             last = member.key.unique_id;
                             return ++handed == page_k ? walk_control_t::halt_k : walk_control_t::resume_k;
                         },
                         descending),
                     success_k);
        expect_equal(last, topmost_stop_k, "a page from the top stops where its callback says");
        commit_write(store, probe.written, -1);
        expect_equal(paging.upsert(trivial_id_to_member<member_t>(next_outside++, 1)), success_k);
        expect_equal(stage_and_commit(paging), validated_k ? probe.refusal : success_k,
                     "a commit above a page from the top is a phantom from serializable up");
    }

    // A walk that runs out at its lower bound depends on the bound itself, as no half-open window
    // can stop short of it.
    constexpr trivial_id_t until_k = upper_k - page_k * spacing_k;
    for (probe_t const probe : {probe_t {until_k - 5, success_k}, probe_t {until_k, status_t::phantom_conflict_k}}) {
        store_type_ store;
        for (trivial_id_t index = 0; index != keys_k; ++index) commit_write(store, index * spacing_k, int(index));
        auto [paging, status] = store.transaction();
        if (!expect_equal(status, success_k)) return;
        std::size_t handed = 0;
        expect_equal(paging.range(
                         trivial_key_t {upper_k}, trivial_key_t {until_k}, [&](member_t const &) noexcept { ++handed; },
                         descending),
                     success_k);
        expect_equal(handed, std::size_t(page_k), "the window ( until, from ] holds the page");
        commit_write(store, probe.written, -1);
        expect_equal(paging.upsert(trivial_id_to_member<member_t>(next_outside++, 1)), success_k);
        expect_equal(stage_and_commit(paging), validated_k ? probe.refusal : success_k,
                     "a walk that ran out depends on its lower bound and nothing below it");
    }
}

#pragma endregion Descending Walk Tests

#pragma region Sorted Staging Tests

/** Members @p first up to @p last, ascending, each mapped onto ten times its number. */
template <typename member_type_>
static std::vector<member_type_> ascending_members(trivial_id_t first, trivial_id_t last) {
    std::vector<member_type_> members;
    for (trivial_id_t identifier = first; identifier != last; ++identifier)
        members.push_back(trivial_id_to_member<member_type_>(identifier, static_cast<int>(identifier) * 10));
    return members;
}

/** Tests that a sorted range staged in one pass publishes what the same range staged element by
 *  element does, overwriting a key published before it */
template <typename store_type_>
static void test_sorted_staging_equals_element_staging() {
    using member_t = typename store_type_::value_type;
    std::vector<member_t> const members = ascending_members<member_t>(0, 64);
    store_type_ sorted_store, element_store;
    commit_write(sorted_store, 5, 1);
    commit_write(element_store, 5, 1);

    auto [sorted, sorted_status] = sorted_store.transaction();
    if (!expect_equal(sorted_status, success_k)) return;
    auto [element, element_status] = element_store.transaction();
    if (!expect_equal(element_status, success_k)) return;
    expect_equal(sorted.upsert(members.begin(), members.end(), assume_sorted), success_k);
    expect_equal(element.upsert(members.begin(), members.end()), success_k);
    expect_equal(sorted.changes_count(), element.changes_count());
    expect_equal(mapped_or_absent(sorted, 5), 50);
    for (auto *transaction : {&sorted, &element}) {
        expect_equal(transaction->stage(), success_k);
        expect_equal(transaction->commit(), success_k);
    }
    for (trivial_id_t identifier = 0; identifier != 64; ++identifier)
        expect_equal(mapped_or_absent(sorted_store, identifier), mapped_or_absent(element_store, identifier));
}

/** Tests that a sorted range stages in a linear count of comparisons, where element staging
 *  descends per key */
static void test_sorted_staging_compares_linearly() {
    using member_t = typename snapshot_ranked_map_t::value_type;
    std::size_t const size = 4096;
    std::vector<member_t> const members = ascending_members<member_t>(0, size);
    snapshot_ranked_map_t store;
    auto [transaction, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    counting_call_tally_t::reset();
    expect_equal(transaction.upsert(members.begin(), members.end(), assume_sorted), success_k);
    // The ascent check compares each neighbouring pair, and the build itself compares nothing.
    expect_true(counting_call_tally_t::comparisons_count() <= 2 * size);
    expect_equal(transaction.changes_count(), size);
}

/** Tests that partitions staged whole, one sorted bucket each, publish what element staging does */
template <typename store_type_>
static void test_sorted_partitions_equal_element_staging() {
    using member_t = typename store_type_::value_type;
    std::vector<member_t> const members = ascending_members<member_t>(0, 256);
    store_type_ sorted_store, element_store;
    std::vector<std::vector<member_t>> buckets(store_type_::partitions_k);
    for (member_t const &member : members) buckets[sorted_store.partition_of(member)].push_back(member);

    auto [sorted, status] = sorted_store.transaction();
    if (!expect_equal(status, success_k)) return;
    for (std::size_t index = 0; index != buckets.size(); ++index)
        expect_equal(sorted.upsert_partition(index, buckets[index].begin(), buckets[index].end(), assume_sorted),
                     success_k);
    expect_equal(sorted.stage(), success_k);
    expect_equal(sorted.commit(), success_k);
    expect_equal(element_store.upsert(members.begin(), members.end()), success_k);
    for (trivial_id_t identifier = 0; identifier != 256; ++identifier)
        expect_equal(mapped_or_absent(sorted_store, identifier), mapped_or_absent(element_store, identifier));
}

/** Tests that a range promised sorted that descends or repeats a key is refused, staging nothing */
template <typename store_type_>
static void test_sorted_staging_refuses_an_unsorted_range() {
    using member_t = typename store_type_::value_type;
    std::vector<member_t> descending = ascending_members<member_t>(0, 8);
    std::reverse(descending.begin(), descending.end());
    std::vector<member_t> repeated = ascending_members<member_t>(0, 8);
    repeated.push_back(repeated.back());

    store_type_ store;
    auto [transaction, status] = store.transaction();
    if (!expect_equal(status, success_k)) return;
    for (std::vector<member_t> const *refused : {&descending, &repeated}) {
        expect_equal(transaction.upsert(refused->begin(), refused->end(), assume_sorted), invalid_argument_k);
        expect_true(!transaction.has_changes());
    }
}

#pragma endregion Sorted Staging Tests

#pragma region Shared Isolation Suites

/** The shared suite decides what to assert from @c isolation_k. Running it here is what compiles
 *  and exercises its snapshot arms - every other container in the tree takes the weaker one. */
static void test_lost_update_matches_isolation() {
    check_lost_update_matches_isolation<snapshot_avl_map_t>();
    check_lost_update_matches_isolation<serializable_avl_map_t>();
}

static void test_write_skew_matches_isolation() {
    check_write_skew_matches_isolation<snapshot_avl_map_t>();
    check_write_skew_matches_isolation<serializable_avl_map_t>();
    check_write_skew_matches_isolation<strict_serializable_avl_map_t>();
}

static void test_read_conflict_matches_isolation() {
    check_read_conflict_matches_isolation<snapshot_avl_map_t>();
    check_read_conflict_matches_isolation<serializable_avl_map_t>();
    check_read_conflict_matches_isolation<strict_serializable_avl_map_t>();
}

static void test_repeated_read_matches_isolation() {
    check_repeated_read_matches_isolation<snapshot_avl_map_t>();
    check_repeated_read_matches_isolation<snapshot_wb_map_t>();
    check_repeated_read_matches_isolation<snapshot_hash_map_t>();
    check_repeated_read_matches_isolation<sharded_snapshot_map_t>();
}

static void test_repeated_range_matches_isolation() {
    check_repeated_range_matches_isolation<snapshot_avl_map_t>();
    check_repeated_range_matches_isolation<snapshot_wb_map_t>();
    check_repeated_range_matches_isolation<sharded_snapshot_map_t>();
}

/** Sixteen partitions, one order: sharding a store must not quietly take back what one promises. */
static void test_commit_spans_partitions_matches_isolation() {
    check_commit_spans_partitions_matches_isolation<sharded_snapshot_map_t>();
    check_commit_spans_partitions_matches_isolation<sharded_monotonic_map_t>();
}

#pragma endregion Shared Isolation Suites

} // namespace ashvardanian::smashtable::test

using namespace ashvardanian::smashtable::test;

int main(int argc, char **argv) {
    start_test_run(argc, argv);

    run_test_case("test_enumeration_visits_every_element_once", test_enumeration_visits_every_element_once);
    run_test_case("test_enumeration_merges_staged_writes", test_enumeration_merges_staged_writes);
    run_test_case("test_enumeration_follows_the_snapshot", test_enumeration_follows_the_snapshot);
    run_test_case("test_order_statistics_select_answers_exactly_once",
                  test_order_statistics_select_answers_exactly_once);

    run_test_case("test_isolation_traits<snapshot_avl_map_t>", test_isolation_traits<snapshot_avl_map_t>);
    run_test_case("test_isolation_traits<snapshot_wb_map_t>", test_isolation_traits<snapshot_wb_map_t>);
    run_test_case("test_isolation_traits<snapshot_hash_map_t>", test_isolation_traits<snapshot_hash_map_t>);

    run_test_case("test_repeated_read_is_stable<snapshot_avl_map_t>", test_repeated_read_is_stable<snapshot_avl_map_t>);
    run_test_case("test_repeated_read_is_stable<snapshot_wb_map_t>", test_repeated_read_is_stable<snapshot_wb_map_t>);
    run_test_case("test_repeated_read_is_stable<snapshot_hash_map_t>",
                  test_repeated_read_is_stable<snapshot_hash_map_t>);

    run_test_case("test_reads_own_writes<snapshot_avl_map_t>", test_reads_own_writes<snapshot_avl_map_t>);
    run_test_case("test_reads_own_writes<snapshot_hash_map_t>", test_reads_own_writes<snapshot_hash_map_t>);

    run_test_case("test_range_admits_no_phantoms<snapshot_avl_map_t>",
                  test_range_admits_no_phantoms<snapshot_avl_map_t>);
    run_test_case("test_range_admits_no_phantoms<snapshot_wb_map_t>", test_range_admits_no_phantoms<snapshot_wb_map_t>);
    run_test_case("test_bounds_follow_the_snapshot<snapshot_avl_map_t>",
                  test_bounds_follow_the_snapshot<snapshot_avl_map_t>);
    run_test_case("test_bounds_follow_the_snapshot<snapshot_wb_map_t>",
                  test_bounds_follow_the_snapshot<snapshot_wb_map_t>);
    run_test_case("test_transaction_range_surface_sees_its_own_writes<snapshot_avl_map_t>",
                  test_transaction_range_surface_sees_its_own_writes<snapshot_avl_map_t>);
    run_test_case("test_transaction_range_surface_sees_its_own_writes<serializable_avl_map_t>",
                  test_transaction_range_surface_sees_its_own_writes<serializable_avl_map_t>);
    run_test_case("test_serializable_reset_clears_a_whole_keyspace_read",
                  test_serializable_reset_clears_a_whole_keyspace_read);

    run_test_case("test_write_skew_separates_the_levels", test_write_skew_separates_the_levels);
    run_test_case("test_phantom_insert_refuses_the_walker", test_phantom_insert_refuses_the_walker);
    run_test_case("test_phantom_erase_refuses_the_walker", test_phantom_erase_refuses_the_walker);
    run_test_case("test_unbounded_read_refuses_any_commit", test_unbounded_read_refuses_any_commit);
    run_test_case("test_unbounded_read_ignores_a_commit_to_a_sibling_store",
                  test_unbounded_read_ignores_a_commit_to_a_sibling_store);
    run_test_case("test_phantom_refuses_a_bounded_scan", test_phantom_refuses_a_bounded_scan);
    run_test_case("test_ordinal_window_ignores_a_commit_above_it", test_ordinal_window_ignores_a_commit_above_it);
    run_test_case("test_each_refusal_names_its_cause", test_each_refusal_names_its_cause);
    run_test_case("test_first_committer_wins<snapshot_avl_map_t>", test_first_committer_wins<snapshot_avl_map_t>);
    run_test_case("test_first_committer_wins<snapshot_wb_map_t>", test_first_committer_wins<snapshot_wb_map_t>);
    run_test_case("test_first_committer_wins<snapshot_hash_map_t>", test_first_committer_wins<snapshot_hash_map_t>);
    run_test_case("test_conflict_caught_after_staging<snapshot_avl_map_t>",
                  test_conflict_caught_after_staging<snapshot_avl_map_t>);
    run_test_case("test_conflict_caught_after_staging<snapshot_hash_map_t>",
                  test_conflict_caught_after_staging<snapshot_hash_map_t>);
    run_test_case("test_watch_refuses_lost_update<snapshot_avl_map_t>",
                  test_watch_refuses_lost_update<snapshot_avl_map_t>);
    run_test_case("test_watch_refuses_lost_update<snapshot_hash_map_t>",
                  test_watch_refuses_lost_update<snapshot_hash_map_t>);
    run_test_case("test_watch_records_absence<snapshot_avl_map_t>", test_watch_records_absence<snapshot_avl_map_t>);
    run_test_case("test_watch_records_absence<snapshot_hash_map_t>", test_watch_records_absence<snapshot_hash_map_t>);
    run_test_case("test_watch_spans_insert_then_erase<snapshot_avl_map_t>",
                  test_watch_spans_insert_then_erase<snapshot_avl_map_t>);
    run_test_case("test_watch_spans_insert_then_erase<snapshot_hash_map_t>",
                  test_watch_spans_insert_then_erase<snapshot_hash_map_t>);
    run_test_case("test_rollback_returns_writes<snapshot_avl_map_t>", test_rollback_returns_writes<snapshot_avl_map_t>);
    run_test_case("test_rollback_returns_writes<snapshot_hash_map_t>",
                  test_rollback_returns_writes<snapshot_hash_map_t>);
    run_test_case("test_abandoned_transaction_leaves_nothing<snapshot_avl_map_t>",
                  test_abandoned_transaction_leaves_nothing<snapshot_avl_map_t>);
    run_test_case("test_abandoned_transaction_leaves_nothing<snapshot_hash_map_t>",
                  test_abandoned_transaction_leaves_nothing<snapshot_hash_map_t>);

    run_test_case("test_version_tail_collapses<snapshot_avl_map_t>", test_version_tail_collapses<snapshot_avl_map_t>);
    run_test_case("test_version_tail_collapses<snapshot_wb_map_t>", test_version_tail_collapses<snapshot_wb_map_t>);
    run_test_case("test_version_tail_collapses<snapshot_hash_map_t>", test_version_tail_collapses<snapshot_hash_map_t>);
    run_test_case("test_open_transaction_pins_versions<snapshot_avl_map_t>",
                  test_open_transaction_pins_versions<snapshot_avl_map_t>);
    run_test_case("test_open_transaction_pins_versions<snapshot_wb_map_t>",
                  test_open_transaction_pins_versions<snapshot_wb_map_t>);
    run_test_case("test_open_transaction_pins_versions<snapshot_hash_map_t>",
                  test_open_transaction_pins_versions<snapshot_hash_map_t>);
    run_test_case("test_tombstones_are_reclaimed<snapshot_avl_map_t>",
                  test_tombstones_are_reclaimed<snapshot_avl_map_t>);
    run_test_case("test_tombstones_are_reclaimed<snapshot_hash_map_t>",
                  test_tombstones_are_reclaimed<snapshot_hash_map_t>);
    run_test_case("test_erase_with_nothing_open_costs_nothing<snapshot_avl_map_t>",
                  test_erase_with_nothing_open_costs_nothing<snapshot_avl_map_t>);
    run_test_case("test_erase_with_nothing_open_costs_nothing<snapshot_hash_map_t>",
                  test_erase_with_nothing_open_costs_nothing<snapshot_hash_map_t>);
    run_test_case("test_direct_writes_prune_themselves<snapshot_avl_map_t>",
                  test_direct_writes_prune_themselves<snapshot_avl_map_t>);
    run_test_case("test_direct_writes_prune_themselves<snapshot_hash_map_t>",
                  test_direct_writes_prune_themselves<snapshot_hash_map_t>);
    run_test_case("test_pruning_spares_staged_versions<snapshot_avl_map_t>",
                  test_pruning_spares_staged_versions<snapshot_avl_map_t>);
    run_test_case("test_pruning_spares_staged_versions<snapshot_hash_map_t>",
                  test_pruning_spares_staged_versions<snapshot_hash_map_t>);
    run_test_case("test_bulk_sweep_keeps_every_reader_whole<snapshot_avl_map_t>",
                  test_bulk_sweep_keeps_every_reader_whole<snapshot_avl_map_t>);
    run_test_case("test_bulk_sweep_keeps_every_reader_whole<snapshot_wb_map_t>",
                  test_bulk_sweep_keeps_every_reader_whole<snapshot_wb_map_t>);
    run_test_case("test_bulk_sweep_keeps_every_reader_whole<snapshot_hash_map_t>",
                  test_bulk_sweep_keeps_every_reader_whole<snapshot_hash_map_t>);

    run_test_case("test_low_water_mark_tracks_the_oldest_reader<snapshot_avl_map_t>",
                  test_low_water_mark_tracks_the_oldest_reader<snapshot_avl_map_t>);
    run_test_case("test_low_water_mark_tracks_the_oldest_reader<snapshot_hash_map_t>",
                  test_low_water_mark_tracks_the_oldest_reader<snapshot_hash_map_t>);
    run_test_case("test_rolling_readers_keep_reclamation_moving<snapshot_avl_map_t>",
                  test_rolling_readers_keep_reclamation_moving<snapshot_avl_map_t>);
    run_test_case("test_rolling_readers_keep_reclamation_moving<snapshot_hash_map_t>",
                  test_rolling_readers_keep_reclamation_moving<snapshot_hash_map_t>);
    run_test_case("test_long_lived_reader_holds_its_own_snapshot<snapshot_avl_map_t>",
                  test_long_lived_reader_holds_its_own_snapshot<snapshot_avl_map_t>);
    run_test_case("test_long_lived_reader_holds_its_own_snapshot<snapshot_hash_map_t>",
                  test_long_lived_reader_holds_its_own_snapshot<snapshot_hash_map_t>);

    run_test_case("test_point_insert_strategies<snapshot_avl_map_t>", test_point_insert_strategies<snapshot_avl_map_t>);
    run_test_case("test_point_insert_strategies<snapshot_hash_map_t>",
                  test_point_insert_strategies<snapshot_hash_map_t>);
    run_test_case("test_cursor_yields_each_key_once<snapshot_avl_map_t>",
                  test_cursor_yields_each_key_once<snapshot_avl_map_t>);
    run_test_case("test_cursor_yields_each_key_once<snapshot_wb_map_t>",
                  test_cursor_yields_each_key_once<snapshot_wb_map_t>);
    run_test_case("test_transaction_range_is_sorted<snapshot_avl_map_t>",
                  test_transaction_range_is_sorted<snapshot_avl_map_t>);
    run_test_case("test_transaction_range_is_sorted<snapshot_wb_map_t>",
                  test_transaction_range_is_sorted<snapshot_wb_map_t>);
    run_test_case("test_transaction_range_is_sorted<reference_avl_map_t>",
                  test_transaction_range_is_sorted<reference_avl_map_t>);

    run_test_case("test_publication_is_all_or_nothing<snapshot_avl_map_t>",
                  test_publication_is_all_or_nothing<snapshot_avl_map_t>);
    run_test_case("test_publication_is_all_or_nothing<snapshot_hash_map_t>",
                  test_publication_is_all_or_nothing<snapshot_hash_map_t>);
    run_test_case("test_publication_erases_and_discards<snapshot_avl_map_t>",
                  test_publication_erases_and_discards<snapshot_avl_map_t>);
    run_test_case("test_publication_erases_and_discards<snapshot_hash_map_t>",
                  test_publication_erases_and_discards<snapshot_hash_map_t>);
    run_test_case("test_clear_refuses_open_readers<snapshot_avl_map_t>",
                  test_clear_refuses_open_readers<snapshot_avl_map_t>);
    run_test_case("test_clear_refuses_open_readers<snapshot_hash_map_t>",
                  test_clear_refuses_open_readers<snapshot_hash_map_t>);

    run_test_case("test_equal_range_collapses_to_find<snapshot_avl_map_t>",
                  test_equal_range_collapses_to_find<snapshot_avl_map_t>);
    run_test_case("test_equal_range_collapses_to_find<snapshot_hash_map_t>",
                  test_equal_range_collapses_to_find<snapshot_hash_map_t>);
    run_test_case("test_erase_range_is_all_or_nothing<snapshot_avl_map_t>",
                  test_erase_range_is_all_or_nothing<snapshot_avl_map_t>);
    run_test_case("test_erase_range_is_all_or_nothing<snapshot_wb_map_t>",
                  test_erase_range_is_all_or_nothing<snapshot_wb_map_t>);
    run_test_case("test_erase_from_includes_its_bound<snapshot_avl_map_t>",
                  test_erase_from_includes_its_bound<snapshot_avl_map_t>);
    run_test_case("test_erase_from_includes_its_bound<snapshot_wb_map_t>",
                  test_erase_from_includes_its_bound<snapshot_wb_map_t>);
    run_test_case("test_erase_from_includes_its_bound<monotonic_avl_map_t>",
                  test_erase_from_includes_its_bound<monotonic_avl_map_t>);
    run_test_case("test_erase_from_includes_its_bound<reference_avl_map_t>",
                  test_erase_from_includes_its_bound<reference_avl_map_t>);
    run_test_case("test_erase_up_to_excludes_its_bound<snapshot_avl_map_t>",
                  test_erase_up_to_excludes_its_bound<snapshot_avl_map_t>);
    run_test_case("test_erase_up_to_excludes_its_bound<snapshot_wb_map_t>",
                  test_erase_up_to_excludes_its_bound<snapshot_wb_map_t>);
    run_test_case("test_erase_up_to_excludes_its_bound<monotonic_avl_map_t>",
                  test_erase_up_to_excludes_its_bound<monotonic_avl_map_t>);
    run_test_case("test_erase_up_to_excludes_its_bound<reference_avl_map_t>",
                  test_erase_up_to_excludes_its_bound<reference_avl_map_t>);
    run_test_case("test_insert_if_missing_reports_outcome<snapshot_avl_map_t>",
                  test_insert_if_missing_reports_outcome<snapshot_avl_map_t>);
    run_test_case("test_insert_if_missing_reports_outcome<snapshot_hash_map_t>",
                  test_insert_if_missing_reports_outcome<snapshot_hash_map_t>);
    run_test_case("test_insert_if_missing_reports_outcome<monotonic_avl_map_t>",
                  test_insert_if_missing_reports_outcome<monotonic_avl_map_t>);
    run_test_case("test_insert_if_missing_reports_outcome<reference_avl_map_t>",
                  test_insert_if_missing_reports_outcome<reference_avl_map_t>);
    run_test_case("test_update_range_leaves_readers_alone<snapshot_avl_map_t>",
                  test_update_range_leaves_readers_alone<snapshot_avl_map_t>);
    run_test_case("test_update_range_leaves_readers_alone<snapshot_wb_map_t>",
                  test_update_range_leaves_readers_alone<snapshot_wb_map_t>);
    run_test_case("test_bounded_vacuum_sweeps_whole_runs<snapshot_avl_map_t>",
                  test_bounded_vacuum_sweeps_whole_runs<snapshot_avl_map_t>);
    run_test_case("test_bounded_vacuum_sweeps_whole_runs<snapshot_wb_map_t>",
                  test_bounded_vacuum_sweeps_whole_runs<snapshot_wb_map_t>);
    run_test_case("test_sample_reservoir_draws_visible_keys<snapshot_avl_map_t>",
                  test_sample_reservoir_draws_visible_keys<snapshot_avl_map_t>);
    run_test_case("test_sample_reservoir_draws_visible_keys<snapshot_wb_map_t>",
                  test_sample_reservoir_draws_visible_keys<snapshot_wb_map_t>);
    run_test_case("test_bulk_modifiers_commit_together<snapshot_avl_map_t>",
                  test_bulk_modifiers_commit_together<snapshot_avl_map_t>);
    run_test_case("test_bulk_modifiers_commit_together<snapshot_hash_map_t>",
                  test_bulk_modifiers_commit_together<snapshot_hash_map_t>);

    run_test_case("test_order_statistics_match_the_walk<snapshot_wb_map_t>",
                  test_order_statistics_match_the_walk<snapshot_wb_map_t>);
    run_test_case("test_order_statistics_cost_a_logarithm", test_order_statistics_cost_a_logarithm);
    run_test_case("test_transaction_order_statistics_merge<snapshot_avl_map_t>",
                  test_transaction_order_statistics_merge<snapshot_avl_map_t>);
    run_test_case("test_transaction_order_statistics_merge<snapshot_wb_map_t>",
                  test_transaction_order_statistics_merge<snapshot_wb_map_t>);
    run_test_case("test_ranked_size_tracks_every_write", test_ranked_size_tracks_every_write);

    run_test_case("test_heavy_keys_round_trip", test_heavy_keys_round_trip);
    run_test_case("test_foreign_expected_keys_round_trip", test_foreign_expected_keys_round_trip);
    run_test_case("test_group_spans_both_stores", test_group_spans_both_stores);

    run_test_case("test_lost_update_matches_isolation", test_lost_update_matches_isolation);
    run_test_case("test_serializable_a_read_reports_what_it_could_not_record",
                  test_serializable_a_read_reports_what_it_could_not_record);
    run_test_case("test_an_unvalidated_read_records_nothing_to_lose", test_an_unvalidated_read_records_nothing_to_lose);
    run_test_case("test_write_skew_matches_isolation", test_write_skew_matches_isolation);
    run_test_case("test_read_conflict_matches_isolation", test_read_conflict_matches_isolation);
    run_test_case("test_repeated_read_matches_isolation", test_repeated_read_matches_isolation);
    run_test_case("test_repeated_range_matches_isolation", test_repeated_range_matches_isolation);
    run_test_case("check_reused_committer_still_conflicts<snapshot_avl_map_t>",
                  check_reused_committer_still_conflicts<snapshot_avl_map_t>);
    run_test_case("check_reused_committer_still_conflicts<monotonic_avl_map_t>",
                  check_reused_committer_still_conflicts<monotonic_avl_map_t>);
    run_test_case("check_reused_committer_still_conflicts<reference_avl_map_t>",
                  check_reused_committer_still_conflicts<reference_avl_map_t>);
    run_test_case("check_reused_committer_still_conflicts<sharded_snapshot_map_t>",
                  check_reused_committer_still_conflicts<sharded_snapshot_map_t>);
    run_test_case("check_reused_committer_still_conflicts<sharded_monotonic_map_t>",
                  check_reused_committer_still_conflicts<sharded_monotonic_map_t>);
    run_test_case("check_reused_committer_still_conflicts<locked_snapshot_map_t>",
                  check_reused_committer_still_conflicts<locked_snapshot_map_t>);
    run_test_case("check_commit_clears_transaction_state<snapshot_avl_map_t>",
                  check_commit_clears_transaction_state<snapshot_avl_map_t>);
    run_test_case("check_commit_clears_transaction_state<serializable_avl_map_t>",
                  check_commit_clears_transaction_state<serializable_avl_map_t>);
    run_test_case("check_commit_clears_transaction_state<monotonic_avl_map_t>",
                  check_commit_clears_transaction_state<monotonic_avl_map_t>);
    run_test_case("check_commit_clears_transaction_state<reference_avl_map_t>",
                  check_commit_clears_transaction_state<reference_avl_map_t>);
    run_test_case("check_commit_clears_transaction_state<sharded_snapshot_map_t>",
                  check_commit_clears_transaction_state<sharded_snapshot_map_t>);
    run_test_case("check_commit_clears_transaction_state<sharded_monotonic_map_t>",
                  check_commit_clears_transaction_state<sharded_monotonic_map_t>);
    run_test_case("check_refusals_spare_a_reused_transaction<budgeted_snapshot_avl_map_t>",
                  check_refusals_spare_a_reused_transaction<budgeted_snapshot_avl_map_t>);
    run_test_case("check_refusals_spare_a_reused_transaction<budgeted_monotonic_avl_map_t>",
                  check_refusals_spare_a_reused_transaction<budgeted_monotonic_avl_map_t>);
    run_test_case("check_warm_commits_ask_the_allocator_for_nothing<budgeted_snapshot_avl_map_t>",
                  check_warm_commits_ask_the_allocator_for_nothing<budgeted_snapshot_avl_map_t>);

    // Sixteen partitions, one order. The suites above pin what a single store promises; these pin
    // that sharding it does not quietly take that promise back.
    run_test_case("test_insert_if_missing_reports_the_fresh_insert<snapshot_avl_map_t>",
                  test_insert_if_missing_reports_the_fresh_insert<snapshot_avl_map_t>);
    run_test_case("test_insert_if_missing_reports_the_fresh_insert<monotonic_avl_map_t>",
                  test_insert_if_missing_reports_the_fresh_insert<monotonic_avl_map_t>);
    run_test_case("test_insert_if_missing_reports_the_fresh_insert<reference_avl_map_t>",
                  test_insert_if_missing_reports_the_fresh_insert<reference_avl_map_t>);
    run_test_case("test_update_refuses_an_absent_key<snapshot_avl_map_t>",
                  test_update_refuses_an_absent_key<snapshot_avl_map_t>);
    run_test_case("test_update_refuses_an_absent_key<monotonic_avl_map_t>",
                  test_update_refuses_an_absent_key<monotonic_avl_map_t>);
    run_test_case("test_update_refuses_an_absent_key<reference_avl_map_t>",
                  test_update_refuses_an_absent_key<reference_avl_map_t>);
    run_test_case("test_smallest_opens_the_walk<snapshot_avl_map_t>", test_smallest_opens_the_walk<snapshot_avl_map_t>);
    run_test_case("test_smallest_opens_the_walk<snapshot_wb_map_t>", test_smallest_opens_the_walk<snapshot_wb_map_t>);
    run_test_case("test_smallest_opens_the_walk<monotonic_avl_map_t>",
                  test_smallest_opens_the_walk<monotonic_avl_map_t>);
    run_test_case("test_smallest_answers_at_the_readers_snapshot<snapshot_avl_map_t>",
                  test_smallest_answers_at_the_readers_snapshot<snapshot_avl_map_t>);
    run_test_case("test_smallest_answers_at_the_readers_snapshot<monotonic_avl_map_t>",
                  test_smallest_answers_at_the_readers_snapshot<monotonic_avl_map_t>);
    run_test_case("test_ordinals_agree_with_the_oracle<snapshot_wb_map_t>",
                  test_ordinals_agree_with_the_oracle<snapshot_wb_map_t>);
    run_test_case("test_ordinals_agree_with_the_oracle<monotonic_wb_map_t>",
                  test_ordinals_agree_with_the_oracle<monotonic_wb_map_t>);
    run_test_case("test_oracle_transaction_ordinals_include_staged_writes",
                  test_oracle_transaction_ordinals_include_staged_writes);
    run_test_case("test_sample_one_draws_from_the_visible_window<snapshot_avl_map_t>",
                  test_sample_one_draws_from_the_visible_window<snapshot_avl_map_t>);
    run_test_case("test_sample_one_draws_from_the_visible_window<snapshot_wb_map_t>",
                  test_sample_one_draws_from_the_visible_window<snapshot_wb_map_t>);
    run_test_case("test_sample_one_draws_from_the_visible_window<monotonic_avl_map_t>",
                  test_sample_one_draws_from_the_visible_window<monotonic_avl_map_t>);
    run_test_case("test_sample_one_draws_from_the_visible_window<reference_avl_map_t>",
                  test_sample_one_draws_from_the_visible_window<reference_avl_map_t>);

    run_test_case("test_sharded_reader_holds_one_snapshot<sharded_snapshot_map_t>",
                  test_sharded_reader_holds_one_snapshot<sharded_snapshot_map_t>);
    run_test_case("test_sharded_transaction_reads_its_own_commit<sharded_snapshot_map_t>",
                  test_sharded_transaction_reads_its_own_commit<sharded_snapshot_map_t>);
    run_test_case("test_sharded_range_admits_no_phantoms<sharded_snapshot_map_t>",
                  test_sharded_range_admits_no_phantoms<sharded_snapshot_map_t>);
    run_test_case("test_sharded_mark_pins_every_partition<sharded_snapshot_map_t>",
                  test_sharded_mark_pins_every_partition<sharded_snapshot_map_t>);
    run_test_case("test_refused_commit_publishes_nothing<sharded_snapshot_map_t>",
                  test_refused_commit_publishes_nothing<sharded_snapshot_map_t>);
    run_test_case("test_refused_commit_publishes_nothing<sharded_snapshot_map_forkunion_t>",
                  test_refused_commit_publishes_nothing<sharded_snapshot_map_forkunion_t>);
    run_test_case("test_commit_spans_partitions_matches_isolation", test_commit_spans_partitions_matches_isolation);
    run_test_case("test_group_publishes_under_one_stamp<locked_snapshot_map_t>",
                  test_group_publishes_under_one_stamp<locked_snapshot_map_t>);
    run_test_case("test_group_commit_with_runs_the_body<locked_snapshot_map_t>",
                  test_group_commit_with_runs_the_body<locked_snapshot_map_t>);
    run_test_case("test_group_commit_is_read_whole_across_stores<locked_snapshot_map_t>",
                  test_group_commit_is_read_whole_across_stores<locked_snapshot_map_t>);
    run_test_case("test_group_publishes_under_one_stamp<sharded_snapshot_map_t>",
                  test_group_publishes_under_one_stamp<sharded_snapshot_map_t>);
    run_test_case("test_group_commit_with_runs_the_body<sharded_snapshot_map_t>",
                  test_group_commit_with_runs_the_body<sharded_snapshot_map_t>);
    run_test_case("test_group_commit_is_read_whole_across_stores<sharded_snapshot_map_t>",
                  test_group_commit_is_read_whole_across_stores<sharded_snapshot_map_t>);
    run_test_case("test_group_commit_is_read_whole_across_stores<sharded_snapshot_map_forkunion_t>",
                  test_group_commit_is_read_whole_across_stores<sharded_snapshot_map_forkunion_t>);

    run_test_case("test_random_writes_match_the_oracle<snapshot_avl_map_t>",
                  test_random_writes_match_the_oracle<snapshot_avl_map_t>);
    run_test_case("test_random_writes_match_the_oracle<monotonic_avl_map_t>",
                  test_random_writes_match_the_oracle<monotonic_avl_map_t>);
    run_test_case("test_random_writes_match_the_oracle<serializable_avl_map_t>",
                  test_random_writes_match_the_oracle<serializable_avl_map_t>);
    run_test_case("test_a_reused_transaction_matches_a_map<snapshot_avl_map_t>",
                  test_a_reused_transaction_matches_a_map<snapshot_avl_map_t>);
    run_test_case("test_a_reused_transaction_matches_a_map<monotonic_avl_map_t>",
                  test_a_reused_transaction_matches_a_map<monotonic_avl_map_t>);
    run_test_case("test_a_reused_transaction_matches_a_map<reference_avl_map_t>",
                  test_a_reused_transaction_matches_a_map<reference_avl_map_t>);
    run_test_case("test_a_reused_transaction_matches_a_map<sharded_snapshot_map_t>",
                  test_a_reused_transaction_matches_a_map<sharded_snapshot_map_t>);
    run_test_case("test_a_reused_transaction_matches_a_map<sharded_monotonic_map_t>",
                  test_a_reused_transaction_matches_a_map<sharded_monotonic_map_t>);
    run_test_case("test_a_reused_transaction_matches_a_map<sharded_reference_map_t>",
                  test_a_reused_transaction_matches_a_map<sharded_reference_map_t>);
    run_test_case("test_a_reused_transaction_matches_a_map<locked_snapshot_map_t>",
                  test_a_reused_transaction_matches_a_map<locked_snapshot_map_t>);
    run_test_case("test_random_windows_match_the_oracle<snapshot_avl_map_t>",
                  test_random_windows_match_the_oracle<snapshot_avl_map_t>);
    run_test_case("test_random_windows_match_the_oracle<sharded_snapshot_map_t>",
                  test_random_windows_match_the_oracle<sharded_snapshot_map_t>);
    run_test_case("test_a_refused_group_publishes_nothing<grouped_snapshot_map_t, grouped_snapshot_map_t>",
                  test_a_refused_group_publishes_nothing<grouped_snapshot_map_t, grouped_snapshot_map_t>);
    run_test_case(
        "test_a_refused_group_publishes_nothing<solitary_locked_snapshot_map_t, solitary_locked_snapshot_map_t>",
        test_a_refused_group_publishes_nothing<solitary_locked_snapshot_map_t, solitary_locked_snapshot_map_t>);
    run_test_case("test_an_accepted_group_publishes_everything<grouped_snapshot_map_t, grouped_serializable_map_t>",
                  test_an_accepted_group_publishes_everything<grouped_snapshot_map_t, grouped_serializable_map_t>);

    run_test_case("test_one_hold_commit_matches_stage_then_commit", test_one_hold_commit_matches_stage_then_commit);
    run_test_case("test_commit_stamp_follows_commit_order<snapshot_avl_map_t>",
                  test_commit_stamp_follows_commit_order<snapshot_avl_map_t>);
    run_test_case("test_commit_stamp_follows_commit_order<strict_serializable_avl_map_t>",
                  test_commit_stamp_follows_commit_order<strict_serializable_avl_map_t>);
    run_test_case("test_commit_stamp_follows_commit_order<sharded_snapshot_map_t>",
                  test_commit_stamp_follows_commit_order<sharded_snapshot_map_t>);
    run_test_case("test_commit_stamp_follows_commit_order<sharded_snapshot_map_forkunion_t>",
                  test_commit_stamp_follows_commit_order<sharded_snapshot_map_forkunion_t>);
    run_test_case("test_commit_stamp_follows_commit_order<sharded_strict_map_t>",
                  test_commit_stamp_follows_commit_order<sharded_strict_map_t>);

    run_test_case("test_reader_holds_its_stamp<snapshot_avl_map_t>", test_reader_holds_its_stamp<snapshot_avl_map_t>);
    run_test_case("test_reader_holds_its_stamp<sharded_snapshot_map_t>",
                  test_reader_holds_its_stamp<sharded_snapshot_map_t>);
    run_test_case("test_reader_holds_its_stamp<strict_serializable_avl_map_t>",
                  test_reader_holds_its_stamp<strict_serializable_avl_map_t>);
    run_test_case("test_reader_holds_its_stamp<sharded_strict_map_t>",
                  test_reader_holds_its_stamp<sharded_strict_map_t>);
    run_test_case("test_reader_walks_from_a_bound_to_the_end<sharded_snapshot_map_t>",
                  test_reader_walks_from_a_bound_to_the_end<sharded_snapshot_map_t>);
    run_test_case("test_reader_serves_threads_without_a_lock<sharded_snapshot_map_t>",
                  test_reader_serves_threads_without_a_lock<sharded_snapshot_map_t>);
    run_test_case("test_reader_serves_threads_without_a_lock<sharded_snapshot_map_forkunion_t>",
                  test_reader_serves_threads_without_a_lock<sharded_snapshot_map_forkunion_t>);
    run_test_case("test_reader_serves_threads_without_a_lock<sharded_strict_map_t>",
                  test_reader_serves_threads_without_a_lock<sharded_strict_map_t>);

    run_test_case("test_adopted_stamp_is_validated<snapshot_avl_map_t>",
                  test_adopted_stamp_is_validated<snapshot_avl_map_t>);
    run_test_case("test_adopted_stamp_is_validated<serializable_avl_map_t>",
                  test_adopted_stamp_is_validated<serializable_avl_map_t>);
    run_test_case("test_adopted_stamp_is_validated<strict_serializable_avl_map_t>",
                  test_adopted_stamp_is_validated<strict_serializable_avl_map_t>);
    run_test_case("test_adopted_stamp_is_validated<sharded_snapshot_map_t>",
                  test_adopted_stamp_is_validated<sharded_snapshot_map_t>);
    run_test_case("test_adopted_stamp_is_validated<sharded_strict_map_t>",
                  test_adopted_stamp_is_validated<sharded_strict_map_t>);
    run_test_case("test_adoption_outlives_the_reader<snapshot_avl_map_t>",
                  test_adoption_outlives_the_reader<snapshot_avl_map_t>);
    run_test_case("test_adoption_outlives_the_reader<serializable_avl_map_t>",
                  test_adoption_outlives_the_reader<serializable_avl_map_t>);
    run_test_case("test_adoption_outlives_the_reader<strict_serializable_avl_map_t>",
                  test_adoption_outlives_the_reader<strict_serializable_avl_map_t>);
    run_test_case("test_adoption_outlives_the_reader<sharded_snapshot_map_t>",
                  test_adoption_outlives_the_reader<sharded_snapshot_map_t>);
    run_test_case("test_adoption_outlives_the_reader<sharded_strict_map_t>",
                  test_adoption_outlives_the_reader<sharded_strict_map_t>);

    run_test_case("test_page_ignores_commits_past_its_last_key<snapshot_avl_map_t>",
                  test_page_ignores_commits_past_its_last_key<snapshot_avl_map_t>);
    run_test_case("test_page_ignores_commits_past_its_last_key<serializable_avl_map_t>",
                  test_page_ignores_commits_past_its_last_key<serializable_avl_map_t>);
    run_test_case("test_page_ignores_commits_past_its_last_key<strict_serializable_avl_map_t>",
                  test_page_ignores_commits_past_its_last_key<strict_serializable_avl_map_t>);
    run_test_case("test_page_ignores_commits_past_its_last_key<sharded_snapshot_map_t>",
                  test_page_ignores_commits_past_its_last_key<sharded_snapshot_map_t>);
    run_test_case("test_page_ignores_commits_past_its_last_key<sharded_strict_map_t>",
                  test_page_ignores_commits_past_its_last_key<sharded_strict_map_t>);

    run_test_case("test_version_walk_matches_the_commit_log<snapshot_avl_map_t>",
                  test_version_walk_matches_the_commit_log<snapshot_avl_map_t>);
    run_test_case("test_version_walk_matches_the_commit_log<snapshot_wb_map_t>",
                  test_version_walk_matches_the_commit_log<snapshot_wb_map_t>);
    run_test_case("test_version_walk_matches_the_commit_log<sharded_snapshot_map_t>",
                  test_version_walk_matches_the_commit_log<sharded_snapshot_map_t>);

    run_test_case("test_descending_range_reverses_the_forward_walk<snapshot_avl_map_t>",
                  test_descending_range_reverses_the_forward_walk<snapshot_avl_map_t>);
    run_test_case("test_descending_range_reverses_the_forward_walk<snapshot_wb_map_t>",
                  test_descending_range_reverses_the_forward_walk<snapshot_wb_map_t>);
    run_test_case("test_descending_range_reverses_the_forward_walk<serializable_avl_map_t>",
                  test_descending_range_reverses_the_forward_walk<serializable_avl_map_t>);
    run_test_case("test_descending_range_reverses_the_forward_walk<sharded_snapshot_map_t>",
                  test_descending_range_reverses_the_forward_walk<sharded_snapshot_map_t>);
    run_test_case("test_descending_range_reverses_the_forward_walk<locked_snapshot_map_t>",
                  test_descending_range_reverses_the_forward_walk<locked_snapshot_map_t>);
    run_test_case("test_descending_range_reverses_the_forward_walk<monotonic_avl_map_t>",
                  test_descending_range_reverses_the_forward_walk<monotonic_avl_map_t>);
    run_test_case("test_descending_range_reverses_the_forward_walk<sharded_monotonic_map_t>",
                  test_descending_range_reverses_the_forward_walk<sharded_monotonic_map_t>);
    run_test_case("test_descending_page_records_what_it_handed_over<snapshot_avl_map_t>",
                  test_descending_page_records_what_it_handed_over<snapshot_avl_map_t>);
    run_test_case("test_descending_page_records_what_it_handed_over<serializable_avl_map_t>",
                  test_descending_page_records_what_it_handed_over<serializable_avl_map_t>);
    run_test_case("test_descending_page_records_what_it_handed_over<strict_serializable_avl_map_t>",
                  test_descending_page_records_what_it_handed_over<strict_serializable_avl_map_t>);

    run_test_case("test_window_writes_publish_under_one_stamp<sharded_snapshot_map_t>",
                  test_window_writes_publish_under_one_stamp<sharded_snapshot_map_t>);
    run_test_case("test_window_writes_publish_under_one_stamp<sharded_strict_map_t>",
                  test_window_writes_publish_under_one_stamp<sharded_strict_map_t>);
    run_test_case("test_window_writes_are_never_seen_half_applied<sharded_snapshot_map_t>",
                  test_window_writes_are_never_seen_half_applied<sharded_snapshot_map_t>);
    run_test_case("test_window_writes_are_never_seen_half_applied<sharded_snapshot_map_forkunion_t>",
                  test_window_writes_are_never_seen_half_applied<sharded_snapshot_map_forkunion_t>);
    run_test_case("test_window_writes_are_never_seen_half_applied<sharded_strict_map_t>",
                  test_window_writes_are_never_seen_half_applied<sharded_strict_map_t>);

    run_test_case("test_staged_transaction_unwinds_under_partition_locks<sharded_snapshot_map_t>",
                  test_staged_transaction_unwinds_under_partition_locks<sharded_snapshot_map_t>);
    run_test_case("test_staged_transaction_unwinds_under_partition_locks<sharded_snapshot_map_forkunion_t>",
                  test_staged_transaction_unwinds_under_partition_locks<sharded_snapshot_map_forkunion_t>);
    run_test_case("test_staged_transaction_unwinds_under_partition_locks<sharded_strict_map_t>",
                  test_staged_transaction_unwinds_under_partition_locks<sharded_strict_map_t>);
    run_test_case("test_a_dropped_staged_transaction_is_unwound_under_the_lock<locked_snapshot_map_t>",
                  test_a_dropped_staged_transaction_is_unwound_under_the_lock<locked_snapshot_map_t>);

    run_test_case("test_sorted_staging_equals_element_staging<snapshot_avl_map_t>",
                  test_sorted_staging_equals_element_staging<snapshot_avl_map_t>);
    run_test_case("test_sorted_staging_equals_element_staging<snapshot_wb_map_t>",
                  test_sorted_staging_equals_element_staging<snapshot_wb_map_t>);
    run_test_case("test_sorted_staging_equals_element_staging<snapshot_hash_map_t>",
                  test_sorted_staging_equals_element_staging<snapshot_hash_map_t>);
    run_test_case("test_sorted_staging_compares_linearly", test_sorted_staging_compares_linearly);
    run_test_case("test_sorted_partitions_equal_element_staging<sharded_snapshot_map_t>",
                  test_sorted_partitions_equal_element_staging<sharded_snapshot_map_t>);
    run_test_case("test_sorted_staging_refuses_an_unsorted_range<snapshot_avl_map_t>",
                  test_sorted_staging_refuses_an_unsorted_range<snapshot_avl_map_t>);

    return finish_test_run();
}
