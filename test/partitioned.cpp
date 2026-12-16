/**
 *  @file test/partitioned.cpp
 *  @author Ash Vardanian
 *  @date August 16, 2026
 *  @brief Test instantiations for the thread-safety wrappers, over every core and every isolation
 *      rung a wrapper is expected to carry unchanged.
 *
 *  @section test_partitioned_stores The Stores Under The Wrappers
 *
 *  @c locked_store and @c partitioned_store are both meant to be invisible, so what they wrap is
 *  varied rather than fixed: AVL and weight-balanced trees, an open-addressed table with no
 *  ordering at all, the monotonic, snapshot and serializable families, and @c refusing_store to
 *  drive the refusal paths. A suite runs against whichever of those carries the surface and the
 *  level it asks about.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <shared_mutex> // `std::shared_mutex`, to keep the substitution path covered

#include <forkunion.hpp>

#include <smashtable/basic_avl_tree.hpp>
#include <smashtable/locked_store.hpp>
#include <smashtable/partitioned_store.hpp>
#include <smashtable/monotonic_store.hpp>
#include <smashtable/snapshot_store.hpp>

#include "harness.hpp"
#include "fixtures.hpp"
#include "surface_parity.hpp"
#include "consistency.hpp"
#include "sharded_concurrency.hpp"

namespace fu = ashvardanian::forkunion;

namespace ashvardanian::smashtable::test {

#pragma region Type Aliases

using tree_trivial_set_t = monotonic_avl_set<trivial_key_t, std::less<trivial_key_t>, std::allocator<trivial_key_t>>;
using tree_composite_set_t =
    monotonic_avl_set<composite_key_t, composite_key_compare_t, std::allocator<composite_key_t>>;
using tree_trivial_map_t =
    monotonic_avl_map<trivial_key_t, int, std::less<trivial_key_t>, std::allocator<mapping<trivial_key_t, int>>>;
using tree_composite_map_t = monotonic_avl_map<composite_key_t, guarded_payload_t, composite_key_compare_t,
                                               std::allocator<mapping<composite_key_t, guarded_payload_t>>>;

/** Sharded across sixteen independently locked partitions. */
using transactional_trivial_set_t = partitioned_set<tree_trivial_set_t>;
using transactional_composite_set_t = partitioned_store<tree_composite_set_t>;
using transactional_trivial_map_t = partitioned_map<tree_trivial_map_t>;

using refusing_tree_map_t = refusing_store<tree_trivial_map_t>;
using sharded_refusing_map_t = partitioned_store<refusing_tree_map_t>;
using transactional_composite_map_t = partitioned_store<tree_composite_map_t>;

/** Sharded, and built around a comparator instance rather than a default-constructed one. */
using tree_tracking_set_t = monotonic_avl_set<trivial_key_t, stateful_comparator_t, stateful_allocator_t>;
using self_tracking_set_t = partitioned_store<tree_tracking_set_t>;

/**
 *  @brief Sharded on @c std::shared_mutex rather than the library's own.
 *
 *  The mutex is a template parameter, so the default is a choice and not the only thing that fits;
 *  running the concurrency suites against the standard one is what keeps the substitution honest.
 */
using standard_mutex_set_t = partitioned_store<tree_composite_set_t, hash<composite_key_t>, std::shared_mutex, 16>;
using standard_mutex_map_t = partitioned_store<tree_composite_map_t, hash<composite_key_t>, std::shared_mutex, 16>;

/**
 *  @brief Wrapped around a hash-backed store, which offers no ordering at all.
 *
 *  The wrappers forward the ordered surface, so an unordered inner store must lose it at overload
 *  resolution rather than inside an instantiation of a body that cannot compile.
 */
using hash_store_t = monotonic_hash_set<trivial_key_t, hash<trivial_key_t>, equal_to_t, std::allocator<std::byte>>;

static_assert(a_store_with_ordered_surface<tree_trivial_set_t>, "the tree-backed store is ordered");
static_assert(a_store_with_ordered_surface<locked_store<tree_trivial_set_t>>,
              "wrapping an ordered store must keep the ordered surface");
static_assert(a_store_with_ordered_surface<partitioned_store<tree_trivial_set_t>>,
              "sharding an ordered store must keep the ordered surface");

static_assert(!a_store_with_ordered_surface<hash_store_t>, "a hash-backed store has no ordering to offer");
static_assert(!a_store_with_ordered_surface<locked_store<hash_store_t>>,
              "the lock wrapper must not claim an ordering its inner store denies");
static_assert(!a_store_with_ordered_surface<partitioned_store<hash_store_t>>,
              "the partitioned wrapper must not claim an ordering its inner store denies");

/**
 *  @brief An ordered store that erases no window, which tells a per-method gate from a composite.
 *
 *  Every ordered forward once asked for the whole composite, so a store missing any one of its four
 *  methods lost the other three through every wrapper. Reading a bound and stepping a cursor ask
 *  for nothing that erases, and this fixture is the store that says so.
 */
struct unerasable_ordered_set_t : tree_trivial_set_t {
    using base_t = tree_trivial_set_t;

    unerasable_ordered_set_t() noexcept = default;
    unerasable_ordered_set_t(base_t &&other) noexcept : base_t(std::move(other)) {}
    unerasable_ordered_set_t(unerasable_ordered_set_t &&) noexcept = default;
    unerasable_ordered_set_t &operator=(unerasable_ordered_set_t &&) noexcept = default;

    [[nodiscard]] static expected<unerasable_ordered_set_t> make() noexcept {
        auto [store, status] = base_t::make();
        if (failed(status)) return status;
        return unerasable_ordered_set_t {std::move(store)};
    }

    /** Hides the inherited window erase, so the composite is false while the bounds stay true. */
    template <typename... arguments_types_>
    void erase_range(arguments_types_ &&...) = delete;
};

static_assert(!a_store_with_erase_range<unerasable_ordered_set_t>, "the fixture erases no window");
static_assert(!a_store_with_ordered_surface<unerasable_ordered_set_t>,
              "so the composite every forward once asked is false");
static_assert(a_store_with_lower_bound<unerasable_ordered_set_t> &&
                  a_store_with_upper_bound<unerasable_ordered_set_t> && a_store_with_range<unerasable_ordered_set_t>,
              "while the three surfaces it does offer are there to keep");

static_assert(a_store_with_lower_bound<locked_store<unerasable_ordered_set_t>> &&
                  a_store_with_upper_bound<locked_store<unerasable_ordered_set_t>> &&
                  a_store_with_range<locked_store<unerasable_ordered_set_t>>,
              "a lock wrapper keeps the bounds of a store that erases no window");
static_assert(a_store_with_lower_bound<partitioned_store<unerasable_ordered_set_t>> &&
                  a_store_with_upper_bound<partitioned_store<unerasable_ordered_set_t>> &&
                  a_store_with_range<partitioned_store<unerasable_ordered_set_t>>,
              "and so does a shard set over it");
static_assert(
    requires(locked_store<unerasable_ordered_set_t> const &store) { store.cursor_from(trivial_key_t {}); },
    "a cursor steps with the bounds, so erasing no window costs it nothing");

/** Backed by a weight-balanced core, the only one that sums the subtree counts @c select descends
 *  on. */
using ranked_set_t = snapshot_wb_set<trivial_key_t, std::less<trivial_key_t>, std::allocator<trivial_key_t>>;
using monotonic_ranked_set_t = monotonic_wb_set<trivial_key_t, std::less<trivial_key_t>, std::allocator<trivial_key_t>>;

/**
 *  @brief A store whose enumeration is spelled as a walk of the whole keyspace.
 *
 *  The wrapper suites walk this rather than a shipped store, so what they exercise is the
 *  forwarding and the locking around an enumeration, not the visibility rules a store applies
 *  inside its own.
 */
struct enumerable_set_t : tree_trivial_set_t {
    using base_t = tree_trivial_set_t;

    /** One past the largest identifier any suite here builds a key from. */
    static constexpr trivial_id_t keyspace_k = 1u << 20;

    enumerable_set_t() noexcept = default;
    enumerable_set_t(base_t &&other) noexcept : base_t(std::move(other)) {}
    enumerable_set_t(enumerable_set_t &&) noexcept = default;
    enumerable_set_t &operator=(enumerable_set_t &&) noexcept = default;

    [[nodiscard]] static expected<enumerable_set_t> make() noexcept {
        auto [store, status] = base_t::make();
        if (failed(status)) return status;
        return enumerable_set_t {std::move(store)};
    }

    template <typename callback_type_>
    [[nodiscard]] status_t for_each(callback_type_ &&callback) const noexcept {
        return base_t::range(trivial_key_t {0}, trivial_key_t {keyspace_k}, std::forward<callback_type_>(callback));
    }
};

static_assert(a_store_with_order_statistics<ranked_set_t>, "the weight-balanced store answers by ordinal");
static_assert(a_store_with_order_statistics<locked_store<monotonic_ranked_set_t>>,
              "the ordinal surface travels through the wrapper whichever store family carries it");
static_assert(a_store_with_order_statistics<partitioned_store<monotonic_ranked_set_t>>,
              "the ordinal surface travels through the wrapper whichever store family carries it");
static_assert(a_store_with_order_statistics<locked_store<ranked_set_t>>,
              "wrapping an order-statistics store must keep the ordinal surface");
static_assert(a_store_with_order_statistics<partitioned_store<ranked_set_t>>,
              "sharding an order-statistics store must keep the ordinal surface");

static_assert(!a_store_with_order_statistics<tree_trivial_set_t>, "the AVL core sums no subtree counts");
static_assert(!a_store_with_order_statistics<locked_store<tree_trivial_set_t>>,
              "the lock wrapper must not claim ordinals its inner core cannot answer");
static_assert(!a_store_with_order_statistics<partitioned_store<tree_trivial_set_t>>,
              "the partitioned wrapper must not claim ordinals its inner core cannot answer");
static_assert(!a_store_with_order_statistics<locked_store<hash_store_t>>, "an unordered core has no ordinals at all");
static_assert(!a_store_with_order_statistics<partitioned_store<hash_store_t>>,
              "an unordered core has no ordinals at all");

static_assert(a_store_with_for_each<enumerable_set_t>, "the fixture store enumerates");
static_assert(a_store_with_for_each<locked_store<enumerable_set_t>>,
              "wrapping an enumerable store must keep the enumeration");
static_assert(a_store_with_for_each<partitioned_store<enumerable_set_t>>,
              "sharding an enumerable store must keep the enumeration");

static_assert(a_store_with_for_each<tree_trivial_set_t>, "a transactional store walks its own members");
static_assert(a_store_with_for_each<locked_store<tree_trivial_set_t>>,
              "the lock wrapper forwards the enumeration its inner store offers");
static_assert(a_store_with_for_each<partitioned_store<tree_trivial_set_t>>,
              "the partitioned wrapper forwards the enumeration its inner store offers");

/** Both wrappers over the enumerable fixture, which is what the enumeration suites walk. */
using locked_enumerable_set_t = locked_store<enumerable_set_t>;
using partitioned_enumerable_set_t = partitioned_store<enumerable_set_t>;

/** One shared mutex over the whole collection, reached through the shape-naming aliases. */
using transactional_tracking_set_t = locked_set<tree_trivial_set_t>;
using transactional_tracking_map_t = locked_map<tree_trivial_map_t>;

/** Sharded over parts that each lock on their own, behind a mutex that fails the suite rather than
 *  wait on its own thread, so a refused commit that left a part locked cannot hang it. */
using solitary_locked_sharded_map_t = partitioned_map<locked_map<tree_trivial_map_t, solitary_mutex_t>>;

/** The shape-naming aliases wrap one class each, so what distinguishes them is which stores they
 *  accept: an alias taking every store would name its sibling's type and catch nothing. */
template <typename store_type_>
constexpr bool names_locked_set = requires { typename locked_set<store_type_>; };
template <typename store_type_>
constexpr bool names_locked_map = requires { typename locked_map<store_type_>; };
template <typename store_type_>
constexpr bool names_partitioned_set = requires { typename partitioned_set<store_type_>; };
template <typename store_type_>
constexpr bool names_partitioned_map = requires { typename partitioned_map<store_type_>; };

static_assert(names_locked_set<tree_trivial_set_t>, "the set alias takes a store of plain keys");
static_assert(names_locked_map<tree_trivial_map_t>, "the map alias takes a store of mappings");
static_assert(!names_locked_map<tree_trivial_set_t>, "the map alias must refuse a set-shaped store");
static_assert(!names_locked_set<tree_trivial_map_t>, "the set alias must refuse a map-shaped store");
static_assert(names_partitioned_set<tree_trivial_set_t>, "the set alias takes a store of plain keys");
static_assert(names_partitioned_map<tree_trivial_map_t>, "the map alias takes a store of mappings");
static_assert(!names_partitioned_map<tree_trivial_set_t>, "the map alias must refuse a set-shaped store");
static_assert(!names_partitioned_set<tree_trivial_map_t>, "the set alias must refuse a map-shaped store");

/*  A wrapper names itself @c store_t, which is what every engine calls its own self-alias, so one
 *  name means one thing whichever kind of store a generic caller is handed. */
static_assert(std::is_same<typename locked_store<tree_trivial_set_t>::store_t, locked_store<tree_trivial_set_t>>(),
              "a store names itself");
static_assert(
    std::is_same<typename partitioned_store<tree_trivial_set_t>::store_t, partitioned_store<tree_trivial_set_t>>(),
    "a store names itself");

#pragma endregion Type Aliases

#pragma region Surface Parity

/** The snapshot-isolated families, which carry the surfaces the monotonic ones never had. */
using snapshot_trivial_set_t = snapshot_avl_set<trivial_key_t, std::less<trivial_key_t>, std::allocator<trivial_key_t>>;
using snapshot_trivial_map_t =
    snapshot_avl_map<trivial_key_t, int, std::less<trivial_key_t>, std::allocator<mapping<trivial_key_t, int>>>;
using snapshot_hash_store_t =
    snapshot_hash_set<trivial_key_t, hash<trivial_key_t>, equal_to_t, std::allocator<std::byte>>;

/** Sharded and stamped, so sixteen partitions draw one snapshot and publish under one stamp. */
using sharded_snapshot_map_t = partitioned_store<snapshot_trivial_map_t>;

/** The mutex and the commit order with every shared word owned through ForkUnion's reference for
 *  this build, and every wait handed to its waiter, which no sanitizer sees into. */
using forkunion_mutex_t = spin_shared_mutex<fu::preferred_yield_t, fu::preferred_atomic_ref>;
using forkunion_order_t =
    basic_commit_order<16, 4, order_sharing_t::shared_k, fu::preferred_yield_t, fu::preferred_atomic_ref>;

static_assert(an_extended_atomic_ref<fu::preferred_atomic_ref<std::uint64_t>, std::uint64_t>,
              "a reference short of the concept would pass as a ForkUnion case over the fallback loops");
static_assert(an_extended_atomic_ref<fu::preferred_atomic_ref<std::uint32_t>, std::uint32_t>,
              "the mutex word is narrower than a stamp, and must reach the same verbs");

/** Sixteen stamped partitions locked, ordered and waited on through ForkUnion. */
using sharded_snapshot_map_forkunion_t =
    partitioned_map<snapshot_trivial_map_t, hash<trivial_key_t>, forkunion_mutex_t, 16, forkunion_order_t>;

/** Sharded and validating its reads, which is the level a recorded window has to be checked at. */
using serializable_trivial_map_t =
    serializable_avl_map<trivial_key_t, int, std::less<trivial_key_t>, std::allocator<mapping<trivial_key_t, int>>>;
using sharded_serializable_map_t = partitioned_store<serializable_trivial_map_t>;

/*  Every public surface of every shipped store, against every wrapper nesting.
 *
 *  One line per store: the fold names the surface, the wrapper and the store in the diagnostic, so
 *  a missing forward fails here rather than at whatever call site happened to want it. */
static_assert(every_wrapper_keeps_surfaces<tree_trivial_set_t>, "a wrapper must keep what its store offers");
static_assert(every_wrapper_keeps_surfaces<tree_trivial_map_t>, "a wrapper must keep what its store offers");
static_assert(every_wrapper_keeps_surfaces<monotonic_ranked_set_t>, "a wrapper must keep what its store offers");
static_assert(every_wrapper_keeps_surfaces<hash_store_t>, "a wrapper must keep what its store offers");
static_assert(every_wrapper_keeps_surfaces<enumerable_set_t>, "a wrapper must keep what its store offers");
static_assert(every_wrapper_keeps_surfaces<snapshot_trivial_set_t>, "a wrapper must keep what its store offers");
static_assert(every_wrapper_keeps_surfaces<snapshot_trivial_map_t>, "a wrapper must keep what its store offers");
static_assert(every_wrapper_keeps_surfaces<ranked_set_t>, "a wrapper must keep what its store offers");
static_assert(every_wrapper_keeps_surfaces<snapshot_hash_store_t>, "a wrapper must keep what its store offers");

/*  An invisible wrapper must not change what an outer wrapper concludes about isolation. */
static_assert(nesting_preserves_isolation<tree_trivial_set_t>, "a transparent wrapper decides nothing");
static_assert(nesting_preserves_isolation<snapshot_trivial_set_t>, "a transparent wrapper decides nothing");
static_assert(nesting_preserves_isolation<snapshot_trivial_map_t>, "a transparent wrapper decides nothing");
static_assert(nesting_preserves_isolation<ranked_set_t>, "a transparent wrapper decides nothing");

/*  Sharding a stamped store keeps its promise whole, and a wrapper between the two takes nothing
 *  from it. */
static_assert(partitioned_store<snapshot_trivial_map_t>::isolation_k == snapshot_trivial_map_t::isolation_k,
              "one order across partitions carries the inner store's isolation");
static_assert(partitioned_store<locked_store<snapshot_trivial_map_t>>::isolation_k ==
                  snapshot_trivial_map_t::isolation_k,
              "one order across partitions carries the inner store's isolation");

/*  A transaction must survive being stored, which a deleted move assignment takes away. */
static_assert(transaction_moves_as_a_value<locked_store<tree_trivial_set_t>>, "a transaction moves as a value");
static_assert(transaction_moves_as_a_value<partitioned_store<tree_trivial_set_t>>, "a transaction moves as a value");
static_assert(transaction_moves_as_a_value<partitioned_store<locked_store<snapshot_trivial_map_t>>>,
              "a transaction moves as a value");

/*  The wrappers stay in the concept's group, which also asks how a transaction moves. */
static_assert(an_optimistically_concurrent_store<locked_store<tree_trivial_set_t>>,
              "the lock wrapper stays in the group");
static_assert(an_optimistically_concurrent_store<partitioned_store<tree_trivial_set_t>>,
              "the partitioned wrapper stays in the group");
static_assert(an_optimistically_concurrent_store<partitioned_store<locked_store<snapshot_trivial_map_t>>>,
              "the nesting stays in the group");

#pragma endregion Surface Parity

#pragma region Suites

/** Walkers crossing a sharded map while an eraser churns it. */
static void test_walks_never_race_erasures() {
    check_sharded_walks_never_race_erasures<transactional_composite_map_t>();
    check_sharded_walks_never_race_erasures<standard_mutex_map_t>();
}

/** Range walks crossing a writer that empties and refills the span underneath them. */
static void test_range_walks_share_partitions() {
    check_sharded_range_walks_share_partitions<transactional_composite_map_t>();
    check_sharded_range_walks_share_partitions<standard_mutex_map_t>();
    check_sharded_lower_bound_probes_twice<transactional_composite_map_t>();
    check_sharded_lower_bound_probes_twice<standard_mutex_map_t>();
}

/** The same suites against @c std::shared_mutex, so the substituted lock stays exercised. */
static void test_standard_mutex_substitutes() {
    check_empty_container_operations<standard_mutex_set_t>();
    check_single_element_operations<standard_mutex_set_t>();
    check_sharded_stage_unwinds_on_partial_failure<standard_mutex_map_t>();
}

/** Concurrent transaction opens must never share a generation. */
static void test_distinct_generations() {
    check_concurrent_transactions_get_distinct_generations<tree_trivial_map_t>();
    check_concurrent_transactions_get_distinct_generations<tree_trivial_set_t>();
}

/** A refused stage must leave no partition holding an unpublishable reservation. */
static void test_stage_unwinds_on_partial_failure() {
    check_sharded_stage_unwinds_on_partial_failure<transactional_trivial_map_t>();
    check_sharded_stage_unwinds_on_partial_failure<sharded_refusing_map_t>();
}

/**
 *  @brief What a commit spanning partitions looks like to a reader, at both shard-set levels.
 *
 *  A stamped part keeps its promise whole through the sharding, and a part without a stamp is
 *  capped at @c read_committed_k, so the same walk must tear against one and never the other.
 */
static void test_commit_spans_partitions() {
    check_commit_spans_partitions_matches_isolation<transactional_trivial_map_t>();
    check_commit_spans_partitions_matches_isolation<sharded_snapshot_map_t>();
}

/** A group over partitioned stores in no shared order, with and without stamps of their own. */
static void test_group_across_orders_commits_whole() {
    check_group_across_orders_commits_whole<transactional_trivial_map_t, transactional_trivial_map_t>();
    check_group_across_orders_commits_whole<sharded_snapshot_map_t, transactional_trivial_map_t>();
}

/**
 *  @brief Both sides of whether a sharded window read is validated at commit.
 *
 *  The snapshot store records no reads, so a key landing in a window it walked cannot refuse it;
 *  the serializable one records the window and must. One walk, one key, two opposite answers.
 */
static void test_window_read_is_validated() {
    check_sharded_window_read_is_validated<sharded_snapshot_map_t>();
    check_sharded_window_read_is_validated<sharded_serializable_map_t>();
}

/**
 *  @brief A watch on an absent key survives a rollback here as it does on an unsharded store.
 *
 *  Registered for the sharded stores now that a rollback keeps its partition marks; without them
 *  the retry had nothing to stage and the watch went with the writes.
 */
static void test_absent_watch_survives_rollback() {
    check_absent_watch_survives_rollback<transactional_trivial_map_t>();
    check_absent_watch_survives_rollback<transactional_composite_map_t>();
}

/** Tests operations on empty container don't crash */
static void test_empty_container_operations() {
    check_empty_container_operations<transactional_trivial_set_t>();
    check_empty_container_operations<transactional_tracking_set_t>();
    check_empty_container_operations<transactional_composite_set_t>();
    check_empty_container_operations<transactional_trivial_map_t>();
    check_empty_container_operations<transactional_tracking_map_t>();
    check_empty_container_operations<transactional_composite_map_t>();
}

/** Tests operations on single-element container */
static void test_single_element_operations() {
    check_single_element_operations<transactional_trivial_set_t>();
    check_single_element_operations<transactional_tracking_set_t>();
    check_single_element_operations<transactional_composite_set_t>();
    check_single_element_operations<transactional_trivial_map_t>();
    check_single_element_operations<transactional_tracking_map_t>();
    check_single_element_operations<transactional_composite_map_t>();
}

/** Tests insertion patterns (ascending, descending, random) for all AVL containers */
static void test_insertion_patterns() {
    check_basic_insertion_patterns<transactional_trivial_set_t>();
    check_basic_insertion_patterns<transactional_tracking_set_t>();
    check_basic_insertion_patterns<transactional_composite_set_t>();
    check_basic_insertion_patterns<transactional_trivial_map_t>();
    check_basic_insertion_patterns<transactional_tracking_map_t>();
    check_basic_insertion_patterns<transactional_composite_map_t>();
}

/** Tests bulk insertion from iterators for all AVL containers */
static void test_bulk_insertion_iterators() {
    check_bulk_insertion_from_iterators<transactional_trivial_set_t>();
    check_bulk_insertion_from_iterators<transactional_tracking_set_t>();
    check_bulk_insertion_from_iterators<transactional_composite_set_t>();
    check_bulk_insertion_from_iterators<transactional_trivial_map_t>();
    check_bulk_insertion_from_iterators<transactional_tracking_map_t>();
    check_bulk_insertion_from_iterators<transactional_composite_map_t>();
}

/** Tests bulk upsert correctly overwrites duplicate keys */
static void test_bulk_upsert_with_duplicate_pairs() {
    check_bulk_upsert_with_duplicates<transactional_trivial_map_t>();
    check_bulk_upsert_with_duplicates<transactional_tracking_map_t>();
}

/** Tests range queries on committed HEAD state */
static void test_range_query_head_state() {
    check_range_query_head_state<transactional_trivial_set_t>();
    check_range_query_head_state<transactional_tracking_set_t>();
    check_range_query_head_state<transactional_composite_set_t>();
    check_range_query_head_state<transactional_trivial_map_t>();
    check_range_query_head_state<transactional_tracking_map_t>();
    check_range_query_head_state<transactional_composite_map_t>();
}

/** Tests erase_range on committed HEAD state */
static void test_erase_range_head_state() {
    check_erase_range_head_state<transactional_trivial_set_t>();
    check_erase_range_head_state<transactional_tracking_set_t>();
    check_erase_range_head_state<transactional_composite_set_t>();
    check_erase_range_head_state<transactional_trivial_map_t>();
    check_erase_range_head_state<transactional_tracking_map_t>();
    check_erase_range_head_state<transactional_composite_map_t>();
}

/** Tests heterogeneous lookup for composite and heavy key types */
static void test_heterogeneous_lookups() {
    check_heterogeneous_composite_find<transactional_composite_set_t>();
    check_heterogeneous_composite_find<transactional_composite_map_t>();
}

static void test_empty_transaction_commit() {
    check_empty_transaction_commit<transactional_trivial_set_t>();
    check_empty_transaction_commit<transactional_tracking_set_t>();
    check_empty_transaction_commit<transactional_composite_set_t>();
    check_empty_transaction_commit<transactional_trivial_map_t>();
    check_empty_transaction_commit<transactional_tracking_map_t>();
    check_empty_transaction_commit<transactional_composite_map_t>();
}

static void test_no_dirty_reads_multi_key() {
    check_no_dirty_reads_multi_key<transactional_trivial_map_t>();
    check_no_dirty_reads_multi_key<transactional_tracking_map_t>();
    check_no_dirty_reads_multi_key<transactional_composite_map_t>();
}

static void test_new_transaction_sees_nothing_staged() {
    check_new_transaction_sees_nothing_staged<transactional_trivial_set_t>();
    check_new_transaction_sees_nothing_staged<transactional_tracking_set_t>();
    check_new_transaction_sees_nothing_staged<transactional_composite_set_t>();
    check_new_transaction_sees_nothing_staged<transactional_trivial_map_t>();
    check_new_transaction_sees_nothing_staged<transactional_tracking_map_t>();
    check_new_transaction_sees_nothing_staged<transactional_composite_map_t>();
}

static void test_committed_immediately_visible() {
    check_committed_immediately_visible<transactional_trivial_map_t>();
    check_committed_immediately_visible<transactional_tracking_map_t>();
    check_committed_immediately_visible<transactional_composite_map_t>();
}

static void test_multi_key_atomicity_10_keys() {
    check_multi_key_atomicity_10_keys<transactional_trivial_map_t>();
    check_multi_key_atomicity_10_keys<transactional_tracking_map_t>();
    check_multi_key_atomicity_10_keys<transactional_composite_map_t>();
}

static void test_rollback_makes_all_invisible() {
    check_rollback_makes_all_invisible<transactional_trivial_map_t>();
    check_rollback_makes_all_invisible<transactional_tracking_map_t>();
    check_rollback_makes_all_invisible<transactional_composite_map_t>();
}

static void test_range_query_sees_atomic_boundaries() {
    check_range_query_sees_atomic_boundaries<transactional_trivial_set_t>();
    check_range_query_sees_atomic_boundaries<transactional_tracking_set_t>();
    check_range_query_sees_atomic_boundaries<transactional_composite_set_t>();
}

static void test_fractured_read_prevention() {
    check_fractured_read_prevention<transactional_trivial_map_t>();
    check_fractured_read_prevention<transactional_tracking_map_t>();
    check_fractured_read_prevention<transactional_composite_map_t>();
}

static void test_sequential_updates_never_regress() {
    check_sequential_updates_never_regress<transactional_trivial_map_t>();
    check_sequential_updates_never_regress<transactional_tracking_map_t>();
}

/** Ordering of mapped values is only meaningful where they are numbers, so @c int maps only. */
static void test_transaction_commits_maintain_order() {
    check_transaction_commits_maintain_order<transactional_trivial_map_t>();
    check_transaction_commits_maintain_order<transactional_tracking_map_t>();
}

static void test_concurrent_transactions_on_same_key() {
    check_concurrent_transactions_on_same_key<transactional_trivial_map_t>();
    check_concurrent_transactions_on_same_key<transactional_tracking_map_t>();
    check_concurrent_transactions_on_same_key<transactional_composite_map_t>();
}

static void test_multi_key_conflict_any_key_fails() {
    check_multi_key_conflict_any_key_fails<transactional_trivial_map_t>();
    check_multi_key_conflict_any_key_fails<transactional_tracking_map_t>();
    check_multi_key_conflict_any_key_fails<transactional_composite_map_t>();
}

static void test_watch_detects_external_direct_modification() {
    check_watch_detects_external_direct_modification<transactional_trivial_map_t>();
    check_watch_detects_external_direct_modification<transactional_tracking_map_t>();
    check_watch_detects_external_direct_modification<transactional_composite_map_t>();
}

static void test_watch_detects_staged_invisible_writes() {
    check_watch_detects_staged_invisible_writes<transactional_trivial_map_t>();
    check_watch_detects_staged_invisible_writes<transactional_tracking_map_t>();
    check_watch_detects_staged_invisible_writes<transactional_composite_map_t>();
}

static void test_watch_detects_staged_writes_of_older_generation() {
    check_watch_detects_staged_writes_of_older_generation<transactional_trivial_map_t>();
    check_watch_detects_staged_writes_of_older_generation<transactional_tracking_map_t>();
    check_watch_detects_staged_writes_of_older_generation<transactional_composite_map_t>();
}

static void test_disjoint_keys_both_succeed() {
    check_disjoint_keys_both_succeed<transactional_trivial_map_t>();
    check_disjoint_keys_both_succeed<transactional_tracking_map_t>();
    check_disjoint_keys_both_succeed<transactional_composite_map_t>();
}

static void test_lost_update_matches_isolation() {
    check_lost_update_matches_isolation<transactional_trivial_map_t>();
    check_lost_update_matches_isolation<transactional_tracking_map_t>();
    check_lost_update_matches_isolation<transactional_composite_map_t>();
}

static void test_write_skew_matches_isolation() {
    check_write_skew_matches_isolation<transactional_trivial_map_t>();
    check_write_skew_matches_isolation<transactional_tracking_map_t>();
}

static void test_read_conflict_matches_isolation() {
    check_read_conflict_matches_isolation<transactional_trivial_map_t>();
    check_read_conflict_matches_isolation<transactional_tracking_map_t>();
}

static void test_repeated_read_matches_isolation() {
    check_repeated_read_matches_isolation<transactional_trivial_map_t>();
    check_repeated_read_matches_isolation<transactional_tracking_map_t>();
    check_repeated_read_matches_isolation<transactional_composite_map_t>();
}

static void test_repeated_range_matches_isolation() {
    check_repeated_range_matches_isolation<transactional_trivial_set_t>();
    check_repeated_range_matches_isolation<transactional_tracking_set_t>();
    check_repeated_range_matches_isolation<transactional_composite_set_t>();
    check_repeated_range_matches_isolation<transactional_trivial_map_t>();
    check_repeated_range_matches_isolation<transactional_tracking_map_t>();
    check_repeated_range_matches_isolation<transactional_composite_map_t>();
}

static void test_delete_visibility() {
    check_delete_visibility<transactional_trivial_set_t>();
    check_delete_visibility<transactional_tracking_set_t>();
    check_delete_visibility<transactional_composite_set_t>();
}

static void test_reset_clears_transaction_state() {
    check_reset_clears_transaction_state<transactional_trivial_map_t>();
    check_reset_clears_transaction_state<transactional_tracking_map_t>();
    check_reset_clears_transaction_state<transactional_composite_map_t>();
}

static void test_stateful_comparator_is_consulted() { check_stateful_comparator_is_consulted<self_tracking_set_t>(); }

static void test_group_commits_participants_together() {
    check_group_commits_participants_together<transactional_trivial_map_t>();
    check_group_commits_participants_together<transactional_composite_map_t>();
}

static void test_group_unwinds_every_participant_on_conflict() {
    check_group_unwinds_every_participant_on_conflict<transactional_trivial_map_t>();
    check_group_unwinds_every_participant_on_conflict<transactional_composite_map_t>();
}

static void test_find_does_not_watch() {
    check_find_does_not_watch<transactional_trivial_map_t>();
    check_find_does_not_watch<transactional_composite_map_t>();
}

#pragma endregion Suites

#pragma region Forwarded Surface

/**
 *  @brief A strict insert through a wrapper refuses an occupied key with the bare store's status.
 *
 *  The status is read off the bare store rather than spelled out, so the suite stays true whichever
 *  refusal a store family picks - what is under test is that the wrapper hands the same one back.
 */
template <typename wrapper_type_, typename inner_type_>
static void check_forwarded_strict_insert() {

    using member_t = typename wrapper_type_::value_type;

    auto [bare, bare_status] = inner_type_::make();
    if (!expect_equal(bare_status, success_k, "the store under test must build")) return;
    expect_equal(bare.upsert(trivial_id_to_member<member_t>(7)), success_k);
    status_t const bare_refusal = bare.insert(trivial_id_to_member<member_t>(7));
    expect_equal(bare_refusal, status_t::key_already_exists_k);

    auto [wrapped, wrapped_status] = wrapper_type_::make();
    if (!expect_equal(wrapped_status, success_k, "the store under test must build")) return;
    expect_equal(wrapped.upsert(trivial_id_to_member<member_t>(7)), success_k);
    expect_equal(wrapped.insert(trivial_id_to_member<member_t>(7)), bare_refusal);
    expect_equal(wrapped.size(), 1u);
    expect_equal(wrapped.insert(trivial_id_to_member<member_t>(8)), success_k);
    expect_equal(wrapped.size(), 2u);

    // The same refusal staged rather than published, which is the level a binding reaches for.
    auto [bare_writer, bare_writer_status] = bare.transaction();
    if (!expect_equal(bare_writer_status, success_k, "the bare store must open a transaction")) return;
    status_t const bare_staged_refusal = bare_writer.insert(trivial_id_to_member<member_t>(7));
    expect_equal(bare_staged_refusal, status_t::key_already_exists_k);

    auto [wrapped_writer, wrapped_writer_status] = wrapped.transaction();
    if (!expect_equal(wrapped_writer_status, success_k, "the wrapped store must open a transaction")) return;
    expect_equal(wrapped_writer.insert(trivial_id_to_member<member_t>(7)), bare_staged_refusal);
    expect_equal(wrapped_writer.insert(trivial_id_to_member<member_t>(9)), success_k);
    expect_equal(wrapped_writer.stage(), success_k);
    expect_equal(wrapped_writer.commit(), success_k);
    expect_equal(wrapped.size(), 3u);
}

/** A strict update through a wrapper must refuse an absent key with the bare store's status. */
template <typename wrapper_type_, typename inner_type_>
static void check_forwarded_strict_update() {

    using member_t = typename wrapper_type_::value_type;

    auto [bare, bare_status] = inner_type_::make();
    if (!expect_equal(bare_status, success_k, "the store under test must build")) return;
    status_t const bare_refusal = bare.update(trivial_id_to_member<member_t>(3));
    expect_equal(bare_refusal, status_t::key_not_found_k);

    auto [wrapped, wrapped_status] = wrapper_type_::make();
    if (!expect_equal(wrapped_status, success_k, "the store under test must build")) return;
    expect_equal(wrapped.update(trivial_id_to_member<member_t>(3)), bare_refusal);
    expect_equal(wrapped.size(), 0u);

    expect_equal(wrapped.upsert(trivial_id_to_member<member_t>(3)), success_k);
    expect_equal(wrapped.update(trivial_id_to_member<member_t>(3)), success_k);
    expect_equal(wrapped.size(), 1u);

    auto [writer, writer_status] = wrapped.transaction();
    if (!expect_equal(writer_status, success_k, "the wrapped store must open a transaction")) return;
    expect_equal(writer.update(trivial_id_to_member<member_t>(4)), status_t::key_not_found_k);
    expect_equal(writer.update(trivial_id_to_member<member_t>(3)), success_k);
}

/** Ordinals through a wrapper must name the same elements the merged order does. */
template <typename wrapper_type_>
static void check_forwarded_order_statistics(std::size_t count = 64) {

    using member_t = typename wrapper_type_::value_type;

    auto [container, status] = wrapper_type_::make();
    if (!expect_equal(status, success_k, "the store under test must build")) return;
    for (std::size_t identifier = 0; identifier != count; ++identifier)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier)), success_k);

    for (std::size_t identifier = 0; identifier != count; ++identifier) {
        member_t selected {};
        bool selected_one = false;
        expect_equal(container.select(
                         identifier,
                         [&](member_t const &member) noexcept {
                             selected = member;
                             selected_one = true;
                         },
                         []() noexcept {}),
                     success_k);
        expect_true(selected_one, "every ordinal below the size must name an element");
        expect_true(selected == trivial_id_to_key<member_t>(identifier));

        std::size_t position = count;
        expect_equal(container.rank(
                         trivial_id_to_key<member_t>(identifier), [&](std::size_t found) noexcept { position = found; },
                         []() noexcept {}),
                     success_k);
        expect_equal(position, identifier);
    }

    bool missed = false;
    expect_equal(
        container.select(count, [](member_t const &) noexcept {}, [&]() noexcept { missed = true; }), success_k);
    expect_true(missed, "an ordinal at the size must find nothing");

    missed = false;
    expect_equal(
        container.rank(
            trivial_id_to_key<member_t>(count + 1), [](std::size_t) noexcept {}, [&]() noexcept { missed = true; }),
        success_k);
    expect_true(missed, "a key that is not there has no rank");
}

/** A sweep through a wrapper must answer with a count and leave every survivor readable. */
template <typename wrapper_type_>
static void check_forwarded_vacuum(std::size_t count = 32) {

    using member_t = typename wrapper_type_::value_type;

    auto [container, status] = wrapper_type_::make();
    if (!expect_equal(status, success_k, "the store under test must build")) return;
    for (std::size_t identifier = 0; identifier != count; ++identifier)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier)), success_k);
    for (std::size_t identifier = 0; identifier < count; identifier += 2)
        expect_equal(container.erase(trivial_id_to_key<member_t>(identifier)), success_k);

    expect_equal(container.vacuum().status(), success_k, "a sweep that cannot refuse must still answer with a count");
    expect_equal(container.size(), count / 2);
    for (std::size_t identifier = 1; identifier < count; identifier += 2) {
        expect_equal(container.contains(trivial_id_to_key<member_t>(identifier)), true);
    }
    for (std::size_t identifier = 0; identifier < count; identifier += 2) {
        expect_equal(container.contains(trivial_id_to_key<member_t>(identifier)), false);
    }
}

/** A windowed sweep must reclaim its window and leave the rest of the keyspace readable. */
template <typename wrapper_type_>
static void check_forwarded_windowed_vacuum(std::size_t count = 32) {

    using member_t = typename wrapper_type_::value_type;

    auto [container, status] = wrapper_type_::make();
    if (!expect_equal(status, success_k, "the store under test must build")) return;
    for (std::size_t identifier = 0; identifier != count; ++identifier)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier)), success_k);
    for (std::size_t identifier = 0; identifier != count; ++identifier)
        expect_equal(container.erase(trivial_id_to_key<member_t>(identifier)), success_k);

    expect_equal(container.vacuum(trivial_id_to_key<member_t>(0), trivial_id_to_key<member_t>(count / 2)).status(),
                 success_k, "a windowed sweep must answer with a count");
    expect_equal(container.size(), 0u);
}

/** A range rewrite through a wrapper must touch the window and nothing beside it. */
template <typename wrapper_type_>
static void check_forwarded_update_range(std::size_t count = 32) {

    using member_t = typename wrapper_type_::value_type;
    using key_t = typename member_t::key_type;
    using mapped_t = typename member_t::mapped_type;

    auto [container, status] = wrapper_type_::make();
    if (!expect_equal(status, success_k, "the store under test must build")) return;
    for (std::size_t identifier = 0; identifier != count; ++identifier)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier, identifier)), success_k);

    std::size_t const window_begin = count / 4;
    std::size_t const window_end = count / 2;
    expect_equal(container.update_range(
                     trivial_id_to_key<member_t>(window_begin), trivial_id_to_key<member_t>(window_end),
                     [](key_t const &, mapped_t &mapped) noexcept { mapped = static_cast<mapped_t>(mapped + 100); }),
                 success_k);

    for (std::size_t identifier = 0; identifier != count; ++identifier) {
        std::size_t const bonus = identifier >= window_begin && identifier < window_end ? 100 : 0;
        std::size_t observed = count + 1000;
        expect_equal(container.find(
                         trivial_id_to_key<member_t>(identifier),
                         [&](member_t const &member) noexcept { observed = static_cast<std::size_t>(member.mapped); },
                         []() noexcept {}),
                     success_k);
        expect_equal(observed, identifier + bonus);
    }
}

/** A wrapper names the least member of the whole store, not of one partition. */
template <typename wrapper_type_>
static void check_forwarded_smallest(std::size_t count = 64) {

    using member_t = typename wrapper_type_::value_type;

    auto [container, status] = wrapper_type_::make();
    if (!expect_equal(status, success_k, "the store under test must build")) return;

    bool empty_answered = false;
    expect_equal(container.smallest(no_op_t {}, [&]() noexcept { empty_answered = true; }), success_k);
    expect_true(empty_answered, "an empty store reports its emptiness rather than a member");

    // Inserted back to front, so a wrapper answering from insertion order rather than key order fails.
    for (std::size_t identifier = count; identifier != 0; --identifier)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier)), success_k);

    trivial_id_t least = 0;
    expect_equal(container.smallest([&](member_t const &member) noexcept { least = member.unique_id; }), success_k);
    expect_equal(least, trivial_id_t {1});
}

/** Popping the least member removes exactly it, and drains the store in ascending order. */
template <typename wrapper_type_>
static void check_forwarded_pop_smallest(std::size_t count = 64) {

    using member_t = typename wrapper_type_::value_type;

    auto [container, status] = wrapper_type_::make();
    if (!expect_equal(status, success_k, "the store under test must build")) return;

    bool empty_answered = false;
    expect_equal(container.pop_smallest(no_op_t {}, [&]() noexcept { empty_answered = true; }),
                 status_t::key_not_found_k);
    expect_true(empty_answered, "an empty store refuses rather than handing over a member");

    for (std::size_t identifier = count; identifier != 0; --identifier)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier)), success_k);

    for (std::size_t expected_id = 1; expected_id <= count; ++expected_id) {
        trivial_id_t popped = 0;
        expect_equal(container.pop_smallest([&](member_t const &member) noexcept { popped = member.unique_id; }),
                     success_k);
        expect_equal(popped, static_cast<trivial_id_t>(expected_id));
        expect_equal(container.contains(trivial_id_to_key<member_t>(expected_id)), false);
        expect_equal(container.size(), count - expected_id);
    }
    expect_equal(container.pop_smallest(), status_t::key_not_found_k);
}

/** The open-ended erasures must each take their own half of the keyspace and no more. */
template <typename wrapper_type_>
static void check_forwarded_open_ended_erase(std::size_t count = 32) {

    using member_t = typename wrapper_type_::value_type;

    auto [container, status] = wrapper_type_::make();
    if (!expect_equal(status, success_k, "the store under test must build")) return;
    for (std::size_t identifier = 0; identifier != count; ++identifier)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier)), success_k);

    std::size_t erased = 0;
    expect_equal(
        container.erase_from(trivial_id_to_key<member_t>(count / 2), [&](member_t const &) noexcept { ++erased; }),
        success_k);
    expect_equal(erased, count - count / 2);
    expect_equal(container.size(), count / 2);
    expect_equal(container.contains(trivial_id_to_key<member_t>(count / 2 - 1)), true);
    expect_equal(container.contains(trivial_id_to_key<member_t>(count / 2)), false);

    erased = 0;
    expect_equal(
        container.erase_up_to(trivial_id_to_key<member_t>(count / 4), [&](member_t const &) noexcept { ++erased; }),
        success_k);
    expect_equal(erased, count / 4);
    expect_equal(container.size(), count / 2 - count / 4);
    expect_equal(container.contains(trivial_id_to_key<member_t>(0)), false);
    expect_equal(container.contains(trivial_id_to_key<member_t>(count / 4)), true);
}

/** An enumeration through a wrapper must visit every member exactly once. */
template <typename wrapper_type_>
static void check_forwarded_for_each(std::size_t count = 200) {

    using member_t = typename wrapper_type_::value_type;

    auto [container, status] = wrapper_type_::make();
    if (!expect_equal(status, success_k, "the store under test must build")) return;
    for (std::size_t identifier = 0; identifier != count; ++identifier)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier)), success_k);

    std::vector<std::size_t> visits(count, 0);
    std::size_t total = 0;
    expect_equal(container.for_each([&](member_t const &member) noexcept {
        ++total;
        std::size_t const identifier = static_cast<std::size_t>(member.unique_id);
        if (identifier < visits.size()) ++visits[identifier];
    }),
                 success_k);

    expect_equal(total, count);
    for (std::size_t identifier = 0; identifier != count; ++identifier) expect_equal(visits[identifier], 1u);

    expect_equal(container.erase(trivial_id_to_key<member_t>(count / 2)), success_k);
    total = 0;
    expect_equal(container.for_each([&](member_t const &) noexcept { ++total; }), success_k);
    expect_equal(total, count - 1);
}

/**
 *  @brief A transaction has to survive being stored, moved and rearranged inside a container.
 *
 *  A defaulted move assignment over a reference member is silently deleted, which no declaration
 *  reports and no bare store ever hit, so the wrappers were the only ones that failed - and only at
 *  the call site that tried to rearrange one.
 */
template <typename wrapper_type_>
static void check_forwarded_transaction_moves_as_a_value() {

    using member_t = typename wrapper_type_::value_type;
    using transaction_t = typename wrapper_type_::transaction_t;

    auto [store, store_status] = wrapper_type_::make();
    if (!expect_equal(store_status, success_k, "the store under test must build")) return;

    basic_vector<transaction_t> writers;
    expect_equal(writers.reserve(2), success_k);
    for (std::size_t opened = 0; opened != 2; ++opened) {
        auto [writer, writer_status] = store.transaction();
        if (!expect_equal(writer_status, success_k, "the wrapped store must open a transaction")) return;
        expect_equal(writers.push_back(std::move(writer)), success_k);
    }
    if (!expect_equal(writers.size(), 2u)) return;

    // The swap is the whole point: it is three move assignments, and a deleted one refuses here.
    auto const first_generation = writers[0].generation();
    auto const second_generation = writers[1].generation();
    transaction_t held = std::move(writers[0]);
    writers[0] = std::move(writers[1]);
    writers[1] = std::move(held);
    expect_equal(writers[0].generation(), second_generation);
    expect_equal(writers[1].generation(), first_generation);

    // And a transaction that travelled still reaches the store it was opened on.
    expect_equal(writers[0].upsert(trivial_id_to_member<member_t>(11)), success_k);
    expect_equal(writers[0].stage(), success_k);
    expect_equal(writers[0].commit(), success_k);
    expect_equal(store.size(), 1u);
    expect_equal(writers[1].upsert(trivial_id_to_member<member_t>(12)), success_k);
    expect_equal(writers[1].reset(), success_k);
}

/** Every member equal to a key, which one partition owns outright and one lock covers. */
template <typename wrapper_type_>
static void check_forwarded_equal_range() {

    using member_t = typename wrapper_type_::value_type;

    auto [store, store_status] = wrapper_type_::make();
    if (!expect_equal(store_status, success_k, "the store under test must build")) return;
    for (std::size_t identifier = 0; identifier != 8; ++identifier)
        expect_equal(store.upsert(trivial_id_to_member<member_t>(identifier)), success_k);

    std::size_t matched = 0;
    expect_equal(store.equal_range(trivial_id_to_key<member_t>(3), [&](member_t const &) noexcept { ++matched; }),
                 success_k);
    expect_equal(matched, 1u);

    matched = 0;
    expect_equal(store.equal_range(trivial_id_to_key<member_t>(99), [&](member_t const &) noexcept { ++matched; }),
                 success_k);
    expect_equal(matched, 0u);

    auto [writer, writer_status] = store.transaction();
    if (!expect_equal(writer_status, success_k, "the wrapped store must open a transaction")) return;
    matched = 0;
    expect_equal(writer.equal_range(trivial_id_to_key<member_t>(3), [&](member_t const &) noexcept { ++matched; }),
                 success_k);
    expect_equal(matched, 1u);
}

/** An erase through a wrapper must take whatever the inner store compares against. A composite key
 *  is looked up by its identifier alone, which a wrapper narrowed to @c identifier_t refuses before
 *  the store is ever asked. */
template <typename wrapper_type_>
static void check_forwarded_heterogeneous_erase() {

    using member_t = typename wrapper_type_::value_type;

    auto [store, status] = wrapper_type_::make();
    if (!expect_equal(status, success_k, "the store under test must build")) return;
    for (std::size_t identifier = 0; identifier != 6; ++identifier)
        expect_equal(store.upsert(trivial_id_to_member<member_t>(identifier)), success_k);

    std::size_t removed = 0;
    expect_equal(store.erase(static_cast<trivial_id_t>(2), [&](member_t const &) noexcept { ++removed; }), success_k);
    expect_equal(removed, 1u);
    expect_equal(store.size(), 5u);
    expect_equal(store.contains(static_cast<trivial_id_t>(2)), false);

    std::size_t missed = 0;
    expect_equal(store.erase(
                     static_cast<trivial_id_t>(2), [](member_t const &) noexcept {}, [&]() noexcept { ++missed; }),
                 status_t::key_not_found_k);
    expect_equal(missed, 1u);
}

/** What a transaction has staged, and the walks that show it, must survive both wrappers. */
template <typename wrapper_type_>
static void check_forwarded_transaction_staged_surface() {

    using member_t = typename wrapper_type_::value_type;

    auto [store, store_status] = wrapper_type_::make();
    if (!expect_equal(store_status, success_k, "the store under test must build")) return;
    expect_equal(store.upsert(trivial_id_to_member<member_t>(1)), success_k);

    auto [writer, writer_status] = store.transaction();
    if (!expect_equal(writer_status, success_k, "the wrapped store must open a transaction")) return;
    expect_true(!writer.has_changes());
    expect_equal(writer.changes_count(), 0u);

    expect_equal(writer.reserve(4), success_k);
    expect_equal(writer.insert_if_missing(trivial_id_to_member<member_t>(2)), success_k);
    expect_equal(writer.insert_if_missing(trivial_id_to_member<member_t>(1)), success_k);
    expect_true(writer.has_changes());
    expect_equal(writer.changes_count(), 1u);

    std::size_t walked = 0;
    expect_equal(writer.for_each([&](member_t const &) noexcept { ++walked; }), success_k);
    expect_equal(walked, 2u);

    std::size_t within = 0;
    expect_equal(writer.range(trivial_id_to_key<member_t>(0), trivial_id_to_key<member_t>(2),
                              [&](member_t const &) noexcept { ++within; }),
                 success_k);
    expect_equal(within, 1u);

    expect_equal(writer.stage(), success_k);
    expect_equal(writer.commit(), success_k);
    expect_equal(store.size(), 2u);
}

/**
 *  @brief The version bookkeeping a snapshot store keeps must be readable through both wrappers.
 *
 *  A reader is held open across the overwrite, because a superseded version nothing is reading is
 *  reclaimed where it stands: with no snapshot pinned there is no history to count, and an exact
 *  count taken then would pass a store that keeps none.
 */
template <typename wrapper_type_>
static void check_forwarded_version_bookkeeping(std::size_t count = 4) {

    using member_t = typename wrapper_type_::value_type;
    using transaction_t = typename wrapper_type_::transaction_t;

    auto [store, store_status] = wrapper_type_::make();
    if (!expect_equal(store_status, success_k, "the store under test must build")) return;
    for (std::size_t identifier = 0; identifier != count; ++identifier)
        expect_equal(store.upsert(trivial_id_to_member<member_t>(identifier)), success_k);

    // One version per key, and the overwrite below adds the only second one.
    auto [reader, reader_status] = store.transaction();
    if (!expect_equal(reader_status, success_k, "a reader must open to pin the version the overwrite supersedes"))
        return;
    auto const pinned_mark = store.low_water_mark();
    expect_equal(store.upsert(trivial_id_to_member<member_t>(0)), success_k);

    expect_equal(store.versions_count(), count + 1);
    expect_equal(store.versions_count(trivial_id_to_key<member_t>(0)), 2u);
    expect_equal(store.low_water_mark(), pinned_mark, "an open snapshot holds the mark a sweep prunes to");

    // A sweep cannot take what the reader still holds, and must take it once the reader lets go.
    [[maybe_unused]] status_t const held = store.vacuum().status();
    expect_equal(store.versions_count(), count + 1, "a sweep must keep what an open snapshot still reads");
    {
        transaction_t closing = std::move(reader);
        expect_equal(closing.reset(), success_k);
    }
    expect_true(store.low_water_mark() > pinned_mark, "the mark must move once nothing holds it down");

    [[maybe_unused]] status_t const reclaimed = store.vacuum().status();
    expect_equal(store.versions_count(), count, "a sweep must take the version nothing reads any more");
    expect_equal(store.versions_count(trivial_id_to_key<member_t>(0)), 1u);
    expect_equal(store.size(), count);
}

#pragma endregion Forwarded Surface

static void test_forwarded_surface_strict_insert() {
    check_forwarded_strict_insert<locked_store<tree_trivial_set_t>, tree_trivial_set_t>();
    check_forwarded_strict_insert<partitioned_store<tree_trivial_set_t>, tree_trivial_set_t>();
    check_forwarded_strict_insert<locked_store<tree_trivial_map_t>, tree_trivial_map_t>();
    check_forwarded_strict_insert<partitioned_store<tree_trivial_map_t>, tree_trivial_map_t>();
    check_forwarded_strict_insert<locked_store<hash_store_t>, hash_store_t>();
    check_forwarded_strict_insert<partitioned_store<hash_store_t>, hash_store_t>();
}

static void test_forwarded_surface_strict_update() {
    check_forwarded_strict_update<locked_store<tree_trivial_set_t>, tree_trivial_set_t>();
    check_forwarded_strict_update<partitioned_store<tree_trivial_set_t>, tree_trivial_set_t>();
    check_forwarded_strict_update<locked_store<hash_store_t>, hash_store_t>();
    check_forwarded_strict_update<partitioned_store<hash_store_t>, hash_store_t>();
}

static void test_forwarded_surface_order_statistics() {
    check_forwarded_order_statistics<locked_store<ranked_set_t>>();
    check_forwarded_order_statistics<partitioned_store<ranked_set_t>>();
}

static void test_forwarded_surface_vacuum() {
    check_forwarded_vacuum<locked_store<tree_trivial_set_t>>();
    check_forwarded_vacuum<partitioned_store<tree_trivial_set_t>>();
    check_forwarded_vacuum<locked_store<hash_store_t>>();
    check_forwarded_vacuum<partitioned_store<hash_store_t>>();
    check_forwarded_windowed_vacuum<locked_store<tree_trivial_set_t>>();
    check_forwarded_windowed_vacuum<partitioned_store<tree_trivial_set_t>>();
}

static void test_forwarded_surface_update_range() {
    check_forwarded_update_range<locked_store<tree_trivial_map_t>>();
    check_forwarded_update_range<partitioned_store<tree_trivial_map_t>>();
}

static void test_forwarded_surface_open_ended_erase() {
    check_forwarded_open_ended_erase<locked_store<tree_trivial_set_t>>();
    check_forwarded_open_ended_erase<partitioned_store<tree_trivial_set_t>>();
}

static void test_forwarded_surface_smallest() {
    check_forwarded_smallest<locked_store<tree_trivial_set_t>>();
    check_forwarded_smallest<partitioned_store<tree_trivial_set_t>>();
    check_forwarded_smallest<partitioned_store<locked_store<tree_trivial_set_t>>>();
}

static void test_forwarded_surface_pop_smallest() {
    check_forwarded_pop_smallest<locked_store<tree_trivial_set_t>>();
    check_forwarded_pop_smallest<partitioned_store<tree_trivial_set_t>>();
    check_forwarded_pop_smallest<partitioned_store<locked_store<tree_trivial_set_t>>>();
}

static void test_forwarded_surface_for_each() {
    check_forwarded_for_each<locked_enumerable_set_t>();
    check_forwarded_for_each<partitioned_enumerable_set_t>();
}

/** A transaction must survive being stored in a container and rearranged inside it. */
static void test_forwarded_surface_transaction_moves_as_a_value() {
    check_forwarded_transaction_moves_as_a_value<tree_trivial_set_t>();
    check_forwarded_transaction_moves_as_a_value<locked_store<tree_trivial_set_t>>();
    check_forwarded_transaction_moves_as_a_value<partitioned_store<tree_trivial_set_t>>();
    check_forwarded_transaction_moves_as_a_value<partitioned_store<locked_store<tree_trivial_set_t>>>();
    check_forwarded_transaction_moves_as_a_value<partitioned_store<locked_store<snapshot_trivial_map_t>>>();
}

static void test_forwarded_surface_equal_range() {
    check_forwarded_equal_range<locked_store<tree_trivial_set_t>>();
    check_forwarded_equal_range<partitioned_store<tree_trivial_set_t>>();
    check_forwarded_equal_range<locked_store<tree_trivial_map_t>>();
    check_forwarded_equal_range<partitioned_store<tree_trivial_map_t>>();
    check_forwarded_equal_range<partitioned_store<locked_store<snapshot_trivial_map_t>>>();
}

static void test_forwarded_surface_heterogeneous_erase() {
    check_forwarded_heterogeneous_erase<locked_store<tree_composite_set_t>>();
    check_forwarded_heterogeneous_erase<partitioned_store<tree_composite_set_t>>();
}

static void test_forwarded_surface_transaction_staged_surface() {
    check_forwarded_transaction_staged_surface<locked_store<tree_trivial_set_t>>();
    check_forwarded_transaction_staged_surface<partitioned_store<tree_trivial_set_t>>();
    check_forwarded_transaction_staged_surface<partitioned_store<locked_store<tree_trivial_set_t>>>();
}

static void test_forwarded_surface_version_bookkeeping() {
    check_forwarded_version_bookkeeping<locked_store<snapshot_trivial_set_t>>();
    check_forwarded_version_bookkeeping<partitioned_store<snapshot_trivial_set_t>>();
    check_forwarded_version_bookkeeping<partitioned_store<locked_store<snapshot_trivial_set_t>>>();
}

/** The nesting a transparent wrapper creates has to behave like the shard set without it. */
static void test_forwarded_surface_nested_wrapper_behaves() {
    check_empty_container_operations<partitioned_store<locked_store<snapshot_trivial_set_t>>>();
    check_single_element_operations<partitioned_store<locked_store<snapshot_trivial_set_t>>>();
}

/** An enumeration crossing a writer must still see everything that stayed put, exactly once. */
static void test_forwarded_surface_for_each_sees_every_stable_element() {
    check_sharded_enumeration_sees_every_stable_element<partitioned_enumerable_set_t>();
    check_sharded_enumeration_sees_every_stable_element<locked_enumerable_set_t>();
}

static void test_failure_policy_distinct_causes() {
    check_store_maps_causes_to_distinct_statuses<transactional_trivial_map_t>();
}
static void test_failure_policy_relayed_causes() { check_wrapper_relays_every_cause<sharded_refusing_map_t>(); }
static void test_failure_policy_bulk_methods() { check_bulk_methods_match_declared_policy<sharded_refusing_map_t>(); }

#pragma region Merged Order

/** A store holding @p size members, keyed by identifier, spread across every partition. */
static transactional_trivial_set_t seeded_sharded_set(std::size_t size) {
    auto [store, status] = transactional_trivial_set_t::make();
    if (!expect_equal(status, success_k, "the sharded set must build")) return {};
    for (std::size_t identifier = 0; identifier != size; ++identifier)
        expect_equal(store.upsert(trivial_id_to_member<trivial_key_t>(identifier)), success_k);
    // Clang never moves a structured binding implicitly; GCC 16 flags `return std::move`.
    return transactional_trivial_set_t {std::move(store)};
}

/**
 *  @brief A range over an ordered container answers in one ascending order, not sixteen runs.
 *
 *  Concatenating each partition's run passes every membership check ever written for @c range,
 *  which is how it survived: only asking whether the sequence rises catches it.
 */
static void test_merged_order_range_ascends() {
    transactional_trivial_set_t store = seeded_sharded_set(256);

    std::size_t seen = 0;
    trivial_id_t previous = 0;
    bool first = true;
    expect_equal(store.range(trivial_id_to_key<trivial_key_t>(0), trivial_id_to_key<trivial_key_t>(256),
                             [&](trivial_key_t const &member) noexcept {
                                 trivial_id_t const current = member.unique_id;
                                 expect_true(first || previous < current, "a merged range must rise at every step");
                                 previous = current;
                                 first = false;
                                 ++seen;
                             }),
                 success_k);
    expect_equal(seen, 256u);
}

/** The merged range and repeated exclusive bounds answer with the same sequence. */
static void test_merged_order_range_matches_stepping() {
    transactional_trivial_set_t store = seeded_sharded_set(128);

    std::vector<trivial_id_t> walked;
    expect_equal(store.range(trivial_id_to_key<trivial_key_t>(0), trivial_id_to_key<trivial_key_t>(128),
                             [&](trivial_key_t const &member) noexcept { walked.push_back(member.unique_id); }),
                 success_k);

    std::vector<trivial_id_t> stepped;
    trivial_key_t at = trivial_id_to_key<trivial_key_t>(0);
    expect_equal(store.lower_bound(at,
                                   [&](trivial_key_t const &member) noexcept {
                                       stepped.push_back(member.unique_id);
                                       at = member;
                                   }),
                 success_k);
    while (true) {
        bool advanced = false;
        expect_equal(store.upper_bound(at,
                                       [&](trivial_key_t const &member) noexcept {
                                           stepped.push_back(member.unique_id);
                                           at = member;
                                           advanced = true;
                                       }),
                     success_k);
        if (!advanced) break;
    }
    if (!expect_equal(walked.size(), stepped.size())) return;
    for (std::size_t position = 0; position != walked.size(); ++position)
        expect_equal(walked[position], stepped[position]);
}

/** An inclusive bound answers with the key itself when it is there, and its successor when it is
 *  not. */
static void test_merged_order_inclusive_bound_is_one_probe() {
    transactional_trivial_set_t store = seeded_sharded_set(64);

    bool answered = false;
    expect_equal(store.lower_bound(trivial_id_to_key<trivial_key_t>(17),
                                   [&](trivial_key_t const &member) noexcept {
                                       expect_equal(member.unique_id, 17u);
                                       answered = true;
                                   }),
                 success_k);
    expect_true(answered, "an inclusive bound must answer with the key itself");

    expect_equal(store.erase(trivial_id_to_key<trivial_key_t>(17)), success_k);
    answered = false;
    expect_equal(store.lower_bound(trivial_id_to_key<trivial_key_t>(17),
                                   [&](trivial_key_t const &member) noexcept {
                                       expect_equal(member.unique_id, 18u);
                                       answered = true;
                                   }),
                 success_k);
    expect_true(answered, "an erased key must be answered by its successor");
}

#pragma endregion Merged Order

#pragma region Ordered Cursor

/** Every key the cursor hands over from @p from onward, in the order it handed them over. */
static std::vector<trivial_id_t> drain_cursor(transactional_trivial_set_t const &store, trivial_id_t from,
                                              std::size_t limit) {
    std::vector<trivial_id_t> walked;
    auto walking = store.cursor_from(trivial_id_to_key<trivial_key_t>(from));
    for (std::size_t step = 0; step != limit; ++step) {
        bool handed = false;
        walking.next([&](trivial_key_t const &member) noexcept {
            walked.push_back(member.unique_id);
            handed = true;
        });
        if (!handed) break;
    }
    return walked;
}

/** A cursor walks the same ascending sequence a merged range does, and stops when it runs out. */
static void test_ordered_cursor_matches_the_range() {
    transactional_trivial_set_t store = seeded_sharded_set(200);

    std::vector<trivial_id_t> ranged;
    expect_equal(store.range(trivial_id_to_key<trivial_key_t>(0), trivial_id_to_key<trivial_key_t>(200),
                             [&](trivial_key_t const &member) noexcept { ranged.push_back(member.unique_id); }),
                 success_k);

    std::vector<trivial_id_t> const walked = drain_cursor(store, 0, 400);
    if (!expect_equal(walked.size(), ranged.size())) return;
    for (std::size_t position = 0; position != walked.size(); ++position)
        expect_equal(walked[position], ranged[position]);
}

/**
 *  @brief A cursor begun at a bound starts there, not at the smallest key of each partition.
 *
 *  Every front is read against the bound when the cursor settles, so the bound has to be in place
 *  before that happens - a walk seeded from a default key hands over members ordered below it.
 */
static void test_ordered_cursor_begins_at_the_bound_it_was_given() {
    constexpr trivial_id_t size_k = 200, from = 137;
    transactional_trivial_set_t store = seeded_sharded_set(size_k);

    std::vector<trivial_id_t> const walked = drain_cursor(store, from, 2 * size_k);

    if (!expect_equal(walked.size(), size_k - from)) return;
    for (std::size_t position = 0; position != walked.size(); ++position)
        expect_equal(walked[position], from + position, "the walk must ascend from the bound with no gap");
}

/** A bounded cursor stops before the key it was given, on the same half-open terms as a range. */
template <typename wrapper_type_>
static void check_cursor_stops_at_its_bound(std::size_t count = 64) {

    using member_t = typename wrapper_type_::value_type;

    auto [container, status] = wrapper_type_::make();
    if (!expect_equal(status, success_k, "the store under test must build")) return;
    for (std::size_t identifier = 0; identifier != count; ++identifier)
        expect_equal(container.upsert(trivial_id_to_member<member_t>(identifier)), success_k);

    // The store is contiguous from zero, so each window is the keys its own bounds name.
    constexpr trivial_id_t lower_k = 8, upper_k = 20, capped_k = 5;

    std::vector<trivial_id_t> walked;
    for (auto walking =
             container.cursor_range(trivial_id_to_key<member_t>(lower_k), trivial_id_to_key<member_t>(upper_k));
         !walking.exhausted();)
        walking.next([&](member_t const &member) noexcept { walked.push_back(member.unique_id); });
    if (!expect_equal(walked.size(), upper_k - lower_k)) return;
    for (std::size_t position = 0; position != walked.size(); ++position)
        expect_equal(walked[position], lower_k + position, "a bounded cursor must ascend from its lower bound");

    walked.clear();
    for (auto walking = container.cursor_up_to(trivial_id_to_key<member_t>(capped_k)); !walking.exhausted();)
        walking.next([&](member_t const &member) noexcept { walked.push_back(member.unique_id); });
    if (!expect_equal(walked.size(), capped_k)) return;
    for (std::size_t position = 0; position != walked.size(); ++position)
        expect_equal(walked[position], position, "an unbounded start must ascend from the smallest key");
}

/** Bounded and unbounded walks read the same on both wrappers; one shape covers both paths. */
static void test_ordered_cursor_stops_at_its_bound() {
    check_cursor_stops_at_its_bound<locked_store<tree_trivial_set_t>>();
    check_cursor_stops_at_its_bound<partitioned_store<tree_trivial_set_t>>();
    check_cursor_stops_at_its_bound<partitioned_store<locked_store<tree_trivial_set_t>>>();
}

/** Erasing the key a cursor stands on hands over the successor rather than losing the walk. */
static void test_ordered_cursor_survives_its_own_key_erased() {
    transactional_trivial_set_t store = seeded_sharded_set(64);

    auto walking = store.cursor_from(trivial_id_to_key<trivial_key_t>(0));
    trivial_id_t standing = 0;
    walking.next([&](trivial_key_t const &member) noexcept { standing = member.unique_id; });

    expect_equal(store.erase(trivial_id_to_key<trivial_key_t>(standing)), success_k);

    // The store holds every key from zero, so the successor of the erased one is the very next.
    bool handed = false;
    walking.next([&](trivial_key_t const &member) noexcept {
        expect_equal(member.unique_id, standing + 1, "a cursor must hand over the successor, not skip ahead");
        handed = true;
    });
    expect_true(handed, "erasing the key underneath a cursor must not end its walk");
}

/**
 *  @brief A key inserted ahead of a live cursor is still handed over.
 *
 *  This is the property a cached front can quietly lose: the front was read before the insert, so
 *  nothing but the partition's write count tells the cursor to look again. Reverting the count
 *  leaves every other test here passing and this one failing.
 */
static void test_ordered_cursor_sees_a_key_inserted_ahead() {
    auto [store, status] = transactional_trivial_set_t::make();
    if (!expect_equal(status, success_k, "the sharded set must build")) return;
    for (std::size_t identifier = 0; identifier != 64; identifier += 2)
        expect_equal(store.upsert(trivial_id_to_member<trivial_key_t>(identifier)), success_k);

    auto walking = store.cursor_from(trivial_id_to_key<trivial_key_t>(0));
    bool handed = false;
    walking.next([&](trivial_key_t const &member) noexcept {
        expect_equal(member.unique_id, 0u);
        handed = true;
    });
    expect_true(handed);

    // Slotted between the key just handed over and the front every partition is holding.
    expect_equal(store.upsert(trivial_id_to_member<trivial_key_t>(1)), success_k);

    handed = false;
    walking.next([&](trivial_key_t const &member) noexcept {
        expect_equal(member.unique_id, 1u);
        handed = true;
    });
    expect_true(handed, "a key inserted ahead of a live cursor must still be handed over");
}

/** A cursor hands over every key exactly once, whatever partition each of them hashed into. */
static void test_ordered_cursor_hands_every_key_once() {
    constexpr trivial_id_t size_k = 300;
    transactional_trivial_set_t store = seeded_sharded_set(size_k);

    // Drained past the size, so a cursor handing anything twice is counted rather than cut short.
    std::vector<std::size_t> handed(size_k, 0);
    std::vector<trivial_id_t> const walked = drain_cursor(store, 0, 2 * size_k);
    for (trivial_id_t identifier : walked) {
        expect_true(identifier < size_k, "a cursor must hand over only keys the store holds");
        ++handed[identifier];
    }
    for (std::size_t identifier = 0; identifier != size_k; ++identifier) expect_equal(handed[identifier], 1u);
}

#pragma endregion Ordered Cursor

#pragma region Lock Cost

/**
 *  @brief A shared mutex that counts how many times it was taken, so a walk's cost can be asserted.
 *
 *  The count lives here rather than in the store because the store is already parameterized on its
 *  mutex: what a walk costs is measurable from outside without the library carrying a tally it
 *  would only ever use in a test.
 */
class counting_mutex_t {
    spin_shared_mutex_t held_;

  public:
    static inline std::atomic<std::size_t> acquisitions {0};
    static inline std::atomic<std::size_t> held_now {0};
    static inline std::atomic<std::size_t> held_most {0};

    static void reset() noexcept {
        acquisitions.store(0, std::memory_order_relaxed);
        held_most.store(0, std::memory_order_relaxed);
    }
    static std::size_t taken() noexcept { return acquisitions.load(std::memory_order_relaxed); }

    /** The most partitions held exclusively at once since the last @c reset. */
    static std::size_t most_held() noexcept { return held_most.load(std::memory_order_relaxed); }

    void lock() noexcept {
        acquisitions.fetch_add(1, std::memory_order_relaxed);
        held_.lock();
        std::size_t const now = held_now.fetch_add(1, std::memory_order_relaxed) + 1;
        if (now > held_most.load(std::memory_order_relaxed)) held_most.store(now, std::memory_order_relaxed);
    }
    void unlock() noexcept {
        held_now.fetch_sub(1, std::memory_order_relaxed);
        held_.unlock();
    }
    void lock_shared() noexcept {
        acquisitions.fetch_add(1, std::memory_order_relaxed);
        held_.lock_shared();
    }
    void unlock_shared() noexcept { held_.unlock_shared(); }
};

using counted_sharded_set_t = partitioned_store<tree_trivial_set_t, hash<trivial_key_t>, counting_mutex_t, 16>;

/** How many partitions a sharded store was built with, for a cost a test states in those terms. */
template <typename store_type_>
constexpr std::size_t partitions_of_v = store_type_::partitions_k;

/**
 *  @brief A cursor costs one partition acquisition per element, where stepping a bound costs 16.
 *
 *  Asserted rather than measured: the whole reason the cursor caches a front per partition is that
 *  re-probing every partition per element is what an ordered walk used to cost, and a cache that
 *  quietly stopped working would still pass every correctness test above it.
 */
static void test_lock_cost_cursor_beats_stepping() {
    auto [store, status] = counted_sharded_set_t::make();
    if (!expect_equal(status, success_k, "the counted set must build")) return;

    constexpr std::size_t size_k = 256;
    for (std::size_t identifier = 0; identifier != size_k; ++identifier)
        expect_equal(store.upsert(trivial_id_to_member<trivial_key_t>(identifier)), success_k);

    // Stepping by exclusive bound: every element asks every partition.
    counting_mutex_t::reset();
    std::size_t stepped = 0;
    trivial_key_t at = trivial_id_to_key<trivial_key_t>(0);
    while (true) {
        bool advanced = false;
        expect_equal(store.upper_bound(at,
                                       [&](trivial_key_t const &member) noexcept {
                                           at = member;
                                           advanced = true;
                                       }),
                     success_k);
        if (!advanced) break;
        ++stepped;
    }
    std::size_t const stepping_locks = counting_mutex_t::taken();

    // The cursor: one partition per element, plus the sixteen it seeded from.
    counting_mutex_t::reset();
    std::size_t walked = 0;
    auto walking = store.cursor_from(trivial_id_to_key<trivial_key_t>(0));
    while (true) {
        bool handed = false;
        walking.next([&](trivial_key_t const &) noexcept { handed = true; });
        if (!handed) break;
        ++walked;
    }
    std::size_t const cursor_locks = counting_mutex_t::taken();

    constexpr std::size_t partitions_k = partitions_of_v<counted_sharded_set_t>;
    expect_equal(walked, size_k);
    expect_equal(stepped, size_k - 1, "the first key is not above itself, so stepping starts at the second");

    // Every partition per step, and once more for the step that finds nothing left.
    expect_equal(stepping_locks, (stepped + 1) * partitions_k, "stepping a bound must ask every partition per element");
    // One acquisition per element handed over, plus the one seeding pass over every partition.
    expect_equal(cursor_locks, walked + partitions_k,
                 "a cursor over a quiet store costs one partition acquisition per element");
}

/** Sixteen stamped partitions over the counting mutex, so a commit's holds can be counted. */
using counted_snapshot_map_t = partitioned_map<snapshot_trivial_map_t, hash<trivial_key_t>, counting_mutex_t, 16>;
using counted_member_t = counted_snapshot_map_t::value_t;

/** A commit reaching one partition takes it once for the stage, the validation, the publication
 *  and the prune together. */
static void test_lock_cost_commit_holds_each_partition_once() {
    auto [store, store_status] = counted_snapshot_map_t::make();
    if (!expect_equal(store_status, success_k, "the counted map must build")) return;
    auto [transaction, transaction_status] = store.transaction();
    if (!expect_equal(transaction_status, success_k)) return;
    expect_equal(transaction.upsert(trivial_id_to_member<counted_member_t>(1)), success_k);

    counting_mutex_t::reset();
    expect_equal(commit_with_retries(transaction, 1, [](auto &) noexcept { return success_k; }), success_k);
    expect_equal(counting_mutex_t::taken(), 1u, "one hold of the one partition the commit reached");

    bool found = false;
    expect_equal(store.find(trivial_key_t {1}, [&](counted_member_t const &) noexcept { found = true; }), success_k);
    expect_true(found, "the commit under one hold published what it staged");
}

/** A committed transaction pins no snapshot until its next operation asks for one. */
static void test_commit_gives_its_claim_back() {
    auto [store, store_status] = sharded_snapshot_map_t::make();
    if (!expect_equal(store_status, success_k, "the sharded map must build")) return;
    using member_t = sharded_snapshot_map_t::value_t;
    auto [transaction, transaction_status] = store.transaction();
    if (!expect_equal(transaction_status, success_k)) return;
    expect_equal(store.order().open_snapshots(), 1u);
    expect_equal(transaction.upsert(trivial_id_to_member<member_t>(1)), success_k);
    expect_equal(transaction.stage(), success_k);
    expect_equal(transaction.commit(), success_k);
    expect_equal(store.order().open_snapshots(), 0u, "a commit leaves no claim for the mark to wait on");

    bool found = false;
    expect_equal(transaction.find(trivial_key_t {1}, [&](member_t const &) noexcept { found = true; }), success_k);
    expect_true(found, "the next read settles on a snapshot covering the commit");
    expect_equal(store.order().open_snapshots(), 1u);
}

/** An abort locks the partitions the transaction reached, never the other fifteen. */
static void test_lock_cost_reset_locks_only_reached_partitions() {
    auto [store, store_status] = counted_snapshot_map_t::make();
    if (!expect_equal(store_status, success_k, "the counted map must build")) return;
    auto [transaction, transaction_status] = store.transaction();
    if (!expect_equal(transaction_status, success_k)) return;
    expect_equal(transaction.upsert(trivial_id_to_member<counted_member_t>(1)), success_k);
    expect_equal(transaction.stage(), success_k);

    counting_mutex_t::reset();
    expect_equal(transaction.reset(), success_k);
    expect_equal(counting_mutex_t::taken(), 1u, "only the reached partition holds anything to discard");

    // A stage a later partition refuses holds every reached partition until it unwinds, so no
    // writer meets the claims it files in the earlier ones on the way.
    auto [holder, holder_status] = store.transaction();
    if (!expect_equal(holder_status, success_k)) return;
    expect_equal(holder.upsert(trivial_id_to_member<counted_member_t>(255)), success_k);
    expect_equal(holder.stage(), success_k);
    auto [spanning, spanning_status] = store.transaction();
    if (!expect_equal(spanning_status, success_k)) return;
    for (trivial_id_t identifier = 0; identifier != 256; ++identifier)
        expect_equal(spanning.upsert(trivial_id_to_member<counted_member_t>(identifier)), success_k);
    counting_mutex_t::reset();
    expect_equal(spanning.stage(), status_t::write_conflict_k);
    expect_equal(counting_mutex_t::most_held(), counted_snapshot_map_t::partitions_k,
                 "a refused stage gave a partition back before it unwound");
    expect_equal(holder.reset(), success_k);
    expect_equal(spanning.reset(), success_k);

    // Every partition reads at the snapshot the reset drew, the unreached ones included.
    expect_equal(store.upsert(trivial_id_to_member<counted_member_t>(2)), success_k);
    expect_equal(transaction.snapshot(), store.order().published_stamp() - 1);
    bool staged_survived = false;
    expect_equal(store.find(trivial_key_t {1}, [&](counted_member_t const &) noexcept { staged_survived = true; }),
                 success_k);
    expect_true(!staged_survived, "the reset dropped what the reached partition had staged");
}

/** A group keeps each partition it validated through its prune, taking it once per commit. */
static void test_lock_cost_group_holds_each_partition_through_prune() {
    counted_snapshot_map_t::order_t order;
    counted_snapshot_map_t left {order}, right {order};
    auto [group, status] = make_transaction_group(left, right);
    if (!expect_equal(status, success_k)) return;
    auto [left_writes, right_writes] = group.participants();
    expect_equal(left_writes.upsert(trivial_id_to_member<counted_member_t>(1)), success_k);
    expect_equal(right_writes.upsert(trivial_id_to_member<counted_member_t>(2)), success_k);
    expect_equal(group.stage(), success_k);

    counting_mutex_t::reset();
    expect_equal(group.commit(), success_k);
    expect_equal(counting_mutex_t::taken(), 2u, "one hold per reached partition, from validation to prune");
    expect_equal(left_writes.snapshot(), order.published_stamp(), "the group reopens at its own stamp");
}

/** Two groups over a locked and a partitioned store of one order, each holding both from its
 *  validation through its prune, commit side by side and lose nothing. */
static void test_group_over_locked_and_partitioned_commits_from_two_threads() {
    using order_t = sharded_snapshot_map_t::order_t;
    using locked_snapshot_map_t = locked_store<snapshot_trivial_map_t, spin_shared_mutex_t, order_t>;
    using member_t = sharded_snapshot_map_t::value_t;
    order_t order;
    locked_snapshot_map_t locked {order};
    sharded_snapshot_map_t sharded {order};

    constexpr std::size_t committers_k = 2;
    std::size_t const commits = scaled_iterations(512);
    std::array<std::size_t, committers_k> landed {};
    std::atomic<std::size_t> finished {0};
    std::vector<std::thread> threads;
    for (std::size_t committer = 0; committer != committers_k; ++committer)
        threads.emplace_back([&, committer]() noexcept {
            auto [group, status] = make_transaction_group(locked, sharded);
            if (!expect_equal(status, success_k)) return;
            auto [locked_writes, sharded_writes] = group.participants();
            for (std::size_t commit = 0; commit != commits; ++commit) {
                std::size_t const identifier = commit * committers_k + committer;
                expect_equal(locked_writes.upsert(trivial_id_to_member<member_t>(identifier)), success_k);
                expect_equal(sharded_writes.upsert(trivial_id_to_member<member_t>(identifier)), success_k);
                expect_equal(group.stage(), success_k);
                if (succeeded(group.commit())) ++landed[committer];
                else expect_equal(group.reset(), success_k);
            }
            finished.fetch_add(1);
        });
    expect_true(spin_until([&] { return finished.load() == committers_k; }), "two groups must not wait on each other");
    for (std::thread &thread : threads) thread.join();

    std::size_t landed_total = 0;
    for (std::size_t const count : landed) landed_total += count;
    expect_equal(landed_total, committers_k * commits, "disjoint keys conflict with nobody");
    expect_equal(locked.size(), landed_total);
    expect_equal(sharded.size(), landed_total);
}

#pragma endregion Lock Cost

/**
 *  @brief A key that refuses to be copied still reaches a partition, and walks in merged order.
 *
 *  Choosing a partition is a hash, and a hash needs to read a key rather than own one.
 *  Materializing an identifier to feed the hasher made every point operation demand a copy, so a
 *  move-only key - which every unsharded store accepts - could not be sharded at all. The merged
 *  walks remember one key per partition between steps, which such a key allows through its own
 *  @c copy, and so does a serializable transaction recording what it read and walked.
 */
static void test_move_only_key_reaches_a_partition() {
    using heavy_set_t = monotonic_avl_set<heavy_key_t, std::less<void>, std::allocator<heavy_key_t>>;
    using sharded_t = partitioned_store<heavy_set_t, hash<heavy_key_t>>;

    auto [store, store_status] = sharded_t::make(std::less<void> {}, hash<heavy_key_t> {});
    if (!expect_equal(store_status, success_k)) return;

    for (trivial_id_t identifier = 0; identifier != 64; ++identifier) {
        auto [key, key_status] = heavy_key_t::make(identifier);
        if (!expect_equal(key_status, success_k)) return;
        expect_equal(store.upsert(std::move(key)), success_k);
    }
    expect_equal(store.size(), 64u);

    for (trivial_id_t identifier = 0; identifier != 64; ++identifier) {
        auto [probe, probe_status] = heavy_key_t::make(identifier);
        if (!expect_equal(probe_status, success_k)) return;
        bool seen = false;
        expect_equal(store.find(probe, [&](heavy_key_t const &) noexcept { seen = true; }, no_op_t {}), success_k);
        expect_true(seen, "a key that reached a partition must be findable in it");
    }

    auto [doomed, doomed_status] = heavy_key_t::make(7);
    if (!expect_equal(doomed_status, success_k)) return;
    expect_equal(store.erase(doomed), success_k);
    expect_equal(store.size(), 63u);

    // The hex spelling orders as the integers do, so a merged walk hands them over ascending
    auto [lower, lower_status] = heavy_key_t::make(trivial_id_t {0});
    auto [upper, upper_status] = heavy_key_t::make(trivial_id_t {64});
    if (!expect_equal(first_failure(lower_status, upper_status), success_k)) return;
    trivial_id_t expected_next = 0;
    std::size_t walked = 0;
    expect_equal(store.range(lower, upper,
                             [&](heavy_key_t const &key) noexcept {
                                 if (expected_next == 7) ++expected_next;
                                 auto [wanted, wanted_status] = heavy_key_t::make(expected_next++);
                                 walked += succeeded(wanted_status) && wanted == key;
                             }),
                 success_k);
    expect_equal(walked, 63u, "a merged walk hands over every key once, in order");

    using heavy_map_t =
        strict_serializable_avl_map<heavy_key_t, int, std::less<void>, std::allocator<mapping<heavy_key_t, int>>>;
    using sharded_map_t = partitioned_store<heavy_map_t, hash<heavy_key_t>>;
    auto [map, map_status] = sharded_map_t::make(std::less<void> {}, hash<heavy_key_t> {});
    if (!expect_equal(map_status, success_k)) return;
    auto [transaction, transaction_status] = map.transaction();
    if (!expect_equal(transaction_status, success_k)) return;
    for (trivial_id_t identifier = 0; identifier != 16; ++identifier) {
        auto [key, key_status] = heavy_key_t::make(identifier);
        if (!expect_equal(key_status, success_k)) return;
        expect_equal(transaction.upsert(mapping<heavy_key_t, int> {std::move(key), static_cast<int>(identifier)}),
                     success_k);
    }
    std::size_t recorded = 0;
    expect_equal(transaction.range(lower, upper, [&](mapping<heavy_key_t, int> const &) noexcept { ++recorded; }),
                 success_k);
    expect_equal(recorded, 16u);
    auto [probe, probe_status] = heavy_key_t::make(trivial_id_t {3});
    if (!expect_equal(probe_status, success_k)) return;
    expect_equal(transaction.find(probe, no_op_t {}, no_op_t {}), success_k);
    expect_equal(transaction.stage(), success_k);
    expect_equal(transaction.commit(), success_k);
    expect_equal(map.size(), 16u);
}

/**
 *  @brief A commit spanning partitions publishes all of them or none, whatever a watch answers.
 *
 *  Each engine behind the unstamped path re-checks its watches when it commits, because another
 *  transaction may have published over a watched key while this one sat staged. Asking one
 *  partition at a time meant a later refusal arrived over writes an earlier partition had already
 *  made visible - a reader could name values from a transaction that told its caller it had not
 *  committed, which is weaker than the level this configuration reports. Over parts that lock on
 *  their own, the refusal also gives every part's lock back, or the read after it waits on itself.
 */
template <typename store_type_>
static void check_commit_publishes_all_or_nothing() {
    using store_t = store_type_;
    using member_t = typename store_t::value_type;

    store_t store;

    // Two keys the hash sends to different partitions, the watched one's higher, so it refuses
    // after the written one has validated and would publish.
    trivial_id_t written = 0, watched = 0;
    hash<trivial_key_t> const hasher;
    std::size_t const parts = partitions_of_v<store_t>;
    for (trivial_id_t candidate = 1; candidate != 512 && !watched; ++candidate) {
        std::size_t const part = hasher(trivial_id_to_key<member_t>(candidate)) % parts;
        if (!written) written = candidate;
        else if (part > hasher(trivial_id_to_key<member_t>(written)) % parts) watched = candidate;
    }
    expect_true(written && watched, "the fixture needs two keys in ascending partitions");

    expect_equal(store.upsert(trivial_id_to_member<member_t>(watched, 1)), success_k);

    auto [writer, writer_status] = store.transaction();
    if (!expect_equal(writer_status, success_k)) return;
    expect_equal(writer.watch(trivial_id_to_key<member_t>(watched)), success_k);
    expect_equal(writer.upsert(trivial_id_to_member<member_t>(written, 42)), success_k);
    expect_equal(writer.stage(), success_k);

    // The watch is invalidated after staging, which is the window the engines re-check for.
    expect_equal(store.upsert(trivial_id_to_member<member_t>(watched, 2)), success_k);

    expect_equal(writer.commit(), status_t::read_conflict_k);

    // Nothing this transaction wrote may be readable, since its caller was told it did not commit.
    auto const [landed, landed_status] = store.contains(trivial_id_to_key<member_t>(written));
    if (!expect_equal(landed_status, success_k)) return;
    expect_equal(landed, false, "a refused commit must leave none of its writes readable");
    expect_equal(writer.rollback(), success_k);
}

static void test_commit_publishes_all_or_nothing() {
    check_commit_publishes_all_or_nothing<transactional_trivial_map_t>();
    check_commit_publishes_all_or_nothing<solitary_locked_sharded_map_t>();
}

/**
 *  @brief A store that refuses to open a transaction, naming a reason a wrapper must carry outward.
 *
 *  Only @c reference_store can refuse this for real, and only when its own allocation throws, which
 *  is not schedulable from a test. Refusing on demand is what makes the wrapper's relay observable.
 */
struct transaction_refusing_set_t : tree_trivial_set_t {
    using base_t = tree_trivial_set_t;
    using transaction_t = typename base_t::transaction_t;

    transaction_refusing_set_t() noexcept = default;
    transaction_refusing_set_t(base_t &&other) noexcept : base_t(std::move(other)) {}
    transaction_refusing_set_t(transaction_refusing_set_t &&) noexcept = default;
    transaction_refusing_set_t &operator=(transaction_refusing_set_t &&) noexcept = default;

    [[nodiscard]] static expected<transaction_refusing_set_t> make() noexcept {
        auto [store, status] = base_t::make();
        if (failed(status)) return status;
        return transaction_refusing_set_t {std::move(store)};
    }

    [[nodiscard]] expected<transaction_t> transaction() noexcept { return status_t::out_of_memory_heap_k; }
};

/** A store that cannot be built at all, so a wrapper's factory has a reason to carry outward. */
struct construction_refusing_set_t : tree_trivial_set_t {
    using base_t = tree_trivial_set_t;
    using transaction_t = typename base_t::transaction_t;

    construction_refusing_set_t() noexcept = default;
    construction_refusing_set_t(construction_refusing_set_t &&) noexcept = default;
    construction_refusing_set_t &operator=(construction_refusing_set_t &&) noexcept = default;

    [[nodiscard]] static expected<construction_refusing_set_t> make() noexcept {
        return status_t::capacity_exhausted_k;
    }
};

/** A wrapper that cannot build its store reports why, rather than a default-constructed reason. */
template <typename wrapper_type_>
static void check_make_reports_why_it_could_not_build() {
    status_t const status = wrapper_type_::make().status();
    expect_true(failed(status), "the inner store refused to be built, so the wrapper must refuse too");
    expect_equal(status, status_t::capacity_exhausted_k,
                 "the wrapper must relay the reason rather than lose it to a default");
}

/** A wrapper that cannot open a transaction reports why, not a default-constructed reason. */
template <typename wrapper_type_>
static void check_transaction_reports_why_it_could_not_open() {
    auto [store, status] = wrapper_type_::make();
    if (!expect_equal(status, success_k)) return;
    status_t const open_status = store.transaction().status();
    expect_true(failed(open_status), "the inner store refused, so the wrapper must refuse too");
    expect_equal(open_status, status_t::out_of_memory_heap_k,
                 "the wrapper must relay the reason rather than lose it to a default");
}

static void test_transaction_reports_its_reason() {
    check_transaction_reports_why_it_could_not_open<partitioned_store<transaction_refusing_set_t>>();
    check_transaction_reports_why_it_could_not_open<locked_store<transaction_refusing_set_t>>();
    check_make_reports_why_it_could_not_build<partitioned_store<construction_refusing_set_t>>();
    check_make_reports_why_it_could_not_build<locked_store<construction_refusing_set_t>>();
}

/**
 *  @brief A wrapper hands back why a read could not be recorded rather than answering success.
 *
 *  A validated read is written down before it can be validated, and writing it down allocates. The
 *  wrapper sits between the caller and the engine that lost the record, so a wrapper answering
 *  @c success_k over a refusal is the same defect one frame higher.
 */
static void test_read_reports_what_it_could_not_record() {
    using inner_t = serializable_avl_map<trivial_key_t, int, std::less<trivial_key_t>,
                                         stateful_allocator<mapping<trivial_key_t, int>>>;
    using store_t = locked_store<inner_t>;
    using member_t = typename store_t::value_type;

    allocation_ledger_t ledger;
    {
        auto [store, store_status] = store_t::make(typename inner_t::allocator_t(ledger));
        if (!expect_equal(store_status, success_k)) return;
        expect_equal(store.upsert(trivial_id_to_member<member_t>(1, 1)), success_k);

        auto [reader, reader_status] = store.transaction();
        if (!expect_equal(reader_status, success_k)) return;

        // Everything the transaction needed is already allocated, so the next request is the read set's.
        ledger.refuse_everything();
        status_t const answered = reader.find(trivial_key_t {1}, no_op_t {}, no_op_t {});
        expect_equal(answered, status_t::out_of_memory_heap_k, "a wrapper must relay what the read could not record");
        ledger.allow(unlimited_budget_k);
        expect_equal(reader.reset(), success_k);
    }
    ledger.check_balanced();
}

static void test_commit_is_visible_to_what_opens_after_it() {
    using gated_map_t = mapping<std::int64_t, std::int64_t>;
    using serializable_gated_t =
        serializable_store<basic_avl_tree<gated_map_t, gated_less_t, std::allocator<gated_map_t>>>;
    using strict_gated_t =
        strict_serializable_store<basic_avl_tree<gated_map_t, gated_less_t, std::allocator<gated_map_t>>>;
    // Pinned, because the test picks what it asserts from this level: a wrapper that dropped the rung
    // would leave the strict instantiation asserting nothing and still reporting a pass.
    static_assert(
        partitioned_store<strict_gated_t, hash<std::int64_t>>::isolation_k == isolation_t::strict_serializable_k,
        "a shard set over a strict store is strict");
    static_assert(
        partitioned_store<serializable_gated_t, hash<std::int64_t>>::isolation_k == isolation_t::serializable_k,
        "a shard set over a serializable store is serializable");
    check_commit_is_visible_to_what_opens_after_it<partitioned_store<serializable_gated_t, hash<std::int64_t>>>();
    check_commit_is_visible_to_what_opens_after_it<partitioned_store<strict_gated_t, hash<std::int64_t>>>();
}

} // namespace ashvardanian::smashtable::test

using namespace ashvardanian::smashtable::test;

int main(int argc, char **argv) {
    start_test_run(argc, argv);

    run_test_case("test_lock_cost_cursor_beats_stepping", test_lock_cost_cursor_beats_stepping);
    run_test_case("test_lock_cost_commit_holds_each_partition_once", test_lock_cost_commit_holds_each_partition_once);
    run_test_case("test_lock_cost_reset_locks_only_reached_partitions",
                  test_lock_cost_reset_locks_only_reached_partitions);
    run_test_case("test_lock_cost_group_holds_each_partition_through_prune",
                  test_lock_cost_group_holds_each_partition_through_prune);
    run_test_case("test_commit_gives_its_claim_back", test_commit_gives_its_claim_back);
    run_test_case("test_merged_order_range_ascends", test_merged_order_range_ascends);
    run_test_case("test_merged_order_range_matches_stepping", test_merged_order_range_matches_stepping);
    run_test_case("test_merged_order_inclusive_bound_is_one_probe", test_merged_order_inclusive_bound_is_one_probe);
    run_test_case("test_ordered_cursor_matches_the_range", test_ordered_cursor_matches_the_range);
    run_test_case("test_ordered_cursor_stops_at_its_bound", test_ordered_cursor_stops_at_its_bound);
    run_test_case("test_ordered_cursor_begins_at_the_bound_it_was_given",
                  test_ordered_cursor_begins_at_the_bound_it_was_given);
    run_test_case("test_ordered_cursor_survives_its_own_key_erased", test_ordered_cursor_survives_its_own_key_erased);
    run_test_case("test_ordered_cursor_sees_a_key_inserted_ahead", test_ordered_cursor_sees_a_key_inserted_ahead);
    run_test_case("test_ordered_cursor_hands_every_key_once", test_ordered_cursor_hands_every_key_once);
    run_test_case("test_failure_policy_distinct_causes", test_failure_policy_distinct_causes);
    run_test_case("test_failure_policy_relayed_causes", test_failure_policy_relayed_causes);
    run_test_case("test_transaction_reports_its_reason", test_transaction_reports_its_reason);
    run_test_case("test_read_reports_what_it_could_not_record", test_read_reports_what_it_could_not_record);
    run_test_case("test_commit_publishes_all_or_nothing", test_commit_publishes_all_or_nothing);
    run_test_case("test_failure_policy_bulk_methods", test_failure_policy_bulk_methods);
    run_test_case("test_empty_container_operations", test_empty_container_operations);
    run_test_case("test_walks_never_race_erasures", test_walks_never_race_erasures);
    run_test_case("test_range_walks_share_partitions", test_range_walks_share_partitions);
    run_test_case("test_move_only_key_reaches_a_partition", test_move_only_key_reaches_a_partition);
    run_test_case("test_distinct_generations", test_distinct_generations);
    run_test_case("test_commit_is_visible_to_what_opens_after_it", test_commit_is_visible_to_what_opens_after_it);
    run_test_case("test_standard_mutex_substitutes", test_standard_mutex_substitutes);
    run_test_case("test_group_across_orders_commits_whole", test_group_across_orders_commits_whole);
    run_test_case(
        "check_group_across_orders_commits_whole<sharded_snapshot_map_forkunion_t, transactional_trivial_map_t>",
        check_group_across_orders_commits_whole<sharded_snapshot_map_forkunion_t, transactional_trivial_map_t>);
    run_test_case("test_stage_unwinds_on_partial_failure", test_stage_unwinds_on_partial_failure);
    run_test_case("test_commit_spans_partitions", test_commit_spans_partitions);
    run_test_case("check_commit_spans_partitions_matches_isolation<sharded_snapshot_map_forkunion_t>(16)",
                  check_commit_spans_partitions_matches_isolation<sharded_snapshot_map_forkunion_t>, std::size_t {16});
    run_test_case("test_window_read_is_validated", test_window_read_is_validated);
    run_test_case("test_absent_watch_survives_rollback", test_absent_watch_survives_rollback);
    run_test_case("test_single_element_operations", test_single_element_operations);
    run_test_case("test_insertion_patterns", test_insertion_patterns);
    run_test_case("test_bulk_insertion_iterators", test_bulk_insertion_iterators);
    run_test_case("test_bulk_upsert_with_duplicate_pairs", test_bulk_upsert_with_duplicate_pairs);
    run_test_case("test_range_query_head_state", test_range_query_head_state);
    run_test_case("test_erase_range_head_state", test_erase_range_head_state);
    run_test_case("test_heterogeneous_lookups", test_heterogeneous_lookups);
    run_test_case("test_forwarded_surface_transaction_moves_as_a_value",
                  test_forwarded_surface_transaction_moves_as_a_value);
    run_test_case("test_forwarded_surface_equal_range", test_forwarded_surface_equal_range);
    run_test_case("test_forwarded_surface_heterogeneous_erase", test_forwarded_surface_heterogeneous_erase);
    run_test_case("test_forwarded_surface_transaction_staged_surface",
                  test_forwarded_surface_transaction_staged_surface);
    run_test_case("test_forwarded_surface_version_bookkeeping", test_forwarded_surface_version_bookkeeping);
    run_test_case("test_forwarded_surface_nested_wrapper_behaves", test_forwarded_surface_nested_wrapper_behaves);

    run_test_case("test_empty_transaction_commit", test_empty_transaction_commit);
    run_test_case("test_no_dirty_reads_multi_key", test_no_dirty_reads_multi_key);
    run_test_case("test_new_transaction_sees_nothing_staged", test_new_transaction_sees_nothing_staged);
    run_test_case("test_committed_immediately_visible", test_committed_immediately_visible);
    run_test_case("test_multi_key_atomicity_10_keys", test_multi_key_atomicity_10_keys);
    run_test_case("test_rollback_makes_all_invisible", test_rollback_makes_all_invisible);
    run_test_case("test_range_query_sees_atomic_boundaries", test_range_query_sees_atomic_boundaries);
    run_test_case("test_fractured_read_prevention", test_fractured_read_prevention);
    run_test_case("test_sequential_updates_never_regress", test_sequential_updates_never_regress);
    run_test_case("test_transaction_commits_maintain_order", test_transaction_commits_maintain_order);
    run_test_case("test_concurrent_transactions_on_same_key", test_concurrent_transactions_on_same_key);
    run_test_case("test_multi_key_conflict_any_key_fails", test_multi_key_conflict_any_key_fails);
    run_test_case("test_watch_detects_external_direct_modification", test_watch_detects_external_direct_modification);
    run_test_case("test_watch_detects_staged_invisible_writes", test_watch_detects_staged_invisible_writes);
    run_test_case("test_watch_detects_staged_writes_of_older_generation",
                  test_watch_detects_staged_writes_of_older_generation);
    run_test_case("test_disjoint_keys_both_succeed", test_disjoint_keys_both_succeed);
    run_test_case("test_lost_update_matches_isolation", test_lost_update_matches_isolation);
    run_test_case("test_repeated_read_matches_isolation", test_repeated_read_matches_isolation);
    run_test_case("test_write_skew_matches_isolation", test_write_skew_matches_isolation);
    run_test_case("test_read_conflict_matches_isolation", test_read_conflict_matches_isolation);
    run_test_case("test_repeated_range_matches_isolation", test_repeated_range_matches_isolation);
    run_test_case("test_delete_visibility", test_delete_visibility);
    run_test_case("test_reset_clears_transaction_state", test_reset_clears_transaction_state);

    run_test_case("test_stateful_comparator_is_consulted", test_stateful_comparator_is_consulted);

    run_test_case("test_group_commits_participants_together", test_group_commits_participants_together);
    run_test_case("test_group_unwinds_every_participant_on_conflict", test_group_unwinds_every_participant_on_conflict);
    run_test_case("test_group_over_locked_and_partitioned_commits_from_two_threads",
                  test_group_over_locked_and_partitioned_commits_from_two_threads);

    run_test_case("test_find_does_not_watch", test_find_does_not_watch);

    run_test_case("test_locked_store_forwards_construction_and_writes",
                  test_locked_store_forwards_construction_and_writes);

    run_test_case("test_forwarded_surface_strict_insert", test_forwarded_surface_strict_insert);
    run_test_case("test_forwarded_surface_strict_update", test_forwarded_surface_strict_update);
    run_test_case("test_forwarded_surface_order_statistics", test_forwarded_surface_order_statistics);
    run_test_case("test_forwarded_surface_vacuum", test_forwarded_surface_vacuum);
    run_test_case("test_forwarded_surface_update_range", test_forwarded_surface_update_range);
    run_test_case("test_forwarded_surface_open_ended_erase", test_forwarded_surface_open_ended_erase);
    run_test_case("test_forwarded_surface_smallest", test_forwarded_surface_smallest);
    run_test_case("test_forwarded_surface_pop_smallest", test_forwarded_surface_pop_smallest);
    run_test_case("test_forwarded_surface_for_each", test_forwarded_surface_for_each);
    run_test_case("test_forwarded_surface_for_each_sees_every_stable_element",
                  test_forwarded_surface_for_each_sees_every_stable_element);

    return finish_test_run();
}
