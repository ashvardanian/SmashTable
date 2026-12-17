/**
 *  @file test/surfaces.hpp
 *  @author Ash Vardanian
 *  @date September 18, 2026
 *  @brief The one list of shared checks, each run over every container whose surface allows it.
 *
 *  @section test_surfaces_dispatch Dispatch Rather Than Recollection
 *
 *  A suite used to reach a container because somebody typed its name into that container's file, so
 *  a container added later got whatever its author remembered and a suite added later reached only
 *  the files somebody updated. The concepts already say what a container offers, so they decide
 *  instead: a container satisfying a surface runs the suite that proves it, and one that does not
 *  is not asked to. A container's own file calls @c run_store_cases once per type it instantiates
 *  and @c run_element_cases once per family, and keeps only the checks of its internals.
 *
 *  @section test_surfaces_waivers What Is Deliberately Not Covered
 *
 *  Dispatching on a concept cannot tell a surface that never applied from one that quietly
 *  vanished, so a surface offered without a suite behind it is a mistake rather than a gap. @c
 *  suite_waived_for names the exceptions, defaulting to none, the way the wrapper parity fold
 *  already names its own.
 */
#pragma once
#include <cstddef> // `std::size_t`

#include <type_traits> // `std::is_arithmetic_v`

#include <smashtable/shared.hpp>

#include "harness.hpp"
#include "fixtures.hpp"
#include "batch_atomicity.hpp"
#include "commit_stamp.hpp"
#include "consistency.hpp"
#include "failure_policy.hpp"
#include "fixture_coverage.hpp"
#include "monotonic_store_defects.hpp"
#include "reference_store_defects.hpp"

namespace ashvardanian::smashtable::test {

#pragma region Surface Dispatch

/** Names a suite, so a waiver can be written against it by name rather than by position. */
enum class suite_t : std::uint8_t {

    /** The sweep that refuses the allocator at every point a batch asks for memory. */
    batch_atomicity_k,

    /** The three range verbs against a key already here and a key repeated inside the range. */
    batch_contracts_k,
};

/**
 *  @brief Whether @p suite_ is deliberately not run over @p container_type_, despite it offering
 *      the surface that suite proves.
 *
 *  Specialize with a docblock saying why. An unspecialized pair is covered, which is what makes a
 *  missing suite a compile-time question rather than a silence in the output.
 */
template <suite_t suite_, typename container_type_>
struct suite_waived_for : std::false_type {};

/** Whether the container erases a window of keys, which only an ordering can name. */
template <typename container_type_>
concept an_ordered_container = requires(container_type_ &container, typename container_type_::key_type const &key) {
    container.erase_range(key, key);
};

/** Whether the container is built around an allocator whose @c allocation_ledger_t a test can
 *  refuse. */
template <typename container_type_>
concept a_ledgered_container =
    (std::is_constructible_v<typename container_type_::allocator_t, allocation_ledger_t &> &&
     (std::is_constructible_v<container_type_, typename container_type_::allocator_t> ||
      std::is_constructible_v<container_type_, typename container_type_::comparator_t,
                              typename container_type_::allocator_t>)) ||
    (std::is_constructible_v<typename container_type_::allocator_type, allocation_ledger_t &> &&
     std::is_constructible_v<container_type_, typename container_type_::hasher, typename container_type_::key_equal,
                             typename container_type_::allocator_type>);

/** A container allocating through @p ledger, with every other policy default-built. */
template <a_ledgered_container container_type_>
[[nodiscard]] container_type_ container_around(allocation_ledger_t &ledger) noexcept {
    if constexpr (requires { typename container_type_::key_equal; })
        return container_type_({}, {}, typename container_type_::allocator_type(ledger));
    else if constexpr (std::is_constructible_v<container_type_, typename container_type_::allocator_t>)
        return container_type_(typename container_type_::allocator_t(ledger));
    else
        return container_type_(typename container_type_::comparator_t {},
                               typename container_type_::allocator_t(ledger));
}

/** Runs every batch suite whose surface @p container_type_ offers, and none that it does not. */
template <typename container_type_>
void check_every_offered_surface() {

    static_assert(a_tagged_collection<container_type_>,
                  "every container names its element, its key and its shape before any suite asks it anything");

    if constexpr (an_atomically_batching_collection<container_type_>) {
        if constexpr (!suite_waived_for<suite_t::batch_atomicity_k, container_type_>::value)
            check_batch_is_all_or_nothing<container_type_>(container_around<container_type_>);
        if constexpr (!suite_waived_for<suite_t::batch_contracts_k, container_type_>::value)
            check_batch_contracts<container_type_>();
    }
}

#pragma endregion Surface Dispatch

#pragma region Shared Cases

/** The reads, writes and range verbs every associative container answers, transactional or not. */
template <typename container_type_>
void run_collection_cases(char const *container) {

    using container_t = container_type_;
    using key_t = typename container_t::key_type;
    using mapped_t = typename mapped_value_type_or_void<typename container_t::value_type>::type;

    run_container_case("test_insertion_patterns", container, check_basic_insertion_patterns<container_t>);
    run_container_case("test_bulk_insertion_iterators", container, check_bulk_insertion_from_iterators<container_t>);
    if constexpr (std::is_same_v<mapped_t, int>)
        run_container_case("test_bulk_upsert_with_duplicate_pairs", container,
                           check_bulk_upsert_with_duplicates<container_t>);
    if constexpr (std::is_same_v<key_t, heavy_key_t>)
        run_container_case("test_heterogeneous_lookups", container,
                           check_heterogeneous_heavy_string_view_find<container_t>);

    if constexpr (an_ordered_container<container_t>) {
        run_container_case("test_empty_container_operations", container, check_empty_container_operations<container_t>);
        run_container_case("test_single_element_operations", container, check_single_element_operations<container_t>);
        run_container_case("test_erase_range_head_state", container, check_erase_range_head_state<container_t>);
        // The noexcept callback copies each key it meets, so a key whose copy may fail sits out
        if constexpr (std::is_nothrow_copy_constructible_v<key_t>)
            run_container_case("test_range_query_head_state", container, check_range_query_head_state<container_t>);
        // Only the composite comparator finds a key by its identifier; a hasher takes the whole key
        if constexpr (std::is_same_v<key_t, composite_key_t>)
            run_container_case("test_heterogeneous_lookups", container,
                               check_heterogeneous_composite_find<container_t>);
    }

    if constexpr (an_atomically_batching_collection<container_t> && a_ledgered_container<container_t> &&
                  a_set_shaped_store<container_t>)
        run_container_case("test_batch_is_all_or_nothing", container, check_every_offered_surface<container_t>);
}

/** The transactional cases, over every store that opens transactions. */
template <an_optimistically_concurrent_store container_type_>
void run_transaction_cases(char const *container) {

    using container_t = container_type_;
    // From here up staging claims the keys it writes, so a rival is refused there and not at commit
    constexpr bool claims_at_stage_k = at_least(container_t::isolation_k, first_committer_wins_from_k);

    run_container_case("test_empty_transaction_commit", container, check_empty_transaction_commit<container_t>);
    run_container_case("test_new_transaction_sees_nothing_staged", container,
                       check_new_transaction_sees_nothing_staged<container_t>);
    run_container_case("test_repeated_range_matches_isolation", container,
                       check_repeated_range_matches_isolation<container_t>);
    run_container_case("test_insert_reports_key_already_exists", container,
                       check_insert_reports_key_already_exists<container_t>);
    run_container_case("test_find_copy_reports_key_not_found", container,
                       check_find_copy_reports_key_not_found<container_t>);
    run_container_case("test_second_stage_is_rejected", container, check_second_stage_is_rejected<container_t>);
    run_container_case("test_commit_reports_success_when_published", container,
                       check_commit_reports_success_when_published<container_t>);
    if constexpr (a_store_with_insert_naming_occupant<container_t>)
        run_container_case("test_insert_reports_the_stored_element", container,
                           check_insert_reports_the_stored_element<container_t>);
    if constexpr (a_store_with_transaction_changes_count<container_t>)
        run_container_case("test_staged_entries_keep_one_generation", container,
                           check_staged_entries_keep_one_generation<container_t>);
    if constexpr (a_store_with_equal_range<container_t>)
        run_container_case("test_committed_erase_hidden_from_point_reads", container,
                           check_committed_erase_hidden_from_point_reads<container_t>);
    if constexpr (a_store_with_transaction_equal_range<container_t>)
        run_container_case("test_transaction_equal_range_sees_staged_writes", container,
                           check_transaction_equal_range_sees_staged_writes<container_t>);
    if constexpr (a_store_with_vacuum<container_t>)
        run_container_case("test_vacuum_spares_staged_versions", container,
                           check_vacuum_spares_staged_versions<container_t>);

    if constexpr (an_ordered_container<container_t>) {
        run_container_case("test_range_query_sees_atomic_boundaries", container,
                           check_range_query_sees_atomic_boundaries<container_t>);
        run_container_case("test_delete_visibility", container, check_delete_visibility<container_t>);
        run_container_case("test_erase_range_skips_tombstones", container,
                           check_erase_range_skips_tombstones<container_t>);
        run_container_case("test_transaction_range_interleaves_staged_and_committed", container,
                           check_transaction_range_interleaves_staged_and_committed<container_t>);
        run_container_case("test_transaction_bounds_skip_locally_erased", container,
                           check_transaction_bounds_skip_locally_erased<container_t>);
        if constexpr (a_store_with_sample_one<container_t>)
            run_container_case("test_committed_erase_hidden_from_ordered_reads", container,
                               check_committed_erase_hidden_from_ordered_reads<container_t>);
        if constexpr (std::is_same_v<typename container_t::comparator_t, stateful_comparator_t>)
            run_container_case("test_stateful_comparator_is_consulted", container,
                               check_stateful_comparator_is_consulted<container_t>);
    }

    // Below that level a direct write lands beside a staged one, a store empties under an open
    // transaction that staged nothing, and a committed tombstone stays until a sweep
    if constexpr (!claims_at_stage_k) {
        run_container_case("test_direct_write_spares_staged_version", container,
                           check_direct_write_spares_staged_version<container_t>);
        run_container_case("test_direct_erase_spares_staged_version", container,
                           check_direct_erase_spares_staged_version<container_t>);
        run_container_case("test_clear_keeps_generations_moving", container,
                           check_clear_keeps_generations_moving<container_t>);
        run_container_case("test_staged_versions_survive_a_clear", container,
                           check_staged_versions_survive_a_clear<container_t>);
        run_container_case("test_clear_refuses_while_staged", container, test_clear_refuses_while_staged<container_t>);
        if constexpr (an_ordered_container<container_t>)
            run_container_case("test_erase_range_spares_staged_versions", container,
                               check_erase_range_spares_staged_versions<container_t>);
        if constexpr (a_store_with_vacuum<container_t>) {
            run_container_case("test_vacuum_reclaims_committed_tombstones", container,
                               check_vacuum_reclaims_committed_tombstones<container_t>);
            run_container_case("test_erase_reports_and_reclaims_tombstone", container,
                               check_erase_reports_and_reclaims_tombstone<container_t>);
        }
        if constexpr (a_store_with_vacuum_window<container_t>)
            run_container_case("test_windowed_vacuum_reclaims_one_slice", container,
                               check_windowed_vacuum_reclaims_one_slice<container_t>);
        if constexpr (a_transaction_with_split_commit<typename container_t::transaction_t>) {
            run_container_case("test_validate_refuses_before_publishing", container,
                               test_validate_refuses_before_publishing<container_t>);
            run_container_case("test_publish_cannot_refuse", container, test_publish_cannot_refuse<container_t>);
        }
    }

    // The rest write mapped values and read them back, which only a map stores
    if constexpr (a_map_shaped_store<container_t>) {
        run_container_case("test_no_dirty_reads_multi_key", container, check_no_dirty_reads_multi_key<container_t>);
        run_container_case("test_committed_immediately_visible", container,
                           check_committed_immediately_visible<container_t>);
        run_container_case("test_multi_key_atomicity_10_keys", container,
                           check_multi_key_atomicity_10_keys<container_t>);
        run_container_case("test_rollback_makes_all_invisible", container,
                           check_rollback_makes_all_invisible<container_t>);
        run_container_case("test_fractured_read_prevention", container, check_fractured_read_prevention<container_t>);
        run_container_case("test_transaction_commits_maintain_order", container,
                           check_transaction_commits_maintain_order<container_t>);
        run_container_case("test_concurrent_transactions_on_same_key", container,
                           check_concurrent_transactions_on_same_key<container_t>);
        run_container_case("test_multi_key_conflict_any_key_fails", container,
                           check_multi_key_conflict_any_key_fails<container_t>);
        run_container_case("test_watch_detects_external_direct_modification", container,
                           check_watch_detects_external_direct_modification<container_t>);
        run_container_case("test_watch_on_erased_key_can_commit", container,
                           check_watch_on_erased_key_can_commit<container_t>);
        run_container_case("test_watch_catches_an_insert_and_erase_under_it", container,
                           check_watch_catches_an_insert_and_erase_under_it<container_t>);
        run_container_case("test_absent_watch_survives_rollback", container,
                           check_absent_watch_survives_rollback<container_t>);
        run_container_case("test_find_and_watch_records_absence", container,
                           check_find_and_watch_records_absence<container_t>);
        run_container_case("test_disjoint_keys_both_succeed", container, check_disjoint_keys_both_succeed<container_t>);
        run_container_case("test_lost_update_matches_isolation", container,
                           check_lost_update_matches_isolation<container_t>);
        run_container_case("test_repeated_read_matches_isolation", container,
                           check_repeated_read_matches_isolation<container_t>);
        run_container_case("test_reset_clears_transaction_state", container,
                           check_reset_clears_transaction_state<container_t>);
        run_container_case("check_commit_clears_transaction_state", container,
                           check_commit_clears_transaction_state<container_t>);
        run_container_case("check_reused_committer_still_conflicts", container,
                           check_reused_committer_still_conflicts<container_t>);
        run_container_case("test_abandoned_transaction_leaves_no_trace", container,
                           check_abandoned_transaction_leaves_no_trace<container_t>);
        run_container_case("test_moved_transaction_unwinds_once", container,
                           check_moved_transaction_unwinds_once<container_t>);
        run_container_case("test_insert_after_local_erase_succeeds", container,
                           check_insert_after_local_erase_succeeds<container_t>);
        if constexpr (a_store_with_update_range<container_t>)
            run_container_case("test_committed_erase_hidden_from_update_range", container,
                               check_committed_erase_hidden_from_update_range<container_t>);
        // Two stores that each made an order of their own are refused a group
        if constexpr (!a_store_in_a_shared_order<container_t>) {
            run_container_case("test_group_commits_participants_together", container,
                               check_group_commits_participants_together<container_t>);
            run_container_case("test_group_unwinds_every_participant_on_conflict", container,
                               check_group_unwinds_every_participant_on_conflict<container_t>);
        }
        if constexpr (a_ledgered_container<container_t>)
            run_container_case("test_failure_policy_budgeted_distinct_causes", container,
                               check_budgeted_store_maps_causes_to_distinct_statuses<container_t>);
        else
            run_container_case("test_failure_policy_distinct_causes", container,
                               check_store_maps_causes_to_distinct_statuses<container_t>);
        // A table's slab has room for the few keys this writes, so only a node store is refused any
        if constexpr (a_ledgered_container<container_t> && an_ordered_container<container_t>)
            run_container_case("check_refusals_spare_a_reused_transaction", container,
                               check_refusals_spare_a_reused_transaction<container_t>);
        if constexpr (!claims_at_stage_k) {
            run_container_case("test_watch_detects_staged_invisible_writes", container,
                               check_watch_detects_staged_invisible_writes<container_t>);
            run_container_case("test_watch_detects_staged_writes_of_older_generation", container,
                               check_watch_detects_staged_writes_of_older_generation<container_t>);
            run_container_case("test_find_does_not_watch", container, check_find_does_not_watch<container_t>);
            run_container_case("test_clear_keeps_generations_running", container,
                               check_clear_keeps_generations_running<container_t>);
        }

        // These total the mapped values or step them, which needs numbers
        if constexpr (std::is_arithmetic_v<typename container_t::value_type::mapped_type>) {
            run_container_case("test_sequential_updates_never_regress", container,
                               check_sequential_updates_never_regress<container_t>);
            run_container_case("test_write_skew_matches_isolation", container,
                               check_write_skew_matches_isolation<container_t>);
            run_container_case("test_read_conflict_matches_isolation", container,
                               check_read_conflict_matches_isolation<container_t>);
            if constexpr (!claims_at_stage_k) {
                run_container_case("test_rolled_back_stage_does_not_abort_a_peer", container,
                                   check_rolled_back_stage_does_not_abort_a_peer<container_t>);
                run_container_case("test_lost_update_is_refused", container, check_lost_update_is_refused<container_t>);
            }
        }
    }
}

/** Every shared case @p container_type_ answers, labelled with @p container, the type's name. */
template <typename container_type_>
void run_store_cases(char const *container) {
    run_collection_cases<container_type_>(container);
    if constexpr (requires { typename container_type_::transaction_t; })
        run_transaction_cases<container_type_>(container);
}

/**
 *  @brief The cases that need an element of their own: one that counts itself, one that collides,
 *      one aligned past the allocator's default, and one that refuses its own copy.
 *  @tparam family_ The container family, as an alias of the element alone.
 */
template <template <typename> typename family_>
void run_element_cases(char const *family) {

    using counted_map_t = family_<mapping<counted_key_t, int>>;
    using colliding_map_t = family_<mapping<colliding_key_t, int>>;
    using budgeted_set_t = family_<budgeted_key_t>;
    constexpr bool is_transactional_k = requires { typename counted_map_t::transaction_t; };

    run_container_case("test_container_balances_counted_keys", family,
                       check_container_balances_counted_keys<counted_map_t>);
    if constexpr (an_atomically_batching_collection<budgeted_set_t>)
        run_container_case("test_batch_is_all_or_nothing", family, check_batch_refuses_copies_whole<budgeted_set_t>);
    if constexpr (is_transactional_k) {
        run_container_case("test_rollback_balances_counted_keys", family,
                           check_rollback_balances_counted_keys<counted_map_t>);
        run_container_case("test_find_copy_reports_a_refused_copy", family,
                           check_find_copy_reports_a_refused_copy<budgeted_set_t>);
    }

    // A hash table lays its keys out in byte slabs and refuses an over-aligned one when it compiles
    if constexpr (an_ordered_container<counted_map_t>)
        run_container_case("test_container_honours_over_alignment", family,
                           check_container_honours_over_alignment<family_<overaligned_key_t>>);
    // And only such a table has probe runs to walk
    else {
        run_container_case("test_container_walks_collision_runs", family,
                           check_container_walks_collision_runs<colliding_map_t>);
        if constexpr (is_transactional_k)
            run_container_case("test_transaction_walks_collision_runs", family,
                               check_transaction_walks_collision_runs<colliding_map_t>);
    }
}

#pragma endregion Shared Cases

} // namespace ashvardanian::smashtable::test
