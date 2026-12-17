/**
 *  @file test/std_set.cpp
 *  @author Ash Vardanian
 *  @date August 16, 2026
 *  @brief Test instantiations for the @c std::set-backed transactional store. The baseline
 *      reference design, exercised by the same suites as the tree containers.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <smashtable/reference_store.hpp>

#include "harness.hpp"
#include "surfaces.hpp"

namespace ashvardanian::smashtable::test {

#pragma region Type Aliases

/**
 *  Heterogeneous lookup: ✗.
 *  Copy: Trivial.
 *  Memory: Stack.
 */
using transactional_trivial_set_t =
    reference_store<trivial_key_t, std::less<trivial_key_t>, std::allocator<trivial_key_t>>;

/**
 *  Heterogeneous lookup: ✓.
 *  Copy: Trivial.
 *  Memory: Tracked.
 */
using transactional_tracking_set_t = reference_store<trivial_key_t, stateful_comparator_t, stateful_allocator_t>;

/**
 *  Heterogeneous lookup: ✓, over @c uint64_t.
 *  Copy: Trivial.
 *  Memory: Stack.
 */
using transactional_composite_set_t =
    reference_store<composite_key_t, composite_key_compare_t, std::allocator<composite_key_t>>;

/**
 *  Heterogeneous lookup: ✓, over @c string_view.
 *  Copy: .copy() → expected<T>.
 *  Memory: Heap.
 */
using transactional_heavy_set_t = reference_store<heavy_key_t, std::less<void>, std::allocator<heavy_key_t>>;

/**
 *  Value: int.
 *  Copy: Trivial, over `key & value`.
 *  Memory: Stack.
 */
using transactional_trivial_map_t =
    reference_store<mapping<trivial_key_t, int>, std::less<trivial_key_t>, std::allocator<mapping<trivial_key_t, int>>>;

/**
 *  Value: int.
 *  Copy: Trivial, over `key & value`.
 *  Memory: Tracked.
 */
using transactional_tracking_map_t =
    reference_store<mapping<trivial_key_t, int>, stateful_comparator_t, stateful_allocator_t>;

/**
 *  Value: guarded_payload_t.
 *  Copy: Key trivial, value .copy().
 *  Memory: Heap, over @c value.
 */
using transactional_composite_map_t =
    reference_store<mapping<composite_key_t, guarded_payload_t>, composite_key_compare_t,
                    std::allocator<mapping<composite_key_t, guarded_payload_t>>>;

/**
 *  Value: guarded_payload_t.
 *  Copy: .copy() on key & value.
 *  Memory: Heap, over @c both.
 */
using transactional_heavy_map_t = reference_store<mapping<heavy_key_t, guarded_payload_t>, std::less<void>,
                                                  std::allocator<mapping<heavy_key_t, guarded_payload_t>>>;

/** The store over an element of a shared case's choosing. */
template <typename value_type_>
using reference_set_family = reference_set<value_type_>;

#pragma endregion Type Aliases

} // namespace ashvardanian::smashtable::test

using namespace ashvardanian::smashtable::test;

int main(int argc, char **argv) {
    start_test_run(argc, argv);

    run_store_cases<transactional_trivial_set_t>("transactional_trivial_set_t");
    run_store_cases<transactional_tracking_set_t>("transactional_tracking_set_t");
    run_store_cases<transactional_composite_set_t>("transactional_composite_set_t");
    run_store_cases<transactional_heavy_set_t>("transactional_heavy_set_t");
    run_store_cases<transactional_trivial_map_t>("transactional_trivial_map_t");
    run_store_cases<transactional_tracking_map_t>("transactional_tracking_map_t");
    run_store_cases<transactional_composite_map_t>("transactional_composite_map_t");
    run_store_cases<transactional_heavy_map_t>("transactional_heavy_map_t");
    run_element_cases<reference_set_family>("reference_set");

    return finish_test_run();
}
