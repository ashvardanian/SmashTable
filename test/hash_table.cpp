/**
 *  @file test/hash_table.cpp
 *  @author Ash Vardanian
 *  @date August 16, 2026
 *  @brief Test instantiations for the open-addressing hash table. Covers sets and maps over trivial
 *      and heap-allocating key and value types, and per-slot atomics exercised from many threads.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <smashtable/basic_hash_table.hpp>
#include <smashtable/atomic_hash_table.hpp>

#include "harness.hpp"
#include "fixture_coverage.hpp"
#include "surfaces.hpp"
#include "unordered.hpp"

namespace ashvardanian::smashtable::test {

#pragma region Type Aliases

/**
 *  Tests: Baseline probing, growth and tombstone reuse on the cheapest possible key.
 *  Heterogeneous lookup: ✗.
 *  Copy: Trivial.
 *  Memory: Stack.
 *  Values: ✗.
 */
using trivial_set_t = hash_set<std::size_t>;

/**
 *  Tests: A strongly-typed key reaching the table through its @c std::hash specialization.
 *  Heterogeneous lookup: ✗.
 *  Copy: Trivial.
 *  Memory: Stack.
 *  Values: ✗.
 */
using strong_set_t = hash_set<trivial_key_t>;

/**
 *  Tests: Baseline map operations, value overwrites, the whole atomic surface.
 *  Heterogeneous lookup: ✗.
 *  Copy: Trivial.
 *  Memory: Stack.
 *  Values: @c std::size_t.
 */
using trivial_map_t = hash_map<std::size_t, std::size_t>;

/**
 *  Tests: Value construction, destruction and move paths under a lifecycle-checking payload.
 *  Heterogeneous lookup: ✗.
 *  Copy: Non-trivial value.
 *  Memory: Stack.
 *  Values: @c guarded_payload_t.
 */
using guarded_map_t = hash_map<std::size_t, guarded_payload_t>;

/**
 *  Tests: Non-trivial key destructors, the non-memcpy rehash path.
 *  Heterogeneous lookup: ✓, over @c string_view.
 *  Copy: Heap.
 *  Memory: Heap.
 *  Values: ✗.
 */
using string_set_t = hash_set<std::string>;

/**
 *  Tests: Dual-heap lifetimes, heterogeneous lookup, atomics over non-trivial elements.
 *  Heterogeneous lookup: ✓, over @c string_view.
 *  Copy: Heap.
 *  Memory: Heap.
 *  Values: @c std::string.
 */
using string_map_t = hash_map<std::string, std::string>;

/**
 *  Tests: Insertion into a table whose allocator refuses to let it grow.
 *  Heterogeneous lookup: ✗.
 *  Copy: Trivial.
 *  Memory: Stack.
 *  Values: ✗.
 */
using capped_set_t = hash_set<std::size_t, default_hash_t, equal_to_t, stateful_allocator<std::byte>>;

/**
 *  Tests: The same refusal path with a mapped value to place alongside the key.
 *  Heterogeneous lookup: ✗.
 *  Copy: Trivial.
 *  Memory: Stack.
 *  Values: @c std::size_t.
 */
using capped_map_t = hash_map<std::size_t, std::size_t, default_hash_t, equal_to_t, stateful_allocator<std::byte>>;

static_assert(a_ledgered_container<capped_set_t> && a_ledgered_container<capped_map_t>,
              "the refusal cases run only over a table whose allocator a ledger can refuse");

/** The table over an element of a shared case's choosing. */
template <typename value_type_>
using hash_set_family = hash_set<value_type_>;

#pragma endregion Type Aliases

#pragma region Saturation and Refusal Tests

/** Tests that a move into fewer slots than elements refuses up front and leaves the source whole */
static void test_move_into_too_few_slots() {
    trivial_set_t set;
    for (std::size_t key = 0; key != 100; ++key) expect_equal(set.upsert(std::size_t {key}), success_k);
    trivial_set_t const moved = set.move_to_new(hash_slots_count_t::from_slots(32));
    expect_equal(moved.bucket_count(), 0u);
    expect_equal(set.size(), 100u);
    for (std::size_t key = 0; key != 100; ++key) expect_equal(set.contains(key), true);
}

#pragma endregion Saturation and Refusal Tests

#pragma region Kit Window Tests

/** Both ends of each word and the sign boundaries, as keys of @p key_type_, deduplicated. */
template <typename key_type_>
std::vector<key_type_> extreme_keys() {
    std::uint64_t const words[] = {0,          1,    0x7FFFFFFFull, 0x80000000ull, 0xFFFFFFFFull, 0x7FFFFFFFFFFFFFFFull,
                                   1ull << 63, ~0ull};
    std::vector<key_type_> keys;
    for (std::uint64_t const high : words) {
        if constexpr (std::is_same_v<key_type_, key128_t>)
            for (std::uint64_t const low : words) keys.push_back(key128_t {high, low});
        else keys.push_back(static_cast<key_type_>(high));
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    return keys;
}

/** Keys at both ends of the range survive a find, an erase, an upsert into the tombstone it left,
 *  and a @c clear that leaves their bytes behind in the key region. */
template <typename map_type_>
void check_extreme_keys() {
    using key_t = typename map_type_::key_type;
    using owned_t = typename map_type_::owned_value_type;
    std::vector<key_t> const keys = extreme_keys<key_t>();
    auto const check_values = [&](map_type_ const &map, std::size_t offset, std::size_t erased_parity) {
        for (std::size_t index = 0; index != keys.size(); ++index) {
            bool const erased = index % 2 == erased_parity;
            expect_equal(map.contains(keys[index]), !erased);
            if (!erased) expect_equal(map.at(keys[index]), index + offset);
        }
    };

    map_type_ map;
    // Reserved up front, so no rehash sweeps the tombstones away before the upserts can reuse them.
    expect_true(map.reserve(keys.size() * 2) != map_type_::reserve_result_t::failed_k);
    for (std::size_t index = 0; index != keys.size(); ++index)
        expect_equal(map.upsert(owned_t {keys[index], index}), success_k);
    check_values(map, 0, 2);

    for (std::size_t index = 0; index < keys.size(); index += 2) expect_true(map.erase(keys[index]));
    expect_equal(map.deleted_count(), (keys.size() + 1) / 2);
    check_values(map, 0, 0);

    for (std::size_t index = 0; index != keys.size(); ++index)
        expect_equal(map.upsert(owned_t {keys[index], index + keys.size()}), success_k);
    expect_equal(map.deleted_count(), 0u, "every re-inserted key must land in a tombstone of its run");
    expect_equal(map.size(), keys.size());
    check_values(map, keys.size(), 2);

    map.clear();
    expect_equal(map.size(), 0u);
    for (key_t const &key : keys) expect_equal(map.contains(key), false, "a cleared slot must not match its old key");
    for (std::size_t index = 1; index < keys.size(); index += 2)
        expect_equal(map.upsert(owned_t {keys[index], index}), success_k);
    check_values(map, 0, 0);
}

/** Window lookups over 4-, 8- and 16-byte keys through growth, tombstones and full tables. */
template <typename kit_type_>
void check_kit(kit_type_) {
    using narrow_set_t = basic_hash_table<std::uint32_t, default_hash_t, equal_to_t, default_allocator_t, kit_type_>;
    using wide_set_t = basic_hash_table<std::uint64_t, default_hash_t, equal_to_t, default_allocator_t, kit_type_>;
    using key128_set_t = basic_hash_table<key128_t, default_hash_t, equal_to_t, default_allocator_t, kit_type_>;
    check_unordered_growth_through_rehashes<narrow_set_t>();
    check_unordered_growth_through_rehashes<wide_set_t>();
    check_unordered_growth_through_rehashes<key128_set_t>();
    check_unordered_tombstone_reuse<narrow_set_t>();
    check_unordered_tombstone_reuse<wide_set_t>();
    check_unordered_tombstone_reuse<key128_set_t>();
    check_unordered_full_table_refusals<narrow_set_t>();
    check_unordered_full_table_refusals<wide_set_t>();
    check_unordered_full_table_refusals<key128_set_t>();
    check_unordered_capacity_management<key128_set_t>();

    check_extreme_keys<basic_hash_table<mapping<std::uint32_t, std::size_t>, default_hash_t, equal_to_t,
                                        default_allocator_t, kit_type_>>();
    check_extreme_keys<basic_hash_table<mapping<std::uint64_t, std::size_t>, default_hash_t, equal_to_t,
                                        default_allocator_t, kit_type_>>();
    check_extreme_keys<
        basic_hash_table<mapping<key128_t, std::size_t>, default_hash_t, equal_to_t, default_allocator_t, kit_type_>>();
}

void check_through(row_kit_t kit) {
    if (row_kit_supported(kit))
        visit_row_kit(kit, [](a_row_kit auto kit_instance) noexcept { check_kit(kit_instance); });
}

static void test_serial_kit() { check_through(row_kit_t::serial_k); }
static void test_haswell_kit() { check_through(row_kit_t::haswell_k); }
static void test_skylake_kit() { check_through(row_kit_t::skylake_k); }
static void test_icelake_kit() { check_through(row_kit_t::icelake_k); }
static void test_neon_kit() { check_through(row_kit_t::neon_k); }
static void test_sve_kit() { check_through(row_kit_t::sve_k); }
static void test_rvv_kit() { check_through(row_kit_t::rvv_k); }
static void test_powervsx_kit() { check_through(row_kit_t::powervsx_k); }
static void test_v128_kit() { check_through(row_kit_t::v128_k); }

#pragma endregion Kit Window Tests

#pragma region Multi Match Probe Walk Tests

/** Tests that the walk reaches every version of one key in a shared run, and no foreign key */
static void test_unordered_visit_every_match() { check_unordered_visit_every_match(); }

/** Tests that a halting callback stops the walk immediately */
static void test_unordered_visit_early_exit() { check_unordered_visit_early_exit(); }

/** Tests that tombstones between matches don't truncate the walk */
static void test_unordered_visit_across_tombstones() { check_unordered_visit_across_tombstones(); }

/** Tests that an empty table and an absent key cost zero visits */
static void test_unordered_visit_empty_table() { check_unordered_visit_empty_table(); }

/** Tests that a run homed in the last slot wraps to the front */
static void test_unordered_visit_wraparound() { check_unordered_visit_wraparound(); }

/** Tests that a table with no free slot terminates the walk instead of circling forever */
static void test_unordered_visit_full_table() { check_unordered_visit_full_table(); }

#pragma endregion Multi Match Probe Walk Tests

using counting_set_t = hash_set<trivial_key_t, counting_hash_t, counting_equals_t>;

static void test_hash_lookup_cost_is_bounded() { check_hash_lookup_cost_is_bounded<counting_set_t>(); }

} // namespace ashvardanian::smashtable::test

using namespace ashvardanian::smashtable::test;

int main(int argc, char **argv) {
    start_test_run(argc, argv);
    // ctest hides passing output, so this one program reports the kits every test program shares
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable \
                : 4996) // `std::getenv` and `std::fopen` run before any thread exists, so the `_s` forms buy nothing
#endif
    if (char const *summary_path = std::getenv("GITHUB_STEP_SUMMARY"))
        if (std::FILE *summary = std::fopen(summary_path, "a")) {
            std::fputc('\n', summary);
            print(probe_machine(), summary);
            std::fprintf(summary, "- Seed: %llu\n", static_cast<unsigned long long>(test_run.settings.seed));
            std::fclose(summary);
        }
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

    run_unordered_cases<trivial_set_t>("trivial_set_t");
    run_unordered_cases<strong_set_t>("strong_set_t");
    run_unordered_cases<trivial_map_t>("trivial_map_t");
    run_unordered_cases<guarded_map_t>("guarded_map_t");
    run_unordered_cases<string_set_t>("string_set_t");
    run_unordered_cases<string_map_t>("string_map_t");
    run_unordered_cases<capped_set_t>("capped_set_t");
    run_unordered_cases<capped_map_t>("capped_map_t");
    run_element_cases<hash_set_family>("hash_set");

    run_test_case("test_move_into_too_few_slots", test_move_into_too_few_slots);
    run_test_case("test_serial_kit", test_serial_kit);
    run_test_case("test_haswell_kit", test_haswell_kit);
    run_test_case("test_skylake_kit", test_skylake_kit);
    run_test_case("test_icelake_kit", test_icelake_kit);
    run_test_case("test_neon_kit", test_neon_kit);
    run_test_case("test_sve_kit", test_sve_kit);
    run_test_case("test_rvv_kit", test_rvv_kit);
    run_test_case("test_powervsx_kit", test_powervsx_kit);
    run_test_case("test_v128_kit", test_v128_kit);

    run_test_case("test_unordered_visit_every_match", test_unordered_visit_every_match);
    run_test_case("test_unordered_visit_early_exit", test_unordered_visit_early_exit);
    run_test_case("test_unordered_visit_across_tombstones", test_unordered_visit_across_tombstones);
    run_test_case("test_unordered_visit_empty_table", test_unordered_visit_empty_table);
    run_test_case("test_unordered_visit_wraparound", test_unordered_visit_wraparound);
    run_test_case("test_unordered_visit_full_table", test_unordered_visit_full_table);

    run_test_case("test_hash_lookup_cost_is_bounded", test_hash_lookup_cost_is_bounded);

    return finish_test_run();
}
