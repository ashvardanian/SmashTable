/**
 *  @file test/commit_stamp.hpp
 *  @author Ash Vardanian
 *  @date August 17, 2026
 *  @brief Template tests for the rule that a commit stamp - and nothing else - decides which
 *      version of a key is current.
 *
 *  Covers what that buys, which is a transaction validating through someone else's staging window,
 *  and what it must still refuse, which is a second writer publishing over a stale base.
 */
#pragma once
#include "consistency.hpp"
#include "fixtures.hpp"

namespace ashvardanian::smashtable::test {

/**
 *  @brief A staged write that is later rolled back must abort nobody.
 *
 *  The writer never publishes, so nothing was ever current but the value both transactions read.
 *  Refusing the peer would be a false abort - the retry it forces recomputes the same answer from
 *  the same base, and under contention a queue of writers that all roll back starves every reader.
 */
template <typename container_type_>
void check_rolled_back_stage_does_not_abort_a_peer() {

    using container_t = container_type_;
    using member_t = typename container_t::value_type;

    static_assert(container_t::is_associative::value,
                  "the suite writes mapped values and reads them back, which only a map stores");
    static_assert(container_t::is_transactional::value,
                  "the suite stages its writes in transactions, which only a transactional store opens");

    container_t container;
    expect_equal(container.upsert(trivial_id_to_member<member_t>(1, 100)), success_k);

    // The writer stages a change it will never publish.
    auto [writer, writer_status] = container.transaction();
    if (!expect_equal(writer_status, success_k)) return;
    expect_equal(writer.upsert(trivial_id_to_member<member_t>(1, 999)), success_k);
    expect_equal(writer.stage(), success_k);

    // The peer reads the key, records what it saw, and stages its own change on top of that read.
    auto [peer, peer_status] = container.transaction();
    if (!expect_equal(peer_status, success_k)) return;
    int observed = 0;
    expect_equal(peer.find_and_watch(
                     trivial_id_to_key<member_t>(1),
                     [&](member_t const &member) noexcept { observed = int(member.mapped); }, []() noexcept {}),
                 success_k);
    expect_equal(observed, 100);
    expect_equal(peer.upsert(trivial_id_to_member<member_t>(1, 200)), success_k);
    expect_true(succeeded(peer.stage()), "a write nobody has committed must not refuse a reader");

    // The writer gives up, so the peer's read was never invalidated by anything.
    expect_equal(writer.rollback(), success_k);
    expect_true(succeeded(peer.commit()), "a rolled-back write must not refuse the commit either");

    auto [committed, committed_status] = container.find_copy(trivial_id_to_key<member_t>(1));
    if (!expect_equal(committed_status, success_k)) return;
    expect_equal(int(committed.mapped), 200);
}

/**
 *  @brief Two writers computing from one base: the second one must be refused, not silently merged.
 *
 *  Both read 100 and both intend 101, so letting both land would leave a counter one short of the
 *  two increments it was asked for. The commit stamp is what catches it: the loser's watch names a
 *  version that is not the committed one by the time it publishes.
 */
template <typename container_type_>
void check_lost_update_is_refused() {

    using container_t = container_type_;
    using member_t = typename container_t::value_type;

    static_assert(container_t::is_associative::value,
                  "the suite writes mapped values and reads them back, which only a map stores");
    static_assert(container_t::is_transactional::value,
                  "the suite stages its writes in transactions, which only a transactional store opens");

    container_t container;
    expect_equal(container.upsert(trivial_id_to_member<member_t>(1, 100)), success_k);

    auto [first, first_status] = container.transaction();
    auto [second, second_status] = container.transaction();
    if (!expect_equal(first_status, success_k)) return;
    if (!expect_equal(second_status, success_k)) return;

    // Whether a watch fired is a separate fact from what it read, so two callbacks that never ran
    // cannot agree their way past this by leaving both seeds untouched.
    int read_by_first = 0, read_by_second = 0;
    std::size_t watches_fired = 0;
    expect_equal(first.find_and_watch(
                     trivial_id_to_key<member_t>(1),
                     [&](member_t const &member) noexcept {
                         read_by_first = int(member.mapped);
                         ++watches_fired;
                     },
                     []() noexcept {}),
                 success_k);
    expect_equal(second.find_and_watch(
                     trivial_id_to_key<member_t>(1),
                     [&](member_t const &member) noexcept {
                         read_by_second = int(member.mapped);
                         ++watches_fired;
                     },
                     []() noexcept {}),
                 success_k);
    expect_equal(watches_fired, std::size_t {2}, "both watches must have read the key they were pointed at");
    expect_equal(read_by_first, read_by_second);

    // Each stages the increment it computed. Neither is committed, so neither refuses the other.
    expect_equal(first.upsert(trivial_id_to_member<member_t>(1, read_by_first + 1)), success_k);
    expect_equal(second.upsert(trivial_id_to_member<member_t>(1, read_by_second + 1)), success_k);
    expect_equal(first.stage(), success_k);
    expect_equal(second.stage(), success_k);

    // The first to publish wins the key, and the second is turned away rather than losing the
    // increment underneath it.
    expect_equal(first.commit(), success_k);
    auto const refused = second.commit();
    expect_equal(refused, status_t::read_conflict_k);

    auto [committed, committed_status] = container.find_copy(trivial_id_to_key<member_t>(1));
    if (!expect_equal(committed_status, success_k)) return;
    expect_equal(int(committed.mapped), 101);
}

/** A read recorded through @c find_and_watch on a key that is not there is still a read. Whoever
 *  creates that key afterwards invalidates it, which is what stops two transactions from both
 *  believing they are the one inserting it. */
template <typename container_type_>
void check_find_and_watch_records_absence() {

    using container_t = container_type_;
    using member_t = typename container_t::value_type;

    static_assert(container_t::is_associative::value,
                  "the suite writes mapped values and reads them back, which only a map stores");
    static_assert(container_t::is_transactional::value,
                  "the suite stages its writes in transactions, which only a transactional store opens");

    container_t container;

    auto [reader, status] = container.transaction();
    if (!expect_equal(status, success_k)) return;
    bool saw_absence = false;
    expect_equal(
        reader.find_and_watch(
            trivial_id_to_key<member_t>(7), [](member_t const &) noexcept {}, [&]() noexcept { saw_absence = true; }),
        success_k);
    expect_true(saw_absence, "the key must be reported missing");

    // Somebody else creates the key the reader was promised was absent.
    expect_equal(container.upsert(trivial_id_to_member<member_t>(7, 42)), success_k);

    expect_equal(reader.upsert(trivial_id_to_member<member_t>(7, 43)), success_k);
    auto const refused = reader.stage();
    expect_equal(refused, watched_write_refusal<container_t>);
}

} // namespace ashvardanian::smashtable::test
