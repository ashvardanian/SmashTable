/**
 *  @file verification/transaction_group/two_pass.pml
 *  @author Ash Vardanian
 *  @date September 11, 2026
 *  @brief Two groups over two locked stores that split their commit: every participant asked
 *      before any writes, and the holds a validation keeps until the publication or the refusal.
 *
 *  Each group publishes over the keys it watched, so its stage claims them, refusing the other
 *  group and the writer until it publishes or unwinds, and no validation refuses. With
 *  @c groups_write off the keys are only read, and the writer can refuse either validation.
 *
 *  @budget 8192
 *  @verify pass sc,rc11
 *  @verify pass sc,rc11 groups_write=false
 *  @verify pass sc held_validation=false: a claimed key needs no hold from the validation on
 *  @verify fail sc claims_last=false: a claim dropped once the stage returns, which the commit
 *      still trusts, lets the other group or the writer over the key before the publication
 *  @verify fail sc held_validation=false groups_write=false: validating under a shared lock dropped
 *      before the publication's unique lock, the writer lands over the watched key in the gap, the
 *      lost update the watch was taken against
 *  @verify stuck sc address_order=false groups_write=false: with one group descending, each holds a
 *      store the other waits on, which Spin finds as an invalid end state
 *  @verify stuck sc release_on_refusal=false groups_write=false: keeping the holds through the
 *      refusal, the first group's read of a store it validated waits on its own lock for good, an
 *      invalid end state
 *  @verify fail sc prefix_rollback=false: without the unwind, the first store keeps the
 *      group's staged mark
 *  @verify stuck sc relock_to_reclaim=true groups_write=false: a store taken back to reclaim while
 *      a later one is still held waits on the other group, which waits on that later store
 */
#define thread_count 3
#define location_count 4
#define history_depth 20
#define split_commit true
#define shared_clock false
#ifndef groups_write
#define groups_write true
#endif
#include <transaction_group/protocol.pml>

proctype group(byte t) { stage_and_commit(t) }

proctype writer(byte t) { overwrite(t) }

proctype auditor() { audit() }

init { atomic { run group(0); run group(1); run writer(2); run auditor() } }
