/**
 *  @file verification/key_claims.pml
 *  @author Ash Vardanian
 *  @date December 16, 2026
 *  @brief The keys a staged transaction claims in a @c partitioned_store of two partitions, and the
 *      count of staged writers each @c snapshot_store keeps beside them.
 *
 *  Two transactions at @c snapshot_k over one key in each partition, writing both or watching both,
 *  each staging under every partition it reaches and then committing, or unwinding as a rollback, a
 *  reset and a destructor all do. A publication files one version in the second partition, over the
 *  contested key or one of its own, and is pruned, or dropped before or after it is stamped. A
 *  direct write of the contested key or a @c clear of that partition comes at any time. Claims and
 *  counts are ordered by the partition's lock alone, so they are ghost state rather than words.
 *
 *  - Nothing lands over a claimed key, so the commit publishes over what the stage saw.
 *  - A refusal names a claim whose stage landed, never one about to unwind.
 *  - Two stages holding every partition they reach never deadlock.
 *  - Once everybody returned no claim and no count is left, so the next direct write succeeds.
 *
 *  @budget 6144
 *  @verify pass sc
 *  @verify pass rc11 second_transaction=false: one transaction, since two overflow the budget under
 *      views, whose histories multiply the states
 *  @verify fail sc held_stage=false: giving each partition back before the next one staged, a
 *      writer is refused by a stage that a later partition then refuses as well
 *  @verify stuck sc ascending=false: with one transaction descending, each stage holds a partition
 *      the other waits on, an invalid end state
 *  @verify fail sc count_until_pruned=false: a publication counted out as it is stamped still lists
 *      its keys, so dropping it counts it out twice and a direct write lands over a claimed key
 *  @verify fail sc clear_counts_staged=false: a publication holds no snapshot, so a clear asking
 *      only after snapshots wipes the version it is about to stamp
 */
#define partitions 2
#define thread_count 4
#define location_count partitions
#define history_depth 20
#include <weak_memory.pml>
#include <monitor_wait.pml>
#include <spin_shared_mutex.pml>

/** The words are the partitions' mutexes. The keys are one per partition that the transactions
 *  contend for, and one more in the second partition that only the publication writes. */
#define mutex(partition) (partition)
#define keys 3
#define contested 1
#define apart 2
#define partition_of(key) ((key) == 0 -> 0 : 1)

/** The knobs: the header's choices, which <tt>@verify</tt> lines override to replay counterexamples. */
#ifndef second_transaction
#define second_transaction true
#endif
#ifndef held_stage
#define held_stage true
#endif
#ifndef ascending
#define ascending true
#endif
#ifndef count_until_pruned
#define count_until_pruned true
#endif
#ifndef clear_counts_staged
#define clear_counts_staged true
#endif

/** The partition a transaction visits at a position: ascending, or with @c ascending off, the
 *  second transaction descending. */
#define visited(t, position) (!ascending && (t) == 1 -> 1 - (position) : (position))

/** A key's claims, one bit per thread writing it and, above those, one per thread watching it. */
#define writes(t) (1 << (t))
#define watches(t) (writes(t) << thread_count)
#define every_write (watches(0) - 1)

byte claims[keys];
byte versions[keys];           // how many times the key was published
byte staged_writers[partitions];
byte open_snapshots;
bool stage_landed[thread_count];
byte finished;

/** Whether a key is taken from @p t, which claims it as @p claim. A watch shares the key with
 *  watches and a write with nothing: @c key_taken_since_ in <tt>snapshot_store.hpp</tt>. */
#define rivals(t, key, claim) \
    (claims[key] & ~(writes(t) | watches(t)) & ((claim) == watches(t) -> every_write : 255))

/** A refusal over @p taken, the claims in the way, whose stages all landed. */
inline refused_by(taken) {
    for (each : 0 .. thread_count - 1) {
        assert((taken & (writes(each) | watches(each))) == 0 || stage_landed[each])
    }
}

/** Every reached partition taken or given back: @c hold_parts_ and @c release_parts_ in
 *  <tt>partitioned_store.hpp</tt>. */
inline hold_parts(t) {
    for (position : 0 .. partitions - 1) { lock(t, mutex(visited(t, position))) }
}
inline release_parts(t) {
    for (position : 0 .. partitions - 1) { unlock(t, mutex(visited(t, position))) }
}

/** One partition's claim and count dropped, by a commit as by an unwind. */
inline drop_claim(t, partition) {
    atomic {
        assert(claims[partition] & claim);
        claims[partition] = claims[partition] & ~claim;
        staged_writers[partition]--
    }
}

/** @c partitioned_store::transaction_t over the first two keys, each in the partition of its
 *  number, opened at one snapshot and claiming the keys as a writer or as a watcher. */
proctype transaction(byte t) {
    byte position, reached, staged_count, taken, each, claim;
    byte opened_at[partitions];
    int seen;
    bool refused;
    atomic {
        if :: claim = writes(t) :: claim = watches(t) fi;
        opened_at[0] = versions[0];
        opened_at[1] = versions[1];
        open_snapshots++
    };
    // `transaction_t::stage`: every partition held until the last one staged or the prefix unwound
    if
    :: held_stage -> hold_parts(t)
    :: else
    fi;
    for (position : 0 .. partitions - 1) {
        reached = visited(t, position);
        if
        :: !held_stage -> lock(t, mutex(reached))
        :: else
        fi;
        atomic {
            taken = (staged_writers[reached] != 0 -> rivals(t, reached, claim) : 0);
            if
            :: taken != 0 -> refused_by(taken); refused = true
            :: taken == 0 && versions[reached] != opened_at[reached] -> refused = true
            :: else ->
                claims[reached] = claims[reached] | claim;
                staged_writers[reached]++;
                staged_count++;
                stage_landed[t] = (staged_count == partitions)
            fi;
            taken = 0
        };
        if
        :: !held_stage -> unlock(t, mutex(reached))
        :: else
        fi;
        if :: refused -> break :: else fi
    };
    if
    :: refused ->
        do
        :: staged_count != 0 ->
            staged_count--;
            reached = visited(t, staged_count);
            if
            :: !held_stage -> lock(t, mutex(reached))
            :: else
            fi;
            drop_claim(t, reached);
            if
            :: !held_stage -> unlock(t, mutex(reached))
            :: else
            fi
        :: else -> break
        od;
        if
        :: held_stage -> release_parts(t)
        :: else
        fi
    :: else ->
        if
        :: held_stage -> release_parts(t)
        :: else
        fi;
        if
        :: skip ->
            // `transaction_t::commit`: the claims are trusted, so nothing here can refuse
            hold_parts(t);
            for (position : 0 .. partitions - 1) {
                reached = visited(t, position);
                atomic {
                    assert(versions[reached] == opened_at[reached]);
                    if
                    :: claim == writes(t) -> versions[reached]++
                    :: else
                    fi
                };
                drop_claim(t, reached)
            };
            release_parts(t)
        :: skip ->
            // `transaction_t::rollback`, `reset` and the destructor: one partition at a time
            for (position : 0 .. partitions - 1) {
                reached = visited(t, position);
                lock(t, mutex(reached));
                drop_claim(t, reached);
                unlock(t, mutex(reached))
            }
        fi
    fi;
    atomic {
        // Dead from here on, so runs differing in them alone meet again
        position = 0; reached = 0; claim = 0; opened_at[0] = 0; opened_at[1] = 0; seen = 0;
        open_snapshots--;
        finished++
    }
}

/** @c snapshot_store::publication_t over one key of the second partition: filed under one hold,
 *  then under another stamped or not, and pruned or dropped. */
proctype publication(byte t) {
    byte key, taken, each;
    int seen;
    bool listed, stamped;
    if :: key = contested :: key = apart fi;
    lock(t, mutex(1));
    atomic {
        // `stage_`: this publication lists no key yet, so every writer counted is another one
        taken = (staged_writers[1] != 0 -> rivals(t, key, writes(t)) : 0);
        if
        :: taken != 0 -> refused_by(taken)
        :: else ->
            claims[key] = claims[key] | writes(t);
            staged_writers[1]++;
            stage_landed[t] = true;
            listed = true
        fi;
        taken = 0
    };
    unlock(t, mutex(1));
    if
    :: listed ->
        // `publish_under`: the stamped version is out of the claim, its key still listed
        lock(t, mutex(1));
        atomic {
            assert(claims[key] & writes(t));
            if
            :: skip ->
                versions[key]++;
                claims[key] = claims[key] & ~writes(t);
                stamped = true;
                if
                :: !count_until_pruned -> staged_writers[1]--
                :: else
                fi
            :: skip
            fi;
            if
            :: stamped && count_until_pruned -> staged_writers[1]-- // `prune_published`, or `rollback`
            :: stamped && !count_until_pruned -> skip                // `prune_published`
            :: stamped && !count_until_pruned -> staged_writers[1]-- // `rollback`
            :: !stamped -> claims[key] = claims[key] & ~writes(t); staged_writers[1]--
            fi;
            stamped = false
        };
        unlock(t, mutex(1))
    :: else
    fi;
    atomic { key = 0; listed = false; seen = 0; finished++ }
}

/** @c publish_directly_ over the contested key, or @c clear, both in <tt>snapshot_store.hpp</tt>,
 *  under the partition's lock. */
proctype direct(byte t) {
    byte taken, each;
    int seen;
    lock(t, mutex(1));
    atomic {
        if
        :: skip ->
            taken = (staged_writers[1] != 0 -> rivals(t, contested, writes(t)) : 0);
            if
            :: taken != 0 -> refused_by(taken)
            :: else -> assert(claims[contested] == 0); versions[contested]++
            fi;
            taken = 0
        :: open_snapshots == 0 && (!clear_counts_staged || staged_writers[1] == 0) ->
            claims[contested] = 0;
            claims[apart] = 0
        fi
    };
    unlock(t, mutex(1));
    atomic { seen = 0; finished++ }
}

/** Once everybody returned, nothing is claimed and nobody counted: the next direct write lands. */
proctype auditor() {
    (finished == 3 + second_transaction);
    assert(claims[0] == 0 && claims[contested] == 0 && claims[apart] == 0);
    assert(staged_writers[0] == 0 && staged_writers[1] == 0)
}

init {
    atomic {
        run transaction(0);
        if
        :: second_transaction -> run transaction(1)
        :: else
        fi;
        run publication(2);
        run direct(3);
        run auditor()
    }
}
