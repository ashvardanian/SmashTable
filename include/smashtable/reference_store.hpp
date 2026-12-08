/**
 *  @file include/smashtable/reference_store.hpp
 *  @author Ash Vardanian
 *  @date October 12, 2022
 *  @brief Transactional set with Monotonic Atomic View, built on @c std::set as a baseline oracle.
 *
 *  Provides 2-phase commit transactions with optimistic concurrency control via watch/CAS
 *  operations, all callback-based and exception-safe through @c noexcept wrappers.
 */
#pragma once
#include <cassert> // `assert`
#include <cstdint> // `std::uint8_t`

#include <concepts>    // `std::strict_weak_order`
#include <memory>      // `std::allocator` as default
#include <set>         // `std::set` for inner versioned entries
#include <stdexcept>   // `std::length_error`, which MSVC does not reach through `<set>`
#include <type_traits> // `std::is_nothrow_invocable_v`
#include <utility>     // `std::as_const`
#include <vector>      // `std::vector` for watches

#include "smashtable/shared.hpp"

namespace ashvardanian::smashtable {

template <typename callable_type_>
status_t invoke_safely(callable_type_ &&callable) noexcept {
#if defined(__cpp_exceptions) && __cpp_exceptions
    if constexpr (noexcept(callable())) {
        callable();
        return success_k;
    }
    else {
        try {
            callable();
            return success_k;
        }
        catch (std::bad_alloc const &) {
            return status_t::out_of_memory_heap_k;
        }
        catch (std::length_error const &) {
            return status_t::out_of_memory_heap_k;
        }
        catch (...) {
            return status_t::unknown_k;
        }
    }
#else
    callable();
    return success_k;
#endif
}

/**
 *  @brief Transactional set providing 2-phase commit and watch/CAS at Monotonic Atomic View.
 *
 *  Built on @c std::set as a baseline reference implementation. Not thread-safe by itself.
 *
 *  @section reference_store_design_goals Design Goals
 *
 *  A commit is all-or-nothing. When updating multiple values, you don't want to break in an
 *  intermediate state where only some updates succeeded. With two-phase commit transactions, you
 *  can stage many changes and commit them all at once, or rollback if something goes wrong. Common
 *  use case: synchronizing updates across multiple data stores. Nothing here is durable - there is
 *  no log and no fsync - so a commit means visible, not survived.
 *
 *  The API is simple, generalizable, and lightweight. This collection @b doesn't provide snapshots
 *  or full MVCC (Multi-Version Concurrency Control). If you start a transaction and "watch" values
 *  through it, there's no guarantee the value hasn't been updated before the transaction began and
 *  the entry was added to the watched list. Only "Monotonic Atomic View" is guaranteed, which is
 *  rung two of the five @c isolation_t names and so also gives "Read Committed". Transactions
 *  cannot observe writes from other uncommitted transactions.
 *
 *  @see https://jepsen.io/consistency/models/monotonic-atomic-view
 *  @see https://jepsen.io/consistency/models/read-committed
 *
 *  @section reference_store_api_overview API Overview
 *
 *  - All lookups are heterogeneous: you can provide any type comparable to @p value_type_. Your
 *    comparator must define <tt>using is_transparent = void;</tt> to enable it, as @c std::map and
 *    @c std::set both do.
 *  - No iterators are provided to keep the implementation simple and avoid the complexity of
 *    maintaining persistent iterator validity across transactions and modifications.
 *  - All operations use callback-based APIs for consistency and exception safety via @c noexcept
 *    wrappers, avoiding raw pointers.
 *
 *  @section reference_store_insert_strategies Insert Strategies
 *
 *  Three distinct insert strategies with different failure handling:
 *
 *  @verbatim
 *  Method                 Existing key        Returns
 *  insert()               fails               key_already_exists_k
 *  insert_if_missing()    skips, succeeds     success_k
 *  insert_or_assign()     overwrites          success_k
 *  @endverbatim
 *
 *  The @c upsert method is an alias for @c insert_or_assign, following a more DBMS-like naming
 *  convention. The @c try_emplace is deleted in favor of the more explicit @c insert_if_missing.
 *
 *  @section reference_store_requirements Requirements
 *
 *  @section reference_store_element_type Element Type
 *
 *  - Nothrow default-constructible and nothrow move constructible/assignable, required
 *  - For watch operations: Nothrow copy-constructible OR provides <tt>.copy() const->expected<T></tt> for
 *    safe copying of identifiers.
 *
 *  @section reference_store_comparator_type Comparator Type
 *
 *  - Must define <tt>bool operator()(value_type const &, value_type const &) const</tt>
 *  - For heterogeneous lookups: add <tt>using is_transparent = void;</tt> and <tt>using value_type = ...;</tt>,
 *    optional but recommended.
 *
 *  @section reference_store_allocator_type Allocator Type
 *
 *  - Must be "rebindable" for internal structures, which are @c std::set nodes and @c std::vector
 *    arrays
 *  - Standard allocator propagation traits respected for move/copy operations
 *
 *  @tparam value_type_ Type of the elements stored in the set.
 *  @tparam comparator_type_ Ideally heterogeneous comparator for @c value_type_.
 *  @tparam allocator_type_ Arbitrary "rebindable" allocator for all internal structures.
 *  @tparam atomic_reference_ The reference the generation and commit counters are owned through.
 */
template < //
    typename value_type_, typename comparator_type_ = less_t, typename allocator_type_ = std::allocator<std::uint8_t>,
    template <typename> class atomic_reference_ = atomic_ref>
    requires std::strict_weak_order<comparator_type_ const &, typename mapping_key_type_or_itself<value_type_>::type,
                                    typename mapping_key_type_or_itself<value_type_>::type>
class reference_store {

#pragma region Type Definitions

  public:
    using value_t = value_type_;
    using value_type = value_t; // ? STL style
    using comparator_t = comparator_type_;
    using allocator_t = allocator_type_;

    using key_type = typename mapping_key_type_or_itself<value_t>::type;
    using mapped_type = typename mapped_value_type_or_void<value_t>::type;
    using is_associative = std::bool_constant<a_mapping<value_t>>;
    using is_transactional = std::true_type;

    /** A commit publishes every staged version before any reader can run, and takes no snapshot. */
    static constexpr isolation_t isolation_k = isolation_t::monotonic_atomic_view_k;

    using versioning_t = versioning_for<value_t, comparator_t>;
    using identifier_t = typename versioning_t::identifier_t;
    using generation_t = typename versioning_t::generation_t;
    using dated_identifier_t = typename versioning_t::dated_identifier_t;
    using watch_t = typename versioning_t::watch_t;
    using watched_identifier_t = typename versioning_t::watched_identifier_t;
    using versioned_entry_t = typename versioning_t::versioned_entry_t;
    using versioned_comparator_t = typename versioning_t::versioned_comparator_t;

    /** What this store calls itself, so generic code spells an engine and a wrapper alike. */
    using store_t = reference_store;

  private:
    using entry_allocator_t = typename std::allocator_traits<allocator_t>::template rebind_alloc<versioned_entry_t>;
    using entry_set_t = std::set< //
        versioned_entry_t, versioned_comparator_t, entry_allocator_t>;
    using entry_iterator_t = typename entry_set_t::iterator;

    using watches_allocator_t =
        typename std::allocator_traits<allocator_t>::template rebind_alloc<watched_identifier_t>;
    using watches_array_t = std::vector<watched_identifier_t, watches_allocator_t>;

    /** Holds the members a revising walk collected before it stages any of them back. */
    using values_allocator_t = typename std::allocator_traits<allocator_t>::template rebind_alloc<value_t>;
    using values_array_t = std::vector<value_t, values_allocator_t>;

    using changed_identifiers_allocator_t =
        typename std::allocator_traits<allocator_t>::template rebind_alloc<identifier_t>;
    using changed_identifiers_vector_t = std::vector<identifier_t, changed_identifiers_allocator_t>;

  public:
    /** A transaction that buffers writes, stages them invisibly and publishes them in one
     *  commit. */
    class transaction_t {

        friend store_t;
        store_t *store_ {nullptr};
        entry_set_t changes_ {};
        watches_array_t watches_ {};
        changed_identifiers_vector_t changed_identifiers_ {};
        generation_t generation_ {0};
        staging_t staging_ {staging_t::pending_k};

        // The local change set must order exactly as the store does, so it borrows the store's
        // comparator rather than default-constructing one - otherwise a stateful comparator would
        // sort the two apart.
        transaction_t(store_t &set) noexcept(false)
            : store_(&set), changes_(set.entries_.key_comp()), generation_(set.next_generation_()) {
            // A stamp of `absent_generation_k` would make a staged entry indistinguishable from the
            // watch that stands for a key which is not there.
            assert(generation_ != absent_generation_k);
        }

        /**
         *  @brief Files @p element under this transaction's generation, replacing what it staged.
         *
         *  The generation is part of the set's key, so it is stamped onto the entry @b before
         *  insertion and never touched afterwards. Every entry in one change set carries the same
         *  generation, so an existing entry for this key already carries the right one and only its
         *  payload is rewritten.
         *
         *  @param[in] callback_staged Invoked with the staged element once it is in the change set,
         *      so a caller can report what it wrote without copying it. Must be @c noexcept.
         */
        template <typename callback_staged_type_ = no_op_t>
        status_t stage_(value_t &&element, presence_t presence, identifier_t &&identifier,
                        callback_staged_type_ &&callback_staged = {}) noexcept {
            // Refused once staged: staging reserved and validated exactly the changes it found, so a
            // later write would publish behind that check or be dropped by `commit`.
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;
            return invoke_safely([&]() {
                changed_identifiers_.reserve(changed_identifiers_.size() + 1);
                auto iterator = changes_.lower_bound(element);
                if (iterator != changes_.end() && changes_.key_comp().same(iterator->payload, element)) {
                    assert(iterator->generation == generation_);
                    const_cast<value_t &>(iterator->payload) = std::move(element);
                    const_cast<presence_t &>(iterator->presence) = presence;
                }
                else {
                    auto stamped = versioned_entry_t {std::move(element)};
                    stamped.generation = generation_;
                    stamped.presence = presence;
                    iterator = changes_.emplace_hint(iterator, std::move(stamped));
                }
                changed_identifiers_.push_back(std::move(identifier));
                callback_staged(iterator->payload);
            });
        }

        /**
         *  @brief Reports whether this transaction can see @p identifier, handing the element to
         *      @p callback_present.
         *  @note A key this transaction erased reads as absent, exactly as its own @c find sees it.
         */
        template <typename callback_present_type_>
        [[nodiscard]] bool transaction_sees_key_(identifier_t const &identifier,
                                                 callback_present_type_ &&callback_present) const noexcept {
            bool present = false;
            [[maybe_unused]] status_t const looked_up = find(
                identifier,
                [&](value_t const &element) noexcept {
                    present = true;
                    callback_present(element);
                },
                no_op_t {});
            return present;
        }

        /**
         *  @brief Reports the first element of the merged order, staged writes taking precedence.
         *
         *  @param[in] internal_iterator Where this transaction's bound landed in the change set.
         *  @param[in] probe_store Invoked as <tt>probe_store(previous, on_found, on_missing)</tt>, with a
         *      null @p previous asking for the caller's own bound in the store and a non-null one
         *      asking for the first element strictly after it. Must be @c noexcept.
         *  @note A store element this transaction erased is not skipped by re-asking for the same
         *      bound - that returns the same element forever - but by asking for the one after it.
         */
        template <typename probe_type_, typename callback_found_type_, typename callback_missing_type_>
        void merge_first_(entry_iterator_t internal_iterator, probe_type_ &&probe_store,
                          callback_found_type_ &&callback_found,
                          callback_missing_type_ &&callback_missing) const noexcept {

            while (internal_iterator != changes_.end() && internal_iterator->presence == presence_t::erased_k)
                ++internal_iterator;

            // The element handed to the callback lives in the store's ordered core, which nothing here
            // mutates, so pointing at it across a restart is cheaper than copying an identifier out -
            // and works for identifiers that cannot be copied at all.
            value_t const *external_previous = nullptr;
            bool faced_deleted_entry = false;
            auto on_external_found = [&](value_t const &external_element) noexcept {
                if (internal_iterator == changes_.end()) return callback_found(external_element);

                value_t const &internal_element = internal_iterator->payload;
                if (!changes_.key_comp().less(external_element, internal_element))
                    return callback_found(internal_element);

                auto const staged = changes_.find(external_element);
                if (staged != changes_.end() && staged->presence == presence_t::erased_k) {
                    faced_deleted_entry = true;
                    external_previous = &external_element;
                }
                else callback_found(external_element);
            };
            auto on_external_missing = [&]() noexcept {
                if (internal_iterator == changes_.end()) callback_missing();
                else callback_found(internal_iterator->payload);
            };

            do {
                faced_deleted_entry = false;
                probe_store(external_previous, on_external_found, on_external_missing);
            } while (faced_deleted_entry);
        }

        store_t &store_ref() noexcept { return *store_; }
        store_t const &store_ref() const noexcept { return *store_; }

        /** Whether every watched key still carries the version this transaction read. Asked twice -
         *  once when staging, once when publishing - because a commit landing in between is the
         *  only thing that can invalidate a read after it was validated. */
        status_t validate_watches_() const noexcept {
            auto const &store = store_ref();
            return validate_watches(watches_, [&](auto const &identifier, auto &&on_found, auto &&on_missing) noexcept {
                store.find_committed_entry_(identifier, on_found, on_missing);
            });
        }

        /** Erases every entry this transaction staged under its own generation. */
        void unstage_() noexcept {
            auto &store = store_ref();
            for (auto const &identifier : changed_identifiers_) {
                // Heterogeneous `erase` is only coming in C++23.
                dated_identifier<identifier_t const &> dated {identifier, generation_};
                if (auto iterator = store.entries_.find(dated); iterator != store.entries_.end())
                    store.entries_.erase(iterator);
            }
        }

        /**
         *  @brief Drops anything staged and never published, and gives up this transaction's claim.
         *
         *  Abandoning a staged transaction is the only way the store can accumulate entries that no
         *  generation can ever name again, so the unwind is not optional. A null @c store_ marks a
         *  moved-from transaction, which owns nothing and must undo nothing.
         */
        void unwind_() noexcept {
            if (!store_) return;
            if (staging_ == staging_t::staged_k) unstage_();
            staging_ = staging_t::pending_k;
            store_ = nullptr;
        }

        /**
         *  @brief Hands @p callback every element this transaction reads, in the container's order.
         *
         *  Both sides are ordered sets, so they are merged as the walk goes rather than
         *  concatenated - which is what an ordinal needs and what the unordered @c for_each cannot
         *  promise. A key this transaction touched is answered from its own staged version, and the
         *  committed side skips whatever @c changes_ already speaks for, so no key repeats.
         *
         *  @param[in] callback Callback invoked for each element. Must be @c noexcept.
         */
        template <typename callback_type_>
        void for_each_ordered_(callback_type_ &&callback) const noexcept {
            auto const &store = store_ref();
            auto const ordering = changes_.key_comp();
            auto staged = changes_.begin();
            auto committed = store.entries_.begin();

            while (staged != changes_.end() || committed != store.entries_.end()) {
                if (committed == store.entries_.end() ||
                    (staged != changes_.end() && ordering.per_key_compare(*staged, *committed))) {
                    if (staged->presence == presence_t::present_k) callback(staged->payload);
                    ++staged;
                    continue;
                }
                if (visible_now(committed->committed) && committed->presence == presence_t::present_k &&
                    changes_.find(committed->payload) == changes_.end())
                    callback(committed->payload);
                ++committed;
            }
        }

      public:
        transaction_t() noexcept(std::is_nothrow_default_constructible_v<entry_set_t>)
            requires std::is_default_constructible_v<comparator_t>
        = default;

        /**
         *  @brief Takes over @p other entirely, leaving it owning nothing.
         *
         *  Written out rather than defaulted: a defaulted move copies @c store_ into the new object
         *  and leaves the old one pointing at the same store, so the destructor below would erase
         *  the same staged entries twice.
         */
        transaction_t(transaction_t &&other) noexcept
            : store_(std::exchange(other.store_, nullptr)), changes_(std::move(other.changes_)),
              watches_(std::move(other.watches_)), changed_identifiers_(std::move(other.changed_identifiers_)),
              generation_(other.generation_), staging_(std::exchange(other.staging_, staging_t::pending_k)) {}

        transaction_t &operator=(transaction_t &&other) noexcept {
            if (this == &other) return *this;
            unwind_();
            store_ = std::exchange(other.store_, nullptr);
            changes_ = std::move(other.changes_);
            watches_ = std::move(other.watches_);
            changed_identifiers_ = std::move(other.changed_identifiers_);
            generation_ = other.generation_;
            staging_ = std::exchange(other.staging_, staging_t::pending_k);
            return *this;
        }

        ~transaction_t() noexcept { unwind_(); }

        transaction_t(transaction_t const &) = delete;
        transaction_t &operator=(transaction_t const &) = delete;

        /**
         *  @brief Returns the generation (sequence number) of this transaction.
         *  @return The transaction's generation identifier.
         */
        generation_t generation() const noexcept { return generation_; }

        /**
         *  @brief Checks if this transaction has any pending changes (upserts or erases).
         *  @return True if there are pending changes, false otherwise.
         */
        bool has_changes() const noexcept { return !changes_.empty(); }

        /**
         *  @brief Returns the number of pending changes in this transaction.
         *  @return Count of staged changes (upserts and erases).
         */
        std::size_t changes_count() const noexcept { return changes_.size(); }

        /**
         *  @brief Stages an insert, refusing the key that is already there.
         *
         *  @param[in] element Element to insert (moved into the transaction).
         *  @param[in] callback_inserted Invoked with the staged element. Must be @c noexcept.
         *  @param[in] callback_existing Invoked with the element already under the key, which keeps
         *      its value. Must be @c noexcept.
         *
         *  @par Statuses:
         *  - @c key_already_exists_k This transaction already sees the key.
         *  - @c operation_not_permitted_k The transaction is already staged.
         *  - Any status the key's @c copy returns passes through unchanged.
         */
        template <typename callback_inserted_type_ = no_op_t, typename callback_existing_type_ = no_op_t>
        status_t insert(value_t &&element, callback_inserted_type_ &&callback_inserted = {},
                        callback_existing_type_ &&callback_existing = {}) noexcept {

            static_assert(is_safe_callback_for<callback_existing_type_, value_t const &>,
                          "callback_existing runs in noexcept code, so it takes value_t const & and never throws");
            static_assert(is_safe_callback_for<callback_inserted_type_, value_t const &>,
                          "callback_inserted runs in noexcept code, so it takes value_t const & and never throws");

            auto [identifier, status] = copy_safely<identifier_t>(mapping_key_or_itself(element));
            if (failed(status)) return status;
            if (transaction_sees_key_(identifier, callback_existing)) return key_already_exists_k;
            return stage_(std::move(element), presence_t::present_k, std::move(identifier), callback_inserted);
        }

        /**
         *  @brief Stages an insert, leaving the key that is already there untouched.
         *
         *  @param[in] element Element to insert (moved into the transaction).
         *  @param[in] callback_inserted Invoked with the staged element. Must be @c noexcept.
         *  @param[in] callback_existing Invoked with the element already under the key, which keeps
         *      its value. Must be @c noexcept.
         *
         *  @par Statuses:
         *  - @c operation_not_permitted_k The key is free and the transaction is already staged.
         *  - Any status the key's @c copy returns passes through unchanged.
         */
        template <typename callback_inserted_type_ = no_op_t, typename callback_existing_type_ = no_op_t>
        status_t insert_if_missing(value_t &&element, callback_inserted_type_ &&callback_inserted = {},
                                   callback_existing_type_ &&callback_existing = {}) noexcept {

            static_assert(is_safe_callback_for<callback_existing_type_, value_t const &>,
                          "callback_existing runs in noexcept code, so it takes value_t const & and never throws");
            static_assert(is_safe_callback_for<callback_inserted_type_, value_t const &>,
                          "callback_inserted runs in noexcept code, so it takes value_t const & and never throws");

            auto [identifier, status] = copy_safely<identifier_t>(mapping_key_or_itself(element));
            if (failed(status)) return status;
            if (transaction_sees_key_(identifier, callback_existing)) return success_k;
            return stage_(std::move(element), presence_t::present_k, std::move(identifier), callback_inserted);
        }

        /**
         *  @brief Stages a write that takes the key whether or not it was there.
         *
         *  @param[in] element Element to insert or assign (moved into the transaction).
         *  @param[in] callback_inserted Invoked with the staged element when the key was free. Must
         *      be @c noexcept.
         *  @param[in] callback_existing Invoked with the element about to be replaced. Must be
         *      @c noexcept.
         *
         *  @par Statuses:
         *  - @c operation_not_permitted_k The transaction is already staged.
         *  - Any status the key's @c copy returns passes through unchanged.
         */
        template <typename callback_inserted_type_ = no_op_t, typename callback_existing_type_ = no_op_t>
        status_t insert_or_assign_(value_t &&element, callback_inserted_type_ &&callback_inserted = {},
                                   callback_existing_type_ &&callback_existing = {}) noexcept {

            static_assert(is_safe_callback_for<callback_existing_type_, value_t const &>,
                          "callback_existing runs in noexcept code, so it takes value_t const & and never throws");
            static_assert(is_safe_callback_for<callback_inserted_type_, value_t const &>,
                          "callback_inserted runs in noexcept code, so it takes value_t const & and never throws");

            auto [identifier, status] = copy_safely<identifier_t>(mapping_key_or_itself(element));
            if (failed(status)) return status;
            // The element being replaced is reported before the write, which is the last moment it
            // is still there to report - staging overwrites this transaction's own version in place.
            bool const replacing = transaction_sees_key_(identifier, callback_existing);
            return stage_(std::move(element), presence_t::present_k, std::move(identifier),
                          [&](value_t const &staged) noexcept {
                              if (!replacing) callback_inserted(staged);
                          });
        }

        /**
         *  @brief Alias for @c insert_or_assign(). Stages an insert or assign operation.
         *  @param[in] element Element to insert or assign (moved into the transaction).
         *
         *  @par Statuses:
         *  - @c operation_not_permitted_k The transaction is already staged.
         *  - Any status the key's @c copy returns passes through unchanged.
         */
        status_t upsert(value_t &&element) noexcept { return insert_or_assign_(std::move(element)); }

        /**
         *  @brief Stages a write that refuses a key this transaction cannot already see. The strict
         *      counterpart to @c upsert(), which takes the key either way.
         *
         *  @param[in] element Element to write (moved into the transaction when the key is there).
         *
         *  @par Statuses:
         *  - @c key_not_found_k This transaction does not see the key.
         *  - @c operation_not_permitted_k The transaction is already staged.
         *  - Any status the key's @c copy returns passes through unchanged.
         */
        status_t update(value_t &&element) noexcept {
            auto const [key_is_present, status] = contains(mapping_key_or_itself(element));
            if (failed(status)) return status;
            if (!key_is_present) return key_not_found_k;
            return insert_or_assign_(std::move(element));
        }

        /**
         *  @brief Stages a delete operation for the element with the given identifier. The deletion
         *      is not visible until after @c stage() and @c commit().
         *
         *  @param[in] identifier Identifier of the element to erase.
         *  @param[in] callback_found Callback receiving the member being erased. Must be
         *      @c noexcept.
         *  @param[in] callback_missing Callback triggered when no such member is read. Must be
         *      @c noexcept.
         *
         *  @par Statuses:
         *  - @c key_not_found_k This transaction reads no such key.
         *  - @c operation_not_permitted_k The transaction is already staged.
         *  - Any status the key's @c copy returns passes through unchanged.
         */
        template <typename callback_found_type_ = no_op_t, typename callback_missing_type_ = no_op_t>
        status_t erase(identifier_t const &identifier, callback_found_type_ &&callback_found = {},
                       callback_missing_type_ &&callback_missing = {}) noexcept {
            bool present = false;
            status_t const looked_up = find(
                identifier,
                [&](value_t const &element) noexcept {
                    present = true;
                    callback_found(element);
                },
                no_op_t {});
            if (failed(looked_up)) return looked_up;
            if (!present) {
                callback_missing();
                return key_not_found_k;
            }

            // The tombstone and the change list each keep their own identifier, and a heavy key
            // only copies through `.copy()`.
            auto [copied_identifier, identifier_status] = copy_safely<identifier_t>(identifier);
            if (failed(identifier_status)) return identifier_status;
            auto [tombstone, tombstone_status] = copy_safely<identifier_t>(identifier);
            if (failed(tombstone_status)) return tombstone_status;
            return stage_(value_t {std::move(tombstone)}, presence_t::erased_k, std::move(copied_identifier));
        }

        /**
         *  @brief Pre-allocates memory for watches, reducing allocation failures mid-transaction.
         *
         *  @param[in] size Expected number of watches.
         */
        status_t reserve(std::size_t size) noexcept {
            return invoke_safely([&]() { watches_.reserve(size); });
        }

        /**
         *  @brief Registers a watch on the element for optimistic concurrency control; @c stage()
         *      fails if the watched element changes.
         *
         *  @param[in] identifier Identifier of the element to watch.
         *
         *  @par Statuses:
         *  - Any status the key's @c copy returns passes through unchanged.
         */
        status_t watch(identifier_t const &identifier) noexcept {
            status_t status = success_k;
            // A watch outlives the entry it refers to, so the identifier must be owned, not referenced.
            auto remember = [&](identifier_t &&owned, watch_t watch) noexcept {
                status = invoke_safely([&]() { watches_.push_back({std::move(owned), watch}); });
            };
            // The finder validation uses, not the one `find` uses: a committed tombstone dates the
            // absence it stands for, and a watch that could not see it would date nothing.
            store_ref().find_committed_entry_(
                identifier,
                [&](versioned_entry_t const &entry) noexcept {
                    auto [copied_identifier, copy_status] =
                        copy_safely<identifier_t>(mapping_key_or_itself(entry.payload));
                    if (failed(copy_status)) status = copy_status;
                    else remember(std::move(copied_identifier), watch_shape_of(&entry));
                },
                [&]() noexcept {
                    auto [copied_identifier, copy_status] = copy_safely<identifier_t>(identifier);
                    if (failed(copy_status)) status = copy_status;
                    else remember(std::move(copied_identifier), missing_watch());
                });
            return status;
        }

        /**
         *  @brief Registers a watch on an already-fetched entry for optimistic concurrency control.
         *      The transaction will fail at @c stage() if the watched element changes.
         *
         *  @param[in] entry Entry to watch (typically from a previous find/lookup).
         *
         *  @par Statuses:
         *  - Any status the key's @c copy returns passes through unchanged.
         */
        status_t watch(versioned_entry_t const &entry) noexcept {
            auto [identifier, status] = copy_safely<identifier_t>(mapping_key_or_itself(entry.payload));
            if (failed(status)) return status;
            return invoke_safely([&] { watches_.push_back({std::move(identifier), watch_shape_of(&entry)}); });
        }

        /**
         *  @brief Finds a member @b equal to the given @p comparable. You may want to @c watch()
         *      the received object, it's not done by default. Unlike @c reference_store::find(),
         *      will include entries added to this transaction.
         *
         *  @param[in] comparable Object comparable to @c value_t and convertible to
         *      @c identifier_t.
         *  @param[in] callback_found Callback to receive an @c value_t const &. Must be
         *      @c noexcept.
         *  @param[in] callback_missing Callback triggered if nothing was found. Must be
         *      @c noexcept.
         */
        template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
                  typename callback_missing_type_ = no_op_t>
        status_t find(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                      callback_missing_type_ &&callback_missing = {}) const noexcept {

            static_assert(is_safe_callback_for<callback_found_type_, value_t const &>,
                          "callback_found runs in noexcept code, so it takes value_t const & and never throws");
            static_assert(is_safe_callback<callback_missing_type_>,
                          "callback_missing runs in noexcept code, so it must never throw");

            if (auto iterator = changes_.find(std::forward<comparable_type_>(comparable)); iterator != changes_.end()) {
                if (iterator->presence == presence_t::present_k) callback_found(iterator->payload);
                else callback_missing();
            }
            else
                return store_ref().find(std::forward<comparable_type_>(comparable),
                                        std::forward<callback_found_type_>(callback_found),
                                        std::forward<callback_missing_type_>(callback_missing));
            return success_k;
        }

        /**
         *  @brief Finds a member equal to @p comparable and records what it saw into the read set.
         *
         *  The watching counterpart to @c find: this one can fail, because a read set is memory.
         *
         *  @par Statuses:
         *  - Any status the key's @c copy returns passes through unchanged.
         */
        template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
                  typename callback_missing_type_ = no_op_t>
        status_t find_and_watch(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                                callback_missing_type_ &&callback_missing = {}) noexcept {
            auto [identifier, status] = copy_safely<identifier_t>(comparable);
            if (failed(status)) return status;
            status_t const recorded = watch(identifier);
            if (failed(recorded)) return recorded;
            return find(std::forward<comparable_type_>(comparable), std::forward<callback_found_type_>(callback_found),
                        std::forward<callback_missing_type_>(callback_missing));
        }

        /**
         *  @brief Copies out the member equal to @p comparable, counting this transaction's writes.
         *
         *  @param[in] comparable Object comparable to @c value_t and convertible to
         *      @c identifier_t.
         *  @return The copied element.
         *
         *  @par Statuses:
         *  - @c key_not_found_k This transaction reads no member equal to @p comparable.
         *  - Any status the element's @c copy returns passes through unchanged.
         */
        template <typename comparable_type_ = identifier_t>
        expected<value_t> find_copy(comparable_type_ &&comparable) const noexcept {
            expected<value_t> result {status_t::key_not_found_k};
            status_t const looked_up = find(
                std::forward<comparable_type_>(comparable),
                [&](value_t const &value) noexcept { result = copy_safely(value); }, no_op_t {});
            if (failed(looked_up)) return looked_up;
            return result;
        }

        /**
         *  @brief Checks if a member @b equal to the given @p comparable exists, including
         *      transaction changes. Convenience wrapper around @c find() for existence checks.
         *
         *  @param[in] comparable Object comparable to @c value_t and convertible to
         *      @c identifier_t.
         *  @return True if the element exists, false otherwise.
         */
        template <typename comparable_type_ = identifier_t>
        expected<bool> contains(comparable_type_ &&comparable) const noexcept {
            bool present = false;
            status_t const answered = find(
                std::forward<comparable_type_>(comparable), [&](value_t const &) noexcept { present = true; },
                no_op_t {});
            if (failed(answered)) return answered;
            return present;
        }

        /**
         *  @brief Finds every member equal to @p comparable, including this transaction's own
         *      writes. For a unique-key container that is at most one element.
         *
         *  @param[in] comparable Object comparable to @c value_t and convertible to
         *      @c identifier_t.
         *  @param[in] callback Callback invoked for each element equal to the key. Must be
         *      @c noexcept.
         */
        template <typename comparable_type_ = identifier_t, typename callback_type_ = no_op_t>
        status_t equal_range(comparable_type_ &&comparable, callback_type_ &&callback) const noexcept {
            return find(std::forward<comparable_type_>(comparable), std::forward<callback_type_>(callback), no_op_t {});
        }

        /**
         *  @brief Finds the first member @b greater or equal to the given @p comparable. You may
         *      want to @c watch() the received object, it's not done by default. Unlike
         *      @c reference_store::lower_bound(), includes entries added to this transaction.
         *
         *  @param[in] comparable Object comparable to @c value_t and convertible to
         *      @c identifier_t.
         *  @param[in] callback_found Callback to receive an @c value_t const &. Must be
         *      @c noexcept.
         *  @param[in] callback_missing Callback triggered if nothing was found. Must be
         *      @c noexcept.
         */
        template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
                  typename callback_missing_type_ = no_op_t>
        status_t lower_bound(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                             callback_missing_type_ &&callback_missing = {}) const noexcept {

            static_assert(is_safe_callback_for<callback_found_type_, value_t const &>,
                          "callback_found runs in noexcept code, so it takes value_t const & and never throws");
            static_assert(is_safe_callback<callback_missing_type_>,
                          "callback_missing runs in noexcept code, so it must never throw");

            auto &store = store_ref();
            merge_first_(
                changes_.lower_bound(comparable),
                [&](value_t const *previous, auto &&on_found, auto &&on_missing) noexcept {
                    [[maybe_unused]] status_t const answered =
                        previous ? store.upper_bound(mapping_key_or_itself(*previous), on_found, on_missing)
                                 : store.lower_bound(comparable, on_found, on_missing);
                },
                std::forward<callback_found_type_>(callback_found),
                std::forward<callback_missing_type_>(callback_missing));
            return success_k;
        }

        /**
         *  @brief Finds the first member @b greater than the given @p comparable. You may want to
         *      @c watch() the received object, it's not done by default. Unlike
         *      @c reference_store::upper_bound(), includes entries added to this transaction.
         *
         *  @param[in] comparable Object comparable to @c value_t and convertible to
         *      @c identifier_t.
         *  @param[in] callback_found Callback to receive an @c value_t const &. Must be
         *      @c noexcept.
         *  @param[in] callback_missing Callback triggered if nothing was found. Must be
         *      @c noexcept.
         */
        template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
                  typename callback_missing_type_ = no_op_t>
        status_t upper_bound(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                             callback_missing_type_ &&callback_missing = {}) const noexcept {

            static_assert(is_safe_callback_for<callback_found_type_, value_t const &>,
                          "callback_found runs in noexcept code, so it takes value_t const & and never throws");
            static_assert(is_safe_callback<callback_missing_type_>,
                          "callback_missing runs in noexcept code, so it must never throw");

            auto &store = store_ref();
            merge_first_(
                changes_.upper_bound(comparable),
                [&](value_t const *previous, auto &&on_found, auto &&on_missing) noexcept {
                    [[maybe_unused]] status_t const answered =
                        previous ? store.upper_bound(mapping_key_or_itself(*previous), on_found, on_missing)
                                 : store.upper_bound(comparable, on_found, on_missing);
                },
                std::forward<callback_found_type_>(callback_found),
                std::forward<callback_missing_type_>(callback_missing));
            return success_k;
        }

        /**
         *  @brief Iterates over all entries in the range [ @p lower, @p upper), including
         *      transaction changes. Degrades to @c equal_range() if @p lower equals @p upper.
         *
         *  @param[in] lower Lower bound of the range (inclusive).
         *  @param[in] upper Upper bound of the range (exclusive).
         *  @param[in] callback Callback invoked for each element in range. Must be @c noexcept.
         *  @note A callback answering @c walk_control_t stops the walk where it says to.
         */
        template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
                  typename callback_type_ = no_op_t>
        status_t range(lower_type_ &&lower, upper_type_ &&upper, callback_type_ &&callback = {}) const noexcept {
            // First, iterate over local changes
            auto lower_internal = changes_.lower_bound(std::forward<lower_type_>(lower));
            auto upper_internal = changes_.lower_bound(std::forward<upper_type_>(upper));
            for (auto staged = lower_internal; staged != upper_internal; ++staged) {
                if (staged->presence != presence_t::present_k) continue;
                if (hand_over(callback, staged->payload) == walk_control_t::halt_k) return success_k;
            }

            // Then, iterate over external store, skipping entries that were modified or deleted locally
            return store_ref().range(std::forward<lower_type_>(lower), std::forward<upper_type_>(upper),
                                     [&](value_t const &external_element) noexcept {
                                         // A key changed locally was already handed over above
                                         if (changes_.find(external_element) != changes_.end())
                                             return walk_control_t::resume_k;
                                         return hand_over(callback, external_element);
                                     });
        }

        /**
         *  @brief Finds the @p ordinal -th smallest element this transaction reads, counting from
         *      zero. Merges the staged and committed sides as it walks, which is linear and meant
         *      to be: this is the oracle the ranked engines are checked against.
         *
         *  @param[in] ordinal Zero-based position among the elements this transaction can see.
         *  @param[in] callback_found Callback to receive a <tt>value_t const &</tt>. Must be
         *      @c noexcept.
         *  @param[in] callback_missing Callback triggered when fewer elements are visible. Must be
         *      @c noexcept.
         */
        template <typename callback_found_type_ = no_op_t, typename callback_missing_type_ = no_op_t>
        status_t select(std::size_t ordinal, callback_found_type_ &&callback_found,
                        callback_missing_type_ &&callback_missing = {}) const noexcept {

            static_assert(is_safe_callback_for<callback_found_type_, value_t const &>,
                          "callback_found runs in noexcept code, so it takes value_t const & and never throws");
            static_assert(is_safe_callback<callback_missing_type_>,
                          "callback_missing runs in noexcept code, so it must never throw");

            std::size_t visible_index = 0;
            bool found = false;
            for_each_ordered_([&](value_t const &element) noexcept {
                // The merge has no early exit, so the answer guards itself against every element after it.
                if (found) return;
                if (visible_index == ordinal) {
                    callback_found(element);
                    found = true;
                    return;
                }
                ++visible_index;
            });
            if (!found) callback_missing();
            return success_k;
        }

        /**
         *  @brief Hands @p callback_found how many elements this transaction orders before
         *      @p comparable. A linear merge, for the reason @c select() takes one.
         *
         *  @param[in] comparable Object comparable to @c value_t and convertible to
         *      @c identifier_t.
         *  @param[in] callback_found Callback to receive a @c std::size_t. Must be @c noexcept.
         *  @param[in] callback_missing Callback triggered when @p comparable is not visible. Must
         *      be @c noexcept.
         */
        template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
                  typename callback_missing_type_ = no_op_t>
        status_t rank(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                      callback_missing_type_ &&callback_missing = {}) const noexcept {

            static_assert(is_safe_callback_for<callback_found_type_, std::size_t>,
                          "callback_found runs in noexcept code, so it takes std::size_t and never throws");
            static_assert(is_safe_callback<callback_missing_type_>,
                          "callback_missing runs in noexcept code, so it must never throw");

            auto const ordering = changes_.key_comp();
            identifier_t const target(comparable);
            std::size_t preceding = 0;
            bool found = false;
            for_each_ordered_([&](value_t const &element) noexcept {
                if (ordering.same(element, target)) found = true;
                else if (!found && ordering.per_key_compare(element, target)) ++preceding;
            });
            if (found) callback_found(preceding);
            else callback_missing();
            return success_k;
        }

        /**
         *  @brief Hands @p callback every element this transaction reads, in whatever order the
         *      core holds them.
         *
         *  The one walk an unordered core can offer, so it promises no ordering even where the core
         *  has one. Every element a @c find of this transaction would answer with at the moment of
         *  the call is visited @b exactly @b once - its own staged writes included, its own
         *  tombstones and every version another transaction has not committed excluded. Nothing may
         *  write to the transaction or its store while the walk runs.
         *
         *  @param[in] callback Callback invoked for each element. Must be @c noexcept.
         *  @note A callback answering @c walk_control_t stops the walk where it says to.
         */
        template <typename callback_type_ = no_op_t>
        status_t for_each(callback_type_ &&callback) const noexcept {
            static_assert(is_safe_callback_for<callback_type_, value_t const &>,
                          "the callback runs in noexcept code, so it takes value_t const & and never throws");

            for (auto iterator = changes_.begin(); iterator != changes_.end(); ++iterator) {
                if (iterator->presence != presence_t::present_k) continue;
                if (hand_over(callback, iterator->payload) == walk_control_t::halt_k) return success_k;
            }

            // A key this transaction touched is answered from its own version above, so the committed
            // side skips whatever `changes_` already speaks for and never emits a key twice.
            return store_ref().for_each([&](value_t const &external_element) noexcept {
                if (changes_.find(external_element) != changes_.end()) return walk_control_t::resume_k;
                return hand_over(callback, external_element);
            });
        }

#pragma region Transaction Range Operations

        /**
         *  @brief Walks every member this transaction reads, hands the accepted ones to
         *      @p callback, and stages a tombstone for each.
         *
         *  Linear over the whole transaction rather than seeking to a bound, which is what this
         *  store is for - it is the oracle the other engines are checked against, so it is written
         *  to be obviously right rather than fast.
         */
        template <typename accepts_type_, typename callback_type_>
        status_t erase_accepted_(accepts_type_ &&accepts, callback_type_ &&callback) noexcept {
            std::vector<identifier_t, changed_identifiers_allocator_t> doomed;
            status_t collecting = success_k;
            if (status_t const visited = for_each([&](value_t const &member) noexcept {
                    if (failed(collecting) || !accepts(member)) return;
                    callback(member);
                    collecting = invoke_safely([&]() { doomed.push_back(mapping_key_or_itself<value_t>(member)); });
                });
                failed(visited))
                return visited;
            if (failed(collecting)) return collecting;

            // A member the walk saw and somebody else erased in between is already gone, which is what
            // this call was asking for rather than a key the caller misnamed.
            for (identifier_t const &identifier : doomed)
                if (status_t const staged = erase(identifier); failed(staged) && staged != key_not_found_k)
                    return staged;
            return success_k;
        }

        /** How many members equal @p comparable, which for a unique key is nought or one. */
        template <typename comparable_type_ = identifier_t>
        expected<std::size_t> count(comparable_type_ &&comparable) const noexcept {
            auto const [present, status] = contains(std::forward<comparable_type_>(comparable));
            if (failed(status)) return status;
            return present ? std::size_t {1} : std::size_t {0};
        }

        /**
         *  @brief Copies out the first member at or after @p comparable, this
         *      transaction's writes included.
         *
         *  @par Statuses:
         *  - @c key_not_found_k No member this transaction reads orders at or after @p comparable.
         *  - Any status the element's @c copy returns passes through unchanged.
         */
        template <typename comparable_type_ = identifier_t>
        expected<value_t> lower_bound_copy(comparable_type_ &&comparable) const noexcept {
            expected<value_t> result {status_t::key_not_found_k};
            if (status_t const bounded = lower_bound(
                    std::forward<comparable_type_>(comparable),
                    [&](value_t const &value) noexcept { result = copy_safely(value); }, no_op_t {});
                failed(bounded))
                return bounded;
            return result;
        }

        /**
         *  @brief Copies out the first member after @p comparable, this
         *      transaction's writes included.
         *
         *  @par Statuses:
         *  - @c key_not_found_k No member this transaction reads orders after @p comparable.
         *  - Any status the element's @c copy returns passes through unchanged.
         */
        template <typename comparable_type_ = identifier_t>
        expected<value_t> upper_bound_copy(comparable_type_ &&comparable) const noexcept {
            expected<value_t> result {status_t::key_not_found_k};
            if (status_t const bounded = upper_bound(
                    std::forward<comparable_type_>(comparable),
                    [&](value_t const &value) noexcept { result = copy_safely(value); }, no_op_t {});
                failed(bounded))
                return bounded;
            return result;
        }

        /**
         *  @brief Tombstones every member this transaction reads in [ @p lower, @p upper ).
         *
         *  The window is walked first and staged afterwards, because a staged tombstone changes
         *  what the merged walk answers, and a walk revising itself would skip its own neighbours.
         *
         *  @par Statuses:
         *  - @c operation_not_permitted_k The transaction is already staged.
         *  - Any status the key's @c copy returns passes through unchanged.
         */
        template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
                  typename callback_type_ = no_op_t>
        status_t erase_range(lower_type_ &&lower, upper_type_ &&upper, callback_type_ &&callback) noexcept {
            return erase_accepted_(
                [&](value_t const &member) noexcept {
                    auto const &ordering = changes_.key_comp();
                    return !ordering(member, lower) && ordering(member, upper);
                },
                std::forward<callback_type_>(callback));
        }

        /**
         *  @brief Stages a tombstone for every member at or after @p lower, @p lower included.
         *
         *  @par Statuses:
         *  - @c operation_not_permitted_k The transaction is already staged.
         *  - Any status the key's @c copy returns passes through unchanged.
         */
        template <typename lower_type_ = identifier_t, typename callback_type_ = no_op_t>
        status_t erase_from(lower_type_ &&lower, callback_type_ &&callback) noexcept {
            return erase_accepted_([&](value_t const &member) noexcept { return !changes_.key_comp()(member, lower); },
                                   std::forward<callback_type_>(callback));
        }

        /**
         *  @brief Stages a tombstone for every member before @p upper, @p upper excluded.
         *
         *  @par Statuses:
         *  - @c operation_not_permitted_k The transaction is already staged.
         *  - Any status the key's @c copy returns passes through unchanged.
         */
        template <typename upper_type_ = identifier_t, typename callback_type_ = no_op_t>
        status_t erase_up_to(upper_type_ &&upper, callback_type_ &&callback) noexcept {
            return erase_accepted_([&](value_t const &member) noexcept { return changes_.key_comp()(member, upper); },
                                   std::forward<callback_type_>(callback));
        }

        /**
         *  @brief Stages a tombstone for every member this transaction reads,
         *      so a commit empties the store.
         *
         *  Unlike the bounded erases it names no key, so it serves an unordered core too.
         *
         *  @par Statuses:
         *  - @c operation_not_permitted_k The transaction is already staged.
         *  - Any status the key's @c copy returns passes through unchanged.
         */
        status_t clear() noexcept {
            return erase_accepted_([](value_t const &) noexcept { return true; }, no_op_t {});
        }

        /**
         *  @brief Hands @p callback each member in [ @p lower, @p upper ) to revise,
         *      then stages it.
         *
         *  @par Statuses:
         *  - @c operation_not_permitted_k The transaction is already staged.
         *  - Any status the key's @c copy returns passes through unchanged.
         */
        template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
                  typename callback_type_ = no_op_t>
        status_t update_range(lower_type_ &&lower, upper_type_ &&upper, callback_type_ &&callback) noexcept
            requires a_mapping<value_t>
        {
            values_array_t revised;
            status_t collecting = success_k;
            if (status_t const walked = range(std::forward<lower_type_>(lower), std::forward<upper_type_>(upper),
                                              [&](value_t const &value) noexcept {
                                                  if (failed(collecting)) return;
                                                  collecting = invoke_safely([&]() { revised.push_back(value); });
                                              });
                failed(walked))
                return walked;
            if (failed(collecting)) return collecting;

            for (value_t &revision : revised) {
                callback(revision.key, revision.mapped);
                if (status_t const staged = upsert(value_t {revision}); failed(staged)) return staged;
            }
            return success_k;
        }

        /** Draws one member uniformly from [ @p lower, @p upper ), this transaction's writes
         *  included. */
        template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
                  typename generator_type_ = no_op_t, typename callback_type_ = no_op_t>
        status_t sample_one(lower_type_ &&lower, upper_type_ &&upper, generator_type_ &&generator,
                            callback_type_ &&callback) const noexcept
            requires a_uniform_random_bit_generator<std::remove_cvref_t<generator_type_>>
        {
            std::size_t counted = 0;
            if (status_t const measured = range(lower, upper, [&](value_t const &) noexcept { ++counted; });
                failed(measured))
                return measured;
            if (!counted) return success_k;

            std::size_t skipped = draw_below(generator, counted);
            bool drawn = false;
            return range(lower, upper, [&](value_t const &value) noexcept {
                if (drawn) return;
                if (skipped) --skipped;
                else {
                    callback(value);
                    drawn = true;
                }
            });
        }

        /** Fills @p reservoir with up to @p capacity members drawn from [ @p lower, @p upper ). */
        template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
                  typename generator_type_ = no_op_t,
                  an_indexed_writable_iterator<value_t> output_iterator_type_ = value_t *>
        status_t sample_reservoir(lower_type_ &&lower, upper_type_ &&upper, generator_type_ &&generator,
                                  std::size_t &seen, std::size_t capacity,
                                  output_iterator_type_ &&reservoir) const noexcept
            requires a_uniform_random_bit_generator<std::remove_cvref_t<generator_type_>>
        {
            return range(lower, upper, [&](value_t const &value) noexcept {
                if (seen < capacity) reservoir[seen] = value;
                else if (std::size_t const slot = draw_below(generator, seen + 1); slot < capacity)
                    reservoir[slot] = value;
                ++seen;
            });
        }

#pragma endregion Transaction Range Operations

        /**
         *  @brief Validates every watch and moves all changes, uncommitted, into the main store.
         *
         *  @par Statuses:
         *  - @c operation_not_permitted_k The transaction is already staged.
         *  - @c read_conflict_k A watched key moved under this transaction.
         */
        status_t stage() noexcept {
            if (staging_ == staging_t::staged_k) return operation_not_permitted_k;

            // First, check if we have any collisions by validating watches.
            auto &store = store_ref();
            if (status_t const validated = validate_watches_(); failed(validated)) return validated;

            // Merge our current nodes into the store.
            // The visibility will be updated later in the `commit`.
            store.entries_.merge(changes_);
            staging_ = staging_t::staged_k;
            return success_k;
        }

        /**
         *  @brief Resets the transaction to a clean state, discarding all changes and watches. A
         *      staged transaction has its staged changes taken back out of the main store. A new
         *      generation is assigned for reuse of this transaction.
         *
         *  @return Always succeeds.
         */
        status_t reset() noexcept {
            // If the transaction was "staged",
            // we must delete all the entries.
            auto &store = store_ref();
            if (staging_ == staging_t::staged_k) unstage_();

            watches_.clear();
            changes_.clear();
            changed_identifiers_.clear();
            staging_ = staging_t::pending_k;
            generation_ = store.next_generation_();
            return success_k;
        }

        /**
         *  @brief Rolls back a staged transaction, moving its changes from the store back into it.
         *      Only valid on a staged transaction; watches persist across rollback for a retry.
         *
         *  New generation is assigned.
         *
         *  @par Statuses:
         *  - @c operation_not_permitted_k The transaction is not staged.
         */
        status_t rollback() noexcept {
            if (staging_ != staging_t::staged_k) return operation_not_permitted_k;

            // Transaction was staged, we must extract all the entries back
            auto &store = store_ref();

            // Entries are keyed by identifier and generation, and this transaction is about to take a
            // new generation, so each is re-stamped while it is out of any container. The changed
            // identifiers are deliberately kept: these keys are still going to be written, and commit
            // walks that list to find what to publish.
            generation_t const resumed = store.next_generation_();
            status_t result = success_k;
            for (auto const &identifier : changed_identifiers_) {
                dated_identifier<identifier_t const &> dated {identifier, generation_};
                auto source = store.entries_.find(dated);
                // A version that is absent cannot be handed back, and the pending write it
                // carried is gone, so the rollback reports that rather than quietly dropping it.
                if (source == store.entries_.end()) {
                    // Touching one key twice lists it twice, and the second pass finds the version
                    // already pulled back into the change set rather than a loss.
                    if (changes_.find(dated_identifier<identifier_t const &> {identifier, resumed}) == changes_.end())
                        result = status_t::consistency_k;
                    continue;
                }
                auto detached = store.entries_.extract(source);
                detached.value().generation = resumed;
                changes_.insert(std::move(detached));
            }

            // Preserve watches_ for future stage operations (read watches persist across rollback)
            staging_ = staging_t::pending_k;
            generation_ = resumed;
            return result;
        }

        /**
         *  @brief Whether this transaction can still publish its staged changes, before any write.
         *
         *  A watch is asked again here as well as at staging: another transaction may have
         *  committed over a watched key while this one sat staged, and publishing on top of it
         *  would be the lost update the watch was taken to prevent. Nothing is written until this
         *  answers, so a refusal leaves the transaction staged and retryable - and a caller
         *  spreading one commit across several stores asks every one before any of them writes.
         *
         *  @par Statuses:
         *  - @c operation_not_permitted_k Nothing was staged.
         *  - @c read_conflict_k A watched key moved under this transaction.
         */
        status_t validate_for_commit() const noexcept {
            if (staging_ != staging_t::staged_k) return operation_not_permitted_k;
            return validate_watches_();
        }

        /** Nothing to give back, since a validation here keeps no lock. */
        void release_validation() const noexcept {}

        /**
         *  @brief Makes every staged version visible, which cannot fail and cannot refuse.
         *
         *  The second half of a commit, split out because a caller spanning several stores has to
         *  know that once the first of them writes, none of the rest can turn back. It draws its
         *  own stamp rather than taking one, because these stores join no shared order - each
         *  orders its own versions, and a caller spanning several of them is buying atomicity of
         *  the decision, not one instant across all of them.
         *
         *  Unmasking cannot report a missing version here. Every path that removes an entry leaves
         *  a staged one alone: an erase retires only the published version, reclamation passes over
         *  any entry still carrying one, another transaction's unmasking walks only visible
         *  versions, and @c clear refuses outright while one is outstanding. So a version staged by
         *  this transaction is still where staging put it, so the outcome is an assertion.
         *
         *  @warning Only called right after @c validate_for_commit answered success.
         */
        void publish_under() noexcept {
            assert(staging_ == staging_t::staged_k && "publishing what was never staged");
            auto &store = store_ref();
            commit_stamp_t const stamp = store.next_commit_stamp_();
            for (auto const &identifier : changed_identifiers_) {
                auto range = store.entries_.equal_range(identifier);
                [[maybe_unused]] auto const outcome =
                    store.unmask_and_compact_(range.first, range.second, generation_, stamp);
                assert(outcome != unmask_outcome_t::version_missing_k &&
                       "a staged version vanished before it published");
            }

            changed_identifiers_.clear();
            changes_.clear();
            watches_.clear();
            generation_ = store.next_generation_();
            staging_ = staging_t::pending_k;
        }

        /**
         *  @brief Validates then publishes: the whole commit for a caller spanning one store.
         *
         *  @par Statuses:
         *  - @c operation_not_permitted_k Nothing was staged.
         *  - @c read_conflict_k A watched key moved under this transaction.
         */
        status_t commit() noexcept {
            if (status_t const permitted = validate_for_commit(); failed(permitted)) return permitted;
            publish_under();
            return success_k;
        }
    };

  private:
    /** Every version of every key in one ordered set, which is what makes this the oracle. */
    entry_set_t entries_ {};

    /** Dates a transaction's private versions; unique across concurrent openers. */
    alignas(atomic_alignment<generation_t>) generation_t generation_ {0};

    /** Draws the commit stamps this store publishes at, which order visibility. */
    alignas(atomic_alignment<generation_t>) generation_t commits_ {0};

    /** Published entries a reader would see, tombstones excluded, which @c size() answers. */
    std::size_t live_count_ {0};

    friend class transaction_t;

    /**
     *  @brief Hands out the next version stamp, which must be unique across concurrent openers.
     *
     *  Relaxed suffices because one location has a total modification order, which is all
     *  uniqueness needs; a stamp is compared by value - @c > when walking a chain, @c == when
     *  validating a watch - and never used to order memory. Publishing what a generation tags is
     *  the partition lock's job.
     */
    generation_t next_generation_() noexcept {
        generation_t const stamp = atomic_add_fetch<atomic_reference_, generation_t>(generation_, 1);
        // Every entry is stamped from here, so this is the one place that can promise no stored
        // entry carries `absent_generation_k` - the value a watch on a missing key is anchored to.
        assert(stamp != absent_generation_k);
        return stamp;
    }

    /**
     *  @brief Hands out the stamp a write becomes visible under, the store's only ordering.
     *
     *  Drawn once per commit rather than once per write, so every key one transaction touched
     *  becomes visible under the same number and a reader can never see half of it. Counted apart
     *  from @c generation_, which dates a transaction's opening, not what is current.
     */
    commit_stamp_t next_commit_stamp_() noexcept {
        return static_cast<commit_stamp_t>(atomic_add_fetch<atomic_reference_, generation_t>(commits_, 1));
    }

    /**
     *  @brief Internal API: Finds the latest visible entry and invokes callback with
     *      @c versioned_entry_t const &. Used by internal methods that need access to the
     *      generation, presence and commit stamp.
     *
     *  Only considers visible entries (committed/staged).
     *
     *  @param[in] comparable Object comparable to @c value_t and convertible to @c identifier_t.
     *  @param[in] callback_found Callback to receive a @c versioned_entry_t const &. Must be
     *      @c noexcept.
     *  @param[in] callback_missing Callback triggered if nothing was found. Must be @c noexcept.
     */
    template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
              typename callback_missing_type_ = no_op_t>
    void find_visible_entry_(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                             callback_missing_type_ &&callback_missing = {}) const noexcept {

        static_assert(is_safe_callback_for<callback_found_type_, versioned_entry_t const &>,
                      "callback_found runs in noexcept code, so it takes versioned_entry_t const & and never throws");
        static_assert(is_safe_callback<callback_missing_type_>,
                      "callback_missing runs in noexcept code, so it must never throw");

        auto range = entries_.equal_range(std::forward<comparable_type_>(comparable));

        // Skip all the invisible entries
        while (range.first != range.second && !visible_now(range.first->committed)) ++range.first;

        if (range.first != range.second && range.first->presence == presence_t::present_k) callback_found(*range.first);
        else callback_missing();
    }

    /**
     *  @brief The version a watch is validated against: the one carrying the newest commit stamp.
     *
     *  A version nobody has committed carries no stamp, so it cannot answer here - which is what
     *  lets a transaction validate through another's staging window instead of being turned away by
     *  a write that may yet be rolled back. A committed tombstone is handed over as it stands, and
     *  @c watch_shape_of is what turns it into the shape a watch is compared against.
     *
     *  @param[in] comparable Object comparable to @c value_t and convertible to @c identifier_t.
     *  @param[in] callback_found Callback to receive a @c versioned_entry_t const &. Must be
     *      @c noexcept.
     *  @param[in] callback_missing Callback triggered if nothing was found. Must be @c noexcept.
     */
    template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
              typename callback_missing_type_ = no_op_t>
    void find_committed_entry_(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                               callback_missing_type_ &&callback_missing = {}) const noexcept {
        auto range = entries_.equal_range(std::forward<comparable_type_>(comparable));

        entry_iterator_t committed = range.second;
        for (auto it = range.first; it != range.second; ++it) {
            if (!visible_now(it->committed)) continue;
            if (committed == range.second || it->committed > committed->committed) committed = it;
        }

        // Invoke whichever callback matches the outcome.
        if (committed == range.second) callback_missing();
        else callback_found(*committed);
    }

    /**
     *  @brief Drops every published entry in [ @p begin, @p end), leaving others' staged ones.
     *  @note Only entries a reader could have seen reach @p callback: a published tombstone is
     *      erased silently, since reporting it would hand the caller a key already reported gone.
     */
    template <typename callback_type_ = no_op_t>
    void erase_visible_(entry_iterator_t begin, entry_iterator_t end, callback_type_ &&callback = {}) noexcept {
        entry_iterator_t current = begin;
        while (current != end)
            if (visible_now(current->committed)) {
                if (current->presence == presence_t::present_k) callback(current->payload);
                live_count_ -= current->presence != presence_t::erased_k;
                current = entries_.erase(current);
            }
            else ++current;
    }

    /**
     *  @brief Erases the committed tombstones in [ @p begin, @p end), which nothing else reclaims.
     *
     *  A published tombstone answers every read as absence, yet a single-key @c erase declines to
     *  touch it and only a later write to the same key overwrites it. Staged entries belong to
     *  transactions still running and are left alone. The ordered core erases in place, so no
     *  intermediate buffer of doomed keys is needed.
     */
    [[nodiscard]] std::size_t vacuum_between_(entry_iterator_t begin, entry_iterator_t end) noexcept {
        std::size_t reclaimed = 0;
        entry_iterator_t current = begin;
        while (current != end)
            if (visible_now(current->committed) && current->presence == presence_t::erased_k) {
                current = entries_.erase(current);
                ++reclaimed;
            }
            else ++current;
        return reclaimed;
    }

    /**
     *  @brief Publishes the version stamped @p generation_to_unmask, dropping other visible ones.
     *  @return Whether that version was there to publish, which a commit reports to its caller.
     *
     *  The unmasked entry survives wherever it sits in the order. Keeping whichever came last would
     *  erase it again whenever a higher-generation revision is already published, which is what a
     *  transaction opening early and committing late produces.
     */
    unmask_outcome_t unmask_and_compact_(entry_iterator_t begin, entry_iterator_t end,
                                         generation_t generation_to_unmask, commit_stamp_t stamp) noexcept {
        // Every other published revision gives way; other transactions' staged ones are untouched.
        auto outcome = unmask_outcome_t::version_missing_k;
        entry_iterator_t current = begin;
        while (current != end) {
            entry_iterator_t next = current;
            ++next;
            if (current->generation == generation_to_unmask) {
                if (!visible_now(current->committed)) {
                    live_count_ += current->presence != presence_t::erased_k;
                    const_cast<commit_stamp_t &>(current->committed) = stamp;
                    outcome = unmask_outcome_t::unmasked_k;
                }
                // Listing one key twice makes the second pass find a version this commit already
                // published, which is settled rather than missing.
                else outcome = unmask_outcome_t::already_published_k;
            }
            else if (visible_now(current->committed)) {
                live_count_ -= current->presence != presence_t::erased_k;
                entries_.erase(current);
            }
            current = next;
        }
        return outcome;
    }

    /** The visible element under @p comparable, or @c entries_.end() when the key is not there. */
    template <typename comparable_type_ = identifier_t>
    [[nodiscard]] entry_iterator_t find_visible_present_(comparable_type_ &&comparable) noexcept {
        auto range = entries_.equal_range(std::forward<comparable_type_>(comparable));
        while (range.first != range.second && !visible_now(range.first->committed)) ++range.first;
        if (range.first == range.second || range.first->presence != presence_t::present_k) return entries_.end();
        return range.first;
    }

    /**
     *  @brief Writes @p element as a commit of its own and drops the visible version it replaces.
     *
     *  @param[in] callback_stored Invoked with the stored element once it is visible. Must be
     *      @c noexcept.
     *  @param[in] callback_replaced Invoked with the element it displaced, if a reader could see
     *      one. Must be @c noexcept.
     */
    template <typename callback_stored_type_ = no_op_t, typename callback_replaced_type_ = no_op_t>
    status_t publish_alone_(value_t &&element, callback_stored_type_ &&callback_stored = {},
                            callback_replaced_type_ &&callback_replaced = {}) noexcept {
        generation_t const generation = next_generation_();
        commit_stamp_t const stamp = next_commit_stamp_();
        return invoke_safely([&]() {
            auto entry = versioned_entry_t {std::move(element)};
            entry.generation = generation;
            entry.presence = presence_t::present_k;
            entry.committed = stamp;
            auto range_end = entries_.insert(std::move(entry)).first;
            auto range_start = entries_.lower_bound(range_end->payload);
            ++live_count_;
            erase_visible_(range_start, range_end, callback_replaced);
            callback_stored(range_end->payload);
        });
    }

    /**
     *  @brief Atomically inserts or assigns a collection of entries.
     *
     *  Either all entries will be inserted/assigned, or all will fail. This operation is identical
     *  to creating and committing a transaction with all the same elements put into it.
     *
     *  @section reference_store_why_not_take_r_value Why not take R-Value?
     *
     *  We want this operation to be consistent, as the rest of the container, so we need a place to
     *  return all the objects, if the operation fails. With R-Value, the batch would be lost.
     *
     *  The import itself cannot fail: every node was already allocated into @p sources, and
     *  splicing it across only relinks pointers. Whatever can run out of memory has done so by now,
     *  which is what makes the all-or-nothing claim above hold.
     *
     *  @param[in,out] sources Collection of entries to import, left empty.
     */
    void insert_or_assign_(entry_set_t &sources) noexcept {
        for (auto source = sources.begin(); source != sources.end();) {
            bool const should_compact = visible_now(source->committed);
            live_count_ += should_compact && source->presence != presence_t::erased_k;
            auto source_node = sources.extract(source++);
            auto range_end = entries_.insert(std::move(source_node)).position;
            if (should_compact) {
                auto range_start = entries_.lower_bound(range_end->payload);
                erase_visible_(range_start, range_end);
            }
        }
    }

#pragma endregion Type Definitions

#pragma region Constructors and Assignment

  public:
    /** Empty and nothrow where the set's sentinel allocates nothing, so a failed @c make binds. */
    reference_store() noexcept(std::is_nothrow_default_constructible_v<entry_set_t>)
        requires std::is_default_constructible_v<comparator_t>
    {}

    /** Seeds the comparator, which an instance carrying state or a dispatch pointer needs. */
    explicit reference_store(comparator_t const &comparator) noexcept(false)
        : entries_(versioned_comparator_t(comparator)) {}
    reference_store(reference_store const &) = delete;
    reference_store(reference_store &&) noexcept = default;
    reference_store &operator=(reference_store const &) = delete;
    reference_store &operator=(reference_store &&) noexcept = default;

#pragma endregion Constructors and Assignment

#pragma region Capacity

    /**
     *  @brief Returns the number of visible (committed) non-deleted elements in the container.
     *  @return Number of elements.
     */
    [[nodiscard]] std::size_t size() const noexcept { return live_count_; }

    /**
     *  @brief Checks if the container has no visible elements.
     *  @return True if empty, false otherwise.
     */
    [[nodiscard]] bool empty() const noexcept { return size() == 0; }

    /**
     *  @brief Returns the number of elements with key equal to the specified argument. For
     *      unique-key containers like this, returns either 0 or 1.
     *
     *  @param[in] comparable Object comparable to @c value_t and convertible to @c identifier_t.
     *  @return Number of elements with key equal to @p comparable (0 or 1).
     */
    template <typename comparable_type_ = identifier_t>
    expected<std::size_t> count(comparable_type_ &&comparable) const noexcept {
        auto range = entries_.equal_range(std::forward<comparable_type_>(comparable));
        while (range.first != range.second && !visible_now(range.first->committed)) ++range.first;
        bool const present = range.first != range.second && range.first->presence == presence_t::present_k;
        return present ? std::size_t {1} : std::size_t {0};
    }

#pragma endregion Capacity

#pragma region Observers

    /** Builds a store around a specific comparator, for comparators that carry state. */
    static expected<store_t> make(comparator_t const &comparator) noexcept { return store_t {comparator}; }

    /**
     *  @brief Factory method to create a new transactional set without throwing exceptions. Returns
     *      error status on allocation failure.
     *
     *  @return Container instance.
     */
    static expected<store_t> make() noexcept {
        expected<store_t> opt_store;
        auto status = invoke_safely([&]() { opt_store = store_t {}; });
        if (failed(status)) return status;
        return opt_store;
    }

#pragma endregion Observers

#pragma region Transaction Management

    /**
     *  @brief Creates a new transaction with a fresh generation number, resettable and reusable
     *      after commit or rollback to avoid reallocations. Returns an error on allocation failure.
     *
     *  @return Transaction instance.
     */
    expected<transaction_t> transaction() noexcept {
        expected<transaction_t> opt_txn;
        // The constructor is private, so `emplace` cannot reach it; build here, where we are a friend.
        auto status = invoke_safely([&]() { opt_txn = transaction_t {*this}; });
        if (failed(status)) return status;
        return opt_txn;
    }

#pragma endregion Transaction Management

#pragma region Modifiers

    /**
     *  @brief Atomically inserts an element, refusing the key that is already there.
     *
     *  @param[in] element Element to insert (moved into the container).
     *  @param[in] callback_inserted Invoked with the stored element. Must be @c noexcept.
     *  @param[in] callback_existing Invoked with the element already under the key, which keeps its
     *      value. Must be @c noexcept.
     *
     *  @par Statuses:
     *  - @c key_already_exists_k The key is taken.
     */
    template <typename callback_inserted_type_ = no_op_t, typename callback_existing_type_ = no_op_t>
    status_t insert(value_t &&element, callback_inserted_type_ &&callback_inserted = {},
                    callback_existing_type_ &&callback_existing = {}) noexcept {

        static_assert(is_safe_callback_for<callback_existing_type_, value_t const &>,
                      "callback_existing runs in noexcept code, so it takes value_t const & and never throws");
        static_assert(is_safe_callback_for<callback_inserted_type_, value_t const &>,
                      "callback_inserted runs in noexcept code, so it takes value_t const & and never throws");

        if (auto const existing = find_visible_present_(mapping_key_or_itself(element)); existing != entries_.end()) {
            callback_existing(existing->payload);
            return key_already_exists_k;
        }
        return publish_alone_(std::move(element), callback_inserted);
    }

    /**
     *  @brief Atomically inserts an element, leaving the key that is already there untouched.
     *
     *  @param[in] element Element to insert (moved into the container).
     *  @param[in] callback_inserted Invoked with the stored element. Must be @c noexcept.
     *  @param[in] callback_existing Invoked with the element already under the key, which keeps its
     *      value. Must be @c noexcept.
     */
    template <typename callback_inserted_type_ = no_op_t, typename callback_existing_type_ = no_op_t>
    status_t insert_if_missing(value_t &&element, callback_inserted_type_ &&callback_inserted = {},
                               callback_existing_type_ &&callback_existing = {}) noexcept {

        static_assert(is_safe_callback_for<callback_existing_type_, value_t const &>,
                      "callback_existing runs in noexcept code, so it takes value_t const & and never throws");
        static_assert(is_safe_callback_for<callback_inserted_type_, value_t const &>,
                      "callback_inserted runs in noexcept code, so it takes value_t const & and never throws");

        if (auto const existing = find_visible_present_(mapping_key_or_itself(element)); existing != entries_.end()) {
            callback_existing(existing->payload);
            return success_k;
        }
        return publish_alone_(std::move(element), callback_inserted);
    }

    /**
     *  @brief Atomically writes an element, taking the key whether or not it was there.
     *
     *  @param[in] element Element to insert or assign (moved into the container).
     *  @param[in] callback_inserted Invoked with the stored element when the key was free. Must be
     *      @c noexcept.
     *  @param[in] callback_existing Invoked with the element that was replaced. Must be
     *      @c noexcept.
     */
    template <typename callback_inserted_type_ = no_op_t, typename callback_existing_type_ = no_op_t>
    status_t insert_or_assign(value_t &&element, callback_inserted_type_ &&callback_inserted = {},
                              callback_existing_type_ &&callback_existing = {}) noexcept {

        static_assert(is_safe_callback_for<callback_existing_type_, value_t const &>,
                      "callback_existing runs in noexcept code, so it takes value_t const & and never throws");
        static_assert(is_safe_callback_for<callback_inserted_type_, value_t const &>,
                      "callback_inserted runs in noexcept code, so it takes value_t const & and never throws");

        // The element that gives way is reported by the compaction itself, which is also what decides
        // whether there was one - so nothing has to probe for the key before the write.
        bool replaced = false;
        return publish_alone_(
            std::move(element),
            [&](value_t const &stored) noexcept {
                if (!replaced) callback_inserted(stored);
            },
            [&](value_t const &previous) noexcept {
                replaced = true;
                callback_existing(previous);
            });
    }

    /**
     *  @brief Alias for @c insert_or_assign(). Atomically inserts or updates an element.
     *  @param[in] element Element to insert or assign (moved into the container).
     */
    status_t upsert(value_t &&element) noexcept { return insert_or_assign(std::move(element)); }

    /**
     *  @brief Atomically writes an element, refusing a key that is not already there. The strict
     *      counterpart to @c insert_or_assign(), which takes the key either way.
     *
     *  @param[in] element Element to write (moved into the container when the key is present).
     *
     *  @par Statuses:
     *  - @c key_not_found_k The key is missing.
     */
    status_t update(value_t &&element) noexcept {
        if (find_visible_present_(mapping_key_or_itself(element)) == entries_.end()) return key_not_found_k;
        return insert_or_assign(std::move(element));
    }

    /** Deleted, use @c insert_if_missing() instead. @c std::map::try_emplace() does not name its
     *  insert failure strategy, so this type spells out three alternatives: @c insert() fails on an
     *  existing key, @c insert_if_missing() skips it, and @c insert_or_assign() overwrites it. */
    template <typename... args_types_>
    status_t try_emplace(args_types_ &&...) noexcept = delete;

    /**
     *  @brief Atomically inserts or assigns a batch of elements. Either all succeed or all fail.
     *      Iterator dereferencing should return R-value references (use
     *      @c std::make_move_iterator()).
     *
     *  @param[in] begin Iterator to the first element.
     *  @param[in] end Iterator past the last element.
     */
    template <a_readable_iterator elements_begin_type_,
              an_iterator_sentinel<elements_begin_type_> elements_end_type_ = elements_begin_type_>
    status_t insert_or_assign(elements_begin_type_ begin, elements_end_type_ end) noexcept {
        generation_t const generation = next_generation_();
        commit_stamp_t const stamp = next_commit_stamp_();

        // Staging and importing share one guarded scope, so the batch never has to outlive it and
        // never has to be handed to `expected`, whose values must move without throwing - something
        // only libstdc++ and libc++ promise for `std::set`.
        return invoke_safely([&]() {
            entry_set_t batch;
            for (; begin != end; ++begin) {
                auto iterator = batch.emplace(*begin).first;
                const_cast<generation_t &>(iterator->generation) = generation;
                const_cast<commit_stamp_t &>(iterator->committed) = stamp;
                const_cast<presence_t &>(iterator->presence) = presence_t::present_k;
            }
            insert_or_assign_(batch);
        });
    }

    /**
     *  @brief Alias for batch @c insert_or_assign(), atomically inserting or assigning a batch.
     *  @param[in] begin Iterator to the first element.
     *  @param[in] end Iterator past the last element.
     */
    template <a_readable_iterator elements_begin_type_,
              an_iterator_sentinel<elements_begin_type_> elements_end_type_ = elements_begin_type_>
    status_t upsert(elements_begin_type_ begin, elements_end_type_ end) noexcept {
        return insert_or_assign(begin, end);
    }

    /**
     *  @brief Atomically inserts a batch, leaving already-present keys untouched.
     *  @param[in] begin Iterator to the first element.
     *  @param[in] end Iterator past the last element.
     *
     *  @par Statuses:
     *  - Any status the element's or the key's @c copy returns passes through unchanged.
     */
    template <a_readable_iterator elements_begin_type_,
              an_iterator_sentinel<elements_begin_type_> elements_end_type_ = elements_begin_type_>
    status_t insert_if_missing(elements_begin_type_ begin, elements_end_type_ end) noexcept {
        auto maybe_txn = transaction();
        if (!maybe_txn) return status_t::out_of_memory_heap_k;
        auto &transaction = *maybe_txn;
        status_t const staged = stage_each<value_t>(begin, end, [&](value_t &&candidate) noexcept {
            return transaction.insert_if_missing(std::move(candidate));
        });
        if (failed(staged)) return staged;
        if (status_t const sealed = transaction.stage(); failed(sealed)) return sealed;
        return transaction.commit();
    }

    /**
     *  @brief Atomically writes a batch, refusing the group if any key is absent.
     *
     *  Nothing is written unless all of it is.
     *
     *  @param[in] begin Iterator to the first element.
     *  @param[in] end Iterator past the last element.
     *
     *  @par Statuses:
     *  - @c key_not_found_k Any key is absent.
     *  - Any status the key's @c copy returns passes through unchanged.
     */
    template <a_readable_iterator elements_begin_type_,
              an_iterator_sentinel<elements_begin_type_> elements_end_type_ = elements_begin_type_>
    status_t update(elements_begin_type_ begin, elements_end_type_ end) noexcept {
        auto maybe_txn = transaction();
        if (!maybe_txn) return status_t::out_of_memory_heap_k;
        auto &transaction = *maybe_txn;
        for (; begin != end; ++begin) {
            value_t candidate(*begin);
            if (find_visible_present_(mapping_key_or_itself(candidate)) == entries_.end()) return key_not_found_k;
            if (auto status = transaction.upsert(std::move(candidate)); failed(status)) return status;
        }
        if (auto status = transaction.stage(); failed(status)) return status;
        return transaction.commit();
    }

#pragma endregion Modifiers

#pragma region Lookup

    /**
     *  @brief Finds a member @b equal to the given @p comparable.
     *
     *  @param[in] comparable Object comparable to @c value_t and convertible to @c identifier_t.
     *  @param[in] callback_found Callback to receive an @c value_t const &. Must be @c noexcept.
     *  @param[in] callback_missing Callback triggered if nothing was found. Must be @c noexcept.
     */
    template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
              typename callback_missing_type_ = no_op_t>
    status_t find(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                  callback_missing_type_ &&callback_missing = {}) const noexcept {

        static_assert(is_safe_callback_for<callback_found_type_, value_t const &>,
                      "callback_found runs in noexcept code, so it takes value_t const & and never throws");
        static_assert(is_safe_callback<callback_missing_type_>,
                      "callback_missing runs in noexcept code, so it must never throw");

        find_visible_entry_(
            std::forward<comparable_type_>(comparable),
            [&](versioned_entry_t const &entry) noexcept { callback_found(entry.payload); },
            std::forward<callback_missing_type_>(callback_missing));
        return success_k;
    }

    /**
     *  @brief Copies out the member equal to @p comparable, for callers that cannot use a callback.
     *
     *  @param[in] comparable Object comparable to @c value_t and convertible to @c identifier_t.
     *  @return The copied element.
     *
     *  @par Statuses:
     *  - @c key_not_found_k No visible member equals @p comparable.
     *  - Any status the element's @c copy returns passes through unchanged.
     */
    template <typename comparable_type_ = identifier_t>
    expected<value_t> find_copy(comparable_type_ &&comparable) const noexcept {
        expected<value_t> result {status_t::key_not_found_k};
        status_t const looked_up = find(
            std::forward<comparable_type_>(comparable),
            [&](value_t const &value) noexcept { result = copy_safely(value); }, no_op_t {});
        if (failed(looked_up)) return looked_up;
        return result;
    }

    /**
     *  @brief Checks if a member @b equal to the given @p comparable exists. Convenience wrapper
     *      around @c find() for existence checks.
     *
     *  @param[in] comparable Object comparable to @c value_t and convertible to @c identifier_t.
     *  @return True if the element exists, false otherwise.
     */
    template <typename comparable_type_ = identifier_t>
    expected<bool> contains(comparable_type_ &&comparable) const noexcept {
        bool present = false;
        status_t const answered = find(
            std::forward<comparable_type_>(comparable), [&](value_t const &) noexcept { present = true; }, no_op_t {});
        if (failed(answered)) return answered;
        return present;
    }

    /**
     *  @brief Finds the first member @b greater or equal to the given @p comparable.
     *
     *  @param[in] comparable Object comparable to @c value_t and convertible to @c identifier_t.
     *  @param[in] callback_found Callback to receive an @c value_t const &. Must be @c noexcept.
     *  @param[in] callback_missing Callback triggered if nothing was found. Must be @c noexcept.
     */
    template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
              typename callback_missing_type_ = no_op_t>
    status_t lower_bound(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                         callback_missing_type_ &&callback_missing = {}) const noexcept {

        static_assert(is_safe_callback_for<callback_found_type_, value_t const &>,
                      "callback_found runs in noexcept code, so it takes value_t const & and never throws");
        static_assert(is_safe_callback<callback_missing_type_>,
                      "callback_missing runs in noexcept code, so it must never throw");

        auto iterator = entries_.lower_bound(std::forward<comparable_type_>(comparable));

        // Skip all the invisible entries
        while (iterator != entries_.end() &&
               (!visible_now(iterator->committed) || iterator->presence == presence_t::erased_k))
            ++iterator;

        iterator != entries_.end() ? callback_found(iterator->payload) : callback_missing();
        return success_k;
    }

    /**
     *  @brief Finds the first member @b greater than the given @p comparable.
     *
     *  @param[in] comparable Object comparable to @c value_t and convertible to @c identifier_t.
     *  @param[in] callback_found Callback to receive an @c value_t const &. Must be @c noexcept.
     *  @param[in] callback_missing Callback triggered if nothing was found. Must be @c noexcept.
     */
    template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
              typename callback_missing_type_ = no_op_t>
    status_t upper_bound(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                         callback_missing_type_ &&callback_missing = {}) const noexcept {

        static_assert(is_safe_callback_for<callback_found_type_, value_t const &>,
                      "callback_found runs in noexcept code, so it takes value_t const & and never throws");
        static_assert(is_safe_callback<callback_missing_type_>,
                      "callback_missing runs in noexcept code, so it must never throw");

        auto iterator = entries_.upper_bound(std::forward<comparable_type_>(comparable));

        // Skip all the invisible entries
        while (iterator != entries_.end() &&
               (!visible_now(iterator->committed) || iterator->presence == presence_t::erased_k))
            ++iterator;

        iterator != entries_.end() ? callback_found(iterator->payload) : callback_missing();
        return success_k;
    }

    /**
     *  @brief Copies out the first visible element ordered at or after @p comparable.
     *
     *  @par Statuses:
     *  - @c key_not_found_k No visible element orders at or after @p comparable.
     *  - Any status the element's @c copy returns passes through unchanged.
     */
    template <typename comparable_type_ = identifier_t>
    expected<value_t> lower_bound_copy(comparable_type_ &&comparable) const noexcept {
        expected<value_t> result {status_t::key_not_found_k};
        status_t const bounded = lower_bound(
            std::forward<comparable_type_>(comparable),
            [&](value_t const &value) noexcept { result = copy_safely(value); }, no_op_t {});
        if (failed(bounded)) return bounded;
        return result;
    }

    /**
     *  @brief Copies out the first visible element ordered strictly after @p comparable.
     *
     *  @par Statuses:
     *  - @c key_not_found_k No visible element orders after @p comparable.
     *  - Any status the element's @c copy returns passes through unchanged.
     */
    template <typename comparable_type_ = identifier_t>
    expected<value_t> upper_bound_copy(comparable_type_ &&comparable) const noexcept {
        expected<value_t> result {status_t::key_not_found_k};
        status_t const bounded = upper_bound(
            std::forward<comparable_type_>(comparable),
            [&](value_t const &value) noexcept { result = copy_safely(value); }, no_op_t {});
        if (failed(bounded)) return bounded;
        return result;
    }

    /**
     *  @brief Finds all elements equal to a single key. Invokes callback for each matching element.
     *      For sets with unique keys, this returns at most one element (0 or 1).
     *
     *  @param[in] comparable Object comparable to @c value_t and convertible to @c identifier_t.
     *  @param[in] callback Callback invoked for each element equal to the key. Must be @c noexcept.
     *  @note A callback answering @c walk_control_t stops the walk where it says to.
     */
    template <typename comparable_type_ = identifier_t, typename callback_type_ = no_op_t>
    status_t equal_range(comparable_type_ &&comparable, callback_type_ &&callback) const noexcept {
        auto range = entries_.equal_range(std::forward<comparable_type_>(comparable));

        // Iterate through all entries with this key (should be at most one visible)
        for (auto version = range.first; version != range.second; ++version) {
            if (!visible_now(version->committed) || version->presence != presence_t::present_k) continue;
            if (hand_over(callback, version->payload) == walk_control_t::halt_k) return success_k;
        }
        return success_k;
    }

#pragma endregion Lookup

#pragma region Order Statistics

    /**
     *  @brief Hands @p callback_found the zero-based @p ordinal -th smallest visible element.
     *
     *  A linear walk of the whole store, and deliberately so: this is the oracle the ranked engines
     *  are checked against, so it is written to be obviously right rather than fast. Nothing here
     *  is augmented, and an ordinal read from a plain ordered walk cannot disagree with the walk.
     *
     *  @param[in] ordinal Zero-based position among the visible elements.
     *  @param[in] callback_found Callback to receive a <tt>value_t const &</tt>. Must be
     *      @c noexcept.
     *  @param[in] callback_missing Callback triggered when fewer elements are visible. Must be
     *      @c noexcept.
     */
    template <typename callback_found_type_ = no_op_t, typename callback_missing_type_ = no_op_t>
    status_t select(std::size_t ordinal, callback_found_type_ &&callback_found,
                    callback_missing_type_ &&callback_missing = {}) const noexcept {

        static_assert(is_safe_callback_for<callback_found_type_, value_t const &>,
                      "callback_found runs in noexcept code, so it takes value_t const & and never throws");
        static_assert(is_safe_callback<callback_missing_type_>,
                      "callback_missing runs in noexcept code, so it must never throw");

        std::size_t visible_index = 0;
        for (auto iterator = entries_.begin(); iterator != entries_.end(); ++iterator) {
            if (!visible_now(iterator->committed) || iterator->presence != presence_t::present_k) continue;
            if (visible_index == ordinal) {
                callback_found(iterator->payload);
                return success_k;
            }
            ++visible_index;
        }
        callback_missing();
        return success_k;
    }

    /**
     *  @brief Hands @p callback_found how many visible elements the store orders before
     *      @p comparable. A linear walk, for the reason @c select() takes one.
     *
     *  @param[in] comparable Object comparable to @c value_t and convertible to @c identifier_t.
     *  @param[in] callback_found Callback to receive a @c std::size_t. Must be @c noexcept.
     *  @param[in] callback_missing Callback triggered when @p comparable is not visible. Must be
     *      @c noexcept.
     */
    template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
              typename callback_missing_type_ = no_op_t>
    status_t rank(comparable_type_ &&comparable, callback_found_type_ &&callback_found,
                  callback_missing_type_ &&callback_missing = {}) const noexcept {

        static_assert(is_safe_callback_for<callback_found_type_, std::size_t>,
                      "callback_found runs in noexcept code, so it takes std::size_t and never throws");
        static_assert(is_safe_callback<callback_missing_type_>,
                      "callback_missing runs in noexcept code, so it must never throw");

        // `comparable` is read twice below, so it stays an lvalue rather than being forwarded away.
        auto const boundary = entries_.lower_bound(comparable);
        std::size_t preceding = 0;
        for (auto iterator = entries_.begin(); iterator != boundary; ++iterator)
            if (visible_now(iterator->committed) && iterator->presence == presence_t::present_k) ++preceding;

        auto const matches = entries_.equal_range(comparable);
        for (auto iterator = matches.first; iterator != matches.second; ++iterator)
            if (visible_now(iterator->committed) && iterator->presence == presence_t::present_k) {
                callback_found(preceding);
                return success_k;
            }
        callback_missing();
        return success_k;
    }

#pragma endregion Order Statistics

#pragma region Enumeration

    /**
     *  @brief Hands @p callback every element the store shows, in the order the core holds them.
     *
     *  The one walk an unordered core can offer, so it promises no ordering even where the core has
     *  one. Every element a @c find would answer with at the moment of the call is visited
     *  @b exactly @b once - a committed tombstone and every version no commit has published yet are
     *  both left out. Nothing may write to the store while the walk runs.
     *
     *  @param[in] callback Callback invoked for each element. Must be @c noexcept.
     *  @note A callback answering @c walk_control_t stops the walk where it says to.
     */
    template <typename callback_type_ = no_op_t>
    status_t for_each(callback_type_ &&callback) const noexcept {
        static_assert(is_safe_callback_for<callback_type_, value_t const &>,
                      "the callback runs in noexcept code, so it takes value_t const & and never throws");

        for (auto iterator = entries_.begin(); iterator != entries_.end(); ++iterator) {
            if (!visible_now(iterator->committed) || iterator->presence != presence_t::present_k) continue;
            if (hand_over(callback, iterator->payload) == walk_control_t::halt_k) return success_k;
        }
        return success_k;
    }

#pragma endregion Enumeration

#pragma region Range Operations

    /**
     *  @brief Iterates over all entries in the range [ @p lower, @p upper). Const version. Unlike
     *      @c equal_range(), this takes two keys and returns all entries between them.
     *
     *  @param[in] lower Lower bound (inclusive).
     *  @param[in] upper Upper bound (exclusive).
     *  @param[in] callback Callback invoked for each element in range. Must be @c noexcept.
     *  @note A callback answering @c walk_control_t stops the walk where it says to.
     */
    template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
              typename callback_type_ = no_op_t>
    status_t range(lower_type_ &&lower, upper_type_ &&upper, callback_type_ &&callback = {}) const noexcept {
        auto lower_iterator = entries_.lower_bound(std::forward<lower_type_>(lower));
        auto const upper_iterator = entries_.lower_bound(std::forward<upper_type_>(upper));
        for (; lower_iterator != upper_iterator; ++lower_iterator) {
            if (!visible_now(lower_iterator->committed) || lower_iterator->presence != presence_t::present_k) continue;
            if (hand_over(callback, lower_iterator->payload) == walk_control_t::halt_k) return success_k;
        }
        return success_k;
    }

    /**
     *  @brief Hands @p callback each visible member of [ @p lower, @p upper ) to revise and stamp.
     *
     *  @param[in] lower Lower bound (inclusive).
     *  @param[in] upper Upper bound (exclusive).
     *  @param[in] callback Invoked with <tt>identifier_t const &</tt> and <tt>mapped_t &</tt>. Must
     *      be @c noexcept.
     *  @return Always success here; the status is reported so a mutator that can fail on a sibling
     *      engine has the same channel on all three.
     */
    template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
              typename callback_type_ = no_op_t>
    status_t update_range(lower_type_ &&lower, upper_type_ &&upper, callback_type_ &&callback) noexcept
        requires a_mapping<value_t>
    {
        generation_t generation = next_generation_();
        auto lower_iterator = entries_.lower_bound(std::forward<lower_type_>(lower));
        auto const upper_iterator = entries_.lower_bound(std::forward<upper_type_>(upper));

        // The comparator breaks a key tie on the generation, so re-stamping an entry where it lies
        // reorders a live node under the set. Each one is detached, revised while it belongs to no
        // container, and parked until the walk is done - a re-stamped node sorts above its own older
        // versions, so putting it straight back would hand it to this same walk a second time.
        entry_set_t revised(entries_.key_comp(), entries_.get_allocator());
        while (lower_iterator != upper_iterator) {
            if (!visible_now(lower_iterator->committed) || lower_iterator->presence == presence_t::erased_k) {
                ++lower_iterator;
                continue;
            }
            auto detached = entries_.extract(lower_iterator++);
            callback(std::as_const(detached.value().payload.key), detached.value().payload.mapped);
            detached.value().generation = generation;
            revised.insert(std::move(detached));
        }
        entries_.merge(revised);
        return success_k;
    }

    /**
     *  @brief Erases a single entry matching the given @p comparable.
     *
     *  @param[in] comparable Object comparable to @c value_t and convertible to @c identifier_t.
     *  @param[in] callback_found Callback to receive the erased @c value_t const &. Must be
     *      @c noexcept.
     *  @param[in] callback_missing Callback triggered if nothing was found. Must be @c noexcept.
     *  @note A committed tombstone is not a match, but it is still reclaimed here - nothing else
     *      would reach it, and leaving it behind lets a key erased twice keep its memory forever.
     *
     *  @par Statuses:
     *  - @c key_not_found_k No visible entry matched.
     */
    template <typename comparable_type_ = identifier_t, typename callback_found_type_ = no_op_t,
              typename callback_missing_type_ = no_op_t>
    status_t erase(comparable_type_ &&comparable, callback_found_type_ &&callback_found = {},
                   callback_missing_type_ &&callback_missing = {}) noexcept {

        auto range = entries_.equal_range(std::forward<comparable_type_>(comparable));

        // Skip all the invisible entries
        while (range.first != range.second && !visible_now(range.first->committed)) ++range.first;

        // Check if there are no visible entries at all
        if (range.first == range.second || range.first->presence == presence_t::erased_k) {
            if (range.first != range.second) entries_.erase(range.first);
            callback_missing();
            return status_t::key_not_found_k;
        }

        // Invoke callback before erasing
        callback_found(range.first->payload);

        // Erase the visible entry
        --live_count_;
        entries_.erase(range.first);
        return success_k;
    }

    /**
     *  @brief Erases all the entries falling in between the @p lower and the @p upper.
     *
     *  @param[in] lower Lower bound of the range.
     *  @param[in] upper Upper bound of the range (exclusive).
     *  @param[in] callback Optional callback invoked for each erased element. Must be @c noexcept.
     *  @return Always succeeds.
     */
    template <typename lower_type_ = identifier_t, typename upper_type_ = identifier_t,
              typename callback_type_ = no_op_t>
    status_t erase_range(lower_type_ &&lower, upper_type_ &&upper, callback_type_ &&callback = {}) noexcept {

        static_assert(is_safe_callback_for<callback_type_, value_t const &>,
                      "the callback runs in noexcept code, so it takes value_t const & and never throws");

        auto lower_iterator = entries_.lower_bound(std::forward<lower_type_>(lower));
        auto const upper_iterator = entries_.lower_bound(std::forward<upper_type_>(upper));
        erase_visible_(lower_iterator, upper_iterator, std::forward<callback_type_>(callback));
        return success_k;
    }

    /**
     *  @brief Erases every entry ordered at or after @p lower, with no upper bound at all.
     *
     *  @param[in] lower Lower bound of the range, inclusive - an entry equal to it is erased, which
     *      is the same end @c erase_range() includes.
     *  @param[in] callback Optional callback invoked for each erased element. Must be @c noexcept.
     *  @return Always succeeds.
     */
    template <typename lower_type_ = identifier_t, typename callback_type_ = no_op_t>
    status_t erase_from(lower_type_ &&lower, callback_type_ &&callback = {}) noexcept {

        static_assert(is_safe_callback_for<callback_type_, value_t const &>,
                      "the callback runs in noexcept code, so it takes value_t const & and never throws");

        erase_visible_(entries_.lower_bound(std::forward<lower_type_>(lower)), entries_.end(),
                       std::forward<callback_type_>(callback));
        return success_k;
    }

    /**
     *  @brief Erases every entry ordered before @p upper, with no lower bound at all.
     *
     *  @param[in] upper Upper bound of the range, exclusive - an entry equal to it is kept, which
     *      is the same end @c erase_range() excludes.
     *  @param[in] callback Optional callback invoked for each erased element. Must be @c noexcept.
     *  @return Always succeeds.
     */
    template <typename upper_type_ = identifier_t, typename callback_type_ = no_op_t>
    status_t erase_up_to(upper_type_ &&upper, callback_type_ &&callback = {}) noexcept {

        static_assert(is_safe_callback_for<callback_type_, value_t const &>,
                      "the callback runs in noexcept code, so it takes value_t const & and never throws");

        erase_visible_(entries_.begin(), entries_.lower_bound(std::forward<upper_type_>(upper)),
                       std::forward<callback_type_>(callback));
        return success_k;
    }

    /**
     *  @brief Removes every element, refusing while any transaction has something staged.
     *
     *  @note The generation and stamp counters keep running. Rewinding either would hand a future
     *      transaction a number an open one already carries, and both are compared by value.
     *
     *  @par Statuses:
     *  - @c operation_not_permitted_k A staged version would be dropped.
     */
    status_t clear() noexcept {
        // Refused while anything is staged, because dropping a version an open transaction is about to
        // publish would make that publication fail - and the second half of a commit is the one step a
        // caller spanning several stores is promised cannot turn back.
        for (auto cursor = entries_.begin(); cursor != entries_.end(); ++cursor)
            if (!visible_now(cursor->committed)) return operation_not_permitted_k;

        entries_.clear();
        live_count_ = 0;
        return success_k;
    }

    /**
     *  @brief Accepts a capacity hint and does nothing with it.
     *
     *  Every allocation this store makes is one node at a time, drawn when the write happens: the
     *  entries live in a node-based ordered set, and the vectors it also holds belong to
     *  transactions rather than to the store, which is why the transaction-level @c reserve() does
     *  real work while this one has nothing to reserve. Reserving here would therefore promise a
     *  later insert cannot run out of memory, which it still can.
     *
     *  @return Always succeeds.
     */
    status_t reserve(std::size_t) noexcept { return {}; }

#pragma endregion Range Operations

#pragma region Vacuuming

    /** Frees every entry no reader can reach. Returns how many were reclaimed. */
    expected<std::size_t> vacuum() noexcept { return vacuum_between_(entries_.begin(), entries_.end()); }

    /**
     *  @brief Frees the unreachable entries ordered in [ @p lower, @p upper), so a caller can step
     *      through the keyspace instead of paying for one pass over all of it.
     *  @return How many entries were reclaimed.
     */
    template <typename lower_type_, typename upper_type_>
    expected<std::size_t> vacuum(lower_type_ &&lower, upper_type_ &&upper) noexcept {
        return vacuum_between_(entries_.lower_bound(std::forward<lower_type_>(lower)),
                               entries_.lower_bound(std::forward<upper_type_>(upper)));
    }

#pragma endregion Vacuuming

#pragma region Sampling

    /**
     *  @brief Draws one visible entry uniformly from [ @p lower, @p upper), handing it to
     *      @p callback. Counts the window, then walks it again to the drawn offset - linear both
     *      times, and meant to be: this is the oracle the descending engines are checked against.
     *
     *  @param[in] lower Lower bound (inclusive).
     *  @param[in] upper Upper bound (exclusive).
     *  @param[in,out] generator Random number generator (e.g., @c std::mt19937).
     *  @param[in] callback Callback to receive the sampled element. Must be @c noexcept. Invoked at
     *      most once, and never when the window shows nothing.
     */
    template <typename lower_type_, typename upper_type_, typename generator_type_, typename callback_type_ = no_op_t>
    status_t sample_one(lower_type_ &&lower, upper_type_ &&upper, generator_type_ &&generator,
                        callback_type_ &&callback) const noexcept
        requires a_uniform_random_bit_generator<std::remove_cvref_t<generator_type_>>
    {

        std::size_t count = 0;
        [[maybe_unused]] status_t const walked = range(lower, upper, [&](value_t const &) noexcept { ++count; });

        if (!count) return success_k;

        std::size_t matches_to_skip = draw_below(generator, count);
        bool drawn = false;
        return range(lower, upper, [&](value_t const &element) noexcept {
            // The walk has no early exit, so the draw has to guard itself against every element after it.
            if (drawn) return;
            if (matches_to_skip) --matches_to_skip;
            else {
                callback(element);
                drawn = true;
            }
        });
    }

    /**
     *  @brief Reservoir-samples entries from [ @p lower, @p upper), filling a reservoir buffer with
     *      up to @p reservoir_capacity randomly selected elements.
     *
     *  @param[in] lower Lower bound (inclusive).
     *  @param[in] upper Upper bound (exclusive).
     *  @param[in,out] generator Random number generator (e.g., @c std::mt19937).
     *  @param[in,out] seen Count of entries processed (can span multiple calls).
     *  @param[in] reservoir_capacity Maximum number of samples to collect.
     *  @param[out] reservoir Buffer the samples land in, written by index.
     */
    template <typename lower_type_, typename upper_type_, typename generator_type_,
              an_indexed_writable_iterator<value_t> output_iterator_type_>
    status_t sample_reservoir(lower_type_ &&lower, upper_type_ &&upper, generator_type_ &&generator, std::size_t &seen,
                              std::size_t reservoir_capacity, output_iterator_type_ &&reservoir) const noexcept
        requires a_uniform_random_bit_generator<std::remove_cvref_t<generator_type_>>
    {
        static_assert(std::is_nothrow_copy_assignable_v<value_t>,
                      "sampling copies each drawn element into the caller's buffer, so that copy must not throw");

        auto sampler = [&](value_t const &element) noexcept {
            if (seen < reservoir_capacity) reservoir[seen] = element;

            else {
                auto slot_to_replace = draw_below(generator, seen + 1);
                if (slot_to_replace < reservoir_capacity) reservoir[slot_to_replace] = element;
            }

            ++seen;
        };
        return range(std::forward<lower_type_>(lower), std::forward<upper_type_>(upper), sampler);
    }

#pragma endregion Sampling
};

template < //
    typename value_type_, typename comparator_type_ = less_t, typename allocator_type_ = std::allocator<std::uint8_t>,
    template <typename> class atomic_reference_ = atomic_ref>
using reference_set = reference_store<value_type_, comparator_type_, allocator_type_, atomic_reference_>;

template < //
    typename key_type_, typename mapped_type_, typename comparator_type_ = less_t,
    typename allocator_type_ = std::allocator<std::uint8_t>, template <typename> class atomic_reference_ = atomic_ref>
using reference_map =
    reference_store<mapping<key_type_, mapped_type_>, comparator_type_, allocator_type_, atomic_reference_>;

} // namespace ashvardanian::smashtable
