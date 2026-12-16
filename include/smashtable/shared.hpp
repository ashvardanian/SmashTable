/**
 *  @file include/smashtable/shared.hpp
 *  @author Ash Vardanian
 *  @date October 13, 2022
 *  @brief Vocabulary shared by every container - status codes, @c expected, key-value @c mapping,
 *      the versioning machinery transactions are built on, and the concepts stating what a
 *      container must offer to back one.
 *
 *  @section shared_store_tiers Store Tiers
 *
 *  What @c monotonic_store needs from its parameter is narrower than tree-ness. The concepts near
 *  the end of this file state that requirement, so a container which does not meet it says so at
 *  the call site rather than deep inside the adapter.
 *
 *  The requirements fall into two tiers, and the split is the point. Key-addressed work - staging a
 *  change, validating a watch, committing, reading one key - needs only point lookup and a
 *  transparent way to address an entry. Ordered work - bounds, ranges, order statistics - needs a
 *  total order over keys, which an open-addressed table cannot supply at any price.
 *
 *  Stating the tiers separately is what lets one adapter serve an ordered and an unordered core,
 *  gating the ordered surface behind the second concept rather than behind the container's name.
 *
 *  @section shared_store_surfaces Store Surfaces
 *
 *  A wrapper forwards only what its store answers, and asks for one method per concept. Two methods
 *  behind one gate means the store offering only the second loses it through every wrapper, which
 *  is the defect @c scripts/test_surface_parity.hpp exists to catch. Composites are spelled from
 *  those atoms rather than beside them.
 *
 *  Each concept detects a method, never a promise: a docblock naming a contract names the method's,
 *  and a store whose @c update creates an absent key still satisfies @c a_store_with_update.
 *
 *  @section shared_device_code Reaching Device Code
 *
 *  Nothing here is annotated @c __host__ @c __device__. A function reachable from a kernel is
 *  marked @c constexpr instead, which @c nvcc @c --expt-relaxed-constexpr makes callable from
 *  device code, so one unannotated definition serves both sides and the headers stay compilable by
 *  a host compiler that has never heard of CUDA. Marking a body @c constexpr that no argument could
 *  ever constant- evaluate - anything touching an atomic or a placement @c new - is only ill-formed
 *  for a non-template function, and every such body here belongs to a template.
 */
#pragma once

/*  GCC 11-13 report `202100L` at `-std=c++23`; MSVC documents no exact `_MSVC_LANG` past C++20. */
#if !(__cplusplus >= 202302L || (defined(_MSVC_LANG) && _MSVC_LANG > 202002L))
#error "SmashTable requires C++23 or later"
#endif

#include <cerrno>  // `ENOMEM`, `EINVAL`, and the rest of the errno space
#include <climits> // `CHAR_BIT`
#include <cassert> // `assert`
#include <cstddef> // `std::byte`, `std::size_t`
#include <cstdint> // `std::int64_t`

#include <array>       // `std::array`
#include <atomic>      // `std::atomic_ref`
#include <bit>         // `std::countl_zero`, `std::countr_one`, `std::rotr`
#include <compare>     // `std::compare_three_way`, for the total order over unrelated pointers
#include <concepts>    // `std::convertible_to`, `std::same_as`, `std::integral`, `std::unsigned_integral`
#include <limits>      // `std::numeric_limits`
#include <new>         // `::operator new`, `std::align_val_t`, `std::nothrow`
#include <span>        // `std::span`
#include <tuple>       // `std::tuple`
#include <type_traits> // `std::is_nothrow_invocable_v`
#include <utility>     // `std::move`, `std::index_sequence`, `std::to_underlying`

#if defined(__CUDACC__)
#include <cuda/atomic>  // `cuda::atomic_ref`
#include <cuda/std/bit> // `cuda::std::popcount`, `cuda::std::countr_zero`, `cuda::std::rotr`
#endif

#define SMASHTABLE_VERSION_MAJOR 1
#define SMASHTABLE_VERSION_MINOR 0
#define SMASHTABLE_VERSION_PATCH 0

#pragma region Platform Identity

/*  Derived once from the OS predefines, which no other file reads and no build sets. */
#if defined(SMASHTABLE_OS_LINUX_) || defined(SMASHTABLE_OS_APPLE_) || defined(SMASHTABLE_OS_WINDOWS_) || \
    defined(SMASHTABLE_OS_FREEBSD_) || defined(SMASHTABLE_OS_POSIX_)
#error "SMASHTABLE_OS_*_ are identity, derived from the compiler; no build sets them"
#endif

/**
 *  @brief Whether the target is x86-64, AArch64, 64-bit RISC-V or 64-bit Power, one flag apiece.
 *
 *  Each is 0 or 1 rather than defined or not, so a call site tests it with <tt>if constexpr</tt> and
 *  the branch it drops is still compiled for syntax.
 *
 *  NVCC and HIP-Clang predefine the host's architecture in their device passes too, so x86-64,
 *  AArch64, RISC-V and Power also check @c __CUDA_ARCH__, @c __HIP_DEVICE_COMPILE__ and, for
 *  symmetry, Metal's @c __METAL_VERSION__: a GPU pass compiles no CPU kit, and a
 *  @c SMASHTABLE_TARGET_* set for the host turns off there.
 */
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && \
    !defined(__METAL_VERSION__)
#define SMASHTABLE_ARCH_X8664_ 1
#else
#define SMASHTABLE_ARCH_X8664_ 0
#endif

#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && \
    !defined(__METAL_VERSION__)
#define SMASHTABLE_ARCH_ARM64_ 1
#else
#define SMASHTABLE_ARCH_ARM64_ 0
#endif

#if defined(__riscv) && defined(__riscv_xlen) && __riscv_xlen == 64 && !defined(__CUDA_ARCH__) && \
    !defined(__HIP_DEVICE_COMPILE__) && !defined(__METAL_VERSION__)
#define SMASHTABLE_ARCH_RISCV64_ 1
#else
#define SMASHTABLE_ARCH_RISCV64_ 0
#endif

#if (defined(__powerpc64__) || defined(__ppc64__) || defined(_ARCH_PPC64)) && !defined(__CUDA_ARCH__) && \
    !defined(__HIP_DEVICE_COMPILE__) && !defined(__METAL_VERSION__)
#define SMASHTABLE_ARCH_PPC64_ 1
#else
#define SMASHTABLE_ARCH_PPC64_ 0
#endif

/** Whether the target is IBM Z, whose cache lines are 256 bytes, as 1 or 0. */
#if defined(__s390x__)
#define SMASHTABLE_ARCH_S390X_ 1
#else
#define SMASHTABLE_ARCH_S390X_ 0
#endif

/** Whether the target is WebAssembly, Emscripten included, as 1 or 0. */
#if defined(__wasm__) || defined(__EMSCRIPTEN__)
#define SMASHTABLE_ARCH_WASM_ 1
#else
#define SMASHTABLE_ARCH_WASM_ 0
#endif

/** Whether the kernel is Linux, Android included, as 1 or 0. */
#if defined(__linux__)
#define SMASHTABLE_OS_LINUX_ 1
#else
#define SMASHTABLE_OS_LINUX_ 0
#endif

/** Whether the kernel is Darwin: macOS, iOS, tvOS, watchOS or visionOS, as 1 or 0. */
#if defined(__APPLE__)
#define SMASHTABLE_OS_APPLE_ 1
#else
#define SMASHTABLE_OS_APPLE_ 0
#endif

/** Whether the target is Windows, MinGW included and Cygwin not, as 1 or 0. */
#if defined(_WIN32)
#define SMASHTABLE_OS_WINDOWS_ 1
#else
#define SMASHTABLE_OS_WINDOWS_ 0
#endif

/** Whether the kernel is FreeBSD, as 1 or 0. */
#if defined(__FreeBSD__)
#define SMASHTABLE_OS_FREEBSD_ 1
#else
#define SMASHTABLE_OS_FREEBSD_ 0
#endif

/** Whether the POSIX interfaces exist: Linux, Darwin, FreeBSD or Cygwin, as 1 or 0. */
#if SMASHTABLE_OS_LINUX_ || SMASHTABLE_OS_APPLE_ || SMASHTABLE_OS_FREEBSD_ || defined(__CYGWIN__)
#define SMASHTABLE_OS_POSIX_ 1
#else
#define SMASHTABLE_OS_POSIX_ 0
#endif

/** Whether the kernel reports processor features in @c AT_HWCAP and @c AT_HWCAP2, as 1 or 0. */
#if (SMASHTABLE_ARCH_ARM64_ || SMASHTABLE_ARCH_RISCV64_ || SMASHTABLE_ARCH_PPC64_) && \
    (SMASHTABLE_OS_LINUX_ || SMASHTABLE_OS_FREEBSD_)
#define SMASHTABLE_HAS_AUXV_ 1
#else
#define SMASHTABLE_HAS_AUXV_ 0
#endif

#if SMASHTABLE_OS_LINUX_ + SMASHTABLE_OS_APPLE_ + SMASHTABLE_OS_WINDOWS_ + SMASHTABLE_OS_FREEBSD_ > 1
#error "Two operating-system identities hold at once"
#endif
#if SMASHTABLE_OS_POSIX_ && SMASHTABLE_OS_WINDOWS_
#error "POSIX and Windows identities hold at once"
#endif

#pragma endregion Platform Identity

/**
 *  @brief Lets an empty member occupy no space, in the spelling the compiler at hand honours.
 *
 *  MSVC ignores the standard attribute for ABI reasons and offers its own, while Clang rejects an
 *  unknown scoped attribute under @c -Werror - so neither spelling can simply be written twice.
 */
#if defined(_MSC_VER)
#define SMASHTABLE_NO_UNIQUE_ADDRESS_ [[msvc::no_unique_address]]
#else
#define SMASHTABLE_NO_UNIQUE_ADDRESS_ [[no_unique_address]]
#endif

/**
 *  @brief Whether this build carries each row-search kit, which the architecture, the compiler and
 *      any @c -D a caller set decide together.
 *
 *  These say what compiles, never what the processor running it can execute - @c row_search.hpp
 *  probes that separately, because a binary built for one machine is routinely run on another.
 */
#if !defined(SMASHTABLE_TARGET_HASWELL)
#if SMASHTABLE_ARCH_X8664_ && (defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER))
#define SMASHTABLE_TARGET_HASWELL 1
#else
#define SMASHTABLE_TARGET_HASWELL 0
#endif
#elif SMASHTABLE_TARGET_HASWELL && !SMASHTABLE_ARCH_X8664_
#undef SMASHTABLE_TARGET_HASWELL
#define SMASHTABLE_TARGET_HASWELL 0
#endif

#if !defined(SMASHTABLE_TARGET_SKYLAKE)
#if SMASHTABLE_ARCH_X8664_ && (defined(__GNUC__) || defined(__clang__) || (defined(_MSC_VER) && _MSC_VER >= 1920))
#define SMASHTABLE_TARGET_SKYLAKE 1
#else
#define SMASHTABLE_TARGET_SKYLAKE 0
#endif
#elif SMASHTABLE_TARGET_SKYLAKE && !SMASHTABLE_ARCH_X8664_
#undef SMASHTABLE_TARGET_SKYLAKE
#define SMASHTABLE_TARGET_SKYLAKE 0
#endif

/* The Ice Lake kit extends the Skylake one, so it never outlives it. */
#if !defined(SMASHTABLE_TARGET_ICELAKE)
#define SMASHTABLE_TARGET_ICELAKE SMASHTABLE_TARGET_SKYLAKE
#elif SMASHTABLE_TARGET_ICELAKE && !SMASHTABLE_TARGET_SKYLAKE
#undef SMASHTABLE_TARGET_ICELAKE
#define SMASHTABLE_TARGET_ICELAKE 0
#endif

#if !defined(SMASHTABLE_TARGET_NEON)
#if SMASHTABLE_ARCH_ARM64_
#define SMASHTABLE_TARGET_NEON 1
#else
#define SMASHTABLE_TARGET_NEON 0
#endif
#elif SMASHTABLE_TARGET_NEON && !SMASHTABLE_ARCH_ARM64_
#undef SMASHTABLE_TARGET_NEON
#define SMASHTABLE_TARGET_NEON 0
#endif

/* The SVE kit finishes on the NEON one, so it never outlives it. */
#if !defined(SMASHTABLE_TARGET_SVE)
#if SMASHTABLE_TARGET_NEON && !defined(_MSC_VER) && \
    ((defined(__clang__) && __clang_major__ >= 12) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11))
#define SMASHTABLE_TARGET_SVE 1
#else
#define SMASHTABLE_TARGET_SVE 0
#endif
#elif SMASHTABLE_TARGET_SVE && !SMASHTABLE_TARGET_NEON
#undef SMASHTABLE_TARGET_SVE
#define SMASHTABLE_TARGET_SVE 0
#endif

#if !defined(SMASHTABLE_TARGET_RVV)
#if SMASHTABLE_ARCH_RISCV64_ && \
    ((defined(__clang__) && __clang_major__ >= 17) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 14))
#define SMASHTABLE_TARGET_RVV 1
#else
#define SMASHTABLE_TARGET_RVV 0
#endif
#elif SMASHTABLE_TARGET_RVV && !SMASHTABLE_ARCH_RISCV64_
#undef SMASHTABLE_TARGET_RVV
#define SMASHTABLE_TARGET_RVV 0
#endif

/* GCC scopes POWER9 vectors per function; Clang's `altivec.h` needs VSX from the build flags. */
#if !defined(SMASHTABLE_TARGET_POWERVSX)
#if SMASHTABLE_ARCH_PPC64_ && \
    ((defined(__clang__) && defined(__POWER8_VECTOR__)) || (!defined(__clang__) && defined(__GNUC__)))
#define SMASHTABLE_TARGET_POWERVSX 1
#else
#define SMASHTABLE_TARGET_POWERVSX 0
#endif
#elif SMASHTABLE_TARGET_POWERVSX && !SMASHTABLE_ARCH_PPC64_
#undef SMASHTABLE_TARGET_POWERVSX
#define SMASHTABLE_TARGET_POWERVSX 0
#endif

/* A WebAssembly module validates whole, so SIMD in any function needs it from every engine that
 * loads the module: the kit follows the build's own flag rather than a target attribute. */
#if !defined(SMASHTABLE_TARGET_V128)
#if defined(__wasm_simd128__)
#define SMASHTABLE_TARGET_V128 1
#else
#define SMASHTABLE_TARGET_V128 0
#endif
#elif SMASHTABLE_TARGET_V128 && !defined(__wasm_simd128__)
#undef SMASHTABLE_TARGET_V128
#define SMASHTABLE_TARGET_V128 0
#endif

/** GCC on RISC-V rejects <tt>\#pragma GCC target</tt>, so RVV functions carry the attribute one by one. */
#if SMASHTABLE_TARGET_RVV && !defined(__clang__) && defined(__GNUC__)
#define SMASHTABLE_RVV_ATTRIBUTE_ __attribute__((target("arch=+v")))
#else
#define SMASHTABLE_RVV_ATTRIBUTE_
#endif

#if SMASHTABLE_TARGET_HASWELL || SMASHTABLE_TARGET_SKYLAKE
#include <immintrin.h>
#endif
#if SMASHTABLE_ARCH_X8664_ && defined(_MSC_VER)
#include <intrin.h> // `__cpuidex`, `_xgetbv`
#endif
#if SMASHTABLE_TARGET_NEON
#include <arm_neon.h>
#endif
#if SMASHTABLE_TARGET_SVE
#include <arm_sve.h>
#endif
#if SMASHTABLE_TARGET_RVV
#include <riscv_vector.h>
#endif
#if SMASHTABLE_TARGET_POWERVSX
#if !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#endif
#include <altivec.h>
#if !defined(__clang__)
#pragma GCC pop_options
#endif
/*  GCC's `altivec.h` defines @c bool, @c vector and @c pixel in every C mode; kernels spell
 *  @c __vector and @c __bool. Before C23 the undef also drops `stdbool.h`'s @c bool, so it comes
 *  back when that header came first. */
#undef bool
#undef vector
#undef pixel
#if !defined(__cplusplus) && defined(__bool_true_false_are_defined) && \
    (!defined(__STDC_VERSION__) || __STDC_VERSION__ < 202311L)
#define bool _Bool
#endif
#endif
#if SMASHTABLE_TARGET_V128
#include <wasm_simd128.h>
#endif
#if SMASHTABLE_HAS_AUXV_
#include <sys/auxv.h> // `getauxval` on Linux, `elf_aux_info` on FreeBSD, `AT_HWCAP`, `AT_HWCAP2`
#endif

namespace ashvardanian::smashtable {

/**
 *  @brief Whether an operation succeeded, and why it did not. The library's only result code.
 *
 *  Values follow @c errno where one fits, so a failure can be handed to @c strerror or mapped onto
 *  a platform error without a translation table. @c success_k is zero, which is why the type is
 *  scoped and truth-testing goes through @c succeeded: an implicit conversion would read every
 *  success as false. Prefer checking an @c expected, which already answers this question.
 *
 *  The three conflicts have no @c errno between them: @c EBUSY and @c EAGAIN, the closest, are
 *  about a resource being held, while these are about what another transaction published. A retry
 *  loop reads them to decide whether retrying can help, which is what @c conflicted answers.
 *
 *  Statuses fall into five categories. Resources: @c out_of_memory_heap_k and @c input_output_k.
 *  Input: @c invalid_argument_k. State: the three conflicts, @c operation_not_permitted_k,
 *  @c operation_would_block_k, @c capacity_exhausted_k, @c key_already_exists_k and
 *  @c key_not_found_k. Interruptions: none, as no verb is cancelled or deferred. Defects:
 *  @c consistency_k and @c unknown_k. Any verb that allocates, binds a device or touches a file may
 *  also return a Resources status. A verb's own block lists only what its contract adds.
 */
enum class [[nodiscard]] status_t : int {

    /** The operation did what it was asked, and any result it carries is live. */
    success_k = 0,

    /** A failure the library cannot name more precisely, which no caller should branch on. */
    unknown_k = -1,

    /** An invariant of the container itself did not hold. Not an errno; @c 1 would collide with
     *  @c EPERM . */
    consistency_k = -2,

    /** A key this transaction wrote was published over since its snapshot. */
    write_conflict_k = -3,

    /** A key this transaction read was published over since its snapshot. */
    read_conflict_k = -4,

    /** A window this transaction read gained or lost a member since its snapshot. */
    phantom_conflict_k = -5,

    /** The heap refused the allocation the operation needed. */
    out_of_memory_heap_k = ENOMEM,

    /** An argument was outside what the call accepts, decided before anything was written. */
    invalid_argument_k = EINVAL,

    /** The object is not in a state that admits the call, such as committing what was never
     *  staged. */
    operation_not_permitted_k = EPERM,

    /** A bounded retry gave up rather than block. */
    operation_would_block_k = EWOULDBLOCK,

    /** A probe sequence with no slot left, which a rehash mends rather than more memory. */
    capacity_exhausted_k = ENOSPC,

    /** A device or file refused a read or write, which no retry in memory mends. */
    input_output_k = EIO,

    /** A strict @c insert found the key already taken. */
    key_already_exists_k = EEXIST,

    /** An @c update or erase found no such key. */
    key_not_found_k = ENOENT,
};

using enum status_t;

/** Whether @p status reports success, which no implicit conversion can be trusted to say. */
constexpr bool succeeded(status_t status) noexcept { return status == success_k; }

/** Whether @p status reports a failure, and so carries a reason. */
constexpr bool failed(status_t status) noexcept { return status != success_k; }

/**
 *  @brief A plain condition is already its own verdict, so generic code can ask either shape.
 *
 *  Without this, a caller holding a @c bool has to spell the question differently from one holding
 *  a @c status_t, and anything asking it of both - a check, a gate, a fold - needs a branch on
 *  which it was handed.
 */
constexpr bool succeeded(bool is_satisfied) noexcept { return is_satisfied; }

/** The same of a plain condition, so @c succeeded and @c failed stay a pair for every shape. */
constexpr bool failed(bool is_satisfied) noexcept { return !is_satisfied; }

/**
 *  @brief Keeps the first refusal of a walk that reports more than once, so the reason travels.
 *
 *  The discipline a @b read walk wants: the first thing that went wrong is what the caller asked
 *  about, and nothing after it can be trusted anyway.
 */
constexpr status_t first_failure(status_t recorded, status_t next) noexcept {
    return failed(recorded) ? recorded : next;
}

/**
 *  @brief Keeps the last refusal of a walk that reports more than once.
 *
 *  The discipline a @b write walk wants, where stopping at the first refusal would leave the steps
 *  after it untouched: the walk runs to the end regardless, so the reason it carries out is the
 *  last one it met.
 */
constexpr status_t last_failure(status_t recorded, status_t next) noexcept { return failed(next) ? next : recorded; }

/** The enumerator's own spelling, for a message a person reads rather than decodes. */
constexpr char const *name_of(status_t status) noexcept {
    switch (status) {
    case status_t::success_k: return "success_k";
    case status_t::unknown_k: return "unknown_k";
    case status_t::consistency_k: return "consistency_k";
    case status_t::write_conflict_k: return "write_conflict_k";
    case status_t::read_conflict_k: return "read_conflict_k";
    case status_t::phantom_conflict_k: return "phantom_conflict_k";
    case status_t::out_of_memory_heap_k: return "out_of_memory_heap_k";
    case status_t::invalid_argument_k: return "invalid_argument_k";
    case status_t::operation_not_permitted_k: return "operation_not_permitted_k";
    case status_t::operation_would_block_k: return "operation_would_block_k";
    case status_t::capacity_exhausted_k: return "capacity_exhausted_k";
    case status_t::input_output_k: return "input_output_k";
    case status_t::key_already_exists_k: return "key_already_exists_k";
    case status_t::key_not_found_k: return "key_not_found_k";
    }
    return "unrecognized";
}

/** Whether @p status turned a transaction away over what another one published, which a retry can
 *  overcome. */
constexpr bool conflicted(status_t status) noexcept {
    return status == status_t::write_conflict_k || status == status_t::read_conflict_k ||
           status == status_t::phantom_conflict_k;
}

/** The same question of a richer result - one that reports its own success, like the node handles
 *  the trees hand back - so generic code can ask it without knowing which it holds. */
template <typename result_type_>
    requires requires(result_type_ const &result) { result.failed(); }
constexpr bool succeeded(result_type_ const &result) noexcept {
    return !result.failed();
}

template <typename result_type_>
    requires requires(result_type_ const &result) { result.failed(); }
constexpr bool failed(result_type_ const &result) noexcept {
    return result.failed();
}

template <typename value_type_>
class expected;

template <typename object_type_>
expected<object_type_> copy_safely(object_type_ const &object) noexcept;

/**
 *  @brief Simple key-value mapping type, cleaner & lighter than @c std::pair used by @c std::map.
 *  @see https://en.cppreference.com/w/cpp/utility/pair.html
 */
template <typename key_type_, typename mapped_type_>
struct mapping {
    using key_type = key_type_;
    using mapped_type = mapped_type_;

    key_type key {};
    mapped_type mapped {};

    constexpr mapping() = default;
    constexpr mapping(mapping const &) = default;
    constexpr mapping(mapping &&) noexcept = default;
    constexpr mapping &operator=(mapping const &) = default;
    constexpr mapping &operator=(mapping &&) noexcept = default;

    template <typename key_convertible_type_, typename mapped_convertible_type_>
    constexpr mapping(key_convertible_type_ &&key_arg, mapped_convertible_type_ &&value_arg)
        : key(std::forward<key_convertible_type_>(key_arg)), mapped(std::forward<mapped_convertible_type_>(value_arg)) {
    }

    // Excluding `mapping` itself matters: for a non-const lvalue the unconstrained template deduces
    // `mapping &` and outbids the copy constructor, which takes `mapping const &`.
    template <typename key_convertible_type_>
        requires(!std::is_same_v<std::remove_cvref_t<key_convertible_type_>, mapping>)
    constexpr explicit mapping(key_convertible_type_ &&key_arg)
        : key(std::forward<key_convertible_type_>(key_arg)), mapped() {}

    constexpr explicit operator key_type const &() const noexcept { return key; }
    constexpr explicit operator std::pair<key_type, mapped_type>() const { return {key, mapped}; }

    /** Deep-copies both halves, so a mapping is copyable exactly when its members are. */
    expected<mapping> copy() const noexcept {
        auto [copied_key, key_status] = copy_safely(key);
        if (failed(key_status)) return key_status;
        auto [copied_mapped, mapped_status] = copy_safely(mapped);
        if (failed(mapped_status)) return mapped_status;
        return expected<mapping>(mapping {std::move(copied_key), std::move(copied_mapped)}, success_k);
    }
};

/** Concept to detect if a type is an mapping (has key_type and mapped_type members). */
template <typename type_>
concept a_mapping = requires {
    typename std::remove_cvref_t<type_>::key_type;
    typename std::remove_cvref_t<type_>::mapped_type;
};

/**
 *  @brief Whether a callback can be called with the given arguments without throwing.
 *
 *  Every verb is @c noexcept, so a callback that throws would terminate the process; the verbs
 *  assert these traits so that such a callback fails to compile instead.
 */
template <typename callback_type_, typename... args_types_>
inline constexpr bool is_safe_callback_for = std::is_nothrow_invocable_v<callback_type_ &, args_types_...>;

/** Whether a callback can be called with no arguments without throwing. */
template <typename callback_type_>
inline constexpr bool is_safe_callback = std::is_nothrow_invocable_v<callback_type_ &>;

/**
 *  @brief The allocator every container defaults to, over @c ::operator @c new asked not to throw.
 *
 *  @c std::allocator would serve, and costs <tt>\<memory\></tt>, some fifty thousand preprocessed lines, in
 *  headers that want nothing else from it. Exhaustion is reported by returning null, which is the
 *  shape every caller here already checks, rather than by an exception nothing would catch.
 */
template <typename value_type_>
struct default_allocator {
    using value_type = value_type_;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_copy_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    using is_always_equal = std::true_type;

    constexpr default_allocator() noexcept = default;
    template <typename other_type_>
    constexpr default_allocator(default_allocator<other_type_> const &) noexcept {}

    [[nodiscard]] value_type_ *allocate(std::size_t count) noexcept {
        // A request whose byte count wraps would otherwise hand back a small block that reads as valid.
        if (count > SIZE_MAX / sizeof(value_type_)) return nullptr;
        std::size_t const bytes = count * sizeof(value_type_);
        if constexpr (alignof(value_type_) > __STDCPP_DEFAULT_NEW_ALIGNMENT__)
            return static_cast<value_type_ *>(
                ::operator new(bytes, std::align_val_t {alignof(value_type_)}, std::nothrow)); // allocator primitive
        else return static_cast<value_type_ *>(::operator new(bytes, std::nothrow));           // allocator primitive
    }

    void deallocate(value_type_ *pointer, std::size_t) noexcept {
        if constexpr (alignof(value_type_) > __STDCPP_DEFAULT_NEW_ALIGNMENT__)
            ::operator delete(pointer, std::align_val_t {alignof(value_type_)}, std::nothrow); // allocator primitive
        else ::operator delete(pointer, std::nothrow);                                         // allocator primitive
    }

    template <typename other_type_>
    constexpr bool operator==(default_allocator<other_type_> const &) const noexcept {
        return true;
    }
};

/** The byte allocator every table is carved from unless a caller names another. */
using default_allocator_t = default_allocator<std::byte>;

/** An allocator handing out raw storage for @p value_type_, or @c nullptr where it cannot, as
 *  @c default_allocator does and every caller here checks. */
template <typename allocator_type_, typename value_type_>
concept an_allocator = requires(allocator_type_ &allocator, value_type_ *pointer, std::size_t count) {
    { allocator.allocate(count) } -> std::same_as<value_type_ *>;
    allocator.deallocate(pointer, count);
};

/** Back-ports C++23's @c std::allocation_result. */
template <typename pointer_type_, typename size_type_ = std::size_t>
struct allocation_result {
    pointer_type_ ptr {nullptr};
    size_type_ count {0};
};

/** Back-ports C++23's @c std::allocator_traits::allocate_at_least, which prefers the allocator's
 *  own. */
template <typename allocator_type_>
constexpr allocation_result<typename allocator_type_::value_type *> allocate_at_least(allocator_type_ &allocator,
                                                                                      std::size_t count) noexcept {
    if constexpr (requires { allocator.allocate_at_least(count); }) {
        auto const result = allocator.allocate_at_least(count);
        return {result.ptr, result.count};
    }
    else return {allocator.allocate(count), count};
}

/**
 *  @brief Transparent ordering and equality, so a container needs no @c \<functional\>.
 *
 *  Both are heterogeneous - the @c is_transparent tag is what lets a lookup compare a key against
 *  something merely comparable to it, without materializing a key first - which is the only
 *  property the containers here relied on @c std::less and @c std::equal_to for.
 */
struct less_t {
    using is_transparent = void;
    template <typename left_type_, typename right_type_>
        requires requires(left_type_ const &left, right_type_ const &right) {
            { left < right } -> std::convertible_to<bool>;
        }
    static constexpr bool operator()(left_type_ const &left, right_type_ const &right) noexcept {
        return left < right;
    }
};

struct equal_to_t {
    using is_transparent = void;
    template <typename left_type_, typename right_type_>
        requires requires(left_type_ const &left, right_type_ const &right) {
            { left == right } -> std::convertible_to<bool>;
        }
    static constexpr bool operator()(left_type_ const &left, right_type_ const &right) noexcept {
        return left == right;
    }
};

/**
 *  @brief The hash a container uses unless told otherwise. Specialize it for your own key.
 *
 *  Deliberately not a forward to @c std::hash: that would drag @c \<functional\> into every header,
 *  and the point of a named trait is that an unhashable key says so at compile time. Hashing the
 *  bytes of an arbitrary type instead would be worse than an error - padding, or an equality that
 *  ignores some field, would give two equal keys different hashes and quietly lose lookups.
 */
template <typename key_type_, typename = void>
struct hash {
    static_assert(false, "No hash for this key. Specialize ashvardanian::smashtable::hash<key_type_> for it.");
};

/** Integers and enumerations, mixed so that adjacent keys do not land in adjacent buckets. */
template <typename key_type_>
struct hash<key_type_, std::enable_if_t<std::is_integral_v<key_type_> || std::is_enum_v<key_type_>>> {
    static constexpr std::size_t operator()(key_type_ key) noexcept {
        // splitmix64's finalizer: a bijection, so distinct keys stay distinct.
        std::uint64_t mixed = static_cast<std::uint64_t>(key) + 0x9E3779B97F4A7C15ull;
        mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ull;
        mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBull;
        return static_cast<std::size_t>(mixed ^ (mixed >> 31));
    }
};

/** A pointer hashes as the integer it is. */
template <typename key_type_>
struct hash<key_type_, std::enable_if_t<std::is_pointer_v<key_type_>>> {
    static std::size_t operator()(key_type_ key) noexcept {
        return hash<std::uintptr_t> {}(reinterpret_cast<std::uintptr_t>(key));
    }
};

/** Anything exposing contiguous bytes through @c data and @c size, which covers the string
 *  types. */
template <typename key_type_>
struct hash<key_type_, std::void_t<decltype(std::declval<key_type_ const &>().data()),
                                   decltype(std::declval<key_type_ const &>().size())>> {
    static std::size_t operator()(key_type_ const &key) noexcept {
        // FNV-1a over the bytes: no table, no header, and adequate for bucket selection.
        auto const *bytes = reinterpret_cast<unsigned char const *>(key.data());
        std::size_t const count = key.size() * sizeof(*key.data());
        std::uint64_t accumulated = 0xCBF29CE484222325ull;
        for (std::size_t index = 0; index != count; ++index)
            accumulated = (accumulated ^ bytes[index]) * 0x100000001B3ull;
        return static_cast<std::size_t>(accumulated);
    }
};

/** A hasher that answers an unsigned integer for @p key_type_, which a table slots the key by. */
template <typename hasher_type_, typename key_type_>
concept a_key_hasher = requires(hasher_type_ const &hasher, key_type_ const &key) {
    { hasher(key) } -> std::unsigned_integral;
};

/** The first of a pack, for a caller that needs one representative of several arguments. */
template <typename first_type_, typename... rest_types_>
[[nodiscard]] constexpr first_type_ &first_of(first_type_ &first, rest_types_ &...) noexcept {
    return first;
}

/** A position a walk reads through, steps forward and compares to where it stops, as <tt>*iterator</tt>,
 *  <tt>++iterator</tt> and <tt>first != last</tt> - all a bulk write consuming its input once needs, spelled here
 *  rather than in @c \<iterator\>. */
template <typename iterator_type_>
concept a_readable_iterator =
    std::movable<iterator_type_> && std::equality_comparable<iterator_type_> && requires(iterator_type_ iterator) {
        *iterator;
        ++iterator;
    };

/** A readable iterator whose copies re-read the same positions: it compares to them and
 *  dereferences to a reference, the multi-pass rule a counted or halving walk relies on. */
template <typename iterator_type_>
concept a_multipass_iterator =
    a_readable_iterator<iterator_type_> && std::copyable<iterator_type_> && std::equality_comparable<iterator_type_> &&
    std::is_reference_v<decltype(*std::declval<iterator_type_ &>())>;

/** Where a walk from @p iterator_type_ stops, compared against it from either side. */
template <typename sentinel_type_, typename iterator_type_>
concept an_iterator_sentinel =
    a_readable_iterator<iterator_type_> && requires(iterator_type_ const &iterator, sentinel_type_ const &sentinel) {
        { iterator == sentinel } -> std::convertible_to<bool>;
        { iterator != sentinel } -> std::convertible_to<bool>;
    };

/** A position a walk writes @p value_type_ through and steps forward, as <tt>*iterator = value</tt>. */
template <typename iterator_type_, typename value_type_>
concept a_writable_iterator = requires(iterator_type_ iterator, value_type_ &&value) {
    *iterator = std::forward<value_type_>(value);
    ++iterator;
};

/** A position a reservoir writes @p value_type_ into by index, as <tt>iterator[index] = value</tt>. */
template <typename iterator_type_, typename value_type_>
concept an_indexed_writable_iterator =
    requires(iterator_type_ iterator, std::size_t index, value_type_ const &value) { iterator[index] = value; };

/** Steps @p iterator forward @p count positions, in one jump where it supports <tt>+=</tt>. */
template <a_readable_iterator iterator_type_>
constexpr void advance_iterator(iterator_type_ &iterator, std::size_t count) noexcept {
    if constexpr (requires { iterator += static_cast<std::ptrdiff_t>(count); })
        iterator += static_cast<std::ptrdiff_t>(count);
    else
        for (; count; --count) ++iterator;
}

/** Reads a contiguous run as rvalues, so a bulk write moves its staged copies rather than copying
 *  them again. */
template <typename value_type_>
struct moving_pointer {
    value_type_ *position;

    constexpr value_type_ &&operator*() const noexcept { return static_cast<value_type_ &&>(*position); }
    constexpr moving_pointer &operator++() noexcept {
        ++position;
        return *this;
    }
    constexpr moving_pointer &operator+=(std::ptrdiff_t count) noexcept {
        position += count;
        return *this;
    }
    constexpr std::ptrdiff_t operator-(moving_pointer const &other) const noexcept { return position - other.position; }
    constexpr bool operator==(moving_pointer const &) const noexcept = default;
};

/** Walks a bidirectional @p iterator_type_ backwards, standing one position past the element it
 *  reads, so the reversed begin is the forward end. */
template <typename iterator_type_>
class reversed_iterator {
    iterator_type_ base_ {};

  public:
    using value_type = typename iterator_type_::value_type;
    using difference_type = typename iterator_type_::difference_type;
    using pointer = typename iterator_type_::pointer;
    using reference = typename iterator_type_::reference;

    constexpr reversed_iterator() noexcept = default;
    constexpr explicit reversed_iterator(iterator_type_ base) noexcept : base_(base) {}

    /** The forward position one past the element this one reads. */
    constexpr iterator_type_ base() const noexcept { return base_; }

    constexpr reference operator*() const noexcept {
        iterator_type_ previous = base_;
        --previous;
        return *previous;
    }
    constexpr pointer operator->() const noexcept { return &**this; }
    constexpr reversed_iterator &operator++() noexcept {
        --base_;
        return *this;
    }
    constexpr reversed_iterator operator++(int) noexcept {
        reversed_iterator const previous = *this;
        --base_;
        return previous;
    }
    constexpr reversed_iterator &operator--() noexcept {
        ++base_;
        return *this;
    }
    constexpr reversed_iterator operator--(int) noexcept {
        reversed_iterator const previous = *this;
        ++base_;
        return previous;
    }
    constexpr bool operator==(reversed_iterator const &other) const noexcept { return base_ == other.base_; }
};

/** How many steps separate two positions, in one subtraction where they support it. */
template <a_multipass_iterator iterator_type_, an_iterator_sentinel<iterator_type_> sentinel_type_>
constexpr std::size_t distance_between(iterator_type_ first, sentinel_type_ const &last) noexcept {
    if constexpr (requires { last - first; }) return static_cast<std::size_t>(last - first);
    else {
        std::size_t count = 0;
        for (; first != last; ++first) ++count;
        return count;
    }
}

/** Sentinel type for range-based iteration end conditions. */
struct end_sentinel_t {};

/** Placeholder type for template conditional where no type is needed. */
struct placeholder_t {};

template <typename type_>
struct no_op {
    static constexpr void operator()(type_ &&) noexcept {}
    static constexpr void operator()(type_ const &) noexcept {}
};

template <>
struct no_op<void> {
    template <typename type_>
    static constexpr void operator()(type_ &&) noexcept {}
    static constexpr void operator()() noexcept {}
};

using no_op_t = no_op<void>;

/**
 *  @brief A generator that yields nothing, so a concept can probe a sampling call without drawing.
 *
 *  The counterpart of @c no_op_t on the other slot: a concept needs a value of some type to write
 *  the call it is asking about, and binding a callback there would leave a swapped generator and
 *  callback invisible. Nothing samples through this - @c draw_below wants @c min, @c max and a call
 *  operator, and this is the least that satisfies all three.
 */
struct no_entropy_t {

    /** What a draw hands back, widest so a probe never narrows what a real generator would give. */
    using result_type = std::uint64_t;

    /** The lowest value a draw can take, which @c draw_below subtracts to normalise. */
    static constexpr result_type(min)() noexcept { return 0; }

    /** The highest value a draw can take, which @c draw_below spans to size its mask. */
    static constexpr result_type(max)() noexcept { return ~result_type {0}; }

    /** Draws nothing, since no concept using this ever runs the body it probes. */
    static constexpr result_type operator()() noexcept { return 0; }
};

/** Callback that stores whatever it is handed into a caller-owned destination. */
template <typename element_type_>
struct copy_to_fn {
    element_type_ &target;
    template <typename type_>
    void operator()(type_ &&source) const noexcept {
        target = std::forward<type_>(source);
    }
};

/** Builds a @c copy_to_fn over @p element, for a read whose result the caller wants kept. */
template <typename element_type_>
copy_to_fn<element_type_> copy_to(element_type_ &element) noexcept {
    return {element};
}

#pragma region Tag Dispatch Types

/**
 *  @brief Tag to assume capacity is pre-allocated, skip null checks. Similar to @c std::adopt_lock
 *      for assuming preconditions are met.
 *  @see https://en.cppreference.com/w/cpp/thread/lock_tag_t
 */
struct assume_reserved_t {

    /** Explicit, so an empty brace list cannot stand in for the tag. */
    explicit assume_reserved_t() = default;
};
inline constexpr assume_reserved_t assume_reserved {};

/** Tag to leave new elements unconstructed, for storage a kernel or a byte copy writes first. */
struct assume_uninitialized_t {

    /** Explicit, so an empty brace list cannot stand in for the tag. */
    explicit assume_uninitialized_t() = default;
};
inline constexpr assume_uninitialized_t assume_uninitialized {};

/** Tag to assume elements are unique, skip equality comparisons. Similar to Boost.Container's
 *  @c ordered_unique_range_t. */
struct assume_unique_t {

    /** Explicit, so an empty brace list cannot stand in for the tag. */
    explicit assume_unique_t() = default;
};
inline constexpr assume_unique_t assume_unique {};

/**
 *  @brief Tag to assume the input range is ascending, which buys an O(n) bulk build.
 *  @warning An unsorted range is undefined behaviour, not a refusal.
 */
struct assume_sorted_t {

    /** Explicit, so an empty brace list cannot stand in for the tag. */
    explicit assume_sorted_t() = default;
};
inline constexpr assume_sorted_t assume_sorted {};

/** Asks an ordered walk for its members greatest first. */
struct descending_t {

    /** Explicit, so an empty brace list cannot stand in for the tag. */
    explicit descending_t() = default;
};
inline constexpr descending_t descending {};

/** Stands for the missing upper end of a range, so a walk bounded above runs to the last member. */
struct unbounded_t {

    /** Explicit, so an empty brace list cannot stand in for the tag. */
    explicit unbounded_t() = default;
};
inline constexpr unbounded_t unbounded {};

/** The first position of @p collection past @p upper, or its end where @p upper is @c unbounded. */
template <typename collection_type_, typename upper_type_>
[[nodiscard]] auto upper_bound_or_end(collection_type_ const &collection, upper_type_ const &upper) noexcept {
    if constexpr (std::same_as<upper_type_, unbounded_t>) return collection.end();
    else return collection.upper_bound(upper);
}

/** Whether @p key orders above @p until under @p less, which every key does where @p until is
 *  @c unbounded, so a descending walk stops on the first key that does not. */
template <typename less_type_, typename key_type_, typename until_type_>
[[nodiscard]] constexpr bool above_until(less_type_ const &less, key_type_ const &key,
                                         until_type_ const &until) noexcept {
    if constexpr (std::same_as<until_type_, unbounded_t>) return true;
    else return less(until, key);
}

/**
 *  @brief Compile-time check if a type appears in parameter pack.
 *  @tparam needle_type_ Type to search for.
 *  @tparam haystack_types_ Parameter pack to search in.
 *  @return True if @p needle_type_ found in @p haystack_types_.
 */
template <typename needle_type_, typename... haystack_types_>
consteval bool contains_type() {
    return (std::is_same_v<needle_type_, haystack_types_> || ...);
}

/** A promise about the range itself, which a staged bulk write reads before it builds. */
template <typename type_>
concept a_range_promise = std::same_as<type_, assume_sorted_t> || std::same_as<type_, assume_unique_t>;

/** A promise that the room is already secured, which a write into that room reads. */
template <typename type_>
concept a_room_promise = std::same_as<type_, assume_reserved_t>;

/** Any promise this library reads, which is what an open tag pack admits - a foreign type is
 *  refused there. */
template <typename type_>
concept a_promise = a_range_promise<type_> || a_room_promise<type_>;

#pragma endregion Tag Dispatch Types

#pragma region Copying and Construction

/**
 *  @brief A value that may not be there, and the reason when it is not - the library's only result.
 *
 *  Storage is a @c union, so the value exists only on success and @p value_type_ needs no default
 *  constructor. That is what lets one type cover both what @c std::optional carried and what a
 *  status carried, move-only transactions included. A default-constructed @c expected reports
 *  @b failure, since there is nothing in it.
 *
 *  Decomposes as <tt>auto [value, status]</tt>, for value types that can be default-constructed to
 *  hand something back on the failure path; see @c get.
 */
template <typename value_type_>
class [[nodiscard]] expected {
  public:
    using value_t = value_type_;
    using value_type = value_t; // ? STL style

    static_assert(std::is_nothrow_move_constructible_v<value_t>,
                  "expected<T> moves its value into place, so T must move without throwing");

  private:
    union {
        value_t outcome_; // ? Alive exactly while `succeeded(status_)`, which every constructor upholds
    };
    status_t status_ = unknown_k;

  public:
    constexpr expected() noexcept {}

    /** A reason with nothing behind it; a success has no value to report, so it reads as
     *  @c unknown_k. */
    constexpr expected(status_t status) noexcept : status_(status != success_k ? status : unknown_k) {}

    /** A value, kept only while @p status says there is one. A failure carries its reason and
     *  nothing else, so the argument is left to its owner. */
    expected(value_t &&value, status_t status = success_k) noexcept : status_(status) {
        if (succeeded(status_)) new (&outcome_) value_t(std::move(value));
    }
    expected(value_t const &value, status_t status = success_k) noexcept
        requires(std::is_nothrow_copy_constructible_v<value_t>)
        : status_(status) {
        if (succeeded(status_)) new (&outcome_) value_t(value);
    }

    expected(expected &&other) noexcept : status_(other.status_) {
        if (succeeded(status_)) new (&outcome_) value_t(std::move(other.outcome_));
    }
    expected &operator=(expected &&other) noexcept {
        if (this == &other) return *this;
        if (succeeded(status_)) outcome_.~value_t();
        status_ = other.status_;
        if (succeeded(status_)) new (&outcome_) value_t(std::move(other.outcome_));
        return *this;
    }
    ~expected() noexcept {
        if (succeeded(status_)) outcome_.~value_t();
    }

    expected(expected const &) = delete;
    expected &operator=(expected const &) = delete;

    /** Whether the value is there, which is the only safe precondition for reading it. */
    constexpr explicit operator bool() const noexcept { return succeeded(status_); }
    constexpr bool has_value() const noexcept { return succeeded(status_); }

    /** Whether there is no value, which is the protocol every result in the library answers. */
    constexpr bool failed() const noexcept { return !succeeded(status_); }

    /** Why there is no value, or success when there is one. */
    constexpr status_t status() const noexcept { return status_; }

    /** @warning Reading the value of a failed @c expected is undefined - check it first. */
    constexpr value_t &operator*() & noexcept { return outcome_; }
    constexpr value_t const &operator*() const & noexcept { return outcome_; }
    constexpr value_t &&operator*() && noexcept { return std::move(outcome_); }
    constexpr value_t *operator->() noexcept { return &outcome_; }
    constexpr value_t const *operator->() const noexcept { return &outcome_; }

    /**
     *  @brief Tuple protocol behind <tt>auto [value, status]</tt>, returning the value @b by value.
     *
     *  A reference would bind into storage that was never constructed when the status is a failure,
     *  which reads as garbage and trips no sanitizer, so the failure path default-constructs
     *  instead. Offered only where that is possible: a type a factory returns default-constructs to
     *  the empty state a move leaves behind, unless it is a store or transaction over a comparator
     *  that has no default constructor, which callers check and dereference instead.
     */
    template <std::size_t index_>
        requires(std::is_nothrow_default_constructible_v<value_t>)
    constexpr auto get() && noexcept {
        if constexpr (index_ == 0) return succeeded(status_) ? value_t {std::move(outcome_)} : value_t {};
        else return status_;
    }

    template <std::size_t index_>
        requires(std::is_nothrow_default_constructible_v<value_t> && std::is_nothrow_copy_constructible_v<value_t>)
    constexpr auto get() const & noexcept {
        if constexpr (index_ == 0) return succeeded(status_) ? value_t {outcome_} : value_t {};
        else return status_;
    }
};

/**
 *  @brief Whether @p result carries @p status: why it failed, or success when it holds a value.
 *
 *  Saves a @c .status() at the call site, and reads the way the question is asked out loud. C++20
 *  synthesizes the reversed and negated forms, so this one definition covers all four spellings.
 */
template <typename value_type_>
[[nodiscard]] constexpr bool operator==(expected<value_type_> const &result, status_t status) noexcept {
    return result.status() == status;
}

/**
 *  @brief Whether @p result holds a value equal to @p value.
 *
 *  @warning A failed @c expected equals no value, so a @c false answer covers both "held something
 *      else" and "held nothing at all". Where a test needs those apart, check the result first and
 *      compare the value second.
 *
 *  Excluded for @c status_t so the overload above stays the one that answers a status, which also
 *  keeps @c expected<status_t> unambiguous - there, this asks about the reason and not the payload.
 */
template <typename value_type_, typename comparable_type_>
    requires(!std::same_as<std::remove_cvref_t<comparable_type_>, status_t>) &&
            requires(value_type_ const &held, comparable_type_ const &other) {
                { held == other } -> std::convertible_to<bool>;
            }
[[nodiscard]] constexpr bool operator==(expected<value_type_> const &result, comparable_type_ const &value) noexcept {
    return result.has_value() && *result == value;
}

/**
 *  @brief Whether @p type_ copies through a @c noexcept @c .copy() answering an expected-like
 *      result, so a type that cannot copy without failing still joins safe copy operations.
 *
 *  Expected-like is the shape this library's @c expected shares with other libraries' own: success
 *  tested through an @c explicit @c operator @c bool, and the copy taken out as <tt>auto [value,
 *  status]</tt>. Only that shape is asked for, so a string from another library is a key here and this
 *  library never names its result type.
 */
template <typename type_>
concept a_type_with_copy_method = requires(type_ const &t) {
    { t.copy() } noexcept;
    { static_cast<bool>(t.copy()) } noexcept;
};

/** Whether the @c .copy() of @p type_ answers this library's own @c expected, whose reason for a
 *  failure passes through as it is. */
template <typename type_>
concept a_type_with_copy_into_expected = requires(type_ const &t) {
    { t.copy() } noexcept -> std::same_as<expected<type_>>;
};

/** Concept checking if a type has a static @c .make() method returning @c expected<T>. This allows
 *  types with potentially throwing constructors to participate in safe construction. */
template <typename type_, typename... args_types_>
concept a_type_with_make_method = requires(args_types_ &&...args) {
    { type_::make(std::forward<args_types_>(args)...) } noexcept -> std::same_as<expected<type_>>;
};

/**
 *  @brief Copies @p object through its @c noexcept copy constructor, or its @c copy method.
 *  @return The copy.
 *
 *  @par Statuses:
 *  - Any status the @c copy method of @p object returns passes through unchanged, where it returns
 *    this library's @c expected.
 *  - @c unknown_k where it returns another library's result and that result failed, since its
 *    reason is one this library cannot read.
 */
template <typename object_type_>
expected<object_type_> copy_safely(object_type_ const &object) noexcept {
    if constexpr (std::is_nothrow_copy_constructible_v<object_type_>)
        return expected<object_type_>(object_type_ {object}, success_k);
    else if constexpr (a_type_with_copy_into_expected<object_type_>) return object.copy();
    else if constexpr (a_type_with_copy_method<object_type_>) {
        auto copied = object.copy();
        if (!copied) return unknown_k;
        auto [value, status] = std::move(copied);
        return expected<object_type_>(std::move(value), success_k);
    }
    else {
        static_assert(std::is_nothrow_copy_constructible_v<object_type_> || a_type_with_copy_method<object_type_>,
                      "a copy reports failure by status, so it must not throw or must go through .copy()");
        return status_t::unknown_k;
    }
}

/**
 *  @brief Takes @p object over when it is an rvalue, as a move iterator hands one, and copies it
 *      through @c copy_safely otherwise, so a sorted build moves what a caller gave up and copies
 *      what it lent.
 *
 *  @par Statuses:
 *  - Any status the @c copy method of @p object returns passes through unchanged.
 */
template <typename object_type_>
expected<std::remove_cvref_t<object_type_>> move_or_copy_safely(object_type_ &&object) noexcept {
    using owned_t = std::remove_cvref_t<object_type_>;
    if constexpr (std::is_rvalue_reference_v<object_type_ &&>)
        return expected<owned_t>(owned_t(std::move(object)), success_k);
    else return copy_safely(object);
}

/**
 *  @brief Copies @p comparable into an owned @p identifier_type_: through @c copy_safely where it
 *      already is one, and by conversion where it is another type the store compares against.
 *
 *  Converting an identifier into itself would ask for its copy constructor, which a key owning its
 *  bytes deletes in favour of @c copy.
 */
template <typename identifier_type_, typename comparable_type_>
expected<identifier_type_> copy_identifier(comparable_type_ const &comparable) noexcept {
    if constexpr (std::is_same_v<comparable_type_, identifier_type_>) return copy_safely(comparable);
    else return copy_safely<identifier_type_>(identifier_type_ {comparable});
}

/**
 *  @brief Whether duplicating this type can refuse, which is the whole reason a batch stages.
 *
 *  A type that copies without throwing duplicates by copy construction and cannot report anything,
 *  so a batch over it needs no staging - securing the room is the only failure it has left.
 *  Declaring @c copy is not the question: @c mapping declares one unconditionally, and a mapping of
 *  two trivial halves still cannot refuse.
 */
template <typename type_>
concept a_type_with_fallible_copy = !std::is_nothrow_copy_constructible_v<type_>;

/**
 *  @brief Hands @p stage_one every element of [ @p first, @p last ), duplicated outside the target.
 *
 *  @param[in] first Beginning of range to stage.
 *  @param[in] last End of range to stage.
 *  @param[in] stage_one Receives one element by rvalue and reports where it landed. Must be
 *      @c noexcept.
 *
 *  A range handing over lvalues duplicates through @c copy_safely, so an element refusing its own
 *  copy stops the batch with that reason rather than with the allocator's; a range handing over
 *  rvalues moves, which is what a move iterator asks for. Nothing here reaches the destination -
 *  what @p stage_one does with an element is where a batch decides whether it can still be undone.
 *
 *  @par Statuses:
 *  - Any status an element's @c copy or @p stage_one returns passes through unchanged.
 */
template <typename value_type_, a_readable_iterator input_iterator_type_, typename stage_one_type_>
status_t stage_each(input_iterator_type_ first, input_iterator_type_ last, stage_one_type_ &&stage_one) noexcept {
    for (; first != last; ++first) {
        if constexpr (!std::is_lvalue_reference_v<decltype(*first)>) {
            if (status_t const staged = stage_one(value_type_(*first)); failed(staged)) return staged;
        }
        else {
            expected<std::remove_cvref_t<decltype(*first)>> duplicated = copy_safely(*first);
            if (!duplicated) return duplicated.status();
            if (status_t const staged = stage_one(value_type_(*std::move(duplicated))); failed(staged)) return staged;
        }
    }
    return success_k;
}

#pragma endregion Copying and Construction

#pragma region Key Extraction

/**
 *  @brief Checks if a type has a @c comparable_particle member.
 *
 *  @code{.cpp}
 *  struct with_particle { using comparable_particle = int; };
 *  struct without_particle {};
 *  static_assert(has_comparable_particle<with_particle>::value, "Should have comparable_particle");
 *  static_assert(!has_comparable_particle<without_particle>::value, "Should not have comparable_particle");
 *  @endcode
 */
template <typename, typename = void>
struct has_comparable_particle : std::false_type {};

template <typename value_type_>
struct has_comparable_particle<value_type_, std::void_t<typename value_type_::comparable_particle>> : std::true_type {};

/**
 *  @brief If @c can_be_mapping_type_ is a mapping, exposes its @c key_type as @c ::type. Otherwise,
 *      exposes @c can_be_mapping_type_ itself as @c ::type.
 *
 *  @code{.cpp}
 *  using pair = mapping<int, std::string>;
 *  static_assert(std::is_same_v<mapping_key_type_or_itself<pair>::type, int>, "Must be int");
 *  static_assert(std::is_same_v<mapping_key_type_or_itself<double>::type, double>, "Must be double");
 *  @endcode
 */
template <typename can_be_mapping_type_, bool = a_mapping<can_be_mapping_type_>>
struct mapping_key_type_or_itself {
    using type = can_be_mapping_type_;
};

template <typename can_be_mapping_type_>
struct mapping_key_type_or_itself<can_be_mapping_type_, true> {
    using type = typename can_be_mapping_type_::key_type;
};

/** Helper method to extract mapping key or return the object itself. Useful for generic code that
 *  works with both mappings and simple keys. */
template <typename can_be_mapping_type_>
typename mapping_key_type_or_itself<can_be_mapping_type_>::type const & //
mapping_key_or_itself(can_be_mapping_type_ const &can_be_mapping) noexcept {
    if constexpr (a_mapping<can_be_mapping_type_>) return can_be_mapping.key;
    else return can_be_mapping;
}

/**
 *  @brief If @c can_be_mapping_type_ is a mapping, exposes its @c mapped_type as @c ::type.
 *      Otherwise, exposes @c void as @c ::type.
 *
 *  @code{.cpp}
 *  using pair = mapping<int, std::string>;
 *  static_assert(std::is_same_v<mapped_value_type_or_void<pair>::type, std::string>, "Must be string");
 *  static_assert(std::is_same_v<mapped_value_type_or_void<double>::type, void>, "Must be void");
 *  @endcode
 */
template <typename can_be_mapping_type_, bool = a_mapping<can_be_mapping_type_>>
struct mapped_value_type_or_void {
    using type = void;
};

template <typename can_be_mapping_type_>
struct mapped_value_type_or_void<can_be_mapping_type_, true> {
    using type = typename can_be_mapping_type_::mapped_type;
};

/**
 *  @section shared_correctness_of_comparisons Correctness of Comparisons
 *
 *  For @c std::set, @c std::map, or similar containers we only require the keys to provide
 *  @b strict-weak-ordering comparisons. It's enough to simply define a comparator that returns a
 *  boolean result for two comparable objects. Since C++ 20, comparisons are better formalized:
 *
 *  - @c std::strong_ordering - equivalent values are fully interchangeable, all are comparable!
 *  - @c std::weak_ordering - equivalent values may be non-interchangeable, but all are comparable!
 *  - @c std::partial_ordering - equivalent values may be non-interchangeable or incomparable!
 *
 *  Assuming that @c float values can be @c NaN and thus incomparable, we shouldn't be able to
 *  construct a @c std::set<float> since the ordering is only partial, but GCC still compiles it.
 *
 *  @section shared_optimization_opportunities Optimization Opportunities
 *
 *  Oftentimes, when dealing with heavy objects as keys (e.g., strings, composite structures), we
 *  want to avoid storing many copies of the full object just to perform comparisons and lookups.
 *  Instead, we can distill a lightweight "particle" from the heavy object that captures its
 *  identity for ordering purposes. Examples may be:
 *
 *  - Non-owning @c std::string_view for @c std::string keys
 *  - Integer identifiers extracted from composite structures
 *
 *  If the @c comparator_type_ has a @c value_type member - indicating some form of a unique
 *  identifier can be distilled from @c comparable_type_ - we expose it via @c ::type. Else, if the
 *  @c comparable_type_ is a @c mapping, we use its @c key_type as the identifier. Else, we use the
 *  @c comparable_type_ itself as the identifier.
 */
template <typename comparator_type_, typename comparable_type_, bool = has_comparable_particle<comparator_type_>::value>
struct comparable_particle_of {
    using type = typename mapping_key_type_or_itself<comparable_type_>::type;
};

template <typename comparator_type_, typename comparable_type_>
struct comparable_particle_of<comparator_type_, comparable_type_, true> {
    using type = typename comparator_type_::comparable_particle;
};

#pragma endregion Key Extraction

#pragma region Optimistic Concurrency

/**
 *  @brief The counter behind all three positions a version can be named by.
 *
 *  A @b generation dates a transaction's private versions and orders nothing anyone else sees; a
 *  @b commit @b stamp, spelled @c commit_stamp_t, orders visibility; and a @b snapshot is a stamp
 *  somebody is reading at. One type carries all three, so a parameter is named for the role it
 *  plays rather than for the type it has.
 */
using generation_t = std::int64_t;

/**
 *  @brief The generation no stored entry can carry, standing for a key that is not there.
 *
 *  Generations are handed out pre-incremented, so the first is 1 and zero is free to mean absence.
 *  A watch on an absent key must be anchored to this rather than to the watching transaction's own
 *  generation, which @c rollback reassigns - otherwise the watch stops matching itself.
 */
inline constexpr generation_t absent_generation_k = 0;

/**
 *  @brief When a version became visible, or that it never has.
 *
 *  The sentinel is the @b maximum rather than zero so that visibility is a single comparison
 *  against a reader's snapshot: an uncommitted version is newer than every snapshot that will ever
 *  be taken, and so falls out of @c visible_at without a second branch asking whether it is still
 *  staged. Zero would have made "not yet visible" compare as "visible since the beginning of time".
 */
enum class commit_stamp_t : generation_t { uncommitted_k = (std::numeric_limits<generation_t>::max)() };

/** Whether a version stamped @p stamp is visible to a reader holding @p snapshot. */
constexpr bool visible_at(commit_stamp_t stamp, generation_t snapshot) noexcept {
    return static_cast<generation_t>(stamp) <= snapshot;
}

/** The snapshot a reader that takes none holds: every stamp a commit can ever draw is at or below
 *  it, and only @c commit_stamp_t::uncommitted_k sits above. */
inline constexpr generation_t latest_snapshot_k = (std::numeric_limits<generation_t>::max)() - 1;

/** Whether @p stamp was drawn at all, which is what a reader taking no snapshot asks. */
constexpr bool visible_now(commit_stamp_t stamp) noexcept { return visible_at(stamp, latest_snapshot_k); }

/**
 *  @brief Where a transaction opens: the snapshot it reads, and the generation dating its versions.
 *
 *  One struct rather than two parameters, because both are @c generation_t and a caller swapping
 *  them compiles today. Named members make the swap ill-formed wherever a designated initializer
 *  spells them, since the language requires those in declaration order.
 */
struct opened_at_t {

    /** The stamp every read under this transaction is answered at. */
    generation_t snapshot {0};

    /** The stamp dating the versions it stages, which orders nothing anyone else sees. */
    generation_t generation {0};
};

/**
 *  @brief What a reader is promised, named as Jepsen names it and ordered by strength.
 *
 *  The top two differ only in when a commit becomes visible, never in what they refuse: both
 *  validate every read, so neither admits write skew or a phantom. @c strict_serializable_k
 *  additionally waits for its own publication before returning, so a transaction opening after a
 *  commit returned cannot be ordered before it. A transaction commit waits at both levels, so the
 *  difference reaches only a sharded commit and a write made outside a transaction.
 *
 *  @see https://jepsen.io/consistency
 */
enum class isolation_t : std::uint8_t {
    read_committed_k = 0,
    monotonic_atomic_view_k = 1,
    snapshot_k = 2,
    serializable_k = 3,
    strict_serializable_k = 4,
};

/**
 *  @brief Whether a walk carries on after handing an element over.
 *
 *  One type for both sides. A caller's callback answers it, and so does every step inside a walk,
 *  because no boundary separates the two: @c basic_flat_set compares against @c halt_k directly,
 *  and @c probe_to_visit documents this as the return of a callback the caller supplies.
 */
enum class walk_control_t : bool {

    /** The walk carries on with whatever it has next - the same probe run, or the merged order. */
    resume_k,

    /** Whoever answered has what it came for, and the walk stops here. */
    halt_k,
};

/**
 *  @brief Whether @p callback_type_ can stop a walk, rather than taking every element offered.
 *
 *  A callback answering @c walk_control_t is asked whether to carry on; one answering @c void is
 *  asking for everything. The difference is resolved where the walk runs rather than by a flag.
 */
template <typename callback_type_, typename... args_types_>
constexpr bool halts_the_walk = requires(callback_type_ &callback, args_types_... args) {
    { callback(args...) } noexcept -> std::same_as<walk_control_t>;
};

/** Hands @p args to @p callback and answers whether the walk carries on. A callback that cannot
 *  say resumes it, so a walk asks here instead of branching on the shape. */
template <typename callback_type_, typename... args_types_>
[[nodiscard]] constexpr walk_control_t hand_over(callback_type_ &&callback, args_types_ &&...args) noexcept {
    if constexpr (halts_the_walk<callback_type_, args_types_...>) return callback(args...);
    else {
        callback(args...);
        return walk_control_t::resume_k;
    }
}

/** Hands a walk's first element to @p callback and halts it, for a search wanting one match from
 *  a walk that would otherwise visit every one. */
template <typename callback_type_>
struct first_only {
    callback_type_ &callback;

    template <typename element_type_>
    constexpr walk_control_t operator()(element_type_ &&element) const noexcept {
        callback(std::forward<element_type_>(element));
        return walk_control_t::halt_k;
    }
};

template <typename callback_type_>
first_only(callback_type_ &) -> first_only<callback_type_>;

/** Whether @p offered is at least as strong a promise as @p required. */
constexpr bool at_least(isolation_t offered, isolation_t required) noexcept {
    return static_cast<std::uint8_t>(offered) >= static_cast<std::uint8_t>(required);
}

/** Where a cursor's next step begins, which is a different question before and after the first. */
enum class cursor_seed_t : std::uint8_t {

    /** No bound was given and nothing has been handed over, so the walk starts at the least key. */
    the_smallest_k,

    /** A bound was given and nothing has been handed over, so that bound is inclusive. */
    the_given_bound_k,

    /** A key has been handed over, so the walk continues strictly above it. */
    past_the_last_k,
};

/**
 *  @brief Whether a cursor stops at a key it was given, or only when the store runs out.
 *
 *  Carried by the cursor rather than tested by the caller, because the comparator is the store's
 *  and a caller comparing a delivered key against a bound would be ordering keys the store owns.
 */
enum class cursor_limit_t : bool { the_whole_keyspace_k, up_to_the_bound_k };

/**
 *  @brief Whether an ordered cursor can still hand something over, once a step found it cannot.
 *
 *  A step that runs out latches this rather than re-probing, because nothing can put a key back
 *  below where the walk stopped: the store is held for the walk, and a cursor never steps back.
 */
enum class cursor_reach_t : bool {

    /** A step may still find a key. */
    walking_k,

    /** A step found the store spent or the bound reached, and every later step would too. */
    spent_k,
};

/**
 *  @brief Whether a transaction's writes are sitting in the store, invisible, or not there yet.
 *
 *  A committed transaction returns to @c pending_k and is immediately reusable, so there is no
 *  third state to name - @c commit on a @c pending_k transaction already reports
 *  @c operation_not_permitted_k.
 */
enum class staging_t : bool {

    /** Accepting writes; the store holds nothing of this transaction. */
    pending_k,

    /** The store has reserved every change, so @c commit allocates nothing and only stamps. */
    staged_k,
};

/** Whether an entry says its key is there, or says it was taken away and when. */
enum class presence_t : std::uint8_t {

    /** The key is there and this is its value. */
    present_k,

    /** The key was erased. The stamp survives so a watch can date the erasure. */
    erased_k,

    /** Never published: a staged transaction watches the key, and no other writer may take it. */
    watched_k,
};

/**
 *  @brief What a commit found when it went looking for the version it was asked to publish.
 *
 *  @c already_published_k is what makes a repeated identifier harmless: a commit listing one key
 *  twice finds the second pass settled rather than missing, which a two-state answer could only
 *  spell as the same success a fresh publish reports.
 */
enum class unmask_outcome_t : std::uint8_t {

    /** The staged version was there and now carries this commit's stamp. */
    unmasked_k,

    /** This commit had already published that version on an earlier pass. */
    already_published_k,

    /** No entry carries that generation, so nothing became visible. */
    version_missing_k,
};

/** Watch metadata for versioned elements. */
struct watch_t {
    generation_t generation {0};
    presence_t presence {presence_t::present_k};

    inline bool operator==(watch_t const &watch) const noexcept {
        return generation == watch.generation && presence == watch.presence;
    }
};

/**
 *  @brief What a watch on a key with no entry at all records.
 *
 *  A key erased through a transaction carries a committed tombstone and dates its absence by that
 *  tombstone's generation, which is what tells an absence nothing disturbed apart from one an
 *  insert and an erase closed over again. This constant is what remains with no tombstone to date.
 *
 *  @warning Absence is dated only while a tombstone survives, so a watch can miss drift once its
 *      tombstone is gone, and can report drift that is only the reclamation.
 *
 *  An erase taken outside a transaction drops the entry outright, and @c vacuum, @c clear and the
 *  ranged erases reclaim one a watch may still hold. Neither @c monotonic_store nor
 *  @c reference_store pins reclamation behind an open reader the way @c snapshot_store does.
 */
constexpr watch_t missing_watch() noexcept { return watch_t {absent_generation_k, presence_t::erased_k}; }

/**
 *  @brief The watch a read resolving to @p resolved should record, or @c missing_watch when it
 *      resolves to nothing at all. A committed tombstone keeps its own generation rather than
 *      collapsing onto the constant, so two absences separated by a commit do not compare equal.
 *
 *  Both ends of a watch must resolve through the same finder, or a tombstone one end cannot see
 *  reads as drift on the other. Both engines therefore watch through the finder validation uses.
 */
template <typename versioned_type_>
[[nodiscard]] constexpr watch_t watch_shape_of(versioned_type_ const *resolved) noexcept {
    if (!resolved) return missing_watch();
    return watch_t {resolved->generation, resolved->presence};
}

/** Whether a watched key moved between @p recorded and what it resolves to @p now. Not equality: an
 *  absence a vacuum stripped of its date is the absence that was already read. */
[[nodiscard]] inline bool watch_drifted(watch_t recorded, watch_t now) noexcept {
    if (recorded == now) return false;
    bool const stood_absent = recorded.presence == presence_t::erased_k;
    return !(stood_absent && now == missing_watch());
}

/**
 *  @brief Re-reads every watched identifier and reports whether any drifted since it was sampled.
 *  @param[in] watches The identifier-and-watch pairs a transaction accumulated.
 *  @param[in] resolve_latest Invoked as <tt>resolve_latest(identifier, on_found, on_missing)</tt>; must be
 *      @c noexcept.
 *
 *  @par Statuses:
 *  - @c read_conflict_k A watch drifted since it was sampled.
 */
template <typename watches_type_, typename resolver_type_>
status_t validate_watches(watches_type_ const &watches, resolver_type_ &&resolve_latest) noexcept {
    for (auto const &identifier_and_watch : watches) {
        // An identifier nothing resolves to keeps the shape it was given here, which is the absent one.
        watch_t latest = missing_watch();
        resolve_latest(
            identifier_and_watch.identifier, [&](auto const &entry) noexcept { latest = watch_shape_of(&entry); },
            no_op_t {});
        if (watch_drifted(identifier_and_watch.watch, latest)) return status_t::read_conflict_k;
    }
    return success_k;
}

template <typename identifier_type_>
struct dated_identifier {
    using identifier_t = identifier_type_;

    identifier_t identifier;
    generation_t generation {0};
};

template <typename identifier_type_>
struct watched_identifier {
    using identifier_t = identifier_type_;

    identifier_t identifier;
    watch_t watch;
};

/**
 *  @brief How one transaction reached one key, as independent claims rather than as a state.
 *
 *  A key can be read and be the endpoint of a range at once, so these are flags and not an
 *  enumeration. Nothing here dates anything: a transaction's snapshot is the only date its
 *  validator needs, which is what lets a read record no sampled value at all.
 *
 *  A range is an opening entry and the entry recorded next to it, which closes it: the adjacency is
 *  the pairing, which is what lets one sequence hold points and windows alike.
 *
 *  A window can also run off one end. An ordinal read depends on every key ordered before the one
 *  it lands on, and a bound read that finds nothing depends on everything above its bound, yet
 *  neither end has a key to name - there is no smallest @c std::string and no largest one. The
 *  unbounded flags say so, and the identifier stored beside such a flag is then ignored.
 */
enum class access_t : std::uint8_t {

    /** No claim on this key. */
    none_k = 0,

    /** Names exactly this key, so its whole version run is validated. */
    read_k = 1u << 0,

    /** Begins a range read at this key, inclusive. */
    opens_k = 1u << 1,

    /** Ends the range the previous entry opened, exclusive of this key. */
    closes_k = 1u << 2,

    /** On an opening entry, the range starts below every key. */
    from_the_lowest_k = 1u << 3,

    /** On a closing entry, the range runs past every key. */
    to_the_highest_k = 1u << 4,
};

/** Whether @p mask carries @p flag, spelled out because a scoped enum has no @c operator&. */
[[nodiscard]] constexpr bool holds(access_t mask, access_t flag) noexcept {
    return (static_cast<std::uint8_t>(mask) & static_cast<std::uint8_t>(flag)) != 0;
}

/** Both claims at once, for a key that is read and also opens a range. */
[[nodiscard]] constexpr access_t operator|(access_t first, access_t second) noexcept {
    return static_cast<access_t>(static_cast<std::uint8_t>(first) | static_cast<std::uint8_t>(second));
}

/**
 *  @brief One key a transaction read, and in what way.
 *
 *  Carries no generation, so it orders by key alone and a validator dates it against the
 *  transaction's snapshot rather than against whatever the read happened to see.
 */
template <typename identifier_type_>
struct accessed_identifier {
    using identifier_t = identifier_type_;

    identifier_t identifier;
    access_t access {access_t::read_k};
};

template <typename type_>
struct is_dating_identifier : public std::false_type {};

template <typename identifier_type_>
struct is_dating_identifier<dated_identifier<identifier_type_>> : public std::true_type {};

template <typename identifier_type_>
struct is_dating_identifier<watched_identifier<identifier_type_>> : public std::true_type {};

template <typename type_>
inline constexpr bool is_dating_identifier_v = is_dating_identifier<type_>::value;

/** Detects operands that carry a generation of their own, so ordering can separate versions. A
 *  @c watched_identifier keeps its generation inside @c watch, so it is ordered by key alone. */
template <typename type_>
concept a_generation_carrier = requires(type_ const &value) {
    { value.generation } -> std::convertible_to<generation_t>;
};

/** Detects a version-decorated value: a generation stamp @b and the payload it decorates. Stricter
 *  than @c a_generation_carrier on purpose - @c watch_t carries a generation and no payload, and
 *  would otherwise be peeled down a branch that does not compile. */
template <typename type_>
concept a_versioned_value = a_generation_carrier<type_> && requires(type_ const &value) { value.payload; };

/** Operands whose generation can break a tie, because a key can still be peeled out of them. A bare
 *  @c watch_t is the counter-example: it dates an entry without naming one, so it is compared
 *  against the entry it dates rather than fed to a comparator. */
template <typename type_>
concept a_version_ordered_operand =
    a_versioned_value<type_> || (a_generation_carrier<type_> && is_dating_identifier_v<type_>);

/** The identifier a version-decorated object is addressed by, with the metadata peeled off. A chain
 *  defers to the version it holds, a version to the value it wraps, and a dated identifier to the
 *  identifier inside it, so a plain key is reached from any of the shapes a store stores. */
template <typename type_>
decltype(auto) identifier_of(type_ const &object) noexcept {
    using dereferenced_t = std::remove_reference_t<type_>;
    if constexpr (requires { typename dereferenced_t::is_version_chain; }) return identifier_of(object.head);
    else if constexpr (is_dating_identifier_v<dereferenced_t>)
        return (typename dereferenced_t::identifier_t const &)object.identifier;
    else if constexpr (a_versioned_value<dereferenced_t>) return identifier_of(object.payload);
    else return mapping_key_or_itself(object);
}

/**
 *  @brief Decorates a value type with generation and visibility metadata for
 *      transactional containers.
 *
 *  @section shared_template_requirements Template Requirements
 *
 *  - @p value_type_ must be a value type (no references), nothrow default-constructible, and
 *    nothrow move constructible/assignable so that transactional staging can remain noexcept.
 *  - @p comparator_type_ must expose @c value_type describing the identifier used for ordering, and
 *    that identifier type must be nothrow copy-constructible to support watch bookkeeping.
 *  - @p value_type_ must be convertible to the identifier type and constructible from it, enabling
 *    the containers to extract keys for lookups and manufacture key-only tombstones for erases.
 */
template <typename value_type_, typename comparator_type_>
struct versioning_for {

    using value_t = value_type_;
    using value_type = value_t; // ? STL style

    using comparator_t = comparator_type_;
    using comparator_type = comparator_t; // ? STL style

    using identifier_t = typename comparable_particle_of<comparator_t, value_t>::type;
    using identifier_type = identifier_t; // ? STL style

    using generation_t = ashvardanian::smashtable::generation_t;
    using generation_type = generation_t; // ? STL style

    using watch_t = ashvardanian::smashtable::watch_t;
    using watch_type = watch_t; // ? STL style

    using dated_identifier_t = dated_identifier<identifier_t>;
    using watched_identifier_t = watched_identifier<identifier_t>;
    using accessed_identifier_t = accessed_identifier<identifier_t>;

    static_assert(!std::is_reference<value_t>(),
                  "entries are stored, moved and versioned by value, which a reference cannot be");
    static_assert(std::is_nothrow_copy_constructible_v<identifier_t> || a_type_with_copy_method<identifier_t>,
                  "To WATCH, the identifier must be nothrow copy constructible or provide .copy()");
    static_assert(std::is_nothrow_default_constructible<value_t>(),
                  "staging builds empty values in noexcept code, so they must default-construct without throwing");
    static_assert(std::is_nothrow_move_constructible<value_t>() && std::is_nothrow_move_assignable<value_t>(),
                  "To make all the methods `noexcept`, the moves must be safe too.");

    struct versioned_t {

        /** The stored value, with none of the metadata around it. */
        value_t payload;

        /** Which transaction wrote this version, which is how its own writer finds it again. */
        generation_t generation {0};

        /** Whether this version says the key is there, or says it was taken away. */
        presence_t presence {presence_t::present_k};

        /** When this version became visible, or @c uncommitted_k while it is only staged. */
        commit_stamp_t committed {commit_stamp_t::uncommitted_k};

        versioned_t() = default;
        versioned_t(versioned_t &&) noexcept = default;
        versioned_t &operator=(versioned_t &&) noexcept = default;
        versioned_t(versioned_t const &) noexcept = delete;
        versioned_t &operator=(versioned_t const &) noexcept = delete;
        versioned_t(value_t &&value) noexcept : payload(std::move(value)) {}

        bool operator==(watch_t const &watch) const noexcept {
            return generation == watch.generation && presence == watch.presence;
        }
    };

    using versioned_entry_t = versioned_t;

    struct versioned_comparator_t {
        using is_transparent = void;

        /**
         *  @brief The comparator this wrapper was built with, consulted for every comparison.
         *
         *  Held rather than manufactured on demand: a comparator that carries state - a direction
         *  flag, a collation table, a dispatch pointer - answers differently from a
         *  default-constructed one, so building a fresh instance per comparison silently discards
         *  whatever the container was given.
         */
        SMASHTABLE_NO_UNIQUE_ADDRESS_ comparator_t comparator;

        versioned_comparator_t() noexcept
            requires std::is_default_constructible_v<comparator_t>
            : comparator() {}
        explicit versioned_comparator_t(comparator_t const &other) noexcept : comparator(other) {}

        /**
         *  @brief Peels a stored object down to the identifier it orders by.
         *  @note One projection, shared with the unordered path, so an ordered and an unordered
         *      store can never disagree about which part of an entry identifies it.
         */
        template <typename type_>
        decltype(auto) comparable(type_ const &object) const noexcept {
            return identifier_of(object);
        }

        template <typename first_type_, typename second_type_>
        bool per_version_compare(first_type_ const &a, second_type_ const &b) const noexcept {
            auto a_less_b = comparator(comparable(a), comparable(b));
            auto b_less_a = comparator(comparable(b), comparable(a));
            return !a_less_b && !b_less_a ? a.generation < b.generation : a_less_b;
        }

        template <typename first_type_, typename second_type_>
        bool per_key_compare(first_type_ const &a, second_type_ const &b) const noexcept {
            return comparator(comparable(a), comparable(b));
        }

        template <typename first_type_, typename second_type_>
        bool less(first_type_ const &a, second_type_ const &b) const noexcept {
            using first_t = std::remove_reference_t<first_type_>;
            using second_t = std::remove_reference_t<second_type_>;
            static_assert(!std::is_same_v<first_t, watch_t> && !std::is_same_v<second_t, watch_t>,
                          "A watch dates an entry without naming one, so it is compared with `==`, never ordered");
            if constexpr (a_version_ordered_operand<first_t> && a_version_ordered_operand<second_t>)
                return per_version_compare(a, b);
            else return per_key_compare(a, b);
        }

        template <typename first_type_, typename second_type_>
        bool operator()(first_type_ const &a, second_type_ const &b) const noexcept {
            return less(a, b);
        }

        template <typename first_type_, typename second_type_>
        bool same(first_type_ const &a, second_type_ const &b) const noexcept {
            return !less(a, b) && !less(b, a);
        }
    };
};

/** Hashes a version-decorated object by the identifier inside it, ignoring the metadata. An
 *  unordered store addresses an entry by hash rather than by order, so this is what
 *  @c versioned_comparator_t is to an ordered one. */
template <typename hasher_type_>
struct per_key_hasher {
    using is_transparent = void;

    /** The hasher this wrapper was built with, consulted for every element. */
    SMASHTABLE_NO_UNIQUE_ADDRESS_ hasher_type_ hasher;

    per_key_hasher() noexcept
        requires std::is_default_constructible_v<hasher_type_>
        : hasher() {}
    explicit per_key_hasher(hasher_type_ const &other) noexcept : hasher(other) {}

    template <typename type_>
    std::size_t operator()(type_ const &object) const noexcept {
        return hasher(identifier_of(object));
    }
};

/** Compares version-decorated objects by the identifier inside them, ignoring the metadata. Paired
 *  with @c per_key_hasher, since an open-addressed table needs both to place an entry. */
template <typename equals_type_>
struct per_key_equals {
    using is_transparent = void;

    /** The equality this wrapper was built with, consulted for every comparison. */
    SMASHTABLE_NO_UNIQUE_ADDRESS_ equals_type_ equals;

    per_key_equals() noexcept
        requires std::is_default_constructible_v<equals_type_>
        : equals() {}
    explicit per_key_equals(equals_type_ const &other) noexcept : equals(other) {}

    template <typename first_type_, typename second_type_>
    bool operator()(first_type_ const &first, second_type_ const &second) const noexcept {
        return equals(identifier_of(first), identifier_of(second));
    }
};

/**
 *  @brief Compares version-decorated objects by identifier @b and generation, so versions do not
 *      collapse. A bare key matches every version of that key - which is what a visibility walk
 *      asks - while a dated identifier matches exactly one, which is what a commit asks.
 *
 *  Paired with @c per_key_hasher, which keeps peeling to the bare key so every version of a key
 *  shares one probe run; only equality widens. The ordered core needs no counterpart, since
 *  @c versioned_comparator_t::less already routes to @c per_version_compare when both operands
 *  carry a date.
 */
template <typename equals_type_>
struct per_version_equals {
    using is_transparent = void;

    /** The equality this wrapper was built with, consulted for every comparison. */
    SMASHTABLE_NO_UNIQUE_ADDRESS_ equals_type_ equals;

    per_version_equals() noexcept
        requires std::is_default_constructible_v<equals_type_>
        : equals() {}
    explicit per_version_equals(equals_type_ const &other) noexcept : equals(other) {}

    template <typename first_type_, typename second_type_>
    bool operator()(first_type_ const &first, second_type_ const &second) const noexcept {
        if (!equals(identifier_of(first), identifier_of(second))) return false;
        using first_t = std::remove_reference_t<first_type_>;
        using second_t = std::remove_reference_t<second_type_>;
        if constexpr (a_version_ordered_operand<first_t> && a_version_ordered_operand<second_t>)
            return first.generation == second.generation;
        else return true;
    }
};

/**
 *  @brief Whether a store validates what a transaction read, so a commit over it can be refused.
 *
 *  Below @c serializable_k a read files nothing and is answered and forgotten, so a wrapper marking
 *  the partition a read touched would buy a lock for a check nobody makes.
 */
template <typename store_type_>
concept a_read_validating_store = at_least(store_type_::isolation_k, isolation_t::serializable_k);

#pragma endregion Optimistic Concurrency

#pragma region Device Portability

/**
 *  @brief The span two counters must not share if neither is to invalidate the other's line.
 *
 *  Over-padding costs a computable number of bytes; under-padding is a throughput cliff that grows
 *  with the core count, so 128 is the default. It covers Apple silicon and POWER, and x86-64,
 *  whose adjacent-line prefetch makes a 64-byte line behave as a 128-byte one for a writer;
 *  AArch64 Linux takes it too, since a build for Neoverse cannot be told from one for Asahi on
 *  Apple silicon. s390x lines are 256 bytes, and wasm, with no coherence to protect, takes 64.
 */
#if !defined(SMASHTABLE_DEFAULT_ALIGNMENT)
#if SMASHTABLE_ARCH_S390X_
#define SMASHTABLE_DEFAULT_ALIGNMENT 256
#elif SMASHTABLE_ARCH_WASM_
#define SMASHTABLE_DEFAULT_ALIGNMENT 64
#else
#define SMASHTABLE_DEFAULT_ALIGNMENT 128
#endif
#endif

inline constexpr std::size_t cache_line_bytes_k = SMASHTABLE_DEFAULT_ALIGNMENT;
static_assert(cache_line_bytes_k >= 32 && (cache_line_bytes_k & (cache_line_bytes_k - 1)) == 0,
              "a cache line is a power of two, and no target here has one below 32 bytes");

/**
 *  @brief The bit intrinsics every container here counts slots with.
 *
 *  @warning These are aliases rather than direct calls to @c std because libstdc++'s <tt>\<bit\></tt> is
 *      not usable from device code.
 *
 *  Its functions are @c constexpr, so @c --expt-relaxed-constexpr lets a kernel call them and they
 *  compile without a diagnostic, but @c nvcc folds most of them against a zeroed argument: with
 *  CUDA 12.8 and GCC 14, @c std::popcount over 64 bits, @c std::countr_zero over either width and
 *  @c std::countl_zero over 64 bits each return the answer for an input of zero. Silently wrong
 *  results, not a compile error, which is what makes the alias worth having.
 */
#if defined(__CUDACC__)

using ::cuda::std::countl_zero;
using ::cuda::std::countr_one;
using ::cuda::std::countr_zero;
using ::cuda::std::popcount;
using ::cuda::std::rotr;

#else

using std::countl_zero;
using std::countr_one;
using std::countr_zero;
using std::popcount;
using std::rotr;

#endif

/**
 *  @brief The atomic vocabulary every lock-free path in this library is written against.
 *
 *  Under a device compiler this resolves to @c cuda::atomic_ref at device scope, which is the
 *  widest scope a kernel spanning several blocks needs and the only one under which a header
 *  touched from two blocks is ordered at all. Everywhere else it is @c std::atomic_ref, and the two
 *  agree on the operations used here - @c fetch_or, @c fetch_xor, @c fetch_add, @c fetch_sub and
 *  @c load.
 *
 *  The memory orders travel as named constants because the CUDA enumeration is a distinct type from
 *  @c std::memory_order, so the call sites cannot spell either one directly.
 */
#if defined(__CUDACC__)

template <typename scalar_type_>
using atomic_ref = ::cuda::atomic_ref<scalar_type_, ::cuda::thread_scope_device>;

using memory_order_t = ::cuda::std::memory_order;

inline constexpr auto memory_order_relaxed_k = ::cuda::std::memory_order_relaxed;
inline constexpr auto memory_order_acquire_k = ::cuda::std::memory_order_acquire;
inline constexpr auto memory_order_release_k = ::cuda::std::memory_order_release;
inline constexpr auto memory_order_acq_rel_k = ::cuda::std::memory_order_acq_rel;

#else

template <typename scalar_type_>
using atomic_ref = std::atomic_ref<scalar_type_>;

using memory_order_t = std::memory_order;

inline constexpr auto memory_order_relaxed_k = std::memory_order_relaxed;
inline constexpr auto memory_order_acquire_k = std::memory_order_acquire;
inline constexpr auto memory_order_release_k = std::memory_order_release;
inline constexpr auto memory_order_acq_rel_k = std::memory_order_acq_rel;

#endif

/**
 *  @brief The alignment @c atomic_ref demands of a counter updated through it.
 *
 *  A 64-bit integer is only 4-byte aligned by default on a 32-bit target, while @c atomic_ref needs
 *  8, so a counter that is perfectly well-behaved on x86-64 becomes undefined when built for i386.
 *  Every counter the helpers below touch carries this.
 */
template <std::integral integral_type_>
inline constexpr std::size_t atomic_alignment = atomic_ref<integral_type_>::required_alignment;

/**
 *  @brief Relaxed atomic increment of a plain counter, returning the post-increment value.
 *
 *  Relaxed suffices for a counter read by value - a statistic, or a version stamp compared for
 *  identity and recency - because one location has a total modification order. It publishes
 *  nothing: a caller needing the data a counter describes to be visible must order that itself.
 */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_>
constexpr integral_type_ atomic_add_fetch(integral_type_ &counter, integral_type_ addend) noexcept {
    return atomic_reference_<integral_type_>(counter).fetch_add(addend, memory_order_relaxed_k) + addend;
}

/**
 *  @brief Atomic read of a counter other threads may be incrementing, relaxed unless @p order asks
 *      for more. Needed wherever a plain read would race an @c atomic_add_fetch on the same field.
 *  @warning The counter is read through a @c const path but must not be a @c const @b object - an
 *      @c atomic_ref over one is undefined. Every caller reaches a mutable member of a mutable
 *      container through a @c const member function, which is what makes the cast below sound.
 */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_>
constexpr integral_type_ atomic_load(integral_type_ const &counter,
                                     memory_order_t order = memory_order_relaxed_k) noexcept {
    return atomic_reference_<integral_type_>(const_cast<integral_type_ &>(counter)).load(order);
}

/** Relaxed atomic write of a counter other threads may be reading. The mirror of @c atomic_load,
 *  and just as unordered: a caller needing the data a counter describes to be visible alongside it
 *  must order that itself. */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_>
constexpr void atomic_store(integral_type_ &counter, integral_type_ value) noexcept {
    atomic_reference_<integral_type_>(counter).store(value, memory_order_relaxed_k);
}

/**
 *  @brief Reads @p word through a read-modify-write, getting the newest value, never an older one.
 *
 *  A plain load may read a stale write; a read-modify-write reads the newest and joins its release
 *  sequence, so a store made before this call is visible to whoever reads the word afterwards. That
 *  is what an announce-then-re-read protocol needs and what a load cannot give it.
 */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_>
constexpr integral_type_ atomic_load_newest(integral_type_ &word) noexcept {
    return atomic_reference_<integral_type_>(word).fetch_add(integral_type_ {0}, memory_order_acq_rel_k);
}

/** Relaxed atomic decrement of a plain counter, returning the post-decrement value. */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_>
constexpr integral_type_ atomic_sub_fetch(integral_type_ &counter, integral_type_ subtrahend) noexcept {
    return atomic_reference_<integral_type_>(counter).fetch_sub(subtrahend, memory_order_relaxed_k) - subtrahend;
}

/**
 *  @brief Parks until @p counter stops reading @p observed, so a waiter costs no core as it waits.
 *  @warning Wakes only where writers call @c atomic_notify_all; bare @c atomic_store wakes nobody.
 *  @sa The same @c const-path caveat as @c atomic_load applies to the cast.
 */
template <std::integral integral_type_>
constexpr void atomic_wait(integral_type_ const &counter, integral_type_ observed) noexcept {
    atomic_ref<integral_type_>(const_cast<integral_type_ &>(counter)).wait(observed, memory_order_relaxed_k);
}

/** Wakes every waiter parked on @p counter. The mirror of @c atomic_wait. */
template <std::integral integral_type_>
constexpr void atomic_notify_all(integral_type_ &counter) noexcept {
    atomic_ref<integral_type_>(counter).notify_all();
}

#pragma endregion Device Portability

#pragma region Extended Atomics

/**
 *  @brief An atomic reference offering the read-modify-writes the standard has no spelling for.
 *
 *  Checks the reference @p reference_type_ over the word @p value_type_ it owns.
 *
 *  Two shapes matter here. A @b posted write is one whose result nobody reads, which a target with
 *  a no-return form can fire and never wait on. A @b bounded read-modify-write is one that writes
 *  only while the result stays inside a bound, which a target with a conditional form decides in
 *  one instruction - and, where it refuses, without taking the line exclusively at all.
 *
 *  A @b claim sets or clears one bit and answers whether it held, which @c lock @c bts or @c ldset
 *  decides without a loop.
 *
 *  Nothing here is a dependency: @c atomic_ref does not satisfy this, and every operation below
 *  falls back to the loop or the discarded result it replaces. ForkUnion ships references that do
 *  satisfy it, one per instruction set, so a caller already linking it passes one straight in.
 *
 *  @see https://github.com/ashvardanian/ForkUnion
 */
template <typename reference_type_, typename value_type_>
concept an_extended_atomic_ref = requires(reference_type_ reference, value_type_ value) {
    reference.store_add(value, memory_order_relaxed_k);
    reference.store_sub(value, memory_order_relaxed_k);
    reference.set_bits(value, memory_order_relaxed_k);
    reference.clear_bits(value, memory_order_relaxed_k);
    reference.flip_bits(value, memory_order_relaxed_k);
    reference.fetch_add_if_at_most(value, value, memory_order_relaxed_k);
    reference.fetch_sub_if_at_least(value, value, memory_order_relaxed_k);
    reference.fetch_max(value, memory_order_relaxed_k);
    reference.fetch_min(value, memory_order_relaxed_k);
    reference.store_max(value, memory_order_relaxed_k);
    reference.store_min(value, memory_order_relaxed_k);
    reference.fetch_test_and_set_bit(0u, memory_order_relaxed_k);
    reference.fetch_test_and_reset_bit(0u, memory_order_relaxed_k);
};

/** Posts @p addend onto @p word without reading what was there. */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_, typename order_type_>
constexpr void atomic_post_add(integral_type_ &word, integral_type_ addend, order_type_ order) noexcept {
    atomic_reference_<integral_type_> reference(word);
    if constexpr (an_extended_atomic_ref<atomic_reference_<integral_type_>, integral_type_>)
        reference.store_add(addend, order);
    else reference.fetch_add(addend, order);
}

/** Posts @p subtrahend off @p word without reading what was there. */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_, typename order_type_>
constexpr void atomic_post_sub(integral_type_ &word, integral_type_ subtrahend, order_type_ order) noexcept {
    atomic_reference_<integral_type_> reference(word);
    if constexpr (an_extended_atomic_ref<atomic_reference_<integral_type_>, integral_type_>)
        reference.store_sub(subtrahend, order);
    else reference.fetch_sub(subtrahend, order);
}

/** Posts @p bits set in @p word without reading what was there. */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_, typename order_type_>
constexpr void atomic_post_set_bits(integral_type_ &word, integral_type_ bits, order_type_ order) noexcept {
    atomic_reference_<integral_type_> reference(word);
    if constexpr (an_extended_atomic_ref<atomic_reference_<integral_type_>, integral_type_>)
        reference.set_bits(bits, order);
    else reference.fetch_or(bits, order);
}

/** Posts @p bits cleared in @p word without reading what was there. */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_, typename order_type_>
constexpr void atomic_post_clear_bits(integral_type_ &word, integral_type_ bits, order_type_ order) noexcept {
    atomic_reference_<integral_type_> reference(word);
    if constexpr (an_extended_atomic_ref<atomic_reference_<integral_type_>, integral_type_>)
        reference.clear_bits(bits, order);
    else reference.fetch_and(static_cast<integral_type_>(~bits), order);
}

/**
 *  @brief Raises @p word to @p floor unless it stands higher, so a stale floor never lowers it.
 *
 *  One instruction through a reference that spells @c fetch_max, and the compare-exchange loop it
 *  replaces otherwise. A word only ever raised this way is monotone whoever writes it.
 */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_>
constexpr void atomic_max_fetch(integral_type_ &word, integral_type_ floor) noexcept {
    atomic_reference_<integral_type_> reference(word);
    if constexpr (an_extended_atomic_ref<atomic_reference_<integral_type_>, integral_type_>)
        reference.store_max(floor, memory_order_release_k);
    else {
        integral_type_ observed = reference.load(memory_order_relaxed_k);
        while (observed < floor &&
               !reference.compare_exchange_weak(observed, floor, memory_order_release_k, memory_order_relaxed_k)) {}
    }
}

/**
 *  @brief Raises @p word to @p floor unless it stands higher, answering what it held before.
 *  @return What @p word held before, at or above @p floor exactly when nothing was written.
 *
 *  One instruction through a reference that spells @c fetch_max, which @c std::atomic_ref does not
 *  before C++26, and the compare-exchange loop it replaces otherwise. A word only ever raised this
 *  way is monotone whoever writes it.
 */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_, typename order_type_>
[[nodiscard]] constexpr integral_type_ atomic_fetch_max(integral_type_ &word, integral_type_ floor,
                                                        order_type_ order) noexcept {
    atomic_reference_<integral_type_> reference(word);
    if constexpr (an_extended_atomic_ref<atomic_reference_<integral_type_>, integral_type_>)
        return reference.fetch_max(floor, order);
    else {
        integral_type_ observed = reference.load(memory_order_acquire_k);
        while (observed < floor && !reference.compare_exchange_weak(observed, floor, order, memory_order_acquire_k)) {}
        return observed;
    }
}

/** Raises @p word to @p floor without reading what was there, which Arm spells @c stumax. */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_, typename order_type_>
constexpr void atomic_post_max(integral_type_ &word, integral_type_ floor, order_type_ order) noexcept {
    if constexpr (an_extended_atomic_ref<atomic_reference_<integral_type_>, integral_type_>)
        atomic_reference_<integral_type_>(word).store_max(floor, order);
    else { [[maybe_unused]] integral_type_ const before = atomic_fetch_max<atomic_reference_>(word, floor, order); }
}

/** Posts @p bits flipped in @p word without reading what was there. */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_, typename order_type_>
constexpr void atomic_post_flip_bits(integral_type_ &word, integral_type_ bits, order_type_ order) noexcept {
    atomic_reference_<integral_type_> reference(word);
    if constexpr (an_extended_atomic_ref<atomic_reference_<integral_type_>, integral_type_>)
        reference.flip_bits(bits, order);
    else reference.fetch_xor(bits, order);
}

/**
 *  @brief Adds @p addend to @p word only while the sum stays at or below @p limit.
 *  @return What @p word held before, which is above @p limit exactly when nothing was written.
 *
 *  The bound is the whole point: a predicate a loop would re-check after every failed exchange
 *  becomes an argument the instruction decides on, so a refused caller writes nothing and leaves
 *  the line where it was. Without the extended form this is the compare-exchange loop it replaces.
 */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_, typename order_type_>
[[nodiscard]] constexpr integral_type_ atomic_fetch_add_if_at_most(integral_type_ &word, integral_type_ addend,
                                                                   integral_type_ limit, order_type_ order) noexcept {
    atomic_reference_<integral_type_> reference(word);
    if constexpr (an_extended_atomic_ref<atomic_reference_<integral_type_>, integral_type_>)
        return reference.fetch_add_if_at_most(addend, limit, order);
    else {
        integral_type_ observed = reference.load(memory_order_acquire_k);
        while (observed <= limit && static_cast<integral_type_>(limit - observed) >= addend &&
               !reference.compare_exchange_weak(observed, static_cast<integral_type_>(observed + addend), order,
                                                memory_order_acquire_k)) {}
        return observed;
    }
}

/**
 *  @brief Subtracts @p subtrahend from @p word only while the difference stays at or above
 *      @p floor.
 *  @return What @p word held before, which is below @p floor exactly when nothing was written.
 */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_, typename order_type_>
[[nodiscard]] constexpr integral_type_ atomic_fetch_sub_if_at_least(integral_type_ &word, integral_type_ subtrahend,
                                                                    integral_type_ floor, order_type_ order) noexcept {
    atomic_reference_<integral_type_> reference(word);
    if constexpr (an_extended_atomic_ref<atomic_reference_<integral_type_>, integral_type_>)
        return reference.fetch_sub_if_at_least(subtrahend, floor, order);
    else {
        integral_type_ observed = reference.load(memory_order_acquire_k);
        while (observed >= floor && static_cast<integral_type_>(observed - floor) >= subtrahend &&
               !reference.compare_exchange_weak(observed, static_cast<integral_type_>(observed - subtrahend), order,
                                                memory_order_acquire_k)) {}
        return observed;
    }
}

/** Sets bit @p bit of @p word, below its width, and answers whether it was set before: a claim
 *  exactly one of several racing callers wins. */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_, typename order_type_>
[[nodiscard]] constexpr bool atomic_fetch_test_and_set_bit(integral_type_ &word, unsigned bit,
                                                           order_type_ order) noexcept {
    atomic_reference_<integral_type_> reference(word);
    if constexpr (an_extended_atomic_ref<atomic_reference_<integral_type_>, integral_type_>)
        return reference.fetch_test_and_set_bit(bit, order);
    else return (reference.fetch_or(static_cast<integral_type_>(integral_type_ {1} << bit), order) >> bit) & 1;
}

/** Clears bit @p bit of @p word, below its width, and answers whether it was set before. */
template <template <typename> class atomic_reference_ = atomic_ref, std::integral integral_type_, typename order_type_>
[[nodiscard]] constexpr bool atomic_fetch_test_and_reset_bit(integral_type_ &word, unsigned bit,
                                                             order_type_ order) noexcept {
    atomic_reference_<integral_type_> reference(word);
    if constexpr (an_extended_atomic_ref<atomic_reference_<integral_type_>, integral_type_>)
        return reference.fetch_test_and_reset_bit(bit, order);
    else return (reference.fetch_and(static_cast<integral_type_>(~(integral_type_ {1} << bit)), order) >> bit) & 1;
}

/**
 *  @brief Claims a clear bit of @p words with an acquiring set, scanning words in order and each
 *      word from its lowest clear bit.
 *  @return The claimed bit's position across @p words, or the total bit count when none was clear.
 *
 *  A lost race marks only the bit it lost and tries the next clear one of the same word, so a word
 *  costs one load and one claim per bit taken from under the caller. Bits released behind the scan
 *  are not seen. Release a claim with @c atomic_post_clear_bits at release order.
 */
template <template <typename> class atomic_reference_ = atomic_ref, std::unsigned_integral word_type_>
[[nodiscard]] constexpr std::size_t atomic_claim_first_clear_bit(std::span<word_type_> words) noexcept {
    constexpr std::size_t word_bits_k = sizeof(word_type_) * CHAR_BIT;
    for (std::size_t word_index = 0; word_index != words.size(); ++word_index) {
        word_type_ observed = atomic_reference_<word_type_>(words[word_index]).load(memory_order_relaxed_k);
        while (observed != (std::numeric_limits<word_type_>::max)()) {
            unsigned const bit = static_cast<unsigned>(countr_zero(static_cast<word_type_>(~observed)));
            if (!atomic_fetch_test_and_set_bit<atomic_reference_>(words[word_index], bit, memory_order_acquire_k))
                return word_index * word_bits_k + bit;
            observed |= static_cast<word_type_>(word_type_ {1} << bit);
        }
    }
    return words.size() * word_bits_k;
}

#pragma endregion Extended Atomics

#pragma region Numeric Helpers

/** The smaller of @p first and @p second; arithmetic only, so a caller's own @c min_of never
 *  meets this one by argument-dependent lookup. Spelled here because @c \<algorithm\> costs about
 *  ten thousand preprocessed lines, and the Windows headers' @c min and @c max macros would eat
 *  its unparenthesized calls. */
template <typename value_type_>
    requires std::is_arithmetic_v<value_type_>
constexpr value_type_ min_of(value_type_ first, value_type_ second) noexcept {
    return second < first ? second : first;
}

/** The larger of @p first and @p second, the @c max twin of @ref min_of. */
template <typename value_type_>
    requires std::is_arithmetic_v<value_type_>
constexpr value_type_ max_of(value_type_ first, value_type_ second) noexcept {
    return first < second ? second : first;
}

/** How many bits the size type holds here, which is not 64 everywhere. */
inline constexpr std::size_t size_bits_k = sizeof(std::size_t) * CHAR_BIT;

/** The largest @c std::size_t, which also serves as the "no such index" sentinel. */
inline constexpr std::size_t size_max_k = static_cast<std::size_t>(-1);

/** The number of bits needed to represent @p x, so @c 0 for zero and @c 1 for one. */
constexpr std::size_t bits_to_hold(std::size_t x) noexcept {
    return size_bits_k - static_cast<std::size_t>(countl_zero(x));
}

/**
 *  @brief Rounds up an integer to the next power of two. Returns 0 for input 0, and 1 for input 1.
 *  @param[in] x Value to round up.
 *  @return Smallest power of two greater than or equal to @p x, or 0 when there is no such power.
 */
constexpr std::size_t roundup_to_pow2(std::size_t x) noexcept {
    if (x <= 1) return x;
    std::size_t const shift = bits_to_hold(x - 1);
    // Anything above the largest representable power of two has no next one to round up to, and
    // shifting by the full width is undefined rather than saturating.
    if (shift >= size_bits_k) return 0;
    return std::size_t {1} << shift;
}

/**
 *  @brief What @c draw_below needs of a generator, which the standard spells the same way.
 *
 *  @c min and @c max must be usable in a constant expression, because @c draw_below sizes its mask
 *  from their span at compile time. A generator whose bounds are only known at run time satisfies
 *  @c std::uniform_random_bit_generator and would still fail here, so this asks for what is used
 *  rather than deferring to the standard concept and pulling <tt>\<random\></tt> into every unit.
 */
template <typename generator_type_>
concept a_uniform_random_bit_generator = requires(generator_type_ &generator) {
    typename generator_type_::result_type;
    { generator() } -> std::same_as<typename generator_type_::result_type>;
    requires std::same_as<decltype((generator_type_::min)()), typename generator_type_::result_type>;
    requires std::same_as<decltype((generator_type_::max)()), typename generator_type_::result_type>;
    requires((generator_type_::min)() < (generator_type_::max)());
};

/**
 *  @brief A uniform draw below @p bound, without the bias a modulo would introduce.
 *
 *  Masks to the next power of two and redraws when the value lands above the bound, which is
 *  unbiased because every value under the mask is equally likely and the surplus is simply
 *  discarded. At least half of the masked range is accepted, so fewer than two draws are expected.
 *
 *  @param[in] generator Any uniform random bit generator, as @c std::mt19937 and friends are.
 *  @param[in] bound One past the largest value that may be returned; zero and one draw nothing.
 *  @note A generator narrower than the bound, like the 32-bit @c std::mt19937, is called repeatedly
 *      and the results concatenated, since masking a short draw could never reach the high bits.
 */
template <typename generator_type_>
    requires a_uniform_random_bit_generator<std::remove_cvref_t<generator_type_>>
constexpr std::size_t draw_below(generator_type_ &&generator, std::size_t bound) noexcept {
    using generator_t = std::remove_reference_t<generator_type_>;
    if (bound <= 1) return 0;

    constexpr std::size_t generator_span_k = static_cast<std::size_t>((generator_t::max)() - (generator_t::min)());
    constexpr std::size_t generator_bits_k = bits_to_hold(generator_span_k);
    std::size_t const mask = roundup_to_pow2(bound) - 1;
    std::size_t const wanted_bits = bits_to_hold(mask);

    while (true) {
        std::size_t draw = static_cast<std::size_t>(generator() - (generator_t::min)());
        if constexpr (generator_bits_k < size_bits_k)
            for (std::size_t filled = generator_bits_k; filled < wanted_bits; filled += generator_bits_k)
                draw = (draw << generator_bits_k) | static_cast<std::size_t>(generator() - (generator_t::min)());
        draw &= mask;
        if (draw < bound) return draw;
    }
}

/**
 *  @brief Rounds up a value to the next multiple of a compile-time constant.
 *  @tparam value_type_ Type of value to round (must be integral).
 *  @tparam multiple_ The multiple to round up to (compile-time constant).
 *
 *  @param[in] x Value to round up.
 *  @return Smallest multiple of @p multiple_ greater than or equal to @p x.
 */
template <typename value_type_, value_type_ multiple_>
constexpr value_type_ roundup_to_multiple(value_type_ x) noexcept {
    return ((x + multiple_ - 1) / multiple_) * multiple_;
}

#pragma endregion Numeric Helpers

#pragma region Tree Search

/**
 *  @brief The searches every binary node shares, over its @c left, @c right and @c payload, so
 *      the AVL and weight-balanced nodes answer bounds identically.
 *  @tparam node_type_ The node deriving from this, which these walk and hand back.
 */
template <typename node_type_, typename comparator_type_>
struct binary_node_search {

    /** The node of the subtree at @p node holding @p comparable, or @c nullptr. */
    template <typename comparable_type_>
    static node_type_ *find(node_type_ *node, comparable_type_ const &comparable,
                            comparator_type_ const &comparator) noexcept {
        while (node) {
            if (comparator(mapping_key_or_itself(comparable), mapping_key_or_itself(node->payload))) node = node->left;
            else if (comparator(mapping_key_or_itself(node->payload), mapping_key_or_itself(comparable)))
                node = node->right;
            else break;
        }
        return node;
    }

    /** The first node of the subtree at @p node not ordered below @p comparable, or @c nullptr. */
    template <typename comparable_type_>
    static node_type_ *lower_bound(node_type_ *node, comparable_type_ const &comparable,
                                   comparator_type_ const &comparator) noexcept {
        node_type_ *result = nullptr;
        while (node) {
            if (comparator(mapping_key_or_itself(node->payload), mapping_key_or_itself(comparable))) node = node->right;
            else {
                result = node;
                node = node->left;
            }
        }
        return result;
    }

    /** The first node of the subtree at @p node ordered above @p comparable, or @c nullptr. */
    template <typename comparable_type_>
    static node_type_ *upper_bound(node_type_ *node, comparable_type_ const &comparable,
                                   comparator_type_ const &comparator) noexcept {
        node_type_ *result = nullptr;
        while (node) {
            if (comparator(mapping_key_or_itself(comparable), mapping_key_or_itself(node->payload))) {
                result = node;
                node = node->left;
            }
            else node = node->right;
        }
        return result;
    }
};

#pragma endregion Tree Search

#pragma region Tree Concepts

/**
 *  @brief Concept to detect if a tree type supports order statistics operations.
 *
 *  Order statistics allow O(log n) access to the k-th smallest element (select) and finding the
 *  rank (position) of an element. Weight-balanced trees support these operations, while standard
 *  AVL trees do not.
 *
 *  Checks the tree type @p tree_type_.
 */
template <typename tree_type_>
concept an_order_statistic_tree =
    requires(tree_type_ const &tree, std::size_t k, typename tree_type_::value_t const &value) {
        { tree.select(k) } -> std::convertible_to<typename tree_type_::node_t const *>;
        { tree.rank(value) } -> std::same_as<std::size_t>;
    };

#pragma endregion Tree Concepts

#pragma region Container Traits

/** A store whose members are bare keys, which is what @c *_set names. */
template <typename store_type_>
concept a_set_shaped_store = !a_mapping<typename store_type_::value_t>;

/** A store whose members pair a key with a value, which is what @c *_map names. */
template <typename store_type_>
concept a_map_shaped_store = a_mapping<typename store_type_::value_t>;

/** A container that reports whether it maps keys to values, and how reads are delivered. Every
 *  container in this library carries these, and the test suites assert on them. */
template <typename collection_type_>
concept a_tagged_collection = requires {
    typename collection_type_::value_type;
    typename collection_type_::key_type;
    typename collection_type_::is_associative;
    { collection_type_::is_associative::value } -> std::convertible_to<bool>;
};

/**
 *  @brief What an absorbed batch does with a key the destination already holds.
 *
 *  Implementation vocabulary rather than a tag: a caller picks between these by naming a verb, and
 *  the three verbs share one staging helper that this tells apart.
 */
enum class incumbent_policy_t : std::uint8_t {

    /** The element already stored stays, and the newcomer is dropped. */
    keeps_the_incumbent_k,

    /** The newcomer takes the key, overwriting what was stored under it. */
    takes_the_newcomer_k,

    /** Neither is stored: a key arriving over one already there refuses the whole batch. */
    refuses_the_newcomer_k,
};

/** Whether the collection writes a whole range, overwriting the keys already there. */
template <typename collection_type_>
concept a_collection_with_batch_upsert =
    requires(collection_type_ &collection, typename collection_type_::value_type *cursor) {
        { collection.upsert(cursor, cursor) } -> std::same_as<status_t>;
    };

/** Whether the collection writes a whole range, refusing it over a key already there. */
template <typename collection_type_>
concept a_collection_with_batch_insert =
    requires(collection_type_ &collection, typename collection_type_::value_type *cursor) {
        { collection.insert(cursor, cursor) } -> std::same_as<status_t>;
    };

/** Whether the collection writes a whole range, leaving the keys already there alone. */
template <typename collection_type_>
concept a_collection_with_batch_insert_if_missing =
    requires(collection_type_ &collection, typename collection_type_::value_type *cursor) {
        { collection.insert_if_missing(cursor, cursor) } -> std::same_as<status_t>;
    };

/**
 *  @brief Whether a container takes a whole batch or none of it, under every verb that writes one.
 *
 *  Checks only the shape the promise needs - three range modifiers, each reporting through a status
 *  so a refusal has somewhere to go. The rollback itself no concept can see; that is what a suite
 *  refusing the allocator at every point of a batch is for.
 */
template <typename collection_type_>
concept an_atomically_batching_collection =
    a_collection_with_batch_upsert<collection_type_> && a_collection_with_batch_insert<collection_type_> &&
    a_collection_with_batch_insert_if_missing<collection_type_>;

#pragma endregion Container Traits

#pragma region Store Tiers

/**
 *  @brief The tier every associative core must satisfy to back a transactional store. Point lookup,
 *      membership, size, and clearing - nothing here implies an ordering over keys, so an
 *      open-addressed table can meet it as readily as a search tree.
 *
 *  @note Node transfer - @c extract and @c merge - is deliberately absent.
 *
 *  Moving nodes between a transaction's staging store and the committed one is how the tree adapter
 *  stages, but it is an implementation strategy rather than a requirement: a chain-based store
 *  stages by pushing a version onto a key's chain and never moves a node at all.
 */
template <typename collection_type_>
concept a_key_addressable_collection =
    a_tagged_collection<collection_type_> && requires(collection_type_ &collection, collection_type_ const &constant,
                                                      typename collection_type_::key_type const &key) {
        { constant.size() } -> std::convertible_to<std::size_t>;
        { constant.empty() } -> std::convertible_to<bool>;
        { constant.contains(key) } -> std::same_as<expected<bool>>;
        collection.clear();
    };

/**
 *  @brief The additional tier an ordered core satisfies, and an unordered one never can.
 *
 *  Bounds and half-open range erasure are the load-bearing pair: the transactional store expresses
 *  "every version of this key older than mine" as a range, and the Python binding walks a cursor by
 *  repeatedly asking for the exclusive successor of the last key it yielded.
 *
 *  @note A core's bounds are iterator-shaped, taking the sought key alone. The callback-shaped
 *      <tt>lower_bound(key, found, missing)</tt> belongs to the transactional adapter above it, which
 *      can't hand out iterators because a version may be staged and invisible; don't conflate them.
 */
template <typename collection_type_>
concept an_ordered_collection = a_key_addressable_collection<collection_type_> &&
                                requires(collection_type_ &collection, typename collection_type_::key_type const &key) {
                                    collection.lower_bound(key);
                                    collection.upper_bound(key);
                                    collection.erase_range(key, key);
                                };

#pragma endregion Store Tiers

#pragma region Store Surfaces

/** Whether the store carries @c insert_or_assign, whose contract is to write over an occupied
 *  key. */
template <typename store_type_>
concept a_store_with_insert_or_assign = requires(store_type_ &store, typename store_type_::value_t &&element) {
    store.insert_or_assign(std::move(element));
};

/** Whether the store counts the versions it keeps, in total and for one key. */
template <typename store_type_>
concept a_store_with_versions_count =
    requires(store_type_ const &store, typename store_type_::identifier_t const &key) {
        store.versions_count();
        store.versions_count(key);
    };

/** Whether the store visits every member, in whatever order it holds them. */
template <typename store_type_>
concept a_store_with_for_each = requires(store_type_ const &store, no_op_t callback) { store.for_each(callback); };

/** Whether the store hands an element back by value rather than to a callback. */
template <typename store_type_>
concept a_store_with_find_copy =
    requires(store_type_ const &store, typename store_type_::identifier_t const &key) { store.find_copy(key); };

/** Whether the store erases every key at or after a bound. */
template <typename store_type_>
concept a_store_with_erase_from = requires(store_type_ &store, typename store_type_::identifier_t const &key,
                                           no_op_t callback) { store.erase_from(key, callback); };

/** Whether the store erases every key before a bound. */
template <typename store_type_>
concept a_store_with_erase_up_to = requires(store_type_ &store, typename store_type_::identifier_t const &key,
                                            no_op_t callback) { store.erase_up_to(key, callback); };

/** Whether the store answers the first member at or after a key. */
template <typename store_type_>
concept a_store_with_lower_bound = requires(store_type_ const &store, typename store_type_::identifier_t const &key,
                                            no_op_t callback) { store.lower_bound(key, callback, callback); };

/** Whether the store answers the first member strictly after a key. */
template <typename store_type_>
concept a_store_with_upper_bound = requires(store_type_ const &store, typename store_type_::identifier_t const &key,
                                            no_op_t callback) { store.upper_bound(key, callback, callback); };

/** Whether the store walks a half-open window of the keyspace. */
template <typename store_type_>
concept a_store_with_range = requires(store_type_ const &store, typename store_type_::identifier_t const &key,
                                      no_op_t callback) { store.range(key, key, callback); };

/** Whether the store walks a window greatest first. */
template <typename store_type_>
concept a_store_with_descending_range =
    requires(store_type_ const &store, typename store_type_::identifier_t const &key, no_op_t callback) {
        store.range(key, key, callback, descending);
    };

/** Whether the store erases a half-open window of the keyspace. */
template <typename store_type_>
concept a_store_with_erase_range = requires(store_type_ &store, typename store_type_::identifier_t const &key,
                                            no_op_t callback) { store.erase_range(key, key, callback); };

/** Whether the store answers the member at an ordinal. */
template <typename store_type_>
concept a_store_with_select =
    requires(store_type_ const &store, typename store_type_::identifier_t const &key, std::size_t ordinal,
             no_op_t callback) { store.select(ordinal, callback, callback); };

/** Whether the store answers how many members precede a key. */
template <typename store_type_>
concept a_store_with_rank = requires(store_type_ const &store, typename store_type_::identifier_t const &key,
                                     std::size_t ordinal, no_op_t callback) { store.rank(key, callback, callback); };

/** Whether the store names the snapshot no open reader sits below. */
template <typename store_type_>
concept a_store_with_low_water_mark = requires(store_type_ const &store) { store.low_water_mark(); };

/** Whether the store hands over every member equal to a key, not only the first. */
template <typename store_type_>
concept a_store_with_equal_range = requires(store_type_ const &store, typename store_type_::identifier_t const &key,
                                            no_op_t callback) { store.equal_range(key, callback); };

/** Whether the store names its smallest member without being given a bound to beat. */
template <typename store_type_>
concept a_store_with_smallest =
    requires(store_type_ const &store, no_op_t callback) { store.smallest(callback, callback); };

/** Whether the store removes its smallest member as one operation. */
template <typename store_type_>
concept a_store_with_pop_smallest =
    requires(store_type_ &store, no_op_t callback) { store.pop_smallest(callback, callback); };

/** Whether the store reclaims superseded versions on demand. */
template <typename store_type_>
concept a_store_with_vacuum = requires(store_type_ &store) { store.vacuum(); };

/** Whether the store reclaims a window of the keyspace rather than all of it. */
template <typename store_type_>
concept a_store_with_vacuum_window =
    requires(store_type_ &store, typename store_type_::identifier_t const &key) { store.vacuum(key, key); };

/** Whether the store carries @c update, whose contract is to refuse an absent key. */
template <typename store_type_>
concept a_store_with_update =
    requires(store_type_ &store, typename store_type_::value_t &&element) { store.update(std::move(element)); };

/** Whether the store carries @c insert, whose contract is to refuse an occupied key. */
template <typename store_type_>
concept a_store_with_insert =
    requires(store_type_ &store, typename store_type_::value_t &&element) { store.insert(std::move(element)); };

/** Whether the store answers both ends of a window, which is less than the whole ordered
 *  surface. */
template <typename store_type_>
concept a_store_with_both_bounds = a_store_with_lower_bound<store_type_> && a_store_with_upper_bound<store_type_>;

/** Whether the store can open a merged walk at all, from either end it knows how to name. */
template <typename store_type_>
concept a_store_with_a_merged_walk = a_store_with_smallest<store_type_> || a_store_with_select<store_type_>;

/** Whether the store carries @c insert_if_missing, which leaves a key already there alone. */
template <typename store_type_>
concept a_store_with_insert_if_missing = requires(store_type_ &store, typename store_type_::value_t &&element) {
    store.insert_if_missing(std::move(element));
};

/** Whether the three-argument @c insert also hands over the element already holding the key. */
template <typename store_type_>
concept a_store_with_insert_naming_occupant =
    requires(store_type_ &store, typename store_type_::value_t &&element, no_op_t callback) {
        store.insert(std::move(element), callback, callback);
    };

/** Whether the store rewrites the mapped side of a window in place. */
template <typename store_type_>
concept a_store_with_update_range = requires(store_type_ &store, typename store_type_::identifier_t const &key,
                                             no_op_t callback) { store.update_range(key, key, callback); };

/** Whether the store draws one member of a window at random. */
template <typename store_type_>
concept a_store_with_sample_one =
    requires(store_type_ const &store, typename store_type_::identifier_t const &lower,
             typename store_type_::identifier_t const &upper, no_entropy_t generator, no_op_t callback) {
        { store.sample_one(lower, upper, generator, callback) } noexcept -> std::same_as<status_t>;
    };

/** Whether the store fills a reservoir from a window. */
template <typename store_type_>
concept a_store_with_sample_reservoir =
    requires(store_type_ const &store, typename store_type_::identifier_t const &lower,
             typename store_type_::identifier_t const &upper, no_entropy_t generator, std::size_t &seen,
             std::size_t capacity, typename store_type_::value_t *reservoir) {
        {
            store.sample_reservoir(lower, upper, generator, seen, capacity, reservoir)
        } noexcept -> std::same_as<status_t>;
    };

/** Whether an open transaction stages a tombstone for every member it reads. */
template <typename store_type_>
concept a_store_with_transaction_clear =
    requires(typename store_type_::transaction_t &transaction) { transaction.clear(); };

/** Whether an open transaction counts the members matching a key. */
template <typename store_type_>
concept a_store_with_transaction_count =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &key) {
        transaction.count(key);
    };

/** Whether an open transaction visits what its snapshot and its own writes show. */
template <typename store_type_>
concept a_store_with_transaction_for_each = requires(typename store_type_::transaction_t const &transaction,
                                                     no_op_t callback) { transaction.for_each(callback); };

/** Whether an open transaction erases a half-open window of its own keys. */
template <typename store_type_>
concept a_store_with_transaction_erase_range =
    requires(typename store_type_::transaction_t &transaction, typename store_type_::identifier_t const &key,
             no_op_t callback) { transaction.erase_range(key, key, callback); };

/** Whether an open transaction erases every key at or after a bound. */
template <typename store_type_>
concept a_store_with_transaction_erase_from =
    requires(typename store_type_::transaction_t &transaction, typename store_type_::identifier_t const &key,
             no_op_t callback) { transaction.erase_from(key, callback); };

/** Whether an open transaction erases every key before a bound. */
template <typename store_type_>
concept a_store_with_transaction_erase_up_to =
    requires(typename store_type_::transaction_t &transaction, typename store_type_::identifier_t const &key,
             no_op_t callback) { transaction.erase_up_to(key, callback); };

/** Whether an open transaction answers the first member strictly after a key. */
template <typename store_type_>
concept a_store_with_transaction_upper_bound =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &key,
             no_op_t callback) { transaction.upper_bound(key, callback, callback); };

/** Whether an open transaction answers an inclusive bound, which a merged scan seeds from. */
template <typename store_type_>
concept a_store_with_transaction_lower_bound =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &key,
             no_op_t callback) { transaction.lower_bound(key, callback, callback); };

/** Whether an open transaction hands over every member equal to a key. */
template <typename store_type_>
concept a_store_with_transaction_equal_range =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &key,
             no_op_t callback) { transaction.equal_range(key, callback); };

/** Whether an open transaction carries @c update, whose contract is to refuse an absent key. */
template <typename store_type_>
concept a_store_with_transaction_update =
    requires(typename store_type_::transaction_t &transaction, typename store_type_::value_t &&element) {
        transaction.update(std::move(element));
    };

/** Whether an open transaction carries @c insert, whose contract is to refuse an occupied key. */
template <typename store_type_>
concept a_store_with_transaction_insert =
    requires(typename store_type_::transaction_t &transaction, typename store_type_::value_t &&element) {
        transaction.insert(std::move(element));
    };

/** Whether an open transaction says if anything is staged. */
template <typename store_type_>
concept a_store_with_transaction_has_changes =
    requires(typename store_type_::transaction_t const &transaction) { transaction.has_changes(); };

/** Whether an open transaction says how much is staged. */
template <typename store_type_>
concept a_store_with_transaction_changes_count =
    requires(typename store_type_::transaction_t const &transaction) { transaction.changes_count(); };

/** Whether a transaction's three-argument @c insert also hands over the element holding the key. */
template <typename store_type_>
concept a_store_with_transaction_insert_naming_occupant =
    requires(typename store_type_::transaction_t &transaction, typename store_type_::value_t &&element,
             no_op_t callback) { transaction.insert(std::move(element), callback, callback); };

/** Whether an open transaction rewrites the mapped side of a window in place. */
template <typename store_type_>
concept a_store_with_transaction_update_range =
    requires(typename store_type_::transaction_t &transaction, typename store_type_::identifier_t const &key,
             no_op_t callback) { transaction.update_range(key, key, callback); };

/** Whether a transaction carries @c insert_if_missing, whose contract is to leave an occupied
 *  key. */
template <typename store_type_>
concept a_store_with_transaction_insert_if_missing =
    requires(typename store_type_::transaction_t &transaction, typename store_type_::value_t &&element) {
        transaction.insert_if_missing(std::move(element));
    };

/** Whether the transaction hands an element back by value rather than to a callback. */
template <typename store_type_>
concept a_store_with_transaction_find_copy =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &key) {
        transaction.find_copy(key);
    };

/** Whether the transaction names the generation it writes under. */
template <typename store_type_>
concept a_store_with_transaction_generation =
    requires(typename store_type_::transaction_t const &transaction) { transaction.generation(); };

/** Whether an open transaction answers both ends of a window. */
template <typename store_type_>
concept a_store_with_transaction_both_bounds =
    a_store_with_transaction_lower_bound<store_type_> && a_store_with_transaction_upper_bound<store_type_>;

/** Whether an open transaction walks a half-open window of the keyspace. */
template <typename store_type_>
concept a_store_with_transaction_range =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &key,
             no_op_t callback) { transaction.range(key, key, callback); };

/** Whether an open transaction walks a window greatest first. */
template <typename store_type_>
concept a_store_with_transaction_descending_range =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &key,
             no_op_t callback) { transaction.range(key, key, callback, descending); };

/** Whether an open transaction answers the member at an ordinal. */
template <typename store_type_>
concept a_store_with_transaction_select =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &key,
             no_op_t callback) { transaction.select(std::size_t {0}, callback, callback); };

/** Whether an open transaction answers how many members precede a key. */
template <typename store_type_>
concept a_store_with_transaction_rank =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &key,
             no_op_t callback) { transaction.rank(key, callback, callback); };

/** Whether an open transaction names its smallest member without a bound to beat. */
template <typename store_type_>
concept a_store_with_transaction_smallest = requires(typename store_type_::transaction_t const &transaction,
                                                     no_op_t callback) { transaction.smallest(callback, callback); };

/** The ordered surface, spelled from its atoms so a second definition of "ordered" cannot drift
 *  from this one. */
template <typename store_type_>
concept a_store_with_ordered_surface = a_store_with_lower_bound<store_type_> && a_store_with_upper_bound<store_type_> &&
                                       a_store_with_range<store_type_> && a_store_with_erase_range<store_type_>;

/** The ordinal surface, which only a core summing subtree counts can answer. */
template <typename store_type_>
concept a_store_with_order_statistics = a_store_with_select<store_type_> && a_store_with_rank<store_type_>;

/** What an open transaction says about its own staging, whether and how much. */
template <typename store_type_>
concept a_store_with_transaction_change_report =
    a_store_with_transaction_has_changes<store_type_> && a_store_with_transaction_changes_count<store_type_>;

/** Whether an open transaction walks every key at or after a bound. */
template <typename store_type_>
concept a_store_with_transaction_range_from =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &key,
             no_op_t callback) { transaction.range_from(key, callback); };

/** Whether an open transaction walks every key before a bound. */
template <typename store_type_>
concept a_store_with_transaction_range_up_to =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &key,
             no_op_t callback) { transaction.range_up_to(key, callback); };

/** Whether an open transaction copies out the first member at or after a key. */
template <typename store_type_>
concept a_store_with_transaction_lower_bound_copy =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &key) {
        transaction.lower_bound_copy(key);
    };

/** Whether an open transaction copies out the first member after a key. */
template <typename store_type_>
concept a_store_with_transaction_upper_bound_copy =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &key) {
        transaction.upper_bound_copy(key);
    };

/** Whether an open transaction draws one member of a window at random. */
template <typename store_type_>
concept a_store_with_transaction_sample_one =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &lower,
             typename store_type_::identifier_t const &upper, no_entropy_t generator, no_op_t callback) {
        { transaction.sample_one(lower, upper, generator, callback) } noexcept -> std::same_as<status_t>;
    };

/** Whether an open transaction fills a reservoir from a window. */
template <typename store_type_>
concept a_store_with_transaction_sample_reservoir =
    requires(typename store_type_::transaction_t const &transaction, typename store_type_::identifier_t const &lower,
             typename store_type_::identifier_t const &upper, no_entropy_t generator, std::size_t &seen,
             std::size_t capacity, typename store_type_::value_t *reservoir) {
        {
            transaction.sample_reservoir(lower, upper, generator, seen, capacity, reservoir)
        } noexcept -> std::same_as<status_t>;
    };

/** Whether the store says how many keys its ordinal surface indexes. */
template <typename store_type_>
concept a_store_with_ranked_size = requires(store_type_ const &store) { store.ranked_size(); };

/** Whether an open transaction sizes its watch list ahead of the writes that fill it. */
template <typename store_type_>
concept a_store_with_transaction_reserve =
    requires(typename store_type_::transaction_t &transaction, std::size_t size) { transaction.reserve(size); };

#pragma endregion Store Surfaces

#pragma region Commit Order Membership

/** What a store keeping no stamps contributes to a shard set, which is nothing at all. */
struct no_order_t {

    /** The claim a reader of such a store never takes. */
    using snapshot_claim_t = no_order_t;
};

/** The order a store is a member of, or @c no_order_t when it keeps no stamps. */
template <typename store_type_, typename = void>
struct order_of {
    using type = no_order_t;
};
template <typename store_type_>
struct order_of<store_type_, std::void_t<typename store_type_::order_t>> {
    using type = typename store_type_::order_t;
};

/** The same store built into @p order_type_ instead, or the store itself where it names no such
 *  rebind. */
template <typename store_type_, typename order_type_, typename = void>
struct rebound_order_of {
    using type = store_type_;
};
template <typename store_type_, typename order_type_>
struct rebound_order_of<store_type_, order_type_,
                        std::void_t<typename store_type_::template rebind_order<order_type_>>> {
    using type = typename store_type_::template rebind_order<order_type_>;
};

/** Whether a store opens one part of a sharded transaction at a snapshot and a generation drawn
 *  elsewhere. */
template <typename store_type_>
concept a_store_opening_transactions_at = requires(store_type_ &store) { store.transaction_at(opened_at_t {}); };

/** Whether a store was built into an order a shard set can stamp every part alike from. */
template <typename store_type_>
concept a_store_in_a_shared_order = a_store_opening_transactions_at<store_type_> && requires(store_type_ &store) {
    store.order();
} && !std::is_same_v<typename order_of<store_type_>::type, no_order_t>;

#pragma endregion Commit Order Membership

#pragma region Storage Shape

/**
 *  @brief How a container family restates itself over version-decorated elements, and how one such
 *      entry is reached, replaced and taken back out.
 *
 *  An ordered core addresses an entry by a comparator and rebinds on one; an unordered core
 *  addresses it by a hasher paired with an equality and rebinds on both. Everything a transactional
 *  store does that is not itself ordered - staging, committing, reading one key - goes through
 *  this, so the store never names either shape.
 *
 *  @tparam collection_type_ The core container family being restated.
 *  @tparam value_type_ The undecorated element the store holds.
 */
template <typename collection_type_, typename value_type_, typename = void>
struct versioned_storage_for {

    using versioning_t = versioning_for<value_type_, typename collection_type_::comparator_t>;
    using addressing_source_t = typename collection_type_::comparator_t;
    using addressing_t = typename versioning_t::versioned_comparator_t;

    template <typename element_type_>
    using rebind = typename collection_type_::template rebind<element_type_, addressing_t>;

    /** The same storage keyed by identifier @b and generation, holding one entry per version.
     *  Unchanged here, since the ordered comparator already breaks a tie on the generation. */
    template <typename element_type_>
    using rebind_dated = rebind<element_type_>;

    /** Builds an empty storage over @c element_type_, seeded from a bare comparator. */
    template <typename element_type_, typename allocator_type_>
    static rebind<element_type_> build(addressing_source_t const &source, allocator_type_ const &allocator) noexcept {
        using storage_t = rebind<element_type_>;
        return storage_t(addressing_t(source), typename storage_t::allocator_type(allocator));
    }

    /** Builds an empty storage over @c element_type_, leaving the addressing defaulted. */
    template <typename element_type_, typename allocator_type_>
    static rebind<element_type_> build(allocator_type_ const &allocator) noexcept {
        using storage_t = rebind<element_type_>;
        return storage_t(typename storage_t::allocator_type(allocator));
    }

    /** Builds an empty storage over @c element_type_ addressed exactly as @p existing is. */
    template <typename element_type_, typename storage_type_>
    static rebind<element_type_> sibling(storage_type_ const &existing) noexcept {
        using storage_t = rebind<element_type_>;
        return storage_t(existing.key_comp(), typename storage_t::allocator_type(existing.allocator()));
    }

    /** The allocator a storage of this family was built with. */
    template <typename storage_type_>
    static decltype(auto) allocator_of(storage_type_ const &storage) noexcept {
        return storage.allocator();
    }

    /** A node-based core has nothing to prepay; the placeholder pass reserves it. */
    template <typename storage_type_>
    static status_t prepare(storage_type_ &, std::size_t) noexcept {
        return success_k;
    }

    /** Files @p element under its own key, overwriting whatever shared it. */
    template <typename storage_type_, typename element_type_>
    static status_t upsert(storage_type_ &storage, element_type_ &&element) noexcept {
        auto result = storage.upsert(std::move(element));
        return result.failed() ? out_of_memory_heap_k : success_k;
    }

    /**
     *  @brief Takes the entry filed under @p identifier out whole, handing its payload to
     *      @p destination.
     *  @return Whether an entry was there to take.
     *  @note The entry leaves the index before anything is moved out of it, since its key lives
     *      inside the payload and a moved-from key neither compares nor hashes.
     */
    template <typename storage_type_, typename identifier_type_, typename payload_type_>
    static bool extract_payload(storage_type_ &storage, identifier_type_ const &identifier,
                                payload_type_ &destination) noexcept {
        auto extracted = storage.extract(identifier);
        if (!extracted.node_ptr_) return false;
        destination = std::move(extracted.node_ptr_->payload.head);
        return true;
    }
};

/** The unordered shape, selected by the core naming a @c hasher the way every table does. */
template <typename collection_type_, typename value_type_>
struct versioned_storage_for<collection_type_, value_type_, std::void_t<typename collection_type_::hasher>> {

    using versioning_t = versioning_for<value_type_, typename collection_type_::key_equal>;
    using addressing_source_t = typename collection_type_::key_equal;
    using addressing_t = per_key_hasher<typename collection_type_::hasher>;
    using equality_t = per_key_equals<typename collection_type_::key_equal>;

    template <typename element_type_>
    using rebind = typename collection_type_::template rebind<element_type_, addressing_t, equality_t>;

    /** The equality that keeps one slot per version, rather than one per key. */
    using dated_equality_t = per_version_equals<typename collection_type_::key_equal>;

    /** The same storage keyed by identifier @b and generation, holding one entry per version. The
     *  hasher is untouched, so every version of a key shares one probe run. */
    template <typename element_type_>
    using rebind_dated = typename collection_type_::template rebind<element_type_, addressing_t, dated_equality_t>;

    /** Builds an empty storage over @c element_type_, seeded from a bare equality. */
    template <typename element_type_, typename allocator_type_>
    static rebind<element_type_> build(addressing_source_t const &source, allocator_type_ const &allocator) noexcept {
        using storage_t = rebind<element_type_>;
        return storage_t(addressing_t {}, equality_t(source), typename storage_t::allocator_type(allocator));
    }

    /** Builds an empty storage over @c element_type_, leaving the addressing defaulted. */
    template <typename element_type_, typename allocator_type_>
    static rebind<element_type_> build(allocator_type_ const &allocator) noexcept {
        using storage_t = rebind<element_type_>;
        return storage_t(addressing_t {}, equality_t {}, typename storage_t::allocator_type(allocator));
    }

    /** Builds an empty storage over @c element_type_ addressed exactly as @p existing is. */
    template <typename element_type_, typename storage_type_>
    static rebind<element_type_> sibling(storage_type_ const &existing) noexcept {
        using storage_t = rebind<element_type_>;
        return storage_t(existing.hash_function(), existing.key_eq(),
                         typename storage_t::allocator_type(existing.get_allocator()));
    }

    /** The allocator a storage of this family was built with. */
    template <typename storage_type_>
    static decltype(auto) allocator_of(storage_type_ const &storage) noexcept {
        return storage.get_allocator();
    }

    /** A slab grows once, so every later upsert lands in a slot already paid for. */
    template <typename storage_type_>
    static status_t prepare(storage_type_ &storage, std::size_t count) noexcept {
        using slot_count_t = typename storage_type_::size_type;
        using reserve_result_t = typename storage_type_::reserve_result_t;
        auto const grown = storage.reserve_more(static_cast<slot_count_t>(count));
        return grown == reserve_result_t::failed_k ? out_of_memory_heap_k : success_k;
    }

    /** Files @p element under its own key, overwriting whatever shared it. */
    template <typename storage_type_, typename element_type_>
    static status_t upsert(storage_type_ &storage, element_type_ &&element) noexcept {
        return storage.upsert(std::move(element));
    }

    /**
     *  @brief Takes the entry filed under @p identifier out whole, handing its payload to
     *      @p destination.
     *  @return Whether an entry was there to take.
     *  @note The slot is located first and erased through that position, so the erasure never
     *      probes for a key the harvest has already emptied.
     */
    template <typename storage_type_, typename identifier_type_, typename payload_type_>
    static bool extract_payload(storage_type_ &storage, identifier_type_ const &identifier,
                                payload_type_ &destination) noexcept {
        auto found = storage.find(identifier);
        if (found == storage.end()) return false;
        using value_t = std::remove_const_t<std::remove_reference_t<decltype(*found)>>;
        destination = std::move(const_cast<value_t &>(*found).head);
        storage.erase(found);
        return true;
    }
};

/**
 *  @brief The owned element a core stores, as distinct from the view it hands out.
 *
 *  A node-based container returns a reference to the element it holds, so the two coincide; an
 *  open-addressed table keeps keys and values in separate regions and can only view an entry as a
 *  pair of references, which nothing above it can own, copy, or version.
 */
template <typename collection_type_, typename = void>
struct owned_value_of {
    using type = typename collection_type_::value_type;
};

template <typename collection_type_>
struct owned_value_of<collection_type_, std::void_t<typename collection_type_::owned_value_type>> {
    using type = typename collection_type_::owned_value_type;
};

/** The node type a linked storage hands out, or @c void where the storage has no nodes. An ordered
 *  surface walks nodes directly; an open-addressed table has none to walk, and naming one
 *  unconditionally would break the adapter at its own definition rather than at the call. */
template <typename collection_type_, typename = void>
struct storage_node_of {
    using type = void;
};

template <typename collection_type_>
struct storage_node_of<collection_type_, std::void_t<typename collection_type_::node_t>> {
    using type = typename collection_type_::node_t;
};

#pragma endregion Storage Shape

#pragma region Transaction Group

/**
 *  @brief A store whose transactions validate what they watched and stage before they commit.
 *
 *  The isolation floor is @c read_committed_k, which is also the weakest level named: a validated
 *  optimistic transaction stages behind a flag no reader honours, so a store satisfying the rest
 *  cannot expose an uncommitted write, and a store that could is describing something else.
 *
 *  @c reserve is deliberately absent: it is a capacity hint over the watch list, not part of the
 *  contract, and a sharded store has no single list to size.
 *
 *  A transaction must move, must move-assign, and must not copy. The middle requirement is what
 *  catches a defaulted move assignment the compiler quietly deleted - a reference or const member
 *  is enough to do it - which leaves a transaction that can be built into a container but never
 *  rearranged inside one. Movable-and-not-move-assignable is almost never intended, and it fails at
 *  the call site rather than at the declaration, so it is asserted here instead.
 */
template <typename store_type_>
concept an_optimistically_concurrent_store =
    requires(store_type_ &store, typename store_type_::transaction_t &transaction) {
        typename store_type_::transaction_t;
        requires store_type_::is_transactional::value;
        requires std::is_nothrow_move_constructible_v<typename store_type_::transaction_t>;
        requires std::is_move_assignable_v<typename store_type_::transaction_t>;
        requires !std::is_copy_constructible_v<typename store_type_::transaction_t>;
        requires at_least(store_type_::isolation_k, isolation_t::read_committed_k);
        { store.transaction() } noexcept -> std::same_as<expected<typename store_type_::transaction_t>>;
        { transaction.watch(std::declval<typename store_type_::identifier_t>()) } noexcept -> std::same_as<status_t>;
        { transaction.stage() } noexcept -> std::same_as<status_t>;
        { transaction.commit() } noexcept -> std::same_as<status_t>;
        { transaction.rollback() } noexcept -> std::same_as<status_t>;
        { transaction.reset() } noexcept -> std::same_as<status_t>;
    };

/** A phase a transaction group drives through every participant, one at a time. */
enum class group_phase_t : std::uint8_t {
    validate_k,
    release_validation_k,
    stage_k,
    publish_k,
    commit_k,
    prune_k,
    rollback_k,
    reset_k,
};

/** Runs @p phase_ on whichever participant a group's visit lands on; a phase that cannot refuse
 *  answers @c success_k. */
template <group_phase_t phase_>
struct group_step {
    template <typename transaction_type_>
    status_t operator()(transaction_type_ &transaction) const noexcept {
        if constexpr (phase_ == group_phase_t::validate_k) return transaction.validate_for_commit();
        else if constexpr (phase_ == group_phase_t::release_validation_k) transaction.release_validation();
        else if constexpr (phase_ == group_phase_t::stage_k) return transaction.stage();
        else if constexpr (phase_ == group_phase_t::publish_k) transaction.publish_under();
        else if constexpr (phase_ == group_phase_t::commit_k) return transaction.commit();
        else if constexpr (phase_ == group_phase_t::prune_k) transaction.prune_committed();
        else if constexpr (phase_ == group_phase_t::rollback_k) return transaction.rollback();
        else return transaction.reset();
        return success_k;
    }
};

/** Whether an open transaction stages and commits in one call, under one hold of what it
 *  reaches. */
template <typename transaction_type_>
concept a_transaction_with_stage_and_commit = requires(transaction_type_ &transaction) {
    { transaction.stage_and_commit() } noexcept -> std::same_as<status_t>;
};

/**
 *  @brief Stages @p stage_changes into @p transaction and commits it, at most @p attempts times.
 *  @param[in,out] transaction The transaction to stage into and commit, reset on a failed try.
 *  @param[in] attempts Most commits to try.
 *  @param[in] stage_changes Invoked as <tt>stage_changes(transaction)</tt> on every attempt; must be
 *      @c noexcept.
 *
 *  Every failed attempt is reset before the next is made or the failure is returned, so nothing it
 *  staged stays behind and a retry recomputes from the newest snapshot. What a conflict means and
 *  when one is raised is the store's isolation level, which this neither weakens nor strengthens.
 *
 *  @warning A transaction opened at an older snapshot, such as one adopting a reader's, reads at
 *      the newest one from its second attempt on.
 *
 *  @par Statuses:
 *  - @c operation_would_block_k Every attempt met a conflict, or @p attempts is zero.
 *  - Any status but a conflict that @p stage_changes or @p transaction returns
 *    passes through unchanged.
 */
template <typename transaction_type_, typename stage_changes_type_>
status_t commit_with_retries(transaction_type_ &transaction, std::size_t attempts,
                             stage_changes_type_ &&stage_changes) noexcept {
    for (std::size_t attempt = 0; attempt != attempts; ++attempt) {
        status_t status = stage_changes(transaction);
        if constexpr (a_transaction_with_stage_and_commit<transaction_type_>) {
            if (succeeded(status)) status = transaction.stage_and_commit();
        }
        else {
            if (succeeded(status)) status = transaction.stage();
            if (succeeded(status)) status = transaction.commit();
        }
        if (succeeded(status)) return status;

        status_t const discarded = transaction.reset();
        if (!conflicted(status)) return status;
        if (failed(discarded)) return discarded;
    }
    return status_t::operation_would_block_k;
}

/**
 *  @brief Whether an open transaction can be asked to commit in two steps rather than one.
 *
 *  A commit spanning several stores has to learn that every one of them may proceed before any of
 *  them writes. A transaction offering only @c commit decides and writes in the same call, so a
 *  caller cannot ask first, and a refusal from a later participant arrives over writes an earlier
 *  one has already published.
 *
 *  @c publish_under is the no-stamp spelling: an engine keeping an order draws its own stamp inside
 *  it, and one keeping none orders its own versions. Neither can refuse.
 *
 *  A validation that answers success may keep a lock for the publication that follows, and
 *  @c release_validation gives it back where no publication will, because another participant
 *  refused. A validation that refuses keeps nothing.
 */
template <typename transaction_type_>
concept a_transaction_with_split_commit = requires(transaction_type_ &transaction) {
    { transaction.validate_for_commit() } noexcept -> std::same_as<status_t>;
    transaction.publish_under();
    transaction.release_validation();
};

/**
 *  @brief Whether an open transaction can be driven as one part of a commit under a stamp somebody
 *      else drew, which asks every part whether it may proceed before any of them publishes.
 *
 *  One gate over several methods, unlike the surfaces above: half a commit protocol is not a
 *  weaker protocol, it is an unusable one, so there is nothing to keep by asking separately.
 */
template <typename transaction_type_>
concept a_transaction_with_sharded_commit = requires(transaction_type_ &transaction, generation_t stamp) {
    { transaction.validate_for_commit() } noexcept -> std::same_as<status_t>;
    transaction.publish_under(static_cast<commit_stamp_t>(stamp));
    transaction.release_validation();
    transaction.adopt_snapshot(stamp);
    transaction.reopen_at(opened_at_t {});
    transaction.prune_committed();
    transaction.reset_at(stamp);
};

/**
 *  @brief A two-phase commit over several stores at once.
 *
 *  Stores built into one order are committed under one stamp, drawn before any of them is written
 *  and published once the last one is, so a reader at any snapshot sees the whole group or none of
 *  it. Stores in orders of their own, or in none, publish a stamp each.
 *
 *  @tparam store_types_ The stores taking part, each staging and committing on its own.
 */
template <an_optimistically_concurrent_store... store_types_>
class transaction_group {
  public:
    static constexpr std::size_t participants_k = sizeof...(store_types_);
    using transactions_t = std::tuple<typename store_types_::transaction_t...>;

    /** The order the first participant was built into, or @c no_order_t where it keeps no
     *  stamps. */
    using order_t = typename order_of<std::tuple_element_t<0, std::tuple<store_types_...>>>::type;

    /** Whether every participant was built into one order, so the group can stamp all of them
     *  once. */
    static constexpr bool shares_one_order_k =
        participants_k > 1 && !std::is_same_v<order_t, no_order_t> &&
        (std::is_same_v<typename order_of<store_types_>::type, order_t> && ...) &&
        (a_store_in_a_shared_order<store_types_> && ...) &&
        (a_transaction_with_sharded_commit<typename store_types_::transaction_t> && ...);

    /** The claim every participant reads under where they share an order, and nothing where they do
     *  not. */
    using claim_t = typename order_t::snapshot_claim_t;

  private:
    using opened_t = std::tuple<expected<typename store_types_::transaction_t>...>;

    transactions_t transactions_;

    /** The one claim every participant reads under, held only where they share an order. */
    SMASHTABLE_NO_UNIQUE_ADDRESS_ claim_t claim_ {};

    /** The stamp the last one-stamp commit published under, and zero where each participant stamps
     *  its own. */
    generation_t committed_stamp_ {0};

    /** Positions into @c transactions_, ordered by the address of the store each belongs to. */
    std::array<std::size_t, participants_k> order_ {};
    staging_t staging_ {staging_t::pending_k};

    static_assert((std::is_nothrow_move_constructible_v<typename store_types_::transaction_t> && ...),
                  "a group moves its participants into place, so each must move without throwing");

    explicit transaction_group(transactions_t &&opened, std::array<void const *, participants_k> const &stores) noexcept
        : transactions_(std::move(opened)) {
        for (std::size_t position = 0; position != participants_k; ++position) order_[position] = position;
        // Insertion sort: the participant count is a handful, and this keeps the header free of
        // `<algorithm>` for a sort that will never see more than a few elements. Builtin `>` over
        // pointers into unrelated objects is unspecified, so the total order is asked for by name.
        auto const after = [](void const *first, void const *second) noexcept {
            return std::compare_three_way {}(first, second) > 0;
        };
        for (std::size_t position = 1; position != participants_k; ++position) {
            std::size_t const carried = order_[position];
            std::size_t scan = position;
            while (scan != 0 && after(stores[order_[scan - 1]], stores[carried])) {
                order_[scan] = order_[scan - 1];
                --scan;
            }
            order_[scan] = carried;
        }
    }

    /** Applies @p visitor to the participant sitting at @p position of @c transactions_. A fold
     *  over the pack rather than a jump table, since the count is known and tiny. */
    template <typename visitor_type_, std::size_t... indices_>
    status_t visit_at_(std::size_t position, visitor_type_ &&visitor, std::index_sequence<indices_...>) noexcept {
        status_t result = success_k;
        ((indices_ == position ? (void)(result = visitor(std::get<indices_>(transactions_))) : (void)0), ...);
        return result;
    }

    template <typename visitor_type_>
    status_t visit_at_(std::size_t position, visitor_type_ &&visitor) noexcept {
        return visit_at_(position, std::forward<visitor_type_>(visitor), std::make_index_sequence<participants_k> {});
    }

    /**
     *  @brief Asks every participant whether it may publish, before any of them writes.
     *
     *  A wrapper that answered success keeps its lock for the publication, so where a later
     *  participant refuses, every one asked before it gives its hold back, descending, and the
     *  refusal leaves no lock behind. The group stays staged, and @c rollback takes its locks anew.
     */
    status_t validate_participants_() noexcept {
        for (std::size_t position = 0; position != participants_k; ++position)
            if (status_t const refused = visit_at_(order_[position], group_step<group_phase_t::validate_k> {});
                failed(refused)) {
                while (position != 0) {
                    [[maybe_unused]] status_t const released =
                        visit_at_(order_[--position], group_step<group_phase_t::release_validation_k> {});
                }
                return refused;
            }
        return success_k;
    }

    /** Opens one transaction per store, each drawing its own snapshot where it keeps one. */
    static opened_t open_participants_(claim_t &, store_types_ &...stores) noexcept
        requires(!shares_one_order_k)
    {
        return opened_t {stores.transaction()...};
    }

    /** Opens every store at one snapshot and one generation drawn from the order they share, pinned
     *  by @p claim. */
    static opened_t open_participants_(claim_t &claim, store_types_ &...stores) noexcept
        requires shares_one_order_k
    {
        order_t &order = first_of(stores...).order();
        generation_t const snapshot = order.take_snapshot(claim);
        generation_t const generation = order.next_generation();
        return opened_t {stores.transaction_at(opened_at_t {snapshot, generation})...};
    }

  public:
    transaction_group() noexcept = default;
    transaction_group(transaction_group &&) noexcept = default;
    transaction_group &operator=(transaction_group &&) noexcept = default;
    transaction_group(transaction_group const &) = delete;
    transaction_group &operator=(transaction_group const &) = delete;

    /**
     *  @brief Opens one transaction per store, or none at all.
     *
     *  @return The group.
     *
     *  A store named twice would take two participants over one snapshot, neither seeing the
     *  other's writes, so the later commit overwrites the earlier one and no conflict is reported.
     *
     *  @par Statuses:
     *  - @c invalid_argument_k One store is named twice, or stores meant to share one order are
     *    built into different orders.
     *  - Any status a store in @p stores refuses its transaction with passes through unchanged, the
     *    first in argument order winning, and every transaction opened goes to its destructor.
     */
    static expected<transaction_group> make(store_types_ &...stores) noexcept {
        std::array<void const *, participants_k> const addresses {static_cast<void const *>(&stores)...};
        // Quadratic over a handful of participants known at compile time, which beats a set here.
        for (std::size_t position = 1; position != participants_k; ++position)
            for (std::size_t earlier = 0; earlier != position; ++earlier)
                if (addresses[position] == addresses[earlier]) return status_t::invalid_argument_k;

        if constexpr (shares_one_order_k) {
            // Two orders would mean two stamps, which is the tear a shared order exists to remove.
            order_t const &order = first_of(stores...).order();
            if (((&stores.order() != &order) || ...)) return status_t::invalid_argument_k;
        }
        claim_t claim {};
        opened_t opened = open_participants_(claim, stores...);
        status_t const refused = std::apply(
            [](auto const &...maybe) noexcept {
                status_t first = success_k;
                ((first = first_failure(first, maybe.status())), ...);
                return first;
            },
            opened);
        if (failed(refused)) return refused;

        auto moved = std::apply([](auto &...maybe) noexcept { return transactions_t {std::move(*maybe)...}; }, opened);
        transaction_group group {std::move(moved), addresses};
        group.claim_ = std::move(claim);
        return group;
    }

    /** This group's participant in @p store_index_, counted in the caller's argument order. */
    template <std::size_t store_index_>
    auto &participant() noexcept {
        return std::get<store_index_>(transactions_);
    }

    /** Every participant at once, in the order the caller named their stores, for binding with
     *  <tt>auto [a, b] =</tt>. */
    [[nodiscard]] auto participants() noexcept {
        return std::apply([](auto &...opened) noexcept { return std::tie(opened...); }, transactions_);
    }

    /**
     *  @brief Runs @p body over the participants, then stages and commits the group.
     *  @param[in] body Invoked as @c body(participants...), answering a @c status_t. Must be
     *      @c noexcept.
     *
     *  The three calls a group always makes in the same order, so a caller cannot forget the stage
     *  or leave a refused group staged: anything short of success resets every participant before
     *  returning; its sibling @c commit_with_retries takes a conflict as a reason to try again.
     *
     *  @par Statuses:
     *  - @c operation_not_permitted_k The group was already staged.
     *  - Any status @p body returns, or a participant refuses the stage or the commit with,
     *    passes through unchanged.
     */
    template <typename body_type_>
    status_t commit_with(body_type_ &&body) noexcept {
        status_t status =
            std::apply([&](auto &...opened) noexcept { return status_t {body(opened...)}; }, transactions_);
        if (succeeded(status)) status = stage();
        if (succeeded(status)) status = commit();
        if (succeeded(status)) return status;
        [[maybe_unused]] status_t const discarded = reset();
        return status;
    }

    /** Whether the group's writes are sitting in their stores, invisible. */
    staging_t staging() const noexcept { return staging_; }

    /** The stamp the last commit published every participant under, or zero where each stamped its
     *  own. */
    [[nodiscard]] generation_t commit_stamp() const noexcept { return committed_stamp_; }

    /**
     *  @brief Validates every watch and reserves every write, undoing all of it if one refuses.
     *
     *  A partial stage is never observable. The undo rolls the staged prefix back rather than
     *  resetting it, so the caller's pending writes survive and the group can be retried.
     *
     *  @par Statuses:
     *  - @c operation_not_permitted_k The group is already staged.
     *  - Any status a participant refuses its stage with passes through unchanged.
     *  - Any status a rollback of the staged prefix reports replaces the refusal, and the whole
     *    group is reset, since that rollback lost a write.
     */
    status_t stage() noexcept {
        if (staging_ == staging_t::staged_k) return operation_not_permitted_k;

        std::size_t staged_count = 0;
        status_t result = success_k;
        for (std::size_t position = 0; position != participants_k; ++position) {
            result = visit_at_(order_[position], group_step<group_phase_t::stage_k> {});
            if (failed(result)) break;
            ++staged_count;
        }

        if (failed(result)) {
            status_t unwound = success_k;
            while (staged_count != 0) {
                --staged_count;
                unwound =
                    first_failure(unwound, visit_at_(order_[staged_count], group_step<group_phase_t::rollback_k> {}));
            }
            if (failed(unwound)) {
                [[maybe_unused]] status_t const discarded = reset();
                return unwound;
            }
            return result;
        }

        staging_ = staging_t::staged_k;
        return success_k;
    }

    /**
     *  @brief Whether this group asks every participant before letting any of them write.
     *
     *  Needs all of them to offer the split, since one participant deciding and writing in the same
     *  call puts a refusal from a later one over writes an earlier one already published. A lone
     *  participant is excluded because it has nothing to tear against, and asking it separately
     *  would only widen the window a wrapper's own lock closes when it commits in one call.
     */
    static constexpr bool asks_before_writing_k =
        participants_k > 1 && (a_transaction_with_split_commit<typename store_types_::transaction_t> && ...);

    /**
     *  @brief Publishes the participants, drawing each one's commit stamp.
     *
     *  Where @c asks_before_writing_k, every participant is asked before any writes, so a refusal
     *  publishes nothing and the group stays staged, which is the one state @c rollback accepts. A
     *  participant may still be committed over between the two passes - what the split buys is that
     *  the second pass cannot refuse, not that nothing can change beneath it.
     *
     *  Where it does not hold, each participant is committed in turn. A refusal by the first has
     *  published nothing and leaves the group staged too. A refusal by any later one drops the
     *  group to pending, which refuses both @c commit and @c rollback - the position decides that,
     *  not whether anything was published, since a torn commit cannot be told apart from an untorn
     *  one without asking every participant what it did. Only @c reset then clears the rest.
     *
     *  Where @c shares_one_order_k, the participants are asked first as well, and then written
     *  under one stamp drawn from the order they share, which the watermark covers only once the
     *  last of them has published.
     *
     *  @par Statuses:
     *  - @c operation_not_permitted_k The group is not staged.
     *  - Any status a participant refuses its validation or its commit
     *    with passes through unchanged.
     */
    status_t commit() noexcept {
        if (staging_ != staging_t::staged_k) return operation_not_permitted_k;
        if constexpr (shares_one_order_k) {
            order_t &order = claim_.order();
            if (status_t const refused = validate_participants_(); failed(refused)) return refused;

            typename order_t::commit_in_flight_t in_flight;
            order.begin_commit(in_flight);
            for (std::size_t position = 0; position != participants_k; ++position) {
                [[maybe_unused]] status_t const published =
                    visit_at_(order_[position], [&](auto &transaction) noexcept {
                        transaction.publish_under(in_flight.stamp());
                        return success_k;
                    });
            }
            order.end_commit(in_flight);

            // The participants reopen at once, and one reading below its own stamp would miss what
            // it wrote, so a snapshot behind the stamp is waited out. Every store is still held,
            // which blocks nobody: each older commit lands without a lock this group holds.
            opened_at_t reopened {.snapshot = order.take_snapshot(claim_), .generation = order.next_generation()};
            if (reopened.snapshot < static_cast<generation_t>(in_flight.stamp())) {
                order.await_published(in_flight.stamp());
                reopened.snapshot = order.take_snapshot(claim_);
            }
            for (std::size_t position = 0; position != participants_k; ++position) {
                [[maybe_unused]] status_t const settled =
                    visit_at_(order_[position], [reopened](auto &transaction) noexcept {
                        transaction.reopen_at(reopened);
                        transaction.prune_committed();
                        return success_k;
                    });
            }
            committed_stamp_ = static_cast<generation_t>(in_flight.stamp());
        }
        else if constexpr (asks_before_writing_k) {
            if (status_t const refused = validate_participants_(); failed(refused)) return refused;

            for (std::size_t position = 0; position != participants_k; ++position) {
                [[maybe_unused]] status_t const published =
                    visit_at_(order_[position], group_step<group_phase_t::publish_k> {});
            }
        }
        else {
            for (std::size_t position = 0; position != participants_k; ++position)
                if (status_t const refused = visit_at_(order_[position], group_step<group_phase_t::commit_k> {});
                    failed(refused)) {
                    // Whatever the earlier participants published is out, so the group stops calling
                    // itself staged and leaves `reset` to discard the rest.
                    if (position != 0) staging_ = staging_t::pending_k;
                    return refused;
                }
        }
        staging_ = staging_t::pending_k;
        return success_k;
    }

    /**
     *  @brief Pulls every staged write back into its transaction, leaving the group retryable.
     *
     *  Only a rollback that reached every participant clears the staged flag. Clearing it after a
     *  refusal would advertise a group whose later participants are still staged, and the next
     *  @c stage would stage a second time over the first.
     *
     *  @par Statuses:
     *  - @c operation_not_permitted_k The group is not staged.
     *  - Any status a participant refuses its rollback with passes through unchanged, and the
     *    rollback stops there.
     */
    status_t rollback() noexcept {
        if (staging_ != staging_t::staged_k) return operation_not_permitted_k;
        // Ascending store address, as every forward pass takes - only an unwind descends - so a
        // participant holding a lock across the phases cannot deadlock against another group.
        for (std::size_t position = 0; position != participants_k; ++position)
            if (status_t const refused = visit_at_(order_[position], group_step<group_phase_t::rollback_k> {});
                failed(refused))
                return refused;
        staging_ = staging_t::pending_k;
        return success_k;
    }

    /** Discards every participant's staged and pending changes, at one fresh snapshot where they
     *  share an order. */
    status_t reset() noexcept {
        // Drawn once, since a commit landing between two draws would split the group.
        [[maybe_unused]] generation_t snapshot = 0;
        if constexpr (shares_one_order_k) snapshot = claim_.order().take_snapshot(claim_);
        status_t result = success_k;
        for (std::size_t position = 0; position != participants_k; ++position) {
            status_t one = success_k;
            if constexpr (shares_one_order_k)
                one = visit_at_(order_[position],
                                [snapshot](auto &transaction) noexcept { return transaction.reset_at(snapshot); });
            else one = visit_at_(order_[position], group_step<group_phase_t::reset_k> {});
            result = first_failure(result, one);
        }
        staging_ = staging_t::pending_k;
        return result;
    }
};

/** Deduces the store types, so a caller names the stores and not their spellings. */
template <an_optimistically_concurrent_store... store_types_>
expected<transaction_group<store_types_...>> make_transaction_group(store_types_ &...stores) noexcept {
    return transaction_group<store_types_...>::make(stores...);
}

/**
 *  @brief A two-phase commit over however many stores join at run time, published under one stamp.
 *
 *  Where @c transaction_group fixes its participants in its type, this one names only the kinds of
 *  store that may take part, and opens a transaction on each store the first time it joins. Every
 *  participant reads at the one snapshot and generation the group drew from the order they share,
 *  so a reader at any snapshot sees the whole commit or none of it. Each transaction lives in a
 *  node of its own, so one handed out stays put however many stores join after it.
 *
 *  A successful commit, a @c reset and a @c clear close every participant before the claim moves to
 *  a newer snapshot or goes back. A closed participant is spare capacity: it names no store, holds
 *  no claim, and its destructor touches no store, so the next join of its kind allocates nothing. A
 *  store may therefore be freed once the low-water mark passes the stamp it was retired at, because
 *  no group keeps a participant bound to a store past its claim.
 *
 *  @tparam store_types_ The kinds of store that may join, all built into one order type, with any
 *      number of stores of each.
 */
template <an_optimistically_concurrent_store... store_types_>
class dynamic_transaction_group {
  public:
    /** How many kinds of store may join, which bounds nothing about how many stores do. */
    static constexpr std::size_t kinds_k = sizeof...(store_types_);
    /** The order every joining store must be built into, whose stamp the group commits under. */
    using order_t = typename order_of<std::tuple_element_t<0, std::tuple<store_types_...>>>::type;

    /** The claim every participant reads under. */
    using claim_t = typename order_t::snapshot_claim_t;

    static_assert((std::is_same_v<typename order_of<store_types_>::type, order_t> && ...),
                  "one stamp spans the group only where every kind is built into one order type");
    static_assert((a_store_in_a_shared_order<store_types_> && ...),
                  "a store joins at the snapshot and generation the group drew");
    static_assert((a_transaction_with_sharded_commit<typename store_types_::transaction_t> && ...),
                  "a participant publishes under a stamp the group drew");

  private:
    /** The transaction each kind opens, so the visitor can name one by the kind's position. */
    using transactions_t = std::tuple<typename store_types_::transaction_t...>;

    /** One joined store, the node its transaction lives in, and which of the kinds it is. */
    struct joined_t {
        void const *store;
        void *transaction;
        std::size_t kind;
    };

    using joined_allocator_t = default_allocator<joined_t>;

    /** Every participant, ascending by store address, which is the order every pass walks, then
     *  the spare ones in no order, each closed and filed under a null store. */
    joined_t *joined_ {nullptr};
    std::size_t joined_count_ {0};
    std::size_t spare_count_ {0};
    std::size_t joined_capacity_ {0};

    /** The order every joining store is built into, kept here because a cleared group holds no
     *  claim to ask for it. */
    order_t *order_ {nullptr};

    /** The one claim every participant reads under, which none of them stays bound past. */
    claim_t claim_ {};

    /** The generation the current participants opened at, drawn afresh once they are closed. */
    generation_t generation_ {0};

    /** What the last successful commit published under, or zero where it had nothing to publish. */
    generation_t committed_stamp_ {0};
    staging_t staging_ {staging_t::pending_k};

    /** Where @p store_type_ sits among the kinds, or @c kinds_k where it is none of them. */
    template <typename store_type_>
    static constexpr std::size_t kind_of_() noexcept {
        constexpr bool matches[] {std::is_same_v<store_type_, store_types_>...};
        for (std::size_t kind = 0; kind != kinds_k; ++kind)
            if (matches[kind]) return kind;
        return kinds_k;
    }

    /** Applies @p visitor to the transaction @p joined files, as the kind it was filed under. Asks
     *  one kind at a time rather than through a jump table, since the count is known and tiny. */
    template <std::size_t kind_ = 0, typename visitor_type_>
    static status_t visit_(joined_t const &joined, visitor_type_ &&visitor) noexcept {
        if constexpr (kind_ + 1 != kinds_k)
            if (joined.kind != kind_) return visit_<kind_ + 1>(joined, std::forward<visitor_type_>(visitor));
        return visitor(*static_cast<std::tuple_element_t<kind_, transactions_t> *>(joined.transaction));
    }

    /** Where the participant of @p store sits in @c joined_, or where it would be filed. */
    [[nodiscard]] std::size_t position_of_(void const *store) const noexcept {
        std::size_t first = 0, last = joined_count_;
        while (first != last) {
            std::size_t const middle = first + (last - first) / 2;
            // Builtin `<` over unrelated pointers is unspecified, so this asks for the total order.
            if (std::compare_three_way {}(joined_[middle].store, store) < 0) first = middle + 1;
            else last = middle;
        }
        return first;
    }

    /** Makes room in @c joined_ for one more participant, keeping the ones already filed. */
    status_t reserve_one_more_() noexcept {
        std::size_t const filed_count = joined_count_ + spare_count_;
        if (filed_count != joined_capacity_) return success_k;
        std::size_t const grown = joined_capacity_ == 0 ? 4 : joined_capacity_ * 2;
        joined_allocator_t joined_allocator;
        auto const [moved, granted] = allocate_at_least(joined_allocator, grown);
        if (!moved) return out_of_memory_heap_k;
        for (std::size_t position = 0; position != filed_count; ++position) moved[position] = joined_[position];
        joined_allocator_t {}.deallocate(joined_, joined_capacity_);
        joined_ = moved;
        joined_capacity_ = granted;
        return success_k;
    }

    /** Destroys the participants filed from @p first on, which is zero for all of them or
     *  @c joined_count_ for the spare ones, and frees their nodes, keeping @c joined_ for the next
     *  joins. A staged participant unwinds its writes in its own destructor. */
    void destroy_participants_(std::size_t first) noexcept {
        for (std::size_t position = first; position != joined_count_ + spare_count_; ++position) {
            [[maybe_unused]] status_t const destroyed = visit_(joined_[position], [](auto &transaction) noexcept {
                using transaction_t = std::remove_reference_t<decltype(transaction)>;
                transaction.~transaction_t();
                default_allocator<transaction_t> {}.deallocate(&transaction, 1);
                return success_k;
            });
        }
        joined_count_ = first;
        spare_count_ = 0;
    }

    /** Closes every participant into spare capacity. None may hold anything staged or pending. */
    void close_participants_() noexcept {
        for (std::size_t position = 0; position != joined_count_; ++position) {
            [[maybe_unused]] status_t const closed = visit_(joined_[position], [](auto &transaction) noexcept {
                transaction.close();
                return success_k;
            });
            joined_[position].store = nullptr;
        }
        spare_count_ += joined_count_;
        joined_count_ = 0;
    }

    /** Discards what every participant staged or left pending, under the claim still held, then
     *  closes each into spare capacity. */
    void discard_participants_() noexcept {
        opened_at_t const opened {.snapshot = claim_.snapshot(), .generation = generation_};
        for (std::size_t position = 0; position != joined_count_; ++position) {
            [[maybe_unused]] status_t const discarded = visit_(
                joined_[position], [opened](auto &transaction) noexcept { return transaction.reset_at(opened); });
        }
        close_participants_();
    }

    /** Files @p participant at @p position among the joined ones, into room the caller made. */
    void file_at_(std::size_t position, joined_t participant) noexcept {
        // The spares follow the joined ones, so the first of them moves behind the rest for room.
        if (spare_count_ != 0) joined_[joined_count_ + spare_count_] = joined_[joined_count_];
        for (std::size_t later = joined_count_; later != position; --later) joined_[later] = joined_[later - 1];
        joined_[position] = participant;
        ++joined_count_;
    }

    /** Takes a spare participant of @p kind out of capacity, or answers null where none is. */
    [[nodiscard]] void *take_spare_(std::size_t kind) noexcept {
        for (std::size_t position = joined_count_; position != joined_count_ + spare_count_; ++position)
            if (joined_[position].kind == kind) {
                void *const transaction = joined_[position].transaction;
                joined_[position] = joined_[joined_count_ + --spare_count_];
                return transaction;
            }
        return nullptr;
    }

    /**
     *  @brief Asks every participant whether it may publish, before any of them writes.
     *
     *  A participant that answered success keeps its hold for the publication, so where a later
     *  one refuses, every one asked before it gives its hold back, descending, and the refusal
     *  leaves no lock behind. The group stays staged, and @c rollback takes its locks anew.
     */
    status_t validate_participants_() noexcept {
        for (std::size_t position = 0; position != joined_count_; ++position)
            if (status_t const refused = visit_(joined_[position], group_step<group_phase_t::validate_k> {});
                failed(refused)) {
                while (position != 0) {
                    [[maybe_unused]] status_t const released =
                        visit_(joined_[--position], group_step<group_phase_t::release_validation_k> {});
                }
                return refused;
            }
        return success_k;
    }

  public:
    dynamic_transaction_group() noexcept = default;

    /** Takes over @p other's participants and claim, leaving it with neither. */
    dynamic_transaction_group(dynamic_transaction_group &&other) noexcept
        : joined_(std::exchange(other.joined_, nullptr)), joined_count_(std::exchange(other.joined_count_, 0)),
          spare_count_(std::exchange(other.spare_count_, 0)),
          joined_capacity_(std::exchange(other.joined_capacity_, 0)), order_(other.order_),
          claim_(std::move(other.claim_)), generation_(other.generation_), committed_stamp_(other.committed_stamp_),
          staging_(std::exchange(other.staging_, staging_t::pending_k)) {}

    /** Destroys this group's participants before its claim goes back, then takes over @p other. */
    dynamic_transaction_group &operator=(dynamic_transaction_group &&other) noexcept {
        if (this == &other) return *this;
        destroy_participants_(0);
        joined_allocator_t {}.deallocate(joined_, joined_capacity_);
        joined_ = std::exchange(other.joined_, nullptr);
        joined_count_ = std::exchange(other.joined_count_, 0);
        spare_count_ = std::exchange(other.spare_count_, 0);
        joined_capacity_ = std::exchange(other.joined_capacity_, 0);
        order_ = other.order_;
        claim_ = std::move(other.claim_);
        generation_ = other.generation_;
        committed_stamp_ = other.committed_stamp_;
        staging_ = std::exchange(other.staging_, staging_t::pending_k);
        return *this;
    }

    /** Destroys every participant, unwinding what it staged, before the claim is given back. */
    ~dynamic_transaction_group() noexcept {
        destroy_participants_(0);
        joined_allocator_t {}.deallocate(joined_, joined_capacity_);
    }

    dynamic_transaction_group(dynamic_transaction_group const &) = delete;
    dynamic_transaction_group &operator=(dynamic_transaction_group const &) = delete;

    /** Opens an empty group at the newest snapshot of @p order, under a generation drawn for it. */
    static expected<dynamic_transaction_group> make(order_t &order) noexcept {
        dynamic_transaction_group group;
        group.order_ = &order;
        [[maybe_unused]] generation_t const snapshot = order.take_snapshot(group.claim_);
        group.generation_ = order.next_generation();
        return group;
    }

    /**
     *  @brief Opens a transaction on @p store at the group's snapshot and generation, or answers
     *      the one opened when @p store joined before.
     *
     *  @return The participant, which stays where it is until a commit succeeds, a @c reset, a
     *      @c clear, or the group goes away.
     *
     *  Stage, commit, roll back and reset the participant through the group alone, which is what
     *  keeps it on the group's claim and under the group's stamp.
     *
     *  @par Statuses:
     *  - @c invalid_argument_k @p store is built into another order.
     *  - @c operation_not_permitted_k The group is staged, or cleared and not @c reset since.
     *  - Any status @p store refuses the transaction with passes through unchanged.
     */
    template <typename store_type_>
    expected<typename store_type_::transaction_t *> join(store_type_ &store) noexcept {
        constexpr std::size_t kind_k = kind_of_<store_type_>();
        static_assert(kind_k != kinds_k, "only the kinds of store the group names may join it");
        using transaction_t = typename store_type_::transaction_t;

        if (&store.order() != order_) return invalid_argument_k;
        if (!claim_.held()) return operation_not_permitted_k;
        if (staging_ == staging_t::staged_k) return operation_not_permitted_k;

        std::size_t const position = position_of_(&store);
        if (position != joined_count_ && joined_[position].store == &store) {
            assert(joined_[position].kind == kind_k && "two stores of different kinds cannot share one address");
            return static_cast<transaction_t *>(joined_[position].transaction);
        }

        if (void *const spare = take_spare_(kind_k); spare) {
            transaction_t *const reopened = static_cast<transaction_t *>(spare);
            reopened->open_at(store, opened_at_t {.snapshot = claim_.snapshot(), .generation = generation_});
            file_at_(position, joined_t {&store, reopened, kind_k});
            return reopened;
        }

        if (status_t const reserved = reserve_one_more_(); failed(reserved)) return reserved;
        expected<transaction_t> opened =
            store.transaction_at(opened_at_t {.snapshot = claim_.snapshot(), .generation = generation_});
        if (!opened) return opened.status();
        transaction_t *const node = default_allocator<transaction_t> {}.allocate(1);
        if (!node) return out_of_memory_heap_k;
        new (node) transaction_t(std::move(*opened));

        file_at_(position, joined_t {&store, node, kind_k});
        return node;
    }

    /** The participant @p store joined as, or null where it has not joined since the last
     *  successful commit or reset. */
    template <typename store_type_>
    [[nodiscard]] typename store_type_::transaction_t *participant(store_type_ const &store) noexcept {
        static_assert(kind_of_<store_type_>() != kinds_k, "only the kinds of store the group names may join it");
        std::size_t const position = position_of_(&store);
        if (position == joined_count_ || joined_[position].store != &store) return nullptr;
        return static_cast<typename store_type_::transaction_t *>(joined_[position].transaction);
    }

    /** The stamp every participant reads at, which the group's claim pins. */
    [[nodiscard]] generation_t snapshot() const noexcept { return claim_.snapshot(); }

    /** The generation the group drew for its participants, which later joins open at too. */
    [[nodiscard]] generation_t generation() const noexcept { return generation_; }

    /** How many stores have joined since the last successful commit, reset or clear. */
    [[nodiscard]] std::size_t participants_count() const noexcept { return joined_count_; }

    /** How many participants the group keeps built, joined and spare together. */
    [[nodiscard]] std::size_t capacity() const noexcept { return joined_count_ + spare_count_; }

    /** Frees the spare participants, leaving the joined ones where they are. */
    void shrink_to_fit() noexcept { destroy_participants_(joined_count_); }

    /** Whether the group's writes are sitting in their stores, invisible. */
    staging_t staging() const noexcept { return staging_; }

    /** The stamp the last successful commit published every participant under, or zero where it had
     *  nothing to publish. */
    [[nodiscard]] generation_t commit_stamp() const noexcept { return committed_stamp_; }

    /**
     *  @brief Validates every watch and reserves every write, undoing all of it if one refuses.
     *
     *  Participants are staged ascending by store address. A partial stage is never observable: the
     *  undo rolls the staged prefix back rather than resetting it, so the caller's pending writes
     *  survive and the group can be retried.
     *
     *  @par Statuses:
     *  - @c operation_not_permitted_k The group is already staged.
     *  - Any status a participant refuses its stage with passes through unchanged.
     *  - Any status a rollback of the staged prefix reports replaces the refusal, and the whole
     *    group is reset, since that rollback lost a write.
     */
    status_t stage() noexcept {
        if (staging_ == staging_t::staged_k) return operation_not_permitted_k;

        std::size_t staged_count = 0;
        status_t result = success_k;
        for (; staged_count != joined_count_; ++staged_count) {
            result = visit_(joined_[staged_count], group_step<group_phase_t::stage_k> {});
            if (failed(result)) break;
        }

        if (failed(result)) {
            status_t unwound = success_k;
            while (staged_count != 0) {
                --staged_count;
                unwound =
                    first_failure(unwound, visit_(joined_[staged_count], group_step<group_phase_t::rollback_k> {}));
            }
            if (failed(unwound)) {
                [[maybe_unused]] status_t const discarded = reset();
                return unwound;
            }
            return result;
        }

        staging_ = staging_t::staged_k;
        return success_k;
    }

    /**
     *  @brief Publishes every participant under one stamp, then empties the group for new joins.
     *
     *  Every participant is asked before any of them writes, so a refusal publishes nothing and
     *  leaves the group staged, which is the one state @c rollback accepts. A success closes every
     *  participant into spare capacity, then moves the claim to a snapshot covering the stamp and
     *  draws a fresh generation. A group nobody joined commits without drawing a stamp.
     *
     *  @par Statuses:
     *  - @c operation_not_permitted_k The group is not staged.
     *  - Any status a participant refuses its validation with passes through unchanged.
     */
    status_t commit() noexcept {
        if (staging_ != staging_t::staged_k) return operation_not_permitted_k;
        generation_t stamp = 0;
        if (joined_count_ != 0) {
            if (status_t const refused = validate_participants_(); failed(refused)) return refused;

            order_t &order = *order_;
            typename order_t::commit_in_flight_t in_flight;
            order.begin_commit(in_flight);
            for (std::size_t position = 0; position != joined_count_; ++position) {
                [[maybe_unused]] status_t const published = visit_(joined_[position], [&](auto &transaction) noexcept {
                    transaction.publish_under(in_flight.stamp());
                    return success_k;
                });
            }
            order.end_commit(in_flight);

            // Parks only while the watermark is behind this stamp, so the snapshot the next joins
            // read covers it. Every store is still held, and each older commit lands without one.
            order.await_published(in_flight.stamp());
            // Reclaimed under the old claim, since the participants are closed before it moves.
            for (std::size_t position = 0; position != joined_count_; ++position) {
                [[maybe_unused]] status_t const settled =
                    visit_(joined_[position], group_step<group_phase_t::prune_k> {});
            }
            stamp = static_cast<generation_t>(in_flight.stamp());
        }
        committed_stamp_ = stamp;
        // Published and pruned, so nothing is left to discard before the participants close.
        close_participants_();
        return reset();
    }

    /**
     *  @brief Pulls every staged write back into its transaction, leaving the group retryable.
     *
     *  Only a rollback that reached every participant clears the staged flag, so the next @c stage
     *  never stages a second time over a participant still staged.
     *
     *  @par Statuses:
     *  - @c operation_not_permitted_k The group is not staged.
     *  - Any status a participant refuses its rollback with passes through unchanged, and the
     *    rollback stops there.
     */
    status_t rollback() noexcept {
        if (staging_ != staging_t::staged_k) return operation_not_permitted_k;
        for (std::size_t position = 0; position != joined_count_; ++position)
            if (status_t const refused = visit_(joined_[position], group_step<group_phase_t::rollback_k> {});
                failed(refused))
                return refused;
        staging_ = staging_t::pending_k;
        return success_k;
    }

    /** Discards every participant's staged and pending changes and closes each into spare
     *  capacity, then reads at a fresh snapshot under a fresh generation. */
    status_t reset() noexcept {
        // Closed first, so no participant stays bound to a store past the claim keeping it alive.
        discard_participants_();
        [[maybe_unused]] generation_t const moved = order_->take_snapshot(claim_);
        generation_ = order_->next_generation();
        staging_ = staging_t::pending_k;
        return success_k;
    }

    /** Discards every participant's staged and pending changes, closes each into spare capacity,
     *  and gives the claim back, so the group pins nothing until the next @c reset. */
    void clear() noexcept {
        discard_participants_();
        claim_.retire();
        staging_ = staging_t::pending_k;
    }
};

#pragma region Shared Mutex

#pragma region Waiting Policies

/**
 *  @brief What a spin loop asks of the policy deciding what its core does between attempts.
 *
 *  Checks the policy @p policy_type_ waiting over @p watched_type_, the address of the word the
 *  loop retries over, owned through @c atomic_ref rather than as an atomic object, holding
 *  @p value_type_, the bit pattern the loop last read out of that word. A monitored wait arms its
 *  line from the address.
 *
 *  One call takes the watched address, the value that was there, and how many attempts the loop has
 *  already spent, and it must come back on its own: a wait ending only on someone else's action
 *  deadlocks wherever the spinner is the thread that action waits for. Every architectural hint
 *  fits - a stall of a few tens of cycles, a hint handing the pipeline to a sibling thread, or a
 *  monitored wait ended by a store to the watched line or by a deadline. Ignoring all three
 *  arguments is legitimate, and is what a bare stall does.
 */
template <typename policy_type_, typename watched_type_, typename value_type_>
concept a_waiting_policy = requires(policy_type_ const &policy, watched_type_ &watched, value_type_ const observed,
                                    std::size_t const attempts_spent) {
    { policy(watched, observed, attempts_spent) } noexcept;
};

/**
 *  @brief A waiting policy that can also take a thread off its core until the watched word moves.
 *
 *  Checks the policy @p policy_type_ parking on @p watched_type_, the address of the word a parked
 *  thread blocks on, writable since the thread waking it is the one that stored to it, holding
 *  @p value_type_, the bit pattern that has to change before a parked thread is owed a wake.
 *
 *  Asked only where a loop gives up on spinning, which is where a lock is held across user code and
 *  a burnt core costs more than a syscall. @c wait_until_changed may return spuriously, since every
 *  caller re-reads the word and decides again, but it has to return once @c notify_waiters lands,
 *  or a waiter sleeps through the handoff it parked for.
 */
template <typename policy_type_, typename watched_type_, typename value_type_>
concept a_parking_waiting_policy =
    a_waiting_policy<policy_type_, watched_type_, value_type_> &&
    requires(policy_type_ const &policy, watched_type_ &watched, value_type_ const observed) {
        { policy.wait_until_changed(watched, observed) } noexcept;
        { policy.notify_waiters(watched) } noexcept;
    };

/**
 *  @brief The policy a spin takes when nobody names one: no instruction at all between attempts.
 *
 *  Leaves a spin the bare retry loop it reads as, which is the one choice needing neither an
 *  architecture nor a runtime probe, and the only one that compiles for every target this header
 *  reaches, a device included. A deployment that knows what its cores are names a policy stalling
 *  them properly - @c PAUSE, @c YIELD, @c UMWAIT, @c WFET - and one that does not pays nothing.
 */
struct bare_waiting_policy_t {

    /** Spends no instruction between attempts, whatever the loop watches. */
    template <typename watched_type_, typename value_type_, typename attempts_type_>
    static constexpr void operator()(watched_type_ const &, value_type_, attempts_type_) noexcept {}
};

/**
 *  @brief Parks a spent spin on @c std::atomic::wait, leaving the spin itself to
 *      @p pausing_policy_type_.
 *
 *  @tparam pausing_policy_type_ What a core does between attempts, defaulting to nothing at all.
 *
 *  This is how a pause hint reaches a path that also parks: the hint answers for the spin and the
 *  standard library answers for the sleep, so a policy that only knows how to stall a core needs to
 *  say nothing about parking to be usable on a lock that parks.
 */
template <typename pausing_policy_type_ = bare_waiting_policy_t>
struct standard_waiting_policy {

    /** What a core does between attempts, asked once per attempt the spin spends. */
    SMASHTABLE_NO_UNIQUE_ADDRESS_ pausing_policy_type_ pausing {};

    /** Hands one spent attempt to the pausing policy, which is the whole of the spin here. */
    template <typename watched_type_, typename value_type_, typename attempts_type_>
    constexpr void operator()(watched_type_ const &watched, value_type_ const observed,
                              attempts_type_ const attempts_spent) const noexcept {
        pausing(watched, observed, attempts_spent);
    }

    /** Parks until @p watched stops reading @p observed, or until the wait returns spuriously. */
    template <typename value_type_>
    void wait_until_changed(value_type_ const *watched, value_type_ const observed) const noexcept {
        atomic_wait(*watched, observed);
    }

    /** Wakes every thread parked on @p watched. */
    template <typename value_type_>
    void notify_waiters(value_type_ *watched) const noexcept {
        atomic_notify_all(*watched);
    }
};

/** What every path that parks here takes unless a caller names another: a bare retry loop, parking
 *  on @c std::atomic::wait once the spin is spent. */
using standard_waiting_policy_t = standard_waiting_policy<>;

#pragma endregion Waiting Policies

/**
 *  @brief A reader-writer lock serving its writers in the order they arrived, which spins briefly
 *      and then parks.
 *
 *  @tparam waiting_policy_type_ Decides what a core does between attempts, and how a spent spin
 *      parks. The default spends nothing and parks on @c std::atomic::wait.
 *  @tparam atomic_reference_ The reference the word is owned through, for one operation at a time.
 *
 *  One word holds three fields: the writers queued or holding on top, the readers in the middle,
 *  and the ticket being served at the bottom. A writer takes the next ticket, the serving one plus
 *  the writers ahead of it, with one add, and enters once the serving ticket is its own and the
 *  readers have drained. Its unlock steps the serving ticket and leaves the queue in one posted
 *  add. Tickets are only ever compared for equality, so they wrap freely.
 *
 *  An arriving reader takes one add it takes back where it was not admitted, and its retries are
 *  bounded adds, which is what the layout buys: the writers sit above the readers and the serving
 *  ticket below them, so whether no writer is queued and one more reader fits is the single
 *  question of whether the sum stays within the limit, whatever ticket is served. A reference
 *  satisfying @c an_extended_atomic_ref answers it in one instruction and, when the answer is no,
 *  without taking the line at all; @c atomic_ref answers it with the loop that question replaces.
 *  Releasing a reader is the one path that cannot be posted, since the count it returns is what
 *  tells the last reader out to wake a writer.
 *
 *  Locks here are held across user code - callbacks, comparators, allocators, a whole commit loop -
 *  so a pure spinner would burn a core while a holder walks a range, and pure parking would pay a
 *  syscall for the uncontended case that dominates. A queued writer turns new readers away, so a
 *  steady read load cannot starve the writers, and the tickets keep any writer from starving the
 *  others behind it.
 *
 *  Offers exactly what @c std::shared_mutex is used for here, and nothing else: no recursion, no
 *  timed acquisition, no upgrading.
 */
template <a_parking_waiting_policy<std::uint32_t *, std::uint32_t> waiting_policy_type_ = standard_waiting_policy_t,
          template <typename> class atomic_reference_ = atomic_ref>
class spin_shared_mutex {

    /** The bits of a ticket, and of the writer count, which has to stay below the ticket count, or
     *  two queued writers share a ticket: 1'023 writers queued or holding at once, past the
     *  hardware threads of any machine sharing one lock. */
    static constexpr unsigned ticket_bits_k = 10;

    /** The bits of the reader count, whatever the ticket and the writer count leave: twelve. */
    static constexpr unsigned readers_bits_k = 32 - 2 * ticket_bits_k;

    /** Where the ticket being served lives, at the bottom of the word. */
    static constexpr std::uint32_t serving_mask_k = (1u << ticket_bits_k) - 1;

    /** One unit of the reader count, just above the serving ticket. */
    static constexpr std::uint32_t one_reader_k = serving_mask_k + 1;

    /** One unit of the writer count, above the readers, its own carry falling out of the word. */
    static constexpr std::uint32_t one_writer_k = one_reader_k << readers_bits_k;

    /** Where the reader count lives, the units of admitted and of refused readers together. */
    static constexpr std::uint32_t readers_mask_k = one_writer_k - one_reader_k;

    /** The word a reader is admitted below: no writer queued, and fewer readers than half the
     *  count, 2'047, the other half being room for refused readers' units, so 4'095 readers may
     *  arrive at once before one carries into the writers. */
    static constexpr std::uint32_t readers_limit_k = (readers_mask_k >> 1) & readers_mask_k;

    /** How long to spin before parking, which is about the cost of one uncontended handoff. */
    static constexpr std::size_t spins_before_parking_k = 64;

    /** The writer count, the reader count and the serving ticket, in one word every path drives.
     *  Plain rather than @c std::atomic, so the caller picks the reference owning it. */
    alignas(atomic_alignment<std::uint32_t>) std::uint32_t state_ {0};

    /** The reference every operation below wraps around @c state_, for one operation and no
     *  longer. */
    using word_ref_t = atomic_reference_<std::uint32_t>;

    /** What a waiting thread does with its core, and what it parks on once its spin is spent. */
    SMASHTABLE_NO_UNIQUE_ADDRESS_ waiting_policy_type_ waiting_ {};

  public:
    constexpr spin_shared_mutex() noexcept = default;
    spin_shared_mutex(spin_shared_mutex const &) = delete;
    spin_shared_mutex &operator=(spin_shared_mutex const &) = delete;

  private:
    /** Adds one reader while the sum stays within the limit, which any queued writer overflows. */
    [[nodiscard]] std::uint32_t take_as_reader_() noexcept {
        return atomic_fetch_add_if_at_most<atomic_reference_>(state_, one_reader_k, readers_limit_k + serving_mask_k,
                                                              memory_order_acquire_k);
    }

    /** Adds one reader whatever the word holds, and takes the unit back where a queued writer or a
     *  full count turns it away, waking the parked threads when it is the last unit out. */
    [[nodiscard]] std::uint32_t enter_as_reader_() noexcept {
        std::uint32_t const before = word_ref_t(state_).fetch_add(one_reader_k, memory_order_acquire_k);
        if (before >= readers_limit_k) {
            std::uint32_t const left = word_ref_t(state_).fetch_sub(one_reader_k, memory_order_release_k);
            if ((left & readers_mask_k) == one_reader_k) waiting_.notify_waiters(&state_);
        }
        return before;
    }

  public:
    [[nodiscard]] bool try_lock() noexcept {
        // Taken only with nobody queued and nobody reading, its serving ticket becoming ours.
        std::uint32_t idle = word_ref_t(state_).load(memory_order_relaxed_k) & serving_mask_k;
        return word_ref_t(state_).compare_exchange_strong(idle, idle + one_writer_k, memory_order_acquire_k,
                                                          memory_order_relaxed_k);
    }

    [[nodiscard]] bool try_lock_shared() noexcept { return take_as_reader_() < readers_limit_k; }

    void lock() noexcept {
        // Taking the ticket is joining the queue: from this add on, new readers are turned away and
        // every writer that took one earlier is served first.
        word_ref_t state_ref(state_);
        std::uint32_t observed = state_ref.fetch_add(one_writer_k, memory_order_acquire_k);
        assert(observed < 0u - one_writer_k && "more writers queued than there are tickets");
        std::uint32_t const ticket = (observed + observed / one_writer_k) & serving_mask_k;
        observed += one_writer_k;
        for (std::size_t attempts_spent = 0; (observed & (readers_mask_k | serving_mask_k)) != ticket;
             ++attempts_spent) {
            if (attempts_spent < spins_before_parking_k) waiting_(&state_, observed, attempts_spent);
            else waiting_.wait_until_changed(&state_, observed);
            observed = state_ref.load(memory_order_acquire_k);
        }
    }

    void unlock() noexcept {
        // Only the holder moves the serving ticket, so the relaxed read is exact, and stepping it
        // by a difference rather than by one keeps its wraparound from carrying into the readers.
        std::uint32_t const serving = word_ref_t(state_).load(memory_order_relaxed_k) & serving_mask_k;
        std::uint32_t const next = (serving + 1) & serving_mask_k;
        atomic_post_add<atomic_reference_>(state_, next - serving - one_writer_k, memory_order_release_k);
        waiting_.notify_waiters(&state_);
    }

    void lock_shared() noexcept {
        // Only the first attempt is blind: refused units retried blind keep waking each other and
        // the writer parked beside them, so every retry adds only where it is admitted.
        std::uint32_t observed = enter_as_reader_();
        for (std::size_t attempts_spent = 0; attempts_spent != spins_before_parking_k; ++attempts_spent) {
            if (observed < readers_limit_k) return;
            waiting_(&state_, observed, attempts_spent);
            observed = take_as_reader_();
        }

        while (observed >= readers_limit_k) {
            waiting_.wait_until_changed(&state_, observed);
            observed = take_as_reader_();
        }
    }

    void unlock_shared() noexcept {
        // The count is read back, so this one cannot be posted: the last reader out is the only one
        // a waiting writer is still blocked on.
        std::uint32_t const previous = word_ref_t(state_).fetch_sub(one_reader_k, memory_order_release_k);
        assert((previous & readers_mask_k) != 0 && "an extra unlock would take a unit from the queued writers");
        if ((previous & readers_mask_k) == one_reader_k) waiting_.notify_waiters(&state_);
    }
};

/** The reader-writer lock every collection wrapper here defaults to, spinning without a hint and
 *  parking on @c std::atomic::wait. */
using spin_shared_mutex_t = spin_shared_mutex<>;

/** Holds @p mutex_type_ exclusively for the enclosing scope, or for as long as whoever it is moved
 *  into keeps it; an empty one holds nothing, so a hold can outlive one call. */
template <typename mutex_type_>
class unique_lock {
    mutex_type_ *mutex_ = nullptr;

  public:
    unique_lock() noexcept = default;
    explicit unique_lock(mutex_type_ &mutex) noexcept : mutex_(&mutex) { mutex_->lock(); }
    unique_lock(unique_lock &&other) noexcept : mutex_(std::exchange(other.mutex_, nullptr)) {}
    unique_lock &operator=(unique_lock &&other) noexcept {
        release();
        mutex_ = std::exchange(other.mutex_, nullptr);
        return *this;
    }
    ~unique_lock() noexcept { release(); }
    unique_lock(unique_lock const &) = delete;
    unique_lock &operator=(unique_lock const &) = delete;

    /** Whether this holds a mutex. */
    explicit operator bool() const noexcept { return mutex_ != nullptr; }

    /** Gives the mutex back early; harmless on an empty one. */
    void release() noexcept {
        if (mutex_) std::exchange(mutex_, nullptr)->unlock();
    }
};

/** Holds @p mutex_type_ for shared reading over the enclosing scope. */
template <typename mutex_type_>
class shared_lock {
    mutex_type_ &mutex_;

  public:
    explicit shared_lock(mutex_type_ &mutex) noexcept : mutex_(mutex) { mutex_.lock_shared(); }
    ~shared_lock() noexcept { mutex_.unlock_shared(); }
    shared_lock(shared_lock const &) = delete;
    shared_lock &operator=(shared_lock const &) = delete;
};

#pragma endregion Shared Mutex

#pragma region Commit Order

/** Whether an order is reached from several threads, which decides both its atomics and its
 *  padding. */
enum class order_sharing_t : bool {

    /** One thread, so every word is plain and nothing is padded apart from the object itself. */
    solitary_k,

    /** Several threads, so every word moves atomically and the contended ones own a cache line. */
    shared_k,
};

/**
 *  @brief The order commits are published in, and the oldest snapshot readers can still name.
 *
 *  Stores are constructed into one of these. A store never owns an order and never borrows one; it
 *  is a member of the order it was built with, and it says so once, at construction, which is why
 *  nothing here can be attached, replaced or set wrong afterwards. A shard set builds all of its
 *  partitions into one order, its own or the one it was itself built into, and a group over several
 *  stores is one commit exactly when they were built into the same order.
 *
 *  Nothing here is wall time. Both counters are logical in the sense a commit stamp is logical:
 *  monotone integers that order events, and nothing else.
 *
 *  @section commit_order_publication Publication
 *
 *  Commits land in one word of parities, each flipping the bit its stamp names. Drawing a stamp is
 *  one unconditional add, so a committer never waits for room; landing is what waits, and only
 *  while its stamp stands a window above the watermark, where its bit could still be read as the
 *  stamp a lap below. The watermark then rises over the run of consecutive landed stamps above it
 *  in one step, so it stops one below the oldest commit still in flight and never covers a stamp
 *  whose versions are still being written. A later commit that finishes first stays invisible until
 *  the earlier one lands, when both appear together.
 *
 *  The window is correct at every size down to one, where it degenerates to publishing in stamp
 *  order; @p commits_in_flight_ chooses only how often a committer waits, never what the watermark
 *  means. What bounds it is not the core count: a committer holds its locks across the whole span
 *  between @c begin_commit and @c end_commit, so two commits in flight hold disjoint lock sets, and
 *  the ceiling is the number of independently lockable regions the order serves. A shard set
 *  therefore names its own partition count, and a single locked store needs one.
 *
 *  @section commit_order_readers Open Snapshots
 *
 *  Readers are counted by bucket rather than listed one by one. A bucket carries the watermark it
 *  was opened at, which is a floor for every reader that joins it, and the low-water mark is the
 *  least floor over occupied buckets. Running out of buckets refuses nothing and blocks nobody:
 *  readers share a bucket, the mark becomes a lower bound rather than exact, and reclamation is
 *  correspondingly conservative, which is already the only thing a caller may assume of it. That is
 *  what lets @c take_snapshot stay infallible, since three of its callers sit inside @c noexcept
 *  helpers with no channel to report a refusal.
 *
 *  A claim is therefore a bucket index and a stamp, never a pointer into caller memory, so a claim
 *  moves with its transaction between threads by copying two fields and touching this order not at
 *  all. Two buckets are the fewest that work: the head rotates into the other one as the watermark
 *  leaves its floor behind, so a reader handing over to the next never pins the first one's floor.
 *
 *  @section commit_order_ordering Ordering
 *
 *  Three orderings carry the guarantees under @c shared_k, and the models in
 *  @c verification/commit_order/ drop each in turn. A reader joins its bucket and then reads the
 *  watermark through a read-modify-write, so a mark computed after the join counts it, and one
 *  computed before it stands at or below the stamp the reader is handed. A mark reads the watermark
 *  through a read-modify-write @b before scanning the buckets, never after, or a reader joining in
 *  between is missed. A landing commit flips its bit and reads the word back @b before it loads the
 *  watermark, so the later of two flips counts both, and it returns once that watermark covers its
 *  own stamp, since the word it read is then a lap stale. A bucket is also retagged shut to
 *  arrivals @b before its floor is stored, which keeps the floor from moving under a member; a
 *  joiner the retag misses read the watermark before the opener did, so the floor stays at or below
 *  its snapshot either way.
 *
 *  Under @c solitary_k none of that applies, because there is no second thread to order against.
 *
 *  @warning @c end_commit and @c await_published are deadlock-free only for a committer that holds
 *      every lock it publishes under before it draws and takes none after.
 *
 *  @c end_commit waits for older commits to land once @p commits_in_flight_ of them are ahead of
 *  the watermark, and @c await_published waits for another thread's publication. Every store and
 *  group here commits under the rule above.
 *
 *  @tparam commits_in_flight_ How many commits may sit past the watermark before a landing one
 *      waits. Bounded by disjoint lock sets rather than by cores; see above.
 *  @tparam reader_buckets_ How many floors are kept. Caps nothing, and trades the precision
 *      of the low-water mark against the memory and the scan.
 *  @tparam sharing_ Whether several threads reach this order, deciding its atomics and padding.
 *  @tparam waiting_policy_type_ What a waiting committer does with its core.
 *  @tparam atomic_reference_ The reference every shared word of this order is owned through.
 */
template <std::size_t commits_in_flight_ = 16, std::size_t reader_buckets_ = 4,
          order_sharing_t sharing_ = order_sharing_t::shared_k,
          a_parking_waiting_policy<generation_t *, generation_t> waiting_policy_type_ = standard_waiting_policy_t,
          template <typename> class atomic_reference_ = atomic_ref>
class basic_commit_order {

  public:
    /** The reference every shared word of this order is owned through. */
    template <typename value_type_>
    using atomic_reference = atomic_reference_<value_type_>;

    /** Commits that may be in flight past the watermark before a landing one waits. */
    static constexpr std::size_t ring_k = commits_in_flight_;

    /** How many floors are kept. Readers past it share a bucket rather than being turned away. */
    static constexpr std::size_t buckets_k = reader_buckets_;

    /** Whether several threads reach this order. */
    static constexpr order_sharing_t sharing_k = sharing_;

    static_assert(ring_k >= 1 && buckets_k >= 2, "the head rotates into another bucket, so there must be one");

  private:
    /** The word of landings, one bit per stamp modulo its width. */
    using parity_word_t = std::uint64_t;

    /** How many stamps the word tells apart before a bit names two of them. */
    static constexpr std::size_t parity_bits_k = std::numeric_limits<parity_word_t>::digits;

  public:
    /** How far above the watermark a commit may land: half the word at most, so no landed run
     *  reaches the bits of stamps the watermark already passed. */
    static constexpr std::size_t window_k = ring_k < parity_bits_k / 2 ? ring_k : parity_bits_k / 2;

  private:
    /** One bucket's word, and the monotone cursor naming which bucket a new snapshot lands in. */
    using bucket_word_t = std::uint64_t;

    /**
     *  @brief How many snapshots a bucket holds open, under the head value that opened it.
     *
     *  One word because one bounded add has to count a snapshot in or refuse it: with the head
     *  value above the count, a bucket already reopened past the head a reader saw sorts above
     *  every admissible word, so a single magnitude compare decides all three cases.
     */
    struct bucket_snapshots_t {

        /** How far the opening head value sits above the count. */
        static constexpr unsigned opened_at_bits_k = 32;

        /** The widest count the low half holds, which is also the opening value's width. */
        static constexpr bucket_word_t open_snapshots_mask_k = (bucket_word_t {1} << opened_at_bits_k) - 1;

        /** The whole word, which is what every atomic here drives. */
        bucket_word_t bits {0};

        /** The head value this bucket was opened at, narrowed to the half it is kept in. */
        [[nodiscard]] constexpr std::uint32_t opened_at() const noexcept {
            return static_cast<std::uint32_t>(bits >> opened_at_bits_k);
        }

        /** How many snapshots this bucket currently holds open. */
        [[nodiscard]] constexpr std::uint32_t open_snapshots() const noexcept {
            return static_cast<std::uint32_t>(bits & open_snapshots_mask_k);
        }

        /** The word a bucket opened at @p opened starts from, with no snapshot counted in it
         *  yet. */
        [[nodiscard]] static constexpr bucket_snapshots_t opened_by(bucket_word_t opened) noexcept {
            return bucket_snapshots_t {(opened & open_snapshots_mask_k) << opened_at_bits_k};
        }

        /** The largest word one more snapshot may be counted into while @p opened is still the
         *  head. */
        [[nodiscard]] static constexpr bucket_snapshots_t admitting(bucket_word_t opened) noexcept {
            return bucket_snapshots_t {opened_by(opened).bits | open_snapshots_mask_k};
        }
    };

    static_assert(sizeof(bucket_snapshots_t) == sizeof(bucket_word_t),
                  "the count and the head value tile the one word each bucket updates with a single atomic");

    /** Whether a snapshot was counted into the bucket it aimed at. */
    enum class snapshot_recorded_t : bool {

        /** The bucket was reopened past the head value this caller read, so nothing was counted. */
        bucket_moved_on_k,

        /** One more snapshot, counted into that bucket. */
        recorded_k,
    };

    /** A contended word owns a line; a solitary one is packed, since nothing shares it. */
    static constexpr std::size_t word_alignment_k =
        sharing_ == order_sharing_t::shared_k ? cache_line_bytes_k : alignof(generation_t);

    /** Reads @p word: atomically where threads share this order, plainly where one owns it. */
    template <std::integral integral_type_>
    static integral_type_ read_(integral_type_ const &word) noexcept {
        if constexpr (sharing_ == order_sharing_t::shared_k) return atomic_load<atomic_reference_>(word);
        else return word;
    }

    /** Writes @p value into @p word, atomically only where it must be. */
    template <std::integral integral_type_>
    static void write_(integral_type_ &word, integral_type_ value) noexcept {
        if constexpr (sharing_ == order_sharing_t::shared_k)
            atomic_store<atomic_reference_, integral_type_>(word, value);
        else word = value;
    }

    /** Reads the newest value of @p word, which only a read-modify-write can promise under
     *  sharing. */
    template <std::integral integral_type_>
    static integral_type_ read_newest_(integral_type_ &word) noexcept {
        if constexpr (sharing_ == order_sharing_t::shared_k) return atomic_load_newest<atomic_reference_>(word);
        else return word;
    }

    /** Raises @p word to @p floor, never lowering it. */
    template <std::integral integral_type_>
    static void raise_(integral_type_ &word, integral_type_ floor) noexcept {
        if constexpr (sharing_ == order_sharing_t::shared_k)
            atomic_max_fetch<atomic_reference_, integral_type_>(word, floor);
        else if (word < floor) word = floor;
    }

  public:
    /** One commit that has drawn its stamp and has not finished writing it everywhere yet: the
     *  stamp alone, since the stamp names the bit it flips on landing, so it may live anywhere and
     *  needs no linking. */
    class commit_in_flight_t {
        friend class basic_commit_order;

        /** The stamp this commit publishes under, meaningless before it is drawn. */
        generation_t stamp_ {0};

      public:
        /** Default-constructs an empty @c commit_in_flight_t. */
        constexpr commit_in_flight_t() noexcept = default;

        /** The stamp every version of this commit is written under. */
        [[nodiscard]] commit_stamp_t stamp() const noexcept { return static_cast<commit_stamp_t>(stamp_); }
    };

    /**
     *  @brief One reader's claim on a snapshot, which holds the low-water mark at or below it.
     *
     *  While it is held the reader is one member of one bucket, whose floor is at or below the
     *  snapshot it reads at, so the reader itself pins retention and no separate mark has to be
     *  kept in step with it. Being a bucket index and a stamp, it moves between threads by copying
     *  two fields and reaches this order not at all, and it is given back exactly once.
     */
    class snapshot_claim_t {
        friend class basic_commit_order;

        /** The order the claim is registered with, null once it has been given back. */
        basic_commit_order *order_ {nullptr};

        /** Which bucket counts this reader, meaningless while the claim is not held. */
        std::uint32_t bucket_ {0};

        /** The stamp every read under this claim is answered at. */
        alignas(atomic_alignment<generation_t>) generation_t snapshot_ {0};

      public:
        constexpr snapshot_claim_t() noexcept = default;
        snapshot_claim_t(snapshot_claim_t &&other) noexcept
            : order_(std::exchange(other.order_, nullptr)), bucket_(other.bucket_), snapshot_(other.snapshot_) {}
        snapshot_claim_t &operator=(snapshot_claim_t &&other) noexcept {
            if (this == &other) return *this;
            retire();
            order_ = std::exchange(other.order_, nullptr);
            bucket_ = other.bucket_;
            snapshot_ = other.snapshot_;
            return *this;
        }
        ~snapshot_claim_t() noexcept { retire(); }
        snapshot_claim_t(snapshot_claim_t const &) = delete;
        snapshot_claim_t &operator=(snapshot_claim_t const &) = delete;

        /** The stamp this claim reads at. */
        [[nodiscard]] generation_t snapshot() const noexcept { return snapshot_; }

        /** The order this claim is registered with, which a held claim always has. */
        [[nodiscard]] basic_commit_order &order() const noexcept {
            assert(order_ && "a retired claim names no order");
            return *order_;
        }

        /** Whether this claim is still registered, which a moved-from one is not. */
        [[nodiscard]] bool held() const noexcept { return order_ != nullptr; }

        /** Gives the claim back, letting the low-water mark move past it. Idempotent. */
        void retire() noexcept {
            if (!order_) return;
            order_->retire_snapshot_(*this);
            order_ = nullptr;
        }
    };

  private:
    /** Dates transactions rather than their visibility, and is drawn by a shard set once for all
     *  its parts. */
    alignas(word_alignment_k) generation_t generation_ {0};

    /** The newest stamp handed to a commit, whether or not that commit has landed. */
    alignas(word_alignment_k) generation_t commits_ {0};

    /** The newest stamp every commit at or below which has landed, and the only snapshot handed
     *  out. */
    alignas(word_alignment_k) generation_t published_stamp_ {0};

    /** The smallest snapshot a reader still names, or the watermark when nobody reads; only ever
     *  raised. */
    alignas(word_alignment_k) generation_t low_water_mark_ {0};

    /** Which bucket arrivals join, monotone, so a bucket is recycled only after it has drained. */
    alignas(word_alignment_k) bucket_word_t head_ {0};

    /** Bit @c stamp % parity_bits_k flips once that commit has landed. */
    alignas(word_alignment_k) parity_word_t landed_parity_ {0};

    /** How many words apart two buckets sit, so each contended one owns its line; at least one,
     *  as a packed order on i386 aligns its 64-bit words to 4 bytes. */
    static constexpr std::size_t bucket_stride_k =
        max_of(word_alignment_k / sizeof(bucket_snapshots_t), std::size_t {1});
    static_assert(bucket_stride_k >= 1, "every bucket needs a snapshot word of its own");

    /** Snapshots each bucket holds open, under the head value that opened it, one per stride. */
    alignas(word_alignment_k) bucket_snapshots_t snapshots_[buckets_k * bucket_stride_k] {};

    /** The watermark each bucket was opened at, which is a floor for every snapshot in it. */
    alignas(word_alignment_k) generation_t floors_[buckets_k] {};

    /** What a committer waiting for ring room does with its core. */
    SMASHTABLE_NO_UNIQUE_ADDRESS_ waiting_policy_type_ waiting_ {};

    /** Which bit of the word @p stamp flips. */
    static constexpr unsigned parity_bit_(generation_t stamp) noexcept {
        return static_cast<unsigned>(static_cast<parity_word_t>(stamp) % parity_bits_k);
    }

    /** The word as it reads once every stamp through @p through landed and none above it: every bit
     *  where the laps so far are odd, with bits one through the stamp's own flipped once more. */
    static constexpr parity_word_t parity_through_(generation_t through) noexcept {
        parity_word_t const odd_laps = parity_word_t {0} - ((static_cast<parity_word_t>(through) / parity_bits_k) & 1);
        parity_word_t const this_lap = ~parity_word_t {0} >> (parity_bits_k - 1 - parity_bit_(through));
        return odd_laps ^ (this_lap & ~parity_word_t {1});
    }

    /** How many consecutive stamps above @p seen the word @p landed counts as landed. */
    static constexpr generation_t landed_run_(parity_word_t landed, generation_t seen) noexcept {
        parity_word_t const above = landed ^ parity_through_(seen);
        return countr_one(rotr(above, static_cast<int>(parity_bit_(seen + 1))));
    }

    /** Which bucket the head value @p opened names. */
    static constexpr std::size_t bucket_of_(bucket_word_t opened) noexcept {
        return static_cast<std::size_t>(opened % buckets_k);
    }

    /** Counts one snapshot into @p bucket while @p opened is still the head value it was opened
     *  at. */
    snapshot_recorded_t record_into_(std::size_t bucket, bucket_word_t opened) noexcept {
        if constexpr (sharing_ == order_sharing_t::solitary_k) {
            ++snapshots_[bucket * bucket_stride_k].bits;
            return snapshot_recorded_t::recorded_k;
        }
        else {
            // Refused only by a head value above the one just read, which a bucket already reopened ahead
            // of this thread carries. A value below it is a bucket this snapshot shares, whose floor is
            // older and therefore still bounds it.
            bucket_snapshots_t const ceiling = bucket_snapshots_t::admitting(opened);
            bucket_word_t const before = atomic_fetch_add_if_at_most<atomic_reference_>(
                snapshots_[bucket * bucket_stride_k].bits, bucket_word_t {1}, ceiling.bits, memory_order_acq_rel_k);
            // Strictly below, because the add lands only where the sum still fits: at the ceiling itself
            // nothing is written, and reporting success would hand back a claim with nothing to retire.
            return before < ceiling.bits ? snapshot_recorded_t::recorded_k : snapshot_recorded_t::bucket_moved_on_k;
        }
    }

    /** Counts a snapshot into the head bucket, whose floor is at or below any snapshot drawn after
     *  this. */
    std::uint32_t record_snapshot_() noexcept {
        for (;;) {
            bucket_word_t const opened = read_(head_);
            std::size_t const bucket = bucket_of_(opened);
            if (record_into_(bucket, opened) == snapshot_recorded_t::recorded_k)
                return static_cast<std::uint32_t>(bucket);
        }
    }

    /** Opens the bucket after @p opened at @p opened_at, when the one it would recycle has
     *  drained. */
    void open_next_bucket_(bucket_word_t opened, generation_t opened_at) noexcept {
        bucket_word_t const next = opened + 1;
        std::size_t const bucket = bucket_of_(next);
        if constexpr (sharing_ == order_sharing_t::solitary_k) {
            if (snapshots_[bucket * bucket_stride_k].open_snapshots() != 0) return;
            snapshots_[bucket * bucket_stride_k] = bucket_snapshots_t::opened_by(next);
            floors_[bucket] = opened_at;
            if (head_ < next) head_ = next;
        }
        else {
            atomic_reference_<bucket_word_t> holding(snapshots_[bucket * bucket_stride_k].bits);
            bucket_word_t observed = holding.load(memory_order_acquire_k);
            if (bucket_snapshots_t {observed}.open_snapshots() != 0) return;
            // Another opener got here from the same head value: its floor store and this one would race
            // with nothing ordering them, and its is already the right one.
            if (bucket_snapshots_t {observed}.opened_at() == bucket_snapshots_t::opened_by(next).opened_at()) return;
            // Retagged first, which shuts the bucket to arrivals under either value and is what makes the
            // floor store below safe: nobody can be counted in it while its floor is being replaced.
            if (!holding.compare_exchange_strong(observed, bucket_snapshots_t::opened_by(next).bits,
                                                 memory_order_acq_rel_k, memory_order_relaxed_k))
                return;
            atomic_store<atomic_reference_, generation_t>(floors_[bucket], opened_at);
            atomic_max_fetch<atomic_reference_, bucket_word_t>(head_, next);
        }
    }

    /** Recomputes the mark from the watermark and every occupied bucket, and raises the published
     *  one to it. */
    void republish_mark_(generation_t published_now) noexcept {
        // The watermark was read first, then the buckets: a reader joining after that read draws at
        // or above it.
        generation_t oldest_needed = published_now;
        bucket_word_t const opened = read_(head_);
        for (std::size_t bucket = 0; bucket != buckets_k; ++bucket) {
            bucket_snapshots_t const observed {read_(snapshots_[bucket * bucket_stride_k].bits)};
            if (observed.open_snapshots() == 0) continue;
            if (generation_t const floor = read_(floors_[bucket]); floor < oldest_needed) oldest_needed = floor;
        }
        raise_(low_water_mark_, oldest_needed);
        // Against what is published, never against what is needed: a head bucket holding the least floor
        // equals the mark by construction, so comparing those two leaves the head where it is and pins
        // every later reader to a floor it has no reason to hold.
        if (read_(floors_[bucket_of_(opened)]) < published_now) open_next_bucket_(opened, published_now);
    }

    /** Gives one reader's membership back, which only @c snapshot_claim_t is allowed to do. */
    void retire_snapshot_(snapshot_claim_t &claim) noexcept {
        assert(claim.order_ == this && "a claim retires into the order that recorded it, or its bucket never drains");
        bucket_word_t before {};
        if constexpr (sharing_ == order_sharing_t::solitary_k)
            before = snapshots_[claim.bucket_ * bucket_stride_k].bits--;
        else
            // Released, and every scan above acquires: whoever sees a bucket drain sees every claim its
            // members made first, so a snapshot adopted from one cannot be missed by the mark that follows.
            before = atomic_reference_<bucket_word_t>(snapshots_[claim.bucket_ * bucket_stride_k].bits)
                         .fetch_sub(1, memory_order_release_k);
        // Only a bucket that just drained can raise the mark, so the scan is spent on that departure alone.
        if (bucket_snapshots_t {before}.open_snapshots() == 1) republish_mark_(read_newest_(published_stamp_));
    }

  public:
    constexpr basic_commit_order() noexcept = default;
    basic_commit_order(basic_commit_order const &) = delete;
    basic_commit_order &operator=(basic_commit_order const &) = delete;

    /** Hands out the next generation, which dates a transaction rather than its visibility, and
     *  which a shard set draws once so every one of its parts keys its private versions alike. */
    generation_t next_generation() noexcept {
        if constexpr (sharing_ == order_sharing_t::solitary_k) return ++generation_;
        else return atomic_add_fetch<atomic_reference_, generation_t>(generation_, 1);
    }

    /** The newest stamp every part of which is written, which is what a fresh read answers at;
     *  acquired, so the versions it covers are visible to a reader that takes no lock. */
    [[nodiscard]] generation_t published_stamp() const noexcept {
        if constexpr (sharing_ == order_sharing_t::shared_k)
            return atomic_load<atomic_reference_>(published_stamp_, memory_order_acquire_k);
        else return published_stamp_;
    }

    /**
     *  @brief The newest stamp any commit has drawn, landed or not, which is what a reader must
     *      validate against rather than the watermark.
     *
     *  A commit in flight has already written its stamp onto its versions while the watermark still
     *  sits below it, so a validator asking whether anything moved has to compare against what was
     *  drawn. Under a shard set that overlap is ordinary rather than a corner case.
     */
    [[nodiscard]] generation_t drawn_stamp() const noexcept { return read_(commits_); }

    /**
     *  @brief Points @p claim at the newest whole stamp, giving back whatever it held first.
     *  @return The snapshot the claim now reads at.
     */
    generation_t take_snapshot(snapshot_claim_t &claim) noexcept {
        if (claim.order_) retire_snapshot_(claim);
        claim.order_ = this;
        claim.bucket_ = record_snapshot_();
        // Reading the newest is the reader's half of the pair: a mark computed after this counts the
        // member above, and one computed before it stands at or below the stamp returned.
        generation_t const seen = read_newest_(published_stamp_);
        claim.snapshot_ = seen;
        return seen;
    }

    /**
     *  @brief Points @p claim at the snapshot @p held reads, giving back what @p claim held first.
     *  @return The snapshot the claim now reads at.
     *
     *  @p held is live, so its bucket carries at least one member and cannot have been recycled,
     *  and its floor is already at or below the snapshot being shared. One more member of that same
     *  bucket therefore needs no re-read: either claim retiring leaves the other pinning retention.
     */
    generation_t share_snapshot(snapshot_claim_t &held, snapshot_claim_t &claim) noexcept {
        assert(held.order_ == this && &held != &claim && "a shared snapshot is copied from another live claim");
        if (claim.order_) retire_snapshot_(claim);
        if constexpr (sharing_ == order_sharing_t::solitary_k) ++snapshots_[held.bucket_ * bucket_stride_k].bits;
        else
            atomic_post_add<atomic_reference_>(snapshots_[held.bucket_ * bucket_stride_k].bits, bucket_word_t {1},
                                               memory_order_release_k);
        claim.order_ = this;
        claim.bucket_ = held.bucket_;
        claim.snapshot_ = held.snapshot_;
        return claim.snapshot_;
    }

    /** Draws the stamp @p node publishes under. One add: a draw never waits and never refuses. */
    void begin_commit(commit_in_flight_t &node) noexcept {
        if constexpr (sharing_ == order_sharing_t::solitary_k) node.stamp_ = ++commits_;
        // Relaxed: `commits_` is a dense counter compared by value, and it publishes nothing that a
        // `drawn_stamp` reader could depend on beyond the acquire that reader does for itself.
        else node.stamp_ = atomic_reference_<generation_t>(commits_).fetch_add(1, memory_order_relaxed_k) + 1;
        assert(node.stamp_ != std::to_underlying(commit_stamp_t::uncommitted_k) &&
               "the drawn stamp would mark every version it commits as never committed");
    }

    /** Records that every version of @p node is written, and raises the watermark over every
     *  landed stamp above it: one below the oldest commit still in flight, or all the way to the
     *  newest drawn when none is. */
    void end_commit(commit_in_flight_t &node) noexcept {
        generation_t const stamp = node.stamp_;
        if constexpr (sharing_ == order_sharing_t::solitary_k) {
            assert(stamp - published_stamp_ <= static_cast<generation_t>(window_k) &&
                   "one thread has nobody to wait for, so it lands inside the window");
            landed_parity_ ^= parity_word_t {1} << parity_bit_(stamp);
            generation_t const seen = published_stamp_;
            generation_t const run = landed_run_(landed_parity_, seen);
            if (run == 0) return;
            published_stamp_ = seen + run;
            republish_mark_(seen + run);
            return;
        }
        else {
            atomic_reference_<generation_t> published(published_stamp_);

            // A stamp a lap below shares this bit, and flipping it before the watermark is within a
            // window would read as that stamp landing. Waited here rather than at the draw, so the
            // write already happened during the overlap rather than after it.
            for (generation_t seen = published.load(memory_order_acquire_k);
                 stamp - seen > static_cast<generation_t>(window_k); seen = published.load(memory_order_acquire_k))
                waiting_.wait_until_changed(&published_stamp_, seen);

            parity_word_t const bit = parity_word_t {1} << parity_bit_(stamp);
            parity_word_t const landed =
                atomic_reference_<parity_word_t>(landed_parity_).fetch_xor(bit, memory_order_acq_rel_k) ^ bit;

            // Loaded after the flip: a watermark older than the word only shortens the run.
            generation_t const seen = published.load(memory_order_acquire_k);
            // The watermark passed this stamp since the word was read, so its bits are a lap stale.
            if (seen >= stamp) return;
            generation_t const run = landed_run_(landed, seen);
            if (run == 0) return;
            if (atomic_fetch_max<atomic_reference_>(published_stamp_, seen + run, memory_order_acq_rel_k) >= seen + run)
                return;
            // A store wakes nobody, so anyone parked in `await_published` or in the wait above sleeps through
            // the very publication it waits for unless the wake goes out here.
            waiting_.notify_waiters(&published_stamp_);
            republish_mark_(seen + run);
        }
    }

    /**
     *  @brief Waits until the watermark covers @p stamp, so a committer may read what it wrote.
     *  @warning Blocks on another thread's publication, so no store lock may be held across it.
     */
    void await_published(commit_stamp_t stamp) noexcept {
        generation_t const wanted = static_cast<generation_t>(stamp);
        if constexpr (sharing_ == order_sharing_t::solitary_k) {
            assert(published_stamp_ >= wanted && "one thread publishes before it waits, so a wait is a deadlock");
            return;
        }
        else {
            atomic_reference_<generation_t> published(published_stamp_);
            for (generation_t seen = published.load(memory_order_acquire_k); seen < wanted;
                 seen = published.load(memory_order_acquire_k))
                waiting_.wait_until_changed(&published_stamp_, seen);
        }
    }

    /** The oldest snapshot any reader can still name, so everything older is unreachable. Raised
     *  whenever a bucket drains or the watermark moves, and a stale read is a lower mark. */
    [[nodiscard]] generation_t low_water_mark() const noexcept { return read_(low_water_mark_); }

    /** How many readers currently hold a snapshot, summed over the buckets. */
    [[nodiscard]] std::size_t open_snapshots() const noexcept {
        std::size_t counted = 0;
        for (std::size_t bucket = 0; bucket != buckets_k; ++bucket)
            counted += bucket_snapshots_t {read_(snapshots_[bucket * bucket_stride_k].bits)}.open_snapshots();
        return counted;
    }

    /**
     *  @brief Restarts an order nothing has drawn from yet at @p published, so the stamps this
     *      process draws continue above every stamp an earlier one made durable.
     *
     *  Both counters, the watermark, the low-water mark and every bucket's floor start at
     *  @p published, so the next reader is answered there and the next commit draws above it.
     *
     *  A refusal changes nothing.
     *
     *  @warning Ordered against no other call, so it runs before a second thread can reach this
     *      order at all.
     *
     *  @par Statuses:
     *  - @c invalid_argument_k @p published is negative or leaves no stamp to draw.
     *  - @c operation_not_permitted_k A generation or stamp was drawn here, or a snapshot is open.
     */
    status_t resume(generation_t published) noexcept {
        if (published < 0 || published >= latest_snapshot_k) return invalid_argument_k;
        if (read_(generation_) != 0 || read_(commits_) != 0 || read_(published_stamp_) != 0 || open_snapshots() != 0)
            return operation_not_permitted_k;
        write_(generation_, published);
        write_(commits_, published);
        write_(published_stamp_, published);
        write_(low_water_mark_, published);
        write_(landed_parity_, parity_through_(published));
        for (generation_t &floor : floors_) write_(floor, published);
        return success_k;
    }

    /** Takes over @p other's stamps, for a store that is being moved and has nothing open or in
     *  flight. */
    void adopt(basic_commit_order const &other) noexcept {
        assert(open_snapshots() == 0 && other.open_snapshots() == 0 && "a claim names the order it was drawn from");
        assert(read_(other.commits_) == read_(other.published_stamp_) &&
               "a commit in flight names the word it lands in");
        write_(generation_, read_(other.generation_));
        write_(commits_, read_(other.commits_));
        write_(published_stamp_, read_(other.published_stamp_));
        write_(low_water_mark_, read_(other.low_water_mark_));
        write_(landed_parity_, parity_through_(read_(other.published_stamp_)));
    }
};

/** The order several threads or several stores share, sized for sixteen commits in flight. */
using commit_order_t = basic_commit_order<>;

/** The order a store nobody shares builds for itself: one commit in flight, no atomics, no padding.
 *  Two floors rather than one, because the head rotates into the other and a single bucket has
 *  nowhere to go. */
using solitary_commit_order_t = basic_commit_order<1, 2, order_sharing_t::solitary_k>;

#pragma endregion Commit Order

#pragma endregion Transaction Group

#pragma region Set Algebra

/** Which members of the two sides a walk keeps. */
enum class algebra_t : std::uint8_t {
    union_k,
    intersection_k,
    difference_k,
    symmetric_difference_k,
};

/** Whether the side being walked is the only one holding a member, or both are. */
enum class membership_t : bool { on_one_side_k, on_both_sides_k };

/** Whether a member of the first side, at @p membership, is kept by @c algebra_. */
template <algebra_t algebra_>
[[nodiscard]] constexpr bool algebra_keeps_first(membership_t membership) noexcept {
    if constexpr (algebra_ == algebra_t::union_k) return true;
    else if constexpr (algebra_ == algebra_t::intersection_k) return membership == membership_t::on_both_sides_k;
    else return membership == membership_t::on_one_side_k;
}

/** Whether @c algebra_ needs the second side walked as well as the first. Only the two that can
 *  keep a member the first side never saw. */
template <algebra_t algebra_>
[[nodiscard]] constexpr bool algebra_walks_both() noexcept {
    return algebra_ == algebra_t::union_k || algebra_ == algebra_t::symmetric_difference_k;
}

/**
 *  @brief Whether a member of the second side is kept, which needs no algebra to answer.
 *
 *  The second side is walked only to pick up what the first never had, so both algebras that reach
 *  it keep the same members - anything already shared was handed over by the first sweep.
 */
[[nodiscard]] constexpr bool algebra_keeps_second(membership_t membership) noexcept {
    return membership == membership_t::on_one_side_k;
}

/** How many members a crossed walk carries out of one side before it puts that side down. The only
 *  memory such a walk holds, on its own stack; a larger chunk re-seeds the walk fewer times and
 *  costs that much more of it. */
inline constexpr std::size_t algebra_chunk_k = 512;

/** Whether a side hands out a read transaction whose ordered walk resumes from a key it saw. A side
 *  that does need not be held while the other is taken, which is what two crossing comparisons need
 *  in order not to wedge on a writer queued between them. */
template <typename side_type_>
concept a_side_resuming_from_a_key = requires(side_type_ &side, typename side_type_::transaction_t const &reading,
                                              typename side_type_::identifier_t const &key, no_op_t callback) {
    typename side_type_::value_t;
    side.transaction();
    reading.smallest(callback, callback);
    reading.range_from(key, callback);
    reading.contains(key);
    requires std::is_nothrow_default_constructible_v<typename side_type_::value_t>;
};

/** Hands @p visitor every member of @p chunk with whether @p probing holds it too, answering
 *  @c halt_k where the visitor settled the answer. */
template <typename member_type_, typename probing_type_, typename visitor_type_>
expected<walk_control_t> visit_chunk_(probing_type_ &probing, std::span<member_type_ const> chunk,
                                      visitor_type_ &visitor) noexcept {
    for (member_type_ const &member : chunk) {
        auto const [shared, shared_status] = probing.contains(mapping_key_or_itself<member_type_>(member));
        if (failed(shared_status)) return shared_status;
        membership_t const membership = shared ? membership_t::on_both_sides_k : membership_t::on_one_side_k;
        if (visitor(member, membership) == walk_control_t::halt_k) return walk_control_t::halt_k;
    }
    return walk_control_t::resume_k;
}

/**
 *  @brief Hands @p visitor every member of @p walked with whether @p probing holds it too, stopping
 *      where the visitor calls the answer settled.
 *
 *  A pair that resumes from a key is read through one read transaction each, @p walked a chunk at a
 *  time, and neither side is held while the other is taken. A pair that does not - an unordered
 *  store, or a transaction a caller opened - probes @p probing from inside the walk of @p walked,
 *  so two crossing comparisons can wedge there.
 *
 *  @note A chunked side shows one instant for the whole comparison from @c snapshot_k up, and a
 *      chunk boundary is a point it may move at below that. From @c serializable_k up every probe
 *      is recorded, so the probing side's read set grows with the walked side.
 */
template <typename walked_type_, typename probing_type_, typename visitor_type_>
status_t compare_crossed_(walked_type_ &walked, probing_type_ &probing, visitor_type_ &&visitor) noexcept {

    if constexpr (a_side_resuming_from_a_key<walked_type_> && a_side_resuming_from_a_key<probing_type_>) {
        using member_t = typename walked_type_::value_t;
        auto reading_walked = walked.transaction();
        if (!reading_walked) return reading_walked.status();
        auto reading_probing = probing.transaction();
        if (!reading_probing) return reading_probing.status();

        member_t chunk[algebra_chunk_k] {};
        member_t resume {};
        member_t next_resume {};
        status_t copied = success_k;
        auto take = [&](member_t &target, member_t const &member) noexcept {
            auto [duplicate, copy_status] = copy_safely(member);
            if (failed(copy_status)) return void(copied = copy_status);
            target = std::move(duplicate);
        };

        // The walk needs a key to start from and no level names a floor, so the smallest member is one.
        status_t const seeded =
            reading_walked->smallest([&](member_t const &member) noexcept { take(resume, member); }, no_op_t {});
        if (failed(seeded)) return seeded;
        if (failed(copied)) return copied;

        for (;;) {
            std::size_t seen = 0;
            auto collect = [&](member_t const &member) noexcept -> walk_control_t {
                if (seen > algebra_chunk_k || failed(copied)) return walk_control_t::halt_k;
                take(seen == algebra_chunk_k ? next_resume : chunk[seen], member);
                ++seen;
                return seen > algebra_chunk_k ? walk_control_t::halt_k : walk_control_t::resume_k;
            };
            status_t const swept = reading_walked->range_from(mapping_key_or_itself<member_t>(resume), collect);
            if (failed(swept)) return swept;
            if (failed(copied)) return copied;

            std::size_t const filled = seen < algebra_chunk_k ? seen : algebra_chunk_k;
            auto const [control, visit_status] =
                visit_chunk_(*reading_probing, std::span<member_t const>(chunk, filled), visitor);
            if (failed(visit_status)) return visit_status;
            if (control == walk_control_t::halt_k || seen <= algebra_chunk_k) return success_k;
            resume = std::move(next_resume);
        }
    }
    else {
        status_t probed = success_k;
        status_t const swept = walked.for_each([&](auto const &member) noexcept -> walk_control_t {
            auto const [shared, shared_status] = probing.contains(member);
            if (failed(shared_status)) {
                probed = shared_status;
                return walk_control_t::halt_k;
            }
            membership_t const membership = shared ? membership_t::on_both_sides_k : membership_t::on_one_side_k;
            return visitor(member, membership);
        });
        if (failed(swept)) return swept;
        return probed;
    }
}

/**
 *  @brief Hands @p callback every member of @c algebra_ over @p first and @p second.
 *
 *  @warning The two sides keep separate orders, so the pair is never one stamp, however read.
 *
 *  Each side is read through a read transaction opened here, which fixes what that side shows from
 *  @c snapshot_k up; pass transactions to choose the instants yourself, at the cost of the nested
 *  walk @c compare_crossed_ falls back to.
 */
template <algebra_t algebra_, typename first_type_, typename second_type_, typename callback_type_ = no_op_t>
status_t walk_algebra(first_type_ &first, second_type_ &second, callback_type_ &&callback) noexcept {

    auto sweep = [&](auto &side, auto &other, auto keeps) noexcept {
        return compare_crossed_(side, other, [&](auto const &member, membership_t membership) noexcept {
            if (keeps(membership)) callback(member);
            return walk_control_t::resume_k;
        });
    };

    status_t swept = sweep(first, second,
                           [](membership_t membership) noexcept { return algebra_keeps_first<algebra_>(membership); });
    if (failed(swept)) return swept;

    if constexpr (algebra_walks_both<algebra_>()) {
        swept = sweep(second, first, [](membership_t membership) noexcept { return algebra_keeps_second(membership); });
        if (failed(swept)) return swept;
    }
    return success_k;
}

/**
 *  @brief Whether every member of @p first is also in @p second. Settled at the first member
 *      @p second lacks, and the walk of @p first stops there.
 *
 *  A side with more members than the other cannot be contained in it, which is the whole answer
 *  without a walk. Both counts are read before either side is touched, so the pair is a decision
 *  about the sizes at one moment, not a size from one moment weighed against a walk from another.
 */
template <typename first_type_, typename second_type_>
expected<bool> is_subset(first_type_ &first, second_type_ &second) noexcept {
    // One side contains itself, and the unordered walk below would probe the lock it already holds.
    if constexpr (std::is_same_v<first_type_, second_type_>)
        if (&first == &second) return true;
    if (first.size() > second.size()) return false;
    bool subset = true;
    status_t const compared = compare_crossed_(first, second, [&](auto const &, membership_t membership) noexcept {
        subset = membership == membership_t::on_both_sides_k;
        return subset ? walk_control_t::resume_k : walk_control_t::halt_k;
    });
    if (failed(compared)) return compared;
    return subset;
}

/** Walks @p first probing @p second, settling at the first member they share. */
template <typename first_type_, typename second_type_>
expected<bool> is_disjoint_walking_(first_type_ &first, second_type_ &second) noexcept {
    bool disjoint = true;
    status_t const compared = compare_crossed_(first, second, [&](auto const &, membership_t membership) noexcept {
        disjoint = membership == membership_t::on_one_side_k;
        return disjoint ? walk_control_t::resume_k : walk_control_t::halt_k;
    });
    if (failed(compared)) return compared;
    return disjoint;
}

/**
 *  @brief Whether the two sides share no member, on the same terms as @c is_subset.
 *
 *  Sharing is symmetric, so the walk takes the smaller side and probes the larger.
 */
template <typename first_type_, typename second_type_>
expected<bool> is_disjoint(first_type_ &first, second_type_ &second) noexcept {
    if constexpr (std::is_same_v<first_type_, second_type_>) {
        // Self against self shares every member it has, and the unordered walk below would probe the
        // lock it already holds.
        if (&first == &second) return first.size() == 0;
        // Decided once rather than by calling back the other way round, which two racing sizes could
        // keep bouncing, and which would demand the reverse instantiation of an asymmetric pair.
        if (first.size() > second.size()) return is_disjoint_walking_(second, first);
    }
    return is_disjoint_walking_(first, second);
}

#pragma endregion Set Algebra

} // namespace ashvardanian::smashtable

#pragma region Structured Bindings

namespace std {

/** What <tt>auto [value, status] = ...</tt> looks up. The members live in a @c union, so the compiler
 *  cannot decompose the class itself and the tuple protocol is the only route. */
template <typename value_type_>
struct tuple_size<::ashvardanian::smashtable::expected<value_type_>> : integral_constant<size_t, 2> {};

template <typename value_type_>
struct tuple_element<0, ::ashvardanian::smashtable::expected<value_type_>> {
    using type = value_type_;
};

template <typename value_type_>
struct tuple_element<1, ::ashvardanian::smashtable::expected<value_type_>> {
    using type = ::ashvardanian::smashtable::status_t;
};

} // namespace std

#pragma endregion Structured Bindings
