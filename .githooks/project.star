# SmashTable's own checks, behind the settings the shared checks read.

settings(
    shared_sha256 = "8e8298b7509586725835b62c43c46aef4c13a4cbfe1938dc0e2af66836010c3e",
    project_name = "SmashTable",
    project_namespace = "ashvardanian::smashtable",
    project_include_prefix = "smashtable",
    sibling_projects = ["numkong", "stringzilla", "usearch", "forkunion", "ucall", "ustore", "uform"],
    abbreviations_refused = ["hi", "lo", "bot", "acc", "accum", "tmp", "temp", "res", "bcast", "ext", "idx", "cnt", "ptr", "buf", "len", "str", "val", "obj", "elem", "iter"],
    # Words a member access may repeat beyond the shared idioms, such as a symmetric link `rival->rival`.
    self_repeat_words_kept = [],
    # Words no library C or C++ name carries as a whole snake_case word; the Vocabulary table in CONTRIBUTING.md
    # names the word that replaces each.
    identifier_words_refused = [],
    # Hand-over words no name carries in any language, split at camelCase too: say who owns a thing and until when.
    ownership_words_refused = [],
    # Names no library record member carries, trailing underscore stripped: say what it holds and when.
    member_names_refused = [],
    # Names the word lists above let pass: spellings of the languages and libraries called, qualified as `fu::pool_t`
    # or ending in `*` for a prefix.
    identifier_words_exempt = [],
    # Patterns that start the names of the third-party APIs the code calls: no vocabulary check judges such a name, nor
    # a member of a value declared with its type.
    third_party_identifier_prefixes = ["ptr"],
    rustfmt_command = "cargo fmt",
    std_collections_baseline_paths = ["include/smashtable/reference_store.hpp"],
    # Uppercase non-cache CMake names this project publishes, and the third-party and toolchain inputs it sets.
    cmake_published_variables = [],
    cmake_third_party_variables = ["ARMV7_QEMU_CPU", "EMSCRIPTEN_SYSTEM_PROCESSOR"],
    codegen_macro_prefix = "",
    # Its macro prefix, the headers that alone read the operating-system predefines, and the predefines beyond
    # the operating systems that its identity also answers.
    macro_prefix = "SMASHTABLE",
    identity_headers = ["include/smashtable/shared.hpp"],
    platform_predefines_refused = [],
    # The helpers that replace `std::min` and `std::max`, which spell no name `<windows.h>` takes as a macro.
    minmax_helpers = "min_of or max_of from shared.hpp",
    # The one header whose helpers may call the device bit intrinsics, empty where the project has no device code.
    device_bit_helpers_path = "",
    # The libraries this one builds on, as an alternation of their macro prefixes, whose `_ARCH_` flags and GPU
    # generation targets belong to their own builds.
    library_macro_prefixes = ["FORKUNION"],
    # What a rejected owning container or string gives way to here.
    owning_replacements = "st::vector with its status verbs",
    # The short namespace alias a harness may declare, beside the full namespace and the include prefix.
    project_namespace_alias = "st",
    # The test files that are harness and own stdout, as shell patterns.
    stdout_harness_paths = ["test/harness.hpp"],
    # The directories whose C and C++ sources the three gates and the nesting limit judge.
    gated_source_directories = ["include"],
    # Test and bench units waived to include a private header or source, each explained under CONTRIBUTING's
    # "Private Surface Waivers"; adding one is a decision for review, so it lands with the include it waives.
    private_surface_tests = [],
    # The Python test files that are scaffolding, the only ones that may skip from inside a function.
    python_test_scaffolding_paths = ["test/conftest.py", "test/base.py"],
    # The GPU vendors whose `<PREFIX>_ARCH_<VENDOR>_` switches one unit may carry together, empty without GPU code.
    gpu_vendor_switches = ["CUDA", "ROCM", "METAL"],
    # The files a `Release: vX.Y.Z` commit must carry the version in, checked site by site by commit-msg.
    release_sites = [
        {"kind": "equals", "path": "VERSION", "text": "{version}"},
        {"kind": "line", "path": "Cargo.toml", "text": "version = \"{version}\""},
        {"kind": "contains", "path": "python/module.cpp", "text": "\"__version__\", \"{version}\""},
        {"kind": "matches", "path": "CMakeLists.txt", "pattern": "^\\s+VERSION {core_pattern}$"},
        {"kind": "line", "path": "include/smashtable/shared.hpp", "text": "#define SMASHTABLE_VERSION_MAJOR {major}", "label": "include/smashtable/shared.hpp:MAJOR"},
        {"kind": "line", "path": "include/smashtable/shared.hpp", "text": "#define SMASHTABLE_VERSION_MINOR {minor}", "label": "include/smashtable/shared.hpp:MINOR"},
        {"kind": "line", "path": "include/smashtable/shared.hpp", "text": "#define SMASHTABLE_VERSION_PATCH {patch}", "label": "include/smashtable/shared.hpp:PATCH"},
    ],
    # Paths no check judges: the selftest carries one violation per check by design.
    judging_exempt = [".githooks/selftest", ".githooks/*.star"],
)

# region SmashTable Rules

COMMENT_OPENER = r"^\s*(\*|/\*|//)"

check("binding_owns_no_containers", paths = ["python/*.cpp", "python/*.hpp"], view = "raw", unless = ["comment"],
      patterns = {"container": r"std::(array|shared_mutex|mutex|condition_variable|atomic|thread|lock_guard|unique_lock)\b", "comment": COMMENT_OPENER},
      message = "{path} is in the Python binding and reaches for std::array or a synchronization primitive.\n" +
                "The binding forwards and repackages what the C++ layer does - it invents no logic and no locking\n" +
                "of its own. A buffer here usually means the store is missing a surface: ask for it in include/\n" +
                "instead. For a sequence the binding genuinely owns, use basic_vector, whose failures are statuses:")
example(rejects = "binding_owns_no_containers", path = "python/probe.cpp", text = source_file("python/probe.cpp", r"""static inline void probe() { std::mutex guard; }
"""))

check("library_headers_stay_light", paths = ["include/smashtable/*.hpp"], view = "raw",
      patterns = {"heavy": r"^\s*#\s*include\s*<(iterator|algorithm|functional|ranges|string)>"},
      message = "{path} includes a standard header the library keeps out of include/ - iteration takes the\n" +
                "a_readable_iterator family, advance_iterator and distance_between from shared.hpp instead of <iterator>:")
example(rejects = "library_headers_stay_light", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""#include <iterator>
"""))
example(accepts = "std_collections_absent", path = "include/smashtable/reference_store.hpp", text = source_file("include/smashtable/reference_store.hpp", r"""#include <vector>
"""))

CPP_SOURCES = ["*.h", "*.hpp", "*.cpp", "*.cc", "*.cu", "*.cuh"]

check("lambda_not_invoked_where_it_closes", paths = CPP_SOURCES, view = "raw", unless = ["comment"],
      patterns = {"invoked": r"(^|[^{])\}\(\)", "comment": COMMENT_OPENER},
      message = "{path} invokes a lambda where it closes - name the function it stands in for:")
example(rejects = "lambda_not_invoked_where_it_closes", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""inline int probe() { return [] { return 1; }(); }
"""))

def _allocation_through_allocator(c):
    allocations = []
    for number, line in {hit.line: hit.text for hit in c.hits("keyword")}.items():
        if c.has("comment", number) or c.has("primitive", number):
            continue
        line = re.sub(r"/\*.*\*/", "", re.sub(r"\"[^\"]*\"", "", line))
        line = re.sub(r"//.*$", "", line, 1)
        if re.search(r"::operator\s+(new|delete)|new\s*\(\s*std::nothrow|new\s+[A-Za-z_]|(^|[^_A-Za-z0-9])delete\s*(\[\s*\])?\s+[A-Za-z_]", line):
            allocations.append("+" + line)
    if not allocations:
        return []
    return [c.deny(allocations, "%s allocates with a bare new or delete - route it through the container's allocator.\n" % c.path() +
                                "Placement new into allocator-provided storage is fine; owning allocation is not:")]

check("allocation_through_allocator", _allocation_through_allocator, paths = CPP_SOURCES, view = "raw", unless = ["comment", "primitive"],
      patterns = {"keyword": "new|delete", "comment": COMMENT_OPENER, "primitive": r"//\s*allocator primitive\s*$"})
example(rejects = "allocation_through_allocator", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""inline void probe() { auto *node = new node_t; }
"""))
example(accepts = "allocation_through_allocator", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""/** Constructs into storage the allocator already handed over, returning the new value. */
inline void probe(void *storage) { new (storage) node_t {}; }
"""))

def _closed_sets_use_variants(c):
    dispatch = []
    for line in {hit.line: hit.text for hit in c.hits("keyword")}.values():
        line = re.sub(r"\"[^\"]*\"", "", re.sub(r"/\*.*\*/", "", line))
        line = re.sub(r"^\s*\*.*$", "", re.sub(r"//.*$", "", line, 1), 1)
        line = re.sub(r"/\*.*$", "", line, 1)
        if re.search(r"\b(virtual|override)\b|(struct|class)\s+[A-Za-z_][A-Za-z_0-9]*\s+final\b|\)\s*((const|noexcept)\s*)*final\b", line):
            dispatch.append("+" + line)
    if not dispatch:
        return []
    return [c.deny(dispatch, "%s uses runtime polymorphism - the alternatives here are a closed set, so hold them in a\n" % c.path() +
                             "std::variant and dispatch with std::visit, which costs a switch rather than a vtable:")]

check("closed_sets_use_variants", _closed_sets_use_variants, paths = CPP_SOURCES, view = "raw", patterns = {"keyword": "virtual|override|final"})
example(rejects = "closed_sets_use_variants", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""struct probe_t {
    virtual int value() const;
};
"""))

STATVFS_FLAGS = r"ST_(RDONLY|NOSUID|NODEV|NOEXEC|SYNCHRONOUS|MANDLOCK|WRITE|APPEND|IMMUTABLE|NOATIME|NODIRATIME|RELATIME|NOSYMFOLLOW)[^A-Za-z0-9_]"

def _macro_spellings_current(c):
    shortened = [hit.line for hit in c.hits("shortened")
                 if re.search(r"(^|[^A-Za-z0-9_])ST_[A-Z0-9]", re.sub(STATVFS_FLAGS, "", hit.text + " "))]
    if not shortened:
        return []
    return [c.deny(shortened, "%s spells an all-caps name with ST_; write SMASHTABLE_ in full:" % c.path())]

check("macro_spellings_current", _macro_spellings_current, paths = CPP_SOURCES, view = "raw", patterns = {"shortened": "ST_[A-Z0-9]"})
example(rejects = "macro_spellings_current", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""inline constexpr bool probe_k = ST_TARGET_NEON;
"""))
example(accepts = "macro_spellings_current", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""inline constexpr bool probe_k = SMASHTABLE_TARGET_NEON;
inline constexpr unsigned long read_only_k = ST_RDONLY;
"""))

check("verification_cites_symbols", paths = ["verification/*"], view = "raw", patterns = {"pinned": r"[A-Za-z0-9_]\.[A-Za-z]+:[0-9]"},
      message = "{path} pins a citation to a line number, which drifts with every edit above it;\n" +
                "            cite the symbol and its file instead, as `drain_claim` in `types.hpp`:")
example(rejects = "verification_cites_symbols", path = "verification/README.md", text = r"""The cursors are published in `types.hpp:2281-2292`, before the dispatch.
""")
example(accepts = "verification_cites_symbols", path = "verification/README.md", text = r"""The cursors are published in `invoke_for_n_dynamic::reset_slices_` in `types.hpp`, before the dispatch.
""")

check("call_chained_subscript", paths = CPP_SOURCES, unless = ["dereferenced"],
      patterns = {"chained": r"[A-Za-z0-9_>]\([^()]*\)\[", "dereferenced": r"\([*&][A-Za-z0-9_]*\)\["},
      message = "{path} subscripts a call result; write matrix(row, column) or results[index],\n" +
                "            never results.data()[index]:")
example(rejects = "call_chained_subscript", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""inline int probe(matrix_t matrix) { return matrix.row(0)[1]; }
"""))
example(accepts = "call_chained_subscript", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""inline int probe(matrix_t matrix, int *owner, int const(*rows)[4]) { return matrix(0, 1) + (*owner)[1] + rows[0][1]; }
"""))

check("call_value_unwrap", paths = CPP_SOURCES, patterns = {"unwrap": r"\)\.value\b([^(]|$)"},
      message = "{path} unwraps a call result with .value; bind it as auto [value, status] = call(...),\n" +
                "            and check the status:")
example(rejects = "call_value_unwrap", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""inline int probe(text_t text) { return parse(text).value; }
"""))
example(accepts = "call_value_unwrap", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""inline int probe(text_t text) { auto [value, status] = parse(text); static_assert(std::is_same_v<int, int> && std::is_integral<int>::value, "The parsed value stays an int, so callers read it as one"); return value; }
"""))

check("expected_local_binding", paths = CPP_SOURCES, unless = ["statement"],
      patterns = {"binding": r"^\s*([A-Za-z_]+::)?expected<[^()]*>(\s+const)?\s+[A-Za-z_][A-Za-z0-9_]*\s*(=|\{)\s*[A-Za-z_]",
                  "statement": r"^\s*(return|using|typedef|template)\b"},
      message = "{path} declares an expected<…> local; bind it as auto [value, status] = call(...):")
example(rejects = "expected_local_binding", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""    util::expected<matrix_t> made = matrix_t::make(2, 3);
"""))
example(rejects = "expected_local_binding", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""    expected<refine_report_t> const healed = heal_(shard_plans_);
"""))
example(rejects = "expected_local_binding", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""    sz::expected<text_t> joined {text_t::make("a")};
"""))
example(accepts = "expected_local_binding", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""    auto [matrix, status] = matrix_t::make(2, 3);
"""))
example(accepts = "expected_local_binding", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""expected<index_t> make(config_t const &config) noexcept;
"""))
example(accepts = "expected_local_binding", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""    expected<cursor_t> cursor_init(std::span<key_t const> starts = {}) const noexcept;
"""))
example(accepts = "expected_local_binding", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""    expected<index_t> built {};
    expected<index_t> assigned = {};
"""))
example(accepts = "expected_local_binding", path = "include/smashtable/probe.hpp", text = source_file("include/smashtable/probe.hpp", r"""    expected<response_t> response {{}, status_t {status_code_t::would_block_k}};
"""))

def _verification_harness_matches_forkunion(c):
    named = c.tool(["printenv", "SMASHTABLE_HARNESS_SOURCE"])
    source = named[1].removesuffix("\n") if named and named[0] == 0 else ""
    if source == "":
        return []
    verdicts = []
    for harness_file in ["check.sh", "genmc.hpp", "weak_memory.pml", "monitor_wait.pml"]:
        ours = c.read("worktree", "verification/" + harness_file)
        theirs = c.read("worktree", source + "/verification/" + harness_file)
        if ours == None or theirs == None or ours != theirs:
            verdicts.append(c.deny(["verification/" + harness_file],
                                   "differs from ForkUnion's verification/%s; copy the original byte for byte:" % harness_file))
    return verdicts

check("verification_harness_matches_forkunion", _verification_harness_matches_forkunion, trigger = "tree")
example(accepts = "verification_harness_matches_forkunion", path = "verification/check.sh", text = r"""echo "differs from ForkUnion's runner"
""")

example(rejects = "test_bodies_quiet", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void probe_kit() { print_line(stdout, "  serial kit: running"); }
"""))
example(rejects = "test_bodies_quiet", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void probe_kit() { std::printf("checked\n"); }
"""))
example(accepts = "test_bodies_quiet", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""/* A passing body never calls printf() or print_line(stdout, ...). */
void probe_kit() { print_line(stderr, "probe failed"); }

int main() {
    print_line(stdout, "- CUDA: no device");
    return 0;
}
"""))
example(accepts = "test_bodies_quiet", path = "test/harness.hpp", text = source_file("test/harness.hpp", r"""namespace ashvardanian::smashtable::test {
inline void probe_kit() { print_line(stdout, "- Compiled for: serial"); }
} // namespace ashvardanian::smashtable::test
"""))

def _release_files(version, stale = None):
    """Every version site a release stamps at one version, with `stale` as `[path, old, new]` replacing one site's text."""
    major, minor, patch = version.split("-")[0].split(".")
    files = {
        "VERSION": version + "\n",
        "Cargo.toml": "[package]\nname = \"smashtable\"\nversion = \"%s\"\n" % version,
        "python/module.cpp": "PyModule_AddStringConstant(module, \"__version__\", \"%s\");\n" % version,
        "CMakeLists.txt": "project(\n    smashtable\n    VERSION %s\n)\n" % version.split("-")[0],
        "include/smashtable/shared.hpp": "#define SMASHTABLE_VERSION_MAJOR %s\n#define SMASHTABLE_VERSION_MINOR %s\n#define SMASHTABLE_VERSION_PATCH %s\n" % (major, minor, patch),
    }
    if stale:
        files[stale[0]] = files[stale[0]].replace(stale[1], stale[2], 1)
    return files

example(accepts = "message_release", files = _release_files("1.1.0-rc.2"), message = "Release: v1.1.0-rc.2\n")
example(rejects = "message_release", files = _release_files("1.1.0-rc.2", ["python/module.cpp", "1.1.0-rc.2", "1.1.0-rc.1"]), message = "Release: v1.1.0-rc.2\n")
example(rejects = "message_release", files = _release_files("1.1.0", ["include/smashtable/shared.hpp", "MINOR 1", "MINOR 0"]), message = "Release: v1.1.0\n")
example(rejects = "message_subject", files = _release_files("1.1.0"), message = "Make: Bump the version\n")

# endregion SmashTable Rules
