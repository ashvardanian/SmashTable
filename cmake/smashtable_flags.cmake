# Sanitizers, and the warning flags SmashTable's own targets take through `smashtable_warnings`.

# Compiler warnings for tests/examples
add_library(smashtable_warnings INTERFACE)

option(SMASHTABLE_WERROR "Treat compiler warnings as errors" OFF)

if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    # GCC warns about the `#pragma region` markers Clang and GCC both ignore. `-Wshadow` is not here:
    # the two compilers disagree about what it means, and GCC counts a constructor parameter named after
    # the member it initializes, which is the idiom rather than a defect.
    target_compile_options(
        smashtable_warnings INTERFACE -Wall -Wextra -pedantic -Wundef -Wno-unknown-pragmas
                                      $<$<CXX_COMPILER_ID:Clang,AppleClang>:-Wdocumentation>
    )
    if (SMASHTABLE_WERROR)
        target_compile_options(smashtable_warnings INTERFACE -Werror)
    endif ()
elseif (MSVC)
    # Without this branch MSVC compiles at its default warning level and `SMASHTABLE_WERROR` silently does nothing.
    # The conformance switches MSVC leaves off by default, which every other supported compiler behaves as.
    target_compile_options(
        smashtable_warnings INTERFACE /W4 /permissive- /Zc:preprocessor /Zc:__cplusplus /utf-8 /bigobj
    )
    # C4324 fires on the over-alignment the alignment tests ask for on purpose. C4702 judges reachability per
    # instantiation after inlining, so the dead arm of an `if constexpr` and the `return` past a test callback
    # that asserts it can never fire both trip it; GCC and Clang judge the template and say nothing.
    # C4456-C4459 are the shadowing family, left off here for the same reason `-Wshadow` is left off above.
    target_compile_options(smashtable_warnings INTERFACE /wd4324 /wd4702 /wd4456 /wd4457 /wd4458 /wd4459)
    if (SMASHTABLE_WERROR)
        target_compile_options(smashtable_warnings INTERFACE /WX)
    endif ()
endif ()

if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(smashtable_warnings INTERFACE -fmax-errors=1)
elseif (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(smashtable_warnings INTERFACE -ferror-limit=1)
endif ()

# Sanitizers instrument every target this directory builds, and never a parent project's own targets.
set(SMASHTABLE_BUILD_SANITIZERS
    "off"
    CACHE STRING "Sanitizers for SmashTable's own targets: off, address with undefined, or thread"
)
set_property(CACHE SMASHTABLE_BUILD_SANITIZERS PROPERTY STRINGS off address thread)
if (SMASHTABLE_BUILD_SANITIZERS STREQUAL "address" AND MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/fsanitize=address>")
elseif (SMASHTABLE_BUILD_SANITIZERS STREQUAL "address")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer>")
    add_link_options("$<$<LINK_LANGUAGE:CXX>:-fsanitize=address,undefined>")
elseif (SMASHTABLE_BUILD_SANITIZERS STREQUAL "thread" AND NOT MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=thread;-fno-omit-frame-pointer>")
    add_link_options("$<$<LINK_LANGUAGE:CXX>:-fsanitize=thread>")
elseif (NOT SMASHTABLE_BUILD_SANITIZERS STREQUAL "off")
    message(FATAL_ERROR "SMASHTABLE_BUILD_SANITIZERS is off, address or thread, the last with Clang or GCC, "
                        "not '${SMASHTABLE_BUILD_SANITIZERS}'"
    )
endif ()

# A WebAssembly module validates whole, so its one SIMD capability reaches every unit, and `shared.hpp` reads it back.
# Elsewhere an ISA level like `x86-64-v3`, `native` or a CPU name like `graniterapids` tunes SmashTable's own C++ units.
# AArch64 names CPUs through `-mcpu`, as `-march` takes only architecture versions, and Power compilers have no `-march`.
set(SMASHTABLE_MARCH
    ""
    CACHE STRING "The CPU of SmashTable's own targets: serial, v128, v128relaxed, an ISA level, native or a CPU name"
)
if (SMASHTABLE_MARCH STREQUAL "v128relaxed")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-msimd128;-mrelaxed-simd>")
elseif (SMASHTABLE_MARCH STREQUAL "v128")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-msimd128>")
elseif (NOT SMASHTABLE_MARCH OR SMASHTABLE_MARCH STREQUAL "serial")
    # The target's own floor.
elseif (CMAKE_SYSTEM_NAME MATCHES "^(Emscripten|WASI)$")
    message(FATAL_ERROR "SMASHTABLE_MARCH on WebAssembly is serial, v128 or v128relaxed, not '${SMASHTABLE_MARCH}'")
elseif (MSVC)
    message(FATAL_ERROR "MSVC takes no SMASHTABLE_MARCH; pass an /arch: value through the command line instead of "
                        "'${SMASHTABLE_MARCH}'"
    )
elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|AARCH64|arm64|ARM64|ppc64|ppc64le|powerpc64|powerpc64le)$")
    target_compile_options(smashtable_warnings INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:-mcpu=${SMASHTABLE_MARCH}>")
else ()
    target_compile_options(smashtable_warnings INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:-march=${SMASHTABLE_MARCH}>")
endif ()

# The WASI SDK's default C++ runtime lacks exceptions, so every C++ unit compiles without them.
if (CMAKE_SYSTEM_NAME STREQUAL "WASI")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>")
endif ()

# Release builds name no build paths, and NVCC hands the map to its host compiler.
set(smashtable_path_map_ "$<IF:$<CXX_COMPILER_ID:MSVC>,/pathmap:,-ffile-prefix-map=>${PROJECT_SOURCE_DIR}=.")
add_compile_options(
    "$<$<CONFIG:Release,MinSizeRel>:$<$<COMPILE_LANGUAGE:CXX>:${smashtable_path_map_}>>"
    "$<$<CONFIG:Release,MinSizeRel>:$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${smashtable_path_map_}>>"
)

# `Check` compiles for warnings alone, with neither optimization nor debug info to wait for.
set(CMAKE_CXX_FLAGS_CHECK "-O0 -g0 -DNDEBUG")
if (MSVC AND CMAKE_BUILD_TYPE STREQUAL "Check")
    message(FATAL_ERROR "MSVC rejects the Clang levels of the Check build type; name Debug, Release, RelWithDebInfo "
                        "or MinSizeRel"
    )
endif ()
