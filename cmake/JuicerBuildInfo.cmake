cmake_minimum_required(VERSION 4.3)

set(identity_file "${build}/bundle-source.txt")
set(stamp "${build}/bundle-archive.stamp")
set(install_program "${build}/bundle-install.cmake")

# Bind the actual code and build configuration even with local edits or
# without Git metadata. The independent audit covers installed data files.
function(juicer_hash_files output)
    set(entries "")
    foreach(path IN LISTS ARGN)
        file(SHA256 "${path}" hash)
        string(APPEND entries "${hash}  ${path}\n")
    endforeach()
    string(SHA256 result "${entries}")
    set(${output} "${result}" PARENT_SCOPE)
endfunction()

if(mode STREQUAL "identify" OR mode STREQUAL "verify")
    if(mode STREQUAL "identify")
        file(COPY_FILE "${build}/cmake_install.cmake" "${install_program}" ONLY_IF_DIFFERENT)
    endif()
    file(GLOB_RECURSE sources LIST_DIRECTORIES FALSE
        "${source}/native/*" "${source}/src/*" "${source}/cmake/*" "${source}/.cargo/*"
        "${source}/third_party/*.h" "${source}/third_party/*.hpp" "${source}/third_party/*.cuh"
        "${source}/rust/*.rs" "${source}/rust/Cargo.toml")
    juicer_hash_files(inputs_hash ${sources}
        "${source}/CMakeLists.txt" "${source}/Cargo.toml" "${source}/Cargo.lock"
        "${source}/rust-toolchain.toml" "${build}/bundle-settings.txt" "${build}/bundle-inputs.tsv"
        "${build}/bundle-libraries.txt" "${install_program}")
    set(branch "unavailable")
    set(commit "unavailable")
    if(EXISTS "${source}/.git")
        execute_process(COMMAND git rev-parse --verify HEAD WORKING_DIRECTORY "${source}"
            OUTPUT_VARIABLE head OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE result)
        if(result EQUAL 0)
            set(commit "${head}")
            execute_process(COMMAND git symbolic-ref --quiet --short HEAD WORKING_DIRECTORY "${source}"
                OUTPUT_VARIABLE branch OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE result)
            if(result EQUAL 1)
                set(branch "detached")
            elseif(NOT result EQUAL 0)
                set(branch "unavailable")
            endif()
        endif()
    endif()
    set(identity "Platform: ${arch}\nProfile: ${profile}\nBranch: ${branch}\nCommit: ${commit}\nInputs SHA256: ${inputs_hash}\n")
    if(mode STREQUAL "identify")
        file(CONFIGURE OUTPUT "${identity_file}" CONTENT "@identity@" @ONLY)
        return()
    endif()
    file(READ "${identity_file}" original)
    if(NOT identity STREQUAL original)
        message(FATAL_ERROR "Production sources, settings or revision changed. Repeat the production build.")
    endif()
endif()

file(STRINGS "${build}/bundle-libraries.txt" libraries ENCODING UTF-8)
juicer_hash_files(libraries_hash ${libraries})
if(mode STREQUAL "verify")
    file(READ "${stamp}" record)
    string(FIND "${record}" "${identity}Libraries SHA256: ${libraries_hash}\n" position)
    if(NOT position EQUAL 0)
        message(FATAL_ERROR "Production record or linked libraries changed. Repeat the production build.")
    endif()
    return()
endif()
if(NOT mode STREQUAL "write")
    message(FATAL_ERROR "Unknown build information operation")
endif()
file(READ "${identity_file}" identity)
set(info "${stage}/BUILD-INFO.txt")
set(archive "${stage}/juicer-${arch}.tar.gz")
set(module "${stage}/juicer.ofx.bundle/Contents/${arch}/juicer.ofx")
set(tracked "unavailable")
if(EXISTS "${source}/.git")
    execute_process(COMMAND git --no-optional-locks status --porcelain --untracked-files=no
        WORKING_DIRECTORY "${source}" OUTPUT_VARIABLE changes RESULT_VARIABLE result)
    if(result EQUAL 0)
        if(changes STREQUAL "")
            set(tracked "clean")
        else()
            set(tracked "modified")
        endif()
    endif()
endif()
file(SHA256 "${module}" module_hash)
file(SHA256 "${archive}" archive_hash)
# The external record describes this packaging event, not the source epoch.
unset(ENV{SOURCE_DATE_EPOCH})
string(TIMESTAMP packaged "%Y-%m-%dT%H:%M:%SZ" UTC)
file(WRITE "${info}.tmp" "${identity}Libraries SHA256: ${libraries_hash}\n"
    "Tracked files: ${tracked}\nPackaged UTC: ${packaged}\n"
    "Purpose: ${purpose}\nBUILD_TESTING: ${testing}\nJUICER_BUILD_BENCHMARKS: ${benchmarks}\n"
    "Module SHA256: ${module_hash}\nArchive SHA256: ${archive_hash}\n")
# Publish the visible record last. Both outputs are required for success.
file(COPY_FILE "${info}.tmp" "${stamp}.tmp")
file(RENAME "${stamp}.tmp" "${stamp}")
file(RENAME "${info}.tmp" "${info}" RESULT published)
if(NOT published STREQUAL "0")
    file(REMOVE "${stamp}")
    message(FATAL_ERROR "Cannot publish ${info}: ${published}")
endif()
