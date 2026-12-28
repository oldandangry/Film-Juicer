cmake_minimum_required(VERSION 4.3)

set(identity_file "${build}/bundle-source.txt")
set(stamp "${build}/bundle-stage.stamp")
set(install_program "${build}/bundle-install.cmake")
set(info "${stage}/BUILD-INFO.txt")
set(archive "${stage}/juicer-${arch}.tar.gz")

# Opening a pipe would wait for a writer. A pipe has no size, so it counts as
# an empty file here.
function(juicer_hash_file output path)
    file(SIZE "${path}" size)
    if(size EQUAL 0)
        string(SHA256 hash "")
    else()
        file(SHA256 "${path}" hash)
    endif()
    set(${output} "${hash}" PARENT_SCOPE)
endfunction()

# Bind the actual code and build configuration even with local edits or
# without Git metadata. The independent audit covers installed data files.
function(juicer_hash_files output)
    set(entries "")
    foreach(path IN LISTS ARGN)
        juicer_hash_file(hash "${path}")
        string(APPEND entries "${hash}  ${path}\n")
    endforeach()
    string(SHA256 result "${entries}")
    set(${output} "${result}" PARENT_SCOPE)
endfunction()

# Bundle records and archives are never empty. Refuse a link, directory, pipe or
# empty file at one of their names before anything reads or replaces it. On
# Windows, replacing a read-only file clears the attribute that all its hard
# links share, so a stage or archive request refuses that too.
function(juicer_check_bundle_files)
    foreach(path IN LISTS ARGN)
        set(size 1)
        if(EXISTS "${path}" AND NOT IS_DIRECTORY "${path}")
            file(SIZE "${path}" size)
        endif()
        if(size EQUAL 0 OR IS_SYMLINK "${path}" OR IS_DIRECTORY "${path}")
            message(FATAL_ERROR "Not an ordinary bundle file: ${path}")
        elseif(WIN32 AND mode STREQUAL "identify" AND EXISTS "${path}" AND NOT IS_WRITABLE "${path}")
            message(FATAL_ERROR "Refusing to replace a read-only bundle file: ${path}")
        endif()
    endforeach()
endfunction()

if(mode STREQUAL "identify" OR mode STREQUAL "verify")
    juicer_check_bundle_files("${stamp}" "${identity_file}" "${install_program}"
        "${build}/bundle-inputs.tsv" "${build}/bundle-libraries.txt")
    if(mode STREQUAL "identify")
        # Every stage and archive request starts here. Refuse protected files
        # and a stage that leads elsewhere while nothing has changed.
        juicer_check_bundle_files("${info}" "${archive}")
        list(TRANSFORM directories PREPEND "${stage}/")
        foreach(directory IN ITEMS "${stage}" ${directories})
            if(IS_SYMLINK "${directory}" OR (EXISTS "${directory}" AND NOT IS_DIRECTORY "${directory}"))
                message(FATAL_ERROR "Not an ordinary stage directory: ${directory}")
            endif()
        endforeach()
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

# A temporary name may be another file's hard link. On Windows file(REMOVE)
# can clear the shared read-only attribute or silently leave a locked file.
function(juicer_remove_bundle_files)
    foreach(path IN LISTS ARGN)
        if(IS_SYMLINK "${path}" OR IS_DIRECTORY "${path}")
            message(FATAL_ERROR "Invalid bundle output path: ${path}")
        endif()
        if(WIN32 AND EXISTS "${path}" AND NOT IS_WRITABLE "${path}")
            message(FATAL_ERROR "Refusing to remove a read-only bundle output: ${path}")
        endif()
        file(REMOVE "${path}")
        if(EXISTS "${path}" OR IS_SYMLINK "${path}")
            message(FATAL_ERROR "Could not remove bundle output: ${path}")
        endif()
    endforeach()
endfunction()

if(mode STREQUAL "invalidate")
    if(NOT build OR NOT stage OR NOT arch)
        message(FATAL_ERROR "Missing build directory, stage or architecture for bundle cleanup.")
    endif()
    if(WIN32)
        # Removing a read-only file clears the attribute that Windows shares
        # between its hard links. Staging never makes such a file. Windows also
        # changes names that end in a dot or space, and a list splits at a
        # semicolon. Refuse them all while nothing has changed.
        file(GLOB_RECURSE members LIST_DIRECTORIES TRUE "${stage}/juicer.ofx.bundle/*")
        foreach(member IN LISTS members)
            if(NOT IS_ABSOLUTE "${member}" OR NOT IS_WRITABLE "${member}" OR
               member MATCHES "juicer[.]ofx[.]bundle/.*[. ](/|$)")
                message(FATAL_ERROR "Refusing to remove a read-only file or unusual name: ${member}")
            endif()
        endforeach()
    endif()
    # No record may vouch for a stage that is being replaced. An archive request
    # sets a complete last result aside to compare it with the new stage.
    if(keep_archive AND EXISTS "${stamp}" AND EXISTS "${info}" AND EXISTS "${archive}")
        juicer_remove_bundle_files("${stamp}.tmp" "${info}.tmp")
        file(RENAME "${info}" "${info}.tmp")
        file(RENAME "${stamp}" "${stamp}.tmp")
    else()
        juicer_remove_bundle_files("${stamp}" "${info}" "${archive}")
    endif()
    # CMake writes the install manifest in place, even through a link.
    juicer_remove_bundle_files("${archive}.tmp" "${build}/install_manifest.txt")
    return()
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
if(NOT mode STREQUAL "write" AND NOT mode STREQUAL "archive")
    message(FATAL_ERROR "Unknown build information operation")
endif()
file(READ "${identity_file}" identity)
set(bundle "${stage}/juicer.ofx.bundle")

# Bind the installed bytes even if an input and its loose copy both change.
# The independent audit reconstructs this list from the expected members.
file(GLOB_RECURSE members LIST_DIRECTORIES TRUE RELATIVE "${bundle}" "${bundle}/*")
list(SORT members)
set(entries "")
foreach(member IN LISTS members)
    set(path "${bundle}/${member}")
    file(GLOB content "${path}/*")
    if(IS_SYMLINK "${path}" OR (IS_DIRECTORY "${path}" AND content STREQUAL ""))
        message(FATAL_ERROR "The build record cannot show this link or empty directory: ${path}")
    elseif(NOT IS_DIRECTORY "${path}")
        juicer_hash_file(hash "${path}")
        string(APPEND entries "${hash}  ${member}\n")
        if(member STREQUAL "Contents/${arch}/juicer.ofx")
            set(module_hash "${hash}")
        endif()
    endif()
endforeach()
if(NOT DEFINED module_hash)
    message(FATAL_ERROR "Missing staged module for ${arch}")
endif()
string(SHA256 bundle_hash "${entries}")

# Publish the visible record last. Both outputs are required for success.
function(juicer_publish_records)
    file(RENAME "${stamp}.tmp" "${stamp}")
    file(RENAME "${info}.tmp" "${info}" RESULT published)
    if(NOT published STREQUAL "0")
        juicer_remove_bundle_files("${stamp}")
        message(FATAL_ERROR "Cannot publish ${info}: ${published}")
    endif()
endfunction()

set(record_start "${identity}Libraries SHA256: ${libraries_hash}\n")
string(CONCAT record_end "Purpose: ${purpose}\nBUILD_TESTING: ${testing}\nJUICER_BUILD_BENCHMARKS: ${benchmarks}\n"
    "Module SHA256: ${module_hash}\nBundle SHA256: ${bundle_hash}\nArchive SHA256: ")
set(archive_hash "none")
if(mode STREQUAL "archive")
    if(EXISTS "${archive}")
        # Put the last result back if this stage has the same record and the
        # archive still matches it. Only the packaging event may differ.
        file(SHA256 "${archive}" archive_hash)
        file(SHA256 "${stamp}.tmp" stamp_hash)
        file(SHA256 "${info}.tmp" info_hash)
        file(READ "${stamp}.tmp" last)
        set(dd "[0-9][0-9]")
        string(REGEX MATCH "Tracked files: (clean|modified|unavailable)\nPackaged UTC: ${dd}${dd}-${dd}-${dd}T${dd}:${dd}:${dd}Z\n"
            event "${last}")
        if(stamp_hash STREQUAL info_hash AND last STREQUAL "${record_start}${event}${record_end}${archive_hash}\n")
            juicer_publish_records()
            return()
        endif()
        juicer_remove_bundle_files("${archive}")
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" -E tar czf "${archive}.tmp" juicer.ofx.bundle
        WORKING_DIRECTORY "${stage}" COMMAND_ERROR_IS_FATAL ANY)
    file(RENAME "${archive}.tmp" "${archive}")
    file(SHA256 "${archive}" archive_hash)
endif()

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
# The external record describes this packaging event, not the source epoch.
unset(ENV{SOURCE_DATE_EPOCH})
string(TIMESTAMP packaged "%Y-%m-%dT%H:%M:%SZ" UTC)
juicer_remove_bundle_files("${info}.tmp" "${stamp}.tmp")
file(WRITE "${info}.tmp"
    "${record_start}Tracked files: ${tracked}\nPackaged UTC: ${packaged}\n${record_end}${archive_hash}\n")
file(COPY_FILE "${info}.tmp" "${stamp}.tmp")
juicer_publish_records()
