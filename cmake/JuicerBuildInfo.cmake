cmake_minimum_required(VERSION 4.3)

set(identity_file "${build}/bundle-source.txt")
set(stamp "${build}/bundle-stage.stamp")
set(install_program "${build}/bundle-install.cmake")
set(trace "${build}/bundle-install-trace.json")
set(info "${stage}/BUILD-INFO.txt")
set(archive "${stage}/juicer-${arch}.tar.gz")
set(bundle "${stage}/juicer.ofx.bundle")

function(juicer_refuse_aliases)
    foreach(path IN LISTS ARGN)
        if(IS_SYMLINK "${path}" OR IS_DIRECTORY "${path}")
            message(FATAL_ERROR "Invalid bundle output path: ${path}")
        endif()
    endforeach()
endfunction()

# Remove files at our own names, or refuse before removing any of them. A name
# may be another file's hard link. On Windows file(REMOVE) can clear the shared
# read-only attribute or silently leave a locked file.
function(juicer_remove_files)
    juicer_refuse_aliases(${ARGN})
    foreach(path IN LISTS ARGN)
        if(WIN32 AND EXISTS "${path}" AND NOT IS_WRITABLE "${path}")
            message(FATAL_ERROR "Refusing to remove a read-only bundle output: ${path}")
        endif()
    endforeach()
    foreach(path IN LISTS ARGN)
        file(REMOVE "${path}")
        if(EXISTS "${path}" OR IS_SYMLINK "${path}")
            message(FATAL_ERROR "Could not remove bundle output: ${path}")
        endif()
    endforeach()
endfunction()

# Ninja creates missing output directories through a link, before the staging
# rule runs. The identify step precedes every stage or archive request, so it
# must find real directories or nothing at these names. The stage comes first.
# Behind an alias at that name nothing is ours, not even the records.
if(NOT mode STREQUAL "verify")
    file(STRINGS "${build}/bundle-layout.txt" layout ENCODING UTF-8)
    if(NOT "d//" IN_LIST layout)
        message(FATAL_ERROR "Unusable bundle layout for ${stage}")
    endif()
    set(directories "${stage}" "${bundle}")
    foreach(entry IN LISTS layout)
        if(entry MATCHES "^d//(.+)$")
            list(APPEND directories "${bundle}/${CMAKE_MATCH_1}")
        endif()
    endforeach()
    foreach(directory IN LISTS directories)
        if(IS_SYMLINK "${directory}" OR (EXISTS "${directory}" AND NOT IS_DIRECTORY "${directory}"))
            if(NOT directory STREQUAL stage)
                juicer_remove_files("${stamp}" "${info}")
            endif()
            message(FATAL_ERROR "Not an ordinary stage directory: ${directory}")
        endif()
    endforeach()
endif()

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

if(mode STREQUAL "stage")
    # A new stage replaces what the records vouch for, so they go first.
    juicer_remove_files("${stamp}" "${info}")
    juicer_remove_files("${archive}" "${archive}.tmp")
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
if(NOT mode STREQUAL "stage" AND NOT mode STREQUAL "archive")
    message(FATAL_ERROR "Unknown build information operation")
endif()
file(READ "${identity_file}" identity)

# List a tree as sorted <type>//<path> lines. The type is d for a directory, f
# for an ordinary file with one name, p for a read-only file on Windows with
# another name, and x for anything else. No path holds "//", so no name can
# imitate a second line. A "?" replaces what a CMake list could not carry. No
# rule may install such a name, so it always differs. The names are only
# compared or shown, never used as paths.
function(juicer_list_tree output tree)
    set(found "")
    if(EXISTS "${tree}" OR IS_SYMLINK "${tree}")
        if(WIN32)
            # PowerShell gives no link type for a symlink that WSL made.
            set(ENV{JUICER_TREE} "${tree}")
            execute_process(COMMAND powershell -NoProfile -NonInteractive -Command [[
                $ErrorActionPreference = 'Stop'
                [Console]::OutputEncoding = New-Object Text.UTF8Encoding $false
                $top = Get-Item -LiteralPath $env:JUICER_TREE -Force
                $queue = New-Object Collections.Queue
                $queue.Enqueue($top)
                while ($queue.Count) {
                    $item = $queue.Dequeue()
                    $type = 'f'
                    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { $type = 'x' }
                    elseif ($item -is [IO.DirectoryInfo]) {
                        $type = 'd'
                        foreach ($child in $item.GetFileSystemInfos()) { $queue.Enqueue($child) }
                    }
                    elseif ($item.LinkType) {
                        # A listing can hold old attributes for a hard link.
                        $item.Refresh()
                        $type = if ($item.IsReadOnly) { 'p' } else { 'x' }
                    }
                    $path = $item.FullName.Substring($top.FullName.Length).TrimStart('\').Replace('\', '/')
                    [Console]::Out.Write("$type//$path`n")
                }
                ]] OUTPUT_VARIABLE found ENCODING UTF-8 COMMAND_ERROR_IS_FATAL ANY)
        else()
            execute_process(COMMAND find "${tree}" -type d -printf "d//%P\\n"
                -o -type f -links 1 -printf "f//%P\\n" -o -printf "x//%P\\n"
                OUTPUT_VARIABLE found COMMAND_ERROR_IS_FATAL ANY)
        endif()
        if(NOT found MATCHES "^[dfpx]//\n")
            message(FATAL_ERROR "Could not list ${tree}")
        endif()
        string(REGEX REPLACE "\n$" "" found "${found}")
        string(REGEX REPLACE "[^A-Za-z0-9 ._/+\n-]" "?" found "${found}")
        string(REPLACE "\n" ";" found "${found}")
        list(SORT found)
    endif()
    set(${output} "${found}" PARENT_SCOPE)
endfunction()

# Compare the bundle with the install run in the trace. CMake's trace holds the
# exact arguments of the commands that ran, so a rule that did not run has no
# say. Set matches, the hashes to record, and what differs. The listing comes
# first because hashing follows links and would wait on a pipe. The independent
# audit reconstructs the list from the expected members.
function(juicer_compare_bundle)
    file(STRINGS "${trace}" calls REGEX "\"args\":\\[\"INSTALL\",.*\"cmd\":\"file\"" ENCODING UTF-8)
    set(members "")
    set(expected "d//")
    foreach(call IN LISTS calls)
        string(JSON count LENGTH "${call}" args)
        math(EXPR last "${count} - 1")
        set(arguments "")
        foreach(index RANGE 1 ${last})
            string(JSON argument GET "${call}" args ${index})
            list(APPEND arguments "${argument}")
        endforeach()
        cmake_parse_arguments(rule "" "DESTINATION;TYPE;RENAME" "FILES" ${arguments})
        if(DEFINED rule_UNPARSED_ARGUMENTS OR NOT rule_TYPE MATCHES "^(FILE|MODULE)$")
            message(FATAL_ERROR "Unsupported install rule: ${arguments}")
        endif()
        cmake_path(RELATIVE_PATH rule_DESTINATION BASE_DIRECTORY "${bundle}" OUTPUT_VARIABLE directory)
        foreach(input IN LISTS rule_FILES)
            cmake_path(GET input FILENAME name)
            if(DEFINED rule_RENAME)
                set(name "${rule_RENAME}")
            endif()
            set(member "${directory}/${name}")
            if(member MATCHES "[^A-Za-z0-9 ._/+-]")
                message(FATAL_ERROR "Unsupported install name: ${member}")
            endif()
            if(member IN_LIST members)
                message(FATAL_ERROR "Two install rules supply ${member}")
            endif()
            list(APPEND members "${member}")
            list(APPEND expected "f//${member}")
            set("input_${member}" "${input}")
        endforeach()
        while(NOT directory STREQUAL "")
            list(APPEND expected "d//${directory}")
            cmake_path(GET directory PARENT_PATH directory)
        endwhile()
    endforeach()
    list(REMOVE_DUPLICATES expected)
    list(SORT expected)

    juicer_list_tree(found "${bundle}")
    set(matches FALSE)
    if(found STREQUAL expected)
        set(matches TRUE)
        set(entries "")
        set(difference "Bytes differ from the input:")
        list(SORT members)
        foreach(member IN LISTS members)
            file(SHA256 "${bundle}/${member}" staged)
            file(SHA256 "${input_${member}}" wanted)
            string(APPEND entries "${staged}  ${member}\n")
            if(NOT staged STREQUAL wanted)
                set(matches FALSE)
                string(APPEND difference "\n${member}")
            endif()
        endforeach()
        if(NOT entries MATCHES "([a-f0-9]+)  Contents/${arch}/juicer[.]ofx\n")
            message(FATAL_ERROR "Missing staged module for ${arch}")
        endif()
        set(module_hash "${CMAKE_MATCH_1}")
        string(SHA256 bundle_hash "${entries}")
        file(SHA256 "${trace}" trace_hash)
        set(hashes "Module SHA256: ${module_hash}\nBundle SHA256: ${bundle_hash}\nInstall trace SHA256: ${trace_hash}\n" PARENT_SCOPE)
    else()
        set(difference "Unexpected (d directory, f file, p or x link or special file):")
        foreach(entry IN LISTS found)
            if(NOT entry IN_LIST expected)
                string(APPEND difference "\n${entry}")
            endif()
        endforeach()
        string(APPEND difference "\nMissing:")
        foreach(entry IN LISTS expected)
            if(NOT entry IN_LIST found)
                string(APPEND difference "\n${entry}")
            endif()
        endforeach()
    endif()
    set(matches "${matches}" PARENT_SCOPE)
    set(difference "${difference}" PARENT_SCOPE)
endfunction()

# Publish the visible record last. Both outputs are required for success.
function(juicer_publish_record record)
    juicer_remove_files("${info}.tmp" "${stamp}.tmp")
    file(WRITE "${info}.tmp" "${record}")
    file(COPY_FILE "${info}.tmp" "${stamp}.tmp")
    file(RENAME "${stamp}.tmp" "${stamp}")
    file(RENAME "${info}.tmp" "${info}" RESULT published)
    if(NOT published STREQUAL "0")
        juicer_remove_files("${stamp}")
        message(FATAL_ERROR "Cannot publish ${info}: ${published}")
    endif()
endfunction()

if(mode STREQUAL "archive")
    # An alias or directory at an output name says nothing about the stage.
    # Refuse it before anything changes.
    juicer_refuse_aliases("${stamp}" "${info}" "${archive}")

    # Staging may have been skipped because no time changed. Repeat its
    # comparison with the current inputs, from the trace this record names. The
    # identity covers the program that wrote the trace.
    file(READ "${stamp}" record)
    file(READ "${info}" visible)
    set(trace_hash "missing")
    if(EXISTS "${trace}" AND NOT IS_DIRECTORY "${trace}")
        file(SHA256 "${trace}" trace_hash)
    endif()
    string(FIND "${record}" "${identity}Libraries SHA256: ${libraries_hash}\n" prefix)
    set(matches FALSE)
    set(difference "The production records or the install trace changed.")
    if(record STREQUAL visible AND prefix EQUAL 0 AND record MATCHES "\nInstall trace SHA256: ${trace_hash}\n")
        juicer_compare_bundle()
    endif()
    # A stage that differs from its record or inputs must not keep the record.
    # Removing it also makes the next request stage again.
    if(NOT matches OR NOT record MATCHES "\n${hashes}Archive SHA256: (none|[a-f0-9]+)\n$")
        juicer_remove_files("${stamp}" "${info}")
        message(FATAL_ERROR "Release stage changed before archiving. Repeat the production build.\n${difference}")
    endif()
    if(EXISTS "${archive}")
        file(SHA256 "${archive}" archive_hash)
        if(NOT record MATCHES "Archive SHA256: ${archive_hash}\n$")
            juicer_remove_files("${stamp}" "${info}")
            message(FATAL_ERROR "Archive differs from the production record.")
        endif()
        return()
    endif()
    # A failed compression or publication must leave no usable success record.
    juicer_remove_files("${stamp}" "${info}")
    juicer_remove_files("${archive}.tmp")
    execute_process(COMMAND "${CMAKE_COMMAND}" -E tar czf "${archive}.tmp" juicer.ofx.bundle
        WORKING_DIRECTORY "${stage}" COMMAND_ERROR_IS_FATAL ANY)
    file(RENAME "${archive}.tmp" "${archive}")
    file(SHA256 "${archive}" archive_hash)
    string(REGEX REPLACE "Archive SHA256: [^\n]+\n$" "Archive SHA256: ${archive_hash}\n" record "${record}")
    juicer_publish_record("${record}")
    return()
endif()

# These would install links or write outside the stage.
unset(ENV{CMAKE_INSTALL_MODE})
unset(ENV{DESTDIR})
# Update the old tree if each name in it has the declared type. The install
# program leaves a member alone if its time matches the input, but it copies
# into a directory at a file's name. Only the comparison makes the result
# valid. If that fails, install a clean tree.
file(MAKE_DIRECTORY "${stage}")
foreach(attempt IN ITEMS update clean)
    juicer_list_tree(found "${bundle}")
    # Removing a read-only file on Windows clears the attribute for all of its
    # names. Refuse before changing the tree if another name would lose it.
    string(REGEX MATCHALL "p//[^;]*" protected "${found}")
    if(NOT protected STREQUAL "")
        message(FATAL_ERROR "Refusing to remove a read-only hard link: ${protected}")
    endif()
    set(stray "${found}")
    list(REMOVE_ITEM stray ${layout})
    if(attempt STREQUAL "clean" OR NOT stray STREQUAL "")
        execute_process(COMMAND "${CMAKE_COMMAND}" -E rm -rf "${bundle}" COMMAND_ERROR_IS_FATAL ANY)
    endif()
    # The install program writes its manifest in place, through any link.
    juicer_remove_files("${build}/install_manifest.txt" "${trace}")
    if(NOT WIN32)
        # CMake copies in small blocks, about seven times slower than cp on a
        # WSL drive mount. The module is the large member that changes. CMake
        # keeps whole seconds and leaves a file alone within one.
        set(module "${bundle}/Contents/${arch}/juicer.ofx")
        file(TIMESTAMP "${build}/juicer.ofx" built "%s")
        file(TIMESTAMP "${module}" staged "%s")
        if(NOT staged STREQUAL built)
            file(MAKE_DIRECTORY "${bundle}/Contents/${arch}")
            execute_process(COMMAND cp --remove-destination --preserve=timestamps "${build}/juicer.ofx" "${module}"
                COMMAND_ERROR_IS_FATAL ANY)
        endif()
    endif()
    # This is what cmake --install runs. Only this form can be traced.
    execute_process(COMMAND "${CMAKE_COMMAND}" "-DCMAKE_INSTALL_PREFIX=${stage}" "-DCMAKE_INSTALL_CONFIG_NAME=${profile}"
        --trace-expand --trace-format=json-v1 "--trace-redirect=${trace}" -P "${build}/cmake_install.cmake"
        COMMAND_ERROR_IS_FATAL ANY)
    juicer_compare_bundle()
    if(matches)
        break()
    endif()
    message(STATUS "Staged members differ from the install rules\n${difference}")
endforeach()
if(NOT matches)
    message(FATAL_ERROR "A clean stage does not match its rules.")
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
string(CONCAT record "${identity}Libraries SHA256: ${libraries_hash}\n"
    "Tracked files: ${tracked}\nPackaged UTC: ${packaged}\n"
    "Purpose: ${purpose}\nBUILD_TESTING: ${testing}\nJUICER_BUILD_BENCHMARKS: ${benchmarks}\n"
    "${hashes}Archive SHA256: none\n")
juicer_publish_record("${record}")
