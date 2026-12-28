cmake_minimum_required(VERSION 4.3)

set(identity_file "${build}/bundle-source.txt")
set(stamp "${build}/bundle-stage.stamp")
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

set(info "${stage}/BUILD-INFO.txt")
set(archive "${stage}/juicer-${arch}.tar.gz")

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
    juicer_remove_bundle_files("${stamp}" "${info}" "${archive}" "${archive}.tmp")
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
if(NOT mode STREQUAL "stage" AND NOT mode STREQUAL "archive")
    message(FATAL_ERROR "Unknown build information operation")
endif()
file(READ "${identity_file}" identity)
set(bundle "${stage}/juicer.ofx.bundle")

# List everything in a tree except ordinary files with one name and
# directories that hold something. Only those belong in a finished stage.
# PowerShell gives no link type for a symlink that WSL made.
function(juicer_list_irregular output tree)
    set(found "")
    if(EXISTS "${tree}" OR IS_SYMLINK "${tree}")
        if(WIN32)
            set(ENV{JUICER_TREE} "${tree}")
            execute_process(COMMAND powershell -NoProfile -NonInteractive -Command [[
                $ErrorActionPreference = 'Stop'
                [Console]::OutputEncoding = New-Object Text.UTF8Encoding $false
                function Test-Link($item) { $item.LinkType -or $item.Attributes -match 'ReparsePoint' }
                $top = Get-Item -LiteralPath $env:JUICER_TREE -Force
                $all = @($top)
                if ($top.PSIsContainer -and -not (Test-Link $top)) {
                    $all += Get-ChildItem -LiteralPath $top.FullName -Recurse -Force
                }
                $all | Where-Object {
                    (Test-Link $_) -or ($_.PSIsContainer -and -not $_.GetFileSystemInfos().Count)
                } | ForEach-Object {
                    $env:JUICER_TREE + $_.FullName.Substring($top.FullName.Length).Replace('\', '/')
                }
                ]] OUTPUT_VARIABLE found ENCODING UTF-8 COMMAND_ERROR_IS_FATAL ANY)
        else()
            execute_process(COMMAND find "${tree}" -type d -empty -o -not -type d -not "(" -type f -links 1 ")"
                OUTPUT_VARIABLE found COMMAND_ERROR_IS_FATAL ANY)
        endif()
        string(REGEX MATCHALL "[^\r\n]+" found "${found}")
    endif()
    set(${output} "${found}" PARENT_SCOPE)
endfunction()

# Set entries to the staged members by hash, or irregular to what a finished
# stage cannot hold. Hashing follows links and would wait on a pipe. The
# independent audit reconstructs the list from the expected members.
macro(juicer_inspect_bundle)
    set(entries "")
    juicer_list_irregular(irregular "${bundle}")
    if(NOT irregular)
        file(GLOB_RECURSE members LIST_DIRECTORIES FALSE RELATIVE "${bundle}" "${bundle}/*")
        list(SORT members)
        foreach(member IN LISTS members)
            file(SHA256 "${bundle}/${member}" hash)
            list(APPEND entries "${hash}  ${member}")
        endforeach()
    endif()
endmacro()

# List what one install run placed in the bundle, by the hash of each input.
# CMake's trace holds the exact arguments of the commands that ran, so a rule
# that did not run has no say. Refuse a rule this cannot describe.
function(juicer_hash_install output trace)
    file(STRINGS "${trace}" calls REGEX "\"args\":\\[\"INSTALL\",.*\"cmd\":\"file\"" ENCODING UTF-8)
    set(members "")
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
            if(member IN_LIST members)
                message(FATAL_ERROR "Two install rules supply ${member}")
            endif()
            file(SHA256 "${input}" hash_${member})
            list(APPEND members "${member}")
        endforeach()
    endforeach()
    set(entries "")
    list(SORT members)
    foreach(member IN LISTS members)
        list(APPEND entries "${hash_${member}}  ${member}")
    endforeach()
    set(${output} "${entries}" PARENT_SCOPE)
endfunction()

if(mode STREQUAL "stage")
    set(held "${bundle}.held")
    set(trace "${build}/bundle-install-trace.json")
    # These would install links or write outside the stage.
    unset(ENV{CMAKE_INSTALL_MODE})
    unset(ENV{DESTDIR})
    # Try first without rewriting large members. An ordinary one may stay for
    # now, unless the bundle itself is a link. It waits beside the bundle while
    # the old tree goes, and the install program replaces it if its time
    # differs. Only the comparison below makes it valid. If that fails, install
    # a clean tree.
    file(MAKE_DIRECTORY "${stage}")
    juicer_list_irregular(irregular "${bundle}")
    foreach(attempt IN ITEMS keep clean)
        # Removing a read-only file on Windows clears the attribute for all of
        # its names. Refuse before changing either tree if another name would
        # lose it.
        if(WIN32)
            juicer_list_irregular(leftover "${held}")
            foreach(path IN LISTS irregular leftover)
                if(NOT IS_SYMLINK "${path}" AND NOT IS_DIRECTORY "${path}" AND NOT IS_WRITABLE "${path}")
                    message(FATAL_ERROR "Refusing to remove a read-only hard link: ${path}")
                endif()
            endforeach()
        endif()
        # The install program writes its manifest in place, through any link.
        juicer_remove_bundle_files("${build}/install_manifest.txt" "${trace}")
        execute_process(COMMAND "${CMAKE_COMMAND}" -E rm -rf "${held}" COMMAND_ERROR_IS_FATAL ANY)
        set(kept "")
        if(attempt STREQUAL "keep" AND NOT bundle IN_LIST irregular)
            file(GLOB_RECURSE members LIST_DIRECTORIES FALSE RELATIVE "${bundle}" "${bundle}/*")
            foreach(member IN LISTS members)
                set(path "${bundle}/${member}")
                if(path IN_LIST irregular)
                    continue()
                endif()
                file(SIZE "${path}" size)
                if(NOT size LESS 1048576)
                    cmake_path(GET member PARENT_PATH directory)
                    file(MAKE_DIRECTORY "${held}/${directory}")
                    file(RENAME "${path}" "${held}/${member}")
                    list(APPEND kept "${member}")
                endif()
            endforeach()
        endif()
        execute_process(COMMAND "${CMAKE_COMMAND}" -E rm -rf "${bundle}" COMMAND_ERROR_IS_FATAL ANY)
        foreach(member IN LISTS kept)
            cmake_path(GET member PARENT_PATH directory)
            file(MAKE_DIRECTORY "${bundle}/${directory}")
            file(RENAME "${held}/${member}" "${bundle}/${member}")
        endforeach()
        execute_process(COMMAND "${CMAKE_COMMAND}" -E rm -rf "${held}" COMMAND_ERROR_IS_FATAL ANY)
        if(attempt STREQUAL "keep" AND NOT WIN32)
            # CMake copies in small blocks, about seven times slower than cp on
            # a WSL drive mount. The module is the large member that changes.
            # CMake keeps whole seconds and leaves a file alone within one.
            set(module "${bundle}/Contents/${arch}/juicer.ofx")
            file(TIMESTAMP "${build}/juicer.ofx" built "%s")
            file(TIMESTAMP "${module}" staged "%s")
            if(NOT staged STREQUAL built)
                file(MAKE_DIRECTORY "${bundle}/Contents/${arch}")
                execute_process(COMMAND cp --preserve=timestamps "${build}/juicer.ofx" "${module}"
                    COMMAND_ERROR_IS_FATAL ANY)
            endif()
        endif()
        # This is what cmake --install runs. Only this form can be traced.
        execute_process(COMMAND "${CMAKE_COMMAND}" "-DCMAKE_INSTALL_PREFIX=${stage}" "-DCMAKE_INSTALL_CONFIG_NAME=${profile}"
            --trace-expand --trace-format=json-v1 "--trace-redirect=${trace}" -P "${build}/cmake_install.cmake"
            COMMAND_ERROR_IS_FATAL ANY)

        juicer_hash_install(expected "${trace}")
        juicer_inspect_bundle()
        if(entries STREQUAL expected)
            break()
        endif()
        message(STATUS "Staged members differ from the install rules")
    endforeach()
    if(NOT entries STREQUAL expected)
        if(irregular)
            set(problem "Links, special files or empty directories:" ${irregular})
        else()
            set(unexpected ${entries})
            list(REMOVE_ITEM unexpected ${expected})
            list(REMOVE_ITEM expected ${entries})
            set(problem "Unexpected:" ${unexpected} "Missing:" ${expected})
        endif()
        list(JOIN problem "\n" problem)
        message(FATAL_ERROR "A clean stage does not match its rules.\n${problem}")
    endif()
else()
    juicer_inspect_bundle()
endif()

# Bind the installed bytes even if an input and its loose copy both change.
list(JOIN entries "\n" entries)
string(APPEND entries "\n")
if(entries MATCHES "([a-f0-9]+)  Contents/${arch}/juicer[.]ofx\n")
    set(module_hash "${CMAKE_MATCH_1}")
elseif(mode STREQUAL "stage")
    message(FATAL_ERROR "Missing staged module for ${arch}")
endif()
string(SHA256 bundle_hash "${entries}")

# Publish the visible record last. Both outputs are required for success.
function(juicer_publish_record record)
    juicer_remove_bundle_files("${info}.tmp" "${stamp}.tmp")
    file(WRITE "${info}.tmp" "${record}")
    file(COPY_FILE "${info}.tmp" "${stamp}.tmp")
    file(RENAME "${stamp}.tmp" "${stamp}")
    file(RENAME "${info}.tmp" "${info}" RESULT published)
    if(NOT published STREQUAL "0")
        juicer_remove_bundle_files("${stamp}")
        message(FATAL_ERROR "Cannot publish ${info}: ${published}")
    endif()
endfunction()

set(hashes "Module SHA256: ${module_hash}\nBundle SHA256: ${bundle_hash}\n")
if(mode STREQUAL "archive")
    file(READ "${stamp}" record)
    file(READ "${info}" visible)
    string(FIND "${record}" "${identity}Libraries SHA256: ${libraries_hash}\n" prefix)
    # A stage that no longer matches its record must not keep it. Removing the
    # record also makes the next build stage again.
    if(irregular OR NOT record STREQUAL visible OR NOT prefix EQUAL 0 OR
       NOT record MATCHES "${hashes}Archive SHA256: (none|[a-f0-9]+)\n$")
        juicer_remove_bundle_files("${stamp}" "${info}")
        message(FATAL_ERROR "Release stage changed before archiving. Repeat the production build. ${irregular}")
    endif()
    if(IS_SYMLINK "${archive}" OR IS_SYMLINK "${archive}.tmp")
        message(FATAL_ERROR "Refusing an archive symlink.")
    endif()
    if(EXISTS "${archive}")
        file(SHA256 "${archive}" archive_hash)
        if(NOT record MATCHES "Archive SHA256: ${archive_hash}\n$")
            juicer_remove_bundle_files("${stamp}" "${info}")
            message(FATAL_ERROR "Archive differs from the production record.")
        endif()
        return()
    endif()
    # A failed compression or publication must leave no usable success record.
    juicer_remove_bundle_files("${stamp}" "${info}" "${archive}.tmp")
    execute_process(COMMAND "${CMAKE_COMMAND}" -E tar czf "${archive}.tmp" juicer.ofx.bundle
        WORKING_DIRECTORY "${stage}" COMMAND_ERROR_IS_FATAL ANY)
    file(RENAME "${archive}.tmp" "${archive}")
    file(SHA256 "${archive}" archive_hash)
    string(REGEX REPLACE "Archive SHA256: [^\n]+\n$" "Archive SHA256: ${archive_hash}\n" record "${record}")
    juicer_publish_record("${record}")
    return()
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
