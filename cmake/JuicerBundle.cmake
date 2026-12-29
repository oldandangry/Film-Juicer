set(JUICER_BUNDLE "juicer.ofx.bundle")
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(JUICER_STAGE_PREFIX "${CMAKE_INSTALL_PREFIX}/candidate")
    set(bundle_purpose "Release candidate for testing and review. Qualification is recorded separately.")
else()
    set(JUICER_STAGE_PREFIX "${CMAKE_INSTALL_PREFIX}/diagnostic")
    set(bundle_purpose "Debug diagnostics and tests only")
endif()
if(WIN32)
    set(JUICER_ARCH_DIR "Win64")
else()
    set(JUICER_ARCH_DIR "Linux-x86-64")
endif()
set(JUICER_CONTENTS "${JUICER_BUNDLE}/Contents")
set(bundle_module_dir "${JUICER_CONTENTS}/${JUICER_ARCH_DIR}")
set(JUICER_STAGED_MODULE "${JUICER_STAGE_PREFIX}/${bundle_module_dir}/juicer.ofx")
set(bundle_module_output "${CMAKE_BINARY_DIR}/juicer.ofx")
if(JUICER_RELEASE_CONSUMER)
    set(bundle_module "${bundle_module_output}")
    install(CODE [[message(FATAL_ERROR "Release consumers cannot install a candidate")]])
else()
    install(TARGETS juicer LIBRARY DESTINATION "${bundle_module_dir}" RUNTIME DESTINATION "${bundle_module_dir}")
    set(bundle_module "$<TARGET_FILE:juicer>")
endif()
set(bundle_inputs "${bundle_module}")
set(bundle_outputs "${JUICER_STAGED_MODULE}")
set(bundle_input_map "${PROJECT_SOURCE_DIR}\n${bundle_module_dir}/juicer.ofx\t${bundle_module}\n")

# Record the exact file inputs and outputs alongside each install rule.
function(juicer_install_bundle_files directory)
    cmake_parse_arguments(PARSE_ARGV 1 member "" "RENAME" "")
    set(destination "${JUICER_CONTENTS}/${directory}")
    if(NOT JUICER_RELEASE_CONSUMER)
        if(DEFINED member_RENAME)
            install(FILES "${member_UNPARSED_ARGUMENTS}" DESTINATION "${destination}" RENAME "${member_RENAME}")
        else()
            install(FILES ${member_UNPARSED_ARGUMENTS} DESTINATION "${destination}")
        endif()
    endif()
    foreach(source IN LISTS member_UNPARSED_ARGUMENTS)
        cmake_path(ABSOLUTE_PATH source BASE_DIRECTORY "${PROJECT_SOURCE_DIR}")
        cmake_path(GET source FILENAME name)
        if(DEFINED member_RENAME)
            set(name "${member_RENAME}")
        endif()
        list(APPEND bundle_inputs "${source}")
        list(APPEND bundle_outputs "${JUICER_STAGE_PREFIX}/${destination}/${name}")
        string(APPEND bundle_input_map "${destination}/${name}\t${source}\n")
    endforeach()
    set(bundle_inputs "${bundle_inputs}" PARENT_SCOPE)
    set(bundle_outputs "${bundle_outputs}" PARENT_SCOPE)
    set(bundle_input_map "${bundle_input_map}" PARENT_SCOPE)
endfunction()

# Toolkit package layouts differ. Require the redistributable's license rather
# than silently producing a bundle without CUDA's redistribution terms.
find_file(JUICER_CUDA_LICENSE NAMES LICENSE EULA.txt copyright
    PATHS "${CUDAToolkit_LIBRARY_ROOT}" "/usr/share/doc/cuda-cudart-13-2"
    NO_DEFAULT_PATH REQUIRED)
find_file(JUICER_CUFFT_LICENSE NAMES LICENSE EULA.txt copyright
    PATHS "${CUDAToolkit_LIBRARY_ROOT}" "/usr/share/doc/libcufft-13-2"
    NO_DEFAULT_PATH REQUIRED)
juicer_install_bundle_files("Legal/CUDA" RENAME CUDA-LICENSE.txt "${JUICER_CUDA_LICENSE}")
juicer_install_bundle_files("Legal/CUDA" RENAME cuFFT-LICENSE.txt "${JUICER_CUFFT_LICENSE}")
if(WIN32)
    # CUDA 13.2 moves DLLs into bin/x64. The current FFT plans do not opt into
    # LTO kernels or callbacks, so they do not consume NVRTC/nvJitLink.
    foreach(runtime IN ITEMS cudart64_13.dll cufft64_12.dll)
        unset(JUICER_${runtime} CACHE)
        find_file(JUICER_${runtime} NAMES "${runtime}"
            PATHS "${CUDAToolkit_BIN_DIR}/x64" "${CUDAToolkit_BIN_DIR}" NO_CACHE NO_DEFAULT_PATH REQUIRED)
        juicer_install_bundle_files("${JUICER_ARCH_DIR}" "${JUICER_${runtime}}")
    endforeach()
endif()

set(bundle_stamp "${CMAKE_CURRENT_BINARY_DIR}/bundle-stage.stamp")
set(bundle_identity "${CMAKE_CURRENT_BINARY_DIR}/bundle-source.txt")
set(bundle_info "${JUICER_STAGE_PREFIX}/BUILD-INFO.txt")
set(bundle_archive "${JUICER_STAGE_PREFIX}/juicer-${JUICER_ARCH_DIR}.tar.gz")
set(info_script "${CMAKE_CURRENT_LIST_DIR}/JuicerBuildInfo.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/JuicerResources.cmake")
set(bundle_mapping "${CMAKE_CURRENT_BINARY_DIR}/bundle-inputs.tsv")
set(bundle_library_targets juicer_core juicer_cuda_resource_operations film_juicer_rust)
# Generate comparable build settings in both configurations. The toolkit
# mapping is also retained separately by the producer for independent audit.
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/bundle-settings.txt" CONTENT
"${bundle_input_map}
${CMAKE_VERSION} ${CMAKE_GENERATOR} ${CMAKE_SYSTEM_PROCESSOR} ${CMAKE_BUILD_TYPE}
${CMAKE_CXX_COMPILER} ${CMAKE_CXX_COMPILER_VERSION} ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_RELEASE}
${CMAKE_CUDA_COMPILER} ${CMAKE_CUDA_COMPILER_VERSION} ${CMAKE_CUDA_HOST_COMPILER}
${CMAKE_CUDA_ARCHITECTURES} ${CMAKE_CUDA_FLAGS} ${CMAKE_CUDA_FLAGS_RELEASE} ${CMAKE_CUDA_RUNTIME_LIBRARY}
${CMAKE_LINKER} ${CMAKE_LINKER_TYPE} ${CMAKE_MODULE_LINKER_FLAGS} ${CMAKE_MODULE_LINKER_FLAGS_RELEASE}
${CMAKE_STATIC_LINKER_FLAGS} ${CMAKE_STATIC_LINKER_FLAGS_RELEASE} ${CMAKE_MSVC_RUNTIME_LIBRARY}
${CMAKE_INSTALL_DEFAULT_DIRECTORY_PERMISSIONS} ${CMAKE_INSTALL_PREFIX}
${CUDAToolkit_LIBRARY_ROOT} ${CUDAToolkit_VERSION} ${CUDAToolkit_INCLUDE_DIRS}
${JUICER_RUST_SOURCE_DIR} ${JUICER_CARGO_EXECUTABLE} ${JUICER_RUST_VERSION} ${JUICER_RUST_TARGET} ${JUICER_RUST_TARGET_OPTION}
")
if(JUICER_RELEASE_CONSUMER)
    foreach(path IN ITEMS "${bundle_info}" "${bundle_stamp}" "${JUICER_STAGED_MODULE}"
            "${bundle_module}" "${bundle_mapping}" "${bundle_identity}")
        # Opening a pipe would wait for a writer. It has no size.
        set(size 0)
        if(EXISTS "${path}")
            file(SIZE "${path}" size)
        endif()
        if(size EQUAL 0)
            message(FATAL_ERROR "Missing or empty Release candidate input ${path}. "
                "Build bundle-stage with testing and benchmarks OFF in this preset first.")
        endif()
    endforeach()
    file(STRINGS "${bundle_stamp}" archive_record REGEX "^Archive SHA256: ")
    if(NOT archive_record STREQUAL "Archive SHA256: none" AND NOT EXISTS "${bundle_archive}")
        message(FATAL_ERROR "Missing recorded Release archive ${bundle_archive}")
    endif()
    find_package(Python3 3.13 EXACT REQUIRED COMPONENTS Interpreter)
    set(JUICER_CANDIDATE_AUDIT "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/check.py"
        bundle --stage "${JUICER_STAGE_PREFIX}" --build-dir "${CMAKE_BINARY_DIR}" --cmake "${CMAKE_COMMAND}")
    if(WIN32)
        find_program(JUICER_DUMPBIN dumpbin REQUIRED)
        list(APPEND JUICER_CANDIDATE_AUDIT --dumpbin "${JUICER_DUMPBIN}")
    endif()
    add_custom_target(juicer_check_candidate ALL
        COMMAND ${JUICER_CANDIDATE_AUDIT}
        COMMENT "Auditing existing Release candidate" VERBATIM)
    add_custom_target(bundle-stage DEPENDS juicer_check_candidate)
    add_custom_target(bundle-archive
        COMMAND ${JUICER_CANDIDATE_AUDIT} --require-archive
        COMMENT "Auditing existing Release candidate and archive" VERBATIM)
    foreach(target IN LISTS bundle_library_targets)
        add_dependencies(${target} juicer_check_candidate)
    endforeach()
    return()
endif()

# The generated target path must match the module used by the Release consumer.
file(GENERATE OUTPUT "${bundle_mapping}" CONTENT "${bundle_input_map}" NEWLINE_STYLE LF)
string(REPLACE "${bundle_module}" "${bundle_module_output}" configured_mapping "${bundle_input_map}")
string(SHA256 mapping_hash "${configured_mapping}")
# Use the path components so identity can check the list before the libraries build.
set(bundle_libraries "")
foreach(target IN LISTS bundle_library_targets)
    list(APPEND bundle_libraries "$<TARGET_FILE_DIR:${target}>/$<TARGET_FILE_NAME:${target}>")
endforeach()
string(JOIN "\n" library_rows ${bundle_libraries})
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/bundle-libraries.txt" CONTENT
    "${library_rows}\n" NEWLINE_STYLE LF)
foreach(resource IN LISTS JUICER_RUNTIME_RESOURCES)
    cmake_path(GET resource PARENT_PATH resource_directory)
    set(destination "Resources")
    if(NOT resource_directory STREQUAL "")
        string(APPEND destination "/${resource_directory}")
    endif()
    juicer_install_bundle_files("${destination}" "Resources/${resource}")
endforeach()

juicer_install_bundle_files("Legal/fotufilm"
    Resources/grain/portra-400/NOTICE.md third_party/fotufilm/LICENSE.Fotufilm
    third_party/fotufilm/ENGINE-NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME EKTAR-100-NOTICE.md
    Resources/grain/ektar-100/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME C200-NOTICE.md
    Resources/grain/c200/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME PRO-400H-NOTICE.md
    Resources/grain/pro-400h/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME XTRA-400-NOTICE.md
    Resources/grain/xtra-400/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME ULTRAMAX-400-NOTICE.md
    Resources/grain/ultramax-400/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME VERITA-200D-NOTICE.md
    Resources/grain/verita-200d/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME VISION3-250D-NOTICE.md
    Resources/grain/vision3-250d/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME VISION3-500T-NOTICE.md
    Resources/grain/vision3-500t/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME PROVIA-100F-NOTICE.md
    Resources/grain/provia-100f/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME EKTACHROME-100-NOTICE.md
    Resources/grain/ektachrome-100/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME KODACHROME-64-NOTICE.md
    Resources/grain/kodachrome-64/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME VELVIA-100-NOTICE.md
    Resources/grain/velvia-100/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME VISION3-50D-NOTICE.md
    Resources/grain/vision3-50d/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME VISION3-200T-NOTICE.md
    Resources/grain/vision3-200t/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME PORTRA-160-NOTICE.md
    Resources/grain/portra-160/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME PORTRA-800-NOTICE.md
    Resources/grain/portra-800/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME PORTRA-800-PUSH1-NOTICE.md
    Resources/grain/portra-800-push1/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME PORTRA-800-PUSH2-NOTICE.md
    Resources/grain/portra-800-push2/NOTICE.md)
juicer_install_bundle_files("Legal/fotufilm" RENAME GOLD-200-NOTICE.md
    Resources/grain/gold-200/NOTICE.md)

juicer_install_bundle_files("Legal" LICENSE NAME-AND-ARTWORK.md)
juicer_install_bundle_files("Legal/spektrafilm"
    third_party/spektrafilm/SPEKTRAFILM_LICENSE.txt third_party/spektrafilm/README.md)
juicer_install_bundle_files("Legal/ofxs"
    third_party/ofxs/Legal/OFXS-LICENSE.txt third_party/ofxs/Legal/OpenFX-LICENSE.txt
    third_party/ofxs/PROVENANCE.json)
juicer_install_bundle_files("Legal/openrand" third_party/openrand/LICENSE.MIT)
juicer_install_bundle_files("Legal/rust" third_party/rust/PROVENANCE.md)
juicer_install_bundle_files("Legal/rust/itoa-1.0.18"
    third_party/rust/itoa-1.0.18/LICENSE-MIT third_party/rust/itoa-1.0.18/LICENSE-APACHE)
juicer_install_bundle_files("Legal/rust/libm-0.2.15"
    third_party/rust/libm-0.2.15/LICENSE.txt)
juicer_install_bundle_files("Legal/rust/memchr-2.8.3"
    third_party/rust/memchr-2.8.3/COPYING third_party/rust/memchr-2.8.3/LICENSE-MIT
    third_party/rust/memchr-2.8.3/UNLICENSE)
juicer_install_bundle_files("Legal/rust/proc-macro2-1.0.107"
    third_party/rust/proc-macro2-1.0.107/LICENSE-MIT third_party/rust/proc-macro2-1.0.107/LICENSE-APACHE)
juicer_install_bundle_files("Legal/rust/quote-1.0.47"
    third_party/rust/quote-1.0.47/LICENSE-MIT third_party/rust/quote-1.0.47/LICENSE-APACHE)
juicer_install_bundle_files("Legal/rust/serde-1.0.229"
    third_party/rust/serde-1.0.229/LICENSE-MIT third_party/rust/serde-1.0.229/LICENSE-APACHE)
juicer_install_bundle_files("Legal/rust/serde_core-1.0.229"
    third_party/rust/serde_core-1.0.229/LICENSE-MIT third_party/rust/serde_core-1.0.229/LICENSE-APACHE)
juicer_install_bundle_files("Legal/rust/serde_derive-1.0.229"
    third_party/rust/serde_derive-1.0.229/LICENSE-MIT third_party/rust/serde_derive-1.0.229/LICENSE-APACHE)
juicer_install_bundle_files("Legal/rust/serde_json-1.0.151"
    third_party/rust/serde_json-1.0.151/LICENSE-MIT third_party/rust/serde_json-1.0.151/LICENSE-APACHE)
juicer_install_bundle_files("Legal/rust/syn-3.0.6"
    third_party/rust/syn-3.0.6/LICENSE-MIT third_party/rust/syn-3.0.6/LICENSE-APACHE)
juicer_install_bundle_files("Legal/rust/triomphe-0.1.17"
    third_party/rust/triomphe-0.1.17/LICENSE-MIT third_party/rust/triomphe-0.1.17/LICENSE-APACHE)
juicer_install_bundle_files("Legal/rust/unicode-ident-1.0.26"
    third_party/rust/unicode-ident-1.0.26/LICENSE-MIT third_party/rust/unicode-ident-1.0.26/LICENSE-APACHE
    third_party/rust/unicode-ident-1.0.26/LICENSE-UNICODE)
juicer_install_bundle_files("Legal/rust/zmij-1.0.23"
    third_party/rust/zmij-1.0.23/LICENSE-MIT)
if(WIN32)
    juicer_install_bundle_files("Legal/msvc-runtime" third_party/msvc-runtime/PROVENANCE.md)
else()
    juicer_install_bundle_files("Legal/gcc-runtime"
        third_party/gcc-runtime/GPL-3.0-only.txt
        third_party/gcc-runtime/GCC-RUNTIME-LIBRARY-EXCEPTION-3.1.txt
        third_party/gcc-runtime/PROVENANCE.md)
endif()

# Ninja creates the directories of missing outputs before it runs the staging
# rule, and it follows links on the way. The identity step checks them first.
set(bundle_directories "")
foreach(member IN LISTS bundle_outputs)
    cmake_path(RELATIVE_PATH member BASE_DIRECTORY "${JUICER_STAGE_PREFIX}")
    cmake_path(GET member PARENT_PATH directory)
    while(NOT directory STREQUAL "")
        list(APPEND bundle_directories "${directory}")
        cmake_path(GET directory PARENT_PATH directory)
    endwhile()
endforeach()
list(REMOVE_DUPLICATES bundle_directories)

string(JOIN "$<SEMICOLON>" library_paths ${bundle_libraries})
set(info_command "${CMAKE_COMMAND}" "-Dsource=${PROJECT_SOURCE_DIR}" "-Darch=${JUICER_ARCH_DIR}"
    "-Dlibraries=${library_paths}" "-Dmapping_hash=${mapping_hash}"
    "-Dprofile=${CMAKE_BUILD_TYPE}" "-Dbuild=${CMAKE_CURRENT_BINARY_DIR}" "-Dstage=${JUICER_STAGE_PREFIX}"
    "-Dpurpose=${bundle_purpose}" "-Dtesting=$<IF:$<BOOL:${BUILD_TESTING}>,ON,OFF>"
    "-Dbenchmarks=$<IF:$<BOOL:${JUICER_BUILD_BENCHMARKS}>,ON,OFF>")
# Track the actual install program. Switching back from a test configuration
# regenerates cmake_install.cmake even when its production rules are identical.
set(bundle_install "${CMAKE_CURRENT_BINARY_DIR}/bundle-install.cmake")
add_custom_target(juicer_bundle_identity
    COMMAND ${info_command} "-Ddirectories=${bundle_directories}" -Dmode=identify -P "${info_script}"
    BYPRODUCTS "${bundle_identity}" "${bundle_install}"
    DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/cmake_install.cmake" VERBATIM)

# Every install starts from an empty bundle. The install rules alone
# decide what it holds, whatever install settings the caller has.
set(bundle_clean_install
    COMMAND "${CMAKE_COMMAND}" -E rm -rf "${JUICER_STAGE_PREFIX}/${JUICER_BUNDLE}"
    COMMAND "${CMAKE_COMMAND}" -E env --unset=CMAKE_INSTALL_MODE --unset=DESTDIR
        "${CMAKE_COMMAND}" --install "${CMAKE_BINARY_DIR}" --config "$<CONFIG>" --prefix "${JUICER_STAGE_PREFIX}")

# Invalidate any previous distribution before installing a new stage.
message(STATUS "bundle-stage stages into ${JUICER_STAGE_PREFIX}")
add_custom_command(
    OUTPUT "${bundle_stamp}" "${bundle_info}" ${bundle_outputs}
    COMMAND ${info_command} "-Dmodule=${bundle_module}" -Dmode=invalidate -P "${info_script}"
    ${bundle_clean_install}
    COMMAND ${info_command} -Dmode=write -P "${info_script}"
    DEPENDS ${bundle_inputs} "${bundle_mapping}" "${bundle_install}" "${bundle_identity}" "${info_script}"
        "${CMAKE_CURRENT_LIST_FILE}" "${CMAKE_CURRENT_LIST_DIR}/JuicerResources.cmake"
    COMMENT "Staging ${CMAKE_BUILD_TYPE} in ${JUICER_STAGE_PREFIX}"
    VERBATIM USES_TERMINAL)
add_custom_target(bundle-stage DEPENDS "${bundle_stamp}")

# Only an explicit Release producer request may add an archive to the record.
# Ninja compares times, so a current stage can still hold old bytes. Install it
# again and pack that.
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_custom_target(bundle-archive
        COMMAND ${info_command} "-Dmodule=${bundle_module}" -Dkeep_archive=ON -Dmode=invalidate -P "${info_script}"
        ${bundle_clean_install}
        COMMAND ${info_command} -Dmode=archive -P "${info_script}"
        BYPRODUCTS "${bundle_archive}"
        DEPENDS bundle-stage
        COMMENT "Checking Release archive in ${JUICER_STAGE_PREFIX}"
        VERBATIM USES_TERMINAL)
endif()
