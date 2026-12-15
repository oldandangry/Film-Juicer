set(JUICER_BUNDLE "juicer.ofx.bundle")
# Each configuration stages to one fixed folder under the install prefix, so a
# test build can never be taken for a shipping build. Only a Release build with
# testing off is a shipping candidate; every other build is a test build.
if(NOT BUILD_TESTING AND CMAKE_BUILD_TYPE STREQUAL "Release")
    set(JUICER_STAGE_PREFIX "${CMAKE_INSTALL_PREFIX}/shipping/latest")
else()
    set(JUICER_STAGE_PREFIX "${CMAKE_INSTALL_PREFIX}/testing")
endif()
message(STATUS "bundle-archive stages into ${JUICER_STAGE_PREFIX}")
if(WIN32)
    set(JUICER_ARCH_DIR "Win64")
else()
    set(JUICER_ARCH_DIR "Linux-x86-64")
endif()
set(JUICER_CONTENTS "${JUICER_BUNDLE}/Contents")
set(bundle_module_dir "${JUICER_CONTENTS}/${JUICER_ARCH_DIR}")
install(TARGETS juicer LIBRARY DESTINATION "${bundle_module_dir}" RUNTIME DESTINATION "${bundle_module_dir}")

set(bundle_inputs "$<TARGET_FILE:juicer>")
set(bundle_outputs "${JUICER_STAGE_PREFIX}/${bundle_module_dir}/juicer.ofx")
set(bundle_input_map "${PROJECT_SOURCE_DIR}\n${bundle_module_dir}/juicer.ofx\t$<TARGET_FILE:juicer>\n")

# Record the exact file inputs and outputs alongside each install rule.
function(juicer_install_bundle_files directory)
    cmake_parse_arguments(PARSE_ARGV 1 member "" "RENAME" "")
    set(destination "${JUICER_CONTENTS}/${directory}")
    if(DEFINED member_RENAME)
        install(FILES "${member_UNPARSED_ARGUMENTS}" DESTINATION "${destination}" RENAME "${member_RENAME}")
    else()
        install(FILES ${member_UNPARSED_ARGUMENTS} DESTINATION "${destination}")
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
        find_file(JUICER_${runtime} NAMES "${runtime}"
            PATHS "${CUDAToolkit_BIN_DIR}/x64" "${CUDAToolkit_BIN_DIR}" NO_DEFAULT_PATH REQUIRED)
        juicer_install_bundle_files("${JUICER_ARCH_DIR}" "${JUICER_${runtime}}")
    endforeach()
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP TRUE)
    set(CMAKE_INSTALL_UCRT_LIBRARIES FALSE)
    include(InstallRequiredSystemLibraries)
    juicer_install_bundle_files("${JUICER_ARCH_DIR}" ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS})
endif()

# The verifier needs configured paths only. It derives repository membership
# independently from the resource list and its platform notice inventory.
set(bundle_mapping "${CMAKE_CURRENT_BINARY_DIR}/bundle-inputs.tsv")
file(GENERATE OUTPUT "${bundle_mapping}" CONTENT "${bundle_input_map}")

include("${CMAKE_CURRENT_LIST_DIR}/JuicerResources.cmake")
foreach(resource IN LISTS JUICER_RUNTIME_RESOURCES)
    cmake_path(GET resource PARENT_PATH resource_directory)
    set(destination "Resources")
    if(resource_directory)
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

juicer_install_bundle_files("Legal" LICENSE)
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

# A failed attempt leaves no success stamp. Start clean on retry and only
# replace the distributable archive after tar has finished successfully.
set(bundle_stamp "${CMAKE_CURRENT_BINARY_DIR}/bundle-archive.stamp")
set(bundle_archive "${JUICER_STAGE_PREFIX}/juicer-${JUICER_ARCH_DIR}.tar.gz")
add_custom_command(
    OUTPUT "${bundle_stamp}" "${bundle_archive}" ${bundle_outputs}
    COMMAND "${CMAKE_COMMAND}" -E rm -f "${bundle_stamp}" "${bundle_archive}" "${bundle_archive}.tmp"
    COMMAND "${CMAKE_COMMAND}" -E rm -rf "${JUICER_STAGE_PREFIX}/${JUICER_BUNDLE}"
    COMMAND "${CMAKE_COMMAND}" --install "${CMAKE_BINARY_DIR}" --config "$<CONFIG>" --prefix "${JUICER_STAGE_PREFIX}"
    COMMAND "${CMAKE_COMMAND}" -E chdir "${JUICER_STAGE_PREFIX}"
        "${CMAKE_COMMAND}" -E tar czf "${bundle_archive}.tmp" "${JUICER_BUNDLE}"
    COMMAND "${CMAKE_COMMAND}" -E rename "${bundle_archive}.tmp" "${bundle_archive}"
    COMMAND "${CMAKE_COMMAND}" -E touch "${bundle_stamp}"
    DEPENDS ${bundle_inputs} "${bundle_mapping}" "${CMAKE_CURRENT_BINARY_DIR}/cmake_install.cmake"
        "${CMAKE_CURRENT_LIST_FILE}" "${CMAKE_CURRENT_LIST_DIR}/JuicerResources.cmake"
    VERBATIM USES_TERMINAL)
add_custom_target(bundle-archive DEPENDS "${bundle_stamp}")
