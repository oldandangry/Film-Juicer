# Small native producer for the real bundle rules. No CUDA or render process.
cmake_minimum_required(VERSION 4.3)
project(PackageFixture LANGUAGES CXX)
set(JUICER_NATIVE_SOURCES src/native.cpp)
set(JUICER_HOST_SOURCES src/host.cpp)
set(CUDAToolkit_LIBRARY_ROOT "${PROJECT_SOURCE_DIR}/toolkit")
set(CUDAToolkit_BIN_DIR "${CUDAToolkit_LIBRARY_ROOT}")
add_library(juicer_dependencies INTERFACE)
add_library(juicer_ofx_headers INTERFACE)
include(cmake/JuicerProduct.cmake)
include(cmake/JuicerBundle.cmake)

if(JUICER_RELEASE_CONSUMER)
    add_executable(JuicerProductionPreparedRenderProbe EXCLUDE_FROM_ALL sentinel.cpp)
    add_dependencies(JuicerProductionPreparedRenderProbe bundle-stage)
    if(JUICER_BUILD_BENCHMARKS)
        include(Benchmarks.cmake)
    endif()
else()
    # Change only the generated install program. A second fault interrupts
    # installation. A third obstructs the tar output after installation.
    if(RULE_TOKEN STREQUAL "inactive")
        # The install run skips these rules. One competes for an installed name.
        install(FILES alternate.bin DESTINATION "${JUICER_CONTENTS}/Resources/stale"
            COMPONENT inactive EXCLUDE_FROM_ALL)
        install(FILES alternate.bin DESTINATION "${JUICER_CONTENTS}/Resources/noise"
            RENAME large.bin COMPONENT inactive EXCLUDE_FROM_ALL)
    endif()
    install(CODE "message(STATUS \"rule ${RULE_TOKEN}\")")
    install(CODE "set(fixture_archive juicer-${JUICER_ARCH_DIR}.tar.gz)")
    install(CODE [[
        if(EXISTS "fail-install")
            message(FATAL_ERROR "synthetic install failure")
        endif()
        if(EXISTS "fail-tar")
            file(MAKE_DIRECTORY "${CMAKE_INSTALL_PREFIX}/${fixture_archive}.tmp")
        endif()
        include("${CMAKE_CURRENT_LIST_DIR}/install-hook.cmake" OPTIONAL)
    ]])
endif()
