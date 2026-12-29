# The package identity covers this project's headers and Cargo workspace.
# Resolve aliases before either module constructs its commands or include paths.
file(REAL_PATH "${PROJECT_SOURCE_DIR}" project_root)
foreach(root IN ITEMS JUICER_SETTINGS_ROOT JUICER_RUST_SOURCE_DIR)
    if(DEFINED ${root})
        file(REAL_PATH "${${root}}" requested_root BASE_DIRECTORY "${PROJECT_SOURCE_DIR}")
        if(NOT requested_root STREQUAL project_root)
            message(FATAL_ERROR "${root} must resolve to the project root ${PROJECT_SOURCE_DIR}")
        endif()
    endif()
    set(${root} "${PROJECT_SOURCE_DIR}")
endforeach()

set(JUICER_RELEASE_CONSUMER OFF)
if(CMAKE_BUILD_TYPE STREQUAL "Release" AND (BUILD_TESTING OR JUICER_BUILD_BENCHMARKS))
    set(JUICER_RELEASE_CONSUMER ON)
endif()
# Let scripts/check.py identify the scope of this configuration's compile database.
set(JUICER_RELEASE_CONSUMER "${JUICER_RELEASE_CONSUMER}" CACHE INTERNAL "Imports production archives")
include("${CMAKE_CURRENT_LIST_DIR}/JuicerSettings.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/JuicerRust.cmake")

if(JUICER_RELEASE_CONSUMER)
    add_custom_target(juicer_analysis_inputs
        COMMAND "${CMAKE_COMMAND}" -E echo
            "Release consumers lack production compile commands. Use Release with testing and benchmarks OFF or Debug with testing ON."
        COMMAND "${CMAKE_COMMAND}" -E false VERBATIM)

    # Linked fixtures use the OFF archives. Do not define any production
    # compiler, module linker or install target in the consuming graph.
    foreach(library IN ITEMS juicer_core juicer_cuda_resource_operations)
        add_library(${library} STATIC IMPORTED GLOBAL)
        set_target_properties(${library} PROPERTIES
            IMPORTED_LOCATION "${CMAKE_BINARY_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}${library}${CMAKE_STATIC_LIBRARY_SUFFIX}")
    endforeach()
    target_link_libraries(juicer_core INTERFACE juicer_settings juicer_ofx_headers)
    # The archive holds CUDA objects. Naming both languages gives its consumers
    # the producer's link line, so a role switch does not relink the ABI probe.
    set_property(TARGET juicer_core PROPERTY IMPORTED_LINK_INTERFACE_LANGUAGES CXX CUDA)
else()
    add_library(juicer_native OBJECT ${JUICER_NATIVE_SOURCES})
    target_link_libraries(juicer_native PRIVATE juicer_settings)
    add_library(juicer_host OBJECT ${JUICER_HOST_SOURCES})
    target_link_libraries(juicer_host PRIVATE juicer_settings)

    # Compiler analysis consumes the same native objects and Rust archive as the product.
    add_custom_target(juicer_analysis_inputs)
    add_dependencies(juicer_analysis_inputs juicer_native juicer_host juicer_rust_production_build)

    # Share the native owners between the OFX module and native tests.
    add_library(juicer_core STATIC
        $<TARGET_OBJECTS:juicer_native>
        $<TARGET_OBJECTS:juicer_host>)
    target_link_libraries(juicer_core PUBLIC juicer_settings juicer_ofx_headers)
    set_target_properties(juicer_core PROPERTIES LINKER_LANGUAGE CXX)

    add_library(juicer_cuda_resource_operations STATIC src/Cuda/JuicerCudaResourceOperations.cpp)
    target_link_libraries(juicer_cuda_resource_operations PRIVATE juicer_settings)

    add_library(juicer MODULE native/ofx_exports.cpp)
    target_link_libraries(juicer PRIVATE juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_dependencies)
    set_target_properties(juicer PROPERTIES PREFIX "" SUFFIX ".ofx" LINKER_LANGUAGE CXX)
    if(WIN32)
        target_compile_definitions(juicer PRIVATE _WINDLL)
    elseif(UNIX)
        # Native stage launchers call kernels in their own translation unit.
        # Resolve static cuFFT device symbols at the final module link.
        set_property(TARGET juicer PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
        target_link_options(juicer PRIVATE
            -static-libstdc++ -static-libgcc
            "LINKER:--version-script=${PROJECT_SOURCE_DIR}/cmake/juicer.exports"
            "LINKER:--exclude-libs,ALL" "LINKER:--no-undefined")
        set_property(TARGET juicer APPEND PROPERTY LINK_DEPENDS "${PROJECT_SOURCE_DIR}/cmake/juicer.exports")
    endif()
endif()
