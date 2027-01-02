include(FetchContent)

if(NOT DEFINED JUICER_TEST_ROOT)
    set(JUICER_TEST_ROOT "${PROJECT_SOURCE_DIR}")
endif()
if(NOT DEFINED JUICER_PRESET_BUILD_DIR)
    set(JUICER_PRESET_BUILD_DIR "${CMAKE_BINARY_DIR}")
endif()

set(JUICER_TEST_BINARY_DIR "${CMAKE_BINARY_DIR}/tests/bin")
set(JUICER_TEST_RESOURCE_DIR "${JUICER_TEST_ROOT}/Resources")
set(JUICER_TEST_RESOURCE_STAGE_DIR "${JUICER_PRESET_BUILD_DIR}/tests/Resources")
string(TOLOWER "${CMAKE_BUILD_TYPE}" JUICER_TEST_CONFIGURATION)
if(WIN32)
    set(JUICER_TEST_PRESET_NAME "windows-clang-${JUICER_TEST_CONFIGURATION}")
else()
    set(JUICER_TEST_PRESET_NAME "linux-${JUICER_TEST_CONFIGURATION}")
endif()
set(JUICER_ORDINARY_FIXTURE
    "${CMAKE_CURRENT_SOURCE_DIR}/ofx/fixtures/spectral-v1/dir-3c/ordinary-${JUICER_TEST_PRESET_NAME}.json")
set(JUICER_TEST_ARTIFACT_ROOT
    "${JUICER_TEST_ROOT}/out/validation/${JUICER_TEST_PRESET_NAME}")
include("${CMAKE_CURRENT_SOURCE_DIR}/ResourceStaging.cmake")
juicer_stage_test_resources("${JUICER_TEST_RESOURCE_DIR}" "${JUICER_TEST_RESOURCE_STAGE_DIR}"
    "${JUICER_PRESET_BUILD_DIR}/tests/resources.stamp")

if(JUICER_BUILD_BENCHMARKS)
    include(Benchmarks.cmake)
endif()
if(NOT BUILD_TESTING)
    return()
endif()

if(JUICER_RELEASE_CONSUMER)
    # CTest can run without an intervening build. Recheck once per selection
    # before any case can load the package or make a private fault layout.
    add_test(NAME Ffi.Host.ReleaseCandidate COMMAND ${JUICER_CANDIDATE_AUDIT})
    set_tests_properties(Ffi.Host.ReleaseCandidate PROPERTIES
        LABELS "host" TIMEOUT 300 FIXTURES_SETUP audited_release)
else()
    find_package(Python3 3.13 EXACT REQUIRED COMPONENTS Interpreter)
endif()

# The static cuFFT archive puts the same 283 MB of vendor kernels in every
# linked test. Share the toolkit library here. The product and its C ABI probe
# keep the static link, and the staged render tests exercise it.
add_library(juicer_test_dependencies INTERFACE)
if(WIN32)
    target_link_libraries(juicer_test_dependencies INTERFACE juicer_dependencies)
else()
    target_link_libraries(juicer_test_dependencies INTERFACE
        Threads::Threads ${CMAKE_DL_LIBS} CUDA::cudart_static CUDA::cufft)
endif()

function(juicer_add_staged_test name)
    add_test(NAME "${name}" ${ARGN})
    if(JUICER_RELEASE_CONSUMER)
        set_tests_properties("${name}" PROPERTIES FIXTURES_REQUIRED audited_release)
    endif()
endfunction()

function(juicer_add_host_test name target)
    add_test(NAME "${name}" COMMAND ${target} ${ARGN})
    set_tests_properties("${name}" PROPERTIES LABELS "host" TIMEOUT 300)
endfunction()

if(WIN32)
    add_executable(JuicerWindowsOfxLoadTests ffi/windows-ofx-load.cpp ofx/context_host.cpp ofx/module_host.cpp)
    target_compile_features(JuicerWindowsOfxLoadTests PRIVATE cxx_std_20)
    target_compile_definitions(JuicerWindowsOfxLoadTests PRIVATE NOMINMAX
        JUICER_EXPECT_STARTUP_TRACE=$<IF:$<CONFIG:Debug>,1,0>)
    target_include_directories(JuicerWindowsOfxLoadTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/ofx")
    target_link_libraries(JuicerWindowsOfxLoadTests PRIVATE juicer_ofx_headers)
    set_target_properties(JuicerWindowsOfxLoadTests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests/windows-load")
    add_dependencies(JuicerWindowsOfxLoadTests bundle-stage)
    juicer_add_host_test(Ofx.Host.WindowsLoad.Vendor JuicerWindowsOfxLoadTests Vendor "${JUICER_cufft64_12.dll}")
    set_tests_properties(Ofx.Host.WindowsLoad.Vendor PROPERTIES WORKING_DIRECTORY "$<TARGET_FILE_DIR:JuicerWindowsOfxLoadTests>")
    foreach(case IN ITEMS CountFirst IndexFirst Concurrent Lifecycle Unicode Preload Missing Export Rebind Suite Property Catalog)
        juicer_add_staged_test("Ofx.Host.WindowsLoad.${case}" COMMAND JuicerWindowsOfxLoadTests "${case}"
            "${JUICER_STAGED_MODULE}"
            "${JUICER_TEST_ARTIFACT_ROOT}")
        set_tests_properties("Ofx.Host.WindowsLoad.${case}" PROPERTIES LABELS "host" TIMEOUT 300
            WORKING_DIRECTORY "$<TARGET_FILE_DIR:JuicerWindowsOfxLoadTests>"
            ENVIRONMENT "JUICER_DIAGNOSTICS=2")
    endforeach()
endif()

add_executable(JuicerOfxAbiTests ffi/ofx_abi_c.c)
set_target_properties(JuicerOfxAbiTests PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_include_directories(JuicerOfxAbiTests PRIVATE "${JUICER_TEST_ROOT}/native")
target_link_libraries(JuicerOfxAbiTests PRIVATE juicer_ofx_headers)
if(WIN32)
    target_compile_options(JuicerOfxAbiTests PRIVATE /W4 /WX)
else()
    target_compile_options(JuicerOfxAbiTests PRIVATE -Wall -Wextra -Werror -pedantic-errors)
endif()
juicer_add_host_test(Ffi.Host.OfxAbi JuicerOfxAbiTests)

set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
if(WIN32)
    set(gtest_force_shared_crt OFF CACHE BOOL "" FORCE)
endif()
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.tar.gz
    URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(googletest)

add_library(juicer_host_gtest_main OBJECT ffi/host_gtest_main.cpp)
target_compile_features(juicer_host_gtest_main PRIVATE cxx_std_20)
target_link_libraries(juicer_host_gtest_main PRIVATE juicer_settings GTest::gtest)


foreach(flags IN ITEMS CMAKE_CUDA_FLAGS CMAKE_CUDA_FLAGS_DEBUG CMAKE_CUDA_FLAGS_RELEASE)
    if("${${flags}}" MATCHES "(^|[ \t\r\n])--?use_fast_math([= \t\r\n]|$)")
        message(FATAL_ERROR "Film-Juicer correctness tests forbid --use_fast_math")
    endif()
endforeach()

include(GoogleTest)
add_executable(JuicerHashContractTests hash/hash_contract_test.cpp
    "${JUICER_TEST_ROOT}/src/Logging.cpp")
target_link_libraries(JuicerHashContractTests PRIVATE juicer_settings GTest::gtest juicer_host_gtest_main)
set_target_properties(JuicerHashContractTests PROPERTIES
    LINKER_LANGUAGE CXX
    RUNTIME_OUTPUT_DIRECTORY "${JUICER_TEST_BINARY_DIR}")
gtest_add_tests(TARGET JuicerHashContractTests EXTRA_ARGS --gtest_fail_if_no_test_selected
    TEST_PREFIX "Hash.Host." TEST_LIST juicer_hash_tests)
set_tests_properties(${juicer_hash_tests} PROPERTIES LABELS "host" TIMEOUT 300)

add_executable(JuicerRenderAssertionTests ofx/render_assertions_test.cpp ofx/render_assertions.cpp)
target_compile_features(JuicerRenderAssertionTests PRIVATE cxx_std_20)
target_link_libraries(JuicerRenderAssertionTests PRIVATE juicer_settings GTest::gtest juicer_host_gtest_main)
juicer_add_host_test(Ofx.Host.RenderAssertions JuicerRenderAssertionTests --gtest_fail_if_no_test_selected)

set(juicer_failure_sources
    "${JUICER_TEST_ROOT}/native/juicer_cuda_api.cpp"
    "${JUICER_TEST_ROOT}/src/ProcessRoot.cpp"
    "${JUICER_TEST_ROOT}/src/Cuda/JuicerCudaDeviceLedger.cpp"
    ffi/failure_points.cpp)
if(WIN32)
    list(APPEND juicer_failure_sources "${JUICER_TEST_ROOT}/src/Cuda/Diffusion/CufftBinding.cpp")
endif()
add_executable(JuicerCudaInspectTests ffi/cuda_inspect_test.cpp ${juicer_failure_sources})
target_compile_definitions(JuicerCudaInspectTests PRIVATE JUICER_FAILURE_TEST_SEAMS=1)
target_link_libraries(JuicerCudaInspectTests PRIVATE juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_test_dependencies GTest::gtest juicer_host_gtest_main)
set_target_properties(JuicerCudaInspectTests PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME Ffi.Host.CudaInspect COMMAND JuicerCudaInspectTests --gtest_fail_if_no_test_selected --gtest_filter=InspectHost.*)
set_tests_properties(Ffi.Host.CudaInspect PROPERTIES LABELS "host" TIMEOUT 300)
# Keep the host binary independent of the NVIDIA driver at load time.
add_executable(JuicerCudaInspectGpuTests ffi/cuda_inspect_test.cpp ${juicer_failure_sources}
    "${JUICER_TEST_ROOT}/src/Cuda/JuicerCudaDriver.cpp")
target_compile_definitions(JuicerCudaInspectGpuTests PRIVATE JUICER_FAILURE_TEST_SEAMS=1)
target_compile_definitions(JuicerCudaInspectGpuTests PRIVATE JUICER_CUDA_INSPECT_GPU_TEST=1 JUICER_DRIVER_BOOTSTRAP_TEST=1)
target_link_libraries(JuicerCudaInspectGpuTests PRIVATE juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_test_dependencies GTest::gtest juicer_host_gtest_main CUDA::cuda_driver)
set_target_properties(JuicerCudaInspectGpuTests PROPERTIES LINKER_LANGUAGE CXX)
add_test(NAME Ffi.Gpu.CudaInspect COMMAND JuicerCudaInspectGpuTests
    --gtest_fail_if_no_test_selected --gtest_filter=InspectGpu.*-InspectGpu.DeviceMismatchWhenTwoDevicesAreAvailable)
set_tests_properties(Ffi.Gpu.CudaInspect PROPERTIES LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
# Keep the two-device requirement visible and independently reportable. Its skip
# remains incomplete evidence on single-device hosts, never an accepted pass.
add_test(NAME Ffi.Gpu.CudaInspect.MultiDevice COMMAND JuicerCudaInspectGpuTests
    --gtest_fail_if_no_test_selected --gtest_filter=InspectGpu.DeviceMismatchWhenTwoDevicesAreAvailable
    --gtest_brief=0 --gtest_color=no --gtest_repeat=1)
# Match the final summary line so failure output after a skip still fails.
set_tests_properties(Ffi.Gpu.CudaInspect.MultiDevice PROPERTIES
    LABELS "gpu;multi-gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu
    SKIP_REGULAR_EXPRESSION "\n\\[  SKIPPED \\] InspectGpu\\.DeviceMismatchWhenTwoDevicesAreAvailable\r?\n$")

add_library(juicer_ofx_test_discovery OBJECT "${PROJECT_SOURCE_DIR}/native/ofx_exports.cpp")
target_link_libraries(juicer_ofx_test_discovery PRIVATE juicer_settings juicer_ofx_headers)

add_executable(JuicerOfxModuleTests ofx/module_test.cpp ofx/module_host.cpp
    ofx/module_diagnostics.cpp ${juicer_failure_sources} "${JUICER_TEST_ROOT}/src/Logging.cpp")
target_compile_features(JuicerOfxModuleTests PRIVATE cxx_std_20)
target_compile_definitions(JuicerOfxModuleTests PRIVATE JUICER_FAILURE_TEST_SEAMS=1 JUICER_LOGGING_TEST_SEAMS=1)
target_include_directories(JuicerOfxModuleTests PRIVATE "${JUICER_TEST_ROOT}/native" "${JUICER_TEST_ROOT}/third_party" "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(JuicerOfxModuleTests PRIVATE juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_test_dependencies juicer_ofx_headers)
set_target_properties(JuicerOfxModuleTests PROPERTIES LINKER_LANGUAGE CXX RUNTIME_OUTPUT_DIRECTORY "${JUICER_TEST_BINARY_DIR}")
add_test(NAME Ofx.Host.Module COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/ofx/module_fixture.py" "$<TARGET_FILE:JuicerOfxModuleTests>"
    "${CMAKE_CURRENT_SOURCE_DIR}/ofx/descriptor_manifest.json" --debug "$<IF:$<CONFIG:Debug>,1,0>")
set_tests_properties(Ofx.Host.Module PROPERTIES LABELS "host" TIMEOUT 300)

add_executable(JuicerOfxContextTests ofx/context_test.cpp ofx/context_host.cpp)
target_compile_features(JuicerOfxContextTests PRIVATE cxx_std_20)
target_include_directories(JuicerOfxContextTests PRIVATE "${JUICER_TEST_ROOT}/native" "${JUICER_TEST_ROOT}/third_party")
target_link_libraries(JuicerOfxContextTests PRIVATE juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_test_dependencies juicer_ofx_headers)
set_target_properties(JuicerOfxContextTests PROPERTIES LINKER_LANGUAGE CXX RUNTIME_OUTPUT_DIRECTORY "${JUICER_TEST_BINARY_DIR}")
add_dependencies(JuicerOfxContextTests juicer_test_resources)
juicer_add_host_test(Ofx.Host.Context JuicerOfxContextTests --reference "${CMAKE_CURRENT_SOURCE_DIR}/ofx/fixtures/s6-d/context.json")
set_tests_properties(Ofx.Host.Context PROPERTIES LABELS "host;boundary")

add_executable(JuicerOfxInstanceTests ofx/instance_test.cpp)
target_compile_features(JuicerOfxInstanceTests PRIVATE cxx_std_20)
target_include_directories(JuicerOfxInstanceTests PRIVATE "${JUICER_TEST_ROOT}/native" "${JUICER_TEST_ROOT}/third_party")
target_link_libraries(JuicerOfxInstanceTests PRIVATE juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_test_dependencies juicer_ofx_headers)
set_target_properties(JuicerOfxInstanceTests PROPERTIES LINKER_LANGUAGE CXX RUNTIME_OUTPUT_DIRECTORY "${JUICER_TEST_BINARY_DIR}")
add_dependencies(JuicerOfxInstanceTests juicer_test_resources)
juicer_add_host_test(Ofx.Host.Instance JuicerOfxInstanceTests
    --reference "${CMAKE_CURRENT_SOURCE_DIR}/ofx/fixtures/s6-d/instance.json")
juicer_add_host_test(Ofx.Host.GrainV2Instance JuicerOfxInstanceTests
    --grain-v2 --reference "${CMAKE_CURRENT_SOURCE_DIR}/ofx/fixtures/s6-d/instance.json")

add_executable(JuicerOfxActionTests ofx/action_test.cpp)
target_compile_features(JuicerOfxActionTests PRIVATE cxx_std_20)
target_include_directories(JuicerOfxActionTests PRIVATE "${JUICER_TEST_ROOT}/native" "${JUICER_TEST_ROOT}/third_party")
target_link_libraries(JuicerOfxActionTests PRIVATE juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_test_dependencies juicer_ofx_headers)
set_target_properties(JuicerOfxActionTests PROPERTIES LINKER_LANGUAGE CXX RUNTIME_OUTPUT_DIRECTORY "${JUICER_TEST_BINARY_DIR}")
add_dependencies(JuicerOfxActionTests juicer_test_resources)
juicer_add_host_test(Ofx.Host.Actions JuicerOfxActionTests --reference "${CMAKE_CURRENT_SOURCE_DIR}/ofx/fixtures/s6-d/actions.json")
set_tests_properties(Ofx.Host.Actions PROPERTIES LABELS "host;boundary")

add_executable(JuicerOfxRenderTests ofx/render_test.cpp)
target_compile_features(JuicerOfxRenderTests PRIVATE cxx_std_20)
target_include_directories(JuicerOfxRenderTests PRIVATE "${JUICER_TEST_ROOT}/native" "${JUICER_TEST_ROOT}/third_party")
target_link_libraries(JuicerOfxRenderTests PRIVATE juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_test_dependencies juicer_ofx_headers)
set_target_properties(JuicerOfxRenderTests PROPERTIES LINKER_LANGUAGE CXX RUNTIME_OUTPUT_DIRECTORY "${JUICER_TEST_BINARY_DIR}")
add_dependencies(JuicerOfxRenderTests juicer_test_resources)
juicer_add_host_test(Ofx.Host.Render JuicerOfxRenderTests
    --reference "${CMAKE_CURRENT_SOURCE_DIR}/ofx/fixtures/s6-d/render.json")

foreach(target IN ITEMS JuicerOfxModuleTests JuicerOfxContextTests JuicerOfxInstanceTests JuicerOfxActionTests JuicerOfxRenderTests)
    target_link_libraries(${target} PRIVATE juicer_ofx_test_discovery)
endforeach()

add_library(juicer_ofx_host_reference OBJECT ofx/host_reference.cpp)
add_library(juicer_ofx_instance_host OBJECT ofx/instance_host.cpp)
foreach(host_objects IN ITEMS juicer_ofx_host_reference juicer_ofx_instance_host)
    target_compile_features(${host_objects} PRIVATE cxx_std_20)
    target_include_directories(${host_objects} PRIVATE "${JUICER_TEST_ROOT}/native" "${JUICER_TEST_ROOT}/third_party")
    target_compile_definitions(${host_objects} PRIVATE JUICER_TEST_PRESET_NAME="${JUICER_TEST_PRESET_NAME}")
    target_link_libraries(${host_objects} PRIVATE juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_test_dependencies juicer_ofx_headers)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # These objects keep the PIE compile model of their executable consumers.
        set_property(TARGET ${host_objects} PROPERTY POSITION_INDEPENDENT_CODE OFF)
        target_compile_options(${host_objects} PRIVATE -fPIE)
    endif()
endforeach()

foreach(reference_target IN ITEMS JuicerOfxContextTests JuicerOfxInstanceTests JuicerOfxActionTests JuicerOfxRenderTests)
    target_link_libraries(${reference_target} PRIVATE juicer_ofx_host_reference)
    target_compile_definitions(${reference_target} PRIVATE
        JUICER_TEST_PRESET_NAME="${JUICER_TEST_PRESET_NAME}")
endforeach()
foreach(instance_target IN ITEMS JuicerOfxInstanceTests JuicerOfxActionTests JuicerOfxRenderTests)
    target_link_libraries(${instance_target} PRIVATE juicer_ofx_instance_host)
endforeach()

add_executable(JuicerScratchRequestTests resource/scratch_request_test.cpp)
target_include_directories(JuicerScratchRequestTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/ffi")
target_link_libraries(JuicerScratchRequestTests PRIVATE juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_test_dependencies GTest::gtest juicer_host_gtest_main)
set_target_properties(JuicerScratchRequestTests PROPERTIES
    LINKER_LANGUAGE CXX RUNTIME_OUTPUT_DIRECTORY "${JUICER_TEST_BINARY_DIR}")
juicer_add_host_test(Resource.Host.ScratchRequest JuicerScratchRequestTests --gtest_fail_if_no_test_selected)

add_executable(JuicerProfileCudaSafetyTests profile/native_cuda_safety_test.cu)
target_compile_definitions(JuicerProfileCudaSafetyTests PRIVATE
    JUICER_DIR_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/dir/reference")
target_link_libraries(JuicerProfileCudaSafetyTests PRIVATE juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_test_dependencies GTest::gtest juicer_host_gtest_main)
if(WIN32)
    target_link_libraries(JuicerProfileCudaSafetyTests PRIVATE CUDA::cudart)
else()
    target_link_libraries(JuicerProfileCudaSafetyTests PRIVATE CUDA::cudart_static)
endif()
set_target_properties(JuicerProfileCudaSafetyTests PROPERTIES
    LINKER_LANGUAGE CXX
    RUNTIME_OUTPUT_DIRECTORY "${JUICER_TEST_BINARY_DIR}")
add_test(NAME Profile.Gpu.NativeSafety COMMAND JuicerProfileCudaSafetyTests --gtest_fail_if_no_test_selected)
set_tests_properties(Profile.Gpu.NativeSafety PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)

juicer_add_staged_test(Ffi.Gpu.ProductionPreparedRender
    COMMAND JuicerProductionPreparedRenderProbe
        "${JUICER_STAGED_MODULE}"
        "${JUICER_STAGE_PREFIX}/${JUICER_BUNDLE}/Contents/Resources"
        "${JUICER_ORDINARY_FIXTURE}"
        "${JUICER_TEST_PRESET_NAME}" --summary)
set_tests_properties(Ffi.Gpu.ProductionPreparedRender PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ofx.Gpu.FrameAndPrintEdits
    COMMAND JuicerProductionPreparedRenderProbe --frame-and-print-edits
        "${JUICER_STAGED_MODULE}"
        "${JUICER_ORDINARY_FIXTURE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/print/preflash-fixtures"
        "${JUICER_TEST_ARTIFACT_ROOT}"
        "${JUICER_TEST_PRESET_NAME}")
set_tests_properties(Ofx.Gpu.FrameAndPrintEdits PROPERTIES LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ffi.Gpu.GrainV2Staged
    COMMAND JuicerProductionPreparedRenderProbe --grain-v2-witness
        "${JUICER_STAGED_MODULE}")
set_tests_properties(Ffi.Gpu.GrainV2Staged PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ofx.Gpu.ThumbnailRecipes
    COMMAND JuicerProductionPreparedRenderProbe --thumbnail-witness
        "${JUICER_STAGED_MODULE}"
        "${JUICER_TEST_ARTIFACT_ROOT}")
set_tests_properties(Ofx.Gpu.ThumbnailRecipes PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ffi.Gpu.GrainV2XtraAndUltraMaxStaged
    COMMAND JuicerProductionPreparedRenderProbe --grain-v2-xtra-ultramax-witness
        "${JUICER_STAGED_MODULE}")
set_tests_properties(Ffi.Gpu.GrainV2XtraAndUltraMaxStaged PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ffi.Gpu.GrainV2VeritaAndVision3Staged
    COMMAND JuicerProductionPreparedRenderProbe --grain-v2-verita-vision3-witness
        "${JUICER_STAGED_MODULE}")
set_tests_properties(Ffi.Gpu.GrainV2VeritaAndVision3Staged PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ffi.Gpu.GrainV2ProviaStaged
    COMMAND JuicerProductionPreparedRenderProbe --grain-v2-provia-witness
        "${JUICER_STAGED_MODULE}")
set_tests_properties(Ffi.Gpu.GrainV2ProviaStaged PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ffi.Gpu.GrainV2EktachromeStaged
    COMMAND JuicerProductionPreparedRenderProbe --grain-v2-ektachrome-witness
        "${JUICER_STAGED_MODULE}")
set_tests_properties(Ffi.Gpu.GrainV2EktachromeStaged PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ffi.Gpu.GrainV2KodachromeStaged
    COMMAND JuicerProductionPreparedRenderProbe --grain-v2-kodachrome-witness
        "${JUICER_STAGED_MODULE}")
set_tests_properties(Ffi.Gpu.GrainV2KodachromeStaged PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ffi.Gpu.GrainV2VelviaStaged
    COMMAND JuicerProductionPreparedRenderProbe --grain-v2-velvia-witness
        "${JUICER_STAGED_MODULE}")
set_tests_properties(Ffi.Gpu.GrainV2VelviaStaged PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ffi.Gpu.GrainV2Vision350DAnd200TStaged
    COMMAND JuicerProductionPreparedRenderProbe --grain-v2-vision3-50d-200t-witness
        "${JUICER_STAGED_MODULE}")
set_tests_properties(Ffi.Gpu.GrainV2Vision350DAnd200TStaged PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ffi.Gpu.GrainV2Portra160Staged
    COMMAND JuicerProductionPreparedRenderProbe --grain-v2-portra-160-witness
        "${JUICER_STAGED_MODULE}")
set_tests_properties(Ffi.Gpu.GrainV2Portra160Staged PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ffi.Gpu.GrainV2Portra800Staged
    COMMAND JuicerProductionPreparedRenderProbe --grain-v2-portra-800-witness
        "${JUICER_STAGED_MODULE}")
set_tests_properties(Ffi.Gpu.GrainV2Portra800Staged PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ffi.Gpu.GrainV2Portra800PushStaged
    COMMAND JuicerProductionPreparedRenderProbe --grain-v2-portra-800-push-witness
        "${JUICER_STAGED_MODULE}")
set_tests_properties(Ffi.Gpu.GrainV2Portra800PushStaged PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ffi.Gpu.PortraPrintDiffusion
    COMMAND JuicerProductionPreparedRenderProbe --portra-print-diffusion
        "${JUICER_STAGED_MODULE}")
set_tests_properties(Ffi.Gpu.PortraPrintDiffusion PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ofx.Gpu.ColourControls
    COMMAND JuicerProductionPreparedRenderProbe --colour-controls
        "${JUICER_STAGED_MODULE}"
        "${JUICER_TEST_ARTIFACT_ROOT}"
        "${JUICER_TEST_ROOT}/rust/film-juicer-core/tests/fixtures/color/extended.json")
set_tests_properties(Ofx.Gpu.ColourControls PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ofx.Gpu.DirControls
    COMMAND JuicerProductionPreparedRenderProbe --dir-controls
        "${JUICER_STAGED_MODULE}"
        "${JUICER_TEST_ARTIFACT_ROOT}")
set_tests_properties(Ofx.Gpu.DirControls PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
juicer_add_staged_test(Ofx.Gpu.FilmProcessing
    COMMAND JuicerProductionPreparedRenderProbe --film-processing
        "${JUICER_STAGED_MODULE}"
        "${JUICER_TEST_ARTIFACT_ROOT}")
set_tests_properties(Ofx.Gpu.FilmProcessing PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)

function(juicer_add_grain_bank_failure_test stock directory profile polarity)
    juicer_add_staged_test(Ffi.Gpu.${stock}BankFailure
        COMMAND JuicerProductionPreparedRenderProbe --grain-bank-failure
            "${JUICER_STAGED_MODULE}"
            "${JUICER_TEST_ARTIFACT_ROOT}" "${directory}" "${profile}" "${polarity}")
    set_tests_properties(Ffi.Gpu.${stock}BankFailure PROPERTIES
        LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
endfunction()
juicer_add_grain_bank_failure_test(Ektar ektar-100 kodak_ektar_100 negative)
juicer_add_grain_bank_failure_test(C200 c200 fujifilm_c200 negative)
juicer_add_grain_bank_failure_test(Pro400H pro-400h fujifilm_pro_400h negative)
juicer_add_grain_bank_failure_test(Xtra400 xtra-400 fujifilm_xtra_400 negative)
juicer_add_grain_bank_failure_test(UltraMax400 ultramax-400 kodak_ultramax_400 negative)
juicer_add_grain_bank_failure_test(Verita200D verita-200d kodak_verita_200d negative)
juicer_add_grain_bank_failure_test(Vision3250D vision3-250d kodak_vision3_250d negative)
juicer_add_grain_bank_failure_test(Vision3500T vision3-500t kodak_vision3_500t negative)
juicer_add_grain_bank_failure_test(Provia100F provia-100f fujifilm_provia_100f positive)
juicer_add_grain_bank_failure_test(Ektachrome100 ektachrome-100 kodak_ektachrome_100 positive)
juicer_add_grain_bank_failure_test(Kodachrome64 kodachrome-64 kodak_kodachrome_64 positive)
juicer_add_grain_bank_failure_test(Velvia100 velvia-100 fujifilm_velvia_100 positive)
juicer_add_grain_bank_failure_test(Vision350D vision3-50d kodak_vision3_50d negative)
juicer_add_grain_bank_failure_test(Vision3200T vision3-200t kodak_vision3_200t negative)
juicer_add_grain_bank_failure_test(Portra160 portra-160 kodak_portra_160 negative)
juicer_add_grain_bank_failure_test(Portra800 portra-800 kodak_portra_800 negative)
juicer_add_grain_bank_failure_test(Portra800Push1 portra-800-push1 kodak_portra_800_push1 negative)
juicer_add_grain_bank_failure_test(Portra800Push2 portra-800-push2 kodak_portra_800_push2 negative)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    juicer_add_staged_test(Ofx.SyntheticHostLifecycle
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/ofx/probe.py"
            "${JUICER_STAGED_MODULE}"
            --expected-descriptor
            "${CMAKE_CURRENT_SOURCE_DIR}/ofx/descriptor_manifest.json")
    set_tests_properties(Ofx.SyntheticHostLifecycle PROPERTIES
        LABELS "host"
        TIMEOUT 300
        ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
endif()

add_executable(JuicerGrainDeltaTests grain/delta_fusion_test.cu)
target_link_libraries(JuicerGrainDeltaTests PRIVATE juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_test_dependencies)
if(WIN32)
    target_link_libraries(JuicerGrainDeltaTests PRIVATE CUDA::cudart)
else()
    target_link_libraries(JuicerGrainDeltaTests PRIVATE CUDA::cudart_static)
endif()
set_target_properties(JuicerGrainDeltaTests PROPERTIES
    LINKER_LANGUAGE CXX
    RUNTIME_OUTPUT_DIRECTORY "${JUICER_TEST_BINARY_DIR}")
add_test(NAME Grain.Gpu.DeltaFusion COMMAND JuicerGrainDeltaTests)
set_tests_properties(Grain.Gpu.DeltaFusion PROPERTIES
    LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)

# The C11 probe exercises discovery only. Loader scenarios cover sibling lookup.
add_dependencies(JuicerProductionOfxProbe bundle-stage)
juicer_add_staged_test(Ffi.Host.ProductionOfx COMMAND JuicerProductionOfxProbe
    "${JUICER_STAGED_MODULE}")
add_test(NAME Ffi.Host.ProductionCudaAbi COMMAND JuicerProductionCudaAbiProbe)
set_tests_properties(Ffi.Host.ProductionOfx Ffi.Host.ProductionCudaAbi PROPERTIES
    LABELS "host" TIMEOUT 300 ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1")

add_executable(JuicerScannerBindingTests scanner/binding_test.cpp)
target_include_directories(JuicerScannerBindingTests PRIVATE "${JUICER_TEST_ROOT}/native")
target_compile_definitions(JuicerScannerBindingTests PRIVATE
    FJ_AP1_OUTPUT_FIXTURE="${JUICER_TEST_ROOT}/rust/film-juicer-core/tests/fixtures/output-color/acescct.json"
    FJ_AP1_BINDING_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/scanner/color-fixtures/ap1-binding.json"
    FJ_SCANNER_BINDING_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/scanner/color-fixtures/scanner-binding-v1.json")
target_link_libraries(JuicerScannerBindingTests PRIVATE
    juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_test_dependencies GTest::gtest juicer_host_gtest_main)
juicer_add_host_test(Scanner.Host.Binding JuicerScannerBindingTests --gtest_fail_if_no_test_selected)

add_executable(JuicerScannerSpectralTests scanner/spectral_xyz_test.cpp scanner/spectral_xyz.cu)
target_compile_definitions(JuicerScannerSpectralTests PRIVATE
    FJ_COLOUR_FIXTURE="${JUICER_TEST_ROOT}/rust/film-juicer-core/tests/fixtures/color/extended.json"
    FJ_AP1_OUTPUT_FIXTURE="${JUICER_TEST_ROOT}/rust/film-juicer-core/tests/fixtures/output-color/acescct.json")
target_link_libraries(JuicerScannerSpectralTests PRIVATE
    juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_test_dependencies GTest::gtest juicer_host_gtest_main)
add_test(NAME Scanner.Gpu.PreGlareXyz COMMAND JuicerScannerSpectralTests --gtest_filter=-ColourTransforms.* --gtest_fail_if_no_test_selected)
add_test(NAME Scanner.Gpu.ColourTransforms COMMAND JuicerScannerSpectralTests --gtest_filter=ColourTransforms.* --gtest_fail_if_no_test_selected)
set_tests_properties(Scanner.Gpu.ColourTransforms PROPERTIES LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
set_tests_properties(Scanner.Gpu.PreGlareXyz PROPERTIES LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)

add_executable(JuicerDirTests dir/activation_test.cu dir/picture_reference.cpp
    "${JUICER_TEST_ROOT}/src/Cuda/Film/DirSpread.cu")
target_include_directories(JuicerDirTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/dir")
target_compile_definitions(JuicerDirTests PRIVATE JUICER_DIR_SPREAD_TESTS=1
    JUICER_DIR_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/dir/reference")
target_link_libraries(JuicerDirTests PRIVATE juicer_core film_juicer_rust
    juicer_cuda_resource_operations juicer_test_dependencies GTest::gtest juicer_host_gtest_main)
if(WIN32)
    target_link_libraries(JuicerDirTests PRIVATE CUDA::cudart)
else()
    target_link_libraries(JuicerDirTests PRIVATE CUDA::cudart_static)
endif()
set_target_properties(JuicerDirTests PROPERTIES LINKER_LANGUAGE CXX
    RUNTIME_OUTPUT_DIRECTORY "${JUICER_TEST_BINARY_DIR}")
add_test(NAME Film.Gpu.Dir COMMAND JuicerDirTests
    --gtest_filter=Dir.*:Reversals/* --gtest_fail_if_no_test_selected)
add_test(NAME Film.Gpu.DirSpread COMMAND JuicerDirTests
    --gtest_filter=DirSpread.* --gtest_fail_if_no_test_selected)
set_tests_properties(Film.Gpu.Dir Film.Gpu.DirSpread PROPERTIES
    LABELS "gpu;reference" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)

add_executable(JuicerTallFrameTests
    "${JUICER_TEST_ROOT}/src/Cuda/Film/DirSource.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Film/DirSpread.cu"
    dir/tall_spread.cpp
    "${JUICER_TEST_ROOT}/src/PreparedCudaFrame.cpp"
    "${JUICER_TEST_ROOT}/src/Cuda/Film/FilmDevelop.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Film/JuicerCudaScatterHalation.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Film/LegacyGrain.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Film/GrainV2.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Scan/PrintGlare.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Scan/PrintDevelop.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Scan/PostEffects.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Scan/FilmDefects.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/JuicerCudaBlur.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Scan/SpectralScan.cu"
    resource/observed_operations.cpp ofx/instance_host.cpp ofx/production_images.cpp
    ofx/tall_frames_test.cpp ofx/tall_frame_pixels.cu scanner/halation_test.cpp scanner/halation_bands_test.cpp)
target_include_directories(JuicerTallFrameTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/dir" "${CMAKE_CURRENT_SOURCE_DIR}/scanner")
target_compile_definitions(JuicerTallFrameTests PRIVATE JUICER_TALL_FRAME_TESTS=1 JUICER_DIR_SPREAD_TESTS=1)
target_link_libraries(JuicerTallFrameTests PRIVATE
    juicer_core film_juicer_rust juicer_test_dependencies juicer_ofx_headers CUDA::cuda_driver
    GTest::gtest juicer_host_gtest_main)
set_target_properties(JuicerTallFrameTests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${JUICER_TEST_BINARY_DIR}")
add_dependencies(JuicerTallFrameTests juicer_test_resources)
foreach(scene IN ITEMS Quality Stock8 Stock35)
    add_test(NAME Ofx.Gpu.TallFrames.Halation.${scene} COMMAND JuicerTallFrameTests
        --gtest_filter=LongHalation.${scene} --gtest_fail_if_no_test_selected)
    set_tests_properties(Ofx.Gpu.TallFrames.Halation.${scene} PROPERTIES
        LABELS "gpu;tall-stress" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
endforeach()
add_test(NAME Ofx.Gpu.TallFrames.Grain.Prepared COMMAND JuicerTallFrameTests
    --gtest_filter=LegacyGrain.PreparedLayers --gtest_fail_if_no_test_selected)
set_tests_properties(Ofx.Gpu.TallFrames.Grain.Prepared PROPERTIES LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
add_test(NAME Ofx.Gpu.TallFrames.Halation.Bands COMMAND JuicerTallFrameTests
    --gtest_filter=HalationBands.Stop:HalationBands.Small --gtest_fail_if_no_test_selected)
set_tests_properties(Ofx.Gpu.TallFrames.Halation.Bands PROPERTIES LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
foreach(route IN ITEMS Direct Print)
    foreach(extent IN ITEMS 8x131070 7x131071 8x131080 8x524280 7x524281 8x1048560 7x1048561 8x1048562
            8x2097120 7x2097121 8x2097122 7x5592405 8x5592406 524281x8 2097121x8)
        add_test(NAME Ofx.Gpu.TallFrames.${route}.${extent}
            COMMAND JuicerTallFrameTests --gtest_filter=Real/TallPicture.${route}/${extent} --gtest_fail_if_no_test_selected)
        set_tests_properties(Ofx.Gpu.TallFrames.${route}.${extent} PROPERTIES
            LABELS "gpu;tall-stress" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
    endforeach()
    add_test(NAME Ofx.Gpu.TallFrames.${route}.Ordinary
        COMMAND JuicerTallFrameTests --gtest_filter=TallFrames.${route}* --gtest_fail_if_no_test_selected)
    set_tests_properties(Ofx.Gpu.TallFrames.${route}.Ordinary PROPERTIES
        LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)
endforeach()

# Route tests supply observed entry and launch objects instead of extracting
# their uninstrumented copies from juicer_core. The module uses the archive.
add_executable(JuicerScannerRouteTests
    ${juicer_failure_sources}
    "${JUICER_TEST_ROOT}/src/RenderValues.cpp"
    "${JUICER_TEST_ROOT}/src/PreparedCudaFrame.cpp"
    "${JUICER_TEST_ROOT}/src/Cuda/Resources/RouteResources.cpp"
    "${JUICER_TEST_ROOT}/src/Cuda/Resources/PinnedUploadPool.cpp"
    "${JUICER_TEST_ROOT}/src/Cuda/JuicerCudaFilmPayloads.cpp"
    "${JUICER_TEST_ROOT}/src/Cuda/Executor/FilmStages.cpp"
    "${JUICER_TEST_ROOT}/src/Cuda/Film/DirSource.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Film/DirSpread.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Film/JuicerCudaScatterHalation.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Film/FilmDevelop.cu"
    dir/picture_reference.cpp dir/picture_test.cpp
    scanner/halation_test.cpp
    "${JUICER_TEST_ROOT}/src/Cuda/Executor/ScanStages.cpp"
    "${JUICER_TEST_ROOT}/src/Cuda/Diffusion/DiffusionCache.cpp"
    "${JUICER_TEST_ROOT}/src/Cuda/Diffusion/JuicerCudaDiffusion.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Scan/PrintDevelop.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Scan/SpectralScan.cu"
    "${JUICER_TEST_ROOT}/src/Cuda/Resources/Lifecycle.cpp"
    "${JUICER_TEST_ROOT}/src/PreparedCudaFrameViews.cpp"
    scanner/routes_test.cpp scanner/post_effects_test.cpp resource/allocation_fault.cpp resource/observed_operations.cpp
    ofx/cancellation_test.cpp ofx/instance_host.cpp ofx/production_images.cpp)
if(NOT MSVC)
    set_property(SOURCE dir/picture_reference.cpp dir/tall_spread.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()
target_include_directories(JuicerScannerRouteTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/dir" "${CMAKE_CURRENT_SOURCE_DIR}/scanner" "${CMAKE_CURRENT_SOURCE_DIR}/resource")
target_compile_definitions(JuicerScannerRouteTests PRIVATE
    JUICER_FAILURE_TEST_SEAMS=1
    JUICER_TEST_SEAMS=1
    JUICER_DIR_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/dir/reference"
    JUICER_DIR_LAYOUT_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/dir/reference/layouts.json"
    JUICER_DIFFUSION_FRAME_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/diffusion/frame-fixtures/native-payload.json")
target_link_libraries(JuicerScannerRouteTests PRIVATE
    juicer_core film_juicer_rust juicer_test_dependencies juicer_ofx_headers CUDA::cuda_driver
    GTest::gtest juicer_host_gtest_main)
set_target_properties(JuicerScannerRouteTests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${JUICER_TEST_BINARY_DIR}")
add_dependencies(JuicerScannerRouteTests juicer_test_resources)
if(JUICER_TEST_CONFIGURATION STREQUAL "debug")
    # Keep the real sink for route tracing while the linked fixture supplies
    # the public logging entry points for direct exception injection.
    add_library(juicer_scanner_trace_sink OBJECT "${JUICER_TEST_ROOT}/src/Logging.cpp")
    target_compile_definitions(juicer_scanner_trace_sink PRIVATE JuicerLogging=JuicerScannerTrace)
    target_link_libraries(juicer_scanner_trace_sink PRIVATE juicer_settings)
    target_link_libraries(JuicerScannerRouteTests PRIVATE juicer_scanner_trace_sink)
    add_test(NAME Scanner.Gpu.Routes
        COMMAND "${CMAKE_COMMAND}"
            "-DSCANNER_TEST=$<TARGET_FILE:JuicerScannerRouteTests>"
            "-DSCANNER_TRACE=${CMAKE_CURRENT_BINARY_DIR}/scanner-routes.log"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scanner/check_routes.cmake")
else()
    add_test(NAME Scanner.Gpu.Routes COMMAND JuicerScannerRouteTests --gtest_filter=-DirLayouts.* --gtest_fail_if_no_test_selected)
endif()
if(WIN32)
    # Generating code for the driver takes nearly all of this link. Reuse it
    # when only product objects change. No product or probe link has a cache.
    target_link_options(JuicerScannerRouteTests PRIVATE
        "LINKER:/lldltocache:${CMAKE_CURRENT_BINARY_DIR}/lto-cache"
        "LINKER:/lldltocachepolicy:cache_size_bytes=512m")
endif()
add_test(NAME Scanner.Gpu.DirLayouts COMMAND JuicerScannerRouteTests --gtest_filter=DirLayouts.* --gtest_fail_if_no_test_selected)
set_tests_properties(Scanner.Gpu.Routes Scanner.Gpu.DirLayouts PROPERTIES LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)

add_executable(JuicerPinnedUploadTests
    resource/pinned_upload_test.cpp resource/observed_operations.cpp resource/allocation_fault.cpp)
target_compile_definitions(JuicerPinnedUploadTests PRIVATE
    JUICER_TEST_PRESET_NAME="${JUICER_TEST_PRESET_NAME}"
    JUICER_PREFLASH_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/print/preflash-fixtures"
    JUICER_DIR_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/dir/reference"
    JUICER_DIR_LAYOUT_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/dir/reference/layouts.json")
target_link_libraries(JuicerPinnedUploadTests PRIVATE
    juicer_core film_juicer_rust juicer_test_dependencies CUDA::cuda_driver GTest::gtest juicer_host_gtest_main)
add_test(NAME Resource.Gpu.PinnedUpload COMMAND JuicerPinnedUploadTests --gtest_fail_if_no_test_selected)
set_tests_properties(Resource.Gpu.PinnedUpload PROPERTIES LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)

add_executable(JuicerDeferredDestroyTests resource/deferred_destroy_test.cpp
    resource/allocation_fault.cpp ffi/failure_points.cpp
    "${JUICER_TEST_ROOT}/src/Cuda/JuicerCudaDeviceLedger.cpp")
target_compile_definitions(JuicerDeferredDestroyTests PRIVATE JUICER_FAILURE_TEST_SEAMS=1)
target_link_libraries(JuicerDeferredDestroyTests PRIVATE
    juicer_core film_juicer_rust juicer_test_dependencies CUDA::cuda_driver)
add_test(NAME Resource.Gpu.DeferredDestroy COMMAND JuicerDeferredDestroyTests)
set_tests_properties(Resource.Gpu.DeferredDestroy PROPERTIES LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)

add_executable(JuicerGrainOfxApertureTests
    grain/film_apertures_test.cpp grain/film_bank.cpp grain/film_oracle.cpp)
target_compile_definitions(JuicerGrainOfxApertureTests PRIVATE
    JUICER_GRAIN_TEST_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/portra-400"
    JUICER_GRAIN_TEST_TABLES="${CMAKE_CURRENT_SOURCE_DIR}/grain/portra-table-fixtures"
    JUICER_GRAIN_GOLD_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/gold-200"
    JUICER_GRAIN_GOLD_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/gold-reference"
    JUICER_GRAIN_EKTAR_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/ektar-100"
    JUICER_GRAIN_EKTAR_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/ektar-reference"
    JUICER_GRAIN_C200_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/c200"
    JUICER_GRAIN_C200_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/c200-reference"
    JUICER_GRAIN_PRO_400H_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/pro-400h"
    JUICER_GRAIN_PRO_400H_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/pro-400h-reference"
    JUICER_GRAIN_XTRA_400_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/xtra-400"
    JUICER_GRAIN_XTRA_400_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/xtra-400-reference"
    JUICER_GRAIN_ULTRAMAX_400_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/ultramax-400"
    JUICER_GRAIN_ULTRAMAX_400_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/ultramax-400-reference"
    JUICER_GRAIN_VERITA_200D_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/verita-200d"
    JUICER_GRAIN_VERITA_200D_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/verita-200d-reference"
    JUICER_GRAIN_VISION3_250D_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/vision3-250d"
    JUICER_GRAIN_VISION3_250D_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/vision3-250d-reference"
    JUICER_GRAIN_VISION3_500T_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/vision3-500t"
    JUICER_GRAIN_VISION3_500T_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/vision3-500t-reference"
    JUICER_GRAIN_PROVIA_100F_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/provia-100f"
    JUICER_GRAIN_PROVIA_100F_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/provia-100f-reference"
    JUICER_GRAIN_EKTACHROME_100_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/ektachrome-100"
    JUICER_GRAIN_EKTACHROME_100_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/ektachrome-100-reference"
    JUICER_GRAIN_KODACHROME_64_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/kodachrome-64"
    JUICER_GRAIN_KODACHROME_64_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/kodachrome-64-reference"
    JUICER_GRAIN_VELVIA_100_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/velvia-100"
    JUICER_GRAIN_VELVIA_100_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/velvia-100-reference"
    JUICER_GRAIN_VISION3_50D_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/vision3-50d"
    JUICER_GRAIN_VISION3_50D_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/vision3-50d-reference"
    JUICER_GRAIN_VISION3_200T_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/vision3-200t"
    JUICER_GRAIN_VISION3_200T_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/vision3-200t-reference"
    JUICER_GRAIN_PORTRA_160_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/portra-160"
    JUICER_GRAIN_PORTRA_160_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/portra-160-reference"
    JUICER_GRAIN_PORTRA_800_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/portra-800"
    JUICER_GRAIN_PORTRA_800_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/portra-800-reference"
    JUICER_GRAIN_PORTRA_800_PUSH1_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/portra-800-push1"
    JUICER_GRAIN_PORTRA_800_PUSH1_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/portra-800-push1-reference"
    JUICER_GRAIN_PORTRA_800_PUSH2_BANK="${JUICER_TEST_RESOURCE_DIR}/grain/portra-800-push2"
    JUICER_GRAIN_PORTRA_800_PUSH2_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/grain/portra-800-push2-reference"
    JUICER_GRAIN_APERTURE_WIRE="${CMAKE_CURRENT_SOURCE_DIR}/grain/film-aperture-geometry.txt")
target_link_libraries(JuicerGrainOfxApertureTests PRIVATE
    juicer_core film_juicer_rust juicer_cuda_resource_operations juicer_test_dependencies
    CUDA::cuda_driver GTest::gtest juicer_host_gtest_main)
add_test(NAME Grain.Gpu.V2OfxApertures COMMAND JuicerGrainOfxApertureTests --gtest_fail_if_no_test_selected)
set_tests_properties(Grain.Gpu.V2OfxApertures PROPERTIES LABELS "gpu" TIMEOUT 300 RESOURCE_LOCK juicer_gpu)

if(WIN32)
    juicer_stage_cufft(juicer_tests_cufft "${CMAKE_BINARY_DIR}/tests")
    foreach(target IN ITEMS JuicerCudaInspectTests JuicerCudaInspectGpuTests JuicerDeferredDestroyTests JuicerGrainOfxApertureTests)
        add_dependencies(${target} juicer_tests_cufft)
    endforeach()
    foreach(target IN ITEMS JuicerOfxModuleTests JuicerOfxContextTests JuicerOfxInstanceTests JuicerOfxActionTests JuicerOfxRenderTests JuicerScannerRouteTests JuicerTallFrameTests)
        add_dependencies(${target} juicer_bin_cufft)
    endforeach()
endif()
