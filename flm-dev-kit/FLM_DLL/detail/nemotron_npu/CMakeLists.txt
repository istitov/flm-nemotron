# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.22)
project(nemotron_npu LANGUAGES CXX)
option(FLM_USE_HRX "Build against HRX instead of XRT" OFF)
set(kit "${CMAKE_CURRENT_SOURCE_DIR}/../..")
if(FLM_USE_HRX)
    include("${kit}/cmake/flm_hrx.cmake")
else()
    include("${kit}/cmake/flm_xrt_win.cmake")
endif()
# MSVC uses the ordinary FLM assembler and the selected XRT or HRX runtime.
# Only the Linux XRT Makefile embeds a preassembled program table.
add_library(nemotron_npu SHARED native/runner.cpp nano.cpp)
target_compile_features(nemotron_npu PRIVATE cxx_std_20)
target_compile_definitions(nemotron_npu PRIVATE
    NEMOTRON_EXPORTS NANO_SHARED NANO_PREVIEW NANO_RESIDENT NANO_ONE_LAYOUT
    NANO_FLOOR_LIMBS NANO_ALIGNED DISABLE_ABI_CHECK=1 USEAVX2=1
    _ENABLE_EXTENDED_ALIGNED_STORAGE __WINDOWS__ NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(nemotron_npu PRIVATE . native ../q4nx
    "${kit}/include" "${kit}/../FLM_Xclbin/Dequant_mix_MM/host")
set_target_properties(nemotron_npu PROPERTIES
    MSVC_RUNTIME_LIBRARY "MultiThreadedDLL"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${kit}/build/nemotron_npu/lib"
    ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${kit}/build/nemotron_npu/lib")
target_compile_options(nemotron_npu PRIVATE /arch:AVX512 /O2 /fp:precise /FIclimits /bigobj /EHsc)
target_link_libraries(nemotron_npu PRIVATE "${kit}/build/lib/q4_npu_eXpress.lib")
if(FLM_USE_HRX)
    target_link_libraries(nemotron_npu PRIVATE ${HRX_LIBRARIES})
else()
    target_include_directories(nemotron_npu PRIVATE "${XRT_INCLUDE_DIR}" "${FLM_BOOST_INCLUDE_DIR}")
    target_link_directories(nemotron_npu PRIVATE "${XRT_LIB_DIR}" "${FLM_AIEBU_LIB_DIR}")
    target_link_libraries(nemotron_npu PRIVATE xrt_coreutil aiebu_static)
endif()
add_custom_command(TARGET nemotron_npu POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${kit}/build/lib"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:nemotron_npu>" "$<TARGET_LINKER_FILE:nemotron_npu>" "${kit}/build/lib"
    VERBATIM)
