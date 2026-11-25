cmake_minimum_required(VERSION 3.22.1)
project(inkling_android_native LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(INKLING_BUILD_TESTS "Build native contract unit tests" ON)
option(INKLING_BUILD_CLI "Build native CLI tools (inkling_galaxy_probe)" ON)
option(INKLING_BUILD_G1 "Build Track 1 G1 llama.cpp runtime and benchmarks" OFF)
set(INKLING_VULKAN_INCLUDE_DIR "" CACHE PATH "Optional Khronos vulkan/vulkan.h include root")
set(INKLING_GLSLC_EXECUTABLE "" CACHE FILEPATH "Optional glslc executable for G1 compute shaders")

find_package(Threads REQUIRED)

add_library(inkling_core STATIC
  src/sha256.cpp
  src/memory_budget.cpp
  src/staging_ring.cpp
  src/kv_checkpoint.cpp
  src/probe.cpp
  src/self_tests.cpp
)

target_include_directories(inkling_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(INKLING_VULKAN_INCLUDE_DIR)
  target_include_directories(inkling_core PRIVATE ${INKLING_VULKAN_INCLUDE_DIR})
  target_compile_definitions(inkling_core PUBLIC INKLING_HAVE_VULKAN_H=1)
else()
  include(CheckIncludeFile)
  check_include_file("vulkan/vulkan.h" INKLING_SYS_VULKAN_H)
  if(INKLING_SYS_VULKAN_H)
    target_compile_definitions(inkling_core PUBLIC INKLING_HAVE_VULKAN_H=1)
  else()
    target_compile_definitions(inkling_core PUBLIC INKLING_HAVE_VULKAN_H=0)
  endif()
endif()

target_compile_options(inkling_core PRIVATE
  -Wall -Wextra -Wpedantic -Werror
)

target_link_libraries(inkling_core PUBLIC
  Threads::Threads
  ${CMAKE_DL_LIBS}
)

if(INKLING_BUILD_CLI)
  add_executable(inkling_galaxy_probe tools/galaxy_probe_main.cpp)
  target_link_libraries(inkling_galaxy_probe PRIVATE inkling_core)
  target_compile_options(inkling_galaxy_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

if(INKLING_BUILD_G1)
  set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp")
  if(NOT EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "Missing third_party/llama.cpp at ${LLAMA_CPP_DIR}")
  endif()

  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
  set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
  set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
  set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)

  add_subdirectory("${LLAMA_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/llama_cpp" EXCLUDE_FROM_ALL)

  add_library(inkling_track1_runtime STATIC
    src/track1_runtime.cpp
  )
  target_include_directories(inkling_track1_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${LLAMA_CPP_DIR}/include
    ${LLAMA_CPP_DIR}/src
    ${LLAMA_CPP_DIR}/ggml/include
    ${LLAMA_CPP_DIR}/tools/mtmd
  )
  if(INKLING_VULKAN_INCLUDE_DIR)
    target_include_directories(inkling_track1_runtime PRIVATE ${INKLING_VULKAN_INCLUDE_DIR})
  endif()
  target_link_libraries(inkling_track1_runtime PUBLIC inkling_core llama ggml mtmd)
  target_compile_options(inkling_track1_runtime PRIVATE -Wall -Wextra -Wpedantic -Werror)

  add_executable(inkling_g1_bench tools/g1_bench_main.cpp)
  target_link_libraries(inkling_g1_bench PRIVATE inkling_track1_runtime)
  target_compile_options(inkling_g1_bench PRIVATE -Wall -Wextra -Wpedantic -Werror)

  if(INKLING_GLSLC_EXECUTABLE)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(SLOT_VERIFY_COMP "${CMAKE_CURRENT_SOURCE_DIR}/shaders/slot_verify.comp")
    set(SLOT_VERIFY_SPV "${CMAKE_CURRENT_BINARY_DIR}/slot_verify.spv")
    set(SLOT_VERIFY_HDR "${CMAKE_CURRENT_BINARY_DIR}/generated/slot_verify_spv.h")

    add_custom_command(
      OUTPUT "${SLOT_VERIFY_SPV}" "${SLOT_VERIFY_HDR}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
      COMMAND "${INKLING_GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O -o "${SLOT_VERIFY_SPV}" "${SLOT_VERIFY_COMP}"
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/spv_to_header.py"
              "${SLOT_VERIFY_SPV}" "${SLOT_VERIFY_HDR}" kSlotVerifySpv
      DEPENDS "${SLOT_VERIFY_COMP}" "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/spv_to_header.py"
      COMMENT "Compiling slot_verify.comp -> slot_verify_spv.h"
      VERBATIM
    )

    add_executable(inkling_g1_vk_slot_lifetime_test
      tools/vk_slot_lifetime_test.cpp
      "${SLOT_VERIFY_HDR}"
    )
    target_include_directories(inkling_g1_vk_slot_lifetime_test PRIVATE
      "${CMAKE_CURRENT_BINARY_DIR}/generated"
    )
    if(INKLING_VULKAN_INCLUDE_DIR)
      target_include_directories(inkling_g1_vk_slot_lifetime_test PRIVATE ${INKLING_VULKAN_INCLUDE_DIR})
    endif()
    target_link_libraries(inkling_g1_vk_slot_lifetime_test PRIVATE inkling_core)
    target_compile_options(inkling_g1_vk_slot_lifetime_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
  endif()
endif()

if(INKLING_BUILD_TESTS)
  enable_testing()

  foreach(t IN ITEMS test_memory_budget test_staging_ring test_kv_checkpoint)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE inkling_core)
    target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME ${t} COMMAND ${t})
  endforeach()

  if(INKLING_BUILD_G1)
    add_executable(test_track1_runtime_accounting tests/test_track1_runtime_accounting.cpp)
    target_link_libraries(test_track1_runtime_accounting PRIVATE inkling_track1_runtime)
    target_compile_options(test_track1_runtime_accounting PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME test_track1_runtime_accounting COMMAND test_track1_runtime_accounting)
  endif()
endif()
