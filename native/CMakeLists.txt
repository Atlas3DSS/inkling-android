cmake_minimum_required(VERSION 3.22.1)
project(inkling_android_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(INKLING_BUILD_TESTS "Build native contract unit tests" ON)
option(INKLING_BUILD_CLI "Build native CLI tools (inkling_galaxy_probe)" ON)
set(INKLING_VULKAN_INCLUDE_DIR "" CACHE PATH "Optional Khronos vulkan/vulkan.h include root")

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

if(INKLING_BUILD_TESTS)
  enable_testing()

  foreach(t IN ITEMS test_memory_budget test_staging_ring test_kv_checkpoint)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE inkling_core)
    target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME ${t} COMMAND ${t})
  endforeach()
endif()
