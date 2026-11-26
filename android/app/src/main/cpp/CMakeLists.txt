cmake_minimum_required(VERSION 3.28)
project(inkling_app_jni LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(INKLING_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(INKLING_BUILD_CLI OFF CACHE BOOL "" FORCE)

set(INKLING_NATIVE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../../native")
add_subdirectory("${INKLING_NATIVE_DIR}" build-inkling-app-native)

set(ATLAS_INGINE_VULKAN_DIR
    "${CMAKE_CURRENT_LIST_DIR}/../../../../../../atlas-ingine-vulkan/native"
    CACHE PATH "Path to atlas-ingine-vulkan/native")
set(INGINE_BACKEND "VULKAN" CACHE STRING "" FORCE)
set(INGINE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(INGINE_BUILD_APPS OFF CACHE BOOL "" FORCE)
set(INGINE_ENABLE_KLEIDIAI ON CACHE BOOL "" FORCE)
set(INGINE_KLEIDIAI_SOURCE_DIR
    "${INKLING_NATIVE_DIR}/build-g1-android/_deps/kleidiai-src"
    CACHE PATH "" FORCE)
add_subdirectory("${ATLAS_INGINE_VULKAN_DIR}" build-atlas-ingine-vulkan EXCLUDE_FROM_ALL)

add_library(inkling_app_jni SHARED
  app_jni.cpp
)

target_include_directories(inkling_app_jni SYSTEM PRIVATE
  "${ATLAS_INGINE_VULKAN_DIR}/src"
  "${ATLAS_INGINE_VULKAN_DIR}/include"
)

target_link_libraries(inkling_app_jni PRIVATE
  inkling_core
  ingine_portable
  android
  log
)

target_compile_options(inkling_app_jni PRIVATE
  -Wall -Wextra -Wpedantic -Werror
)

target_link_options(inkling_app_jni PRIVATE
  "-Wl,-z,max-page-size=16384"
)
