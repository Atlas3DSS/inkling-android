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

# Tier 1 Fast Talker JNI library (`libfast_talker_jni.so`): links prebuilt ARM64 KleidiAI
# llama.cpp static archives in complete symbol isolation from `libinkling_app_jni.so`.
set(LLAMA_FASTTALKER_SRC_DIR
    "${CMAKE_CURRENT_LIST_DIR}/../../../../../../llama.cpp-inkling2-mini"
    CACHE PATH "Path to llama.cpp-inkling2-mini source")
set(LLAMA_FASTTALKER_BUILD_DIR
    "${LLAMA_FASTTALKER_SRC_DIR}/build-android-arm64-fasttalker"
    CACHE PATH "Path to ARM64 KleidiAI llama.cpp static build")

if(EXISTS "${LLAMA_FASTTALKER_BUILD_DIR}/src/libllama.a")
  add_library(fast_talker_jni SHARED
    fast_talker_jni.cpp
  )
  target_include_directories(fast_talker_jni SYSTEM PRIVATE
    "${LLAMA_FASTTALKER_SRC_DIR}/include"
    "${LLAMA_FASTTALKER_SRC_DIR}/ggml/include"
    "${LLAMA_FASTTALKER_SRC_DIR}/common"
  )
  target_link_libraries(fast_talker_jni PRIVATE
    "${LLAMA_FASTTALKER_BUILD_DIR}/common/libllama-common.a"
    "${LLAMA_FASTTALKER_BUILD_DIR}/common/libllama-common-base.a"
    "${LLAMA_FASTTALKER_BUILD_DIR}/src/libllama.a"
    "${LLAMA_FASTTALKER_BUILD_DIR}/ggml/src/libggml.a"
    "${LLAMA_FASTTALKER_BUILD_DIR}/ggml/src/libggml-cpu.a"
    "${LLAMA_FASTTALKER_BUILD_DIR}/ggml/src/libggml-base.a"
    "${LLAMA_FASTTALKER_BUILD_DIR}/_deps/kleidiai-build/libkleidiai.a"
    android
    log
    m
  )
  target_compile_options(fast_talker_jni PRIVATE
    -O3 -fvisibility=hidden -Wall -Wextra
  )
  target_link_options(fast_talker_jni PRIVATE
    "-Wl,-z,max-page-size=16384"
    "-Wl,--gc-sections"
    "-Wl,--exclude-libs,ALL"
  )
endif()
