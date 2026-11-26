cmake_minimum_required(VERSION 3.22.1)
project(inkling_app_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(INKLING_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(INKLING_BUILD_CLI OFF CACHE BOOL "" FORCE)

set(INKLING_NATIVE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../../native")
add_subdirectory("${INKLING_NATIVE_DIR}" build-inkling-app-native)

add_library(inkling_app_jni SHARED
  app_jni.cpp
)

target_link_libraries(inkling_app_jni PRIVATE
  inkling_core
  android
  log
)

target_compile_options(inkling_app_jni PRIVATE
  -Wall -Wextra -Wpedantic -Werror
)
