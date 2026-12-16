if(NOT TARGET SPIRV-Headers::SPIRV-Headers)
  add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)
  set(_SPIRV_HEADERS_CANDIDATES "")
  if(GGML_VULKAN_SPIRV_INCLUDE_DIR)
    list(APPEND _SPIRV_HEADERS_CANDIDATES "${GGML_VULKAN_SPIRV_INCLUDE_DIR}")
  endif()
  list(APPEND _SPIRV_HEADERS_CANDIDATES
    "${CMAKE_CURRENT_LIST_DIR}/../../third_party/spirv-headers/include"
    "${CMAKE_CURRENT_LIST_DIR}/../../../third_party/spirv-headers/include"
  )
  if(DEFINED CMAKE_ANDROID_NDK AND NOT CMAKE_ANDROID_NDK STREQUAL "")
    list(APPEND _SPIRV_HEADERS_CANDIDATES
      "${CMAKE_ANDROID_NDK}/sources/third_party/shaderc/third_party/spirv-tools/external/spirv-headers/include"
    )
  endif()
  if(DEFINED ANDROID_NDK AND NOT ANDROID_NDK STREQUAL "")
    list(APPEND _SPIRV_HEADERS_CANDIDATES
      "${ANDROID_NDK}/sources/third_party/shaderc/third_party/spirv-tools/external/spirv-headers/include"
    )
  endif()
  if(DEFINED ENV{ANDROID_NDK_HOME} AND NOT "$ENV{ANDROID_NDK_HOME}" STREQUAL "")
    list(APPEND _SPIRV_HEADERS_CANDIDATES
      "$ENV{ANDROID_NDK_HOME}/sources/third_party/shaderc/third_party/spirv-tools/external/spirv-headers/include"
    )
  endif()
  if(DEFINED ENV{ANDROID_NDK_ROOT} AND NOT "$ENV{ANDROID_NDK_ROOT}" STREQUAL "")
    list(APPEND _SPIRV_HEADERS_CANDIDATES
      "$ENV{ANDROID_NDK_ROOT}/sources/third_party/shaderc/third_party/spirv-tools/external/spirv-headers/include"
    )
  endif()
  if(DEFINED ENV{INKLING_ANDROID_SDK} AND NOT "$ENV{INKLING_ANDROID_SDK}" STREQUAL "")
    list(APPEND _SPIRV_HEADERS_CANDIDATES
      "$ENV{INKLING_ANDROID_SDK}/ndk/27.3.13750724/sources/third_party/shaderc/third_party/spirv-tools/external/spirv-headers/include"
    )
  endif()
  foreach(_dir IN LISTS _SPIRV_HEADERS_CANDIDATES)
    if(EXISTS "${_dir}")
      set_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${_dir}"
      )
      break()
    endif()
  endforeach()
  unset(_SPIRV_HEADERS_CANDIDATES)
endif()
set(SPIRV-Headers_FOUND TRUE)
