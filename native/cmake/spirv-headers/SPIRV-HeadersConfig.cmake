if(NOT TARGET SPIRV-Headers::SPIRV-Headers)
  add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)
  if(GGML_VULKAN_SPIRV_INCLUDE_DIR)
    set_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${GGML_VULKAN_SPIRV_INCLUDE_DIR}"
    )
  elseif(EXISTS "/home/orwel/.local/opt/inkling-android-sdk/ndk/27.3.13750724/sources/third_party/shaderc/third_party/spirv-tools/external/spirv-headers/include")
    set_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "/home/orwel/.local/opt/inkling-android-sdk/ndk/27.3.13750724/sources/third_party/shaderc/third_party/spirv-tools/external/spirv-headers/include"
    )
  endif()
endif()
set(SPIRV-Headers_FOUND TRUE)
