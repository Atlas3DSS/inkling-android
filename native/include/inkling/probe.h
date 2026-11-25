#pragma once

#include <cstdint>
#include <string>

namespace inkling {

struct ProbeOptions {
  std::string work_dir = "/tmp";
  std::uint32_t ufs_mb = 16;
  // Safety default: true on Android (__ANDROID__), false on Linux desktop hosts so
  // host builds/tests never probe devbox NVIDIA GPUs unless explicitly forced.
#ifdef __ANDROID__
  bool probe_vulkan = true;
#else
  bool probe_vulkan = false;
#endif
};

std::string run_device_probe_json(const ProbeOptions& opts);

}  // namespace inkling
