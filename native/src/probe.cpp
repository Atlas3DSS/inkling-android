#include "inkling/probe.h"
#include "inkling/memory_budget.h"

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>
#include <vector>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

#if defined(__has_include)
#if __has_include(<vulkan/vulkan.h>)
#define INKLING_HAVE_VULKAN_H 1
#define VK_NO_PROTOTYPES 1
#include <vulkan/vulkan.h>
#else
#define INKLING_HAVE_VULKAN_H 0
#endif
#else
#define INKLING_HAVE_VULKAN_H 0
#endif

namespace inkling {
namespace {

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

std::string get_android_prop(const char* name) {
#ifdef __ANDROID__
  char val[PROP_VALUE_MAX] = {};
  int len = __system_property_get(name, val);
  if (len > 0) return std::string(val, static_cast<std::size_t>(len));
#else
  (void)name;
#endif
  return "";
}

std::string read_cpu_features() {
  std::ifstream ifs("/proc/cpuinfo");
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind("Features", 0) == 0 || line.rfind("flags", 0) == 0) {
      const auto pos = line.find(':');
      if (pos != std::string::npos) {
        std::string v = line.substr(pos + 1);
        const auto first = v.find_first_not_of(" \t");
        if (first != std::string::npos) return v.substr(first);
      }
    }
  }
  return "";
}

std::uint64_t read_swap_total_bytes() {
  std::ifstream ifs("/proc/meminfo");
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind("SwapTotal:", 0) == 0) {
      std::istringstream iss(line.substr(10));
      std::uint64_t kb = 0;
      if (iss >> kb) return kb * 1024ull;
    }
  }
  return 0;
}

struct UfsCaseResult {
  std::string name;
  std::size_t block_bytes = 0;
  bool random_access = false;
  bool o_direct = false;
  bool supported = false;
  int err_no = 0;
  std::uint32_t ops = 0;
  std::uint64_t logical_pread_bytes = 0;
  bool proc_io_readable = false;
  std::uint64_t proc_io_read_bytes_delta = 0;
  double throughput_mib_per_s = 0.0;
  double p50_us = 0.0;
  double p95_us = 0.0;
};

UfsCaseResult run_read_bench(const std::string& path, std::uint64_t file_bytes,
                             std::size_t block_bytes, std::uint32_t max_ops,
                             bool random_access, bool o_direct, const char* name) {
  UfsCaseResult r;
  r.name = name;
  r.block_bytes = block_bytes;
  r.random_access = random_access;
  r.o_direct = o_direct;

  int flags = O_RDONLY;
#ifdef O_DIRECT
  if (o_direct) flags |= O_DIRECT;
#else
  if (o_direct) {
    r.supported = false;
    r.err_no = EINVAL;
    return r;
  }
#endif

  const int fd = ::open(path.c_str(), flags);
  if (fd < 0) {
    r.supported = false;
    r.err_no = errno;
    return r;
  }

  void* raw_buf = nullptr;
  if (::posix_memalign(&raw_buf, 4096, block_bytes) != 0 || raw_buf == nullptr) {
    ::close(fd);
    r.supported = false;
    r.err_no = ENOMEM;
    return r;
  }

  const std::uint64_t num_blocks = std::max<std::uint64_t>(1, file_bytes / block_bytes);
  const std::uint32_t n_ops =
      static_cast<std::uint32_t>(std::min<std::uint64_t>(max_ops, num_blocks * 4));
  std::vector<double> lat_us;
  lat_us.reserve(n_ops);

  std::uint64_t rchar0 = 0, rbytes0 = 0, rchar1 = 0, rbytes1 = 0;
  const bool io_ok0 = read_proc_self_io(&rchar0, &rbytes0);

  std::uint64_t total_read = 0;
  std::uint64_t lcg = 0x9e3779b97f4a7c15ull;
  const auto t_start = std::chrono::steady_clock::now();
  for (std::uint32_t i = 0; i < n_ops; ++i) {
    lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
    const std::uint64_t blk = random_access ? ((lcg >> 16) % num_blocks) : (i % num_blocks);
    const std::uint64_t off = blk * block_bytes;

    const auto op0 = std::chrono::steady_clock::now();
    std::size_t done = 0;
    bool ok = true;
    while (done < block_bytes) {
      const ssize_t n = ::pread(fd, static_cast<std::uint8_t*>(raw_buf) + done,
                                block_bytes - done, static_cast<off_t>(off + done));
      if (n < 0) {
        if (errno == EINTR) continue;
        r.err_no = errno;
        ok = false;
        break;
      }
      if (n == 0) {
        r.err_no = EIO;
        ok = false;
        break;
      }
      done += static_cast<std::size_t>(n);
    }
    const auto op1 = std::chrono::steady_clock::now();
    if (!ok) {
      std::free(raw_buf);
      ::close(fd);
      r.supported = false;
      return r;
    }
#ifdef POSIX_FADV_DONTNEED
    if (!o_direct) {
      (void)::posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(block_bytes),
                            POSIX_FADV_DONTNEED);
    }
#endif
    total_read += done;
    lat_us.push_back(std::chrono::duration<double, std::micro>(op1 - op0).count());
  }
  const auto t_end = std::chrono::steady_clock::now();

  const bool io_ok1 = read_proc_self_io(&rchar1, &rbytes1);
  std::free(raw_buf);
  ::close(fd);

  std::sort(lat_us.begin(), lat_us.end());
  const double elapsed_s = std::max(1e-9, std::chrono::duration<double>(t_end - t_start).count());
  r.supported = true;
  r.ops = n_ops;
  r.logical_pread_bytes = total_read;
  r.proc_io_readable = io_ok0 && io_ok1;
  r.proc_io_read_bytes_delta = (r.proc_io_readable && rbytes1 >= rbytes0) ? (rbytes1 - rbytes0) : 0;
  r.throughput_mib_per_s = (static_cast<double>(total_read) / (1024.0 * 1024.0)) / elapsed_s;
  if (!lat_us.empty()) {
    r.p50_us = lat_us[lat_us.size() / 2];
    r.p95_us = lat_us[std::min(lat_us.size() - 1, (lat_us.size() * 95) / 100)];
  }
  return r;
}

std::vector<UfsCaseResult> run_ufs_microbench(const std::string& work_dir, std::uint32_t ufs_mb,
                                              std::string* out_err) {
  std::vector<UfsCaseResult> results;
  if (ufs_mb == 0) return results;

  const std::string tmp_path =
      work_dir + "/.inkling_probe_ufs_" + std::to_string(::getpid()) + ".bin";
  const int fd = ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
  if (fd < 0) {
    if (out_err) *out_err = std::string("create probe file failed: ") + std::strerror(errno);
    return results;
  }

  const std::uint64_t total_bytes = static_cast<std::uint64_t>(ufs_mb) * 1024ull * 1024ull;
  std::vector<std::uint8_t> chunk(1u << 20, 0x5au);
  for (std::uint64_t i = 0; i < chunk.size(); ++i) {
    chunk[i] = static_cast<std::uint8_t>((i * 131u + 17u) & 0xffu);
  }
  std::uint64_t written = 0;
  bool write_ok = true;
  while (written < total_bytes) {
    const std::size_t want = static_cast<std::size_t>(
        std::min<std::uint64_t>(chunk.size(), total_bytes - written));
    const ssize_t n = ::write(fd, chunk.data(), want);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      if (out_err) *out_err = std::string("write probe file failed: ") + std::strerror(errno);
      write_ok = false;
      break;
    }
    written += static_cast<std::size_t>(n);
  }
  if (write_ok) {
    (void)::fsync(fd);
#ifdef POSIX_FADV_DONTNEED
    (void)::posix_fadvise(fd, 0, static_cast<off_t>(total_bytes), POSIX_FADV_DONTNEED);
#endif
  }
  ::close(fd);

  if (write_ok) {
    results.push_back(run_read_bench(tmp_path, total_bytes, 4096, 128, true, false, "rand_4k_pread"));
    results.push_back(run_read_bench(tmp_path, total_bytes, 256u * 1024u, 32, false, false,
                                     "seq_256k_pread"));
    results.push_back(run_read_bench(tmp_path, total_bytes, 256u * 1024u, 32, true, false,
                                     "rand_256k_pread"));
    if (total_bytes >= 3u * 1024u * 1024u) {
      results.push_back(run_read_bench(tmp_path, total_bytes, 3u * 1024u * 1024u, 8, false, false,
                                       "seq_3m_pread"));
      results.push_back(run_read_bench(tmp_path, total_bytes, 3u * 1024u * 1024u, 8, true, false,
                                       "rand_3m_pread"));
    }
    results.push_back(run_read_bench(tmp_path, total_bytes, 256u * 1024u, 16, true, true,
                                     "rand_256k_odirect"));
  }
  ::unlink(tmp_path.c_str());
  return results;
}

void append_opencl_json(std::ostringstream& os, bool probe_gpu) {
  if (!probe_gpu) {
    os << "{\"probed\":false,\"library_found\":false}";
    return;
  }
#ifdef __ANDROID__
  void* lib = ::dlopen("libOpenCL.so", RTLD_LAZY | RTLD_LOCAL);
#else
  void* lib = ::dlopen("libOpenCL.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!lib) lib = ::dlopen("libOpenCL.so", RTLD_LAZY | RTLD_LOCAL);
#endif
  if (!lib) {
    os << "{\"probed\":true,\"library_found\":false}";
    return;
  }
  using clGetPlatformIDsFn = int (*)(std::uint32_t, void**, std::uint32_t*);
  auto fn = reinterpret_cast<clGetPlatformIDsFn>(::dlsym(lib, "clGetPlatformIDs"));
  std::uint32_t n_plat = 0;
  int rc = fn ? fn(0, nullptr, &n_plat) : -1;
  ::dlclose(lib);
  os << "{\"probed\":true,\"library_found\":true,\"clGetPlatformIDs_rc\":" << rc
     << ",\"platform_count\":" << n_plat << "}";
}

void append_vulkan_json(std::ostringstream& os, bool probe_gpu) {
  if (!probe_gpu) {
    os << "{\"vulkan_probe_skipped_host_safety\":true,\"devices\":[]}";
    return;
  }
#if !INKLING_HAVE_VULKAN_H
  os << "{\"vulkan_probe_skipped_host_safety\":false,\"error\":\"vulkan.h not available at compile time\",\"devices\":[]}";
  return;
#else
#ifdef __ANDROID__
  void* lib = ::dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
#else
  void* lib = ::dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!lib) lib = ::dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
#endif
  if (!lib) {
    os << "{\"vulkan_probe_skipped_host_safety\":false,\"error\":\"failed to dlopen libvulkan\",\"devices\":[]}";
    return;
  }
  auto vkGetInstanceProcAddr_fn =
      reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(lib, "vkGetInstanceProcAddr"));
  if (!vkGetInstanceProcAddr_fn) {
    ::dlclose(lib);
    os << "{\"vulkan_probe_skipped_host_safety\":false,\"error\":\"missing vkGetInstanceProcAddr\",\"devices\":[]}";
    return;
  }
  auto vkEnumerateInstanceVersion_fn = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
      vkGetInstanceProcAddr_fn(nullptr, "vkEnumerateInstanceVersion"));
  std::uint32_t inst_api = VK_API_VERSION_1_0;
  if (vkEnumerateInstanceVersion_fn) {
    (void)vkEnumerateInstanceVersion_fn(&inst_api);
  }
  auto vkCreateInstance_fn = reinterpret_cast<PFN_vkCreateInstance>(
      vkGetInstanceProcAddr_fn(nullptr, "vkCreateInstance"));
  if (!vkCreateInstance_fn) {
    ::dlclose(lib);
    os << "{\"vulkan_probe_skipped_host_safety\":false,\"error\":\"missing vkCreateInstance\",\"devices\":[]}";
    return;
  }

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "inkling_probe";
  app.applicationVersion = 1;
  app.apiVersion = (inst_api >= VK_API_VERSION_1_1) ? std::min(inst_api, VK_API_VERSION_1_3)
                                                    : VK_API_VERSION_1_0;
  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;

  VkInstance instance = VK_NULL_HANDLE;
  const VkResult cr = vkCreateInstance_fn(&ici, nullptr, &instance);
  if (cr != VK_SUCCESS || instance == VK_NULL_HANDLE) {
    ::dlclose(lib);
    os << "{\"vulkan_probe_skipped_host_safety\":false,\"instance_api\":" << inst_api
       << ",\"vkCreateInstance_rc\":" << static_cast<int>(cr) << ",\"devices\":[]}";
    return;
  }

  auto vkDestroyInstance_fn = reinterpret_cast<PFN_vkDestroyInstance>(
      vkGetInstanceProcAddr_fn(instance, "vkDestroyInstance"));
  auto vkEnumeratePhysicalDevices_fn = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
      vkGetInstanceProcAddr_fn(instance, "vkEnumeratePhysicalDevices"));
  auto vkGetPhysicalDeviceProperties_fn = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
      vkGetInstanceProcAddr_fn(instance, "vkGetPhysicalDeviceProperties"));
  auto vkGetPhysicalDeviceProperties2_fn = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
      vkGetInstanceProcAddr_fn(instance, "vkGetPhysicalDeviceProperties2"));
  auto vkGetPhysicalDeviceFeatures2_fn = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
      vkGetInstanceProcAddr_fn(instance, "vkGetPhysicalDeviceFeatures2"));
  auto vkGetPhysicalDeviceMemoryProperties_fn =
      reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
          vkGetInstanceProcAddr_fn(instance, "vkGetPhysicalDeviceMemoryProperties"));
  auto vkGetPhysicalDeviceMemoryProperties2_fn =
      reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
          vkGetInstanceProcAddr_fn(instance, "vkGetPhysicalDeviceMemoryProperties2"));
  auto vkEnumerateDeviceExtensionProperties_fn =
      reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
          vkGetInstanceProcAddr_fn(instance, "vkEnumerateDeviceExtensionProperties"));

  std::uint32_t dev_count = 0;
  if (vkEnumeratePhysicalDevices_fn) {
    (void)vkEnumeratePhysicalDevices_fn(instance, &dev_count, nullptr);
  }
  std::vector<VkPhysicalDevice> devs(dev_count);
  if (dev_count > 0 && vkEnumeratePhysicalDevices_fn) {
    (void)vkEnumeratePhysicalDevices_fn(instance, &dev_count, devs.data());
  }

  os << "{\"vulkan_probe_skipped_host_safety\":false,\"instance_api\":" << inst_api
     << ",\"device_count\":" << dev_count << ",\"devices\":[";

  for (std::uint32_t di = 0; di < dev_count; ++di) {
    if (di > 0) os << ",";
    VkPhysicalDevice pd = devs[di];

    VkPhysicalDeviceMaintenance3Properties maint3{};
    maint3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
    VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl{};
    sg_ctrl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    sg_ctrl.pNext = &maint3;
    VkPhysicalDeviceSubgroupProperties sg{};
    sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    sg.pNext = &sg_ctrl;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &sg;

    if (vkGetPhysicalDeviceProperties2_fn && inst_api >= VK_API_VERSION_1_1) {
      vkGetPhysicalDeviceProperties2_fn(pd, &props2);
    } else if (vkGetPhysicalDeviceProperties_fn) {
      vkGetPhysicalDeviceProperties_fn(pd, &props2.properties);
    }

    std::vector<VkExtensionProperties> exts;
    std::uint32_t ext_n = 0;
    if (vkEnumerateDeviceExtensionProperties_fn) {
      (void)vkEnumerateDeviceExtensionProperties_fn(pd, nullptr, &ext_n, nullptr);
      exts.resize(ext_n);
      if (ext_n > 0) (void)vkEnumerateDeviceExtensionProperties_fn(pd, nullptr, &ext_n, exts.data());
    }
    auto has_ext = [&](const char* name) {
      for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
      }
      return false;
    };
    const bool ext_budget = has_ext(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    const bool ext_coop = has_ext("VK_KHR_cooperative_matrix");
    const bool ext_timeline = has_ext("VK_KHR_timeline_semaphore");
    const bool ext_sg_ctrl = has_ext("VK_EXT_subgroup_size_control");
    const bool ext_f16_i8 = has_ext("VK_KHR_shader_float16_int8");
    const bool ext_16bit = has_ext("VK_KHR_16bit_storage");
    const bool ext_8bit = has_ext("VK_KHR_8bit_storage");
    const bool ext_driver_props =
        props2.properties.apiVersion >= VK_API_VERSION_1_2 || has_ext("VK_KHR_driver_properties");

    VkPhysicalDeviceDriverProperties drv_props{};
    drv_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    if (ext_driver_props && vkGetPhysicalDeviceProperties2_fn && inst_api >= VK_API_VERSION_1_1) {
      VkPhysicalDeviceProperties2 p2{};
      p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
      p2.pNext = &drv_props;
      vkGetPhysicalDeviceProperties2_fn(pd, &p2);
    }

    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan11Features f11{};
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    f11.pNext = &f12;
    VkPhysicalDeviceFeatures2 feats2{};
    feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feats2.pNext = &f11;
    if (vkGetPhysicalDeviceFeatures2_fn && props2.properties.apiVersion >= VK_API_VERSION_1_1) {
      vkGetPhysicalDeviceFeatures2_fn(pd, &feats2);
    }

    VkPhysicalDeviceMemoryBudgetPropertiesEXT mem_budget{};
    mem_budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 mem2{};
    mem2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    mem2.pNext = ext_budget ? &mem_budget : nullptr;
    if (vkGetPhysicalDeviceMemoryProperties2_fn && props2.properties.apiVersion >= VK_API_VERSION_1_1) {
      vkGetPhysicalDeviceMemoryProperties2_fn(pd, &mem2);
    } else if (vkGetPhysicalDeviceMemoryProperties_fn) {
      vkGetPhysicalDeviceMemoryProperties_fn(pd, &mem2.memoryProperties);
    }

    const auto& p = props2.properties;
    os << "{\"device_name\":\"" << json_escape(p.deviceName) << "\""
       << ",\"vendor_id\":" << p.vendorID
       << ",\"device_id\":" << p.deviceID
       << ",\"device_type\":" << static_cast<int>(p.deviceType)
       << ",\"api_version\":" << p.apiVersion
       << ",\"driver_version\":" << p.driverVersion
       << ",\"driver_id\":" << static_cast<int>(drv_props.driverID)
       << ",\"driver_name\":\"" << json_escape(drv_props.driverName) << "\""
       << ",\"driver_info\":\"" << json_escape(drv_props.driverInfo) << "\""
       << ",\"max_storage_buffer_range\":" << p.limits.maxStorageBufferRange
       << ",\"max_memory_allocation_size\":" << maint3.maxMemoryAllocationSize
       << ",\"non_coherent_atom_size\":" << p.limits.nonCoherentAtomSize
       << ",\"subgroup_size\":" << sg.subgroupSize
       << ",\"min_subgroup_size\":" << sg_ctrl.minSubgroupSize
       << ",\"max_subgroup_size\":" << sg_ctrl.maxSubgroupSize
       << ",\"ext_memory_budget\":" << (ext_budget ? "true" : "false")
       << ",\"ext_cooperative_matrix\":" << (ext_coop ? "true" : "false")
       << ",\"ext_timeline_semaphore\":" << (ext_timeline ? "true" : "false")
       << ",\"ext_subgroup_size_control\":" << (ext_sg_ctrl ? "true" : "false")
       << ",\"ext_float16_int8\":" << (ext_f16_i8 ? "true" : "false")
       << ",\"ext_16bit_storage\":" << (ext_16bit ? "true" : "false")
       << ",\"ext_8bit_storage\":" << (ext_8bit ? "true" : "false")
       << ",\"feat_shader_float16\":" << (f12.shaderFloat16 ? "true" : "false")
       << ",\"feat_shader_int8\":" << (f12.shaderInt8 ? "true" : "false")
       << ",\"feat_storage_16bit\":" << (f11.storageBuffer16BitAccess ? "true" : "false")
       << ",\"feat_storage_8bit\":" << (f12.storageBuffer8BitAccess ? "true" : "false")
       << ",\"feat_timeline_semaphore\":" << (f12.timelineSemaphore ? "true" : "false")
       << ",\"feat_buffer_device_address\":" << (f12.bufferDeviceAddress ? "true" : "false")
       << ",\"memory_heaps\":[";
    for (std::uint32_t hi = 0; hi < mem2.memoryProperties.memoryHeapCount; ++hi) {
      if (hi > 0) os << ",";
      const auto& h = mem2.memoryProperties.memoryHeaps[hi];
      os << "{\"index\":" << hi
         << ",\"size_bytes\":" << h.size
         << ",\"flags\":" << h.flags
         << ",\"device_local\":" << ((h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? "true" : "false")
         << ",\"heap_budget_bytes\":" << (ext_budget ? mem_budget.heapBudget[hi] : 0)
         << ",\"heap_usage_bytes\":" << (ext_budget ? mem_budget.heapUsage[hi] : 0) << "}";
    }
    os << "],\"memory_types\":[";
    for (std::uint32_t ti = 0; ti < mem2.memoryProperties.memoryTypeCount; ++ti) {
      if (ti > 0) os << ",";
      const auto& t = mem2.memoryProperties.memoryTypes[ti];
      os << "{\"index\":" << ti
         << ",\"heap_index\":" << t.heapIndex
         << ",\"property_flags\":" << t.propertyFlags
         << ",\"device_local\":" << ((t.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? "true" : "false")
         << ",\"host_visible\":" << ((t.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? "true" : "false")
         << ",\"host_coherent\":" << ((t.propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? "true" : "false")
         << ",\"host_cached\":" << ((t.propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? "true" : "false") << "}";
    }
    os << "]}";
  }
  os << "]}";
  if (vkDestroyInstance_fn) vkDestroyInstance_fn(instance, nullptr);
  ::dlclose(lib);
#endif
}

}  // namespace

std::string run_device_probe_json(const ProbeOptions& opts) {
  struct utsname u {};
  (void)::uname(&u);

  const ObservedMemorySnapshot mem = read_linux_proc_observed();
  std::uint64_t rchar = 0, read_bytes = 0;
  const bool io_ok = read_proc_self_io(&rchar, &read_bytes);

  std::string ufs_err;
  const auto ufs_results = run_ufs_microbench(opts.work_dir, opts.ufs_mb, &ufs_err);

  std::ostringstream os;
  os << "{";
  os << "\"probe_version\":1";
  os << ",\"uid\":" << static_cast<long>(::getuid());
  os << ",\"pid\":" << static_cast<long>(::getpid());
  os << ",\"os\":{\"sysname\":\"" << json_escape(u.sysname) << "\",\"machine\":\""
     << json_escape(u.machine) << "\",\"release\":\"" << json_escape(u.release) << "\"}";
  os << ",\"android\":{"
     << "\"ro_product_model\":\"" << json_escape(get_android_prop("ro.product.model")) << "\""
     << ",\"ro_product_vendor_model\":\"" << json_escape(get_android_prop("ro.product.vendor.model")) << "\""
     << ",\"ro_product_device\":\"" << json_escape(get_android_prop("ro.product.device")) << "\""
     << ",\"ro_hardware\":\"" << json_escape(get_android_prop("ro.hardware")) << "\""
     << ",\"ro_soc_manufacturer\":\"" << json_escape(get_android_prop("ro.soc.manufacturer")) << "\""
     << ",\"ro_soc_model\":\"" << json_escape(get_android_prop("ro.soc.model")) << "\""
     << ",\"ro_board_platform\":\"" << json_escape(get_android_prop("ro.board.platform")) << "\""
     << ",\"ro_build_version_release\":\"" << json_escape(get_android_prop("ro.build.version.release")) << "\""
     << ",\"ro_build_version_sdk\":\"" << json_escape(get_android_prop("ro.build.version.sdk")) << "\""
     << ",\"ro_build_display_id\":\"" << json_escape(get_android_prop("ro.build.display.id")) << "\""
     << ",\"ro_build_version_oneui\":\"" << json_escape(get_android_prop("ro.build.version.oneui")) << "\""
     << "}";
  os << ",\"cpu\":{\"nproc\":" << ::sysconf(_SC_NPROCESSORS_ONLN)
     << ",\"features\":\"" << json_escape(read_cpu_features()) << "\"}";
  os << ",\"memory\":{"
     << "\"mem_total_bytes\":" << mem.mem_total_bytes
     << ",\"mem_available_bytes\":" << mem.mem_available_bytes
     << ",\"swap_total_bytes\":" << read_swap_total_bytes()
     << ",\"vm_rss_bytes\":" << mem.vm_rss_bytes
     << ",\"rss_anon_bytes\":" << mem.rss_anon_bytes
     << ",\"rss_file_bytes\":" << mem.rss_file_bytes
     << ",\"rss_shmem_bytes\":" << mem.rss_shmem_bytes
     << ",\"smaps_rollup_readable\":" << (mem.smaps_rollup_readable ? "true" : "false")
     << ",\"pss_total_bytes\":" << mem.pss_total_bytes
     << ",\"private_dirty_bytes\":" << mem.private_dirty_bytes
     << ",\"proc_self_io_readable\":" << (io_ok ? "true" : "false")
     << "}";
  os << ",\"vulkan\":";
  append_vulkan_json(os, opts.probe_vulkan);
  os << ",\"opencl\":";
  append_opencl_json(os, opts.probe_vulkan);
  os << ",\"ufs\":{\"work_dir\":\"" << json_escape(opts.work_dir)
     << "\",\"ufs_mb\":" << opts.ufs_mb
     << ",\"error\":\"" << json_escape(ufs_err) << "\",\"cases\":[";
  for (std::size_t i = 0; i < ufs_results.size(); ++i) {
    if (i > 0) os << ",";
    const auto& c = ufs_results[i];
    os << "{\"name\":\"" << json_escape(c.name) << "\""
       << ",\"block_bytes\":" << c.block_bytes
       << ",\"random_access\":" << (c.random_access ? "true" : "false")
       << ",\"o_direct\":" << (c.o_direct ? "true" : "false")
       << ",\"supported\":" << (c.supported ? "true" : "false")
       << ",\"errno\":" << c.err_no
       << ",\"ops\":" << c.ops
       << ",\"logical_pread_bytes\":" << c.logical_pread_bytes
       << ",\"proc_io_readable\":" << (c.proc_io_readable ? "true" : "false")
       << ",\"proc_io_read_bytes_delta\":" << c.proc_io_read_bytes_delta
       << ",\"throughput_mib_per_s\":" << c.throughput_mib_per_s
       << ",\"p50_us\":" << c.p50_us
       << ",\"p95_us\":" << c.p95_us << "}";
  }
  os << "]}";
  os << "}";
  return os.str();
}

}  // namespace inkling
