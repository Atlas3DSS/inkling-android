#include "inkling/track1_runtime.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "llama-inkling-disk.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

#if INKLING_HAVE_VULKAN_H
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#endif

namespace inkling {
namespace {

namespace fs = std::filesystem;

constexpr std::uint64_t kMiB = 1024ull * 1024ull;
constexpr std::size_t kDirectIoAlign = 4096u;
constexpr std::size_t kDirectIoBounceBytes = 8ull * 1024ull * 1024ull;

double elapsed_ms(std::chrono::steady_clock::time_point t0,
                  std::chrono::steady_clock::time_point t1) noexcept {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::string json_esc(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char ch : s) {
    switch (ch) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (ch < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", ch);
          out += buf;
        } else {
          out.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  return out;
}

void quiet_llama_log_cb(enum ggml_log_level level, const char* text, void* user_data) {
  (void)user_data;
  if (level >= GGML_LOG_LEVEL_ERROR && text != nullptr) {
    std::fprintf(stderr, "%s", text);
  }
}

bool pread_fd_exact(int fd, std::uint64_t offset, std::size_t len, void* dst, bool fadvise_dontneed) {
  auto* p = static_cast<std::uint8_t*>(dst);
  std::size_t done = 0;
  while (done < len) {
    const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) {
      return false;
    }
    done += static_cast<std::size_t>(n);
  }
#ifdef POSIX_FADV_DONTNEED
  if (fadvise_dontneed && len > 0) {
    (void)::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(len),
                          POSIX_FADV_DONTNEED);
  }
#else
  (void)fadvise_dontneed;
#endif
  return true;
}

struct DiskIoRuntime {
  std::shared_ptr<PackHandle> pack;
  int odirect_fd = -1;
  void* bounce_buf = nullptr;
  std::size_t bounce_cap = 0;
  bool use_odirect = false;
  bool fadvise_dontneed = false;
  bool track_infer_counters = false;

  std::mutex io_mu;
  std::atomic<std::uint64_t> infer_logical_pread_bytes{0};
  std::atomic<std::uint64_t> infer_odirect_aligned_bytes{0};
  std::atomic<std::uint64_t> infer_stage_calls{0};
  std::atomic<std::uint64_t> infer_staged_experts{0};
  std::atomic<std::uint64_t> moe_hits{0};
  std::atomic<std::uint64_t> moe_misses{0};
  std::atomic<std::uint64_t> moe_cold_fetches{0};

  ~DiskIoRuntime() {
    if (odirect_fd >= 0) {
      ::close(odirect_fd);
      odirect_fd = -1;
    }
    if (bounce_buf != nullptr) {
      std::free(bounce_buf);
      bounce_buf = nullptr;
    }
  }

  bool init(const std::string& path, const std::shared_ptr<PackHandle>& p, bool request_odirect,
            bool dontneed) {
    pack = p;
    fadvise_dontneed = dontneed;
    if (!request_odirect || !pack) {
      return true;
    }
    struct stat st_pack {};
    if (::fstat(pack->fd(), &st_pack) != 0) {
      return true;
    }
    const int dfd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (dfd < 0) {
      return true;  // Graceful fallback to buffered pread + fadvise.
    }
    struct stat st_dir {};
    if (::fstat(dfd, &st_dir) != 0 || st_dir.st_dev != st_pack.st_dev ||
        st_dir.st_ino != st_pack.st_ino ||
        static_cast<std::uint64_t>(st_dir.st_size) != pack->file_size()) {
      ::close(dfd);
      return true;
    }
    void* buf = nullptr;
    if (::posix_memalign(&buf, kDirectIoAlign, kDirectIoBounceBytes) != 0 || buf == nullptr) {
      ::close(dfd);
      return true;
    }
    odirect_fd = dfd;
    bounce_buf = buf;
    bounce_cap = kDirectIoBounceBytes;
    use_odirect = true;
    return true;
  }

  bool read_slice(std::uint64_t file_offset, std::size_t nbytes, void* dst) {
    if (!pack || dst == nullptr) return false;
    if (nbytes == 0) return true;
    if (file_offset + nbytes > pack->file_size()) return false;

    const bool count_infer = track_infer_counters;
    if (!use_odirect || odirect_fd < 0 || bounce_buf == nullptr) {
      const bool ok = pread_fd_exact(pack->fd(), file_offset, nbytes, dst, fadvise_dontneed);
      if (ok && count_infer) {
        infer_logical_pread_bytes.fetch_add(nbytes, std::memory_order_relaxed);
      }
      return ok;
    }

    std::lock_guard<std::mutex> lk(io_mu);
    auto* out = static_cast<std::uint8_t*>(dst);
    std::size_t done = 0;
    const std::uint64_t fsz = pack->file_size();
    while (done < nbytes) {
      const std::uint64_t cur_off = file_offset + done;
      const std::uint64_t aligned_off = cur_off & ~static_cast<std::uint64_t>(kDirectIoAlign - 1);
      const std::size_t lead = static_cast<std::size_t>(cur_off - aligned_off);
      const std::size_t max_take = std::min<std::size_t>(nbytes - done, bounce_cap - lead);
      const std::uint64_t end_unaligned = cur_off + max_take;
      const std::uint64_t end_aligned =
          (end_unaligned + kDirectIoAlign - 1) & ~static_cast<std::uint64_t>(kDirectIoAlign - 1);
      const std::size_t aligned_len = static_cast<std::size_t>(end_aligned - aligned_off);

      // Avoid EOF short-read edge case on the last partial block via verified pread.
      if (end_aligned > fsz) {
        if (!pread_fd_exact(pack->fd(), cur_off, max_take, out + done, fadvise_dontneed)) {
          return false;
        }
        if (count_infer) {
          infer_logical_pread_bytes.fetch_add(max_take, std::memory_order_relaxed);
        }
        done += max_take;
        continue;
      }

      std::size_t read_total = 0;
      bool direct_ok = true;
      while (read_total < aligned_len) {
        const ssize_t n = ::pread(odirect_fd,
                                  static_cast<std::uint8_t*>(bounce_buf) + read_total,
                                  aligned_len - read_total,
                                  static_cast<off_t>(aligned_off + read_total));
        if (n < 0) {
          if (errno == EINTR) continue;
          direct_ok = false;
          break;
        }
        if (n == 0) {
          direct_ok = false;
          break;
        }
        read_total += static_cast<std::size_t>(n);
      }
      if (!direct_ok) {
        if (!pread_fd_exact(pack->fd(), cur_off, max_take, out + done, fadvise_dontneed)) {
          return false;
        }
        if (count_infer) {
          infer_logical_pread_bytes.fetch_add(max_take, std::memory_order_relaxed);
        }
        done += max_take;
        continue;
      }

      std::memcpy(out + done, static_cast<const std::uint8_t*>(bounce_buf) + lead, max_take);
      if (count_infer) {
        infer_logical_pread_bytes.fetch_add(max_take, std::memory_order_relaxed);
        infer_odirect_aligned_bytes.fetch_add(aligned_len, std::memory_order_relaxed);
      }
      done += max_take;
    }
    return true;
  }
};

bool cb_read_range(void* user_data, uint64_t file_offset, size_t nbytes, void* dst) {
  auto* rt = static_cast<DiskIoRuntime*>(user_data);
  return rt != nullptr && rt->read_slice(file_offset, nbytes, dst);
}

bool cb_stage_moe_experts(void* user_data, int32_t layer_id, int32_t group_id,
                          int32_t expert_begin, int32_t n_experts, uint64_t file_offset,
                          size_t nbytes, struct ggml_tensor* dst_bank, size_t dst_offset_bytes,
                          ggml_backend_t backend, int32_t ring_slot_begin, int64_t step_seq) {
  (void)layer_id;
  (void)group_id;
  (void)expert_begin;
  (void)ring_slot_begin;
  (void)step_seq;
  auto* rt = static_cast<DiskIoRuntime*>(user_data);
  if (rt == nullptr || dst_bank == nullptr || nbytes == 0) return false;

  if (rt->track_infer_counters) {
    rt->infer_stage_calls.fetch_add(1, std::memory_order_relaxed);
    if (n_experts > 0) {
      rt->infer_staged_experts.fetch_add(static_cast<std::uint64_t>(n_experts),
                                         std::memory_order_relaxed);
    }
  }

  if (backend == nullptr) {
    if (dst_bank->data == nullptr) return false;
    return rt->read_slice(file_offset, nbytes,
                          static_cast<std::uint8_t*>(dst_bank->data) + dst_offset_bytes);
  }

  // Upload synchronously via ggml_backend_tensor_set so UMA HostVisible|HostCoherent buffers
  // memcpy immediately while stack/temp vector stays alive (never dangling async memcpy).
  std::vector<std::uint8_t> scratch(nbytes);
  if (!rt->read_slice(file_offset, nbytes, scratch.data())) {
    return false;
  }
  ggml_backend_tensor_set(dst_bank, scratch.data(), dst_offset_bytes, nbytes);
  return true;
}

void cb_record_moe_stats(void* user_data, int32_t layer_id, size_t hits, size_t misses,
                         size_t cold_fetches, uint64_t step_seq) {
  (void)layer_id;
  (void)step_seq;
  auto* rt = static_cast<DiskIoRuntime*>(user_data);
  if (rt == nullptr || !rt->track_infer_counters) return;
  rt->moe_hits.fetch_add(hits, std::memory_order_relaxed);
  rt->moe_misses.fetch_add(misses, std::memory_order_relaxed);
  rt->moe_cold_fetches.fetch_add(cold_fetches, std::memory_order_relaxed);
}

bool probe_live_vulkan_heaps(VulkanHeapSnapshot* out_snap, bool* out_ok) {
  if (out_ok) *out_ok = false;
  if (out_snap == nullptr) return false;
  *out_snap = VulkanHeapSnapshot{};
  const ObservedMemorySnapshot mem = read_linux_proc_observed();
  out_snap->sys_mem_available_bytes = mem.mem_available_bytes;

#if !INKLING_HAVE_VULKAN_H
  return false;
#else
#ifdef __ANDROID__
  void* lib = ::dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
#else
  void* lib = ::dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!lib) lib = ::dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
#endif
  if (!lib) return false;

  auto get_iproc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
      ::dlsym(lib, "vkGetInstanceProcAddr"));
  if (!get_iproc) {
    ::dlclose(lib);
    return false;
  }
  auto enum_ver = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
      get_iproc(nullptr, "vkEnumerateInstanceVersion"));
  std::uint32_t inst_api = VK_API_VERSION_1_0;
  if (enum_ver) (void)enum_ver(&inst_api);

  auto create_inst =
      reinterpret_cast<PFN_vkCreateInstance>(get_iproc(nullptr, "vkCreateInstance"));
  if (!create_inst) {
    ::dlclose(lib);
    return false;
  }
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "inkling_track1_heap_probe";
  app.applicationVersion = 1;
  app.apiVersion = (inst_api >= VK_API_VERSION_1_1) ? std::min(inst_api, VK_API_VERSION_1_3)
                                                    : VK_API_VERSION_1_0;
  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  VkInstance inst = VK_NULL_HANDLE;
  if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS || inst == VK_NULL_HANDLE) {
    ::dlclose(lib);
    return false;
  }

  auto destroy_inst =
      reinterpret_cast<PFN_vkDestroyInstance>(get_iproc(inst, "vkDestroyInstance"));
  auto enum_devs =
      reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(get_iproc(inst, "vkEnumeratePhysicalDevices"));
  auto get_props2 =
      reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(get_iproc(inst, "vkGetPhysicalDeviceProperties2"));
  auto get_mem =
      reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(get_iproc(inst, "vkGetPhysicalDeviceMemoryProperties"));
  auto get_mem2 =
      reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(get_iproc(inst, "vkGetPhysicalDeviceMemoryProperties2"));
  auto enum_exts = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
      get_iproc(inst, "vkEnumerateDeviceExtensionProperties"));

  std::uint32_t ndev = 0;
  if (enum_devs) (void)enum_devs(inst, &ndev, nullptr);
  std::vector<VkPhysicalDevice> devs(ndev);
  if (ndev > 0 && enum_devs) (void)enum_devs(inst, &ndev, devs.data());
  if (ndev == 0) {
    if (destroy_inst) destroy_inst(inst, nullptr);
    ::dlclose(lib);
    return false;
  }

  VkPhysicalDevice pd = devs[0];
  VkPhysicalDeviceProperties2 props2{};
  props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  if (get_props2) get_props2(pd, &props2);

  bool ext_budget = false;
  if (enum_exts) {
    std::uint32_t ne = 0;
    (void)enum_exts(pd, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> exts(ne);
    if (ne > 0) (void)enum_exts(pd, nullptr, &ne, exts.data());
    for (const auto& e : exts) {
      if (std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) {
        ext_budget = true;
        break;
      }
    }
  }

  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
  budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
  VkPhysicalDeviceMemoryProperties2 mem2{};
  mem2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
  mem2.pNext = ext_budget ? &budget : nullptr;
  if (get_mem2 && props2.properties.apiVersion >= VK_API_VERSION_1_1) {
    get_mem2(pd, &mem2);
  } else if (get_mem) {
    get_mem(pd, &mem2.memoryProperties);
  }

  out_snap->budget_ext_present = ext_budget;
  out_snap->heap_count =
      std::min<std::uint32_t>(mem2.memoryProperties.memoryHeapCount, VulkanHeapSnapshot::kMaxHeaps);
  for (std::uint32_t hi = 0; hi < out_snap->heap_count; ++hi) {
    out_snap->static_heap_size[hi] = mem2.memoryProperties.memoryHeaps[hi].size;
    out_snap->heap_flags[hi] = mem2.memoryProperties.memoryHeaps[hi].flags;
    if (ext_budget) {
      out_snap->heap_budget[hi] = budget.heapBudget[hi];
      out_snap->heap_usage[hi] = budget.heapUsage[hi];
    }
  }

  if (destroy_inst) destroy_inst(inst, nullptr);
  ::dlclose(lib);
  if (out_ok) *out_ok = true;
  return true;
#endif
}

std::uint64_t estimate_inkling2_kv_bytes_f16(std::uint32_t n_ctx) noexcept {
  // Inkling-2-Mini has 6 full-attention layers + 18 SWA layers (1024 window):
  // 4K -> 288 MiB, 8K -> 416 MiB, 16K -> 672 MiB (160 MiB SWA + 128 MiB * n_ctx / 4096).
  const std::uint64_t swa = 160ull * kMiB;
  const std::uint64_t full = (static_cast<std::uint64_t>(n_ctx) * 128ull * kMiB) / 4096ull;
  return swa + full;
}

LiveGraphFootprint estimate_live_graph_bytes(std::uint32_t n_ctx, std::uint32_t n_ubatch,
                                             Track1Backend backend) noexcept {
  LiveGraphFootprint lg{};
  // Inkling-2-Mini graph bounds per microbatch: attention scores + softmax + kq_b bias +
  // contiguous copies + Vulkan/CPU compute workspace.
  const std::uint64_t rows = std::max<std::uint64_t>(n_ubatch, 1);
  lg.scores_bytes = 24ull * rows * n_ctx * 4ull;
  lg.softmax_bytes = lg.scores_bytes;
  lg.bias_kq_b_bytes = 24ull * kMiB;  // per ubatch/tile peak contiguous bias slice
  lg.contiguous_copies_bytes = 32ull * kMiB;
  lg.backend_workspace_bytes = (backend == Track1Backend::Vulkan) ? 96ull * kMiB : 64ull * kMiB;
  return lg;
}

std::vector<TopLogitEntry> extract_top5_logits(const float* logits, std::int32_t n_vocab) {
  std::vector<TopLogitEntry> top;
  if (logits == nullptr || n_vocab <= 0) return top;
  top.reserve(6);
  for (std::int32_t id = 0; id < n_vocab; ++id) {
    const float v = logits[id];
    if (top.size() < 5 || v > top.back().logit) {
      top.push_back(TopLogitEntry{id, v});
      std::sort(top.begin(), top.end(), [](const TopLogitEntry& a, const TopLogitEntry& b) {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.token_id < b.token_id;
      });
      if (top.size() > 5) top.pop_back();
    }
  }
  return top;
}

std::int32_t argmax_token(const float* logits, std::int32_t n_vocab) {
  if (logits == nullptr || n_vocab <= 0) return -1;
  std::int32_t best_id = 0;
  float best_val = logits[0];
  for (std::int32_t id = 1; id < n_vocab; ++id) {
    const float v = logits[id];
    if (v > best_val) {
      best_val = v;
      best_id = id;
    }
  }
  return best_id;
}

double percentile_ms(std::vector<double> vals, double q) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  const double pos = q * static_cast<double>(vals.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = static_cast<std::size_t>(std::ceil(pos));
  const double frac = pos - static_cast<double>(lo);
  return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

ggml_backend_dev_t find_vulkan_device() {
  const std::size_t n = ggml_backend_dev_count();
  for (std::size_t i = 0; i < n; ++i) {
    ggml_backend_dev_t dev = ggml_backend_dev_get(i);
    if (dev == nullptr) continue;
    const auto tp = ggml_backend_dev_type(dev);
    if (tp == GGML_BACKEND_DEVICE_TYPE_GPU || tp == GGML_BACKEND_DEVICE_TYPE_IGPU) {
      const char* name = ggml_backend_dev_name(dev);
      if (name != nullptr && std::string(name).find("Vulkan") != std::string::npos) {
        return dev;
      }
      return dev;
    }
  }
  return nullptr;
}

MeasuredGraphMemBreakdown to_measured_breakdown(const llama_inkling_graph_mem_t& gm) noexcept {
  MeasuredGraphMemBreakdown out;
  out.valid = (gm.valid != 0);
  out.n_nodes = gm.n_nodes;
  out.max_n_kv = gm.max_n_kv;
  out.max_ubatch = gm.max_ubatch;
  out.scores_layer_peak_bytes = gm.scores_layer_peak_bytes;
  out.softmax_layer_peak_bytes = gm.softmax_layer_peak_bytes;
  out.bias_kq_b_layer_peak_bytes = gm.bias_kq_b_layer_peak_bytes;
  out.contiguous_copies_layer_peak_bytes = gm.contiguous_copies_layer_peak_bytes;
  out.other_nodes_peak_bytes = gm.other_nodes_peak_bytes;
  out.scores_graph_sum_bytes = gm.scores_graph_sum_bytes;
  out.softmax_graph_sum_bytes = gm.softmax_graph_sum_bytes;
  out.bias_kq_b_graph_sum_bytes = gm.bias_kq_b_graph_sum_bytes;
  out.contiguous_copies_graph_sum_bytes = gm.contiguous_copies_graph_sum_bytes;
  out.other_nodes_graph_sum_bytes = gm.other_nodes_graph_sum_bytes;
  out.total_nonview_graph_sum_bytes = gm.total_nonview_graph_sum_bytes;
  out.sched_cpu_bytes = gm.sched_cpu_bytes;
  out.sched_vk_bytes = gm.sched_vk_bytes;
  out.vk_prealloc_bytes = gm.vk_prealloc_bytes;
  return out;
}

LiveGraphFootprint live_graph_from_measured(const llama_inkling_graph_mem_t& a,
                                            const llama_inkling_graph_mem_t& b) noexcept {
  LiveGraphFootprint lg{};
  lg.scores_bytes = std::max(a.scores_layer_peak_bytes, b.scores_layer_peak_bytes);
  lg.softmax_bytes = std::max(a.softmax_layer_peak_bytes, b.softmax_layer_peak_bytes);
  lg.bias_kq_b_bytes = std::max(a.bias_kq_b_layer_peak_bytes, b.bias_kq_b_layer_peak_bytes);
  lg.contiguous_copies_bytes =
      std::max(a.contiguous_copies_layer_peak_bytes, b.contiguous_copies_layer_peak_bytes);
  lg.backend_workspace_bytes =
      std::max(a.sched_cpu_bytes + a.sched_vk_bytes, b.sched_cpu_bytes + b.sched_vk_bytes);
  return lg;
}

bool load_forced_tokens_from_json(const std::string& path, std::vector<std::int32_t>* out_tokens,
                                  std::string* out_err) {
  std::ifstream ifs(path);
  if (!ifs.good()) {
    if (out_err) *out_err = "Failed to open force-tokens-json: " + path;
    return false;
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  const std::string body = ss.str();
  const std::size_t key_pos = body.find("\"generated_tokens\"");
  if (key_pos == std::string::npos) {
    if (out_err) *out_err = "force-tokens-json missing \"generated_tokens\" key";
    return false;
  }
  const std::size_t lb = body.find('[', key_pos);
  const std::size_t rb = (lb == std::string::npos) ? std::string::npos : body.find(']', lb);
  if (lb == std::string::npos || rb == std::string::npos || rb <= lb) {
    if (out_err) *out_err = "force-tokens-json malformed generated_tokens array";
    return false;
  }
  out_tokens->clear();
  std::size_t i = lb + 1;
  while (i < rb) {
    while (i < rb && (body[i] == ' ' || body[i] == '\t' || body[i] == '\n' ||
                      body[i] == '\r' || body[i] == ',')) {
      ++i;
    }
    if (i >= rb) break;
    char* endp = nullptr;
    const long v = std::strtol(body.c_str() + i, &endp, 10);
    if (endp == body.c_str() + i) {
      if (out_err) *out_err = "force-tokens-json invalid integer in generated_tokens";
      return false;
    }
    out_tokens->push_back(static_cast<std::int32_t>(v));
    i = static_cast<std::size_t>(endp - body.c_str());
  }
  if (out_tokens->empty()) {
    if (out_err) *out_err = "force-tokens-json generated_tokens array is empty";
    return false;
  }
  return true;
}

std::vector<std::uint8_t> build_synthetic_four_quadrant_rgb24(std::uint32_t w, std::uint32_t h) {
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(w) * h * 3u, 0);
  const std::uint32_t hw = w / 2u;
  const std::uint32_t hh = h / 2u;
  for (std::uint32_t y = 0; y < h; ++y) {
    for (std::uint32_t x = 0; x < w; ++x) {
      std::uint8_t r = 0, g = 0, b = 0;
      const bool border = (x < 4 || x + 4 >= w || y < 4 || y + 4 >= h ||
                           (x + 2 >= hw && x < hw + 2) || (y + 2 >= hh && y < hh + 2));
      if (border) {
        r = 20;
        g = 20;
        b = 20;
      } else if (y < hh && x < hw) {
        r = 235;
        g = 30;
        b = 30;
      } else if (y < hh && x >= hw) {
        r = 30;
        g = 210;
        b = 40;
      } else if (y >= hh && x < hw) {
        r = 30;
        g = 60;
        b = 235;
      } else {
        r = 240;
        g = 220;
        b = 30;
      }
      const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 3u;
      rgb[off + 0] = r;
      rgb[off + 1] = g;
      rgb[off + 2] = b;
    }
  }
  return rgb;
}

bool build_deterministic_filled_prefix(const llama_vocab* vocab, std::uint32_t target_tokens,
                                       std::vector<llama_token>* out_tokens,
                                       std::string* out_err) {
  static constexpr const char* kSnippets[] = {
      "Record %u: An Inkling-2-Mini hybrid transformer has 18 sliding-window layers of span 1024 and 6 full-attention layers. ",
      "Invariant %u: Staging buffers under Adreno 750 are sharded below 127 MiB per descriptor binding while keeping routers in RAM. ",
      "Checkpoint %u: Every committed token from position zero up to the cursor binds into the immutable SHA-256 prefix header. ",
      "Thermal %u: Sustained mobile throughput balances pread bandwidth against LPDDR5X available memory above lmkd thresholds. ",
      "Scheduler %u: Relative position bias kq_b scales linearly with active KV sequence length across every non-flash attention node. ",
      "Recurrent %u: Short-convolution states persist cleanly across checkpoints without aliasing looped expert slots in physical memory. ",
  };
  std::string body;
  std::uint32_t idx = 0;
  std::vector<llama_token> buf;
  while (true) {
    char line[256];
    std::snprintf(line, sizeof(line), kSnippets[idx % 6u], idx + 1u);
    body.append(line);
    ++idx;
    if (body.size() < static_cast<std::size_t>(target_tokens) * 5u + 64u) {
      continue;
    }
    buf.resize(body.size() + 32u);
    std::int32_t n = llama_tokenize(vocab, body.c_str(), static_cast<std::int32_t>(body.size()),
                                    buf.data(), static_cast<std::int32_t>(buf.size()), true, true);
    if (n < 0) {
      buf.resize(static_cast<std::size_t>(-n));
      n = llama_tokenize(vocab, body.c_str(), static_cast<std::int32_t>(body.size()),
                         buf.data(), static_cast<std::int32_t>(buf.size()), true, true);
    }
    if (n <= 0) {
      if (out_err) *out_err = "filled prefix tokenization failed";
      return false;
    }
    if (static_cast<std::uint32_t>(n) >= target_tokens + 16u) {
      buf.resize(static_cast<std::size_t>(n));
      break;
    }
  }

  const char* suffix = "\nQuestion: State the main constraint.\nAnswer:";
  std::vector<llama_token> suf_toks(64);
  const std::int32_t n_suf = llama_tokenize(
      vocab, suffix, static_cast<std::int32_t>(std::strlen(suffix)), suf_toks.data(),
      static_cast<std::int32_t>(suf_toks.size()), false, true);
  if (n_suf <= 0 || static_cast<std::uint32_t>(n_suf) >= target_tokens) {
    out_tokens->assign(buf.begin(), buf.begin() + target_tokens);
    return true;
  }
  const std::uint32_t keep_body = target_tokens - static_cast<std::uint32_t>(n_suf);
  out_tokens->assign(buf.begin(), buf.begin() + keep_body);
  out_tokens->insert(out_tokens->end(), suf_toks.begin(), suf_toks.begin() + n_suf);
  return out_tokens->size() == target_tokens;
}

struct NodeTraceCollector {
  std::ofstream ofs;
  bool enabled = false;
  bool first_graph_done = false;
  std::uint32_t trace_idx = 0;
  std::vector<std::uint8_t> tmp;

  bool open(const std::string& path) {
    ofs.open(path, std::ios::out | std::ios::trunc);
    if (!ofs.good()) return false;
    enabled = true;
    first_graph_done = false;
    trace_idx = 0;
    return true;
  }
  void close() {
    if (ofs.is_open()) ofs.close();
    enabled = false;
  }
};

bool node_trace_eval_cb(struct ggml_tensor* t, bool ask, void* user_data) {
  auto* tc = static_cast<NodeTraceCollector*>(user_data);
  if (tc == nullptr || !tc->enabled || tc->first_graph_done) {
    return ask ? false : true;
  }
  if (t == nullptr || ggml_is_view(t) || t->op == GGML_OP_NONE || t->type != GGML_TYPE_F32) {
    return ask ? false : true;
  }
  if (ask) {
    return true;
  }
  if (t->buffer == nullptr || !ggml_is_contiguous(t)) {
    return true;
  }
  const std::size_t n_bytes = ggml_nbytes(t);
  const std::size_t n_elem = n_bytes / sizeof(float);
  if (n_elem == 0) {
    return true;
  }
  const bool is_host = ggml_backend_buffer_is_host(t->buffer) && t->data != nullptr;
  const float* vals = nullptr;
  if (is_host) {
    vals = reinterpret_cast<const float*>(t->data);
  } else {
    tc->tmp.resize(n_bytes);
    ggml_backend_tensor_get(t, tc->tmp.data(), 0, n_bytes);
    vals = reinterpret_cast<const float*>(tc->tmp.data());
  }
  double sum_sq = 0.0;
  double max_abs = 0.0;
  for (std::size_t i = 0; i < n_elem; ++i) {
    const double v = static_cast<double>(vals[i]);
    if (std::isfinite(v)) {
      sum_sq += v * v;
      max_abs = std::max(max_abs, std::fabs(v));
    } else {
      max_abs = std::numeric_limits<double>::infinity();
    }
  }
  const double l2 = std::sqrt(sum_sq);
  const char* src0_name = (t->src[0] != nullptr) ? t->src[0]->name : "";
  const char* src0_type = (t->src[0] != nullptr) ? ggml_type_name(t->src[0]->type) : "none";
  const char* src1_type = (t->src[1] != nullptr) ? ggml_type_name(t->src[1]->type) : "none";
  const char* bk_name = ggml_backend_buffer_name(t->buffer);

  tc->ofs << "{\"idx\":" << tc->trace_idx++
          << ",\"name\":\"" << json_esc(t->name) << "\""
          << ",\"op\":\"" << json_esc(ggml_op_desc(t)) << "\""
          << ",\"src0_name\":\"" << json_esc(src0_name) << "\""
          << ",\"src0_type\":\"" << json_esc(src0_type) << "\""
          << ",\"src1_type\":\"" << json_esc(src1_type) << "\""
          << ",\"backend\":\"" << json_esc(bk_name ? bk_name : "") << "\""
          << ",\"n_elem\":" << n_elem
          << ",\"l2_norm\":";
  if (std::isfinite(l2)) {
    tc->ofs << std::setprecision(9) << l2;
  } else {
    tc->ofs << "null";
  }
  tc->ofs << ",\"max_abs\":";
  if (std::isfinite(max_abs)) {
    tc->ofs << std::setprecision(9) << max_abs;
  } else {
    tc->ofs << "null";
  }
  tc->ofs << ",\"first8\":[";
  const std::size_t show = std::min<std::size_t>(8, n_elem);
  for (std::size_t i = 0; i < show; ++i) {
    if (i > 0) tc->ofs << ",";
    const float v = vals[i];
    if (std::isfinite(v)) {
      tc->ofs << std::setprecision(8) << v;
    } else {
      tc->ofs << "null";
    }
  }
  tc->ofs << "]}\n";
  return true;
}

void write_graph_mem_json(std::ostringstream& os, const char* key,
                          const MeasuredGraphMemBreakdown& gm, const char* indent) {
  os << indent << "\"" << key << "\": {\n";
  os << indent << "  \"valid\": " << (gm.valid ? "true" : "false") << ",\n";
  os << indent << "  \"n_nodes\": " << gm.n_nodes << ",\n";
  os << indent << "  \"max_n_kv\": " << gm.max_n_kv << ",\n";
  os << indent << "  \"max_ubatch\": " << gm.max_ubatch << ",\n";
  os << indent << "  \"scores_layer_peak_bytes\": " << gm.scores_layer_peak_bytes << ",\n";
  os << indent << "  \"softmax_layer_peak_bytes\": " << gm.softmax_layer_peak_bytes << ",\n";
  os << indent << "  \"bias_kq_b_layer_peak_bytes\": " << gm.bias_kq_b_layer_peak_bytes << ",\n";
  os << indent << "  \"contiguous_copies_layer_peak_bytes\": "
     << gm.contiguous_copies_layer_peak_bytes << ",\n";
  os << indent << "  \"other_nodes_peak_bytes\": " << gm.other_nodes_peak_bytes << ",\n";
  os << indent << "  \"scores_graph_sum_bytes\": " << gm.scores_graph_sum_bytes << ",\n";
  os << indent << "  \"softmax_graph_sum_bytes\": " << gm.softmax_graph_sum_bytes << ",\n";
  os << indent << "  \"bias_kq_b_graph_sum_bytes\": " << gm.bias_kq_b_graph_sum_bytes << ",\n";
  os << indent << "  \"contiguous_copies_graph_sum_bytes\": "
     << gm.contiguous_copies_graph_sum_bytes << ",\n";
  os << indent << "  \"other_nodes_graph_sum_bytes\": " << gm.other_nodes_graph_sum_bytes << ",\n";
  os << indent << "  \"total_nonview_graph_sum_bytes\": "
     << gm.total_nonview_graph_sum_bytes << ",\n";
  os << indent << "  \"sched_cpu_bytes\": " << gm.sched_cpu_bytes << ",\n";
  os << indent << "  \"sched_vk_bytes\": " << gm.sched_vk_bytes << ",\n";
  os << indent << "  \"vk_prealloc_bytes\": " << gm.vk_prealloc_bytes << "\n";
  os << indent << "}";
}

}  // namespace

Track1RunResult run_track1_inference(const Track1RunConfig& cfg) {
  Track1RunResult res;
  res.backend_name = (cfg.backend == Track1Backend::Vulkan) ? "vulkan" : "cpu";
  res.mode_name = (cfg.mode == Track1Mode::Streamed) ? "streamed" : "resident";
  res.mem_before = read_linux_proc_observed();
  res.mem_available_min_bytes = res.mem_before.mem_available_bytes;

#ifndef __ANDROID__
  if (cfg.backend == Track1Backend::Vulkan && !cfg.allow_host_vulkan) {
    res.status = INKLING_ERR_INVALID_ARG;
    res.error_message =
        "Host Linux Vulkan blocked by default to protect host desktop GPUs; pass --allow-host-vulkan to override";
    return res;
  }
#endif

  if (cfg.model_path.empty()) {
    res.status = INKLING_ERR_INVALID_ARG;
    res.error_message = "model_path is empty";
    return res;
  }
  if (cfg.has_vision_input && cfg.mmproj_path.empty()) {
    res.status = INKLING_ERR_INVALID_ARG;
    res.error_message = "Vision prompt requested, but --mmproj path is empty";
    return res;
  }
  if (cfg.fill_prefix_tokens > 0 && cfg.has_vision_input) {
    res.status = INKLING_ERR_INVALID_ARG;
    res.error_message = "--fill-prefix-tokens is supported only on text prompts";
    return res;
  }

  std::vector<std::int32_t> forced_tokens;
  if (!cfg.force_tokens_json_path.empty()) {
    std::string ferr;
    if (!load_forced_tokens_from_json(cfg.force_tokens_json_path, &forced_tokens, &ferr)) {
      res.status = INKLING_ERR_INVALID_ARG;
      res.error_message = ferr;
      return res;
    }
    if (cfg.n_predict > 1 && forced_tokens.size() + 1 < cfg.n_predict) {
      res.status = INKLING_ERR_INVALID_ARG;
      res.error_message = "force-tokens-json has too few tokens (" +
                          std::to_string(forced_tokens.size()) + ") for n_predict=" +
                          std::to_string(cfg.n_predict);
      return res;
    }
    if (cfg.test_kv_ckpt) {
      res.status = INKLING_ERR_INVALID_ARG;
      res.error_message = "--test-kv-ckpt 1 cannot be combined with --force-tokens-json";
      return res;
    }
    res.forced_history = true;
  }

  std::ofstream logits_bin_ofs;
  if (!cfg.dump_logits_bin_path.empty()) {
    logits_bin_ofs.open(cfg.dump_logits_bin_path, std::ios::binary | std::ios::trunc);
    if (!logits_bin_ofs.good()) {
      res.status = INKLING_ERR_IO;
      res.error_message = "Failed to open --dump-logits-bin for writing: " + cfg.dump_logits_bin_path;
      return res;
    }
  }

  NodeTraceCollector node_tracer;
  if (!cfg.trace_nodes_path.empty()) {
    if (!node_tracer.open(cfg.trace_nodes_path)) {
      res.status = INKLING_ERR_IO;
      res.error_message = "Failed to open --trace-nodes for writing: " + cfg.trace_nodes_path;
      return res;
    }
  }

  // 1. Validate KV contract & pre-load MemoryBudgetGovernor gate.
  inkling_kv_layout_t kv_layout{};
  kv_layout.struct_size = sizeof(kv_layout);
  kv_layout.abi_version = INKLING_RUNTIME_ABI_VERSION;
  kv_layout.swa_type_k = cfg.swa_kv_dtype;
  kv_layout.swa_type_v = cfg.swa_kv_dtype;
  kv_layout.full_type_k = cfg.full_kv_dtype;
  kv_layout.full_type_v = cfg.full_kv_dtype;
  kv_layout.n_ctx = cfg.n_ctx;
  kv_layout.n_swa_window = 1024;
  kv_layout.n_ubatch = cfg.n_ubatch;
  kv_layout.separate_swa_full_kv_verified = cfg.separate_swa_full_kv_verified ? 1u : 0u;
  kv_layout.bias_aware_quant_v_verified = cfg.bias_aware_quant_v_verified ? 1u : 0u;

  const std::uint64_t hard_budget_bytes =
      (cfg.hard_process_budget_mib > 0)
          ? (cfg.hard_process_budget_mib * kMiB)
          : res.mem_before.mem_available_bytes;
  const std::uint64_t headroom_bytes = cfg.os_headroom_reserve_mib * kMiB;
  const std::uint64_t staging_cap_bytes = cfg.staging_ring_cap_mib * kMiB;
  res.hard_process_budget_bytes = hard_budget_bytes;
  res.os_headroom_reserve_bytes = headroom_bytes;

  inkling_memory_budget_config_t budget_cfg{};
  budget_cfg.struct_size = sizeof(budget_cfg);
  budget_cfg.abi_version = INKLING_RUNTIME_ABI_VERSION;
  budget_cfg.staging_ring_capacity_bytes = staging_cap_bytes;
  budget_cfg.hard_process_budget_bytes = hard_budget_bytes;
  budget_cfg.os_headroom_reserve_bytes = headroom_bytes;
  budget_cfg.per_heap_reserve_bytes = cfg.per_heap_reserve_mib * kMiB;
  budget_cfg.allow_step_down = 0;

  MemoryBudgetGovernor gov(budget_cfg, kv_layout);
  const LiveGraphFootprint est_lg =
      estimate_live_graph_bytes(cfg.n_ctx, cfg.n_ubatch, cfg.backend);
  gov.set_live_graph(est_lg);

  AppManagedAccounting pre_acct{};
  pre_acct.resident_weights_bytes =
      (cfg.mode == Track1Mode::Streamed) ? (1158ull * kMiB) : (10000ull * kMiB);
  const std::uint64_t est_kv = estimate_inkling2_kv_bytes_f16(cfg.n_ctx);
  pre_acct.kv_swa_bytes = 160ull * kMiB;
  pre_acct.kv_full_bytes = (est_kv > pre_acct.kv_swa_bytes) ? (est_kv - pre_acct.kv_swa_bytes) : 0;
  pre_acct.conv_state_bytes = 4ull * kMiB;
  pre_acct.live_graph_peak_bytes = est_lg.total_bytes();
  pre_acct.staging_ring_bytes =
      (cfg.mode == Track1Mode::Streamed) ? (cfg.moe_cache_mib * kMiB) : 0ull;
  pre_acct.io_bounce_inflight_bytes =
      (cfg.mode == Track1Mode::Streamed && cfg.use_odirect) ? kDirectIoBounceBytes : 0ull;
  pre_acct.vulkan_driver_overhead_bytes = (cfg.backend == Track1Backend::Vulkan) ? (64ull * kMiB) : 0ull;
  pre_acct.native_art_cost_bytes = 48ull * kMiB;
  gov.set_app_managed(pre_acct);

  const AdmissionDecision pre_dec = gov.recheck_admission(AdmissionTrigger::InitialLoad);
  if (!pre_dec.admitted) {
    res.budget_rejected = true;
    res.status = pre_dec.status;
    res.error_message = "Pre-load budget gate rejected run: " + pre_dec.reason;
    res.app_managed_peak_bytes = pre_dec.app_managed_peak_bytes;
    return res;
  }

  VulkanHeapSnapshot vk_snap{};
  PerHeapBudgetGovernor heap_gov(cfg.per_heap_reserve_mib * kMiB);
  if (cfg.backend == Track1Backend::Vulkan) {
    bool probe_ok = false;
    (void)probe_live_vulkan_heaps(&vk_snap, &probe_ok);
    res.vulkan_probed = probe_ok;
    if (probe_ok && vk_snap.heap_count > 0) {
      res.vulkan_budget_ext_present = vk_snap.budget_ext_present;
      res.vk_heap0_static_bytes = vk_snap.static_heap_size[0];
      res.vk_heap0_budget_bytes = vk_snap.heap_budget[0];
      res.vk_heap0_usage_bytes = vk_snap.heap_usage[0];
      std::string h_reason;
      const std::uint64_t est_vk_bytes =
          (cfg.mode == Track1Mode::Streamed ? (cfg.moe_cache_mib * kMiB + 800ull * kMiB)
                                            : (9000ull * kMiB)) +
          est_kv + est_lg.total_bytes();
      const inkling_status_t hrc = heap_gov.try_allocate(0, est_vk_bytes, vk_snap, &h_reason);
      if (hrc != INKLING_OK) {
        res.budget_rejected = true;
        res.status = hrc;
        res.error_message = "Pre-load PerHeapBudgetGovernor rejected Vulkan run: " + h_reason;
        res.app_managed_peak_bytes = pre_dec.app_managed_peak_bytes;
        return res;
      }
    }
  }

  // 2. Open and verify full pack identity via PackHandle (+ mmproj pack if vision).
  const auto t_pack0 = std::chrono::steady_clock::now();
  std::shared_ptr<PackHandle> pack = cfg.preopened_pack;
  if (!pack) {
    std::string pack_err;
    if (!PackHandle::open_verified_file(cfg.model_path, &pack, &pack_err)) {
      res.status = INKLING_ERR_IO;
      res.error_message = "PackHandle::open_verified_file failed: " + pack_err;
      return res;
    }
  }
  std::shared_ptr<PackHandle> mmproj_pack;
  if (cfg.has_vision_input) {
    std::string mm_err;
    if (!PackHandle::open_verified_file(cfg.mmproj_path, &mmproj_pack, &mm_err)) {
      res.status = INKLING_ERR_IO;
      res.error_message = "PackHandle::open_verified_file(mmproj) failed: " + mm_err;
      return res;
    }
    res.mmproj_sha256_hex = digest_to_hex(mmproj_pack->pack_sha256());
    res.mmproj_size_bytes = mmproj_pack->file_size();
  }
  const auto t_pack1 = std::chrono::steady_clock::now();
  res.pack_verify_ms = elapsed_ms(t_pack0, t_pack1);
  res.pack_sha256_hex = digest_to_hex(pack->pack_sha256());
  res.pack_size_bytes = pack->file_size();

#ifdef POSIX_FADV_DONTNEED
  if (cfg.posix_fadvise_dontneed) {
    (void)::posix_fadvise(pack->fd(), 0, static_cast<off_t>(pack->file_size()),
                          POSIX_FADV_DONTNEED);
  }
#endif

  DiskIoRuntime disk_io;
  disk_io.init(cfg.model_path, pack, cfg.use_odirect, cfg.posix_fadvise_dontneed);
  res.odirect_active = disk_io.use_odirect;

  // 3. Configure llama.cpp backend & disk hooks.
  if (cfg.quiet_llama_logs) {
    llama_log_set(quiet_llama_log_cb, nullptr);
    mtmd_helper_log_set(quiet_llama_log_cb, nullptr);
  }
  llama_backend_init();

  struct HookGuard {
    ~HookGuard() { ggml_inkling_disk_set_io(nullptr); }
  } hook_guard;

  if (cfg.mode == Track1Mode::Streamed) {
    ggml_inkling_disk_io_i io_if{};
    io_if.read_range = cb_read_range;
    io_if.stage_moe_experts = cb_stage_moe_experts;
    io_if.record_moe_stats = cb_record_moe_stats;
    io_if.user_data = &disk_io;
    ggml_inkling_disk_set_io(&io_if);
    ggml_inkling_disk_set_max_bank_bytes(127ull * kMiB);
    ggml_inkling_disk_set_moe_min_slots(
        std::max<std::int32_t>(32, static_cast<std::int32_t>(cfg.n_ubatch * 8)));
  } else {
    ggml_inkling_disk_set_io(nullptr);
  }

  llama_model_params mparams = llama_model_default_params();
  mparams.load_mode = LLAMA_LOAD_MODE_NONE;
  mparams.lazy_mode = LLAMA_LAZY_MODE_OFF;
  mparams.check_tensors = false;
  mparams.use_extra_bufts = cfg.use_extra_bufts;

  std::vector<ggml_backend_dev_t> devs_list;
  if (cfg.backend == Track1Backend::Vulkan) {
    ggml_backend_dev_t vk_dev = find_vulkan_device();
    if (vk_dev == nullptr) {
      res.status = INKLING_ERR_INTERNAL;
      res.error_message = "Requested Vulkan backend, but no Vulkan ggml device found";
      return res;
    }
    devs_list = {vk_dev, nullptr};
    mparams.devices = devs_list.data();
    mparams.n_gpu_layers = 999;
  } else {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev != nullptr) {
      devs_list = {cpu_dev, nullptr};
      mparams.devices = devs_list.data();
    }
    mparams.n_gpu_layers = 0;
  }

  const std::vector<llama_model_tensor_buft_override> streamed_overrides = {
      {"token_embd\\.weight", ggml_backend_inkling_disk_buffer_type()},
      {".*ffn_gate_up_exps\\.weight", ggml_backend_inkling_disk_buffer_type()},
      {".*ffn_gate_exps\\.weight", ggml_backend_inkling_disk_buffer_type()},
      {".*ffn_up_exps\\.weight", ggml_backend_inkling_disk_buffer_type()},
      {".*ffn_down_exps\\.weight", ggml_backend_inkling_disk_buffer_type()},
      {nullptr, nullptr},
  };
  if (cfg.mode == Track1Mode::Streamed) {
    mparams.tensor_buft_overrides = streamed_overrides.data();
  }

  std::uint64_t rchar0 = 0, rbytes0 = 0, rchar1 = 0, rbytes1 = 0;
  const bool io_ok0 = read_proc_self_io(&rchar0, &rbytes0);
  const auto t_load0 = std::chrono::steady_clock::now();

  llama_model* model = llama_model_load_from_file(cfg.model_path.c_str(), mparams);
  if (model == nullptr) {
    res.status = INKLING_ERR_IO;
    res.error_message = "llama_model_load_from_file returned nullptr";
    return res;
  }

  llama_context_params cparams = llama_context_default_params();
  cparams.n_ctx = cfg.n_ctx;
  cparams.n_batch = cfg.n_batch;
  cparams.n_ubatch = cfg.n_ubatch;
  cparams.n_seq_max = 1;
  cparams.n_outputs_max = cfg.n_batch;
  cparams.n_threads = static_cast<std::int32_t>(cfg.n_threads);
  cparams.n_threads_batch = static_cast<std::int32_t>(cfg.n_threads_batch);
  cparams.flash_attn_type =
      cfg.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
  cparams.type_k = GGML_TYPE_F16;
  cparams.type_v = GGML_TYPE_F16;
  cparams.moe_cache_size =
      (cfg.mode == Track1Mode::Streamed) ? (cfg.moe_cache_mib * kMiB) : 0ull;
  cparams.moe_cache_cpu_share = 0.0f;
  cparams.offload_kqv = (cfg.backend == Track1Backend::Vulkan);
  cparams.op_offload = (cfg.backend == Track1Backend::Vulkan);
  cparams.swa_full = false;
  cparams.no_perf = true;
  if (node_tracer.enabled) {
    cparams.cb_eval = node_trace_eval_cb;
    cparams.cb_eval_user_data = &node_tracer;
  }

  llama_context* ctx = llama_init_from_model(model, cparams);
  if (ctx == nullptr) {
    llama_model_free(model);
    res.status = INKLING_ERR_INTERNAL;
    res.error_message = "llama_init_from_model returned nullptr";
    return res;
  }

  const auto t_load1 = std::chrono::steady_clock::now();
  res.model_load_ms = elapsed_ms(t_load0, t_load1);
  const bool io_ok1 = read_proc_self_io(&rchar1, &rbytes1);
  if (io_ok0 && io_ok1) {
    res.proc_io_available = true;
    res.proc_io_rchar_load_delta = rchar1 >= rchar0 ? (rchar1 - rchar0) : 0;
    res.proc_io_read_bytes_load_delta = rbytes1 >= rbytes0 ? (rbytes1 - rbytes0) : 0;
  }

  // Record actual allocated engine buffer footprints & reserved live-graph measurement.
  llama_inkling_ctx_stats_t cstats{};
  if (llama_inkling_context_get_stats(ctx, &cstats)) {
    res.model_ram_bytes = cstats.model_ram_bytes;
    res.model_vulkan_bytes = cstats.model_vulkan_bytes;
    res.model_disk_declared_bytes = cstats.model_disk_declared_bytes;
    res.kv_memory_bytes = cstats.kv_memory_bytes;
    res.kv_swa_bytes = cstats.kv_swa_bytes;
    res.kv_full_bytes = cstats.kv_full_bytes;
    res.conv_state_bytes = cstats.conv_state_bytes;
    res.moe_cache_bytes = cstats.moe_cache_bytes;
    res.moe_cache_groups = cstats.moe_cache_groups;
    res.moe_cache_max_bank_bytes = cstats.moe_cache_max_bank_bytes;
    res.moe_cache_min_group_slots = cstats.moe_cache_min_group_slots;
    res.compute_sched_cpu_bytes = cstats.compute_sched_cpu_bytes;
    res.compute_sched_vk_bytes = cstats.compute_sched_vk_bytes;
    res.vk_prealloc_bytes = cstats.vk_prealloc_bytes;
    res.vk_max_storage_buffer_range = cstats.vk_max_storage_buffer_range;
    res.n_mul_mat_id_total = cstats.n_mul_mat_id_total;
    res.n_mul_mat_id_vk = cstats.n_mul_mat_id_vk;
    res.n_mul_mat_id_cpu = cstats.n_mul_mat_id_cpu;
    res.reserved_graph_measured = to_measured_breakdown(cstats.reserved_graph);
  }

  res.mem_after_load = read_linux_proc_observed();
  res.mem_peak_after_infer = res.mem_after_load;
  res.mem_available_min_bytes =
      std::min(res.mem_available_min_bytes, res.mem_after_load.mem_available_bytes);

  // Deduplicated app-managed peak accounting using measured post-init buffer + graph sizes.
  LiveGraphFootprint actual_lg =
      live_graph_from_measured(cstats.reserved_graph, cstats.executed_graph_peak);
  if (actual_lg.backend_workspace_bytes == 0) {
    actual_lg.backend_workspace_bytes =
        cstats.compute_sched_cpu_bytes + cstats.compute_sched_vk_bytes;
  }
  gov.set_live_graph(actual_lg);

  AppManagedAccounting actual_acct{};
  actual_acct.resident_weights_bytes = cstats.model_ram_bytes + cstats.model_vulkan_bytes;
  if (cstats.kv_swa_bytes > 0 || cstats.kv_full_bytes > 0) {
    actual_acct.kv_swa_bytes = cstats.kv_swa_bytes;
    actual_acct.kv_full_bytes = cstats.kv_full_bytes;
  } else {
    actual_acct.kv_swa_bytes = std::min<std::uint64_t>(cstats.kv_memory_bytes, 160ull * kMiB);
    actual_acct.kv_full_bytes = (cstats.kv_memory_bytes > actual_acct.kv_swa_bytes)
                                    ? (cstats.kv_memory_bytes - actual_acct.kv_swa_bytes)
                                    : 0ull;
  }
  actual_acct.conv_state_bytes =
      cstats.conv_state_bytes > 0 ? cstats.conv_state_bytes : 4ull * kMiB;
  actual_acct.live_graph_peak_bytes = actual_lg.total_bytes();
  actual_acct.staging_ring_bytes = cstats.moe_cache_bytes;
  actual_acct.io_bounce_inflight_bytes = disk_io.use_odirect ? kDirectIoBounceBytes : 0ull;
  actual_acct.vulkan_driver_overhead_bytes = cstats.vk_prealloc_bytes;
  actual_acct.native_art_cost_bytes = 48ull * kMiB;
  gov.set_app_managed(actual_acct);
  res.app_managed_peak_bytes = actual_acct.total_peak_bytes();

  const AdmissionDecision post_dec = gov.recheck_admission(AdmissionTrigger::ContextGrowth);
  if (!post_dec.admitted) {
    res.budget_rejected = true;
    res.status = post_dec.status;
    res.error_message = "Post-load budget gate rejected run: " + post_dec.reason;
    llama_free(ctx);
    llama_model_free(model);
    return res;
  }

  const auto update_mem_samples = [&]() {
    const ObservedMemorySnapshot m = read_linux_proc_observed();
    if (m.vm_rss_bytes > res.mem_peak_after_infer.vm_rss_bytes) {
      res.mem_peak_after_infer = m;
    }
    if (m.mem_available_bytes > 0 && m.mem_available_bytes < res.mem_available_min_bytes) {
      res.mem_available_min_bytes = m.mem_available_bytes;
    }
  };

  // Drop dense-load page cache before streaming prefill + decode when requested.
#ifdef POSIX_FADV_DONTNEED
  if (cfg.posix_fadvise_dontneed) {
    (void)::posix_fadvise(pack->fd(), 0, static_cast<off_t>(pack->file_size()),
                          POSIX_FADV_DONTNEED);
  }
#endif

  // 4. Tokenize & prefill prompt (text/filled prefix OR mtmd vision + text).
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const std::int32_t n_vocab = llama_vocab_n_tokens(vocab);
  std::int32_t n_prompt = 0;

  llama_batch_ext* batch = llama_batch_ext_init(ctx);
  if (batch == nullptr) {
    llama_free(ctx);
    llama_model_free(model);
    res.status = INKLING_ERR_INTERNAL;
    res.error_message = "llama_batch_ext_init returned nullptr";
    return res;
  }

  std::uint64_t rchar_i0 = 0, rbytes_i0 = 0;
  (void)read_proc_self_io(&rchar_i0, &rbytes_i0);
  disk_io.track_infer_counters = true;

  if (cfg.has_vision_input) {
    actual_acct.vision_transient_bytes = res.mmproj_size_bytes + 64ull * kMiB;
    gov.set_app_managed(actual_acct);
    res.app_managed_peak_bytes =
        std::max(res.app_managed_peak_bytes, actual_acct.total_peak_bytes());
    const AdmissionDecision vis_dec = gov.recheck_admission(AdmissionTrigger::VisionLoad);
    if (!vis_dec.admitted) {
      res.budget_rejected = true;
      res.status = vis_dec.status;
      res.error_message = "VisionLoad budget gate rejected run: " + vis_dec.reason;
      llama_batch_ext_free(batch);
      llama_free(ctx);
      llama_model_free(model);
      return res;
    }

    mtmd_context_params vparams = mtmd_context_params_default();
    vparams.use_gpu = cfg.vision_use_gpu && (cfg.backend == Track1Backend::Vulkan);
    vparams.device = vparams.use_gpu ? find_vulkan_device() : nullptr;
    vparams.n_threads = static_cast<int>(cfg.n_threads_batch);
    vparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    vparams.warmup = false;
    vparams.print_timings = false;
    res.vision_used_gpu = vparams.use_gpu;

    mtmd_context* mctx = mtmd_init_from_file(cfg.mmproj_path.c_str(), model, vparams);
    if (mctx == nullptr) {
      llama_batch_ext_free(batch);
      llama_free(ctx);
      llama_model_free(model);
      res.status = INKLING_ERR_IO;
      res.error_message = "mtmd_init_from_file failed for " + cfg.mmproj_path;
      return res;
    }

    const std::vector<std::uint8_t> rgb =
        build_synthetic_four_quadrant_rgb24(cfg.vision_image_width, cfg.vision_image_height);
    res.vision_rgb_sha256_hex = digest_to_hex(sha256_bytes(rgb.data(), rgb.size()));

    mtmd_bitmap* bmp =
        mtmd_bitmap_init(cfg.vision_image_width, cfg.vision_image_height, rgb.data());
    if (bmp == nullptr) {
      mtmd_free(mctx);
      llama_batch_ext_free(batch);
      llama_free(ctx);
      llama_model_free(model);
      res.status = INKLING_ERR_INTERNAL;
      res.error_message = "mtmd_bitmap_init returned nullptr";
      return res;
    }
    mtmd_bitmap_set_id(bmp, res.vision_rgb_sha256_hex.c_str());

    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    mtmd_input_text txt{cfg.prompt_text.c_str(), cfg.prompt_text.size(), true, true};
    const mtmd_bitmap* bmp_arr[1] = {bmp};
    const std::int32_t tok_rc = mtmd_tokenize(mctx, chunks, &txt, bmp_arr, 1);
    mtmd_bitmap_free(bmp);
    if (tok_rc != 0) {
      mtmd_input_chunks_free(chunks);
      mtmd_free(mctx);
      llama_batch_ext_free(batch);
      llama_free(ctx);
      llama_model_free(model);
      res.status = INKLING_ERR_INVALID_ARG;
      res.error_message = "mtmd_tokenize failed with code " + std::to_string(tok_rc);
      return res;
    }

    const std::size_t n_chunks = mtmd_input_chunks_size(chunks);
    for (std::size_t ci = 0; ci < n_chunks; ++ci) {
      const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, ci);
      const auto ct = mtmd_input_chunk_get_type(ch);
      if (ct == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        std::size_t nt = 0;
        const llama_token* toks = mtmd_input_chunk_get_tokens_text(ch, &nt);
        for (std::size_t j = 0; j < nt; ++j) {
          res.prompt_tokens.push_back(static_cast<std::int32_t>(toks[j]));
        }
      } else if (ct == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
        const std::size_t nt = mtmd_input_chunk_get_n_tokens(ch);
        res.vision_image_tokens += static_cast<std::uint32_t>(nt);
        for (std::size_t j = 0; j < nt; ++j) {
          res.prompt_tokens.push_back(-1);
        }
      }
    }

    const llama_pos total_pos = mtmd_helper_get_n_pos(chunks);
    if (total_pos <= 0 || static_cast<std::uint64_t>(total_pos) + cfg.n_predict > cfg.n_ctx) {
      mtmd_input_chunks_free(chunks);
      mtmd_free(mctx);
      llama_batch_ext_free(batch);
      llama_free(ctx);
      llama_model_free(model);
      res.status = INKLING_ERR_INVALID_ARG;
      res.error_message = "Vision prompt + n_predict exceeds n_ctx";
      return res;
    }

    const auto t_prefill0 = std::chrono::steady_clock::now();
    llama_pos new_n_past = 0;
    const std::int32_t vrc = mtmd_helper_eval_chunks(
        mctx, ctx, chunks, 0, 0, static_cast<std::int32_t>(cfg.n_batch), true, &new_n_past);
    const auto t_prefill1 = std::chrono::steady_clock::now();
    res.prefill_ms = elapsed_ms(t_prefill0, t_prefill1);
    res.vision_encode_ms = res.prefill_ms;
    node_tracer.first_graph_done = true;
    node_tracer.close();
    mtmd_input_chunks_free(chunks);
    update_mem_samples();

    if (!cfg.vision_keep_loaded) {
      mtmd_free(mctx);
      mctx = nullptr;
      actual_acct.vision_transient_bytes = 0;
      gov.set_app_managed(actual_acct);
      (void)gov.recheck_admission(AdmissionTrigger::VisionUnload);
      res.vision_unloaded_before_decode = true;
    }

    if (vrc != 0) {
      if (mctx != nullptr) mtmd_free(mctx);
      llama_batch_ext_free(batch);
      llama_free(ctx);
      llama_model_free(model);
      res.status = INKLING_ERR_INTERNAL;
      res.error_message = "mtmd_helper_eval_chunks failed with code " + std::to_string(vrc);
      return res;
    }
    if (mctx != nullptr) {
      mtmd_free(mctx);
    }
    n_prompt = static_cast<std::int32_t>(new_n_past);
  } else {
    std::vector<llama_token> prompt_toks;
    if (cfg.fill_prefix_tokens > 0) {
      std::string perr;
      if (!build_deterministic_filled_prefix(vocab, cfg.fill_prefix_tokens, &prompt_toks, &perr)) {
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        res.status = INKLING_ERR_INVALID_ARG;
        res.error_message = perr;
        return res;
      }
      n_prompt = static_cast<std::int32_t>(prompt_toks.size());
    } else {
      prompt_toks.resize(cfg.prompt_text.size() + 32);
      n_prompt = llama_tokenize(
          vocab, cfg.prompt_text.c_str(), static_cast<std::int32_t>(cfg.prompt_text.size()),
          prompt_toks.data(), static_cast<std::int32_t>(prompt_toks.size()), true, true);
      if (n_prompt < 0) {
        prompt_toks.resize(static_cast<std::size_t>(-n_prompt));
        n_prompt = llama_tokenize(
            vocab, cfg.prompt_text.c_str(), static_cast<std::int32_t>(cfg.prompt_text.size()),
            prompt_toks.data(), static_cast<std::int32_t>(prompt_toks.size()), true, true);
      }
      if (n_prompt <= 0) {
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        res.status = INKLING_ERR_INVALID_ARG;
        res.error_message = "llama_tokenize returned <= 0 tokens";
        return res;
      }
      prompt_toks.resize(static_cast<std::size_t>(n_prompt));
    }

    if (static_cast<std::uint64_t>(n_prompt) + cfg.n_predict > cfg.n_ctx) {
      llama_batch_ext_free(batch);
      llama_free(ctx);
      llama_model_free(model);
      res.status = INKLING_ERR_INVALID_ARG;
      res.error_message = "Prompt length (" + std::to_string(n_prompt) + ") + n_predict (" +
                          std::to_string(cfg.n_predict) + ") exceeds n_ctx (" +
                          std::to_string(cfg.n_ctx) + ")";
      return res;
    }

    for (llama_token t : prompt_toks) res.prompt_tokens.push_back(static_cast<std::int32_t>(t));

    // 5. Prefill prompt in chunks of <= n_batch.
    const auto t_prefill0 = std::chrono::steady_clock::now();
    for (std::int32_t off = 0; off < n_prompt; off += static_cast<std::int32_t>(cfg.n_batch)) {
      const std::int32_t chunk =
          std::min<std::int32_t>(static_cast<std::int32_t>(cfg.n_batch), n_prompt - off);
      llama_batch_ext_clear(batch);
      for (std::int32_t i = 0; i < chunk; ++i) {
        const std::int32_t idx = llama_batch_ext_add_token(batch, 0, prompt_toks[off + i]);
        const llama_pos p = off + i;
        llama_batch_ext_set_pos(batch, idx, &p);
      }
      const bool is_last_chunk = (off + chunk == n_prompt);
      if (is_last_chunk) {
        llama_batch_ext_set_output_logits(batch, chunk - 1, true);
      }
      const std::int32_t prc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
      node_tracer.first_graph_done = true;
      node_tracer.close();
      if (prc != 0) {
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        res.status = INKLING_ERR_INTERNAL;
        res.error_message = "prefill llama_process failed with code " + std::to_string(prc);
        return res;
      }
      if ((off % (static_cast<std::int32_t>(cfg.n_batch) * 2)) == 0) {
        update_mem_samples();
      }
    }
    const auto t_prefill1 = std::chrono::steady_clock::now();
    res.prefill_ms = elapsed_ms(t_prefill0, t_prefill1);
  }
  res.actual_filled_prefix_tokens = static_cast<std::uint32_t>(n_prompt);

  float* prefill_logits = llama_get_logits_ith(ctx, -1);
  if (prefill_logits == nullptr) {
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    res.status = INKLING_ERR_INTERNAL;
    res.error_message = "prefill llama_get_logits_ith returned nullptr";
    return res;
  }

  std::uint32_t split_step =
      cfg.kv_ckpt_split_step > 0 ? cfg.kv_ckpt_split_step : (cfg.n_predict / 2);
  if (cfg.n_predict < 2) split_step = 0;
  if (split_step >= cfg.n_predict) split_step = cfg.n_predict - 1;

  std::vector<std::uint8_t> ckpt_state_blob;
  std::vector<float> split_boundary_logits;
  std::vector<float> first_post_split_logits;
  std::vector<std::int32_t> split_committed_tokens;
  std::uint32_t split_pos_cursor = 0;

  const auto t_decode0 = std::chrono::steady_clock::now();
  llama_token cur_tok = argmax_token(prefill_logits, n_vocab);
  res.step_top5_logits.push_back(extract_top5_logits(prefill_logits, n_vocab));
  res.generated_tokens.push_back(static_cast<std::int32_t>(cur_tok));
  if (logits_bin_ofs.is_open()) {
    logits_bin_ofs.write(reinterpret_cast<const char*>(prefill_logits),
                         static_cast<std::streamsize>(n_vocab) * sizeof(float));
  }
  if (cfg.test_kv_ckpt && !cfg.has_vision_input && split_step == 1u) {
    split_boundary_logits.assign(prefill_logits, prefill_logits + n_vocab);
  }

  std::uint32_t decode_tokens_fed = 0;
  double decode_step_sum_ms = 0.0;
  for (std::uint32_t step = 1; step < cfg.n_predict; ++step) {
    if (cfg.test_kv_ckpt && !cfg.has_vision_input && split_step > 0 && step == split_step) {
      // Snapshot state right before feeding generated_tokens[split_step - 1] at pos = n_prompt + split_step - 1.
      const std::size_t state_sz = llama_state_seq_get_size_ext(ctx, 0, 0);
      ckpt_state_blob.resize(state_sz);
      const std::size_t got = llama_state_seq_get_data_ext(ctx, ckpt_state_blob.data(), state_sz, 0, 0);
      ckpt_state_blob.resize(got);
      res.kv_ckpt_bytes = got;
      res.kv_ckpt_split_step = split_step;

      split_committed_tokens = res.prompt_tokens;
      for (std::uint32_t k = 0; k + 1 < split_step; ++k) {
        split_committed_tokens.push_back(res.generated_tokens[k]);
      }
      split_pos_cursor = static_cast<std::uint32_t>(split_committed_tokens.size());
    }

    const llama_token feed_tok =
        res.forced_history ? static_cast<llama_token>(forced_tokens[step - 1]) : cur_tok;
    if (res.forced_history) {
      res.forced_input_tokens.push_back(static_cast<std::int32_t>(feed_tok));
    }

    const auto ts0 = std::chrono::steady_clock::now();
    llama_batch_ext_clear(batch);
    const std::int32_t idx = llama_batch_ext_add_token(batch, 0, feed_tok);
    const llama_pos p = n_prompt + static_cast<llama_pos>(step - 1);
    llama_batch_ext_set_pos(batch, idx, &p);
    llama_batch_ext_set_output_logits(batch, idx, true);
    const std::int32_t drc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (drc != 0) {
      llama_batch_ext_free(batch);
      llama_free(ctx);
      llama_model_free(model);
      res.status = INKLING_ERR_INTERNAL;
      res.error_message = "decode llama_process failed at step " + std::to_string(step);
      return res;
    }
    ++decode_tokens_fed;
    float* step_logits = llama_get_logits_ith(ctx, -1);
    const auto ts1 = std::chrono::steady_clock::now();

    if (step_logits == nullptr) {
      llama_batch_ext_free(batch);
      llama_free(ctx);
      llama_model_free(model);
      res.status = INKLING_ERR_INTERNAL;
      res.error_message = "decode llama_get_logits_ith returned nullptr";
      return res;
    }
    if (logits_bin_ofs.is_open()) {
      logits_bin_ofs.write(reinterpret_cast<const char*>(step_logits),
                           static_cast<std::streamsize>(n_vocab) * sizeof(float));
    }
    if (cfg.test_kv_ckpt && !cfg.has_vision_input && split_step > 0) {
      if (step + 1u == split_step) {
        split_boundary_logits.assign(step_logits, step_logits + n_vocab);
      } else if (step == split_step) {
        first_post_split_logits.assign(step_logits, step_logits + n_vocab);
      }
    }

    const double step_ms = elapsed_ms(ts0, ts1);
    res.token_latencies_ms.push_back(step_ms);
    decode_step_sum_ms += step_ms;

    cur_tok = argmax_token(step_logits, n_vocab);
    res.step_top5_logits.push_back(extract_top5_logits(step_logits, n_vocab));
    res.generated_tokens.push_back(static_cast<std::int32_t>(cur_tok));

    if ((step % 8u) == 0u || step + 1u == cfg.n_predict) {
      update_mem_samples();
    }
  }
  const auto t_decode1 = std::chrono::steady_clock::now();
  disk_io.track_infer_counters = false;
  if (logits_bin_ofs.is_open()) {
    logits_bin_ofs.flush();
    logits_bin_ofs.close();
  }

  const ContextLengthAccounting ctx_len = compute_context_length_accounting(
      res.actual_filled_prefix_tokens, decode_tokens_fed,
      static_cast<std::uint32_t>(res.generated_tokens.size()));
  res.decode_tokens_fed = ctx_len.decode_tokens_fed;
  res.emitted_tokens = ctx_len.emitted_tokens;
  res.actual_total_tokens_processed = ctx_len.committed_kv_tokens;
  res.qualified_filled_length_tokens = ctx_len.committed_kv_tokens;
  res.total_sequence_length_including_final_emitted =
      ctx_len.total_sequence_length_including_final_emitted;

  llama_inkling_ctx_stats_t cstats_post{};
  if (llama_inkling_context_get_stats(ctx, &cstats_post)) {
    res.n_mul_mat_id_total = cstats_post.n_mul_mat_id_total;
    res.n_mul_mat_id_vk = cstats_post.n_mul_mat_id_vk;
    res.n_mul_mat_id_cpu = cstats_post.n_mul_mat_id_cpu;
    res.compute_sched_cpu_bytes =
        std::max(res.compute_sched_cpu_bytes, cstats_post.compute_sched_cpu_bytes);
    res.compute_sched_vk_bytes =
        std::max(res.compute_sched_vk_bytes, cstats_post.compute_sched_vk_bytes);
    res.vk_prealloc_bytes = std::max(res.vk_prealloc_bytes, cstats_post.vk_prealloc_bytes);
    res.reserved_graph_measured = to_measured_breakdown(cstats_post.reserved_graph);
    res.executed_live_graph_peak_measured = to_measured_breakdown(cstats_post.executed_graph_peak);

    const LiveGraphFootprint infer_lg =
        live_graph_from_measured(cstats_post.reserved_graph, cstats_post.executed_graph_peak);
    gov.set_live_graph(infer_lg);
    actual_acct.live_graph_peak_bytes = infer_lg.total_bytes();
    actual_acct.vulkan_driver_overhead_bytes = res.vk_prealloc_bytes;
    gov.set_app_managed(actual_acct);
    res.app_managed_peak_bytes =
        std::max(res.app_managed_peak_bytes, actual_acct.total_peak_bytes());
    const AdmissionDecision infer_dec = gov.recheck_admission(AdmissionTrigger::ContextGrowth);
    if (!infer_dec.admitted) {
      res.budget_rejected = true;
      res.status = infer_dec.status;
      res.error_message = "Post-inference measured live-graph budget gate rejected run: " +
                          infer_dec.reason;
    }
  }

  std::uint64_t rchar_i1 = 0, rbytes_i1 = 0;
  if (io_ok0 && read_proc_self_io(&rchar_i1, &rbytes_i1)) {
    res.proc_io_available = true;
    res.proc_io_rchar_infer_delta = rchar_i1 >= rchar_i0 ? (rchar_i1 - rchar_i0) : 0;
    res.proc_io_read_bytes_infer_delta = rbytes_i1 >= rbytes_i0 ? (rbytes_i1 - rbytes_i0) : 0;
  }

  res.ttft_ms = res.prefill_ms;
  res.decode_total_ms = decode_step_sum_ms > 0.0 ? decode_step_sum_ms : elapsed_ms(t_decode0, t_decode1);
  if (!res.token_latencies_ms.empty()) {
    res.mean_itl_ms = res.decode_total_ms / static_cast<double>(res.token_latencies_ms.size());
    res.p50_itl_ms = percentile_ms(res.token_latencies_ms, 0.50);
    res.p95_itl_ms = percentile_ms(res.token_latencies_ms, 0.95);
    res.decode_tok_s =
        res.decode_total_ms > 0.0
            ? (static_cast<double>(res.token_latencies_ms.size()) * 1000.0 / res.decode_total_ms)
            : 0.0;
  }

  res.prefill_decode_logical_pread_bytes = disk_io.infer_logical_pread_bytes.load();
  res.prefill_decode_odirect_aligned_bytes = disk_io.infer_odirect_aligned_bytes.load();
  res.prefill_decode_stage_calls = disk_io.infer_stage_calls.load();
  res.prefill_decode_staged_experts = disk_io.infer_staged_experts.load();
  res.moe_hits = disk_io.moe_hits.load();
  res.moe_misses = disk_io.moe_misses.load();
  res.moe_cold_fetches = disk_io.moe_cold_fetches.load();

  // Detokenize generated sequence for human inspection.
  std::string gen_str;
  for (std::int32_t tid : res.generated_tokens) {
    char piece[256];
    const std::int32_t nch =
        llama_token_to_piece(vocab, tid, piece, static_cast<std::int32_t>(sizeof(piece)), 0, false);
    if (nch > 0 && nch <= static_cast<std::int32_t>(sizeof(piece))) {
      gen_str.append(piece, static_cast<std::size_t>(nch));
    }
  }
  res.generated_text = gen_str;

  // Destroy uninterrupted context BEFORE checkpoint verification so resume creates a
  // brand-new llama_context cleanly without doubling KV/MoE allocations on mobile.
  llama_batch_ext_free(batch);
  batch = nullptr;
  llama_free(ctx);
  ctx = nullptr;

  // 6. Verify kv_ckpt_v1 contract in a fresh context (or explicit media refusal for vision).
  res.kv_ckpt_requested = cfg.test_kv_ckpt;
  if (cfg.test_kv_ckpt && !res.budget_rejected) {
    res.kv_ckpt_tested = true;
    const fs::path ckpt_dir = fs::path(cfg.kv_ckpt_dir.empty() ? "/tmp" : cfg.kv_ckpt_dir);
    std::error_code ec;
    fs::create_directories(ckpt_dir, ec);
    const fs::path ckpt_path = ckpt_dir / ("track1_g1_" + std::to_string(::getpid()) + ".inkv");

    KvCheckpointProducerIdentity prod{};
    prod.pack_sha256 = pack->pack_sha256();
    prod.backend_id = (cfg.backend == Track1Backend::Vulkan) ? INKLING_BACKEND_TRACK1_GGUF_VULKAN
                                                             : INKLING_BACKEND_TRACK1_GGUF_CPU;
    prod.backend_layout_version = 1;
    prod.act_dtype = INKLING_ACT_F16;
    prod.swa_type_k = cfg.swa_kv_dtype;
    prod.swa_type_v = cfg.swa_kv_dtype;
    prod.full_type_k = cfg.full_kv_dtype;
    prod.full_type_v = cfg.full_kv_dtype;
    prod.max_ctx_at_save = cfg.n_ctx;

    KvCheckpointReaderIdentity reader{};
    reader.identity_known = true;
    reader.pack_sha256 = prod.pack_sha256;
    reader.backend_id = prod.backend_id;
    reader.backend_layout_version = prod.backend_layout_version;
    reader.act_dtype = prod.act_dtype;
    reader.swa_type_k = prod.swa_type_k;
    reader.swa_type_v = prod.swa_type_v;
    reader.full_type_k = prod.full_type_k;
    reader.full_type_v = prod.full_type_v;
    reader.max_ctx_capacity = cfg.n_ctx;
    KvNumericalSettings num{};

    if (cfg.has_vision_input) {
      KvStateSnapshot media_snap{};
      media_snap.has_media = true;
      media_snap.pos = static_cast<std::uint32_t>(n_prompt);
      media_snap.prompt_sha256 = hash_committed_tokens_v1(res.prompt_tokens, media_snap.pos);
      media_snap.namespace_sha256 =
          hash_namespace_template_v1(cfg.session_namespace, cfg.chat_template_id);
      std::string merr;
      const inkling_status_t mrc =
          KvCheckpointStore::save_v1(ckpt_path.string(), prod, num, media_snap, &merr);
      res.kv_ckpt_media_rejected =
          (mrc == INKLING_ERR_MEDIA_CKPT_REJECTED_V1 && !fs::exists(ckpt_path, ec));
      res.kv_ckpt_passed = res.kv_ckpt_media_rejected;
      if (!res.kv_ckpt_passed) {
        res.kv_ckpt_error = "Media checkpoint save_v1 was not cleanly rejected: " + merr;
      }
      fs::remove(ckpt_path, ec);
    } else if (split_step == 0 || split_step >= cfg.n_predict || ckpt_state_blob.empty() ||
               split_boundary_logits.size() != static_cast<std::size_t>(n_vocab)) {
      res.kv_ckpt_skipped = true;
      res.kv_ckpt_passed = false;
      res.kv_ckpt_error =
          "Requested kv_ckpt_v1 check skipped due to invalid split_step, state blob, or boundary logits";
    } else {
      const Sha256Digest committed_sha =
          hash_committed_tokens_v1(split_committed_tokens, split_pos_cursor);
      const Sha256Digest ns_sha =
          hash_namespace_template_v1(cfg.session_namespace, cfg.chat_template_id);
      res.kv_ckpt_committed_token_count = split_pos_cursor;
      res.kv_ckpt_committed_sha256_hex = digest_to_hex(committed_sha);
      res.kv_ckpt_namespace_sha256_hex = digest_to_hex(ns_sha);

      KvStateSnapshot snap{};
      snap.has_media = false;
      snap.pos = split_pos_cursor;
      snap.prompt_sha256 = committed_sha;
      snap.namespace_sha256 = ns_sha;
      const std::uint32_t swa_beg = (split_pos_cursor > 1024u) ? (split_pos_cursor - 1024u) : 0u;
      for (std::uint32_t p = swa_beg; p < split_pos_cursor; ++p) {
        snap.swa_positions.push_back(static_cast<std::int32_t>(p));
      }
      for (std::uint32_t p = 0; p < split_pos_cursor; ++p) {
        snap.full_positions.push_back(static_cast<std::int32_t>(p));
      }
      snap.full_kv_bytes = std::move(ckpt_state_blob);
      snap.boundary_logits = split_boundary_logits;

      std::string ckpt_err;
      if (KvCheckpointStore::save_v1(ckpt_path.string(), prod, num, snap, &ckpt_err) != INKLING_OK) {
        res.kv_ckpt_error = "save_v1 failed: " + ckpt_err;
      } else {
        KvStateSnapshot loaded{};
        if (KvCheckpointStore::load_v1(ckpt_path.string(), reader, num, committed_sha, ns_sha, 1,
                                       &loaded, &ckpt_err) != INKLING_OK) {
          res.kv_ckpt_error = "load_v1 failed: " + ckpt_err;
        } else {
          res.kv_ckpt_boundary_logits_count =
              static_cast<std::uint32_t>(loaded.boundary_logits.size());
          std::int32_t selected_tok = -1;
          double boundary_diff = -1.0;
          const inkling_status_t b_rc = validate_boundary_logits_v1(
              loaded.boundary_logits, split_boundary_logits, static_cast<std::size_t>(n_vocab),
              cfg.kv_ckpt_max_logit_diff, &selected_tok, &boundary_diff, &ckpt_err);
          res.kv_ckpt_boundary_selected_token = selected_tok;
          res.kv_ckpt_boundary_max_abs_logit_diff = boundary_diff;

          if (loaded.pos != split_pos_cursor || loaded.full_positions != snap.full_positions) {
            res.kv_ckpt_error = "loaded checkpoint pos/full_positions mismatch";
          } else if (b_rc != INKLING_OK || selected_tok < 0) {
            res.kv_ckpt_error = "boundary logit validation failed: " + ckpt_err;
          } else if (selected_tok != res.generated_tokens[split_step - 1]) {
            res.kv_ckpt_error = "file-selected boundary token " + std::to_string(selected_tok) +
                                " diverged from uninterrupted token " +
                                std::to_string(res.generated_tokens[split_step - 1]);
          } else {
            llama_context_params fresh_cparams = cparams;
            fresh_cparams.cb_eval = nullptr;
            fresh_cparams.cb_eval_user_data = nullptr;
            llama_context* fresh_ctx = llama_init_from_model(model, fresh_cparams);
            res.kv_ckpt_fresh_context_used = (fresh_ctx != nullptr);
            if (fresh_ctx == nullptr) {
              res.kv_ckpt_error = "fresh llama_init_from_model returned nullptr";
            } else {
              llama_batch_ext* fresh_batch = llama_batch_ext_init(fresh_ctx);
              llama_memory_t fresh_mem = llama_get_memory(fresh_ctx);
              if (fresh_batch == nullptr) {
                res.kv_ckpt_error = "fresh llama_batch_ext_init returned nullptr";
              } else {
                const std::size_t applied = llama_state_seq_set_data_ext(
                    fresh_ctx, loaded.full_kv_bytes.data(), loaded.full_kv_bytes.size(), 0, 0);
                res.kv_ckpt_resumed_pos_max =
                    static_cast<std::int32_t>(llama_memory_seq_pos_max(fresh_mem, 0));
                if (applied != loaded.full_kv_bytes.size()) {
                  res.kv_ckpt_error =
                      "llama_state_seq_set_data_ext restored " + std::to_string(applied) +
                      " bytes vs expected " + std::to_string(loaded.full_kv_bytes.size());
                } else if (res.kv_ckpt_resumed_pos_max !=
                           static_cast<std::int32_t>(loaded.pos) - 1) {
                  res.kv_ckpt_error = "fresh context resumed_pos_max " +
                                      std::to_string(res.kv_ckpt_resumed_pos_max) +
                                      " != expected " +
                                      std::to_string(static_cast<std::int32_t>(loaded.pos) - 1);
                } else {
                  bool resume_ok = true;
                  // Select first resumed token strictly from the checkpoint file's boundary logits.
                  llama_token r_tok = static_cast<llama_token>(selected_tok);
                  for (std::uint32_t rstep = split_step; rstep < cfg.n_predict; ++rstep) {
                    llama_batch_ext_clear(fresh_batch);
                    const std::int32_t idx = llama_batch_ext_add_token(fresh_batch, 0, r_tok);
                    const llama_pos rp =
                        static_cast<llama_pos>(loaded.pos) + static_cast<llama_pos>(rstep - split_step);
                    llama_batch_ext_set_pos(fresh_batch, idx, &rp);
                    llama_batch_ext_set_output_logits(fresh_batch, idx, true);
                    if (llama_process(fresh_ctx, LLAMA_PROCESS_TYPE_DECODE, fresh_batch) != 0) {
                      res.kv_ckpt_error = "fresh resumed llama_process failed";
                      resume_ok = false;
                      break;
                    }
                    float* rlogits = llama_get_logits_ith(fresh_ctx, -1);
                    if (rlogits == nullptr) {
                      res.kv_ckpt_error = "fresh resumed llama_get_logits_ith nullptr";
                      resume_ok = false;
                      break;
                    }
                    if (rstep == split_step && !first_post_split_logits.empty()) {
                      double max_diff = 0.0;
                      for (std::int32_t v = 0; v < n_vocab; ++v) {
                        max_diff = std::max(
                            max_diff,
                            static_cast<double>(std::fabs(rlogits[v] - first_post_split_logits[v])));
                      }
                      res.kv_ckpt_max_abs_first_logit_diff = max_diff;
                    }
                    r_tok = argmax_token(rlogits, n_vocab);
                    res.kv_ckpt_resumed_tokens.push_back(static_cast<std::int32_t>(r_tok));
                  }
                  if (resume_ok) {
                    bool all_match =
                        (res.kv_ckpt_resumed_tokens.size() == (cfg.n_predict - split_step));
                    for (std::size_t k = 0; k < res.kv_ckpt_resumed_tokens.size() && all_match; ++k) {
                      if (res.kv_ckpt_resumed_tokens[k] != res.generated_tokens[split_step + k]) {
                        all_match = false;
                      }
                    }
                    const bool first_logit_ok =
                        (res.kv_ckpt_max_abs_first_logit_diff >= 0.0 &&
                         res.kv_ckpt_max_abs_first_logit_diff <= cfg.kv_ckpt_max_logit_diff);
                    const bool boundary_logit_ok =
                        (res.kv_ckpt_boundary_max_abs_logit_diff >= 0.0 &&
                         res.kv_ckpt_boundary_max_abs_logit_diff <= cfg.kv_ckpt_max_logit_diff);
                    res.kv_ckpt_passed = all_match && first_logit_ok && boundary_logit_ok;
                    if (!all_match) {
                      res.kv_ckpt_error = "resumed tokens diverged from uninterrupted run";
                    } else if (!first_logit_ok || !boundary_logit_ok) {
                      res.kv_ckpt_error = "logit diff exceeded tolerance";
                    }
                  }
                }
              }
              if (fresh_batch != nullptr) llama_batch_ext_free(fresh_batch);
              llama_free(fresh_ctx);
            }
          }
        }
      }
      fs::remove(ckpt_path, ec);
    }
  }

  llama_model_free(model);

  res.passed = !res.budget_rejected &&
               (res.generated_tokens.size() == cfg.n_predict) &&
               (!res.kv_ckpt_requested ||
                (!res.kv_ckpt_skipped && res.kv_ckpt_tested && res.kv_ckpt_passed));
  return res;
}

std::string track1_result_to_json(const Track1RunResult& res, const Track1RunConfig& cfg) {
  std::ostringstream os;
  os << "{\n";
  os << "  \"passed\": " << (res.passed ? "true" : "false") << ",\n";
  os << "  \"budget_rejected\": " << (res.budget_rejected ? "true" : "false") << ",\n";
  os << "  \"forced_history\": " << (res.forced_history ? "true" : "false") << ",\n";
  os << "  \"status\": " << static_cast<int>(res.status) << ",\n";
  os << "  \"error\": \"" << json_esc(res.error_message) << "\",\n";
  os << "  \"prompt_id\": \"" << json_esc(cfg.prompt_id) << "\",\n";
  os << "  \"chat_template_id\": \"" << json_esc(cfg.chat_template_id) << "\",\n";
  os << "  \"backend\": \"" << json_esc(res.backend_name) << "\",\n";
  os << "  \"mode\": \"" << json_esc(res.mode_name) << "\",\n";
  os << "  \"model_path\": \"" << json_esc(cfg.model_path) << "\",\n";
  os << "  \"pack_sha256\": \"" << json_esc(res.pack_sha256_hex) << "\",\n";
  os << "  \"pack_size_bytes\": " << res.pack_size_bytes << ",\n";
  os << "  \"config\": {\n";
  os << "    \"n_ctx\": " << cfg.n_ctx << ",\n";
  os << "    \"n_ubatch\": " << cfg.n_ubatch << ",\n";
  os << "    \"n_batch\": " << cfg.n_batch << ",\n";
  os << "    \"n_threads\": " << cfg.n_threads << ",\n";
  os << "    \"n_threads_batch\": " << cfg.n_threads_batch << ",\n";
  os << "    \"n_predict\": " << cfg.n_predict << ",\n";
  os << "    \"fill_prefix_tokens\": " << cfg.fill_prefix_tokens << ",\n";
  os << "    \"moe_cache_mib\": " << cfg.moe_cache_mib << ",\n";
  os << "    \"staging_ring_cap_mib\": " << cfg.staging_ring_cap_mib << ",\n";
  os << "    \"flash_attn\": " << (cfg.flash_attn ? "true" : "false") << ",\n";
  os << "    \"kv_dtype\": \"F16\",\n";
  os << "    \"vision_use_gpu\": " << (cfg.vision_use_gpu ? "true" : "false") << ",\n";
  os << "    \"kv_ckpt_max_logit_diff\": " << cfg.kv_ckpt_max_logit_diff << ",\n";
  os << "    \"odirect_requested\": " << (cfg.use_odirect ? "true" : "false") << ",\n";
  os << "    \"odirect_active\": " << (res.odirect_active ? "true" : "false") << ",\n";
  os << "    \"use_extra_bufts\": " << (cfg.use_extra_bufts ? "true" : "false") << ",\n";
  os << "    \"posix_fadvise_dontneed\": " << (cfg.posix_fadvise_dontneed ? "true" : "false") << "\n";
  os << "  },\n";

  os << "  \"context_qualification\": {\n";
  os << "    \"allocated_ctx_capacity\": " << cfg.n_ctx << ",\n";
  os << "    \"reserved_graph_n_kv\": " << res.reserved_graph_measured.max_n_kv << ",\n";
  os << "    \"actual_filled_prefix_tokens\": " << res.actual_filled_prefix_tokens << ",\n";
  os << "    \"decode_tokens_fed\": " << res.decode_tokens_fed << ",\n";
  os << "    \"actual_total_tokens_processed\": " << res.actual_total_tokens_processed << ",\n";
  os << "    \"committed_kv_length_tokens\": " << res.actual_total_tokens_processed << ",\n";
  os << "    \"emitted_tokens\": " << res.emitted_tokens << ",\n";
  os << "    \"total_sequence_length_including_final_emitted\": "
     << res.total_sequence_length_including_final_emitted << ",\n";
  os << "    \"executed_graph_n_kv_max\": " << res.executed_live_graph_peak_measured.max_n_kv << ",\n";
  os << "    \"qualified_filled_length_tokens\": " << res.qualified_filled_length_tokens << "\n";
  os << "  },\n";

  os << "  \"vision\": {\n";
  os << "    \"enabled\": " << (cfg.has_vision_input ? "true" : "false") << ",\n";
  os << "    \"mmproj_sha256\": \"" << json_esc(res.mmproj_sha256_hex) << "\",\n";
  os << "    \"mmproj_size_bytes\": " << res.mmproj_size_bytes << ",\n";
  os << "    \"vision_rgb_sha256\": \"" << json_esc(res.vision_rgb_sha256_hex) << "\",\n";
  os << "    \"image_tokens\": " << res.vision_image_tokens << ",\n";
  os << "    \"encode_ms\": " << res.vision_encode_ms << ",\n";
  os << "    \"used_gpu\": " << (res.vision_used_gpu ? "true" : "false") << ",\n";
  os << "    \"unloaded_before_decode\": " << (res.vision_unloaded_before_decode ? "true" : "false") << "\n";
  os << "  },\n";

  os << "  \"prompt_tokens\": [";
  for (std::size_t i = 0; i < res.prompt_tokens.size(); ++i) {
    if (i > 0) os << ", ";
    os << res.prompt_tokens[i];
  }
  os << "],\n";

  if (!res.forced_input_tokens.empty()) {
    os << "  \"forced_input_tokens\": [";
    for (std::size_t i = 0; i < res.forced_input_tokens.size(); ++i) {
      if (i > 0) os << ", ";
      os << res.forced_input_tokens[i];
    }
    os << "],\n";
  }

  os << "  \"generated_tokens\": [";
  for (std::size_t i = 0; i < res.generated_tokens.size(); ++i) {
    if (i > 0) os << ", ";
    os << res.generated_tokens[i];
  }
  os << "],\n";
  os << "  \"generated_text\": \"" << json_esc(res.generated_text) << "\",\n";

  os << "  \"step_top5_logits\": [\n";
  for (std::size_t si = 0; si < res.step_top5_logits.size(); ++si) {
    os << "    [";
    const auto& row = res.step_top5_logits[si];
    for (std::size_t j = 0; j < row.size(); ++j) {
      if (j > 0) os << ", ";
      os << "{\"id\":" << row[j].token_id << ",\"logit\":" << row[j].logit << "}";
    }
    os << "]" << (si + 1 < res.step_top5_logits.size() ? "," : "") << "\n";
  }
  os << "  ],\n";

  os << "  \"kv_checkpoint_v1\": {\n";
  os << "    \"requested\": " << (res.kv_ckpt_requested ? "true" : "false") << ",\n";
  os << "    \"tested\": " << (res.kv_ckpt_tested ? "true" : "false") << ",\n";
  os << "    \"passed\": " << (res.kv_ckpt_passed ? "true" : "false") << ",\n";
  os << "    \"skipped\": " << (res.kv_ckpt_skipped ? "true" : "false") << ",\n";
  os << "    \"fresh_context_used\": " << (res.kv_ckpt_fresh_context_used ? "true" : "false") << ",\n";
  os << "    \"media_rejected\": " << (res.kv_ckpt_media_rejected ? "true" : "false") << ",\n";
  os << "    \"error\": \"" << json_esc(res.kv_ckpt_error) << "\",\n";
  os << "    \"state_bytes\": " << res.kv_ckpt_bytes << ",\n";
  os << "    \"split_step\": " << res.kv_ckpt_split_step << ",\n";
  os << "    \"committed_token_count\": " << res.kv_ckpt_committed_token_count << ",\n";
  os << "    \"committed_sha256\": \"" << json_esc(res.kv_ckpt_committed_sha256_hex) << "\",\n";
  os << "    \"namespace_sha256\": \"" << json_esc(res.kv_ckpt_namespace_sha256_hex) << "\",\n";
  os << "    \"boundary_logits_count\": " << res.kv_ckpt_boundary_logits_count << ",\n";
  os << "    \"boundary_selected_token\": " << res.kv_ckpt_boundary_selected_token << ",\n";
  os << "    \"boundary_max_abs_logit_diff\": " << res.kv_ckpt_boundary_max_abs_logit_diff << ",\n";
  os << "    \"resumed_pos_max\": " << res.kv_ckpt_resumed_pos_max << ",\n";
  os << "    \"max_abs_first_logit_diff\": " << res.kv_ckpt_max_abs_first_logit_diff << ",\n";
  os << "    \"resumed_tokens\": [";
  for (std::size_t i = 0; i < res.kv_ckpt_resumed_tokens.size(); ++i) {
    if (i > 0) os << ", ";
    os << res.kv_ckpt_resumed_tokens[i];
  }
  os << "]\n";
  os << "  },\n";

  os << "  \"timing\": {\n";
  os << "    \"pack_verify_ms\": " << res.pack_verify_ms << ",\n";
  os << "    \"model_load_ms\": " << res.model_load_ms << ",\n";
  os << "    \"prefill_ms\": " << res.prefill_ms << ",\n";
  os << "    \"ttft_ms\": " << res.ttft_ms << ",\n";
  os << "    \"decode_total_ms\": " << res.decode_total_ms << ",\n";
  os << "    \"mean_itl_ms\": " << res.mean_itl_ms << ",\n";
  os << "    \"p50_itl_ms\": " << res.p50_itl_ms << ",\n";
  os << "    \"p95_itl_ms\": " << res.p95_itl_ms << ",\n";
  os << "    \"decode_tok_s\": " << res.decode_tok_s << "\n";
  os << "  },\n";

  os << "  \"io\": {\n";
  os << "    \"proc_io_available\": " << (res.proc_io_available ? "true" : "false") << ",\n";
  os << "    \"proc_io_rchar_load_delta\": " << res.proc_io_rchar_load_delta << ",\n";
  os << "    \"proc_io_read_bytes_load_delta\": " << res.proc_io_read_bytes_load_delta << ",\n";
  os << "    \"proc_io_rchar_infer_delta\": " << res.proc_io_rchar_infer_delta << ",\n";
  os << "    \"proc_io_read_bytes_infer_delta\": " << res.proc_io_read_bytes_infer_delta << ",\n";
  os << "    \"prefill_decode_logical_pread_bytes\": " << res.prefill_decode_logical_pread_bytes << ",\n";
  os << "    \"prefill_decode_odirect_aligned_bytes\": " << res.prefill_decode_odirect_aligned_bytes << ",\n";
  os << "    \"prefill_decode_stage_calls\": " << res.prefill_decode_stage_calls << ",\n";
  os << "    \"prefill_decode_staged_experts\": " << res.prefill_decode_staged_experts << ",\n";
  os << "    \"moe_hits\": " << res.moe_hits << ",\n";
  os << "    \"moe_misses\": " << res.moe_misses << ",\n";
  os << "    \"moe_cold_fetches\": " << res.moe_cold_fetches << "\n";
  os << "  },\n";

  os << "  \"memory\": {\n";
  os << "    \"model_ram_bytes\": " << res.model_ram_bytes << ",\n";
  os << "    \"model_vulkan_bytes\": " << res.model_vulkan_bytes << ",\n";
  os << "    \"model_disk_declared_bytes\": " << res.model_disk_declared_bytes << ",\n";
  os << "    \"kv_memory_bytes\": " << res.kv_memory_bytes << ",\n";
  os << "    \"kv_swa_bytes\": " << res.kv_swa_bytes << ",\n";
  os << "    \"kv_full_bytes\": " << res.kv_full_bytes << ",\n";
  os << "    \"conv_state_bytes\": " << res.conv_state_bytes << ",\n";
  os << "    \"moe_cache_bytes\": " << res.moe_cache_bytes << ",\n";
  os << "    \"moe_cache_groups\": " << res.moe_cache_groups << ",\n";
  os << "    \"moe_cache_max_bank_bytes\": " << res.moe_cache_max_bank_bytes << ",\n";
  os << "    \"moe_cache_min_group_slots\": " << res.moe_cache_min_group_slots << ",\n";
  os << "    \"compute_sched_cpu_bytes\": " << res.compute_sched_cpu_bytes << ",\n";
  os << "    \"compute_sched_vk_bytes\": " << res.compute_sched_vk_bytes << ",\n";
  os << "    \"vk_prealloc_bytes\": " << res.vk_prealloc_bytes << ",\n";
  os << "    \"vk_max_storage_buffer_range\": " << res.vk_max_storage_buffer_range << ",\n";
  os << "    \"n_mul_mat_id_total\": " << res.n_mul_mat_id_total << ",\n";
  os << "    \"n_mul_mat_id_vk\": " << res.n_mul_mat_id_vk << ",\n";
  os << "    \"n_mul_mat_id_cpu\": " << res.n_mul_mat_id_cpu << ",\n";
  os << "    \"app_managed_peak_bytes\": " << res.app_managed_peak_bytes << ",\n";
  os << "    \"hard_process_budget_bytes\": " << res.hard_process_budget_bytes << ",\n";
  os << "    \"os_headroom_reserve_bytes\": " << res.os_headroom_reserve_bytes << ",\n";
  os << "    \"vm_rss_before_bytes\": " << res.mem_before.vm_rss_bytes << ",\n";
  os << "    \"vm_rss_after_load_bytes\": " << res.mem_after_load.vm_rss_bytes << ",\n";
  os << "    \"vm_rss_peak_bytes\": " << res.mem_peak_after_infer.vm_rss_bytes << ",\n";
  os << "    \"pss_total_peak_bytes\": " << res.mem_peak_after_infer.pss_total_bytes << ",\n";
  os << "    \"rss_anon_peak_bytes\": " << res.mem_peak_after_infer.rss_anon_bytes << ",\n";
  os << "    \"rss_file_peak_bytes\": " << res.mem_peak_after_infer.rss_file_bytes << ",\n";
  os << "    \"private_dirty_peak_bytes\": " << res.mem_peak_after_infer.private_dirty_bytes << ",\n";
  os << "    \"mem_available_before_bytes\": " << res.mem_before.mem_available_bytes << ",\n";
  os << "    \"mem_available_after_load_bytes\": " << res.mem_after_load.mem_available_bytes << ",\n";
  os << "    \"mem_available_min_bytes\": " << res.mem_available_min_bytes << ",\n";
  os << "    \"vulkan_probed\": " << (res.vulkan_probed ? "true" : "false") << ",\n";
  os << "    \"vulkan_budget_ext_present\": " << (res.vulkan_budget_ext_present ? "true" : "false") << ",\n";
  os << "    \"vk_heap0_static_bytes\": " << res.vk_heap0_static_bytes << ",\n";
  os << "    \"vk_heap0_budget_bytes\": " << res.vk_heap0_budget_bytes << ",\n";
  os << "    \"vk_heap0_usage_bytes\": " << res.vk_heap0_usage_bytes << ",\n";
  write_graph_mem_json(os, "reserved_graph_measured", res.reserved_graph_measured, "    ");
  os << ",\n";
  write_graph_mem_json(os, "executed_live_graph_peak_measured",
                       res.executed_live_graph_peak_measured, "    ");
  os << "\n";
  os << "  }\n";
  os << "}\n";
  return os.str();
}

}  // namespace inkling
