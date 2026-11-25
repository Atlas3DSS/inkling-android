#include "inkling/memory_budget.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

namespace inkling {
namespace {

std::uint64_t sat_add(std::uint64_t a, std::uint64_t b) noexcept {
  if (a > std::numeric_limits<std::uint64_t>::max() - b) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return a + b;
}

bool is_kv_quantized(inkling_kv_dtype_t dt) noexcept {
  return dt == INKLING_KV_FP8_E4M3 || dt == INKLING_KV_Q8_0 || dt == INKLING_KV_Q4_0;
}

bool is_valid_kv_dtype(inkling_kv_dtype_t dt) noexcept {
  return dt == INKLING_KV_F16 || dt == INKLING_KV_BF16 || dt == INKLING_KV_FP8_E4M3 ||
         dt == INKLING_KV_Q8_0 || dt == INKLING_KV_Q4_0;
}

bool parse_kb_line(const std::string& line, const char* key, std::uint64_t* out_bytes) {
  const std::size_t klen = std::char_traits<char>::length(key);
  if (line.compare(0, klen, key) != 0) return false;
  std::istringstream iss(line.substr(klen));
  std::uint64_t kb = 0;
  if (!(iss >> kb)) return false;
  *out_bytes = kb * 1024ull;
  return true;
}

}  // namespace

std::uint64_t LiveGraphFootprint::total_bytes() const noexcept {
  std::uint64_t t = scores_bytes;
  t = sat_add(t, softmax_bytes);
  t = sat_add(t, bias_kq_b_bytes);
  t = sat_add(t, contiguous_copies_bytes);
  t = sat_add(t, backend_workspace_bytes);
  return t;
}

std::uint64_t AppManagedAccounting::total_peak_bytes() const noexcept {
  std::uint64_t t = resident_weights_bytes;
  t = sat_add(t, kv_swa_bytes);
  t = sat_add(t, kv_full_bytes);
  t = sat_add(t, conv_state_bytes);
  t = sat_add(t, live_graph_peak_bytes);
  t = sat_add(t, staging_ring_bytes);
  t = sat_add(t, io_bounce_inflight_bytes);
  t = sat_add(t, vision_transient_bytes);
  t = sat_add(t, vulkan_driver_overhead_bytes);
  t = sat_add(t, native_art_cost_bytes);
  return t;
}

MemoryBudgetGovernor::MemoryBudgetGovernor(const inkling_memory_budget_config_t& cfg,
                                           const inkling_kv_layout_t& kv_layout)
    : cfg_(cfg), kv_layout_(kv_layout) {}

bool MemoryBudgetGovernor::validate_kv_layout(const inkling_kv_layout_t& layout,
                                              inkling_status_t* out_status,
                                              std::string* out_reason) {
  if (!inkling_check_abi_header(layout.struct_size, sizeof(layout), layout.abi_version)) {
    if (out_status) *out_status = INKLING_ERR_ABI_MISMATCH;
    if (out_reason) *out_reason = "inkling_kv_layout_t ABI/size mismatch";
    return false;
  }
  if (!is_valid_kv_dtype(layout.swa_type_k) || !is_valid_kv_dtype(layout.swa_type_v) ||
      !is_valid_kv_dtype(layout.full_type_k) || !is_valid_kv_dtype(layout.full_type_v) ||
      layout.n_ctx == 0 || layout.n_ubatch == 0) {
    if (out_status) *out_status = INKLING_ERR_INVALID_ARG;
    if (out_reason) *out_reason = "invalid KV layout parameters or dtype";
    return false;
  }
  const bool distinct_swa_full =
      (layout.swa_type_k != layout.full_type_k) || (layout.swa_type_v != layout.full_type_v);
  if (distinct_swa_full && layout.separate_swa_full_kv_verified == 0) {
    if (out_status) *out_status = INKLING_ERR_UNSUPPORTED_KV_COMBO;
    if (out_reason) {
      *out_reason = "separate SWA and full KV dtypes require verified split-cache support";
    }
    return false;
  }
  if ((is_kv_quantized(layout.swa_type_v) || is_kv_quantized(layout.full_type_v)) &&
      layout.bias_aware_quant_v_verified == 0) {
    if (out_status) *out_status = INKLING_ERR_UNSUPPORTED_KV_COMBO;
    if (out_reason) {
      *out_reason = "quantized V cache requires a verified bias-aware quantized-V attention path";
    }
    return false;
  }
  return true;
}

AdmissionDecision MemoryBudgetGovernor::recheck_admission(AdmissionTrigger trigger) const {
  AdmissionDecision d;
  d.trigger = trigger;
  d.staging_used_bytes = acct_.staging_ring_bytes;
  d.staging_cap_bytes = cfg_.staging_ring_capacity_bytes;
  d.app_managed_peak_bytes = acct_.total_peak_bytes();
  d.os_headroom_reserve_bytes = cfg_.os_headroom_reserve_bytes;
  d.hard_process_budget_bytes = cfg_.hard_process_budget_bytes;
  d.required_total_bytes = sat_add(d.app_managed_peak_bytes, d.os_headroom_reserve_bytes);

  if (!inkling_check_abi_header(cfg_.struct_size, sizeof(cfg_), cfg_.abi_version)) {
    d.admitted = false;
    d.status = INKLING_ERR_ABI_MISMATCH;
    d.reason = "inkling_memory_budget_config_t ABI/size mismatch";
    return d;
  }

  inkling_status_t kv_status = INKLING_OK;
  std::string kv_reason;
  if (!validate_kv_layout(kv_layout_, &kv_status, &kv_reason)) {
    d.admitted = false;
    d.status = kv_status;
    d.reason = kv_reason;
    return d;
  }

  if (acct_.live_graph_peak_bytes < live_graph_.total_bytes()) {
    d.admitted = false;
    d.status = INKLING_ERR_INVALID_ARG;
    d.reason = "live_graph_peak_bytes cannot be smaller than live graph components sum";
    return d;
  }

  if (acct_.staging_ring_bytes > cfg_.staging_ring_capacity_bytes) {
    d.admitted = false;
    d.status = INKLING_ERR_BUDGET_EXCEEDED;
    d.reason = "staging_ring_bytes (" + std::to_string(acct_.staging_ring_bytes) +
               ") exceeds staging_ring_capacity_bytes (" +
               std::to_string(cfg_.staging_ring_capacity_bytes) + ")";
    return d;
  }

  if (d.required_total_bytes > cfg_.hard_process_budget_bytes) {
    d.admitted = false;
    d.status = INKLING_ERR_BUDGET_EXCEEDED;
    d.reason = "app-managed peak + OS headroom (" + std::to_string(d.required_total_bytes) +
               ") exceeds hard_process_budget_bytes (" +
               std::to_string(cfg_.hard_process_budget_bytes) + ")";
    return d;
  }

  d.admitted = true;
  d.status = INKLING_OK;
  d.reason = "admitted";
  return d;
}

inkling_status_t PerHeapBudgetGovernor::try_allocate(std::uint32_t heap_index,
                                                     std::uint64_t alloc_bytes,
                                                     const VulkanHeapSnapshot& snapshot,
                                                     std::string* out_reason) {
  if (heap_index >= snapshot.heap_count || heap_index >= VulkanHeapSnapshot::kMaxHeaps) {
    if (out_reason) *out_reason = "invalid Vulkan heap_index";
    return INKLING_ERR_INVALID_ARG;
  }

  std::uint64_t remaining = 0;
  if (snapshot.budget_ext_present) {
    const std::uint64_t budget = snapshot.heap_budget[heap_index];
    const std::uint64_t usage_plus_reserve =
        sat_add(snapshot.heap_usage[heap_index], per_heap_reserve_bytes_);
    remaining = (budget > usage_plus_reserve) ? (budget - usage_plus_reserve) : 0;
  } else {
    std::uint64_t ceiling = snapshot.static_heap_size[heap_index];
    if (snapshot.sys_mem_available_bytes > 0) {
      ceiling = std::min(ceiling, snapshot.sys_mem_available_bytes);
    }
    const std::uint64_t used_plus_reserve =
        sat_add(tracked_allocated_[heap_index], per_heap_reserve_bytes_);
    remaining = (ceiling > used_plus_reserve) ? (ceiling - used_plus_reserve) : 0;
  }

  if (alloc_bytes > remaining) {
    if (out_reason) {
      *out_reason = "per-heap Vulkan allocation (" + std::to_string(alloc_bytes) +
                    " B) exceeds remaining room (" + std::to_string(remaining) + " B) on heap " +
                    std::to_string(heap_index) +
                    (snapshot.budget_ext_present ? " [VK_EXT_memory_budget]" : " [fallback]");
    }
    return INKLING_ERR_HEAP_BUDGET_EXCEEDED;
  }

  tracked_allocated_[heap_index] = sat_add(tracked_allocated_[heap_index], alloc_bytes);
  return INKLING_OK;
}

void PerHeapBudgetGovernor::record_free(std::uint32_t heap_index, std::uint64_t bytes) noexcept {
  if (heap_index >= VulkanHeapSnapshot::kMaxHeaps) return;
  if (bytes >= tracked_allocated_[heap_index]) {
    tracked_allocated_[heap_index] = 0;
  } else {
    tracked_allocated_[heap_index] -= bytes;
  }
}

std::uint64_t PerHeapBudgetGovernor::tracked_allocated(std::uint32_t heap_index) const noexcept {
  if (heap_index >= VulkanHeapSnapshot::kMaxHeaps) return 0;
  return tracked_allocated_[heap_index];
}

std::uint64_t PerHeapBudgetGovernor::total_tracked_allocated() const noexcept {
  std::uint64_t sum = 0;
  for (std::uint64_t v : tracked_allocated_) sum = sat_add(sum, v);
  return sum;
}

ObservedMemorySnapshot read_linux_proc_observed() {
  ObservedMemorySnapshot snap;
  {
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
      parse_kb_line(line, "VmRSS:", &snap.vm_rss_bytes) ||
          parse_kb_line(line, "RssAnon:", &snap.rss_anon_bytes) ||
          parse_kb_line(line, "RssFile:", &snap.rss_file_bytes) ||
          parse_kb_line(line, "RssShmem:", &snap.rss_shmem_bytes);
    }
  }
  {
    std::ifstream ifs("/proc/self/smaps_rollup");
    if (ifs.good()) {
      std::string line;
      while (std::getline(ifs, line)) {
        if (parse_kb_line(line, "Pss:", &snap.pss_total_bytes) ||
            parse_kb_line(line, "Private_Dirty:", &snap.private_dirty_bytes)) {
          snap.smaps_rollup_readable = true;
        }
      }
    }
  }
  {
    std::ifstream ifs("/proc/meminfo");
    std::string line;
    while (std::getline(ifs, line)) {
      parse_kb_line(line, "MemTotal:", &snap.mem_total_bytes) ||
          parse_kb_line(line, "MemAvailable:", &snap.mem_available_bytes);
    }
  }
  return snap;
}

bool read_proc_self_io(std::uint64_t* out_rchar, std::uint64_t* out_read_bytes) {
  std::ifstream ifs("/proc/self/io");
  if (!ifs.good()) return false;
  std::string key;
  std::uint64_t val = 0;
  bool got_rchar = false;
  bool got_read_bytes = false;
  while (ifs >> key >> val) {
    if (key == "rchar:") {
      if (out_rchar) *out_rchar = val;
      got_rchar = true;
    } else if (key == "read_bytes:") {
      if (out_read_bytes) *out_read_bytes = val;
      got_read_bytes = true;
    }
  }
  return got_rchar && got_read_bytes;
}

}  // namespace inkling
