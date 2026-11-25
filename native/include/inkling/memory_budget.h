#pragma once

#include "inkling/runtime_c.h"

#include <array>
#include <cstdint>
#include <string>

namespace inkling {

enum class AdmissionTrigger {
  InitialLoad = 0,
  ContextGrowth = 1,
  VisionLoad = 2,
  VisionUnload = 3,
  TrimMemory = 4,
};

struct LiveGraphFootprint {
  std::uint64_t scores_bytes = 0;
  std::uint64_t softmax_bytes = 0;
  std::uint64_t bias_kq_b_bytes = 0;
  std::uint64_t contiguous_copies_bytes = 0;
  std::uint64_t backend_workspace_bytes = 0;

  std::uint64_t total_bytes() const noexcept;
};

struct AppManagedAccounting {
  std::uint64_t resident_weights_bytes = 0;
  std::uint64_t kv_swa_bytes = 0;
  std::uint64_t kv_full_bytes = 0;
  std::uint64_t conv_state_bytes = 0;
  std::uint64_t live_graph_peak_bytes = 0;
  std::uint64_t staging_ring_bytes = 0;
  std::uint64_t io_bounce_inflight_bytes = 0;
  std::uint64_t vision_transient_bytes = 0;
  std::uint64_t vulkan_driver_overhead_bytes = 0;
  std::uint64_t native_art_cost_bytes = 0;

  std::uint64_t total_peak_bytes() const noexcept;
};

struct AdmissionDecision {
  bool admitted = false;
  inkling_status_t status = INKLING_ERR_INTERNAL;
  AdmissionTrigger trigger = AdmissionTrigger::InitialLoad;
  std::string reason;
  std::uint64_t staging_used_bytes = 0;
  std::uint64_t staging_cap_bytes = 0;
  std::uint64_t app_managed_peak_bytes = 0;
  std::uint64_t os_headroom_reserve_bytes = 0;
  std::uint64_t hard_process_budget_bytes = 0;
  std::uint64_t required_total_bytes = 0;
};

class MemoryBudgetGovernor {
 public:
  MemoryBudgetGovernor(const inkling_memory_budget_config_t& cfg,
                       const inkling_kv_layout_t& kv_layout);

  static bool validate_kv_layout(const inkling_kv_layout_t& layout,
                                 inkling_status_t* out_status,
                                 std::string* out_reason);

  void set_app_managed(const AppManagedAccounting& acct) noexcept { acct_ = acct; }
  void set_live_graph(const LiveGraphFootprint& graph) noexcept {
    live_graph_ = graph;
    acct_.live_graph_peak_bytes = graph.total_bytes();
  }
  void set_kv_layout(const inkling_kv_layout_t& layout) noexcept { kv_layout_ = layout; }
  void set_hard_process_budget(std::uint64_t bytes) noexcept {
    cfg_.hard_process_budget_bytes = bytes;
  }

  const inkling_memory_budget_config_t& config() const noexcept { return cfg_; }
  const inkling_kv_layout_t& kv_layout() const noexcept { return kv_layout_; }
  const AppManagedAccounting& app_managed() const noexcept { return acct_; }
  const LiveGraphFootprint& live_graph() const noexcept { return live_graph_; }

  AdmissionDecision recheck_admission(AdmissionTrigger trigger) const;

 private:
  inkling_memory_budget_config_t cfg_{};
  inkling_kv_layout_t kv_layout_{};
  AppManagedAccounting acct_{};
  LiveGraphFootprint live_graph_{};
};

struct VulkanHeapSnapshot {
  static constexpr std::uint32_t kMaxHeaps = 16;
  std::uint32_t heap_count = 0;
  bool budget_ext_present = false;
  std::array<std::uint64_t, kMaxHeaps> static_heap_size{};
  std::array<std::uint64_t, kMaxHeaps> heap_budget{};
  std::array<std::uint64_t, kMaxHeaps> heap_usage{};
  std::array<std::uint32_t, kMaxHeaps> heap_flags{};
  std::uint64_t sys_mem_available_bytes = 0;
};

class PerHeapBudgetGovernor {
 public:
  explicit PerHeapBudgetGovernor(std::uint64_t per_heap_reserve_bytes) noexcept
      : per_heap_reserve_bytes_(per_heap_reserve_bytes) {}

  inkling_status_t try_allocate(std::uint32_t heap_index, std::uint64_t alloc_bytes,
                                const VulkanHeapSnapshot& snapshot,
                                std::string* out_reason = nullptr);

  void record_free(std::uint32_t heap_index, std::uint64_t bytes) noexcept;
  std::uint64_t tracked_allocated(std::uint32_t heap_index) const noexcept;
  std::uint64_t total_tracked_allocated() const noexcept;

 private:
  std::uint64_t per_heap_reserve_bytes_ = 0;
  std::array<std::uint64_t, VulkanHeapSnapshot::kMaxHeaps> tracked_allocated_{};
};

// Observed OS and Vulkan counters; kept strictly separate from AppManagedAccounting
// so unified memory (UMA) is never double-counted.
struct ObservedMemorySnapshot {
  std::uint64_t vm_rss_bytes = 0;
  std::uint64_t rss_anon_bytes = 0;
  std::uint64_t rss_file_bytes = 0;
  std::uint64_t rss_shmem_bytes = 0;
  std::uint64_t pss_total_bytes = 0;
  std::uint64_t private_dirty_bytes = 0;
  std::uint64_t graphics_bytes = 0;
  std::uint64_t mem_total_bytes = 0;
  std::uint64_t mem_available_bytes = 0;
  bool smaps_rollup_readable = false;
};

struct IoCounters {
  bool warm_run = false;
  std::uint64_t logical_pread_bytes = 0;
  bool storage_counter_available = false;
  std::uint64_t storage_counter_read_bytes = 0;
  std::uint64_t storage_counter_rchar_bytes = 0;
};

struct ContextLengthAccounting {
  std::uint32_t filled_prefix_tokens = 0;
  std::uint32_t decode_tokens_fed = 0;
  std::uint32_t emitted_tokens = 0;
  std::uint32_t committed_kv_tokens = 0;
  std::uint32_t total_sequence_length_including_final_emitted = 0;
};

inline std::uint32_t committed_decode_tokens_for_emitted(std::uint32_t emitted_tokens) noexcept {
  return emitted_tokens > 0u ? (emitted_tokens - 1u) : 0u;
}

inline ContextLengthAccounting compute_context_length_accounting(
    std::uint32_t filled_prefix_tokens,
    std::uint32_t decode_tokens_fed,
    std::uint32_t emitted_tokens) noexcept {
  ContextLengthAccounting out{};
  out.filled_prefix_tokens = filled_prefix_tokens;
  out.decode_tokens_fed = decode_tokens_fed;
  out.emitted_tokens = emitted_tokens;
  out.committed_kv_tokens = filled_prefix_tokens + decode_tokens_fed;
  out.total_sequence_length_including_final_emitted = filled_prefix_tokens + emitted_tokens;
  return out;
}

ObservedMemorySnapshot read_linux_proc_observed();
bool read_proc_self_io(std::uint64_t* out_rchar, std::uint64_t* out_read_bytes);

}  // namespace inkling
