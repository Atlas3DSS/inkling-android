#pragma once

#include "inkling/kv_checkpoint.h"
#include "inkling/memory_budget.h"
#include "inkling/runtime_c.h"
#include "inkling/sha256.h"
#include "inkling/staging_ring.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace inkling {

enum class Track1Mode {
  Resident = 0,
  Streamed = 1,
};

enum class Track1Backend {
  Cpu = 0,
  Vulkan = 1,
};

struct Track1RunConfig {
  std::string model_path;
  std::string prompt_text;
  std::string prompt_id = "prompt_0";
  std::string reference_json_path;
  std::string kv_ckpt_dir = "/tmp";
  std::shared_ptr<PackHandle> preopened_pack;

  Track1Mode mode = Track1Mode::Streamed;
  Track1Backend backend = Track1Backend::Cpu;

  std::uint32_t n_ctx = 4096;
  std::uint32_t n_ubatch = 4;
  std::uint32_t n_batch = 512;
  std::uint32_t n_threads = 4;
  std::uint32_t n_threads_batch = 8;
  std::uint32_t n_predict = 32;

  std::uint64_t moe_cache_mib = 512;
  std::uint64_t staging_ring_cap_mib = 512;
  std::uint64_t hard_process_budget_mib = 0;   // 0 = auto from MemAvailable before load
  std::uint64_t os_headroom_reserve_mib = 764; // e.g. 564 MiB am_threshold + 200 MiB margin
  std::uint64_t per_heap_reserve_mib = 512;
  std::uint64_t am_threshold_mib = 564;

  bool flash_attn = false;  // Must remain false for G1 F16 K/V baseline
  inkling_kv_dtype_t swa_kv_dtype = INKLING_KV_F16;
  inkling_kv_dtype_t full_kv_dtype = INKLING_KV_F16;
  bool separate_swa_full_kv_verified = false;
  bool bias_aware_quant_v_verified = false;

  bool use_odirect = false;
  bool posix_fadvise_dontneed = false;
  bool verify_pack_sha256 = true;
  bool test_kv_ckpt = true;
  std::uint32_t kv_ckpt_split_step = 16;  // 0 -> n_predict / 2
  bool allow_host_vulkan = false;
  bool use_extra_bufts = true;
  bool quiet_llama_logs = true;
};

struct TopLogitEntry {
  std::int32_t token_id = -1;
  float logit = 0.0f;
};

struct Track1RunResult {
  bool passed = false;
  bool budget_rejected = false;
  inkling_status_t status = INKLING_OK;
  std::string error_message;
  std::string backend_name;
  std::string mode_name;

  std::string pack_sha256_hex;
  std::uint64_t pack_size_bytes = 0;

  std::vector<std::int32_t> prompt_tokens;
  std::vector<std::int32_t> generated_tokens;
  std::string generated_text;
  std::vector<std::vector<TopLogitEntry>> step_top5_logits;

  bool kv_ckpt_tested = false;
  bool kv_ckpt_passed = false;
  std::string kv_ckpt_error;
  std::uint64_t kv_ckpt_bytes = 0;
  std::uint32_t kv_ckpt_split_step = 0;
  std::int32_t kv_ckpt_resumed_pos_max = -1;
  std::vector<std::int32_t> kv_ckpt_resumed_tokens;
  double kv_ckpt_max_abs_first_logit_diff = -1.0;

  double pack_verify_ms = 0.0;
  double model_load_ms = 0.0;
  double prefill_ms = 0.0;
  double ttft_ms = 0.0;
  double decode_total_ms = 0.0;
  double mean_itl_ms = 0.0;
  double p50_itl_ms = 0.0;
  double p95_itl_ms = 0.0;
  double decode_tok_s = 0.0;
  std::vector<double> token_latencies_ms;

  std::uint64_t prefill_decode_logical_pread_bytes = 0;
  std::uint64_t prefill_decode_odirect_aligned_bytes = 0;
  std::uint64_t prefill_decode_stage_calls = 0;
  std::uint64_t prefill_decode_staged_experts = 0;
  std::uint64_t moe_hits = 0;
  std::uint64_t moe_misses = 0;
  std::uint64_t moe_cold_fetches = 0;
  std::uint64_t proc_io_rchar_load_delta = 0;
  std::uint64_t proc_io_read_bytes_load_delta = 0;
  std::uint64_t proc_io_rchar_infer_delta = 0;
  std::uint64_t proc_io_read_bytes_infer_delta = 0;
  bool proc_io_available = false;
  bool odirect_active = false;

  std::uint64_t model_ram_bytes = 0;
  std::uint64_t model_vulkan_bytes = 0;
  std::uint64_t model_disk_declared_bytes = 0;
  std::uint64_t kv_memory_bytes = 0;
  std::uint64_t moe_cache_bytes = 0;
  std::uint64_t moe_cache_groups = 0;
  std::uint64_t moe_cache_max_bank_bytes = 0;
  std::int32_t moe_cache_min_group_slots = 0;
  std::uint64_t compute_sched_cpu_bytes = 0;
  std::uint64_t compute_sched_vk_bytes = 0;
  std::uint64_t vk_prealloc_bytes = 0;
  std::uint64_t vk_max_storage_buffer_range = 0;
  std::uint32_t n_mul_mat_id_total = 0;
  std::uint32_t n_mul_mat_id_vk = 0;
  std::uint32_t n_mul_mat_id_cpu = 0;

  std::uint64_t app_managed_peak_bytes = 0;
  std::uint64_t hard_process_budget_bytes = 0;
  std::uint64_t os_headroom_reserve_bytes = 0;

  ObservedMemorySnapshot mem_before{};
  ObservedMemorySnapshot mem_after_load{};
  ObservedMemorySnapshot mem_peak_after_infer{};
  std::uint64_t mem_available_min_bytes = 0;

  bool vulkan_probed = false;
  bool vulkan_budget_ext_present = false;
  std::uint64_t vk_heap0_budget_bytes = 0;
  std::uint64_t vk_heap0_usage_bytes = 0;
  std::uint64_t vk_heap0_static_bytes = 0;
};

Track1RunResult run_track1_inference(const Track1RunConfig& cfg);
std::string track1_result_to_json(const Track1RunResult& res, const Track1RunConfig& cfg);

}  // namespace inkling
