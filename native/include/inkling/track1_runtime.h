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
  std::string mmproj_path;
  std::string prompt_text;
  std::string prompt_id = "prompt_0";
  std::string chat_template_id = "raw";
  std::string session_namespace = "track1_g1_text_only";
  std::string reference_json_path;
  std::string force_tokens_json_path;
  std::string dump_logits_bin_path;
  std::string trace_nodes_path;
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
  std::uint32_t fill_prefix_tokens = 0;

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

  bool has_vision_input = false;
  bool vision_use_gpu = false;
  bool vision_keep_loaded = false;
  std::uint32_t vision_image_width = 160;
  std::uint32_t vision_image_height = 160;

  bool use_odirect = false;
  bool posix_fadvise_dontneed = false;
  bool verify_pack_sha256 = true;
  bool test_kv_ckpt = true;
  std::uint32_t kv_ckpt_split_step = 0;  // 0 -> n_predict / 2
  double kv_ckpt_max_logit_diff = 1e-5;
  bool allow_host_vulkan = false;
  bool use_extra_bufts = true;
  bool quiet_llama_logs = true;
};

struct MeasuredGraphMemBreakdown {
  bool valid = false;
  std::uint32_t n_nodes = 0;
  std::uint32_t max_n_kv = 0;
  std::uint32_t max_ubatch = 0;
  std::uint64_t scores_layer_peak_bytes = 0;
  std::uint64_t softmax_layer_peak_bytes = 0;
  std::uint64_t bias_kq_b_layer_peak_bytes = 0;
  std::uint64_t contiguous_copies_layer_peak_bytes = 0;
  std::uint64_t other_nodes_peak_bytes = 0;
  std::uint64_t scores_graph_sum_bytes = 0;
  std::uint64_t softmax_graph_sum_bytes = 0;
  std::uint64_t bias_kq_b_graph_sum_bytes = 0;
  std::uint64_t contiguous_copies_graph_sum_bytes = 0;
  std::uint64_t other_nodes_graph_sum_bytes = 0;
  std::uint64_t total_nonview_graph_sum_bytes = 0;
  std::uint64_t sched_cpu_bytes = 0;
  std::uint64_t sched_vk_bytes = 0;
  std::uint64_t vk_prealloc_bytes = 0;
};

struct TopLogitEntry {
  std::int32_t token_id = -1;
  float logit = 0.0f;
};

struct Track1RunResult {
  bool passed = false;
  bool budget_rejected = false;
  bool forced_history = false;
  inkling_status_t status = INKLING_OK;
  std::string error_message;
  std::string backend_name;
  std::string mode_name;

  std::string pack_sha256_hex;
  std::uint64_t pack_size_bytes = 0;

  std::string mmproj_sha256_hex;
  std::uint64_t mmproj_size_bytes = 0;
  std::string vision_rgb_sha256_hex;
  std::uint32_t vision_image_tokens = 0;
  double vision_encode_ms = 0.0;
  bool vision_used_gpu = false;
  bool vision_unloaded_before_decode = false;

  std::uint32_t actual_filled_prefix_tokens = 0;
  std::uint32_t decode_tokens_fed = 0;
  std::uint32_t emitted_tokens = 0;
  std::uint32_t actual_total_tokens_processed = 0;
  std::uint32_t qualified_filled_length_tokens = 0;
  std::uint32_t total_sequence_length_including_final_emitted = 0;

  std::vector<std::int32_t> prompt_tokens;
  std::vector<std::int32_t> forced_input_tokens;
  std::vector<std::int32_t> generated_tokens;
  std::string generated_text;
  std::vector<std::vector<TopLogitEntry>> step_top5_logits;

  bool kv_ckpt_requested = false;
  bool kv_ckpt_tested = false;
  bool kv_ckpt_passed = false;
  bool kv_ckpt_skipped = false;
  bool kv_ckpt_fresh_context_used = false;
  bool kv_ckpt_media_rejected = false;
  std::string kv_ckpt_error;
  std::uint64_t kv_ckpt_bytes = 0;
  std::uint32_t kv_ckpt_split_step = 0;
  std::uint32_t kv_ckpt_committed_token_count = 0;
  std::uint32_t kv_ckpt_boundary_logits_count = 0;
  std::int32_t kv_ckpt_boundary_selected_token = -1;
  double kv_ckpt_boundary_max_abs_logit_diff = -1.0;
  std::int32_t kv_ckpt_resumed_pos_max = -1;
  std::vector<std::int32_t> kv_ckpt_resumed_tokens;
  double kv_ckpt_max_abs_first_logit_diff = -1.0;
  std::string kv_ckpt_committed_sha256_hex;
  std::string kv_ckpt_namespace_sha256_hex;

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
  std::uint64_t kv_swa_bytes = 0;
  std::uint64_t kv_full_bytes = 0;
  std::uint64_t conv_state_bytes = 0;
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

  MeasuredGraphMemBreakdown reserved_graph_measured{};
  MeasuredGraphMemBreakdown executed_live_graph_peak_measured{};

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
