#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INKLING_RUNTIME_ABI_MAJOR 1u
#define INKLING_RUNTIME_ABI_MINOR 0u
#define INKLING_RUNTIME_ABI_VERSION \
  ((INKLING_RUNTIME_ABI_MAJOR << 16u) | INKLING_RUNTIME_ABI_MINOR)

typedef enum inkling_backend_t {
  INKLING_BACKEND_TRACK1_GGUF_VULKAN = 1,
  INKLING_BACKEND_TRACK1_GGUF_CPU = 2,
  INKLING_BACKEND_TRACK2_INGINE_VULKAN = 3,
  INKLING_BACKEND_TRACK2_INGINE_CPU = 4,
} inkling_backend_t;

typedef enum inkling_kv_dtype_t {
  INKLING_KV_F16 = 0,
  INKLING_KV_BF16 = 1,
  INKLING_KV_FP8_E4M3 = 2,
  INKLING_KV_Q8_0 = 3,
  INKLING_KV_Q4_0 = 4,
} inkling_kv_dtype_t;

typedef enum inkling_act_dtype_t {
  INKLING_ACT_F16 = 0,
  INKLING_ACT_BF16 = 1,
  INKLING_ACT_F32 = 2,
} inkling_act_dtype_t;

typedef enum inkling_status_t {
  INKLING_OK = 0,
  INKLING_ERR_INVALID_ARG = 1,
  INKLING_ERR_ABI_MISMATCH = 2,
  INKLING_ERR_BUDGET_EXCEEDED = 3,
  INKLING_ERR_HEAP_BUDGET_EXCEEDED = 4,
  INKLING_ERR_PACK_IDENTITY_MISMATCH = 5,
  INKLING_ERR_UNKNOWN_READER_IDENTITY = 6,
  INKLING_ERR_MEDIA_CKPT_REJECTED_V1 = 7,
  INKLING_ERR_V2_LOCKED_UNTIL_827 = 8,
  INKLING_ERR_CKPT_CORRUPT = 9,
  INKLING_ERR_CKPT_NUMERICAL_MISMATCH = 10,
  INKLING_ERR_CKPT_KV_FORMAT_MISMATCH = 11,
  INKLING_ERR_SLOT_BUSY = 12,
  INKLING_ERR_CANCELLED = 13,
  INKLING_ERR_UNSUPPORTED_KV_COMBO = 14,
  INKLING_ERR_IO = 15,
  INKLING_ERR_INTERNAL = 16,
} inkling_status_t;

typedef struct inkling_kv_layout_t {
  uint32_t struct_size;
  uint32_t abi_version;
  inkling_kv_dtype_t swa_type_k;
  inkling_kv_dtype_t swa_type_v;
  inkling_kv_dtype_t full_type_k;
  inkling_kv_dtype_t full_type_v;
  uint32_t n_ctx;
  uint32_t n_swa_window;
  uint32_t n_ubatch;
  // Must be 1 only after separate SWA/full KV types are implemented & verified.
  uint8_t separate_swa_full_kv_verified;
  // Must be 1 only after a bias-aware quantized-V attention path is verified.
  uint8_t bias_aware_quant_v_verified;
  uint8_t reserved[6];
} inkling_kv_layout_t;

typedef struct inkling_memory_budget_config_t {
  uint32_t struct_size;
  uint32_t abi_version;
  uint64_t staging_ring_capacity_bytes;
  uint64_t hard_process_budget_bytes;
  uint64_t os_headroom_reserve_bytes;
  uint64_t per_heap_reserve_bytes;
  uint8_t allow_step_down;
  uint8_t reserved[7];
} inkling_memory_budget_config_t;

typedef struct inkling_telemetry_snapshot_t {
  uint32_t struct_size;
  uint32_t abi_version;
  uint8_t warm_or_cold_run;  // 0 = cold, 1 = warm
  uint8_t vk_budget_ext_used;
  uint8_t padding[6];
  uint8_t pack_sha256[32];
  uint64_t pack_bytes;
  uint64_t staging_ring_capacity_bytes;
  uint64_t hard_process_budget_bytes;
  uint32_t n_ctx;
  uint32_t n_ubatch;
  inkling_kv_dtype_t swa_kv_format;
  inkling_kv_dtype_t full_kv_format;

  // App-managed deduplicated allocator components (never summed with observed RSS/PSS).
  uint64_t app_managed_resident_weights_bytes;
  uint64_t app_managed_kv_bytes;
  uint64_t app_managed_live_graph_peak_bytes;
  uint64_t app_managed_staging_ring_bytes;
  uint64_t app_managed_io_bounce_bytes;
  uint64_t app_managed_vision_transient_bytes;
  uint64_t app_managed_driver_and_art_bytes;

  // Observed OS/Vulkan counters (tracked separately; never summed on UMA).
  uint64_t observed_vm_rss_bytes;
  uint64_t observed_total_pss_bytes;
  uint64_t observed_graphics_bytes;
  uint64_t observed_vk_allocated_bytes;
  uint64_t vk_heap_budget_bytes;
  uint64_t vk_heap_usage_bytes;
  int64_t sys_mem_available_delta_bytes;

  // Logical I/O vs available storage counters (kept strictly separate).
  uint64_t logical_pread_bytes;
  uint64_t storage_counter_read_bytes_delta;
  uint8_t storage_counter_available;
  uint8_t padding2[7];
  uint64_t uma_flush_or_h2d_bytes;

  // Ring & latency metrics.
  uint64_t ring_hits;
  uint64_t hot_hits;
  uint64_t cold_fetches;
  double cold_ttft_ms;
  double warm_ttft_ms;
  double p50_itl_ms;
  double p95_itl_ms;
  double decode_tok_per_s;
  uint32_t thermal_status_max;
  float battery_temp_c_start;
  float battery_temp_c_end;
} inkling_telemetry_snapshot_t;

static inline int inkling_check_abi_header(uint32_t struct_size,
                                           size_t expected_size,
                                           uint32_t abi_version) {
  if (struct_size != (uint32_t)expected_size) {
    return 0;
  }
  uint32_t major = (abi_version >> 16u) & 0xffffu;
  return major == INKLING_RUNTIME_ABI_MAJOR;
}

#ifdef __cplusplus
}
#endif
