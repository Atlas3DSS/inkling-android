#pragma once

#include "inkling/runtime_c.h"
#include "inkling/sha256.h"

#include <cstdint>
#include <string>
#include <vector>

namespace inkling {

struct KvNumericalSettings {
  double rms_norm_eps = 1e-6;
  std::uint32_t log_scaling_n_floor = 8192;
  double log_scaling_alpha = 0.1;
  double final_logit_softcapping = 30.0;
  std::uint32_t loop_core_start = 6;
  std::uint32_t loop_core_end = 18;
  std::uint32_t loop_num_passes = 3;
  std::uint32_t attn_res_block_size = 6;
  std::uint32_t sconv_kernel_size = 4;

  bool operator==(const KvNumericalSettings& o) const noexcept = default;
};

struct KvCheckpointProducerIdentity {
  Sha256Digest pack_sha256{};
  inkling_backend_t backend_id = INKLING_BACKEND_TRACK1_GGUF_CPU;
  std::uint32_t backend_layout_version = 1;
  inkling_act_dtype_t act_dtype = INKLING_ACT_F16;
  inkling_kv_dtype_t swa_type_k = INKLING_KV_F16;
  inkling_kv_dtype_t swa_type_v = INKLING_KV_F16;
  inkling_kv_dtype_t full_type_k = INKLING_KV_F16;
  inkling_kv_dtype_t full_type_v = INKLING_KV_F16;
  std::uint32_t max_ctx_at_save = 0;
};

struct KvCheckpointReaderIdentity {
  bool identity_known = false;
  Sha256Digest pack_sha256{};
  inkling_backend_t backend_id = INKLING_BACKEND_TRACK1_GGUF_CPU;
  std::uint32_t backend_layout_version = 1;
  inkling_act_dtype_t act_dtype = INKLING_ACT_F16;
  inkling_kv_dtype_t swa_type_k = INKLING_KV_F16;
  inkling_kv_dtype_t swa_type_v = INKLING_KV_F16;
  inkling_kv_dtype_t full_type_k = INKLING_KV_F16;
  inkling_kv_dtype_t full_type_v = INKLING_KV_F16;
  std::uint32_t max_ctx_capacity = 0;
};

struct KvStateSnapshot {
  bool has_media = false;
  std::uint32_t pos = 0;
  Sha256Digest prompt_sha256{};
  Sha256Digest namespace_sha256{};
  std::vector<std::int32_t> swa_positions;
  std::vector<std::uint8_t> swa_kv_bytes;
  std::vector<std::int32_t> full_positions;
  std::vector<std::uint8_t> full_kv_bytes;
  std::vector<std::uint8_t> loop_conv_state_bytes;
  std::vector<float> boundary_logits;

  bool operator==(const KvStateSnapshot& o) const noexcept = default;
};

// Computes domain-separated SHA-256 over all committed token IDs [0..cursor_pos-1]
// AND the exact cursor position so same-prompt/different-suffix replays fail loudly.
Sha256Digest hash_committed_tokens_v1(const std::vector<std::int32_t>& committed_tokens,
                                      std::uint32_t cursor_pos);

// Computes domain-separated SHA-256 over session namespace and chat template identifier.
Sha256Digest hash_namespace_template_v1(const std::string& session_namespace,
                                        const std::string& chat_template_id);

// Validates full-vocab boundary logits loaded from disk, selects the next token strictly
// from `loaded_logits` (argmax with smallest-id tie-break), and enforces `max_abs_tol`.
inkling_status_t validate_boundary_logits_v1(const std::vector<float>& loaded_logits,
                                             const std::vector<float>& expected_logits,
                                             std::size_t expected_vocab_size,
                                             double max_abs_tol,
                                             std::int32_t* out_selected_token,
                                             double* out_max_abs_diff,
                                             std::string* out_err = nullptr);

class KvCheckpointStore {
 public:
  // Saves text-only kv_ckpt_v1 atomically using a unique per-writer temp file + fsync +
  // rename + parent-dir fsync. Rejects media sessions (through #827).
  // `test_truncate_after_bytes >= 0` is a fault-injection hook for atomic temp failure tests.
  static inkling_status_t save_v1(const std::string& out_path,
                                  const KvCheckpointProducerIdentity& producer,
                                  const KvNumericalSettings& numerical,
                                  const KvStateSnapshot& state,
                                  std::string* out_err = nullptr,
                                  std::string* out_temp_path = nullptr,
                                  std::int64_t test_fail_after_bytes = -1);

  // Validates the opened file descriptor completely BEFORE committing `*live_state`.
  // On any error, `*live_state` remains untouched.
  static inkling_status_t load_v1(const std::string& path,
                                  const KvCheckpointReaderIdentity& reader,
                                  const KvNumericalSettings& expected_numerical,
                                  const Sha256Digest& expected_prompt_sha256,
                                  const Sha256Digest& expected_namespace_sha256,
                                  std::uint32_t requested_schema_version,
                                  KvStateSnapshot* live_state,
                                  std::string* out_err = nullptr);
};

}  // namespace inkling
